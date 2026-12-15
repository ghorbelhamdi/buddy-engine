// SPDX-License-Identifier: Apache-2.0
// One stream-mixing pass (hyper-connections) on the GPU in one submission, against the same math on the CPU.
// usage: gpu_mix_test SPV_DIR SHARD1 SHARD2 [layer=0] [tag=hc_attn] [reps=100]
#include "../src/forward.hpp"
#include <vulkan/vulkan.h>
#include <chrono>
#include <fstream>
#include <random>
using namespace buddy;
static void ck(VkResult r, const char* what) { if (r != VK_SUCCESS) { fprintf(stderr, "%s failed: %d\n", what, int(r)); exit(1); } }
struct Gpu {
    VkInstance inst{}; VkPhysicalDevice pd{}; VkDevice dev{}; VkQueue q{}; uint32_t qi = 0;
    VkPhysicalDeviceMemoryProperties mp{};
    struct Buf { VkBuffer b{}; VkDeviceMemory m{}; void* p{}; size_t n{}; };
    struct Pipe { VkDescriptorSetLayout dsl{}; VkPipelineLayout pl{}; VkPipeline pipe{}; VkDescriptorSet ds{}; };
    VkDescriptorPool pool{};
    Gpu() {
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO}; app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ici.pApplicationInfo = &app;
        ck(vkCreateInstance(&ici, nullptr, &inst), "instance");
        uint32_t n = 1; vkEnumeratePhysicalDevices(inst, &n, &pd);
        VkPhysicalDeviceProperties pr; vkGetPhysicalDeviceProperties(pd, &pr); printf("device %s\n", pr.deviceName);
        uint32_t qn = 0; vkGetPhysicalDeviceQueueFamilyProperties(pd, &qn, nullptr);
        std::vector<VkQueueFamilyProperties> qf(qn); vkGetPhysicalDeviceQueueFamilyProperties(pd, &qn, qf.data());
        while (qi < qn && !(qf[qi].queueFlags & VK_QUEUE_COMPUTE_BIT)) qi++;
        float prio = 1; VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}; qci.queueFamilyIndex = qi; qci.queueCount = 1; qci.pQueuePriorities = &prio;
        VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES}; f13.shaderIntegerDotProduct = VK_TRUE;
        VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES}; f12.bufferDeviceAddress = VK_TRUE; f12.pNext = &f13;
        f12.runtimeDescriptorArray = VK_TRUE; f12.shaderStorageBufferArrayNonUniformIndexing = VK_TRUE;
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; dci.pNext = &f12; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
        ck(vkCreateDevice(pd, &dci, nullptr, &dev), "device");
        vkGetDeviceQueue(dev, qi, 0, &q); vkGetPhysicalDeviceMemoryProperties(pd, &mp);
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 128};
        VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO}; dpi.maxSets = 4; dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps;
        ck(vkCreateDescriptorPool(dev, &dpi, nullptr, &pool), "pool");
    }
    Buf buffer(size_t bytes, bool address = false) {
        Buf b; b.n = bytes;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; bci.size = bytes;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | (address ? VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : 0);
        ck(vkCreateBuffer(dev, &bci, nullptr, &b.b), "buffer");
        VkMemoryRequirements req; vkGetBufferMemoryRequirements(dev, b.b, &req);
        const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        uint32_t t = 0;
        for (; t < mp.memoryTypeCount; t++) if ((req.memoryTypeBits >> t & 1) && (mp.memoryTypes[t].propertyFlags & want) == want) break;
        if (t == mp.memoryTypeCount) for (t = 0; t < mp.memoryTypeCount; t++)
            if ((req.memoryTypeBits >> t & 1) && (mp.memoryTypes[t].propertyFlags & 6) == 6) break;
        VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO}; flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; mai.allocationSize = req.size; mai.memoryTypeIndex = t;
        if (address) mai.pNext = &flags;
        ck(vkAllocateMemory(dev, &mai, nullptr, &b.m), "alloc"); vkBindBufferMemory(dev, b.b, b.m, 0);
        ck(vkMapMemory(dev, b.m, 0, VK_WHOLE_SIZE, 0, &b.p), "map");
        return b;
    }
    Pipe pipeline(const std::string& spv_path, std::vector<Buf*> bufs, uint32_t push_bytes, std::vector<Buf*> chunks = {}, std::vector<Buf*> slots = {}) {
        std::ifstream f(spv_path, std::ios::binary); std::vector<char> spv((std::istreambuf_iterator<char>(f)), {});
        require(!spv.empty(), "missing shader");
        Pipe p;
        VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO}; smi.codeSize = spv.size(); smi.pCode = (const uint32_t*) spv.data();
        VkShaderModule sm; ck(vkCreateShaderModule(dev, &smi, nullptr, &sm), "shader");
        std::vector<VkDescriptorSetLayoutBinding> bind(bufs.size());
        for (size_t i = 0; i < bufs.size(); i++) bind[i] = {uint32_t(i), VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        if (!chunks.empty()) bind.push_back({7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, uint32_t(chunks.size()), VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
        for (size_t i = 0; i < slots.size(); i++) bind.push_back({uint32_t(8 + i), VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
        VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO}; dl.bindingCount = uint32_t(bind.size()); dl.pBindings = bind.data();
        ck(vkCreateDescriptorSetLayout(dev, &dl, nullptr, &p.dsl), "dsl");
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes};
        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO}; pli.setLayoutCount = 1; pli.pSetLayouts = &p.dsl; pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &pcr;
        ck(vkCreatePipelineLayout(dev, &pli, nullptr, &p.pl), "pl");
        VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", nullptr}; cpi.layout = p.pl;
        ck(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi, nullptr, &p.pipe), "pipeline");
        VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO}; dai.descriptorPool = pool; dai.descriptorSetCount = 1; dai.pSetLayouts = &p.dsl;
        ck(vkAllocateDescriptorSets(dev, &dai, &p.ds), "set");
        std::vector<VkDescriptorBufferInfo> dbi(bufs.size()); std::vector<VkWriteDescriptorSet> w(bufs.size());
        for (size_t i = 0; i < bufs.size(); i++) {
            dbi[i] = {bufs[i]->b, 0, VK_WHOLE_SIZE};
            w[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}; w[i].dstSet = p.ds; w[i].dstBinding = uint32_t(i); w[i].descriptorCount = 1;
            w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[i].pBufferInfo = &dbi[i];
        }
        std::vector<VkDescriptorBufferInfo> cbi, sbi(slots.size());
        for (size_t i = 0; i < slots.size(); i++) {
            sbi[i] = {slots[i]->b, 0, VK_WHOLE_SIZE};
            VkWriteDescriptorSet sw{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}; sw.dstSet = p.ds; sw.dstBinding = uint32_t(8 + i); sw.descriptorCount = 1;
            sw.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; sw.pBufferInfo = &sbi[i]; w.push_back(sw);
        }
        for (auto* c : chunks) cbi.push_back({c->b, 0, VK_WHOLE_SIZE});
        if (!chunks.empty()) {
            VkWriteDescriptorSet cw{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}; cw.dstSet = p.ds; cw.dstBinding = 7; cw.descriptorCount = uint32_t(cbi.size());
            cw.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; cw.pBufferInfo = cbi.data(); w.push_back(cw);
        }
        vkUpdateDescriptorSets(dev, uint32_t(w.size()), w.data(), 0, nullptr);
        return p;
    }
};


int main(int argc, char** argv) try {
    require(argc >= 4, "usage: gpu_mix_test SPV_DIR SHARD1 SHARD2 [layer] [tag] [reps]");
    const std::string dir = argv[1];
    Model m(argv[2], argv[3]);
    const int layer = argc > 4 ? atoi(argv[4]) : 0;
    const std::string tag = argc > 5 ? argv[5] : "hc_attn";
    const int reps = argc > 6 ? atoi(argv[6]) : 100;
    const std::string p = "blk." + std::to_string(layer) + "." + tag;
    const Tensor &wn = m.at(p + "_norm.weight"), &wd = m.at(p + "_down_inject.weight"), &wu = m.at(p + "_up.weight");
    require(wd.type == 8 && wu.type == 12, "expected Q8_0 down and Q4_K up");
    std::mt19937 rng(9); std::normal_distribution<float> g;
    Vec streams(8192); for (auto& v : streams) v = g(rng);
    // CPU reference (as Reference::mix_batch, gguf_dot on)
    gguf_dot::enabled = true;
    Vec w = row(wn), normalized = streams;
    for (size_t j = 0; j < 8192; j += 2048) norm(Output(normalized).subspan(j, 2048), Input(w).subspan(j, 2048));
    Vec down = matvec(wd, normalized);
    std::array<float, 4> gain{};
    for (int j = 0; j < 4; j++) gain[j] = 2 * sigmoid(down[256 + j] * 0.25f);
    down.resize(256); for (auto& v : down) v = silu(v * 0.25f);
    Vec gates = matvec(wu, down);
    Vec ref(2048, 0.f);
    for (int i = 0; i < 8192; i++) ref[i % 2048] += 0.25f * normalized[i] * sigmoid(gates[i]);
    Gpu gpu;
    auto S = gpu.buffer(8192 * 4), WN = gpu.buffer(8192 * 4), N = gpu.buffer(8192 * 4), Q = gpu.buffer(8192), QS = gpu.buffer(256 * 4), QSUM = gpu.buffer(256 * 4);
    auto WD = gpu.buffer(wd.data.size()), D = gpu.buffer(260 * 4), G = gpu.buffer(16), Q2 = gpu.buffer(256), QS2 = gpu.buffer(32), QSUM2 = gpu.buffer(32);
    auto WU = gpu.buffer(wu.data.size()), GT = gpu.buffer(8192 * 4), XO = gpu.buffer(2048 * 4);
    std::memcpy(S.p, streams.data(), 8192 * 4); std::memcpy(WN.p, w.data(), 8192 * 4);
    std::memcpy(WD.p, wd.data.data(), wd.data.size()); std::memcpy(WU.p, wu.data.data(), wu.data.size());
    auto P1 = gpu.pipeline(dir + "/mix_norm.spv", {&S, &WN, &N, &Q, &QS, &QSUM}, 4);
    auto P2 = gpu.pipeline(dir + "/q8_0_matvec.spv", {&WD, &Q, &QS, &D}, 24);
    auto P3 = gpu.pipeline(dir + "/mix_mid.spv", {&D, &G, &Q2, &QS2, &QSUM2}, 8);
    auto P4 = gpu.pipeline(dir + "/q4k_matvec.spv", {&WU, &Q2, &QS2, &QSUM2, &GT}, 20);
    auto P5 = gpu.pipeline(dir + "/mix_combine.spv", {&N, &GT, &XO}, 4);
    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; cpci.queueFamilyIndex = gpu.qi;
    VkCommandPool cp; ck(vkCreateCommandPool(gpu.dev, &cpci, nullptr, &cp), "cmdpool");
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; cbai.commandPool = cp; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
    VkCommandBuffer cb; ck(vkAllocateCommandBuffers(gpu.dev, &cbai, &cb), "cmdbuf");
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; vkBeginCommandBuffer(cb, &bi);
    auto barrier = [&] {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER}; mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    };
    auto dispatch = [&](Gpu::Pipe& pp, const void* pc, uint32_t n, uint32_t gx, uint32_t gy = 1) {
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pp.pipe); vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pp.pl, 0, 1, &pp.ds, 0, nullptr);
        vkCmdPushConstants(cb, pp.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, n, pc); vkCmdDispatch(cb, gx, gy, 1);
    };
    uint32_t z[1] = {0}, p2[6] = {260, 256, 2048, 260, 32, 1}, p3[2] = {260, 1}, p4[5] = {8192, 1, 4, 1, 8192};
    dispatch(P1, z, 4, 32); barrier();
    dispatch(P2, p2, 24, 130); barrier();
    dispatch(P3, p3, 8, 1); barrier();
    dispatch(P4, p4, 20, 8192 / 16); barrier();
    dispatch(P5, z, 4, 8);
    vkEndCommandBuffer(cb);
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; VkFence fence; vkCreateFence(gpu.dev, &fci, nullptr, &fence);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
    auto run = [&] { vkResetFences(gpu.dev, 1, &fence); ck(vkQueueSubmit(gpu.q, 1, &si, fence), "submit"); vkWaitForFences(gpu.dev, 1, &fence, VK_TRUE, ~0ull); };
    run();
    const float* x = static_cast<const float*>(XO.p); const float* gg = static_cast<const float*>(G.p);
    double dot_rx = 0, rr = 0, xx = 0;
    for (int i = 0; i < 2048; i++) { dot_rx += double(ref[i]) * x[i]; rr += double(ref[i]) * ref[i]; xx += double(x[i]) * x[i]; }
    double gmax = 0; for (int j = 0; j < 4; j++) gmax = std::max(gmax, double(std::abs(gg[j] - gain[j])));
    std::vector<double> tt;
    for (int i = 0; i < reps; i++) { auto a = std::chrono::steady_clock::now(); run(); tt.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count()); }
    std::sort(tt.begin(), tt.end());
    std::vector<double> ct;
    for (int i = 0; i < 20; i++) {
        auto a = std::chrono::steady_clock::now();
        Vec nn = streams; for (size_t j = 0; j < 8192; j += 2048) norm(Output(nn).subspan(j, 2048), Input(w).subspan(j, 2048));
        Vec dd = matvec(wd, nn); dd.resize(256); for (auto& v : dd) v = silu(v * 0.25f);
        Vec gt = matvec(wu, dd); Vec r2(2048, 0.f); for (int k = 0; k < 8192; k++) r2[k % 2048] += 0.25f * nn[k] * sigmoid(gt[k]);
        ct.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count());
    }
    std::sort(ct.begin(), ct.end());
    printf("%s: x cosine %.7f rel L2 %.2e | gains max|d| %.2e (cpu %.4f %.4f %.4f %.4f) | GPU one submit (5 dispatches) median %.0f us (min %.0f) | CPU median %.0f us\n",
           p.c_str(), dot_rx / std::sqrt(rr * xx), std::sqrt(std::max(0.0, rr + xx - 2 * dot_rx) / rr), gmax, gain[0], gain[1], gain[2], gain[3], tt[tt.size() / 2], tt[0], ct[ct.size() / 2]);
    return 0;
} catch (const std::exception& e) { fprintf(stderr, "%s\n", e.what()); return 1; }
