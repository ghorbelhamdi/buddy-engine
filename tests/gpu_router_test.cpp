// SPDX-License-Identifier: Apache-2.0
// MoE router on the GPU (shaders/router.comp) vs the CPU (Reference::feedforward's routing), real router weights.
// usage: gpu_router_test SPV SHARD1 SHARD2 [layer=0] [trials=20]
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
    require(argc >= 4, "usage: gpu_router_test SPV SHARD1 SHARD2 [layer] [trials]");
    Model m(argv[2], argv[3]);
    const int layer = argc > 4 ? atoi(argv[4]) : 0, trials = argc > 5 ? atoi(argv[5]) : 20;
    const std::string p = "blk." + std::to_string(layer) + ".";
    const Tensor &wr = m.at(p + "ffn_gate_inp.weight"), &wsg = m.at(p + "ffn_gate_inp_shexp.weight");
    require(wr.type == 0 && wr.dim[0] == 2048 && wr.dim[1] == 256, "router shape");
    Gpu gpu;
    auto R = gpu.buffer(wr.data.size()), SG = gpu.buffer(2048 * 4), X = gpu.buffer(2048 * 4), O = gpu.buffer(68), SCB = gpu.buffer(256 * 4);
    std::memcpy(R.p, wr.data.data(), wr.data.size());
    Vec sgv = row(wsg); std::memcpy(SG.p, sgv.data(), 2048 * 4);
    // argv[1]: directory with f32_matvec.spv and router_topk.spv
    auto PS = gpu.pipeline(std::string(argv[1]) + "/f32_matvec.spv", {&R, &X, &SCB}, 12);
    auto P = gpu.pipeline(std::string(argv[1]) + "/router_topk.spv", {&SCB, &SG, &X, &O}, 4);
    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; cpci.queueFamilyIndex = gpu.qi;
    VkCommandPool cp; ck(vkCreateCommandPool(gpu.dev, &cpci, nullptr, &cp), "cmdpool");
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; cbai.commandPool = cp; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
    VkCommandBuffer cb; ck(vkAllocateCommandBuffers(gpu.dev, &cbai, &cb), "cmdbuf");
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; vkBeginCommandBuffer(cb, &bi);
    uint32_t zc[1] = {0}, ps[3] = {256, 2048, 1};
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, PS.pipe); vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, PS.pl, 0, 1, &PS.ds, 0, nullptr);
    vkCmdPushConstants(cb, PS.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 12, ps); vkCmdDispatch(cb, 64, 1, 1);
    { VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER}; mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
      vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr); }
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, P.pipe); vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, P.pl, 0, 1, &P.ds, 0, nullptr);
    vkCmdPushConstants(cb, P.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, zc); vkCmdDispatch(cb, 1, 1, 1);
    vkEndCommandBuffer(cb);
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; VkFence fence; vkCreateFence(gpu.dev, &fci, nullptr, &fence);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
    auto run = [&] { vkResetFences(gpu.dev, 1, &fence); ck(vkQueueSubmit(gpu.q, 1, &si, fence), "submit"); vkWaitForFences(gpu.dev, 1, &fence, VK_TRUE, ~0ull); };
    std::mt19937 rng(31 + layer); std::normal_distribution<float> g;
    int id_match = 0; double cmax = 0, smax = 0; std::vector<double> tt;
    for (int t = 0; t < trials; t++) {
        Vec x(2048); for (auto& v : x) v = g(rng);
        std::memcpy(X.p, x.data(), 2048 * 4);
        auto t0 = std::chrono::steady_clock::now(); run(); tt.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
        Vec sc = matvec(wr, x);
        std::array<int, 256> ids; std::iota(ids.begin(), ids.end(), 0);
        std::partial_sort(ids.begin(), ids.begin() + 8, ids.end(), [&](int a, int b) { return sc[a] == sc[b] ? a < b : sc[a] > sc[b]; });
        Vec sel(8); for (int i = 0; i < 8; i++) sel[i] = sc[ids[i]]; softmax(sel);
        float share = sigmoid(dot(sgv, x));
        auto* gi = static_cast<const uint32_t*>(O.p); auto* gc = reinterpret_cast<const float*>(gi + 8); float gs = gc[8];
        bool same = true; for (int i = 0; i < 8; i++) same = same && int(gi[i]) == ids[i];
        id_match += same;
        for (int i = 0; i < 8; i++) cmax = std::max(cmax, double(std::abs(gc[i] - sel[i])));
        smax = std::max(smax, double(std::abs(gs - share)));
    }
    std::sort(tt.begin(), tt.end());
    printf("layer %d router: top-8 ids identical in %d/%d trials (same order) | coefficient max|d| %.2e | shared gate max|d| %.2e | GPU median %.0f us (min %.0f)\n",
           layer, id_match, trials, cmax, smax, tt[tt.size() / 2], tt[0]);
    return 0;
} catch (const std::exception& e) { fprintf(stderr, "%s\n", e.what()); return 1; }
