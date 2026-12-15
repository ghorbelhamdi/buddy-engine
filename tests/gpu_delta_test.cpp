// SPDX-License-Identifier: Apache-2.0
// One DeltaNet token step on the GPU (delta_conv + delta_rec, one submission) against the engine's CPU math
// (Reference::convolve + Reference::delta, copied below), real conv/decay/norm weights, random inputs and state.
// usage: gpu_delta_test SPV_DIR SHARD1 SHARD2 [layer=0] [reps=100]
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


static double rel(const Vec& a, const float* b, size_t n) {
    double d = 0, s = 0; for (size_t i = 0; i < n; i++) { d += double(a[i] - b[i]) * (a[i] - b[i]); s += double(a[i]) * a[i]; }
    return std::sqrt(d / s);
}
int main(int argc, char** argv) try {
    require(argc >= 4, "usage: gpu_delta_test SPV_DIR SHARD1 SHARD2 [layer] [reps]");
    const std::string dir = argv[1];
    Model m(argv[2], argv[3]);
    const int layer = argc > 4 ? atoi(argv[4]) : 0, reps = argc > 5 ? atoi(argv[5]) : 100;
    require(layer % 4 != 3, "layer must be a DeltaNet layer");
    const std::string p = "blk." + std::to_string(layer) + ".";
    const Tensor& bank = m.at(p + "ssm_conv1d.weight");
    Vec a = row(m.at(p + "ssm_a")), dt = row(m.at(p + "ssm_dt.bias")), w = row(m.at(p + "ssm_norm.weight"));
    require(bank.rows == 8192 && bank.dim[0] == 4 && a.size() == 32 && dt.size() == 32 && w.size() == 128, "DeltaNet shapes");
    std::mt19937 rng(21); std::normal_distribution<float> g;
    Vec z(12288), ba(64), conv(3 * 8192), mem(32 * 128 * 128);
    for (auto& v : z) v = g(rng); for (auto& v : ba) v = g(rng); for (auto& v : conv) v = g(rng);
    for (auto& v : mem) v = 0.05f * g(rng);
    Vec taps(8192 * 4);
    for (size_t i = 0; i < 8192; i++) { std::array<float, 4> t4; decode(bank, i, t4); for (int k = 0; k < 4; k++) taps[i * 4 + k] = t4[k]; }
    // CPU reference (copied from Reference::convolve and Reference::delta)
    Vec past = conv, qkv(8192);
    for (size_t i = 0; i < 8192; ++i) {
        float s = taps[i * 4 + 3] * z[i];
        for (int j = 0; j < 3; ++j) s += past[j * 8192 + i] * taps[i * 4 + j];
        qkv[i] = silu(s);
    }
    std::memmove(past.data(), past.data() + 8192, (past.size() - 8192) * sizeof(float));
    std::copy(z.begin(), z.begin() + 8192, past.end() - 8192);
    for (int i = 0; i < 4096; i += 128) { auto v = Output(qkv).subspan(i, 128); float inv = 1 / std::sqrt(dot(v, v) + 1e-6f); for (auto& x : v) x *= inv; }
    Vec next = mem, result(4096);
    for (int h = 0; h < 32; ++h) {
        auto q = Input(qkv).subspan((h % 16) * 128, 128), k = Input(qkv).subspan(2048 + (h % 16) * 128, 128);
        float alpha = dt[h] + ba[32 + h];
        float decay = std::exp(a[h] * (alpha > 20 ? alpha : std::log1p(std::exp(alpha))));
        float beta = sigmoid(ba[h]);
        auto y = Output(result).subspan(128 * h, 128);
        for (int j = 0; j < 128; ++j) {
            auto mrow = Input(mem).subspan((128 * h + j) * 128, 128);
            float diff = beta * (qkv[4096 + 128 * h + j] - dot(mrow, k) * decay);
            auto upd = Output(next).subspan((128 * h + j) * 128, 128);
            for (int l = 0; l < 128; ++l) upd[l] = mrow[l] * decay + diff * k[l];
            y[j] = dot(upd, q) / std::sqrt(128.f);
        }
        norm(y, w);
        for (int j = 0; j < 128; ++j) y[j] *= sigmoid(z[8192 + 128 * h + j]);
    }
    Gpu gpu;
    auto Z = gpu.buffer(12288 * 4), C = gpu.buffer(3 * 8192 * 4), K = gpu.buffer(8192 * 16), QKV = gpu.buffer(8192 * 4), BA = gpu.buffer(64 * 4);
    auto PRM = gpu.buffer((64 + 128) * 4), M = gpu.buffer(mem.size() * 4), Y = gpu.buffer(4096 * 4);
    std::memcpy(Z.p, z.data(), 12288 * 4); std::memcpy(C.p, conv.data(), conv.size() * 4); std::memcpy(K.p, taps.data(), taps.size() * 4);
    std::memcpy(BA.p, ba.data(), 256); std::memcpy(PRM.p, a.data(), 128); std::memcpy((float*) PRM.p + 32, dt.data(), 128); std::memcpy((float*) PRM.p + 64, w.data(), 512);
    std::memcpy(M.p, mem.data(), mem.size() * 4);
    auto P1 = gpu.pipeline(dir + "/delta_conv.spv", {&Z, &C, &K, &QKV}, 4);
    auto P2 = gpu.pipeline(dir + "/delta_rec.spv", {&QKV, &Z, &BA, &PRM, &M, &M, &Y}, 4);
    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; cpci.queueFamilyIndex = gpu.qi;
    VkCommandPool cp; ck(vkCreateCommandPool(gpu.dev, &cpci, nullptr, &cp), "cmdpool");
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; cbai.commandPool = cp; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
    VkCommandBuffer cb; ck(vkAllocateCommandBuffers(gpu.dev, &cbai, &cb), "cmdbuf");
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; vkBeginCommandBuffer(cb, &bi);
    uint32_t zc[1] = {0};
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, P1.pipe); vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, P1.pl, 0, 1, &P1.ds, 0, nullptr);
    vkCmdPushConstants(cb, P1.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, zc); vkCmdDispatch(cb, 64, 1, 1);
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER}; mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, P2.pipe); vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, P2.pl, 0, 1, &P2.ds, 0, nullptr);
    vkCmdPushConstants(cb, P2.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, zc); vkCmdDispatch(cb, 32, 1, 1);
    vkEndCommandBuffer(cb);
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; VkFence fence; vkCreateFence(gpu.dev, &fci, nullptr, &fence);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
    auto run = [&] { vkResetFences(gpu.dev, 1, &fence); ck(vkQueueSubmit(gpu.q, 1, &si, fence), "submit"); vkWaitForFences(gpu.dev, 1, &fence, VK_TRUE, ~0ull); };
    run();
    printf("layer %d: y rel L2 %.2e | new state rel L2 %.2e | conv history rel L2 %.2e | qkv rel L2 %.2e\n", layer,
           rel(result, (const float*) Y.p, 4096), rel(next, (const float*) M.p, next.size()), rel(past, (const float*) C.p, past.size()), rel(qkv, (const float*) QKV.p, 8192));
    // timing: each run advances the state again (values drift, timing is what matters)
    std::vector<double> tt;
    for (int i = 0; i < reps; i++) { auto t0 = std::chrono::steady_clock::now(); run(); tt.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count()); }
    std::sort(tt.begin(), tt.end());
    printf("GPU one submit (conv + recurrence) median %.0f us (min %.0f)\n", tt[tt.size() / 2], tt[0]);
    return 0;
} catch (const std::exception& e) { fprintf(stderr, "%s\n", e.what()); return 1; }
