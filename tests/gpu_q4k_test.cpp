// SPDX-License-Identifier: Apache-2.0
// Q4_K matvec on the GPU (shaders/q4k_matvec.comp) against the engine's CPU SDOT path, on a real tensor.
// usage: gpu_q4k_test SPV SHARD1 SHARD2 [tensor=blk.0.attn_qkv_gate.weight] [reps=100]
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
    require(argc >= 4, "usage: gpu_q4k_test SPV SHARD1 SHARD2 [tensor] [reps]");
    Model m(argv[2], argv[3]);
    const std::string name = argc > 4 ? argv[4] : "blk.0.attn_qkv_gate.weight";
    const int reps = argc > 5 ? atoi(argv[5]) : 100;
    const Tensor& t = m.at(name);
    require(t.type == 12 || t.type == 13, "expected a Q4_K or Q5_K tensor (pass the matching shader)");
    const size_t cols = t.dim[0], rows = t.dim[1];
    std::mt19937 rng(5); std::normal_distribution<float> g;
    Vec x(cols); for (auto& v : x) v = g(rng);
    gguf_dot::enabled = true;
    Vec ref = matvec(t, x);   // warm
    std::vector<double> ct;
    for (int i = 0; i < 20; i++) { auto a = std::chrono::steady_clock::now(); ref = matvec(t, x); ct.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count()); }
    std::sort(ct.begin(), ct.end());
    Gpu gpu;
    auto W = gpu.buffer(t.data.size()), X = gpu.buffer(cols), XS = gpu.buffer(cols / 32 * 4), XSUM = gpu.buffer(cols / 32 * 4), Y = gpu.buffer(rows * 4);
    std::memcpy(W.p, t.data.data(), t.data.size());
    auto* q8 = static_cast<int8_t*>(X.p);
    for (size_t gi = 0; gi < cols / 32; gi++) {
        float peak = 0; for (int c = 0; c < 32; c++) peak = std::max(peak, std::abs(x[gi * 32 + c]));
        float d = peak / 127; int s = 0;
        for (int c = 0; c < 32; c++) { int q = d > 0 ? int(std::lround(x[gi * 32 + c] / d)) : 0; q8[gi * 32 + c] = int8_t(q); s += q; }
        static_cast<float*>(XS.p)[gi] = d; static_cast<int*>(XSUM.p)[gi] = s;
    }
    std::string dir = argv[1];
    auto P = gpu.pipeline(dir, {&W, &X, &XS, &XSUM, &Y}, 20);
    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; cpci.queueFamilyIndex = gpu.qi;
    VkCommandPool cp; ck(vkCreateCommandPool(gpu.dev, &cpci, nullptr, &cp), "cmdpool");
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; cbai.commandPool = cp; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
    VkCommandBuffer cb; ck(vkAllocateCommandBuffers(gpu.dev, &cbai, &cb), "cmdbuf");
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; vkBeginCommandBuffer(cb, &bi);
    const uint32_t lpr = cols / 256 * 4 >= 16 ? 16 : cols / 256 * 4 >= 8 ? 8 : 4;   // lanes per row, as GpuLayers picks
    uint32_t pc[5] = {uint32_t(rows), uint32_t(cols / 256), lpr, 1, uint32_t(rows)};
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, P.pipe); vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, P.pl, 0, 1, &P.ds, 0, nullptr);
    vkCmdPushConstants(cb, P.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 20, pc); vkCmdDispatch(cb, uint32_t((rows + 64 / lpr - 1) / (64 / lpr)), 1, 1);
    vkEndCommandBuffer(cb);
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; VkFence fence; vkCreateFence(gpu.dev, &fci, nullptr, &fence);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
    auto run = [&] { vkResetFences(gpu.dev, 1, &fence); ck(vkQueueSubmit(gpu.q, 1, &si, fence), "submit"); vkWaitForFences(gpu.dev, 1, &fence, VK_TRUE, ~0ull); };
    run();
    const float* y = static_cast<const float*>(Y.p);
    double dot_ry = 0, rr = 0, yy = 0, maxd = 0;
    for (size_t r = 0; r < rows; r++) { dot_ry += double(ref[r]) * y[r]; rr += double(ref[r]) * ref[r]; yy += double(y[r]) * y[r]; maxd = std::max(maxd, double(std::abs(ref[r] - y[r]))); }
    std::vector<double> tt;
    for (int i = 0; i < reps; i++) { auto a = std::chrono::steady_clock::now(); run(); tt.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count()); }
    std::sort(tt.begin(), tt.end());
    printf("%s %zu x %zu %s (%.1f MB): cosine %.7f rel L2 %.2e max|d| %.2e | GPU median %.0f us (min %.0f) = %.1f GB/s | CPU SDOT (%zu lanes) median %.0f us (min %.0f)\n",
           name.c_str(), rows, cols, t.type == 12 ? "Q4_K" : "Q5_K", t.data.size() / 1e6, dot_ry / std::sqrt(rr * yy), std::sqrt(std::max(0.0, rr + yy - 2 * dot_ry) / rr), maxd,
           tt[tt.size() / 2], tt[0], t.data.size() / tt[tt.size() / 2] / 1e3, workers().size(), ct[ct.size() / 2], ct[0]);
    return 0;
} catch (const std::exception& e) { fprintf(stderr, "%s\n", e.what()); return 1; }
