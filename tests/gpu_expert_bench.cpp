// SPDX-License-Identifier: Apache-2.0
// Microbenchmark: 2-bit expert matvec (shaders/expert2.comp) on the phone GPU. Checks the result against a CPU
// reference and reports time and effective weight bandwidth. Run with LD_LIBRARY_PATH=/system/lib64 on Android so
// the system loader (vendor driver) is used instead of Termux's Mesa.
// usage: gpu_expert_bench SHADER.spv [rows cols reps]
#include <vulkan/vulkan.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>
#include <vector>

static void ck(VkResult r, const char* what) {
    if (r != VK_SUCCESS) { fprintf(stderr, "%s failed: %d\n", what, int(r)); exit(1); }
}

struct Buf { VkBuffer b{}; VkDeviceMemory m{}; void* p{}; size_t n{}; };

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: gpu_expert_bench SHADER.spv [rows cols reps]\n"); return 1; }
    const uint32_t rows = argc > 2 ? atoi(argv[2]) : 4096, cols = argc > 3 ? atoi(argv[3]) : 2048;
    const int reps = argc > 4 ? atoi(argv[4]) : 50;
    const uint32_t blocks = cols / 64;
    std::ifstream f(argv[1], std::ios::binary);
    std::vector<char> spv((std::istreambuf_iterator<char>(f)), {});

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO}; app.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ici.pApplicationInfo = &app;
    VkInstance inst; ck(vkCreateInstance(&ici, nullptr, &inst), "instance");
    uint32_t n = 0; vkEnumeratePhysicalDevices(inst, &n, nullptr);
    std::vector<VkPhysicalDevice> pds(n); vkEnumeratePhysicalDevices(inst, &n, pds.data());
    VkPhysicalDevice pd = pds.at(0);
    VkPhysicalDeviceProperties props; vkGetPhysicalDeviceProperties(pd, &props);
    printf("device %s\n", props.deviceName);
    uint32_t qn = 0; vkGetPhysicalDeviceQueueFamilyProperties(pd, &qn, nullptr);
    std::vector<VkQueueFamilyProperties> qf(qn); vkGetPhysicalDeviceQueueFamilyProperties(pd, &qn, qf.data());
    uint32_t qi = 0; while (qi < qn && !(qf[qi].queueFlags & VK_QUEUE_COMPUTE_BIT)) qi++;
    float prio = 1; VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = qi; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    VkDevice dev; ck(vkCreateDevice(pd, &dci, nullptr, &dev), "device");
    VkQueue q; vkGetDeviceQueue(dev, qi, 0, &q);
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd, &mp);

    auto make = [&](size_t bytes) {
        Buf b; b.n = bytes;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; bci.size = bytes; bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        ck(vkCreateBuffer(dev, &bci, nullptr, &b.b), "buffer");
        VkMemoryRequirements req; vkGetBufferMemoryRequirements(dev, b.b, &req);
        const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        uint32_t t = 0;
        for (; t < mp.memoryTypeCount; t++)
            if ((req.memoryTypeBits >> t & 1) && (mp.memoryTypes[t].propertyFlags & want) == want &&
                (mp.memoryTypes[t].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) break;
        if (t == mp.memoryTypeCount)
            for (t = 0; t < mp.memoryTypeCount; t++)
                if ((req.memoryTypeBits >> t & 1) && (mp.memoryTypes[t].propertyFlags & want) == want) break;
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; mai.allocationSize = req.size; mai.memoryTypeIndex = t;
        ck(vkAllocateMemory(dev, &mai, nullptr, &b.m), "alloc");
        vkBindBufferMemory(dev, b.b, b.m, 0);
        ck(vkMapMemory(dev, b.m, 0, bytes, 0, &b.p), "map");
        return b;
    };
    const bool integer = std::strstr(argv[1], "2i") != nullptr;   // shaders/expert2i.comp: int8 input, dot products
    Buf codes = make(size_t(rows) * blocks * 16), scales = make(size_t(rows) * blocks * 4), x = make(cols * 4), y = make(rows * 4);
    Buf xq = integer ? make(cols) : Buf{}, xs = integer ? make(blocks * 4) : Buf{}, xsum = integer ? make(blocks * 4) : Buf{};
    std::mt19937 rng(1);
    auto* c32 = static_cast<uint32_t*>(codes.p);
    for (size_t i = 0; i < codes.n / 4; i++) c32[i] = rng();
    auto* sc = static_cast<float*>(scales.p);
    std::normal_distribution<float> g;
    for (size_t i = 0; i < scales.n / 4; i++) sc[i] = 0.01f * (1 + std::abs(g(rng)));
    auto* xv = static_cast<float*>(x.p);
    for (uint32_t i = 0; i < cols; i++) xv[i] = g(rng);
    std::vector<int8_t> qx(cols);
    std::vector<float> qs(blocks);
    if (integer) {
        // int8 per block of 64, then the shader's order: xq[b*16 + k*4 + f] byte i = channel k*16 + 4i + f
        auto* xq8 = static_cast<int8_t*>(xq.p);
        for (uint32_t b = 0; b < blocks; b++) {
            float peak = 0;
            for (int c = 0; c < 64; c++) peak = std::max(peak, std::abs(xv[b * 64 + c]));
            qs[b] = peak / 127;
            int sum = 0;
            for (int c = 0; c < 64; c++) {
                qx[b * 64 + c] = int8_t(std::lround(xv[b * 64 + c] / qs[b]));
                sum += qx[b * 64 + c];
            }
            static_cast<float*>(xs.p)[b] = qs[b];
            static_cast<int*>(xsum.p)[b] = sum;
            for (int k = 0; k < 4; k++) for (int f = 0; f < 4; f++) for (int i = 0; i < 4; i++)
                xq8[(b * 16 + k * 4 + f) * 4 + i] = qx[b * 64 + k * 16 + 4 * i + f];
        }
    }

    VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO}; smi.codeSize = spv.size(); smi.pCode = (const uint32_t*) spv.data();
    VkShaderModule sm; ck(vkCreateShaderModule(dev, &smi, nullptr, &sm), "shader");
    const int nb = integer ? 6 : 4;
    VkDescriptorSetLayoutBinding bind[6]{};
    for (int i = 0; i < nb; i++) { bind[i].binding = i; bind[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; bind[i].descriptorCount = 1; bind[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT; }
    VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO}; dl.bindingCount = nb; dl.pBindings = bind;
    VkDescriptorSetLayout dsl; ck(vkCreateDescriptorSetLayout(dev, &dl, nullptr, &dsl), "dsl");
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 8};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO}; pli.setLayoutCount = 1; pli.pSetLayouts = &dsl; pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &pcr;
    VkPipelineLayout pl; ck(vkCreatePipelineLayout(dev, &pli, nullptr, &pl), "pl");
    VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", nullptr};
    cpi.layout = pl;
    VkPipeline pipe; ck(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi, nullptr, &pipe), "pipeline");
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 6};
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO}; dpi.maxSets = 1; dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps;
    VkDescriptorPool dp; ck(vkCreateDescriptorPool(dev, &dpi, nullptr, &dp), "pool");
    VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO}; dai.descriptorPool = dp; dai.descriptorSetCount = 1; dai.pSetLayouts = &dsl;
    VkDescriptorSet ds; ck(vkAllocateDescriptorSets(dev, &dai, &ds), "set");
    Buf* plain[4] = {&codes, &scales, &x, &y};
    Buf* ints[6] = {&codes, &scales, &xq, &xs, &xsum, &y};
    Buf** all = integer ? ints : plain;
    VkDescriptorBufferInfo dbi[6]; VkWriteDescriptorSet w[6]{};
    for (int i = 0; i < nb; i++) {
        dbi[i] = {all[i]->b, 0, VK_WHOLE_SIZE};
        w[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}; w[i].dstSet = ds; w[i].dstBinding = i; w[i].descriptorCount = 1;
        w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[i].pBufferInfo = &dbi[i];
    }
    vkUpdateDescriptorSets(dev, nb, w, 0, nullptr);
    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; cpci.queueFamilyIndex = qi;
    VkCommandPool cp; ck(vkCreateCommandPool(dev, &cpci, nullptr, &cp), "cmdpool");
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; cbai.commandPool = cp; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
    VkCommandBuffer cb; ck(vkAllocateCommandBuffers(dev, &cbai, &cb), "cmdbuf");
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    vkBeginCommandBuffer(cb, &bi);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
    uint32_t pc[2] = {rows, blocks};
    vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, pc);
    // BATCH=n records n dependent dispatches (barrier between them) in one submission: the cost of a
    // whole-token pipeline (40 layers) without CPU round trips.
    const int batch = std::getenv("BATCH") ? std::atoi(std::getenv("BATCH")) : 1;
    for (int i = 0; i < batch; i++) {
        if (i) {
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        }
        vkCmdDispatch(cb, (rows + 3) / 4, 1, 1);
    }
    vkEndCommandBuffer(cb);
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; VkFence fence; vkCreateFence(dev, &fci, nullptr, &fence);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
    auto run = [&] { vkResetFences(dev, 1, &fence); ck(vkQueueSubmit(q, 1, &si, fence), "submit"); vkWaitForFences(dev, 1, &fence, VK_TRUE, ~0ull); };
    run();
    // CPU reference for the first rows
    double maxrel = 0;
    const float* yv = static_cast<const float*>(y.p);
    for (uint32_t r = 0; r < std::min(rows, 256u); r++) {
        double s = 0, mag = 0;
        for (uint32_t b = 0; b < blocks; b++) {
            const uint32_t* wd = c32 + (size_t(r) * blocks + b) * 4;
            double bs = 0;
            for (int ch = 0; ch < 64; ch++) {
                uint32_t v = (wd[ch / 16] >> (8 * ((ch % 16) / 4) + 2 * (ch % 4))) & 3u;
                bs += (2.0 * v - 3.0) * (integer ? qx[b * 64 + ch] * double(qs[b]) : xv[b * 64 + ch]);
            }
            s += bs * sc[size_t(r) * blocks + b];
            mag += std::abs(bs * sc[size_t(r) * blocks + b]);
        }
        maxrel = std::max(maxrel, std::abs(s - yv[r]) / (mag + 1e-12));
    }
    std::vector<double> t;
    for (int i = 0; i < reps; i++) {
        auto a = std::chrono::steady_clock::now();
        run();
        t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count());
    }
    std::sort(t.begin(), t.end());
    const double med = t[t.size() / 2], bytes = double(codes.n + scales.n);
    printf("batch %d | ", batch);
    printf("rows %u cols %u | weights %.1f MB | median %.1f us (min %.1f) | %.1f GB/s | max rel err %.2e\n", rows, cols,
           bytes / 1e6, med, t[0], bytes / med / 1e3, maxrel);
    return 0;
}
