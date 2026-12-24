// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <functional>
// Routed experts on the GPU (Vulkan, Adreno 750 measured): the expert cache lives in <= 128 MiB host-visible
// storage buffers ("chunks"), one routed (column, expert) pair per fixed binding (8 + slot), three dispatches in one
// submission: gate+up+SwiGLU (moe_gate_up_sw), int8 quantization of h (moe_quant), down + weighted sum in routing
// order (moe_down_sw). Same integer arithmetic as the CPU packed path (int8 activations per 64, 2-bit codes);
// only float summation order differs. The kernels read the 2-bit blocks in place: the codes are masked straight into
// packed int8 dot products with the int8 inputs (no unpacked copy), and the lanes of a row combine in shared memory.
#include "packed.hpp"
#include <chrono>
#include <dlfcn.h>
#include <mutex>
#include <span>
#include <vector>
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

namespace buddy {
namespace spv {
#include "spv_moe_gate_up_one.inc"
#include "spv_moe_gate_up_one_16.inc"
#include "spv_moe_gate_up_one_8.inc"
#include "spv_moe_gate_up_one_4.inc"
#include "spv_moe_down_one_8.inc"
#include "spv_moe_down_one_4.inc"
#include "spv_moe_down_one_2.inc"
#include "spv_moe_down_one_1.inc"
#include "spv_moe_gate_up_one_2.inc"
#include "spv_moe_gate_up_one_1.inc"
#include "spv_moe_quant.inc"
#include "spv_moe_down_one.inc"
#include "spv_moe_sum.inc"
}

class GpuExperts {
public:
    // up to 8 columns (a prompt batch: 8 routed experts each, one dispatch a route) or 2 (a decode step, where a
    // column pair sharing an expert is folded into one dispatch)
    static constexpr size_t max_slots = 64, max_cols = 8, rows = 512, cols = 2048, drows = 2048;
    struct Route { size_t chunk; size_t gate, up, down; uint32_t col; float coeff; };   // byte offsets in the chunk

private:
    friend class GpuLayers;   // shares this device, its loader and its buffers (src/gpu_layers.hpp)
    void* lib = nullptr;
#define VKFN(name) PFN_vk##name name = nullptr;
#define VK_FUNCTIONS(X) X(CreateInstance) X(DestroyInstance) X(EnumeratePhysicalDevices) X(GetPhysicalDeviceProperties) \
    X(GetPhysicalDeviceQueueFamilyProperties) X(GetPhysicalDeviceMemoryProperties) X(CreateDevice) X(DestroyDevice) \
    X(GetDeviceQueue) X(CreateBuffer) X(DestroyBuffer) X(GetBufferMemoryRequirements) X(AllocateMemory) X(FreeMemory) \
    X(BindBufferMemory) X(MapMemory) X(UnmapMemory) X(CreateShaderModule) X(DestroyShaderModule) X(CreateDescriptorSetLayout) \
    X(CreatePipelineLayout) X(CreateComputePipelines) X(CreateDescriptorPool) X(AllocateDescriptorSets) \
    X(UpdateDescriptorSets) X(CreateCommandPool) X(AllocateCommandBuffers) X(BeginCommandBuffer) X(EndCommandBuffer) \
    X(ResetCommandBuffer) X(CmdBindPipeline) X(CmdBindDescriptorSets) X(CmdPushConstants) X(CmdDispatch) \
    X(CmdPipelineBarrier) X(CreateFence) X(ResetFences) X(WaitForFences) X(GetFenceStatus) X(QueueSubmit) X(DeviceWaitIdle) \
    X(DestroyFence) X(DestroyCommandPool) X(DestroyDescriptorPool) X(DestroyPipeline) X(DestroyPipelineLayout) \
    X(DestroyDescriptorSetLayout) X(CreateQueryPool) X(CmdResetQueryPool) X(CmdWriteTimestamp) X(GetQueryPoolResults) X(CmdCopyBuffer) X(QueueWaitIdle)
    VK_FUNCTIONS(VKFN)
#undef VKFN
    VkInstance instance{}; VkPhysicalDevice physical{}; VkDevice device{}; VkQueue queue{}; uint32_t family = 0;
    VkPhysicalDeviceMemoryProperties memory{};
    struct Buffer { VkBuffer buffer{}; VkDeviceMemory mem{}; uint8_t* data = nullptr; size_t size = 0; };
    struct Pipe { VkDescriptorSetLayout layout{}; VkPipelineLayout pl{}; VkPipeline pipe{}; VkDescriptorSet set{}; };
    std::vector<Buffer> chunks;
    size_t slots_per_chunk = 0, stride = 0, count = 0;
    std::mutex chunk_lock;
    Buffer table, table_b, xq, xs, xsum, h, hq, hs, hsum, spans, y, parts;
    // One dispatch per routed slot with its cache chunk at a single binding: a shader that may read any of 16 slot
    // bindings ran 3x slower (gate/up 452 vs 185 us for 8 experts). Sets per slot; the chunk binding is rewritten per
    // layer. gate_a over `table` (first submission, fused use), gate_b over `table_b` (second submission).
    Pipe gate_up, quant, down, sum;
    std::array<VkDescriptorSet, max_slots> gate_a{}, gate_b{}, down_set{};
    // fused two-column steps: a slot whose expert is also routed for the other column computes that slot too
    // (partner), and the partner's own dispatches are skipped (folded); the weights are fetched once
    std::array<uint32_t, max_slots> partner{};
    std::array<uint8_t, max_slots> folded{};
    VkDescriptorPool pool{};
    VkCommandPool cpool{};
    VkCommandBuffer cmd{}, cmd_first{};
    VkFence fence{};
    bool pending = false, started = false;
    size_t n_routes = 0, n_cols = 0;
    std::vector<VkBuffer> slot_buffers;
    size_t pending_cols = 0;

    void check(VkResult r, const char* what) { require(r == VK_SUCCESS, what); }
    void destroy(Buffer& b) noexcept {
        if (b.data) UnmapMemory(device, b.mem);
        if (b.buffer) DestroyBuffer(device, b.buffer, nullptr);
        if (b.mem) FreeMemory(device, b.mem, nullptr);
        b = Buffer{};
    }
    void destroy(Pipe& p) noexcept {
        if (p.pipe) DestroyPipeline(device, p.pipe, nullptr);
        if (p.pl) DestroyPipelineLayout(device, p.pl, nullptr);
        if (p.layout) DestroyDescriptorSetLayout(device, p.layout, nullptr);
        p = Pipe{};
    }
    // (GpuLayers' objects on this device are released by process exit; the device is idle here)
    void cleanup() noexcept {
        if (device) {
            DeviceWaitIdle(device);
            if (fence) DestroyFence(device, fence, nullptr);
            if (cpool) DestroyCommandPool(device, cpool, nullptr);
            if (pool) DestroyDescriptorPool(device, pool, nullptr);
            destroy(gate_up); destroy(quant); destroy(down); destroy(sum);
            for (auto& b : chunks) destroy(b);
            for (auto b : {&table, &table_b, &xq, &xs, &xsum, &h, &hq, &hs, &hsum, &spans, &y, &parts}) destroy(*b);
            DestroyDevice(device, nullptr);
            device = VK_NULL_HANDLE;
        }
        if (instance && DestroyInstance) DestroyInstance(instance, nullptr);
        instance = VK_NULL_HANDLE;
        if (lib) dlclose(lib);
        lib = nullptr;
    }
    // Poll the fence for up to 20 ms before sleeping: the driver's sleeping wait adds ~0.7 ms of wake-up latency per
    // submission on Adreno 750 (layer bench: 1.46 ms polled vs 2.18 ms slept for 1.29 ms of GPU work).
    // Between polls the thread sleeps poll_sleep_us (BUDDY_POLL_US, default 0 = spin): spinning keeps a core busy for
    // the whole token and its power comes out of the same thermal budget as the GPU's.
    long poll_sleep_us = getenv("BUDDY_POLL_US") ? atol(getenv("BUDDY_POLL_US")) : 0;
    void wait(VkFence f) {
        auto start = std::chrono::steady_clock::now();
        for (;;) {
            VkResult r = GetFenceStatus(device, f);
            if (r == VK_SUCCESS) return;
            require(r == VK_NOT_READY, "gpu: fence status");
            if (std::chrono::steady_clock::now() - start > std::chrono::milliseconds(20)) break;
            if (poll_sleep_us > 0) { timespec ts{0, poll_sleep_us * 1000}; nanosleep(&ts, nullptr); }
        }
        check(WaitForFences(device, 1, &f, VK_TRUE, ~0ull), "gpu: wait");
    }
    Buffer make(size_t bytes) {
        Buffer b; b.size = bytes;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; bci.size = bytes; bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
            | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;   // (GpuLayers copies between them)
        check(CreateBuffer(device, &bci, nullptr, &b.buffer), "gpu experts: buffer");
        VkMemoryRequirements req; GetBufferMemoryRequirements(device, b.buffer, &req);
        const VkMemoryPropertyFlags cached = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        uint32_t t = 0;
        for (; t < memory.memoryTypeCount; t++) if ((req.memoryTypeBits >> t & 1) && (memory.memoryTypes[t].propertyFlags & cached) == cached) break;
        if (t == memory.memoryTypeCount)
            for (t = 0; t < memory.memoryTypeCount; t++)
                if ((req.memoryTypeBits >> t & 1) && (memory.memoryTypes[t].propertyFlags & 6) == 6) break;
        require(t < memory.memoryTypeCount, "gpu experts: no host-visible memory");
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; mai.allocationSize = req.size; mai.memoryTypeIndex = t;
        check(AllocateMemory(device, &mai, nullptr, &b.mem), "gpu experts: memory");
        BindBufferMemory(device, b.buffer, b.mem, 0);
        void* p = nullptr;
        check(MapMemory(device, b.mem, 0, VK_WHOLE_SIZE, 0, &p), "gpu experts: map");
        b.data = static_cast<uint8_t*>(p);
        return b;
    }
    Pipe pipeline(std::span<const uint32_t> code, uint32_t fixed, bool slot_bindings, uint32_t push) {
        Pipe p;
        VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO}; smi.codeSize = code.size_bytes(); smi.pCode = code.data();
        VkShaderModule sm; check(CreateShaderModule(device, &smi, nullptr, &sm), "gpu experts: shader");
        std::vector<VkDescriptorSetLayoutBinding> b;
        for (uint32_t i = 0; i < fixed; i++) b.push_back({i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
        if (slot_bindings) for (uint32_t i = 0; i < max_slots; i++) b.push_back({8 + i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
        VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO}; dl.bindingCount = uint32_t(b.size()); dl.pBindings = b.data();
        check(CreateDescriptorSetLayout(device, &dl, nullptr, &p.layout), "gpu experts: set layout");
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, push};
        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO}; pli.setLayoutCount = 1; pli.pSetLayouts = &p.layout;
        pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &pcr;
        check(CreatePipelineLayout(device, &pli, nullptr, &p.pl), "gpu experts: pipeline layout");
        VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", nullptr};
        cpi.layout = p.pl;
        check(CreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpi, nullptr, &p.pipe), "gpu experts: pipeline");
        DestroyShaderModule(device, sm, nullptr);
        VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO}; dai.descriptorPool = pool; dai.descriptorSetCount = 1; dai.pSetLayouts = &p.layout;
        check(AllocateDescriptorSets(device, &dai, &p.set), "gpu experts: descriptor set");
        return p;
    }
    void bind(Pipe& p, std::initializer_list<Buffer*> fixed, const std::vector<VkBuffer>* slot_buffers, VkDescriptorSet set = VK_NULL_HANDLE) {
        if (!set) set = p.set;
        std::vector<VkDescriptorBufferInfo> info;
        info.reserve(fixed.size() + max_slots);
        std::vector<VkWriteDescriptorSet> w;
        uint32_t i = 0;
        for (auto* b : fixed) info.push_back({b->buffer, 0, VK_WHOLE_SIZE});
        if (slot_buffers) for (auto vb : *slot_buffers) info.push_back({vb, 0, VK_WHOLE_SIZE});
        for (auto* b : fixed) { (void) b; VkWriteDescriptorSet x{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}; x.dstSet = set; x.dstBinding = i; x.descriptorCount = 1;
            x.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; x.pBufferInfo = &info[i]; w.push_back(x); i++; }
        if (slot_buffers) for (uint32_t s = 0; s < slot_buffers->size(); s++) {
            VkWriteDescriptorSet x{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}; x.dstSet = set; x.dstBinding = 8 + s; x.descriptorCount = 1;
            x.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; x.pBufferInfo = &info[fixed.size() + s]; w.push_back(x); }
        UpdateDescriptorSets(device, uint32_t(w.size()), w.data(), 0, nullptr);
    }
    static std::string vulkan_version(uint32_t v) {
        return std::to_string(VK_API_VERSION_MAJOR(v)) + "." + std::to_string(VK_API_VERSION_MINOR(v)) + "." + std::to_string(VK_API_VERSION_PATCH(v));
    }
    // What the GPU paths (these experts and GpuLayers, same device) need, read from the embedded SPIR-V: version 1.6
    // modules (a Vulkan 1.3 device), packed int8 dot products (the expert and K-quant/Q8_0 matrix kernels), subgroup
    // arithmetic in compute shaders (attn_split), workgroups of 512 invocations (idx_select) and up to 11 storage buffers
    // in one set (attn_prep). Shared memory (10 KiB at most, router_topk) and 128 MiB buffers are within every Vulkan
    // device's minimum limits. A software renderer (the wrong Vulkan loader) runs the kernels but is no GPU. Anything
    // missing is named in one message before the device is created: the start fails cleanly instead of failing later in
    // a pipeline or computing wrong results, and Buddy goes on to its next engine target.
    static constexpr uint32_t need_invocations = 512, need_storage_buffers = 11;
    void refuse_unusable(PFN_vkGetInstanceProcAddr get, const VkPhysicalDeviceProperties& props) {
        const std::string name = props.deviceName;
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU || name.find("llvmpipe") != std::string::npos
            || name.find("SwiftShader") != std::string::npos)
            throw std::runtime_error("gpu experts: " + name + " is a software renderer (Vulkan device type CPU), not the GPU: wrong Vulkan loader");
        if (props.deviceType != VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU && props.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)
            throw std::runtime_error("gpu experts: " + name + " is not a hardware GPU (Vulkan device type " + std::to_string(int(props.deviceType)) + ")");
        if (props.apiVersion < VK_API_VERSION_1_3)
            throw std::runtime_error("gpu experts: " + name + " offers Vulkan " + vulkan_version(props.apiVersion) + ", the GPU paths need Vulkan 1.3");
        auto features2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(get(instance, "vkGetPhysicalDeviceFeatures2"));
        auto properties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(get(instance, "vkGetPhysicalDeviceProperties2"));
        require(features2 && properties2, "gpu experts: missing vkGetPhysicalDeviceFeatures2");
        VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        VkPhysicalDeviceFeatures2 f{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2}; f.pNext = &f13;
        features2(physical, &f);
        VkPhysicalDeviceVulkan11Properties p11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES};
        VkPhysicalDeviceProperties2 p{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2}; p.pNext = &p11;
        properties2(physical, &p);
        const auto& l = props.limits;
        std::string missing;
        auto need = [&](bool ok, const std::string& what) { if (!ok) missing += (missing.empty() ? "" : ", ") + what; };
        need(f13.shaderIntegerDotProduct, "shaderIntegerDotProduct (packed int8 dot products)");
        need(p11.subgroupSupportedStages & VK_SHADER_STAGE_COMPUTE_BIT, "subgroups in compute shaders");
        constexpr VkSubgroupFeatureFlags ops = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
        need((p11.subgroupSupportedOperations & ops) == ops, "subgroup arithmetic (subgroupSupportedOperations)");
        need(l.maxComputeWorkGroupInvocations >= need_invocations && l.maxComputeWorkGroupSize[0] >= need_invocations,
             "workgroups of " + std::to_string(need_invocations) + " invocations (maxComputeWorkGroupInvocations "
             + std::to_string(l.maxComputeWorkGroupInvocations) + ", maxComputeWorkGroupSize x " + std::to_string(l.maxComputeWorkGroupSize[0]) + ")");
        need(l.maxPerStageDescriptorStorageBuffers >= need_storage_buffers && l.maxDescriptorSetStorageBuffers >= need_storage_buffers,
             std::to_string(need_storage_buffers) + " storage buffers in one shader (maxPerStageDescriptorStorageBuffers "
             + std::to_string(l.maxPerStageDescriptorStorageBuffers) + ")");
        if (!missing.empty()) throw std::runtime_error("gpu experts: " + name + " lacks what the GPU paths need: " + missing);
    }

public:
    std::string device_name;
    float timestamp_ns = 0;   // nanoseconds per GPU timestamp tick
    uint64_t submits = 0;
    double gpu_wait_seconds = 0;

    // slot_count slots of slot_stride bytes for the expert cache, in chunks of at most 128 MiB.
    GpuExperts(size_t slot_count, size_t slot_stride) : stride(slot_stride), count(slot_count) {
        require(stride && stride <= (128u << 20) && count, "gpu experts: invalid cache dimensions");
#ifdef __ANDROID__
        lib = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);   // the system loader (vendor driver), never Termux's Mesa
#else
        lib = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
#endif
        require(lib != nullptr, "gpu experts: Vulkan loader unavailable");
        auto get = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(lib, "vkGetInstanceProcAddr"));
        require(get != nullptr, "gpu experts: vkGetInstanceProcAddr");
        CreateInstance = reinterpret_cast<PFN_vkCreateInstance>(get(nullptr, "vkCreateInstance"));
        require(CreateInstance != nullptr, "gpu experts: missing vkCreateInstance");
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO}; app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ici.pApplicationInfo = &app;
        if (VkResult r = CreateInstance(&ici, nullptr, &instance); r != VK_SUCCESS) {
            // a loader older than Vulkan 1.3 may refuse the 1.3 instance itself
            uint32_t v = VK_API_VERSION_1_0;
            if (auto version = reinterpret_cast<PFN_vkEnumerateInstanceVersion>(get(nullptr, "vkEnumerateInstanceVersion"))) version(&v);
            throw std::runtime_error("gpu experts: no Vulkan instance (error " + std::to_string(int(r)) + "; the Vulkan loader offers "
                                     + vulkan_version(v) + ", the GPU paths need Vulkan 1.3)");
        }
#define VKLOAD(name) if (!name) name = reinterpret_cast<PFN_vk##name>(get(instance, "vk" #name)); require(name != nullptr, "gpu experts: missing vk" #name);
        VK_FUNCTIONS(VKLOAD)
#undef VKLOAD
        uint32_t n = 1;
        EnumeratePhysicalDevices(instance, &n, &physical);
        require(n >= 1, "gpu experts: no Vulkan device");
        VkPhysicalDeviceProperties props; GetPhysicalDeviceProperties(physical, &props);
        timestamp_ns = props.limits.timestampPeriod;
        device_name = props.deviceName;
        refuse_unusable(get, props);
        uint32_t qn = 0; GetPhysicalDeviceQueueFamilyProperties(physical, &qn, nullptr);
        std::vector<VkQueueFamilyProperties> qf(qn); GetPhysicalDeviceQueueFamilyProperties(physical, &qn, qf.data());
        while (family < qn && !(qf[family].queueFlags & VK_QUEUE_COMPUTE_BIT)) family++;
        require(family < qn, "gpu experts: no compute queue");
        float prio = 1;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}; qci.queueFamilyIndex = family; qci.queueCount = 1; qci.pQueuePriorities = &prio;
        VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES}; f13.shaderIntegerDotProduct = VK_TRUE;
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; dci.pNext = &f13; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
        check(CreateDevice(physical, &dci, nullptr, &device), "gpu experts: device");
        GetDeviceQueue(device, family, 0, &queue);
        GetPhysicalDeviceMemoryProperties(physical, &memory);
        slots_per_chunk = std::max<size_t>(1, (128u << 20) / stride);
        chunks.resize((count + slots_per_chunk - 1) / slots_per_chunk);
        table = make(max_slots * 4 * 8); table_b = make(max_slots * 4 * 8); xq = make(max_cols * cols); xs = make(max_cols * cols / 64 * 4); xsum = make(max_cols * cols / 64 * 4);
        h = make(max_slots * rows * 4); hq = make(max_slots * rows); hs = make(max_slots * rows / 64 * 4); hsum = make(max_slots * rows / 64 * 4);
        spans = make(max_cols * 2 * 4); y = make(max_cols * drows * 4);
        parts = make(max_slots * drows * 4);
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, (3 * max_slots + 4) * 8};
        VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO}; dpi.maxSets = 3 * max_slots + 4; dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps;
        check(CreateDescriptorPool(device, &dpi, nullptr, &pool), "gpu experts: pool");
        // lanes per row of the two expert kernels (BUDDY_MOE_LPR="<gate/up>,<down>"; measured on Adreno 750)
        if (const char* v = getenv("BUDDY_MOE_LPR")) { unsigned a = 0, b = 0; if (std::sscanf(v, "%u,%u", &a, &b) == 2) { lpr_gate = a; lpr_down = b; } }
        auto one_of = [](uint32_t v, std::initializer_list<uint32_t> ok) { return std::find(ok.begin(), ok.end(), v) != ok.end(); };
        require(one_of(lpr_gate, {16, 8, 4, 2, 1}) && one_of(lpr_down, {8, 4, 2, 1}), "gpu experts: lanes per row");
        using Code = std::span<const uint32_t>;
        gate_up = pipeline(lpr_gate == 16 ? Code(spv::spv_moe_gate_up_one_16) : lpr_gate == 8 ? Code(spv::spv_moe_gate_up_one_8) : lpr_gate == 4 ? Code(spv::spv_moe_gate_up_one_4)
                           : lpr_gate == 2 ? Code(spv::spv_moe_gate_up_one_2) : Code(spv::spv_moe_gate_up_one_1), 7, false, 16);
        quant = pipeline(spv::spv_moe_quant, 4, false, 8);
        down = pipeline(lpr_down == 8 ? Code(spv::spv_moe_down_one_8) : lpr_down == 4 ? Code(spv::spv_moe_down_one_4) : lpr_down == 2 ? Code(spv::spv_moe_down_one_2)
                        : Code(spv::spv_moe_down_one_1), 8, false, 16);
        sum = pipeline(spv::spv_moe_sum, 4, false, 8);
        bind(quant, {&h, &hq, &hs, &hsum}, nullptr);
        bind(sum, {&table, &spans, &parts, &y}, nullptr);
        auto alloc = [&](Pipe& p) {
            VkDescriptorSet set;
            VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO}; dai.descriptorPool = pool; dai.descriptorSetCount = 1; dai.pSetLayouts = &p.layout;
            check(AllocateDescriptorSets(device, &dai, &set), "gpu experts: descriptor set");
            return set;
        };
        for (size_t i = 0; i < max_slots; i++) {
            // the chunk binding (last) starts at `table` as a placeholder; weights() points it at the slot's chunk
            gate_a[i] = alloc(gate_up); bind(gate_up, {&table, &table, &xq, &xs, &xsum, &h, &table}, nullptr, gate_a[i]);
            gate_b[i] = alloc(gate_up); bind(gate_up, {&table_b, &table_b, &xq, &xs, &xsum, &h, &table}, nullptr, gate_b[i]);
            down_set[i] = alloc(down); bind(down, {&table, &table, &hq, &hs, &hsum, &spans, &parts, &table}, nullptr, down_set[i]);
        }
        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT; cpci.queueFamilyIndex = family;
        check(CreateCommandPool(device, &cpci, nullptr, &cpool), "gpu experts: command pool");
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; cbai.commandPool = cpool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
        check(AllocateCommandBuffers(device, &cbai, &cmd), "gpu experts: command buffer");
        check(AllocateCommandBuffers(device, &cbai, &cmd_first), "gpu experts: command buffer");
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        check(CreateFence(device, &fci, nullptr, &fence), "gpu experts: fence");
    }
    GpuExperts(const GpuExperts&) = delete;
    ~GpuExperts() { cleanup(); }
    // Host pointer of a cache slot; the chunk holding it is created on first use.
    uint8_t* slot(size_t index) {
        std::lock_guard guard(chunk_lock);
        size_t c = index / slots_per_chunk;
        require(index < count && c < chunks.size(), "gpu experts: slot outside the arena");
        if (!chunks[c].data) chunks[c] = make(std::min(slots_per_chunk, count - c * slots_per_chunk) * stride);
        return chunks[c].data + (index % slots_per_chunk) * stride;
    }
    // chunk and byte offset of a pointer returned by slot()
    std::pair<size_t, size_t> locate(const uint8_t* p) {
        std::lock_guard guard(chunk_lock);
        for (size_t c = 0; c < chunks.size(); c++)
            if (chunks[c].data && p >= chunks[c].data && p < chunks[c].data + chunks[c].size) return {c, size_t(p - chunks[c].data)};
        throw std::runtime_error("gpu experts: pointer outside the arena");
    }
    // Start the routed-expert work of one layer. x: the columns' inputs (2048 each). routes: grouped by column, in
    // routing order within a column (the down shader sums a column's slots in this order). resident[s]: the expert of
    // route s is already in the cache: its gate/up runs now (first submission) while the caller reads the others.
    // inputs, tables and spans of one layer; true when some route is resident
    bool fill(std::span<const std::vector<float>> x, std::span<const Route> routes, std::span<const uint8_t> resident) {
        require(!pending && !started && x.size() >= 1 && x.size() <= max_cols && routes.size() >= 1 && routes.size() <= max_slots
                && resident.size() == routes.size(), "gpu experts: bad submit");
        auto* q8 = reinterpret_cast<int8_t*>(xq.data);
        auto* sc = reinterpret_cast<float*>(xs.data);
        auto* sm = reinterpret_cast<int32_t*>(xsum.data);
        const size_t blocks = cols / 64;
        for (size_t c = 0; c < x.size(); c++) {
            require(x[c].size() == cols, "gpu experts: input width");
            for (size_t b = 0; b < blocks; b++) {
                auto a = packed::quantize(std::span<const float, 64>(x[c].data() + 64 * b, 64));
                int s = 0;
                for (int i = 0; i < 64; i++) { q8[c * cols + b * 64 + i] = a.q[i]; s += a.q[i]; }
                sc[c * blocks + b] = a.scale; sm[c * blocks + b] = s;
            }
        }
        auto* t = reinterpret_cast<uint32_t*>(table.data);     // first submission: slots not resident are skipped
        auto* t2 = reinterpret_cast<uint32_t*>(table_b.data);  // second submission (and down): resident slots skipped by gate_up
        auto* sp = reinterpret_cast<uint32_t*>(spans.data);
        for (size_t c = 0; c < max_cols; c++) { sp[2 * c] = 0; sp[2 * c + 1] = 0; }
        slot_buffers.assign(max_slots, VK_NULL_HANDLE);
        bool any_resident = false;
        for (size_t s = 0; s < routes.size(); s++) {
            const auto& r = routes[s];
            require(r.col < x.size(), "gpu experts: invalid column");
            if (resident[s]) {
                require(r.chunk < chunks.size() && chunks[r.chunk].buffer, "gpu experts: route chunk");
                require(r.gate % 4 == 0 && r.up % 4 == 0 && r.down % 4 == 0, "gpu experts: unaligned expert");
                slot_buffers[s] = chunks[r.chunk].buffer;
            }
            uint32_t e[8] = {0, uint32_t(r.gate / 4), 0, uint32_t(r.up / 4), 0, uint32_t(r.down / 4), r.col, 0};
            std::memcpy(&e[7], &r.coeff, 4);
            std::memcpy(&t[s * 8], e, 32);
            std::memcpy(&t2[s * 8], e, 32);
            if (resident[s]) { t2[s * 8 + 6] |= 0x80000000u; any_resident = true; }
            else t[s * 8 + 6] |= 0x80000000u;
            if (sp[2 * r.col + 1] == 0) sp[2 * r.col] = uint32_t(s);
            require(sp[2 * r.col] + sp[2 * r.col + 1] == s, "gpu experts: routes must be grouped by column");
            sp[2 * r.col + 1]++;
        }
        VkBuffer fallback = VK_NULL_HANDLE;
        for (auto b : slot_buffers) if (b) { fallback = b; break; }
        for (auto& b : slot_buffers) if (!b) b = fallback;
        n_routes = routes.size(); n_cols = x.size(); started = true;
        partner.fill(0xFFFFFFFFu); folded.fill(0);
        return any_resident;
    }
    void weights(VkDescriptorSet set, uint32_t binding, VkBuffer chunk) {
        VkDescriptorBufferInfo info{chunk, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}; w.dstSet = set; w.dstBinding = binding; w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w.pBufferInfo = &info;
        UpdateDescriptorSets(device, 1, &w, 0, nullptr);
    }
    // Last in a submission whose results the CPU reads from mapped memory once its fence is signaled.
    void host_barrier(VkCommandBuffer c) {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER}; mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        CmdPipelineBarrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    }
    void barrier(VkCommandBuffer c) {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER}; mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        CmdPipelineBarrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    }
    // gate/up + SwiGLU of the slots with want[s] (sets: gate_a or gate_b; their chunk bindings set by the caller)
    void record_gate_up(VkCommandBuffer c, const std::array<VkDescriptorSet, max_slots>& sets, std::span<const uint8_t> want) {
        CmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, gate_up.pipe);
        for (uint32_t s = 0; s < want.size(); s++) {
            if (!want[s]) continue;
            if (folded[s]) continue;
            uint32_t pa[4] = {uint32_t(rows), uint32_t(cols / 64), s, partner[s]};
            CmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, gate_up.pl, 0, 1, &sets[s], 0, nullptr);
            CmdPushConstants(c, gate_up.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pa);
            CmdDispatch(c, uint32_t(rows / (64 / lpr_gate)), 1, 1);
            if (twice) CmdDispatch(c, uint32_t(rows / (64 / lpr_gate)), 1, 1);   // (measuring: the second run finds the weights in the caches)
        }
    }
    // BUDDY_EXPERT_TWICE=1 (measuring only): every gate/up and down dispatch runs twice, the results are the same
    bool twice = getenv("BUDDY_EXPERT_TWICE") != nullptr;
    uint32_t lpr_gate = 4, lpr_down = 2;   // measured: 20.0 and 12.2 us a route against 26.8 and 16.3 with 16 and 8 lanes
    // h quantization, down per slot, weighted sum per column in rank order (after the gate/up of every slot)
    // want (optional): the routes whose down runs; with_sum false: no weighted sums (start_resident's first part)
    void record_rest(VkCommandBuffer c, size_t routes_count, size_t cols_count, const std::function<void(int)>& mark = {},
                     const std::vector<uint8_t>* want = nullptr, bool with_sum = true) {
        uint32_t pq[2] = {uint32_t(rows), uint32_t(rows / 64)};
        barrier(c);
        CmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, quant.pipe);
        CmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, quant.pl, 0, 1, &quant.set, 0, nullptr);
        CmdPushConstants(c, quant.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, pq);
        CmdDispatch(c, uint32_t(rows / 64), uint32_t(routes_count), 1);
        if (mark) mark(1);
        barrier(c);
        CmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, down.pipe);
        for (uint32_t s = 0; s < routes_count; s++) {
            if (folded[s] || (want && !(*want)[s])) continue;
            uint32_t pb[4] = {uint32_t(drows), uint32_t(rows / 64), s, partner[s]};
            CmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, down.pl, 0, 1, &down_set[s], 0, nullptr);
            CmdPushConstants(c, down.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pb);
            CmdDispatch(c, uint32_t(drows / (64 / lpr_down)), 1, 1);
            if (twice) CmdDispatch(c, uint32_t(drows / (64 / lpr_down)), 1, 1);
        }
        if (mark) mark(2);
        if (!with_sum) return;
        barrier(c);
        CmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, sum.pipe);
        CmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, sum.pl, 0, 1, &sum.set, 0, nullptr);
        for (uint32_t col = 0; col < cols_count; col++) {
            uint32_t ps[2] = {uint32_t(drows), col};
            CmdPushConstants(c, sum.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, ps);
            CmdDispatch(c, uint32_t((drows + 255) / 256), 1, 1);
        }
    }
    std::vector<uint8_t> resident_now;
    void start(std::span<const std::vector<float>> x, std::span<const Route> routes, std::span<const uint8_t> resident) {
        resident_now.assign(resident.begin(), resident.end());
        if (!fill(x, routes, resident)) return;
        for (size_t s = 0; s < routes.size(); s++) if (resident[s]) weights(gate_a[s], 6, slot_buffers[s]);
        ResetCommandBuffer(cmd_first, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        BeginCommandBuffer(cmd_first, &bi);
        record_gate_up(cmd_first, gate_a, resident);
        EndCommandBuffer(cmd_first);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cmd_first;
        check(QueueSubmit(queue, 1, &si, VK_NULL_HANDLE), "gpu experts: submit");
        submits++;
    }
    // Once every route's expert is resident: the rest of gate/up, h quantization and down + weighted sum.
    void finish(std::span<const Route> routes) {
        require(started && !pending && routes.size() == n_routes, "gpu experts: finish without start");
        // the second submission's table gets the final locations of every route (misses were placeholders)
        auto* t2 = reinterpret_cast<uint32_t*>(table_b.data);
        std::vector<uint8_t> missing(routes.size());
        for (size_t s = 0; s < routes.size(); s++) {
            const auto& r = routes[s];
            require(r.chunk < chunks.size() && chunks[r.chunk].buffer, "gpu experts: route chunk");
            require(r.gate % 4 == 0 && r.up % 4 == 0 && r.down % 4 == 0, "gpu experts: unaligned expert");
            slot_buffers[s] = chunks[r.chunk].buffer;
            t2[s * 8 + 1] = uint32_t(r.gate / 4); t2[s * 8 + 3] = uint32_t(r.up / 4); t2[s * 8 + 5] = uint32_t(r.down / 4);
            // down reads `table`: give it the final locations too (resident routes already had them)
            auto* t1 = reinterpret_cast<uint32_t*>(table.data);
            t1[s * 8 + 5] = uint32_t(r.down / 4);
            missing[s] = !resident_now[s];
            if (missing[s]) weights(gate_b[s], 6, slot_buffers[s]);
            weights(down_set[s], 7, slot_buffers[s]);
        }
        ResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        BeginCommandBuffer(cmd, &bi);
        barrier(cmd);   // orders this submission after the first one's writes to h (same queue, earlier submission)
        record_gate_up(cmd, gate_b, missing);
        record_rest(cmd, n_routes, n_cols);
        host_barrier(cmd);
        EndCommandBuffer(cmd);
        ResetFences(device, 1, &fence);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
        check(QueueSubmit(queue, 1, &si, fence), "gpu experts: submit");
        pending = true; started = false; pending_cols = n_cols; submits++;
    }
    // Fused use (GpuLayers): every route resident. prepare() writes the inputs and tables and points the slot sets at
    // their chunks; record() appends gate/up, quantization, down and the weighted sums to the caller's command buffer.
    void prepare(std::span<const std::vector<float>> x, std::span<const Route> routes) {
        std::vector<uint8_t> resident(routes.size(), 1);
        require(!pending && !started, "gpu experts: prepare while busy");
        fill(x, routes, resident);
        started = false;
        for (size_t s = 0; s < routes.size(); s++) { weights(gate_a[s], 6, slot_buffers[s]); weights(down_set[s], 7, slot_buffers[s]); }
        if (!getenv("BUDDY_NO_EXPERT_DEDUP"))
            for (size_t s = 0; s < routes.size(); s++)
                for (size_t t = s + 1; t < routes.size(); t++)
                    if (routes[s].col != routes[t].col && !folded[s] && !folded[t] && partner[s] == 0xFFFFFFFFu
                        && routes[s].chunk == routes[t].chunk && routes[s].gate == routes[t].gate) {
                        partner[s] = uint32_t(t); folded[t] = 1;
                    }
    }
    void record(VkCommandBuffer c, const std::function<void(int)>& mark = {}) {   // mark(k): after gate/up, quant, down
        if (split) {   // start_resident() ran the resident routes' gate/up: the others now, then the rest
            std::vector<uint8_t> missing(n_routes);
            for (size_t s = 0; s < n_routes; s++) missing[s] = !resident_now[s];
            record_gate_up(c, gate_b, missing);
            split = false;
            if (mark) mark(0);
            record_rest(c, n_routes, n_cols, mark, &missing);   // (the resident routes' down ran in the first part)
            return;
        }
        std::vector<uint8_t> all(n_routes, 1);
        record_gate_up(c, gate_a, all);
        if (mark) mark(0);
        record_rest(c, n_routes, n_cols, mark);
    }
    // Fused use while some experts are still being read: every route's location is final already (a missing
    // expert's cache slot is reserved before its bytes arrive), so the resident routes' gate/up go to the GPU at once
    // in their own submission (no wait) while the caller waits for the reads; record() then appends the missing
    // routes' gate/up and the rest. Same arithmetic as prepare() + record().
    void start_resident(std::span<const std::vector<float>> x, std::span<const Route> routes, std::span<const uint8_t> resident) {
        require(!pending && !started && !split, "gpu experts: start while busy");
        fill(x, routes, resident);   // table: missing routes skipped; table_b: resident ones skipped
        started = false;
        resident_now.assign(resident.begin(), resident.end());
        for (size_t s = 0; s < routes.size(); s++) {
            const auto& r = routes[s];
            require(r.chunk < chunks.size() && chunks[r.chunk].buffer, "gpu experts: route chunk");
            require(r.gate % 4 == 0 && r.up % 4 == 0 && r.down % 4 == 0, "gpu experts: unaligned expert");
            slot_buffers[s] = chunks[r.chunk].buffer;
            weights(gate_a[s], 6, slot_buffers[s]); weights(gate_b[s], 6, slot_buffers[s]); weights(down_set[s], 7, slot_buffers[s]);
        }
        if (!getenv("BUDDY_NO_EXPERT_DEDUP"))
            for (size_t s = 0; s < routes.size(); s++)
                for (size_t t = s + 1; t < routes.size(); t++)
                    if (routes[s].col != routes[t].col && !folded[s] && !folded[t] && partner[s] == 0xFFFFFFFFu
                        && routes[s].chunk == routes[t].chunk && routes[s].gate == routes[t].gate) {
                        partner[s] = uint32_t(t); folded[t] = 1;
                    }
        ResetCommandBuffer(cmd_first, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        BeginCommandBuffer(cmd_first, &bi);
        barrier(cmd_first);
        record_gate_up(cmd_first, gate_a, resident_now);
        record_rest(cmd_first, n_routes, n_cols, {}, &resident_now, false);   // their h quantized and their down too
        EndCommandBuffer(cmd_first);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cmd_first;
        check(QueueSubmit(queue, 1, &si, VK_NULL_HANDLE), "gpu experts: submit");
        submits++;
        split = true;
    }
    bool split = false;
    // After a step that failed halfway: what was submitted ends, and the next step begins anew.
    void recover() { QueueWaitIdle(queue); pending = started = split = false; }
    size_t routes_now() const { return n_routes; }
    // Wait for the submitted layer and return column c's routed sum (2048 floats, already weighted).
    std::span<const float> result(size_t c) {
        if (pending) {
            auto start = std::chrono::steady_clock::now();
            wait(fence);
            gpu_wait_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            pending = false;
        }
        require(c < pending_cols, "gpu experts: column");
        return {reinterpret_cast<const float*>(y.data) + c * drows, drows};
    }
};
}
