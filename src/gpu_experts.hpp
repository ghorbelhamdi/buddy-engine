// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <functional>
// Routed experts on the GPU (Vulkan, Adreno 750 measured): the expert cache lives in <= 128 MiB host-visible
// storage buffers ("chunks"), one routed (column, expert) pair per fixed binding (8 + slot), three dispatches in one
// submission: gate+up+SwiGLU (moe_gate_up_sw), int8 quantization of h (moe_quant), down + weighted sum in routing
// order (moe_down_sw). Same integer arithmetic as the CPU packed path (int8 activations per 64, 2-bit codes);
// only float summation order differs. The kernels read the 2-bit blocks in place: the codes are masked straight into
// packed int8 dot products with the int8 inputs (no unpacked copy), and the lanes of a row combine in shared memory.
// Experts in the smaller encodings (FORMAT.md) have kernels of their own (moe_*_row), one pipeline an encoding, over
// the same bindings. Weights stored for rotated inputs get them: x is rotated here before it is quantized (columns
// c + max_cols of the inputs), h on the GPU (moe_quant_rotate).
#include "packed.hpp"
#include <chrono>
#include <dlfcn.h>
#include <map>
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
#include "spv_moe_quant_rotate.inc"
#include "spv_moe_gate_up_plane2.inc"
#include "spv_moe_gate_up_plane2_pair.inc"
#include "spv_moe_down_plane2.inc"
#include "spv_moe_down_plane2_pair.inc"
#include "spv_moe_gate_up_group_plane2.inc"
#include "spv_moe_down_group_plane2.inc"
#include "spv_moe_gate_up_trit.inc"
#include "spv_moe_gate_up_trit_pair.inc"
#include "spv_moe_down_trit.inc"
#include "spv_moe_down_trit_pair.inc"
#include "spv_moe_gate_up_group_trit.inc"
#include "spv_moe_down_group_trit.inc"
#include "spv_moe_gate_up_five.inc"
#include "spv_moe_gate_up_five_pair.inc"
#include "spv_moe_down_five.inc"
#include "spv_moe_down_five_pair.inc"
#include "spv_moe_gate_up_group_five.inc"
#include "spv_moe_down_group_five.inc"
}
// The kernels of an encoding other than block2.
struct ExpertKernels {
    using Code = std::span<const uint32_t>;
    Code gate_up, gate_up_pair, down, down_pair, gate_up_group, down_group;   // (group: prompts)
    static ExpertKernels of(uint32_t encoding) {
#define BUDDY_KERNELS(e) return {spv::spv_moe_gate_up_##e, spv::spv_moe_gate_up_##e##_pair, spv::spv_moe_down_##e, spv::spv_moe_down_##e##_pair, \
        spv::spv_moe_gate_up_group_##e, spv::spv_moe_down_group_##e};
        if (encoding == plane2) BUDDY_KERNELS(plane2)
        if (encoding == trit) BUDDY_KERNELS(trit)
        if (encoding == five) BUDDY_KERNELS(five)
#undef BUDDY_KERNELS
        throw std::runtime_error("gpu experts: no kernels for this expert encoding");
    }
};

class GpuExperts {
public:
    // up to 8 columns (a prompt batch: 8 routed experts each, one dispatch a route) or 2 (a decode step, where a
    // column pair sharing an expert is folded into one dispatch)
    static constexpr size_t max_slots = 64, max_cols = 8, rows = 512, cols = 2048, drows = 2048;
    // byte offsets in the chunk; the types of gate and up (one for both) and of down, as in the overlay
    struct Route { size_t chunk; size_t gate, up, down; uint32_t col; float coeff; uint32_t type = block2, down_type = block2; };
    // Cache slots of one size. Slots are numbered through the pools in order.
    struct Pool { size_t count, stride; };
    static bool turned(uint32_t type) { return type & rotated_inputs; }

private:
    friend class GpuLayers;   // shares this device, its loader and its buffers (src/gpu_layers.hpp)
    friend class ExpertChunks;   // (src/gpu_expert_chunks.hpp)
    friend struct ExpertSubmit;   // (tests/gpu_overlay_test.cpp)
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
    std::vector<Buffer> chunks;   // the first pool's, then the second's
    std::vector<Pool> pools;
    static size_t per_chunk(const Pool& p) { return std::max<size_t>(1, (128u << 20) / p.stride); }
    static size_t chunks_of(const Pool& p) { return (p.count + per_chunk(p) - 1) / per_chunk(p); }
    std::mutex chunk_lock;
    Buffer table, table_b, xq, xs, xsum, h, hq, hs, hsum, spans, y, parts;
    // One dispatch per routed slot with its cache chunk at a single binding: a shader that may read any of 16 slot
    // bindings ran 3x slower (gate/up 452 vs 185 us for 8 experts). Sets per slot; the chunk binding is rewritten per
    // layer. gate_a over `table` (first submission, fused use), gate_b over `table_b` (second submission).
    Pipe gate_up, quant, down, sum;
    // The pipelines of each encoding in use: alone, and for a slot with a partner. block2's are gate_up and down.
    struct Variant { std::array<VkPipeline, 2> gate_up{}, down{}; uint32_t gate_groups = 0, down_groups = 0; };
    std::map<uint32_t, Variant> variants;
    Pipe quant_turned;                          // moe_quant_rotate, for down weights stored for rotated inputs
    std::vector<int8_t> signs;                  // of the rotation of x
    std::array<uint32_t, 16> h_signs{};         // and of h, a bit each
    std::array<uint32_t, max_slots> route_type{}, route_down{};
    bool h_turned = false;                      // this step's downs take rotated inputs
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
            for (auto& [e, v] : variants) if (e != block2)
                for (auto p : {v.gate_up[0], v.gate_up[1], v.down[0], v.down[1]}) if (p) DestroyPipeline(device, p, nullptr);
            destroy(gate_up); destroy(quant); destroy(quant_turned); destroy(down); destroy(sum);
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
    VkPipeline compile(std::span<const uint32_t> code, VkPipelineLayout pl) {
        VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO}; smi.codeSize = code.size_bytes(); smi.pCode = code.data();
        VkShaderModule sm; check(CreateShaderModule(device, &smi, nullptr, &sm), "gpu experts: shader");
        VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", nullptr};
        cpi.layout = pl;
        VkPipeline pipe{};
        VkResult r = CreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpi, nullptr, &pipe);
        DestroyShaderModule(device, sm, nullptr);
        check(r, "gpu experts: pipeline");
        return pipe;
    }
    Pipe pipeline(std::span<const uint32_t> code, uint32_t fixed, bool slot_bindings, uint32_t push) {
        Pipe p;
        std::vector<VkDescriptorSetLayoutBinding> b;
        for (uint32_t i = 0; i < fixed; i++) b.push_back({i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
        if (slot_bindings) for (uint32_t i = 0; i < max_slots; i++) b.push_back({8 + i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
        VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO}; dl.bindingCount = uint32_t(b.size()); dl.pBindings = b.data();
        check(CreateDescriptorSetLayout(device, &dl, nullptr, &p.layout), "gpu experts: set layout");
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, push};
        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO}; pli.setLayoutCount = 1; pli.pSetLayouts = &p.layout;
        pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &pcr;
        check(CreatePipelineLayout(device, &pli, nullptr, &p.pl), "gpu experts: pipeline layout");
        p.pipe = compile(code, p.pl);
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

    // Slots for the expert cache, in chunks of at most 128 MiB of one slot size.
    explicit GpuExperts(std::vector<Pool> slot_pools) : pools(std::move(slot_pools)) {
        require(!pools.empty(), "gpu experts: invalid cache dimensions");
        for (auto& p : pools) require(p.stride && p.stride <= (128u << 20) && p.count, "gpu experts: invalid cache dimensions");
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
        size_t n_chunks = 0;
        for (auto& p : pools) n_chunks += chunks_of(p);
        chunks.resize(n_chunks);
        // inputs: columns 0 .. max_cols - 1 as they are, then the same ones rotated
        table = make(max_slots * 4 * 8); table_b = make(max_slots * 4 * 8); xq = make(2 * max_cols * cols); xs = make(2 * max_cols * cols / 64 * 4); xsum = make(2 * max_cols * cols / 64 * 4);
        h = make(max_slots * rows * 4); hq = make(max_slots * rows); hs = make(max_slots * rows / 64 * 4); hsum = make(max_slots * rows / 64 * 4);
        spans = make(max_cols * 2 * 4); y = make(max_cols * drows * 4);
        parts = make(max_slots * drows * 4);
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, (3 * max_slots + 16) * 8};
        VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO}; dpi.maxSets = 3 * max_slots + 16; dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps;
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
        variants[block2] = {{gate_up.pipe, gate_up.pipe}, {down.pipe, down.pipe}, uint32_t(rows / (64 / lpr_gate)), uint32_t(drows / (64 / lpr_down))};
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
    // The signs of the input rotation, for x (2048) and h (512). Before support() of a type that needs them.
    void rotation(std::span<const int8_t> wide, std::span<const int8_t> narrow) {
        require(wide.size() == cols && narrow.size() == rows, "gpu experts: rotation signs");
        signs.assign(wide.begin(), wide.end());
        h_signs.fill(0);
        for (size_t i = 0; i < rows; i++) if (narrow[i] < 0) h_signs[i / 32] |= 1u << (i % 32);
    }
    // Get the kernels for experts of these types ready, or say why they can't run here.
    void support(uint32_t gate_type, uint32_t down_type) {
        for (uint32_t type : {gate_type, down_type}) {
            const uint32_t e = type & ~rotated_inputs;
            require(e == block2 || e == plane2 || e == trit || e == five, "--gpu-experts needs experts in one of the encodings the GPU reads (an overlay of 2-bit, ternary or five-level experts)");
            require(!turned(type) || ((e == trit || e == five) && !signs.empty()), "gpu experts: rotated weights without their signs");
            if (variants.contains(e)) continue;
            const auto k = ExpertKernels::of(e);
            auto& v = variants[e];
            v.gate_up = {compile(k.gate_up, gate_up.pl), compile(k.gate_up_pair, gate_up.pl)};   // (4 lanes a row)
            v.down = {compile(k.down, down.pl), compile(k.down_pair, down.pl)};                   // (2)
            v.gate_groups = uint32_t(rows / 16); v.down_groups = uint32_t(drows / 32);
        }
        if (turned(down_type) && !quant_turned.pipe) {
            quant_turned = pipeline(spv::spv_moe_quant_rotate, 4, false, 72);
            bind(quant_turned, {&h, &hq, &hs, &hsum}, nullptr);
        }
    }
    // Host pointer of a cache slot; the chunk holding it is created on first use.
    uint8_t* slot(size_t index) {
        std::lock_guard guard(chunk_lock);
        size_t first = 0;
        for (auto& p : pools) {
            if (index < p.count) {
                const size_t per = per_chunk(p), part = index / per;
                auto& c = chunks.at(first + part);
                if (!c.data) c = make(std::min(per, p.count - part * per) * p.stride);
                return c.data + (index % per) * p.stride;
            }
            index -= p.count; first += chunks_of(p);
        }
        throw std::runtime_error("gpu experts: slot outside the arena");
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
        std::array<uint8_t, max_cols> plain{}, rotated{};   // what the routes of a column read
        for (size_t s = 0; s < routes.size(); s++) {
            const auto& r = routes[s];
            require(r.col < x.size(), "gpu experts: invalid column");
            require(variants.contains(r.type & ~rotated_inputs) && variants.contains(r.down_type & ~rotated_inputs), "gpu experts: expert type not prepared");
            route_type[s] = r.type; route_down[s] = r.down_type;
            (turned(r.type) ? rotated : plain)[r.col] = 1;
            require(turned(r.down_type) == turned(routes[0].down_type), "gpu experts: down weights in two bases");
        }
        h_turned = turned(routes[0].down_type);
        for (size_t c = 0; c < x.size(); c++) {
            require(x[c].size() == cols, "gpu experts: input width");
            if (plain[c]) quantize(x[c], c, xq, xs, xsum);
            if (rotated[c]) rotate_quantize(x[c], signs, c + max_cols, xq, xs, xsum);
        }
        auto* t = reinterpret_cast<uint32_t*>(table.data);     // first submission: slots not resident are skipped
        auto* t2 = reinterpret_cast<uint32_t*>(table_b.data);  // second submission (and down): resident slots skipped by gate_up
        auto* sp = reinterpret_cast<uint32_t*>(spans.data);
        for (size_t c = 0; c < max_cols; c++) { sp[2 * c] = 0; sp[2 * c + 1] = 0; }
        slot_buffers.assign(max_slots, VK_NULL_HANDLE);
        bool any_resident = false;
        for (size_t s = 0; s < routes.size(); s++) {
            const auto& r = routes[s];
            if (resident[s]) {
                require(r.chunk < chunks.size() && chunks[r.chunk].buffer, "gpu experts: route chunk");
                require(r.gate % 4 == 0 && r.up % 4 == 0 && r.down % 4 == 0, "gpu experts: unaligned expert");
                slot_buffers[s] = chunks[r.chunk].buffer;
            }
            uint32_t e[8] = {0, uint32_t(r.gate / 4), 0, uint32_t(r.up / 4), 0, uint32_t(r.down / 4), turned(r.type) ? r.col + uint32_t(max_cols) : r.col, 0};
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
    // One column of expert inputs as the kernels read them: int8 by blocks of 64 in natural order, scale and sum of each.
    static void quantize(std::span<const float> x, size_t column, Buffer& q, Buffer& scale, Buffer& sum) {
        for (size_t b = 0; b < cols / 64; b++) {
            const size_t i = column * (cols / 64) + b;
            reinterpret_cast<float*>(scale.data)[i] = packed::quantize_sum(std::span<const float, 64>(x.data() + 64 * b, 64),
                reinterpret_cast<int8_t*>(q.data) + 64 * i, reinterpret_cast<int32_t*>(sum.data)[i]);
        }
    }
    static void rotate_quantize(std::span<const float> x, std::span<const int8_t> signs, size_t column, Buffer& q, Buffer& scale, Buffer& sum) {
        alignas(16) std::array<float, cols> v;
        std::copy(x.begin(), x.end(), v.begin());
        packed::rotate(v, signs);
        quantize(v, column, q, scale, sum);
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
    // One dispatch a slot with want[s] (sets: gate_a, gate_b or down_set; their chunk bindings set by the caller), the
    // slots of one pipeline together.
    void record_slots(VkCommandBuffer c, bool is_down, const std::array<VkDescriptorSet, max_slots>& sets, std::span<const uint8_t> want) {
        const Pipe& base = is_down ? down : gate_up;
        struct Item { VkPipeline pipe; uint32_t groups, slot; };
        std::array<Item, max_slots> items;
        size_t n = 0;
        for (uint32_t s = 0; s < want.size(); s++) {
            if (!want[s] || folded[s]) continue;
            const auto& v = variants.at((is_down ? route_down : route_type)[s] & ~rotated_inputs);
            const bool pair = partner[s] != 0xFFFFFFFFu;
            items[n++] = is_down ? Item{v.down[pair], v.down_groups, s} : Item{v.gate_up[pair], v.gate_groups, s};
        }
        VkPipeline bound = VK_NULL_HANDLE;
        for (size_t i = 0; i < n; i++) {
            if (!items[i].pipe) continue;   // (done with an earlier one)
            const VkPipeline pipe = items[i].pipe;
            for (size_t k = i; k < n; k++) {
                if (items[k].pipe != pipe) continue;
                items[k].pipe = VK_NULL_HANDLE;
                const uint32_t s = items[k].slot;
                if (bound != pipe) CmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, bound = pipe);
                uint32_t push[4] = {uint32_t(is_down ? drows : rows), uint32_t((is_down ? rows : cols) / 64), s, partner[s]};
                CmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, base.pl, 0, 1, &sets[s], 0, nullptr);
                CmdPushConstants(c, base.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, push);
                CmdDispatch(c, items[k].groups, 1, 1);
                if (twice) CmdDispatch(c, items[k].groups, 1, 1);   // (measuring: the second run finds the weights in the caches)
            }
        }
    }
    // h (one row of 512 a route) as int8 blocks, rotated first when `turn`: `plain` and `rotating` have the same bindings
    void record_quant(VkCommandBuffer c, const Pipe& plain, const Pipe& rotating, bool turn, uint32_t routes_count) const {
        const Pipe& p = turn ? rotating : plain;
        require(p.pipe != VK_NULL_HANDLE, "gpu experts: rotation not prepared");
        struct { uint32_t rows, blocks; std::array<uint32_t, 16> signs; } push{uint32_t(rows), uint32_t(rows / 64), h_signs};
        CmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
        CmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, p.pl, 0, 1, &p.set, 0, nullptr);
        CmdPushConstants(c, p.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, turn ? 72 : 8, &push);
        if (turn) CmdDispatch(c, routes_count, 1, 1);
        else CmdDispatch(c, uint32_t(rows / 64), routes_count, 1);
    }
    // BUDDY_EXPERT_TWICE=1 (measuring only): every gate/up and down dispatch runs twice, the results are the same
    bool twice = getenv("BUDDY_EXPERT_TWICE") != nullptr;
    uint32_t lpr_gate = 4, lpr_down = 2;   // measured: 20.0 and 12.2 us a route against 26.8 and 16.3 with 16 and 8 lanes
    // h quantization, down per slot, weighted sum per column in rank order (after the gate/up of every slot)
    // want (optional): the routes whose down runs; with_sum false: no weighted sums (start_resident's first part)
    void record_rest(VkCommandBuffer c, size_t routes_count, size_t cols_count, const std::function<void(int)>& mark = {},
                     const std::vector<uint8_t>* want = nullptr, bool with_sum = true) {
        barrier(c);
        record_quant(c, quant, quant_turned, h_turned, uint32_t(routes_count));   // (h itself is only read: a step with misses does this twice)
        if (mark) mark(1);
        barrier(c);
        if (want) record_slots(c, true, down_set, *want);
        else { std::vector<uint8_t> all(routes_count, 1); record_slots(c, true, down_set, all); }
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
        record_slots(cmd_first, false, gate_a, resident);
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
        record_slots(cmd, false, gate_b, missing);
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
            record_slots(c, false, gate_b, missing);
            split = false;
            if (mark) mark(0);
            record_rest(c, n_routes, n_cols, mark, &missing);   // (the resident routes' down ran in the first part)
            return;
        }
        std::vector<uint8_t> all(n_routes, 1);
        record_slots(c, false, gate_a, all);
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
        record_slots(cmd_first, false, gate_a, resident_now);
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
