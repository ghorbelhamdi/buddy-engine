// SPDX-License-Identifier: Apache-2.0
// Routed experts of one layer on the GPU (shaders/moe_gate_up, moe_quant, moe_down) against the engine's CPU path,
// on real BME1 2-bit experts from an overlay. One submission: gate+up+SwiGLU, quantize h, down + weighted sum.
// usage: gpu_moe_test SPV_DIR SHARD1 SHARD2 OVERLAY [layer=5] [reps=50]
// Android: link against the system Vulkan loader (patchelf --replace-needed libvulkan.so.1 libvulkan.so).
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
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1024};
        VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO}; dpi.maxSets = 64; dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps;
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

static Gpu::Pipe bda_override_a, bda_override_b;
static bool use_override = false;
int main(int argc, char** argv) try {
    require(argc >= 5, "usage: gpu_moe_test SPV_DIR SHARD1 SHARD2 OVERLAY [layer] [reps]");
    const std::string dir = argv[1];
    Model m(argv[2], argv[3], argv[4]);
    const int layer = argc > 5 ? atoi(argv[5]) : 5, reps = argc > 6 ? atoi(argv[6]) : 50;
    auto bank = bank_for(m, layer);
    require(bank.gate->packed() && bank.up->packed() && bank.down->packed(), "layer experts must come from the 2-bit overlay");
    const size_t rows = bank.gate->dim[1], cols = bank.gate->dim[0], drows = bank.down->dim[1];   // 512, 2048, 2048
    const uint32_t xblocks = uint32_t(cols / 64), hblocks = uint32_t(rows / 64);
    std::mt19937 rng(11);
    std::normal_distribution<float> g;
    Vec x(cols); for (auto& v : x) v = g(rng);
    std::vector<int> ids{3, 17, 42, 99, 128, 177, 200, 251};
    Vec coeff(8); for (auto& c : coeff) c = g(rng); softmax(coeff);

    // CPU reference: the engine's packed path (same per-64 int8 activation quantization), rank order.
    Vec ref(drows, 0.f);
    gguf_dot::enabled = true;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 8; i++) {
        Batch in{x};
        Batch gt = project(*bank.gate, in, ids[i]), up = project(*bank.up, in, ids[i]);
        for (size_t r = 0; r < rows; r++) up[0][r] *= silu(gt[0][r]);
        Batch y = project(*bank.down, up, ids[i]);
        for (size_t r = 0; r < drows; r++) ref[r] += coeff[i] * y[0][r];
    }
    double cpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    Gpu gpu;
    // Pack the 8 experts' gate, up, down slices (as an arena would hold them) into one buffer.
    auto slice = [&](const Tensor& t, int id, size_t n) { return t.data.subspan(size_t(id) * n * t.stride, n * t.stride); };
    size_t total = 0;
    for (int i = 0; i < 8; i++) total += slice(*bank.gate, ids[i], rows).size() + slice(*bank.up, ids[i], rows).size() + slice(*bank.down, ids[i], drows).size();
    const bool bda = std::getenv("BDA") && *std::getenv("BDA") == '1';
    auto W = gpu.buffer(total, bda), T = gpu.buffer(8 * 32), X = gpu.buffer(cols), XS = gpu.buffer(xblocks * 4), XSUM = gpu.buffer(xblocks * 4);
    auto H = gpu.buffer(8 * rows * 4), HQ = gpu.buffer(8 * rows), HS = gpu.buffer(8 * hblocks * 4), HSUM = gpu.buffer(8 * hblocks * 4);
    auto S = gpu.buffer(8), Y = gpu.buffer(drows * 4);
    size_t off = 0;
    auto* tw = static_cast<uint32_t*>(T.p);
    for (int i = 0; i < 8; i++) {
        uint32_t o[3];
        Bytes parts[3] = {slice(*bank.gate, ids[i], rows), slice(*bank.up, ids[i], rows), slice(*bank.down, ids[i], drows)};
        for (int k = 0; k < 3; k++) { std::memcpy((uint8_t*) W.p + off, parts[k].data(), parts[k].size()); o[k] = uint32_t(off / 4); off += parts[k].size(); }
        tw[i * 4] = o[0]; tw[i * 4 + 1] = o[1]; tw[i * 4 + 2] = 0; std::memcpy(&tw[i * 4 + 3], &coeff[i], 4);
    }
    auto* xq = static_cast<int8_t*>(X.p);
    for (uint32_t b = 0; b < xblocks; b++) {
        auto a = packed::quantize(std::span<const float, 64>(x.data() + 64 * b, 64));
        int sum = 0;
        for (int c = 0; c < 64; c++) { xq[b * 64 + c] = a.q[c]; sum += a.q[c]; }
        static_cast<float*>(XS.p)[b] = a.scale; static_cast<int*>(XSUM.p)[b] = sum;
    }
    // moe_down reads the down offset at T[slot*4]: a second table with down offsets
    auto TD = gpu.buffer(8 * 16);
    auto* td = static_cast<uint32_t*>(TD.p);
    for (int i = 0; i < 8; i++) { td[i * 4] = tw[i * 4] + uint32_t((slice(*bank.gate, ids[i], rows).size() + slice(*bank.up, ids[i], rows).size()) / 4); td[i * 4 + 3] = tw[i * 4 + 3]; }
    static_cast<uint32_t*>(S.p)[0] = 0; static_cast<uint32_t*>(S.p)[1] = 8;
    Gpu::Buf TB = gpu.buffer(8 * 32);
    if (bda) {
        // table of 64-bit addresses: per slot gate, up, down, then (column, coefficient bits)
        VkBufferDeviceAddressInfo ai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO}; ai.buffer = W.b;
        const uint64_t base = vkGetBufferDeviceAddress(gpu.dev, &ai);
        auto* tb = static_cast<uint64_t*>(TB.p);
        for (int i = 0; i < 8; i++) {
            tb[i * 4] = base + uint64_t(tw[i * 4]) * 4; tb[i * 4 + 1] = base + uint64_t(tw[i * 4 + 1]) * 4; tb[i * 4 + 2] = base + uint64_t(td[i * 4]) * 4;
            uint32_t colcoeff[2] = {0, tw[i * 4 + 3]}; std::memcpy(&tb[i * 4 + 3], colcoeff, 8);
        }
    }
    const bool sw = std::getenv("SW") && *std::getenv("SW") == '1';
    const bool one = std::getenv("ONE") && *std::getenv("ONE") == '1';   // per-slot dispatches, one weight binding each
    const bool arr = sw || one || (std::getenv("ARR") && *std::getenv("ARR") == '1');
    // ARR: experts spread over 4 chunk buffers (expert i in chunk i % 4), addressed by (chunk, word offset)
    std::vector<Gpu::Buf> chunkbufs;
    Gpu::Buf TA = gpu.buffer(8 * 32);
    if (arr) {
        std::vector<size_t> used(4, 0);
        for (int c = 0; c < 4; c++) chunkbufs.push_back(gpu.buffer(total));
        auto* ta = static_cast<uint32_t*>(TA.p);
        for (int i = 0; i < 8; i++) {
            int c = i % 4;
            Bytes parts[3] = {slice(*bank.gate, ids[i], rows), slice(*bank.up, ids[i], rows), slice(*bank.down, ids[i], drows)};
            for (int k = 0; k < 3; k++) {
                std::memcpy((uint8_t*) chunkbufs[c].p + used[c], parts[k].data(), parts[k].size());
                ta[(i * 4 + k) * 2] = uint32_t(c); ta[(i * 4 + k) * 2 + 1] = uint32_t(used[c] / 4); used[c] += parts[k].size();
            }
            ta[(i * 4 + 3) * 2] = 0; ta[(i * 4 + 3) * 2 + 1] = tw[i * 4 + 3];
        }
    }
    std::vector<Gpu::Buf*> cps; for (auto& c : chunkbufs) cps.push_back(&c);
    std::vector<Gpu::Buf*> sps; for (int i = 0; i < 16 && sw; i++) sps.push_back(&chunkbufs[i % 4]);   // the shader declares 16 slot bindings
    std::vector<Gpu::Pipe> gu_one, dn_one;
    Gpu::Buf PARTS = gpu.buffer(16 * 2048 * 4);
    Gpu::Pipe sum_one{};
    if (one) {
        for (int i = 0; i < 8; i++) {
            gu_one.push_back(gpu.pipeline(dir + "/moe_gate_up_one.spv", {&TA, &TA, &X, &XS, &XSUM, &H, &chunkbufs[i % 4]}, 12));
            dn_one.push_back(gpu.pipeline(dir + "/moe_down_one.spv", {&TA, &TA, &HQ, &HS, &HSUM, &S, &PARTS, &chunkbufs[i % 4]}, 12));
        }
        sum_one = gpu.pipeline(dir + "/moe_sum.spv", {&TA, &S, &PARTS, &Y}, 8);
    }
    if (sw) {
        auto A2 = gpu.pipeline(dir + "/moe_gate_up_sw.spv", {&TA, &TA, &X, &XS, &XSUM, &H}, 8, {}, sps);
        auto B2 = gpu.pipeline(dir + "/moe_down_sw.spv", {&TA, &TA, &HQ, &HS, &HSUM, &S, &Y}, 12, {}, sps);
        bda_override_a = A2; bda_override_b = B2; use_override = true;
    } else if (arr) {
        auto A2 = gpu.pipeline(dir + "/moe_gate_up_arr.spv", {&TA, &TA, &X, &XS, &XSUM, &H}, 8, cps);
        auto B2 = gpu.pipeline(dir + "/moe_down_arr.spv", {&TA, &TA, &HQ, &HS, &HSUM, &S, &Y}, 12, cps);
        bda_override_a = A2; bda_override_b = B2; use_override = true;
    }
    auto A = bda ? gpu.pipeline(dir + "/moe_gate_up_bda.spv", {&TB, &TB, &X, &XS, &XSUM, &H}, 8) : gpu.pipeline(dir + "/moe_gate_up.spv", {&W, &T, &X, &XS, &XSUM, &H}, 8);
    if (use_override) { A = bda_override_a; }
    auto Qp = gpu.pipeline(dir + "/moe_quant.spv", {&H, &HQ, &HS, &HSUM}, 8);
    auto B = bda ? gpu.pipeline(dir + "/moe_down_bda.spv", {&TB, &TB, &HQ, &HS, &HSUM, &S, &Y}, 12) : gpu.pipeline(dir + "/moe_down.spv", {&W, &TD, &HQ, &HS, &HSUM, &S, &Y}, 12);
    if (use_override) B = bda_override_b;

    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; cpci.queueFamilyIndex = gpu.qi;
    VkCommandPool cp; ck(vkCreateCommandPool(gpu.dev, &cpci, nullptr, &cp), "cmdpool");
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; cbai.commandPool = cp; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
    VkCommandBuffer cb; ck(vkAllocateCommandBuffers(gpu.dev, &cbai, &cb), "cmdbuf");
    VkQueryPool qp{};
    { VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO}; qpi.queryType = VK_QUERY_TYPE_TIMESTAMP; qpi.queryCount = 4; ck(vkCreateQueryPool(gpu.dev, &qpi, nullptr, &qp), "query pool"); }
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; vkBeginCommandBuffer(cb, &bi);
    vkCmdResetQueryPool(cb, qp, 0, 4); vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
    auto barrier = [&] {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER}; mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    };
    // GATE_UP_ROWS / DOWN_ROWS: rows per workgroup of the gate/up and down kernels under test (4 and 8 by default)
    const uint32_t gate_up_rows = getenv("GATE_UP_ROWS") ? atoi(getenv("GATE_UP_ROWS")) : 4, down_rows = getenv("DOWN_ROWS") ? atoi(getenv("DOWN_ROWS")) : 8;
    uint32_t pa[2] = {uint32_t(rows), xblocks}, pq[2] = {uint32_t(rows), hblocks}, pb[3] = {uint32_t(drows), hblocks, 0};
    if (one) for (uint32_t i = 0; i < 8; i++) {
        uint32_t pc[3] = {uint32_t(rows), xblocks, i};
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, gu_one[i].pipe); vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, gu_one[i].pl, 0, 1, &gu_one[i].ds, 0, nullptr);
        vkCmdPushConstants(cb, gu_one[i].pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 12, pc); vkCmdDispatch(cb, uint32_t(rows / 4), 1, 1);
    } else {
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, A.pipe); vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, A.pl, 0, 1, &A.ds, 0, nullptr);
    vkCmdPushConstants(cb, A.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, pa); vkCmdDispatch(cb, uint32_t(rows / gate_up_rows), 8, 1);
    }
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qp, 1);
    barrier();
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, Qp.pipe); vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, Qp.pl, 0, 1, &Qp.ds, 0, nullptr);
    vkCmdPushConstants(cb, Qp.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, pq); vkCmdDispatch(cb, hblocks, 8, 1);
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qp, 2);
    barrier();
    if (one) {
        for (uint32_t i = 0; i < 8; i++) {
            uint32_t pc[3] = {uint32_t(drows), hblocks, i};
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, dn_one[i].pipe); vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, dn_one[i].pl, 0, 1, &dn_one[i].ds, 0, nullptr);
            vkCmdPushConstants(cb, dn_one[i].pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 12, pc); vkCmdDispatch(cb, uint32_t(drows / 8), 1, 1);
        }
        barrier();
        uint32_t pc[2] = {uint32_t(drows), 0};
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, sum_one.pipe); vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, sum_one.pl, 0, 1, &sum_one.ds, 0, nullptr);
        vkCmdPushConstants(cb, sum_one.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, pc); vkCmdDispatch(cb, uint32_t((drows + 255) / 256), 1, 1);
    } else {
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, B.pipe); vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, B.pl, 0, 1, &B.ds, 0, nullptr);
    vkCmdPushConstants(cb, B.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 12, pb); vkCmdDispatch(cb, uint32_t(drows / down_rows), 1, 1);
    }
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qp, 3);
    vkEndCommandBuffer(cb);
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; VkFence fence; vkCreateFence(gpu.dev, &fci, nullptr, &fence);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
    auto run = [&] { vkResetFences(gpu.dev, 1, &fence); ck(vkQueueSubmit(gpu.q, 1, &si, fence), "submit"); vkWaitForFences(gpu.dev, 1, &fence, VK_TRUE, ~0ull); };
    run();
    const float* y = static_cast<const float*>(Y.p);
    double dot_ry = 0, rr = 0, yy = 0, maxd = 0;
    for (size_t r = 0; r < drows; r++) { dot_ry += double(ref[r]) * y[r]; rr += double(ref[r]) * ref[r]; yy += double(y[r]) * y[r]; maxd = std::max(maxd, double(std::abs(ref[r] - y[r]))); }
    std::vector<double> t;
    for (int i = 0; i < reps; i++) { auto a = std::chrono::steady_clock::now(); run(); t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count()); }
    std::sort(t.begin(), t.end());
    {
        VkPhysicalDeviceProperties pr; vkGetPhysicalDeviceProperties(gpu.pd, &pr);
        double best[3] = {1e9, 1e9, 1e9};
        for (int i = 0; i < 20; i++) {
            run(); uint64_t ts[4];
            vkGetQueryPoolResults(gpu.dev, qp, 0, 4, sizeof ts, ts, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
            for (int k = 0; k < 3; k++) best[k] = std::min(best[k], (ts[k + 1] - ts[k]) * pr.limits.timestampPeriod / 1e3);
        }
        double gu_bytes = 0, d_bytes = 0;
        for (int i = 0; i < 8; i++) { gu_bytes += 2.0 * slice(*bank.gate, ids[i], rows).size(); d_bytes += slice(*bank.down, ids[i], drows).size(); }
        printf("GPU time (best of 20): gate/up %.1f us (%.1f GB/s), quant %.1f us, down %.1f us (%.1f GB/s)\n",
               best[0], gu_bytes / best[0] / 1e3, best[1], best[2], d_bytes / best[2] / 1e3);
    }
    { uint64_t hsh = 1469598103934665603ull; auto* yb = static_cast<const uint8_t*>(Y.p);
      for (size_t i = 0; i < drows * 4; i++) hsh = (hsh ^ yb[i]) * 1099511628211ull;
      printf("output hash %016llx\n", (unsigned long long) hsh); }
    printf("%s | ", one ? "one binding per dispatch" : sw ? "slot bindings" : arr ? "chunk array" : bda ? "addresses" : "descriptors");
    printf("layer %d, 8 experts (%zu x %zu gate/up, %zu x %zu down), weights %.2f MB\n", layer, rows, cols, drows, rows, total / 1e6);
    printf("cosine %.7f, rel L2 %.2e, max |diff| %.2e (ref norm %.3f)\n", dot_ry / std::sqrt(rr * yy), std::sqrt(std::max(0.0, rr + yy - 2 * dot_ry) / rr), maxd, std::sqrt(rr));
    printf("GPU one submit (3 dispatches): median %.0f us, min %.0f us | CPU packed path single thread: %.0f us\n", t[t.size() / 2], t[0], cpu_ms * 1000);
    return 0;
} catch (const std::exception& e) { fprintf(stderr, "%s\n", e.what()); return 1; }
