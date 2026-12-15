// SPDX-License-Identifier: Apache-2.0
// Timing of one whole DeltaNet layer (everything except the routed experts) as ONE GPU submission of 26 dispatches,
// real weights: mix(hc_attn) -> qkv_gate/beta_alpha -> conv -> recurrence -> ssm_out -> residual -> mix(hc_ffn) ->
// router (scores + top-8) and shared expert. Each kernel was checked against the CPU separately; this measures time.
// usage: gpu_layer_bench SPV_DIR SHARD1 SHARD2 [layer=4] [reps=100]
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
        VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO}; dpi.maxSets = 128; dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps;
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
    require(argc >= 4, "usage: gpu_layer_bench SPV_DIR SHARD1 SHARD2 [layer] [reps]");
    const std::string dir = argv[1];
    Model m(argv[2], argv[3]);
    const int layer = argc > 4 ? atoi(argv[4]) : 4, reps = argc > 5 ? atoi(argv[5]) : 100;
    require(layer % 4 != 3, "DeltaNet layer expected");
    const std::string p = "blk." + std::to_string(layer) + ".";
    Gpu gpu;
    const uint32_t C = getenv("COLS") ? uint32_t(atoi(getenv("COLS"))) : 1;   // 1 or 2 columns (MTP verification)
    auto upload = [&](const Tensor& t) { auto b = gpu.buffer(t.data.size()); std::memcpy(b.p, t.data.data(), t.data.size()); return b; };
    auto floats = [&](const Vec& v) { auto b = gpu.buffer(v.size() * 4); std::memcpy(b.p, v.data(), v.size() * 4); return b; };
    auto zeros = [&](size_t bytes) { auto b = gpu.buffer(bytes); std::memset(b.p, 0, bytes); return b; };
    std::mt19937 rng(3); std::normal_distribution<float> g;
    Vec h(8192); for (auto& v : h) v = g(rng);
    auto H = gpu.buffer(2 * 8192 * 4); std::memcpy(H.p, h.data(), 8192 * 4); std::memcpy((float*) H.p + 8192, h.data(), 8192 * 4);
    // weights
    auto NW1 = floats(row(m.at(p + "hc_attn_norm.weight"))), WD1 = upload(m.at(p + "hc_attn_down_inject.weight")), WU1 = upload(m.at(p + "hc_attn_up.weight"));
    auto NW2 = floats(row(m.at(p + "hc_ffn_norm.weight"))), WD2 = upload(m.at(p + "hc_ffn_down_inject.weight")), WU2 = upload(m.at(p + "hc_ffn_up.weight"));
    auto WQ = upload(m.at(p + "attn_qkv_gate.weight")), WBA = upload(m.at(p + "ssm_beta_alpha.weight")), WO = upload(m.at(p + "ssm_out.weight"));
    const Tensor& bank = m.at(p + "ssm_conv1d.weight");
    Vec taps(8192 * 4); for (size_t i = 0; i < 8192; i++) { std::array<float, 4> t4; decode(bank, i, t4); for (int k = 0; k < 4; k++) taps[i * 4 + k] = t4[k]; }
    auto TAPS = floats(taps);
    Vec prm(64 + 128); { Vec a = row(m.at(p + "ssm_a")), dt = row(m.at(p + "ssm_dt.bias")), w = row(m.at(p + "ssm_norm.weight"));
        std::copy(a.begin(), a.end(), prm.begin()); std::copy(dt.begin(), dt.end(), prm.begin() + 32); std::copy(w.begin(), w.end(), prm.begin() + 64); }
    auto PRM = floats(prm);
    auto WR = upload(m.at(p + "ffn_gate_inp.weight")), WS = floats(row(m.at(p + "ffn_gate_inp_shexp.weight")));
    auto SG = upload(m.at(p + "ffn_gate_shexp.weight")), SU = upload(m.at(p + "ffn_up_shexp.weight")), SD = upload(m.at(p + "ffn_down_shexp.weight"));
    // activations
    auto N1 = zeros(2 * (8192 * 4)), Q1 = zeros(2 * (8192)), QS1 = zeros(2 * (1024)), QSUM1 = zeros(2 * (1024)), D1 = zeros(2 * (260 * 4)), G1 = zeros(2 * (16)), MQ1 = zeros(2 * (256)), MQS1 = zeros(2 * (32)), MQSUM1 = zeros(2 * (32)), GT1 = zeros(2 * (8192 * 4)), X1 = zeros(2 * (2048 * 4));
    auto XQ = zeros(2 * (2048)), XS = zeros(2 * (256)), XSUM = zeros(2 * (256)), Z = zeros(2 * (12288 * 4)), BA = zeros(2 * (64 * 4)), CONV = zeros(2 * (3 * 8192 * 4)), QKV = zeros(2 * (8192 * 4));
    auto M = zeros(2 * (32 * 128 * 128 * 4)), Y = zeros(2 * (4096 * 4)), YQ = zeros(2 * (4096)), YS = zeros(2 * (512)), YSUM = zeros(2 * (512)), YA = zeros(2 * (2048 * 4));
    auto N2 = zeros(2 * (8192 * 4)), Q2 = zeros(2 * (8192)), QS2 = zeros(2 * (1024)), QSUM2 = zeros(2 * (1024)), D2 = zeros(2 * (260 * 4)), G2 = zeros(2 * (16)), MQ2 = zeros(2 * (256)), MQS2 = zeros(2 * (32)), MQSUM2 = zeros(2 * (32)), GT2 = zeros(2 * (8192 * 4)), X2 = zeros(2 * (2048 * 4));
    auto SC = zeros(2 * (1024)), X2Q = zeros(2 * (2048)), X2S = zeros(2 * (256)), X2SUM = zeros(2 * (256)), RO = zeros(2 * (68)), SGo = zeros(2 * (2048)), SUo = zeros(2 * (2048)), SW = zeros(2 * (2048)), SWQ = zeros(2 * (512)), SWS = zeros(2 * (64)), SWSUM = zeros(2 * (64)), SHO = zeros(2 * (2048 * 4));
    struct Step { Gpu::Pipe pipe; std::vector<uint32_t> pc; uint32_t gx, gy; };
    std::vector<Step> steps;
    std::vector<std::string> names;
    auto add = [&](const char* shader, std::vector<Gpu::Buf*> bufs, std::vector<uint32_t> pc, uint32_t gx, uint32_t gy = 1) {
        names.push_back(shader);
        std::string file = shader;
        if (C == 2 && (file == "q4k_matvec" || file == "q5k_matvec")) file += "2";   // 2-column variants (NC=2)
        steps.push_back({gpu.pipeline(dir + "/" + file + ".spv", bufs, uint32_t(std::max<size_t>(1, pc.size()) * 4)), pc.empty() ? std::vector<uint32_t>{0} : pc, gx, gy});
    };
    add("mix_norm", {&H, &NW1, &N1, &Q1, &QS1, &QSUM1}, {}, 32, C);
    add("q8_0_matvec", {&WD1, &Q1, &QS1, &D1}, {260, 256, 2048, 260, 32, C}, 130);
    add("mix_mid", {&D1, &G1, &MQ1, &MQS1, &MQSUM1}, {260, 1}, C);
    add("q4k_matvec", {&WU1, &MQ1, &MQS1, &MQSUM1, &GT1}, {8192, 1, 4, C, 8192}, 512);
    add("mix_combine", {&N1, &GT1, &X1, &XQ, &XS, &XSUM}, {}, 8, C);
    add("q4k_matvec", {&WQ, &XQ, &XS, &XSUM, &Z}, {12288, 8, 16, C, 12288}, 3072);
    add("q8_0_matvec", {&WBA, &XQ, &XS, &BA}, {64, 64, 512, 64, 64, C}, 64);
    add("delta_conv", {&Z, &CONV, &TAPS, &QKV}, {}, 64);
    add("delta_rec", {&QKV, &Z, &BA, &PRM, &M, &M, &Y, &YQ, &YS, &YSUM}, {}, 32);
    if (C == 2) { add("delta_conv", {&Z, &CONV, &TAPS, &QKV}, {1}, 64); add("delta_rec", {&QKV, &Z, &BA, &PRM, &M, &M, &Y, &YQ, &YS, &YSUM}, {1}, 32); }
    add("q4k_matvec", {&WO, &YQ, &YS, &YSUM, &YA}, {2048, 16, 16, C, 2048}, 512);
    add("residual", {&H, &G1, &YA}, {}, 32, C);
    add("mix_norm", {&H, &NW2, &N2, &Q2, &QS2, &QSUM2}, {}, 32, C);
    add("q8_0_matvec", {&WD2, &Q2, &QS2, &D2}, {260, 256, 2048, 260, 32, C}, 130);
    add("mix_mid", {&D2, &G2, &MQ2, &MQS2, &MQSUM2}, {260, 1}, C);
    add("q4k_matvec", {&WU2, &MQ2, &MQS2, &MQSUM2, &GT2}, {8192, 1, 4, C, 8192}, 512);
    add("mix_combine", {&N2, &GT2, &X2, &X2Q, &X2S, &X2SUM}, {}, 8, C);
    add("f32_matvec", {&WR, &X2, &SC}, {256, 2048, C}, 64);
    add("router_topk", {&SC, &WS, &X2, &RO}, {}, C);
    add("q5k_matvec", {&SG, &X2Q, &X2S, &X2SUM, &SGo}, {512, 8, 16, C, 512}, 128);
    add("q5k_matvec", {&SU, &X2Q, &X2S, &X2SUM, &SUo}, {512, 8, 16, C, 512}, 128);
    add("swiglu", {&SGo, &SUo, &SW, &SWQ, &SWS, &SWSUM}, {512 * C}, 2 * C);
    add("q5k_matvec", {&SD, &SWQ, &SWS, &SWSUM, &SHO}, {2048, 2, 8, C, 2048}, 256);
    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; cpci.queueFamilyIndex = gpu.qi;
    VkCommandPool cp; ck(vkCreateCommandPool(gpu.dev, &cpci, nullptr, &cp), "cmdpool");
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; cbai.commandPool = cp; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
    VkCommandBuffer cb; ck(vkAllocateCommandBuffers(gpu.dev, &cbai, &cb), "cmdbuf");
    // TIMESTAMPS=1: a GPU timestamp after every step (per-step times; adds a little overhead)
    const bool stamps = getenv("TIMESTAMPS") != nullptr;
    VkQueryPool qp{};
    { VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO}; qpi.queryType = VK_QUERY_TYPE_TIMESTAMP; qpi.queryCount = 64; ck(vkCreateQueryPool(gpu.dev, &qpi, nullptr, &qp), "query pool"); }
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; vkBeginCommandBuffer(cb, &bi);
    if (stamps) { vkCmdResetQueryPool(cb, qp, 0, 64); vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0); }
    for (size_t i = 0; i < steps.size(); i++) {
        auto& s = steps[i];
        if (i) { VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER}; mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
                 vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr); }
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s.pipe.pipe); vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s.pipe.pl, 0, 1, &s.pipe.ds, 0, nullptr);
        vkCmdPushConstants(cb, s.pipe.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, uint32_t(s.pc.size() * 4), s.pc.data()); vkCmdDispatch(cb, s.gx, s.gy, 1);
        if (stamps) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qp, uint32_t(i + 1));
    }
    vkEndCommandBuffer(cb);
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; VkFence fence; vkCreateFence(gpu.dev, &fci, nullptr, &fence);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
    // SPIN=1: poll the fence instead of sleeping in vkWaitForFences (wake-up latency)
    const bool spin = getenv("SPIN") != nullptr;
    auto run = [&] {
        vkResetFences(gpu.dev, 1, &fence); ck(vkQueueSubmit(gpu.q, 1, &si, fence), "submit");
        if (spin) while (vkGetFenceStatus(gpu.dev, fence) == VK_NOT_READY) {}
        else vkWaitForFences(gpu.dev, 1, &fence, VK_TRUE, ~0ull);
    };
    run();
    std::vector<double> tt;
    // GAP_US: idle time (CPU spinning, GPU idle) before each timed submission, as between layers in the engine
    const double gap = getenv("GAP_US") ? atof(getenv("GAP_US")) : 0;
    for (int i = 0; i < reps; i++) {
        std::memcpy(H.p, h.data(), 8192 * 4);
        if (gap > 0) { auto g0 = std::chrono::steady_clock::now(); while (std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - g0).count() < gap) {} }
        auto t0 = std::chrono::steady_clock::now(); run(); tt.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
    }
    std::sort(tt.begin(), tt.end());
    // CPU: the same matrix work with the engine's matvec (gguf_dot, worker lanes), DeltaNet recurrence left out
    gguf_dot::enabled = true;
    auto mixcpu = [&](const std::string& tag) {
        Vec w = row(m.at(p + tag + "_norm.weight")), nn = h;
        for (size_t j = 0; j < 8192; j += 2048) norm(Output(nn).subspan(j, 2048), Input(w).subspan(j, 2048));
        Vec dd = matvec(m.at(p + tag + "_down_inject.weight"), nn); dd.resize(256); for (auto& v : dd) v = silu(v * 0.25f);
        Vec gt = matvec(m.at(p + tag + "_up.weight"), dd); Vec x(2048, 0.f); for (int k = 0; k < 8192; k++) x[k % 2048] += 0.25f * nn[k] * sigmoid(gt[k]);
        return x;
    };
    std::vector<double> ct;
    for (int i = 0; i < 20; i++) {
        auto t0 = std::chrono::steady_clock::now();
        Vec x1 = mixcpu("hc_attn"); Vec z = matvec(m.at(p + "attn_qkv_gate.weight"), x1); Vec ba = matvec(m.at(p + "ssm_beta_alpha.weight"), x1);
        Vec y(4096, 0.01f); Vec ya = matvec(m.at(p + "ssm_out.weight"), y);
        Vec x2 = mixcpu("hc_ffn"); Vec sc = matvec(m.at(p + "ffn_gate_inp.weight"), x2);
        Vec sg = matvec(m.at(p + "ffn_gate_shexp.weight"), x2), su = matvec(m.at(p + "ffn_up_shexp.weight"), x2);
        for (size_t k = 0; k < sg.size(); k++) sg[k] = su[k] * silu(sg[k]);
        Vec sd = matvec(m.at(p + "ffn_down_shexp.weight"), sg);
        ct.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() + 0 * (z[0] + ba[0] + ya[0] + sc[0] + sd[0]));
    }
    std::sort(ct.begin(), ct.end());
    size_t bytes = 0; for (const char* n : {"hc_attn_down_inject", "hc_attn_up", "attn_qkv_gate", "ssm_beta_alpha", "ssm_out", "hc_ffn_down_inject", "hc_ffn_up", "ffn_gate_inp", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"}) bytes += m.at(p + n + ".weight").data.size();
    printf("weights read per layer %.1f MB | CPU same matrix work (no recurrence) median %.0f us, min %.0f us\n", bytes / 1e6, ct[ct.size() / 2], ct[0]);
    if (stamps) {
        VkPhysicalDeviceProperties pr; vkGetPhysicalDeviceProperties(gpu.pd, &pr);
        std::vector<uint64_t> ts(steps.size() + 1);
        vkGetQueryPoolResults(gpu.dev, qp, 0, uint32_t(ts.size()), ts.size() * 8, ts.data(), 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        for (size_t i = 0; i < steps.size(); i++) printf("  step %2zu %-12s %7.1f us\n", i, names[i].c_str(), (ts[i + 1] - ts[i]) * pr.limits.timestampPeriod / 1e3);
        printf("  GPU total %.1f us\n", (ts.back() - ts[0]) * pr.limits.timestampPeriod / 1e3);
    }
    auto* ro = static_cast<const uint32_t*>(RO.p);
    printf("layer %d: %zu dispatches in one submission: median %.0f us, min %.0f us, p90 %.0f us | router picked %u %u %u %u %u %u %u %u\n",
           layer, steps.size(), tt[tt.size() / 2], tt[0], tt[tt.size() * 9 / 10], ro[0], ro[1], ro[2], ro[3], ro[4], ro[5], ro[6], ro[7]);
    return 0;
} catch (const std::exception& e) { fprintf(stderr, "%s\n", e.what()); return 1; }
