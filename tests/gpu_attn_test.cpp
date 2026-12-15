// SPDX-License-Identifier: Apache-2.0
// Full attention for one token on the GPU (attn_prep + attn_split + attn_merge, or attn_dense with DENSE=1) after a history of P positions built by the same
// kernels, against the engine's CPU math (SparseKeys + copies of Reference::append_kv / attention), real norm weights,
// random projections. Dense attention only (contexts up to 2048, where the indexer keeps every key).
// usage: gpu_attn_test SPV_DIR SHARD1 SHARD2 [layer=3] [positions=500]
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


static double rel(const float* a, const float* b, size_t n) {
    double d = 0, s = 0; for (size_t i = 0; i < n; i++) { d += double(a[i] - b[i]) * (a[i] - b[i]); s += double(a[i]) * a[i]; }
    return std::sqrt(d / std::max(s, 1e-30));
}
static void rope(float* t, size_t position) {
    for (int j = 0; j < 32; ++j) { float theta = float(position) * std::pow(1e7f, -float(j) / 32); t[j] = std::cos(theta); t[32 + j] = std::sin(theta); }
}
int main(int argc, char** argv) try {
    require(argc >= 4, "usage: gpu_attn_test SPV_DIR SHARD1 SHARD2 [layer] [positions]");
    const std::string dir = argv[1];
    Model m(argv[2], argv[3]);
    const int layer = argc > 4 ? atoi(argv[4]) : 3, P = argc > 5 ? atoi(argv[5]) : 500;
    require(layer % 4 == 3 && P >= 1 && P <= 32768, "full-attention layer, positions 1..32768 (sparse from 2052)");
    const std::string p = "blk." + std::to_string(layer) + ".";
    Vec wq = row(m.at(p + "attn_q_norm.weight")), wk = row(m.at(p + "attn_k_norm.weight")), wi = row(m.at(p + "indexer.k_norm.weight")), wqi = row(m.at(p + "indexer.q_norm.weight"));
    std::mt19937 rng(5); std::normal_distribution<float> g;
    Gpu gpu;
    const size_t ctx = 32768;   // the engine's window (idx_score and idx_select hold ctx / 4 groups)
    auto QG = gpu.buffer(8192 * 4), KN = gpu.buffer(512 * 4), VN = gpu.buffer(512 * 4), RAW = gpu.buffer(128 * 4), NW = gpu.buffer(640 * 4), ROPE = gpu.buffer(128 * 4);
    auto KC = gpu.buffer(ctx * 512 * 4), VC = gpu.buffer(ctx * 512 * 4), PEND = gpu.buffer(128 * 4), POOL = gpu.buffer(ctx / 4 * 128 * 4), SEL = gpu.buffer(2056 * 4), TOK = gpu.buffer(16), SC = gpu.buffer(16 * ctx * 4), IQ = gpu.buffer(512 * 4), QN = gpu.buffer(128 * 4), ISC = gpu.buffer(ctx / 4 * 4), Y = gpu.buffer(4096 * 4);
    std::memcpy(NW.p, wq.data(), 1024); std::memcpy((float*) NW.p + 256, wk.data(), 1024); std::memcpy((float*) NW.p + 512, wi.data(), 512);
    std::memset(PEND.p, 0, 512); std::memcpy(QN.p, wqi.data(), 512);
    auto P1 = gpu.pipeline(dir + "/attn_prep.spv", {&QG, &KN, &VN, &RAW, &NW, &ROPE, &KC, &VC, &PEND, &POOL, &TOK}, 4);
    const bool split = getenv("DENSE") == nullptr;
    auto PART = gpu.buffer(16 * 17 * 258 * 4);
    auto PS = gpu.pipeline(dir + "/idx_score.spv", {&IQ, &QN, &ROPE, &POOL, &TOK, &ISC}, 4);
    auto PL = gpu.pipeline(dir + "/idx_select.spv", {&ISC, &TOK, &SEL}, 4);
    auto P2 = split ? gpu.pipeline(dir + "/attn_split.spv", {&QG, &KC, &VC, &SEL, &PART, &TOK}, 12) : gpu.pipeline(dir + "/attn_dense.spv", {&QG, &KC, &VC, &SEL, &SC, &Y}, 12);
    auto YQ = gpu.buffer(4096), YS = gpu.buffer(128 * 4), YSUM = gpu.buffer(128 * 4);   // fused int8 outputs
    auto P3 = gpu.pipeline(dir + "/attn_merge.spv", {&QG, &PART, &Y, &TOK, &YQ, &YS, &YSUM}, 4);
    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; cpci.queueFamilyIndex = gpu.qi; cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool cp; ck(vkCreateCommandPool(gpu.dev, &cpci, nullptr, &cp), "cmdpool");
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; cbai.commandPool = cp; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
    VkCommandBuffer cb; ck(vkAllocateCommandBuffers(gpu.dev, &cbai, &cb), "cmdbuf");
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; VkFence fence; vkCreateFence(gpu.dev, &fci, nullptr, &fence);
    auto run = [&](uint32_t pos) {
        vkResetCommandBuffer(cb, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; vkBeginCommandBuffer(cb, &bi);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, P1.pipe); vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, P1.pl, 0, 1, &P1.ds, 0, nullptr);
        uint32_t col0 = 0; vkCmdPushConstants(cb, P1.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &col0); vkCmdDispatch(cb, 19, 1, 1);
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER}; mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        const uint32_t count = pos + 1, sparse = count / 4 > 512, n = sparse ? 2048 + count % 4 : count;
        uint32_t chunks = (n + 127) / 128;
        uint32_t tok[4] = {pos, n, sparse, chunks};   // token parameters of the indexer and split kernels
        std::memcpy(TOK.p, tok, 16);
        for (auto* k : {&PS, &PL}) {
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, k->pipe); vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, k->pl, 0, 1, &k->ds, 0, nullptr);
            uint32_t c0 = 0; vkCmdPushConstants(cb, k->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &c0); vkCmdDispatch(cb, k == &PS ? uint32_t(ctx / 4 / 256) : 1, 1, 1);
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        }
        // split kernels take the column (0) as push constant; the dense reference kernel takes {n, sel, ctx}
        uint32_t pc[3] = {split ? 0u : pos + 1, 0, split ? 0u : uint32_t(ctx)};
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, P2.pipe); vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, P2.pl, 0, 1, &P2.ds, 0, nullptr);
        vkCmdPushConstants(cb, P2.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 12, pc); vkCmdDispatch(cb, 16, split ? 17 : 1, 1);
        if (split) {
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, P3.pipe); vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, P3.pl, 0, 1, &P3.ds, 0, nullptr);
            uint32_t zero = 0; vkCmdPushConstants(cb, P3.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &zero); vkCmdDispatch(cb, 16, 1, 1);
        }
        vkEndCommandBuffer(cb);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
        vkResetFences(gpu.dev, 1, &fence); ck(vkQueueSubmit(gpu.q, 1, &si, fence), "submit"); vkWaitForFences(gpu.dev, 1, &fence, VK_TRUE, ~0ull);
    };
    // CPU state (as LayerState) and per-position checks
    SparseKeys index; Vec keys, values;
    double worst_y = 0, last_us = 0, cpu_us = 0;
    size_t sel_checks = 0, sel_bad = 0, worst_sel = 0;
    Vec y(4096);
    for (int pos = 0; pos < P; pos++) {
        Vec qg(8192), k(512), v(512), raw(128), qi(512);
        for (auto& x : qi) x = g(rng);
        std::memcpy(IQ.p, qi.data(), 2048);
        for (auto& x : qg) x = g(rng); for (auto& x : k) x = g(rng); for (auto& x : v) x = g(rng); for (auto& x : raw) x = g(rng);
        std::memcpy(QG.p, qg.data(), 8192 * 4); std::memcpy(KN.p, k.data(), 2048); std::memcpy(VN.p, v.data(), 2048); std::memcpy(RAW.p, raw.data(), 512);
        rope((float*) ROPE.p, pos); rope((float*) ROPE.p + 64, pos + 1 >= 4 ? pos + 1 - 4 : 0);
        auto t0 = std::chrono::steady_clock::now(); run(pos); last_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        auto c0 = std::chrono::steady_clock::now();
        // CPU: append_kv
        index.append(pos, raw, wi);
        for (int h = 0; h < 2; ++h) { auto head = Output(k).subspan(h * 256, 256); norm(head, wk); SparseKeys::rotate(head, pos); }
        keys.insert(keys.end(), k.begin(), k.end()); values.insert(values.end(), v.begin(), v.end());
        // CPU: attention over the indexer's selection (empty: every position)
        auto selected = index.select(pos + 1, Output(qi), wqi);
        if (!selected.empty()) {
            const uint32_t* gs = static_cast<const uint32_t*>(SEL.p);
            size_t same = 0;
            // positions the GPU picked that the CPU picked too, wherever they stand (one swapped group shifts the rest)
            for (size_t j = 0; j < selected.size(); j++) same += std::binary_search(selected.begin(), selected.end(), gs[j]);
            sel_checks++; if (same != selected.size()) { sel_bad++; worst_sel = std::max(worst_sel, selected.size() - same); }
        }
        auto offset = [&](size_t j) { return 512 * (selected.empty() ? j : selected[j]); };
        std::fill(y.begin(), y.end(), 0.f);
        Vec scores(selected.empty() ? pos + 1 : selected.size());
        for (int h = 0; h < 16; ++h) {
            auto q = Output(qg).subspan(h * 512, 256); norm(q, wq); SparseKeys::rotate(q, pos);
            size_t base = h / 8 * 256;
            for (size_t j = 0; j < scores.size(); ++j) scores[j] = dot(q, Input(keys).subspan(offset(j) + base, 256)) / 16;
            softmax(scores);
            for (size_t j = 0; j < scores.size(); ++j) for (int d = 0; d < 256; d++) y[h * 256 + d] += scores[j] * values[offset(j) + base + d];
            for (int d = 0; d < 256; d++) y[h * 256 + d] *= sigmoid(qg[h * 512 + 256 + d]);
        }
        cpu_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - c0).count();
        worst_y = std::max(worst_y, rel(y.data(), (const float*) Y.p, 4096));
    }
    printf("sparse steps %zu: selections identical in %zu (most positions picked differently in one step: %zu)\n", sel_checks, sel_checks - sel_bad, worst_sel);
    printf("layer %d, %d positions: worst y rel L2 %.2e | keys rel L2 %.2e | values %.2e | pooled index keys (%zu) rel L2 %.2e | pending %.2e | last step %.0f us\n",
           layer, P, worst_y, rel(keys.data(), (const float*) KC.p, keys.size()), rel(values.data(), (const float*) VC.p, values.size()),
           index.pooled.size() / 128, rel(index.pooled.data(), (const float*) POOL.p, index.pooled.size()), rel(index.pending.data(), (const float*) PEND.p, 128), last_us);
    // timing at this context
    std::vector<double> tt;
    for (int i = 0; i < 50; i++) { auto t0 = std::chrono::steady_clock::now(); run(P - 1); tt.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count()); }
    std::sort(tt.begin(), tt.end());
    printf("attention step at %d positions (own submission, prep + %s): median %.0f us, min %.0f us | CPU one lane, last step %.0f us\n", P, split ? "split + merge" : "dense", tt[25], tt[0], cpu_us);
    return 0;
} catch (const std::exception& e) { fprintf(stderr, "%s\n", e.what()); return 1; }
