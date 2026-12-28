// SPDX-License-Identifier: Apache-2.0
#pragma once
// The routed experts of one layer for a whole layer-major prompt chunk, in one submission: each expert runs once over
// all the chunk's tokens routed to it (moe_gate_up_group, moe_down_group: TC tokens a workgroup, its weights fetched
// once for them), then every token's weighted sum in rank order (moe_sum_group). On GpuExperts' device and cache chunks.
#include "gpu_experts.hpp"
#include "workers.hpp"

namespace buddy {
namespace spv {
#include "spv_moe_gate_up_group.inc"
#include "spv_moe_down_group.inc"
#include "spv_moe_sum_group.inc"
}

class ExpertChunks {
public:
    struct Routing { std::array<uint32_t, 8> ids; std::array<float, 8> coeff; float share; };
    using Buffer = GpuExperts::Buffer;
    struct Inputs { Buffer q, scale, sum; };

private:
    GpuExperts& g;
    static constexpr uint32_t group_tc = 4, group_wg = 128;   // TC and WG of the group shaders
    const size_t most;                          // tokens
    GpuExperts::Pipe gate_up, down, sum, quant, quant_turned;
    struct Variant { VkPipeline gate_up{}, down{}; };
    std::map<uint32_t, Variant> variants;       // by encoding
    // x as int8 by token, plain and (allocated for weights that take them) rotated; L: the routes sorted by expert; C:
    // coefficients; h and its int8 form, the experts' outputs and the tokens' sums
    std::array<Inputs, 2> X;
    Buffer L, C, H, HQ, HS, HSUM, PART, Y;
    VkDescriptorPool pool{};
    std::vector<std::array<VkDescriptorSet, 3>> sets;   // by cache chunk: gate/up of plain and of rotated inputs, down
    VkCommandBuffer cmd{};
    VkFence fence{};
    VkQueryPool stamps{};
    bool have_inputs(size_t basis) const { return X[basis].q.data != nullptr; }

    void barrier() {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER}; mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        const VkPipelineStageFlags st = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
        g.CmdPipelineBarrier(cmd, st, st, 0, 1, &mb, 0, nullptr, 0, nullptr);
    }
    VkDescriptorSet expert_set(size_t chunk, size_t which) {
        require(chunk < g.chunks.size() && g.chunks[chunk].buffer, "gpu layers: expert chunk");
        if (sets.size() <= chunk) sets.resize(chunk + 1);
        auto& s = sets[chunk][which];
        if (!s) {
            const auto& pipe = which == 2 ? down : gate_up;
            VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO}; dai.descriptorPool = pool; dai.descriptorSetCount = 1; dai.pSetLayouts = &pipe.layout;
            g.check(g.AllocateDescriptorSets(g.device, &dai, &s), "gpu layers: descriptor set");
            if (which == 2) g.bind(down, {&L, &HQ, &HS, &HSUM, &PART, &g.chunks[chunk]}, nullptr, s);
            else g.bind(gate_up, {&L, &X[which].q, &X[which].scale, &X[which].sum, &H, &g.chunks[chunk]}, nullptr, s);
        }
        return s;
    }

public:
    double phase[4] = {};   // seconds of gate/up, quantization, down, sums (timed)

    // For the expert types g supports by now (GpuExperts::support).
    ExpertChunks(GpuExperts& gpu, size_t most_tokens, bool timed) : g(gpu), most(most_tokens) {
        const size_t T = most, R = T * 8;
        gate_up = g.pipeline(spv::spv_moe_gate_up_group, 6, false, 24); down = g.pipeline(spv::spv_moe_down_group, 6, false, 24);
        sum = g.pipeline(spv::spv_moe_sum_group, 3, false, 4); quant = g.pipeline(spv::spv_moe_quant, 4, false, 8);
        for (auto& [e, unused] : g.variants) {
            (void) unused;
            if (e == block2) { variants[e] = {gate_up.pipe, down.pipe}; continue; }
            const auto k = ExpertKernels::of(e);
            variants[e] = {g.compile(k.gate_up_group, gate_up.pl), g.compile(k.down_group, down.pl)};
        }
        for (size_t basis = 0; basis < (g.signs.empty() ? 1u : 2u); basis++)
            X[basis] = {g.make(T * 2048), g.make(T * 32 * 4), g.make(T * 32 * 4)};
        L = g.make(R * 4); C = g.make(R * 4);
        H = g.make(R * 512 * 4); HQ = g.make(R * 512); HS = g.make(R * 8 * 4); HSUM = g.make(R * 8 * 4);
        PART = g.make(R * 2048 * 4); Y = g.make(T * 2048 * 4);
        const uint32_t n_sets = uint32_t(3 * g.chunks.size());
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 6 * n_sets};
        VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO}; dpi.maxSets = n_sets; dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps;
        g.check(g.CreateDescriptorPool(g.device, &dpi, nullptr, &pool), "gpu layers: chunk pool");
        g.bind(quant, {&H, &HQ, &HS, &HSUM}, nullptr);
        g.bind(sum, {&C, &PART, &Y}, nullptr);
        if (g.quant_turned.pipe) {
            quant_turned = g.pipeline(spv::spv_moe_quant_rotate, 4, false, 72);
            g.bind(quant_turned, {&H, &HQ, &HS, &HSUM}, nullptr);
        }
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; cbai.commandPool = g.cpool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
        g.check(g.AllocateCommandBuffers(g.device, &cbai, &cmd), "gpu layers: chunk command buffer");
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        g.check(g.CreateFence(g.device, &fci, nullptr, &fence), "gpu layers: chunk fence");
        if (timed) {
            VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO}; qpi.queryType = VK_QUERY_TYPE_TIMESTAMP; qpi.queryCount = 5;
            g.check(g.CreateQueryPool(g.device, &qpi, nullptr, &stamps), "gpu layers: chunk query pool");
        }
    }
    ExpertChunks(const ExpertChunks&) = delete;   // (its objects on the device are released by process exit, as GpuLayers')

    static constexpr size_t shared_from = 64;   // tokens
    // The tokens' inputs (2048 each) as the kernels read them: plain, rotated or both. Every token's are its own, and a
    // rotation takes seven times as long as quantizing: from shared_from tokens the workers share them.
    static void inputs(std::span<const float* const> x, std::span<const int8_t> signs, std::array<bool, 2> reads, std::array<Inputs, 2>& to) {
        auto some = [&](size_t begin, size_t end) {   // as GpuExperts::fill
            for (size_t t = begin; t < end; t++) {
                std::span<const float> in(x[t], 2048);
                if (reads[0]) GpuExperts::quantize(in, t, to[0].q, to[0].scale, to[0].sum);
                if (reads[1]) GpuExperts::rotate_quantize(in, signs, t, to[1].q, to[1].scale, to[1].sum);
            }
        };
        if (reads[1] && x.size() >= shared_from && !serial_rows) workers().parallel(x.size(), some);
        else some(0, x.size());
    }

    // Every token's routed sum, [token][2048], after run()
    const Buffer& sums() const { return Y; }

    // x: the tokens' FFN inputs (2048 each); r: their routing; where[id]: the expert's place and types (only the ids r
    // names). recorded(): called when the inputs are ready and the commands follow. Returns the seconds waited.
    double run(std::span<const float* const> x, std::span<const Routing> r, const std::array<GpuExperts::Route, 256>& where, const std::function<void()>& recorded = {}) {
        const size_t T = r.size(), blocks = 2048 / 64;
        require(T > 0 && T <= most && x.size() == T, "gpu layers: chunk experts");
        std::array<uint32_t, 256> count{}, first{}, next{};
        for (auto& ro : r) for (int k = 0; k < 8; k++) { require(ro.ids[k] < 256, "gpu router id"); count[ro.ids[k]]++; }
        for (size_t e = 1; e < 256; e++) first[e] = first[e - 1] + count[e - 1];
        next = first;
        std::array<bool, 2> reads{};   // plain, rotated inputs
        std::vector<uint32_t> order;   // the experts, those of one encoding together
        const GpuExperts::Route* any = nullptr;
        for (auto& [encoding, unused] : variants) {
            (void) unused;
            for (uint32_t e = 0; e < 256; e++) if (count[e] && (where[e].type & ~rotated_inputs) == encoding) order.push_back(e);
        }
        size_t named = 0;
        for (size_t e = 0; e < 256; e++) {
            if (!count[e]) continue;
            const auto& w = where[e];
            named++;
            if (!any) any = &w;
            require(w.gate % 4 == 0 && w.up % 4 == 0 && w.down % 4 == 0, "gpu layers: unaligned expert");
            require(w.down_type == any->down_type, "gpu layers: a layer's down matrices differ in type");
            reads[GpuExperts::turned(w.type)] = true;
        }
        require(order.size() == named && variants.contains(any->down_type & ~rotated_inputs), "gpu layers: expert type not prepared");
        const bool turn = GpuExperts::turned(any->down_type);
        require(!reads[1] || have_inputs(1), "gpu layers: rotation not prepared");
        inputs(x, g.signs, reads, X);
        auto* list = reinterpret_cast<uint32_t*>(L.data);
        auto* co = reinterpret_cast<float*>(C.data);
        for (size_t t = 0; t < T; t++)
            for (int k = 0; k < 8; k++) { uint32_t e = r[t].ids[k]; list[next[e]++] = uint32_t(t * 8 + k); co[t * 8 + k] = r[t].coeff[k]; }
        if (recorded) recorded();
        g.ResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        g.BeginCommandBuffer(cmd, &bi);
        if (stamps) { g.CmdResetQueryPool(cmd, stamps, 0, 5); g.CmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, stamps, 0); }
        auto mark = [&](uint32_t q) { if (stamps) g.CmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, stamps, q); };
        barrier();
        auto matrices = [&](bool is_down) {
            const auto& base = is_down ? down : gate_up;
            VkPipeline bound = VK_NULL_HANDLE;
            for (uint32_t e : order) {
                const auto& w = where[e];
                const auto& v = variants.at((is_down ? w.down_type : w.type) & ~rotated_inputs);
                const VkPipeline pipe = is_down ? v.down : v.gate_up;
                const uint32_t height = is_down ? 2048 : 512;
                if (bound != pipe) g.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bound = pipe);
                VkDescriptorSet ds = expert_set(w.chunk, is_down ? 2 : GpuExperts::turned(w.type) ? 1 : 0);
                uint32_t pc[6] = {height, uint32_t(is_down ? 512 / 64 : blocks), first[e], count[e],
                                  uint32_t((is_down ? w.down : w.gate) / 4), is_down ? 0u : uint32_t(w.up / 4)};
                g.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, base.pl, 0, 1, &ds, 0, nullptr);
                g.CmdPushConstants(cmd, base.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 24, pc);
                g.CmdDispatch(cmd, (height + group_wg - 1) / group_wg, (count[e] + group_tc - 1) / group_tc, 1);
            }
        };
        matrices(false);
        mark(1);
        barrier();
        g.record_quant(cmd, quant, quant_turned, turn, uint32_t(T * 8));
        mark(2);
        barrier();
        matrices(true);
        mark(3);
        barrier();
        uint32_t rows = 2048;
        g.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sum.pipe);
        g.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sum.pl, 0, 1, &sum.set, 0, nullptr);
        g.CmdPushConstants(cmd, sum.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &rows);
        g.CmdDispatch(cmd, 2048 / 256, uint32_t(T), 1);
        mark(4);
        g.host_barrier(cmd);
        g.EndCommandBuffer(cmd);
        g.ResetFences(g.device, 1, &fence);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
        g.check(g.QueueSubmit(g.queue, 1, &si, fence), "gpu layers: chunk experts submit");
        auto start = std::chrono::steady_clock::now();
        g.wait(fence);
        const double waited = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        if (stamps) {
            uint64_t q[5];
            g.check(g.GetQueryPoolResults(g.device, stamps, 0, 5, sizeof q, q, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT), "gpu layers: chunk stamps");
            for (int k = 0; k < 4; k++) phase[k] += (q[k + 1] - q[k]) * double(g.timestamp_ns) * 1e-9;
        }
        return waited;
    }
};
}
