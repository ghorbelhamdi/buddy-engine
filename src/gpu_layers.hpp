// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <map>
#include <thread>
#include <future>
// Everything of a layer except the routed experts on the GPU, one submission per layer: stream mixing (hc_attn),
// DeltaNet or full attention, residual, stream mixing (hc_ffn), router (top 8 + softmax + shared gate) and the shared
// expert. The caller runs the routed experts (GpuExperts, same device); the next submission adds
// share * shared + routed, times the hc_ffn gains, to the streams, which live in a host-visible buffer.
// One column (decode) or two (MTP verification: the last token and the draft at the next position). Matrix kernels
// read each weight once for both columns. The draft column's DeltaNet step writes scratch state and the indexer's
// pending key after column 0 is saved: verified() keeps or drops the draft by copies at the next submission.
// Recurrent and KV state stay on the GPU; upload()/download() move them from/to the CPU's LayerState.
// Each kernel was checked against the CPU path on real weights (tests/gpu_*_test.cpp).
#include "gpu_experts.hpp"
#include "forward.hpp"
#include <array>
#include <string>

namespace buddy {
namespace spv {
#include "spv_mix_norm.inc"
#include "spv_q8_0_matvec.inc"
#include "spv_mix_mid.inc"
#include "spv_q4k_matvec.inc"
#include "spv_q5k_matvec.inc"
#include "spv_q4k_matvec2.inc"
#include "spv_q5k_matvec2.inc"
#include "spv_f32_matvec2.inc"
#include "spv_q4k_matvec3.inc"
#include "spv_q5k_matvec3.inc"
#include "spv_q5k_matvec4.inc"
#include "spv_f32_matvec3.inc"
#include "spv_f32_matvec4.inc"
#include "spv_q4k_matvec5.inc"
#include "spv_q5k_matvec5.inc"
#include "spv_f32_matvec5.inc"
#include "spv_q4k_matvec6.inc"
#include "spv_q5k_matvec6.inc"
#include "spv_f32_matvec6.inc"
#include "spv_q4k_matvec8.inc"
#include "spv_q4k_matvec4.inc"
#include "spv_q5k_matvec8.inc"
#include "spv_f32_matvec8.inc"
#include "spv_q8_0_matvec8.inc"
#include "spv_prompt_q4.inc"
#include "spv_prompt_q5.inc"
#include "spv_prompt_q5_pairs.inc"
#include "spv_prompt_q5_short.inc"
#include "spv_prompt_q8.inc"
#include "spv_prompt_f32.inc"
#include "spv_q4k_matvec_wide.inc"
#include "spv_q5k_matvec_wide.inc"
#include "spv_mix_combine.inc"
#include "spv_quant32.inc"
#include "spv_delta_conv.inc"
#include "spv_delta_rec.inc"
#include "spv_delta_conv8.inc"
#include "spv_delta_rec8.inc"
#include "spv_delta_finish.inc"
#include "spv_residual.inc"
#include "spv_f32_matvec.inc"
#include "spv_router_topk.inc"
#include "spv_swiglu.inc"
#include "spv_attn_prep.inc"
#include "spv_attn_split.inc"
#include "spv_attn_merge.inc"
#include "spv_ffn_combine.inc"
#include "spv_draft_pairs.inc"
#include "spv_draft_sum.inc"
#include "spv_idx_q.inc"
#include "spv_idx_score.inc"
#include "spv_idx_select.inc"
#include "spv_moe_gate_up_group.inc"
#include "spv_attn_split_heads.inc"
#include "spv_attn_prompt.inc"
#ifndef SPLIT_HPW
#define SPLIT_HPW 4
#endif
#include "spv_moe_down_group.inc"
#include "spv_moe_sum_group.inc"
}

class GpuLayers {
public:
    static constexpr size_t positions = Reference::gpu_positions;   // whole context: dense up to 2051 keys, then sparse
    struct Routing { std::array<uint32_t, 8> ids; std::array<float, 8> coeff; float share; };

private:
    using Buffer = GpuExperts::Buffer;
    GpuExperts& g;
    // Columns a recorded step can have: 1, 2 to max_drafts + 1 (a verification: the last token and its drafts), a prompt
    // batch of 8 and optionally one of 32.
    static constexpr size_t max_drafts = verify_columns - 1, modes = verify_columns + 2;
    struct Kernel { VkDescriptorSetLayout layout{}; VkPipelineLayout pl{}; VkPipeline pipe{}; uint32_t bindings = 0, push = 0; };
    // a dispatch, or (k == nullptr) a buffer copy src -> dst
    struct Step { const Kernel* k; VkDescriptorSet set; std::array<uint32_t, 10> pc; uint32_t gx, gy; const Buffer* src = nullptr; const Buffer* dst = nullptr; uint32_t gz = 1; };
    struct Layer {
        bool full = false;
        std::vector<Buffer> weights;
        std::vector<std::string> names;
        Buffer conv, memory, keys, values, pending, pooled;   // state
        // while a step verifies drafts: the recurrent state after draft column k + 1, the indexer's open group after column k
        std::array<Buffer, max_drafts> conv_s, memory_s, pending_s;
        std::array<std::vector<Step>, modes> steps;   // by mode(columns)
    };
    VkDescriptorPool pool{};
    VkCommandBuffer cmd{};                          // per call: fix-ups, routed experts, residual add
    std::array<std::array<VkCommandBuffer, 41>, modes> recorded{};   // [mode(columns)][layer, head = 40], recorded once (no head for a batch)
    // A verification pair's full-attention layers with attn_split_heads instead of attn_split, for long contexts:
    // measured from a 3778-token prompt 4.1 against 6.0 ms a run, but slower with a short one (fewer workgroups).
    std::array<std::array<VkCommandBuffer, 40>, modes> recorded_long{};
    static constexpr size_t long_from = 1024;   // keys before the pair from which recorded_long is used
    size_t pos_now = 0;
    VkFence fence{};
    VkQueryPool stamps{};   // BUDDY_GPU_STAMPS=1: GPU time of each submission (start, after experts, end)
    Kernel k_mix_norm, k_q8, k_mix_mid, k_q4k, k_q5k, k_mix_combine, k_quant, k_conv, k_rec, k_residual, k_f32, k_topk,
        k_swiglu, k_prep, k_split, k_merge, k_combine, k_pairs, k_dsum, k_q4k2, k_q5k2, k_f322, k_q4kw, k_q5kw, k_iq, k_iscore, k_isel,
        k_q4k3, k_q5k3, k_f323, k_q5k4, k_f324, k_q4k8, k_q5k8, k_f328, k_q88, k_q4k4, k_splith, k_q4k5, k_q5k5, k_f325, k_q4k6, k_q5k6, k_f326, k_prompt, k_tile4, k_tile5, k_tile5_short, k_tile8, k_tilef, k_conv8, k_rec8, k_finish;
    // Columns of a prompt batch: every one a real token, all kept (no draft column, no scratch state). The weights are
    // read once for all of them, which is what makes reading a prompt faster than writing.
    const uint32_t MC = uint32_t(gpu_chunk_batch);
    static size_t mode(size_t C) { return C <= verify_columns ? C - 1 : C == gpu_batch ? verify_columns : verify_columns + 1; }
    static bool verifies(size_t C) { return C >= 2 && C <= verify_columns; }
    const Kernel& f32_kernel(uint32_t C) const { return C > gpu_batch ? k_tilef : C == gpu_batch ? k_f328 : C == 6 ? k_f326 : C == 5 ? k_f325 : C == 4 ? k_f324 : C == 3 ? k_f323 : C == 2 ? k_f322 : k_f32; }
    VkDescriptorSet combine_set{}, chunk_combine{};
    Buffer CY;   // routed sums for a tile (g.y holds eight columns)
    Buffer& chunk_y() { return MC > gpu_batch ? CY : g.y; }
    std::array<Layer, 40> layers;
    Layer head_layer;                      // output_hc mixing + vocabulary projection (output.weight in row chunks)
    Layer draft_layer;                     // MTP draft head: nextn.hc_head mixing of HD + the same vocabulary projection
    Buffer HD;                             // draft streams (8192)
    VkCommandBuffer draft_cmd{};
    // MTP draft block (blk.40) on the GPU: input pairs -> eh_proj -> mixing -> full attention (own KV state) -> mixing ->
    // router + shared expert (pre); routed experts (8 dispatches each for gate/up/down from the uploaded expert tensors,
    // recorded per draft); then the draft head. observe: keys/values of a committed token only.
    Layer draft_block;
    std::vector<Step> draft_pre, draft_observe;
    VkCommandBuffer pre_cmd{}, observe_cmd{}, observe_group_cmd{};
    struct DraftInput { Buffer e, previous, rope, tok; };
    std::array<DraftInput, gpu_batch> draft_inputs8;
    std::vector<Step> observe_group;
    Buffer E, HPREV, P, PQ, PS, PSUM, EG, EU, ES, ESQ, ESS, ESSUM, ED, DY;
    struct ExpertPart { size_t first = 0, count = 0; std::array<VkDescriptorSet, 3> sets{}; };   // gate, up, down
    std::vector<ExpertPart> expert_parts;
    VkDescriptorSet swiglu_set{}, dsum_set{}, dcombine_set{};
    bool draft_ready = false;
    std::vector<Buffer> logit_parts;
    std::vector<size_t> part_rows;
    // activations for up to MC columns, shared by all layers (one layer runs at a time)
    Buffer H, N1, Q1, QS1, QSUM1, D1, G1, MQ1, MQS1, MQSUM1, GT1, X1, XQ, XS, XSUM, Z, BA, QKV, Y, YQ, YS, YSUM, YA;
    Buffer N2, Q2, QS2, QSUM2, D2, G2, MQ2, MQS2, MQSUM2, GT2, X2, SC, RO, X2Q, X2S, X2SUM, SGo, SUo, SW, SWQ, SWS, SWSUM, SHO;
    Buffer QG, KN, VN, RAW, ROPE, PART, TOK;   // TOK: per column {pos, n, sel, chunks}
    Buffer SCP, ROP;
    Buffer IQ, ISC, SEL;   // sparse attention indexer: queries [col][512], group scores [col][4096], selection [col][2056]   // next layer's router applied to this layer's FFN input: expert prediction for prefetching
    static constexpr int none = -1;
    int fixup = none;          // drafts the last verification accepted, until their state is in place
    size_t fixup_drafts = 0;   // of how many
    size_t cols_now = 1;

    Kernel kernel(std::span<const uint32_t> code, uint32_t bindings, uint32_t push) {
        Kernel k; k.bindings = bindings; k.push = push;
        VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO}; smi.codeSize = code.size_bytes(); smi.pCode = code.data();
        VkShaderModule sm; g.check(g.CreateShaderModule(g.device, &smi, nullptr, &sm), "gpu layers: shader");
        std::vector<VkDescriptorSetLayoutBinding> b;
        for (uint32_t i = 0; i < bindings; i++) b.push_back({i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
        VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO}; dl.bindingCount = bindings; dl.pBindings = b.data();
        g.check(g.CreateDescriptorSetLayout(g.device, &dl, nullptr, &k.layout), "gpu layers: set layout");
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, push};
        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO}; pli.setLayoutCount = 1; pli.pSetLayouts = &k.layout;
        pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &pcr;
        g.check(g.CreatePipelineLayout(g.device, &pli, nullptr, &k.pl), "gpu layers: pipeline layout");
        VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", nullptr};
        cpi.layout = k.pl;
        g.check(g.CreateComputePipelines(g.device, VK_NULL_HANDLE, 1, &cpi, nullptr, &k.pipe), "gpu layers: pipeline");
        g.DestroyShaderModule(g.device, sm, nullptr);
        return k;
    }
    VkDescriptorSet set(const Kernel& k, std::initializer_list<const Buffer*> bufs, VkDescriptorPool from = VK_NULL_HANDLE) {
        require(bufs.size() == k.bindings, "gpu layers: binding count");
        VkDescriptorSet s;
        VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO}; dai.descriptorPool = from ? from : pool; dai.descriptorSetCount = 1; dai.pSetLayouts = &k.layout;
        g.check(g.AllocateDescriptorSets(g.device, &dai, &s), "gpu layers: descriptor set");
        std::vector<VkDescriptorBufferInfo> info;
        for (auto* b : bufs) info.push_back({b->buffer, 0, VK_WHOLE_SIZE});
        std::vector<VkWriteDescriptorSet> w;
        for (uint32_t i = 0; i < info.size(); i++) {
            VkWriteDescriptorSet x{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}; x.dstSet = s; x.dstBinding = i; x.descriptorCount = 1;
            x.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; x.pBufferInfo = &info[i]; w.push_back(x);
        }
        g.UpdateDescriptorSets(g.device, uint32_t(w.size()), w.data(), 0, nullptr);
        return s;
    }
    void barrier(VkCommandBuffer c) {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER}; mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        const VkPipelineStageFlags st = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
        g.CmdPipelineBarrier(c, st, st, 0, 1, &mb, 0, nullptr, 0, nullptr);
    }
    void copy(VkCommandBuffer c, const Buffer& src, const Buffer& dst) {
        VkBufferCopy r{0, 0, std::min(src.size, dst.size)};
        g.CmdCopyBuffer(c, src.buffer, dst.buffer, 1, &r);
    }
    // BUDDY_GPU_STAMPS=2: the GPU time of every kernel of a layer (a timestamp after each step), summed by kernel and
    // by how many columns ran, for kernel_report().
    bool detail = false;
    static constexpr uint32_t detail_max = 480;
    std::map<const Kernel*, std::string> kernel_names;
    std::map<std::string, std::pair<double, size_t>> kernel_seconds;
    void steps(VkCommandBuffer c, const std::vector<Step>& list, bool stamp = false) {
        uint32_t at = 0;
        for (auto& s : list) {
            barrier(c);   // the first one orders this buffer after the expert buffer of the same submission
            if (!s.k) copy(c, *s.src, *s.dst);
            else {
                g.CmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, s.k->pipe);
                g.CmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, s.k->pl, 0, 1, &s.set, 0, nullptr);
                g.CmdPushConstants(c, s.k->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, s.k->push, s.pc.data());
                g.CmdDispatch(c, s.gx, s.gy, s.gz);
            }
            if (stamp && at < detail_max - 4) g.CmdWriteTimestamp(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, stamps, 3 + at);
            at++;
        }
    }
    Buffer zeros(size_t bytes) { auto b = g.make(bytes); std::memset(b.data, 0, bytes); return b; }
    Buffer raw(const Tensor& t) {
        require(t.data.size() <= (128u << 20), "gpu layers: tensor over 128 MiB");
        auto b = g.make(t.data.size()); std::memcpy(b.data, t.data.data(), t.data.size()); return b;
    }
    Buffer floats(const Tensor& t) {   // any type, decoded row by row to F32 (exact for F32/BF16 inputs)
        size_t width = t.dim[0];
        auto b = g.make(t.rows * width * 4);
        for (size_t r = 0; r < t.rows; r++) decode(t, r, std::span<float>(reinterpret_cast<float*>(b.data) + r * width, width));
        return b;
    }
    Buffer floats(const Vec& v) { auto b = g.make(v.size() * 4); std::memcpy(b.data, v.data(), v.size() * 4); return b; }
    // a layer's weight buffer, uploaded on first use (the 1- and 2-column step lists share it)
    template<class Load>
    Buffer& weight(Layer& L, const std::string& name, Load&& load) {
        for (size_t i = 0; i < L.names.size(); i++) if (L.names[i] == name) return L.weights[i];
        require(L.weights.size() < L.weights.capacity(), "gpu layers: weight list grew past its reservation");
        L.weights.push_back(load()); L.names.push_back(name);
        return L.weights.back();
    }
    // lanes per row: a K-quant row has 4 units per 256 columns, a Q8_0 row one unit per 32 (no idle lanes on short rows)
    // lanes a row of a K-quant matrix is split over. Measured (one column, us a run): Q4_K 125.9 with 16 lanes, 118.7
    // with 8, 110.8 with 4, 145.8 with 32; Q5_K 53.3, 50.1, 52.1, 60.7. BUDDY_K_LANES overrides both.
    static uint32_t k_lanes(uint32_t blocks, uint32_t type = 12) {
        static const uint32_t forced = getenv("BUDDY_K_LANES") ? uint32_t(std::atoi(getenv("BUDDY_K_LANES"))) : 0;
        const uint32_t most = forced ? forced : type == 12 ? 4 : 8;
        uint32_t l = 4;
        while (l * 2 <= blocks * 4 && l * 2 <= most) l *= 2;
        return l;
    }
    static uint32_t q8_lanes(uint32_t blocks) { uint32_t l = 4; while (l * 2 <= blocks && l < 32) l *= 2; return l; }   // 32 measured best
    // y = W x for C columns: x int8 per 32 in [c][cols] layout, y [c][rows]
    void matvec(std::vector<Step>& S, uint32_t C, const Tensor& t, const Buffer& w, const Buffer& q, const Buffer& qs, const Buffer& qsum, const Buffer& out) {
        uint32_t rows = uint32_t(t.rows), cols = uint32_t(t.dim[0]);
        if (C > gpu_batch) {
            require(C == 32 && (t.type == 8 || t.type == 12 || t.type == 13), "gpu layers: prompt tile type");
            const Kernel& k = t.type == 8 ? k_tile8 : t.type == 12 ? k_tile4 :
                              cols == 256 && k_tile5_short.pipe ? k_tile5_short : k_tile5;
            const uint32_t strip = t.type == 8 ? 2 : t.type == 12 ? 8 : 4;
            auto ds = t.type == 8 ? set(k, {&w, &q, &qs, &out}) : set(k, {&w, &q, &qs, &qsum, &out});
            S.push_back({&k, ds, {rows, cols / 32}, (rows + strip - 1) / strip, 1});
            return;
        }
        if (t.type == 8) { uint32_t l = q8_lanes(cols / 32); const Kernel& k8 = C > 2 ? k_q88 : k_q8; S.push_back({&k8, set(k_q8, {&w, &q, &qs, &out}), {rows, cols / 32, cols / 4, rows, l, C}, (rows + 64 / l - 1) / (64 / l), 1}); }
        else if (t.type == 12 || t.type == 13) {
            uint32_t l = k_lanes(cols / 256, uint32_t(t.type));
            // 1 column: inputs staged in shared memory up to 4096 columns, read through the caches beyond (the staging
            // array is sized for 4096: larger shared memory cut occupancy by half); 2 columns: always through the caches
            const bool wide = cols > 4096;
            const Kernel& k = t.type == 12 ? (C == gpu_batch ? k_q4k8 : C == 6 ? k_q4k6 : C == 5 ? k_q4k5 : C == 4 ? k_q4k4 : C == 3 ? k_q4k3 : C == 2 ? k_q4k2 : wide ? k_q4kw : k_q4k)
                                           : (C == gpu_batch ? k_q5k8 : C == 6 ? k_q5k6 : C == 5 ? k_q5k5 : C == 4 ? k_q5k4 : C == 3 ? k_q5k3 : C == 2 ? k_q5k2 : wide ? k_q5kw : k_q5k);
            // Q4_K with 8 columns in one kernel ran 11x slower than with 2 while its column loops were not unrolled
            // (the running sums went to memory); unrolled, one 8-column run takes 528 us against 2 x 286 for groups of
            // 4. BUDDY_Q4K_COLS=2 or 4: the batch's columns in groups of that many, each at its column offset.
            static const uint32_t per = getenv("BUDDY_Q4K_COLS") ? uint32_t(std::atoi(getenv("BUDDY_Q4K_COLS"))) : 8;
            if (C == gpu_batch && t.type == 12 && (per == 2 || per == 4)) {
                const Kernel& kn = per == 2 ? k_q4k2 : k_q4k4;
                auto ds = set(kn, {&w, &q, &qs, &qsum, &out});
                const uint32_t blocks = cols / 256;
                for (uint32_t c0 = 0; c0 < C; c0 += per)
                    S.push_back({&kn, ds, {rows, blocks, l, per, rows, 0, c0 * rows, c0 * blocks * 64, c0 * blocks * 8}, (rows + 64 / l - 1) / (64 / l), 1});
            } else
            S.push_back({&k, set(k, {&w, &q, &qs, &qsum, &out}), {rows, cols / 256, l, C, rows}, (rows + 64 / l - 1) / (64 / l), 1});
        } else throw std::runtime_error("gpu layers: unsupported matrix type " + std::to_string(t.type));
    }
    void quant(std::vector<Step>& S, uint32_t C, const Buffer& in, size_t n, const Buffer& q, const Buffer& qs, const Buffer& qsum) {
        uint32_t groups = uint32_t(C * n / 32);
        S.push_back({&k_quant, set(k_quant, {&in, &q, &qs, &qsum}), {groups}, (groups + 63) / 64, 1});
    }
    void mix(Layer& L, std::vector<Step>& S, uint32_t C, const Model& m, const std::string& p, const std::string& tag, Buffer& N, Buffer& Q,
             Buffer& QS, Buffer& QSUM, Buffer& D, Buffer& G, Buffer& MQ, Buffer& MQS, Buffer& MQSUM, Buffer& GT, Buffer& X,
             Buffer& XQo, Buffer& XSo, Buffer& XSUMo, const Buffer* streams = nullptr) {   // X and its int8 per 32
        const Tensor &wd = m.at(p + tag + "_down_inject.weight"), &wu = m.at(p + tag + "_up.weight");
        require(wd.rows == 260 && wd.dim[0] == 8192 && wu.rows == 8192 && wu.dim[0] == 256, "gpu layers: mixing weights");
        auto& NW = weight(L, tag + "_norm", [&] { return floats(m.at(p + tag + "_norm.weight")); });
        auto& WD = weight(L, tag + "_down", [&] { return raw(wd); });
        auto& WU = weight(L, tag + "_up", [&] { return raw(wu); });
        S.push_back({&k_mix_norm, set(k_mix_norm, {streams ? streams : &H, &NW, &N, &Q, &QS, &QSUM}), {0}, 32, C});
        matvec(S, C, wd, WD, Q, QS, QSUM, D);
        S.push_back({&k_mix_mid, set(k_mix_mid, {&D, &G, &MQ, &MQS, &MQSUM}), {260, 1}, C, 1});
        matvec(S, C, wu, WU, MQ, MQS, MQSUM, GT);
        S.push_back({&k_mix_combine, set(k_mix_combine, {&N, &GT, &X, &XQo, &XSo, &XSUMo}), {0}, 8, C});
    }
    void build(int i, const Model& m, uint32_t C) {
        auto& L = layers[i];
        auto& S = L.steps[mode(C)];
        const std::string p = "blk." + std::to_string(i) + ".";
        L.full = i % 4 == 3;
        auto add = [&](const std::string& name) -> std::pair<const Tensor&, Buffer&> {
            const Tensor& t = m.at(p + name + ".weight");
            return {t, weight(L, name, [&] { return t.type == 0 || t.type == 30 ? floats(t) : raw(t); })};
        };
        mix(L, S, C, m, p, "hc_attn", N1, Q1, QS1, QSUM1, D1, G1, MQ1, MQS1, MQSUM1, GT1, X1, XQ, XS, XSUM);
        if (!L.full) {
            auto [tz, WZ] = add("attn_qkv_gate"); matvec(S, C, tz, WZ, XQ, XS, XSUM, Z);
            auto [tb, WB] = add("ssm_beta_alpha"); matvec(S, C, tb, WB, XQ, XS, XSUM, BA);
            auto& TAPS = weight(L, "conv taps", [&] {
                const Tensor& bank = m.at(p + "ssm_conv1d.weight");
                require(bank.rows == 8192 && bank.dim[0] == 4, "gpu layers: conv shape");
                return floats(bank);
            });
            auto& PRM = weight(L, "delta parameters", [&] {
                Vec prm(64 + 128);
                Vec a = row(m.at(p + "ssm_a")), dt = row(m.at(p + "ssm_dt.bias")), w = row(m.at(p + "ssm_norm.weight"));
                std::copy(a.begin(), a.end(), prm.begin()); std::copy(dt.begin(), dt.end(), prm.begin() + 32); std::copy(w.begin(), w.end(), prm.begin() + 64);
                return floats(prm);
            });
            if (!L.conv.buffer) { L.conv = zeros(3 * 8192 * 4); L.memory = zeros(32 * 128 * 128 * 4); }
            if (C >= gpu_batch && k_rec8.pipe) {
                auto conv = set(k_conv8, {&Z, &L.conv, &TAPS, &QKV});
                auto rec = set(k_rec8, {&QKV, &BA, &PRM, &L.memory, &Y});
                auto finish = set(k_finish, {&Z, &PRM, &Y, &YQ, &YS, &YSUM});
                for (uint32_t c = 0; c < C; c += 8) {
                    S.push_back({&k_conv8, conv, {c}, 64, 1});
                    S.push_back({&k_rec8, rec, {c}, 128, 1});
                    S.push_back({&k_finish, finish, {c}, 32, 8});
                }
            } else {
                // A verification advances the real state only for column zero.
                for (uint32_t c = 0; c < (verifies(C) ? 1 : C); c++) {
                    S.push_back({&k_conv, set(k_conv, {&Z, &L.conv, &TAPS, &QKV}), {c}, 64, 1});
                    S.push_back({&k_rec, set(k_rec, {&QKV, &Z, &BA, &PRM, &L.memory, &L.memory, &Y, &YQ, &YS, &YSUM}), {c}, 32, 1});
                }
            }
            if (verifies(C)) for (uint32_t c = 1; c < C; c++) {   // each draft column goes on from the state before it, into its own
                auto &conv = L.conv_s[c - 1], &memory = L.memory_s[c - 1];
                if (!conv.buffer) { conv = zeros(3 * 8192 * 4); memory = zeros(32 * 128 * 128 * 4); }
                S.push_back({nullptr, VK_NULL_HANDLE, {}, 0, 0, c == 1 ? &L.conv : &L.conv_s[c - 2], &conv});
                S.push_back({&k_conv, set(k_conv, {&Z, &conv, &TAPS, &QKV}), {c}, 64, 1});
                S.push_back({&k_rec, set(k_rec, {&QKV, &Z, &BA, &PRM, c == 1 ? &L.memory : &L.memory_s[c - 2], &memory, &Y, &YQ, &YS, &YSUM}), {c}, 32, 1});
            }
            auto [to, WO] = add("ssm_out"); matvec(S, C, to, WO, YQ, YS, YSUM, YA);
        } else {
            auto [tq, WQ] = add("attn_q"); matvec(S, C, tq, WQ, XQ, XS, XSUM, QG);
            auto [tk, WK] = add("attn_k"); matvec(S, C, tk, WK, XQ, XS, XSUM, KN);
            auto [tv, WV] = add("attn_v"); matvec(S, C, tv, WV, XQ, XS, XSUM, VN);
            auto [ti, WI] = add("indexer.k_proj");
            S.push_back({&f32_kernel(C), set(k_f32, {&WI, &X1, &RAW}), {128, 2048, C}, 32, C > gpu_batch ? 4u : 1u});
            auto& NW = weight(L, "attention norms", [&] {
                Vec nw(640);
                Vec wq = row(m.at(p + "attn_q_norm.weight")), wk = row(m.at(p + "attn_k_norm.weight")), wi = row(m.at(p + "indexer.k_norm.weight"));
                require(wq.size() == 256 && wk.size() == 256 && wi.size() == 128, "gpu layers: attention norms");
                std::copy(wq.begin(), wq.end(), nw.begin()); std::copy(wk.begin(), wk.end(), nw.begin() + 256); std::copy(wi.begin(), wi.end(), nw.begin() + 512);
                return floats(nw);
            });
            if (!L.keys.buffer) {
                // (not cleared: only positions already written are read, and untouched pages of a 32K window take no memory)
                L.keys = g.make(positions * 512 * 4); L.values = g.make(positions * 512 * 4);
                L.pending = zeros(128 * 4); L.pooled = zeros(positions / 4 * 128 * 4);
                for (auto& b : L.pending_s) b = zeros(128 * 4);
            }
            auto prep = set(k_prep, {&QG, &KN, &VN, &RAW, &NW, &ROPE, &L.keys, &L.values, &L.pending, &L.pooled, &TOK});
            S.push_back({&k_prep, prep, {0}, 19, 1});
            if (verifies(C)) for (uint32_t c = 1; c < C; c++) {   // the pending key after each column, put back when the next is rejected
                S.push_back({nullptr, VK_NULL_HANDLE, {}, 0, 0, &L.pending, &L.pending_s[c - 1]});
                S.push_back({&k_prep, prep, {c}, 19, 1});
            }
            if (C >= gpu_batch) for (uint32_t c = 1; c < C; c++) S.push_back({&k_prep, prep, {c}, 19, 1});   // each appends its key
            indexer(L, S, C, m, p);
            auto split = set(k_split, {&QG, &L.keys, &L.values, &SEL, &PART, &TOK});
            auto merge = set(k_merge, {&QG, &PART, &Y, &TOK, &YQ, &YS, &YSUM});
            if (C >= 2 && !one_by_one()) {   // every column's keys are in: all columns at once (each reads up to its own)
                if (C >= gpu_batch && k_prompt.pipe)
                    S.push_back({&k_prompt, split, {0}, 4, 17, nullptr, nullptr, C});
                else if (C >= gpu_batch && !getenv("BUDDY_ATTN_HEADS1"))   // a prompt batch: SPLIT_HPW heads that share keys a workgroup
                    S.push_back({&k_splith, set(k_splith, {&QG, &L.keys, &L.values, &SEL, &PART, &TOK}), {0}, 16 / SPLIT_HPW, 17, nullptr, nullptr, C});
                else S.push_back({&k_split, split, {0}, 16, 17, nullptr, nullptr, C});   // at most 2051 keys
                S.push_back({&k_merge, merge, {0}, 16, 1, nullptr, nullptr, C});
            } else {
                for (uint32_t c = 0; c < C; c++) S.push_back({&k_split, split, {c}, 16, 17});   // at most 2051 keys
                for (uint32_t c = 0; c < C; c++) S.push_back({&k_merge, merge, {c}, 16, 1});
            }
            auto [to, WO] = add("attn_output"); matvec(S, C, to, WO, YQ, YS, YSUM, YA);
        }
        S.push_back({&k_residual, set(k_residual, {&H, &G1, &YA}), {0}, 32, C});
        mix(L, S, C, m, p, "hc_ffn", N2, Q2, QS2, QSUM2, D2, G2, MQ2, MQS2, MQSUM2, GT2, X2, X2Q, X2S, X2SUM);
        auto [tr, WR] = add("ffn_gate_inp");
        require(tr.rows == 256 && tr.dim[0] == 2048, "gpu layers: router shape");
        S.push_back({&f32_kernel(C), set(k_f32, {&WR, &X2, &SC}), {256, 2048, C}, 64, C > gpu_batch ? 4u : 1u});
        auto [ts, WS] = add("ffn_gate_inp_shexp");
        S.push_back({&k_topk, set(k_topk, {&SC, &WS, &X2, &RO}), {0}, C, 1});
        auto [tg, WG] = add("ffn_gate_shexp"); matvec(S, C, tg, WG, X2Q, X2S, X2SUM, SGo);
        auto [tu, WU] = add("ffn_up_shexp"); matvec(S, C, tu, WU, X2Q, X2S, X2SUM, SUo);
        require(tg.rows == 512 && tu.rows == 512, "gpu layers: shared expert width");
        S.push_back({&k_swiglu, set(k_swiglu, {&SGo, &SUo, &SW, &SWQ, &SWS, &SWSUM}), {512 * C}, 2 * C, 1});
        auto [td, WD] = add("ffn_down_shexp"); matvec(S, C, td, WD, SWQ, SWS, SWSUM, SHO);
    }
    void build_head(const Model& m, uint32_t C) {
        auto& L = head_layer;
        auto& S = L.steps[mode(C)];
        const Kernel& q8 = C > 2 ? k_q88 : k_q8;
        const Tensor &wd = m.at("output_hc_down.weight"), &wu = m.at("output_hc_up.weight"), &out = m.at("output.weight");
        require(wd.type == 8 && wd.rows == 256 && wd.dim[0] == 8192 && wu.type == 8 && wu.rows == 8192 && wu.dim[0] == 256
                && out.type == 12 && out.dim[0] == 2048, "gpu layers: output head weights");
        auto& NW = weight(L, "norm", [&] { return floats(m.at("output_hc_norm.weight")); });
        auto& WD = weight(L, "down", [&] { return raw(wd); });
        auto& WU = weight(L, "up", [&] { return raw(wu); });
        S.push_back({&k_mix_norm, set(k_mix_norm, {&H, &NW, &N1, &Q1, &QS1, &QSUM1}), {0}, 32, C});
        S.push_back({&q8, set(k_q8, {&WD, &Q1, &QS1, &D1}), {256, 256, 2048, 256, 32, C}, 128, 1});
        S.push_back({&k_mix_mid, set(k_mix_mid, {&D1, &G1, &MQ1, &MQS1, &MQSUM1}), {256, 0}, C, 1});
        S.push_back({&q8, set(k_q8, {&WU, &MQ1, &MQS1, &GT1}), {8192, 8, 64, 8192, 8, C}, 8192 / 8, 1});
        S.push_back({&k_mix_combine, set(k_mix_combine, {&N1, &GT1, &X1, &XQ, &XS, &XSUM}), {0}, 8, C});
        // vocabulary rows in pieces of at most 128 MiB (the storage buffer range)
        const size_t row_bytes = out.data.size() / out.rows, per = ((128u << 20) / row_bytes) / 4 * 4;
        for (size_t r0 = 0, c = 0; r0 < out.rows; r0 += per, c++) {
            size_t n = std::min(per, size_t(out.rows) - r0);
            auto& w = weight(L, "vocabulary " + std::to_string(c), [&] {
                auto b = g.make(n * row_bytes); std::memcpy(b.data, out.data.data() + r0 * row_bytes, n * row_bytes); return b;
            });
            if (logit_parts.size() <= c) { logit_parts.push_back(zeros(verify_columns * n * 4)); part_rows.push_back(n); }
            S.push_back({C == 6 ? &k_q4k6 : C == 5 ? &k_q4k5 : C == 4 ? &k_q4k4 : C == 3 ? &k_q4k3 : C == 2 ? &k_q4k2 : &k_q4k, set(k_q4k, {&w, &XQ, &XS, &XSUM, &logit_parts[c]}), {uint32_t(n), 8, k_lanes(8), C, uint32_t(n)}, uint32_t((n + 64 / k_lanes(8) - 1) / (64 / k_lanes(8))), 1});
        }
    }

    // sparse attention indexer of a full-attention layer for C columns (each kernel returns at once for a column that
    // still attends to every key), after attn_prep appended this token's pooled key
    static bool one_by_one() { static const bool v = getenv("BUDDY_ATTN_COLUMNS") != nullptr; return v; }   // =1: a dispatch a column
    void indexer(Layer& L, std::vector<Step>& S, uint32_t C, const Model& m, const std::string& p) {
        auto& WQ = weight(L, "indexer.q_proj", [&] { return floats(m.at(p + "indexer.q_proj.weight")); });
        auto& QN = weight(L, "indexer.q_norm", [&] { return floats(m.at(p + "indexer.q_norm.weight")); });
        require(m.at(p + "indexer.q_proj.weight").rows == 512, "gpu layers: indexer query shape");
        auto q = set(k_iq, {&WQ, &X1, &IQ, &TOK});
        auto sc = set(k_iscore, {&IQ, &QN, &ROPE, &L.pooled, &TOK, &ISC});
        auto se = set(k_isel, {&ISC, &TOK, &SEL});
        if (C >= 2 && !one_by_one()) {   // a prompt batch or a verification pair: each kernel once for all its columns (grid z), no barriers between them
            S.push_back({&k_iq, q, {0}, 128, 1, nullptr, nullptr, C});
            S.push_back({&k_iscore, sc, {0}, uint32_t(positions / 4 / 256), 1, nullptr, nullptr, C});
            S.push_back({&k_isel, se, {0}, 1, 1, nullptr, nullptr, C});
        } else
        for (uint32_t c = 0; c < C; c++) {
            S.push_back({&k_iq, q, {c}, 128, 1});
            S.push_back({&k_iscore, sc, {c}, uint32_t(positions / 4 / 256), 1});
            S.push_back({&k_isel, se, {c}, 1, 1});
        }
    }
    void build_draft_block(const Model& m) {
        auto& L = draft_block;
        L.weights.reserve(40);
        L.full = true;
        const std::string p = "blk.40.";
        auto add = [&](const std::string& name) -> std::pair<const Tensor&, Buffer&> {
            const Tensor& t = m.at(p + name + ".weight");
            return {t, weight(L, name, [&] { return t.type == 0 || t.type == 30 ? floats(t) : raw(t); })};
        };
        E = zeros(2048 * 4); HPREV = zeros(8192 * 4); P = zeros(4 * 4096 * 4); PQ = zeros(4 * 4096); PS = zeros(4 * 128 * 4); PSUM = zeros(4 * 128 * 4);
        EG = zeros(8 * 512 * 4); EU = zeros(8 * 512 * 4); ES = zeros(8 * 512 * 4); ESQ = zeros(8 * 512); ESS = zeros(8 * 16 * 4); ESSUM = zeros(8 * 16 * 4);
        ED = zeros(8 * 2048 * 4); DY = zeros(2048 * 4);
        L.keys = g.make(positions * 512 * 4); L.values = g.make(positions * 512 * 4);
        L.pending = zeros(128 * 4); L.pooled = zeros(positions / 4 * 128 * 4);
        auto streams = [&](std::vector<Step>& S, const Buffer& prev, const Buffer& emb) {
            auto& HN = weight(L, "hnorm", [&] { return floats(m.at(p + "nextn.hnorm.weight")); });
            S.push_back({&k_mix_norm, set(k_mix_norm, {&prev, &HN, &N1, &Q1, &QS1, &QSUM1}), {0}, 32, 1});
            S.push_back({&k_pairs, set(k_pairs, {&emb, &N1, &P}), {0}, 16, 4});
            quant(S, 1, P, 4 * 4096, PQ, PS, PSUM);
            auto [te, WE] = add("nextn.eh_proj");
            require(te.type == 12 && te.rows == 2048 && te.dim[0] == 4096, "gpu layers: eh_proj");
            auto eh = set(k_q4k, {&WE, &PQ, &PS, &PSUM, &HD});
            for (uint32_t h = 0; h < 2; h++)   // four pairs, two columns per dispatch
                S.push_back({&k_q4k2, eh, {2048, 16, 16, 2, 2048, 0, h * 4096, h * 2048, h * 256}, 512, 1});
            mix(L, S, 1, m, p, "hc_attn", N1, Q1, QS1, QSUM1, D1, G1, MQ1, MQS1, MQSUM1, GT1, X1, XQ, XS, XSUM, &HD);
        };
        auto& NW = weight(L, "attention norms", [&] {
            Vec nw(640);
            Vec wq = row(m.at(p + "attn_q_norm.weight")), wk = row(m.at(p + "attn_k_norm.weight")), wi = row(m.at(p + "indexer.k_norm.weight"));
            std::copy(wq.begin(), wq.end(), nw.begin()); std::copy(wk.begin(), wk.end(), nw.begin() + 256); std::copy(wi.begin(), wi.end(), nw.begin() + 512);
            return floats(nw);
        });
        auto prep = set(k_prep, {&QG, &KN, &VN, &RAW, &NW, &ROPE, &L.keys, &L.values, &L.pending, &L.pooled, &TOK});
        // observe: keys and values of a committed position
        auto observe = [&](std::vector<Step>& S, const Buffer& prev, const Buffer& emb, VkDescriptorSet append) {
            streams(S, prev, emb);
            auto [tk, WK] = add("attn_k"); matvec(S, 1, tk, WK, XQ, XS, XSUM, KN);
            auto [tv, WV] = add("attn_v"); matvec(S, 1, tv, WV, XQ, XS, XSUM, VN);
            auto [ti, WI] = add("indexer.k_proj");
            S.push_back({&k_f32, set(k_f32, {&WI, &X1, &RAW}), {128, 2048, 1}, 32, 1});
            S.push_back({&k_prep, append, {0}, 19, 1});
        };
        observe(draft_observe, HPREV, E, prep);
        // Same steps and scratch, in order. Only the host inputs need separate buffers.
        if (draft_group) for (auto& in : draft_inputs8) {
            in = {g.make(E.size), g.make(HPREV.size), g.make(128 * 4), g.make(16)};
            auto append = set(k_prep, {&QG, &KN, &VN, &RAW, &NW, &in.rope, &L.keys, &L.values, &L.pending, &L.pooled, &in.tok});
            observe(observe_group, in.previous, in.e, append);
        }
        // predict, up to the router and the shared expert
        auto& S = draft_pre;
        streams(S, HPREV, E);
        auto [tq, WQ] = add("attn_q"); matvec(S, 1, tq, WQ, XQ, XS, XSUM, QG);
        auto [tk, WK] = add("attn_k"); matvec(S, 1, tk, WK, XQ, XS, XSUM, KN);
        auto [tv, WV] = add("attn_v"); matvec(S, 1, tv, WV, XQ, XS, XSUM, VN);
        auto [ti, WI] = add("indexer.k_proj");
        S.push_back({&k_f32, set(k_f32, {&WI, &X1, &RAW}), {128, 2048, 1}, 32, 1});
        S.push_back({&k_prep, prep, {0}, 19, 1});
        indexer(L, S, 1, m, p);
        S.push_back({&k_split, set(k_split, {&QG, &L.keys, &L.values, &SEL, &PART, &TOK}), {0}, 16, 17});
        S.push_back({&k_merge, set(k_merge, {&QG, &PART, &Y, &TOK, &YQ, &YS, &YSUM}), {0}, 16, 1});
        auto [to, WO] = add("attn_output"); matvec(S, 1, to, WO, YQ, YS, YSUM, YA);
        S.push_back({&k_residual, set(k_residual, {&HD, &G1, &YA}), {0}, 32, 1});
        mix(L, S, 1, m, p, "hc_ffn", N2, Q2, QS2, QSUM2, D2, G2, MQ2, MQS2, MQSUM2, GT2, X2, X2Q, X2S, X2SUM, &HD);
        auto [tr, WR] = add("ffn_gate_inp");
        S.push_back({&k_f32, set(k_f32, {&WR, &X2, &SC}), {256, 2048, 1}, 64, 1});
        auto [ts, WS] = add("ffn_gate_inp_shexp");
        S.push_back({&k_topk, set(k_topk, {&SC, &WS, &X2, &RO}), {0}, 1, 1});
        auto [tg, WG] = add("ffn_gate_shexp"); matvec(S, 1, tg, WG, X2Q, X2S, X2SUM, SGo);
        auto [tu, WU] = add("ffn_up_shexp"); matvec(S, 1, tu, WU, X2Q, X2S, X2SUM, SUo);
        S.push_back({&k_swiglu, set(k_swiglu, {&SGo, &SUo, &SW, &SWQ, &SWS, &SWSUM}), {512}, 2, 1});
        auto [td, WD] = add("ffn_down_shexp"); matvec(S, 1, td, WD, SWQ, SWS, SWSUM, SHO);
        // routed expert tensors in pieces of at most 128 MiB at expert boundaries
        const Tensor &eg = m.at(p + "ffn_gate_exps.weight"), &eu = m.at(p + "ffn_up_exps.weight"), &ed = m.at(p + "ffn_down_exps.weight");
        require(eg.type == 12 && eu.type == 12 && ed.type == 12 && eg.rows == 256 * 512 && ed.rows == 256 * 2048, "gpu layers: draft experts");
        const size_t per_expert = eg.data.size() / 256;
        require(ed.data.size() / 256 == per_expert && eu.data.size() == eg.data.size(), "gpu layers: draft expert sizes");
        const size_t group = (128u << 20) / per_expert;
        for (size_t first = 0; first < 256; first += group) {
            ExpertPart part; part.first = first; part.count = std::min(group, 256 - first);
            std::array<const Tensor*, 3> ts3{&eg, &eu, &ed};
            for (int k = 0; k < 3; k++) {
                auto& w = weight(L, "experts " + std::to_string(k) + "/" + std::to_string(first), [&] {
                    auto b = g.make(part.count * per_expert);
                    std::memcpy(b.data, ts3[k]->data.data() + first * per_expert, part.count * per_expert);
                    return b;
                });
                part.sets[k] = k < 2 ? set(k_q4k, {&w, &X2Q, &X2S, &X2SUM, k == 0 ? &EG : &EU}) : set(k_q4k, {&w, &ESQ, &ESS, &ESSUM, &ED});
            }
            expert_parts.push_back(part);
        }
        swiglu_set = set(k_swiglu, {&EG, &EU, &ES, &ESQ, &ESS, &ESSUM});
        dsum_set = set(k_dsum, {&ED, &RO, &DY});
        dcombine_set = set(k_combine, {&HD, &G2, &SHO, &DY, &RO});
    }
    void build_draft_head(const Model& m) {
        auto& L = draft_layer;
        auto& S = L.steps[0];
        const Tensor &wd = m.at("blk.40.nextn.hc_head_down.weight"), &wu = m.at("blk.40.nextn.hc_head_up.weight");
        require(wd.rows == 256 && wd.dim[0] == 8192 && wu.rows == 8192 && wu.dim[0] == 256, "gpu layers: draft head weights");
        auto& NW = weight(L, "norm", [&] { return floats(m.at("blk.40.nextn.hc_head_norm.weight")); });
        auto& WD = weight(L, "down", [&] { return raw(wd); });
        auto& WU = weight(L, "up", [&] { return raw(wu); });
        S.push_back({&k_mix_norm, set(k_mix_norm, {&HD, &NW, &N1, &Q1, &QS1, &QSUM1}), {0}, 32, 1});
        matvec(S, 1, wd, WD, Q1, QS1, QSUM1, D1);
        S.push_back({&k_mix_mid, set(k_mix_mid, {&D1, &G1, &MQ1, &MQS1, &MQSUM1}), {256, 0}, 1, 1});
        matvec(S, 1, wu, WU, MQ1, MQS1, MQSUM1, GT1);
        S.push_back({&k_mix_combine, set(k_mix_combine, {&N1, &GT1, &X1, &XQ, &XS, &XSUM}), {0}, 8, 1});
        for (size_t c = 0; c < part_rows.size(); c++) {
            uint32_t n = uint32_t(part_rows[c]);
            if (draft_vocab) {   // only the first draft_vocab ids (in part 0)
                if (c > 0) break;
                n = uint32_t(std::min(draft_vocab, part_rows[0]));
            }
            S.push_back({&k_q4k, set(k_q4k, {&head_layer.weights[3 + c], &XQ, &XS, &XSUM, &logit_parts[c]}), {n, 8, 16, 1, uint32_t(part_rows[c])}, (n + 3) / 4, 1});
        }
    }

public:
    size_t weight_bytes = 0;
    bool predict = false;   // BUDDY_PREDICT=1 turns the next-layer expert prediction on
    double gpu_expert_seconds = 0, gpu_layer_seconds = 0, record_seconds = 0, submit_seconds = 0;
    uint64_t submits = 0;
    double wait_seconds = 0;

    GpuLayers(GpuExperts& gpu, const Model& m) : g(gpu) {
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 40 * 480 * 10};   // (up to eight step lists a layer)
        VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO}; dpi.maxSets = 40 * 480; dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps;
        g.check(g.CreateDescriptorPool(g.device, &dpi, nullptr, &pool), "gpu layers: pool");
        k_mix_norm = kernel(spv::spv_mix_norm, 6, 4); k_q8 = kernel(spv::spv_q8_0_matvec, 4, 24); k_mix_mid = kernel(spv::spv_mix_mid, 5, 8);
        k_q4k = kernel(spv::spv_q4k_matvec, 5, 36); k_q5k = kernel(spv::spv_q5k_matvec, 5, 36);
        k_q4k3 = kernel(spv::spv_q4k_matvec3, 5, 36); k_q5k3 = kernel(spv::spv_q5k_matvec3, 5, 36); k_f323 = kernel(spv::spv_f32_matvec3, 3, 12);
        k_q5k4 = kernel(spv::spv_q5k_matvec4, 5, 36); k_f324 = kernel(spv::spv_f32_matvec4, 3, 12);
        if (drafts_max() >= 4) { k_q4k5 = kernel(spv::spv_q4k_matvec5, 5, 36); k_q5k5 = kernel(spv::spv_q5k_matvec5, 5, 36); k_f325 = kernel(spv::spv_f32_matvec5, 3, 12); }
        if (drafts_max() >= 5) { k_q4k6 = kernel(spv::spv_q4k_matvec6, 5, 36); k_q5k6 = kernel(spv::spv_q5k_matvec6, 5, 36); k_f326 = kernel(spv::spv_f32_matvec6, 3, 12); }
        k_q4k2 = kernel(spv::spv_q4k_matvec2, 5, 36); k_q5k2 = kernel(spv::spv_q5k_matvec2, 5, 36); k_f322 = kernel(spv::spv_f32_matvec2, 3, 12);
        k_q4k8 = kernel(spv::spv_q4k_matvec8, 5, 36); k_q5k8 = kernel(spv::spv_q5k_matvec8, 5, 36); k_f328 = kernel(spv::spv_f32_matvec8, 3, 12);
        k_q88 = kernel(spv::spv_q8_0_matvec8, 4, 24); k_q4k4 = kernel(spv::spv_q4k_matvec4, 5, 36);
        k_q4kw = kernel(spv::spv_q4k_matvec_wide, 5, 36); k_q5kw = kernel(spv::spv_q5k_matvec_wide, 5, 36);
        k_iq = kernel(spv::spv_idx_q, 4, 4); k_iscore = kernel(spv::spv_idx_score, 6, 4); k_isel = kernel(spv::spv_idx_select, 3, 4); k_mix_combine = kernel(spv::spv_mix_combine, 6, 4);
        k_quant = kernel(spv::spv_quant32, 4, 4); k_conv = kernel(spv::spv_delta_conv, 4, 4); k_rec = kernel(spv::spv_delta_rec, 10, 4);
        k_residual = kernel(spv::spv_residual, 3, 4); k_f32 = kernel(spv::spv_f32_matvec, 3, 12); k_topk = kernel(spv::spv_router_topk, 4, 4);
        k_swiglu = kernel(spv::spv_swiglu, 6, 4); k_prep = kernel(spv::spv_attn_prep, 11, 4); k_split = kernel(spv::spv_attn_split, 6, 4); k_splith = kernel(spv::spv_attn_split_heads, 6, 4);
        if (const char* v = getenv("BUDDY_ATTN_VEC"); v && View(v) == "1" && !one_by_one() && !getenv("BUDDY_ATTN_HEADS1"))
            k_prompt = kernel(spv::spv_attn_prompt, 6, 4);
        k_merge = kernel(spv::spv_attn_merge, 7, 4); k_combine = kernel(spv::spv_ffn_combine, 5, 4);
        k_pairs = kernel(spv::spv_draft_pairs, 3, 4); k_dsum = kernel(spv::spv_draft_sum, 3, 4);
        if (MC > gpu_batch) {
            k_tile4 = kernel(spv::spv_prompt_q4, 5, 8);
            if (const char* v = getenv("BUDDY_Q5_PAIRS"); v && View(v) == "1") {
                k_tile5 = kernel(spv::spv_prompt_q5_pairs, 5, 8);
                k_tile5_short = kernel(spv::spv_prompt_q5_short, 5, 8);
            } else k_tile5 = kernel(spv::spv_prompt_q5, 5, 8);
            k_tile8 = kernel(spv::spv_prompt_q8, 4, 8);
            k_tilef = kernel(spv::spv_prompt_f32, 3, 12);
            CY = zeros(MC * 2048 * 4);
        }
        if (const char* v = getenv("BUDDY_DELTA_BLOCK"); v && View(v) == "8") {
            k_conv8 = kernel(spv::spv_delta_conv8, 4, 4);
            k_rec8 = kernel(spv::spv_delta_rec8, 5, 4);
            k_finish = kernel(spv::spv_delta_finish, 6, 4);
        }
        H = zeros(MC * 8192 * 4);
        for (auto* b : {&N1, &N2, &GT1, &GT2}) *b = zeros(MC * 8192 * 4);
        for (auto* b : {&Q1, &Q2}) *b = zeros(MC * 8192);
        for (auto* b : {&QS1, &QSUM1, &QS2, &QSUM2}) *b = zeros(MC * 256 * 4);
        for (auto* b : {&D1, &D2}) *b = zeros(MC * 260 * 4);
        for (auto* b : {&G1, &G2}) *b = zeros(MC * 16);
        for (auto* b : {&MQ1, &MQ2}) *b = zeros(MC * 256);
        for (auto* b : {&MQS1, &MQSUM1, &MQS2, &MQSUM2}) *b = zeros(MC * 32);
        for (auto* b : {&X1, &X2, &YA, &SHO}) *b = zeros(MC * 2048 * 4);
        for (auto* b : {&XQ, &X2Q}) *b = zeros(MC * 2048);
        for (auto* b : {&XS, &XSUM, &X2S, &X2SUM}) *b = zeros(MC * 64 * 4);
        Z = zeros(MC * 12288 * 4); BA = zeros(MC * 64 * 4); QKV = zeros(MC * 8192 * 4); Y = zeros(MC * 4096 * 4); YQ = zeros(MC * 4096);
        YS = zeros(MC * 128 * 4); YSUM = zeros(MC * 128 * 4);
        SC = zeros(MC * 256 * 4); RO = zeros(MC * 32 * 4); SGo = zeros(MC * 512 * 4); SUo = zeros(MC * 512 * 4); SW = zeros(MC * 512 * 4);
        SWQ = zeros(MC * 512); SWS = zeros(MC * 16 * 4); SWSUM = zeros(MC * 16 * 4);
        QG = zeros(MC * 8192 * 4); KN = zeros(MC * 512 * 4); VN = zeros(MC * 512 * 4); RAW = zeros(MC * 128 * 4); ROPE = zeros(MC * 128 * 4); TOK = zeros(MC * 16);
        PART = zeros(MC * 16 * 17 * 258 * 4);
        IQ = zeros(MC * 512 * 4); ISC = zeros(MC * (positions / 4) * 4); SEL = zeros(MC * 2056 * 4);
        SCP = zeros(MC * 256 * 4); ROP = zeros(MC * 32 * 4);
        for (int i = 0; i < 40; i++) {
            layers[i].weights.reserve(32);   // stable addresses for the descriptor sets
            for (uint32_t C = 1; C <= drafts_max() + 1; C++) build(i, m, C);
            build(i, m, gpu_batch);
            if (MC > gpu_batch) build(i, m, MC);
            for (auto& w : layers[i].weights) weight_bytes += w.size;
        }
        predict = getenv("BUDDY_PREDICT") != nullptr;   // 35% of predicted reads used so far: off until it pays
        if (predict)
            for (int i = 0; i + 1 < 40; i++) {
                Buffer* wr = nullptr; Buffer* ws = nullptr;
                auto& N = layers[i + 1];
                for (size_t k = 0; k < N.names.size(); k++) {
                    if (N.names[k] == "ffn_gate_inp") wr = &N.weights[k];
                    if (N.names[k] == "ffn_gate_inp_shexp") ws = &N.weights[k];
                }
                require(wr && ws, "gpu layers: next router weights");
                for (uint32_t C = 1; C <= drafts_max() + 1; C++) {
                    auto& S = layers[i].steps[mode(C)];
                    S.push_back({&f32_kernel(C), set(k_f32, {wr, &X2, &SCP}), {256, 2048, C}, 64, 1});
                    S.push_back({&k_topk, set(k_topk, {&SCP, ws, &X2, &ROP}), {0}, C, 1});
                }
            }
        head_layer.weights.reserve(16);
        for (uint32_t C = 1; C <= drafts_max() + 1; C++) build_head(m, C);
        for (auto& w : head_layer.weights) weight_bytes += w.size;
        HD = zeros(8192 * 4);
        draft_layer.weights.reserve(8);
        build_draft_head(m);
        for (auto& w : draft_layer.weights) weight_bytes += w.size;
        build_draft_block(m);
        for (auto& w : draft_block.weights) weight_bytes += w.size;
        combine_set = set(k_combine, {&H, &G2, &SHO, &g.y, &RO});
        chunk_combine = MC > gpu_batch ? set(k_combine, {&H, &G2, &SHO, &CY, &RO}) : combine_set;
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; cbai.commandPool = g.cpool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
        g.check(g.AllocateCommandBuffers(g.device, &cbai, &cmd), "gpu layers: command buffer");
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        g.check(g.CreateFence(g.device, &fci, nullptr, &fence), "gpu layers: fence");
        if (getenv("BUDDY_GPU_STAMPS")) {
            detail = std::atoi(getenv("BUDDY_GPU_STAMPS")) >= 2;
            for (auto [k, name] : std::initializer_list<std::pair<const Kernel*, const char*>>{{&k_mix_norm, "mix_norm"}, {&k_q8, "q8"},
                     {&k_tile4, "q4k"}, {&k_tile5, "q5k"}, {&k_tile5_short, "q5k"}, {&k_tile8, "q8"}, {&k_tilef, "f32"},
                     {&k_q88, "q8"}, {&k_mix_mid, "mix_mid"}, {&k_q4k, "q4k"}, {&k_q4k2, "q4k"}, {&k_q4k8, "q4k"}, {&k_q4kw, "q4k wide"},
                     {&k_q5k, "q5k"}, {&k_q5k2, "q5k"}, {&k_q5k8, "q5k"}, {&k_q4k4, "q4k"}, {&k_q5kw, "q5k wide"}, {&k_mix_combine, "mix_combine"},
                     {&k_conv8, "delta_conv8"}, {&k_rec8, "delta_rec8"}, {&k_finish, "delta_finish"},
                     {&k_quant, "quant"}, {&k_conv, "delta_conv"}, {&k_rec, "delta_rec"}, {&k_residual, "residual"}, {&k_f32, "f32"},
                     {&k_f322, "f32"}, {&k_f328, "f32"}, {&k_q4k3, "q4k"}, {&k_q5k3, "q5k"}, {&k_f323, "f32"}, {&k_q5k4, "q5k"}, {&k_f324, "f32"}, {&k_q4k5, "q4k"}, {&k_q5k5, "q5k"}, {&k_f325, "f32"}, {&k_q4k6, "q4k"}, {&k_q5k6, "q5k"}, {&k_f326, "f32"}, {&k_topk, "router_topk"}, {&k_swiglu, "swiglu"}, {&k_prep, "attn_prep"},
                     {&k_split, "attn_split"}, {&k_splith, "attn_split"}, {&k_prompt, "attn_split"}, {&k_merge, "attn_merge"}, {&k_iq, "idx_q"}, {&k_iscore, "idx_score"}, {&k_isel, "idx_select"}})
                kernel_names[k] = name;
            VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO}; qpi.queryType = VK_QUERY_TYPE_TIMESTAMP; qpi.queryCount = 3 + detail_max;
            g.check(g.CreateQueryPool(g.device, &qpi, nullptr, &stamps), "gpu layers: query pool");
        }
        for (auto [c, list] : {std::pair{&draft_cmd, &draft_layer.steps[0]}, std::pair{&pre_cmd, &draft_pre}, std::pair{&observe_cmd, &draft_observe},
                               std::pair{&observe_group_cmd, &observe_group}}) {
            if (list->empty()) continue;
            g.check(g.AllocateCommandBuffers(g.device, &cbai, c), "gpu layers: command buffer");
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            g.BeginCommandBuffer(*c, &bi);
            steps(*c, *list);
            g.EndCommandBuffer(*c);
        }
        for (size_t C = 0; C <= mode(MC); C++) {
            if (layers[0].steps[C].empty()) continue;
            cbai.commandBufferCount = uint32_t(recorded[C].size());
            g.check(g.AllocateCommandBuffers(g.device, &cbai, recorded[C].data()), "gpu layers: command buffers");
            for (size_t i = 0; i < recorded[C].size(); i++) {
                VkCommandBuffer c = recorded[C][i];
                VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                if (C == mode(MC)) bi.flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;   // (once for every group of a chunk: run_layer)
                g.BeginCommandBuffer(c, &bi);
                if (i < 40 || C < verify_columns) steps(c, (i < 40 ? layers[i] : head_layer).steps[C], detail && i < 40);   // (a batch has no head)
                if (stamps) g.CmdWriteTimestamp(c, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, stamps, 2);
                g.EndCommandBuffer(c);
            }
        }
        if (!getenv("BUDDY_ATTN_HEADS1"))
            for (size_t i = 0; i < 40; i++) {
                if (!layers[i].full) continue;
                for (size_t C = 2; C <= drafts_max() + 1; C++) {
                std::vector<Step> list = layers[i].steps[mode(C)];
                auto& record = recorded_long[mode(C)][i];
                bool changed = false;
                for (auto& st : list)
                    if (st.k == &k_split && st.gz == C) {
                        st.k = &k_splith; st.set = set(k_splith, {&QG, &layers[i].keys, &layers[i].values, &SEL, &PART, &TOK}); st.gx = 16 / SPLIT_HPW;
                        changed = true;
                    }
                if (!changed) continue;
                cbai.commandBufferCount = 1;
                g.check(g.AllocateCommandBuffers(g.device, &cbai, &record), "gpu layers: command buffer");
                VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                g.BeginCommandBuffer(record, &bi);
                steps(record, list, detail);
                if (stamps) g.CmdWriteTimestamp(record, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, stamps, 2);
                g.EndCommandBuffer(record);
                }
            }
        cbai.commandBufferCount = 1;
        g.check(g.AllocateCommandBuffers(g.device, &cbai, &to_host), "gpu layers: command buffer");
        VkCommandBufferBeginInfo hbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        g.BeginCommandBuffer(to_host, &hbi);
        g.host_barrier(to_host);
        g.EndCommandBuffer(to_host);
        chunk_setup();
    }
    VkCommandBuffer to_host{};   // last in every submission: what it wrote becomes visible to the CPU
    GpuLayers(const GpuLayers&) = delete;

    // each kernel's GPU time and runs so far (BUDDY_GPU_STAMPS=2), for a request's timing (session.hpp)
    const std::map<std::string, std::pair<double, size_t>>& kernels() const { return kernel_seconds; }
    void kernel_report() const {
        if (!detail) return;
        std::vector<std::pair<std::string, std::pair<double, size_t>>> rows(kernel_seconds.begin(), kernel_seconds.end());
        std::sort(rows.begin(), rows.end(), [](auto& a, auto& b) { return a.second.first > b.second.first; });
        for (auto& [name, v] : rows)
            std::fprintf(stderr, "gpu kernel %-18s %8.3f s  %7zu runs  %8.1f us each\n", name.c_str(), v.first, v.second, 1e6 * v.first / double(v.second));
    }
    // The residual streams (8192 floats per column), host-visible: the caller writes the embedding, adds the per-layer
    // embedding and reads the final streams. Only touch them between run() calls.
    std::span<float> streams(size_t c = 0) { return {reinterpret_cast<float*>(H.data) + 8192 * c, 8192}; }
    // A prompt group's columns between two layers of a layer-major chunk: the residual streams and what the routed
    // experts' combine reads (G2, SHO, RO), all host-visible. keep() after a submission, put_back() before the next.
    // Kept in CS (group g at g * kept_stride()), with the group's expert inputs in CX and positions in CT/CR, so that
    // the GPU can also move them itself: run_layer() runs a layer for every group of a chunk in one submission.
    size_t kept_stride() const { return H.size + G2.size + SHO.size + RO.size; }
    void keep(size_t grp) {
        uint8_t* p = CS.data + grp * kept_stride();
        for (const Buffer* b : {&H, &G2, &SHO, &RO}) { std::memcpy(p, b->data, b->size); p += b->size; }
        std::memcpy(CX.data + grp * X2.size, X2.data, X2.size);
    }
    void put_back(size_t grp) {
        const uint8_t* p = CS.data + grp * kept_stride();
        for (const Buffer* b : {&H, &G2, &SHO, &RO}) { std::memcpy(b->data, p, b->size); p += b->size; }
    }
    Routing kept_routing(size_t grp, size_t c) const {
        Routing r; const uint8_t* b = CS.data + grp * kept_stride() + H.size + G2.size + SHO.size + 128 * c;
        std::memcpy(r.ids.data(), b, 32); std::memcpy(r.coeff.data(), b + 32, 32); std::memcpy(&r.share, b + 64, 4);
        return r;
    }
    std::span<const float> kept_input(size_t grp, size_t c) const { return {reinterpret_cast<const float*>(CX.data + grp * X2.size) + 2048 * c, 2048}; }
    // Room for a chunk of `groups` groups from position `base`: the kept buffers, every group's positions (CT, CR) and
    // the per-group command buffers run_layer() submits around the recorded layer (restore + routed sums + combine;
    // keep).
    void chunk_position(size_t grp, size_t base) {
        cols_now = MC; pos_now = base + grp * MC;
        std::memcpy(TOK.data, CT.data + grp * TOK.size, TOK.size);
        std::memcpy(ROPE.data, CR.data + grp * ROPE.size, ROPE.size);
    }
    void chunk_begin(size_t groups, size_t base) {
        const size_t most = (prompt_chunk + MC - 1) / MC;
        require(groups >= 1 && groups <= most, "gpu layers: chunk groups");
        for (size_t grp = 0; grp < groups; grp++)
            position_into(CT.data + grp * TOK.size, reinterpret_cast<float*>(CR.data + grp * ROPE.size), base + grp * MC, MC);
    }
    // Made once, at start: a phone without the memory for it fails there, not in the middle of a chat.
    void chunk_setup() {
        const size_t most = (prompt_chunk + MC - 1) / MC;
        {
            CS = g.make(most * kept_stride()); CX = g.make(most * X2.size); CT = g.make(most * TOK.size); CR = g.make(most * ROPE.size);
            pre.resize(most); post.resize(most);
            VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; cbai.commandPool = g.cpool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            cbai.commandBufferCount = uint32_t(most);
            g.check(g.AllocateCommandBuffers(g.device, &cbai, pre.data()), "gpu layers: chunk command buffers");
            g.check(g.AllocateCommandBuffers(g.device, &cbai, post.data()), "gpu layers: chunk command buffers");
            group_setup();
            for (size_t grp = 0; grp < most; grp++) {   // the same for every chunk and layer: offsets only
                VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                g.BeginCommandBuffer(pre[grp], &bi);
                barrier(pre[grp]);
                VkDeviceSize at = grp * kept_stride();
                for (const Buffer* b : {&H, &G2, &SHO, &RO}) { VkBufferCopy r{at, 0, b->size}; g.CmdCopyBuffer(pre[grp], CS.buffer, b->buffer, 1, &r); at += b->size; }
                { VkBufferCopy r{grp * TOK.size, 0, TOK.size}; g.CmdCopyBuffer(pre[grp], CT.buffer, TOK.buffer, 1, &r); }
                { VkBufferCopy r{grp * ROPE.size, 0, ROPE.size}; g.CmdCopyBuffer(pre[grp], CR.buffer, ROPE.buffer, 1, &r); }
                { VkBufferCopy r{grp * MC * 2048 * 4, 0, MC * 2048 * 4}; g.CmdCopyBuffer(pre[grp], GY.buffer, chunk_y().buffer, 1, &r); }
                barrier(pre[grp]);
                uint32_t zero = 0;
                g.CmdBindPipeline(pre[grp], VK_PIPELINE_BIND_POINT_COMPUTE, k_combine.pipe);
                g.CmdBindDescriptorSets(pre[grp], VK_PIPELINE_BIND_POINT_COMPUTE, k_combine.pl, 0, 1, &chunk_combine, 0, nullptr);
                g.CmdPushConstants(pre[grp], k_combine.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &zero);
                g.CmdDispatch(pre[grp], 32, MC, 1);
                g.EndCommandBuffer(pre[grp]);
                g.BeginCommandBuffer(post[grp], &bi);
                barrier(post[grp]);
                at = grp * kept_stride();
                for (const Buffer* b : {&H, &G2, &SHO, &RO}) { VkBufferCopy r{0, at, b->size}; g.CmdCopyBuffer(post[grp], b->buffer, CS.buffer, 1, &r); at += b->size; }
                { VkBufferCopy r{0, grp * X2.size, X2.size}; g.CmdCopyBuffer(post[grp], X2.buffer, CX.buffer, 1, &r); }
                g.EndCommandBuffer(post[grp]);
            }
        }
    }
    // The state a prompt chunk changes in place (the recurrent layers' memory, the indexer's open group; keys and
    // values past the count are simply written again): taken before the chunk, put back when it is cancelled.
    struct Before { std::vector<std::vector<uint8_t>> parts; };
    Before state_before() {
        if (fixup != none) run(-1, false, false);   // a pending verification first
        Before b;
        auto take = [&](const Buffer& x) { b.parts.emplace_back(x.data, x.data + x.size); };
        for (auto& L : layers) { if (!L.full) { take(L.conv); take(L.memory); } else take(L.pending); }
        return b;
    }
    void state_back(const Before& b) {
        fixup = none; routed_src = nullptr;
        size_t k = 0;
        auto put = [&](Buffer& x) { std::memcpy(x.data, b.parts[k].data(), x.size); k++; };
        for (auto& L : layers) { if (!L.full) { put(L.conv); put(L.memory); } else put(L.pending); }
    }
    // For every group of the chunk: its kept columns back, its routed sums (chunk_experts) and their combine, layer
    // i's non-expert part, kept again (with the next layer's routing and expert inputs). One submission, one wait.
    void run_layer(int i, size_t from, size_t to) {
        require(i >= 0 && i < 40 && from < to && to <= pre.size(), "gpu layers: chunk layer");
        // Submissions of about a quarter of a second at most: a slower GPU must still draw the screen in between, and
        // its driver may take a longer one for a hang. The size follows the time the last one took.
        for (size_t at = from; at < to;) {
            const size_t n = std::min(per_submit, to - at);
            auto start = std::chrono::steady_clock::now();
            submit_groups(i, at, at + n);
            double each = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() / double(n);
            per_submit = std::clamp<size_t>(size_t(0.25 / std::max(each, 1e-5)), 4 * gpu_batch / MC, pre.size());
            at += n;
        }
    }
    size_t per_submit = 16 * gpu_batch / MC;   // groups
    void submit_groups(int i, size_t from, size_t to) {
        cols_now = MC;
        std::vector<VkCommandBuffer> list;
        list.reserve(3 * (to - from));
        for (size_t grp = from; grp < to; grp++) { list.push_back(pre[grp]); list.push_back(recorded[mode(MC)][size_t(i)]); list.push_back(post[grp]); }
        list.push_back(to_host);
        g.ResetFences(g.device, 1, &fence);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = uint32_t(list.size()); si.pCommandBuffers = list.data();
        g.check(g.QueueSubmit(g.queue, 1, &si, fence), "gpu layers: chunk layer submit");
        auto start = std::chrono::steady_clock::now();
        g.wait(fence);
        wait_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        submits++;
    }
    std::span<const float> expert_input(size_t c = 0) const { return {reinterpret_cast<const float*>(X2.data) + 2048 * c, 2048}; }
    Routing routing(size_t c = 0) const {
        Routing r; const uint8_t* b = RO.data + 128 * c;
        std::memcpy(r.ids.data(), b, 32); std::memcpy(r.coeff.data(), b + 32, 32); std::memcpy(&r.share, b + 64, 4);
        return r;
    }
    // experts the next layer's router picks for this layer's FFN input (top 8 of column c), valid after run(i)
    std::array<uint32_t, 8> predicted(size_t c = 0) const { std::array<uint32_t, 8> a; std::memcpy(a.data(), ROP.data + 128 * c, 32); return a; }
    Vec logits(size_t c = 0) const {
        Vec v;
        size_t n = 0;
        for (auto r : part_rows) n += r;
        v.reserve(n);
        for (size_t k = 0; k < part_rows.size(); k++) {
            auto* p = reinterpret_cast<const float*>(logit_parts[k].data) + c * part_rows[k];
            v.insert(v.end(), p, p + part_rows[k]);
        }
        return v;
    }
    // Columns of the token(s) about to run, from position pos: rotary tables and token parameters (same float math
    // as SparseKeys::rotate).
    void position(size_t pos, size_t columns = 1) {
        require(((columns >= 1 && columns <= drafts_max() + 1) || columns == gpu_batch || columns == MC) && pos + columns <= positions, "gpu layers: position beyond the GPU attention window");
        cols_now = columns; pos_now = pos;
        position_into(TOK.data, reinterpret_cast<float*>(ROPE.data), pos, columns);
    }
    static void position_into(uint8_t* tok_out, float* rope_out, size_t pos, size_t columns) {
        auto fill = [](float* o, size_t at) {
            for (int j = 0; j < 32; ++j) { float theta = float(at) * std::pow(1e7f, -float(j) / 32); o[j] = std::cos(theta); o[32 + j] = std::sin(theta); }
        };
        for (size_t c = 0; c < columns; c++) {
            size_t at = pos + c;
            auto* t = rope_out + 128 * c;
            fill(t, at); fill(t + 64, at + 1 >= 4 ? at + 1 - 4 : 0);
            // past 2051 keys the indexer picks 512 groups of 4 plus the incomplete last group (SparseKeys::select)
            const uint32_t count = uint32_t(at + 1), sparse = count / 4 > 512, n = sparse ? 2048 + count % 4 : count;
            uint32_t tok[4] = {uint32_t(at), n, sparse, (n + 127) / 128};
            std::memcpy(tok_out + 16 * c, tok, 16);
        }
    }
    // After a step that verified drafts: keep the state after the last accepted one. Applied by copies at the start of
    // the next submission.
    void verified(size_t accepted) { require(verifies(cols_now) && accepted < cols_now, "gpu layers: verified drafts"); fixup = int(accepted); fixup_drafts = cols_now - 1; }
    // One submission, then wait: pending fix-ups, optionally the routed experts of the previous layer
    // (GpuExperts::prepare() done) and their residual add, then optionally layer i's non-expert part or the head.
    void run(int i, bool experts = false, bool head = false) {
        require((i >= 0) + head <= 1 && (i >= 0 || experts || head || fixup != none), "gpu layers: bad submission");
        const size_t C = cols_now;
        auto t_record = std::chrono::steady_clock::now();
        std::array<VkCommandBuffer, 3> list{};
        uint32_t n = 0;
        if (experts || stamps || fixup != none) {
            g.ResetCommandBuffer(cmd, 0);
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            g.BeginCommandBuffer(cmd, &bi);
            if (stamps) { g.CmdResetQueryPool(cmd, stamps, 0, detail ? 3 + detail_max : 3); g.CmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, stamps, 0); }
            if (fixup != none) {
                for (auto& L : layers) {
                    const size_t kept = size_t(fixup);
                    if (kept && !L.full) { copy(cmd, L.memory_s[kept - 1], L.memory); copy(cmd, L.conv_s[kept - 1], L.conv); }
                    if (kept < fixup_drafts && L.full) copy(cmd, L.pending_s[kept], L.pending);
                }
                fixup = none;
            }
            if (experts) {
                barrier(cmd);
                if (routed_src) {   // a layer-major chunk's group: its routed sums, computed for the whole chunk
                    VkBufferCopy r{routed_off, 0, C * 2048 * 4};
                    g.CmdCopyBuffer(cmd, routed_src->buffer, chunk_y().buffer, 1, &r);
                } else if (detail) g.record(cmd, [&](int k) { g.CmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, stamps, 3 + detail_max - 4 + uint32_t(k)); });
                else g.record(cmd);
                barrier(cmd);
                uint32_t zero = 0;
                g.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, k_combine.pipe);
                g.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, k_combine.pl, 0, 1, routed_src ? &chunk_combine : &combine_set, 0, nullptr);
                g.CmdPushConstants(cmd, k_combine.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &zero);
                g.CmdDispatch(cmd, 32, uint32_t(C), 1);
            }
            if (stamps) {
                g.CmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, stamps, 1);
                if (i < 0 && !head) g.CmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, stamps, 2);
            }
            g.EndCommandBuffer(cmd);
            list[n++] = cmd;
        }
        require(!head || C <= verify_columns, "gpu layers: no head for a prompt batch");
        if (i >= 0) list[n++] = pos_now >= long_from && recorded_long[mode(C)][size_t(i)] ? recorded_long[mode(C)][size_t(i)] : recorded[mode(C)][i];
        if (head) list[n++] = recorded[mode(C)][40];
        list[n++] = to_host;
        g.ResetFences(g.device, 1, &fence);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = n; si.pCommandBuffers = list.data();
        auto t_submit = std::chrono::steady_clock::now();
        record_seconds += std::chrono::duration<double>(t_submit - t_record).count();
        g.check(g.QueueSubmit(g.queue, 1, &si, fence), "gpu layers: submit");
        auto start = std::chrono::steady_clock::now();
        submit_seconds += std::chrono::duration<double>(start - t_submit).count();
        g.wait(fence);
        wait_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        if (stamps) {
            uint64_t t[3];
            g.check(g.GetQueryPoolResults(g.device, stamps, 0, 3, sizeof t, t, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT), "gpu layers: stamps");
            gpu_expert_seconds += (t[1] - t[0]) * double(g.timestamp_ns) * 1e-9;
            gpu_layer_seconds += (t[2] - t[1]) * double(g.timestamp_ns) * 1e-9;
            if (detail && experts && !routed_src) {   // the routed experts' phases, by how many routes ran
                uint64_t q[3];
                g.check(g.GetQueryPoolResults(g.device, stamps, 3 + detail_max - 4, 3, sizeof q, q, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT), "gpu layers: expert stamps");
                const char* names[4] = {"moe gate/up", "moe quant", "moe down", "moe sum+combine"};
                uint64_t prev = t[0], ends[4] = {q[0], q[1], q[2], t[1]};
                for (int k = 0; k < 4; k++) {
                    auto& e = kernel_seconds["x" + std::to_string(C) + " " + names[k]];
                    e.first += (ends[k] - prev) * double(g.timestamp_ns) * 1e-9; e.second += k == 0 || k == 2 ? g.routes_now() : 1;
                    prev = ends[k];
                }
            }
            if (detail && i >= 0) {
                const auto& list = layers[i].steps[mode(C)];
                std::vector<uint64_t> q(std::min<size_t>(list.size(), detail_max - 4));
                g.check(g.GetQueryPoolResults(g.device, stamps, 3, uint32_t(q.size()), q.size() * 8, q.data(), 8,
                                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT), "gpu layers: kernel stamps");
                uint64_t prev = t[1];
                for (size_t k = 0; k < q.size(); k++) {
                    auto name = "x" + std::to_string(C) + " " + (list[k].k ? kernel_names[list[k].k] : std::string("copy"));
                    auto& e = kernel_seconds[name];
                    e.first += (q[k] - prev) * double(g.timestamp_ns) * 1e-9; e.second++;
                    prev = q[k];
                }
            }
        }
        routed_src = nullptr;
        submits++;
    }
    // The routed experts of one layer for a whole layer-major prompt chunk, in one submission: each expert runs once
    // over all the chunk's tokens routed to it (moe_gate_up_group, moe_down_group: TC tokens a workgroup, its weights
    // fetched once for them), then every token's weighted sum in rank order (moe_sum_group). x: the tokens' FFN
    // inputs; r: their routing; where[id]: the expert's cache chunk and byte offsets (only the ids r names). A group's
    // sums reach its combine through routed_from() before its next run().
    void chunk_experts(std::span<const Vec* const> x, std::span<const Routing> r, const std::array<GpuExperts::Route, 256>& where, PromptTimes* times) {
        const size_t T = r.size(), blocks = 2048 / 64;
        require(T > 0 && T <= prompt_chunk && (x.empty() || x.size() == T), "gpu layers: chunk experts");
        group_setup();
        auto* q8 = reinterpret_cast<int8_t*>(GX.data);
        auto* sc = reinterpret_cast<float*>(GXS.data);
        auto* sm = reinterpret_cast<int32_t*>(GXSUM.data);
        for (size_t t = 0; t < T; t++) {   // as GpuExperts::fill
            if (x.empty()) {   // CX already holds every group's inputs, in token order
                auto in = kept_input(t / MC, t % MC);
                for (size_t b = 0; b < blocks; b++) {
                    size_t i = t * blocks + b;
                    sc[i] = packed::quantize_sum(std::span<const float, 64>(in.data() + 64 * b, 64), q8 + 64 * i, sm[i]);
                }
                continue;
            }
            require(x[t]->size() == 2048, "gpu layers: expert input width");
            for (size_t b = 0; b < blocks; b++) {
                auto a = packed::quantize(std::span<const float, 64>(x[t]->data() + 64 * b, 64));
                int sum = 0;
                for (int i = 0; i < 64; i++) { q8[t * 2048 + b * 64 + i] = a.q[i]; sum += a.q[i]; }
                sc[t * blocks + b] = a.scale; sm[t * blocks + b] = sum;
            }
        }
        std::array<uint32_t, 256> count{}, first{}, next{};
        for (auto& ro : r) for (int k = 0; k < 8; k++) { require(ro.ids[k] < 256, "gpu router id"); count[ro.ids[k]]++; }
        for (size_t e = 1; e < 256; e++) first[e] = first[e - 1] + count[e - 1];
        next = first;
        auto* L = reinterpret_cast<uint32_t*>(GL.data);
        auto* co = reinterpret_cast<float*>(GC.data);
        for (size_t t = 0; t < T; t++)
            for (int k = 0; k < 8; k++) { uint32_t e = r[t].ids[k]; L[next[e]++] = uint32_t(t * 8 + k); co[t * 8 + k] = r[t].coeff[k]; }
        if (times) times->enter(PromptTimes::expert_submit);
        g.ResetCommandBuffer(gcmd, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        g.BeginCommandBuffer(gcmd, &bi);
        if (gstamps) { g.CmdResetQueryPool(gcmd, gstamps, 0, 5); g.CmdWriteTimestamp(gcmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, gstamps, 0); }
        auto mark = [&](uint32_t q) { if (gstamps) g.CmdWriteTimestamp(gcmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, gstamps, q); };
        barrier(gcmd);
        auto expert_set = [&](size_t chunk, int which) -> VkDescriptorSet {
            require(chunk < g.chunks.size() && g.chunks[chunk].buffer, "gpu layers: expert chunk");
            if (gsets.size() <= chunk) gsets.resize(chunk + 1);
            auto& sets = gsets[chunk];
            if (!sets[0]) {
                sets[0] = set(k_gug, {&GL, &GX, &GXS, &GXSUM, &GH, &g.chunks[chunk]}, gpool);
                sets[1] = set(k_dng, {&GL, &GHQ, &GHS, &GHSUM, &GP, &g.chunks[chunk]}, gpool);
            }
            return sets[which];
        };
        g.CmdBindPipeline(gcmd, VK_PIPELINE_BIND_POINT_COMPUTE, k_gug.pipe);
        for (size_t e = 0; e < 256; e++) {
            if (!count[e]) continue;
            const auto& w = where[e];
            require(w.gate % 4 == 0 && w.up % 4 == 0 && w.down % 4 == 0, "gpu layers: unaligned expert");
            VkDescriptorSet ds = expert_set(w.chunk, 0);
            uint32_t pc[6] = {512, uint32_t(blocks), first[e], count[e], uint32_t(w.gate / 4), uint32_t(w.up / 4)};
            g.CmdBindDescriptorSets(gcmd, VK_PIPELINE_BIND_POINT_COMPUTE, k_gug.pl, 0, 1, &ds, 0, nullptr);
            g.CmdPushConstants(gcmd, k_gug.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 24, pc);
            g.CmdDispatch(gcmd, (512 + group_wg - 1) / group_wg, (count[e] + group_tc - 1) / group_tc, 1);
        }
        mark(1);
        barrier(gcmd);
        uint32_t pq[2] = {512, 512 / 64};
        g.CmdBindPipeline(gcmd, VK_PIPELINE_BIND_POINT_COMPUTE, k_mq.pipe);
        g.CmdBindDescriptorSets(gcmd, VK_PIPELINE_BIND_POINT_COMPUTE, k_mq.pl, 0, 1, &gq_set, 0, nullptr);
        g.CmdPushConstants(gcmd, k_mq.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, pq);
        g.CmdDispatch(gcmd, 512 / 64, uint32_t(T * 8), 1);
        mark(2);
        barrier(gcmd);
        g.CmdBindPipeline(gcmd, VK_PIPELINE_BIND_POINT_COMPUTE, k_dng.pipe);
        for (size_t e = 0; e < 256; e++) {
            if (!count[e]) continue;
            const auto& w = where[e];
            VkDescriptorSet ds = expert_set(w.chunk, 1);
            uint32_t pc[6] = {2048, 512 / 64, first[e], count[e], uint32_t(w.down / 4), 0};
            g.CmdBindDescriptorSets(gcmd, VK_PIPELINE_BIND_POINT_COMPUTE, k_dng.pl, 0, 1, &ds, 0, nullptr);
            g.CmdPushConstants(gcmd, k_dng.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 24, pc);
            g.CmdDispatch(gcmd, (2048 + group_wg - 1) / group_wg, (count[e] + group_tc - 1) / group_tc, 1);
        }
        mark(3);
        barrier(gcmd);
        uint32_t rows = 2048;
        g.CmdBindPipeline(gcmd, VK_PIPELINE_BIND_POINT_COMPUTE, k_smg.pipe);
        g.CmdBindDescriptorSets(gcmd, VK_PIPELINE_BIND_POINT_COMPUTE, k_smg.pl, 0, 1, &gs_set, 0, nullptr);
        g.CmdPushConstants(gcmd, k_smg.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &rows);
        g.CmdDispatch(gcmd, 2048 / 256, uint32_t(T), 1);
        mark(4);
        g.EndCommandBuffer(gcmd);
        g.ResetFences(g.device, 1, &fence);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &gcmd;
        g.check(g.QueueSubmit(g.queue, 1, &si, fence), "gpu layers: chunk experts submit");
        auto start = std::chrono::steady_clock::now();
        g.wait(fence);
        double waited = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        wait_seconds += waited; chunk_expert_seconds += waited;
        if (gstamps) {
            uint64_t q[5];
            g.check(g.GetQueryPoolResults(g.device, gstamps, 0, 5, sizeof q, q, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT), "gpu layers: chunk stamps");
            for (int k = 0; k < 4; k++) chunk_phase[k] += (q[k + 1] - q[k]) * double(g.timestamp_ns) * 1e-9;
        }
        submits++;
    }
    void routed_from(size_t group) { routed_src = &GY; routed_off = group * MC * 2048 * 4; }
    bool timing() const { return stamps != VK_NULL_HANDLE; }
    double chunk_expert_seconds = 0, chunk_phase[4] = {};   // gate/up, quantization, down, sums (BUDDY_GPU_STAMPS)
private:
    VkQueryPool gstamps{};
    Buffer CS, CX, CT, CR;
    std::vector<VkCommandBuffer> pre, post;
    static constexpr uint32_t group_tc = 4, group_wg = 128;   // TC and WG of the group shaders
    Kernel k_gug, k_dng, k_smg, k_mq;
    Buffer GX, GXS, GXSUM, GL, GC, GH, GHQ, GHS, GHSUM, GP, GY;
    VkDescriptorPool gpool{};
    std::vector<std::array<VkDescriptorSet, 2>> gsets;
    VkDescriptorSet gq_set{}, gs_set{};
    VkCommandBuffer gcmd{};
    const Buffer* routed_src = nullptr;
    size_t routed_off = 0;
    void group_setup() {
        if (gcmd) return;
        const size_t T = prompt_chunk, R = T * 8;
        k_gug = kernel(spv::spv_moe_gate_up_group, 6, 24); k_dng = kernel(spv::spv_moe_down_group, 6, 24);
        k_smg = kernel(spv::spv_moe_sum_group, 3, 4); k_mq = kernel(spv::spv_moe_quant, 4, 8);
        GX = g.make(T * 2048); GXS = g.make(T * 32 * 4); GXSUM = g.make(T * 32 * 4);
        GL = g.make(R * 4); GC = g.make(R * 4);
        GH = g.make(R * 512 * 4); GHQ = g.make(R * 512); GHS = g.make(R * 8 * 4); GHSUM = g.make(R * 8 * 4);
        GP = g.make(R * 2048 * 4); GY = g.make(T * 2048 * 4);
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 6 * 520};
        VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO}; dpi.maxSets = 520; dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps;
        g.check(g.CreateDescriptorPool(g.device, &dpi, nullptr, &gpool), "gpu layers: chunk pool");
        gq_set = set(k_mq, {&GH, &GHQ, &GHS, &GHSUM}, gpool);
        gs_set = set(k_smg, {&GC, &GP, &GY}, gpool);
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; cbai.commandPool = g.cpool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
        g.check(g.AllocateCommandBuffers(g.device, &cbai, &gcmd), "gpu layers: chunk command buffer");
        if (stamps) {
            VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO}; qpi.queryType = VK_QUERY_TYPE_TIMESTAMP; qpi.queryCount = 5;
            g.check(g.CreateQueryPool(g.device, &qpi, nullptr, &gstamps), "gpu layers: chunk query pool");
        }
    }
public:
    // MTP draft block on the GPU. e: the token's embedding after nextn.enorm (2048); previous: the target's hidden
    // state at the previous position (8192); pos: the draft position. The draft KV state is uploaded once from the CPU
    // draft (prompt positions) with draft_upload().
    void draft_upload(const LayerState& st, size_t count) {
        auto& L = draft_block;
        require(count <= positions && st.keys.size() >= count * 512, "gpu layers: draft state");
        if (count) { std::memcpy(L.keys.data, st.keys.data(), count * 512 * 4); std::memcpy(L.values.data, st.values.data(), count * 512 * 4); }
        if (count / 4) std::memcpy(L.pooled.data, st.index.pooled.data(), count / 4 * 128 * 4);
        std::memcpy(L.pending.data, st.index.pending.data(), 128 * 4);
        draft_ready = true;
    }
    bool draft_on_gpu() const { return draft_ready; }
    void draft_download(LayerState& st, size_t count) {
        auto& L = draft_block;
        auto get = [](const Buffer& b, Vec& v, size_t n) { v.resize(n); if (n) std::memcpy(v.data(), b.data, n * 4); };
        get(L.keys, st.keys, count * 512); get(L.values, st.values, count * 512);
        get(L.pooled, st.index.pooled, count / 4 * 128);
        std::memcpy(st.index.pending.data(), L.pending.data, 128 * 4);
    }
    void draft_inputs(std::span<const float> e, std::span<const float> previous, size_t pos) {
        require(e.size() == 2048 && previous.size() == 8192, "gpu layers: draft inputs");
        std::memcpy(E.data, e.data(), 2048 * 4); std::memcpy(HPREV.data, previous.data(), 8192 * 4);
        position(pos, 1);
    }
    void submit_wait(std::initializer_list<VkCommandBuffer> list) {
        std::vector<VkCommandBuffer> v(list);
        v.push_back(to_host);
        g.ResetFences(g.device, 1, &fence);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = uint32_t(v.size()); si.pCommandBuffers = v.data();
        g.check(g.QueueSubmit(g.queue, 1, &si, fence), "gpu layers: submit");
        auto start = std::chrono::steady_clock::now();
        g.wait(fence);
        wait_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        submits++;
    }
    void draft_stage(size_t c, const Vec& e, const Vec& previous, size_t pos) {
        require(draft_group && c < gpu_batch && e.size() == 2048 && previous.size() == 8192 && pos < positions, "gpu layers: draft group");
        auto& in = draft_inputs8[c];
        std::memcpy(in.e.data, e.data(), in.e.size);
        std::memcpy(in.previous.data, previous.data(), in.previous.size);
        position_into(in.tok.data, reinterpret_cast<float*>(in.rope.data), pos, 1);
        if (c + 1 == gpu_batch) submit_wait({observe_group_cmd});
    }
    // A chain of drafts writes keys past the committed ones; only the pending index key can't simply be overwritten.
    Vec draft_streams() const { auto* p = reinterpret_cast<const float*>(HD.data); return Vec(p, p + 8192); }
    Vec draft_pending() const { auto* p = reinterpret_cast<const float*>(draft_block.pending.data); return Vec(p, p + 128); }
    void draft_pending(const Vec& v) { std::memcpy(draft_block.pending.data, v.data(), 128 * 4); }
    void draft_observe_token(std::span<const float> e, std::span<const float> previous, size_t pos) {
        draft_inputs(e, previous, pos);
        submit_wait({observe_cmd});
    }
    Vec draft_predict(std::span<const float> e, std::span<const float> previous, size_t pos) {
        draft_inputs(e, previous, pos);
        submit_wait({pre_cmd});
        auto r = routing(0);
        g.ResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        g.BeginCommandBuffer(cmd, &bi);
        auto dispatch = [&](const Kernel& k, VkDescriptorSet s, std::array<uint32_t, 10> pc, uint32_t gx, uint32_t gy = 1) {
            g.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, k.pipe);
            g.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, k.pl, 0, 1, &s, 0, nullptr);
            g.CmdPushConstants(cmd, k.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, k.push, pc.data());
            g.CmdDispatch(cmd, gx, gy, 1);
        };
        auto part_of = [&](uint32_t id) -> const ExpertPart& {
            for (auto& part : expert_parts) if (id >= part.first && id < part.first + part.count) return part;
            throw std::runtime_error("gpu layers: draft expert id");
        };
        barrier(cmd);
        for (uint32_t k = 0; k < 8; k++) {
            require(r.ids[k] < 256, "gpu layers: draft router id");
            auto& part = part_of(r.ids[k]);
            uint32_t local = uint32_t(r.ids[k] - part.first);
            dispatch(k_q4k, part.sets[0], {512, 8, 16, 1, 512, local * 512, k * 512, 0, 0}, 128);
            dispatch(k_q4k, part.sets[1], {512, 8, 16, 1, 512, local * 512, k * 512, 0, 0}, 128);
        }
        barrier(cmd);
        dispatch(k_swiglu, swiglu_set, {8 * 512}, 16);   // also quantizes h
        barrier(cmd);
        for (uint32_t k = 0; k < 8; k++) {
            auto& part = part_of(r.ids[k]);
            uint32_t local = uint32_t(r.ids[k] - part.first);
            dispatch(k_q4k, part.sets[2], {2048, 2, 8, 1, 2048, local * 2048, k * 2048, k * 128, k * 16}, 256);
        }
        barrier(cmd);
        dispatch(k_dsum, dsum_set, {0}, 8);
        barrier(cmd);
        dispatch(k_combine, dcombine_set, {0}, 32);
        g.EndCommandBuffer(cmd);
        submit_wait({cmd, draft_cmd});
        return draft_result();
    }
    // BUDDY_DRAFT_VOCAB=n: the draft head scores only token ids below n (its guess is then one of them; the target
    // still checks every guess, so the output is the same, only fewer guesses may be accepted).
    const size_t draft_vocab = [] { const char* v = getenv("BUDDY_DRAFT_VOCAB"); return v ? size_t(std::strtoull(v, nullptr, 10)) : size_t(0); }();
    Vec draft_result() const {
        if (!draft_vocab) return logits(0);
        auto* p = reinterpret_cast<const float*>(logit_parts[0].data);
        return Vec(p, p + std::min(draft_vocab, part_rows[0]));
    }
    // MTP draft head on the GPU: logits of the draft streams h (8192). Runs between decode steps (no layer in flight).
    Vec draft_logits(std::span<const float> h) {
        require(h.size() == 8192, "gpu layers: draft head input");   // reads no layer state: a pending fix-up may wait
        std::memcpy(HD.data, h.data(), 8192 * 4);
        g.ResetFences(g.device, 1, &fence);
        const VkCommandBuffer both[2] = {draft_cmd, to_host};
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 2; si.pCommandBuffers = both;
        g.check(g.QueueSubmit(g.queue, 1, &si, fence), "gpu layers: submit");
        auto start = std::chrono::steady_clock::now();
        g.wait(fence);
        wait_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        submits++;
        return draft_result();
    }
    // State moves between the CPU path (prompt batches) and the GPU path (decode). count = positions so far.
    void upload(int i, const LayerState& st, size_t count) {
        fixup = none;   // the uploaded state replaces everything, including a pending verification's fix-up
        auto& L = layers[i];
        auto put = [](Buffer& b, const Vec& v, size_t n) { require(v.size() >= n && n * 4 <= b.size, "gpu layers: state size"); if (n) std::memcpy(b.data, v.data(), n * 4); };
        if (!L.full) {
            if (st.conv.empty()) std::memset(L.conv.data, 0, L.conv.size); else put(L.conv, st.conv, 3 * 8192);
            if (st.memory.empty()) std::memset(L.memory.data, 0, L.memory.size); else put(L.memory, st.memory, 32 * 128 * 128);
        } else {
            require(count <= positions, "gpu layers: context beyond the GPU window");
            put(L.keys, st.keys, count * 512); put(L.values, st.values, count * 512);
            put(L.pooled, st.index.pooled, count / 4 * 128);
            std::memcpy(L.pending.data, st.index.pending.data(), 128 * 4);
        }
    }
    void download(int i, LayerState& st, size_t count) {
        if (fixup != none) run(-1, false, false);   // apply a pending verification first (fix-up only submission)
        auto& L = layers[i];
        auto get = [](const Buffer& b, Vec& v, size_t n) { v.resize(n); if (n) std::memcpy(v.data(), b.data, n * 4); };
        if (!L.full) { get(L.conv, st.conv, 3 * 8192); get(L.memory, st.memory, 32 * 128 * 128); }
        else {
            get(L.keys, st.keys, count * 512); get(L.values, st.values, count * 512);
            get(L.pooled, st.index.pooled, count / 4 * 128);
            std::memcpy(st.index.pending.data(), L.pending.data, 128 * 4);
        }
    }
};
inline void Reference::sync_states(bool to_gpu) {
    size_t n=history.size();
    for(int i=0;i<40;i++) {
        if(to_gpu) layers->upload(i,states[i],n);
        else layers->download(i,states[i],n);
    }
    gpu_state=to_gpu;
}
inline void Reference::gpu_verified(size_t accepted) {layers->verified(accepted);}
inline void Reference::draft_upload(const LayerState& st,size_t count) {layers->draft_upload(st,count);}
inline Vec Reference::draft_predict(const Vec& e,const Vec& previous,size_t pos) {return layers->draft_predict(e,previous,pos);}
inline void Reference::draft_download(LayerState& st,size_t count) {layers->draft_download(st,count);}
inline void Reference::draft_stage(size_t c,const Vec& e,const Vec& previous,size_t pos) {layers->draft_stage(c,e,previous,pos);}
inline void Reference::draft_observe(const Vec& e,const Vec& previous,size_t pos) {layers->draft_observe_token(e,previous,pos);}
// One decode step (one token, or the last token + the draft for MTP verification) with every layer's non-expert work
// on the GPU; routed experts through the GPU expert path, one submission per layer.
inline Batch Reference::forward_gpu(std::span<const uint32_t> tokens,Scores mode,Batch* hidden,Verification* verify) {
    const size_t base=history.size(),C=tokens.size();
    require(C==1 || (C>=2 && C<=drafts_max()+1 && verify) || (C==gpu_batch && !verify && mode==Scores::none),
            "gpu layers: one token, two for verification, or a prompt batch without scores");
    require(cache && cache->gpu(),"--gpu-layers needs --gpu-experts");
    if(!gpu_state) sync_states(true);
    Profile stats(profile);
    for(size_t c=0;c<C;c++) {
        auto embed=row(model.at("token_embd.weight"),tokens[c]);
        require(embed.size()==2048,"embedding dimension");
        auto streams=layers->streams(c);
        for(int j=0;j<4;++j) std::copy(embed.begin(),embed.end(),streams.begin()+2048*j);
    }
    {   // (a job already started for a draft is kept)
        auto next=history;
        for(auto t:tokens) {ple_ahead(t,next); next.push_back(t);}
    }
    layers->position(base,C);
    stats.mark(stats.embed);
    auto* gpu=cache->gpu();
    Batch x(C);
    if(cache) cache->prefetch(0);
    layers->run(0); 
    for(int i=0;i<40;++i) {
        prefix="blk."+std::to_string(i)+".";
        stats.mark(stats.attention);
        require(gpu_experts_usable(i),"--gpu-layers needs 2-bit overlay experts on the GPU");
        std::vector<GpuLayers::Routing> r(C);
        std::vector<int> active;
        for(size_t c=0;c<C;c++) {
            auto ro=layers->routing(c);
            r[c]=ro;
            for(int k=0;k<8;k++) {
                require(ro.ids[k]<256,"gpu router id");
                if(std::find(active.begin(),active.end(),int(ro.ids[k]))==active.end()) active.push_back(int(ro.ids[k]));
            }
            auto xin=layers->expert_input(c);
            x[c].assign(xin.begin(),xin.end());
        }
        // every routed expert resident (misses read now), then one submission: experts + residual + next layer.
        // While misses are read, the resident experts' gate/up already run (their own submission).
        auto acq=cache->acquire_start(i,active);
        std::vector<GpuExperts::Route> list;
        std::vector<uint8_t> resident;
        for(size_t c=0;c<C;c++)
            for(int k=0;k<8;k++) {
                size_t a=size_t(std::find(active.begin(),active.end(),int(r[c].ids[k]))-active.begin());
                auto at=cache->addresses(acq.slots[a]);
                auto gt=gpu->locate(at[0]), u=gpu->locate(at[1]), d=gpu->locate(at[2]);
                require(gt.first==u.first && u.first==d.first,"expert split across chunks");
                list.push_back({gt.first,gt.second,u.second,d.second,uint32_t(c),r[c].coeff[k]});
                resident.push_back(acq.resident[a]);
            }
        static const bool overlap=!getenv("BUDDY_NO_EXPERT_OVERLAP");
        const auto misses=size_t(std::count(resident.begin(),resident.end(),uint8_t(0)));
        if(overlap && misses && misses<resident.size()) gpu->start_resident(x,list,resident);
        cache->acquire_finish(acq);
        if(!gpu->split) gpu->prepare(x,list);
        stats.mark(stats.routed);
        if(i+1<40 && layers->predict) {
            // reads of the predicted next-layer experts overlap the coming submission
            std::vector<int> ids;
            for(size_t c=0;c<C;c++) for(auto id:layers->predicted(c)) ids.push_back(int(id));
            cache->prefetch_ids(i+1,ids,16);
        } else if(i+1<40 && cache) cache->prefetch(i+1);
        if(i==0) {
            layers->run(-1,true); 
            prefix="blk.1.";   // the per-layer embedding weights live under layer 1
            for(size_t c=0;c<C;c++) {
                if(verify && c) verify->ple[c-1]=ple_history;
                auto streams=layers->streams(c);
                Vec h(streams.begin(),streams.end());
                ple(h,tokens[c]);
                history.push_back(tokens[c]);
                std::copy(h.begin(),h.end(),streams.begin());
            }
            layers->run(1); 
        } else if(i<39) layers->run(i+1,true);
        else layers->run(-1,true,mode!=Scores::none);
        cache->release_all(acq.slots);
    }
    prefix.clear();
    if(hidden) {
        phase(PromptTimes::hidden);
        hidden->clear();
        for(size_t c=0;c<C;c++) {auto s=layers->streams(c); hidden->emplace_back(s.begin(),s.end());}
    }
    phase(PromptTimes::forward);
    if(mode==Scores::none) {stats.report(base,C); return {};}
    Batch logits;
    for(size_t c=(mode==Scores::last?C-1:0);c<C;c++) logits.push_back(layers->logits(c));
    for(auto& col:logits) {
        float zero=0;
        for(auto v:col) zero+=v*0;   // (anything but 0 from an infinity or a NaN)
        require(zero==0,"nonfinite logits");
    }
    stats.mark(stats.head);
    stats.report(base,C);
    return logits;
}
// A prompt chunk layer by layer: every group of gpu_chunk_batch tokens goes through layer i before any goes through layer
// i+1, so each routed expert the chunk needs in a layer is read once for the whole chunk instead of once per group
// (eight tokens touch about 56 of a layer's 256 experts, a chunk of hundreds nearly all of them). Between layers a
// group waits in host memory (GpuLayers::keep). The per-layer state (keys, values, recurrent memory) still advances
// group by group in prompt order, so the results are those of the group-by-group order. No scores.
inline void Reference::forward_chunk(std::span<const uint32_t> tokens,Batch* hidden) {
    const size_t B=gpu_chunk_batch,G=tokens.size()/B,base=history.size();
    require(G>0 && tokens.size()==G*B && base+tokens.size()<=gpu_positions,"gpu layers: a chunk of whole groups");
    require(cache && cache->gpu(),"--gpu-layers needs --gpu-experts");
    phase(PromptTimes::chunk);
    if(!gpu_state) sync_states(true);
    Profile stats(profile);
    auto* gpu=cache->gpu();
    struct Group {Batch x; std::vector<GpuLayers::Routing> r;};
    std::vector<Group> groups(G);
    phase(PromptTimes::positions);
    layers->chunk_begin(G,base);
    // Stop, a client that left and the heat limit are noticed between layers, not after the whole chunk. A chunk that
    // ends there puts every layer back to where it began, so what was read before it stays good.
    phase(PromptTimes::chunk);
    struct Rollback {
        Reference& ref; size_t base; Vec ple; GpuLayers::Before state; size_t hidden_size; Batch* hidden; bool armed=true, between=false;
        ~Rollback() {
            if(!armed) return;
            if(between) ref.cache->drop_prefetches();
            else ref.cache->broken();   // (it failed within a layer, whose experts are still held)
            ref.layers->state_back(state);
            ref.history.resize(base);
            ref.ple_history=std::move(ple);
            if(hidden) hidden->resize(hidden_size);
            ref.prefix.clear();
            ref.mid_step=false;
        }
    } rollback{*this,base,ple_history,layers->state_before(),hidden?hidden->size():0,hidden};
    static const bool grouped=!getenv("BUDDY_ROUTE_EXPERTS");
    static const char* cpu=getenv("BUDDY_PROMPT_CPU");
    static const bool reuse=grouped && cpu && View(cpu)=="1";
    auto position=[&](size_t g) {
        phase(PromptTimes::positions);
        if(reuse) layers->chunk_position(g,base);
        else layers->position(base+g*B,B);
    };
    auto collect=[&](size_t g) {   // after a group's run: its routing and expert inputs, its columns kept
        phase(PromptTimes::collect);
        auto& s=groups[g];
        s.r.resize(B); if(!reuse) s.x.resize(B);
        for(size_t c=0;c<B;c++) {
            s.r[c]=layers->routing(c);
            for(int k=0;k<8;k++) require(s.r[c].ids[k]<256,"gpu router id");
            if(reuse) continue;
            auto xin=layers->expert_input(c);
            s.x[c].assign(xin.begin(),xin.end());
        }
        phase(PromptTimes::keep);
        layers->keep(g);
    };
    auto collect_kept=[&](size_t g) {   // after run_layer: the same, from what the GPU kept
        phase(PromptTimes::collect);
        auto& s=groups[g];
        for(size_t c=0;c<B;c++) {
            s.r[c]=layers->kept_routing(g,c);
            for(int k=0;k<8;k++) require(s.r[c].ids[k]<256,"gpu router id");
            if(reuse) continue;
            auto xin=layers->kept_input(g,c);
            s.x[c].assign(xin.begin(),xin.end());
        }
    };
    // layers 1..38: every group in one submission (two: the next layer's reads start after the first quarter)
    static const bool batched=!getenv("BUDDY_GROUP_SUBMITS");
    prefix.clear();
    // the token-only half of every token's per-layer embedding, its projections batched over the chunk: on its own
    // thread while the GPU runs layer 0 for every group (it is needed after layer 0's experts)
    Batch ple_keys,ple_values;
    prefix="blk.1.";   // the per-layer embedding weights live under layer 1
    const Tensor& ple_key_w=weight("ple_key");
    const Tensor& ple_value_w=weight("ple_value");
    prefix.clear();
    auto ple_job=std::async(std::launch::async,[&,dot=gguf_dot::enabled,limit=worker_limit] {
        gguf_dot::enabled=dot; worker_limit=limit;   // (both are per thread: this one's are the request's)
        std::vector<uint32_t> all(history.begin(),history.end());
        all.insert(all.end(),tokens.begin(),tokens.end());
        const size_t at=history.size();
        Batch embs(tokens.size());
        // eight threads: the table rows are random reads of a 5 GB file, and the storage serves them in parallel
        auto t_emb=std::chrono::steady_clock::now();
        {
            // (a failure in one is the request's, not the process's: kept, and thrown once all have ended)
            const size_t lanes=8;
            std::array<std::exception_ptr,lanes> failure;
            auto lane=[&](size_t w) {
                try {
                    for(size_t c=w;c<tokens.size();c+=lanes)
                        embs[c]=ple_embedding(tokens[c],std::span<const uint32_t>(all).first(at+c));
                } catch(...) {failure[w]=std::current_exception();}
            };
            std::vector<std::future<void>> pool;   // (they join by themselves, also when one can't be started)
            for(size_t w=0;w<lanes;w++) pool.push_back(std::async(std::launch::async,lane,w));
            for(auto& t:pool) t.get();
            for(auto& e:failure) if(e) std::rethrow_exception(e);
        }
        auto t_proj=std::chrono::steady_clock::now();
        ple_keys=project(ple_key_w,embs);
        ple_values=project(ple_value_w,embs);
        if(getenv("BUDDY_CHUNK_TIMES"))
            std::fprintf(stderr,"chunk ple: table %.0f ms, projections %.0f ms\n",
                         std::chrono::duration<double,std::milli>(t_proj-t_emb).count(),
                         std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t_proj).count());
    });
    for(size_t g=0;g<G;g++) {   // layer 0's non-expert part
        phase(PromptTimes::embed);
        for(size_t c=0;c<B;c++) {
            auto embed=row(model.at("token_embd.weight"),tokens[g*B+c]);
            require(embed.size()==2048,"embedding dimension");
            auto streams=layers->streams(c);
            for(int j=0;j<4;++j) std::copy(embed.begin(),embed.end(),streams.begin()+2048*j);
        }
        position(g);
        phase(PromptTimes::layer_submit);
        layers->run(0);
        collect(g);
    }
    phase(PromptTimes::ple_wait);
    ple_job.get();
    phase(PromptTimes::chunk);
    stats.mark(stats.embed);
    static const bool times=getenv("BUDDY_CHUNK_TIMES")!=nullptr;
    auto t0=std::chrono::steady_clock::now();
    // live progress inside the chunk: its tokens count as read in proportion to the layers done (whole tokens are
    // only through the model at the end; history already holds them from layer 0 on)
    auto layer_done=[&](int i) {if(on_partial) on_partial(base+tokens.size()*size_t(i+1)/40);};
    for(int i=0;i<40;++i) {
        phase(PromptTimes::chunk);
        rollback.between=true;
        if(check_request) check_request();
        poll_thermal();
        rollback.between=false;
        prefix="blk."+std::to_string(i)+".";
        require(gpu_experts_usable(i),"--gpu-layers needs 2-bit overlay experts on the GPU");
        std::vector<int> active;
        std::array<int,256> at;
        at.fill(-1);
        for(auto& s:groups) for(auto& r:s.r) for(int k=0;k<8;k++)
            if(at[r.ids[k]]<0) {at[r.ids[k]]=int(active.size()); active.push_back(int(r.ids[k]));}
        phase(PromptTimes::cache);
        auto acq=cache->acquire_start(i,active);
        cache->acquire_finish(acq);
        phase(PromptTimes::expert_inputs);
        auto t_read=std::chrono::steady_clock::now();
        if(grouped) {
            std::array<GpuExperts::Route,256> where{};
            for(size_t a=0;a<active.size();a++) {
                const auto& v=cache->views(acq.slots[a]);
                auto gt=gpu->locate(v.gate.data.data()), u=gpu->locate(v.up.data.data()), d=gpu->locate(v.down.data.data());
                require(gt.first==u.first && u.first==d.first,"expert split across chunks");
                where[size_t(active[a])]={gt.first,gt.second,u.second,d.second,0,0.0f};
            }
            std::vector<const Vec*> xs;
            std::vector<GpuLayers::Routing> rs;
            for(auto& s:groups) for(size_t c=0;c<B;c++) {if(!reuse) xs.push_back(&s.x[c]); rs.push_back(s.r[c]);}
            layers->chunk_experts(xs,rs,where,prompt_times);
        }
        phase(PromptTimes::chunk);
        stats.mark(stats.routed);
        // the next layer's experts start reading once a quarter of the groups have named them (a chunk of hundreds of
        // tokens names nearly all of them by then); acquire_start(i+1) takes over the reads
        std::array<bool,256> named{};
        std::vector<int> ahead;
        bool asked=false;
        auto name_ahead=[&](size_t g) {
            for(auto& r:groups[g].r) for(int k=0;k<8;k++) if(!named[r.ids[k]]) {named[r.ids[k]]=true; ahead.push_back(int(r.ids[k]));}
        };
        if(grouped && batched && !layers->timing() && i>0 && i<39) {
            const size_t q=std::max<size_t>(1,G/4);
            phase(PromptTimes::layer_submit);
            layers->run_layer(i+1,0,q);
            for(size_t g=0;g<q;g++) {collect_kept(g); name_ahead(g);}
            if(q<G) {
                phase(PromptTimes::cache);
                cache->prefetch_ids(i+1,ahead,256);
                phase(PromptTimes::layer_submit);
                layers->run_layer(i+1,q,G);
                for(size_t g=q;g<G;g++) collect_kept(g);
            }
            phase(PromptTimes::cache);
            cache->release_all(acq.slots);
            stats.mark(stats.attention);
            if(times) {
                auto now=std::chrono::steady_clock::now();
                std::fprintf(stderr,"chunk layer %d: %.0f ms (experts read %.0f ms)\n",i,std::chrono::duration<double,std::milli>(now-t0).count(),
                             std::chrono::duration<double,std::milli>(t_read-t0).count());
                t0=now;
            }
            phase(PromptTimes::chunk);
            layer_done(i);
            continue;
        }
        for(size_t g=0;g<G;g++) {
            auto& s=groups[g];
            phase(PromptTimes::restore);
            layers->put_back(g);
            position(g);
            phase(PromptTimes::expert_inputs);
            if(grouped) layers->routed_from(g);
            else {
                std::vector<GpuExperts::Route> list;
                for(size_t c=0;c<B;c++)
                    for(int k=0;k<8;k++) {
                        const auto& v=cache->views(acq.slots[size_t(at[s.r[c].ids[k]])]);
                        auto gt=gpu->locate(v.gate.data.data()), u=gpu->locate(v.up.data.data()), d=gpu->locate(v.down.data.data());
                        require(gt.first==u.first && u.first==d.first,"expert split across chunks");
                        list.push_back({gt.first,gt.second,u.second,d.second,uint32_t(c),s.r[c].coeff[k]});
                    }
                gpu->prepare(s.x,list);
            }
            phase(PromptTimes::layer_submit);
            if(i==0) {
                layers->run(-1,true);
                phase(PromptTimes::ple_finish);
                prefix="blk.1.";   // the per-layer embedding weights live under layer 1
                for(size_t c=0;c<B;c++) {
                    auto streams=layers->streams(c);
                    Vec h(streams.begin(),streams.end());
                    ple_finish(h,ple_keys[g*B+c],ple_values[g*B+c]);
                    history.push_back(tokens[g*B+c]);
                    std::copy(h.begin(),h.end(),streams.begin());
                }
                phase(PromptTimes::layer_submit);
                layers->run(1);
            } else if(i<39) layers->run(i+1,true);
            else {
                layers->run(-1,true,false);
                phase(PromptTimes::hidden);
                if(hidden) for(size_t c=0;c<B;c++) {auto st=layers->streams(c); hidden->emplace_back(st.begin(),st.end());}
                s=Group{};
                continue;
            }
            collect(g);
            name_ahead(g);
            if(!asked && g+1<G && g+1>=std::max<size_t>(1,G/4)) {phase(PromptTimes::cache); cache->prefetch_ids(i+1,ahead,256); asked=true;}
        }
        phase(PromptTimes::cache);
        cache->release_all(acq.slots);
        stats.mark(stats.attention);
        if(times) {
            auto now=std::chrono::steady_clock::now();
            std::fprintf(stderr,"chunk layer %d: %.0f ms (experts read %.0f ms)\n",i,std::chrono::duration<double,std::milli>(now-t0).count(),
                         std::chrono::duration<double,std::milli>(t_read-t0).count());
            t0=now;
        }
        phase(PromptTimes::chunk);
        layer_done(i);
    }
    rollback.armed=false;
    prefix.clear();
    phase(PromptTimes::forward);
    stats.report(base,tokens.size());
}
}
