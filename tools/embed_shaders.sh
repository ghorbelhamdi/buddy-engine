#!/bin/sh
# Compile the per-layer GPU kernels to SPIR-V arrays included by src/gpu_layers.hpp (spv_<name>).
set -eu
cd "$(dirname "$0")/.."
for s in mix_norm q8_0_matvec mix_mid q4k_matvec q5k_matvec mix_combine quant32 delta_conv delta_rec residual \
         f32_matvec router_topk swiglu attn_prep attn_split attn_merge ffn_combine draft_pairs draft_sum idx_q idx_score idx_select; do
    glslangValidator -V --target-env vulkan1.3 --vn "spv_$s" "shaders/$s.comp" -o "src/spv_$s.inc" >/dev/null
done
# two-column variants for MTP verification (columns fixed at compile time; K-quant inputs read through the caches)
glslangValidator -V --target-env vulkan1.3 -DNC=2 -DXGLOBAL --vn spv_q4k_matvec2 shaders/q4k_matvec.comp -o src/spv_q4k_matvec2.inc >/dev/null
glslangValidator -V --target-env vulkan1.3 -DNC=2 -DXGLOBAL --vn spv_q5k_matvec2 shaders/q5k_matvec.comp -o src/spv_q5k_matvec2.inc >/dev/null
glslangValidator -V --target-env vulkan1.3 -DNC=2 --vn spv_f32_matvec2 shaders/f32_matvec.comp -o src/spv_f32_matvec2.inc >/dev/null
# eight columns for prompt batches (every column a real token): inputs through the caches, as for two
glslangValidator -V --target-env vulkan1.3 -DNC=8 -DXGLOBAL --vn spv_q4k_matvec8 shaders/q4k_matvec.comp -o src/spv_q4k_matvec8.inc >/dev/null
glslangValidator -V --target-env vulkan1.3 -DNC=4 -DXGLOBAL --vn spv_q4k_matvec4 shaders/q4k_matvec.comp -o src/spv_q4k_matvec4.inc >/dev/null
glslangValidator -V --target-env vulkan1.3 -DNC=8 -DXGLOBAL --vn spv_q5k_matvec8 shaders/q5k_matvec.comp -o src/spv_q5k_matvec8.inc >/dev/null
glslangValidator -V --target-env vulkan1.3 -DNC=8 --vn spv_f32_matvec8 shaders/f32_matvec.comp -o src/spv_f32_matvec8.inc >/dev/null
glslangValidator -V --target-env vulkan1.3 -DNC=8 --vn spv_q8_0_matvec8 shaders/q8_0_matvec.comp -o src/spv_q8_0_matvec8.inc >/dev/null
# one column, inputs through the caches: K-quant matrices wider than 4096 columns (shared staging holds 4096 int8)
glslangValidator -V --target-env vulkan1.3 -DXGLOBAL --vn spv_q4k_matvec_wide shaders/q4k_matvec.comp -o src/spv_q4k_matvec_wide.inc >/dev/null
glslangValidator -V --target-env vulkan1.3 -DXGLOBAL --vn spv_q5k_matvec_wide shaders/q5k_matvec.comp -o src/spv_q5k_matvec_wide.inc >/dev/null
# routed experts: one dispatch a (column, expert) route; variants by lanes per row (fewer lanes: more blocks each,
# fewer combining steps), picked by GpuExperts (BUDDY_MOE_LPR=<gate/up>,<down>)
for l in 16 8 4 2 1; do glslangValidator -V --target-env vulkan1.3 -Ishaders -DLPR=${l}u --vn spv_moe_gate_up_one_$l shaders/moe_gate_up_one.comp -o src/spv_moe_gate_up_one_$l.inc >/dev/null; done
for l in 8 4 2 1; do glslangValidator -V --target-env vulkan1.3 -Ishaders -DLPR=${l}u --vn spv_moe_down_one_$l shaders/moe_down_one.comp -o src/spv_moe_down_one_$l.inc >/dev/null; done
# prompt chunks read layer by layer: each routed expert once over all its tokens of the chunk, then the weighted sums
for s in moe_gate_up_group moe_down_group moe_sum_group; do
    glslangValidator -V --target-env vulkan1.3 --vn "spv_$s" "shaders/$s.comp" -o "src/spv_$s.inc" >/dev/null
done
# a prompt batch's attention with four query heads that share keys a workgroup
glslangValidator -V --target-env vulkan1.3 --vn spv_attn_split_heads shaders/attn_split_heads.comp -o src/spv_attn_split_heads.inc >/dev/null
