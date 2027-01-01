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
# three to six columns: a token and two to five drafts
for n in 3 4 5 6; do
    glslangValidator -V --target-env vulkan1.3 -DNC=$n -DXGLOBAL --vn spv_q4k_matvec$n shaders/q4k_matvec.comp -o src/spv_q4k_matvec$n.inc >/dev/null
    glslangValidator -V --target-env vulkan1.3 -DNC=$n -DXGLOBAL --vn spv_q5k_matvec$n shaders/q5k_matvec.comp -o src/spv_q5k_matvec$n.inc >/dev/null
    glslangValidator -V --target-env vulkan1.3 -DNC=$n --vn spv_f32_matvec$n shaders/f32_matvec.comp -o src/spv_f32_matvec$n.inc >/dev/null
done
# eight columns for prompt batches (every column a real token): inputs through the caches, as for two
glslangValidator -V --target-env vulkan1.3 -DNC=8 -DXGLOBAL --vn spv_q4k_matvec8 shaders/q4k_matvec.comp -o src/spv_q4k_matvec8.inc >/dev/null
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
# the smaller expert encodings (shaders/moe_layout.glsl): one column, a pair of columns that share the expert, and the
# prompt kernels
for l in plane2:2 trit:4 five:6; do
    e=${l%:*}; n=${l#*:}
    row() { glslangValidator -V --target-env vulkan1.3 -Ishaders -DLAYOUT=$n "$@" >/dev/null; }
    row -DLPR=4u --vn spv_moe_gate_up_$e shaders/moe_gate_up_row.comp -o src/spv_moe_gate_up_$e.inc
    row -DLPR=4u -DPAIR --vn spv_moe_gate_up_${e}_pair shaders/moe_gate_up_row.comp -o src/spv_moe_gate_up_${e}_pair.inc
    row -DLPR=2u --vn spv_moe_down_$e shaders/moe_down_row.comp -o src/spv_moe_down_$e.inc
    row -DLPR=2u -DPAIR --vn spv_moe_down_${e}_pair shaders/moe_down_row.comp -o src/spv_moe_down_${e}_pair.inc
    row --vn spv_moe_gate_up_group_$e shaders/moe_gate_up_group_row.comp -o src/spv_moe_gate_up_group_$e.inc
    row --vn spv_moe_down_group_$e shaders/moe_down_group_row.comp -o src/spv_moe_down_group_$e.inc
done
for s in moe_quant moe_quant_rotate moe_sum; do
    glslangValidator -V --target-env vulkan1.3 --vn "spv_$s" "shaders/$s.comp" -o "src/spv_$s.inc" >/dev/null
done
# prompt chunks read layer by layer: each routed expert once over all its tokens of the chunk, then the weighted sums
for s in moe_gate_up_group moe_down_group moe_sum_group; do
    glslangValidator -V --target-env vulkan1.3 --vn "spv_$s" "shaders/$s.comp" -o "src/spv_$s.inc" >/dev/null
done
# a prompt batch's attention with four query heads that share keys a workgroup
glslangValidator -V --target-env vulkan1.3 --vn spv_attn_split_heads shaders/attn_split_heads.comp -o src/spv_attn_split_heads.inc >/dev/null
glslangValidator -V --target-env vulkan1.3 -DPROMPT --vn spv_attn_prompt shaders/attn_split_heads.comp -o src/spv_attn_prompt.inc >/dev/null
# Dense prompt projections, 32 columns
for bits in 4 5 8; do
    glslangValidator -V --target-env vulkan1.3 -DBITS=$bits --vn spv_prompt_q$bits shaders/prompt_tile.comp -o src/spv_prompt_q$bits.inc >/dev/null
done
glslangValidator -V --target-env vulkan1.3 -DBITS=5 -DQ5_PAIRS --vn spv_prompt_q5_pairs shaders/prompt_tile.comp -o src/spv_prompt_q5_pairs.inc >/dev/null
glslangValidator -V --target-env vulkan1.3 -DBITS=5 -DQ5_PAIRS -DSHORT_ROW --vn spv_prompt_q5_short shaders/prompt_tile.comp -o src/spv_prompt_q5_short.inc >/dev/null
glslangValidator -V --target-env vulkan1.3 -DNC=8 -DPROMPT --vn spv_prompt_f32 shaders/f32_matvec.comp -o src/spv_prompt_f32.inc >/dev/null
# Eight consecutive prompt steps with state held across the block
for s in delta_conv8 delta_rec8 delta_finish; do
    glslangValidator -V --target-env vulkan1.3 --vn "spv_$s" "shaders/$s.comp" -o "src/spv_$s.inc" >/dev/null
done
for s in attn_prompt prompt_q5_pairs prompt_q5_short prompt_q4 prompt_q5 prompt_q8 prompt_f32 delta_conv8 delta_rec8 delta_finish; do
    sed -i '1i// SPDX-License-Identifier: Apache-2.0' "src/spv_$s.inc"
done
# MiniCPM5 (src/mcpm)
own() {   # name, shader, options
    name=$1; shader=$2; shift 2
    glslangValidator -V --target-env vulkan1.3 -Ishaders "$@" --vn "spv_m_$name" "shaders/$shader.comp" -o "src/mcpm/spv_m_$name.inc" >/dev/null
    sed -i '1i// SPDX-License-Identifier: Apache-2.0' "src/mcpm/spv_m_$name.inc"
}
for s in norm router gate_up down gate_up_group down_group sum_group silu prep split merge; do own $s m_$s; done
own unpack m_unpack
own unpack_down m_unpack -DDOWN
own score f32_matvec
own score_many m_score
own jobs m_jobs
own gate_up_few m_gate_up_group -DNC=1u
own down_few m_down_group -DNC=1u
# dense matrices of four and six bits: one token, or as many tokens and rows a workgroup as were fastest for a few, for many
own dense4 m_dense -DBITS=4
own dense6 m_dense -DBITS=6
# few rows: more lanes a row, which are done sooner
own dense4_few m_dense -DBITS=4 -DPARTS=4
own dense6_few m_dense -DBITS=6 -DPARTS=2
own dense4_two m_dense -DBITS=4 -DNC=2u -DNR=2u -DHALVES
own dense4_three m_dense -DBITS=4 -DNC=3u -DNR=2u -DHALVES
own dense4_four_few m_dense -DBITS=4 -DNC=4u -DPARTS=2
own dense6_four_few m_dense -DBITS=6 -DNC=4u -DPARTS=2
own dense4_many m_dense -DBITS=4 -DNC=8u -DNR=2u
own dense6_many m_dense -DBITS=6 -DNC=4u -DNR=2u
# the output: rough scores for one state or up to four a workgroup, the best words, their exact scores
own head1 m_head
own head4 m_head -DNC=4u
own head_count m_head_count
own head_pick m_head_pick
own head_exact m_head_exact
