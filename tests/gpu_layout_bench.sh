#!/bin/sh
# Build and run tests/gpu_layout_bench.cpp: tests/gpu_layout_bench.sh [reps] [experts]. LPR=8|4|2|1 sets the gate/up
# lanes per row of the candidate kernels (default 4); today's kernels keep the lanes the engine uses (4 and 2).
# TOKENS=n: tokens an expert in the prompt kernels (default 4). FLAGS: more shader options, e.g. -DTC=4u.
# Needs glslangValidator and the Vulkan headers; takes about 45 MB of memory for each 8 experts.
set -eu
FLAGS=${FLAGS:-}
cd "$(dirname "$0")/.."
out=build/layout-spv; mkdir -p "$out"
glsl() { glslangValidator -V --target-env vulkan1.3 -Ishaders "$@" >/dev/null; }
glsl -DLPR=${LPR:-4}u shaders/moe_gate_up_one.comp -o "$out/gate_today.spv"
glsl -DLPR=2u shaders/moe_down_one.comp -o "$out/down_today.spv"
glsl shaders/moe_gate_up_group.comp -o "$out/gate_group_today.spv"
glsl shaders/moe_down_group.comp -o "$out/down_group_today.spv"
for l in 0 1 2 3 4 5 6; do
    glsl -DLAYOUT=$l $FLAGS -DLPR=${LPR:-4}u shaders/moe_gate_up_row.comp -o "$out/gate_$l.spv"
    glsl -DLAYOUT=$l $FLAGS -DLPR=2u shaders/moe_down_row.comp -o "$out/down_$l.spv"
    glsl -DLAYOUT=$l $FLAGS -DPAIR -DLPR=${LPR:-4}u shaders/moe_gate_up_row.comp -o "$out/gate2_$l.spv"
    glsl -DLAYOUT=$l $FLAGS -DPAIR -DLPR=2u shaders/moe_down_row.comp -o "$out/down2_$l.spv"
    glsl -DLAYOUT=$l $FLAGS shaders/moe_gate_up_group_row.comp -o "$out/gate_group_$l.spv"
    glsl -DLAYOUT=$l $FLAGS shaders/moe_down_group_row.comp -o "$out/down_group_$l.spv"
done
glsl shaders/moe_quant.comp -o "$out/quant.spv"
glsl shaders/moe_quant_rotate.comp -o "$out/quant_rotate.spv"
glsl shaders/moe_sum.comp -o "$out/sum.spv"
"${CXX:-c++}" -std=c++20 -O3 -Wall -pthread tests/gpu_layout_bench.cpp -lvulkan -o build/gpu_layout_bench
if [ -e /system/lib64/libvulkan.so ]; then export LD_PRELOAD=/system/lib64/libvulkan.so; fi
exec build/gpu_layout_bench "$out" "$@"
