#!/bin/sh
# Small lossy round trip on the supplied IQ1_S model, for engineering tests only.
# Re-quantizing previously quantized tensors does not measure source model quality.
set -eu
cd "$(dirname "$0")/.."
first=${1:?pass first IQ1_S shard}
second=${2:?pass PLE shard}
out=${3:?pass a new output directory}
mkdir "$out"
build/buddy-convert "$first" "$out/layer.bme" overlay \
    blk.0.ffn_gate_exps.weight blk.0.hc_attn_up.weight
build/projections "$first" "$second" "$out/layer.bme"
build/benchmark "$first" "$second" "$out/layer.bme"
build/buddy-engine "$first" "$second" forward 760 >"$out/reference.f32"
build/buddy-engine --overlay "$out/layer.bme" "$first" "$second" forward 760 >"$out/packed.f32"
python3 tests/compare.py "$out/packed.f32" "$out/reference.f32"
