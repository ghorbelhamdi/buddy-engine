#!/bin/sh
# Snapdragon 8 Gen 3 (SM8650). Use a clang with the Hexagon target.
set -eu
cd "$(dirname "$0")/.."
mkdir -p build
"${DSP_CC:-clang}" --target=hexagon-unknown-none-elf -mcpu=hexagonv75 \
    -mhvx -mhvx-length=128b -mhvx-ieee-fp -O3 -fPIC -ffreestanding \
    -fno-builtin -fno-strict-aliasing -fvisibility=hidden -Wall -Wextra \
    -c dsp/buddy_q8.c -o build/buddy_q8.o
"${DSP_LD:-ld.lld}" -shared -T dsp/hexagon_skel.lds -soname libbuddy_q8_skel.so \
    -o build/libbuddy_q8_skel.so build/buddy_q8.o
