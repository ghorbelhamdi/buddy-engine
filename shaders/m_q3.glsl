// SPDX-License-Identifier: Apache-2.0
// MiniCPM5's expert matrices, rows of three-bit weights (src/mcpm/arena.hpp, Slot), times int8 inputs.
//
// A block of 256 weights is 6 uvec4: low0 (4), high (2). Weight i of a half block of 128 sits in byte i % 32: bits
// 2 * (i / 32) of the low bytes; its high bit is bit 4 * half + i / 32 of the high bytes. So 32 weights are one mask
// and one shift of two uvec4. Behind the 4096 blocks, for every two of them, 7 words: 3 of scales each, two half floats.
// value = d * (scale6 - 32) * (code - 4), a scale for 16 weights.
//
// Inputs: X int8, XS a scale for 32 of them, XM their sums over 16.
#extension GL_EXT_integer_dot_product : require
#extension GL_EXT_control_flow_attributes : require
#define SLOT 28160u    // uvec4 a matrix
#define SIDE 98304u    // first word behind the blocks
int dot16(uvec4 w, ivec4 x) {
    return dotPacked4x8EXT(int(w.x), x.x) + dotPacked4x8EXT(int(w.y), x.y) + dotPacked4x8EXT(int(w.z), x.z) + dotPacked4x8EXT(int(w.w), x.w);
}
int scale(uvec3 s, uint g) {   // of weights 16 g .. 16 g + 15
    uint low = (g < 4u ? s.x : g < 8u ? s.y : g < 12u ? s.x >> 4u : s.y >> 4u) >> (8u * (g & 3u));
    uint high = s.z >> (8u * (g & 3u) + 2u * (g >> 2u));
    return int((low & 15u) | ((high & 3u) << 4u)) - 32;
}
uvec4 codes(uvec4 low, uvec4 high, uint half_block, uint k) {
    return ((low >> (2u * k)) & 0x03030303u) | (((high >> (4u * half_block + k)) & 0x01010101u) << 2u);
}
float silu(float x) { return x / (1.0 + exp(-x)); }
// To int8 with this scale, halves away from zero, as quant32.comp.
int to_int8(float v, float d) { return d > 0.0 ? int(clamp(sign(v) * floor(abs(v) / d + 0.5), -127.0, 127.0)) : 0; }
