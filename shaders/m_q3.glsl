// SPDX-License-Identifier: Apache-2.0
// MiniCPM5's expert matrices, rows of three-bit weights (src/mcpm/arena.hpp, Slot), times int8 inputs.
//
// 128 rows lie side by side, a lane of a workgroup each: the n-th 16 bytes of all of them, then the next. So every load of
// a workgroup is one stretch of memory, and all lanes use the same inputs at the same time.
//
// 128 weights are 3 uvec4 a, b, c, eight weights in the same byte of the three. Most sit in the upper bits of a byte after
// at most one shift, as signed numbers: a byte is 32 * weight, with weights from -4 to 3, and no sum of the inputs is needed.
// Behind a row's codes the scales, 6-bit signed numbers, one for 16 weights: 5 in each of 3 words a block of 256, the last
// one in the words' upper two bits. Then a half float a block. value = d * scale * weight.
//
// Inputs: X int8, XS a scale for 32 of them.
#extension GL_EXT_integer_dot_product : require
#extension GL_EXT_control_flow_attributes : require
#define SLOT 28160u    // uvec4 a matrix
#define ROWS 128u
#define LATE 0x80000000u   // beside an expert's place: it was read after the router asked for it
#define GATE_UP 55u    // uvec4 a row of 2048: 48 of codes; for blocks 0..3, then 4..7, the first, second and third words of their scales; 8 half floats
#define DOWN 1760u     // uvec4 for 128 rows of 512: 6 a row of codes a block; the scales' first and second words; 2 words a row, the third ones; the half floats
// (a saturating sum that never saturates: the GPU has one instruction for it, but not for a sum of its own)
int dot16(ivec4 w, ivec4 x) {
    return dotPacked4x8AccSatEXT(w.x, x.x, dotPacked4x8AccSatEXT(w.y, x.y, dotPacked4x8AccSatEXT(w.z, x.z, dotPacked4x8EXT(w.w, x.w))));
}
int scale(uvec3 s, uint g) {   // of weights 16 g .. 16 g + 15 of a block
    if (g < 15u) return bitfieldExtract(int(s[g / 5u]), int(6u * (g % 5u)), 6);
    return ((int(s.z) >> 30) << 4) | int((s.y >> 30u) << 2u) | int(s.x >> 30u);
}
ivec4 weights(uvec4 a, uvec4 b, uvec4 c, uint j) {   // 16 j .. 16 j + 15 of the 128, times 32
    if (j < 6u) { uvec4 w = j < 2u ? a : j < 4u ? b : c; return ivec4(((j & 1u) != 0u ? w << 3u : w) & 0xe0e0e0e0u); }
    if (j == 6u) return ivec4(((a << 6u) & 0xc0c0c0c0u) | ((b << 5u) & 0x20202020u));
    return ivec4(((c << 6u) & 0xc0c0c0c0u) | ((b << 4u) & 0x20202020u));
}
float silu(float x) { return x / (1.0 + exp(-x)); }
