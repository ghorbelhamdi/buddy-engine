// SPDX-License-Identifier: Apache-2.0
// Row layouts of a routed expert's matrices, one reader for all of them. LAYOUT picks the layout at compile time:
//   0 BLOCK2   per 64: fp32 scale, 16 code bytes (as moe_common.glsl)
//   1 PLANE2H  row = fp16 scale per 64 | 16 code bytes per 64
//   2 PLANE2   row = u8 small-float scale per 64 | 16 code bytes per 64
//   3 PLANE3   row = u8 log scale per 128 | 12 bytes per 64: digits of 60 weights | 4 bytes per 256: the last 4 of each 64
//   4 TRIT     per 512: 108 bytes, base 3 (4 u8 log scales, 8 bytes of 4 digits, 96 bytes of 5)
//   5 TERN2    row = u8 log scale per 128 | 16 code bytes per 64 (2-bit codes 0..2)
//   6 FIVE     per 128: 40 bytes, base 5 (32 digit bytes, 6 bytes of 3-bit pieces, fp16 scale)
// moe_layout_block.glsl reads one block of 64: it hands word j (0..15), the unsigned codes of weights 4j .. 4j+3 in the
// order of the int8 inputs, to the including shader's TAKE(j, word), which dots it at once (keeping the 16 words in an
// array first made the same kernels a third slower on Adreno 750). block_scale is the block's scale.
// value = scale * (CODE_A * code - CODE_B), so a block's sum is CODE_A * dot(code, x) - CODE_B * sum(x).
#if LAYOUT <= 2
#define CODE_A 2
#define CODE_B 3
#elif LAYOUT <= 5
#define CODE_A 1
#define CODE_B 1
#else
#define CODE_A 1
#define CODE_B 2
#endif
#define PLAIN_CODES (LAYOUT <= 2 || LAYOUT == 5)   // 2-bit codes: cheap to unpack
const uint EVEN = 0x00FF00FFu, ODD = 0xFF00FF00u;

uint row_words(uint blocks) {
#if LAYOUT == 0 || LAYOUT == 6
    return blocks * 5u;
#elif LAYOUT == 1
    return blocks / 2u + blocks * 4u;
#elif LAYOUT == 2
    return blocks / 4u + blocks * 4u;
#elif LAYOUT == 5
    return blocks / 8u + blocks * 4u;
#else
    return blocks / 8u * 27u;
#endif
}
// u8 scale code k of a word, 0 is zero. PLANE2: a small float of 3 exponent and 5 mantissa bits, (32 + k % 32) *
// 2^(k / 32 - 14). The ternary layouts: 2^((k - 328) / 32).
float small_scale(uint word, uint byte) {
    uint k = bitfieldExtract(word, int(byte * 8u), 8);
    return k == 0u ? 0.0 : uintBitsToFloat((k << 18u) + (118u << 23u));
}
float log_scale(uint word, uint byte) {
    uint k = bitfieldExtract(word, int(byte * 8u), 8);
    return k == 0u ? 0.0 : exp2(float(k) * 0.03125 - 10.25);
}
float block_scale(uint row, uint b) {
#if LAYOUT == 0
    return uintBitsToFloat(W[row + b * 5u]);
#elif LAYOUT == 1
    vec2 s = unpackHalf2x16(W[row + b / 2u]);
    return (b & 1u) == 0u ? s.x : s.y;
#elif LAYOUT == 2
    return small_scale(W[row + b / 4u], b & 3u);
#elif LAYOUT == 3 || LAYOUT == 5
    return log_scale(W[row + b / 8u], (b / 2u) & 3u);
#elif LAYOUT == 4
    return log_scale(W[row + (b / 8u) * 27u], (b / 2u) & 3u);
#else
    return unpackHalf2x16(W[row + (b / 2u) * 10u + 9u]).y;
#endif
}
#define CODES2(at) [[unroll]] for (uint k = 0u; k < 4u; k++) { uint w = W[(at) + k]; \
    [[unroll]] for (uint f = 0u; f < 4u; f++) TAKE(4u * f + k, (w >> (2u * f)) & 0x03030303u) }
// Digits of the four bytes of x, most significant first, n words of them from word `to` on. Bytes are fractions of 256:
// times the base, the digit is what passes 256. Even and odd bytes apart, so nothing runs into its neighbour.
#define DIGITS(x, base, n, to) { uint e = (x) & EVEN, o = ((x) >> 8u) & EVEN; \
    [[unroll]] for (uint i = 0u; i < n; i++) { e *= base; o *= base; TAKE((to) + i, ((e >> 8u) & EVEN) | (o & ODD)) e &= EVEN; o &= EVEN; } }
// four digits of one byte into one word: digits 0, 2 in the even bytes, 1, 3 in the odd ones
#define SPREAD(a, z, to) TAKE(to, ((((a) & EVEN) * 3u >> 8u) & EVEN) | (((z) & EVEN) * 3u & ODD))
