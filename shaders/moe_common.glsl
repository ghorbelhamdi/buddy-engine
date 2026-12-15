// SPDX-License-Identifier: Apache-2.0
// Shared helpers for the routed-expert shaders. Weights are BME1 2-bit blocks read in place: 5 words per block of
// 64 (fp32 scale, then 16 code bytes; byte j holds channels j, j+16, j+32, j+48 at bits 0, 2, 4, 6), so
// (word_k >> 2f) & 0x03030303 is the packed codes of channels 16f + 4k .. 16f + 4k + 3 and pairs with input word
// 4f + k of int8 activations in natural order. value = scale * (2c - 3): dot = 2 dot(c, x) - 3 sum(x).
int block_dot(uint base, uint xbase) {
    int s = 0;
    for (uint k = 0u; k < 4u; k++) {
        uint w = W[base + 1u + k];
        s += dotPacked4x8EXT(int(w & 0x03030303u), int(XQ_AT(xbase + k)));
        s += dotPacked4x8EXT(int((w >> 2u) & 0x03030303u), int(XQ_AT(xbase + 4u + k)));
        s += dotPacked4x8EXT(int((w >> 4u) & 0x03030303u), int(XQ_AT(xbase + 8u + k)));
        s += dotPacked4x8EXT(int((w >> 6u) & 0x03030303u), int(XQ_AT(xbase + 12u + k)));
    }
    return s;
}
