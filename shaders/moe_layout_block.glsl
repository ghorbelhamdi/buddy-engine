// SPDX-License-Identifier: Apache-2.0
// One block of 64 of the row that starts at word `row` (see moe_layout.glsl); expects row, blocks, b and TAKE(j, word).
{
#if LAYOUT == 0
    CODES2(row + b * 5u + 1u)
#elif LAYOUT == 1
    CODES2(row + blocks / 2u + b * 4u)
#elif LAYOUT == 2
    CODES2(row + blocks / 4u + b * 4u)
#elif LAYOUT == 5
    CODES2(row + blocks / 8u + b * 4u)
#elif LAYOUT == 3
    uint at = row + blocks / 8u + b * 3u;
    [[unroll]] for (uint w = 0u; w < 3u; w++) DIGITS(W[at + w], 3u, 5u, 5u * w)
    // digit b & 3 of the tail bytes
    uint t = W[row + blocks / 8u + blocks * 3u + b / 4u], m = ((b & 1u) * 2u + 1u) * ((b & 2u) * 4u + 1u);   // 3^(b & 3)
    uint e = (((t & EVEN) * m) & EVEN) * 3u, o = ((((t >> 8u) & EVEN) * m) & EVEN) * 3u;
    TAKE(15u, ((e >> 8u) & EVEN) | (o & ODD))
#elif LAYOUT == 4
    uint at = row + (b / 8u) * 27u, s = (b / 2u) & 3u, h = b & 1u;
    uint four = bitfieldExtract(W[at + 1u + s / 2u], int(((s & 1u) * 2u + h) * 8u), 8);
    uint pairs = W[at + 7u + 6u * s + h];
    [[unroll]] for (uint c = 0u; c < 2u; c++) {
        DIGITS(W[at + 3u + 6u * s + 2u * h + c], 3u, 5u, 8u * c)
        uint p = (pairs >> (16u * c)) & 255u, q = (pairs >> (16u * c + 8u)) & 255u, f = c == 0u ? four : four * 9u;
        SPREAD(p * 0x00090001u, p * 0x001B0003u, 8u * c + 5u)
        SPREAD(q * 0x00090001u, q * 0x001B0003u, 8u * c + 6u)
        SPREAD((p * 81u & 255u) | ((f & 255u) << 16u), (q * 81u & 255u) | ((f * 3u & 255u) << 16u), 8u * c + 7u)
    }
#elif LAYOUT == 6
    uint at = row + (b / 2u) * 10u, h = b & 1u;
    uint lo = W[at + 8u], hi = W[at + 9u];
    uint rest = h == 0u ? lo : (lo >> 24u) | (hi << 8u);
    [[unroll]] for (uint c = 0u; c < 2u; c++) {
        uint x = W[at + 4u * h + 2u * c], y = W[at + 4u * h + 2u * c + 1u], r = rest >> (12u * c);
        DIGITS(x & 0xFEFEFEFEu, 5u, 3u, 8u * c)
        DIGITS(y & 0xFEFEFEFEu, 5u, 3u, 8u * c + 3u)
        uint z = (r & 7u) | ((r & 0x38u) << 5u) | ((r & 0x1C0u) << 10u) | ((r & 0xE00u) << 15u);
        z = ((x & 0x01010101u) << 3u) | ((y & 0x01010101u) << 4u) | (z << 5u);
        DIGITS(z, 5u, 2u, 8u * c + 6u)
    }
#endif
}
