// SPDX-License-Identifier: Apache-2.0
// As moe_common.glsl, with one fixed binding per routed slot (W0..W15 at bindings 8..23), each pointing at the cache
// chunk that holds that slot's expert. Dynamic indexing (descriptor arrays, buffer device addresses) measured ~4x
// slower on Adreno 750; a switch on the workgroup-uniform slot keeps the fast load path.
layout(set=0,binding=8,std430) readonly buffer W0b { uint w[]; } W0;
layout(set=0,binding=9,std430) readonly buffer W1b { uint w[]; } W1;
layout(set=0,binding=10,std430) readonly buffer W2b { uint w[]; } W2;
layout(set=0,binding=11,std430) readonly buffer W3b { uint w[]; } W3;
layout(set=0,binding=12,std430) readonly buffer W4b { uint w[]; } W4;
layout(set=0,binding=13,std430) readonly buffer W5b { uint w[]; } W5;
layout(set=0,binding=14,std430) readonly buffer W6b { uint w[]; } W6;
layout(set=0,binding=15,std430) readonly buffer W7b { uint w[]; } W7;
layout(set=0,binding=16,std430) readonly buffer W8b { uint w[]; } W8;
layout(set=0,binding=17,std430) readonly buffer W9b { uint w[]; } W9;
layout(set=0,binding=18,std430) readonly buffer W10b { uint w[]; } W10;
layout(set=0,binding=19,std430) readonly buffer W11b { uint w[]; } W11;
layout(set=0,binding=20,std430) readonly buffer W12b { uint w[]; } W12;
layout(set=0,binding=21,std430) readonly buffer W13b { uint w[]; } W13;
layout(set=0,binding=22,std430) readonly buffer W14b { uint w[]; } W14;
layout(set=0,binding=23,std430) readonly buffer W15b { uint w[]; } W15;
uint wload(uint s, uint i) {
    switch (s) {
        case 0u: return W0.w[i]; case 1u: return W1.w[i]; case 2u: return W2.w[i]; case 3u: return W3.w[i]; case 4u: return W4.w[i]; case 5u: return W5.w[i]; case 6u: return W6.w[i]; case 7u: return W7.w[i]; case 8u: return W8.w[i]; case 9u: return W9.w[i]; case 10u: return W10.w[i]; case 11u: return W11.w[i]; case 12u: return W12.w[i]; case 13u: return W13.w[i]; case 14u: return W14.w[i];
        default: return W15.w[i];
    }
}
int block_dot(uint s, uint base, uint xbase) {
    int r = 0;
    for (uint k = 0u; k < 4u; k++) {
        uint w = wload(s, base + 1u + k);
        r += dotPacked4x8EXT(int(w & 0x03030303u), int(XQ_AT(xbase + k)));
        r += dotPacked4x8EXT(int((w >> 2u) & 0x03030303u), int(XQ_AT(xbase + 4u + k)));
        r += dotPacked4x8EXT(int((w >> 4u) & 0x03030303u), int(XQ_AT(xbase + 8u + k)));
        r += dotPacked4x8EXT(int((w >> 6u) & 0x03030303u), int(XQ_AT(xbase + 12u + k)));
    }
    return r;
}
float block_scale(uint s, uint base) { return uintBitsToFloat(wload(s, base)); }
