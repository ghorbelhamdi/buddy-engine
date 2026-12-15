// SPDX-License-Identifier: Apache-2.0
// As moe_common.glsl, with the expert arena bound as an array of <= 128 MiB chunks (maxStorageBufferRange on Adreno
// 750 is 128 MiB; buffer device addresses measured 4x slower). A matrix is addressed by (chunk, word offset).
#extension GL_EXT_nonuniform_qualifier : require
layout(set=0,binding=7,std430) readonly buffer Chunks { uint w[]; } C[];
int block_dot(uint ch, uint base, uint xbase) {
    int s = 0;
    for (uint k = 0u; k < 4u; k++) {
        uint w = C[nonuniformEXT(ch)].w[base + 1u + k];
        s += dotPacked4x8EXT(int(w & 0x03030303u), int(XQ_AT(xbase + k)));
        s += dotPacked4x8EXT(int((w >> 2u) & 0x03030303u), int(XQ_AT(xbase + 4u + k)));
        s += dotPacked4x8EXT(int((w >> 4u) & 0x03030303u), int(XQ_AT(xbase + 8u + k)));
        s += dotPacked4x8EXT(int((w >> 6u) & 0x03030303u), int(XQ_AT(xbase + 12u + k)));
    }
    return s;
}
float block_scale(uint ch, uint base) { return uintBitsToFloat(C[nonuniformEXT(ch)].w[base]); }
