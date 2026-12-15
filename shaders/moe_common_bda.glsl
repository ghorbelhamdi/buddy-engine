// SPDX-License-Identifier: Apache-2.0
// As moe_common.glsl, with weights reached through buffer device addresses (one 64-bit pointer per expert matrix),
// so an expert cache of several GiB needs no descriptor (maxStorageBufferRange is 128 MiB on Adreno 750).
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require
layout(buffer_reference, std430, buffer_reference_align=4) readonly buffer Words { uint w[]; };
int block_dot(Words m, uint base, uint xbase) {
    int s = 0;
    for (uint k = 0u; k < 4u; k++) {
        uint w = m.w[base + 1u + k];
        s += dotPacked4x8EXT(int(w & 0x03030303u), int(XQ_AT(xbase + k)));
        s += dotPacked4x8EXT(int((w >> 2u) & 0x03030303u), int(XQ_AT(xbase + 4u + k)));
        s += dotPacked4x8EXT(int((w >> 4u) & 0x03030303u), int(XQ_AT(xbase + 8u + k)));
        s += dotPacked4x8EXT(int((w >> 6u) & 0x03030303u), int(XQ_AT(xbase + 12u + k)));
    }
    return s;
}
