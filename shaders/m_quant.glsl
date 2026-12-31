// SPDX-License-Identifier: Apache-2.0
// A workgroup of 128 lanes makes int8 inputs of its 128 values h, in groups of 32 with a scale each and, with SUMS, their
// sums: group is the first of the four.
#extension GL_EXT_control_flow_attributes : require
shared float h[128];
#ifdef SUMS
shared int sums[128];
#endif
// To int8 with this scale, halves away from zero, as quant32.comp.
int to_int8(float v, float d) { return d > 0.0 ? int(clamp(sign(v) * floor(abs(v) / d + 0.5), -127.0, 127.0)) : 0; }
void quantise(uint lane, uint group) {
    uint l = lane & 31u, first = lane - l;
    barrier();
    if (l < 8u) {
        float peak = 0.0;
        for (uint i = 0u; i < 32u; i++) peak = max(peak, abs(h[first + i]));
        float d = peak / 127.0;
        uint word = 0u, at = group + lane / 32u;
        int sum = 0;
        [[unroll]] for (uint k = 0u; k < 4u; k++) { int q = to_int8(h[first + l * 4u + k], d); sum += q; word |= (uint(q) & 255u) << (8u * k); }
        Q[at * 8u + l] = word;
        if (l == 0u) QS[at] = d;
#ifdef SUMS
        sums[lane] = sum;
#endif
    }
#ifdef SUMS
    barrier();
    if (l == 0u) { int sum = 0; for (uint i = 0u; i < 8u; i++) sum += sums[lane + i]; QL[group + lane / 32u] = sum; }
#endif
}
