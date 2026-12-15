// SPDX-License-Identifier: Apache-2.0
// Quantize the QN values of a QN-lane workgroup (one per lane, all lanes call, no lane may have returned) to int8 in
// groups of 32: scale absmax / 127, round half away from zero, the group's int8 sum; group index goff + lane / 32.
// Same formula as quant32.comp, so the results are identical; saves its dispatch and barrier.
// Needs bindings QO (uint, 8 words per group), QSO (float), QSUMO (int) declared by the includer.
shared float qw_peak[QN];
shared int qw_val[QN];
void quant_wg(float v, uint lane, uint goff) {
    uint k = lane % 32u;
    qw_peak[lane] = abs(v);
    barrier();
    for (uint s = 16u; s > 0u; s >>= 1u) { if (k < s) qw_peak[lane] = max(qw_peak[lane], qw_peak[lane + s]); barrier(); }
    float d = qw_peak[lane - k] / 127.0;
    int q = d > 0.0 ? int(clamp(sign(v) * floor(abs(v) / d + 0.5), -127.0, 127.0)) : 0;
    qw_val[lane] = q;
    barrier();
    uint g = goff + lane / 32u, first = lane - k;
    if (k < 8u) {
        uint o = first + 4u * k;
        QO[g * 8u + k] = (uint(qw_val[o]) & 255u) | ((uint(qw_val[o + 1u]) & 255u) << 8u) |
                         ((uint(qw_val[o + 2u]) & 255u) << 16u) | ((uint(qw_val[o + 3u]) & 255u) << 24u);
    }
    if (k == 0u) {
        int sum = 0;
        for (uint j = 0u; j < 32u; j++) sum += qw_val[first + j];
        QSO[g] = d; QSUMO[g] = sum;
    }
}
