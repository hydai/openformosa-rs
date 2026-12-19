// Test-only alternative. Two offset-binary nibbles per byte, one scale
// per SIMD group. Adjacent lanes always live in the same 32-value group.
kernel void pack_q4(device uchar *codes, device float *scales, device const float *src,
                    uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    float value = src[i];
    float scale = simd_max(abs(value)) / 7.f;
    if (lane == 0) scales[i/32] = scale;
    float q = scale > 0.f ? round(value / scale) : 0.f;
    uint code = uint(clamp(q, -7.f, 7.f) + 8.f);
    uint other = simd_shuffle_xor(code, 1);
    if ((lane & 1) == 0) codes[i/2] = uchar(code | (other << 4));
}

inline float4 dequant4(uchar2 pair, float scale) {
    int4 q = int4(pair.x & 15, pair.x >> 4, pair.y & 15, pair.y >> 4);
    return float4(q - 8) * scale;
}

kernel void expand_q4(device float4 *out, device const uchar2 *codes, device const float *scales,
                      uint i [[thread_position_in_grid]]) {
    out[i] = dequant4(codes[i], scales[i/8]);
}

kernel void gemv_q4(device float *out, device const float4 *x, device const uchar2 *codes,
                    device const float *scales, constant uint4 &p [[buffer(9)]],
                    uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint col = i / 32, k4 = p.y / 4;
    float sum = 0.f;
    for (uint k = lane; k < k4; k += 32) {
        uint index = col*k4+k;
        sum += dot(x[k], dequant4(codes[index], scales[index/8]));
    }
    sum = simd_sum(sum);
    if (lane == 0) out[p.w + col] = sum;
}
