// D123. Only the final token projection reads these half weights. The
// embedding lookup, multimodal prefill, input vector and sums stay FP32.
#include <metal_stdlib>
using namespace metal;

kernel void pack_half_head(device half4 *out, device const float4 *src,
                           device atomic_uint *invalid, uint i [[thread_position_in_grid]]) {
    half4 w = half4(src[i]);
    if (!all(isfinite(w))) atomic_store_explicit(invalid, 1u, memory_order_relaxed);
    out[i] = w;
}

kernel void gemv_half_head(device float *out, device const float4 *x, device const half4 *w,
                           constant uint4 &p [[buffer(9)]], uint i [[thread_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    uint col = i / 32, k4 = p.y / 4;
    float sum = 0.f;
    for (uint k = lane; k < k4; k += 32)
        sum += dot(x[k], float4(w[col*k4 + k]));
    sum = simd_sum(sum);
    if (lane == 0) out[col] = sum;
}
