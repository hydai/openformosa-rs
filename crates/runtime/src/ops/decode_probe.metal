// Test-only single-row FP32 comparison. Each output has the original lane
// assignment, float4 dot order and SIMD reduction. Only x is shared.
#include <metal_stdlib>
using namespace metal;

template <uint N>
inline void project(device float *out, device const float4 *x,
                    device const float4 *w, uint4 p, uint tid, uint lane) {
    uint col = (tid / 32) * N;
    uint k4 = p.y / 4;
    float sums[N] = {};
    for (uint k = lane; k < k4; k += 32) {
        float4 v = x[k];
        for (uint j = 0; j < N; ++j)
            sums[j] += dot(v, w[(col + j) * k4 + k]);
    }
    for (uint j = 0; j < N; ++j) {
        float y = simd_sum(sums[j]);
        if (lane == 0) out[p.w + col + j] = y;
    }
}

#define SINGLE_ROW(N) \
kernel void single_##N(device float *out, device const float4 *x, \
                       device const float4 *w, constant uint4 &p [[buffer(9)]], \
                       uint tid [[thread_position_in_grid]], \
                       uint lane [[thread_index_in_simdgroup]]) { \
    project<N>(out, x, w, p, tid, lane); \
}
SINGLE_ROW(1)
SINGLE_ROW(2)
SINGLE_ROW(4)
