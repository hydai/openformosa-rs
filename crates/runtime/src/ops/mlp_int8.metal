// BlackBear MLP weight compression. One SIMD group owns a contiguous group
// of 32 or 128 weights. Both Barbet MLP inner dimensions divide by 128.
#include <metal_stdlib>
using namespace metal;

kernel void pack_q8(device char *codes, device float *scales, device const float *src,
                    constant uint4 &p [[buffer(9)]], uint i [[thread_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]]) {
    uint group = i / 32;
    uint start = group * p.x + lane;
    float peak = 0.f;
    for (uint j = 0; j < p.x; j += 32)
        peak = max(peak, abs(src[start+j]));
    float scale = simd_max(peak) / 127.f;
    if (lane == 0) scales[group] = scale;
    for (uint j = 0; j < p.x; j += 32) {
        float q = scale > 0.f ? round(src[start+j] / scale) : 0.f;
        codes[start+j] = char(clamp(q, -127.f, 127.f));
    }
}

#ifdef DIAGNOSTIC_Q8
// D133. Causal rows of one draft, including the K/V output offset. Keep
// the serial kernels' lane order and share each weight across up to 8 rows.
kernel void verify_f32(device float *out, device const float4 *x, device const float4 *weights,
                       PARAMS, INDEX, LANE) {
    uint col = i / 32, k4 = p.y / 4;
    float sums[8] = {};
    for (uint k = lane; k < k4; k += 32) {
        float4 w = weights[col*k4+k];
        for (uint row = 0; row < p.x; ++row)
            sums[row] += dot(x[row*k4+k], w);
    }
    for (uint row = 0; row < p.x; ++row) {
        float v = simd_sum(sums[row]);
        if (lane == 0) out[p.w + row*p.z + col] = v;
    }
}

kernel void verify_q8(device float *out, device const float4 *x, device const char4 *codes,
                      device const float *scales, PARAMS, INDEX, LANE) {
    uint col = i / 32, k4 = p.y / 4;
    float sums[8] = {};
    for (uint k = lane; k < k4; k += 32) {
        uint index = col*k4+k;
        float4 w = float4(codes[index]) * scales[index >> 3];
        for (uint row = 0; row < p.x; ++row)
            sums[row] += dot(x[row*k4+k], w);
    }
    for (uint row = 0; row < p.x; ++row) {
        float v = simd_sum(sums[row]);
        if (lane == 0) out[row*p.z + col] = v;
    }
}

// Materialization is a diagnostic reference. Normal Q8 decoding only
// expands four values at a time in registers.
kernel void expand_q8(device float4 *out, device const char4 *codes, device const float *scales,
                      constant uint4 &p [[buffer(9)]], uint i [[thread_position_in_grid]]) {
    out[i] = float4(codes[i]) * scales[i >> p.x];
}

#endif

kernel void gemv_q8(device float *out, device const float4 *x, device const char4 *codes,
                    device const float *scales, constant uint4 &p [[buffer(9)]],
                    uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint col = i / 32, k4 = p.y / 4;
    float sum = 0.f;
    for (uint k = lane; k < k4; k += 32) {
        uint index = col*k4+k;
        float4 w = float4(codes[index]) * scales[index >> p.x];
        sum += dot(x[k], w);
    }
    sum = simd_sum(sum);
    if (lane == 0) out[p.w + col] = sum;
}

#ifdef VALIDATE_Q8_SWIGLU
// D128. Each SIMD group computes the two projections for a single output.
// Keep the lane order, scaled float4 dot products and reductions of gemv_q8.
kernel void swiglu_q8(device float *out, device const float4 *x,
                      device const char4 *gate, device const float *gate_scales,
                      device const char4 *up, device const float *up_scales,
                      constant uint4 &p [[buffer(9)]], uint i [[thread_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]) {
    uint col = i / 32, k4 = p.y / 4;
    float g = 0.f, u = 0.f;
    for (uint k = lane; k < k4; k += 32) {
        uint index = col*k4+k;
        float4 v = x[k];
        g += dot(v, float4(gate[index]) * gate_scales[index >> p.x]);
        u += dot(v, float4(up[index]) * up_scales[index >> p.x]);
    }
    g = simd_sum(g);
    u = simd_sum(u);
    if (lane == 0) out[col] = silu(g) * u;
}
#endif
