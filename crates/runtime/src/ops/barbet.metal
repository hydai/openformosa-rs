#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// Buffer indices and parameter order are defined by metal.rs. The dispatch
// grid is exact for this profile. A SIMD group always has 32 lanes.
#define PARAMS constant uint4 &p [[buffer(9)]]
#define INDEX uint i [[thread_position_in_grid]]
#define LANE uint lane [[thread_index_in_simdgroup]]

#ifdef MIXED_TEXT
#define PROJ bfloat
#define PROJ4 bfloat4
#define PROJ_TILE simdgroup_bfloat8x8
#else
#define PROJ float
#define PROJ4 float4
#define PROJ_TILE simdgroup_float8x8
#endif

kernel void embed(device float *out, device const PROJ *table, device const float *ids, INDEX) {
    out[i] = float(table[uint(ids[i / 1536]) * 1536 + i % 1536]);
}

// p = (rows, K, N, output offset). Weights are stored as [N,K].
kernel void gemv(device float *out, device const PROJ4 *x, device const PROJ4 *w,
                 PARAMS, INDEX, LANE) {
    uint row = (i / 32) / p.z, col = (i / 32) % p.z;
    uint k4 = p.y / 4;
    float sum = 0;
    for (uint k = lane; k < k4; k += 32) {
        sum += dot(float4(x[row*k4 + k]), float4(w[col*k4 + k]));
    }
    sum = simd_sum(sum);
    if (lane == 0) out[p.w + row*p.z + col] = sum;
}

// Each lane reads a weight once for all active sequences. Retain gemv's
// reduction order within a sequence. This path only receives FP32 weights.
kernel void decode_rows(device float *out, device const float4 *x, device const float4 *w,
                        PARAMS, INDEX, LANE) {
    uint col = i / 32, k4 = p.y / 4;
    float sums[4] = {0, 0, 0, 0};
    for (uint k = lane; k < k4; k += 32) {
        float4 tile = w[col*k4 + k];
        for (uint row = 0; row < p.x; ++row)
            sums[row] += dot(x[row*k4 + k], tile);
    }
    for (uint row = 0; row < p.x; ++row) {
        float value = simd_sum(sums[row]);
        if (lane == 0) out[row*p.z + col] = value;
    }
}

// One SIMD group accumulates a 16x32 tile. Non-divisible shapes use gemv.
kernel void gemm(device float *out, device const PROJ *x, device const PROJ *w,
                 PARAMS, uint2 tile [[threadgroup_position_in_grid]]) {
    uint row = tile.y * 16, col = tile.x * 32;
    simdgroup_float8x8 acc[2][4];
    for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k = 0; k < p.y; k += 8) {
        PROJ_TILE a[2], b;
        for (uint i = 0; i < 2; ++i)
            simdgroup_load(a[i], x + (row+i*8)*p.y+k, p.y);
        for (uint j = 0; j < 4; ++j) {
            simdgroup_load(b, w + (col+j*8)*p.y+k, p.y, ulong2(0), true);
            for (uint i = 0; i < 2; ++i)
                simdgroup_multiply_accumulate(acc[i][j], a[i], b, acc[i][j]);
        }
    }
    for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 4; ++j)
            simdgroup_store(acc[i][j], out+p.w+(row+i*8)*p.z+col+j*8, p.z);
}

#ifndef MIXED_TEXT
kernel void rms(device float4 *out, device const float4 *x, device const float4 *w,
                PARAMS, INDEX, LANE) {
    uint row = i / 32;
    uint start = row * 384 + p.z / 4;
    float s = 0;
    for (uint j = lane; j < 384; j += 32) {
        float4 v = x[start+j];
        s += dot(v,v);
    }
    float scale = rsqrt(simd_sum(s)/1536.0f + (p.y == 2 ? 1e-5f : 1e-6f));
    for (uint j = lane; j < 384; j += 32)
        out[row*384+j] = x[start+j] * scale * w[(row % p.y)*384+j];
}

kernel void rotary(device float2 *q, device const float2 *w, device const float2 *angles,
                   PARAMS, INDEX, LANE) {
    uint head = i / 32, base = head*64 + p.z/2 + lane;
    float2 x = q[base], y = q[base+32];
    float scale = rsqrt(simd_sum(dot(x,x)+dot(y,y))/128.0f+1e-6f);
    x = x * scale * w[lane];
    y = y * scale * w[lane+32];
    uint pos = (head / p.y)*64 + lane;
    float2 c = angles[pos], s = angles[pos+32];
    q[base] = x*c - y*s;
    q[base+32] = y*c + x*s;
}

// Online softmax. A query head reads its KV head directly, with no repeated KV.
kernel void attention(device float4 *out, device const float4 *q, device const float4 *k,
                      device const float4 *v, PARAMS, INDEX, LANE) {
    uint head = i / 32, kv = ((head % 16) / 8)*32 + lane;
    uint end = p.y + head/16 + 1;
    float4 query = q[i], result = 0;
    float max_score = -INFINITY, den = 0;
    for (uint j = 0; j < end; ++j) {
        uint key = j*64 + kv;
        float score = simd_sum(dot(query,k[key])) * 0.08838834764831845f;
        float m = max(max_score, score);
        float prev = exp(max_score-m), weight = exp(score-m);
        result = result*prev + weight*v[key];
        den = den*prev + weight;
        max_score = m;
    }
    out[i] = result / den;
}

inline float silu(float x) { return x / (1.0f+exp(-x)); }

kernel void conv(device float *x, device float4 *state, device const float4 *w,
                 device const float *bias, PARAMS, INDEX) {
    float4 history = state[i+p.z];
    // Normally p.w is zero. A caption suffix continues at the saved boundary.
    for (uint t = p.w; t < p.x; ++t) {
        uint j = t*p.y + i;
        history = float4(history.yzw, x[j]);
        x[j] = silu(dot(history,w[i])+bias[i]);
    }
    state[i+p.z] = history;
}

// One SIMD group owns the 64 state values of a single channel across time.
kernel void scan(device float *x, device float2 *state,
                 device const float2 *b, device const float2 *c, device const float *dt,
                 device const float *z, device const float *a, device const float *d,
                 device const float *bias, PARAMS, INDEX, LANE) {
    uint channel = i/32, head = channel/128;
    float2 s = state[i];
    float rate = -exp(a[head]);
    for (uint t = p.w; t < p.x; ++t) {
        uint j = t*3072 + channel;
        uint group = t*64 + (head/12)*32 + lane;
        float raw = dt[t*24 + head] + bias[head];
        float delta = max(raw, 0.0f) + log(1.0f+exp(-abs(raw)));
        float input = x[j];
        s = s*exp(rate*delta) + (delta*b[group])*input;
        float y = simd_sum(dot(s,c[group])) + d[head]*input;
        if (lane == 0) x[j] = y*silu(z[j]);
    }
    state[i] = s;
}

kernel void swiglu(device float *gate, device const float *up, INDEX) {
    gate[i] = silu(gate[i])*up[i];
}

kernel void residual(device float *x, device const float *y, INDEX) { x[i] += y[i]; }

#endif
kernel void last_row(device float *out, device const float *x, PARAMS, INDEX) {
    out[p.y+i] = x[p.x+i];
}

// Decode only. Partition KV across SIMD groups before reducing the partial
// numerators. Each block stores 32 float4s plus (max, denominator, 0, 0).
kernel void attention_parts(device float4 *parts, device const float4 *q, device const float4 *k,
                            device const float4 *v, PARAMS, INDEX, LANE) {
    uint block = i/32, head = block/p.z, kv = (head/8)*32 + lane;
    uint begin = (block % p.z)*32, end = min(begin+32, p.y+1);
    float4 query = q[head*32+lane], result = 0;
    float max_score = -INFINITY, den = 0;
    for (uint j = begin; j < end; ++j) {
        float score = simd_sum(dot(query,k[j*64+kv])) * 0.08838834764831845f;
        float m = max(max_score, score);
        float prev = exp(max_score-m), weight = exp(score-m);
        result = result*prev + weight*v[j*64+kv];
        den = den*prev + weight;
        max_score = m;
    }
    parts[block*33+lane] = result;
    if (lane == 0) parts[block*33+32] = float4(max_score, den, 0, 0);
}

kernel void attention_merge(device float4 *out, device const float4 *parts, PARAMS, INDEX, LANE) {
    uint begin = (i/32)*p.z;
    float maximum = -INFINITY;
    for (uint j = lane; j < p.z; j += 32)
        maximum = max(maximum, parts[(begin+j)*33+32].x);
    maximum = simd_max(maximum);
    float4 result = 0;
    float den = 0;
    for (uint j = 0; j < p.z; ++j) {
        uint base = (begin+j)*33;
        float2 stats = parts[base+32].xy;
        float scale = exp(stats.x-maximum);
        result += parts[base+lane]*scale;
        den += stats.y*scale;
    }
    out[i] = result/den;
}
