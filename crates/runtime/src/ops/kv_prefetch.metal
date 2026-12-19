// Form independent scores ahead of the serial online softmax. The update
// order is unchanged, including the last incomplete group.
template <uint N>
inline void lookahead(device float4 *out, device const float4 *q, device const float4 *k,
                      device const float4 *v, uint end, uint tid, uint lane) {
    const uint kv = (tid / 256) * 32 + lane;
    float4 query = q[tid], result = 0;
    float max_score = -INFINITY, den = 0;
    uint j = 0;
    for (; j+N <= end; j += N) {
        float scores[N];
        float4 values[N];
        #pragma unroll
        for (uint r = 0; r < N; ++r) {
            uint key = (j+r)*64 + kv;
            scores[r] = simd_sum(dot(query,k[key])) * 0.08838834764831845f;
            values[r] = v[key];
        }
        #pragma unroll
        for (uint r = 0; r < N; ++r) {
            float m = max(max_score, scores[r]);
            float prev = exp(max_score-m), weight = exp(scores[r]-m);
            result = result*prev + weight*values[r];
            den = den*prev + weight;
            max_score = m;
        }
    }
    for (; j < end; ++j) {
        uint key = j*64 + kv;
        float score = simd_sum(dot(query,k[key])) * 0.08838834764831845f;
        float m = max(max_score, score);
        float prev = exp(max_score-m), weight = exp(score-m);
        result = result*prev + weight*v[key];
        den = den*prev + weight;
        max_score = m;
    }
    out[tid] = result / den;
}
#define LOOKAHEAD(N) \
kernel void ahead_##N(device float4 *out, device const float4 *q, device const float4 *k, \
                      device const float4 *v, constant uint4 &p [[buffer(9)]], \
                      uint tid [[thread_position_in_grid]], \
                      uint lane [[thread_index_in_simdgroup]]) { \
    lookahead<N>(out, q, k, v, p.y+1, tid, lane); \
}
LOOKAHEAD(8)
#ifdef PROBE_KV_WIDTHS
LOOKAHEAD(4)
LOOKAHEAD(16)
#endif
#undef LOOKAHEAD
