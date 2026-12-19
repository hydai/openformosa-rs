
// D118. A SIMD group checks 128 logits, including the padded vocabulary.
// Only real token IDs participate. All IDs are exactly representable in FP32.
kernel void bb_scores(device float2 *partials, device const float *scores,
                      PARAMS, INDEX, LANE) {
    uint group = i / 32;
    float best = -INFINITY;
    uint id = p.y;
    bool valid = true;
    for (uint j = group * 128 + lane; j < (group + 1) * 128; j += 32) {
        float x = scores[j];
        valid = valid && isfinite(x);
        if (j < p.y && x > best) {
            best = x;
            id = j;
        }
    }
    float peak = simd_max(best);
    uint winner = simd_min(best == peak ? id : p.y);
    bool ok = simd_all(valid);
    if (lane == 0) partials[group] = float2(peak, ok ? float(winner) : -1.0f);
}

kernel void bb_select(device float *out, device const float2 *partials,
                      PARAMS, LANE) {
    float best = -INFINITY;
    uint id = p.y;
    bool valid = true;
    for (uint j = lane; j < p.x; j += 32) {
        float2 x = partials[j];
        valid = valid && x.y >= 0.0f;
        // Convert only valid nonnegative IDs. Groups are visited in order.
        if (x.y >= 0.0f && x.x > best) {
            best = x.x;
            id = uint(x.y);
        }
    }
    float peak = simd_max(best);
    uint winner = simd_min(best == peak ? id : p.y);
    bool ok = simd_all(valid);
    if (lane == 0) out[0] = ok && winner < p.y ? float(winner) : -1.0f;
}
