// Each input is a row-major FP32 buffer. Dispatch only the valid time
// positions, even when the preceding projection used padded matrix tiles.

kernel void flash_append(device float *cache, device const float *current, PARAMS, INDEX) {
    cache[p.x+i] = current[i];
}

kernel void flash_bias(device float *dst, device const float *bias, PARAMS, INDEX) {
    float x = dst[i] + bias[i % p.y];
    dst[i] = p.z ? silu(x) : x;
}

// One SIMD group per new frame. Class IDs fit exactly in FP32. Match the
// CPU's strict > tie rule across lanes and reject even non-winning NaNs/Infs.
kernel void flash_greedy(device float *ids, device const float *logits,
                         device const float *bias, PARAMS, INDEX, LANE) {
    uint row = i / 32, base = (row + p.x) * p.y;
    float best = -INFINITY;
    uint index = p.y;
    bool valid = true;
    for (uint j = lane; j < p.y; j += 32) {
        float score = logits[base + j] + bias[j];
        valid = valid && isfinite(score);
        if (score > best) {
            best = score;
            index = j;
        }
    }
    float peak = simd_max(best);
    uint winner = simd_min(best == peak ? index : p.y);
    bool finite = simd_all(valid);
    if (lane == 0) ids[row] = finite ? float(winner) : -1.0f;
}

kernel void flash_norm(device float *dst, device const float *src, device const float *w,
                       device const float *bias, INDEX, LANE) {
    uint base = (i / 32)*640;
    float sum = 0;
    for (uint j = lane; j < 640; j += 32) sum += src[base+j];
    float mean = simd_sum(sum)/640.0f;
    float sq = 0;
    for (uint j = lane; j < 640; j += 32) {
        float d = src[base+j] - mean;
        sq += d*d;
    }
    float inv = rsqrt(simd_sum(sq)/640.0f + 1e-5f);
    for (uint j = lane; j < 640; j += 32)
        dst[base+j] = (src[base+j]-mean)*inv*w[j]+bias[j];
}

// One SIMD group reads only the unpadded instruction tokens of its language.
kernel void flash_condition(device float *dst, device const float *query, device const float *key,
                            device const float *value, PARAMS, INDEX, LANE) {
    uint base = (i/32)*384+lane;
    float q[12], acc[12];
    for (uint j = 0; j < 12; ++j) {
        q[j] = query[base+32*j];
        acc[j] = 0;
    }
    float maximum = -INFINITY, den = 0;
    for (uint t = 0; t < p.x; ++t) {
        uint offset = t*384+lane;
        float dot_product = 0;
        for (uint j = 0; j < 12; ++j)
            dot_product += q[j]*key[offset+32*j];
        float score = simd_sum(dot_product) * rsqrt(384.0f);
        float m = max(maximum, score);
        float a = exp(maximum-m), b = exp(score-m);
        for (uint j = 0; j < 12; ++j)
            acc[j] = acc[j]*a + b*value[offset+32*j];
        den = den*a+b;
        maximum = m;
    }
    for (uint j = 0; j < 12; ++j) dst[base+32*j] = acc[j]/den;
}

kernel void flash_modulate(device float *qkv, device const float *gamma,
                           device const float *beta, INDEX) {
    uint j = (i/640)*1920+i%640;
    qkv[j] = qkv[j]*(1.0f+0.1f*tanh(gamma[i])) + 0.1f*tanh(beta[i]);
}

// One SIMD group per query head, two of its 64 channels per lane. The key
// interval is chunk-causal, and each distance uses the actual end sample.
kernel void flash_attention(device float2 *dst, device const float2 *qkv,
                            device const float *times, device const float *slopes, PARAMS, INDEX, LANE) {
    uint row = p.x+i/320, head = (i/32)%10, k = head*32 + lane;
    uint start = uint(times[row*3]), end = uint(times[row*3+1]);
    float q_time = times[row*3+2], raw = slopes[head];
    float rate = max(raw,0.0f) + log(1.0f+exp(-abs(raw)));
    float2 q = qkv[row*960+k], result = 0;
    float maximum = -INFINITY, den = 0;
    for (uint t = start; t < end; ++t) {
        float delta = abs(q_time-times[t*3+2])/24000.0f;
        float score = simd_sum(dot(q,qkv[t*960+320+k]))*0.125f-rate*delta;
        float m = max(maximum, score);
        float a = exp(maximum-m), b = exp(score-m);
        result = result*a + b*qkv[t*960+640+k];
        den = den*a+b;
        maximum = m;
    }
    dst[i] = result/den;
}

kernel void flash_gate(device float *dst, device const float *branch, device const float *gate,
                       device const float *bias, INDEX) {
    dst[i] += branch[i]*(1.0f+0.1f*tanh(gate[i/640]+bias[0]));
}

kernel void flash_glu(device float *dst, device const float *src, INDEX) {
    uint j = (i/640)*1280+i%640;
    dst[i] = src[j]/(1.0f+exp(-src[j+640]));
}

kernel void flash_depth(device float *dst, device const float *src, device const float *w,
                        device const float *bias, PARAMS, INDEX) {
    uint c = i%640, pos = i+p.x*640;
    float sum = bias[c];
    for (uint j = 0; j < min(31u, pos/640+1); ++j)
        sum += src[pos-j*640]*w[c*31+30-j];
    dst[i] = silu(sum);
}

kernel void flash_half_add(device float *dst, device const float *src, INDEX) {
    dst[i] += 0.5f*src[i];
}
