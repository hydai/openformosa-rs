
// SikaDeer feature maps stay NHWC. All grids below are exact.
// Abramowitz-Stegun 7.1.26 approximates the complementary error function.
// Evaluated in FP32, with the same GELU definition as the CPU path.
inline float ocr_gelu(float x) {
    float z = abs(x) * 0.7071067811865475f;
    float t = 1.0f / (1.0f + 0.3275911f * z);
    float tail = (((((1.061405429f*t-1.453152027f)*t+1.421413741f)*t-0.284496736f)*t+0.254829592f)*t) * exp(-z*z);
    return (0.5f*x) * (1.0f + copysign(1.0f-tail, x));
}

kernel void ocr_patch(device float *dst, device const float *x, PARAMS, INDEX) {
    uint d=p.z, k=p.w, cols=k*k*d, stride=(cols+7)/8*8;
    uint row=i/stride, j=i%stride;
    uint y=row/(p.y/2)*2+j/d/k-(k-2), a=row%(p.y/2)*2+j/d%k-(k-2);
    dst[i] = (j<cols && y<p.x && a<p.y) ? x[(y*p.y+a)*d+j%d] : 0.0f;
}

kernel void ocr_depth(device float *dst, device const float *x,
                      device const float *w, device const float *b, PARAMS, INDEX) {
    uint c=i%p.z, y=i/p.z/p.y, a=i/p.z%p.y;
    float sum=b[c];
    for (uint j=0;j<49;++j) {
        uint yy=y+j/7-3, xx=a+j%7-3;
        if (yy<p.x && xx<p.y) sum += x[(yy*p.y+xx)*p.z+c]*w[j*p.z+c];
    }
    dst[i] = sum;
}

kernel void ocr_norm(device float *dst, device const float *x, device const float *w,
                     device const float *b, PARAMS, INDEX, LANE) {
    uint row = (i/32)*p.y;
    float sum=0.0f;
    for(uint j=lane;j<p.y;j+=32) sum+=x[row+j];
    float m=simd_sum(sum)/float(p.y), sq=0.0f;
    for(uint j=lane;j<p.y;j+=32) {
        float v=x[row+j]-m;
        sq+=v*v;
    }
    float inv=rsqrt(simd_sum(sq)/float(p.y)+1.0e-6f);
    for(uint j=lane;j<p.y;j+=32) {
        float v=(x[row+j]-m)*inv*w[j]+b[j];
        dst[row+j]=p.z ? ocr_gelu(v) : v;
    }
}

kernel void ocr_bias(device float *dst, device const float *b, PARAMS, INDEX) {
    float v=dst[i]+b[i%p.y];
    dst[i]=p.z ? ocr_gelu(v) : v;
}

kernel void ocr_add(device float *dst, device const float *x, device const float *b,
                    device const float *g, PARAMS, INDEX) {
    dst[i]+=(x[i]+b[i%p.y])*g[i%p.y];
}

kernel void ocr_rotate(device float2 *qkv, device const float2 *angles, INDEX, LANE) {
    uint row=i/(24*32), idx=row*1152+i%(24*32);
    float2 v=qkv[idx], a=angles[row*32+lane];
    qkv[idx]=float2(v.x*a.x-v.y*a.y, v.x*a.y+v.y*a.x);
}

// Non-causal axial self-attention. Invalid queries are retained for the
// subsequent 2x2 projection, while invalid keys never enter the normalizer.
kernel void ocr_attention(device float2 *dst, device const float2 *qkv, PARAMS, INDEX, LANE) {
    uint row=i/384, pos=i%384;
    float2 q=qkv[row*1152+pos], out=0;
    float max_score=-INFINITY, den=0;
    for (uint y=0;y<p.z;++y) {
        uint base=(y*p.y)*1152+384+pos;
        for(uint x=0;x<p.w;++x) {
            uint key=base+x*1152;
            float score=simd_sum(dot(q,qkv[key]))*0.125f;
            float m=max(max_score,score);
            float prev=exp(max_score-m), weight=exp(score-m);
            den=den*prev+weight;
            out=out*prev+weight*qkv[key+384];
            max_score=m;
        }
    }
    dst[i]=out/den;
}
