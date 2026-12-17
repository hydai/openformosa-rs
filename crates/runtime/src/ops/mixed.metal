
// Only the frozen V2 text encoder uses this source. MPP and simdgroup GEMM
// consume packed BF16 inputs and weights. Elementwise operations work in
// float registers, explicitly rounding at the released tensor boundaries.
inline float bf(float x) { return float(bfloat(x)); }
inline float2 bf(float2 x) { return float2(bfloat2(x)); }
inline float4 bf(float4 x) { return float4(bfloat4(x)); }
kernel void pack_bf16(device bfloat4 *dst, device const float4 *src, INDEX) {
    dst[i]=bfloat4(src[i]);
}
inline float fold32(float s) {
    s+=simd_shuffle_xor(s,16);
    s+=simd_shuffle_xor(s,8);
    s+=simd_shuffle_xor(s,4);
    s+=simd_shuffle_xor(s,1);
    return s+simd_shuffle_xor(s,2);
}

// The dense kernels accumulate in a different order from arm64 BF16 GEMM.
// Re-evaluate near-midpoints in the CPU reduction order. A whole SIMD group
// cooperates on each selected dot product. This is a numerical heuristic.
kernel void round_bf16(device float *dst, device const bfloat *x, device const bfloat *w,
                       PARAMS, INDEX, LANE) {
    float v=dst[i];
    float midpoint=as_type<float>((as_type<uint>(v)&0xffff0000u)|0x8000u);
    float margin=simd_max(abs(v))*0.000003814697265625f;
    uint selected=(v!=0 && abs(v-midpoint)<=margin)?lane:32;
    for(uint next=simd_min(selected);next<32;next=simd_min(selected)){
        uint idx=i-lane+next, a=idx/p.z*p.y, b=idx%p.z*p.y;
        float s=0;
        for(uint j=lane;j<p.y;j+=32)s+=float(x[a+j])*float(w[b+j]);
        s=fold32(s);
        if(lane==next){v=s;selected=32;}
    }
    dst[i]=bf(v);
}

// Reproduce the FP32 CPU reduction tree before narrowing to BF16. Each
// block covers 16 columns and at most 16 rows. Combine columns 0,4,8,12
// before folding the four remaining sums in index order.
template<uint Width>
inline float rms_inv(device const float *x, float eps, uint lane) {
    float column=0;
    for (uint base=0; base<Width; base+=256) {
        float partial=0;
        for (uint j=0; j<min(256u,Width-base); j+=16) {
            float v=x[base+j+(lane%16)];
            partial+=v*v;
        }
        column+=partial;
    }
    float s=simd_shuffle(column,lane%4);
    for (uint j=4; j<16; j+=4) s+=simd_shuffle(column,j+lane%4);
    float total=simd_broadcast(s,0)+simd_broadcast(s,1)+simd_broadcast(s,2)+simd_broadcast(s,3);
    float variance=total/float(Width);
    return 1.f/sqrt(variance+eps);
}

kernel void rms(device float4 *out, device const float4 *x, device const float4 *w,
                PARAMS, INDEX, LANE) {
    uint row=i/32, base=row*384+p.z/4;
    float inv=rms_inv<1536>((device const float *)(x+base),p.y==2?1e-5f:1e-6f,lane);
    for(uint j=lane;j<384;j+=32)
        out[row*384+j]=bf(bf(x[base+j]*inv)*w[(row%p.y)*384+j]);
}

kernel void rotary(device float2 *q, device const float2 *w, device const float2 *angles,
                   PARAMS, INDEX, LANE) {
    uint h=i/32, base=h*64+p.z/2+lane, pos=h/p.y*64+lane;
    float2 x=q[base], y=q[base+32];
    float inv=rms_inv<128>((device const float *)(q+base-lane),1e-6f,lane);
    x=bf(bf(x*inv)*w[lane]);
    y=bf(bf(y*inv)*w[lane+32]);
    float2 c=bf(angles[pos]), s=bf(angles[pos+32]);
    q[base]=bf(bf(x*c)-bf(y*s));
    q[base+32]=bf(bf(y*c)+bf(x*s));
}

// Short CPU flash attention reduces QK and V in four interleaved columns.
// The four-wide exponential uses the Arm coefficients in PyTorch 2.11.
// See vendor/attention/NOTICE.md for attribution and the evaluation order.
inline float attention_exp(float x) {
    if (x < -87.3f) return exp(x);
    float n = round(x * 0x1.715476p0f);
    float r = fma(n, -0x1.62e4p-1f, x);
    r = fma(n, -0x1.7f7d1cp-20f, r);
    float a = fma(r, 0x1.0e4020p-7f, 0x1.573e2ep-5f);
    float b = fma(r, 0x1.555e66p-3f, 0x1.fffdb6p-2f);
    float r2 = r*r;
    float poly = fma(r2, fma(r2, a, b), r*0x1.ffffecp-1f);
    return ldexp(1.f+poly, int(n));
}

// A partial group contains masked entries, so the reference falls back
// to its higher-accuracy exponential. Use a longer series on that tail.
inline float tail_exp(float x) {
    if (x < -87.3f) return exp(x);
    float n=round(x*0x1.715476p0f);
    float hi=fma(n,-0x1.62e4p-1f,x);
    float r=fma(n,-0x1.7f7d1cp-20f,hi);
    float lo=fma(n,-0x1.7f7d1cp-20f,hi-r);
    float p=fma(r,1.f/40320.f,1.f/5040.f);
    p=fma(r,p,1.f/720.f);
    p=fma(r,p,1.f/120.f);
    p=fma(r,p,1.f/24.f);
    p=fma(r,p,1.f/6.f);
    p=fma(r,p,0.5f);
    // Keep the low bits of the reduced argument and the rounded 1+r.
    // A one-ulp error here can cross a BF16 midpoint after division.
    float linear=1.f+r;
    float correction=fma(r,r*p,lo)+((1.f-linear)+r);
    return ldexp(linear+correction,int(n));
}

inline float score128(device const float4 *a, device const float4 *b) {
    float4 s = 0;
    for (uint j=0; j<32; ++j) s += a[j]*b[j];
    return (s.x+s.y+s.z+s.w)*0.08838834764831845f;
}

kernel void attention(device float4 *out, device const float4 *q, device const float4 *k,
                      device const float4 *v, PARAMS, INDEX, LANE) {
    uint head=i/32, kv=((head%16)/8)*32, end=p.y+head/16+1;
    device const float4 *query=q+head*32;
    device const float4 *keys=k+kv;
    // Parallelize over key positions. Reuse the first 32 scores, which
    // covers most speech prompts. Future keys are never read.
    float first = lane<end ? score128(query, keys+lane*64) : -INFINITY;
    float peak = first;
    for (uint j=lane+32; j<end; j+=32) peak=max(peak,score128(query,keys+j*64));
    peak = simd_max(peak);
    float4 acc[4] = {0,0,0,0};
    float4 sums = 0;
    float den = 0;
    uint full=(p.x+p.y)/4*4;
    for (uint base=0; base<end; base+=32) {
        uint pos=base+lane;
        float score = base==0 ? first : (pos<end ? score128(query,keys+pos*64) : -INFINITY);
        float x=score-peak;
        float e = pos<end/4*4 ? attention_exp(x) : tail_exp(x);
        for (uint t=0; t<min(32u,end-base); ++t) {
            uint j=base+t;
            float w=simd_broadcast(e,t);
            if (j < full) sums[j%4]+=w;
            else {
                if (j==full) den=(sums.x+sums.z)+(sums.y+sums.w);
                den+=w;
            }
            acc[j%4]+=bf(w)*v[j*64+kv+lane];
        }
    }
    if (end<=full) den=(sums.x+sums.z)+(sums.y+sums.w);
    float inv=1.f/den;
    inv=fma(inv, fma(-den, inv, 1.f), inv);
    out[i]=bf((acc[0]+acc[1]+acc[2]+acc[3])*inv);
}

inline float silu_bf(float x) { return bf(x/(1.f+exp(-x))); }
kernel void conv(device float *x, device float4 *state, device const float4 *w,
                 device const float *bias, PARAMS, INDEX) {
    float4 history=state[i+p.z];
    for(uint t=0;t<p.x;t++){
        uint j=t*p.y+i;
        history=float4(history.yzw,x[j]);
        x[j]=silu_bf(bf(dot(history,w[i])+bias[i]));
    }
    state[i+p.z]=history;
}

kernel void scan(device float *x, device float2 *state,
                 device const float2 *b, device const float2 *c, device const float *dt,
                 device const float *z, device const float *a, device const float *d,
                 device const float *bias, PARAMS, INDEX, LANE) {
    uint channel=i/32, head=channel/128;
    float2 s=state[i];
    float rate=-bf(exp(a[head]));
    for(uint t=0;t<p.x;t++){
        uint j=t*3072+channel, group=t*64+(head/12)*32+lane;
        float raw=bf(dt[t*24+head]+bf(bias[head]));
        float e=exp(-abs(raw)), u=1.f+e;
        float delta=bf(max(raw,0.f)+(u==1.f?e:log(u)*(e/(u-1.f))));
        float input=x[j], decay=bf(exp(bf(rate*delta)));
        s=bf(bf(s*decay)+bf(bf(delta*b[group])*input));
        float2 prod=bf(s*c[group]);
        float y=bf(bf(simd_sum(prod.x+prod.y))+bf(bf(d[head])*input));
        if(lane==0)x[j]=bf(y*silu_bf(z[j]));
    }
    state[i]=s;
}
kernel void swiglu(device float *gate, device const float *up, INDEX) {
    gate[i]=bf(silu_bf(gate[i])*up[i]);
}
kernel void residual(device float *x, device const float *y, INDEX) { x[i]=bf(x[i]+y[i]); }
