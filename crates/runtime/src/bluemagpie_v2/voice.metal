
// Description-free FP32 voice prior. See vendor/voice/NOTICE.md.
// One Newton correction restores low bits in division on Apple GPUs.
inline float voice_div(float x, float den) {
    float q=x/den;
    return fma(fma(-q,den,x),1.f/den,q);
}

inline float voice_exp(float x) {
    if (abs(x)>87.f) return exp(x);
    float q=rint(x*0x1.715476p0f);
    float s=fma(q,-0x1.62e4p-1f,x);
    s=fma(q,-0x1.7f7d1cp-20f,s);
    float u=as_type<float>(0x39502bdau);
    u=fma(u,s,as_type<float>(0x3ab696c9u));
    u=fma(u,s,as_type<float>(0x3c0888a6u));
    u=fma(u,s,as_type<float>(0x3d2aaa7au));
    u=fma(u,s,1.f/6.f);
    u=fma(u,s,0.5f);
    return ldexp(1.f+fma(s*s,u,s),int(q));
}

// One SIMD group per row. Each lane holds two adjacent elements of the
// 64-way interleaved reduction. Unroll the fixed widths to overlap loads.
template<uint K>
inline float voice_dot(device const float2 *x, device const float2 *w, uint lane) {
    float2 v=0;
    #pragma unroll
    for (uint j=0; j<K/2; j+=32) v=fma(x[lane+j], w[lane+j], v);
    v+=simd_shuffle_xor(v,16);
    v+=simd_shuffle_xor(v,8);
    v+=simd_shuffle_xor(v,4);
    v+=simd_shuffle_xor(v,2);
    float2 z=simd_broadcast(v,1);
    return v.x+v.y+z.x+z.y;
}

kernel void v2_voice_linear(device float *y, device const float2 *x,
                            device const float2 *weights, device const float *bias,
                            PARAMS, INDEX, LANE) {
    uint row=i/32;
    device const float2 *w=weights+p.x/2*row;
    float s;
    if (p.x==192) s=voice_dot<192>(x+p.z*96,w,lane);
    else if (p.x==1024) s=voice_dot<1024>(x,w,lane);
    else s=voice_dot<2048>(x,w,lane);
    if (lane==0) {
        float v=s+bias[row];
        if (p.y==0) y[row]=v;
        else if (p.y==1) y[row]=voice_div(v,1.f+voice_exp(-v));
        else if (p.y==2) y[row]+=v;
        else {
            uint j=p.z*192+row;
            y[j+33*192]=v;
            y[j+192]=y[j]+v/32.f;
        }
    }
}

// Parallel four-lane Welford summaries. Match voice_ops::moments.
kernel void v2_voice_norm(device float4 *y, device const float4 *x,
                          device const float4 *w, device const float4 *b,
                          device const float4 *schedule, PARAMS, LANE) {
    float4 m=0, v=0;
    for(uint j=0;j<16;++j) {
        float4 a=x[(lane%16)*16+j], d=a-m;
        m=fma(d,float4(voice_div(1.f,float(j+1))),m);
        v=fma(d,a-m,v);
    }
    for(uint h=1;h<16;h*=2) {
        float4 d=simd_shuffle_xor(m,h)-m;
        m+=0.5f*d;
        v=fma(d*float(h*16), d*0.5f, v+simd_shuffle_xor(v,h));
    }
    m=simd_broadcast(m,0);
    v=simd_broadcast(v,0);
    float mean=0, var=0;
    for(uint j=0;j<4;j++){
        float d=m[j]-mean, c=voice_div(1.f,float(j+1));
        mean=fma(d,c,mean);
        var+=fma(d*d*c,float(j*256),v[j]);
    }
    float inv=voice_div(1.f,sqrt(var/1024.f+1e-5f));
    for(uint j=lane;j<256;j+=32) {
        float4 a=fma((x[j]-mean)*inv,w[j],float4(0.f));
        a+=b[j];
        if (p.x<256) {
            uint k=p.x*512+j;
            a=fma(a,1.f+schedule[k],float4(0.f));
            a+=schedule[k+256];
        }
        y[j]=a;
    }
}
