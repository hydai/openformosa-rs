
// p.z stores the row width in float4s for norm, conv and skip. LayerNorm uses two reductions so
// small residual variance is not obtained by subtracting large moments.
kernel void v2_norm(device float4 *out, device const float4 *x,
                    device const float4 *w, device const float4 *b,
                    PARAMS, INDEX, LANE) {
    uint start = (i/32)*p.z;
    float s=0;
    for(uint j=lane;j<p.z;j+=32) s+=dot(x[start+j],float4(1));
    float mean=simd_sum(s)/float(p.z*4);
    s=0;
    for(uint j=lane;j<p.z;j+=32){float4 h=x[start+j]-mean;s+=dot(h,h);}
    float scale=rsqrt(simd_sum(s)/float(p.z*4)+(p.y ? 1e-6f : 1e-5f));
    for(uint j=lane;j<p.z;j+=32)out[start+j]=(x[start+j]-mean)*scale*w[j]+b[j];
}

kernel void v2_conv(device float4 *out, device const float4 *x,
                    device const float4 *weight, device const float4 *bias,
                    PARAMS, INDEX) {
    uint j=i%p.z, row=(i/p.z)%p.x;
    uint taps=p.y==0?7:3;
    float4 y=bias[j];
    for(uint t=0;t<taps;t++){
        uint lag=(taps-1-t)*max(1u,p.y);
        if(lag<=row)y+=x[i-lag*p.z]*weight[t*p.z+j];
    }
    out[i]=y;
}

// Abramowitz and Stegun 7.1.26, used for the decoder GELU.
inline float4 v2_erf(float4 x){
    float4 a=abs(x), t=1.f/(1.f+0.3275911f*a);
    float4 q=(((((1.061405429f*t-1.453152027f)*t+1.421413741f)*t
        -0.284496736f)*t+0.254829592f)*t);
    return sign(x)*(1.f-q*exp(-a*a));
}
kernel void v2_bias(device float4 *x, device const float4 *b, PARAMS, INDEX){
    float4 h=x[i]+b[i%(p.y/4)];
    if(p.z==1)h*=1.f/(1.f+exp(-h));
    if(p.z==2)h*=0.5f*(1.f+v2_erf(h*0.7071067811865475f));
    x[i]=h;
}

kernel void v2_inject(device float4 *x, device const float4 *g, PARAMS, INDEX){
    x[i]+=g[(p.y*2+(i/256)/p.x)*256+i%256];
}
kernel void v2_skip(device float4 *x, device const float4 *h,
                    device const float4 *bias, device const float4 *gamma, PARAMS, INDEX){
    float4 r=h[i]+bias[i%p.z];
    x[i]+=p.y ? r*gamma[i%p.z] : r;
}

kernel void v2_pack(device float4 *y, device const float4 *x, PARAMS, INDEX){
    uint stride=p.x+(p.x%2), row=(i/256)%stride, b=i/256/stride;
    y[i]=row<p.x ? x[(b*p.x+row)*256+i%256] : float4(0);
}
kernel void v2_merge(device float4 *skip, device const float4 *up,
                     device const float4 *bias, PARAMS, INDEX){
    uint row=(i/256)%p.x, b=(i/256)/p.x, stride=p.x+(p.x%2);
    skip[i]+=up[(b*stride+row)*256+i%256]+bias[(row%2)*256+i%256];
}

// One simdgroup per query/head. Each lane holds two channels. The softmax
// denominator and numerator share the same running maximum across real keys.
kernel void v2_timing_attention(device float2 *out, device const float2 *qkv,
                                PARAMS, INDEX, LANE) {
    uint row=i/192, head=i%192;
    float2 q=qkv[row*576+head];
    float2 acc=0;
    float peak=-INFINITY, sum=0;
    for(uint k=0;k<p.x;k++){
        uint base=k*576+head;
        float s=simd_sum(dot(q,qkv[base+192]))*0.125f;
        float next=max(peak,s), old=exp(peak-next), weight=exp(s-next);
        acc=acc*old+weight*qkv[base+384];
        sum=sum*old+weight;
        peak=next;
    }
    out[i]=acc/sum;
}
