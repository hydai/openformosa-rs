
// MiniCPM uses 1024 or 2048 hidden channels and a different epsilon from Barbet.
kernel void magpie_rms(device float4 *out, device const float4 *x, device const float4 *weight,
                       PARAMS, INDEX, LANE) {
    uint base=(i/32)*(p.y/4);
    float s=0;
    for (uint j=lane;j<p.y/4;j+=32) {float4 v=x[base+j];s+=dot(v,v);}
    float scale=rsqrt(simd_sum(s)/float(p.y)+1e-5f);
    for (uint j=lane;j<p.y/4;j+=32) out[base+j]=x[base+j]*scale*weight[j];
}

kernel void magpie_rope(device float2 *x, device const float2 *angle, PARAMS, INDEX, LANE) {
    uint head=i/32, j=head*64+lane, t=(head/p.y%p.z)*64+lane;
    float2 a=x[j], b=x[j+32], c=angle[t], s=angle[t+32];
    x[j]=a*c-b*s;
    x[j+32]=b*c+a*s;
}

// p.z partitions local CFG sequences. p.w selects a fixed causal window.
kernel void magpie_attention(device float4 *out, device const float4 *q, device const float4 *k,
                             device const float4 *v, PARAMS, INDEX, LANE) {
    uint row=i/512, kv=(i/256%2)*32+lane;
    uint begin=0, end=p.y+row+1;
    if (p.z) {begin=(row/p.z)*p.z;end=begin+p.z;}
    else if(end>p.w) begin=end-p.w;
    float4 query=q[i], result=0;
    float peak=-INFINITY, den=0;
    for(uint j=begin;j<end;++j){
        uint index=j*64+kv;
        float score=simd_sum(dot(query,k[index]))*0.08838834764831845f;
        float m=max(peak,score), prev=exp(peak-m), weight=exp(score-m);
        result=result*prev+weight*v[index];
        den=den*prev+weight;
        peak=m;
    }
    out[i]=result/den;
}
