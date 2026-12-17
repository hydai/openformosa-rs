
// Only V2 flow FFN matrices. One SIMD group per tile, contiguous X,
// transposed [N,K] weights. The output projection may use a different tile.
template<int Height, int Width, int Groups = 1, typename Weight = float>
inline void flow_product(device float *out, device float *x, device Weight *w,
                         uint4 dims, uint2 tile) {
    constexpr auto config = matmul2d_descriptor(Height, Width, int(dynamic_extent), false, true, false);
    matmul2d<config, execution_simdgroups<Groups>> product;
    int k = int(dims.y), n = int(dims.z);
    int row = int(tile.y)*Height, col = int(tile.x)*Width;
    auto inputs = tensor(x + row*k, dextents<int,2>(k,Height), array<int,2>{1,k});
    auto weights = tensor(w + col*k, dextents<int,2>(k,Width), array<int,2>{1,k});
    auto output = tensor(out + row*n + col, dextents<int,2>(Width,Height), array<int,2>{1,n});
    product.run(inputs, weights, output);
}

kernel void v2_flow_gemm(device float *out, device float *x, device float *w,
                         PARAMS, uint2 tile [[threadgroup_position_in_grid]]) {
    flow_product<16, 32>(out, x, w, p, tile);
}

#ifdef V2_FLOW_BF16_WEIGHTS
// Preserve FP32 activations and the existing tile geometry. Weight rows
// are immutable [N,K] and only this argument uses the narrower format.
kernel void v2_flow_bf16_small(device float *out, device float *x, device bfloat *w,
                              PARAMS, uint2 tile [[threadgroup_position_in_grid]]) {
    flow_product<16,32,1,bfloat>(out, x, w, p, tile);
}
kernel void v2_flow_bf16_large(device float *out, device float *x, device bfloat *w,
                              PARAMS, uint2 tile [[threadgroup_position_in_grid]]) {
    flow_product<64,64,4,bfloat>(out, x, w, p, tile);
}
#endif

#ifdef V2_FLOW_OUT_COLS
kernel void v2_flow_out(device float *out, device float *x, device float *w,
                        PARAMS, uint2 tile [[threadgroup_position_in_grid]]) {
    flow_product<V2_FLOW_OUT_ROWS, V2_FLOW_OUT_COLS>(out, x, w, p, tile);
}
#endif
