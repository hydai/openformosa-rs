
// Only V2 flow FFN matrices. Short FP32 projections have few 64-row
// tiles. One SIMD group per 16 x 32 tile gives a finer grid and keeps
// the original K traversal, contiguous X, and transposed [N,K] weights.
kernel void v2_flow_gemm(device float *out, device float *x, device float *w,
                         PARAMS, uint2 tile [[threadgroup_position_in_grid]]) {
    constexpr auto config = matmul2d_descriptor(16, 32, int(dynamic_extent), false, true, false);
    matmul2d<config, execution_simdgroups<1>> product;
    int k = int(p.y), n = int(p.z);
    int row = int(tile.y)*16, col = int(tile.x)*32;
    auto inputs = tensor(x + row*k, dextents<int,2>(k,16), array<int,2>{1,k});
    auto weights = tensor(w + col*k, dextents<int,2>(k,32), array<int,2>{1,k});
    auto output = tensor(out + row*n + col, dextents<int,2>(32,16), array<int,2>{1,n});
    product.run(inputs, weights, output);
}
