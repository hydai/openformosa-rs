
// Only the 1024 -> 4096 V2 flow projection. The whole SIMD group
// computes a padded 16 x 32 tile. Keep its values private until after
// the same FP32 bias and SiLU expression used by v2_bias.
kernel void v2_flow_silu(device float *out, device float *x, device float *w,
                         device const float *bias,
                         PARAMS, uint2 tile [[threadgroup_position_in_grid]]) {
    constexpr auto config = matmul2d_descriptor(16, 32, int(dynamic_extent), false, true, false);
    matmul2d<config, execution_simdgroups<1>> product;
    int k = int(p.y), n = int(p.z);
    int row = int(tile.y)*16, col = int(tile.x)*32;
    auto inputs = tensor(x + row*k, dextents<int,2>(k,16), array<int,2>{1,k});
    auto weights = tensor(w + col*k, dextents<int,2>(k,32), array<int,2>{1,k});
    auto output = tensor(out + row*n + col, dextents<int,2>(32,16), array<int,2>{1,n});
    auto result = product.get_destination_cooperative_tensor<decltype(inputs), decltype(weights), float>();
    product.run(inputs, weights, result);
    #pragma unroll
    for (ushort i = 0; i < result.get_capacity(); ++i) {
        if (result.is_valid_element(i)) {
            auto index = result.get_multidimensional_index(i);
            float h = result[i] + bias[col + index[0]];
            result[i] = h * (1.f / (1.f + exp(-h)));
        }
    }
    result.store(output);
}
