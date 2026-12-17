#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

// Metal 4 prefill, four SIMD groups per output tile. The existing buffers
// already store W in [output, input] order. Mixed V2 text uses two BF16
// inputs with FP32 accumulation. All other graphs retain FP32 inputs.
// MPP requires unqualified elements. x and w remain read-only.
kernel void tensor_gemm(device float *out, device PROJ *x, device PROJ *w,
                        PARAMS, uint2 tile [[threadgroup_position_in_grid]]) {
    constexpr auto config = matmul2d_descriptor(64, 64, int(dynamic_extent), false, true, false);
    matmul2d<config, execution_simdgroups<4>> product;
    int k = int(p.y), n = int(p.z);
    int row = int(tile.y)*64, col = int(tile.x)*64;
    auto inputs = tensor(x + row*k, dextents<int,2>(k,64), array<int,2>{1,k});
    auto weights = tensor(w + col*k, dextents<int,2>(k,64), array<int,2>{1,k});
    auto output = tensor(out + p.w + row*n + col, dextents<int,2>(64,64), array<int,2>{1,n});
    product.run(inputs, weights, output);
}
