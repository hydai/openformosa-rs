#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

// Metal 4 prefill, four SIMD groups per output tile. The existing buffers
// already store W in [output, input] order. Keep full FP32 precision.
// The MPP type dispatch requires unqualified float tensor elements. x and w
// are used as inputs only. Never write to their shared storage.
kernel void tensor_gemm(device float *out, device float *x, device float *w,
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
