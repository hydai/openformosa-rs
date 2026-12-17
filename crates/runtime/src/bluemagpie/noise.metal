#include <metal_stdlib>
using namespace metal;

// FP32 normal draws for the V1 reference (PyTorch 2.15 MPS). Four
// consecutive samples share an index. A patch advances it by 64.
inline float2 normals(uint2 bits) {
    float2 u = float2(bits & 0x7fffffffu) * 0x1.fffffep-32f;
    float r = precise::sqrt(-2.0f * precise::log(max(u.x, FLT_EPSILON)));
    float c;
    float s = precise::sincos((2.0f * M_PI_F) * u.y, c);
    return float2(c, s) * r;
}

kernel void v1_normal(device float4 *out [[buffer(0)]],
                      constant uint &seed [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
    uint4 x(0, 0, 0, i);
    uint2 key(0, seed);
    // This version's Metal generator applies nine rounds, with the
    // high word first in both the index and the key.
    const uint2 multiplier(0xd2511f53u, 0xcd9e8d57u);
    for (int n = 0; n < 9; n++) {
        uint2 high = mulhi(x.xz, multiplier);
        uint2 low = x.xz * multiplier;
        x.xz = high.yx ^ x.yw ^ key;
        x.yw = low.yx;
        key += uint2(0x9e3779b9u, 0xbb67ae85u);
    }
    out[i] = float4(normals(x.xy), normals(x.zw));
}
