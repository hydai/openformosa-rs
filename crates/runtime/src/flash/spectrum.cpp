// Match the real FFT in the official macOS PyTorch frontend. The single
// cached plan is independent of the number of rows. No Python or libtorch.
#define POCKETFFT_NO_MULTITHREADING
#define POCKETFFT_CACHE_SIZE 1
#include "pocketfft_hdronly.h"
#include <algorithm>
#include <complex>
#include <vector>

extern "C" int openformosa_rfft600(const float *input, size_t rows, float *power) noexcept {
    constexpr size_t n = 600, bins = n / 2 + 1;
    using complex = std::complex<float>;
    try {
        // A multiple of four preserves the reference NEON lanes at tile boundaries.
        constexpr size_t tile = 64;
        std::vector<complex> output(std::min(tile, rows) * bins);
        for (size_t row = 0; row < rows; row += tile) {
            const size_t count = std::min(tile, rows - row);
            pocketfft::r2c<float>({count, n}, {n * sizeof(float), sizeof(float)},
                                 {bins * sizeof(complex), sizeof(complex)}, 1, true,
                                 input + row * n, output.data(), 1.0f, 1);
            for (size_t i = 0; i < count * bins; ++i) {
                const float magnitude = std::abs(output[i]);
                power[row * bins + i] = magnitude * magnitude;
            }
        }
        return 0;
    } catch (...) {
        return -1;
    }
}

// BlueMagpie V2. Each input row is 321 (real, imaginary) pairs. Copy into
// complex storage rather than assuming an ABI for the caller's float pairs.
extern "C" int openformosa_irfft640(const float *pairs, size_t rows, float *out) noexcept {
    constexpr size_t n = 640, bins = 321;
    using complex = std::complex<float>;
    try {
        std::vector<complex> input(rows * bins);
        for (size_t i = 0; i < input.size(); ++i)
            input[i] = complex(pairs[2*i], pairs[2*i+1]);
        pocketfft::c2r<float>({rows, n}, {bins * sizeof(complex), sizeof(complex)},
                              {n * sizeof(float), sizeof(float)}, 1, false,
                              input.data(), out, 1.0f / n, 1);
        return 0;
    } catch (...) {
        return -1;
    }
}
