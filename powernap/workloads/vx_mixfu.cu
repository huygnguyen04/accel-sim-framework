// CUDA port of Vortex tests/regression/mixfu: eight FMA chains interleaved with
// eight integer chains, plus an integer multiply, a 64-bit multiply-high, an fmin
// and an int->float conversion per iteration. The FPU and the integer ALU both
// stay busy, so this is the control case: unit gating should find little idle
// time. -DMIXFU_DIV adds integer divide/modulo, an FP32 divide and a sqrt (SFU),
// as in the Vortex test's optional variant.
// Vortex default is a 32x32 grid (16x16 in its Makefile) and 64 iterations;
// 1024x1024 here (the first runs used 512x512).
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(call) do { \
    cudaError_t e = (call); \
    if (e != cudaSuccess) { \
        fprintf(stderr, "%s\n", cudaGetErrorString(e)); \
        exit(1); \
    } \
} while (0)

#ifndef SIZE
#define SIZE 1024
#endif
#ifndef ITERS
#define ITERS 64
#endif
constexpr int NT = 128;  // threads per block (Vortex uses its thread count)

struct mixfu_result_t {
    float f;
    uint32_t i;
};

__host__ __device__ inline mixfu_result_t mixfu_compute(uint32_t row, uint32_t col,
                                                        uint32_t size, uint32_t iters) {
    uint32_t x0 = row * size + col;
    uint32_t x1 = col * size + row;
    uint32_t x2 = x0 ^ 0x9e3779b9u;
    uint32_t x3 = x1 + 0x7f4a7c15u;
    uint32_t x4 = x2 ^ x3;
    uint32_t x5 = x2 + x3;
    uint32_t x6 = x4 ^ 0x85ebca6bu;
    uint32_t x7 = x5 + 0xc2b2ae35u;
    float a0 = (float)(x0 & 0xff) * 0.0078125f;
    float a1 = (float)(x1 & 0xff) * 0.0078125f;
    float a2 = a0 + 0.25f;
    float a3 = a1 + 0.25f;
    float a4 = a0 - 0.5f;
    float a5 = a1 - 0.5f;
    float a6 = a2 * 0.5f;
    float a7 = a3 * 0.5f;
    for (uint32_t i = 0; i < iters; ++i) {
        a0 = fmaf(a0, 0.25f, a1);
        x0 += x1;
        a1 = fmaf(a1, 0.25f, a2);
        x1 ^= x2;
        a2 = fmaf(a2, 0.25f, a3);
        x2 += x3;
        a3 = fmaf(a3, 0.25f, a4);
        x3 ^= x4;
        a4 = fmaf(a4, 0.25f, a5);
        x4 += x5;
        a5 = fmaf(a5, 0.25f, a6);
        x5 ^= x6;
        a6 = fmaf(a6, 0.25f, a7);
        x6 += x7;
        a7 = fmaf(a7, 0.25f, a0);
        x7 ^= x0;
        x3 += x4 * x5;
        x6 ^= (uint32_t)(((uint64_t)x7 * x1) >> 32);
        a3 = fmaf(a3, 0.5f, fminf(a5, 1.0f));
        a6 = fmaf((float)(x2 & 0xf), 0.0625f, a6);
#ifdef MIXFU_DIV
        x5 += x6 / (x7 | 1u);
        x2 ^= x3 % (x0 | 1u);
        a5 = a5 / (fabsf(a6) + 1.5f);
        a1 = fmaf(a1, 0.25f, sqrtf(fabsf(a7) + 0.25f));
#endif
    }
    mixfu_result_t r;
    r.f = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
    r.i = ((x0 ^ x1) + (x2 ^ x3)) ^ ((x4 + x5) ^ (x6 + x7));
    return r;
}

__global__ void mixfu(mixfu_result_t *dst, int size, int iters) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y;
    if (col >= size) return;
    dst[row * size + col] = mixfu_compute(row, col, size, iters);
}

int main() {
    const size_t n = (size_t)SIZE * SIZE;
    std::vector<mixfu_result_t> h(n);
    mixfu_result_t *d;
    CHECK(cudaMalloc(&d, n * sizeof(mixfu_result_t)));

    dim3 grid((SIZE + NT - 1) / NT, SIZE), block(NT);
    mixfu<<<grid, block>>>(d, SIZE, ITERS);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(h.data(), d, n * sizeof(mixfu_result_t), cudaMemcpyDeviceToHost));

    int errors = 0;
    double max_err = 0.0;
    for (int row = 0; row < SIZE; ++row)
        for (int col = 0; col < SIZE; ++col) {
            mixfu_result_t r = mixfu_compute(row, col, SIZE, ITERS);
            const mixfu_result_t &g = h[(size_t)row * SIZE + col];
            errors += r.i != g.i;
            max_err = fmax(max_err, fabs(r.f - g.f) / fmax(1.0, fabs(r.f)));
        }
    if (errors || max_err > 1e-4) {
        printf("FAIL: %d integer mismatches, max float rel error %.4g\n", errors, max_err);
        return 1;
    }
    printf("PASS: mixfu %dx%d, %d iterations (%d blocks x %d threads), max float rel error %.2g\n",
           SIZE, SIZE, ITERS, grid.x * grid.y, NT, max_err);
    CHECK(cudaFree(d));
}
