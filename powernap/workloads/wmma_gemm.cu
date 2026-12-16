// 2048x2048x1024 WMMA GEMM: C = A * B, FP16 inputs, FP32 accumulate (an LLM projection-
// sized GEMM: 2048 tokens x 1024 -> 2048; 24 MB). The first runs used 512x512x512.
// One warp computes one 16x16 tile of C; 128-thread blocks (4 warps), 4096 blocks.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace nvcuda;

#define CHECK(call) do { \
    cudaError_t e = (call); \
    if (e != cudaSuccess) { \
        fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
        exit(1); \
    } \
} while (0)

constexpr int M = 2048, N = 2048, K = 1024;
constexpr int TILE = 16;
constexpr int WARPS_PER_BLOCK = 4;

// A is row-major MxK, B is column-major KxN, C is row-major MxN.
__global__ void wmma_gemm(const half *A, const half *B, float *C) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;
    int tiles_n = N / TILE;
    int tile_m = warp / tiles_n;
    int tile_n = warp % tiles_n;
    if (tile_m >= M / TILE) return;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    for (int k = 0; k < K; k += TILE) {
        wmma::load_matrix_sync(a_frag, A + tile_m * TILE * K + k, K);
        wmma::load_matrix_sync(b_frag, B + tile_n * TILE * K + k, K);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }
    wmma::store_matrix_sync(C + tile_m * TILE * N + tile_n * TILE, c_frag, N,
                            wmma::mem_row_major);
}

int main() {
    std::vector<half> hA(M * K), hB(K * N);
    std::vector<float> fA(M * K), fB(K * N), hC(M * N), ref(M * N, 0.0f);

    srand(752);
    // Small integer-valued inputs are exact in FP16, so the check is tight.
    for (int i = 0; i < M * K; ++i) {
        fA[i] = (float)(rand() % 5 - 2);
        hA[i] = __float2half(fA[i]);
    }
    for (int i = 0; i < K * N; ++i) {
        fB[i] = (float)(rand() % 5 - 2);
        hB[i] = __float2half(fB[i]);
    }

    half *dA, *dB;
    float *dC;
    CHECK(cudaMalloc(&dA, M * K * sizeof(half)));
    CHECK(cudaMalloc(&dB, K * N * sizeof(half)));
    CHECK(cudaMalloc(&dC, M * N * sizeof(float)));
    CHECK(cudaMemcpy(dA, hA.data(), M * K * sizeof(half), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dB, hB.data(), K * N * sizeof(half), cudaMemcpyHostToDevice));

    int tiles = (M / TILE) * (N / TILE);
    int blocks = tiles / WARPS_PER_BLOCK;
    wmma_gemm<<<blocks, WARPS_PER_BLOCK * 32>>>(dA, dB, dC);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(hC.data(), dC, M * N * sizeof(float), cudaMemcpyDeviceToHost));

    // B column-major: element (k, n) at fB[n * K + k].
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            float s = 0.0f;
            for (int k = 0; k < K; ++k) s += fA[m * K + k] * fB[n * K + k];
            ref[m * N + n] = s;
        }

    int errors = 0;
    for (int i = 0; i < M * N; ++i)
        if (fabsf(hC[i] - ref[i]) > 1e-3f) {
            if (errors < 5)
                fprintf(stderr, "mismatch at %d: got %f expected %f\n", i, hC[i], ref[i]);
            ++errors;
        }

    CHECK(cudaFree(dA));
    CHECK(cudaFree(dB));
    CHECK(cudaFree(dC));

    if (errors) {
        printf("FAIL: %d mismatches\n", errors);
        return 1;
    }
    printf("PASS: %dx%dx%d WMMA GEMM matches CPU reference (%d blocks x %d threads)\n",
           M, N, K, blocks, WARPS_PER_BLOCK * 32);
    return 0;
}
