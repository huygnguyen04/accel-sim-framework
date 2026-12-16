// CUDA port of Vortex tests/regression/sgemm (naive FP32 GEMM, no shared memory).
// One thread per output element, C = A * B, all N x N. Same kernel body as the
// Vortex version, so the two platforms run the same instruction mix:
// FP32 FMA + global loads; SFU, FP64 and tensor cores stay idle.
// Vortex default is N=64. N=1024 here: a common FP32 GEMM size, 4096 blocks (~38 per
// SM), 12 MB of data. (The first runs used N=256.)
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(call) do { \
    cudaError_t e = (call); \
    if (e != cudaSuccess) { \
        fprintf(stderr, "%s\n", cudaGetErrorString(e)); \
        exit(1); \
    } \
} while (0)

#ifndef N
#define N 1024
#endif
constexpr int BS = 16;  // 16x16 threads per block

__global__ void sgemm(const float *A, const float *B, float *C, int size) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    float sum = 0.0f;
    #pragma unroll 8
    for (int e = 0; e < size; ++e)
        sum += A[row * size + e] * B[e * size + col];
    C[row * size + col] = sum;
}

int main() {
    const size_t n2 = (size_t)N * N;
    std::vector<float> hA(n2), hB(n2), hC(n2);
    srand(50);  // same seed as the Vortex test
    for (size_t i = 0; i < n2; ++i) {
        hA[i] = (float)rand() / RAND_MAX;
        hB[i] = (float)rand() / RAND_MAX;
    }

    float *A, *B, *C;
    CHECK(cudaMalloc(&A, n2 * sizeof(float)));
    CHECK(cudaMalloc(&B, n2 * sizeof(float)));
    CHECK(cudaMalloc(&C, n2 * sizeof(float)));
    CHECK(cudaMemcpy(A, hA.data(), n2 * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(B, hB.data(), n2 * sizeof(float), cudaMemcpyHostToDevice));

    dim3 block(BS, BS), grid(N / BS, N / BS);
    sgemm<<<grid, block>>>(A, B, C, N);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(hC.data(), C, n2 * sizeof(float), cudaMemcpyDeviceToHost));

    double max_err = 0.0;
    for (int r = 0; r < N; ++r)
        for (int c = 0; c < N; ++c) {
            float s = 0.0f;
            for (int e = 0; e < N; ++e) s += hA[r * N + e] * hB[e * N + c];
            max_err = fmax(max_err, fabs(s - hC[r * N + c]) / fmax(1.0, fabs(s)));
        }
    if (max_err > 1e-4) {
        printf("FAIL: max rel error %.4g\n", max_err);
        return 1;
    }
    printf("PASS: sgemm N=%d (%d blocks x %d threads), max rel error %.2g\n",
           N, (N / BS) * (N / BS), BS * BS, max_err);
    CHECK(cudaFree(A));
    CHECK(cudaFree(B));
    CHECK(cudaFree(C));
}
