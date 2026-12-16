// FP64 twin of vx_sgemm.cu (naive GEMM, no shared memory), added 2026-12-08 so that one
// workload keeps the FP64 (DP) units busy at full-GPU scale: in the other workloads DP is
// either never used or, in jacobi, used by about one warp per SM.
// Same kernel body, block shape, size and seed as vx_sgemm.cu with float -> double, so the
// two differ only in the arithmetic unit: DFMA + global loads; SP-FMA, SFU and tensor cores
// stay idle (INT still does the address arithmetic).
// N=1024: 4096 blocks (~38 per SM), 24 MB of data (fits in the A100's 40 MB L2).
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

__global__ void dgemm(const double *A, const double *B, double *C, int size) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    double sum = 0.0;
    #pragma unroll 8
    for (int e = 0; e < size; ++e)
        sum += A[row * size + e] * B[e * size + col];
    C[row * size + col] = sum;
}

int main() {
    const size_t n2 = (size_t)N * N;
    std::vector<double> hA(n2), hB(n2), hC(n2);
    srand(50);  // same seed as vx_sgemm / the Vortex test
    for (size_t i = 0; i < n2; ++i) {
        hA[i] = (double)rand() / RAND_MAX;
        hB[i] = (double)rand() / RAND_MAX;
    }

    double *A, *B, *C;
    CHECK(cudaMalloc(&A, n2 * sizeof(double)));
    CHECK(cudaMalloc(&B, n2 * sizeof(double)));
    CHECK(cudaMalloc(&C, n2 * sizeof(double)));
    CHECK(cudaMemcpy(A, hA.data(), n2 * sizeof(double), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(B, hB.data(), n2 * sizeof(double), cudaMemcpyHostToDevice));

    dim3 block(BS, BS), grid(N / BS, N / BS);
    dgemm<<<grid, block>>>(A, B, C, N);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(hC.data(), C, n2 * sizeof(double), cudaMemcpyDeviceToHost));

    double max_err = 0.0;
    for (int r = 0; r < N; ++r)
        for (int c = 0; c < N; ++c) {
            double s = 0.0;
            for (int e = 0; e < N; ++e) s += hA[r * N + e] * hB[e * N + c];
            max_err = fmax(max_err, fabs(s - hC[r * N + c]) / fmax(1.0, fabs(s)));
        }
    if (max_err > 1e-10) {
        printf("FAIL: max rel error %.4g\n", max_err);
        return 1;
    }
    printf("PASS: dgemm N=%d (%d blocks x %d threads), max rel error %.2g\n",
           N, (N / BS) * (N / BS), BS * BS, max_err);
    CHECK(cudaFree(A));
    CHECK(cudaFree(B));
    CHECK(cudaFree(C));
}
