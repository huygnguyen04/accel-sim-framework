// CUDA port of Vortex tests/regression/jacobi (one Jacobi sweep, one thread per row).
// The matrix is FP32 but each row sum is accumulated in double, exactly like the
// Vortex kernel, so this is the set's FP64 kernel: FP64 adds, FP32->FP64
// conversions, FP32 multiplies and one divide per row. Rows are read with a
// stride of N, so loads are uncoalesced and the kernel is memory-heavy.
// Vortex default is N=64 and 1 iteration. N=4096 here: a 64 MB matrix, larger than the
// 40 MB L2. One thread per row is the Vortex kernel's design, so only 4096 threads run.
// (The first runs used N=2048.)
#include <cuda_runtime.h>
#include <cmath>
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

#ifndef N
#define N 4096
#endif
constexpr int BS = 32;  // threads per block

__global__ void jacobi(const float *A, const float *x_old, const float *b, float *x_new, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    size_t index = (size_t)i * n;
    double sum = 0.0;
    for (int j = 0; j < n; j++) {
        if (j != i) sum += A[index + j] * x_old[j];
    }
    x_new[i] = (b[i] - sum) / A[index + i];
}

int main() {
    const size_t n2 = (size_t)N * N;
    std::vector<float> hA(n2), hx(N, 0.0f), hb(N), hout(N);
    srand(50);
    for (size_t i = 0; i < n2; ++i) hA[i] = (float)rand() / RAND_MAX;
    for (int i = 0; i < N; ++i) hb[i] = (float)rand() / RAND_MAX;
    // x starts at 0, as in the Vortex test. The products are then zero, but the
    // same FP64 instructions run (AccelWattch does not model data values).

    float *A, *x_old, *b, *x_new;
    CHECK(cudaMalloc(&A, n2 * sizeof(float)));
    CHECK(cudaMalloc(&x_old, N * sizeof(float)));
    CHECK(cudaMalloc(&b, N * sizeof(float)));
    CHECK(cudaMalloc(&x_new, N * sizeof(float)));
    CHECK(cudaMemcpy(A, hA.data(), n2 * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(x_old, hx.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(b, hb.data(), N * sizeof(float), cudaMemcpyHostToDevice));

    jacobi<<<(N + BS - 1) / BS, BS>>>(A, x_old, b, x_new, N);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(hout.data(), x_new, N * sizeof(float), cudaMemcpyDeviceToHost));

    double max_err = 0.0;
    for (int i = 0; i < N; ++i) {
        double sum = 0.0;
        for (int j = 0; j < N; ++j)
            if (j != i) sum += hA[(size_t)i * N + j] * hx[j];
        float ref = (hb[i] - sum) / hA[(size_t)i * N + i];
        max_err = fmax(max_err, fabs(ref - hout[i]) / fmax(1.0, fabs(ref)));
    }
    if (max_err > 1e-4) {
        printf("FAIL: max rel error %.4g\n", max_err);
        return 1;
    }
    printf("PASS: jacobi N=%d (%d blocks x %d threads), max rel error %.2g\n",
           N, (N + BS - 1) / BS, BS, max_err);
    CHECK(cudaFree(A));
    CHECK(cudaFree(x_old));
    CHECK(cudaFree(b));
    CHECK(cudaFree(x_new));
}
