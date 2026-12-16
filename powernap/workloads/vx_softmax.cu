// CUDA port of Vortex tests/regression/softmax (one thread per row, three passes).
// Vortex's exp() is a 4-term polynomial (common.h), so this kernel uses only
// FP32 add/mul/compare plus one FP32 divide per element: no SFU exp. That is
// kept here on purpose so both platforms run the same math; it differs from
// the attention softmax (attention.cu), which calls __expf on the SFU.
// Vortex default is ROWS=COLS=64. Here 131072 rows x 128: the attention softmax of a
// BERT-large layer at sequence length 128, batch 64 (64 x 16 heads x 128 queries),
// 64 MB in + 64 MB out, larger than the 40 MB L2. (The first runs used 4096 x 256.)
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

#ifndef ROWS
#define ROWS 131072
#endif
#ifndef COLS
#define COLS 128
#endif
constexpr int BS = 32;  // threads per block

__host__ __device__ inline float poly_exp(float x) {  // Vortex common.h exp()
    float y = 1 + x * 0.25f;
    y = 1 + x * y * 0.333f;
    y = 1 + x * y * 0.5f;
    y = 1 + x * y;
    return y;
}

__global__ void softmax(float *src, float *dst, int num_rows, int num_cols) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= num_rows) return;
    size_t offset = (size_t)row * num_cols;

    float max = 0.0f;
    for (int i = 0; i < num_cols; i++) {
        float curr = src[offset + i];
        if (curr > max) max = curr;
    }
    float sum = 0.0f;
    for (int i = 0; i < num_cols; i++) {
        float computed = poly_exp(src[offset + i] - max);
        src[offset + i] = computed;
        sum += computed;
    }
    for (int i = 0; i < num_cols; i++)
        dst[offset + i] = src[offset + i] / sum;
}

int main() {
    const size_t n = (size_t)ROWS * COLS;
    std::vector<float> hsrc(n), hdst(n);
    srand(50);  // same seed as the Vortex test
    for (size_t i = 0; i < n; ++i) hsrc[i] = (float)rand() / RAND_MAX;

    float *src, *dst;
    CHECK(cudaMalloc(&src, n * sizeof(float)));
    CHECK(cudaMalloc(&dst, n * sizeof(float)));
    CHECK(cudaMemcpy(src, hsrc.data(), n * sizeof(float), cudaMemcpyHostToDevice));

    softmax<<<(ROWS + BS - 1) / BS, BS>>>(src, dst, ROWS, COLS);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(hdst.data(), dst, n * sizeof(float), cudaMemcpyDeviceToHost));

    double max_err = 0.0;
    std::vector<float> e(COLS);
    for (int r = 0; r < ROWS; ++r) {
        const float *s = &hsrc[(size_t)r * COLS];
        float m = 0.0f, sum = 0.0f;
        for (int i = 0; i < COLS; ++i) m = fmaxf(m, s[i]);
        for (int i = 0; i < COLS; ++i) sum += e[i] = poly_exp(s[i] - m);
        for (int i = 0; i < COLS; ++i)
            max_err = fmax(max_err, fabs(e[i] / sum - hdst[(size_t)r * COLS + i]));
    }
    if (max_err > 1e-5) {
        printf("FAIL: max abs error %.4g\n", max_err);
        return 1;
    }
    printf("PASS: softmax %dx%d (%d blocks x %d threads), max abs error %.2g\n",
           ROWS, COLS, (ROWS + BS - 1) / BS, BS, max_err);
    CHECK(cudaFree(src));
    CHECK(cudaFree(dst));
}
