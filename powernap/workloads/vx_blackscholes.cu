// CUDA port of Vortex tests/opencl/blackscholes (NVIDIA SDK BlackScholes).
// Grid-stride loop, one European call/put pair per option. Uses expf, logf and
// sqrtf, which compile to SFU (MUFU) instructions plus FP32 FMA, and FP32
// divides: the SFU-heavy kernel of the set. FP64 and tensor cores stay idle.
// Vortex default is 16*16 options x 16 launches. Here 2^22 options (the NVIDIA SDK uses
// 4M), 80 MB, x 2 launches. (The first runs used 2^18 options.)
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

#ifndef OPT_N
#define OPT_N (1 << 22)
#endif
#ifndef LAUNCHES
#define LAUNCHES 2
#endif
constexpr float R = 0.02f, V = 0.30f;  // same as the Vortex test

__host__ __device__ inline float CND(float d) {
    const float A1 = 0.31938153f, A2 = -0.356563782f, A3 = 1.781477937f;
    const float A4 = -1.821255978f, A5 = 1.330274429f;
    const float RSQRT2PI = 0.39894228040143267793994605993438f;
    float K = 1.0f / (1.0f + 0.2316419f * fabsf(d));
    float cnd = RSQRT2PI * expf(-0.5f * d * d) *
                (K * (A1 + K * (A2 + K * (A3 + K * (A4 + K * A5)))));
    if (d > 0) cnd = 1.0f - cnd;
    return cnd;
}

__host__ __device__ inline void body(float &call, float &put, float S, float X, float T) {
    float sqrtT = sqrtf(T);
    float d1 = (logf(S / X) + (R + 0.5f * V * V) * T) / (V * sqrtT);
    float d2 = d1 - V * sqrtT;
    float CNDD1 = CND(d1), CNDD2 = CND(d2);
    float expRT = expf(-R * T);
    call = S * CNDD1 - X * expRT * CNDD2;
    put = X * expRT * (1.0f - CNDD2) - S * (1.0f - CNDD1);
}

__global__ void blackscholes(float *call, float *put, const float *S, const float *X,
                             const float *T, unsigned optN) {
    for (unsigned opt = blockIdx.x * blockDim.x + threadIdx.x; opt < optN;
         opt += gridDim.x * blockDim.x)
        body(call[opt], put[opt], S[opt], X[opt], T[opt]);
}

static float rand_float(float lo, float hi) {
    return lo + (float)rand() / RAND_MAX * (hi - lo);
}

int main() {
    std::vector<float> hS(OPT_N), hX(OPT_N), hT(OPT_N), hcall(OPT_N), hput(OPT_N);
    srand(2009);  // same seed and ranges as the Vortex test
    for (int i = 0; i < OPT_N; ++i) {
        hS[i] = rand_float(5.0f, 30.0f);
        hX[i] = rand_float(1.0f, 100.0f);
        hT[i] = rand_float(0.25f, 10.0f);
    }

    float *call, *put, *S, *X, *T;
    CHECK(cudaMalloc(&call, OPT_N * sizeof(float)));
    CHECK(cudaMalloc(&put, OPT_N * sizeof(float)));
    CHECK(cudaMalloc(&S, OPT_N * sizeof(float)));
    CHECK(cudaMalloc(&X, OPT_N * sizeof(float)));
    CHECK(cudaMalloc(&T, OPT_N * sizeof(float)));
    CHECK(cudaMemcpy(S, hS.data(), OPT_N * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(X, hX.data(), OPT_N * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(T, hT.data(), OPT_N * sizeof(float), cudaMemcpyHostToDevice));

    for (int l = 0; l < LAUNCHES; ++l) {
        blackscholes<<<480, 128>>>(call, put, S, X, T, OPT_N);  // SDK launch shape
        CHECK(cudaGetLastError());
        CHECK(cudaDeviceSynchronize());
    }
    CHECK(cudaMemcpy(hcall.data(), call, OPT_N * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(hput.data(), put, OPT_N * sizeof(float), cudaMemcpyDeviceToHost));

    double max_err = 0.0;
    for (int i = 0; i < OPT_N; ++i) {
        float c, p;
        body(c, p, hS[i], hX[i], hT[i]);
        max_err = fmax(max_err, fmax(fabs(c - hcall[i]), fabs(p - hput[i])));
    }
    if (max_err > 1e-3) {
        printf("FAIL: max abs error %.4g\n", max_err);
        return 1;
    }
    printf("PASS: blackscholes %d options x %d launches (480 blocks x 128 threads), max abs error %.2g\n",
           OPT_N, LAUNCHES, max_err);
    CHECK(cudaFree(call));
    CHECK(cudaFree(put));
    CHECK(cudaFree(S));
    CHECK(cudaFree(X));
    CHECK(cudaFree(T));
}
