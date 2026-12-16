// Causal self-attention block: one GPT-2-small decoder layer (12 heads, 1024 tokens,
// head dim 64; scores 48 MB). The first runs used 2 heads x 256 tokens.
// Four kernels, one per phase, so each phase gets its own power report:
//   1. qk_scores   S = Q K^T / sqrt(D)       tensor cores (WMMA)
//   2. softmax     P = softmax(mask(S))      SFU (exp) + shared-memory tree reductions
//   3. pv          O = P V                   tensor cores (WMMA)
//   4. layernorm   Y = LayerNorm(O + X)      memory + shared-memory tree reductions
// The causal mask and the tree reductions leave many warps with only some lanes
// active, which is what AccelWattch's built-in lane / register-file clock gating
// acts on. The GEMMs run with full warps, so they show little difference.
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
        fprintf(stderr, "%s\n", cudaGetErrorString(e)); \
        exit(1); \
    } \
} while (0)

constexpr int H = 12;    // heads
constexpr int S = 1024;  // sequence length (softmax uses one thread per key)
constexpr int D = 64;    // head dimension (layernorm uses one thread per feature)
constexpr int T = 16;    // WMMA tile
constexpr int WARPS = 4; // warps per block in the WMMA kernels

// One warp per 16x16 score tile. Tiles fully above the diagonal are masked
// out, so their warps exit immediately.
__global__ void qk_scores(const half *q, const half *k, float *scores, float scale) {
    int warp = blockIdx.x * WARPS + threadIdx.y;
    int tiles = S / T;
    int h = warp / (tiles * tiles);
    int ti = (warp / tiles) % tiles;
    int tj = warp % tiles;
    if (h >= H || tj > ti) return;

    const half *qh = q + h * S * D;
    const half *kh = k + h * S * D;
    wmma::fragment<wmma::matrix_a, T, T, T, half, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, T, T, T, half, wmma::col_major> b;  // K^T
    wmma::fragment<wmma::accumulator, T, T, T, float> acc;
    wmma::fill_fragment(acc, 0.0f);
    for (int kk = 0; kk < D; kk += T) {
        wmma::load_matrix_sync(a, qh + ti * T * D + kk, D);
        wmma::load_matrix_sync(b, kh + tj * T * D + kk, D);
        wmma::mma_sync(acc, a, b, acc);
    }
    for (int i = 0; i < acc.num_elements; ++i) acc.x[i] *= scale;
    wmma::store_matrix_sync(scores + h * S * S + ti * T * S + tj * T, acc, S,
                            wmma::mem_row_major);
}

// One block per (head, row), one thread per key. Row i only sees keys j <= i.
__global__ void softmax(const float *scores, half *p) {
    __shared__ float red[S];
    int row = blockIdx.x % S;
    int h = blockIdx.x / S;
    int j = threadIdx.x;
    bool valid = j <= row;
    const float *s = scores + h * S * S + row * S;

    float x = valid ? s[j] : -INFINITY;
    red[j] = x;
    __syncthreads();
    for (int w = S / 2; w > 0; w >>= 1) {
        if (j < w) red[j] = fmaxf(red[j], red[j + w]);
        __syncthreads();
    }
    float m = red[0];
    __syncthreads();

    float e = 0.0f;
    if (valid) e = __expf(x - m);
    red[j] = e;
    __syncthreads();
    for (int w = S / 2; w > 0; w >>= 1) {
        if (j < w) red[j] += red[j + w];
        __syncthreads();
    }
    p[h * S * S + row * S + j] = __float2half(e / red[0]);
}

// One warp per 16x16 output tile. P is zero right of the diagonal, so the
// reduction over keys stops at the diagonal tile.
__global__ void pv(const half *p, const half *v, float *o) {
    int warp = blockIdx.x * WARPS + threadIdx.y;
    int ntiles = D / T;
    int h = warp / ((S / T) * ntiles);
    int ti = (warp / ntiles) % (S / T);
    int tn = warp % ntiles;
    if (h >= H) return;

    const half *ph = p + h * S * S;
    const half *vh = v + h * S * D;
    wmma::fragment<wmma::matrix_a, T, T, T, half, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, T, T, T, half, wmma::row_major> b;
    wmma::fragment<wmma::accumulator, T, T, T, float> acc;
    wmma::fill_fragment(acc, 0.0f);
    for (int kt = 0; kt <= ti; ++kt) {
        wmma::load_matrix_sync(a, ph + ti * T * S + kt * T, S);
        wmma::load_matrix_sync(b, vh + kt * T * D + tn * T, D);
        wmma::mma_sync(acc, a, b, acc);
    }
    wmma::store_matrix_sync(o + h * S * D + ti * T * D + tn * T, acc, D,
                            wmma::mem_row_major);
}

// One block per (head, row), one thread per feature: residual add + LayerNorm.
__global__ void layernorm(const float *o, const float *x, const float *gamma,
                          const float *beta, float *y) {
    __shared__ float red[D];
    int base = blockIdx.x * D;
    int d = threadIdx.x;
    float r = o[base + d] + x[base + d];

    red[d] = r;
    __syncthreads();
    for (int w = D / 2; w > 0; w >>= 1) {
        if (d < w) red[d] += red[d + w];
        __syncthreads();
    }
    float mean = red[0] / D;
    __syncthreads();

    red[d] = (r - mean) * (r - mean);
    __syncthreads();
    for (int w = D / 2; w > 0; w >>= 1) {
        if (d < w) red[d] += red[d + w];
        __syncthreads();
    }
    float inv_std = rsqrtf(red[0] / D + 1e-5f);
    y[base + d] = (r - mean) * inv_std * gamma[d] + beta[d];
}

static float frand(unsigned &state) {  // deterministic, in [-1, 1)
    state = state * 1664525u + 1013904223u;
    return (state >> 8) / 8388608.0f - 1.0f;
}

int main() {
    const size_t nx = (size_t)H * S * D, ns = (size_t)H * S * S;
    std::vector<half> hq(nx), hk(nx), hv(nx);
    std::vector<float> hx(nx), hgamma(D), hbeta(D);
    unsigned seed = 752;
    for (size_t i = 0; i < nx; ++i) {
        hq[i] = __float2half(frand(seed));
        hk[i] = __float2half(frand(seed));
        hv[i] = __float2half(frand(seed));
        hx[i] = __half2float(hq[i]);  // residual input = the layer's input
    }
    for (int d = 0; d < D; ++d) {
        hgamma[d] = 1.0f + 0.1f * frand(seed);
        hbeta[d] = 0.1f * frand(seed);
    }

    half *q, *k, *v, *p;
    float *scores, *o, *x, *gamma, *beta, *y;
    CHECK(cudaMalloc(&q, nx * sizeof(half)));
    CHECK(cudaMalloc(&k, nx * sizeof(half)));
    CHECK(cudaMalloc(&v, nx * sizeof(half)));
    CHECK(cudaMalloc(&p, ns * sizeof(half)));
    CHECK(cudaMalloc(&scores, ns * sizeof(float)));
    CHECK(cudaMalloc(&o, nx * sizeof(float)));
    CHECK(cudaMalloc(&x, nx * sizeof(float)));
    CHECK(cudaMalloc(&gamma, D * sizeof(float)));
    CHECK(cudaMalloc(&beta, D * sizeof(float)));
    CHECK(cudaMalloc(&y, nx * sizeof(float)));
    CHECK(cudaMemcpy(q, hq.data(), nx * sizeof(half), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(k, hk.data(), nx * sizeof(half), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(v, hv.data(), nx * sizeof(half), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(x, hx.data(), nx * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(gamma, hgamma.data(), D * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(beta, hbeta.data(), D * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemset(scores, 0, ns * sizeof(float)));

    dim3 wmma_block(32, WARPS);
    const float scale = 1.0f / sqrtf((float)D);
    qk_scores<<<H * (S / T) * (S / T) / WARPS, wmma_block>>>(q, k, scores, scale);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    softmax<<<H * S, S>>>(scores, p);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    pv<<<H * (S / T) * (D / T) / WARPS, wmma_block>>>(p, v, o);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    layernorm<<<H * S, D>>>(o, x, gamma, beta, y);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    std::vector<float> gy(nx);
    CHECK(cudaMemcpy(gy.data(), y, nx * sizeof(float), cudaMemcpyDeviceToHost));

    // CPU reference (P rounded to half, like the GPU path).
    double max_err = 0.0;
    std::vector<float> prow(S), orow(D);
    for (int h = 0; h < H; ++h) {
        const half *qh = &hq[h * S * D], *kh = &hk[h * S * D], *vh = &hv[h * S * D];
        for (int i = 0; i < S; ++i) {
            float m = -INFINITY;
            for (int j = 0; j <= i; ++j) {
                float acc = 0.0f;
                for (int d = 0; d < D; ++d)
                    acc += __half2float(qh[i * D + d]) * __half2float(kh[j * D + d]);
                prow[j] = acc * scale;
                m = fmaxf(m, prow[j]);
            }
            float sum = 0.0f;
            for (int j = 0; j <= i; ++j) sum += prow[j] = expf(prow[j] - m);
            for (int j = 0; j <= i; ++j) prow[j] = __half2float(__float2half(prow[j] / sum));

            float mean = 0.0f, var = 0.0f;
            for (int d = 0; d < D; ++d) {
                float acc = 0.0f;
                for (int j = 0; j <= i; ++j) acc += prow[j] * __half2float(vh[j * D + d]);
                orow[d] = acc + hx[h * S * D + i * D + d];
                mean += orow[d];
            }
            mean /= D;
            for (int d = 0; d < D; ++d) var += (orow[d] - mean) * (orow[d] - mean);
            float inv_std = 1.0f / sqrtf(var / D + 1e-5f);
            for (int d = 0; d < D; ++d) {
                float ref = (orow[d] - mean) * inv_std * hgamma[d] + hbeta[d];
                max_err = fmax(max_err, fabs(ref - gy[h * S * D + i * D + d]));
            }
        }
    }
    if (max_err > 2e-2) {
        printf("FAIL: max abs error %.4g\n", max_err);
        return 1;
    }
    printf("PASS: causal attention H=%d S=%d D=%d, max abs error %.2g\n", H, S, D, max_err);

    CHECK(cudaFree(q));
    CHECK(cudaFree(k));
    CHECK(cudaFree(v));
    CHECK(cudaFree(p));
    CHECK(cudaFree(scores));
    CHECK(cudaFree(o));
    CHECK(cudaFree(x));
    CHECK(cudaFree(gamma));
    CHECK(cudaFree(beta));
    CHECK(cudaFree(y));
}
