// CUDA port of Vortex tests/opencl/hotspot (Rodinia HotSpot, pyramid blocking).
// Each BLOCK x BLOCK block caches a halo-padded tile in shared memory and runs
// PYRAMID time steps, with barriers between steps. The halo shrinks by one cell
// per step, so edge threads drop out and warps run partially active.
// FP32 stencil + shared memory; SFU, FP64 and tensor cores stay idle.
// Vortex defaults: 32x32 grid, BLOCK=4 (its 16-thread work-group), PYRAMID=1,
// 4 iterations. Here: 2048x2048 grid (48 MB, larger than the 40 MB L2), BLOCK=16,
// PYRAMID=2, 4 iterations in 2 launches. (The first runs used 512x512, 8 iterations.)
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

#ifndef GRID
#define GRID 2048
#endif
#ifndef BLOCK
#define BLOCK 16
#endif
#ifndef PYRAMID
#define PYRAMID 2
#endif
#ifndef ITERS
#define ITERS 4
#endif
constexpr int EXPAND_RATE = 2;
constexpr float MAX_PD = 3.0e6f, PRECISION = 0.001f, SPEC_HEAT_SI = 1.75e6f;
constexpr float K_SI = 100.0f, FACTOR_CHIP = 0.5f;
constexpr float t_chip = 0.0005f, chip_height = 0.016f, chip_width = 0.016f;
constexpr float amb_temp = 80.0f;

#define IN_RANGE(x, min, max) ((x) >= (min) && (x) <= (max))

__global__ void hotspot(int iteration, const float *power, const float *temp_src,
                        float *temp_dst, int grid_cols, int grid_rows, int border_cols,
                        int border_rows, float Cap, float Rx, float Ry, float Rz, float step) {
    __shared__ float temp_on_cuda[BLOCK][BLOCK];
    __shared__ float power_on_cuda[BLOCK][BLOCK];
    __shared__ float temp_t[BLOCK][BLOCK];

    int bx = blockIdx.x, by = blockIdx.y;
    int tx = threadIdx.x, ty = threadIdx.y;
    float step_div_Cap = step / Cap;
    float Rx_1 = 1 / Rx, Ry_1 = 1 / Ry, Rz_1 = 1 / Rz;

    int small_block_rows = BLOCK - iteration * 2;
    int small_block_cols = BLOCK - iteration * 2;
    int blkY = small_block_rows * by - border_rows;
    int blkX = small_block_cols * bx - border_cols;
    int blkYmax = blkY + BLOCK - 1;
    int blkXmax = blkX + BLOCK - 1;
    int yidx = blkY + ty;
    int xidx = blkX + tx;
    int index = grid_cols * yidx + xidx;

    if (IN_RANGE(yidx, 0, grid_rows - 1) && IN_RANGE(xidx, 0, grid_cols - 1)) {
        temp_on_cuda[ty][tx] = temp_src[index];
        power_on_cuda[ty][tx] = power[index];
    }
    __syncthreads();

    int validYmin = (blkY < 0) ? -blkY : 0;
    int validYmax = (blkYmax > grid_rows - 1) ? BLOCK - 1 - (blkYmax - grid_rows + 1) : BLOCK - 1;
    int validXmin = (blkX < 0) ? -blkX : 0;
    int validXmax = (blkXmax > grid_cols - 1) ? BLOCK - 1 - (blkXmax - grid_cols + 1) : BLOCK - 1;
    int N = ty - 1, S = ty + 1, W = tx - 1, E = tx + 1;
    N = (N < validYmin) ? validYmin : N;
    S = (S > validYmax) ? validYmax : S;
    W = (W < validXmin) ? validXmin : W;
    E = (E > validXmax) ? validXmax : E;

    bool computed = false;
    for (int i = 0; i < iteration; i++) {
        computed = false;
        if (IN_RANGE(tx, i + 1, BLOCK - i - 2) && IN_RANGE(ty, i + 1, BLOCK - i - 2) &&
            IN_RANGE(tx, validXmin, validXmax) && IN_RANGE(ty, validYmin, validYmax)) {
            computed = true;
            temp_t[ty][tx] = temp_on_cuda[ty][tx] + step_div_Cap * (power_on_cuda[ty][tx] +
                (temp_on_cuda[S][tx] + temp_on_cuda[N][tx] - 2.0f * temp_on_cuda[ty][tx]) * Ry_1 +
                (temp_on_cuda[ty][E] + temp_on_cuda[ty][W] - 2.0f * temp_on_cuda[ty][tx]) * Rx_1 +
                (amb_temp - temp_on_cuda[ty][tx]) * Rz_1);
        }
        __syncthreads();
        if (i == iteration - 1) break;
        if (computed) temp_on_cuda[ty][tx] = temp_t[ty][tx];
        __syncthreads();
    }
    if (computed) temp_dst[index] = temp_t[ty][tx];
}

// CPU reference: plain explicit time steps with clamped (Neumann) boundaries.
static void hotspot_cpu(std::vector<float> &t, const std::vector<float> &p, int iters,
                        float Cap, float Rx, float Ry, float Rz, float step) {
    std::vector<float> nt(t.size());
    float sdc = step / Cap, Rx_1 = 1.0f / Rx, Ry_1 = 1.0f / Ry, Rz_1 = 1.0f / Rz;
    for (int it = 0; it < iters; ++it) {
        for (int r = 0; r < GRID; ++r)
            for (int c = 0; c < GRID; ++c) {
                float cur = t[r * GRID + c];
                float n = t[(r > 0 ? r - 1 : r) * GRID + c];
                float s = t[(r < GRID - 1 ? r + 1 : r) * GRID + c];
                float w = t[r * GRID + (c > 0 ? c - 1 : c)];
                float e = t[r * GRID + (c < GRID - 1 ? c + 1 : c)];
                nt[r * GRID + c] = cur + sdc * (p[r * GRID + c] + (s + n - 2.0f * cur) * Ry_1 +
                                                (e + w - 2.0f * cur) * Rx_1 + (amb_temp - cur) * Rz_1);
            }
        t.swap(nt);
    }
}

int main() {
    const int size = GRID * GRID;
    std::vector<float> htemp(size), hpower(size);
    srand(7);
    for (int i = 0; i < size; ++i) {
        htemp[i] = 300.0f + (rand() % 250) * 0.1f;
        hpower[i] = (rand() % 1000) * 1e-3f;
    }

    float grid_height = chip_height / GRID, grid_width = chip_width / GRID;
    float Cap = FACTOR_CHIP * SPEC_HEAT_SI * t_chip * grid_width * grid_height;
    float Rx = grid_width / (2.0f * K_SI * t_chip * grid_height);
    float Ry = grid_height / (2.0f * K_SI * t_chip * grid_width);
    float Rz = t_chip / (K_SI * grid_height * grid_width);
    float max_slope = MAX_PD / (FACTOR_CHIP * t_chip * SPEC_HEAT_SI);
    float step = PRECISION / max_slope;

    int border = PYRAMID * EXPAND_RATE / 2;
    int small_block = BLOCK - PYRAMID * EXPAND_RATE;
    int blocks = (GRID + small_block - 1) / small_block;

    float *power, *temp[2];
    CHECK(cudaMalloc(&power, size * sizeof(float)));
    CHECK(cudaMalloc(&temp[0], size * sizeof(float)));
    CHECK(cudaMalloc(&temp[1], size * sizeof(float)));
    CHECK(cudaMemcpy(power, hpower.data(), size * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(temp[0], htemp.data(), size * sizeof(float), cudaMemcpyHostToDevice));

    dim3 block(BLOCK, BLOCK), grid(blocks, blocks);
    int src = 0, launches = 0;
    for (int t = 0; t < ITERS; t += PYRAMID) {
        int it = (PYRAMID < ITERS - t) ? PYRAMID : ITERS - t;
        hotspot<<<grid, block>>>(it, power, temp[src], temp[1 - src], GRID, GRID, border,
                                 border, Cap, Rx, Ry, Rz, step);
        CHECK(cudaGetLastError());
        CHECK(cudaDeviceSynchronize());
        src = 1 - src;
        ++launches;
    }
    std::vector<float> gout(size);
    CHECK(cudaMemcpy(gout.data(), temp[src], size * sizeof(float), cudaMemcpyDeviceToHost));

    hotspot_cpu(htemp, hpower, ITERS, Cap, Rx, Ry, Rz, step);
    double max_err = 0.0;
    for (int i = 0; i < size; ++i) max_err = fmax(max_err, fabs(gout[i] - htemp[i]));
    if (max_err > 1e-2) {
        printf("FAIL: max abs error %.4g\n", max_err);
        return 1;
    }
    printf("PASS: hotspot %dx%d, %d iterations in %d launches (%dx%d blocks of %dx%d), max abs error %.2g\n",
           GRID, GRID, ITERS, launches, blocks, blocks, BLOCK, BLOCK, max_err);
    CHECK(cudaFree(power));
    CHECK(cudaFree(temp[0]));
    CHECK(cudaFree(temp[1]));
}
