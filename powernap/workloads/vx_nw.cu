// CUDA port of Vortex tests/opencl/nw (Rodinia Needleman-Wunsch).
// The score matrix is processed in 16x16 tiles along anti-diagonals: one launch
// per diagonal, growing (kernel1) then shrinking (kernel2), with one 16-thread
// block per tile. Inside a tile the threads sweep their own anti-diagonal, so
// at most 16 of a warp's 32 lanes are ever active and most steps use fewer.
// Integer max/add and shared memory only: every FP unit, the SFU and tensor
// cores stay idle, and most SMs sit empty in the short first and last launches.
// Vortex default dimension is 32 (3 launches). 2048 here, Rodinia's default
// (255 launches, 34 MB). (The first runs used 512.)
#include <cuda_runtime.h>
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

#define BLOCK_SIZE 16
#ifndef DIM
#define DIM 2048  // multiple of BLOCK_SIZE
#endif
constexpr int PENALTY = 10;

static const int blosum62[24][24] = {
  { 4, -1, -2, -2,  0, -1, -1,  0, -2, -1, -1, -1, -1, -2, -1,  1,  0, -3, -2,  0, -2, -1,  0, -4},
  {-1,  5,  0, -2, -3,  1,  0, -2,  0, -3, -2,  2, -1, -3, -2, -1, -1, -3, -2, -3, -1,  0, -1, -4},
  {-2,  0,  6,  1, -3,  0,  0,  0,  1, -3, -3,  0, -2, -3, -2,  1,  0, -4, -2, -3,  3,  0, -1, -4},
  {-2, -2,  1,  6, -3,  0,  2, -1, -1, -3, -4, -1, -3, -3, -1,  0, -1, -4, -3, -3,  4,  1, -1, -4},
  { 0, -3, -3, -3,  9, -3, -4, -3, -3, -1, -1, -3, -1, -2, -3, -1, -1, -2, -2, -1, -3, -3, -2, -4},
  {-1,  1,  0,  0, -3,  5,  2, -2,  0, -3, -2,  1,  0, -3, -1,  0, -1, -2, -1, -2,  0,  3, -1, -4},
  {-1,  0,  0,  2, -4,  2,  5, -2,  0, -3, -3,  1, -2, -3, -1,  0, -1, -3, -2, -2,  1,  4, -1, -4},
  { 0, -2,  0, -1, -3, -2, -2,  6, -2, -4, -4, -2, -3, -3, -2,  0, -2, -2, -3, -3, -1, -2, -1, -4},
  {-2,  0,  1, -1, -3,  0,  0, -2,  8, -3, -3, -1, -2, -1, -2, -1, -2, -2,  2, -3,  0,  0, -1, -4},
  {-1, -3, -3, -3, -1, -3, -3, -4, -3,  4,  2, -3,  1,  0, -3, -2, -1, -3, -1,  3, -3, -3, -1, -4},
  {-1, -2, -3, -4, -1, -2, -3, -4, -3,  2,  4, -2,  2,  0, -3, -2, -1, -2, -1,  1, -4, -3, -1, -4},
  {-1,  2,  0, -1, -3,  1,  1, -2, -1, -3, -2,  5, -1, -3, -1,  0, -1, -3, -2, -2,  0,  1, -1, -4},
  {-1, -1, -2, -3, -1,  0, -2, -3, -2,  1,  2, -1,  5,  0, -2, -1, -1, -1, -1,  1, -3, -1, -1, -4},
  {-2, -3, -3, -3, -2, -3, -3, -3, -1,  0,  0, -3,  0,  6, -4, -2, -2,  1,  3, -1, -3, -3, -1, -4},
  {-1, -2, -2, -1, -3, -1, -1, -2, -2, -3, -3, -1, -2, -4,  7, -1, -1, -4, -3, -2, -2, -1, -2, -4},
  { 1, -1,  1,  0, -1,  0,  0,  0, -1, -2, -2,  0, -1, -2, -1,  4,  1, -3, -2, -2,  0,  0,  0, -4},
  { 0, -1,  0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1,  1,  5, -2, -2,  0, -1, -1,  0, -4},
  {-3, -3, -4, -4, -2, -2, -3, -2, -2, -3, -2, -3, -1,  1, -4, -3, -2, 11,  2, -3, -4, -3, -2, -4},
  {-2, -2, -2, -3, -2, -1, -2, -3,  2, -1, -1, -2, -1,  3, -3, -2, -2,  2,  7, -1, -3, -2, -1, -4},
  { 0, -3, -3, -3, -1, -2, -2, -3, -3,  3,  1, -2,  1, -1, -2, -2,  0, -3, -1,  4, -3, -2, -1, -4},
  {-2, -1,  3,  4, -3,  0,  1, -1,  0, -3, -4,  0, -3, -3, -2,  0, -1, -4, -3, -3,  4,  1, -1, -4},
  {-1,  0,  0,  1, -3,  3,  4, -2,  0, -3, -3,  1, -1, -3, -1,  0, -1, -3, -2, -2,  1,  4, -1, -4},
  { 0, -1, -1, -1, -2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -2,  0,  0, -2, -1, -1, -1, -1, -1, -4},
  {-4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4,  1}
};

__host__ __device__ inline int maximum(int a, int b, int c) {
    int k = (a <= b) ? b : a;
    return (k <= c) ? c : k;
}

#define SCORE(i, j) input_itemsets_l[(j) + (i) * (BLOCK_SIZE + 1)]
#define REF(i, j) reference_l[(j) + (i) * BLOCK_SIZE]

// One 16x16 tile; kernel1 and kernel2 differ only in which tile a block takes.
__device__ void nw_tile(const int *reference_d, int *input_itemsets_d, int cols, int penalty,
                        int b_index_x, int b_index_y) {
    __shared__ int input_itemsets_l[(BLOCK_SIZE + 1) * (BLOCK_SIZE + 1)];
    __shared__ int reference_l[BLOCK_SIZE * BLOCK_SIZE];
    int tx = threadIdx.x;
    int index = cols * BLOCK_SIZE * b_index_y + BLOCK_SIZE * b_index_x + tx + (cols + 1);
    int index_n = cols * BLOCK_SIZE * b_index_y + BLOCK_SIZE * b_index_x + tx + (1);
    int index_w = cols * BLOCK_SIZE * b_index_y + BLOCK_SIZE * b_index_x + (cols);
    int index_nw = cols * BLOCK_SIZE * b_index_y + BLOCK_SIZE * b_index_x;

    if (tx == 0) SCORE(tx, 0) = input_itemsets_d[index_nw + tx];
    __syncthreads();
    for (int ty = 0; ty < BLOCK_SIZE; ty++) REF(ty, tx) = reference_d[index + cols * ty];
    __syncthreads();
    SCORE((tx + 1), 0) = input_itemsets_d[index_w + cols * tx];
    __syncthreads();
    SCORE(0, (tx + 1)) = input_itemsets_d[index_n];
    __syncthreads();

    for (int m = 0; m < BLOCK_SIZE; m++) {
        if (tx <= m) {
            int x = tx + 1, y = m - tx + 1;
            SCORE(y, x) = maximum(SCORE(y - 1, x - 1) + REF(y - 1, x - 1),
                                  SCORE(y, x - 1) - penalty, SCORE(y - 1, x) - penalty);
        }
        __syncthreads();
    }
    for (int m = BLOCK_SIZE - 2; m >= 0; m--) {
        if (tx <= m) {
            int x = tx + BLOCK_SIZE - m, y = BLOCK_SIZE - tx;
            SCORE(y, x) = maximum(SCORE(y - 1, x - 1) + REF(y - 1, x - 1),
                                  SCORE(y, x - 1) - penalty, SCORE(y - 1, x) - penalty);
        }
        __syncthreads();
    }
    for (int ty = 0; ty < BLOCK_SIZE; ty++)
        input_itemsets_d[index + cols * ty] = SCORE((ty + 1), (tx + 1));
}

__global__ void nw_kernel1(const int *reference_d, int *input_itemsets_d, int cols,
                           int penalty, int blk) {
    nw_tile(reference_d, input_itemsets_d, cols, penalty, blockIdx.x, blk - 1 - blockIdx.x);
}

__global__ void nw_kernel2(const int *reference_d, int *input_itemsets_d, int cols,
                           int penalty, int blk, int block_width) {
    nw_tile(reference_d, input_itemsets_d, cols, penalty, blockIdx.x + block_width - blk,
            block_width - blockIdx.x - 1);
}

int main() {
    const int max_rows = DIM + 1, max_cols = DIM + 1;
    const int matrix_size = max_rows * max_cols;
    std::vector<int> reference(matrix_size, 0), itemsets(matrix_size, 0);

    // Deterministic input, generated exactly like the Vortex test (Rodinia order).
    srand(7);
    for (int i = 1; i < max_rows; ++i) itemsets[i * max_cols] = rand() % 10 + 1;
    for (int j = 1; j < max_cols; ++j) itemsets[j] = rand() % 10 + 1;
    for (int i = 1; i < max_cols; ++i)
        for (int j = 1; j < max_rows; ++j)
            reference[i * max_cols + j] = blosum62[itemsets[i * max_cols]][itemsets[j]];
    for (int i = 1; i < max_rows; ++i) itemsets[i * max_cols] = -i * PENALTY;
    for (int j = 1; j < max_cols; ++j) itemsets[j] = -j * PENALTY;

    int *ref_d, *items_d;
    CHECK(cudaMalloc(&ref_d, matrix_size * sizeof(int)));
    CHECK(cudaMalloc(&items_d, matrix_size * sizeof(int)));
    CHECK(cudaMemcpy(ref_d, reference.data(), matrix_size * sizeof(int), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(items_d, itemsets.data(), matrix_size * sizeof(int), cudaMemcpyHostToDevice));

    const int block_width = (max_cols - 1) / BLOCK_SIZE;
    int launches = 0;
    for (int blk = 1; blk <= block_width; ++blk, ++launches)
        nw_kernel1<<<blk, BLOCK_SIZE>>>(ref_d, items_d, max_cols, PENALTY, blk);
    for (int blk = block_width - 1; blk >= 1; --blk, ++launches)
        nw_kernel2<<<blk, BLOCK_SIZE>>>(ref_d, items_d, max_cols, PENALTY, blk, block_width);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    std::vector<int> gpu(matrix_size);
    CHECK(cudaMemcpy(gpu.data(), items_d, matrix_size * sizeof(int), cudaMemcpyDeviceToHost));

    // CPU reference (same recurrence, row by row)
    for (int i = 1; i < max_rows; ++i)
        for (int j = 1; j < max_cols; ++j)
            itemsets[i * max_cols + j] =
                maximum(itemsets[(i - 1) * max_cols + (j - 1)] + reference[i * max_cols + j],
                        itemsets[i * max_cols + (j - 1)] - PENALTY,
                        itemsets[(i - 1) * max_cols + j] - PENALTY);
    int errors = 0;
    for (int i = 0; i < matrix_size; ++i) errors += gpu[i] != itemsets[i];
    if (errors) {
        printf("FAIL: %d score mismatches\n", errors);
        return 1;
    }
    printf("PASS: nw %dx%d, %d launches of up to %d blocks x %d threads, score %d\n", DIM, DIM,
           launches, block_width, BLOCK_SIZE, gpu[matrix_size - 1]);
    CHECK(cudaFree(ref_d));
    CHECK(cudaFree(items_d));
}
