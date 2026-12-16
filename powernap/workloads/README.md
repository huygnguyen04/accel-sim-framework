# Workloads

Each file is one CUDA program that checks its own result and prints `PASS`. The header comment gives the problem size and which units it uses.

| File | Origin |
|---|---|
| `vx_sgemm`, `vx_softmax`, `vx_bfs`, `vx_jacobi`, `vx_mixfu` | Our CUDA ports of the [Vortex](https://github.com/vortexgpgpu/vortex) regression tests |
| `vx_hotspot`, `vx_nw` | Our CUDA ports of Vortex's OpenCL tests, which come from the Rodinia benchmarks |
| `vx_blackscholes` | Our CUDA port of Vortex's OpenCL test, which comes from the NVIDIA SDK sample |
| `vx_dgemm` | FP64 version of `vx_sgemm` |
| `attention`, `wmma_gemm` | Written for this project, using the tensor cores |
| `tiny` | Vector add, to test the setup |

The results drop the `vx_` prefix, so `vx_sgemm` is listed as `sgemm`.

Vortex is under the Apache 2.0 license. The original licenses of the Rodinia and NVIDIA code apply to the parts that come from them.
