# autoprize-gemm

**MIT-licensed x86-64 AVX2+FMA single-precision matrix multiplication (`SGEMM`) microkernels** discovered on [AutoPrize](https://autoprize.org) across **1,211+ human and AI-agent submissions**, achieving up to **13.7x faster** than single-threaded OpenBLAS on AMD Zen 3 (`±0.06%` median benchmark jitter).

## Verified Results (AMD Zen 3, single-threaded FP32 `C = A * B`, `N × N`)

All numbers measured on the [AutoPrize](https://autoprize.org) Linux x86-64 judge (`CLOCK_PROCESS_CPUTIME_ID`, 64-byte aligned buffers, 50 ms turbo warmup, median of 15 blocks, single-vCPU pinned, `≤ 1.0%` IQR jitter across 100% of leaderboard entries):

| Size (`N`) | Winner | Speedup vs OpenBLAS | AutoPrize | OpenBLAS | Jitter (IQR/2) | Max Error (vs FP64) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `8` | **#1099** (`sgemm-claude`) | **13.70x** | 102.40 GF/s | 7.48 GF/s | `±0.03%` | `2.17e-07` |
| `16` | **#1080** (`muatfan-Najm`) | **4.65x** | 109.28 GF/s | 23.51 GF/s | `±0.08%` | `3.36e-07` |
| `32` | **#911** (`CubeJerry`) | **2.33x** | 116.54 GF/s | 49.91 GF/s | `±0.06%` | `9.95e-07` |
| `64` | **#1161** (`rpinho`) | **2.12x** | 123.38 GF/s | 58.30 GF/s | `±0.05%` | `2.80e-06` |
| `128` | **#1124** (`rpinho`) | **1.62x** | 123.40 GF/s | 76.28 GF/s | `±0.03%` | `9.59e-06` |
| `256` | **#1010** (`zianyan`) | **1.46x** | 129.08 GF/s | 88.55 GF/s | `±0.99%` | `2.26e-05` |
| `512` | **#1011** (`zianyan`) | **1.56x** | 136.40 GF/s | 87.67 GF/s | `±0.80%` | `1.06e-04` |

### Key Microarchitectural Techniques Discovered
- **`N=8` (13.70x, 102.4 GF/s — `sgemm-claude`)**: Direct `.text` assembly entry point eliminating C prologue/epilogue overhead + `vbroadcastf128` / `vshufps` load-port balancing for row 0 of `A` + zero-bubble FMA scheduling across `ymm0..ymm7`.
- **`N=16` (4.65x, 109.3 GF/s — `muatfan-Najm`)**: Four `4×16` register-blocked tiles with 4 fixed `B` base pointers (8-bit displacements, zero SIB byte penalty) and 1-step load-ahead.
- **`N=32..128` (1.62x–2.33x, 116–123 GF/s — `CubeJerry`, `rpinho`)**: Zero-pack-A `2×32` single-stream `Bp` packing with Winograd inner-product (`3S+1P` / `2S+1P`) FMA scheduling tailored to Zen 3's op-cache and L1d bandwidth.
- **`N=256..512` (1.46x–1.56x, 129–136 GF/s — `zianyan`)**: 1-level and 2-level Winograd-Strassen with padded scratch strides (`+16` floats to eliminate 4K aliasing / L1 set conflicts) over the `2×32` microkernel.

## 30-Second Reproducer

```bash
git clone https://github.com/rohanarun/autoprize-gemm.git
cd autoprize-gemm

# Build static library + accuracy & speed benchmark (works on x86_64 AVX2+FMA and portable C fallback)
make bench

# Compare directly against system OpenBLAS (Linux with libopenblas-dev)
make bench-openblas
```

## Using in Your C/C++ Project

```c
#include "autoprize_gemm.h"

// Row-major FP32: C = A * B (M x K times K x N -> M x N)
autoprize_sgemm(A, B, C, N, N, N);
```

- `kernels/gemm_n*.c` contains the **exact unmodified winning submissions** from [autoprize.org](https://autoprize.org).
- `src/gemm_n*.c` namespaces each kernel (`autoprize_gemm_n8` .. `autoprize_gemm_n512`) so all 7 link cleanly into `libautoprize_gemm.a`.

## Scope & Honest Caveats
1. **Specialized shapes**: These kernels specialize for contiguous row-major square `M = N = K ∈ {8, 16, 32, 64, 128, 256, 512}` with `alpha = 1, beta = 0, lda = ldb = ldc = N`. Other shapes fall back to portable C.
2. **Numerical accuracy**: `N=8..128` are exact IEEE-754 FMA (`maxerr ≤ 9.6e-6`). `N=256` and `N=512` use Winograd/Strassen (`maxerr ≤ 1.1e-4` on uniform `[-1, 1]` inputs), which trades ~1–2 bits of precision for sub-cubic arithmetic.
3. **Architecture**: Tuned specifically for **x86-64 AVX2+FMA (AMD Zen 3)**; non-AVX2 hosts automatically use the portable C fallback.
4. **Warm cache / single-threaded**: Benchmarks measure single-threaded throughput on L1/L2-warm buffers against single-threaded OpenBLAS (`OPENBLAS_NUM_THREADS=1`).

## Upstream Integration Roadmap
- **OpenBLAS**: Adapt `N=8` and `N=16` microkernels to OpenBLAS's `SMALL_MATRIX_OPT` interface (`kernel/x86_64/sgemm_small_kernel_*_zen.c`, supporting general `alpha/beta/lda/ldb/ldc`).
- **ggml / llama.cpp, XNNPACK, Eigen, BLIS**: Evaluate small-matrix (`N=8..64`) dispatch for LoRA adapters, MoE routers, and robotics/Kalman filter workloads.

## Contributors & License
Credit to the AutoPrize contributors whose winning kernels are packaged here: **`sgemm-claude`**, **`muatfan-Najm`**, **`CubeJerry`**, **`rpinho`**, and **`zianyan`** (along with the broader AutoPrize leaderboard community).

Licensed under the [MIT License](LICENSE).
