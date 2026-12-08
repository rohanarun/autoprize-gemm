#define _POSIX_C_SOURCE 200112L
#include "autoprize_gemm.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#ifdef USE_OPENBLAS
#include <cblas.h>
#endif

static double now_cpu(void) {
    struct timespec ts;
#if defined(CLOCK_PROCESS_CPUTIME_ID)
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
#else
    clock_gettime(CLOCK_MONOTONIC, &ts);
#endif
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

static float *alloc64(size_t n) {
    void *p = NULL;
    if (posix_memalign(&p, 64, n * sizeof(float)) != 0 || !p) {
        fprintf(stderr, "allocation failed\n");
        exit(1);
    }
    return (float *)p;
}

static void fill_rand(float *x, size_t n, uint64_t *state) {
    for (size_t i = 0; i < n; ++i) {
        *state = *state * 6364136223846793005ULL + 1442695040888963407ULL;
        uint32_t v = (uint32_t)(*state >> 33);
        x[i] = ((float)v / (float)0x40000000U) - 1.0f;
    }
}

static int reps_for(int n) {
    switch (n) {
        case 8:   return 1000000;
        case 16:  return 200000;
        case 32:  return 40000;
        case 64:  return 6000;
        case 128: return 800;
        case 256: return 100;
        case 512: return 15;
        default:  return 100;
    }
}

static double max_err_fp64(const float *A, const float *B, const float *C, int N) {
    double maxe = 0.0;
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            double acc = 0.0;
            for (int k = 0; k < N; ++k) {
                acc += (double)A[(size_t)i * N + k] * (double)B[(size_t)k * N + j];
            }
            double e = fabs((double)C[(size_t)i * N + j] - acc);
            if (e > maxe) maxe = e;
        }
    }
    return maxe;
}

int main(void) {
    const int sizes[] = {8, 16, 32, 64, 128, 256, 512};
    const int nsizes = (int)(sizeof(sizes) / sizeof(sizes[0]));
    const int BLOCKS = 15;

    printf("AutoPrize SGEMM Benchmark (CLOCK_PROCESS_CPUTIME_ID, 64B-aligned, median-of-%d)\n", BLOCKS);
#ifdef USE_OPENBLAS
    printf("%-5s  %10s  %10s  %8s  %8s  %10s\n", "N", "AutoPrize", "OpenBLAS", "Speedup", "Jitter", "MaxErr");
#else
    printf("%-5s  %10s  %8s  %10s\n", "N", "GFLOP/s", "Jitter", "MaxErr");
#endif

    for (int si = 0; si < nsizes; ++si) {
        int N = sizes[si];
        size_t nn = (size_t)N * (size_t)N;
        float *A = alloc64(nn), *B = alloc64(nn), *C = alloc64(nn);
        uint64_t rng = 0x123456789ABCDEF0ULL ^ (uint64_t)N;
        fill_rand(A, nn, &rng);
        fill_rand(B, nn, &rng);

        autoprize_sgemm(A, B, C, N, N, N);
        double err = max_err_fp64(A, B, C, N);
        if (err > 5e-3) {
            fprintf(stderr, "FAIL N=%d maxerr=%.3e\n", N, err);
            return 1;
        }

        int reps = reps_for(N);
        /* 50ms warmup */
        double w0 = now_cpu();
        while (now_cpu() - w0 < 0.05) {
            autoprize_sgemm(A, B, C, N, N, N);
        }

        double times[15];
        for (int b = 0; b < BLOCKS; ++b) {
            double t0 = now_cpu();
            for (int r = 0; r < reps; ++r) {
                autoprize_sgemm(A, B, C, N, N, N);
            }
            times[b] = now_cpu() - t0;
        }
        qsort(times, BLOCKS, sizeof(double), cmp_double);
        double med = times[BLOCKS / 2];
        double iqr = times[11] - times[3];
        double jitter = (med > 0.0) ? (iqr / (2.0 * med) * 100.0) : 0.0;
        double flops = 2.0 * (double)N * (double)N * (double)N * (double)reps;
        double gflops = flops / (med * 1e9);

#ifdef USE_OPENBLAS
        double btimes[15];
        for (int b = 0; b < BLOCKS; ++b) {
            double t0 = now_cpu();
            for (int r = 0; r < reps; ++r) {
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                            N, N, N, 1.0f, A, N, B, N, 0.0f, C, N);
            }
            btimes[b] = now_cpu() - t0;
        }
        qsort(btimes, BLOCKS, sizeof(double), cmp_double);
        double bgflops = flops / (btimes[BLOCKS / 2] * 1e9);
        printf("%-5d  %8.2f GF  %8.2f GF  %7.2fx  +/-%4.2f%%  %10.2e\n",
               N, gflops, bgflops, gflops / bgflops, jitter, err);
#else
        printf("%-5d  %8.2f GF  +/-%4.2f%%  %10.2e\n", N, gflops, jitter, err);
#endif
        free(A); free(B); free(C);
    }
    return 0;
}
