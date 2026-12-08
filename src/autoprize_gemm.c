#include "autoprize_gemm.h"
#include <stddef.h>

static void autoprize_fallback_sgemm(
    const float *restrict A, const float *restrict B, float *restrict C,
    int M, int N, int K) {
    for (int i = 0; i < M; ++i) {
        float *ci = C + (size_t)i * (size_t)N;
        for (int j = 0; j < N; ++j) ci[j] = 0.0f;
        const float *ai = A + (size_t)i * (size_t)K;
        for (int k = 0; k < K; ++k) {
            float a = ai[k];
            const float *bk = B + (size_t)k * (size_t)N;
            for (int j = 0; j < N; ++j) ci[j] += a * bk[j];
        }
    }
}

void autoprize_sgemm(const float *A, const float *B, float *C, int M, int N, int K) {
    if (M == N && N == K) {
        switch (N) {
            case 8:   autoprize_gemm_n8  (A, B, C, M, N, K); return;
            case 16:  autoprize_gemm_n16 (A, B, C, M, N, K); return;
            case 32:  autoprize_gemm_n32 (A, B, C, M, N, K); return;
            case 64:  autoprize_gemm_n64 (A, B, C, M, N, K); return;
            case 128: autoprize_gemm_n128(A, B, C, M, N, K); return;
            case 256: autoprize_gemm_n256(A, B, C, M, N, K); return;
            case 512: autoprize_gemm_n512(A, B, C, M, N, K); return;
            default:  break;
        }
    }
    autoprize_fallback_sgemm(A, B, C, M, N, K);
}
