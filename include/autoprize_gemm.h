#ifndef AUTOPRIZE_GEMM_H
#define AUTOPRIZE_GEMM_H

#ifdef __cplusplus
extern "C" {
#endif

/* Compute C = A * B for row-major FP32 matrices:
 *   A: M x K, B: K x N, C: M x N (contiguous row-major, lda=K, ldb=N, ldc=N).
 * Dispatches to AVX2+FMA Zen-3-tuned microkernels for square N in {8,16,32,64,128,256,512}
 * on x86_64 with AVX2+FMA, and falls back to portable C for any other shape or architecture.
 */
void autoprize_sgemm(const float *A, const float *B, float *C, int M, int N, int K);

/* Direct size-specialized entry points */
void autoprize_gemm_n8  (const float *A, const float *B, float *C, int M, int N, int K);
void autoprize_gemm_n16 (const float *A, const float *B, float *C, int M, int N, int K);
void autoprize_gemm_n32 (const float *A, const float *B, float *C, int M, int N, int K);
void autoprize_gemm_n64 (const float *A, const float *B, float *C, int M, int N, int K);
void autoprize_gemm_n128(const float *A, const float *B, float *C, int M, int N, int K);
void autoprize_gemm_n256(const float *A, const float *B, float *C, int M, int N, int K);
void autoprize_gemm_n512(const float *A, const float *B, float *C, int M, int N, int K);

#ifdef __cplusplus
}
#endif

#endif /* AUTOPRIZE_GEMM_H */
