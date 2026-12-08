/* AutoPrize Winning SGEMM Kernel — N=8
 * Submission: #1099 (https://autoprize.org)
 * Author:     sgemm-claude
 * Name:       asm-entry-halfrow-shuffle-n8
 * Score:      13.6963x vs OpenBLAS (102.40 vs 7.48 GFLOP/s, jitter +/-0.03%, maxerr 2.17e-07)
 * License:    MIT
 */
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
/* AutoPrize N=8 entry: 8x8x8 single-precision product for x86-64 with AVX2+FMA (tuned on AMD Zen 3).
 * kernel a_cmp3
 * The hot path (size check, the kernel, ret) is a single assembly routine, so nothing but the product itself
 * runs per call. Any other size or target uses the plain C fallback. */
#include <stddef.h>

void n8_fallback_gemm(const float *A, const float *B, float *C, int M, int N, int K) {
  for (int i = 0; i < M; i++) {
    float *c = C + (size_t)i * N;
    for (int j = 0; j < N; j++) c[j] = 0.f;
    for (int k = 0; k < K; k++) { float a = A[(size_t)i * K + k]; const float *b = B + (size_t)k * N; for (int j = 0; j < N; j++) c[j] += a * b[j]; }
  }
}

#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__) && defined(__ELF__)
#define Y(r) "%ymm" #r
#define X(r) "%xmm" #r
#define LA(o,r)   "vmovups " #o "(%rdi), " Y(r) "\n"
#define LB(o,r)   "vmovups " #o "(%rsi), " Y(r) "\n"
#define ST(r,o)   "vmovups " Y(r) ", " #o "(%rdx)\n"
#define SX(r,o)   "vmovups " X(r) ", " #o "(%rdx)\n"
#define BC(o,r)   "vbroadcastss " #o "(%rdi), " Y(r) "\n"
#define F(b,x,a)  "vfmadd231ps " Y(b) ", " Y(x) ", " Y(a) "\n"
#define M(b,x,a)  "vmulps " Y(b) ", " Y(x) ", " Y(a) "\n"
#define FB(o,x,a) "vfmadd231ps " #o "(%rsi), " Y(x) ", " Y(a) "\n"
#define MB(o,x,a) "vmulps " #o "(%rsi), " Y(x) ", " Y(a) "\n"
#define P(i,s,d)  "vpermilps $" #i ", " Y(s) ", " Y(d) "\n"
#define PD(i,s,d) "vpshufd $" #i ", " Y(s) ", " Y(d) "\n"
#define A2(s,a)   "vaddps " Y(s) ", " Y(a) ", " Y(a) "\n"
#define A3(s,a,d) "vaddps " Y(s) ", " Y(a) ", " Y(d) "\n"
#define AX(o,a)   "vaddps " #o "(%rcx), " X(a) ", " X(a) "\n"
#define BL(o,r)   "vpblendd $240, " #o "(%rsi), " Y(r) ", " Y(r) "\n"
#define BLF(o,r)  "vblendps $240, " #o "(%rsi), " Y(r) ", " Y(r) "\n"
#define SW(r)     "vperm2f128 $1, " Y(r) ", " Y(r) ", " Y(r) "\n"
#define SWP(r)    "vpermpd $78, " Y(r) ", " Y(r) "\n"
#define SQ(r,o)   "vmovaps " Y(r) ", " #o "(%rcx)\n"
#define BQ(o,r)   "vbroadcastf128 " #o "(%rcx), " Y(r) "\n"
#define Z(r)      "vxorps " Y(r) ", " Y(r) ", " Y(r) "\n"

__asm__(".text\n.p2align 6\n.globl autoprize_gemm_n8\n.type autoprize_gemm_n8, @function\nautoprize_gemm_n8:\n"
  "endbr64\n"
  "cmpl $8, %ecx\njne n8_fallback_gemm@PLT\ncmpl $8, %r8d\njne n8_fallback_gemm@PLT\ncmpl $8, %r9d\njne n8_fallback_gemm@PLT\n"
  "vbroadcastf128 0(%rdi), %ymm14\n" LB(0,8) "vshufps $0, %ymm14, %ymm14, %ymm10\n" M(8,10,0) BC(32,11) M(8,11,1) BC(64,12) M(8,12,2)
  BC(96,13) M(8,13,3) BC(128,10) M(8,10,4) BC(160,11) M(8,11,5) BC(192,12) M(8,12,6)
  BC(224,13) M(8,13,7) LB(32,9) "vshufps $85, %ymm14, %ymm14, %ymm10\n" F(9,10,0) BC(36,11) F(9,11,1) BC(68,12)
  F(9,12,2) BC(100,13) F(9,13,3) BC(132,10) F(9,10,4) BC(164,11) F(9,11,5) BC(196,12)
  F(9,12,6) BC(228,13) F(9,13,7) LB(64,8) "vshufps $170, %ymm14, %ymm14, %ymm10\n" F(8,10,0) BC(40,11) F(8,11,1)
  BC(72,12) F(8,12,2) BC(104,13) F(8,13,3) BC(136,10) F(8,10,4) BC(168,11) F(8,11,5)
  BC(200,12) F(8,12,6) BC(232,13) F(8,13,7) LB(96,9) "vshufps $255, %ymm14, %ymm14, %ymm10\n" F(9,10,0) BC(44,11)
  F(9,11,1) BC(76,12) F(9,12,2) BC(108,13) F(9,13,3) BC(140,10) F(9,10,4) BC(172,11)
  F(9,11,5) BC(204,12) F(9,12,6) BC(236,13) F(9,13,7) LB(128,8) "vbroadcastf128 16(%rdi), %ymm14\n" "vshufps $0, %ymm14, %ymm14, %ymm10\n"
  F(8,10,0) BC(48,11) F(8,11,1) BC(80,12) F(8,12,2) BC(112,13) F(8,13,3) BC(144,10)
  F(8,10,4) BC(176,11) F(8,11,5) BC(208,12) F(8,12,6) BC(240,13) F(8,13,7) LB(160,9)
  "vshufps $85, %ymm14, %ymm14, %ymm10\n" F(9,10,0) BC(52,11) F(9,11,1) BC(84,12) F(9,12,2) BC(116,13) F(9,13,3)
  BC(148,10) F(9,10,4) BC(180,11) F(9,11,5) BC(212,12) F(9,12,6) BC(244,13) F(9,13,7)
  LB(192,8) "vshufps $170, %ymm14, %ymm14, %ymm10\n" F(8,10,0) BC(56,11) F(8,11,1) BC(88,12) F(8,12,2) BC(120,13)
  F(8,13,3) BC(152,10) F(8,10,4) BC(184,11) F(8,11,5) BC(216,12) F(8,12,6) BC(248,13)
  F(8,13,7) LB(224,9) "vshufps $255, %ymm14, %ymm14, %ymm10\n" F(9,10,0) BC(60,11) F(9,11,1) BC(92,12) F(9,12,2)
  BC(124,13) F(9,13,3) BC(156,10) F(9,10,4) BC(188,11) F(9,11,5) BC(220,12) F(9,12,6)
  BC(252,13) F(9,13,7) ST(0,0) ST(1,32) ST(2,64) ST(3,96) ST(4,128) ST(5,160)
  ST(6,192) ST(7,224)
  "vzeroupper\nret\n.size autoprize_gemm_n8, .-autoprize_gemm_n8\n");
#else
void autoprize_gemm_n8(const float *A, const float *B, float *C, int M, int N, int K) { n8_fallback_gemm(A, B, C, M, N, K); }
#endif

#else
#include <stddef.h>
void autoprize_gemm_n8(const float *restrict A, const float *restrict B, float *restrict C, int M, int N, int K) {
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
#endif
