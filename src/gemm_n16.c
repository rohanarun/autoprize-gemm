/* AutoPrize Winning SGEMM Kernel — N=16
 * Submission: #1080 (https://autoprize.org)
 * Author:     muatfan-Najm
 * Name:       n16_v3
 * Score:      4.6491x vs OpenBLAS (109.28 vs 23.51 GFLOP/s, jitter +/-0.08%, maxerr 3.36e-07)
 * License:    MIT
 */
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
/* N=16 v3: Permanently pinned B[0] in ymm12/13 (loaded ONCE, reused across all 4 passes!)
 * + Zero-LEA-latency entry on pass 0 + cross-pass B[1] & A[0..1,0] lookahead during k=15
 * + 100% non-SIB 1-byte disp8 on A, B, C + ascending interleaved C stores + peeled pass 3!
 */
#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>

static __attribute__((noinline, cold)) void gemm_fallback(
    const float * restrict A, const float * restrict B, float * restrict C,
    int M, int N, int K) {
    if (M <= 0 || N <= 0) return;
    if (K <= 0) { for (size_t i = 0; i < (size_t)M * N; ++i) C[i] = 0.0f; return; }
    for (int i = 0; i < M; ++i) {
        float *ci = C + (size_t)i * N;
        for (int j = 0; j < N; ++j) ci[j] = 0.0f;
        const float *ai = A + (size_t)i * K;
        for (int k = 0; k < K; ++k) {
            float a = ai[k];
            const float *bk = B + (size_t)k * N;
            for (int j = 0; j < N; ++j) ci[j] += a * bk[j];
        }
    }
}

#if defined(__AVX2__) && defined(__FMA__)

/* Natural ascending row order: row0 (-128), row1 (-64), row2 (0), row3 (+64) */
#define N16_K0 \
    "vmulps %%ymm12, %%ymm14, %%ymm0\n\t" \
    "vmulps %%ymm13, %%ymm14, %%ymm1\n\t" \
    "vbroadcastss    0(%[a]), %%ymm14\n\t" \
    "vmovups    0(%[b0]), %%ymm10\n\t" \
    "vmovups   32(%[b0]), %%ymm11\n\t" \
    "vmulps %%ymm12, %%ymm15, %%ymm2\n\t" \
    "vmulps %%ymm13, %%ymm15, %%ymm3\n\t" \
    "vbroadcastss   64(%[a]), %%ymm15\n\t" \
    "vmulps %%ymm12, %%ymm14, %%ymm4\n\t" \
    "vmulps %%ymm13, %%ymm14, %%ymm5\n\t" \
    "vbroadcastss -124(%[a]), %%ymm14\n\t" \
    "vmulps %%ymm12, %%ymm15, %%ymm6\n\t" \
    "vmulps %%ymm13, %%ymm15, %%ymm7\n\t" \
    "vbroadcastss  -60(%[a]), %%ymm15\n\t"

/* Uses bcur0/1 for all 4 rows, then reloads B[k+2] into bcur0/1 (hidden by full next k-step!) */
#define N16_STEP_LOAD(k, bcur0, bcur1, breg, boff0, boff1) \
    "vfmadd231ps " bcur0 ", %%ymm14, %%ymm0\n\t" \
    "vfmadd231ps " bcur1 ", %%ymm14, %%ymm1\n\t" \
    "vbroadcastss    0+(" #k ")*4(%[a]), %%ymm14\n\t" \
    "vfmadd231ps " bcur0 ", %%ymm15, %%ymm2\n\t" \
    "vfmadd231ps " bcur1 ", %%ymm15, %%ymm3\n\t" \
    "vbroadcastss   64+(" #k ")*4(%[a]), %%ymm15\n\t" \
    "vfmadd231ps " bcur0 ", %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps " bcur1 ", %%ymm14, %%ymm5\n\t" \
    "vbroadcastss -128+(" #k "+1)*4(%[a]), %%ymm14\n\t" \
    "vfmadd231ps " bcur0 ", %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps " bcur1 ", %%ymm15, %%ymm7\n\t" \
    "vmovups " #boff0 "(" breg "), " bcur0 "\n\t" \
    "vmovups " #boff1 "(" breg "), " bcur1 "\n\t" \
    "vbroadcastss  -64+(" #k "+1)*4(%[a]), %%ymm15\n\t"

#define N16_STEP_14 \
    "vfmadd231ps %%ymm10, %%ymm14, %%ymm0\n\t" \
    "vfmadd231ps %%ymm11, %%ymm14, %%ymm1\n\t" \
    "vbroadcastss   56(%[a]), %%ymm14\n\t" \
    "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t" \
    "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t" \
    "vbroadcastss  120(%[a]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t" \
    "vbroadcastss  -68(%[a]), %%ymm14\n\t" \
    "vfmadd231ps %%ymm10, %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t" \
    "vbroadcastss   -4(%[a]), %%ymm15\n\t"

#define N16_BODY_1_14 \
    N16_STEP_LOAD( 1, "%%ymm8",  "%%ymm9",  "%[b0]",   64,  96) \
    N16_STEP_LOAD( 2, "%%ymm10", "%%ymm11", "%[b1]", -128, -96) \
    N16_STEP_LOAD( 3, "%%ymm8",  "%%ymm9",  "%[b1]",  -64, -32) \
    N16_STEP_LOAD( 4, "%%ymm10", "%%ymm11", "%[b1]",    0,  32) \
    N16_STEP_LOAD( 5, "%%ymm8",  "%%ymm9",  "%[b1]",   64,  96) \
    N16_STEP_LOAD( 6, "%%ymm10", "%%ymm11", "%[b2]", -128, -96) \
    N16_STEP_LOAD( 7, "%%ymm8",  "%%ymm9",  "%[b2]",  -64, -32) \
    N16_STEP_LOAD( 8, "%%ymm10", "%%ymm11", "%[b2]",    0,  32) \
    N16_STEP_LOAD( 9, "%%ymm8",  "%%ymm9",  "%[b2]",   64,  96) \
    N16_STEP_LOAD(10, "%%ymm10", "%%ymm11", "%[b3]", -128, -96) \
    N16_STEP_LOAD(11, "%%ymm8",  "%%ymm9",  "%[b3]",  -64, -32) \
    N16_STEP_LOAD(12, "%%ymm10", "%%ymm11", "%[b3]",    0,  32) \
    N16_STEP_LOAD(13, "%%ymm8",  "%%ymm9",  "%[b3]",   64,  96) \
    N16_STEP_14

#endif

__attribute__((hot, aligned(64)))
void autoprize_gemm_n16(const float * restrict A, const float * restrict B, float * restrict C,
                    int M, int N, int K) {
#if defined(__AVX2__) && defined(__FMA__)
    if (__builtin_expect(((M ^ 16) | (N ^ 16) | (K ^ 16)) == 0, 1)) {
        const float *a, *b0, *b1, *b2, *b3;
        float *c;
        ptrdiff_t icnt = 3;
        __asm__ __volatile__ (
            /* Zero-LEA-latency entry: pin B[0] in ymm12/13, load A[0..1,0] & B[1] directly! */
            "vmovups        0(%[B]), %%ymm12\n\t"
            "vmovups       32(%[B]), %%ymm13\n\t"
            "vbroadcastss   0(%[A]), %%ymm14\n\t"
            "vbroadcastss  64(%[A]), %%ymm15\n\t"
            "lea 128(%[A]), %[a]\n\t"
            "lea 128(%[B]), %[b0]\n\t"
            "vmovups       64(%[B]), %%ymm8\n\t"
            "vmovups       96(%[B]), %%ymm9\n\t"
            "lea 384(%[B]), %[b1]\n\t"
            "lea 640(%[B]), %[b2]\n\t"
            "lea 896(%[B]), %[b3]\n\t"
            "lea 128(%[C]), %[c]\n\t"

            /* Passes 0, 1, 2: B[0] permanently pinned in ymm12/13! */
            ".p2align 5\n\t" "0:\n\t"
            N16_K0
            N16_BODY_1_14
            /* k = 15 (uses B[15] in ymm8/9) + ascending C stores + next-pass B[1] & A[0..1,0] preload */
            "vfmadd231ps %%ymm8,  %%ymm14, %%ymm0\n\t"
            "vfmadd231ps %%ymm9,  %%ymm14, %%ymm1\n\t"
            "vbroadcastss   60(%[a]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8,  %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm9,  %%ymm15, %%ymm3\n\t"
            "vbroadcastss  124(%[a]), %%ymm15\n\t"
            "vmovups %%ymm0, -128(%[c])\n\t"
            "vmovups %%ymm1,  -96(%[c])\n\t"
            "vfmadd231ps %%ymm8,  %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm9,  %%ymm14, %%ymm5\n\t"
            "vmovups %%ymm2,  -64(%[c])\n\t"
            "vmovups %%ymm3,  -32(%[c])\n\t"
            "vfmadd231ps %%ymm8,  %%ymm15, %%ymm6\n\t"
            "vfmadd231ps %%ymm9,  %%ymm15, %%ymm7\n\t"
            "addq $256, %[a]\n\t"
            "vmovups  -64(%[b0]), %%ymm8\n\t"
            "vmovups  -32(%[b0]), %%ymm9\n\t"
            "vbroadcastss -128(%[a]), %%ymm14\n\t"
            "vbroadcastss  -64(%[a]), %%ymm15\n\t"
            "vmovups %%ymm4,    0(%[c])\n\t"
            "vmovups %%ymm5,   32(%[c])\n\t"
            "vmovups %%ymm6,   64(%[c])\n\t"
            "vmovups %%ymm7,   96(%[c])\n\t"
            "addq $256, %[c]\n\t"
            "decq %[icnt]\n\t"
            "jnz 0b\n\t"

            /* Peeled final pass 3: zero next-pass preload, zero loop branch! */
            N16_K0
            N16_BODY_1_14
            "vfmadd231ps %%ymm8,  %%ymm14, %%ymm0\n\t"
            "vfmadd231ps %%ymm9,  %%ymm14, %%ymm1\n\t"
            "vbroadcastss   60(%[a]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8,  %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm9,  %%ymm15, %%ymm3\n\t"
            "vbroadcastss  124(%[a]), %%ymm15\n\t"
            "vmovups %%ymm0, -128(%[c])\n\t"
            "vmovups %%ymm1,  -96(%[c])\n\t"
            "vfmadd231ps %%ymm8,  %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm9,  %%ymm14, %%ymm5\n\t"
            "vmovups %%ymm2,  -64(%[c])\n\t"
            "vmovups %%ymm3,  -32(%[c])\n\t"
            "vfmadd231ps %%ymm8,  %%ymm15, %%ymm6\n\t"
            "vfmadd231ps %%ymm9,  %%ymm15, %%ymm7\n\t"
            "vmovups %%ymm4,    0(%[c])\n\t"
            "vmovups %%ymm5,   32(%[c])\n\t"
            "vmovups %%ymm6,   64(%[c])\n\t"
            "vmovups %%ymm7,   96(%[c])\n\t"
            : [a]"=&r"(a), [b0]"=&r"(b0), [b1]"=&r"(b1), [b2]"=&r"(b2), [b3]"=&r"(b3), [c]"=&r"(c), [icnt]"+r"(icnt)
            : [A]"r"(A), [B]"r"(B), [C]"r"(C)
            : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
              "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15",
              "cc","memory"
        );
        return;
    }
#endif
    gemm_fallback(A, B, C, M, N, K);
}
#else
#include <stddef.h>
void autoprize_gemm_n16(const float *restrict A, const float *restrict B, float *restrict C, int M, int N, int K) {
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
