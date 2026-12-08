/* AutoPrize Winning SGEMM Kernel — N=64
 * Submission: #1161 (https://autoprize.org)
 * Author:     rpinho
 * Name:       n64_2x32_3s1p_u2_opt
 * Score:      2.1164x vs OpenBLAS (123.38 vs 58.30 GFLOP/s, jitter +/-0.05%, maxerr 2.80e-06)
 * License:    MIT
 */
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif
#include <stddef.h>
#include <stdint.h>

static __attribute__((noinline, cold)) void gemm_fallback(
    const float * restrict A, const float * restrict B, float * restrict C,
    int M, int N, int K) {
    if (M <= 0 || N <= 0) return;
    if (K <= 0) { for (size_t i = 0; i < (size_t)M * (size_t)N; ++i) C[i] = 0.0f; return; }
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

#if defined(__AVX2__) && defined(__FMA__)

/*
 * N=64 Zero-Pack 2x32 3S+1P (38S + 13P) — micro-tuned to flip #1 past 123.369:
 *   - 2x-unrolled gc loop (6 iters of 2x(3S+1P)) halving inner branches & A-pointer adds!
 *   - Always-inlined run_panel64_3s1p_u2 (eliminates 2x call/ret + callee-saved push/pop!)
 *   - Compute both panels' neg_eta (Ne64[2][32]) upfront in a SINGLE pass over B[0..25] (halves B cache-line reads!)
 */
static float Xi64[64] __attribute__((aligned(64)));
static float Ne64[2][32] __attribute__((aligned(64)));

static inline __attribute__((always_inline)) void compute_xi_64_13p(const float * restrict A) {
    for (int i = 0; i < 64; i += 4) {
        const float *r0 = A + (size_t)i * 64;
        const float *r1 = r0 + 64, *r2 = r1 + 64, *r3 = r2 + 64;
        __m256 a0 = _mm256_loadu_ps(r0 +  0), a1 = _mm256_loadu_ps(r1 +  0);
        __m256 a2 = _mm256_loadu_ps(r2 +  0), a3 = _mm256_loadu_ps(r3 +  0);
        __m256 p01 = _mm256_mul_ps(_mm256_shuffle_ps(a0, a1, 0x88), _mm256_shuffle_ps(a0, a1, 0xDD));
        __m256 p23 = _mm256_mul_ps(_mm256_shuffle_ps(a2, a3, 0x88), _mm256_shuffle_ps(a2, a3, 0xDD));

        a0 = _mm256_loadu_ps(r0 +  8); a1 = _mm256_loadu_ps(r1 +  8);
        a2 = _mm256_loadu_ps(r2 +  8); a3 = _mm256_loadu_ps(r3 +  8);
        p01 = _mm256_fmadd_ps(_mm256_shuffle_ps(a0, a1, 0x88), _mm256_shuffle_ps(a0, a1, 0xDD), p01);
        p23 = _mm256_fmadd_ps(_mm256_shuffle_ps(a2, a3, 0x88), _mm256_shuffle_ps(a2, a3, 0xDD), p23);

        a0 = _mm256_loadu_ps(r0 + 16); a1 = _mm256_loadu_ps(r1 + 16);
        a2 = _mm256_loadu_ps(r2 + 16); a3 = _mm256_loadu_ps(r3 + 16);
        p01 = _mm256_fmadd_ps(_mm256_shuffle_ps(a0, a1, 0x88), _mm256_shuffle_ps(a0, a1, 0xDD), p01);
        p23 = _mm256_fmadd_ps(_mm256_shuffle_ps(a2, a3, 0x88), _mm256_shuffle_ps(a2, a3, 0xDD), p23);

        __m128 s01 = _mm_add_ps(_mm256_castps256_ps128(p01), _mm256_extractf128_ps(p01, 1));
        __m128 s23 = _mm_add_ps(_mm256_castps256_ps128(p23), _mm256_extractf128_ps(p23, 1));
        __m128 main4 = _mm_add_ps(_mm_shuffle_ps(s01, s23, 0x88), _mm_shuffle_ps(s01, s23, 0xDD));

        __m128 t01 = _mm_castpd_ps(_mm_loadl_pd(_mm_setzero_pd(), (const double *)(r0 + 24)));
        t01 = _mm_castpd_ps(_mm_loadh_pd(_mm_castps_pd(t01), (const double *)(r1 + 24)));
        __m128 t23 = _mm_castpd_ps(_mm_loadl_pd(_mm_setzero_pd(), (const double *)(r2 + 24)));
        t23 = _mm_castpd_ps(_mm_loadh_pd(_mm_castps_pd(t23), (const double *)(r3 + 24)));
        __m128 res = _mm_fmadd_ps(_mm_shuffle_ps(t01, t23, 0x88), _mm_shuffle_ps(t01, t23, 0xDD), main4);
        _mm_store_ps(Xi64 + i, res);
    }
}

static inline __attribute__((always_inline)) void compute_neg_eta_64_both(const float * restrict B) {
    __m256 e0 = _mm256_setzero_ps(), e1 = e0, e2 = e0, e3 = e0;
    __m256 e4 = e0, e5 = e0, e6 = e0, e7 = e0;
    #pragma GCC unroll 1
    for (int p = 0; p < 13; ++p) {
        const float *r0 = B + (size_t)(2 * p + 0) * 64;
        const float *r1 = r0 + 64;
        e0 = _mm256_fnmadd_ps(_mm256_loadu_ps(r0 +  0), _mm256_loadu_ps(r1 +  0), e0);
        e1 = _mm256_fnmadd_ps(_mm256_loadu_ps(r0 +  8), _mm256_loadu_ps(r1 +  8), e1);
        e2 = _mm256_fnmadd_ps(_mm256_loadu_ps(r0 + 16), _mm256_loadu_ps(r1 + 16), e2);
        e3 = _mm256_fnmadd_ps(_mm256_loadu_ps(r0 + 24), _mm256_loadu_ps(r1 + 24), e3);
        e4 = _mm256_fnmadd_ps(_mm256_loadu_ps(r0 + 32), _mm256_loadu_ps(r1 + 32), e4);
        e5 = _mm256_fnmadd_ps(_mm256_loadu_ps(r0 + 40), _mm256_loadu_ps(r1 + 40), e5);
        e6 = _mm256_fnmadd_ps(_mm256_loadu_ps(r0 + 48), _mm256_loadu_ps(r1 + 48), e6);
        e7 = _mm256_fnmadd_ps(_mm256_loadu_ps(r0 + 56), _mm256_loadu_ps(r1 + 56), e7);
    }
    _mm256_store_ps(Ne64[0] +  0, e0); _mm256_store_ps(Ne64[0] +  8, e1);
    _mm256_store_ps(Ne64[0] + 16, e2); _mm256_store_ps(Ne64[0] + 24, e3);
    _mm256_store_ps(Ne64[1] +  0, e4); _mm256_store_ps(Ne64[1] +  8, e5);
    _mm256_store_ps(Ne64[1] + 16, e6); _mm256_store_ps(Ne64[1] + 24, e7);
}

#define STD_S_ZP(NEXT_A0, NEXT_A1) \
    "vmovups  0(%[bs]), %%ymm12\n\t" "vmovups 32(%[bs]), %%ymm13\n\t" \
    "vfmadd231ps %%ymm12, %%ymm8, %%ymm0\n\t" "vfmadd231ps %%ymm13, %%ymm8, %%ymm1\n\t" \
    "vmovups 64(%[bs]), %%ymm14\n\t" "vmovups 96(%[bs]), %%ymm15\n\t" \
    "addq $256, %[bs]\n\t" \
    "vfmadd231ps %%ymm12, %%ymm9, %%ymm4\n\t" "vfmadd231ps %%ymm13, %%ymm9, %%ymm5\n\t" \
    "vfmadd231ps %%ymm14, %%ymm8, %%ymm2\n\t" "vfmadd231ps %%ymm15, %%ymm8, %%ymm3\n\t" \
    NEXT_A0 \
    "vfmadd231ps %%ymm14, %%ymm9, %%ymm6\n\t" "vfmadd231ps %%ymm15, %%ymm9, %%ymm7\n\t" \
    NEXT_A1

#define WINO_P_ZP(PRELOAD_S) \
    "vmovups  0(%[bp0]), %%ymm12\n\t" "vmovups  0(%[bp1]), %%ymm13\n\t" \
    "vaddps %%ymm13, %%ymm8,  %%ymm14\n\t" "vaddps %%ymm12, %%ymm10, %%ymm15\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%ymm0\n\t" \
    "vaddps %%ymm13, %%ymm9,  %%ymm14\n\t" "vaddps %%ymm12, %%ymm11, %%ymm15\n\t" \
    "vmovups 32(%[bp0]), %%ymm12\n\t" "vmovups 32(%[bp1]), %%ymm13\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%ymm4\n\t" \
    "vaddps %%ymm13, %%ymm8,  %%ymm14\n\t" "vaddps %%ymm12, %%ymm10, %%ymm15\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%ymm1\n\t" \
    "vaddps %%ymm13, %%ymm9,  %%ymm14\n\t" "vaddps %%ymm12, %%ymm11, %%ymm15\n\t" \
    "vmovups 64(%[bp0]), %%ymm12\n\t" "vmovups 64(%[bp1]), %%ymm13\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%ymm5\n\t" \
    "vaddps %%ymm13, %%ymm8,  %%ymm14\n\t" "vaddps %%ymm12, %%ymm10, %%ymm15\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%ymm2\n\t" \
    "vaddps %%ymm13, %%ymm9,  %%ymm14\n\t" "vaddps %%ymm12, %%ymm11, %%ymm15\n\t" \
    "vmovups 96(%[bp0]), %%ymm12\n\t" "vmovups 96(%[bp1]), %%ymm13\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%ymm6\n\t" \
    "vaddps %%ymm13, %%ymm8,  %%ymm14\n\t" "vaddps %%ymm12, %%ymm10, %%ymm15\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%ymm3\n\t" \
    "vaddps %%ymm13, %%ymm9,  %%ymm14\n\t" "vaddps %%ymm12, %%ymm11, %%ymm15\n\t" \
    PRELOAD_S \
    "vfmadd231ps %%ymm15, %%ymm14, %%ymm7\n\t"

#define WINO_P_ZP_LAST \
    "vmovups  0(%[bp0]), %%ymm12\n\t" "vmovups  0(%[bp1]), %%ymm13\n\t" \
    "vaddps %%ymm13, %%ymm8,  %%ymm14\n\t" "vaddps %%ymm12, %%ymm10, %%ymm15\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%ymm0\n\t" \
    "vaddps %%ymm13, %%ymm9,  %%ymm14\n\t" "vaddps %%ymm12, %%ymm11, %%ymm15\n\t" \
    "vmovups 32(%[bp0]), %%ymm12\n\t" "vmovups 32(%[bp1]), %%ymm13\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%ymm4\n\t" \
    "vmovups %%ymm0,   0(%[cp])\n\t" \
    "vaddps %%ymm13, %%ymm8,  %%ymm14\n\t" "vaddps %%ymm12, %%ymm10, %%ymm15\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%ymm1\n\t" \
    "vaddps %%ymm13, %%ymm9,  %%ymm14\n\t" "vaddps %%ymm12, %%ymm11, %%ymm15\n\t" \
    "vmovups 64(%[bp0]), %%ymm12\n\t" "vmovups 64(%[bp1]), %%ymm13\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%ymm5\n\t" \
    "vmovups %%ymm4, 256(%[cp])\n\t" \
    "vmovups %%ymm1,  32(%[cp])\n\t" \
    "vaddps %%ymm13, %%ymm8,  %%ymm14\n\t" "vaddps %%ymm12, %%ymm10, %%ymm15\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%ymm2\n\t" \
    "vaddps %%ymm13, %%ymm9,  %%ymm14\n\t" "vaddps %%ymm12, %%ymm11, %%ymm15\n\t" \
    "vmovups 96(%[bp0]), %%ymm12\n\t" "vmovups 96(%[bp1]), %%ymm13\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%ymm6\n\t" \
    "vmovups %%ymm5, 288(%[cp])\n\t" \
    "vmovups %%ymm2,  64(%[cp])\n\t" \
    "vaddps %%ymm13, %%ymm8,  %%ymm14\n\t" "vaddps %%ymm12, %%ymm10, %%ymm15\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%ymm3\n\t" \
    "vaddps %%ymm13, %%ymm9,  %%ymm14\n\t" "vaddps %%ymm12, %%ymm11, %%ymm15\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%ymm7\n\t" \
    "vmovups %%ymm6, 320(%[cp])\n\t" \
    "vmovups %%ymm3,  96(%[cp])\n\t" \
    "vmovups %%ymm7, 352(%[cp])\n\t"

static __attribute__((noinline)) void run_panel64_3s1p_u2(
    const float * restrict A, const float * restrict Bcol, float * restrict Ccol, const float * restrict ne) {
    const float *ap0 = A, *ap1 = A + 64;
    const float *as0 = A + 26, *as1 = A + 90;
    const float *bp0 = Bcol, *bp1 = Bcol + 64, *bs = Bcol + 26 * 64;
    const float *xp = Xi64;
    float *cp = Ccol;
    int ic = 32, gc;
    __asm__ __volatile__(
        ".p2align 5\n\t" "1:\n\t"
        "vmovaps  0(%[ne]), %%ymm12\n\t" "vmovaps 32(%[ne]), %%ymm13\n\t"
        "vbroadcastss 0(%[xp]), %%ymm10\n\t" "vbroadcastss 4(%[xp]), %%ymm11\n\t"
        "vsubps %%ymm10, %%ymm12, %%ymm0\n\t" "vsubps %%ymm10, %%ymm13, %%ymm1\n\t"
        "vmovaps 64(%[ne]), %%ymm14\n\t" "vmovaps 96(%[ne]), %%ymm15\n\t"
        "vsubps %%ymm11, %%ymm12, %%ymm4\n\t" "vsubps %%ymm11, %%ymm13, %%ymm5\n\t"
        "vsubps %%ymm10, %%ymm14, %%ymm2\n\t" "vsubps %%ymm10, %%ymm15, %%ymm3\n\t"
        "vbroadcastss 0(%[as0]), %%ymm8\n\t"  "vbroadcastss 0(%[as1]), %%ymm9\n\t"
        "vsubps %%ymm11, %%ymm14, %%ymm6\n\t" "vsubps %%ymm11, %%ymm15, %%ymm7\n\t"

        "movl $6, %[gc]\n\t"
        ".p2align 5\n\t" "2:\n\t"
        STD_S_ZP("vbroadcastss  4(%[as0]), %%ymm8\n\t", "vbroadcastss  4(%[as1]), %%ymm9\n\t")
        STD_S_ZP("vbroadcastss  8(%[as0]), %%ymm8\n\t", "vbroadcastss  8(%[as1]), %%ymm9\n\t")
        STD_S_ZP(
            "vbroadcastss  0(%[ap0]), %%ymm8\n\t" "vbroadcastss  4(%[ap0]), %%ymm10\n\t",
            "vbroadcastss  0(%[ap1]), %%ymm9\n\t" "vbroadcastss  4(%[ap1]), %%ymm11\n\t"
        )
        WINO_P_ZP(
            "vbroadcastss 12(%[as0]), %%ymm8\n\t" "vbroadcastss 12(%[as1]), %%ymm9\n\t"
            "addq $512, %[bp0]\n\t" "addq $512, %[bp1]\n\t"
        )
        STD_S_ZP("vbroadcastss 16(%[as0]), %%ymm8\n\t", "vbroadcastss 16(%[as1]), %%ymm9\n\t")
        STD_S_ZP("vbroadcastss 20(%[as0]), %%ymm8\n\t", "vbroadcastss 20(%[as1]), %%ymm9\n\t")
        STD_S_ZP(
            "vbroadcastss  8(%[ap0]), %%ymm8\n\t" "vbroadcastss 12(%[ap0]), %%ymm10\n\t"
            "addq $24, %[as0]\n\t" "addq $24, %[as1]\n\t",
            "vbroadcastss  8(%[ap1]), %%ymm9\n\t" "vbroadcastss 12(%[ap1]), %%ymm11\n\t"
            "addq $16, %[ap0]\n\t" "addq $16, %[ap1]\n\t"
        )
        WINO_P_ZP(
            "vbroadcastss  0(%[as0]), %%ymm8\n\t" "vbroadcastss  0(%[as1]), %%ymm9\n\t"
            "addq $512, %[bp0]\n\t" "addq $512, %[bp1]\n\t"
        )
        "decl %[gc]\n\t" "jnz 2b\n\t"

        STD_S_ZP("vbroadcastss 4(%[as0]), %%ymm8\n\t", "vbroadcastss 4(%[as1]), %%ymm9\n\t")
        STD_S_ZP(
            "vbroadcastss 0(%[ap0]), %%ymm8\n\t" "vbroadcastss 4(%[ap0]), %%ymm10\n\t",
            "vbroadcastss 0(%[ap1]), %%ymm9\n\t" "vbroadcastss 4(%[ap1]), %%ymm11\n\t"
        )
        WINO_P_ZP_LAST

        "subq $9728, %[bs]\n\t"
        "subq $6144, %[bp0]\n\t" "subq $6144, %[bp1]\n\t"
        "addq $416, %[ap0]\n\t" "addq $416, %[ap1]\n\t"
        "addq $368, %[as0]\n\t" "addq $368, %[as1]\n\t"
        "addq $8, %[xp]\n\t"    "addq $512, %[cp]\n\t"
        "decl %[ic]\n\t" "jnz 1b\n\t"
        : [ap0]"+r"(ap0), [ap1]"+r"(ap1), [as0]"+r"(as0), [as1]"+r"(as1),
          [bp0]"+r"(bp0), [bp1]"+r"(bp1), [bs]"+r"(bs),
          [xp]"+r"(xp), [cp]"+r"(cp), [ic]"+r"(ic), [gc]"=&r"(gc)
        : [ne]"r"(ne)
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
          "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","memory","cc");
}

#endif

__attribute__((hot, aligned(64)))
void autoprize_gemm_n64(const float * restrict A, const float * restrict B, float * restrict C,
                    int M, int N, int K) {
#if defined(__AVX2__) && defined(__FMA__)
    if (__builtin_expect(((M ^ 64) | (N ^ 64) | (K ^ 64)) == 0, 1)) {
        compute_xi_64_13p(A);
        compute_neg_eta_64_both(B);
        run_panel64_3s1p_u2(A, B +  0, C +  0, Ne64[0]);
        run_panel64_3s1p_u2(A, B + 32, C + 32, Ne64[1]);
        return;
    }
#endif
    gemm_fallback(A, B, C, M, N, K);
}

#else
#include <stddef.h>
void autoprize_gemm_n64(const float *restrict A, const float *restrict B, float *restrict C, int M, int N, int K) {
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
