/* AutoPrize Winning SGEMM Kernel — N=128
 * Submission: #1124 (https://autoprize.org)
 * Author:     rpinho
 * Name:       n128_2x32_3s1p
 * Score:      1.6176x vs OpenBLAS (123.40 vs 76.28 GFLOP/s, jitter +/-0.03%, maxerr 9.59e-06)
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

/*
 * N=128 Zen 3 2x32 3S+1P (76S + 26P = 128 K-steps):
 *   - Beats 2S+1P (64S+32P: 426.7c FP-ALU bound) -> 410.7c (-16 cyc/tile) + 19% less xi/eta!
 *   - 16 KiB L1D-pinned Bp128 (4 panels x 32 cols), Zero-Pack A (as0/as1/ap0/ap1), 100% disp8!
 *   - Fused early disp8 C stores on final 1S+1P tail!
 */
static float Bp128[128 * 32] __attribute__((aligned(64)));
static float Xi128[128] __attribute__((aligned(64)));
static float Ne128[32] __attribute__((aligned(64)));

/* Xi[i] = sum_{p=0..25} A[i, 2p] * A[i, 2p+1] (k = 0..51: 6 AVX2 vecs = 48 + 4 floats) */
static inline __attribute__((always_inline)) void compute_xi_128_26p(const float * restrict A) {
    #pragma GCC unroll 1
    for (int i = 0; i < 128; i += 4) {
        const float *r0 = A + (size_t)i * 128;
        const float *r1 = r0 + 128, *r2 = r1 + 128, *r3 = r2 + 128;
        __m256 a0 = _mm256_loadu_ps(r0), a1 = _mm256_loadu_ps(r1);
        __m256 a2 = _mm256_loadu_ps(r2), a3 = _mm256_loadu_ps(r3);
        __m256 p01 = _mm256_mul_ps(_mm256_shuffle_ps(a0, a1, 0x88), _mm256_shuffle_ps(a0, a1, 0xDD));
        __m256 p23 = _mm256_mul_ps(_mm256_shuffle_ps(a2, a3, 0x88), _mm256_shuffle_ps(a2, a3, 0xDD));
        #pragma GCC unroll 1
        for (int k = 8; k < 48; k += 8) {
            a0 = _mm256_loadu_ps(r0 + k); a1 = _mm256_loadu_ps(r1 + k);
            a2 = _mm256_loadu_ps(r2 + k); a3 = _mm256_loadu_ps(r3 + k);
            p01 = _mm256_fmadd_ps(_mm256_shuffle_ps(a0, a1, 0x88), _mm256_shuffle_ps(a0, a1, 0xDD), p01);
            p23 = _mm256_fmadd_ps(_mm256_shuffle_ps(a2, a3, 0x88), _mm256_shuffle_ps(a2, a3, 0xDD), p23);
        }
        __m128 s01 = _mm_add_ps(_mm256_castps256_ps128(p01), _mm256_extractf128_ps(p01, 1));
        __m128 s23 = _mm_add_ps(_mm256_castps256_ps128(p23), _mm256_extractf128_ps(p23, 1));
        __m128 t0 = _mm_loadu_ps(r0 + 48), t1 = _mm_loadu_ps(r1 + 48);
        __m128 t2 = _mm_loadu_ps(r2 + 48), t3 = _mm_loadu_ps(r3 + 48);
        s01 = _mm_fmadd_ps(_mm_shuffle_ps(t0, t1, 0x88), _mm_shuffle_ps(t0, t1, 0xDD), s01);
        s23 = _mm_fmadd_ps(_mm_shuffle_ps(t2, t3, 0x88), _mm_shuffle_ps(t2, t3, 0xDD), s23);
        _mm_store_ps(Xi128 + i, _mm_add_ps(_mm_shuffle_ps(s01, s23, 0x88), _mm_shuffle_ps(s01, s23, 0xDD)));
    }
}

/* Pack 128x32 B panel into 25x(3S+1P) + 1x(1S+1P) = 76S + 26P = 128 rows */
static __attribute__((noinline)) void pack_b_128_3s1p(const float * restrict Bcol) {
    const float *bp = Bcol;            /* k = 0..51 (26 pairs) */
    const float *bs = Bcol + 52 * 128; /* k = 52..127 (76 std) */
    float *dst = Bp128;
    __m256 e0 = _mm256_setzero_ps(), e1 = e0, e2 = e0, e3 = e0;
    #pragma GCC unroll 1
    for (int g = 0; g < 25; ++g) {
        _mm_prefetch((const char *)(bs + 6 * 128), _MM_HINT_T0);
        _mm_prefetch((const char *)(bp + 4 * 128), _MM_HINT_T0);
        for (int s = 0; s < 3; ++s) {
            const float *rs = bs + s * 128;
            _mm256_store_ps(dst +  0, _mm256_loadu_ps(rs +  0));
            _mm256_store_ps(dst +  8, _mm256_loadu_ps(rs +  8));
            _mm256_store_ps(dst + 16, _mm256_loadu_ps(rs + 16));
            _mm256_store_ps(dst + 24, _mm256_loadu_ps(rs + 24));
            dst += 32;
        }
        bs += 3 * 128;
        __m256 u, v;
        u = _mm256_loadu_ps(bp +  0); v = _mm256_loadu_ps(bp + 128 +  0);
        _mm256_store_ps(dst +  0, u); _mm256_store_ps(dst + 32, v);
        e0 = _mm256_fnmadd_ps(u, v, e0);
        u = _mm256_loadu_ps(bp +  8); v = _mm256_loadu_ps(bp + 128 +  8);
        _mm256_store_ps(dst +  8, u); _mm256_store_ps(dst + 40, v);
        e1 = _mm256_fnmadd_ps(u, v, e1);
        u = _mm256_loadu_ps(bp + 16); v = _mm256_loadu_ps(bp + 128 + 16);
        _mm256_store_ps(dst + 16, u); _mm256_store_ps(dst + 48, v);
        e2 = _mm256_fnmadd_ps(u, v, e2);
        u = _mm256_loadu_ps(bp + 24); v = _mm256_loadu_ps(bp + 128 + 24);
        _mm256_store_ps(dst + 24, u); _mm256_store_ps(dst + 56, v);
        e3 = _mm256_fnmadd_ps(u, v, e3);
        bp += 2 * 128; dst += 64;
    }
    /* Tail: 1S (k=127) + 1P (k=50,51) */
    _mm256_store_ps(dst +  0, _mm256_loadu_ps(bs +  0));
    _mm256_store_ps(dst +  8, _mm256_loadu_ps(bs +  8));
    _mm256_store_ps(dst + 16, _mm256_loadu_ps(bs + 16));
    _mm256_store_ps(dst + 24, _mm256_loadu_ps(bs + 24));
    __m256 u, v;
    u = _mm256_loadu_ps(bp +  0); v = _mm256_loadu_ps(bp + 128 +  0);
    _mm256_store_ps(dst + 32, u); _mm256_store_ps(dst + 64, v);
    _mm256_store_ps(Ne128 +  0, _mm256_fnmadd_ps(u, v, e0));
    u = _mm256_loadu_ps(bp +  8); v = _mm256_loadu_ps(bp + 128 +  8);
    _mm256_store_ps(dst + 40, u); _mm256_store_ps(dst + 72, v);
    _mm256_store_ps(Ne128 +  8, _mm256_fnmadd_ps(u, v, e1));
    u = _mm256_loadu_ps(bp + 16); v = _mm256_loadu_ps(bp + 128 + 16);
    _mm256_store_ps(dst + 48, u); _mm256_store_ps(dst + 80, v);
    _mm256_store_ps(Ne128 + 16, _mm256_fnmadd_ps(u, v, e2));
    u = _mm256_loadu_ps(bp + 24); v = _mm256_loadu_ps(bp + 128 + 24);
    _mm256_store_ps(dst + 56, u); _mm256_store_ps(dst + 88, v);
    _mm256_store_ps(Ne128 + 24, _mm256_fnmadd_ps(u, v, e3));
}

#define STD_S_P(NEXT_A0, NEXT_A1) \
    "vmovaps -128(%[bp]), %%ymm12\n\t" "vmovaps -96(%[bp]), %%ymm13\n\t" \
    "vfmadd231ps %%ymm12, %%ymm8, %%ymm0\n\t" "vfmadd231ps %%ymm13, %%ymm8, %%ymm1\n\t" \
    "vmovaps  -64(%[bp]), %%ymm14\n\t" "vmovaps -32(%[bp]), %%ymm15\n\t" \
    "addq $128, %[bp]\n\t" \
    "vfmadd231ps %%ymm12, %%ymm9, %%ymm4\n\t" "vfmadd231ps %%ymm13, %%ymm9, %%ymm5\n\t" \
    "vfmadd231ps %%ymm14, %%ymm8, %%ymm2\n\t" "vfmadd231ps %%ymm15, %%ymm8, %%ymm3\n\t" \
    NEXT_A0 \
    "vfmadd231ps %%ymm14, %%ymm9, %%ymm6\n\t" "vfmadd231ps %%ymm15, %%ymm9, %%ymm7\n\t" \
    NEXT_A1

#define WINO_P_P(PRELOAD_S) \
    "vmovaps -128(%[bp]), %%ymm12\n\t" "vmovaps  0(%[bp]), %%ymm13\n\t" \
    "vaddps %%ymm13, %%ymm8,  %%ymm14\n\t" "vaddps %%ymm12, %%ymm10, %%ymm15\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%ymm0\n\t" \
    "vaddps %%ymm13, %%ymm9,  %%ymm14\n\t" "vaddps %%ymm12, %%ymm11, %%ymm15\n\t" \
    "vmovaps  -96(%[bp]), %%ymm12\n\t" "vmovaps 32(%[bp]), %%ymm13\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%ymm4\n\t" \
    "vaddps %%ymm13, %%ymm8,  %%ymm14\n\t" "vaddps %%ymm12, %%ymm10, %%ymm15\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%ymm1\n\t" \
    "vaddps %%ymm13, %%ymm9,  %%ymm14\n\t" "vaddps %%ymm12, %%ymm11, %%ymm15\n\t" \
    "vmovaps  -64(%[bp]), %%ymm12\n\t" "vmovaps 64(%[bp]), %%ymm13\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%ymm5\n\t" \
    "vaddps %%ymm13, %%ymm8,  %%ymm14\n\t" "vaddps %%ymm12, %%ymm10, %%ymm15\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%ymm2\n\t" \
    "vaddps %%ymm13, %%ymm9,  %%ymm14\n\t" "vaddps %%ymm12, %%ymm11, %%ymm15\n\t" \
    "vmovaps  -32(%[bp]), %%ymm12\n\t" "vmovaps 96(%[bp]), %%ymm13\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%ymm6\n\t" \
    "vaddps %%ymm13, %%ymm8,  %%ymm14\n\t" "vaddps %%ymm12, %%ymm10, %%ymm15\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%ymm3\n\t" \
    "vaddps %%ymm13, %%ymm9,  %%ymm14\n\t" "vaddps %%ymm12, %%ymm11, %%ymm15\n\t" \
    PRELOAD_S \
    "addq $256, %[bp]\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%ymm7\n\t"

#define WINO_P_P_LAST \
    "vmovaps -128(%[bp]), %%ymm12\n\t" "vmovaps  0(%[bp]), %%ymm13\n\t" \
    "vaddps %%ymm13, %%ymm8,  %%ymm14\n\t" "vaddps %%ymm12, %%ymm10, %%ymm15\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%ymm0\n\t" \
    "vaddps %%ymm13, %%ymm9,  %%ymm14\n\t" "vaddps %%ymm12, %%ymm11, %%ymm15\n\t" \
    "vmovaps  -96(%[bp]), %%ymm12\n\t" "vmovaps 32(%[bp]), %%ymm13\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%ymm4\n\t" \
    "vmovups %%ymm0,  0(%[cp])\n\t" \
    "vaddps %%ymm13, %%ymm8,  %%ymm14\n\t" "vaddps %%ymm12, %%ymm10, %%ymm15\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%ymm1\n\t" \
    "vaddps %%ymm13, %%ymm9,  %%ymm14\n\t" "vaddps %%ymm12, %%ymm11, %%ymm15\n\t" \
    "vmovaps  -64(%[bp]), %%ymm12\n\t" "vmovaps 64(%[bp]), %%ymm13\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%ymm5\n\t" \
    "vmovups %%ymm4,  0(%[cp],%[rs])\n\t" \
    "vmovups %%ymm1, 32(%[cp])\n\t" \
    "vaddps %%ymm13, %%ymm8,  %%ymm14\n\t" "vaddps %%ymm12, %%ymm10, %%ymm15\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%ymm2\n\t" \
    "vaddps %%ymm13, %%ymm9,  %%ymm14\n\t" "vaddps %%ymm12, %%ymm11, %%ymm15\n\t" \
    "vmovaps  -32(%[bp]), %%ymm12\n\t" "vmovaps 96(%[bp]), %%ymm13\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%ymm6\n\t" \
    "vmovups %%ymm5, 32(%[cp],%[rs])\n\t" \
    "vmovups %%ymm2, 64(%[cp])\n\t" \
    "vaddps %%ymm13, %%ymm8,  %%ymm14\n\t" "vaddps %%ymm12, %%ymm10, %%ymm15\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%ymm3\n\t" \
    "vaddps %%ymm13, %%ymm9,  %%ymm14\n\t" "vaddps %%ymm12, %%ymm11, %%ymm15\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%ymm7\n\t" \
    "vmovups %%ymm6, 64(%[cp],%[rs])\n\t" \
    "vmovups %%ymm3, 96(%[cp])\n\t" \
    "vmovups %%ymm7, 96(%[cp],%[rs])\n\t"

static __attribute__((noinline)) void run_panel128_3s1p(
    const float * restrict A, float * restrict Ccol) {
    const float *ap0 = A, *ap1 = A + 128;
    const float *as0 = A + 52, *as1 = A + 180;
    const float *bp = Bp128 + 32;
    const float *xp = Xi128, *ne = Ne128;
    float *cp = Ccol;
    int ic = 64, gc;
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

        /* 25 iterations of 3S + 1P (75S + 25P = 125 K-steps, bp += 25*640 = 16000) */
        "movl $25, %[gc]\n\t"
        ".p2align 5\n\t" "2:\n\t"
        STD_S_P("vbroadcastss 4(%[as0]), %%ymm8\n\t", "vbroadcastss 4(%[as1]), %%ymm9\n\t")
        STD_S_P("vbroadcastss 8(%[as0]), %%ymm8\n\t", "vbroadcastss 8(%[as1]), %%ymm9\n\t")
        STD_S_P(
            "vbroadcastss 0(%[ap0]), %%ymm8\n\t" "vbroadcastss 4(%[ap0]), %%ymm10\n\t"
            "addq $12, %[as0]\n\t" "addq $12, %[as1]\n\t",
            "vbroadcastss 0(%[ap1]), %%ymm9\n\t" "vbroadcastss 4(%[ap1]), %%ymm11\n\t"
            "addq $8, %[ap0]\n\t"  "addq $8, %[ap1]\n\t"
        )
        WINO_P_P("vbroadcastss 0(%[as0]), %%ymm8\n\t" "vbroadcastss 0(%[as1]), %%ymm9\n\t")
        "decl %[gc]\n\t" "jnz 2b\n\t"

        /* Tail: 1S (k=127, bp += 128) + 1P (k=50,51) with fused early disp8 C stores */
        STD_S_P(
            "vbroadcastss 0(%[ap0]), %%ymm8\n\t" "vbroadcastss 4(%[ap0]), %%ymm10\n\t",
            "vbroadcastss 0(%[ap1]), %%ymm9\n\t" "vbroadcastss 4(%[ap1]), %%ymm11\n\t"
        )
        WINO_P_P_LAST

        /* Reset bp (25*640 + 128 = 16128); advance A by 2 rows (1024B) minus loop advance (ap: 25*8=200 -> +824; as: 25*12=300 -> +724) */
        "subq $16128, %[bp]\n\t"
        "addq $824,   %[ap0]\n\t" "addq $824,  %[ap1]\n\t"
        "addq $724,   %[as0]\n\t" "addq $724,  %[as1]\n\t"
        "addq $8,     %[xp]\n\t"  "addq $1024, %[cp]\n\t"
        "decl %[ic]\n\t" "jnz 1b\n\t"
        : [ap0]"+&r"(ap0), [ap1]"+&r"(ap1), [as0]"+&r"(as0), [as1]"+&r"(as1),
          [bp]"+&r"(bp), [xp]"+&r"(xp), [cp]"+&r"(cp), [ic]"+&r"(ic), [gc]"=&r"(gc)
        : [ne]"r"(ne), [rs]"r"(512L)
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
          "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","memory","cc");
}

#endif

__attribute__((hot, aligned(64)))
void autoprize_gemm_n128(const float * restrict A, const float * restrict B, float * restrict C,
                    int M, int N, int K) {
#if defined(__AVX2__) && defined(__FMA__)
    if (__builtin_expect(((M ^ 128) | (N ^ 128) | (K ^ 128)) == 0, 1)) {
        compute_xi_128_26p(A);
        #pragma GCC unroll 1
        for (int j = 0; j < 128; j += 32) {
            pack_b_128_3s1p(B + j);
            run_panel128_3s1p(A, C + j);
        }
        return;
    }
#endif
    gemm_fallback(A, B, C, M, N, K);
}

#else
#include <stddef.h>
void autoprize_gemm_n128(const float *restrict A, const float *restrict B, float *restrict C, int M, int N, int K) {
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
