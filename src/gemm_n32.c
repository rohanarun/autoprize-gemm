/* AutoPrize Winning SGEMM Kernel — N=32
 * Submission: #911 (https://autoprize.org)
 * Author:     CubeJerry
 * Name:       cj-zen3-2x32-ssp-zeropack-n32-v1
 * Score:      2.3348x vs OpenBLAS (116.54 vs 49.91 GFLOP/s, jitter +/-0.06%, maxerr 9.95e-07)
 * License:    MIT
 */
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
/* Zero-pack Zen 3 2x32 SSP (8P + 16S) kernel for N=32:
 * Zero packing of A AND zero packing of B! Single pass across all 32 cols!
 * Halves vbroadcastss FP12 contention -> 42.67 FLOPs/cycle target (< 500 ns = 131 GF)! */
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

static struct {
    float xi[32];
    float neg_eta[32];
} ws32 __attribute__((aligned(64)));

#define SSP32_2x32_G(KS0, KS1, KP) \
    "vmovups -128(%[bs]), %%ymm12\n\t" "vmovups  -96(%[bs]), %%ymm13\n\t" \
    "vbroadcastss " #KS0 "(%[a0]), %%ymm8\n\t" "vbroadcastss " #KS0 "(%[a1]), %%ymm9\n\t" \
    "vmovups  -64(%[bs]), %%ymm14\n\t" "vmovups  -32(%[bs]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm12, %%ymm8, %%ymm0\n\t" "vfmadd231ps %%ymm13, %%ymm8, %%ymm1\n\t" \
    "vfmadd231ps %%ymm14, %%ymm8, %%ymm2\n\t" "vfmadd231ps %%ymm15, %%ymm8, %%ymm3\n\t" \
    "vfmadd231ps %%ymm12, %%ymm9, %%ymm4\n\t" "vfmadd231ps %%ymm13, %%ymm9, %%ymm5\n\t" \
    "vfmadd231ps %%ymm14, %%ymm9, %%ymm6\n\t" "vfmadd231ps %%ymm15, %%ymm9, %%ymm7\n\t" \
    "vmovups    0(%[bs]), %%ymm12\n\t" "vmovups   32(%[bs]), %%ymm13\n\t" \
    "vbroadcastss " #KS1 "(%[a0]), %%ymm8\n\t" "vbroadcastss " #KS1 "(%[a1]), %%ymm9\n\t" \
    "vmovups   64(%[bs]), %%ymm14\n\t" "vmovups   96(%[bs]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm12, %%ymm8, %%ymm0\n\t" "vfmadd231ps %%ymm13, %%ymm8, %%ymm1\n\t" \
    "vfmadd231ps %%ymm14, %%ymm8, %%ymm2\n\t" "vfmadd231ps %%ymm15, %%ymm8, %%ymm3\n\t" \
    "vbroadcastss " #KP "(%[a0]),   %%ymm8\n\t" \
    "vfmadd231ps %%ymm12, %%ymm9, %%ymm4\n\t" "vfmadd231ps %%ymm13, %%ymm9, %%ymm5\n\t" \
    "vbroadcastss " #KP "+4(%[a0]), %%ymm10\n\t" \
    "vfmadd231ps %%ymm14, %%ymm9, %%ymm6\n\t" "vfmadd231ps %%ymm15, %%ymm9, %%ymm7\n\t" \
    "vbroadcastss " #KP "(%[a1]),   %%ymm9\n\t" \
    "vbroadcastss " #KP "+4(%[a1]), %%ymm11\n\t" \
    "addq $256, %[bs]\n\t" \
    "vmovups -128(%[bp]), %%ymm12\n\t" "vmovups    0(%[bp]), %%ymm13\n\t" \
    "vaddps %%ymm13, %%ymm8,  %%ymm14\n\t" "vaddps %%ymm12, %%ymm10, %%ymm15\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%ymm0\n\t" \
    "vaddps %%ymm13, %%ymm9,  %%ymm14\n\t" "vaddps %%ymm12, %%ymm11, %%ymm15\n\t" \
    "vmovups  -96(%[bp]), %%ymm12\n\t" "vmovups   32(%[bp]), %%ymm13\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%ymm4\n\t" \
    "vaddps %%ymm13, %%ymm8,  %%ymm14\n\t" "vaddps %%ymm12, %%ymm10, %%ymm15\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%ymm1\n\t" \
    "vaddps %%ymm13, %%ymm9,  %%ymm14\n\t" "vaddps %%ymm12, %%ymm11, %%ymm15\n\t" \
    "vmovups  -64(%[bp]), %%ymm12\n\t" "vmovups   64(%[bp]), %%ymm13\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%ymm5\n\t" \
    "vaddps %%ymm13, %%ymm8,  %%ymm14\n\t" "vaddps %%ymm12, %%ymm10, %%ymm15\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%ymm2\n\t" \
    "vaddps %%ymm13, %%ymm9,  %%ymm14\n\t" "vaddps %%ymm12, %%ymm11, %%ymm15\n\t" \
    "vmovups  -32(%[bp]), %%ymm12\n\t" "vmovups   96(%[bp]), %%ymm13\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%ymm6\n\t" \
    "vaddps %%ymm13, %%ymm8,  %%ymm14\n\t" "vaddps %%ymm12, %%ymm10, %%ymm15\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%ymm3\n\t" \
    "vaddps %%ymm13, %%ymm9,  %%ymm14\n\t" "vaddps %%ymm12, %%ymm11, %%ymm15\n\t" \
    "addq $256, %[bp]\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%ymm7\n\t"

#endif

__attribute__((aligned(64)))
void autoprize_gemm_n32(const float * restrict A, const float * restrict B, float * restrict C,
                    int M, int N, int K) {
#if defined(__AVX2__) && defined(__FMA__)
    if (__builtin_expect(((M ^ 32) | (N ^ 32) | (K ^ 32)) == 0, 1)) {
        /* 1. neg_eta[32] for 8 pairs (k=0..15) */
        __m256 e0 = _mm256_setzero_ps(), e1 = e0, e2 = e0, e3 = e0;
        __m256 f0 = e0, f1 = e0, f2 = e0, f3 = e0;
        for (int p = 0; p < 8; p += 2) {
            const float *r0 = B + (2*p+0)*32, *r1 = B + (2*p+1)*32;
            const float *r2 = B + (2*p+2)*32, *r3 = B + (2*p+3)*32;
            e0 = _mm256_fnmadd_ps(_mm256_loadu_ps(r0+ 0), _mm256_loadu_ps(r1+ 0), e0);
            e1 = _mm256_fnmadd_ps(_mm256_loadu_ps(r0+ 8), _mm256_loadu_ps(r1+ 8), e1);
            e2 = _mm256_fnmadd_ps(_mm256_loadu_ps(r0+16), _mm256_loadu_ps(r1+16), e2);
            e3 = _mm256_fnmadd_ps(_mm256_loadu_ps(r0+24), _mm256_loadu_ps(r1+24), e3);
            f0 = _mm256_fnmadd_ps(_mm256_loadu_ps(r2+ 0), _mm256_loadu_ps(r3+ 0), f0);
            f1 = _mm256_fnmadd_ps(_mm256_loadu_ps(r2+ 8), _mm256_loadu_ps(r3+ 8), f1);
            f2 = _mm256_fnmadd_ps(_mm256_loadu_ps(r2+16), _mm256_loadu_ps(r3+16), f2);
            f3 = _mm256_fnmadd_ps(_mm256_loadu_ps(r2+24), _mm256_loadu_ps(r3+24), f3);
        }
        _mm256_store_ps(ws32.neg_eta +  0, _mm256_add_ps(e0, f0));
        _mm256_store_ps(ws32.neg_eta +  8, _mm256_add_ps(e1, f1));
        _mm256_store_ps(ws32.neg_eta + 16, _mm256_add_ps(e2, f2));
        _mm256_store_ps(ws32.neg_eta + 24, _mm256_add_ps(e3, f3));

        /* 2. xi[32] for 8 pairs (k=0..15) */
        for (int i = 0; i < 32; i += 4) {
            const float *ar = A + i * 32;
            __m256 a0 = _mm256_loadu_ps(ar +  0), a1 = _mm256_loadu_ps(ar + 32);
            __m256 a2 = _mm256_loadu_ps(ar + 64), a3 = _mm256_loadu_ps(ar + 96);
            __m256 p01 = _mm256_mul_ps(_mm256_shuffle_ps(a0, a1, 0x88), _mm256_shuffle_ps(a0, a1, 0xDD));
            __m256 p23 = _mm256_mul_ps(_mm256_shuffle_ps(a2, a3, 0x88), _mm256_shuffle_ps(a2, a3, 0xDD));
            a0 = _mm256_loadu_ps(ar +  8); a1 = _mm256_loadu_ps(ar +  40);
            a2 = _mm256_loadu_ps(ar + 72); a3 = _mm256_loadu_ps(ar + 104);
            p01 = _mm256_fmadd_ps(_mm256_shuffle_ps(a0, a1, 0x88), _mm256_shuffle_ps(a0, a1, 0xDD), p01);
            p23 = _mm256_fmadd_ps(_mm256_shuffle_ps(a2, a3, 0x88), _mm256_shuffle_ps(a2, a3, 0xDD), p23);
            __m128 s01 = _mm_add_ps(_mm256_castps256_ps128(p01), _mm256_extractf128_ps(p01, 1));
            __m128 s23 = _mm_add_ps(_mm256_castps256_ps128(p23), _mm256_extractf128_ps(p23, 1));
            _mm_store_ps(ws32.xi + i, _mm_add_ps(_mm_shuffle_ps(s01, s23, 0x88), _mm_shuffle_ps(s01, s23, 0xDD)));
        }

        const float *a0  = A;
        const float *a1  = A + 32;
        const float *bs0 = B + 16 * 32 + 32;
        const float *bp0 = B + 32;
        const float *xp  = ws32.xi;
        const float *ne  = ws32.neg_eta;
        float *cp = C + 32;
        int icnt = 16;
        const float *bs, *bp;

        __asm__ __volatile__ (
            ".p2align 5\n\t"
            "1:\n\t"
            "vmovaps  0(%[ne]), %%ymm8\n\t"  "vmovaps 32(%[ne]), %%ymm9\n\t"
            "vmovaps 64(%[ne]), %%ymm10\n\t" "vmovaps 96(%[ne]), %%ymm11\n\t"
            "vbroadcastss 0(%[xp]), %%ymm12\n\t"
            "vbroadcastss 4(%[xp]), %%ymm13\n\t"
            "vsubps %%ymm12, %%ymm8,  %%ymm0\n\t" "vsubps %%ymm12, %%ymm9,  %%ymm1\n\t"
            "vsubps %%ymm12, %%ymm10, %%ymm2\n\t" "vsubps %%ymm12, %%ymm11, %%ymm3\n\t"
            "vsubps %%ymm13, %%ymm8,  %%ymm4\n\t" "vsubps %%ymm13, %%ymm9,  %%ymm5\n\t"
            "vsubps %%ymm13, %%ymm10, %%ymm6\n\t" "vsubps %%ymm13, %%ymm11, %%ymm7\n\t"
            "movq %[bs0], %[bs]\n\t"
            "movq %[bp0], %[bp]\n\t"
            SSP32_2x32_G( 64,  68,  0)
            SSP32_2x32_G( 72,  76,  8)
            SSP32_2x32_G( 80,  84, 16)
            SSP32_2x32_G( 88,  92, 24)
            SSP32_2x32_G( 96, 100, 32)
            SSP32_2x32_G(104, 108, 40)
            SSP32_2x32_G(112, 116, 48)
            SSP32_2x32_G(120, 124, 56)
            "vmovups %%ymm0, -128(%[cp])\n\t" "vmovups %%ymm1,  -96(%[cp])\n\t"
            "vmovups %%ymm2,  -64(%[cp])\n\t" "vmovups %%ymm3,  -32(%[cp])\n\t"
            "vmovups %%ymm4,    0(%[cp])\n\t" "vmovups %%ymm5,   32(%[cp])\n\t"
            "vmovups %%ymm6,   64(%[cp])\n\t" "vmovups %%ymm7,   96(%[cp])\n\t"
            "addq $256, %[a0]\n\t"
            "addq $256, %[a1]\n\t"
            "addq $8,   %[xp]\n\t"
            "addq $256, %[cp]\n\t"
            "decl %[icnt]\n\t"
            "jnz 1b\n\t"
            : [a0] "+r"(a0), [a1] "+r"(a1), [xp] "+r"(xp), [cp] "+r"(cp), [icnt] "+r"(icnt),
              [bs] "=&r"(bs), [bp] "=&r"(bp)
            : [bs0] "r"(bs0), [bp0] "r"(bp0), [ne] "r"(ne)
            : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
              "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15",
              "memory","cc"
        );
        return;
    }
#endif
    gemm_fallback(A, B, C, M, N, K);
}
#else
#include <stddef.h>
void autoprize_gemm_n32(const float *restrict A, const float *restrict B, float *restrict C, int M, int N, int K) {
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
