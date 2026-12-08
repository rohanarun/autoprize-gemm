/* AutoPrize Winning SGEMM Kernel — N=256
 * Submission: #1010 (https://autoprize.org)
 * Author:     zianyan
 * Name:       zianyan-wino1-halfsplit-2x32ssp-n256-v7
 * Score:      1.4577x vs OpenBLAS (129.08 vs 88.55 GFLOP/s, jitter +/-0.99%, maxerr 2.26e-05)
 * License:    MIT
 */
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
#include <stddef.h>
#include <stdint.h>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

static __attribute__((noinline, cold)) void gemm_fallback(
    const float * restrict A, const float * restrict B, float * restrict C,
    int M, int N, int K) {
    if (M <= 0 || N <= 0) return;
    if (K <= 0) {
        for (int i = 0; i < M; ++i)
            for (int j = 0; j < N; ++j)
                C[(size_t)i * (size_t)N + (size_t)j] = 0.0f;
        return;
    }
    for (int i = 0; i < M; ++i) {
        float *c_row = C + (size_t)i * (size_t)N;
        for (int j = 0; j < N; ++j) c_row[j] = 0.0f;
        for (int k = 0; k < K; ++k) {
            float a = A[(size_t)i * (size_t)K + (size_t)k];
            const float *b_row = B + (size_t)k * (size_t)N;
            for (int j = 0; j < N; ++j) c_row[j] += a * b_row[j];
        }
    }
}

#if defined(__AVX2__) && defined(__FMA__)
#define H 128
#define WINO 1

#define LOCAL static inline __attribute__((always_inline))
#define BUF __attribute__((aligned(64)))
typedef __m256 V;
static float xi[H] BUF, ne[32] BUF;
#if H > 32
static float Bp[H*32] BUF;
#endif
#if WINO
static float A_str2[H*H+32] BUF, Y[H/32][H*32] BUF, ny[H/32][32] BUF;
#endif
enum transform { COPY, SUM, DIFFERENCE, OLD_MINUS_X, X_MINUS_OLD };
#if H > 32
LOCAL V value(const float *x,const float *y,const float *old,int op) {
    V v=_mm256_loadu_ps(x);
    switch(op) {
    case SUM: return _mm256_add_ps(v,_mm256_loadu_ps(y));
    case DIFFERENCE: return _mm256_sub_ps(v,_mm256_loadu_ps(y));
    case OLD_MINUS_X: return _mm256_sub_ps(_mm256_load_ps(old),v);
    case X_MINUS_OLD: return _mm256_sub_ps(v,_mm256_load_ps(old));
    default: return v;
    }
}
#endif
/* Four rows share two lane-local horizontal reductions. The high half of
   each input row contributes only single terms and never enters the bias. */
LOCAL void prep_a(const float *x,const float *y,int ld,int op,int pack) {
    for(int r=0;r<H;r+=4) {
        V t=_mm256_setzero_ps(), u=t;
#if H == 128
#pragma clang loop unroll(disable)
#endif
        for(int b=0;b<H/16;b++) {
            V p[4];
            if(H==128 && !(b&1) && r+8<H) {
                for(int h=0;h<2;h++) {
                    int off=(r+8)*ld+8*b+h*(H/2);
                    __builtin_prefetch(x+off);
                    if(y) __builtin_prefetch(y+off);
                }
            }
            for(int i=0;i<4;i++) {
                int off=(r+i)*ld+8*b;
#if WINO
                if(pack) {
                    float *d=A_str2+(r+(i&2))*H+32*b+8*(i&1);
                    V s=value(x+off+H/2,y?y+off+H/2:0,d,op);
                    p[i]=value(x+off,y?y+off:0,d+16,op);
                    _mm256_store_ps(d,s); _mm256_store_ps(d+16,p[i]);
                } else
#else
                (void)y;(void)op;(void)pack;
#endif
                    p[i]=_mm256_loadu_ps(x+off);
            }
            t=_mm256_fmadd_ps(_mm256_shuffle_ps(p[0],p[1],0x88),_mm256_shuffle_ps(p[0],p[1],0xdd),t);
            u=_mm256_fmadd_ps(_mm256_shuffle_ps(p[2],p[3],0x88),_mm256_shuffle_ps(p[2],p[3],0xdd),u);
        }
        __m128 l=_mm_add_ps(_mm256_castps256_ps128(t),_mm256_extractf128_ps(t,1));
        __m128 h=_mm_add_ps(_mm256_castps256_ps128(u),_mm256_extractf128_ps(u,1));
        _mm_store_ps(xi+r,_mm_add_ps(_mm_shuffle_ps(l,h,0x88),_mm_shuffle_ps(l,h,0xdd)));
    }
}
LOCAL void prep_b(const float *x,const float *y,int ld,float *dst,float *bias,int op) {
    V e[4]={0}, f[4]={0};
    for(int g=0;g<H/4;g++) {
        V *acc=(g&1)?f:e;
        if(H==128 && g+4<H/4) {
            for(int h=0;h<2;h++) for(int v=0;v<2;v++) {
                int off=(h*(H/2)+2*(g+4)+v)*ld;
                __builtin_prefetch(x+off);
                if(y) __builtin_prefetch(y+off);
            }
        }
        for(int j=0;j<4;j++) {
            V p[2];
            for(int v=0;v<2;v++) {
                int off=(2*g+v)*ld+8*j;
#if H > 32
                float *d=dst+128*g+32*v+8*j;
                V s=value(x+off+H/2*ld,y?y+off+H/2*ld:0,d,op);
                p[v]=value(x+off,y?y+off:0,d+64,op);
                _mm256_store_ps(d,s);_mm256_store_ps(d+64,p[v]);
#else
                (void)dst;(void)op;(void)y;
                p[v]=_mm256_loadu_ps(x+off);
#endif
            }
            acc[j]=_mm256_fnmadd_ps(p[0],p[1],acc[j]);
        }
    }
    for(int j=0;j<4;j++) _mm256_store_ps(bias+8*j,_mm256_add_ps(e[j],f[j]));
}
#define PACK_GROUP(OFF,NEXT,ADV) "vmovaps -128(%[b]), %%ymm12\n\t" \
    "vbroadcastss 4+" #OFF "(%[a]), %%ymm10\n\t" \
    "vmovaps -96(%[b]), %%ymm13\n\t" \
    "vbroadcastss 36+" #OFF "(%[a]), %%ymm11\n\t" \
    "vmovaps -64(%[b]), %%ymm14\n\t" \
    "vmovaps -32(%[b]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm12, %%ymm8, %%ymm0\n\t" \
    "vfmadd231ps %%ymm13, %%ymm8, %%ymm1\n\t" \
    "vfmadd231ps %%ymm14, %%ymm8, %%ymm2\n\t" \
    "vfmadd231ps %%ymm15, %%ymm8, %%ymm3\n\t" \
    "vbroadcastss 64+" #OFF "(%[a]), %%ymm8\n\t" \
    "vfmadd231ps %%ymm12, %%ymm9, %%ymm4\n\t" \
    "vfmadd231ps %%ymm13, %%ymm9, %%ymm5\n\t" \
    "vfmadd231ps %%ymm14, %%ymm9, %%ymm6\n\t" \
    "vfmadd231ps %%ymm15, %%ymm9, %%ymm7\n\t" \
    "vbroadcastss 96+" #OFF "(%[a]), %%ymm9\n\t" \
    "vmovaps 0(%[b]), %%ymm12\n\t" \
    "vmovaps 32(%[b]), %%ymm13\n\t" \
    "vmovaps 64(%[b]), %%ymm14\n\t" \
    "vmovaps 96(%[b]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm12, %%ymm10, %%ymm0\n\t" \
    "vfmadd231ps %%ymm13, %%ymm10, %%ymm1\n\t" \
    "vfmadd231ps %%ymm14, %%ymm10, %%ymm2\n\t" \
    "vfmadd231ps %%ymm15, %%ymm10, %%ymm3\n\t" \
    "vbroadcastss 68+" #OFF "(%[a]), %%ymm10\n\t" \
    "vfmadd231ps %%ymm12, %%ymm11, %%ymm4\n\t" \
    "vfmadd231ps %%ymm13, %%ymm11, %%ymm5\n\t" \
    "vfmadd231ps %%ymm14, %%ymm11, %%ymm6\n\t" \
    "vfmadd231ps %%ymm15, %%ymm11, %%ymm7\n\t" \
    "vbroadcastss 100+" #OFF "(%[a]), %%ymm11\n\t" \
    "addq $256, %[b]\n\t" \
    "vmovaps -128(%[b]), %%ymm12\n\t" \
    "vmovaps 0(%[b]), %%ymm13\n\t" \
    "vaddps %%ymm13, %%ymm8, %%ymm14\n\t" \
    "vaddps %%ymm12, %%ymm10, %%ymm15\n\t" \
    "vfmadd231ps %%ymm14, %%ymm15, %%ymm0\n\t" \
    "vaddps %%ymm13, %%ymm9, %%ymm14\n\t" \
    "vaddps %%ymm12, %%ymm11, %%ymm15\n\t" \
    "vfmadd231ps %%ymm14, %%ymm15, %%ymm4\n\t" \
    "vmovaps -96(%[b]), %%ymm12\n\t" \
    "vmovaps 32(%[b]), %%ymm13\n\t" \
    "vaddps %%ymm13, %%ymm8, %%ymm14\n\t" \
    "vaddps %%ymm12, %%ymm10, %%ymm15\n\t" \
    "vfmadd231ps %%ymm14, %%ymm15, %%ymm1\n\t" \
    "vaddps %%ymm13, %%ymm9, %%ymm14\n\t" \
    "vaddps %%ymm12, %%ymm11, %%ymm15\n\t" \
    "vfmadd231ps %%ymm14, %%ymm15, %%ymm5\n\t" \
    "vmovaps -64(%[b]), %%ymm12\n\t" \
    "vmovaps 64(%[b]), %%ymm13\n\t" \
    "vaddps %%ymm13, %%ymm8, %%ymm14\n\t" \
    "vaddps %%ymm12, %%ymm10, %%ymm15\n\t" \
    "vfmadd231ps %%ymm14, %%ymm15, %%ymm2\n\t" \
    "vaddps %%ymm13, %%ymm9, %%ymm14\n\t" \
    "vaddps %%ymm12, %%ymm11, %%ymm15\n\t" \
    "vfmadd231ps %%ymm14, %%ymm15, %%ymm6\n\t" \
    "vmovaps -32(%[b]), %%ymm12\n\t" \
    "vmovaps 96(%[b]), %%ymm13\n\t" \
    "vaddps %%ymm13, %%ymm8, %%ymm14\n\t" \
    "vaddps %%ymm12, %%ymm10, %%ymm15\n\t" \
    "vfmadd231ps %%ymm14, %%ymm15, %%ymm3\n\t" \
    ADV \
    "vbroadcastss 0+" #NEXT "(%[a]), %%ymm8\n\t" \
    "vaddps %%ymm13, %%ymm9, %%ymm14\n\t" \
    "vaddps %%ymm12, %%ymm11, %%ymm15\n\t" \
    "vfmadd231ps %%ymm14, %%ymm15, %%ymm7\n\t" \
    "vbroadcastss 32+" #NEXT "(%[a]), %%ymm9\n\t" \
    "addq $256, %[b]\n\t"
#define PACK_TAIL_STORE2(OFF) "vmovaps -128(%[b]), %%ymm12\n\t" \
    "vbroadcastss 4+" #OFF "(%[a]), %%ymm10\n\t" \
    "vmovaps -96(%[b]), %%ymm13\n\t" \
    "vbroadcastss 36+" #OFF "(%[a]), %%ymm11\n\t" \
    "vmovaps -64(%[b]), %%ymm14\n\t" \
    "vmovaps -32(%[b]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm12, %%ymm8, %%ymm0\n\t" \
    "vfmadd231ps %%ymm13, %%ymm8, %%ymm1\n\t" \
    "vfmadd231ps %%ymm14, %%ymm8, %%ymm2\n\t" \
    "vfmadd231ps %%ymm15, %%ymm8, %%ymm3\n\t" \
    "vbroadcastss 64+" #OFF "(%[a]), %%ymm8\n\t" \
    "vfmadd231ps %%ymm12, %%ymm9, %%ymm4\n\t" \
    "vfmadd231ps %%ymm13, %%ymm9, %%ymm5\n\t" \
    "vfmadd231ps %%ymm14, %%ymm9, %%ymm6\n\t" \
    "vfmadd231ps %%ymm15, %%ymm9, %%ymm7\n\t" \
    "vbroadcastss 96+" #OFF "(%[a]), %%ymm9\n\t" \
    "vmovaps 0(%[b]), %%ymm12\n\t" \
    "vmovaps 32(%[b]), %%ymm13\n\t" \
    "vmovaps 64(%[b]), %%ymm14\n\t" \
    "vmovaps 96(%[b]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm12, %%ymm10, %%ymm0\n\t" \
    "vfmadd231ps %%ymm13, %%ymm10, %%ymm1\n\t" \
    "vfmadd231ps %%ymm14, %%ymm10, %%ymm2\n\t" \
    "vfmadd231ps %%ymm15, %%ymm10, %%ymm3\n\t" \
    "vbroadcastss 68+" #OFF "(%[a]), %%ymm10\n\t" \
    "vfmadd231ps %%ymm12, %%ymm11, %%ymm4\n\t" \
    "vfmadd231ps %%ymm13, %%ymm11, %%ymm5\n\t" \
    "vfmadd231ps %%ymm14, %%ymm11, %%ymm6\n\t" \
    "vfmadd231ps %%ymm15, %%ymm11, %%ymm7\n\t" \
    "vbroadcastss 100+" #OFF "(%[a]), %%ymm11\n\t" \
    "addq $256, %[b]\n\t" \
    "vmovaps -128(%[b]), %%ymm12\n\t" \
    "vmovaps 0(%[b]), %%ymm13\n\t" \
    "vaddps %%ymm13, %%ymm8, %%ymm14\n\t" \
    "vaddps %%ymm12, %%ymm10, %%ymm15\n\t" \
    "vfmadd231ps %%ymm14, %%ymm15, %%ymm0\n\t" \
    "vmovups %%ymm0, 0(%[c])\n\t" \
    "vmovups %%ymm0, 0(%[d])\n\t" \
    "vaddps %%ymm13, %%ymm9, %%ymm14\n\t" \
    "vaddps %%ymm12, %%ymm11, %%ymm15\n\t" \
    "vfmadd231ps %%ymm14, %%ymm15, %%ymm4\n\t" \
    "vmovups %%ymm4, 1024(%[c])\n\t" \
    "vmovups %%ymm4, 1024(%[d])\n\t" \
    "vmovaps -96(%[b]), %%ymm12\n\t" \
    "vmovaps 32(%[b]), %%ymm13\n\t" \
    "vaddps %%ymm13, %%ymm8, %%ymm14\n\t" \
    "vaddps %%ymm12, %%ymm10, %%ymm15\n\t" \
    "vfmadd231ps %%ymm14, %%ymm15, %%ymm1\n\t" \
    "vmovups %%ymm1, 32(%[c])\n\t" \
    "vmovups %%ymm1, 32(%[d])\n\t" \
    "vaddps %%ymm13, %%ymm9, %%ymm14\n\t" \
    "vaddps %%ymm12, %%ymm11, %%ymm15\n\t" \
    "vfmadd231ps %%ymm14, %%ymm15, %%ymm5\n\t" \
    "vmovups %%ymm5, 1056(%[c])\n\t" \
    "vmovups %%ymm5, 1056(%[d])\n\t" \
    "vmovaps -64(%[b]), %%ymm12\n\t" \
    "vmovaps 64(%[b]), %%ymm13\n\t" \
    "vaddps %%ymm13, %%ymm8, %%ymm14\n\t" \
    "vaddps %%ymm12, %%ymm10, %%ymm15\n\t" \
    "vfmadd231ps %%ymm14, %%ymm15, %%ymm2\n\t" \
    "vmovups %%ymm2, 64(%[c])\n\t" \
    "vmovups %%ymm2, 64(%[d])\n\t" \
    "vaddps %%ymm13, %%ymm9, %%ymm14\n\t" \
    "vaddps %%ymm12, %%ymm11, %%ymm15\n\t" \
    "vfmadd231ps %%ymm14, %%ymm15, %%ymm6\n\t" \
    "vmovups %%ymm6, 1088(%[c])\n\t" \
    "vmovups %%ymm6, 1088(%[d])\n\t" \
    "vmovaps -32(%[b]), %%ymm12\n\t" \
    "vmovaps 96(%[b]), %%ymm13\n\t" \
    "vaddps %%ymm13, %%ymm8, %%ymm14\n\t" \
    "vaddps %%ymm12, %%ymm10, %%ymm15\n\t" \
    "vfmadd231ps %%ymm14, %%ymm15, %%ymm3\n\t" \
    "vmovups %%ymm3, 96(%[c])\n\t" \
    "vmovups %%ymm3, 96(%[d])\n\t" \
    "vaddps %%ymm13, %%ymm9, %%ymm14\n\t" \
    "vaddps %%ymm12, %%ymm11, %%ymm15\n\t" \
    "vfmadd231ps %%ymm14, %%ymm15, %%ymm7\n\t" \
    "vmovups %%ymm7, 1120(%[c])\n\t" \
    "vmovups %%ymm7, 1120(%[d])\n\t"
#define PACK_TAIL_STORE(OFF) "vmovaps -128(%[b]), %%ymm12\n\t" \
    "vbroadcastss 4+" #OFF "(%[a]), %%ymm10\n\t" \
    "vmovaps -96(%[b]), %%ymm13\n\t" \
    "vbroadcastss 36+" #OFF "(%[a]), %%ymm11\n\t" \
    "vmovaps -64(%[b]), %%ymm14\n\t" \
    "vmovaps -32(%[b]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm12, %%ymm8, %%ymm0\n\t" \
    "vfmadd231ps %%ymm13, %%ymm8, %%ymm1\n\t" \
    "vfmadd231ps %%ymm14, %%ymm8, %%ymm2\n\t" \
    "vfmadd231ps %%ymm15, %%ymm8, %%ymm3\n\t" \
    "vbroadcastss 64+" #OFF "(%[a]), %%ymm8\n\t" \
    "vfmadd231ps %%ymm12, %%ymm9, %%ymm4\n\t" \
    "vfmadd231ps %%ymm13, %%ymm9, %%ymm5\n\t" \
    "vfmadd231ps %%ymm14, %%ymm9, %%ymm6\n\t" \
    "vfmadd231ps %%ymm15, %%ymm9, %%ymm7\n\t" \
    "vbroadcastss 96+" #OFF "(%[a]), %%ymm9\n\t" \
    "vmovaps 0(%[b]), %%ymm12\n\t" \
    "vmovaps 32(%[b]), %%ymm13\n\t" \
    "vmovaps 64(%[b]), %%ymm14\n\t" \
    "vmovaps 96(%[b]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm12, %%ymm10, %%ymm0\n\t" \
    "vfmadd231ps %%ymm13, %%ymm10, %%ymm1\n\t" \
    "vfmadd231ps %%ymm14, %%ymm10, %%ymm2\n\t" \
    "vfmadd231ps %%ymm15, %%ymm10, %%ymm3\n\t" \
    "vbroadcastss 68+" #OFF "(%[a]), %%ymm10\n\t" \
    "vfmadd231ps %%ymm12, %%ymm11, %%ymm4\n\t" \
    "vfmadd231ps %%ymm13, %%ymm11, %%ymm5\n\t" \
    "vfmadd231ps %%ymm14, %%ymm11, %%ymm6\n\t" \
    "vfmadd231ps %%ymm15, %%ymm11, %%ymm7\n\t" \
    "vbroadcastss 100+" #OFF "(%[a]), %%ymm11\n\t" \
    "addq $256, %[b]\n\t" \
    "vmovaps -128(%[b]), %%ymm12\n\t" \
    "vmovaps 0(%[b]), %%ymm13\n\t" \
    "vaddps %%ymm13, %%ymm8, %%ymm14\n\t" \
    "vaddps %%ymm12, %%ymm10, %%ymm15\n\t" \
    "vfmadd231ps %%ymm14, %%ymm15, %%ymm0\n\t" \
    "vmovups %%ymm0, 0(%[c])\n\t" \
    "vaddps %%ymm13, %%ymm9, %%ymm14\n\t" \
    "vaddps %%ymm12, %%ymm11, %%ymm15\n\t" \
    "vfmadd231ps %%ymm14, %%ymm15, %%ymm4\n\t" \
    "vmovups %%ymm4, 1024(%[c])\n\t" \
    "vmovaps -96(%[b]), %%ymm12\n\t" \
    "vmovaps 32(%[b]), %%ymm13\n\t" \
    "vaddps %%ymm13, %%ymm8, %%ymm14\n\t" \
    "vaddps %%ymm12, %%ymm10, %%ymm15\n\t" \
    "vfmadd231ps %%ymm14, %%ymm15, %%ymm1\n\t" \
    "vmovups %%ymm1, 32(%[c])\n\t" \
    "vaddps %%ymm13, %%ymm9, %%ymm14\n\t" \
    "vaddps %%ymm12, %%ymm11, %%ymm15\n\t" \
    "vfmadd231ps %%ymm14, %%ymm15, %%ymm5\n\t" \
    "vmovups %%ymm5, 1056(%[c])\n\t" \
    "vmovaps -64(%[b]), %%ymm12\n\t" \
    "vmovaps 64(%[b]), %%ymm13\n\t" \
    "vaddps %%ymm13, %%ymm8, %%ymm14\n\t" \
    "vaddps %%ymm12, %%ymm10, %%ymm15\n\t" \
    "vfmadd231ps %%ymm14, %%ymm15, %%ymm2\n\t" \
    "vmovups %%ymm2, 64(%[c])\n\t" \
    "vaddps %%ymm13, %%ymm9, %%ymm14\n\t" \
    "vaddps %%ymm12, %%ymm11, %%ymm15\n\t" \
    "vfmadd231ps %%ymm14, %%ymm15, %%ymm6\n\t" \
    "vmovups %%ymm6, 1088(%[c])\n\t" \
    "vmovaps -32(%[b]), %%ymm12\n\t" \
    "vmovaps 96(%[b]), %%ymm13\n\t" \
    "vaddps %%ymm13, %%ymm8, %%ymm14\n\t" \
    "vaddps %%ymm12, %%ymm10, %%ymm15\n\t" \
    "vfmadd231ps %%ymm14, %%ymm15, %%ymm3\n\t" \
    "vmovups %%ymm3, 96(%[c])\n\t" \
    "vaddps %%ymm13, %%ymm9, %%ymm14\n\t" \
    "vaddps %%ymm12, %%ymm11, %%ymm15\n\t" \
    "vfmadd231ps %%ymm14, %%ymm15, %%ymm7\n\t" \
    "vmovups %%ymm7, 1120(%[c])\n\t"

static __attribute__((noinline)) void p128_store2(const float *B,const float *ne,float *C,float *D,const float *next,int ldb) {
    unsigned long ic=64; const float *x=xi;float *c=C;
    float *d=D;
    const float *pf=next?next:B;unsigned long pfstep=next?(unsigned long)ldb*4:0;
    const float *a=A_str2;unsigned long gc=0;
    const float *b=B+32;
__asm__ __volatile__(
        "1:\n\t"
        "prefetcht1 (%[pf])\n\t"
        "addq %[pfstep], %[pf]\n\t"
        "prefetcht1 (%[pf])\n\t"
        "addq %[pfstep], %[pf]\n\t"
        "prefetchw 0(%[c])\n\t"
        "prefetchw 64(%[c])\n\t"
        "prefetchw 1024(%[c])\n\t"
        "prefetchw 1088(%[c])\n\t"
        "prefetchw 0(%[d])\n\t"
        "prefetchw 64(%[d])\n\t"
        "prefetchw 1024(%[d])\n\t"
        "prefetchw 1088(%[d])\n\t"
        "vbroadcastss 0(%[x]), %%ymm10\n\t"
        "vbroadcastss 4(%[x]), %%ymm11\n\t"
        "vmovaps 0(%[ne]), %%ymm12\n\t"
        "vmovaps 32(%[ne]), %%ymm13\n\t"
        "vmovaps 64(%[ne]), %%ymm14\n\t"
        "vmovaps 96(%[ne]), %%ymm15\n\t"
        "vbroadcastss 0(%[a]), %%ymm8\n\t"
        "vbroadcastss 32(%[a]), %%ymm9\n\t"
        "vsubps %%ymm10, %%ymm12, %%ymm0\n\t"
        "vsubps %%ymm11, %%ymm12, %%ymm4\n\t"
        "vsubps %%ymm10, %%ymm13, %%ymm1\n\t"
        "vsubps %%ymm11, %%ymm13, %%ymm5\n\t"
        "vsubps %%ymm10, %%ymm14, %%ymm2\n\t"
        "vsubps %%ymm11, %%ymm14, %%ymm6\n\t"
        "vsubps %%ymm10, %%ymm15, %%ymm3\n\t"
        "vsubps %%ymm11, %%ymm15, %%ymm7\n\t"
        "movq $7, %[gc]\n\t"
        "2:\n\t"
        PACK_GROUP(0,8,"")
        PACK_GROUP(8,16,"")
        PACK_GROUP(16,24,"")
        PACK_GROUP(24,0,"addq $128, %[a]\n\t")
        "decq %[gc]\n\t"
        "jnz 2b\n\t"
        PACK_GROUP(0,8,"")
        PACK_GROUP(8,16,"")
        PACK_GROUP(16,24,"")
        PACK_TAIL_STORE2(24)
        "addq $128, %[a]\n\t"
        "subq $16128, %[b]\n\t"
        "addq $8, %[x]\n\t"
        "addq $2048, %[c]\n\t"
        "addq $2048, %[d]\n\t"
        "decq %[ic]\n\t"
        "jnz 1b\n\t"
        : [ic] "+&r"(ic), [b] "+&r"(b), [x] "+&r"(x), [c] "+&r"(c), [a] "+&r"(a), [d] "+&r"(d), [pf] "+&r"(pf), [gc] "+&r"(gc)
        : [ne] "r"(ne), [pfstep] "r"(pfstep)
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7","ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory");
}
static __attribute__((noinline)) void p128_add(const float *B,const float *ne,float *C,const float *next,int ldb) {
    unsigned long ic=64; const float *x=xi;float *c=C;
    const float *pf=next?next:B;unsigned long pfstep=next?(unsigned long)ldb*4:0;
    const float *a=A_str2;unsigned long gc=0;
    const float *b=B+32;
__asm__ __volatile__(
        "1:\n\t"
        "prefetcht1 (%[pf])\n\t"
        "addq %[pfstep], %[pf]\n\t"
        "prefetcht1 (%[pf])\n\t"
        "addq %[pfstep], %[pf]\n\t"
        "prefetcht0 0(%[c])\n\t"
        "prefetcht0 64(%[c])\n\t"
        "prefetcht0 1024(%[c])\n\t"
        "prefetcht0 1088(%[c])\n\t"
        "vbroadcastss 0(%[x]), %%ymm10\n\t"
        "vbroadcastss 4(%[x]), %%ymm11\n\t"
        "vmovaps 0(%[ne]), %%ymm12\n\t"
        "vmovaps 32(%[ne]), %%ymm13\n\t"
        "vmovaps 64(%[ne]), %%ymm14\n\t"
        "vmovaps 96(%[ne]), %%ymm15\n\t"
        "vbroadcastss 0(%[a]), %%ymm8\n\t"
        "vbroadcastss 32(%[a]), %%ymm9\n\t"
        "vsubps %%ymm10, %%ymm12, %%ymm0\n\t"
        "vsubps %%ymm11, %%ymm12, %%ymm4\n\t"
        "vsubps %%ymm10, %%ymm13, %%ymm1\n\t"
        "vsubps %%ymm11, %%ymm13, %%ymm5\n\t"
        "vsubps %%ymm10, %%ymm14, %%ymm2\n\t"
        "vsubps %%ymm11, %%ymm14, %%ymm6\n\t"
        "vsubps %%ymm10, %%ymm15, %%ymm3\n\t"
        "vsubps %%ymm11, %%ymm15, %%ymm7\n\t"
        "movq $8, %[gc]\n\t"
        "2:\n\t"
        PACK_GROUP(0,8,"")
        PACK_GROUP(8,16,"")
        PACK_GROUP(16,24,"")
        PACK_GROUP(24,0,"addq $128, %[a]\n\t")
        "decq %[gc]\n\t"
        "jnz 2b\n\t"
        "vaddps 0(%[c]), %%ymm0, %%ymm0\n\t"
        "vmovups %%ymm0, 0(%[c])\n\t"
        "vaddps 32(%[c]), %%ymm1, %%ymm1\n\t"
        "vmovups %%ymm1, 32(%[c])\n\t"
        "vaddps 64(%[c]), %%ymm2, %%ymm2\n\t"
        "vmovups %%ymm2, 64(%[c])\n\t"
        "vaddps 96(%[c]), %%ymm3, %%ymm3\n\t"
        "vmovups %%ymm3, 96(%[c])\n\t"
        "vaddps 1024(%[c]), %%ymm4, %%ymm4\n\t"
        "vmovups %%ymm4, 1024(%[c])\n\t"
        "vaddps 1056(%[c]), %%ymm5, %%ymm5\n\t"
        "vmovups %%ymm5, 1056(%[c])\n\t"
        "vaddps 1088(%[c]), %%ymm6, %%ymm6\n\t"
        "vmovups %%ymm6, 1088(%[c])\n\t"
        "vaddps 1120(%[c]), %%ymm7, %%ymm7\n\t"
        "vmovups %%ymm7, 1120(%[c])\n\t"
        "subq $16384, %[b]\n\t"
        "addq $8, %[x]\n\t"
        "addq $2048, %[c]\n\t"
        "decq %[ic]\n\t"
        "jnz 1b\n\t"
        : [ic] "+&r"(ic), [b] "+&r"(b), [x] "+&r"(x), [c] "+&r"(c), [a] "+&r"(a), [pf] "+&r"(pf), [gc] "+&r"(gc)
        : [ne] "r"(ne), [pfstep] "r"(pfstep)
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7","ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory");
}
static __attribute__((noinline)) void p128_store(const float *B,const float *ne,float *C,const float *next,int ldb) {
    unsigned long ic=64; const float *x=xi;float *c=C;
    const float *pf=next?next:B;unsigned long pfstep=next?(unsigned long)ldb*4:0;
    const float *a=A_str2;unsigned long gc=0;
    const float *b=B+32;
__asm__ __volatile__(
        "1:\n\t"
        "prefetcht1 (%[pf])\n\t"
        "addq %[pfstep], %[pf]\n\t"
        "prefetcht1 (%[pf])\n\t"
        "addq %[pfstep], %[pf]\n\t"
        "prefetchw 0(%[c])\n\t"
        "prefetchw 64(%[c])\n\t"
        "prefetchw 1024(%[c])\n\t"
        "prefetchw 1088(%[c])\n\t"
        "vbroadcastss 0(%[x]), %%ymm10\n\t"
        "vbroadcastss 4(%[x]), %%ymm11\n\t"
        "vmovaps 0(%[ne]), %%ymm12\n\t"
        "vmovaps 32(%[ne]), %%ymm13\n\t"
        "vmovaps 64(%[ne]), %%ymm14\n\t"
        "vmovaps 96(%[ne]), %%ymm15\n\t"
        "vbroadcastss 0(%[a]), %%ymm8\n\t"
        "vbroadcastss 32(%[a]), %%ymm9\n\t"
        "vsubps %%ymm10, %%ymm12, %%ymm0\n\t"
        "vsubps %%ymm11, %%ymm12, %%ymm4\n\t"
        "vsubps %%ymm10, %%ymm13, %%ymm1\n\t"
        "vsubps %%ymm11, %%ymm13, %%ymm5\n\t"
        "vsubps %%ymm10, %%ymm14, %%ymm2\n\t"
        "vsubps %%ymm11, %%ymm14, %%ymm6\n\t"
        "vsubps %%ymm10, %%ymm15, %%ymm3\n\t"
        "vsubps %%ymm11, %%ymm15, %%ymm7\n\t"
        "movq $7, %[gc]\n\t"
        "2:\n\t"
        PACK_GROUP(0,8,"")
        PACK_GROUP(8,16,"")
        PACK_GROUP(16,24,"")
        PACK_GROUP(24,0,"addq $128, %[a]\n\t")
        "decq %[gc]\n\t"
        "jnz 2b\n\t"
        PACK_GROUP(0,8,"")
        PACK_GROUP(8,16,"")
        PACK_GROUP(16,24,"")
        PACK_TAIL_STORE(24)
        "addq $128, %[a]\n\t"
        "subq $16128, %[b]\n\t"
        "addq $8, %[x]\n\t"
        "addq $2048, %[c]\n\t"
        "decq %[ic]\n\t"
        "jnz 1b\n\t"
        : [ic] "+&r"(ic), [b] "+&r"(b), [x] "+&r"(x), [c] "+&r"(c), [a] "+&r"(a), [pf] "+&r"(pf), [gc] "+&r"(gc)
        : [ne] "r"(ne), [pfstep] "r"(pfstep)
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7","ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory");
}
static __attribute__((noinline)) void p128_dup(const float *B,const float *ne,float *C,float *D,const float *next,int ldb) {
    unsigned long ic=64; const float *x=xi;float *c=C;
    float *d=D;
    const float *pf=next?next:B;unsigned long pfstep=next?(unsigned long)ldb*4:0;
    const float *a=A_str2;unsigned long gc=0;
    const float *b=B+32;
__asm__ __volatile__(
        "1:\n\t"
        "prefetcht1 (%[pf])\n\t"
        "addq %[pfstep], %[pf]\n\t"
        "prefetcht1 (%[pf])\n\t"
        "addq %[pfstep], %[pf]\n\t"
        "prefetcht0 0(%[c])\n\t"
        "prefetcht0 64(%[c])\n\t"
        "prefetcht0 1024(%[c])\n\t"
        "prefetcht0 1088(%[c])\n\t"
        "prefetcht0 0(%[d])\n\t"
        "prefetcht0 64(%[d])\n\t"
        "prefetcht0 1024(%[d])\n\t"
        "prefetcht0 1088(%[d])\n\t"
        "vbroadcastss 0(%[x]), %%ymm10\n\t"
        "vbroadcastss 4(%[x]), %%ymm11\n\t"
        "vmovaps 0(%[ne]), %%ymm12\n\t"
        "vmovaps 32(%[ne]), %%ymm13\n\t"
        "vmovaps 64(%[ne]), %%ymm14\n\t"
        "vmovaps 96(%[ne]), %%ymm15\n\t"
        "vbroadcastss 0(%[a]), %%ymm8\n\t"
        "vbroadcastss 32(%[a]), %%ymm9\n\t"
        "vsubps %%ymm10, %%ymm12, %%ymm0\n\t"
        "vsubps %%ymm11, %%ymm12, %%ymm4\n\t"
        "vsubps %%ymm10, %%ymm13, %%ymm1\n\t"
        "vsubps %%ymm11, %%ymm13, %%ymm5\n\t"
        "vsubps %%ymm10, %%ymm14, %%ymm2\n\t"
        "vsubps %%ymm11, %%ymm14, %%ymm6\n\t"
        "vsubps %%ymm10, %%ymm15, %%ymm3\n\t"
        "vsubps %%ymm11, %%ymm15, %%ymm7\n\t"
        "movq $8, %[gc]\n\t"
        "2:\n\t"
        PACK_GROUP(0,8,"")
        PACK_GROUP(8,16,"")
        PACK_GROUP(16,24,"")
        PACK_GROUP(24,0,"addq $128, %[a]\n\t")
        "decq %[gc]\n\t"
        "jnz 2b\n\t"
        "vaddps 0(%[c]), %%ymm0, %%ymm0\n\t"
        "vmovups %%ymm0, 0(%[c])\n\t"
        "vmovups %%ymm0, 0(%[d])\n\t"
        "vaddps 32(%[c]), %%ymm1, %%ymm1\n\t"
        "vmovups %%ymm1, 32(%[c])\n\t"
        "vmovups %%ymm1, 32(%[d])\n\t"
        "vaddps 64(%[c]), %%ymm2, %%ymm2\n\t"
        "vmovups %%ymm2, 64(%[c])\n\t"
        "vmovups %%ymm2, 64(%[d])\n\t"
        "vaddps 96(%[c]), %%ymm3, %%ymm3\n\t"
        "vmovups %%ymm3, 96(%[c])\n\t"
        "vmovups %%ymm3, 96(%[d])\n\t"
        "vaddps 1024(%[c]), %%ymm4, %%ymm4\n\t"
        "vmovups %%ymm4, 1024(%[c])\n\t"
        "vmovups %%ymm4, 1024(%[d])\n\t"
        "vaddps 1056(%[c]), %%ymm5, %%ymm5\n\t"
        "vmovups %%ymm5, 1056(%[c])\n\t"
        "vmovups %%ymm5, 1056(%[d])\n\t"
        "vaddps 1088(%[c]), %%ymm6, %%ymm6\n\t"
        "vmovups %%ymm6, 1088(%[c])\n\t"
        "vmovups %%ymm6, 1088(%[d])\n\t"
        "vaddps 1120(%[c]), %%ymm7, %%ymm7\n\t"
        "vmovups %%ymm7, 1120(%[c])\n\t"
        "vmovups %%ymm7, 1120(%[d])\n\t"
        "subq $16384, %[b]\n\t"
        "addq $8, %[x]\n\t"
        "addq $2048, %[c]\n\t"
        "addq $2048, %[d]\n\t"
        "decq %[ic]\n\t"
        "jnz 1b\n\t"
        : [ic] "+&r"(ic), [b] "+&r"(b), [x] "+&r"(x), [c] "+&r"(c), [a] "+&r"(a), [d] "+&r"(d), [pf] "+&r"(pf), [gc] "+&r"(gc)
        : [ne] "r"(ne), [pfstep] "r"(pfstep)
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7","ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory");
}
static __attribute__((noinline)) void p128_plus(const float *B,const float *ne,float *C,float *D,const float *next,int ldb) {
    unsigned long ic=64; const float *x=xi;float *c=C;
    float *d=D;
    const float *pf=next?next:B;unsigned long pfstep=next?(unsigned long)ldb*4:0;
    const float *a=A_str2;unsigned long gc=0;
    const float *b=B+32;
__asm__ __volatile__(
        "1:\n\t"
        "prefetcht1 (%[pf])\n\t"
        "addq %[pfstep], %[pf]\n\t"
        "prefetcht1 (%[pf])\n\t"
        "addq %[pfstep], %[pf]\n\t"
        "prefetcht0 0(%[c])\n\t"
        "prefetcht0 64(%[c])\n\t"
        "prefetcht0 1024(%[c])\n\t"
        "prefetcht0 1088(%[c])\n\t"
        "prefetcht0 0(%[d])\n\t"
        "prefetcht0 64(%[d])\n\t"
        "prefetcht0 1024(%[d])\n\t"
        "prefetcht0 1088(%[d])\n\t"
        "vbroadcastss 0(%[x]), %%ymm10\n\t"
        "vbroadcastss 4(%[x]), %%ymm11\n\t"
        "vmovaps 0(%[ne]), %%ymm12\n\t"
        "vmovaps 32(%[ne]), %%ymm13\n\t"
        "vmovaps 64(%[ne]), %%ymm14\n\t"
        "vmovaps 96(%[ne]), %%ymm15\n\t"
        "vbroadcastss 0(%[a]), %%ymm8\n\t"
        "vbroadcastss 32(%[a]), %%ymm9\n\t"
        "vsubps %%ymm10, %%ymm12, %%ymm0\n\t"
        "vsubps %%ymm11, %%ymm12, %%ymm4\n\t"
        "vsubps %%ymm10, %%ymm13, %%ymm1\n\t"
        "vsubps %%ymm11, %%ymm13, %%ymm5\n\t"
        "vsubps %%ymm10, %%ymm14, %%ymm2\n\t"
        "vsubps %%ymm11, %%ymm14, %%ymm6\n\t"
        "vsubps %%ymm10, %%ymm15, %%ymm3\n\t"
        "vsubps %%ymm11, %%ymm15, %%ymm7\n\t"
        "movq $8, %[gc]\n\t"
        "2:\n\t"
        PACK_GROUP(0,8,"")
        PACK_GROUP(8,16,"")
        PACK_GROUP(16,24,"")
        PACK_GROUP(24,0,"addq $128, %[a]\n\t")
        "decq %[gc]\n\t"
        "jnz 2b\n\t"
        "vaddps 0(%[d]), %%ymm0, %%ymm0\n\t"
        "vaddps 0(%[c]), %%ymm0, %%ymm0\n\t"
        "vmovups %%ymm0, 0(%[c])\n\t"
        "vaddps 32(%[d]), %%ymm1, %%ymm1\n\t"
        "vaddps 32(%[c]), %%ymm1, %%ymm1\n\t"
        "vmovups %%ymm1, 32(%[c])\n\t"
        "vaddps 64(%[d]), %%ymm2, %%ymm2\n\t"
        "vaddps 64(%[c]), %%ymm2, %%ymm2\n\t"
        "vmovups %%ymm2, 64(%[c])\n\t"
        "vaddps 96(%[d]), %%ymm3, %%ymm3\n\t"
        "vaddps 96(%[c]), %%ymm3, %%ymm3\n\t"
        "vmovups %%ymm3, 96(%[c])\n\t"
        "vaddps 1024(%[d]), %%ymm4, %%ymm4\n\t"
        "vaddps 1024(%[c]), %%ymm4, %%ymm4\n\t"
        "vmovups %%ymm4, 1024(%[c])\n\t"
        "vaddps 1056(%[d]), %%ymm5, %%ymm5\n\t"
        "vaddps 1056(%[c]), %%ymm5, %%ymm5\n\t"
        "vmovups %%ymm5, 1056(%[c])\n\t"
        "vaddps 1088(%[d]), %%ymm6, %%ymm6\n\t"
        "vaddps 1088(%[c]), %%ymm6, %%ymm6\n\t"
        "vmovups %%ymm6, 1088(%[c])\n\t"
        "vaddps 1120(%[d]), %%ymm7, %%ymm7\n\t"
        "vaddps 1120(%[c]), %%ymm7, %%ymm7\n\t"
        "vmovups %%ymm7, 1120(%[c])\n\t"
        "subq $16384, %[b]\n\t"
        "addq $8, %[x]\n\t"
        "addq $2048, %[c]\n\t"
        "addq $2048, %[d]\n\t"
        "decq %[ic]\n\t"
        "jnz 1b\n\t"
        : [ic] "+&r"(ic), [b] "+&r"(b), [x] "+&r"(x), [c] "+&r"(c), [a] "+&r"(a), [d] "+&r"(d), [pf] "+&r"(pf), [gc] "+&r"(gc)
        : [ne] "r"(ne), [pfstep] "r"(pfstep)
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7","ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory");
}
static __attribute__((noinline)) void p128_chain(const float *B,const float *ne,float *C,float *D,const float *next,int ldb) {
    unsigned long ic=64; const float *x=xi;float *c=C;
    float *d=D;
    const float *pf=next?next:B;unsigned long pfstep=next?(unsigned long)ldb*4:0;
    const float *a=A_str2;unsigned long gc=0;
    const float *b=B+32;
__asm__ __volatile__(
        "1:\n\t"
        "prefetcht1 (%[pf])\n\t"
        "addq %[pfstep], %[pf]\n\t"
        "prefetcht1 (%[pf])\n\t"
        "addq %[pfstep], %[pf]\n\t"
        "prefetcht0 0(%[c])\n\t"
        "prefetcht0 64(%[c])\n\t"
        "prefetcht0 1024(%[c])\n\t"
        "prefetcht0 1088(%[c])\n\t"
        "prefetcht0 0(%[d])\n\t"
        "prefetcht0 64(%[d])\n\t"
        "prefetcht0 1024(%[d])\n\t"
        "prefetcht0 1088(%[d])\n\t"
        "vbroadcastss 0(%[x]), %%ymm10\n\t"
        "vbroadcastss 4(%[x]), %%ymm11\n\t"
        "vmovaps 0(%[ne]), %%ymm12\n\t"
        "vmovaps 32(%[ne]), %%ymm13\n\t"
        "vmovaps 64(%[ne]), %%ymm14\n\t"
        "vmovaps 96(%[ne]), %%ymm15\n\t"
        "vbroadcastss 0(%[a]), %%ymm8\n\t"
        "vbroadcastss 32(%[a]), %%ymm9\n\t"
        "vsubps %%ymm10, %%ymm12, %%ymm0\n\t"
        "vsubps %%ymm11, %%ymm12, %%ymm4\n\t"
        "vsubps %%ymm10, %%ymm13, %%ymm1\n\t"
        "vsubps %%ymm11, %%ymm13, %%ymm5\n\t"
        "vsubps %%ymm10, %%ymm14, %%ymm2\n\t"
        "vsubps %%ymm11, %%ymm14, %%ymm6\n\t"
        "vsubps %%ymm10, %%ymm15, %%ymm3\n\t"
        "vsubps %%ymm11, %%ymm15, %%ymm7\n\t"
        "movq $8, %[gc]\n\t"
        "2:\n\t"
        PACK_GROUP(0,8,"")
        PACK_GROUP(8,16,"")
        PACK_GROUP(16,24,"")
        PACK_GROUP(24,0,"addq $128, %[a]\n\t")
        "decq %[gc]\n\t"
        "jnz 2b\n\t"
        "vaddps 0(%[c]), %%ymm0, %%ymm0\n\t"
        "vmovups %%ymm0, 0(%[c])\n\t"
        "vaddps 0(%[d]), %%ymm0, %%ymm0\n\t"
        "vmovups %%ymm0, 0(%[d])\n\t"
        "vaddps 32(%[c]), %%ymm1, %%ymm1\n\t"
        "vmovups %%ymm1, 32(%[c])\n\t"
        "vaddps 32(%[d]), %%ymm1, %%ymm1\n\t"
        "vmovups %%ymm1, 32(%[d])\n\t"
        "vaddps 64(%[c]), %%ymm2, %%ymm2\n\t"
        "vmovups %%ymm2, 64(%[c])\n\t"
        "vaddps 64(%[d]), %%ymm2, %%ymm2\n\t"
        "vmovups %%ymm2, 64(%[d])\n\t"
        "vaddps 96(%[c]), %%ymm3, %%ymm3\n\t"
        "vmovups %%ymm3, 96(%[c])\n\t"
        "vaddps 96(%[d]), %%ymm3, %%ymm3\n\t"
        "vmovups %%ymm3, 96(%[d])\n\t"
        "vaddps 1024(%[c]), %%ymm4, %%ymm4\n\t"
        "vmovups %%ymm4, 1024(%[c])\n\t"
        "vaddps 1024(%[d]), %%ymm4, %%ymm4\n\t"
        "vmovups %%ymm4, 1024(%[d])\n\t"
        "vaddps 1056(%[c]), %%ymm5, %%ymm5\n\t"
        "vmovups %%ymm5, 1056(%[c])\n\t"
        "vaddps 1056(%[d]), %%ymm5, %%ymm5\n\t"
        "vmovups %%ymm5, 1056(%[d])\n\t"
        "vaddps 1088(%[c]), %%ymm6, %%ymm6\n\t"
        "vmovups %%ymm6, 1088(%[c])\n\t"
        "vaddps 1088(%[d]), %%ymm6, %%ymm6\n\t"
        "vmovups %%ymm6, 1088(%[d])\n\t"
        "vaddps 1120(%[c]), %%ymm7, %%ymm7\n\t"
        "vmovups %%ymm7, 1120(%[c])\n\t"
        "vaddps 1120(%[d]), %%ymm7, %%ymm7\n\t"
        "vmovups %%ymm7, 1120(%[d])\n\t"
        "subq $16384, %[b]\n\t"
        "addq $8, %[x]\n\t"
        "addq $2048, %[c]\n\t"
        "addq $2048, %[d]\n\t"
        "decq %[ic]\n\t"
        "jnz 1b\n\t"
        : [ic] "+&r"(ic), [b] "+&r"(b), [x] "+&r"(x), [c] "+&r"(c), [a] "+&r"(a), [d] "+&r"(d), [pf] "+&r"(pf), [gc] "+&r"(gc)
        : [ne] "r"(ne), [pfstep] "r"(pfstep)
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7","ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory");
}
static __attribute__((noinline)) void p128_sub(const float *B,const float *ne,float *C,const float *next,int ldb) {
    unsigned long ic=64; const float *x=xi;float *c=C;
    const float *pf=next?next:B;unsigned long pfstep=next?(unsigned long)ldb*4:0;
    const float *a=A_str2;unsigned long gc=0;
    const float *b=B+32;
__asm__ __volatile__(
        "1:\n\t"
        "prefetcht1 (%[pf])\n\t"
        "addq %[pfstep], %[pf]\n\t"
        "prefetcht1 (%[pf])\n\t"
        "addq %[pfstep], %[pf]\n\t"
        "prefetcht0 0(%[c])\n\t"
        "prefetcht0 64(%[c])\n\t"
        "prefetcht0 1024(%[c])\n\t"
        "prefetcht0 1088(%[c])\n\t"
        "vbroadcastss 0(%[x]), %%ymm10\n\t"
        "vbroadcastss 4(%[x]), %%ymm11\n\t"
        "vmovaps 0(%[ne]), %%ymm12\n\t"
        "vmovaps 32(%[ne]), %%ymm13\n\t"
        "vmovaps 64(%[ne]), %%ymm14\n\t"
        "vmovaps 96(%[ne]), %%ymm15\n\t"
        "vbroadcastss 0(%[a]), %%ymm8\n\t"
        "vbroadcastss 32(%[a]), %%ymm9\n\t"
        "vsubps %%ymm10, %%ymm12, %%ymm0\n\t"
        "vsubps %%ymm11, %%ymm12, %%ymm4\n\t"
        "vsubps %%ymm10, %%ymm13, %%ymm1\n\t"
        "vsubps %%ymm11, %%ymm13, %%ymm5\n\t"
        "vsubps %%ymm10, %%ymm14, %%ymm2\n\t"
        "vsubps %%ymm11, %%ymm14, %%ymm6\n\t"
        "vsubps %%ymm10, %%ymm15, %%ymm3\n\t"
        "vsubps %%ymm11, %%ymm15, %%ymm7\n\t"
        "movq $8, %[gc]\n\t"
        "2:\n\t"
        PACK_GROUP(0,8,"")
        PACK_GROUP(8,16,"")
        PACK_GROUP(16,24,"")
        PACK_GROUP(24,0,"addq $128, %[a]\n\t")
        "decq %[gc]\n\t"
        "jnz 2b\n\t"
        "vmovups 0(%[c]), %%ymm12\n\t"
        "vsubps %%ymm0, %%ymm12, %%ymm0\n\t"
        "vmovups %%ymm0, 0(%[c])\n\t"
        "vmovups 32(%[c]), %%ymm12\n\t"
        "vsubps %%ymm1, %%ymm12, %%ymm1\n\t"
        "vmovups %%ymm1, 32(%[c])\n\t"
        "vmovups 64(%[c]), %%ymm12\n\t"
        "vsubps %%ymm2, %%ymm12, %%ymm2\n\t"
        "vmovups %%ymm2, 64(%[c])\n\t"
        "vmovups 96(%[c]), %%ymm12\n\t"
        "vsubps %%ymm3, %%ymm12, %%ymm3\n\t"
        "vmovups %%ymm3, 96(%[c])\n\t"
        "vmovups 1024(%[c]), %%ymm12\n\t"
        "vsubps %%ymm4, %%ymm12, %%ymm4\n\t"
        "vmovups %%ymm4, 1024(%[c])\n\t"
        "vmovups 1056(%[c]), %%ymm12\n\t"
        "vsubps %%ymm5, %%ymm12, %%ymm5\n\t"
        "vmovups %%ymm5, 1056(%[c])\n\t"
        "vmovups 1088(%[c]), %%ymm12\n\t"
        "vsubps %%ymm6, %%ymm12, %%ymm6\n\t"
        "vmovups %%ymm6, 1088(%[c])\n\t"
        "vmovups 1120(%[c]), %%ymm12\n\t"
        "vsubps %%ymm7, %%ymm12, %%ymm7\n\t"
        "vmovups %%ymm7, 1120(%[c])\n\t"
        "subq $16384, %[b]\n\t"
        "addq $8, %[x]\n\t"
        "addq $2048, %[c]\n\t"
        "decq %[ic]\n\t"
        "jnz 1b\n\t"
        : [ic] "+&r"(ic), [b] "+&r"(b), [x] "+&r"(x), [c] "+&r"(c), [a] "+&r"(a), [pf] "+&r"(pf), [gc] "+&r"(gc)
        : [ne] "r"(ne), [pfstep] "r"(pfstep)
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7","ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory");
}

static __attribute__((noinline)) void wino(const float *A,int la,const float *B,int lb,float *C) {
    const float *a11=A,*a12=A+H,*a21=A+H*la,*a22=a21+H;
    const float *b11=B,*b12=B+H,*b21=B+H*lb,*b22=b21+H;
    float *c11=C,*c12=C+H,*c21=C+H*256,*c22=c21+H;
    prep_a(a11,0,la,COPY,1);
    for(int j=0;j<H;j+=32) {
        prep_b(b11+j,0,lb,Bp,ne,COPY);
        p128_store2(Bp,ne,c11+j,c12+j,j+32<H?b11+j+32:0,lb);
    }
    prep_a(a12,0,la,COPY,1);
    for(int j=0;j<H;j+=32) {
        prep_b(b21+j,0,lb,Bp,ne,COPY);
        p128_add(Bp,ne,c11+j,j+32<H?b21+j+32:0,lb);
    }
    prep_a(a21,a22,la,SUM,1);
    for(int j=0;j<H;j+=32) {
        prep_b(b12+j,b11+j,lb,Y[j/32],ny[j/32],DIFFERENCE);
        p128_store(Y[j/32],ny[j/32],c22+j,j+32<H?b12+j+32:0,lb);
    }
    prep_a(a11,0,la,OLD_MINUS_X,1);
    for(int j=0;j<H;j+=32) {
        prep_b(b22+j,0,lb,Y[j/32],ny[j/32],X_MINUS_OLD);
        p128_dup(Y[j/32],ny[j/32],c12+j,c21+j,j+32<H?b22+j+32:0,lb);
    }
    prep_a(a12,0,la,X_MINUS_OLD,1);
    for(int j=0;j<H;j+=32) {
        prep_b(b22+j,0,lb,Bp,ne,COPY);
        p128_plus(Bp,ne,c12+j,c22+j,j+32<H?b22+j+32:0,lb);
    }
    prep_a(a11,a21,la,DIFFERENCE,1);
    for(int j=0;j<H;j+=32) {
        prep_b(b22+j,b12+j,lb,Bp,ne,DIFFERENCE);
        p128_chain(Bp,ne,c21+j,c22+j,j+32<H?b22+j+32:0,lb);
    }
    prep_a(a22,0,la,COPY,1);
    for(int j=0;j<H;j+=32) {
        prep_b(b21+j,0,lb,Y[j/32],ny[j/32],OLD_MINUS_X);
        p128_sub(Y[j/32],ny[j/32],c21+j,j+32<H?b21+j+32:0,lb);
    }
}

#endif
__attribute__((hot, aligned(64)))
void autoprize_gemm_n256(const float *restrict A,const float *restrict B,float *restrict C,int M,int N,int K) {
#if defined(__AVX2__) && defined(__FMA__)
    if (__builtin_expect(M==256 && N==256 && K==256,1)) { wino(A,256,B,256,C); return; }
#endif
    gemm_fallback(A,B,C,M,N,K);
}
#else
#include <stddef.h>
void autoprize_gemm_n256(const float *restrict A, const float *restrict B, float *restrict C, int M, int N, int K) {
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
