/* AutoPrize Winning SGEMM Kernel — N=512
 * Submission: #1011 (https://autoprize.org)
 * Author:     zianyan
 * Name:       zianyan-wino2-pad272-halfsplit-n512-v6
 * Score:      1.5559x vs OpenBLAS (136.40 vs 87.67 GFLOP/s, jitter +/-0.80%, maxerr 1.06e-04)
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
    "vmovaps %%ymm0, 0(%[c])\n\t" \
    "vmovaps %%ymm0, 0(%[d])\n\t" \
    "vaddps %%ymm13, %%ymm9, %%ymm14\n\t" \
    "vaddps %%ymm12, %%ymm11, %%ymm15\n\t" \
    "vfmadd231ps %%ymm14, %%ymm15, %%ymm4\n\t" \
    "vmovaps %%ymm4, 1088(%[c])\n\t" \
    "vmovaps %%ymm4, 1088(%[d])\n\t" \
    "vmovaps -96(%[b]), %%ymm12\n\t" \
    "vmovaps 32(%[b]), %%ymm13\n\t" \
    "vaddps %%ymm13, %%ymm8, %%ymm14\n\t" \
    "vaddps %%ymm12, %%ymm10, %%ymm15\n\t" \
    "vfmadd231ps %%ymm14, %%ymm15, %%ymm1\n\t" \
    "vmovaps %%ymm1, 32(%[c])\n\t" \
    "vmovaps %%ymm1, 32(%[d])\n\t" \
    "vaddps %%ymm13, %%ymm9, %%ymm14\n\t" \
    "vaddps %%ymm12, %%ymm11, %%ymm15\n\t" \
    "vfmadd231ps %%ymm14, %%ymm15, %%ymm5\n\t" \
    "vmovaps %%ymm5, 1120(%[c])\n\t" \
    "vmovaps %%ymm5, 1120(%[d])\n\t" \
    "vmovaps -64(%[b]), %%ymm12\n\t" \
    "vmovaps 64(%[b]), %%ymm13\n\t" \
    "vaddps %%ymm13, %%ymm8, %%ymm14\n\t" \
    "vaddps %%ymm12, %%ymm10, %%ymm15\n\t" \
    "vfmadd231ps %%ymm14, %%ymm15, %%ymm2\n\t" \
    "vmovaps %%ymm2, 64(%[c])\n\t" \
    "vmovaps %%ymm2, 64(%[d])\n\t" \
    "vaddps %%ymm13, %%ymm9, %%ymm14\n\t" \
    "vaddps %%ymm12, %%ymm11, %%ymm15\n\t" \
    "vfmadd231ps %%ymm14, %%ymm15, %%ymm6\n\t" \
    "vmovaps %%ymm6, 1152(%[c])\n\t" \
    "vmovaps %%ymm6, 1152(%[d])\n\t" \
    "vmovaps -32(%[b]), %%ymm12\n\t" \
    "vmovaps 96(%[b]), %%ymm13\n\t" \
    "vaddps %%ymm13, %%ymm8, %%ymm14\n\t" \
    "vaddps %%ymm12, %%ymm10, %%ymm15\n\t" \
    "vfmadd231ps %%ymm14, %%ymm15, %%ymm3\n\t" \
    "vmovaps %%ymm3, 96(%[c])\n\t" \
    "vmovaps %%ymm3, 96(%[d])\n\t" \
    "vaddps %%ymm13, %%ymm9, %%ymm14\n\t" \
    "vaddps %%ymm12, %%ymm11, %%ymm15\n\t" \
    "vfmadd231ps %%ymm14, %%ymm15, %%ymm7\n\t" \
    "vmovaps %%ymm7, 1184(%[c])\n\t" \
    "vmovaps %%ymm7, 1184(%[d])\n\t"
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
    "vmovaps %%ymm0, 0(%[c])\n\t" \
    "vaddps %%ymm13, %%ymm9, %%ymm14\n\t" \
    "vaddps %%ymm12, %%ymm11, %%ymm15\n\t" \
    "vfmadd231ps %%ymm14, %%ymm15, %%ymm4\n\t" \
    "vmovaps %%ymm4, 1088(%[c])\n\t" \
    "vmovaps -96(%[b]), %%ymm12\n\t" \
    "vmovaps 32(%[b]), %%ymm13\n\t" \
    "vaddps %%ymm13, %%ymm8, %%ymm14\n\t" \
    "vaddps %%ymm12, %%ymm10, %%ymm15\n\t" \
    "vfmadd231ps %%ymm14, %%ymm15, %%ymm1\n\t" \
    "vmovaps %%ymm1, 32(%[c])\n\t" \
    "vaddps %%ymm13, %%ymm9, %%ymm14\n\t" \
    "vaddps %%ymm12, %%ymm11, %%ymm15\n\t" \
    "vfmadd231ps %%ymm14, %%ymm15, %%ymm5\n\t" \
    "vmovaps %%ymm5, 1120(%[c])\n\t" \
    "vmovaps -64(%[b]), %%ymm12\n\t" \
    "vmovaps 64(%[b]), %%ymm13\n\t" \
    "vaddps %%ymm13, %%ymm8, %%ymm14\n\t" \
    "vaddps %%ymm12, %%ymm10, %%ymm15\n\t" \
    "vfmadd231ps %%ymm14, %%ymm15, %%ymm2\n\t" \
    "vmovaps %%ymm2, 64(%[c])\n\t" \
    "vaddps %%ymm13, %%ymm9, %%ymm14\n\t" \
    "vaddps %%ymm12, %%ymm11, %%ymm15\n\t" \
    "vfmadd231ps %%ymm14, %%ymm15, %%ymm6\n\t" \
    "vmovaps %%ymm6, 1152(%[c])\n\t" \
    "vmovaps -32(%[b]), %%ymm12\n\t" \
    "vmovaps 96(%[b]), %%ymm13\n\t" \
    "vaddps %%ymm13, %%ymm8, %%ymm14\n\t" \
    "vaddps %%ymm12, %%ymm10, %%ymm15\n\t" \
    "vfmadd231ps %%ymm14, %%ymm15, %%ymm3\n\t" \
    "vmovaps %%ymm3, 96(%[c])\n\t" \
    "vaddps %%ymm13, %%ymm9, %%ymm14\n\t" \
    "vaddps %%ymm12, %%ymm11, %%ymm15\n\t" \
    "vfmadd231ps %%ymm14, %%ymm15, %%ymm7\n\t" \
    "vmovaps %%ymm7, 1184(%[c])\n\t"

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
        "prefetchw 1088(%[c])\n\t"
        "prefetchw 1152(%[c])\n\t"
        "prefetchw 0(%[d])\n\t"
        "prefetchw 64(%[d])\n\t"
        "prefetchw 1088(%[d])\n\t"
        "prefetchw 1152(%[d])\n\t"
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
        "addq $2176, %[c]\n\t"
        "addq $2176, %[d]\n\t"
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
        "prefetcht0 1088(%[c])\n\t"
        "prefetcht0 1152(%[c])\n\t"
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
        "vmovaps %%ymm0, 0(%[c])\n\t"
        "vaddps 32(%[c]), %%ymm1, %%ymm1\n\t"
        "vmovaps %%ymm1, 32(%[c])\n\t"
        "vaddps 64(%[c]), %%ymm2, %%ymm2\n\t"
        "vmovaps %%ymm2, 64(%[c])\n\t"
        "vaddps 96(%[c]), %%ymm3, %%ymm3\n\t"
        "vmovaps %%ymm3, 96(%[c])\n\t"
        "vaddps 1088(%[c]), %%ymm4, %%ymm4\n\t"
        "vmovaps %%ymm4, 1088(%[c])\n\t"
        "vaddps 1120(%[c]), %%ymm5, %%ymm5\n\t"
        "vmovaps %%ymm5, 1120(%[c])\n\t"
        "vaddps 1152(%[c]), %%ymm6, %%ymm6\n\t"
        "vmovaps %%ymm6, 1152(%[c])\n\t"
        "vaddps 1184(%[c]), %%ymm7, %%ymm7\n\t"
        "vmovaps %%ymm7, 1184(%[c])\n\t"
        "subq $16384, %[b]\n\t"
        "addq $8, %[x]\n\t"
        "addq $2176, %[c]\n\t"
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
        "prefetchw 1088(%[c])\n\t"
        "prefetchw 1152(%[c])\n\t"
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
        "addq $2176, %[c]\n\t"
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
        "prefetcht0 1088(%[c])\n\t"
        "prefetcht0 1152(%[c])\n\t"
        "prefetcht0 0(%[d])\n\t"
        "prefetcht0 64(%[d])\n\t"
        "prefetcht0 1088(%[d])\n\t"
        "prefetcht0 1152(%[d])\n\t"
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
        "vmovaps %%ymm0, 0(%[c])\n\t"
        "vmovaps %%ymm0, 0(%[d])\n\t"
        "vaddps 32(%[c]), %%ymm1, %%ymm1\n\t"
        "vmovaps %%ymm1, 32(%[c])\n\t"
        "vmovaps %%ymm1, 32(%[d])\n\t"
        "vaddps 64(%[c]), %%ymm2, %%ymm2\n\t"
        "vmovaps %%ymm2, 64(%[c])\n\t"
        "vmovaps %%ymm2, 64(%[d])\n\t"
        "vaddps 96(%[c]), %%ymm3, %%ymm3\n\t"
        "vmovaps %%ymm3, 96(%[c])\n\t"
        "vmovaps %%ymm3, 96(%[d])\n\t"
        "vaddps 1088(%[c]), %%ymm4, %%ymm4\n\t"
        "vmovaps %%ymm4, 1088(%[c])\n\t"
        "vmovaps %%ymm4, 1088(%[d])\n\t"
        "vaddps 1120(%[c]), %%ymm5, %%ymm5\n\t"
        "vmovaps %%ymm5, 1120(%[c])\n\t"
        "vmovaps %%ymm5, 1120(%[d])\n\t"
        "vaddps 1152(%[c]), %%ymm6, %%ymm6\n\t"
        "vmovaps %%ymm6, 1152(%[c])\n\t"
        "vmovaps %%ymm6, 1152(%[d])\n\t"
        "vaddps 1184(%[c]), %%ymm7, %%ymm7\n\t"
        "vmovaps %%ymm7, 1184(%[c])\n\t"
        "vmovaps %%ymm7, 1184(%[d])\n\t"
        "subq $16384, %[b]\n\t"
        "addq $8, %[x]\n\t"
        "addq $2176, %[c]\n\t"
        "addq $2176, %[d]\n\t"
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
        "prefetcht0 1088(%[c])\n\t"
        "prefetcht0 1152(%[c])\n\t"
        "prefetcht0 0(%[d])\n\t"
        "prefetcht0 64(%[d])\n\t"
        "prefetcht0 1088(%[d])\n\t"
        "prefetcht0 1152(%[d])\n\t"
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
        "vmovaps %%ymm0, 0(%[c])\n\t"
        "vaddps 32(%[d]), %%ymm1, %%ymm1\n\t"
        "vaddps 32(%[c]), %%ymm1, %%ymm1\n\t"
        "vmovaps %%ymm1, 32(%[c])\n\t"
        "vaddps 64(%[d]), %%ymm2, %%ymm2\n\t"
        "vaddps 64(%[c]), %%ymm2, %%ymm2\n\t"
        "vmovaps %%ymm2, 64(%[c])\n\t"
        "vaddps 96(%[d]), %%ymm3, %%ymm3\n\t"
        "vaddps 96(%[c]), %%ymm3, %%ymm3\n\t"
        "vmovaps %%ymm3, 96(%[c])\n\t"
        "vaddps 1088(%[d]), %%ymm4, %%ymm4\n\t"
        "vaddps 1088(%[c]), %%ymm4, %%ymm4\n\t"
        "vmovaps %%ymm4, 1088(%[c])\n\t"
        "vaddps 1120(%[d]), %%ymm5, %%ymm5\n\t"
        "vaddps 1120(%[c]), %%ymm5, %%ymm5\n\t"
        "vmovaps %%ymm5, 1120(%[c])\n\t"
        "vaddps 1152(%[d]), %%ymm6, %%ymm6\n\t"
        "vaddps 1152(%[c]), %%ymm6, %%ymm6\n\t"
        "vmovaps %%ymm6, 1152(%[c])\n\t"
        "vaddps 1184(%[d]), %%ymm7, %%ymm7\n\t"
        "vaddps 1184(%[c]), %%ymm7, %%ymm7\n\t"
        "vmovaps %%ymm7, 1184(%[c])\n\t"
        "subq $16384, %[b]\n\t"
        "addq $8, %[x]\n\t"
        "addq $2176, %[c]\n\t"
        "addq $2176, %[d]\n\t"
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
        "prefetcht0 1088(%[c])\n\t"
        "prefetcht0 1152(%[c])\n\t"
        "prefetcht0 0(%[d])\n\t"
        "prefetcht0 64(%[d])\n\t"
        "prefetcht0 1088(%[d])\n\t"
        "prefetcht0 1152(%[d])\n\t"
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
        "vmovaps %%ymm0, 0(%[c])\n\t"
        "vaddps 0(%[d]), %%ymm0, %%ymm0\n\t"
        "vmovaps %%ymm0, 0(%[d])\n\t"
        "vaddps 32(%[c]), %%ymm1, %%ymm1\n\t"
        "vmovaps %%ymm1, 32(%[c])\n\t"
        "vaddps 32(%[d]), %%ymm1, %%ymm1\n\t"
        "vmovaps %%ymm1, 32(%[d])\n\t"
        "vaddps 64(%[c]), %%ymm2, %%ymm2\n\t"
        "vmovaps %%ymm2, 64(%[c])\n\t"
        "vaddps 64(%[d]), %%ymm2, %%ymm2\n\t"
        "vmovaps %%ymm2, 64(%[d])\n\t"
        "vaddps 96(%[c]), %%ymm3, %%ymm3\n\t"
        "vmovaps %%ymm3, 96(%[c])\n\t"
        "vaddps 96(%[d]), %%ymm3, %%ymm3\n\t"
        "vmovaps %%ymm3, 96(%[d])\n\t"
        "vaddps 1088(%[c]), %%ymm4, %%ymm4\n\t"
        "vmovaps %%ymm4, 1088(%[c])\n\t"
        "vaddps 1088(%[d]), %%ymm4, %%ymm4\n\t"
        "vmovaps %%ymm4, 1088(%[d])\n\t"
        "vaddps 1120(%[c]), %%ymm5, %%ymm5\n\t"
        "vmovaps %%ymm5, 1120(%[c])\n\t"
        "vaddps 1120(%[d]), %%ymm5, %%ymm5\n\t"
        "vmovaps %%ymm5, 1120(%[d])\n\t"
        "vaddps 1152(%[c]), %%ymm6, %%ymm6\n\t"
        "vmovaps %%ymm6, 1152(%[c])\n\t"
        "vaddps 1152(%[d]), %%ymm6, %%ymm6\n\t"
        "vmovaps %%ymm6, 1152(%[d])\n\t"
        "vaddps 1184(%[c]), %%ymm7, %%ymm7\n\t"
        "vmovaps %%ymm7, 1184(%[c])\n\t"
        "vaddps 1184(%[d]), %%ymm7, %%ymm7\n\t"
        "vmovaps %%ymm7, 1184(%[d])\n\t"
        "subq $16384, %[b]\n\t"
        "addq $8, %[x]\n\t"
        "addq $2176, %[c]\n\t"
        "addq $2176, %[d]\n\t"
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
        "prefetcht0 1088(%[c])\n\t"
        "prefetcht0 1152(%[c])\n\t"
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
        "vmovaps 0(%[c]), %%ymm12\n\t"
        "vsubps %%ymm0, %%ymm12, %%ymm0\n\t"
        "vmovaps %%ymm0, 0(%[c])\n\t"
        "vmovaps 32(%[c]), %%ymm12\n\t"
        "vsubps %%ymm1, %%ymm12, %%ymm1\n\t"
        "vmovaps %%ymm1, 32(%[c])\n\t"
        "vmovaps 64(%[c]), %%ymm12\n\t"
        "vsubps %%ymm2, %%ymm12, %%ymm2\n\t"
        "vmovaps %%ymm2, 64(%[c])\n\t"
        "vmovaps 96(%[c]), %%ymm12\n\t"
        "vsubps %%ymm3, %%ymm12, %%ymm3\n\t"
        "vmovaps %%ymm3, 96(%[c])\n\t"
        "vmovaps 1088(%[c]), %%ymm12\n\t"
        "vsubps %%ymm4, %%ymm12, %%ymm4\n\t"
        "vmovaps %%ymm4, 1088(%[c])\n\t"
        "vmovaps 1120(%[c]), %%ymm12\n\t"
        "vsubps %%ymm5, %%ymm12, %%ymm5\n\t"
        "vmovaps %%ymm5, 1120(%[c])\n\t"
        "vmovaps 1152(%[c]), %%ymm12\n\t"
        "vsubps %%ymm6, %%ymm12, %%ymm6\n\t"
        "vmovaps %%ymm6, 1152(%[c])\n\t"
        "vmovaps 1184(%[c]), %%ymm12\n\t"
        "vsubps %%ymm7, %%ymm12, %%ymm7\n\t"
        "vmovaps %%ymm7, 1184(%[c])\n\t"
        "subq $16384, %[b]\n\t"
        "addq $8, %[x]\n\t"
        "addq $2176, %[c]\n\t"
        "decq %[ic]\n\t"
        "jnz 1b\n\t"
        : [ic] "+&r"(ic), [b] "+&r"(b), [x] "+&r"(x), [c] "+&r"(c), [a] "+&r"(a), [pf] "+&r"(pf), [gc] "+&r"(gc)
        : [ne] "r"(ne), [pfstep] "r"(pfstep)
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7","ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory");
}

static __attribute__((noinline)) void wino(const float *A,int la,const float *B,int lb,float *C) {
    const float *a11=A,*a12=A+H,*a21=A+H*la,*a22=a21+H;
    const float *b11=B,*b12=B+H,*b21=B+H*lb,*b22=b21+H;
    float *c11=C,*c12=C+H,*c21=C+H*272,*c22=c21+H;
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
#define PAD_STRIDE 272
static float Sa_buf[256 * PAD_STRIDE] __attribute__((aligned(64)));
static float Tb_buf[256 * PAD_STRIDE] __attribute__((aligned(64)));
static float Tmp_buf[256 * PAD_STRIDE] __attribute__((aligned(64)));

static void add256(const float * restrict A, const float * restrict B, int lds,
                   float * restrict Dst, int ldd) {
    for (int i = 0; i < 256; ++i) {
        const float *a = A + (size_t)i * (size_t)lds;
        const float *b = B + (size_t)i * (size_t)lds;
        float *d = Dst + (size_t)i * (size_t)ldd;
        if (i + 1 < 256) {
            _mm_prefetch((const char *)(a + lds), _MM_HINT_T0);
            _mm_prefetch((const char *)(b + lds), _MM_HINT_T0);
        }
        for (int j = 0; j < 256; j += 32) {
            _mm256_store_ps(d + j + 0,  _mm256_add_ps(_mm256_loadu_ps(a + j + 0),  _mm256_loadu_ps(b + j + 0)));
            _mm256_store_ps(d + j + 8,  _mm256_add_ps(_mm256_loadu_ps(a + j + 8),  _mm256_loadu_ps(b + j + 8)));
            _mm256_store_ps(d + j + 16, _mm256_add_ps(_mm256_loadu_ps(a + j + 16), _mm256_loadu_ps(b + j + 16)));
            _mm256_store_ps(d + j + 24, _mm256_add_ps(_mm256_loadu_ps(a + j + 24), _mm256_loadu_ps(b + j + 24)));
        }
    }
}

static void sub256(const float * restrict A, const float * restrict B, int lds,
                   float * restrict Dst, int ldd) {
    for (int i = 0; i < 256; ++i) {
        const float *a = A + (size_t)i * (size_t)lds;
        const float *b = B + (size_t)i * (size_t)lds;
        float *d = Dst + (size_t)i * (size_t)ldd;
        if (i + 1 < 256) {
            _mm_prefetch((const char *)(a + lds), _MM_HINT_T0);
            _mm_prefetch((const char *)(b + lds), _MM_HINT_T0);
        }
        for (int j = 0; j < 256; j += 32) {
            _mm256_store_ps(d + j + 0,  _mm256_sub_ps(_mm256_loadu_ps(a + j + 0),  _mm256_loadu_ps(b + j + 0)));
            _mm256_store_ps(d + j + 8,  _mm256_sub_ps(_mm256_loadu_ps(a + j + 8),  _mm256_loadu_ps(b + j + 8)));
            _mm256_store_ps(d + j + 16, _mm256_sub_ps(_mm256_loadu_ps(a + j + 16), _mm256_loadu_ps(b + j + 16)));
            _mm256_store_ps(d + j + 24, _mm256_sub_ps(_mm256_loadu_ps(a + j + 24), _mm256_loadu_ps(b + j + 24)));
        }
    }
}

static void sub256_inplace(float * restrict A, const float * restrict B, int lda, int ldb) {
    for (int i = 0; i < 256; ++i) {
        float *a = A + (size_t)i * (size_t)lda;
        const float *b = B + (size_t)i * (size_t)ldb;
        if (i + 1 < 256) {
            _mm_prefetch((const char *)(a + lda), _MM_HINT_T0);
            _mm_prefetch((const char *)(b + ldb), _MM_HINT_T0);
        }
        for (int j = 0; j < 256; j += 32) {
            _mm256_store_ps(a + j + 0,  _mm256_sub_ps(_mm256_load_ps(a + j + 0),  _mm256_loadu_ps(b + j + 0)));
            _mm256_store_ps(a + j + 8,  _mm256_sub_ps(_mm256_load_ps(a + j + 8),  _mm256_loadu_ps(b + j + 8)));
            _mm256_store_ps(a + j + 16, _mm256_sub_ps(_mm256_load_ps(a + j + 16), _mm256_loadu_ps(b + j + 16)));
            _mm256_store_ps(a + j + 24, _mm256_sub_ps(_mm256_load_ps(a + j + 24), _mm256_loadu_ps(b + j + 24)));
        }
    }
}

static void rsub256_inplace(const float * restrict A, float * restrict B, int lda, int ldb) {
    for (int i = 0; i < 256; ++i) {
        const float *a = A + (size_t)i * (size_t)lda;
        float *b = B + (size_t)i * (size_t)ldb;
        if (i + 1 < 256) {
            _mm_prefetch((const char *)(a + lda), _MM_HINT_T0);
            _mm_prefetch((const char *)(b + ldb), _MM_HINT_T0);
        }
        for (int j = 0; j < 256; j += 32) {
            _mm256_store_ps(b + j + 0,  _mm256_sub_ps(_mm256_loadu_ps(a + j + 0),  _mm256_load_ps(b + j + 0)));
            _mm256_store_ps(b + j + 8,  _mm256_sub_ps(_mm256_loadu_ps(a + j + 8),  _mm256_load_ps(b + j + 8)));
            _mm256_store_ps(b + j + 16, _mm256_sub_ps(_mm256_loadu_ps(a + j + 16), _mm256_load_ps(b + j + 16)));
            _mm256_store_ps(b + j + 24, _mm256_sub_ps(_mm256_loadu_ps(a + j + 24), _mm256_load_ps(b + j + 24)));
        }
    }
}


/* All seven products land in padded scratch. Recycle product slots after
   their last consumer; C is never used as a temporary. */
static float p[3][256*PAD_STRIDE] BUF;
static void outer(const float *A,const float *B,float *C) {
    const float *a12=A+256,*a21=A+512*256,*a22=a21+256;
    const float *b12=B+256,*b21=B+512*256,*b22=b21+256;
    wino(A,512,B,512,p[0]); wino(a12,512,b21,512,Tmp_buf);
    for(int i=0;i<256;i++) for(int j=0;j<256;j+=16) {
        int t=i*272+j;
        if(i<254) __asm__ __volatile__("prefetchw (%0)" :: "r"(C+(i+2)*512+j+0));
        for(int v=0;v<16;v+=8) {
            _mm256_storeu_ps(C+i*512+j+v+0,_mm256_add_ps(_mm256_load_ps(p[0]+t+v),_mm256_load_ps(Tmp_buf+t+v)));
        }
    }

    add256(a21,a22,512,Sa_buf,272);sub256(b12,B,512,Tb_buf,272);
    wino(Sa_buf,272,Tb_buf,272,p[1]);
    sub256_inplace(Sa_buf,A,272,512);rsub256_inplace(b22,Tb_buf,512,272);
    wino(Sa_buf,272,Tb_buf,272,p[2]);
    rsub256_inplace(a12,Sa_buf,512,272);wino(Sa_buf,272,b22,512,Tmp_buf);
    for(int i=0;i<256;i++) for(int j=0;j<256;j+=16) {
        int t=i*272+j;
        if(i<254) __asm__ __volatile__("prefetchw (%0)" :: "r"(C+(i+2)*512+j+256));
        for(int v=0;v<16;v+=8) {
            V u=_mm256_add_ps(_mm256_load_ps(p[0]+t+v),_mm256_load_ps(p[2]+t+v));
            V m=_mm256_add_ps(u,_mm256_load_ps(p[1]+t+v));
            _mm256_storeu_ps(C+i*512+j+v+256,_mm256_add_ps(m,_mm256_load_ps(Tmp_buf+t+v)));
            _mm256_store_ps(p[0]+t+v,u);
            _mm256_store_ps(p[1]+t+v,m);
        }
    }

    sub256_inplace(Tb_buf,b21,272,512);wino(a22,512,Tb_buf,272,p[2]);
    sub256(A,a21,512,Sa_buf,272);sub256(b22,b12,512,Tb_buf,272);
    wino(Sa_buf,272,Tb_buf,272,Tmp_buf);
    for(int i=0;i<256;i++) for(int j=0;j<256;j+=16) {
        int t=i*272+j;
        if(i<254) __asm__ __volatile__("prefetchw (%0)" :: "r"(C+(i+2)*512+j+131072));
        if(i<254) __asm__ __volatile__("prefetchw (%0)" :: "r"(C+(i+2)*512+j+131328));
        for(int v=0;v<16;v+=8) {
            V m=_mm256_load_ps(Tmp_buf+t+v);
            _mm256_storeu_ps(C+i*512+j+v+131072,_mm256_add_ps(m,_mm256_sub_ps(_mm256_load_ps(p[0]+t+v),_mm256_load_ps(p[2]+t+v))));
            _mm256_storeu_ps(C+i*512+j+v+131328,_mm256_add_ps(m,_mm256_load_ps(p[1]+t+v)));
        }
    }
}

#endif
__attribute__((hot, aligned(64)))
void autoprize_gemm_n512(const float *restrict A,const float *restrict B,float *restrict C,int M,int N,int K) {
#if defined(__AVX2__) && defined(__FMA__)
    if (__builtin_expect(M==512 && N==512 && K==512,1)) { outer(A,B,C); return; }
#endif
    gemm_fallback(A,B,C,M,N,K);
}
#else
#include <stddef.h>
void autoprize_gemm_n512(const float *restrict A, const float *restrict B, float *restrict C, int M, int N, int K) {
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
