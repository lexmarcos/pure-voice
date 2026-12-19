/* Engine kernels: backbone (bidirectional Qwen3), MaskGIT scoring/selection and DAC decoder. See src/kernels.h.
 * The math follows PyTorch's operation order wherever it changes the f32 result (log_softmax, SiLU, Snake, Gumbel):
 * the f32 model must produce the same tokens as bench/ref_omnivoice.py, up to numerical ties. */
#include "kernels.h"

#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

#define D PV_D
#define FULL 0xffffffffu

template <typename T> __device__ __forceinline__ T cvt(float x);
template <> __device__ __forceinline__ float cvt<float>(float x) { return x; }
template <> __device__ __forceinline__ __half cvt<__half>(float x) { return __float2half_rn(x); }
__device__ __forceinline__ float tof(float x) { return x; }
__device__ __forceinline__ float tof(__half x) { return __half2float(x); }

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(FULL, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(FULL, v, o));
    return v;
}

/* ------------------------------------------------------------------------------------------------------------ */
/* Embeddings                                                                                                   */
/* ------------------------------------------------------------------------------------------------------------ */
__global__ void embed_audio_k(const float *aemb, const int *codes, int R, float *out) {
    int r = blockIdx.x, j = threadIdx.x * 4;
    float4 acc = make_float4(0, 0, 0, 0);
    for (int c = 0; c < PV_C; c++) {
        float4 e = *(const float4 *)(aemb + (size_t)(c * PV_V + codes[r * PV_C + c]) * D + j);
        acc.x += e.x, acc.y += e.y, acc.z += e.z, acc.w += e.w;
    }
    *(float4 *)(out + (size_t)r * D + j) = acc;
}

__global__ void embed_k(const float *stat, int ns, const float *aemb, const int *tok, int Sc, float *h) {
    int r = blockIdx.x, j = threadIdx.x * 4;
    float4 acc;
    if (r < ns) {
        acc = *(const float4 *)(stat + (size_t)r * D + j);
    } else {
        int p = r < Sc ? r - ns : r - Sc;
        acc = make_float4(0, 0, 0, 0);
        for (int c = 0; c < PV_C; c++) {
            float4 e = *(const float4 *)(aemb + (size_t)(c * PV_V + tok[p * PV_C + c]) * D + j);
            acc.x += e.x, acc.y += e.y, acc.z += e.z, acc.w += e.w;
        }
    }
    *(float4 *)(h + (size_t)r * D + j) = acc;
}

__device__ __forceinline__ float2 ld2(const float *p) { return *(const float2 *)p; }
__device__ __forceinline__ float2 ld2(const __half *p) { return __half22float2(*(const __half2 *)p); }
__device__ __forceinline__ void st2(float *p, float a, float b) { *(float2 *)p = make_float2(a, b); }
__device__ __forceinline__ void st2(__half *p, float a, float b) { *(__half2 *)p = __floats2half2_rn(a, b); }
__device__ __forceinline__ void st4(float *p, float a, float b, float c, float d) {
    *(float4 *)p = make_float4(a, b, c, d);
}
__device__ __forceinline__ void st4(__half *p, float a, float b, float c, float d) {
    __half2 h0 = __floats2half2_rn(a, b), h1 = __floats2half2_rn(c, d);
    *(uint2 *)p = make_uint2(*(uint32_t *)&h0, *(uint32_t *)&h1);
}

/* ------------------------------------------------------------------------------------------------------------ */
/* RMSNorm (D = 1024): one warp per row                                                                         */
/* ------------------------------------------------------------------------------------------------------------ */
template <typename T>
__global__ void __launch_bounds__(256) rmsnorm_k(const float *x, const float *w, int rows, T *y) {
    int r = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= rows) return;
    const float4 *xr = (const float4 *)(x + (size_t)r * D);
    float4 v[8];
    float ss = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        v[i] = xr[lane + 32 * i];
        ss += v[i].x * v[i].x + v[i].y * v[i].y + v[i].z * v[i].z + v[i].w * v[i].w;
    }
    float inv = rsqrtf(warp_sum(ss) / D + 1e-6f);
#pragma unroll
    for (int i = 0; i < 8; i++) {
        int j = (lane + 32 * i) * 4;
        float4 g = *(const float4 *)(w + j);
        st4(y + (size_t)r * D + j, v[i].x * inv * g.x, v[i].y * inv * g.y, v[i].z * inv * g.z, v[i].w * inv * g.w);
    }
}

/* ------------------------------------------------------------------------------------------------------------ */
/* RoPE table [Sc][64] (cos, sin) and QK-norm + RoPE: one warp per (row, head). Lane l holds dimensions         */
/* 2l, 2l+1, 64+2l, 65+2l so the rotate_half pair (d, d + 64) stays in the same lane. V stays in qkv[:, 3072:]. */
/* ------------------------------------------------------------------------------------------------------------ */
__global__ void rope_init_k(const float *inv, int Sc, float2 *rope) {
    int pos = blockIdx.x * 4 + (threadIdx.x >> 6), d = threadIdx.x & 63;
    if (pos >= Sc) return;
    float f = (float)pos * inv[d];
    rope[(size_t)pos * 64 + d] = make_float2(cosf(f), sinf(f));
}

template <typename T, typename I>
__global__ void __launch_bounds__(256) qkv_k(const I *qkv, int M, int Sc, const float *qn, const float *kn,
                                             const float2 *rope, T *Q, T *K) {
    int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const I *row = qkv + (size_t)r * 4096;
    int pos = r < Sc ? r : r - Sc;
    int i0 = 2 * lane, i1 = 64 + 2 * lane;
    const float2 *rp = rope + (size_t)pos * 64;
    float2 cs0 = rp[i0], cs1 = rp[i0 + 1];
    float c0 = cs0.x, s0 = cs0.y, c1 = cs1.x, s1 = cs1.y;
#pragma unroll
    for (int hh = warp; hh < 24; hh += 8) { /* 0-15 q, 16-23 k (v stays in qkv[:, 3072:]) */
        const I *src = row + hh * 128;
        float2 a = ld2(src + i0), b = ld2(src + i1);
        const float *w = hh < 16 ? qn : kn;
        float ss = warp_sum(a.x * a.x + a.y * a.y + b.x * b.x + b.y * b.y);
        float rs = rsqrtf(ss / 128 + 1e-6f);
        float2 w0 = *(const float2 *)(w + i0), w1 = *(const float2 *)(w + i1);
        float x0 = a.x * rs * w0.x, x1 = a.y * rs * w0.y, y0 = b.x * rs * w1.x, y1 = b.y * rs * w1.y;
        T *o = hh < 16 ? Q + (size_t)r * 2048 + hh * 128 : K + (size_t)r * 1024 + (hh - 16) * 128;
        st2(o + i0, __fadd_rn(__fmul_rn(x0, c0), __fmul_rn(-y0, s0)),
            __fadd_rn(__fmul_rn(x1, c1), __fmul_rn(-y1, s1)));
        st2(o + i1, __fadd_rn(__fmul_rn(y0, c0), __fmul_rn(x0, s0)),
            __fadd_rn(__fmul_rn(y1, c1), __fmul_rn(x1, s1)));
    }
}

/* ------------------------------------------------------------------------------------------------------------ */
/* f32 attention (fidelity model): 8 query rows of one head per block, full score rows in smem.                 */
/* ------------------------------------------------------------------------------------------------------------ */
#define AF_R 8
__global__ void __launch_bounds__(128) attn_f32_k(const float *Q, const float *K, const float *V, int Sc, int T,
                                                  int groups_c, float *O) {
    extern __shared__ float smf[];
    float *sq = smf, *sc = smf + AF_R * 128;
    int h = blockIdx.y, kvh = h >> 1, g = blockIdx.x;
    int seg0, L, q0;
    if (g < groups_c) seg0 = 0, L = Sc, q0 = g * AF_R;
    else seg0 = Sc, L = T, q0 = (g - groups_c) * AF_R;
    int nq = min(AF_R, L - q0), tid = threadIdx.x;
    for (int i = tid; i < AF_R * 128; i += 128) {
        int r = i >> 7;
        sq[i] = r < nq ? Q[(size_t)(seg0 + q0 + r) * 2048 + h * 128 + (i & 127)] : 0.f;
    }
    __syncthreads();
    const float scale = sqrtf(128.f);
    for (int j = tid; j < L; j += 128) {
        const float4 *kr = (const float4 *)(K + (size_t)(seg0 + j) * 1024 + kvh * 128);
        float acc[AF_R] = {0};
        for (int d = 0; d < 32; d++) {
            float4 k4 = kr[d];
#pragma unroll
            for (int r = 0; r < AF_R; r++) {
                const float *q = sq + r * 128 + 4 * d;
                acc[r] += q[0] * k4.x + q[1] * k4.y + q[2] * k4.z + q[3] * k4.w;
            }
        }
#pragma unroll
        for (int r = 0; r < AF_R; r++) sc[r * L + j] = acc[r] / scale;
    }
    __syncthreads();
    /* softmax: warp w normalizes rows w and w + 4 */
    int warp = tid >> 5, lane = tid & 31;
    for (int r = warp; r < nq; r += 4) {
        float *s = sc + r * L, m = -INFINITY, sum = 0;
        for (int j = lane; j < L; j += 32) m = fmaxf(m, s[j]);
        m = warp_max(m);
        for (int j = lane; j < L; j += 32) {
            float e = expf(s[j] - m);
            s[j] = e;
            sum += e;
        }
        sum = warp_sum(sum);
        for (int j = lane; j < L; j += 32) s[j] /= sum;
    }
    __syncthreads();
    float acc[AF_R] = {0};
    for (int j = 0; j < L; j++) {
        float v = V[(size_t)(seg0 + j) * 4096 + 3072 + kvh * 128 + tid];
#pragma unroll
        for (int r = 0; r < AF_R; r++) acc[r] += sc[r * L + j] * v;
    }
    for (int r = 0; r < nq; r++) O[(size_t)(seg0 + q0 + r) * 2048 + h * 128 + tid] = acc[r];
}

/* ------------------------------------------------------------------------------------------------------------ */
/* f16 attention (flash, mma.sync m16n8k16, f32 accumulation). Block: 64 queries of one head, 4 warps of 16     */
/* rows; keys in blocks of 64 with two-stage cp.async. [64][128] f16 tiles with the 16 B chunk XOR-swizzled     */
/* by (row & 7): bank-conflict-free ldmatrix.                                                                   */
/* ------------------------------------------------------------------------------------------------------------ */
__device__ __forceinline__ uint32_t smem_u32(const void *p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ int swz(int row, int ch) { return row * 128 + ((ch ^ (row & 7)) << 3); }
__device__ __forceinline__ void cp_async16(void *dst, const void *src, bool ok) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_u32(dst)), "l"(src), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ void ldm4(uint32_t r[4], const void *p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldm4t(uint32_t r[4], const void *p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_u32(p)));
}
__device__ __forceinline__ void mma16816(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma16816_f16(uint32_t c[2], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(c[0]), "+r"(c[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
    __half2 v = __floats2half2_rn(lo, hi);
    return *(uint32_t *)&v;
}
__device__ __forceinline__ float2 unpack_h2(uint32_t u) {
    __half2 v;
    memcpy(&v, &u, sizeof v);
    return __half22float2(v);
}

/* 3 tiles of [64][128] f16 = 48 KB -> 2 blocks/SM on sm_86 with 100 KB SMEM carveout.
   GQA 2:1: one block processes 32 queries of BOTH heads (2*kvh, 2*kvh+1) sharing one K/V tile load.
   Grid dim3(8, tiles_c + tiles_u) launches all long conditional tiles first (LPT). V is read from qkv[:, 3072:]. */
#define FA_SMEM (3 * 64 * 128 * 2)
__global__ void __launch_bounds__(128, 2) attn_f16_k(const __half *Q, const __half *K, const __half *qkv, int Sc, int T,
                                                     int tiles_c, __half *O) {
    extern __shared__ __align__(128) unsigned char smraw[];
    __half *buf0 = (__half *)smraw, *buf1 = buf0 + 64 * 128, *buf2 = buf1 + 64 * 128;
    const int kvh = blockIdx.x, tb = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int subh = warp >> 1, h = kvh * 2 + subh, w_in_h = warp & 1;
    int seg0, L, q0;
    if (tb < tiles_c) seg0 = 0, L = Sc, q0 = tb * 32;
    else seg0 = Sc, L = T, q0 = (tb - tiles_c) * 32;

    for (int i = tid; i < 64 * 16; i += 128) {
        int r = i >> 4, ch = i & 15, sh = r >> 5, qr = q0 + (r & 31);
        bool ok = qr < L;
        cp_async16(buf0 + swz(r, ch), Q + (size_t)(seg0 + (ok ? qr : 0)) * 2048 + (kvh * 2 + sh) * 128 + ch * 8, ok);
    }
    auto load_k = [&](__half *dst, int kt) {
        for (int i = tid; i < 64 * 16; i += 128) {
            int r = i >> 4, ch = i & 15, kr = kt * 64 + r;
            bool ok = kr < L;
            cp_async16(dst + swz(r, ch), K + (size_t)(seg0 + (ok ? kr : 0)) * 1024 + kvh * 128 + ch * 8, ok);
        }
    };
    auto load_v = [&](__half *dst, int kt) {
        for (int i = tid; i < 64 * 16; i += 128) {
            int r = i >> 4, ch = i & 15, kr = kt * 64 + r;
            bool ok = kr < L;
            cp_async16(dst + swz(r, ch), qkv + (size_t)(seg0 + (ok ? kr : 0)) * 4096 + 3072 + kvh * 128 + ch * 8, ok);
        }
    };
    load_k(buf1, 0);
    cp_commit();
    cp_wait<0>();
    __syncthreads();

    uint32_t qa[8][4];
#pragma unroll
    for (int kk = 0; kk < 8; kk++) ldm4(qa[kk], buf0 + swz(warp * 16 + (lane & 15), kk * 2 + (lane >> 4)));
    __syncthreads(); /* buf0 is now free for V tiles */

    const int nkt = (L + 63) / 64, g = lane >> 2, t4 = lane & 3;
    const float sl2 = 0.12751743074f; /* log2(e) / sqrt(128) */
    float o[16][4], m0 = -INFINITY, m1 = -INFINITY, l0 = 0, l1 = 0;
#pragma unroll
    for (int j = 0; j < 16; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0;

    for (int kt = 0; kt < nkt; kt++) {
        __half *kcur = (kt & 1) ? buf2 : buf1;
        __half *knxt = (kt & 1) ? buf1 : buf2;
        load_v(buf0, kt);
        cp_commit();

        float s[8][4];
#pragma unroll
        for (int j = 0; j < 8; j++) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0;
#pragma unroll
        for (int kk = 0; kk < 8; kk++) {
#pragma unroll
            for (int np = 0; np < 4; np++) {
                uint32_t b[4];
                ldm4(b, kcur + swz(16 * np + (lane & 7) + ((lane >> 4) << 3), kk * 2 + ((lane >> 3) & 1)));
                mma16816(s[2 * np], qa[kk], b[0], b[1]);
                mma16816(s[2 * np + 1], qa[kk], b[2], b[3]);
            }
        }
        /* softmax online (base 2) */
        float mx0 = -INFINITY, mx1 = -INFINITY;
        if (kt + 1 < nkt) {
#pragma unroll
            for (int j = 0; j < 8; j++) {
                s[j][0] *= sl2, s[j][1] *= sl2, s[j][2] *= sl2, s[j][3] *= sl2;
                mx0 = fmaxf(mx0, fmaxf(s[j][0], s[j][1]));
                mx1 = fmaxf(mx1, fmaxf(s[j][2], s[j][3]));
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; j++) {
                int c = kt * 64 + 8 * j + 2 * t4;
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    bool ok = c + e < L;
                    s[j][e] = ok ? s[j][e] * sl2 : -INFINITY;
                    s[j][2 + e] = ok ? s[j][2 + e] * sl2 : -INFINITY;
                    mx0 = fmaxf(mx0, s[j][e]);
                    mx1 = fmaxf(mx1, s[j][2 + e]);
                }
            }
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(FULL, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(FULL, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(FULL, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(FULL, mx1, 2));
        float n0 = fmaxf(m0, mx0), n1 = fmaxf(m1, mx1);
        float a0 = exp2f(m0 - n0), a1 = exp2f(m1 - n1);
        m0 = n0, m1 = n1;
        float r0 = 0, r1 = 0;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            s[j][0] = exp2f(s[j][0] - n0), s[j][1] = exp2f(s[j][1] - n0);
            s[j][2] = exp2f(s[j][2] - n1), s[j][3] = exp2f(s[j][3] - n1);
            r0 += s[j][0] + s[j][1];
            r1 += s[j][2] + s[j][3];
        }
        l0 = l0 * a0 + r0, l1 = l1 * a1 + r1;
        uint32_t pa[4][4];
#pragma unroll
        for (int kk = 0; kk < 4; kk++) {
            pa[kk][0] = pack_h2(s[2 * kk][0], s[2 * kk][1]);
            pa[kk][1] = pack_h2(s[2 * kk][2], s[2 * kk][3]);
            pa[kk][2] = pack_h2(s[2 * kk + 1][0], s[2 * kk + 1][1]);
            pa[kk][3] = pack_h2(s[2 * kk + 1][2], s[2 * kk + 1][3]);
        }

        if (kt + 1 < nkt) {
            load_k(knxt, kt + 1);
            cp_commit();
            cp_wait<1>(); /* V[kt] in buf0 is ready; K[kt+1] stays in flight into knxt */
        } else {
            cp_wait<0>(); /* last tile: wait directly for V[kt] */
        }
        __syncthreads();
        /* P @ V per 64-key tile accumulated in f16 (2x Tensor Core throughput), then folded into f32 running o */
        uint32_t oh[16][2];
#pragma unroll
        for (int j = 0; j < 16; j++) oh[j][0] = oh[j][1] = 0;
#pragma unroll
        for (int kk = 0; kk < 4; kk++) {
#pragma unroll
            for (int dp = 0; dp < 8; dp++) {
                uint32_t b[4];
                ldm4t(b, buf0 + swz(16 * kk + (lane & 7) + (((lane >> 3) & 1) << 3), dp * 2 + (lane >> 4)));
                mma16816_f16(oh[2 * dp], pa[kk], b[0], b[1]);
                mma16816_f16(oh[2 * dp + 1], pa[kk], b[2], b[3]);
            }
        }
#pragma unroll
        for (int j = 0; j < 16; j++) {
            float2 f0 = unpack_h2(oh[j][0]), f1 = unpack_h2(oh[j][1]);
            o[j][0] = fmaf(o[j][0], a0, f0.x);
            o[j][1] = fmaf(o[j][1], a0, f0.y);
            o[j][2] = fmaf(o[j][2], a1, f1.x);
            o[j][3] = fmaf(o[j][3], a1, f1.y);
        }
        if (kt + 1 < nkt) {
            cp_wait<0>(); /* K[kt+1] ready and all warps finished reading V[kt] */
            __syncthreads();
        }
    }
    l0 += __shfl_xor_sync(FULL, l0, 1);
    l0 += __shfl_xor_sync(FULL, l0, 2);
    l1 += __shfl_xor_sync(FULL, l1, 1);
    l1 += __shfl_xor_sync(FULL, l1, 2);
    float i0 = 1.f / l0, i1 = 1.f / l1;
    int ra = q0 + w_in_h * 16 + g, rb = ra + 8;
#pragma unroll
    for (int j = 0; j < 16; j++) {
        int d = 8 * j + 2 * t4;
        if (ra < L) *(__half2 *)(O + (size_t)(seg0 + ra) * 2048 + h * 128 + d) = __floats2half2_rn(o[j][0] * i0, o[j][1] * i0);
        if (rb < L) *(__half2 *)(O + (size_t)(seg0 + rb) * 2048 + h * 128 + d) = __floats2half2_rn(o[j][2] * i1, o[j][3] * i1);
    }
}

/* ------------------------------------------------------------------------------------------------------------ */
/* SwiGLU: 2 elements per thread, 2D grid (6 x M) x 256 threads = 3072 columns per row, no integer division     */
/* ------------------------------------------------------------------------------------------------------------ */
template <typename T, typename I> __global__ void __launch_bounds__(256) swiglu_k(const I *gu, T *out) {
    int r = blockIdx.y, c = (blockIdx.x * 256 + threadIdx.x) * 2;
    const I *row = gu + (size_t)r * 6144;
    float2 g = ld2(row + c), u = ld2(row + 3072 + c);
    st2(out + (size_t)r * 3072 + c, g.x / (1.0f + expf(-g.x)) * u.x, g.y / (1.0f + expf(-g.y)) * u.y);
}

/* ------------------------------------------------------------------------------------------------------------ */
/* Two-level HMMA.16816.F16 -> f32 GEMM (sm_86): accumulates 2 k=16 MMAs (K=32) on the 2x-throughput FP16       */
/* Tensor Core path then promotes to f32. Eliminates long-K FP16 drift/swamping while beating cuBLAS F32-acc.   */
/* FUSED_SWIGLU: false = __half out (qkv), true = fused gu + FP32 SwiGLU -> __half act (64 gate + 64 up cols).  */
/* ------------------------------------------------------------------------------------------------------------ */
__device__ __forceinline__ int swz64(int row, int ch) { return row * 64 + ((ch ^ (row & 7)) << 3); }
__device__ __forceinline__ void cp_async16_u32(uint32_t dst, const void *src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void ldm4_u32(uint32_t r[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

template <int BM, int BN, int WM, int WN, int MIN_BLK, bool FUSED_SWIGLU>
__global__ void __launch_bounds__((BM / WM) * (BN / WN) * 32, MIN_BLK)
gemm_h16f32_k(const __half *__restrict__ W, const __half *__restrict__ X, __half *__restrict__ Y, int M, int N, int K) {
    constexpr int BK = 64;
    constexpr int W_M = BM / WM, W_N = BN / WN, NT = W_M * W_N * 32;
    constexpr int TM = WM / 16, TN = WN / 16;
    constexpr int ROW_STEP = NT / 8;
    constexpr int A_IT = BM / ROW_STEP, B_IT = BN / ROW_STEP;
    constexpr uint32_t SA_BYTES = BM * BK * 2, SB_BYTES = BN * BK * 2, STAGE_BYTES = SA_BYTES + SB_BYTES;
    constexpr uint32_t ROW_STEP_BYTES = ROW_STEP * BK * 2;
    constexpr int N_STEP = FUSED_SWIGLU ? (BN / 2) : BN;

    extern __shared__ __align__(128) unsigned char smraw[];
    const uint32_t sm_base = smem_u32(smraw);

    /* N-major stripe of width 4 for L2 locality (X stays resident in L2, W streamed once) */
    const int ntiles_m = (M + BM - 1) / BM, ntiles_n = N / N_STEP;
    constexpr int SWN = 4;
    int lin = blockIdx.x, grp_sz = SWN * ntiles_m, grp = lin / grp_sz, rem = lin - grp * grp_sz;
    int n_in_grp = min(SWN, ntiles_n - grp * SWN);
    const int bn = grp * SWN + (rem % n_in_grp), bm = rem / n_in_grp;
    const int m0 = bm * BM, n0 = bn * N_STEP;

    const int nkt = K / BK;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int w_m0 = (warp / W_N) * WM, w_n0 = (warp % W_N) * WN;
    const int ld_r0 = tid >> 3, ld_ch = tid & 7;
    const uint32_t ld_sa_off = (uint32_t)swz64(ld_r0, ld_ch) * 2u;
    const uint32_t ld_sb_off = SA_BYTES + ld_sa_off;
    const __half *px = X + (size_t)(m0 + ld_r0) * K + (ld_ch << 3);
    const __half *pw = W + (size_t)(n0 + ld_r0) * K + (ld_ch << 3);
    const __half *pw_up = FUSED_SWIGLU ? (pw + (size_t)N * K) : pw;
    const size_t step_g = (size_t)ROW_STEP * K;
    uint32_t x_mask = 0;
#pragma unroll
    for (int it = 0; it < A_IT; it++)
        if (m0 + ld_r0 + it * ROW_STEP < M) x_mask |= (1u << it);

    const int la_r = lane & 15, la_c = lane >> 4;
    const int lb_r = (lane & 7) + ((lane >> 4) << 3), lb_c = (lane >> 3) & 1;
    uint32_t ldm_a[4], ldm_b[4];
#pragma unroll
    for (int ks = 0; ks < 4; ks++) {
        ldm_a[ks] = sm_base + (uint32_t)swz64(w_m0 + la_r, ks * 2 + la_c) * 2u;
        ldm_b[ks] = sm_base + SA_BYTES + (uint32_t)swz64(w_n0 + lb_r, ks * 2 + lb_c) * 2u;
    }

    auto load_stage = [&](uint32_t st_base, const __half *px_c, const __half *pw_c, const __half *pwu_c) {
        uint32_t da = st_base + ld_sa_off;
#pragma unroll
        for (int it = 0; it < A_IT; it++)
            if (x_mask & (1u << it)) cp_async16_u32(da + it * ROW_STEP_BYTES, px_c + it * step_g);
        uint32_t db = st_base + ld_sb_off;
        if constexpr (FUSED_SWIGLU) {
            constexpr int HALF_B = B_IT / 2;
#pragma unroll
            for (int it = 0; it < HALF_B; it++) cp_async16_u32(db + it * ROW_STEP_BYTES, pw_c + it * step_g);
#pragma unroll
            for (int it = 0; it < HALF_B; it++)
                cp_async16_u32(db + (HALF_B + it) * ROW_STEP_BYTES, pwu_c + it * step_g);
        } else {
#pragma unroll
            for (int it = 0; it < B_IT; it++) cp_async16_u32(db + it * ROW_STEP_BYTES, pw_c + it * step_g);
        }
        cp_commit();
    };

    float cf[TM][TN * 2][4];
#pragma unroll
    for (int i = 0; i < TM; i++)
#pragma unroll
        for (int j = 0; j < TN * 2; j++) cf[i][j][0] = cf[i][j][1] = cf[i][j][2] = cf[i][j][3] = 0.f;

    uint32_t fa[2][TM][4], fb[2][TN][4];
    auto preload0 = [&](uint32_t off) {
#pragma unroll
        for (int i = 0; i < TM; i++) ldm4_u32(fa[0][i], ldm_a[0] + off + i * 2048u);
#pragma unroll
        for (int j = 0; j < TN; j++) ldm4_u32(fb[0][j], ldm_b[0] + off + j * 2048u);
    };

    auto compute_stage = [&](uint32_t cur_off) {
        uint32_t ch[TM][TN * 2][2];
#pragma unroll
        for (int i = 0; i < TM; i++)
#pragma unroll
            for (int j = 0; j < TN * 2; j++) ch[i][j][0] = ch[i][j][1] = 0u;
#pragma unroll
        for (int ks = 0; ks < 4; ks++) {
            int p = ks & 1, q = p ^ 1;
            if (ks < 3) {
#pragma unroll
                for (int i = 0; i < TM; i++) ldm4_u32(fa[q][i], ldm_a[ks + 1] + cur_off + i * 2048u);
#pragma unroll
                for (int j = 0; j < TN; j++) ldm4_u32(fb[q][j], ldm_b[ks + 1] + cur_off + j * 2048u);
            }
#pragma unroll
            for (int i = 0; i < TM; i++)
#pragma unroll
                for (int j = 0; j < TN; j++) {
                    mma16816_f16(ch[i][2 * j], fa[p][i], fb[p][j][0], fb[p][j][1]);
                    mma16816_f16(ch[i][2 * j + 1], fa[p][i], fb[p][j][2], fb[p][j][3]);
                }
            if (ks == 1 || ks == 3) {
#pragma unroll
                for (int i = 0; i < TM; i++)
#pragma unroll
                    for (int j = 0; j < TN * 2; j++) {
                        float2 f0 = unpack_h2(ch[i][j][0]), f1 = unpack_h2(ch[i][j][1]);
                        cf[i][j][0] += f0.x;
                        cf[i][j][1] += f0.y;
                        cf[i][j][2] += f1.x;
                        cf[i][j][3] += f1.y;
                        ch[i][j][0] = ch[i][j][1] = 0u;
                    }
            }
        }
    };

    load_stage(sm_base, px, pw, pw_up);
    px += BK;
    pw += BK;
    pw_up += BK;
    cp_wait<0>();
    __syncthreads();
    preload0(0u);
    for (int kt = 0; kt < nkt; kt += 2) {
        if (kt + 1 < nkt) {
            load_stage(sm_base + STAGE_BYTES, px, pw, pw_up);
            px += BK;
            pw += BK;
            pw_up += BK;
        }
        compute_stage(0u);
        if (kt + 1 < nkt) {
            cp_wait<0>();
            __syncthreads();
            preload0(STAGE_BYTES);
            if (kt + 2 < nkt) {
                load_stage(sm_base, px, pw, pw_up);
                px += BK;
                pw += BK;
                pw_up += BK;
            }
            compute_stage(STAGE_BYTES);
            if (kt + 2 < nkt) {
                cp_wait<0>();
                __syncthreads();
                preload0(0u);
            }
        }
    }

    const int g = lane >> 2, t4 = lane & 3;
    if constexpr (!FUSED_SWIGLU) {
        /* Coalesced SMEM-staged uint4 (16B) f16 store */
        __syncthreads();
        constexpr int EP_STR = BN + 8;
        __half *sE = (__half *)smraw;
#pragma unroll
        for (int i = 0; i < TM; i++) {
            int r0 = w_m0 + i * 16 + g, r1 = r0 + 8;
#pragma unroll
            for (int j = 0; j < TN * 2; j++) {
                int c0 = w_n0 + j * 8 + 2 * t4;
                *(__half2 *)(sE + r0 * EP_STR + c0) = __floats2half2_rn(cf[i][j][0], cf[i][j][1]);
                *(__half2 *)(sE + r1 * EP_STR + c0) = __floats2half2_rn(cf[i][j][2], cf[i][j][3]);
            }
        }
        __syncthreads();
        constexpr int VECS = BN / 8;
#pragma unroll
        for (int i = tid; i < BM * VECS; i += NT) {
            int r = i / VECS, c = (i % VECS) * 8;
            if (m0 + r < M) *(uint4 *)(Y + (size_t)(m0 + r) * N + n0 + c) = *(const uint4 *)(sE + r * EP_STR + c);
        }
    } else {
        /* Fused FP32 SwiGLU in SMEM: cols 0..63 = gate, cols 64..127 = up -> coalesced uint4 f16 act */
        __syncthreads();
        constexpr int EP_STR = BN + 4; /* 132 floats -> 16B aligned, avoids 32-bank conflict; 64*132*4 = 33.8 KB */
        float *sEf = (float *)smraw;
#pragma unroll
        for (int i = 0; i < TM; i++) {
            int r0 = w_m0 + i * 16 + g, r1 = r0 + 8;
#pragma unroll
            for (int j = 0; j < TN * 2; j++) {
                int c0 = w_n0 + j * 8 + 2 * t4;
                *(float2 *)(sEf + r0 * EP_STR + c0) = make_float2(cf[i][j][0], cf[i][j][1]);
                *(float2 *)(sEf + r1 * EP_STR + c0) = make_float2(cf[i][j][2], cf[i][j][3]);
            }
        }
        __syncthreads();
        constexpr int VECS = (BN / 2) / 8; /* 64 output halfs / 8 = 8 uint4 per row */
        auto sw = [](float gv, float uv) { return gv / (1.0f + expf(-gv)) * uv; };
#pragma unroll
        for (int i = tid; i < BM * VECS; i += NT) {
            int r = i / VECS, c = (i % VECS) * 8;
            if (m0 + r < M) {
                const float *gr = sEf + r * EP_STR + c, *ur = gr + BN / 2;
                float4 g0 = *(const float4 *)gr, g1 = *(const float4 *)(gr + 4);
                float4 u0 = *(const float4 *)ur, u1 = *(const float4 *)(ur + 4);
                __half2 h0 = __floats2half2_rn(sw(g0.x, u0.x), sw(g0.y, u0.y));
                __half2 h1 = __floats2half2_rn(sw(g0.z, u0.z), sw(g0.w, u0.w));
                __half2 h2 = __floats2half2_rn(sw(g1.x, u1.x), sw(g1.y, u1.y));
                __half2 h3 = __floats2half2_rn(sw(g1.z, u1.z), sw(g1.w, u1.w));
                uint4 out;
                memcpy(&out.x, &h0, 4);
                memcpy(&out.y, &h1, 4);
                memcpy(&out.z, &h2, 4);
                memcpy(&out.w, &h3, 4);
                *(uint4 *)(Y + (size_t)(m0 + r) * N + n0 + c) = out;
            }
        }
    }
}

/* ------------------------------------------------------------------------------------------------------------ */
/* Scoring: one warp per (codebook, position). Each lane holds indices v = lane + 32 i (33 for lane 0).         */
/* ------------------------------------------------------------------------------------------------------------ */
__device__ __forceinline__ uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

/* x - max - log(sum(exp(x - max))) over 1025 values (PyTorch's log_softmax order) */
__device__ __forceinline__ void log_softmax33(float x[33], int lane) {
    float m = -INFINITY;
#pragma unroll
    for (int i = 0; i < 33; i++)
        if (i < 32 || lane == 0) m = fmaxf(m, x[i]);
    m = warp_max(m);
    float s = 0;
#pragma unroll
    for (int i = 0; i < 33; i++)
        if (i < 32 || lane == 0) s += expf(x[i] - m);
    float ls = logf(warp_sum(s));
#pragma unroll
    for (int i = 0; i < 33; i++) x[i] = x[i] - m - ls;
}

__global__ void __launch_bounds__(256) score_k(const float *lc, const float *lu, int T, float guidance, float lpen,
                                               float ptemp, uint64_t seed, const int *stepp, const int *tok,
                                               int *pred, float *score) {
    int i = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (i >= PV_C * T) return;
    int c = i / T, p = i - c * T;
    const float *rc = lc + (size_t)p * (PV_C * PV_V) + c * PV_V;
    float x[33];
#pragma unroll
    for (int k = 0; k < 33; k++) x[k] = (k < 32 || lane == 0) ? rc[lane + 32 * k] : 0.f;
    log_softmax33(x, lane);
    if (lu) {
        const float *ru = lu + (size_t)p * (PV_C * PV_V) + c * PV_V;
        float y[33];
#pragma unroll
        for (int k = 0; k < 33; k++) y[k] = (k < 32 || lane == 0) ? ru[lane + 32 * k] : 0.f;
        log_softmax33(y, lane);
#pragma unroll
        for (int k = 0; k < 33; k++) x[k] = x[k] + guidance * (x[k] - y[k]);
        log_softmax33(x, lane);
    }
    /* argmax excluding the mask (v = 1024 is lane 0, k = 32): tie -> lowest index */
    float best = -INFINITY;
    int bi = 0x7fffffff;
#pragma unroll
    for (int k = 0; k < 32; k++)
        if (x[k] > best) best = x[k], bi = lane + 32 * k;
    for (int o = 16; o; o >>= 1) {
        float ob = __shfl_xor_sync(FULL, best, o);
        int oi = __shfl_xor_sync(FULL, bi, o);
        if (ob > best || (ob == best && oi < bi)) best = ob, bi = oi;
    }
    if (lane) return;
    float sc = best - (float)c * lpen;
    if (ptemp > 0) {
        uint64_t hsh = splitmix64(splitmix64(seed) ^ (((uint64_t)*stepp << 32) | (uint64_t)i));
        float u = (float)(hsh >> 40) * 5.9604644775390625e-8f;
        float gmb = -logf(-logf(u + 1e-10f) + 1e-10f);
        sc = sc / ptemp + gmb;
    }
    if (tok && tok[p * PV_C + c] != PV_MASK) sc = -INFINITY;
    pred[i] = bi;
    score[i] = sc;
}

/* ------------------------------------------------------------------------------------------------------------ */
/* Top-k selection in one block: 8-bit radix select over the sortable float key, ties by lowest index.          */
/* ------------------------------------------------------------------------------------------------------------ */
__device__ __forceinline__ uint32_t fkey(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__global__ void __launch_bounds__(1024) select_k(const float *score, const int *pred, int T, const int *sched,
                                                 int *stepp, int *tok) {
    __shared__ int hist[256], warp_cnt[32];
    __shared__ uint32_t s_prefix, s_mask;
    __shared__ int s_rem;
    const int tid = threadIdx.x, n = PV_C * T, st = *stepp, k = sched[st];
    if (tid == 0) s_prefix = 0, s_mask = 0, s_rem = k;
    __syncthreads();
    if (k > 0) {
        for (int shift = 24; shift >= 0; shift -= 8) {
            if (tid < 256) hist[tid] = 0;
            __syncthreads();
            uint32_t pf = s_prefix, mk = s_mask;
            for (int i = tid; i < n; i += 1024) {
                uint32_t key = fkey(score[i]);
                if ((key & mk) == pf) atomicAdd(&hist[(key >> shift) & 255], 1);
            }
            __syncthreads();
            if (tid == 0) {
                int rem = s_rem, cum = 0, b = 255;
                for (; b > 0; b--) {
                    if (cum + hist[b] >= rem) break;
                    cum += hist[b];
                }
                s_rem = rem - cum;
                s_prefix = pf | ((uint32_t)b << shift);
                s_mask = mk | (255u << shift);
            }
            __syncthreads();
        }
        const uint32_t thr = s_prefix;
        const int need = s_rem; /* how many equal to thr get in, in index order */
        const int chunk = (n + 1023) / 1024, b0 = tid * chunk, b1 = min(n, b0 + chunk);
        int eq = 0;
        for (int i = b0; i < b1; i++) eq += fkey(score[i]) == thr;
        /* exclusive sum of the equal ones across threads */
        int lane = tid & 31, w = tid >> 5, x = eq;
        for (int o = 1; o < 32; o <<= 1) {
            int y = __shfl_up_sync(FULL, x, o);
            if (lane >= o) x += y;
        }
        if (lane == 31) warp_cnt[w] = x;
        __syncthreads();
        if (w == 0) {
            int v = warp_cnt[lane];
            for (int o = 1; o < 32; o <<= 1) {
                int y = __shfl_up_sync(FULL, v, o);
                if (lane >= o) v += y;
            }
            warp_cnt[lane] = v;
        }
        __syncthreads();
        int before = x - eq + (w ? warp_cnt[w - 1] : 0);
        for (int i = b0; i < b1; i++) {
            uint32_t key = fkey(score[i]);
            bool take = key > thr;
            if (key == thr) take = before++ < need;
            if (take) {
                int c = i / T, p = i - c * T;
                tok[p * PV_C + c] = pred[i];
            }
        }
    }
    __syncthreads();
    if (tid == 0) *stepp = st + 1;
}

/* ------------------------------------------------------------------------------------------------------------ */
/* DAC decoder                                                                                                  */
/* ------------------------------------------------------------------------------------------------------------ */
__global__ void dac_embed_k(const float *tab, const float *b0, const int *tok, float *x) {
    int t = blockIdx.x, j = threadIdx.x;
    float acc = b0[j];
    for (int q = 0; q < PV_C; q++) acc += tab[((size_t)q * 1024 + tok[t * PV_C + q]) * 256 + j];
    x[(size_t)t * 256 + j] = acc;
}

__device__ __forceinline__ float snake(float v, float a) {
    float s = sinf(a * v);
    return v + (1.0f / (a + 1e-9f)) * (s * s);
}

__device__ __forceinline__ int fast_mod_c(size_t i, int C) {
    return (C & (C - 1)) == 0 ? (int)(i & (size_t)(C - 1)) : (int)(i % (size_t)C);
}

template <typename T> __global__ void snake_k(const float *x, size_t n, int C, const float *alpha, T *y) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = cvt<T>(alpha ? snake(x[i], alpha[fast_mod_c(i, C)]) : x[i]);
}

__global__ void bias_rows_k(float *y, size_t n, int C, const float *b) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = b[fast_mod_c(i, C)];
}

template <typename T>
__global__ void snake_bias_k(const float *y, float *x, size_t n, int C, const float *alpha, const float *b2, T *out) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int c = fast_mod_c(i, C);
    out[i] = cvt<T>(snake(y[i], alpha[c]));
    x[i] += b2[c];
}

/* Fused exact-FP32 DAC residual unit for bandwidth-bound channels (C = 32, 64) with 2D (8 rows x 4 ch)
   register blocking: each thread computes 8 rows x 4 output channels = 32 FMAs per 1 float4 weight load + 8 inputs. */
template <int C, int BT, int NY, int KBLK>
__global__ void __launch_bounds__((C / 4) * NY)
dac_resunit_k(const float *x, float *out, int rows, int d, const float *a1, const float *w1, const float *b1,
              const float *a2, const float *w2, const float *b2) {
    constexpr int TM = BT / NY;
    constexpr int NX = C / 4;
    constexpr int NTHR = NX * NY;
    constexpr int XSTR = C + 1; /* odd stride avoids bank conflicts across ty groups */
    constexpr int WSTR = C + 4; /* 16-byte aligned for float4 LDS.128 while cutting transpose conflicts */
    const int n_in = BT + 6 * d;
    const size_t sx_n = ((size_t)n_in * XSTR + 3u) & ~(size_t)3u;
    extern __shared__ float sm[];
    float *sx = sm;
    float *sw = sx + sx_n;
    float *sa1 = sw + KBLK * WSTR;
    float *sb1 = sa1 + C;
    float *sa2 = sb1 + C;
    float *sb2 = sa2 + C;

    const int tx = threadIdx.x, ty = threadIdx.y;
    const int co4 = tx * 4;
    const int tid = ty * NX + tx;
    const int t0 = blockIdx.x * BT;
    for (int i = tid; i < C; i += NTHR) {
        sa1[i] = a1[i];
        sb1[i] = b1[i];
        sa2[i] = a2[i];
        sb2[i] = b2[i];
    }
    __syncthreads();

    const int tot_in4 = n_in * NX;
    for (int i = tid; i < tot_in4; i += NTHR) {
        int rr = i / NX, c4 = (i & (NX - 1)) * 4;
        int gr = t0 - 3 * d + rr;
        float *dst = sx + (size_t)rr * XSTR + c4;
        if (gr >= 0 && gr < rows) {
            float4 xv = *(const float4 *)(x + (size_t)gr * C + c4);
            float4 av = *(const float4 *)(sa1 + c4);
            dst[0] = snake(xv.x, av.x);
            dst[1] = snake(xv.y, av.y);
            dst[2] = snake(xv.z, av.z);
            dst[3] = snake(xv.w, av.w);
        } else {
            dst[0] = dst[1] = dst[2] = dst[3] = 0.0f;
        }
    }
    __syncthreads();

    float acc[TM][4];
    float4 b1v = *(const float4 *)(sb1 + co4);
#pragma unroll
    for (int k = 0; k < TM; k++) acc[k][0] = b1v.x, acc[k][1] = b1v.y, acc[k][2] = b1v.z, acc[k][3] = b1v.w;

    const int r0 = ty * TM;
    const int base_r = 3 * d + r0;

    for (int j = 0; j < 7; j++) {
        const float *wj = w1 + (size_t)j * C * C;
        const int row_off = base_r + (j - 3) * d;
        for (int kb = 0; kb < C; kb += KBLK) {
            for (int i = tid; i < C * (KBLK / 4); i += NTHR) {
                int wco = i / (KBLK / 4), wci4 = (i & ((KBLK / 4) - 1)) * 4;
                float4 wv = *(const float4 *)(wj + (size_t)wco * C + kb + wci4);
                sw[(wci4 + 0) * WSTR + wco] = wv.x;
                sw[(wci4 + 1) * WSTR + wco] = wv.y;
                sw[(wci4 + 2) * WSTR + wco] = wv.z;
                sw[(wci4 + 3) * WSTR + wco] = wv.w;
            }
            __syncthreads();
#pragma unroll
            for (int ci = 0; ci < KBLK; ci++) {
                float4 wv = *(const float4 *)(sw + ci * WSTR + co4);
                const int col = kb + ci;
#pragma unroll
                for (int k = 0; k < TM; k++) {
                    float a = sx[(row_off + k) * XSTR + col];
                    acc[k][0] += a * wv.x;
                    acc[k][1] += a * wv.y;
                    acc[k][2] += a * wv.z;
                    acc[k][3] += a * wv.w;
                }
            }
            __syncthreads();
        }
    }

    float4 a2v = *(const float4 *)(sa2 + co4);
#pragma unroll
    for (int k = 0; k < TM; k++) {
        float *dst = sx + (size_t)(r0 + k) * XSTR + co4;
        dst[0] = snake(acc[k][0], a2v.x);
        dst[1] = snake(acc[k][1], a2v.y);
        dst[2] = snake(acc[k][2], a2v.z);
        dst[3] = snake(acc[k][3], a2v.w);
    }
    __syncthreads();

    float4 b2v = *(const float4 *)(sb2 + co4);
#pragma unroll
    for (int k = 0; k < TM; k++) acc[k][0] = b2v.x, acc[k][1] = b2v.y, acc[k][2] = b2v.z, acc[k][3] = b2v.w;
    for (int kb = 0; kb < C; kb += KBLK) {
        for (int i = tid; i < C * (KBLK / 4); i += NTHR) {
            int wco = i / (KBLK / 4), wci4 = (i & ((KBLK / 4) - 1)) * 4;
            float4 wv = *(const float4 *)(w2 + (size_t)wco * C + kb + wci4);
            sw[(wci4 + 0) * WSTR + wco] = wv.x;
            sw[(wci4 + 1) * WSTR + wco] = wv.y;
            sw[(wci4 + 2) * WSTR + wco] = wv.z;
            sw[(wci4 + 3) * WSTR + wco] = wv.w;
        }
        __syncthreads();
#pragma unroll
        for (int ci = 0; ci < KBLK; ci++) {
            float4 wv = *(const float4 *)(sw + ci * WSTR + co4);
            const int col = kb + ci;
#pragma unroll
            for (int k = 0; k < TM; k++) {
                float a = sx[(r0 + k) * XSTR + col];
                acc[k][0] += a * wv.x;
                acc[k][1] += a * wv.y;
                acc[k][2] += a * wv.z;
                acc[k][3] += a * wv.w;
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int k = 0; k < TM; k++) {
        int gr = t0 + r0 + k;
        if (gr < rows) {
            size_t idx = (size_t)gr * C + co4;
            float4 xv = *(const float4 *)(x + idx);
            *(float4 *)(out + idx) =
                make_float4(xv.x + acc[k][0], xv.y + acc[k][1], xv.z + acc[k][2], xv.w + acc[k][3]);
        }
    }
}

__global__ void __launch_bounds__(256) dac_out_k(const float *x, int rows, const float *alpha, const float *w,
                                                 const float *b, float *audio) {
    __shared__ float sw[7 * 32], sa[32], sx[262 * 33];
    int tid = threadIdx.x, t0 = blockIdx.x * 256;
    if (tid < 7 * 32) sw[tid] = w[tid];
    if (tid < 32) sa[tid] = alpha[tid];
    __syncthreads();
    for (int i = tid; i < 262 * 32; i += 256) {
        int rr = i >> 5, c = i & 31, gr = t0 - 3 + rr;
        sx[rr * 33 + c] = (gr >= 0 && gr < rows) ? snake(x[(size_t)gr * 32 + c], sa[c]) : 0.0f;
    }
    __syncthreads();
    int t = t0 + tid;
    if (t >= rows) return;
    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < 7; j++) {
        const float *sr = sx + (tid + j) * 33;
        const float *wr = sw + j * 32;
#pragma unroll
        for (int c = 0; c < 32; c++) acc += wr[c] * sr[c];
    }
    audio[t] = acc + b[0];
}

/* ------------------------------------------------------------------------------------------------------------ */
/* Launchers                                                                                                    */
/* ------------------------------------------------------------------------------------------------------------ */
static inline unsigned nblk(size_t n, int b) { return (unsigned)((n + b - 1) / b); }

extern "C" {
void k_init(void) {
    cudaFuncSetAttribute(attn_f16_k, cudaFuncAttributeMaxDynamicSharedMemorySize, FA_SMEM);
    cudaFuncSetAttribute(attn_f16_k, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(attn_f32_k, cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024);
    constexpr int SM64 = 2 * (64 + 128) * 64 * 2;
    cudaFuncSetAttribute(gemm_h16f32_k<64, 128, 32, 64, 2, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM64);
    cudaFuncSetAttribute(gemm_h16f32_k<64, 128, 32, 64, 2, false>, cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(gemm_h16f32_k<64, 128, 32, 64, 2, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM64);
    cudaFuncSetAttribute(gemm_h16f32_k<64, 128, 32, 64, 2, true>, cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(dac_resunit_k<64, 64, 8, 32>, cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(dac_resunit_k<32, 128, 16, 32>, cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(dac_out_k, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
}
void k_rope_init(const float *inv, int Sc, float *rope, cudaStream_t s) {
    rope_init_k<<<nblk((size_t)Sc, 4), 256, 0, s>>>(inv, Sc, (float2 *)rope);
}
void k_embed_audio(const float *aemb, const int *codes, int R, float *out, cudaStream_t s) {
    if (R > 0) embed_audio_k<<<R, 256, 0, s>>>(aemb, codes, R, out);
}
void k_embed(const float *stat, int ns, const float *aemb, const int *tok, int Sc, int T, int M, float *h,
             cudaStream_t s) {
    (void)T;
    embed_k<<<M, 256, 0, s>>>(stat, ns, aemb, tok, Sc, h);
}
void k_rmsnorm(const float *x, const float *w, int rows, void *y, int f16, cudaStream_t s) {
    if (f16) rmsnorm_k<__half><<<nblk(rows, 8), 256, 0, s>>>(x, w, rows, (__half *)y);
    else rmsnorm_k<float><<<nblk(rows, 8), 256, 0, s>>>(x, w, rows, (float *)y);
}
void k_qkv(const void *qkv, int M, int Sc, const float *qn, const float *kn, const float *rope, void *Q, void *K,
           int f16, cudaStream_t s) {
    if (f16)
        qkv_k<__half, __half><<<M, 256, 0, s>>>((const __half *)qkv, M, Sc, qn, kn, (const float2 *)rope, (__half *)Q,
                                                (__half *)K);
    else
        qkv_k<float, float><<<M, 256, 0, s>>>((const float *)qkv, M, Sc, qn, kn, (const float2 *)rope, (float *)Q,
                                              (float *)K);
}
void k_attn(const void *Q, const void *K, const void *qkv, int M, int Sc, void *out, int f16, cudaStream_t s) {
    int T = M - Sc;
    if (f16) {
        int tc = (Sc + 31) / 32, tu = (T + 31) / 32;
        attn_f16_k<<<dim3(8, tc + tu), 128, FA_SMEM, s>>>((const __half *)Q, (const __half *)K, (const __half *)qkv, Sc,
                                                          T, tc, (__half *)out);
    } else {
        int gc = (Sc + AF_R - 1) / AF_R, gu = (T + AF_R - 1) / AF_R;
        size_t sm = (AF_R * 128 + (size_t)AF_R * Sc) * sizeof(float);
        attn_f32_k<<<dim3(gc + gu, 16), 128, sm, s>>>((const float *)Q, (const float *)K, (const float *)qkv, Sc, T, gc,
                                                      (float *)out);
    }
}
void k_swiglu(const void *gu, int M, void *out, int f16, cudaStream_t s) {
    if (f16) swiglu_k<__half, __half><<<dim3(6, M), 256, 0, s>>>((const __half *)gu, (__half *)out);
    else swiglu_k<float, float><<<dim3(6, M), 256, 0, s>>>((const float *)gu, (float *)out);
}
void k_gemm_h_f16(const void *W, int N, int K, const void *X, int M, void *Y, cudaStream_t s) {
    constexpr int SM64 = 2 * (64 + 128) * 64 * 2;
    int grid = ((M + 63) / 64) * (N / 128);
    gemm_h16f32_k<64, 128, 32, 64, 2, false>
        <<<grid, 128, SM64, s>>>((const __half *)W, (const __half *)X, (__half *)Y, M, N, K);
}
void k_gemm_gu_swiglu_f16(const void *W, int N_out, int K, const void *X, int M, void *act, cudaStream_t s) {
    constexpr int SM64 = 2 * (64 + 128) * 64 * 2;
    int grid = ((M + 63) / 64) * (N_out / 64);
    gemm_h16f32_k<64, 128, 32, 64, 2, true>
        <<<grid, 128, SM64, s>>>((const __half *)W, (const __half *)X, (__half *)act, M, N_out, K);
}
void k_score(const float *lc, const float *lu, int T, float guidance, float lpen, float ptemp, uint64_t seed,
             const int *step, const int *tok, int *pred, float *score, cudaStream_t s) {
    score_k<<<nblk((size_t)PV_C * T, 8), 256, 0, s>>>(lc, lu, T, guidance, lpen, ptemp, seed, step, tok, pred, score);
}
void k_select(const float *score, const int *pred, int T, const int *sched, int *step, int *tok, cudaStream_t s) {
    select_k<<<1, 1024, 0, s>>>(score, pred, T, sched, step, tok);
}
void k_dac_embed(const float *tab, const float *b0, const int *tok, int T, float *x, cudaStream_t s) {
    dac_embed_k<<<T, 256, 0, s>>>(tab, b0, tok, x);
}
void k_snake(const float *x, int rows, int C, const float *alpha, void *y, int f16, cudaStream_t s) {
    size_t n = (size_t)rows * C;
    if (f16) snake_k<__half><<<nblk(n, 256), 256, 0, s>>>(x, n, C, alpha, (__half *)y);
    else snake_k<float><<<nblk(n, 256), 256, 0, s>>>(x, n, C, alpha, (float *)y);
}
void k_bias_rows(float *y, int rows, int C, const float *b, cudaStream_t s) {
    size_t n = (size_t)rows * C;
    bias_rows_k<<<nblk(n, 256), 256, 0, s>>>(y, n, C, b);
}
void k_snake_bias(const float *y, float *x, int rows, int C, const float *alpha, const float *b2, void *out, int f16,
                  cudaStream_t s) {
    size_t n = (size_t)rows * C;
    if (f16) snake_bias_k<__half><<<nblk(n, 256), 256, 0, s>>>(y, x, n, C, alpha, b2, (__half *)out);
    else snake_bias_k<float><<<nblk(n, 256), 256, 0, s>>>(y, x, n, C, alpha, b2, (float *)out);
}
int k_dac_resunit(const float *x, float *out, int rows, int C, int d, const float *a1, const float *w1, const float *b1,
                  const float *a2, const float *w2, const float *b2, cudaStream_t s) {
    if (C == 32) {
        size_t sx_n = ((size_t)(128 + 6 * d) * 33 + 3u) & ~(size_t)3u;
        size_t sm = (sx_n + 32 * 36 + 4 * 32) * sizeof(float);
        dac_resunit_k<32, 128, 16, 32><<<nblk(rows, 128), dim3(8, 16), sm, s>>>(x, out, rows, d, a1, w1, b1, a2, w2, b2);
        return 1;
    }
    if (C == 64) {
        size_t sx_n = ((size_t)(64 + 6 * d) * 65 + 3u) & ~(size_t)3u;
        size_t sm = (sx_n + 32 * 68 + 4 * 64) * sizeof(float);
        dac_resunit_k<64, 64, 8, 32><<<nblk(rows, 64), dim3(16, 8), sm, s>>>(x, out, rows, d, a1, w1, b1, a2, w2, b2);
        return 1;
    }
    return 0;
}
void k_dac_out(const float *x, int rows, const float *alpha, const float *w, const float *b, float *audio,
               cudaStream_t s) {
    dac_out_k<<<nblk(rows, 256), 256, 0, s>>>(x, rows, alpha, w, b, audio);
}
}
