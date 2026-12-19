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
        T *o = y + (size_t)r * D + j;
        o[0] = cvt<T>(v[i].x * inv * g.x);
        o[1] = cvt<T>(v[i].y * inv * g.y);
        o[2] = cvt<T>(v[i].z * inv * g.z);
        o[3] = cvt<T>(v[i].w * inv * g.w);
    }
}

/* ------------------------------------------------------------------------------------------------------------ */
/* QK-norm + RoPE: one warp per (row, head). Lane l holds dimensions 2l, 2l+1, 64+2l, 65+2l: the rotate_half    */
/* pair (d, d + 64) stays in the same lane.                                                                     */
/* ------------------------------------------------------------------------------------------------------------ */
__device__ __forceinline__ float2 ld2(const float *p) { return *(const float2 *)p; }
__device__ __forceinline__ float2 ld2(const __half *p) { return __half22float2(*(const __half2 *)p); }

template <typename T, typename I>
__global__ void __launch_bounds__(256) qkv_k(const I *qkv, int M, int Sc, const float *qn, const float *kn,
                                             const float *inv, T *Q, T *K, T *V) {
    int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const I *row = qkv + (size_t)r * 4096;
    float pos = (float)(r < Sc ? r : r - Sc);
    for (int hh = warp; hh < 32; hh += 8) {  /* 0-15 q, 16-23 k, 24-31 v */
        const I *src = row + hh * 128;
        int i0 = 2 * lane, i1 = 64 + 2 * lane;
        float2 a = ld2(src + i0), b = ld2(src + i1);
        if (hh >= 24) {
            T *o = V + (size_t)r * 1024 + (hh - 24) * 128;
            o[i0] = cvt<T>(a.x), o[i0 + 1] = cvt<T>(a.y), o[i1] = cvt<T>(b.x), o[i1 + 1] = cvt<T>(b.y);
            continue;
        }
        const float *w = hh < 16 ? qn : kn;
        float ss = warp_sum(a.x * a.x + a.y * a.y + b.x * b.x + b.y * b.y);
        float rs = rsqrtf(ss / 128 + 1e-6f);
        float x0 = a.x * rs * w[i0], x1 = a.y * rs * w[i0 + 1], y0 = b.x * rs * w[i1], y1 = b.y * rs * w[i1 + 1];
        float f0 = pos * inv[i0], f1 = pos * inv[i0 + 1];
        float c0 = cosf(f0), s0 = sinf(f0), c1 = cosf(f1), s1 = sinf(f1);
        T *o = hh < 16 ? Q + (size_t)r * 2048 + hh * 128 : K + (size_t)r * 1024 + (hh - 16) * 128;
        o[i0] = cvt<T>(x0 * c0 + (-y0) * s0);
        o[i0 + 1] = cvt<T>(x1 * c1 + (-y1) * s1);
        o[i1] = cvt<T>(y0 * c0 + x0 * s0);
        o[i1 + 1] = cvt<T>(y1 * c1 + x1 * s1);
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
        float v = V[(size_t)(seg0 + j) * 1024 + kvh * 128 + tid];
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
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
    __half2 v = __floats2half2_rn(lo, hi);
    return *(uint32_t *)&v;
}

#define FA_SMEM ((64 * 128 + 4 * 64 * 128) * 2)
__global__ void __launch_bounds__(128) attn_f16_k(const __half *Q, const __half *K, const __half *V, int Sc, int T,
                                                  int tiles_c, __half *O) {
    extern __shared__ __align__(128) unsigned char smraw[];
    __half *sQ = (__half *)smraw, *sK = sQ + 64 * 128, *sV = sK + 2 * 64 * 128;
    const int h = blockIdx.y, kvh = h >> 1, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int seg0, L, q0;
    if ((int)blockIdx.x < tiles_c) seg0 = 0, L = Sc, q0 = blockIdx.x * 64;
    else seg0 = Sc, L = T, q0 = (blockIdx.x - tiles_c) * 64;
    for (int i = tid; i < 64 * 16; i += 128) {
        int r = i >> 4, ch = i & 15, qr = q0 + r;
        bool ok = qr < L;
        cp_async16(sQ + swz(r, ch), Q + (size_t)(seg0 + (ok ? qr : 0)) * 2048 + h * 128 + ch * 8, ok);
    }
    auto load_kv = [&](int kt, int buf) {
        for (int i = tid; i < 64 * 16; i += 128) {
            int r = i >> 4, ch = i & 15, kr = kt * 64 + r;
            bool ok = kr < L;
            size_t off = (size_t)(seg0 + (ok ? kr : 0)) * 1024 + kvh * 128 + ch * 8;
            cp_async16(sK + buf * 8192 + swz(r, ch), K + off, ok);
            cp_async16(sV + buf * 8192 + swz(r, ch), V + off, ok);
        }
    };
    load_kv(0, 0);
    cp_commit();
    const int nkt = (L + 63) / 64, g = lane >> 2, t4 = lane & 3;
    const float sl2 = 0.12751743074f; /* log2(e) / sqrt(128) */
    uint32_t qa[8][4];
    float o[16][4], m0 = -INFINITY, m1 = -INFINITY, l0 = 0, l1 = 0;
#pragma unroll
    for (int j = 0; j < 16; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0;
    for (int kt = 0; kt < nkt; kt++) {
        const int buf = kt & 1;
        if (kt + 1 < nkt) load_kv(kt + 1, buf ^ 1);
        cp_commit();
        cp_wait<1>();
        __syncthreads();
        if (kt == 0) {
#pragma unroll
            for (int kk = 0; kk < 8; kk++) ldm4(qa[kk], sQ + swz(warp * 16 + (lane & 15), kk * 2 + (lane >> 4)));
        }
        const __half *k_ = sK + buf * 8192, *v_ = sV + buf * 8192;
        float s[8][4];
#pragma unroll
        for (int j = 0; j < 8; j++) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0;
#pragma unroll
        for (int np = 0; np < 4; np++) {
#pragma unroll
            for (int kk = 0; kk < 8; kk++) {
                uint32_t b[4];
                ldm4(b, k_ + swz(16 * np + (lane & 7) + ((lane >> 4) << 3), kk * 2 + ((lane >> 3) & 1)));
                mma16816(s[2 * np], qa[kk], b[0], b[1]);
                mma16816(s[2 * np + 1], qa[kk], b[2], b[3]);
            }
        }
        /* softmax online (base 2) */
        float mx0 = -INFINITY, mx1 = -INFINITY;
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
#pragma unroll
        for (int j = 0; j < 16; j++) o[j][0] *= a0, o[j][1] *= a0, o[j][2] *= a1, o[j][3] *= a1;
#pragma unroll
        for (int kk = 0; kk < 4; kk++) {
            uint32_t pa[4] = {pack_h2(s[2 * kk][0], s[2 * kk][1]), pack_h2(s[2 * kk][2], s[2 * kk][3]),
                              pack_h2(s[2 * kk + 1][0], s[2 * kk + 1][1]), pack_h2(s[2 * kk + 1][2], s[2 * kk + 1][3])};
#pragma unroll
            for (int dp = 0; dp < 8; dp++) {
                uint32_t b[4];
                ldm4t(b, v_ + swz(16 * kk + (lane & 7) + (((lane >> 3) & 1) << 3), dp * 2 + (lane >> 4)));
                mma16816(o[2 * dp], pa, b[0], b[1]);
                mma16816(o[2 * dp + 1], pa, b[2], b[3]);
            }
        }
        __syncthreads();
    }
    l0 += __shfl_xor_sync(FULL, l0, 1);
    l0 += __shfl_xor_sync(FULL, l0, 2);
    l1 += __shfl_xor_sync(FULL, l1, 1);
    l1 += __shfl_xor_sync(FULL, l1, 2);
    float i0 = 1.f / l0, i1 = 1.f / l1;
    int ra = q0 + warp * 16 + g, rb = ra + 8;
#pragma unroll
    for (int j = 0; j < 16; j++) {
        int d = 8 * j + 2 * t4;
        if (ra < L) *(__half2 *)(O + (size_t)(seg0 + ra) * 2048 + h * 128 + d) = __floats2half2_rn(o[j][0] * i0, o[j][1] * i0);
        if (rb < L) *(__half2 *)(O + (size_t)(seg0 + rb) * 2048 + h * 128 + d) = __floats2half2_rn(o[j][2] * i1, o[j][3] * i1);
    }
}

/* ------------------------------------------------------------------------------------------------------------ */
/* SwiGLU                                                                                                       */
/* ------------------------------------------------------------------------------------------------------------ */
/* two elements per thread */
template <typename T, typename I> __global__ void swiglu_k(const I *gu, int n2, T *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n2) return;
    int r = i / 1536, c = 2 * (i - r * 1536);
    float2 g = ld2(gu + (size_t)r * 6144 + c), u = ld2(gu + (size_t)r * 6144 + 3072 + c);
    T *o = out + (size_t)r * 3072 + c;
    o[0] = cvt<T>(g.x / (1.0f + expf(-g.x)) * u.x);
    o[1] = cvt<T>(g.y / (1.0f + expf(-g.y)) * u.y);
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

template <typename T> __global__ void snake_k(const float *x, size_t n, int C, const float *alpha, T *y) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = cvt<T>(alpha ? snake(x[i], alpha[i % C]) : x[i]);
}

__global__ void bias_rows_k(float *y, size_t n, int C, const float *b) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = b[i % C];
}

template <typename T>
__global__ void snake_bias_k(const float *y, float *x, size_t n, int C, const float *alpha, const float *b2, T *out) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int c = i % C;
    out[i] = cvt<T>(snake(y[i], alpha[c]));
    x[i] += b2[c];
}

__global__ void dac_out_k(const float *x, int rows, const float *alpha, const float *w, const float *b, float *audio) {
    __shared__ float sw[7 * 32], sa[32];
    if (threadIdx.x < 7 * 32) sw[threadIdx.x] = w[threadIdx.x];
    if (threadIdx.x < 32) sa[threadIdx.x] = alpha[threadIdx.x];
    __syncthreads();
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= rows) return;
    float acc = 0;
    for (int j = 0; j < 7; j++) {
        int r = t + j - 3;
        if (r < 0 || r >= rows) continue;
        const float *xr = x + (size_t)r * 32;
        for (int c = 0; c < 32; c++) acc += sw[j * 32 + c] * snake(xr[c], sa[c]);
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
    cudaFuncSetAttribute(attn_f32_k, cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024);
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
void k_qkv(const void *qkv, int M, int Sc, const float *qn, const float *kn, const float *inv, void *Q, void *K,
           void *V, int f16, cudaStream_t s) {
    if (f16)
        qkv_k<__half, __half><<<M, 256, 0, s>>>((const __half *)qkv, M, Sc, qn, kn, inv, (__half *)Q, (__half *)K,
                                                (__half *)V);
    else
        qkv_k<float, float><<<M, 256, 0, s>>>((const float *)qkv, M, Sc, qn, kn, inv, (float *)Q, (float *)K,
                                              (float *)V);
}
void k_attn(const void *Q, const void *K, const void *V, int M, int Sc, void *out, int f16, cudaStream_t s) {
    int T = M - Sc;
    if (f16) {
        int tc = (Sc + 63) / 64, tu = (T + 63) / 64;
        attn_f16_k<<<dim3(tc + tu, 16), 128, FA_SMEM, s>>>((const __half *)Q, (const __half *)K, (const __half *)V,
                                                            Sc, T, tc, (__half *)out);
    } else {
        int gc = (Sc + AF_R - 1) / AF_R, gu = (T + AF_R - 1) / AF_R;
        size_t sm = (AF_R * 128 + (size_t)AF_R * Sc) * sizeof(float);
        attn_f32_k<<<dim3(gc + gu, 16), 128, sm, s>>>((const float *)Q, (const float *)K, (const float *)V, Sc, T, gc,
                                                      (float *)out);
    }
}
void k_swiglu(const void *gu, int M, void *out, int f16, cudaStream_t s) {
    size_t n = (size_t)M * 1536;
    if (f16) swiglu_k<__half, __half><<<nblk(n, 256), 256, 0, s>>>((const __half *)gu, (int)n, (__half *)out);
    else swiglu_k<float, float><<<nblk(n, 256), 256, 0, s>>>((const float *)gu, (int)n, (float *)out);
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
void k_dac_out(const float *x, int rows, const float *alpha, const float *w, const float *b, float *audio,
               cudaStream_t s) {
    dac_out_k<<<nblk(rows, 256), 256, 0, s>>>(x, rows, alpha, w, b, audio);
}
}
