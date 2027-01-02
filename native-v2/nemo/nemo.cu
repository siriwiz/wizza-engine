// Single-sequence NemoChonk Nano target, independent of the GGML runtime.
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif
#include <cuda_runtime.h>
#include <atomic>
#include <thread>
#include <condition_variable>
#include <mutex>
#include <future>
#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#endif
#endif
#include <cstring>
#include <cuda_fp16.h>
#include <cstdint>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <string>
#include <vector>
#include <unordered_map>
#include <stdexcept>
#include <system_error>
#include <algorithm>
#include <chrono>
#include "../runtime/src/hardware/device_probe.cuh"
#include "../runtime/src/memory/unified_vmm_arena.cuh"
#include "../runtime/src/runtime/slot_scheduler.hpp"
#include "../runtime/src/runtime/park_arena.hpp"
#include "../runtime/src/transport/tp_allreduce.cuh"
#include "../runtime/src/transport/peer_experts.cuh"
#ifdef WIZZA_NEMO_HAVE_VNNI
#include "nemo_cpu_vnni.hpp"
#endif
#ifdef _WIN32
// Static /MT CRT caches _environ at DLL load; read live Win32 env so Python os.environ updates apply.
static inline const char *wizza_getenv(const char *name) {
    static thread_local char bufs[8][512];
    static thread_local unsigned idx = 0;
    char *b = bufs[(idx++) & 7u];
    DWORD n = GetEnvironmentVariableA(name, b, 512);
    if (n == 0 && GetLastError() == ERROR_ENVVAR_NOT_FOUND) return nullptr;
    if (n >= 512) return nullptr;
    return b;
}
#define getenv wizza_getenv
#endif
namespace nemo {
using namespace std;
using byte_t = unsigned char;
constexpr int P = 65536, STATE = 24 * 64 * 128, HIST = 3 * 16896;
constexpr int E = 3072, K = 10, F = 4096, D = 768, V = 262144, C = 16896;
#define CU(call)                                                                                             \
    do {                                                                                                     \
        cudaError_t e_ = (call);                                                                             \
        if (e_ != cudaSuccess)                                                                               \
            throw runtime_error(string(#call) + ": " + cudaGetErrorString(e_));                              \
    } while (0)
// One grid over verification rows. Keep the order of the routed experts.
__global__ void nano_reduce(const float *parts,const float *weights,float *out) {
    static_assert(D % 256 == 0);
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    parts+=blockIdx.y*P;
    weights+=blockIdx.y*K;
    float s=0;
#pragma unroll
    for(int e=0;e<K;e++) s=fmaf(parts[e*D+i],weights[e],s);
    out[blockIdx.y*P+i]=s;
}
__device__ float sum(float a) {
#pragma unroll
    for (int i = 16; i; i /= 2)
        a += __shfl_xor_sync(0xffffffff, a, i);
    return a;
}
__device__ float mx(float a) {
#pragma unroll
    for (int i = 16; i; i /= 2)
        a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, i));
    return a;
}
__device__ float sig(float a) { return 1.f / (1.f + expf(-a)); }
__device__ float silu(float a) { return a * sig(a); }
struct W {
    const byte_t *p;
    int type, n, m, bytes;
    const int *map=nullptr;
    bool tiled=false;
    bool file_backed=false;
    __device__ int row(int r) const { return map && r>=32768 ? map[r-32768] : r; }
};
#include "nano_formats.cuh"
__device__ int width(int type) {
    switch (type) {
    case 0:
    case 1:
    case 30:
    case 43:
        return 1;
    case 2:
    case 3:
    case 6:
    case 7:
    case 8:
    case 20:
    case 39:
        return 32;
    case 40:
    case 42:
        return 64;
    case 41:
    case 143:
        return 128;
    default:
        return 256;
    }
}
__global__ void generic(W w, const float *x, float *y, int stride, const byte_t **slots) {
    x += blockIdx.z * P; y += blockIdx.z * (w.m == V ? V : P);
    if (slots) slots += blockIdx.z * 2 * K;
    int r = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32, e = blockIdx.y;
    if (r >= w.m)
        return;
    int n = width(w.type), blocks = w.n / n, bytes = w.bytes / blocks;
    const byte_t *row = (slots ? slots[e] : w.p) + size_t(w.row(r)) * w.bytes;
    float partial = 0, vec[256];
    for (int j = lane; j < blocks; j += 32) {
        decode_block(w.type, row + j * bytes, vec, n);
        for (int i = 0; i < n; i++)
            partial += x[e * stride + n * j + i] * vec[i];
    }
    partial = sum(partial);
    if (!lane)
        y[e * w.m + r] = partial;
}
#include "mx.cuh"
// UD-Q3_K_XL uses MXFP4 experts, Q6_K projections and a Q5_K LM head.
// Keep the generic block/lane reduction order, but consume each group in
// registers instead of dispatching a 256-float temporary for every block.
template<int Q,bool packed,int M>
__device__ __forceinline__ void mixed_rows(W w,const byte_t *row,const float *const (&src)[M],
                                           float (&acc)[M],int lane){
    constexpr int N=Q==39 ? 32 : 256;
    for(int j=lane;j<w.n/N;j+=32) {
        auto mac=[&](int k,float v){
#pragma unroll
            for(int m=0;m<M;m++) acc[m]+=src[m][j*N+k]*v;
        };
        if constexpr(Q==39) {
            if(M==1 && packed && (w.bytes&3)==0) {
                acc[0]=mx_block_dot(reinterpret_cast<const unsigned*>(row),j,src[0]+j*N,acc[0]);
                continue;
            }
            const auto &b=((const block_mxfp4 *)row)[j];
            const float d=e8m0_to_fp32_half(b.e);
#pragma unroll
            for(int h=0;h<32;h++) {
                // Inline the 8 MXFP4 magnitudes without divergent constant loads.
                unsigned q=b.qs[h%16]>>(4*(h/16));
                int mag=int((0xc8643210u>>((q&7)*4))&15);
                mac(h,(d*((q&8) ? -mag : mag)));
            }
        } else if constexpr(Q==18 || Q==21) {
            // Expand IQ3 in 32-value groups. Preserve generic's lane assignment,
            // scale rounding and FMA sequence, without the local float[256].
            const byte_t *p=row+j*(Q==18 ? 98 : sizeof(block_iq3_s));
            const float d=fp16_to_fp32(((const uint16_t*)p)[0]);
#pragma unroll 1
            for(int g=0;g<8;g++) {
                const auto *qs=p+2+8*g;
                unsigned aux=0;
                float scale;
                if constexpr(Q==18) {
                    memcpy(&aux,p+66+4*g,sizeof(aux));
                    scale=d*(0.5f+(aux>>28))*0.5f;
                } else {
                    const auto &b=*(const block_iq3_s*)p;
                    aux=b.qh[g];
                    scale=d*(1+2*((b.scales[g/2]>>(4*(g%2)))&15));
                }
#pragma unroll
                for(int l=0;l<4;l++) {
                    unsigned signs;
                    if constexpr(Q==18) signs=sign_byte((aux>>(7*l))&127);
                    else signs=((const block_iq3_s*)p)->signs[g*4+l];
#pragma unroll
                    for(int u=0;u<2;u++) {
                        int k=2*l+u;
                        unsigned v;
                        if constexpr(Q==18) v=iq3xxs_grid[qs[k]];
                        else v=iq3s_grid[qs[k]|(((aux>>k)&1)<<8)];
#pragma unroll
                        for(int h=0;h<4;h++) {
                            const float w=scale*((v>>(8*h))&255);
                            mac(g*32+k*4+h,((signs>>(4*u+h))&1 ? -w : w));
                        }
                    }
                }
            }
        } else if constexpr(Q==29) {
            const byte_t *p = row + j * 56;
            unsigned bits = ((p[49] >> 4)) | ((p[51] >> 4) << 4) | ((p[53] >> 4) << 8) | ((p[55] >> 4) << 12);
            const float d = fp16_to_fp32(uint16_t(bits));
#pragma unroll 1
            for (int u = 0; u < 16; u++) {
                int sub = (nano16(p + 48 + 2 * (u >> 2)) >> (3 * (u & 3))) & 7;
                float scale = d * float(1 + 2 * sub);
#pragma unroll
                for (int o = 0; o < 2; o++) {
                    int m = nibble(p[32 + u], o);
                    unsigned code = p[2 * u + o] | ((m & 7) << 8);
                    float delta = (m & 8) ? -0.125f : 0.125f;
                    uint64_t grid = iq1s_grid[code];
#pragma unroll
                    for (int h = 0; h < 8; h++) {
                        int coeff = int8_t(grid >> (8 * h));
                        mac(u * 16 + o * 8 + h,(scale * (coeff + delta)));
                    }
                }
            }
        } else if constexpr(Q==14) {
            const auto &b=((const block_q6_K *)row)[j];
            const float d=fp16_to_fp32(b.d);
#pragma unroll 1
            for(int g=0;g<8;g++) {
                const int t=g%4;
                const uint8_t *lo=b.ql+64*(g/4)+32*(t%2), *hi=b.qh+32*(g/4);
#pragma unroll
                for(int k=0;k<32;k++) {
                    const int q=((lo[k]>>(4*(t/2)))&15) | (((hi[k]>>(2*t))&3)<<4);
                    mac(g*32+k,(d*b.scales[2*g+k/16]*(q-32)));
                }
            }
        } else {
            const auto &b=((const block_q5_K *)row)[j];
#pragma unroll 1
            for(int g=0;g<8;g++) {
                uint8_t sc,m;
                get_scale_min_k4(g,b.scales,&sc,&m);
                const float d=fp16_to_fp32(b.data.d)*sc, off=fp16_to_fp32(b.data.dmin)*m;
#pragma unroll
                for(int k=0;k<32;k++) {
                    int q=((b.qs[(g/2)*32+k]>>(4*(g%2)))&15) | (((b.qh[k]>>g)&1)<<4);
                    mac(g*32+k,(d*q-off));
                }
            }
        }
    }
}
template<int Q,bool packed=true>
__global__ void mixed_linear(W w, const float *x, float *y, int stride, const byte_t **slots) {
    int r = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (r >= w.m) return;
    const int lane=threadIdx.x%32, e=blockIdx.y;
    x += blockIdx.z*P + e*stride;
    y += blockIdx.z*(w.m==V ? V : P);
    const byte_t *base=slots ? slots[blockIdx.z*2*K+e] : w.p;
    if constexpr(Q==39) if(!base) { if(!lane) y[e*w.m+r]=0; return; }
    const byte_t *row=base + size_t(w.row(r))*w.bytes;
    const float *src[1]={x};
    float accum[1]={};
    mixed_rows<Q,packed>(w,row,src,accum,lane);
    float s=accum[0];
    s=sum(s);
    if(!lane) y[e*w.m+r]=s;
}
// K-quant striping and kernels live in verify_k.cuh (transpose_k + striped_k).

#include "quant_kernels.cuh"
#include "verify_k.cuh"
__global__ void embed_any(W w, const int *id, float *out, int lanes) {
    id += blockIdx.z + blockIdx.y; out += blockIdx.z * 3 * E + blockIdx.y * P;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= w.n)
        return;
    int n = width(w.type), blk = i / n, off = i % n;
    float v = coefficient(w.type, w.p + size_t(*id) * w.bytes + blk * (w.bytes / (w.n / n)), off, n);
    for (int l = 0; l < lanes; l++)
        out[i * lanes + l] = v;
}
// Reuse each dense Q8 weight across token rows without changing the
// accumulation order or quantizing a second time.
template<int N>
__global__ void q8_tile(W w, const Act *a, float *y) {
    int r=(blockIdx.x*blockDim.x+threadIdx.x)/32, lane=threadIdx.x%32;
    if (r>=w.m) return;
    auto row=w.p + size_t(w.row(r))*w.bytes;
    float acc[N]={};
    for (int j=lane; j<w.n/32; j+=32) {
#pragma unroll
        for (int t=0; t<N; ++t) acc[t]+=dot32<8>(row,j,a[t*2048+j]);
    }
#pragma unroll
    for (int t=0; t<N; ++t) {
        float v=sum(acc[t]);
        if (!lane) y[t*(w.m==V?V:P)+r]=v;
    }
}
// Keep each group of 32 original Q8_0 blocks in exactly 1088 bytes.
// Store scales and DP4A words in separate warp-contiguous stripes.
__global__ void stripe_q8(byte_t *data) {
    __shared__ unsigned short raw[32*17];
    auto group=data+size_t(blockIdx.x)*1088;
    int t=threadIdx.x;
    for(int i=t;i<544;i+=256) raw[i]=reinterpret_cast<unsigned short*>(group)[i];
    __syncthreads();
    if(t<32) reinterpret_cast<unsigned short*>(group)[t]=raw[t*17];
    int j=(t%32)*17+1+(t/32)*2;
    reinterpret_cast<unsigned*>(group+64)[t]=raw[j]|(unsigned(raw[j+1])<<16);
}

template<int N>
__global__ void striped_q8(W w,const Act *a,float *y) {
    int r=blockIdx.x*8+threadIdx.x/32, lane=threadIdx.x%32;
    if(r>=w.m) return;
    const auto row=w.p+size_t(w.row(r))*w.bytes;
    float acc[N]={};
    for(int j=lane;j<w.n/32;j+=32) {
        auto group=row+size_t(j/32)*1088;
        float d=float(reinterpret_cast<const half*>(group)[lane]);
        int v[N]={};
#pragma unroll
        for(int i=0;i<8;i++) {
            int z=reinterpret_cast<const int*>(group+64)[i*32+lane];
#pragma unroll
            for(int t=0;t<N;t++)
                v[t]=__dp4a(z,a[t*2048+j].q[i],v[t]);
        }
#pragma unroll
        for(int t=0;t<N;t++) acc[t]+=d*a[t*2048+j].scale*v[t];
    }
#pragma unroll
    for(int t=0;t<N;t++) {
        float z=sum(acc[t]);
        if(!lane)y[t*(w.m==V?V:P)+r]=z;
    }
}

template <int Q,int Groups=0>
__global__ void linear(W w, const float *x, const Act *a, float *y, int stride, const byte_t **slots) {
    x += blockIdx.z * P; a += blockIdx.z * 2048; y += blockIdx.z * (w.m == V ? V : P);
    if (slots) slots += blockIdx.z * 2 * K;
    int r = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32, e = blockIdx.y;
    if (r >= w.m)
        return;
    const byte_t *base = slots ? slots[e] : w.p;
    if (!base) {
        if (lane == 0) y[e * w.m + r] = 0.f;
        return;
    }
    const byte_t *row = base + size_t(w.row(r)) * w.bytes;
    float s = 0;
    if constexpr (Q == 0 || Q == 1 || Q == 30 || Q == 43) {
        for (int i = lane; i < w.n; i += 32) {
            float v = Q == 0    ? ((const float *)row)[i]
                      : Q == 1  ? float(((const half *)row)[i])
                      : Q == 30 ? __uint_as_float(unsigned(((const uint16_t *)row)[i]) << 16)
                                : fast_fp8(row[i]);
            s += v * x[e * stride + i];
        }
    } else {
        float acc[1] = {0.f};
        for (int j = lane; j < (Groups ? Groups : w.n / 32); j += 32) {
            const Act *ptrs[1] = {a + e * (stride / 32) + j};
            dot32_m<Q, 1>(row, j, ptrs, acc);
        }
        s = acc[0];
    }
    s = sum(s);
    if (lane == 0)
        y[e * w.m + r] = s;
}
__global__ void embed(W w, int *in, float *state) {
    in += blockIdx.z; state += blockIdx.z * 3 * E;
    int i = blockIdx.x * 256 + threadIdx.x;
    auto &b = ((const block_q8_0 *)(w.p + size_t(*in) * w.bytes))[i / 32];
    float v = float(b.d) * b.qs[i & 31];
    state[3 * i] = state[3 * i + 1] = state[3 * i + 2] = v;
}
__device__ float blocksum(float a) {
    __shared__ float tmp[32];
    int i = threadIdx.x;
    a = sum(a);
    if (i % 32 == 0)
        tmp[i / 32] = a;
    __syncthreads();
    float v = sum(i % 32 < blockDim.x / 32 ? tmp[i % 32] : 0.f);
    __syncthreads();
    return v;
}
__global__ void norm(const float *x, const float *read, const float *weight, float *out, int n, float eps,
                     const float *bias = nullptr, int pitch = P, Act *qout = nullptr) {
    x += blockIdx.z * (read ? 3 * E : P); out += blockIdx.z * pitch;
    if (qout) qout += blockIdx.z * 2048;
    int j = threadIdx.x;
    float v = 0, m = 0;
    if (bias) {
        for (int i = j; i < n; i += blockDim.x)
            m += x[i];
        m = blocksum(m) / n;
    }
    if ((n & 31) == 0 && n <= blockDim.x * 12) {
        int nw = blockDim.x >> 5, w = j >> 5, l = j & 31, ng = n >> 5;
        float vals[12];
        int c = 0;
        for (int g = w; g < ng; g += nw) {
            int i = (g << 5) + l;
            float t = read ? fmaf(read[0], x[3 * i], fmaf(read[1], x[3 * i + 1], read[2] * x[3 * i + 2]))
                           : x[i] - m;
            vals[c++] = t;
            v += t * t;
        }
        float f = rsqrtf(blocksum(v) / n + eps);
        c = 0;
        for (int g = w; g < ng; g += nw) {
            int i = (g << 5) + l;
            float y = vals[c++] * f * weight[i] + (bias ? bias[i] : 0.f);
            out[i] = y;
            if (qout) quant_warp_write(y, qout + g, l);
        }
    } else {
        for (int i = j; i < n; i += blockDim.x) {
            float t = read ? fmaf(read[0], x[3 * i], fmaf(read[1], x[3 * i + 1], read[2] * x[3 * i + 2]))
                           : x[i] - m;
            out[i] = t;
            v += t * t;
        }
        float f = rsqrtf(blocksum(v) / n + eps);
        for (int i = j; i < n; i += blockDim.x)
            out[i] = out[i] * f * weight[i] + (bias ? bias[i] : 0.f);
    }
}
template<class T>
__global__ void merge(float *s, const T *mix, const float *w, const float *x, const float *z) {
    s += blockIdx.z * 3 * E; x += blockIdx.z * P; if(z) z += blockIdx.z * P;
    int i = blockIdx.x * 256 + threadIdx.x;
    float u = x[i] + (z ? z[i] : 0.f), a = float(__float2half(s[i * 3])),
          b = float(__float2half(s[i * 3 + 1])), c = float(__float2half(s[i * 3 + 2]));
#pragma unroll
    for (int l = 0; l < 3; l++) {
        float h = a * float(mix[3 * l]) + b * float(mix[3 * l + 1]) + c * float(mix[3 * l + 2]);
        s[3 * i + l] = __fadd_rn(float(__float2half(h)), __fmul_rn(w[l], u));
    }
}
#include "fusion.cuh"
// Wall time exposed to the main stream at the join, not a sum of
// overlapping stream durations. Only enabled for cache calibration.
struct JoinTime { unsigned long long begin, ns, calls; };
__global__ void measure_join(JoinTime *p,bool finish){
    unsigned long long now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    if(!finish) p->begin=now;
    else { p->ns+=now-p->begin; p->calls++; }
}
// Build shifted target features from committed tokens only. There is no
// predecessor for BOS. Never consume rejected positions in the verifier.
__global__ void shifted_h(float *out,const float *taps,const float *previous,const int *steps) {
    int t=blockIdx.z,j=threadIdx.x+256*blockIdx.x;
    out[t*P+j]=t ? taps[(t-1)*5*E+4*E+j] : (*steps ? previous[j] : 0.f);
}
__global__ void mtp_add(float *dst,const float *x,const float *y){
    int i=blockIdx.x*256+threadIdx.x;
    dst[i]+=x[i]+(y ? y[i] : 0.f);
}
__global__ void mtp_bind(const int *id,const byte_t **ptr,W up,W down){
    int k=threadIdx.x;
    ptr[k]=up.p+size_t(id[k])*up.bytes*F;
    ptr[K+k]=down.p+size_t(id[k])*down.bytes*D;
}
__global__ void act(float *x) {
    x += blockIdx.z * P;
    int i = blockIdx.x * 256 + threadIdx.x;
    float y = fmaxf(0.f, 16.f * tanhf(x[i] / 16.f));
    x[i] = y * y;
}
__global__ void act_quant(const float *x, Act *qout) {
    x += blockIdx.z * P;
    qout += blockIdx.z * 2048;
    int i = blockIdx.x * 256 + threadIdx.x;
    float y = fmaxf(0.f, 16.f * tanhf(x[i] / 16.f));
    y = y * y;
    quant_warp_write(y, qout + (i >> 5), i & 31);
}
__global__ void reduce_norm_quant(const float *parts, const float *weights, const float *rw,
                                  float *out, Act *qout) {
    static_assert(D == 768);
    parts += blockIdx.z * P;
    weights += blockIdx.z * K;
    out += blockIdx.z * P;
    if (qout) qout += blockIdx.z * 2048;
    int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float vals[3], v = 0.f;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        int g = w + c * 8;
        int i = (g << 5) + lane;
        float s = 0.f;
#pragma unroll
        for (int e = 0; e < K; ++e) s = fmaf(parts[e * D + i], weights[e], s);
        vals[c] = s;
        v += s * s;
    }
    float f = rsqrtf(blocksum(v) / D + 1e-5f);
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        int g = w + c * 8;
        int i = (g << 5) + lane;
        float y = vals[c] * f * rw[i];
        out[i] = y;
        if (qout) quant_warp_write(y, qout + g, lane);
    }
}
__global__ void conv_l2(float *x, float *hist, const float *w, float *next) {
    int i = blockIdx.x * 128 + threadIdx.x;
    hist += 3 * i;
    w += 4 * i;
    float xi = x[i];
    float y = silu(w[0] * hist[0] + w[1] * hist[1] + w[2] * hist[2] + w[3] * xi);
    next += 3 * i;
    next[0] = hist[1];
    next[1] = hist[2];
    next[2] = xi;
    if (blockIdx.x < 96)
        y *= rsqrtf(blocksum(y * y) + 1e-6f);
    x[i] = y;
}
template <int M>
__global__ void conv_l2_batch(float *x, float *hist, const float *w, float *branch, bool verify) {
    int i = blockIdx.x * 128 + threadIdx.x;
    float h0 = hist[3 * i], h1 = hist[3 * i + 1], h2 = hist[3 * i + 2];
    float w0 = w[4 * i], w1 = w[4 * i + 1], w2 = w[4 * i + 2], w3 = w[4 * i + 3];
    constexpr int span = HIST + STATE;
#pragma unroll
    for (int t = 0; t < M; ++t) {
        float xi = x[t * P + i];
        float y = silu(w0 * h0 + w1 * h1 + w2 * h2 + w3 * xi);
        h0 = h1; h1 = h2; h2 = xi;
        if (verify) {
            float *dst = branch + t * span + 3 * i;
            dst[0] = h0; dst[1] = h1; dst[2] = h2;
        }
        if (blockIdx.x < 96)
            y *= rsqrtf(blocksum(y * y) + 1e-6f);
        x[t * P + i] = y;
    }
    if (!verify) {
        hist[3 * i] = h0; hist[3 * i + 1] = h1; hist[3 * i + 2] = h2;
    }
}
static constexpr int SAMPLE_CAP = 512;
__global__ void filter_minp(const float *logits_base, const int *answer,
                            float inv_temp, float log_minp, int need_sum,
                            int *counts, float *sums, int *out_ids, float *out_vals) {
    int r = blockIdx.y;
    const float *row = logits_base + size_t(r) * V;
    const int *ans = answer + r * 1025;
    float m = row[ans[ans[1024]]];
    float thresh = m + (log_minp / inv_temp) - 1e-4f;
    int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    int base_id = idx4 * 4;
    float4 v4 = reinterpret_cast<const float4 *>(row)[idx4];
    float vs[4] = {v4.x, v4.y, v4.z, v4.w};
    int lane = threadIdx.x & 31;
    if (need_sum) {
        float ls = expf((vs[0] - m) * inv_temp) + expf((vs[1] - m) * inv_temp) +
                   expf((vs[2] - m) * inv_temp) + expf((vs[3] - m) * inv_temp);
        ls = sum(ls);
        if (lane == 0) atomicAdd(&sums[r], ls);
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        bool hit = (vs[k] >= thresh);
        unsigned mask = __ballot_sync(0xffffffff, hit);
        if (mask) {
            int wcnt = __popc(mask);
            int wbase = 0;
            if (lane == 0) wbase = atomicAdd(&counts[r], wcnt);
            wbase = __shfl_sync(0xffffffff, wbase, 0);
            if (hit) {
                int pos = wbase + __popc(mask & ((1u << lane) - 1u));
                if (pos < SAMPLE_CAP) {
                    out_ids[r * SAMPLE_CAP + pos] = base_id + k;
                    out_vals[r * SAMPLE_CAP + pos] = vs[k];
                }
            }
        }
    }
}
__global__ void conv(float *x, float *hist, const float *w, float *next) {
    int i = blockIdx.x * 256 + threadIdx.x;
    hist += 3 * i;
    w += 4 * i;
    float y = w[0] * hist[0] + w[1] * hist[1] + w[2] * hist[2] + w[3] * x[i];
    next += 3 * i;
    next[0] = hist[1];
    next[1] = hist[2];
    next[2] = x[i];
    x[i] = silu(y);
}
template <int M>
__global__ void conv_batch(float *x, float *hist, const float *w, float *branch, bool verify) {
    int i = blockIdx.x * 256 + threadIdx.x;
    float h0 = hist[3 * i], h1 = hist[3 * i + 1], h2 = hist[3 * i + 2];
    float w0 = w[4 * i], w1 = w[4 * i + 1], w2 = w[4 * i + 2], w3 = w[4 * i + 3];
    constexpr int span = HIST + STATE;
#pragma unroll
    for (int t = 0; t < M; ++t) {
        float xi = x[t * P + i];
        float y = w0 * h0 + w1 * h1 + w2 * h2 + w3 * xi;
        h0 = h1; h1 = h2; h2 = xi;
        x[t * P + i] = silu(y);
        if (verify) {
            float *dst = branch + t * span + 3 * i;
            dst[0] = h0; dst[1] = h1; dst[2] = h2;
        }
    }
    if (!verify) {
        hist[3 * i] = h0; hist[3 * i + 1] = h1; hist[3 * i + 2] = h2;
    }
}
__global__ void l2(float *x) {
    x += blockIdx.z * P;
    int i = blockIdx.x * 128 + threadIdx.x;
    float a = x[i];
    x[i] = a * rsqrtf(blocksum(a * a) + 1e-6f);
}
__global__ void gdp(float *state, const float *x, const float *alpha, const float *beta, const float *A,
                    const float *dt, float *out, float *next) {
    int h = blockIdx.y, i = blockIdx.x * 8 + threadIdx.x / 32, l = threadIdx.x % 32;
    float b = alpha[h] + dt[h], g = expf(A[h] * (b > 20.f ? b : log1pf(expf(b))));
    state += (64 * h + i) * 128;
    next += (64 * h + i) * 128;
    float s[4];
#pragma unroll
    for (int r = 0; r < 4; r++)
        s[r] = state[l + 32 * r] * g;
#pragma unroll
    for (int t = 0; t < 3; t++) {
        const float *k = x + 3072 + (24 * t + h) * 128;
        float dot = 0;
#pragma unroll
        for (int r = 0; r < 4; r++)
            dot += k[l + 32 * r] * s[r];
        float dv = (x[12288 + (24 * t + h) * 64 + i] - sum(dot)) * sig(beta[t * 24 + h]);
#pragma unroll
        for (int r = 0; r < 4; r++)
            s[r] += dv * k[l + 32 * r];
    }
    float v = 0;
#pragma unroll
    for (int r = 0; r < 4; r++) {
        v += x[h * 128 + l + 32 * r] * s[r];
        next[l + 32 * r] = s[r];
    }
    v = sum(v);
    if (!l)
        out[h * 64 + i] = v * 0.08838834764831845f;
}
template <int M>
__global__ void gdp_batch(float *state, const float *x, const float *alpha, const float *beta, const float *A,
                          const float *dt, float *out, float *branch, bool verify) {
    int h = blockIdx.y, i = blockIdx.x * 8 + threadIdx.x / 32, l = threadIdx.x % 32;
    float a_h = A[h], dt_h = dt[h];
    float *st_ptr = state + (64 * h + i) * 128;
    float s[4];
#pragma unroll
    for (int r = 0; r < 4; r++) s[r] = st_ptr[l + 32 * r];
    constexpr int span = HIST + STATE;
    for (int tok = 0; tok < M; ++tok) {
        float b = alpha[tok * P + h] + dt_h;
        float g = expf(a_h * (b > 20.f ? b : log1pf(expf(b))));
#pragma unroll
        for (int r = 0; r < 4; r++) s[r] *= g;
        const float *xt = x + tok * P;
        const float *bt = beta + tok * P;
#pragma unroll
        for (int t = 0; t < 3; t++) {
            const float *k = xt + 3072 + (24 * t + h) * 128;
            float dot = 0;
#pragma unroll
            for (int r = 0; r < 4; r++) dot += k[l + 32 * r] * s[r];
            float dv = (xt[12288 + (24 * t + h) * 64 + i] - sum(dot)) * sig(bt[t * 24 + h]);
#pragma unroll
            for (int r = 0; r < 4; r++) s[r] += dv * k[l + 32 * r];
        }
        float v = 0;
#pragma unroll
        for (int r = 0; r < 4; r++) v += xt[h * 128 + l + 32 * r] * s[r];
        if (verify) {
            float *dst = branch + tok * span + HIST + (64 * h + i) * 128;
#pragma unroll
            for (int r = 0; r < 4; r++) dst[l + 32 * r] = s[r];
        }
        v = sum(v);
        if (!l) out[tok * P + h * 64 + i] = v * 0.08838834764831845f;
    }
    if (!verify) {
#pragma unroll
        for (int r = 0; r < 4; r++) st_ptr[l + 32 * r] = s[r];
    }
}
__global__ void gated(float *x, const float *gate, const float *w) {
    x += blockIdx.z * P; gate += blockIdx.z * P;
    int i = blockIdx.x * 64 + threadIdx.x;
    float t = x[i] * silu(gate[i]);
    float f = rsqrtf(blocksum(t * t) / 64 + 1e-5f);
    x[i] = t * f * w[i];
}

__device__ int maxloc(float v, int id) {
    float m = mx(v);
    int t = v == m ? id : INT_MAX;
#if __CUDA_ARCH__ >= 800
    return __reduce_min_sync(0xffffffff,t);
#else
    for (int i = 16; i; i /= 2)
        t = min(t, __shfl_xor_sync(0xffffffff, t, i));
    return t;
#endif
}
__global__ void top(const float *x, int *ids, float *vals, int n) {
    x += blockIdx.z * (vals ? V : P); ids += blockIdx.z * 1025; if(vals) vals += blockIdx.z * P;
    __shared__ float a[32];
    __shared__ int b[32];
    int j = threadIdx.x, t = blockIdx.x * blockDim.x + j;
    float v = t < n ? x[t] : -INFINITY;
    int p = maxloc(v, t);
    v = mx(v);
    if (j % 32 == 0) {
        a[j >> 5] = v;
        b[j >> 5] = p;
    }
    __syncthreads();
    if (j < 32) {
        float u = j < blockDim.x / 32 ? a[j] : -INFINITY;
        int z = maxloc(u, j < blockDim.x / 32 ? b[j] : INT_MAX);
        float m = mx(u);
        if (!j) {
            ids[blockIdx.x] = z;
            if (vals)
                vals[blockIdx.x] = m;
        }
    }
}
// Identical score and lower-ID tie break for prefill and verification.
// All lane-local accesses use compile-time offsets, keeping the 16 scores
// in registers even when selecting the ninth and tenth experts.
__device__ __forceinline__ void route_top_k(const float *logit,const float *bias,
                                             int *ids,float *weights) {
    const int lane=threadIdx.x;
    float v[16], scores[16], den=0.f, own_weight=0.f;
    int own_id=0;
#pragma unroll
    for(int j=0;j<16;j++){
        v[j]=sig(logit[32*j+lane]);
        scores[j]=v[j]+bias[32*j+lane];
    }
#pragma unroll 1
    for(int k=0;k<K;k++){
        float local[16];
#pragma unroll
        for(int j=0;j<16;j++) local[j]=scores[j];
#pragma unroll
        for(int width=8;width>0;width>>=1){
#pragma unroll
            for(int j=0;j<width;j++) local[j]=fmaxf(local[j],local[j+width]);
        }
        float best=mx(local[0]);
        int id=INT_MAX;
#pragma unroll
        for(int j=15;j>=0;j--) if(scores[j]==best) id=32*j+lane;
#if __CUDA_ARCH__ >= 800
        id=__reduce_min_sync(0xffffffff,id);
#else
#pragma unroll
        for(int d=16;d;d>>=1) id=min(id,__shfl_xor_sync(0xffffffff,id,d));
#endif
        float weight=0.f;
#pragma unroll
        for(int j=0;j<16;j++) if(id==32*j+lane){
            weight=v[j];
            scores[j]=-INFINITY;
        }
        weight=__shfl_sync(0xffffffff,weight,id&31);
        den+=weight;
        if(k==lane){ own_weight=weight; own_id=id; }
    }
    if(lane<K){
        ids[lane]=own_id;
        weights[lane]=own_weight/fmaxf(den,6.103515625e-5f)*3.16f;
    }
}
__global__ void route(float *logit, const float *bias, int *ids, float *weights) {
    route_top_k(logit+blockIdx.z*P,bias,ids+blockIdx.z*K,weights+blockIdx.z*K);
}
// Routing is exact. Cache scores affect eviction only, never expert selection.
// A temporary slot belongs to one device KV allocation. "until" is
// the first token whose KV bytes would overlap the slot.
struct Spare { byte_t *ptr; int until; };
struct Bank {
    int *keys, *age;
    byte_t *pool;
    int count;
    const Spare *spare=nullptr;
    int fixed=0;
    int *usage=nullptr;
    // Per-expert reuse deadlines survive eviction within one request.
    // Device-only metadata, independent of token order and router weights.
    int *reuse=nullptr;
    // Elastic VMM live upper bound (device pointer, <= count) so shrinking never needs graph recapture.
    int *live_limit=nullptr;
    // Dedicated scratch + heat-margin admission filter (slots [hot_limit..perm_lim-1] are transient scratch).
    int hot_limit=0;
    int *heat=nullptr;
    int admit_min_uses=2;
    int admit_margin_x10=16;
    const uint8_t *peer_own=nullptr;
};
// A speculative route hint can only move bytes. The target still routes
// and verifies every token. History never leaves device memory.
struct DraftHint {
    unsigned sketch,anchor,ready,tag[1024];
    int history[1024][K],id[K],dest[K],miss[K];
    const byte_t *slots[2*K];
    unsigned attempts,copied,useful;
};
__global__ void hint_signature(DraftHint *h,const float *x,const int *candidate) {
    int lane=threadIdx.x;
    float a=0;
    for(int i=lane;i<E;i+=32) a+=x[i]*((i&32)?-1.f:1.f);
    unsigned sig=__ballot_sync(0xffffffff,a>=0);
    if(!lane){h->sketch=sig;h->anchor=*candidate;h->ready=1;}
}
__global__ void hint_lookup(DraftHint *h,const int *input) {
    int t=threadIdx.x;
    unsigned key=h->anchor*2654435761u ^ (h->sketch&63u);
    unsigned slot=(key^(key>>16))&1023u;
    bool ok=h->ready && h->anchor==unsigned(*input) && h->tag[slot]==(key|0x80000000u);
    if(t<K)h->id[t]=(ok && t<3)?h->history[slot][t]:-1;
    if(!t && ok)h->attempts++;
}
__global__ void hint_train(DraftHint *h,const int *input,const int *ids,int n) {
    if(!h->ready || h->anchor!=unsigned(*input)){h->ready=0;return;}
    unsigned key=h->anchor*2654435761u ^ (h->sketch&63u);
    unsigned slot=(key^(key>>16))&1023u;
    for(int i=0;i<K;i++){
        h->history[slot][i]=ids[i];
        if(h->miss[i]){
            h->copied++;
            for(int j=0;j<n;j++)if(h->id[i]==ids[j]){h->useful++;break;}
        }
    }
    h->tag[slot]=key|0x80000000u;
    h->ready=0;
}
__global__ void select_slots(Bank b, int *ids, int *dest, int *miss, int *step, int *stats) {
    __shared__ int age[512], hit[10];
    int t = threadIdx.x;
    if (t < 10)
        hit[t] = -1;
    __syncthreads();
    for (int j = t; j < b.count; j += 128) {
        int key = b.keys[j], a = b.age[j];
#pragma unroll
        for (int k = 0; k < K; k++)
            if (ids[k] == key) {
                hit[k] = j;
                a = *step + 1;
            }
        age[j] = a;
    }
    __syncthreads();
    // One writer per ordered launch on the transfer stream. Include cache reuse
    // within a batch and speculative work even when its suffix is rejected.
    if (!t) {
        int hits = 0;
        for (int k = 0; k < K; k++) hits += hit[k] >= 0;
        if(b.usage) {b.usage[0]+=K-hits; b.usage[1]+=K;}
        stats[0] += hits;
        stats[1] += K;
    }
    if (t < 32) {
        for (int k = 0; k < K; k++) {
            int slot = hit[k];
            if (slot < 0) {
                int val = INT_MAX;
                for (int j = t; j < b.count; j += 32)
                    val = min(val, age[j] * 512 + j);
                for (int x = 16; x; x >>= 1)
                    val = min(val, __shfl_xor_sync(0xffffffff, val, x));
                slot = val % 512;
                if (!t) {
                    age[slot] = *step + 1;
                    b.keys[slot] = ids[k];
                }
                __syncwarp();
            }
            if (!t) {
                dest[k] = slot;
                miss[k] = (hit[k] < 0);
                b.age[slot] = *step + 1;
            }
        }
    }
}
// Protect the whole batch before assigning misses. Repeated IDs in the
// batch share one transfer. Rank victims concurrently for small banks.
template<int N>
__global__ void select_batch(Bank b,const int *ids,int *dest,int *miss,
                             const int *epoch,int *stats,int n,const int *step=nullptr,bool cpu=false,int cpu_cap=1,
                             int *queue=nullptr, ExpGroups *groups=nullptr, int up_bytes=0, int pair_bytes=0) {
    static_assert((N==128 || N==256 || N==512) && K==10, "cache rank and ballot layout");
    __shared__ int first[512], slot[512], pending[8*K], wanted, bypassed;
    __shared__ unsigned scores[N], bypass;
    __shared__ uint8_t used_s[512];
    if(!threadIdx.x) { bypass=~0u; bypassed=0; }
    int t=threadIdx.x;
    int now=*epoch;
    // On partial GPU banks the next touch often arrives after a short LRU
    // turnover. Keep a decaying deadline per expert, even across eviction.
    const bool retain=queue && b.reuse && b.count>=80 && b.count<=256;
    for(int j=t;j<512;j+=N) {first[j]=INT_MAX;slot[j]=-1;}
    __shared__ int counts[3];
    __syncthreads();
    int id=t<n ? ids[t] : 0;
    if(t<n) atomicMin(first+id,t);
    __syncthreads();
    const int raw_fixed = b.spare ? b.fixed : b.count;
    const int perm_lim = b.live_limit ? min(raw_fixed, *b.live_limit) : raw_fixed;
    const int eff_count = b.count;
    const bool use_admit = (b.heat && b.hot_limit > 0 && b.hot_limit < perm_lim && b.admit_margin_x10 > 0);
    if (use_admit && ((now & 63) == 0)) {
        for (int j = t; j < 512; j += N) b.heat[j] >>= 1;
        __syncthreads();
    }
    unsigned score=~0u;
    if(t<eff_count && b.spare && t>=b.fixed && *step+n/K>b.spare[t-b.fixed].until) {
        // Invalidate even if this speculative suffix is later discarded.
        // The next batch may be shorter and expose the same storage again.
        b.keys[t]=-1;
        b.age[t]=0;
    } else if(t<eff_count && (t<perm_lim || t>=raw_fixed)) {
        int key=b.keys[t];
        int last=b.age[t];
        if(key>=0 && first[key]!=INT_MAX) {
            slot[key]=t;
            // Reward a recent hit for roughly half a bank turnover,
            // capped at two turnovers so that stale experts still age out.
            const int live=b.reuse ? max(0,b.reuse[key]-now) : 0;
            const int active_sz = perm_lim + (eff_count - raw_fixed);
            b.age[t]=retain ? now+min(64,live+20)+8
                            : min(now+active_sz/5,max(last,now)+max(1,active_sz/18)+min(active_sz/8,live/2));
        } else {
            score=(unsigned(last)<<9)|t;
        }
    }
    scores[t]=score;
    __syncthreads();
    bool fetch=t<n && first[id]==t && slot[id]<0 && !(b.peer_own && b.peer_own[id]);
    // Select CPU work before installing replacement keys. Only unique
    // misses may bypass. A CPU assignment then never evicts a valid GPU slot.
    if(cpu && cpu_cap>0) {
        int cap = cpu_cap > 8 ? 8 : cpu_cap;
        for(int s=0; s<cap; ++s) {
            if(fetch) {
                bool unique=true;
                for(int j=t+1;j<n;j++) if(ids[j]==id) unique=false;
                if(unique) {
                    unsigned cost=b.reuse ? max(0,b.reuse[id]-now) : 0;
                    atomicMin(&bypass,(cost<<8)|unsigned(t));
                }
            }
            __syncthreads();
            if(bypass!=~0u) {
                if(t==int(bypass&255)) fetch=false;
                if(!t) { bypassed++; bypass=~0u; }
                __syncthreads();
            } else {
                break;
            }
        }
    }
    if(b.reuse && t<n && first[id]==t) {
        int live=max(0,b.reuse[id]-now);
        // Count once per batch, including repeated draft routes.
        b.reuse[id]=now+(retain ? min(64,live+20) : min(32,live+6));
    }
    if(b.heat && t<n && first[id]==t) {
        b.heat[id]=min(255,b.heat[id]+1);
    }
    unsigned mask=__ballot_sync(0xffffffff,fetch);
    int warp=t/32, lane=t%32;
    if(!lane && warp<3) counts[warp]=__popc(mask);
    __syncthreads();
    if(t<n) miss[t]=fetch;
    if(fetch) {
        int prior=__popc(mask & ((1u<<lane)-1u));
        if(warp>=1) prior+=counts[0];
        if(warp>=2) prior+=counts[1];
        pending[prior]=id;
        if(queue) queue[1+prior]=t;
    }
    if(!t) {
        wanted=counts[0]+counts[1]+counts[2];
        if(queue) queue[0]=wanted;
        int absent=wanted+bypassed;
        if(b.usage) {b.usage[0]+=absent; b.usage[1]+=n;}
        stats[0]+=n-absent;
        stats[1]+=n;
    }
    __syncthreads();
    if(use_admit) {
        if(!t && wanted) {
            // Heat-margin admission + dedicated nscratch protection:
            //   1) Sort unique misses by descending heat (small: wanted <= 80).
            //   2) Fill empty slots first; then promote into hot slots [0..hot_limit-1]
            //      ONLY when cand_heat >= admit_min_uses and cand_heat*10 >= vic_heat*margin_x10.
            //   3) Remaining cold/one-off misses land in transient scratch [hot_limit..perm_lim-1].
            //   4) Excess misses beyond nscratch overflow to spare/oldest eligible hot slots.
            int hot_lim = min(b.hot_limit, perm_lim);
            for(int j=0;j<eff_count;j++) used_s[j]=(scores[j]==~0u) ? 1 : 0;
            for(int i=0;i<wanted;i++) {
                int best_i=i, best_h=b.heat[pending[i]];
                for(int j=i+1;j<wanted;j++) {
                    int hj=b.heat[pending[j]];
                    if(hj>best_h){ best_h=hj; best_i=j; }
                }
                if(best_i!=i){ int tmp_p=pending[i]; pending[i]=pending[best_i]; pending[best_i]=tmp_p; }
            }
            for(int m=0;m<wanted;m++) {
                int key=pending[m];
                int ch=b.heat[key];
                int chosen=-1;
                // Pass 1: empty slot anywhere in active [0..perm_lim-1] or spare [raw_fixed..eff_count-1].
                for(int j=0;j<eff_count;j++) if(!used_s[j] && (j<perm_lim || j>=raw_fixed) && b.keys[j]<0){ chosen=j; break; }
                // Pass 2: heat-gated promotion into hot core [0..hot_lim-1].
                if(chosen<0 && ch>=b.admit_min_uses) {
                    int vic=-1, vic_h=INT_MAX, vic_age=INT_MAX;
                    for(int j=0;j<hot_lim;j++) if(!used_s[j]) {
                        int kold=b.keys[j];
                        int vh=(kold>=0 && kold<512)?b.heat[kold]:0;
                        int va=b.age[j];
                        if(vh<vic_h || (vh==vic_h && va<vic_age)){ vic_h=vh; vic_age=va; vic=j; }
                    }
                    if(vic>=0 && ch*10 >= vic_h*b.admit_margin_x10) chosen=vic;
                }
                // Pass 3: transient scratch slots [hot_lim..perm_lim-1] (LRU).
                if(chosen<0) {
                    int vic=-1, vic_age=INT_MAX;
                    for(int j=hot_lim;j<perm_lim;j++) if(!used_s[j]) {
                        if(b.age[j]<vic_age){ vic_age=b.age[j]; vic=j; }
                    }
                    if(vic>=0) chosen=vic;
                }
                // Pass 4: spare slots [raw_fixed..eff_count-1] (LRU).
                if(chosen<0 && eff_count>raw_fixed) {
                    int vic=-1, vic_age=INT_MAX;
                    for(int j=raw_fixed;j<eff_count;j++) if(!used_s[j]) {
                        if(b.age[j]<vic_age){ vic_age=b.age[j]; vic=j; }
                    }
                    if(vic>=0) chosen=vic;
                }
                // Pass 5: overflow fallback (wide batch > nscratch) -> lowest-heat/oldest hot slot.
                if(chosen<0) {
                    int vic=-1, vic_h=INT_MAX, vic_age=INT_MAX;
                    for(int j=0;j<hot_lim;j++) if(!used_s[j]) {
                        int kold=b.keys[j];
                        int vh=(kold>=0 && kold<512)?b.heat[kold]:0;
                        int va=b.age[j];
                        if(vh<vic_h || (vh==vic_h && va<vic_age)){ vic_h=vh; vic_age=va; vic=j; }
                    }
                    chosen=vic;
                }
                if(chosen>=0) {
                    used_s[chosen]=1;
                    slot[key]=chosen;
                    int bonus=b.reuse ? min(eff_count/8,max(0,b.reuse[key]-now-6)/2) : 0;
                    b.age[chosen]=retain ? b.reuse[key] : now+bonus;
                    b.keys[chosen]=key;
                }
            }
        }
    } else if(score!=~0u && wanted) {
        int rank=0;
        for(int j=0;j<b.count;j++) if(scores[j]<score) rank++;
        if(rank<wanted) {
            int key=pending[rank];
            slot[key]=t;
            int bonus=b.reuse ? min(eff_count/8,max(0,b.reuse[key]-now-6)/2) : 0;
            b.age[t]=retain ? b.reuse[key] : now+bonus;
            b.keys[t]=key;
        }
    }
    __syncthreads();
    if(t<n) dest[t]=slot[id];
    if (groups) {
        // first[] already tracks unique routes. Preserve the original row
        // order and build the projection list before starting the PCIe copy.
        __shared__ int route_id[8*K];
        const bool leader=t<n && first[id]==t;
        const unsigned leaders=__ballot_sync(0xffffffff,leader);
        if(t<n) route_id[t]=id;
        if(!lane && warp<3) counts[warp]=__popc(leaders);
        __syncthreads();
        if(!t) groups->count=counts[0]+counts[1]+counts[2];
        if(leader) {
            int g=__popc(leaders & ((1u<<lane)-1u));
            if(warp>=1) g+=counts[0];
            if(warp>=2) g+=counts[1];
            int idx=slot[id];
            auto ptr=(b.spare && idx>=b.fixed) ? b.spare[idx-b.fixed].ptr : b.pool+size_t(idx)*pair_bytes;
            groups->up[g]=ptr;
            groups->dn[g]=ptr+up_bytes;
            int c=0;
            for(int j=t;j<n;++j) if(route_id[j]==id) {
                groups->rows[g][c]=j/K;
                groups->ks[g][c++]=j%K;
            }
            groups->deg[g]=c;
        }
    }
}
// Speculative prefetch selector for lookahead shadow routing (layer L+1).
// Never touches stats, b.usage, or b.reuse; respects spare KV tail deadlines; caps evictions.
template<int N>
__global__ void prefetch_select_batch(Bank b, const int *ids, int *dest, int *miss,
                                      const int *epoch, int n, const int *step) {
    static_assert((N==128 || N==512) && K==10, "prefetch layout");
    __shared__ int first[512], slot[512], pending[8*K], wanted;
    __shared__ unsigned scores[N];
    __shared__ int counts[3];
    int t=threadIdx.x;
    int now=*epoch;
    for(int j=t;j<512;j+=N) { first[j]=INT_MAX; slot[j]=-1; }
    __syncthreads();
    int id=t<n ? ids[t] : 0;
    if(t<n && id>=0 && id<512) atomicMin(first+id,t);
    __syncthreads();
    unsigned score=~0u;
    if(t<b.count && b.spare && t>=b.fixed && *step+n/K>b.spare[t-b.fixed].until) {
        b.keys[t]=-1;
        b.age[t]=0;
    } else if(t<b.count) {
        int key=b.keys[t];
        int last=b.age[t];
        if(key>=0 && first[key]!=INT_MAX) {
            slot[key]=t;
            // Mild touch only; never artificially starve real misses.
            b.age[t]=max(last, now);
        } else {
            score=(unsigned(last)<<9)|t;
        }
    }
    scores[t]=score;
    __syncthreads();
    bool fetch=(t<n && id>=0 && id<512 && first[id]==t && slot[id]<0);
    unsigned mask=__ballot_sync(0xffffffff,fetch);
    int warp=t/32, lane=t%32;
    if(!lane && warp<3) counts[warp]=__popc(mask);
    __syncthreads();
    if(fetch) {
        int prior=__popc(mask & ((1u<<lane)-1u));
        if(warp>=1) prior+=counts[0];
        if(warp>=2) prior+=counts[1];
        pending[prior]=id;
    }
    if(!t) {
        int max_evict = min(16, max(1, b.count / 6));
        wanted = min(max_evict, counts[0]+counts[1]+counts[2]);
    }
    __syncthreads();
    if(score!=~0u && wanted) {
        int rank=0;
        for(int j=0;j<b.count;j++) if(scores[j]<score) rank++;
        if(rank<wanted) {
            int key=pending[rank];
            slot[key]=t;
            b.age[t]=now;
            b.keys[t]=key;
        }
    }
    __syncthreads();
    if(t<n) {
        int sl = (id>=0 && id<512) ? slot[id] : -1;
        dest[t] = sl;
        miss[t] = (fetch && sl >= 0) ? 1 : 0;
    }
}
__device__ __forceinline__ int4 load_pcie_int4(const int4 *p) {
#if __CUDA_ARCH__ >= 800
    unsigned int x, y, z, w;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(x), "=r"(y), "=r"(z), "=r"(w) : "l"(p));
    return make_int4(int(x), int(y), int(z), int(w));
#else
    return __ldg(p);
#endif
}
__device__ __forceinline__ void store_cache_int4(int4 *p, int4 v) {
#if __CUDA_ARCH__ >= 800
    unsigned long long policy;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(policy));
#else
    *p = v;
#endif
}
__global__ void preload_experts(Bank b, const byte_t *up, const byte_t *dn, int a, int c) {
    int e = blockIdx.y;
    if (!blockIdx.x && !threadIdx.x) {
        b.keys[e] = e;
        b.age[e] = 1;
    }
    auto out = reinterpret_cast<int4 *>(b.pool + size_t(e) * (a + c));
    auto x = reinterpret_cast<const int4 *>(up + size_t(e) * a);
    auto y = reinterpret_cast<const int4 *>(dn + size_t(e) * c);
    int j = blockIdx.x * 256 + threadIdx.x, stride = gridDim.x * 256, end = (a + c) / 16, split = a / 16;
    for (; j < end; j += stride) {
        int4 v = load_pcie_int4(j < split ? x + j : y + (j - split));
        out[j] = v;
    }
}
// Keep route order and scatter exactly once. Publish UP pointer pairs
// before the first dependency; DOWN storage remains private to the copy
// stream until experts_ready. Each projection is a multiple of 16 bytes.
template<bool Down>
__global__ void fetch_projection(Bank b,const byte_t *weights,int bytes,int pitch,int up_bytes,
                                 const int *ids,const int *dest,const int *queue,
                                 const byte_t **slots,int n) {
    const int t=threadIdx.x;
    if(!Down && !blockIdx.x && t<n){
        const int slot=dest[t], j=t+(t/K)*K;
        const auto ptr=(b.spare && slot>=b.fixed) ? b.spare[slot-b.fixed].ptr : b.pool+size_t(slot)*pitch;
        slots[j]=ptr;
        slots[j+K]=ptr+up_bytes;
    }
    const int stride=gridDim.x*blockDim.x, end=bytes/16;
    const int jobs=queue[0];
    for(int r=0;r<jobs;++r){
        int k=queue[1+r],slot=dest[k];
        auto ptr=(b.spare && slot>=b.fixed) ? b.spare[slot-b.fixed].ptr : b.pool+size_t(slot)*pitch;
        auto dst=reinterpret_cast<int4*>(ptr+(Down?up_bytes:0));
        auto src=reinterpret_cast<const int4*>(weights+size_t(ids[k])*bytes);
        int j=blockIdx.x*blockDim.x+t;
        for(;j+3*stride<end;j+=4*stride){
            int4 v[4];
#pragma unroll
            for(int z=0;z<4;++z)v[z]=load_pcie_int4(src+j+z*stride);
#pragma unroll
            for(int z=0;z<4;++z)store_cache_int4(dst+j+z*stride,v[z]);
        }
        for(;j<end;j+=stride)store_cache_int4(dst+j,load_pcie_int4(src+j));
    }
}
// Run a bounded number of persistent CTAs so that a burst of misses cannot
// occupy all SMs while attention and the shared experts execute. Only first
// occurrences are queued. Duplicate routes still get independent slot pointers.
__global__ void fetch_queue(Bank b, const byte_t *up, const byte_t *dn, int a, int c,
                            const int *ids, const int *dest, const int *queue,
                            const byte_t **slots, int n) {
    const int t=threadIdx.x;
    if (!blockIdx.x && t<n) {
        const int slot=dest[t], j=t+(t/K)*K;
        const auto p=(b.spare && slot>=b.fixed) ? b.spare[slot-b.fixed].ptr : b.pool+size_t(slot)*(a+c);
        slots[j]=p;
        slots[j+K]=p+a;
    }
    const int jobs=queue[0];
    const int end=(a+c)/16, split=a/16, stride=gridDim.x*blockDim.x;
    for (int r=0; r<jobs; ++r) {
        const int k=queue[1+r], slot=dest[k], id=ids[k];
        auto p=(b.spare && slot>=b.fixed) ? b.spare[slot-b.fixed].ptr : b.pool+size_t(slot)*(a+c);
        auto out=reinterpret_cast<int4*>(p);
        auto x=reinterpret_cast<const int4*>(up+size_t(id)*a);
        auto y=reinterpret_cast<const int4*>(dn+size_t(id)*c);
        int j=blockIdx.x*blockDim.x+t;
        for(;j+3*stride<end;j+=4*stride) {
            int4 v[4];
#pragma unroll
            for(int z=0;z<4;z++) {
                int idx=j+stride*z;
                v[z]=load_pcie_int4(idx<split ? x+idx : y+(idx-split));
            }
#pragma unroll
            for(int z=0;z<4;z++) store_cache_int4(out+j+stride*z,v[z]);
        }
        for(;j<end;j+=stride) store_cache_int4(out+j,load_pcie_int4(j<split ? x+j : y+(j-split)));
    }
}
__global__ void fetch(Bank b, const byte_t *up, const byte_t *dn, int a, int c, const int *ids,
                      const int *dest, const int *miss, const byte_t **slots, bool staged=false) {
    ids += blockIdx.z * K; dest += blockIdx.z * K; miss += blockIdx.z * K; slots += blockIdx.z * 2 * K;
    int k = blockIdx.y;
    int slot=dest[k];
    if(slot<0) {
        if(!blockIdx.x && !threadIdx.x) slots[k]=slots[k+K]=nullptr;
        return;
    }
    auto p=(b.spare && slot>=b.fixed) ? b.spare[slot-b.fixed].ptr : b.pool+size_t(slot)*(a+c);
    if (!blockIdx.x && !threadIdx.x) {
        slots[k] = p;
        slots[k + K] = p + a;
    }
    if (!miss[k])
        return;
    int id = staged ? int(blockIdx.z) * K + k : ids[k];
    auto x = (const int4 *)(up + size_t(id) * a);
    auto y = (const int4 *)(dn + size_t(id) * c);
    // Pipeline independent PCIe reads with L1::no_allocate + L2::evict_last (SM 80+).
    int j=blockIdx.x*256+threadIdx.x, stride=gridDim.x*256, end=(a+c)/16, split=a/16;
    auto out=reinterpret_cast<int4*>(p);
    for(;j+3*stride<end;j+=4*stride) {
        int4 v[4];
#pragma unroll
        for(int z=0;z<4;z++) {
            int idx=j+stride*z;
            v[z]=load_pcie_int4(idx<split ? x+idx : y+(idx-split));
        }
#pragma unroll
        for(int z=0;z<4;z++) store_cache_int4(out+j+stride*z,v[z]);
    }
    for(;j<end;j+=stride) store_cache_int4(out+j,load_pcie_int4(j<split ? x+j : y+(j-split)));
}
// Partitions resolved expert slot pointers into hit-only and miss-only arrays.
// Any slot with miss[j] != 0 for ANY j in the batch is placed solely in slots_miss
// (preventing duplicate hits from reading a slot while fetch is still DMA'ing it).
__global__ void bind_split_slots(Bank b, int a, int c, int n,
                                 const int *dest, const int *miss,
                                 const byte_t **slots_full,
                                 const byte_t **slots_hit,
                                 const byte_t **slots_miss) {
    __shared__ uint8_t is_miss_slot[512];
    int tid = threadIdx.x;
    for (int j = tid; j < 512; j += blockDim.x) is_miss_slot[j] = 0;
    __syncthreads();
    if (tid < n && miss[tid] && dest[tid] >= 0) is_miss_slot[dest[tid]] = 1;
    __syncthreads();
    if (tid < n) {
        int t = tid / K, k = tid % K;
        int off = t * 2 * K + k;
        int slot = dest[tid];
        if (slot < 0) {
            slots_full[off] = slots_full[off + K] = nullptr;
            slots_hit[off] = slots_hit[off + K] = nullptr;
            slots_miss[off] = slots_miss[off + K] = nullptr;
        } else {
            const byte_t *p = (b.spare && slot >= b.fixed)
                ? b.spare[slot - b.fixed].ptr
                : b.pool + size_t(slot) * (a + c);
            slots_full[off] = p;
            slots_full[off + K] = p + a;
            if (is_miss_slot[slot]) {
                slots_hit[off] = slots_hit[off + K] = nullptr;
                slots_miss[off] = p;
                slots_miss[off + K] = p + a;
            } else {
                slots_hit[off] = p;
                slots_hit[off + K] = p + a;
                slots_miss[off] = slots_miss[off + K] = nullptr;
            }
        }
    }
}
__global__ void append(half *kv, const float *k, const float *v, const float *idx, int *step) {
    k += blockIdx.z * P; v += blockIdx.z * P; idx += blockIdx.z * P; step += blockIdx.z;
    int i = threadIdx.x;
    auto p = kv + size_t(*step) * 640;
    p[i] = __float2half(k[i]);
    p[i + 256] = __float2half(v[i]);
    if (i < 128)
        p[i + 512] = __float2half(idx[i]);
}
__global__ void score(const half *kv, const float *q, const float *w, float *s, int *step, int ctx) {
    q += blockIdx.z * P; w += blockIdx.z * P; s += size_t(blockIdx.z) * ctx; step += blockIdx.z;
    int lane = threadIdx.x % 32;
    for (int t = blockIdx.x * 8 + threadIdx.x / 32; t <= *step; t += gridDim.x * 8) {
        float r = 0;
        for (int j = 0; j < 4; j++) {
            float x = 0;
            for (int i = lane; i < 128; i += 32)
                x += q[128 * j + i] * float(kv[640 * t + 512 + i]);
            r += fmaxf(0.f, sum(x)) * w[j];
        }
        if (!lane)
            s[t] = r;
    }
}
__device__ unsigned ordered(float f) {
    auto u = __float_as_uint(f);
    return u & 0x80000000u ? ~u : u ^ 0x80000000u;
}
__global__ void shortlist(const float *s, int *ids, int *step, int ctx) {
    s += size_t(blockIdx.z) * ctx; ids += blockIdx.z * 2048; step += blockIdx.z;
    __shared__ int count;
    int n = *step + 1, j = threadIdx.x;
    // Exact 2048th descending ordered float in four byte passes.
    // Eight independent stripes reduce contention on the exponent byte.
    __shared__ unsigned hist[8][256], chosen, remaining, sums[8];
    if(!j){ chosen=0; remaining=2048; }
    for(int bit=24;bit>=0;bit-=8){
        hist[j>>8][j&255]=0;
        hist[4+(j>>8)][j&255]=0;
        __syncthreads();
        unsigned head=chosen, want=remaining, prefixMask=0xffffff00u<<bit;
        for(int a=j;a<n;a+=1024){
            unsigned x=ordered(s[a]);
            if((x & prefixMask)==head)
                atomicAdd(&hist[(j>>5)&7][(x>>bit)&255u],1u);
        }
        __syncthreads();
        unsigned total=0, cumulative=0;
        if(j<256){
#pragma unroll
            for(int k=0;k<8;k++) total+=hist[k][255-j];
            cumulative=total;
#pragma unroll
            for(int d=1;d<32;d*=2){
                unsigned prev=__shfl_up_sync(0xffffffff,cumulative,d);
                if((j&31)>=d) cumulative+=prev;
            }
            if((j&31)==31) sums[j>>5]=cumulative;
        }
        __syncthreads();
        if(j<256){
#pragma unroll
            for(int k=0;k<7;k++) if(k<(j>>5)) cumulative+=sums[k];
            if(cumulative>=want && cumulative-total<want){
                chosen=head | (unsigned(255-j)<<bit);
                remaining=want-(cumulative-total);
            }
        }
        __syncthreads();
    }
    unsigned key=chosen;
    // Stable rank instead of atomic arrival order: reduction order must be
    // identical when the verifier and the scalar path schedule different CTAs.
    __shared__ int warp_base[32];
    const int lane=j%32, warp=j/32;
    int total=0;
    for (int a=j; a<n; a+=blockDim.x) total += ordered(s[a])>key;
    int prefix=total;
    for (int offset=1; offset<32; offset*=2) {
        int prev=__shfl_up_sync(0xffffffff, prefix, offset);
        if (lane>=offset) prefix+=prev;
    }
    if (lane==31) warp_base[warp]=prefix;
    __syncthreads();
    if (!warp) {
        int before=warp_base[lane];
        int v=before;
        for (int offset=1; offset<32; offset*=2) {
            int prev=__shfl_up_sync(0xffffffff,v,offset);
            if (lane>=offset) v+=prev;
        }
        warp_base[lane]=v-before;
        if (lane==31) count=v;
    }
    __syncthreads();
    int at=warp_base[warp]+prefix-total;
    for (int a=j; a<n; a+=blockDim.x)
        if (ordered(s[a])>key) ids[at++]=a;
    // Resolve ties in ascending position order, including all-equal
    // scores. Every lane participates in the same barriers.
    __syncthreads();
    int filled=count;
    for(int tile=0;tile<n && filled<2048;tile+=1024) {
        int a=tile+j;
        unsigned mask=__ballot_sync(0xffffffff, a<n && ordered(s[a])==key);
        if(lane==31) warp_base[warp]=__popc(mask);
        __syncthreads();
        if(!warp) {
            int v=warp_base[lane];
#pragma unroll
            for(int d=1;d<32;d*=2) {
                int prev=__shfl_up_sync(0xffffffff,v,d);
                if(lane>=d) v+=prev;
            }
            warp_base[lane]=v;
        }
        __syncthreads();
        int dst=filled+(warp ? warp_base[warp-1]:0)+__popc(mask & ((1u<<lane)-1u));
        if((mask>>lane & 1) && dst<2048) ids[dst]=a;
        filled+=warp_base[31];
        __syncthreads();
    }
}
__global__ void attend(const half *kv, const float *q, float *out, const int *ids, int *step) {
    q += blockIdx.z * P; out += blockIdx.z * P; if(ids) ids += blockIdx.z * 2048; step += blockIdx.z;
    __shared__ float s[2048], m[8];
    int j = threadIdx.x, h = blockIdx.x, n = min(2048, *step + 1);
    float a = -INFINITY;
    for (int t = j / 32; t < n; t += 8) {
        int k = ids ? ids[t] : t;
        float v = 0;
        for (int i = j % 32; i < 256; i += 32)
            v += q[h * 256 + i] * float(kv[k * 640 + i]);
        v = sum(v) * .0625f;
        if (j % 32 == 0)
            s[t] = v;
        a = fmaxf(a, v);
    }
    if (j % 32 == 0)
        m[j / 32] = a;
    __syncthreads();
    a = mx(m[j % 8]);
    float den = 0;
    for (int i = j; i < n; i += 256) {
        float r = expf(s[i] - a);
        s[i] = r;
        den += r;
    }
    den = blocksum(den);
    // Stage independent memory reads while preserving the old FMA order.
    float v=0;
    int t=0;
    for(;t+16<=n;t+=16) {
        float vals[16];
#pragma unroll
        for(int r=0;r<16;r++)
            vals[r]=float(kv[(ids?ids[t+r]:t+r)*640+256+j]);
#pragma unroll
        for(int r=0;r<16;r++) v+=s[t+r]*vals[r];
    }
    for(;t<n;t++) v+=s[t]*float(kv[(ids?ids[t]:t)*640+256+j]);
    out[h * 256 + j] = v / den;
}
// Q8_0 target KV layout: 688 bytes/token = [0..255] K i8, [256..511] V i8, [512..639] idx_k i8,
// [640..679] 20 half scales (8 K, 8 V, 4 idx_k), [680..687] pad (16-byte aligned).
constexpr size_t TARGET_KV_Q8_BYTES = 688;
__global__ void append_q8(byte_t *kv, const float *k, const float *v, const float *idx, int *step) {
    k += blockIdx.z * P; v += blockIdx.z * P; idx += blockIdx.z * P; step += blockIdx.z;
    int tid = threadIdx.x; // 256 threads = 8 warps
    int w = tid >> 5, lane = tid & 31;
    byte_t *row = kv + size_t(*step) * TARGET_KV_Q8_BYTES;
    half *sc = reinterpret_cast<half *>(row + 640);

    float kv_i = k[tid];
    float kd = mx(fabsf(kv_i)) / 127.f;
    half kdh = __float2half(kd);
    float kdf = float(kdh);
    int kq = kdf ? __float2int_rn(__fdiv_rn(kv_i, kdf)) : 0;
    kq = max(-127, min(127, kq));
    row[tid] = byte_t(int8_t(kq));
    if (!lane) sc[w] = kdh;

    float vv_i = v[tid];
    float vd = mx(fabsf(vv_i)) / 127.f;
    half vdh = __float2half(vd);
    float vdf = float(vdh);
    int vq = vdf ? __float2int_rn(__fdiv_rn(vv_i, vdf)) : 0;
    vq = max(-127, min(127, vq));
    row[256 + tid] = byte_t(int8_t(vq));
    if (!lane) sc[8 + w] = vdh;

    if (tid < 128) {
        float iv_i = idx[tid];
        float id = mx(fabsf(iv_i)) / 127.f;
        half idh = __float2half(id);
        float idf = float(idh);
        int iq = idf ? __float2int_rn(__fdiv_rn(iv_i, idf)) : 0;
        iq = max(-127, min(127, iq));
        row[512 + tid] = byte_t(int8_t(iq));
        if (!lane) sc[16 + w] = idh;
    }
}
__global__ void score_q8(const byte_t *kv, const float *q, const float *w, float *s, int *step, int ctx) {
    q += blockIdx.z * P; w += blockIdx.z * P; s += size_t(blockIdx.z) * ctx; step += blockIdx.z;
    int lane = threadIdx.x & 31;
    for (int t = blockIdx.x * 8 + threadIdx.x / 32; t <= *step; t += gridDim.x * 8) {
        const byte_t *row = kv + size_t(t) * TARGET_KV_Q8_BYTES;
        const half *sc = reinterpret_cast<const half *>(row + 640);
        float k_idx[4];
#pragma unroll
        for (int g = 0; g < 4; ++g)
            k_idx[g] = float(int8_t(row[512 + g * 32 + lane])) * float(sc[16 + g]);
        float r = 0;
        for (int j = 0; j < 4; ++j) {
            float x = 0;
#pragma unroll
            for (int g = 0; g < 4; ++g) x += q[128 * j + g * 32 + lane] * k_idx[g];
            r += fmaxf(0.f, sum(x)) * w[j];
        }
        if (!lane) s[t] = r;
    }
}
__global__ void attend_q8(const byte_t *kv, const float *q, float *out, const int *ids, int *step) {
    q += blockIdx.z * P; out += blockIdx.z * P; if (ids) ids += blockIdx.z * 2048; step += blockIdx.z;
    __shared__ float s[2048], m[8];
    int j = threadIdx.x, h = blockIdx.x, n = min(2048, *step + 1);
    int lane = j & 31;
    float a = -INFINITY;
    for (int t = j / 32; t < n; t += 8) {
        int k = ids ? ids[t] : t;
        const byte_t *row = kv + size_t(k) * TARGET_KV_Q8_BYTES;
        const half *sc = reinterpret_cast<const half *>(row + 640);
        float v = 0;
#pragma unroll
        for (int g = 0; g < 8; ++g)
            v += q[h * 256 + g * 32 + lane] * float(int8_t(row[g * 32 + lane])) * float(sc[g]);
        v = sum(v) * .0625f;
        if (!lane) s[t] = v;
        a = fmaxf(a, v);
    }
    if (!lane) m[j / 32] = a;
    __syncthreads();
    a = mx(m[j & 7]);
    float den = 0;
    for (int i = j; i < n; i += 256) {
        float r = expf(s[i] - a);
        s[i] = r;
        den += r;
    }
    den = blocksum(den);
    int vg = j >> 5;
    float v = 0;
    int t = 0;
    for (; t + 16 <= n; t += 16) {
        float vals[16];
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            const byte_t *row = kv + size_t(ids ? ids[t + r] : t + r) * TARGET_KV_Q8_BYTES;
            const half *sc = reinterpret_cast<const half *>(row + 640);
            vals[r] = float(int8_t(row[256 + j])) * float(sc[8 + vg]);
        }
#pragma unroll
        for (int r = 0; r < 16; ++r) v += s[t + r] * vals[r];
    }
    for (; t < n; ++t) {
        const byte_t *row = kv + size_t(ids ? ids[t] : t) * TARGET_KV_Q8_BYTES;
        const half *sc = reinterpret_cast<const half *>(row + 640);
        v += s[t] * float(int8_t(row[256 + j])) * float(sc[8 + vg]);
    }
    out[h * 256 + j] = v / den;
}

// Full precision grouped-query path. All heads in a row share the same
// indexer selection. Do not regroup the dot product or softmax reductions.
template<int G>
__global__ void attend_group_q8(const byte_t *kv, const float *q, float *out,
                               const int *ids, const int *step) {
    static_assert(16%G==0);
    q+=blockIdx.z*P+blockIdx.x*G*256;
    out+=blockIdx.z*P+blockIdx.x*G*256;
    if(ids)ids+=blockIdx.z*2048;
    int n=min(2048,step[blockIdx.z]+1);
    __shared__ float scores[G][2048], peaks[G][8];
    const int j=threadIdx.x, lane=j&31, warp=j>>5;
    float high[G];
#pragma unroll
    for(int h=0;h<G;h++)high[h]=-INFINITY;
    for(int t=warp;t<n;t+=8){
        const byte_t *row=kv+size_t(ids?ids[t]:t)*TARGET_KV_Q8_BYTES;
        const half *sc=reinterpret_cast<const half*>(row+640);
        float dots[G]={};
#pragma unroll
        for(int g=0;g<8;g++){
            float x=float(int8_t(row[g*32+lane])), scale=float(sc[g]);
#pragma unroll
            for(int h=0;h<G;h++)
                dots[h]+=q[h*256+g*32+lane]*x*scale;
        }
#pragma unroll
        for(int h=0;h<G;h++){
            float a=sum(dots[h])*.0625f;
            if(!lane)scores[h][t]=a;
            high[h]=fmaxf(high[h],a);
        }
    }
#pragma unroll
    for(int h=0;h<G;h++)if(!lane)peaks[h][warp]=high[h];
    __syncthreads();
    float den[G],acc[G]={};
#pragma unroll
    for(int h=0;h<G;h++){
        float peak=mx(peaks[h][j&7]),tot=0;
        for(int t=j;t<n;t+=256){
            float a=expf(scores[h][t]-peak);
            scores[h][t]=a;tot+=a;
        }
        den[h]=blocksum(tot);
    }
    int t=0;
    for(;t+16<=n;t+=16){
        float vals[16];
#pragma unroll
        for(int r=0;r<16;r++){
            const byte_t *row=kv+size_t(ids?ids[t+r]:t+r)*TARGET_KV_Q8_BYTES;
            const half *sc=reinterpret_cast<const half*>(row+640);
            vals[r]=float(int8_t(row[256+j]))*float(sc[8+warp]);
        }
#pragma unroll
        for(int r=0;r<16;r++){
#pragma unroll
            for(int h=0;h<G;h++)acc[h]+=scores[h][t+r]*vals[r];
        }
    }
    for(;t<n;t++){
        const byte_t *row=kv+size_t(ids?ids[t]:t)*TARGET_KV_Q8_BYTES;
        const half *sc=reinterpret_cast<const half*>(row+640);
#pragma unroll
        for(int h=0;h<G;h++)acc[h]+=scores[h][t]*float(int8_t(row[256+j]))*float(sc[8+warp]);
    }
#pragma unroll
    for(int h=0;h<G;h++)out[h*256+j]=acc[h]/den[h];
}
#include "cache_pool.cuh"
#include "draft_kernels.cuh"
#include "tc_kernels.cuh"
#include "dmtp5_kernels.cuh"
#include "dmtp5_engine.cuh"
#include "batch_slots.cuh"
#include "peer_pool.cuh"
#include "tp2_engine.cuh"
__global__ void dmtp_copy_rows_e(const float *src, int src_stride, float *dst, int rows) {
    int r = blockIdx.y;
    if (r >= rows) return;
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < E) dst[size_t(r) * E + i] = src[size_t(r) * src_stride + i];
}
struct Layer {
    float *hist = nullptr, *state = nullptr;
    half *kv = nullptr;
    byte_t *kv_q8 = nullptr;
    byte_t *kv_q4 = nullptr;
    Bank cache{};
    float *branch = nullptr;
};
// Read only misses for layers that would exceed the RAM pin budget.
// CUDA graph host nodes never call CUDA. The transfer stream serializes
// reuse of the pinned scratch buffer until fetch has consumed it.
#include "stage_io.cuh"
#include "cpu_expert.cuh"
#include "gdn_chunk_nemo.cuh"
#include "prefill_stream.cuh"
struct Engine {
    CpuExperts cpu;
    cudaStream_t routed_stream{};
    cudaEvent_t routed_done{};
    int routed_width=0;
    cudaStream_t cpu_stream{};
    cudaEvent_t cpu_ready{}, cpu_done{};
    bool split=false;
    int workers=0;
    int cpu_split_override=0; // 0 = auto, 1..MAX_CPU_SPLIT = explicit
    bool cpu_gpu_act=false;
    bool has_tc=false;
    bool kv_q4=false;
    bool elastic_kv=false, elastic_pool=false;
    wizza::vmm::WizzaKvArena kv_arena;
    wizza::vmm::WizzaPoolArena pool_arena;
    int pool_order[40]{}, pool_n_layers=0;
    size_t pool_layer_off[40]{}, pool_layer_stride[40]{};
    int pool_layer_full[40]{}, pool_layer_live[40]{};
    int pool_floor_pct=75;
    int admit_min_uses=2, admit_margin_x10=0, scratch_cfg=-1;
    size_t vmm_keep_bytes=(384ull<<20);
    int cur_dev_id=0;
    bool use_lookahead=false;
    bool use_hits_first=false;
    Dmtp5State dmtp;
    float *dmtp_h_buf = nullptr;
    float h_m_bias[512]{};
    bool has_m_bias = false;
    int last_batch_in[32]{};
    int last_batch_pos = 0;
    struct SeqSlot {
        bool allocated = false;
        int pos = 0;
        float *state[40]{};
        float *hist[40]{};
        byte_t *kv_raw[40]{};
        wizza::vmm::WizzaKvArena kv_arena;
        bool own_kv_vmm = false;
        bool own_kv_static = false;
    };
    int max_slots = 1;
    SeqSlot seq_slots[NEMO_MAX_SLOTS]{};
    wizza::sched::WizzaParkArena park_arena;
    NemoPeerPool peer_pool;
    NemoTp2 tp2;
    int *d_row_slot = nullptr, *d_row_pos = nullptr;
    void release_extra_slots() {
        for (int s = 1; s < NEMO_MAX_SLOTS; ++s) {
            auto &sl = seq_slots[s];
            for (int i = 0; i < 40; ++i) {
                if (sl.state[i]) { cudaFree(sl.state[i]); sl.state[i] = nullptr; }
                if (sl.hist[i]) { cudaFree(sl.hist[i]); sl.hist[i] = nullptr; }
                if (sl.own_kv_static && sl.kv_raw[i]) { cudaFree(sl.kv_raw[i]); }
                sl.kv_raw[i] = nullptr;
            }
            if (sl.own_kv_vmm) sl.kv_arena.release_all();
            sl.own_kv_vmm = false;
            sl.own_kv_static = false;
            sl.allocated = false;
            sl.pos = 0;
        }
        if (d_row_slot) { cudaFree(d_row_slot); d_row_slot = nullptr; }
        if (d_row_pos) { cudaFree(d_row_pos); d_row_pos = nullptr; }
        park_arena.clear();
        max_slots = 1;
    }
    int *cold_queue=nullptr;
    int fetch_ctas=0;
    uint2 *xxs_grid=nullptr;
    bool draft_tiles=false;
    DraftHint *hints=nullptr;
    int hint_layer=-1;
    JoinTime *join_times=nullptr;
    Act *fused_q=nullptr;
    #include "fusion_plan.cuh"
    bool split_projection = getenv("WIZZA_NEMO_SERIAL_FETCH")==nullptr;
    int gdn_pf_mode=1; // 1 = direct SMEM-staged, 2 = WY chunkwise, 0 = legacy gdp_batch<8>
    int stream_pf_max=0;
    int layout[40]{};
    int actual_slots=0;
    bool classic_mx=getenv("WIZZA_NEMO_CLASSIC_MX")!=nullptr;
    unordered_map<string,const byte_t*> host_expert;
    int cpu_cap_for(int cur_lanes) const {
        if (cpu_split_override > 0) return min(MAX_CPU_SPLIT, cpu_split_override);
        if (cur_lanes <= 2) return 1;
        if (cur_lanes <= 5) return min(2, max(1, workers / 3));
        return min(3, max(1, workers / 2));
    }
    int cpu_mode(int n) {
        if(n<0 || n>16 || pending) throw runtime_error("invalid CPU worker configuration");
        if(n && !CpuExperts::supported()) return 0;
        if(n && workers && workers!=n) throw runtime_error("CPU worker count fixed after start");
        if(n && !workers) {
            CU(cudaStreamCreateWithFlags(&cpu_stream,cudaStreamNonBlocking));
            CU(cudaEventCreateWithFlags(&cpu_ready,cudaEventDisableTiming));
            CU(cudaEventCreateWithFlags(&cpu_done,cudaEventDisableTiming));
            CU(cudaHostAlloc(&cpu.h,sizeof(Exchange)*MAX_CPU_SPLIT,cudaHostAllocMapped));
            host.push_back(cpu.h);
            memset(cpu.h,0,sizeof(Exchange)*MAX_CPU_SPLIT);
            for(int s=0;s<MAX_CPU_SPLIT;++s) cpu.h[s].at=-1;
            CU(cudaHostGetDevicePointer(&cpu.device,cpu.h,0));
            if(const char *ev=getenv("WIZZA_NEMO_CPU_SPLIT")) {
                if(strcmp(ev,"auto")!=0) {
                    int v=atoi(ev);
                    if(v>=1 && v<=MAX_CPU_SPLIT) cpu_split_override=v;
                }
            }
            cpu.init(n); workers=n;
        }
        if(split!=(n!=0)) {
            CU(cudaStreamSynchronize(stream));
            for(auto &row:graphs) if(row[1]) {
                CU(cudaGraphExecDestroy(row[1])); row[1]=nullptr;
            }
            for(auto &row:batches) for(int j=1;j<B;j++) if(row[j]) {
                CU(cudaGraphExecDestroy(row[j])); row[j]=nullptr;
            }
            split=n!=0;
        }
        return n;
    }
    ScatterIO io;
    ExpertStage stages[40][8]{};
    int *stage_ids=nullptr, *stage_miss=nullptr;
    byte_t *stage_host=nullptr, *stage_device=nullptr;
    size_t stage_stride=0;
    cudaStream_t stream{}, transfer{}, aux{};
    int *host_ids=nullptr;
    float *host_scores=nullptr;
    struct Proposals { int ids[MAX_DRAFT]; float prob[MAX_DRAFT]; } *host_draft=nullptr;
    struct SamplePack { int counts[B]; float sums[B]; int ids[B * SAMPLE_CAP]; float vals[B * SAMPLE_CAP]; } *host_sample=nullptr;
    int *sample_counts = nullptr, *sample_ids = nullptr;
    float *sample_sums = nullptr, *sample_vals = nullptr;
    template<class T> void pin(T *&p,size_t count) {
        CU(cudaMallocHost(reinterpret_cast<void**>(&p),sizeof(T)*count));
        host.push_back(p);
    }
    cudaEvent_t route_ready{}, experts_ready{}, select_done{}, shadow_ready{}, completed{}, aux_fork{}, aux_join{};
    // Use a private blocking event for longer GPU work. No global changes
    // to CUDA scheduling. Keep short commits on the low-latency path.
    bool sleep_target=true;
    void wait_target() {
        if(!sleep_target) {
            CU(cudaStreamSynchronize(stream));
            return;
        }
        CU(cudaEventRecord(completed,stream));
        CU(cudaEventSynchronize(completed));
    }
    unordered_map<string, W> model;
    vector<void *> gpu, host;
    cudaGraphExec_t graphs[2][2]{};
    int ctx = 0, pos = 0, lanes = 1, width_max = 1, prefill_max = 1, verify_max = 0, pending = 0;
    int *stats, *epoch, clock = 0, slot_count = 0, routed = 0;
    cudaGraphExec_t batches[2][B]{}; // short/long x (prefill or proposal count)
    cudaGraphExec_t prefill_graphs[2][4]{}; // short/long x (4, 8, 16, 32)
    static constexpr int MAX_SNAPS = 2;
    struct PrefixSnap {
        bool valid = false;
        int pos = 0;
        vector<float> ssm;
        vector<half> dkv_swa;
        vector<byte_t> dkv_recent;
        vector<float> mtp_previous;
        vector<int> dmap;
    };
    PrefixSnap snaps[MAX_SNAPS]{};
    dim3 grid(int x, int y=1) const { return dim3(x, y, lanes); }
    int *step, *in, *ids, *dest, *miss, *idx, *answer;
    float *tmp, *st, *scorebuf, *weights;
    Act *quantbuf;
    Act *quantbuf_up = nullptr;
    const byte_t **slots;
    const byte_t **slots_hit = nullptr, **slots_miss = nullptr;
    ExpGroups *exp_groups = nullptr, *exp_groups_miss = nullptr;
    float *shadow_buf = nullptr, *shadow_norm = nullptr, *shadow_weights = nullptr;
    Act *shadow_q = nullptr;
    int *shadow_ids = nullptr, *shadow_dest = nullptr, *shadow_miss = nullptr;
    const byte_t **shadow_slots = nullptr;
    struct StreamPF {
        bool ready = false, failed = false;
        int t_cap = 0, s_cap = 0, batch_cap = 0;
        float *st = nullptr, *lat = nullptr, *dn_out = nullptr, *lat_up = nullptr;
        float *qkv = nullptr, *alpha = nullptr, *beta = nullptr, *gate = nullptr, *ssm_out = nullptr;
        float *gcum = nullptr, *A_gram = nullptr, *P_gram = nullptr;
        float *taps = nullptr;
        float *x_cmp = nullptr, *y_cmp = nullptr;
        Act *x_act = nullptr;
        float *up_h = nullptr, *dn_batch = nullptr;
        Act *lat_q = nullptr, *act_f = nullptr;
        int *in_ids = nullptr, *ids = nullptr;
        float *weights = nullptr;
        int *bucket_cnt = nullptr, *bucket_off = nullptr;
        int *pair_tok = nullptr, *pair_k = nullptr;
        const byte_t **exp_ptr = nullptr;
        int *b_off[2]{}, *b_cnt[2]{}, *b_bid[2]{}, *b_pair_tok[2]{}, *b_orig[2]{};
        const byte_t **b_ptrs[2]{};
        int *cpu_tok = nullptr, *cpu_k = nullptr;
        // Pinned host staging (double-buffered batch metadata for zero-sync launch overlap)
        int *h_bcnt = nullptr, *h_boff = nullptr, *h_ptok = nullptr, *h_pk = nullptr;
        const byte_t **h_eptr = nullptr;
        int *h_boff_out[2]{}, *h_bcnt_out[2]{}, *h_bbid[2]{}, *h_bptok[2]{}, *h_borig[2]{};
        const byte_t **h_bptrs[2]{};
        int *h_cpu_tok = nullptr, *h_cpu_k = nullptr;
        float *h_lat = nullptr, *h_cpu_x = nullptr, *h_cpu_y = nullptr;
        cudaEvent_t dma_ready[2]{}, dma_done[2]{}, meta_done[2]{};
    } pf;
    Layer l[40]{};
    string prefix;
    W wt(string name) { return model.at(prefix + name); }
    const float *f(string k) {
        auto w = wt(k);
        if (w.type != 0)
            throw runtime_error(k);
        return (const float *)w.p;
    }
    template <class T> T *alloc(size_t n, int init = 0) {
        T *p;
        CU(cudaMalloc((void **)&p, n * sizeof(T)));
        gpu.push_back((void *)p);
        CU(cudaMemset(p, init, n * sizeof(T)));
        return p;
    }
    ~Engine() {
        if (stream) {
            cudaStreamCaptureStatus status{};
            if (cudaStreamIsCapturing(stream, &status) == cudaSuccess &&
                status != cudaStreamCaptureStatusNone) {
                cudaGraph_t graph{};
                cudaStreamEndCapture(stream, &graph);
                if (graph)
                    cudaGraphDestroy(graph);
            }
            cudaStreamSynchronize(stream);
        }
        if (transfer)
            cudaStreamSynchronize(transfer);
        if (aux)
            cudaStreamSynchronize(aux);
        for (auto &aa : graphs)
            for (auto a : aa)
                if (a)
                    cudaGraphExecDestroy(a);
        for (auto &pair : batches)
            for (auto g : pair) if (g) cudaGraphExecDestroy(g);
        for (auto &pair : prefill_graphs)
            for (auto g : pair) if (g) cudaGraphExecDestroy(g);
        for(auto g:mtp_graphs) if(g) cudaGraphExecDestroy(g);
        for (auto g : drafter) if(g) cudaGraphExecDestroy(g);
        for (auto g : commits) if(g) cudaGraphExecDestroy(g);
        if(routed_stream) cudaStreamDestroy(routed_stream);
        if(routed_done) cudaEventDestroy(routed_done);
        if(cpu_stream) cudaStreamDestroy(cpu_stream);
        if(cpu_done) cudaEventDestroy(cpu_done);
        if(cpu_ready) cudaEventDestroy(cpu_ready);
        for (auto p : gpu)
            cudaFree(p);
        for (auto p : host)
            cudaFreeHost(p);
        if (stream)
            cudaStreamDestroy(stream);
        if (transfer)
            cudaStreamDestroy(transfer);
        if (aux)
            cudaStreamDestroy(aux);
        if (completed) cudaEventDestroy(completed);
        kv_arena.release_all();
        pool_arena.release_all();
        release_extra_slots();
        peer_pool.release();
        tp2.release();
        if (route_ready)
            cudaEventDestroy(route_ready);
        if (experts_ready)
            cudaEventDestroy(experts_ready);
        if (select_done)
            cudaEventDestroy(select_done);
        if (shadow_ready)
            cudaEventDestroy(shadow_ready);
        for (int k = 0; k < 2; ++k) {
            if (pf.dma_ready[k]) cudaEventDestroy(pf.dma_ready[k]);
            if (pf.dma_done[k]) cudaEventDestroy(pf.dma_done[k]);
            if (pf.meta_done[k]) cudaEventDestroy(pf.meta_done[k]);
        }
        if (aux_fork)
            cudaEventDestroy(aux_fork);
        if (aux_join)
            cudaEventDestroy(aux_join);
    }
    size_t space = 0, cache_bytes = 0;
    void plan(int context, size_t minimum, bool use_draft) {
        if (context < 1 || context > 1048576)
            throw runtime_error("invalid context");
        draft = use_draft;
        size_t free, total;
        CU(cudaMemGetInfo(&free, &total));
        size_t need = minimum + (1024ull << 20);
        if (free <= need)
            throw runtime_error("not enough VRAM for the requested expert pair");
        space = free - need;
    }
    template <class T> T *kv_buffer(size_t n) {
        if (space >= n * sizeof(T)) {
            space -= n * sizeof(T);
            return alloc<T>(n);
        }
        void *h;
        T *p;
        CU(cudaHostAlloc(&h, n * sizeof(T), cudaHostAllocMapped));
        host.push_back(h);
        CU(cudaHostGetDevicePointer(&p, h, 0));
        return p;
    }
    void add(string key, int ty, int n, int m, const void *data, size_t size, bool expert, bool file_backed=false) {
        if (!size || n < 1 || m < 1 || size % (size_t(m) * (expert ? 512 : 1)))
            throw runtime_error("bad shape " + key);
        byte_t *p;
        bool want_k_stripe = !expert && (
                                 (ty == 12 && (n == 1536 || n == 3072 || n == 4096 || n == 12288)) ||
                                 ((ty == 13 || ty == 14) && (n == 1536 || n == 3072 || n == 4096))
                             ) && (m % 32 == 0) &&
                             key != "token_embd.weight" && key != "reference.weight" && key.rfind("d.", 0) != 0;
        if (file_backed) {
            if (!expert || !data || size%512 || (size/512)%16)
                throw runtime_error("invalid mapped expert tensor");
            p = (byte_t *)data; // host only, read by gather_experts
        } else if (expert || key == "token_embd.weight" || (size > space && size >= (1 << 20))) {
            void *h;
            CU(cudaHostAlloc(&h, size, cudaHostAllocMapped));
            host.push_back(h);
            memcpy(h, data, size);
            if(expert) host_expert[key]=static_cast<const byte_t*>(h);
            CU(cudaHostGetDevicePointer(&p, h, 0));
            want_k_stripe = false;
        } else {
            space -= min(size, space);
            p = alloc<byte_t>(size);
            if (!want_k_stripe)
                CU(cudaMemcpy(p, data, size, cudaMemcpyHostToDevice));
        }
        W w{p,ty,n,m,int(size/m/(expert?512:1))};
        w.file_backed=file_backed;
        if(!expert && ty==8 && n%1024==0 && w.bytes==n/32*34 &&
           key!="token_embd.weight" && key.rfind("d.",0)!=0) {
            cudaPointerAttributes attrib{};
            CU(cudaPointerGetAttributes(&attrib,p));
            if(attrib.type==cudaMemoryTypeDevice) {
                stripe_q8<<<unsigned(size/1088),256>>>(p);
                CU(cudaGetLastError());
                w.tiled=true;
            }
        }
        if (want_k_stripe) {
            int nb = n / 256;
            int bsz = (ty == 12) ? 144 : (ty == 13 ? 176 : 210);
            size_t tile_bytes = size_t(32) * nb * bsz;
            size_t total_tiles = size_t(m / 32);
            size_t chunk_tiles = max<size_t>(1, min<size_t>(total_tiles, (8ull << 20) / tile_bytes));
            byte_t *scratch = nullptr;
            CU(cudaMalloc(&scratch, chunk_tiles * tile_bytes));
            try {
                for (size_t t0 = 0; t0 < total_tiles; t0 += chunk_tiles) {
                    size_t nt = min(chunk_tiles, total_tiles - t0);
                    CU(cudaMemcpy(scratch, (const byte_t *)data + t0 * tile_bytes, nt * tile_bytes, cudaMemcpyHostToDevice));
                    dim3 g{unsigned(nt), unsigned(nb)};
                    byte_t *dst = p + t0 * tile_bytes;
                    if (ty == 12) {
                        auto *s32 = reinterpret_cast<const uint32_t *>(scratch);
                        auto *d32 = reinterpret_cast<uint32_t *>(dst);
                        if (nb == 6) transpose_k_u32<36, 6><<<g, 256>>>(s32, d32);
                        else if (nb == 12) transpose_k_u32<36, 12><<<g, 256>>>(s32, d32);
                        else if (nb == 16) transpose_k_u32<36, 16><<<g, 256>>>(s32, d32);
                        else transpose_k_u32<36, 48><<<g, 256>>>(s32, d32);
                    } else if (ty == 13) {
                        auto *s32 = reinterpret_cast<const uint32_t *>(scratch);
                        auto *d32 = reinterpret_cast<uint32_t *>(dst);
                        if (nb == 6) transpose_k_u32<44, 6><<<g, 256>>>(s32, d32);
                        else if (nb == 12) transpose_k_u32<44, 12><<<g, 256>>>(s32, d32);
                        else transpose_k_u32<44, 16><<<g, 256>>>(s32, d32);
                    } else {
                        auto *s16 = reinterpret_cast<const uint16_t *>(scratch);
                        if (nb == 6) transpose_k_q6<6><<<g, 256>>>(s16, dst);
                        else if (nb == 12) transpose_k_q6<12><<<g, 256>>>(s16, dst);
                        else transpose_k_q6<16><<<g, 256>>>(s16, dst);
                    }
                    CU(cudaGetLastError());
                }
                CU(cudaDeviceSynchronize());
            } catch (...) {
                cudaFree(scratch);
                throw;
            }
            CU(cudaFree(scratch));
            w.tiled = true;
        }
        if (key == "m.exp_probs_b.bias" && size == sizeof(h_m_bias)) {
            memcpy(h_m_bias, data, sizeof(h_m_bias));
            has_m_bias = true;
        }
        if(file_backed) host_expert[key]=p;
        model[key]=w;
    }
    // Available for the next scalar step. Verification retires slots for
    // its entire proposed prefix before any expert writes are launched.
    vector<std::pair<int,size_t>> spare_sizes;
    int scratch_slots[40]={};
    void lend_kv() {
        // No new weight buffers. Borrow inactive tails from device-only,
        // non-wrapping KV storage. A permanent bank can serve the entire
        // batch by itself, including the final position of the full context.
        if(ctx<=4096 || slot_count>=512) return;
        struct Tail {byte_t *p; size_t row, end;};
        vector<Tail> tails;
        auto add_tail_bytes=[&](byte_t *ptr,size_t row) {
            if(!ptr || find(gpu.begin(),gpu.end(),static_cast<void*>(ptr))==gpu.end()) return;
            tails.push_back({ptr,row,row*ctx});
        };
        if(!elastic_kv) {
            for(auto &z:l) {
                if (z.kv_q4) add_tail_bytes(z.kv_q4, TARGET_KV_Q4_BYTES);
                else if (z.kv_q8) add_tail_bytes(z.kv_q8, TARGET_KV_Q8_BYTES);
                else add_tail_bytes(reinterpret_cast<byte_t*>(z.kv), 640*sizeof(half));
            }
            if(draft) {
                if (dkv4_cold) add_tail_bytes(dkv4_cold, DKV4_Q4_BYTES);
                else if (dkv4_q8) add_tail_bytes(dkv4_q8, DKV4_Q8_BYTES);
                else add_tail_bytes(reinterpret_cast<byte_t*>(dkv[4]), 2048*sizeof(half));
            }
        }
        if(tails.empty() && !pf.ready) return;
        vector<Spare> extra[40];
        bool more=true;
        size_t bytes=0,slots=0;
        if(!tails.empty()) while(more) {
            more=false;
            int best_priority=-1;
            size_t room=0;
            for(const auto &t:tails) if(t.end>4096*t.row) room=max(room,t.end-4096*t.row);
            for(int i=0;i<40;i++) {
                auto &b=l[i].cache;
                if(!b.count || b.count+extra[i].size()>=512) continue;
                prefix="blk."+to_string(i)+".";
                size_t n=wt("ffn_up_exps.weight").bytes*F+wt("ffn_down_exps.weight").bytes*D;
                if(n && n%16==0 && n<=room)
                    best_priority=max(best_priority,layout[i]/int(extra[i].size()+1));
            }
            if(best_priority<0) break;
            for(int i=0;i<40;i++) {
                auto &b=l[i].cache;
                if(layout[i]/int(extra[i].size()+1)<best_priority) continue;
                if(!b.count || b.count+extra[i].size()>=512) continue;
                prefix="blk."+to_string(i)+".";
                size_t n=wt("ffn_up_exps.weight").bytes*F+wt("ffn_down_exps.weight").bytes*D;
                if(!n || n%16) continue;
                Tail *best=nullptr;
                for(auto &t:tails) {
                    if(t.end<4096*t.row+n) continue;
                    if(!best || (t.end-n)/t.row>(best->end-n)/best->row) best=&t;
                }
                if(!best) continue;
                best->end-=n;
                extra[i].push_back({best->p+best->end,int(best->end/best->row)});
                spare_sizes.emplace_back(int(best->end/best->row),n);
                bytes+=n;slots++;more=true;
            }
        }
        // Phase-disjoint residency. Stream prefill completely overwrites
        // these temporaries. Lend whole, aligned regions to decode, with
        // stable pointers before the first CUDA Graph capture. No KV alias.
        size_t borrowed_bytes=0, borrowed=0;
        if(pf.ready){
            struct Region { byte_t *base; size_t left; };
            vector<Region> regions;
            auto lend=[&](float *p,size_t elements){
                if(p) regions.push_back({reinterpret_cast<byte_t*>(p),elements*sizeof(float)});
            };
            size_t tc=pf.t_cap;
            lend(pf.st,tc*3*E);
            lend(pf.dn_out,tc*K*D);
            lend(pf.taps,tc*5*E);
            lend(pf.x_cmp,tc*E);
            lend(pf.lat_up,tc*E);
            bool assigned;
            do {
                assigned=false;
                for(int i=0;i<40;i++){
                    Bank &b=l[i].cache;
                    if(!b.count || b.count+extra[i].size()>=256) continue;
                    prefix="blk."+to_string(i)+".";
                    const size_t size=wt("ffn_up_exps.weight").bytes*F+wt("ffn_down_exps.weight").bytes*D;
                    if(!size || size%16) continue;
                    for(auto &region:regions) if(region.left>=size){
                        region.left-=size;
                        extra[i].push_back({region.base+region.left,ctx});
                        spare_sizes.emplace_back(ctx,size);
                        ++scratch_slots[i]; ++borrowed; borrowed_bytes+=size;
                        assigned=true;
                        break;
                    }
                }
            } while(assigned);
        }
        if(borrowed) fprintf(stderr,"[nemo-native] decode workspace loans %zu slots (%zu MiB) from idle prefill buffers\n",
                             borrowed,borrowed_bytes>>20);
        for(int i=0;i<40;i++) if(!extra[i].empty()) {
            auto &b=l[i].cache;
            auto p=alloc<Spare>(extra[i].size());
            CU(cudaMemcpy(p,extra[i].data(),extra[i].size()*sizeof(Spare),cudaMemcpyHostToDevice));
            b.spare=p;b.fixed=b.count;b.count+=int(extra[i].size());
        }
        if(slots) fprintf(stderr,"[nemo-native] temporary expert slots %zu, up to %zu MiB from idle KV tails\n",slots,bytes>>20);
    }
    bool wt_head_k() const {
        auto head=model.find("output.weight");
        return head!=model.end() && head->second.type==13 && head->second.n==E;
    }
    bool shrink_pool_for_kv(size_t want_free, int min_pct=75) {
        if(!elastic_pool || !pool_arena.using_vmm() || pool_n_layers<=0) return false;
        const size_t min_keep = wizza::vmm::round_up_align(pool_arena.reserved_bytes() * size_t(max(25, min(100, min_pct))) / 100u,
                                                            max<size_t>(1, pool_arena.granule()));
        const size_t target_keep = max(min_keep, pool_arena.keep_limit_for_free(want_free));
        if(target_keep >= pool_arena.mapped_bytes()) return false;
        CU(cudaStreamSynchronize(stream));
        CU(cudaStreamSynchronize(transfer));
        if(routed_stream) CU(cudaStreamSynchronize(routed_stream));
        if(aux) CU(cudaStreamSynchronize(aux));
        const size_t new_mapped = target_keep;
        for(int k=pool_n_layers-1; k>=0; --k) {
            int i=pool_order[k];
            size_t off=pool_layer_off[i], stride=pool_layer_stride[i];
            int old_live=pool_layer_live[i];
            int new_live=old_live;
            if(new_mapped<=off) new_live=0;
            else if(new_mapped<off+size_t(pool_layer_full[i])*stride)
                new_live=int((new_mapped-off)/stride);
            int floor_s = max(K * width_max, 16);
            if(new_live < min(floor_s, pool_layer_full[i])) return false;
        }
        for(int k=pool_n_layers-1; k>=0; --k) {
            int i=pool_order[k];
            size_t off=pool_layer_off[i], stride=pool_layer_stride[i];
            int old_live=pool_layer_live[i];
            int new_live = (new_mapped<=off) ? 0 : min(pool_layer_full[i], int((new_mapped-off)/stride));
            if(new_live < old_live) {
                bank_trim_invalidate<<<1, 256, 0, stream>>>(l[i].cache, new_live, old_live);
                pool_layer_live[i]=new_live;
                l[i].cache.hot_limit = (l[i].cache.hot_limit > 0) ? max(0, min(l[i].cache.hot_limit, new_live - max(K, min(16, new_live/8)))) : 0;
            }
        }
        CU(cudaStreamSynchronize(stream));
        size_t freed = pool_arena.trim_to(new_mapped);
        if(freed) fprintf(stderr,"[nemo-native] elastic pool shrink freed %zu MiB (mapped %zu/%zu MiB)\n",
                          freed>>20, pool_arena.mapped_bytes()>>20, pool_arena.reserved_bytes()>>20);
        return freed > 0;
    }
    wizza::vmm::DriverApi::Handle borrow_pool_chunk() {
        if(!elastic_pool || !pool_arena.using_vmm() || pool_n_layers<=0) return 0;
        const size_t gran = pool_arena.granule();
        if(!gran || pool_arena.mapped_bytes() < gran) return 0;
        const size_t floor_pct_bytes = pool_arena.reserved_bytes() * size_t(pool_floor_pct) / 100u;
        const size_t next_end = pool_arena.mapped_bytes() - gran;
        if(next_end < floor_pct_bytes) return 0;
        for(int k=pool_n_layers-1; k>=0; --k) {
            int i=pool_order[k];
            size_t off=pool_layer_off[i], stride=pool_layer_stride[i];
            int new_live = (next_end<=off) ? 0 : min(pool_layer_full[i], int((next_end-off)/stride));
            if(new_live < min(max(K*width_max, 16), pool_layer_full[i])) return 0;
        }
        CU(cudaStreamSynchronize(stream));
        CU(cudaStreamSynchronize(transfer));
        if(routed_stream) CU(cudaStreamSynchronize(routed_stream));
        if(aux) CU(cudaStreamSynchronize(aux));
        for(int k=pool_n_layers-1; k>=0; --k) {
            int i=pool_order[k];
            size_t off=pool_layer_off[i], stride=pool_layer_stride[i];
            int old_live=pool_layer_live[i];
            int new_live = (next_end<=off) ? 0 : min(pool_layer_full[i], int((next_end-off)/stride));
            if(new_live < old_live) {
                bank_trim_invalidate<<<1, 256, 0, stream>>>(l[i].cache, new_live, old_live);
                pool_layer_live[i]=new_live;
            }
        }
        CU(cudaStreamSynchronize(stream));
        return pool_arena.take_chunk(floor_pct_bytes);
    }
    void restore_pool_after_kv() {
        if(!elastic_pool || !pool_arena.using_vmm() || pool_n_layers<=0) return;
        size_t free_b=0, total_b=0;
        CU(cudaMemGetInfo(&free_b, &total_b));
        if(pool_arena.mapped_bytes() < pool_arena.reserved_bytes() && free_b > vmm_keep_bytes) {
            size_t avail = free_b - vmm_keep_bytes;
            size_t target = min(pool_arena.reserved_bytes(), pool_arena.mapped_bytes() + avail);
            pool_arena.grow_to(target);
        }
        const size_t mapped = pool_arena.mapped_bytes();
        bool changed=false;
        for(int k=0; k<pool_n_layers; ++k) {
            int i=pool_order[k];
            size_t off=pool_layer_off[i], stride=pool_layer_stride[i];
            int new_live = (mapped<=off) ? 0 : min(pool_layer_full[i], int((mapped-off)/stride));
            if(new_live > pool_layer_live[i]) {
                bank_trim_invalidate<<<1, 256, 0, stream>>>(l[i].cache, new_live, new_live);
                pool_layer_live[i]=new_live;
                if(l[i].cache.heat && scratch_cfg != 0) {
                    int ns = scratch_cfg > 0 ? scratch_cfg : min(16, max(K, new_live/8));
                    l[i].cache.hot_limit = (new_live >= 48 && new_live < 512) ? max(K, new_live - ns) : 0;
                }
                changed=true;
            }
        }
        if(changed) CU(cudaStreamSynchronize(stream));
    }
    bool ensure_kv_for(int tokens) {
        if(!elastic_kv) return true;
        int want = max(1, min(ctx, tokens));
        if(!kv_arena.bytes_needed(want)) return true;
        bool ok = kv_arena.ensure_with(want, vmm_keep_bytes, [&]() {
            return borrow_pool_chunk();
        });
        return ok;
    }
    size_t reserve_vram(size_t reserve_mib) {
        if(!elastic_pool || !pool_arena.using_vmm()) return 0;
        size_t free_b=0, total_b=0;
        CU(cudaMemGetInfo(&free_b, &total_b));
        size_t want_b = reserve_mib << 20;
        if(reserve_mib == 0) {
            restore_pool_after_kv();
        } else if(free_b < want_b) {
            shrink_pool_for_kv(want_b - free_b, 25);
        } else if(free_b > want_b + (32ull<<20)) {
            size_t grow_room = free_b - want_b;
            pool_arena.grow_to(min(pool_arena.reserved_bytes(), pool_arena.mapped_bytes() + grow_room));
            restore_pool_after_kv();
        }
        return pool_arena.mapped_bytes();
    }
    void init(int maxctx) {
        ctx = maxctx;
        pin(host_ids,B*1025);
        pin(host_sample,1);
        if (draft) {
            pin(host_draft,1);
            pin(host_scores,B*V);
        }
        CU(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CU(cudaStreamCreateWithFlags(&transfer, cudaStreamNonBlocking));
        CU(cudaStreamCreateWithFlags(&aux, cudaStreamNonBlocking));
        CU(cudaEventCreateWithFlags(&completed,cudaEventDisableTiming|cudaEventBlockingSync));
        CU(cudaEventCreateWithFlags(&route_ready, cudaEventDisableTiming));
        CU(cudaEventCreateWithFlags(&experts_ready, cudaEventDisableTiming));
        CU(cudaEventCreateWithFlags(&select_done, cudaEventDisableTiming));
        CU(cudaEventCreateWithFlags(&shadow_ready, cudaEventDisableTiming));
        CU(cudaEventCreateWithFlags(&aux_fork, cudaEventDisableTiming));
        CU(cudaEventCreateWithFlags(&aux_join, cudaEventDisableTiming));
        int cur_dev = 0;
        cudaGetDevice(&cur_dev);
        cur_dev_id = cur_dev;
        int sm_count = 0;
        CU(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, cur_dev));
        // Leave SM headroom for attention even when several routes miss together.
        fetch_ctas = min(12, max(4, sm_count / 4));
        if (const char *ev = getenv("WIZZA_NEMO_FETCH_CTAS"))
            fetch_ctas = min(64, max(0, atoi(ev)));
        int cc_major = 0;
        cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, cur_dev);
        has_tc = (cc_major >= 8) && (getenv("WIZZA_NEMO_NO_TC") == nullptr || strcmp(getenv("WIZZA_NEMO_NO_TC"), "0") == 0);
        if(auto opt=getenv("WIZZA_NEMO_DRAFT_TILES")) draft_tiles=atoi(opt)>0;
        if (const char *ev = getenv("WIZZA_NEMO_LOOKAHEAD"))
            use_lookahead = (strcmp(ev, "0") != 0 && strcmp(ev, "false") != 0 && strcmp(ev, "off") != 0);
        if (const char *ev = getenv("WIZZA_NEMO_HITS_FIRST"))
            use_hits_first = (strcmp(ev, "1") == 0 || strcmp(ev, "true") == 0 || strcmp(ev, "on") == 0);
        if (const char *ev = getenv("WIZZA_NEMO_GDN_CHUNK")) {
            if (strcmp(ev, "0") == 0 || strcmp(ev, "false") == 0 || strcmp(ev, "off") == 0) gdn_pf_mode = 0;
            else if (strcmp(ev, "2") == 0 || strcmp(ev, "wy") == 0) gdn_pf_mode = 2;
            else gdn_pf_mode = 1;
        }
        if (const char *ev = getenv("WIZZA_NEMO_CPU_GPU_ACT"))
            cpu_gpu_act = (strcmp(ev, "1") == 0 || strcmp(ev, "true") == 0);
        size_t available = 0, total_vram = 0;
        wizza::hw::query_physical_free_vram(cur_dev, &available, &total_vram);
        if (total_vram == 0) CU(cudaMemGetInfo(&available, &total_vram));
        {
            const char *kv_ev = getenv("WIZZA_NEMO_KV");
            if (!kv_ev || strcmp(kv_ev, "auto") == 0) {
                if (total_vram < (10ull << 30) && ctx >= 16384) {
                    kv_q4 = true;
                    kv_q8 = false;
                } else {
                    kv_q8 = (total_vram < (20ull << 30)) && (ctx >= 65536);
                    kv_q4 = false;
                }
            } else if (strcmp(kv_ev, "q4_0") == 0 || strcmp(kv_ev, "Q4_0") == 0 || strcmp(kv_ev, "q4") == 0) {
                kv_q4 = true; kv_q8 = false;
            } else if (strcmp(kv_ev, "q8_0") == 0 || strcmp(kv_ev, "Q8_0") == 0 || strcmp(kv_ev, "q8") == 0) {
                kv_q8 = true; kv_q4 = false;
            } else {
                kv_q8 = false; kv_q4 = false;
            }
        }
        {
            const char *ekv = getenv("WIZZA_NEMO_ELASTIC_KV");
            bool want_ekv = (!ekv || (strcmp(ekv, "0") != 0 && strcmp(ekv, "false") != 0 && strcmp(ekv, "off") != 0));
            if (want_ekv && ctx > 4096 && kv_arena.init(cur_dev, size_t(ctx))) {
                elastic_kv = true;
            }
            if (const char *am = getenv("WIZZA_NEMO_ADMIT_MARGIN")) {
                float v = float(atof(am));
                admit_margin_x10 = v <= 0.f ? 0 : int(v * 10.f + 0.5f);
            }
            if (const char *mu = getenv("WIZZA_NEMO_ADMIT_MIN_USES")) {
                admit_min_uses = max(1, atoi(mu));
            }
            if (const char *sc = getenv("WIZZA_NEMO_SCRATCH_SLOTS")) {
                scratch_cfg = max(-1, min(64, atoi(sc)));
            }
            if (const char *fp = getenv("WIZZA_NEMO_POOL_FLOOR_PCT")) {
                pool_floor_pct = max(25, min(95, atoi(fp)));
            }
        }
        {
            int def_sp = (ctx >= 64) ? (total_vram >= (20ull << 30) ? 4096 : (total_vram >= (11ull << 30) ? 2048 : 512)) : 0;
            if (const char *sp_ev = getenv("WIZZA_NEMO_STREAM_PREFILL")) {
                if (strcmp(sp_ev, "auto") != 0) {
                    int v = atoi(sp_ev);
                    if (v <= 0) def_sp = 0;
                    else if (v >= 4096) def_sp = 4096;
                    else if (v >= 2048) def_sp = 2048;
                    else if (v >= 1024) def_sp = 1024;
                    else if (v >= 512) def_sp = 512;
                    else if (v >= 256) def_sp = 256;
                    else def_sp = 128;
                }
            }
            stream_pf_max = (ctx >= 64) ? min(def_sp, ctx) : 0;
        }
        size_t per = 0;
        for (int i = 0; i < 40; i++) {
            prefix = "blk." + to_string(i) + ".";
            if (model.count(prefix + "hc_moe_read.weight")) {
                W u = wt("ffn_up_exps.weight"), d = wt("ffn_down_exps.weight");
                if (u.file_backed != d.file_backed) throw runtime_error("incomplete file-backed pair");
                size_t stride = u.bytes * F + d.bytes * D;
                per += stride;
                if (u.file_backed) stage_stride = max(stage_stride, stride);
            }
        }
        // Keep room for recurrent checkpoints and expert working sets across 6GB..128GB GPUs.
        // Enable 8-row prefill and 8-row single-pass DFlash2 verify when VRAM has headroom.
        size_t target_kv_row = kv_q4 ? TARGET_KV_Q4_BYTES : (kv_q8 ? TARGET_KV_Q8_BYTES : (640 * sizeof(half)));
        size_t kv_est_tokens = elastic_kv ? min(size_t(ctx), size_t(4096)) : size_t(ctx);
        size_t kv_est = size_t(8) * kv_est_tokens * target_kv_row;
        if (draft) {
            const char *mode = getenv("WIZZA_NEMO_DRAFT_KV");
            mixed_draft = (kv_q8 && !kv_q4) && ctx >= 16384 && mode && !strcmp(mode,"mixed");
            size_t d4_row = mixed_draft ? DKV4_Q4_BYTES : kv_q8 ? DKV4_Q8_BYTES : (2048 * sizeof(half));
            if (mixed_draft) kv_est += DKV_RECENT*DKV4_Q8_BYTES;
            kv_est += size_t(4) * 4096 * 2048 * sizeof(half) + kv_est_tokens * d4_row;
        }
        const bool has_dmtp_weights = (model.count("m.nextn.eh_proj.weight") > 0) &&
                                      (model.count("m.ffn_up_exps.weight") > 0) &&
                                      (model.count("m.ffn_down_exps.weight") > 0);
        const bool want_dmtp = has_dmtp_weights && (!getenv("WIZZA_NEMO_LEGACY_MTP") || strcmp(getenv("WIZZA_NEMO_LEGACY_MTP"), "1") != 0);
        const bool has_spec = draft || want_dmtp;
        size_t kv_on_gpu = min(space, kv_est);
        size_t est_after_kv = available > kv_on_gpu ? available - kv_on_gpu : 0;
        if (want_dmtp) {
            size_t dmtp_est = (total_vram <= (16ull << 30)) ? (260ull << 20) : ((total_vram <= (28ull << 30)) ? (460ull << 20) : (1700ull << 20));
            est_after_kv = est_after_kv > dmtp_est ? est_after_kv - dmtp_est : 0;
        }
        size_t branch8_cost = has_spec ? (32ull * 8ull * (STATE + HIST) * sizeof(float) + (96ull << 20)) : (48ull << 20);
        size_t branch4_cost = has_spec ? (32ull * 4ull * (STATE + HIST) * sizeof(float) + (64ull << 20)) : (32ull << 20);
        size_t res_est = total_vram >= (10ull << 30) ? (896ull << 20) : (512ull << 20);
        if (available >= (1536ull << 20) && per && est_after_kv >= res_est + branch8_cost + per * (8 * K)) {
            width_max = 8;
            verify_max = has_spec ? 8 : 0;
        } else if (available >= (1536ull << 20) && per && est_after_kv >= res_est + branch4_cost + per * (4 * K)) {
            width_max = 4;
            verify_max = has_spec ? 4 : 0;
        } else if (available >= (1536ull << 20) && !has_spec) {
            width_max = 8;
            verify_max = 0;
        } else {
            width_max = available >= (1536ull << 20) ? (has_spec ? 4 : 8) : 1;
            verify_max = has_spec ? min(4, width_max) : 0;
        }
        int m_alloc = width_max;
        prefill_max = width_max;
        if (width_max >= 8 && available >= (2048ull << 20)) {
            int want_pf = 32;
            if (const char *ev = getenv("WIZZA_NEMO_PREFILL_MAX")) {
                if (strcmp(ev, "auto") != 0) {
                    int v = atoi(ev);
                    want_pf = (v >= 32) ? 32 : ((v >= 16) ? 16 : 8);
                }
            }
            if (ctx > 524288) want_pf = min(want_pf, 8);
            else if (ctx > 262144) want_pf = min(want_pf, 16);
            size_t pf32_extra = (76ull << 20) + size_t(24) * size_t(ctx) * sizeof(float);
            size_t pf16_extra = (28ull << 20) + size_t(8) * size_t(ctx) * sizeof(float);
            if (want_pf >= 32 && est_after_kv >= res_est + branch8_cost + per * (8 * K) + pf32_extra)
                prefill_max = 32;
            else if (want_pf >= 16 && est_after_kv >= res_est + branch8_cost + per * (8 * K) + pf16_extra)
                prefill_max = 16;
            m_alloc = prefill_max;
        }
        int m = m_alloc;
        const int planes=max(draft ? 9*R : 24, 12*m);
        tmp = alloc<float>(planes * P);
        if(!getenv("WIZZA_NEMO_NO_ROUTED_STREAM")){
            CU(cudaStreamCreateWithFlags(&routed_stream,cudaStreamNonBlocking));
            CU(cudaEventCreateWithFlags(&routed_done,cudaEventDisableTiming));
            routed_width=min(8,planes/13);
        }
        if (const char *opt=getenv("WIZZA_NEMO_XXS_LUT"); opt && atoi(opt)>0) {
            xxs_grid=alloc<uint2>(32768);
            make_xxs_grid<<<128,256,0,stream>>>(xxs_grid);
            CU(cudaGetLastError());
        }
        stats = alloc<int>(83); // hits, lookups, CPU assignments, 40 lifetime miss/lookup pairs
        cold_queue = alloc<int>(1+8*K);
        epoch = alloc<int>(1);
        st = alloc<float>(m * 3 * E);
        step = alloc<int>(m * 1);
        in = alloc<int>(m * 1);
        ids = alloc<int>(m * 10);
        dest = alloc<int>(m * 10);
        miss = alloc<int>(m * 10);
        idx = alloc<int>(m * 2048);
        answer = alloc<int>(m * 1025);
        scorebuf = alloc<float>(m * ctx);
        weights = alloc<float>(m * 10);
        slots = alloc<const byte_t *>(m * 20);
        slots_hit = alloc<const byte_t *>(8 * 20);
        slots_miss = alloc<const byte_t *>(8 * 20);
        exp_groups = alloc<ExpGroups>(1);
        exp_groups_miss = alloc<ExpGroups>(1);
        sample_counts = alloc<int>(B);
        sample_sums = alloc<float>(B);
        sample_ids = alloc<int>(B * SAMPLE_CAP);
        sample_vals = alloc<float>(B * SAMPLE_CAP);
        quantbuf = alloc<Act>(max(m, draft ? R : 1) * 2048);
        quantbuf_up = alloc<Act>(8 * 2048);
        {
            const char *opt=getenv("WIZZA_NEMO_FUSION");
            if(!opt)opt=getenv("WIZZA_NEMO_FUSE_XXS");
            if(!opt || strcmp(opt,"0")!=0){
                for(int i=0;i<40;i++){
                    string key="blk."+to_string(i)+".ffn_";
                    auto u=model.find(key+"up_exps.weight"),d=model.find(key+"down_exps.weight");
                    if(u==model.end() || d==model.end() || !fusion_pair(u->second,d->second))continue;
                    if(!fused_q)fused_q=alloc<Act>(2048*max(1,min(8,verify_max)));
                    fusion_mask[i]=255;
                }
                fusion_enabled=fused_q && opt && atoi(opt)>0;
            }
        }
        if(auto f=getenv("WIZZA_NEMO_STALL_CACHE"); f && atoi(f)>0) {
            join_times=alloc<JoinTime>(40);
            CU(cudaMemset(join_times,0,40*sizeof(JoinTime)));
        }
        if (use_lookahead && total_vram >= (8ull << 30)) {
            shadow_norm = alloc<float>(8 * P);
            shadow_buf = alloc<float>(8 * P);
            shadow_q = alloc<Act>(8 * 2048);
            shadow_ids = alloc<int>(2 * 8 * K);
            shadow_dest = alloc<int>(2 * 8 * K);
            shadow_miss = alloc<int>(2 * 8 * K);
            shadow_weights = alloc<float>(8 * K);
            shadow_slots = alloc<const byte_t *>(2 * 8 * 2 * K);
        }
        if (want_dmtp) {
            dmtp_init(total_vram, m);
        } else if (draft && model.count("m.nextn.eh_proj.weight")) {
            mtp_prev=alloc<float>(E);
            mtp_kv=kv_buffer<half>(size_t(ctx)*640);
            fprintf(stderr,"[nemo-native] experimental NextN Q4 assisted DFlash2, shared target embedding and head\n");
        }
        if (draft) {
            taps = alloc<float>(m * 5 * E);
            candidates = alloc<int>(R + MAX_DRAFT + 64*MAX_DRAFT);
            draft_map=alloc<int>(B*EXTRA);
            for (int i = 0; i < 4; i++)
                dkv[i] = kv_buffer<half>(size_t(capacity(i)) * 2048);
            if (mixed_draft) {
                dkv4_q8 = kv_buffer<byte_t>(DKV_RECENT * DKV4_Q8_BYTES);
                dkv4_cold = elastic_kv ? static_cast<byte_t*>(kv_arena.add_region(DKV4_Q4_BYTES, size_t(ctx)))
                                       : kv_buffer<byte_t>(size_t(ctx) * DKV4_Q4_BYTES);
                fprintf(stderr,"[nemo-native] draft KV history Q4, latest %d Q8, saved %zu KiB\n",
                        DKV_RECENT,(size_t(ctx)*(DKV4_Q8_BYTES-DKV4_Q4_BYTES)-DKV_RECENT*DKV4_Q8_BYTES)>>10);
            } else if (kv_q8)
                dkv4_q8 = elastic_kv ? static_cast<byte_t*>(kv_arena.add_region(DKV4_Q8_BYTES, size_t(capacity(4))))
                                     : kv_buffer<byte_t>(size_t(capacity(4)) * DKV4_Q8_BYTES);
            else
                dkv[4] = elastic_kv ? static_cast<half*>(kv_arena.add_region(2048*sizeof(half), size_t(capacity(4))))
                                    : kv_buffer<half>(size_t(capacity(4)) * 2048);
        }
        for (int i = 0; i < 40; i++) {
            prefix = "blk." + to_string(i) + ".";
            if (model.count(prefix + "ssm_a.weight")) {
                l[i].hist = alloc<float>(3 * C);
                l[i].state = alloc<float>(STATE);
                if ((draft || dmtp.active) && verify_max > 1) l[i].branch = alloc<float>(verify_max * (STATE + HIST));
            } else if (kv_q4) {
                l[i].kv_q4 = elastic_kv ? static_cast<byte_t*>(kv_arena.add_region(TARGET_KV_Q4_BYTES, size_t(ctx)))
                                        : kv_buffer<byte_t>(size_t(ctx) * TARGET_KV_Q4_BYTES);
            } else if (kv_q8) {
                l[i].kv_q8 = elastic_kv ? static_cast<byte_t*>(kv_arena.add_region(TARGET_KV_Q8_BYTES, size_t(ctx)))
                                        : kv_buffer<byte_t>(size_t(ctx) * TARGET_KV_Q8_BYTES);
            } else {
                l[i].kv = elastic_kv ? static_cast<half*>(kv_arena.add_region(640*sizeof(half), size_t(ctx)))
                                     : kv_buffer<half>(size_t(ctx) * 640);
            }
        }
        if (elastic_kv) {
            if (!kv_arena.ensure_with(min(4096, ctx), 0, [](){ return wizza::vmm::DriverApi::Handle(0); })) {
                fprintf(stderr, "[nemo-native] elastic KV initial commit failed; falling back to static KV\n");
                kv_arena.release_all();
                elastic_kv = false;
                if (draft) {
                    if (mixed_draft) dkv4_cold = kv_buffer<byte_t>(size_t(ctx) * DKV4_Q4_BYTES);
                    else if (kv_q8) dkv4_q8 = kv_buffer<byte_t>(size_t(capacity(4)) * DKV4_Q8_BYTES);
                    else dkv[4] = kv_buffer<half>(size_t(capacity(4)) * 2048);
                }
                for (int i = 0; i < 40; i++) {
                    prefix = "blk." + to_string(i) + ".";
                    if (model.count(prefix + "ssm_a.weight")) continue;
                    if (kv_q4) l[i].kv_q4 = kv_buffer<byte_t>(size_t(ctx) * TARGET_KV_Q4_BYTES);
                    else if (kv_q8) l[i].kv_q8 = kv_buffer<byte_t>(size_t(ctx) * TARGET_KV_Q8_BYTES);
                    else l[i].kv = kv_buffer<half>(size_t(ctx) * 640);
                }
            } else {
                fprintf(stderr, "[nemo-native] elastic VMM KV ready: reserved %zu MiB, initial mapped %zu MiB (%zu regions, gran %zu KiB)\n",
                        kv_arena.reserved_bytes()>>20, kv_arena.mapped_bytes()>>20, kv_arena.region_count(), kv_arena.granule()>>10);
            }
        }
        if (stage_stride) {
            int readers=std::max(1,std::min(6,int(std::thread::hardware_concurrency()/3)));
            if(auto opt=getenv("WIZZA_NEMO_READERS"))readers=max(1,min(8,atoi(opt)));
            io.start(readers);
            fprintf(stderr,"[nemo-native] parallel file readers %zu\n",io.workers.size()+1);
            int m_stage=width_max;
            pin(stage_ids,m_stage*K);
            pin(stage_miss,m_stage*K);
            CU(cudaHostAlloc(&stage_host,stage_stride*m_stage*K,cudaHostAllocMapped));
            host.push_back(stage_host);
            CU(cudaHostGetDevicePointer(&stage_device,stage_host,0));
        }
        size_t free = 0, total = 0;
        const bool have_nvml = wizza::hw::query_physical_free_vram(cur_dev, &free, &total);
        if (total == 0) CU(cudaMemGetInfo(&free, &total));
        // Adaptive headroom across 6/8 GB RTX, 12 GB WDDM, and 24..128 GB RTX/DGX GPUs.
        size_t reserve = have_nvml
            ? (total_vram >= (10ull << 30) ? (576ull << 20) : (384ull << 20))
            : (total_vram >= (10ull << 30) ? (768ull << 20) : (512ull << 20));
        if(wt_head_k() && total_vram>=(10ull<<30) && free>=(1320ull<<20)+per*40)
            reserve = 1320ull << 20;
        // A token visiting a distant expert should pay for a transfer
        // only once per large chunk. Lend its workspace back during decode.
        const char *pf_mode=getenv("WIZZA_NEMO_STREAM_PREFILL");
        if((!pf_mode || !strcmp(pf_mode,"auto")) && stream_pf_max==2048 &&
           ctx>=6144 && has_tc && !stage_stride && wt_head_k() &&
           total_vram >= (11ull<<30) &&
           free>=reserve+(480ull<<20)+per*max(width_max*K,88))
            stream_pf_max=4096;
        bool needs_pf_budget=stream_pf_max>2048;
#ifdef _WIN32
        needs_pf_budget |= total_vram<(16ull<<30);
#endif
        if(wt_head_k() && stream_pf_max>1024 && needs_pf_budget){
            const size_t extra=size_t(stream_pf_max-1024) * (160u<<10);
            if(free>=reserve+extra+per*max(width_max*K,88))
                reserve+=extra;
            else stream_pf_max=1024;
        }
        if(free < reserve + per * 10 && total_vram < (10ull << 30))
            reserve = 256ull << 20;
        if (!per || free < reserve + per * 10)
            throw runtime_error("insufficient free VRAM for exact expert cache");
        int count = int(min<size_t>(512, (free - reserve) / per));
        if (count < K * width_max) {
            width_max = count >= 4*K ? 4 : 1;
            if (prefill_max > 8 && width_max < 8) prefill_max = width_max;
        }
        if (draft && verify_max > width_max) verify_max = width_max;
        slot_count = count;
        fprintf(stderr, "[nemo-native] prefill %d (moe %d, stream %d), verify %d, kv %s, tc %d, lookahead %d, gdn_chunk %d\n",
                prefill_max, width_max, stream_pf_max, (draft || dmtp.active) ? verify_max : 0,
                kv_q4 ? "Q4_0" : (kv_q8 ? "Q8_0" : "FP16"), int(has_tc), int(use_lookahead && shadow_buf), gdn_pf_mode);
        // Residual VRAM and spare KV are assigned by measured demand.
        // Each active layer retains enough permanent slots for the full
        // union, even when temporary KV has all been retired.
        vector<int> order;
        for(int i=0;i<40;i++) if(model.count("blk."+to_string(i)+".hc_moe_read.weight")) order.push_back(i);
        stable_sort(order.begin(),order.end(),[&](int a,int b){return layout[a]>layout[b];});
        size_t left=free-reserve-count*per;
        // Spend part of the pinned layers' cache budget on slow file
        // misses. Keep the full union floor even when all KV loans expire.
        int depth_by_layer[40]={};
        bool disk[40]={};
        size_t cost[40]={};
        for(int i:order) {
            prefix="blk."+to_string(i)+".";
            auto u=wt("ffn_up_exps.weight");
            cost[i]=u.bytes*F+wt("ffn_down_exps.weight").bytes*D;
            disk[i]=u.file_backed;
            depth_by_layer[i]=count;
        }
        if(stage_stride && count<112 && count>K*width_max && !getenv("WIZZA_NEMO_FLAT_CACHE")) {
            const int floor=max(K*width_max,count-count/4);
            size_t wanted=0;
            for(int i:order) if(disk[i]) wanted+=(min(112,2*count)-count)*cost[i];
            for(int j=count;j>floor && left<wanted;j--)
                for(auto it=order.rbegin();it!=order.rend() && left<wanted;it++)
                    if(!disk[*it]) {--depth_by_layer[*it];left+=cost[*it];}
            bool more=true;
            while(more) {
                more=false;
                for(int i:order) if(disk[i] && depth_by_layer[i]<min(112,2*count) && left>=cost[i]){
                    depth_by_layer[i]++;left-=cost[i];more=true;
                }
            }
        }
        // Allocate the discretionary part of each layer's bank by its
        // measured misses. Preserve the worst-case verification union,
        // even when long-context KV has reclaimed every temporary slot.
        // An unseen layer must never be treated as a measured zero.
        if(!stage_stride && !order.empty() && width_max==8 && count>80 && count<144 &&
           layout[order.back()]>0 && !getenv("WIZZA_NEMO_FLAT_CACHE")) {
            const int floor=80;
            size_t budget=left;
            for(int i:order) { budget+=size_t(count-floor)*cost[i];depth_by_layer[i]=floor; }
            while(budget) {
                int best=-1;
                for(int i:order) {
                    if(depth_by_layer[i]>=192 || cost[i]>budget) continue;
                    if(best<0 || layout[i]*(depth_by_layer[best]-floor+1)>
                                 layout[best]*(depth_by_layer[i]-floor+1)) best=i;
                }
                if(best<0)break;
                ++depth_by_layer[best];
                budget-=cost[best];
            }
            left=budget;
        }
        cache_bytes=0;
        fprintf(stderr, "[nemo-native] base slots per MoE layer %d, cache budget %zu MiB, ctx %d\n", count,
                (count * per) >> 20, ctx);
        int depths[40]{};
        size_t pool_total_bytes = 0;
        for (int i : order) {
            prefix = "blk." + to_string(i) + ".";
            W u = wt("ffn_up_exps.weight"), d = wt("ffn_down_exps.weight");
            size_t a = u.bytes * F, c = d.bytes * D, n = a + c;
            int depth = depth_by_layer[i];
            if ((stage_stride || layout[i]) && depth < 512 && left >= n) { ++depth; left -= n; }
            depths[i] = depth;
            pool_layer_off[i] = wizza::vmm::round_up_align(pool_total_bytes, 256u);
            pool_layer_stride[i] = n;
            pool_layer_full[i] = depth;
            pool_layer_live[i] = depth;
            pool_total_bytes = pool_layer_off[i] + size_t(depth) * n;
        }
        vmm_keep_bytes = min<size_t>(reserve, size_t(384) << 20);
        if (elastic_kv && pool_total_bytes > 0) {
            size_t fine_tail = max<size_t>(pool_total_bytes / 4u, 256ull << 20);
            if (pool_arena.init(cur_dev, pool_total_bytes, 16ull << 20, fine_tail) && pool_arena.using_vmm()) {
                elastic_pool = true;
                fprintf(stderr, "[nemo-native] unified elastic pool arena: %zu MiB (coarse 16 MiB, fine tail %zu MiB)\n",
                        pool_arena.mapped_bytes()>>20, (pool_arena.reserved_bytes()-pool_arena.coarse_limit())>>20);
            } else {
                pool_arena.release_all();
                elastic_pool = false;
            }
        }
        pool_n_layers = 0;
        int preloaded = 0;
        for (int i:order) {
            prefix="blk."+to_string(i)+".";
            W u=wt("ffn_up_exps.weight"), d=wt("ffn_down_exps.weight");
            size_t a=u.bytes*F, c=d.bytes*D, n=a+c;
            int depth=depths[i];
            if (elastic_pool) {
                size_t end_b = pool_layer_off[i] + size_t(depth) * n;
                if (end_b > pool_arena.mapped_bytes()) {
                    depth = (pool_arena.mapped_bytes() <= pool_layer_off[i]) ? 0 : int((pool_arena.mapped_bytes() - pool_layer_off[i]) / n);
                }
                pool_layer_full[i] = pool_layer_live[i] = depth;
            }
            ++routed;
            pool_order[pool_n_layers++] = i;
            int capacity=512;
            byte_t *bank_ptr = elastic_pool ? (pool_arena.base() + pool_layer_off[i]) : alloc<byte_t>(depth*n);
            l[i].cache={alloc<int>(capacity,255),alloc<int>(capacity),bank_ptr,depth};
            l[i].cache.usage=stats+3+i*2;
            if(elastic_pool) {
                l[i].cache.live_limit=alloc<int>(1);
                CU(cudaMemcpy(l[i].cache.live_limit,&depth,sizeof(int),cudaMemcpyHostToDevice));
            }
            if(depth<512) {
                l[i].cache.reuse=alloc<int>(512);
                if(admit_margin_x10>0 && scratch_cfg!=0) {
                    l[i].cache.heat=alloc<int>(512);
                    l[i].cache.admit_min_uses=admit_min_uses;
                    l[i].cache.admit_margin_x10=admit_margin_x10;
                    int ns = scratch_cfg > 0 ? scratch_cfg : min(16, max(K, depth/8));
                    l[i].cache.hot_limit = (depth >= 48) ? max(K, depth - ns) : 0;
                }
            } else if(!u.file_backed) {
                preload_experts<<<dim3(4,512),256,0,transfer>>>(l[i].cache,u.p,d.p,int(a),int(c));
                ++preloaded;
            }
            cache_bytes+=depth*n; actual_slots+=depth;
        }
        if(admit_margin_x10>0 && scratch_cfg!=0)
            fprintf(stderr,"[nemo-native] cache admission guard: min_uses=%d margin=%.1fx scratch=%s\n",
                    admit_min_uses, admit_margin_x10/10.f, scratch_cfg>0 ? "fixed" : "auto");
        if(preloaded)
            fprintf(stderr,"[nemo-native] full-VRAM expert preload %d layers (100%% resident)\n",preloaded);
        if(stage_stride) {
            int staged_slots=0, mapped=0;
            for(int i:order) if(disk[i]) { staged_slots+=l[i].cache.count; ++mapped; }
            fprintf(stderr,"[nemo-native] file-backed layers %d, permanent slots %d\n",mapped,staged_slots);
        }
        fprintf(stderr,"[nemo-native] permanent expert layout %d slots, %zu MiB\n",actual_slots,cache_bytes>>20);
        // Only borrow in partial, device-resident, non-file-staged banks.
        // The same allocator checks current VRAM and downshifts as needed.
        if(!stage_stride && has_tc && stream_pf_max>=1024 && total_vram>=(10ull<<30) && ctx>4096 &&
           count>=K*width_max && count<256 && wt_head_k() &&
           !getenv("WIZZA_NEMO_NO_PF_LOANS")) ensure_stream_pf();
        lend_kv();
        {
            int n_dev = 0;
            cudaGetDeviceCount(&n_dev);
            cudaGetLastError();
            if (n_dev >= 2) {
                int peer_dev = -1;
                if (const char *ev = getenv("WIZZA_NEMO_PEER_DEVICE")) peer_dev = atoi(ev);
                else if (const char *ep = getenv("WIZZA_NEMO_PEER_POOL"); ep && atoi(ep) > 0) peer_dev = (cur_dev_id == 0 ? 1 : 0);
                if (peer_dev >= 0 && peer_dev != cur_dev_id && peer_dev < n_dev) {
                    const char *ea = getenv("WIZZA_NEMO_PEER_AUTO");
                    bool auto_swap = (ea && atoi(ea) > 0);
                    configure_peer_pool(peer_dev, auto_swap, true);
                }
                if (const char *etp = getenv("WIZZA_NEMO_TP"); etp && atoi(etp) == 2) {
                    int d0 = cur_dev_id, d1 = (cur_dev_id == 0 ? 1 : 0);
                    if (const char *eg = getenv("WIZZA_NEMO_GPUS")) {
                        int a = -1, b = -1;
                        if (sscanf(eg, "%d,%d", &a, &b) == 2 && a >= 0 && b >= 0 && a != b && a < n_dev && b < n_dev) {
                            d0 = a; d1 = b;
                        }
                    }
                    tp2.init(d0, d1, true);
                }
            }
        }
        if(auto mode=getenv("WIZZA_NEMO_HINTS"); mode && atoi(mode)>0 && draft && !use_lookahead && !stage_stride){
            for(int i=0;i<40;++i){
                auto &b=l[i].cache;
                if(!b.count || b.count>=512) continue;
                string key="blk."+to_string(i)+".";
                auto u=model.at(key+"ffn_up_exps.weight"),d=model.at(key+"ffn_down_exps.weight");
                if((u.bytes*F)%16 || (d.bytes*D)%16 || u.file_backed || d.file_backed) continue;
                hint_layer=i;
                hints=alloc<DraftHint>(1);
                CU(cudaMemset(hints,0,sizeof(DraftHint)));
                break;
            }
        }
        CU(cudaDeviceSynchronize());
    }
    const float *last = nullptr;
    bool uses_act(const W &w) const {
        return (!w.tiled && is_dp4a_type(w.type)) || (w.tiled && (w.type == 8 || w.type == 12));
    }
    void prequant(float *x, int n) {
        if (x != last) {
            quant<<<grid((n + 255) / 256), 256, 0, stream>>>(x, quantbuf, n);
            last = x;
        }
    }
    template <int NB, int LOOPS = 1>
    void dispatch_striped_k_q4k_nb(W w, float *y, int out_rows, cudaStream_t s) {
        constexpr int TPB = NB * 32;
        dim3 g(out_rows / 32, 1, 1);
        if (lanes == 1) { striped_k_q4k_dp4a<NB, 1, LOOPS><<<g, TPB, 0, s>>>(w, quantbuf, y); return; }
        if (lanes == 2) { striped_k_q4k_dp4a<NB, 2, LOOPS><<<g, TPB, 0, s>>>(w, quantbuf, y); return; }
        if (lanes == 3) { striped_k_q4k_dp4a<NB, 3, LOOPS><<<g, TPB, 0, s>>>(w, quantbuf, y); return; }
        if (lanes == 4) { striped_k_q4k_dp4a<NB, 4, LOOPS><<<g, TPB, 0, s>>>(w, quantbuf, y); return; }
        if (lanes == 5) { striped_k_q4k_dp4a<NB, 5, LOOPS><<<g, TPB, 0, s>>>(w, quantbuf, y); return; }
        if (lanes == 7) { striped_k_q4k_dp4a<NB, 7, LOOPS><<<g, TPB, 0, s>>>(w, quantbuf, y); return; }
        if (lanes == 8) { striped_k_q4k_dp4a<NB, 8, LOOPS><<<g, TPB, 0, s>>>(w, quantbuf, y); return; }
        if (lanes == 6) { g.z = 2; striped_k_q4k_dp4a<NB, 3, LOOPS><<<g, TPB, 0, s>>>(w, quantbuf, y); return; }
        if (lanes == 9) { g.z = 3; striped_k_q4k_dp4a<NB, 3, LOOPS><<<g, TPB, 0, s>>>(w, quantbuf, y); return; }
        g.z = lanes;
        striped_k_q4k_dp4a<NB, 1, LOOPS><<<g, TPB, 0, s>>>(w, quantbuf, y);
    }
    void dispatch_striped_k_q4k(W w, float *y, int out_rows, cudaStream_t s) {
        if (w.n == 1536) dispatch_striped_k_q4k_nb<6, 1>(w, y, out_rows, s);
        else if (w.n == 3072) dispatch_striped_k_q4k_nb<12, 1>(w, y, out_rows, s);
        else if (w.n == 4096) dispatch_striped_k_q4k_nb<16, 1>(w, y, out_rows, s);
        else dispatch_striped_k_q4k_nb<12, 4>(w, y, out_rows, s);
    }
    template <int Q, int NB>
    void dispatch_striped_k_nb(W w, float *x, float *y, int out_rows, cudaStream_t s) {
        constexpr int TPB = NB * 32;
        dim3 g(out_rows / 32, 1, 1);
        if (lanes == 1) { striped_k<Q, NB, 1><<<g, TPB, 0, s>>>(w, x, y); return; }
        if (lanes == 2) { striped_k<Q, NB, 2><<<g, TPB, 0, s>>>(w, x, y); return; }
        if (lanes == 3) { striped_k<Q, NB, 3><<<g, TPB, 0, s>>>(w, x, y); return; }
        if (lanes == 4) { striped_k<Q, NB, 4><<<g, TPB, 0, s>>>(w, x, y); return; }
        if (lanes == 5) { striped_k<Q, NB, 5><<<g, TPB, 0, s>>>(w, x, y); return; }
        if (lanes == 7) { striped_k<Q, NB, 7><<<g, TPB, 0, s>>>(w, x, y); return; }
        if (lanes == 8) { striped_k<Q, NB, 8><<<g, TPB, 0, s>>>(w, x, y); return; }
        if (lanes == 6) { g.z = 2; striped_k<Q, NB, 3><<<g, TPB, 0, s>>>(w, x, y); return; }
        if (lanes == 9) { g.z = 3; striped_k<Q, NB, 3><<<g, TPB, 0, s>>>(w, x, y); return; }
        g.z = lanes;
        striped_k<Q, NB, 1><<<g, TPB, 0, s>>>(w, x, y);
    }
    template <int Q>
    void dispatch_striped_k(W w, float *x, float *y, int out_rows, cudaStream_t s) {
        if (w.n == 1536) dispatch_striped_k_nb<Q, 6>(w, x, y, out_rows, s);
        else if (w.n == 3072) dispatch_striped_k_nb<Q, 12>(w, x, y, out_rows, s);
        else dispatch_striped_k_nb<Q, 16>(w, x, y, out_rows, s);
    }
    template <int Q, bool Hot, bool Draft9 = false>
    void dispatch_dense_dp4a(W w, float *y, int lim, cudaStream_t s) {
        dim3 g((lim + 7) / 8, 1, 1);
        if (lanes == 1) { tile_dot32<Q, 1><<<g, 256, 0, s>>>(w, quantbuf, y, lim); return; }
        if (lanes == 2) { tile_dot32<Q, 2><<<g, 256, 0, s>>>(w, quantbuf, y, lim); return; }
        if (lanes == 4) { tile_dot32<Q, 4><<<g, 256, 0, s>>>(w, quantbuf, y, lim); return; }
        if constexpr (Hot) {
            if (lanes == 3) { tile_dot32<Q, 3><<<g, 256, 0, s>>>(w, quantbuf, y, lim); return; }
            if (lanes == 5) { tile_dot32<Q, 5><<<g, 256, 0, s>>>(w, quantbuf, y, lim); return; }
            if (lanes == 7) { tile_dot32<Q, 7><<<g, 256, 0, s>>>(w, quantbuf, y, lim); return; }
            if (lanes == 8) { tile_dot32<Q, 8><<<g, 256, 0, s>>>(w, quantbuf, y, lim); return; }
            if (lanes == 6) { g.z = 2; tile_dot32<Q, 3><<<g, 256, 0, s>>>(w, quantbuf, y, lim); return; }
        } else {
            if (lanes == 8) { g.z = 2; tile_dot32<Q, 4><<<g, 256, 0, s>>>(w, quantbuf, y, lim); return; }
            if (lanes == 6) { g.z = 3; tile_dot32<Q, 2><<<g, 256, 0, s>>>(w, quantbuf, y, lim); return; }
        }
        if constexpr (Draft9) {
            if (lanes == 9) { tile_dot32<Q, 9><<<g, 256, 0, s>>>(w, quantbuf, y, lim); return; }
        } else if constexpr (Hot) {
            if (lanes == 9) { g.z = 3; tile_dot32<Q, 3><<<g, 256, 0, s>>>(w, quantbuf, y, lim); return; }
        }
        g.z = lanes;
        tile_dot32<Q, 1><<<g, 256, 0, s>>>(w, quantbuf, y, lim);
    }
    template <int Q>
    void dispatch_dense_fp(W w, float *x, float *y, int lim, cudaStream_t s) {
        dim3 g((lim + 7) / 8, 1, 1);
        if (lanes == 1) { dense_fp_tile<Q, 1><<<g, 256, 0, s>>>(w, x, y, lim); return; }
        if (lanes == 2) { dense_fp_tile<Q, 2><<<g, 256, 0, s>>>(w, x, y, lim); return; }
        if (lanes == 4) { dense_fp_tile<Q, 4><<<g, 256, 0, s>>>(w, x, y, lim); return; }
        if (lanes == 8) { g.z = 2; dense_fp_tile<Q, 4><<<g, 256, 0, s>>>(w, x, y, lim); return; }
        g.z = lanes;
        dense_fp_tile<Q, 1><<<g, 256, 0, s>>>(w, x, y, lim);
    }
    template <int Q>
    void dispatch_mixed_dense(W w, float *x, float *y, int lim, cudaStream_t s) {
        dim3 g((lim + 7) / 8, 1, 1);
        if (lanes == 2) { mixed_linear_tile<Q, 2><<<g, 256, 0, s>>>(w, x, y, lim); return; }
        if (lanes == 4) { mixed_linear_tile<Q, 4><<<g, 256, 0, s>>>(w, x, y, lim); return; }
        if (lanes == 8) { g.z = 2; mixed_linear_tile<Q, 4><<<g, 256, 0, s>>>(w, x, y, lim); return; }
        g.z = lanes;
        mixed_linear<Q><<<g, 256, 0, s>>>(w, x, y, w.n, nullptr);
    }
    void mm(string name, float *x, float *y, int experts = 0, int rows = 0, cudaStream_t custom_s = nullptr) {
        cudaStream_t s = custom_s ? custom_s : stream;
        W w = wt(name + ".weight");
        if (rows) w.map=draft_map;
        int lim = rows ? rows : w.m;
        int stride = experts == 1 ? 0 : w.n;
        int a = experts ? K : 1, n = experts == 2 ? w.n * K : w.n;
        bool use_act = uses_act(w);
        // A nine-row DFlash projection otherwise falls through the 8+1
        // generic dense split before it can reach the IQ2_S Tensor Core path.
        if(draft_tiles && has_tc && !experts && !rows && w.type==22 &&
           (lanes==5 || lanes==9) && prefix.rfind("d.blk.",0)==0){
            if(x!=last){
                quant<<<grid((n+255)/256),256,0,s>>>(x,quantbuf,n);
                if(!custom_s)last=x;
            }
            if(lanes==5) draft_iq2s_tc<5><<<(lim+31)/32,128,0,s>>>(w,quantbuf,y);
            else draft_iq2s_tc<9><<<(lim+31)/32,128,0,s>>>(w,quantbuf,y);
            return;
        }
        // Quantize once for all rows before slicing >8 dense rows into <=8-row tiles.
        if (!experts && lanes > 8 && !rows) {
            if (use_act && x != last) {
                quant<<<grid((n + 255) / 256), 256, 0, s>>>(x, quantbuf, n);
                if (!custom_s) last = x;
            }
            int saved_lanes = lanes;
            Act *saved_q = quantbuf;
            const float *saved_last = last;
            if (!use_act && !custom_s) saved_last = nullptr;
            int out_pitch = (w.m == V) ? V : P;
            for (int t0 = 0; t0 < saved_lanes; t0 += 8) {
                int cur = min(8, saved_lanes - t0);
                lanes = cur;
                quantbuf = saved_q + t0 * 2048;
                if (use_act) last = x + t0 * P;
                mm(name, x + t0 * P, y + t0 * out_pitch, 0, 0, s);
            }
            lanes = saved_lanes;
            quantbuf = saved_q;
            last = saved_last;
            return;
        }
        if (use_act) {
            if (x != last) {
                quant<<<grid((n + 255) / 256), 256, 0, s>>>(x, quantbuf, n);
                if (!custom_s) last = x;
            }
        } else if (!custom_s) {
            last = nullptr;
        }
        const byte_t **p = experts ? slots + (experts - 1) * K : nullptr;
        if(!experts && w.type==22 && lanes==4 && prefix.rfind("d.blk.",0)==0) {
            if (has_tc) draft_iq2s_tc<4><<<(lim+31)/32,128,0,s>>>(w,quantbuf,y);
            else draft_iq2s4<4><<<(lim+7)/8,256,0,s>>>(w,quantbuf,y);
            return;
        }
        if(!experts && w.type==22 && lanes==9 && prefix.rfind("d.blk.",0)==0) {
            if (has_tc) draft_iq2s_tc<9><<<(lim+31)/32,128,0,s>>>(w,quantbuf,y);
            else draft_iq2s4<9><<<(lim+7)/8,256,0,s>>>(w,quantbuf,y);
            return;
        }
        if (w.tiled && w.type == 12) {
            dispatch_striped_k_q4k(w, y, lim, s);
            return;
        }
        if (w.tiled && (w.type==13 || w.type==14)) {
            if (w.type==13) dispatch_striped_k<13>(w, x, y, lim, s);
            else dispatch_striped_k<14>(w, x, y, lim, s);
            return;
        }
        if (w.tiled) {
            int blocks=(lim+7)/8;
            if (lanes==1) striped_q8<1><<<blocks,256,0,s>>>(w,quantbuf,y);
            else if (lanes==2) striped_q8<2><<<blocks,256,0,s>>>(w,quantbuf,y);
            else if (lanes==3) striped_q8<3><<<blocks,256,0,s>>>(w,quantbuf,y);
            else if (lanes==4) striped_q8<4><<<blocks,256,0,s>>>(w,quantbuf,y);
            else if (lanes==5) striped_q8<5><<<blocks,256,0,s>>>(w,quantbuf,y);
            else if (lanes==6) striped_q8<6><<<blocks,256,0,s>>>(w,quantbuf,y);
            else if (lanes==7) striped_q8<7><<<blocks,256,0,s>>>(w,quantbuf,y);
            else if (lanes==9) striped_q8<9><<<blocks,256,0,s>>>(w,quantbuf,y);
            else striped_q8<8><<<blocks,256,0,s>>>(w,quantbuf,y);
            return;
        }
        if (!experts && w.type==8 && lanes>1) {
            int blocks=(lim+7)/8;
            if (lanes==2) q8_tile<2><<<blocks,256,0,s>>>(w,quantbuf,y);
            else if (lanes==3) q8_tile<3><<<blocks,256,0,s>>>(w,quantbuf,y);
            else if (lanes==4) q8_tile<4><<<blocks,256,0,s>>>(w,quantbuf,y);
            else if (lanes==5) q8_tile<5><<<blocks,256,0,s>>>(w,quantbuf,y);
            else if (lanes==6) q8_tile<6><<<blocks,256,0,s>>>(w,quantbuf,y);
            else if (lanes==7) q8_tile<7><<<blocks,256,0,s>>>(w,quantbuf,y);
            else if (lanes==9) q8_tile<9><<<blocks,256,0,s>>>(w,quantbuf,y);
            else q8_tile<8><<<blocks,256,0,s>>>(w,quantbuf,y);
            return;
        }
        // Dense multi-row tiled dispatch across ALL 30 GGUF formats (zero generic fallback).
        if (!experts) {
            switch (w.type) {
            case 0: dispatch_dense_fp<0>(w, x, y, lim, s); return;
            case 1: dispatch_dense_fp<1>(w, x, y, lim, s); return;
            case 30: dispatch_dense_fp<30>(w, x, y, lim, s); return;
            case 43: dispatch_dense_fp<43>(w, x, y, lim, s); return;
            case 13:
                if (lanes > 1) { dispatch_mixed_dense<13>(w, x, y, lim, s); return; }
                mixed_linear<13><<<dim3((lim+7)/8,1,1),256,0,s>>>(w,x,y,stride,nullptr); return;
            case 14:
                if (lanes > 1) { dispatch_mixed_dense<14>(w, x, y, lim, s); return; }
                mixed_linear<14><<<dim3((lim+7)/8,1,1),256,0,s>>>(w,x,y,stride,nullptr); return;
            case 39:
                if (!classic_mx && lanes > 1) { dispatch_mixed_dense<39>(w, x, y, lim, s); return; }
                if (classic_mx) mixed_linear<39,false><<<dim3((lim+7)/8,1,lanes),256,0,s>>>(w,x,y,stride,nullptr);
                else mixed_linear<39><<<dim3((lim+7)/8,1,lanes),256,0,s>>>(w,x,y,stride,nullptr);
                return;
            case 2: dispatch_dense_dp4a<2,true,true>(w, y, lim, s); return;
            case 22: dispatch_dense_dp4a<22,true,true>(w, y, lim, s); return;
            case 8: dispatch_dense_dp4a<8,true>(w, y, lim, s); return;
            case 10: dispatch_dense_dp4a<10,true>(w, y, lim, s); return;
            case 11: dispatch_dense_dp4a<11,true>(w, y, lim, s); return;
            case 12: dispatch_dense_dp4a<12,true>(w, y, lim, s); return;
            case 16: dispatch_dense_dp4a<16,true>(w, y, lim, s); return;
            case 17: dispatch_dense_dp4a<17,true>(w, y, lim, s); return;
            case 18:
                if (lanes > 1) { dispatch_mixed_dense<18>(w, x, y, lim, s); return; }
                mixed_linear<18><<<dim3((lim+7)/8,1,1),256,0,s>>>(w,x,y,stride,nullptr); return;
            case 21:
                if (lanes > 1) { dispatch_mixed_dense<21>(w, x, y, lim, s); return; }
                mixed_linear<21><<<dim3((lim+7)/8,1,1),256,0,s>>>(w,x,y,stride,nullptr); return;
            case 19: dispatch_dense_dp4a<19,true>(w, y, lim, s); return;
            case 23: dispatch_dense_dp4a<23,true>(w, y, lim, s); return;
            case 29:
                if (lanes > 1) { dispatch_mixed_dense<29>(w, x, y, lim, s); return; }
                mixed_linear<29><<<dim3((lim+7)/8,1,1),256,0,s>>>(w,x,y,stride,nullptr); return;
            case 3: dispatch_dense_dp4a<3,false>(w, y, lim, s); return;
            case 6: dispatch_dense_dp4a<6,false>(w, y, lim, s); return;
            case 7: dispatch_dense_dp4a<7,false>(w, y, lim, s); return;
            case 20: dispatch_dense_dp4a<20,false>(w, y, lim, s); return;
            case 34: dispatch_dense_dp4a<34,false>(w, y, lim, s); return;
            case 35: dispatch_dense_dp4a<35,false>(w, y, lim, s); return;
            case 40: dispatch_dense_dp4a<40,false>(w, y, lim, s); return;
            case 41: dispatch_dense_dp4a<41,false>(w, y, lim, s); return;
            case 42: dispatch_dense_dp4a<42,false>(w, y, lim, s); return;
            case 143: dispatch_dense_dp4a<143,false>(w, y, lim, s); return;
            default:
                generic<<<dim3((lim+7)/8,1,lanes),256,0,s>>>(w,x,y,stride,nullptr); return;
            }
        }
        // Coalesced MoE experts across batched rows (lanes > 1): read shared experts ONCE!
        if (lanes > 1) {
            int is_down = (experts == 2) ? 1 : 0;
            dim3 gg((lim + 7) / 8, lanes * K);
            if (w.type == 39 && !classic_mx) {
                linear_exps_grouped_mx<<<gg, 256, 0, s>>>(w, x, y, is_down, exp_groups);
                return;
            }
            if (w.type == 16 && (w.n == 768 || w.n == 4096)) {
                if (w.n == 768) {
                if (xxs_grid) linear_exps_grouped<16, 24, true><<<gg, 256, 0, s>>>(w, quantbuf, y, is_down, exp_groups, xxs_grid);
                else linear_exps_grouped<16, 24><<<gg, 256, 0, s>>>(w, quantbuf, y, is_down, exp_groups);
            }
                else {
                if (xxs_grid) linear_exps_grouped<16, 128, true><<<gg, 256, 0, s>>>(w, quantbuf, y, is_down, exp_groups, xxs_grid);
                else linear_exps_grouped<16, 128><<<gg, 256, 0, s>>>(w, quantbuf, y, is_down, exp_groups);
            }
                return;
            }
            if (w.type == 17 && (w.n == 768 || w.n == 4096)) {
                if (w.n == 768) linear_exps_grouped<17, 24><<<gg, 256, 0, s>>>(w, quantbuf, y, is_down, exp_groups);
                else linear_exps_grouped<17, 128><<<gg, 256, 0, s>>>(w, quantbuf, y, is_down, exp_groups);
                return;
            }
            if (w.type == 22 && (w.n == 768 || w.n == 4096)) {
                if (w.n == 768) linear_exps_grouped<22, 24><<<gg, 256, 0, s>>>(w, quantbuf, y, is_down, exp_groups);
                else linear_exps_grouped<22, 128><<<gg, 256, 0, s>>>(w, quantbuf, y, is_down, exp_groups);
                return;
            }
            if (w.type == 19 && w.n == 4096) {
                linear_exps_grouped<19, 128><<<gg, 256, 0, s>>>(w, quantbuf, y, is_down, exp_groups);
                return;
            }
#define RUN_G(Q) case Q: linear_exps_grouped<Q><<<gg, 256, 0, s>>>(w, quantbuf, y, is_down, exp_groups); return
            switch (w.type) {
                RUN_G(2); RUN_G(3); RUN_G(6); RUN_G(7); RUN_G(8);
                RUN_G(10); RUN_G(11); RUN_G(12);
                RUN_G(16); RUN_G(17); RUN_G(19); RUN_G(20); RUN_G(22); RUN_G(23);
                RUN_G(34); RUN_G(35); RUN_G(40); RUN_G(41); RUN_G(42); RUN_G(143);
            default: break;
            }
#undef RUN_G
        }
        dim3 grid((lim + 7) / 8, a, lanes);
        if (w.type == 16 && (w.n == 768 || w.n == 4096)) {
            if (w.n == 768) linear<16, 24><<<grid, 256, 0, s>>>(w, x, quantbuf, y, stride, p);
            else linear<16, 128><<<grid, 256, 0, s>>>(w, x, quantbuf, y, stride, p);
            return;
        }
        if (w.type == 17 && (w.n == 768 || w.n == 4096)) {
            if (w.n == 768) linear<17, 24><<<grid, 256, 0, s>>>(w, x, quantbuf, y, stride, p);
            else linear<17, 128><<<grid, 256, 0, s>>>(w, x, quantbuf, y, stride, p);
            return;
        }
        if (w.type == 22 && (w.n == 768 || w.n == 4096)) {
            if (w.n == 768) linear<22, 24><<<grid, 256, 0, s>>>(w, x, quantbuf, y, stride, p);
            else linear<22, 128><<<grid, 256, 0, s>>>(w, x, quantbuf, y, stride, p);
            return;
        }
        if (w.type == 19 && w.n == 4096) {
            linear<19, 128><<<grid, 256, 0, s>>>(w, x, quantbuf, y, stride, p);
            return;
        }
#define RUN(Q)                                                                                               \
    case Q:                                                                                                  \
        linear<Q><<<grid, 256, 0, s>>>(w, x, quantbuf, y, stride, p);                                        \
        break
        switch (w.type) {
        case 18: mixed_linear<18><<<grid,256,0,s>>>(w,x,y,stride,p); break;
        case 21: mixed_linear<21><<<grid,256,0,s>>>(w,x,y,stride,p); break;
        case 29: mixed_linear<29><<<grid,256,0,s>>>(w,x,y,stride,p); break;
        case 39:
            if(classic_mx) mixed_linear<39,false><<<grid,256,0,s>>>(w,x,y,stride,p);
            else mixed_linear<39><<<grid,256,0,s>>>(w,x,y,stride,p);
            break;
        case 14: mixed_linear<14><<<grid,256,0,s>>>(w,x,y,stride,p); break;
        case 13: mixed_linear<13><<<grid,256,0,s>>>(w,x,y,stride,p); break;
            RUN(0); RUN(1); RUN(30); RUN(43);
            RUN(2); RUN(3); RUN(6); RUN(7); RUN(8);
            RUN(10); RUN(11); RUN(12);
            RUN(16); RUN(17); RUN(19); RUN(20); RUN(22); RUN(23);
            RUN(34); RUN(35); RUN(40); RUN(41); RUN(42); RUN(143);
        default:
            generic<<<grid, 256, 0, s>>>(w, x, y, stride, p);
            break;
        }
#undef RUN
    }
    void read(string what, string key, float *out, int pitch=P, bool with_quant=false) {
        norm<<<grid(1), 256, 0, stream>>>(st, f(what + ".weight"), f(key + ".weight"), out, E, 1.e-5f,
                                          nullptr, pitch, with_quant ? quantbuf : nullptr);
        if (with_quant) last = out;
    }
    void write(string key, float *x, float *z = nullptr) {
        auto mix = wt(key + "_mix.weight");
        const float *w = f(key + "_write.weight");
        if (mix.type == 0)
            merge<<<grid(12), 256, 0, stream>>>(st, (const float *)mix.p, w, x, z);
        else if (mix.type == 1)
            merge<<<grid(12), 256, 0, stream>>>(st, (const half *)mix.p, w, x, z);
        else throw runtime_error("unsupported HC mixing precision");
    }
// Experimental NextN single-token fallback. The MQA layer has a separate
// linear KV arena. A speculative row lives at pos and is overwritten on commit.
    float *mtp_prev=nullptr;
    half *mtp_kv=nullptr;
    cudaGraphExec_t mtp_graphs[2]{};
    void mtp_projection(bool predict,bool sparse=false) {
        auto T=[&](int i){return tmp+size_t(i)*P*lanes;};
        prefix="";
        last=nullptr;
        embed_any<<<dim3(12,lanes),256,0,stream>>>(wt("token_embd.weight"),in,T(0),1);
        shifted_h<<<grid(12),256,0,stream>>>(T(1),taps,mtp_prev,step);
        prefix="m.";
        auto normalize=[&](const char *key,float *x,float *y){
            norm<<<grid(1),256,0,stream>>>(x,nullptr,f(string(key)+".weight"),y,E,1e-5f);
            last=nullptr;
        };
        normalize("nextn.enorm",T(0),T(2));
        normalize("nextn.hnorm",T(1),T(2)+E);
        mm("nextn.eh_proj",T(2),T(3));
        normalize("attn_norm",T(3),T(4));
        mm("attn_k",T(4),T(5));
        mm("attn_v",T(4),T(6));
        mm("indexer.attn_k",T(4),T(7));
        norm<<<grid(1),128,0,stream>>>(T(7),nullptr,f("indexer.k_norm.weight"),T(8),128,1e-6f,f("indexer.k_norm.bias"));
        append<<<grid(1),256,0,stream>>>(mtp_kv,T(5),T(6),T(8),step);
        if(!predict){
            CU(cudaMemcpyAsync(mtp_prev,taps+(lanes-1)*5*E+4*E,E*sizeof(float),cudaMemcpyDeviceToDevice,stream));
            last=nullptr;
            return;
        }
        mm("attn_q",T(4),T(5));
        if(sparse){
            norm<<<1,256,0,stream>>>(T(4),nullptr,f("indexer.q_norm.weight"),T(6),E,1e-6f,f("indexer.q_norm.bias"));
            last=nullptr;
            mm("indexer.attn_q_b",T(6),T(7));
            mm("indexer.proj",T(4),T(8));
            score<<<256,256,0,stream>>>(mtp_kv,T(7),T(8),scorebuf,step,ctx);
            shortlist<<<1,1024,0,stream>>>(scorebuf,idx,step,ctx);
        }
        attend<<<16,256,0,stream>>>(mtp_kv,T(5),T(6),sparse?idx:nullptr,step);
        last=nullptr;
        mm("attn_output",T(6),T(7));
        normalize("ffn_pre_exp_norm",T(3),T(0));
        mtp_add<<<12,256,0,stream>>>(T(3),T(7),nullptr);
        normalize("ffn_norm",T(3),T(4));
        mm("ffn_gate_inp",T(0),T(1));
        route<<<1,32,0,stream>>>(T(1),f("exp_probs_b.bias"),ids,weights);
        mtp_bind<<<1,K,0,stream>>>(ids,slots,wt("ffn_up_exps.weight"),wt("ffn_down_exps.weight"));
        mm("ffn_latent_down",T(0),T(2));
        mm("ffn_up_exps",T(2),T(6),1);
        act<<<K*F/256,256,0,stream>>>(T(6));
        mm("ffn_down_exps",T(6),T(7),2);
        reduce_norm_quant<<<1,256,0,stream>>>(T(7),weights,f("ffn_routed_norm.weight"),T(8),nullptr);
        last=nullptr;
        mm("ffn_latent_up",T(8),T(9));
        mm("ffn_up_shexp",T(4),T(5));
        act<<<F/256,256,0,stream>>>(T(5));
        mm("ffn_down_shexp",T(5),T(6));
        mtp_add<<<12,256,0,stream>>>(T(3),T(6),T(9));
        normalize("nextn.shared_head_norm",T(3),T(0));
        prefix="";
        mm("output",T(0),T(1));
        top<<<1024,256,0,stream>>>(T(1),answer,T(6),V);
        top<<<1,1024,0,stream>>>(T(6),answer+1024,nullptr,1024);
        last=nullptr;
    }
    void dmtp_init(size_t total_vram, int m_rows) {
        const string saved_prefix = prefix;
        prefix = "";
        W up_w = wt("m.ffn_up_exps.weight"), dn_w = wt("m.ffn_down_exps.weight");
        const size_t a_b = size_t(up_w.bytes) * F, c_b = size_t(dn_w.bytes) * D, e_b = a_b + c_b;
        int hot_k = (total_vram <= (16ull << 30)) ? 64 : ((total_vram <= (28ull << 30)) ? 128 : 512);
        if (const char *ev = getenv("WIZZA_NEMO_DMTP_HOT")) hot_k = max(K, min(512, atoi(ev)));
        int ring_cap = (total_vram <= (16ull << 30)) ? 4096 : ((total_vram <= (28ull << 30)) ? 8192 : 16384);
        if (const char *ev = getenv("WIZZA_NEMO_DMTP_RING")) ring_cap = max(256, min(65536, atoi(ev)));
        bool use_proxy = true;
        if (const char *ev = getenv("WIZZA_NEMO_DMTP_PROXY")) use_proxy = (atoi(ev) != 0);
        float conf = 0.45f;
        if (const char *ev = getenv("WIZZA_NEMO_DMTP_CONF")) {
            float v = float(atof(ev));
            if (v > 0.f && v < 1.f) conf = v;
        }
        dmtp.hot_k = hot_k;
        dmtp.ring_cap = ring_cap;
        dmtp.use_proxy = use_proxy;
        dmtp.conf_thresh = conf;
        dmtp.up_bytes = a_b;
        dmtp.dn_bytes = c_b;

        vector<int> exp_ord(512);
        for (int e = 0; e < 512; ++e) exp_ord[e] = e;
        if (has_m_bias) {
            stable_sort(exp_ord.begin(), exp_ord.end(), [&](int a, int b) {
                return h_m_bias[a] > h_m_bias[b];
            });
        }
        CU(cudaMalloc(&dmtp.hot_pool, size_t(hot_k) * e_b));
        CU(cudaMalloc(&dmtp.res_mask, 512));
        CU(cudaMalloc(&dmtp.exp_to_slot, 512 * sizeof(int)));
        vector<uint8_t> h_mask(512, 0);
        vector<int> h_map(512, 0);
        const byte_t *h_up = host_expert.at("m.ffn_up_exps.weight");
        const byte_t *h_dn = host_expert.at("m.ffn_down_exps.weight");
        for (int s = 0; s < hot_k; ++s) {
            int e = exp_ord[s];
            h_mask[e] = 1;
            h_map[e] = s;
            byte_t *dst = dmtp.hot_pool + size_t(s) * e_b;
            CU(cudaMemcpy(dst, h_up + size_t(e) * a_b, a_b, cudaMemcpyHostToDevice));
            CU(cudaMemcpy(dst + a_b, h_dn + size_t(e) * c_b, c_b, cudaMemcpyHostToDevice));
        }
        CU(cudaMemcpy(dmtp.res_mask, h_mask.data(), 512, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(dmtp.exp_to_slot, h_map.data(), 512 * sizeof(int), cudaMemcpyHostToDevice));

        CU(cudaMalloc(&dmtp.kv_ring, size_t(ring_cap) * DMTP_KV_Q8_BYTES));
        CU(cudaMemset(dmtp.kv_ring, 0, size_t(ring_cap) * DMTP_KV_Q8_BYTES));
        CU(cudaMalloc(&dmtp.h_prev, E * sizeof(float)));
        CU(cudaMemset(dmtp.h_prev, 0, E * sizeof(float)));
        CU(cudaMalloc(&dmtp.h_chain, E * sizeof(float)));
        CU(cudaMalloc(&dmtp.d_tok_in, sizeof(int)));
        CU(cudaMalloc(&dmtp.d_pos, sizeof(int)));
        CU(cudaMalloc(&dmtp.d_out_tok, sizeof(int)));
        CU(cudaMalloc(&dmtp.d_out_prob, sizeof(float)));
        CU(cudaHostAlloc(&dmtp.h_out_tok, 8 * sizeof(int), cudaHostAllocDefault));
        CU(cudaHostAlloc(&dmtp.h_out_prob, 8 * sizeof(float), cudaHostAllocDefault));
        dmtp_h_buf = alloc<float>(size_t(m_rows) * E);

        if (use_proxy) {
            CU(cudaMalloc(&dmtp.proxy_rows, size_t(DMTP_PROXY_ROWS) * DMTP_ROW_BYTES_2B));
            CU(cudaMalloc(&dmtp.proxy_vocab, size_t(DMTP_PROXY_ROWS) * sizeof(int)));
            CU(cudaMalloc(&dmtp.cand_scores, 64 * sizeof(float)));
            CU(cudaMalloc(&dmtp.cand_ids, 64 * sizeof(int)));
            vector<int> hv(DMTP_PROXY_ROWS, -1);
            for (int r = 0; r < DMTP_BASE_VOCAB; ++r) hv[r] = r;
            CU(cudaMemcpy(dmtp.proxy_vocab, hv.data(), hv.size() * sizeof(int), cudaMemcpyHostToDevice));
            dmtp_pack_proxy_rows_2b<<<DMTP_BASE_VOCAB, 128, 0, stream>>>(
                wt("output.weight"), dmtp.proxy_vocab, DMTP_BASE_VOCAB, dmtp.proxy_rows);
            CU(cudaStreamSynchronize(stream));
        }
        dmtp.active = true;
        prefix = saved_prefix;
        fprintf(stderr, "[nemo-native] DMTP-5 ready: hot=%d (%.1f MiB), ring=%d (%.2f MiB), proxy=%s (%.1f MiB), conf=%.2f\n",
                hot_k, double(size_t(hot_k) * e_b) / (1024.0 * 1024.0),
                ring_cap, double(size_t(ring_cap) * DMTP_KV_Q8_BYTES) / (1024.0 * 1024.0),
                use_proxy ? "2b+rescore64" : "exact",
                use_proxy ? double(size_t(DMTP_PROXY_ROWS) * DMTP_ROW_BYTES_2B) / (1024.0 * 1024.0) : 0.0,
                conf);
    }

    void dmtp_ring_ingest_one(int tok, const float *h_src, int ring_pos) {
        if (!dmtp.active || tok < 0 || tok >= V || ring_pos < 0) return;
        const int saved_lanes = lanes;
        const string saved_prefix = prefix;
        lanes = 1;
        // Use planes T(8..13) so nc_run() logits at T(1..5) (V = 4*P floats) are NEVER clobbered!
        auto T = [&](int k) { return tmp + size_t(k) * P; };
        CU(cudaMemcpyAsync(dmtp.d_tok_in, &tok, sizeof(int), cudaMemcpyHostToDevice, stream));
        CU(cudaMemcpyAsync(dmtp.d_pos, &ring_pos, sizeof(int), cudaMemcpyHostToDevice, stream));
        prefix = "";
        last = nullptr;
        embed_any<<<dim3(12, 1), 256, 0, stream>>>(wt("token_embd.weight"), dmtp.d_tok_in, T(8), 1);
        prefix = "m.";
        norm<<<grid(1), 256, 0, stream>>>(T(8), nullptr, f("nextn.enorm.weight"), T(9), E, 1e-5f);
        norm<<<grid(1), 256, 0, stream>>>(h_src, nullptr, f("nextn.hnorm.weight"), T(9) + E, E, 1e-5f);
        last = nullptr;
        mm("nextn.eh_proj", T(9), T(10));
        norm<<<grid(1), 256, 0, stream>>>(T(10), nullptr, f("attn_norm.weight"), T(11), E, 1e-5f);
        last = nullptr;
        mm("attn_k", T(11), T(12));
        mm("attn_v", T(11), T(13));
        dmtp_kv_ring_append_q8<<<1, 256, 0, stream>>>(dmtp.kv_ring, T(12), T(13), dmtp.ring_cap, dmtp.d_pos);
        lanes = saved_lanes;
        prefix = saved_prefix;
        last = nullptr;
    }

    int dmtp_propose(int anchor, int *out, int max_d) {
        if (!dmtp.active || pending || pos < 1 || pos >= ctx || anchor < 0 || anchor >= V || max_d < 1)
            throw runtime_error("invalid DMTP-5 request");
        int steps = min(5, min(max_d, ctx - pos));
        if (steps <= 0) return 0;
        const int saved_lanes = lanes;
        const string saved_prefix = prefix;
        lanes = 1;
        auto T = [&](int k) { return tmp + size_t(k) * P; };
        int cur_tok = anchor;
        float cum_prob = 1.f;
        int produced = 0;
        for (int d = 0; d < steps; ++d) {
            int cur_pos = pos + d;
            CU(cudaMemcpyAsync(dmtp.d_tok_in, &cur_tok, sizeof(int), cudaMemcpyHostToDevice, stream));
            CU(cudaMemcpyAsync(dmtp.d_pos, &cur_pos, sizeof(int), cudaMemcpyHostToDevice, stream));
            prefix = "";
            last = nullptr;
            embed_any<<<dim3(12, 1), 256, 0, stream>>>(wt("token_embd.weight"), dmtp.d_tok_in, T(0), 1);
            const float *h_src = (d == 0) ? dmtp.h_prev : dmtp.h_chain;
            prefix = "m.";
            norm<<<grid(1), 256, 0, stream>>>(T(0), nullptr, f("nextn.enorm.weight"), T(2), E, 1e-5f);
            norm<<<grid(1), 256, 0, stream>>>(h_src, nullptr, f("nextn.hnorm.weight"), T(2) + E, E, 1e-5f);
            last = nullptr;
            mm("nextn.eh_proj", T(2), T(3));
            norm<<<grid(1), 256, 0, stream>>>(T(3), nullptr, f("attn_norm.weight"), T(4), E, 1e-5f);
            last = nullptr;
            mm("attn_q", T(4), T(5));
            mm("attn_k", T(4), T(6));
            mm("attn_v", T(4), T(7));
            dmtp_kv_ring_append_q8<<<1, 256, 0, stream>>>(dmtp.kv_ring, T(6), T(7), dmtp.ring_cap, dmtp.d_pos);
            dmtp_mqa_ring_q8<<<16, 256, 0, stream>>>(dmtp.kv_ring, dmtp.ring_cap, dmtp.d_pos, T(5), T(6));
            last = nullptr;
            mm("attn_output", T(6), T(7));
            norm<<<grid(1), 256, 0, stream>>>(T(3), nullptr, f("ffn_pre_exp_norm.weight"), T(0), E, 1e-5f);
            mtp_add<<<12, 256, 0, stream>>>(T(3), T(7), nullptr);
            norm<<<grid(1), 256, 0, stream>>>(T(3), nullptr, f("ffn_norm.weight"), T(4), E, 1e-5f);
            last = nullptr;
            mm("ffn_gate_inp", T(0), T(1));
            dmtp_route_topk<<<1, 32, 0, stream>>>(
                T(1), f("exp_probs_b.bias"), dmtp.res_mask, dmtp.topk,
                ids, weights, slots, dmtp.hot_pool, dmtp.up_bytes, dmtp.dn_bytes, dmtp.exp_to_slot);
            mm("ffn_latent_down", T(0), T(2));
            mm("ffn_up_exps", T(2), T(6), 1);
            act<<<K * F / 256, 256, 0, stream>>>(T(6));
            mm("ffn_down_exps", T(6), T(7), 2);
            reduce_norm_quant<<<1, 256, 0, stream>>>(T(7), weights, f("ffn_routed_norm.weight"), T(8), nullptr);
            last = nullptr;
            mm("ffn_latent_up", T(8), T(9));
            mm("ffn_up_shexp", T(4), T(5));
            act<<<F / 256, 256, 0, stream>>>(T(5));
            mm("ffn_down_shexp", T(5), T(6));
            mtp_add<<<12, 256, 0, stream>>>(T(3), T(6), T(9));
            CU(cudaMemcpyAsync(dmtp.h_chain, T(3), E * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            norm<<<grid(1), 256, 0, stream>>>(T(3), nullptr, f("nextn.shared_head_norm.weight"), T(0), E, 1e-5f);
            last = nullptr;
            prefix = "";
            if (dmtp.use_proxy) {
                dmtp_proxy_scan_2b<<<64, 128, 0, stream>>>(
                    dmtp.proxy_rows, dmtp.proxy_vocab, dmtp.total_proxy_rows, T(0),
                    dmtp.cand_scores, dmtp.cand_ids);
                dmtp_rescore_exact<<<1, 256, 0, stream>>>(
                    wt("output.weight"), T(0), dmtp.cand_ids, 64, dmtp.d_out_tok, dmtp.d_out_prob);
                CU(cudaMemcpyAsync(dmtp.h_out_tok, dmtp.d_out_tok, sizeof(int), cudaMemcpyDeviceToHost, stream));
                CU(cudaMemcpyAsync(dmtp.h_out_prob, dmtp.d_out_prob, sizeof(float), cudaMemcpyDeviceToHost, stream));
                wait_target();
                int nxt = dmtp.h_out_tok[0];
                float pr = dmtp.h_out_prob[0];
                if (nxt < 0 || nxt >= V) break;
                cum_prob *= pr;
                if (d > 0 && cum_prob < dmtp.conf_thresh) break;
                out[produced++] = nxt;
                cur_tok = nxt;
            } else {
                mm("output", T(0), T(1));
                top<<<1024, 256, 0, stream>>>(T(1), answer, T(6), V);
                top<<<1, 1024, 0, stream>>>(T(6), answer + 1024, nullptr, 1024);
                CU(cudaMemcpyAsync(host_ids, answer, 1025 * sizeof(int), cudaMemcpyDeviceToHost, stream));
                wait_target();
                int bi = host_ids[1024];
                if (bi < 0 || bi >= 1024) break;
                int nxt = host_ids[bi];
                if (nxt < 0 || nxt >= V) break;
                out[produced++] = nxt;
                cur_tok = nxt;
            }
        }
        lanes = saved_lanes;
        prefix = saved_prefix;
        last = nullptr;
        dmtp.h_last_draft_len = produced;
        return produced;
    }

    int next_token(int anchor){
        if(!mtp_prev || !draft || pending || pos<=0 || pos>=ctx || anchor<0 || anchor>=V)
            throw runtime_error("invalid MTP state");
        lanes=1;
        auto &g=mtp_graphs[pos>=2048];
        if(!g){
            CU(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
            mtp_projection(true,pos>=2048);
            finish_capture(g);
        }
        CU(cudaMemcpyAsync(in,&anchor,sizeof(int),cudaMemcpyHostToDevice,stream));
        CU(cudaMemcpyAsync(step,&pos,sizeof(int),cudaMemcpyHostToDevice,stream));
        CU(cudaGraphLaunch(g,stream));
        CU(cudaMemcpyAsync(host_ids,answer,1025*sizeof(int),cudaMemcpyDeviceToHost,stream));
        wait_target();
        int i=host_ids[1024];
        if(i<0 || i>=1024 || host_ids[i]<0 || host_ids[i]>=V) throw runtime_error("invalid MTP result");
        return host_ids[i];
    }
#include "draft_engine.cuh"
    void run_moe_grouped_proj(W w, const float *x, const Act *a_buf, float *y, int is_down, const ExpGroups *grp, cudaStream_t s) {
        dim3 gg((w.m + 7) / 8, lanes * K);
        if (w.type == 39 && !classic_mx) {
            linear_exps_grouped_mx<<<gg, 256, 0, s>>>(w, x, y, is_down, grp);
            return;
        }
        if (w.type == 16 && (w.n == 768 || w.n == 4096)) {
            if (w.n == 768) {
                if (xxs_grid) linear_exps_grouped<16, 24, true><<<gg, 256, 0, s>>>(w, a_buf, y, is_down, grp, xxs_grid);
                else linear_exps_grouped<16, 24><<<gg, 256, 0, s>>>(w, a_buf, y, is_down, grp);
            }
            else {
                if (xxs_grid) linear_exps_grouped<16, 128, true><<<gg, 256, 0, s>>>(w, a_buf, y, is_down, grp, xxs_grid);
                else linear_exps_grouped<16, 128><<<gg, 256, 0, s>>>(w, a_buf, y, is_down, grp);
            }
            return;
        }
        if (w.type == 17 && (w.n == 768 || w.n == 4096)) {
            if (w.n == 768) linear_exps_grouped<17, 24><<<gg, 256, 0, s>>>(w, a_buf, y, is_down, grp);
            else linear_exps_grouped<17, 128><<<gg, 256, 0, s>>>(w, a_buf, y, is_down, grp);
            return;
        }
        if (w.type == 22 && (w.n == 768 || w.n == 4096)) {
            if (w.n == 768) linear_exps_grouped<22, 24><<<gg, 256, 0, s>>>(w, a_buf, y, is_down, grp);
            else linear_exps_grouped<22, 128><<<gg, 256, 0, s>>>(w, a_buf, y, is_down, grp);
            return;
        }
        if (w.type == 19 && w.n == 4096) {
            linear_exps_grouped<19, 128><<<gg, 256, 0, s>>>(w, a_buf, y, is_down, grp);
            return;
        }
#define RUN_GP(Q) case Q: linear_exps_grouped<Q><<<gg, 256, 0, s>>>(w, a_buf, y, is_down, grp); return
        switch (w.type) {
            RUN_GP(2); RUN_GP(3); RUN_GP(6); RUN_GP(7); RUN_GP(8);
            RUN_GP(10); RUN_GP(11); RUN_GP(12);
            RUN_GP(16); RUN_GP(17); RUN_GP(19); RUN_GP(20); RUN_GP(22); RUN_GP(23);
            RUN_GP(34); RUN_GP(35); RUN_GP(40); RUN_GP(41); RUN_GP(42); RUN_GP(143);
        default: break;
        }
#undef RUN_GP
    }
    void forward(bool longctx, bool head, bool verify=false) {
        last = nullptr;
        auto T = [&](int i) { return tmp + i * P * lanes; };
        prefix = "";
        if(hints && head && lanes<=8){
            Bank bank=l[hint_layer].cache;
            string key="blk."+to_string(hint_layer)+".";
            auto u=model.at(key+"ffn_up_exps.weight"),d=model.at(key+"ffn_down_exps.weight");
            CU(cudaEventRecord(route_ready,stream));
            CU(cudaStreamWaitEvent(transfer,route_ready,0));
            hint_lookup<<<1,32,0,transfer>>>(hints,in);
            // Use the last step of the entire batch to protect inactive KV tails.
            prefetch_select_batch<512><<<1,512,0,transfer>>>(bank,hints->id,hints->dest,hints->miss,epoch,K,step+lanes-1);
            fetch<<<dim3(8,K),256,0,transfer>>>(bank,u.p,d.p,u.bytes*F,d.bytes*D,hints->id,hints->dest,hints->miss,hints->slots);
        }
        auto tok = wt("token_embd.weight");
        if (tok.type == 8)
            embed<<<grid(12), 256, 0, stream>>>(tok, in, st);
        else
            embed_any<<<grid(12), 256, 0, stream>>>(tok, in, st, 3);
        for (int i = 0; i < 40; ++i) {
            prefix = "blk." + to_string(i) + ".";
            Layer &z = l[i];
            bool moe = z.cache.count;
            bool offload=false;
            bool do_hits_first=false;
            bool grouped_queue=false,split_queue=false,early=false;
            if (moe) {
                bool need_q0 = uses_act(wt("ffn_gate_inp.weight")) || uses_act(wt("ffn_latent_down.weight"));
                read("hc_moe_read", "ffn_pre_exp_norm", T(0), P, need_q0);
                mm("ffn_gate_inp", T(0), T(1), 0, 0, stream);
                route<<<grid(1), 32, 0, stream>>>(T(1), f("exp_probs_b.bias"), ids, weights);
                W up=wt("ffn_up_exps.weight"),dn=wt("ffn_down_exps.weight");
                offload=split && head && CpuExperts::type_supported(up.type) && CpuExperts::type_supported(dn.type) && z.cache.count<512;
                int cpu_cap = offload ? cpu_cap_for(lanes) : 0;
                bool fmt_ok = (is_dp4a_type(up.type) || (up.type == 39 && !classic_mx)) &&
                              (is_dp4a_type(dn.type) || (dn.type == 39 && !classic_mx));
                do_hits_first = use_hits_first && (lanes <= 8) && !up.file_backed && (z.cache.count < 512) && fmt_ok;
                if(offload) mm("ffn_latent_down", T(0), T(2));
                if(lanes <= 8) {
                    CU(cudaEventRecord(route_ready, stream));
                    CU(cudaStreamWaitEvent(transfer, route_ready, 0));
                    // Only this path owns every destination. File staging, CPU bypass,
                    // lookahead and hits-first keep their original synchronization.
                    if (i==hint_layer && head) hint_train<<<1,1,0,transfer>>>(hints,in,ids,lanes*K);
                    const bool compact = head && fetch_ctas>0 && !offload && !do_hits_first &&
                                         !up.file_backed && !use_lookahead && z.cache.count<512;
                    int *queue = compact ? cold_queue : nullptr;
                    grouped_queue=queue && lanes>1;
                    // One epoch protects the union of this batch from eviction across any bank up to 512 slots.
                    if(z.cache.count<=128)
                        select_batch<128><<<1,128,0,transfer>>>(z.cache,ids,dest,miss,epoch,stats,lanes*K,step,offload,cpu_cap,queue,
                            grouped_queue ? exp_groups : nullptr, up.bytes*F, up.bytes*F+dn.bytes*D);
                    else if(z.cache.count<=256)
                        select_batch<256><<<1,256,0,transfer>>>(z.cache,ids,dest,miss,epoch,stats,lanes*K,step,offload,cpu_cap,queue,
                            grouped_queue ? exp_groups : nullptr, up.bytes*F, up.bytes*F+dn.bytes*D);
                    else
                        select_batch<512><<<1,512,0,transfer>>>(z.cache,ids,dest,miss,epoch,stats,lanes*K,step,offload,cpu_cap,queue,
                            grouped_queue ? exp_groups : nullptr, up.bytes*F, up.bytes*F+dn.bytes*D);
                    const int a=up.bytes*F, c=dn.bytes*D;
                    if (do_hits_first) {
                        bind_split_slots<<<1,128,0,transfer>>>(z.cache, a, c, lanes*K, dest, miss, slots, slots_hit, slots_miss);
                        CU(cudaEventRecord(select_done, transfer));
                    }
                    if(offload) {
                        // Publish up to cpu_cap cold unique pairs on a third stream.
                        split_many<<<1,256,0,transfer>>>(ids,dest,lanes*K,cpu_cap,T(2),cpu.device,stats+2);
                        CU(cudaEventRecord(cpu_ready,transfer));
                        CU(cudaStreamWaitEvent(cpu_stream,cpu_ready,0));
                        if (!cpu_gpu_act) {
                            auto &fw = cpu.fused_jobs[i];
                            fw = {&cpu, host_expert.at(prefix+"ffn_up_exps.weight"),
                                  host_expert.at(prefix+"ffn_down_exps.weight"),
                                  up.type, dn.type, cpu_cap};
                            CU(cudaLaunchHostFunc(cpu_stream, CpuExperts::call_fused, &fw));
                        } else {
                            auto &jobs=cpu.jobs[i];
                            jobs[0]={&cpu,host_expert.at(prefix+"ffn_up_exps.weight"),D,F,up.type,cpu_cap};
                            jobs[1]={&cpu,host_expert.at(prefix+"ffn_down_exps.weight"),F,D,dn.type,cpu_cap};
                            CU(cudaLaunchHostFunc(cpu_stream,CpuExperts::call,&jobs[0]));
                            act_many<<<dim3(F/256,cpu_cap),256,0,cpu_stream>>>(cpu.device);
                            CU(cudaLaunchHostFunc(cpu_stream,CpuExperts::call,&jobs[1]));
                        }
                        CU(cudaEventRecord(cpu_done,cpu_stream));
                    }
                    if (up.file_backed) {
                        const int count=lanes*K;
                        auto &s=stages[i][lanes-1];
                        s={up.p,dn.p,size_t(a),size_t(c),stage_ids,stage_miss,count,stage_host,&io};
                        CU(cudaMemcpyAsync(stage_ids,ids,count*sizeof(int),cudaMemcpyDeviceToHost,transfer));
                        CU(cudaMemcpyAsync(stage_miss,miss,count*sizeof(int),cudaMemcpyDeviceToHost,transfer));
                        CU(cudaLaunchHostFunc(transfer,gather_experts,&s));
                        fetch<<<grid(8,K),256,0,transfer>>>(z.cache,stage_device,stage_device+count*a,
                                                           a,c,ids,dest,miss,slots,true);
                    } else if (queue && split_projection && (a%16==0) && (c%16==0)) {
                        split_queue=true;
                        fetch_projection<false><<<fetch_ctas,128,0,transfer>>>(z.cache,up.p,a,a+c,a,ids,dest,queue,slots,lanes*K);
                        CU(cudaEventRecord(select_done,transfer));
                        fetch_projection<true><<<fetch_ctas,128,0,transfer>>>(z.cache,dn.p,c,a+c,a,ids,dest,queue,slots,lanes*K);
                    } else if (queue) {
                        fetch_queue<<<fetch_ctas,128,0,transfer>>>(z.cache,up.p,dn.p,a,c,ids,dest,queue,slots,lanes*K);
                    } else {
                        fetch<<<grid(8,K),256,0,transfer>>>(z.cache,up.p,dn.p,a,c,ids,dest,miss,slots);
                    }
                    CU(cudaEventRecord(experts_ready, transfer));
                }
                if(!offload) mm("ffn_latent_down", T(0), T(2));
                // Disjoint scratch: attention uses planes 0..11. The expert
                // input in plane 2 is read-only until we rejoin below.
                early=split_queue && lanes<=routed_width && model.count(prefix+"ffn_norm.weight");
                if(early){
                    static_assert(K*(F+D)<=P);
                    CU(cudaEventRecord(shadow_ready,stream));
                    CU(cudaStreamWaitEvent(routed_stream,shadow_ready,0));
                    auto saved=quantbuf;
                    quantbuf=quantbuf_up;
                    float *hidden=T(12);
                    last=nullptr;
                    if(uses_act(up)){
                        quant<<<grid(D/256),256,0,routed_stream>>>(T(2),quantbuf,D);
                        last=T(2);
                    }
                    CU(cudaStreamWaitEvent(routed_stream,select_done,0));
                    bool fused=use_fusion(i,head,up,dn);
                    if(fused){
                        if(lanes==1)build_exp_groups<<<1,128,0,routed_stream>>>(slots,1,exp_groups);
                        launch_fused_up(up,T(2),quantbuf,hidden,uses_act(dn)?fused_q:nullptr,
                                        exp_groups,lanes,xxs_grid,routed_stream);
                        if(uses_act(dn))quantbuf=fused_q;
                        last=hidden;
                    } else mm("ffn_up_exps",T(2),hidden,1,0,routed_stream);
                    if(!fused && uses_act(dn)){
                        act_quant<<<grid(K*F/256),256,0,routed_stream>>>(hidden,quantbuf);
                        last=hidden;
                    }else if(!fused){
                        act<<<grid(K*F/256),256,0,routed_stream>>>(hidden);
                    }
                    CU(cudaStreamWaitEvent(routed_stream,experts_ready,0));
                    mm("ffn_down_exps",hidden,hidden+K*F,2,0,routed_stream);
                    CU(cudaEventRecord(routed_done,routed_stream));
                    quantbuf=saved;
                    last=nullptr;
                }
            }
            last = nullptr;
            if (z.state) {
                bool need_q = uses_act(wt("attn_q.weight")) || uses_act(wt("attn_k.weight")) ||
                              uses_act(wt("attn_v.weight")) || uses_act(wt("attn_gate.weight")) ||
                              uses_act(wt("ssm_alpha.weight")) || uses_act(wt("ssm_beta.weight"));
                read("hc_attn_read", "attn_norm", T(3), P, need_q);
                CU(cudaEventRecord(aux_fork, stream));
                CU(cudaStreamWaitEvent(aux, aux_fork, 0));
                mm("attn_q", T(3), T(4), 0, 0, stream);
                mm("attn_v", T(3), T(4) + 12288, 0, 0, stream);
                mm("ssm_alpha", T(3), T(6), 0, 0, aux);
                mm("ssm_beta", T(3), T(7), 0, 0, aux);
                mm("attn_k", T(3), T(4) + 3072, 0, 0, aux);
                mm("attn_gate", T(3), T(5), 0, 0, aux);
                CU(cudaEventRecord(aux_join, aux));
                CU(cudaStreamWaitEvent(stream, aux_join, 0));
                last = need_q ? T(3) : nullptr;
                // Fused conv + L2 + DeltaNet keeps hist, q/k norms, and state in registers.
                if (lanes == 1) {
                    conv_l2<<<132, 128, 0, stream>>>(T(4), z.hist, f("ssm_conv1d.weight"), verify ? z.branch : z.hist);
                    gdp<<<dim3(8, 24), 256, 0, stream>>>(z.state, T(4), T(6), T(7),
                        f("ssm_a.weight"), f("ssm_dt.bias"), T(8), verify ? z.branch + HIST : z.state);
                } else {
                    if (lanes == 2) conv_l2_batch<2><<<132, 128, 0, stream>>>(T(4), z.hist, f("ssm_conv1d.weight"), z.branch, verify);
                    else if (lanes == 3) conv_l2_batch<3><<<132, 128, 0, stream>>>(T(4), z.hist, f("ssm_conv1d.weight"), z.branch, verify);
                    else if (lanes == 4) conv_l2_batch<4><<<132, 128, 0, stream>>>(T(4), z.hist, f("ssm_conv1d.weight"), z.branch, verify);
                    else if (lanes == 5) conv_l2_batch<5><<<132, 128, 0, stream>>>(T(4), z.hist, f("ssm_conv1d.weight"), z.branch, verify);
                    else if (lanes == 6) conv_l2_batch<6><<<132, 128, 0, stream>>>(T(4), z.hist, f("ssm_conv1d.weight"), z.branch, verify);
                    else if (lanes == 7) conv_l2_batch<7><<<132, 128, 0, stream>>>(T(4), z.hist, f("ssm_conv1d.weight"), z.branch, verify);
                    else if (lanes == 8) conv_l2_batch<8><<<132, 128, 0, stream>>>(T(4), z.hist, f("ssm_conv1d.weight"), z.branch, verify);
                    else {
                        for (int t0 = 0; t0 < lanes; t0 += 8) {
                            int cur = min(8, lanes - t0);
                            if (cur == 8) conv_l2_batch<8><<<132, 128, 0, stream>>>(T(4) + t0 * P, z.hist, f("ssm_conv1d.weight"), z.branch, false);
                            else if (cur == 4) conv_l2_batch<4><<<132, 128, 0, stream>>>(T(4) + t0 * P, z.hist, f("ssm_conv1d.weight"), z.branch, false);
                            else conv_l2_batch<1><<<132, 128, 0, stream>>>(T(4) + t0 * P, z.hist, f("ssm_conv1d.weight"), z.branch, false);
                        }
                    }
                    if (lanes == 2) gdp_batch<2><<<dim3(8, 24), 256, 0, stream>>>(z.state, T(4), T(6), T(7), f("ssm_a.weight"), f("ssm_dt.bias"), T(8), z.branch, verify);
                    else if (lanes == 3) gdp_batch<3><<<dim3(8, 24), 256, 0, stream>>>(z.state, T(4), T(6), T(7), f("ssm_a.weight"), f("ssm_dt.bias"), T(8), z.branch, verify);
                    else if (lanes == 4) gdp_batch<4><<<dim3(8, 24), 256, 0, stream>>>(z.state, T(4), T(6), T(7), f("ssm_a.weight"), f("ssm_dt.bias"), T(8), z.branch, verify);
                    else if (lanes == 5) gdp_batch<5><<<dim3(8, 24), 256, 0, stream>>>(z.state, T(4), T(6), T(7), f("ssm_a.weight"), f("ssm_dt.bias"), T(8), z.branch, verify);
                    else if (lanes == 6) gdp_batch<6><<<dim3(8, 24), 256, 0, stream>>>(z.state, T(4), T(6), T(7), f("ssm_a.weight"), f("ssm_dt.bias"), T(8), z.branch, verify);
                    else if (lanes == 7) gdp_batch<7><<<dim3(8, 24), 256, 0, stream>>>(z.state, T(4), T(6), T(7), f("ssm_a.weight"), f("ssm_dt.bias"), T(8), z.branch, verify);
                    else if (lanes == 8) gdp_batch<8><<<dim3(8, 24), 256, 0, stream>>>(z.state, T(4), T(6), T(7), f("ssm_a.weight"), f("ssm_dt.bias"), T(8), z.branch, verify);
                    else {
                        for (int t0 = 0; t0 < lanes; t0 += 8) {
                            int cur = min(8, lanes - t0);
                            if (cur == 8) gdp_batch<8><<<dim3(8, 24), 256, 0, stream>>>(z.state, T(4) + t0 * P, T(6) + t0 * P, T(7) + t0 * P, f("ssm_a.weight"), f("ssm_dt.bias"), T(8) + t0 * P, z.branch, false);
                            else if (cur == 4) gdp_batch<4><<<dim3(8, 24), 256, 0, stream>>>(z.state, T(4) + t0 * P, T(6) + t0 * P, T(7) + t0 * P, f("ssm_a.weight"), f("ssm_dt.bias"), T(8) + t0 * P, z.branch, false);
                            else gdp_batch<1><<<dim3(8, 24), 256, 0, stream>>>(z.state, T(4) + t0 * P, T(6) + t0 * P, T(7) + t0 * P, f("ssm_a.weight"), f("ssm_dt.bias"), T(8) + t0 * P, z.branch, false);
                        }
                    }
                }
                gated<<<grid(24), 64, 0, stream>>>(T(8), T(5), f("ssm_norm.weight"));
            } else {
                bool need_q = uses_act(wt("attn_q.weight")) || uses_act(wt("attn_k.weight")) ||
                              uses_act(wt("attn_v.weight")) || uses_act(wt("indexer.attn_k.weight"));
                read("hc_attn_read", "attn_norm", T(3), P, need_q);
                CU(cudaEventRecord(aux_fork, stream));
                CU(cudaStreamWaitEvent(aux, aux_fork, 0));
                mm("attn_q", T(3), T(4), 0, 0, stream);
                mm("attn_k", T(3), T(5), 0, 0, aux);
                mm("attn_v", T(3), T(6), 0, 0, aux);
                mm("indexer.attn_k", T(3), T(7), 0, 0, aux);
                CU(cudaEventRecord(aux_join, aux));
                CU(cudaStreamWaitEvent(stream, aux_join, 0));
                last = need_q ? T(3) : nullptr;
                norm<<<grid(1), 128, 0, stream>>>(T(7), nullptr, f("indexer.k_norm.weight"), T(9), 128, 1e-6f,
                                            f("indexer.k_norm.bias"));
                if (kv_q4 && z.kv_q4)
                    append_q4<<<grid(1), 256, 0, stream>>>(z.kv_q4, T(5), T(6), T(9), step);
                else if (kv_q8 && z.kv_q8)
                    append_q8<<<grid(1), 256, 0, stream>>>(z.kv_q8, T(5), T(6), T(9), step);
                else
                    append<<<grid(1), 256, 0, stream>>>(z.kv, T(5), T(6), T(9), step);
                if (longctx) {
                    norm<<<grid(1), 256, 0, stream>>>(T(3), nullptr, f("indexer.q_norm.weight"), T(9), E, 1e-6f,
                                                f("indexer.q_norm.bias"));
                    mm("indexer.attn_q_b", T(9), T(10));
                    mm("indexer.proj", T(3), T(11));
                    if (kv_q4 && z.kv_q4)
                        score_q4<<<grid(256), 256, 0, stream>>>(z.kv_q4, T(10), T(11), scorebuf, step, ctx);
                    else if (kv_q8 && z.kv_q8)
                        score_q8<<<grid(256), 256, 0, stream>>>(z.kv_q8, T(10), T(11), scorebuf, step, ctx);
                    else
                        score<<<grid(256), 256, 0, stream>>>(z.kv, T(10), T(11), scorebuf, step, ctx);
                    shortlist<<<grid(1), 1024, 0, stream>>>(scorebuf, idx, step, ctx);
                }
                if (kv_q4 && z.kv_q4)
                    attend_q4<<<grid(16), 256, 0, stream>>>(z.kv_q4, T(4), T(8), longctx ? idx : nullptr, step);
                else if (kv_q8 && z.kv_q8)
                    attend_q8<<<grid(16), 256, 0, stream>>>(z.kv_q8, T(4), T(8), longctx ? idx : nullptr, step);
                else
                    attend<<<grid(16), 256, 0, stream>>>(z.kv, T(4), T(8), longctx ? idx : nullptr, step);
            }
            mm("attn_output", T(8), T(9));
            write("hc_attn", T(9));
            // Lookahead shadow router for next MoE layer (L+1) overlaps prefetch with layer L FFN.
            if (use_lookahead && shadow_buf && lanes <= 8 && i + 1 < 40 && l[i + 1].cache.count > 0 && l[i + 1].cache.count < 512) {
                string np = "blk." + to_string(i + 1) + ".";
                W nup = model.at(np + "ffn_up_exps.weight"), ndn = model.at(np + "ffn_down_exps.weight");
                if (!nup.file_backed) {
                    string saved_p = prefix;
                    const float *saved_last = last;
                    Act *saved_q = quantbuf;
                    prefix = np;
                    quantbuf = shadow_q;
                    last = nullptr;
                    int sb = (i & 1) * 8 * K;
                    int ssb = (i & 1) * 16 * K;
                    bool nq = uses_act(wt("ffn_gate_inp.weight"));
                    read("hc_moe_read", "ffn_pre_exp_norm", shadow_norm, P, nq);
                    mm("ffn_gate_inp", shadow_norm, shadow_buf, 0, 0, stream);
                    route<<<grid(1), 32, 0, stream>>>(shadow_buf, f("exp_probs_b.bias"), shadow_ids + sb, shadow_weights);
                    CU(cudaEventRecord(shadow_ready, stream));
                    CU(cudaStreamWaitEvent(transfer, shadow_ready, 0));
                    if (l[i + 1].cache.count <= 128)
                        prefetch_select_batch<128><<<1, 128, 0, transfer>>>(l[i + 1].cache, shadow_ids + sb, shadow_dest + sb, shadow_miss + sb, epoch, lanes * K, step);
                    else
                        prefetch_select_batch<512><<<1, 512, 0, transfer>>>(l[i + 1].cache, shadow_ids + sb, shadow_dest + sb, shadow_miss + sb, epoch, lanes * K, step);
                    fetch<<<grid(8, K), 256, 0, transfer>>>(l[i + 1].cache, nup.p, ndn.p, int(nup.bytes * F), int(ndn.bytes * D), shadow_ids + sb, shadow_dest + sb, shadow_miss + sb, shadow_slots + ssb);
                    prefix = saved_p;
                    last = saved_last;
                    quantbuf = saved_q;
                }
            }
            if (model.count(prefix + "ffn_norm.weight")) {
                string tag = moe ? "_shexp" : "";
                bool overlap_shexp = moe && !uses_act(wt("ffn_up_shexp.weight")) && !uses_act(wt("ffn_down_shexp.weight"));
                bool q_ffn_up = !overlap_shexp && uses_act(wt("ffn_up" + tag + ".weight"));
                read("hc_ffn_read", "ffn_norm", T(3), P, q_ffn_up);
                if (overlap_shexp) {
                    CU(cudaEventRecord(aux_fork, stream));
                    CU(cudaStreamWaitEvent(aux, aux_fork, 0));
                    mm("ffn_up_shexp", T(3), T(4), 0, 0, aux);
                    act<<<grid(wt("ffn_up_shexp.weight").m / 256), 256, 0, aux>>>(T(4));
                    mm("ffn_down_shexp", T(4), T(5), 0, 0, aux);
                    CU(cudaEventRecord(aux_join, aux));
                    last = nullptr;
                } else {
                    mm("ffn_up" + tag, T(3), T(4));
                    bool q_ffn_dn = uses_act(wt("ffn_down" + tag + ".weight"));
                    int nact = wt("ffn_up" + tag + ".weight").m / 256;
                    if (q_ffn_dn) {
                        act_quant<<<grid(nact), 256, 0, stream>>>(T(4), quantbuf);
                        last = T(4);
                    } else {
                        act<<<grid(nact), 256, 0, stream>>>(T(4));
                    }
                    mm("ffn_down" + tag, T(4), T(5));
                }
                if (moe) {
                    if (early) {
                        if(join_times) measure_join<<<1,1,0,stream>>>(join_times+i,false);
                        CU(cudaStreamWaitEvent(stream,routed_done,0));
                        if(join_times) measure_join<<<1,1,0,stream>>>(join_times+i,true);
                    } else if (lanes <= 8) {
                        if (do_hits_first) {
                            W up = wt("ffn_up_exps.weight"), dn = wt("ffn_down_exps.weight");
                            bool up_act = uses_act(up), dn_act = uses_act(dn);
                            if (up_act) quant<<<grid((D + 255) / 256), 256, 0, stream>>>(T(2), quantbuf_up, D);
                            // Phase 1: execute cached hit experts immediately while PCIe fetch + CPU VNNI run.
                            CU(cudaStreamWaitEvent(stream, select_done, 0));
                            build_exp_groups_filtered<<<1, 128, 0, stream>>>(slots_hit, lanes, exp_groups);
                            if(use_fusion(i,head,up,dn)){
                                launch_fused_up(up,T(2),quantbuf_up,T(6),dn_act?quantbuf:nullptr,
                                                exp_groups,lanes,xxs_grid,stream);
                            }else{
                                run_moe_grouped_proj(up, T(2), quantbuf_up, T(6), 0, exp_groups, stream);
                                if (dn_act) act_quant_groups<<<dim3(160, lanes * K), 256, 0, stream>>>(T(6), quantbuf, exp_groups);
                                else act_groups<<<dim3(160, lanes * K), 256, 0, stream>>>(T(6), exp_groups);
                            }
                            run_moe_grouped_proj(dn, T(6), quantbuf, T(7), 1, exp_groups, stream);
                            // Phase 2: wait for PCIe cold fetches, then execute miss experts.
                            CU(cudaStreamWaitEvent(stream, experts_ready, 0));
                            build_exp_groups_filtered<<<1, 128, 0, stream>>>(slots_miss, lanes, exp_groups_miss);
                            if(use_fusion(i,head,up,dn)){
                                launch_fused_up(up,T(2),quantbuf_up,T(6),dn_act?quantbuf:nullptr,
                                                exp_groups_miss,lanes,xxs_grid,stream);
                            }else{
                                run_moe_grouped_proj(up, T(2), quantbuf_up, T(6), 0, exp_groups_miss, stream);
                                if (dn_act) act_quant_groups<<<dim3(160, lanes * K), 256, 0, stream>>>(T(6), quantbuf, exp_groups_miss);
                                else act_groups<<<dim3(160, lanes * K), 256, 0, stream>>>(T(6), exp_groups_miss);
                            }
                            run_moe_grouped_proj(dn, T(6), quantbuf, T(7), 1, exp_groups_miss, stream);
                            last = nullptr;
                        } else {
                            CU(cudaStreamWaitEvent(stream, split_queue ? select_done : experts_ready, 0));
                            W up=wt("ffn_up_exps.weight"),dn=wt("ffn_down_exps.weight");
                            bool fused=use_fusion(i,head,up,dn);
                            if((lanes>1 || fused) && !grouped_queue)
                                build_exp_groups<<<1,128,0,stream>>>(slots, lanes, exp_groups);
                            if(fused){
                                if(uses_act(up)) quant<<<grid(D/256),256,0,stream>>>(T(2),quantbuf_up,D);
                                launch_fused_up(up,T(2),quantbuf_up,T(6),uses_act(dn)?quantbuf:nullptr,
                                                exp_groups,lanes,xxs_grid,stream);
                                last=T(6);
                            }else{
                                mm("ffn_up_exps", T(2), T(6), 1);
                                if (uses_act(dn)) {
                                    act_quant<<<grid(K*F/256),256,0,stream>>>(T(6), quantbuf);
                                    last = T(6);
                                } else act<<<grid(K*F/256),256,0,stream>>>(T(6));
                            }
                            if(split_queue) CU(cudaStreamWaitEvent(stream, experts_ready, 0));
                            mm("ffn_down_exps", T(6), T(7), 2);
                        }
                        if(offload) {
                            int cpu_cap = cpu_cap_for(lanes);
                            CU(cudaStreamWaitEvent(stream,cpu_done,0));
                            join_many<<<dim3(D/256,cpu_cap),256,0,stream>>>(cpu.device,T(7));
                        }
                    } else {
                        // Wide prefill (16/32 rows): sub-chunk MoE cache select/fetch/compute in width_max slices
                        // so dense/attention/SSM/shexp/latent weights stay fused at 16/32-row reuse!
                        W up=wt("ffn_up_exps.weight"), dn=wt("ffn_down_exps.weight");
                        const int a=up.bytes*F, c=dn.bytes*D;
                        const int moe_chunk = min(8, width_max);
                        int saved_lanes = lanes;
                        int *saved_ids=ids, *saved_dest=dest, *saved_miss=miss, *saved_step=step;
                        const byte_t **saved_slots=slots;
                        Act *saved_q=quantbuf;
                        bool dn_act = uses_act(dn);
                        for (int t0 = 0; t0 < saved_lanes; t0 += moe_chunk) {
                            int cur = min(moe_chunk, saved_lanes - t0);
                            lanes = cur;
                            ids = saved_ids + t0 * K;
                            dest = saved_dest + t0 * K;
                            miss = saved_miss + t0 * K;
                            step = saved_step + t0;
                            slots = saved_slots + t0 * 2 * K;
                            quantbuf = saved_q + t0 * 2048;
                            CU(cudaEventRecord(route_ready, stream));
                            CU(cudaStreamWaitEvent(transfer, route_ready, 0));
                            // Attention writes all rows before these MoE slices run. Retire
                            // KV loans for the entire graph, even in its first slice.
                            const int *last_slice = saved_step + saved_lanes - cur;
                            if(z.cache.count<=128)
                                select_batch<128><<<1,128,0,transfer>>>(z.cache,ids,dest,miss,epoch,stats,cur*K,last_slice,false,0);
                            else
                                select_batch<512><<<1,512,0,transfer>>>(z.cache,ids,dest,miss,epoch,stats,cur*K,last_slice,false,0);
                            if (up.file_backed) {
                                int count = cur * K;
                                auto &st_s = stages[i][cur - 1];
                                st_s = {up.p, dn.p, size_t(a), size_t(c), stage_ids, stage_miss, count, stage_host, &io};
                                CU(cudaMemcpyAsync(stage_ids, ids, count * sizeof(int), cudaMemcpyDeviceToHost, transfer));
                                CU(cudaMemcpyAsync(stage_miss, miss, count * sizeof(int), cudaMemcpyDeviceToHost, transfer));
                                CU(cudaLaunchHostFunc(transfer, gather_experts, &st_s));
                                fetch<<<dim3(8, K, cur), 256, 0, transfer>>>(z.cache, stage_device, stage_device + count * a,
                                                                             a, c, ids, dest, miss, slots, true);
                            } else {
                                fetch<<<dim3(8, K, cur), 256, 0, transfer>>>(z.cache, up.p, dn.p, a, c, ids, dest, miss, slots);
                            }
                            CU(cudaEventRecord(experts_ready, transfer));
                            CU(cudaStreamWaitEvent(stream, experts_ready, 0));
                            if (cur > 1)
                                build_exp_groups<<<1, 128, 0, stream>>>(slots, cur, exp_groups);
                            float *x_lat = tmp + 2 * P * saved_lanes + t0 * P;
                            float *y_up = tmp + 6 * P * saved_lanes + t0 * P;
                            float *y_dn = tmp + 7 * P * saved_lanes + t0 * P;
                            last = nullptr;
                            mm("ffn_up_exps", x_lat, y_up, 1);
                            if (dn_act) {
                                act_quant<<<dim3(160, 1, cur), 256, 0, stream>>>(y_up, quantbuf);
                                last = y_up;
                            } else {
                                act<<<dim3(160, 1, cur), 256, 0, stream>>>(y_up);
                            }
                            mm("ffn_down_exps", y_up, y_dn, 2);
                        }
                        lanes = saved_lanes;
                        ids=saved_ids; dest=saved_dest; miss=saved_miss; step=saved_step;
                        slots=saved_slots; quantbuf=saved_q;
                        last = nullptr;
                    }
                    bool q_lat_up = uses_act(wt("ffn_latent_up.weight"));
                    reduce_norm_quant<<<dim3(1, 1, lanes), 256, 0, stream>>>(
                        early ? T(12)+K*F : T(7), weights, f("ffn_routed_norm.weight"), T(9), q_lat_up ? quantbuf : nullptr);
                    last = q_lat_up ? T(9) : nullptr;
                    mm("ffn_latent_up", T(9), T(10));
                }
                if (overlap_shexp)
                    CU(cudaStreamWaitEvent(stream, aux_join, 0));
                write("hc_ffn", T(5), moe ? T(10) : nullptr);
            }
            if (draft && (i == 0 || i == 10 || i == 19 || i == 29 || i == 39)) {
                prefix = "";
                read("hc_head_read", "output_norm", taps + E * ((i + 1) / 10), 5*E);
            }
        }
        if (draft && !verify) inject_prefix(lanes);
        last = nullptr;
        if (head) {
            prefix = "";
            read("hc_head_read", "output_norm", T(0));
            if (dmtp.active)
                dmtp_copy_rows_e<<<dim3(12, lanes), 256, 0, stream>>>(T(0), P, dmtp_h_buf, lanes);
            mm("output", T(0), T(1));
            if(draft) {
                if (wt("output.weight").tiled && !getenv("WIZZA_NEMO_SCATTER_DRAFT"))
                    shortlist_draft_tiles<<<grid(EXTRA/256),256,0,stream>>>(T(1),draft_map);
                else shortlist_draft<<<grid(EXTRA/32),256,0,stream>>>(T(1),draft_map);
            }
            top<<<grid(1024), 256, 0, stream>>>(T(1), answer, T(6), V);
            top<<<grid(1), 1024, 0, stream>>>(T(6), answer + 1024, nullptr, 1024);
        } else if (dmtp.active) {
            prefix = "";
            read("hc_head_read", "output_norm", dmtp_h_buf, E);
        }
    }
    bool ensure_stream_pf() {
        if (pf.ready) return true;
        if (pf.failed || stream_pf_max < 64) return false;
        CU(cudaStreamSynchronize(stream));
        CU(cudaStreamSynchronize(transfer));
        size_t free_b = 0, total_b = 0;
        CU(cudaMemGetInfo(&free_b, &total_b));
        int t_try = stream_pf_max;
        int bc_try = min(t_try, 2048);
        auto need_bytes = [&](int tc, int bc) -> size_t {
            int sc = min(tc, 256);
            int nch = (sc + GDN_CH_TOK - 1) / GDN_CH_TOK;
            size_t b = 0;
            b += size_t(tc) * 3 * E * 4;              // st
            b += size_t(tc) * D * 4;                  // lat
            b += size_t(tc) * (D / 32) * sizeof(Act); // lat_q
            b += size_t(tc) * K * D * 4;              // dn_out
            b += size_t(tc) * E * 4;                  // lat_up
            b += size_t(sc) * C * 4;                  // qkv (capped at S_CHUNK=256)
            b += size_t(sc) * (24 + 72 + 1536 + 1536) * 4; // alpha, beta, gate, ssm_out
            b += size_t(nch) * GDN_H * GDN_M * 4;     // gcum
            b += size_t(nch) * GDN_H * GDN_M * GDN_M * 4 * 2; // A_gram, P_gram
            if (draft) b += size_t(tc) * 5 * E * 4;   // taps (full T_cap for draft prefix KV)
            b += size_t(tc) * E * 4;                  // x_cmp
            b += max(size_t(tc) * (E / 32), size_t(sc) * (4096 / 32)) * sizeof(Act); // x_act
            b += max(size_t(tc) * 512, size_t(sc) * 4096) * 4; // y_cmp
            b += size_t(bc) * F * 4;                  // up_h (super-chunk up to 2048)
            b += size_t(bc) * (F / 32) * sizeof(Act); // act_f
            b += size_t(bc) * D * 4;                  // dn_batch
            b += (4ull << 20);                        // index / misc
            return b;
        };
        while (bc_try > 512 && free_b < need_bytes(t_try, bc_try) + (192ull << 20)) bc_try /= 2;
        while (t_try >= 128 && free_b < need_bytes(t_try, min(t_try, bc_try)) + (192ull << 20)) t_try /= 2;
        bc_try = min(t_try, bc_try);
        if (free_b < need_bytes(t_try, bc_try) + (160ull << 20)) {
            pf.failed = true;
            stream_pf_max = 0;
            fprintf(stderr, "[nemo-native] stream prefill disabled (free VRAM %zu MiB)\n", free_b >> 20);
            return false;
        }
        try {
            int tc = t_try, sc = min(tc, 256), bc = bc_try, nch = (sc + GDN_CH_TOK - 1) / GDN_CH_TOK;
            pf.t_cap = tc; pf.s_cap = sc; pf.batch_cap = bc;
            pf.st = alloc<float>(size_t(tc) * 3 * E);
            pf.lat = alloc<float>(size_t(tc) * D);
            pf.lat_q = alloc<Act>(size_t(tc) * (D / 32));
            pf.dn_out = alloc<float>(size_t(tc) * K * D);
            pf.lat_up = alloc<float>(size_t(tc) * E);
            pf.qkv = alloc<float>(size_t(sc) * C);
            pf.alpha = alloc<float>(size_t(sc) * 24);
            pf.beta = alloc<float>(size_t(sc) * 72);
            pf.gate = alloc<float>(size_t(sc) * 1536);
            pf.ssm_out = alloc<float>(size_t(sc) * 1536);
            pf.gcum = alloc<float>(size_t(nch) * GDN_H * GDN_M);
            pf.A_gram = alloc<float>(size_t(nch) * GDN_H * GDN_M * GDN_M);
            pf.P_gram = alloc<float>(size_t(nch) * GDN_H * GDN_M * GDN_M);
            if (draft) pf.taps = alloc<float>(size_t(tc) * 5 * E);
            pf.x_cmp = alloc<float>(size_t(tc) * E);
            pf.x_act = alloc<Act>(max(size_t(tc) * (E / 32), size_t(sc) * (4096 / 32)));
            pf.y_cmp = alloc<float>(max(size_t(tc) * 512, size_t(sc) * 4096));
            pf.up_h = alloc<float>(size_t(bc) * F);
            pf.act_f = alloc<Act>(size_t(bc) * (F / 32));
            pf.dn_batch = alloc<float>(size_t(bc) * D);
            pf.in_ids = alloc<int>(tc);
            pf.ids = alloc<int>(tc * K);
            pf.weights = alloc<float>(tc * K);
            pf.bucket_cnt = alloc<int>(512);
            pf.bucket_off = alloc<int>(512);
            pf.pair_tok = alloc<int>(tc * K);
            pf.pair_k = alloc<int>(tc * K);
            pf.exp_ptr = alloc<const byte_t *>(512);
            for (int k = 0; k < 2; ++k) {
                pf.b_off[k] = alloc<int>(512);
                pf.b_cnt[k] = alloc<int>(512);
                pf.b_bid[k] = alloc<int>(512);
                pf.b_pair_tok[k] = alloc<int>(bc);
                pf.b_orig[k] = alloc<int>(bc);
                pf.b_ptrs[k] = alloc<const byte_t *>(512);
            }
            pf.cpu_tok = alloc<int>(bc);
            pf.cpu_k = alloc<int>(bc);

            pin(pf.h_bcnt, 512);
            pin(pf.h_boff, 512);
            pin(pf.h_ptok, tc * K);
            pin(pf.h_pk, tc * K);
            pin(pf.h_eptr, 512);
            for (int k = 0; k < 2; ++k) {
                pin(pf.h_boff_out[k], 512);
                pin(pf.h_bcnt_out[k], 512);
                pin(pf.h_bbid[k], 512);
                pin(pf.h_bptok[k], bc);
                pin(pf.h_borig[k], bc);
                pin(pf.h_bptrs[k], 512);
            }
            pin(pf.h_cpu_tok, 64);
            pin(pf.h_cpu_k, 64);
            pin(pf.h_lat, size_t(tc) * D);
            pin(pf.h_cpu_x, size_t(64) * D);
            pin(pf.h_cpu_y, size_t(64) * D);
            for (int k = 0; k < 2; ++k) {
                CU(cudaEventCreateWithFlags(&pf.dma_ready[k], cudaEventDisableTiming));
                CU(cudaEventCreateWithFlags(&pf.dma_done[k], cudaEventDisableTiming));
                CU(cudaEventCreateWithFlags(&pf.meta_done[k], cudaEventDisableTiming));
            }
            pf.ready = true;
            stream_pf_max = tc;
            fprintf(stderr, "[nemo-native] stream prefill allocated T=%d (S=%d, B=%d, %.1f MiB)\n",
                    tc, sc, bc, double(need_bytes(tc, bc)) / (1024.0 * 1024.0));
            return true;
        } catch (const exception &e) {
            fprintf(stderr, "[nemo-native] stream prefill alloc failed (%s), using nc_batch fallback\n", e.what());
            pf.failed = true;
            stream_pf_max = 0;
            return false;
        }
    }

    int prefill_stream(const int *input_ids, int n) {
        if (pending || n < 16 || n > ctx - pos || (pos < 2048 && pos + n > 2048))
            throw runtime_error("invalid stream prefill request");
        if (!ensure_stream_pf()) return -1;
        for (int t = 0; t < n; ++t)
            if (input_ids[t] < 0 || input_ids[t] >= V) throw runtime_error("invalid token");

        // The lazy allocator may have downshifted after the host queried
        // the limit. Keep the public all-or-error token count and stay on
        // streaming kernels even on a memory-constrained device.
        if(n>pf.t_cap) {
            int done=0;
            while(done<n) {
                int take=min(n-done,pf.t_cap);
                if(n-done>take && n-done-take<16) take-=16;
                if(prefill_stream(input_ids+done,take)!=take) throw runtime_error("incomplete prefill slice");
                done+=take;
            }
            return done;
        }
        CU(cudaStreamSynchronize(stream));
        CU(cudaStreamSynchronize(transfer));
        if (!ensure_kv_for(pos + n)) throw runtime_error("elastic KV growth failed");
        const int saved_lanes = lanes;
        const string saved_prefix = prefix;
        const int slice_max = max(1, min(32, prefill_max));
        const bool is_long = (pos >= 2048);
        vector<int> positions(n);
        for (int t = 0; t < n; ++t) positions[t] = pos + t;
        auto T = [&](int k) { return tmp + k * P * lanes; };

        CU(cudaMemcpyAsync(pf.in_ids, input_ids, n * sizeof(int), cudaMemcpyHostToDevice, stream));
        const bool pf_prof = (getenv("WIZZA_NEMO_PF_PROF") != nullptr && strcmp(getenv("WIZZA_NEMO_PF_PROF"), "0") != 0);
        auto pf_now = [&]() {
            if (pf_prof) CU(cudaStreamSynchronize(stream));
            return std::chrono::steady_clock::now();
        };
        auto pf_ms = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        double t_emb=0, t_route=0, t_sort=0, t_hits=0, t_cold=0, t_latup=0, t_gdn_p=0, t_gdn_s=0, t_gdn_o=0, t_attn=0, t_shexp=0, t_taps=0, t_inj=0;
        long long p_cold_exp=0, p_hit_pairs=0, p_cold_pairs=0;
        double p_cold_mb=0;
        auto tp0 = pf_now();
        // Both streams were drained above. Invalidate before any scratch
        // write, including when restoring snapshots or reusing a prefix.
        for(int i=0;i<40;i++) if(scratch_slots[i]){
            Bank b=l[i].cache;
            int k=scratch_slots[i];
            CU(cudaMemsetAsync(b.keys+b.count-k,0xff,k*sizeof(int),stream));
            CU(cudaMemsetAsync(b.age+b.count-k,0,k*sizeof(int),stream));
        }
        // Embed all n tokens into pf.st.
        prefix = "";
        W tok_w = wt("token_embd.weight");
        for (int t0 = 0; t0 < n; t0 += slice_max) {
            int sn = min(slice_max, n - t0);
            lanes = sn;
            if (tok_w.type == 8) embed<<<grid(12), 256, 0, stream>>>(tok_w, pf.in_ids + t0, st);
            else embed_any<<<grid(12), 256, 0, stream>>>(tok_w, pf.in_ids + t0, st, 3);
            CU(cudaMemcpyAsync(pf.st + size_t(t0) * 3 * E, st, size_t(sn) * 3 * E * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream));
        }
        if (pf_prof) t_emb += pf_ms(tp0, pf_now());

        int total_hits = 0, total_lookups = 0;
        const int n_pairs = n * K;
        // Reusable host batch lists
        struct BatchItem { const byte_t *ptr; int e; int sub_off; int sub_cnt; };
        vector<BatchItem> hit_items;
        vector<int> cold_list;
        vector<CpuExperts::PrefillJob> cpu_jobs;
        hit_items.reserve(1024);
        cold_list.reserve(512);
        cpu_jobs.reserve(64);
        bool used_meta[2] = {false, false};
        int meta_idx = 0;

        for (int i = 0; i < 40; ++i) {
            prefix = "blk." + to_string(i) + ".";
            Layer &z = l[i];
            bool moe = z.cache.count > 0;
            // Per-layer MoE state carried across Phase A (prep) -> Phase B (DMA start) -> Phase C (GDN/DSA overlap) -> Phase D (drain).
            W moe_up{}, moe_dn{};
            bool moe_up_act = false, moe_dn_act = false;
            size_t a_bytes = 0, c_bytes = 0, exp_bytes = 0;
            int perm_slots = 0, n_borrow = 0, b_half = 0, borrow_start = 0;
            int tile_rows = has_tc ? min(32, pf.batch_cap) : pf.batch_cap;
            int cpu_used = 0, promotions = 0;
            int keep_slot[512];
            PfFill fill;
            std::future<void> cpu_fut;
            vector<pair<int, int>> batches_c;
            bool dma_prefired = false;
            auto stage_dma = [&](int bi, int buf_idx) {
                int off_c = batches_c[bi].first, cnt_c = batches_c[bi].second;
                byte_t *base_ptr = z.cache.pool + size_t(borrow_start + buf_idx * b_half) * exp_bytes;
                if (bi >= 2) CU(cudaStreamWaitEvent(transfer, pf.dma_done[buf_idx], 0));
                for (int j = 0; j < cnt_c; ++j) {
                    int e = cold_list[off_c + j];
                    byte_t *dst = keep_slot[e] >= 0
                        ? z.cache.pool + size_t(keep_slot[e]) * exp_bytes
                        : base_ptr + size_t(j) * exp_bytes;
                    if (moe_up.file_backed) {
                        byte_t *hptr = stage_host + size_t(buf_idx * b_half + j) * exp_bytes;
                        memcpy(hptr, moe_up.p + size_t(e) * a_bytes, a_bytes);
                        memcpy(hptr + a_bytes, moe_dn.p + size_t(e) * c_bytes, c_bytes);
                        CU(cudaMemcpyAsync(dst, hptr, exp_bytes, cudaMemcpyHostToDevice, transfer));
                    } else {
                        CU(cudaMemcpyAsync(dst, moe_up.p + size_t(e) * a_bytes, a_bytes, cudaMemcpyHostToDevice, transfer));
                        CU(cudaMemcpyAsync(dst + a_bytes, moe_dn.p + size_t(e) * c_bytes, c_bytes, cudaMemcpyHostToDevice, transfer));
                    }
                }
                CU(cudaEventRecord(pf.dma_ready[buf_idx], transfer));
            };
            if (moe) {
                moe_up = wt("ffn_up_exps.weight");
                moe_dn = wt("ffn_down_exps.weight");
                moe_up_act = uses_act(moe_up);
                moe_dn_act = uses_act(moe_dn);
                a_bytes = size_t(moe_up.bytes) * F;
                c_bytes = size_t(moe_dn.bytes) * D;
                exp_bytes = a_bytes + c_bytes;

                // Phase A: Routing + ffn_latent_down across all n tokens (compact TC on SM80+, DP4A on SM75).
                auto tp_r = pf_now();
                W w_gate = wt("ffn_gate_inp.weight"), w_ld = wt("ffn_latent_down.weight");
                if (can_pf_dense_tc(w_gate, has_tc) && can_pf_dense_tc(w_ld, has_tc)) {
                    bool need_q0 = uses_pf_act(w_gate) || uses_pf_act(w_ld);
                    pf_read_compact<<<dim3(1, 1, n), 256, 0, stream>>>(
                        pf.st, f("hc_moe_read.weight"), f("ffn_pre_exp_norm.weight"),
                        pf.x_cmp, need_q0 ? pf.x_act : nullptr, n, E);
                    launch_pf_dense(w_gate, pf.x_cmp, pf.x_act, n, pf.y_cmp, E, 512, has_tc, stream);
                    pf_route_compact<<<dim3(1, 1, n), 32, 0, stream>>>(
                        pf.y_cmp, f("exp_probs_b.bias"), pf.ids, pf.weights, n);
                    launch_pf_dense(w_ld, pf.x_cmp, pf.x_act, n, pf.lat, E, D, has_tc, stream);
                } else {
                    for (int t0 = 0; t0 < n; t0 += slice_max) {
                        int sn = min(slice_max, n - t0);
                        lanes = sn; last = nullptr;
                        CU(cudaMemcpyAsync(st, pf.st + size_t(t0) * 3 * E, size_t(sn) * 3 * E * sizeof(float),
                                           cudaMemcpyDeviceToDevice, stream));
                        bool need_q0 = uses_act(w_gate) || uses_act(w_ld);
                        read("hc_moe_read", "ffn_pre_exp_norm", T(0), P, need_q0);
                        mm("ffn_gate_inp", T(0), T(1), 0, 0, stream);
                        route<<<grid(1), 32, 0, stream>>>(T(1), f("exp_probs_b.bias"), pf.ids + t0 * K, pf.weights + t0 * K);
                        mm("ffn_latent_down", T(0), T(2));
                        pf_pack_compact<<<(sn * D + 255) / 256, 256, 0, stream>>>(T(2), pf.lat + size_t(t0) * D, P, D, sn, D);
                    }
                }
                if (moe_up_act) {
                    int total_g = n * (D / 32);
                    pf_quant_compact<<<(total_g + 7) / 8, 256, 0, stream>>>(pf.lat, pf.lat_q, n, D);
                }
                if (pf_prof) t_route += pf_ms(tp_r, pf_now());
                auto tp_s = pf_now();

                // Borrow last <=64 fixed cache slots for super-chunk double-buffered cold DMA (never touches spare KV tails or unmapped VMM).
                perm_slots = elastic_pool ? pool_layer_live[i] : (z.cache.spare ? z.cache.fixed : z.cache.count);
                n_borrow = (z.cache.count < 512) ? min(64, max(0, perm_slots - max(16, K * width_max))) : 0;
                if (moe_up.file_backed) n_borrow = min(n_borrow, width_max * K);
                b_half = n_borrow / 2;
                borrow_start = perm_slots - n_borrow;
                if (b_half > 0)
                    pf_invalidate_tail<<<1, 64, 0, stream>>>(z.cache, borrow_start, n_borrow);

                // Counting-sort pairs by expert_id [0..511] and probe cache.
                pf_count_sort_and_probe<<<1, 256, 0, stream>>>(
                    pf.ids, n_pairs, z.cache, int(a_bytes), int(c_bytes), pos + n,
                    pf.bucket_cnt, pf.bucket_off, pf.exp_ptr);
                pf_route_scatter<<<64,256,0,stream>>>(pf.ids,n_pairs,pf.bucket_cnt,pf.bucket_off,
                                                       pf.pair_tok,pf.pair_k);
                CU(cudaMemcpyAsync(pf.h_bcnt, pf.bucket_cnt, 512 * sizeof(int), cudaMemcpyDeviceToHost, stream));
                CU(cudaMemcpyAsync(pf.h_boff, pf.bucket_off, 512 * sizeof(int), cudaMemcpyDeviceToHost, stream));
                CU(cudaMemcpyAsync(pf.h_eptr, pf.exp_ptr, 512 * sizeof(byte_t *), cudaMemcpyDeviceToHost, stream));
                CU(cudaMemcpyAsync(pf.h_ptok, pf.pair_tok, n_pairs * sizeof(int), cudaMemcpyDeviceToHost, stream));
                CU(cudaMemcpyAsync(pf.h_pk, pf.pair_k, n_pairs * sizeof(int), cudaMemcpyDeviceToHost, stream));
                bool cpu_ok = split && (workers > 0) && !moe_up.file_backed &&
                              CpuExperts::type_supported(moe_up.type) && CpuExperts::type_supported(moe_dn.type) &&
                              z.cache.count < 512;
                if (cpu_ok)
                    CU(cudaMemcpyAsync(pf.h_lat, pf.lat, size_t(n) * D * sizeof(float), cudaMemcpyDeviceToHost, stream));
                CU(cudaStreamSynchronize(stream));

                // Partition buckets into Hit / CPU-cold / GPU-cold (sorted by expert_id 0..511).
                hit_items.clear();
                cold_list.clear();
                cpu_jobs.clear();
                int total_cold_experts = 0;
                for (int e = 0; e < 512; ++e) {
                    int cnt = pf.h_bcnt[e];
                    if (cnt <= 0) continue;
                    if (pf.h_eptr[e] != nullptr) {
                        for (int so = 0; so < cnt; so += tile_rows)
                            hit_items.push_back({pf.h_eptr[e], e, so, min(tile_rows, cnt - so)});
                        total_hits += cnt;
                    } else {
                        total_cold_experts++;
                    }
                }
                total_lookups += n_pairs;
                int cpu_budget = cpu_ok ? min(32, total_cold_experts / 8) : 0;
                for (int e = 0; e < 512; ++e) {
                    int cnt = pf.h_bcnt[e];
                    if (cnt <= 0 || pf.h_eptr[e] != nullptr) continue;
                    if (cpu_ok && cnt == 1 && cpu_used < cpu_budget) {
                        int off = pf.h_boff[e];
                        int tok = pf.h_ptok[off];
                        int kk = pf.h_pk[off];
                        pf.h_cpu_tok[cpu_used] = tok;
                        pf.h_cpu_k[cpu_used] = kk;
                        memcpy(pf.h_cpu_x + size_t(cpu_used) * D, pf.h_lat + size_t(tok) * D, D * sizeof(float));
                        cpu_jobs.push_back({e, cpu_used, 1});
                        cpu_used += 1;
                    } else {
                        cold_list.push_back(e);
                    }
                }

                std::fill_n(keep_slot, 512, -1);
                std::fill_n(fill.key, 512, -1);
                if (b_half > 0 && borrow_start > 0 && !moe_up.file_backed && !cold_list.empty()) {
                    bool busy[512] = {};
                    uintptr_t start = reinterpret_cast<uintptr_t>(z.cache.pool);
                    for (int e = 0; e < 512; e++) if (pf.h_eptr[e] && pf.h_bcnt[e]) {
                        uintptr_t delta = reinterpret_cast<uintptr_t>(pf.h_eptr[e]) - start;
                        if (delta < size_t(borrow_start) * exp_bytes) busy[delta / exp_bytes] = true;
                    }
                    int candidates[512], nc = 0;
                    for (int e : cold_list) if (pf.h_bcnt[e] > 1) candidates[nc++] = e;
                    std::sort(candidates, candidates + nc, [&](int a, int b) {
                        int diff = pf.h_bcnt[a] - pf.h_bcnt[b];
                        return diff ? diff > 0 : a < b;
                    });
                    for (int j = 0; j < borrow_start && promotions < nc; j++) if (!busy[j]) {
                        int e = candidates[promotions++];
                        fill.key[j] = e;
                        keep_slot[e] = j;
                    }
                }

                if (!cpu_jobs.empty()) {
                    const byte_t *up_h = host_expert.at(prefix + "ffn_up_exps.weight");
                    const byte_t *dn_h = host_expert.at(prefix + "ffn_down_exps.weight");
                    int nj = int(cpu_jobs.size());
                    cpu_fut = std::async(std::launch::async, [&, up_h, dn_h, nj]() {
                        cpu.run_prefill_experts(up_h, dn_h, moe_up.type, moe_dn.type,
                                                cpu_jobs.data(), nj, pf.h_cpu_x, pf.h_cpu_y);
                    });
                }
                if (pf_prof) {
                    t_sort += pf_ms(tp_s, pf_now());
                    p_cold_exp += (long long)cold_list.size();
                    p_cold_mb += double(cold_list.size()) * double(exp_bytes) / (1024.0 * 1024.0);
                    for (const auto &it : hit_items) p_hit_pairs += it.sub_cnt;
                    for (int e : cold_list) p_cold_pairs += pf.h_bcnt[e];
                }
                // Phase B: Fire first cold-expert PCIe DMA batch immediately so it overlaps GDN/DSA!
                if (!cold_list.empty() && b_half > 0) {
                    int c0 = 0;
                    while (c0 < int(cold_list.size())) {
                        int c1 = min(int(cold_list.size()), c0 + b_half);
                        batches_c.push_back({c0, c1 - c0});
                        c0 = c1;
                    }
                    stage_dma(0, 0);
                    dma_prefired = true;
                }
            }

            // Phase C: Attention / GDN-SSM sublayer (overlaps with transfer stream cold DMA!).
            last = nullptr;
            if (z.state) {
                W wq = wt("attn_q.weight"), wk = wt("attn_k.weight"), wv = wt("attn_v.weight");
                W wg = wt("attn_gate.weight"), wa = wt("ssm_alpha.weight"), wb = wt("ssm_beta.weight");
                W wo = wt("attn_output.weight");
                bool tc_gdn_p = can_pf_dense_tc(wq, has_tc) && can_pf_dense_tc(wk, has_tc) &&
                                can_pf_dense_tc(wv, has_tc) && can_pf_dense_tc(wg, has_tc) &&
                                can_pf_dense_tc(wa, has_tc) && can_pf_dense_tc(wb, has_tc);
                bool tc_gdn_o = can_pf_dense_tc(wo, has_tc);
                for (int g0 = 0; g0 < n; g0 += pf.s_cap) {
                    int gn = min(pf.s_cap, n - g0);
                    float *gst = pf.st + size_t(g0) * 3 * E;
                    auto tp_gp = pf_now();
                    if (tc_gdn_p) {
                        pf_read_compact<<<dim3(1, 1, gn), 256, 0, stream>>>(
                            gst, f("hc_attn_read.weight"), f("attn_norm.weight"), pf.x_cmp, pf.x_act, gn, E);
                        launch_pf_dense(wq, pf.x_cmp, pf.x_act, gn, pf.qkv, E, C, has_tc, stream);
                        launch_pf_dense(wk, pf.x_cmp, pf.x_act, gn, pf.qkv + 3072, E, C, has_tc, stream);
                        launch_pf_dense(wv, pf.x_cmp, pf.x_act, gn, pf.qkv + 12288, E, C, has_tc, stream);
                        launch_pf_dense(wg, pf.x_cmp, pf.x_act, gn, pf.gate, E, 1536, has_tc, stream);
                        launch_pf_dense(wa, pf.x_cmp, pf.x_act, gn, pf.alpha, E, 24, has_tc, stream);
                        launch_pf_dense(wb, pf.x_cmp, pf.x_act, gn, pf.beta, E, 72, has_tc, stream);
                    } else {
                        for (int t0 = 0; t0 < gn; t0 += slice_max) {
                            int sn = min(slice_max, gn - t0);
                            lanes = sn; last = nullptr;
                            CU(cudaMemcpyAsync(st, gst + size_t(t0) * 3 * E, size_t(sn) * 3 * E * sizeof(float),
                                               cudaMemcpyDeviceToDevice, stream));
                            bool need_q = uses_act(wq) || uses_act(wk) || uses_act(wv) || uses_act(wg) ||
                                          uses_act(wa) || uses_act(wb);
                            read("hc_attn_read", "attn_norm", T(3), P, need_q);
                            mm("attn_q", T(3), T(4), 0, 0, stream);
                            mm("attn_v", T(3), T(4) + 12288, 0, 0, stream);
                            mm("ssm_alpha", T(3), T(6), 0, 0, stream);
                            mm("ssm_beta", T(3), T(7), 0, 0, stream);
                            mm("attn_k", T(3), T(4) + 3072, 0, 0, stream);
                            mm("attn_gate", T(3), T(5), 0, 0, stream);
                            pf_pack_compact<<<(sn * C + 255) / 256, 256, 0, stream>>>(T(4), pf.qkv + size_t(t0) * C, P, C, sn, C);
                            pf_pack_compact<<<(sn * 24 + 255) / 256, 256, 0, stream>>>(T(6), pf.alpha + size_t(t0) * 24, P, 24, sn, 24);
                            pf_pack_compact<<<(sn * 72 + 255) / 256, 256, 0, stream>>>(T(7), pf.beta + size_t(t0) * 72, P, 72, sn, 72);
                            pf_pack_compact<<<(sn * 1536 + 255) / 256, 256, 0, stream>>>(T(5), pf.gate + size_t(t0) * 1536, P, 1536, sn, 1536);
                        }
                    }
                    if (pf_prof) t_gdn_p += pf_ms(tp_gp, pf_now());
                    auto tp_gs = pf_now();
                    conv_l2_stream_kernel<<<132, 128, 0, stream>>>(pf.qkv, z.hist, f("ssm_conv1d.weight"), gn, C);
                    if (gdn_pf_mode == 1) {
                        gdn_stream_direct_kernel<<<dim3(GDN_V / 8, GDN_H), 256, 0, stream>>>(
                            z.state, pf.qkv, pf.alpha, pf.beta, f("ssm_a.weight"), f("ssm_dt.bias"),
                            gn, C, 24, 72, pf.ssm_out, 1536);
                    } else if (gdn_pf_mode == 2 && gn >= 32) {
                        int n_chunks = (gn + GDN_CH_TOK - 1) / GDN_CH_TOK;
                        gdn_nemo_gram_kernel<<<dim3(n_chunks, GDN_H), 256, 0, stream>>>(
                            pf.qkv, pf.alpha, pf.beta, f("ssm_a.weight"), f("ssm_dt.bias"),
                            gn, C, 24, 72, pf.gcum, pf.A_gram, pf.P_gram);
                        gdn_nemo_fwd_kernel<<<dim3(GDN_V / 8, GDN_H), 256, 0, stream>>>(
                            z.state, pf.qkv, pf.beta, pf.gcum, pf.A_gram, pf.P_gram,
                            gn, n_chunks, C, 72, pf.ssm_out, 1536);
                    } else {
                        for (int t0 = 0; t0 < gn; t0 += 8) {
                            int sn = min(8, gn - t0);
                            pf_unpack_compact<<<(sn * C + 255) / 256, 256, 0, stream>>>(pf.qkv + size_t(t0) * C, tmp + 4 * P * sn, C, P, sn, C);
                            pf_unpack_compact<<<(sn * 24 + 255) / 256, 256, 0, stream>>>(pf.alpha + size_t(t0) * 24, tmp + 6 * P * sn, 24, P, sn, 24);
                            pf_unpack_compact<<<(sn * 72 + 255) / 256, 256, 0, stream>>>(pf.beta + size_t(t0) * 72, tmp + 7 * P * sn, 72, P, sn, 72);
                            if (sn == 8) gdp_batch<8><<<dim3(8, 24), 256, 0, stream>>>(z.state, tmp + 4 * P * sn, tmp + 6 * P * sn, tmp + 7 * P * sn, f("ssm_a.weight"), f("ssm_dt.bias"), tmp + 8 * P * sn, z.branch, false);
                            else {
                                for (int q = 0; q < sn; ++q)
                                    gdp_batch<1><<<dim3(8, 24), 256, 0, stream>>>(z.state, tmp + 4 * P * sn + q * P, tmp + 6 * P * sn + q * P, tmp + 7 * P * sn + q * P, f("ssm_a.weight"), f("ssm_dt.bias"), tmp + 8 * P * sn + q * P, z.branch, false);
                            }
                            pf_pack_compact<<<(sn * 1536 + 255) / 256, 256, 0, stream>>>(tmp + 8 * P * sn, pf.ssm_out + size_t(t0) * 1536, P, 1536, sn, 1536);
                        }
                    }
                    if (pf_prof) t_gdn_s += pf_ms(tp_gs, pf_now());
                    auto tp_go = pf_now();
                    if (tc_gdn_o) {
                        pf_gated_quant_compact<<<dim3(24, 1, gn), 64, 0, stream>>>(
                            pf.ssm_out, pf.gate, f("ssm_norm.weight"), uses_pf_act(wo) ? pf.x_act : nullptr, gn);
                        launch_pf_dense(wo, pf.ssm_out, pf.x_act, gn, pf.y_cmp, 1536, E, has_tc, stream);
                        auto mix = wt("hc_attn_mix.weight");
                        const float *w_wr = f("hc_attn_write.weight");
                        if (mix.type == 0)
                            pf_write_compact<<<dim3(12, 1, gn), 256, 0, stream>>>(gst, (const float *)mix.p, w_wr, pf.y_cmp, nullptr, gn);
                        else if (mix.type == 1)
                            pf_write_compact<<<dim3(12, 1, gn), 256, 0, stream>>>(gst, (const half *)mix.p, w_wr, pf.y_cmp, nullptr, gn);
                        else throw runtime_error("unsupported HC mixing precision");
                    } else {
                        for (int t0 = 0; t0 < gn; t0 += slice_max) {
                            int sn = min(slice_max, gn - t0);
                            lanes = sn; last = nullptr;
                            CU(cudaMemcpyAsync(st, gst + size_t(t0) * 3 * E, size_t(sn) * 3 * E * sizeof(float),
                                               cudaMemcpyDeviceToDevice, stream));
                            pf_unpack_compact<<<(sn * 1536 + 255) / 256, 256, 0, stream>>>(pf.ssm_out + size_t(t0) * 1536, T(8), 1536, P, sn, 1536);
                            pf_unpack_compact<<<(sn * 1536 + 255) / 256, 256, 0, stream>>>(pf.gate + size_t(t0) * 1536, T(5), 1536, P, sn, 1536);
                            gated<<<grid(24), 64, 0, stream>>>(T(8), T(5), f("ssm_norm.weight"));
                            mm("attn_output", T(8), T(9));
                            write("hc_attn", T(9));
                            CU(cudaMemcpyAsync(gst + size_t(t0) * 3 * E, st, size_t(sn) * 3 * E * sizeof(float),
                                               cudaMemcpyDeviceToDevice, stream));
                        }
                    }
                    if (pf_prof) t_gdn_o += pf_ms(tp_go, pf_now());
                }
            } else {
                auto tp_a = pf_now();
                W wq = wt("attn_q.weight"), wk = wt("attn_k.weight"), wv = wt("attn_v.weight");
                W wik = wt("indexer.attn_k.weight"), wo = wt("attn_output.weight");
                bool tc_attn = can_pf_dense_tc(wq, has_tc) && can_pf_dense_tc(wk, has_tc) &&
                               can_pf_dense_tc(wv, has_tc) && can_pf_dense_tc(wik, has_tc) &&
                               can_pf_dense_tc(wo, has_tc);
                W wqb{}, wp{};
                if (tc_attn && is_long) {
                    wqb = wt("indexer.attn_q_b.weight");
                    wp = wt("indexer.proj.weight");
                    tc_attn = can_pf_dense_tc(wqb, has_tc) && can_pf_dense_tc(wp, has_tc) &&
                              wqb.m <= 512 && wp.m <= 256;
                }
                if (tc_attn) {
                    for (int g0 = 0; g0 < n; g0 += pf.s_cap) {
                        int gn = min(pf.s_cap, n - g0);
                        float *gst = pf.st + size_t(g0) * 3 * E;
                        pf_read_compact<<<dim3(1, 1, gn), 256, 0, stream>>>(
                            gst, f("hc_attn_read.weight"), f("attn_norm.weight"), pf.x_cmp, pf.x_act, gn, E);
                        launch_pf_dense(wq, pf.x_cmp, pf.x_act, gn, pf.qkv, E, C, has_tc, stream);
                        launch_pf_dense(wk, pf.x_cmp, pf.x_act, gn, pf.qkv + 4096, E, C, has_tc, stream);
                        launch_pf_dense(wv, pf.x_cmp, pf.x_act, gn, pf.qkv + 4352, E, C, has_tc, stream);
                        launch_pf_dense(wik, pf.x_cmp, pf.x_act, gn, pf.qkv + 4608, E, C, has_tc, stream);
                        if (is_long) {
                            launch_pf_dense(wp, pf.x_cmp, pf.x_act, gn, pf.qkv + 5248, E, C, has_tc, stream);
                            pf_layernorm_quant_compact<<<dim3(1, 1, gn), 256, 0, stream>>>(
                                pf.x_cmp, f("indexer.q_norm.weight"), f("indexer.q_norm.bias"),
                                pf.y_cmp, uses_pf_act(wqb) ? pf.x_act : nullptr, gn, E, 1e-6f);
                            launch_pf_dense(wqb, pf.y_cmp, pf.x_act, gn, pf.qkv + 4736, E, C, has_tc, stream);
                        }
                        for (int t0 = 0; t0 < gn; t0 += slice_max) {
                            int sn = min(slice_max, gn - t0);
                            lanes = sn; last = nullptr;
                            CU(cudaMemcpyAsync(step, positions.data() + g0 + t0, sn * sizeof(int), cudaMemcpyHostToDevice, stream));
                            const float *qbase = pf.qkv + size_t(t0) * C;
                            pf_unpack_compact<<<(sn * 4096 + 255) / 256, 256, 0, stream>>>(qbase, T(4), C, P, sn, 4096);
                            pf_unpack_compact<<<(sn * 256 + 255) / 256, 256, 0, stream>>>(qbase + 4096, T(5), C, P, sn, 256);
                            pf_unpack_compact<<<(sn * 256 + 255) / 256, 256, 0, stream>>>(qbase + 4352, T(6), C, P, sn, 256);
                            pf_unpack_compact<<<(sn * 128 + 255) / 256, 256, 0, stream>>>(qbase + 4608, T(7), C, P, sn, 128);
                            norm<<<grid(1), 128, 0, stream>>>(T(7), nullptr, f("indexer.k_norm.weight"), T(9), 128, 1e-6f,
                                                              f("indexer.k_norm.bias"));
                            if (kv_q4 && z.kv_q4) append_q4<<<grid(1), 256, 0, stream>>>(z.kv_q4, T(5), T(6), T(9), step);
                            else if (kv_q8 && z.kv_q8) append_q8<<<grid(1), 256, 0, stream>>>(z.kv_q8, T(5), T(6), T(9), step);
                            else append<<<grid(1), 256, 0, stream>>>(z.kv, T(5), T(6), T(9), step);
                            if (is_long) {
                                pf_unpack_compact<<<(sn * wqb.m + 255) / 256, 256, 0, stream>>>(qbase + 4736, T(10), C, P, sn, wqb.m);
                                pf_unpack_compact<<<(sn * wp.m + 255) / 256, 256, 0, stream>>>(qbase + 5248, T(11), C, P, sn, wp.m);
                                if (kv_q4 && z.kv_q4) score_q4_tile16<<<dim3(256, 1, (sn + 15) / 16), 256, 0, stream>>>(z.kv_q4, T(10), T(11), scorebuf, step, sn, ctx);
                                else if (kv_q8 && z.kv_q8) score_q8_tile16<<<dim3(256, 1, (sn + 15) / 16), 256, 0, stream>>>(z.kv_q8, T(10), T(11), scorebuf, step, sn, ctx);
                                else score<<<grid(256), 256, 0, stream>>>(z.kv, T(10), T(11), scorebuf, step, ctx);
                                shortlist<<<grid(1), 1024, 0, stream>>>(scorebuf, idx, step, ctx);
                            }
                            if (kv_q4 && z.kv_q4) attend_group_q4<4><<<grid(4), 256, 0, stream>>>(z.kv_q4, T(4), T(8), is_long ? idx : nullptr, step);
                            else if (kv_q8 && z.kv_q8) attend_group_q8<4><<<grid(4), 256, 0, stream>>>(z.kv_q8, T(4), T(8), is_long ? idx : nullptr, step);
                            else attend<<<grid(16), 256, 0, stream>>>(z.kv, T(4), T(8), is_long ? idx : nullptr, step);
                            pf_pack_compact<<<(sn * 4096 + 255) / 256, 256, 0, stream>>>(T(8), pf.y_cmp + size_t(t0) * 4096, P, 4096, sn, 4096);
                        }
                        if (uses_pf_act(wo))
                            pf_quant_compact<<<(gn * (4096 / 32) + 7) / 8, 256, 0, stream>>>(pf.y_cmp, pf.x_act, gn, 4096);
                        launch_pf_dense(wo, pf.y_cmp, pf.x_act, gn, pf.x_cmp, 4096, E, has_tc, stream);
                        auto mix = wt("hc_attn_mix.weight");
                        const float *w_wr = f("hc_attn_write.weight");
                        if (mix.type == 0)
                            pf_write_compact<<<dim3(12, 1, gn), 256, 0, stream>>>(gst, (const float *)mix.p, w_wr, pf.x_cmp, nullptr, gn);
                        else if (mix.type == 1)
                            pf_write_compact<<<dim3(12, 1, gn), 256, 0, stream>>>(gst, (const half *)mix.p, w_wr, pf.x_cmp, nullptr, gn);
                        else throw runtime_error("unsupported HC mixing precision");
                    }
                } else {
                    for (int t0 = 0; t0 < n; t0 += slice_max) {
                        int sn = min(slice_max, n - t0);
                        lanes = sn; last = nullptr;
                        CU(cudaMemcpyAsync(step, positions.data() + t0, sn * sizeof(int), cudaMemcpyHostToDevice, stream));
                        CU(cudaMemcpyAsync(st, pf.st + size_t(t0) * 3 * E, size_t(sn) * 3 * E * sizeof(float),
                                           cudaMemcpyDeviceToDevice, stream));
                        bool need_q = uses_act(wq) || uses_act(wk) || uses_act(wv) || uses_act(wik);
                        read("hc_attn_read", "attn_norm", T(3), P, need_q);
                        mm("attn_q", T(3), T(4), 0, 0, stream);
                        mm("attn_k", T(3), T(5), 0, 0, stream);
                        mm("attn_v", T(3), T(6), 0, 0, stream);
                        mm("indexer.attn_k", T(3), T(7), 0, 0, stream);
                        last = need_q ? T(3) : nullptr;
                        norm<<<grid(1), 128, 0, stream>>>(T(7), nullptr, f("indexer.k_norm.weight"), T(9), 128, 1e-6f,
                                                          f("indexer.k_norm.bias"));
                        if (kv_q4 && z.kv_q4) append_q4<<<grid(1), 256, 0, stream>>>(z.kv_q4, T(5), T(6), T(9), step);
                        else if (kv_q8 && z.kv_q8) append_q8<<<grid(1), 256, 0, stream>>>(z.kv_q8, T(5), T(6), T(9), step);
                        else append<<<grid(1), 256, 0, stream>>>(z.kv, T(5), T(6), T(9), step);
                        if (is_long) {
                            norm<<<grid(1), 256, 0, stream>>>(T(3), nullptr, f("indexer.q_norm.weight"), T(9), E, 1e-6f,
                                                              f("indexer.q_norm.bias"));
                            mm("indexer.attn_q_b", T(9), T(10));
                            mm("indexer.proj", T(3), T(11));
                            if (kv_q4 && z.kv_q4) score_q4_tile16<<<dim3(256, 1, (sn + 15) / 16), 256, 0, stream>>>(z.kv_q4, T(10), T(11), scorebuf, step, sn, ctx);
                            else if (kv_q8 && z.kv_q8) score_q8_tile16<<<dim3(256, 1, (sn + 15) / 16), 256, 0, stream>>>(z.kv_q8, T(10), T(11), scorebuf, step, sn, ctx);
                            else score<<<grid(256), 256, 0, stream>>>(z.kv, T(10), T(11), scorebuf, step, ctx);
                            shortlist<<<grid(1), 1024, 0, stream>>>(scorebuf, idx, step, ctx);
                        }
                        if (kv_q4 && z.kv_q4) attend_group_q4<4><<<grid(4), 256, 0, stream>>>(z.kv_q4, T(4), T(8), is_long ? idx : nullptr, step);
                        else if (kv_q8 && z.kv_q8) attend_group_q8<4><<<grid(4), 256, 0, stream>>>(z.kv_q8, T(4), T(8), is_long ? idx : nullptr, step);
                        else attend<<<grid(16), 256, 0, stream>>>(z.kv, T(4), T(8), is_long ? idx : nullptr, step);
                        mm("attn_output", T(8), T(9));
                        write("hc_attn", T(9));
                        CU(cudaMemcpyAsync(pf.st + size_t(t0) * 3 * E, st, size_t(sn) * 3 * E * sizeof(float),
                                           cudaMemcpyDeviceToDevice, stream));
                    }
                }
                if (pf_prof) t_attn += pf_ms(tp_a, pf_now());
            }

            // Phase D: Drain MoE hit experts + overlapped double-buffered cold batches -> reduce + latent_up.
            if (moe) {
                auto run_batch = [&](const BatchItem *items, int n_items) {
                    if (n_items <= 0) return;
                    int mi = meta_idx & 1;
                    meta_idx++;
                    if (used_meta[mi]) CU(cudaEventSynchronize(pf.meta_done[mi]));
                    int cur_pairs = 0;
                    for (int j = 0; j < n_items; ++j) {
                        int e = items[j].e;
                        int cnt = items[j].sub_cnt;
                        int goff = pf.h_boff[e] + items[j].sub_off;
                        pf.h_bptrs[mi][j] = items[j].ptr;
                        pf.h_bbid[mi][j] = j;
                        pf.h_boff_out[mi][j] = cur_pairs;
                        pf.h_bcnt_out[mi][j] = cnt;
                        for (int c = 0; c < cnt; ++c) {
                            pf.h_bptok[mi][cur_pairs + c] = pf.h_ptok[goff + c];
                            pf.h_borig[mi][cur_pairs + c] = goff + c;
                        }
                        cur_pairs += cnt;
                    }
                    CU(cudaMemcpyAsync(pf.b_ptrs[mi], pf.h_bptrs[mi], n_items * sizeof(byte_t *), cudaMemcpyHostToDevice, stream));
                    CU(cudaMemcpyAsync(pf.b_bid[mi], pf.h_bbid[mi], n_items * sizeof(int), cudaMemcpyHostToDevice, stream));
                    CU(cudaMemcpyAsync(pf.b_off[mi], pf.h_boff_out[mi], n_items * sizeof(int), cudaMemcpyHostToDevice, stream));
                    CU(cudaMemcpyAsync(pf.b_cnt[mi], pf.h_bcnt_out[mi], n_items * sizeof(int), cudaMemcpyHostToDevice, stream));
                    CU(cudaMemcpyAsync(pf.b_pair_tok[mi], pf.h_bptok[mi], cur_pairs * sizeof(int), cudaMemcpyHostToDevice, stream));
                    CU(cudaMemcpyAsync(pf.b_orig[mi], pf.h_borig[mi], cur_pairs * sizeof(int), cudaMemcpyHostToDevice, stream));
                    launch_bucket_moe_list(moe_up, pf.b_ptrs[mi], 0, pf.b_bid[mi], n_items, pf.b_pair_tok[mi], pf.b_off[mi], pf.b_cnt[mi],
                                           pf.lat, pf.lat_q, D / 32, pf.up_h, 0, stream);
                    pf_act_quant_compact<<<dim3(F / 256, cur_pairs), 256, 0, stream>>>(pf.up_h, pf.act_f, cur_pairs, moe_dn_act);
                    launch_bucket_moe_list(moe_dn, pf.b_ptrs[mi], a_bytes, pf.b_bid[mi], n_items, pf.b_pair_tok[mi], pf.b_off[mi], pf.b_cnt[mi],
                                           pf.up_h, pf.act_f, F / 32, pf.dn_batch, 1, stream);
                    pf_scatter_dn<<<(cur_pairs * D + 255) / 256, 256, 0, stream>>>(
                        pf.dn_batch, cur_pairs, pf.b_orig[mi], pf.pair_tok, pf.pair_k, pf.dn_out);
                    CU(cudaEventRecord(pf.meta_done[mi], stream));
                    used_meta[mi] = true;
                };
                auto tp_h = pf_now();
                int h0 = 0;
                auto run_hits_until = [&](int end) {
                    while (h0 < end) {
                        int h1 = h0, acc_p = 0;
                        while (h1 < end && (h1 - h0) < 512 && acc_p + hit_items[h1].sub_cnt <= pf.batch_cap) {
                            acc_p += hit_items[h1].sub_cnt;
                            ++h1;
                        }
                        run_batch(hit_items.data() + h0, h1 - h0);
                        h0 = h1;
                    }
                };
                if (cold_list.empty() || b_half <= 0 || moe_up.file_backed)
                    run_hits_until(int(hit_items.size()));
                if (pf_prof) t_hits += pf_ms(tp_h, pf_now());
                auto tp_c = pf_now();
                if (!cold_list.empty()) {
                    if (b_half <= 0) {
                        byte_t *dst0 = z.cache.pool;
                        pf_invalidate_tail<<<1, 32, 0, stream>>>(z.cache, 0, 1);
                        for (int e : cold_list) {
                            if (moe_up.file_backed) {
                                memcpy(stage_host, moe_up.p + size_t(e) * a_bytes, a_bytes);
                                memcpy(stage_host + a_bytes, moe_dn.p + size_t(e) * c_bytes, c_bytes);
                                CU(cudaMemcpyAsync(dst0, stage_host, exp_bytes, cudaMemcpyHostToDevice, stream));
                            } else {
                                CU(cudaMemcpyAsync(dst0, moe_up.p + size_t(e) * a_bytes, a_bytes, cudaMemcpyHostToDevice, stream));
                                CU(cudaMemcpyAsync(dst0 + a_bytes, moe_dn.p + size_t(e) * c_bytes, c_bytes, cudaMemcpyHostToDevice, stream));
                            }
                            int cnt = pf.h_bcnt[e];
                            for (int so = 0; so < cnt; so += tile_rows) {
                                BatchItem one = {dst0, e, so, min(tile_rows, cnt - so)};
                                run_batch(&one, 1);
                            }
                        }
                    } else {
                        if (!dma_prefired) {
                            int c0 = 0;
                            while (c0 < int(cold_list.size())) {
                                int c1 = min(int(cold_list.size()), c0 + b_half);
                                batches_c.push_back({c0, c1 - c0});
                                c0 = c1;
                            }
                            stage_dma(0, 0);
                        }
                        vector<BatchItem> cur_items;
                        cur_items.reserve(b_half * 2);
                        for (int bi = 0; bi < int(batches_c.size()); ++bi) {
                            int buf_idx = bi & 1;
                            if (bi + 1 < int(batches_c.size())) stage_dma(bi + 1, buf_idx ^ 1);
                            CU(cudaStreamWaitEvent(stream, pf.dma_ready[buf_idx], 0));
                            cur_items.clear();
                            byte_t *base_ptr = z.cache.pool + size_t(borrow_start + buf_idx * b_half) * exp_bytes;
                            int off_c = batches_c[bi].first, cnt_c = batches_c[bi].second;
                            for (int j = 0; j < cnt_c; ++j) {
                                int e = cold_list[off_c + j];
                                const byte_t *eptr = keep_slot[e] >= 0
                                    ? z.cache.pool + size_t(keep_slot[e]) * exp_bytes
                                    : base_ptr + size_t(j) * exp_bytes;
                                int cnt = pf.h_bcnt[e];
                                for (int so = 0; so < cnt; so += tile_rows)
                                    cur_items.push_back({eptr, e, so, min(tile_rows, cnt - so)});
                            }
                            const int hit_end = int((bi + 1) * hit_items.size() / batches_c.size());
                            int k0 = 0;
                            while (k0 < int(cur_items.size()) || h0 < hit_end) {
                                int k1 = k0, pairs = 0;
                                while (k1 < int(cur_items.size()) && (k1 - k0) < 512 &&
                                       pairs + cur_items[k1].sub_cnt <= pf.batch_cap) {
                                    pairs += cur_items[k1++].sub_cnt;
                                }
                                if (k1 == int(cur_items.size())) {
                                    while (h0 < hit_end && (k1 - k0) < 512 && pairs + hit_items[h0].sub_cnt <= pf.batch_cap) {
                                        pairs += hit_items[h0].sub_cnt;
                                        cur_items.push_back(hit_items[h0++]);
                                        ++k1;
                                    }
                                }
                                run_batch(cur_items.data() + k0, k1 - k0);
                                k0 = k1;
                            }
                            CU(cudaEventRecord(pf.dma_done[buf_idx], stream));
                        }
                        if (promotions)
                            pf_publish<<<2, 256, 0, stream>>>(z.cache, fill, borrow_start, clock);
                    }
                }
                if (cpu_fut.valid()) {
                    cpu_fut.get();
                    for (int u0 = 0; u0 < cpu_used; u0 += pf.batch_cap) {
                        int cur = min(pf.batch_cap, cpu_used - u0);
                        CU(cudaMemcpyAsync(pf.dn_batch, pf.h_cpu_y + size_t(u0) * D, size_t(cur) * D * sizeof(float),
                                           cudaMemcpyHostToDevice, stream));
                        CU(cudaMemcpyAsync(pf.cpu_tok, pf.h_cpu_tok + u0, cur * sizeof(int),
                                           cudaMemcpyHostToDevice, stream));
                        CU(cudaMemcpyAsync(pf.cpu_k, pf.h_cpu_k + u0, cur * sizeof(int),
                                           cudaMemcpyHostToDevice, stream));
                        pf_scatter_dn_flat<<<(cur * D + 255) / 256, 256, 0, stream>>>(
                            pf.dn_batch, cur, pf.cpu_tok, pf.cpu_k, pf.dn_out);
                        CU(cudaStreamSynchronize(stream));
                    }
                }
                if (pf_prof) t_cold += pf_ms(tp_c, pf_now());
                auto tp_lu = pf_now();
                W w_lu = wt("ffn_latent_up.weight");
                const float *rw = f("ffn_routed_norm.weight");
                if (can_pf_dense_tc(w_lu, has_tc)) {
                    pf_reduce_norm_quant_compact<<<dim3(1, 1, n), 256, 0, stream>>>(
                        pf.dn_out, pf.weights, rw, n, pf.x_cmp, uses_pf_act(w_lu) ? pf.x_act : nullptr);
                    launch_pf_dense(w_lu, pf.x_cmp, pf.x_act, n, pf.lat_up, D, E, has_tc, stream);
                } else {
                    bool q_lat_up = uses_act(w_lu);
                    for (int t0 = 0; t0 < n; t0 += slice_max) {
                        int sn = min(slice_max, n - t0);
                        lanes = sn; last = nullptr;
                        pf_reduce_norm_quant<<<dim3(1, 1, sn), 256, 0, stream>>>(
                            pf.dn_out + size_t(t0) * K * D, pf.weights + t0 * K, rw, sn, T(9),
                            q_lat_up ? quantbuf : nullptr);
                        last = q_lat_up ? T(9) : nullptr;
                        mm("ffn_latent_up", T(9), T(10));
                        pf_pack_compact<<<(sn * E + 255) / 256, 256, 0, stream>>>(
                            T(10), pf.lat_up + size_t(t0) * E, P, E, sn, E);
                    }
                }
                if (pf_prof) t_latup += pf_ms(tp_lu, pf_now());
            }

            // Phase E: FFN / shared expert + hc_ffn write + draft taps
            if (model.count(prefix + "ffn_norm.weight")) {
                auto tp_sh = pf_now();
                string tag = moe ? "_shexp" : "";
                W w_up = wt("ffn_up" + tag + ".weight"), w_dn = wt("ffn_down" + tag + ".weight");
                if (can_pf_dense_tc(w_up, has_tc) && can_pf_dense_tc(w_dn, has_tc) &&
                    w_up.m <= 16384 && (w_up.m & 31) == 0) {
                    int f_step = min(pf.batch_cap, max(1, int((size_t(pf.batch_cap) * F) / w_up.m)));
                    auto mix = wt("hc_ffn_mix.weight");
                    const float *w_wr = f("hc_ffn_write.weight");
                    for (int g0 = 0; g0 < n; g0 += f_step) {
                        int gn = min(f_step, n - g0);
                        float *gst = pf.st + size_t(g0) * 3 * E;
                        pf_read_compact<<<dim3(1, 1, gn), 256, 0, stream>>>(
                            gst, f("hc_ffn_read.weight"), f("ffn_norm.weight"),
                            pf.x_cmp, uses_pf_act(w_up) ? pf.x_act : nullptr, gn, E);
                        launch_pf_dense(w_up, pf.x_cmp, pf.x_act, gn, pf.up_h, E, w_up.m, has_tc, stream);
                        pf_act_quant_compact_w<<<dim3((w_up.m + 255) / 256, gn), 256, 0, stream>>>(
                            pf.up_h, pf.act_f, gn, w_up.m, uses_pf_act(w_dn));
                        launch_pf_dense(w_dn, pf.up_h, pf.act_f, gn, pf.x_cmp, w_up.m, E, has_tc, stream);
                        const float *z_add = moe ? (pf.lat_up + size_t(g0) * E) : nullptr;
                        if (mix.type == 0)
                            pf_write_compact<<<dim3(12, 1, gn), 256, 0, stream>>>(gst, (const float *)mix.p, w_wr, pf.x_cmp, z_add, gn);
                        else if (mix.type == 1)
                            pf_write_compact<<<dim3(12, 1, gn), 256, 0, stream>>>(gst, (const half *)mix.p, w_wr, pf.x_cmp, z_add, gn);
                        else throw runtime_error("unsupported HC mixing precision");
                    }
                } else {
                    bool q_ffn_up = uses_act(w_up);
                    bool q_ffn_dn = uses_act(w_dn);
                    int nact = w_up.m / 256;
                    for (int t0 = 0; t0 < n; t0 += slice_max) {
                        int sn = min(slice_max, n - t0);
                        lanes = sn; last = nullptr;
                        CU(cudaMemcpyAsync(st, pf.st + size_t(t0) * 3 * E, size_t(sn) * 3 * E * sizeof(float),
                                           cudaMemcpyDeviceToDevice, stream));
                        read("hc_ffn_read", "ffn_norm", T(3), P, q_ffn_up);
                        mm("ffn_up" + tag, T(3), T(4));
                        if (q_ffn_dn) { act_quant<<<grid(nact), 256, 0, stream>>>(T(4), quantbuf); last = T(4); }
                        else act<<<grid(nact), 256, 0, stream>>>(T(4));
                        mm("ffn_down" + tag, T(4), T(5));
                        if (moe) pf_unpack_compact<<<(sn * E + 255) / 256, 256, 0, stream>>>(pf.lat_up + size_t(t0) * E, T(10), E, P, sn, E);
                        write("hc_ffn", T(5), moe ? T(10) : nullptr);
                        CU(cudaMemcpyAsync(pf.st + size_t(t0) * 3 * E, st, size_t(sn) * 3 * E * sizeof(float),
                                           cudaMemcpyDeviceToDevice, stream));
                    }
                }
                if (pf_prof) t_shexp += pf_ms(tp_sh, pf_now());
            }
            if (draft && (i == 0 || i == 10 || i == 19 || i == 29 || i == 39)) {
                auto tp_t = pf_now();
                prefix = "";
                for (int t0 = 0; t0 < n; t0 += slice_max) {
                    int sn = min(slice_max, n - t0);
                    lanes = sn; last = nullptr;
                    CU(cudaMemcpyAsync(st, pf.st + size_t(t0) * 3 * E, size_t(sn) * 3 * E * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream));
                    read("hc_head_read", "output_norm", pf.taps + size_t(t0) * 5 * E + E * ((i + 1) / 10), 5 * E);
                }
                if (pf_prof) t_taps += pf_ms(tp_t, pf_now());
            }
        }

        // Inject draft prefix KV across all n tokens (skip sliding layers 0..3 for tokens strictly older than pos+n-4096).
        if (draft) {
            auto tp_i = pf_now();
            const int slide_cut = pos + n - 4096;
            for (int t0 = 0; t0 < n; t0 += slice_max) {
                int sn = min(slice_max, n - t0);
                bool skip_sl = (pos + t0 + sn <= slide_cut);
                CU(cudaMemcpyAsync(step, positions.data() + t0, sn * sizeof(int), cudaMemcpyHostToDevice, stream));
                CU(cudaMemcpyAsync(taps, pf.taps + size_t(t0) * 5 * E, size_t(sn) * 5 * E * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream));
                if(mtp_prev) CU(cudaMemcpyAsync(in,pf.in_ids+t0,sn*sizeof(int),cudaMemcpyDeviceToDevice,stream));
                inject_prefix(sn, skip_sl);
            }
            if (pf_prof) t_inj += pf_ms(tp_i, pf_now());
        }
        if (dmtp.active) {
            prefix = "";
            const int keep = min(n, 64);
            const int start_t = n - keep;
            for (int t = start_t; t < n; ++t) {
                pf_read_compact<<<dim3(1, 1, 1), 256, 0, stream>>>(
                    pf.st + size_t(t) * 3 * E, f("hc_head_read.weight"), f("output_norm.weight"),
                    dmtp.h_chain, nullptr, 1, E);
                if (pos + t > 0 && dmtp.has_valid_h) {
                    dmtp_ring_ingest_one(input_ids[t], dmtp.h_prev, pos + t);
                }
                CU(cudaMemcpyAsync(dmtp.h_prev, dmtp.h_chain, E * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                dmtp.has_valid_h = true;
            }
            if (dmtp.use_proxy) {
                int added = 0;
                for (int t = max(0, n - 512); t < n && added < 256; ++t) {
                    if (input_ids[t] >= dmtp.base_rows) {
                        dmtp.note_ctx_token(input_ids[t], wt("output.weight"), stream);
                        ++added;
                    }
                }
            }
            dmtp.h_pos_synced = pos + n;
        }
        if (pf_prof) {
            double tot = t_emb+t_route+t_sort+t_hits+t_cold+t_latup+t_gdn_p+t_gdn_s+t_gdn_o+t_attn+t_shexp+t_taps+t_inj;
            fprintf(stderr, "[PF_PROF n=%d tot=%.1f ms] emb=%.1f route=%.1f sort=%.1f hits_only=%.1f mixed_dma=%.1f latup=%.1f gdn_p=%.1f gdn_s=%.1f gdn_o=%.1f attn=%.1f shexp=%.1f taps=%.1f inj=%.1f | cold_exp=%lld (%.1f MiB, %.1f GB/s) hit_pairs=%lld cold_pairs=%lld\n",
                    n, tot, t_emb, t_route, t_sort, t_hits, t_cold, t_latup, t_gdn_p, t_gdn_s, t_gdn_o, t_attn, t_shexp, t_taps, t_inj,
                    p_cold_exp, p_cold_mb, t_cold > 0 ? (p_cold_mb / t_cold) : 0.0, p_hit_pairs, p_cold_pairs);
        }
        // Update hit/lookup counters atomically on host roundtrip.
        int h_st[2];
        CU(cudaMemcpyAsync(h_st, stats, 2 * sizeof(int), cudaMemcpyDeviceToHost, stream));
        CU(cudaStreamSynchronize(stream));
        h_st[0] += total_hits;
        h_st[1] += total_lookups;
        CU(cudaMemcpyAsync(stats, h_st, 2 * sizeof(int), cudaMemcpyHostToDevice, stream));
        CU(cudaStreamSynchronize(stream));

        lanes = saved_lanes;
        prefix = saved_prefix;
        last = nullptr;
        pos += n;
        return n;
    }
#include "batch.cuh"
    int run(int id, int head) {
        if (pending) throw runtime_error("verification awaiting commit");
        if (pos >= ctx || id < 0 || id >= V)
            throw runtime_error("context exhausted or invalid token");
        if (!ensure_kv_for(pos + 1)) throw runtime_error("elastic KV growth failed");
        bool lg = pos >= 2048;
        auto &g = graphs[lg][head != 0];
        if (!g) {
            CU(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            forward(lg, head);
            cudaGraph_t graph;
            CU(cudaStreamEndCapture(stream, &graph));
            auto result = cudaGraphInstantiate(&g, graph, 0);
            CU(cudaGraphDestroy(graph));
            CU(result);
        }
        ++clock;
        CU(cudaMemcpyAsync(epoch, &clock, sizeof(int), cudaMemcpyHostToDevice, stream));
        CU(cudaMemcpyAsync(in, &id, sizeof(int), cudaMemcpyHostToDevice, stream));
        CU(cudaMemcpyAsync(step, &pos, sizeof(int), cudaMemcpyHostToDevice, stream));
        CU(cudaGraphLaunch(g, stream));
        int *ret=host_ids;
        if (head)
            CU(cudaMemcpyAsync(ret, answer, 1025*sizeof(int), cudaMemcpyDeviceToHost, stream));
        wait_target();
        if (dmtp.active) {
            if (pos > 0 && dmtp.has_valid_h) dmtp_ring_ingest_one(id, dmtp.h_prev, pos);
            CU(cudaMemcpyAsync(dmtp.h_prev, dmtp_h_buf, E * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            CU(cudaStreamSynchronize(stream));
            dmtp.has_valid_h = true;
            dmtp.h_pos_synced = pos + 1;
            if (dmtp.use_proxy && id >= dmtp.base_rows) dmtp.note_ctx_token(id, wt("output.weight"), stream);
        }
        pos++;
        if (head && (ret[1024] < 0 || ret[1024] >= 1024 || ret[ret[1024]] < 0 || ret[ret[1024]] >= V))
            throw runtime_error("invalid LM head result");
        return head ? ret[ret[1024]] : 0;
    }
    void sample_filter(int rows, float temp, float min_p, int need_sum,
                       int *counts, float *sums, int *ids_out, float *vals_out) {
        if (rows < 1 || rows > B || !(temp > 0.f) || !(min_p > 0.f) || min_p > 1.f)
            throw runtime_error("invalid sample_filter request");
        CU(cudaMemsetAsync(sample_counts, 0, rows * sizeof(int), stream));
        if (need_sum)
            CU(cudaMemsetAsync(sample_sums, 0, rows * sizeof(float), stream));
        filter_minp<<<dim3(256, rows), 256, 0, stream>>>(
            tmp + size_t(rows) * P, answer, 1.f / temp, logf(min_p), need_sum,
            sample_counts, sample_sums, sample_ids, sample_vals);
        CU(cudaMemcpyAsync(host_sample->counts, sample_counts, rows * sizeof(int), cudaMemcpyDeviceToHost, stream));
        if (need_sum)
            CU(cudaMemcpyAsync(host_sample->sums, sample_sums, rows * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CU(cudaMemcpyAsync(host_sample->ids, sample_ids, rows * SAMPLE_CAP * sizeof(int), cudaMemcpyDeviceToHost, stream));
        CU(cudaMemcpyAsync(host_sample->vals, sample_vals, rows * SAMPLE_CAP * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CU(cudaStreamSynchronize(stream));
        memcpy(counts, host_sample->counts, rows * sizeof(int));
        if (need_sum && sums) memcpy(sums, host_sample->sums, rows * sizeof(float));
        memcpy(ids_out, host_sample->ids, rows * SAMPLE_CAP * sizeof(int));
        memcpy(vals_out, host_sample->vals, rows * SAMPLE_CAP * sizeof(float));
    }
    int snapshot(int slot) {
        if (slot < 0 || slot >= MAX_SNAPS || pending || pos <= 0)
            throw runtime_error("invalid prefix snapshot request");
        CU(cudaStreamSynchronize(stream));
        PrefixSnap &s = snaps[slot];
        int ssm_layers = 0;
        for (const auto &z : l) if (z.state) ++ssm_layers;
        s.ssm.resize(size_t(ssm_layers) * (HIST + STATE));
        size_t off = 0;
        for (const auto &z : l) {
            if (!z.state) continue;
            CU(cudaMemcpy(s.ssm.data() + off, z.hist, HIST * sizeof(float), cudaMemcpyDeviceToHost));
            off += HIST;
            CU(cudaMemcpy(s.ssm.data() + off, z.state, STATE * sizeof(float), cudaMemcpyDeviceToHost));
            off += STATE;
        }
        if (draft) {
            size_t rows = size_t(min(pos, 4096));
            s.dkv_swa.resize(4 * rows * 2048);
            for (int i = 0; i < 4; ++i)
                CU(cudaMemcpy(s.dkv_swa.data() + size_t(i) * rows * 2048, dkv[i],
                              rows * 2048 * sizeof(half), cudaMemcpyDeviceToHost));
            if (mixed_draft) {
                s.dkv_recent.resize(rows * DKV4_Q8_BYTES);
                CU(cudaMemcpy(s.dkv_recent.data(),dkv4_q8,s.dkv_recent.size(),cudaMemcpyDeviceToHost));
            }
            if(mtp_prev){
                s.mtp_previous.resize(E);
                CU(cudaMemcpy(s.mtp_previous.data(),mtp_prev,E*sizeof(float),cudaMemcpyDeviceToHost));
            }
            s.dmap.resize(EXTRA);
            CU(cudaMemcpy(s.dmap.data(), draft_map, EXTRA * sizeof(int), cudaMemcpyDeviceToHost));
        }
        s.pos = pos;
        s.valid = true;
        return pos;
    }
    int restore(int slot) {
        if (slot < 0 || slot >= MAX_SNAPS || !snaps[slot].valid)
            throw runtime_error("prefix snapshot unavailable");
        CU(cudaStreamSynchronize(stream));
        CU(cudaStreamSynchronize(transfer));
        const PrefixSnap &s = snaps[slot];
        if (!ensure_kv_for(s.pos)) throw runtime_error("elastic KV restore failed");
        size_t off = 0;
        for (auto &z : l) {
            if (!z.state) continue;
            CU(cudaMemcpy(z.hist, s.ssm.data() + off, HIST * sizeof(float), cudaMemcpyHostToDevice));
            off += HIST;
            CU(cudaMemcpy(z.state, s.ssm.data() + off, STATE * sizeof(float), cudaMemcpyHostToDevice));
            off += STATE;
        }
        if (draft) {
            size_t rows = size_t(min(s.pos, 4096));
            for (int i = 0; i < 4; ++i)
                CU(cudaMemcpy(dkv[i], s.dkv_swa.data() + size_t(i) * rows * 2048,
                              rows * 2048 * sizeof(half), cudaMemcpyHostToDevice));
            if (mixed_draft)
                CU(cudaMemcpy(dkv4_q8,s.dkv_recent.data(),rows*DKV4_Q8_BYTES,cudaMemcpyHostToDevice));
            if(mtp_prev)
                CU(cudaMemcpy(mtp_prev,s.mtp_previous.data(),E*sizeof(float),cudaMemcpyHostToDevice));
            if (s.dmap.size() == EXTRA)
                CU(cudaMemcpy(draft_map, s.dmap.data(), EXTRA * sizeof(int), cudaMemcpyHostToDevice));
        }
        pos = s.pos;
        pending = 0;
        int prev = max(0, pos - 1);
        CU(cudaMemcpy(step, &prev, sizeof(int), cudaMemcpyHostToDevice));
        CU(cudaMemset(stats, 0, 3 * sizeof(int)));
        // Invalidate any deeper snapshot whose append-only KV tail will be overwritten.
        for (int k = 0; k < MAX_SNAPS; ++k) {
            if (k != slot && snaps[k].valid && snaps[k].pos > pos)
                snaps[k].valid = false;
        }
        if (clock > (1 << 28)) {
            clock = 0;
            for (auto &z : l) {
                if (z.cache.reuse) CU(cudaMemset(z.cache.reuse, 0, 512 * sizeof(int)));
                if (z.cache.count) CU(cudaMemset(z.cache.age, 0, z.cache.count * sizeof(int)));
            }
        }
        CU(cudaDeviceSynchronize());
        return pos;
    }
    void reset() {
        pos = pending = clock = 0;
        if(hints) CU(cudaMemset(hints,0,sizeof(DraftHint)));
        for (auto &s : snaps) s.valid = false;
        CU(cudaMemset(stats, 0, 3*sizeof(int)));
        for (auto &z : l) {
            if (z.state) {
                CU(cudaMemset(z.state, 0, 24 * 64 * 128 * sizeof(float)));
                CU(cudaMemset(z.hist, 0, 3 * C * sizeof(float)));
            }
            if (z.cache.reuse) CU(cudaMemset(z.cache.reuse,0,512*sizeof(int)));
            if (z.cache.heat) CU(cudaMemset(z.cache.heat,0,512*sizeof(int)));
            if (z.cache.count)
                CU(cudaMemset(z.cache.age, 0, z.cache.count * sizeof(int)));
        }
        CU(cudaDeviceSynchronize());
        if (elastic_kv) {
            kv_arena.shrink_with(min(4096, ctx), [&](wizza::vmm::DriverApi::Handle h) {
                return elastic_pool && pool_arena.give_chunk(h);
            });
            restore_pool_after_kv();
        }
        if (dmtp.active) {
            dmtp.has_valid_h = false;
            dmtp.h_pos_synced = 0;
            dmtp.h_last_draft_len = 0;
            CU(cudaMemset(dmtp.h_prev, 0, E * sizeof(float)));
            CU(cudaMemset(dmtp.kv_ring, 0, size_t(dmtp.ring_cap) * DMTP_KV_Q8_BYTES));
        }
        seq_slots[0].pos = 0;
    }
    size_t slot_kv_row_bytes() const {
        return kv_q4 ? TARGET_KV_Q4_BYTES : (kv_q8 ? TARGET_KV_Q8_BYTES : (640 * sizeof(half)));
    }
    bool slot_ensure_kv(int s, int want_pos) {
        if (s == 0) return ensure_kv_for(want_pos);
        auto &sl = seq_slots[s];
        if (!sl.allocated) return false;
        if (sl.own_kv_vmm) {
            return sl.kv_arena.ensure_with(size_t(want_pos), 0, []() { return wizza::vmm::DriverApi::Handle(0); });
        }
        return want_pos <= ctx;
    }
    void slot_swap_with_l(int s) {
        if (s == 0) return;
        auto &sl = seq_slots[s];
        for (int i = 0; i < 40; ++i) {
            if (l[i].state) {
                std::swap(l[i].state, sl.state[i]);
                std::swap(l[i].hist, sl.hist[i]);
            } else {
                byte_t *&lp = kv_q4 ? l[i].kv_q4 : (kv_q8 ? l[i].kv_q8 : reinterpret_cast<byte_t *&>(l[i].kv));
                std::swap(lp, sl.kv_raw[i]);
            }
        }
        std::swap(pos, sl.pos);
    }
    int set_slots(int n_slots) {
        n_slots = max(1, min(NEMO_MAX_SLOTS, n_slots));
        if (park_arena.budget_bytes == 0) {
            size_t pmib = 2048;
            if (const char *ev = getenv("WIZZA_NEMO_PARK_MIB")) pmib = size_t(max(0, atoi(ev)));
            park_arena.configure(pmib);
        }
        seq_slots[0].allocated = true;
        seq_slots[0].pos = pos;
        if (n_slots > 1) {
            if (!d_row_slot) CU(cudaMalloc(&d_row_slot, NEMO_MAX_SLOTS * sizeof(int)));
            if (!d_row_pos) CU(cudaMalloc(&d_row_pos, NEMO_MAX_SLOTS * sizeof(int)));
            const size_t row_b = slot_kv_row_bytes();
            for (int s = 1; s < n_slots; ++s) {
                auto &sl = seq_slots[s];
                if (sl.allocated) continue;
                bool use_vmm = elastic_kv && sl.kv_arena.init(cur_dev_id, size_t(ctx));
                sl.own_kv_vmm = use_vmm;
                sl.own_kv_static = !use_vmm;
                for (int i = 0; i < 40; ++i) {
                    if (l[i].state) {
                        CU(cudaMalloc(&sl.state[i], size_t(STATE) * sizeof(float)));
                        CU(cudaMalloc(&sl.hist[i], size_t(3 * C) * sizeof(float)));
                        CU(cudaMemset(sl.state[i], 0, size_t(STATE) * sizeof(float)));
                        CU(cudaMemset(sl.hist[i], 0, size_t(3 * C) * sizeof(float)));
                    } else if (use_vmm) {
                        sl.kv_raw[i] = static_cast<byte_t *>(sl.kv_arena.add_region(row_b, size_t(ctx)));
                        if (!sl.kv_raw[i]) throw runtime_error("slot VMM KV reserve failed");
                    } else {
                        CU(cudaMalloc(&sl.kv_raw[i], size_t(ctx) * row_b));
                    }
                }
                sl.pos = 0;
                sl.allocated = true;
            }
        }
        max_slots = n_slots;
        return max_slots;
    }
    void slot_discard(int s) {
        if (s < 0 || s >= max_slots) throw runtime_error("invalid slot");
        CU(cudaStreamSynchronize(stream));
        if (s == 0) {
            reset();
            return;
        }
        auto &sl = seq_slots[s];
        for (int i = 0; i < 40; ++i) {
            if (sl.state[i]) {
                CU(cudaMemset(sl.state[i], 0, size_t(STATE) * sizeof(float)));
                CU(cudaMemset(sl.hist[i], 0, size_t(3 * C) * sizeof(float)));
            }
        }
        if (sl.own_kv_vmm) {
            sl.kv_arena.shrink_with(0, [](wizza::vmm::DriverApi::Handle) { return false; });
        }
        sl.pos = 0;
    }
    int configure_peer_pool(int dev1, bool auto_swap, bool allow_p2p) {
        if (dev1 < 0) {
            peer_pool.release();
            for (int i = 0; i < 40; ++i) l[i].cache.peer_own = nullptr;
            return 0;
        }
        vector<size_t> up_b(40, 0), dn_b(40, 0);
        vector<const byte_t *> h_up(40, nullptr), h_dn(40, nullptr);
        vector<float> heat_prior(40 * 512, 1.0f);
        for (int i = 0; i < 40; ++i) {
            if (l[i].cache.count <= 0) continue;
            string pfx = "blk." + to_string(i) + ".";
            auto iu = model.find(pfx + "ffn_up_exps.weight");
            auto id = model.find(pfx + "ffn_down_exps.weight");
            if (iu == model.end() || id == model.end() || iu->second.file_backed || id->second.file_backed) continue;
            auto hu = host_expert.find(pfx + "ffn_up_exps.weight");
            auto hd = host_expert.find(pfx + "ffn_down_exps.weight");
            if (hu == host_expert.end() || hd == host_expert.end()) continue;
            up_b[i] = size_t(iu->second.bytes) * F;
            dn_b[i] = size_t(id->second.bytes) * D;
            h_up[i] = hu->second;
            h_dn[i] = hd->second;
        }
        int n = peer_pool.init_from_host(cur_dev_id, dev1, auto_swap, allow_p2p, up_b, dn_b, h_up, h_dn, heat_prior);
        if (peer_pool.active && peer_pool.d_own0) {
            for (int i = 0; i < 40; ++i)
                l[i].cache.peer_own = (l[i].cache.count > 0) ? (peer_pool.d_own0 + i * 512) : nullptr;
        } else {
            for (int i = 0; i < 40; ++i) l[i].cache.peer_own = nullptr;
        }
        return n;
    }
    void forward_slotted(const int *slot_ids, const int *tok_ids, int n_rows, int *best_out, float *logits_out) {
        if (pending || n_rows < 1 || n_rows > max_slots || n_rows > NEMO_MAX_SLOTS)
            throw runtime_error("invalid slot_step_batch request");
        seq_slots[0].pos = pos;
        // Solo slot-0 fast path -> exact existing CUDA-graphed run() with zero overhead!
        if (n_rows == 1 && slot_ids[0] == 0) {
            bool want_head = (best_out != nullptr || logits_out != nullptr);
            int tok = run(tok_ids[0], want_head ? 1 : 0);
            seq_slots[0].pos = pos;
            if (best_out) best_out[0] = tok;
            if (logits_out) CU(cudaMemcpy(logits_out, tmp + P, size_t(V) * sizeof(float), cudaMemcpyDeviceToHost));
            return;
        }
        if (n_rows > prefill_max && n_rows > width_max)
            throw runtime_error("slot batch exceeds allocated scratch rows");
        int row_pos[NEMO_MAX_SLOTS]{};
        for (int r = 0; r < n_rows; ++r) {
            int s = slot_ids[r];
            if (s < 0 || s >= max_slots || !seq_slots[s].allocated) throw runtime_error("slot not active");
            if (tok_ids[r] < 0 || tok_ids[r] >= V) throw runtime_error("invalid slot token");
            row_pos[r] = seq_slots[s].pos;
            if (row_pos[r] >= ctx) throw runtime_error("slot context exhausted");
            if (!slot_ensure_kv(s, row_pos[r] + 1)) throw runtime_error("slot KV growth failed");
        }
        CU(cudaStreamSynchronize(stream));
        CU(cudaStreamSynchronize(transfer));
        const int saved_lanes = lanes;
        const string saved_prefix = prefix;
        lanes = n_rows;
        last = nullptr;
        auto T = [&](int k) { return tmp + size_t(k) * P * lanes; };
        ++clock;
        CU(cudaMemcpyAsync(epoch, &clock, sizeof(int), cudaMemcpyHostToDevice, stream));
        CU(cudaMemcpyAsync(in, tok_ids, size_t(n_rows) * sizeof(int), cudaMemcpyHostToDevice, stream));
        int max_rp = 0;
        for (int r = 0; r < n_rows; ++r) max_rp = max(max_rp, row_pos[r]);
        CU(cudaMemcpyAsync(step, &max_rp, sizeof(int), cudaMemcpyHostToDevice, stream));
        CU(cudaMemcpyAsync(d_row_slot, slot_ids, size_t(n_rows) * sizeof(int), cudaMemcpyHostToDevice, stream));
        CU(cudaMemcpyAsync(d_row_pos, row_pos, size_t(n_rows) * sizeof(int), cudaMemcpyHostToDevice, stream));
        prefix = "";
        W tok_w = wt("token_embd.weight");
        if (tok_w.type == 8) embed<<<grid(12), 256, 0, stream>>>(tok_w, in, st);
        else embed_any<<<grid(12), 256, 0, stream>>>(tok_w, in, st, 3);

        for (int i = 0; i < 40; ++i) {
            prefix = "blk." + to_string(i) + ".";
            Layer &z = l[i];
            bool moe = z.cache.count > 0;
            // Phase A: route MoE experts and overlap PCIe DMA fetch on `transfer` with GDN/Attn + shexp!
            if (moe) {
                W up = wt("ffn_up_exps.weight"), dn = wt("ffn_down_exps.weight");
                bool need_q0 = uses_act(wt("ffn_gate_inp.weight")) || uses_act(wt("ffn_latent_down.weight"));
                read("hc_moe_read", "ffn_pre_exp_norm", T(0), P, need_q0);
                mm("ffn_gate_inp", T(0), T(1), 0, 0, stream);
                route<<<grid(1), 32, 0, stream>>>(T(1), f("exp_probs_b.bias"), ids, weights);
                CU(cudaEventRecord(route_ready, stream));
                CU(cudaStreamWaitEvent(transfer, route_ready, 0));
                if (z.cache.count <= 128)
                    select_batch<128><<<1, 128, 0, transfer>>>(z.cache, ids, dest, miss, epoch, stats, lanes * K, step, false, 0, nullptr, nullptr, up.bytes * F, up.bytes * F + dn.bytes * D);
                else if (z.cache.count <= 256)
                    select_batch<256><<<1, 256, 0, transfer>>>(z.cache, ids, dest, miss, epoch, stats, lanes * K, step, false, 0, nullptr, nullptr, up.bytes * F, up.bytes * F + dn.bytes * D);
                else
                    select_batch<512><<<1, 512, 0, transfer>>>(z.cache, ids, dest, miss, epoch, stats, lanes * K, step, false, 0, nullptr, nullptr, up.bytes * F, up.bytes * F + dn.bytes * D);
                fetch<<<grid(8, K), 256, 0, transfer>>>(z.cache, up.p, dn.p, int(up.bytes * F), int(dn.bytes * D), ids, dest, miss, slots);
                CU(cudaEventRecord(experts_ready, transfer));
                mm("ffn_latent_down", T(0), T(2));
            }
            // Phase B: GDN / Attention mixer on `stream` (uses T(3..9); T(2) untouched) while PCIe DMA runs.
            last = nullptr;
            SlottedPtrs sp{};
            for (int s = 0; s < max_slots; ++s) {
                if (z.state) {
                    sp.state[s] = (s == 0) ? z.state : seq_slots[s].state[i];
                    sp.hist[s] = (s == 0) ? z.hist : seq_slots[s].hist[i];
                } else {
                    sp.kv[s] = (s == 0)
                        ? (kv_q4 ? z.kv_q4 : (kv_q8 ? z.kv_q8 : reinterpret_cast<byte_t *>(z.kv)))
                        : seq_slots[s].kv_raw[i];
                }
            }
            if (z.state) {
                bool need_q = uses_act(wt("attn_q.weight")) || uses_act(wt("attn_k.weight")) ||
                              uses_act(wt("attn_v.weight")) || uses_act(wt("attn_gate.weight")) ||
                              uses_act(wt("ssm_alpha.weight")) || uses_act(wt("ssm_beta.weight"));
                read("hc_attn_read", "attn_norm", T(3), P, need_q);
                mm("attn_q", T(3), T(4), 0, 0, stream);
                mm("attn_k", T(3), T(4) + 3072, 0, 0, stream);
                mm("attn_v", T(3), T(4) + 12288, 0, 0, stream);
                mm("attn_gate", T(3), T(5), 0, 0, stream);
                mm("ssm_alpha", T(3), T(6), 0, 0, stream);
                mm("ssm_beta", T(3), T(7), 0, 0, stream);
                conv_l2_slotted<<<dim3(132, 1, n_rows), 128, 0, stream>>>(T(4), sp, f("ssm_conv1d.weight"), d_row_slot, n_rows);
                gdp_slotted<<<dim3(8, 24, n_rows), 256, 0, stream>>>(sp, T(4), T(6), T(7), f("ssm_a.weight"), f("ssm_dt.bias"), T(8), d_row_slot, n_rows);
                gated<<<grid(24), 64, 0, stream>>>(T(8), T(5), f("ssm_norm.weight"));
            } else {
                bool need_q = uses_act(wt("attn_q.weight")) || uses_act(wt("attn_k.weight")) ||
                              uses_act(wt("attn_v.weight")) || uses_act(wt("indexer.attn_k.weight"));
                read("hc_attn_read", "attn_norm", T(3), P, need_q);
                mm("attn_q", T(3), T(4), 0, 0, stream);
                mm("attn_k", T(3), T(5), 0, 0, stream);
                mm("attn_v", T(3), T(6), 0, 0, stream);
                mm("indexer.attn_k", T(3), T(7), 0, 0, stream);
                last = need_q ? T(3) : nullptr;
                norm<<<grid(1), 128, 0, stream>>>(T(7), nullptr, f("indexer.k_norm.weight"), T(9), 128, 1e-6f, f("indexer.k_norm.bias"));
                if (kv_q4) {
                    append_q4_slotted<<<dim3(1, 1, n_rows), 256, 0, stream>>>(sp, T(5), T(6), T(9), d_row_slot, d_row_pos);
                    attend_q4_slotted<<<dim3(16, 1, n_rows), 256, 0, stream>>>(sp, T(4), T(8), d_row_slot, d_row_pos);
                } else if (kv_q8) {
                    append_q8_slotted<<<dim3(1, 1, n_rows), 256, 0, stream>>>(sp, T(5), T(6), T(9), d_row_slot, d_row_pos);
                    attend_q8_slotted<<<dim3(16, 1, n_rows), 256, 0, stream>>>(sp, T(4), T(8), d_row_slot, d_row_pos);
                } else {
                    append_f16_slotted<<<dim3(1, 1, n_rows), 256, 0, stream>>>(sp, T(5), T(6), T(9), d_row_slot, d_row_pos);
                    attend_f16_slotted<<<dim3(16, 1, n_rows), 256, 0, stream>>>(sp, T(4), T(8), d_row_slot, d_row_pos);
                }
            }
            mm("attn_output", T(8), T(9));
            write("hc_attn", T(9));
            // Phase C: Shared / dense FFN (uses T(3..5)) still overlapping `transfer`.
            bool has_ffn = model.count(prefix + "ffn_norm.weight") > 0;
            if (has_ffn) {
                string tag = moe ? "_shexp" : "";
                bool q_up = uses_act(wt("ffn_up" + tag + ".weight"));
                read("hc_ffn_read", "ffn_norm", T(3), P, q_up);
                mm("ffn_up" + tag, T(3), T(4));
                bool q_dn = uses_act(wt("ffn_down" + tag + ".weight"));
                int nact = wt("ffn_up" + tag + ".weight").m / 256;
                if (q_dn) { act_quant<<<grid(nact), 256, 0, stream>>>(T(4), quantbuf); last = T(4); }
                else act<<<grid(nact), 256, 0, stream>>>(T(4));
                mm("ffn_down" + tag, T(4), T(5));
            }
            // Phase D: Wait for cold expert PCIe fetches and compute routed experts (uses T(2, 6, 7, 9, 10)).
            if (moe) {
                W dn = wt("ffn_down_exps.weight");
                CU(cudaStreamWaitEvent(stream, experts_ready, 0));
                last = nullptr;
                if (lanes > 1) build_exp_groups<<<1, 128, 0, stream>>>(slots, lanes, exp_groups);
                mm("ffn_up_exps", T(2), T(6), 1);
                if (uses_act(dn)) { act_quant<<<grid(K * F / 256), 256, 0, stream>>>(T(6), quantbuf); last = T(6); }
                else act<<<grid(K * F / 256), 256, 0, stream>>>(T(6));
                mm("ffn_down_exps", T(6), T(7), 2);
                bool q_lu = uses_act(wt("ffn_latent_up.weight"));
                reduce_norm_quant<<<dim3(1, 1, lanes), 256, 0, stream>>>(T(7), weights, f("ffn_routed_norm.weight"), T(9), q_lu ? quantbuf : nullptr);
                last = q_lu ? T(9) : nullptr;
                mm("ffn_latent_up", T(9), T(10));
            }
            // Phase E: Fold shared + routed FFN back into residual stream.
            if (has_ffn) {
                write("hc_ffn", T(5), moe ? T(10) : nullptr);
            }
        }
        last = nullptr;
        if (best_out || logits_out) {
            prefix = "";
            read("hc_head_read", "output_norm", T(0));
            mm("output", T(0), T(1));
            top<<<grid(1024), 256, 0, stream>>>(T(1), answer, T(6), V);
            top<<<grid(1), 1024, 0, stream>>>(T(6), answer + 1024, nullptr, 1024);
            CU(cudaMemcpyAsync(host_ids, answer, size_t(n_rows) * 1025 * sizeof(int), cudaMemcpyDeviceToHost, stream));
            bool use_hs = (logits_out != nullptr && host_scores != nullptr && n_rows <= B);
            if (logits_out)
                CU(cudaMemcpyAsync(use_hs ? host_scores : logits_out, T(1), size_t(n_rows) * V * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CU(cudaStreamSynchronize(stream));
            if (use_hs) memcpy(logits_out, host_scores, size_t(n_rows) * V * sizeof(float));
            if (best_out) {
                for (int r = 0; r < n_rows; ++r) {
                    int *a = host_ids + r * 1025;
                    if (a[1024] < 0 || a[1024] >= 1024 || a[a[1024]] < 0 || a[a[1024]] >= V)
                        throw runtime_error("invalid slotted LM head result");
                    best_out[r] = a[a[1024]];
                }
            }
        } else {
            CU(cudaStreamSynchronize(stream));
        }
        for (int r = 0; r < n_rows; ++r) {
            int s = slot_ids[r];
            seq_slots[s].pos++;
            if (s == 0) pos = seq_slots[0].pos;
        }
        lanes = saved_lanes;
        prefix = saved_prefix;
        last = nullptr;
    }
    int slot_prefill(int s, const int *input_ids, int n) {
        if (s < 0 || s >= max_slots || !seq_slots[s].allocated || n < 1 || n > ctx)
            throw runtime_error("invalid slot_prefill request");
        slot_discard(s);
        if (!slot_ensure_kv(s, n)) throw runtime_error("slot KV growth failed");
        int out_tok = 0;
        if (s == 0) {
            int j = 0;
            while (j < n - 1) {
                int rem = (n - 1) - j;
                if (j < 2048) rem = min(rem, 2048 - j);
                if (stream_pf_max >= 64 && rem >= 64) {
                    int take = min(stream_pf_max, rem);
                    if (prefill_stream(input_ids + j, take) == take) { j += take; continue; }
                }
                run(input_ids[j++], 0);
            }
            out_tok = run(input_ids[n - 1], 1);
            seq_slots[0].pos = pos;
            return out_tok;
        }
        int j = 0;
        if (stream_pf_max >= 64 && n - 1 >= 64) {
            bool saved_ekv = elastic_kv;
            elastic_kv = false;
            slot_swap_with_l(s);
            while (j < n - 1) {
                int rem = (n - 1) - j;
                if (j < 2048) rem = min(rem, 2048 - j);
                if (rem >= 64) {
                    int take = min(stream_pf_max, rem);
                    if (prefill_stream(input_ids + j, take) == take) { j += take; continue; }
                }
                break;
            }
            slot_swap_with_l(s);
            elastic_kv = saved_ekv;
        }
        for (; j < n - 1; ++j) forward_slotted(&s, &input_ids[j], 1, nullptr, nullptr);
        forward_slotted(&s, &input_ids[n - 1], 1, &out_tok, nullptr);
        return out_tok;
    }
    uint64_t slot_park(int s, const int *tokens, int n_tok) {
        if (s < 0 || s >= max_slots || !seq_slots[s].allocated || n_tok <= 0) return 0;
        int cur_pos = (s == 0) ? pos : seq_slots[s].pos;
        if (cur_pos <= 0) return 0;
        CU(cudaStreamSynchronize(stream));
        int ssm_layers = 0, attn_layers = 0;
        for (int i = 0; i < 40; ++i) {
            if (l[i].state) ++ssm_layers;
            else ++attn_layers;
        }
        const size_t row_b = slot_kv_row_bytes();
        std::vector<uint8_t> ssm_blob(size_t(ssm_layers) * (HIST + STATE) * sizeof(float));
        std::vector<uint8_t> kv_blob(size_t(attn_layers) * size_t(cur_pos) * row_b);
        size_t s_off = 0, k_off = 0;
        for (int i = 0; i < 40; ++i) {
            if (l[i].state) {
                float *h_p = (s == 0) ? l[i].hist : seq_slots[s].hist[i];
                float *s_p = (s == 0) ? l[i].state : seq_slots[s].state[i];
                CU(cudaMemcpy(ssm_blob.data() + s_off, h_p, size_t(HIST) * sizeof(float), cudaMemcpyDeviceToHost));
                s_off += size_t(HIST) * sizeof(float);
                CU(cudaMemcpy(ssm_blob.data() + s_off, s_p, size_t(STATE) * sizeof(float), cudaMemcpyDeviceToHost));
                s_off += size_t(STATE) * sizeof(float);
            } else {
                const byte_t *kv_p = (s == 0)
                    ? (kv_q4 ? l[i].kv_q4 : (kv_q8 ? l[i].kv_q8 : reinterpret_cast<const byte_t *>(l[i].kv)))
                    : seq_slots[s].kv_raw[i];
                CU(cudaMemcpy(kv_blob.data() + k_off, kv_p, size_t(cur_pos) * row_b, cudaMemcpyDeviceToHost));
                k_off += size_t(cur_pos) * row_b;
            }
        }
        std::vector<int> tv(tokens, tokens + n_tok);
        return park_arena.park(std::move(tv), cur_pos, std::move(ssm_blob), std::move(kv_blob));
    }
    int slot_restore(int s, uint64_t park_id) {
        if (s < 0 || s >= max_slots || !seq_slots[s].allocated) return -1;
        wizza::sched::ParkedConversation pc;
        if (!park_arena.take(park_id, pc)) return -1;
        if (pc.pos > ctx || !slot_ensure_kv(s, pc.pos)) return -1;
        CU(cudaStreamSynchronize(stream));
        const size_t row_b = slot_kv_row_bytes();
        size_t s_off = 0, k_off = 0;
        for (int i = 0; i < 40; ++i) {
            if (l[i].state) {
                float *h_p = (s == 0) ? l[i].hist : seq_slots[s].hist[i];
                float *s_p = (s == 0) ? l[i].state : seq_slots[s].state[i];
                CU(cudaMemcpy(h_p, pc.ssm_blob.data() + s_off, size_t(HIST) * sizeof(float), cudaMemcpyHostToDevice));
                s_off += size_t(HIST) * sizeof(float);
                CU(cudaMemcpy(s_p, pc.ssm_blob.data() + s_off, size_t(STATE) * sizeof(float), cudaMemcpyHostToDevice));
                s_off += size_t(STATE) * sizeof(float);
            } else {
                byte_t *kv_p = (s == 0)
                    ? (kv_q4 ? l[i].kv_q4 : (kv_q8 ? l[i].kv_q8 : reinterpret_cast<byte_t *>(l[i].kv)))
                    : seq_slots[s].kv_raw[i];
                CU(cudaMemcpy(kv_p, pc.kv_blob.data() + k_off, size_t(pc.pos) * row_b, cudaMemcpyHostToDevice));
                k_off += size_t(pc.pos) * row_b;
            }
        }
        seq_slots[s].pos = pc.pos;
        if (s == 0) {
            pos = pc.pos;
            pending = 0;
            int prev = max(0, pos - 1);
            CU(cudaMemcpy(step, &prev, sizeof(int), cudaMemcpyHostToDevice));
        }
        return pc.pos;
    }
};
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
static thread_local string error;
#define TRY(...)                                                                                             \
    try {                                                                                                    \
        __VA_ARGS__;                                                                                         \
    } catch (const exception &e) {                                                                           \
        error = e.what();                                                                                    \
        return -1;                                                                                           \
    }
API const char *nc_error() { return error.c_str(); }
API Engine *nc_open() { return new Engine; }
API void nc_close(Engine *p) { delete p; }
API int nc_add(Engine *p, const char *k, int ty, int n, int m, const void *data, size_t size, int expert) {
    TRY(p->add(k, ty, n, m, data, size, expert); return 0)
}
// The caller owns the read-only file mapping until nc_close has returned.
API int nc_add_file_expert(Engine *p, const char *k, int ty, int n, int m, const void *data, size_t size) {
    TRY(p->add(k,ty,n,m,data,size,true,true); return 0)
}
API size_t nc_cache(Engine *p) { return p->cache_bytes; }
API int nc_logits(Engine *p, float *out) {
    TRY(CU(cudaMemcpy(out, p->tmp + 65536, V * sizeof(float), cudaMemcpyDeviceToHost)); return 0)
}
API int nc_logits_row(Engine *p, int rows, int row, float *out) {
    if (rows < 1 || rows > B || row < 0 || row >= rows) return -1;
    TRY(CU(cudaMemcpy(out, p->tmp + size_t(rows) * P + size_t(row) * V, V * sizeof(float), cudaMemcpyDeviceToHost)); return 0)
}
// Exact top-32 over the entire target vocabulary. No draft map, no
// softmax here. The caller keeps the same FP64 sampler and RNG sequence.
__global__ void rank_values(const float *logits,const int *ids,float *values) {
    int i=threadIdx.x+32*blockIdx.x;
    values[i]=logits[blockIdx.x*V+ids[i]];
}
API int nc_sample_rank(Engine *p, int rows, int *ids, float *values) {
    if(rows<1 || rows>B || !ids || !values) return -1;
    TRY(
        // Head input is dead once the graph has returned. Keep the target
        // logits intact at rows*P for full-row fallback on tied values.
        static_assert((V/32+V/1024)*sizeof(Key)<=P*sizeof(float));
        const float *logits=p->tmp+size_t(rows)*P;
        Key *a=reinterpret_cast<Key*>(p->tmp);
        Key *b=a+rows*(V/32);
        cudaStream_t stream=p->stream;
        draft_rank<true,V><<<dim3(V/1024,rows),128,0,stream>>>(logits,nullptr,a,nullptr);
        draft_rank<false,V/32><<<dim3(V/32768,rows),128,0,stream>>>(nullptr,a,b,nullptr);
        draft_rank<false,V/1024><<<dim3(1,rows),128,0,stream>>>(nullptr,b,nullptr,p->sample_ids);
        rank_values<<<rows,32,0,stream>>>(logits,p->sample_ids,p->sample_vals);
        size_t bytes=size_t(rows)*32*sizeof(int);
        CU(cudaMemcpyAsync(p->host_sample->ids,p->sample_ids,bytes,cudaMemcpyDeviceToHost,stream));
        CU(cudaMemcpyAsync(p->host_sample->vals,p->sample_vals,bytes,cudaMemcpyDeviceToHost,stream));
        p->wait_target();
        memcpy(ids,p->host_sample->ids,bytes);
        memcpy(values,p->host_sample->vals,bytes);
        return 0)
}
API int nc_sample_filter(Engine *p, int rows, float temp, float min_p, int need_sum,
                         int *counts, float *sums, int *ids_out, float *vals_out) {
    TRY(p->sample_filter(rows, temp, min_p, need_sum, counts, sums, ids_out, vals_out); return 0)
}
API int nc_nano_abi() {return 1;}
API int nc_max_draft() { return MAX_DRAFT; }
API int nc_width(Engine *p) { return p->width_max; }
API int nc_prefill_max(Engine *p) { return p->prefill_max; }
API int nc_stream_prefill_max(Engine *p) { return p->stream_pf_max; }
API int nc_kv_q8(Engine *p) { return p->kv_q8 ? 1 : 0; }
API int nc_kv_mode(Engine *p) { return p->kv_q4 ? 2 : (p->kv_q8 ? 1 : 0); }
API int nc_vmm_stats(Engine *p, size_t *kv_mapped, size_t *pool_mapped, size_t *borrowed_chunks, int *elastic_on) {
    if (!p) return -1;
    if (kv_mapped) *kv_mapped = p->elastic_kv ? p->kv_arena.mapped_bytes() : 0;
    if (pool_mapped) *pool_mapped = p->elastic_pool ? p->pool_arena.mapped_bytes() : p->cache_bytes;
    if (borrowed_chunks) *borrowed_chunks = p->elastic_kv ? p->kv_arena.borrowed_chunks() : 0;
    if (elastic_on) *elastic_on = (p->elastic_kv && p->elastic_pool) ? 1 : 0;
    return 0;
}
API size_t nc_reserve_vram(Engine *p, size_t reserve_mib) {
    if (!p) return 0;
    return p->reserve_vram(reserve_mib);
}
API int nc_prefill(Engine *p, const int *ids, int n) { TRY(return p->prefill_stream(ids, n)) }
API int nc_verify_max(Engine *p) { return p->verify_max; }
API int nc_pos(Engine *p) { return p->pos; }
API int nc_snapshot(Engine *p, int slot) { TRY(return p->snapshot(slot)) }
API int nc_restore(Engine *p, int slot) { TRY(return p->restore(slot)) }
API int nc_spare(Engine *p,size_t *bytes) {
    int count=0;
    *bytes=0;
    for(const auto &slot:p->spare_sizes) if(p->pos<slot.first) {
        count++;
        *bytes+=slot.second;
    }
    return count;
}
API int nc_io_readers(Engine *p) {return p->stage_stride ? int(p->io.workers.size())+1 : 0;}
API int nc_slots(Engine *p) { return p->actual_slots; }
API int nc_cpu_mode(Engine *p,int n) { TRY(return p->cpu_mode(n)) }
API int nc_cpu_count(Engine *p) {
    int v=0;
    TRY(CU(cudaMemcpy(&v,p->stats+2,sizeof(v),cudaMemcpyDeviceToHost));return v)
}
API int nc_layout(Engine *p,const int *priority) {
    if(p->routed) return -1;
    for(int i=0;i<40;i++) p->layout[i]=max(0,min(10000,priority[i]));
    return 0;
}
API int nc_fusion_plan(Engine *p,unsigned char *mask,int restore,float *samples){
    TRY(return p->fusion_plan(mask,restore!=0,samples))
}
API int nc_fused(Engine *p,int active) { TRY(return p->set_fused(active!=0)) }
API int nc_hints(Engine *p,unsigned *out) {
    if(!p->hints)return 0;
    TRY(CU(cudaMemcpy(out,&p->hints->attempts,3*sizeof(unsigned),cudaMemcpyDeviceToHost));return 1)
}
API int nc_joins(Engine *p, double *out) {
    if(!p->join_times) return 0;
    JoinTime data[40];
    TRY(CU(cudaMemcpy(data,p->join_times,sizeof(data),cudaMemcpyDeviceToHost));
        for(int i=0;i<40;++i) {
            out[i]=data[i].calls ? double(data[i].ns)/data[i].calls : 0.;
            out[i+40]=data[i].calls;
        }
        return 1)
}
API int nc_usage(Engine *p,int *out) {
    TRY(CU(cudaMemcpy(out,p->stats+3,80*sizeof(int),cudaMemcpyDeviceToHost));return 0)
}
API int nc_stats(Engine *p, int *out) {
    TRY(CU(cudaMemcpy(out, p->stats, 2*sizeof(int), cudaMemcpyDeviceToHost)); return 0)
}
API int nc_batch(Engine *p, int *input, int n, int verify, int *best, float *logits) {
    TRY(p->batch(input, n, verify, best, logits); return 0)
}
API int nc_commit(Engine *p, int n) { TRY(p->commit(n); return 0) }
API int nc_plan(Engine *p, int ctx, size_t size, int df) { TRY(p->plan(ctx, size, df); return 0) }
API int nc_mtp(Engine *p,int anchor) { TRY(return p->next_token(anchor)) }
API int nc_dmtp_enabled(Engine *p) { return (p && p->dmtp.active) ? 1 : 0; }
API int nc_dmtp_propose(Engine *p, int anchor, int *out, int max_d) { TRY(return p->dmtp_propose(anchor, out, max_d)) }
API int nc_dmtp_commit(Engine *p, int n_accepted) { (void)n_accepted; return (p && p->dmtp.active) ? p->pos : -1; }
API int nc_set_slots(Engine *p, int n_slots) { TRY(return p->set_slots(n_slots)) }
API int nc_slot_prefill(Engine *p, int slot, const int *ids, int n) { TRY(return p->slot_prefill(slot, ids, n)) }
API int nc_slot_step_batch(Engine *p, const int *slots_in, const int *toks, int n_rows, int *best, float *logits) {
    TRY(p->forward_slotted(slots_in, toks, n_rows, best, logits); return 0)
}
API uint64_t nc_slot_park(Engine *p, int slot, const int *tokens, int n_tok) {
    try { return p ? p->slot_park(slot, tokens, n_tok) : 0; } catch (...) { return 0; }
}
API int nc_slot_restore(Engine *p, int slot, uint64_t park_id) { TRY(return p->slot_restore(slot, park_id)) }
API int nc_slot_discard(Engine *p, int slot) { TRY(p->slot_discard(slot); return 0) }
API int nc_slot_pos(Engine *p, int slot) {
    if (!p || slot < 0 || slot >= p->max_slots) return -1;
    return slot == 0 ? p->pos : p->seq_slots[slot].pos;
}
API int nc_peer_config(Engine *p, int dev1, int auto_swap, int allow_p2p) {
    TRY(return p->configure_peer_pool(dev1, auto_swap != 0, allow_p2p != 0))
}
API int nc_tp_config(Engine *p, int dev0, int dev1, int allow_p2p) {
    TRY(
        if (dev0 < 0 || dev1 < 0 || dev0 == dev1) { p->tp2.release(); return 0; }
        return p->tp2.init(dev0, dev1, allow_p2p != 0) ? 2 : 0)
}
API int nc_predict(Engine *p,int anchor,int *out,int n) { TRY(return p->propose(anchor,out,n,true)) }
API int nc_propose(Engine *p, int anchor, int *out, int n) { TRY(p->propose(anchor, out, n); return n) }
API int nc_draft(Engine *p, int anchor, int *out) { TRY(p->propose(anchor, out, 3); return 3) }
API int nc_init(Engine *p, int n) { TRY(p->init(n); return 0) }
API int nc_run(Engine *p, int id, int head){TRY(return p -> run(id, head))}
#ifdef WIZZA_NEMO_TEST
API int nc_dmtp_rescore_probe(Engine *p, const float *h_host, const int *cands, int n_cand,
                              int *out_tok, float *out_prob) {
    if (!p || !cands || n_cand < 1 || n_cand > 64) return -1;
    TRY(
        const float *h_dev = p->dmtp_h_buf;
        float *tmp_h = nullptr;
        if (h_host) {
            CU(cudaMalloc(&tmp_h, E * sizeof(float)));
            CU(cudaMemcpy(tmp_h, h_host, E * sizeof(float), cudaMemcpyHostToDevice));
            h_dev = tmp_h;
        }
        int *dc = nullptr; int *dt = nullptr; float *dp = nullptr;
        CU(cudaMalloc(&dc, n_cand * sizeof(int)));
        CU(cudaMalloc(&dt, sizeof(int)));
        CU(cudaMalloc(&dp, sizeof(float)));
        CU(cudaMemcpy(dc, cands, n_cand * sizeof(int), cudaMemcpyHostToDevice));
        dmtp_rescore_exact<<<1, 256, 0, p->stream>>>(p->wt("output.weight"), h_dev, dc, n_cand, dt, dp);
        CU(cudaStreamSynchronize(p->stream));
        if (out_tok) CU(cudaMemcpy(out_tok, dt, sizeof(int), cudaMemcpyDeviceToHost));
        if (out_prob) CU(cudaMemcpy(out_prob, dp, sizeof(float), cudaMemcpyDeviceToHost));
        cudaFree(dc); cudaFree(dt); cudaFree(dp);
        if (tmp_h) cudaFree(tmp_h);
        return 0)
}
API int nc_tp2_loopback_probe(int T, int cols_a, int cols_b, int *out_ok, float *out_max_err) {
    TRY(return nemo_tp2_loopback_probe(T, cols_a, cols_b, out_ok, out_max_err))
}
API int nc_peer_pool_probe(int *out_dups, float *out_max_err, double *out_bw_gbps) {
    TRY(
        vector<size_t> exp_b(40, 1600ull << 10);
        vector<float> heat(40 * 512, 0.f);
        for (size_t i = 0; i < heat.size(); ++i)
            heat[i] = float(((i * 37u + 13u) % 997u) + 1u);
        auto pp = wizza::core_v3::PeerDisjointPlan::plan_peer_pool(40, 512, exp_b, heat, 4ull << 30);
        size_t caps[2] = {4ull << 30, 4ull << 30};
        auto ep = wizza::core_v3::PeerDisjointPlan::plan_ep2_balanced(40, 512, exp_b, heat, caps, 0.5);
        int dups = 0;
        if (pp.count[1] <= 0 || ep.count[0] <= 0 || ep.count[1] <= 0) dups += 1;
        // Simulate primary GPU cache honoring peer_own guard: zero duplicates allowed.
        vector<uint8_t> primary_cached(40 * 512, 0);
        int c0 = 0, c1 = 0;
        for (size_t i = 0; i < pp.owner.size(); ++i) {
            if (pp.owner[i] == 1) continue;
            primary_cached[i] = 1;
            if (pp.owner[i] == 1 && primary_cached[i]) ++dups;
        }
        for (size_t i = 0; i < ep.owner.size(); ++i) {
            if (ep.owner[i] == 0) ++c0;
            else if (ep.owner[i] == 1) ++c1;
        }
        if (c0 != ep.count[0] || c1 != ep.count[1] || c0 + c1 > 40 * 512) ++dups;

        constexpr int n_tok = 4;
        vector<float> h_parts(size_t(n_tok) * K * D), h_wts(size_t(n_tok) * K);
        vector<uint8_t> h_mask(size_t(n_tok) * K);
        vector<float> h_out(size_t(n_tok) * D, 0.f);
        for (size_t i = 0; i < h_parts.size(); ++i)
            h_parts[i] = float(int((i * 23u) % 401u) - 200) * 0.01f;
        for (int t = 0; t < n_tok; ++t) {
            for (int k = 0; k < K; ++k) {
                h_wts[t * K + k] = 0.05f + 0.02f * float((t * 3 + k) % 7);
                h_mask[t * K + k] = uint8_t(((t + k) % 3) != 0 ? 1 : 0);
            }
        }
        float *d_parts = nullptr, *d_wts = nullptr, *d_out = nullptr;
        uint8_t *d_mask = nullptr;
        CU(cudaMalloc(&d_parts, h_parts.size() * sizeof(float)));
        CU(cudaMalloc(&d_wts, h_wts.size() * sizeof(float)));
        CU(cudaMalloc(&d_mask, h_mask.size() * sizeof(uint8_t)));
        CU(cudaMalloc(&d_out, h_out.size() * sizeof(float)));
        CU(cudaMemcpy(d_parts, h_parts.data(), h_parts.size() * sizeof(float), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * sizeof(float), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(d_mask, h_mask.data(), h_mask.size() * sizeof(uint8_t), cudaMemcpyHostToDevice));
        peer_weighted_reduce_d<<<n_tok, 256>>>(d_parts, d_wts, d_mask, n_tok, d_out);
        CU(cudaGetLastError());
        CU(cudaDeviceSynchronize());
        CU(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
        cudaFree(d_parts); cudaFree(d_wts); cudaFree(d_mask); cudaFree(d_out);

        float max_err = 0.f;
        for (int t = 0; t < n_tok; ++t) {
            for (int d = 0; d < D; ++d) {
                float ref = 0.f;
                for (int k = 0; k < K; ++k) {
                    if (h_mask[t * K + k])
                        ref = fmaf(h_parts[(size_t(t) * K + k) * D + d], h_wts[t * K + k], ref);
                }
                max_err = max(max_err, fabsf(h_out[size_t(t) * D + d] - ref));
            }
        }
        int dev = 0;
        cudaGetDevice(&dev);
        auto pm = wizza::core_v3::probe_pcie_link(dev);
        if (out_dups) *out_dups = dups;
        if (out_max_err) *out_max_err = max_err;
        if (out_bw_gbps) *out_bw_gbps = pm.h2d_gbps;
        return (dups == 0 && max_err < 1e-5f && pm.h2d_gbps > 0.0) ? 0 : -1)
}
#include "fusion_probe.cuh"
__global__ void inspect_blocks(int ty,int bytes,const byte_t *src,float *out) {
    int j=blockIdx.x, i=threadIdx.x, n=width(ty);
    if(i<n) out[j*n+i]=coefficient(ty,src+bytes*j,i,n);
}
API int nc_decode_probe(int ty,int bytes,void *data,float *out) {
    TRY(Engine e;
        auto src=e.alloc<byte_t>(bytes*32);
        auto dest=e.alloc<float>(256*32,0);
        CU(cudaMemcpy(src,data,bytes*32,cudaMemcpyHostToDevice));
        inspect_blocks<<<32,256>>>(ty,bytes,src,dest);
        CU(cudaMemcpy(out,dest,256*32*sizeof(float),cudaMemcpyDeviceToHost));
        return 0)
}
API int nc_rank_probe(float *data,int *out) {
    TRY(Engine e;
        auto logits=e.alloc<float>(V*2);
        auto a=e.alloc<Key>(V/16);
        auto b=e.alloc<Key>(V/512);
        auto ids=e.alloc<int>(64);
        CU(cudaMemcpy(logits,data,V*2*sizeof(float),cudaMemcpyHostToDevice));
        draft_rank<true,V><<<dim3(V/1024,2),128>>>(logits,nullptr,a,nullptr);
        draft_rank<false,V/32><<<dim3(V/32768,2),128>>>(nullptr,a,b,nullptr);
        draft_rank<false,V/1024><<<dim3(1,2),128>>>(nullptr,b,nullptr,ids);
        CU(cudaMemcpy(out,ids,64*sizeof(int),cudaMemcpyDeviceToHost));
        return 0)
}
API int nc_reference_mm(int ty, int n, int m, void *w, int bytes, float *x, float *y) {
    TRY(Engine e; e.space=SIZE_MAX; CU(cudaStreamCreate(&e.stream));
        e.add("d.reference.weight",ty,n,m,w,bytes,false);
        auto a=e.alloc<float>(n); auto b=e.alloc<float>(m);
        CU(cudaMemcpy(a,x,n*4,cudaMemcpyHostToDevice));
        generic<<<(m+7)/8,256,0,e.stream>>>(e.wt("d.reference.weight"),a,b,n,nullptr);
        CU(cudaStreamSynchronize(e.stream));
        CU(cudaMemcpy(y,b,m*4,cudaMemcpyDeviceToHost)); return 0)
}
API int nc_route_scatter_probe(const int *ids, int n, int *out) {
    if(n<=0 || n>4096*K) return -1;
    TRY(Engine e;
        Bank b{};
        auto src=e.alloc<int>(n);
        auto cnt=e.alloc<int>(512);
        auto off=e.alloc<int>(512);
        auto result=e.alloc<int>(2*n);
        auto ptr=e.alloc<const byte_t*>(512);
        CU(cudaMemcpy(src,ids,n*sizeof(int),cudaMemcpyHostToDevice));
        pf_count_sort_and_probe<<<1,256>>>(src,n,b,0,0,0,cnt,off,ptr);
        pf_route_scatter<<<64,256>>>(src,n,cnt,off,result,result+n);
        CU(cudaMemcpy(out,result,2*n*sizeof(int),cudaMemcpyDeviceToHost));
        return 0)
}
API int nc_reuse_probe(int policy,int count,int n,int rounds,const int *input,int *out) {
    if(n<1 || n>80 || count<n || count>512 || rounds<1 || rounds>256) return -1;
    for(int i=0;i<n*rounds;i++) if(input[i]<0 || input[i]>=512) return -1;
    TRY(Engine e;
        Bank b;
        b.keys=e.alloc<int>(count,255);
        b.age=e.alloc<int>(count);
        b.count=count;
        if(policy) b.reuse=e.alloc<int>(512);
        b.pool=nullptr;
        auto stats=e.alloc<int>(2);
        auto ids=e.alloc<int>(n*rounds);
        auto epoch=e.alloc<int>(1);
        int stride=2*n+count;
        auto result=e.alloc<int>(rounds*stride);
        CU(cudaMemcpy(ids,input,n*rounds*sizeof(int),cudaMemcpyHostToDevice));
        for(int t=0;t<rounds;t++) {
            int now=t+1;
            int *p=result+t*stride;
            CU(cudaMemcpy(epoch,&now,sizeof(int),cudaMemcpyHostToDevice));
            if(count<=128) select_batch<128><<<1,128>>>(b,ids+t*n,p,p+n,epoch,stats,n,nullptr,policy==2);
            else if(count<=256) select_batch<256><<<1,256>>>(b,ids+t*n,p,p+n,epoch,stats,n,nullptr,policy==2);
            else select_batch<512><<<1,512>>>(b,ids+t*n,p,p+n,epoch,stats,n,nullptr,policy==2);
            CU(cudaMemcpy(p+2*n,b.keys,count*sizeof(int),cudaMemcpyDeviceToDevice));
        }
        CU(cudaMemcpy(out,result,rounds*stride*sizeof(int),cudaMemcpyDeviceToHost));
        return 0)
}

API int nc_cache_probe(int count,int n,int rounds,const int *input,int *out) {
    return nc_reuse_probe(0,count,n,rounds,input,out);
}
API int nc_vmm_probe(int max_ctx, size_t *out_stats) {
    TRY(
        int dev = 0; cudaGetDevice(&dev);
        wizza::vmm::WizzaKvArena kv;
        wizza::vmm::WizzaPoolArena pool;
        if (!kv.init(dev, size_t(max_ctx))) { if (out_stats) memset(out_stats, 0, 6*sizeof(size_t)); return 1; }
        size_t gran = kv.granule();
        size_t pool_sz = 128ull << 20;
        if (!pool.init(dev, pool_sz, 16ull<<20, 64ull<<20) || !pool.using_vmm()) return -2;
        for (int i = 0; i < 8; ++i) {
            void *va = kv.add_region(688, size_t(max_ctx));
            if (!va) return -3;
        }
        size_t m0 = kv.mapped_bytes();
        size_t p0 = pool.mapped_bytes();
        // Force borrow from pool by passing keep_free_bytes = SIZE_MAX
        if (!kv.ensure_with(65536, SIZE_MAX/2, [&](){ return pool.take_chunk(64ull<<20); })) return -4;
        size_t m1 = kv.mapped_bytes(), p1 = pool.mapped_bytes(), br = kv.borrowed_chunks();
        kv.shrink_with(0, [&](wizza::vmm::DriverApi::Handle h){ return pool.give_chunk(h); });
        size_t m2 = kv.mapped_bytes(), p2 = pool.mapped_bytes(), rt = kv.returned_chunks();
        if (out_stats) {
            out_stats[0] = gran; out_stats[1] = m0; out_stats[2] = m1;
            out_stats[3] = m2; out_stats[4] = br; out_stats[5] = rt;
            out_stats[6] = p0; out_stats[7] = p1; out_stats[8] = p2;
        }
        return (m0 == 0 && m1 > 0 && m2 == 0 && p2 == p0 && br > 0 && rt == br) ? 0 : -5
    )
}
API int nc_admit_probe(int count, int hot_lim, int min_uses, int margin_x10, int n, int rounds, const int *input, int *out_keys) {
    if (n < 1 || n > 80 || count < n || count > 256 || hot_lim < 1 || hot_lim >= count || rounds < 1 || rounds > 256) return -1;
    TRY(Engine e;
        Bank b{};
        b.keys = e.alloc<int>(count, 255);
        b.age = e.alloc<int>(count);
        b.count = count;
        b.hot_limit = hot_lim;
        b.heat = e.alloc<int>(512);
        b.admit_min_uses = min_uses;
        b.admit_margin_x10 = margin_x10;
        auto stats = e.alloc<int>(2);
        auto ids = e.alloc<int>(n * rounds);
        auto dest = e.alloc<int>(n);
        auto miss = e.alloc<int>(n);
        auto epoch = e.alloc<int>(1);
        CU(cudaMemcpy(ids, input, size_t(n) * rounds * sizeof(int), cudaMemcpyHostToDevice));
        for (int t = 0; t < rounds; ++t) {
            int now = t + 1;
            CU(cudaMemcpy(epoch, &now, sizeof(int), cudaMemcpyHostToDevice));
            if (count <= 128) select_batch<128><<<1,128>>>(b, ids + t*n, dest, miss, epoch, stats, n);
            else select_batch<256><<<1,256>>>(b, ids + t*n, dest, miss, epoch, stats, n);
        }
        CU(cudaMemcpy(out_keys, b.keys, size_t(count) * sizeof(int), cudaMemcpyDeviceToHost));
        return 0
    )
}

// Exhaust all grid/sign pairs used by the IQ2_XXS dot product.
__global__ void check_signs(int *fail) {
    int i=blockIdx.x;
    unsigned long long mask=sign_lanes(threadIdx.x);
    unsigned long long grid=iq2xxs_grid[i];
    unsigned bits=sign_byte(threadIdx.x);
    if(iq_sign4(bits)!=unsigned(mask) || iq_sign4(bits>>4)!=unsigned(mask>>32))
        atomicExch(fail,1);
    for (int k=0;k<8;k++)
        if (!((iq2xs_grid[i*2+threadIdx.x%2]>>(8*k))&255u) ||
            !((iq2s_grid[i*4+threadIdx.x%4]>>(8*k))&255u))
            atomicExch(fail,1);
    for(int j=0;j<2;j++) {
        unsigned m=unsigned(mask>>(32*j)),w=unsigned(grid>>(32*j))^m;
        if((w+(m&0x01010101u))!=__vsub4(w,m)) atomicExch(fail,1);
    }
}

// Force the fixed bank to fill, borrow all extra slots, then shrink and
// re-expose them as in an uncommitted speculative suffix and a reset.
// A guard checks that no fetch writes over an occupied KV row.
static int spare_probe(int width, int compact) {
    if(width<1 || width>8) return -1;
    TRY(Engine e;
        auto fail=e.alloc<int>(1);
        check_signs<<<256,128>>>(fail);
        int bad=0;
        CU(cudaMemcpy(&bad,fail,sizeof(int),cudaMemcpyDeviceToHost));
        if(bad) return -7;
        int n=width*K;
        int extra=min(n,128-n);
        int count=n+extra;
        Bank b;
        b.keys=e.alloc<int>(count,255);
        b.age=e.alloc<int>(count);
        b.count=count;
        b.fixed=n;
        b.reuse=e.alloc<int>(512);
        b.pool=e.alloc<byte_t>(n*32);
        auto tail=e.alloc<byte_t>(extra*32);
        auto meta=e.alloc<Spare>(extra);
        b.spare=meta;
        vector<Spare> host(extra);
        for(int i=0;i<extra;i++) host[i]={tail+i*32,100+i};
        CU(cudaMemcpy(meta,host.data(),sizeof(Spare)*extra,cudaMemcpyHostToDevice));
        auto ids=e.alloc<int>(n);
        auto dest=e.alloc<int>(n);
        auto miss=e.alloc<int>(n);
        auto stats=e.alloc<int>(2);
        auto epoch=e.alloc<int>(1);
        auto step=e.alloc<int>(32);
        auto slots=e.alloc<const byte_t*>(n*2);
        auto up=e.alloc<byte_t>(512*16);
        auto dn=e.alloc<byte_t>(512*16);
        vector<byte_t> source(512*16);
        for(int i=0;i<512*16;i++) source[i]=byte_t(i/16);
        CU(cudaMemcpy(up,source.data(),source.size(),cudaMemcpyHostToDevice));
        for(auto &v:source) v^=255;
        CU(cudaMemcpy(dn,source.data(),source.size(),cudaMemcpyHostToDevice));
        int *queue=compact ? e.alloc<int>(1+n) : nullptr;
        int ends[]={95,100,101,100,100+extra/2,100+extra,100+extra+1,100,98};
        int changes[]={0,1,1,0,1,0,1,0,1};
        int used=0;
        for(int t=0;t<9;t++) {
            int now=t+1;
            int pos=ends[t]-width;
            int blocked=max(0,min(extra,ends[t]-100));
            CU(cudaMemset(tail,0xcd,blocked*32));
            vector<int> h(n);
            for(int i=0;i<n;i++) h[i]=i+n*changes[t];
            CU(cudaMemcpy(ids,h.data(),n*sizeof(int),cudaMemcpyHostToDevice));
            CU(cudaMemcpy(epoch,&now,sizeof(int),cudaMemcpyHostToDevice));
            // Simulate the first slice of a wide prefill whose later KV rows
            // are already live. Exercise ordinary verification on alternate calls.
            int rows = t%2 ? width : 32;
            int positions[32];
            for(int i=0;i<rows;++i) positions[i]=pos+width-rows+i;
            CU(cudaMemcpy(step,positions,rows*sizeof(int),cudaMemcpyHostToDevice));
            select_batch<128><<<1,128>>>(b,ids,dest,miss,epoch,stats,n,step+rows-width,false,1,queue);
            if(compact==2) {
                fetch_projection<false><<<12,128>>>(b,up,16,32,16,ids,dest,queue,slots,n);
                fetch_projection<true><<<12,128>>>(b,dn,16,32,16,ids,dest,queue,slots,n);
            } else if (compact) fetch_queue<<<12,128>>>(b,up,dn,16,16,ids,dest,queue,slots,n);
            else fetch<<<dim3(8,K,width),256>>>(b,up,dn,16,16,ids,dest,miss,slots);
            vector<int> which(n);
            vector<byte_t> data(count*32);
            vector<const byte_t*> got(2*n);
            CU(cudaMemcpy(got.data(),slots,2*n*sizeof(byte_t*),cudaMemcpyDeviceToHost));
            CU(cudaMemcpy(which.data(),dest,n*sizeof(int),cudaMemcpyDeviceToHost));
            CU(cudaMemcpy(data.data(),b.pool,n*32,cudaMemcpyDeviceToHost));
            CU(cudaMemcpy(data.data()+n*32,tail,extra*32,cudaMemcpyDeviceToHost));
            for(int i=0;i<blocked*32;i++) if(data[n*32+i]!=0xcd) return -2;
            for(int i=0;i<n;i++) {
                int j=which[i];
                if(j<0 || j>=count || (j>=n && j<n+blocked)) return -3;
                auto p=j>=n ? tail+(j-n)*32 : b.pool+j*32;
                int ix=(i/K)*2*K+i%K;
                if(got[ix]!=p || got[ix+K]!=p+16) return -4;
                if(t==1 && j>=n) used++;
                for(int k=0;k<32;k++) if(data[j*32+k]!=(h[i]^(k<16?0:255))) return -5;
            }
        }
        return used==extra ? 0 : -6)
}

API int nc_spare_probe(int width) { return spare_probe(width,false); }
API int nc_projection_probe(int width) { return spare_probe(width,2); }
API int nc_queue_probe(int width) { return spare_probe(width,true); }

// Compare all output bits for scalar and multi-row Q8_0 against the
// original block layout, including the vocabulary output stride.
API int nc_q8_probe(int n,int rows,int vocab) {
    if((rows!=1 && rows!=2 && rows!=3 && rows!=4 && rows!=8) ||
       n<1024 || n>16384 || n%1024) return -1;
    TRY(Engine e;
        int m=vocab ? V : 64;
        int pitch=vocab ? V : P;
        int bytes=n/32*34;
        vector<byte_t> raw(bytes*64);
        for(size_t i=0;i<raw.size();i++) raw[i]=i%34==1 ? 56+(i%5) : byte_t(i*37+i/2048);
        vector<Act> data(rows*2048);
        for(size_t i=0;i<data.size();i++) {
            data[i].scale=(i%27+1)*0.0009765625f;
            for(int j=0;j<8;j++) data[i].q[j]=int(i*197731u+j*336731);
        }
        auto a=e.alloc<Act>(data.size());
        CU(cudaMemcpy(a,data.data(),data.size()*sizeof(Act),cudaMemcpyHostToDevice));
        auto w=e.alloc<byte_t>(raw.size());
        CU(cudaMemcpy(w,raw.data(),raw.size(),cudaMemcpyHostToDevice));
        W matrix{}; matrix.p=w; matrix.type=8; matrix.n=n; matrix.m=m; matrix.bytes=bytes;
        auto ref=e.alloc<float>(rows*pitch);
        auto got=e.alloc<float>(rows*pitch);
        // Use linear's original dot32 order for each row.
        auto x=e.alloc<float>(rows*P);
        linear<8><<<dim3(8,1,rows),256>>>(matrix,x,a,ref,n,nullptr);
        stripe_q8<<<unsigned(raw.size()/1088),256>>>(w);
        if(rows==1) striped_q8<1><<<8,256>>>(matrix,a,got);
        if(rows==2) striped_q8<2><<<8,256>>>(matrix,a,got);
        if(rows==3) striped_q8<3><<<8,256>>>(matrix,a,got);
        if(rows==4) striped_q8<4><<<8,256>>>(matrix,a,got);
        if(rows==8) striped_q8<8><<<8,256>>>(matrix,a,got);
        vector<float> left(rows*pitch);
        vector<float> right(rows*pitch);
        CU(cudaMemcpy(left.data(),ref,left.size()*sizeof(float),cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(right.data(),got,right.size()*sizeof(float),cudaMemcpyDeviceToHost));
        return memcmp(left.data(),right.data(),left.size()*sizeof(float))==0 ? 0 : -2)
}
// Test DLL only. Compare both paths on identical packed KV rows.
API int nc_group_probe(const byte_t *kv,const float *q,const int *ids,int len,float *results) {
    if(len<1 || len>4096 || !kv || !q || !results) return -1;
    TRY(Engine e;
        auto rows=e.alloc<byte_t>(len*TARGET_KV_Q8_BYTES);
        auto x=e.alloc<float>(P);
        auto y=e.alloc<float>(P);
        auto keys=e.alloc<int>(2048);
        auto step=e.alloc<int>(1);
        int pos=len-1;
        CU(cudaMemcpy(step,&pos,sizeof(int),cudaMemcpyHostToDevice));
        CU(cudaMemcpy(rows,kv,len*TARGET_KV_Q8_BYTES,cudaMemcpyHostToDevice));
        CU(cudaMemcpy(x,q,4096*sizeof(float),cudaMemcpyHostToDevice));
        if(ids)CU(cudaMemcpy(keys,ids,2048*sizeof(int),cudaMemcpyHostToDevice));
        attend_q8<<<16,256>>>(rows,x,y,ids?keys:nullptr,step);
        CU(cudaMemcpy(results,y,4096*sizeof(float),cudaMemcpyDeviceToHost));
        CU(cudaMemset(y,0xff,4096*sizeof(float)));
        attend_group_q8<4><<<4,256>>>(rows,x,y,ids?keys:nullptr,step);
        CU(cudaMemcpy(results+4096,y,4096*sizeof(float),cudaMemcpyDeviceToHost));
        return 0)
}
API int nc_draft_tile_probe(const float *scores,int *ids) {
    TRY(Engine e;
        auto x=e.alloc<float>(V);
        auto out=e.alloc<int>(EXTRA);
        CU(cudaMemcpy(x,scores,V*sizeof(float),cudaMemcpyHostToDevice));
        shortlist_draft_tiles<<<EXTRA/256,256>>>(x,out);
        CU(cudaMemcpy(ids,out,EXTRA*sizeof(int),cudaMemcpyDeviceToHost));
        return 0)
}
API int nc_shortlist(const float *scores,int *ids,int len) {
    if(len<2048 || len>1048576) return -1;
    TRY(Engine e;
        auto s=e.alloc<float>(len);
        auto dst=e.alloc<int>(2048);
        auto step=e.alloc<int>(1);
        int pos=len-1;
        CU(cudaMemcpy(s,scores,len*sizeof(float),cudaMemcpyHostToDevice));
        CU(cudaMemcpy(step,&pos,sizeof(int),cudaMemcpyHostToDevice));
        shortlist<<<1,1024>>>(s,dst,step,len);
        CU(cudaMemcpy(ids,dst,2048*sizeof(int),cudaMemcpyDeviceToHost));
        return 0)
}
API int nc_pair_tile(int ty, int m, void *w, int bytes, float *x, float *y) {
    int bsz = ty==12 ? 144 : (ty==13 ? 176 : 210);
    if((ty!=12 && ty!=13 && ty!=14) || m%32 || m>P || m<32 || bytes!=12*m*bsz) return -1;
    TRY(Engine e; e.space=SIZE_MAX; e.lanes=2; CU(cudaStreamCreate(&e.stream)); e.quantbuf=e.alloc<Act>(2*2048);
        e.add("tile.weight",ty,E,m,w,bytes,false);
        auto a=e.alloc<float>(2*P),b=e.alloc<float>(2*P);
        for(int i=0;i<2;i++)CU(cudaMemcpy(a+i*P,x+i*E,E*4,cudaMemcpyHostToDevice));
        e.mm("tile",a,b);
        CU(cudaStreamSynchronize(e.stream));
        for(int i=0;i<2;i++)CU(cudaMemcpy(y+i*m,b+i*P,m*4,cudaMemcpyDeviceToHost));
        return 0)
}
API int nc_probe(int ty, int n, int m, void *w, int bytes, float *x, float *y) {
    TRY(Engine e; e.space = SIZE_MAX; CU(cudaStreamCreate(&e.stream)); e.quantbuf = e.alloc<Act>(2048);
        e.add("p.weight", ty, n, m, w, bytes, false); float *a = e.alloc<float>(n), *b = e.alloc<float>(m);
        CU(cudaMemcpy(a, x, n * 4, cudaMemcpyHostToDevice)); e.mm("p", a, b);
        CU(cudaMemcpyAsync(y, b, m * 4, cudaMemcpyDeviceToHost, e.stream));
        CU(cudaStreamSynchronize(e.stream)); return 0)
}
API int nc_cpu_expert_probe(int ty, int n, int m, void *w, int bytes, float *x, float *y, int use_avx2) {
    if (!CpuExperts::type_supported(ty) || (n != D && n != F) || m < 1 || m > F) return -1;
    int expected = CpuExperts::row_stride(ty, n) * m;
    if (bytes != expected) return -2;
    TRY(CpuExperts pool;
        Exchange ex{};
        ex.at = 0; ex.id = 0;
        memcpy(n == D ? ex.input : ex.hidden, x, size_t(n) * sizeof(float));
        pool.h = &ex;
        pool.use_avx2 = (use_avx2 != 0) && CpuExperts::has_avx2();
        pool.use_avx512 = (use_avx2 != 0) && CpuExperts::has_avx512();
        CpuExperts::Work work{&pool, static_cast<const byte_t *>(w), n, m, ty};
        pool.dispatch(work);
        memcpy(y, n == D ? ex.hidden : ex.result, size_t(m) * sizeof(float));
        return 0)
}
#endif
API int nc_wait_policy(Engine *p,int sleep) {
    p->sleep_target=sleep!=0;
    return 0;
}
API int nc_reset(Engine *p) { TRY(p->reset(); return 0) }
} // namespace nemo

