// Wizza Muse: Fused RMSNorm/RoPE/KV-Store, GQA 16:1 Split-K Flash-Decoding (Target),
// Elastic 4K-Token Paged Global KV Cache (zero reload, zero graph rebuild up to 256K!),
// and rollback-safe 2112-slot SWA Ring Buffers.
#pragma once

constexpr int KV_PAGE_SHIFT = 12;              // 4096 tokens per global KV page
constexpr int KV_PAGE_TOK = 1 << KV_PAGE_SHIFT;
constexpr int KV_PAGE_MASK = KV_PAGE_TOK - 1;
constexpr int KV_MAX_PAGES = 64;               // up to 262,144 context tokens (256K!)

// ============================================================================
// Target Fused Sublayer Kernels
// ============================================================================

__global__ void embed_decode_norm(const byte_t *staged_rows, int ty, int n_embd, int row_bytes,
                                  float *out, int apply_unit_rms, float eps) {
    __shared__ float sh_ss[8];
    int t = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const byte_t *src = staged_rows + size_t(t) * row_bytes;
    float *dst = out + size_t(t) * P;
    int bw = block_width_of(ty), nb = n_embd / bw, bs = row_bytes / nb;
    float vals[26];
    float ss = 0.f;
    for (int k = 0; k < 26; ++k) {
        int i = k * 256 + tid;
        float v = 0.f;
        if (i < n_embd) {
            int blk = i / bw, off = i % bw;
            v = coefficient(ty, src + size_t(blk) * bs, off, bw);
        }
        vals[k] = v;
        ss = fmaf(v, v, ss);
    }
    if (!apply_unit_rms) {
        for (int k = 0; k < 26; ++k) {
            int i = k * 256 + tid;
            if (i < n_embd) dst[i] = vals[k];
        }
        return;
    }
    ss = sum(ss);
    if (!lane) sh_ss[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 8) ? sh_ss[lane] : 0.f;
        tot = sum(tot);
        if (!lane) sh_ss[0] = rsqrtf(tot / float(n_embd) + eps);
    }
    __syncthreads();
    float rstd = sh_ss[0];
    for (int k = 0; k < 26; ++k) {
        int i = k * 256 + tid;
        if (i < n_embd) dst[i] = vals[k] * rstd;
    }
}

__device__ __forceinline__ uint8_t pf8_cvt1_byte(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t r;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(0.f), "f"(v));
    return uint8_t(r & 0xffu);
#else
    (void)v;
    return 0;
#endif
}

__global__ void rms_norm_quant(const float *x, const float *weight, float *y_fp, Act *y_q,
                               int n_embd, float eps, int write_fp,
                               uint8_t *y_fp8 = nullptr, float *y_fp8_sc = nullptr) {
    __shared__ float sh_ss[8];
    __shared__ float sh_am[8];
    int t = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const float *xr = x + size_t(t) * P;
    float *yr = y_fp ? (y_fp + size_t(t) * P) : nullptr;
    Act *qr = y_q + t;
    float vals[26];
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < 26; ++k) {
        int i = k * 256 + tid;
        float v = (i < n_embd) ? xr[i] : 0.f;
        vals[k] = v;
        ss = fmaf(v, v, ss);
    }
    ss = sum(ss);
    if (!lane) sh_ss[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 8) ? sh_ss[lane] : 0.f;
        tot = sum(tot);
        if (!lane) sh_ss[0] = rsqrtf(tot / float(n_embd) + eps);
    }
    __syncthreads();
    float rstd = sh_ss[0];
    float am = 0.f;
#pragma unroll
    for (int k = 0; k < 26; ++k) {
        int i = k * 256 + tid;
        if (i < n_embd) {
            float v = vals[k] * rstd * (weight ? weight[i] : 1.f);
            vals[k] = v;
            if (write_fp && yr) yr[i] = v;
            if (y_fp8) am = fmaxf(am, fabsf(v));
            quant_warp_write(v, qr + size_t(i >> 5) * ACT_T_STRIDE, lane);
        }
    }
    if (y_fp8 && y_fp8_sc) {
        am = mx(am);
        if (!lane) sh_am[wid] = am;
        __syncthreads();
        if (wid == 0) {
            float m = (lane < 8) ? sh_am[lane] : 0.f;
            m = mx(m);
            if (!lane) {
                float sc = fmaxf(m * (1.f / 12.f), 1e-6f);
                sh_am[0] = 1.f / sc;
                y_fp8_sc[t] = sc;
            }
        }
        __syncthreads();
        float inv_s = sh_am[0];
        uint8_t *dst8 = y_fp8 + size_t(t) * n_embd;
#pragma unroll
        for (int k = 0; k < 26; ++k) {
            int i = k * 256 + tid;
            if (i < n_embd) dst8[i] = pf8_cvt1_byte(vals[k] * inv_s);
        }
    }
}

// FUSED Post-Norm(1e-8) + Residual Add + (optional Tap Copy) + Next Pre-Norm(1e-5) + Act Quant (+ optional FP8)!
__global__ void fused_post_res_pre_quant(float *h, const float *sub_out, const float *post_w,
                                         const float *next_w, float *norm_fp, Act *norm_q,
                                         float *tap_dst, int tap_slot, int n_taps,
                                         int n_embd, float post_eps, float pre_eps, int write_fp,
                                         uint8_t *y_fp8 = nullptr, float *y_fp8_sc = nullptr) {
    __shared__ float sh_ss[8];
    __shared__ float sh_am[8];
    int t = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    float *hr = h + size_t(t) * P;
    const float *sr = sub_out + size_t(t) * P;
    float sub_v[26];
    float ss1 = 0.f;
#pragma unroll
    for (int k = 0; k < 26; ++k) {
        int i = k * 256 + tid;
        float v = (i < n_embd) ? sr[i] : 0.f;
        sub_v[k] = v;
        ss1 = fmaf(v, v, ss1);
    }
    ss1 = sum(ss1);
    if (!lane) sh_ss[wid] = ss1;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 8) ? sh_ss[lane] : 0.f;
        tot = sum(tot);
        if (!lane) sh_ss[0] = rsqrtf(tot / float(n_embd) + post_eps);
    }
    __syncthreads();
    float rstd1 = sh_ss[0];

    float h_new[26];
    float ss2 = 0.f;
#pragma unroll
    for (int k = 0; k < 26; ++k) {
        int i = k * 256 + tid;
        float hv = 0.f;
        if (i < n_embd) {
            hv = hr[i] + sub_v[k] * rstd1 * post_w[i];
            hr[i] = hv;
            if (tap_dst && tap_slot >= 0) {
                tap_dst[size_t(t) * (size_t(n_taps) * n_embd) + size_t(tap_slot) * n_embd + i] = hv;
            }
        }
        h_new[k] = hv;
        ss2 = fmaf(hv, hv, ss2);
    }
    if (!next_w) return;
    ss2 = sum(ss2);
    if (!lane) sh_ss[wid] = ss2;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 8) ? sh_ss[lane] : 0.f;
        tot = sum(tot);
        if (!lane) sh_ss[0] = rsqrtf(tot / float(n_embd) + pre_eps);
    }
    __syncthreads();
    float rstd2 = sh_ss[0];
    float *yr = norm_fp ? (norm_fp + size_t(t) * P) : nullptr;
    Act *qr = norm_q + t;
    float am = 0.f;
#pragma unroll
    for (int k = 0; k < 26; ++k) {
        int i = k * 256 + tid;
        if (i < n_embd) {
            float v = h_new[k] * rstd2 * next_w[i];
            h_new[k] = v;
            if (write_fp && yr) yr[i] = v;
            if (y_fp8) am = fmaxf(am, fabsf(v));
            quant_warp_write(v, qr + size_t(i >> 5) * ACT_T_STRIDE, lane);
        }
    }
    if (y_fp8 && y_fp8_sc) {
        am = mx(am);
        if (!lane) sh_am[wid] = am;
        __syncthreads();
        if (wid == 0) {
            float m = (lane < 8) ? sh_am[lane] : 0.f;
            m = mx(m);
            if (!lane) {
                float sc = fmaxf(m * (1.f / 12.f), 1e-6f);
                sh_am[0] = 1.f / sc;
                y_fp8_sc[t] = sc;
            }
        }
        __syncthreads();
        float inv_s = sh_am[0];
        uint8_t *dst8 = y_fp8 + size_t(t) * n_embd;
#pragma unroll
        for (int k = 0; k < 26; ++k) {
            int i = k * 256 + tid;
            if (i < n_embd) dst8[i] = pf8_cvt1_byte(h_new[k] * inv_s);
        }
    }
}

__global__ void fused_swiglu_quant(const float *gate, const float *up,
                                   float *out_fp, Act *out_q, int n, int write_fp) {
    int t = blockIdx.z;
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    float g = gate[size_t(t) * P + i];
    float u = up[size_t(t) * P + i];
    float v = silu(g) * u;
    if (write_fp && out_fp) out_fp[size_t(t) * P + i] = v;
    quant_warp_write(v, out_q + size_t(i >> 5) * ACT_T_STRIDE + t, threadIdx.x & 31);
}

// ============================================================================
// Fused QK-RMSNorm + Conditional RoPE_NORM (SWA) / NoPE (Global) + KV Store
// Supports BOTH flat SWA ring (`swa_ring > 0`) AND 4K-token paged Global KV (`swa_ring == 0`).
// ============================================================================

// Tree verification state stored at `d_pos` (offset 0=pos, offset 4=mode -> 100% backward compat!).
// mode==0: causal chain, mode==1: legacy fixed tree, mode==2: programmable multi-depth 16-node tree.
struct TreeState {
    int pos;            // offset 0
    int mode;           // offset 4
    int n_nodes;        // 1..16
    int depth[16];      // causal/RoPE depth of slot 0..15 (depth[0]==0)
    uint16_t mask[16];  // bit s == 1 iff slot t attends to intra-batch slot s (s<=t, bit t set)
    int path_len;       // 1..16 for compact_tree_path_kv
    int path_slots[16]; // strictly increasing slots (path_slots[0]==0, path_slots[k]>=k)
};
static_assert(offsetof(TreeState, pos) == 0 && offsetof(TreeState, mode) == 4, "TreeState layout");

// Tree verification packs the anchor and a 3-token chain into rows 0..3.
// Rows 4..7 have depths 1,1,2,3. The 16-row variant adds 3,3,2 leaves.
__host__ __device__ inline int leaf_depth(int row) {
    return row < 8 ? (row < 6 ? 1 : row-4) : (row < 11 ? 1 : row < 14 ? 2 : 3);
}
__device__ __forceinline__ int verify_depth(const int *state, int row) {
    if (state[1] == 0) return row;
    if (state[1] == 1) return (row >= 4) ? leaf_depth(row) : row;
    return reinterpret_cast<const TreeState *>(state)->depth[row];
}
__device__ __forceinline__ int tree_mask_nth_slot(uint16_t mask, int ord) {
    uint32_t m = uint32_t(mask);
    for (int k = 0; k < ord; ++k) m &= (m - 1u);
    return __ffs(m) - 1;
}
__global__ void qk_norm_rope_store_target(float *q, const float *k_in, const float *v_in,
                                          const float *q_norm_w, const float *k_norm_w,
                                          half *k_swa, half *v_swa,
                                          half *const *k_pages, half *const *v_pages,
                                          int8_t *const *k_q8_pages, int8_t *const *v_q8_pages,
                                          half *const *k_sc_pages, half *const *v_sc_pages,
                                          const int *d_pos, int n_head, int n_head_kv,
                                          int apply_rope, int swa_ring, int global_q8,
                                          float freq_base, float eps) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x;
    int pos = (*d_pos) + verify_depth(d_pos, t);

    if (h < n_head) {
        float *qh = q + size_t(t) * P + h * 128;
        float v0 = qh[4 * lane + 0], v1 = qh[4 * lane + 1],
              v2 = qh[4 * lane + 2], v3 = qh[4 * lane + 3];
        float ss = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
        float rstd = rsqrtf(sum(ss) * (1.f / 128.f) + eps);
        v0 *= rstd * q_norm_w[4 * lane + 0];
        v1 *= rstd * q_norm_w[4 * lane + 1];
        v2 *= rstd * q_norm_w[4 * lane + 2];
        v3 *= rstd * q_norm_w[4 * lane + 3];
        if (apply_rope) {
            float inv0 = powf(freq_base, -float(4 * lane) / 128.f);
            float inv1 = powf(freq_base, -float(4 * lane + 2) / 128.f);
            float s0, c0, s1, c1;
            __sincosf(float(pos) * inv0, &s0, &c0);
            __sincosf(float(pos) * inv1, &s1, &c1);
            float r0 = v0 * c0 - v1 * s0, r1 = v0 * s0 + v1 * c0;
            float r2 = v2 * c1 - v3 * s1, r3 = v2 * s1 + v3 * c1;
            v0 = r0; v1 = r1; v2 = r2; v3 = r3;
        }
        qh[4 * lane + 0] = v0; qh[4 * lane + 1] = v1;
        qh[4 * lane + 2] = v2; qh[4 * lane + 3] = v3;
    } else {
        int kh = h - n_head;
        const float *kh_in = k_in + size_t(t) * P + kh * 128;
        const float *vh_in = v_in + size_t(t) * P + kh * 128;
        float v0 = kh_in[4 * lane + 0], v1 = kh_in[4 * lane + 1],
              v2 = kh_in[4 * lane + 2], v3 = kh_in[4 * lane + 3];
        float ss = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
        float rstd = rsqrtf(sum(ss) * (1.f / 128.f) + eps);
        v0 *= rstd * k_norm_w[4 * lane + 0];
        v1 *= rstd * k_norm_w[4 * lane + 1];
        v2 *= rstd * k_norm_w[4 * lane + 2];
        v3 *= rstd * k_norm_w[4 * lane + 3];
        if (apply_rope) {
            float inv0 = powf(freq_base, -float(4 * lane) / 128.f);
            float inv1 = powf(freq_base, -float(4 * lane + 2) / 128.f);
            float s0, c0, s1, c1;
            __sincosf(float(pos) * inv0, &s0, &c0);
            __sincosf(float(pos) * inv1, &s1, &c1);
            float r0 = v0 * c0 - v1 * s0, r1 = v0 * s0 + v1 * c0;
            float r2 = v2 * c1 - v3 * s1, r3 = v2 * s1 + v3 * c1;
            v0 = r0; v1 = r1; v2 = r2; v3 = r3;
        }
        pos = *d_pos + t; // storage slot, independent of RoPE position
        if (swa_ring > 0) {
            size_t off = (size_t(pos % swa_ring) * n_head_kv + kh) * 128;
            half *kd = k_swa + off;
            half *vd = v_swa + off;
            kd[4 * lane + 0] = __float2half(v0); kd[4 * lane + 1] = __float2half(v1);
            kd[4 * lane + 2] = __float2half(v2); kd[4 * lane + 3] = __float2half(v3);
            vd[4 * lane + 0] = __float2half(vh_in[4 * lane + 0]);
            vd[4 * lane + 1] = __float2half(vh_in[4 * lane + 1]);
            vd[4 * lane + 2] = __float2half(vh_in[4 * lane + 2]);
            vd[4 * lane + 3] = __float2half(vh_in[4 * lane + 3]);
        } else if (global_q8) {
            int pg = pos >> KV_PAGE_SHIFT;
            int in_pg = pos & KV_PAGE_MASK;
            size_t off = (size_t(in_pg) * n_head_kv + kh) * 128;
            size_t sc_off = (size_t(in_pg) * n_head_kv + kh) * 4;
            // 8 consecutive lanes own one exact 32-element Q8_0 quantization group!
            float kg = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            kg = fmaxf(kg, __shfl_xor_sync(0xffffffff, kg, 4));
            kg = fmaxf(kg, __shfl_xor_sync(0xffffffff, kg, 2));
            kg = fmaxf(kg, __shfl_xor_sync(0xffffffff, kg, 1));
            float kd = kg * (1.f / 127.f);
            float kinv = kd > 0.f ? (1.f / kd) : 0.f;
            int8_t *kq = k_q8_pages[pg] + off + 4 * lane;
            kq[0] = (int8_t)max(-127, min(127, __float2int_rn(v0 * kinv)));
            kq[1] = (int8_t)max(-127, min(127, __float2int_rn(v1 * kinv)));
            kq[2] = (int8_t)max(-127, min(127, __float2int_rn(v2 * kinv)));
            kq[3] = (int8_t)max(-127, min(127, __float2int_rn(v3 * kinv)));
            if ((lane & 7) == 0) k_sc_pages[pg][sc_off + (lane >> 3)] = __float2half(kd);

            float vv0 = vh_in[4 * lane + 0], vv1 = vh_in[4 * lane + 1],
                  vv2 = vh_in[4 * lane + 2], vv3 = vh_in[4 * lane + 3];
            float vg = fmaxf(fmaxf(fabsf(vv0), fabsf(vv1)), fmaxf(fabsf(vv2), fabsf(vv3)));
            vg = fmaxf(vg, __shfl_xor_sync(0xffffffff, vg, 4));
            vg = fmaxf(vg, __shfl_xor_sync(0xffffffff, vg, 2));
            vg = fmaxf(vg, __shfl_xor_sync(0xffffffff, vg, 1));
            float vd_s = vg * (1.f / 127.f);
            float vinv = vd_s > 0.f ? (1.f / vd_s) : 0.f;
            int8_t *vq = v_q8_pages[pg] + off + 4 * lane;
            vq[0] = (int8_t)max(-127, min(127, __float2int_rn(vv0 * vinv)));
            vq[1] = (int8_t)max(-127, min(127, __float2int_rn(vv1 * vinv)));
            vq[2] = (int8_t)max(-127, min(127, __float2int_rn(vv2 * vinv)));
            vq[3] = (int8_t)max(-127, min(127, __float2int_rn(vv3 * vinv)));
            if ((lane & 7) == 0) v_sc_pages[pg][sc_off + (lane >> 3)] = __float2half(vd_s);
        } else {
            int pg = pos >> KV_PAGE_SHIFT;
            int in_pg = pos & KV_PAGE_MASK;
            size_t off = (size_t(in_pg) * n_head_kv + kh) * 128;
            half *kd = k_pages[pg] + off;
            half *vd = v_pages[pg] + off;
            kd[4 * lane + 0] = __float2half(v0); kd[4 * lane + 1] = __float2half(v1);
            kd[4 * lane + 2] = __float2half(v2); kd[4 * lane + 3] = __float2half(v3);
            vd[4 * lane + 0] = __float2half(vh_in[4 * lane + 0]);
            vd[4 * lane + 1] = __float2half(vh_in[4 * lane + 1]);
            vd[4 * lane + 2] = __float2half(vh_in[4 * lane + 2]);
            vd[4 * lane + 3] = __float2half(vh_in[4 * lane + 3]);
        }
    }
}

// ============================================================================
// GQA 16:1 Split-K Flash-Decoding Attention (Target: 32 Q heads, 2 KV heads, D=128)
// Uses 128-bit uint4 cooperative loads + supports elastic 4K-token paged Global KV!
// ============================================================================

constexpr int ATTN_SPLITS_GLOBAL = 16;
constexpr int ATTN_SPLITS_SWA = 4;

__device__ __forceinline__ void load_kv8_to_sh(half *dst, const half *src_f16,
                                               const int8_t *src_q8, half sc, int q8_mode) {
    if (!q8_mode) {
        *reinterpret_cast<uint4 *>(dst) = __ldg(reinterpret_cast<const uint4 *>(src_f16));
    } else {
        uint2 raw = __ldg(reinterpret_cast<const uint2 *>(src_q8));
        float d = __half2float(sc);
        const signed char *b = reinterpret_cast<const signed char *>(&raw);
        half2 *h2 = reinterpret_cast<half2 *>(dst);
        h2[0] = __floats2half2_rn(float(b[0]) * d, float(b[1]) * d);
        h2[1] = __floats2half2_rn(float(b[2]) * d, float(b[3]) * d);
        h2[2] = __floats2half2_rn(float(b[4]) * d, float(b[5]) * d);
        h2[3] = __floats2half2_rn(float(b[6]) * d, float(b[7]) * d);
    }
}

__global__ void gqa16_flash_split(const float *q,
                                  const half *k_swa, const half *v_swa,
                                  half *const *k_pages, half *const *v_pages,
                                  int8_t *const *k_q8_pages, int8_t *const *v_q8_pages,
                                  half *const *k_sc_pages, half *const *v_sc_pages,
                                  float *split_out, float *split_m, float *split_l,
                                  const int *d_pos, int n_splits, int n_swa, int swa_ring,
                                  int global_q8, float kq_scale) {
    constexpr int TILE_K = 16;
    __shared__ alignas(16) half sh_k[TILE_K][128];
    __shared__ alignas(16) half sh_v[TILE_K][128];

    const int sp = blockIdx.x;
    const int kv = blockIdx.y;
    const int t = blockIdx.z;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const int pos = (*d_pos) + verify_depth(d_pos, t);
    const int p_start = (n_swa > 0 && pos >= n_swa) ? (pos - n_swa + 1) : 0;
    const int total_k = pos - p_start + 1;
    const int chunk = (total_k + n_splits - 1) / n_splits;
    const int k_beg = p_start + sp * chunk;
    const int k_end = min(pos + 1, k_beg + chunk);

    const int h0 = kv * 16 + 2 * wid;
    const int h1 = h0 + 1;

    if (k_beg >= k_end) {
        if (lane == 0) {
            size_t meta0 = ((size_t(t) * 32 + h0) * n_splits) + sp;
            size_t meta1 = ((size_t(t) * 32 + h1) * n_splits) + sp;
            split_m[meta0] = -1e30f; split_l[meta0] = 0.f;
            split_m[meta1] = -1e30f; split_l[meta1] = 0.f;
        }
        return;
    }

    const float *qp0 = q + size_t(t) * P + h0 * 128;
    const float *qp1 = q + size_t(t) * P + h1 * 128;
    float q0[4], q1[4];
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        q0[d] = qp0[d * 32 + lane] * kq_scale;
        q1[d] = qp1[d * 32 + lane] * kq_scale;
    }

    float m0 = -1e30f, l0 = 0.f, o0[4] = {};
    float m1 = -1e30f, l1 = 0.f, o1[4] = {};

    // 256 threads -> r = tid >> 4 (0..15), c8 = (tid & 15) * 8 -> 1 uint4 load per thread!
    const int ld_r = tid >> 4;
    const int ld_c = (tid & 15) << 3;

    for (int p0 = k_beg; p0 < k_end; p0 += TILE_K) {
        int n_cur = min(TILE_K, k_end - p0);
        if (ld_r < n_cur) {
            int p = p0 + ld_r;
            if (d_pos[1] == 2 && p >= *d_pos) {
                const uint16_t tmask = reinterpret_cast<const TreeState *>(d_pos)->mask[t];
                p = *d_pos + tree_mask_nth_slot(tmask, p - *d_pos);
            } else if (p == pos) {
                p = *d_pos + t;
            }
            if (swa_ring > 0) {
                size_t off = (size_t(p % swa_ring) * 2 + kv) * 128 + ld_c;
                *reinterpret_cast<uint4 *>(&sh_k[ld_r][ld_c]) = __ldg(reinterpret_cast<const uint4 *>(k_swa + off));
                *reinterpret_cast<uint4 *>(&sh_v[ld_r][ld_c]) = __ldg(reinterpret_cast<const uint4 *>(v_swa + off));
            } else if (global_q8) {
                int pg = p >> KV_PAGE_SHIFT;
                int in_pg = p & KV_PAGE_MASK;
                size_t off = (size_t(in_pg) * 2 + kv) * 128 + ld_c;
                size_t sc_off = (size_t(in_pg) * 2 + kv) * 4 + (ld_c >> 5);
                load_kv8_to_sh(&sh_k[ld_r][ld_c], nullptr, k_q8_pages[pg] + off, __ldg(&k_sc_pages[pg][sc_off]), 1);
                load_kv8_to_sh(&sh_v[ld_r][ld_c], nullptr, v_q8_pages[pg] + off, __ldg(&v_sc_pages[pg][sc_off]), 1);
            } else {
                int pg = p >> KV_PAGE_SHIFT;
                int in_pg = p & KV_PAGE_MASK;
                size_t off = (size_t(in_pg) * 2 + kv) * 128 + ld_c;
                *reinterpret_cast<uint4 *>(&sh_k[ld_r][ld_c]) = __ldg(reinterpret_cast<const uint4 *>(k_pages[pg] + off));
                *reinterpret_cast<uint4 *>(&sh_v[ld_r][ld_c]) = __ldg(reinterpret_cast<const uint4 *>(v_pages[pg] + off));
            }
        }
        __syncthreads();

        for (int r = 0; r < n_cur; ++r) {
            float k0 = __half2float(sh_k[r][0 * 32 + lane]);
            float k1 = __half2float(sh_k[r][1 * 32 + lane]);
            float k2 = __half2float(sh_k[r][2 * 32 + lane]);
            float k3 = __half2float(sh_k[r][3 * 32 + lane]);

            float s0 = sum(q0[0] * k0 + q0[1] * k1 + q0[2] * k2 + q0[3] * k3);
            float s1 = sum(q1[0] * k0 + q1[1] * k1 + q1[2] * k2 + q1[3] * k3);

            float v0 = __half2float(sh_v[r][0 * 32 + lane]);
            float v1 = __half2float(sh_v[r][1 * 32 + lane]);
            float v2 = __half2float(sh_v[r][2 * 32 + lane]);
            float v3 = __half2float(sh_v[r][3 * 32 + lane]);

            float nm0 = fmaxf(m0, s0);
            float e0 = expf(-fabsf(m0-s0));
                float alpha0 = (m0 >= s0) ? 1.f : e0;
                float w0 = (s0 >= m0) ? 1.f : e0;
            l0 = l0 * alpha0 + w0;
            o0[0] = fmaf(w0, v0, o0[0] * alpha0);
            o0[1] = fmaf(w0, v1, o0[1] * alpha0);
            o0[2] = fmaf(w0, v2, o0[2] * alpha0);
            o0[3] = fmaf(w0, v3, o0[3] * alpha0);
            m0 = nm0;

            float nm1 = fmaxf(m1, s1);
            float e1 = expf(-fabsf(m1-s1));
                float alpha1 = (m1 >= s1) ? 1.f : e1;
                float w1 = (s1 >= m1) ? 1.f : e1;
            l1 = l1 * alpha1 + w1;
            o1[0] = fmaf(w1, v0, o1[0] * alpha1);
            o1[1] = fmaf(w1, v1, o1[1] * alpha1);
            o1[2] = fmaf(w1, v2, o1[2] * alpha1);
            o1[3] = fmaf(w1, v3, o1[3] * alpha1);
            m1 = nm1;
        }
        __syncthreads();
    }

    size_t idx0 = (size_t(t) * 32 + h0) * n_splits + sp;
    size_t idx1 = (size_t(t) * 32 + h1) * n_splits + sp;
    float *out0 = split_out + idx0 * 128;
    float *out1 = split_out + idx1 * 128;
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        out0[d * 32 + lane] = o0[d];
        out1[d * 32 + lane] = o1[d];
    }
    if (lane == 0) {
        split_m[idx0] = m0; split_l[idx0] = l0;
        split_m[idx1] = m1; split_l[idx1] = l1;
    }
}

__global__ void gqa16_reduce_gate_quant(const float *split_out, const float *split_m, const float *split_l,
                                        const float *gate, float *out_fp, Act *out_q,
                                        int n_splits, int write_fp) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int d = threadIdx.x;
    size_t base = (size_t(t) * 32 + h) * n_splits;
    float gm = -1e30f;
    for (int sp = 0; sp < n_splits; ++sp) gm = fmaxf(gm, split_m[base + sp]);
    float gl = 0.f, acc = 0.f;
    for (int sp = 0; sp < n_splits; ++sp) {
        float l = split_l[base + sp];
        if (l > 0.f) {
            float w = expf(split_m[base + sp] - gm);
            gl += l * w;
            acc = fmaf(split_out[(base + sp) * 128 + d], w, acc);
        }
    }
    float attn_v = gl > 0.f ? (acc / gl) : 0.f;
    int col = h * 128 + d;
    float v = attn_v * sig(gate[size_t(t) * P + col]);
    if (write_fp && out_fp) out_fp[size_t(t) * P + col] = v;
    quant_warp_write(v, out_q + size_t(col >> 5) * ACT_T_STRIDE + t, d & 31);
}

// ============================================================================
// Cooperative Multi-Query Flash Prefill Kernel (8 query rows x 32 KV rows/tile!)
// Eliminates 8x redundant KV traffic during M=8..64 prefill/verify AND fuses
// online softmax + sigmoid(gate) + Act quantization (zero split_out scratch!).
// Grid: ((rows+7)/8, 8 head-pairs, 2 kv-heads), Block: 256 threads (8 warps).
// ============================================================================

template<int QT=8>
__global__ void gqa16_flash_prefill(const float *q, const float *gate,
                                    const half *k_swa, const half *v_swa,
                                    half *const *k_pages, half *const *v_pages,
                                    int8_t *const *k_q8_pages, int8_t *const *v_q8_pages,
                                    half *const *k_sc_pages, half *const *v_sc_pages,
                                    float *out_fp, Act *out_q,
                                    const int *d_pos, int rows, int n_swa, int swa_ring,
                                    int global_q8, float kq_scale, int write_fp) {
    constexpr int TILE_K = 4*QT;
    __shared__ alignas(16) half sh_k[TILE_K][128];
    __shared__ alignas(16) half sh_v[TILE_K][128];

    const int q_base = blockIdx.x * QT;
    const int h_pair = blockIdx.y; // 0..7
    const int kv = blockIdx.z;     // 0..1
    const int tid = threadIdx.x;
    const int wid = tid >> 5;      // 0..7 -> query row within tile!
    const int lane = tid & 31;

    const int t = q_base + wid;
    const bool valid_t = (t < rows);
    const int h0 = kv * 16 + 2 * h_pair;
    const int h1 = h0 + 1;

    const int pos0 = *d_pos;
    const int pos_t = pos0 + t;
    const int p_start_t = (n_swa > 0 && pos_t >= n_swa) ? (pos_t - n_swa + 1) : 0;

    const int tile_k_min = (n_swa > 0 && pos0 + q_base >= n_swa) ? (pos0 + q_base - n_swa + 1) : 0;
    const int tile_k_max = pos0 + min(rows, q_base + QT);

    float q0[4] = {}, q1[4] = {};
    if (valid_t) {
        const float *qp0 = q + size_t(t) * P + h0 * 128;
        const float *qp1 = q + size_t(t) * P + h1 * 128;
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            q0[d] = qp0[d * 32 + lane] * kq_scale;
            q1[d] = qp1[d * 32 + lane] * kq_scale;
        }
    }

    float m0 = -1e30f, l0 = 0.f, o0[4] = {};
    float m1 = -1e30f, l1 = 0.f, o1[4] = {};

    // 256 threads load 32 x 128 elements (16 elems/thread = 2 x uint4 FP16 or 2 x uint2 Q8_0)
    const int ld_r = tid >> 3;         // 0..31
    const int ld_c0 = (tid & 7) << 4;  // 0, 16, ..., 112
    const int ld_c1 = ld_c0 + 8;

    for (int p0 = tile_k_min; p0 < tile_k_max; p0 += TILE_K) {
        const int n_cur = min(TILE_K, tile_k_max - p0);
        if (ld_r < n_cur) {
            const int p = p0 + ld_r;
            if (swa_ring > 0) {
                const size_t base = (size_t(p % swa_ring) * 2 + kv) * 128;
                *reinterpret_cast<uint4 *>(&sh_k[ld_r][ld_c0]) = __ldg(reinterpret_cast<const uint4 *>(k_swa + base + ld_c0));
                *reinterpret_cast<uint4 *>(&sh_k[ld_r][ld_c1]) = __ldg(reinterpret_cast<const uint4 *>(k_swa + base + ld_c1));
                *reinterpret_cast<uint4 *>(&sh_v[ld_r][ld_c0]) = __ldg(reinterpret_cast<const uint4 *>(v_swa + base + ld_c0));
                *reinterpret_cast<uint4 *>(&sh_v[ld_r][ld_c1]) = __ldg(reinterpret_cast<const uint4 *>(v_swa + base + ld_c1));
            } else if (global_q8) {
                const int pg = p >> KV_PAGE_SHIFT;
                const int in_pg = p & KV_PAGE_MASK;
                const size_t base = (size_t(in_pg) * 2 + kv) * 128;
                const size_t sc_off = (size_t(in_pg) * 2 + kv) * 4 + (ld_c0 >> 5);
                const half ksc = __ldg(&k_sc_pages[pg][sc_off]);
                const half vsc = __ldg(&v_sc_pages[pg][sc_off]);
                load_kv8_to_sh(&sh_k[ld_r][ld_c0], nullptr, k_q8_pages[pg] + base + ld_c0, ksc, 1);
                load_kv8_to_sh(&sh_k[ld_r][ld_c1], nullptr, k_q8_pages[pg] + base + ld_c1, ksc, 1);
                load_kv8_to_sh(&sh_v[ld_r][ld_c0], nullptr, v_q8_pages[pg] + base + ld_c0, vsc, 1);
                load_kv8_to_sh(&sh_v[ld_r][ld_c1], nullptr, v_q8_pages[pg] + base + ld_c1, vsc, 1);
            } else {
                const int pg = p >> KV_PAGE_SHIFT;
                const int in_pg = p & KV_PAGE_MASK;
                const size_t base = (size_t(in_pg) * 2 + kv) * 128;
                *reinterpret_cast<uint4 *>(&sh_k[ld_r][ld_c0]) = __ldg(reinterpret_cast<const uint4 *>(k_pages[pg] + base + ld_c0));
                *reinterpret_cast<uint4 *>(&sh_k[ld_r][ld_c1]) = __ldg(reinterpret_cast<const uint4 *>(k_pages[pg] + base + ld_c1));
                *reinterpret_cast<uint4 *>(&sh_v[ld_r][ld_c0]) = __ldg(reinterpret_cast<const uint4 *>(v_pages[pg] + base + ld_c0));
                *reinterpret_cast<uint4 *>(&sh_v[ld_r][ld_c1]) = __ldg(reinterpret_cast<const uint4 *>(v_pages[pg] + base + ld_c1));
            }
        }
        __syncthreads();

        if (valid_t && p0 <= pos_t && p0 + n_cur > p_start_t) {
            const int r_beg = max(0, p_start_t - p0);
            const int r_end = min(n_cur, pos_t - p0 + 1);
            // Unroll across independent keys so the warp reductions can overlap.
            // Keep the online softmax recurrence in original causal order.
#pragma unroll 4
            for (int r = r_beg; r < r_end; ++r) {
                float k0 = __half2float(sh_k[r][0 * 32 + lane]);
                float k1 = __half2float(sh_k[r][1 * 32 + lane]);
                float k2 = __half2float(sh_k[r][2 * 32 + lane]);
                float k3 = __half2float(sh_k[r][3 * 32 + lane]);

                float s0 = sum(q0[0] * k0 + q0[1] * k1 + q0[2] * k2 + q0[3] * k3);
                float s1 = sum(q1[0] * k0 + q1[1] * k1 + q1[2] * k2 + q1[3] * k3);

                float v0 = __half2float(sh_v[r][0 * 32 + lane]);
                float v1 = __half2float(sh_v[r][1 * 32 + lane]);
                float v2 = __half2float(sh_v[r][2 * 32 + lane]);
                float v3 = __half2float(sh_v[r][3 * 32 + lane]);

                float nm0 = fmaxf(m0, s0);
                float e0 = expf(-fabsf(m0-s0));
                float alpha0 = (m0 >= s0) ? 1.f : e0;
                float w0 = (s0 >= m0) ? 1.f : e0;
                l0 = l0 * alpha0 + w0;
                o0[0] = fmaf(w0, v0, o0[0] * alpha0);
                o0[1] = fmaf(w0, v1, o0[1] * alpha0);
                o0[2] = fmaf(w0, v2, o0[2] * alpha0);
                o0[3] = fmaf(w0, v3, o0[3] * alpha0);
                m0 = nm0;

                float nm1 = fmaxf(m1, s1);
                float e1 = expf(-fabsf(m1-s1));
                float alpha1 = (m1 >= s1) ? 1.f : e1;
                float w1 = (s1 >= m1) ? 1.f : e1;
                l1 = l1 * alpha1 + w1;
                o1[0] = fmaf(w1, v0, o1[0] * alpha1);
                o1[1] = fmaf(w1, v1, o1[1] * alpha1);
                o1[2] = fmaf(w1, v2, o1[2] * alpha1);
                o1[3] = fmaf(w1, v3, o1[3] * alpha1);
                m1 = nm1;
            }
        }
        __syncthreads();
    }

    if (!valid_t) return;
    const float inv_l0 = l0 > 0.f ? (1.f / l0) : 0.f;
    const float inv_l1 = l1 > 0.f ? (1.f / l1) : 0.f;
    const float *gr0 = gate + size_t(t) * P + h0 * 128;
    const float *gr1 = gate + size_t(t) * P + h1 * 128;
    float *fp0 = (write_fp && out_fp) ? (out_fp + size_t(t) * P + h0 * 128) : nullptr;
    float *fp1 = (write_fp && out_fp) ? (out_fp + size_t(t) * P + h1 * 128) : nullptr;
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        const int off_d = d * 32 + lane;
        float v0 = o0[d] * inv_l0 * sig(gr0[off_d]);
        float v1 = o1[d] * inv_l1 * sig(gr1[off_d]);
        if (fp0) fp0[off_d] = v0;
        if (fp1) fp1[off_d] = v1;
        quant_warp_write(v0, out_q + size_t(h0 * 4 + d) * ACT_T_STRIDE + t, lane);
        quant_warp_write(v1, out_q + size_t(h1 * 4 + d) * ACT_T_STRIDE + t, lane);
    }
}

// Single-launch GPU tree path compaction across ALL layers + tap_buf!
// Grid: (n_layer + 1), Block: 256 threads.
// Requires path_slots strictly increasing with path_slots[0]==0 -> path_slots[k] >= k (zero clobber!).
__global__ void compact_tree_path_kv(
    const TreeState *__restrict__ ts,
    int n_layer, int swa_ring, int kv_width, int global_q8,
    half *const *k_swa_all, half *const *v_swa_all,
    half *const *const *k_pages_all, half *const *const *v_pages_all,
    int8_t *const *const *k_q8_all, int8_t *const *const *v_q8_all,
    half *const *const *k_sc_all, half *const *const *v_sc_all,
    const int *__restrict__ swa_pat, float *__restrict__ tap_buf, int tap_stride) {
    const int l = blockIdx.x;
    const int tid = threadIdx.x;
    const int pos0 = ts->pos;
    const int plen = ts->path_len;

    if (l < n_layer) {
        const int is_swa = swa_pat[l];
        for (int k = 1; k < plen; ++k) {
            const int src_slot = ts->path_slots[k];
            if (src_slot != k) {
                const int from = pos0 + src_slot;
                const int to = pos0 + k;
                if (is_swa) {
                    const size_t fo = size_t(from % swa_ring) * kv_width;
                    const size_t to_o = size_t(to % swa_ring) * kv_width;
                    half *kc = k_swa_all[l], *vc = v_swa_all[l];
                    for (int i = tid; i < kv_width; i += 256) {
                        kc[to_o + i] = kc[fo + i];
                        vc[to_o + i] = vc[fo + i];
                    }
                } else if (global_q8) {
                    const int fp = from >> KV_PAGE_SHIFT, tp = to >> KV_PAGE_SHIFT;
                    const size_t fo = size_t(from & KV_PAGE_MASK) * kv_width;
                    const size_t to_o = size_t(to & KV_PAGE_MASK) * kv_width;
                    int8_t *kd = k_q8_all[l][tp], *vd = v_q8_all[l][tp];
                    const int8_t *ks = k_q8_all[l][fp], *vs = v_q8_all[l][fp];
                    for (int i = tid; i < kv_width; i += 256) {
                        kd[to_o + i] = ks[fo + i];
                        vd[to_o + i] = vs[fo + i];
                    }
                    const int sc_w = kv_width >> 5;
                    const size_t sfo = size_t(from & KV_PAGE_MASK) * sc_w;
                    const size_t sto = size_t(to & KV_PAGE_MASK) * sc_w;
                    if (tid < sc_w) {
                        k_sc_all[l][tp][sto + tid] = k_sc_all[l][fp][sfo + tid];
                        v_sc_all[l][tp][sto + tid] = v_sc_all[l][fp][sfo + tid];
                    }
                } else {
                    const int fp = from >> KV_PAGE_SHIFT, tp = to >> KV_PAGE_SHIFT;
                    const size_t fo = size_t(from & KV_PAGE_MASK) * kv_width;
                    const size_t to_o = size_t(to & KV_PAGE_MASK) * kv_width;
                    half *kd = k_pages_all[l][tp], *vd = v_pages_all[l][tp];
                    const half *ks = k_pages_all[l][fp], *vs = v_pages_all[l][fp];
                    for (int i = tid; i < kv_width; i += 256) {
                        kd[to_o + i] = ks[fo + i];
                        vd[to_o + i] = vs[fo + i];
                    }
                }
            }
            __syncthreads();
        }
    } else if (tap_buf) {
        for (int k = 1; k < plen; ++k) {
            const int src_slot = ts->path_slots[k];
            if (src_slot != k) {
                const float *src = tap_buf + size_t(src_slot) * tap_stride;
                float *dst = tap_buf + size_t(k) * tap_stride;
                for (int i = tid; i < tap_stride; i += 256) dst[i] = src[i];
            }
            __syncthreads();
        }
    }
}
