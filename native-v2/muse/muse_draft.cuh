// Wizza Muse: Native DFlash2 Drafter Kernels
//  - Fused dynamic depthwise conv (pre-attn/pre-ffn & post-attn/post-ffn + residual + norm + quant)
//  - QK-RMSNorm + RoPE_NEOX + SWA Ring KV Inject (2112 slots -> rollback-safe!)
//  - Non-Causal SWA GQA 4:1 Attention over [injected_ring, noise_block]
//  - Exact 2-stage GPU Top-16 + Pairwise Transition Selector Lattice (all 30 quant types!)
#pragma once

// ============================================================================
// Fused DFlash2 Dynamic Depthwise Convolutions (kernel=2, group_size=16)
// Replaces 14+ GGML reshape/cont/repeat/pad/view/add/mul kernels per conv with 1 kernel!
// ============================================================================

// Pre-sublayer conv (side=0): reads x[0..B-1], dyn[0..B-1] (pitch=dyn_stride), base[side=0],
// writes conv_out (optional FP) and quantized Act[0..B-1] directly.
__global__ void dflash2_conv_in_quant(const float *x, const float *dyn, const float *base,
                                      float *out_fp, Act *out_q, int n_embd, int n_groups,
                                      int dyn_stride, int write_fp) {
    int t = blockIdx.z;
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n_embd) return;
    int g = i >> 4; // group_size = 16
    const float *dr = dyn + size_t(t) * dyn_stride;
    float w0 = base[i] + dr[g];
    float v = w0 * x[size_t(t) * P + i];
    if (t > 0) {
        float w1 = base[n_embd + i] + dr[n_groups + g];
        v = fmaf(w1, x[size_t(t - 1) * P + i], v);
    }
    if (write_fp && out_fp) out_fp[size_t(t) * P + i] = v;
    quant_warp_write(v, out_q + size_t(i >> 5) * ACT_T_STRIDE + t, threadIdx.x & 31);
}

// Post-sublayer conv (side=1) + Residual Add + Next RMSNorm + Act Quant!
__global__ void dflash2_conv_out_res_norm_quant(float *h, const float *sub_out, const float *dyn,
                                                const float *base, const float *next_w,
                                                float *norm_fp, Act *norm_q,
                                                int n_embd, int n_groups, int dyn_stride,
                                                float eps, int write_fp) {
    __shared__ float sh_ss[8];
    int t = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    float *hr = h + size_t(t) * P;
    const float *sr = sub_out + size_t(t) * P;
    const float *sr_prev = (t > 0) ? (sub_out + size_t(t - 1) * P) : nullptr;
    const float *dr = dyn + size_t(t) * dyn_stride;
    const float *base_s1 = base + size_t(2) * n_embd; // side=1 starts at 2*n_embd
    int dyn_s1 = 2 * n_groups;                        // side=1 dyn starts at 2*n_groups

    float hv[26];
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < 26; ++k) {
        int i = k * 256 + tid;
        float val = 0.f;
        if (i < n_embd) {
            int g = i >> 4;
            float w0 = base_s1[i] + dr[dyn_s1 + g];
            float cv = w0 * sr[i];
            if (sr_prev) {
                float w1 = base_s1[n_embd + i] + dr[dyn_s1 + n_groups + g];
                cv = fmaf(w1, sr_prev[i], cv);
            }
            val = hr[i] + cv;
            hr[i] = val;
        }
        hv[k] = val;
        ss = fmaf(val, val, ss);
    }
    if (!next_w) return;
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
    float *yr = norm_fp ? (norm_fp + size_t(t) * P) : nullptr;
    Act *qr = norm_q + t;
#pragma unroll
    for (int k = 0; k < 26; ++k) {
        int i = k * 256 + tid;
        if (i < n_embd) {
            float v = hv[k] * rstd * next_w[i];
            if (write_fp && yr) yr[i] = v;
            quant_warp_write(v, qr + size_t(i >> 5) * ACT_T_STRIDE, lane);
        }
    }
}

// ============================================================================
// Draft QK-RMSNorm + RoPE_NEOX + SWA Ring Inject / Noise-Block Store
// Grid: (n_head_kv=8, n_tokens) for inject, or (n_head=32 + n_head_kv=8, B) for noise block.
// Block: 32 threads (1 warp per 128-dim head).
// Lane l owns indices (l, l+32, l+64, l+96) -> NEOX pairs are (l, l+64) and (l+32, l+96)!
// ============================================================================

__global__ void draft_inject_kv_neox(const float *k_in, const float *v_in, const float *k_norm_w,
                                     half *k_cache, half *v_cache,
                                     const int *d_pos, int n_head_kv, int draft_ring,
                                     float freq_base, float eps) {
    int kh = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x; // 0..31
    int pos = (*d_pos) + t;
    const float *ki = k_in + size_t(t) * P + kh * 128;
    const float *vi = v_in + size_t(t) * P + kh * 128;

    float v0 = ki[lane], v1 = ki[lane + 32], v2 = ki[lane + 64], v3 = ki[lane + 96];
    float ss = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
    float rstd = rsqrtf(sum(ss) * (1.f / 128.f) + eps);
    v0 *= rstd * k_norm_w[lane];
    v1 *= rstd * k_norm_w[lane + 32];
    v2 *= rstd * k_norm_w[lane + 64];
    v3 *= rstd * k_norm_w[lane + 96];

    // LLAMA_ROPE_TYPE_NEOX: pairs (lane, lane+64) and (lane+32, lane+96)
    float inv0 = powf(freq_base, -float(2 * lane) / 128.f);
    float inv1 = powf(freq_base, -float(2 * (lane + 32)) / 128.f);
    float s0, c0, s1, c1;
    __sincosf(float(pos) * inv0, &s0, &c0);
    __sincosf(float(pos) * inv1, &s1, &c1);
    float r0 = v0 * c0 - v2 * s0, r2 = v0 * s0 + v2 * c0;
    float r1 = v1 * c1 - v3 * s1, r3 = v1 * s1 + v3 * c1;

    int slot = pos % draft_ring;
    size_t off = (size_t(slot) * n_head_kv + kh) * 128;
    half *kd = k_cache + off;
    half *vd = v_cache + off;
    kd[lane] = __float2half(r0); kd[lane + 32] = __float2half(r1);
    kd[lane + 64] = __float2half(r2); kd[lane + 96] = __float2half(r3);
    vd[lane] = __float2half(vi[lane]); vd[lane + 32] = __float2half(vi[lane + 32]);
    vd[lane + 64] = __float2half(vi[lane + 64]); vd[lane + 96] = __float2half(vi[lane + 96]);
}

__global__ void draft_qk_norm_rope_neox(float *q, const float *k_in, const float *v_in,
                                        const float *q_norm_w, const float *k_norm_w,
                                        half *k_noise, half *v_noise,
                                        const int *d_pos, int n_head, int n_head_kv,
                                        float freq_base, float eps) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x;
    int pos = (*d_pos) + t;
    float inv0 = powf(freq_base, -float(2 * lane) / 128.f);
    float inv1 = powf(freq_base, -float(2 * (lane + 32)) / 128.f);
    float s0, c0, s1, c1;
    __sincosf(float(pos) * inv0, &s0, &c0);
    __sincosf(float(pos) * inv1, &s1, &c1);

    if (h < n_head) {
        float *qh = q + size_t(t) * P + h * 128;
        float v0 = qh[lane], v1 = qh[lane + 32], v2 = qh[lane + 64], v3 = qh[lane + 96];
        float ss = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
        float rstd = rsqrtf(sum(ss) * (1.f / 128.f) + eps);
        v0 *= rstd * q_norm_w[lane];
        v1 *= rstd * q_norm_w[lane + 32];
        v2 *= rstd * q_norm_w[lane + 64];
        v3 *= rstd * q_norm_w[lane + 96];
        qh[lane]      = v0 * c0 - v2 * s0;
        qh[lane + 64] = v0 * s0 + v2 * c0;
        qh[lane + 32] = v1 * c1 - v3 * s1;
        qh[lane + 96] = v1 * s1 + v3 * c1;
    } else {
        int kh = h - n_head;
        const float *ki = k_in + size_t(t) * P + kh * 128;
        const float *vi = v_in + size_t(t) * P + kh * 128;
        float v0 = ki[lane], v1 = ki[lane + 32], v2 = ki[lane + 64], v3 = ki[lane + 96];
        float ss = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
        float rstd = rsqrtf(sum(ss) * (1.f / 128.f) + eps);
        v0 *= rstd * k_norm_w[lane];
        v1 *= rstd * k_norm_w[lane + 32];
        v2 *= rstd * k_norm_w[lane + 64];
        v3 *= rstd * k_norm_w[lane + 96];
        size_t off = (size_t(t) * n_head_kv + kh) * 128;
        k_noise[off + lane]      = __float2half(v0 * c0 - v2 * s0);
        k_noise[off + lane + 64] = __float2half(v0 * s0 + v2 * c0);
        k_noise[off + lane + 32] = __float2half(v1 * c1 - v3 * s1);
        k_noise[off + lane + 96] = __float2half(v1 * s1 + v3 * c1);
        v_noise[off + lane]      = __float2half(vi[lane]);
        v_noise[off + lane + 32] = __float2half(vi[lane + 32]);
        v_noise[off + lane + 64] = __float2half(vi[lane + 64]);
        v_noise[off + lane + 96] = __float2half(vi[lane + 96]);
    }
}

// ============================================================================
// Draft Non-Causal SWA GQA 4:1 Attention + Direct Act Quant for wo!
// Attends over [injected context in (pos_q - 2048, pos0), all B noise tokens]
// without mutating the persistent injected KV ring!
// Grid: (n_head_kv=8, B), Block: 128 threads (4 warps, 1 Q head per warp).
// ============================================================================

__global__ void draft_noncausal_swa_attn_quant(const float *q,
                                               const half *k_cache, const half *v_cache,
                                               const half *k_noise, const half *v_noise,
                                               float *out_fp, Act *out_q,
                                               const int *d_pos0, int B, int n_head_kv,
                                               int n_swa, int draft_ring, float kq_scale, int write_fp) {
    constexpr int TILE_K = 16;
    __shared__ alignas(16) half sh_k[TILE_K][128];
    __shared__ alignas(16) half sh_v[TILE_K][128];

    const int kv = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;  // 0..3
    const int lane = tid & 31;
    const int h = kv * 4 + wid;

    const int pos0 = *d_pos0;
    const int pos_q = pos0 + t;
    const int ctx_beg = (pos_q >= n_swa) ? (pos_q - n_swa + 1) : 0;
    const int ctx_end = pos0; // exclusive (injected context is [0, pos0 - 1])

    const float *qp = q + size_t(t) * P + h * 128;
    float qv[4];
#pragma unroll
    for (int d = 0; d < 4; ++d) qv[d] = qp[d * 32 + lane] * kq_scale;

    float m = -1e30f, l = 0.f, o[4] = {};

    // 128 threads -> each thread loads 2 uint4s (16 halfs) to fill TILE_K=16 x 128!
    const int ld_c = (tid & 15) << 3;
    const int ld_r0 = tid >> 4; // 0..7

    // 1. Attend over injected context KV ring [ctx_beg, ctx_end)
    for (int p0 = ctx_beg; p0 < ctx_end; p0 += TILE_K) {
        int n_cur = min(TILE_K, ctx_end - p0);
        if (ld_r0 < n_cur) {
            int slot = (p0 + ld_r0) % draft_ring;
            size_t off = (size_t(slot) * n_head_kv + kv) * 128 + ld_c;
            *reinterpret_cast<uint4 *>(&sh_k[ld_r0][ld_c]) = __ldg(reinterpret_cast<const uint4 *>(k_cache + off));
            *reinterpret_cast<uint4 *>(&sh_v[ld_r0][ld_c]) = __ldg(reinterpret_cast<const uint4 *>(v_cache + off));
        }
        int ld_r1 = ld_r0 + 8;
        if (ld_r1 < n_cur) {
            int slot = (p0 + ld_r1) % draft_ring;
            size_t off = (size_t(slot) * n_head_kv + kv) * 128 + ld_c;
            *reinterpret_cast<uint4 *>(&sh_k[ld_r1][ld_c]) = __ldg(reinterpret_cast<const uint4 *>(k_cache + off));
            *reinterpret_cast<uint4 *>(&sh_v[ld_r1][ld_c]) = __ldg(reinterpret_cast<const uint4 *>(v_cache + off));
        }
        __syncthreads();
        for (int r = 0; r < n_cur; ++r) {
            float k0 = __half2float(sh_k[r][lane]);
            float k1 = __half2float(sh_k[r][32 + lane]);
            float k2 = __half2float(sh_k[r][64 + lane]);
            float k3 = __half2float(sh_k[r][96 + lane]);
            float s = sum(qv[0] * k0 + qv[1] * k1 + qv[2] * k2 + qv[3] * k3);
            float nm = fmaxf(m, s);
            float alpha = expf(m - nm);
            float w = expf(s - nm);
            l = l * alpha + w;
            o[0] = fmaf(w, __half2float(sh_v[r][lane]),      o[0] * alpha);
            o[1] = fmaf(w, __half2float(sh_v[r][32 + lane]), o[1] * alpha);
            o[2] = fmaf(w, __half2float(sh_v[r][64 + lane]), o[2] * alpha);
            o[3] = fmaf(w, __half2float(sh_v[r][96 + lane]), o[3] * alpha);
            m = nm;
        }
        __syncthreads();
    }

    // 2. Attend over ALL B noise-block tokens (non-causal, B <= 16 fits in 1 tile!)
    for (int idx = tid; idx < B * 128; idx += 128) {
        int r = idx >> 7, c = idx & 127;
        size_t off = (size_t(r) * n_head_kv + kv) * 128 + c;
        sh_k[r][c] = k_noise[off];
        sh_v[r][c] = v_noise[off];
    }
    __syncthreads();
    for (int r = 0; r < B; ++r) {
        float k0 = __half2float(sh_k[r][lane]);
        float k1 = __half2float(sh_k[r][32 + lane]);
        float k2 = __half2float(sh_k[r][64 + lane]);
        float k3 = __half2float(sh_k[r][96 + lane]);
        float s = sum(qv[0] * k0 + qv[1] * k1 + qv[2] * k2 + qv[3] * k3);
        float nm = fmaxf(m, s);
        float alpha = expf(m - nm);
        float w = expf(s - nm);
        l = l * alpha + w;
        o[0] = fmaf(w, __half2float(sh_v[r][lane]),      o[0] * alpha);
        o[1] = fmaf(w, __half2float(sh_v[r][32 + lane]), o[1] * alpha);
        o[2] = fmaf(w, __half2float(sh_v[r][64 + lane]), o[2] * alpha);
        o[3] = fmaf(w, __half2float(sh_v[r][96 + lane]), o[3] * alpha);
        m = nm;
    }

    float inv_l = l > 0.f ? (1.f / l) : 0.f;
    // Write attn_out into sh_k (reused as float-aligned? No, quant_warp_write needs contiguous 32!)
    // Since lane owns (lane, lane+32, lane+64, lane+96), each group d=0..3 IS 32 contiguous lanes!
    float *op = out_fp ? (out_fp + size_t(t) * P + h * 128) : nullptr;
    Act *qp_out = out_q + size_t(h * 4) * ACT_T_STRIDE + t;
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        float v = o[d] * inv_l;
        if (write_fp && op) op[d * 32 + lane] = v;
        quant_warp_write(v, qp_out + size_t(d) * ACT_T_STRIDE, lane);
    }
}

// ============================================================================
// Cooperative Split-K Multi-Token Draft Non-Causal SWA GQA 4:1 Attention!
// Grid: (n_splits=8, n_head_kv=8, (B+7)/8), Block: 256 threads (8 warps).
// Each warp owns 1 token t and ALL 4 Q heads for kv -> reads 42 MB draft KV ring
// ONCE (B<=8) or TWICE (B=16) instead of 16x (671 MB!), across 64-128 CTAs!
// Uses dead `o_buf` (max 2.0 MB <= 5.0 MB) + `split_m` + `split_l` (0 extra VRAM!).
// ============================================================================
__global__ void __launch_bounds__(256, 2) draft_noncausal_swa_attn_split(
    const float *__restrict__ q,
    const half *__restrict__ k_cache, const half *__restrict__ v_cache,
    const half *__restrict__ k_noise, const half *__restrict__ v_noise,
    float *__restrict__ part_out, float *__restrict__ part_m, float *__restrict__ part_l,
    const int *__restrict__ d_pos0, int B, int n_head_kv, int n_splits,
    int n_swa, int draft_ring, float kq_scale) {
    constexpr int TILE_K = 16;
    __shared__ alignas(16) half sh_k[TILE_K][128];
    __shared__ alignas(16) half sh_v[TILE_K][128];

    const int sp = blockIdx.x;
    const int kv = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int t = blockIdx.z * 8 + wid;
    const bool valid_t = (t < B);

    const int pos0 = *d_pos0;
    const int pos_q = pos0 + t;
    const int ctx_beg_t = (pos_q >= n_swa) ? (pos_q - n_swa + 1) : 0;
    const int blk_lo = (pos0 >= n_swa) ? (pos0 - n_swa + 1) : 0;
    const int ctx_len = max(0, pos0 - blk_lo);
    const int n_tiles = (ctx_len + TILE_K - 1) / TILE_K;
    const int tiles_per_sp = (n_tiles + n_splits - 1) / n_splits;
    const int k_beg = blk_lo + sp * tiles_per_sp * TILE_K;
    const int k_end = min(pos0, k_beg + tiles_per_sp * TILE_K);
    const bool do_noise = (sp == n_splits - 1);
    const int n_head = n_head_kv * 4;

    if (k_beg >= k_end && !do_noise) {
        if (valid_t && lane < 4) {
            const size_t idx = (size_t(t) * n_head + (kv * 4 + lane)) * n_splits + sp;
            part_m[idx] = -1e30f;
            part_l[idx] = 0.f;
        }
        return;
    }

    float qv[4][4] = {};
    if (valid_t) {
#pragma unroll
        for (int hq = 0; hq < 4; ++hq) {
            const float *qp = q + size_t(t) * P + (kv * 4 + hq) * 128;
#pragma unroll
            for (int d = 0; d < 4; ++d) qv[hq][d] = qp[d * 32 + lane] * kq_scale;
        }
    }
    float mv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float lv[4] = {0.f, 0.f, 0.f, 0.f};
    float ov[4][4] = {};

    const int ld_r = tid >> 4;         // 0..15
    const int ld_c = (tid & 15) << 3;  // 0, 8, ..., 120

    // 1. Cooperative injected-ring context loop (1x uint4 load shared by 8 tokens x 4 Q heads!)
    for (int p0 = k_beg; p0 < k_end; p0 += TILE_K) {
        const int n_cur = min(TILE_K, k_end - p0);
        if (ld_r < n_cur) {
            const int slot = (p0 + ld_r) % draft_ring;
            const size_t off = (size_t(slot) * n_head_kv + kv) * 128 + ld_c;
            *reinterpret_cast<uint4 *>(&sh_k[ld_r][ld_c]) = __ldg(reinterpret_cast<const uint4 *>(k_cache + off));
            *reinterpret_cast<uint4 *>(&sh_v[ld_r][ld_c]) = __ldg(reinterpret_cast<const uint4 *>(v_cache + off));
        }
        __syncthreads();
        if (valid_t && p0 + n_cur > ctx_beg_t) {
            const int r_beg = max(0, ctx_beg_t - p0);
#pragma unroll 4
            for (int r = r_beg; r < n_cur; ++r) {
                const float k0 = __half2float(sh_k[r][lane]);
                const float k1 = __half2float(sh_k[r][32 + lane]);
                const float k2 = __half2float(sh_k[r][64 + lane]);
                const float k3 = __half2float(sh_k[r][96 + lane]);
                const float v0 = __half2float(sh_v[r][lane]);
                const float v1 = __half2float(sh_v[r][32 + lane]);
                const float v2 = __half2float(sh_v[r][64 + lane]);
                const float v3 = __half2float(sh_v[r][96 + lane]);
#pragma unroll
                for (int hq = 0; hq < 4; ++hq) {
                    const float s = sum(qv[hq][0] * k0 + qv[hq][1] * k1 + qv[hq][2] * k2 + qv[hq][3] * k3);
                    const float nm = fmaxf(mv[hq], s);
                    const float e = expf(-fabsf(mv[hq] - s));
                    const float alpha = (mv[hq] >= s) ? 1.f : e;
                    const float w = (s >= mv[hq]) ? 1.f : e;
                    lv[hq] = lv[hq] * alpha + w;
                    ov[hq][0] = fmaf(w, v0, ov[hq][0] * alpha);
                    ov[hq][1] = fmaf(w, v1, ov[hq][1] * alpha);
                    ov[hq][2] = fmaf(w, v2, ov[hq][2] * alpha);
                    ov[hq][3] = fmaf(w, v3, ov[hq][3] * alpha);
                    mv[hq] = nm;
                }
            }
        }
        __syncthreads();
    }

    // 2. Final split appends all B non-causal noise tokens (shared across all 8 warps in SMEM!)
    if (do_noise) {
        if (ld_r < B) {
            const size_t off = (size_t(ld_r) * n_head_kv + kv) * 128 + ld_c;
            *reinterpret_cast<uint4 *>(&sh_k[ld_r][ld_c]) = __ldg(reinterpret_cast<const uint4 *>(k_noise + off));
            *reinterpret_cast<uint4 *>(&sh_v[ld_r][ld_c]) = __ldg(reinterpret_cast<const uint4 *>(v_noise + off));
        }
        __syncthreads();
        if (valid_t) {
            for (int r = 0; r < B; ++r) {
                const float k0 = __half2float(sh_k[r][lane]);
                const float k1 = __half2float(sh_k[r][32 + lane]);
                const float k2 = __half2float(sh_k[r][64 + lane]);
                const float k3 = __half2float(sh_k[r][96 + lane]);
                const float v0 = __half2float(sh_v[r][lane]);
                const float v1 = __half2float(sh_v[r][32 + lane]);
                const float v2 = __half2float(sh_v[r][64 + lane]);
                const float v3 = __half2float(sh_v[r][96 + lane]);
#pragma unroll
                for (int hq = 0; hq < 4; ++hq) {
                    const float s = sum(qv[hq][0] * k0 + qv[hq][1] * k1 + qv[hq][2] * k2 + qv[hq][3] * k3);
                    const float nm = fmaxf(mv[hq], s);
                    const float e = expf(-fabsf(mv[hq] - s));
                    const float alpha = (mv[hq] >= s) ? 1.f : e;
                    const float w = (s >= mv[hq]) ? 1.f : e;
                    lv[hq] = lv[hq] * alpha + w;
                    ov[hq][0] = fmaf(w, v0, ov[hq][0] * alpha);
                    ov[hq][1] = fmaf(w, v1, ov[hq][1] * alpha);
                    ov[hq][2] = fmaf(w, v2, ov[hq][2] * alpha);
                    ov[hq][3] = fmaf(w, v3, ov[hq][3] * alpha);
                    mv[hq] = nm;
                }
            }
        }
    }

    if (!valid_t) return;
#pragma unroll
    for (int hq = 0; hq < 4; ++hq) {
        const size_t idx = (size_t(t) * n_head + (kv * 4 + hq)) * n_splits + sp;
        float *dst = part_out + idx * 128;
#pragma unroll
        for (int d = 0; d < 4; ++d) dst[d * 32 + lane] = ov[hq][d];
        if (lane == 0) {
            part_m[idx] = mv[hq];
            part_l[idx] = lv[hq];
        }
    }
}

__global__ void draft_swa_reduce_quant(const float *__restrict__ part_out,
                                       const float *__restrict__ part_m,
                                       const float *__restrict__ part_l,
                                       float *__restrict__ out_fp, Act *__restrict__ out_q,
                                       int n_head, int n_splits, int write_fp) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int d = threadIdx.x; // 0..127
    const size_t base = (size_t(t) * n_head + h) * n_splits;
    float gm = -1e30f;
    for (int sp = 0; sp < n_splits; ++sp) gm = fmaxf(gm, part_m[base + sp]);
    float gl = 0.f, acc = 0.f;
    for (int sp = 0; sp < n_splits; ++sp) {
        const float l = part_l[base + sp];
        if (l > 0.f) {
            const float w = expf(part_m[base + sp] - gm);
            gl += l * w;
            acc = fmaf(part_out[(base + sp) * 128 + d], w, acc);
        }
    }
    const float v = (gl > 0.f) ? (acc / gl) : 0.f;
    if (write_fp && out_fp) out_fp[size_t(t) * P + h * 128 + d] = v;
    quant_warp_write(v, out_q + size_t(h * 4 + (d >> 5)) * ACT_T_STRIDE + t, d & 31);
}

// ============================================================================
// Exact 2-Stage GPU Top-16 for DFlash2 Selector Lattice
// Finds the exact top-16 (token_id, logit) per row over V = 202,048 in ~18 us!
// ============================================================================

struct CandPair {
    float v;
    int id;
};

__device__ __forceinline__ bool cand_better(const CandPair &a, const CandPair &b) {
    return (a.v > b.v) || (a.v == b.v && a.id < b.id);
}

// Stage 1: Grid = (256 chunks, n_rows), Block = 256 threads (8 warps).
// 256 * 256 = 65,536 threads -> ceil(202,048 / 65,536) = 4 elements per thread!
// Keeping all 4 elements in registers guarantees MATHEMATICALLY 100% EXACT top-16!
__global__ void top16_stage1(const float *logits, CandPair *stage1_out, int vocab) {
    __shared__ CandPair sh[8 * 16]; // 128 pairs = 1 KB
    const int chunk = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const float *lr = logits + size_t(row) * vocab;
    const int stride = gridDim.x * blockDim.x;
    const int start = chunk * blockDim.x + tid;

    CandPair local[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) local[j] = {-1e38f, -1};
    int slot = 0;
    for (int i = start; i < vocab; i += stride) {
        CandPair c = {lr[i], i};
        if (slot < 4) {
            local[slot++] = c;
        } else {
            // Only triggered if vocab > 262,144: replace worst of local[0..3]
            int wj = 0;
#pragma unroll
            for (int j = 1; j < 4; ++j)
                if (cand_better(local[wj], local[j])) wj = j;
            if (cand_better(c, local[wj])) local[wj] = c;
        }
    }

    // Stage 1: single-pass 4-register top-16 with early-skip running threshold (bit-exact vs full sort!)
    // Extract exact warp top-16: avoid scanning untouched slots using a running warp cutoff?
    // Even faster & 100% bit-exact: keep local[4] sorted descending once, then pop head in O(1)!
    CandPair sorted[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) sorted[j] = local[j];
#pragma unroll
    for (int i = 0; i < 3; ++i) {
#pragma unroll
        for (int j = i + 1; j < 4; ++j) {
            if (cand_better(sorted[j], sorted[i])) {
                CandPair tmp = sorted[i]; sorted[i] = sorted[j]; sorted[j] = tmp;
            }
        }
    }
    int head_idx = 0;
    for (int k = 0; k < 16; ++k) {
        CandPair cur = (head_idx < 4) ? sorted[head_idx] : CandPair{-1e38f, -1};
        CandPair wmax = cur;
#pragma unroll
        for (int off = 16; off; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffff, wmax.v, off);
            int oid = __shfl_xor_sync(0xffffffff, wmax.id, off);
            CandPair o = {ov, oid};
            if (cand_better(o, wmax)) wmax = o;
        }
        if (lane == 0) sh[wid * 16 + k] = wmax;
        if (cur.id == wmax.id && head_idx < 4) ++head_idx;
    }
    __syncthreads();

    // Warp 0 reduces 8*16 = 128 candidates (4 sorted-ish per lane) into block top-16
    if (wid == 0) {
        CandPair fin[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) fin[j] = sh[lane + j * 32];
#pragma unroll
        for (int i = 0; i < 3; ++i) {
#pragma unroll
            for (int j = i + 1; j < 4; ++j) {
                if (cand_better(fin[j], fin[i])) {
                    CandPair tmp = fin[i]; fin[i] = fin[j]; fin[j] = tmp;
                }
            }
        }
        int fhead = 0;
        CandPair *dst = stage1_out + (size_t(row) * gridDim.x + chunk) * 16;
        for (int k = 0; k < 16; ++k) {
            CandPair cur = (fhead < 4) ? fin[fhead] : CandPair{-1e38f, -1};
            CandPair wmax = cur;
#pragma unroll
            for (int off = 16; off; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffff, wmax.v, off);
                int oid = __shfl_xor_sync(0xffffffff, wmax.id, off);
                CandPair o = {ov, oid};
                if (cand_better(o, wmax)) wmax = o;
            }
            if (lane == 0) dst[k] = wmax;
            if (cur.id == wmax.id && fhead < 4) ++fhead;
        }
    }
}

// Stage 2: Grid = (1, n_rows), Block = 256 threads -> reduces 256*16 = 4096 candidates (16 per thread) into exact top-16!
__global__ void top16_stage2(const CandPair *stage1_out, int *cand_ids, float *unary_vals, int n_chunks) {
    __shared__ CandPair sh[8 * 16];
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int total = n_chunks * 16; // 4096
    const CandPair *src = stage1_out + size_t(row) * total;

    CandPair local[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        int idx = tid + j * 256;
        local[j] = (idx < total) ? src[idx] : CandPair{-1e38f, -1};
    }
    for (int k = 0; k < 16; ++k) {
        CandPair cur = local[0];
        int bj = 0;
#pragma unroll
        for (int j = 1; j < 16; ++j)
            if (cand_better(local[j], cur)) { cur = local[j]; bj = j; }
        CandPair wmax = cur;
#pragma unroll
        for (int off = 16; off; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffff, wmax.v, off);
            int oid = __shfl_xor_sync(0xffffffff, wmax.id, off);
            CandPair o = {ov, oid};
            if (cand_better(o, wmax)) wmax = o;
        }
        if (lane == 0) sh[wid * 16 + k] = wmax;
        if (local[bj].id == wmax.id) local[bj] = {-1e38f, -1};
    }
    __syncthreads();

    if (wid == 0) {
        CandPair fin[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) fin[j] = sh[lane + j * 32];
        int *id_dst = cand_ids + size_t(row) * 16;
        float *val_dst = unary_vals + size_t(row) * 16;
        for (int k = 0; k < 16; ++k) {
            CandPair cur = fin[0];
            int bj = 0;
#pragma unroll
            for (int j = 1; j < 4; ++j)
                if (cand_better(fin[j], cur)) { cur = fin[j]; bj = j; }
            CandPair wmax = cur;
#pragma unroll
            for (int off = 16; off; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffff, wmax.v, off);
                int oid = __shfl_xor_sync(0xffffffff, wmax.id, off);
                CandPair o = {ov, oid};
                if (cand_better(o, wmax)) wmax = o;
            }
            if (lane == 0) {
                id_dst[k] = wmax.id;
                val_dst[k] = wmax.v;
            }
            if (fin[bj].id == wmax.id) fin[bj] = {-1e38f, -1};
        }
    }
}

// ============================================================================
// GPU Pairwise Transition Scorer for DFlash2 Selector Lattice
// Computes score[r][p][k] = dot(next[cand[r][k]], prev[pred_id] * gate[r]) + unary[r][k]
// Works for ANY of the 30 quant types on selector_predecessor / selector_successor!
// Grid: (n_draft, 16), Block: 256 threads (rank = 256 -> 1 thread per rank dim!)
// ============================================================================

__device__ __forceinline__ float decode_elem_256(const W &w, int row_id, int i) {
    const byte_t *row = w.p + size_t(row_id) * w.bytes;
    if (w.type == 2) {
        // Fast path for Q4_0 (standard DFlash2 format)
        const auto &b = reinterpret_cast<const block_q4_0 *>(row)[i >> 5];
        int sub = i & 31;
        int q = (sub < 16) ? (b.qs[sub] & 15) : (b.qs[sub - 16] >> 4);
        return float(b.d) * float(q - 8);
    }
    int bw = block_width_of(w.type), nb = w.n / bw, bs = w.bytes / nb;
    return coefficient(w.type, row + size_t(i / bw) * bs, i % bw, bw);
}

// Each candidate is shared by all sixteen predecessor blocks. Read and
// decode its mapped weight once into idle FFN workspace before the walk.
__global__ void gather_selector_next(W w, const int *ids, float *rows) {
    int i = blockIdx.x;
    rows[i*256+threadIdx.x] = decode_elem_256(w, ids[i], threadIdx.x);
}

__global__ void dflash2_selector_score(W w_prev, const float *next_rows,
                                       const float *gate, const int *cand_ids, const float *unary,
                                       const int *d_anchor, float *scores, int n_draft) {
    // blockIdx.x = r in [0..n_draft-1], blockIdx.y = p in [0..15] (predecessor index)
    // For r == 0, only p == 0 is needed (predecessor is *d_anchor); replicate or only compute p==0.
    int r = blockIdx.x;
    int p = blockIdx.y;
    if (r == 0 && p > 0) return;

    int tid = threadIdx.x; // 0..255 (exact selector_rank = 256!)
    int wid = tid >> 5;
    int lane = tid & 31;
    // Preload `cond` ONCE into shared memory (1 __syncthreads total instead of 32!).
    // 8 warps compute 2 candidates each (k = wid and k = wid + 8) in pure warp-parallel registers!
    __shared__ float sh_cond[256];

    int pred_id = (r == 0) ? (*d_anchor) : cand_ids[(r - 1) * 16 + p];
    float g = gate[size_t(r) * P + tid];
    sh_cond[tid] = decode_elem_256(w_prev, pred_id, tid) * g;
    __syncthreads();

    float *dst = scores + (size_t(r) * 16 + p) * 16;
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int k = wid + pass * 8;
        const float *nr = next_rows + (r * 16 + k) * 256;
        float acc = 0.f;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int d = c * 32 + lane;
            acc = fmaf(nr[d], sh_cond[d], acc);
        }
        float tot = sum(acc);
        if (!lane) dst[k] = tot + unary[r * 16 + k];
    }
}

// GPU-side DFlash2 lattice walk (matches Python _walk_dflash2_lattice bit-for-bit).
// Grid: (1), Block: (32). Eliminates D2H transfer of 15x16x16 scores per speculative round!
__global__ void dflash2_walk_lattice(const int *cand_ids, const float *scores,
                                     int n_draft, float temp, const float *u_rand,
                                     int *out_proposed, float *out_q_probs) {
    int lane = threadIdx.x;
    __shared__ float sh_q[16];
    __shared__ int sh_idx[16];
    __shared__ int sh_pred;
    int pred_idx = 0;

    for (int r = 0; r < n_draft; ++r) {
        const float s = (lane < 16) ? scores[(size_t(r) * 16 + pred_idx) * 16 + lane] : -1e38f;
        const int cid = (lane < 16) ? cand_ids[r * 16 + lane] : 0x7fffffff;

        if (temp <= 0.f) {
            float bv = s;
            int bi = lane;
#pragma unroll
            for (int off = 16; off; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffff, bv, off);
                int oi = __shfl_xor_sync(0xffffffff, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            pred_idx = __shfl_sync(0xffffffff, bi, 0);
            if (lane == 0) {
                out_proposed[r] = cand_ids[r * 16 + pred_idx];
            }
        } else {
            float vmax = mx(s);
            float ex = (lane < 16) ? expf((s - vmax) / temp) : 0.f;
            float denom = sum(ex);
            float q = (lane < 16 && denom > 0.f) ? (ex / denom) : 0.f;
            if (lane < 16 && out_q_probs) out_q_probs[r * 16 + lane] = q;

            int rank = 0;
            for (int j = 0; j < 16; ++j) {
                int oc = __shfl_sync(0xffffffff, cid, j);
                if (lane < 16 && (oc < cid || (oc == cid && j < lane))) ++rank;
            }
            if (lane < 16) {
                sh_q[rank] = q;
                sh_idx[rank] = lane;
            }
            __syncwarp();
            if (lane == 0) {
                float u = u_rand ? u_rand[r] : 0.f;
                float acc = 0.f;
                int chosen = -1;
                for (int k = 0; k < 16; ++k) {
                    acc += sh_q[k];
                    if (u < acc) { chosen = sh_idx[k]; break; }
                }
                if (chosen < 0) {
                    float bv = -1e38f;
                    int bi = 0;
                    for (int k = 0; k < 16; ++k) {
                        float vk = scores[(size_t(r) * 16 + pred_idx) * 16 + k];
                        if (vk > bv) { bv = vk; bi = k; }
                    }
                    chosen = bi;
                }
                sh_pred = chosen;
                out_proposed[r] = cand_ids[r * 16 + chosen];
            }
            __syncwarp();
            pred_idx = sh_pred;
        }
    }
}
