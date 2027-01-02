// Wizza Native Nemo — SM80+ INT8 Tensor Core (mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32)
// Automatic DP4A fallback on SM75 (Turing) and for unsupported quantization formats.
#pragma once

__device__ __forceinline__ void mma_m16n8k32_s8(
    int32_t d[4], const uint32_t a[4], const uint32_t b[2], const int32_t c[4]) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
#else
    (void)a; (void)b;
    d[0] = c[0]; d[1] = c[1]; d[2] = c[2]; d[3] = c[3];
#endif
}

// Extracts 8 signed int8 weights for one 32-element group j and sub-word tid in [0..3]:
//   w0 = bytes [tid*4 .. tid*4+3], w1 = bytes [16+tid*4 .. 16+tid*4+3]
// Outputs per-row scales (d0 for first 16 elements, d1 for second 16 elements) and optional qsum coeff.
// Returns false if split_halves (d0 != d1) so caller executes two exact half-MMAs.
template <int Q>
__device__ __forceinline__ bool unpack_tc_w(const byte_t *row, int j, int tid,
                                            uint32_t &w0, uint32_t &w1,
                                            float &d0, float &d1,
                                            float &bias_coeff) {
    bias_coeff = 0.f;
    if constexpr (Q == 8) {
        const auto &b = ((const block_q8_0 *)row)[j];
        const uint16_t *q0 = reinterpret_cast<const uint16_t *>(b.qs + 4 * tid);
        const uint16_t *q1 = reinterpret_cast<const uint16_t *>(b.qs + 16 + 4 * tid);
        w0 = uint32_t(q0[0]) | (uint32_t(q0[1]) << 16);
        w1 = uint32_t(q1[0]) | (uint32_t(q1[1]) << 16);
        d0 = d1 = float(b.d);
        return true;
    } else if constexpr (Q == 2) {
        const auto &b = ((const block_q4_0 *)row)[j];
        int q_lo = pack4(b.qs + 4 * tid);
        w0 = __vsub4(unsigned(q_lo) & 0x0f0f0f0fu, 0x08080808u);
        w1 = __vsub4((unsigned(q_lo) >> 4) & 0x0f0f0f0fu, 0x08080808u);
        d0 = d1 = float(b.d);
        return true;
    } else if constexpr (Q == 12) {
        const byte_t *p = row + (j / 8) * 144;
        int g = j & 7;
        uint8_t sc, mn;
        get_scale_min_k4(g, p + 4, &sc, &mn);
        d0 = d1 = nano_half(p) * sc;
        bias_coeff = -nano_half(p + 2) * mn;
        const byte_t *qs = p + 16 + (g >> 1) * 32;
        int sh = 4 * (g & 1);
        w0 = (unsigned(pack4(qs + 4 * tid)) >> sh) & 0x0f0f0f0fu;
        w1 = (unsigned(pack4(qs + 16 + 4 * tid)) >> sh) & 0x0f0f0f0fu;
        return true;
    } else if constexpr (Q == 16) {
        const auto &b = ((const block_iq2_xxs *)row)[j / 8];
        int u = j & 7;
        const uint16_t *q = b.qs + 4 * u;
        uint32_t q_idx = uint32_t(q[0]) | (uint32_t(q[1]) << 16);
        uint32_t bits = uint32_t(q[2]) | (uint32_t(q[3]) << 16);
        d0 = d1 = float(b.d) * (0.5f + (bits >> 28)) * 0.25f;
        int i0 = tid >> 1, h0 = tid & 1;
        unsigned s0 = (bits >> (7 * i0)) & 127u;
        const unsigned *g0 = reinterpret_cast<const unsigned *>(iq2xxs_grid + ((q_idx >> (8 * i0)) & 255u));
        uint64_t sl0 = sign_lanes(s0);
        unsigned m0 = h0 ? unsigned(sl0 >> 32) : unsigned(sl0);
        w0 = (g0[h0] ^ m0) + (m0 & 0x01010101u);

        int i1 = i0 + 2;
        unsigned s1 = (bits >> (7 * i1)) & 127u;
        const unsigned *g1 = reinterpret_cast<const unsigned *>(iq2xxs_grid + ((q_idx >> (8 * i1)) & 255u));
        uint64_t sl1 = sign_lanes(s1);
        unsigned m1 = h0 ? unsigned(sl1 >> 32) : unsigned(sl1);
        w1 = (g1[h0] ^ m1) + (m1 & 0x01010101u);
        return true;
    } else if constexpr (Q == 17) {
        const auto &b = ((const block_iq2_xs *)row)[j / 8];
        int u = j & 7;
        float bd = float(b.d) * 0.25f;
        unsigned sc_u = b.scales[u];
        d0 = bd * (0.5f + (sc_u & 15u));
        d1 = bd * (0.5f + ((sc_u >> 4) & 15u));
        int i0 = tid >> 1, h0 = tid & 1;
        int idx0 = b.qs[4 * u + i0];
        const unsigned *g0 = reinterpret_cast<const unsigned *>(iq2xs_grid + (idx0 & 511));
        uint64_t sl0 = sign_lanes(idx0 >> 9);
        unsigned m0 = h0 ? unsigned(sl0 >> 32) : unsigned(sl0);
        w0 = __vsub4(g0[h0] ^ m0, m0);

        int i1 = i0 + 2;
        int idx1 = b.qs[4 * u + i1];
        const unsigned *g1 = reinterpret_cast<const unsigned *>(iq2xs_grid + (idx1 & 511));
        uint64_t sl1 = sign_lanes(idx1 >> 9);
        unsigned m1 = h0 ? unsigned(sl1 >> 32) : unsigned(sl1);
        w1 = __vsub4(g1[h0] ^ m1, m1);
        return (d0 == d1);
    } else if constexpr (Q == 22) {
        const auto &b = ((const block_iq2_s *)row)[j / 8];
        int u = j & 7;
        float bd = float(b.d) * 0.25f;
        unsigned qh_u = b.qh[u], sc_u = b.scales[u];
        d0 = bd * (0.5f + (sc_u & 15u));
        d1 = bd * (0.5f + ((sc_u >> 4) & 15u));
        int i0 = tid >> 1, h0 = tid & 1;
        int idx0 = b.qs[4 * u + i0] | (((qh_u >> (2 * i0)) & 3u) << 8);
        unsigned s0 = b.qs[32 + 4 * u + i0];
        const unsigned *g0 = reinterpret_cast<const unsigned *>(iq2s_grid + idx0);
        unsigned m0 = ~__vcmpeq4(0, ((h0 ? (s0 >> 4) : s0) * 0x01010101u) & 0x08040201u);
        w0 = __vsub4(g0[h0] ^ m0, m0);

        int i1 = i0 + 2;
        int idx1 = b.qs[4 * u + i1] | (((qh_u >> (2 * i1)) & 3u) << 8);
        unsigned s1 = b.qs[32 + 4 * u + i1];
        const unsigned *g1 = reinterpret_cast<const unsigned *>(iq2s_grid + idx1);
        unsigned m1 = ~__vcmpeq4(0, ((h0 ? (s1 >> 4) : s1) * 0x01010101u) & 0x08040201u);
        w1 = __vsub4(g1[h0] ^ m1, m1);
        return (d0 == d1);
    } else if constexpr (Q == 13) {
        const auto &b = ((const block_q5_K *)row)[j >> 3];
        int g = j & 7;
        uint8_t sc, mn;
        get_scale_min_k4(g, b.scales, &sc, &mn);
        d0 = d1 = fp16_to_fp32(b.data.d) * sc;
        bias_coeff = -fp16_to_fp32(b.data.dmin) * mn;
        uint32_t lo0 = pack4(b.qs + (g >> 1) * 32 + 4 * tid);
        uint32_t lo1 = pack4(b.qs + (g >> 1) * 32 + 16 + 4 * tid);
        uint32_t hi0 = pack4(b.qh + 4 * tid);
        uint32_t hi1 = pack4(b.qh + 16 + 4 * tid);
        w0 = ((lo0 >> (4 * (g & 1))) & 0x0f0f0f0fu) | (((hi0 >> g) & 0x01010101u) << 4);
        w1 = ((lo1 >> (4 * (g & 1))) & 0x0f0f0f0fu) | (((hi1 >> g) & 0x01010101u) << 4);
        return true;
    } else if constexpr (Q == 14) {
        const auto &b = ((const block_q6_K *)row)[j >> 3];
        int g = j & 7, tt = g & 3;
        float bd = fp16_to_fp32(b.d);
        d0 = bd * float(b.scales[2 * g]);
        d1 = bd * float(b.scales[2 * g + 1]);
        const uint8_t *lo_p = b.ql + 64 * (g >> 2) + 32 * (tt & 1);
        const uint8_t *hi_p = b.qh + 32 * (g >> 2);
        uint32_t lo0 = pack4(lo_p + 4 * tid);
        uint32_t lo1 = pack4(lo_p + 16 + 4 * tid);
        uint32_t hi0 = pack4(hi_p + 4 * tid);
        uint32_t hi1 = pack4(hi_p + 16 + 4 * tid);
        uint32_t q0 = ((lo0 >> (4 * (tt >> 1))) & 0x0f0f0f0fu) | (((hi0 >> (2 * tt)) & 0x03030303u) << 4);
        uint32_t q1 = ((lo1 >> (4 * (tt >> 1))) & 0x0f0f0f0fu) | (((hi1 >> (2 * tt)) & 0x03030303u) << 4);
        w0 = __vsub4(q0, 0x20202020u);
        w1 = __vsub4(q1, 0x20202020u);
        return (d0 == d1);
    } else if constexpr (Q == 19) {
        const byte_t *p = row + (j / 8) * 50;
        int g = j & 7;
        unsigned m = nano16(p + 34 + 2 * g);
        d0 = d1 = nano_half(p) * (1 + 2 * ((m >> 12) & 7));
        bias_coeff = d0 * ((m >> 15) ? -0.125f : 0.125f);
        int i0 = tid >> 1, h0 = tid & 1;
        unsigned code0 = p[2 + 4 * g + i0] | (((m >> (3 * i0)) & 7) << 8);
        uint64_t gr0 = iq1s_grid[code0];
        w0 = h0 ? unsigned(gr0 >> 32) : unsigned(gr0);

        int i1 = i0 + 2;
        unsigned code1 = p[2 + 4 * g + i1] | (((m >> (3 * i1)) & 7) << 8);
        uint64_t gr1 = iq1s_grid[code1];
        w1 = h0 ? unsigned(gr1 >> 32) : unsigned(gr1);
        return true;
    } else if constexpr (Q == 20) {
        const byte_t *p = row + size_t(j) * 18;
        d0 = d1 = nano_half(p);
        uint32_t ql = unsigned(pack4(p + 2 + 4 * tid));
        uint32_t r0 = 0u, r1 = 0u;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            unsigned bv = (ql >> (8 * b)) & 255u;
            r0 |= uint32_t(uint8_t(nano_nl[bv & 15u])) << (8 * b);
            r1 |= uint32_t(uint8_t(nano_nl[bv >> 4])) << (8 * b);
        }
        w0 = r0;
        w1 = r1;
        return true;
    } else if constexpr (Q == 23) {
        const byte_t *p = row + size_t(j >> 3) * 136;
        int g = j & 7;
        int sc = nibble(p[4 + (g >> 1)], g) + 16 * ((nano16(p + 2) >> (2 * g)) & 3) - 32;
        d0 = d1 = nano_half(p) * float(sc);
        uint32_t ql = unsigned(pack4(p + 8 + g * 16 + 4 * tid));
        uint32_t r0 = 0u, r1 = 0u;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            unsigned bv = (ql >> (8 * b)) & 255u;
            r0 |= uint32_t(uint8_t(nano_nl[bv & 15u])) << (8 * b);
            r1 |= uint32_t(uint8_t(nano_nl[bv >> 4])) << (8 * b);
        }
        w0 = r0;
        w1 = r1;
        return true;
    } else {
        w0 = w1 = 0;
        d0 = d1 = 0.f;
        return true;
    }
}

// Single-warp MMA step for 16 tokens x 8 output rows over one 32-element group j.
template <int Q>
__device__ __forceinline__ void tc_step_group(
    const byte_t *row_my, bool valid_r, int j, int lane, int groupID, int tid,
    const uint32_t a[4], float asc0, float asc1, int qs0, int qs1,
    float acc[4]) {
    uint32_t b[2] = {0, 0};
    float d0 = 0.f, d1 = 0.f, bias = 0.f;
    if (valid_r) (void)unpack_tc_w<Q>(row_my, j, tid, b[0], b[1], d0, d1, bias);
    const int src_c0 = (tid * 2) * 4;
    const int src_c1 = (tid * 2 + 1) * 4;
    const int32_t zero_c[4] = {0, 0, 0, 0};
    if constexpr (Q == 17 || Q == 22 || Q == 14) {
        int32_t z0[4], z1[4];
        uint32_t a_lo[4] = {a[0], a[1], 0u, 0u};
        uint32_t a_hi[4] = {0u, 0u, a[2], a[3]};
        uint32_t b_lo[2] = {b[0], 0u};
        uint32_t b_hi[2] = {0u, b[1]};
        mma_m16n8k32_s8(z0, a_lo, b_lo, zero_c);
        mma_m16n8k32_s8(z1, a_hi, b_hi, zero_c);
        float wd0_c0 = __shfl_sync(0xffffffff, d0, src_c0);
        float wd0_c1 = __shfl_sync(0xffffffff, d0, src_c1);
        float wd1_c0 = __shfl_sync(0xffffffff, d1, src_c0);
        float wd1_c1 = __shfl_sync(0xffffffff, d1, src_c1);
        acc[0] = fmaf(float(z0[0]) * wd0_c0 + float(z1[0]) * wd1_c0, asc0, acc[0]);
        acc[1] = fmaf(float(z0[1]) * wd0_c1 + float(z1[1]) * wd1_c1, asc0, acc[1]);
        acc[2] = fmaf(float(z0[2]) * wd0_c0 + float(z1[2]) * wd1_c0, asc1, acc[2]);
        acc[3] = fmaf(float(z0[3]) * wd0_c1 + float(z1[3]) * wd1_c1, asc1, acc[3]);
    } else {
        int32_t z[4];
        mma_m16n8k32_s8(z, a, b, zero_c);
        float wd_c0 = __shfl_sync(0xffffffff, d0, src_c0);
        float wd_c1 = __shfl_sync(0xffffffff, d0, src_c1);
        if constexpr (Q == 12 || Q == 13 || Q == 19) {
            float wb_c0 = __shfl_sync(0xffffffff, bias, src_c0);
            float wb_c1 = __shfl_sync(0xffffffff, bias, src_c1);
            acc[0] = fmaf(fmaf(float(z[0]), wd_c0, wb_c0 * float(qs0)), asc0, acc[0]);
            acc[1] = fmaf(fmaf(float(z[1]), wd_c1, wb_c1 * float(qs0)), asc0, acc[1]);
            acc[2] = fmaf(fmaf(float(z[2]), wd_c0, wb_c0 * float(qs1)), asc1, acc[2]);
            acc[3] = fmaf(fmaf(float(z[3]), wd_c1, wb_c1 * float(qs1)), asc1, acc[3]);
        } else {
            acc[0] = fmaf(float(z[0]) * wd_c0, asc0, acc[0]);
            acc[1] = fmaf(float(z[1]) * wd_c1, asc0, acc[1]);
            acc[2] = fmaf(float(z[2]) * wd_c0, asc1, acc[2]);
            acc[3] = fmaf(float(z[3]) * wd_c1, asc1, acc[3]);
        }
    }
    (void)lane;
}

// Tensor Core dense IQ2_S kernel for draft layers (M <= 16, e.g. M=4, 9).
// Uses 4 warps/CTA = 32 output rows per block on SM80+.
template <int M>
__global__ void draft_iq2s_tc(W w, const Act *a_base, float *y) {
#if __CUDA_ARCH__ >= 800
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int groupID = lane >> 2;
    int tid = lane & 3;
    int r_base = (blockIdx.x * (blockDim.x >> 5) + warp) * 8;
    int r_my = r_base + groupID;
    bool valid_r = (r_my < w.m);
    const byte_t *row_my = valid_r ? (w.p + size_t(w.row(r_my)) * w.bytes) : nullptr;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    int ng = w.n / 32;
    for (int j = 0; j < ng; ++j) {
        uint32_t a[4] = {0, 0, 0, 0};
        float asc0 = 0.f, asc1 = 0.f;
        if (groupID < M) {
            const Act &x0 = a_base[groupID * 2048 + j];
            a[0] = uint32_t(x0.q[tid]);
            a[2] = uint32_t(x0.q[4 + tid]);
            asc0 = x0.scale;
        }
        if (groupID + 8 < M) {
            const Act &x1 = a_base[(groupID + 8) * 2048 + j];
            a[1] = uint32_t(x1.q[tid]);
            a[3] = uint32_t(x1.q[4 + tid]);
            asc1 = x1.scale;
        }
        tc_step_group<22>(row_my, valid_r, j, lane, groupID, tid, a, asc0, asc1, 0, 0, acc);
    }
    int c0 = r_base + tid * 2;
    if (groupID < M) {
        if (c0 < w.m) y[groupID * P + c0] = acc[0];
        if (c0 + 1 < w.m) y[groupID * P + c0 + 1] = acc[1];
    }
    if (groupID + 8 < M) {
        if (c0 < w.m) y[(groupID + 8) * P + c0] = acc[2];
        if (c0 + 1 < w.m) y[(groupID + 8) * P + c0 + 1] = acc[3];
    }
#else
    (void)w; (void)a_base; (void)y;
#endif
}

// Tensor Core draft KV projection for prefill chunks (M_tile = 16, Q4_0 weights).
// Grid: ((1024 + 31) / 32, 10, (n + 15) / 16)
template <int M_TILE = 16>
__global__ void project_draft_kv_tc(DraftKV matrices, const Act *act, float *out, int n_tok) {
#if __CUDA_ARCH__ >= 800
    int projection = blockIdx.y;
    int t0 = blockIdx.z * M_TILE;
    int cur = min(M_TILE, n_tok - t0);
    if (cur <= 0) return;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int groupID = lane >> 2;
    int tid = lane & 3;
    int r_base = (blockIdx.x * (blockDim.x >> 5) + warp) * 8;
    int r_my = r_base + groupID;
    const W &w = matrices.w[projection];
    bool valid_r = (r_my < w.m);
    const byte_t *row_my = valid_r ? (w.p + size_t(r_my) * w.bytes) : nullptr;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    const int ng = E / 32;
    for (int j = 0; j < ng; ++j) {
        uint32_t a[4] = {0, 0, 0, 0};
        float asc0 = 0.f, asc1 = 0.f;
        if (groupID < cur) {
            const Act &x0 = act[(t0 + groupID) * 2048 + j];
            a[0] = uint32_t(x0.q[tid]);
            a[2] = uint32_t(x0.q[4 + tid]);
            asc0 = x0.scale;
        }
        if (groupID + 8 < cur) {
            const Act &x1 = act[(t0 + groupID + 8) * 2048 + j];
            a[1] = uint32_t(x1.q[tid]);
            a[3] = uint32_t(x1.q[4 + tid]);
            asc1 = x1.scale;
        }
        tc_step_group<2>(row_my, valid_r, j, lane, groupID, tid, a, asc0, asc1, 0, 0, acc);
    }
    int c0 = r_base + tid * 2;
    if (groupID < cur) {
        if (c0 < w.m) out[(t0 + groupID) * P + projection * 1024 + c0] = acc[0];
        if (c0 + 1 < w.m) out[(t0 + groupID) * P + projection * 1024 + c0 + 1] = acc[1];
    }
    if (groupID + 8 < cur) {
        if (c0 < w.m) out[(t0 + groupID + 8) * P + projection * 1024 + c0] = acc[2];
        if (c0 + 1 < w.m) out[(t0 + groupID + 8) * P + projection * 1024 + c0 + 1] = acc[3];
    }
#else
    (void)matrices; (void)act; (void)out; (void)n_tok;
#endif
}

// Streaming / Bucketed MoE Tensor Core kernel (for Q in {16, 17, 22, 19, 12, 2, 8}).
// Processes one expert bucket (expert_base, list of pair indices [off .. off+cnt)) in M=16 tiles.
// For buckets with cnt >= 4 on SM80+, uses mma.sync.aligned.m16n8k32; for small buckets uses dot32_m.
//
// Act layout:
//   is_down == 0: act_base + pair_token[idx] * ng_act + j   (stride D/32 = 24)
//   is_down == 1: act_base + idx * ng_act + j               (stride F/32 = 128)
// Output layout:
//   y_out + idx * w.m + r
template <int Q>
__global__ void bucket_moe_tc(
    W w, const byte_t *expert_base, const int *pair_tok,
    const int *bucket_off, const int *bucket_cnt, int bucket_id,
    const Act *act_base, int ng_act, float *y_out, int is_down) {
    int off = bucket_off[bucket_id];
    int cnt = bucket_cnt[bucket_id];
    if (cnt <= 0 || !expert_base) return;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nw = blockDim.x >> 5;
    int ng = w.n / 32;
#if __CUDA_ARCH__ >= 800
    int groupID = lane >> 2;
    int tid = lane & 3;
    int r_base = (blockIdx.x * nw + warp) * 8;
    int r_my = r_base + groupID;
    bool valid_r = (r_my < w.m);
    const byte_t *row_my = valid_r ? (expert_base + size_t(r_my) * w.bytes) : nullptr;
    int b0 = 0;
    for (; b0 + 4 <= cnt; b0 += 16) {
        int cur = min(16, cnt - b0);
        int row0 = (groupID < cur) ? (is_down ? (off + b0 + groupID) : pair_tok[off + b0 + groupID]) : 0;
        int row1 = (groupID + 8 < cur) ? (is_down ? (off + b0 + groupID + 8) : pair_tok[off + b0 + groupID + 8]) : 0;
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        for (int j = 0; j < ng; ++j) {
            uint32_t a[4] = {0, 0, 0, 0};
            float asc0 = 0.f, asc1 = 0.f;
            int qs0 = 0, qs1 = 0;
            if (groupID < cur) {
                const Act &x0 = act_base[row0 * ng_act + j];
                a[0] = uint32_t(x0.q[tid]);
                a[2] = uint32_t(x0.q[4 + tid]);
                asc0 = x0.scale;
                if constexpr (Q == 12 || Q == 19) qs0 = int(x0.qsum16[0]) + int(x0.qsum16[1]);
            }
            if (groupID + 8 < cur) {
                const Act &x1 = act_base[row1 * ng_act + j];
                a[1] = uint32_t(x1.q[tid]);
                a[3] = uint32_t(x1.q[4 + tid]);
                asc1 = x1.scale;
                if constexpr (Q == 12 || Q == 19) qs1 = int(x1.qsum16[0]) + int(x1.qsum16[1]);
            }
            tc_step_group<Q>(row_my, valid_r, j, lane, groupID, tid, a, asc0, asc1, qs0, qs1, acc);
        }
        int c0 = r_base + tid * 2;
        if (groupID < cur) {
            int p0 = off + b0 + groupID;
            if (c0 < w.m) y_out[size_t(p0) * w.m + c0] = acc[0];
            if (c0 + 1 < w.m) y_out[size_t(p0) * w.m + c0 + 1] = acc[1];
        }
        if (groupID + 8 < cur) {
            int p1 = off + b0 + groupID + 8;
            if (c0 < w.m) y_out[size_t(p1) * w.m + c0] = acc[2];
            if (c0 + 1 < w.m) y_out[size_t(p1) * w.m + c0 + 1] = acc[3];
        }
    }
    // Tail of 1..3 activations uses exact dot32_m warp reduction.
    for (int t = b0; t < cnt; ++t) {
        int r_out = blockIdx.x * blockDim.x / 32 + warp;
        if (r_out >= w.m) continue;
        const byte_t *row = expert_base + size_t(r_out) * w.bytes;
        int idx = off + t;
        int a_row = is_down ? idx : pair_tok[idx];
        float acc = 0.f;
        for (int j = lane; j < ng; j += 32) {
            const Act *ptrs[1] = {act_base + a_row * ng_act + j};
            float tmp_a[1] = {acc};
            dot32_m<Q, 1>(row, j, ptrs, tmp_a);
            acc = tmp_a[0];
        }
        float v = sum(acc);
        if (!lane) y_out[size_t(idx) * w.m + r_out] = v;
    }
#else
    int r_out = blockIdx.x * nw + warp;
    if (r_out >= w.m) return;
    const byte_t *row = expert_base + size_t(r_out) * w.bytes;
    int t = 0;
    for (; t + 4 <= cnt; t += 4) {
        const Act *a0 = act_base + (is_down ? (off + t + 0) : pair_tok[off + t + 0]) * ng_act;
        const Act *a1 = act_base + (is_down ? (off + t + 1) : pair_tok[off + t + 1]) * ng_act;
        const Act *a2 = act_base + (is_down ? (off + t + 2) : pair_tok[off + t + 2]) * ng_act;
        const Act *a3 = act_base + (is_down ? (off + t + 3) : pair_tok[off + t + 3]) * ng_act;
        float acc[4] = {};
        for (int j = lane; j < ng; j += 32) {
            const Act *ptrs[4] = {a0 + j, a1 + j, a2 + j, a3 + j};
            dot32_m<Q, 4>(row, j, ptrs, acc);
        }
        for (int c = 0; c < 4; ++c) {
            float v = sum(acc[c]);
            if (!lane) y_out[size_t(off + t + c) * w.m + r_out] = v;
        }
    }
    for (; t < cnt; ++t) {
        int idx = off + t;
        const Act *a0 = act_base + (is_down ? idx : pair_tok[idx]) * ng_act;
        float acc[1] = {};
        for (int j = lane; j < ng; j += 32) {
            const Act *ptrs[1] = {a0 + j};
            dot32_m<Q, 1>(row, j, ptrs, acc);
        }
        float v = sum(acc[0]);
        if (!lane) y_out[size_t(idx) * w.m + r_out] = v;
    }
#endif
}

// Multi-expert batched wrapper for streaming prefill:
// blockIdx.y indexes a list of (expert_ptr, bucket_id) pairs so a whole batch of cached
// or DMA'd experts runs in ONE kernel launch!
template <int Q>
__global__ void bucket_moe_tc_list(
    W w, const byte_t *const *exp_ptrs, size_t ptr_off, const int *bucket_ids, int n_items,
    const int *pair_tok, const int *bucket_off, const int *bucket_cnt,
    const Act *act_base, int ng_act, float *y_out, int is_down) {
    int item = blockIdx.y;
    if (item >= n_items) return;
    int bid = bucket_ids[item];
    const byte_t *expert_base = exp_ptrs[item] ? (exp_ptrs[item] + ptr_off) : nullptr;
    int off = bucket_off[bid];
    int cnt = bucket_cnt[bid];
    if (cnt <= 0 || !expert_base) return;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nw = blockDim.x >> 5;
    int ng = w.n / 32;
#if __CUDA_ARCH__ >= 800
    int groupID = lane >> 2;
    int tid = lane & 3;
    int r_base = (blockIdx.x * nw + warp) * 8;
    int r_my = r_base + groupID;
    bool valid_r = (r_my < w.m);
    const byte_t *row_my = valid_r ? (expert_base + size_t(r_my) * w.bytes) : nullptr;
    const int src_c0 = (tid * 2) * 4;
    const int src_c1 = (tid * 2 + 1) * 4;
    const int32_t zero_c[4] = {0, 0, 0, 0};
    int c0 = r_base + tid * 2;
    for (int b0 = 0; b0 < cnt; b0 += 32) {
        if (b0 + 16 < cnt) {
            int cur0 = 16;
            int cur1 = min(16, cnt - b0 - 16);
            int row00 = is_down ? (off + b0 + groupID) : pair_tok[off + b0 + groupID];
            int row01 = is_down ? (off + b0 + groupID + 8) : pair_tok[off + b0 + groupID + 8];
            int row10 = (groupID < cur1) ? (is_down ? (off + b0 + 16 + groupID) : pair_tok[off + b0 + 16 + groupID]) : 0;
            int row11 = (groupID + 8 < cur1) ? (is_down ? (off + b0 + 16 + groupID + 8) : pair_tok[off + b0 + 16 + groupID + 8]) : 0;
            float acc0[4] = {0.f, 0.f, 0.f, 0.f};
            float acc1[4] = {0.f, 0.f, 0.f, 0.f};
            for (int j = 0; j < ng; ++j) {
                uint32_t b[2] = {0, 0};
                float d0 = 0.f, d1 = 0.f, bias = 0.f;
                if (valid_r) (void)unpack_tc_w<Q>(row_my, j, tid, b[0], b[1], d0, d1, bias);
                float wd0_c0 = __shfl_sync(0xffffffff, d0, src_c0);
                float wd0_c1 = __shfl_sync(0xffffffff, d0, src_c1);
                [[maybe_unused]] float wd1_c0 = 0.f, wd1_c1 = 0.f, wb_c0 = 0.f, wb_c1 = 0.f;
                if constexpr (Q == 17 || Q == 22 || Q == 14) {
                    wd1_c0 = __shfl_sync(0xffffffff, d1, src_c0);
                    wd1_c1 = __shfl_sync(0xffffffff, d1, src_c1);
                } else if constexpr (Q == 12 || Q == 13 || Q == 19) {
                    wb_c0 = __shfl_sync(0xffffffff, bias, src_c0);
                    wb_c1 = __shfl_sync(0xffffffff, bias, src_c1);
                }
                auto run_tile = [&](int r0, int r1, int cur, float acc[4]) {
                    uint32_t a[4] = {0, 0, 0, 0};
                    float asc0 = 0.f, asc1 = 0.f;
                    [[maybe_unused]] int qs0 = 0, qs1 = 0;
                    if (groupID < cur) {
                        const Act &x0 = act_base[size_t(r0) * ng_act + j];
                        a[0] = uint32_t(x0.q[tid]);
                        a[2] = uint32_t(x0.q[4 + tid]);
                        asc0 = x0.scale;
                        if constexpr (Q == 12 || Q == 13 || Q == 19) qs0 = int(x0.qsum16[0]) + int(x0.qsum16[1]);
                    }
                    if (groupID + 8 < cur) {
                        const Act &x1 = act_base[size_t(r1) * ng_act + j];
                        a[1] = uint32_t(x1.q[tid]);
                        a[3] = uint32_t(x1.q[4 + tid]);
                        asc1 = x1.scale;
                        if constexpr (Q == 12 || Q == 13 || Q == 19) qs1 = int(x1.qsum16[0]) + int(x1.qsum16[1]);
                    }
                    if constexpr (Q == 17 || Q == 22 || Q == 14) {
                        int32_t z0[4], z1[4];
                        uint32_t a_lo[4] = {a[0], a[1], 0u, 0u};
                        uint32_t a_hi[4] = {0u, 0u, a[2], a[3]};
                        uint32_t b_lo[2] = {b[0], 0u};
                        uint32_t b_hi[2] = {0u, b[1]};
                        mma_m16n8k32_s8(z0, a_lo, b_lo, zero_c);
                        mma_m16n8k32_s8(z1, a_hi, b_hi, zero_c);
                        acc[0] = fmaf(float(z0[0]) * wd0_c0 + float(z1[0]) * wd1_c0, asc0, acc[0]);
                        acc[1] = fmaf(float(z0[1]) * wd0_c1 + float(z1[1]) * wd1_c1, asc0, acc[1]);
                        acc[2] = fmaf(float(z0[2]) * wd0_c0 + float(z1[2]) * wd1_c0, asc1, acc[2]);
                        acc[3] = fmaf(float(z0[3]) * wd0_c1 + float(z1[3]) * wd1_c1, asc1, acc[3]);
                    } else {
                        int32_t z[4];
                        mma_m16n8k32_s8(z, a, b, zero_c);
                        if constexpr (Q == 12 || Q == 13 || Q == 19) {
                            acc[0] = fmaf(fmaf(float(z[0]), wd0_c0, wb_c0 * float(qs0)), asc0, acc[0]);
                            acc[1] = fmaf(fmaf(float(z[1]), wd0_c1, wb_c1 * float(qs0)), asc0, acc[1]);
                            acc[2] = fmaf(fmaf(float(z[2]), wd0_c0, wb_c0 * float(qs1)), asc1, acc[2]);
                            acc[3] = fmaf(fmaf(float(z[3]), wd0_c1, wb_c1 * float(qs1)), asc1, acc[3]);
                        } else {
                            acc[0] = fmaf(float(z[0]) * wd0_c0, asc0, acc[0]);
                            acc[1] = fmaf(float(z[1]) * wd0_c1, asc0, acc[1]);
                            acc[2] = fmaf(float(z[2]) * wd0_c0, asc1, acc[2]);
                            acc[3] = fmaf(float(z[3]) * wd0_c1, asc1, acc[3]);
                        }
                    }
                };
                run_tile(row00, row01, cur0, acc0);
                run_tile(row10, row11, cur1, acc1);
            }
            if (c0 < w.m) {
                y_out[size_t(off + b0 + groupID) * w.m + c0] = acc0[0];
                y_out[size_t(off + b0 + groupID + 8) * w.m + c0] = acc0[2];
                if (groupID < cur1) y_out[size_t(off + b0 + 16 + groupID) * w.m + c0] = acc1[0];
                if (groupID + 8 < cur1) y_out[size_t(off + b0 + 16 + groupID + 8) * w.m + c0] = acc1[2];
            }
            if (c0 + 1 < w.m) {
                y_out[size_t(off + b0 + groupID) * w.m + c0 + 1] = acc0[1];
                y_out[size_t(off + b0 + groupID + 8) * w.m + c0 + 1] = acc0[3];
                if (groupID < cur1) y_out[size_t(off + b0 + 16 + groupID) * w.m + c0 + 1] = acc1[1];
                if (groupID + 8 < cur1) y_out[size_t(off + b0 + 16 + groupID + 8) * w.m + c0 + 1] = acc1[3];
            }
        } else {
            int cur = cnt - b0;
            int row0 = (groupID < cur) ? (is_down ? (off + b0 + groupID) : pair_tok[off + b0 + groupID]) : 0;
            int row1 = (groupID + 8 < cur) ? (is_down ? (off + b0 + groupID + 8) : pair_tok[off + b0 + groupID + 8]) : 0;
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            for (int j = 0; j < ng; ++j) {
                uint32_t a[4] = {0, 0, 0, 0};
                float asc0 = 0.f, asc1 = 0.f;
                int qs0 = 0, qs1 = 0;
                if (groupID < cur) {
                    const Act &x0 = act_base[size_t(row0) * ng_act + j];
                    a[0] = uint32_t(x0.q[tid]);
                    a[2] = uint32_t(x0.q[4 + tid]);
                    asc0 = x0.scale;
                    if constexpr (Q == 12 || Q == 13 || Q == 19) qs0 = int(x0.qsum16[0]) + int(x0.qsum16[1]);
                }
                if (groupID + 8 < cur) {
                    const Act &x1 = act_base[size_t(row1) * ng_act + j];
                    a[1] = uint32_t(x1.q[tid]);
                    a[3] = uint32_t(x1.q[4 + tid]);
                    asc1 = x1.scale;
                    if constexpr (Q == 12 || Q == 13 || Q == 19) qs1 = int(x1.qsum16[0]) + int(x1.qsum16[1]);
                }
                tc_step_group<Q>(row_my, valid_r, j, lane, groupID, tid, a, asc0, asc1, qs0, qs1, acc);
            }
            if (groupID < cur) {
                int p0 = off + b0 + groupID;
                if (c0 < w.m) y_out[size_t(p0) * w.m + c0] = acc[0];
                if (c0 + 1 < w.m) y_out[size_t(p0) * w.m + c0 + 1] = acc[1];
            }
            if (groupID + 8 < cur) {
                int p1 = off + b0 + groupID + 8;
                if (c0 < w.m) y_out[size_t(p1) * w.m + c0] = acc[2];
                if (c0 + 1 < w.m) y_out[size_t(p1) * w.m + c0 + 1] = acc[3];
            }
        }
    }
#else
    int r_base = (blockIdx.x * nw + warp) * 8;
    for (int rr = 0; rr < 8; ++rr) {
        int r_out = r_base + rr;
        if (r_out >= w.m) break;
        const byte_t *row = expert_base + size_t(r_out) * w.bytes;
        int t = 0;
        for (; t + 4 <= cnt; t += 4) {
            const Act *a0 = act_base + size_t(is_down ? (off + t + 0) : pair_tok[off + t + 0]) * ng_act;
            const Act *a1 = act_base + size_t(is_down ? (off + t + 1) : pair_tok[off + t + 1]) * ng_act;
            const Act *a2 = act_base + size_t(is_down ? (off + t + 2) : pair_tok[off + t + 2]) * ng_act;
            const Act *a3 = act_base + size_t(is_down ? (off + t + 3) : pair_tok[off + t + 3]) * ng_act;
            float acc[4] = {};
            for (int j = lane; j < ng; j += 32) {
                const Act *ptrs[4] = {a0 + j, a1 + j, a2 + j, a3 + j};
                dot32_m<Q, 4>(row, j, ptrs, acc);
            }
            for (int c = 0; c < 4; ++c) {
                float v = sum(acc[c]);
                if (!lane) y_out[size_t(off + t + c) * w.m + r_out] = v;
            }
        }
        for (; t < cnt; ++t) {
            int idx = off + t;
            const Act *a0 = act_base + size_t(is_down ? idx : pair_tok[idx]) * ng_act;
            float acc[1] = {};
            for (int j = lane; j < ng; j += 32) {
                const Act *ptrs[1] = {a0 + j};
                dot32_m<Q, 1>(row, j, ptrs, acc);
            }
            float v = sum(acc[0]);
            if (!lane) y_out[size_t(idx) * w.m + r_out] = v;
        }
    }
#endif
}

// Generic DP4A / FP fallback bucket kernel for any of the remaining 30 GGUF formats.
__global__ void bucket_moe_generic_list(
    W w, const byte_t *const *exp_ptrs, size_t ptr_off, const int *bucket_ids, int n_items,
    const int *pair_tok, const int *bucket_off, const int *bucket_cnt,
    const float *x_in, float *y_out, int is_down) {
    int item = blockIdx.y;
    if (item >= n_items) return;
    int bid = bucket_ids[item];
    const byte_t *expert_base = exp_ptrs[item] ? (exp_ptrs[item] + ptr_off) : nullptr;
    int off = bucket_off[bid];
    int cnt = bucket_cnt[bid];
    if (cnt <= 0 || !expert_base) return;
    int r = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (r >= w.m) return;
    int lane = threadIdx.x & 31;
    int n_blk = width(w.type), blocks = w.n / n_blk, bsz = w.bytes / blocks;
    const byte_t *row = expert_base + size_t(r) * w.bytes;
    for (int t = 0; t < cnt; ++t) {
        int idx = off + t;
        const float *xp = x_in + size_t(is_down ? idx : pair_tok[idx]) * w.n;
        float partial = 0.f, vec[256];
        for (int j = lane; j < blocks; j += 32) {
            decode_block(w.type, row + j * bsz, vec, n_blk);
            for (int i = 0; i < n_blk; ++i) partial += xp[n_blk * j + i] * vec[i];
        }
        partial = sum(partial);
        if (!lane) y_out[size_t(idx) * w.m + r] = partial;
    }
}

// ============================================================================
// Dense INT8 Tensor Core kernels for Streaming Prefill (M_TILE = 64).
// Reads each dense weight matrix ONCE per 64-token tile instead of slicing to M=8.
// ============================================================================
template <int Q>
__device__ __forceinline__ void tc_mma4_step_sh(
    uint32_t b0, uint32_t b1, float d0, float d1, float bias,
    int groupID, int tid,
    const uint32_t (&sh_q)[64][9], const float (&sh_sc)[64], const int16_t (&sh_qs)[64],
    float acc[4][4]) {
    const uint32_t b[2] = {b0, b1};
    const int src_c0 = (tid * 2) * 4;
    const int src_c1 = (tid * 2 + 1) * 4;
    const int32_t zero_c[4] = {0, 0, 0, 0};
    float wd0_c0 = __shfl_sync(0xffffffff, d0, src_c0);
    float wd0_c1 = __shfl_sync(0xffffffff, d0, src_c1);
    [[maybe_unused]] float wd1_c0 = 0.f, wd1_c1 = 0.f, wb_c0 = 0.f, wb_c1 = 0.f;
    if constexpr (Q == 14 || Q == 17 || Q == 22) {
        wd1_c0 = __shfl_sync(0xffffffff, d1, src_c0);
        wd1_c1 = __shfl_sync(0xffffffff, d1, src_c1);
    } else if constexpr (Q == 12 || Q == 13 || Q == 19) {
        wb_c0 = __shfl_sync(0xffffffff, bias, src_c0);
        wb_c1 = __shfl_sync(0xffffffff, bias, src_c1);
    }
#pragma unroll
    for (int tm = 0; tm < 4; ++tm) {
        int l0 = tm * 16 + groupID, l1 = l0 + 8;
        uint32_t a[4] = {sh_q[l0][tid], sh_q[l1][tid], sh_q[l0][4 + tid], sh_q[l1][4 + tid]};
        float asc0 = sh_sc[l0], asc1 = sh_sc[l1];
        if constexpr (Q == 14 || Q == 17 || Q == 22) {
            int32_t z0[4], z1[4];
            uint32_t a_lo[4] = {a[0], a[1], 0u, 0u};
            uint32_t a_hi[4] = {0u, 0u, a[2], a[3]};
            uint32_t b_lo[2] = {b[0], 0u};
            uint32_t b_hi[2] = {0u, b[1]};
            mma_m16n8k32_s8(z0, a_lo, b_lo, zero_c);
            mma_m16n8k32_s8(z1, a_hi, b_hi, zero_c);
            acc[tm][0] = fmaf(float(z0[0]) * wd0_c0 + float(z1[0]) * wd1_c0, asc0, acc[tm][0]);
            acc[tm][1] = fmaf(float(z0[1]) * wd0_c1 + float(z1[1]) * wd1_c1, asc0, acc[tm][1]);
            acc[tm][2] = fmaf(float(z0[2]) * wd0_c0 + float(z1[2]) * wd1_c0, asc1, acc[tm][2]);
            acc[tm][3] = fmaf(float(z0[3]) * wd0_c1 + float(z1[3]) * wd1_c1, asc1, acc[tm][3]);
        } else {
            int32_t z[4];
            mma_m16n8k32_s8(z, a, b, zero_c);
            if constexpr (Q == 12 || Q == 13 || Q == 19) {
                float qs0 = float(sh_qs[l0]), qs1 = float(sh_qs[l1]);
                acc[tm][0] = fmaf(fmaf(float(z[0]), wd0_c0, wb_c0 * qs0), asc0, acc[tm][0]);
                acc[tm][1] = fmaf(fmaf(float(z[1]), wd0_c1, wb_c1 * qs0), asc0, acc[tm][1]);
                acc[tm][2] = fmaf(fmaf(float(z[2]), wd0_c0, wb_c0 * qs1), asc1, acc[tm][2]);
                acc[tm][3] = fmaf(fmaf(float(z[3]), wd0_c1, wb_c1 * qs1), asc1, acc[tm][3]);
            } else {
                acc[tm][0] = fmaf(float(z[0]) * wd0_c0, asc0, acc[tm][0]);
                acc[tm][1] = fmaf(float(z[1]) * wd0_c1, asc0, acc[tm][1]);
                acc[tm][2] = fmaf(float(z[2]) * wd0_c0, asc1, acc[tm][2]);
                acc[tm][3] = fmaf(float(z[3]) * wd0_c1, asc1, acc[tm][3]);
            }
        }
    }
}

__device__ __forceinline__ void load_act_superblock_sh(
    const Act *act_base, int ng_act, int ng, int t_base, int n_tok, int blk,
    uint32_t (&sh_q)[8][64][9], float (&sh_sc)[8][64], int16_t (&sh_qs)[8][64]) {
    for (int s = threadIdx.x; s < 512; s += 128) {
        int lt = s >> 3, g = s & 7;
        int tok = t_base + lt;
        int jg = blk * 8 + g;
        if (tok < n_tok && jg < ng) {
            const Act &x = act_base[size_t(tok) * ng_act + jg];
            sh_sc[g][lt] = x.scale;
            sh_qs[g][lt] = int16_t(int(x.qsum16[0]) + int(x.qsum16[1]));
#pragma unroll
            for (int k = 0; k < 8; ++k) sh_q[g][lt][k] = uint32_t(x.q[k]);
        } else {
            sh_sc[g][lt] = 0.f;
            sh_qs[g][lt] = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) sh_q[g][lt][k] = 0u;
        }
    }
    __syncthreads();
}

// Grid: ((w.m + 31) / 32, (n_tok + 63) / 64), block: 128 threads (4 warps = 32 rows).
template <int Q>
__global__ void dense_tc_compact_tiled(
    W w, const Act *act_base, int ng_act, int n_tok, float *y_out, int y_stride) {
#if __CUDA_ARCH__ >= 800
    __shared__ uint32_t sh_q[8][64][9];
    __shared__ float sh_sc[8][64];
    __shared__ int16_t sh_qs[8][64];
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int groupID = lane >> 2;
    int tid = lane & 3;
    int r_tile = blockIdx.x;
    int row_in_tile = warp * 8 + groupID;
    int r_my = r_tile * 32 + row_in_tile;
    bool valid_r = (r_my < w.m);
    int t_base = blockIdx.y * 64;
    if (t_base >= n_tok) return;
    float acc[4][4] = {};
    if constexpr (Q == 8) {
        const byte_t *row_ptr = valid_r ? (w.p + size_t(r_my) * w.bytes) : nullptr;
        int ng = w.n >> 5;
        int n_blk = (ng + 7) >> 3;
        for (int blk = 0; blk < n_blk; ++blk) {
            load_act_superblock_sh(act_base, ng_act, ng, t_base, n_tok, blk, sh_q, sh_sc, sh_qs);
            for (int g = 0; g < 8; ++g) {
                int j = blk * 8 + g;
                if (j >= ng) break;
                uint32_t b0 = 0, b1 = 0;
                float d0 = 0.f;
                if (valid_r) {
                    const byte_t *grp = row_ptr + size_t(j >> 5) * 1088;
                    int k32 = j & 31;
                    d0 = float(__ldg(reinterpret_cast<const half *>(grp) + k32));
                    const uint32_t *g32 = reinterpret_cast<const uint32_t *>(grp + 64);
                    b0 = __ldg(&g32[tid * 32 + k32]);
                    b1 = __ldg(&g32[(4 + tid) * 32 + k32]);
                }
                tc_mma4_step_sh<8>(b0, b1, d0, d0, 0.f, groupID, tid, sh_q[g], sh_sc[g], sh_qs[g], acc);
            }
            __syncthreads();
        }
    } else if constexpr (Q == 12) {
        int NB = w.n >> 8;
        int ng = w.n >> 5;
        for (int blk = 0; blk < NB; ++blk) {
            load_act_superblock_sh(act_base, ng_act, ng, t_base, n_tok, blk, sh_q, sh_sc, sh_qs);
            const uint32_t *base = reinterpret_cast<const uint32_t *>(w.p) +
                                   (size_t(r_tile) * NB + blk) * 36 * 32 + row_in_tile;
            uint32_t hdr = valid_r ? __ldg(&base[0]) : 0u;
            float sc_super = fp16_to_fp32(uint16_t(hdr));
            float mn_super = fp16_to_fp32(uint16_t(hdr >> 16));
            uint32_t s0 = valid_r ? __ldg(&base[32]) : 0u;
            uint32_t s1 = valid_r ? __ldg(&base[64]) : 0u;
            uint32_t s2 = valid_r ? __ldg(&base[96]) : 0u;
#pragma unroll 1
            for (int p = 0; p < 4; ++p) {
                uint32_t q0 = valid_r ? __ldg(&base[(4 + 8 * p + tid) * 32]) : 0u;
                uint32_t q1 = valid_r ? __ldg(&base[(4 + 8 * p + 4 + tid) * 32]) : 0u;
                uint8_t a_sc, b_mn;
                get_scale_min_k4_reg(2 * p, s0, s1, s2, a_sc, b_mn);
                tc_mma4_step_sh<12>(q0 & 0x0f0f0f0fu, q1 & 0x0f0f0f0fu,
                                    sc_super * float(a_sc), sc_super * float(a_sc), -mn_super * float(b_mn),
                                    groupID, tid, sh_q[2 * p], sh_sc[2 * p], sh_qs[2 * p], acc);
                get_scale_min_k4_reg(2 * p + 1, s0, s1, s2, a_sc, b_mn);
                tc_mma4_step_sh<12>((q0 >> 4) & 0x0f0f0f0fu, (q1 >> 4) & 0x0f0f0f0fu,
                                    sc_super * float(a_sc), sc_super * float(a_sc), -mn_super * float(b_mn),
                                    groupID, tid, sh_q[2 * p + 1], sh_sc[2 * p + 1], sh_qs[2 * p + 1], acc);
            }
            __syncthreads();
        }
    } else if constexpr (Q == 13) {
        int NB = w.n >> 8;
        int ng = w.n >> 5;
        for (int blk = 0; blk < NB; ++blk) {
            load_act_superblock_sh(act_base, ng_act, ng, t_base, n_tok, blk, sh_q, sh_sc, sh_qs);
            const uint32_t *base = reinterpret_cast<const uint32_t *>(w.p) +
                                   (size_t(r_tile) * NB + blk) * 44 * 32 + row_in_tile;
            uint32_t hdr = valid_r ? __ldg(&base[0]) : 0u;
            float sc_super = fp16_to_fp32(uint16_t(hdr));
            float mn_super = fp16_to_fp32(uint16_t(hdr >> 16));
            uint32_t s0 = valid_r ? __ldg(&base[32]) : 0u;
            uint32_t s1 = valid_r ? __ldg(&base[64]) : 0u;
            uint32_t s2 = valid_r ? __ldg(&base[96]) : 0u;
            uint32_t qh0 = valid_r ? __ldg(&base[(4 + tid) * 32]) : 0u;
            uint32_t qh1 = valid_r ? __ldg(&base[(8 + tid) * 32]) : 0u;
#pragma unroll 1
            for (int p = 0; p < 4; ++p) {
                uint32_t lo0 = valid_r ? __ldg(&base[(12 + 8 * p + tid) * 32]) : 0u;
                uint32_t lo1 = valid_r ? __ldg(&base[(12 + 8 * p + 4 + tid) * 32]) : 0u;
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    int g = 2 * p + sub;
                    uint8_t a_sc, b_mn;
                    get_scale_min_k4_reg(g, s0, s1, s2, a_sc, b_mn);
                    uint32_t b0 = ((lo0 >> (4 * sub)) & 0x0f0f0f0fu) | (((qh0 >> g) & 0x01010101u) << 4);
                    uint32_t b1 = ((lo1 >> (4 * sub)) & 0x0f0f0f0fu) | (((qh1 >> g) & 0x01010101u) << 4);
                    tc_mma4_step_sh<13>(b0, b1,
                                        sc_super * float(a_sc), sc_super * float(a_sc), -mn_super * float(b_mn),
                                        groupID, tid, sh_q[g], sh_sc[g], sh_qs[g], acc);
                }
            }
            __syncthreads();
        }
    } else if constexpr (Q == 14) {
        int NB = w.n >> 8;
        int ng = w.n >> 5;
        for (int blk = 0; blk < NB; ++blk) {
            load_act_superblock_sh(act_base, ng_act, ng, t_base, n_tok, blk, sh_q, sh_sc, sh_qs);
            const byte_t *blk_ptr = w.p + (size_t(r_tile) * NB + blk) * 6720;
            const uint32_t *base = reinterpret_cast<const uint32_t *>(blk_ptr) + row_in_tile;
            float scale = valid_r ? fp16_to_fp32(__ldg(reinterpret_cast<const uint16_t *>(blk_ptr + 6656) + row_in_tile)) : 0.f;
#pragma unroll 1
            for (int hf = 0; hf < 2; ++hf) {
                uint32_t hi0 = valid_r ? __ldg(&base[(32 + hf * 8 + tid) * 32]) : 0u;
                uint32_t hi1 = valid_r ? __ldg(&base[(32 + hf * 8 + 4 + tid) * 32]) : 0u;
                uint32_t sc_pair0 = valid_r ? __ldg(&base[(48 + 2 * hf) * 32]) : 0u;
                uint32_t sc_pair1 = valid_r ? __ldg(&base[(49 + 2 * hf) * 32]) : 0u;
#pragma unroll 1
                for (int t_sub = 0; t_sub < 4; ++t_sub) {
                    int g = 4 * hf + t_sub;
                    uint32_t sc32 = (t_sub < 2) ? sc_pair0 : sc_pair1;
                    unsigned sc16 = (t_sub & 1) ? (sc32 >> 16) : (sc32 & 0xffffu);
                    float d_lo = scale * float(int8_t(sc16 & 255u));
                    float d_hi = scale * float(int8_t(sc16 >> 8));
                    int lo_shift = 4 * (t_sub >> 1);
                    int hi_shift = 2 * t_sub;
                    uint32_t lo0 = valid_r ? __ldg(&base[(hf * 16 + (t_sub & 1) * 8 + tid) * 32]) : 0u;
                    uint32_t lo1 = valid_r ? __ldg(&base[(hf * 16 + (t_sub & 1) * 8 + 4 + tid) * 32]) : 0u;
                    uint32_t q0 = ((lo0 >> lo_shift) & 0x0f0f0f0fu) | (((hi0 >> hi_shift) & 0x03030303u) << 4);
                    uint32_t q1 = ((lo1 >> lo_shift) & 0x0f0f0f0fu) | (((hi1 >> hi_shift) & 0x03030303u) << 4);
                    uint32_t b0 = __vsub4(q0, 0x20202020u);
                    uint32_t b1 = __vsub4(q1, 0x20202020u);
                    tc_mma4_step_sh<14>(b0, b1, d_lo, d_hi, 0.f,
                                        groupID, tid, sh_q[g], sh_sc[g], sh_qs[g], acc);
                }
            }
            __syncthreads();
        }
    }
    int c0 = r_tile * 32 + warp * 8 + tid * 2;
#pragma unroll
    for (int tm = 0; tm < 4; ++tm) {
        int tb = t_base + tm * 16;
        if (tb + groupID < n_tok) {
            if (c0 < w.m) y_out[size_t(tb + groupID) * y_stride + c0] = acc[tm][0];
            if (c0 + 1 < w.m) y_out[size_t(tb + groupID) * y_stride + c0 + 1] = acc[tm][1];
        }
        if (tb + groupID + 8 < n_tok) {
            if (c0 < w.m) y_out[size_t(tb + groupID + 8) * y_stride + c0] = acc[tm][2];
            if (c0 + 1 < w.m) y_out[size_t(tb + groupID + 8) * y_stride + c0 + 1] = acc[tm][3];
        }
    }
#else
    (void)w; (void)act_base; (void)ng_act; (void)n_tok; (void)y_out; (void)y_stride;
#endif
}

template <int Q>
__global__ void dense_tc_compact_plain(
    W w, const Act *act_base, int ng_act, int n_tok, float *y_out, int y_stride) {
#if __CUDA_ARCH__ >= 800
    __shared__ uint32_t sh_q[8][64][9];
    __shared__ float sh_sc[8][64];
    __shared__ int16_t sh_qs[8][64];
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int groupID = lane >> 2;
    int tid = lane & 3;
    int r_tile = blockIdx.x;
    int r_my = r_tile * 32 + warp * 8 + groupID;
    bool valid_r = (r_my < w.m);
    int t_base = blockIdx.y * 64;
    if (t_base >= n_tok) return;
    const byte_t *row_my = valid_r ? (w.p + size_t(w.row(r_my)) * w.bytes) : nullptr;
    float acc[4][4] = {};
    int ng = w.n >> 5;
    int n_blk = (ng + 7) >> 3;
    for (int blk = 0; blk < n_blk; ++blk) {
        load_act_superblock_sh(act_base, ng_act, ng, t_base, n_tok, blk, sh_q, sh_sc, sh_qs);
        for (int g = 0; g < 8; ++g) {
            int j = blk * 8 + g;
            if (j >= ng) break;
            uint32_t b0 = 0, b1 = 0;
            float d0 = 0.f, d1 = 0.f;
            [[maybe_unused]] float bias = 0.f;
            if (valid_r) (void)unpack_tc_w<Q>(row_my, j, tid, b0, b1, d0, d1, bias);
            tc_mma4_step_sh<Q>(b0, b1, d0, d1, bias, groupID, tid, sh_q[g], sh_sc[g], sh_qs[g], acc);
        }
        __syncthreads();
    }
    int c0 = r_tile * 32 + warp * 8 + tid * 2;
#pragma unroll
    for (int tm = 0; tm < 4; ++tm) {
        int tb = t_base + tm * 16;
        if (tb + groupID < n_tok) {
            if (c0 < w.m) y_out[size_t(tb + groupID) * y_stride + c0] = acc[tm][0];
            if (c0 + 1 < w.m) y_out[size_t(tb + groupID) * y_stride + c0 + 1] = acc[tm][1];
        }
        if (tb + groupID + 8 < n_tok) {
            if (c0 < w.m) y_out[size_t(tb + groupID + 8) * y_stride + c0] = acc[tm][2];
            if (c0 + 1 < w.m) y_out[size_t(tb + groupID + 8) * y_stride + c0 + 1] = acc[tm][3];
        }
    }
#else
    (void)w; (void)act_base; (void)ng_act; (void)n_tok; (void)y_out; (void)y_stride;
#endif
}

// Compact FP32 dense GEMM for SM75+ (e.g. ffn_gate_inp 3072 -> 512).
// Grid: ((w.m + 7) / 8, (n_tok + 15) / 16), block: 256 threads (8 warps = 8 rows).
__global__ void dense_f32_compact(
    W w, const float *x_base, int x_stride, int n_tok, float *y_out, int y_stride) {
    int r = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (r >= w.m) return;
    int lane = threadIdx.x & 31;
    int t_base = blockIdx.y * 16;
    int cur = min(16, n_tok - t_base);
    if (cur <= 0) return;
    const float *row = reinterpret_cast<const float *>(w.p + size_t(w.row(r)) * w.bytes);
    float acc[16] = {};
    if ((w.n & 3) == 0) {
        const float4 *row4 = reinterpret_cast<const float4 *>(row);
        int n4 = w.n >> 2;
        for (int j = lane; j < n4; j += 32) {
            float4 wv = __ldg(row4 + j);
            if (cur == 16) {
#pragma unroll
                for (int t = 0; t < 16; ++t) {
                    float4 xv = reinterpret_cast<const float4 *>(x_base + size_t(t_base + t) * x_stride)[j];
                    acc[t] = fmaf(wv.x, xv.x, acc[t]);
                    acc[t] = fmaf(wv.y, xv.y, acc[t]);
                    acc[t] = fmaf(wv.z, xv.z, acc[t]);
                    acc[t] = fmaf(wv.w, xv.w, acc[t]);
                }
            } else {
                for (int t = 0; t < cur; ++t) {
                    float4 xv = reinterpret_cast<const float4 *>(x_base + size_t(t_base + t) * x_stride)[j];
                    acc[t] = fmaf(wv.x, xv.x, acc[t]);
                    acc[t] = fmaf(wv.y, xv.y, acc[t]);
                    acc[t] = fmaf(wv.z, xv.z, acc[t]);
                    acc[t] = fmaf(wv.w, xv.w, acc[t]);
                }
            }
        }
    } else {
        for (int j = lane; j < w.n; j += 32) {
            float wv = __ldg(row + j);
            for (int t = 0; t < cur; ++t)
                acc[t] = fmaf(wv, x_base[size_t(t_base + t) * x_stride + j], acc[t]);
        }
    }
    for (int t = 0; t < cur; ++t) {
        float v = sum(acc[t]);
        if (!lane) y_out[size_t(t_base + t) * y_stride + r] = v;
    }
}

// Compact FP16 (Q==1) / BF16 (Q==30) dense GEMM for all RTX SMs (SM 75+).
// Grid: ((w.m + 7) / 8, (n_tok + 15) / 16), block: 256 threads (8 warps = 8 rows).
template <int Q>
__global__ void dense_fp16_bf16_compact(
    W w, const float *x_base, int x_stride, int n_tok, float *y_out, int y_stride) {
    static_assert(Q == 1 || Q == 30);
    int r = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (r >= w.m) return;
    int lane = threadIdx.x & 31;
    int t_base = blockIdx.y * 16;
    int cur = min(16, n_tok - t_base);
    if (cur <= 0) return;
    const uint16_t *row = reinterpret_cast<const uint16_t *>(w.p + size_t(w.row(r)) * w.bytes);
    float acc[16] = {};
    for (int j = lane; j < w.n; j += 32) {
        uint16_t raw = __ldg(row + j);
        float wv = (Q == 1) ? float(__ushort_as_half(raw)) : __uint_as_float(uint32_t(raw) << 16);
        for (int t = 0; t < cur; ++t)
            acc[t] = fmaf(wv, x_base[size_t(t_base + t) * x_stride + j], acc[t]);
    }
    for (int t = 0; t < cur; ++t) {
        float v = sum(acc[t]);
        if (!lane) y_out[size_t(t_base + t) * y_stride + r] = v;
    }
}

// Real SM75 (Turing RTX 20) DP4A compact GEMM kernels — zero empty no-ops!
// Also exercised when WIZZA_NEMO_NO_TC=1 on SM80+ GPUs for cross-arch parity verification.
// Grid: ((w.m + 7) / 8, (n_tok + 15) / 16), block: 256 threads (8 warps = 8 rows).
template <int Q>
__global__ void dense_dp4a_compact_plain(
    W w, const Act *act_base, int ng_act, int n_tok, float *y_out, int y_stride) {
    __shared__ uint32_t sh_q[8][16][8];
    __shared__ float sh_sc[8][16];
    [[maybe_unused]] __shared__ int16_t sh_qs[8][16];
    int r = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int g_l = lane >> 2, tid = lane & 3;
    int t_base = blockIdx.y * 16;
    int cur = min(16, n_tok - t_base);
    if (cur <= 0) return;
    bool valid_r = (r < w.m);
    const byte_t *row_my = valid_r ? (w.p + size_t(w.row(r)) * w.bytes) : nullptr;
    float acc[16] = {};
    int ng = w.n >> 5;
    for (int j_base = 0; j_base < ng; j_base += 8) {
        for (int s = threadIdx.x; s < 128; s += 256) {
            int lt = s >> 3, g = s & 7, jg = j_base + g;
            if (lt < cur && jg < ng) {
                const Act &x = act_base[size_t(t_base + lt) * ng_act + jg];
                sh_sc[g][lt] = x.scale;
                sh_qs[g][lt] = int16_t(int(x.qsum16[0]) + int(x.qsum16[1]));
#pragma unroll
                for (int k = 0; k < 8; ++k) sh_q[g][lt][k] = uint32_t(x.q[k]);
            } else {
                sh_sc[g][lt] = 0.f;
                sh_qs[g][lt] = 0;
#pragma unroll
                for (int k = 0; k < 8; ++k) sh_q[g][lt][k] = 0u;
            }
        }
        __syncthreads();
        int j = j_base + g_l;
        if (valid_r && j < ng) {
            uint32_t w0 = 0, w1 = 0;
            float d0 = 0.f, d1 = 0.f, bias = 0.f;
            (void)unpack_tc_w<Q>(row_my, j, tid, w0, w1, d0, d1, bias);
            for (int t = 0; t < cur; ++t) {
                int dp0 = __dp4a(int(w0), int(sh_q[g_l][t][tid]), 0);
                int dp1 = __dp4a(int(w1), int(sh_q[g_l][t][4 + tid]), 0);
                float v = (Q == 14 || Q == 17 || Q == 22) ? (float(dp0) * d0 + float(dp1) * d1)
                                                          : (float(dp0 + dp1) * d0);
                if constexpr (Q == 12 || Q == 13 || Q == 19)
                    if (tid == 0) v = fmaf(bias, float(sh_qs[g_l][t]), v);
                acc[t] = fmaf(v, sh_sc[g_l][t], acc[t]);
            }
        }
        __syncthreads();
    }
    if (valid_r) {
        for (int t = 0; t < cur; ++t) {
            float v = sum(acc[t]);
            if (!lane) y_out[size_t(t_base + t) * y_stride + r] = v;
        }
    }
}

template <int Q>
__global__ void dense_dp4a_compact_tiled(
    W w, const Act *act_base, int ng_act, int n_tok, float *y_out, int y_stride) {
    static_assert(Q == 8 || Q == 12 || Q == 13 || Q == 14);
    __shared__ uint32_t sh_q[8][16][8];
    __shared__ float sh_sc[8][16];
    [[maybe_unused]] __shared__ int16_t sh_qs[8][16];
    int r = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int g_l = lane >> 2, tid = lane & 3;
    [[maybe_unused]] int r_tile = r >> 5, row_in_tile = r & 31;
    int t_base = blockIdx.y * 16;
    int cur = min(16, n_tok - t_base);
    if (cur <= 0) return;
    bool valid_r = (r < w.m);
    float acc[16] = {};
    int ng = w.n >> 5;
    int n_blk = (ng + 7) >> 3;
    [[maybe_unused]] const byte_t *row_ptr = valid_r ? (w.p + size_t(r) * w.bytes) : nullptr;
    for (int blk = 0; blk < n_blk; ++blk) {
        for (int s = threadIdx.x; s < 128; s += 256) {
            int lt = s >> 3, g = s & 7, jg = blk * 8 + g;
            if (lt < cur && jg < ng) {
                const Act &x = act_base[size_t(t_base + lt) * ng_act + jg];
                sh_sc[g][lt] = x.scale;
                sh_qs[g][lt] = int16_t(int(x.qsum16[0]) + int(x.qsum16[1]));
#pragma unroll
                for (int k = 0; k < 8; ++k) sh_q[g][lt][k] = uint32_t(x.q[k]);
            } else {
                sh_sc[g][lt] = 0.f;
                sh_qs[g][lt] = 0;
#pragma unroll
                for (int k = 0; k < 8; ++k) sh_q[g][lt][k] = 0u;
            }
        }
        __syncthreads();
        int j = blk * 8 + g_l;
        if (valid_r && j < ng) {
            uint32_t b0 = 0, b1 = 0;
            float d0 = 0.f, d1 = 0.f;
            [[maybe_unused]] float bias = 0.f;
            if constexpr (Q == 8) {
                const byte_t *grp = row_ptr + size_t(j >> 5) * 1088;
                int k32 = j & 31;
                d0 = d1 = float(__ldg(reinterpret_cast<const half *>(grp) + k32));
                const uint32_t *g32 = reinterpret_cast<const uint32_t *>(grp + 64);
                b0 = __ldg(&g32[tid * 32 + k32]);
                b1 = __ldg(&g32[(4 + tid) * 32 + k32]);
            } else if constexpr (Q == 12) {
                int NB = w.n >> 8;
                const uint32_t *base = reinterpret_cast<const uint32_t *>(w.p) +
                                       (size_t(r_tile) * NB + blk) * 36 * 32 + row_in_tile;
                uint32_t hdr = __ldg(&base[0]);
                float sc_s = fp16_to_fp32(uint16_t(hdr)), mn_s = fp16_to_fp32(uint16_t(hdr >> 16));
                int p = g_l >> 1, sub = g_l & 1;
                uint8_t a_sc, b_mn;
                get_scale_min_k4_reg(g_l, __ldg(&base[32]), __ldg(&base[64]), __ldg(&base[96]), a_sc, b_mn);
                uint32_t q0 = __ldg(&base[(4 + 8 * p + tid) * 32]);
                uint32_t q1 = __ldg(&base[(4 + 8 * p + 4 + tid) * 32]);
                b0 = (q0 >> (4 * sub)) & 0x0f0f0f0fu;
                b1 = (q1 >> (4 * sub)) & 0x0f0f0f0fu;
                d0 = d1 = sc_s * float(a_sc);
                bias = -mn_s * float(b_mn);
            } else if constexpr (Q == 13) {
                int NB = w.n >> 8;
                const uint32_t *base = reinterpret_cast<const uint32_t *>(w.p) +
                                       (size_t(r_tile) * NB + blk) * 44 * 32 + row_in_tile;
                uint32_t hdr = __ldg(&base[0]);
                float sc_s = fp16_to_fp32(uint16_t(hdr)), mn_s = fp16_to_fp32(uint16_t(hdr >> 16));
                int p = g_l >> 1, sub = g_l & 1;
                uint8_t a_sc, b_mn;
                get_scale_min_k4_reg(g_l, __ldg(&base[32]), __ldg(&base[64]), __ldg(&base[96]), a_sc, b_mn);
                uint32_t lo0 = __ldg(&base[(12 + 8 * p + tid) * 32]);
                uint32_t lo1 = __ldg(&base[(12 + 8 * p + 4 + tid) * 32]);
                uint32_t qh0 = __ldg(&base[(4 + tid) * 32]);
                uint32_t qh1 = __ldg(&base[(8 + tid) * 32]);
                b0 = ((lo0 >> (4 * sub)) & 0x0f0f0f0fu) | (((qh0 >> g_l) & 0x01010101u) << 4);
                b1 = ((lo1 >> (4 * sub)) & 0x0f0f0f0fu) | (((qh1 >> g_l) & 0x01010101u) << 4);
                d0 = d1 = sc_s * float(a_sc);
                bias = -mn_s * float(b_mn);
            } else {
                int NB = w.n >> 8;
                const byte_t *blk_ptr = w.p + (size_t(r_tile) * NB + blk) * 6720;
                const uint32_t *base = reinterpret_cast<const uint32_t *>(blk_ptr) + row_in_tile;
                float scale = fp16_to_fp32(__ldg(reinterpret_cast<const uint16_t *>(blk_ptr + 6656) + row_in_tile));
                int hf = g_l >> 2, t_sub = g_l & 3;
                uint32_t sc32 = __ldg(&base[(48 + 2 * hf + (t_sub >> 1)) * 32]);
                unsigned sc16 = (t_sub & 1) ? (sc32 >> 16) : (sc32 & 0xffffu);
                d0 = scale * float(int8_t(sc16 & 255u));
                d1 = scale * float(int8_t(sc16 >> 8));
                int lo_shift = 4 * (t_sub >> 1), hi_shift = 2 * t_sub;
                uint32_t lo0 = __ldg(&base[(hf * 16 + (t_sub & 1) * 8 + tid) * 32]);
                uint32_t lo1 = __ldg(&base[(hf * 16 + (t_sub & 1) * 8 + 4 + tid) * 32]);
                uint32_t hi0 = __ldg(&base[(32 + hf * 8 + tid) * 32]);
                uint32_t hi1 = __ldg(&base[(32 + hf * 8 + 4 + tid) * 32]);
                b0 = __vsub4(((lo0 >> lo_shift) & 0x0f0f0f0fu) | (((hi0 >> hi_shift) & 0x03030303u) << 4), 0x20202020u);
                b1 = __vsub4(((lo1 >> lo_shift) & 0x0f0f0f0fu) | (((hi1 >> hi_shift) & 0x03030303u) << 4), 0x20202020u);
            }
            for (int t = 0; t < cur; ++t) {
                int dp0 = __dp4a(int(b0), int(sh_q[g_l][t][tid]), 0);
                int dp1 = __dp4a(int(b1), int(sh_q[g_l][t][4 + tid]), 0);
                float v = (Q == 14) ? (float(dp0) * d0 + float(dp1) * d1) : (float(dp0 + dp1) * d0);
                if constexpr (Q == 12 || Q == 13)
                    if (tid == 0) v = fmaf(bias, float(sh_qs[g_l][t]), v);
                acc[t] = fmaf(v, sh_sc[g_l][t], acc[t]);
            }
        }
        __syncthreads();
    }
    if (valid_r) {
        for (int t = 0; t < cur; ++t) {
            float v = sum(acc[t]);
            if (!lane) y_out[size_t(t_base + t) * y_stride + r] = v;
        }
    }
}
