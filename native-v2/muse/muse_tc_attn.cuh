// Wizza Muse: FlashAttention-2 GQA-16 Tensor Core (SM 80+):
//   1) muse_fa2_gqa16_prefill: 8 warps = 8 query tokens x 16 GQA heads = 128 queries/CTA sharing ONE KV stream!
//   2) muse_fa2_gqa16_split  : Split-K cooperative multi-token verify (M=4,8,16) reading KV ONCE per 8 tokens!
//      Uses exact ordered tail after bit-identical TILE_K=32 prefix TC chunks -> 100% BIT-EXACT tree parity!
// Key upgrades over legacy muse_tc_prefill:
//   - Only 16 KB shared memory (vs 41.5 KB!) -> 3-4 CTAs/SM
//   - XOR-swizzled 16-byte chunks -> ZERO bank conflicts
//   - Native ldmatrix.m8n8.x4 (K) & ldmatrix.m8n8.x4.trans (V) -> ZERO half->float->half, ZERO scalar LDS.U16!
//   - TILE_K = 32 keys per online-softmax step (2x fewer expf rescales)
//   - Handles ALL rows >= 16 (prefill), M=4..16 (verify), SWA & Global, FP16 & Q8_0 KV!
#pragma once

__device__ __forceinline__ uint32_t muse_fp_pair(float a, float b) {
    const half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t *>(&h);
}

__device__ __forceinline__ void muse_mma16(float *d, const uint32_t *a, uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d; (void)a; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void muse_ldmatrix_x4(uint32_t (&r)[4], const void *smem_ptr) {
#if __CUDA_ARCH__ >= 800
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(addr));
#else
    (void)r; (void)smem_ptr;
#endif
}

__device__ __forceinline__ void muse_ldmatrix_x4_trans(uint32_t (&r)[4], const void *smem_ptr) {
#if __CUDA_ARCH__ >= 800
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(addr));
#else
    (void)r; (void)smem_ptr;
#endif
}

// Compute 1 TILE_K=32 step of Q[16x128] @ K^T[128x32] + online softmax + P[16x32] @ V[32x128]
template <bool CHECK_MASK>
__device__ __forceinline__ void fa2_gqa16_step32(
    const uint32_t (&aq)[8][4],
    const half (&sh_k)[32][128], const half (&sh_v)[32][128],
    int k0, int n_cur, int p_start, int p_end_incl,
    float (&mxv)[2], float (&den)[2], float (&acc)[16][4], int lane) {
#if __CUDA_ARCH__ >= 800
    const int q_mat = lane >> 3, m_row = lane & 7;
    [[maybe_unused]] const int j_unused = lane & 3;
    float scores[4][4] = {};

#pragma unroll
    for (int k_sub = 0; k_sub < 2; ++k_sub) {
        const int row_k = k_sub * 16 + (q_mat >> 1) * 8 + m_row;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int col8 = (u * 2 + (q_mat & 1)) ^ (row_k & 7);
            uint32_t b[4];
            muse_ldmatrix_x4(b, &sh_k[row_k][col8 * 8]);
            muse_mma16(scores[2 * k_sub + 0], aq[u], b[0], b[1]);
            muse_mma16(scores[2 * k_sub + 1], aq[u], b[2], b[3]);
        }
    }

    uint32_t prob[2][4];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        float tile_m = -1e30f;
        float s[4][2];
#pragma unroll
        for (int h = 0; h < 4; ++h) {
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                float sv = scores[h][2 * r + c];
                if constexpr (CHECK_MASK) {
                    const int rel = 8 * h + 2 * (lane & 3) + c;
                    const int p = k0 + rel;
                    if (rel >= n_cur || p < p_start || p > p_end_incl) sv = -1e30f;
                }
                s[h][c] = sv;
                tile_m = fmaxf(tile_m, sv);
            }
        }
        tile_m = fmaxf(tile_m, __shfl_xor_sync(0xffffffff, tile_m, 1));
        tile_m = fmaxf(tile_m, __shfl_xor_sync(0xffffffff, tile_m, 2));

        if (tile_m <= -1e29f) {
            prob[0][r] = 0u; prob[0][r + 2] = 0u;
            prob[1][r] = 0u; prob[1][r + 2] = 0u;
            continue;
        }
        const float prev_m = mxv[r];
        const float nm = fmaxf(prev_m, tile_m);
        const float alpha = (prev_m <= -1e29f) ? 0.f : expf(prev_m - nm);
        mxv[r] = nm;

        float total = 0.f;
        float ps[4][2];
#pragma unroll
        for (int h = 0; h < 4; ++h) {
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                float e = (s[h][c] <= -1e29f) ? 0.f : expf(s[h][c] - nm);
                ps[h][c] = e;
                total += e;
            }
        }
        total += __shfl_xor_sync(0xffffffff, total, 1);
        total += __shfl_xor_sync(0xffffffff, total, 2);
        den[r] = den[r] * alpha + total;

        prob[0][r]     = muse_fp_pair(ps[0][0], ps[0][1]);
        prob[0][r + 2] = muse_fp_pair(ps[1][0], ps[1][1]);
        prob[1][r]     = muse_fp_pair(ps[2][0], ps[2][1]);
        prob[1][r + 2] = muse_fp_pair(ps[3][0], ps[3][1]);

        if (alpha != 1.f) {
#pragma unroll
            for (int h = 0; h < 16; ++h) {
                acc[h][2 * r]     *= alpha;
                acc[h][2 * r + 1] *= alpha;
            }
        }
    }

#pragma unroll
    for (int k_sub = 0; k_sub < 2; ++k_sub) {
        const int row_v = k_sub * 16 + (q_mat & 1) * 8 + m_row;
#pragma unroll
        for (int d_pair = 0; d_pair < 8; ++d_pair) {
            const int col8 = (2 * d_pair + (q_mat >> 1)) ^ (row_v & 7);
            uint32_t v[4];
            muse_ldmatrix_x4_trans(v, &sh_v[row_v][col8 * 8]);
            muse_mma16(acc[2 * d_pair + 0], prob[k_sub], v[0], v[1]);
            muse_mma16(acc[2 * d_pair + 1], prob[k_sub], v[2], v[3]);
        }
    }
#else
    (void)aq; (void)sh_k; (void)sh_v; (void)k0; (void)n_cur;
    (void)p_start; (void)p_end_incl; (void)mxv; (void)den; (void)acc; (void)lane;
#endif
}

// Cooperative load of up to 32 KV rows into XOR-swizzled SMEM (16-byte uint4 chunks)
template <int NT>
__device__ __forceinline__ void fa2_load_kv32_swz(
    half (&sh_k)[32][128], half (&sh_v)[32][128],
    int k0, int n_cur, int kv,
    const half *k_swa, const half *v_swa,
    half *const *k_pages, half *const *v_pages,
    int8_t *const *k_q8_pages, int8_t *const *v_q8_pages,
    half *const *k_sc_pages, half *const *v_sc_pages,
    int swa_ring, int global_q8, int tid) {
    // Total 16-byte chunks = 32 rows * 16 chunks/row = 512 chunks.
    for (int idx = tid; idx < 512; idx += NT) {
        const int r = idx >> 4;
        const int c8 = idx & 15;
        const int c8_swz = c8 ^ (r & 7);
        half *kd = &sh_k[r][c8_swz * 8];
        half *vd = &sh_v[r][c8_swz * 8];
        if (r >= n_cur) {
            *reinterpret_cast<uint4 *>(kd) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4 *>(vd) = make_uint4(0, 0, 0, 0);
            continue;
        }
        const int p = k0 + r;
        const int col = c8 * 8;
        if (swa_ring > 0) {
            const size_t off = (size_t(p % swa_ring) * 2 + kv) * 128 + col;
            *reinterpret_cast<uint4 *>(kd) = __ldg(reinterpret_cast<const uint4 *>(k_swa + off));
            *reinterpret_cast<uint4 *>(vd) = __ldg(reinterpret_cast<const uint4 *>(v_swa + off));
        } else if (global_q8) {
            const int pg = p >> KV_PAGE_SHIFT;
            const int in_pg = p & KV_PAGE_MASK;
            const size_t off = (size_t(in_pg) * 2 + kv) * 128 + col;
            const size_t sc_off = (size_t(in_pg) * 2 + kv) * 4 + (col >> 5);
            load_kv8_to_sh(kd, nullptr, k_q8_pages[pg] + off, __ldg(&k_sc_pages[pg][sc_off]), 1);
            load_kv8_to_sh(vd, nullptr, v_q8_pages[pg] + off, __ldg(&v_sc_pages[pg][sc_off]), 1);
        } else {
            const int pg = p >> KV_PAGE_SHIFT;
            const int in_pg = p & KV_PAGE_MASK;
            const size_t off = (size_t(in_pg) * 2 + kv) * 128 + col;
            *reinterpret_cast<uint4 *>(kd) = __ldg(reinterpret_cast<const uint4 *>(k_pages[pg] + off));
            *reinterpret_cast<uint4 *>(vd) = __ldg(reinterpret_cast<const uint4 *>(v_pages[pg] + off));
        }
    }
}

// ============================================================================
// 1) Wizza FlashAttention-2 GQA-16 Prefill (8 warps = 8 tokens x 16 heads = 128 queries/CTA!)
// Grid: ((rows + 7) / 8, n_head_kv = 2), Block: 256 threads. SMEM: 16 KB!
// ============================================================================
__global__ void __launch_bounds__(256, 2) muse_fa2_gqa16_prefill(
    const float *__restrict__ q, const float *__restrict__ gate,
    const half *__restrict__ k_swa, const half *__restrict__ v_swa,
    half *const *k_pages, half *const *v_pages,
    int8_t *const *k_q8_pages, int8_t *const *v_q8_pages,
    half *const *k_sc_pages, half *const *v_sc_pages,
    float *__restrict__ out_fp, Act *__restrict__ out_q,
    const int *__restrict__ d_pos, int rows, int n_swa, int swa_ring,
    int global_q8, float kq_scale, int write_fp) {
#if __CUDA_ARCH__ >= 800
    __shared__ alignas(16) union {
        struct {
            half k[32][128];
            half v[32][128];
        } kv;
        float epi[8][2][128]; // 8 KB (overlays cleanly with kv!)
    } smem;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2, j = lane & 3;
    const int kv = blockIdx.y;
    const int t0 = blockIdx.x * 8;
    const int t = t0 + wid;
    const bool valid_t = (t < rows);

    const int base = *d_pos;
    const int at = base + t;
    const int p_start = (n_swa > 0 && at >= n_swa) ? (at - n_swa + 1) : 0;
    const int tile_lo = (n_swa > 0 && base + t0 >= n_swa) ? (base + t0 - n_swa + 1) : 0;
    const int tile_hi = base + min(rows, t0 + 8);
    const int full_lo = max(tile_lo, (n_swa > 0 && base + min(rows, t0 + 8) - 1 >= n_swa)
                                         ? (base + min(rows, t0 + 8) - n_swa) : 0);
    const int full_hi = base + t0; // tiles strictly before t0 are causal-full for ALL 8 tokens!

    // Load Q[16 heads x 128 dims] for token t into registers (pre-scaled!)
    uint32_t aq[8][4];
    const float *qt = q + size_t(min(t, rows - 1)) * P + (16 * kv) * 128;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
#pragma unroll
        for (int z = 0; z < 4; ++z) {
            const int col = 16 * u + 2 * j + (z / 2) * 8;
            const int h_loc = g + (z & 1) * 8;
            const float *ap = qt + h_loc * 128 + col;
            aq[u][z] = muse_fp_pair(ap[0] * kq_scale, ap[1] * kq_scale);
        }
    }

    float mxv[2] = {-1e30f, -1e30f};
    float den[2] = {0.f, 0.f};
    float acc[16][4] = {};

    for (int k0 = tile_lo; k0 < tile_hi; k0 += 32) {
        const int n_cur = min(32, tile_hi - k0);
        fa2_load_kv32_swz<256>(smem.kv.k, smem.kv.v, k0, n_cur, kv,
                               k_swa, v_swa, k_pages, v_pages,
                               k_q8_pages, v_q8_pages, k_sc_pages, v_sc_pages,
                               swa_ring, global_q8, tid);
        __syncthreads();
        if (valid_t) {
            if (n_cur == 32 && k0 >= full_lo && k0 + 32 <= full_hi) {
                fa2_gqa16_step32<false>(aq, smem.kv.k, smem.kv.v, k0, 32, p_start, at, mxv, den, acc, lane);
            } else {
                fa2_gqa16_step32<true>(aq, smem.kv.k, smem.kv.v, k0, n_cur, p_start, at, mxv, den, acc, lane);
            }
        }
        __syncthreads();
    }

    if (!valid_t) return;
    const float inv0 = den[0] > 0.f ? (1.f / den[0]) : 0.f;
    const float inv1 = den[1] > 0.f ? (1.f / den[1]) : 0.f;
    const float *gt = gate + size_t(t) * P + (16 * kv) * 128;
    float *fpt = (write_fp && out_fp) ? (out_fp + size_t(t) * P + (16 * kv) * 128) : nullptr;

    // Stream 2 heads at a time through 8 KB smem.epi[wid][2][128] (ZERO extra SMEM!)
#pragma unroll
    for (int h_pair = 0; h_pair < 8; ++h_pair) {
        const int h_lo = h_pair;
        const int h_hi = h_pair + 8;
        if (g == h_lo) {
#pragma unroll
            for (int d_tile = 0; d_tile < 16; ++d_tile) {
                const int d0 = 8 * d_tile + 2 * j;
                smem.epi[wid][0][d0]     = acc[d_tile][0] * inv0;
                smem.epi[wid][0][d0 + 1] = acc[d_tile][1] * inv0;
                smem.epi[wid][1][d0]     = acc[d_tile][2] * inv1;
                smem.epi[wid][1][d0 + 1] = acc[d_tile][3] * inv1;
            }
        }
        __syncwarp();
#pragma unroll
        for (int s_h = 0; s_h < 2; ++s_h) {
            const int hl = (s_h == 0) ? h_lo : h_hi;
            const int h_abs = kv * 16 + hl;
#pragma unroll
            for (int d = 0; d < 4; ++d) {
                const int col_d = d * 32 + lane;
                const float v = smem.epi[wid][s_h][col_d] * sig(gt[hl * 128 + col_d]);
                if (fpt) fpt[hl * 128 + col_d] = v;
                quant_warp_write(v, out_q + size_t(h_abs * 4 + d) * ACT_T_STRIDE + t, lane);
            }
        }
        __syncwarp();
    }
#else
    (void)q; (void)gate; (void)k_swa; (void)v_swa; (void)k_pages; (void)v_pages;
    (void)k_q8_pages; (void)v_q8_pages; (void)k_sc_pages; (void)v_sc_pages;
    (void)out_fp; (void)out_q; (void)d_pos; (void)rows; (void)n_swa; (void)swa_ring;
    (void)global_q8; (void)kq_scale; (void)write_fp;
#endif
}

// ============================================================================
// 2) Wizza FlashAttention-2 GQA-16 Split-K Verify (M = 4, 8, 16, Global KV!)
//    Grid: (n_splits, n_head_kv = 2, (rows + 7) / 8), Block: 256 threads (8 warps).
//    BIT-EXACT TREE PARITY:
//      - Prefix [0 .. pos0) is split into TILE_K=32 chunks determined ONLY by pos0 (NOT rows!).
//      - Final split (sp == n_splits - 1) appends the tiny [pos0 .. pos0+rows-1] tail using
//        the exact ordered per-row scalar recurrence (0..depth_t-1, then self slot t).
//      -> row `slot` in M=8/16 executes the EXACT same FP ops as row `depth` in M=4!
// ============================================================================
__global__ void __launch_bounds__(256, 2) muse_fa2_gqa16_split(
    const float *__restrict__ q,
    const half *__restrict__ k_swa, const half *__restrict__ v_swa,
    half *const *k_pages, half *const *v_pages,
    int8_t *const *k_q8_pages, int8_t *const *v_q8_pages,
    half *const *k_sc_pages, half *const *v_sc_pages,
    float *__restrict__ split_out, float *__restrict__ split_m, float *__restrict__ split_l,
    const int *__restrict__ d_pos, int rows, int n_splits, int n_swa, int swa_ring,
    int global_q8, float kq_scale) {
#if __CUDA_ARCH__ >= 800
    __shared__ alignas(16) union {
        struct {
            half k[32][128];
            half v[32][128];
        } kv;
        float epi[8][2][128];
    } smem;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2, j = lane & 3;
    const int sp = blockIdx.x;
    const int kv = blockIdx.y;
    const int t = blockIdx.z * 8 + wid;
    const bool valid_t = (t < rows);

    const int pos0 = *d_pos;
    // Prefix range [p_prefix_lo, pos0) determined SOLELY by pos0 (never by rows!)
    const int p_prefix_lo = (n_swa > 0 && pos0 > n_swa) ? (pos0 - n_swa) : 0;
    const int prefix_len = pos0 - p_prefix_lo;
    const int prefix_tiles = (prefix_len + 31) >> 5;
    const int tiles_per_split = (prefix_tiles + n_splits - 1) / n_splits;
    const int k_beg = p_prefix_lo + sp * tiles_per_split * 32;
    const int k_end = min(pos0, k_beg + tiles_per_split * 32);
    const bool do_tail = (sp == n_splits - 1);

    if (k_beg >= k_end && !do_tail) {
        if (valid_t && lane < 16) {
            const size_t meta = (size_t(t) * 32 + kv * 16 + lane) * n_splits + sp;
            split_m[meta] = -1e30f;
            split_l[meta] = 0.f;
        }
        return;
    }

    const int depth_t = valid_t ? verify_depth(d_pos, t) : 0;
    const int pos_t = pos0 + depth_t;
    const int p_start_t = (n_swa > 0 && pos_t >= n_swa) ? (pos_t - n_swa + 1) : 0;

    uint32_t aq[8][4];
    const float *qt = q + size_t(min(t, rows - 1)) * P + (16 * kv) * 128;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
#pragma unroll
        for (int z = 0; z < 4; ++z) {
            const int col = 16 * u + 2 * j + (z / 2) * 8;
            const int h_loc = g + (z & 1) * 8;
            const float *ap = qt + h_loc * 128 + col;
            aq[u][z] = muse_fp_pair(ap[0] * kq_scale, ap[1] * kq_scale);
        }
    }

    float mxv[2] = {-1e30f, -1e30f};
    float den[2] = {0.f, 0.f};
    float acc[16][4] = {};

    // 1. Cooperative TILE_K=32 prefix loop (exact same tiles & order for tree and straight!)
    for (int k0 = k_beg; k0 < k_end; k0 += 32) {
        const int n_cur = min(32, k_end - k0);
        fa2_load_kv32_swz<256>(smem.kv.k, smem.kv.v, k0, n_cur, kv,
                               k_swa, v_swa, k_pages, v_pages,
                               k_q8_pages, v_q8_pages, k_sc_pages, v_sc_pages,
                               swa_ring, global_q8, tid);
        __syncthreads();
        if (valid_t) {
            if (n_cur == 32 && k0 >= p_start_t) {
                fa2_gqa16_step32<false>(aq, smem.kv.k, smem.kv.v, k0, 32, p_start_t, pos0 - 1, mxv, den, acc, lane);
            } else {
                fa2_gqa16_step32<true>(aq, smem.kv.k, smem.kv.v, k0, n_cur, p_start_t, pos0 - 1, mxv, den, acc, lane);
            }
        }
        __syncthreads();
    }

    // Write prefix partial results into smem.epi[wid][2][128], 2 heads at a time.
    // On final split, finish with exact ordered scalar tail (0..depth_t-1, then self slot t)
    // so tree leaves and straight chain produce 100.000% BIT-EXACT identical floats!
    if (!valid_t) return;

#pragma unroll
    for (int h_pair = 0; h_pair < 8; ++h_pair) {
        const int h_lo = h_pair;
        const int h_hi = h_pair + 8;
        if (g == h_lo) {
#pragma unroll
            for (int d_tile = 0; d_tile < 16; ++d_tile) {
                const int d0 = 8 * d_tile + 2 * j;
                smem.epi[wid][0][d0]     = acc[d_tile][0];
                smem.epi[wid][0][d0 + 1] = acc[d_tile][1];
                smem.epi[wid][1][d0]     = acc[d_tile][2];
                smem.epi[wid][1][d0 + 1] = acc[d_tile][3];
            }
        }
        __syncwarp();

        // Broadcast per-head (m, l) from lane 4*h_lo across the warp
        float mh[2], lh[2];
        mh[0] = __shfl_sync(0xffffffff, mxv[0], 4 * h_lo);
        lh[0] = __shfl_sync(0xffffffff, den[0], 4 * h_lo);
        mh[1] = __shfl_sync(0xffffffff, mxv[1], 4 * h_lo);
        lh[1] = __shfl_sync(0xffffffff, den[1], 4 * h_lo);

        float o0[4], o1[4];
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            o0[d] = smem.epi[wid][0][d * 32 + lane];
            o1[d] = smem.epi[wid][1][d * 32 + lane];
        }

        if (do_tail) {
            const float *qp0 = qt + h_lo * 128;
            const float *qp1 = qt + h_hi * 128;
            float q0[4], q1[4];
#pragma unroll
            for (int d = 0; d < 4; ++d) {
                q0[d] = qp0[d * 32 + lane] * kq_scale;
                q1[d] = qp1[d * 32 + lane] * kq_scale;
            }
            // Wait: read tail directly from global/L2 (only 1..4 rows, hot in L2!) -> zero SMEM collision!
            for (int s_idx = 0; s_idx <= depth_t; ++s_idx) {
                int slot = s_idx;
                if (d_pos[1] == 2) {
                    slot = tree_mask_nth_slot(reinterpret_cast<const TreeState *>(d_pos)->mask[t], s_idx);
                } else if (s_idx == depth_t) {
                    slot = t;
                }
                const int p = pos0 + slot;
                float k0, k1, k2, k3, v0, v1, v2, v3;
                if (swa_ring > 0) {
                    const size_t off = (size_t(p % swa_ring) * 2 + kv) * 128;
                    k0 = __half2float(__ldg(k_swa + off + 0 * 32 + lane));
                    k1 = __half2float(__ldg(k_swa + off + 1 * 32 + lane));
                    k2 = __half2float(__ldg(k_swa + off + 2 * 32 + lane));
                    k3 = __half2float(__ldg(k_swa + off + 3 * 32 + lane));
                    v0 = __half2float(__ldg(v_swa + off + 0 * 32 + lane));
                    v1 = __half2float(__ldg(v_swa + off + 1 * 32 + lane));
                    v2 = __half2float(__ldg(v_swa + off + 2 * 32 + lane));
                    v3 = __half2float(__ldg(v_swa + off + 3 * 32 + lane));
                } else if (global_q8) {
                    const int pg = p >> KV_PAGE_SHIFT, in_pg = p & KV_PAGE_MASK;
                    const size_t off = (size_t(in_pg) * 2 + kv) * 128;
                    const size_t sc_b = (size_t(in_pg) * 2 + kv) * 4;
                    const float ks0 = __half2float(__ldg(&k_sc_pages[pg][sc_b + 0]));
                    const float ks1 = __half2float(__ldg(&k_sc_pages[pg][sc_b + 1]));
                    const float ks2 = __half2float(__ldg(&k_sc_pages[pg][sc_b + 2]));
                    const float ks3 = __half2float(__ldg(&k_sc_pages[pg][sc_b + 3]));
                    const float vs0 = __half2float(__ldg(&v_sc_pages[pg][sc_b + 0]));
                    const float vs1 = __half2float(__ldg(&v_sc_pages[pg][sc_b + 1]));
                    const float vs2 = __half2float(__ldg(&v_sc_pages[pg][sc_b + 2]));
                    const float vs3 = __half2float(__ldg(&v_sc_pages[pg][sc_b + 3]));
                    k0 = float(__ldg(&k_q8_pages[pg][off + 0 * 32 + lane])) * ks0;
                    k1 = float(__ldg(&k_q8_pages[pg][off + 1 * 32 + lane])) * ks1;
                    k2 = float(__ldg(&k_q8_pages[pg][off + 2 * 32 + lane])) * ks2;
                    k3 = float(__ldg(&k_q8_pages[pg][off + 3 * 32 + lane])) * ks3;
                    v0 = float(__ldg(&v_q8_pages[pg][off + 0 * 32 + lane])) * vs0;
                    v1 = float(__ldg(&v_q8_pages[pg][off + 1 * 32 + lane])) * vs1;
                    v2 = float(__ldg(&v_q8_pages[pg][off + 2 * 32 + lane])) * vs2;
                    v3 = float(__ldg(&v_q8_pages[pg][off + 3 * 32 + lane])) * vs3;
                } else {
                    const int pg = p >> KV_PAGE_SHIFT, in_pg = p & KV_PAGE_MASK;
                    const size_t off = (size_t(in_pg) * 2 + kv) * 128;
                    k0 = __half2float(__ldg(k_pages[pg] + off + 0 * 32 + lane));
                    k1 = __half2float(__ldg(k_pages[pg] + off + 1 * 32 + lane));
                    k2 = __half2float(__ldg(k_pages[pg] + off + 2 * 32 + lane));
                    k3 = __half2float(__ldg(k_pages[pg] + off + 3 * 32 + lane));
                    v0 = __half2float(__ldg(v_pages[pg] + off + 0 * 32 + lane));
                    v1 = __half2float(__ldg(v_pages[pg] + off + 1 * 32 + lane));
                    v2 = __half2float(__ldg(v_pages[pg] + off + 2 * 32 + lane));
                    v3 = __half2float(__ldg(v_pages[pg] + off + 3 * 32 + lane));
                }
                const float s0 = sum(q0[0] * k0 + q0[1] * k1 + q0[2] * k2 + q0[3] * k3);
                const float s1 = sum(q1[0] * k0 + q1[1] * k1 + q1[2] * k2 + q1[3] * k3);

                const float nm0 = fmaxf(mh[0], s0);
                const float e0 = expf(-fabsf(mh[0] - s0));
                const float a0 = (mh[0] >= s0) ? 1.f : e0;
                const float w0 = (s0 >= mh[0]) ? 1.f : e0;
                lh[0] = lh[0] * a0 + w0;
                o0[0] = fmaf(w0, v0, o0[0] * a0);
                o0[1] = fmaf(w0, v1, o0[1] * a0);
                o0[2] = fmaf(w0, v2, o0[2] * a0);
                o0[3] = fmaf(w0, v3, o0[3] * a0);
                mh[0] = nm0;

                const float nm1 = fmaxf(mh[1], s1);
                const float e1 = expf(-fabsf(mh[1] - s1));
                const float a1 = (mh[1] >= s1) ? 1.f : e1;
                const float w1 = (s1 >= mh[1]) ? 1.f : e1;
                lh[1] = lh[1] * a1 + w1;
                o1[0] = fmaf(w1, v0, o1[0] * a1);
                o1[1] = fmaf(w1, v1, o1[1] * a1);
                o1[2] = fmaf(w1, v2, o1[2] * a1);
                o1[3] = fmaf(w1, v3, o1[3] * a1);
                mh[1] = nm1;
            }
        }
        const size_t idx0 = (size_t(t) * 32 + kv * 16 + h_lo) * n_splits + sp;
        const size_t idx1 = (size_t(t) * 32 + kv * 16 + h_hi) * n_splits + sp;
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            split_out[idx0 * 128 + d * 32 + lane] = o0[d];
            split_out[idx1 * 128 + d * 32 + lane] = o1[d];
        }
        if (lane == 0) {
            split_m[idx0] = mh[0]; split_l[idx0] = lh[0];
            split_m[idx1] = mh[1]; split_l[idx1] = lh[1];
        }
        __syncwarp();
    }
#else
    (void)q; (void)k_swa; (void)v_swa; (void)k_pages; (void)v_pages;
    (void)k_q8_pages; (void)v_q8_pages; (void)k_sc_pages; (void)v_sc_pages;
    (void)split_out; (void)split_m; (void)split_l; (void)d_pos; (void)rows;
    (void)n_splits; (void)n_swa; (void)swa_ring; (void)global_q8; (void)kq_scale;
#endif
}
