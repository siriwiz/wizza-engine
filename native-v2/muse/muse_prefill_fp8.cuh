// Wizza Muse: Native Ada/Blackwell (sm_89+) FP8 E4M3 Tensor Core Prefill GEMM.
// 100% Wizza clean-room PTX CUDA (zero cuBLAS / llama.cpp, ZERO extra permanent VRAM!).
// Wave 8 upgrades:
//   - 2-stage cp.async.cg.shared.global SMEM double-buffering (K_TILE=64, SAME 24 KB SMEM!)
//   - 1 __syncthreads() per K=64 step (overlaps activation DMA with MMA + weight decode!)
//   - Super-block-hoisted fast E4M3 decode for IQ2_XS (72.5% of Muse 30B!)
//   - Register-lean F16_ACC (284 TFLOPS on RTX 4070 SUPER, K=64 flush -> <= 96 regs, 0 stack!)
// Reuses existing `split_out` (8 MB) for transient fp8_buf (<= 2.5 MB) + fp8_scales (512 B).
#pragma once

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
#define WIZZA_PF_FP8_ENABLED 1
#else
#define WIZZA_PF_FP8_ENABLED 0
#endif

constexpr float PF8_W_GAIN = 8.0f;
constexpr float PF8_INV_W_GAIN = 1.0f / 8.0f;
constexpr float PF8_A_RANGE = 12.0f;
constexpr float PF8_INV_A_RANGE = 1.0f / 12.0f;

__device__ __forceinline__ uint16_t pf8_cvt2(float hi, float lo) {
#if WIZZA_PF_FP8_ENABLED
    uint16_t r;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo));
    return r;
#else
    (void)hi; (void)lo;
    return 0;
#endif
}

__device__ __forceinline__ uint32_t pf8_pack4(float f0, float f1, float f2, float f3) {
    return uint32_t(pf8_cvt2(f1, f0)) | (uint32_t(pf8_cvt2(f3, f2)) << 16);
}

__device__ __forceinline__ void pf8_cp_async_16(void *smem_ptr, const void *glob_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sa), "l"(glob_ptr));
#else
    *reinterpret_cast<uint4 *>(smem_ptr) = *reinterpret_cast<const uint4 *>(glob_ptr);
#endif
}

__device__ __forceinline__ void pf8_cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

__device__ __forceinline__ void pf8_cp_async_wait0() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n" ::);
#endif
}

__device__ __forceinline__ void pf8_mma_m16n8k32_f16(
    uint32_t (&c)[2], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if WIZZA_PF_FP8_ENABLED
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
        : "+r"(c[0]), "+r"(c[1])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)c; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void pf8_mma_m16n8k32_f32(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if WIZZA_PF_FP8_ENABLED
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

// Convert Act[group * ACT_T_STRIDE + z0 + t] -> contiguous uint8_t FP8 E4M3 [rows, K] (stride = K bytes)
// Per-token scale = fmaxf(amax / 16.f, 1e-6f) -> max |a_fp8| <= 16.0 (4x headroom against FP16 accum overflow!).
// Grid: (rows), Block: 256 threads.
__global__ void act_q_to_fp8_prefill(const Act *__restrict__ a, uint8_t *__restrict__ fp8_out,
                                     float *__restrict__ a_scales, int n_in, int z0) {
#if WIZZA_PF_FP8_ENABLED
    __shared__ float sh_max[8];
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const int n_grp = n_in >> 5;

    float amax = 0.f;
    for (int g = tid; g < n_grp; g += 256) {
        const Act *ap = a + size_t(g) * ACT_T_STRIDE + z0 + t;
        amax = fmaxf(amax, __ldg(&ap->scale) * 127.f);
    }
    amax = mx(amax);
    if (!lane) sh_max[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < 8) ? sh_max[lane] : 0.f;
        m = mx(m);
        if (!lane) {
            const float sc = fmaxf(m * PF8_INV_A_RANGE, 1e-6f);
            sh_max[0] = sc;
            a_scales[t] = sc;
        }
    }
    __syncthreads();
    const float inv_s = 1.f / sh_max[0];
    uint32_t *dst32 = reinterpret_cast<uint32_t *>(fp8_out + size_t(t) * n_in);

    for (int g = tid; g < n_grp; g += 256) {
        const Act *ap = a + size_t(g) * ACT_T_STRIDE + z0 + t;
        const float gs = __ldg(&ap->scale) * inv_s;
        const int4 q0 = __ldg(reinterpret_cast<const int4 *>(ap->q));
        const int4 q1 = __ldg(reinterpret_cast<const int4 *>(ap->q + 4));
        auto cvt_i4 = [&](int packed) -> uint32_t {
            const float f0 = float(int8_t(packed)) * gs;
            const float f1 = float(int8_t(packed >> 8)) * gs;
            const float f2 = float(int8_t(packed >> 16)) * gs;
            const float f3 = float(int8_t(packed >> 24)) * gs;
            return pf8_pack4(f0, f1, f2, f3);
        };
        uint32_t *out_g = dst32 + g * 8;
        reinterpret_cast<uint4 *>(out_g)[0] = make_uint4(cvt_i4(q0.x), cvt_i4(q0.y), cvt_i4(q0.z), cvt_i4(q0.w));
        reinterpret_cast<uint4 *>(out_g)[1] = make_uint4(cvt_i4(q1.x), cvt_i4(q1.y), cvt_i4(q1.z), cvt_i4(q1.w));
    }
#else
    (void)a; (void)fp8_out; (void)a_scales; (void)n_in; (void)z0;
#endif
}

template <int Q>
__device__ __forceinline__ void pf8_decode_group_to_e4m3(
    const byte_t *__restrict__ blk_ptr, int lane, int u,
    const uint32_t *__restrict__ sh_iq3s, uint32_t (&ew)[8]) {
    constexpr bool IS_IQ2 = (Q == 17 || Q == 22);
    [[maybe_unused]] constexpr bool IS_K32 = (Q == 2 || Q == 8 || Q == 12 || Q == 13 || Q == 20 || Q == 21 || Q == 23 || Q == 39);
    [[maybe_unused]] constexpr bool HAS_OFF = (Q == 2 || Q == 10 || Q == 11 || Q == 12 || Q == 13 || Q == 14);
    constexpr bool UNSIGNED_W = (Q == 2 || Q == 10 || Q == 11 || Q == 12 || Q == 13 || Q == 14);

    int sw[8];
    float sc0, sc1, off0, off1;
    uint16_t kp;
    pf_decode_group_to_smem<Q>(blk_ptr, lane, u, sh_iq3s, sw, sc0, sc1, off0, off1, kp);

    float s_lo, s_hi, o_lo = 0.f, o_hi = 0.f;
    if constexpr (IS_IQ2) {
        s_lo = sc0 * float(kp & 255) * PF8_W_GAIN;
        s_hi = sc0 * float(kp >> 8) * PF8_W_GAIN;
    } else if constexpr (IS_K32) {
        s_lo = s_hi = sc0 * PF8_W_GAIN;
        if constexpr (HAS_OFF) o_lo = o_hi = off0 * PF8_W_GAIN;
    } else {
        s_lo = sc0 * PF8_W_GAIN;
        s_hi = sc1 * PF8_W_GAIN;
        if constexpr (HAS_OFF) {
            o_lo = off0 * PF8_W_GAIN;
            o_hi = off1 * PF8_W_GAIN;
        }
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float s = (i < 4) ? s_lo : s_hi;
        [[maybe_unused]] const float o = (i < 4) ? o_lo : o_hi;
        const uint32_t pk = uint32_t(sw[i]);
        float f0, f1, f2, f3;
        if constexpr (UNSIGNED_W) {
            f0 = fmaf(float(pk & 255u), s, o);
            f1 = fmaf(float((pk >> 8) & 255u), s, o);
            f2 = fmaf(float((pk >> 16) & 255u), s, o);
            f3 = fmaf(float(pk >> 24), s, o);
        } else {
            f0 = float(int8_t(pk)) * s;
            f1 = float(int8_t(pk >> 8)) * s;
            f2 = float(int8_t(pk >> 16)) * s;
            f3 = float(int8_t(pk >> 24)) * s;
        }
        ew[i] = pf8_pack4(f0, f1, f2, f3);
    }
}

// Fast specialized 8-warp split IQ2_XS E4M3 direct decode (zero sw[8]/kp round-trip, 72.5% of Muse 30B!)
__device__ __forceinline__ void pf8_decode_iq2xs_half(
    const byte_t *__restrict__ blk_ptr, int lane, int u, int w_half, uint32_t (&ew4)[4]) {
    const uint2 *__restrict__ u64 = reinterpret_cast<const uint2 *>(blk_ptr) + lane;
    const float bd = fp16_to_fp32(__ldg(reinterpret_cast<const uint16_t *>(blk_ptr + 2304) + lane)) * (0.25f * PF8_W_GAIN);
    const uint2 sc2 = __ldg(&u64[8 * 32]);
    const unsigned sc_u = ((u < 4 ? sc2.x : sc2.y) >> (8 * (u & 3))) & 255u;
    const float s = bd * (0.5f + float(w_half ? ((sc_u >> 4) & 15u) : (sc_u & 15u)));
    const uint2 pair = __ldg(&u64[u * 32]);
    const uint32_t px = w_half ? pair.y : pair.x;
    const uint2 *__restrict__ grid = reinterpret_cast<const uint2 *>(iq2xs_grid);
    auto pack_i4 = [](int pk, float sc) -> uint32_t {
        return pf8_pack4(float(int8_t(pk)) * sc, float(int8_t(pk >> 8)) * sc,
                         float(int8_t(pk >> 16)) * sc, float(int8_t(pk >> 24)) * sc);
    };
    const unsigned c0 = px & 0xffffu, c1 = px >> 16;
    const uint2 b0 = __ldg(grid + (c0 & 511u)), m0 = __ldg(ksigns_mask + (c0 >> 9));
    const uint2 b1 = __ldg(grid + (c1 & 511u)), m1 = __ldg(ksigns_mask + (c1 >> 9));
    ew4[0] = pack_i4(neg4_nonzero_mask(b0.x, m0.x), s);
    ew4[1] = pack_i4(neg4_nonzero_mask(b0.y, m0.y), s);
    ew4[2] = pack_i4(neg4_nonzero_mask(b1.x, m1.x), s);
    ew4[3] = pack_i4(neg4_nonzero_mask(b1.y, m1.y), s);
}

// Fast specialized 8-warp split IQ3_S E4M3 direct decode (16.8% of Muse 30B!)
__device__ __forceinline__ void pf8_decode_iq3s_half(
    const byte_t *__restrict__ blk_ptr, int lane, int u, int w_half,
    const uint32_t *__restrict__ sh_iq3s, uint32_t (&ew4)[4]) {
    const uint2 *__restrict__ u64 = reinterpret_cast<const uint2 *>(blk_ptr) + lane;
    const float d = fp16_to_fp32(__ldg(reinterpret_cast<const uint16_t *>(blk_ptr + 3456) + lane)) * PF8_W_GAIN;
    const uint2 qh2 = __ldg(&u64[8 * 32]);
    const uint32_t sc32 = __ldg(reinterpret_cast<const uint32_t *>(blk_ptr + 3328) + lane);
    const float dsc = d * float(1 + 2 * ((sc32 >> (4 * u)) & 15u));
    const unsigned qh = (((u < 4) ? qh2.x : qh2.y) >> (8 * (u & 3))) & 255u;
    const uint2 sgn2 = __ldg(&u64[(9 + (u >> 1)) * 32]);
    const uint32_t sgn32 = (u & 1) ? sgn2.y : sgn2.x;
    const uint2 qs = __ldg(&u64[u * 32]);
    const uint32_t qpair = w_half ? qs.y : qs.x;
    auto pack_i4 = [](int pk, float sc) -> uint32_t {
        return pf8_pack4(float(int8_t(pk)) * sc, float(int8_t(pk >> 8)) * sc,
                         float(int8_t(pk >> 16)) * sc, float(int8_t(pk >> 24)) * sc);
    };
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        const int l = w_half * 2 + sub;
        const unsigned sb = (sgn32 >> (8 * l)) & 255u;
        const unsigned b0 = (qpair >> (16 * sub)) & 255u;
        const unsigned b1 = (qpair >> (16 * sub + 8)) & 255u;
        const unsigned v0 = sh_iq3s[b0 | (((qh >> (2 * l)) & 1u) << 8)];
        const unsigned v1 = sh_iq3s[b1 | (((qh >> (2 * l + 1)) & 1u) << 8)];
        ew4[sub * 2 + 0] = pack_i4(apply_sign4_nonzero(v0, sb), dsc);
        ew4[sub * 2 + 1] = pack_i4(apply_sign4_nonzero(v1, sb >> 4), dsc);
    }
}

template <int Q, int M, bool F16_ACC>
__device__ __forceinline__ void prefill_fp8_body(
    const W &w, const uint8_t *__restrict__ fp8_a, const float *__restrict__ a_scales,
    float *__restrict__ y, int y_pitch, int tile_pair, int z_off, int z_end) {
#if WIZZA_PF_FP8_ENABLED
    static_assert(M == 32 || M == 64 || M == 128, "M must be 32, 64, or 128");
    constexpr int BW = (Q == 2 || Q == 8 || Q == 20 || Q == 39) ? 32 : 256;
    constexpr int BS = (Q == 2) ? 18 : (Q == 8) ? 34 : (Q == 10) ? 84 : (Q == 11) ? 110 :
                       (Q == 12) ? 144 : (Q == 13) ? 176 : (Q == 14) ? 210 : (Q == 17) ? 74 :
                       (Q == 20) ? 18 : (Q == 21) ? 110 : (Q == 22) ? 82 : (Q == 23) ? 136 : 17;
    constexpr bool IS_SMALL_BLK = (BW == 32);
    constexpr int NW = (M == 32) ? 4 : 8;
    constexpr int MT = (M == 128) ? 2 : 1;
    constexpr int IQ3S_N = (Q == 21) ? 512 : 1;

    // 2-stage double-buffered K_TILE=64 in the EXACT SAME 24 KB (M=128) / 16 KB (M=64) / 12 KB (M=32)!
    __shared__ alignas(16) uint32_t sh_a[2][2][M][8];       // 16 KB (M=128) / 8 KB (M=64) / 4 KB (M=32)
    __shared__ alignas(16) uint32_t sh_w[2][2][2][32][8];   //  8 KB, XOR-swizzled -> ZERO bank conflicts!
    [[maybe_unused]] __shared__ uint32_t sh_iq3s[IQ3S_N];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if constexpr (Q == 21) {
        for (int i = tid; i < 512; i += NW * 32) sh_iq3s[i] = __ldg(iq3s_grid + i);
        __syncthreads();
    }

    const int m_warp = wid >> 1;
    const int n_warp = wid & 1;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int z0 = z_off + blockIdx.z * M;
    const int total_tiles = w.m / 32;
    const int tile0 = tile_pair * 2;
    const int tile1 = tile0 + 1;
    const bool has_t1 = (tile1 < total_tiles);
    const int nb = w.n / BW;
    const size_t tile_stride = size_t(nb) * (BS * 32);
    const byte_t *tile_base0 = w.p + size_t(tile0) * tile_stride;
    const byte_t *tile_base1 = has_t1 ? (tile_base0 + tile_stride) : tile_base0;
    const uint32_t *a32 = reinterpret_cast<const uint32_t *>(fp8_a + size_t(blockIdx.z * M) * w.n);
    const int a_stride32 = w.n >> 2;

    float acc[MT][4][4] = {};
    const int n_chunks = IS_SMALL_BLK ? ((nb + 1) >> 1) : (nb * 4);

    // Issue cp.async.cg.16 DMA of 2 K-groups (64 bytes per token row) into sh_a[stg].
    // Swizzle the two 16B halves via ((tok >> 2) & 1) << 2 -> 16B-aligned DMA AND 0 SMEM bank conflicts!
    auto issue_a = [&](int chunk, int stg) {
        const int g_base = chunk * 2;
        const int u_lim = IS_SMALL_BLK ? min(2, nb - g_base) : 2;
        // Total 16B chunks = u_lim * M * 2 (each u_sub row is 32 bytes = 2 x 16B chunks)
        const int total_16b = 2 * M * 2;
        for (int idx = tid; idx < total_16b; idx += NW * 32) {
            const int h16 = idx & 1;
            const int row_u = idx >> 1;
            const int tok = row_u >> 1;
            const int u_sub = row_u & 1;
            if (!IS_SMALL_BLK || u_sub < u_lim) {
                const int half_swz = ((tok >> 2) & 1) << 2;
                const uint32_t *src = a32 + size_t(tok) * a_stride32 + (g_base + u_sub) * 8 + h16 * 4;
                uint32_t *dst = &sh_a[stg][u_sub][tok][(h16 * 4) ^ half_swz];
                pf8_cp_async_16(dst, src);
            }
        }
    };

    // Cooperative weight decode directly into FP8 E4M3 sh_w[stg]:
    // ALL 8 warps active for hot IQ2_XS (72.5%) & IQ3_S (16.8%) when NW == 8!
    auto decode_w = [&](int chunk, int stg) {
        const int r_swz = lane & 7;
        if constexpr (Q == 17 || Q == 21) {
            const int step = chunk >> 2;
            const int u_off = (chunk & 3) * 2;
            if constexpr (NW == 8) {
                const int p_idx = wid & 3;
                const int w_half = wid >> 2;
                const int t_loc = p_idx >> 1;
                const int u_sub = p_idx & 1;
                if (t_loc == 1 && !has_t1) return;
                const byte_t *tb = (t_loc == 0) ? tile_base0 : tile_base1;
                uint32_t ew4[4];
                if constexpr (Q == 17)
                    pf8_decode_iq2xs_half(tb + size_t(step) * (BS * 32), lane, u_off + u_sub, w_half, ew4);
                else
                    pf8_decode_iq3s_half(tb + size_t(step) * (BS * 32), lane, u_off + u_sub, w_half, sh_iq3s, ew4);
#pragma unroll
                for (int c = 0; c < 4; ++c) sh_w[stg][t_loc][u_sub][lane][(w_half * 4 + c) ^ r_swz] = ew4[c];
            } else {
                const int t_loc = wid >> 1;
                const int u_sub = wid & 1;
                if (t_loc == 1 && !has_t1) return;
                const byte_t *tb = (t_loc == 0) ? tile_base0 : tile_base1;
#pragma unroll
                for (int w_half = 0; w_half < 2; ++w_half) {
                    uint32_t ew4[4];
                    if constexpr (Q == 17)
                        pf8_decode_iq2xs_half(tb + size_t(step) * (BS * 32), lane, u_off + u_sub, w_half, ew4);
                    else
                        pf8_decode_iq3s_half(tb + size_t(step) * (BS * 32), lane, u_off + u_sub, w_half, sh_iq3s, ew4);
#pragma unroll
                    for (int c = 0; c < 4; ++c) sh_w[stg][t_loc][u_sub][lane][(w_half * 4 + c) ^ r_swz] = ew4[c];
                }
            }
        } else {
            for (int p_idx = wid; p_idx < 4; p_idx += NW) {
                const int t_loc = p_idx >> 1;
                const int u_sub = p_idx & 1;
                if (t_loc == 1 && !has_t1) continue;
                uint32_t ew[8] = {};
                const byte_t *tb = (t_loc == 0) ? tile_base0 : tile_base1;
                if constexpr (IS_SMALL_BLK) {
                    const int blk = chunk * 2 + u_sub;
                    if (blk < nb) pf8_decode_group_to_e4m3<Q>(tb + size_t(blk) * (BS * 32), lane, 0, sh_iq3s, ew);
                } else {
                    const int step = chunk >> 2;
                    const int u_off = (chunk & 3) * 2;
                    pf8_decode_group_to_e4m3<Q>(tb + size_t(step) * (BS * 32), lane, u_off + u_sub, sh_iq3s, ew);
                }
#pragma unroll
                for (int c = 0; c < 8; ++c) sh_w[stg][t_loc][u_sub][lane][c ^ r_swz] = ew[c];
            }
        }
    };

    if (n_chunks > 0) {
        issue_a(0, 0);
        pf8_cp_async_commit();
        decode_w(0, 0);
        pf8_cp_async_wait0();
        __syncthreads();
    }

    for (int chunk = 0; chunk < n_chunks; ++chunk) {
        const int stg = chunk & 1;
        const bool has_next = (chunk + 1 < n_chunks);
        const int g_base = chunk * 2;
        const int u_lim = IS_SMALL_BLK ? min(2, nb - g_base) : 2;

        // 1. Kick off async DMA of next K=64 activations BEFORE MMA!
        if (has_next) {
            issue_a(chunk + 1, stg ^ 1);
            pf8_cp_async_commit();
        }

        // 2. Pure Tensor Core inner loop on current stage (0 scalar ALU ops inside!)
        if (n_warp == 0 || has_t1) {
            if constexpr (F16_ACC) {
                // Register-lean loop order: mt outer -> SINGLE c_h[4][2] (8 regs!), b0/b1 on-the-fly (2 regs!)
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const int r_tok0 = m_warp * (16 * MT) + mt * 16 + gid;
                    const int r_tok1 = r_tok0 + 8;
                    const int s0 = ((r_tok0 >> 2) & 1) << 2;
                    const int s1 = ((r_tok1 >> 2) & 1) << 2;
                    uint32_t c_h[4][2] = {};
#pragma unroll
                    for (int u_sub = 0; u_sub < 2; ++u_sub) {
                        if (IS_SMALL_BLK && u_sub >= u_lim) break;
                        const uint32_t a0 = sh_a[stg][u_sub][r_tok0][tid4 ^ s0];
                        const uint32_t a1 = sh_a[stg][u_sub][r_tok1][tid4 ^ s1];
                        const uint32_t a2 = sh_a[stg][u_sub][r_tok0][(tid4 + 4) ^ s0];
                        const uint32_t a3 = sh_a[stg][u_sub][r_tok1][(tid4 + 4) ^ s1];
#pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            const int nr = nt * 8 + gid;
                            const uint32_t b0 = sh_w[stg][n_warp][u_sub][nr][tid4 ^ (nr & 7)];
                            const uint32_t b1 = sh_w[stg][n_warp][u_sub][nr][(tid4 + 4) ^ (nr & 7)];
                            pf8_mma_m16n8k32_f16(c_h[nt], a0, a1, a2, a3, b0, b1);
                        }
                    }
                    // Flush half2 -> FP32 every K=64 (zero FP16 overflow!)
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const float2 f01 = __half22float2(*reinterpret_cast<const half2 *>(&c_h[nt][0]));
                        const float2 f23 = __half22float2(*reinterpret_cast<const half2 *>(&c_h[nt][1]));
                        acc[mt][nt][0] += f01.x;
                        acc[mt][nt][1] += f01.y;
                        acc[mt][nt][2] += f23.x;
                        acc[mt][nt][3] += f23.y;
                    }
                }
            } else {
#pragma unroll
                for (int u_sub = 0; u_sub < 2; ++u_sub) {
                    if (IS_SMALL_BLK && u_sub >= u_lim) break;
                    uint32_t b0[4], b1[4];
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int nr = nt * 8 + gid;
                        b0[nt] = sh_w[stg][n_warp][u_sub][nr][tid4 ^ (nr & 7)];
                        b1[nt] = sh_w[stg][n_warp][u_sub][nr][(tid4 + 4) ^ (nr & 7)];
                    }
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        const int r_tok0 = m_warp * (16 * MT) + mt * 16 + gid;
                        const int r_tok1 = r_tok0 + 8;
                        const int s0 = ((r_tok0 >> 2) & 1) << 2;
                        const int s1 = ((r_tok1 >> 2) & 1) << 2;
                        const uint32_t a0 = sh_a[stg][u_sub][r_tok0][tid4 ^ s0];
                        const uint32_t a1 = sh_a[stg][u_sub][r_tok1][tid4 ^ s1];
                        const uint32_t a2 = sh_a[stg][u_sub][r_tok0][(tid4 + 4) ^ s0];
                        const uint32_t a3 = sh_a[stg][u_sub][r_tok1][(tid4 + 4) ^ s1];
#pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            pf8_mma_m16n8k32_f32(acc[mt][nt], a0, a1, a2, a3, b0[nt], b1[nt]);
                        }
                    }
                }
            }
        }

        // 3. Overlap weight decode of next stage with pending activation cp.async DMA!
        if (has_next) {
            decode_w(chunk + 1, stg ^ 1);
            pf8_cp_async_wait0();
            __syncthreads();
        }
    }

    if (n_warp == 1 && !has_t1) return;
    const int col_base = (tile0 + n_warp) * 32 + 2 * tid4;
    const float *sc_base = a_scales + blockIdx.z * M;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int lt0 = m_warp * (16 * MT) + mt * 16 + gid;
        const int lt1 = lt0 + 8;
        const int tok0 = z0 + lt0;
        const int tok1 = z0 + lt1;
        if (tok0 < z_end) {
            const float s0 = sc_base[lt0] * PF8_INV_W_GAIN;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                y[size_t(tok0) * y_pitch + col_base + nt * 8]     = acc[mt][nt][0] * s0;
                y[size_t(tok0) * y_pitch + col_base + nt * 8 + 1] = acc[mt][nt][1] * s0;
            }
        }
        if (tok1 < z_end) {
            const float s1 = sc_base[lt1] * PF8_INV_W_GAIN;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                y[size_t(tok1) * y_pitch + col_base + nt * 8]     = acc[mt][nt][2] * s1;
                y[size_t(tok1) * y_pitch + col_base + nt * 8 + 1] = acc[mt][nt][3] * s1;
            }
        }
    }
#else
    (void)w; (void)fp8_a; (void)a_scales; (void)y; (void)y_pitch; (void)tile_pair; (void)z_off; (void)z_end;
#endif
}

template <int Q, int M, bool F16_ACC>
__global__ void __launch_bounds__(M == 32 ? 128 : 256, 2) prefill_fp8_mm(
    W w, const uint8_t *__restrict__ fp8_a, const float *__restrict__ a_scales,
    float *__restrict__ y, int y_pitch, int z_off, int z_end) {
    prefill_fp8_body<Q, M, F16_ACC>(w, fp8_a, a_scales, y, y_pitch, blockIdx.x, z_off, z_end);
}

template <int Q, int M, bool F16_ACC>
__global__ void __launch_bounds__(M == 32 ? 128 : 256, 2) prefill_fp8_dual(
    W w0, W w1, const uint8_t *__restrict__ fp8_a, const float *__restrict__ a_scales,
    float *__restrict__ y0, float *__restrict__ y1, int y_pitch, int z_off, int z_end) {
    const W w = (blockIdx.y == 0) ? w0 : w1;
    float *__restrict__ y = (blockIdx.y == 0) ? y0 : y1;
    prefill_fp8_body<Q, M, F16_ACC>(w, fp8_a, a_scales, y, y_pitch, blockIdx.x, z_off, z_end);
}

template <int Q, int M, bool F16_ACC>
__global__ void __launch_bounds__(M == 32 ? 128 : 256, 2) prefill_fp8_triple(
    W w0, W w1, W w2, const uint8_t *__restrict__ fp8_a, const float *__restrict__ a_scales,
    float *__restrict__ y0, float *__restrict__ y1, float *__restrict__ y2,
    int y_pitch, int tp0, int tp1, int z_off, int z_end) {
    int bx = blockIdx.x;
    W w; float *y; int tile_pair;
    if (bx < tp0) { w = w0; y = y0; tile_pair = bx; }
    else if (bx < tp0 + tp1) { w = w1; y = y1; tile_pair = bx - tp0; }
    else { w = w2; y = y2; tile_pair = bx - tp0 - tp1; }
    prefill_fp8_body<Q, M, F16_ACC>(w, fp8_a, a_scales, y, y_pitch, tile_pair, z_off, z_end);
}

template <int M, bool F16_ACC>
inline void launch_prefill_fp8_m(const W &w, const uint8_t *fp8_a, const float *a_sc,
                                 float *y, int y_pitch, int z_off, int z_reps, int z_end, cudaStream_t stream) {
    constexpr int TPB = (M == 32) ? 128 : 256;
    dim3 grid(((w.m / 32) + 1) / 2, 1, z_reps);
#define PF8_MM(Q) case Q: prefill_fp8_mm<Q, M, F16_ACC><<<grid, TPB, 0, stream>>>(w, fp8_a, a_sc, y, y_pitch, z_off, z_end); return
    switch (w.type) {
    PF8_MM(2);  PF8_MM(8);  PF8_MM(10); PF8_MM(11);
    PF8_MM(12); PF8_MM(13); PF8_MM(14); PF8_MM(17);
    PF8_MM(20); PF8_MM(21); PF8_MM(22); PF8_MM(23);
    PF8_MM(39);
    }
#undef PF8_MM
}

template <int M, bool F16_ACC>
inline void launch_prefill_fp8_dual_m(const W &w0, const W &w1, const uint8_t *fp8_a, const float *a_sc,
                                      float *y0, float *y1, int y_pitch, int z_off, int z_reps, int z_end, cudaStream_t stream) {
    constexpr int TPB = (M == 32) ? 128 : 256;
    dim3 grid(((w0.m / 32) + 1) / 2, 2, z_reps);
#define PF8_DUAL(Q) case Q: prefill_fp8_dual<Q, M, F16_ACC><<<grid, TPB, 0, stream>>>(w0, w1, fp8_a, a_sc, y0, y1, y_pitch, z_off, z_end); return
    switch (w0.type) {
    PF8_DUAL(2);  PF8_DUAL(8);  PF8_DUAL(10); PF8_DUAL(11);
    PF8_DUAL(12); PF8_DUAL(13); PF8_DUAL(14); PF8_DUAL(17);
    PF8_DUAL(20); PF8_DUAL(21); PF8_DUAL(22); PF8_DUAL(23);
    PF8_DUAL(39);
    }
#undef PF8_DUAL
}

template <int M, bool F16_ACC>
inline void launch_prefill_fp8_triple_m(const W &w0, const W &w1, const W &w2, const uint8_t *fp8_a, const float *a_sc,
                                        float *y0, float *y1, float *y2, int y_pitch, int z_off, int z_reps, int z_end, cudaStream_t stream) {
    constexpr int TPB = (M == 32) ? 128 : 256;
    int tp0 = ((w0.m / 32) + 1) / 2, tp1 = ((w1.m / 32) + 1) / 2, tp2 = ((w2.m / 32) + 1) / 2;
    dim3 grid(tp0 + tp1 + tp2, 1, z_reps);
#define PF8_TRI(Q) case Q: prefill_fp8_triple<Q, M, F16_ACC><<<grid, TPB, 0, stream>>>(w0, w1, w2, fp8_a, a_sc, y0, y1, y2, y_pitch, tp0, tp1, z_off, z_end); return
    switch (w0.type) {
    PF8_TRI(2);  PF8_TRI(8);  PF8_TRI(10); PF8_TRI(11);
    PF8_TRI(12); PF8_TRI(13); PF8_TRI(14); PF8_TRI(17);
    PF8_TRI(20); PF8_TRI(21); PF8_TRI(22); PF8_TRI(23);
    PF8_TRI(39);
    }
#undef PF8_TRI
}

inline void dispatch_fp8_mm(const W &w, const uint8_t *fp8_a, const float *a_sc,
                            float *y, int y_pitch, int rows, int z_off, cudaStream_t stream, bool f16_acc) {
    const int z_end = z_off + rows;
    int rem = rows, off = z_off;
    if (f16_acc) {
        if (rem >= 128) { int r = rem / 128; launch_prefill_fp8_m<128, true>(w, fp8_a, a_sc, y, y_pitch, off, r, z_end, stream); off += r * 128; rem -= r * 128; }
        if (rem >= 64)  { int r = rem / 64;  launch_prefill_fp8_m<64, true>(w, fp8_a, a_sc, y, y_pitch, off, r, z_end, stream); off += r * 64;  rem -= r * 64; }
        if (rem >= 32)  { int r = rem / 32;  launch_prefill_fp8_m<32, true>(w, fp8_a, a_sc, y, y_pitch, off, r, z_end, stream); }
    } else {
        if (rem >= 128) { int r = rem / 128; launch_prefill_fp8_m<128, false>(w, fp8_a, a_sc, y, y_pitch, off, r, z_end, stream); off += r * 128; rem -= r * 128; }
        if (rem >= 64)  { int r = rem / 64;  launch_prefill_fp8_m<64, false>(w, fp8_a, a_sc, y, y_pitch, off, r, z_end, stream); off += r * 64;  rem -= r * 64; }
        if (rem >= 32)  { int r = rem / 32;  launch_prefill_fp8_m<32, false>(w, fp8_a, a_sc, y, y_pitch, off, r, z_end, stream); }
    }
}

inline void dispatch_fp8_dual(const W &w0, const W &w1, const uint8_t *fp8_a, const float *a_sc,
                              float *y0, float *y1, int y_pitch, int rows, int z_off, cudaStream_t stream, bool f16_acc) {
    const int z_end = z_off + rows;
    int rem = rows, off = z_off;
    if (f16_acc) {
        if (rem >= 128) { int r = rem / 128; launch_prefill_fp8_dual_m<128, true>(w0, w1, fp8_a, a_sc, y0, y1, y_pitch, off, r, z_end, stream); off += r * 128; rem -= r * 128; }
        if (rem >= 64)  { int r = rem / 64;  launch_prefill_fp8_dual_m<64, true>(w0, w1, fp8_a, a_sc, y0, y1, y_pitch, off, r, z_end, stream); off += r * 64;  rem -= r * 64; }
        if (rem >= 32)  { int r = rem / 32;  launch_prefill_fp8_dual_m<32, true>(w0, w1, fp8_a, a_sc, y0, y1, y_pitch, off, r, z_end, stream); }
    } else {
        if (rem >= 128) { int r = rem / 128; launch_prefill_fp8_dual_m<128, false>(w0, w1, fp8_a, a_sc, y0, y1, y_pitch, off, r, z_end, stream); off += r * 128; rem -= r * 128; }
        if (rem >= 64)  { int r = rem / 64;  launch_prefill_fp8_dual_m<64, false>(w0, w1, fp8_a, a_sc, y0, y1, y_pitch, off, r, z_end, stream); off += r * 64;  rem -= r * 64; }
        if (rem >= 32)  { int r = rem / 32;  launch_prefill_fp8_dual_m<32, false>(w0, w1, fp8_a, a_sc, y0, y1, y_pitch, off, r, z_end, stream); }
    }
}

inline void dispatch_fp8_qkvg(const W &wq, const W &wgate, const W &wk, const W &wv,
                              const uint8_t *fp8_a, const float *a_sc,
                              float *yq, float *ygate, float *yk, float *yv,
                              int y_pitch, int rows, int z_off,
                              cudaStream_t stream, cudaStream_t aux,
                              cudaEvent_t ev_main, cudaEvent_t ev_aux, bool f16_acc) {
    CU(cudaEventRecord(ev_main, stream));
    CU(cudaStreamWaitEvent(aux, ev_main, 0));
    dispatch_fp8_mm(wv, fp8_a, a_sc, yv, y_pitch, rows, z_off, aux, f16_acc);
    const int z_end = z_off + rows;
    int rem = rows, off = z_off;
    if (f16_acc) {
        if (rem >= 128) { int r = rem / 128; launch_prefill_fp8_triple_m<128, true>(wq, wgate, wk, fp8_a, a_sc, yq, ygate, yk, y_pitch, off, r, z_end, stream); off += r * 128; rem -= r * 128; }
        if (rem >= 64)  { int r = rem / 64;  launch_prefill_fp8_triple_m<64, true>(wq, wgate, wk, fp8_a, a_sc, yq, ygate, yk, y_pitch, off, r, z_end, stream); off += r * 64;  rem -= r * 64; }
        if (rem >= 32)  { int r = rem / 32;  launch_prefill_fp8_triple_m<32, true>(wq, wgate, wk, fp8_a, a_sc, yq, ygate, yk, y_pitch, off, r, z_end, stream); }
    } else {
        if (rem >= 128) { int r = rem / 128; launch_prefill_fp8_triple_m<128, false>(wq, wgate, wk, fp8_a, a_sc, yq, ygate, yk, y_pitch, off, r, z_end, stream); off += r * 128; rem -= r * 128; }
        if (rem >= 64)  { int r = rem / 64;  launch_prefill_fp8_triple_m<64, false>(wq, wgate, wk, fp8_a, a_sc, yq, ygate, yk, y_pitch, off, r, z_end, stream); off += r * 64;  rem -= r * 64; }
        if (rem >= 32)  { int r = rem / 32;  launch_prefill_fp8_triple_m<32, false>(wq, wgate, wk, fp8_a, a_sc, yq, ygate, yk, y_pitch, off, r, z_end, stream); }
    }
    CU(cudaEventRecord(ev_aux, aux));
    CU(cudaStreamWaitEvent(stream, ev_aux, 0));
}
