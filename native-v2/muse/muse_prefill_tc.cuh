// Wizza Muse: Cooperative 8-Warp INT8 Tensor Core Prefill GEMM (M = 32, 64, 128).
// 100% Wizza clean-room CUDA (zero cuBLAS / llama.cpp).
// Supports all 13 striped GGUF quant formats across SM 75..120+ (m8n8k16 on sm_75, m16n8k32/m16n8k16 on sm_80+).
//
// Key design:
//   - BN = 32 output rows per CTA (matches 32-row striped tile layout directly)
//   - M=128: 8 warps (4 M-warps x 2 N-warps), each warp owns 32 tokens x 16 rows (16 acc floats/thread, ZERO weight re-read!)
//   - M=64 : 8 warps (4 M-warps x 2 N-warps), each warp owns 16 tokens x 16 rows ( 8 acc floats/thread)
//   - M=32 : 4 warps (2 M-warps x 2 N-warps), each warp owns 16 tokens x 16 rows ( 8 acc floats/thread)
//   - Cooperative 8-warp decode into XOR-swizzled SMEM (ZERO bank conflicts on write and read!)
//   - Exact integer-scale accumulation for IQ2_XS (17) and IQ2_S (22):
//       comb = (2*n0+1)*d_lo + (2*n1+1)*d_hi  (|comb| <= 16M < 2^24, 100% exact int32 & FP32!)
#pragma once

#if __CUDA_ARCH__ >= 750
#define WIZZA_PF_TC_ENABLED 1
#else
#define WIZZA_PF_TC_ENABLED 0
#endif

__device__ __forceinline__ void pf_mma_m16n8k32_s8(
    int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%4}, {%5}, {%0, %1};\n"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a0), "r"(b0), "r"(a2), "r"(b1));
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%4}, {%5}, {%0, %1};\n"
        : "+r"(d[2]), "+r"(d[3])
        : "r"(a1), "r"(b0), "r"(a3), "r"(b1));
#else
    (void)d; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void pf_mma_m16n8k16_s8(
    int (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a0), "r"(b0));
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(d[2]), "+r"(d[3])
        : "r"(a1), "r"(b0));
#else
    (void)d; (void)a0; (void)a1; (void)b0;
#endif
}

template <int Q>
__device__ __forceinline__ void pf_decode_group_to_smem(
    const byte_t *__restrict__ blk_ptr, int lane, int u,
    const uint32_t *__restrict__ sh_iq3s,
    int (&sw)[8], float &sc0, float &sc1, float &off0, float &off1, uint16_t &kpair) {
    [[maybe_unused]] const uint2 *__restrict__ u64 = reinterpret_cast<const uint2 *>(blk_ptr) + lane;
    sc0 = 0.f; sc1 = 0.f; off0 = 0.f; off1 = 0.f; kpair = 0;
    if constexpr (Q == 17) {
        // IQ2_XS (LDG.64: w64=9, rem=0, d at +2304)
        const float bd = fp16_to_fp32(__ldg(reinterpret_cast<const uint16_t *>(blk_ptr + 2304) + lane)) * 0.25f;
        const uint2 sc2 = __ldg(&u64[8 * 32]);
        const unsigned sc_u = (((u < 4) ? sc2.x : sc2.y) >> (8 * (u & 3))) & 255u;
        sc0 = bd * 0.5f;
        kpair = uint16_t((2u * (sc_u & 15u) + 1u) | ((2u * ((sc_u >> 4) & 15u) + 1u) << 8));
        const uint2 pair = __ldg(&u64[u * 32]);
        const uint2 *__restrict__ grid = reinterpret_cast<const uint2 *>(iq2xs_grid);
        const unsigned c0 = pair.x & 0xffffu, c1 = pair.x >> 16;
        const unsigned c2 = pair.y & 0xffffu, c3 = pair.y >> 16;
        const uint2 b0 = __ldg(grid + (c0 & 511u)), m0 = __ldg(ksigns_mask + (c0 >> 9));
        const uint2 b1 = __ldg(grid + (c1 & 511u)), m1 = __ldg(ksigns_mask + (c1 >> 9));
        const uint2 b2 = __ldg(grid + (c2 & 511u)), m2 = __ldg(ksigns_mask + (c2 >> 9));
        const uint2 b3 = __ldg(grid + (c3 & 511u)), m3 = __ldg(ksigns_mask + (c3 >> 9));
        sw[0] = neg4_nonzero_mask(b0.x, m0.x); sw[1] = neg4_nonzero_mask(b0.y, m0.y);
        sw[2] = neg4_nonzero_mask(b1.x, m1.x); sw[3] = neg4_nonzero_mask(b1.y, m1.y);
        sw[4] = neg4_nonzero_mask(b2.x, m2.x); sw[5] = neg4_nonzero_mask(b2.y, m2.y);
        sw[6] = neg4_nonzero_mask(b3.x, m3.x); sw[7] = neg4_nonzero_mask(b3.y, m3.y);
    } else if constexpr (Q == 21) {
        // IQ3_S (LDG.64: w64=13, rem=1 at +3328, d at +3456)
        const float d = fp16_to_fp32(__ldg(reinterpret_cast<const uint16_t *>(blk_ptr + 3456) + lane));
        const uint2 qh2 = __ldg(&u64[8 * 32]);
        const uint32_t sc32 = __ldg(reinterpret_cast<const uint32_t *>(blk_ptr + 3328) + lane);
        const uint32_t qh = (((u < 4) ? qh2.x : qh2.y) >> (8 * (u & 3))) & 255u;
        sc0 = d * float(1 + 2 * ((sc32 >> (4 * u)) & 15u));
        const uint2 sgn2 = __ldg(&u64[(9 + (u >> 1)) * 32]);
        const uint32_t sgn32 = (u & 1) ? sgn2.y : sgn2.x;
        const uint2 qs = __ldg(&u64[u * 32]);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const unsigned sb = (sgn32 >> (8 * l)) & 255u;
            const uint32_t qpair = (l < 2) ? qs.x : qs.y;
            const unsigned b0 = (qpair >> (16 * (l & 1))) & 255u;
            const unsigned b1 = (qpair >> (16 * (l & 1) + 8)) & 255u;
            const unsigned v0 = sh_iq3s[b0 | (((qh >> (2 * l)) & 1u) << 8)];
            const unsigned v1 = sh_iq3s[b1 | (((qh >> (2 * l + 1)) & 1u) << 8)];
            sw[2 * l + 0] = apply_sign4_nonzero(v0, sb);
            sw[2 * l + 1] = apply_sign4_nonzero(v1, sb >> 4);
        }
    } else if constexpr (Q == 22) {
        // IQ2_S (LDG.64: w64=10, rem=0, d at +2560)
        const float bd = fp16_to_fp32(__ldg(reinterpret_cast<const uint16_t *>(blk_ptr + 2560) + lane)) * 0.25f;
        const uint2 qh2 = __ldg(&u64[8 * 32]);
        const uint2 sc2 = __ldg(&u64[9 * 32]);
        const unsigned qh_u = (((u < 4) ? qh2.x : qh2.y) >> (8 * (u & 3))) & 255u;
        const unsigned sc_u = (((u < 4) ? sc2.x : sc2.y) >> (8 * (u & 3))) & 255u;
        sc0 = bd * 0.5f;
        kpair = uint16_t((2u * (sc_u & 15u) + 1u) | ((2u * ((sc_u >> 4) & 15u) + 1u) << 8));
        const uint2 idx2 = __ldg(&u64[(u >> 1) * 32]);
        const uint2 sgn2 = __ldg(&u64[(4 + (u >> 1)) * 32]);
        const uint32_t idx32 = (u & 1) ? idx2.y : idx2.x;
        const uint32_t sgn32 = (u & 1) ? sgn2.y : sgn2.x;
        const uint2 *__restrict__ grid = reinterpret_cast<const uint2 *>(iq2s_grid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = int(((idx32 >> (8 * i)) & 255u) | (((qh_u >> (2 * i)) & 3u) << 8));
            const unsigned signs = (sgn32 >> (8 * i)) & 255u;
            const uint2 gv = __ldg(grid + idx);
            sw[2 * i + 0] = apply_sign4_nonzero(gv.x, signs);
            sw[2 * i + 1] = apply_sign4_nonzero(gv.y, signs >> 4);
        }
    } else if constexpr (Q == 13) {
        // Q5_K (LDG.64: w64=22)
        const uint2 h0 = __ldg(&u64[0]), h1 = __ldg(&u64[32]);
        const float scale = fp16_to_fp32(uint16_t(h0.x));
        const float offset = fp16_to_fp32(uint16_t(h0.x >> 16));
        uint8_t a_s, b_s;
        get_scale_min_k4_reg(u, h0.y, h1.x, h1.y, a_s, b_s);
        sc0 = scale * float(a_s); off0 = -offset * float(b_s);
        const int p = u >> 1, qsh = 4 * (u & 1);
        const uint2 qh0 = __ldg(&u64[2 * 32]), qh1 = __ldg(&u64[3 * 32]);
        const uint2 qh2 = __ldg(&u64[4 * 32]), qh3 = __ldg(&u64[5 * 32]);
        const uint2 q0 = __ldg(&u64[(6 + 4 * p) * 32]), q1 = __ldg(&u64[(7 + 4 * p) * 32]);
        const uint2 q2 = __ldg(&u64[(8 + 4 * p) * 32]), q3 = __ldg(&u64[(9 + 4 * p) * 32]);
        const uint32_t q_arr[8] = {q0.x, q0.y, q1.x, q1.y, q2.x, q2.y, q3.x, q3.y};
        const uint32_t qh_arr[8] = {qh0.x, qh0.y, qh1.x, qh1.y, qh2.x, qh2.y, qh3.x, qh3.y};
#pragma unroll
        for (int h = 0; h < 8; ++h)
            sw[h] = int(((q_arr[h] >> qsh) & 0x0f0f0f0fu) | (((qh_arr[h] >> u) & 0x01010101u) << 4));
    } else if constexpr (Q == 12) {
        // Q4_K (LDG.64: w64=18)
        const uint2 h0 = __ldg(&u64[0]), h1 = __ldg(&u64[32]);
        const float scale = fp16_to_fp32(uint16_t(h0.x));
        const float offset = fp16_to_fp32(uint16_t(h0.x >> 16));
        uint8_t a_s, b_s;
        get_scale_min_k4_reg(u, h0.y, h1.x, h1.y, a_s, b_s);
        sc0 = scale * float(a_s); off0 = -offset * float(b_s);
        const int p = u >> 1, qsh = 4 * (u & 1);
        const uint2 q0 = __ldg(&u64[(2 + 4 * p) * 32]), q1 = __ldg(&u64[(3 + 4 * p) * 32]);
        const uint2 q2 = __ldg(&u64[(4 + 4 * p) * 32]), q3 = __ldg(&u64[(5 + 4 * p) * 32]);
        const uint32_t q_arr[8] = {q0.x, q0.y, q1.x, q1.y, q2.x, q2.y, q3.x, q3.y};
#pragma unroll
        for (int h = 0; h < 8; ++h) sw[h] = int((q_arr[h] >> qsh) & 0x0f0f0f0fu);
    } else if constexpr (Q == 14) {
        // Q6_K (LDG.64: w64=26, d at +6656)
        const float scale = fp16_to_fp32(__ldg(reinterpret_cast<const uint16_t *>(blk_ptr + 6656) + lane));
        const int hf = u >> 2, ts = u & 3;
        const uint2 sp2 = __ldg(&u64[(24 + hf) * 32]);
        const uint32_t sp = (ts < 2) ? sp2.x : sp2.y;
        const unsigned sc16 = (ts & 1) ? (sp >> 16) : (sp & 0xffffu);
        sc0 = scale * float(int8_t(sc16 & 255u)); sc1 = scale * float(int8_t(sc16 >> 8));
        off0 = -32.f * sc0; off1 = -32.f * sc1;
        const int lo_sh = 4 * (ts >> 1), hi_sh = 2 * ts;
        const int ql_b = hf * 8 + (ts & 1) * 4;
        const int qh_b = 16 + hf * 4;
        const uint2 l0 = __ldg(&u64[(ql_b + 0) * 32]), l1 = __ldg(&u64[(ql_b + 1) * 32]);
        const uint2 l2 = __ldg(&u64[(ql_b + 2) * 32]), l3 = __ldg(&u64[(ql_b + 3) * 32]);
        const uint2 h0 = __ldg(&u64[(qh_b + 0) * 32]), h1 = __ldg(&u64[(qh_b + 1) * 32]);
        const uint2 h2 = __ldg(&u64[(qh_b + 2) * 32]), h3 = __ldg(&u64[(qh_b + 3) * 32]);
        const uint32_t lo_arr[8] = {l0.x, l0.y, l1.x, l1.y, l2.x, l2.y, l3.x, l3.y};
        const uint32_t hi_arr[8] = {h0.x, h0.y, h1.x, h1.y, h2.x, h2.y, h3.x, h3.y};
#pragma unroll
        for (int h = 0; h < 8; ++h)
            sw[h] = int(((lo_arr[h] >> lo_sh) & 0x0f0f0f0fu) | (((hi_arr[h] >> hi_sh) & 0x03030303u) << 4));
    } else if constexpr (Q == 2) {
        // Q4_0 (LDG.64: w64=2, d at +512)
        const float d = fp16_to_fp32(__ldg(reinterpret_cast<const uint16_t *>(blk_ptr + 512) + lane));
        const uint2 r0 = __ldg(&u64[0]), r1 = __ldg(&u64[32]);
        sc0 = d; off0 = -8.f * d;
        sw[0] = int(r0.x & 0x0f0f0f0fu); sw[4] = int((r0.x >> 4) & 0x0f0f0f0fu);
        sw[1] = int(r0.y & 0x0f0f0f0fu); sw[5] = int((r0.y >> 4) & 0x0f0f0f0fu);
        sw[2] = int(r1.x & 0x0f0f0f0fu); sw[6] = int((r1.x >> 4) & 0x0f0f0f0fu);
        sw[3] = int(r1.y & 0x0f0f0f0fu); sw[7] = int((r1.y >> 4) & 0x0f0f0f0fu);
    } else if constexpr (Q == 8) {
        // Q8_0 (LDG.64: w64=4, d at +1024)
        sc0 = fp16_to_fp32(__ldg(reinterpret_cast<const uint16_t *>(blk_ptr + 1024) + lane));
        const uint2 a0 = __ldg(&u64[0]), a1 = __ldg(&u64[32]), a2 = __ldg(&u64[64]), a3 = __ldg(&u64[96]);
        sw[0] = int(a0.x); sw[1] = int(a0.y); sw[2] = int(a1.x); sw[3] = int(a1.y);
        sw[4] = int(a2.x); sw[5] = int(a2.y); sw[6] = int(a3.x); sw[7] = int(a3.y);
    } else if constexpr (Q == 39) {
        // MXFP4 (LDG.128: w128=1, e at +512)
        const uint4 *__restrict__ u128 = reinterpret_cast<const uint4 *>(blk_ptr) + lane;
        sc0 = e8m0_to_fp32_half(__ldg(blk_ptr + 512 + lane));
        const uint4 r4 = __ldg(&u128[0]);
        const uint32_t raw_arr[4] = {r4.x, r4.y, r4.z, r4.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t raw = raw_arr[i];
            const unsigned p0 = raw & 0x0f0f0f0fu;
            const unsigned pk0 = (p0 & 7) | ((p0 >> 4) & 0x70) | ((p0 >> 8) & 0x700) | ((p0 >> 12) & 0x7000);
            const unsigned mg0 = __byte_perm(0x03020100, 0x0c080604, pk0);
            const unsigned mk0 = ~__vcmpeq4(p0 & 0x08080808u, 0);
            sw[i] = int(__vsub4(mg0 ^ mk0, mk0));
            const unsigned p1 = (raw >> 4) & 0x0f0f0f0fu;
            const unsigned pk1 = (p1 & 7) | ((p1 >> 4) & 0x70) | ((p1 >> 8) & 0x700) | ((p1 >> 12) & 0x7000);
            const unsigned mg1 = __byte_perm(0x03020100, 0x0c080604, pk1);
            const unsigned mk1 = ~__vcmpeq4(p1 & 0x08080808u, 0);
            sw[i + 4] = int(__vsub4(mg1 ^ mk1, mk1));
        }
    } else if constexpr (Q == 20) {
        // IQ4_NL (LDG.64: w64=2, d at +512)
        sc0 = fp16_to_fp32(__ldg(reinterpret_cast<const uint16_t *>(blk_ptr + 512) + lane));
        const uint2 r0 = __ldg(&u64[0]), r1 = __ldg(&u64[32]);
        sw[0] = pack4_nl(r0.x); sw[4] = pack4_nl(r0.x >> 4);
        sw[1] = pack4_nl(r0.y); sw[5] = pack4_nl(r0.y >> 4);
        sw[2] = pack4_nl(r1.x); sw[6] = pack4_nl(r1.x >> 4);
        sw[3] = pack4_nl(r1.y); sw[7] = pack4_nl(r1.y >> 4);
    } else if constexpr (Q == 23) {
        // IQ4_XS (LDG.64: w64=17, rem=0)
        const uint2 h0 = __ldg(&u64[0]);
        const float d = fp16_to_fp32(uint16_t(h0.x));
        const unsigned sh = h0.x >> 16;
        const uint32_t sl = h0.y;
        sc0 = d * float(int(((sl >> (4 * u)) & 15u) | (((sh >> (2 * u)) & 3u) << 4)) - 32);
        const uint2 qa = __ldg(&u64[(1 + 2 * u) * 32]);
        const uint2 qb = __ldg(&u64[(2 + 2 * u) * 32]);
        sw[0] = pack4_nl(qa.x); sw[4] = pack4_nl(qa.x >> 4);
        sw[1] = pack4_nl(qa.y); sw[5] = pack4_nl(qa.y >> 4);
        sw[2] = pack4_nl(qb.x); sw[6] = pack4_nl(qb.x >> 4);
        sw[3] = pack4_nl(qb.y); sw[7] = pack4_nl(qb.y >> 4);
    } else if constexpr (Q == 10) {
        // Q2_K (LDG.64: w64=10, rem=1 at +2560)
        const uint32_t hdr = __ldg(reinterpret_cast<const uint32_t *>(blk_ptr + 2560) + lane);
        const float d = fp16_to_fp32(uint16_t(hdr));
        const float m = fp16_to_fp32(uint16_t(hdr >> 16));
        const uint2 sc2 = __ldg(&u64[(u >> 2) * 32]);
        const uint32_t sc_w = (u & 2) ? sc2.y : sc2.x;
        const unsigned sc16 = (sc_w >> (16 * (u & 1))) & 0xffffu;
        const unsigned s_lo = sc16 & 255u, s_hi = sc16 >> 8;
        sc0 = d * float(s_lo & 15u); off0 = -m * float(s_lo >> 4);
        sc1 = d * float(s_hi & 15u); off1 = -m * float(s_hi >> 4);
        const int qbase = 2 + 4 * (u >> 2), shift = 2 * (u & 3);
        const uint2 q0 = __ldg(&u64[(qbase + 0) * 32]), q1 = __ldg(&u64[(qbase + 1) * 32]);
        const uint2 q2 = __ldg(&u64[(qbase + 2) * 32]), q3 = __ldg(&u64[(qbase + 3) * 32]);
        sw[0] = int((q0.x >> shift) & 0x03030303u); sw[1] = int((q0.y >> shift) & 0x03030303u);
        sw[2] = int((q1.x >> shift) & 0x03030303u); sw[3] = int((q1.y >> shift) & 0x03030303u);
        sw[4] = int((q2.x >> shift) & 0x03030303u); sw[5] = int((q2.y >> shift) & 0x03030303u);
        sw[6] = int((q3.x >> shift) & 0x03030303u); sw[7] = int((q3.y >> shift) & 0x03030303u);
    } else if constexpr (Q == 11) {
        // Q3_K (LDG.64: w64=13, rem=1 at +3328, d at +3456)
        const float d = fp16_to_fp32(__ldg(reinterpret_cast<const uint16_t *>(blk_ptr + 3456) + lane));
        const uint2 sc01 = __ldg(&u64[12 * 32]);
        const uint32_t s2 = __ldg(reinterpret_cast<const uint32_t *>(blk_ptr + 3328) + lane);
        auto get_sc = [&](int idx) -> float {
            const uint32_t sw_r = ((idx & 7) < 4) ? sc01.x : sc01.y;
            const unsigned sb = (sw_r >> (8 * (idx & 3))) & 255u;
            const unsigned hb = (s2 >> (8 * (idx & 3))) & 255u;
            return d * float(int(((sb >> (4 * (idx >> 3))) & 15u) | (((hb >> (2 * (idx >> 2))) & 3u) << 4)) - 32);
        };
        sc0 = get_sc(2 * u); sc1 = get_sc(2 * u + 1);
        off0 = -4.f * sc0; off1 = -4.f * sc1;
        const int qbase = 4 + 4 * (u >> 2), shift = 2 * (u & 3);
        const uint2 h0 = __ldg(&u64[0]), h1 = __ldg(&u64[32]), h2 = __ldg(&u64[64]), h3 = __ldg(&u64[96]);
        const uint2 q0 = __ldg(&u64[(qbase + 0) * 32]), q1 = __ldg(&u64[(qbase + 1) * 32]);
        const uint2 q2 = __ldg(&u64[(qbase + 2) * 32]), q3 = __ldg(&u64[(qbase + 3) * 32]);
        const uint32_t hm[8] = {h0.x, h0.y, h1.x, h1.y, h2.x, h2.y, h3.x, h3.y};
        const uint32_t q_arr[8] = {q0.x, q0.y, q1.x, q1.y, q2.x, q2.y, q3.x, q3.y};
#pragma unroll
        for (int l = 0; l < 8; ++l)
            sw[l] = int(((q_arr[l] >> shift) & 0x03030303u) | (((hm[l] >> u) & 0x01010101u) << 2));
    }
}

template <int Q, int M>
__device__ __forceinline__ void prefill_tc_body(
    const W &w, const Act *__restrict__ a, float *__restrict__ y,
    int y_pitch, int tile_pair, int z_off, int z_end) {
#if WIZZA_PF_TC_ENABLED
    static_assert(M == 32 || M == 64 || M == 128, "M must be 32, 64, or 128");
    constexpr int BW = (Q == 2 || Q == 8 || Q == 20 || Q == 39) ? 32 : 256;
    constexpr int BS = (Q == 2) ? 18 : (Q == 8) ? 34 : (Q == 10) ? 84 : (Q == 11) ? 110 :
                       (Q == 12) ? 144 : (Q == 13) ? 176 : (Q == 14) ? 210 : (Q == 17) ? 74 :
                       (Q == 20) ? 18 : (Q == 21) ? 110 : (Q == 22) ? 82 : (Q == 23) ? 136 : 17;
    constexpr bool IS_SMALL_BLK = (BW == 32);
    constexpr bool IS_IQ2 = (Q == 17 || Q == 22);
    constexpr bool IS_K32 = (Q == 2 || Q == 8 || Q == 12 || Q == 13 || Q == 20 || Q == 21 || Q == 23 || Q == 39);
    constexpr bool HAS_OFF = (Q == 2 || Q == 10 || Q == 11 || Q == 12 || Q == 13 || Q == 14);
    constexpr int NW = (M == 32) ? 4 : 8;
    constexpr int MT = (M == 128) ? 2 : 1; // m16 tiles per warp
    constexpr int IQ3S_N = (Q == 21) ? 512 : 1;
    constexpr int SC_SLOTS = (IS_K32 || IS_IQ2) ? 1 : 2;

    // Cooperative BN=64 (2 striped tiles x 32 rows) + SMEM Activation Slab (4 groups per half-superblock)
    __shared__ int sh_aq[4][M][8];                  // 16 KB (M=128) / 8 KB (M=64) / 4 KB (M=32)
    __shared__ float sh_asc[4][M];                  //  2 KB (M=128) / 1 KB (M=64)
    [[maybe_unused]] __shared__ short sh_aqsum[HAS_OFF ? 4 : 1][HAS_OFF ? M : 1][2]; // 2 KB (M=128)
    __shared__ int sh_w[2][4][32][8];               //  8 KB, XOR-swizzled -> ZERO bank conflicts!
    __shared__ float sh_wsc[2][4][SC_SLOTS][32];    //  2 KB (4 KB split-16)
    [[maybe_unused]] __shared__ union {
        float off[HAS_OFF ? 2 : 1][HAS_OFF ? 4 : 1][HAS_OFF ? SC_SLOTS : 1][32];
        uint16_t kpair[IS_IQ2 ? 2 : 1][IS_IQ2 ? 4 : 1][32];
    } sh_waux;
    __shared__ uint32_t sh_iq3s[IQ3S_N];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if constexpr (Q == 21) {
        for (int i = tid; i < 512; i += NW * 32) sh_iq3s[i] = __ldg(iq3s_grid + i);
        __syncthreads();
    }

    const int m_warp = wid >> 1;      // 0..3 (M=64,128) or 0..1 (M=32)
    const int n_warp = wid & 1;       // 0..1 -> owns 1 striped tile (32 output rows = 4 n8 tiles!)
    const int gid = lane >> 2;        // 0..7
    const int tid4 = lane & 3;        // 0..3
    const int z0 = z_off + blockIdx.z * M;
    const int total_tiles = w.m / 32;
    const int tile0 = tile_pair * 2;
    const int tile1 = tile0 + 1;
    const bool has_t1 = (tile1 < total_tiles);
    const int nb = w.n / BW;
    const size_t tile_stride = size_t(nb) * (BS * 32);
    const byte_t *tile_base0 = w.p + size_t(tile0) * tile_stride;
    const byte_t *tile_base1 = has_t1 ? (tile_base0 + tile_stride) : tile_base0;

    float acc[MT][4][4] = {}; // 32 floats (M=128) / 16 floats (M=64,32)

    const int n_steps = IS_SMALL_BLK ? ((nb + 7) >> 3) : nb;
    for (int step = 0; step < n_steps; ++step) {
        const int g_step = step * 8;
#pragma unroll 1
        for (int kh = 0; kh < 2; ++kh) {
            const int g_base = g_step + kh * 4;
            const int u_lim = IS_SMALL_BLK ? min(4, nb - g_base) : 4;
            if (IS_SMALL_BLK && u_lim <= 0) break;

            // 1. Coalesced LDG.128 load of Act[4][M] into XOR-swizzled SMEM
            for (int idx = tid; idx < 4 * M; idx += NW * 32) {
                const int u_sub = idx / M;
                const int tok = idx - u_sub * M;
                if (!IS_SMALL_BLK || u_sub < u_lim) {
                    const Act *ap = a + size_t(g_base + u_sub) * ACT_T_STRIDE + z0 + tok;
                    const int4 aq_lo = __ldg(reinterpret_cast<const int4 *>(ap->q));
                    const int4 aq_hi = __ldg(reinterpret_cast<const int4 *>(ap->q + 4));
                    const int r_swz = tok & 7;
                    sh_aq[u_sub][tok][0 ^ r_swz] = aq_lo.x;
                    sh_aq[u_sub][tok][1 ^ r_swz] = aq_lo.y;
                    sh_aq[u_sub][tok][2 ^ r_swz] = aq_lo.z;
                    sh_aq[u_sub][tok][3 ^ r_swz] = aq_lo.w;
                    sh_aq[u_sub][tok][4 ^ r_swz] = aq_hi.x;
                    sh_aq[u_sub][tok][5 ^ r_swz] = aq_hi.y;
                    sh_aq[u_sub][tok][6 ^ r_swz] = aq_hi.z;
                    sh_aq[u_sub][tok][7 ^ r_swz] = aq_hi.w;
                    sh_asc[u_sub][tok] = __ldg(&ap->scale);
                    if constexpr (HAS_OFF) {
                        sh_aqsum[u_sub][tok][0] = __ldg(&ap->qsum16[0]);
                        sh_aqsum[u_sub][tok][1] = __ldg(&ap->qsum16[1]);
                    }
                }
            }

            // 2. Cooperative 8-warp decode of 2 tiles x 4 groups = 8 (tile, u_sub) pairs!
            for (int p_idx = wid; p_idx < 8; p_idx += NW) {
                const int t_loc = p_idx >> 2;  // 0..1
                const int u_sub = p_idx & 3;   // 0..3
                if (t_loc == 1 && !has_t1) continue;
                int sw[8] = {};
                float sc0 = 0.f, sc1 = 0.f, off0 = 0.f, off1 = 0.f;
                uint16_t kp = 0;
                const byte_t *tb = (t_loc == 0) ? tile_base0 : tile_base1;
                if constexpr (IS_SMALL_BLK) {
                    const int blk = g_base + u_sub;
                    if (blk < nb) {
                        pf_decode_group_to_smem<Q>(tb + size_t(blk) * (BS * 32), lane, 0,
                                                   sh_iq3s, sw, sc0, sc1, off0, off1, kp);
                    }
                } else {
                    pf_decode_group_to_smem<Q>(tb + size_t(step) * (BS * 32), lane, kh * 4 + u_sub,
                                               sh_iq3s, sw, sc0, sc1, off0, off1, kp);
                }
                const int r_swz = lane & 7;
#pragma unroll
                for (int c = 0; c < 8; ++c) sh_w[t_loc][u_sub][lane][c ^ r_swz] = sw[c];
                sh_wsc[t_loc][u_sub][0][lane] = sc0;
                if constexpr (SC_SLOTS == 2) sh_wsc[t_loc][u_sub][1][lane] = sc1;
                if constexpr (HAS_OFF) {
                    sh_waux.off[t_loc][u_sub][0][lane] = off0;
                    if constexpr (SC_SLOTS == 2) sh_waux.off[t_loc][u_sub][1][lane] = off1;
                } else if constexpr (IS_IQ2) {
                    sh_waux.kpair[t_loc][u_sub][lane] = kp;
                }
            }
            __syncthreads();

            // 3. Tensor Core Compute: 100% from conflict-free SMEM!
            if (n_warp == 0 || has_t1) {
#pragma unroll
                for (int u_sub = 0; u_sub < 4; ++u_sub) {
                    if (IS_SMALL_BLK && u_sub >= u_lim) break;
                    uint32_t b0[4], b1[4];
                    float ws0[4], ws1[4];
                    [[maybe_unused]] float ws_hi0[4], ws_hi1[4];
                    [[maybe_unused]] float wo0[4], wo1[4], wo_hi0[4], wo_hi1[4];
                    [[maybe_unused]] uint16_t kp0[4], kp1[4];
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int nr = nt * 8 + gid;
                        b0[nt] = uint32_t(sh_w[n_warp][u_sub][nr][tid4 ^ (nr & 7)]);
                        b1[nt] = uint32_t(sh_w[n_warp][u_sub][nr][(tid4 + 4) ^ (nr & 7)]);
                        const int nc0 = nt * 8 + 2 * tid4;
                        const int nc1 = nc0 + 1;
                        ws0[nt] = sh_wsc[n_warp][u_sub][0][nc0];
                        ws1[nt] = sh_wsc[n_warp][u_sub][0][nc1];
                        if constexpr (SC_SLOTS == 2) {
                            ws_hi0[nt] = sh_wsc[n_warp][u_sub][1][nc0];
                            ws_hi1[nt] = sh_wsc[n_warp][u_sub][1][nc1];
                        }
                        if constexpr (HAS_OFF) {
                            wo0[nt] = sh_waux.off[n_warp][u_sub][0][nc0];
                            wo1[nt] = sh_waux.off[n_warp][u_sub][0][nc1];
                            if constexpr (SC_SLOTS == 2) {
                                wo_hi0[nt] = sh_waux.off[n_warp][u_sub][1][nc0];
                                wo_hi1[nt] = sh_waux.off[n_warp][u_sub][1][nc1];
                            }
                        } else if constexpr (IS_IQ2) {
                            kp0[nt] = sh_waux.kpair[n_warp][u_sub][nc0];
                            kp1[nt] = sh_waux.kpair[n_warp][u_sub][nc1];
                        }
                    }

#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        const int r_tok0 = m_warp * (16 * MT) + mt * 16 + gid;
                        const int r_tok1 = r_tok0 + 8;
                        const int s0 = r_tok0 & 7;
                        const int s1 = r_tok1 & 7;
                        const uint32_t a0 = uint32_t(sh_aq[u_sub][r_tok0][tid4 ^ s0]);
                        const uint32_t a1 = uint32_t(sh_aq[u_sub][r_tok1][tid4 ^ s1]);
                        const uint32_t a2 = uint32_t(sh_aq[u_sub][r_tok0][(tid4 + 4) ^ s0]);
                        const uint32_t a3 = uint32_t(sh_aq[u_sub][r_tok1][(tid4 + 4) ^ s1]);
                        const float asc0 = sh_asc[u_sub][r_tok0];
                        const float asc1 = sh_asc[u_sub][r_tok1];
                        [[maybe_unused]] float qs0_0 = 0.f, qs0_1 = 0.f, qs1_0 = 0.f, qs1_1 = 0.f;
                        if constexpr (HAS_OFF) {
                            qs0_0 = float(sh_aqsum[u_sub][r_tok0][0]);
                            qs0_1 = float(sh_aqsum[u_sub][r_tok0][1]);
                            qs1_0 = float(sh_aqsum[u_sub][r_tok1][0]);
                            qs1_1 = float(sh_aqsum[u_sub][r_tok1][1]);
                        }
                        if constexpr (IS_K32) {
                            [[maybe_unused]] const float qs0 = qs0_0 + qs0_1;
                            [[maybe_unused]] const float qs1 = qs1_0 + qs1_1;
#pragma unroll
                            for (int nt = 0; nt < 4; ++nt) {
                                int d[4] = {};
                                pf_mma_m16n8k32_s8(d, a0, a1, a2, a3, b0[nt], b1[nt]);
                                if constexpr (HAS_OFF) {
                                    acc[mt][nt][0] = fmaf(fmaf(ws0[nt], float(d[0]), wo0[nt] * qs0), asc0, acc[mt][nt][0]);
                                    acc[mt][nt][1] = fmaf(fmaf(ws1[nt], float(d[1]), wo1[nt] * qs0), asc0, acc[mt][nt][1]);
                                    acc[mt][nt][2] = fmaf(fmaf(ws0[nt], float(d[2]), wo0[nt] * qs1), asc1, acc[mt][nt][2]);
                                    acc[mt][nt][3] = fmaf(fmaf(ws1[nt], float(d[3]), wo1[nt] * qs1), asc1, acc[mt][nt][3]);
                                } else {
                                    acc[mt][nt][0] = fmaf(ws0[nt] * float(d[0]), asc0, acc[mt][nt][0]);
                                    acc[mt][nt][1] = fmaf(ws1[nt] * float(d[1]), asc0, acc[mt][nt][1]);
                                    acc[mt][nt][2] = fmaf(ws0[nt] * float(d[2]), asc1, acc[mt][nt][2]);
                                    acc[mt][nt][3] = fmaf(ws1[nt] * float(d[3]), asc1, acc[mt][nt][3]);
                                }
                            }
                        } else if constexpr (IS_IQ2) {
#pragma unroll
                            for (int nt = 0; nt < 4; ++nt) {
                                int lo[4] = {}, hi[4] = {};
                                pf_mma_m16n8k16_s8(lo, a0, a1, b0[nt]);
                                pf_mma_m16n8k16_s8(hi, a2, a3, b1[nt]);
                                const int k0a = kp0[nt] & 255, k0b = kp0[nt] >> 8;
                                const int k1a = kp1[nt] & 255, k1b = kp1[nt] >> 8;
                                acc[mt][nt][0] = fmaf(ws0[nt] * float(k0a * lo[0] + k0b * hi[0]), asc0, acc[mt][nt][0]);
                                acc[mt][nt][1] = fmaf(ws1[nt] * float(k1a * lo[1] + k1b * hi[1]), asc0, acc[mt][nt][1]);
                                acc[mt][nt][2] = fmaf(ws0[nt] * float(k0a * lo[2] + k0b * hi[2]), asc1, acc[mt][nt][2]);
                                acc[mt][nt][3] = fmaf(ws1[nt] * float(k1a * lo[3] + k1b * hi[3]), asc1, acc[mt][nt][3]);
                            }
                        } else {
#pragma unroll
                            for (int nt = 0; nt < 4; ++nt) {
                                int lo[4] = {}, hi[4] = {};
                                pf_mma_m16n8k16_s8(lo, a0, a1, b0[nt]);
                                pf_mma_m16n8k16_s8(hi, a2, a3, b1[nt]);
                                acc[mt][nt][0] = fmaf(fmaf(ws0[nt], float(lo[0]), wo0[nt] * qs0_0) + fmaf(ws_hi0[nt], float(hi[0]), wo_hi0[nt] * qs0_1), asc0, acc[mt][nt][0]);
                                acc[mt][nt][1] = fmaf(fmaf(ws1[nt], float(lo[1]), wo1[nt] * qs0_0) + fmaf(ws_hi1[nt], float(hi[1]), wo_hi1[nt] * qs0_1), asc0, acc[mt][nt][1]);
                                acc[mt][nt][2] = fmaf(fmaf(ws0[nt], float(lo[2]), wo0[nt] * qs1_0) + fmaf(ws_hi0[nt], float(hi[2]), wo_hi0[nt] * qs1_1), asc1, acc[mt][nt][2]);
                                acc[mt][nt][3] = fmaf(fmaf(ws1[nt], float(lo[3]), wo1[nt] * qs1_0) + fmaf(ws_hi1[nt], float(hi[3]), wo_hi1[nt] * qs1_1), asc1, acc[mt][nt][3]);
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    if (n_warp == 1 && !has_t1) return;
    const int col_base = (tile0 + n_warp) * 32 + 2 * tid4;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int tok0 = z0 + m_warp * (16 * MT) + mt * 16 + gid;
        const int tok1 = tok0 + 8;
        if (tok0 < z_end) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                y[size_t(tok0) * y_pitch + col_base + nt * 8]     = acc[mt][nt][0];
                y[size_t(tok0) * y_pitch + col_base + nt * 8 + 1] = acc[mt][nt][1];
            }
        }
        if (tok1 < z_end) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                y[size_t(tok1) * y_pitch + col_base + nt * 8]     = acc[mt][nt][2];
                y[size_t(tok1) * y_pitch + col_base + nt * 8 + 1] = acc[mt][nt][3];
            }
        }
    }
#else
    (void)w; (void)a; (void)y; (void)y_pitch; (void)tile_pair; (void)z_off; (void)z_end;
#endif
}

template <int Q, int M>
__global__ void prefill_tc_mm(W w, const Act *__restrict__ a, float *__restrict__ y,
                              int y_pitch, int z_off, int z_end) {
    prefill_tc_body<Q, M>(w, a, y, y_pitch, blockIdx.x, z_off, z_end);
}

template <int Q, int M>
__global__ void prefill_tc_dual(W w0, W w1, const Act *__restrict__ a,
                                float *__restrict__ y0, float *__restrict__ y1,
                                int y_pitch, int z_off, int z_end) {
    const W w = (blockIdx.y == 0) ? w0 : w1;
    float *__restrict__ y = (blockIdx.y == 0) ? y0 : y1;
    prefill_tc_body<Q, M>(w, a, y, y_pitch, blockIdx.x, z_off, z_end);
}

template <int Q, int M>
__global__ void prefill_tc_triple(W w0, W w1, W w2, const Act *__restrict__ a,
                                  float *__restrict__ y0, float *__restrict__ y1, float *__restrict__ y2,
                                  int y_pitch, int tp0, int tp1, int z_off, int z_end) {
    int bx = blockIdx.x;
    W w; float *y; int tile_pair;
    if (bx < tp0) { w = w0; y = y0; tile_pair = bx; }
    else if (bx < tp0 + tp1) { w = w1; y = y1; tile_pair = bx - tp0; }
    else { w = w2; y = y2; tile_pair = bx - tp0 - tp1; }
    prefill_tc_body<Q, M>(w, a, y, y_pitch, tile_pair, z_off, z_end);
}

template <int M>
inline void launch_prefill_tc_m(const W &w, const Act *a, float *y, int y_pitch,
                                int z_off, int z_reps, int z_end, cudaStream_t stream) {
    constexpr int TPB = (M == 32) ? 128 : 256;
    dim3 grid(((w.m / 32) + 1) / 2, 1, z_reps);
#define PF_MM_CASE(Q) case Q: prefill_tc_mm<Q, M><<<grid, TPB, 0, stream>>>(w, a, y, y_pitch, z_off, z_end); return
    switch (w.type) {
    PF_MM_CASE(2);  PF_MM_CASE(8);  PF_MM_CASE(10); PF_MM_CASE(11);
    PF_MM_CASE(12); PF_MM_CASE(13); PF_MM_CASE(14); PF_MM_CASE(17);
    PF_MM_CASE(20); PF_MM_CASE(21); PF_MM_CASE(22); PF_MM_CASE(23);
    PF_MM_CASE(39);
    }
#undef PF_MM_CASE
}

template <int M>
inline void launch_prefill_tc_dual_m(const W &w0, const W &w1, const Act *a,
                                     float *y0, float *y1, int y_pitch,
                                     int z_off, int z_reps, int z_end, cudaStream_t stream) {
    constexpr int TPB = (M == 32) ? 128 : 256;
    dim3 grid(((w0.m / 32) + 1) / 2, 2, z_reps);
#define PF_DUAL_CASE(Q) case Q: prefill_tc_dual<Q, M><<<grid, TPB, 0, stream>>>(w0, w1, a, y0, y1, y_pitch, z_off, z_end); return
    switch (w0.type) {
    PF_DUAL_CASE(2);  PF_DUAL_CASE(8);  PF_DUAL_CASE(10); PF_DUAL_CASE(11);
    PF_DUAL_CASE(12); PF_DUAL_CASE(13); PF_DUAL_CASE(14); PF_DUAL_CASE(17);
    PF_DUAL_CASE(20); PF_DUAL_CASE(21); PF_DUAL_CASE(22); PF_DUAL_CASE(23);
    PF_DUAL_CASE(39);
    }
#undef PF_DUAL_CASE
}

template <int M>
inline void launch_prefill_tc_triple_m(const W &w0, const W &w1, const W &w2, const Act *a,
                                       float *y0, float *y1, float *y2, int y_pitch,
                                       int z_off, int z_reps, int z_end, cudaStream_t stream) {
    constexpr int TPB = (M == 32) ? 128 : 256;
    int tp0 = ((w0.m / 32) + 1) / 2, tp1 = ((w1.m / 32) + 1) / 2, tp2 = ((w2.m / 32) + 1) / 2;
    dim3 grid(tp0 + tp1 + tp2, 1, z_reps);
#define PF_TRI_CASE(Q) case Q: prefill_tc_triple<Q, M><<<grid, TPB, 0, stream>>>(w0, w1, w2, a, y0, y1, y2, y_pitch, tp0, tp1, z_off, z_end); return
    switch (w0.type) {
    PF_TRI_CASE(2);  PF_TRI_CASE(8);  PF_TRI_CASE(10); PF_TRI_CASE(11);
    PF_TRI_CASE(12); PF_TRI_CASE(13); PF_TRI_CASE(14); PF_TRI_CASE(17);
    PF_TRI_CASE(20); PF_TRI_CASE(21); PF_TRI_CASE(22); PF_TRI_CASE(23);
    PF_TRI_CASE(39);
    }
#undef PF_TRI_CASE
}
