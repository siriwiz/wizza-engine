// Wizza Muse: Native Blackwell (sm_120a) Block-Scaled FP4 Tensor Core Kernels (MXFP4 Q==39 / NVFP4 Q==40).
// 100% Wizza clean-room PTX CUDA (zero cuBLAS / llama.cpp).
// Guarded by __CUDA_ARCH__ >= 1200 && __CUDA_ARCH_FEAT_SM120_ALL so SM 75..90 builds are 100% untouched.
#pragma once

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && defined(__CUDA_ARCH_FEAT_SM120_ALL)
#define WIZZA_MUSE_SM120_FP4 1
#else
#define WIZZA_MUSE_SM120_FP4 0
#endif

namespace muse_fp4 {

// Native Blackwell m16n8k64 E2M1 x E2M1 with UE8M0 block scales (scale_vec::2X -> 32-elem MXFP4 blocks!).
__device__ __forceinline__ void mma_m16n8k64_mxf4_ue8m0(
    float (&d)[4],
    const uint32_t (&a)[4], const uint32_t (&b)[2],
    uint32_t sfa, uint32_t sfb) {
#if WIZZA_MUSE_SM120_FP4
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "{%10}, {0, 0}, {%11}, {0, 0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "r"(sfa), "r"(sfb));
#else
    (void)d; (void)a; (void)b; (void)sfa; (void)sfb;
#endif
}

// Convert a single float to MXFP4 E2M1 nibble (IEEE round-to-nearest magnitude thresholds).
__device__ __forceinline__ uint32_t f32_to_e2m1_nib(float x) {
    uint32_t s = (x < 0.f) ? 8u : 0u;
    float ax = fabsf(x);
    uint32_t m = (ax >= 5.0f) ? 7u : (ax >= 3.5f) ? 6u : (ax >= 2.5f) ? 5u :
                 (ax >= 1.75f) ? 4u : (ax >= 1.25f) ? 3u : (ax >= 0.75f) ? 2u :
                 (ax >= 0.25f) ? 1u : 0u;
    return s | m;
}

// Quantize 32-element activation vector to 4 packed uint32 E2M1 words + UE8M0 exponent scale.
__device__ __forceinline__ void quant32_to_mxfp4(
    const float *x, uint32_t (&q4)[4], uint8_t &ue8m0_sc) {
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(x[i]));
    int exp_i = 0;
    if (amax > 0.f) {
        // Max representable E2M1 magnitude is 6.0; choose power-of-two scale >= amax / 6.0.
        float target = amax * (1.f / 6.f);
        frexpf(target, &exp_i);
        exp_i = max(-127, min(127, exp_i - 1));
    }
    ue8m0_sc = uint8_t(exp_i + 127);
    float inv_sc = (amax > 0.f) ? ldexpf(1.f, -exp_i) : 0.f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint32_t pack = 0u;
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            pack |= f32_to_e2m1_nib(x[w * 8 + b] * inv_sc) << (4 * b);
        }
        q4[w] = pack;
    }
}

// Blackwell sm_120a native MXFP4 (Q==39) block-scaled GEMM tile (M=16, N=32, K-loop over 64-elem pairs).
__global__ void mxfp4_sm120_mm_16x32(
    const byte_t *__restrict__ w_striped, int n_in, int m_out,
    const uint32_t *__restrict__ a_fp4, const uint8_t *__restrict__ a_ue8m0,
    float *__restrict__ y, int y_pitch) {
#if WIZZA_MUSE_SM120_FP4
    const int tile = blockIdx.x;
    const int lane = threadIdx.x;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int nb = n_in >> 5; // 32-elem blocks (striped uint4 + 32B e8m0 scales = 544 B/blk)
    const int n_pairs = nb >> 1;
    const byte_t *tile_base = w_striped + size_t(tile) * size_t(nb) * 544;
    const int a_stride32 = n_in >> 3; // uint32 words per row (8 e2m1 nibs per u32)

    float acc[4][4] = {};
    for (int kp = 0; kp < n_pairs; ++kp) {
        const byte_t *b0_ptr = tile_base + size_t(2 * kp) * 544;
        const byte_t *b1_ptr = b0_ptr + 544;
        const uint4 w0_raw = __ldg(reinterpret_cast<const uint4 *>(b0_ptr) + lane);
        const uint4 w1_raw = __ldg(reinterpret_cast<const uint4 *>(b1_ptr) + lane);
        const uint8_t s0 = __ldg(b0_ptr + 512 + lane);
        const uint8_t s1 = __ldg(b1_ptr + 512 + lane);
        const uint32_t w0_arr[4] = {w0_raw.x, w0_raw.y, w0_raw.z, w0_raw.w};
        const uint32_t w1_arr[4] = {w1_raw.x, w1_raw.y, w1_raw.z, w1_raw.w};

        // Load A (16 rows x 64 e2m1 elements = 8 uint32 words/row)
        const uint32_t *ar0 = a_fp4 + size_t(gid) * a_stride32 + kp * 8;
        const uint32_t *ar1 = a_fp4 + size_t(gid + 8) * a_stride32 + kp * 8;
        uint32_t a[4] = {ar0[tid4], ar1[tid4], ar0[tid4 + 4], ar1[tid4 + 4]};
        uint32_t sfa = uint32_t(a_ue8m0[size_t(gid) * nb + 2 * kp]) |
                       (uint32_t(a_ue8m0[size_t(gid) * nb + 2 * kp + 1]) << 8) |
                       (uint32_t(a_ue8m0[size_t(gid + 8) * nb + 2 * kp]) << 16) |
                       (uint32_t(a_ue8m0[size_t(gid + 8) * nb + 2 * kp + 1]) << 24);
        (void)w0_arr; (void)w1_arr;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const uint32_t b[2] = {
                __shfl_sync(0xffffffff, w0_arr[tid4], nt * 8 + gid),
                __shfl_sync(0xffffffff, w1_arr[tid4], nt * 8 + gid),
            };
            const uint8_t sb0 = __shfl_sync(0xffffffff, s0, nt * 8 + gid);
            const uint8_t sb1 = __shfl_sync(0xffffffff, s1, nt * 8 + gid);
            const uint32_t sfb = uint32_t(sb0) | (uint32_t(sb1) << 8);
            mma_m16n8k64_mxf4_ue8m0(acc[nt], a, b, sfa, sfb);
        }
    }
    const int col_base = tile * 32 + 2 * tid4;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int c = col_base + nt * 8;
        if (c < m_out) {
            y[size_t(gid) * y_pitch + c]         = acc[nt][0];
            y[size_t(gid) * y_pitch + c + 1]     = acc[nt][1];
            y[size_t(gid + 8) * y_pitch + c]     = acc[nt][2];
            y[size_t(gid + 8) * y_pitch + c + 1] = acc[nt][3];
        }
    }
#else
    (void)w_striped; (void)n_in; (void)m_out; (void)a_fp4; (void)a_ue8m0; (void)y; (void)y_pitch;
#endif
}

inline bool sm120_fp4_available(int dev) {
    int maj = 0, min = 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
    if (cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) return false;
    return (maj == 12 && min == 0) || maj > 12;
}

} // namespace muse_fp4
