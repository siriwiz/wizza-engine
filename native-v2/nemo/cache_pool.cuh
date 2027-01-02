#pragma once
// Wizza Native Nemo — Unified Elastic VMM KV/Pool Management, Q4_0 Target KV Kernels,
// and Heat-Margin Admission / Scratch Slot Helpers (Wave 1).
// 100% Wizza Native CUDA. Works across SM 75..121+ (Windows & Linux).

// Q4_0 target KV layout: 368 bytes/token (16-byte aligned)
//   [0..127]   K 4-bit nibbles (256 values -> 8 blocks of 32)
//   [128..255] V 4-bit nibbles (256 values -> 8 blocks of 32)
//   [256..319] idx_k 4-bit nibbles (128 values -> 4 blocks of 32)
//   [320..359] 20 half scales (8 K, 8 V, 4 idx_k)
//   [360..367] pad
constexpr size_t TARGET_KV_Q4_BYTES = 368;

__device__ __forceinline__ int q4_get(const byte_t *base, int i) {
    int b = base[i >> 1];
    int nib = (i & 1) ? (b >> 4) : (b & 15);
    return nib - 8;
}

__global__ void append_q4(byte_t *kv, const float *k, const float *v, const float *idx, int *step) {
    k += blockIdx.z * P; v += blockIdx.z * P; idx += blockIdx.z * P; step += blockIdx.z;
    int tid = threadIdx.x; // 256 threads = 8 warps
    int w = tid >> 5, lane = tid & 31;
    byte_t *row = kv + size_t(*step) * TARGET_KV_Q4_BYTES;
    half *sc = reinterpret_cast<half *>(row + 320);

    auto pack32 = [&](const float *src, byte_t *dst, half *sc_out, int n_blocks) {
        if (w >= n_blocks) return;
        float x = src[tid];
        float amax = mx(fabsf(x));
        float d = amax / 7.f;
        half dh = __float2half(d);
        float df = float(dh);
        int q = df ? __float2int_rn(__fdiv_rn(x, df)) + 8 : 8;
        q = max(0, min(15, q));
        int peer = __shfl_xor_sync(0xffffffff, q, 1);
        if ((lane & 1) == 0)
            dst[w * 16 + (lane >> 1)] = byte_t(q | (peer << 4));
        if (!lane) sc_out[w] = dh;
    };
    pack32(k, row, sc, 8);
    pack32(v, row + 128, sc + 8, 8);
    if (tid < 128) pack32(idx, row + 256, sc + 16, 4);
}

__global__ void score_q4(const byte_t *kv, const float *q, const float *w, float *s, int *step, int ctx) {
    q += blockIdx.z * P; w += blockIdx.z * P; s += size_t(blockIdx.z) * ctx; step += blockIdx.z;
    int lane = threadIdx.x & 31;
    for (int t = blockIdx.x * 8 + threadIdx.x / 32; t <= *step; t += gridDim.x * 8) {
        const byte_t *row = kv + size_t(t) * TARGET_KV_Q4_BYTES;
        const half *sc = reinterpret_cast<const half *>(row + 320);
        float k_idx[4];
#pragma unroll
        for (int g = 0; g < 4; ++g)
            k_idx[g] = float(q4_get(row + 256, g * 32 + lane)) * float(sc[16 + g]);
        float r = 0.f;
        for (int j = 0; j < 4; ++j) {
            float x = 0.f;
#pragma unroll
            for (int g = 0; g < 4; ++g) x += q[128 * j + g * 32 + lane] * k_idx[g];
            r += fmaxf(0.f, sum(x)) * w[j];
        }
        if (!lane) s[t] = r;
    }
}

__global__ void attend_q4(const byte_t *kv, const float *q, float *out, const int *ids, int *step) {
    q += blockIdx.z * P; out += blockIdx.z * P; if (ids) ids += blockIdx.z * 2048; step += blockIdx.z;
    __shared__ float s[2048], m[8];
    int j = threadIdx.x, h = blockIdx.x, n = min(2048, *step + 1);
    int lane = j & 31;
    float a = -INFINITY;
    for (int t = j / 32; t < n; t += 8) {
        int k = ids ? ids[t] : t;
        const byte_t *row = kv + size_t(k) * TARGET_KV_Q4_BYTES;
        const half *sc = reinterpret_cast<const half *>(row + 320);
        float v = 0.f;
#pragma unroll
        for (int g = 0; g < 8; ++g)
            v += q[h * 256 + g * 32 + lane] * float(q4_get(row, g * 32 + lane)) * float(sc[g]);
        v = sum(v) * .0625f;
        if (!lane) s[t] = v;
        a = fmaxf(a, v);
    }
    if (!lane) m[j / 32] = a;
    __syncthreads();
    a = mx(m[j & 7]);
    float den = 0.f;
    for (int i = j; i < n; i += 256) {
        float r = expf(s[i] - a);
        s[i] = r;
        den += r;
    }
    den = blocksum(den);
    int vg = j >> 5;
    float v = 0.f;
    for (int t = 0; t < n; ++t) {
        const byte_t *row = kv + size_t(ids ? ids[t] : t) * TARGET_KV_Q4_BYTES;
        const half *sc = reinterpret_cast<const half *>(row + 320);
        v += s[t] * float(q4_get(row + 128, j)) * float(sc[8 + vg]);
    }
    out[h * 256 + j] = v / den;
}

template<int G>
__global__ void attend_group_q4(const byte_t *kv, const float *q, float *out, const int *ids, const int *step) {
    static_assert(16 % G == 0);
    q += blockIdx.z * P + blockIdx.x * G * 256;
    out += blockIdx.z * P + blockIdx.x * G * 256;
    if (ids) ids += blockIdx.z * 2048;
    int n = min(2048, step[blockIdx.z] + 1);
    __shared__ float scores[G][2048], peaks[G][8];
    const int j = threadIdx.x, lane = j & 31, warp = j >> 5;
    float high[G];
#pragma unroll
    for (int h = 0; h < G; ++h) high[h] = -INFINITY;
    for (int t = warp; t < n; t += 8) {
        const byte_t *row = kv + size_t(ids ? ids[t] : t) * TARGET_KV_Q4_BYTES;
        const half *sc = reinterpret_cast<const half *>(row + 320);
        float dots[G] = {};
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            float x = float(q4_get(row, g * 32 + lane)), scale = float(sc[g]);
#pragma unroll
            for (int h = 0; h < G; ++h)
                dots[h] += q[h * 256 + g * 32 + lane] * x * scale;
        }
#pragma unroll
        for (int h = 0; h < G; ++h) {
            float a = sum(dots[h]) * .0625f;
            if (!lane) scores[h][t] = a;
            high[h] = fmaxf(high[h], a);
        }
    }
#pragma unroll
    for (int h = 0; h < G; ++h) if (!lane) peaks[h][warp] = high[h];
    __syncthreads();
    float den[G], acc[G] = {};
#pragma unroll
    for (int h = 0; h < G; ++h) {
        float peak = mx(peaks[h][j & 7]), tot = 0.f;
        for (int t = j; t < n; t += 256) {
            float a = expf(scores[h][t] - peak);
            scores[h][t] = a; tot += a;
        }
        den[h] = blocksum(tot);
    }
    for (int t = 0; t < n; ++t) {
        const byte_t *row = kv + size_t(ids ? ids[t] : t) * TARGET_KV_Q4_BYTES;
        const half *sc = reinterpret_cast<const half *>(row + 320);
        float val = float(q4_get(row + 128, j)) * float(sc[8 + warp]);
#pragma unroll
        for (int h = 0; h < G; ++h) acc[h] += scores[h][t] * val;
    }
#pragma unroll
    for (int h = 0; h < G; ++h) out[h * 256 + j] = acc[h] / den[h];
}

// Clear keys/ages of trimmed elastic tail slots on device when pool shrinks.
__global__ void bank_trim_invalidate(Bank b, int new_limit, int old_limit) {
    int s = blockIdx.x * blockDim.x + threadIdx.x + new_limit;
    if (s < old_limit && s < 512) {
        b.keys[s] = -1;
        b.age[s] = 0;
    }
    if (s == new_limit && b.live_limit) *b.live_limit = new_limit;
}
