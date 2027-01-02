#pragma once
// Wizza Native Nemo — Continuous Batching Slotted Decode Kernels (Wave 4).
// 100% Wizza-owned clean-room CUDA. Works across ALL RTX GPUs (SM 75..121+).
// Allows N=1..4 concurrent conversations in ONE forward pass, sharing dense weights,
// shared experts, LM head, and overlapping routed experts via row_slot[r] / row_pos[r] indirection.

constexpr int NEMO_MAX_SLOTS = 4;

struct SlottedPtrs {
    float *state[NEMO_MAX_SLOTS];
    float *hist[NEMO_MAX_SLOTS];
    byte_t *kv[NEMO_MAX_SLOTS]; // Q8_0 (688 B), Q4_0 (368 B), or FP16 (1280 B)
};

// Slotted causal conv1d + SiLU + L2 norm matching conv_l2_batch bit-for-bit!
// Grid: (132, 1, n_rows), block: 128 threads.
__global__ void conv_l2_slotted(
    float *x, SlottedPtrs sp, const float *w, const int *row_slot, int n_rows) {
    int row = blockIdx.z;
    if (row >= n_rows) return;
    int s = row_slot[row];
    int i = blockIdx.x * 128 + threadIdx.x;
    float *hist = sp.hist[s] + 3 * i;
    float *xr = x + size_t(row) * P;
    float h0 = hist[0], h1 = hist[1], h2 = hist[2];
    float xi = xr[i];
    const float *wi = w + 4 * i;
    float y = silu(wi[0] * h0 + wi[1] * h1 + wi[2] * h2 + wi[3] * xi);
    hist[0] = h1; hist[1] = h2; hist[2] = xi;
    if (blockIdx.x < 96) y *= rsqrtf(blocksum(y * y) + 1e-6f);
    xr[i] = y;
}

// Slotted GDP Householder-3 recurrence matching gdp_batch<1> bit-for-bit!
// Grid: (8, 24, n_rows), block: 256 threads.
__global__ void gdp_slotted(
    SlottedPtrs sp, const float *qkv, const float *alpha, const float *beta,
    const float *a_wt, const float *dt_bias, float *out, const int *row_slot, int n_rows) {
    int row = blockIdx.z;
    if (row >= n_rows) return;
    int h = blockIdx.y, i = blockIdx.x * 8 + threadIdx.x / 32, l = threadIdx.x % 32;
    int s_id = row_slot[row];
    float *st_ptr = sp.state[s_id] + (64 * h + i) * 128;
    float b = alpha[row * P + h] + dt_bias[h];
    float g = expf(a_wt[h] * (b > 20.f ? b : log1pf(expf(b))));
    float s[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) s[r] = st_ptr[l + 32 * r] * g;
    const float *xt = qkv + row * P;
    const float *bt = beta + row * P;
#pragma unroll
    for (int t = 0; t < 3; ++t) {
        const float *k = xt + 3072 + (24 * t + h) * 128;
        float dot = 0.f;
#pragma unroll
        for (int r = 0; r < 4; ++r) dot += k[l + 32 * r] * s[r];
        float dv = (xt[12288 + (24 * t + h) * 64 + i] - sum(dot)) * sig(bt[t * 24 + h]);
#pragma unroll
        for (int r = 0; r < 4; ++r) s[r] += dv * k[l + 32 * r];
    }
    float v = 0.f;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        v += xt[h * 128 + l + 32 * r] * s[r];
        st_ptr[l + 32 * r] = s[r];
    }
    v = sum(v);
    if (!l) out[row * P + h * 64 + i] = v * 0.08838834764831845f;
}

__global__ void append_q8_slotted(SlottedPtrs sp, const float *k, const float *v, const float *idx,
                                  const int *row_slot, const int *row_pos) {
    int r = blockIdx.z;
    byte_t *kv = sp.kv[row_slot[r]];
    int pos = row_pos[r];
    k += r * P; v += r * P; idx += r * P;
    int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    byte_t *row = kv + size_t(pos) * TARGET_KV_Q8_BYTES;
    half *sc = reinterpret_cast<half *>(row + 640);
    float kv_i = k[tid]; half kdh = __float2half(mx(fabsf(kv_i)) / 127.f); float kdf = float(kdh);
    row[tid] = byte_t(int8_t(max(-127, min(127, kdf ? __float2int_rn(__fdiv_rn(kv_i, kdf)) : 0))));
    if (!lane) sc[w] = kdh;
    float vv_i = v[tid]; half vdh = __float2half(mx(fabsf(vv_i)) / 127.f); float vdf = float(vdh);
    row[256 + tid] = byte_t(int8_t(max(-127, min(127, vdf ? __float2int_rn(__fdiv_rn(vv_i, vdf)) : 0))));
    if (!lane) sc[8 + w] = vdh;
    if (tid < 128) {
        float iv_i = idx[tid]; half idh = __float2half(mx(fabsf(iv_i)) / 127.f); float idf = float(idh);
        row[512 + tid] = byte_t(int8_t(max(-127, min(127, idf ? __float2int_rn(__fdiv_rn(iv_i, idf)) : 0))));
        if (!lane) sc[16 + w] = idh;
    }
}

__global__ void attend_q8_slotted(SlottedPtrs sp, const float *q, float *out,
                                  const int *row_slot, const int *row_pos) {
    int r = blockIdx.z;
    const byte_t *kv = sp.kv[row_slot[r]];
    int cur = row_pos[r];
    q += r * P; out += r * P;
    int h = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ union {
        struct { float s[2048], m[8]; } ex;
        struct { float m[8], l[8], o[8][256]; } on;
    } sh;
    if (cur < 2048) {
        // Exact 2-pass softmax matching attend_q8 bit-for-bit.
        int n = cur + 1;
        float a = -INFINITY;
        for (int t = warp; t < n; t += 8) {
            const byte_t *row = kv + size_t(t) * TARGET_KV_Q8_BYTES;
            const half *sc = reinterpret_cast<const half *>(row + 640);
            float v = 0.f;
#pragma unroll
            for (int g = 0; g < 8; ++g)
                v += q[h * 256 + g * 32 + lane] * float(int8_t(row[g * 32 + lane])) * float(sc[g]);
            v = sum(v) * .0625f;
            if (!lane) sh.ex.s[t] = v;
            a = fmaxf(a, v);
        }
        if (!lane) sh.ex.m[warp] = a;
        __syncthreads();
        a = mx(sh.ex.m[tid & 7]);
        float den = 0.f;
        for (int i = tid; i < n; i += 256) {
            float exv = expf(sh.ex.s[i] - a);
            sh.ex.s[i] = exv;
            den += exv;
        }
        den = blocksum(den);
        int vg = tid >> 5;
        float v = 0.f;
        int t = 0;
        for (; t + 16 <= n; t += 16) {
            float vals[16];
#pragma unroll
            for (int rr = 0; rr < 16; ++rr) {
                const byte_t *row = kv + size_t(t + rr) * TARGET_KV_Q8_BYTES;
                const half *sc = reinterpret_cast<const half *>(row + 640);
                vals[rr] = float(int8_t(row[256 + tid])) * float(sc[8 + vg]);
            }
#pragma unroll
            for (int rr = 0; rr < 16; ++rr) v += sh.ex.s[t + rr] * vals[rr];
        }
        for (; t < n; ++t) {
            const byte_t *row = kv + size_t(t) * TARGET_KV_Q8_BYTES;
            const half *sc = reinterpret_cast<const half *>(row + 640);
            v += sh.ex.s[t] * float(int8_t(row[256 + tid])) * float(sc[8 + vg]);
        }
        out[h * 256 + tid] = v / den;
        return;
    }
    // Online softmax for cur >= 2048: arbitrary context length per slot with zero SMEM limit.
    float m_l = -1e30f, l_l = 0.f, o_reg[8] = {};
    for (int t = warp; t <= cur; t += 8) {
        const byte_t *row = kv + size_t(t) * TARGET_KV_Q8_BYTES;
        const half *sc = reinterpret_cast<const half *>(row + 640);
        float v = 0.f;
#pragma unroll
        for (int g = 0; g < 8; ++g)
            v += q[h * 256 + g * 32 + lane] * float(int8_t(row[g * 32 + lane])) * float(sc[g]);
        v = sum(v) * 0.0625f;
        float mn = fmaxf(m_l, v);
        float al = expf(m_l - mn), wp = expf(v - mn);
        l_l = l_l * al + wp;
#pragma unroll
        for (int g = 0; g < 8; ++g)
            o_reg[g] = o_reg[g] * al + wp * float(int8_t(row[256 + g * 32 + lane])) * float(sc[8 + g]);
        m_l = mn;
    }
    if (!lane) { sh.on.m[warp] = m_l; sh.on.l[warp] = l_l; }
#pragma unroll
    for (int g = 0; g < 8; ++g) sh.on.o[warp][g * 32 + lane] = o_reg[g];
    __syncthreads();
    float gm = sh.on.m[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) gm = fmaxf(gm, sh.on.m[w]);
    float gl = 0.f, go = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) if (sh.on.l[w] > 0.f) {
        float a = expf(sh.on.m[w] - gm);
        gl += sh.on.l[w] * a;
        go += sh.on.o[w][tid] * a;
    }
    out[h * 256 + tid] = gl > 0.f ? (go / gl) : 0.f;
}

__global__ void append_f16_slotted(SlottedPtrs sp, const float *k, const float *v, const float *idx,
                                   const int *row_slot, const int *row_pos) {
    int r = blockIdx.z;
    half *kv = reinterpret_cast<half *>(sp.kv[row_slot[r]]);
    int pos = row_pos[r];
    k += r * P; v += r * P; idx += r * P;
    int i = threadIdx.x;
    half *p = kv + size_t(pos) * 640;
    p[i] = __float2half(k[i]);
    p[i + 256] = __float2half(v[i]);
    if (i < 128) p[i + 512] = __float2half(idx[i]);
}

__global__ void attend_f16_slotted(SlottedPtrs sp, const float *q, float *out,
                                   const int *row_slot, const int *row_pos) {
    int r = blockIdx.z;
    const half *kv = reinterpret_cast<const half *>(sp.kv[row_slot[r]]);
    int cur = row_pos[r];
    q += r * P; out += r * P;
    int h = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ union {
        struct { float s[2048], m[8]; } ex;
        struct { float m[8], l[8], o[8][256]; } on;
    } sh;
    if (cur < 2048) {
        // Exact 2-pass softmax matching attend() bit-for-bit.
        int n = cur + 1;
        float a = -INFINITY;
        for (int t = warp; t < n; t += 8) {
            float v = 0.f;
            for (int i = lane; i < 256; i += 32)
                v += q[h * 256 + i] * float(kv[size_t(t) * 640 + i]);
            v = sum(v) * .0625f;
            if (!lane) sh.ex.s[t] = v;
            a = fmaxf(a, v);
        }
        if (!lane) sh.ex.m[warp] = a;
        __syncthreads();
        a = mx(sh.ex.m[tid & 7]);
        float den = 0.f;
        for (int i = tid; i < n; i += 256) {
            float exv = expf(sh.ex.s[i] - a);
            sh.ex.s[i] = exv;
            den += exv;
        }
        den = blocksum(den);
        float v = 0.f;
        int t = 0;
        for (; t + 16 <= n; t += 16) {
            float vals[16];
#pragma unroll
            for (int rr = 0; rr < 16; ++rr)
                vals[rr] = float(kv[size_t(t + rr) * 640 + 256 + tid]);
#pragma unroll
            for (int rr = 0; rr < 16; ++rr) v += sh.ex.s[t + rr] * vals[rr];
        }
        for (; t < n; ++t) v += sh.ex.s[t] * float(kv[size_t(t) * 640 + 256 + tid]);
        out[h * 256 + tid] = v / den;
        return;
    }
    float m_l = -1e30f, l_l = 0.f, o_reg[8] = {};
    for (int t = warp; t <= cur; t += 8) {
        const half *row = kv + size_t(t) * 640;
        float v = 0.f;
#pragma unroll
        for (int g = 0; g < 8; ++g)
            v += q[h * 256 + g * 32 + lane] * float(row[g * 32 + lane]);
        v = sum(v) * 0.0625f;
        float mn = fmaxf(m_l, v);
        float al = expf(m_l - mn), wp = expf(v - mn);
        l_l = l_l * al + wp;
#pragma unroll
        for (int g = 0; g < 8; ++g)
            o_reg[g] = o_reg[g] * al + wp * float(row[256 + g * 32 + lane]);
        m_l = mn;
    }
    if (!lane) { sh.on.m[warp] = m_l; sh.on.l[warp] = l_l; }
#pragma unroll
    for (int g = 0; g < 8; ++g) sh.on.o[warp][g * 32 + lane] = o_reg[g];
    __syncthreads();
    float gm = sh.on.m[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) gm = fmaxf(gm, sh.on.m[w]);
    float gl = 0.f, go = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) if (sh.on.l[w] > 0.f) {
        float a = expf(sh.on.m[w] - gm);
        gl += sh.on.l[w] * a;
        go += sh.on.o[w][tid] * a;
    }
    out[h * 256 + tid] = gl > 0.f ? (go / gl) : 0.f;
}

__global__ void append_q4_slotted(SlottedPtrs sp, const float *k, const float *v, const float *idx,
                                  const int *row_slot, const int *row_pos) {
    int r = blockIdx.z;
    byte_t *kv = sp.kv[row_slot[r]];
    int pos = row_pos[r];
    k += r * P; v += r * P; idx += r * P;
    int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    byte_t *row = kv + size_t(pos) * TARGET_KV_Q4_BYTES;
    half *sc = reinterpret_cast<half *>(row + 320);
    auto pack32 = [&](const float *src, byte_t *dst, half *sc_out, int n_blocks) {
        if (w >= n_blocks) return;
        float x = src[tid];
        half dh = __float2half(mx(fabsf(x)) / 7.f);
        float df = float(dh);
        int q = max(0, min(15, df ? __float2int_rn(__fdiv_rn(x, df)) + 8 : 8));
        int peer = __shfl_xor_sync(0xffffffff, q, 1);
        if ((lane & 1) == 0) dst[w * 16 + (lane >> 1)] = byte_t(q | (peer << 4));
        if (!lane) sc_out[w] = dh;
    };
    pack32(k, row, sc, 8);
    pack32(v, row + 128, sc + 8, 8);
    if (tid < 128) pack32(idx, row + 256, sc + 16, 4);
}

__global__ void attend_q4_slotted(SlottedPtrs sp, const float *q, float *out,
                                  const int *row_slot, const int *row_pos) {
    int r = blockIdx.z;
    const byte_t *kv = sp.kv[row_slot[r]];
    int cur = row_pos[r];
    q += r * P; out += r * P;
    int h = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ union {
        struct { float s[2048], m[8]; } ex;
        struct { float m[8], l[8], o[8][256]; } on;
    } sh;
    if (cur < 2048) {
        // Exact 2-pass softmax matching attend_q4 bit-for-bit.
        int n = cur + 1;
        float a = -INFINITY;
        for (int t = warp; t < n; t += 8) {
            const byte_t *row = kv + size_t(t) * TARGET_KV_Q4_BYTES;
            const half *sc = reinterpret_cast<const half *>(row + 320);
            float v = 0.f;
#pragma unroll
            for (int g = 0; g < 8; ++g)
                v += q[h * 256 + g * 32 + lane] * float(q4_get(row, g * 32 + lane)) * float(sc[g]);
            v = sum(v) * .0625f;
            if (!lane) sh.ex.s[t] = v;
            a = fmaxf(a, v);
        }
        if (!lane) sh.ex.m[warp] = a;
        __syncthreads();
        a = mx(sh.ex.m[tid & 7]);
        float den = 0.f;
        for (int i = tid; i < n; i += 256) {
            float exv = expf(sh.ex.s[i] - a);
            sh.ex.s[i] = exv;
            den += exv;
        }
        den = blocksum(den);
        int vg = tid >> 5;
        float v = 0.f;
        for (int t = 0; t < n; ++t) {
            const byte_t *row = kv + size_t(t) * TARGET_KV_Q4_BYTES;
            const half *sc = reinterpret_cast<const half *>(row + 320);
            v += sh.ex.s[t] * float(q4_get(row + 128, tid)) * float(sc[8 + vg]);
        }
        out[h * 256 + tid] = v / den;
        return;
    }
    float m_l = -1e30f, l_l = 0.f, o_reg[8] = {};
    for (int t = warp; t <= cur; t += 8) {
        const byte_t *row = kv + size_t(t) * TARGET_KV_Q4_BYTES;
        const half *sc = reinterpret_cast<const half *>(row + 320);
        float v = 0.f;
#pragma unroll
        for (int g = 0; g < 8; ++g)
            v += q[h * 256 + g * 32 + lane] * float(q4_get(row, g * 32 + lane)) * float(sc[g]);
        v = sum(v) * 0.0625f;
        float mn = fmaxf(m_l, v);
        float al = expf(m_l - mn), wp = expf(v - mn);
        l_l = l_l * al + wp;
#pragma unroll
        for (int g = 0; g < 8; ++g)
            o_reg[g] = o_reg[g] * al + wp * float(q4_get(row + 128, g * 32 + lane)) * float(sc[8 + g]);
        m_l = mn;
    }
    if (!lane) { sh.on.m[warp] = m_l; sh.on.l[warp] = l_l; }
#pragma unroll
    for (int g = 0; g < 8; ++g) sh.on.o[warp][g * 32 + lane] = o_reg[g];
    __syncthreads();
    float gm = sh.on.m[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) gm = fmaxf(gm, sh.on.m[w]);
    float gl = 0.f, go = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) if (sh.on.l[w] > 0.f) {
        float a = expf(sh.on.m[w] - gm);
        gl += sh.on.l[w] * a;
        go += sh.on.o[w][tid] * a;
    }
    out[h * 256 + tid] = gl > 0.f ? (go / gl) : 0.f;
}
