#pragma once
// Wizza Native Nemo — DMTP-5 CUDA Kernels (Wave 3).
// 100% Wizza-owned clean-room CUDA. Works across ALL RTX GPUs (SM 75..121+).
// Components:
//   1) Hot-K resident-masked router (selects top-k strictly from VRAM-resident MTP experts -> 0 PCIe misses!)
//   2) Bounded Q8_0 NoPE MQA ring KV (append + split-KV attention; 4096 rows ≈ 2.2 MiB!)
//   3) Fast 2-bit/4-bit Proxy Draft Head + Exact Top-64 Target LM Head Rescore + Softmax Confidence
//   4) Fused residual add + RMSNorm + dual-stream helper kernels

// DMTP-5 Q8_0 KV ring row: 256 K i8 + 256 V i8 + 16 half scales (8 K + 8 V) = 544 bytes/token (16-byte aligned!)
constexpr size_t DMTP_KV_Q8_BYTES = 544;

__global__ void dmtp_kv_ring_append_q8(
    byte_t *__restrict__ ring, const float *__restrict__ k, const float *__restrict__ v,
    int cap, const int *__restrict__ pos_ptr) {
    int tid = threadIdx.x; // 256 threads = 8 warps
    int w = tid >> 5, lane = tid & 31;
    int slot = (*pos_ptr) % cap;
    if (slot < 0) slot += cap;
    byte_t *row = ring + size_t(slot) * DMTP_KV_Q8_BYTES;
    half *sc = reinterpret_cast<half *>(row + 512);

    float kv = k[tid];
    float kd = mx(fabsf(kv)) / 127.f;
    half kdh = __float2half(kd);
    float kdf = float(kdh);
    int kq = kdf ? __float2int_rn(__fdiv_rn(kv, kdf)) : 0;
    kq = max(-127, min(127, kq));
    row[tid] = byte_t(int8_t(kq));
    if (!lane) sc[w] = kdh;

    float vv = v[tid];
    float vd = mx(fabsf(vv)) / 127.f;
    half vdh = __float2half(vd);
    float vdf = float(vdh);
    int vq = vdf ? __float2int_rn(__fdiv_rn(vv, vdf)) : 0;
    vq = max(-127, min(127, vq));
    row[256 + tid] = byte_t(int8_t(vq));
    if (!lane) sc[8 + w] = vdh;
}

// Indexer-free dense 16:1 MQA attention over bounded Q8_0 ring [pos_lo .. cur_pos] inclusive.
// Grid: (16 heads), block: 256 threads (8 warps). Online softmax (zero shared-mem length limit!).
__global__ void dmtp_mqa_ring_q8(
    const byte_t *__restrict__ ring, int cap, const int *__restrict__ pos_ptr,
    const float *__restrict__ q, float *__restrict__ out) {
    int h = blockIdx.x;
    int tid = threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    int cur = *pos_ptr;
    int start = max(0, cur - cap + 1);
    const float *qh = q + h * 256;

    __shared__ float s_m[8], s_l[8], s_o[8][256];
    float m_local = -1e30f;
    float l_local = 0.f;
    float o_reg[8] = {};
    for (int p = start + warp; p <= cur; p += 8) {
        int slot = p % cap;
        const byte_t *row = ring + size_t(slot) * DMTP_KV_Q8_BYTES;
        const half *sc = reinterpret_cast<const half *>(row + 512);
        float dot = 0.f;
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            dot += qh[g * 32 + lane] * float(int8_t(row[g * 32 + lane])) * float(sc[g]);
        }
        dot = sum(dot) * 0.0625f; // 1 / sqrt(256)
        float m_new = fmaxf(m_local, dot);
        float alpha = expf(m_local - m_new);
        float w_p = expf(dot - m_new);
        l_local = l_local * alpha + w_p;
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            float vv = float(int8_t(row[256 + g * 32 + lane])) * float(sc[8 + g]);
            o_reg[g] = o_reg[g] * alpha + w_p * vv;
        }
        m_local = m_new;
    }
    if (!lane) { s_m[warp] = m_local; s_l[warp] = l_local; }
#pragma unroll
    for (int g = 0; g < 8; ++g) s_o[warp][g * 32 + lane] = o_reg[g];
    __syncthreads();
    float gm = s_m[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) gm = fmaxf(gm, s_m[w]);
    float gl = 0.f, go = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.f) {
            float a = expf(s_m[w] - gm);
            gl += s_l[w] * a;
            go += s_o[w][tid] * a;
        }
    }
    out[h * 256 + tid] = (gl > 0.f) ? (go / gl) : 0.f;
}

// Resident-masked top-k router for DMTP-5: selects strictly from experts where res_mask[e] != 0.
// Zero PCIe misses during speculative drafting!
__global__ void dmtp_route_topk(
    const float *__restrict__ logit, const float *__restrict__ bias,
    const uint8_t *__restrict__ res_mask, int topk,
    int *__restrict__ ids, float *__restrict__ weights,
    const byte_t **__restrict__ slots,
    const byte_t *__restrict__ pool, size_t up_bytes, size_t dn_bytes,
    const int *__restrict__ exp_to_slot) {
    int lane = threadIdx.x; // 32 threads (1 warp)
    __shared__ float sc[512], raw[512];
    for (int i = lane; i < 512; i += 32) {
        float s = sig(logit[i]);
        raw[i] = s;
        float ok = (!res_mask || res_mask[i]) ? (s + (bias ? bias[i] : 0.f)) : -1e30f;
        sc[i] = ok;
    }
    __syncwarp();
    float wsum = 0.f;
    for (int k = 0; k < topk; ++k) {
        float best = -1e30f;
        int idx = 0;
        for (int i = lane; i < 512; i += 32) {
            float v = sc[i];
            if (v > best || (v == best && i < idx)) { best = v; idx = i; }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float bv = __shfl_xor_sync(0xffffffff, best, off);
            int bi = __shfl_xor_sync(0xffffffff, idx, off);
            if (bv > best || (bv == best && bi < idx)) { best = bv; idx = bi; }
        }
        if (!lane) {
            ids[k] = idx;
            float r = raw[idx];
            weights[k] = r;
            wsum += r;
            sc[idx] = -1e30f;
            int sl = exp_to_slot ? exp_to_slot[idx] : idx;
            const byte_t *base = pool + size_t(sl) * (up_bytes + dn_bytes);
            slots[k] = base;
            slots[k + K] = base + up_bytes;
        }
        __syncwarp();
    }
    if (!lane) {
        float scale = wsum > 0.f ? (3.16f / wsum) : 0.f;
        for (int k = 0; k < topk; ++k) weights[k] *= scale;
        for (int k = topk; k < K; ++k) { ids[k] = 0; weights[k] = 0.f; slots[k] = pool; slots[k + K] = pool + up_bytes; }
    }
}

__global__ void dmtp_res3_norm(
    const float *__restrict__ u1, const float *__restrict__ sh, const float *__restrict__ rt,
    const float *__restrict__ nw, float *__restrict__ out) {
    // 256 threads, E = 3072 = 12 * 256
    int tid = threadIdx.x;
    float vals[12], sq = 0.f;
#pragma unroll
    for (int c = 0; c < 12; ++c) {
        int i = c * 256 + tid;
        float v = u1[i] + sh[i] + rt[i];
        vals[c] = v;
        sq += v * v;
    }
    float f = rsqrtf(blocksum(sq) / float(E) + 1e-5f);
#pragma unroll
    for (int c = 0; c < 12; ++c) {
        int i = c * 256 + tid;
        out[i] = vals[c] * f * nw[i];
    }
}

// Fast 4-bit signed proxy draft head packing: 16 bytes weights per 32-element group + 1 fp16 scale.
// Stores rows for `n_vocab_sub` tokens (e.g. 32K base + 4K dynamic context ring).
// Wait: we use a lightweight 2-pass kernel over ANY target output.weight format:
//   Stage 1: pack selected vocab rows into Q4_0-like signed nibbles (18 B/32 -> 1.728 KiB/row, 32K rows = 54 MiB!)
//   Wait: to keep VRAM ultra-tight on 12 GB GPUs, we support WIZZA_NEMO_DMTP_PROXY=1 (2-bit/4-bit)
//   OR direct shortlisted target rows (`32K` rows = ~17 MiB in 2-bit sign+scale -> 1/8th of full 262K LM head!).
constexpr int DMTP_BASE_VOCAB = 32768;
constexpr int DMTP_CTX_SLOTS = 4096;
constexpr int DMTP_PROXY_ROWS = DMTP_BASE_VOCAB + DMTP_CTX_SLOTS;
constexpr int DMTP_ROW_BYTES_2B = (E / 32) * 10; // 96 groups * (8 bytes 2-bit + 2 bytes fp16 scale) = 960 B/row (~34 MiB for 36K!)

// Exact element decoder for target output.weight (handles BOTH row-major and tiled Q8_0/Q4_K/Q5_K/Q6_K!).
__device__ __forceinline__ float dmtp_decode_output_elem(const W &w, int tok, int i) {
    int r = w.row(tok);
    if (!w.tiled) {
        int blk_w = width(w.type);
        int n_blk = w.n / blk_w;
        int blk_bytes = w.bytes / n_blk;
        const byte_t *src_row = w.p + size_t(r) * w.bytes;
        int b = i / blk_w, off = i % blk_w;
        return coefficient(w.type, src_row + size_t(b) * blk_bytes, off, blk_w);
    }
    const int tile = r >> 5, lane_r = r & 31;
    const int blk = i >> 8, in_blk = i & 255;
    const int NB = w.n >> 8;
    if (w.type == 8) {
        // Tiled Q8_0: groups of 32 blocks (1024 elements) -> 1088 bytes per row-tile-group
        int grp_i = i >> 10, k32 = (i >> 5) & 31, off = i & 31;
        const byte_t *grp = w.p + size_t(r) * w.bytes + size_t(grp_i) * 1088;
        float d = float(reinterpret_cast<const half *>(grp)[k32]);
        const int8_t *q = reinterpret_cast<const int8_t *>(grp + 64) + (off >> 2) * 128 + k32 * 4 + (off & 3);
        return d * float(*q);
    } else if (w.type == 12) {
        const uint32_t *base = reinterpret_cast<const uint32_t *>(w.p) + (size_t(tile) * NB + blk) * 36 * 32 + lane_r;
        uint32_t hdr = __ldg(&base[0]);
        float sc_s = fp16_to_fp32(uint16_t(hdr)), mn_s = fp16_to_fp32(uint16_t(hdr >> 16));
        int g = in_blk >> 5, off = in_blk & 31;
        int p = g >> 1, sub = g & 1;
        uint8_t a, b;
        get_scale_min_k4_reg(g, __ldg(&base[32]), __ldg(&base[64]), __ldg(&base[96]), a, b);
        uint32_t q = __ldg(&base[(4 + 8 * p + (off >> 2)) * 32]);
        int v = int((q >> (8 * (off & 3) + 4 * sub)) & 15u);
        return (sc_s * float(a)) * float(v) - (mn_s * float(b));
    } else if (w.type == 13) {
        const uint32_t *base = reinterpret_cast<const uint32_t *>(w.p) + (size_t(tile) * NB + blk) * 44 * 32 + lane_r;
        uint32_t hdr = __ldg(&base[0]);
        float sc_s = fp16_to_fp32(uint16_t(hdr)), mn_s = fp16_to_fp32(uint16_t(hdr >> 16));
        int g = in_blk >> 5, off = in_blk & 31;
        int p = g >> 1, sub = g & 1;
        uint8_t a, b;
        get_scale_min_k4_reg(g, __ldg(&base[32]), __ldg(&base[64]), __ldg(&base[96]), a, b);
        uint32_t lo = __ldg(&base[(12 + 8 * p + (off >> 2)) * 32]);
        uint32_t hi = __ldg(&base[(4 + (off >> 2)) * 32]);
        int v = int((lo >> (8 * (off & 3) + 4 * sub)) & 15u) | (int((hi >> (8 * (off & 3) + g)) & 1u) << 4);
        return (sc_s * float(a)) * float(v) - (mn_s * float(b));
    } else if (w.type == 14) {
        const byte_t *blk_ptr = w.p + (size_t(tile) * NB + blk) * 6720;
        const uint32_t *base = reinterpret_cast<const uint32_t *>(blk_ptr) + lane_r;
        float sc_s = fp16_to_fp32(__ldg(reinterpret_cast<const uint16_t *>(blk_ptr + 6656) + lane_r));
        int g = in_blk >> 5, off = in_blk & 31;
        int hf = g >> 2, t_sub = g & 3;
        uint32_t sc32 = __ldg(&base[(48 + 2 * hf + (t_sub >> 1)) * 32]);
        unsigned sc16 = (t_sub & 1) ? (sc32 >> 16) : (sc32 & 0xffffu);
        float d = sc_s * float((off < 16) ? int8_t(sc16 & 255u) : int8_t(sc16 >> 8));
        uint32_t lo = __ldg(&base[(hf * 16 + (t_sub & 1) * 8 + (off >> 2)) * 32]);
        uint32_t hi = __ldg(&base[(32 + hf * 8 + (off >> 2)) * 32]);
        int v = int((lo >> (8 * (off & 3) + 4 * (t_sub >> 1))) & 15u) |
                (int((hi >> (8 * (off & 3) + 2 * t_sub)) & 3u) << 4);
        return d * float(v - 32);
    }
    return 0.f;
}

__global__ void dmtp_pack_proxy_rows_2b(
    W w, const int *__restrict__ row_ids, int n_rows, byte_t *__restrict__ dst) {
    int r_idx = blockIdx.x;
    if (r_idx >= n_rows) return;
    int tok = row_ids ? row_ids[r_idx] : r_idx;
    if (tok < 0 || tok >= V) return;
    int tid = threadIdx.x; // 128 threads = 4 warps looping over 96 groups
    int warp = tid >> 5, lane = tid & 31;
    byte_t *out_row = dst + size_t(r_idx) * DMTP_ROW_BYTES_2B;
    // Exact decode via dmtp_decode_output_elem into 2-bit symmetric levels {-3,-1,+1,+3} * scale
    for (int g = warp; g < E / 32; g += 4) {
        int i = g * 32 + lane;
        float v = dmtp_decode_output_elem(w, tok, i);
        float amax = mx(fabsf(v));
        float sc = amax / 3.f;
        half sch = __float2half(sc);
        float scf = float(sch);
        int q = (scf > 0.f) ? __float2int_rn((v / scf + 3.f) * 0.5f) : 1;
        q = max(0, min(3, q));
        unsigned pack = unsigned(q) << (2 * (lane & 3));
        pack |= __shfl_xor_sync(0xffffffff, pack, 1);
        pack |= __shfl_xor_sync(0xffffffff, pack, 2);
        byte_t *gp = out_row + g * 10;
        if ((lane & 3) == 0) gp[2 + (lane >> 2)] = byte_t(pack & 255u);
        if (!lane) *reinterpret_cast<half *>(gp) = sch;
    }
}

// Stage 1: Scan 36K 2-bit proxy rows against normalized hidden state h[E] -> block top-1/top-2 -> top-64 candidates!
__global__ void dmtp_proxy_scan_2b(
    const byte_t *__restrict__ proxy, const int *__restrict__ vocab_ids, int n_rows,
    const float *__restrict__ h, float *__restrict__ cand_scores, int *__restrict__ cand_ids) {
    // 1 warp per row? Grid = (n_rows + 3) / 4, block = 128 -> or persistent 256 blocks keeping top-1 per block!
    // Persistent 64 blocks: each block emits its best token into cand_scores[blockIdx.x], cand_ids[blockIdx.x]!
    int bid = blockIdx.x;
    int tid = threadIdx.x; // 128 = 4 warps
    int warp = tid >> 5, lane = tid & 31;
    float best_v = -1e30f;
    int best_id = 0;
    for (int r = bid * 4 + warp; r < n_rows; r += gridDim.x * 4) {
        int tok = vocab_ids[r];
        if (tok < 0) continue;
        const byte_t *row = proxy + size_t(r) * DMTP_ROW_BYTES_2B;
        float acc = 0.f;
        for (int g = lane; g < E / 32; g += 32) {
            const byte_t *gp = row + g * 10;
            float sc = float(*reinterpret_cast<const half *>(gp));
            const float *hg = h + g * 32;
            float gs = 0.f;
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                unsigned byte_v = gp[2 + b];
                gs += hg[b * 4 + 0] * float(int((byte_v >> 0) & 3) * 2 - 3);
                gs += hg[b * 4 + 1] * float(int((byte_v >> 2) & 3) * 2 - 3);
                gs += hg[b * 4 + 2] * float(int((byte_v >> 4) & 3) * 2 - 3);
                gs += hg[b * 4 + 3] * float(int((byte_v >> 6) & 3) * 2 - 3);
            }
            acc = fmaf(sc, gs, acc);
        }
        acc = sum(acc);
        if (!lane && acc > best_v) { best_v = acc; best_id = tok; }
    }
    __shared__ float s_v[4];
    __shared__ int s_i[4];
    if (!lane) { s_v[warp] = best_v; s_i[warp] = best_id; }
    __syncthreads();
    if (!tid) {
        float mv = s_v[0]; int mi = s_i[0];
        for (int w = 1; w < 4; ++w) if (s_v[w] > mv) { mv = s_v[w]; mi = s_i[w]; }
        cand_scores[bid] = mv;
        cand_ids[bid] = mi;
    }
}

// Stage 2: Exact dot-product rescore of <=64 candidates against full target output.weight + confidence prob.
__global__ void dmtp_rescore_exact(
    W w, const float *__restrict__ h, const int *__restrict__ cand_ids, int n_cand,
    int *__restrict__ out_tok, float *__restrict__ out_prob) {
    // 1 block of 256 threads (8 warps); each warp scores n_cand/8 rows exactly!
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __shared__ float sc[64];
    __shared__ int ids[64];
    for (int c = warp; c < n_cand; c += 8) {
        int tok = cand_ids[c];
        float v = -1e30f;
        if (tok >= 0 && tok < V) {
            float acc = 0.f;
            for (int i = lane; i < w.n; i += 32) {
                acc = fmaf(h[i], dmtp_decode_output_elem(w, tok, i), acc);
            }
            v = sum(acc);
        }
        if (!lane) { sc[c] = v; ids[c] = tok; }
    }
    __syncthreads();
    if (!threadIdx.x) {
        float best = sc[0]; int bi = 0;
        for (int c = 1; c < n_cand; ++c) if (sc[c] > best) { best = sc[c]; bi = c; }
        float den = 0.f;
        for (int c = 0; c < n_cand; ++c) if (sc[c] > -1e20f) den += expf(sc[c] - best);
        *out_tok = ids[bi];
        *out_prob = den > 0.f ? (1.f / den) : 0.f;
    }
}

__global__ void dmtp_split_eh_cols(
    const byte_t *__restrict__ src, int row_bytes, byte_t *__restrict__ dst_e, byte_t *__restrict__ dst_h) {
    // Splits [E, 2*E] row-major weight matrix into two [E, E] halves (half_bytes = row_bytes / 2).
    int r = blockIdx.x;
    int half_b = row_bytes / 2;
    const byte_t *sr = src + size_t(r) * row_bytes;
    byte_t *de = dst_e + size_t(r) * half_b;
    byte_t *dh = dst_h + size_t(r) * half_b;
    for (int i = threadIdx.x; i < half_b; i += blockDim.x) {
        de[i] = sr[i];
        dh[i] = sr[half_b + i];
    }
}
