#pragma once
// Wizza Native Muse Glimmer 30B — Lock-Free Zero-NCCL Tensor Parallelism (TP=2).
// Reuses runtime/src/transport/tp_allreduce.cuh across ALL RTX GPUs (SM 75..121+).
// For Dense 100% Muse 30B:
//   - Q/K/V split 50/50 across GPU0 & GPU1 (each card computes 16 Q / 1 KV head)
//   - O projection row-sharded -> k_wizza_tp2_ar_f32 (single P2P/pinned barrier)
//   - FFN gate/up column-sharded -> local SwiGLU -> FFN down row-sharded -> k_wizza_tp2_ar_f32
//   - Supports BOTH verified P2P VRAM mailbox (kPeer) and mapped pinned host mailbox (kPinned).
#include "../runtime/src/transport/tp_allreduce.cuh"
#include "../runtime/src/transport/peer_experts.cuh"

namespace muse_tp {

struct MuseTp2Config {
    bool enabled = false;
    int dev0 = 0;
    int dev1 = 1;
    int rank = 0;
    wizza::tp::Tp2Mailbox mailbox;
    double peer_gbps = 0.0;

    bool init(int d0, int d1, bool allow_p2p = true) {
        release();
        int n_dev = 0;
        if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 2 || d0 == d1 ||
            d0 < 0 || d0 >= n_dev || d1 < 0 || d1 >= n_dev) {
            cudaGetLastError();
            return false;
        }
        if (allow_p2p) {
            auto lk = wizza::core_v3::verify_peer_link(d0, d1, 4.0);
            peer_gbps = lk.measured_gbps;
            allow_p2p = lk.p2p_verified;
        }
        dev0 = d0;
        dev1 = d1;
        if (!mailbox.init(dev0, dev1, allow_p2p)) return false;
        enabled = true;
        return true;
    }

    void allreduce(int r, int T, int cols, const float *in_f32, float *out_f32, cudaStream_t s) {
        if (!enabled) return;
        mailbox.launch_ar(r, T, cols, in_f32, out_f32, s);
    }

    void release() {
        mailbox.release();
        enabled = false;
        peer_gbps = 0.0;
    }

    ~MuseTp2Config() { release(); }
};

// Deterministic loopback self-test verifying 0-bit IEEE-754 commutative AllReduce accuracy
// across 2 concurrent CUDA streams (works on single-GPU dev machines AND multi-GPU hosts).
inline int run_tp2_loopback_probe(int T, int cols, float *max_err_out) {
    if (T < 1 || T > wizza::tp::kFastMaxT || cols < 4 || cols > wizza::tp::kFastMaxCols || (cols & 3) != 0)
        return -1;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return -2;
    wizza::tp::Tp2Mailbox mb;
    if (!mb.init(dev, dev, false /*kPinned loopback*/)) return -3;

    cudaStream_t s0{}, s1{};
    cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking);
    cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking);

    const size_t n = size_t(T) * size_t(cols);
    std::vector<float> ha(n), hb(n), ho0(n, 0.f), ho1(n, 0.f);
    for (size_t i = 0; i < n; ++i) {
        ha[i] = float(int((i * 37) % 1001) - 500) * 0.01f;
        hb[i] = float(int((i * 53) % 997) - 498) * 0.01f;
    }
    float *da = nullptr, *db = nullptr, *do0 = nullptr, *do1 = nullptr;
    cudaMalloc(&da, n * 4); cudaMalloc(&db, n * 4);
    cudaMalloc(&do0, n * 4); cudaMalloc(&do1, n * 4);
    cudaMemcpyAsync(da, ha.data(), n * 4, cudaMemcpyHostToDevice, s0);
    cudaMemcpyAsync(db, hb.data(), n * 4, cudaMemcpyHostToDevice, s1);

    mb.launch_ar(0, T, cols, da, do0, s0);
    mb.launch_ar(1, T, cols, db, do1, s1);
    cudaStreamSynchronize(s0);
    cudaStreamSynchronize(s1);
    cudaMemcpy(ho0.data(), do0, n * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(ho1.data(), do1, n * 4, cudaMemcpyDeviceToHost);

    float max_err = 0.f;
    bool bit_exact_ranks = (std::memcmp(ho0.data(), ho1.data(), n * 4) == 0);
    for (size_t i = 0; i < n; ++i) {
        float ref = ha[i] + hb[i];
        float e = std::fabs(ho0[i] - ref);
        if (e > max_err) max_err = e;
    }
    uint32_t st_val = mb.h_status ? *mb.h_status : 0;
    cudaFree(da); cudaFree(db); cudaFree(do0); cudaFree(do1);
    cudaStreamDestroy(s0); cudaStreamDestroy(s1);
    mb.release();
    if (max_err_out) *max_err_out = max_err;
    if (st_val != 0) return -4;
    if (!bit_exact_ranks) return -5;
    return (max_err == 0.f) ? 0 : -6;
}

// Full 2-rank weight-sharded Transformer layer probe (Q/K/V/Gate/FFN_gate/FFN_up col-sharded,
// O/FFN_down row-sharded + real Tp2Mailbox AllReduce) verified vs single-GPU unsharded reference!
__global__ void tp2_gemm_f32(const float *W, const float *X, float *Y, int m, int n, int T, int x_pitch, int y_pitch) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (col >= m || t >= T) return;
    const float *wr = W + size_t(col) * n;
    const float *xr = X + size_t(t) * x_pitch;
    float s = 0.f;
    for (int k = 0; k < n; ++k) s += wr[k] * xr[k];
    Y[size_t(t) * y_pitch + col] = s;
}
__global__ void tp2_silu_mul(const float *g, const float *u, float *o, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float gv = g[i];
        o[i] = (gv / (1.f + expf(-gv))) * u[i];
    }
}
__global__ void tp2_add_f32(float *dst, const float *src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}
__global__ void tp2_gqa_causal_attn(const float *Q, const float *K, const float *V, float *O,
                                           int T, int n_head, int n_kv, int hd, int q_pitch, int kv_pitch) {
    int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    if (d >= hd) return;
    int kv = h / (n_head / n_kv);
    float scale = rsqrtf(float(hd));
    float m = -1e30f, l = 0.f, acc = 0.f;
    for (int s = 0; s <= t; ++s) {
        float dot = 0.f;
        for (int j = 0; j < hd; ++j)
            dot += Q[size_t(t) * q_pitch + h * hd + j] * K[size_t(s) * kv_pitch + kv * hd + j];
        dot *= scale;
        float nm = fmaxf(m, dot);
        float a = expf(m - nm), w = expf(dot - nm);
        l = l * a + w;
        acc = acc * a + w * V[size_t(s) * kv_pitch + kv * hd + d];
        m = nm;
    }
    O[size_t(t) * q_pitch + h * hd + d] = (l > 0.f) ? (acc / l) : 0.f;
}

inline int run_tp2_layer_probe(int T, int n_embd, int n_ff, int n_head, int n_head_kv, int hd, float *max_err_out) {
    if (T < 1 || T > wizza::tp::kFastMaxT || n_embd < 8 || (n_embd & 3) != 0 ||
        n_embd > wizza::tp::kFastMaxCols || (n_head & 1) || (n_head_kv & 1) || (n_ff & 1))
        return -1;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return -2;
    wizza::tp::Tp2Mailbox mb;
    if (!mb.init(dev, dev, false)) return -3;

    const int q_dim = n_head * hd, kv_dim = n_head_kv * hd;
    const int q_loc = q_dim / 2, kv_loc = kv_dim / 2, ff_loc = n_ff / 2;
    auto mk = [](int rows, int cols, int seed) {
        std::vector<float> v(size_t(rows) * cols);
        for (size_t i = 0; i < v.size(); ++i)
            v[i] = float(int((i * seed + 17) % 101) - 50) * 0.004f;
        return v;
    };
    auto hX = mk(T, n_embd, 31);
    auto hWq = mk(q_dim, n_embd, 13), hWk = mk(kv_dim, n_embd, 19), hWv = mk(kv_dim, n_embd, 23);
    auto hWo = mk(n_embd, q_dim, 29), hFg = mk(n_ff, n_embd, 37), hFu = mk(n_ff, n_embd, 41), hFd = mk(n_embd, n_ff, 43);

    auto slice_rows = [](const std::vector<float> &W, int cols, int r0, int nr) {
        return std::vector<float>(W.begin() + size_t(r0) * cols, W.begin() + size_t(r0 + nr) * cols);
    };
    auto slice_cols = [](const std::vector<float> &W, int rows, int cols, int c0, int nc) {
        std::vector<float> out(size_t(rows) * nc);
        for (int r = 0; r < rows; ++r)
            std::memcpy(out.data() + size_t(r) * nc, W.data() + size_t(r) * cols + c0, size_t(nc) * 4);
        return out;
    };
    auto up = [](const std::vector<float> &h) {
        float *d = nullptr;
        cudaMalloc(&d, h.size() * 4);
        cudaMemcpy(d, h.data(), h.size() * 4, cudaMemcpyHostToDevice);
        return d;
    };
    auto zbuf = [](size_t n) {
        float *d = nullptr;
        cudaMalloc(&d, n * 4);
        cudaMemset(d, 0, n * 4);
        return d;
    };

    // Single-GPU unsharded reference
    float *dX = up(hX), *dRefH = up(hX), *dQ = zbuf(size_t(T) * q_dim), *dK = zbuf(size_t(T) * kv_dim);
    float *dV = zbuf(size_t(T) * kv_dim), *dA = zbuf(size_t(T) * q_dim), *dO = zbuf(size_t(T) * n_embd);
    float *dG = zbuf(size_t(T) * n_ff), *dU = zbuf(size_t(T) * n_ff);
    float *dWq = up(hWq), *dWk = up(hWk), *dWv = up(hWv), *dWo = up(hWo);
    float *dFg = up(hFg), *dFu = up(hFu), *dFd = up(hFd);
    tp2_gemm_f32<<<dim3((q_dim + 127) / 128, T), 128>>>(dWq, dRefH, dQ, q_dim, n_embd, T, n_embd, q_dim);
    tp2_gemm_f32<<<dim3((kv_dim + 127) / 128, T), 128>>>(dWk, dRefH, dK, kv_dim, n_embd, T, n_embd, kv_dim);
    tp2_gemm_f32<<<dim3((kv_dim + 127) / 128, T), 128>>>(dWv, dRefH, dV, kv_dim, n_embd, T, n_embd, kv_dim);
    tp2_gqa_causal_attn<<<dim3(n_head, T), hd>>>(dQ, dK, dV, dA, T, n_head, n_head_kv, hd, q_dim, kv_dim);
    tp2_gemm_f32<<<dim3((n_embd + 127) / 128, T), 128>>>(dWo, dA, dO, n_embd, q_dim, T, q_dim, n_embd);
    tp2_add_f32<<<(T * n_embd + 127) / 128, 128>>>(dRefH, dO, T * n_embd);
    tp2_gemm_f32<<<dim3((n_ff + 127) / 128, T), 128>>>(dFg, dRefH, dG, n_ff, n_embd, T, n_embd, n_ff);
    tp2_gemm_f32<<<dim3((n_ff + 127) / 128, T), 128>>>(dFu, dRefH, dU, n_ff, n_embd, T, n_embd, n_ff);
    tp2_silu_mul<<<(T * n_ff + 127) / 128, 128>>>(dG, dU, dG, T * n_ff);
    tp2_gemm_f32<<<dim3((n_embd + 127) / 128, T), 128>>>(dFd, dG, dO, n_embd, n_ff, T, n_ff, n_embd);
    tp2_add_f32<<<(T * n_embd + 127) / 128, 128>>>(dRefH, dO, T * n_embd);
    cudaDeviceSynchronize();
    std::vector<float> hRef(size_t(T) * n_embd);
    cudaMemcpy(hRef.data(), dRefH, hRef.size() * 4, cudaMemcpyDeviceToHost);

    // 2-rank sharded concurrent execution with REAL Tp2Mailbox AllReduce
    cudaStream_t st[2]{};
    cudaStreamCreateWithFlags(&st[0], cudaStreamNonBlocking);
    cudaStreamCreateWithFlags(&st[1], cudaStreamNonBlocking);
    struct RankBufs { float *H, *Q, *K, *V, *A, *O, *G, *U, *Wq, *Wk, *Wv, *Wo, *Fg, *Fu, *Fd; } rb[2];
    for (int r = 0; r < 2; ++r) {
        rb[r].H = up(hX);
        rb[r].Q = zbuf(size_t(T) * q_loc); rb[r].K = zbuf(size_t(T) * kv_loc); rb[r].V = zbuf(size_t(T) * kv_loc);
        rb[r].A = zbuf(size_t(T) * q_loc); rb[r].O = zbuf(size_t(T) * n_embd);
        rb[r].G = zbuf(size_t(T) * ff_loc); rb[r].U = zbuf(size_t(T) * ff_loc);
        rb[r].Wq = up(slice_rows(hWq, n_embd, r * q_loc, q_loc));
        rb[r].Wk = up(slice_rows(hWk, n_embd, r * kv_loc, kv_loc));
        rb[r].Wv = up(slice_rows(hWv, n_embd, r * kv_loc, kv_loc));
        rb[r].Wo = up(slice_cols(hWo, n_embd, q_dim, r * q_loc, q_loc));
        rb[r].Fg = up(slice_rows(hFg, n_embd, r * ff_loc, ff_loc));
        rb[r].Fu = up(slice_rows(hFu, n_embd, r * ff_loc, ff_loc));
        rb[r].Fd = up(slice_cols(hFd, n_embd, n_ff, r * ff_loc, ff_loc));
    }
    for (int r = 0; r < 2; ++r) {
        auto &b = rb[r]; auto s = st[r];
        tp2_gemm_f32<<<dim3((q_loc + 127) / 128, T), 128, 0, s>>>(b.Wq, b.H, b.Q, q_loc, n_embd, T, n_embd, q_loc);
        tp2_gemm_f32<<<dim3((kv_loc + 127) / 128, T), 128, 0, s>>>(b.Wk, b.H, b.K, kv_loc, n_embd, T, n_embd, kv_loc);
        tp2_gemm_f32<<<dim3((kv_loc + 127) / 128, T), 128, 0, s>>>(b.Wv, b.H, b.V, kv_loc, n_embd, T, n_embd, kv_loc);
        tp2_gqa_causal_attn<<<dim3(n_head / 2, T), hd, 0, s>>>(b.Q, b.K, b.V, b.A, T, n_head / 2, n_head_kv / 2, hd, q_loc, kv_loc);
        tp2_gemm_f32<<<dim3((n_embd + 127) / 128, T), 128, 0, s>>>(b.Wo, b.A, b.O, n_embd, q_loc, T, q_loc, n_embd);
        mb.launch_ar(r, T, n_embd, b.O, b.O, s);
        tp2_add_f32<<<(T * n_embd + 127) / 128, 128, 0, s>>>(b.H, b.O, T * n_embd);
        tp2_gemm_f32<<<dim3((ff_loc + 127) / 128, T), 128, 0, s>>>(b.Fg, b.H, b.G, ff_loc, n_embd, T, n_embd, ff_loc);
        tp2_gemm_f32<<<dim3((ff_loc + 127) / 128, T), 128, 0, s>>>(b.Fu, b.H, b.U, ff_loc, n_embd, T, n_embd, ff_loc);
        tp2_silu_mul<<<(T * ff_loc + 127) / 128, 128, 0, s>>>(b.G, b.U, b.G, T * ff_loc);
        tp2_gemm_f32<<<dim3((n_embd + 127) / 128, T), 128, 0, s>>>(b.Fd, b.G, b.O, n_embd, ff_loc, T, ff_loc, n_embd);
        mb.launch_ar(r, T, n_embd, b.O, b.O, s);
        tp2_add_f32<<<(T * n_embd + 127) / 128, 128, 0, s>>>(b.H, b.O, T * n_embd);
    }
    cudaStreamSynchronize(st[0]);
    cudaStreamSynchronize(st[1]);
    std::vector<float> ho0(hRef.size()), ho1(hRef.size());
    cudaMemcpy(ho0.data(), rb[0].H, ho0.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(ho1.data(), rb[1].H, ho1.size() * 4, cudaMemcpyDeviceToHost);

    float max_err = 0.f;
    for (size_t i = 0; i < hRef.size(); ++i) max_err = std::fmax(max_err, std::fabs(ho0[i] - hRef[i]));
    bool bit_exact = (std::memcmp(ho0.data(), ho1.data(), ho0.size() * 4) == 0);
    if (max_err_out) *max_err_out = max_err;

    for (auto p : {dX, dRefH, dQ, dK, dV, dA, dO, dG, dU, dWq, dWk, dWv, dWo, dFg, dFu, dFd}) cudaFree(p);
    for (int r = 0; r < 2; ++r) {
        auto &b = rb[r];
        for (auto p : {b.H, b.Q, b.K, b.V, b.A, b.O, b.G, b.U, b.Wq, b.Wk, b.Wv, b.Wo, b.Fg, b.Fu, b.Fd}) cudaFree(p);
        cudaStreamDestroy(st[r]);
    }
    mb.release();
    if (!bit_exact) return -5;
    return (max_err < 1e-4f) ? 0 : -6;
}

} // namespace muse_tp
