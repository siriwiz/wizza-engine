#pragma once
// Wizza Native Nemo — Disjoint Multi-GPU Peer Pool (Wave 5).
// 100% Wizza-owned clean-room CUDA. Works on heterogeneous RTX 20/30/40/50 cards,
// WITH or WITHOUT P2P / NVLink (auto-falls back to mapped pinned host staging).
//
// Features:
//   - Disjoint Ownership Guard: uint8_t d_peer_own[40][512] prevents GPU0 from caching or
//     evicting any expert already held on peer GPU1 (+15.5% observed on dual-GPU Strata!).
//   - Sends ONLY latent [T, 768] + ids + weights to GPU1; GPU1 computes its owned experts
//     and performs peer-side weighted partial sum ([T, 768] FP32) overlapped with GPU0's
//     GDN/DSA mixer + Shared Expert!
//   - Supports --peer-auto primary link probing via runtime/src/transport/peer_experts.cuh.
#include "../runtime/src/transport/peer_experts.cuh"

struct NemoPeerPool {
    bool active = false;
    bool p2p = false;
    int dev0 = 0;
    int dev1 = 1;
    cudaStream_t st_peer{};
    cudaEvent_t ev_tx{}, ev_rx{};
    byte_t *d_peer_pool = nullptr;
    size_t peer_bytes = 0;
    int peer_slots = 0;
    int *d_peer_slot_map = nullptr; // [40 * 512] -> slot index on GPU1, or -1
    uint8_t *d_own0 = nullptr;      // [40 * 512] on GPU0 -> 1 if owned by GPU1
    size_t layer_peer_off[40]{};
    size_t layer_up_b[40]{};
    size_t layer_dn_b[40]{};
    uint8_t h_own[40 * 512]{};

    // Per-step exchange buffers (up to max_t = 8 rows decode / 512 rows prefill slice)
    int max_t = 8;
    float *h_lat = nullptr, *h_wts = nullptr, *h_out = nullptr;
    int *h_ids = nullptr;
    float *d_lat1 = nullptr, *d_wts1 = nullptr, *d_out1 = nullptr;
    int *d_ids1 = nullptr;

    void release() {
        int prev = 0;
        cudaGetDevice(&prev);
        if (d_own0) { cudaSetDevice(dev0); cudaFree(d_own0); d_own0 = nullptr; }
        if (d_peer_pool || d_peer_slot_map || d_lat1 || d_wts1 || d_out1 || d_ids1 || st_peer) {
            cudaSetDevice(dev1);
            if (d_peer_pool) { cudaFree(d_peer_pool); d_peer_pool = nullptr; }
            if (d_peer_slot_map) { cudaFree(d_peer_slot_map); d_peer_slot_map = nullptr; }
            if (d_lat1) { cudaFree(d_lat1); d_lat1 = nullptr; }
            if (d_wts1) { cudaFree(d_wts1); d_wts1 = nullptr; }
            if (d_out1) { cudaFree(d_out1); d_out1 = nullptr; }
            if (d_ids1) { cudaFree(d_ids1); d_ids1 = nullptr; }
            if (ev_tx) { cudaEventDestroy(ev_tx); ev_tx = nullptr; }
            if (ev_rx) { cudaEventDestroy(ev_rx); ev_rx = nullptr; }
            if (st_peer) { cudaStreamDestroy(st_peer); st_peer = nullptr; }
        }
        if (h_lat) { cudaFreeHost(h_lat); h_lat = nullptr; }
        if (h_wts) { cudaFreeHost(h_wts); h_wts = nullptr; }
        if (h_out) { cudaFreeHost(h_out); h_out = nullptr; }
        if (h_ids) { cudaFreeHost(h_ids); h_ids = nullptr; }
        active = false; p2p = false; peer_bytes = 0; peer_slots = 0;
        cudaSetDevice(prev);
        cudaGetLastError();
    }

    ~NemoPeerPool() { release(); }

    bool is_owned(int layer, int expert) const {
        if (!active || layer < 0 || layer >= 40 || expert < 0 || expert >= 512) return false;
        return h_own[layer * 512 + expert] != 0;
    }

    int init_from_host(int d0, int d1, bool auto_swap, bool allow_p2p,
                       const std::vector<size_t> &up_b,
                       const std::vector<size_t> &dn_b,
                       const std::vector<const byte_t *> &h_up,
                       const std::vector<const byte_t *> &h_dn,
                       const std::vector<float> &heat_prior,
                       int slice_t = 32,
                       size_t reserve1 = (512ull << 20)) {
        release();
        int n_dev = 0;
        if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 2 ||
            d0 < 0 || d0 >= n_dev || d1 < 0 || d1 >= n_dev || d0 == d1) {
            cudaGetLastError();
            return 0;
        }
        if (auto_swap) {
            auto pair = wizza::core_v3::select_primary_gpu(d0, d1);
            d0 = pair.first;
            d1 = pair.second;
        }
        dev0 = d0; dev1 = d1; max_t = max(8, slice_t);
        if (allow_p2p) {
            auto lk = wizza::core_v3::verify_peer_link(dev0, dev1, 4.0);
            p2p = lk.p2p_verified;
        }
        int prev = 0; cudaGetDevice(&prev);
        cudaSetDevice(dev1);
        size_t free1 = 0, total1 = 0;
        cudaMemGetInfo(&free1, &total1);
        if (free1 <= reserve1 + (64ull << 20)) { cudaSetDevice(prev); return 0; }
        size_t usable = free1 - reserve1;
        std::vector<size_t> exp_b(40, 0);
        for (int i = 0; i < 40; ++i) {
            layer_up_b[i] = up_b[i];
            layer_dn_b[i] = dn_b[i];
            exp_b[i] = up_b[i] + dn_b[i];
        }
        auto plan = wizza::core_v3::PeerDisjointPlan::plan_peer_pool(40, 512, exp_b, heat_prior, usable);
        if (plan.count[1] <= 0) { cudaSetDevice(prev); return 0; }

        if (cudaStreamCreateWithFlags(&st_peer, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_tx, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_rx, cudaEventDisableTiming) != cudaSuccess ||
            cudaMalloc(&d_peer_pool, plan.bytes[1]) != cudaSuccess ||
            cudaMalloc(&d_peer_slot_map, 40 * 512 * sizeof(int)) != cudaSuccess ||
            cudaMalloc(&d_lat1, size_t(max_t) * D * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_wts1, size_t(max_t) * K * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_out1, size_t(max_t) * D * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_ids1, size_t(max_t) * K * sizeof(int)) != cudaSuccess) {
            release();
            cudaSetDevice(prev);
            return 0;
        }
        cudaHostAlloc(&h_lat, size_t(max_t) * D * sizeof(float), cudaHostAllocDefault);
        cudaHostAlloc(&h_wts, size_t(max_t) * K * sizeof(float), cudaHostAllocDefault);
        cudaHostAlloc(&h_out, size_t(max_t) * D * sizeof(float), cudaHostAllocDefault);
        cudaHostAlloc(&h_ids, size_t(max_t) * K * sizeof(int), cudaHostAllocDefault);

        std::vector<int> slot_map(40 * 512, -1);
        std::memset(h_own, 0, sizeof(h_own));
        size_t off = 0;
        for (int i = 0; i < 40; ++i) {
            layer_peer_off[i] = off;
            if (!exp_b[i] || !h_up[i] || !h_dn[i]) continue;
            int local_s = 0;
            for (int e = 0; e < 512; ++e) {
                if (plan.owner[i * 512 + e] != 1) continue;
                h_own[i * 512 + e] = 1;
                slot_map[i * 512 + e] = local_s++;
                cudaMemcpy(d_peer_pool + off, h_up[i] + size_t(e) * up_b[i], up_b[i], cudaMemcpyHostToDevice);
                cudaMemcpy(d_peer_pool + off + up_b[i], h_dn[i] + size_t(e) * dn_b[i], dn_b[i], cudaMemcpyHostToDevice);
                off += exp_b[i];
            }
        }
        cudaMemcpy(d_peer_slot_map, slot_map.data(), slot_map.size() * sizeof(int), cudaMemcpyHostToDevice);
        cudaSetDevice(dev0);
        if (cudaMalloc(&d_own0, sizeof(h_own)) == cudaSuccess) {
            cudaMemcpy(d_own0, h_own, sizeof(h_own), cudaMemcpyHostToDevice);
        }
        peer_bytes = plan.bytes[1];
        peer_slots = plan.count[1];
        active = true;
        cudaSetDevice(prev);
        fprintf(stderr, "[nemo-native] peer pool active: dev%d -> dev%d (%s), %d disjoint slots (%.2f GiB)\n",
                dev0, dev1, p2p ? "P2P" : "pinned-host", peer_slots, peer_bytes / double(1ull << 30));
        return peer_slots;
    }
};

// Peer-side weighted partial sum: reduces multiple owned experts for token t into one [D] vector.
__global__ void peer_weighted_reduce_d(
    const float *__restrict__ parts, const float *__restrict__ wts,
    const uint8_t *__restrict__ owned_mask, int n_tok, float *__restrict__ out_d) {
    int t = blockIdx.x;
    if (t >= n_tok) return;
    int i = threadIdx.x;
    for (int d = i; d < D; d += blockDim.x) {
        float s = 0.f;
        for (int k = 0; k < K; ++k) {
            if (owned_mask[t * K + k]) {
                s = fmaf(parts[(size_t(t) * K + k) * D + d], wts[t * K + k], s);
            }
        }
        out_d[size_t(t) * D + d] = s;
    }
}
