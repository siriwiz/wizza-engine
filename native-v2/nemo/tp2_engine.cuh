#pragma once
// Wizza Native Nemo — Lock-Free TP=2 + Disjoint EP=2 Engine Hooks (Wave 5).
// Reuses runtime/src/transport/tp_allreduce.cuh (Zero NCCL, SM 75..121+).
//   - k_wizza_tp2_ar_f32: single tensor (cols <= 4096)
//   - k_wizza_tp2_ar_dual_f32: fused ShortcutMoE Mixer [T, 3072] + EP-2 Routed [T, 768]
//   - Loopback probe validates 0-bit IEEE-754 commutative AllReduce on single or dual GPUs.
#include "../runtime/src/transport/tp_allreduce.cuh"
#include "../runtime/src/transport/peer_experts.cuh"

struct NemoTp2 {
    bool enabled = false;
    int dev0 = 0, dev1 = 1;
    wizza::tp::Tp2Mailbox mailbox;
    wizza::core_v3::PeerDisjointPlan ep2_plan;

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
            allow_p2p = lk.p2p_verified;
        }
        dev0 = d0; dev1 = d1;
        if (!mailbox.init(dev0, dev1, allow_p2p)) return false;
        enabled = true;
        return true;
    }

    void release() {
        mailbox.release();
        enabled = false;
    }

    ~NemoTp2() { release(); }
};

inline int nemo_tp2_loopback_probe(int T, int cols_a, int cols_b, int *out_ok, float *out_max_err) {
    if (T < 1 || T > wizza::tp::kFastMaxT || cols_a < 4 || cols_b < 0 ||
        cols_a + cols_b > wizza::tp::kFastMaxCols || ((cols_a | cols_b) & 3) != 0)
        return -1;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return -2;
    wizza::tp::Tp2Mailbox mb;
    if (!mb.init(dev, dev, false)) return -3;
    cudaStream_t s0{}, s1{};
    cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking);
    cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking);

    const size_t na = size_t(T) * size_t(cols_a);
    const size_t nb = size_t(T) * size_t(cols_b);
    std::vector<float> ha0(na), ha1(na), hoa0(na), hoa1(na);
    std::vector<float> hb0(nb), hb1(nb), hob0(nb), hob1(nb);
    for (size_t i = 0; i < na; ++i) {
        ha0[i] = float(int((i * 41) % 991) - 495) * 0.005f;
        ha1[i] = float(int((i * 67) % 983) - 491) * 0.005f;
    }
    for (size_t i = 0; i < nb; ++i) {
        hb0[i] = float(int((i * 29) % 887) - 443) * 0.005f;
        hb1[i] = float(int((i * 59) % 881) - 440) * 0.005f;
    }
    float *da0 = nullptr, *da1 = nullptr, *doa0 = nullptr, *doa1 = nullptr;
    float *db0 = nullptr, *db1 = nullptr, *dob0 = nullptr, *dob1 = nullptr;
    cudaMalloc(&da0, na * 4); cudaMalloc(&da1, na * 4);
    cudaMalloc(&doa0, na * 4); cudaMalloc(&doa1, na * 4);
    cudaMemcpyAsync(da0, ha0.data(), na * 4, cudaMemcpyHostToDevice, s0);
    cudaMemcpyAsync(da1, ha1.data(), na * 4, cudaMemcpyHostToDevice, s1);
    if (cols_b > 0) {
        cudaMalloc(&db0, nb * 4); cudaMalloc(&db1, nb * 4);
        cudaMalloc(&dob0, nb * 4); cudaMalloc(&dob1, nb * 4);
        cudaMemcpyAsync(db0, hb0.data(), nb * 4, cudaMemcpyHostToDevice, s0);
        cudaMemcpyAsync(db1, hb1.data(), nb * 4, cudaMemcpyHostToDevice, s1);
        mb.launch_dual_ar(0, T, cols_a, da0, doa0, cols_b, db0, dob0, s0);
        mb.launch_dual_ar(1, T, cols_a, da1, doa1, cols_b, db1, dob1, s1);
    } else {
        mb.launch_ar(0, T, cols_a, da0, doa0, s0);
        mb.launch_ar(1, T, cols_a, da1, doa1, s1);
    }
    cudaStreamSynchronize(s0);
    cudaStreamSynchronize(s1);
    cudaMemcpy(hoa0.data(), doa0, na * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(hoa1.data(), doa1, na * 4, cudaMemcpyDeviceToHost);
    bool exact = (std::memcmp(hoa0.data(), hoa1.data(), na * 4) == 0);
    float max_err = 0.f;
    for (size_t i = 0; i < na; ++i) max_err = max(max_err, fabsf(hoa0[i] - (ha0[i] + ha1[i])));
    if (cols_b > 0) {
        cudaMemcpy(hob0.data(), dob0, nb * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(hob1.data(), dob1, nb * 4, cudaMemcpyDeviceToHost);
        exact = exact && (std::memcmp(hob0.data(), hob1.data(), nb * 4) == 0);
        for (size_t i = 0; i < nb; ++i) max_err = max(max_err, fabsf(hob0[i] - (hb0[i] + hb1[i])));
    }
    uint32_t st = mb.h_status ? *mb.h_status : 0;
    cudaFree(da0); cudaFree(da1); cudaFree(doa0); cudaFree(doa1);
    if (db0) cudaFree(db0); if (db1) cudaFree(db1);
    if (dob0) cudaFree(dob0); if (dob1) cudaFree(dob1);
    cudaStreamDestroy(s0); cudaStreamDestroy(s1);
    mb.release();
    if (out_ok) *out_ok = (exact && st == 0 && max_err == 0.f) ? 1 : 0;
    if (out_max_err) *out_max_err = max_err;
    return (exact && st == 0 && max_err == 0.f) ? 0 : -4;
}
