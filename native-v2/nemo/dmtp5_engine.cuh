#pragma once
// Wizza Native Nemo — Standalone DMTP-5 Speculative Engine (Wave 3).
// 100% Wizza-owned clean-room CUDA. Zero llama.cpp / cuBLAS / NCCL.
// Works across ALL RTX GPUs (SM 75..121+) and ALL MTP quant formats (Q8_0+MXFP4, BF16+MXFP4, etc.).
//
// Features:
//   - Works standalone (WITHOUT loading DFlash2) OR alongside DFlash2.
//   - Hot-K resident-masked expert pool sorted by exp_probs_b.bias prior (0 PCIe misses during drafting!):
//       <=16 GB: 64 (~204 MiB), 24 GB: 128 (~408 MiB), >=36 GB: 512 (~1.60 GiB).
//       Override via WIZZA_NEMO_DMTP_HOT.
//   - Bounded Q8_0 NoPE MQA ring KV (indexer-free!):
//       <=16 GB: 4096 (~2.13 MiB), 24 GB: 8192 (~4.25 MiB), >=36 GB: 16384 (~8.5 MiB).
//       Override via WIZZA_NEMO_DMTP_RING.
//   - 2-bit Proxy Draft Head (32K base + 4K dynamic context ring = ~33.75 MiB) -> Top-64 -> Exact Target LM Head Rescore!
//       Override via WIZZA_NEMO_DMTP_PROXY=0 to force full exact LM head.
//   - Chained drafting d=1..5 with D-Cut confidence gate (WIZZA_NEMO_DMTP_CONF, default 0.45).

struct Dmtp5State {
    bool active = false;
    bool use_proxy = true;
    int hot_k = 64;
    int ring_cap = 4096;
    int topk = K; // uses 10 (or <= K)
    int base_rows = DMTP_BASE_VOCAB;
    int ctx_slots = DMTP_CTX_SLOTS;
    int ctx_cursor = 0;
    int total_proxy_rows = DMTP_PROXY_ROWS;
    float conf_thresh = 0.45f;
    size_t up_bytes = 0, dn_bytes = 0;

    // Device buffers
    byte_t *hot_pool = nullptr;
    uint8_t *res_mask = nullptr;    // [512]
    int *exp_to_slot = nullptr;     // [512]
    byte_t *kv_ring = nullptr;      // [ring_cap * DMTP_KV_Q8_BYTES]
    float *h_prev = nullptr;        // [E] target or previous MTP hidden state
    float *h_chain = nullptr;       // [E] chained hidden state inside draft loop
    int *d_tok_in = nullptr;        // [1]
    int *d_pos = nullptr;           // [1]
    int *d_out_tok = nullptr;       // [1]
    float *d_out_prob = nullptr;    // [1]
    byte_t *proxy_rows = nullptr;   // [DMTP_PROXY_ROWS * DMTP_ROW_BYTES_2B]
    int *proxy_vocab = nullptr;     // [DMTP_PROXY_ROWS]
    float *cand_scores = nullptr;   // [64]
    int *cand_ids = nullptr;        // [64]
    int *ctx_ring_ids = nullptr;    // [DMTP_CTX_SLOTS]

    // Host staging
    int *h_out_tok = nullptr;       // [8]
    float *h_out_prob = nullptr;    // [8]
    std::vector<int> h_ctx_seen;
    int h_pos_synced = 0;
    int h_last_draft_len = 0;
    int h_last_tok = 0;
    bool has_valid_h = false;

    void release() {
        auto freep = [](auto *&p) { if (p) { cudaFree(p); p = nullptr; } };
        freep(hot_pool);
        freep(res_mask);
        freep(exp_to_slot);
        freep(kv_ring);
        freep(h_prev);
        freep(h_chain);
        freep(d_tok_in);
        freep(d_pos);
        freep(d_out_tok);
        freep(d_out_prob);
        freep(proxy_rows);
        freep(proxy_vocab);
        freep(cand_scores);
        freep(cand_ids);
        freep(ctx_ring_ids);
        if (h_out_tok) { cudaFreeHost(h_out_tok); h_out_tok = nullptr; }
        if (h_out_prob) { cudaFreeHost(h_out_prob); h_out_prob = nullptr; }
        h_ctx_seen.clear();
        active = false;
        has_valid_h = false;
        h_pos_synced = 0;
        h_last_draft_len = 0;
    }

    ~Dmtp5State() { release(); }

    void note_ctx_token(int tok, const W &out_w, cudaStream_t s) {
        if (!active || !use_proxy || !proxy_rows || !proxy_vocab) return;
        if (tok < base_rows || tok >= V) return;
        int slot = base_rows + (ctx_cursor % ctx_slots);
        ctx_cursor = (ctx_cursor + 1) % ctx_slots;
        cudaMemcpyAsync(proxy_vocab + slot, &tok, sizeof(int), cudaMemcpyHostToDevice, s);
        dmtp_pack_proxy_rows_2b<<<1, 128, 0, s>>>(out_w, proxy_vocab + slot, 1,
                                                  proxy_rows + size_t(slot) * DMTP_ROW_BYTES_2B);
    }
};
