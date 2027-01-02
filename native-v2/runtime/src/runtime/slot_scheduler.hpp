#pragma once
// Wizza Native Runtime — Continuous Batching Slot Scheduler (100% Wizza Native).
// Supports 1..8 concurrent text slots with chunked prefill interleaving (512 tok when decoding,
// 4096 tok when solo), short-prompt preemption (max 2 yields), decode burst budget (<= 32 ms),
// and agent side-request protection (keeps long active chat warm in slot 0).
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <vector>

namespace wizza {
namespace sched {

static constexpr int kMaxSlots = 8;

struct SlotState {
    bool active = false;
    bool reading = false;
    bool parked = false;
    bool cache_enabled = true;
    uint64_t admission_seq = 0;
    uint64_t last_used = 0;
    int prefill_done = 0;
    int prefill_total = 0;
    int yields = 0;
    int emitted = 0;
    int limit = 0;
    int last_tok = 0;
    std::vector<int> prefix;
    double start_s = 0.0;
};

struct SchedulerConfig {
    int max_slots = 4;
    int pp_chunk_concurrent = 512;
    int pp_chunk_solo = 4096;
    int decode_burst = 1;          // 1..4 steps between concurrent prefill chunks
    double burst_budget_ms = 32.0; // hard cap per burst between chunks
    int max_yields = 2;
    int keep_chat_min_tokens = 2048;
};

class SlotScheduler {
public:
    SchedulerConfig cfg;
    SlotState slots[kMaxSlots]{};
    uint64_t clock = 0;
    uint64_t next_seq = 0;

    explicit SlotScheduler(SchedulerConfig c = {}) : cfg(c) {
        cfg.max_slots = std::max(1, std::min(kMaxSlots, cfg.max_slots));
    }

    int active_decoders() const {
        int n = 0;
        for (int i = 0; i < cfg.max_slots; ++i)
            if (slots[i].active && !slots[i].reading) ++n;
        return n;
    }

    int active_readers() const {
        int n = 0;
        for (int i = 0; i < cfg.max_slots; ++i)
            if (slots[i].active && slots[i].reading) ++n;
        return n;
    }

    int prefill_quantum() const {
        return active_decoders() > 0 ? cfg.pp_chunk_concurrent : cfg.pp_chunk_solo;
    }

    // Should a currently reading prompt yield at chunk boundary to a waiting shorter prompt?
    bool should_yield(int reader_slot, int waiting_tokens) const {
        if (reader_slot < 0 || reader_slot >= cfg.max_slots) return false;
        const auto &s = slots[reader_slot];
        if (!s.active || !s.reading || s.yields >= cfg.max_yields) return false;
        const int rem = s.prefill_total - s.prefill_done;
        return rem > 0 && waiting_tokens > 0 && waiting_tokens * 2 <= rem;
    }

    // Choose slot for an incoming request:
    //   1) Exact longest prefix match (reuse live KV/state!)
    //   2) Empty slot (never evict a warm long chat when a short side-request arrives)
    //   3) LRU non-active slot, preferring NOT to evict a long chat in slot 0 when max_slots >= 2
    int select_slot(const std::vector<int> &prompt_ids) {
        int best_match = -1;
        size_t best_len = 0;
        for (int i = 0; i < cfg.max_slots; ++i) {
            if (slots[i].active) continue;
            const auto &p = slots[i].prefix;
            if (p.empty() || p.size() >= prompt_ids.size()) continue;
            size_t l = 0;
            while (l < p.size() && p[l] == prompt_ids[l]) ++l;
            if (l == p.size() && l > best_len) {
                best_len = l;
                best_match = i;
            }
        }
        if (best_match >= 0) return best_match;
        for (int i = 0; i < cfg.max_slots; ++i) {
            if (!slots[i].active && slots[i].prefix.empty()) return i;
        }
        int victim = -1;
        uint64_t oldest = UINT64_MAX;
        for (int i = 0; i < cfg.max_slots; ++i) {
            if (slots[i].active) continue;
            if (i == 0 && cfg.max_slots >= 2 && int(slots[i].prefix.size()) >= cfg.keep_chat_min_tokens &&
                int(prompt_ids.size()) < cfg.keep_chat_min_tokens / 2) {
                continue; // Protect warm long chat in slot 0 from short title/summary eviction
            }
            if (slots[i].last_used < oldest) {
                oldest = slots[i].last_used;
                victim = i;
            }
        }
        if (victim >= 0) return victim;
        for (int i = 0; i < cfg.max_slots; ++i)
            if (!slots[i].active) return i;
        return -1;
    }

    int compact_decode_rows(int *out_slots) const {
        int n = 0;
        for (int i = 0; i < cfg.max_slots; ++i) {
            if (slots[i].active && !slots[i].reading) out_slots[n++] = i;
        }
        return n;
    }

    uint64_t touch(int slot) {
        if (slot >= 0 && slot < cfg.max_slots) slots[slot].last_used = ++clock;
        return clock;
    }
};

} // namespace sched
} // namespace wizza
