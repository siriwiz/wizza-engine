#pragma once
// Wizza Native Runtime — Host-RAM Conversation Parking Arena (100% Wizza Native).
// Stores evicted/idle slot KV + GDN/SSM checkpoints in bounded commit-safe host RAM so
// returning conversations restore onto ANY free slot over PCIe instead of re-prefilling.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>
#include "../memory/unified_vmm_arena.cuh"

namespace wizza {
namespace sched {

struct ParkedConversation {
    uint64_t id = 0;
    uint64_t last_used = 0;
    int pos = 0;
    std::vector<int> tokens;
    std::vector<uint8_t> ssm_blob;
    std::vector<uint8_t> kv_blob; // packed [layer][row_bytes * pos]

    size_t byte_size() const {
        return tokens.size() * sizeof(int) + ssm_blob.size() + kv_blob.size();
    }
};

class WizzaParkArena {
public:
    size_t budget_bytes = 0;
    size_t used_bytes = 0;
    uint64_t next_id = 1;
    uint64_t clock = 0;
    std::unordered_map<uint64_t, ParkedConversation> entries;

    void configure(size_t requested_mib) {
        const size_t safe = wizza::vmm::RamPolicy::available_commit_safe_bytes(3ull << 30);
        const size_t req = requested_mib << 20;
        budget_bytes = (requested_mib == 0) ? 0 : std::min(req, safe / 2u);
        evict_to_fit(0);
    }

    uint64_t park(std::vector<int> tokens, int pos,
                  std::vector<uint8_t> ssm_blob,
                  std::vector<uint8_t> kv_blob) {
        if (budget_bytes == 0 || tokens.empty() || pos <= 0) return 0;
        const size_t need = tokens.size() * sizeof(int) + ssm_blob.size() + kv_blob.size();
        if (need > budget_bytes) return 0;
        evict_to_fit(need);
        uint64_t id = next_id++;
        ParkedConversation pc;
        pc.id = id;
        pc.last_used = ++clock;
        pc.pos = pos;
        pc.tokens = std::move(tokens);
        pc.ssm_blob = std::move(ssm_blob);
        pc.kv_blob = std::move(kv_blob);
        used_bytes += need;
        entries.emplace(id, std::move(pc));
        return id;
    }

    // Returns (id, reused_prefix_len) for best prefix match against `prompt_ids`.
    std::pair<uint64_t, int> find_best_match(const std::vector<int> &prompt_ids, int min_tokens = 128) const {
        uint64_t best_id = 0;
        int best_len = 0;
        for (const auto &kv : entries) {
            const auto &e = kv.second;
            if (int(e.tokens.size()) < min_tokens || e.tokens.size() >= prompt_ids.size()) continue;
            size_t l = 0;
            while (l < e.tokens.size() && e.tokens[l] == prompt_ids[l]) ++l;
            if (l == e.tokens.size() && int(l) > best_len) {
                best_len = int(l);
                best_id = kv.first;
            }
        }
        return {best_id, best_len};
    }

    bool take(uint64_t id, ParkedConversation &out) {
        auto it = entries.find(id);
        if (it == entries.end()) return false;
        used_bytes -= it->second.byte_size();
        out = std::move(it->second);
        entries.erase(it);
        return true;
    }

    void clear() {
        entries.clear();
        used_bytes = 0;
    }

private:
    void evict_to_fit(size_t extra_bytes) {
        while (!entries.empty() && used_bytes + extra_bytes > budget_bytes) {
            uint64_t victim = 0, oldest = UINT64_MAX;
            for (const auto &kv : entries) {
                if (kv.second.last_used < oldest) {
                    oldest = kv.second.last_used;
                    victim = kv.first;
                }
            }
            if (victim == 0) break;
            used_bytes -= entries[victim].byte_size();
            entries.erase(victim);
        }
    }
};

} // namespace sched
} // namespace wizza
