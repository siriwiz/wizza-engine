#pragma once
// Wizza Native Runtime — Unified Elastic CUDA VMM Arena (Pool <-> KV Zero-Churn Exchange)
// & Cross-Platform Commit-Safe RAM Policy (Windows WDDM / Linux).
// 100% Wizza-owned clean-room C++17/CUDA. Zero cuda.lib static dependency, zero llama.cpp.
//
// Dynamically resolves CUDA Driver VMM entry points via cudaGetDriverEntryPoint so DLLs/.so
// keep minimal system imports and run seamlessly across RTX 20/30/40/50 + DGX (SM 75..121+).
#include <cuda_runtime.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace wizza {
namespace vmm {

struct DriverApi {
    using CUresult = int;
    using CUdeviceptr = unsigned long long;
    using Handle = unsigned long long;

    struct CUmemLocation {
        int type; // 1 = CU_MEM_LOCATION_TYPE_DEVICE
        int id;
    };
    struct CUmemAllocationProp {
        int type; // 1 = CU_MEM_ALLOCATION_TYPE_PINNED
        int requestedHandleTypes;
        CUmemLocation location;
        void *win32HandleMetaData;
        struct {
            unsigned char compressionType;
            unsigned char gpuDirectRDMACapable;
            unsigned short usage;
            unsigned char reserved[4];
        } allocFlags;
    };
    struct CUmemAccessDesc {
        CUmemLocation location;
        int flags; // 3 = CU_MEM_ACCESS_FLAGS_PROT_READWRITE
    };

    using fn_dev_attr    = CUresult (*)(int *, int, int);
    using fn_granularity = CUresult (*)(size_t *, const CUmemAllocationProp *, int);
    using fn_reserve     = CUresult (*)(CUdeviceptr *, size_t, size_t, CUdeviceptr, unsigned long long);
    using fn_free_addr   = CUresult (*)(CUdeviceptr, size_t);
    using fn_create      = CUresult (*)(Handle *, size_t, const CUmemAllocationProp *, unsigned long long);
    using fn_release     = CUresult (*)(Handle);
    using fn_map         = CUresult (*)(CUdeviceptr, size_t, size_t, Handle, unsigned long long);
    using fn_unmap       = CUresult (*)(CUdeviceptr, size_t);
    using fn_set_access  = CUresult (*)(CUdeviceptr, size_t, const CUmemAccessDesc *, size_t);

    fn_granularity p_gran = nullptr;
    fn_reserve     p_res  = nullptr;
    fn_free_addr   p_free = nullptr;
    fn_create      p_cre  = nullptr;
    fn_release     p_rel  = nullptr;
    fn_map         p_map  = nullptr;
    fn_unmap       p_unm  = nullptr;
    fn_set_access  p_acc  = nullptr;
    bool loaded = false;
    bool probed = false;
    bool supported = false;

    static bool query_sym(const char *name, void **out) {
#if CUDART_VERSION >= 12000
        cudaDriverEntryPointQueryResult st{};
        if (cudaGetDriverEntryPoint(name, out, cudaEnableDefault, &st) == cudaSuccess &&
            st == cudaDriverEntryPointSuccess && *out != nullptr) return true;
#elif CUDART_VERSION >= 11030
        if (cudaGetDriverEntryPoint(name, out, cudaEnableDefault) == cudaSuccess && *out != nullptr) return true;
#else
        (void)name; (void)out;
#endif
        cudaGetLastError();
        return false;
    }

    bool load(int dev_ord) {
        if (probed) return supported;
        probed = true;
        void *s_attr = nullptr;
        if (!query_sym("cuDeviceGetAttribute", &s_attr)) return false;
        int ok = 0;
        // 102 == CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED
        if (reinterpret_cast<fn_dev_attr>(s_attr)(&ok, 102, dev_ord) != 0 || !ok) return false;
        void *s0 = nullptr, *s1 = nullptr, *s2 = nullptr, *s3 = nullptr;
        void *s4 = nullptr, *s5 = nullptr, *s6 = nullptr, *s7 = nullptr;
        if (!query_sym("cuMemGetAllocationGranularity", &s0) ||
            !query_sym("cuMemAddressReserve", &s1) ||
            !query_sym("cuMemAddressFree", &s2) ||
            !query_sym("cuMemCreate", &s3) ||
            !query_sym("cuMemRelease", &s4) ||
            !query_sym("cuMemMap", &s5) ||
            !query_sym("cuMemUnmap", &s6) ||
            !query_sym("cuMemSetAccess", &s7)) return false;
        p_gran = reinterpret_cast<fn_granularity>(s0);
        p_res  = reinterpret_cast<fn_reserve>(s1);
        p_free = reinterpret_cast<fn_free_addr>(s2);
        p_cre  = reinterpret_cast<fn_create>(s3);
        p_rel  = reinterpret_cast<fn_release>(s4);
        p_map  = reinterpret_cast<fn_map>(s5);
        p_unm  = reinterpret_cast<fn_unmap>(s6);
        p_acc  = reinterpret_cast<fn_set_access>(s7);
        loaded = true;
        supported = true;
        return true;
    }

    static CUmemAllocationProp make_prop(int dev_ord) {
        CUmemAllocationProp prop{};
        prop.type = 1;          // CU_MEM_ALLOCATION_TYPE_PINNED
        prop.location.type = 1; // CU_MEM_LOCATION_TYPE_DEVICE
        prop.location.id = dev_ord;
        return prop;
    }

    static CUmemAccessDesc make_rw(int dev_ord) {
        CUmemAccessDesc acc{};
        acc.location.type = 1;
        acc.location.id = dev_ord;
        acc.flags = 3; // CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        return acc;
    }

    size_t granularity(int dev_ord) {
        if (!load(dev_ord)) return 0;
        auto prop = make_prop(dev_ord);
        size_t g = 0;
        if (p_gran(&g, &prop, 0 /*MINIMUM*/) != 0 || g == 0) return 0;
        return g;
    }
};

inline DriverApi &shared_api() {
    static DriverApi api;
    return api;
}

inline size_t round_up_align(size_t n, size_t a) {
    return a ? ((n + a - 1u) / a) * a : n;
}

inline size_t round_down_align(size_t n, size_t a) {
    return a ? (n / a) * a : n;
}

struct KvBorrowPlan {
    size_t from_spare = 0;
    size_t from_free = 0;
    size_t from_pool = 0;
    size_t from_fallback = 0;
};

inline KvBorrowPlan plan_kv_borrow(size_t need_chunks, size_t spare_chunks,
                                   size_t free_chunks, size_t pool_avail_chunks) {
    KvBorrowPlan p{};
    size_t rem = need_chunks;
    if (spare_chunks > 0) {
        p.from_spare = std::min(rem, spare_chunks);
        rem -= p.from_spare;
    }
    if (rem > 0 && free_chunks > 0) {
        p.from_free = std::min(rem, free_chunks);
        rem -= p.from_free;
    }
    if (rem > 0 && pool_avail_chunks > 0) {
        p.from_pool = std::min(rem, pool_avail_chunks);
        rem -= p.from_pool;
    }
    p.from_fallback = rem;
    return p;
}

// Cross-platform commit-safe RAM & WDDM pinning guard.
struct RamPolicy {
    static size_t available_physical_bytes() {
#ifdef _WIN32
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof(ms);
        if (GlobalMemoryStatusEx(&ms)) return size_t(ms.ullAvailPhys);
        return 0;
#else
        std::ifstream f("/proc/meminfo");
        std::string key, unit;
        size_t kb = 0;
        while (f >> key >> kb >> unit) {
            if (key == "MemAvailable:") return kb * 1024u;
        }
        return 0;
#endif
    }

    static size_t available_commit_safe_bytes(size_t reserve_bytes = (2ull << 30)) {
#ifdef _WIN32
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof(ms);
        if (GlobalMemoryStatusEx(&ms)) {
            const size_t phys = size_t(ms.ullAvailPhys);
            const size_t commit = size_t(ms.ullAvailPageFile);
            const size_t safe_commit = commit > reserve_bytes ? (commit - reserve_bytes) : 0;
            return std::min(phys, safe_commit);
        }
        return 0;
#else
        (void)reserve_bytes;
        return available_physical_bytes();
#endif
    }

    // Stops retry loops on Windows WDDM pin exhaustion/poison (OOM=2, ALREADY_MAPPED=208, ALREADY_REGISTERED=712).
    static bool is_wddm_pin_stop_error(cudaError_t err) {
        const int rc = int(err);
        return rc == 2 || rc == 208 || rc == 712;
    }
};

// Contiguous elastic expert pool: lower region uses 16 MiB coarse chunks, upper fine tail uses
// 2 MiB VMM granules so physical pages transfer directly to/from WizzaKvArena with zero churn.
class WizzaPoolArena {
public:
    using Handle = DriverApi::Handle;

    ~WizzaPoolArena() { release_all(); }

    bool init(int dev_ord, size_t total_bytes, size_t chunk_hint = (16ull << 20), size_t fine_tail_bytes = 0) {
        release_all();
        if (total_bytes == 0) return false;
        dev_ = dev_ord;
        cudaSetDevice(dev_);
        auto &api = shared_api();
        gran_ = api.granularity(dev_);
        if (gran_ > 0) {
            chunk_ = round_up_align(std::max(gran_, chunk_hint), gran_);
            const size_t res = round_down_align(total_bytes, gran_);
            if (res > 0) {
                DriverApi::CUdeviceptr va = 0;
                if (api.p_res(&va, res, gran_, 0, 0) == 0 && va != 0) {
                    using_vmm_ = true;
                    va_ = va;
                    reserved_ = res;
                    mapped_ = 0;
                    const size_t fine_r = std::min(reserved_, round_up_align(fine_tail_bytes, gran_));
                    coarse_limit_ = reserved_ > fine_r ? round_down_align(reserved_ - fine_r, chunk_) : 0;
                    if (grow_to(reserved_) == reserved_) return true;
                    release_all();
                }
            }
        }
        // Fallback: static contiguous cudaMalloc
        void *p = nullptr;
        const size_t sz = round_up_align(total_bytes, 256u);
        if (cudaMalloc(&p, sz) != cudaSuccess || !p) {
            cudaGetLastError();
            return false;
        }
        using_vmm_ = false;
        fallback_ptr_ = static_cast<uint8_t *>(p);
        reserved_ = sz;
        mapped_ = sz;
        gran_ = 0;
        chunk_ = 0;
        coarse_limit_ = sz;
        return true;
    }

    bool using_vmm() const { return using_vmm_; }
    uint8_t *base() const { return using_vmm_ ? reinterpret_cast<uint8_t *>(va_) : fallback_ptr_; }
    size_t granule() const { return gran_; }
    size_t chunk_size() const { return chunk_; }
    size_t reserved_bytes() const { return reserved_; }
    size_t mapped_bytes() const { return mapped_; }
    size_t coarse_limit() const { return coarse_limit_; }

    size_t fine_avail_chunks(size_t floor_bytes) const {
        if (!using_vmm_ || gran_ == 0) return 0;
        const size_t floor_r = round_up_align(floor_bytes, gran_);
        size_t n = 0;
        for (size_t i = chunks_.size(); i > 0; --i) {
            const auto &c = chunks_[i - 1];
            if (c.size != gran_ || c.off < floor_r) break;
            ++n;
        }
        return n;
    }

    // Largest keep boundary such that trim_to() frees at least want_free bytes (respecting chunk sizes).
    size_t keep_limit_for_free(size_t want_free) const {
        if (!using_vmm_ || want_free == 0) return mapped_;
        size_t freed = 0;
        size_t keep = mapped_;
        for (size_t i = chunks_.size(); i > 0 && freed < want_free; --i) {
            const auto &c = chunks_[i - 1];
            freed += c.size;
            keep = c.off;
        }
        return keep;
    }

    size_t grow_to(size_t target_bytes) {
        if (!using_vmm_ || !va_) return mapped_;
        auto &api = shared_api();
        const size_t target = std::min(reserved_, round_up_align(target_bytes, gran_));
        auto prop = DriverApi::make_prop(dev_);
        auto acc = DriverApi::make_rw(dev_);
        while (mapped_ < target) {
            size_t add = 0;
            if (mapped_ < coarse_limit_) {
                add = std::min({chunk_, coarse_limit_ - mapped_, target - mapped_});
                add = round_up_align(add, gran_);
                if (mapped_ + add > reserved_) add = reserved_ - mapped_;
            } else {
                add = std::min(gran_, target - mapped_);
            }
            if (add == 0) break;
            Handle h = 0;
            if (api.p_cre(&h, add, &prop, 0) != 0) break;
            if (api.p_map(va_ + mapped_, add, 0, h, 0) != 0) {
                api.p_rel(h);
                break;
            }
            if (api.p_acc(va_ + mapped_, add, &acc, 1) != 0) {
                api.p_unm(va_ + mapped_, add);
                api.p_rel(h);
                break;
            }
            chunks_.push_back({h, mapped_, add});
            mapped_ += add;
        }
        return mapped_;
    }

    size_t trim_to(size_t keep_bytes) {
        if (!using_vmm_ || !va_) return 0;
        auto &api = shared_api();
        const size_t keep = round_up_align(keep_bytes, gran_);
        size_t freed = 0;
        while (!chunks_.empty()) {
            const auto c = chunks_.back();
            if (c.off < keep && c.off + c.size > keep && keep > 0) break;
            if (c.off + c.size <= keep) break;
            chunks_.pop_back();
            api.p_unm(va_ + c.off, c.size);
            api.p_rel(c.h);
            mapped_ = c.off;
            freed += c.size;
        }
        return freed;
    }

    // Transfer one top 2 MiB fine granule handle out of the pool (without calling cuMemRelease).
    Handle take_chunk(size_t floor_bytes) {
        if (!using_vmm_ || chunks_.empty() || gran_ == 0) return 0;
        const auto c = chunks_.back();
        if (c.size != gran_ || c.off < round_up_align(floor_bytes, gran_)) return 0;
        chunks_.pop_back();
        shared_api().p_unm(va_ + c.off, c.size);
        mapped_ = c.off;
        return c.h;
    }

    // Receive a 2 MiB granule handle back onto the top of the pool (only accepts fine tail or exact fit).
    bool give_chunk(Handle h) {
        if (!using_vmm_ || !va_ || h == 0 || mapped_ + gran_ > reserved_) return false;
        auto &api = shared_api();
        auto acc = DriverApi::make_rw(dev_);
        if (api.p_map(va_ + mapped_, gran_, 0, h, 0) != 0) return false;
        if (api.p_acc(va_ + mapped_, gran_, &acc, 1) != 0) {
            api.p_unm(va_ + mapped_, gran_);
            return false;
        }
        chunks_.push_back({h, mapped_, gran_});
        mapped_ += gran_;
        return true;
    }

    void release_all() {
        if (using_vmm_ && va_) {
            trim_to(0);
            shared_api().p_free(va_, reserved_);
        } else if (fallback_ptr_) {
            cudaFree(fallback_ptr_);
        }
        va_ = 0;
        fallback_ptr_ = nullptr;
        using_vmm_ = false;
        reserved_ = mapped_ = coarse_limit_ = gran_ = chunk_ = 0;
        chunks_.clear();
    }

private:
    struct Chunk { Handle h; size_t off, size; };
    int dev_ = 0;
    bool using_vmm_ = false;
    DriverApi::CUdeviceptr va_ = 0;
    uint8_t *fallback_ptr_ = nullptr;
    size_t gran_ = 0, chunk_ = 0, reserved_ = 0, mapped_ = 0, coarse_limit_ = 0;
    std::vector<Chunk> chunks_;
};

// Multi-region elastic KV arena: reserves contiguous VA per layer (0 physical bytes at init)
// and grows/shrinks in 2 MiB physical granules directly exchanging handles with WizzaPoolArena.
class WizzaKvArena {
public:
    using Handle = DriverApi::Handle;

    ~WizzaKvArena() { release_all(); }

    bool init(int dev_ord, size_t max_tokens) {
        release_all();
        if (max_tokens == 0) return false;
        dev_ = dev_ord;
        cudaSetDevice(dev_);
        gran_ = shared_api().granularity(dev_);
        if (gran_ == 0) return false;
        max_tokens_ = max_tokens;
        return true;
    }

    size_t granule() const { return gran_; }
    size_t max_tokens() const { return max_tokens_; }

    void *add_region(size_t bytes_per_token, size_t cap_tokens = 0) {
        if (gran_ == 0 || bytes_per_token == 0) return nullptr;
        const size_t toks = cap_tokens > 0 ? cap_tokens : max_tokens_;
        Region r{};
        r.bytes_per_token = bytes_per_token;
        r.cap_tokens = toks;
        r.reserved = round_up_align(toks * bytes_per_token, gran_);
        DriverApi::CUdeviceptr va = 0;
        if (shared_api().p_res(&va, r.reserved, gran_, 0, 0) != 0 || !va) return nullptr;
        r.va = va;
        regions_.push_back(r);
        return reinterpret_cast<void *>(va);
    }

    size_t bytes_needed(size_t tokens) const {
        if (gran_ == 0) return 0;
        size_t total = 0;
        const size_t min_step = std::max<size_t>(gran_, 4ull << 20);
        for (const auto &r : regions_) {
            const size_t t = std::min(tokens, r.cap_tokens);
            const size_t need = round_up_align(t * r.bytes_per_token, gran_);
            if (need <= r.mapped) continue;
            const size_t step = (r.mapped == 0) ? gran_ : min_step;
            const size_t target = round_up_align(std::min(r.reserved, std::max(need, r.mapped + step)), gran_);
            total += target - r.mapped;
        }
        return total;
    }

    // Grow all regions to cover `tokens`. Uses `free_above_keep` VRAM first, then `take_chunk()` from pool.
    template <class TakeFn>
    bool ensure_with(size_t tokens, size_t keep_free_bytes, TakeFn &&take_chunk) {
        if (gran_ == 0) return false;
        auto &api = shared_api();
        auto prop = DriverApi::make_prop(dev_);
        auto acc = DriverApi::make_rw(dev_);
        const size_t min_step = std::max<size_t>(gran_, 4ull << 20);
        for (auto &r : regions_) {
            const size_t t = std::min(tokens, r.cap_tokens);
            const size_t need = round_up_align(t * r.bytes_per_token, gran_);
            if (need <= r.mapped) continue;
            const size_t step = (r.mapped == 0) ? gran_ : min_step;
            const size_t target = std::min(r.reserved, std::max(need, round_up_align(r.mapped + step, gran_)));
            while (r.mapped < target) {
                const size_t add = std::min(gran_, target - r.mapped);
                Handle h = 0;
                // 1) Try reusing spare unmapped KV chunk first (instant, zero driver churn).
                if (!spare_handles_.empty() && add == gran_) {
                    h = spare_handles_.back();
                    spare_handles_.pop_back();
                    ++spare_reused_;
                } else {
                    // 2) Check physical free VRAM above keep_free_bytes before borrowing expert slots.
                    size_t free_b = 0, total_b = 0;
                    cudaMemGetInfo(&free_b, &total_b);
                    if (free_b > keep_free_bytes + add) {
                        if (api.p_cre(&h, add, &prop, 0) != 0) h = 0;
                    }
                    // 3) Borrow a 2 MiB handle directly from WizzaPoolArena tail.
                    if (!h && add == gran_) {
                        h = take_chunk();
                        if (h) ++borrowed_chunks_;
                    }
                    // 4) Fallback: allocate from remaining free VRAM below keep_free_bytes.
                    if (!h) {
                        if (api.p_cre(&h, add, &prop, 0) != 0) {
                            return false;
                        }
                    }
                }
                if (api.p_map(r.va + r.mapped, add, 0, h, 0) != 0) {
                    api.p_rel(h);
                    return false;
                }
                if (api.p_acc(r.va + r.mapped, add, &acc, 1) != 0) {
                    api.p_unm(r.va + r.mapped, add);
                    api.p_rel(h);
                    return false;
                }
                r.chunks.push_back({h, r.mapped, add});
                r.mapped += add;
            }
        }
        return true;
    }

    // Shrink all regions down to `tokens`, returning freed 2 MiB handles via `give_chunk(h)`.
    template <class GiveFn>
    size_t shrink_with(size_t tokens, GiveFn &&give_chunk) {
        if (gran_ == 0) return 0;
        auto &api = shared_api();
        size_t freed = 0;
        for (auto &r : regions_) {
            const size_t t = std::min(tokens, r.cap_tokens);
            const size_t keep = round_up_align(t * r.bytes_per_token, gran_);
            while (!r.chunks.empty() && r.chunks.back().off >= keep) {
                const auto c = r.chunks.back();
                r.chunks.pop_back();
                api.p_unm(r.va + c.off, c.size);
                r.mapped = c.off;
                freed += c.size;
                if (c.size == gran_ && give_chunk(c.h)) {
                    ++returned_chunks_;
                } else {
                    api.p_rel(c.h);
                }
            }
        }
        while (!spare_handles_.empty()) {
            Handle h = spare_handles_.back();
            spare_handles_.pop_back();
            if (give_chunk(h)) ++returned_chunks_;
            else api.p_rel(h);
        }
        return freed;
    }

    void release_all() {
        auto &api = shared_api();
        shrink_with(0, [](Handle) { return false; });
        for (auto &r : regions_) {
            if (r.va) api.p_free(r.va, r.reserved);
        }
        regions_.clear();
        gran_ = 0;
        max_tokens_ = 0;
        borrowed_chunks_ = returned_chunks_ = spare_reused_ = 0;
    }

    size_t mapped_bytes() const {
        size_t t = 0;
        for (const auto &r : regions_) t += r.mapped;
        return t;
    }
    size_t reserved_bytes() const {
        size_t t = 0;
        for (const auto &r : regions_) t += r.reserved;
        return t;
    }
    size_t borrowed_chunks() const { return borrowed_chunks_; }
    size_t returned_chunks() const { return returned_chunks_; }
    size_t region_count() const { return regions_.size(); }

private:
    struct Chunk { Handle h; size_t off, size; };
    struct Region {
        DriverApi::CUdeviceptr va = 0;
        size_t bytes_per_token = 0;
        size_t cap_tokens = 0;
        size_t reserved = 0;
        size_t mapped = 0;
        std::vector<Chunk> chunks;
    };
    int dev_ = 0;
    size_t gran_ = 0, max_tokens_ = 0;
    size_t borrowed_chunks_ = 0, returned_chunks_ = 0, spare_reused_ = 0;
    std::vector<Region> regions_;
    std::vector<Handle> spare_handles_;
};

} // namespace vmm
} // namespace wizza
