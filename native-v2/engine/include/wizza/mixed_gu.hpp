#pragma once
// Pack-only IDs, never GGUF types. Keep in sync with wizza_autopack.MIXED_GU.
// Both offsets and the CUDA dispatch are derived from this table.
#define WIZZA_MIXED_GU(X) \
    X(200,12,13) X(201,13,12) X(202,13,14) X(203,14,13) \
    X(204,8,14) X(205,14,8) X(206,19,29) X(207,29,19) \
    X(208,17,21) X(209,21,17) X(210,17,22) X(211,22,17) \
    X(212,16,17) X(213,17,16)
namespace wizza {
// Other pairs of standard, unscaled GGML roles use two 6-bit fields.
// Keep historical 200..213 IDs and their fused kernels for existing packs.
// Slots 48..53 encode GGUF trellis types 144..149. A pair with
// identical slots is reserved for raw GGUF rows with inline NVFP4 scales.
inline constexpr int slot_type(int s) { return s >= 48 && s <= 53 ? s + 96 : s; }
inline constexpr bool split_slot(int s) {
    return s==2 || s==3 || (s>=6 && s<=8) || (s>=10 && s<=14) ||
           (s>=16 && s<=23) || s==29 || (s>=39 && s<=42) || (s>=48 && s<=53);
}
inline constexpr bool split_gu(int id) {
    if (id < 256 || id >= 256 + 64*64) return false;
    const int g = (id-256)/64, u = (id-256)%64;
    return split_slot(g) && split_slot(u);
}
inline constexpr int gu_role(int id, bool up) {
    if (split_gu(id)) return slot_type(up ? (id-256)%64 : (id-256)/64);
    switch (id) {
#define WIZZA_ROLE(I,G,U) case I: return up ? U : G;
        WIZZA_MIXED_GU(WIZZA_ROLE)
#undef WIZZA_ROLE
        default: return id;
    }
}
inline constexpr bool mixed_gu(int id) { return gu_role(id, false) != id; }
}
