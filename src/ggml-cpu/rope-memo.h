#pragma once

// memoized RoPE sin/cos rows for ggml_compute_forward_rope_flt (non-mrope modes).
// Upstream recomputes the per-position cache (ne0 floats: cos/sin pairs) in every RoPE op, although a DiT
// re-applies the same positions in every layer, for Q and K, for every batch item and every flow step.
// Rows are kept per thread, keyed by all inputs of ggml_rope_cache_init except the position; a few key slots
// so alternating models (e.g. the AR decoder and the flow) do not evict each other. Opt-in: GGML_ROPE_MEMO=1.

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace rope_memo {

inline bool enabled() {
    static const bool on = [] {
        const char * e = std::getenv("GGML_ROPE_MEMO");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
}

struct key {
    float         freq_scale, ext_factor, attn_factor, sin_sign, theta_scale, corr0, corr1;
    const float * freq_factors;
    int64_t       ne0;

    bool operator==(const key & o) const { return std::memcmp(this, &o, sizeof(key)) == 0; }
};

struct slot {
    key                  k;
    bool                 used = false;
    uint64_t             last_use = 0;
    std::vector<float>   rows;   // [pos][ne0]
    std::vector<uint8_t> valid;  // [pos]
};

constexpr int     N_SLOTS = 4;
constexpr int64_t MAX_POS = 1 << 16;

struct table {
    slot     slots[N_SLOTS];
    uint64_t tick = 0;
};

inline table & tls() {
    static thread_local table t;
    return t;
}

// copies the cache row for position p into out (ne0 floats); init(out) computes it on a miss
template <typename init_fn>
inline void get(int64_t p, const key & k, float * out, init_fn init) {
    if (p < 0 || p >= MAX_POS) {
        init(out);
        return;
    }
    table & t = tls();
    ++t.tick;
    slot * s = nullptr;
    for (auto & c : t.slots) {
        if (c.used && c.k == k) {
            s = &c;
            break;
        }
    }
    if (s == nullptr) {
        s = &t.slots[0];
        for (auto & c : t.slots) {
            if (!c.used) {
                s = &c;
                break;
            }
            if (c.last_use < s->last_use) {
                s = &c;
            }
        }
        std::memcpy(&s->k, &k, sizeof(key));
        s->used = true;
        s->rows.clear();
        s->valid.clear();
    }
    s->last_use = t.tick;
    if ((int64_t) s->valid.size() <= p) {
        s->valid.resize(p + 1, 0);
        s->rows.resize((p + 1) * k.ne0);
    }
    float * row = s->rows.data() + p * k.ne0;
    if (!s->valid[p]) {
        init(row);
        s->valid[p] = 1;
    }
    std::memcpy(out, row, k.ne0 * sizeof(float));
}

}  // namespace rope_memo
