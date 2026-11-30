#pragma once

// MUL_MAT on AMX-BF16 tiles with F32 accumulation over the whole K, for weights in the ordinary CPU buffer
// (Q8_0, F16, BF16; no repack, mmap stays). The AMX-INT8 kernel for Q8_0 has to leave the tile after every 32 weights
// to apply the block scales; here a block of weight rows is dequantized to a bf16 panel (exact for F16/BF16, one
// bf16 rounding of q*d for Q8_0 — the precision of a bf16 model) and multiplied with the activations, which are
// converted to bf16 and packed into VNNI tiles once per op. On by default, GGML_MM_AMX=0 turns it off. Needs K % 32 == 0,
// M >= 32.
//
// Roles: the weight rows (dst columns, N) are the tile "A" (16 rows x 32 bf16, K contiguous as in the tensor), the
// activation rows (dst rows, M) are the VNNI "B"; a C tile holds dst^T (16 weight rows x 16 activation rows) and is
// transposed into dst at the end of a task. Tile config: all 8 tiles 16 rows x 64 bytes; on exit the config of
// ggml_tile_config_init() (amx/mmq.cpp, also used by fa-amx.h) is restored, so the other AMX code keeps working.

#if defined(__AMX_TILE__) && defined(__AMX_BF16__) && defined(__AVX512BF16__) && defined(__linux__)
#define GGML_MM_AMX 1

#include <cpuid.h>
#include <immintrin.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>


namespace mm_amx {

constexpr int64_t KC_DEF = 512;   // K block (bf16 elements), GGML_MM_AMX_KC

inline bool enabled() {
    static const bool on = [] {
        const char * e = std::getenv("GGML_MM_AMX");   // on by default, GGML_MM_AMX=0 turns it off
        if (e != nullptr && std::atoi(e) == 0) {
            return false;
        }
        // decided at run time: the CPU must report AMX-TILE and AMX-BF16 (CPUID.(7,0):EDX bits 24, 22) ...
        unsigned a = 0, b = 0, c = 0, d = 0;
        if (!__get_cpuid_count(7, 0, &a, &b, &c, &d) || !(d & (1u << 24)) || !(d & (1u << 22))) {
            return false;
        }
        // ... and the kernel must grant the tile data state; otherwise the plain path runs
        return syscall(SYS_arch_prctl, 0x1023, 18) == 0;   // ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA
    }();
    return on;
}

inline int64_t env_i(const char * name, int64_t def) {
    const char * e = std::getenv(name);
    return e ? std::atoll(e) : def;
}

struct alignas(64) tile_cfg {
    uint8_t  palette_id;
    uint8_t  start_row;
    uint8_t  reserved[14];
    uint16_t colsb[16];
    uint8_t  rows[16];
};

inline void load_cfg_all16() {
    tile_cfg tc = {};
    tc.palette_id = 1;
    for (int i = 0; i < 8; ++i) {
        tc.rows[i] = 16;
        tc.colsb[i] = 64;
    }
    _tile_loadconfig(&tc);
}

inline void restore_ggml_cfg() {
    tile_cfg tc = {};
    tc.palette_id = 1;
    tc.rows[0] = 8;   tc.colsb[0] = 64;
    tc.rows[1] = 8;   tc.colsb[1] = 64;
    tc.rows[2] = 16;  tc.colsb[2] = 32;
    tc.rows[3] = 16;  tc.colsb[3] = 32;
    for (int i = 4; i < 8; ++i) {
        tc.rows[i] = 16;
        tc.colsb[i] = 64;
    }
    _tile_loadconfig(&tc);
}

inline int64_t up(int64_t a, int64_t b) { return (a + b - 1) / b * b; }

// task geometry: NB weight rows x MB activation rows, both multiples of 32
struct geom {
    int64_t N, M, K, Mpad, NB, MB, ntn, ntm, KC, lda, ldc;   // lda/ldc: panel strides padded by a cache line
};

inline geom make_geom(int64_t N, int64_t M, int64_t K, int nth) {
    geom g;
    g.N = N; g.M = M; g.K = K;
    g.Mpad = up(M, 32);
    g.KC = env_i("GGML_MM_AMX_KC", KC_DEF);
    g.lda = g.KC + (env_i("GGML_MM_AMX_PAD", 1) ? 32 : 0);
    g.NB = env_i("GGML_MM_AMX_NB", 256);
    g.MB = std::min<int64_t>(env_i("GGML_MM_AMX_MB", 256), g.Mpad);   // 512 for K <= 4096 was faster in mmbench, slower in the full run
    for (;;) {
        g.ntn = (N + g.NB - 1) / g.NB;
        g.ntm = (g.Mpad + g.MB - 1) / g.MB;
        if (g.ntn * g.ntm >= 4 * (int64_t) nth || g.NB <= 32) break;
        g.NB /= 2;
    }
    g.ldc = g.MB + (env_i("GGML_MM_AMX_PAD", 1) ? 16 : 0);
    return g;
}

// per-thread scratch: A panel NB x KC bf16, C accumulator NB x MB f32 (phase 1 reuses it for one row)
inline size_t thread_bytes(const geom & g) {
    const size_t a = (size_t) g.NB * g.lda * 2 * 2;   // two A panels: the current one and the next one being dequantized
    const size_t c = (size_t) g.NB * g.ldc * 4 * 2;   // C, and C2 for the fused SwiGLU (up half)
    const size_t row = (size_t) g.K * 16 * 4;   // 16 f32 rows while packing F16/BF16 activations
    return up((int64_t) std::max(a + c, row), 64) + 64;
}

inline size_t packed_bytes(const geom & g) { return (size_t) g.Mpad * g.K * 2; }

inline size_t wsize(const geom & g, int nth) {
    return up((int64_t) packed_bytes(g), 64) + 64 + (size_t) nth * thread_bytes(g) + (size_t) g.Mpad * 4 + 64;   // + int8 row scales
}

// 32 floats -> 32 bf16 at dst (round to nearest even)
inline void cvt32(const float * src, uint16_t * dst) {
    _mm512_storeu_si512(dst, (__m512i) _mm512_cvtne2ps_pbh(_mm512_loadu_ps(src + 16), _mm512_loadu_ps(src)));
}

struct q8_0_blk {
    uint16_t d;
    int8_t   qs[32];
};
static_assert(sizeof(q8_0_blk) == 34, "block_q8_0");

// row segment [k0, k0 + kl) of a weight row -> kl bf16
inline void dequant_q8_0(const void * row, int64_t k0, int64_t kl, uint16_t * out) {
    const q8_0_blk * b = (const q8_0_blk *) row + k0 / 32;
    for (int64_t j = 0; j < kl / 32; ++j) {
        const __m512 d = _mm512_set1_ps(_cvtsh_ss(b[j].d));
        const __m256i q = _mm256_loadu_si256((const __m256i *) b[j].qs);
        const __m512 lo = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(q))), d);
        const __m512 hi = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256(q, 1))), d);
        _mm512_storeu_si512(out + 32 * j, (__m512i) _mm512_cvtne2ps_pbh(hi, lo));
    }
}

inline void dequant_f16(const void * row, int64_t k0, int64_t kl, uint16_t * out) {
    const uint16_t * h = (const uint16_t *) row + k0;
    for (int64_t j = 0; j < kl; j += 32) {
        const __m512 lo = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (h + j)));
        const __m512 hi = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (h + j + 16)));
        _mm512_storeu_si512(out + j, (__m512i) _mm512_cvtne2ps_pbh(hi, lo));
    }
}

inline void dequant_bf16(const void * row, int64_t k0, int64_t kl, uint16_t * out) {
    std::memcpy(out, (const uint16_t *) row + k0, kl * 2);
}

// 16x16 transpose of 32-bit elements in place
inline void tr16(__m512i r[16]) {
    __m512i t[16];
    for (int i = 0; i < 8; ++i) {
        t[2 * i]     = _mm512_unpacklo_epi32(r[2 * i], r[2 * i + 1]);
        t[2 * i + 1] = _mm512_unpackhi_epi32(r[2 * i], r[2 * i + 1]);
    }
    for (int i = 0; i < 4; ++i) {
        r[4 * i]     = _mm512_unpacklo_epi64(t[4 * i], t[4 * i + 2]);
        r[4 * i + 1] = _mm512_unpackhi_epi64(t[4 * i], t[4 * i + 2]);
        r[4 * i + 2] = _mm512_unpacklo_epi64(t[4 * i + 1], t[4 * i + 3]);
        r[4 * i + 3] = _mm512_unpackhi_epi64(t[4 * i + 1], t[4 * i + 3]);
    }
    for (int h = 0; h < 2; ++h) {
        for (int i = 0; i < 4; ++i) {
            t[8 * h + i]     = _mm512_shuffle_i32x4(r[8 * h + i], r[8 * h + i + 4], 0x88);
            t[8 * h + i + 4] = _mm512_shuffle_i32x4(r[8 * h + i], r[8 * h + i + 4], 0xdd);
        }
    }
    for (int i = 0; i < 8; ++i) {
        r[i]     = _mm512_shuffle_i32x4(t[i], t[i + 8], 0x88);
        r[i + 8] = _mm512_shuffle_i32x4(t[i], t[i + 8], 0xdd);
    }
}

// 16 activation rows (f32, row r0 + i at f + i * fs; rows >= nr are zero) -> their VNNI tiles, all K chunks
inline void pack16(uint16_t * Bp, int64_t K, int64_t r0, const float * f, size_t fs, int nr) {
    const int64_t KCH = K / 32;
    uint16_t * base = Bp + (r0 / 16) * KCH * 512;
    for (int64_t c = 0; c < KCH; ++c) {
        __m512i z[16];
        for (int i = 0; i < 16; ++i) {
            if (i < nr) {
                const float * s = f + i * fs + 32 * c;
                z[i] = (__m512i) _mm512_cvtne2ps_pbh(_mm512_loadu_ps(s + 16), _mm512_loadu_ps(s));
            } else {
                z[i] = _mm512_setzero_si512();
            }
        }
        tr16(z);
        uint16_t * t = base + c * 512;
        for (int p = 0; p < 16; ++p) {
            _mm512_store_si512(t + 32 * p, z[p]);
        }
    }
}

// bf16 row r (K values) -> VNNI tiles: tile (group r/16, chunk c) word p*16 + r%16 = pair (2p, 2p+1) of chunk c
inline void pack_row(uint16_t * Bp, int64_t K, int64_t r, const uint16_t * rb) {
    const int64_t KCH = K / 32;
    const uint32_t * r32 = (const uint32_t *) rb;
    uint32_t * base = (uint32_t *) Bp + (r / 16) * KCH * 256 + (r % 16);
    for (int64_t c = 0; c < KCH; ++c) {
        uint32_t * t = base + c * 256;
        const uint32_t * s = r32 + c * 16;
        for (int p = 0; p < 16; ++p) {
            t[p * 16] = s[p];
        }
    }
}

// software prefetch into L2 over a list of equal-length byte regions (base + i * stride, len bytes each), a few lines
// per call: the tiles would otherwise stall on L3 / DRAM latency the first time a block is touched
struct pf_cursor {
    const char * base = nullptr;
    size_t stride = 0, len = 0;
    int64_t n = 0, i = 0;
    size_t off = 0;
    void set(const void * b, size_t st, size_t l, int64_t cnt) { base = (const char *) b; stride = st; len = l; n = cnt; i = 0; off = 0; }
    inline void step(int lines) {
        for (int q = 0; q < lines && i < n; ++q) {
            _mm_prefetch(base + i * stride + off, _MM_HINT_T1);
            off += 64;
            if (off >= len) {
                off = 0;
                ++i;
            }
        }
    }
};

inline int pf_mode() {
    static const int m = (int) env_i("GGML_MM_AMX_PF", 0);   // off: no gain measured (all-core AMX is power-bound)
    return m;
}

// one task: weight rows [n0, n0 + nl), activation rows [m0, m0 + ml) (ml multiple of 32), all of K.
// A = two panels (NB x lda bf16 each): while the tiles run on one K block, the next block of weights is dequantized
// into the other panel a few 32-blocks per tile iteration (AVX-512 work in the shadow of TDPBF16PS).
template <typename deq_fn, bool I8 = false>
inline void task_core(const geom & g, deq_fn deq, const char * w, size_t w_stride, const uint16_t * Bp,
                      int64_t n0, int64_t m0, uint16_t * A, float * C) {
    const int64_t K = g.K, KCH = K / 32, KC = g.KC, LA = g.lda, LC = g.ldc;
    const int64_t nl = std::min(g.NB, g.N - n0), nlp = up(nl, 32);
    const int64_t ml = std::min(g.MB, g.Mpad - m0);
    uint16_t * Ab[2] = { A, A + g.NB * LA };
    if (pf_mode()) {
        const int64_t kl0 = std::min(KC, K);
        pf_cursor p0;
        p0.set(Bp + (m0 / 16) * KCH * 512, (size_t) KCH * 1024, (size_t) kl0 * 32, ml / 16);
        p0.step(1 << 30);
        if (KC < K) {
            const int64_t kl1 = std::min(KC, K - KC);
            p0.set(w + n0 * w_stride + (size_t) (KC * (int64_t) w_stride / K), w_stride, (size_t) (kl1 * (int64_t) w_stride / K), nl);
            p0.step(1 << 30);
        }
    }
    {
        const int64_t kl = std::min(KC, K);
        for (int64_t r = 0; r < nlp; ++r) {
            if (r < nl) {
                deq(w + (n0 + r) * w_stride, 0, kl, Ab[0] + r * LA);
            } else {
                std::memset(Ab[0] + r * LA, 0, kl * 2);
            }
        }
    }
    int cur = 0;
    for (int64_t kb = 0; kb < K; kb += KC) {
        const int64_t kl = std::min(KC, K - kb);
        // the next K block: units of 32 weights, row by row, `per` units after each tile iteration
        const int64_t kbn = kb + KC, kln = kbn < K ? std::min(KC, K - kbn) : 0;
        const int64_t bpr = kln / 32;
        const int64_t iters = (nlp / 32) * (ml / 32) * (kl / 32);
        const int64_t per = bpr ? (nlp * bpr + iters - 1) / iters : 0;
        uint16_t * An = Ab[cur ^ 1];
        int64_t dr = bpr ? 0 : nlp, dj = 0;
        // prefetch: B tiles of the next K block (one 16-row group = kln/32 contiguous 1 KB tiles), weights of the one after
        pf_cursor pb, pw;
        int pbl = 0, pwl = 0;
        if (pf_mode()) {
            if (kln) {
                pb.set(Bp + ((m0 / 16) * KCH + kbn / 32) * 512, (size_t) KCH * 1024, (size_t) kln * 32, ml / 16);
                pbl = (int) ((ml * kln / 32 + iters - 1) / iters);
            }
            const int64_t kb2 = kb + 2 * KC;
            if (kb2 < K) {
                const int64_t kl2 = std::min(KC, K - kb2);
                pw.set(w + n0 * w_stride + (size_t) (kb2 * (int64_t) w_stride / K), w_stride, (size_t) (kl2 * (int64_t) w_stride / K), nl);
                pwl = (int) ((nl * (int64_t) ((pw.len + 63) / 64) + iters - 1) / iters);
            }
        }
        auto step = [&](int64_t cnt) {
            for (int64_t q = 0; q < cnt && dr < nlp; ++q) {
                if (dr < nl) {
                    deq(w + (n0 + dr) * w_stride, kbn + 32 * dj, 32, An + dr * LA + 32 * dj);
                } else {
                    std::memset(An + dr * LA + 32 * dj, 0, 64);
                }
                if (++dj == bpr) {
                    dj = 0;
                    ++dr;
                }
            }
        };
        const uint16_t * Ac = Ab[cur];
        for (int64_t ni = 0; ni < nlp; ni += 32) {
            for (int64_t mi = 0; mi < ml; mi += 32) {
                float * c0 = C + ni * LC + mi;
                if (kb == 0) {
                    _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3);
                } else {
                    _tile_loadd(0, c0, LC * 4);
                    _tile_loadd(1, c0 + 16, LC * 4);
                    _tile_loadd(2, c0 + 16 * LC, LC * 4);
                    _tile_loadd(3, c0 + 16 * LC + 16, LC * 4);
                }
                const uint16_t * b0 = Bp + (((m0 + mi) / 16) * KCH + kb / 32) * 512;
                const uint16_t * b1 = b0 + KCH * 512;
                const uint16_t * a0 = Ac + ni * LA;
                const uint16_t * a1 = a0 + 16 * LA;
                for (int64_t c = 0; c < kl / 32; ++c) {
                    _tile_loadd(4, a0 + 32 * c, LA * 2);
                    _tile_loadd(6, b0 + 512 * c, 64);
                    if constexpr (I8) { _tile_dpbssd(0, 4, 6); } else { _tile_dpbf16ps(0, 4, 6); }
                    _tile_loadd(7, b1 + 512 * c, 64);
                    if constexpr (I8) { _tile_dpbssd(1, 4, 7); } else { _tile_dpbf16ps(1, 4, 7); }
                    _tile_loadd(5, a1 + 32 * c, LA * 2);
                    if constexpr (I8) { _tile_dpbssd(2, 5, 6); _tile_dpbssd(3, 5, 7); } else { _tile_dpbf16ps(2, 5, 6); _tile_dpbf16ps(3, 5, 7); }
                    step(per);
                    pb.step(pbl);
                    pw.step(pwl);
                }
                _tile_stored(0, c0, LC * 4);
                _tile_stored(1, c0 + 16, LC * 4);
                _tile_stored(2, c0 + 16 * LC, LC * 4);
                _tile_stored(3, c0 + 16 * LC + 16, LC * 4);
            }
        }
        step(nlp * bpr);   // whatever is left
        cur ^= 1;
    }
}

// C[n][m] -> dst[m][n]: 16x16 blocks transposed in registers, scalar edges
inline void store_t(const geom & g, const float * C, float * dst, size_t d_stride, int64_t n0, int64_t m0) {
    const int64_t LC = g.ldc;
    const int64_t nl = std::min(g.NB, g.N - n0);
    const int64_t ml = std::min(g.MB, g.Mpad - m0);
    const int64_t mv = std::min(ml, g.M - m0);
    const int64_t nv16 = nl / 16 * 16, mv16 = mv / 16 * 16;
    for (int64_t j = 0; j < mv16; j += 16) {
        for (int64_t r = 0; r < nv16; r += 16) {
            __m512i z[16];
            for (int i = 0; i < 16; ++i) {
                z[i] = _mm512_loadu_si512(C + (r + i) * LC + j);
            }
            tr16(z);
            for (int i = 0; i < 16; ++i) {
                _mm512_storeu_si512(dst + (m0 + j + i) * d_stride + n0 + r, z[i]);
            }
        }
    }
    for (int64_t j = 0; j < mv; ++j) {
        float * d = dst + (m0 + j) * d_stride + n0;
        const float * c = C + j;
        for (int64_t r = (j < mv16 ? nv16 : 0); r < nl; ++r) {
            d[r] = c[r * LC];
        }
    }
}

template <typename deq_fn>
inline void task(const geom & g, deq_fn deq, const char * w, size_t w_stride, const uint16_t * Bp, float * dst, size_t d_stride,
                 int64_t n0, int64_t m0, uint16_t * A, float * C) {
    task_core(g, deq, w, w_stride, Bp, n0, m0, A, C);
    store_t(g, C, dst, d_stride, n0, m0);
}

// fused SwiGLU: g.N = half the weight rows; gate = rows [n0, ...), up = rows [g.N + n0, ...);
// dst[m][n] = f(gate[m][n], up[m][n]) with f16(__m512, __m512) for 16 columns and f1(float, float) for edges
template <typename deq_fn, typename fv, typename fs>
inline void task_glu(const geom & g, deq_fn deq, const char * w, size_t w_stride, const uint16_t * Bp, float * dst, size_t d_stride,
                     int64_t n0, int64_t m0, uint16_t * A, float * C, float * C2, fv f16, fs f1) {
    task_core(g, deq, w, w_stride, Bp, n0, m0, A, C);
    task_core(g, deq, w + (size_t) g.N * w_stride, w_stride, Bp, n0, m0, A, C2);
    const int64_t LC = g.ldc;
    const int64_t nl = std::min(g.NB, g.N - n0);
    const int64_t ml = std::min(g.MB, g.Mpad - m0);
    const int64_t mv = std::min(ml, g.M - m0);
    const int64_t nv16 = nl / 16 * 16, mv16 = mv / 16 * 16;
    for (int64_t j = 0; j < mv16; j += 16) {
        for (int64_t r = 0; r < nv16; r += 16) {
            __m512i z[16], u[16];
            for (int i = 0; i < 16; ++i) {
                z[i] = _mm512_loadu_si512(C + (r + i) * LC + j);
                u[i] = _mm512_loadu_si512(C2 + (r + i) * LC + j);
            }
            tr16(z);
            tr16(u);
            for (int i = 0; i < 16; ++i) {
                _mm512_storeu_ps(dst + (m0 + j + i) * d_stride + n0 + r, f16((__m512) z[i], (__m512) u[i]));
            }
        }
    }
    for (int64_t j = 0; j < mv; ++j) {
        float * d = dst + (m0 + j) * d_stride + n0;
        for (int64_t r = (j < mv16 ? nv16 : 0); r < nl; ++r) {
            d[r] = f1(C[r * LC + j], C2[r * LC + j]);
        }
    }
}


// ---- W8A8 on AMX-INT8: int8 weights with one scale per row, activations quantized per row (token) when packed;
// TDPBSSD accumulates int32 over the whole K; dst = C * sw[n] * sa[m]. Same tile code as bf16 with K counted in int8
// pairs (K16 = K / 2). Not used by ggml itself: the helpers below serve applications with int8 weights of their own
// (stable-diffusion.cpp runs ComfyUI int8_convrot checkpoints through them).

// 16 activation rows (f32) -> int8 VNNI tiles (dword p of a 64-byte chunk row = 4 consecutive k), row scales to sa
inline void pack16_i8(uint16_t * Bp, int64_t K16, int64_t r0, const float * f, size_t fs, int nr, float * sa) {
    const int64_t K = 2 * K16, KCH = K16 / 32;
    uint16_t * base = Bp + (r0 / 16) * KCH * 512;
    float inv[16];
    for (int i = 0; i < 16; ++i) {
        if (i < nr) {
            const float * x = f + i * fs;
            __m512 m = _mm512_setzero_ps();
            for (int64_t k = 0; k < K; k += 16) {
                m = _mm512_max_ps(m, _mm512_abs_ps(_mm512_loadu_ps(x + k)));
            }
            const float amax = _mm512_reduce_max_ps(m);
            const float sc = amax > 0.0f ? amax / 127.0f : 1.0f;
            sa[r0 + i] = sc;
            inv[i] = 1.0f / sc;
        } else {
            sa[r0 + i] = 0.0f;
            inv[i] = 0.0f;
        }
    }
    for (int64_t c = 0; c < KCH; ++c) {
        __m512i z[16];
        for (int i = 0; i < 16; ++i) {
            if (i < nr) {
                const float * x = f + i * fs + 64 * c;
                const __m512 vi = _mm512_set1_ps(inv[i]);
                const __m128i q0 = _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(x), vi)));
                const __m128i q1 = _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(x + 16), vi)));
                const __m128i q2 = _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(x + 32), vi)));
                const __m128i q3 = _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(x + 48), vi)));
                __m512i v = _mm512_castsi128_si512(q0);
                v = _mm512_inserti32x4(v, q1, 1);
                v = _mm512_inserti32x4(v, q2, 2);
                z[i] = _mm512_inserti32x4(v, q3, 3);
            } else {
                z[i] = _mm512_setzero_si512();
            }
        }
        tr16(z);
        uint16_t * t = base + c * 512;
        for (int p = 0; p < 16; ++p) {
            _mm512_store_si512(t + 32 * p, z[p]);
        }
    }
}

// ConvRot (comfy_kitchen int8_convrot): y = x @ H per group of 256, H = kron(h4, h4, h4, h4) / 16 with
// h4 = [[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]] (symmetric, orthogonal after scaling). Separable: one 4-point
// transform per base-4 digit of the index; digits 3 and 2 (strides 64, 16) on whole vectors, digits 1 and 0 (strides
// 4, 1) inside a vector through lane permutes. y0 = a0+a1+a2-a3, y1 = a0+a1-a2+a3, y2 = a0-a1+a2+a3, y3 = -a0+a1+a2+a3.
inline void h4_vec(__m512 & a0, __m512 & a1, __m512 & a2, __m512 & a3) {
    const __m512 s01 = _mm512_add_ps(a0, a1), d01 = _mm512_sub_ps(a0, a1);
    const __m512 s23 = _mm512_add_ps(a2, a3), d23 = _mm512_sub_ps(a2, a3);
    const __m512 y0 = _mm512_add_ps(s01, d23);   // a0+a1+a2-a3
    const __m512 y1 = _mm512_sub_ps(s01, d23);   // a0+a1-a2+a3
    const __m512 y2 = _mm512_add_ps(d01, s23);   // a0-a1+a2+a3
    const __m512 y3 = _mm512_sub_ps(s23, d01);   // -a0+a1+a2+a3
    a0 = y0; a1 = y1; a2 = y2; a3 = y3;
}

// in-vector stage with stride st (4 or 1): output lane l takes a_i = lane (l - j*st + i*st), j = digit of l, sign h4[i][j]
struct h4_lane_tab {
    alignas(64) int32_t idx[2][4][16];
    alignas(64) float sg[2][4][16];
    h4_lane_tab() {
        static const float h4[4][4] = { { 1, 1, 1, -1 }, { 1, 1, -1, 1 }, { 1, -1, 1, 1 }, { -1, 1, 1, 1 } };
        for (int t = 0; t < 2; ++t) {
            const int st = t == 0 ? 4 : 1;
            for (int l = 0; l < 16; ++l) {
                const int j = (l / st) % 4, base = l - j * st;
                for (int i = 0; i < 4; ++i) {
                    idx[t][i][l] = base + i * st;
                    sg[t][i][l] = h4[i][j];
                }
            }
        }
    }
};

inline const h4_lane_tab & h4_tab() {
    static const h4_lane_tab t;
    return t;
}

inline __m512 h4_lanes(__m512 v, int t) {   // t = 0: stride 4, t = 1: stride 1
    const h4_lane_tab & T = h4_tab();
    __m512 y = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_load_si512(T.idx[t][0]), v), _mm512_load_ps(T.sg[t][0]));
    for (int i = 1; i < 4; ++i) {
        y = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_load_si512(T.idx[t][i]), v), _mm512_load_ps(T.sg[t][i]), y);
    }
    return y;
}

inline void convrot256(const float * x, float * y, int64_t K) {
    for (int64_t g = 0; g < K; g += 256) {
        __m512 v[16];
        for (int i = 0; i < 16; ++i) {
            v[i] = _mm512_loadu_ps(x + g + 16 * i);
        }
        for (int q = 0; q < 4; ++q) {   // digit 3: stride 64 = 4 vectors
            h4_vec(v[q], v[q + 4], v[q + 8], v[q + 12]);
        }
        for (int q = 0; q < 16; q += 4) {   // digit 2: stride 16 = 1 vector
            h4_vec(v[q], v[q + 1], v[q + 2], v[q + 3]);
        }
        const __m512 sc = _mm512_set1_ps(1.0f / 16.0f);
        for (int i = 0; i < 16; ++i) {
            v[i] = _mm512_mul_ps(h4_lanes(h4_lanes(v[i], 0), 1), sc);
            _mm512_storeu_ps(y + g + 16 * i, v[i]);
        }
    }
}

// f32 row (K values) -> int8 row + scale
inline float quant_row_i8(const float * x, int64_t K, int8_t * q) {
    __m512 m = _mm512_setzero_ps();
    for (int64_t k = 0; k < K; k += 16) {
        m = _mm512_max_ps(m, _mm512_abs_ps(_mm512_loadu_ps(x + k)));
    }
    const float amax = _mm512_reduce_max_ps(m);
    const float sc = amax > 0.0f ? amax / 127.0f : 1.0f;
    const __m512 vi = _mm512_set1_ps(1.0f / sc);
    for (int64_t k = 0; k < K; k += 16) {
        _mm_storeu_si128((__m128i *) (q + k), _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(x + k), vi))));
    }
    return sc;
}

// int32 C[n][m] -> dst[m][n] = C * sw[n] * sa[m] (sw indexed from n0, sa from 0)
inline void store_i8(const geom & g, const float * Cf, float * dst, size_t d_stride, int64_t n0, int64_t m0, const float * sw, const float * sa) {
    const int32_t * C = (const int32_t *) Cf;
    const int64_t LC = g.ldc;
    const int64_t nl = std::min(g.NB, g.N - n0);
    const int64_t ml = std::min(g.MB, g.Mpad - m0);
    const int64_t mv = std::min(ml, g.M - m0);
    const int64_t nv16 = nl / 16 * 16, mv16 = mv / 16 * 16;
    for (int64_t j = 0; j < mv16; j += 16) {
        for (int64_t r = 0; r < nv16; r += 16) {
            __m512i z[16];
            for (int i = 0; i < 16; ++i) {
                z[i] = _mm512_loadu_si512(C + (r + i) * LC + j);
            }
            tr16(z);
            const __m512 vw = _mm512_loadu_ps(sw + n0 + r);
            for (int i = 0; i < 16; ++i) {
                const __m512 v = _mm512_mul_ps(_mm512_cvtepi32_ps(z[i]), _mm512_mul_ps(vw, _mm512_set1_ps(sa[m0 + j + i])));
                _mm512_storeu_ps(dst + (m0 + j + i) * d_stride + n0 + r, v);
            }
        }
    }
    for (int64_t j = 0; j < mv; ++j) {
        float * d = dst + (m0 + j) * d_stride + n0;
        for (int64_t r = (j < mv16 ? nv16 : 0); r < nl; ++r) {
            d[r] = (float) C[r * LC + j] * (sw[n0 + r] * sa[m0 + j]);
        }
    }
}

inline void task_i8(const geom & g, const int8_t * wq, size_t w_stride, const uint16_t * Bp, float * dst, size_t d_stride,
                    int64_t n0, int64_t m0, uint16_t * A, float * C, const float * sw, const float * sa) {
    task_core<decltype(&dequant_bf16), true>(g, dequant_bf16, (const char *) wq, w_stride, Bp, n0, m0, A, C);
    store_i8(g, C, dst, d_stride, n0, m0, sw, sa);
}

template <typename fv, typename fs>
inline void task_glu_i8(const geom & g, const int8_t * wq, size_t w_stride, const uint16_t * Bp, float * dst, size_t d_stride,
                        int64_t n0, int64_t m0, uint16_t * A, float * C, float * C2, const float * sw, const float * sa, fv f16, fs f1) {
    task_core<decltype(&dequant_bf16), true>(g, dequant_bf16, (const char *) wq, w_stride, Bp, n0, m0, A, C);
    task_core<decltype(&dequant_bf16), true>(g, dequant_bf16, (const char *) wq + (size_t) g.N * w_stride, w_stride, Bp, n0, m0, A, C2);
    const int32_t * Ci = (const int32_t *) C;
    const int32_t * Ui = (const int32_t *) C2;
    const float * swu = sw + g.N;
    const int64_t LC = g.ldc;
    const int64_t nl = std::min(g.NB, g.N - n0);
    const int64_t ml = std::min(g.MB, g.Mpad - m0);
    const int64_t mv = std::min(ml, g.M - m0);
    const int64_t nv16 = nl / 16 * 16, mv16 = mv / 16 * 16;
    for (int64_t j = 0; j < mv16; j += 16) {
        for (int64_t r = 0; r < nv16; r += 16) {
            __m512i z[16], u[16];
            for (int i = 0; i < 16; ++i) {
                z[i] = _mm512_loadu_si512(Ci + (r + i) * LC + j);
                u[i] = _mm512_loadu_si512(Ui + (r + i) * LC + j);
            }
            tr16(z);
            tr16(u);
            const __m512 vg = _mm512_loadu_ps(sw + n0 + r), vu = _mm512_loadu_ps(swu + n0 + r);
            for (int i = 0; i < 16; ++i) {
                const __m512 vs = _mm512_set1_ps(sa[m0 + j + i]);
                const __m512 a = _mm512_mul_ps(_mm512_cvtepi32_ps(z[i]), _mm512_mul_ps(vg, vs));
                const __m512 b = _mm512_mul_ps(_mm512_cvtepi32_ps(u[i]), _mm512_mul_ps(vu, vs));
                _mm512_storeu_ps(dst + (m0 + j + i) * d_stride + n0 + r, f16(a, b));
            }
        }
    }
    for (int64_t j = 0; j < mv; ++j) {
        float * d = dst + (m0 + j) * d_stride + n0;
        for (int64_t r = (j < mv16 ? nv16 : 0); r < nl; ++r) {
            d[r] = f1((float) Ci[r * LC + j] * (sw[n0 + r] * sa[m0 + j]), (float) Ui[r * LC + j] * (swu[n0 + r] * sa[m0 + j]));
        }
    }
}

// ---- implicit-GEMM conv2d: MUL_MAT(reshape(IM2COL(a, b)), reshape(a)) without the im2col buffer.
// A = kernel rows (OC x K, bf16), B = 32 output pixels of one output row, built straight from the f32 input b
// (16 pixels of one input row per masked vector load; needs s0 == d0 == 1), C tiles land in dst [OC][pixels] as is.

struct conv_geom {
    int64_t IW, IH, IC, N, KW, KH, OW, OH, OC, K, Kpad, OCpad, lda, nwb;
    int s1, p0, p1, d1;
};

struct ktab_e {
    int32_t off;   // ic * IH * IW
    int16_t dy;    // kh * d1 - p1
    int16_t dx;    // kw - p0
};

inline size_t conv_wsize(const conv_geom & c, int nth) {
    const size_t a = (size_t) c.OCpad * c.lda * 2;
    const size_t kt = (size_t) c.Kpad * sizeof(ktab_e);
    const size_t th = (size_t) c.Kpad * 64 + 1024 + 128;
    return up((int64_t) a, 64) + up((int64_t) kt, 64) + (size_t) nth * th + 128;
}

// 16 bf16 of input channel row: pixels owh .. owh + 15 for k (zero outside the image / past OW)
inline __m256i conv_load(const uint16_t * b, const conv_geom & c, const ktab_e * kt, int64_t k, int64_t n, int64_t oh, int64_t owh) {
    if (k >= c.K) {
        return _mm256_setzero_si256();
    }
    const ktab_e e = kt[k];
    const int64_t iy = oh * c.s1 + e.dy;
    if (iy < 0 || iy >= c.IH) {
        return _mm256_setzero_si256();
    }
    const int64_t ix0 = owh + e.dx;
    int64_t lo = -ix0 > 0 ? -ix0 : 0;
    int64_t hi = std::min<int64_t>(16, std::min<int64_t>(c.IW - ix0, c.OW - owh));
    if (hi <= lo) {
        return _mm256_setzero_si256();
    }
    const __mmask16 m = (__mmask16) (((1u << hi) - 1) & ~((1u << lo) - 1));
    const uint16_t * ptr = b + (n * c.IC * c.IH * c.IW) + e.off + iy * c.IW + ix0;
    return _mm256_maskz_loadu_epi16(m, ptr);
}

// 32 pixels x Kpad -> Kpad/32 pairs of VNNI tiles at Bt[(kc * 2 + h) * 512]; b = the input as bf16 [N][IC][IH][IW]
inline void conv_pack_b(uint16_t * Bt, const uint16_t * b, const conv_geom & c, const ktab_e * kt, int64_t n, int64_t oh, int64_t ow0) {
    const __m512i perm = _mm512_set_epi16(31, 15, 30, 14, 29, 13, 28, 12, 27, 11, 26, 10, 25, 9, 24, 8,
                                          23, 7, 22, 6, 21, 5, 20, 4, 19, 3, 18, 2, 17, 1, 16, 0);
    for (int64_t kc = 0; kc < c.Kpad / 32; ++kc) {
        for (int h = 0; h < 2; ++h) {
            uint16_t * tile = Bt + (kc * 2 + h) * 512;
            const int64_t owh = ow0 + 16 * h;
            for (int p = 0; p < 16; ++p) {
                const int64_t k = kc * 32 + 2 * p;
                const __m512i x = _mm512_inserti64x4(_mm512_castsi256_si512(conv_load(b, c, kt, k, n, oh, owh)),
                                                     conv_load(b, c, kt, k + 1, n, oh, owh), 1);
                _mm512_storeu_si512(tile + p * 32, _mm512_permutexvar_epi16(perm, x));
            }
        }
    }
}

// f32 -> bf16 (round to nearest even), elements [i0, i1)
inline void to_bf16(const float * x, uint16_t * y, int64_t i0, int64_t i1) {
    int64_t i = i0;
    for (; i + 16 <= i1; i += 16) {
        _mm256_storeu_si256((__m256i *) (y + i), (__m256i) _mm512_cvtneps_pbh(_mm512_loadu_ps(x + i)));
    }
    if (i < i1) {
        const __mmask16 m = (__mmask16) ((1u << (i1 - i)) - 1);
        _mm256_mask_storeu_epi16(y + i, m, (__m256i) _mm512_cvtneps_pbh(_mm512_maskz_loadu_ps(m, x + i)));
    }
}

// one task: output pixels [ow0, ow0 + 32) of row (n, oh), all OC
inline void conv_task(const conv_geom & c, const uint16_t * Ap, const uint16_t * Bt, float * tmp, float * dst, size_t ds,
                      int64_t n, int64_t oh, int64_t ow0) {
    const int64_t pix0 = (n * c.OH + oh) * c.OW + ow0;
    const int64_t pv = std::min<int64_t>(32, c.OW - ow0);
    for (int64_t oi = 0; oi < c.OCpad; oi += 32) {
        _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3);
        const uint16_t * a0 = Ap + oi * c.lda;
        const uint16_t * a1 = a0 + 16 * c.lda;
        for (int64_t kc = 0; kc < c.Kpad / 32; ++kc) {
            _tile_loadd(4, a0 + 32 * kc, c.lda * 2);
            _tile_loadd(6, Bt + (kc * 2) * 512, 64);
            _tile_dpbf16ps(0, 4, 6);
            _tile_loadd(7, Bt + (kc * 2 + 1) * 512, 64);
            _tile_dpbf16ps(1, 4, 7);
            _tile_loadd(5, a1 + 32 * kc, c.lda * 2);
            _tile_dpbf16ps(2, 5, 6);
            _tile_dpbf16ps(3, 5, 7);
        }
        float * d = dst + oi * ds + pix0;
        if (oi + 32 <= c.OC && pv == 32) {
            _tile_stored(0, d, ds * 4);
            _tile_stored(1, d + 16, ds * 4);
            _tile_stored(2, d + 16 * ds, ds * 4);
            _tile_stored(3, d + 16 * ds + 16, ds * 4);
        } else {
            for (int t = 0; t < 4; ++t) {
                switch (t) {
                    case 0: _tile_stored(0, tmp, 64); break;
                    case 1: _tile_stored(1, tmp, 64); break;
                    case 2: _tile_stored(2, tmp, 64); break;
                    default: _tile_stored(3, tmp, 64); break;
                }
                const int64_t r0 = oi + (t >> 1) * 16, p0 = (t & 1) * 16;
                for (int64_t r = 0; r < 16 && r0 + r < c.OC; ++r) {
                    for (int64_t q = 0; q < 16 && p0 + q < pv; ++q) {
                        dst[(r0 + r) * ds + pix0 + p0 + q] = tmp[r * 16 + q];
                    }
                }
            }
        }
    }
}

} // namespace mm_amx

#endif
