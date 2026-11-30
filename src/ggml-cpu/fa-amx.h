#pragma once

// AMX-BF16 GEMMs for the tiled flash-attention path (ggml_compute_forward_flash_attn_ext_tiled).
// The upstream tile loop does Q*K^T and softmax(KQ)*V with an F32 SIMD GEMM and repacks the K/V tile for every
// Q tile. Here Q (pre-scaled), K, softmax(KQ) and V go to bf16 and both products run on AMX tiles with F32
// accumulation; K and V are packed into the AMX VNNI layout once per head and reused by all Q tiles of that head.
// On by default (GGML_FA_AMX=0 turns it off), also where the graph asks for F32 attention precision unless
// GGML_FA_AMX_FORCE=0. Needs DK and DV divisible by 32.
//
// Tile registers: only tmm4..tmm7, configured 16 rows x 64 bytes, exactly as ggml_tile_config_init() in
// amx/mmq.cpp configures them, so this code and the AMX matmul can share a thread's tile config in any order.

#if defined(__AMX_TILE__) && defined(__AMX_BF16__) && defined(__AVX512BF16__) && defined(__linux__)
#define GGML_FA_AMX 1

#include <cpuid.h>
#include <immintrin.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <cmath>
#include <atomic>
#include <cstdio>
#include <x86intrin.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace fa_amx {


constexpr int QT = 64;  // GGML_FA_TILE_Q
constexpr int KT = 64;  // GGML_FA_TILE_KV
constexpr int KB = 256; // keys per block in attn_tile (no-mask path)
constexpr int GQ = 4;   // Q tiles per key-block pass in attn_multi (scratch sized for it; GGML_FA_AMX_GROUP <= GQ)

inline int64_t env_i(const char * name, int64_t def) {
    const char * e = std::getenv(name);
    return e ? std::atoll(e) : def;
}

inline bool enabled() {
    static const bool on = [] {
        const char * e = std::getenv("GGML_FA_AMX");   // on by default, GGML_FA_AMX=0 turns it off
        if (e != nullptr && std::atoi(e) == 0) {
            return false;
        }
        // decided at run time: the CPU must report AMX-TILE and AMX-BF16 (CPUID.(7,0):EDX bits 24, 22) ...
        unsigned a = 0, b = 0, c = 0, d = 0;
        if (!__get_cpuid_count(7, 0, &a, &b, &c, &d) || !(d & (1u << 24)) || !(d & (1u << 22))) {
            return false;
        }
        // ... and the kernel must grant the tile data state; otherwise the plain path runs
        // ARCH_REQ_XCOMP_PERM for XFEATURE_XTILEDATA (also requested by the AMX buffer type; idempotent)
        return syscall(SYS_arch_prctl, 0x1023, 18) == 0;
    }();
    return on;
}

struct alignas(64) tile_cfg {
    uint8_t  palette_id;
    uint8_t  start_row;
    uint8_t  reserved[14];
    uint16_t colsb[16];
    uint8_t  rows[16];
};

// same layout as ggml_tile_config_init() in amx/mmq.cpp
inline void load_tile_config() {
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

// 32 floats -> 32 bf16 (round to nearest even), times s
inline void cvt32(const float * src, uint16_t * dst, float s) {
    const __m512 vs = _mm512_set1_ps(s);
    const __m512 lo = _mm512_mul_ps(_mm512_loadu_ps(src), vs);
    const __m512 hi = _mm512_mul_ps(_mm512_loadu_ps(src + 16), vs);
    _mm512_storeu_si512(dst, (__m512i) _mm512_cvtne2ps_pbh(hi, lo));
}

// per-thread cache of the packed K/V of one head, valid within one FLASH_ATTN_EXT op execution
struct head_cache {
    uint64_t     gen = 0;
    const void * k = nullptr;
    const void * v = nullptr;
    int64_t      ik2 = -1, ik3 = -1, iv2 = -1, iv3 = -1;
};

inline uint64_t & op_gen() {
    static thread_local uint64_t gen = 1;
    return gen;
}

inline head_cache & cache() {
    static thread_local head_cache c;
    return c;
}

// call once per thread at the start of every FLASH_ATTN_EXT op: tensor addresses repeat across layers
inline void new_op() {
    ++op_gen();
}

inline size_t pad64(size_t n) {
    return (n + 63) & ~size_t(63);
}

// K/V of all heads packed once per op into a shared area: set by every thread before the
// chunk loop of FLASH_ATTN_EXT (base == nullptr: per-thread packing as before). GGML_FA_AMX_SHARED=0 turns it off.
struct shared_kv_t {
    char *  base = nullptr;
    int64_t nk2 = 0, kbytes = 0, nv2 = 0, vbytes = 0, nkh = 0;
};
inline shared_kv_t & shared_kv() {
    static thread_local shared_kv_t s;
    return s;
}
inline size_t shared_bytes(int64_t n_kv, int64_t DK, int64_t DV, int64_t nheads_k, int64_t nheads_v) {
    return (size_t) (nheads_k * DK + nheads_v * DV) * pad64(n_kv) * 2 + 128;
}

// per-thread scratch: Qb [QT][DK], Pb [QT][KT], Kp [n_kv_pad][DK], Vp [n_kv_pad][DV] (bf16), then a packing row:
// tmp max(DK,DV) f32 + rb max(DK,DV) bf16; +64 for alignment. ggml-cpu.c sizes the work buffer with the same formula.
inline size_t thread_bytes(int64_t DK, int64_t DV, int64_t n_kv) {
    const int64_t D = DK > DV ? DK : DV;
    return pad64(2 * (QT * DK + QT * KT + pad64(n_kv) * (DK + DV)) + 6 * D + 6 * QT * KB + 64 + GQ * QT * (2 * DK + 4 * DV) + 8 * GQ * QT) + 64;
}

// K rows -> VNNI B tiles for Q*K^T: tile (key block b of 16, dk chunk c of 32) holds, for pair p in 0..15 and key n,
// the bf16 pair (K[16b+n][32c+2p], K[16b+n][32c+2p+1]) at 32-bit word p*16+n; tiles stored at ((b*KC)+c)*256 words
template <typename row_fn>
inline void pack_k_scalar(uint32_t * Kp, int64_t n_kv, int64_t DK, row_fn row, float * tmp, uint16_t * rb) {
    const int64_t KC = DK / 32;
    const int64_t n_pad = pad64(n_kv);
    for (int64_t kv = 0; kv < n_pad; ++kv) {
        if (kv < n_kv) {
            row(kv, tmp);
        } else {
            std::memset(tmp, 0, DK * sizeof(float));
        }
        for (int64_t c = 0; c < KC; ++c) {
            cvt32(tmp + 32 * c, rb + 32 * c, 1.0f);
        }
        const uint32_t * r32 = (const uint32_t *) rb;
        const int64_t b = kv / 16, n = kv % 16;
        for (int64_t c = 0; c < KC; ++c) {
            uint32_t * t = Kp + (b * KC + c) * 256;
            for (int p = 0; p < 16; ++p) {
                t[p * 16 + n] = r32[c * 16 + p];
            }
        }
    }
}

// V rows -> VNNI B tiles for P*V: tile (kv chunk g of 32, dv block j of 16) holds, for pair p and column n,
// the bf16 pair (V[32g+2p][16j+n], V[32g+2p+1][16j+n]); tiles stored at ((g*NB)+j)*512 bf16
template <typename row_fn>
inline void pack_v_scalar(uint16_t * Vp, int64_t n_kv, int64_t DV, row_fn row, float * tmp, uint16_t * rb) {
    const int64_t NB = DV / 16;
    const int64_t n_pad = pad64(n_kv);
    for (int64_t kv = 0; kv < n_pad; ++kv) {
        if (kv < n_kv) {
            row(kv, tmp);
        } else {
            std::memset(tmp, 0, DV * sizeof(float));
        }
        for (int64_t c = 0; c < DV / 32; ++c) {
            cvt32(tmp + 32 * c, rb + 32 * c, 1.0f);
        }
        const int64_t g = kv / 32, p = (kv % 32) / 2, odd = kv % 2;
        for (int64_t d = 0; d < DV; ++d) {
            Vp[((g * NB + d / 16) * 16 + p) * 32 + (d % 16) * 2 + odd] = rb[d];
        }
    }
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

inline bool pack_vec() {
    static const bool on = [] { const char * e = std::getenv("GGML_FA_AMX_PACKV"); return e == nullptr || std::atoi(e) != 0; }();
    return on;
}

// vectorized packing: 16 K rows at a time through a 16x16 dword transpose; V rows in pairs,
// interleaved 16 columns at a time. Same layouts as the scalar versions. tmp needs 16 * max(DK, DV) floats here,
// rb 16 * max(DK, DV) bf16 (thread_bytes accounts for it).
template <typename row_fn>
inline void pack_k(uint32_t * Kp, int64_t n_kv, int64_t DK, row_fn row, float * tmp, uint16_t * rb) {
    if (!pack_vec() || DK > 2048) {   // rb runs over into Sw (unused while packing): 32*D <= 2*D + 4*QT*KB
        pack_k_scalar(Kp, n_kv, DK, row, tmp, rb);
        return;
    }
    const int64_t KC = DK / 32;
    const int64_t n_pad = pad64(n_kv);
    for (int64_t b = 0; b < n_pad / 16; ++b) {
        for (int n = 0; n < 16; ++n) {
            const int64_t kv = b * 16 + n;
            if (kv < n_kv) {
                row(kv, tmp);
                for (int64_t c = 0; c < KC; ++c) {
                    cvt32(tmp + 32 * c, rb + n * DK + 32 * c, 1.0f);
                }
            } else {
                std::memset(rb + n * DK, 0, DK * 2);
            }
        }
        for (int64_t c = 0; c < KC; ++c) {
            __m512i z[16];
            for (int n = 0; n < 16; ++n) {
                z[n] = _mm512_loadu_si512(rb + n * DK + 32 * c);
            }
            tr16(z);
            uint32_t * t = Kp + (b * KC + c) * 256;
            for (int p = 0; p < 16; ++p) {
                _mm512_storeu_si512(t + 16 * p, z[p]);
            }
        }
    }
}

template <typename row_fn>
inline void pack_v(uint16_t * Vp, int64_t n_kv, int64_t DV, row_fn row, float * tmp, uint16_t * rb) {
    if (!pack_vec() || DV > 2048) {
        pack_v_scalar(Vp, n_kv, DV, row, tmp, rb);
        return;
    }
    const int64_t NB = DV / 16;
    const int64_t n_pad = pad64(n_kv);
    const __m512i perm = _mm512_set_epi16(31, 15, 30, 14, 29, 13, 28, 12, 27, 11, 26, 10, 25, 9, 24, 8,
                                          23, 7, 22, 6, 21, 5, 20, 4, 19, 3, 18, 2, 17, 1, 16, 0);
    for (int64_t kv = 0; kv < n_pad; kv += 2) {
        for (int h = 0; h < 2; ++h) {
            if (kv + h < n_kv) {
                row(kv + h, tmp);
                for (int64_t c = 0; c < DV / 32; ++c) {
                    cvt32(tmp + 32 * c, rb + h * DV + 32 * c, 1.0f);
                }
            } else {
                std::memset(rb + h * DV, 0, DV * 2);
            }
        }
        const int64_t g = kv / 32, p = (kv % 32) / 2;
        for (int64_t j = 0; j < NB; ++j) {
            const __m512i x = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) (rb + 16 * j))),
                                                 _mm256_loadu_si256((const __m256i *) (rb + DV + 16 * j)), 1);
            _mm512_storeu_si512(Vp + ((g * NB + j) * 16 + p) * 32, _mm512_permutexvar_epi16(perm, x));
        }
    }
}

// KQ[QT][KT] (f32, row stride KT) = Qb[QT][DK] * K^T for keys [ic, ic+KT)
inline void qk(float * KQ, const uint16_t * Qb, const uint32_t * Kp, int64_t DK, int64_t ic) {
    const int64_t KC = DK / 32;
    const int64_t b0 = ic / 16;
    for (int mi = 0; mi < QT / 16; ++mi) {
        for (int ni = 0; ni < KT / 16; ni += 2) {
            _tile_zero(4);
            _tile_zero(5);
            for (int64_t c = 0; c < KC; ++c) {
                _tile_loadd(6, Qb + mi * 16 * DK + c * 32, DK * 2);
                _tile_loadd(7, Kp + ((b0 + ni) * KC + c) * 256, 64);
                _tile_dpbf16ps(4, 6, 7);
                _tile_loadd(7, Kp + ((b0 + ni + 1) * KC + c) * 256, 64);
                _tile_dpbf16ps(5, 6, 7);
            }
            _tile_stored(4, KQ + mi * 16 * KT + ni * 16, KT * 4);
            _tile_stored(5, KQ + mi * 16 * KT + (ni + 1) * 16, KT * 4);
        }
    }
}

// VKQ[QT][DV] (f32) += Pb[QT][KT] * V[ic, ic+KT)
inline void pv(float * VKQ, const uint16_t * Pb, const uint16_t * Vp, int64_t DV, int64_t ic) {
    const int64_t NB = DV / 16;
    const int64_t g0 = ic / 32;
    for (int mi = 0; mi < QT / 16; ++mi) {
        for (int64_t j = 0; j < NB; j += 2) {
            _tile_loadd(4, VKQ + mi * 16 * DV + j * 16, DV * 4);
            _tile_loadd(5, VKQ + mi * 16 * DV + (j + 1) * 16, DV * 4);
            for (int c = 0; c < KT / 32; ++c) {
                _tile_loadd(6, Pb + mi * 16 * KT + c * 32, KT * 2);
                _tile_loadd(7, Vp + ((g0 + c) * NB + j) * 512, 64);
                _tile_dpbf16ps(4, 6, 7);
                _tile_loadd(7, Vp + ((g0 + c) * NB + j + 1) * 512, 64);
                _tile_dpbf16ps(5, 6, 7);
            }
            _tile_stored(4, VKQ + mi * 16 * DV + j * 16, DV * 4);
            _tile_stored(5, VKQ + mi * 16 * DV + (j + 1) * 16, DV * 4);
        }
    }
}


// ---- no-mask path: a whole Q tile against all keys in blocks of KB, own online softmax ----

// e^x for x <= 0 (x = -inf gives ~0): 2^(x log2 e), Taylor degree 5 on [-0.5, 0.5], rel. error ~2.5e-6
inline __m512 exp512(__m512 x) {
    x = _mm512_max_ps(x, _mm512_set1_ps(-87.0f));
    const __m512 t = _mm512_mul_ps(x, _mm512_set1_ps(1.4426950408889634f));
    const __m512 n = _mm512_roundscale_ps(t, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512 f = _mm512_sub_ps(t, n);
    // degree 5 (rel. error ~2.5e-6, far below the bf16 rounding of P); the degree-6 term was 1.54e-4 f^6
    __m512 p = _mm512_set1_ps(1.3333558146428443e-3f);
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(9.6181291076284772e-3f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(5.5504108664821580e-2f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(2.4022650695910071e-1f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(6.9314718055994531e-1f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(1.0f));
    return _mm512_scalef_ps(p, n);
}

// Sw[QT][nk] (row stride KB) = Qb * K^T for keys [ic, ic + nk), nk multiple of 32
inline void qk_n(float * Sw, const uint16_t * Qb, const uint32_t * Kp, int64_t DK, int64_t ic, int64_t nk) {
    const int64_t KC = DK / 32;
    const int64_t b0 = ic / 16;
    for (int mi = 0; mi < QT / 16; ++mi) {
        for (int64_t ni = 0; ni < nk / 16; ni += 2) {
            _tile_zero(4);
            _tile_zero(5);
            for (int64_t c = 0; c < KC; ++c) {
                _tile_loadd(6, Qb + mi * 16 * DK + c * 32, DK * 2);
                _tile_loadd(7, Kp + ((b0 + ni) * KC + c) * 256, 64);
                _tile_dpbf16ps(4, 6, 7);
                _tile_loadd(7, Kp + ((b0 + ni + 1) * KC + c) * 256, 64);
                _tile_dpbf16ps(5, 6, 7);
            }
            _tile_stored(4, Sw + mi * 16 * KB + ni * 16, KB * 4);
            _tile_stored(5, Sw + mi * 16 * KB + (ni + 1) * 16, KB * 4);
        }
    }
}

// O[QT][DV] += Pw[QT][nk] (row stride KB) * V[ic, ic + nk)
inline void pv_n(float * O, const uint16_t * Pw, const uint16_t * Vp, int64_t DV, int64_t ic, int64_t nk) {
    const int64_t NB = DV / 16;
    const int64_t g0 = ic / 32;
    for (int mi = 0; mi < QT / 16; ++mi) {
        for (int64_t j = 0; j < NB; j += 2) {
            _tile_loadd(4, O + mi * 16 * DV + j * 16, DV * 4);
            _tile_loadd(5, O + mi * 16 * DV + (j + 1) * 16, DV * 4);
            for (int64_t c = 0; c < nk / 32; ++c) {
                _tile_loadd(6, Pw + mi * 16 * KB + c * 32, KB * 2);
                _tile_loadd(7, Vp + ((g0 + c) * NB + j) * 512, 64);
                _tile_dpbf16ps(4, 6, 7);
                _tile_loadd(7, Vp + ((g0 + c) * NB + j + 1) * 512, 64);
                _tile_dpbf16ps(5, 6, 7);
            }
            _tile_stored(4, O + mi * 16 * DV + j * 16, DV * 4);
            _tile_stored(5, O + mi * 16 * DV + (j + 1) * 16, DV * 4);
        }
    }
}

// 2x2 versions for attn_tile: four accumulators tmm0..3 (two row tiles x two column tiles), operands tmm4..7;
// need all eight tiles as 16 rows x 64 bytes (cfg_all16), attn_tile restores load_tile_config() on exit
inline void cfg_all16() {
    tile_cfg tc = {};
    tc.palette_id = 1;
    for (int i = 0; i < 8; ++i) {
        tc.rows[i] = 16;
        tc.colsb[i] = 64;
    }
    _tile_loadconfig(&tc);
}

inline void qk_n2(float * Sw, const uint16_t * Qb, const uint32_t * Kp, int64_t DK, int64_t ic, int64_t nk) {
    const int64_t KC = DK / 32;
    const int64_t b0 = ic / 16;
    for (int mi = 0; mi < QT / 16; mi += 2) {
        const uint16_t * q0 = Qb + mi * 16 * DK, * q1 = q0 + 16 * DK;
        for (int64_t ni = 0; ni < nk / 16; ni += 2) {
            _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3);
            const uint32_t * k0 = Kp + (b0 + ni) * KC * 256, * k1 = k0 + KC * 256;
            for (int64_t c = 0; c < KC; ++c) {
                _tile_loadd(4, q0 + c * 32, DK * 2);
                _tile_loadd(6, k0 + c * 256, 64);
                _tile_dpbf16ps(0, 4, 6);
                _tile_loadd(7, k1 + c * 256, 64);
                _tile_dpbf16ps(1, 4, 7);
                _tile_loadd(5, q1 + c * 32, DK * 2);
                _tile_dpbf16ps(2, 5, 6);
                _tile_dpbf16ps(3, 5, 7);
            }
            float * s0 = Sw + mi * 16 * KB + ni * 16;
            _tile_stored(0, s0, KB * 4);
            _tile_stored(1, s0 + 16, KB * 4);
            _tile_stored(2, s0 + 16 * KB, KB * 4);
            _tile_stored(3, s0 + 16 * KB + 16, KB * 4);
        }
    }
}

inline void pv_n2(float * O, const uint16_t * Pw, const uint16_t * Vp, int64_t DV, int64_t ic, int64_t nk) {
    const int64_t NB = DV / 16;
    const int64_t g0 = ic / 32;
    for (int mi = 0; mi < QT / 16; mi += 2) {
        const uint16_t * p0 = Pw + mi * 16 * KB, * p1 = p0 + 16 * KB;
        for (int64_t j = 0; j < NB; j += 2) {
            float * o0 = O + mi * 16 * DV + j * 16;
            _tile_loadd(0, o0, DV * 4);
            _tile_loadd(1, o0 + 16, DV * 4);
            _tile_loadd(2, o0 + 16 * DV, DV * 4);
            _tile_loadd(3, o0 + 16 * DV + 16, DV * 4);
            for (int64_t c = 0; c < nk / 32; ++c) {
                const uint16_t * v0 = Vp + ((g0 + c) * NB + j) * 512;
                _tile_loadd(4, p0 + c * 32, KB * 2);
                _tile_loadd(6, v0, 64);
                _tile_dpbf16ps(0, 4, 6);
                _tile_loadd(7, v0 + 512, 64);
                _tile_dpbf16ps(1, 4, 7);
                _tile_loadd(5, p1 + c * 32, KB * 2);
                _tile_dpbf16ps(2, 5, 6);
                _tile_dpbf16ps(3, 5, 7);
            }
            _tile_stored(0, o0, DV * 4);
            _tile_stored(1, o0 + 16, DV * 4);
            _tile_stored(2, o0 + 16 * DV, DV * 4);
            _tile_stored(3, o0 + 16 * DV + 16, DV * 4);
        }
    }
}

inline bool fa22() {
    static const bool on = [] { const char * e = std::getenv("GGML_FA_AMX_22"); return e == nullptr || std::atoi(e) != 0; }();
    return on;
}

// whole Q tile (QT rows of Qb, pre-scaled) against keys [0, n_kv): O = sum P V (unnormalized), mx = row max,
// sm = row sum of P, exactly the state the ggml tile loop leaves in VKQ32 / M / S. O must be zero on entry.
inline void attn_tile(float * O, float * mx, float * sm, const uint16_t * Qb, const uint32_t * Kp, const uint16_t * Vp,
                      int64_t DK, int64_t DV, int64_t n_kv, float * Sw, uint16_t * Pw) {
    for (int r = 0; r < QT; ++r) {
        mx[r] = -INFINITY;
        sm[r] = 0.0f;
    }
    const int64_t n_pad = (int64_t) pad64(n_kv);
    const bool t22 = fa22();
    if (t22) {
        cfg_all16();
    }
    for (int64_t ic = 0; ic < n_pad; ic += KB) {
        const int64_t nk = n_pad - ic < KB ? n_pad - ic : KB;   // multiple of 64
        const int64_t nv = n_kv - ic < nk ? n_kv - ic : nk;     // real keys in the block
        if (t22) {
            qk_n2(Sw, Qb, Kp, DK, ic, nk);
        } else {
            qk_n(Sw, Qb, Kp, DK, ic, nk);
        }
        for (int r = 0; r < QT; ++r) {
            float * srow = Sw + r * KB;
            for (int64_t i = nv; i < nk; ++i) {
                srow[i] = -INFINITY;
            }
            __m512 vm = _mm512_loadu_ps(srow);
            for (int64_t i = 16; i < nk; i += 16) {
                vm = _mm512_max_ps(vm, _mm512_loadu_ps(srow + i));
            }
            const float bm = _mm512_reduce_max_ps(vm);
            const float mn = bm > mx[r] ? bm : mx[r];
            if (mn > mx[r] && mx[r] != -INFINITY) {
                const float a = expf(mx[r] - mn);
                sm[r] *= a;
                const __m512 va = _mm512_set1_ps(a);
                float * orow = O + r * DV;
                for (int64_t d = 0; d < DV; d += 16) {
                    _mm512_storeu_ps(orow + d, _mm512_mul_ps(_mm512_loadu_ps(orow + d), va));
                }
            }
            mx[r] = mn;
            const __m512 vmn = _mm512_set1_ps(mn);
            __m512 vs = _mm512_setzero_ps();
            uint16_t * prow = Pw + r * KB;
            for (int64_t i = 0; i < nk; i += 32) {
                const __m512 e0 = exp512(_mm512_sub_ps(_mm512_loadu_ps(srow + i), vmn));
                const __m512 e1 = exp512(_mm512_sub_ps(_mm512_loadu_ps(srow + i + 16), vmn));
                vs = _mm512_add_ps(vs, _mm512_add_ps(e0, e1));
                _mm512_storeu_si512(prow + i, (__m512i) _mm512_cvtne2ps_pbh(e1, e0));
            }
            sm[r] += _mm512_reduce_add_ps(vs);
        }
        if (t22) {
            pv_n2(O, Pw, Vp, DV, ic, nk);
        } else {
            pv_n(O, Pw, Vp, DV, ic, nk);
        }
    }
    if (t22) {
        load_tile_config();
    }
}

// 2^t for t <= 0 (t = -1e30 gives 0). DEG 3: least-squares fit of 2^f on [-0.5, 0.5], max rel. error 7.7e-5 (P goes
// to bf16, 2e-3, anyway); DEG 5: Taylor, 2.5e-6. GGML_FA_EXP_DEG=5 selects the latter.
template <int DEG>
inline __m512 exp2_512(__m512 t) {
    const __m512 n = _mm512_roundscale_ps(t, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512 f = _mm512_sub_ps(t, n);
    if (DEG == 3) {
        __m512 q = _mm512_set1_ps(5.5088683808e-2f);
        q = _mm512_fmadd_ps(q, f, _mm512_set1_ps(2.4260405146e-1f));
        q = _mm512_fmadd_ps(q, f, _mm512_set1_ps(6.9327624168e-1f));
        q = _mm512_fmadd_ps(q, f, _mm512_set1_ps(9.9992894037e-1f));
        return _mm512_scalef_ps(q, n);
    }
    __m512 p = _mm512_set1_ps(1.3333558146428443e-3f);
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(9.6181291076284772e-3f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(5.5504108664821580e-2f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(2.4022650695910071e-1f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(6.9314718055994531e-1f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(1.0f));
    return _mm512_scalef_ps(p, n);
}

// nt Q tiles (nt * QT rows of Qb, pre-scaled by scale * log2(e)) against keys [0, n_kv), each key block (K and V,
// 2 x 64 KB) used by all nt tiles while it is in L2: O[nt*QT][DV] = sum P V (unnormalized), sm = row sums of P.
// Scores are in log2 units, so softmax is 2^(s - max). Needs cfg_all16 tiles (set here, ggml config restored).
template <int DEG>
inline void attn_multi_t(float * O, float * mx, float * sm, const uint16_t * Qb, int nt, const uint32_t * Kp, const uint16_t * Vp,
                         int64_t DK, int64_t DV, int64_t n_kv, float * Sw, uint16_t * Pw) {
    const int nr = nt * QT;
    for (int r = 0; r < nr; ++r) {
        mx[r] = -INFINITY;
        sm[r] = 0.0f;
    }
    std::memset(O, 0, (size_t) nr * DV * sizeof(float));
    cfg_all16();
    const int64_t n_pad = (int64_t) pad64(n_kv);
    for (int64_t ic = 0; ic < n_pad; ic += KB) {
        const int64_t nk = n_pad - ic < KB ? n_pad - ic : KB;
        const int64_t nv = n_kv - ic < nk ? n_kv - ic : nk;
        for (int t = 0; t < nt; ++t) {
            float * Ot = O + (size_t) t * QT * DV;
            qk_n2(Sw, Qb + (size_t) t * QT * DK, Kp, DK, ic, nk);
            for (int r = 0; r < QT; ++r) {
                const int rr = t * QT + r;
                float * srow = Sw + r * KB;
                for (int64_t i = nv; i < nk; ++i) {
                    srow[i] = -1e30f;
                }
                __m512 vm = _mm512_loadu_ps(srow);
                for (int64_t i = 16; i < nk; i += 16) {
                    vm = _mm512_max_ps(vm, _mm512_loadu_ps(srow + i));
                }
                const float bm = _mm512_reduce_max_ps(vm);
                const float mn = bm > mx[rr] ? bm : mx[rr];
                if (mn > mx[rr] && mx[rr] != -INFINITY) {
                    const float a = exp2f(mx[rr] - mn);
                    sm[rr] *= a;
                    const __m512 va = _mm512_set1_ps(a);
                    float * orow = Ot + r * DV;
                    for (int64_t d = 0; d < DV; d += 16) {
                        _mm512_storeu_ps(orow + d, _mm512_mul_ps(_mm512_loadu_ps(orow + d), va));
                    }
                }
                mx[rr] = mn;
                const __m512 vmn = _mm512_set1_ps(mn);
                __m512 vs = _mm512_setzero_ps();
                uint16_t * prow = Pw + r * KB;
                for (int64_t i = 0; i < nk; i += 32) {
                    const __m512 e0 = exp2_512<DEG>(_mm512_sub_ps(_mm512_loadu_ps(srow + i), vmn));
                    const __m512 e1 = exp2_512<DEG>(_mm512_sub_ps(_mm512_loadu_ps(srow + i + 16), vmn));
                    vs = _mm512_add_ps(vs, _mm512_add_ps(e0, e1));
                    _mm512_storeu_si512(prow + i, (__m512i) _mm512_cvtne2ps_pbh(e1, e0));
                }
                sm[rr] += _mm512_reduce_add_ps(vs);
            }
            pv_n2(Ot, Pw, Vp, DV, ic, nk);
        }
    }
    load_tile_config();
}

inline void attn_multi(float * O, float * mx, float * sm, const uint16_t * Qb, int nt, const uint32_t * Kp, const uint16_t * Vp,
                       int64_t DK, int64_t DV, int64_t n_kv, float * Sw, uint16_t * Pw) {
    static const bool deg5 = [] { const char * e = std::getenv("GGML_FA_EXP_DEG"); return e != nullptr && std::atoi(e) == 5; }();
    if (deg5) {
        attn_multi_t<5>(O, mx, sm, Qb, nt, Kp, Vp, DK, DV, n_kv, Sw, Pw);
    } else {
        attn_multi_t<3>(O, mx, sm, Qb, nt, Kp, Vp, DK, DV, n_kv, Sw, Pw);
    }
}

}  // namespace fa_amx

#endif
