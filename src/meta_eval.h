#pragma once
// =============================================================================
// meta_eval.h - Dynamic Sparse Feature Pool + Elastic MLP Head (Q7 int16/AVX2)
// Supports runtime hot-reload of tesla_meta_eval.bin without recompiling C++.
// =============================================================================
#include "board.h"
#include "wave_eval.h"
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <immintrin.h>
#include <string>
#include <vector>

namespace meta_eval {

constexpr char     TMET_MAGIC[4]   = {'T', 'M', 'E', 'T'};
constexpr char     TNNU_MAGIC[4]   = {'T', 'N', 'N', 'U'};
constexpr char     WAVE_MAGIC[8]   = {'T', 'S', 'W', 'A', 'V', 'E', '0', '1'};
constexpr uint32_t TMET_VERSION    = 1;
constexpr uint32_t TNNU_VERSION    = 1;
constexpr int      BASE_ATOM_COUNT = 794;
constexpr int      Q7_ONE          = 128;

// Feature spec encoding (uint32_t):
//   type = (spec >> 28) & 0xF
//     0: base atom (atom_id = spec & 0x3FFF, 0..793)
//     1: conjunction pair (atom_a = (spec >> 14) & 0x3FFF, atom_b = spec & 0x3FFF)
inline uint32_t make_base_spec(int atom_id) {
    return static_cast<uint32_t>(atom_id & 0x3FFF);
}
inline uint32_t make_pair_spec(int atom_a, int atom_b) {
    return (1u << 28)
         | (static_cast<uint32_t>(atom_a & 0x3FFF) << 14)
         | static_cast<uint32_t>(atom_b & 0x3FFF);
}

struct MetaEvalHeader {
    char     magic[4];
    uint32_t version;
    uint32_t num_features;
    uint32_t embed_dim;
    uint32_t hidden_dim;
    int32_t  scale_cp;
    uint32_t q_bits;
    uint32_t flags;
    uint64_t generation;
    uint8_t  reserved[24];
};
static_assert(sizeof(MetaEvalHeader) == 64, "MetaEvalHeader must be 64 bytes");

struct TnnHeader {
    char     magic[4];
    uint32_t version;
    uint32_t in_features;
    uint32_t hidden;
    uint32_t qa;
    uint32_t qb;
    uint32_t eval_scale;
    uint32_t flags;
};
static_assert(sizeof(TnnHeader) == 32, "TnnHeader must be 32 bytes");

struct MetaEvalRuntime {
    bool     loaded       = false;
    bool     is_tnnu      = false;
    bool     is_wave      = false;
    uint64_t revision     = 0;
    uint64_t generation   = 0;
    int      num_features = 0;
    int      embed_dim    = 0;
    int      hidden_dim   = 0;
    int      scale_cp     = 600;
    int      tnn_qa       = 512;
    int      tnn_qb       = 1024;
    int      tnn_scale    = 400;
    int      tnn_act_crelu = 0; // 0 = SCReLU, 1 = CReLU

    std::vector<int16_t>  tnn_ft_w;   // [768 * hidden]
    std::vector<int16_t>  tnn_ft_b;   // [hidden]
    std::vector<int16_t>  tnn_out_w;  // [2 * hidden]
    int32_t               tnn_out_b = 0;

    std::vector<uint32_t> feature_specs;
    std::vector<int32_t>  base_to_slot;   // [BASE_ATOM_COUNT], -1 if not present
    std::vector<int>      pair_slots;     // indices into feature_specs for type==1

    std::vector<int16_t>  w1;             // [num_features * embed_dim]
    std::vector<int16_t>  b1;             // [embed_dim]
    std::vector<int16_t>  w2;             // [hidden_dim * embed_dim]
    std::vector<int32_t>  b2;             // [hidden_dim]
    std::vector<int16_t>  w3;             // [hidden_dim]
    int32_t               b3 = 0;

    bool load(const std::string& path) {
        if (path.empty()) {
            loaded = false;
            ++revision;
            return false;
        }
        std::ifstream f(path, std::ios::binary);
        if (!f.is_open()) return false;

        char magic[8]{};
        f.read(magic, 8);
        if (!f) return false;
        f.seekg(0, std::ios::beg);

        if (std::memcmp(magic, WAVE_MAGIC, 8) == 0) {
            f.close();
            if (!tesla_wave::load(path.c_str())) return false;
            is_wave  = true;
            is_tnnu  = false;
            loaded   = true;
            ++revision;
            return true;
        }

        if (std::memcmp(magic, TNNU_MAGIC, 4) == 0) {
            TnnHeader th{};
            f.read(reinterpret_cast<char*>(&th), sizeof(th));
            if (!f || th.version != TNNU_VERSION || th.in_features != 768
                || th.hidden == 0 || th.hidden > 1024 || (th.hidden % 16) != 0
                || th.qa == 0 || th.qb == 0 || th.eval_scale == 0) {
                return false;
            }
            const int h = static_cast<int>(th.hidden);
            std::vector<int16_t> nft_w(static_cast<size_t>(768) * h);
            std::vector<int16_t> nft_b(h);
            std::vector<int16_t> nout_w(static_cast<size_t>(2) * h);
            int32_t              nout_b = 0;

            f.read(reinterpret_cast<char*>(nft_w.data()), nft_w.size() * sizeof(int16_t));
            f.read(reinterpret_cast<char*>(nft_b.data()), nft_b.size() * sizeof(int16_t));
            f.read(reinterpret_cast<char*>(nout_w.data()), nout_w.size() * sizeof(int16_t));
            f.read(reinterpret_cast<char*>(&nout_b), sizeof(int32_t));
            if (!f) return false;

            num_features  = 768;
            embed_dim     = h;
            hidden_dim    = h;
            tnn_qa        = static_cast<int>(th.qa);
            tnn_qb        = static_cast<int>(th.qb);
            tnn_scale     = static_cast<int>(th.eval_scale);
            tnn_act_crelu = (th.flags & 1u) ? 1 : 0;
            scale_cp      = tnn_scale;
            generation    = th.version;
            tnn_ft_w      = std::move(nft_w);
            tnn_ft_b      = std::move(nft_b);
            tnn_out_w     = std::move(nout_w);
            tnn_out_b     = nout_b;
            is_tnnu       = true;
            is_wave       = false;
            loaded        = true;
            ++revision;
            return true;
        }

        MetaEvalHeader hdr{};
        f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
        if (!f || std::memcmp(hdr.magic, TMET_MAGIC, 4) != 0 || hdr.version != TMET_VERSION) {
            return false;
        }
        if (hdr.num_features == 0 || hdr.num_features > 8192
            || hdr.embed_dim == 0 || hdr.embed_dim > 512 || (hdr.embed_dim % 16) != 0
            || hdr.hidden_dim == 0 || hdr.hidden_dim > 512 || (hdr.hidden_dim % 16) != 0) {
            return false;
        }

        const int nf = static_cast<int>(hdr.num_features);
        const int ed = static_cast<int>(hdr.embed_dim);
        const int hd = static_cast<int>(hdr.hidden_dim);

        std::vector<uint32_t> specs(nf);
        std::vector<int16_t>  nw1(static_cast<size_t>(nf) * ed);
        std::vector<int16_t>  nb1(ed);
        std::vector<int16_t>  nw2(static_cast<size_t>(hd) * ed);
        std::vector<int32_t>  nb2(hd);
        std::vector<int16_t>  nw3(hd);
        int32_t               nb3 = 0;

        f.read(reinterpret_cast<char*>(specs.data()), specs.size() * sizeof(uint32_t));
        f.read(reinterpret_cast<char*>(nw1.data()), nw1.size() * sizeof(int16_t));
        f.read(reinterpret_cast<char*>(nb1.data()), nb1.size() * sizeof(int16_t));
        f.read(reinterpret_cast<char*>(nw2.data()), nw2.size() * sizeof(int16_t));
        f.read(reinterpret_cast<char*>(nb2.data()), nb2.size() * sizeof(int32_t));
        f.read(reinterpret_cast<char*>(nw3.data()), nw3.size() * sizeof(int16_t));
        f.read(reinterpret_cast<char*>(&nb3), sizeof(int32_t));
        if (!f) return false;

        std::vector<int32_t> b2s(BASE_ATOM_COUNT, -1);
        std::vector<int>     pslots;
        for (int i = 0; i < nf; ++i) {
            const uint32_t sp   = specs[i];
            const uint32_t type = (sp >> 28) & 0xFu;
            if (type == 0) {
                const int atom = static_cast<int>(sp & 0x3FFFu);
                if (atom >= 0 && atom < BASE_ATOM_COUNT) b2s[atom] = i;
            } else if (type == 1) {
                pslots.push_back(i);
            }
        }

        num_features  = nf;
        embed_dim     = ed;
        hidden_dim    = hd;
        scale_cp      = hdr.scale_cp;
        generation    = hdr.generation;
        feature_specs = std::move(specs);
        base_to_slot  = std::move(b2s);
        pair_slots    = std::move(pslots);
        w1            = std::move(nw1);
        b1            = std::move(nb1);
        w2            = std::move(nw2);
        b2            = std::move(nb2);
        w3            = std::move(nw3);
        b3            = nb3;
        is_tnnu       = false;
        is_wave       = false;
        loaded        = true;
        ++revision;
        return true;
    }

#if defined(__AVX2__)
    static inline int hsum_epi32_avx2(__m256i v) {
        __m128i vlow  = _mm256_castsi256_si128(v);
        __m128i vhigh = _mm256_extracti128_si256(v, 1);
        vlow          = _mm_add_epi32(vlow, vhigh);
        __m128i h64   = _mm_unpackhi_epi64(vlow, vlow);
        vlow          = _mm_add_epi32(vlow, h64);
        __m128i h32   = _mm_shuffle_epi32(vlow, _MM_SHUFFLE(1, 1, 1, 1));
        vlow          = _mm_add_epi32(vlow, h32);
        return _mm_cvtsi128_si32(vlow);
    }
#endif

    inline int evaluate_tnnu(const int board[64], uint64_t occ, bool white) const {
        const int h = embed_dim;
        alignas(64) int32_t acc_w[1024];
        alignas(64) int32_t acc_b[1024];
        for (int j = 0; j < h; ++j) {
            const int32_t bv = tnn_ft_b[j];
            acc_w[j] = bv;
            acc_b[j] = bv;
        }

        while (occ) {
            const int  sq       = core::tesla_pop_first(occ);
            const int  piece    = board[sq];
            const bool is_white = (piece > 0);
            const int  pt0      = std::abs(piece) - 1;
            const int  idx_w    = ((is_white ? 0 : 6) + pt0) * 64 + sq;
            const int  idx_b    = ((is_white ? 6 : 0) + pt0) * 64 + (sq ^ 56);
            const int16_t* rw   = tnn_ft_w.data() + static_cast<size_t>(idx_w) * h;
            const int16_t* rb   = tnn_ft_w.data() + static_cast<size_t>(idx_b) * h;
#if defined(__AVX2__)
            for (int j = 0; j < h; j += 16) {
                const __m128i* rwp = reinterpret_cast<const __m128i*>(rw + j);
                const __m128i* rbp = reinterpret_cast<const __m128i*>(rb + j);
                __m256i*       awp = reinterpret_cast<__m256i*>(acc_w + j);
                __m256i*       abp = reinterpret_cast<__m256i*>(acc_b + j);
                awp[0] = _mm256_add_epi32(awp[0], _mm256_cvtepi16_epi32(_mm_loadu_si128(rwp + 0)));
                awp[1] = _mm256_add_epi32(awp[1], _mm256_cvtepi16_epi32(_mm_loadu_si128(rwp + 1)));
                abp[0] = _mm256_add_epi32(abp[0], _mm256_cvtepi16_epi32(_mm_loadu_si128(rbp + 0)));
                abp[1] = _mm256_add_epi32(abp[1], _mm256_cvtepi16_epi32(_mm_loadu_si128(rbp + 1)));
            }
#else
            for (int j = 0; j < h; ++j) {
                acc_w[j] += rw[j];
                acc_b[j] += rb[j];
            }
#endif
        }

        const int32_t* stm_acc  = white ? acc_w : acc_b;
        const int32_t* nstm_acc = white ? acc_b : acc_w;
        const int32_t  qa       = tnn_qa;
        const int64_t  denom    = static_cast<int64_t>(tnn_qa) * static_cast<int64_t>(tnn_qb);
        int64_t        total    = tnn_out_b;

        if (tnn_act_crelu) {
            for (int j = 0; j < h; ++j) {
                const int64_t s = std::clamp(stm_acc[j], 0, qa);
                const int64_t n = std::clamp(nstm_acc[j], 0, qa);
                total += s * tnn_out_w[j] + n * tnn_out_w[h + j];
            }
        } else {
            // SCReLU: (clamp(x, 0, QA)^2) / QA -> [0..QA]
            for (int j = 0; j < h; ++j) {
                const int64_t s = std::clamp(stm_acc[j], 0, qa);
                const int64_t n = std::clamp(nstm_acc[j], 0, qa);
                total += ((s * s) / qa) * tnn_out_w[j] + ((n * n) / qa) * tnn_out_w[h + j];
            }
        }
        const int64_t cp = (total * static_cast<int64_t>(tnn_scale)) / denom;
        return static_cast<int>(std::clamp<int64_t>(cp, -28000, 28000));
    }

    inline int evaluate_wave(const int board[64], uint64_t occ, bool white) const {
        thread_local tesla_wave::Accumulator acc;
        std::memset(acc.squares, 0, sizeof(acc.squares));
        std::memset(acc.dc, 0, sizeof(acc.dc));
        acc.piece_count = 0;
        acc.phase = 0;
        uint64_t o = occ;
        while (o) {
            const int sq = core::tesla_pop_first(o);
            const int p  = board[sq];
            acc.squares[sq] = static_cast<int8_t>(p);
            const int kind = std::abs(p) - 1;
            if (kind < tesla_wave::DC_LANES) acc.dc[kind] += static_cast<int16_t>(p > 0 ? 1 : -1);
            acc.phase += tesla_wave::PHASE[kind + 1];
            ++acc.piece_count;
            if (p == 6) acc.ksq[0] = static_cast<int8_t>(sq);
            else if (p == -6) acc.ksq[1] = static_cast<int8_t>(sq);
        }
        acc.side_dirty[0] = acc.side_dirty[1] = acc.dirty = true;
        acc.revision = tesla_wave::runtime().revision;
        return acc.evaluate(white);
    }

    inline int evaluate(const int board[64], uint64_t occ, bool white) const {
        if (!loaded) return 0;
        if (is_wave) return evaluate_wave(board, occ, white);
        if (is_tnnu) return evaluate_tnnu(board, occ, white);

        uint8_t base_active[BASE_ATOM_COUNT]{};
        int     active_atoms[64];
        int     n_active = 0;

        const bool stm_flip = !white;
        const int  sq_mask  = stm_flip ? 56 : 0;

        int phase     = 0;
        int my_bishops = 0, op_bishops = 0;
        int my_kfile  = 4, op_kfile = 4;

        while (occ) {
            const int sq    = core::tesla_pop_first(occ);
            const int piece = board[sq];
            const bool is_mine = stm_flip ? (piece < 0) : (piece > 0);
            const int pt    = std::abs(piece);
            const int ssq   = sq ^ sq_mask;
            const int atom  = ((is_mine ? 0 : 6) + (pt - 1)) * 64 + ssq;
            base_active[atom]       = 1;
            active_atoms[n_active++] = atom;

            if (pt == core::KNIGHT || pt == core::BISHOP) phase += 1;
            else if (pt == core::ROOK) phase += 2;
            else if (pt == core::QUEEN) phase += 4;

            if (pt == core::BISHOP) {
                if (is_mine) ++my_bishops;
                else ++op_bishops;
            } else if (pt == core::KING) {
                if (is_mine) my_kfile = ssq & 7;
                else op_kfile = ssq & 7;
            }
        }

        const int phase_bucket = std::clamp(phase / 3, 0, 7);
        const int ph_atom      = 768 + phase_bucket;
        base_active[ph_atom]       = 1;
        active_atoms[n_active++]   = ph_atom;

        if (my_bishops >= 2) {
            base_active[776]         = 1;
            active_atoms[n_active++] = 776;
        }
        if (op_bishops >= 2) {
            base_active[777]         = 1;
            active_atoms[n_active++] = 777;
        }
        const int mk_atom = 778 + my_kfile;
        const int ok_atom = 786 + op_kfile;
        base_active[mk_atom]       = 1;
        active_atoms[n_active++]   = mk_atom;
        base_active[ok_atom]       = 1;
        active_atoms[n_active++]   = ok_atom;

        alignas(64) int32_t acc1[512];
        for (int j = 0; j < embed_dim; ++j) acc1[j] = b1[j];

        auto add_slot = [&](int slot) {
            const int16_t* row = w1.data() + static_cast<size_t>(slot) * embed_dim;
#if defined(__AVX2__)
            for (int j = 0; j < embed_dim; j += 16) {
                const __m128i* rp = reinterpret_cast<const __m128i*>(row + j);
                __m256i*       ap = reinterpret_cast<__m256i*>(acc1 + j);
                ap[0] = _mm256_add_epi32(ap[0], _mm256_cvtepi16_epi32(_mm_loadu_si128(rp + 0)));
                ap[1] = _mm256_add_epi32(ap[1], _mm256_cvtepi16_epi32(_mm_loadu_si128(rp + 1)));
            }
#else
            for (int j = 0; j < embed_dim; ++j) acc1[j] += row[j];
#endif
        };

        for (int i = 0; i < n_active; ++i) {
            const int slot = base_to_slot[active_atoms[i]];
            if (slot >= 0) add_slot(slot);
        }
        for (int slot : pair_slots) {
            const uint32_t sp = feature_specs[slot];
            const int      a  = static_cast<int>((sp >> 14) & 0x3FFFu);
            const int      b  = static_cast<int>(sp & 0x3FFFu);
            if (a < BASE_ATOM_COUNT && b < BASE_ATOM_COUNT && base_active[a] && base_active[b]) {
                add_slot(slot);
            }
        }

        alignas(64) int16_t h1[512];
        for (int j = 0; j < embed_dim; ++j) {
            h1[j] = static_cast<int16_t>(std::clamp(acc1[j], 0, Q7_ONE));
        }

        alignas(64) int16_t h2[512];
        const int           e_chunks = embed_dim / 16;
#if defined(__AVX2__)
        const __m256i* h1p = reinterpret_cast<const __m256i*>(h1);
        for (int k = 0; k < hidden_dim; ++k) {
            const __m256i* wp = reinterpret_cast<const __m256i*>(w2.data() + static_cast<size_t>(k) * embed_dim);
            __m256i        s0 = _mm256_setzero_si256();
            for (int t = 0; t < e_chunks; ++t) {
                s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(h1p[t], _mm256_loadu_si256(wp + t)));
            }
            const int32_t raw = b2[k] + hsum_epi32_avx2(s0);
            h2[k]             = static_cast<int16_t>(std::clamp((raw + 64) >> 7, 0, Q7_ONE));
        }
        const __m256i* h2p = reinterpret_cast<const __m256i*>(h2);
        const __m256i* w3p = reinterpret_cast<const __m256i*>(w3.data());
        __m256i        s3  = _mm256_setzero_si256();
        const int      h_chunks = hidden_dim / 16;
        for (int t = 0; t < h_chunks; ++t) {
            s3 = _mm256_add_epi32(s3, _mm256_madd_epi16(h2p[t], _mm256_loadu_si256(w3p + t)));
        }
        const int32_t raw3 = b3 + hsum_epi32_avx2(s3);
#else
        for (int k = 0; k < hidden_dim; ++k) {
            int32_t        raw = b2[k];
            const int16_t* wp  = w2.data() + static_cast<size_t>(k) * embed_dim;
            for (int j = 0; j < embed_dim; ++j) raw += static_cast<int32_t>(h1[j]) * wp[j];
            h2[k] = static_cast<int16_t>(std::clamp((raw + 64) >> 7, 0, Q7_ONE));
        }
        int32_t raw3 = b3;
        for (int k = 0; k < hidden_dim; ++k) raw3 += static_cast<int32_t>(h2[k]) * w3[k];
#endif
        const int64_t scaled = (static_cast<int64_t>(raw3) * scale_cp) >> 14;
        return static_cast<int>(std::clamp<int64_t>(scaled, -28000, 28000));
    }
};

inline MetaEvalRuntime& runtime() {
    static MetaEvalRuntime rt;
    return rt;
}

} // namespace meta_eval
