#pragma once
// =============================================================================
// lfnn_v4_eval.h - Timeline 3 "MLP co mat" (LFNN v4 Geometry-Augmented MLP)
// Bitboard geometry feature extractor + AVX2 int16 Q7 (=128) inference kernel.
// Matches tool/training/Timeline3/lfnn_v4_eyes.py bit-for-bit.
// =============================================================================
#include "board.h"
#include "movegen.h"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <vector>

namespace lfnn_v4 {

constexpr int INPUT_DIM = 1125;
constexpr int H1_DIM = 512;
constexpr int H2_DIM = 256;
constexpr int OUT_DIM = 4096;
constexpr int Q7_SCALE = 128;
constexpr int Q14_SCALE = 16384;

struct alignas(64) LFNNv4Storage {
    std::vector<int16_t> w1_q; // [1125 * 512]
    alignas(64) int16_t b1_q[H1_DIM];
    std::vector<int16_t> w2_q; // [256 * 512]
    alignas(64) int32_t b2_q[H2_DIM];
    std::vector<int16_t> w3_q; // [4096 * 256]
    alignas(64) int32_t b3_q[OUT_DIM];
};

static inline uint64_t xray_blockers(
    int ksq, uint64_t occ, uint64_t cand_mask,
    uint64_t diag_sliders, uint64_t ortho_sliders,
    const core::TeslaAttackMasks& masks) {
    if ((unsigned)ksq >= 64u) return 0ULL;
    uint64_t result = 0ULL;
    const uint64_t hit1_diag = core::tesla_bishop_attacks(ksq, occ) & occ;
    const uint64_t cand_d = hit1_diag & cand_mask;
    if (cand_d && diag_sliders) {
        uint64_t xray_d = core::tesla_bishop_attacks(ksq, occ ^ cand_d) & diag_sliders;
        while (xray_d) {
            const int s = core::tesla_pop_first(xray_d);
            result |= masks.between[ksq][s] & cand_d;
        }
    }
    const uint64_t hit1_ortho = core::tesla_rook_attacks(ksq, occ) & occ;
    const uint64_t cand_o = hit1_ortho & cand_mask;
    if (cand_o && ortho_sliders) {
        uint64_t xray_o = core::tesla_rook_attacks(ksq, occ ^ cand_o) & ortho_sliders;
        while (xray_o) {
            const int s = core::tesla_pop_first(xray_o);
            result |= masks.between[ksq][s] & cand_o;
        }
    }
    return result;
}

inline int extract_features_v4(const int board[64], bool white, int castling_rights, int* out_feats) {
    int n = 0;
    const bool stm_flip = !white;
    const int sq_mask = stm_flip ? 56 : 0;

    uint64_t my_pieces[7] = {};
    uint64_t op_pieces[7] = {};
    uint64_t my_occ = 0ULL, op_occ = 0ULL;
    int my_ksq = -1, op_ksq = -1;

    for (int sq = 0; sq < 64; ++sq) {
        const int piece = board[sq];
        if (!piece) continue;
        const bool is_mine = stm_flip ? (piece < 0) : (piece > 0);
        const int pt = std::abs(piece);
        const int ssq = sq ^ sq_mask;
        const uint64_t bit = uint64_t(1) << ssq;
        const int p_color = is_mine ? 0 : 6;
        out_feats[n++] = (p_color + (pt - 1)) * 64 + ssq;
        if (is_mine) {
            my_pieces[pt] |= bit;
            my_occ |= bit;
            if (pt == core::KING) my_ksq = ssq;
        } else {
            op_pieces[pt] |= bit;
            op_occ |= bit;
            if (pt == core::KING) op_ksq = ssq;
        }
    }

    // [768..772]: turn + STM-flipped castling rights
    out_feats[n++] = 768;
    if (stm_flip) {
        if (castling_rights & 4) out_feats[n++] = 769;
        if (castling_rights & 8) out_feats[n++] = 770;
        if (castling_rights & 1) out_feats[n++] = 771;
        if (castling_rights & 2) out_feats[n++] = 772;
    } else {
        if (castling_rights & 1) out_feats[n++] = 769;
        if (castling_rights & 2) out_feats[n++] = 770;
        if (castling_rights & 4) out_feats[n++] = 771;
        if (castling_rights & 8) out_feats[n++] = 772;
    }

    const uint64_t occ = my_occ | op_occ;
    const auto& masks = core::tesla_attack_masks();
    constexpr uint64_t FILE_A = UINT64_C(0x0101010101010101);
    constexpr uint64_t FILE_H = UINT64_C(0x8080808080808080);

    // Attack maps in STM orientation
    uint64_t my_atk = ((my_pieces[core::PAWN] & ~FILE_H) << 9) | ((my_pieces[core::PAWN] & ~FILE_A) << 7);
    uint64_t op_atk = ((op_pieces[core::PAWN] & ~FILE_A) >> 9) | ((op_pieces[core::PAWN] & ~FILE_H) >> 7);

    uint64_t bb = my_pieces[core::KNIGHT];
    while (bb) my_atk |= masks.knight[core::tesla_pop_first(bb)];
    bb = op_pieces[core::KNIGHT];
    while (bb) op_atk |= masks.knight[core::tesla_pop_first(bb)];

    if ((unsigned)my_ksq < 64u) my_atk |= masks.king_zone[my_ksq] & ~(uint64_t(1) << my_ksq);
    if ((unsigned)op_ksq < 64u) op_atk |= masks.king_zone[op_ksq] & ~(uint64_t(1) << op_ksq);

    const uint64_t my_diag = my_pieces[core::BISHOP] | my_pieces[core::QUEEN];
    const uint64_t my_ortho = my_pieces[core::ROOK] | my_pieces[core::QUEEN];
    const uint64_t op_diag = op_pieces[core::BISHOP] | op_pieces[core::QUEEN];
    const uint64_t op_ortho = op_pieces[core::ROOK] | op_pieces[core::QUEEN];

    bb = my_diag;
    while (bb) my_atk |= core::tesla_bishop_attacks(core::tesla_pop_first(bb), occ);
    bb = my_ortho;
    while (bb) my_atk |= core::tesla_rook_attacks(core::tesla_pop_first(bb), occ);
    bb = op_diag;
    while (bb) op_atk |= core::tesla_bishop_attacks(core::tesla_pop_first(bb), occ);
    bb = op_ortho;
    while (bb) op_atk |= core::tesla_rook_attacks(core::tesla_pop_first(bb), occ);

    const uint64_t my_pinned = xray_blockers(my_ksq, occ, my_occ, op_diag, op_ortho, masks);
    const uint64_t op_pinned = xray_blockers(op_ksq, occ, op_occ, my_diag, my_ortho, masks);
    const uint64_t disc_chk = xray_blockers(op_ksq, occ, my_occ, my_diag, my_ortho, masks);

    auto emit_bb = [&](uint64_t bits, int base_off) {
        while (bits) {
            out_feats[n++] = base_off + core::tesla_pop_first(bits);
        }
    };
    emit_bb(my_atk, 773);
    emit_bb(op_atk, 837);
    emit_bb(my_pinned, 901);
    emit_bb(op_pinned, 965);
    emit_bb(disc_chk, 1029);

    static constexpr int KZ_DR[8] = {-1, -1, -1,  0, 0,  1, 1, 1};
    static constexpr int KZ_DC[8] = {-1,  0,  1, -1, 1, -1, 0, 1};

    if ((unsigned)my_ksq < 64u) {
        const int kr = my_ksq >> 3, kc = my_ksq & 7;
        for (int j = 0; j < 8; ++j) {
            const int nr = kr + KZ_DR[j], nc = kc + KZ_DC[j];
            if ((unsigned)nr < 8u && (unsigned)nc < 8u) {
                const uint64_t nbit = uint64_t(1) << ((nr << 3) | nc);
                if (my_occ & nbit) out_feats[n++] = 1093 + j;
                if (op_atk & nbit) out_feats[n++] = 1101 + j;
            }
        }
    }
    if ((unsigned)op_ksq < 64u) {
        const int kr = op_ksq >> 3, kc = op_ksq & 7;
        for (int j = 0; j < 8; ++j) {
            const int nr = kr + KZ_DR[j], nc = kc + KZ_DC[j];
            if ((unsigned)nr < 8u && (unsigned)nc < 8u) {
                const uint64_t nbit = uint64_t(1) << ((nr << 3) | nc);
                if (op_occ & nbit) out_feats[n++] = 1109 + j;
                if (my_atk & nbit) out_feats[n++] = 1117 + j;
            }
        }
    }
    return n;
}

#if defined(__AVX2__)
static inline int hsum_epi32_avx2(__m256i v) {
    __m128i vlow = _mm256_castsi256_si128(v);
    __m128i vhigh = _mm256_extracti128_si256(v, 1);
    vlow = _mm_add_epi32(vlow, vhigh);
    __m128i high64 = _mm_unpackhi_epi64(vlow, vlow);
    vlow = _mm_add_epi32(vlow, high64);
    __m128i high32 = _mm_shuffle_epi32(vlow, _MM_SHUFFLE(1, 1, 1, 1));
    vlow = _mm_add_epi32(vlow, high32);
    return _mm_cvtsi128_si32(vlow);
}
#endif

inline void compute_h2(const LFNNv4Storage& st, const int* feats, int n_feats, int16_t h2_out[H2_DIM]) {
    alignas(64) int32_t acc1[H1_DIM];
    for (int j = 0; j < H1_DIM; ++j) acc1[j] = st.b1_q[j];

    const int16_t* w1_base = st.w1_q.data();
#if defined(__AVX2__)
    for (int i = 0; i < n_feats; ++i) {
        const int16_t* row = w1_base + static_cast<size_t>(feats[i]) * H1_DIM;
        for (int j = 0; j < H1_DIM; j += 32) {
            const __m128i* rp = reinterpret_cast<const __m128i*>(row + j);
            __m256i* ap = reinterpret_cast<__m256i*>(acc1 + j);
            ap[0] = _mm256_add_epi32(ap[0], _mm256_cvtepi16_epi32(_mm_loadu_si128(rp + 0)));
            ap[1] = _mm256_add_epi32(ap[1], _mm256_cvtepi16_epi32(_mm_loadu_si128(rp + 1)));
            ap[2] = _mm256_add_epi32(ap[2], _mm256_cvtepi16_epi32(_mm_loadu_si128(rp + 2)));
            ap[3] = _mm256_add_epi32(ap[3], _mm256_cvtepi16_epi32(_mm_loadu_si128(rp + 3)));
        }
    }
#else
    for (int i = 0; i < n_feats; ++i) {
        const int16_t* row = w1_base + static_cast<size_t>(feats[i]) * H1_DIM;
        for (int j = 0; j < H1_DIM; ++j) acc1[j] += row[j];
    }
#endif

    alignas(64) int16_t h1[H1_DIM];
    for (int j = 0; j < H1_DIM; ++j) {
        h1[j] = static_cast<int16_t>(std::clamp(acc1[j], 0, Q7_SCALE));
    }

    const int16_t* w2_base = st.w2_q.data();
#if defined(__AVX2__)
    const __m256i* h1p = reinterpret_cast<const __m256i*>(h1);
    for (int k = 0; k < H2_DIM; ++k) {
        const __m256i* rp = reinterpret_cast<const __m256i*>(w2_base + static_cast<size_t>(k) * H1_DIM);
        __m256i s0 = _mm256_setzero_si256();
        __m256i s1 = _mm256_setzero_si256();
        for (int t = 0; t < 32; t += 2) {
            s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(h1p[t + 0], _mm256_loadu_si256(rp + t + 0)));
            s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(h1p[t + 1], _mm256_loadu_si256(rp + t + 1)));
        }
        const int32_t raw = st.b2_q[k] + hsum_epi32_avx2(_mm256_add_epi32(s0, s1));
        h2_out[k] = static_cast<int16_t>(std::clamp((raw + 64) >> 7, 0, Q7_SCALE));
    }
#else
    for (int k = 0; k < H2_DIM; ++k) {
        int32_t raw = st.b2_q[k];
        const int16_t* rp = w2_base + static_cast<size_t>(k) * H1_DIM;
        for (int j = 0; j < H1_DIM; ++j) raw += static_cast<int32_t>(h1[j]) * rp[j];
        h2_out[k] = static_cast<int16_t>(std::clamp((raw + 64) >> 7, 0, Q7_SCALE));
    }
#endif
}

inline float score_move(const LFNNv4Storage& st, int stm_idx, const int16_t h2[H2_DIM]) {
    const int16_t* row = st.w3_q.data() + static_cast<size_t>(stm_idx) * H2_DIM;
#if defined(__AVX2__)
    const __m256i* hp = reinterpret_cast<const __m256i*>(h2);
    const __m256i* wp = reinterpret_cast<const __m256i*>(row);
    __m256i s0 = _mm256_madd_epi16(hp[0], _mm256_loadu_si256(wp + 0));
    __m256i s1 = _mm256_madd_epi16(hp[1], _mm256_loadu_si256(wp + 1));
    __m256i s2 = _mm256_madd_epi16(hp[2], _mm256_loadu_si256(wp + 2));
    __m256i s3 = _mm256_madd_epi16(hp[3], _mm256_loadu_si256(wp + 3));
    for (int t = 4; t < 16; t += 4) {
        s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(hp[t + 0], _mm256_loadu_si256(wp + t + 0)));
        s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(hp[t + 1], _mm256_loadu_si256(wp + t + 1)));
        s2 = _mm256_add_epi32(s2, _mm256_madd_epi16(hp[t + 2], _mm256_loadu_si256(wp + t + 2)));
        s3 = _mm256_add_epi32(s3, _mm256_madd_epi16(hp[t + 3], _mm256_loadu_si256(wp + t + 3)));
    }
    const __m256i tot = _mm256_add_epi32(_mm256_add_epi32(s0, s1), _mm256_add_epi32(s2, s3));
    const int32_t raw = st.b3_q[stm_idx] + hsum_epi32_avx2(tot);
#else
    int32_t raw = st.b3_q[stm_idx];
    for (int k = 0; k < H2_DIM; ++k) raw += static_cast<int32_t>(h2[k]) * row[k];
#endif
    return static_cast<float>(raw) * (1.0f / static_cast<float>(Q14_SCALE));
}

} // namespace lfnn_v4
