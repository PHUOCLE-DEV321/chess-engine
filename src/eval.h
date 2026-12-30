#pragma once
#include "board.h"
#include "meta_eval.h"
#include "pure_nnue.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <memory>
#include <mutex>
#include <thread>

namespace core {

inline bool g_use_dual_nnue = true;
inline bool g_use_meta_eval = false;
inline int g_dual_nnue_abs_thresh = 311;
inline int g_dual_nnue_win_margin = 105;

struct TeslaPosition : TeslaPositionBase {
    pure_nnue::Accumulator* acc_stack = nullptr;
    pure_nnue::SmallAccumulator* small_acc_stack = nullptr;
    tesla_wave::WaveAccNode* wave_acc_stack = nullptr;
    int acc_ply = 0;
    int acc_pool_slot = -1;
    int small_acc_pool_slot = -1;
    int wave_acc_pool_slot = -1;

    static __attribute__((always_inline)) bool use_wave_v5_inc() {
        const int ver = tesla_wave::runtime().model.version;
        return __builtin_expect(
            g_use_meta_eval && meta_eval::runtime().loaded && meta_eval::runtime().is_wave
            && tesla_wave::runtime().loaded && (ver == 5 || ver == 6), 0);
    }

    TeslaPosition() {
        acc_stack = pure_nnue::worker_acc_pool<0, pure_nnue::HIDDEN>().acquire(acc_pool_slot);
        small_acc_stack = pure_nnue::worker_acc_pool<1, pure_nnue::LEGACY_HIDDEN>().acquire(small_acc_pool_slot);
        wave_acc_stack = tesla_wave::worker_wave_pool().acquire(wave_acc_pool_slot);
        acc_ply = 0;
        acc_stack[0].revision = 0;
        acc_stack[0].state[0] = pure_nnue::ACC_NEED_REFRESH;
        acc_stack[0].state[1] = pure_nnue::ACC_NEED_REFRESH;
        small_acc_stack[0].revision = 0;
        small_acc_stack[0].state[0] = pure_nnue::ACC_NEED_REFRESH;
        small_acc_stack[0].state[1] = pure_nnue::ACC_NEED_REFRESH;
        wave_acc_stack[0].revision = 0;
        wave_acc_stack[0].bucket[0] = -1;
        wave_acc_stack[0].bucket[1] = -1;
        wave_acc_stack[0].state[0] = tesla_wave::WAVE_NEED_REFRESH;
        wave_acc_stack[0].state[1] = tesla_wave::WAVE_NEED_REFRESH;
    }
    explicit TeslaPosition(const int board[64]) : TeslaPositionBase(board) {
        acc_stack = pure_nnue::worker_acc_pool<0, pure_nnue::HIDDEN>().acquire(acc_pool_slot);
        small_acc_stack = pure_nnue::worker_acc_pool<1, pure_nnue::LEGACY_HIDDEN>().acquire(small_acc_pool_slot);
        wave_acc_stack = tesla_wave::worker_wave_pool().acquire(wave_acc_pool_slot);
        acc_ply = 0;
        if (use_wave_v5_inc()) {
            acc_stack[0].revision = 0;
            acc_stack[0].state[0] = pure_nnue::ACC_NEED_REFRESH;
            acc_stack[0].state[1] = pure_nnue::ACC_NEED_REFRESH;
            small_acc_stack[0].revision = 0;
            small_acc_stack[0].state[0] = pure_nnue::ACC_NEED_REFRESH;
            small_acc_stack[0].state[1] = pure_nnue::ACC_NEED_REFRESH;
            wave_acc_stack[0].refresh(*this, tesla_wave::worker_wave_finny());
        } else {
            wave_acc_stack[0].revision = 0;
            wave_acc_stack[0].bucket[0] = -1;
            wave_acc_stack[0].bucket[1] = -1;
            wave_acc_stack[0].state[0] = tesla_wave::WAVE_NEED_REFRESH;
            wave_acc_stack[0].state[1] = tesla_wave::WAVE_NEED_REFRESH;
            if (pure_nnue::runtime().loaded) {
                acc_stack[0].refresh(*this);
            } else {
                acc_stack[0].revision = 0;
                acc_stack[0].state[0] = pure_nnue::ACC_NEED_REFRESH;
                acc_stack[0].state[1] = pure_nnue::ACC_NEED_REFRESH;
            }
            if (pure_nnue::small_runtime().loaded) {
                small_acc_stack[0].refresh(*this, pure_nnue::small_runtime(), pure_nnue::worker_finny<1, pure_nnue::LEGACY_HIDDEN>());
            } else {
                small_acc_stack[0].revision = 0;
                small_acc_stack[0].state[0] = pure_nnue::ACC_NEED_REFRESH;
                small_acc_stack[0].state[1] = pure_nnue::ACC_NEED_REFRESH;
            }
        }
    }
    ~TeslaPosition() {
        pure_nnue::worker_acc_pool<0, pure_nnue::HIDDEN>().release(acc_stack, acc_pool_slot);
        pure_nnue::worker_acc_pool<1, pure_nnue::LEGACY_HIDDEN>().release(small_acc_stack, small_acc_pool_slot);
        tesla_wave::worker_wave_pool().release(wave_acc_stack, wave_acc_pool_slot);
    }
    TeslaPosition(const TeslaPosition& other) : TeslaPositionBase(other), acc_ply(other.acc_ply) {
        acc_stack = pure_nnue::worker_acc_pool<0, pure_nnue::HIDDEN>().acquire(acc_pool_slot);
        small_acc_stack = pure_nnue::worker_acc_pool<1, pure_nnue::LEGACY_HIDDEN>().acquire(small_acc_pool_slot);
        wave_acc_stack = tesla_wave::worker_wave_pool().acquire(wave_acc_pool_slot);
        std::memcpy(acc_stack, other.acc_stack, sizeof(pure_nnue::Accumulator) * (acc_ply + 1));
        std::memcpy(small_acc_stack, other.small_acc_stack, sizeof(pure_nnue::SmallAccumulator) * (acc_ply + 1));
        std::memcpy(wave_acc_stack, other.wave_acc_stack, sizeof(tesla_wave::WaveAccNode) * (acc_ply + 1));
    }
    TeslaPosition& operator=(const TeslaPosition& other) {
        if (this != &other) {
            TeslaPositionBase::operator=(other);
            acc_ply = other.acc_ply;
            std::memcpy(acc_stack, other.acc_stack, sizeof(pure_nnue::Accumulator) * (acc_ply + 1));
            std::memcpy(small_acc_stack, other.small_acc_stack, sizeof(pure_nnue::SmallAccumulator) * (acc_ply + 1));
            std::memcpy(wave_acc_stack, other.wave_acc_stack, sizeof(tesla_wave::WaveAccNode) * (acc_ply + 1));
        }
        return *this;
    }

    pure_nnue::Accumulator& current_acc() { return acc_stack[acc_ply]; }
    const pure_nnue::Accumulator& current_acc() const { return acc_stack[acc_ply]; }
    pure_nnue::SmallAccumulator& current_small_acc() { return small_acc_stack[acc_ply]; }
    const pure_nnue::SmallAccumulator& current_small_acc() const { return small_acc_stack[acc_ply]; }

    int phase() const { return std::min(raw_phase, TESLA_MAX_PHASE); }
    bool has_non_pawn_material(bool white) const {
        return (occupied[white ? 0 : 1] & ~(by_type[PAWN] | by_type[KING])) != 0;
    }

    void change_piece(int piece, int sq) {
        if (!piece) return;
        const int type = std::abs(piece), side = piece > 0 ? 0 : 1;
        const uint64_t bit = uint64_t(1) << sq;
        const uint64_t z = zob().table[sq][Zobrist::idx(piece)];
        occupied[side] ^= bit;
        by_type[type] ^= bit;
        if (type == KING) king_sq[side] = sq;
        toggle_piece_hashes(type, side, z);
    }

    __attribute__((always_inline)) void undo_base_move(
        const Move& move, int moved, int captured, int k0, int k1,
        uint64_t s_piece, uint64_t s_pawn, uint64_t s_np0, uint64_t s_np1,
        uint64_t s_minor, uint64_t s_major, int s_phase) {
        piece_hash = s_piece;
        pawn_hash = s_pawn;
        non_pawn_hash[0] = s_np0;
        non_pawn_hash[1] = s_np1;
        minor_hash = s_minor;
        major_hash = s_major;
        raw_phase = s_phase;
        king_sq[0] = k0;
        king_sq[1] = k1;
        if (__builtin_expect(!move.promo && move.flags == MOVE_NORMAL, 1)) {
            const int type = std::abs(moved), side = moved > 0 ? 0 : 1;
            const uint64_t from_to = (uint64_t(1) << move.from) | (uint64_t(1) << move.to);
            occupied[side] ^= from_to;
            by_type[type] ^= from_to;
            if (captured) {
                const int cap_type = std::abs(captured), cap_side = captured > 0 ? 0 : 1;
                const uint64_t to_bit = uint64_t(1) << move.to;
                occupied[cap_side] ^= to_bit;
                by_type[cap_type] ^= to_bit;
            }
            return;
        }
        auto toggle_bb = [&](int piece, int sq) {
            if (!piece) return;
            const int t = std::abs(piece), s = piece > 0 ? 0 : 1;
            const uint64_t bit = uint64_t(1) << sq;
            occupied[s] ^= bit;
            by_type[t] ^= bit;
        };
        const bool white = moved > 0;
        const int placed = move.promo ? (white ? move.promo : -move.promo) : moved;
        toggle_bb(moved, move.from);
        const int capture_sq = move.flags == MOVE_EN_PASSANT ? move.to + (white ? -8 : 8) : move.to;
        toggle_bb(captured, capture_sq);
        toggle_bb(placed, move.to);
        if (move.flags == MOVE_CASTLE_KING || move.flags == MOVE_CASTLE_QUEEN) {
            const int rank = white ? 0 : 56;
            toggle_bb(white ? ROOK : -ROOK, rank + (move.flags == MOVE_CASTLE_KING ? 7 : 0));
            toggle_bb(white ? ROOK : -ROOK, rank + (move.flags == MOVE_CASTLE_KING ? 5 : 3));
        }
    }

    __attribute__((always_inline)) void toggle_base_move(const Move& move, int moved, int captured, int sign, int k0, int k1) {
        if (!move.promo && move.flags == MOVE_NORMAL) {
            const int type = std::abs(moved), side = moved > 0 ? 0 : 1;
            const uint64_t from_to = (uint64_t(1) << move.from) | (uint64_t(1) << move.to);
            const int z_idx = Zobrist::idx(moved);
            const uint64_t z_delta = zob().table[move.from][z_idx] ^ zob().table[move.to][z_idx];
            occupied[side] ^= from_to;
            by_type[type] ^= from_to;
            toggle_piece_hashes(type, side, z_delta);
            if (captured) {
                raw_phase -= sign * TESLA_PHASE_WEIGHTS[std::abs(captured)];
                const int cap_type = std::abs(captured), cap_side = captured > 0 ? 0 : 1;
                const uint64_t to_bit = uint64_t(1) << move.to;
                const uint64_t cap_z = zob().table[move.to][Zobrist::idx(captured)];
                occupied[cap_side] ^= to_bit;
                by_type[cap_type] ^= to_bit;
                toggle_piece_hashes(cap_type, cap_side, cap_z);
            }
            if (sign > 0) {
                if (type == KING) king_sq[side] = move.to;
                if (captured && std::abs(captured) == KING) king_sq[captured > 0 ? 0 : 1] = move.to;
            } else {
                king_sq[0] = k0;
                king_sq[1] = k1;
            }
            return;
        }
        const bool white = moved > 0;
        const int placed = move.promo ? (white ? move.promo : -move.promo) : moved;
        raw_phase += sign * (TESLA_PHASE_WEIGHTS[std::abs(placed)]
            - TESLA_PHASE_WEIGHTS[std::abs(moved)] - TESLA_PHASE_WEIGHTS[std::abs(captured)]);
        change_piece(moved, move.from);
        const int capture_sq = move.flags == MOVE_EN_PASSANT ? move.to + (white ? -8 : 8) : move.to;
        change_piece(captured, capture_sq);
        change_piece(placed, move.to);
        if (move.flags == MOVE_CASTLE_KING || move.flags == MOVE_CASTLE_QUEEN) {
            const int rank = white ? 0 : 56;
            change_piece(white ? ROOK : -ROOK, rank + (move.flags == MOVE_CASTLE_KING ? 7 : 0));
            change_piece(white ? ROOK : -ROOK, rank + (move.flags == MOVE_CASTLE_KING ? 5 : 3));
        }
        if (sign < 0) {
            king_sq[0] = k0;
            king_sq[1] = k1;
        }
    }

    template <int MAX_H>
    __attribute__((always_inline)) static void push_acc_step(
        pure_nnue::AccumulatorT<MAX_H>* stack, int cur_ply, const Move& move, int moved, int captured, const pure_nnue::Weights& w) {
        const auto& prev = stack[cur_ply];
        auto& cur = stack[cur_ply + 1];
        cur.move = move;
        cur.moved = static_cast<int16_t>(moved);
        cur.captured = static_cast<int16_t>(captured);
        cur.revision = prev.revision;
        if (__builtin_expect(std::abs(moved) != KING && std::abs(captured) != KING, 1)) {
            cur.ksq[0] = prev.ksq[0]; cur.ksq[1] = prev.ksq[1];
            cur.bucket[0] = prev.bucket[0]; cur.bucket[1] = prev.bucket[1];
            cur.hmirror[0] = prev.hmirror[0]; cur.hmirror[1] = prev.hmirror[1];
            cur.state[0] = pure_nnue::ACC_NEED_UPDATE;
            cur.state[1] = pure_nnue::ACC_NEED_UPDATE;
        } else if (std::abs(moved) == KING) {
            const int pov = (moved > 0) ? 0 : 1;
            const int opp = pov ^ 1;
            cur.ksq[opp] = prev.ksq[opp];
            cur.bucket[opp] = prev.bucket[opp];
            cur.hmirror[opp] = prev.hmirror[opp];
            cur.state[opp] = (captured && std::abs(captured) == KING)
                ? pure_nnue::ACC_NEED_REFRESH : pure_nnue::ACC_NEED_UPDATE;
            cur.ksq[pov] = move.to;
            const int nb = pure_nnue::compute_bucket(pov, move.to, w);
            const int nh = pure_nnue::compute_hmirror(pov, move.to);
            cur.bucket[pov] = nb;
            cur.hmirror[pov] = nh;
            cur.state[pov] = (nb != prev.bucket[pov] || nh != prev.hmirror[pov])
                ? pure_nnue::ACC_NEED_REFRESH : pure_nnue::ACC_NEED_UPDATE;
        } else {
            cur.ksq[0] = prev.ksq[0]; cur.ksq[1] = prev.ksq[1];
            cur.bucket[0] = prev.bucket[0]; cur.bucket[1] = prev.bucket[1];
            cur.hmirror[0] = prev.hmirror[0]; cur.hmirror[1] = prev.hmirror[1];
            cur.state[0] = pure_nnue::ACC_NEED_REFRESH;
            cur.state[1] = pure_nnue::ACC_NEED_REFRESH;
        }
    }

    __attribute__((always_inline)) static void push_wave_step(
        tesla_wave::WaveAccNode* stack, int cur_ply, const Move& move, int moved, int captured) {
        const auto& prev = stack[cur_ply];
        auto& cur = stack[cur_ply + 1];
        cur.move = move;
        cur.moved = static_cast<int16_t>(moved);
        cur.captured = static_cast<int16_t>(captured);
        cur.revision = prev.revision;
        if (__builtin_expect(std::abs(moved) != KING && std::abs(captured) != KING, 1)) {
            cur.ksq[0] = prev.ksq[0]; cur.ksq[1] = prev.ksq[1];
            cur.bucket[0] = prev.bucket[0]; cur.bucket[1] = prev.bucket[1];
            cur.hmirror[0] = prev.hmirror[0]; cur.hmirror[1] = prev.hmirror[1];
            cur.state[0] = tesla_wave::WAVE_NEED_UPDATE;
            cur.state[1] = tesla_wave::WAVE_NEED_UPDATE;
        } else if (std::abs(moved) == KING) {
            const int pov = (moved > 0) ? 0 : 1;
            const int opp = pov ^ 1;
            cur.ksq[opp] = prev.ksq[opp];
            cur.bucket[opp] = prev.bucket[opp];
            cur.hmirror[opp] = prev.hmirror[opp];
            cur.state[opp] = (captured && std::abs(captured) == KING)
                ? tesla_wave::WAVE_NEED_REFRESH : tesla_wave::WAVE_NEED_UPDATE;
            cur.ksq[pov] = int16_t(move.to);
            const int own_k = pov ? (move.to ^ 56) : move.to;
            int nh = 0;
            const int nb = tesla_wave::own_king_bucket(own_k, nh);
            cur.bucket[pov] = int16_t(nb);
            cur.hmirror[pov] = int16_t(nh);
            cur.state[pov] = (nb != prev.bucket[pov] || nh != prev.hmirror[pov])
                ? tesla_wave::WAVE_NEED_REFRESH : tesla_wave::WAVE_NEED_UPDATE;
        } else {
            cur.ksq[0] = prev.ksq[0]; cur.ksq[1] = prev.ksq[1];
            cur.bucket[0] = prev.bucket[0]; cur.bucket[1] = prev.bucket[1];
            cur.hmirror[0] = prev.hmirror[0]; cur.hmirror[1] = prev.hmirror[1];
            cur.state[0] = tesla_wave::WAVE_NEED_REFRESH;
            cur.state[1] = tesla_wave::WAVE_NEED_REFRESH;
        }
    }

    __attribute__((always_inline)) bool push_nnue_move(const Move& move, int moved, int captured) {
        if (__builtin_expect(acc_ply + 1 >= pure_nnue::ACC_STACK_SIZE, 0)) {
            acc_stack[acc_ply].state[0] = pure_nnue::ACC_NEED_REFRESH;
            acc_stack[acc_ply].state[1] = pure_nnue::ACC_NEED_REFRESH;
            small_acc_stack[acc_ply].state[0] = pure_nnue::ACC_NEED_REFRESH;
            small_acc_stack[acc_ply].state[1] = pure_nnue::ACC_NEED_REFRESH;
            wave_acc_stack[acc_ply].bucket[0] = -1;
            wave_acc_stack[acc_ply].bucket[1] = -1;
            wave_acc_stack[acc_ply].state[0] = tesla_wave::WAVE_NEED_REFRESH;
            wave_acc_stack[acc_ply].state[1] = tesla_wave::WAVE_NEED_REFRESH;
            return false;
        }
        if (use_wave_v5_inc()) {
            push_wave_step(wave_acc_stack, acc_ply, move, moved, captured);
            acc_stack[acc_ply + 1].revision = 0;
            small_acc_stack[acc_ply + 1].revision = 0;
            ++acc_ply;
            return true;
        }
        wave_acc_stack[acc_ply + 1].revision = 0;
        wave_acc_stack[acc_ply + 1].bucket[0] = -1;
        wave_acc_stack[acc_ply + 1].bucket[1] = -1;
        wave_acc_stack[acc_ply + 1].state[0] = tesla_wave::WAVE_NEED_REFRESH;
        wave_acc_stack[acc_ply + 1].state[1] = tesla_wave::WAVE_NEED_REFRESH;
        push_acc_step(acc_stack, acc_ply, move, moved, captured, pure_nnue::runtime());
        if (g_use_dual_nnue && pure_nnue::small_runtime().loaded) {
            push_acc_step(small_acc_stack, acc_ply, move, moved, captured, pure_nnue::small_runtime());
        } else {
            small_acc_stack[acc_ply + 1].revision = 0;
            small_acc_stack[acc_ply + 1].state[0] = pure_nnue::ACC_NEED_REFRESH;
            small_acc_stack[acc_ply + 1].state[1] = pure_nnue::ACC_NEED_REFRESH;
        }
        ++acc_ply;
        return true;
    }

    void apply_move(const Move& move, int moved, int captured, bool update_network = true) {
        toggle_base_move(move, moved, captured, 1, king_sq[0], king_sq[1]);
        acc_stack[acc_ply].state[0] = pure_nnue::ACC_NEED_REFRESH;
        acc_stack[acc_ply].state[1] = pure_nnue::ACC_NEED_REFRESH;
        small_acc_stack[acc_ply].state[0] = pure_nnue::ACC_NEED_REFRESH;
        small_acc_stack[acc_ply].state[1] = pure_nnue::ACC_NEED_REFRESH;
        wave_acc_stack[acc_ply].bucket[0] = -1;
        wave_acc_stack[acc_ply].bucket[1] = -1;
        wave_acc_stack[acc_ply].state[0] = tesla_wave::WAVE_NEED_REFRESH;
        wave_acc_stack[acc_ply].state[1] = tesla_wave::WAVE_NEED_REFRESH;
        if (update_network) {
            if (use_wave_v5_inc()) {
                ensure_wave();
            } else {
                ensure_nnue();
                if (g_use_dual_nnue && pure_nnue::small_runtime().loaded) ensure_small_nnue();
            }
        }
    }

    template <int MAX_H>
    void ensure_acc_stack(pure_nnue::AccumulatorT<MAX_H>* stack, const pure_nnue::Weights& w, pure_nnue::FinnyTableT<MAX_H>& finny) {
        if (!w.loaded) return;
        auto& cur = stack[acc_ply];
        if (__builtin_expect(cur.revision != w.revision, 0)) {
            for (int k = 0; k < acc_ply; ++k) stack[k].revision = 0;
            cur.refresh(*this, w, finny);
            return;
        }
        for (int pov = 0; pov < 2; ++pov) {
            if (cur.state[pov] == pure_nnue::ACC_COMPUTED) continue;
            if (cur.state[pov] == pure_nnue::ACC_NEED_REFRESH) {
                cur.refresh_pov(pov, *this, w, finny);
                continue;
            }
            int anc = acc_ply - 1;
            while (anc >= 0 && stack[anc].revision == w.revision
                   && stack[anc].state[pov] == pure_nnue::ACC_NEED_UPDATE) {
                --anc;
            }
            if (anc < 0 || stack[anc].revision != w.revision
                || stack[anc].state[pov] != pure_nnue::ACC_COMPUTED) {
                cur.refresh_pov(pov, *this, w, finny);
            } else {
                for (int k = anc + 1; k <= acc_ply; ++k) {
                    stack[k].apply_step_pov(pov, stack[k - 1], w);
                }
            }
        }
    }

    void ensure_nnue() {
        ensure_acc_stack(acc_stack, pure_nnue::runtime(), pure_nnue::worker_finny<0, pure_nnue::HIDDEN>());
    }

    void ensure_small_nnue() {
        ensure_acc_stack(small_acc_stack, pure_nnue::small_runtime(), pure_nnue::worker_finny<1, pure_nnue::LEGACY_HIDDEN>());
    }

    void ensure_wave() {
        if (!tesla_wave::runtime().loaded) return;
        const uint64_t rev = tesla_wave::runtime().revision;
        auto& finny = tesla_wave::worker_wave_finny();
        auto& cur = wave_acc_stack[acc_ply];
        if (__builtin_expect(cur.revision != rev, 0)) {
            for (int k = 0; k < acc_ply; ++k) wave_acc_stack[k].revision = 0;
            cur.refresh(*this, finny);
            return;
        }
        for (int pov = 0; pov < 2; ++pov) {
            if (cur.state[pov] == tesla_wave::WAVE_COMPUTED) continue;
            if (cur.state[pov] == tesla_wave::WAVE_NEED_REFRESH) {
                cur.refresh_pov(pov, *this, finny);
                continue;
            }
            int anc = acc_ply - 1;
            while (anc >= 0 && wave_acc_stack[anc].revision == rev
                   && wave_acc_stack[anc].state[pov] == tesla_wave::WAVE_NEED_UPDATE) {
                --anc;
            }
            if (anc < 0 || wave_acc_stack[anc].revision != rev
                || wave_acc_stack[anc].state[pov] != tesla_wave::WAVE_COMPUTED) {
                cur.refresh_pov(pov, *this, finny);
            } else {
                for (int k = anc + 1; k <= acc_ply; ++k) {
                    wave_acc_stack[k].apply_step_pov(pov, wave_acc_stack[k - 1]);
                }
            }
        }
    }
};

struct TeslaMoveGuard {
    TeslaPosition& current;
    const Move move;
    const int moved, captured;
    const int k0, k1;
    const uint64_t s_piece, s_pawn, s_np0, s_np1, s_minor, s_major;
    const int s_phase;
    const bool pushed;

    TeslaMoveGuard(TeslaPosition& state, const Move& move, int moved, int captured, bool defer_network = false)
        : current(state), move(move), moved(moved), captured(captured),
          k0(state.king_sq[0]), k1(state.king_sq[1]),
          s_piece(state.piece_hash), s_pawn(state.pawn_hash),
          s_np0(state.non_pawn_hash[0]), s_np1(state.non_pawn_hash[1]),
          s_minor(state.minor_hash), s_major(state.major_hash),
          s_phase(state.raw_phase),
          pushed(state.push_nnue_move(move, moved, captured)) {
        current.toggle_base_move(move, moved, captured, 1, k0, k1);
        if (!defer_network) {
            if (TeslaPosition::use_wave_v5_inc()) current.ensure_wave();
            else current.ensure_nnue();
        }
    }
    ~TeslaMoveGuard() {
        if (__builtin_expect(pushed, 1)) --current.acc_ply;
        current.undo_base_move(move, moved, captured, k0, k1, s_piece, s_pawn, s_np0, s_np1, s_minor, s_major, s_phase);
    }
    TeslaMoveGuard(const TeslaMoveGuard&) = delete;
    TeslaMoveGuard& operator=(const TeslaMoveGuard&) = delete;
};

struct alignas(16) TeslaEvalCacheEntry {
    uint64_t key_tag = 0;
    uint32_t sig = 0;
    int16_t score = 0;
    int16_t used_small = 0;
};
static_assert(sizeof(TeslaEvalCacheEntry) == 16, "TeslaEvalCacheEntry must fit cleanly (4 per 64B cache line)");

struct TeslaSharedEvalCache {
    TeslaEvalCacheEntry* entries;
    const uint64_t epoch;
    TeslaSharedEvalCache(TeslaEvalCacheEntry* data, uint64_t age) : entries(data), epoch(age) {}
};
inline thread_local TeslaSharedEvalCache* tesla_shared_cache = nullptr;

struct TeslaEvalCache {
    static constexpr int COUNT = 1 << 16; // 65,536 * 16B = 1 MB (4 entries/cache line)
    std::unique_ptr<TeslaEvalCacheEntry[]> entries;
    uint64_t epoch = 1;
    long long hits = 0, misses = 0;
    bool enabled = true;

    explicit TeslaEvalCache(bool allocate = true)
        : entries(allocate ? std::make_unique<TeslaEvalCacheEntry[]>(COUNT) : nullptr) {}

    void clear() { ++epoch; hits = misses = 0; }
    static uint32_t kernel_id() { return 0; }
    static uint32_t pos_sig32(const TeslaPosition& p) {
        const uint64_t s = p.pawn_hash ^ (p.non_pawn_hash[0] * 0x9e3779b97f4a7c15ULL) ^ p.occupied[0];
        return static_cast<uint32_t>(s ^ (s >> 32)) | 1u;
    }
    static uint64_t eval_key(const TeslaPosition& p, bool white) {
        return white ? p.piece_hash : (p.piece_hash ^ zob().side_key);
    }
    static uint64_t epoch_salt(uint64_t ep) {
        return (ep * 0x9e3779b97f4a7c15ULL)
             ^ (pure_nnue::runtime().revision * 0xbf58476d1ce4e5b9ULL)
             ^ (pure_nnue::small_runtime().revision * 0x94d049bb133111ebULL)
             ^ (g_use_dual_nnue ? UINT64_C(0x517cc1b727220a95) : 0ULL)
             ^ (g_use_meta_eval ? UINT64_C(0xa5a55a5a0f0ff0f0) : 0ULL)
             ^ (meta_eval::runtime().revision * 0x9e3779b97f4a7c15ULL)
             ^ (static_cast<uint64_t>(g_dual_nnue_abs_thresh) * 1315423911ULL);
    }
    bool probe(const TeslaPosition& p, bool white, int& stm_score) {
        if (!enabled) return false;
        const uint64_t key = eval_key(p, white);
        const size_t slot = (key ^ (key >> 32)) & (COUNT - 1);
        const uint64_t tag = key ^ epoch_salt(epoch);
        const auto& e = entries.get()[slot];
        if (e.key_tag == tag && e.sig == pos_sig32(p)) {
            ++hits;
            stm_score = e.score;
            return true;
        }
        ++misses; return false;
    }
    __attribute__((always_inline)) void store_slot(size_t slot, uint64_t tag, uint32_t sig, int stm_score, bool used_small = false) {
        if (!enabled) return;
        auto& e = entries.get()[slot];
        e.key_tag = tag;
        e.sig = sig;
        e.score = static_cast<int16_t>(std::clamp(stm_score, -28000, 28000));
        e.used_small = used_small ? 1 : 0;
    }
    void store(const TeslaPosition& p, bool white, int stm_score, bool used_small = false) {
        if (!enabled) return;
        const uint64_t key = eval_key(p, white);
        const size_t slot = (key ^ (key >> 32)) & (COUNT - 1);
        const uint64_t tag = key ^ epoch_salt(epoch);
        store_slot(slot, tag, pos_sig32(p), stm_score, used_small);
    }
};

inline thread_local TeslaEvalCache* tesla_worker_cache = nullptr;
inline TeslaEvalCache& tesla_eval_cache() {
    if (tesla_worker_cache) return *tesla_worker_cache;
    static TeslaEvalCache cache;
    return cache;
}

inline int apply_endgame_scale(int stm_score, bool white, const TeslaPositionBase& pos) {
    if (stm_score == 0 || std::abs(stm_score) >= TB_WIN_THRESHOLD || pos.raw_phase > 8) {
        return stm_score;
    }
    const int strong = (stm_score > 0) ? (white ? 0 : 1) : (white ? 1 : 0);
    const int weak = strong ^ 1;
    const uint64_t s_occ = pos.occupied[strong];
    const uint64_t w_occ = pos.occupied[weak];

    const int sP = __builtin_popcountll(s_occ & pos.by_type[PAWN]);
    const int wP = __builtin_popcountll(w_occ & pos.by_type[PAWN]);
    const int sN = __builtin_popcountll(s_occ & pos.by_type[KNIGHT]);
    const int wN = __builtin_popcountll(w_occ & pos.by_type[KNIGHT]);
    const int sB = __builtin_popcountll(s_occ & pos.by_type[BISHOP]);
    const int wB = __builtin_popcountll(w_occ & pos.by_type[BISHOP]);
    const int sR = __builtin_popcountll(s_occ & pos.by_type[ROOK]);
    const int wR = __builtin_popcountll(w_occ & pos.by_type[ROOK]);
    const int sQ = __builtin_popcountll(s_occ & pos.by_type[QUEEN]);
    const int wQ = __builtin_popcountll(w_occ & pos.by_type[QUEEN]);
    const int sMinors = sN + sB;
    const int wMinors = wN + wB;

    constexpr uint64_t DARK_SQ = UINT64_C(0x55AA55AA55AA55AA);
    constexpr uint64_t FILE_A = UINT64_C(0x0101010101010101);
    constexpr uint64_t FILE_H = UINT64_C(0x8080808080808080);

    auto cheb = [](int a, int b) -> int {
        return std::max(std::abs((a >> 3) - (b >> 3)), std::abs((a & 7) - (b & 7)));
    };

    const int sk = pos.king_sq[strong];
    const int wk = pos.king_sq[weak];
    int scale = 64;
    int bonus = 0;

    if (sP + wP == 0) {
        if (wQ == 0 && wR == 0 && wMinors == 0 && sk >= 0 && wk >= 0) {
            if (sQ == 0 && sR == 0 && sB == 0 && sN == 2) {
                scale = 4; // KNN vs K: cannot force mate
            } else if (sQ == 0 && sR == 0 && sB == 1 && sN == 1) {
                const bool dark_b = ((s_occ & pos.by_type[BISHOP]) & DARK_SQ) != 0;
                const int c1 = dark_b ? 0 : 7;
                const int c2 = dark_b ? 63 : 56;
                const int d_corner = std::min(cheb(wk, c1), cheb(wk, c2));
                const int d_kings = cheb(sk, wk);
                bonus = (7 - d_corner) * 14 + (7 - d_kings) * 4;
            } else if (sQ > 0 || sR > 0 || sB >= 2) {
                const int wr = wk >> 3, wc = wk & 7;
                const int edge = std::min(std::min(wr, 7 - wr), std::min(wc, 7 - wc));
                const int d_kings = cheb(sk, wk);
                bonus = (3 - edge) * 6 + (7 - d_kings) * 3;
            }
        } else if (sQ == 0 && wQ == 0 && sR == 0 && wR == 0) {
            if (sMinors <= 1 && wMinors <= 1) {
                scale = 8; // KNvKN, KBvKN, KBvKB
            } else if (sMinors == 2 && wMinors >= 1) {
                scale = (sB == 2 && wN == 1 && wB == 0) ? 38 : 16;
            }
        } else if (sQ == 0 && wQ == 0 && sR == 1 && wR == 1 && sMinors == 1 && wMinors == 0) {
            scale = 22; // KR+minor vs KR
        }
    } else if (wQ == 0 && wR == 0 && wMinors == 0 && wP == 0 &&
               sQ == 0 && sR == 0 && sN == 0 && sB >= 1 && sP >= 1 && wk >= 0) {
        const uint64_t spawns = s_occ & pos.by_type[PAWN];
        if ((spawns & ~FILE_A) == 0 || (spawns & ~FILE_H) == 0) {
            const int pawn_file = (spawns & FILE_A) ? 0 : 7;
            const int promo_sq = (strong == 0 ? 56 : 0) + pawn_file;
            const bool promo_dark = (DARK_SQ & (uint64_t(1) << promo_sq)) != 0;
            const uint64_t sbishops = s_occ & pos.by_type[BISHOP];
            const bool has_right_b = promo_dark ? ((sbishops & DARK_SQ) != 0) : ((sbishops & ~DARK_SQ) != 0);
            if (!has_right_b) {
                const int wr = wk >> 3, wc = wk & 7;
                const bool near_corner = cheb(wk, promo_sq) <= 1
                    || (std::abs(wc - pawn_file) <= 1 && ((strong == 0 && wr >= 6) || (strong == 1 && wr <= 1)));
                if (near_corner) scale = 4; // Wrong-bishop + rook-pawn fortress
            }
        }
    } else if (sQ == 0 && wQ == 0 && sB == 1 && wB == 1 &&
               (pos.by_type[BISHOP] & DARK_SQ) != 0 && (pos.by_type[BISHOP] & ~DARK_SQ) != 0) {
        if (sN == 0 && wN == 0 && sR == 0 && wR == 0) {
            const int pdiff = std::abs(sP - wP);
            if (sP + wP <= 6 && pdiff <= 1) scale = 36;
            else if (pdiff <= 2) scale = 44;
        } else if (sR == wR && sN == wN) {
            scale = 52;
        }
    } else if (sQ == 0 && wQ == 0 && sMinors == 0 && wMinors == 0 && sR == 1 && wR == 1) {
        if (sP == wP && sP <= 2) {
            scale = 50;
        } else if (sP == 1 && wP == 0 && wk >= 0) {
            const int psq = __builtin_ctzll(s_occ & pos.by_type[PAWN]);
            const int wr = wk >> 3, wc = wk & 7;
            const int pr = psq >> 3, pc = psq & 7;
            const bool defender_in_front = (std::abs(wc - pc) <= 1)
                && ((strong == 0 && wr > pr && wr >= 6) || (strong == 1 && wr < pr && wr <= 1));
            scale = defender_in_front ? 44 : 56;
        }
    }

    int out = (stm_score * scale) / 64;
    if (bonus != 0) {
        out += (stm_score > 0) ? bonus : -bonus;
    }
    return std::clamp(out, -28000, 28000);
}

inline int evaluate_position_dual(const int board[64], bool white, int alpha, int beta, bool has_window,
                                  TeslaPosition& position, TeslaEvalCache& cache, bool* out_lazy_window = nullptr,
                                  bool* out_used_small = nullptr) {
    if (out_lazy_window) *out_lazy_window = false;
    if (out_used_small) *out_used_small = false;
    if (__builtin_expect(!pure_nnue::runtime().loaded && !(g_use_meta_eval && meta_eval::runtime().loaded), 0)) return pure_nnue::evaluate_fallback(board, white);

    size_t c_slot = 0;
    uint64_t c_tag = 0;
    uint32_t c_sig = 0;
    if (__builtin_expect(cache.enabled, 1)) {
        const uint64_t key = TeslaEvalCache::eval_key(position, white);
        c_slot = (key ^ (key >> 32)) & (TeslaEvalCache::COUNT - 1);
        c_tag = key ^ TeslaEvalCache::epoch_salt(cache.epoch);
        c_sig = TeslaEvalCache::pos_sig32(position);
        const auto& e = cache.entries.get()[c_slot];
        if (e.key_tag == c_tag && e.sig == c_sig) {
            ++cache.hits;
            if (out_used_small) *out_used_small = (e.used_small != 0);
            return e.score;
        }
        ++cache.misses;
    }

    if (__builtin_expect(g_use_meta_eval && meta_eval::runtime().loaded, 0)) {
        if (TeslaPosition::use_wave_v5_inc()) {
            position.ensure_wave();
            const int wave_score = position.wave_acc_stack[position.acc_ply].evaluate(white, position);
            cache.store_slot(c_slot, c_tag, c_sig, wave_score, false);
            return wave_score;
        }
        const int meta_score = meta_eval::runtime().evaluate(board, position.occupied[0] | position.occupied[1], white);
        cache.store_slot(c_slot, c_tag, c_sig, meta_score, false);
        return meta_score;
    }

    const int piece_count = __builtin_popcountll(position.occupied[0] | position.occupied[1]);
    if (g_use_dual_nnue && pure_nnue::runtime().is_deep && pure_nnue::small_runtime().loaded) {
        position.ensure_small_nnue();
        const int small_score = apply_endgame_scale(
            position.current_small_acc().evaluate(white, piece_count, pure_nnue::small_runtime()),
            white, position);
        if (std::abs(small_score) >= g_dual_nnue_abs_thresh) {
            cache.store_slot(c_slot, c_tag, c_sig, small_score, true);
            if (out_used_small) *out_used_small = true;
            return small_score;
        }
        if (has_window && (small_score + g_dual_nnue_win_margin <= alpha
                           || small_score - g_dual_nnue_win_margin >= beta)) {
            if (out_lazy_window) *out_lazy_window = true;
            if (out_used_small) *out_used_small = true;
            return small_score;
        }
    }

    position.ensure_nnue();
    const int raw_score = position.current_acc().evaluate(white, piece_count);
    const int stm_score = apply_endgame_scale(raw_score, white, position);
    cache.store_slot(c_slot, c_tag, c_sig, stm_score, false);
    return stm_score;
}

inline int evaluate_position(const int board[64], bool white, TeslaPosition& position, TeslaEvalCache& cache) {
    return evaluate_position_dual(board, white, 0, 0, false, position, cache, nullptr);
}

inline int evaluate_position_qsearch(const int board[64], bool white, int alpha, int beta,
                                     TeslaPosition& position, TeslaEvalCache& cache,
                                     bool has_window = true, bool* out_lazy_window = nullptr) {
    return evaluate_position_dual(board, white, alpha, beta, has_window, position, cache, out_lazy_window);
}

inline int evaluate_position(const int board[64], bool white, TeslaPosition& position) {
    return evaluate_position(board, white, position, tesla_eval_cache());
}

inline int evaluate_position(const int board[64], bool white) {
    TeslaPosition position(board);
    return evaluate_position(board, white, position);
}

} // namespace core
