#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <memory>
#include <cassert>
#include <random>

namespace core {

// Piece constants: 1..6 = Pawn, Knight, Bishop, Rook, Queen, King (positive = white, negative = black)
constexpr int EMPTY = 0, PAWN = 1, KNIGHT = 2, BISHOP = 3, ROOK = 4, QUEEN = 5, KING = 6;

// Move flags
constexpr int MOVE_NORMAL = 0, MOVE_EN_PASSANT = 1, MOVE_CASTLE_KING = 2, MOVE_CASTLE_QUEEN = 3;

// Castling rights bitmask
constexpr int CASTLE_WK = 1, CASTLE_WQ = 2, CASTLE_BK = 4, CASTLE_BQ = 8;
constexpr int CASTLE_ALL = CASTLE_WK | CASTLE_WQ | CASTLE_BK | CASTLE_BQ;

// Sentinel for ep_square: -1 = none, -2 = EP_DISABLED (no ep tracking)
constexpr int EP_DISABLED = -2;

constexpr int MAX_PLY = 128;
constexpr int MAX_MOVES = 256;
constexpr int INF = 1'000'000;
constexpr int MATE_VALUE = 100'000;
constexpr int MATE_THRESHOLD = MATE_VALUE - MAX_PLY;
constexpr int TB_VALUE = MATE_VALUE - 2 * MAX_PLY;
constexpr int TB_WIN_THRESHOLD = TB_VALUE - MAX_PLY;
constexpr int DRAW_VALUE = 0;
enum : uint8_t { BOUND_NONE = 0, BOUND_EXACT = 1, BOUND_LOWER = 2, BOUND_UPPER = 3 };

constexpr int PIECE_VALUES[7] = {0, 100, 320, 330, 500, 900, 20000};
constexpr int TESLA_MAX_PHASE = 24;
constexpr int TESLA_PHASE_WEIGHTS[7] = {0, 0, 1, 1, 2, 4, 0};

inline bool on_board(int r, int c) { return (unsigned)r < 8u && (unsigned)c < 8u; }
inline int mirror_sq(int sq) { int r = sq / 8, c = sq % 8; return (7 - r) * 8 + c; }

// Compact 8-byte Move struct
struct Move {
    int8_t from = 0;
    int8_t to = 0;
    uint8_t promo : 7;    // 0 = none; 2..5 = KNIGHT..QUEEN
    uint8_t is_capture : 1;
    uint8_t flags = MOVE_NORMAL;
    int32_t score = 0;    // move ordering score, not in TT

    constexpr Move() : from(0), to(0), promo(0), is_capture(0), flags(MOVE_NORMAL), score(0) {}
    constexpr Move(int f, int t, int p = 0, int cap = 0, int sc = 0, int fl = MOVE_NORMAL)
        : from(int8_t(f)), to(int8_t(t)), promo(uint8_t(p)),
          is_capture(uint8_t(cap != 0)), flags(uint8_t(fl)), score(sc) {}

    bool operator==(const Move& o) const {
        return from == o.from && to == o.to && promo == o.promo;
    }
};
static_assert(sizeof(Move) == 8, "Move must be compact 8 bytes");
inline const Move NO_MOVE = Move{-1, -1, 0, 0, 0, MOVE_NORMAL};
inline bool is_null(const Move& m) { return m.from < 0; }

// Zobrist Hashing
struct Zobrist {
    uint64_t table[64][13];
    uint64_t side_key;
    uint64_t castle_key[16];
    uint64_t ep_key[66];
    Zobrist() {
        std::mt19937_64 rng(123456789ULL);
        for (int i = 0; i < 64; ++i)
            for (int j = 0; j < 13; ++j)
                table[i][j] = rng();
        side_key = rng();
        castle_key[0] = 0ULL;
        for (int i = 1; i < 16; ++i) castle_key[i] = rng();
        for (int i = 0; i < 64; ++i) ep_key[i] = rng();
        ep_key[64] = 0ULL;   // -1 (no ep)
        ep_key[65] = rng();  // EP_DISABLED (-2)
    }
    static inline int idx(int piece) { return piece > 0 ? piece : (-piece + 6); }
};
inline const Zobrist g_zobrist{};
inline const Zobrist& zob() { return g_zobrist; }

inline uint64_t compute_hash(const int board[64], bool white_to_move) {
    uint64_t h = 0;
    for (int i = 0; i < 64; ++i) {
        int p = board[i];
        if (p) h ^= zob().table[i][Zobrist::idx(p)];
    }
    if (!white_to_move) h ^= zob().side_key;
    return h;
}

inline uint64_t compute_pawn_hash(const int board[64]) {
    uint64_t h = 0;
    for (int i = 0; i < 64; ++i) {
        int p = board[i];
        if (std::abs(p) == PAWN) h ^= zob().table[i][Zobrist::idx(p)];
    }
    return h;
}

inline uint64_t strip_side(uint64_t full_hash, bool white_to_move) {
    return white_to_move ? full_hash : (full_hash ^ zob().side_key);
}

inline uint64_t tt_legal_hash(uint64_t piece_side_hash, int castling_rights, int ep_square) {
    const int ep_idx = ((unsigned)ep_square < 64u) ? ep_square : (ep_square == EP_DISABLED ? 65 : 64);
    return piece_side_hash ^ zob().castle_key[castling_rights & 15] ^ zob().ep_key[ep_idx];
}

// Stack-only move storage without dynamic allocation
struct TeslaMoveStorage {
    Move slots[MAX_PLY + 8][2][MAX_MOVES];
    Move temporary[MAX_MOVES];
    int used = 0;
};
inline thread_local TeslaMoveStorage* tesla_worker_moves = nullptr;
inline TeslaMoveStorage& tesla_move_storage() {
    if (tesla_worker_moves) return *tesla_worker_moves;
    static auto storage = std::make_unique<TeslaMoveStorage>();
    return *storage;
}

struct TeslaMoveListGuard {
    TeslaMoveStorage& storage;
    const int index;
    TeslaMoveListGuard() : storage(tesla_move_storage()), index(storage.used++) { assert(index < MAX_PLY + 8); }
    explicit TeslaMoveListGuard(TeslaMoveStorage& s) : storage(s), index(s.used++) { assert(index < MAX_PLY + 8); }
    ~TeslaMoveListGuard() { assert(storage.used == index + 1); --storage.used; }
    Move* moves() { return storage.slots[index][0]; }
    Move* quiets() { return storage.slots[index][1]; }
    TeslaMoveListGuard(const TeslaMoveListGuard&) = delete;
    TeslaMoveListGuard& operator=(const TeslaMoveListGuard&) = delete;
};

// 16-byte aligned Board / TeslaPositionBase (safe for Windows x64 SEH stack frames)
struct alignas(16) Board {
    uint64_t occupied[2] = {};
    uint64_t by_type[7] = {};
    uint64_t pawn_hash = 0;
    uint64_t piece_hash = 0;
    uint64_t non_pawn_hash[2] = {};
    uint64_t minor_hash = 0;
    uint64_t major_hash = 0;
    int king_sq[2] = {-1, -1};
    int raw_phase = 0;

    Board() = default;
    explicit Board(const int b[64]) {
        init(b);
    }
    __attribute__((always_inline)) void toggle_piece_hashes(int type, int side, uint64_t z) {
        piece_hash ^= z;
        if (type == PAWN) {
            pawn_hash ^= z;
            return;
        }
        non_pawn_hash[side] ^= z;
        constexpr uint32_t MINOR_MASK = (1u << KNIGHT) | (1u << BISHOP) | (1u << KING);
        constexpr uint32_t MAJOR_MASK = (1u << ROOK) | (1u << QUEEN) | (1u << KING);
        const uint32_t bit = 1u << type;
        if (MINOR_MASK & bit) minor_hash ^= z;
        if (MAJOR_MASK & bit) major_hash ^= z;
    }
    void init(const int b[64]) {
        std::memset(occupied, 0, sizeof(occupied));
        std::memset(by_type, 0, sizeof(by_type));
        pawn_hash = 0;
        piece_hash = 0;
        non_pawn_hash[0] = non_pawn_hash[1] = 0;
        minor_hash = 0;
        major_hash = 0;
        king_sq[0] = king_sq[1] = -1;
        raw_phase = 0;
        for (int sq = 0; sq < 64; ++sq) {
            if (b[sq]) {
                const int piece = b[sq], type = std::abs(piece), side = piece > 0 ? 0 : 1;
                const uint64_t bit = uint64_t(1) << sq;
                const uint64_t z = zob().table[sq][Zobrist::idx(piece)];
                occupied[side] |= bit;
                by_type[type] |= bit;
                raw_phase += TESLA_PHASE_WEIGHTS[type];
                if (type == KING) king_sq[side] = sq;
                toggle_piece_hashes(type, side, z);
            }
        }
    }
};

using TeslaPositionBase = Board;

inline int find_king(const int board[64], bool white) {
    int want = white ? KING : -KING;
    for (int i = 0; i < 64; ++i) if (board[i] == want) return i;
    return -1;
}

inline uint64_t make_move(int board[64], const Move& m, bool white, uint64_t hash,
                          int& out_captured, int& out_moved) {
    out_moved = board[m.from];
    if (m.flags == MOVE_EN_PASSANT) {
        int cap_sq = m.to + (white ? -8 : 8);
        out_captured = board[cap_sq];
        hash ^= zob().table[cap_sq][Zobrist::idx(out_captured)];
        board[cap_sq] = 0;
    } else {
        out_captured = board[m.to];
        if (out_captured) hash ^= zob().table[m.to][Zobrist::idx(out_captured)];
    }

    hash ^= zob().table[m.from][Zobrist::idx(out_moved)];
    int placed = m.promo ? (white ? m.promo : -m.promo) : out_moved;
    board[m.to] = placed;
    board[m.from] = 0;
    hash ^= zob().table[m.to][Zobrist::idx(placed)];

    if (m.flags == MOVE_CASTLE_KING || m.flags == MOVE_CASTLE_QUEEN) {
        int back_rank = white ? 0 : 7;
        int rook_from = (m.flags == MOVE_CASTLE_KING) ? back_rank * 8 + 7 : back_rank * 8 + 0;
        int rook_to   = (m.flags == MOVE_CASTLE_KING) ? back_rank * 8 + 5 : back_rank * 8 + 3;
        int rook_piece = board[rook_from];
        hash ^= zob().table[rook_from][Zobrist::idx(rook_piece)];
        board[rook_to] = rook_piece;
        board[rook_from] = 0;
        hash ^= zob().table[rook_to][Zobrist::idx(rook_piece)];
    }

    hash ^= zob().side_key;
    return hash;
}

inline void unmake_move(int board[64], const Move& m, int captured, int moved) {
    bool white = moved > 0;
    board[m.from] = moved;
    if (m.flags == MOVE_EN_PASSANT) {
        int cap_sq = m.to + (white ? -8 : 8);
        board[m.to] = 0;
        board[cap_sq] = captured;
    } else {
        board[m.to] = captured;
    }

    if (m.flags == MOVE_CASTLE_KING || m.flags == MOVE_CASTLE_QUEEN) {
        int back_rank = white ? 0 : 7;
        int rook_from = (m.flags == MOVE_CASTLE_KING) ? back_rank * 8 + 7 : back_rank * 8 + 0;
        int rook_to   = (m.flags == MOVE_CASTLE_KING) ? back_rank * 8 + 5 : back_rank * 8 + 3;
        board[rook_from] = board[rook_to];
        board[rook_to] = 0;
    }
}

inline uint64_t make_null_move(uint64_t hash) { return hash ^ zob().side_key; }

inline bool has_non_pawn_material(const int board[64], bool white) {
    for (int i = 0; i < 64; ++i) {
        int p = board[i];
        if (p == 0) continue;
        if ((p > 0) != white) continue;
        int t = std::abs(p);
        if (t != PAWN && t != KING) return true;
    }
    return false;
}

inline constexpr uint8_t CASTLING_MASK[64] = {
    13, 15, 15, 15, 12, 15, 15, 14,
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
     7, 15, 15, 15,  3, 15, 15, 11
};

inline int updated_castling_rights(int castling_rights, const Move& m, int /*moved_piece_type*/, bool /*white*/) {
    return castling_rights & CASTLING_MASK[m.from] & CASTLING_MASK[m.to];
}

inline int updated_ep_square(int prev_ep_square, const Move& m, int moved_piece_type) {
    if (prev_ep_square == EP_DISABLED) return EP_DISABLED;
    if (moved_piece_type == PAWN && std::abs(m.to - m.from) == 16) return (m.from + m.to) / 2;
    return -1;
}

inline int ep_reset(int prev_ep_square) {
    return (prev_ep_square == EP_DISABLED) ? EP_DISABLED : -1;
}

} // namespace core
