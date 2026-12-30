#pragma once
#include "board.h"
#include <climits>
#include <algorithm>

namespace core {

extern bool g_use_neural_policy;
extern float g_neural_policy[4096];
extern bool g_use_root_neural_policy;
extern bool g_use_root_history_seed;
extern bool g_use_root_heatmap;
extern bool g_use_root_from_heatmap;
extern bool g_root_heatmap_valid;
extern int g_root_dest_bonus[64];
extern int g_root_from_bonus[64];
extern bool g_use_root_lmr_tail;
extern bool g_root_prob_valid;
extern float g_root_prob[4096];
extern bool g_use_root_future_heads;
extern bool g_use_root_opp_heads;
extern bool g_use_smart_tm;
extern bool g_use_moves_left;
extern bool g_root_moves_left_valid;
extern float g_root_pred_moves_left;
extern bool g_root_future_valid;
extern bool g_root_opp_valid;
extern int g_root_opp_from_bonus[64];
extern int g_root_opp_to_bonus[64];
extern int g_root_our2_from_bonus[64];
extern int g_root_our2_to_bonus[64];
extern float g_root_neural_policy[4096];
extern bool g_root_bipolar_active;
extern bool g_root_bipolar_tension;
extern float g_root_bipolar_alpha;
extern float g_root_top1_prob;
extern float g_root_top1_gap;
extern float g_root_opp_max_prob;
extern int g_root_top1_idx;
extern int g_root_atk_best_idx;
extern int g_root_def_best_idx;
extern int g_bipolar_wiring_mask;
extern bool g_lfnn_search_enabled;
extern int g_lfnn_max_ply;
extern int g_lfnn_scale_pct;
extern int g_lfnn_min_depth;
extern bool g_use_tiny_ply1;
extern int g_tiny_lfnn_scale_pct;
extern int g_tiny_lfnn_lmr_scale;
extern bool g_use_policy_nnue;
extern int g_policy_nnue_scale_pct;
extern int g_policy_nnue_lmr_scale;

inline constexpr int MAX_HANDOFF_PLY = 5;
extern bool g_use_handoff_net;
extern int g_handoff_max_ply;
extern int g_handoff_scale_pct;
extern int g_handoff_lmr_scale;
extern bool g_root_handoff_valid;
extern bool g_root_handoff_white;
extern uint64_t g_root_handoff_epoch;
extern float g_root_handoff_s0[64 * 32];

struct HandoffPlyStep {
    int8_t changes[4][3]{}; // [sq_root_stm, old_code(0..12), new_code(0..12)]
    int8_t from_r = -1;
    int8_t to_r = -1;
    int8_t moved_pt = 1;
    bool valid = false;
};

struct TeslaPosition;

bool lfnn_is_loaded();
bool lfnn_is_stm();
bool lfnn_compute_h2(const int board[64], int is_white_turn, int castling_rights, float h2_out[128]);
float lfnn_score_move(int idx, const float h2[128]);
void compute_lfnn_root_fast(const int board[64], bool white, int rights, int ep);
void clear_root_neural_policy();
bool handoff_is_loaded();
bool handoff_step_state(
    const float* s_prev, const HandoffPlyStep& step, int is_root_turn, float* s_out);
bool handoff_compute_qk(
    const float* s_state, int is_root_turn, float* q_out, float* k_out);
bool handoff_score_moves_centered(
    const float* q, const float* k, int is_root_turn, bool root_white,
    const Move* moves, int count, float* out_centered, float& out_mean);
float handoff_score_single_centered(
    const float* q, const float* k, int is_root_turn, bool root_white,
    int move_idx, float mean_quiet);
bool tiny_lfnn_is_loaded();
bool tiny_lfnn_score_ply1_quiets(
    const int board[64], int is_white_turn, int castling_rights,
    const Move* moves, int count, float* out_centered);
bool tiny_lfnn_lookup_ply1_centered(
    const int board[64], int is_white_turn, int castling_rights,
    int move_idx, float& out_centered);
bool policy_nnue_is_loaded();
bool policy_nnue_score_quiets(
    TeslaPosition* pos, bool white, int castling_rights,
    const Move* moves, int count,
    float* out_centered, float* out_q, float* out_k, float* out_mean);
float policy_nnue_score_single_centered(
    const float* q, const float* k, bool white, int move_idx, float mean_quiet);

// Forward declarations
struct TeslaSearchScratch;
extern thread_local TeslaSearchScratch tesla_search_scratch;

// Fast bit manipulation
inline int tesla_first_bit(uint64_t bits) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctzll(bits);
#elif defined(_MSC_VER) && defined(_M_X64)
    unsigned long index;
    _BitScanForward64(&index, bits);
    return (int)index;
#else
    int index = 0;
    while ((bits & 1) == 0) { bits >>= 1; ++index; }
    return index;
#endif
}

inline int tesla_last_bit(uint64_t bits) {
#if defined(__GNUC__) || defined(__clang__)
    return 63 - __builtin_clzll(bits);
#elif defined(_MSC_VER) && defined(_M_X64)
    unsigned long index;
    _BitScanReverse64(&index, bits);
    return (int)index;
#else
    int index = 0;
    while (bits >>= 1) ++index;
    return index;
#endif
}

inline int tesla_pop_first(uint64_t& bits) {
    const int sq = tesla_first_bit(bits);
    bits &= bits - 1;
    return sq;
}

struct TeslaMagic {
    const uint64_t* attacks = nullptr;
    uint64_t mask = 0;
    uint64_t magic = 0;
    unsigned shift = 0;

    uint64_t operator()(uint64_t occupied) const {
        return attacks[((occupied & mask) * magic) >> shift];
    }
};

static constexpr uint64_t BISHOP_MAGICS[64] = {
    UINT64_C(0x4104188808022441), UINT64_C(0x005050590a408434), UINT64_C(0x4210241040400300), UINT64_C(0x8008084101140081),
    UINT64_C(0x40111041800400a8), UINT64_C(0x0219010842000808), UINT64_C(0x0102109048680200), UINT64_C(0x8080222212104048),
    UINT64_C(0x0001320210690200), UINT64_C(0x006a200842004040), UINT64_C(0x2080108400802100), UINT64_C(0x80024c2422820891),
    UINT64_C(0x081c011040110000), UINT64_C(0x1100009024200004), UINT64_C(0x090204481228a020), UINT64_C(0x20004d004a100500),
    UINT64_C(0x0020801004010804), UINT64_C(0x00200002880200a0), UINT64_C(0x0001008802040210), UINT64_C(0x4004002203620060),
    UINT64_C(0x4106001016100000), UINT64_C(0x0488810110100100), UINT64_C(0x4000828200900800), UINT64_C(0x3000821200540200),
    UINT64_C(0x4060200124740400), UINT64_C(0x1104110422100910), UINT64_C(0x80008212100c0010), UINT64_C(0xa011080001004100),
    UINT64_C(0x8003020004008400), UINT64_C(0x0008002002100404), UINT64_C(0x5304006081011000), UINT64_C(0x051200300a010104),
    UINT64_C(0x201c100400415422), UINT64_C(0x8001049200202840), UINT64_C(0x0814022080140100), UINT64_C(0x1490020080480080),
    UINT64_C(0x40004200221a0080), UINT64_C(0x2000810900020080), UINT64_C(0x0104090410004400), UINT64_C(0x0001220080882402),
    UINT64_C(0x00210188c0002000), UINT64_C(0x0002020120020400), UINT64_C(0x0801249402009000), UINT64_C(0x0000042104002040),
    UINT64_C(0xc480c00109004200), UINT64_C(0x00c204080200a020), UINT64_C(0x0220042080981201), UINT64_C(0x5814980045000044),
    UINT64_C(0x0019041004044200), UINT64_C(0x00402208441c4000), UINT64_C(0x0062008400a20040), UINT64_C(0x0020030020884000),
    UINT64_C(0x8100004052820000), UINT64_C(0xc024404821d30000), UINT64_C(0x2044614404088080), UINT64_C(0x0010140084114120),
    UINT64_C(0x1080440400a21010), UINT64_C(0x0800090401040240), UINT64_C(0x0000000421280804), UINT64_C(0x0020008d00840410),
    UINT64_C(0x800080081002020a), UINT64_C(0x0800000811100a20), UINT64_C(0x10004004040c0444), UINT64_C(0x02200208e3040081),
};
static constexpr uint64_t ROOK_MAGICS[64] = {
    UINT64_C(0x5080001040008a20), UINT64_C(0x0a40082000100040), UINT64_C(0x9080081004200080), UINT64_C(0x1100200408100100),
    UINT64_C(0x0200100200200804), UINT64_C(0x0500024100088400), UINT64_C(0x2080008001000200), UINT64_C(0x0200031020844204),
    UINT64_C(0x1020800020400090), UINT64_C(0x0400401000402000), UINT64_C(0x1801002000410018), UINT64_C(0x2008808008001000),
    UINT64_C(0x0002800402804800), UINT64_C(0x0022000200840890), UINT64_C(0x0011000c52000900), UINT64_C(0x0801000c45a50002),
    UINT64_C(0x8000808000400028), UINT64_C(0x0010014000402004), UINT64_C(0x8001010020004010), UINT64_C(0x2010008010080080),
    UINT64_C(0x0000050008009100), UINT64_C(0x0002010100040008), UINT64_C(0x0800010100040200), UINT64_C(0x20400600006c0481),
    UINT64_C(0x2480104840002000), UINT64_C(0x0110085040002000), UINT64_C(0x0026200100104102), UINT64_C(0x2c49402200091200),
    UINT64_C(0x0001000500100800), UINT64_C(0x0402000200080410), UINT64_C(0x1040010080800200), UINT64_C(0x0800204200008104),
    UINT64_C(0x0040400081800020), UINT64_C(0x8000220102004088), UINT64_C(0x00a0200080801000), UINT64_C(0x0900801000800800),
    UINT64_C(0x0002002006001048), UINT64_C(0x0082001004040020), UINT64_C(0x084011028c000830), UINT64_C(0x4008104102002484),
    UINT64_C(0x00c1020040820022), UINT64_C(0x021001482000c001), UINT64_C(0x8010080401a12000), UINT64_C(0x0108c062008a0011),
    UINT64_C(0x820600a0100a0004), UINT64_C(0x4002000408060030), UINT64_C(0x9190011002040008), UINT64_C(0x080c0c9410460011),
    UINT64_C(0x0006082c41830200), UINT64_C(0x0000804000200280), UINT64_C(0x0012a00041011100), UINT64_C(0x0010020801801180),
    UINT64_C(0x2001003801500d00), UINT64_C(0x9128020004008080), UINT64_C(0x0809002200046100), UINT64_C(0x808e040058810200),
    UINT64_C(0x0040108001002041), UINT64_C(0x0041002010804001), UINT64_C(0x080100b0400a6003), UINT64_C(0x4420100100042009),
    UINT64_C(0x0882000420100802), UINT64_C(0x2002001004880102), UINT64_C(0x00c02a9012010844), UINT64_C(0x0000008400582102),
};

static const int KNIGHT_OFFS[8][2] = {{-2,-1},{-2,1},{-1,-2},{-1,2},{1,-2},{1,2},{2,-1},{2,1}};
static const int BISHOP_DIRS[4][2] = {{1,1},{1,-1},{-1,1},{-1,-1}};
static const int ROOK_DIRS[4][2]   = {{1,0},{-1,0},{0,1},{0,-1}};

struct alignas(16) TeslaAttackMasks {
    TeslaMagic bishop_magic[64] = {};
    TeslaMagic rook_magic[64] = {};
    uint64_t king_zone[64] = {};
    uint64_t knight[64] = {};
    uint64_t bishop_lines[64] = {};
    uint64_t rook_lines[64] = {};
    uint64_t bishop_ray[64][4] = {};
    uint64_t rook_ray[64][4] = {};
    uint64_t between[64][64] = {};
    uint64_t pin_ray[64][64] = {};
    uint64_t magic_table[5248 + 102400] = {};

    TeslaAttackMasks() {
        for (int sq = 0; sq < 64; ++sq) {
            const int row = sq / 8, col = sq % 8;
            for (int dr = -1; dr <= 1; ++dr)
                for (int dc = -1; dc <= 1; ++dc)
                    if (on_board(row + dr, col + dc))
                        king_zone[sq] |= uint64_t(1) << ((row + dr) * 8 + col + dc);
            for (const auto& offset : KNIGHT_OFFS) {
                const int r = row + offset[0], c = col + offset[1];
                if (on_board(r, c)) knight[sq] |= uint64_t(1) << (r * 8 + c);
            }
            for (int direction = 0; direction < 4; ++direction) {
                int r = row + BISHOP_DIRS[direction][0];
                int c = col + BISHOP_DIRS[direction][1];
                while (on_board(r, c)) {
                    bishop_ray[sq][direction] |= uint64_t(1) << (r * 8 + c);
                    r += BISHOP_DIRS[direction][0];
                    c += BISHOP_DIRS[direction][1];
                }
                r = row + ROOK_DIRS[direction][0];
                c = col + ROOK_DIRS[direction][1];
                while (on_board(r, c)) {
                    rook_ray[sq][direction] |= uint64_t(1) << (r * 8 + c);
                    r += ROOK_DIRS[direction][0];
                    c += ROOK_DIRS[direction][1];
                }
                bishop_lines[sq] |= bishop_ray[sq][direction];
                rook_lines[sq] |= rook_ray[sq][direction];
            }
        }
        for (int sq = 0; sq < 64; ++sq) {
            for (int d = 0; d < 4; ++d) {
                uint64_t r_b = bishop_ray[sq][d];
                while (r_b) {
                    const int to = tesla_pop_first(r_b);
                    between[sq][to] = bishop_ray[sq][d] & ~bishop_ray[to][d] & ~(uint64_t(1) << to);
                    pin_ray[sq][to] = bishop_ray[sq][d];
                }
                uint64_t r_r = rook_ray[sq][d];
                while (r_r) {
                    const int to = tesla_pop_first(r_r);
                    between[sq][to] = rook_ray[sq][d] & ~rook_ray[to][d] & ~(uint64_t(1) << to);
                    pin_ray[sq][to] = rook_ray[sq][d];
                }
            }
        }
        constexpr uint64_t edges_r = UINT64_C(0xFF000000000000FF);
        constexpr uint64_t edges_c = UINT64_C(0x8181818181818181);
        uint64_t* cursor = magic_table;
        auto init_slider = [&](int sq, bool diagonal, TeslaMagic& m, uint64_t magic_num) {
            const uint64_t (*rays)[4] = diagonal ? bishop_ray : rook_ray;
            uint64_t mask = 0;
            if (diagonal) {
                mask = (rays[sq][0] | rays[sq][1] | rays[sq][2] | rays[sq][3]) & ~(edges_r | edges_c);
            } else {
                mask = ((rays[sq][0] | rays[sq][1]) & ~edges_r) | ((rays[sq][2] | rays[sq][3]) & ~edges_c);
            }
            unsigned bits = 0;
            for (uint64_t tmp = mask; tmp; tmp &= tmp - 1) ++bits;
            m.attacks = cursor;
            m.mask = mask;
            m.magic = magic_num;
            m.shift = 64 - bits;
            cursor += (size_t(1) << bits);
            uint64_t sub = 0;
            do {
                uint64_t reach = 0;
                for (int d = 0; d < 4; ++d) {
                    uint64_t ray = rays[sq][d];
                    const uint64_t blockers = sub & ray;
                    if (blockers) {
                        const bool inc = diagonal ? d < 2 : (d == 0 || d == 2);
                        const int first = inc ? tesla_first_bit(blockers) : tesla_last_bit(blockers);
                        ray &= ~rays[first][d];
                    }
                    reach |= ray;
                }
                const_cast<uint64_t*>(m.attacks)[(sub * magic_num) >> m.shift] = reach;
                sub = (sub - mask) & mask;
            } while (sub);
        };
        for (int sq = 0; sq < 64; ++sq) init_slider(sq, true, bishop_magic[sq], BISHOP_MAGICS[sq]);
        for (int sq = 0; sq < 64; ++sq) init_slider(sq, false, rook_magic[sq], ROOK_MAGICS[sq]);
    }
};

inline const TeslaAttackMasks g_tesla_attack_masks{};

inline const TeslaAttackMasks& tesla_attack_masks() {
    return g_tesla_attack_masks;
}

inline uint64_t tesla_bishop_attacks(int sq, uint64_t occupied) {
    return g_tesla_attack_masks.bishop_magic[sq](occupied);
}

inline uint64_t tesla_rook_attacks(int sq, uint64_t occupied) {
    return g_tesla_attack_masks.rook_magic[sq](occupied);
}

inline bool is_square_attacked(const int board[64], int sq, bool by_white) {
    if ((unsigned)sq >= 64u) return false;
    const int r = sq >> 3, c = sq & 7;
    const int pr = by_white ? r - 1 : r + 1;
    const int wantP = by_white ? PAWN : -PAWN;
    if ((unsigned)pr < 8u) {
        if (c > 0 && board[(pr << 3) + c - 1] == wantP) return true;
        if (c < 7 && board[(pr << 3) + c + 1] == wantP) return true;
    }
    const auto& masks = tesla_attack_masks();
    const int wantN = by_white ? KNIGHT : -KNIGHT;
    for (uint64_t m = masks.knight[sq]; m; ) {
        if (board[tesla_pop_first(m)] == wantN) return true;
    }
    const int wantK = by_white ? KING : -KING;
    for (uint64_t m = masks.king_zone[sq] ^ (uint64_t(1) << sq); m; ) {
        if (board[tesla_pop_first(m)] == wantK) return true;
    }
    const int wantB = by_white ? BISHOP : -BISHOP;
    const int wantR = by_white ? ROOK : -ROOK;
    const int wantQ = by_white ? QUEEN : -QUEEN;
    for (int d = 0; d < 4; ++d) {
        for (uint64_t ray = masks.bishop_ray[sq][d]; ray; ) {
            const int s = (d < 2) ? tesla_first_bit(ray) : tesla_last_bit(ray);
            const int p = board[s];
            if (p != 0) { if (p == wantB || p == wantQ) return true; break; }
            ray ^= uint64_t(1) << s;
        }
    }
    for (int d = 0; d < 4; ++d) {
        for (uint64_t ray = masks.rook_ray[sq][d]; ray; ) {
            const int s = (d == 0 || d == 2) ? tesla_first_bit(ray) : tesla_last_bit(ray);
            const int p = board[s];
            if (p != 0) { if (p == wantR || p == wantQ) return true; break; }
            ray ^= uint64_t(1) << s;
        }
    }
    return false;
}

inline bool in_check(const int board[64], bool is_white, int king_sq) {
    return is_square_attacked(board, king_sq, !is_white);
}

// KingRayInfo
struct KingRayInfo {
    uint64_t checkers = 0;
    uint64_t pinned = 0;
    bool valid = false;

    bool in_check() const { return checkers != 0; }
};

inline KingRayInfo king_ray_info(const int board[64], bool white, int king_sq,
                                 const TeslaPositionBase& position) {
    KingRayInfo result;
    if ((unsigned)king_sq >= 64u || board[king_sq] != (white ? KING : -KING)) return result;
    const int side = white ? 0 : 1;
    const uint64_t king_bit = uint64_t(1) << king_sq;
    const uint64_t friendly = position.occupied[side];
    const uint64_t enemy = position.occupied[1 - side];
    if ((friendly & position.by_type[KING]) != king_bit || position.king_sq[side] != king_sq)
        return result;
    result.valid = true;
    const uint64_t occupied = friendly | enemy;
    const TeslaAttackMasks& masks = tesla_attack_masks();
    result.checkers = enemy & ((position.by_type[KNIGHT] & masks.knight[king_sq])
        | (position.by_type[KING] & (masks.king_zone[king_sq] ^ king_bit)));
    const int pawn_row = king_sq / 8 + (white ? 1 : -1), col = king_sq % 8;
    uint64_t pawn_sources = 0;
    if (on_board(pawn_row, col - 1)) pawn_sources |= uint64_t(1) << (pawn_row * 8 + col - 1);
    if (on_board(pawn_row, col + 1)) pawn_sources |= uint64_t(1) << (pawn_row * 8 + col + 1);
    result.checkers |= enemy & position.by_type[PAWN] & pawn_sources;

    const uint64_t diag_sliders = enemy & (position.by_type[BISHOP] | position.by_type[QUEEN]) & masks.bishop_lines[king_sq];
    if (diag_sliders) {
        const uint64_t reach = tesla_bishop_attacks(king_sq, occupied);
        result.checkers |= diag_sliders & reach;
        uint64_t behind = diag_sliders & ~reach;
        while (behind) {
            const uint64_t b = occupied & masks.between[king_sq][tesla_pop_first(behind)];
            if ((b & friendly) && !(b & (b - 1))) result.pinned |= b;
        }
    }
    const uint64_t ortho_sliders = enemy & (position.by_type[ROOK] | position.by_type[QUEEN]) & masks.rook_lines[king_sq];
    if (ortho_sliders) {
        const uint64_t reach = tesla_rook_attacks(king_sq, occupied);
        result.checkers |= ortho_sliders & reach;
        uint64_t behind = ortho_sliders & ~reach;
        while (behind) {
            const uint64_t b = occupied & masks.between[king_sq][tesla_pop_first(behind)];
            if ((b & friendly) && !(b & (b - 1))) result.pinned |= b;
        }
    }
    return result;
}

inline bool tesla_square_attacked_bb(int square, bool by_white, uint64_t occupancy,
                                    uint64_t attackers, const TeslaPositionBase& position) {
    const auto& masks = tesla_attack_masks();
    const uint64_t square_bit = uint64_t(1) << square;
    constexpr uint64_t file_a = UINT64_C(0x0101010101010101);
    constexpr uint64_t file_h = UINT64_C(0x8080808080808080);
    const uint64_t pawn_sources = by_white
        ? ((square_bit & ~file_h) >> 7) | ((square_bit & ~file_a) >> 9)
        : ((square_bit & ~file_a) << 7) | ((square_bit & ~file_h) << 9);
    if (attackers & ((position.by_type[PAWN] & pawn_sources)
        | (position.by_type[KNIGHT] & masks.knight[square])
        | (position.by_type[KING] & (masks.king_zone[square] ^ square_bit)))) return true;
    const uint64_t active = attackers & occupancy;
    const uint64_t diag = active & (position.by_type[BISHOP] | position.by_type[QUEEN]);
    if (diag && (tesla_bishop_attacks(square, occupancy) & diag)) return true;
    const uint64_t ortho = active & (position.by_type[ROOK] | position.by_type[QUEEN]);
    if (ortho && (tesla_rook_attacks(square, occupancy) & ortho)) return true;
    return false;
}

struct TeslaBoardMasks {
    static inline bool square_attacked_bb(int square, bool by_white, uint64_t occ, uint64_t attackers, const uint64_t by_type[7]) {
        const auto& masks = tesla_attack_masks();
        const uint64_t square_bit = uint64_t(1) << square;
        constexpr uint64_t file_a = UINT64_C(0x0101010101010101);
        constexpr uint64_t file_h = UINT64_C(0x8080808080808080);
        const uint64_t pawn_sources = by_white
            ? ((square_bit & ~file_h) >> 7) | ((square_bit & ~file_a) >> 9)
            : ((square_bit & ~file_a) << 7) | ((square_bit & ~file_h) << 9);
        if (attackers & ((by_type[PAWN] & pawn_sources)
            | (by_type[KNIGHT] & masks.knight[square])
            | (by_type[KING] & (masks.king_zone[square] ^ square_bit)))) return true;
        const uint64_t active = attackers & occ;
        const uint64_t diag = active & (by_type[BISHOP] | by_type[QUEEN]);
        if (diag && (tesla_bishop_attacks(square, occ) & diag)) return true;
        const uint64_t ortho = active & (by_type[ROOK] | by_type[QUEEN]);
        if (ortho && (tesla_rook_attacks(square, occ) & ortho)) return true;
        return false;
    }
};

inline bool tesla_move_is_legal_bb(bool white, const Move& move, int king,
                                  const TeslaPositionBase& position) {
    const int side = white ? 0 : 1;
    const uint64_t from_bit = uint64_t(1) << move.from, to_bit = uint64_t(1) << move.to;
    uint64_t occupancy = (position.occupied[0] | position.occupied[1]) & ~from_bit;
    uint64_t enemy = position.occupied[side ^ 1] & ~to_bit;
    occupancy |= to_bit;
    if (move.flags == MOVE_EN_PASSANT) {
        const uint64_t removed = uint64_t(1) << (move.to + (white ? -8 : 8));
        occupancy &= ~removed;
        enemy &= ~removed;
    } else if (move.flags == MOVE_CASTLE_KING || move.flags == MOVE_CASTLE_QUEEN) {
        const int rank = white ? 0 : 56;
        const int rook_from = rank + (move.flags == MOVE_CASTLE_KING ? 7 : 0);
        const int rook_to = rank + (move.flags == MOVE_CASTLE_KING ? 5 : 3);
        const uint64_t rook_bit = uint64_t(1) << rook_from;
        if (occupancy & rook_bit) occupancy |= uint64_t(1) << rook_to;
        occupancy &= ~rook_bit;
    }
    return !tesla_square_attacked_bb(move.from == king ? move.to : king,
                                    !white, occupancy, enemy, position);
}

// Bitboard move generation template
template<bool Tactical, bool Legal, bool Quiet = false>
inline int tesla_generate_bitboard(const int board[64], bool white, Move* moves, int king,
                                   int rights, int ep, const KingRayInfo& rays,
                                   const TeslaPositionBase& position, uint64_t source_mask = ~uint64_t(0)) {
    static_assert(!(Tactical && Quiet), "A move cannot be both tactical-only and quiet-only");
    const int side = white ? 0 : 1;
    const uint64_t friendly = position.occupied[side], enemy = position.occupied[side ^ 1];
    const uint64_t occupied = friendly | enemy;
    const auto& masks = tesla_attack_masks();
    int count = 0;
    auto emit_direct = [&](int from, int to, int promotion = 0, int capture = 0, int flags = MOVE_NORMAL) {
        moves[count++] = Move{from, to, promotion, capture, 0, flags};
    };
    auto emit = [&](int from, int to, int promotion = 0, int capture = 0, int flags = MOVE_NORMAL) {
        const Move move{from, to, promotion, capture, 0, flags};
        if constexpr (Legal) {
            if (!tesla_move_is_legal_bb(white, move, king, position)) return;
        }
        moves[count++] = move;
    };
    uint64_t sources = friendly & source_mask;
    uint64_t check_evasion_mask = ~uint64_t(0);
    if constexpr (Legal) {
        if (rays.in_check()) {
            if (rays.checkers & (rays.checkers - 1)) {
                check_evasion_mask = 0;
                sources &= (uint64_t(1) << king);
            } else {
                const int checker = tesla_first_bit(rays.checkers);
                check_evasion_mask = rays.checkers | masks.between[king][checker];
                sources &= ~rays.pinned;
            }
        } else {
            sources &= ~(rays.pinned & position.by_type[KNIGHT]);
        }
    }
    if constexpr (Tactical) {
        const uint64_t pawns = sources & position.by_type[PAWN];
        if (pawns) {
            constexpr uint64_t FILE_A = UINT64_C(0x0101010101010101);
            constexpr uint64_t FILE_H = UINT64_C(0x8080808080808080);
            const uint64_t promo_rank = white ? UINT64_C(0x00FF000000000000) : UINT64_C(0x000000000000FF00);
            const uint64_t enemy_targets = enemy & check_evasion_mask;
            const uint64_t cap_pawns = white
                ? (((enemy_targets & ~FILE_A) >> 9) | ((enemy_targets & ~FILE_H) >> 7))
                : (((enemy_targets & ~FILE_A) << 7) | ((enemy_targets & ~FILE_H) << 9));
            sources &= ~pawns | (pawns & (promo_rank | cap_pawns));
        }
    } else if constexpr (Quiet) {
        const uint64_t pawns = sources & position.by_type[PAWN];
        if (pawns) {
            const uint64_t promo_rank = white ? UINT64_C(0x00FF000000000000) : UINT64_C(0x000000000000FF00);
            const uint64_t empty = ~occupied;
            const uint64_t unblocked = white ? (empty >> 8) : (empty << 8);
            sources &= ~pawns | (pawns & ~promo_rank & unblocked);
        }
    }
    while (sources) {
        const int from = tesla_pop_first(sources), type = std::abs(board[from]);
        if (type == KING) {
            uint64_t targets = masks.king_zone[from] & ~friendly;
            if constexpr (Tactical) targets &= enemy;
            if constexpr (Quiet) targets &= ~enemy;
            while (targets) {
                const int to = tesla_pop_first(targets);
                emit(from, to, 0, (enemy & (uint64_t(1) << to)) != 0);
            }
            continue;
        }
        const uint64_t allowed = Legal
            ? ((rays.pinned & (uint64_t(1) << from)) ? masks.pin_ray[king][from] : check_evasion_mask)
            : ~uint64_t(0);
        if (type == KNIGHT) {
            uint64_t targets = masks.knight[from] & ~friendly & allowed;
            if constexpr (Tactical) targets &= enemy;
            if constexpr (Quiet) targets &= ~enemy;
            while (targets) {
                const int to = tesla_pop_first(targets);
                emit_direct(from, to, 0, (enemy & (uint64_t(1) << to)) != 0);
            }
        } else if (type == PAWN) {
            const int row = from / 8, col = from % 8, delta = white ? 8 : -8;
            const int to = from + delta;
            if ((unsigned)to >= 64u) continue;
            const bool promotion = to < 8 || to >= 56;
            if (!(occupied & (uint64_t(1) << to))) {
                if (promotion) {
                    if constexpr (!Quiet) {
                        if (allowed & (uint64_t(1) << to)) {
                            emit_direct(from, to, QUEEN);
                            emit_direct(from, to, ROOK);
                            emit_direct(from, to, BISHOP);
                            emit_direct(from, to, KNIGHT);
                        }
                    }
                }
                else if constexpr (!Tactical) {
                    if (allowed & (uint64_t(1) << to)) emit_direct(from, to);
                    const int to2 = to + delta;
                    if (row == (white ? 1 : 6) && !(occupied & (uint64_t(1) << to2))
                        && (allowed & (uint64_t(1) << to2)))
                        emit_direct(from, to2);
                }
            }
            if constexpr (!Quiet) for (int dc = -1; dc <= 1; dc += 2) {
                if ((unsigned)(col + dc) >= 8u) continue;
                const int target = to + dc;
                if (!((enemy & allowed) & (uint64_t(1) << target))) continue;
                if (promotion) {
                    emit_direct(from, target, QUEEN, 1);
                    emit_direct(from, target, ROOK, 1);
                    emit_direct(from, target, BISHOP, 1);
                    emit_direct(from, target, KNIGHT, 1);
                }
                else emit_direct(from, target, 0, 1);
            }
        } else {
            uint64_t reach = 0;
            if (type != ROOK) reach |= tesla_bishop_attacks(from, occupied);
            if (type != BISHOP) reach |= tesla_rook_attacks(from, occupied);
            reach &= (Tactical ? enemy : ~friendly) & allowed;
            if constexpr (Quiet) reach &= ~enemy;
            while (reach) {
                const int to = tesla_first_bit(reach);
                reach &= reach - 1;
                emit_direct(from, to, 0, (enemy & (uint64_t(1) << to)) != 0);
            }
        }
    }
    if (!Quiet && (unsigned)ep < 64u) {
        const int row = ep / 8 + (white ? -1 : 1), col = ep % 8;
        for (int dc = -1; dc <= 1; dc += 2)
            if (on_board(row, col + dc) && board[row * 8 + col + dc] == (white ? PAWN : -PAWN)
                && (source_mask & (uint64_t(1) << (row * 8 + col + dc))))
                emit(row * 8 + col + dc, ep, 0, 1, MOVE_EN_PASSANT);
    }
    if constexpr (!Tactical) {
        const int rank = white ? 0 : 56, home = rank + 4;
        const int own_rights = rights & (white ? CASTLE_WK | CASTLE_WQ : CASTLE_BK | CASTLE_BQ);
        if (own_rights && (source_mask & (uint64_t(1) << home)) && board[home] == (white ? KING : -KING)
            && !tesla_square_attacked_bb(home, !white, occupied, enemy, position)) {
            auto attacked = [&](int to) { return tesla_square_attacked_bb(to, !white, occupied, enemy, position); };
            if ((own_rights & (white ? CASTLE_WK : CASTLE_BK))
                && !board[rank + 5] && !board[rank + 6] && !attacked(rank + 5) && !attacked(rank + 6))
                emit(home, rank + 6, 0, 0, MOVE_CASTLE_KING);
            if ((own_rights & (white ? CASTLE_WQ : CASTLE_BQ))
                && !board[rank + 3] && !board[rank + 2] && !board[rank + 1]
                && !attacked(rank + 3) && !attacked(rank + 2))
                emit(home, rank + 2, 0, 0, MOVE_CASTLE_QUEEN);
        }
    }
    return count;
}

// Pseudo/legal generators
inline int generate_pseudo_moves(const int board[64], bool is_white, Move* moves, const TeslaPositionBase& pos) {
    (void)board;
    const int side = is_white ? 0 : 1;
    const uint64_t friendly = pos.occupied[side], enemy = pos.occupied[side ^ 1];
    const uint64_t occupied = friendly | enemy;
    const auto& masks = tesla_attack_masks();
    int count = 0;

    for (uint64_t sources = friendly; sources; ) {
        const int sq = tesla_pop_first(sources);
        const uint64_t sq_bit = uint64_t(1) << sq;

        if (pos.by_type[KNIGHT] & sq_bit) {
            for (uint64_t targets = masks.knight[sq] & ~friendly; targets; ) {
                const int tsq = tesla_pop_first(targets);
                moves[count++] = {sq, tsq, 0, (enemy & (uint64_t(1) << tsq)) != 0, 0};
            }
        } else if (pos.by_type[KING] & sq_bit) {
            for (uint64_t targets = (masks.king_zone[sq] ^ sq_bit) & ~friendly; targets; ) {
                const int tsq = tesla_pop_first(targets);
                moves[count++] = {sq, tsq, 0, (enemy & (uint64_t(1) << tsq)) != 0, 0};
            }
        } else if (pos.by_type[PAWN] & sq_bit) {
            const int r = sq >> 3, c = sq & 7, dir = is_white ? 8 : -8;
            const int tsq = sq + dir;
            if ((unsigned)tsq < 64u) {
                const bool promo = (tsq >= 56 || tsq < 8);
                if (!(occupied & (uint64_t(1) << tsq))) {
                    if (promo) {
                        moves[count++] = {sq, tsq, QUEEN, 0, 0};
                        moves[count++] = {sq, tsq, ROOK, 0, 0};
                        moves[count++] = {sq, tsq, BISHOP, 0, 0};
                        moves[count++] = {sq, tsq, KNIGHT, 0, 0};
                    } else {
                        moves[count++] = {sq, tsq, 0, 0, 0};
                        const int tsq2 = tsq + dir;
                        if (r == (is_white ? 1 : 6) && !(occupied & (uint64_t(1) << tsq2)))
                            moves[count++] = {sq, tsq2, 0, 0, 0};
                    }
                }
                if (c > 0 && (enemy & (uint64_t(1) << (tsq - 1)))) {
                    if (promo) {
                        moves[count++] = {sq, tsq - 1, QUEEN, 1, 0};
                        moves[count++] = {sq, tsq - 1, ROOK, 1, 0};
                        moves[count++] = {sq, tsq - 1, BISHOP, 1, 0};
                        moves[count++] = {sq, tsq - 1, KNIGHT, 1, 0};
                    } else {
                        moves[count++] = {sq, tsq - 1, 0, 1, 0};
                    }
                }
                if (c < 7 && (enemy & (uint64_t(1) << (tsq + 1)))) {
                    if (promo) {
                        moves[count++] = {sq, tsq + 1, QUEEN, 1, 0};
                        moves[count++] = {sq, tsq + 1, ROOK, 1, 0};
                        moves[count++] = {sq, tsq + 1, BISHOP, 1, 0};
                        moves[count++] = {sq, tsq + 1, KNIGHT, 1, 0};
                    } else {
                        moves[count++] = {sq, tsq + 1, 0, 1, 0};
                    }
                }
            }
        } else {
            const bool is_diag = ((pos.by_type[BISHOP] | pos.by_type[QUEEN]) & sq_bit) != 0;
            const bool is_ortho = ((pos.by_type[ROOK] | pos.by_type[QUEEN]) & sq_bit) != 0;
            uint64_t reach = 0;
            if (is_diag) reach |= tesla_bishop_attacks(sq, occupied);
            if (is_ortho) reach |= tesla_rook_attacks(sq, occupied);
            reach &= ~friendly;
            while (reach) {
                const int tsq = tesla_first_bit(reach);
                reach &= reach - 1;
                moves[count++] = {sq, tsq, 0, (enemy & (uint64_t(1) << tsq)) != 0, 0};
            }
        }
    }
    return count;
}

inline int generate_pseudo_moves(const int board[64], bool is_white, Move* moves) {
    const TeslaPositionBase pos(board);
    return generate_pseudo_moves(board, is_white, moves, pos);
}

inline int generate_pseudo_moves_full(const int board[64], bool is_white, Move* moves,
                                       int castling_rights, int ep_square, const TeslaPositionBase& pos) {
    int count = generate_pseudo_moves(board, is_white, moves, pos);
    const int side = is_white ? 0 : 1;
    const uint64_t friendly = pos.occupied[side], enemy = pos.occupied[side ^ 1];
    const uint64_t occ = friendly | enemy;

    if ((unsigned)ep_square < 64u) {
        const int er = ep_square >> 3, ec = ep_square & 7;
        const int pawn_rank = is_white ? er - 1 : er + 1;
        const uint64_t friendly_pawns = friendly & pos.by_type[PAWN];
        if ((unsigned)pawn_rank < 8u) {
            if (ec > 0 && (friendly_pawns & (uint64_t(1) << ((pawn_rank << 3) + ec - 1))))
                moves[count++] = Move{(pawn_rank << 3) + ec - 1, ep_square, 0, 1, 0, MOVE_EN_PASSANT};
            if (ec < 7 && (friendly_pawns & (uint64_t(1) << ((pawn_rank << 3) + ec + 1))))
                moves[count++] = Move{(pawn_rank << 3) + ec + 1, ep_square, 0, 1, 0, MOVE_EN_PASSANT};
        }
    }

    const int back_rank = is_white ? 0 : 56;
    const int king_start = back_rank + 4;
    const int own_rights = castling_rights & (is_white ? (CASTLE_WK | CASTLE_WQ) : (CASTLE_BK | CASTLE_BQ));
    if (own_rights && ((friendly & pos.by_type[KING]) & (uint64_t(1) << king_start))) {
        const bool can_king = (own_rights & (is_white ? CASTLE_WK : CASTLE_BK)) != 0;
        const bool can_queen = (own_rights & (is_white ? CASTLE_WQ : CASTLE_BQ)) != 0;
        const bool king_in_check = tesla_square_attacked_bb(king_start, !is_white, occ, enemy, pos);
        const uint64_t friendly_rooks = friendly & pos.by_type[ROOK];

        if (can_king && !king_in_check && (friendly_rooks & (uint64_t(1) << (back_rank + 7))) &&
            !(occ & ((uint64_t(1) << (back_rank + 5)) | (uint64_t(1) << (back_rank + 6)))) &&
            !tesla_square_attacked_bb(back_rank + 5, !is_white, occ, enemy, pos) &&
            !tesla_square_attacked_bb(back_rank + 6, !is_white, occ, enemy, pos)) {
            moves[count++] = Move{king_start, back_rank + 6, 0, 0, 0, MOVE_CASTLE_KING};
        }
        if (can_queen && !king_in_check && (friendly_rooks & (uint64_t(1) << back_rank)) &&
            !(occ & ((uint64_t(1) << (back_rank + 3)) | (uint64_t(1) << (back_rank + 2)) | (uint64_t(1) << (back_rank + 1)))) &&
            !tesla_square_attacked_bb(back_rank + 3, !is_white, occ, enemy, pos) &&
            !tesla_square_attacked_bb(back_rank + 2, !is_white, occ, enemy, pos)) {
            moves[count++] = Move{king_start, back_rank + 2, 0, 0, 0, MOVE_CASTLE_QUEEN};
        }
    }
    return count;
}

inline int generate_pseudo_moves_full(const int board[64], bool is_white, Move* moves,
                                       int castling_rights, int ep_square) {
    const TeslaPositionBase pos(board);
    return generate_pseudo_moves_full(board, is_white, moves, castling_rights, ep_square, pos);
}

inline int generate_legal_moves_full(int board[64], bool is_white, Move* legal_moves, int king_sq,
                                      int castling_rights, int ep_square, const TeslaPositionBase& pos) {
    Move pseudo[MAX_MOVES];
    int n = generate_pseudo_moves_full(board, is_white, pseudo, castling_rights, ep_square, pos);
    int legal_count = 0;
    for (int i = 0; i < n; ++i) {
        if (tesla_move_is_legal_bb(is_white, pseudo[i], king_sq, pos))
            legal_moves[legal_count++] = pseudo[i];
    }
    return legal_count;
}

inline int generate_legal_moves_full(int board[64], bool is_white, Move* legal_moves, int king_sq,
                                      int castling_rights, int ep_square) {
    const TeslaPositionBase pos(board);
    return generate_legal_moves_full(board, is_white, legal_moves, king_sq, castling_rights, ep_square, pos);
}

inline int generate_legal_moves(int board[64], bool is_white, Move* legal_moves, int king_sq,
                                const TeslaPositionBase& pos) {
    return generate_legal_moves_full(board, is_white, legal_moves, king_sq, 0, EP_DISABLED, pos);
}

inline int generate_legal_moves(int board[64], bool is_white, Move* legal_moves, int king_sq) {
    const TeslaPositionBase pos(board);
    return generate_legal_moves(board, is_white, legal_moves, king_sq, pos);
}

inline bool tesla_quick_legal_witness(bool white, const TeslaPositionBase& position,
                                      const KingRayInfo& rays) {
    if (!rays.valid || rays.in_check()) return false;
    const int side = white ? 0 : 1;
    const uint64_t friendly = position.occupied[side];
    const uint64_t enemy = position.occupied[1 - side];
    const uint64_t free_sources = friendly & ~rays.pinned;
    const uint64_t pawns = free_sources & position.by_type[PAWN];
    const uint64_t push = white ? pawns << 8 : pawns >> 8;
    if (push & ~(friendly | enemy)) return true;
    constexpr uint64_t file_a = UINT64_C(0x0101010101010101);
    constexpr uint64_t file_h = UINT64_C(0x8080808080808080);
    const uint64_t pawn_attacks = white
        ? ((pawns & ~file_a) << 7) | ((pawns & ~file_h) << 9)
        : ((pawns & ~file_a) >> 9) | ((pawns & ~file_h) >> 7);
    if (pawn_attacks & enemy) return true;

    const TeslaAttackMasks& masks = tesla_attack_masks();
    uint64_t knights = free_sources & position.by_type[KNIGHT];
    while (knights) {
        const int sq = tesla_first_bit(knights);
        knights &= knights - 1;
        if (masks.knight[sq] & ~friendly) return true;
    }
    const uint64_t diagonal = free_sources & (position.by_type[BISHOP] | position.by_type[QUEEN]);
    const uint64_t straight = free_sources & (position.by_type[ROOK] | position.by_type[QUEEN]);
    const uint64_t slider_steps =
        ((diagonal & ~file_a) << 7) | ((diagonal & ~file_h) << 9) |
        ((diagonal & ~file_a) >> 9) | ((diagonal & ~file_h) >> 7) |
        (straight << 8) | (straight >> 8) |
        ((straight & ~file_a) >> 1) | ((straight & ~file_h) << 1);
    return (slider_steps & ~friendly) != 0;
}

inline int generate_legal_moves_with_rays(int board[64], bool white, Move* moves, int king,
                                         int rights, int ep, const KingRayInfo& rays,
                                         const TeslaPositionBase& position) {
    if (!rays.valid) return generate_legal_moves_full(board, white, moves, king, rights, ep, position);
    return tesla_generate_bitboard<false, true>(board, white, moves, king, rights, ep, rays, position);
}

inline int generate_legal_moves_fast(int board[64], bool is_white, Move* moves, int king,
                                     int rights, int ep, const TeslaPositionBase& position) {
    return generate_legal_moves_with_rays(board, is_white, moves, king, rights, ep,
        king_ray_info(board, is_white, king, position), position);
}

inline int generate_tactical_moves_with_rays(int board[64], bool white, Move* moves, int king,
                                            int rights, int ep, const KingRayInfo& rays,
                                            const TeslaPositionBase& position) {
    if (!rays.valid) {
        const int count = generate_legal_moves_full(board, white, moves, king, rights, ep, position);
        if (is_square_attacked(board, king, !white)) return count;
        int kept = 0;
        for (int i = 0; i < count; ++i)
            if (moves[i].is_capture || moves[i].promo) moves[kept++] = moves[i];
        return kept;
    }
    if (rays.in_check()) return tesla_generate_bitboard<false, true>(board, white, moves, king, rights, ep, rays, position);
    return tesla_generate_bitboard<true, true>(board, white, moves, king, rights, ep, rays, position);
}

inline int generate_tactical_moves_fast(int board[64], bool white, Move* moves, int king,
                                        int rights, int ep, const TeslaPositionBase& position) {
    return generate_tactical_moves_with_rays(board, white, moves, king, rights, ep,
        king_ray_info(board, white, king, position), position);
}

inline int generate_quiet_moves_with_rays(int board[64], bool white, Move* moves, int king,
                                         int rights, int ep, const KingRayInfo& rays,
                                         const TeslaPositionBase& position) {
    if (!rays.valid) {
        const int count = generate_legal_moves_full(board, white, moves, king, rights, ep, position);
        int kept = 0;
        for (int i = 0; i < count; ++i)
            if (!moves[i].is_capture && !moves[i].promo) moves[kept++] = moves[i];
        return kept;
    }
    return tesla_generate_bitboard<false, true, true>(board, white, moves, king, rights, ep, rays, position);
}

inline bool tesla_resolve_legal_move(int board[64], bool white, const Move& candidate, Move& resolved,
                                    int king, int rights, int ep, const KingRayInfo& rays,
                                    const TeslaPositionBase& position) {
    const int from = candidate.from, to = candidate.to;
    if (!rays.valid || (unsigned)from >= 64u || (unsigned)to >= 64u || from == to) return false;
    const int side = white ? 0 : 1;
    const uint64_t friendly = position.occupied[side];
    const uint64_t from_bit = uint64_t(1) << from;
    if (!(friendly & from_bit)) return false;
    const uint64_t to_bit = uint64_t(1) << to;
    if (friendly & to_bit) return false;

    const int type = std::abs(board[from]);
    if (type >= KNIGHT && type <= QUEEN) {
        if (candidate.promo != 0) return false;
        const auto& masks = tesla_attack_masks();
        if (rays.in_check()) {
            if ((rays.checkers & (rays.checkers - 1)) || (rays.pinned & from_bit)) return false;
            const int checker = tesla_first_bit(rays.checkers);
            if (!((rays.checkers | masks.between[king][checker]) & to_bit)) return false;
        } else if (rays.pinned & from_bit) {
            if (type == KNIGHT || !(masks.pin_ray[king][from] & to_bit)) return false;
        }
        const uint64_t enemy = position.occupied[side ^ 1];
        const uint64_t occupied = friendly | enemy;
        bool geom_ok = false;
        if (type == KNIGHT) {
            geom_ok = (masks.knight[from] & to_bit) != 0;
        } else if (type == BISHOP) {
            geom_ok = (masks.bishop_lines[from] & to_bit) != 0 && (masks.between[from][to] & occupied) == 0;
        } else if (type == ROOK) {
            geom_ok = (masks.rook_lines[from] & to_bit) != 0 && (masks.between[from][to] & occupied) == 0;
        } else {
            geom_ok = ((masks.bishop_lines[from] | masks.rook_lines[from]) & to_bit) != 0
                   && (masks.between[from][to] & occupied) == 0;
        }
        if (!geom_ok) return false;
        resolved = Move{from, to, 0, (enemy & to_bit) != 0, 0, MOVE_NORMAL};
        return true;
    }

    Move candidates[32];
    const int count = tesla_generate_bitboard<false, true>(board, white, candidates, king, rights, ep,
                                                         rays, position, from_bit);
    for (int i = 0; i < count; ++i) if (candidates[i] == candidate) {
        resolved = candidates[i];
        return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Static Exchange Evaluation (SEE)
// ---------------------------------------------------------------------------
struct TeslaSeeMasks {
    uint64_t pawn_sources[2][64] = {};
    int8_t direction[64][64] = {};

    TeslaSeeMasks() {
        const auto& masks = tesla_attack_masks();
        for (int target = 0; target < 64; ++target) {
            for (int source = 0; source < 64; ++source) direction[target][source] = -1;
            const int r = target / 8, c = target % 8;
            for (int side = 0; side < 2; ++side) {
                const int pr = r + (side == 0 ? -1 : 1);
                if (on_board(pr, c - 1)) pawn_sources[side][target] |= uint64_t(1) << (pr * 8 + c - 1);
                if (on_board(pr, c + 1)) pawn_sources[side][target] |= uint64_t(1) << (pr * 8 + c + 1);
            }
            for (int dir = 0; dir < 8; ++dir) {
                uint64_t ray = dir < 4 ? masks.bishop_ray[target][dir] : masks.rook_ray[target][dir - 4];
                while (ray) direction[target][tesla_pop_first(ray)] = static_cast<int8_t>(dir);
            }
        }
    }
};

inline const TeslaSeeMasks g_tesla_see_masks{};
inline const TeslaSeeMasks& tesla_see_masks() {
    return g_tesla_see_masks;
}

inline uint64_t tesla_see_ray_attacker(uint64_t occupied, int target, int direction,
                                      const TeslaPositionBase& position,
                                      const TeslaAttackMasks& masks) {
    const bool diagonal = direction < 4;
    const int d = diagonal ? direction : direction - 4;
    const uint64_t ray = diagonal ? masks.bishop_ray[target][d] : masks.rook_ray[target][d];
    const uint64_t blockers = occupied & ray;
    if (!blockers) return 0;
    const bool increasing = diagonal ? d < 2 : (d == 0 || d == 2);
    const uint64_t nearest = uint64_t(1) << (increasing ? tesla_first_bit(blockers) : tesla_last_bit(blockers));
    return nearest & (position.by_type[diagonal ? BISHOP : ROOK] | position.by_type[QUEEN]);
}

inline int tesla_see_pick_source(uint64_t candidates, int type, int target,
                                const TeslaAttackMasks& masks) {
    if (!(candidates & (candidates - 1)) || type == PAWN || type == KNIGHT || type == KING)
        return tesla_first_bit(candidates);
    if (type == BISHOP || type == QUEEN) {
        for (int dir = 0; dir < 4; ++dir) {
            const uint64_t on_ray = candidates & masks.bishop_ray[target][dir];
            if (on_ray) return tesla_first_bit(on_ray);
        }
    }
    for (int dir = 0; dir < 4; ++dir) {
        const uint64_t on_ray = candidates & masks.rook_ray[target][dir];
        if (on_ray) return tesla_first_bit(on_ray);
    }
    return tesla_first_bit(candidates);
}

inline int static_exchange_eval_fast(const int board[64], const Move& move,
                                     bool white_to_move, const TeslaPositionBase& position) {
    const auto& masks = tesla_attack_masks();
    const auto& see_masks = tesla_see_masks();
    const int target = move.to;
    const uint64_t source_bit = uint64_t(1) << move.from;
    uint64_t occupied = ((position.occupied[0] | position.occupied[1]) & ~source_bit)
                      | (uint64_t(1) << target);
    uint64_t attackers = (masks.knight[target] & position.by_type[KNIGHT])
                       | (masks.king_zone[target] & position.by_type[KING] & ~(uint64_t(1) << target))
                       | (see_masks.pawn_sources[0][target] & position.by_type[PAWN] & position.occupied[0])
                       | (see_masks.pawn_sources[1][target] & position.by_type[PAWN] & position.occupied[1]);
    attackers |= (tesla_bishop_attacks(target, occupied) & (position.by_type[BISHOP] | position.by_type[QUEEN]))
               | (tesla_rook_attacks(target, occupied) & (position.by_type[ROOK] | position.by_type[QUEEN]));
    attackers &= occupied;

    int gain[32];
    int depth = 0;
    const int captured_type = move.flags == MOVE_EN_PASSANT ? PAWN : std::abs(board[target]);
    gain[0] = PIECE_VALUES[captured_type];
    int occupant_value = PIECE_VALUES[std::abs(board[move.from])];
    int side = white_to_move ? 1 : 0;
    for (;;) {
        const uint64_t available = attackers & position.occupied[side];
        if (!available) break;
        int type = PAWN;
        while (type <= KING && !(available & position.by_type[type])) ++type;
        if (type > KING) break;
        const int from = tesla_see_pick_source(available & position.by_type[type], type, target, masks);
        ++depth;
        gain[depth] = occupant_value - gain[depth - 1];
        if (std::max(-gain[depth - 1], gain[depth]) < 0) break;
        occupant_value = PIECE_VALUES[type];
        const uint64_t bit = uint64_t(1) << from;
        occupied &= ~bit;
        attackers &= ~bit;
        const int direction = see_masks.direction[target][from];
        if (direction >= 0)
            attackers |= tesla_see_ray_attacker(occupied, target, direction, position, masks);
        side ^= 1;
        if (depth >= 30) break;
    }
    while (--depth >= 0) gain[depth] = -std::max(-gain[depth], gain[depth + 1]);
    return gain[0];
}

inline int static_exchange_eval(const int board[64], const Move& m, bool white_to_move) {
    const TeslaPositionBase pos(board);
    return static_exchange_eval_fast(board, m, white_to_move, pos);
}

// Early-exit Static Exchange Evaluation: returns true iff SEE(move) >= threshold.
inline bool static_exchange_ge(const int board[64], const Move& move,
                               bool white_to_move, const TeslaPositionBase& position,
                               int threshold) {
    const int captured_type = (move.flags == MOVE_EN_PASSANT)
        ? PAWN
        : (move.is_capture ? std::abs(board[move.to]) : 0);
    int swap = PIECE_VALUES[captured_type] - threshold;
    if (swap < 0) return false;

    swap = PIECE_VALUES[std::abs(board[move.from])] - swap;
    if (swap <= 0) return true;

    const auto& masks = tesla_attack_masks();
    const auto& see_masks = tesla_see_masks();
    const int target = move.to;
    const uint64_t source_bit = uint64_t(1) << move.from;
    uint64_t occupied = ((position.occupied[0] | position.occupied[1]) & ~source_bit)
                      | (uint64_t(1) << target);
    uint64_t attackers = (masks.knight[target] & position.by_type[KNIGHT])
                       | (masks.king_zone[target] & position.by_type[KING] & ~(uint64_t(1) << target))
                       | (see_masks.pawn_sources[0][target] & position.by_type[PAWN] & position.occupied[0])
                       | (see_masks.pawn_sources[1][target] & position.by_type[PAWN] & position.occupied[1]);
    attackers |= (tesla_bishop_attacks(target, occupied) & (position.by_type[BISHOP] | position.by_type[QUEEN]))
               | (tesla_rook_attacks(target, occupied) & (position.by_type[ROOK] | position.by_type[QUEEN]));
    attackers &= occupied;

    int side = white_to_move ? 1 : 0;
    bool res = true;
    for (;;) {
        const uint64_t available = attackers & position.occupied[side];
        if (!available) break;
        res = !res;
        int type = PAWN;
        while (type <= KING && !(available & position.by_type[type])) ++type;
        if (type > KING) break;
        swap = PIECE_VALUES[type] - swap;
        if (swap < (res ? 1 : 0)) break;

        const int from = tesla_see_pick_source(available & position.by_type[type], type, target, masks);
        const uint64_t bit = uint64_t(1) << from;
        occupied &= ~bit;
        attackers &= ~bit;
        const int direction = see_masks.direction[target][from];
        if (direction >= 0)
            attackers |= tesla_see_ray_attacker(occupied, target, direction, position, masks);
        side ^= 1;
    }
    return res;
}

inline bool tesla_move_gives_check(bool white, const Move& move, int moved_type,
                                   int enemy_king, const TeslaPositionBase& position) {
    if ((unsigned)enemy_king >= 64u) return false;
    const auto& masks = tesla_attack_masks();
    const int side = white ? 0 : 1;
    const uint64_t enemy_king_bit = uint64_t(1) << enemy_king;
    const uint64_t from_bit = uint64_t(1) << move.from;
    const uint64_t to_bit = uint64_t(1) << move.to;
    uint64_t occ = ((position.occupied[0] | position.occupied[1]) & ~from_bit) | to_bit;

    if (move.flags == MOVE_EN_PASSANT) {
        occ &= ~(uint64_t(1) << (move.to + (white ? -8 : 8)));
    } else if (move.flags == MOVE_CASTLE_KING || move.flags == MOVE_CASTLE_QUEEN) {
        const int rank = white ? 0 : 56;
        const int rook_from = rank + (move.flags == MOVE_CASTLE_KING ? 7 : 0);
        const int rook_to = rank + (move.flags == MOVE_CASTLE_KING ? 5 : 3);
        occ = (occ & ~(uint64_t(1) << rook_from)) | (uint64_t(1) << rook_to);
        if ((masks.rook_lines[enemy_king] & (uint64_t(1) << rook_to)) &&
            (tesla_rook_attacks(rook_to, occ) & enemy_king_bit)) {
            return true;
        }
    }

    const int placed_type = move.promo ? move.promo : moved_type;
    if (placed_type == PAWN) {
        constexpr uint64_t file_a = UINT64_C(0x0101010101010101);
        constexpr uint64_t file_h = UINT64_C(0x8080808080808080);
        const uint64_t pawn_sources = white
            ? ((enemy_king_bit & ~file_h) >> 7) | ((enemy_king_bit & ~file_a) >> 9)
            : ((enemy_king_bit & ~file_a) << 7) | ((enemy_king_bit & ~file_h) << 9);
        if (to_bit & pawn_sources) return true;
    } else if (placed_type == KNIGHT) {
        if (masks.knight[move.to] & enemy_king_bit) return true;
    } else if (placed_type == BISHOP) {
        if ((masks.bishop_lines[enemy_king] & to_bit) && (tesla_bishop_attacks(move.to, occ) & enemy_king_bit))
            return true;
    } else if (placed_type == ROOK) {
        if ((masks.rook_lines[enemy_king] & to_bit) && (tesla_rook_attacks(move.to, occ) & enemy_king_bit))
            return true;
    } else if (placed_type == QUEEN) {
        if (((masks.bishop_lines[enemy_king] & to_bit) && (tesla_bishop_attacks(move.to, occ) & enemy_king_bit))
            || ((masks.rook_lines[enemy_king] & to_bit) && (tesla_rook_attacks(move.to, occ) & enemy_king_bit)))
            return true;
    }

    const uint64_t sliders_check = position.occupied[side] & ~from_bit;
    if ((masks.bishop_lines[enemy_king] | masks.rook_lines[enemy_king]) & from_bit) {
        const uint64_t diag = sliders_check & (position.by_type[BISHOP] | position.by_type[QUEEN]);
        if (diag && (tesla_bishop_attacks(enemy_king, occ) & diag)) return true;
        const uint64_t ortho = sliders_check & (position.by_type[ROOK] | position.by_type[QUEEN]);
        if (ortho && (tesla_rook_attacks(enemy_king, occ) & ortho)) return true;
    }
    if (move.flags == MOVE_EN_PASSANT) {
        const uint64_t ep_bit = uint64_t(1) << (move.to + (white ? -8 : 8));
        if ((masks.bishop_lines[enemy_king] | masks.rook_lines[enemy_king]) & ep_bit) {
            const uint64_t diag = sliders_check & (position.by_type[BISHOP] | position.by_type[QUEEN]);
            if (diag && (tesla_bishop_attacks(enemy_king, occ) & diag)) return true;
            const uint64_t ortho = sliders_check & (position.by_type[ROOK] | position.by_type[QUEEN]);
            if (ortho && (tesla_rook_attacks(enemy_king, occ) & ortho)) return true;
        }
    }
    return false;
}

struct TeslaCheckInfo {
    uint64_t check_sq[7]{};
    bool initialized = false;

    inline void ensure(bool white, int enemy_king, const TeslaPositionBase& pos) {
        if (initialized) return;
        initialized = true;
        if ((unsigned)enemy_king >= 64u) return;
        const auto& masks = tesla_attack_masks();
        const uint64_t occ = pos.occupied[0] | pos.occupied[1];
        const uint64_t ek_bit = uint64_t(1) << enemy_king;
        constexpr uint64_t FILE_A = UINT64_C(0x0101010101010101);
        constexpr uint64_t FILE_H = UINT64_C(0x8080808080808080);
        check_sq[PAWN] = white
            ? (((ek_bit & ~FILE_H) >> 7) | ((ek_bit & ~FILE_A) >> 9))
            : (((ek_bit & ~FILE_A) << 7) | ((ek_bit & ~FILE_H) << 9));
        check_sq[KNIGHT] = masks.knight[enemy_king];
        const uint64_t diag = tesla_bishop_attacks(enemy_king, occ);
        const uint64_t ortho = tesla_rook_attacks(enemy_king, occ);
        check_sq[BISHOP] = diag;
        check_sq[ROOK] = ortho;
        check_sq[QUEEN] = diag | ortho;
        check_sq[KING] = 0;
    }

    __attribute__((always_inline)) inline bool gives_check(
        bool white, const Move& move, int moved_type, int enemy_king, const TeslaPositionBase& pos) {
        if ((unsigned)enemy_king >= 64u) return false;
        ensure(white, enemy_king, pos);
        if (__builtin_expect(!move.promo && move.flags == MOVE_NORMAL
                             && !(check_sq[QUEEN] & (uint64_t(1) << move.from)), 1)) {
            return (check_sq[moved_type] & (uint64_t(1) << move.to)) != 0;
        }
        return tesla_move_gives_check(white, move, moved_type, enemy_king, pos);
    }
};

// Fast legal quiet-check generator (used on qsearch qply == 0 when not in check).
inline int generate_quiet_checks_with_rays(const int board[64], bool white, Move* moves, int king,
                                           int rights, int ep, const KingRayInfo& rays,
                                           const TeslaPositionBase& position) {
    if (!rays.valid || rays.in_check()) return 0;
    const int side = white ? 0 : 1;
    const int enemy_king = position.king_sq[side ^ 1];
    if ((unsigned)enemy_king >= 64u) return 0;

    const auto& masks = tesla_attack_masks();
    const uint64_t friendly = position.occupied[side];
    const uint64_t occupied = friendly | position.occupied[side ^ 1];
    const uint64_t empty = ~occupied;
    const uint64_t ek_bit = uint64_t(1) << enemy_king;

    constexpr uint64_t FILE_A = UINT64_C(0x0101010101010101);
    constexpr uint64_t FILE_H = UINT64_C(0x8080808080808080);
    constexpr uint64_t NON_PROMO = UINT64_C(0x00FFFFFFFFFFFF00);
    const uint64_t pawn_checks = (white
        ? (((ek_bit & ~FILE_H) >> 7) | ((ek_bit & ~FILE_A) >> 9))
        : (((ek_bit & ~FILE_A) << 7) | ((ek_bit & ~FILE_H) << 9))) & empty & NON_PROMO;
    const uint64_t knight_checks = masks.knight[enemy_king] & empty;
    const uint64_t diag_checks = tesla_bishop_attacks(enemy_king, occupied) & empty;
    const uint64_t ortho_checks = tesla_rook_attacks(enemy_king, occupied) & empty;

    uint64_t check_sources = 0;
    if (pawn_checks) {
        const uint64_t our_pawns = friendly & position.by_type[PAWN];
        const uint64_t single_src = white ? (pawn_checks >> 8) : (pawn_checks << 8);
        const uint64_t rank_push2 = white ? UINT64_C(0x0000000000FF0000) : UINT64_C(0x0000FF0000000000);
        const uint64_t mid_empty = (white ? (pawn_checks >> 8) : (pawn_checks << 8)) & empty & rank_push2;
        const uint64_t double_src = white ? (mid_empty >> 8) : (mid_empty << 8);
        check_sources |= our_pawns & (single_src | double_src);
    }
    if (knight_checks) {
        for (uint64_t knights = friendly & position.by_type[KNIGHT]; knights; ) {
            const int sq = tesla_pop_first(knights);
            if (masks.knight[sq] & knight_checks) check_sources |= uint64_t(1) << sq;
        }
    }
    if (diag_checks) {
        for (uint64_t diag = friendly & (position.by_type[BISHOP] | position.by_type[QUEEN]); diag; ) {
            const int sq = tesla_pop_first(diag);
            if (tesla_bishop_attacks(sq, occupied) & diag_checks) check_sources |= uint64_t(1) << sq;
        }
    }
    if (ortho_checks) {
        for (uint64_t ortho = friendly & (position.by_type[ROOK] | position.by_type[QUEEN]); ortho; ) {
            const int sq = tesla_pop_first(ortho);
            if (tesla_rook_attacks(sq, occupied) & ortho_checks) check_sources |= uint64_t(1) << sq;
        }
    }
    if (rights & (white ? CASTLE_WK | CASTLE_WQ : CASTLE_BK | CASTLE_BQ)) {
        const int rank = white ? 0 : 56;
        if (masks.rook_lines[enemy_king] & ((uint64_t(1) << (rank + 5)) | (uint64_t(1) << (rank + 3))))
            check_sources |= (friendly & position.by_type[KING]);
    }
    uint64_t snipers = friendly & (((position.by_type[BISHOP] | position.by_type[QUEEN]) & masks.bishop_lines[enemy_king])
                                 | ((position.by_type[ROOK]   | position.by_type[QUEEN]) & masks.rook_lines[enemy_king]));
    while (snipers) {
        const uint64_t b = occupied & masks.between[enemy_king][tesla_pop_first(snipers)];
        if (b && !(b & (b - 1))) check_sources |= (b & friendly);
    }

    if (!check_sources) return 0;
    Move cand[MAX_MOVES];
    const int n = tesla_generate_bitboard<false, true, true>(board, white, cand, king, rights, ep,
                                                            rays, position, check_sources);
    int out = 0;
    for (int i = 0; i < n; ++i) {
        const int mtype = std::abs(board[cand[i].from]);
        if (tesla_move_gives_check(white, cand[i], mtype, enemy_king, position))
            moves[out++] = cand[i];
    }
    return out;
}

// ---------------------------------------------------------------------------
// Lazy enemy-threat bitboards (for threat_hist indexing in MovePicker & search)
// ---------------------------------------------------------------------------
struct TeslaThreats {
    uint64_t by_pawn = 0;
    uint64_t by_minor = 0;
    uint64_t by_rook = 0;
    bool initialized = false;

    inline void ensure(bool white, const TeslaPositionBase& pos) {
        if (initialized) return;
        initialized = true;
        constexpr uint64_t FILE_A = UINT64_C(0x0101010101010101);
        constexpr uint64_t FILE_H = UINT64_C(0x8080808080808080);
        const int enemy_side = white ? 1 : 0;
        const uint64_t enemy = pos.occupied[enemy_side];
        const uint64_t enemy_pawns = pos.by_type[PAWN] & enemy;
        if (white) {
            // Enemy is Black (pawns attack diagonally downward)
            by_pawn = ((enemy_pawns & ~FILE_H) >> 7) | ((enemy_pawns & ~FILE_A) >> 9);
        } else {
            // Enemy is White (pawns attack diagonally upward)
            by_pawn = ((enemy_pawns & ~FILE_A) << 7) | ((enemy_pawns & ~FILE_H) << 9);
        }
        const uint64_t occ = pos.occupied[0] | pos.occupied[1];
        const auto& masks = tesla_attack_masks();
        by_minor = 0;
        uint64_t m = pos.by_type[KNIGHT] & enemy;
        while (m) by_minor |= masks.knight[tesla_pop_first(m)];
        m = pos.by_type[BISHOP] & enemy;
        while (m) by_minor |= tesla_bishop_attacks(tesla_pop_first(m), occ);
        by_rook = 0;
        m = pos.by_type[ROOK] & enemy;
        while (m) by_rook |= tesla_rook_attacks(tesla_pop_first(m), occ);
    }

    inline uint64_t mask_for(int piece_type) const {
        switch (piece_type) {
            case PAWN:
            case KNIGHT:
            case BISHOP: return by_pawn;
            case ROOK:   return by_pawn | by_minor;
            case QUEEN:  return by_pawn | by_minor | by_rook;
            default:     return 0;
        }
    }
};

// ---------------------------------------------------------------------------
// MovePicker
// ---------------------------------------------------------------------------
class MovePicker {
    int* board;
    const TeslaPositionBase& position;
    KingRayInfo rays;
    Move* moves;
    Move tt, prev, priority[3];
    bool white, checked, flow, tactical_only, skip_bad_tactical, include_quiet_checks;
    int king, rights, ep, ply, phase, q_delta_max, search_depth;
    int stage = 0, size = 0, picked = 0, cached = 0, priority_index = 0, supplied_tactical = -1;
    uint16_t order[MAX_MOVES];
    enum : uint8_t { EXACT=2 };
    uint8_t slots[MAX_MOVES];
    Move tt_value = NO_MOVE;
    bool tt_returned = false;
    const int (*main_history)[64];
    const int16_t (*continuation1)[64] = nullptr;
    const int16_t (*continuation2)[64] = nullptr;
    const int16_t (*continuation3)[64] = nullptr;
    const int16_t (*continuation4)[64] = nullptr;
    const int16_t (*continuation6)[64] = nullptr;
    const int (*capture_hist)[64][7] = nullptr;
    const int16_t (*low_ply_history)[64] = nullptr;
    const int16_t (*threat_history)[2][64][64] = nullptr;
    TeslaThreats* threats = nullptr;
    Move* quiet_temp;

    int quiet_score(const Move& m) const;

    void load_tactical() {
        size = supplied_tactical >= 0 ? supplied_tactical
            : generate_tactical_moves_with_rays(board, white, moves, king, rights, ep, rays, position);
        for (int i = 0; i < size; ++i) {
            Move& m = moves[i];
            if (tt_returned && m == tt_value) {
                moves[i--] = moves[--size];
                continue;
            }
            if (m.promo == ROOK || m.promo == BISHOP) {
                slots[i] = EXACT;
                m.score = -900000 + m.promo;
            } else if (m.is_capture) {
                const int victim = m.flags == MOVE_EN_PASSANT ? PAWN : std::abs(board[m.to]);
                const int moved_type = std::abs(board[m.from]);
                if (!m.promo && q_delta_max >= 0 && !checked && tactical_only && PIECE_VALUES[victim] <= q_delta_max) {
                    moves[i--] = moves[--size];
                    continue;
                }
                slots[i] = 0;
                int capt_bonus = 0;
                if (capture_hist && moved_type >= 1 && moved_type <= 6 && victim >= 1 && victim <= 6) {
                    capt_bonus = capture_hist[moved_type][m.to][victim];
                }
                m.score = 1000000 + PIECE_VALUES[victim] * 17 - PIECE_VALUES[moved_type] + capt_bonus;
                if ((g_use_root_neural_policy || g_use_neural_policy) && ply == 0) {
                    int idx = (m.from << 6) | m.to;
                    const float* pol = g_use_root_neural_policy ? g_root_neural_policy : g_neural_policy;
                    m.score += static_cast<int>(pol[idx] * (2.0f * static_cast<float>(g_lfnn_scale_pct)));
                }
            } else {
                slots[i] = EXACT;
                m.score = quiet_score(m);
            }
        }
    }
    void evaluate_capture(int i) {
        Move& m = moves[i];
        const int moved_type = std::abs(board[m.from]);
        const int victim = m.flags == MOVE_EN_PASSANT ? PAWN : std::abs(board[m.to]);
        if (skip_bad_tactical && tactical_only && !checked && PIECE_VALUES[victim] < PIECE_VALUES[moved_type]
            && !static_exchange_ge(board, m, white, position, 0)) {
            m.score = -1000000;
            slots[i] |= EXACT;
            return;
        }
        const int value = static_exchange_eval_fast(board, m, white, position);
        int capt_bonus = 0;
        if (capture_hist && moved_type >= 1 && moved_type <= 6 && victim >= 1 && victim <= 6) {
            capt_bonus = capture_hist[moved_type][m.to][victim];
        }
        if (value >= 0) {
            m.score = 1000000 + PIECE_VALUES[victim] * 16
                    - PIECE_VALUES[moved_type] + value + capt_bonus;
        } else {
            m.score = -1000000 + value + capt_bonus;
        }
        if ((g_use_root_neural_policy || g_use_neural_policy) && ply == 0) {
            int idx = (m.from << 6) | m.to;
            const float* pol = g_use_root_neural_policy ? g_root_neural_policy : g_neural_policy;
            m.score += static_cast<int>(pol[idx] * (2.0f * static_cast<float>(g_lfnn_scale_pct)));
        }
        slots[i] |= EXACT;
    }
    __attribute__((always_inline)) int highest() const {
        if (__builtin_expect(picked >= size, 0)) return -1;
        int best = picked;
        int best_key = moves[picked].score;
        for (int i = picked + 1; i < size; ++i) {
            const int sc = moves[i].score;
            if (sc > best_key) {
                best_key = sc;
                best = i;
            }
        }
        return best;
    }
    void load_quiets();
    void load_quiet_checks() {
        if (threats) threats->ensure(white, position);
        Move* qchecks = quiet_temp;
        const int n = generate_quiet_checks_with_rays(board, white, qchecks, king, rights, ep, rays, position);
        for (int i = 0; i < n; ++i) {
            const Move& m = qchecks[i];
            if (tt_returned && m == tt_value) continue;
            assert(size < MAX_MOVES);
            moves[size] = m;
            slots[size] = EXACT;
            moves[size].score = quiet_score(m);
            ++size;
        }
    }
    int pick_slot(int best) {
        if (best != picked) {
            std::swap(moves[best], moves[picked]);
            std::swap(slots[best], slots[picked]);
        }
        return picked++;
    }
    int next_index() {
        for (;;) {
            if (stage == 0) {
                stage = 1;
                if (!is_null(tt) && tesla_resolve_legal_move(board, white, tt, tt_value,
                        king, rights, ep, rays, position)) {
                    const bool valid_tact = !tactical_only || checked || tt_value.is_capture || tt_value.promo
                        || (include_quiet_checks && tesla_move_gives_check(white, tt_value, std::abs(board[tt_value.from]),
                                                                           position.king_sq[white ? 1 : 0], position));
                    if (valid_tact) {
                        tt_value.score = 2000000; tt_returned = true;
                        return MAX_MOVES;
                    }
                }
            }
            if (stage == 1) { load_tactical(); stage = 2; }
            if (stage == 2) {
                const int best = highest();
                if (best >= 0) {
                    if (!(slots[best] & EXACT)) { evaluate_capture(best); continue; }
                    if (moves[best].score >= 0) return pick_slot(best);
                }
                if (tactical_only && !checked && skip_bad_tactical) {
                    if (!include_quiet_checks) return -1;
                    stage = 6;
                    continue;
                }
                stage = (checked || tactical_only) ? 5 : 3;
            }
            if (stage == 3) {
                while (priority_index < 3) {
                    const int p_cur = priority_index++;
                    const Move candidate = priority[p_cur];
                    if (is_null(candidate) || candidate.promo != 0 || (unsigned)candidate.to >= 64u
                        || board[candidate.to] != 0 || (tt_returned && candidate == tt_value)) continue;
                    const int pc = board[candidate.from];
                    if (pc == 0 || (pc > 0) != white) continue;
                    if ((p_cur >= 1 && candidate == priority[0]) || (p_cur == 2 && candidate == priority[1])) continue;
                    if (__builtin_expect((unsigned)ep < 64u && candidate.to == ep && std::abs(pc) == PAWN, 0)) {
                        bool duplicate = false;
                        for (int j = 0; j < size; ++j) if (candidate == moves[j]) { duplicate = true; break; }
                        if (duplicate) continue;
                    }
                    Move resolved;
                    if (tesla_resolve_legal_move(board, white, candidate, resolved, king, rights, ep, rays, position)
                        && !resolved.is_capture && !resolved.promo) {
                        assert(size < MAX_MOVES);
                        moves[size] = resolved; moves[size].score = quiet_score(resolved);
                        slots[size] = EXACT;
                        return pick_slot(size++);
                    }
                }
                stage = 4;
            }
            if (stage == 4) { load_quiets(); stage = 5; }
            if (stage == 5) {
                int best = highest();
                if (best < 0) {
                    if (tactical_only && !checked && include_quiet_checks) {
                        stage = 6;
                        continue;
                    }
                    return -1;
                }
                if (!(slots[best] & EXACT)) { evaluate_capture(best); continue; }
                return pick_slot(best);
            }
            if (stage == 6) {
                size = picked;
                include_quiet_checks = false;
                load_quiet_checks();
                stage = 5;
            }
        }
    }

public:
    MovePicker(int b[64], bool w, Move* storage, int k, int cr, int e,
        const KingRayInfo& r, const TeslaPositionBase& pos, const Move& hash_move,
        int p, const Move& previous, bool use_flow = false, bool only_tactical = false,
        int tactical_count = -1, int sensing = 0,
        TeslaSearchScratch& worker = tesla_search_scratch,
        bool skip_bad_captures = false, int qsearch_delta_max = -1,
        TeslaThreats* threat_state = nullptr, bool include_qchecks = false,
        int d = 0);

    bool ensure(int i) {
        while (cached <= i) {
            const int index = next_index();
            if (index < 0) return false;
            assert(cached < MAX_MOVES);
            order[cached++] = static_cast<uint16_t>(index);
        }
        return true;
    }
    Move& at(int i) { assert(i < cached); return order[i] == MAX_MOVES ? tt_value : moves[order[i]]; }
    int generated_count() const { return size; }
    int cached_count() const { return cached; }
};

inline uint64_t perft_nodes(int board[64], bool white, int rights, int ep,
                            int depth, const Board& pos, bool use_bitboard = true) {
    if (depth <= 0) return 1ULL;
    const int king = pos.king_sq[white ? 0 : 1];
    if (king < 0) return 0ULL;
    Move moves[MAX_MOVES];
    const int count = use_bitboard
        ? generate_legal_moves_fast(board, white, moves, king, rights, ep, pos)
        : generate_legal_moves_full(board, white, moves, king, rights, ep, pos);
    if (depth == 1) return static_cast<uint64_t>(count);

    uint64_t total = 0;
    for (int i = 0; i < count; ++i) {
        const Move& m = moves[i];
        int cap = 0, moved = 0;
        make_move(board, m, white, 0ULL, cap, moved);

        Board child = pos;
        const int side = white ? 0 : 1;
        const int moved_type = std::abs(moved);
        const uint64_t from_bit = uint64_t(1) << m.from;
        const uint64_t to_bit = uint64_t(1) << m.to;
        child.occupied[side] ^= from_bit | to_bit;
        if (m.promo) {
            child.by_type[PAWN] ^= from_bit;
            child.by_type[m.promo] ^= to_bit;
        } else {
            child.by_type[moved_type] ^= from_bit | to_bit;
        }
        if (m.flags == MOVE_EN_PASSANT) {
            const int cap_sq = m.to + (white ? -8 : 8);
            const uint64_t cap_bit = uint64_t(1) << cap_sq;
            child.occupied[side ^ 1] ^= cap_bit;
            child.by_type[PAWN] ^= cap_bit;
        } else if (cap) {
            child.occupied[side ^ 1] ^= to_bit;
            child.by_type[std::abs(cap)] ^= to_bit;
        }
        if (m.flags == MOVE_CASTLE_KING || m.flags == MOVE_CASTLE_QUEEN) {
            const int br = white ? 0 : 56;
            const int rf = (m.flags == MOVE_CASTLE_KING) ? (br + 7) : br;
            const int rt = (m.flags == MOVE_CASTLE_KING) ? (br + 5) : (br + 3);
            const uint64_t rbits = (uint64_t(1) << rf) | (uint64_t(1) << rt);
            child.occupied[side] ^= rbits;
            child.by_type[ROOK] ^= rbits;
        }
        if (moved_type == KING) child.king_sq[side] = m.to;

        const int next_rights = updated_castling_rights(rights, m, moved_type, white);
        const int next_ep = updated_ep_square(ep, m, moved_type);
        total += perft_nodes(board, !white, next_rights, next_ep, depth - 1, child, use_bitboard);
        unmake_move(board, m, cap, moved);
    }
    return total;
}

inline uint64_t perft_root(int board[64], bool white, int rights, int ep,
                           int depth, bool use_bitboard = true) {
    Board pos(board);
    return perft_nodes(board, white, rights, ep, depth, pos, use_bitboard);
}

} // namespace core
