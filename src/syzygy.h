#pragma once
#include "board.h"
#include "movegen.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace syzygy {

enum WDLScore : int {
    WDL_LOSS = -2,
    WDL_BLESSED_LOSS = -1,
    WDL_DRAW = 0,
    WDL_CURSED_WIN = 1,
    WDL_WIN = 2,
};

enum ProbeState : int {
    FAIL = 0,
    OK = 1,
    CHANGE_STM = -1,
    ZEROING_BEST_MOVE = 2,
};

struct TableStats {
    int wdl_count = 0;
    int dtz_count = 0;
    int max_cardinality = 0;
    std::string paths;
};

inline int g_probe_depth = 1;
inline int g_probe_limit = 7;
inline bool g_fifty_move_rule = true;

namespace detail {

constexpr int TB_MAX_PIECES = 7;
constexpr int TB_HASH_BITS = 16;
constexpr int TB_HASH_SIZE = 1 << TB_HASH_BITS;
constexpr int TB_MAX_PIECE_TABLES = 650;
constexpr int TB_MAX_PAWN_TABLES = 861;

constexpr uint32_t TB_MAGIC[2] = {0x5d23e871u, 0xa50c66d7u}; // .rtbw (WDL), .rtbz (DTZ)
constexpr const char* TB_SUFFIX[2] = {".rtbw", ".rtbz"};
enum { TB_WDL = 0, TB_DTZ = 1 };
enum { ENC_PIECE = 0, ENC_FILE = 1, ENC_RANK = 2 };

#if defined(_WIN32)
using map_handle_t = HANDLE;
constexpr char PATH_SEP = ';';
#else
using map_handle_t = size_t;
constexpr char PATH_SEP = ':';
#endif

inline uint16_t read_le_u16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t read_le_u32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0])
         | (static_cast<uint32_t>(p[1]) << 8)
         | (static_cast<uint32_t>(p[2]) << 16)
         | (static_cast<uint32_t>(p[3]) << 24);
}

inline uint32_t read_be_u32(const uint8_t* p) {
    return (static_cast<uint32_t>(p[0]) << 24)
         | (static_cast<uint32_t>(p[1]) << 16)
         | (static_cast<uint32_t>(p[2]) << 8)
         |  static_cast<uint32_t>(p[3]);
}

inline uint64_t read_be_u64(const uint8_t* p) {
    return (static_cast<uint64_t>(p[0]) << 56)
         | (static_cast<uint64_t>(p[1]) << 48)
         | (static_cast<uint64_t>(p[2]) << 40)
         | (static_cast<uint64_t>(p[3]) << 32)
         | (static_cast<uint64_t>(p[4]) << 24)
         | (static_cast<uint64_t>(p[5]) << 16)
         | (static_cast<uint64_t>(p[6]) << 8)
         |  static_cast<uint64_t>(p[7]);
}

template <typename T>
inline int sign_of(T val) {
    return (T(0) < val) - (val < T(0));
}

constexpr int kWdlToDtz[5] = {-1, -101, 0, 101, 1};
constexpr char kPieceChars[] = " PNBRQK";
constexpr int8_t kOffDiag[64] = {
    0, -1, -1, -1, -1, -1, -1, -1,  1,  0, -1, -1, -1, -1, -1, -1,
    1,  1,  0, -1, -1, -1, -1, -1,  1,  1,  1,  0, -1, -1, -1, -1,
    1,  1,  1,  1,  0, -1, -1, -1,  1,  1,  1,  1,  1,  0, -1, -1,
    1,  1,  1,  1,  1,  1,  0, -1,  1,  1,  1,  1,  1,  1,  1,  0
};
constexpr uint8_t kTriangle[64] = {
    6, 0, 1, 2, 2, 1, 0, 6, 0, 7, 3, 4, 4, 3, 7, 0,
    1, 3, 8, 5, 5, 8, 3, 1, 2, 4, 5, 9, 9, 5, 4, 2,
    2, 4, 5, 9, 9, 5, 4, 2, 1, 3, 8, 5, 5, 8, 3, 1,
    0, 7, 3, 4, 4, 3, 7, 0, 6, 0, 1, 2, 2, 1, 0, 6
};
constexpr uint8_t kFlipDiag[64] = {
    0, 8, 16, 24, 32, 40, 48, 56, 1, 9, 17, 25, 33, 41, 49, 57,
    2, 10, 18, 26, 34, 42, 50, 58, 3, 11, 19, 27, 35, 43, 51, 59,
    4, 12, 20, 28, 36, 44, 52, 60, 5, 13, 21, 29, 37, 45, 53, 61,
    6, 14, 22, 30, 38, 46, 54, 62, 7, 15, 23, 31, 39, 47, 55, 63
};
constexpr uint8_t kLower[64] = {
    28, 0, 1, 2, 3, 4, 5, 6, 0, 29, 7, 8, 9, 10, 11, 12,
    1, 7, 30, 13, 14, 15, 16, 17, 2, 8, 13, 31, 18, 19, 20, 21,
    3, 9, 14, 18, 32, 22, 23, 24, 4, 10, 15, 19, 22, 33, 25, 26,
    5, 11, 16, 20, 23, 25, 34, 27, 6, 12, 17, 21, 24, 26, 27, 35
};
constexpr uint8_t kDiag[64] = {
    0, 0, 0, 0, 0, 0, 0, 8, 0, 1, 0, 0, 0, 0, 9, 0,
    0, 0, 2, 0, 0, 10, 0, 0, 0, 0, 0, 3, 11, 0, 0, 0,
    0, 0, 0, 12, 4, 0, 0, 0, 0, 0, 13, 0, 0, 5, 0, 0,
    0, 14, 0, 0, 0, 0, 6, 0, 15, 0, 0, 0, 0, 0, 0, 7
};
constexpr uint8_t kFlap[2][64] = {
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 6, 12, 18, 18, 12, 6, 0,
     1, 7, 13, 19, 19, 13, 7, 1, 2, 8, 14, 20, 20, 14, 8, 2,
     3, 9, 15, 21, 21, 15, 9, 3, 4, 10, 16, 22, 22, 16, 10, 4,
     5, 11, 17, 23, 23, 17, 11, 5, 0, 0, 0, 0, 0, 0, 0, 0},
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 3, 2, 1, 0,
     4, 5, 6, 7, 7, 6, 5, 4, 8, 9, 10, 11, 11, 10, 9, 8,
     12, 13, 14, 15, 15, 14, 13, 12, 16, 17, 18, 19, 19, 18, 17, 16,
     20, 21, 22, 23, 23, 22, 21, 20, 0, 0, 0, 0, 0, 0, 0, 0}
};
constexpr uint8_t kPawnTwist[2][64] = {
    {0, 0, 0, 0, 0, 0, 0, 0, 47, 35, 23, 11, 10, 22, 34, 46,
     45, 33, 21, 9, 8, 20, 32, 44, 43, 31, 19, 7, 6, 18, 30, 42,
     41, 29, 17, 5, 4, 16, 28, 40, 39, 27, 15, 3, 2, 14, 26, 38,
     37, 25, 13, 1, 0, 12, 24, 36, 0, 0, 0, 0, 0, 0, 0, 0},
    {0, 0, 0, 0, 0, 0, 0, 0, 47, 45, 43, 41, 40, 42, 44, 46,
     39, 37, 35, 33, 32, 34, 36, 38, 31, 29, 27, 25, 24, 26, 28, 30,
     23, 21, 19, 17, 16, 18, 20, 22, 15, 13, 11, 9, 8, 10, 12, 14,
     7, 5, 3, 1, 0, 2, 4, 6, 0, 0, 0, 0, 0, 0, 0, 0}
};
constexpr int16_t kKKIdx[10][64] = {
    {-1, -1, -1, 0, 1, 2, 3, 4, -1, -1, -1, 5, 6, 7, 8, 9,
     10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
     26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41,
     42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57},
    {58, -1, -1, -1, 59, 60, 61, 62, 63, -1, -1, -1, 64, 65, 66, 67,
     68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83,
     84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99,
     100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115},
    {116, 117, -1, -1, -1, 118, 119, 120, 121, 122, -1, -1, -1, 123, 124, 125,
     126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141,
     142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157,
     158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173},
    {174, -1, -1, -1, 175, 176, 177, 178, 179, -1, -1, -1, 180, 181, 182, 183,
     184, -1, -1, -1, 185, 186, 187, 188, 189, 190, 191, 192, 193, 194, 195, 196,
     197, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212,
     213, 214, 215, 216, 217, 218, 219, 220, 221, 222, 223, 224, 225, 226, 227, 228},
    {229, 230, -1, -1, -1, 231, 232, 233, 234, 235, -1, -1, -1, 236, 237, 238,
     239, 240, -1, -1, -1, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251,
     252, 253, 254, 255, 256, 257, 258, 259, 260, 261, 262, 263, 264, 265, 266, 267,
     268, 269, 270, 271, 272, 273, 274, 275, 276, 277, 278, 279, 280, 281, 282, 283},
    {284, 285, 286, 287, 288, 289, 290, 291, 292, 293, -1, -1, -1, 294, 295, 296,
     297, 298, -1, -1, -1, 299, 300, 301, 302, 303, -1, -1, -1, 304, 305, 306,
     307, 308, 309, 310, 311, 312, 313, 314, 315, 316, 317, 318, 319, 320, 321, 322,
     323, 324, 325, 326, 327, 328, 329, 330, 331, 332, 333, 334, 335, 336, 337, 338},
    {-1, -1, 339, 340, 341, 342, 343, 344, -1, -1, 345, 346, 347, 348, 349, 350,
     -1, -1, 441, 351, 352, 353, 354, 355, -1, -1, -1, 442, 356, 357, 358, 359,
     -1, -1, -1, -1, 443, 360, 361, 362, -1, -1, -1, -1, -1, 444, 363, 364,
     -1, -1, -1, -1, -1, -1, 445, 365, -1, -1, -1, -1, -1, -1, -1, 446},
    {-1, -1, -1, 366, 367, 368, 369, 370, -1, -1, -1, 371, 372, 373, 374, 375,
     -1, -1, -1, 376, 377, 378, 379, 380, -1, -1, -1, 447, 381, 382, 383, 384,
     -1, -1, -1, -1, 448, 385, 386, 387, -1, -1, -1, -1, -1, 449, 388, 389,
     -1, -1, -1, -1, -1, -1, 450, 390, -1, -1, -1, -1, -1, -1, -1, 451},
    {452, 391, 392, 393, 394, 395, 396, 397, -1, -1, -1, -1, 398, 399, 400, 401,
     -1, -1, -1, -1, 402, 403, 404, 405, -1, -1, -1, -1, 406, 407, 408, 409,
     -1, -1, -1, -1, 453, 410, 411, 412, -1, -1, -1, -1, -1, 454, 413, 414,
     -1, -1, -1, -1, -1, -1, 455, 415, -1, -1, -1, -1, -1, -1, -1, 456},
    {457, 416, 417, 418, 419, 420, 421, 422, -1, 458, 423, 424, 425, 426, 427, 428,
     -1, -1, -1, -1, -1, 429, 430, 431, -1, -1, -1, -1, -1, 432, 433, 434,
     -1, -1, -1, -1, -1, 435, 436, 437, -1, -1, -1, -1, -1, 459, 438, 439,
     -1, -1, -1, -1, -1, -1, 460, 440, -1, -1, -1, -1, -1, -1, -1, 461}
};
constexpr uint8_t kFileToFile[8] = {0, 1, 2, 3, 3, 2, 1, 0};
constexpr int kWdlToMap[5] = {1, 3, 0, 2, 0};
constexpr uint8_t kPAFlags[5] = {8, 0, 0, 0, 4};

struct IndexTables {
    size_t binomial[7][64]{};
    size_t pawn_idx[2][6][24]{};
    size_t pawn_factor_file[6][4]{};
    size_t pawn_factor_rank[6][6]{};
    uint64_t material_hash[16][64]{};

    IndexTables() {
        for (int i = 0; i < 7; ++i) {
            for (int j = 0; j < 64; ++j) {
                size_t f = 1, l = 1;
                for (int k = 0; k < i; ++k) {
                    f *= static_cast<size_t>(j - k);
                    l *= static_cast<size_t>(k + 1);
                }
                binomial[i][j] = (j >= i - 1 || i == 0) ? (f / l) : 0;
            }
        }
        for (int i = 0; i < 6; ++i) {
            size_t s = 0;
            for (int j = 0; j < 24; ++j) {
                pawn_idx[0][i][j] = s;
                s += binomial[i][kPawnTwist[0][(1 + (j % 6)) * 8 + (j / 6)]];
                if ((j + 1) % 6 == 0) {
                    pawn_factor_file[i][j / 6] = s;
                    s = 0;
                }
            }
        }
        for (int i = 0; i < 6; ++i) {
            size_t s = 0;
            for (int j = 0; j < 24; ++j) {
                pawn_idx[1][i][j] = s;
                s += binomial[i][kPawnTwist[1][(1 + (j / 4)) * 8 + (j % 4)]];
                if ((j + 1) % 4 == 0) {
                    pawn_factor_rank[i][j / 4] = s;
                    s = 0;
                }
            }
        }
        std::mt19937_64 rng(123523465ULL);
        for (int i = 0; i < 16; ++i) {
            material_hash[i][0] = 0;
            for (int j = 1; j < 64; ++j) {
                material_hash[i][j] = rng();
            }
        }
    }
};

inline const IndexTables& index_tables() {
    static const IndexTables tbl;
    return tbl;
}

struct PairsData {
    const uint8_t* index_table = nullptr;
    const uint8_t* size_table = nullptr;
    const uint8_t* data = nullptr;
    const uint8_t* data_end = nullptr;
    const uint8_t* offset_ptr = nullptr;
    const uint8_t* sym_pat = nullptr;
    size_t num_indices = 0;
    uint32_t num_blocks = 0;
    uint32_t real_num_blocks = 0;
    uint32_t num_syms = 0;
    uint8_t block_size = 0;
    uint8_t idx_bits = 0;
    uint8_t min_len = 0;
    uint8_t h = 0;
    uint8_t const_value[2]{};
    std::vector<uint16_t> sym_len;
    std::vector<uint64_t> base;
};

struct EncInfo {
    std::unique_ptr<PairsData> precomp;
    size_t factor[TB_MAX_PIECES]{};
    uint8_t pieces[TB_MAX_PIECES]{};
    uint8_t norm[TB_MAX_PIECES]{};
};

struct BaseEntry {
    uint64_t key = 0;
    uint8_t* data[2]{nullptr, nullptr};
    size_t file_size[2]{0, 0};
    map_handle_t mapping[2]{};
    std::atomic<int> ready[2]; // 0 = unloaded, 1 = loaded, -1 = failed
    uint8_t num = 0;
    bool symmetric = false;
    bool has_pawns = false;
    bool has_dtz = false;
    bool kk_enc = false;
    uint8_t pawns[2]{0, 0};

    // Unified EncInfo & DTZ mapping storage (max 4 tables)
    EncInfo ei[8]; // WDL uses up to 8 (4 * 2), DTZ reuses up to 4 -> allocate cleanly below!
    std::vector<EncInfo> dtz_ei;
    const uint8_t* dtz_map = nullptr;
    uint32_t dtz_map_byte_off[4][4]{};
    uint8_t dtz_flags[4]{};

    BaseEntry() {
        ready[0].store(0, std::memory_order_relaxed);
        ready[1].store(0, std::memory_order_relaxed);
    }
};

struct TbHashEntry {
    uint64_t key = 0;
    BaseEntry* ptr = nullptr;
};

inline size_t subfactor(size_t k, size_t n) {
    size_t f = n, l = 1;
    for (size_t i = 1; i < k; ++i) {
        f *= (n - i);
        l *= (i + 1);
    }
    return f / l;
}

inline uint64_t calc_key_from_pcs(const int pcs[16], bool flip) {
    const auto& tbl = index_tables();
    uint64_t key = 0;
    const int color = flip ? 8 : 0;
    for (int i = 1; i <= 6; ++i) {
        key += tbl.material_hash[i][pcs[i ^ color]];
        key += tbl.material_hash[i + 8][pcs[(i + 8) ^ color]];
    }
    return key;
}

inline uint64_t calc_key_from_board(const core::Board& pos) {
    const auto& tbl = index_tables();
    uint64_t key = 0;
    for (int pt = core::PAWN; pt <= core::KING; ++pt) {
        const int wc = __builtin_popcountll(pos.occupied[0] & pos.by_type[pt]);
        const int bc = __builtin_popcountll(pos.occupied[1] & pos.by_type[pt]);
        key += tbl.material_hash[pt][wc];
        key += tbl.material_hash[pt + 8][bc];
    }
    return key;
}

inline void format_tb_name(const core::Board& pos, char* str, bool flip) {
    const int side_a = flip ? 1 : 0;
    const int side_b = side_a ^ 1;
    for (int pt = core::KING; pt >= core::PAWN; --pt) {
        const int cnt = __builtin_popcountll(pos.occupied[side_a] & pos.by_type[pt]);
        for (int i = 0; i < cnt; ++i) *str++ = kPieceChars[pt];
    }
    *str++ = 'v';
    for (int pt = core::KING; pt >= core::PAWN; --pt) {
        const int cnt = __builtin_popcountll(pos.occupied[side_b] & pos.by_type[pt]);
        for (int i = 0; i < cnt; ++i) *str++ = kPieceChars[pt];
    }
    *str = '\0';
}

inline bool calc_symlen(PairsData* d, uint32_t s, std::vector<uint8_t>& colour) {
    if (s >= d->num_syms) return false;
    colour[s] = 1; // visiting
    const uint8_t* w = d->sym_pat + 3ULL * s;
    const uint32_t s2 = static_cast<uint32_t>((w[2] << 4) | (w[1] >> 4));
    if (s2 == 0x0FFFu) {
        d->sym_len[s] = 0;
        colour[s] = 2;
        return true;
    }
    const uint32_t s1 = static_cast<uint32_t>(((w[1] & 0x0Fu) << 8) | w[0]);
    if (s1 >= d->num_syms || s2 >= d->num_syms) return false;
    if (colour[s1] == 1 || colour[s2] == 1) return false;
    if (colour[s1] == 0 && !calc_symlen(d, s1, colour)) return false;
    if (colour[s2] == 0 && !calc_symlen(d, s2, colour)) return false;
    const uint32_t sum = static_cast<uint32_t>(d->sym_len[s1]) + static_cast<uint32_t>(d->sym_len[s2]) + 1u;
    if (sum > 65535u) return false;
    d->sym_len[s] = static_cast<uint16_t>(sum);
    colour[s] = 2;
    return true;
}

inline int leading_pawn(int* p, const BaseEntry* be, int enc) {
    for (int i = 1; i < be->pawns[0]; ++i) {
        if (kFlap[enc - 1][p[0]] > kFlap[enc - 1][p[i]]) std::swap(p[0], p[i]);
    }
    return (enc == ENC_FILE) ? kFileToFile[p[0] & 7] : ((p[0] - 8) >> 3);
}

inline size_t encode_squares(int* p, const EncInfo* ei, const BaseEntry* be, int enc) {
    const auto& tbl = index_tables();
    const int n = be->num;
    size_t idx = 0;
    int k = 0;

    if (p[0] & 0x04) {
        for (int i = 0; i < n; ++i) p[i] ^= 0x07;
    }

    if (enc == ENC_PIECE) {
        if (p[0] & 0x20) {
            for (int i = 0; i < n; ++i) p[i] ^= 0x38;
        }
        for (int i = 0; i < n; ++i) {
            if (kOffDiag[p[i]]) {
                if (kOffDiag[p[i]] > 0 && i < (be->kk_enc ? 2 : 3)) {
                    for (int j = 0; j < n; ++j) p[j] = kFlipDiag[p[j]];
                }
                break;
            }
        }
        if (be->kk_enc) {
            idx = static_cast<size_t>(kKKIdx[kTriangle[p[0]]][p[1]]);
            k = 2;
        } else {
            const int s1 = (p[1] > p[0]);
            const int s2 = (p[2] > p[0]) + (p[2] > p[1]);
            if (kOffDiag[p[0]]) {
                idx = static_cast<size_t>(kTriangle[p[0]] * 63 * 62 + (p[1] - s1) * 62 + (p[2] - s2));
            } else if (kOffDiag[p[1]]) {
                idx = static_cast<size_t>(6 * 63 * 62 + kDiag[p[0]] * 28 * 62 + kLower[p[1]] * 62 + p[2] - s2);
            } else if (kOffDiag[p[2]]) {
                idx = static_cast<size_t>(6 * 63 * 62 + 4 * 28 * 62 + kDiag[p[0]] * 7 * 28
                    + (kDiag[p[1]] - s1) * 28 + kLower[p[2]]);
            } else {
                idx = static_cast<size_t>(6 * 63 * 62 + 4 * 28 * 62 + 4 * 7 * 28 + kDiag[p[0]] * 7 * 6
                    + (kDiag[p[1]] - s1) * 6 + (p[2] - s2));
            }
            k = 3;
        }
        idx *= ei->factor[0];
    } else {
        for (int i = 1; i < be->pawns[0]; ++i) {
            for (int j = i + 1; j < be->pawns[0]; ++j) {
                if (kPawnTwist[enc - 1][p[i]] < kPawnTwist[enc - 1][p[j]]) std::swap(p[i], p[j]);
            }
        }
        k = be->pawns[0];
        idx = tbl.pawn_idx[enc - 1][k - 1][kFlap[enc - 1][p[0]]];
        for (int i = 1; i < k; ++i) {
            idx += tbl.binomial[k - i][kPawnTwist[enc - 1][p[i]]];
        }
        idx *= ei->factor[0];

        if (be->pawns[1]) {
            const int t = k + be->pawns[1];
            for (int i = k; i < t; ++i) {
                for (int j = i + 1; j < t; ++j) {
                    if (p[i] > p[j]) std::swap(p[i], p[j]);
                }
            }
            size_t s = 0;
            for (int i = k; i < t; ++i) {
                const int sq = p[i];
                int skips = 0;
                for (int j = 0; j < k; ++j) skips += (sq > p[j]);
                s += tbl.binomial[i - k + 1][sq - skips - 8];
            }
            idx += s * ei->factor[k];
            k = t;
        }
    }

    for (; k < n;) {
        const int t = k + ei->norm[k];
        for (int i = k; i < t; ++i) {
            for (int j = i + 1; j < t; ++j) {
                if (p[i] > p[j]) std::swap(p[i], p[j]);
            }
        }
        size_t s = 0;
        for (int i = k; i < t; ++i) {
            const int sq = p[i];
            int skips = 0;
            for (int j = 0; j < k; ++j) skips += (sq > p[j]);
            s += tbl.binomial[i - k + 1][sq - skips];
        }
        idx += s * ei->factor[k];
        k = t;
    }
    return idx;
}

inline size_t init_enc_info(EncInfo* ei, const BaseEntry* be, const uint8_t* tb, int shift, int t, int enc) {
    const auto& tbl = index_tables();
    const bool more_pawns = (enc != ENC_PIECE) && (be->pawns[1] > 0);
    for (int i = 0; i < be->num; ++i) {
        ei->pieces[i] = static_cast<uint8_t>((tb[i + 1 + more_pawns] >> shift) & 0x0Fu);
        ei->norm[i] = 0;
    }
    const int order = (tb[0] >> shift) & 0x0Fu;
    const int order2 = more_pawns ? ((tb[1] >> shift) & 0x0Fu) : 0x0Fu;

    int k = ei->norm[0] = (enc != ENC_PIECE) ? be->pawns[0] : (be->kk_enc ? 2 : 3);
    if (more_pawns) {
        ei->norm[k] = be->pawns[1];
        k += ei->norm[k];
    }
    for (int i = k; i < be->num; i += ei->norm[i]) {
        for (int j = i; j < be->num && ei->pieces[j] == ei->pieces[i]; ++j) {
            ++ei->norm[i];
        }
    }

    int n = 64 - k;
    size_t f = 1;
    for (int i = 0; k < be->num || i == order || i == order2; ++i) {
        if (i == order) {
            ei->factor[0] = f;
            f *= (enc == ENC_FILE) ? tbl.pawn_factor_file[ei->norm[0] - 1][t]
               : (enc == ENC_RANK) ? tbl.pawn_factor_rank[ei->norm[0] - 1][t]
               : be->kk_enc        ? size_t(462)
                                   : size_t(31332);
        } else if (i == order2) {
            ei->factor[ei->norm[0]] = f;
            f *= subfactor(ei->norm[ei->norm[0]], static_cast<size_t>(48 - ei->norm[0]));
        } else {
            ei->factor[k] = f;
            f *= subfactor(ei->norm[k], static_cast<size_t>(n));
            n -= ei->norm[k];
            k += ei->norm[k];
        }
    }
    return f;
}

inline std::unique_ptr<PairsData> setup_pairs(const uint8_t** ptr, const uint8_t* end_ptr,
                                              size_t tb_size, size_t size[3],
                                              uint8_t* flags, int type) {
    const uint8_t* data = *ptr;
    if (data + 2 > end_ptr) return nullptr;

    *flags = data[0];
    if (data[0] & 0x80) {
        auto d = std::make_unique<PairsData>();
        d->idx_bits = 0;
        d->const_value[0] = (type == TB_WDL) ? data[1] : 0;
        d->const_value[1] = 0;
        *ptr = data + 2;
        size[0] = size[1] = size[2] = 0;
        return d;
    }

    if (data + 12 > end_ptr) return nullptr;
    const uint8_t block_size = data[1];
    const uint8_t idx_bits = data[2];
    const uint32_t real_num_blocks = read_le_u32(&data[4]);
    const uint32_t num_blocks = real_num_blocks + data[3];
    const int max_len = data[8];
    const int min_len = data[9];
    if (max_len < min_len || min_len < 1 || max_len > 32
        || block_size < 3 || block_size > 31
        || idx_bits == 0 || idx_bits > 63
        || real_num_blocks == 0 || num_blocks < real_num_blocks) {
        return nullptr;
    }
    const int h = max_len - min_len + 1;
    if (data + 12 + 2 * h > end_ptr) return nullptr;

    const uint32_t num_syms = read_le_u16(&data[10 + 2 * h]);
    if (num_syms == 0 || num_syms > 4096) return nullptr;
    const size_t sym_bytes = 3ULL * num_syms + (num_syms & 1u);
    if (data + 12 + 2 * h + sym_bytes > end_ptr) return nullptr;

    const size_t num_indices = (tb_size + (size_t(1) << idx_bits) - 1) >> idx_bits;
    if (num_indices == 0) return nullptr;

    auto d = std::make_unique<PairsData>();
    d->block_size = block_size;
    d->idx_bits = idx_bits;
    d->offset_ptr = &data[10];
    d->sym_pat = &data[12 + 2 * h];
    d->num_indices = num_indices;
    d->num_blocks = num_blocks;
    d->real_num_blocks = real_num_blocks;
    d->num_syms = num_syms;
    d->min_len = static_cast<uint8_t>(min_len);
    d->h = static_cast<uint8_t>(h);
    d->sym_len.assign(num_syms, 0);
    d->base.assign(static_cast<size_t>(h), 0ULL);
    *ptr = &data[12 + 2 * h + sym_bytes];

    size[0] = 6ULL * num_indices;
    size[1] = 2ULL * num_blocks;
    size[2] = static_cast<size_t>(real_num_blocks) << block_size;

    std::vector<uint8_t> colour(num_syms, 0);
    for (uint32_t s = 0; s < num_syms; ++s) {
        if (colour[s] == 0 && !calc_symlen(d.get(), s, colour)) return nullptr;
    }

    d->base[h - 1] = 0;
    for (int i = h - 2; i >= 0; --i) {
        const uint16_t cur_off = read_le_u16(d->offset_ptr + 2 * i);
        const uint16_t nxt_off = read_le_u16(d->offset_ptr + 2 * (i + 1));
        d->base[i] = (d->base[i + 1] + cur_off - nxt_off) / 2;
    }
    for (int i = 0; i < h; ++i) {
        d->base[i] <<= 64 - (min_len + i);
    }
    return d;
}

inline const uint8_t* decompress_pairs(const PairsData* d, size_t idx, bool& ok) {
    if (!d) {
        ok = false;
        return nullptr;
    }
    if (!d->idx_bits) {
        ok = true;
        return d->const_value;
    }

    const size_t main_idx = idx >> d->idx_bits;
    if (main_idx >= d->num_indices || !d->index_table || !d->size_table || !d->data || !d->data_end) {
        ok = false;
        return nullptr;
    }
    int lit_idx = static_cast<int>(idx & ((size_t(1) << d->idx_bits) - 1))
                - static_cast<int>(size_t(1) << (d->idx_bits - 1));
    uint32_t block = read_le_u32(d->index_table + 6ULL * main_idx);
    lit_idx += static_cast<int>(read_le_u16(d->index_table + 6ULL * main_idx + 4));

    if (lit_idx < 0) {
        while (lit_idx < 0) {
            if (block == 0 || block > d->num_blocks) {
                ok = false;
                return nullptr;
            }
            lit_idx += static_cast<int>(read_le_u16(d->size_table + 2ULL * (--block))) + 1;
        }
    } else {
        for (;;) {
            if (block >= d->num_blocks) {
                ok = false;
                return nullptr;
            }
            const int sz = static_cast<int>(read_le_u16(d->size_table + 2ULL * block)) + 1;
            if (lit_idx < sz) break;
            lit_idx -= sz;
            ++block;
        }
    }

    if (block >= d->real_num_blocks) {
        ok = false;
        return nullptr;
    }
    const uint8_t* ptr = d->data + (static_cast<size_t>(block) << d->block_size);
    if (ptr + 8 > d->data_end) {
        ok = false;
        return nullptr;
    }
    const int m = d->min_len;
    const int h = d->h;
    const uint64_t* base = d->base.data();
    const uint16_t* sym_len = d->sym_len.data();

    uint64_t code = read_be_u64(ptr);
    ptr += 8;
    uint32_t bit_cnt = 0;
    uint32_t sym = 0;

    for (;;) {
        int li = 0;
        while (li + 1 < h && code < base[li]) ++li;
        sym = read_le_u16(d->offset_ptr + 2 * li);
        sym += static_cast<uint32_t>((code - base[li]) >> (64 - (m + li)));
        if (sym >= d->num_syms) {
            ok = false;
            return nullptr;
        }
        const int slen = static_cast<int>(sym_len[sym]) + 1;
        if (lit_idx < slen) break;
        lit_idx -= slen;
        const int len = m + li;
        code <<= len;
        bit_cnt += static_cast<uint32_t>(len);
        if (bit_cnt >= 32) {
            bit_cnt -= 32;
            if (ptr + 4 > d->data_end) {
                ok = false;
                return nullptr;
            }
            const uint32_t tmp = read_be_u32(ptr);
            ptr += 4;
            code |= static_cast<uint64_t>(tmp) << bit_cnt;
        }
    }

    const uint8_t* sym_pat = d->sym_pat;
    uint32_t steps = 0;
    while (sym_len[sym] != 0) {
        if (++steps > d->num_syms) {
            ok = false;
            return nullptr;
        }
        const uint8_t* w = sym_pat + 3ULL * sym;
        const uint32_t s1 = static_cast<uint32_t>(((w[1] & 0x0Fu) << 8) | w[0]);
        if (s1 >= d->num_syms) {
            ok = false;
            return nullptr;
        }
        const int sl1 = static_cast<int>(sym_len[s1]) + 1;
        if (lit_idx < sl1) {
            sym = s1;
        } else {
            lit_idx -= sl1;
            const uint32_t s2 = static_cast<uint32_t>((w[2] << 4) | (w[1] >> 4));
            if (s2 >= d->num_syms) {
                ok = false;
                return nullptr;
            }
            sym = s2;
        }
    }
    ok = true;
    return sym_pat + 3ULL * sym;
}

inline int fill_squares(const core::Board& pos, const uint8_t* pc, bool flip, int mirror, int* p, int i) {
    const uint8_t code = pc[i];
    const int pt = code & 7;
    const int piece_side = ((code >> 3) ^ (flip ? 1 : 0)) & 1;
    uint64_t bb = pos.occupied[piece_side] & pos.by_type[pt];
    while (bb) {
        p[i++] = core::tesla_pop_first(bb) ^ mirror;
    }
    return i;
}

inline void apply_move_tb(int board[64], bool white, const core::Move& m, const core::Board& pos,
                          int& out_cap, int& out_moved, core::Board& child) {
    core::make_move(board, m, white, 0ULL, out_cap, out_moved);
    child = pos;
    const int side = white ? 0 : 1;
    const int moved_type = std::abs(out_moved);
    const uint64_t from_bit = uint64_t(1) << m.from;
    const uint64_t to_bit = uint64_t(1) << m.to;
    child.occupied[side] ^= from_bit | to_bit;
    if (m.promo) {
        child.by_type[core::PAWN] ^= from_bit;
        child.by_type[m.promo] ^= to_bit;
    } else {
        child.by_type[moved_type] ^= from_bit | to_bit;
    }
    if (m.flags == core::MOVE_EN_PASSANT) {
        const int cap_sq = m.to + (white ? -8 : 8);
        const uint64_t cap_bit = uint64_t(1) << cap_sq;
        child.occupied[side ^ 1] ^= cap_bit;
        child.by_type[core::PAWN] ^= cap_bit;
    } else if (out_cap) {
        child.occupied[side ^ 1] ^= to_bit;
        child.by_type[std::abs(out_cap)] ^= to_bit;
    }
    if (m.flags == core::MOVE_CASTLE_KING || m.flags == core::MOVE_CASTLE_QUEEN) {
        const int br = white ? 0 : 56;
        const int rf = (m.flags == core::MOVE_CASTLE_KING) ? (br + 7) : br;
        const int rt = (m.flags == core::MOVE_CASTLE_KING) ? (br + 5) : (br + 3);
        const uint64_t rbits = (uint64_t(1) << rf) | (uint64_t(1) << rt);
        child.occupied[side] ^= rbits;
        child.by_type[core::ROOK] ^= rbits;
    }
    if (moved_type == core::KING) child.king_sq[side] = m.to;
}

} // namespace detail

class SyzygyManager {
public:
    SyzygyManager() = default;
    ~SyzygyManager() { clear(); }

    SyzygyManager(const SyzygyManager&) = delete;
    SyzygyManager& operator=(const SyzygyManager&) = delete;

    int max_cardinality() const {
        return max_cardinality_.load(std::memory_order_acquire);
    }

    TableStats stats() const {
        std::lock_guard<std::mutex> lk(init_mtx_);
        return stats_;
    }

    TableStats init(const std::string& paths) {
        std::lock_guard<std::mutex> lk(init_mtx_);
        clear_locked();
        if (paths.empty() || paths == "<empty>") return stats_;

        paths_ = paths;
        stats_.paths = paths;
        tb_hash_.resize(detail::TB_HASH_SIZE);
        piece_entries_.reserve(detail::TB_MAX_PIECE_TABLES);
        pawn_entries_.reserve(detail::TB_MAX_PAWN_TABLES);

        auto pchr = [](int idx) -> char { return detail::kPieceChars[core::QUEEN - idx]; };
        char name[16]{};

        // 3 pieces
        for (int i = 0; i < 5; ++i) {
            std::snprintf(name, sizeof(name), "K%cvK", pchr(i));
            register_tb(name);
        }
        // 4 pieces
        for (int i = 0; i < 5; ++i) {
            for (int j = i; j < 5; ++j) {
                std::snprintf(name, sizeof(name), "K%cvK%c", pchr(i), pchr(j));
                register_tb(name);
                std::snprintf(name, sizeof(name), "K%c%cvK", pchr(i), pchr(j));
                register_tb(name);
            }
        }
        // 5 pieces
        for (int i = 0; i < 5; ++i) {
            for (int j = i; j < 5; ++j) {
                for (int k = 0; k < 5; ++k) {
                    std::snprintf(name, sizeof(name), "K%c%cvK%c", pchr(i), pchr(j), pchr(k));
                    register_tb(name);
                }
                for (int k = j; k < 5; ++k) {
                    std::snprintf(name, sizeof(name), "K%c%c%cvK", pchr(i), pchr(j), pchr(k));
                    register_tb(name);
                }
            }
        }
        // 6 and 7 pieces (64-bit)
        if (sizeof(size_t) >= 8) {
            for (int i = 0; i < 5; ++i) {
                for (int j = i; j < 5; ++j) {
                    for (int k = i; k < 5; ++k) {
                        for (int l = (i == k) ? j : k; l < 5; ++l) {
                            std::snprintf(name, sizeof(name), "K%c%cvK%c%c", pchr(i), pchr(j), pchr(k), pchr(l));
                            register_tb(name);
                        }
                    }
                    for (int k = j; k < 5; ++k) {
                        for (int l = 0; l < 5; ++l) {
                            std::snprintf(name, sizeof(name), "K%c%c%cvK%c", pchr(i), pchr(j), pchr(k), pchr(l));
                            register_tb(name);
                        }
                        for (int l = k; l < 5; ++l) {
                            std::snprintf(name, sizeof(name), "K%c%c%c%cvK", pchr(i), pchr(j), pchr(k), pchr(l));
                            register_tb(name);
                        }
                    }
                }
            }
            if (detail::TB_MAX_PIECES >= 7) {
                for (int i = 0; i < 5; ++i) {
                    for (int j = i; j < 5; ++j) {
                        for (int k = j; k < 5; ++k) {
                            for (int l = k; l < 5; ++l) {
                                for (int m = l; m < 5; ++m) {
                                    std::snprintf(name, sizeof(name), "K%c%c%c%c%cvK", pchr(i), pchr(j), pchr(k), pchr(l), pchr(m));
                                    register_tb(name);
                                }
                                for (int m = 0; m < 5; ++m) {
                                    std::snprintf(name, sizeof(name), "K%c%c%c%cvK%c", pchr(i), pchr(j), pchr(k), pchr(l), pchr(m));
                                    register_tb(name);
                                }
                            }
                            for (int l = 0; l < 5; ++l) {
                                for (int m = l; m < 5; ++m) {
                                    std::snprintf(name, sizeof(name), "K%c%c%cvK%c%c", pchr(i), pchr(j), pchr(k), pchr(l), pchr(m));
                                    register_tb(name);
                                }
                            }
                        }
                    }
                }
            }
        }

        max_cardinality_.store(stats_.max_cardinality, std::memory_order_release);
        return stats_;
    }

    WDLScore probe_wdl(int board[64], bool white, int rights, int ep,
                       const core::Board& pos, ProbeState& result) {
        result = OK;
        return search_wdl<false>(board, white, rights, ep, pos, result);
    }

    int probe_dtz(int board[64], bool white, int rights, int ep,
                  const core::Board& pos, ProbeState& result, int depth = 0) {
        if (depth > 2) {
            result = FAIL;
            return 0;
        }
        result = OK;
        const WDLScore wdl = search_wdl<true>(board, white, rights, ep, pos, result);
        if (result == FAIL || wdl == WDL_DRAW) return 0;
        if (result == ZEROING_BEST_MOVE) return detail::kWdlToDtz[wdl + 2];

        int raw_res = OK;
        int dtz = probe_table(pos, white, wdl, &raw_res, detail::TB_DTZ);
        result = static_cast<ProbeState>(raw_res);
        if (result == FAIL) return 0;
        if (result != CHANGE_STM) {
            return (dtz + 1 + 100 * (wdl == WDL_BLESSED_LOSS || wdl == WDL_CURSED_WIN)) * detail::sign_of(wdl);
        }

        int min_dtz = 0xFFFF;
        core::Move moves[core::MAX_MOVES];
        const int king = pos.king_sq[white ? 0 : 1];
        const int n = core::generate_legal_moves_fast(board, white, moves, king, rights, ep, pos);
        for (int i = 0; i < n; ++i) {
            const core::Move& m = moves[i];
            int cap = 0, moved = 0;
            core::Board child;
            detail::apply_move_tb(board, white, m, pos, cap, moved, child);
            const int mtype = std::abs(moved);
            const int next_rights = core::updated_castling_rights(rights, m, mtype, white);
            const int next_ep = core::updated_ep_square(ep, m, mtype);
            const bool zeroing = (m.is_capture || mtype == core::PAWN);

            if (zeroing) {
                const WDLScore cw = search_wdl<false>(board, !white, next_rights, next_ep, child, result);
                dtz = -detail::kWdlToDtz[cw + 2];
            } else {
                dtz = -probe_dtz(board, !white, next_rights, next_ep, child, result, depth + 1);
            }

            if (result != FAIL && dtz == 1) {
                const int oking = child.king_sq[white ? 1 : 0];
                if (core::in_check(board, !white, oking)) {
                    core::Move omoves[core::MAX_MOVES];
                    if (core::generate_legal_moves_fast(board, !white, omoves, oking, next_rights, next_ep, child) == 0) {
                        min_dtz = 1;
                    }
                }
            }
            core::unmake_move(board, m, cap, moved);
            if (result == FAIL) return 0;

            if (!zeroing) dtz += detail::sign_of(dtz);
            if (dtz < min_dtz && detail::sign_of(dtz) == detail::sign_of(wdl)) {
                min_dtz = dtz;
            }
        }
        return (min_dtz == 0xFFFF) ? -1 : min_dtz;
    }

    bool rank_root_moves(int board[64], bool white, int rights, int ep,
                         int halfmove_clock, bool has_repeated,
                         const core::Board& pos, bool use_rule50,
                         std::vector<core::Move>& out_safe_moves,
                         WDLScore& out_root_wdl, int& out_best_rank) {
        out_safe_moves.clear();
        out_root_wdl = WDL_DRAW;
        out_best_rank = 0;
        if (rights != 0 || max_cardinality() <= 0) return false;
        const int piece_count = __builtin_popcountll(pos.occupied[0] | pos.occupied[1]);
        if (piece_count > max_cardinality()) return false;

        core::Move root_moves[core::MAX_MOVES];
        const int king = pos.king_sq[white ? 0 : 1];
        const int n = core::generate_legal_moves_fast(board, white, root_moves, king, rights, ep, pos);
        if (n <= 0) return false;

        // First attempt exact DTZ root probing
        ProbeState res = OK;
        std::vector<int> ranks(static_cast<size_t>(n), 0);
        int best_rank = -10000;
        bool dtz_ok = true;
        const int cnt50 = use_rule50 ? halfmove_clock : 0;
        const bool rep = use_rule50 && has_repeated;

        for (int i = 0; i < n; ++i) {
            const core::Move& m = root_moves[i];
            int cap = 0, moved = 0;
            core::Board child;
            detail::apply_move_tb(board, white, m, pos, cap, moved, child);
            const int mtype = std::abs(moved);
            const int next_rights = core::updated_castling_rights(rights, m, mtype, white);
            const int next_ep = core::updated_ep_square(ep, m, mtype);
            const bool zeroing = (m.is_capture || mtype == core::PAWN);

            int dtz = 0;
            if (zeroing) {
                const WDLScore wdl = static_cast<WDLScore>(-probe_wdl(board, !white, next_rights, next_ep, child, res));
                dtz = detail::kWdlToDtz[wdl + 2];
            } else {
                dtz = -probe_dtz(board, !white, next_rights, next_ep, child, res);
                dtz = (dtz > 0) ? (dtz + 1) : (dtz < 0) ? (dtz - 1) : 0;
            }
            if (res != FAIL && dtz == 2) {
                const int oking = child.king_sq[white ? 1 : 0];
                if (core::in_check(board, !white, oking)) {
                    core::Move omoves[core::MAX_MOVES];
                    if (core::generate_legal_moves_fast(board, !white, omoves, oking, next_rights, next_ep, child) == 0) {
                        dtz = 1;
                    }
                }
            }
            core::unmake_move(board, m, cap, moved);

            if (res == FAIL) {
                dtz_ok = false;
                break;
            }

            if (!use_rule50) {
                if (dtz > 100) dtz -= 100;
                else if (dtz < -100) dtz += 100;
            }

            const int r = (dtz > 0) ? ((dtz + cnt50 <= 99 && !rep) ? 1000 : (1000 - (dtz + cnt50)))
                        : (dtz < 0) ? ((-dtz * 2 + cnt50 < 100) ? -1000 : (-1000 + (-dtz + cnt50)))
                                    : 0;
            ranks[static_cast<size_t>(i)] = r;
            if (r > best_rank) best_rank = r;
        }

        if (dtz_ok) {
            for (int i = 0; i < n; ++i) {
                if (ranks[static_cast<size_t>(i)] == best_rank) out_safe_moves.push_back(root_moves[i]);
            }
            out_best_rank = best_rank;
            out_root_wdl = (best_rank >= 900) ? WDL_WIN
                         : (best_rank > 0)    ? WDL_CURSED_WIN
                         : (best_rank == 0)   ? WDL_DRAW
                         : (best_rank > -900) ? WDL_BLESSED_LOSS
                                              : WDL_LOSS;
            return !out_safe_moves.empty();
        }

        // Fallback to WDL-only root probing when DTZ files are incomplete
        static constexpr int kWdlRank[5] = {-1000, -899, 0, 899, 1000};
        best_rank = -10000;
        for (int i = 0; i < n; ++i) {
            const core::Move& m = root_moves[i];
            int cap = 0, moved = 0;
            core::Board child;
            detail::apply_move_tb(board, white, m, pos, cap, moved, child);
            const int mtype = std::abs(moved);
            const int next_rights = core::updated_castling_rights(rights, m, mtype, white);
            const int next_ep = core::updated_ep_square(ep, m, mtype);
            const WDLScore wdl = static_cast<WDLScore>(-probe_wdl(board, !white, next_rights, next_ep, child, res));
            core::unmake_move(board, m, cap, moved);
            if (res == FAIL) {
                out_safe_moves.clear();
                return false;
            }
            int eff_wdl = static_cast<int>(wdl);
            if (!use_rule50) {
                if (eff_wdl == WDL_CURSED_WIN) eff_wdl = WDL_WIN;
                else if (eff_wdl == WDL_BLESSED_LOSS) eff_wdl = WDL_LOSS;
            }
            const int r = kWdlRank[eff_wdl + 2];
            ranks[static_cast<size_t>(i)] = r;
            if (r > best_rank) best_rank = r;
        }
        for (int i = 0; i < n; ++i) {
            if (ranks[static_cast<size_t>(i)] == best_rank) out_safe_moves.push_back(root_moves[i]);
        }
        out_best_rank = best_rank;
        out_root_wdl = (best_rank == 1000)  ? WDL_WIN
                     : (best_rank > 0)      ? WDL_CURSED_WIN
                     : (best_rank == 0)     ? WDL_DRAW
                     : (best_rank > -1000)  ? WDL_BLESSED_LOSS
                                            : WDL_LOSS;
        return !out_safe_moves.empty();
    }

private:
    void clear() {
        std::lock_guard<std::mutex> lk(init_mtx_);
        clear_locked();
    }

    void clear_locked() {
        max_cardinality_.store(0, std::memory_order_release);
        for (auto& e : piece_entries_) unmap_entry(*e);
        for (auto& e : pawn_entries_) unmap_entry(*e);
        piece_entries_.clear();
        pawn_entries_.clear();
        tb_hash_.clear();
        paths_.clear();
        stats_ = TableStats{};
    }

    static void unmap_view(void* ptr, detail::map_handle_t handle) {
        if (!ptr) return;
#if defined(_WIN32)
        UnmapViewOfFile(ptr);
        if (handle) CloseHandle(handle);
#else
        if (handle) munmap(ptr, handle);
#endif
    }

    static void unmap_entry(detail::BaseEntry& be) {
        for (int t = 0; t < 2; ++t) {
            if (be.data[t]) {
                unmap_view(be.data[t], be.mapping[t]);
                be.data[t] = nullptr;
            }
            be.ready[t].store(0, std::memory_order_relaxed);
        }
    }

    std::string find_tb_file(const char* name, const char* suffix) const {
        std::istringstream iss(paths_);
        std::string dir;
        while (std::getline(iss, dir, detail::PATH_SEP)) {
            while (!dir.empty() && (dir.back() == '/' || dir.back() == '\\' || dir.back() == ' ')) {
                dir.pop_back();
            }
            if (dir.empty()) continue;
            const std::string full = dir + "/" + name + suffix;
            std::ifstream f(full, std::ios::binary);
            if (f.is_open()) return full;
        }
        return {};
    }

    void add_hash(detail::BaseEntry* ptr, uint64_t key) {
        uint32_t idx = static_cast<uint32_t>(key >> (64 - detail::TB_HASH_BITS));
        for (uint32_t probe = 0; probe < detail::TB_HASH_SIZE; ++probe) {
            if (!tb_hash_[idx].ptr) {
                tb_hash_[idx].key = key;
                tb_hash_[idx].ptr = ptr;
                return;
            }
            idx = (idx + 1) & (detail::TB_HASH_SIZE - 1);
        }
    }

    void register_tb(const char* str) {
        if (find_tb_file(str, detail::TB_SUFFIX[detail::TB_WDL]).empty()) return;

        int pcs[16]{};
        int color = 0;
        for (const char* s = str; *s; ++s) {
            if (*s == 'v') {
                color = 8;
            } else {
                for (int pt = core::PAWN; pt <= core::KING; ++pt) {
                    if (*s == detail::kPieceChars[pt]) {
                        ++pcs[pt | color];
                        break;
                    }
                }
            }
        }

        const uint64_t key = detail::calc_key_from_pcs(pcs, false);
        const uint64_t key2 = detail::calc_key_from_pcs(pcs, true);
        const bool has_pawns = (pcs[1] > 0 || pcs[9] > 0);

        auto up = std::make_unique<detail::BaseEntry>();
        detail::BaseEntry* be = up.get();
        be->has_pawns = has_pawns;
        be->key = key;
        be->symmetric = (key == key2);
        int total_pcs = 0;
        for (int i = 0; i < 16; ++i) total_pcs += pcs[i];
        be->num = static_cast<uint8_t>(total_pcs);

        ++stats_.wdl_count;
        be->has_dtz = !find_tb_file(str, detail::TB_SUFFIX[detail::TB_DTZ]).empty();
        if (be->has_dtz) ++stats_.dtz_count;
        stats_.max_cardinality = std::max(stats_.max_cardinality, static_cast<int>(be->num));

        if (!has_pawns) {
            int singles = 0;
            for (int i = 0; i < 16; ++i) if (pcs[i] == 1) ++singles;
            be->kk_enc = (singles == 2);
            be->dtz_ei.resize(1);
            piece_entries_.push_back(std::move(up));
        } else {
            be->pawns[0] = static_cast<uint8_t>(pcs[1]);
            be->pawns[1] = static_cast<uint8_t>(pcs[9]);
            if (pcs[9] && (!pcs[1] || pcs[1] > pcs[9])) {
                std::swap(be->pawns[0], be->pawns[1]);
            }
            be->dtz_ei.resize(4);
            pawn_entries_.push_back(std::move(up));
        }

        add_hash(be, key);
        if (key != key2) add_hash(be, key2);
    }

    uint8_t* map_tb(const char* name, const char* suffix, detail::map_handle_t* handle, size_t& out_size) const {
        const std::string fname = find_tb_file(name, suffix);
        if (fname.empty()) return nullptr;
#if defined(_WIN32)
        const HANDLE fd = CreateFileA(fname.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                      OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (fd == INVALID_HANDLE_VALUE) return nullptr;
        LARGE_INTEGER fsz{};
        if (!GetFileSizeEx(fd, &fsz) || fsz.QuadPart < 16 || (fsz.QuadPart % 64) != 16) {
            CloseHandle(fd);
            return nullptr;
        }
        HANDLE mmap_h = CreateFileMappingA(fd, nullptr, PAGE_READONLY, 0, 0, nullptr);
        CloseHandle(fd);
        if (!mmap_h) return nullptr;
        void* view = MapViewOfFile(mmap_h, FILE_MAP_READ, 0, 0, 0);
        if (!view) {
            CloseHandle(mmap_h);
            return nullptr;
        }
        *handle = mmap_h;
        out_size = static_cast<size_t>(fsz.QuadPart);
        return static_cast<uint8_t*>(view);
#else
        struct stat st{};
        const int fd = ::open(fname.c_str(), O_RDONLY);
        if (fd == -1) return nullptr;
        if (fstat(fd, &st) != 0 || st.st_size < 16 || (st.st_size % 64) != 16) {
            ::close(fd);
            return nullptr;
        }
        void* view = ::mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_SHARED, fd, 0);
        ::close(fd);
        if (view == MAP_FAILED) return nullptr;
        *handle = static_cast<size_t>(st.st_size);
        out_size = static_cast<size_t>(st.st_size);
        return static_cast<uint8_t*>(view);
#endif
    }

    bool init_table(detail::BaseEntry* be, const char* str, int type) {
        size_t mapped_size = 0;
        uint8_t* raw = map_tb(str, detail::TB_SUFFIX[type], &be->mapping[type], mapped_size);
        if (!raw) return false;
        const uint8_t* end_ptr = raw + mapped_size;

        if (mapped_size < 16 || detail::read_le_u32(raw) != detail::TB_MAGIC[type]) {
            unmap_view(raw, be->mapping[type]);
            return false;
        }
        be->data[type] = raw;
        be->file_size[type] = mapped_size;

        const bool split = (type != detail::TB_DTZ) && ((raw[4] & 0x01u) != 0);
        const uint8_t* data = raw + 5;
        const int num = be->has_pawns ? 4 : 1;
        detail::EncInfo* ei = (type == detail::TB_WDL) ? be->ei : be->dtz_ei.data();
        const int enc = !be->has_pawns ? detail::ENC_PIECE : detail::ENC_FILE;

        size_t tb_size[4][2]{};
        const size_t stride = static_cast<size_t>(be->num) + 1 + (be->has_pawns && be->pawns[1] ? 1 : 0);
        for (int t = 0; t < num; ++t) {
            if (data + stride > end_ptr) return false;
            tb_size[t][0] = detail::init_enc_info(&ei[t], be, data, 0, t, enc);
            if (split) tb_size[t][1] = detail::init_enc_info(&ei[num + t], be, data, 4, t, enc);
            data += stride;
        }
        data += reinterpret_cast<uintptr_t>(data) & 1u;

        size_t size[4][2][3]{};
        for (int t = 0; t < num; ++t) {
            uint8_t flags = 0;
            ei[t].precomp = detail::setup_pairs(&data, end_ptr, tb_size[t][0], size[t][0], &flags, type);
            if (!ei[t].precomp) return false;
            if (type == detail::TB_DTZ) be->dtz_flags[t] = flags;
            if (split) {
                ei[num + t].precomp = detail::setup_pairs(&data, end_ptr, tb_size[t][1], size[t][1], &flags, type);
                if (!ei[num + t].precomp) return false;
            } else if (type != detail::TB_DTZ) {
                ei[num + t].precomp.reset();
            }
        }

        if (type == detail::TB_DTZ) {
            const uint8_t* map_base = data;
            be->dtz_map = map_base;
            for (int t = 0; t < num; ++t) {
                if (be->dtz_flags[t] & 2u) {
                    if (!(be->dtz_flags[t] & 16u)) {
                        for (int i = 0; i < 4; ++i) {
                            if (data >= end_ptr) return false;
                            be->dtz_map_byte_off[t][i] = static_cast<uint32_t>((data + 1) - map_base);
                            data += 1 + data[0];
                            if (data > end_ptr) return false;
                        }
                    } else {
                        data += reinterpret_cast<uintptr_t>(data) & 1u;
                        for (int i = 0; i < 4; ++i) {
                            if (data + 2 > end_ptr) return false;
                            be->dtz_map_byte_off[t][i] = static_cast<uint32_t>((data + 2) - map_base);
                            data += 2 + 2 * static_cast<size_t>(detail::read_le_u16(data));
                            if (data > end_ptr) return false;
                        }
                    }
                }
            }
            data += reinterpret_cast<uintptr_t>(data) & 1u;
        }

        for (int t = 0; t < num; ++t) {
            if (data + size[t][0][0] > end_ptr) return false;
            ei[t].precomp->index_table = data;
            data += size[t][0][0];
            if (split) {
                if (data + size[t][1][0] > end_ptr) return false;
                ei[num + t].precomp->index_table = data;
                data += size[t][1][0];
            }
        }

        for (int t = 0; t < num; ++t) {
            if (data + size[t][0][1] > end_ptr) return false;
            ei[t].precomp->size_table = data;
            data += size[t][0][1];
            if (split) {
                if (data + size[t][1][1] > end_ptr) return false;
                ei[num + t].precomp->size_table = data;
                data += size[t][1][1];
            }
        }

        for (int t = 0; t < num; ++t) {
            data = reinterpret_cast<const uint8_t*>((reinterpret_cast<uintptr_t>(data) + 0x3FULL) & ~uintptr_t(0x3FULL));
            if (data + size[t][0][2] > end_ptr) return false;
            ei[t].precomp->data = data;
            ei[t].precomp->data_end = end_ptr;
            data += size[t][0][2];
            if (split) {
                data = reinterpret_cast<const uint8_t*>((reinterpret_cast<uintptr_t>(data) + 0x3FULL) & ~uintptr_t(0x3FULL));
                if (data + size[t][1][2] > end_ptr) return false;
                ei[num + t].precomp->data = data;
                ei[num + t].precomp->data_end = end_ptr;
                data += size[t][1][2];
            }
        }
        return true;
    }

    int probe_table(const core::Board& pos, bool white, int s, int* success, int type) {
        if (type == detail::TB_WDL && (pos.occupied[0] | pos.occupied[1]) == pos.by_type[core::KING]) {
            return 0; // KvK
        }
        const uint64_t key = detail::calc_key_from_board(pos);
        uint32_t hash_idx = static_cast<uint32_t>(key >> (64 - detail::TB_HASH_BITS));
        detail::BaseEntry* be = nullptr;
        for (uint32_t probe = 0; probe < detail::TB_HASH_SIZE; ++probe) {
            if (!tb_hash_[hash_idx].key) break;
            if (tb_hash_[hash_idx].key == key) {
                be = tb_hash_[hash_idx].ptr;
                break;
            }
            hash_idx = (hash_idx + 1) & (detail::TB_HASH_SIZE - 1);
        }
        if (!be || (type == detail::TB_DTZ && !be->has_dtz)) {
            *success = FAIL;
            return 0;
        }

        int st = be->ready[type].load(std::memory_order_acquire);
        if (st == 0) {
            std::lock_guard<std::mutex> lk(ready_mtx_);
            st = be->ready[type].load(std::memory_order_relaxed);
            if (st == 0) {
                char str[16]{};
                detail::format_tb_name(pos, str, key != be->key);
                if (!init_table(be, str, type)) {
                    unmap_view(be->data[type], be->mapping[type]);
                    be->data[type] = nullptr;
                    be->ready[type].store(-1, std::memory_order_release);
                    *success = FAIL;
                    return 0;
                }
                be->ready[type].store(1, std::memory_order_release);
                st = 1;
            }
        }
        if (st < 0) {
            *success = FAIL;
            return 0;
        }

        bool bside = false;
        bool flip = false;
        if (!be->symmetric) {
            flip = (key != be->key);
            bside = (white == flip);
        } else {
            flip = !white;
            bside = false;
        }

        const detail::EncInfo* ei = (type == detail::TB_WDL) ? be->ei : be->dtz_ei.data();
        int p[detail::TB_MAX_PIECES]{};
        size_t idx = 0;
        int t = 0;
        uint8_t flags = 0;

        if (!be->has_pawns) {
            if (type == detail::TB_DTZ) {
                flags = be->dtz_flags[0];
                if (((flags & 1u) != 0) != bside && !be->symmetric) {
                    *success = CHANGE_STM;
                    return 0;
                }
            }
            ei = (type != detail::TB_DTZ) ? &ei[bside ? 1 : 0] : ei;
            for (int i = 0; i < be->num;) {
                const int next_i = detail::fill_squares(pos, ei->pieces, flip, 0, p, i);
                if (next_i <= i || next_i > be->num) {
                    *success = FAIL;
                    return 0;
                }
                i = next_i;
            }
            idx = detail::encode_squares(p, ei, be, detail::ENC_PIECE);
        } else {
            const int mirror = flip ? 0x38 : 0;
            int i = detail::fill_squares(pos, ei->pieces, flip, mirror, p, 0);
            if (i <= 0 || i < be->pawns[0] || i > be->num) {
                *success = FAIL;
                return 0;
            }
            t = detail::leading_pawn(p, be, detail::ENC_FILE);
            if (type == detail::TB_DTZ) {
                flags = be->dtz_flags[t];
                if (((flags & 1u) != 0) != bside && !be->symmetric) {
                    *success = CHANGE_STM;
                    return 0;
                }
            }
            ei = (type == detail::TB_WDL) ? &ei[t + 4 * (bside ? 1 : 0)] : &ei[t];
            while (i < be->num) {
                const int next_i = detail::fill_squares(pos, ei->pieces, flip, mirror, p, i);
                if (next_i <= i || next_i > be->num) {
                    *success = FAIL;
                    return 0;
                }
                i = next_i;
            }
            idx = detail::encode_squares(p, ei, be, detail::ENC_FILE);
        }

        bool ok = false;
        const uint8_t* w = detail::decompress_pairs(ei->precomp.get(), idx, ok);
        if (!ok || !w) {
            *success = FAIL;
            return 0;
        }
        if (type == detail::TB_WDL) {
            return static_cast<int>(w[0]) - 2;
        }

        int v = static_cast<int>(w[0]) + (static_cast<int>(w[1] & 0x0Fu) << 8);
        if (flags & 2u) {
            const int m = detail::kWdlToMap[s + 2];
            const uint32_t byte_off = be->dtz_map_byte_off[t][m];
            const uint8_t* file_end = be->data[type] + be->file_size[type];
            if (!(flags & 16u)) {
                const uint8_t* mp = be->dtz_map + byte_off + static_cast<size_t>(v);
                if (mp >= file_end) {
                    *success = FAIL;
                    return 0;
                }
                v = *mp;
            } else {
                const uint8_t* mp = be->dtz_map + byte_off + 2ULL * static_cast<size_t>(v);
                if (mp + 2 > file_end) {
                    *success = FAIL;
                    return 0;
                }
                v = detail::read_le_u16(mp);
            }
        }
        if (!(flags & detail::kPAFlags[s + 2]) || (s & 1)) v *= 2;
        return v;
    }

    template <bool CheckZeroingMoves>
    WDLScore search_wdl(int board[64], bool white, int rights, int ep,
                        const core::Board& pos, ProbeState& result) {
        const int king = pos.king_sq[white ? 0 : 1];
        core::Move moves[core::MAX_MOVES];
        const int total_count = core::generate_legal_moves_fast(board, white, moves, king, rights, ep, pos);
        if (total_count == 0) {
            result = OK;
            return core::in_check(board, white, king) ? WDL_LOSS : WDL_DRAW;
        }

        WDLScore best_value = WDL_LOSS;
        int move_count = 0;
        for (int i = 0; i < total_count; ++i) {
            const core::Move& m = moves[i];
            if (!m.is_capture && (!CheckZeroingMoves || std::abs(board[m.from]) != core::PAWN)) {
                continue;
            }
            ++move_count;
            int cap = 0, moved = 0;
            core::Board child;
            detail::apply_move_tb(board, white, m, pos, cap, moved, child);
            const int mtype = std::abs(moved);
            const int next_rights = core::updated_castling_rights(rights, m, mtype, white);
            const int next_ep = core::updated_ep_square(ep, m, mtype);
            const WDLScore val = static_cast<WDLScore>(-search_wdl<false>(board, !white, next_rights, next_ep, child, result));
            core::unmake_move(board, m, cap, moved);

            if (result == FAIL) return WDL_DRAW;
            if (val > best_value) {
                best_value = val;
                if (val >= WDL_WIN) {
                    result = ZEROING_BEST_MOVE;
                    return val;
                }
            }
        }

        const bool no_more_moves = (move_count > 0 && move_count == total_count);
        WDLScore value = WDL_DRAW;
        if (no_more_moves) {
            value = best_value;
        } else {
            int raw_res = OK;
            value = static_cast<WDLScore>(probe_table(pos, white, 0, &raw_res, detail::TB_WDL));
            result = static_cast<ProbeState>(raw_res);
            if (result == FAIL) return WDL_DRAW;
        }

        if (best_value >= value) {
            result = (best_value > WDL_DRAW || no_more_moves) ? ZEROING_BEST_MOVE : OK;
            return best_value;
        }
        result = OK;
        return value;
    }

    mutable std::mutex init_mtx_;
    std::mutex ready_mtx_;
    std::atomic<int> max_cardinality_{0};
    std::string paths_;
    TableStats stats_;
    std::vector<std::unique_ptr<detail::BaseEntry>> piece_entries_;
    std::vector<std::unique_ptr<detail::BaseEntry>> pawn_entries_;
    std::vector<detail::TbHashEntry> tb_hash_;
};

inline SyzygyManager& manager() {
    static SyzygyManager* inst = new SyzygyManager();
    return *inst;
}

} // namespace syzygy
