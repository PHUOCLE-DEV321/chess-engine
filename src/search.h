#pragma once
#include <vector>
#include <chrono>
#include <cstring>
#include <cstdio>
#include <cmath>
#include <cassert>
#include <algorithm>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <array>
#include <atomic>
#include <memory>
#include <type_traits>

#include "board.h"
#include "movegen.h"
#include "eval.h"
#include "syzygy.h"

using core::BOUND_NONE;
using core::BOUND_EXACT;
using core::BOUND_LOWER;
using core::BOUND_UPPER;

// =============================== Transposition Table Entry ===================
struct TTEntry {
    static constexpr int NO_STATIC_EVAL = 32767;
    uint64_t key = 0;
    int32_t score = 0;
    uint32_t packed_move = 0;
    int16_t depth = -1;
    int16_t static_eval = NO_STATIC_EVAL;
    uint8_t flag = BOUND_NONE;
    bool tt_pv = false;

    void set_move(const core::Move& move) {
        if (core::is_null(move)) {
            packed_move = 0;
            return;
        }
        assert(move.from >= 0 && move.from < 64);
        assert(move.to >= 0 && move.to < 64);
        assert(move.from != move.to);
        assert(move.promo >= 0 && move.promo < 8);
        assert(move.is_capture == 0 || move.is_capture == 1);
        assert(move.flags >= 0 && move.flags < 4);
        packed_move = static_cast<uint32_t>(move.from)
                    | (static_cast<uint32_t>(move.to) << 6)
                    | (static_cast<uint32_t>(move.promo) << 12)
                    | (static_cast<uint32_t>(move.is_capture) << 15)
                    | (static_cast<uint32_t>(move.flags & 3) << 16);
    }

    core::Move get_move() const {
        if (packed_move == 0) return core::NO_MOVE;
        return core::Move{
            static_cast<int>(packed_move & 63u),
            static_cast<int>((packed_move >> 6) & 63u),
            static_cast<int>((packed_move >> 12) & 7u),
            static_cast<int>((packed_move >> 15) & 1u),
            0,
            static_cast<int>((packed_move >> 16) & 3u)
        };
    }
};
static_assert(sizeof(TTEntry) == 24, "TT entry must stay compact (24 bytes)");
static_assert(std::is_trivially_copyable<TTEntry>::value, "TT entry must be trivially copyable");

constexpr size_t TT_BITS = 19;
constexpr size_t TT_SIZE = size_t(1) << TT_BITS; // 512K clusters = 2M slots (32 MB default)

// 64-byte cache-aligned 4-way lockless cluster with XOR verification (key = xor_key ^ data)
struct alignas(16) TTSlot {
    uint64_t xor_key = 0;
    uint64_t data = 0;
};
static_assert(sizeof(TTSlot) == 16, "TTSlot must be 16 bytes");

struct alignas(64) TTCluster {
    TTSlot slots[4];
};
static_assert(sizeof(TTCluster) == 64, "TTCluster must match 64-byte cache line");

inline constexpr int MAX_SMP_THREADS = 128;

struct TeslaSMPContext {
    struct alignas(64) PaddedAtomicLL {
        std::atomic<long long> v{0};
    };
    std::vector<TTCluster>& table;
    long long limit;
    int worker_count = 1;
    alignas(64) std::atomic<bool> stop{false};
    alignas(64) std::atomic<bool> budget_enabled{false};
    alignas(64) std::atomic<long long> budget_nodes{0};
    std::unique_ptr<PaddedAtomicLL[]> worker_nodes;
    std::unique_ptr<PaddedAtomicLL[]> worker_tb_hits;
    TeslaSMPContext(std::vector<TTCluster>& tt, long long budget, int n_threads = 1)
        : table(tt), limit(budget), worker_count(std::clamp(n_threads, 1, MAX_SMP_THREADS)),
          worker_nodes(std::make_unique<PaddedAtomicLL[]>(worker_count)),
          worker_tb_hits(std::make_unique<PaddedAtomicLL[]>(worker_count)) {}
};

struct TeslaPVTable {
    core::Move moves[core::MAX_PLY + 2][core::MAX_PLY + 2];
    int length[core::MAX_PLY + 2]{};
    void clear() { std::memset(length, 0, sizeof(length)); }
};

namespace core {

// Correction histories shared across all Lazy SMP threads (lock-free relaxed atomics)
struct alignas(64) TeslaSharedHistories {
    std::atomic<int16_t> corr_hist[2][1 << 14]{};
    std::atomic<int16_t> non_pawn_corr_hist[2][2][1 << 12]{};
    std::atomic<int16_t> minor_corr_hist[2][1 << 12]{};
    std::atomic<int16_t> major_corr_hist[2][1 << 12]{};
    std::atomic<int16_t> cont_corr_hist[2][1 << 12]{};
    uint64_t ordering_epoch = 0;

    static void zero_flat(std::atomic<int16_t>* p, size_t n) {
        for (size_t i = 0; i < n; ++i) p[i].store(0, std::memory_order_relaxed);
    }

    void clear(uint64_t new_epoch = 0) {
        zero_flat(&corr_hist[0][0], sizeof(corr_hist) / sizeof(std::atomic<int16_t>));
        zero_flat(&non_pawn_corr_hist[0][0][0], sizeof(non_pawn_corr_hist) / sizeof(std::atomic<int16_t>));
        zero_flat(&minor_corr_hist[0][0], sizeof(minor_corr_hist) / sizeof(std::atomic<int16_t>));
        zero_flat(&major_corr_hist[0][0], sizeof(major_corr_hist) / sizeof(std::atomic<int16_t>));
        zero_flat(&cont_corr_hist[0][0], sizeof(cont_corr_hist) / sizeof(std::atomic<int16_t>));
        ordering_epoch = new_epoch;
    }
};
static_assert(std::atomic<int16_t>::is_always_lock_free, "atomic<int16_t> must be lock-free");
static_assert(std::is_trivially_destructible<TeslaSharedHistories>::value, "shared histories must be trivially destructible");

inline TeslaSharedHistories g_shared_histories;

inline TeslaSharedHistories& shared_histories() {
    return g_shared_histories;
}

struct TeslaSearchScratch {
    long long flow_prunes = 0;
    int rfs_iteration = 1;
    int rfs_raw_eval[core::MAX_PLY] = {};
    bool rfs_raw_valid[core::MAX_PLY] = {};
    long long rfs_reductions = 0, rfs_researches = 0;
    long long phase_aspiration_widened = 0, phase_aspiration_retry = 0;
    int last_completed_depth = 0, last_root_score = 0;
    core::Move opening_candidates[core::MAX_MOVES];
    int opening_count = 0;
    int last_opening_candidate_count = 0, last_opening_score_gap = 0;
    long long opening_scouts = 0, opening_full_searches = 0;
    int last_search_workers = 1;
    long long last_worker_nodes[MAX_SMP_THREADS]{};
    TeslaSMPContext* smp_context = nullptr;
    int smp_role = 0;
    bool smp_minimum_iteration = false;
    core::Move killers[core::MAX_PLY][2];
    int  history[2][64][64];
    core::Move counter[64][64];
    int16_t cont_hist[7][64][7][64]{};
    int  capture_history[7][64][7]{};
    uint8_t ply_moved_type[core::MAX_PLY + 8]{};
    int16_t threat_hist[2][2][2][64][64]{};
    int16_t low_ply_history[4][64][64]{};
    uint64_t ordering_epoch = 0;
    long long tb_hits = 0;
    uint8_t ply_to[core::MAX_PLY + 8]{};
    uint16_t cutoff_count[core::MAX_PLY + 8]{};
    uint16_t ply_move_count[core::MAX_PLY + 8]{};
    int  ply_reduction[core::MAX_PLY + 8]{};
    int  double_extensions[core::MAX_PLY + 8]{};
    int  nmp_min_ply = 0;
    int  nmp_side = 0;
    int  laterality[core::MAX_PLY + 8]{};
    long long root_move_nodes[64][64]{};
    bool root_white = true;
    int optimism[2] = {0, 0};
    const std::vector<uint64_t>* worker_game_history = nullptr;
    uint64_t path_hash[core::MAX_PLY + 8];
    long long nodes = 0;
    long long search_calls = 0, qnodes = 0;
    long long eval_calls = 0, tt_eval_hits = 0;
    std::chrono::steady_clock::time_point start_time;
    long long time_limit_ms = -1;
    long long node_limit = -1;
    bool stop = false;
    int seldepth = 0;
    const core::Move* root_filter_ptr = nullptr;
    int root_filter_count = 0;
    core::Move root_exclude_moves[32]{};
    int root_exclude_count = 0;
    core::Move root_best_move = core::NO_MOVE;
    TeslaPVTable worker_pv;
    core::TeslaMoveStorage* g_move_storage = nullptr;
    core::TeslaEvalCache* g_eval_cache = nullptr;
    core::TeslaMoveStorage& move_storage() {
        if (!g_move_storage) g_move_storage = &core::tesla_move_storage();
        return *g_move_storage;
    }
    core::TeslaEvalCache& eval_cache() {
        if (!g_eval_cache) g_eval_cache = &core::tesla_eval_cache();
        return *g_eval_cache;
    }
};
static_assert(std::is_trivially_destructible<TeslaSearchScratch>::value, "worker scratch must not register TLS destructors");
extern thread_local TeslaSearchScratch tesla_search_scratch;

} // namespace core

using core::TeslaSearchScratch;
using core::tesla_search_scratch;

#define g_flow_prunes (tesla_search_scratch.flow_prunes)
#define g_rfs_iteration (tesla_search_scratch.rfs_iteration)
#define g_rfs_raw_eval (tesla_search_scratch.rfs_raw_eval)
#define g_rfs_raw_valid (tesla_search_scratch.rfs_raw_valid)
#define g_rfs_reductions (tesla_search_scratch.rfs_reductions)
#define g_rfs_researches (tesla_search_scratch.rfs_researches)
#define g_phase_aspiration_widened (tesla_search_scratch.phase_aspiration_widened)
#define g_phase_aspiration_retry (tesla_search_scratch.phase_aspiration_retry)
#define g_last_completed_depth (tesla_search_scratch.last_completed_depth)
#define g_last_root_score (tesla_search_scratch.last_root_score)
#define g_opening_candidates (tesla_search_scratch.opening_candidates)
#define g_opening_count (tesla_search_scratch.opening_count)
#define g_last_opening_candidate_count (tesla_search_scratch.last_opening_candidate_count)
#define g_last_opening_score_gap (tesla_search_scratch.last_opening_score_gap)
#define g_opening_scouts (tesla_search_scratch.opening_scouts)
#define g_opening_full_searches (tesla_search_scratch.opening_full_searches)
#define g_last_search_workers (tesla_search_scratch.last_search_workers)
#define g_last_worker_nodes (tesla_search_scratch.last_worker_nodes)
#define g_smp_context (tesla_search_scratch.smp_context)
#define g_smp_role (tesla_search_scratch.smp_role)
#define g_smp_minimum_iteration (tesla_search_scratch.smp_minimum_iteration)
#define g_killers (tesla_search_scratch.killers)
#define g_history (tesla_search_scratch.history)
#define g_counter (tesla_search_scratch.counter)
#define g_cont_hist (tesla_search_scratch.cont_hist)
#define g_capture_history (tesla_search_scratch.capture_history)
#define g_worker_game_history (tesla_search_scratch.worker_game_history)
#define g_path_hash (tesla_search_scratch.path_hash)
#define g_nodes (tesla_search_scratch.nodes)
#define g_search_calls (tesla_search_scratch.search_calls)
#define g_qnodes (tesla_search_scratch.qnodes)
#define g_eval_calls (tesla_search_scratch.eval_calls)
#define g_tt_eval_hits (tesla_search_scratch.tt_eval_hits)
#define g_start_time (tesla_search_scratch.start_time)
#define g_time_limit_ms (tesla_search_scratch.time_limit_ms)
#define g_node_limit (tesla_search_scratch.node_limit)
#define g_stop (tesla_search_scratch.stop)
#define g_root_best_move (tesla_search_scratch.root_best_move)
#define g_worker_pv (tesla_search_scratch.worker_pv)

// =============================== Search Parameters (76 SPSA) =================
struct SearchParams {
    double delta_gate = 0.8291084059975299;
    double delta_margin = 195.0814604460081;

    double rfp_gate = 0.8847559318838822;
    double rfp_max_depth = 8.278063932724303;
    double rfp_margin_per_depth = 66.9662332579268;

    double razor_gate = 0.85;
    double razor_max_depth = 3.4035012369912607;
    double razor_base_margin = 188.853025629598;
    double razor_margin_per_depth = 152.07249726693277;

    double nmp_gate = 1.0;
    double nmp_min_depth = 2.87471421458216;
    double nmp_r_base = 3.2005595184303277;
    double nmp_r_depth_div = 2.9863601057712503;

    double iir_gate = 1.0;
    double iir_min_depth = 3.5739598512808226;

    double fut_gate = 0.85;
    double fut_max_depth = 7.0856581759141495;
    double fut_margin_per_depth = 119.74961299997884;

    double lmp_gate = 0.9684564486654802;
    double lmp_max_depth = 11.912356886370258;
    double lmp_limit[9] = {
        0.47645777087284763,
        4.21841431780837,
        6.805682263912194,
        12.298422353190054,
        22.11112117566643,
        29.80640288469783,
        40.81029118578996,
        50.160072254281744,
        62.61022674858978
    };

    double see_prune_gate = 0.85;
    double see_prune_max_depth = 8.405475080546058;

    double qsee_gate = 0.8359159634838215;

    double lmr_gate = 1.0;
    double lmr_min_depth = 2.012636781227051;
    double lmr_min_move_pv = 3.15333283899209;
    double lmr_min_move_nonpv = 2.39903831720051;
    double lmr_base = 7.564207086484297;
    double lmr_move_threshold = 3.1131667951585698;
    double lmr_depth_threshold = 14.471080430193831;
    double lmr_pv_discount = 3.013016949303918;

    double singular_gate = 0.648904541849151;
    double singular_min_depth = 7.000902596227763;
    double singular_tt_depth_margin = 1.7295853284402363;
    double singular_margin = 52.179826863622196;
    double singular_reduction_div = 3.8706784069620683;
    double singular_extension_amount = 0.9960795063152977;

    double conthist_gate = 1.0;
    double conthist_weight = 1.1479618266645621;

    double history_malus_gate = 0.7778166929791708;
    double history_malus_scale = 1.0177767666252318;

    double correction_gate = 0.5835589319637806;
    double correction_max = 28.011063975191934;
    double correction_learn_depth_cap = 15.025387801897491;

    double aspiration_window = 21.028211079825283;

    double rfs_gate = 0.9010533183319344;

    double flow_order_weight = 2.223729042393702;
    double flow_order_sigma = 2.9549559568639774;
    double flow_prune_threshold = 1.3830687191423277;
    double piece_mult_knight_bishop = 1.1339389322101605;
    double piece_mult_rook_queen = 0.6985565384943163;
    double endgame_sigma_scale = 1.026991958734404;
};
using Params = SearchParams;

inline const char* const PARAM_NAMES[] = {
    "delta_gate", "delta_margin",
    "rfp_gate", "rfp_max_depth", "rfp_margin_per_depth",
    "razor_gate", "razor_max_depth", "razor_base_margin", "razor_margin_per_depth",
    "nmp_gate", "nmp_min_depth", "nmp_r_base", "nmp_r_depth_div",
    "iir_gate", "iir_min_depth",
    "fut_gate", "fut_max_depth", "fut_margin_per_depth",
    "lmp_gate", "lmp_max_depth",
    "lmp_limit_0", "lmp_limit_1", "lmp_limit_2", "lmp_limit_3", "lmp_limit_4",
    "lmp_limit_5", "lmp_limit_6", "lmp_limit_7", "lmp_limit_8",
    "see_prune_gate", "see_prune_max_depth",
    "qsee_gate",
    "lmr_gate", "lmr_min_depth", "lmr_min_move_pv", "lmr_min_move_nonpv",
    "lmr_base", "lmr_move_threshold", "lmr_depth_threshold", "lmr_pv_discount",
    "singular_gate", "singular_min_depth", "singular_tt_depth_margin", "singular_margin",
    "singular_reduction_div", "singular_extension_amount",
    "conthist_gate", "conthist_weight",
    "history_malus_gate", "history_malus_scale",
    "correction_gate", "correction_max", "correction_learn_depth_cap",
    "aspiration_window",
    "rfs_gate",
    "flow_order_weight", "flow_order_sigma",
    "flow_prune_threshold", "piece_mult_knight_bishop", "piece_mult_rook_queen", "endgame_sigma_scale",
};
inline constexpr int PARAM_COUNT = sizeof(PARAM_NAMES) / sizeof(PARAM_NAMES[0]);

alignas(16) inline int8_t lmr_table[64][64] = {};
alignas(16) inline int32_t lmr_table_1024[64][64] = {};

inline void init_search_tables(const SearchParams& p) {
    for (int d = 1; d < 64; ++d) {
        for (int m = 1; m < 64; ++m) {
            double r = (p.lmr_base / 10.0) + std::log(d) * std::log(m) / std::max(1.0, p.lmr_depth_threshold / 6.0);
            lmr_table[d][m] = (int8_t)std::clamp((int)std::lround(r), 0, 127);
            lmr_table_1024[d][m] = std::clamp((int)std::lround(r * 1024.0), 0, 127 * 1024);
        }
    }
}

// Compile discrete choices only when tuning parameters change.
struct SearchConfig {
    bool conthist_gate, delta_gate, qsee_gate, correction_gate, rfs_gate, rfp_gate, razor_gate, nmp_gate, iir_gate, singular_gate, fut_gate, lmp_gate, see_prune_gate, lmr_gate, history_malus_gate;
    int rfp_max_depth, razor_max_depth, nmp_min_depth, nmp_r_base, nmp_r_depth_div, iir_min_depth, singular_min_depth, singular_tt_depth_margin, singular_margin, singular_reduction_div, fut_max_depth, lmp_max_depth, see_prune_max_depth, lmr_min_depth, singular_extension_amount, lmr_base, lmr_move_threshold, lmr_depth_threshold, lmr_pv_discount, correction_max, correction_learn_depth_cap, aspiration_window, lmr_min_move_pv, lmr_min_move_nonpv;
    int lmp_limit[9]{};
    int delta_gap = 0;
    int rfp_gap[41]{}, razor_gap[41]{}, fut_gap[41]{};
    int history_malus_by_depth[core::MAX_PLY]{};
    int64_t conthist_q32 = 0;

    explicit SearchConfig(const SearchParams& p) { rebuild(p); }

    __attribute__((always_inline)) int continuation_bonus(int history) const {
        const int64_t scaled = conthist_q32 * history;
        const int64_t mask = scaled >> 63;
        const int64_t abs_s = (scaled ^ mask) - mask;
        const int32_t mag = static_cast<int32_t>((abs_s + (INT64_C(1) << 31)) >> 32);
        const int32_t m32 = static_cast<int32_t>(mask);
        return static_cast<int>((mag ^ m32) - m32);
    }

    void rebuild(const SearchParams& p) {
        init_search_tables(p);
        conthist_gate = p.conthist_gate > 0.5;
        delta_gate = p.delta_gate > 0.5;
        qsee_gate = p.qsee_gate > 0.5;
        correction_gate = p.correction_gate > 0.5;
        rfs_gate = p.rfs_gate > 0.5;
        rfp_gate = p.rfp_gate > 0.5;
        razor_gate = p.razor_gate > 0.5;
        nmp_gate = p.nmp_gate > 0.5;
        iir_gate = p.iir_gate > 0.5;
        singular_gate = p.singular_gate > 0.5;
        fut_gate = p.fut_gate > 0.5;
        lmp_gate = p.lmp_gate > 0.5;
        see_prune_gate = p.see_prune_gate > 0.5;
        lmr_gate = p.lmr_gate > 0.5;
        history_malus_gate = p.history_malus_gate > 0.5;

        rfp_max_depth = (int)std::lround(p.rfp_max_depth);
        razor_max_depth = (int)std::lround(p.razor_max_depth);
        nmp_min_depth = (int)std::lround(p.nmp_min_depth);
        nmp_r_base = (int)std::lround(p.nmp_r_base);
        nmp_r_depth_div = std::max(1, (int)std::lround(p.nmp_r_depth_div));
        iir_min_depth = (int)std::lround(p.iir_min_depth);
        singular_min_depth = (int)std::lround(p.singular_min_depth);
        singular_tt_depth_margin = (int)std::lround(p.singular_tt_depth_margin);
        singular_margin = (int)std::lround(p.singular_margin);
        singular_reduction_div = std::max(1, (int)std::lround(p.singular_reduction_div));
        fut_max_depth = (int)std::lround(p.fut_max_depth);
        lmp_max_depth = (int)std::lround(p.lmp_max_depth);
        see_prune_max_depth = (int)std::lround(p.see_prune_max_depth);
        lmr_min_depth = (int)std::lround(p.lmr_min_depth);
        singular_extension_amount = (int)std::lround(p.singular_extension_amount);
        lmr_base = (int)std::lround(p.lmr_base);
        lmr_move_threshold = (int)std::lround(p.lmr_move_threshold);
        lmr_depth_threshold = (int)std::lround(p.lmr_depth_threshold);
        lmr_pv_discount = (int)std::lround(p.lmr_pv_discount);
        correction_max = (int)std::lround(p.correction_max);
        correction_learn_depth_cap = (int)std::lround(p.correction_learn_depth_cap);
        aspiration_window = (int)std::lround(p.aspiration_window);
        lmr_min_move_pv = (int)std::lround(p.lmr_min_move_pv);
        lmr_min_move_nonpv = (int)std::lround(p.lmr_min_move_nonpv);
        for (int d = 0; d < 9; ++d) lmp_limit[d] = (int)std::lround(p.lmp_limit[d]);
        conthist_q32 = std::llround(p.conthist_weight * 4294967296.0);

        delta_gap = static_cast<int>(std::floor(p.delta_margin)) + 1;
        for (int d = 0; d <= 40; ++d) {
            rfp_gap[d] = static_cast<int>(std::ceil(p.rfp_margin_per_depth * d));
            fut_gap[d] = static_cast<int>(std::ceil(p.fut_margin_per_depth * d));
            razor_gap[d] = static_cast<int>(std::ceil(p.razor_base_margin + p.razor_margin_per_depth * d));
        }
        for (int d = 0; d < core::MAX_PLY; ++d)
            history_malus_by_depth[d] = static_cast<int>(d * d * p.history_malus_scale);
    }

    bool delta_prunes(int base, int alpha) const {
        return static_cast<int64_t>(alpha) - base >= delta_gap;
    }
    bool rfp_prunes(int score, int beta, int depth) const {
        assert(depth >= 0 && depth <= 40);
        return static_cast<int64_t>(score) - beta >= rfp_gap[depth];
    }
    bool razor_prunes(int score, int alpha, int depth) const {
        assert(depth >= 0 && depth <= 40);
        return static_cast<int64_t>(alpha) - score >= razor_gap[depth];
    }
    bool fut_prunes(int score, int alpha, int depth) const {
        assert(depth >= 0 && depth <= 40);
        return static_cast<int64_t>(alpha) - score >= fut_gap[depth];
    }
    int history_malus(int depth) const {
        return history_malus_by_depth[std::clamp(depth, 0, core::MAX_PLY - 1)];
    }
};

extern SearchParams P;
extern SearchConfig SC;

// =============================== KingSq & Phase Aspiration & Flow =============
struct KingSq { int sq[2]; };

namespace tesla_phase_aspiration {
struct Tables {
    static constexpr int MAX_SWING = 1000;
    int base = 1;
    std::array<uint16_t, MAX_SWING + 1> windows{};
    void rebuild(int requested) {
        base = std::clamp(requested, 1, 4096);
        for (int swing = 0; swing <= MAX_SWING; ++swing) {
            const double theta = std::atan2(double(swing), double(base));
            const double wave = std::sin(theta);
            windows[swing] = uint16_t(std::lround(base * (1 + 2 * wave * wave)));
        }
    }
    Tables() { rebuild(25); }
    int window(int previous_swing, int older_swing) const {
        const int latest = std::abs(std::clamp(previous_swing, -MAX_SWING, MAX_SWING));
        const int older = std::abs(std::clamp(older_swing, -MAX_SWING, MAX_SWING)) / 2;
        return windows[std::max(latest, older)];
    }
};
} // namespace tesla_phase_aspiration

namespace tesla_flow {
struct Geometry {
    uint8_t index[64][64] = {};
    constexpr Geometry() {
        for (int a = 0; a < 64; ++a) for (int b = 0; b < 64; ++b) {
            int x = a % 8 - b % 8, y = a / 8 - b / 8;
            x = x < 0 ? -x : x; y = y < 0 ? -y : y;
            index[a][b] = uint8_t(3 * (x > y ? x : y) + (x < y ? x : y));
        }
    }
};
inline constexpr Geometry geometry{};

struct Tables {
    bool enabled = false;
    bool prune_enabled = false;
    int prune_cutoff = 0;
    alignas(16) int16_t bonus[29] = {};
    alignas(16) uint8_t order[25][2][29] = {};
    alignas(16) uint16_t energy[25][29] = {};
    Tables() { rebuild(0, 2.5); }
    static int radius_index(int from, int to) {
        const int x = std::abs(from % 8 - to % 8), y = std::abs(from / 8 - to / 8);
        return 3 * std::max(x, y) + std::min(x, y);
    }
    void rebuild(double weight, double sigma, double minor = 1, double major = 1,
                 double endgame_scale = 1, double prune_threshold = 0) {
        weight = std::clamp(std::isfinite(weight) ? weight : 0.0, 0.0, 64.0);
        sigma = std::clamp(std::isfinite(sigma) ? sigma : 2.5, .75, 4.0);
        minor = std::clamp(std::isfinite(minor) ? minor : 1.2, 0.0, 2.0);
        major = std::clamp(std::isfinite(major) ? major : .7, 0.0, 2.0);
        endgame_scale = std::clamp(std::isfinite(endgame_scale) ? endgame_scale : 1.0, .5, 2.0);
        prune_threshold = std::clamp(std::isfinite(prune_threshold) ? prune_threshold : 0.0, 0.0, 64.0);
        prune_enabled = prune_threshold > 0;
        prune_cutoff = int(std::ceil(prune_threshold));
        enabled = false;
        constexpr double pi = 3.14159265358979323846;
        for (int k = 0; k <= 28; ++k) {
            const double radius = k / 4.0;
            const double cosine = std::cos(pi * radius / 14);
            bonus[k] = int16_t(std::lround(weight * cosine * cosine
                * std::exp(-radius * radius / (2 * sigma * sigma))));
        }
        for (int phase = 0; phase <= 24; ++phase) {
            const double s = std::sin((1 - phase / 24.0) * pi / 2);
            const double phase_sigma = sigma * (1 + (endgame_scale - 1) * s * s);
            for (int k = 0; k <= 28; ++k) {
                const double radius = k / 4.0, c = std::cos(pi * radius / 14);
                const double f = c * c * std::exp(-radius * radius / (2 * phase_sigma * phase_sigma));
                energy[phase][k] = uint16_t(std::lround(256 * f));
                order[phase][0][k] = uint8_t(std::lround(weight * minor * f));
                order[phase][1][k] = uint8_t(std::lround(weight * major * f));
                if (k >= 3 && (order[phase][0][k] || order[phase][1][k])) enabled = true;
            }
        }
    }
    int score(int from, int to) const { return bonus[geometry.index[from][to]]; }
    int score(int phase, int piece, int from, int to) const {
        if (piece < 2 || piece > 5) return 0;
        return order[std::clamp(phase, 0, 24)][piece >= 4][geometry.index[from][to]];
    }
    int flow_energy(int phase, int from, int to) const {
        return energy[std::clamp(phase, 0, 24)][geometry.index[from][to]];
    }
};
} // namespace tesla_flow

namespace tesla_opening {
inline int effective_margin(int ply, int requested) {
    requested = std::clamp(requested, 0, 40);
    if (ply < 0 || ply >= 16 || requested == 0) return 0;
    return std::max(1, requested * (20 - ply) / 20);
}
inline uint64_t mix(uint64_t value) {
    value += UINT64_C(0x9e3779b97f4a7c15);
    value = (value ^ (value >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    value = (value ^ (value >> 27)) * UINT64_C(0x94d049bb133111eb);
    return value ^ (value >> 31);
}
inline int select(const int* scores, int count, int depth, int ply, int margin,
                  uint64_t seed, uint64_t hash, int& pool_count) {
    pool_count = count > 0 ? 1 : 0;
    const int allowance = effective_margin(ply, margin);
    if (count < 2 || depth < 3 || !allowance || std::abs(scores[0]) > 200) return 0;
    while (pool_count < std::min(count, 4)
           && scores[0] - scores[pool_count] <= allowance) ++pool_count;
    unsigned total = 0;
    for (int i = 0; i < pool_count; ++i) total += allowance + 1 - (scores[0] - scores[i]);
    unsigned ticket = unsigned(mix(seed ^ hash ^ mix(uint64_t(ply))) % total);
    for (int i = 0; i < pool_count; ++i) {
        const unsigned weight = allowance + 1 - (scores[0] - scores[i]);
        if (ticket < weight) return i;
        ticket -= weight;
    }
    return 0;
}
} // namespace tesla_opening

extern tesla_flow::Tables g_flow_tables;
extern tesla_phase_aspiration::Tables g_phase_aspiration_tables;
extern bool g_phase_aspiration_enabled;
extern int g_eval_optimism;
extern int g_search_threads;
extern std::vector<TTCluster> g_tt;
extern TTCluster* g_tt_ptr;
extern size_t g_tt_slots;
extern std::atomic<int> g_contempt;
extern std::atomic<int> g_root_material;
extern std::atomic<bool> g_external_stop;
extern std::vector<uint64_t> g_game_history;
extern core::Move g_last_pv[core::MAX_PLY + 2];
extern int g_last_pv_len;

struct TeslaUciInfo {
    int depth = 0;
    int seldepth = 0;
    int multipv = 1;
    int score = 0;
    int bound = 0; // 0=exact, 1=lower, 2=upper
    long long nodes = 0;
    long long time_ms = 0;
    long long nps = 0;
    int hashfull = 0;
    int pv_len = 0;
    int pv_from[130]{};
    int pv_to[130]{};
    int pv_promo[130]{};
};
using TeslaUciInfoFn = void(*)(const TeslaUciInfo* info, void* user_data);

extern int g_search_multipv;
extern int g_last_seldepth;
extern std::vector<core::Move> g_searchmoves_filter;
extern std::atomic<bool> g_ponder_mode;
extern std::atomic<long long> g_live_time_limit_ms;
extern std::atomic<long long> g_live_soft_time_limit_ms;
extern std::atomic<long long> g_live_clock_origin_ns;
extern std::atomic<long long> g_last_tbhits;
extern std::vector<core::Move> g_tb_root_filter;
extern int g_syzygy_probe_depth;
extern int g_syzygy_probe_limit;
extern bool g_syzygy_50_move_rule;
extern TeslaUciInfoFn g_uci_info_cb;
extern void* g_uci_info_user;

void set_uci_info_callback_internal(TeslaUciInfoFn cb, void* user_data);
void set_search_multipv_internal(int multipv);
void set_searchmoves_filter(const core::Move* moves, int count);
void set_ponder_active(bool active);
void notify_ponderhit(long long new_time_limit_ms);
void set_search_time_bounds_internal(long long soft_ms, long long hard_ms);
void notify_ponderhit_bounds(long long soft_ms, long long hard_ms);
void set_syzygy_probe_depth_internal(int depth);
void set_syzygy_probe_limit_internal(int limit);
void set_syzygy_50_move_rule_internal(bool enabled);

// =============================== TT Function Prototypes ======================
void ensure_tt();
void clear_tt_table();
int set_tt_hash_mb(int mb);
void set_contempt_internal(int cp);
int get_contempt_internal();
void set_eval_optimism_internal(int scale);
int get_eval_optimism_internal();
void request_stop_search();
void reset_stop_search_flag();
void prefetch_tt_key(uint64_t key);
void prefetch_tt_key(uint64_t key, const core::TeslaSearchScratch& worker);
inline int score_to_tt(int score, int ply) {
    if (score >= core::TB_WIN_THRESHOLD) return score + ply;
    if (score <= -core::TB_WIN_THRESHOLD) return score - ply;
    return score;
}
inline int score_from_tt(int score, int ply) {
    if (score >= core::TB_WIN_THRESHOLD) return score - ply;
    if (score <= -core::TB_WIN_THRESHOLD) return score + ply;
    return score;
}
inline int16_t tt_pack_to_16(int tt_score) {
    if (tt_score >= core::MATE_THRESHOLD)
        return static_cast<int16_t>(std::min(32766, 32000 + (tt_score - core::MATE_THRESHOLD)));
    if (tt_score <= -core::MATE_THRESHOLD)
        return static_cast<int16_t>(std::max(-32766, -32000 + (tt_score + core::MATE_THRESHOLD)));
    if (tt_score >= core::TB_WIN_THRESHOLD)
        return static_cast<int16_t>(std::min(31999, 31744 + (tt_score - core::TB_WIN_THRESHOLD)));
    if (tt_score <= -core::TB_WIN_THRESHOLD)
        return static_cast<int16_t>(std::max(-31999, -31744 + (tt_score + core::TB_WIN_THRESHOLD)));
    return static_cast<int16_t>(std::clamp(tt_score, -31743, 31743));
}
inline int tt_unpack_from_16(int16_t packed) {
    const int v = static_cast<int>(packed);
    if (v >= 32000) return core::MATE_THRESHOLD + (v - 32000);
    if (v <= -32000) return -core::MATE_THRESHOLD + (v + 32000);
    if (v >= 31744) return core::TB_WIN_THRESHOLD + (v - 31744);
    if (v <= -31744) return -core::TB_WIN_THRESHOLD + (v + 31744);
    return v;
}
TTEntry* tt_probe(uint64_t key, TTEntry& snapshot, TeslaSearchScratch& worker = ::tesla_search_scratch);
void tt_store(uint64_t key, int depth, int score, uint8_t flag, core::Move best, int ply,
              int static_eval = TTEntry::NO_STATIC_EVAL,
              TeslaSearchScratch& worker = ::tesla_search_scratch, bool tt_pv = false);
int tt_hashfull_permille();

// =============================== Search Prototypes ============================
void sanitize_params(SearchParams& p);
void params_to_array(const SearchParams& p, double* out);
void array_to_params(const double* in, SearchParams& p);
void refresh_rfs_tables();
void reset_search_diagnostics();
void reset_ordering_tables();
void age_history(TeslaSearchScratch& worker = ::tesla_search_scratch);
void update_killer(int ply, const core::Move& m, TeslaSearchScratch& worker = ::tesla_search_scratch);
void update_history(bool white, const core::Move& m, int depth, TeslaSearchScratch& worker = ::tesla_search_scratch);
void apply_history_malus(bool white, const core::Move& m, int depth, TeslaSearchScratch& worker = ::tesla_search_scratch);
void update_counter(const core::Move& prev, const core::Move& m, TeslaSearchScratch& worker = ::tesla_search_scratch);
void update_cont_hist(const int board[64], const core::Move& prev_move, int cur_piece_type, int cur_to, int depth, TeslaSearchScratch& worker = ::tesla_search_scratch);
void update_quiet_histories(const int board[64], bool white, int ply, const core::Move& prev_move, const core::Move& m, int moved_type, int bonus, TeslaSearchScratch& worker = ::tesla_search_scratch, const core::TeslaThreats* threats = nullptr);
int correction_value(bool white, uint64_t pawn_hash, const TeslaSearchScratch& worker = ::tesla_search_scratch);
void update_correction(bool white, uint64_t pawn_hash, int error, int depth, int max_abs, int depth_cap, TeslaSearchScratch& worker = ::tesla_search_scratch);
bool is_repetition(uint64_t hash, int ply, int halfmove_clock, bool white_to_move, TeslaSearchScratch& worker = ::tesla_search_scratch);
int search_evaluate(const int board[64], bool white, core::TeslaPosition& state, const TTEntry* entry = nullptr, TeslaSearchScratch& worker = ::tesla_search_scratch);

int quiescence(int board[64], int alpha, int beta, int ply, bool white,
               uint64_t hash, int halfmove_clock, const KingSq& king_sq,
               int castling_rights, int ep_square,
               core::TeslaPosition& eval_state, TeslaSearchScratch& worker = ::tesla_search_scratch,
               int qply = 0);

int negamax(int board[64], int depth, int alpha, int beta, int ply, bool white,
            uint64_t hash, int halfmove_clock, const KingSq& king_sq,
            const core::Move& prev_move, bool allow_null, int castling_rights, int ep_square,
            core::TeslaPosition& eval_state, TeslaSearchScratch& worker = ::tesla_search_scratch,
            bool cutNode = false, core::Move excluded_move = core::NO_MOVE);

int search_root_single(int board[64], int max_depth, bool white, long long time_limit_ms,
                       long long node_limit, int castling_rights, int ep_square, int start_halfmove,
                       core::Move& out_best, int& out_score);

int search_root(int board[64], int depth, bool white, long long time_ms, long long nodes,
                int rights, int ep, int clock, core::Move& best, int& score);

int search_root_varied_single(int board[64], int max_depth, bool white, long long time_ms,
                              long long node_limit, int castling, int ep, int halfmove, int game_ply,
                              uint64_t seed, int margin_cp, core::Move& best, int& score);

int search_root_varied(int board[64], int depth, bool white, long long time_ms, long long nodes,
                       int rights, int ep, int clock, int game_ply, uint64_t seed, int margin,
                       core::Move& best, int& score);

void engine_clear_history();
void engine_clear_game_history_only();
void engine_push_board_history(const int board[64]);
void invalidate_evaluator_caches();
void engine_reset_params_to_default();
