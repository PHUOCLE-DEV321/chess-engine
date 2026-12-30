#include "search.h"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

// =============================== Static Data & Globals ========================
namespace core {
thread_local TeslaSearchScratch tesla_search_scratch;
} // namespace core

SearchParams P;
SearchConfig SC(P);

namespace core {

int MovePicker::quiet_score(const Move& m) const {
    if (m.promo) return m.promo == QUEEN ? 950000 : -900000 + m.promo;
    if (m == priority[0]) return 900001;
    if (m == priority[1]) return 900000;
    if (m == priority[2]) return 850000;
    int score = main_history[m.from][m.to];
    if (low_ply_history && ply >= 0 && ply < 4) {
        score += static_cast<int>(low_ply_history[m.from][m.to]);
    }
    const int type = std::abs(board[m.from]);
    if (threat_history && threats && threats->initialized) {
        const uint64_t tmask = threats->mask_for(type);
        const int from_th = static_cast<int>((tmask >> m.from) & 1ULL);
        const int to_th = static_cast<int>((tmask >> m.to) & 1ULL);
        score += static_cast<int>(threat_history[from_th][to_th][m.from][m.to]);
    }
    if (__builtin_expect((g_use_root_neural_policy || g_use_neural_policy) && ply == 0, 0)) {
        int idx = (m.from << 6) | m.to;
        const float* pol = g_use_root_neural_policy ? g_root_neural_policy : g_neural_policy;
        score += static_cast<int>(pol[idx] * (10.0f * static_cast<float>(g_lfnn_scale_pct)));
    } else if (__builtin_expect(g_root_future_valid && ply == 2, 0)) {
        score += g_root_our2_to_bonus[m.to] + g_root_our2_from_bonus[m.from];
    } else if (__builtin_expect(ply == 2 && g_root_heatmap_valid, 0)) {
        if (g_use_root_heatmap) score += g_root_dest_bonus[m.to];
        if (g_use_root_from_heatmap) score += g_root_from_bonus[m.from];
    } else if (__builtin_expect(g_root_opp_valid && (ply == 1 || ply == 3), 0)) {
        const int b = g_root_opp_to_bonus[m.to] + g_root_opp_from_bonus[m.from];
        score += (ply == 1) ? b : (b / 2);
    }
    if (SC.conthist_gate) {
        if (continuation1) score += SC.continuation_bonus(static_cast<int>(continuation1[type][m.to]));
        if (continuation2) score += SC.continuation_bonus(static_cast<int>(continuation2[type][m.to]));
        if (continuation3) score += SC.continuation_bonus(static_cast<int>(continuation3[type][m.to])) / 4;
        if (continuation4) score += SC.continuation_bonus(static_cast<int>(continuation4[type][m.to])) / 2;
        if (continuation6) score += SC.continuation_bonus(static_cast<int>(continuation6[type][m.to])) / 8;
    }
    return std::clamp(score, -849999, 849999);
}

void MovePicker::load_quiets() {
    if (threats) threats->ensure(white, position);
    Move* quiets = quiet_temp;
    const int n = generate_quiet_moves_with_rays(board, white, quiets, king, rights, ep, rays, position);
    const int base = size;
    const bool has_lph = (low_ply_history != nullptr && ply >= 0 && ply < 4);
    const bool has_th = (threat_history != nullptr && threats != nullptr && threats->initialized);
    const bool has_root_pol = ((g_use_root_neural_policy || g_use_neural_policy) && ply == 0);
    const bool has_root_fut = (g_root_future_valid && ply == 2);
    const bool has_root_opp = (g_root_opp_valid && (ply == 1 || ply == 3));
    const bool has_root_hot = (!has_root_fut && g_use_root_heatmap && g_root_heatmap_valid && ply == 2);
    const bool has_root_from = (!has_root_fut && g_use_root_from_heatmap && g_root_heatmap_valid && ply == 2);
    const int* fut_from_tbl = has_root_fut ? g_root_our2_from_bonus : (has_root_opp ? g_root_opp_from_bonus : nullptr);
    const int* fut_to_tbl = has_root_fut ? g_root_our2_to_bonus : (has_root_opp ? g_root_opp_to_bonus : nullptr);
    const int fut_shift = (has_root_opp && ply == 3) ? 1 : 0;
    const float* root_pol = has_root_pol ? (g_use_root_neural_policy ? g_root_neural_policy : g_neural_policy) : nullptr;
    const float root_pol_scale = has_root_pol ? (10.0f * static_cast<float>(g_lfnn_scale_pct)) : 0.0f;
    const bool has_ch = SC.conthist_gate;

    int cur_from = -1;
    uint64_t cur_tmask = 0;
    int root_from_b = 0;
    const int* mh_from = nullptr;
    const int16_t* lph_from = nullptr;
    const int16_t* th_from0 = nullptr;
    const int16_t* th_from1 = nullptr;
    const int16_t* c1 = nullptr;
    const int16_t* c2 = nullptr;
    const int16_t* c3 = nullptr;
    const int16_t* c4 = nullptr;
    const int16_t* c6 = nullptr;

    for (int i = 0; i < n; ++i) {
        const Move& m = quiets[i];
        if (tt_returned && m == tt_value) continue;
        if (__builtin_expect(m == priority[0] || m == priority[1] || m == priority[2], 0)) {
            bool duplicate = false;
            for (int j = 0; j < picked; ++j) if (m == moves[j]) { duplicate = true; break; }
            if (duplicate) continue;
            moves[size] = m;
            slots[size] = EXACT;
            moves[size].score = quiet_score(m);
            ++size;
            continue;
        }
        if (m.from != cur_from) {
            cur_from = m.from;
            const int type = std::abs(board[cur_from]);
            mh_from = main_history[cur_from];
            if (has_lph) lph_from = low_ply_history[cur_from];
            if (has_root_from) root_from_b = g_root_from_bonus[cur_from];
            if (has_th) {
                cur_tmask = threats->mask_for(type);
                const int from_th = static_cast<int>((cur_tmask >> cur_from) & 1ULL);
                th_from0 = threat_history[from_th][0][cur_from];
                th_from1 = threat_history[from_th][1][cur_from];
            }
            if (has_ch) {
                c1 = continuation1 ? continuation1[type] : nullptr;
                c2 = continuation2 ? continuation2[type] : nullptr;
                c3 = continuation3 ? continuation3[type] : nullptr;
                c4 = continuation4 ? continuation4[type] : nullptr;
                c6 = continuation6 ? continuation6[type] : nullptr;
            }
        }
        const int to = m.to;
        int score = mh_from[to];
        if (has_lph) score += static_cast<int>(lph_from[to]);
        if (has_th) {
            const int to_th = static_cast<int>((cur_tmask >> to) & 1ULL);
            score += static_cast<int>(to_th ? th_from1[to] : th_from0[to]);
        }
        if (__builtin_expect(has_root_pol, 0)) {
            score += static_cast<int>(root_pol[(cur_from << 6) | to] * root_pol_scale);
        } else if (__builtin_expect(has_root_fut || has_root_opp, 0)) {
            score += (fut_to_tbl[to] + fut_from_tbl[cur_from]) >> fut_shift;
        } else {
            if (__builtin_expect(has_root_hot, 0)) score += g_root_dest_bonus[to];
            if (__builtin_expect(has_root_from, 0)) score += root_from_b;
        }
        if (has_ch) {
            if (c1) score += SC.continuation_bonus(static_cast<int>(c1[to]));
            if (c2) score += SC.continuation_bonus(static_cast<int>(c2[to]));
            if (c3) score += SC.continuation_bonus(static_cast<int>(c3[to])) / 4;
            if (c4) score += SC.continuation_bonus(static_cast<int>(c4[to])) / 2;
            if (c6) score += SC.continuation_bonus(static_cast<int>(c6[to])) / 8;
        }
        moves[size] = m;
        slots[size] = EXACT;
        moves[size].score = std::clamp(score, -849999, 849999);
        ++size;
    }
    const int added = size - base;
    if (__builtin_expect(added >= 2 && ply >= 1 && ply <= g_lfnn_max_ply && search_depth >= g_lfnn_min_depth
                         && g_lfnn_search_enabled && g_lfnn_scale_pct > 0 && lfnn_is_loaded(), 0)) {
        alignas(64) float h2[128];
        if (lfnn_compute_h2(board, white ? 1 : 0, rights, h2)) {
            float raw[MAX_MOVES];
            float sum = 0.0f;
            const int move_mask = (lfnn_is_stm() && !white) ? ((56 << 6) | 56) : 0;
            for (int i = 0; i < added; ++i) {
                const int idx = ((moves[base + i].from << 6) | moves[base + i].to) ^ move_mask;
                const float v = lfnn_score_move(idx, h2);
                raw[i] = v;
                sum += v;
            }
            const float mean = sum / static_cast<float>(added);
            const float scale = (10.0f * static_cast<float>(g_lfnn_scale_pct)) / static_cast<float>(ply + 1);
            for (int i = 0; i < added; ++i) {
                moves[base + i].score += static_cast<int>((raw[i] - mean) * scale);
            }
        }
    }
}

MovePicker::MovePicker(int b[64], bool w, Move* storage, int k, int cr, int e,
    const KingRayInfo& r, const TeslaPositionBase& pos, const Move& hash_move,
    int p, const Move& previous, bool use_flow, bool only_tactical,
    int tactical_count, int sensing,
    TeslaSearchScratch& worker, bool skip_bad_captures, int qsearch_delta_max,
    TeslaThreats* threat_state, bool include_qchecks, int d)
    : board(b), position(pos), rays(r), moves(storage), tt(hash_move), prev(previous),
      white(w), checked(r.valid ? r.in_check() : is_square_attacked(b, k, !w)),
      flow(use_flow), tactical_only(only_tactical), skip_bad_tactical(skip_bad_captures),
      include_quiet_checks(include_qchecks),
      king(k), rights(cr), ep(e), ply(p), phase(std::min(pos.raw_phase, TESLA_MAX_PHASE)),
      q_delta_max(qsearch_delta_max), search_depth(d), supplied_tactical(tactical_count) {
    (void)sensing;
    quiet_temp = worker.move_storage().temporary;
    main_history = worker.history[w ? 0 : 1];
    capture_hist = worker.capture_history;
    low_ply_history = (p >= 0 && p < 4) ? worker.low_ply_history[p] : nullptr;
    threat_history = worker.threat_hist[w ? 0 : 1];
    threats = threat_state;
    if (!is_null(previous)) {
        const int type = std::abs(board[previous.to]);
        if (type > 0 && type <= KING) continuation1 = worker.cont_hist[type][previous.to];
    }
    const struct { int offset; const int16_t (**dst)[64]; } cont_offsets[] = {
        {2, &continuation2}, {3, &continuation3}, {4, &continuation4}, {6, &continuation6}
    };
    for (const auto& c : cont_offsets) {
        if (p >= c.offset) {
            const uint8_t pt = worker.ply_moved_type[p - c.offset];
            if (pt > 0 && pt <= KING) *c.dst = worker.cont_hist[pt][worker.ply_to[p - c.offset]];
        }
    }
    priority[0] = worker.killers[p][0];
    priority[1] = worker.killers[p][1];
    priority[2] = is_null(previous) ? NO_MOVE : worker.counter[previous.from][previous.to];
}

} // namespace core

tesla_flow::Tables g_flow_tables;
tesla_phase_aspiration::Tables g_phase_aspiration_tables;
bool g_phase_aspiration_enabled = true;
int g_eval_optimism = 0;
int g_search_threads = 1;

std::vector<TTCluster> g_tt;
TTCluster* g_tt_ptr = nullptr;
size_t g_tt_slots = TT_SIZE;
uint8_t g_tt_generation = 0;
std::atomic<int> g_contempt{0};
std::atomic<int> g_root_material{78};

void set_contempt_internal(int cp) {
    g_contempt.store(std::clamp(cp, -200, 200), std::memory_order_relaxed);
}

int get_contempt_internal() {
    return g_contempt.load(std::memory_order_relaxed);
}

void set_eval_optimism_internal(int scale) {
    g_eval_optimism = std::clamp(scale, 0, 200);
}

int get_eval_optimism_internal() {
    return g_eval_optimism;
}

static inline size_t tt_cluster_index(uint64_t key, size_t num_clusters) {
#if defined(__SIZEOF_INT128__)
    return static_cast<size_t>((static_cast<unsigned __int128>(key) * num_clusters) >> 64);
#elif defined(_MSC_VER) && defined(_M_X64)
    return static_cast<size_t>(__umulh(key, static_cast<uint64_t>(num_clusters)));
#else
    return static_cast<size_t>(key % num_clusters);
#endif
}
std::atomic<bool> g_external_stop{false};
std::vector<uint64_t> g_game_history;
core::Move g_last_pv[core::MAX_PLY + 2];
int g_last_pv_len = 0;
int g_search_multipv = 1;
int g_last_seldepth = 0;
std::vector<core::Move> g_searchmoves_filter;
std::vector<core::Move> g_tb_root_filter;
std::atomic<int> g_root_tb_clean_moves{0};
std::atomic<int> g_root_piece_count{32};
std::atomic<bool> g_ponder_mode{false};
std::atomic<long long> g_live_time_limit_ms{-1};
std::atomic<long long> g_live_soft_time_limit_ms{-1};
std::atomic<long long> g_live_clock_origin_ns{0};
std::atomic<long long> g_last_tbhits{0};
int g_syzygy_probe_depth = 1;
int g_syzygy_probe_limit = 7;
bool g_syzygy_50_move_rule = true;
TeslaUciInfoFn g_uci_info_cb = nullptr;
void* g_uci_info_user = nullptr;

static constexpr size_t CORR_TABLE_SIZE = 1 << 14;

static constexpr double DEFAULT_SEARCH_VALUES[] = {
    0.82910840599752988, 179.60440361331291, 0.88475593188388224, 8.0, 75.0,
    0.85, 3.0, 180.0, 160.0, 1.0,
    3.0, 3.0, 3.0, 1.0, 4.0,
    0.85, 7.0, 120.0, 0.9684564486654802, 12.418886781736591,
    0.47645777087284763, 2.8292597222959617, 6.4671540081251235, 11.362709811586534, 21.569259739132701,
    29.651592565814529, 38.724806255557098, 50.160072254281744, 62.610226748589781, 0.85,
    8.0, 0.83591596348382147, 1.0, 2.0, 3.0,
    2.0, 7.5, 3.3681331302232049, 12.6, 2.9522163190716531,
    0.64890454184915103,
    7.0, 1.7292156247773194, 53.788586556026544, 3.9259506959098043, 0.99607950631529774,
    1.0, 1.2, 0.77781669297917078, 1.0488470758302595, 0.58355893196378061,
    31.504634105497544, 15.317545284698488, 23.765188278418009, 0.90105331833193436,
    2.0934188067739274, 2.9047093303860749, 1.4577766292689545, 1.181960713085062, 0.75382477592075192,
    1.0074108297883269
};

// =============================== Fast Core Affinity & Diagnostic Helpers ======
static inline bool tesla_prefer_fast_cores(int desired_threads) {
#if defined(_WIN32)
    using Query = BOOL(WINAPI*)(PSYSTEM_CPU_SET_INFORMATION, ULONG, PULONG, HANDLE, ULONG);
    using Select = BOOL(WINAPI*)(HANDLE, const ULONG*, ULONG);
    struct FastCoreCache {
        Select select = nullptr;
        std::vector<ULONG> ids;
        bool valid = false;
    };
    static FastCoreCache cache = []() {
        FastCoreCache res;
        const auto kernel = GetModuleHandleW(L"kernel32.dll");
        const auto query = reinterpret_cast<Query>(GetProcAddress(kernel, "GetSystemCpuSetInformation"));
        res.select = reinterpret_cast<Select>(GetProcAddress(kernel, "SetThreadSelectedCpuSets"));
        if (!query || !res.select) return res;
        ULONG bytes = 0; query(nullptr, 0, &bytes, GetCurrentProcess(), 0);
        if (!bytes) return res;
        std::vector<unsigned char> buffer(bytes);
        if (!query(reinterpret_cast<PSYSTEM_CPU_SET_INFORMATION>(buffer.data()), bytes, &bytes, GetCurrentProcess(), 0)) return res;
        DWORD_PTR allowed = 0, system = 0;
        if (!GetProcessAffinityMask(GetCurrentProcess(), &allowed, &system)) return res;
        int highest = -1;
        for (size_t offset = 0; offset < bytes;) {
            const auto* info = reinterpret_cast<const SYSTEM_CPU_SET_INFORMATION*>(buffer.data() + offset);
            if (info->Size < 8 || info->Size > bytes - offset) break;
            if (info->Type == CpuSetInformation) {
                const auto& c = info->CpuSet;
                const bool available = !(c.Allocated && !c.AllocatedToTargetProcess)
                    && (c.Group != 0 || (c.LogicalProcessorIndex < sizeof(DWORD_PTR) * 8 && (allowed & (DWORD_PTR(1) << c.LogicalProcessorIndex))));
                if (available) {
                    if (c.EfficiencyClass > highest) { highest = c.EfficiencyClass; res.ids.clear(); }
                    if (c.EfficiencyClass == highest) res.ids.push_back(c.Id);
                }
            }
            offset += info->Size;
        }
        res.valid = !res.ids.empty();
        return res;
    }();
    return cache.valid && size_t(desired_threads) <= cache.ids.size()
        && cache.select(GetCurrentThread(), cache.ids.data(), ULONG(cache.ids.size()));
#else
    return false;
#endif
}

static std::atomic<uint64_t> g_ordering_epoch{1};

struct TeslaWorkerTotals {
    long long nodes = 0, calls = 0, qnodes = 0, evals = 0, tt_evals = 0, cache_hits = 0, cache_misses = 0;
    long long flow = 0, reductions = 0, researches = 0;
    long long aspiration_widened = 0, aspiration_retry = 0;
    long long tb_hits = 0;
    core::Move best = core::NO_MOVE;
    int depth = 0, score = 0;
    core::Move pv[core::MAX_PLY + 2]{};
    int pv_len = 0;
};

inline TeslaWorkerTotals tesla_worker_totals() {
    TeslaWorkerTotals t;
    t.nodes = g_nodes; t.calls = g_search_calls; t.qnodes = g_qnodes; t.evals = g_eval_calls;
    t.tt_evals = g_tt_eval_hits; t.cache_hits = core::tesla_eval_cache().hits;
    t.cache_misses = core::tesla_eval_cache().misses; t.flow = g_flow_prunes;
    t.reductions = g_rfs_reductions; t.researches = g_rfs_researches;
    t.aspiration_widened = g_phase_aspiration_widened; t.aspiration_retry = g_phase_aspiration_retry;
    t.tb_hits = tesla_search_scratch.tb_hits;
    return t;
}

// =============================== Parameters & SPSA Helpers ====================
void sanitize_params(SearchParams& p) {
    auto c = [](double v, double lo, double hi) { return std::max(lo, std::min(hi, v)); };
    p.delta_gate = c(p.delta_gate, 0, 1);
    p.delta_margin = c(p.delta_margin, 0, 2000);
    p.rfp_gate = c(p.rfp_gate, 0, 1);
    p.rfp_max_depth = c(p.rfp_max_depth, 0, 40);
    p.rfp_margin_per_depth = c(p.rfp_margin_per_depth, 0, 1000);
    p.razor_gate = c(p.razor_gate, 0, 1);
    p.razor_max_depth = c(p.razor_max_depth, 0, 40);
    p.razor_base_margin = c(p.razor_base_margin, 0, 2000);
    p.razor_margin_per_depth = c(p.razor_margin_per_depth, 0, 1000);
    p.nmp_gate = c(p.nmp_gate, 0, 1);
    p.nmp_min_depth = c(p.nmp_min_depth, 0, 40);
    p.nmp_r_base = c(p.nmp_r_base, 0, 20);
    p.nmp_r_depth_div = c(p.nmp_r_depth_div, 1, 40);
    p.iir_gate = c(p.iir_gate, 0, 1);
    p.iir_min_depth = c(p.iir_min_depth, 0, 40);
    p.fut_gate = c(p.fut_gate, 0, 1);
    p.fut_max_depth = c(p.fut_max_depth, 0, 40);
    p.fut_margin_per_depth = c(p.fut_margin_per_depth, 0, 1000);
    p.lmp_gate = c(p.lmp_gate, 0, 1);
    p.lmp_max_depth = c(p.lmp_max_depth, 0, 40);
    for (int k = 0; k < 9; ++k) p.lmp_limit[k] = c(p.lmp_limit[k], 0, 500);
    p.see_prune_gate = c(p.see_prune_gate, 0, 1);
    p.see_prune_max_depth = c(p.see_prune_max_depth, 0, 40);
    p.qsee_gate = c(p.qsee_gate, 0, 1);
    p.lmr_gate = c(p.lmr_gate, 0, 1);
    p.lmr_min_depth = c(p.lmr_min_depth, 0, 40);
    p.lmr_min_move_pv = c(p.lmr_min_move_pv, 0, 200);
    p.lmr_min_move_nonpv = c(p.lmr_min_move_nonpv, 0, 200);
    p.lmr_base = c(p.lmr_base, 0, 20);
    p.lmr_move_threshold = c(p.lmr_move_threshold, 1, 64);
    p.lmr_depth_threshold = c(p.lmr_depth_threshold, 1, 64);
    p.lmr_pv_discount = c(p.lmr_pv_discount, 0, 10);
    p.singular_gate = c(p.singular_gate, 0, 1);
    p.singular_min_depth = c(p.singular_min_depth, 0, 40);
    p.singular_tt_depth_margin = c(p.singular_tt_depth_margin, 0, 20);
    p.singular_margin = c(p.singular_margin, 0, 2000);
    p.singular_reduction_div = c(p.singular_reduction_div, 1, 20);
    p.singular_extension_amount = c(p.singular_extension_amount, 0, 5);
    p.conthist_gate = c(p.conthist_gate, 0, 1);
    p.conthist_weight = c(p.conthist_weight, 0, 10);
    p.history_malus_gate = c(p.history_malus_gate, 0, 1);
    p.history_malus_scale = c(p.history_malus_scale, 0, 10);
    p.correction_gate = c(p.correction_gate, 0, 1);
    p.correction_max = c(p.correction_max, 0, 256);
    p.correction_learn_depth_cap = c(p.correction_learn_depth_cap, 1, 40);
    p.aspiration_window = c(p.aspiration_window, 1, 500);
    p.rfs_gate = c(p.rfs_gate, 0, 1);
    p.flow_order_weight = std::isfinite(p.flow_order_weight) ? c(p.flow_order_weight, 0, 64) : 0;
    p.flow_order_sigma = std::isfinite(p.flow_order_sigma) ? c(p.flow_order_sigma, .75, 4) : 2.5;
    p.flow_prune_threshold = std::isfinite(p.flow_prune_threshold) ? c(p.flow_prune_threshold, 0, 64) : 0;
    p.piece_mult_knight_bishop = std::isfinite(p.piece_mult_knight_bishop) ? c(p.piece_mult_knight_bishop, 0, 2) : 1.2;
    p.piece_mult_rook_queen = std::isfinite(p.piece_mult_rook_queen) ? c(p.piece_mult_rook_queen, 0, 2) : .7;
    p.endgame_sigma_scale = std::isfinite(p.endgame_sigma_scale) ? c(p.endgame_sigma_scale, .5, 2) : 1;
}

void params_to_array(const SearchParams& p, double* out) {
    int i = 0;
    out[i++] = p.delta_gate; out[i++] = p.delta_margin;
    out[i++] = p.rfp_gate; out[i++] = p.rfp_max_depth; out[i++] = p.rfp_margin_per_depth;
    out[i++] = p.razor_gate; out[i++] = p.razor_max_depth; out[i++] = p.razor_base_margin; out[i++] = p.razor_margin_per_depth;
    out[i++] = p.nmp_gate; out[i++] = p.nmp_min_depth; out[i++] = p.nmp_r_base; out[i++] = p.nmp_r_depth_div;
    out[i++] = p.iir_gate; out[i++] = p.iir_min_depth;
    out[i++] = p.fut_gate; out[i++] = p.fut_max_depth; out[i++] = p.fut_margin_per_depth;
    out[i++] = p.lmp_gate; out[i++] = p.lmp_max_depth;
    for (int k = 0; k < 9; ++k) out[i++] = p.lmp_limit[k];
    out[i++] = p.see_prune_gate; out[i++] = p.see_prune_max_depth;
    out[i++] = p.qsee_gate;
    out[i++] = p.lmr_gate; out[i++] = p.lmr_min_depth; out[i++] = p.lmr_min_move_pv; out[i++] = p.lmr_min_move_nonpv;
    out[i++] = p.lmr_base; out[i++] = p.lmr_move_threshold; out[i++] = p.lmr_depth_threshold; out[i++] = p.lmr_pv_discount;
    out[i++] = p.singular_gate; out[i++] = p.singular_min_depth; out[i++] = p.singular_tt_depth_margin;
    out[i++] = p.singular_margin; out[i++] = p.singular_reduction_div; out[i++] = p.singular_extension_amount;
    out[i++] = p.conthist_gate; out[i++] = p.conthist_weight;
    out[i++] = p.history_malus_gate; out[i++] = p.history_malus_scale;
    out[i++] = p.correction_gate; out[i++] = p.correction_max; out[i++] = p.correction_learn_depth_cap;
    out[i++] = p.aspiration_window;
    out[i++] = p.rfs_gate;
    out[i++] = p.flow_order_weight; out[i++] = p.flow_order_sigma;
    out[i++] = p.flow_prune_threshold; out[i++] = p.piece_mult_knight_bishop;
    out[i++] = p.piece_mult_rook_queen; out[i++] = p.endgame_sigma_scale;
    assert(i == PARAM_COUNT);
}

void array_to_params(const double* in, SearchParams& p) {
    int i = 0;
    p.delta_gate = in[i++]; p.delta_margin = in[i++];
    p.rfp_gate = in[i++]; p.rfp_max_depth = in[i++]; p.rfp_margin_per_depth = in[i++];
    p.razor_gate = in[i++]; p.razor_max_depth = in[i++]; p.razor_base_margin = in[i++]; p.razor_margin_per_depth = in[i++];
    p.nmp_gate = in[i++]; p.nmp_min_depth = in[i++]; p.nmp_r_base = in[i++]; p.nmp_r_depth_div = in[i++];
    p.iir_gate = in[i++]; p.iir_min_depth = in[i++];
    p.fut_gate = in[i++]; p.fut_max_depth = in[i++]; p.fut_margin_per_depth = in[i++];
    p.lmp_gate = in[i++]; p.lmp_max_depth = in[i++];
    for (int k = 0; k < 9; ++k) p.lmp_limit[k] = in[i++];
    p.see_prune_gate = in[i++]; p.see_prune_max_depth = in[i++];
    p.qsee_gate = in[i++];
    p.lmr_gate = in[i++]; p.lmr_min_depth = in[i++]; p.lmr_min_move_pv = in[i++]; p.lmr_min_move_nonpv = in[i++];
    p.lmr_base = in[i++]; p.lmr_move_threshold = in[i++]; p.lmr_depth_threshold = in[i++]; p.lmr_pv_discount = in[i++];
    p.singular_gate = in[i++]; p.singular_min_depth = in[i++]; p.singular_tt_depth_margin = in[i++];
    p.singular_margin = in[i++]; p.singular_reduction_div = in[i++]; p.singular_extension_amount = in[i++];
    p.conthist_gate = in[i++]; p.conthist_weight = in[i++];
    p.history_malus_gate = in[i++]; p.history_malus_scale = in[i++];
    p.correction_gate = in[i++]; p.correction_max = in[i++]; p.correction_learn_depth_cap = in[i++];
    p.aspiration_window = in[i++];
    p.rfs_gate = in[i++];
    p.flow_order_weight = in[i++]; p.flow_order_sigma = in[i++];
    p.flow_prune_threshold = in[i++]; p.piece_mult_knight_bishop = in[i++];
    p.piece_mult_rook_queen = in[i++]; p.endgame_sigma_scale = in[i++];
    assert(i == PARAM_COUNT);
    sanitize_params(p);
}

void refresh_rfs_tables() {
    g_phase_aspiration_tables.rebuild(std::max(1, (int)std::lround(P.aspiration_window)));
}

void reset_search_diagnostics() {
    tesla_search_scratch.g_move_storage = &core::tesla_move_storage();
    tesla_search_scratch.g_eval_cache = &core::tesla_eval_cache();
    core::tesla_eval_cache().hits = core::tesla_eval_cache().misses = 0;
    g_last_search_workers = 1;
    std::fill(std::begin(g_last_worker_nodes), std::end(g_last_worker_nodes), 0);
    g_rfs_iteration = 1;
    g_rfs_reductions = g_rfs_researches = 0;
    g_phase_aspiration_widened = g_phase_aspiration_retry = 0;
    g_flow_prunes = 0;
    g_last_completed_depth = g_last_root_score = 0;
    g_opening_count = g_last_opening_candidate_count = g_last_opening_score_gap = 0;
    g_opening_scouts = g_opening_full_searches = 0;
    std::fill(std::begin(g_rfs_raw_valid), std::end(g_rfs_raw_valid), false);
    std::memset(tesla_search_scratch.ply_moved_type, 0, sizeof(tesla_search_scratch.ply_moved_type));
    std::memset(tesla_search_scratch.ply_to, 0, sizeof(tesla_search_scratch.ply_to));
    std::memset(tesla_search_scratch.cutoff_count, 0, sizeof(tesla_search_scratch.cutoff_count));
    std::memset(tesla_search_scratch.ply_move_count, 0, sizeof(tesla_search_scratch.ply_move_count));
    std::memset(tesla_search_scratch.ply_reduction, 0, sizeof(tesla_search_scratch.ply_reduction));
    std::memset(tesla_search_scratch.double_extensions, 0, sizeof(tesla_search_scratch.double_extensions));
    tesla_search_scratch.nmp_min_ply = 0;
    tesla_search_scratch.nmp_side = 0;
    std::memset(tesla_search_scratch.laterality, 0, sizeof(tesla_search_scratch.laterality));
    std::memset(tesla_search_scratch.root_move_nodes, 0, sizeof(tesla_search_scratch.root_move_nodes));
    tesla_search_scratch.tb_hits = 0;
    g_worker_pv.clear();
    g_last_pv_len = 0;
}

void reset_ordering_tables() {
    for (int p = 0; p < core::MAX_PLY; ++p) { g_killers[p][0] = core::NO_MOVE; g_killers[p][1] = core::NO_MOVE; }
    std::memset(g_history, 0, sizeof(g_history));
    for (int i = 0; i < 64; ++i) for (int j = 0; j < 64; ++j) g_counter[i][j] = core::NO_MOVE;
    std::memset(g_cont_hist, 0, sizeof(g_cont_hist));
    std::memset(g_capture_history, 0, sizeof(g_capture_history));
    std::memset(tesla_search_scratch.threat_hist, 0, sizeof(tesla_search_scratch.threat_hist));
    std::memset(tesla_search_scratch.low_ply_history, 0, sizeof(tesla_search_scratch.low_ply_history));
    tesla_search_scratch.ordering_epoch = g_ordering_epoch.load(std::memory_order_acquire);
}

static constexpr int HIST_MAX = 16384;

static inline int stat_bonus(int depth) {
    return depth > 0 ? std::min(300 * depth - 250, 2100) : 50;
}

static inline void add_hist_gravity(int& entry, int delta, int max_val = HIST_MAX) {
    const int d = std::clamp(delta, -max_val, max_val);
    entry += d - (entry * std::abs(d)) / max_val;
}

static inline void add_hist_gravity_i16(int16_t& entry, int delta, int max_val = HIST_MAX) {
    const int d = std::clamp(delta, -max_val, max_val);
    int cur = static_cast<int>(entry);
    cur += d - (cur * std::abs(d)) / max_val;
    entry = static_cast<int16_t>(std::clamp(cur, -max_val, max_val));
}

void age_history(TeslaSearchScratch& worker) {
    for (int s = 0; s < 2; ++s)
        for (int i = 0; i < 64; ++i)
            for (int j = 0; j < 64; ++j)
                worker.history[s][i][j] /= 2;
    for (int a = 0; a < 7; ++a)
        for (int b = 0; b < 64; ++b)
            for (int cc = 0; cc < 7; ++cc)
                for (int d = 0; d < 64; ++d)
                    worker.cont_hist[a][b][cc][d] = static_cast<int16_t>(worker.cont_hist[a][b][cc][d] / 2);
    for (int p = 0; p < 7; ++p)
        for (int sq = 0; sq < 64; ++sq)
            for (int v = 0; v < 7; ++v)
                worker.capture_history[p][sq][v] /= 2;
    for (int s = 0; s < 2; ++s)
        for (int f = 0; f < 2; ++f)
            for (int t = 0; t < 2; ++t)
                for (int i = 0; i < 64; ++i)
                    for (int j = 0; j < 64; ++j)
                        worker.threat_hist[s][f][t][i][j] = static_cast<int16_t>(worker.threat_hist[s][f][t][i][j] / 2);
    for (int p = 0; p < 4; ++p)
        for (int i = 0; i < 64; ++i)
            for (int j = 0; j < 64; ++j)
                worker.low_ply_history[p][i][j] = static_cast<int16_t>(worker.low_ply_history[p][i][j] / 4);
}

void update_killer(int ply, const core::Move& m, TeslaSearchScratch& worker) {
    if (ply < 0 || ply >= core::MAX_PLY) return;
    if (worker.killers[ply][0] == m) return;
    worker.killers[ply][1] = worker.killers[ply][0];
    worker.killers[ply][0] = m;
}

void update_history(bool white, const core::Move& m, int depth, TeslaSearchScratch& worker) {
    add_hist_gravity(worker.history[white ? 0 : 1][m.from][m.to], stat_bonus(depth));
}

void apply_history_malus(bool white, const core::Move& m, int depth, TeslaSearchScratch& worker) {
    add_hist_gravity(worker.history[white ? 0 : 1][m.from][m.to], -stat_bonus(depth));
}

void update_capture_history(int moved, int to, int victim, int depth, TeslaSearchScratch& worker) {
    if (moved < 1 || moved > 6 || to < 0 || to >= 64 || victim < 1 || victim > 6) return;
    int& h = worker.capture_history[moved][to][victim];
    int bonus = std::min(depth * depth * 8, 16384);
    h += bonus - (h * std::abs(bonus)) / 16384;
}

void apply_capture_history_malus(int moved, int to, int victim, int depth, TeslaSearchScratch& worker) {
    if (moved < 1 || moved > 6 || to < 0 || to >= 64 || victim < 1 || victim > 6) return;
    int& h = worker.capture_history[moved][to][victim];
    int malus = std::min(depth * depth * 8, 16384);
    h -= malus + (h * std::abs(malus)) / 16384;
}

void update_counter(const core::Move& prev, const core::Move& m, TeslaSearchScratch& worker) {
    if (core::is_null(prev)) return;
    worker.counter[prev.from][prev.to] = m;
}

void update_cont_hist(const int board[64], const core::Move& prev_move, int cur_piece_type, int cur_to, int depth, TeslaSearchScratch& worker) {
    if (core::is_null(prev_move)) return;
    int prev_piece_type = std::abs(board[prev_move.to]);
    if (prev_piece_type < 1 || prev_piece_type > 6 || cur_piece_type < 1 || cur_piece_type > 6) return;
    add_hist_gravity_i16(worker.cont_hist[prev_piece_type][prev_move.to][cur_piece_type][cur_to], stat_bonus(depth));
}

static inline void update_cont_hist_ply(int ply, int offset, int cur_piece_type, int cur_to, int bonus, TeslaSearchScratch& worker) {
    if (ply < offset || cur_piece_type < 1 || cur_piece_type > 6) return;
    const uint8_t pt = worker.ply_moved_type[ply - offset];
    if (pt >= 1 && pt <= 6) {
        add_hist_gravity_i16(worker.cont_hist[pt][worker.ply_to[ply - offset]][cur_piece_type][cur_to], bonus);
    }
}

struct ContHistSpec {
    int offset;
    int div;
};
static constexpr ContHistSpec CONT_HIST_SPECS[] = { {2, 1}, {3, 4}, {4, 2}, {6, 8} };

void update_quiet_histories(const int board[64], bool white, int ply, const core::Move& prev_move,
                            const core::Move& m, int moved_type, int bonus, TeslaSearchScratch& worker,
                            const core::TeslaThreats* threats) {
    const int side = white ? 0 : 1;
    add_hist_gravity(worker.history[side][m.from][m.to], bonus);
    if (ply >= 0 && ply < 4) {
        add_hist_gravity_i16(worker.low_ply_history[ply][m.from][m.to], bonus);
    }
    if (threats && threats->initialized && moved_type >= 1 && moved_type <= core::KING) {
        const uint64_t tmask = threats->mask_for(moved_type);
        const int from_th = static_cast<int>((tmask >> m.from) & 1ULL);
        const int to_th = static_cast<int>((tmask >> m.to) & 1ULL);
        add_hist_gravity_i16(worker.threat_hist[side][from_th][to_th][m.from][m.to], bonus);
    }
    if (!SC.conthist_gate || moved_type < 1 || moved_type > 6) return;
    if (!core::is_null(prev_move)) {
        const int pt1 = std::abs(board[prev_move.to]);
        if (pt1 >= 1 && pt1 <= 6) {
            add_hist_gravity_i16(worker.cont_hist[pt1][prev_move.to][moved_type][m.to], bonus);
        }
    }
    update_cont_hist_ply(ply, 2, moved_type, m.to, bonus, worker);
    update_cont_hist_ply(ply, 3, moved_type, m.to, bonus / 4, worker);
    update_cont_hist_ply(ply, 4, moved_type, m.to, bonus / 2, worker);
    update_cont_hist_ply(ply, 6, moved_type, m.to, bonus / 8, worker);
}

static inline int get_cont_hist_score(const int board[64], int ply, const core::Move& prev_move,
                                      int moved_type, int to_sq, const TeslaSearchScratch& worker) {
    if (!SC.conthist_gate || moved_type < 1 || moved_type > 6) return 0;
    int ch = 0;
    if (!core::is_null(prev_move)) {
        const int pt1 = std::abs(board[prev_move.to]);
        if (pt1 >= 1 && pt1 <= 6) ch += worker.cont_hist[pt1][prev_move.to][moved_type][to_sq];
    }
    if (ply >= 2) {
        const uint8_t pt2 = worker.ply_moved_type[ply - 2];
        if (pt2 >= 1 && pt2 <= 6) ch += worker.cont_hist[pt2][worker.ply_to[ply - 2]][moved_type][to_sq];
        if (ply >= 3) {
            const uint8_t pt3 = worker.ply_moved_type[ply - 3];
            if (pt3 >= 1 && pt3 <= 6) ch += worker.cont_hist[pt3][worker.ply_to[ply - 3]][moved_type][to_sq] / 4;
            if (ply >= 4) {
                const uint8_t pt4 = worker.ply_moved_type[ply - 4];
                if (pt4 >= 1 && pt4 <= 6) ch += worker.cont_hist[pt4][worker.ply_to[ply - 4]][moved_type][to_sq] / 2;
                if (ply >= 6) {
                    const uint8_t pt6 = worker.ply_moved_type[ply - 6];
                    if (pt6 >= 1 && pt6 <= 6) ch += worker.cont_hist[pt6][worker.ply_to[ply - 6]][moved_type][to_sq] / 8;
                }
            }
        }
    }
    return ch;
}

int correction_value(bool white, uint64_t pawn_hash, const TeslaSearchScratch&) {
    return static_cast<int>(core::shared_histories().corr_hist[white ? 0 : 1][(size_t)(pawn_hash & (CORR_TABLE_SIZE - 1))].load(std::memory_order_relaxed));
}

void update_correction(bool white, uint64_t pawn_hash, int error, int depth,
                       int max_abs, int depth_cap, TeslaSearchScratch&) {
    if (depth < 4 && g_search_threads > 1) return;
    auto& entry = core::shared_histories().corr_hist[white ? 0 : 1][(size_t)(pawn_hash & (CORR_TABLE_SIZE - 1))];
    const int step = std::clamp(depth, 1, std::max(1, depth_cap));
    const int c = static_cast<int>(entry.load(std::memory_order_relaxed));
    const int nxt = std::clamp(c + (error - c) * step / 32, -max_abs, max_abs);
    if (nxt != c) {
        entry.store(static_cast<int16_t>(nxt), std::memory_order_relaxed);
    }
}

// Hash (side, prev_piece, prev_to, prev2_piece, prev2_to) into a 16 KB L1/L2-resident shared table.
static inline std::atomic<int16_t>* cont_corr_ptr(bool white, int ply, const TeslaSearchScratch& worker) {
    if (ply < 2) return nullptr;
    const uint8_t pt1 = worker.ply_moved_type[ply - 1];
    const uint8_t pt2 = worker.ply_moved_type[ply - 2];
    if (pt1 < 1 || pt1 > 6 || pt2 < 1 || pt2 > 6) return nullptr;
    uint32_t h = (uint32_t(pt1) << 18) ^ (uint32_t(worker.ply_to[ply - 1]) << 12)
               ^ (uint32_t(pt2) << 6)  ^ uint32_t(worker.ply_to[ply - 2]);
    h *= 0x9E3779B1u;
    return &core::shared_histories().cont_corr_hist[white ? 0 : 1][(h >> 20) & ((1 << 12) - 1)];
}

static inline int multi_correction_value(bool white, int ply, const core::TeslaPosition& state,
                                         const TeslaSearchScratch& worker) {
    constexpr size_t NP_MASK = (size_t(1) << 12) - 1;
    const int s = white ? 0 : 1;
    const auto& sh = core::shared_histories();
    const int pawn_c  = static_cast<int>(sh.corr_hist[s][size_t(state.pawn_hash & (CORR_TABLE_SIZE - 1))].load(std::memory_order_relaxed));
    const int np_us   = static_cast<int>(sh.non_pawn_corr_hist[0][s][size_t(state.non_pawn_hash[s] & NP_MASK)].load(std::memory_order_relaxed));
    const int np_opp  = static_cast<int>(sh.non_pawn_corr_hist[1][s][size_t(state.non_pawn_hash[s ^ 1] & NP_MASK)].load(std::memory_order_relaxed));
    const int minor_c = static_cast<int>(sh.minor_corr_hist[s][size_t(state.minor_hash & NP_MASK)].load(std::memory_order_relaxed));
    const int major_c = static_cast<int>(sh.major_corr_hist[s][size_t(state.major_hash & NP_MASK)].load(std::memory_order_relaxed));
    const std::atomic<int16_t>* cc = cont_corr_ptr(white, ply, worker);
    const int cont_c  = cc ? static_cast<int>(cc->load(std::memory_order_relaxed)) : 0;
    const int combined = (pawn_c * 4 + np_us * 2 + np_opp * 2 + minor_c * 2 + major_c * 2 + cont_c) / 12;
    return std::clamp(combined, -SC.correction_max, SC.correction_max);
}

static inline void update_multi_correction(bool white, int ply, const core::TeslaPosition& state,
                                           int error, int depth, int max_abs, int depth_cap,
                                           TeslaSearchScratch& worker) {
    if (depth < 4 && g_search_threads > 1) return;
    constexpr size_t NP_MASK = (size_t(1) << 12) - 1;
    const int s = white ? 0 : 1;
    const int step = std::clamp(depth, 1, std::max(1, depth_cap));
    auto& sh = core::shared_histories();
    update_correction(white, state.pawn_hash, error, depth, max_abs, depth_cap, worker);

    auto upd_i16 = [&](std::atomic<int16_t>& c) {
        const int cur = static_cast<int>(c.load(std::memory_order_relaxed));
        const int nxt = std::clamp(cur + (error - cur) * step / 32, -max_abs, max_abs);
        if (nxt != cur) {
            c.store(static_cast<int16_t>(nxt), std::memory_order_relaxed);
        }
    };
    upd_i16(sh.non_pawn_corr_hist[0][s][size_t(state.non_pawn_hash[s] & NP_MASK)]);
    upd_i16(sh.non_pawn_corr_hist[1][s][size_t(state.non_pawn_hash[s ^ 1] & NP_MASK)]);
    upd_i16(sh.minor_corr_hist[s][size_t(state.minor_hash & NP_MASK)]);
    upd_i16(sh.major_corr_hist[s][size_t(state.major_hash & NP_MASK)]);
    if (std::atomic<int16_t>* cc = cont_corr_ptr(white, ply, worker)) upd_i16(*cc);
}

bool is_repetition(uint64_t hash, int ply, int halfmove_clock, bool white_to_move, TeslaSearchScratch& worker) {
    int limit_path = std::min(ply, halfmove_clock);
    for (int p = ply - 2; p >= ply - limit_path; p -= 2)
        if (p >= 0 && worker.path_hash[p] == hash) return true;

    uint64_t stripped = core::strip_side(hash, white_to_move);
    const auto& history = worker.worker_game_history ? *worker.worker_game_history : g_game_history;
    int n = (int)history.size();
    int limit_game = std::min(n, halfmove_clock);
    const int start_i = (ply & 1);
    for (int i = start_i; i < limit_game; i += 2)
        if (history[n - 1 - i] == stripped) return true;

    return false;
}

// =============================== Transposition Table Implementations ==========
void ensure_tt() {
    if (g_tt.size() != g_tt_slots) g_tt.resize(g_tt_slots);
    g_tt_ptr = g_tt.data();
}

void clear_tt_table() {
    ensure_tt();
    std::fill(g_tt.begin(), g_tt.end(), TTCluster{});
    g_tt_generation = 0;
}

int set_tt_hash_mb(int mb) {
    const int max_mb = (sizeof(size_t) >= 8) ? 65536 : 2048;
    const int clamped = std::clamp(mb, 1, max_mb);
    const size_t target_bytes = static_cast<size_t>(clamped) * 1024ULL * 1024ULL;
    size_t clusters = std::max<size_t>(size_t(1) << 14, target_bytes / sizeof(TTCluster));
    g_tt_ptr = nullptr;
    std::vector<TTCluster>().swap(g_tt);
    while (true) {
        try {
            g_tt.assign(clusters, TTCluster{});
            break;
        } catch (const std::bad_alloc&) {
            if (clusters <= (size_t(1) << 14)) {
                g_tt.assign(size_t(1) << 14, TTCluster{});
                clusters = g_tt.size();
                break;
            }
            clusters = std::max<size_t>(size_t(1) << 14, clusters / 2);
        }
    }
    g_tt_slots = g_tt.size();
    g_tt_ptr = g_tt.data();
    g_tt_generation = 0;
    return static_cast<int>((g_tt_slots * sizeof(TTCluster)) / (1024ULL * 1024ULL));
}

void request_stop_search() {
    g_ponder_mode.store(false, std::memory_order_release);
    g_external_stop.store(true, std::memory_order_relaxed);
}

void reset_stop_search_flag() {
    g_external_stop.store(false, std::memory_order_relaxed);
}

void set_uci_info_callback_internal(TeslaUciInfoFn cb, void* user_data) {
    g_uci_info_cb = cb;
    g_uci_info_user = user_data;
}

void set_search_multipv_internal(int multipv) {
    g_search_multipv = std::clamp(multipv, 1, 32);
}

void set_searchmoves_filter(const core::Move* moves, int count) {
    if (!moves || count <= 0) {
        g_searchmoves_filter.clear();
        return;
    }
    g_searchmoves_filter.assign(moves, moves + count);
}

void set_ponder_active(bool active) {
    g_ponder_mode.store(active, std::memory_order_release);
    if (active) {
        g_live_time_limit_ms.store(-1, std::memory_order_release);
        g_live_soft_time_limit_ms.store(-1, std::memory_order_release);
        g_live_clock_origin_ns.store(0, std::memory_order_release);
    }
}

void notify_ponderhit(long long new_time_limit_ms) {
    const auto now_ns = std::chrono::steady_clock::now().time_since_epoch().count();
    g_live_clock_origin_ns.store(now_ns, std::memory_order_release);
    g_live_soft_time_limit_ms.store(-1, std::memory_order_release);
    g_live_time_limit_ms.store(new_time_limit_ms < 0 ? -1LL : std::max(1LL, new_time_limit_ms), std::memory_order_release);
    g_ponder_mode.store(false, std::memory_order_release);
}

void set_search_time_bounds_internal(long long soft_ms, long long hard_ms) {
    g_live_soft_time_limit_ms.store(soft_ms < 0 ? -1LL : std::max(1LL, soft_ms), std::memory_order_release);
    g_live_time_limit_ms.store(hard_ms < 0 ? -1LL : std::max(1LL, hard_ms), std::memory_order_release);
    g_live_clock_origin_ns.store(0, std::memory_order_release);
}

void notify_ponderhit_bounds(long long soft_ms, long long hard_ms) {
    const auto now_ns = std::chrono::steady_clock::now().time_since_epoch().count();
    g_live_clock_origin_ns.store(now_ns, std::memory_order_release);
    g_live_soft_time_limit_ms.store(soft_ms < 0 ? -1LL : std::max(1LL, soft_ms), std::memory_order_release);
    g_live_time_limit_ms.store(hard_ms < 0 ? -1LL : std::max(1LL, hard_ms), std::memory_order_release);
    g_ponder_mode.store(false, std::memory_order_release);
}

void set_syzygy_probe_depth_internal(int depth) {
    g_syzygy_probe_depth = std::clamp(depth, 1, 64);
    syzygy::g_probe_depth = g_syzygy_probe_depth;
}

void set_syzygy_probe_limit_internal(int limit) {
    g_syzygy_probe_limit = std::clamp(limit, 0, 7);
    syzygy::g_probe_limit = g_syzygy_probe_limit;
}

void set_syzygy_50_move_rule_internal(bool enabled) {
    g_syzygy_50_move_rule = enabled;
    syzygy::g_fifty_move_rule = enabled;
}

void prefetch_tt_key(uint64_t key) {
    if (__builtin_expect(g_tt_ptr != nullptr && g_tt_slots > 0, 1)) {
        const size_t idx = tt_cluster_index(key, g_tt_slots);
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
        _mm_prefetch(reinterpret_cast<const char*>(&g_tt_ptr[idx]), _MM_HINT_T0);
#elif defined(__GNUC__) || defined(__clang__)
        __builtin_prefetch(&g_tt_ptr[idx], 0, 3);
#endif
    }
}

void prefetch_tt_key(uint64_t key, const TeslaSearchScratch& worker) {
    const TTCluster* tbl = __builtin_expect(worker.smp_context == nullptr, 1) ? g_tt_ptr : worker.smp_context->table.data();
    const size_t slots = __builtin_expect(worker.smp_context == nullptr, 1) ? g_tt_slots : worker.smp_context->table.size();
    if (__builtin_expect(tbl != nullptr && slots > 0, 1)) {
        const size_t idx = tt_cluster_index(key, slots);
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
        _mm_prefetch(reinterpret_cast<const char*>(&tbl[idx]), _MM_HINT_T0);
#elif defined(__GNUC__) || defined(__clang__)
        __builtin_prefetch(&tbl[idx], 0, 3);
#endif
    }
}

static inline void unpack_tt_slot(uint64_t key, uint64_t d, uint8_t flag, TTEntry& snapshot) {
    snapshot.key = key;
    snapshot.packed_move = static_cast<uint32_t>(d & 0x3FFFFULL);
    snapshot.score = tt_unpack_from_16(static_cast<int16_t>(static_cast<uint16_t>((d >> 18) & 0xFFFFULL)));
    snapshot.static_eval = static_cast<int16_t>(static_cast<uint16_t>((d >> 34) & 0xFFFFULL));
    snapshot.depth = static_cast<int16_t>(static_cast<int>((d >> 50) & 0x7FULL) - 1);
    snapshot.flag = flag;
    snapshot.tt_pv = ((d >> 59) & 1ULL) != 0;
}

TTEntry* tt_probe(uint64_t key, TTEntry& snapshot, TeslaSearchScratch& worker) {
    const TTCluster* table = __builtin_expect(worker.smp_context == nullptr, 1) ? g_tt_ptr : worker.smp_context->table.data();
    const size_t slots = __builtin_expect(worker.smp_context == nullptr, 1) ? g_tt_slots : worker.smp_context->table.size();
    if (__builtin_expect(!table || slots == 0, 0)) return nullptr;
    const TTCluster& cluster = table[tt_cluster_index(key, slots)];

    for (int i = 0; i < 4; ++i) {
        const TTSlot& s = cluster.slots[i];
        const uint64_t xk = s.xor_key, d = s.data;
        if ((xk ^ d) == key) {
            const uint8_t f = static_cast<uint8_t>((d >> 57) & 3ULL);
            if (f != BOUND_NONE) {
                unpack_tt_slot(key, d, f, snapshot);
                return &snapshot;
            }
        }
    }
    return nullptr;
}

static inline int tt_slot_quality(uint64_t d, uint8_t f, uint8_t cur_gen) {
    if (f == BOUND_NONE) return INT_MIN;
    const uint8_t slot_gen = static_cast<uint8_t>(d >> 60) & 0xFu;
    const uint8_t age = static_cast<uint8_t>(cur_gen - slot_gen) & 0xFu;
    const int depth = static_cast<int>((d >> 50) & 0x7FULL) - 1;
    const bool pv = ((d >> 59) & 1ULL) != 0;
    return depth * 2
         + (f == BOUND_EXACT ? 2 : 0)
         + (pv ? 2 : 0)
         - static_cast<int>(age) * 8;
}

void tt_store(uint64_t key, int depth, int score, uint8_t flag, core::Move best, int ply,
              int static_eval, TeslaSearchScratch& worker, bool tt_pv) {
    TTCluster* table = __builtin_expect(worker.smp_context == nullptr, 1) ? g_tt_ptr : worker.smp_context->table.data();
    const size_t slots = __builtin_expect(worker.smp_context == nullptr, 1) ? g_tt_slots : worker.smp_context->table.size();
    if (__builtin_expect(!table || slots == 0, 0)) return;
    TTCluster& cluster = table[tt_cluster_index(key, slots)];
    const uint8_t gen = static_cast<uint8_t>(g_tt_generation & 0xFu);

    int target_idx = 0;
    int worst_q = INT_MAX;
    uint64_t cur_d = 0;
    bool is_same_key = false;

    for (int i = 0; i < 4; ++i) {
        const TTSlot& s = cluster.slots[i];
        const uint64_t xk = s.xor_key, d = s.data;
        const uint8_t f = static_cast<uint8_t>((d >> 57) & 3ULL);
        if (f != BOUND_NONE && (xk ^ d) == key) {
            target_idx = i;
            cur_d = d;
            is_same_key = true;
            break;
        }
        const int q = tt_slot_quality(d, f, gen);
        if (q < worst_q) {
            worst_q = q;
            target_idx = i;
            cur_d = d;
        }
    }

    TTSlot& slot = cluster.slots[target_idx];
    const int cur_depth = is_same_key ? (static_cast<int>((cur_d >> 50) & 0x7FULL) - 1) : -1;
    const uint8_t cur_flag = is_same_key ? static_cast<uint8_t>((cur_d >> 57) & 3ULL) : uint8_t(BOUND_NONE);
    const uint32_t cur_move = is_same_key ? static_cast<uint32_t>(cur_d & 0x3FFFFULL) : 0;
    const int16_t cur_static_eval = is_same_key ? static_cast<int16_t>(static_cast<uint16_t>((cur_d >> 34) & 0xFFFFULL)) : TTEntry::NO_STATIC_EVAL;
    const bool cur_tt_pv = is_same_key && (((cur_d >> 59) & 1ULL) != 0);
    const uint8_t cur_gen = is_same_key ? (static_cast<uint8_t>(cur_d >> 60) & 0xFu) : gen;

    uint32_t new_move = 0;
    if (!core::is_null(best)) {
        assert(best.from >= 0 && best.from < 64);
        assert(best.to >= 0 && best.to < 64);
        assert(best.from != best.to);
        assert(best.promo >= 0 && best.promo < 8);
        assert(best.is_capture == 0 || best.is_capture == 1);
        assert(best.flags >= 0 && best.flags < 4);
        new_move = static_cast<uint32_t>(best.from)
                 | (static_cast<uint32_t>(best.to) << 6)
                 | (static_cast<uint32_t>(best.promo) << 12)
                 | (static_cast<uint32_t>(best.is_capture) << 15)
                 | (static_cast<uint32_t>(best.flags & 3) << 16);
    } else if (is_same_key) {
        new_move = cur_move;
    }

    int16_t saved_eval = cur_static_eval;
    if (static_eval != TTEntry::NO_STATIC_EVAL) {
        saved_eval = static_cast<int16_t>(std::clamp(static_eval, -32766, 32766));
    } else if (!is_same_key) {
        saved_eval = TTEntry::NO_STATIC_EVAL;
    }
    const bool saved_tt_pv = tt_pv || cur_tt_pv;

    if (!is_same_key || depth > cur_depth
        || (cur_gen != gen && depth + 2 >= cur_depth)
        || (depth == cur_depth && (flag == BOUND_EXACT || cur_flag != BOUND_EXACT))
        || cur_flag == BOUND_NONE) {
        const int32_t tt_sc = score_to_tt(score, ply);
        const uint16_t packed_sc = static_cast<uint16_t>(tt_pack_to_16(tt_sc));
        const uint16_t packed_ev = static_cast<uint16_t>(saved_eval);
        const uint64_t packed_depth = static_cast<uint64_t>(std::clamp(depth, -1, 126) + 1);
        const uint64_t d = static_cast<uint64_t>(new_move)
                         | (static_cast<uint64_t>(packed_sc) << 18)
                         | (static_cast<uint64_t>(packed_ev) << 34)
                         | (packed_depth << 50)
                         | (static_cast<uint64_t>(flag & 3u) << 57)
                         | (static_cast<uint64_t>(saved_tt_pv ? 1 : 0) << 59)
                         | (static_cast<uint64_t>(gen) << 60);
        slot.data = d;
        slot.xor_key = key ^ d;
    } else if (new_move != 0 && cur_move == 0 && is_same_key) {
        const uint64_t d = (cur_d & ~0x3FFFFULL) | static_cast<uint64_t>(new_move);
        slot.data = d;
        slot.xor_key = key ^ d;
    }
}

int tt_hashfull_permille() {
    if (!g_tt_ptr || g_tt_slots == 0) return 0;
    const uint8_t gen = static_cast<uint8_t>(g_tt_generation & 0xFu);
    const size_t n_clusters = std::min<size_t>(250, g_tt_slots);
    int count = 0;
    for (size_t i = 0; i < n_clusters; ++i) {
        const TTCluster& c = g_tt_ptr[i];
        for (int j = 0; j < 4; ++j) {
            const uint64_t d = c.slots[j].data;
            const uint8_t f = static_cast<uint8_t>((d >> 57) & 3ULL);
            const uint8_t sgen = static_cast<uint8_t>(d >> 60) & 0xFu;
            if (f != BOUND_NONE && sgen == gen) ++count;
        }
    }
    if (n_clusters < 250) return (count * 1000) / static_cast<int>(n_clusters * 4);
    return count;
}

// =============================== Search Termination & Control Helpers =========
static inline bool time_is_up(TeslaSearchScratch& worker) {
    if (worker.smp_role == 0 && worker.smp_minimum_iteration) return false;
    if (g_ponder_mode.load(std::memory_order_relaxed)) return false;
    const long long live_lim = g_live_time_limit_ms.load(std::memory_order_acquire);
    long long limit_ms = worker.time_limit_ms;
    auto start = worker.start_time;
    if (live_lim >= 0) {
        limit_ms = live_lim;
        const long long org = g_live_clock_origin_ns.load(std::memory_order_acquire);
        if (org > 0) start = std::chrono::steady_clock::time_point(std::chrono::steady_clock::duration(org));
    }
    if (limit_ms < 0) return false;
    auto now = std::chrono::steady_clock::now();
    auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - start).count();
    return elapsed >= limit_ms;
}

static inline bool check_stop(TeslaSearchScratch& worker) {
    if (worker.stop) return true;
    if (worker.node_limit >= 0 && worker.nodes >= worker.node_limit) {
        worker.stop = true; return true;
    }
    const long long stop_mask = (worker.smp_context && worker.smp_context->limit >= 0) ? 255LL : 1023LL;
    if ((worker.nodes & stop_mask) == 0) {
        if (worker.smp_context && worker.smp_role >= 0 && worker.smp_role < worker.smp_context->worker_count) {
            worker.smp_context->worker_nodes[worker.smp_role].v.store(worker.nodes, std::memory_order_relaxed);
            worker.smp_context->worker_tb_hits[worker.smp_role].v.store(worker.tb_hits, std::memory_order_relaxed);
        }
        if (g_external_stop.load(std::memory_order_relaxed) && !(worker.smp_role == 0 && worker.smp_minimum_iteration)) {
            if (worker.smp_context) worker.smp_context->stop.store(true, std::memory_order_relaxed);
            worker.stop = true; return true;
        }
        if (worker.smp_context) {
            bool cancel = worker.smp_context->stop.load(std::memory_order_relaxed);
            if (worker.smp_context->limit >= 0) {
                const long long visited = worker.smp_context->budget_nodes.fetch_add(256, std::memory_order_relaxed) + 256;
                if (visited >= worker.smp_context->limit && worker.smp_context->budget_enabled.load(std::memory_order_relaxed)) {
                    worker.smp_context->stop.store(true, std::memory_order_relaxed);
                    cancel = true;
                }
            }
            if (cancel && !(worker.smp_role == 0 && worker.smp_minimum_iteration)) {
                worker.stop = true; return true;
            }
        }
        if ((worker.nodes & 2047) == 0 && time_is_up(worker)) {
            if (worker.smp_context) worker.smp_context->stop.store(true, std::memory_order_relaxed);
            worker.stop = true;
        }
    }
    return worker.stop;
}

static inline bool side_in_check(const int board[64], bool white_side, const KingSq& k) {
    return core::in_check(board, white_side, k.sq[white_side ? 0 : 1]);
}

static inline KingSq updated_king_sq(const KingSq& k, bool white_moved, int moved_piece, int to_sq) {
    KingSq nk = k;
    if (std::abs(moved_piece) == core::KING) nk.sq[white_moved ? 0 : 1] = to_sq;
    return nk;
}

static inline bool dead_material(const core::TeslaPosition& state) {
    if (state.by_type[core::PAWN] | state.by_type[core::ROOK] | state.by_type[core::QUEEN]) return false;
    const uint64_t knights = state.by_type[core::KNIGHT];
    const uint64_t bishops = state.by_type[core::BISHOP];
    const uint64_t minors = knights | bishops;
    if ((minors & (minors - 1)) == 0) return true;
    if (knights) return false;
    constexpr uint64_t color = UINT64_C(0x55AA55AA55AA55AA);
    return (bishops & color) == 0 || (bishops & ~color) == 0;
}

static inline int estimate_draw_contempt_eval(int ply, const TTEntry* entry,
                                              const TeslaSearchScratch& worker,
                                              bool* found_eval = nullptr) {
    if (entry && entry->static_eval != TTEntry::NO_STATIC_EVAL) {
        if (found_eval) *found_eval = true;
        return static_cast<int>(entry->static_eval);
    }
    const int top = std::min(ply - 1, core::MAX_PLY - 1);
    for (int p = top; p >= 0; --p) {
        if (worker.rfs_raw_valid[p]) {
            if (found_eval) *found_eval = true;
            const int v = worker.rfs_raw_eval[p];
            return ((ply - p) & 1) ? -v : v;
        }
    }
    if (found_eval) *found_eval = false;
    return 0;
}

static inline int dynamic_draw_score(int eval_est, int ply, long long nodes) {
    // Keep even/losing draws centered around 0 cp with +/-2 cp node jitter (Stockfish style)
    // so NNUE eval noise never rejects a saving repetition draw, while avoiding draws (-12 cp) when ahead (> +60 cp).
    const int jitter = (nodes & 2LL) ? 2 : -2;
    const int dyn = (eval_est > 60) ? (-12 + jitter) : jitter;
    const int c = g_contempt.load(std::memory_order_relaxed);
    const int uci_contempt = (ply & 1) ? c : -c;
    return dyn + uci_contempt;
}

static inline bool tt_proven_cutoff(const TTEntry* entry, int depth, bool qsearch,
    int alpha, int beta, int ply, uint64_t hash, int halfmove_clock, bool white,
    const core::TeslaPosition& state, int& result, TeslaSearchScratch& worker) {
    if (!entry || ply <= 0 || ply >= core::MAX_PLY - 1
        || (!qsearch && entry->depth < depth)) return false;
    if (dead_material(state)) { result = core::DRAW_VALUE; return true; }
    if (!qsearch) {
        alpha = std::max(alpha, -core::MATE_VALUE + ply);
        beta = std::min(beta, core::MATE_VALUE - ply - 1);
        if (alpha >= beta) { result = alpha; return true; }
    }
    if (halfmove_clock >= 100) { result = core::DRAW_VALUE; return true; }
    if (is_repetition(hash, ply, halfmove_clock, white, worker)) {
        result = dynamic_draw_score(estimate_draw_contempt_eval(ply, entry, worker), ply, worker.nodes);
        return true;
    }
    if (halfmove_clock >= 90) return false;
    const int score = score_from_tt(entry->score, ply);
    if (entry->flag == BOUND_EXACT || (entry->flag == BOUND_LOWER && score >= beta)
        || (entry->flag == BOUND_UPPER && score <= alpha)) {
        worker.path_hash[ply] = hash;
        result = score; return true;
    }
    return false;
}

int search_evaluate_win(const int board[64], bool white, int alpha, int beta, bool has_window,
                        core::TeslaPosition& state, const TTEntry* entry,
                        TeslaSearchScratch& worker, bool* out_lazy_window = nullptr,
                        bool* out_used_small = nullptr) {
    if (out_lazy_window) *out_lazy_window = false;
    if (out_used_small) *out_used_small = false;
    if (entry && entry->static_eval != TTEntry::NO_STATIC_EVAL) {
        ++worker.tt_eval_hits; return entry->static_eval;
    }
    ++worker.eval_calls;
    return core::evaluate_position_dual(board, white, alpha, beta, has_window, state, worker.eval_cache(), out_lazy_window, out_used_small);
}

int search_evaluate(const int board[64], bool white, core::TeslaPosition& state, const TTEntry* entry, TeslaSearchScratch& worker) {
    return search_evaluate_win(board, white, 0, 0, false, state, entry, worker, nullptr);
}

int search_evaluate_qsearch(const int board[64], bool white, int alpha, int beta, bool has_window,
                            core::TeslaPosition& state, const TTEntry* entry,
                            TeslaSearchScratch& worker, bool* out_lazy_window = nullptr) {
    if (out_lazy_window) *out_lazy_window = false;
    if (entry && entry->static_eval != TTEntry::NO_STATIC_EVAL) {
        ++worker.tt_eval_hits; return entry->static_eval;
    }
    ++worker.eval_calls;
    return core::evaluate_position_qsearch(board, white, alpha, beta, state, worker.eval_cache(), has_window, out_lazy_window);
}

// =============================== Quiescence Search ============================
int quiescence(int board[64], int alpha, int beta, int ply, bool white,
               uint64_t hash, int halfmove_clock, const KingSq& king_sq,
               int castling_rights, int ep_square,
               core::TeslaPosition& eval_state, TeslaSearchScratch& worker, int qply) {
    ++worker.search_calls; ++worker.nodes; ++worker.qnodes;
    if (ply > worker.seldepth) worker.seldepth = ply;
    if (check_stop(worker)) return alpha;
    if (halfmove_clock >= 100 || dead_material(eval_state)) return core::DRAW_VALUE;

    const bool is_pv = (beta - alpha) > 1;
    const uint64_t tt_key = core::tt_legal_hash(hash, castling_rights, ep_square);
    const int min_tt_depth = -1;
    TTEntry tt_snapshot;
    TTEntry* tte = tt_probe(tt_key, tt_snapshot, worker);
    if (!is_pv && ply > 0 && halfmove_clock < 90 && tte && tte->depth >= min_tt_depth) {
        int s = score_from_tt(tte->score, ply);
        if (tte->flag == BOUND_EXACT) return s;
        if (tte->flag == BOUND_LOWER && s >= beta) return s;
        if (tte->flag == BOUND_UPPER && s <= alpha) return s;
    }

    const int our_king = king_sq.sq[white ? 0 : 1];
    const int enemy_king = king_sq.sq[white ? 1 : 0];
    const core::KingRayInfo rays = core::king_ray_info(board, white, our_king, eval_state);
    const bool checked = rays.valid ? rays.in_check() : side_in_check(board, white, king_sq);
    if (ply >= core::MAX_PLY - 1)
        return checked ? core::DRAW_VALUE : core::evaluate_position(board, white, eval_state);

    const int tt_depth = 0;
    const int orig_alpha = alpha;
    int stand_pat = -core::INF;
    bool q_eval_lazy = false;
    if (!checked) {
        stand_pat = search_evaluate_qsearch(board, white, alpha, beta, !is_pv, eval_state, tte, worker, &q_eval_lazy);
        const int q_raw_eval = stand_pat;
        const int opt = worker.optimism[white ? 0 : 1];
        if (opt != 0 && std::abs(stand_pat) < core::TB_WIN_THRESHOLD) {
            const int pawns = __builtin_popcountll(eval_state.by_type[core::PAWN]);
            const int complexity = std::min(64, eval_state.raw_phase * 2 + pawns);
            stand_pat += (opt * complexity) / 192;
        }
        if (stand_pat >= beta) {
            tt_store(tt_key, tt_depth, stand_pat, BOUND_LOWER, core::NO_MOVE, ply,
                     !q_eval_lazy ? q_raw_eval : TTEntry::NO_STATIC_EVAL, worker);
            return stand_pat;
        }
        if (alpha < stand_pat) alpha = stand_pat;
    }
    const bool do_qchecks = (!checked && qply == 0 && (is_pv || stand_pat + 160 >= alpha));

    core::TeslaMoveListGuard move_frame(worker.move_storage());
    core::Move* moves = move_frame.moves();
    const int q_delta_max = (!checked && SC.delta_gate) ? (alpha - stand_pat - SC.delta_gap) : -1;
    core::MovePicker picker(board, white, moves, our_king, castling_rights, ep_square, rays,
        eval_state, tte ? tte->get_move() : core::NO_MOVE, std::min(ply, core::MAX_PLY - 1), core::NO_MOVE,
        false, !checked, -1, 0, worker, SC.qsee_gate, q_delta_max, nullptr, do_qchecks, 0);
    if (checked && !picker.ensure(0)) return -core::MATE_VALUE + ply;

    int best = stand_pat;
    core::Move best_move = core::NO_MOVE;
    core::TeslaCheckInfo q_check_info;
    for (int i = 0; picker.ensure(i); ++i) {
        core::Move& m = picker.at(i);
        const int cur_moved_type = std::abs(board[m.from]);
        const bool is_tact = m.is_capture || m.promo;
        if (!checked && !is_tact) {
            if (!do_qchecks || !q_check_info.gives_check(white, m, cur_moved_type, enemy_king, eval_state)) continue;
            if (SC.qsee_gate && !core::static_exchange_ge(board, m, white, eval_state, 0)) continue;
        }

        if (!checked && m.is_capture && !m.promo) {
            if (SC.qsee_gate && m.score < 0) continue;
            if (SC.qsee_gate && !is_pv && alpha - stand_pat > SC.delta_gap + 60) {
                const int req_see = std::min(300, (alpha - stand_pat - SC.delta_gap) / 2);
                if (!q_check_info.gives_check(white, m, cur_moved_type, enemy_king, eval_state)
                    && !core::static_exchange_ge(board, m, white, eval_state, req_see)) continue;
            }
            int victim_val = (m.flags == core::MOVE_EN_PASSANT) ? core::PIECE_VALUES[core::PAWN] : core::PIECE_VALUES[std::abs(board[m.to])];
            if (SC.delta_gate && (static_cast<int64_t>(alpha) - (stand_pat + victim_val) >= SC.delta_gap)) continue;
        }

        int captured, moved_piece;
        uint64_t nh = core::make_move(board, m, white, hash, captured, moved_piece);
        int moved_type = std::abs(moved_piece);
        int new_halfmove = (m.is_capture || moved_type == core::PAWN) ? 0 : halfmove_clock + 1;
        int new_castling = core::updated_castling_rights(castling_rights, m, moved_type, white);
        int new_ep = core::updated_ep_square(ep_square, m, moved_type);
        prefetch_tt_key(core::tt_legal_hash(nh, new_castling, new_ep), worker);
        core::TeslaMoveGuard eval_guard(eval_state, m, moved_piece, captured, true);
        KingSq nk = updated_king_sq(king_sq, white, moved_piece, m.to);
        int score = -quiescence(board, -beta, -alpha, ply + 1, !white, nh,
                                new_halfmove, nk, new_castling, new_ep, eval_state, worker, qply + 1);
        core::unmake_move(board, m, captured, moved_piece);

        if (worker.stop) return alpha;
        if (score > best) {
            best = score;
            if (score > alpha) {
                best_move = m;
                alpha = score;
                if (alpha >= beta) break;
            }
        }
    }
    const uint8_t flag = (best >= beta) ? BOUND_LOWER : (best > orig_alpha ? BOUND_EXACT : BOUND_UPPER);
    const int saved_eval = (!checked && !q_eval_lazy) ? stand_pat : TTEntry::NO_STATIC_EVAL;
    tt_store(tt_key, tt_depth, best, flag, best_move, ply, saved_eval, worker);
    return best;
}

// Returns true if a quiet move places the moving piece where it directly attacks
// a strictly higher-value enemy piece (e.g., pawn attacking N/B/R/Q, minor attacking R/Q).
static inline bool quiet_attacks_higher_enemy(bool white, const core::Move& m, int moved_type,
                                              const core::TeslaPositionBase& pos) {
    if (moved_type <= 0 || moved_type >= core::QUEEN) return false;
    const uint64_t enemy = pos.occupied[white ? 1 : 0];
    uint64_t targets = 0;
    if (moved_type == core::PAWN) {
        targets = enemy & (pos.by_type[core::KNIGHT] | pos.by_type[core::BISHOP] |
                           pos.by_type[core::ROOK] | pos.by_type[core::QUEEN]);
    } else if (moved_type <= core::BISHOP) {
        targets = enemy & (pos.by_type[core::ROOK] | pos.by_type[core::QUEEN]);
    } else {
        targets = enemy & pos.by_type[core::QUEEN];
    }
    if (!targets) return false;
    uint64_t atk = 0;
    switch (moved_type) {
        case core::PAWN:
            atk = core::tesla_see_masks().pawn_sources[white ? 0 : 1][m.to];
            break;
        case core::KNIGHT:
            atk = core::tesla_attack_masks().knight[m.to];
            break;
        case core::BISHOP: {
            const uint64_t occ = (pos.occupied[0] | pos.occupied[1]) ^ (uint64_t(1) << m.from);
            atk = core::tesla_bishop_attacks(m.to, occ);
            break;
        }
        case core::ROOK: {
            const uint64_t occ = (pos.occupied[0] | pos.occupied[1]) ^ (uint64_t(1) << m.from);
            atk = core::tesla_rook_attacks(m.to, occ);
            break;
        }
        default:
            break;
    }
    return (atk & targets) != 0;
}

// =============================== Negamax + PVS + Prunings =====================
int negamax(int board[64], int depth, int alpha, int beta, int ply, bool white,
            uint64_t hash, int halfmove_clock, const KingSq& king_sq,
            const core::Move& prev_move, bool allow_null, int castling_rights, int ep_square,
            core::TeslaPosition& eval_state, TeslaSearchScratch& worker, bool cutNode,
            core::Move excluded_move) {
    ++worker.search_calls;
    if (ply > worker.seldepth) worker.seldepth = ply;
    const bool is_pv = (beta - alpha) > 1;
    if (ply >= 0 && ply <= core::MAX_PLY) worker.worker_pv.length[ply] = ply;
    if (depth <= 0)
        return quiescence(board, alpha, beta, ply, white, hash, halfmove_clock,
                          king_sq, castling_rights, ep_square, eval_state, worker);
    ++worker.nodes;
    if (check_stop(worker)) return alpha;

    // Stockfish Mate Distance Pruning
    if (ply > 0) {
        alpha = std::max(alpha, -core::MATE_VALUE + ply);
        beta  = std::min(beta,  core::MATE_VALUE - ply - 1);
        if (alpha >= beta) return alpha;
    }

    const bool is_excluded = !core::is_null(excluded_move);
    const uint64_t tt_key = core::tt_legal_hash(hash, castling_rights, ep_square);
    TTEntry tt_snapshot;
    TTEntry* tte = is_excluded ? nullptr : tt_probe(tt_key, tt_snapshot, worker);
    const bool tt_pv = is_pv || (tte && tte->tt_pv);
    int cached_score;
    if (!is_pv && !is_excluded && tt_proven_cutoff(tte, depth, false, alpha, beta, ply, hash, halfmove_clock,
                         white, eval_state, cached_score, worker)) {
        if (tte && cached_score >= beta && ply > 0 && worker.ply_move_count[ply - 1] < 4) {
            const core::Move hm = tte->get_move();
            if (!core::is_null(hm) && !hm.is_capture && hm.promo == 0) {
                const int mtype = std::abs(board[hm.from]);
                update_quiet_histories(board, white, ply, prev_move, hm, mtype, stat_bonus(depth), worker);
            }
        }
        return cached_score;
    }

    const int our_king = king_sq.sq[white ? 0 : 1];
    const core::KingRayInfo rays = core::king_ray_info(board, white, our_king, eval_state);
    const bool checked = rays.valid ? rays.in_check() : side_in_check(board, white, king_sq);

    core::TeslaMoveListGuard move_frame(worker.move_storage());
    core::Move* moves = move_frame.moves();
    int n = core::tesla_quick_legal_witness(white, eval_state, rays) ? -1
        : core::generate_legal_moves_with_rays(board, white, moves, our_king,
                                               castling_rights, ep_square, rays, eval_state);
    if (n == 0) return checked ? -core::MATE_VALUE + ply : core::DRAW_VALUE;
    if (dead_material(eval_state)) {
        if (ply == 0) {
            if (n < 0) n = core::generate_legal_moves_with_rays(board, white, moves, our_king,
                                                               castling_rights, ep_square, rays, eval_state);
            core::Move picked = moves[0];
            for (int mi = 0; mi < n; ++mi) {
                const core::Move& cand = moves[mi];
                if (worker.root_filter_count > 0) {
                    bool ok = false;
                    for (int fi = 0; fi < worker.root_filter_count; ++fi)
                        if (worker.root_filter_ptr[fi] == cand) { ok = true; break; }
                    if (!ok) continue;
                }
                bool excl = false;
                for (int ei = 0; ei < worker.root_exclude_count; ++ei)
                    if (worker.root_exclude_moves[ei] == cand) { excl = true; break; }
                if (!excl) { picked = cand; break; }
            }
            worker.root_best_move = picked;
        }
        return core::DRAW_VALUE;
    }

    if (ply > 0) {
        if (halfmove_clock >= 100) return core::DRAW_VALUE;
        if (is_repetition(hash, ply, halfmove_clock, white, worker)) {
            bool found_eval = false;
            int eval_est = estimate_draw_contempt_eval(ply, tte, worker, &found_eval);
            if (!found_eval && !checked) {
                eval_est = search_evaluate(board, white, eval_state, tte, worker);
            }
            return dynamic_draw_score(eval_est, ply, worker.nodes);
        }
    }
    worker.path_hash[std::min(ply, core::MAX_PLY + 7)] = hash;

    if (ply >= core::MAX_PLY - 1)
        return checked ? core::DRAW_VALUE : core::evaluate_position(board, white, eval_state);

    int tb_min = -core::INF;
    int tb_max = core::INF;
    // Syzygy WDL tablebase probe inside search (zeroing/no-castling positions only)
    const int tb_card = syzygy::manager().max_cardinality();
    if (ply > 0 && tb_card >= 3 && halfmove_clock == 0 && castling_rights == 0
        && !is_excluded && (!checked || depth >= 2)) {
        const int piece_count = __builtin_popcountll(eval_state.occupied[0] | eval_state.occupied[1]);
        const int probe_limit = std::min(tb_card, g_syzygy_probe_limit);
        if (piece_count <= probe_limit && (depth >= g_syzygy_probe_depth || piece_count < probe_limit)) {
            syzygy::ProbeState tb_res = syzygy::FAIL;
            const syzygy::WDLScore wdl = syzygy::manager().probe_wdl(board, white, castling_rights, ep_square, eval_state, tb_res);
            if (tb_res != syzygy::FAIL) {
                ++worker.tb_hits;
                const int draw_score = g_syzygy_50_move_rule ? 1 : 0;
                int tb_score = 0;
                uint8_t tb_bound = BOUND_EXACT;
                if (wdl < -draw_score) {
                    tb_score = -core::TB_VALUE + ply;
                    tb_bound = BOUND_UPPER;
                } else if (wdl > draw_score) {
                    tb_score = core::TB_VALUE - ply;
                    tb_bound = BOUND_LOWER;
                } else {
                    tb_score = core::DRAW_VALUE + static_cast<int>(wdl) * 2;
                    tb_bound = BOUND_EXACT;
                }
                if (tb_bound == BOUND_EXACT
                    || (tb_bound == BOUND_LOWER && tb_score >= beta)
                    || (tb_bound == BOUND_UPPER && tb_score <= alpha)) {
                    tt_store(tt_key, std::min(core::MAX_PLY - 1, depth + 6), tb_score, tb_bound,
                             core::NO_MOVE, ply, TTEntry::NO_STATIC_EVAL, worker, tt_pv);
                    return tb_score;
                }
                if (is_pv) {
                    if (tb_bound == BOUND_LOWER) {
                        tb_min = std::max(tb_min, tb_score);
                        if (tb_score > alpha) {
                            alpha = tb_score;
                            if (alpha >= beta) return tb_score;
                        }
                    } else if (tb_bound == BOUND_UPPER) {
                        tb_max = std::min(tb_max, tb_score);
                    }
                }
            }
        }
    }

    core::Move tt_move = core::NO_MOVE;
    int tte_score = 0;
    if (tte) {
        tt_move = tte->get_move();
        tte_score = score_from_tt(tte->score, ply);
    }

    // Stockfish Step 13: TT ProbCut Early Cutoff (before static eval / sharpness)
    if (!is_pv && ply > 0 && !checked && tte
        && (tte->flag == BOUND_LOWER || tte->flag == BOUND_EXACT)
        && tte->depth >= depth - 4 && tte_score >= beta + 400
        && std::abs(beta) < core::TB_WIN_THRESHOLD && std::abs(tte_score) < core::TB_WIN_THRESHOLD) {
        return beta + 400;
    }

    bool raw_eval_lazy = false;
    bool raw_eval_small = false;
    int raw_eval = checked ? -core::MATE_VALUE + ply : search_evaluate_win(board, white, alpha, beta, !is_pv, eval_state, tte, worker, &raw_eval_lazy, &raw_eval_small);
    int static_eval = raw_eval;
    if (!checked && SC.correction_gate) {
        static_eval = raw_eval + multi_correction_value(white, ply, eval_state, worker);
    }
    if (!checked) {
        const int opt = worker.optimism[white ? 0 : 1];
        if (opt != 0 && std::abs(static_eval) < core::TB_WIN_THRESHOLD) {
            const int pawns = __builtin_popcountll(eval_state.by_type[core::PAWN]);
            const int complexity = std::min(64, eval_state.raw_phase * 2 + pawns);
            static_eval += (opt * complexity) / 192;
        }
    }
    if (!checked && halfmove_clock > 0) {
        static_eval = static_eval * (200 - std::min(halfmove_clock, 100)) / 200;
    }

    // Reckless: TT-clamped eval (estimated_score) for tighter pruning bounds
    int estimated_score = static_eval;
    if (!checked && tte && std::abs(tte_score) < core::MATE_THRESHOLD) {
        if (tte->flag == BOUND_EXACT
            || (tte->flag == BOUND_UPPER && tte_score < static_eval)
            || (tte->flag == BOUND_LOWER && tte_score > static_eval)) {
            estimated_score = tte_score;
        }
    }

    bool improving = false;
    if (ply >= 0 && ply < core::MAX_PLY) {
        if (!checked && ply >= 2 && worker.rfs_raw_valid[ply - 2])
            improving = static_eval > worker.rfs_raw_eval[ply - 2];
        worker.rfs_raw_eval[ply] = static_eval;
        worker.rfs_raw_valid[ply] = !checked;
        if (ply == 0) {
            worker.double_extensions[0] = 0;
            worker.nmp_min_ply = 0;
        }
        worker.cutoff_count[ply + 2] = 0;

        // Reckless: Hindsight reduction when shallow LMR child didn't improve eval
        if (ply > 0 && !checked && !tt_pv && depth >= 2 && worker.rfs_raw_valid[ply - 1]) {
            const int eval_delta = static_eval + worker.rfs_raw_eval[ply - 1];
            if (worker.ply_reduction[ply - 1] >= 2 && eval_delta > 120) depth -= 1;
        }
    }

    int rfp_depth_i = SC.rfp_max_depth;
    int nmp_depth_i = SC.nmp_min_depth;

    if (!is_pv && !checked) {
        // Reverse Futility Pruning (RFP)
        if (SC.rfp_gate && depth <= rfp_depth_i && std::abs(beta) < core::MATE_THRESHOLD) {
            const int rfp_margin = SC.rfp_gap[std::clamp(depth, 0, 40)] - (improving ? SC.rfp_gap[1] / 2 : 0);
            if (static_cast<int64_t>(estimated_score) - beta >= rfp_margin)
                return estimated_score;
        }

        // Razoring Pruning
        if (SC.razor_gate && depth <= SC.razor_max_depth && std::abs(alpha) < core::MATE_THRESHOLD && SC.razor_prunes(estimated_score, alpha, depth)) {
            int qscore = quiescence(board, alpha, beta, ply, white, hash, halfmove_clock, king_sq, castling_rights, ep_square, eval_state, worker);
            if (worker.stop) return alpha;
            if (qscore <= alpha) return qscore;
        }

        // Null Move Pruning (NMP) + Verification Search (depth >= 16 + nmp_min_ply guard)
        const int stm_idx = white ? 1 : 0;
        if (SC.nmp_gate && allow_null && depth >= nmp_depth_i &&
            (ply >= worker.nmp_min_ply || stm_idx != worker.nmp_side) &&
            estimated_score >= beta && eval_state.has_non_pawn_material(white)) {
            int R = SC.nmp_r_base + depth / std::max(1, SC.nmp_r_depth_div)
                  + std::min(3, (estimated_score - beta) / 200);
            if (!(tte && tte->flag == BOUND_UPPER && tte_score < beta && tte->depth >= depth - 1 - R)) {
                uint64_t nh = core::make_null_move(hash);
                if (ply >= 0 && ply < core::MAX_PLY) {
                    worker.ply_moved_type[ply] = 0;
                    worker.ply_move_count[ply] = 0;
                    worker.laterality[ply + 1] = 0;
                    worker.double_extensions[ply + 1] = worker.double_extensions[ply];
                }
                int null_score = -negamax(board, depth - 1 - R, -beta, -beta + 1, ply + 1,
                                           !white, nh, 0, king_sq, core::NO_MOVE, false,
                                           castling_rights, core::ep_reset(ep_square), eval_state, worker, !cutNode);
                if (worker.stop) return alpha;
                if (null_score >= beta) {
                    if (null_score >= core::MATE_THRESHOLD) null_score = beta;
                    if (worker.nmp_min_ply || depth < 16 || std::abs(beta) >= core::MATE_THRESHOLD)
                        return null_score;
                    // Stockfish NMP Verification Search with nmp_min_ply guard against nested NMP
                    worker.nmp_min_ply = ply + (3 * std::max(0, depth - R)) / 4;
                    worker.nmp_side = stm_idx;
                    int verif = negamax(board, depth - 1 - R, beta - 1, beta, ply,
                                        white, hash, halfmove_clock, king_sq, prev_move, false,
                                        castling_rights, ep_square, eval_state, worker, false);
                    worker.nmp_min_ply = 0;
                    if (worker.stop) return alpha;
                    if (verif >= beta) return verif;
                }
            }
        }

        // Stockfish Search-based ProbCut
        if (!is_excluded && depth >= 5 && std::abs(beta) < core::MATE_THRESHOLD) {
            const int probcut_beta = beta + 170 - 40 * improving;
            if (!(tte && tte->depth >= depth - 3 && (tte->flag == BOUND_UPPER || tte->flag == BOUND_EXACT) && tte_score < probcut_beta)) {
                core::MovePicker pc_picker(board, white, moves, our_king, castling_rights, ep_square,
                    rays, eval_state, tt_move, std::min(ply, core::MAX_PLY - 1), prev_move,
                    false, true, -1, 0, worker, true);
                for (int pi = 0; pc_picker.ensure(pi); ++pi) {
                    const core::Move& pm = pc_picker.at(pi);
                    if (!pm.is_capture && !pm.promo) continue;
                    if (pm.score < 1000000) continue;
                    if (!pm.promo && !core::static_exchange_ge(board, pm, white, eval_state, std::max(1, probcut_beta - static_eval))) continue;
                    const int p_moved = board[pm.from];
                    const int p_type = std::abs(p_moved);
                    int p_cap, p_moved_out;
                    uint64_t p_nh = core::make_move(board, pm, white, hash, p_cap, p_moved_out);
                    int p_hm = (pm.is_capture || p_type == core::PAWN) ? 0 : halfmove_clock + 1;
                    int p_cr = core::updated_castling_rights(castling_rights, pm, p_type, white);
                    int p_ep = core::updated_ep_square(ep_square, pm, p_type);
                    prefetch_tt_key(core::tt_legal_hash(p_nh, p_cr, p_ep), worker);
                    core::TeslaMoveGuard p_guard(eval_state, pm, p_moved_out, p_cap, true);
                    KingSq p_nk = updated_king_sq(king_sq, white, p_moved, pm.to);
                    if (ply >= 0 && ply < core::MAX_PLY) {
                        worker.ply_moved_type[ply] = static_cast<uint8_t>(p_type);
                        worker.ply_to[ply] = static_cast<uint8_t>(pm.to);
                        worker.double_extensions[ply + 1] = worker.double_extensions[ply];
                    }

                    int p_score = -quiescence(board, -probcut_beta, -probcut_beta + 1, ply + 1, !white,
                                              p_nh, p_hm, p_nk, p_cr, p_ep, eval_state, worker);
                    if (!worker.stop && p_score >= probcut_beta) {
                        p_score = -negamax(board, depth - 4, -probcut_beta, -probcut_beta + 1, ply + 1, !white,
                                           p_nh, p_hm, p_nk, pm, true, p_cr, p_ep, eval_state, worker, !cutNode);
                    }
                    core::unmake_move(board, pm, p_cap, p_moved_out);
                    if (worker.stop) return alpha;
                    if (p_score >= probcut_beta) {
                        tt_store(tt_key, depth - 3, p_score, BOUND_LOWER, pm, ply,
                                 raw_eval, worker, tt_pv);
                        return probcut_beta;
                    }
                }
            }
        }
    }

    // Internal Iterative Reduction (IIR)
    if (!is_excluded && SC.iir_gate && depth >= SC.iir_min_depth && core::is_null(tt_move) && !checked && (is_pv || cutNode)) depth -= 1;

    // Singular Extensions, Multi-Cut & Negative Extensions (Stockfish Step 16 via excluded_move)
    bool singular_candidate = false;
    int singular_extension = 0;
    const int effective_sing_depth_min = std::max(8, int(SC.singular_min_depth));
    if (SC.singular_gate && !is_excluded && ply > 0 && !core::is_null(tt_move) && depth >= effective_sing_depth_min &&
        tte && tte->depth >= depth - 3 &&
        tte->flag != BOUND_UPPER && std::abs(tte_score) < core::MATE_THRESHOLD) {
        const int singular_beta = tte_score - std::clamp(2 * depth, 20, 64);
        const int sing_depth = std::max(1, (depth - 1) / 2);
        const int sing_score = negamax(board, sing_depth, singular_beta - 1, singular_beta, ply, white,
                                       hash, halfmove_clock, king_sq, prev_move, false,
                                       castling_rights, ep_square, eval_state, worker, cutNode, tt_move);
        if (worker.stop) return alpha;
        if (sing_score < singular_beta) {
            singular_candidate = true;
            const int dexp = (ply >= 0 && ply < core::MAX_PLY) ? worker.double_extensions[ply] : 0;
            if (!is_pv && sing_score < singular_beta - 135 && depth >= 14 && ply < core::MAX_PLY / 2 && dexp <= 8)
                singular_extension = 3;
            else if (!is_pv && sing_score < singular_beta - 50 && depth >= 12 && dexp <= 8)
                singular_extension = 2;
            else
                singular_extension = std::max(1, int(SC.singular_extension_amount));
        } else if (sing_score >= beta && !is_pv && std::abs(beta) < core::MATE_THRESHOLD) {
            return beta;
        } else if (!is_pv && tte_score >= beta) {
            singular_extension = -1;
        } else if (cutNode) {
            singular_extension = -1;
        }
    }

    core::TeslaThreats threats;
    core::TeslaCheckInfo check_info;
    core::MovePicker picker(board, white, moves, our_king, castling_rights, ep_square,
        rays, eval_state, tt_move, std::min(ply, core::MAX_PLY - 1), prev_move,
        g_flow_tables.enabled, false, (checked && n >= 0) ? n : -1, 0, worker, false, -1, &threats, false, depth);
    if (!picker.ensure(0)) return checked ? -core::MATE_VALUE + ply : core::DRAW_VALUE;

    int orig_alpha = alpha;
    int best_score = -core::INF;
    core::Move best_move = core::NO_MOVE;
    int quiets_tried = 0;
    core::Move* quiets_tried_list = move_frame.quiets();
    int captures_tried = 0;
    core::Move captures_tried_list[32];
    const int eval_swing = (ply > 0 && ply < core::MAX_PLY && worker.rfs_raw_valid[ply - 1] && !checked) ? std::abs(static_eval + worker.rfs_raw_eval[ply - 1]) : 40;
    const int enemy_king = king_sq.sq[white ? 1 : 0];
    const bool tt_capture = !core::is_null(tt_move) && (tt_move.is_capture || tt_move.promo != 0);
    int moves_searched = 0;

    for (int i = 0; picker.ensure(i); ++i) {
        core::Move& m = picker.at(i);
        if (is_excluded && m == excluded_move) continue;
        if (ply == 0) {
            if (__builtin_expect(worker.root_filter_count > 0, 0)) {
                bool allowed = false;
                for (int fi = 0; fi < worker.root_filter_count; ++fi)
                    if (worker.root_filter_ptr[fi] == m) { allowed = true; break; }
                if (!allowed) continue;
            }
            if (__builtin_expect(worker.root_exclude_count > 0, 0)) {
                bool skipped = false;
                for (int ei = 0; ei < worker.root_exclude_count; ++ei)
                    if (worker.root_exclude_moves[ei] == m) { skipped = true; break; }
                if (skipped) continue;
            }
        }
        if (core::is_null(best_move)) best_move = m;
        const bool is_quiet = !m.is_capture && m.promo == 0;
        const int moved_piece_peek = board[m.from];
        const int moved_type = std::abs(moved_piece_peek);
        const int move_count = moves_searched + 1;
        const long long root_nodes_before = (ply == 0) ? worker.nodes : 0;

        int stat_score = 0;
        int8_t known_gives_check = -1;
        int8_t known_attacks_higher = -1;
        auto is_attacks_higher = [&]() -> bool {
            if (known_attacks_higher < 0) {
                known_attacks_higher = (is_quiet && quiet_attacks_higher_enemy(white, m, moved_type, eval_state)) ? 1 : 0;
            }
            return known_attacks_higher != 0;
        };
        int lmr_r_base = 0;
        int lmr_r_1024 = 0;
        int lmr_depth = depth - 1;
        if (moves_searched > 0) {
            if (is_quiet) {
                threats.ensure(white, eval_state);
                const uint64_t tmask = threats.mask_for(moved_type);
                const int from_th = static_cast<int>((tmask >> m.from) & 1ULL);
                const int to_th = static_cast<int>((tmask >> m.to) & 1ULL);
                stat_score = worker.history[white ? 0 : 1][m.from][m.to]
                           + SC.continuation_bonus(get_cont_hist_score(board, ply, prev_move, moved_type, m.to, worker))
                           + static_cast<int>(worker.threat_hist[white ? 0 : 1][from_th][to_th][m.from][m.to])
                           + (ply < 4 ? static_cast<int>(worker.low_ply_history[ply][m.from][m.to]) : 0);
                lmr_r_1024 = lmr_table_1024[std::min(depth, 63)][std::min(move_count, 63)];
                lmr_r_base = (lmr_r_1024 + 512) >> 10;
                const int r_fp = (lmr_r_1024 - std::clamp(stat_score / 14, -2048, 2048) + 512) >> 10;
                lmr_depth = std::max(0, depth - 1 - std::clamp(r_fp, 0, std::max(0, depth - 2)));
            }

            if (!is_pv && !checked && best_score > -core::TB_WIN_THRESHOLD) {
                bool pruned = false;
                if (is_quiet) {
                    const bool is_pawn_threat = (moved_type == core::PAWN) && is_attacks_higher();
                    if (SC.lmp_gate && depth <= 8 && !is_pawn_threat &&
                        quiets_tried >= std::max(1, SC.lmp_limit[depth] / (improving ? 1 : 2))) {
                        pruned = true;
                    } else if (SC.fut_gate && lmr_depth <= SC.fut_max_depth) {
                        const int fut_margin = SC.fut_gap[std::clamp(lmr_depth, 0, 40)] + 80
                                             + (is_attacks_higher() ? 140 : 0);
                        if (static_cast<int64_t>(static_eval) + fut_margin <= alpha) {
                            pruned = true;
                        }
                    }
                    if (!pruned && lmr_depth <= 4 && stat_score < -2800 * std::max(1, lmr_depth) && !is_pawn_threat) {
                        pruned = true;
                    }
                    if (!pruned && SC.see_prune_gate && depth <= SC.see_prune_max_depth && lmr_depth <= 3 && moved_type != core::KING && !is_attacks_higher()) {
                        const int quiet_see_margin = -40 * std::max(1, lmr_depth) * std::max(1, lmr_depth);
                        if (-core::PIECE_VALUES[moved_type] < quiet_see_margin &&
                            !core::static_exchange_ge(board, m, white, eval_state, quiet_see_margin)) {
                            pruned = true;
                        }
                    }
                } else {
                    if (m.is_capture && !m.promo && m.score < -900000 && depth <= 8
                        && static_cast<int64_t>(static_eval) + 84 * depth + 24 <= alpha) {
                        pruned = true;
                    }
                    if (!pruned && SC.see_prune_gate && depth <= SC.see_prune_max_depth && m.is_capture && !m.promo && m.score < 0) {
                        const int victim = (m.flags == core::MOVE_EN_PASSANT) ? core::PAWN : std::abs(board[m.to]);
                        int capt_hist = 0;
                        if (moved_type >= 1 && moved_type <= 6 && victim >= 1 && victim <= 6) {
                            capt_hist = worker.capture_history[moved_type][m.to][victim];
                        }
                        const int see_margin = std::max(0, 177 * depth + (capt_hist * 34 / 1024));
                        const int see_val = m.score + 1000000 - capt_hist;
                        if (see_val < -see_margin) pruned = true;
                    }
                }
                if (pruned) {
                    if (!check_info.gives_check(white, m, moved_type, enemy_king, eval_state)) continue;
                    known_gives_check = 1;
                }
            }
        }

        const bool need_quiet_lmr = SC.lmr_gate && moves_searched > 0 && is_quiet && !checked
            && depth >= SC.lmr_min_depth
            && move_count >= (is_pv ? SC.lmr_min_move_pv : SC.lmr_min_move_nonpv);
        const bool need_capt_lmr = SC.lmr_gate && moves_searched > 0 && !is_pv && !checked
            && m.is_capture && !m.promo && depth >= 3 && move_count >= 2;
        const bool gives_check = (need_quiet_lmr || need_capt_lmr)
            ? (known_gives_check >= 0 ? (known_gives_check != 0)
                                      : check_info.gives_check(white, m, moved_type, enemy_king, eval_state))
            : false;

        const bool push7_ext = !checked && !is_excluded && depth >= 4
            && moved_type == core::PAWN && !m.promo
            && ((m.to >> 3) == (white ? 6 : 1))
            && (m.score >= 1000000 || core::static_exchange_ge(board, m, white, eval_state, 0));

        int captured, moved_piece;
        uint64_t nh = core::make_move(board, m, white, hash, captured, moved_piece);
        KingSq nk = updated_king_sq(king_sq, white, moved_piece_peek, m.to);
        int new_halfmove = (m.is_capture || moved_type == core::PAWN) ? 0 : halfmove_clock + 1;
        int new_castling = core::updated_castling_rights(castling_rights, m, moved_type, white);
        int new_ep = core::updated_ep_square(ep_square, m, moved_type);

        prefetch_tt_key(core::tt_legal_hash(nh, new_castling, new_ep), worker);
        core::TeslaMoveGuard eval_guard(eval_state, m, moved_piece, captured, true);

        if (is_quiet) {
            if (quiets_tried < core::MAX_MOVES) quiets_tried_list[quiets_tried] = m;
            quiets_tried++;
        } else if (m.is_capture) {
            if (captures_tried < 32) captures_tried_list[captures_tried] = m;
            captures_tried++;
        }

        int extension = (checked || push7_ext) ? 1 : 0;
        if (m == tt_move) {
            if (singular_candidate)
                extension = std::max(extension, singular_extension);
            else if (singular_extension < 0 && !checked)
                extension = -1;
        }

        if (ply >= 0 && ply < core::MAX_PLY) {
            worker.ply_moved_type[ply] = static_cast<uint8_t>(moved_type);
            worker.ply_to[ply] = static_cast<uint8_t>(m.to);
            worker.ply_move_count[ply] = static_cast<uint16_t>(move_count);
            worker.double_extensions[ply + 1] = worker.double_extensions[ply] + (extension >= 2 ? 1 : 0);
        }

        int new_depth = depth - 1 + extension;
        int score;

        if (moves_searched++ == 0) {
            score = -negamax(board, new_depth, -beta, -alpha, ply + 1, !white, nh,
                              new_halfmove, nk, m, true, new_castling, new_ep, eval_state, worker,
                              is_pv ? false : !cutNode);
        } else {
            int reduction = 0;
            if (SC.lmr_gate && depth >= SC.lmr_min_depth && move_count >= (is_pv ? SC.lmr_min_move_pv : SC.lmr_min_move_nonpv) && is_quiet && !checked && !gives_check) {
                const bool is_wave_turbulent = (eval_swing > 130);
                const bool is_wave_quiescent = (!is_wave_turbulent && eval_swing < 28);
                int r1024 = lmr_r_1024;
                r1024 -= std::clamp((stat_score * 1024) / 8192, -2560, 2048);
                if (!is_pv)                 r1024 += 1024;
                if (!improving)             r1024 += 1024;
                if (tt_capture)             r1024 += 1024;
                if (cutNode)                r1024 += (tt_pv ? 1024 : 2048);
                if (tt_pv)                  r1024 -= 1024;
                if (ply + 1 < core::MAX_PLY && worker.cutoff_count[ply + 1] > 2) r1024 += 1024;
                if (is_wave_turbulent)      r1024 -= 1024;
                else if (is_wave_quiescent) r1024 += 1024;
                if (is_attacks_higher())    r1024 -= (moved_type == core::PAWN ? 1536 : 768);
                if (__builtin_expect((core::g_use_root_neural_policy || core::g_use_neural_policy) && ply == 0, 0)) {
                    int idx = (m.from << 6) | m.to;
                    const float* pol = core::g_use_root_neural_policy ? core::g_root_neural_policy : core::g_neural_policy;
                    float pol_v = pol[idx];
                    r1024 -= std::clamp(static_cast<int>(pol_v * 768.0f), -1536, 1024);
                    if (core::g_use_root_lmr_tail && core::g_root_prob_valid && move_count >= 6 && core::g_root_prob[idx] < 0.005f) {
                        r1024 += 1024;
                    }
                }
                reduction = std::clamp((r1024 + 512) >> 10, 0, depth - 2);
            } else if (SC.lmr_gate && !is_pv && !checked && !gives_check && m.is_capture && !m.promo && depth >= 3 && move_count >= 2) {
                const int tbl_1024 = lmr_table_1024[std::min(depth, 63)][std::min(move_count, 63)];
                const int cap_victim = (m.flags == core::MOVE_EN_PASSANT) ? core::PAWN : std::abs(captured);
                const int cap_hist = (moved_type >= 1 && moved_type <= 6 && cap_victim >= 1 && cap_victim <= 6)
                    ? worker.capture_history[moved_type][m.to][cap_victim] : 0;
                if (m.score < 1000000) {
                    int r1024 = tbl_1024 / 2 + (cutNode ? 1024 : 0) + (!improving ? 1024 : 0)
                              - std::clamp(cap_hist / 8, -1024, 1024);
                    reduction = std::clamp((r1024 + 512) >> 10, 0, depth - 2);
                } else if (depth >= 4 && move_count >= 5) {
                    int r1024 = tbl_1024 / 3 + (cutNode ? 1024 : 0)
                              - std::clamp(cap_hist / 10, -1024, 1024);
                    reduction = std::clamp((r1024 + 512) >> 10, 0, depth - 2);
                }
            }

            if (ply >= 0 && ply < core::MAX_PLY) worker.ply_reduction[ply] = reduction;
            score = -negamax(board, new_depth - reduction, -alpha - 1, -alpha, ply + 1, !white,
                              nh, new_halfmove, nk, m, true, new_castling, new_ep, eval_state, worker, true);
            if (ply >= 0 && ply < core::MAX_PLY) worker.ply_reduction[ply] = 0;
            if (reduction > 0 && score > alpha && !worker.stop) {
                const int ref_score = std::max(alpha, best_score);
                int res_depth = new_depth;
                if (score > ref_score + 45) res_depth = new_depth + 1;
                else if (score < ref_score + new_depth) res_depth = std::max(1, new_depth - 1);
                score = -negamax(board, res_depth, -alpha - 1, -alpha, ply + 1, !white,
                                  nh, new_halfmove, nk, m, true, new_castling, new_ep, eval_state, worker, !cutNode);
            }
            if (score > alpha && score < beta && !worker.stop)
                score = -negamax(board, new_depth, -beta, -alpha, ply + 1, !white,
                                  nh, new_halfmove, nk, m, true, new_castling, new_ep, eval_state, worker, false);
        }

        core::unmake_move(board, m, captured, moved_piece);
        if (ply == 0) worker.root_move_nodes[m.from][m.to] += (worker.nodes - root_nodes_before);
        if (worker.stop) return alpha;

        if (score > best_score) { best_score = score; best_move = m; }
        if (score > alpha) {
            alpha = score;
            if (is_pv && ply >= 0 && ply < core::MAX_PLY) {
                worker.worker_pv.moves[ply][ply] = m;
                const int child_len = std::clamp(worker.worker_pv.length[ply + 1], ply + 1, core::MAX_PLY);
                for (int next_ply = ply + 1; next_ply < child_len; ++next_ply) {
                    worker.worker_pv.moves[ply][next_ply] = worker.worker_pv.moves[ply + 1][next_ply];
                }
                worker.worker_pv.length[ply] = child_len;
            }
        }
        if (alpha >= beta) {
            if (ply >= 0 && ply < core::MAX_PLY) ++worker.cutoff_count[ply];
            if (is_quiet) {
                const int bonus = stat_bonus(depth);
                threats.ensure(white, eval_state);
                update_killer(ply, m, worker);
                update_counter(prev_move, m, worker);
                update_quiet_histories(board, white, ply, prev_move, m, moved_type, bonus, worker, &threats);
                if (SC.history_malus_gate) {
                    for (int k = 0; k < quiets_tried - 1; ++k) {
                        const core::Move& qm = quiets_tried_list[k];
                        update_quiet_histories(board, white, ply, prev_move, qm, std::abs(board[qm.from]), -bonus, worker, &threats);
                    }
                }
            } else if (m.is_capture) {
                int victim_type = (m.flags == core::MOVE_EN_PASSANT) ? core::PAWN : std::abs(board[m.to]);
                update_capture_history(moved_type, m.to, victim_type, depth, worker);
                for (int k = 0; k < captures_tried - 1; ++k) {
                    const core::Move& cm = captures_tried_list[k];
                    int cm_moved = std::abs(board[cm.from]);
                    int cm_victim = (cm.flags == core::MOVE_EN_PASSANT) ? core::PAWN : std::abs(board[cm.to]);
                    apply_capture_history_malus(cm_moved, cm.to, cm_victim, depth, worker);
                }
            }
            break;
        }
    }

    if (is_excluded && best_score == -core::INF) return alpha;
    bool tb_clamped_low = false;
    bool tb_clamped_high = false;
    if (best_score < tb_min) { best_score = tb_min; tb_clamped_low = true; }
    if (best_score > tb_max) { best_score = tb_max; tb_clamped_high = true; }
    uint8_t flag = (best_score <= orig_alpha) ? BOUND_UPPER
                 : (best_score >= beta)       ? BOUND_LOWER
                 : tb_clamped_high            ? BOUND_UPPER
                 : tb_clamped_low             ? BOUND_LOWER
                                              : BOUND_EXACT;

    // Fail-Low bonus to opponent's prior defensive move
    if (ply > 0 && flag == BOUND_UPPER && (cutNode || is_pv) && !core::is_null(prev_move)) {
        if (!prev_move.is_capture && prev_move.promo == 0) {
            const int def_bonus = stat_bonus(depth) / 2;
            add_hist_gravity(worker.history[!white ? 0 : 1][prev_move.from][prev_move.to], def_bonus);
            if (ply - 1 < 4) {
                add_hist_gravity_i16(worker.low_ply_history[ply - 1][prev_move.from][prev_move.to], def_bonus);
            }
            if (SC.conthist_gate && ply >= 2) {
                const uint8_t pt1 = worker.ply_moved_type[ply - 1];
                const uint8_t pt2 = worker.ply_moved_type[ply - 2];
                if (pt1 >= 1 && pt1 <= 6 && pt2 >= 1 && pt2 <= 6) {
                    add_hist_gravity_i16(worker.cont_hist[pt2][worker.ply_to[ply - 2]][pt1][prev_move.to], def_bonus);
                }
            }
        }
    }

    if (!is_excluded && !(ply == 0 && worker.root_exclude_count > 0)) {
        tt_store(tt_key, depth, best_score, flag, best_move, ply,
                 (checked || raw_eval_lazy) ? TTEntry::NO_STATIC_EVAL : raw_eval,
                 worker, tt_pv);
    }

    if (SC.correction_gate && !checked && !raw_eval_lazy && !raw_eval_small && std::abs(best_score) < core::TB_WIN_THRESHOLD
        && (best_move.is_capture == 0 && best_move.promo == 0)
        && !(flag == BOUND_UPPER && best_score >= static_eval)
        && !(flag == BOUND_LOWER && best_score <= static_eval)) {
        update_multi_correction(white, ply, eval_state, best_score - raw_eval, depth,
                                SC.correction_max, SC.correction_learn_depth_cap, worker);
    }

    if (ply == 0) worker.root_best_move = best_move;
    return best_score;
}

// =============================== Root Search Single Worker ====================
int search_root_single(int board[64], int max_depth, bool white, long long time_limit_ms,
                       long long node_limit, int castling_rights, int ep_square, int start_halfmove,
                       core::Move& out_best, int& out_score) {
    reset_search_diagnostics();
    g_nodes = 0; g_search_calls = g_qnodes = g_eval_calls = g_tt_eval_hits = 0; g_stop = false;
    tesla_search_scratch.seldepth = 0;
    if (g_smp_role == 0) g_last_seldepth = 0;
    g_start_time = std::chrono::steady_clock::now();
    g_time_limit_ms = time_limit_ms;
    g_node_limit = node_limit;
    if (tesla_search_scratch.ordering_epoch != g_ordering_epoch.load(std::memory_order_acquire)) {
        reset_ordering_tables();
    } else {
        age_history();
    }

    KingSq king_sq{ {core::find_king(board, true), core::find_king(board, false)} };
    uint64_t root_hash = core::compute_hash(board, white);
    core::TeslaPosition eval_state(board);

    core::Move all_roots[core::MAX_MOVES];
    const int all_root_count = core::generate_legal_moves_fast(
        board, white, all_roots, king_sq.sq[white ? 0 : 1], castling_rights, ep_square, eval_state
    );
    if (all_root_count <= 0) {
        out_best = core::NO_MOVE;
        out_score = 0;
        if (g_smp_role == 0) g_last_pv_len = 0;
        return 0;
    }

    // Top 1 (Root-to-History Seeding): gently seed ply==2 quiet history from BigNet root logits (zero search-loop cost)
    if (core::g_use_root_history_seed && core::g_use_root_neural_policy && core::g_lfnn_scale_pct > 0) {
        const float seed_scale = 3.0f * static_cast<float>(core::g_lfnn_scale_pct);
        for (int i = 0; i < all_root_count; ++i) {
            const core::Move& rm = all_roots[i];
            if (rm.is_capture || rm.promo != 0) continue;
            const int idx = (rm.from << 6) | rm.to;
            const int seed = std::clamp(static_cast<int>(core::g_root_neural_policy[idx] * seed_scale), -400, 600);
            if (seed != 0) {
                add_hist_gravity_i16(tesla_search_scratch.low_ply_history[2][rm.from][rm.to], seed, HIST_MAX);
            }
        }
    }

    core::Move allowed_roots[core::MAX_MOVES];
    int allowed_count = 0;
    if (!g_searchmoves_filter.empty()) {
        for (int i = 0; i < all_root_count; ++i) {
            for (const auto& f : g_searchmoves_filter) {
                if (all_roots[i] == f) {
                    allowed_roots[allowed_count++] = all_roots[i];
                    break;
                }
            }
        }
    } else if (g_search_multipv <= 1 && !g_tb_root_filter.empty()) {
        for (int i = 0; i < all_root_count; ++i) {
            for (const auto& f : g_tb_root_filter) {
                if (all_roots[i] == f) {
                    allowed_roots[allowed_count++] = all_roots[i];
                    break;
                }
            }
        }
    }

    struct RootFilterGuard {
        core::TeslaSearchScratch& w;
        ~RootFilterGuard() {
            w.root_filter_ptr = nullptr;
            w.root_filter_count = 0;
            w.root_exclude_count = 0;
        }
    } filter_guard{tesla_search_scratch};

    if (allowed_count > 0) {
        tesla_search_scratch.root_filter_ptr = allowed_roots;
        tesla_search_scratch.root_filter_count = allowed_count;
    } else {
        tesla_search_scratch.root_filter_ptr = nullptr;
        tesla_search_scratch.root_filter_count = 0;
    }
    const int root_legal_count = (allowed_count > 0) ? allowed_count : all_root_count;
    const int requested_pvs = std::clamp(g_search_multipv, 1, std::min(32, root_legal_count));
    const int num_pvs = (g_smp_role == 0 || (requested_pvs > 1 && (g_smp_role % 3) != 0))
        ? requested_pvs
        : 1;

    core::Move best_move = core::NO_MOVE;
    core::Move prev_iter_best = core::NO_MOVE;
    int best_move_stability = 0;
    int best_score = 0;
    int prev_score = 0;
    int avg_score = 0;
    tesla_search_scratch.optimism[0] = 0;
    tesla_search_scratch.optimism[1] = 0;
    int prev_pv_scores[32]{};
    int base_window = std::max(1, SC.aspiration_window);
    int previous_swing = 0, older_swing = 0;

    core::Move completed_pv[core::MAX_PLY + 2]{};
    int completed_pv_len = 0;

    auto emit_uci_line = [&](int d, int sd, int mpv, int sc, int bnd, const core::Move* pv_moves, int pv_len) {
        if (g_smp_role != 0 || !g_uci_info_cb) return;
        TeslaUciInfo ui{};
        ui.depth = d;
        ui.seldepth = std::max(d, sd);
        ui.multipv = mpv;
        ui.score = sc;
        ui.bound = bnd;
        long long cur_nodes = g_nodes;
        if (g_smp_context) {
            for (int wi = 1; wi < g_smp_context->worker_count; ++wi)
                cur_nodes += g_smp_context->worker_nodes[wi].v.load(std::memory_order_relaxed);
        }
        const auto now_tp = std::chrono::steady_clock::now();
        const long long ms = std::max(1LL, std::chrono::duration_cast<std::chrono::milliseconds>(now_tp - g_start_time).count());
        ui.nodes = cur_nodes;
        ui.time_ms = ms;
        ui.nps = (cur_nodes * 1000LL) / ms;
        ui.hashfull = tt_hashfull_permille();
        long long cur_tbhits = tesla_search_scratch.tb_hits;
        if (g_smp_context) {
            for (int wi = 1; wi < g_smp_context->worker_count; ++wi)
                cur_tbhits += g_smp_context->worker_tb_hits[wi].v.load(std::memory_order_relaxed);
        }
        if (!g_tb_root_filter.empty()) ++cur_tbhits;
        g_last_tbhits.store(cur_tbhits, std::memory_order_relaxed);
        ui.pv_len = std::clamp(pv_len, 0, 128);
        for (int k = 0; k < ui.pv_len; ++k) {
            ui.pv_from[k] = pv_moves[k].from;
            ui.pv_to[k] = pv_moves[k].to;
            ui.pv_promo[k] = pv_moves[k].promo;
        }
        g_uci_info_cb(&ui, g_uci_info_user);
    };

    static constexpr int SMP_SKIP_SIZE[20]  = {1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4};
    static constexpr int SMP_SKIP_PHASE[20] = {0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 6, 7};

    for (int depth = 1; depth <= max_depth; ++depth) {
        core::tesla_search_scratch.cutoff_count[0] = core::tesla_search_scratch.cutoff_count[1] = 0;
        if (g_eval_optimism > 0 && depth >= 2 && std::abs(avg_score) < core::TB_WIN_THRESHOLD) {
            const int a = std::clamp(avg_score, -600, 600);
            const int opt = (120 * a * g_eval_optimism) / (100 * (std::abs(a) + 180));
            const int us = white ? 0 : 1;
            tesla_search_scratch.optimism[us] = opt;
            tesla_search_scratch.optimism[us ^ 1] = -opt;
        } else {
            tesla_search_scratch.optimism[0] = 0;
            tesla_search_scratch.optimism[1] = 0;
        }
        if (g_smp_role > 0 && depth > 1 && depth < max_depth) {
            const int si = (g_smp_role - 1) % 20;
            const int cohort = (g_smp_role - 1) / 20;
            if (((depth + SMP_SKIP_PHASE[si] + cohort) / SMP_SKIP_SIZE[si]) & 1) continue;
        }
        g_smp_minimum_iteration = (depth == 1);
        g_rfs_iteration = depth;
        g_root_best_move = core::NO_MOVE;
        tesla_search_scratch.root_exclude_count = 0;
        tesla_search_scratch.seldepth = depth;
        int asp_fail_lows = 0;

        if (num_pvs == 1) {
            int window = base_window;
            if (g_phase_aspiration_enabled && depth > 2 && std::abs(prev_score) < core::TB_WIN_THRESHOLD) {
                window = g_phase_aspiration_tables.window(previous_swing, older_swing);
                if (window > base_window) ++g_phase_aspiration_widened;
            }
            // Timeline 4 Bipolar: widen Phase Aspiration ONLY on genuine two-pole tension or chaotic tactical crossroads
            if ((core::g_bipolar_wiring_mask & 8) && core::g_root_bipolar_active && depth > 2
                && (core::g_root_bipolar_tension
                    || (core::g_root_top1_prob <= 0.25f && core::g_root_bipolar_alpha >= 0.38f))) {
                window += 8;
            }
            if (g_smp_role > 0) {
                window += (g_smp_role % 12) * 3;
            }
            int alpha, beta;
            if (depth <= 2 || std::abs(prev_score) >= core::TB_WIN_THRESHOLD) { alpha = -core::INF; beta = core::INF; }
            else { alpha = std::max(-core::INF, prev_score - window); beta = std::min(core::INF, prev_score + window); }

            long long saved_time = g_time_limit_ms, saved_nodes = g_node_limit;
            if (depth == 1) { g_time_limit_ms = -1; g_node_limit = -1; }

            int score;
            int asp_retries = 0;
            while (true) {
                score = negamax(board, depth, alpha, beta, 0, white, root_hash, start_halfmove, king_sq, core::NO_MOVE, true,
                                castling_rights, ep_square, eval_state, tesla_search_scratch);
                if (g_stop) break;
                if (score <= alpha) {
                    ++g_phase_aspiration_retry;
                    ++asp_fail_lows;
                    if (++asp_retries >= 3 || window >= 1000) { alpha = -core::INF; beta = core::INF; }
                    else { window *= 2; alpha = std::max(-core::INF, alpha - window); }
                    continue;
                }
                if (score >= beta) {
                    ++g_phase_aspiration_retry;
                    if (++asp_retries >= 3 || window >= 1000) { alpha = -core::INF; beta = core::INF; }
                    else { window *= 2; beta = std::min(core::INF, beta + window); }
                    continue;
                }
                break;
            }

            if (depth == 1) {
                g_time_limit_ms = saved_time; g_node_limit = saved_nodes;
                if (g_smp_context && g_smp_role == 0) g_smp_context->budget_enabled.store(true, std::memory_order_relaxed);
            }
            g_smp_minimum_iteration = false;

            if (g_stop && depth > 1) break;
            g_last_completed_depth = depth;
            g_last_root_score = score;
            if (g_smp_role == 0) g_last_seldepth = std::max(depth, tesla_search_scratch.seldepth);
            older_swing = previous_swing;
            previous_swing = score - prev_score;
            prev_score = score;
            if (std::abs(score) < core::TB_WIN_THRESHOLD) {
                avg_score = (depth == 1) ? score : (avg_score * 3 + score * 5) / 8;
            }
            best_score = score;
            if (!core::is_null(g_root_best_move)) {
                best_move = g_root_best_move;
                if (best_move == prev_iter_best) ++best_move_stability;
                else { prev_iter_best = best_move; best_move_stability = 0; }
            }

            if (g_worker_pv.length[0] > 0) {
                completed_pv_len = std::min(g_worker_pv.length[0], core::MAX_PLY);
                for (int k = 0; k < completed_pv_len; ++k) completed_pv[k] = g_worker_pv.moves[0][k];
            } else if (!core::is_null(best_move)) {
                completed_pv_len = 1;
                completed_pv[0] = best_move;
            }
            if (g_smp_role == 0 && completed_pv_len > 0) {
                g_last_pv_len = completed_pv_len;
                for (int k = 0; k < g_last_pv_len; ++k) g_last_pv[k] = completed_pv[k];
            }
            emit_uci_line(depth, g_last_seldepth, 1, best_score, 0, completed_pv, completed_pv_len);
        } else {
            struct RootLine {
                core::Move move = core::NO_MOVE;
                int score = -core::INF;
                int seldepth = 0;
                int pv_len = 0;
                core::Move pv[core::MAX_PLY + 2]{};
            };
            RootLine iter_lines[32]{};
            int done_pvs = 0;

            long long saved_time = g_time_limit_ms, saved_nodes = g_node_limit;
            if (depth == 1) { g_time_limit_ms = -1; g_node_limit = -1; }

            for (int pv_i = 0; pv_i < num_pvs; ++pv_i) {
                core::tesla_search_scratch.cutoff_count[0] = core::tesla_search_scratch.cutoff_count[1] = 0;
                g_worker_pv.length[0] = 0;
                g_root_best_move = core::NO_MOVE;

                int window = std::max(base_window, 25);
                if (g_smp_role > 0) {
                    window += (g_smp_role % 8) * 4;
                }
                int alpha, beta;
                if (depth <= 2 || std::abs(prev_pv_scores[pv_i]) >= core::TB_WIN_THRESHOLD) {
                    alpha = -core::INF; beta = core::INF;
                } else {
                    alpha = std::max(-core::INF, prev_pv_scores[pv_i] - window);
                    beta = std::min(core::INF, prev_pv_scores[pv_i] + window);
                }
                int sc = 0;
                int asp_retries = 0;
                while (true) {
                    sc = negamax(board, depth, alpha, beta, 0, white, root_hash, start_halfmove, king_sq,
                                 core::NO_MOVE, true, castling_rights, ep_square, eval_state, tesla_search_scratch);
                    if (g_stop) break;
                    if (sc <= alpha) {
                        if (++asp_retries >= 2 || window >= 800) { alpha = -core::INF; beta = core::INF; }
                        else { window *= 3; alpha = std::max(-core::INF, alpha - window); }
                        continue;
                    }
                    if (sc >= beta) {
                        if (++asp_retries >= 2 || window >= 800) { alpha = -core::INF; beta = core::INF; }
                        else { window *= 3; beta = std::min(core::INF, beta + window); }
                        continue;
                    }
                    break;
                }
                if (g_stop) break;

                core::Move lm = !core::is_null(g_root_best_move)
                    ? g_root_best_move
                    : (g_worker_pv.length[0] > 0 ? g_worker_pv.moves[0][0] : core::NO_MOVE);
                if (core::is_null(lm)) break;

                RootLine& rl = iter_lines[done_pvs];
                rl.move = lm;
                rl.score = sc;
                rl.seldepth = std::max(depth, tesla_search_scratch.seldepth);
                rl.pv_len = std::min(g_worker_pv.length[0], core::MAX_PLY);
                for (int k = 0; k < rl.pv_len; ++k) rl.pv[k] = g_worker_pv.moves[0][k];
                if (rl.pv_len == 0) { rl.pv[0] = lm; rl.pv_len = 1; }
                ++done_pvs;
                tesla_search_scratch.root_exclude_moves[tesla_search_scratch.root_exclude_count++] = lm;
            }
            tesla_search_scratch.root_exclude_count = 0;

            if (depth == 1) {
                g_time_limit_ms = saved_time; g_node_limit = saved_nodes;
                if (g_smp_context && g_smp_role == 0) g_smp_context->budget_enabled.store(true, std::memory_order_relaxed);
            }
            g_smp_minimum_iteration = false;

            if (g_stop && depth > 1) break;
            if (done_pvs == 0) break;

            std::stable_sort(iter_lines, iter_lines + done_pvs,
                             [](const RootLine& a, const RootLine& b) { return a.score > b.score; });

            for (int k = 0; k < done_pvs; ++k) prev_pv_scores[k] = iter_lines[k].score;
            best_move = iter_lines[0].move;
            best_score = iter_lines[0].score;
            older_swing = previous_swing;
            previous_swing = best_score - prev_score;
            prev_score = best_score;
            if (best_move == prev_iter_best) ++best_move_stability;
            else { prev_iter_best = best_move; best_move_stability = 0; }

            completed_pv_len = iter_lines[0].pv_len;
            for (int k = 0; k < completed_pv_len; ++k) completed_pv[k] = iter_lines[0].pv[k];
            g_last_completed_depth = depth;
            g_last_root_score = best_score;
            g_last_seldepth = iter_lines[0].seldepth;
            g_last_pv_len = completed_pv_len;
            for (int k = 0; k < g_last_pv_len; ++k) g_last_pv[k] = completed_pv[k];

            for (int k = 0; k < done_pvs; ++k) {
                emit_uci_line(depth, iter_lines[k].seldepth, k + 1, iter_lines[k].score, 0,
                              iter_lines[k].pv, iter_lines[k].pv_len);
            }
        }

        if (g_stop) break;

        const long long live_hard_lim = g_live_time_limit_ms.load(std::memory_order_acquire);
        const long long live_soft_lim = g_live_soft_time_limit_ms.load(std::memory_order_acquire);
        const long long eff_hard_ms = (live_hard_lim >= 0) ? live_hard_lim : time_limit_ms;
        const long long eff_soft_ms = (live_soft_lim >= 0) ? live_soft_lim : eff_hard_ms;
        if (!g_ponder_mode.load(std::memory_order_relaxed) && eff_hard_ms > 0 && node_limit < 0 && g_smp_role == 0) {
            if (num_pvs == 1 && (root_legal_count <= 1 || std::abs(best_score) >= core::MATE_THRESHOLD)) {
                if (g_smp_context) g_smp_context->stop.store(true, std::memory_order_relaxed);
                break;
            }
            if (depth >= 4) {
                const long long org = g_live_clock_origin_ns.load(std::memory_order_acquire);
                const auto clock_start = (live_hard_lim >= 0 && org > 0)
                    ? std::chrono::steady_clock::time_point(std::chrono::steady_clock::duration(org))
                    : g_start_time;
                const long long elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - clock_start
                ).count();

                // Soft / Hard Time Manager:
                // - Scales down toward ~0.45x eff_soft_ms on rock-steady locked bestmoves
                // - Extends up to ~2.25x eff_soft_ms (bounded strictly < eff_hard_ms) on score drops, fail-lows, or bestmove flips
                double soft_mult = 1.0;
                const bool smart_tm = core::g_use_smart_tm;
                if (smart_tm) {
                    // Signal 3: Stability with safer floor (no 1.32x panic on trivial <20 cp swaps)
                    if (best_move_stability >= 6 && depth >= 10) {
                        soft_mult = 0.65;
                    } else if (best_move_stability >= 4 && depth >= 7) {
                        soft_mult = 0.74;
                    } else if (best_move_stability >= 2 && depth >= 5) {
                        soft_mult = 0.86;
                    } else if (best_move_stability == 1) {
                        soft_mult = 1.00;
                    } else {
                        soft_mult = (previous_swing <= -20 || std::abs(previous_swing) >= 25) ? 1.24 : 1.06;
                    }

                    // Signal 1: bestMoveNodeFraction (explicit forced/split cutoffs at depth >= 7)
                    double root_frac = 0.5;
                    if (!core::is_null(best_move) && g_nodes > 0) {
                        root_frac = double(tesla_search_scratch.root_move_nodes[best_move.from][best_move.to]) / double(g_nodes);
                        double node_mult = 1.0;
                        if (depth >= 7) {
                            if (root_frac > 0.85) {
                                node_mult = 0.70;
                            } else if (root_frac < 0.45) {
                                node_mult = std::clamp(1.36 + (0.45 - root_frac) * 0.75, 1.35, 1.60);
                            } else {
                                node_mult = std::clamp(1.28 - 0.65 * root_frac, 0.72, 1.25);
                            }
                        } else {
                            node_mult = std::clamp(1.28 - 0.65 * root_frac, 0.72, 1.25);
                        }
                        soft_mult *= node_mult;
                    }

                    // Signal 4: Policy-Search Agreement (OLD_HQ p0_max & p0_gap)
                    bool agrees_top1 = false;
                    if ((core::g_bipolar_wiring_mask & 1) && core::g_root_bipolar_active && !core::is_null(best_move)) {
                        const int bm_idx = (best_move.from << 6) | best_move.to;
                        agrees_top1 = (bm_idx == core::g_root_top1_idx);
                        if (agrees_top1 && depth >= 8 && core::g_root_top1_prob >= 0.60f
                            && core::g_root_top1_gap >= 0.35f && !core::g_root_bipolar_tension) {
                            soft_mult *= 0.80;
                        } else if (agrees_top1 && core::g_root_top1_prob >= 0.45f
                                   && !core::g_root_bipolar_tension && core::g_root_bipolar_alpha < 0.36f) {
                            soft_mult *= 0.90;
                        } else if (!agrees_top1 && (core::g_root_bipolar_tension || core::g_root_top1_prob >= 0.35f)) {
                            soft_mult *= 1.18;
                            if (best_move_stability <= 3) {
                                soft_mult = std::max(soft_mult, 1.15);
                            }
                        } else if (core::g_root_top1_prob <= 0.25f
                                   && (core::g_root_bipolar_tension || core::g_root_bipolar_alpha >= 0.38f)) {
                            soft_mult *= 1.14;
                        }
                    }

                    // Signal 5: OppM1 Sharpness (filtered to avoid locking obvious recaptures / forced moves)
                    if (core::g_root_opp_valid && core::g_root_opp_max_prob >= 0.42f && !core::is_null(best_move)) {
                        const bool best_is_cap = (board[best_move.to] != core::EMPTY);
                        const bool forced_or_locked = (root_frac > 0.78) || (best_is_cap && best_move_stability >= 3)
                                                    || (best_move_stability >= 5 && agrees_top1 && core::g_root_top1_prob >= 0.60f);
                        if (!forced_or_locked) {
                            soft_mult = std::max(soft_mult, 1.00);
                        }
                    }

                    // Signal 2: Real Score Drop & Fail-Low (calibrated ceiling so clock doesn't drain)
                    if (previous_swing <= -80) {
                        const double sw_scale = std::min(1.42, 1.0 + (-previous_swing - 70) / 180.0);
                        soft_mult = std::max(soft_mult, 1.80) * sw_scale;
                    } else if (previous_swing <= -35) {
                        soft_mult = std::max(soft_mult, 1.50);
                    } else if (previous_swing <= -20 || std::abs(previous_swing) >= 45) {
                        soft_mult = std::max(soft_mult, 1.15);
                    }
                    if (asp_fail_lows > 0) {
                        soft_mult = std::max(soft_mult, 1.32 + 0.24 * std::min(3, asp_fail_lows));
                    }

                    soft_mult = std::clamp(soft_mult, 0.52, 2.50);
                } else {
                    if (best_move_stability >= 7 && depth >= 9) {
                        soft_mult = 0.56;
                    } else if (best_move_stability >= 4 && depth >= 7) {
                        soft_mult = 0.70;
                    } else if (best_move_stability >= 2 && depth >= 5) {
                        soft_mult = 0.85;
                    } else if (best_move_stability == 1) {
                        soft_mult = 1.00;
                    } else {
                        soft_mult = 1.32;
                    }

                    if (!core::is_null(best_move) && g_nodes > 0) {
                        const double frac = double(tesla_search_scratch.root_move_nodes[best_move.from][best_move.to]) / double(g_nodes);
                        const double node_mult = std::clamp(1.28 - 0.65 * frac, 0.72, 1.25);
                        soft_mult *= node_mult;
                    }

                    // Timeline 4 Bipolar Soft-Time Manager (zero-sum calibrated on p1_conf & true pole tension):
                    // Bank time on obvious unanimous moves; reinvest on neural-vs-search clashes & sharp tactical crossroads
                    if ((core::g_bipolar_wiring_mask & 1) && core::g_root_bipolar_active && !core::is_null(best_move)) {
                        const int bm_idx = (best_move.from << 6) | best_move.to;
                        const bool agrees_top1 = (bm_idx == core::g_root_top1_idx);
                        if (agrees_top1 && core::g_root_top1_prob >= 0.62f && !core::g_root_bipolar_tension) {
                            soft_mult *= 0.80;
                        } else if (agrees_top1 && core::g_root_top1_prob >= 0.45f
                                   && !core::g_root_bipolar_tension && core::g_root_bipolar_alpha < 0.36f) {
                            soft_mult *= 0.90;
                        } else if (!agrees_top1 && (core::g_root_bipolar_tension || core::g_root_top1_prob >= 0.35f)) {
                            soft_mult *= 1.18;
                        } else if (core::g_root_top1_prob <= 0.25f
                                   && (core::g_root_bipolar_tension || core::g_root_bipolar_alpha >= 0.38f)) {
                            soft_mult *= 1.14;
                        }
                    }

                    if (previous_swing <= -50) {
                        const double sw_scale = std::min(1.50, 1.0 + (-previous_swing - 40) / 160.0);
                        soft_mult = std::max(soft_mult, 1.38) * sw_scale;
                    } else if (previous_swing <= -20 || std::abs(previous_swing) >= 45) {
                        soft_mult = std::max(soft_mult, 1.18);
                    }
                    if (asp_fail_lows > 0) {
                        soft_mult = std::max(soft_mult, 1.20 + 0.18 * std::min(3, asp_fail_lows));
                    }

                    soft_mult = std::clamp(soft_mult, 0.45, 2.25);
                }
                if (eff_soft_ms >= eff_hard_ms) {
                    soft_mult = std::min(soft_mult, 1.0);
                }

                long long opt_limit_ms = static_cast<long long>(static_cast<double>(eff_soft_ms) * soft_mult);
                if (core::g_use_moves_left && eff_soft_ms < eff_hard_ms) {
                    const int tb_clean = g_root_tb_clean_moves.load(std::memory_order_relaxed);
                    if (tb_clean == 1) {
                        opt_limit_ms = std::min(eff_soft_ms, 20LL);
                    } else if (tb_clean > 1) {
                        opt_limit_ms = std::clamp(eff_soft_ms / 4, 25LL, 85LL);
                    } else if (core::g_root_moves_left_valid) {
                        const int pc = g_root_piece_count.load(std::memory_order_relaxed);
                        const double baseline_moves = std::clamp(12.0 + static_cast<double>(pc) * 1.10, 14.0, 48.0);
                        const double ref_moves = baseline_moves * 0.78;
                        const double tm_scale = std::clamp(
                            ref_moves / std::max(static_cast<double>(core::g_root_pred_moves_left), 12.0),
                            0.75, 1.35);
                        opt_limit_ms = static_cast<long long>(static_cast<double>(eff_soft_ms) * tm_scale * soft_mult);
                    }
                }
                if (eff_hard_ms > 12) {
                    opt_limit_ms = std::min(opt_limit_ms, eff_hard_ms - 8);
                } else {
                    opt_limit_ms = std::min(opt_limit_ms, eff_hard_ms);
                }

                if (elapsed_ms >= opt_limit_ms) {
                    if (g_smp_context) g_smp_context->stop.store(true, std::memory_order_relaxed);
                    break;
                }
            }
        }
    }

    if (completed_pv_len > 0) {
        g_worker_pv.length[0] = completed_pv_len;
        for (int k = 0; k < completed_pv_len; ++k) g_worker_pv.moves[0][k] = completed_pv[k];
    }
    out_best = best_move;
    out_score = best_score;
    return best_score;
}

// =============================== SMP Parallel Runner ==========================
struct TeslaSmpJob {
    TeslaSMPContext* context = nullptr;
    const int* root = nullptr;
    const std::vector<uint64_t>* history = nullptr;
    TeslaWorkerTotals* totals = nullptr;
    std::exception_ptr* errors = nullptr;
    int count = 1;
    int depth = 0;
    bool white = true;
    long long time_ms = 0;
    int rights = 0;
    int ep = 0;
    int clock = 0;
    bool allow_helpers = false;
    bool cache_enabled = true;
    uint64_t cache_epoch = 0;
    uint64_t ordering_epoch = 0;
};

struct TeslaSmpPool {
    std::mutex mtx;
    std::condition_variable cv_start;
    std::condition_variable cv_done;
    std::vector<std::thread> threads;
    const TeslaSmpJob* job = nullptr;
    uint64_t generation = 0;
    int active_helpers = 0;
    int pending = 0;
    bool shutting_down = false;

    std::vector<std::unique_ptr<core::TeslaEvalCache>> worker_eval_caches;
    std::vector<std::unique_ptr<core::TeslaMoveStorage>> worker_move_storages;

    TeslaSmpPool()
        : worker_eval_caches(MAX_SMP_THREADS),
          worker_move_storages(MAX_SMP_THREADS) {}

    void worker_loop(int worker) {
        uint64_t seen_gen = 0;
        uint64_t local_ordering_epoch = 0;
        int last_affinity_count = -1;
        for (;;) {
            const TeslaSmpJob* cur_job = nullptr;
            bool participate = false;
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv_start.wait(lk, [&] { return shutting_down || generation != seen_gen; });
                if (shutting_down) break;
                seen_gen = generation;
                if (worker <= active_helpers && job != nullptr) {
                    cur_job = job;
                    participate = true;
                }
            }
            if (!participate) continue;

            try {
                auto& cache = *worker_eval_caches[worker];
                cache.epoch = cur_job->cache_epoch;
                cache.hits = cache.misses = 0;
                cache.enabled = cur_job->cache_enabled;
                core::tesla_worker_moves = worker_move_storages[worker].get();
                core::tesla_worker_cache = &cache;
                core::tesla_shared_cache = nullptr;
                if (last_affinity_count != cur_job->count) {
                    (void)tesla_prefer_fast_cores(cur_job->count);
                    last_affinity_count = cur_job->count;
                }
                int position[64];
                std::memcpy(position, cur_job->root, sizeof(position));
                g_smp_context = cur_job->context;
                g_smp_role = worker;
                g_worker_game_history = cur_job->history;
                if (local_ordering_epoch != cur_job->ordering_epoch) {
                    reset_ordering_tables();
                    local_ordering_epoch = cur_job->ordering_epoch;
                }
                core::Move ignored_move;
                int ignored_score;
                search_root_single(position, std::min(core::MAX_PLY - 2, cur_job->depth), cur_job->white,
                                   cur_job->time_ms, -1, cur_job->rights, cur_job->ep, cur_job->clock,
                                   ignored_move, ignored_score);
                cur_job->totals[worker] = tesla_worker_totals();
                cur_job->totals[worker].best = ignored_move;
                cur_job->totals[worker].score = ignored_score;
                cur_job->totals[worker].depth = g_last_completed_depth;
                cur_job->totals[worker].pv_len = std::min(g_worker_pv.length[0], core::MAX_PLY);
                for (int k = 0; k < cur_job->totals[worker].pv_len; ++k)
                    cur_job->totals[worker].pv[k] = g_worker_pv.moves[0][k];
            } catch (...) {
                cur_job->errors[worker] = std::current_exception();
                cur_job->context->stop.store(true, std::memory_order_relaxed);
            }
            g_smp_context = nullptr;
            g_worker_game_history = nullptr;
            tesla_search_scratch.g_move_storage = nullptr;
            tesla_search_scratch.g_eval_cache = nullptr;
            core::tesla_worker_cache = nullptr;
            core::tesla_shared_cache = nullptr;
            core::tesla_worker_moves = nullptr;

            {
                std::lock_guard<std::mutex> lk(mtx);
                if (--pending == 0) cv_done.notify_one();
            }
        }
    }

    void start_job(const TeslaSmpJob& j, int helpers) {
        std::lock_guard<std::mutex> lk(mtx);
        helpers = std::clamp(helpers, 0, MAX_SMP_THREADS - 1);
        while ((int)threads.size() < helpers) {
            int wid = (int)threads.size() + 1;
            if (!worker_eval_caches[wid]) worker_eval_caches[wid] = std::make_unique<core::TeslaEvalCache>();
            if (!worker_move_storages[wid]) worker_move_storages[wid] = std::make_unique<core::TeslaMoveStorage>();
            threads.emplace_back([this, wid] { worker_loop(wid); });
        }
        job = &j;
        active_helpers = helpers;
        pending = helpers;
        ++generation;
        cv_start.notify_all();
    }

    void wait_done() {
        std::unique_lock<std::mutex> lk(mtx);
        cv_done.wait(lk, [&] { return pending == 0; });
        job = nullptr;
        active_helpers = 0;
    }
};

static TeslaSmpPool& get_smp_pool() {
    static TeslaSmpPool* pool = new TeslaSmpPool();
    return *pool;
}

template<class MainSearch>
static int tesla_run_smp(const int board[64], int depth, bool white, long long time_ms,
    long long nodes, int rights, int ep, int clock, core::Move& out_best, int& out_score,
    bool allow_helpers, MainSearch main_search) {
    ensure_tt();
    const int count = std::clamp(g_search_threads, 1, MAX_SMP_THREADS);
    auto storage = std::make_unique<TeslaSMPContext>(g_tt, nodes, count);
    auto& context = *storage;
    std::array<int, 64> root; std::copy_n(board, 64, root.begin());
    const auto history = g_game_history;
    std::vector<TeslaWorkerTotals> totals(count);
    std::vector<std::exception_ptr> errors(count);
    auto& pool = get_smp_pool();

    TeslaSmpJob job;
    job.context = &context;
    job.root = root.data();
    job.history = &history;
    job.totals = totals.data();
    job.errors = errors.data();
    job.count = count;
    job.depth = depth;
    job.white = white;
    job.time_ms = time_ms;
    job.rights = rights;
    job.ep = ep;
    job.clock = clock;
    job.allow_helpers = allow_helpers;
    job.cache_enabled = core::tesla_eval_cache().enabled;
    job.cache_epoch = core::tesla_eval_cache().epoch;
    job.ordering_epoch = g_ordering_epoch.load(std::memory_order_relaxed);

    struct Cleanup {
        TeslaSMPContext& context;
        TeslaSmpPool& pool;
        bool active = false;
        ~Cleanup() {
            context.stop.store(true, std::memory_order_relaxed);
            if (active) pool.wait_done();
            g_smp_context = nullptr; g_smp_role = 0; g_smp_minimum_iteration = false; core::tesla_shared_cache = nullptr;
        }
    } cleanup{ context, pool, false };

    if (count > 1) {
        pool.start_job(job, count - 1);
        cleanup.active = true;
    }

    g_smp_context = &context; g_smp_role = 0;
    core::tesla_shared_cache = nullptr;
    int result = main_search();
    totals[0] = tesla_worker_totals();
    totals[0].best = out_best; totals[0].score = out_score; totals[0].depth = g_last_completed_depth;
    totals[0].pv_len = std::min(g_worker_pv.length[0], core::MAX_PLY);
    for (int k = 0; k < totals[0].pv_len; ++k) totals[0].pv[k] = g_worker_pv.moves[0][k];
    context.stop.store(true, std::memory_order_relaxed);
    if (cleanup.active) {
        pool.wait_done();
        cleanup.active = false;
    }
    for (const auto& error : errors) if (error) std::rethrow_exception(error);

    if (allow_helpers && g_search_multipv <= 1 && g_searchmoves_filter.empty()) {
        // Stockfish-style get_best_thread(): vote by (score - min_score + 14) * depth, protecting winning/losing mates
        int min_score = totals[0].score;
        for (int i = 1; i < count; ++i) {
            if (!core::is_null(totals[i].best) && totals[i].depth > 0)
                min_score = std::min(min_score, totals[i].score);
        }

        int selected = 0;
        long long best_vote = -1;
        for (int i = 0; i < count; ++i) {
            if (core::is_null(totals[i].best) || totals[i].depth <= 0) continue;
            // If any thread found a forced mate win, prefer the fastest/highest mate score directly
            if (totals[i].score >= core::MATE_THRESHOLD) {
                if (totals[selected].score < core::MATE_THRESHOLD || totals[i].score > totals[selected].score
                    || (totals[i].score == totals[selected].score && totals[i].depth > totals[selected].depth)) {
                    selected = i;
                }
                continue;
            }
            if (totals[selected].score >= core::MATE_THRESHOLD) continue;

            long long vote = 0;
            for (int j = 0; j < count; ++j) {
                if (!core::is_null(totals[j].best) && totals[j].depth > 0 && totals[j].best == totals[i].best) {
                    vote += static_cast<long long>(totals[j].score - min_score + 14) * static_cast<long long>(totals[j].depth);
                }
            }
            if (vote > best_vote || (vote == best_vote && totals[i].score > totals[selected].score)
                || (vote == best_vote && totals[i].score == totals[selected].score && totals[i].depth > totals[selected].depth)) {
                best_vote = vote;
                selected = i;
            }
        }
        // Within the winning move, pick the thread with the highest (score, depth) for clean reporting and PV
        const core::Move winning_move = totals[selected].best;
        if (!core::is_null(winning_move)) {
            for (int i = 0; i < count; ++i) {
                if (totals[i].best == winning_move && totals[i].depth > 0) {
                    if (totals[i].score > totals[selected].score
                        || (totals[i].score == totals[selected].score && totals[i].depth > totals[selected].depth)) {
                        selected = i;
                    }
                }
            }
        }
        if (selected != 0 && !core::is_null(totals[selected].best)) {
            out_best = totals[selected].best; out_score = totals[selected].score; result = out_score;
            g_last_completed_depth = totals[selected].depth; g_last_root_score = out_score; g_root_best_move = out_best;
            if (totals[selected].pv_len > 0) {
                g_last_pv_len = totals[selected].pv_len;
                for (int k = 0; k < g_last_pv_len; ++k) g_last_pv[k] = totals[selected].pv[k];
            }
        }
    }

    g_nodes = g_search_calls = g_qnodes = g_eval_calls = g_tt_eval_hits = 0;
    g_flow_prunes = g_rfs_reductions = g_rfs_researches = 0;
    g_phase_aspiration_widened = g_phase_aspiration_retry = 0;
    core::tesla_eval_cache().hits = core::tesla_eval_cache().misses = 0;
    g_last_search_workers = count;
    long long total_tb_hits = g_tb_root_filter.empty() ? 0 : 1;
    for (int i = 0; i < count; ++i) {
        const auto& r = totals[i]; g_last_worker_nodes[i] = r.nodes;
        g_nodes += r.nodes; g_search_calls += r.calls; g_qnodes += r.qnodes; g_eval_calls += r.evals; g_tt_eval_hits += r.tt_evals;
        g_flow_prunes += r.flow; g_rfs_reductions += r.reductions; g_rfs_researches += r.researches;
        g_phase_aspiration_widened += r.aspiration_widened; g_phase_aspiration_retry += r.aspiration_retry;
        total_tb_hits += r.tb_hits;
        core::tesla_eval_cache().hits += r.cache_hits; core::tesla_eval_cache().misses += r.cache_misses;
    }
    g_last_tbhits.store(total_tb_hits, std::memory_order_relaxed);
    return result;
}

static inline int compute_wdl_material(const int board[64]) {
    int p = 0, n = 0, b = 0, r = 0, q = 0;
    for (int sq = 0; sq < 64; ++sq) {
        const int a = std::abs(board[sq]);
        if (a == core::PAWN) ++p;
        else if (a == core::KNIGHT) ++n;
        else if (a == core::BISHOP) ++b;
        else if (a == core::ROOK) ++r;
        else if (a == core::QUEEN) ++q;
    }
    return p + 3 * n + 3 * b + 5 * r + 9 * q;
}

struct SearchRootExitGuard {
    ~SearchRootExitGuard() {
        core::clear_root_neural_policy();
        g_tb_root_filter.clear();
        g_root_tb_clean_moves.store(0, std::memory_order_relaxed);
        g_live_time_limit_ms.store(-1, std::memory_order_release);
        g_live_soft_time_limit_ms.store(-1, std::memory_order_release);
        g_live_clock_origin_ns.store(0, std::memory_order_release);
    }
};

static inline void prepare_shared_histories_for_root() {
    auto& sh = core::shared_histories();
    const uint64_t cur_epoch = g_ordering_epoch.load(std::memory_order_acquire);
    if (sh.ordering_epoch != cur_epoch) {
        sh.clear(cur_epoch);
    }
}

int search_root(int board[64], int depth, bool white, long long time_ms, long long nodes,
                int rights, int ep, int clock, core::Move& best, int& score) {
    static thread_local int last_main_affinity = -1;
    const int req_threads = std::max(1, g_search_threads);
    if (last_main_affinity != req_threads) {
        (void)tesla_prefer_fast_cores(req_threads);
        last_main_affinity = req_threads;
    }
    g_root_material.store(compute_wdl_material(board), std::memory_order_relaxed);
    if (!core::g_use_neural_policy && core::g_lfnn_search_enabled && core::lfnn_is_loaded()) {
        core::compute_lfnn_root_fast(board, white, rights, ep);
    }
    g_tt_generation = static_cast<uint8_t>((g_tt_generation + 1) & 0xFu);
    g_last_seldepth = 0;
    g_last_tbhits.store(0, std::memory_order_relaxed);
    g_tb_root_filter.clear();
    g_root_tb_clean_moves.store(0, std::memory_order_relaxed);
    {
        int pc = 0;
        for (int sq = 0; sq < 64; ++sq) {
            if (board[sq] != core::EMPTY) ++pc;
        }
        g_root_piece_count.store(pc, std::memory_order_relaxed);
    }
    SearchRootExitGuard root_exit_guard;

    bool root_tb_hit = false;
    const int tb_card = syzygy::manager().max_cardinality();
    if (rights == 0 && g_search_multipv <= 1 && g_searchmoves_filter.empty() && tb_card >= 3) {
        int tb_board[64];
        std::memcpy(tb_board, board, sizeof(tb_board));
        core::Board tb_pos(tb_board);
        const int piece_count = __builtin_popcountll(tb_pos.occupied[0] | tb_pos.occupied[1]);
        if (piece_count <= std::min(tb_card, g_syzygy_probe_limit)) {
            const uint64_t root_key = core::strip_side(core::compute_hash(tb_board, true), true);
            bool has_rep = false;
            if (g_game_history.size() >= 2) {
                for (size_t hi = 0; hi + 1 < g_game_history.size(); ++hi) {
                    if (g_game_history[hi] == root_key) { has_rep = true; break; }
                }
            }
            std::vector<core::Move> safe_moves;
            syzygy::WDLScore root_wdl = syzygy::WDL_DRAW;
            int root_rank = 0;
            if (syzygy::manager().rank_root_moves(tb_board, white, rights, ep, clock, has_rep,
                                                   tb_pos, g_syzygy_50_move_rule, safe_moves,
                                                   root_wdl, root_rank)
                && !safe_moves.empty()) {
                g_tb_root_filter = std::move(safe_moves);
                root_tb_hit = true;
                if (g_syzygy_50_move_rule && (root_wdl == syzygy::WDL_WIN || root_wdl == syzygy::WDL_DRAW) && clock < 70) {
                    g_root_tb_clean_moves.store(static_cast<int>(g_tb_root_filter.size()), std::memory_order_relaxed);
                }
                g_last_tbhits.store(1, std::memory_order_relaxed);
            }
        }
    }

    prepare_shared_histories_for_root();
    if (g_search_threads > 1)
        return tesla_run_smp(board, depth, white, time_ms, nodes, rights, ep, clock,
            best, score, true,
            [&] { return search_root_single(board, depth, white, time_ms, nodes, rights, ep, clock, best, score); });
    const int result = search_root_single(board, depth, white, time_ms, nodes, rights, ep, clock, best, score);
    g_last_tbhits.store((root_tb_hit ? 1LL : 0LL) + tesla_search_scratch.tb_hits, std::memory_order_relaxed);
    return result;
}

// =============================== Varied Root Search ===========================
int search_root_varied_single(int board[64], int max_depth, bool white, long long time_ms,
                              long long node_limit, int castling, int ep, int halfmove, int game_ply,
                              uint64_t seed, int margin_cp, core::Move& best, int& score) {
    core::TeslaPosition state(board);
    KingSq kings{ {state.king_sq[0], state.king_sq[1]} };
    if (!tesla_opening::effective_margin(game_ply, margin_cp) || state.phase() < 16
        || side_in_check(board, white, kings))
        return search_root_single(board, max_depth, white, time_ms, node_limit, castling, ep, halfmove, best, score);

    reset_search_diagnostics();
    g_nodes = 0; g_search_calls = g_qnodes = g_eval_calls = g_tt_eval_hits = 0; g_stop = false;
    g_start_time = std::chrono::steady_clock::now();
    g_time_limit_ms = time_ms; g_node_limit = node_limit;
    if (tesla_search_scratch.ordering_epoch != g_ordering_epoch.load(std::memory_order_acquire)) {
        reset_ordering_tables();
    } else {
        age_history();
    }
    const uint64_t hash = core::compute_hash(board, white);
    g_path_hash[0] = hash;
    core::Move roots[core::MAX_MOVES];
    const int count = core::generate_legal_moves_fast(board, white, roots, kings.sq[white ? 0 : 1], castling, ep, state);
    best = core::NO_MOVE; score = 0;
    if (!count) return score;
    for (int i = 0; i < count; ++i) roots[i].score = 0;

    for (int depth = 1; depth <= std::clamp(max_depth, 1, core::MAX_PLY - 2); ++depth) {
        g_rfs_iteration = depth;
        g_smp_minimum_iteration = (depth == 1);
        if (depth == 1) { g_time_limit_ms = -1; g_node_limit = -1; }
        core::Move iteration[core::MAX_MOVES];
        std::copy(roots, roots + count, iteration);
        int iteration_best = -core::INF;
        const int margin = tesla_opening::effective_margin(game_ply, margin_cp);

        for (int i = 0; i < count; ++i) {
            core::Move& m = iteration[i];
            const int type = std::abs(board[m.from]);
            int captured, moved;
            const uint64_t next_hash = core::make_move(board, m, white, hash, captured, moved);
            {
                core::TeslaMoveGuard guard(state, m, moved, captured, true);
                const KingSq next_kings = updated_king_sq(kings, white, moved, m.to);
                const int clock = (m.is_capture || type == core::PAWN) ? 0 : halfmove + 1;
                const int next_rights = core::updated_castling_rights(castling, m, type, white);
                const int next_ep = core::updated_ep_square(ep, m, type);
                bool full = (i == 0 || depth == 1);
                if (!full) {
                    const int threshold = std::max(-core::INF + 1, iteration_best - margin - 1);
                    ++g_opening_scouts;
                    const int probe = -negamax(board, depth - 1, -threshold - 1, -threshold,
                        1, !white, next_hash, clock, next_kings, m, true, next_rights, next_ep, state, tesla_search_scratch);
                    full = probe > threshold;
                }
                if (full && !g_stop) {
                    ++g_opening_full_searches;
                    m.score = -negamax(board, depth - 1, -core::INF, core::INF, 1, !white, next_hash,
                        clock, next_kings, m, true, next_rights, next_ep, state, tesla_search_scratch);
                    iteration_best = std::max(iteration_best, m.score);
                } else m.score = -core::INF;
                core::unmake_move(board, m, captured, moved);
            }
            if (g_stop) break;
        }

        if (depth == 1) {
            g_time_limit_ms = time_ms; g_node_limit = node_limit;
            if (g_smp_context && g_smp_role == 0) g_smp_context->budget_enabled.store(true, std::memory_order_relaxed);
        }
        g_smp_minimum_iteration = false;
        if (g_stop) break;

        std::stable_sort(iteration, iteration + count,
                        [](const core::Move& a, const core::Move& b) { return a.score > b.score; });
        std::copy(iteration, iteration + count, roots);
        std::copy(iteration, iteration + count, g_opening_candidates);
        g_opening_count = count;
        g_last_completed_depth = depth;
        best = roots[0]; score = roots[0].score;
    }

    int scores[core::MAX_MOVES];
    for (int i = 0; i < g_opening_count; ++i) scores[i] = g_opening_candidates[i].score;
    const int selected = tesla_opening::select(scores, g_opening_count, g_last_completed_depth,
        game_ply, margin_cp, seed, hash, g_last_opening_candidate_count);
    if (g_opening_count) {
        best = g_opening_candidates[selected]; score = best.score;
        g_last_opening_score_gap = scores[0] - score;
    }
    g_last_root_score = score;
    return score;
}

int search_root_varied(int board[64], int depth, bool white, long long time_ms, long long nodes,
                       int rights, int ep, int clock, int game_ply, uint64_t seed, int margin,
                       core::Move& best, int& score) {
    g_root_material.store(compute_wdl_material(board), std::memory_order_relaxed);
    if (!core::g_use_neural_policy && core::g_lfnn_search_enabled && core::lfnn_is_loaded()) {
        core::compute_lfnn_root_fast(board, white, rights, ep);
    }
    g_tt_generation = static_cast<uint8_t>((g_tt_generation + 1) & 0xFu);
    SearchRootExitGuard root_exit_guard;
    prepare_shared_histories_for_root();
    if (g_search_threads > 1)
        return tesla_run_smp(board, depth, white, time_ms, nodes, rights, ep, clock,
            best, score, false,
            [&] { return search_root_varied_single(board, depth, white, time_ms, nodes, rights, ep, clock, game_ply, seed, margin, best, score); });
    return search_root_varied_single(board, depth, white, time_ms, nodes, rights, ep, clock, game_ply, seed, margin, best, score);
}

// =============================== History & Diagnostics Interface ===============
void engine_clear_game_history_only() {
    g_game_history.clear();
}

void engine_clear_history() {
    core::tesla_eval_cache().clear();
    g_game_history.clear();
    ensure_tt();
    clear_tt_table();
    reset_ordering_tables();
    const uint64_t next_epoch = g_ordering_epoch.fetch_add(1, std::memory_order_release) + 1;
    core::shared_histories().clear(next_epoch);
}

void engine_push_board_history(const int board[64]) {
    int dummy[64]; std::memcpy(dummy, board, sizeof(dummy));
    g_game_history.push_back(core::strip_side(core::compute_hash(dummy, true), true));
}

void invalidate_evaluator_caches() {
    ensure_tt();
    core::tesla_eval_cache().clear();
    clear_tt_table();
    reset_ordering_tables();
    const uint64_t next_epoch = g_ordering_epoch.fetch_add(1, std::memory_order_release) + 1;
    core::shared_histories().clear(next_epoch);
}

void engine_reset_params_to_default() {
    P = SearchParams{};
    static_assert(sizeof(DEFAULT_SEARCH_VALUES) / sizeof(double) == PARAM_COUNT);
    array_to_params(DEFAULT_SEARCH_VALUES, P);
    SC.rebuild(P);
    g_flow_tables.rebuild(P.flow_order_weight, P.flow_order_sigma, P.piece_mult_knight_bishop,
                          P.piece_mult_rook_queen, P.endgame_sigma_scale, P.flow_prune_threshold);
    refresh_rfs_tables();
    clear_tt_table();
    reset_ordering_tables();
    const uint64_t next_epoch = g_ordering_epoch.fetch_add(1, std::memory_order_relaxed) + 1;
    core::shared_histories().clear(next_epoch);
}

// Static initialization on library load
static const bool engine_defaults_initialized = [] {
    ensure_tt();
    init_search_tables(P);
    engine_reset_params_to_default();
    return true;
}();
