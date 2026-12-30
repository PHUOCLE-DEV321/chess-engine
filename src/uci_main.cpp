#include "search.h"
#include "eval.h"
#include "board.h"

#include <atomic>
#include <chrono>
#include <cctype>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

extern "C" {
int load_lfnn_model(const char* path);
int is_lfnn_loaded();
int get_lfnn_games_trained();
int get_lfnn_version();
int compute_lfnn_policy(const int board[64], int is_white_turn, int castling_rights);
void clear_neural_policy();

int load_pure_nnue_model(const char* path);
int is_pure_nnue_loaded();
int get_pure_nnue_steps();
int load_small_nnue_model(const char* path);
int is_small_nnue_loaded();
int set_dual_nnue(int enabled);
int get_dual_nnue();
void set_dual_nnue_threshold(int abs_cp);
void set_dual_nnue_margin(int margin_cp);

int set_wave_eval_cache(int value);
int set_phase_aspiration(int enabled);
int set_search_threads(int count);
int set_hash_mb(int mb);
void clear_tt();
void clear_history();
void clear_game_history_only();
void push_board_history(const int board[64]);
void stop_search();
void reset_stop_search();
int evaluate_position(int board[64], int is_white_turn);

int get_param_count();
const char* get_param_name(int index);
void get_params(double* out_values);
void set_params(const double* values);

void set_uci_info_callback(TeslaUciInfoFn cb, void* user_data);
void set_search_multipv(int multipv);
void clear_search_moves();
void set_search_moves(const int* from, const int* to, const int* promo, int count);
void set_ponder_mode(int enabled);
void engine_ponderhit(long long budget_ms);
void set_search_time_bounds(long long soft_ms, long long hard_ms);
void engine_ponderhit_bounds(long long soft_ms, long long hard_ms);
int set_syzygy_path(const char* path);
void set_syzygy_probe_depth(int depth);
void set_syzygy_probe_limit(int limit);
void set_syzygy_50_move_rule(int enabled);
int get_syzygy_max_cardinality();
int get_max_search_threads();
int load_opening_book(const char* path);
void clear_opening_book();
int get_opening_book_entries();
int probe_opening_book(const int* board, int white_to_move, int castling_rights,
                       int ep_square, int ply_count, int best_move_only,
                       int max_book_depth, unsigned long long rng_seed,
                       int* out_from, int* out_to, int* out_promo);

long long get_last_node_count();
long long get_last_tbhits();
int get_last_completed_depth();
int get_last_seldepth();
int get_last_root_score();
void set_contempt(int cp);
int get_contempt();
void set_eval_optimism(int scale);
int get_eval_optimism();
int get_root_wdl_material();
void set_lfnn_enabled(int enabled);
int get_lfnn_enabled();
void set_lfnn_max_ply(int max_ply);
int get_lfnn_max_ply();
void set_lfnn_scale(int scale_pct);
int get_lfnn_scale();
int load_tiny_lfnn_model(const char* path);
int is_tiny_lfnn_loaded();
void set_tiny_lfnn_enabled(int enabled);
int get_tiny_lfnn_enabled();
void set_tiny_lfnn_scale(int scale_pct);
int get_tiny_lfnn_scale();
void set_tiny_lfnn_lmr_scale(int scale);
int get_tiny_lfnn_lmr_scale();
int load_policy_nnue_model(const char* path);
int is_policy_nnue_loaded();
void set_policy_nnue_enabled(int enabled);
int get_policy_nnue_enabled();
void set_policy_nnue_scale(int scale_pct);
int get_policy_nnue_scale();
void set_policy_nnue_lmr_scale(int scale);
int get_policy_nnue_lmr_scale();
int load_handoff_model(const char* path);
int is_handoff_loaded();
void set_handoff_enabled(int enabled);
int get_handoff_enabled();
void set_handoff_max_ply(int max_ply);
int get_handoff_max_ply();
void set_handoff_scale(int scale_pct);
int get_handoff_scale();
void set_handoff_lmr_scale(int scale);
int get_handoff_lmr_scale();
int load_root_rescue_model(const char* path);
int is_root_rescue_loaded();
void set_root_rescue_enabled(int enabled);
int get_root_rescue_enabled();
void set_root_rescue_scale(int scale_pct);
int get_root_rescue_scale();
void set_root_history_seed(int enabled);
int get_root_history_seed();
void set_root_heatmap(int enabled);
int get_root_heatmap();
void set_root_from_heatmap(int enabled);
int get_root_from_heatmap();
void set_root_lmr_tail(int enabled);
int get_root_lmr_tail();
int load_future_heads_model(const char* path);
int is_future_heads_loaded();
void set_root_future_heads(int enabled);
int get_root_future_heads();
void set_root_opp_heads(int enabled);
int get_root_opp_heads();
void set_smart_tm(int enabled);
int get_smart_tm();
void set_moves_left(int enabled);
int get_moves_left();
int is_moves_left_loaded();
void set_bipolar_wiring_mask(int mask);
int get_tt_hashfull();
int get_last_pv(int* out_from, int* out_to, int* out_promo, int max_len);
unsigned long long run_perft(const int* board, int white_to_move, int castling_rights,
                               int ep_square, int depth, int use_bitboard);
}

namespace {

constexpr const char* ENGINE_NAME = "Tesla Chess Wave 3.0 DC";
constexpr const char* ENGINE_AUTHOR = "Tesla Chess Team";

std::mutex g_io_mtx;

void uci_send(const std::string& line) {
    std::lock_guard<std::mutex> lk(g_io_mtx);
    std::cout << line << '\n' << std::flush;
}

std::string format_uci_wdl(int score, int material) {
    if (score >= core::TB_WIN_THRESHOLD) return "1000 0 0";
    if (score <= -core::TB_WIN_THRESHOLD) return "0 0 1000";
    const double m = std::clamp(material, 17, 78) / 58.0;
    constexpr double as[] = {-142.72052667, 372.35176398, -340.71073572, 415.23490212};
    constexpr double bs[] = {5.93832785, 15.61267078, -30.57816876, 69.63866711};
    const double a = (((as[0] * m + as[1]) * m + as[2]) * m) + as[3];
    const double b = (((bs[0] * m + bs[1]) * m + bs[2]) * m) + bs[3];
    const double v = 2.0 * static_cast<double>(score);
    auto win_rate = [a, b](double x) -> int {
        const double arg = std::clamp((a - x) / b, -60.0, 60.0);
        return static_cast<int>(0.5 + 1000.0 / (1.0 + std::exp(arg)));
    };
    const int w = win_rate(v);
    const int l = win_rate(-v);
    const int d = std::max(0, 1000 - w - l);
    return std::to_string(w) + " " + std::to_string(d) + " " + std::to_string(l);
}

std::string move_to_uci(int from, int to, int promo) {
    if (from < 0 || from >= 64 || to < 0 || to >= 64) return "0000";
    std::string s;
    s.reserve(5);
    s.push_back(static_cast<char>('a' + (from & 7)));
    s.push_back(static_cast<char>('1' + (from >> 3)));
    s.push_back(static_cast<char>('a' + (to & 7)));
    s.push_back(static_cast<char>('1' + (to >> 3)));
    if (promo == core::KNIGHT) s.push_back('n');
    else if (promo == core::BISHOP) s.push_back('b');
    else if (promo == core::ROOK) s.push_back('r');
    else if (promo == core::QUEEN) s.push_back('q');
    return s;
}

std::string move_to_uci(const core::Move& m) {
    if (core::is_null(m)) return "0000";
    return move_to_uci(m.from, m.to, m.promo);
}

std::string format_uci_score(int score_cp) {
    if (std::abs(score_cp) >= core::MATE_THRESHOLD) {
        const int plies = std::max(1, core::MATE_VALUE - std::abs(score_cp));
        int mate_moves = (plies + 1) / 2;
        if (score_cp < 0) mate_moves = -mate_moves;
        return "mate " + std::to_string(mate_moves);
    }
    return "cp " + std::to_string(score_cp);
}

struct PositionState {
    int board[64]{};
    bool white = true;
    int rights = core::CASTLE_ALL;
    int ep = -1;
    int halfmove = 0;
    int fullmove = 1;
    int ply_count = 0;

    void set_startpos() {
        static constexpr const char* START_FEN =
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
        set_fen(START_FEN);
    }

    static int piece_from_char(char c) {
        switch (c) {
            case 'P': return core::PAWN;
            case 'N': return core::KNIGHT;
            case 'B': return core::BISHOP;
            case 'R': return core::ROOK;
            case 'Q': return core::QUEEN;
            case 'K': return core::KING;
            case 'p': return -core::PAWN;
            case 'n': return -core::KNIGHT;
            case 'b': return -core::BISHOP;
            case 'r': return -core::ROOK;
            case 'q': return -core::QUEEN;
            case 'k': return -core::KING;
            default: return 0;
        }
    }

    static char char_from_piece(int p) {
        switch (p) {
            case core::PAWN: return 'P';
            case core::KNIGHT: return 'N';
            case core::BISHOP: return 'B';
            case core::ROOK: return 'R';
            case core::QUEEN: return 'Q';
            case core::KING: return 'K';
            case -core::PAWN: return 'p';
            case -core::KNIGHT: return 'n';
            case -core::BISHOP: return 'b';
            case -core::ROOK: return 'r';
            case -core::QUEEN: return 'q';
            case -core::KING: return 'k';
            default: return '.';
        }
    }

    bool set_fen(const std::string& fen) {
        std::istringstream iss(fen);
        std::string placement, stm, castling, ep_str;
        if (!(iss >> placement >> stm)) return false;
        if (!(iss >> castling)) castling = "-";
        if (!(iss >> ep_str)) ep_str = "-";
        int hm = 0, fm = 1;
        if (!(iss >> hm)) hm = 0;
        if (!(iss >> fm)) fm = 1;

        int b[64]{};
        int r = 7, c = 0;
        for (char ch : placement) {
            if (ch == '/') {
                if (c != 8 || r <= 0) return false;
                --r;
                c = 0;
            } else if (ch >= '1' && ch <= '8') {
                c += (ch - '0');
                if (c > 8) return false;
            } else {
                const int p = piece_from_char(ch);
                if (!p || c >= 8) return false;
                b[(r << 3) + c] = p;
                ++c;
            }
        }
        if (r != 0 || c != 8) return false;

        std::memcpy(board, b, sizeof(board));
        white = (stm != "b" && stm != "B");
        rights = 0;
        for (char ch : castling) {
            if (ch == 'K') rights |= core::CASTLE_WK;
            else if (ch == 'Q') rights |= core::CASTLE_WQ;
            else if (ch == 'k') rights |= core::CASTLE_BK;
            else if (ch == 'q') rights |= core::CASTLE_BQ;
        }
        ep = -1;
        if (ep_str.size() == 2 && ep_str[0] >= 'a' && ep_str[0] <= 'h'
            && (ep_str[1] == '3' || ep_str[1] == '6')) {
            const int sq = ((ep_str[1] - '1') << 3) + (ep_str[0] - 'a');
            const int cap_sq = sq + (white ? -8 : 8);
            const int expect_pawn = white ? -core::PAWN : core::PAWN;
            if (sq >= 0 && sq < 64 && cap_sq >= 0 && cap_sq < 64
                && board[sq] == 0 && board[cap_sq] == expect_pawn) {
                ep = sq;
            }
        }
        halfmove = std::max(0, hm);
        fullmove = std::max(1, fm);
        ply_count = (fullmove - 1) * 2 + (white ? 0 : 1);
        return true;
    }

    std::string to_fen() const {
        std::string out;
        for (int r = 7; r >= 0; --r) {
            int empty = 0;
            for (int c = 0; c < 8; ++c) {
                const int p = board[(r << 3) + c];
                if (p == 0) {
                    ++empty;
                } else {
                    if (empty > 0) { out.push_back(static_cast<char>('0' + empty)); empty = 0; }
                    out.push_back(char_from_piece(p));
                }
            }
            if (empty > 0) out.push_back(static_cast<char>('0' + empty));
            if (r > 0) out.push_back('/');
        }
        out += white ? " w " : " b ";
        if (rights == 0) {
            out.push_back('-');
        } else {
            if (rights & core::CASTLE_WK) out.push_back('K');
            if (rights & core::CASTLE_WQ) out.push_back('Q');
            if (rights & core::CASTLE_BK) out.push_back('k');
            if (rights & core::CASTLE_BQ) out.push_back('q');
        }
        out.push_back(' ');
        if (ep >= 0 && ep < 64) {
            out.push_back(static_cast<char>('a' + (ep & 7)));
            out.push_back(static_cast<char>('1' + (ep >> 3)));
        } else {
            out.push_back('-');
        }
        out += ' ' + std::to_string(halfmove) + ' ' + std::to_string(fullmove);
        return out;
    }

    int piece_count() const {
        int n = 0;
        for (int i = 0; i < 64; ++i) if (board[i] != 0) ++n;
        return n;
    }

    int legal_moves(core::Move* out) {
        core::Board pos(board);
        const int king = pos.king_sq[white ? 0 : 1];
        if (king < 0) return 0;
        return core::generate_legal_moves_fast(board, white, out, king, rights, ep, pos);
    }

    bool parse_legal_uci(const std::string& uci, core::Move& matched) {
        if (uci.size() < 4) return false;
        const int fcol = uci[0] - 'a', frow = uci[1] - '1';
        const int tcol = uci[2] - 'a', trow = uci[3] - '1';
        if ((unsigned)fcol >= 8u || (unsigned)frow >= 8u || (unsigned)tcol >= 8u || (unsigned)trow >= 8u)
            return false;
        const int f = (frow << 3) + fcol;
        const int t = (trow << 3) + tcol;
        int promo = 0;
        if (uci.size() >= 5) {
            const char pc = static_cast<char>(std::tolower(static_cast<unsigned char>(uci[4])));
            if (pc == 'q') promo = core::QUEEN;
            else if (pc == 'r') promo = core::ROOK;
            else if (pc == 'b') promo = core::BISHOP;
            else if (pc == 'n') promo = core::KNIGHT;
            else return false;
        }
        core::Move list[core::MAX_MOVES];
        const int n = legal_moves(list);
        for (int i = 0; i < n; ++i) {
            if (list[i].from == f && list[i].to == t && list[i].promo == promo) {
                matched = list[i];
                return true;
            }
        }
        return false;
    }

    bool apply_uci_move(const std::string& uci) {
        core::Move m;
        if (!parse_legal_uci(uci, m)) return false;
        int cap = 0, moved = 0;
        core::make_move(board, m, white, 0ULL, cap, moved);
        const int mtype = std::abs(moved);
        halfmove = (m.is_capture || mtype == core::PAWN) ? 0 : halfmove + 1;
        rights = core::updated_castling_rights(rights, m, mtype, white);
        ep = core::updated_ep_square(ep, m, mtype);
        if (!white) ++fullmove;
        white = !white;
        ++ply_count;
        return true;
    }
};

std::string executable_dir() {
#ifdef _WIN32
    char buf[MAX_PATH]{};
    DWORD n = GetModuleFileNameA(nullptr, buf, MAX_PATH);
    if (n > 0 && n < MAX_PATH) {
        std::string p(buf, n);
        const size_t slash = p.find_last_of("\\/");
        if (slash != std::string::npos) return p.substr(0, slash);
    }
#endif
    return ".";
}

bool file_exists(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return f.is_open();
}

std::string find_asset(const std::vector<std::string>& dirs, const std::vector<std::string>& names) {
    for (const auto& d : dirs) {
        for (const auto& n : names) {
            const std::string p = d + "/" + n;
            if (file_exists(p)) return p;
        }
    }
    return "";
}

std::string find_syzygy_dir(const std::vector<std::string>& dirs) {
    namespace fs = std::filesystem;
    for (const auto& d : dirs) {
        std::error_code ec;
        if (!fs::exists(d, ec) || !fs::is_directory(d, ec)) continue;
        for (const auto& entry : fs::directory_iterator(d, ec)) {
            if (ec) break;
            if (!entry.is_regular_file(ec)) continue;
            const auto ext = entry.path().extension().string();
            if (ext == ".rtbw" || ext == ".rtbz") {
                return d;
            }
        }
    }
    return "";
}

std::string load_spsa_json_checkpoint(const std::string& path) {
    std::ifstream f(path);
    if (!f.is_open()) return "";
    std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    auto extract_array = [&](const std::string& key) -> std::string {
        const size_t kp = text.find("\"" + key + "\"");
        if (kp == std::string::npos) return "";
        const size_t lb = text.find('[', kp);
        const size_t rb = text.find(']', lb);
        if (lb == std::string::npos || rb == std::string::npos || rb <= lb) return "";
        return text.substr(lb + 1, rb - lb - 1);
    };

    const std::string names_raw = extract_array("param_names");
    const std::string theta_raw = extract_array("theta");
    if (names_raw.empty() || theta_raw.empty()) return "";

    std::vector<std::string> jnames;
    for (size_t i = 0; i < names_raw.size(); ++i) {
        if (names_raw[i] == '"') {
            const size_t e = names_raw.find('"', i + 1);
            if (e == std::string::npos) break;
            jnames.push_back(names_raw.substr(i + 1, e - i - 1));
            i = e;
        }
    }

    std::vector<double> jvals;
    {
        const char* p = theta_raw.c_str();
        while (*p) {
            while (*p && (std::isspace(static_cast<unsigned char>(*p)) || *p == ',')) ++p;
            if (!*p) break;
            char* endp = nullptr;
            const double v = std::strtod(p, &endp);
            if (endp == p) break;
            if (!std::isfinite(v)) return "";
            jvals.push_back(v);
            p = endp;
        }
    }

    const int count = get_param_count();
    if (static_cast<int>(jnames.size()) != count || static_cast<int>(jvals.size()) != count) return "";
    for (int i = 0; i < count; ++i) {
        if (jnames[i] != get_param_name(i)) return "";
    }
    set_params(jvals.data());

    const size_t ip = text.find("\"iteration\"");
    if (ip != std::string::npos) {
        const size_t cp = text.find(':', ip);
        if (cp != std::string::npos) {
            long long it = std::strtoll(text.c_str() + cp + 1, nullptr, 10);
            return std::to_string(it);
        }
    }
    return "loaded";
}

struct GoParams {
    long long wtime = -1;
    long long btime = -1;
    long long winc = 0;
    long long binc = 0;
    long long movetime = -1;
    long long nodes = -1;
    int movestogo = 0;
    int depth = -1;
    bool infinite = false;
    bool ponder = false;
    std::vector<std::string> searchmoves;
};

struct UciOptions {
    int threads = 1;
    int hash_mb = 64;
    int multipv = 1;
    bool ponder = false;
    int fixed_move_time_ms = 0;
    int move_overhead_ms = 30;
    int default_movetime_ms = 1200;
    bool phase_aspiration = true;
    bool use_dual_nnue = true;
    int dual_nnue_abs_thresh = 311;
    int dual_nnue_win_margin = 105;
    bool eval_cache = true;
    int opening_variety_margin = 0;
    bool use_lf_movegen = true;
    bool uci_show_wdl = false;
    int contempt = 0;
    int eval_optimism = 0;
    int lfnn_max_ply = 0;
    int lfnn_scale = 100;
    bool use_tiny_lf_ply1 = false;
    int tiny_lfnn_scale = 100;
    int tiny_lfnn_lmr_scale = 384;
    bool use_policy_nnue = false;
    int policy_nnue_scale = 100;
    int policy_nnue_lmr_scale = 384;
    bool use_handoff_net = false;
    int handoff_max_ply = 1;
    int handoff_scale = 15;
    int handoff_lmr_scale = 128;
    bool use_root_rescue = false;
    int root_rescue_scale = 75;
    bool use_root_history_seed = true;
    bool use_root_heatmap = true;
    bool use_root_from_heatmap = true;
    bool use_root_lmr_tail = true;
    bool use_root_future_heads = false;
    bool use_root_opp_heads = true;
    bool use_smart_tm = true;
    bool use_moves_left = true;
    std::string nnue_path;
    std::string small_nnue_path;
    std::string lf_path;
    std::string tiny_lf_path;
    std::string policy_nnue_path;
    std::string handoff_path;
    std::string root_rescue_path;
    std::string future_heads_path;
    std::string syzygy_path;
    int syzygy_probe_depth = 1;
    int syzygy_probe_limit = 7;
    bool syzygy_50_move_rule = true;
    bool own_book = false;
    std::string book_file;
    bool book_best_move = false;
    int book_depth = 24;
    std::string ckpt_iter = "default";
};

UciOptions g_opts;
PositionState g_pos;
std::string g_last_root_fen = "__none__";
std::vector<std::string> g_last_moves;
std::vector<std::string> g_startup_logs;
std::mutex g_pos_mtx;

struct SearchRunner {
    struct TimeBounds {
        long long soft_ms = -1;
        long long hard_ms = -1;
    };

    std::mutex mtx;
    std::condition_variable job_cv;
    std::condition_variable done_cv;
    std::condition_variable hold_cv;
    std::thread worker;
    bool thread_started = false;
    bool shutting_down = false;
    bool has_job = false;
    bool active = false;
    bool stop_requested = false;
    bool holding = false;
    bool ponder_waiting = false;
    PositionState snap_pos;
    GoParams snap_go;

    ~SearchRunner() {
        shutdown();
    }

    static TimeBounds compute_clock_bounds_ms(const PositionState& pos, const GoParams& gp) {
        const long long rem_raw = pos.white ? gp.wtime : gp.btime;
        const long long inc_ms = std::max(0LL, pos.white ? gp.winc : gp.binc);
        if (rem_raw >= 0) {
            const long long rem_ms = std::max(1LL, rem_raw);
            const long long safe_rem = std::max(10LL, rem_ms - g_opts.move_overhead_ms);
            if (safe_rem < 500) {
                const long long p = inc_ms > 0
                    ? std::min(static_cast<long long>(safe_rem * 0.35), inc_ms / 2)
                    : static_cast<long long>(safe_rem * 0.18);
                const long long h = std::max(10LL, std::min(safe_rem, static_cast<long long>(safe_rem * 0.45)));
                return { std::clamp(p, 10LL, h), h };
            }
            if (g_opts.fixed_move_time_ms > 0) {
                const long long cap = static_cast<long long>(safe_rem * 0.30);
                const long long hard = std::max(50LL, std::min<long long>(g_opts.fixed_move_time_ms, cap));
                return { hard, hard };
            }
            const double mtg = (gp.movestogo > 0)
                ? static_cast<double>(gp.movestogo)
                : std::clamp(12.0 + pos.piece_count() * 1.10, 14.0, 48.0);
            const double opt_raw = (static_cast<double>(safe_rem) / (mtg + 2.0)) + inc_ms * 0.72;
            const double hard_frac = (gp.movestogo > 0 && gp.movestogo <= 3) ? 0.55 : 0.40;
            const double opt_frac = (gp.movestogo > 0 && gp.movestogo <= 2) ? 0.40 : 0.22;
            long long hard_ms = static_cast<long long>(std::min(static_cast<double>(safe_rem) * hard_frac,
                                                                std::max(opt_raw * 3.5, static_cast<double>(inc_ms) * 2.0)));
            hard_ms = std::clamp(hard_ms, 20LL, safe_rem);
            long long soft_ms = static_cast<long long>(std::min(opt_raw, static_cast<double>(safe_rem) * opt_frac));
            soft_ms = std::clamp(soft_ms, 15LL, hard_ms);
            return { soft_ms, hard_ms };
        }
        if (g_opts.fixed_move_time_ms > 0) return { g_opts.fixed_move_time_ms, g_opts.fixed_move_time_ms };
        return { g_opts.default_movetime_ms, g_opts.default_movetime_ms };
    }

    static TimeBounds compute_time_bounds(const PositionState& pos, const GoParams& gp) {
        if (gp.movetime > 0) {
            long long mt = std::max(15LL, gp.movetime);
            if (mt > 50) mt = std::max(25LL, mt - std::min<long long>(20, std::max(5, g_opts.move_overhead_ms / 5)));
            return { mt, mt };
        }
        const long long clock_raw = pos.white ? gp.wtime : gp.btime;
        if (clock_raw >= 0) return compute_clock_bounds_ms(pos, gp);
        if (gp.depth > 0 || gp.nodes > 0) return { -1, -1 };
        if (g_opts.fixed_move_time_ms > 0) return { g_opts.fixed_move_time_ms, g_opts.fixed_move_time_ms };
        return { g_opts.default_movetime_ms, g_opts.default_movetime_ms };
    }

    void ensure_thread_started_locked() {
        if (!thread_started) {
            shutting_down = false;
            worker = std::thread([this]() { thread_loop(); });
            thread_started = true;
        }
    }

    void thread_loop() {
        while (true) {
            {
                std::unique_lock<std::mutex> lk(mtx);
                job_cv.wait(lk, [&] { return has_job || shutting_down; });
                if (shutting_down && !has_job) break;
                has_job = false;
            }
            run_worker();
            {
                std::lock_guard<std::mutex> lk(mtx);
                active = false;
                holding = false;
                ponder_waiting = false;
            }
            done_cv.notify_all();
        }
    }

    void stop_and_join() {
        std::unique_lock<std::mutex> lk(mtx);
        if (!active && !has_job) return;
        stop_requested = true;
        holding = false;
        ponder_waiting = false;
        set_ponder_mode(0);
        stop_search();
        hold_cv.notify_all();
        done_cv.wait(lk, [&] { return !active; });
    }

    void shutdown() {
        stop_and_join();
        std::thread to_join;
        {
            std::lock_guard<std::mutex> lk(mtx);
            if (!thread_started) return;
            shutting_down = true;
            job_cv.notify_all();
            to_join = std::move(worker);
            thread_started = false;
        }
        if (to_join.joinable()) to_join.join();
    }

    void ponderhit() {
        std::lock_guard<std::mutex> lk(mtx);
        if (!active || !ponder_waiting) return;
        ponder_waiting = false;
        holding = false;
        if (snap_go.depth > 0 && snap_go.movetime < 0 && snap_go.wtime < 0 && snap_go.btime < 0) {
            set_ponder_mode(0);
        } else {
            const TimeBounds tb = compute_time_bounds(snap_pos, snap_go);
            engine_ponderhit_bounds(tb.soft_ms, tb.hard_ms);
        }
        hold_cv.notify_all();
    }

    void start_go(const PositionState& pos, const GoParams& gp) {
        stop_and_join();

        std::lock_guard<std::mutex> lk(mtx);
        ensure_thread_started_locked();
        snap_pos = pos;
        snap_go = gp;
        reset_stop_search();
        stop_requested = false;
        const bool is_hold = gp.infinite || gp.ponder;
        holding = is_hold;
        ponder_waiting = gp.ponder;

        active = true;
        has_job = true;
        job_cv.notify_one();
    }

    void run_worker() {
        PositionState pos;
        GoParams gp;
        bool early_stop = false;
        {
            std::lock_guard<std::mutex> lk(mtx);
            pos = snap_pos;
            gp = snap_go;
            early_stop = stop_requested;
        }

        core::Move legals[core::MAX_MOVES];
        const int n_legal = pos.legal_moves(legals);
        if (n_legal <= 0) {
            {
                std::unique_lock<std::mutex> lk(mtx);
                hold_cv.wait(lk, [&] { return !holding; });
            }
            uci_send("bestmove 0000");
            return;
        }

        // Apply searchmoves filter if specified
        std::vector<int> sm_f, sm_t, sm_p;
        if (!gp.searchmoves.empty()) {
            for (const auto& s : gp.searchmoves) {
                core::Move m;
                if (pos.parse_legal_uci(s, m)) {
                    sm_f.push_back(m.from);
                    sm_t.push_back(m.to);
                    sm_p.push_back(m.promo);
                }
            }
        }
        if (!sm_f.empty()) {
            set_search_moves(sm_f.data(), sm_t.data(), sm_p.data(), static_cast<int>(sm_f.size()));
        } else {
            clear_search_moves();
        }

        if (g_opts.own_book && get_opening_book_entries() > 0 && !gp.ponder && !gp.infinite
            && sm_f.empty() && !early_stop && g_opts.multipv <= 1) {
            int bf = -1, bt = -1, bp = 0;
            const uint64_t bseed = static_cast<uint64_t>(
                std::chrono::steady_clock::now().time_since_epoch().count()
            ) ^ (static_cast<uint64_t>(pos.ply_count + 1) * 0x9E3779B97F4A7C15ULL);
            if (probe_opening_book(pos.board, pos.white ? 1 : 0, pos.rights, pos.ep, pos.ply_count,
                                   g_opts.book_best_move ? 1 : 0, g_opts.book_depth, bseed, &bf, &bt, &bp)) {
                core::Move book_move = core::NO_MOVE;
                for (int i = 0; i < n_legal; ++i) {
                    if (legals[i].from == bf && legals[i].to == bt && legals[i].promo == bp) {
                        book_move = legals[i];
                        break;
                    }
                }
                if (!core::is_null(book_move)) {
                    const std::string b_uci = move_to_uci(book_move);
                    {
                        std::unique_lock<std::mutex> lk(mtx);
                        hold_cv.wait(lk, [&] { return !holding; });
                    }
                    uci_send("info depth 1 seldepth 1 score cp 0 nodes 1 nps 1 time 0 pv " + b_uci);
                    std::string bm_line = "bestmove " + b_uci;
                    PositionState next_pos = pos;
                    if (next_pos.apply_uci_move(b_uci)) {
                        int pf = -1, pt = -1, pp = 0;
                        if (probe_opening_book(next_pos.board, next_pos.white ? 1 : 0, next_pos.rights, next_pos.ep,
                                               next_pos.ply_count, 1, g_opts.book_depth,
                                               bseed ^ 0xA5A5A5A55A5A5A5AULL, &pf, &pt, &pp)) {
                            core::Move opp;
                            const std::string p_uci = move_to_uci(pf, pt, pp);
                            if (next_pos.parse_legal_uci(p_uci, opp)) {
                                bm_line += " ponder " + p_uci;
                            }
                        }
                    }
                    uci_send(bm_line);
                    return;
                }
            }
        }

        // Policy priors for root ordering
        set_lfnn_enabled((g_opts.use_lf_movegen && is_lfnn_loaded()) ? 1 : 0);
        clear_neural_policy();

        set_ponder_mode(gp.ponder ? 1 : 0);

        int max_depth = (gp.depth > 0) ? std::clamp(gp.depth, 1, 64) : 64;
        if (early_stop) max_depth = 1;
        long long time_ms = -1;
        long long node_limit = -1;
        TimeBounds bounds{ -1, -1 };
        if (gp.infinite || gp.ponder) {
            time_ms = -1;
            node_limit = -1;
            set_search_time_bounds(-1, -1);
        } else if (gp.nodes > 0) {
            node_limit = gp.nodes;
            time_ms = -1;
            set_search_time_bounds(-1, -1);
        } else {
            bounds = compute_time_bounds(pos, gp);
            time_ms = bounds.hard_ms;
            set_search_time_bounds(bounds.soft_ms, bounds.hard_ms);
        }

        core::Move best = core::NO_MOVE;
        int score = 0;
        if (g_opts.opening_variety_margin > 0 && time_ms > 0 && node_limit < 0
            && !gp.ponder && !gp.infinite && sm_f.empty() && g_opts.multipv <= 1 && pos.ply_count < 16) {
            const uint64_t seed = static_cast<uint64_t>(
                std::chrono::steady_clock::now().time_since_epoch().count()
            ) ^ (static_cast<uint64_t>(pos.ply_count) * 0x9E3779B97F4A7C15ULL);
            search_root_varied(pos.board, max_depth, pos.white, time_ms, node_limit,
                               pos.rights, pos.ep, pos.halfmove, pos.ply_count, seed,
                               g_opts.opening_variety_margin, best, score);
        } else {
            search_root(pos.board, max_depth, pos.white, time_ms, node_limit,
                        pos.rights, pos.ep, pos.halfmove, best, score);
        }

        clear_neural_policy();
        clear_search_moves();
        set_search_time_bounds(-1, -1);
        set_ponder_mode(0);

        {
            std::unique_lock<std::mutex> lk(mtx);
            hold_cv.wait(lk, [&] { return !holding; });
        }

        if (core::is_null(best)) best = legals[0];
        bool legal_best = false;
        for (int i = 0; i < n_legal; ++i) {
            if (legals[i] == best) { best = legals[i]; legal_best = true; break; }
        }
        if (!legal_best) best = legals[0];

        std::string bm_line = "bestmove " + move_to_uci(best);
        int pv_f[130], pv_t[130], pv_p[130];
        const int pv_n = get_last_pv(pv_f, pv_t, pv_p, 16);
        if (pv_n >= 2 && pv_f[0] == best.from && pv_t[0] == best.to && pv_p[0] == best.promo) {
            PositionState next_pos = pos;
            if (next_pos.apply_uci_move(move_to_uci(best))) {
                core::Move opp;
                const std::string ponder_str = move_to_uci(pv_f[1], pv_t[1], pv_p[1]);
                if (next_pos.parse_legal_uci(ponder_str, opp)) {
                    bm_line += " ponder " + ponder_str;
                }
            }
        }
        uci_send(bm_line);
    }
};

SearchRunner g_runner;

void on_uci_info(const TeslaUciInfo* info, void* /*user_data*/) {
    if (!info || info->depth <= 0) return;
    std::ostringstream os;
    os << "info depth " << info->depth
       << " seldepth " << std::max(info->depth, info->seldepth);
    if (g_opts.multipv > 1 || info->multipv > 1) {
        os << " multipv " << std::max(1, info->multipv);
    }
    os << " score " << format_uci_score(info->score);
    if (g_opts.uci_show_wdl) {
        os << " wdl " << format_uci_wdl(info->score, get_root_wdl_material());
    }
    if (info->bound == 1) os << " lowerbound";
    else if (info->bound == 2) os << " upperbound";
    os << " nodes " << info->nodes
       << " nps " << info->nps
       << " hashfull " << info->hashfull;
    const long long tbhits = get_last_tbhits();
    if (tbhits > 0) os << " tbhits " << tbhits;
    os << " time " << info->time_ms;
    if (info->pv_len > 0) {
        os << " pv";
        for (int i = 0; i < info->pv_len; ++i) {
            os << ' ' << move_to_uci(info->pv_from[i], info->pv_to[i], info->pv_promo[i]);
        }
    }
    uci_send(os.str());
}

void init_engine_assets() {
    const std::string exe_d = executable_dir();
    const std::vector<std::string> model_dirs{
        exe_d + "/models",
        exe_d + "/../models",
        exe_d,
        exe_d + "/..",
        "models",
        "tesla-engine/wave-network/models",
        "."
    };
    const std::vector<std::string> ckpt_dirs{
        exe_d,
        exe_d + "/..",
        ".",
        "tesla-engine/wave-network"
    };

    const std::string tsw = find_asset(model_dirs, {"tsw_v6.tsw", "tsw_v5_bootstrap_best.tsw"});
    if (!tsw.empty() && meta_eval::runtime().load(tsw)) {
        core::g_use_meta_eval = true;
        g_startup_logs.push_back("TSW Wave Eval loaded: " + tsw);
    }

    const std::string nnue = find_asset(model_dirs, {"tesla_pure_nnue.nnue"});
    if (!nnue.empty() && load_pure_nnue_model(nnue.c_str())) {
        g_opts.nnue_path = nnue;
        g_startup_logs.push_back("Pure NNUE loaded: " + nnue + " (steps=" + std::to_string(get_pure_nnue_steps()) + ")");
    }
    const std::string small_nnue = find_asset(model_dirs, {"tesla_small_nnue.nnue"});
    if (!small_nnue.empty() && load_small_nnue_model(small_nnue.c_str())) {
        g_opts.small_nnue_path = small_nnue;
        g_startup_logs.push_back("Small NNUE loaded: " + small_nnue);
    }
    const std::string lfnn = find_asset(model_dirs, {
        "tesla_policy_v5_bipolar.LFNN", "tesla_policy_v5_bipolar.lfnn",
        "tesla_policy_v3.LFNN", "tesla_policy_v3.lfnn",
        "tesla_policy.LFNN", "tesla_policy.lfnn"
    });
    if (!lfnn.empty() && load_lfnn_model(lfnn.c_str())) {
        g_opts.lf_path = lfnn;
        g_startup_logs.push_back(
            "LF-NN loaded: " + lfnn + " (v" + std::to_string(get_lfnn_version()) +
            ", games=" + std::to_string(get_lfnn_games_trained()) + ")"
        );
    }
    // Pure 64x6 BigNet only at ply==0: skip auto-loading ply>=1 small policy nets at startup
    const std::string fhnn = find_asset(model_dirs, {"tesla_future_m1m2.FHNN", "tesla_future_m1m2.fhnn"});
    if (!fhnn.empty() && load_future_heads_model(fhnn.c_str())) {
        g_opts.future_heads_path = fhnn;
        g_startup_logs.push_back("Future Heads loaded: " + fhnn);
    }
    const std::string ckpt = find_asset(ckpt_dirs, {"spsa_checkpoint_tesla.json"});
    if (!ckpt.empty()) {
        const std::string it = load_spsa_json_checkpoint(ckpt);
        if (!it.empty()) g_opts.ckpt_iter = it;
    }

    // Opening book disabled by default (pure engine evaluation from startpos)

    const std::vector<std::string> syzygy_dirs{
        exe_d + "/syzygy",
        exe_d + "/../syzygy",
        "syzygy",
        "tesla-engine/wave-network/syzygy"
    };
    const std::string syz = find_syzygy_dir(syzygy_dirs);
    if (!syz.empty()) {
        const int card = set_syzygy_path(syz.c_str());
        if (card >= 3) {
            g_opts.syzygy_path = syz;
            g_startup_logs.push_back("Syzygy auto-loaded: " + syz + " (max_pieces=" + std::to_string(card) + ")");
        }
    }

    set_search_threads(g_opts.threads);
    g_opts.hash_mb = set_hash_mb(g_opts.hash_mb);
    set_search_multipv(g_opts.multipv);
    set_phase_aspiration(g_opts.phase_aspiration ? 1 : 0);
    set_dual_nnue_threshold(g_opts.dual_nnue_abs_thresh);
    set_dual_nnue_margin(g_opts.dual_nnue_win_margin);
    set_dual_nnue((g_opts.use_dual_nnue && is_small_nnue_loaded()) ? 1 : 0);
    set_wave_eval_cache(g_opts.eval_cache ? 1 : 0);
    set_contempt(g_opts.contempt);
    set_lfnn_max_ply(g_opts.lfnn_max_ply);
    set_lfnn_scale(g_opts.lfnn_scale);
    set_lfnn_enabled((g_opts.use_lf_movegen && is_lfnn_loaded()) ? 1 : 0);
    set_tiny_lfnn_scale(g_opts.tiny_lfnn_scale);
    set_tiny_lfnn_lmr_scale(g_opts.tiny_lfnn_lmr_scale);
    set_tiny_lfnn_enabled((g_opts.use_tiny_lf_ply1 && is_tiny_lfnn_loaded()) ? 1 : 0);
    set_policy_nnue_scale(g_opts.policy_nnue_scale);
    set_policy_nnue_lmr_scale(g_opts.policy_nnue_lmr_scale);
    set_policy_nnue_enabled((g_opts.use_policy_nnue && is_policy_nnue_loaded()) ? 1 : 0);
    set_handoff_max_ply(g_opts.handoff_max_ply);
    set_handoff_scale(g_opts.handoff_scale);
    set_handoff_lmr_scale(g_opts.handoff_lmr_scale);
    set_handoff_enabled((g_opts.use_handoff_net && is_handoff_loaded()) ? 1 : 0);
    set_root_future_heads((g_opts.use_root_future_heads && is_future_heads_loaded()) ? 1 : 0);
    set_root_opp_heads((g_opts.use_root_opp_heads && is_future_heads_loaded()) ? 1 : 0);
    set_smart_tm(g_opts.use_smart_tm ? 1 : 0);
    set_moves_left((g_opts.use_moves_left && is_moves_left_loaded()) ? 1 : 0);
    set_syzygy_probe_depth(g_opts.syzygy_probe_depth);
    set_syzygy_probe_limit(g_opts.syzygy_probe_limit);
    set_syzygy_50_move_rule(g_opts.syzygy_50_move_rule ? 1 : 0);
    set_uci_info_callback(on_uci_info, nullptr);

    g_pos.set_startpos();
    clear_history();
    push_board_history(g_pos.board);
}

std::vector<std::string> split_ws(const std::string& line) {
    std::istringstream iss(line);
    std::vector<std::string> out;
    std::string tok;
    while (iss >> tok) out.push_back(std::move(tok));
    return out;
}

std::string to_lower(std::string s) {
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return s;
}

bool parse_bool(const std::string& s) {
    const std::string l = to_lower(s);
    return l == "true" || l == "1" || l == "on" || l == "yes";
}

void handle_position(const std::vector<std::string>& tokens) {
    if (tokens.size() < 2) return;
    size_t moves_idx = tokens.size();
    for (size_t i = 1; i < tokens.size(); ++i) {
        if (tokens[i] == "moves") { moves_idx = i; break; }
    }

    std::string norm_fen = "startpos";
    PositionState next;
    if (tokens[1] == "startpos") {
        next.set_startpos();
    } else if (tokens[1] == "fen" && moves_idx > 2) {
        std::string fen;
        for (size_t i = 2; i < moves_idx; ++i) {
            if (i > 2) fen.push_back(' ');
            fen += tokens[i];
        }
        if (next.set_fen(fen)) norm_fen = fen;
        else next.set_startpos();
    } else {
        next.set_startpos();
    }

    std::vector<std::string> moves;
    if (moves_idx + 1 < tokens.size()) {
        moves.assign(tokens.begin() + static_cast<std::ptrdiff_t>(moves_idx + 1), tokens.end());
    }

    std::lock_guard<std::mutex> lk(g_pos_mtx);
    clear_game_history_only();

    g_last_root_fen = norm_fen;
    g_last_moves = moves;

    push_board_history(next.board);
    for (const auto& mv : moves) {
        if (!next.apply_uci_move(mv)) break;
        push_board_history(next.board);
    }
    g_pos = next;
}

GoParams parse_go(const std::vector<std::string>& tokens) {
    GoParams gp;
    size_t i = 1;
    auto is_kw = [](const std::string& t) {
        return t == "wtime" || t == "btime" || t == "winc" || t == "binc"
            || t == "movestogo" || t == "depth" || t == "nodes" || t == "movetime"
            || t == "mate" || t == "infinite" || t == "ponder" || t == "searchmoves";
    };
    while (i < tokens.size()) {
        const std::string& t = tokens[i];
        if (t == "wtime" && i + 1 < tokens.size()) { gp.wtime = std::atoll(tokens[i + 1].c_str()); i += 2; }
        else if (t == "btime" && i + 1 < tokens.size()) { gp.btime = std::atoll(tokens[i + 1].c_str()); i += 2; }
        else if (t == "winc" && i + 1 < tokens.size()) { gp.winc = std::atoll(tokens[i + 1].c_str()); i += 2; }
        else if (t == "binc" && i + 1 < tokens.size()) { gp.binc = std::atoll(tokens[i + 1].c_str()); i += 2; }
        else if (t == "movestogo" && i + 1 < tokens.size()) { gp.movestogo = std::atoi(tokens[i + 1].c_str()); i += 2; }
        else if (t == "depth" && i + 1 < tokens.size()) { gp.depth = std::atoi(tokens[i + 1].c_str()); i += 2; }
        else if (t == "nodes" && i + 1 < tokens.size()) { gp.nodes = std::atoll(tokens[i + 1].c_str()); i += 2; }
        else if (t == "movetime" && i + 1 < tokens.size()) { gp.movetime = std::atoll(tokens[i + 1].c_str()); i += 2; }
        else if (t == "mate" && i + 1 < tokens.size()) { gp.depth = std::max(gp.depth, std::atoi(tokens[i + 1].c_str()) * 2); i += 2; }
        else if (t == "infinite") { gp.infinite = true; ++i; }
        else if (t == "ponder") { gp.ponder = true; ++i; }
        else if (t == "searchmoves") {
            ++i;
            while (i < tokens.size() && !is_kw(tokens[i])) {
                gp.searchmoves.push_back(tokens[i++]);
            }
        } else {
            ++i;
        }
    }
    return gp;
}

void handle_setoption(const std::vector<std::string>& tokens) {
    size_t name_idx = tokens.size(), val_idx = tokens.size();
    for (size_t i = 1; i < tokens.size(); ++i) {
        if (tokens[i] == "name" && name_idx == tokens.size()) name_idx = i + 1;
        else if (tokens[i] == "value" && name_idx < tokens.size()) { val_idx = i; break; }
    }
    if (name_idx >= tokens.size()) return;
    std::string name;
    const size_t name_end = (val_idx < tokens.size()) ? val_idx : tokens.size();
    for (size_t i = name_idx; i < name_end; ++i) {
        if (!name.empty()) name.push_back(' ');
        name += tokens[i];
    }
    name = to_lower(name);

    std::string val;
    if (val_idx + 1 < tokens.size()) {
        for (size_t i = val_idx + 1; i < tokens.size(); ++i) {
            if (!val.empty()) val.push_back(' ');
            val += tokens[i];
        }
    }

    if (name == "threads" || name == "hash" || name == "clear hash" || name == "multipv"
        || name == "phase aspiration" || name == "wave eval cache"
        || name == "nnue model path" || name == "small nnue model path"
        || name == "use dual nnue" || name == "dual nnue abs threshold" || name == "dual nnue window margin"
        || name == "use lf movegen" || name == "lf model path"
        || name == "use tiny lf ply1" || name == "tiny lf model path"
        || name == "tiny lfnn scale" || name == "tiny lfnn lmr scale"
        || name == "use policy nnue" || name == "policy nnue model path"
        || name == "policy nnue scale" || name == "policy nnue lmr scale"
        || name == "use handoff net" || name == "handoff model path"
        || name == "handoff maxply" || name == "handoff scale" || name == "handoff lmr scale"
        || name == "use root rescue" || name == "root rescue model path" || name == "root rescue scale"
        || name == "use root history seed" || name == "use root heatmap" || name == "use root from heatmap" || name == "use root lmr tail"
        || name == "use root future heads" || name == "use root opp refutation" || name == "future heads model path"
        || name == "use smart tm" || name == "use moves left"
        || name == "usemetaeval" || name == "use meta eval" || name == "metaevalpath" || name == "meta eval path"
        || name == "contempt" || name == "uci_showwdl"
        || name == "lfnn maxply" || name == "lfnn scale" || name == "bipolar wiring mask"
        || name == "eval optimism"
        || name == "syzygypath" || name == "syzygyprobedepth"
        || name == "syzygyprobelimit" || name == "syzygy50moverule"
        || name == "ownbook" || name == "own book"
        || name == "bookfile" || name == "book file"
        || name == "bookbestmove" || name == "book best move"
        || name == "bookdepth" || name == "book depth"
        || name == "spsa file") {
        g_runner.stop_and_join();
    }

    if (name == "threads") {
        g_opts.threads = std::clamp(std::atoi(val.c_str()), 1, 128);
        set_search_threads(g_opts.threads);
    } else if (name == "hash") {
        const int req = std::clamp(std::atoi(val.c_str()), 1, 65536);
        g_opts.hash_mb = set_hash_mb(req);
    } else if (name == "clear hash") {
        clear_tt();
    } else if (name == "multipv") {
        g_opts.multipv = std::clamp(std::atoi(val.c_str()), 1, 32);
        set_search_multipv(g_opts.multipv);
    } else if (name == "ponder") {
        g_opts.ponder = parse_bool(val);
    } else if (name == "fixed move time") {
        g_opts.fixed_move_time_ms = std::clamp(std::atoi(val.c_str()), 0, 60000);
    } else if (name == "move overhead") {
        g_opts.move_overhead_ms = std::clamp(std::atoi(val.c_str()), 0, 5000);
    } else if (name == "nnue model path" && !val.empty()) {
        if (load_pure_nnue_model(val.c_str())) g_opts.nnue_path = val;
    } else if (name == "small nnue model path" && !val.empty()) {
        if (load_small_nnue_model(val.c_str())) g_opts.small_nnue_path = val;
    } else if (name == "use dual nnue") {
        g_opts.use_dual_nnue = parse_bool(val);
        set_dual_nnue((g_opts.use_dual_nnue && is_small_nnue_loaded()) ? 1 : 0);
    } else if (name == "dual nnue abs threshold") {
        g_opts.dual_nnue_abs_thresh = std::clamp(std::atoi(val.c_str()), 50, 2000);
        set_dual_nnue_threshold(g_opts.dual_nnue_abs_thresh);
    } else if (name == "dual nnue window margin") {
        g_opts.dual_nnue_win_margin = std::clamp(std::atoi(val.c_str()), 20, 1000);
        set_dual_nnue_margin(g_opts.dual_nnue_win_margin);
    } else if (name == "phase aspiration") {
        g_opts.phase_aspiration = parse_bool(val);
        set_phase_aspiration(g_opts.phase_aspiration ? 1 : 0);
    } else if (name == "wave eval cache") {
        g_opts.eval_cache = parse_bool(val);
        set_wave_eval_cache(g_opts.eval_cache ? 1 : 0);
    } else if (name == "opening variety margin") {
        g_opts.opening_variety_margin = std::clamp(std::atoi(val.c_str()), 0, 200);
    } else if (name == "use lf movegen") {
        g_opts.use_lf_movegen = parse_bool(val);
        set_lfnn_enabled((g_opts.use_lf_movegen && is_lfnn_loaded()) ? 1 : 0);
    } else if (name == "lf model path" && !val.empty()) {
        if (load_lfnn_model(val.c_str())) g_opts.lf_path = val;
    } else if (name == "usemetaeval" || name == "use meta eval") {
        core::g_use_meta_eval = parse_bool(val);
        clear_tt();
    } else if ((name == "metaevalpath" || name == "meta eval path") && !val.empty()) {
        if (meta_eval::runtime().load(val)) {
            clear_tt();
            uci_send("info string MetaEval loaded: " + val
                     + " (features=" + std::to_string(meta_eval::runtime().num_features)
                     + ", embed=" + std::to_string(meta_eval::runtime().embed_dim)
                     + ", hidden=" + std::to_string(meta_eval::runtime().hidden_dim)
                     + ", gen=" + std::to_string(meta_eval::runtime().generation) + ")");
        } else {
            uci_send("info string MetaEval load failed: " + val);
        }
    } else if (name == "contempt") {
        g_opts.contempt = std::clamp(std::atoi(val.c_str()), -200, 200);
        set_contempt(g_opts.contempt);
    } else if (name == "eval optimism") {
        g_opts.eval_optimism = std::clamp(std::atoi(val.c_str()), 0, 200);
        set_eval_optimism(g_opts.eval_optimism);
    } else if (name == "uci_showwdl") {
        g_opts.uci_show_wdl = parse_bool(val);
    } else if (name == "lfnn maxply") {
        g_opts.lfnn_max_ply = std::clamp(std::atoi(val.c_str()), 0, 8);
        set_lfnn_max_ply(g_opts.lfnn_max_ply);
    } else if (name == "lfnn scale") {
        g_opts.lfnn_scale = std::clamp(std::atoi(val.c_str()), 0, 400);
        set_lfnn_scale(g_opts.lfnn_scale);
    } else if (name == "bipolar wiring mask") {
        set_bipolar_wiring_mask(std::atoi(val.c_str()));
    } else if (name == "use tiny lf ply1") {
        g_opts.use_tiny_lf_ply1 = parse_bool(val);
        set_tiny_lfnn_enabled((g_opts.use_tiny_lf_ply1 && is_tiny_lfnn_loaded()) ? 1 : 0);
    } else if (name == "tiny lf model path" && !val.empty()) {
        if (to_lower(val) == "<empty>") val.clear();
        if (!val.empty() && load_tiny_lfnn_model(val.c_str())) {
            g_opts.tiny_lf_path = val;
            set_tiny_lfnn_enabled(g_opts.use_tiny_lf_ply1 ? 1 : 0);
        }
    } else if (name == "tiny lfnn scale") {
        g_opts.tiny_lfnn_scale = std::clamp(std::atoi(val.c_str()), 0, 400);
        set_tiny_lfnn_scale(g_opts.tiny_lfnn_scale);
    } else if (name == "tiny lfnn lmr scale") {
        g_opts.tiny_lfnn_lmr_scale = std::clamp(std::atoi(val.c_str()), 0, 1536);
        set_tiny_lfnn_lmr_scale(g_opts.tiny_lfnn_lmr_scale);
    } else if (name == "use policy nnue") {
        g_opts.use_policy_nnue = parse_bool(val);
        set_policy_nnue_enabled((g_opts.use_policy_nnue && is_policy_nnue_loaded()) ? 1 : 0);
    } else if (name == "policy nnue model path" && !val.empty()) {
        if (to_lower(val) == "<empty>") val.clear();
        if (!val.empty() && load_policy_nnue_model(val.c_str())) {
            g_opts.policy_nnue_path = val;
            set_policy_nnue_enabled(g_opts.use_policy_nnue ? 1 : 0);
        }
    } else if (name == "policy nnue scale") {
        g_opts.policy_nnue_scale = std::clamp(std::atoi(val.c_str()), 0, 400);
        set_policy_nnue_scale(g_opts.policy_nnue_scale);
    } else if (name == "policy nnue lmr scale") {
        g_opts.policy_nnue_lmr_scale = std::clamp(std::atoi(val.c_str()), 0, 1536);
        set_policy_nnue_lmr_scale(g_opts.policy_nnue_lmr_scale);
    } else if (name == "use handoff net") {
        g_opts.use_handoff_net = parse_bool(val);
        set_handoff_enabled((g_opts.use_handoff_net && is_handoff_loaded()) ? 1 : 0);
    } else if (name == "handoff model path" && !val.empty()) {
        if (to_lower(val) == "<empty>") val.clear();
        if (!val.empty() && load_handoff_model(val.c_str())) {
            g_opts.handoff_path = val;
            set_handoff_enabled(g_opts.use_handoff_net ? 1 : 0);
        }
    } else if (name == "handoff maxply") {
        g_opts.handoff_max_ply = std::clamp(std::atoi(val.c_str()), 0, 5);
        set_handoff_max_ply(g_opts.handoff_max_ply);
    } else if (name == "handoff scale") {
        g_opts.handoff_scale = std::clamp(std::atoi(val.c_str()), 0, 400);
        set_handoff_scale(g_opts.handoff_scale);
    } else if (name == "handoff lmr scale") {
        g_opts.handoff_lmr_scale = std::clamp(std::atoi(val.c_str()), 0, 1536);
        set_handoff_lmr_scale(g_opts.handoff_lmr_scale);
    } else if (name == "use root rescue") {
        g_opts.use_root_rescue = parse_bool(val);
        set_root_rescue_enabled((g_opts.use_root_rescue && is_root_rescue_loaded()) ? 1 : 0);
    } else if (name == "root rescue model path" && !val.empty()) {
        if (to_lower(val) == "<empty>") val.clear();
        if (!val.empty() && load_root_rescue_model(val.c_str())) {
            g_opts.root_rescue_path = val;
            set_root_rescue_enabled(g_opts.use_root_rescue ? 1 : 0);
        }
    } else if (name == "root rescue scale") {
        g_opts.root_rescue_scale = std::clamp(std::atoi(val.c_str()), 0, 400);
        set_root_rescue_scale(g_opts.root_rescue_scale);
    } else if (name == "use root history seed") {
        g_opts.use_root_history_seed = parse_bool(val);
        set_root_history_seed(g_opts.use_root_history_seed ? 1 : 0);
    } else if (name == "use root heatmap") {
        g_opts.use_root_heatmap = parse_bool(val);
        set_root_heatmap(g_opts.use_root_heatmap ? 1 : 0);
    } else if (name == "use root from heatmap") {
        g_opts.use_root_from_heatmap = parse_bool(val);
        set_root_from_heatmap(g_opts.use_root_from_heatmap ? 1 : 0);
    } else if (name == "use root lmr tail") {
        g_opts.use_root_lmr_tail = parse_bool(val);
        set_root_lmr_tail(g_opts.use_root_lmr_tail ? 1 : 0);
    } else if (name == "use root future heads") {
        g_opts.use_root_future_heads = parse_bool(val);
        set_root_future_heads((g_opts.use_root_future_heads && is_future_heads_loaded()) ? 1 : 0);
    } else if (name == "use root opp refutation") {
        g_opts.use_root_opp_heads = parse_bool(val);
        set_root_opp_heads((g_opts.use_root_opp_heads && is_future_heads_loaded()) ? 1 : 0);
    } else if (name == "use smart tm") {
        g_opts.use_smart_tm = parse_bool(val);
        set_smart_tm(g_opts.use_smart_tm ? 1 : 0);
    } else if (name == "use moves left") {
        g_opts.use_moves_left = parse_bool(val);
        set_moves_left((g_opts.use_moves_left && is_moves_left_loaded()) ? 1 : 0);
    } else if (name == "future heads model path" && !val.empty()) {
        if (to_lower(val) == "<empty>") val.clear();
        if (!val.empty() && load_future_heads_model(val.c_str())) {
            g_opts.future_heads_path = val;
            set_root_future_heads(g_opts.use_root_future_heads ? 1 : 0);
            set_root_opp_heads(g_opts.use_root_opp_heads ? 1 : 0);
            set_moves_left((g_opts.use_moves_left && is_moves_left_loaded()) ? 1 : 0);
        }
    } else if (name == "syzygypath") {
        if (to_lower(val) == "<empty>") val.clear();
        g_opts.syzygy_path = val;
        const int card = set_syzygy_path(val.c_str());
        if (!val.empty()) {
            uci_send("info string Syzygy loaded max_pieces=" + std::to_string(card));
        }
    } else if (name == "syzygyprobedepth") {
        g_opts.syzygy_probe_depth = std::clamp(std::atoi(val.c_str()), 1, 64);
        set_syzygy_probe_depth(g_opts.syzygy_probe_depth);
    } else if (name == "syzygyprobelimit") {
        g_opts.syzygy_probe_limit = std::clamp(std::atoi(val.c_str()), 0, 7);
        set_syzygy_probe_limit(g_opts.syzygy_probe_limit);
    } else if (name == "syzygy50moverule") {
        g_opts.syzygy_50_move_rule = parse_bool(val);
        set_syzygy_50_move_rule(g_opts.syzygy_50_move_rule ? 1 : 0);
    } else if (name == "ownbook" || name == "own book") {
        g_opts.own_book = parse_bool(val);
    } else if (name == "bookfile" || name == "book file") {
        if (to_lower(val) == "<empty>") val.clear();
        if (val.empty()) {
            g_opts.book_file.clear();
            clear_opening_book();
        } else if (load_opening_book(val.c_str())) {
            g_opts.book_file = val;
            uci_send("info string Polyglot book loaded entries=" + std::to_string(get_opening_book_entries()));
        } else {
            uci_send("info string Failed to load Polyglot book: " + val);
        }
    } else if (name == "bookbestmove" || name == "book best move") {
        g_opts.book_best_move = parse_bool(val);
    } else if (name == "bookdepth" || name == "book depth") {
        g_opts.book_depth = std::clamp(std::atoi(val.c_str()), 0, 100);
    } else if (name == "spsa file" && !val.empty()) {
        const std::string it = load_spsa_json_checkpoint(val);
        if (!it.empty()) uci_send("info string SPSA loaded: " + val + " (iter=" + it + ")");
    }
}

void cmd_uci() {
    uci_send(std::string("id name ") + ENGINE_NAME);
    uci_send(std::string("id author ") + ENGINE_AUTHOR);
    uci_send("option name Threads type spin default " + std::to_string(g_opts.threads) + " min 1 max 128");
    uci_send("option name Hash type spin default " + std::to_string(g_opts.hash_mb) + " min 1 max 65536");
    uci_send("option name Clear Hash type button");
    uci_send("option name MultiPV type spin default " + std::to_string(g_opts.multipv) + " min 1 max 32");
    uci_send(std::string("option name Ponder type check default ") + (g_opts.ponder ? "true" : "false"));
    uci_send("option name Fixed Move Time type spin default " + std::to_string(g_opts.fixed_move_time_ms) + " min 0 max 60000");
    uci_send("option name Move Overhead type spin default " + std::to_string(g_opts.move_overhead_ms) + " min 0 max 5000");
    uci_send("option name NNUE Model Path type string default " + g_opts.nnue_path);
    uci_send("option name Small NNUE Model Path type string default " + (g_opts.small_nnue_path.empty() ? std::string("<empty>") : g_opts.small_nnue_path));
    uci_send(std::string("option name Use Dual NNUE type check default ") + (g_opts.use_dual_nnue ? "true" : "false"));
    uci_send("option name Dual NNUE Abs Threshold type spin default " + std::to_string(g_opts.dual_nnue_abs_thresh) + " min 50 max 2000");
    uci_send("option name Dual NNUE Window Margin type spin default " + std::to_string(g_opts.dual_nnue_win_margin) + " min 20 max 1000");
    uci_send(std::string("option name Phase Aspiration type check default ") + (g_opts.phase_aspiration ? "true" : "false"));
    uci_send(std::string("option name Wave Eval Cache type check default ") + (g_opts.eval_cache ? "true" : "false"));
    uci_send("option name Opening Variety Margin type spin default " + std::to_string(g_opts.opening_variety_margin) + " min 0 max 200");
    uci_send(std::string("option name Use LF MoveGen type check default ") + (g_opts.use_lf_movegen ? "true" : "false"));
    uci_send("option name LF Model Path type string default " + g_opts.lf_path);
    uci_send("option name Contempt type spin default " + std::to_string(g_opts.contempt) + " min -200 max 200");
    uci_send("option name Eval Optimism type spin default " + std::to_string(g_opts.eval_optimism) + " min 0 max 200");
    uci_send(std::string("option name UCI_ShowWDL type check default ") + (g_opts.uci_show_wdl ? "true" : "false"));
    uci_send("option name LFNN MaxPly type spin default " + std::to_string(g_opts.lfnn_max_ply) + " min 0 max 8");
    uci_send("option name LFNN Scale type spin default " + std::to_string(g_opts.lfnn_scale) + " min 0 max 400");
    uci_send("option name Bipolar Wiring Mask type spin default 9 min 0 max 15");
    uci_send(std::string("option name Use Tiny LF Ply1 type check default ") + (g_opts.use_tiny_lf_ply1 ? "true" : "false"));
    uci_send("option name Tiny LF Model Path type string default " + (g_opts.tiny_lf_path.empty() ? std::string("<empty>") : g_opts.tiny_lf_path));
    uci_send("option name Tiny LFNN Scale type spin default " + std::to_string(g_opts.tiny_lfnn_scale) + " min 0 max 400");
    uci_send("option name Tiny LFNN LMR Scale type spin default " + std::to_string(g_opts.tiny_lfnn_lmr_scale) + " min 0 max 1536");
    uci_send(std::string("option name Use Policy NNUE type check default ") + (g_opts.use_policy_nnue ? "true" : "false"));
    uci_send("option name Policy NNUE Model Path type string default " + (g_opts.policy_nnue_path.empty() ? std::string("<empty>") : g_opts.policy_nnue_path));
    uci_send("option name Policy NNUE Scale type spin default " + std::to_string(g_opts.policy_nnue_scale) + " min 0 max 400");
    uci_send("option name Policy NNUE LMR Scale type spin default " + std::to_string(g_opts.policy_nnue_lmr_scale) + " min 0 max 1536");
    uci_send(std::string("option name Use Handoff Net type check default ") + (g_opts.use_handoff_net ? "true" : "false"));
    uci_send("option name Handoff Model Path type string default " + (g_opts.handoff_path.empty() ? std::string("<empty>") : g_opts.handoff_path));
    uci_send("option name Handoff MaxPly type spin default " + std::to_string(g_opts.handoff_max_ply) + " min 0 max 5");
    uci_send("option name Handoff Scale type spin default " + std::to_string(g_opts.handoff_scale) + " min 0 max 400");
    uci_send("option name Handoff LMR Scale type spin default " + std::to_string(g_opts.handoff_lmr_scale) + " min 0 max 1536");
    uci_send(std::string("option name Use Root Rescue type check default ") + (g_opts.use_root_rescue ? "true" : "false"));
    uci_send("option name Root Rescue Model Path type string default " + (g_opts.root_rescue_path.empty() ? std::string("<empty>") : g_opts.root_rescue_path));
    uci_send("option name Root Rescue Scale type spin default " + std::to_string(g_opts.root_rescue_scale) + " min 0 max 400");
    uci_send(std::string("option name Use Root History Seed type check default ") + (g_opts.use_root_history_seed ? "true" : "false"));
    uci_send(std::string("option name Use Root Heatmap type check default ") + (g_opts.use_root_heatmap ? "true" : "false"));
    uci_send(std::string("option name Use Root From Heatmap type check default ") + (g_opts.use_root_from_heatmap ? "true" : "false"));
    uci_send(std::string("option name Use Root LMR Tail type check default ") + (g_opts.use_root_lmr_tail ? "true" : "false"));
    uci_send(std::string("option name Use Root Future Heads type check default ") + (g_opts.use_root_future_heads ? "true" : "false"));
    uci_send(std::string("option name Use Root Opp Refutation type check default ") + (g_opts.use_root_opp_heads ? "true" : "false"));
    uci_send("option name Future Heads Model Path type string default " + (g_opts.future_heads_path.empty() ? std::string("<empty>") : g_opts.future_heads_path));
    uci_send(std::string("option name Use Smart TM type check default ") + (g_opts.use_smart_tm ? "true" : "false"));
    uci_send(std::string("option name UseMetaEval type check default ") + (core::g_use_meta_eval ? "true" : "false"));
    uci_send("option name MetaEvalPath type string default <empty>");
    uci_send(std::string("option name Use Moves Left type check default ") + (g_opts.use_moves_left ? "true" : "false"));
    uci_send("option name SyzygyPath type string default " + (g_opts.syzygy_path.empty() ? std::string("<empty>") : g_opts.syzygy_path));
    uci_send("option name SyzygyProbeDepth type spin default " + std::to_string(g_opts.syzygy_probe_depth) + " min 1 max 64");
    uci_send("option name SyzygyProbeLimit type spin default " + std::to_string(g_opts.syzygy_probe_limit) + " min 0 max 7");
    uci_send(std::string("option name Syzygy50MoveRule type check default ") + (g_opts.syzygy_50_move_rule ? "true" : "false"));
    uci_send(std::string("option name OwnBook type check default ") + (g_opts.own_book ? "true" : "false"));
    uci_send("option name BookFile type string default " + (g_opts.book_file.empty() ? std::string("<empty>") : g_opts.book_file));
    uci_send(std::string("option name BookBestMove type check default ") + (g_opts.book_best_move ? "true" : "false"));
    uci_send("option name BookDepth type spin default " + std::to_string(g_opts.book_depth) + " min 0 max 100");
    uci_send("option name SPSA File type string default <empty>");
    for (const auto& s : g_startup_logs) uci_send("info string " + s);
    uci_send(std::string("info string mode=NativeC++ | threads=") + std::to_string(g_opts.threads)
             + " | hash=" + std::to_string(g_opts.hash_mb) + "MB"
             + " | pure_nnue=" + (is_pure_nnue_loaded() ? "ON" : "FALLBACK")
             + " | small_nnue=" + (is_small_nnue_loaded() ? "ON" : "OFF")
             + " | dual_nnue=" + (get_dual_nnue() ? "ON" : "OFF")
             + " | lf_movegen=" + (is_lfnn_loaded() ? "ON" : "OFF")
             + " | tiny_ply1=" + (is_tiny_lfnn_loaded() ? (get_tiny_lfnn_enabled() ? "ON" : "OFF") : "NONE")
             + " | pol_nnue=" + (is_policy_nnue_loaded() ? (get_policy_nnue_enabled() ? "ON" : "OFF") : "NONE")
             + " | handoff=" + (is_handoff_loaded() ? (get_handoff_enabled() ? "ON" : "OFF") : "NONE")
             + " | root_rescue=" + (is_root_rescue_loaded() ? (get_root_rescue_enabled() ? "ON" : "OFF") : "NONE")
             + " | future_heads=" + (is_future_heads_loaded() ? (get_root_future_heads() ? "ON" : "OFF") : "NONE")
             + " | opp_m1=" + (is_future_heads_loaded() ? (get_root_opp_heads() ? "ON" : "OFF") : "NONE")
             + " | smart_tm=" + (get_smart_tm() ? "ON" : "OFF")
             + " | moves_left=" + (is_moves_left_loaded() ? (get_moves_left() ? "ON" : "OFF") : "NONE")
             + " | syzygy=" + std::to_string(get_syzygy_max_cardinality())
             + " | book=" + std::to_string(get_opening_book_entries())
             + " | checkpoint=" + g_opts.ckpt_iter);
    uci_send("uciok");
}

void run_bench(int hash_mb, int threads, int depth) {
    static constexpr const char* BENCH_FENS[] = {
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 10",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        "r1bqkbnr/pp1ppppp/2n5/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
        "r1bqk1nr/pppp1ppp/2n5/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
        "rnbqkb1r/ppp2ppp/4pn2/3p4/2PP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 0 4",
        "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 4 7",
        "r2q1rk1/1pp2ppp/p1np1n2/2b1p1B1/4P3/1BNP1N2/PPP2PPP/R2Q1RK1 b - - 1 9",
        "r2qkb1r/pp1bpppp/2np1n2/8/3NP3/2N5/PPP1BPPP/R1BQK2R w KQkq - 2 7",
        "r1b2rk1/2q1bppp/p2p1n2/np2p3/3PP3/1BN2N2/PPB2PPP/R1BQR1K1 w - - 0 12",
        "r2qr1k1/pbpn1ppp/1p1bpn2/3p4/2PP4/1PN1PN2/PB2BPPP/R2QR1K1 w - - 0 11",
        "2rr3k/1p3pp1/p2bpq1p/3n4/3P4/1B3NP1/PP1Q1P1P/3RR1K1 w - - 0 21",
        "r1b1k2r/pp2qppp/2n1pn2/3p4/1bPP4/2N1PN2/PP2BPPP/R1BQK2R w KQkq - 2 8",
        "3r2k1/p4ppp/1p2p3/2q1P3/2P5/1P3QP1/P4P1P/3R2K1 w - - 0 25",
        "8/5pk1/6p1/3P3p/4B3/6P1/5P1P/2b3K1 w - - 0 40",
        "8/p3k1pp/1p6/8/2P5/1P2K3/P5PP/8 w - - 0 35",
        "4r1k1/p4ppp/1p6/3B4/8/2n2P2/P5PP/2R3K1 w - - 0 28",
        "8/1p3pk1/p5p1/P2p3p/1P1P3P/2P3P1/5PK1/8 b - - 0 40",
        "2r3k1/1p1qbppp/p2p1n2/4p3/4P3/1NN1BP2/PPPQ2PP/2KR3R w - - 0 14",
        "r3r1k1/pp1n1ppp/2pbpn2/3p4/2PP4/1PN1PN2/PB1QBPPP/R3R1K1 w - - 0 12",
        "8/3k4/8/3PK3/8/8/8/8 w - - 0 50"
    };

    g_runner.stop_and_join();

    PositionState saved_pos;
    {
        std::lock_guard<std::mutex> lk(g_pos_mtx);
        saved_pos = g_pos;
    }
    const int saved_hash = g_opts.hash_mb;
    const int saved_threads = g_opts.threads;

    const int use_hash = std::clamp(hash_mb, 1, 65536);
    const int use_threads = std::clamp(threads, 1, 128);
    const int use_depth = std::clamp(depth, 1, 32);

    set_uci_info_callback(nullptr, nullptr);
    clear_neural_policy();
    clear_search_moves();
    set_ponder_mode(0);
    set_search_time_bounds(-1, -1);
    reset_stop_search();
    set_search_threads(use_threads);
    set_hash_mb(use_hash);
    clear_history();

    long long total_nodes = 0;
    long long total_ms = 0;
    const int num_fens = static_cast<int>(sizeof(BENCH_FENS) / sizeof(BENCH_FENS[0]));
    for (int i = 0; i < num_fens; ++i) {
        PositionState bp;
        bp.set_fen(BENCH_FENS[i]);
        clear_game_history_only();
        push_board_history(bp.board);

        core::Move best = core::NO_MOVE;
        int score = 0;
        const auto t0 = std::chrono::steady_clock::now();
        search_root(bp.board, use_depth, bp.white, -1, -1, bp.rights, bp.ep, bp.halfmove, best, score);
        const long long pos_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0
        ).count();
        const long long pos_nodes = get_last_node_count();
        total_ms += pos_ms;
        total_nodes += pos_nodes;

        uci_send("Position: " + std::to_string(i + 1) + "/" + std::to_string(num_fens)
                 + " best=" + move_to_uci(best)
                 + " score=" + std::to_string(score)
                 + " nodes=" + std::to_string(pos_nodes));
    }

    const long long eff_ms = std::max(1LL, total_ms);
    const long long nps = (total_nodes * 1000LL) / eff_ms;
    uci_send("===========================");
    uci_send("Total time (ms) : " + std::to_string(eff_ms));
    uci_send("Nodes searched  : " + std::to_string(total_nodes));
    uci_send("Nodes/second    : " + std::to_string(nps));

    set_hash_mb(saved_hash);
    set_search_threads(saved_threads);
    set_uci_info_callback(on_uci_info, nullptr);
    {
        std::lock_guard<std::mutex> lk(g_pos_mtx);
        g_pos = saved_pos;
    }
    clear_history();
    push_board_history(saved_pos.board);
}

} // namespace

int main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    init_engine_assets();

    if (argc >= 2 && to_lower(argv[1]) == "bench") {
        const int hash_mb = (argc >= 3) ? std::atoi(argv[2]) : 16;
        const int threads = (argc >= 4) ? std::atoi(argv[3]) : 1;
        const int depth   = (argc >= 5) ? std::atoi(argv[4]) : 10;
        run_bench(hash_mb, threads, depth);
        g_runner.shutdown();
        return 0;
    }

    std::string line;
    while (std::getline(std::cin, line)) {
        const auto tokens = split_ws(line);
        if (tokens.empty()) continue;
        const std::string cmd = to_lower(tokens[0]);

        if (cmd == "uci") {
            cmd_uci();
        } else if (cmd == "isready") {
            uci_send("readyok");
        } else if (cmd == "ucinewgame") {
            g_runner.stop_and_join();
            std::lock_guard<std::mutex> lk(g_pos_mtx);
            g_pos.set_startpos();
            g_last_root_fen = "__none__";
            g_last_moves.clear();
            clear_history();
            push_board_history(g_pos.board);
        } else if (cmd == "setoption") {
            handle_setoption(tokens);
        } else if (cmd == "position") {
            g_runner.stop_and_join();
            handle_position(tokens);
        } else if (cmd == "go") {
            const GoParams gp = parse_go(tokens);
            if (tokens.size() >= 3 && tokens[1] == "perft") {
                const int d = std::clamp(std::atoi(tokens[2].c_str()), 1, 10);
                PositionState p;
                { std::lock_guard<std::mutex> lk(g_pos_mtx); p = g_pos; }
                const auto t0 = std::chrono::steady_clock::now();
                const unsigned long long nodes = run_perft(p.board, p.white ? 1 : 0, p.rights, p.ep, d, 1);
                const auto ms = std::max(1LL, std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t0).count());
                uci_send("Nodes searched: " + std::to_string(nodes) + " (" + std::to_string((nodes * 1000ULL) / ms) + " nps)");
            } else {
                PositionState snap;
                { std::lock_guard<std::mutex> lk(g_pos_mtx); snap = g_pos; }
                g_runner.start_go(snap, gp);
            }
        } else if (cmd == "perft") {
            const int d = (tokens.size() >= 2) ? std::clamp(std::atoi(tokens[1].c_str()), 1, 10) : 1;
            PositionState p;
            { std::lock_guard<std::mutex> lk(g_pos_mtx); p = g_pos; }
            const auto t0 = std::chrono::steady_clock::now();
            const unsigned long long nodes = run_perft(p.board, p.white ? 1 : 0, p.rights, p.ep, d, 1);
            const auto ms = std::max(1LL, std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t0).count());
            uci_send("Nodes searched: " + std::to_string(nodes) + " (" + std::to_string((nodes * 1000ULL) / ms) + " nps)");
        } else if (cmd == "bench") {
            const int hash_mb = (tokens.size() >= 2) ? std::atoi(tokens[1].c_str()) : 16;
            const int threads = (tokens.size() >= 3) ? std::atoi(tokens[2].c_str()) : 1;
            const int depth   = (tokens.size() >= 4) ? std::atoi(tokens[3].c_str()) : 10;
            run_bench(hash_mb, threads, depth);
        } else if (cmd == "datagen") {
            g_runner.stop_and_join();
            int       dg_depth = 64;
            long long dg_nodes = 1000;
            for (size_t i = 1; i + 1 < tokens.size(); i += 2) {
                if (tokens[i] == "depth") { dg_depth = std::clamp(std::atoi(tokens[i + 1].c_str()), 1, 64); dg_nodes = 0; }
                else if (tokens[i] == "nodes") { dg_nodes = std::max(1LL, std::atoll(tokens[i + 1].c_str())); }
            }
            PositionState p;
            { std::lock_guard<std::mutex> lk(g_pos_mtx); p = g_pos; }
            core::Move best{};
            int        score = 0;
            set_search_time_bounds(-1, -1);
            search_root(p.board, dg_depth, p.white, 0, dg_nodes, p.rights, p.ep, p.halfmove, best, score);
            PositionState leaf = p;
            int pv_f[64], pv_t[64], pv_p[64];
            const int pv_n = get_last_pv(pv_f, pv_t, pv_p, 64);
            for (int k = 0; k < pv_n; ++k) {
                if (!leaf.apply_uci_move(move_to_uci(pv_f[k], pv_t[k], pv_p[k]))) break;
            }
            uci_send("DATA fen_root=" + p.to_fen()
                     + " | fen_pv_leaf=" + leaf.to_fen()
                     + " | score_cp=" + std::to_string(score)
                     + " | bestmove=" + move_to_uci(best));
        } else if (cmd == "ponderhit") {
            g_runner.ponderhit();
        } else if (cmd == "stop") {
            g_runner.stop_and_join();
        } else if (cmd == "d" || cmd == "eval") {
            PositionState p;
            { std::lock_guard<std::mutex> lk(g_pos_mtx); p = g_pos; }
            const int raw = evaluate_position(p.board, p.white ? 1 : 0);
            const int white_cp = p.white ? raw : -raw;
            uci_send("info string FEN: " + p.to_fen() + " | Static Eval (White): "
                     + (white_cp >= 0 ? "+" : "") + std::to_string(white_cp) + " cp");
        } else if (cmd == "quit") {
            g_runner.stop_and_join();
            break;
        }
    }

    g_runner.shutdown();
    return 0;
}
