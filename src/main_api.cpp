#include "search.h"
#include "eval.h"
#include "board.h"
#include "movegen.h"
#include "polyglot.h"
#include "lfnn_v4_eval.h"

#if defined(_WIN32) && !defined(TESLA_STATIC_EXE)
    #define EXPORT __declspec(dllexport)
#else
    #define EXPORT
#endif

// Sense mechanisms removed

namespace core {
    bool g_use_neural_policy = false;
    alignas(64) float g_neural_policy[4096] = {0.0f};
    bool g_use_root_neural_policy = false;
    alignas(64) float g_root_neural_policy[4096] = {0.0f};
    bool g_root_bipolar_active = false;
    bool g_root_bipolar_tension = false;
    float g_root_bipolar_alpha = 0.5f;
    float g_root_top1_prob = 0.0f;
    float g_root_top1_gap = 0.0f;
    float g_root_opp_max_prob = 0.0f;
    int g_root_top1_idx = -1;
    int g_root_atk_best_idx = -1;
    int g_root_def_best_idx = -1;
    int g_bipolar_wiring_mask = 9; // Timeline 4 Main Branch: Bipolar_Time (1) + Bipolar_Aspiration (8)
    bool g_lfnn_search_enabled = true;
    int g_lfnn_max_ply = 0;
    int g_lfnn_scale_pct = 100;
    int g_lfnn_min_depth = 4;
    bool g_use_tiny_ply1 = false;
    int g_tiny_lfnn_scale_pct = 100;
    int g_tiny_lfnn_lmr_scale = 384;
    bool g_use_policy_nnue = false;
    int g_policy_nnue_scale_pct = 100;
    int g_policy_nnue_lmr_scale = 384;
    bool g_use_handoff_net = false;
    int g_handoff_max_ply = 1;
    int g_handoff_scale_pct = 15;
    int g_handoff_lmr_scale = 128;
    bool g_use_root_rescue = false;
    int g_root_rescue_scale_pct = 75;
    bool g_use_root_history_seed = true;
    bool g_use_root_heatmap = true;
    bool g_use_root_from_heatmap = true;
    bool g_root_heatmap_valid = false;
    bool g_use_root_lmr_tail = true;
    bool g_root_prob_valid = false;
    bool g_use_root_future_heads = false;
    bool g_use_root_opp_heads = true;
    bool g_use_smart_tm = true;
    bool g_use_moves_left = true;
    bool g_root_moves_left_valid = false;
    float g_root_pred_moves_left = 30.0f;
    bool g_root_future_valid = false;
    bool g_root_opp_valid = false;
    alignas(64) int g_root_dest_bonus[64] = {};
    alignas(64) int g_root_from_bonus[64] = {};
    alignas(64) int g_root_opp_from_bonus[64] = {};
    alignas(64) int g_root_opp_to_bonus[64] = {};
    alignas(64) int g_root_our2_from_bonus[64] = {};
    alignas(64) int g_root_our2_to_bonus[64] = {};
    alignas(64) float g_root_prob[4096] = {};
    bool g_root_handoff_valid = false;
    bool g_root_handoff_white = true;
    uint64_t g_root_handoff_epoch = 0;
    alignas(64) float g_root_handoff_s0[64 * 32] = {0.0f};
}

namespace {
#if defined(__AVX512F__)
__attribute__((always_inline)) inline __m512 lfnn_fmadd512(__m512 a, __m512 b, __m512 c) {
    return _mm512_fmadd_ps(a, b, c);
}
#elif defined(__AVX2__)
__attribute__((always_inline)) inline __m256 lfnn_fmadd256(__m256 a, __m256 b, __m256 c) {
#if defined(__FMA__)
    return _mm256_fmadd_ps(a, b, c);
#else
    return _mm256_add_ps(_mm256_mul_ps(a, b), c);
#endif
}
#endif

template <bool APPLY_RELU, int TILES, int STRIDE_K>
inline void lfnn_gemv64_sparse(
    const float* __restrict bias,
    const float* __restrict w_blk,
    const int* __restrict nz_idx,
    const float* __restrict nz_val,
    int nnz,
    float* __restrict out) {
#if defined(__AVX512F__)
    const __m512 vzero = _mm512_setzero_ps();
    for (int t = 0; t < TILES; ++t) {
        const float* bp = bias + t * 64;
        __m512 a0 = _mm512_load_ps(bp + 0),  a1 = _mm512_load_ps(bp + 16);
        __m512 a2 = _mm512_load_ps(bp + 32), a3 = _mm512_load_ps(bp + 48);
        const float* wbase = w_blk + t * (STRIDE_K * 64);
        for (int m = 0; m < nnz; ++m) {
            const __m512 vh = _mm512_set1_ps(nz_val[m]);
            const float* wp = wbase + nz_idx[m] * 64;
            a0 = lfnn_fmadd512(vh, _mm512_load_ps(wp + 0),  a0);
            a1 = lfnn_fmadd512(vh, _mm512_load_ps(wp + 16), a1);
            a2 = lfnn_fmadd512(vh, _mm512_load_ps(wp + 32), a2);
            a3 = lfnn_fmadd512(vh, _mm512_load_ps(wp + 48), a3);
        }
        if constexpr (APPLY_RELU) {
            a0 = _mm512_max_ps(vzero, a0); a1 = _mm512_max_ps(vzero, a1);
            a2 = _mm512_max_ps(vzero, a2); a3 = _mm512_max_ps(vzero, a3);
        }
        float* op = out + t * 64;
        _mm512_storeu_ps(op + 0,  a0); _mm512_storeu_ps(op + 16, a1);
        _mm512_storeu_ps(op + 32, a2); _mm512_storeu_ps(op + 48, a3);
    }
#elif defined(__AVX2__)
    const __m256 vzero = _mm256_setzero_ps();
    for (int t = 0; t < TILES; ++t) {
        const float* bp = bias + t * 64;
        __m256 a0 = _mm256_load_ps(bp + 0),  a1 = _mm256_load_ps(bp + 8);
        __m256 a2 = _mm256_load_ps(bp + 16), a3 = _mm256_load_ps(bp + 24);
        __m256 a4 = _mm256_load_ps(bp + 32), a5 = _mm256_load_ps(bp + 40);
        __m256 a6 = _mm256_load_ps(bp + 48), a7 = _mm256_load_ps(bp + 56);
        const float* wbase = w_blk + t * (STRIDE_K * 64);
        for (int m = 0; m < nnz; ++m) {
            const __m256 vh = _mm256_set1_ps(nz_val[m]);
            const float* wp = wbase + nz_idx[m] * 64;
            a0 = lfnn_fmadd256(vh, _mm256_load_ps(wp + 0),  a0);
            a1 = lfnn_fmadd256(vh, _mm256_load_ps(wp + 8),  a1);
            a2 = lfnn_fmadd256(vh, _mm256_load_ps(wp + 16), a2);
            a3 = lfnn_fmadd256(vh, _mm256_load_ps(wp + 24), a3);
            a4 = lfnn_fmadd256(vh, _mm256_load_ps(wp + 32), a4);
            a5 = lfnn_fmadd256(vh, _mm256_load_ps(wp + 40), a5);
            a6 = lfnn_fmadd256(vh, _mm256_load_ps(wp + 48), a6);
            a7 = lfnn_fmadd256(vh, _mm256_load_ps(wp + 56), a7);
        }
        if constexpr (APPLY_RELU) {
            a0 = _mm256_max_ps(vzero, a0); a1 = _mm256_max_ps(vzero, a1);
            a2 = _mm256_max_ps(vzero, a2); a3 = _mm256_max_ps(vzero, a3);
            a4 = _mm256_max_ps(vzero, a4); a5 = _mm256_max_ps(vzero, a5);
            a6 = _mm256_max_ps(vzero, a6); a7 = _mm256_max_ps(vzero, a7);
        }
        float* op = out + t * 64;
        _mm256_storeu_ps(op + 0,  a0); _mm256_storeu_ps(op + 8,  a1);
        _mm256_storeu_ps(op + 16, a2); _mm256_storeu_ps(op + 24, a3);
        _mm256_storeu_ps(op + 32, a4); _mm256_storeu_ps(op + 40, a5);
        _mm256_storeu_ps(op + 48, a6); _mm256_storeu_ps(op + 56, a7);
    }
#else
    for (int t = 0; t < TILES; ++t) {
        const float* bp = bias + t * 64;
        float acc[64];
        for (int o = 0; o < 64; ++o) acc[o] = bp[o];
        const float* wbase = w_blk + t * (STRIDE_K * 64);
        for (int m = 0; m < nnz; ++m) {
            const float vh = nz_val[m];
            const float* wp = wbase + nz_idx[m] * 64;
            for (int o = 0; o < 64; ++o) acc[o] += vh * wp[o];
        }
        float* op = out + t * 64;
        for (int o = 0; o < 64; ++o) {
            float v = acc[o];
            if constexpr (APPLY_RELU) v = (v > 0.0f) ? v : 0.0f;
            op[o] = v;
        }
    }
#endif
}

inline void lfnn_fc1_relu(
    const float* __restrict b_fc1,
    const float* const* rows,
    int n_rows,
    float* __restrict h1) {
#if defined(__AVX512F__)
    const __m512 vzero = _mm512_setzero_ps();
    for (int c = 0; c < 256; c += 64) {
        __m512 a0 = _mm512_load_ps(b_fc1 + c + 0),  a1 = _mm512_load_ps(b_fc1 + c + 16);
        __m512 a2 = _mm512_load_ps(b_fc1 + c + 32), a3 = _mm512_load_ps(b_fc1 + c + 48);
        for (int r = 0; r < n_rows; ++r) {
            const float* rp = rows[r] + c;
            a0 = _mm512_add_ps(a0, _mm512_load_ps(rp + 0));
            a1 = _mm512_add_ps(a1, _mm512_load_ps(rp + 16));
            a2 = _mm512_add_ps(a2, _mm512_load_ps(rp + 32));
            a3 = _mm512_add_ps(a3, _mm512_load_ps(rp + 48));
        }
        _mm512_store_ps(h1 + c + 0,  _mm512_max_ps(vzero, a0));
        _mm512_store_ps(h1 + c + 16, _mm512_max_ps(vzero, a1));
        _mm512_store_ps(h1 + c + 32, _mm512_max_ps(vzero, a2));
        _mm512_store_ps(h1 + c + 48, _mm512_max_ps(vzero, a3));
    }
#elif defined(__AVX2__)
    const __m256 vzero = _mm256_setzero_ps();
    for (int c = 0; c < 256; c += 64) {
        __m256 a0 = _mm256_load_ps(b_fc1 + c + 0),  a1 = _mm256_load_ps(b_fc1 + c + 8);
        __m256 a2 = _mm256_load_ps(b_fc1 + c + 16), a3 = _mm256_load_ps(b_fc1 + c + 24);
        __m256 a4 = _mm256_load_ps(b_fc1 + c + 32), a5 = _mm256_load_ps(b_fc1 + c + 40);
        __m256 a6 = _mm256_load_ps(b_fc1 + c + 48), a7 = _mm256_load_ps(b_fc1 + c + 56);
        for (int r = 0; r < n_rows; ++r) {
            const float* rp = rows[r] + c;
            a0 = _mm256_add_ps(a0, _mm256_load_ps(rp + 0));
            a1 = _mm256_add_ps(a1, _mm256_load_ps(rp + 8));
            a2 = _mm256_add_ps(a2, _mm256_load_ps(rp + 16));
            a3 = _mm256_add_ps(a3, _mm256_load_ps(rp + 24));
            a4 = _mm256_add_ps(a4, _mm256_load_ps(rp + 32));
            a5 = _mm256_add_ps(a5, _mm256_load_ps(rp + 40));
            a6 = _mm256_add_ps(a6, _mm256_load_ps(rp + 48));
            a7 = _mm256_add_ps(a7, _mm256_load_ps(rp + 56));
        }
        _mm256_store_ps(h1 + c + 0,  _mm256_max_ps(vzero, a0));
        _mm256_store_ps(h1 + c + 8,  _mm256_max_ps(vzero, a1));
        _mm256_store_ps(h1 + c + 16, _mm256_max_ps(vzero, a2));
        _mm256_store_ps(h1 + c + 24, _mm256_max_ps(vzero, a3));
        _mm256_store_ps(h1 + c + 32, _mm256_max_ps(vzero, a4));
        _mm256_store_ps(h1 + c + 40, _mm256_max_ps(vzero, a5));
        _mm256_store_ps(h1 + c + 48, _mm256_max_ps(vzero, a6));
        _mm256_store_ps(h1 + c + 56, _mm256_max_ps(vzero, a7));
    }
#else
    for (int i = 0; i < 256; ++i) h1[i] = b_fc1[i];
    for (int r = 0; r < n_rows; ++r) {
        const float* rp = rows[r];
        for (int i = 0; i < 256; ++i) h1[i] += rp[i];
    }
    for (int i = 0; i < 256; ++i) if (h1[i] < 0.0f) h1[i] = 0.0f;
#endif
}
} // namespace

// =============================== Neural Move Generator (LF-NN) ==================
struct LFNNModel {
    struct alignas(64) WeightsStorage {
        alignas(64) float w_fc1_t[773 * 256];
        alignas(64) float b_fc1[256];
        alignas(64) float w_fc2_blk[256 * 128]; // [tile64 = 0..1][i = 0..255][64]
        alignas(64) float b_fc2[128];
        alignas(64) float w_out_blk[128 * 4096]; // [tile64 = 0..63][i = 0..127][64]
        alignas(64) float b_out[4096];
        alignas(64) float w_out_rows[4096 * 128]; // [move_idx = 0..4095][0..127]
    };

    // Timeline 2: LFNN v3 Spatial SE-ResNet + Q*K^T Attention Policy (Root-only)
    struct V3ResBlock {
        std::vector<float> w1_nhwc; // [9 * C * C] -> layout [k][ic][oc]
        std::vector<float> b1;      // [C]
        std::vector<float> w2_nhwc; // [9 * C * C] -> layout [k][ic][oc]
        std::vector<float> b2;      // [C]
        std::vector<float> w_se1;   // [se_dim * C]
        std::vector<float> b_se1;   // [se_dim]
        std::vector<float> w_se2;   // [C * se_dim]
        std::vector<float> b_se2;   // [C]
        std::vector<float> u1_wino; // Winograd F(2x2, 3x3) [16][C/32][C][32] when C%32==0 && C<=128
        std::vector<float> u2_wino;
    };

    struct LFNNv3Storage {
        int in_ch = 17;
        int channels = 64;
        int num_blocks = 6;
        int head_dim = 64;
        int se_dim = 16;
        float inv_sqrt_d = 0.125f;
        std::vector<float> w_stem_nhwc; // [9 * in_ch * C]
        std::vector<float> b_stem;      // [C]
        std::vector<V3ResBlock> blocks;
        std::vector<float> w_q_nhwc;    // [C * D]
        std::vector<float> b_q;         // [D]
        std::vector<float> w_k_nhwc;    // [C * D]
        std::vector<float> b_k;         // [D]
        alignas(64) float b_move[4096];
    };

    // Timeline 4: LFNN v5 Bipolar Spatial SE-ResNet (24 planes + Attack/Defense/RhythmGate)
    struct LFNNv5Storage {
        int in_ch = 24;
        int channels = 64;
        int num_blocks = 6;
        int head_dim = 64;
        int se_dim = 16;
        int gate_dim = 16;
        float inv_sqrt_d = 0.125f;
        std::vector<float> w_stem_nhwc;  // [9 * in_ch * C]
        std::vector<float> b_stem;       // [C]
        std::vector<V3ResBlock> blocks;
        std::vector<float> w_q_atk_nhwc; // [C * D]
        std::vector<float> b_q_atk;      // [D]
        std::vector<float> w_k_atk_nhwc; // [C * D]
        std::vector<float> b_k_atk;      // [D]
        alignas(64) float b_move_atk[4096];
        std::vector<float> w_q_def_nhwc; // [C * D]
        std::vector<float> b_q_def;      // [D]
        std::vector<float> w_k_def_nhwc; // [C * D]
        std::vector<float> b_k_def;      // [D]
        alignas(64) float b_move_def[4096];
        std::vector<float> w_gate1;      // [gate_dim * C]
        std::vector<float> b_gate1;      // [gate_dim]
        std::vector<float> w_gate2;      // [gate_dim]
        float b_gate2 = 0.0f;
    };

    bool loaded = false;
    uint32_t version = 1;
    uint32_t in_dim = 773;
    uint32_t h1_dim = 256;
    uint32_t h2_dim = 128;
    uint32_t out_dim = 4096;
    float c_0 = 10.0f;
    uint32_t games = 0;
    float last_bipolar_alpha = 0.5f;
    std::unique_ptr<WeightsStorage> w;
    std::unique_ptr<LFNNv3Storage> w3;
    std::unique_ptr<lfnn_v4::LFNNv4Storage> w4;
    std::unique_ptr<LFNNv5Storage> w5;
};

static LFNNModel g_lfnn;

// Timeline 7: BigNet Feature Hand-off -> Multi-Ply SmallNet (HSNN0001)
struct alignas(64) HandoffSmallNetStorage {
    static constexpr int F_DIM = 32;
    static constexpr int H_PW = 48;
    static constexpr int HEAD_DIM = 16;
    bool loaded = false;
    int c_big = 128;
    uint32_t traj_count = 0;
    float inv_sqrt_d = 0.25f;
    std::vector<float> w_root_proj_nhwc;        // [c_big * 32]
    alignas(64) float b_root_proj[32]{};
    alignas(64) float piece_emb[13 * 32]{};
    alignas(64) float from_emb[6 * 32]{};
    alignas(64) float to_emb[6 * 32]{};
    alignas(64) float turn_emb[2 * 32]{};
    alignas(64) float dw1_w[9][32]{};
    alignas(64) float dw1_b[32]{};
    alignas(64) float pw1_w[32 * 48]{};
    alignas(64) float pw1_b[48]{};
    alignas(64) float dw2_w[9][48]{};
    alignas(64) float dw2_b[48]{};
    alignas(64) float pw2_w[48 * 32]{};
    alignas(64) float pw2_b[32]{};
    alignas(64) float q_opp_w[32 * 16]{};
    alignas(64) float q_opp_b[16]{};
    alignas(64) float k_opp_w[32 * 16]{};
    alignas(64) float k_opp_b[16]{};
    alignas(64) float b_opp[4096]{};
    alignas(64) float q_self_w[32 * 16]{};
    alignas(64) float q_self_b[16]{};
    alignas(64) float k_self_w[32 * 16]{};
    alignas(64) float k_self_b[16]{};
    alignas(64) float b_self[4096]{};
};

static HandoffSmallNetStorage g_handoff;

// Top #1: Frozen-OLD_HQ Future Marginals Side-Head (FHNN v1: opp_from, opp_to, our2_from, our2_to)
struct FutureHeadsStorage {
    bool loaded = false;
    int channels = 64;
    int num_blocks = 2;
    int se_dim = 16;
    int out_ch = 4;
    std::vector<LFNNModel::V3ResBlock> blocks;
    std::vector<float> w_head_nhwc; // [C * 4]
    alignas(64) float b_head[4]{};
    // FHNN v2 optional Moves-Left MLP: GAP(C) -> hidden -> 1 Sigmoid
    bool has_moves_left = false;
    int ml_hidden = 0;
    std::vector<float> ml_w1; // [H * C]
    std::vector<float> ml_b1; // [H]
    std::vector<float> ml_w2; // [H]
    float ml_b2 = 0.0f;
};

static FutureHeadsStorage g_future_heads;

// Timeline 5 v2 (Con duong B): Tiny Spatial CNN + Bitmask Stem + Winograd F(2x2, 3x3)
struct alignas(64) TinyFastStorage {
    static constexpr int MAX_C = 32;
    static constexpr int MAX_BLK = 8;
    int C = 32;
    int B = 2;
    int S = 8;
    alignas(64) float stem_edge_base[9][MAX_C]{};      // bias + always-on plane 12 per border case
    alignas(64) float stem_edge_cast[9][4][MAX_C]{};   // planes 13..16 deltas per border case
    alignas(64) float stem_dyn_w[9][24][MAX_C]{};      // w_stem[k][ic][oc] padded to 32 oc
    struct alignas(64) WinogradBlock {
        alignas(64) float u1[16][MAX_C][MAX_C]{};   // [freq][ic][oc]
        alignas(64) float b1[MAX_C]{};
        alignas(64) float u2[16][MAX_C][MAX_C]{};   // [freq][ic][oc]
        alignas(64) float b2[MAX_C]{};
        alignas(64) float w_se1[16 * MAX_C]{};         // [S][C]
        alignas(64) float b_se1[16]{};
        alignas(64) float w_se2_t[16][MAX_C]{};        // [S][C] transposed for AVX2 broadcast
        alignas(64) float b_se2[MAX_C]{};
    };
    std::vector<WinogradBlock> blocks;
    alignas(64) float w_q[MAX_C * 16]{};
    alignas(64) float b_q[16]{};
    alignas(64) float w_k[MAX_C * 16]{};
    alignas(64) float b_k[16]{};
    bool valid = false;
};

struct TinyLFNNModel {
    bool loaded = false;
    uint32_t version = 6;
    uint32_t games = 0;
    float c_0 = 10.0f;
    std::unique_ptr<LFNNModel::LFNNv3Storage> net;
    std::unique_ptr<TinyFastStorage> fast;
};

static TinyLFNNModel g_tiny_lfnn;
static std::atomic<uint64_t> g_tiny_lfnn_epoch{1};
static TinyLFNNModel g_rescue_lfnn;

namespace {

constexpr int TINY_PLY1_CACHE_SETS = 128;
constexpr int TINY_PLY1_CACHE_WAYS = 2;

struct TinyPly1CacheEntry {
    uint64_t key = 0;
    uint64_t epoch = 0;
    uint32_t stamp = 0;
    float mean_quiet = 0.0f;
    bool valid = false;
    bool has_mean = false;
    alignas(64) float q[64 * 16];
    alignas(64) float k[64 * 16];
};

struct TinyPly1Cache {
    uint32_t clock = 0;
    TinyPly1CacheEntry entries[TINY_PLY1_CACHE_SETS][TINY_PLY1_CACHE_WAYS];
};

static thread_local TinyPly1Cache t_ply1_tiny_cache;
} // namespace

namespace {

inline void lfnn_v3_transpose_conv3x3(const std::vector<float>& raw, int out_ch, int in_ch, std::vector<float>& nhwc) {
    // raw: [oc][ic][k=0..8] -> nhwc: [k=0..8][ic][oc]
    nhwc.resize(static_cast<size_t>(9) * in_ch * out_ch);
    for (int oc = 0; oc < out_ch; ++oc) {
        for (int ic = 0; ic < in_ch; ++ic) {
            const float* src = raw.data() + (static_cast<size_t>(oc) * in_ch + ic) * 9;
            for (int k = 0; k < 9; ++k) {
                nhwc[(static_cast<size_t>(k) * in_ch + ic) * out_ch + oc] = src[k];
            }
        }
    }
}

inline void lfnn_v3_transpose_conv1x1(const std::vector<float>& raw, int out_ch, int in_ch, std::vector<float>& nhwc) {
    // raw: [oc][ic] -> nhwc: [ic][oc]
    nhwc.resize(static_cast<size_t>(in_ch) * out_ch);
    for (int oc = 0; oc < out_ch; ++oc) {
        for (int ic = 0; ic < in_ch; ++ic) {
            nhwc[static_cast<size_t>(ic) * out_ch + oc] = raw[static_cast<size_t>(oc) * in_ch + ic];
        }
    }
}

void lfnn_v3_conv3x3(
    const float* in_nhwc, int in_ch,
    const float* w_nhwc, const float* bias,
    int out_ch, bool apply_relu,
    float* out_nhwc) {
#if defined(__AVX2__)
    const __m256 vzero = _mm256_setzero_ps();
    if (out_ch == 64) {
        for (int r = 0; r < 8; ++r) {
            for (int c = 0; c < 8; ++c) {
                __m256 a0 = _mm256_loadu_ps(bias + 0);
                __m256 a1 = _mm256_loadu_ps(bias + 8);
                __m256 a2 = _mm256_loadu_ps(bias + 16);
                __m256 a3 = _mm256_loadu_ps(bias + 24);
                __m256 a4 = _mm256_loadu_ps(bias + 32);
                __m256 a5 = _mm256_loadu_ps(bias + 40);
                __m256 a6 = _mm256_loadu_ps(bias + 48);
                __m256 a7 = _mm256_loadu_ps(bias + 56);
                for (int kh = 0; kh < 3; ++kh) {
                    const int nr = r + kh - 1;
                    if (nr < 0 || nr >= 8) continue;
                    for (int kw = 0; kw < 3; ++kw) {
                        const int nc = c + kw - 1;
                        if (nc < 0 || nc >= 8) continue;
                        const int k = kh * 3 + kw;
                        const float* px = in_nhwc + (nr * 8 + nc) * in_ch;
                        const float* pw = w_nhwc + static_cast<size_t>(k) * in_ch * 64;
                        for (int ic = 0; ic < in_ch; ++ic) {
                            const float v = px[ic];
                            if (v == 0.0f) continue;
                            const __m256 vv = _mm256_set1_ps(v);
                            const float* wrow = pw + ic * 64;
                            a0 = lfnn_fmadd256(vv, _mm256_loadu_ps(wrow + 0),  a0);
                            a1 = lfnn_fmadd256(vv, _mm256_loadu_ps(wrow + 8),  a1);
                            a2 = lfnn_fmadd256(vv, _mm256_loadu_ps(wrow + 16), a2);
                            a3 = lfnn_fmadd256(vv, _mm256_loadu_ps(wrow + 24), a3);
                            a4 = lfnn_fmadd256(vv, _mm256_loadu_ps(wrow + 32), a4);
                            a5 = lfnn_fmadd256(vv, _mm256_loadu_ps(wrow + 40), a5);
                            a6 = lfnn_fmadd256(vv, _mm256_loadu_ps(wrow + 48), a6);
                            a7 = lfnn_fmadd256(vv, _mm256_loadu_ps(wrow + 56), a7);
                        }
                    }
                }
                if (apply_relu) {
                    a0 = _mm256_max_ps(vzero, a0);
                    a1 = _mm256_max_ps(vzero, a1);
                    a2 = _mm256_max_ps(vzero, a2);
                    a3 = _mm256_max_ps(vzero, a3);
                    a4 = _mm256_max_ps(vzero, a4);
                    a5 = _mm256_max_ps(vzero, a5);
                    a6 = _mm256_max_ps(vzero, a6);
                    a7 = _mm256_max_ps(vzero, a7);
                }
                float* dst = out_nhwc + (r * 8 + c) * 64;
                _mm256_storeu_ps(dst + 0,  a0);
                _mm256_storeu_ps(dst + 8,  a1);
                _mm256_storeu_ps(dst + 16, a2);
                _mm256_storeu_ps(dst + 24, a3);
                _mm256_storeu_ps(dst + 32, a4);
                _mm256_storeu_ps(dst + 40, a5);
                _mm256_storeu_ps(dst + 48, a6);
                _mm256_storeu_ps(dst + 56, a7);
            }
        }
        return;
    }
    if (out_ch == 32) {
        for (int r = 0; r < 8; ++r) {
            for (int c = 0; c < 8; ++c) {
                __m256 a0 = _mm256_loadu_ps(bias + 0);
                __m256 a1 = _mm256_loadu_ps(bias + 8);
                __m256 a2 = _mm256_loadu_ps(bias + 16);
                __m256 a3 = _mm256_loadu_ps(bias + 24);
                for (int kh = 0; kh < 3; ++kh) {
                    const int nr = r + kh - 1;
                    if (nr < 0 || nr >= 8) continue;
                    for (int kw = 0; kw < 3; ++kw) {
                        const int nc = c + kw - 1;
                        if (nc < 0 || nc >= 8) continue;
                        const int k = kh * 3 + kw;
                        const float* px = in_nhwc + (nr * 8 + nc) * in_ch;
                        const float* pw = w_nhwc + static_cast<size_t>(k) * in_ch * 32;
                        for (int ic = 0; ic < in_ch; ++ic) {
                            const float v = px[ic];
                            if (v == 0.0f) continue;
                            const __m256 vv = _mm256_set1_ps(v);
                            const float* wrow = pw + ic * 32;
                            a0 = lfnn_fmadd256(vv, _mm256_loadu_ps(wrow + 0),  a0);
                            a1 = lfnn_fmadd256(vv, _mm256_loadu_ps(wrow + 8),  a1);
                            a2 = lfnn_fmadd256(vv, _mm256_loadu_ps(wrow + 16), a2);
                            a3 = lfnn_fmadd256(vv, _mm256_loadu_ps(wrow + 24), a3);
                        }
                    }
                }
                if (apply_relu) {
                    a0 = _mm256_max_ps(vzero, a0);
                    a1 = _mm256_max_ps(vzero, a1);
                    a2 = _mm256_max_ps(vzero, a2);
                    a3 = _mm256_max_ps(vzero, a3);
                }
                float* dst = out_nhwc + (r * 8 + c) * 32;
                _mm256_storeu_ps(dst + 0,  a0);
                _mm256_storeu_ps(dst + 8,  a1);
                _mm256_storeu_ps(dst + 16, a2);
                _mm256_storeu_ps(dst + 24, a3);
            }
        }
        return;
    }
    if (out_ch == 128) {
        for (int r = 0; r < 8; ++r) {
            for (int c = 0; c < 8; ++c) {
                for (int oc_blk = 0; oc_blk < 2; ++oc_blk) {
                    const int oc_off = oc_blk * 64;
                    __m256 a0 = _mm256_loadu_ps(bias + oc_off + 0);
                    __m256 a1 = _mm256_loadu_ps(bias + oc_off + 8);
                    __m256 a2 = _mm256_loadu_ps(bias + oc_off + 16);
                    __m256 a3 = _mm256_loadu_ps(bias + oc_off + 24);
                    __m256 a4 = _mm256_loadu_ps(bias + oc_off + 32);
                    __m256 a5 = _mm256_loadu_ps(bias + oc_off + 40);
                    __m256 a6 = _mm256_loadu_ps(bias + oc_off + 48);
                    __m256 a7 = _mm256_loadu_ps(bias + oc_off + 56);
                    for (int kh = 0; kh < 3; ++kh) {
                        const int nr = r + kh - 1;
                        if (nr < 0 || nr >= 8) continue;
                        for (int kw = 0; kw < 3; ++kw) {
                            const int nc = c + kw - 1;
                            if (nc < 0 || nc >= 8) continue;
                            const int k = kh * 3 + kw;
                            const float* px = in_nhwc + (nr * 8 + nc) * in_ch;
                            const float* pw = w_nhwc + static_cast<size_t>(k) * in_ch * 128 + oc_off;
                            for (int ic = 0; ic < in_ch; ++ic) {
                                const float v = px[ic];
                                if (v == 0.0f) continue;
                                const __m256 vv = _mm256_set1_ps(v);
                                const float* wrow = pw + ic * 128;
                                a0 = lfnn_fmadd256(vv, _mm256_loadu_ps(wrow + 0),  a0);
                                a1 = lfnn_fmadd256(vv, _mm256_loadu_ps(wrow + 8),  a1);
                                a2 = lfnn_fmadd256(vv, _mm256_loadu_ps(wrow + 16), a2);
                                a3 = lfnn_fmadd256(vv, _mm256_loadu_ps(wrow + 24), a3);
                                a4 = lfnn_fmadd256(vv, _mm256_loadu_ps(wrow + 32), a4);
                                a5 = lfnn_fmadd256(vv, _mm256_loadu_ps(wrow + 40), a5);
                                a6 = lfnn_fmadd256(vv, _mm256_loadu_ps(wrow + 48), a6);
                                a7 = lfnn_fmadd256(vv, _mm256_loadu_ps(wrow + 56), a7);
                            }
                        }
                    }
                    if (apply_relu) {
                        a0 = _mm256_max_ps(vzero, a0); a1 = _mm256_max_ps(vzero, a1);
                        a2 = _mm256_max_ps(vzero, a2); a3 = _mm256_max_ps(vzero, a3);
                        a4 = _mm256_max_ps(vzero, a4); a5 = _mm256_max_ps(vzero, a5);
                        a6 = _mm256_max_ps(vzero, a6); a7 = _mm256_max_ps(vzero, a7);
                    }
                    float* dst = out_nhwc + (r * 8 + c) * 128 + oc_off;
                    _mm256_storeu_ps(dst + 0,  a0); _mm256_storeu_ps(dst + 8,  a1);
                    _mm256_storeu_ps(dst + 16, a2); _mm256_storeu_ps(dst + 24, a3);
                    _mm256_storeu_ps(dst + 32, a4); _mm256_storeu_ps(dst + 40, a5);
                    _mm256_storeu_ps(dst + 48, a6); _mm256_storeu_ps(dst + 56, a7);
                }
            }
        }
        return;
    }
#endif
    for (int r = 0; r < 8; ++r) {
        for (int c = 0; c < 8; ++c) {
            float* dst = out_nhwc + (r * 8 + c) * out_ch;
            std::memcpy(dst, bias, static_cast<size_t>(out_ch) * sizeof(float));
            for (int kh = 0; kh < 3; ++kh) {
                const int nr = r + kh - 1;
                if (nr < 0 || nr >= 8) continue;
                for (int kw = 0; kw < 3; ++kw) {
                    const int nc = c + kw - 1;
                    if (nc < 0 || nc >= 8) continue;
                    const int k = kh * 3 + kw;
                    const float* px = in_nhwc + (nr * 8 + nc) * in_ch;
                    const float* pw = w_nhwc + static_cast<size_t>(k) * in_ch * out_ch;
                    for (int ic = 0; ic < in_ch; ++ic) {
                        const float v = px[ic];
                        if (v == 0.0f) continue;
                        const float* wrow = pw + static_cast<size_t>(ic) * out_ch;
#if defined(__AVX2__)
                        const __m256 vv = _mm256_set1_ps(v);
                        int oc = 0;
                        for (; oc + 8 <= out_ch; oc += 8) {
                            __m256 acc = _mm256_loadu_ps(dst + oc);
                            acc = lfnn_fmadd256(vv, _mm256_loadu_ps(wrow + oc), acc);
                            _mm256_storeu_ps(dst + oc, acc);
                        }
                        for (; oc < out_ch; ++oc) dst[oc] += v * wrow[oc];
#else
                        for (int oc = 0; oc < out_ch; ++oc) dst[oc] += v * wrow[oc];
#endif
                    }
                }
            }
            if (apply_relu) {
                for (int oc = 0; oc < out_ch; ++oc) {
                    if (dst[oc] < 0.0f) dst[oc] = 0.0f;
                }
            }
        }
    }
}

void lfnn_v3_conv1x1(
    const float* in_nhwc, int in_ch,
    const float* w_nhwc, const float* bias,
    int out_ch, float* out_nhwc) {
    for (int sq = 0; sq < 64; ++sq) {
        const float* px = in_nhwc + sq * in_ch;
        float* dst = out_nhwc + sq * out_ch;
        std::memcpy(dst, bias, static_cast<size_t>(out_ch) * sizeof(float));
        for (int ic = 0; ic < in_ch; ++ic) {
            const float v = px[ic];
            if (v == 0.0f) continue;
            const float* wrow = w_nhwc + static_cast<size_t>(ic) * out_ch;
#if defined(__AVX2__)
            const __m256 vv = _mm256_set1_ps(v);
            int oc = 0;
            for (; oc + 8 <= out_ch; oc += 8) {
                __m256 acc = _mm256_loadu_ps(dst + oc);
                acc = lfnn_fmadd256(vv, _mm256_loadu_ps(wrow + oc), acc);
                _mm256_storeu_ps(dst + oc, acc);
            }
            for (; oc < out_ch; ++oc) dst[oc] += v * wrow[oc];
#else
            for (int oc = 0; oc < out_ch; ++oc) dst[oc] += v * wrow[oc];
#endif
        }
    }
}

inline float lfnn_v3_dot(const float* a, const float* b, int dim) {
#if defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= dim; i += 16) {
        acc0 = lfnn_fmadd256(_mm256_loadu_ps(a + i),     _mm256_loadu_ps(b + i),     acc0);
        acc1 = lfnn_fmadd256(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    for (; i + 8 <= dim; i += 8) {
        acc0 = lfnn_fmadd256(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    __m256 s = _mm256_add_ps(acc0, acc1);
    __m128 hi = _mm256_extractf128_ps(s, 1);
    __m128 lo = _mm256_castps256_ps128(s);
    __m128 sum128 = _mm_add_ps(lo, hi);
    sum128 = _mm_hadd_ps(sum128, sum128);
    sum128 = _mm_hadd_ps(sum128, sum128);
    float dot = _mm_cvtss_f32(sum128);
    for (; i < dim; ++i) dot += a[i] * b[i];
    return dot;
#else
    float dot = 0.0f;
    for (int i = 0; i < dim; ++i) dot += a[i] * b[i];
    return dot;
#endif
}

bool lfnn_v3_compute_qk(
    const int board[64], int is_white_turn, int castling_rights,
    float* q_out, float* k_out) {
    if (!g_lfnn.loaded || g_lfnn.version != 3 || !g_lfnn.w3) return false;
    const auto& v3 = *g_lfnn.w3;
    const int C = v3.channels;
    const int D = v3.head_dim;
    const int S = v3.se_dim;

    // 1. Encode 17-channel STM input in NHWC [64][17]
    alignas(64) float inp[64 * 17];
    std::memset(inp, 0, sizeof(inp));
    const bool stm_flip = (is_white_turn == 0);
    const int sq_mask = stm_flip ? 56 : 0;

    for (int sq = 0; sq < 64; ++sq) {
        const int piece = board[sq];
        if (piece == 0) continue;
        const bool is_mine = stm_flip ? (piece < 0) : (piece > 0);
        const int p_color = is_mine ? 0 : 6;
        const int p_type = std::abs(piece) - 1;
        const int mapped_sq = sq ^ sq_mask;
        inp[mapped_sq * 17 + (p_color + p_type)] = 1.0f;
    }

    const float c_us_k  = (stm_flip ? (castling_rights & 4) : (castling_rights & 1)) ? 1.0f : 0.0f;
    const float c_us_q  = (stm_flip ? (castling_rights & 8) : (castling_rights & 2)) ? 1.0f : 0.0f;
    const float c_opp_k = (stm_flip ? (castling_rights & 1) : (castling_rights & 4)) ? 1.0f : 0.0f;
    const float c_opp_q = (stm_flip ? (castling_rights & 2) : (castling_rights & 8)) ? 1.0f : 0.0f;
    for (int sq = 0; sq < 64; ++sq) {
        float* row = inp + sq * 17;
        row[12] = 1.0f;
        row[13] = c_us_k;
        row[14] = c_us_q;
        row[15] = c_opp_k;
        row[16] = c_opp_q;
    }

    // 2. Stem Conv3x3 + ReLU (max C <= 128 -> 64*128 floats = 32 KB on stack)
    alignas(64) float buf_x[64 * 128];
    alignas(64) float buf_h[64 * 128];
    alignas(64) float buf_h2[64 * 128];

    lfnn_v3_conv3x3(inp, 17, v3.w_stem_nhwc.data(), v3.b_stem.data(), C, true, buf_x);

    // 3. SE-ResNet Trunk
    for (int b = 0; b < v3.num_blocks; ++b) {
        const auto& blk = v3.blocks[b];
        lfnn_v3_conv3x3(buf_x, C, blk.w1_nhwc.data(), blk.b1.data(), C, true,  buf_h);
        lfnn_v3_conv3x3(buf_h, C, blk.w2_nhwc.data(), blk.b2.data(), C, false, buf_h2);

        if (S > 0) {
            alignas(64) float gap[128];
            std::memset(gap, 0, static_cast<size_t>(C) * sizeof(float));
            for (int sq = 0; sq < 64; ++sq) {
                const float* row = buf_h2 + sq * C;
                for (int c = 0; c < C; ++c) gap[c] += row[c];
            }
            constexpr float INV64 = 1.0f / 64.0f;
            for (int c = 0; c < C; ++c) gap[c] *= INV64;

            alignas(64) float s1[64];
            for (int m = 0; m < S; ++m) {
                float acc = blk.b_se1[m] + lfnn_v3_dot(blk.w_se1.data() + static_cast<size_t>(m) * C, gap, C);
                s1[m] = acc > 0.0f ? acc : 0.0f;
            }
            alignas(64) float s2[128];
            for (int c = 0; c < C; ++c) {
                float acc = blk.b_se2[c];
                const float* wrow = blk.w_se2.data() + static_cast<size_t>(c) * S;
                for (int m = 0; m < S; ++m) acc += wrow[m] * s1[m];
                s2[c] = 1.0f / (1.0f + std::exp(-acc));
            }
            for (int sq = 0; sq < 64; ++sq) {
                float* xrow = buf_x + sq * C;
                const float* hrow = buf_h2 + sq * C;
                for (int c = 0; c < C; ++c) {
                    const float val = hrow[c] * s2[c] + xrow[c];
                    xrow[c] = val > 0.0f ? val : 0.0f;
                }
            }
        } else {
            const int n = 64 * C;
            for (int i = 0; i < n; ++i) {
                const float val = buf_h2[i] + buf_x[i];
                buf_x[i] = val > 0.0f ? val : 0.0f;
            }
        }
    }

    // 4. Q and K projections [64][D]
    lfnn_v3_conv1x1(buf_x, C, v3.w_q_nhwc.data(), v3.b_q.data(), D, q_out);
    lfnn_v3_conv1x1(buf_x, C, v3.w_k_nhwc.data(), v3.b_k.data(), D, k_out);
    return true;
}

inline float lfnn_v3_score_move(int stm_idx, const float* q_buf, const float* k_buf, const LFNNModel::LFNNv3Storage& v3) {
    const int from = (stm_idx >> 6) & 63;
    const int to = stm_idx & 63;
    const int D = v3.head_dim;
    return lfnn_v3_dot(q_buf + from * D, k_buf + to * D, D) * v3.inv_sqrt_d + v3.b_move[stm_idx];
}

void lfnn_compute_plane_bitboards(
    const int board[64], int is_white_turn, int castling_rights, uint64_t bb_out[24]) {
    std::memset(bb_out, 0, sizeof(uint64_t) * 24);
    const bool stm_flip = (is_white_turn == 0);
    const int sq_mask = stm_flip ? 56 : 0;

    uint64_t my_pieces[7] = {};
    uint64_t op_pieces[7] = {};
    uint64_t my_occ = 0ULL, op_occ = 0ULL;
    int my_ksq = -1, op_ksq = -1;

    for (int sq = 0; sq < 64; ++sq) {
        const int piece = board[sq];
        if (piece == 0) continue;
        const bool is_mine = stm_flip ? (piece < 0) : (piece > 0);
        const int pt = std::abs(piece);
        const int ssq = sq ^ sq_mask;
        const uint64_t bit = uint64_t(1) << ssq;
        const int p_color = is_mine ? 0 : 6;
        bb_out[p_color + (pt - 1)] |= bit;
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

    bb_out[12] = ~0ULL;
    bb_out[13] = (stm_flip ? (castling_rights & 4) : (castling_rights & 1)) ? ~0ULL : 0ULL;
    bb_out[14] = (stm_flip ? (castling_rights & 8) : (castling_rights & 2)) ? ~0ULL : 0ULL;
    bb_out[15] = (stm_flip ? (castling_rights & 1) : (castling_rights & 4)) ? ~0ULL : 0ULL;
    bb_out[16] = (stm_flip ? (castling_rights & 2) : (castling_rights & 8)) ? ~0ULL : 0ULL;

    const uint64_t occ = my_occ | op_occ;
    const auto& masks = core::tesla_attack_masks();
    constexpr uint64_t FILE_A = UINT64_C(0x0101010101010101);
    constexpr uint64_t FILE_H = UINT64_C(0x8080808080808080);

    uint64_t my_atk = ((my_pieces[core::PAWN] & ~FILE_H) << 9) | ((my_pieces[core::PAWN] & ~FILE_A) << 7);
    uint64_t op_atk = ((op_pieces[core::PAWN] & ~FILE_A) >> 9) | ((op_pieces[core::PAWN] & ~FILE_H) >> 7);

    uint64_t bb = my_pieces[core::KNIGHT];
    while (bb) my_atk |= masks.knight[core::tesla_pop_first(bb)];
    bb = op_pieces[core::KNIGHT];
    while (bb) op_atk |= masks.knight[core::tesla_pop_first(bb)];

    const uint64_t my_kz = ((unsigned)my_ksq < 64u) ? (masks.king_zone[my_ksq] & ~(uint64_t(1) << my_ksq)) : 0ULL;
    const uint64_t op_kz = ((unsigned)op_ksq < 64u) ? (masks.king_zone[op_ksq] & ~(uint64_t(1) << op_ksq)) : 0ULL;
    my_atk |= my_kz;
    op_atk |= op_kz;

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

    bb_out[17] = my_atk;
    bb_out[18] = op_atk;
    bb_out[19] = lfnn_v4::xray_blockers(my_ksq, occ, my_occ, op_diag, op_ortho, masks);
    bb_out[20] = lfnn_v4::xray_blockers(op_ksq, occ, op_occ, my_diag, my_ortho, masks);
    bb_out[21] = lfnn_v4::xray_blockers(op_ksq, occ, my_occ, my_diag, my_ortho, masks);
    bb_out[22] = my_kz;
    bb_out[23] = op_kz;
}

// Timeline 4: LFNN v5 Bipolar Spatial SE-ResNet (24 planes + Attack/Defense/RhythmGate)
void lfnn_encode_planes24(const int board[64], int is_white_turn, int castling_rights, float* inp) {
    std::memset(inp, 0, sizeof(float) * 64 * 24);
    uint64_t bb[24];
    lfnn_compute_plane_bitboards(board, is_white_turn, castling_rights, bb);

    const float c13 = bb[13] ? 1.0f : 0.0f;
    const float c14 = bb[14] ? 1.0f : 0.0f;
    const float c15 = bb[15] ? 1.0f : 0.0f;
    const float c16 = bb[16] ? 1.0f : 0.0f;
    for (int sq = 0; sq < 64; ++sq) {
        float* row = inp + sq * 24;
        row[12] = 1.0f;
        row[13] = c13;
        row[14] = c14;
        row[15] = c15;
        row[16] = c16;
    }
    static constexpr int SPARSE_CH[19] = {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 17, 18, 19, 20, 21, 22, 23
    };
    for (int ch : SPARSE_CH) {
        uint64_t bits = bb[ch];
        while (bits) {
            const int s = core::tesla_pop_first(bits);
            inp[s * 24 + ch] = 1.0f;
        }
    }
}

void lfnn_build_winograd_weights(const float* w_nhwc, int C, std::vector<float>& u_out) {
    if (C <= 0 || (C % 32) != 0 || C > 128) {
        u_out.clear();
        return;
    }
    const int oc_blocks = C / 32;
    u_out.assign(static_cast<size_t>(16) * oc_blocks * C * 32, 0.0f);
    for (int ic = 0; ic < C; ++ic) {
        for (int oc = 0; oc < C; ++oc) {
            float g[3][3];
            for (int kh = 0; kh < 3; ++kh) {
                for (int kw = 0; kw < 3; ++kw) {
                    g[kh][kw] = w_nhwc[(static_cast<size_t>(kh * 3 + kw) * C + ic) * C + oc];
                }
            }
            float T[4][3];
            for (int kw = 0; kw < 3; ++kw) {
                T[0][kw] = g[0][kw];
                T[1][kw] = 0.5f * (g[0][kw] + g[1][kw] + g[2][kw]);
                T[2][kw] = 0.5f * (g[0][kw] - g[1][kw] + g[2][kw]);
                T[3][kw] = g[2][kw];
            }
            const int oc_blk = oc >> 5;
            const int oc_rem = oc & 31;
            for (int i = 0; i < 4; ++i) {
                const float f0 = T[i][0];
                const float f1 = 0.5f * (T[i][0] + T[i][1] + T[i][2]);
                const float f2 = 0.5f * (T[i][0] - T[i][1] + T[i][2]);
                const float f3 = T[i][2];
                const size_t base = ((static_cast<size_t>(oc_blk) * C + ic) * 32) + oc_rem;
                const size_t stride = static_cast<size_t>(oc_blocks) * C * 32;
                u_out[(i * 4 + 0) * stride + base] = f0;
                u_out[(i * 4 + 1) * stride + base] = f1;
                u_out[(i * 4 + 2) * stride + base] = f2;
                u_out[(i * 4 + 3) * stride + base] = f3;
            }
        }
    }
}

void lfnn_winograd_f2x2_conv3x3(
    const float* __restrict in_nhwc,
    const float* __restrict u_wino,
    const float* __restrict bias,
    int C,
    bool apply_relu,
    float* __restrict out_nhwc) {
    alignas(64) float pad[10][10][128];
    const size_t c_bytes = static_cast<size_t>(C) * sizeof(float);
    for (int col = 0; col < 10; ++col) {
        std::memset(pad[0][col], 0, c_bytes);
        std::memset(pad[9][col], 0, c_bytes);
    }
    for (int r = 0; r < 8; ++r) {
        std::memset(pad[r + 1][0], 0, c_bytes);
        for (int col = 0; col < 8; ++col) {
            std::memcpy(pad[r + 1][col + 1], in_nhwc + (r * 8 + col) * C, c_bytes);
        }
        std::memset(pad[r + 1][9], 0, c_bytes);
    }

    alignas(64) float V[16][16][128];
    alignas(64) float M[16][16][128];

#if defined(__AVX2__)
    for (int tr = 0; tr < 4; ++tr) {
        for (int tc = 0; tc < 4; ++tc) {
            const int tile = tr * 4 + tc;
            const float* pbase = &pad[2 * tr][2 * tc][0];
            for (int c8 = 0; c8 < C; c8 += 8) {
                auto store_row = [&](int i, __m256 r0, __m256 r1, __m256 r2, __m256 r3) __attribute__((always_inline)) {
                    _mm256_store_ps(&V[i * 4 + 0][tile][c8], _mm256_sub_ps(r0, r2));
                    _mm256_store_ps(&V[i * 4 + 1][tile][c8], _mm256_add_ps(r1, r2));
                    _mm256_store_ps(&V[i * 4 + 2][tile][c8], _mm256_sub_ps(r2, r1));
                    _mm256_store_ps(&V[i * 4 + 3][tile][c8], _mm256_sub_ps(r1, r3));
                };
                auto ld = [&](int ry, int cx) __attribute__((always_inline)) {
                    return _mm256_load_ps(pbase + ((ry * 10 + cx) * 128 + c8));
                };
                store_row(0, _mm256_sub_ps(ld(0, 0), ld(2, 0)), _mm256_sub_ps(ld(0, 1), ld(2, 1)),
                             _mm256_sub_ps(ld(0, 2), ld(2, 2)), _mm256_sub_ps(ld(0, 3), ld(2, 3)));
                const __m256 p10 = ld(1, 0), p20 = ld(2, 0);
                const __m256 p11 = ld(1, 1), p21 = ld(2, 1);
                const __m256 p12 = ld(1, 2), p22 = ld(2, 2);
                const __m256 p13 = ld(1, 3), p23 = ld(2, 3);
                store_row(1, _mm256_add_ps(p10, p20), _mm256_add_ps(p11, p21),
                             _mm256_add_ps(p12, p22), _mm256_add_ps(p13, p23));
                store_row(2, _mm256_sub_ps(p20, p10), _mm256_sub_ps(p21, p11),
                             _mm256_sub_ps(p22, p12), _mm256_sub_ps(p23, p13));
                store_row(3, _mm256_sub_ps(p10, ld(3, 0)), _mm256_sub_ps(p11, ld(3, 1)),
                             _mm256_sub_ps(p12, ld(3, 2)), _mm256_sub_ps(p13, ld(3, 3)));
            }
        }
    }

    const int oc_blocks = C >> 5;
    const size_t freq_stride = static_cast<size_t>(oc_blocks) * C * 32;
    const size_t ocb_stride = static_cast<size_t>(C) * 32;
    for (int freq = 0; freq < 16; ++freq) {
        const float* Uf = u_wino + static_cast<size_t>(freq) * freq_stride;
        const float (*Vf)[128] = V[freq];
        float (*Mf)[128] = M[freq];
        for (int oc_blk = 0; oc_blk < oc_blocks; ++oc_blk) {
            const float* U_slice = Uf + static_cast<size_t>(oc_blk) * ocb_stride;
            const int oc_base = oc_blk << 5;
            for (int t = 0; t < 16; t += 2) {
                const float* vp0 = Vf[t];
                const float* vp1 = Vf[t + 1];
                __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps(), b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
                const float* wp = U_slice;
                for (int ic = 0; ic < C; ++ic, wp += 32) {
                    const __m256 s0 = _mm256_broadcast_ss(vp0 + ic);
                    const __m256 s1 = _mm256_broadcast_ss(vp1 + ic);
                    const __m256 w0 = _mm256_loadu_ps(wp + 0);
                    const __m256 w1 = _mm256_loadu_ps(wp + 8);
                    const __m256 w2 = _mm256_loadu_ps(wp + 16);
                    const __m256 w3 = _mm256_loadu_ps(wp + 24);
                    a0 = lfnn_fmadd256(s0, w0, a0);
                    a1 = lfnn_fmadd256(s0, w1, a1);
                    a2 = lfnn_fmadd256(s0, w2, a2);
                    a3 = lfnn_fmadd256(s0, w3, a3);
                    b0 = lfnn_fmadd256(s1, w0, b0);
                    b1 = lfnn_fmadd256(s1, w1, b1);
                    b2 = lfnn_fmadd256(s1, w2, b2);
                    b3 = lfnn_fmadd256(s1, w3, b3);
                }
                _mm256_store_ps(Mf[t] + oc_base + 0,  a0); _mm256_store_ps(Mf[t] + oc_base + 8,  a1);
                _mm256_store_ps(Mf[t] + oc_base + 16, a2); _mm256_store_ps(Mf[t] + oc_base + 24, a3);
                _mm256_store_ps(Mf[t + 1] + oc_base + 0,  b0); _mm256_store_ps(Mf[t + 1] + oc_base + 8,  b1);
                _mm256_store_ps(Mf[t + 1] + oc_base + 16, b2); _mm256_store_ps(Mf[t + 1] + oc_base + 24, b3);
            }
        }
    }

    const __m256 vzero = _mm256_setzero_ps();
    for (int tr = 0; tr < 4; ++tr) {
        for (int tc = 0; tc < 4; ++tc) {
            const int tile = tr * 4 + tc;
            for (int c8 = 0; c8 < C; c8 += 8) {
                const __m256 bvec = _mm256_loadu_ps(bias + c8);
                auto eval_row = [&](bool is_row0, float* dst0, float* dst1) __attribute__((always_inline)) {
                    __m256 s[4];
                    for (int j = 0; j < 4; ++j) {
                        const __m256 m1 = _mm256_load_ps(&M[1 * 4 + j][tile][c8]);
                        const __m256 m2 = _mm256_load_ps(&M[2 * 4 + j][tile][c8]);
                        if (is_row0) {
                            const __m256 m0 = _mm256_load_ps(&M[0 * 4 + j][tile][c8]);
                            s[j] = _mm256_add_ps(_mm256_add_ps(m0, m1), m2);
                        } else {
                            const __m256 m3 = _mm256_load_ps(&M[3 * 4 + j][tile][c8]);
                            s[j] = _mm256_sub_ps(_mm256_sub_ps(m1, m2), m3);
                        }
                    }
                    __m256 y0 = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(s[0], s[1]), s[2]), bvec);
                    __m256 y1 = _mm256_add_ps(_mm256_sub_ps(_mm256_sub_ps(s[1], s[2]), s[3]), bvec);
                    if (apply_relu) {
                        y0 = _mm256_max_ps(vzero, y0);
                        y1 = _mm256_max_ps(vzero, y1);
                    }
                    _mm256_storeu_ps(dst0, y0);
                    _mm256_storeu_ps(dst1, y1);
                };
                eval_row(true,
                         out_nhwc + ((2 * tr + 0) * 8 + (2 * tc + 0)) * C + c8,
                         out_nhwc + ((2 * tr + 0) * 8 + (2 * tc + 1)) * C + c8);
                eval_row(false,
                         out_nhwc + ((2 * tr + 1) * 8 + (2 * tc + 0)) * C + c8,
                         out_nhwc + ((2 * tr + 1) * 8 + (2 * tc + 1)) * C + c8);
            }
        }
    }
#else
    const int oc_blocks = C >> 5;
    const size_t freq_stride = static_cast<size_t>(oc_blocks) * C * 32;
    const size_t ocb_stride = static_cast<size_t>(C) * 32;
    for (int tr = 0; tr < 4; ++tr) {
        for (int tc = 0; tc < 4; ++tc) {
            const int tile = tr * 4 + tc;
            for (int c = 0; c < C; ++c) {
                float t[4][4];
                for (int j = 0; j < 4; ++j) {
                    const float d0 = pad[2 * tr + 0][2 * tc + j][c];
                    const float d1 = pad[2 * tr + 1][2 * tc + j][c];
                    const float d2 = pad[2 * tr + 2][2 * tc + j][c];
                    const float d3 = pad[2 * tr + 3][2 * tc + j][c];
                    t[0][j] = d0 - d2; t[1][j] = d1 + d2; t[2][j] = d2 - d1; t[3][j] = d1 - d3;
                }
                for (int i = 0; i < 4; ++i) {
                    V[i * 4 + 0][tile][c] = t[i][0] - t[i][2];
                    V[i * 4 + 1][tile][c] = t[i][1] + t[i][2];
                    V[i * 4 + 2][tile][c] = t[i][2] - t[i][1];
                    V[i * 4 + 3][tile][c] = t[i][1] - t[i][3];
                }
            }
        }
    }
    std::memset(M, 0, sizeof(M));
    for (int freq = 0; freq < 16; ++freq) {
        const float* Uf = u_wino + static_cast<size_t>(freq) * freq_stride;
        for (int oc_blk = 0; oc_blk < oc_blocks; ++oc_blk) {
            const float* U_slice = Uf + static_cast<size_t>(oc_blk) * ocb_stride;
            const int oc_base = oc_blk << 5;
            for (int t = 0; t < 16; ++t) {
                for (int ic = 0; ic < C; ++ic) {
                    const float v = V[freq][t][ic];
                    const float* wp = U_slice + ic * 32;
                    for (int oc = 0; oc < 32; ++oc) M[freq][t][oc_base + oc] += v * wp[oc];
                }
            }
        }
    }
    for (int tr = 0; tr < 4; ++tr) {
        for (int tc = 0; tc < 4; ++tc) {
            const int tile = tr * 4 + tc;
            for (int c = 0; c < C; ++c) {
                float s[2][4];
                for (int j = 0; j < 4; ++j) {
                    const float m0 = M[0 * 4 + j][tile][c];
                    const float m1 = M[1 * 4 + j][tile][c];
                    const float m2 = M[2 * 4 + j][tile][c];
                    const float m3 = M[3 * 4 + j][tile][c];
                    s[0][j] = m0 + m1 + m2;
                    s[1][j] = m1 - m2 - m3;
                }
                for (int r = 0; r < 2; ++r) {
                    float y0 = s[r][0] + s[r][1] + s[r][2] + bias[c];
                    float y1 = s[r][1] - s[r][2] - s[r][3] + bias[c];
                    if (apply_relu) { y0 = y0 > 0.0f ? y0 : 0.0f; y1 = y1 > 0.0f ? y1 : 0.0f; }
                    out_nhwc[((2 * tr + r) * 8 + (2 * tc + 0)) * C + c] = y0;
                    out_nhwc[((2 * tr + r) * 8 + (2 * tc + 1)) * C + c] = y1;
                }
            }
        }
    }
#endif
}

void lfnn_se_resblock_step(
    float* buf_x, int C, int S,
    const LFNNModel::V3ResBlock& blk,
    float* buf_h, float* buf_h2) {
    if (!blk.u1_wino.empty()) {
        lfnn_winograd_f2x2_conv3x3(buf_x, blk.u1_wino.data(), blk.b1.data(), C, true, buf_h);
    } else {
        lfnn_v3_conv3x3(buf_x, C, blk.w1_nhwc.data(), blk.b1.data(), C, true, buf_h);
    }
    if (!blk.u2_wino.empty()) {
        lfnn_winograd_f2x2_conv3x3(buf_h, blk.u2_wino.data(), blk.b2.data(), C, false, buf_h2);
    } else {
        lfnn_v3_conv3x3(buf_h, C, blk.w2_nhwc.data(), blk.b2.data(), C, false, buf_h2);
    }

    if (S > 0) {
        alignas(64) float gap[128];
        std::memset(gap, 0, static_cast<size_t>(C) * sizeof(float));
        for (int sq = 0; sq < 64; ++sq) {
            const float* row = buf_h2 + sq * C;
            for (int c = 0; c < C; ++c) gap[c] += row[c];
        }
        constexpr float INV64 = 1.0f / 64.0f;
        for (int c = 0; c < C; ++c) gap[c] *= INV64;

        alignas(64) float s1[64];
        for (int m = 0; m < S; ++m) {
            float acc = blk.b_se1[m] + lfnn_v3_dot(blk.w_se1.data() + static_cast<size_t>(m) * C, gap, C);
            s1[m] = acc > 0.0f ? acc : 0.0f;
        }
        alignas(64) float s2[128];
        for (int c = 0; c < C; ++c) {
            float acc = blk.b_se2[c];
            const float* wrow = blk.w_se2.data() + static_cast<size_t>(c) * S;
            for (int m = 0; m < S; ++m) acc += wrow[m] * s1[m];
            s2[c] = 1.0f / (1.0f + std::exp(-acc));
        }
        for (int sq = 0; sq < 64; ++sq) {
            float* xrow = buf_x + sq * C;
            const float* hrow = buf_h2 + sq * C;
            for (int c = 0; c < C; ++c) {
                const float val = hrow[c] * s2[c] + xrow[c];
                xrow[c] = val > 0.0f ? val : 0.0f;
            }
        }
    } else {
        const int n = 64 * C;
        for (int i = 0; i < n; ++i) {
            const float val = buf_h2[i] + buf_x[i];
            buf_x[i] = val > 0.0f ? val : 0.0f;
        }
    }
}

bool lfnn_v5_compute_bipolar(
    const int board[64], int is_white_turn, int castling_rights,
    float* q_atk_out, float* k_atk_out,
    float* q_def_out, float* k_def_out,
    float& alpha_out,
    float* h_trunk_out = nullptr) {
    if (!g_lfnn.loaded || g_lfnn.version != 5 || !g_lfnn.w5) return false;
    const auto& v5 = *g_lfnn.w5;
    const int in_ch = v5.in_ch; // 24
    const int C = v5.channels;
    const int D = v5.head_dim;
    const int S = v5.se_dim;
    const int G = v5.gate_dim;

    // 1. Encode 24-channel STM input in NHWC [64][24]
    alignas(64) float inp[64 * 24];
    lfnn_encode_planes24(board, is_white_turn, castling_rights, inp);

    // 2. Stem Conv3x3 + ReLU
    alignas(64) float buf_x[64 * 128];
    alignas(64) float buf_h[64 * 128];
    alignas(64) float buf_h2[64 * 128];

    lfnn_v3_conv3x3(inp, in_ch, v5.w_stem_nhwc.data(), v5.b_stem.data(), C, true, buf_x);

    // 3. SE-ResNet Trunk
    for (int b = 0; b < v5.num_blocks; ++b) {
        lfnn_se_resblock_step(buf_x, C, S, v5.blocks[b], buf_h, buf_h2);
    }
    if (h_trunk_out) {
        std::memcpy(h_trunk_out, buf_x, sizeof(float) * 64 * static_cast<size_t>(C));
    }

    // 4. Dual Q/K Projections (Head_Attack + Head_Defense)
    lfnn_v3_conv1x1(buf_x, C, v5.w_q_atk_nhwc.data(), v5.b_q_atk.data(), D, q_atk_out);
    lfnn_v3_conv1x1(buf_x, C, v5.w_k_atk_nhwc.data(), v5.b_k_atk.data(), D, k_atk_out);
    lfnn_v3_conv1x1(buf_x, C, v5.w_q_def_nhwc.data(), v5.b_q_def.data(), D, q_def_out);
    lfnn_v3_conv1x1(buf_x, C, v5.w_k_def_nhwc.data(), v5.b_k_def.data(), D, k_def_out);

    // 5. Rhythm Gate: GAP(buf_x) -> gate_fc1 + ReLU -> gate_fc2 -> Sigmoid
    alignas(64) float gap[128];
    std::memset(gap, 0, static_cast<size_t>(C) * sizeof(float));
    for (int sq = 0; sq < 64; ++sq) {
        const float* row = buf_x + sq * C;
        for (int c = 0; c < C; ++c) gap[c] += row[c];
    }
    constexpr float INV64 = 1.0f / 64.0f;
    for (int c = 0; c < C; ++c) gap[c] *= INV64;

    alignas(64) float g1[64];
    for (int m = 0; m < G; ++m) {
        float acc = v5.b_gate1[m] + lfnn_v3_dot(v5.w_gate1.data() + static_cast<size_t>(m) * C, gap, C);
        g1[m] = acc > 0.0f ? acc : 0.0f;
    }
    float g2 = v5.b_gate2;
    for (int m = 0; m < G; ++m) g2 += v5.w_gate2[m] * g1[m];
    alpha_out = 1.0f / (1.0f + std::exp(-g2));
    g_lfnn.last_bipolar_alpha = alpha_out;
    return true;
}

inline float lfnn_v5_score_move(
    int stm_idx,
    const float* q_atk, const float* k_atk,
    const float* q_def, const float* k_def,
    float alpha,
    const LFNNModel::LFNNv5Storage& v5) {
    const int from = (stm_idx >> 6) & 63;
    const int to = stm_idx & 63;
    const int D = v5.head_dim;
    const float l_atk = lfnn_v3_dot(q_atk + from * D, k_atk + to * D, D) * v5.inv_sqrt_d + v5.b_move_atk[stm_idx];
    const float l_def = lfnn_v3_dot(q_def + from * D, k_def + to * D, D) * v5.inv_sqrt_d + v5.b_move_def[stm_idx];
    return alpha * l_atk + (1.0f - alpha) * l_def;
}

void tiny_build_fast_storage(const LFNNModel::LFNNv3Storage& net, TinyFastStorage& fast) {
    fast.valid = false;
    if (net.in_ch != 24 || net.channels != 32 || net.head_dim != 16 || net.se_dim > 16) return;
    fast.C = 32;
    fast.B = net.num_blocks;
    fast.S = net.se_dim;

    for (int k = 0; k < 9; ++k) {
        for (int ic = 0; ic < 24; ++ic) {
            const float* src = net.w_stem_nhwc.data() + (static_cast<size_t>(k) * 24 + ic) * 32;
            std::memcpy(fast.stem_dyn_w[k][ic], src, sizeof(float) * 32);
        }
    }
    for (int rb = 0; rb < 3; ++rb) {
        const int kh_lo = (rb == 0) ? 1 : 0;
        const int kh_hi = (rb == 2) ? 1 : 2;
        for (int cb = 0; cb < 3; ++cb) {
            const int kw_lo = (cb == 0) ? 1 : 0;
            const int kw_hi = (cb == 2) ? 1 : 2;
            const int edge = rb * 3 + cb;
            std::memcpy(fast.stem_edge_base[edge], net.b_stem.data(), sizeof(float) * 32);
            std::memset(fast.stem_edge_cast[edge], 0, sizeof(fast.stem_edge_cast[edge]));
            for (int kh = kh_lo; kh <= kh_hi; ++kh) {
                for (int kw = kw_lo; kw <= kw_hi; ++kw) {
                    const int k = kh * 3 + kw;
                    for (int oc = 0; oc < 32; ++oc) {
                        fast.stem_edge_base[edge][oc] += fast.stem_dyn_w[k][12][oc];
                        for (int bit = 0; bit < 4; ++bit) {
                            fast.stem_edge_cast[edge][bit][oc] += fast.stem_dyn_w[k][13 + bit][oc];
                        }
                    }
                }
            }
        }
    }

    auto transform_w_winograd = [](const float* w_nhwc, float U_out[16][32][32]) {
        for (int ic = 0; ic < 32; ++ic) {
            for (int oc = 0; oc < 32; ++oc) {
                float g[3][3];
                for (int kh = 0; kh < 3; ++kh) {
                    for (int kw = 0; kw < 3; ++kw) {
                        g[kh][kw] = w_nhwc[((kh * 3 + kw) * 32 + ic) * 32 + oc];
                    }
                }
                float T[4][3];
                for (int kw = 0; kw < 3; ++kw) {
                    T[0][kw] = g[0][kw];
                    T[1][kw] = 0.5f * (g[0][kw] + g[1][kw] + g[2][kw]);
                    T[2][kw] = 0.5f * (g[0][kw] - g[1][kw] + g[2][kw]);
                    T[3][kw] = g[2][kw];
                }
                for (int i = 0; i < 4; ++i) {
                    U_out[i * 4 + 0][ic][oc] = T[i][0];
                    U_out[i * 4 + 1][ic][oc] = 0.5f * (T[i][0] + T[i][1] + T[i][2]);
                    U_out[i * 4 + 2][ic][oc] = 0.5f * (T[i][0] - T[i][1] + T[i][2]);
                    U_out[i * 4 + 3][ic][oc] = T[i][2];
                }
            }
        }
    };

    fast.blocks.resize(fast.B);
    for (int b = 0; b < fast.B; ++b) {
        const auto& src = net.blocks[b];
        auto& dst = fast.blocks[b];
        transform_w_winograd(src.w1_nhwc.data(), dst.u1);
        std::memcpy(dst.b1, src.b1.data(), sizeof(float) * 32);
        transform_w_winograd(src.w2_nhwc.data(), dst.u2);
        std::memcpy(dst.b2, src.b2.data(), sizeof(float) * 32);
        if (fast.S > 0) {
            std::memcpy(dst.w_se1, src.w_se1.data(), sizeof(float) * fast.S * 32);
            std::memcpy(dst.b_se1, src.b_se1.data(), sizeof(float) * fast.S);
            for (int c = 0; c < 32; ++c) {
                for (int m = 0; m < fast.S; ++m) {
                    dst.w_se2_t[m][c] = src.w_se2[static_cast<size_t>(c) * fast.S + m];
                }
            }
            std::memcpy(dst.b_se2, src.b_se2.data(), sizeof(float) * 32);
        }
    }
    std::memcpy(fast.w_q, net.w_q_nhwc.data(), sizeof(float) * 32 * 16);
    std::memcpy(fast.b_q, net.b_q.data(), sizeof(float) * 16);
    std::memcpy(fast.w_k, net.w_k_nhwc.data(), sizeof(float) * 32 * 16);
    std::memcpy(fast.b_k, net.b_k.data(), sizeof(float) * 16);
    fast.valid = true;
}

void tiny_stem_bitmask_conv3x3(const uint64_t bb[24], const TinyFastStorage& fast, float* out_nhwc) {
    alignas(64) float eff_bias[9][32];
#if defined(__AVX2__)
    for (int e = 0; e < 9; ++e) {
        __m256 e0 = _mm256_load_ps(fast.stem_edge_base[e] + 0);
        __m256 e1 = _mm256_load_ps(fast.stem_edge_base[e] + 8);
        __m256 e2 = _mm256_load_ps(fast.stem_edge_base[e] + 16);
        __m256 e3 = _mm256_load_ps(fast.stem_edge_base[e] + 24);
        for (int bit = 0; bit < 4; ++bit) {
            if (!bb[13 + bit]) continue;
            e0 = _mm256_add_ps(e0, _mm256_load_ps(fast.stem_edge_cast[e][bit] + 0));
            e1 = _mm256_add_ps(e1, _mm256_load_ps(fast.stem_edge_cast[e][bit] + 8));
            e2 = _mm256_add_ps(e2, _mm256_load_ps(fast.stem_edge_cast[e][bit] + 16));
            e3 = _mm256_add_ps(e3, _mm256_load_ps(fast.stem_edge_cast[e][bit] + 24));
        }
        _mm256_store_ps(eff_bias[e] + 0,  e0);
        _mm256_store_ps(eff_bias[e] + 8,  e1);
        _mm256_store_ps(eff_bias[e] + 16, e2);
        _mm256_store_ps(eff_bias[e] + 24, e3);
    }
    for (int r = 0; r < 8; ++r) {
        const int rb = (r == 0) ? 0 : (r == 7 ? 2 : 1);
        for (int c = 0; c < 8; ++c) {
            const int cb = (c == 0) ? 0 : (c == 7 ? 2 : 1);
            const float* eb = eff_bias[rb * 3 + cb];
            float* dst = out_nhwc + (r * 8 + c) * 32;
            _mm256_store_ps(dst + 0,  _mm256_load_ps(eb + 0));
            _mm256_store_ps(dst + 8,  _mm256_load_ps(eb + 8));
            _mm256_store_ps(dst + 16, _mm256_load_ps(eb + 16));
            _mm256_store_ps(dst + 24, _mm256_load_ps(eb + 24));
        }
    }
    static constexpr int SPARSE_CH[19] = {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 17, 18, 19, 20, 21, 22, 23
    };
    for (int ch : SPARSE_CH) {
        uint64_t bits = bb[ch];
        while (bits) {
            const int sq = core::tesla_pop_first(bits);
            const int sr = sq >> 3;
            const int sc = sq & 7;
            const int r0 = std::max(0, sr - 1), r1 = std::min(7, sr + 1);
            const int c0 = std::max(0, sc - 1), c1 = std::min(7, sc + 1);
            for (int nr = r0; nr <= r1; ++nr) {
                const int kh = 1 + (sr - nr);
                for (int nc = c0; nc <= c1; ++nc) {
                    const int kw = 1 + (sc - nc);
                    const float* w = fast.stem_dyn_w[kh * 3 + kw][ch];
                    float* dst = out_nhwc + (nr * 8 + nc) * 32;
                    _mm256_store_ps(dst + 0,  _mm256_add_ps(_mm256_load_ps(dst + 0),  _mm256_load_ps(w + 0)));
                    _mm256_store_ps(dst + 8,  _mm256_add_ps(_mm256_load_ps(dst + 8),  _mm256_load_ps(w + 8)));
                    _mm256_store_ps(dst + 16, _mm256_add_ps(_mm256_load_ps(dst + 16), _mm256_load_ps(w + 16)));
                    _mm256_store_ps(dst + 24, _mm256_add_ps(_mm256_load_ps(dst + 24), _mm256_load_ps(w + 24)));
                }
            }
        }
    }
    const __m256 vzero = _mm256_setzero_ps();
    for (int i = 0; i < 64 * 32; i += 32) {
        _mm256_store_ps(out_nhwc + i + 0,  _mm256_max_ps(vzero, _mm256_load_ps(out_nhwc + i + 0)));
        _mm256_store_ps(out_nhwc + i + 8,  _mm256_max_ps(vzero, _mm256_load_ps(out_nhwc + i + 8)));
        _mm256_store_ps(out_nhwc + i + 16, _mm256_max_ps(vzero, _mm256_load_ps(out_nhwc + i + 16)));
        _mm256_store_ps(out_nhwc + i + 24, _mm256_max_ps(vzero, _mm256_load_ps(out_nhwc + i + 24)));
    }
#else
    for (int e = 0; e < 9; ++e) {
        std::memcpy(eff_bias[e], fast.stem_edge_base[e], sizeof(float) * 32);
        for (int bit = 0; bit < 4; ++bit) {
            if (!bb[13 + bit]) continue;
            for (int oc = 0; oc < 32; ++oc) eff_bias[e][oc] += fast.stem_edge_cast[e][bit][oc];
        }
    }
    for (int r = 0; r < 8; ++r) {
        const int rb = (r == 0) ? 0 : (r == 7 ? 2 : 1);
        for (int c = 0; c < 8; ++c) {
            const int cb = (c == 0) ? 0 : (c == 7 ? 2 : 1);
            std::memcpy(out_nhwc + (r * 8 + c) * 32, eff_bias[rb * 3 + cb], sizeof(float) * 32);
        }
    }
    static constexpr int SPARSE_CH[19] = {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 17, 18, 19, 20, 21, 22, 23
    };
    for (int ch : SPARSE_CH) {
        uint64_t bits = bb[ch];
        while (bits) {
            const int sq = core::tesla_pop_first(bits);
            const int sr = sq >> 3, sc = sq & 7;
            const int r0 = std::max(0, sr - 1), r1 = std::min(7, sr + 1);
            const int c0 = std::max(0, sc - 1), c1 = std::min(7, sc + 1);
            for (int nr = r0; nr <= r1; ++nr) {
                const int kh = 1 + (sr - nr);
                for (int nc = c0; nc <= c1; ++nc) {
                    const int kw = 1 + (sc - nc);
                    const float* w = fast.stem_dyn_w[kh * 3 + kw][ch];
                    float* dst = out_nhwc + (nr * 8 + nc) * 32;
                    for (int oc = 0; oc < 32; ++oc) dst[oc] += w[oc];
                }
            }
        }
    }
    for (int i = 0; i < 64 * 32; ++i) if (out_nhwc[i] < 0.0f) out_nhwc[i] = 0.0f;
#endif
}

void tiny_winograd_f2x2_conv3x3(
    const float* __restrict in_nhwc,
    const float U[16][32][32],
    const float* __restrict bias,
    bool apply_relu,
    float* __restrict out_nhwc) {
    alignas(64) float pad[10][10][32];
    std::memset(pad[0], 0, sizeof(pad[0]));
    std::memset(pad[9], 0, sizeof(pad[9]));
    for (int r = 0; r < 8; ++r) {
        std::memset(pad[r + 1][0], 0, sizeof(float) * 32);
        std::memcpy(pad[r + 1][1], in_nhwc + static_cast<size_t>(r) * 8 * 32, sizeof(float) * 8 * 32);
        std::memset(pad[r + 1][9], 0, sizeof(float) * 32);
    }

    alignas(64) float V[16][16][32];
    alignas(64) float M[16][16][32];

#if defined(__AVX2__)
    // 1. Zero-spill Input Transform V = B^T d B (one output row i at a time -> <= 8 YMM regs live)
    for (int tr = 0; tr < 4; ++tr) {
        for (int tc = 0; tc < 4; ++tc) {
            const int tile = tr * 4 + tc;
            const float* pbase = &pad[2 * tr][2 * tc][0];
            for (int c8 = 0; c8 < 32; c8 += 8) {
                auto store_row = [&](int i, __m256 r0, __m256 r1, __m256 r2, __m256 r3) __attribute__((always_inline)) {
                    _mm256_store_ps(&V[i * 4 + 0][tile][c8], _mm256_sub_ps(r0, r2));
                    _mm256_store_ps(&V[i * 4 + 1][tile][c8], _mm256_add_ps(r1, r2));
                    _mm256_store_ps(&V[i * 4 + 2][tile][c8], _mm256_sub_ps(r2, r1));
                    _mm256_store_ps(&V[i * 4 + 3][tile][c8], _mm256_sub_ps(r1, r3));
                };
                auto ld = [&](int ry, int cx) __attribute__((always_inline)) {
                    return _mm256_load_ps(pbase + ((ry * 10 + cx) * 32 + c8));
                };
                store_row(0, _mm256_sub_ps(ld(0, 0), ld(2, 0)), _mm256_sub_ps(ld(0, 1), ld(2, 1)),
                             _mm256_sub_ps(ld(0, 2), ld(2, 2)), _mm256_sub_ps(ld(0, 3), ld(2, 3)));
                const __m256 p10 = ld(1, 0), p20 = ld(2, 0);
                const __m256 p11 = ld(1, 1), p21 = ld(2, 1);
                const __m256 p12 = ld(1, 2), p22 = ld(2, 2);
                const __m256 p13 = ld(1, 3), p23 = ld(2, 3);
                store_row(1, _mm256_add_ps(p10, p20), _mm256_add_ps(p11, p21),
                             _mm256_add_ps(p12, p22), _mm256_add_ps(p13, p23));
                store_row(2, _mm256_sub_ps(p20, p10), _mm256_sub_ps(p21, p11),
                             _mm256_sub_ps(p22, p12), _mm256_sub_ps(p23, p13));
                store_row(3, _mm256_sub_ps(p10, ld(3, 0)), _mm256_sub_ps(p11, ld(3, 1)),
                             _mm256_sub_ps(p12, ld(3, 2)), _mm256_sub_ps(p13, ld(3, 3)));
            }
        }
    }

    // 2. Hadamard GEMM per frequency: 2 tiles x 32 channels (linear L1 U streaming, zero spills)
    for (int freq = 0; freq < 16; ++freq) {
        const float (*Uf)[32] = U[freq];
        const float (*Vf)[32] = V[freq];
        float (*Mf)[32] = M[freq];
        for (int t = 0; t < 16; t += 2) {
            const float* vp0 = Vf[t];
            const float* vp1 = Vf[t + 1];
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps(), b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
            for (int ic = 0; ic < 32; ++ic) {
                const __m256 s0 = _mm256_broadcast_ss(vp0 + ic);
                const __m256 s1 = _mm256_broadcast_ss(vp1 + ic);
                const float* wp = Uf[ic];
                const __m256 w0 = _mm256_load_ps(wp + 0);
                const __m256 w1 = _mm256_load_ps(wp + 8);
                const __m256 w2 = _mm256_load_ps(wp + 16);
                const __m256 w3 = _mm256_load_ps(wp + 24);
                a0 = lfnn_fmadd256(s0, w0, a0);
                a1 = lfnn_fmadd256(s0, w1, a1);
                a2 = lfnn_fmadd256(s0, w2, a2);
                a3 = lfnn_fmadd256(s0, w3, a3);
                b0 = lfnn_fmadd256(s1, w0, b0);
                b1 = lfnn_fmadd256(s1, w1, b1);
                b2 = lfnn_fmadd256(s1, w2, b2);
                b3 = lfnn_fmadd256(s1, w3, b3);
            }
            _mm256_store_ps(Mf[t] + 0,  a0); _mm256_store_ps(Mf[t] + 8,  a1);
            _mm256_store_ps(Mf[t] + 16, a2); _mm256_store_ps(Mf[t] + 24, a3);
            _mm256_store_ps(Mf[t + 1] + 0,  b0); _mm256_store_ps(Mf[t + 1] + 8,  b1);
            _mm256_store_ps(Mf[t + 1] + 16, b2); _mm256_store_ps(Mf[t + 1] + 24, b3);
        }
    }

    // 3. Zero-spill Output Inverse Transform Y = A^T M A + bias (+ ReLU)
    const __m256 vzero = _mm256_setzero_ps();
    for (int tr = 0; tr < 4; ++tr) {
        for (int tc = 0; tc < 4; ++tc) {
            const int tile = tr * 4 + tc;
            for (int c8 = 0; c8 < 32; c8 += 8) {
                const __m256 bvec = _mm256_loadu_ps(bias + c8);
                auto eval_row = [&](bool is_row0, float* dst0, float* dst1) __attribute__((always_inline)) {
                    __m256 s[4];
                    for (int j = 0; j < 4; ++j) {
                        const __m256 m1 = _mm256_load_ps(&M[1 * 4 + j][tile][c8]);
                        const __m256 m2 = _mm256_load_ps(&M[2 * 4 + j][tile][c8]);
                        if (is_row0) {
                            const __m256 m0 = _mm256_load_ps(&M[0 * 4 + j][tile][c8]);
                            s[j] = _mm256_add_ps(_mm256_add_ps(m0, m1), m2);
                        } else {
                            const __m256 m3 = _mm256_load_ps(&M[3 * 4 + j][tile][c8]);
                            s[j] = _mm256_sub_ps(_mm256_sub_ps(m1, m2), m3);
                        }
                    }
                    __m256 y0 = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(s[0], s[1]), s[2]), bvec);
                    __m256 y1 = _mm256_add_ps(_mm256_sub_ps(_mm256_sub_ps(s[1], s[2]), s[3]), bvec);
                    if (apply_relu) {
                        y0 = _mm256_max_ps(vzero, y0);
                        y1 = _mm256_max_ps(vzero, y1);
                    }
                    _mm256_store_ps(dst0, y0);
                    _mm256_store_ps(dst1, y1);
                };
                eval_row(true,
                         out_nhwc + ((2 * tr + 0) * 8 + (2 * tc + 0)) * 32 + c8,
                         out_nhwc + ((2 * tr + 0) * 8 + (2 * tc + 1)) * 32 + c8);
                eval_row(false,
                         out_nhwc + ((2 * tr + 1) * 8 + (2 * tc + 0)) * 32 + c8,
                         out_nhwc + ((2 * tr + 1) * 8 + (2 * tc + 1)) * 32 + c8);
            }
        }
    }
#else
    for (int tr = 0; tr < 4; ++tr) {
        for (int tc = 0; tc < 4; ++tc) {
            const int tile = tr * 4 + tc;
            for (int c = 0; c < 32; ++c) {
                float t[4][4];
                for (int j = 0; j < 4; ++j) {
                    const float d0 = pad[2 * tr + 0][2 * tc + j][c];
                    const float d1 = pad[2 * tr + 1][2 * tc + j][c];
                    const float d2 = pad[2 * tr + 2][2 * tc + j][c];
                    const float d3 = pad[2 * tr + 3][2 * tc + j][c];
                    t[0][j] = d0 - d2; t[1][j] = d1 + d2; t[2][j] = d2 - d1; t[3][j] = d1 - d3;
                }
                for (int i = 0; i < 4; ++i) {
                    V[i * 4 + 0][tile][c] = t[i][0] - t[i][2];
                    V[i * 4 + 1][tile][c] = t[i][1] + t[i][2];
                    V[i * 4 + 2][tile][c] = t[i][2] - t[i][1];
                    V[i * 4 + 3][tile][c] = t[i][1] - t[i][3];
                }
            }
        }
    }
    std::memset(M, 0, sizeof(M));
    for (int freq = 0; freq < 16; ++freq) {
        for (int t = 0; t < 16; ++t) {
            for (int ic = 0; ic < 32; ++ic) {
                const float v = V[freq][t][ic];
                for (int oc = 0; oc < 32; ++oc) M[freq][t][oc] += v * U[freq][ic][oc];
            }
        }
    }
    for (int tr = 0; tr < 4; ++tr) {
        for (int tc = 0; tc < 4; ++tc) {
            const int tile = tr * 4 + tc;
            for (int c = 0; c < 32; ++c) {
                float s0[4], s1[4];
                for (int j = 0; j < 4; ++j) {
                    const float m0 = M[0 * 4 + j][tile][c], m1 = M[1 * 4 + j][tile][c];
                    const float m2 = M[2 * 4 + j][tile][c], m3 = M[3 * 4 + j][tile][c];
                    s0[j] = m0 + m1 + m2;
                    s1[j] = m1 - m2 - m3;
                }
                float y[4] = {
                    s0[0] + s0[1] + s0[2] + bias[c],
                    s0[1] - s0[2] - s0[3] + bias[c],
                    s1[0] + s1[1] + s1[2] + bias[c],
                    s1[1] - s1[2] - s1[3] + bias[c]
                };
                if (apply_relu) for (int k = 0; k < 4; ++k) if (y[k] < 0.0f) y[k] = 0.0f;
                out_nhwc[((2 * tr + 0) * 8 + (2 * tc + 0)) * 32 + c] = y[0];
                out_nhwc[((2 * tr + 0) * 8 + (2 * tc + 1)) * 32 + c] = y[1];
                out_nhwc[((2 * tr + 1) * 8 + (2 * tc + 0)) * 32 + c] = y[2];
                out_nhwc[((2 * tr + 1) * 8 + (2 * tc + 1)) * 32 + c] = y[3];
            }
        }
    }
#endif
}

void tiny_se_resblock_avx2(
    float* __restrict buf_x, int S,
    const TinyFastStorage::WinogradBlock& blk,
    float* __restrict buf_h, float* __restrict buf_h2) {
    tiny_winograd_f2x2_conv3x3(buf_x, blk.u1, blk.b1, true,  buf_h);
    tiny_winograd_f2x2_conv3x3(buf_h, blk.u2, blk.b2, false, buf_h2);

#if defined(__AVX2__)
    const __m256 vzero = _mm256_setzero_ps();
    if (S > 0) {
        __m256 g0 = _mm256_setzero_ps(), g1 = _mm256_setzero_ps();
        __m256 g2 = _mm256_setzero_ps(), g3 = _mm256_setzero_ps();
        for (int sq = 0; sq < 64; ++sq) {
            const float* row = buf_h2 + sq * 32;
            g0 = _mm256_add_ps(g0, _mm256_load_ps(row + 0));
            g1 = _mm256_add_ps(g1, _mm256_load_ps(row + 8));
            g2 = _mm256_add_ps(g2, _mm256_load_ps(row + 16));
            g3 = _mm256_add_ps(g3, _mm256_load_ps(row + 24));
        }
        const __m256 inv64 = _mm256_set1_ps(1.0f / 64.0f);
        alignas(64) float gap[32];
        _mm256_store_ps(gap + 0,  _mm256_mul_ps(g0, inv64));
        _mm256_store_ps(gap + 8,  _mm256_mul_ps(g1, inv64));
        _mm256_store_ps(gap + 16, _mm256_mul_ps(g2, inv64));
        _mm256_store_ps(gap + 24, _mm256_mul_ps(g3, inv64));

        __m256 e0 = _mm256_load_ps(blk.b_se2 + 0);
        __m256 e1 = _mm256_load_ps(blk.b_se2 + 8);
        __m256 e2 = _mm256_load_ps(blk.b_se2 + 16);
        __m256 e3 = _mm256_load_ps(blk.b_se2 + 24);
        for (int m = 0; m < S; ++m) {
            const float acc = blk.b_se1[m] + lfnn_v3_dot(blk.w_se1 + static_cast<size_t>(m) * 32, gap, 32);
            if (acc <= 0.0f) continue;
            const __m256 vs1 = _mm256_set1_ps(acc);
            const float* wrow = blk.w_se2_t[m];
            e0 = lfnn_fmadd256(vs1, _mm256_load_ps(wrow + 0),  e0);
            e1 = lfnn_fmadd256(vs1, _mm256_load_ps(wrow + 8),  e1);
            e2 = lfnn_fmadd256(vs1, _mm256_load_ps(wrow + 16), e2);
            e3 = lfnn_fmadd256(vs1, _mm256_load_ps(wrow + 24), e3);
        }
        alignas(64) float s2[32];
        _mm256_store_ps(s2 + 0, e0); _mm256_store_ps(s2 + 8, e1);
        _mm256_store_ps(s2 + 16, e2); _mm256_store_ps(s2 + 24, e3);
        for (int c = 0; c < 32; ++c) s2[c] = 1.0f / (1.0f + std::exp(-s2[c]));

        const __m256 sv0 = _mm256_load_ps(s2 + 0);
        const __m256 sv1 = _mm256_load_ps(s2 + 8);
        const __m256 sv2 = _mm256_load_ps(s2 + 16);
        const __m256 sv3 = _mm256_load_ps(s2 + 24);
        for (int sq = 0; sq < 64; ++sq) {
            float* x = buf_x + sq * 32;
            const float* h = buf_h2 + sq * 32;
            _mm256_store_ps(x + 0,  _mm256_max_ps(vzero, lfnn_fmadd256(_mm256_load_ps(h + 0),  sv0, _mm256_load_ps(x + 0))));
            _mm256_store_ps(x + 8,  _mm256_max_ps(vzero, lfnn_fmadd256(_mm256_load_ps(h + 8),  sv1, _mm256_load_ps(x + 8))));
            _mm256_store_ps(x + 16, _mm256_max_ps(vzero, lfnn_fmadd256(_mm256_load_ps(h + 16), sv2, _mm256_load_ps(x + 16))));
            _mm256_store_ps(x + 24, _mm256_max_ps(vzero, lfnn_fmadd256(_mm256_load_ps(h + 24), sv3, _mm256_load_ps(x + 24))));
        }
    } else {
        for (int i = 0; i < 64 * 32; i += 32) {
            _mm256_store_ps(buf_x + i + 0,  _mm256_max_ps(vzero, _mm256_add_ps(_mm256_load_ps(buf_h2 + i + 0),  _mm256_load_ps(buf_x + i + 0))));
            _mm256_store_ps(buf_x + i + 8,  _mm256_max_ps(vzero, _mm256_add_ps(_mm256_load_ps(buf_h2 + i + 8),  _mm256_load_ps(buf_x + i + 8))));
            _mm256_store_ps(buf_x + i + 16, _mm256_max_ps(vzero, _mm256_add_ps(_mm256_load_ps(buf_h2 + i + 16), _mm256_load_ps(buf_x + i + 16))));
            _mm256_store_ps(buf_x + i + 24, _mm256_max_ps(vzero, _mm256_add_ps(_mm256_load_ps(buf_h2 + i + 24), _mm256_load_ps(buf_x + i + 24))));
        }
    }
#else
    if (S > 0) {
        alignas(64) float gap[32]{};
        for (int sq = 0; sq < 64; ++sq) for (int c = 0; c < 32; ++c) gap[c] += buf_h2[sq * 32 + c];
        for (int c = 0; c < 32; ++c) gap[c] *= (1.0f / 64.0f);
        alignas(64) float s1[16];
        for (int m = 0; m < S; ++m) {
            float acc = blk.b_se1[m];
            for (int c = 0; c < 32; ++c) acc += blk.w_se1[m * 32 + c] * gap[c];
            s1[m] = acc > 0.0f ? acc : 0.0f;
        }
        alignas(64) float s2[32];
        for (int c = 0; c < 32; ++c) {
            float acc = blk.b_se2[c];
            for (int m = 0; m < S; ++m) acc += blk.w_se2_t[m][c] * s1[m];
            s2[c] = 1.0f / (1.0f + std::exp(-acc));
        }
        for (int sq = 0; sq < 64; ++sq) {
            for (int c = 0; c < 32; ++c) {
                const float v = buf_h2[sq * 32 + c] * s2[c] + buf_x[sq * 32 + c];
                buf_x[sq * 32 + c] = v > 0.0f ? v : 0.0f;
            }
        }
    } else {
        for (int i = 0; i < 64 * 32; ++i) {
            const float v = buf_h2[i] + buf_x[i];
            buf_x[i] = v > 0.0f ? v : 0.0f;
        }
    }
#endif
}

void tiny_conv1x1_32_16(
    const float* __restrict in_nhwc, const float* __restrict w_nhwc, const float* __restrict bias,
    float* __restrict out_nhwc) {
#if defined(__AVX2__)
    const __m256 b0 = _mm256_load_ps(bias + 0);
    const __m256 b1 = _mm256_load_ps(bias + 8);
    for (int sq = 0; sq < 64; ++sq) {
        const float* px = in_nhwc + sq * 32;
        __m256 a0 = b0, a1 = b1;
        for (int ic = 0; ic < 32; ++ic) {
            const __m256 vv = _mm256_broadcast_ss(px + ic);
            const float* wrow = w_nhwc + ic * 16;
            a0 = lfnn_fmadd256(vv, _mm256_load_ps(wrow + 0), a0);
            a1 = lfnn_fmadd256(vv, _mm256_load_ps(wrow + 8), a1);
        }
        _mm256_storeu_ps(out_nhwc + sq * 16 + 0, a0);
        _mm256_storeu_ps(out_nhwc + sq * 16 + 8, a1);
    }
#else
    lfnn_v3_conv1x1(in_nhwc, 32, w_nhwc, bias, 16, out_nhwc);
#endif
}

bool tiny_fast_compute_qk(
    const TinyLFNNModel& model,
    const int board[64], int is_white_turn, int castling_rights,
    float* q_out, float* k_out) {
    if (!model.loaded || !model.net) return false;
    if (model.fast && model.fast->valid) {
        const auto& fast = *model.fast;
        uint64_t bb[24];
        lfnn_compute_plane_bitboards(board, is_white_turn, castling_rights, bb);

        alignas(64) float buf_x[64 * 32];
        alignas(64) float buf_h[64 * 32];
        alignas(64) float buf_h2[64 * 32];
        tiny_stem_bitmask_conv3x3(bb, fast, buf_x);
        for (int b = 0; b < fast.B; ++b) {
            tiny_se_resblock_avx2(buf_x, fast.S, fast.blocks[b], buf_h, buf_h2);
        }
        tiny_conv1x1_32_16(buf_x, fast.w_q, fast.b_q, q_out);
        tiny_conv1x1_32_16(buf_x, fast.w_k, fast.b_k, k_out);
        return true;
    }

    const auto& net = *model.net;
    const int in_ch = net.in_ch;
    const int C = net.channels;
    const int D = net.head_dim;
    const int S = net.se_dim;

    alignas(64) float inp[64 * 24];
    lfnn_encode_planes24(board, is_white_turn, castling_rights, inp);

    alignas(64) float buf_x[64 * 64];
    alignas(64) float buf_h[64 * 64];
    alignas(64) float buf_h2[64 * 64];

    lfnn_v3_conv3x3(inp, in_ch, net.w_stem_nhwc.data(), net.b_stem.data(), C, true, buf_x);
    for (int b = 0; b < net.num_blocks; ++b) {
        lfnn_se_resblock_step(buf_x, C, S, net.blocks[b], buf_h, buf_h2);
    }
    lfnn_v3_conv1x1(buf_x, C, net.w_q_nhwc.data(), net.b_q.data(), D, q_out);
    lfnn_v3_conv1x1(buf_x, C, net.w_k_nhwc.data(), net.b_k.data(), D, k_out);
    return true;
}

bool tiny_lfnn_compute_qk(
    const int board[64], int is_white_turn, int castling_rights,
    float* q_out, float* k_out) {
    return tiny_fast_compute_qk(g_tiny_lfnn, board, is_white_turn, castling_rights, q_out, k_out);
}

inline uint64_t tiny_lfnn_hash_position(const int board[64], int is_white_turn, int castling_rights) {
    uint64_t h = UINT64_C(0x9e3779b97f4a7c15)
               ^ (static_cast<uint64_t>(is_white_turn != 0 ? 1 : 0) << 6)
               ^ static_cast<uint64_t>(castling_rights & 15);
    for (int i = 0; i < 64; ++i) {
        const uint64_t x = static_cast<uint64_t>(board[i] + 8);
        h ^= x * UINT64_C(0xbf58476d1ce4e5b9);
        h = (h << 13) | (h >> 51);
        h *= UINT64_C(0x94d049bb133111eb);
    }
    h ^= h >> 30;
    h *= UINT64_C(0xbf58476d1ce4e5b9);
    h ^= h >> 27;
    return h;
}

TinyPly1CacheEntry* tiny_lfnn_get_cached_entry(const int board[64], int is_white_turn, int castling_rights) {
    if (!g_tiny_lfnn.loaded || !g_tiny_lfnn.net) return nullptr;
    const uint64_t key = tiny_lfnn_hash_position(board, is_white_turn, castling_rights);
    const uint64_t epoch = g_tiny_lfnn_epoch.load(std::memory_order_relaxed);
    TinyPly1CacheEntry* ways = t_ply1_tiny_cache.entries[key & (TINY_PLY1_CACHE_SETS - 1)];
    const uint32_t now = ++t_ply1_tiny_cache.clock;
    for (int w = 0; w < TINY_PLY1_CACHE_WAYS; ++w) {
        if (ways[w].valid && ways[w].epoch == epoch && ways[w].key == key) {
            ways[w].stamp = now;
            return &ways[w];
        }
    }
    int victim = 0;
    if (ways[0].valid && ways[0].epoch == epoch && (!ways[1].valid || ways[1].epoch != epoch || ways[1].stamp < ways[0].stamp)) {
        victim = 1;
    }
    TinyPly1CacheEntry& entry = ways[victim];
    if (!tiny_lfnn_compute_qk(board, is_white_turn, castling_rights, entry.q, entry.k)) {
        return nullptr;
    }
    entry.key = key;
    entry.epoch = epoch;
    entry.stamp = now;
    entry.mean_quiet = 0.0f;
    entry.has_mean = false;
    entry.valid = true;
    return &entry;
}

} // namespace

namespace core {

static constexpr int LFNN_FLIP_MOVE_MASK = (56 << 6) | 56;

bool lfnn_is_loaded() {
    return g_lfnn.loaded && (g_lfnn.w != nullptr || g_lfnn.w3 != nullptr || g_lfnn.w4 != nullptr || g_lfnn.w5 != nullptr);
}

bool lfnn_is_stm() {
    return g_lfnn.loaded && g_lfnn.version >= 2;
}

bool tiny_lfnn_is_loaded() {
    return g_tiny_lfnn.loaded && g_tiny_lfnn.net != nullptr;
}

bool tiny_lfnn_score_ply1_quiets(
    const int board[64], int is_white_turn, int castling_rights,
    const Move* moves, int count, float* out_centered) {
    if (!moves || !out_centered || count <= 0 || !tiny_lfnn_is_loaded()) return false;
    TinyPly1CacheEntry* entry = tiny_lfnn_get_cached_entry(board, is_white_turn, castling_rights);
    if (!entry) return false;

    const auto& net = *g_tiny_lfnn.net;
    const int D = net.head_dim;
    const int move_mask = (is_white_turn == 0) ? LFNN_FLIP_MOVE_MASK : 0;
    float sum = 0.0f;
    for (int i = 0; i < count; ++i) {
        const int stm_idx = ((moves[i].from << 6) | moves[i].to) ^ move_mask;
        const int from = (stm_idx >> 6) & 63;
        const int to = stm_idx & 63;
        const float v = lfnn_v3_dot(entry->q + from * D, entry->k + to * D, D) * net.inv_sqrt_d + net.b_move[stm_idx];
        out_centered[i] = v;
        sum += v;
    }
    const float mean = sum / static_cast<float>(count);
    entry->mean_quiet = mean;
    entry->has_mean = true;
    for (int i = 0; i < count; ++i) out_centered[i] -= mean;
    return true;
}

bool tiny_lfnn_lookup_ply1_centered(
    const int board[64], int is_white_turn, int castling_rights,
    int move_idx, float& out_centered) {
    if (!tiny_lfnn_is_loaded() || move_idx < 0 || move_idx >= 4096) return false;
    const uint64_t key = tiny_lfnn_hash_position(board, is_white_turn, castling_rights);
    const uint64_t epoch = g_tiny_lfnn_epoch.load(std::memory_order_relaxed);
    const TinyPly1CacheEntry* ways = t_ply1_tiny_cache.entries[key & (TINY_PLY1_CACHE_SETS - 1)];
    const TinyPly1CacheEntry* hit = nullptr;
    for (int w = 0; w < TINY_PLY1_CACHE_WAYS; ++w) {
        if (ways[w].valid && ways[w].has_mean && ways[w].epoch == epoch && ways[w].key == key) {
            hit = &ways[w];
            break;
        }
    }
    if (!hit) return false;

    const auto& net = *g_tiny_lfnn.net;
    const int D = net.head_dim;
    const int stm_idx = move_idx ^ ((is_white_turn == 0) ? LFNN_FLIP_MOVE_MASK : 0);
    const int from = (stm_idx >> 6) & 63;
    const int to = stm_idx & 63;
    const float v = lfnn_v3_dot(hit->q + from * D, hit->k + to * D, D) * net.inv_sqrt_d + net.b_move[stm_idx];
    out_centered = v - hit->mean_quiet;
    return true;
}

bool policy_nnue_is_loaded() {
    return pure_nnue::small_runtime().loaded && pure_nnue::unified_policy().loaded;
}

bool policy_nnue_score_quiets(
    TeslaPosition* pos, bool white, int castling_rights,
    const Move* moves, int count,
    float* out_centered, float* out_q, float* out_k, float* out_mean) {
    if (!pos || !moves || !out_centered || count <= 0 || !policy_nnue_is_loaded()) return false;
    const auto& up = pure_nnue::unified_policy();
    // 0% Accumulator tax: reuse small_acc_stack already maintained for Dual NNUE!
    pos->ensure_small_nnue();

    alignas(64) float local_q[pure_nnue::UPOL_QK_OUT];
    alignas(64) float local_k[pure_nnue::UPOL_QK_OUT];
    float* q_buf = out_q ? out_q : local_q;
    float* k_buf = out_k ? out_k : local_k;
    pos->current_small_acc().eval_unified_policy_qk(white, castling_rights, up, q_buf, k_buf);

    const int move_mask = white ? 0 : LFNN_FLIP_MOVE_MASK;
    float sum = 0.0f;
    for (int i = 0; i < count; ++i) {
        const int stm_idx = ((moves[i].from << 6) | moves[i].to) ^ move_mask;
        const float v = pure_nnue::score_unified_policy_move(stm_idx, q_buf, k_buf, up);
        out_centered[i] = v;
        sum += v;
    }
    const float mean = sum / static_cast<float>(count);
    if (out_mean) *out_mean = mean;
    for (int i = 0; i < count; ++i) out_centered[i] -= mean;
    return true;
}

float policy_nnue_score_single_centered(
    const float* q, const float* k, bool white, int move_idx, float mean_quiet) {
    if (!q || !k || !policy_nnue_is_loaded() || move_idx < 0 || move_idx >= 4096) return 0.0f;
    const auto& up = pure_nnue::unified_policy();
    const int stm_idx = move_idx ^ (white ? 0 : LFNN_FLIP_MOVE_MASK);
    return pure_nnue::score_unified_policy_move(stm_idx, q, k, up) - mean_quiet;
}

template <int CH>
inline void handoff_dw_conv3x3(
    const float* __restrict in_nhwc,
    const float w_k_ch[9][CH],
    const float* __restrict bias,
    float* __restrict out_nhwc) {
#if defined(__AVX2__)
    static_assert(CH % 8 == 0, "CH must be multiple of 8");
    constexpr int G = CH / 8;
    __m256 bv[G];
    for (int g = 0; g < G; ++g) bv[g] = _mm256_load_ps(bias + g * 8);
    for (int r = 0; r < 8; ++r) {
        for (int c = 0; c < 8; ++c) {
            __m256 acc[G];
            for (int g = 0; g < G; ++g) acc[g] = bv[g];
            for (int kh = 0; kh < 3; ++kh) {
                const int nr = r + kh - 1;
                if (nr < 0 || nr >= 8) continue;
                for (int kw = 0; kw < 3; ++kw) {
                    const int nc = c + kw - 1;
                    if (nc < 0 || nc >= 8) continue;
                    const float* px = in_nhwc + (nr * 8 + nc) * CH;
                    const float* pw = w_k_ch[kh * 3 + kw];
                    for (int g = 0; g < G; ++g) {
                        acc[g] = lfnn_fmadd256(_mm256_load_ps(px + g * 8), _mm256_load_ps(pw + g * 8), acc[g]);
                    }
                }
            }
            float* dst = out_nhwc + (r * 8 + c) * CH;
            for (int g = 0; g < G; ++g) _mm256_store_ps(dst + g * 8, acc[g]);
        }
    }
#else
    for (int r = 0; r < 8; ++r) {
        for (int c = 0; c < 8; ++c) {
            float* dst = out_nhwc + (r * 8 + c) * CH;
            std::memcpy(dst, bias, sizeof(float) * CH);
            for (int kh = 0; kh < 3; ++kh) {
                const int nr = r + kh - 1;
                if (nr < 0 || nr >= 8) continue;
                for (int kw = 0; kw < 3; ++kw) {
                    const int nc = c + kw - 1;
                    if (nc < 0 || nc >= 8) continue;
                    const float* px = in_nhwc + (nr * 8 + nc) * CH;
                    const float* pw = w_k_ch[kh * 3 + kw];
                    for (int ch = 0; ch < CH; ++ch) dst[ch] += px[ch] * pw[ch];
                }
            }
        }
    }
#endif
}

template <int IN_C, int OUT_C, bool APPLY_RELU, bool ADD_RESIDUAL>
inline void handoff_conv1x1(
    const float* __restrict in_nhwc,
    const float* __restrict w_nhwc,
    const float* __restrict bias,
    const float* __restrict res_nhwc,
    float* __restrict out_nhwc) {
#if defined(__AVX2__)
    static_assert(OUT_C % 8 == 0, "OUT_C must be multiple of 8");
    constexpr int G = OUT_C / 8;
    const __m256 vzero = _mm256_setzero_ps();
    __m256 bv[G];
    for (int g = 0; g < G; ++g) bv[g] = _mm256_load_ps(bias + g * 8);
    for (int sq = 0; sq < 64; ++sq) {
        const float* px = in_nhwc + sq * IN_C;
        __m256 acc[G];
        for (int g = 0; g < G; ++g) {
            acc[g] = ADD_RESIDUAL ? _mm256_add_ps(bv[g], _mm256_load_ps(res_nhwc + sq * OUT_C + g * 8)) : bv[g];
        }
        const float* pw = w_nhwc;
        for (int ic = 0; ic < IN_C; ++ic, pw += OUT_C) {
            const __m256 vv = _mm256_broadcast_ss(px + ic);
            for (int g = 0; g < G; ++g) {
                acc[g] = lfnn_fmadd256(vv, _mm256_load_ps(pw + g * 8), acc[g]);
            }
        }
        float* dst = out_nhwc + sq * OUT_C;
        for (int g = 0; g < G; ++g) {
            _mm256_store_ps(dst + g * 8, APPLY_RELU ? _mm256_max_ps(vzero, acc[g]) : acc[g]);
        }
    }
#else
    for (int sq = 0; sq < 64; ++sq) {
        const float* px = in_nhwc + sq * IN_C;
        float* dst = out_nhwc + sq * OUT_C;
        for (int oc = 0; oc < OUT_C; ++oc) {
            dst[oc] = bias[oc] + (ADD_RESIDUAL ? res_nhwc[sq * OUT_C + oc] : 0.0f);
        }
        for (int ic = 0; ic < IN_C; ++ic) {
            const float v = px[ic];
            const float* pw = w_nhwc + ic * OUT_C;
            for (int oc = 0; oc < OUT_C; ++oc) dst[oc] += v * pw[oc];
        }
        if (APPLY_RELU) {
            for (int oc = 0; oc < OUT_C; ++oc) if (dst[oc] < 0.0f) dst[oc] = 0.0f;
        }
    }
#endif
}

bool handoff_encode_root_from_trunk(const float* h_big, int c_big, float* s0_out) {
    if (!g_handoff.loaded || !h_big || !s0_out || c_big != g_handoff.c_big) return false;
    lfnn_v3_conv1x1(h_big, c_big, g_handoff.w_root_proj_nhwc.data(), g_handoff.b_root_proj, 32, s0_out);
    for (int i = 0; i < 64 * 32; ++i) {
        if (s0_out[i] < 0.0f) s0_out[i] = 0.0f;
    }
    return true;
}

bool handoff_is_loaded() {
    return g_handoff.loaded;
}

bool handoff_step_state(
    const float* s_prev, const HandoffPlyStep& step, int is_root_turn, float* s_out) {
    if (!g_handoff.loaded || !s_prev || !s_out || !step.valid) return false;
    alignas(64) float s_in[64 * 32];
    alignas(64) float x1[64 * 32];
    alignas(64) float x2[64 * 48];
    alignas(64) float x3[64 * 48];
    std::memcpy(s_in, s_prev, sizeof(s_in));

    for (int slot = 0; slot < 4; ++slot) {
        const int sq = step.changes[slot][0];
        if (sq < 0 || sq >= 64) continue;
        const int oc = std::clamp(int(step.changes[slot][1]), 0, 12);
        const int nc = std::clamp(int(step.changes[slot][2]), 0, 12);
        const float* e_new = g_handoff.piece_emb + nc * 32;
        const float* e_old = g_handoff.piece_emb + oc * 32;
        float* dst = s_in + sq * 32;
        for (int c = 0; c < 32; ++c) dst[c] += e_new[c] - e_old[c];
    }
    if (step.from_r >= 0 && step.from_r < 64 && step.to_r >= 0 && step.to_r < 64) {
        const int pt = std::clamp(int(step.moved_pt) - 1, 0, 5);
        const float* fe = g_handoff.from_emb + pt * 32;
        const float* te = g_handoff.to_emb + pt * 32;
        float* df = s_in + step.from_r * 32;
        float* dt = s_in + step.to_r * 32;
        for (int c = 0; c < 32; ++c) {
            df[c] += fe[c];
            dt[c] += te[c];
        }
    }
    const float* tb = g_handoff.turn_emb + (is_root_turn ? 32 : 0);
#if defined(__AVX2__)
    const __m256 tb0 = _mm256_load_ps(tb + 0), tb1 = _mm256_load_ps(tb + 8);
    const __m256 tb2 = _mm256_load_ps(tb + 16), tb3 = _mm256_load_ps(tb + 24);
    for (int sq = 0; sq < 64; ++sq) {
        float* d = s_in + sq * 32;
        _mm256_store_ps(d + 0,  _mm256_add_ps(_mm256_load_ps(d + 0),  tb0));
        _mm256_store_ps(d + 8,  _mm256_add_ps(_mm256_load_ps(d + 8),  tb1));
        _mm256_store_ps(d + 16, _mm256_add_ps(_mm256_load_ps(d + 16), tb2));
        _mm256_store_ps(d + 24, _mm256_add_ps(_mm256_load_ps(d + 24), tb3));
    }
#else
    for (int sq = 0; sq < 64; ++sq) {
        float* d = s_in + sq * 32;
        for (int c = 0; c < 32; ++c) d[c] += tb[c];
    }
#endif

    handoff_dw_conv3x3<32>(s_in, g_handoff.dw1_w, g_handoff.dw1_b, x1);
    handoff_conv1x1<32, 48, true, false>(x1, g_handoff.pw1_w, g_handoff.pw1_b, nullptr, x2);
    handoff_dw_conv3x3<48>(x2, g_handoff.dw2_w, g_handoff.dw2_b, x3);
    handoff_conv1x1<48, 32, false, true>(x3, g_handoff.pw2_w, g_handoff.pw2_b, s_in, s_out);
    return true;
}

bool handoff_compute_qk(
    const float* s_state, int is_root_turn, float* q_out, float* k_out) {
    if (!g_handoff.loaded || !s_state || !q_out || !k_out) return false;
    if (is_root_turn == 0) {
        handoff_conv1x1<32, 16, false, false>(s_state, g_handoff.q_opp_w, g_handoff.q_opp_b, nullptr, q_out);
        handoff_conv1x1<32, 16, false, false>(s_state, g_handoff.k_opp_w, g_handoff.k_opp_b, nullptr, k_out);
    } else {
        handoff_conv1x1<32, 16, false, false>(s_state, g_handoff.q_self_w, g_handoff.q_self_b, nullptr, q_out);
        handoff_conv1x1<32, 16, false, false>(s_state, g_handoff.k_self_w, g_handoff.k_self_b, nullptr, k_out);
    }
    return true;
}

inline float handoff_dot16(const float* a, const float* b) {
#if defined(__AVX2__)
    __m256 acc0 = _mm256_mul_ps(_mm256_loadu_ps(a), _mm256_loadu_ps(b));
    __m256 acc = lfnn_fmadd256(_mm256_loadu_ps(a + 8), _mm256_loadu_ps(b + 8), acc0);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
#else
    float acc = 0.0f;
    for (int i = 0; i < 16; ++i) acc += a[i] * b[i];
    return acc;
#endif
}

bool handoff_score_moves_centered(
    const float* q, const float* k, int is_root_turn, bool root_white,
    const Move* moves, int count, float* out_centered, float& out_mean) {
    if (!g_handoff.loaded || !q || !k || !moves || !out_centered || count <= 0) return false;
    const float* b_mv = (is_root_turn == 0) ? g_handoff.b_opp : g_handoff.b_self;
    const int move_mask = root_white ? 0 : LFNN_FLIP_MOVE_MASK;
    float sum = 0.0f;
    for (int i = 0; i < count; ++i) {
        const int r_idx = ((moves[i].from << 6) | moves[i].to) ^ move_mask;
        const int fr = (r_idx >> 6) & 63;
        const int tr = r_idx & 63;
        const float v = handoff_dot16(q + fr * 16, k + tr * 16) * g_handoff.inv_sqrt_d + b_mv[r_idx];
        out_centered[i] = v;
        sum += v;
    }
    const float mean = sum / static_cast<float>(count);
    out_mean = mean;
    for (int i = 0; i < count; ++i) out_centered[i] -= mean;
    return true;
}

float handoff_score_single_centered(
    const float* q, const float* k, int is_root_turn, bool root_white,
    int move_idx, float mean_quiet) {
    if (!g_handoff.loaded || !q || !k || move_idx < 0 || move_idx >= 4096) return 0.0f;
    const float* b_mv = (is_root_turn == 0) ? g_handoff.b_opp : g_handoff.b_self;
    const int r_idx = move_idx ^ (root_white ? 0 : LFNN_FLIP_MOVE_MASK);
    const int fr = (r_idx >> 6) & 63;
    const int tr = r_idx & 63;
    const float v = handoff_dot16(q + fr * 16, k + tr * 16) * g_handoff.inv_sqrt_d + b_mv[r_idx];
    return v - mean_quiet;
}

bool lfnn_compute_h2(const int board[64], int is_white_turn, int castling_rights, float h2_out[128]) {
    // Strictly disable interior-node MLP calls when running Timeline 2 (v3 Spatial ResNet)
    if (!g_lfnn.loaded || g_lfnn.version >= 3 || !g_lfnn.w) return false;
    const auto& ws = *g_lfnn.w;
    const float* rows[72];
    int n_rows = 0;
    const bool stm_mode = (g_lfnn.version >= 2);
    const bool stm_flip = stm_mode && !is_white_turn;
    const int sq_mask = stm_flip ? 56 : 0;
    for (int sq = 0; sq < 64; ++sq) {
        const int piece = board[sq];
        if (piece == 0) continue;
        const bool is_mine = stm_flip ? (piece < 0) : (piece > 0);
        const int p_color = is_mine ? 0 : 6;
        const int p_type = std::abs(piece) - 1;
        rows[n_rows++] = ws.w_fc1_t + ((p_color + p_type) * 64 + (sq ^ sq_mask)) * 256;
    }
    if (stm_mode) {
        rows[n_rows++] = ws.w_fc1_t + 768 * 256;
        if (stm_flip) {
            if (castling_rights & 4) rows[n_rows++] = ws.w_fc1_t + 769 * 256;
            if (castling_rights & 8) rows[n_rows++] = ws.w_fc1_t + 770 * 256;
            if (castling_rights & 1) rows[n_rows++] = ws.w_fc1_t + 771 * 256;
            if (castling_rights & 2) rows[n_rows++] = ws.w_fc1_t + 772 * 256;
        } else {
            if (castling_rights & 1) rows[n_rows++] = ws.w_fc1_t + 769 * 256;
            if (castling_rights & 2) rows[n_rows++] = ws.w_fc1_t + 770 * 256;
            if (castling_rights & 4) rows[n_rows++] = ws.w_fc1_t + 771 * 256;
            if (castling_rights & 8) rows[n_rows++] = ws.w_fc1_t + 772 * 256;
        }
    } else {
        if (is_white_turn)       rows[n_rows++] = ws.w_fc1_t + 768 * 256;
        if (castling_rights & 1) rows[n_rows++] = ws.w_fc1_t + 769 * 256;
        if (castling_rights & 2) rows[n_rows++] = ws.w_fc1_t + 770 * 256;
        if (castling_rights & 4) rows[n_rows++] = ws.w_fc1_t + 771 * 256;
        if (castling_rights & 8) rows[n_rows++] = ws.w_fc1_t + 772 * 256;
    }

    alignas(64) float h1[256];
    lfnn_fc1_relu(ws.b_fc1, rows, n_rows, h1);

    int nz1_idx[256];
    float nz1_val[256];
    int nnz1 = 0;
    for (int i = 0; i < 256; ++i) {
        if (h1[i] > 0.0f) {
            nz1_idx[nnz1] = i;
            nz1_val[nnz1] = h1[i];
            ++nnz1;
        }
    }

    lfnn_gemv64_sparse<true, 2, 256>(ws.b_fc2, ws.w_fc2_blk, nz1_idx, nz1_val, nnz1, h2_out);
    return true;
}

float lfnn_score_move(int idx, const float h2[128]) {
    const auto& ws = *g_lfnn.w;
    const float* w_row = ws.w_out_rows + static_cast<size_t>(idx) * 128;
    float dot = ws.b_out[idx];
#if defined(__AVX512F__)
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    for (int i = 0; i < 128; i += 32) {
        acc0 = _mm512_fmadd_ps(_mm512_load_ps(w_row + i),      _mm512_loadu_ps(h2 + i),      acc0);
        acc1 = _mm512_fmadd_ps(_mm512_load_ps(w_row + i + 16), _mm512_loadu_ps(h2 + i + 16), acc1);
    }
    dot += _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
#elif defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    for (int i = 0; i < 128; i += 32) {
        acc0 = lfnn_fmadd256(_mm256_load_ps(w_row + i),      _mm256_loadu_ps(h2 + i),      acc0);
        acc1 = lfnn_fmadd256(_mm256_load_ps(w_row + i + 8),  _mm256_loadu_ps(h2 + i + 8),  acc1);
        acc2 = lfnn_fmadd256(_mm256_load_ps(w_row + i + 16), _mm256_loadu_ps(h2 + i + 16), acc2);
        acc3 = lfnn_fmadd256(_mm256_load_ps(w_row + i + 24), _mm256_loadu_ps(h2 + i + 24), acc3);
    }
    __m256 s = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    __m128 hi = _mm256_extractf128_ps(s, 1);
    __m128 lo = _mm256_castps256_ps128(s);
    __m128 sum128 = _mm_add_ps(lo, hi);
    sum128 = _mm_hadd_ps(sum128, sum128);
    sum128 = _mm_hadd_ps(sum128, sum128);
    dot += _mm_cvtss_f32(sum128);
#else
    for (int i = 0; i < 128; ++i) {
        dot += w_row[i] * h2[i];
    }
#endif
    return dot;
}

bool compute_future_marginals_from_trunk(const float* trunk_nhwc, int C, float out_probs_4x64[256]) {
    if (!g_future_heads.loaded || C != g_future_heads.channels || C <= 0 || C > 128) return false;
    const auto& fh = g_future_heads;
    alignas(64) float buf_x[64 * 128];
    alignas(64) float buf_h[64 * 128];
    alignas(64) float buf_h2[64 * 128];
    alignas(64) float sq4[64 * 4];
    std::memcpy(buf_x, trunk_nhwc, sizeof(float) * 64 * static_cast<size_t>(C));
    for (int b = 0; b < fh.num_blocks; ++b) {
        lfnn_se_resblock_step(buf_x, C, fh.se_dim, fh.blocks[b], buf_h, buf_h2);
    }
    lfnn_v3_conv1x1(buf_x, C, fh.w_head_nhwc.data(), fh.b_head, 4, sq4);
    for (int ch = 0; ch < 4; ++ch) {
        float max_v = -1e30f;
        for (int sq = 0; sq < 64; ++sq) {
            const float v = sq4[sq * 4 + ch];
            if (v > max_v) max_v = v;
        }
        float esum = 0.0f;
        for (int sq = 0; sq < 64; ++sq) {
            const float e = std::exp(std::max(-30.0f, sq4[sq * 4 + ch] - max_v));
            out_probs_4x64[ch * 64 + sq] = e;
            esum += e;
        }
        const float inv = (esum > 0.0f) ? (1.0f / esum) : 0.0f;
        for (int sq = 0; sq < 64; ++sq) {
            out_probs_4x64[ch * 64 + sq] *= inv;
        }
    }
    return true;
}

void compute_lfnn_root_fast(const int board[64], bool white, int rights, int ep) {
    g_use_root_neural_policy = false;
    g_root_handoff_valid = false;
    g_root_heatmap_valid = false;
    g_root_future_valid = false;
    g_root_opp_valid = false;
    g_root_prob_valid = false;
    g_root_bipolar_active = false;
    g_root_bipolar_tension = false;
    g_root_bipolar_alpha = 0.5f;
    g_root_top1_prob = 0.0f;
    g_root_top1_gap = 0.0f;
    g_root_opp_max_prob = 0.0f;
    g_root_moves_left_valid = false;
    g_root_pred_moves_left = 30.0f;
    g_root_top1_idx = -1;
    g_root_atk_best_idx = -1;
    g_root_def_best_idx = -1;
    if (!g_lfnn.loaded) return;

    const bool is_v5 = (g_lfnn.version == 5 && g_lfnn.w5 != nullptr);
    const bool is_v4 = (g_lfnn.version == 4 && g_lfnn.w4 != nullptr);
    const bool is_v3 = (g_lfnn.version == 3 && g_lfnn.w3 != nullptr);
    alignas(64) int16_t h2_v4[lfnn_v4::H2_DIM];
    alignas(64) float h2[128];
    alignas(64) float q_buf[64 * 128];
    alignas(64) float k_buf[64 * 128];
    alignas(64) float q_def_buf[64 * 128];
    alignas(64) float k_def_buf[64 * 128];
    alignas(64) float trunk_buf[64 * 128];
    float alpha_v5 = 0.5f;

    bool want_future = false;
    if (is_v5) {
        const bool want_handoff = (g_use_handoff_net && g_handoff.loaded && g_lfnn.w5->channels == g_handoff.c_big);
        const bool want_ml = (g_use_moves_left && g_future_heads.loaded && g_future_heads.has_moves_left && g_lfnn.w5->channels == g_future_heads.channels);
        want_future = ((g_use_root_future_heads || g_use_root_opp_heads) && g_future_heads.loaded && g_lfnn.w5->channels == g_future_heads.channels);
        if (!lfnn_v5_compute_bipolar(board, white ? 1 : 0, rights,
                                     q_buf, k_buf, q_def_buf, k_def_buf, alpha_v5,
                                     (want_handoff || want_future || want_ml) ? trunk_buf : nullptr)) return;
        if (want_ml) {
            const int C = g_future_heads.channels;
            const int H = g_future_heads.ml_hidden;
            alignas(64) float gap[128]{};
            for (int sq = 0; sq < 64; ++sq) {
                const float* row = trunk_buf + sq * C;
                for (int c = 0; c < C; ++c) gap[c] += row[c];
            }
            constexpr float INV64 = 1.0f / 64.0f;
            for (int c = 0; c < C; ++c) gap[c] *= INV64;
            float out_acc = g_future_heads.ml_b2;
            for (int h = 0; h < H; ++h) {
                const float* wrow = g_future_heads.ml_w1.data() + static_cast<size_t>(h) * C;
                float acc = g_future_heads.ml_b1[h];
                for (int c = 0; c < C; ++c) acc += wrow[c] * gap[c];
                if (acc > 0.0f) out_acc += g_future_heads.ml_w2[h] * acc;
            }
            const float y_hat = 1.0f / (1.0f + std::exp(-std::clamp(out_acc, -20.0f, 20.0f)));
            g_root_pred_moves_left = y_hat * 60.0f;
            g_root_moves_left_valid = true;
        }
        if (want_handoff && handoff_encode_root_from_trunk(trunk_buf, g_lfnn.w5->channels, g_root_handoff_s0)) {
            g_root_handoff_white = white;
            g_root_handoff_valid = true;
            ++g_root_handoff_epoch;
        }
    } else if (is_v4) {
        int feats_v4[320];
        const int nf = lfnn_v4::extract_features_v4(board, white, rights, feats_v4);
        lfnn_v4::compute_h2(*g_lfnn.w4, feats_v4, nf, h2_v4);
    } else if (is_v3) {
        if (!lfnn_v3_compute_qk(board, white ? 1 : 0, rights, q_buf, k_buf)) return;
    } else {
        if (!g_lfnn.w) return;
        if (!lfnn_compute_h2(board, white ? 1 : 0, rights, h2)) return;
    }

    int b_tmp[64];
    std::memcpy(b_tmp, board, sizeof(b_tmp));
    Board pos_tmp(b_tmp);
    Move legal[MAX_MOVES];
    const int n_legal = generate_legal_moves_fast(
        b_tmp, white, legal, pos_tmp.king_sq[white ? 0 : 1], rights, ep, pos_tmp);
    if (n_legal <= 0) return;

    std::memset(g_root_neural_policy, 0, sizeof(g_root_neural_policy));
    uint16_t uniq_idx[MAX_MOVES];
    float uniq_val[MAX_MOVES];
    int n_uniq = 0;
    float sum = 0.0f;
    float best_atk_val = -1e30f;
    float best_def_val = -1e30f;
    int best_atk_pos = -1;
    int best_def_pos = -1;
    const int move_mask = (lfnn_is_stm() && !white) ? LFNN_FLIP_MOVE_MASK : 0;
    for (int i = 0; i < n_legal; ++i) {
        const Move& m = legal[i];
        if (m.promo != 0 && m.promo != QUEEN) continue;
        const int idx = (m.from << 6) | m.to;
        const int stm_idx = idx ^ move_mask;
        float val = 0.0f;
        if (is_v5) {
            const auto& v5 = *g_lfnn.w5;
            const int fsq = (stm_idx >> 6) & 63;
            const int tsq = stm_idx & 63;
            const int D = v5.head_dim;
            const float l_atk = lfnn_v3_dot(q_buf + fsq * D, k_buf + tsq * D, D) * v5.inv_sqrt_d + v5.b_move_atk[stm_idx];
            const float l_def = lfnn_v3_dot(q_def_buf + fsq * D, k_def_buf + tsq * D, D) * v5.inv_sqrt_d + v5.b_move_def[stm_idx];
            if (l_atk > best_atk_val) { best_atk_val = l_atk; best_atk_pos = n_uniq; }
            if (l_def > best_def_val) { best_def_val = l_def; best_def_pos = n_uniq; }
            val = alpha_v5 * l_atk + (1.0f - alpha_v5) * l_def;
        } else if (is_v4) {
            val = lfnn_v4::score_move(*g_lfnn.w4, stm_idx, h2_v4);
        } else if (is_v3) {
            val = lfnn_v3_score_move(stm_idx, q_buf, k_buf, *g_lfnn.w3);
        } else {
            val = lfnn_score_move(stm_idx, h2);
        }
        uniq_idx[n_uniq] = static_cast<uint16_t>(idx);
        uniq_val[n_uniq] = val;
        sum += val;
        ++n_uniq;
    }
    if (n_uniq <= 0) return;
    if (g_use_root_rescue && g_root_rescue_scale_pct > 0 && g_rescue_lfnn.loaded && g_rescue_lfnn.net) {
        alignas(64) float q_res[64 * 16];
        alignas(64) float k_res[64 * 16];
        if (tiny_fast_compute_qk(g_rescue_lfnn, board, white ? 1 : 0, rights, q_res, k_res)) {
            const auto& rnet = *g_rescue_lfnn.net;
            const int rD = rnet.head_dim;
            const int r_mask = white ? 0 : LFNN_FLIP_MOVE_MASK;
            const float beta = static_cast<float>(g_root_rescue_scale_pct) * 0.01f;
            for (int i = 0; i < n_uniq; ++i) {
                const int stm_idx = static_cast<int>(uniq_idx[i]) ^ r_mask;
                const int fsq = (stm_idx >> 6) & 63;
                const int tsq = stm_idx & 63;
                const float rval = lfnn_v3_dot(q_res + fsq * rD, k_res + tsq * rD, rD) * rnet.inv_sqrt_d + rnet.b_move[stm_idx];
                const float delta = beta * rval;
                uniq_val[i] += delta;
                sum += delta;
            }
        }
    }
    const float mean = sum / static_cast<float>(n_uniq);
    float max_val = -1e30f;
    int top1_pos = 0;
    for (int i = 0; i < n_uniq; ++i) {
        g_root_neural_policy[uniq_idx[i]] = uniq_val[i] - mean;
        if (uniq_val[i] > max_val) {
            max_val = uniq_val[i];
            top1_pos = i;
        }
    }
    if (is_v5) {
        // Compute exact combined softmax probabilities over legal moves (<0.0005 ms)
        float exp_sum = 0.0f;
        float exp_vals[MAX_MOVES];
        for (int i = 0; i < n_uniq; ++i) {
            const float e = std::exp(std::max(-30.0f, uniq_val[i] - max_val));
            exp_vals[i] = e;
            exp_sum += e;
        }
        const float inv_exp = (exp_sum > 0.0f) ? (1.0f / exp_sum) : 0.0f;
        g_root_bipolar_alpha = alpha_v5;
        g_root_top1_idx = static_cast<int>(uniq_idx[top1_pos]);
        g_root_top1_prob = exp_vals[top1_pos] * inv_exp;
        float top2_exp = 0.0f;
        for (int i = 0; i < n_uniq; ++i) {
            if (i != top1_pos && exp_vals[i] > top2_exp) top2_exp = exp_vals[i];
        }
        g_root_top1_gap = std::max(0.0f, g_root_top1_prob - top2_exp * inv_exp);
        g_root_atk_best_idx = (best_atk_pos >= 0) ? static_cast<int>(uniq_idx[best_atk_pos]) : -1;
        g_root_def_best_idx = (best_def_pos >= 0) ? static_cast<int>(uniq_idx[best_def_pos]) : -1;
        const float atk_p = (best_atk_pos >= 0) ? (exp_vals[best_atk_pos] * inv_exp) : 0.0f;
        const float def_p = (best_def_pos >= 0) ? (exp_vals[best_def_pos] * inv_exp) : 0.0f;
        // Genuine bipolar tension: poles disagree AND BOTH pole champions have real combined probability >= 7.5%
        g_root_bipolar_tension = (g_root_atk_best_idx != g_root_def_best_idx && atk_p >= 0.075f && def_p >= 0.075f);
        g_root_bipolar_active = true;

        float hot[64]{};
        float hot_from[64]{};
        if (g_use_root_lmr_tail) {
            std::fill_n(g_root_prob, 4096, 0.0f);
        }
        for (int i = 0; i < n_uniq; ++i) {
            const float p = exp_vals[i] * inv_exp;
            hot[uniq_idx[i] & 63] += p;
            hot_from[(uniq_idx[i] >> 6) & 63] += p;
            if (g_use_root_lmr_tail) {
                g_root_prob[uniq_idx[i]] = p;
            }
        }
        if (g_use_root_lmr_tail) {
            g_root_prob_valid = true;
        }
        const float hscale = 40.0f * static_cast<float>(g_lfnn_scale_pct);
        const float fscale = 25.0f * static_cast<float>(g_lfnn_scale_pct);
        for (int sq = 0; sq < 64; ++sq) {
            g_root_dest_bonus[sq] = std::clamp(static_cast<int>(hot[sq] * hscale), 0, 800);
            g_root_from_bonus[sq] = (hot_from[sq] >= 0.10f)
                ? std::clamp(static_cast<int>(hot_from[sq] * fscale), 0, 600)
                : 0;
        }
        g_root_heatmap_valid = true;
        if (want_future) {
            alignas(64) float fut_probs[256];
            if (compute_future_marginals_from_trunk(trunk_buf, g_lfnn.w5->channels, fut_probs)) {
                const int flip_sq = white ? 0 : 56;
                float max_of = 0.0f;
                float max_ot = 0.0f;
                for (int sq_stm = 0; sq_stm < 64; ++sq_stm) {
                    const int sq_b = sq_stm ^ flip_sq;
                    const float p_of = fut_probs[0 * 64 + sq_stm];
                    const float p_ot = fut_probs[1 * 64 + sq_stm];
                    const float p_uf = fut_probs[2 * 64 + sq_stm];
                    const float p_ut = fut_probs[3 * 64 + sq_stm];
                    if (p_of > max_of) max_of = p_of;
                    if (p_ot > max_ot) max_ot = p_ot;
                    g_root_opp_from_bonus[sq_b] = (p_of >= 0.08f) ? std::clamp(static_cast<int>(p_of * fscale), 0, 600) : 0;
                    g_root_opp_to_bonus[sq_b]   = std::clamp(static_cast<int>(p_ot * hscale), 0, 800);
                    g_root_our2_from_bonus[sq_b] = (p_uf >= 0.08f) ? std::clamp(static_cast<int>(p_uf * fscale), 0, 600) : 0;
                    g_root_our2_to_bonus[sq_b]   = std::clamp(static_cast<int>(p_ut * hscale), 0, 800);
                }
                g_root_opp_max_prob = std::sqrt(std::max(0.0f, max_of) * std::max(0.0f, max_ot));
                g_root_future_valid = g_use_root_future_heads;
                g_root_opp_valid = g_use_root_opp_heads;
            }
        }
    }
    g_use_root_neural_policy = true;
}

void clear_root_neural_policy() {
    g_use_root_neural_policy = false;
    g_root_handoff_valid = false;
    g_root_heatmap_valid = false;
    g_root_future_valid = false;
    g_root_opp_valid = false;
    g_root_opp_valid = false;
    g_root_prob_valid = false;
    g_root_bipolar_active = false;
    g_root_bipolar_tension = false;
    g_root_bipolar_alpha = 0.5f;
    g_root_top1_prob = 0.0f;
    g_root_top1_gap = 0.0f;
    g_root_opp_max_prob = 0.0f;
    g_root_moves_left_valid = false;
    g_root_pred_moves_left = 30.0f;
    g_root_top1_idx = -1;
    g_root_atk_best_idx = -1;
    g_root_def_best_idx = -1;
}

} // namespace core

extern "C" {

EXPORT void set_neural_policy(const float* logits4096) {
    if (!logits4096) {
        core::g_use_neural_policy = false;
        return;
    }
    std::memcpy(core::g_neural_policy, logits4096, sizeof(float) * 4096);
    core::g_use_neural_policy = true;
}

EXPORT void clear_neural_policy() {
    core::g_use_neural_policy = false;
    core::g_use_root_neural_policy = false;
    std::memset(core::g_neural_policy, 0, sizeof(float) * 4096);
}

EXPORT int get_neural_policy_enabled() {
    return core::g_use_neural_policy ? 1 : 0;
}

EXPORT void get_neural_policy(float* out_logits4096) {
    if (out_logits4096) {
        std::memcpy(out_logits4096, core::g_neural_policy, sizeof(float) * 4096);
    }
}

EXPORT void get_root_neural_policy(float* out_logits4096) {
    if (out_logits4096) {
        std::memcpy(out_logits4096, core::g_root_neural_policy, sizeof(float) * 4096);
    }
}

EXPORT int load_lfnn_model(const char* path) {
    if (!path) return 0;
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) return 0;

    char magic[4];
    f.read(magic, 4);
    if (std::memcmp(magic, "LFNN", 4) != 0) return 0;

    uint32_t ver, in_d, h1_d, h2_d, out_d, games;
    float c0;
    uint64_t ts;
    char reserved[24];

    f.read(reinterpret_cast<char*>(&ver), 4);
    f.read(reinterpret_cast<char*>(&in_d), 4);
    f.read(reinterpret_cast<char*>(&h1_d), 4);
    f.read(reinterpret_cast<char*>(&h2_d), 4);
    f.read(reinterpret_cast<char*>(&out_d), 4);
    f.read(reinterpret_cast<char*>(&c0), 4);
    f.read(reinterpret_cast<char*>(&games), 4);
    f.read(reinterpret_cast<char*>(&ts), 8);
    f.read(reserved, 24);
    if (!f) return 0;

    // Timeline 4: LFNN v5 Bipolar Spatial SE-ResNet (24 planes + Attack/Defense/RhythmGate)
    if (ver == 5) {
        uint32_t se_dim = 0, gate_dim = 0;
        std::memcpy(&se_dim, reserved, sizeof(uint32_t));
        std::memcpy(&gate_dim, reserved + 4, sizeof(uint32_t));
        if (in_d != 24 || h1_d < 8 || h1_d > 128 || (h1_d % 8) != 0
            || h2_d < 1 || h2_d > 16
            || out_d < 8 || out_d > 128 || (out_d % 8) != 0
            || se_dim > 64 || gate_dim < 1 || gate_dim > 64) {
            return 0;
        }

        const int in_ch = static_cast<int>(in_d);
        const int C = static_cast<int>(h1_d);
        const int B = static_cast<int>(h2_d);
        const int D = static_cast<int>(out_d);
        const int S = static_cast<int>(se_dim);
        const int G = static_cast<int>(gate_dim);

        auto v5 = std::make_unique<LFNNModel::LFNNv5Storage>();
        v5->in_ch = in_ch;
        v5->channels = C;
        v5->num_blocks = B;
        v5->head_dim = D;
        v5->se_dim = S;
        v5->gate_dim = G;
        v5->inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(D));

        std::vector<float> tmp_w;
        // 1. Stem
        tmp_w.resize(static_cast<size_t>(C) * in_ch * 9);
        v5->b_stem.resize(C);
        f.read(reinterpret_cast<char*>(tmp_w.data()), tmp_w.size() * sizeof(float));
        f.read(reinterpret_cast<char*>(v5->b_stem.data()), v5->b_stem.size() * sizeof(float));
        if (!f) return 0;
        lfnn_v3_transpose_conv3x3(tmp_w, C, in_ch, v5->w_stem_nhwc);

        // 2. SE-ResBlocks
        v5->blocks.resize(B);
        tmp_w.resize(static_cast<size_t>(C) * C * 9);
        for (int b = 0; b < B; ++b) {
            auto& blk = v5->blocks[b];
            blk.b1.resize(C);
            blk.b2.resize(C);
            f.read(reinterpret_cast<char*>(tmp_w.data()), tmp_w.size() * sizeof(float));
            f.read(reinterpret_cast<char*>(blk.b1.data()), blk.b1.size() * sizeof(float));
            if (!f) return 0;
            lfnn_v3_transpose_conv3x3(tmp_w, C, C, blk.w1_nhwc);
            lfnn_build_winograd_weights(blk.w1_nhwc.data(), C, blk.u1_wino);

            f.read(reinterpret_cast<char*>(tmp_w.data()), tmp_w.size() * sizeof(float));
            f.read(reinterpret_cast<char*>(blk.b2.data()), blk.b2.size() * sizeof(float));
            if (!f) return 0;
            lfnn_v3_transpose_conv3x3(tmp_w, C, C, blk.w2_nhwc);
            lfnn_build_winograd_weights(blk.w2_nhwc.data(), C, blk.u2_wino);

            if (S > 0) {
                blk.w_se1.resize(static_cast<size_t>(S) * C);
                blk.b_se1.resize(S);
                blk.w_se2.resize(static_cast<size_t>(C) * S);
                blk.b_se2.resize(C);
                f.read(reinterpret_cast<char*>(blk.w_se1.data()), blk.w_se1.size() * sizeof(float));
                f.read(reinterpret_cast<char*>(blk.b_se1.data()), blk.b_se1.size() * sizeof(float));
                f.read(reinterpret_cast<char*>(blk.w_se2.data()), blk.w_se2.size() * sizeof(float));
                f.read(reinterpret_cast<char*>(blk.b_se2.data()), blk.b_se2.size() * sizeof(float));
                if (!f) return 0;
            }
        }

        // 3. Head_Attack
        tmp_w.resize(static_cast<size_t>(D) * C);
        v5->b_q_atk.resize(D);
        v5->b_k_atk.resize(D);
        f.read(reinterpret_cast<char*>(tmp_w.data()), tmp_w.size() * sizeof(float));
        f.read(reinterpret_cast<char*>(v5->b_q_atk.data()), v5->b_q_atk.size() * sizeof(float));
        if (!f) return 0;
        lfnn_v3_transpose_conv1x1(tmp_w, D, C, v5->w_q_atk_nhwc);

        f.read(reinterpret_cast<char*>(tmp_w.data()), tmp_w.size() * sizeof(float));
        f.read(reinterpret_cast<char*>(v5->b_k_atk.data()), v5->b_k_atk.size() * sizeof(float));
        f.read(reinterpret_cast<char*>(v5->b_move_atk), sizeof(v5->b_move_atk));
        if (!f) return 0;
        lfnn_v3_transpose_conv1x1(tmp_w, D, C, v5->w_k_atk_nhwc);

        // 4. Head_Defense
        v5->b_q_def.resize(D);
        v5->b_k_def.resize(D);
        f.read(reinterpret_cast<char*>(tmp_w.data()), tmp_w.size() * sizeof(float));
        f.read(reinterpret_cast<char*>(v5->b_q_def.data()), v5->b_q_def.size() * sizeof(float));
        if (!f) return 0;
        lfnn_v3_transpose_conv1x1(tmp_w, D, C, v5->w_q_def_nhwc);

        f.read(reinterpret_cast<char*>(tmp_w.data()), tmp_w.size() * sizeof(float));
        f.read(reinterpret_cast<char*>(v5->b_k_def.data()), v5->b_k_def.size() * sizeof(float));
        f.read(reinterpret_cast<char*>(v5->b_move_def), sizeof(v5->b_move_def));
        if (!f) return 0;
        lfnn_v3_transpose_conv1x1(tmp_w, D, C, v5->w_k_def_nhwc);

        // 5. Rhythm Gate
        v5->w_gate1.resize(static_cast<size_t>(G) * C);
        v5->b_gate1.resize(G);
        v5->w_gate2.resize(G);
        f.read(reinterpret_cast<char*>(v5->w_gate1.data()), v5->w_gate1.size() * sizeof(float));
        f.read(reinterpret_cast<char*>(v5->b_gate1.data()), v5->b_gate1.size() * sizeof(float));
        f.read(reinterpret_cast<char*>(v5->w_gate2.data()), v5->w_gate2.size() * sizeof(float));
        f.read(reinterpret_cast<char*>(&v5->b_gate2), sizeof(float));
        if (!f) return 0;

        g_lfnn.version = ver;
        g_lfnn.in_dim = in_d;
        g_lfnn.h1_dim = h1_d;
        g_lfnn.h2_dim = h2_d;
        g_lfnn.out_dim = out_d;
        g_lfnn.c_0 = c0;
        g_lfnn.games = games;
        g_lfnn.w.reset();
        g_lfnn.w3.reset();
        g_lfnn.w4.reset();
        g_lfnn.w5 = std::move(v5);
        g_lfnn.loaded = true;
        return 1;
    }

    // Timeline 3: LFNN v4 Geometry-Augmented Policy MLP ("MLP co mat", int16 Q7)
    if (ver == 4) {
        if (in_d != lfnn_v4::INPUT_DIM || h1_d != lfnn_v4::H1_DIM
            || h2_d != lfnn_v4::H2_DIM || out_d != lfnn_v4::OUT_DIM) {
            return 0;
        }
        auto v4 = std::make_unique<lfnn_v4::LFNNv4Storage>();
        v4->w1_q.resize(static_cast<size_t>(lfnn_v4::INPUT_DIM) * lfnn_v4::H1_DIM);
        v4->w2_q.resize(static_cast<size_t>(lfnn_v4::H2_DIM) * lfnn_v4::H1_DIM);
        v4->w3_q.resize(static_cast<size_t>(lfnn_v4::OUT_DIM) * lfnn_v4::H2_DIM);
        f.read(reinterpret_cast<char*>(v4->w1_q.data()), v4->w1_q.size() * sizeof(int16_t));
        f.read(reinterpret_cast<char*>(v4->b1_q), sizeof(v4->b1_q));
        f.read(reinterpret_cast<char*>(v4->w2_q.data()), v4->w2_q.size() * sizeof(int16_t));
        f.read(reinterpret_cast<char*>(v4->b2_q), sizeof(v4->b2_q));
        f.read(reinterpret_cast<char*>(v4->w3_q.data()), v4->w3_q.size() * sizeof(int16_t));
        f.read(reinterpret_cast<char*>(v4->b3_q), sizeof(v4->b3_q));
        if (!f) return 0;

        g_lfnn.version = ver;
        g_lfnn.in_dim = in_d;
        g_lfnn.h1_dim = h1_d;
        g_lfnn.h2_dim = h2_d;
        g_lfnn.out_dim = out_d;
        g_lfnn.c_0 = c0;
        g_lfnn.games = games;
        g_lfnn.w.reset();
        g_lfnn.w3.reset();
        g_lfnn.w5.reset();
        g_lfnn.w4 = std::move(v4);
        g_lfnn.loaded = true;
        return 1;
    }

    // Timeline 2: LFNN v3 Spatial SE-ResNet + Q*K^T Attention Policy
    if (ver == 3) {
        uint32_t se_dim = 0;
        std::memcpy(&se_dim, reserved, sizeof(uint32_t));
        if (in_d != 17 || h1_d < 8 || h1_d > 128 || (h1_d % 8) != 0
            || h2_d < 1 || h2_d > 16
            || out_d < 8 || out_d > 128 || (out_d % 8) != 0
            || se_dim > 64) {
            return 0;
        }

        const int in_ch = static_cast<int>(in_d);
        const int C = static_cast<int>(h1_d);
        const int B = static_cast<int>(h2_d);
        const int D = static_cast<int>(out_d);
        const int S = static_cast<int>(se_dim);

        auto v3 = std::make_unique<LFNNModel::LFNNv3Storage>();
        v3->in_ch = in_ch;
        v3->channels = C;
        v3->num_blocks = B;
        v3->head_dim = D;
        v3->se_dim = S;
        v3->inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(D));

        std::vector<float> tmp_w;
        // 1. Stem
        tmp_w.resize(static_cast<size_t>(C) * in_ch * 9);
        v3->b_stem.resize(C);
        f.read(reinterpret_cast<char*>(tmp_w.data()), tmp_w.size() * sizeof(float));
        f.read(reinterpret_cast<char*>(v3->b_stem.data()), v3->b_stem.size() * sizeof(float));
        if (!f) return 0;
        lfnn_v3_transpose_conv3x3(tmp_w, C, in_ch, v3->w_stem_nhwc);

        // 2. SE-ResBlocks
        v3->blocks.resize(B);
        tmp_w.resize(static_cast<size_t>(C) * C * 9);
        for (int b = 0; b < B; ++b) {
            auto& blk = v3->blocks[b];
            blk.b1.resize(C);
            blk.b2.resize(C);
            f.read(reinterpret_cast<char*>(tmp_w.data()), tmp_w.size() * sizeof(float));
            f.read(reinterpret_cast<char*>(blk.b1.data()), blk.b1.size() * sizeof(float));
            if (!f) return 0;
            lfnn_v3_transpose_conv3x3(tmp_w, C, C, blk.w1_nhwc);
            lfnn_build_winograd_weights(blk.w1_nhwc.data(), C, blk.u1_wino);

            f.read(reinterpret_cast<char*>(tmp_w.data()), tmp_w.size() * sizeof(float));
            f.read(reinterpret_cast<char*>(blk.b2.data()), blk.b2.size() * sizeof(float));
            if (!f) return 0;
            lfnn_v3_transpose_conv3x3(tmp_w, C, C, blk.w2_nhwc);
            lfnn_build_winograd_weights(blk.w2_nhwc.data(), C, blk.u2_wino);

            if (S > 0) {
                blk.w_se1.resize(static_cast<size_t>(S) * C);
                blk.b_se1.resize(S);
                blk.w_se2.resize(static_cast<size_t>(C) * S);
                blk.b_se2.resize(C);
                f.read(reinterpret_cast<char*>(blk.w_se1.data()), blk.w_se1.size() * sizeof(float));
                f.read(reinterpret_cast<char*>(blk.b_se1.data()), blk.b_se1.size() * sizeof(float));
                f.read(reinterpret_cast<char*>(blk.w_se2.data()), blk.w_se2.size() * sizeof(float));
                f.read(reinterpret_cast<char*>(blk.b_se2.data()), blk.b_se2.size() * sizeof(float));
                if (!f) return 0;
            }
        }

        // 3. Q/K Attention Policy Head
        tmp_w.resize(static_cast<size_t>(D) * C);
        v3->b_q.resize(D);
        v3->b_k.resize(D);
        f.read(reinterpret_cast<char*>(tmp_w.data()), tmp_w.size() * sizeof(float));
        f.read(reinterpret_cast<char*>(v3->b_q.data()), v3->b_q.size() * sizeof(float));
        if (!f) return 0;
        lfnn_v3_transpose_conv1x1(tmp_w, D, C, v3->w_q_nhwc);

        f.read(reinterpret_cast<char*>(tmp_w.data()), tmp_w.size() * sizeof(float));
        f.read(reinterpret_cast<char*>(v3->b_k.data()), v3->b_k.size() * sizeof(float));
        f.read(reinterpret_cast<char*>(v3->b_move), sizeof(v3->b_move));
        if (!f) return 0;
        lfnn_v3_transpose_conv1x1(tmp_w, D, C, v3->w_k_nhwc);

        g_lfnn.version = ver;
        g_lfnn.in_dim = in_d;
        g_lfnn.h1_dim = h1_d;
        g_lfnn.h2_dim = h2_d;
        g_lfnn.out_dim = out_d;
        g_lfnn.c_0 = c0;
        g_lfnn.games = games;
        g_lfnn.w.reset();
        g_lfnn.w4.reset();
        g_lfnn.w5.reset();
        g_lfnn.w3 = std::move(v3);
        g_lfnn.loaded = true;
        return 1;
    }

    // Timeline 1: LFNN v1 / v2 MLP (773 -> 256 -> 128 -> 4096)
    if (ver < 1 || ver > 2 || in_d != 773 || h1_d != 256 || h2_d != 128 || out_d != 4096) return 0;

    std::vector<float> w_fc1(256 * 773);
    std::vector<float> w_fc2(128 * 256);
    std::vector<float> w_out(4096 * 128);
    auto ws_ptr = std::make_unique<LFNNModel::WeightsStorage>();
    auto& ws = *ws_ptr;

    f.read(reinterpret_cast<char*>(w_fc1.data()), w_fc1.size() * sizeof(float));
    f.read(reinterpret_cast<char*>(ws.b_fc1), sizeof(ws.b_fc1));
    f.read(reinterpret_cast<char*>(w_fc2.data()), w_fc2.size() * sizeof(float));
    f.read(reinterpret_cast<char*>(ws.b_fc2), sizeof(ws.b_fc2));
    f.read(reinterpret_cast<char*>(w_out.data()), w_out.size() * sizeof(float));
    f.read(reinterpret_cast<char*>(ws.b_out), sizeof(ws.b_out));

    if (!f) return 0;
    for (int feat = 0; feat < 773; ++feat) {
        for (int i = 0; i < 256; ++i) {
            ws.w_fc1_t[feat * 256 + i] = w_fc1[i * 773 + feat];
        }
    }
    for (int t = 0; t < 2; ++t) {
        for (int i = 0; i < 256; ++i) {
            for (int o = 0; o < 64; ++o) {
                ws.w_fc2_blk[(t * 256 + i) * 64 + o] = w_fc2[(t * 64 + o) * 256 + i];
            }
        }
    }
    for (int t = 0; t < 64; ++t) {
        for (int i = 0; i < 128; ++i) {
            for (int o = 0; o < 64; ++o) {
                ws.w_out_blk[(t * 128 + i) * 64 + o] = w_out[(t * 64 + o) * 128 + i];
            }
        }
    }
    std::memcpy(ws.w_out_rows, w_out.data(), w_out.size() * sizeof(float));

    g_lfnn.version = ver;
    g_lfnn.in_dim = in_d;
    g_lfnn.h1_dim = h1_d;
    g_lfnn.h2_dim = h2_d;
    g_lfnn.out_dim = out_d;
    g_lfnn.c_0 = c0;
    g_lfnn.games = games;
    g_lfnn.w3.reset();
    g_lfnn.w4.reset();
    g_lfnn.w5.reset();
    g_lfnn.w = std::move(ws_ptr);
    g_lfnn.loaded = true;
    return 1;
}

EXPORT int is_lfnn_loaded() {
    return g_lfnn.loaded ? 1 : 0;
}

EXPORT int get_lfnn_games_trained() {
    return g_lfnn.loaded ? static_cast<int>(g_lfnn.games) : 0;
}

EXPORT int get_lfnn_version() {
    return g_lfnn.loaded ? static_cast<int>(g_lfnn.version) : 0;
}

EXPORT float get_lfnn_bipolar_alpha() {
    return g_lfnn.last_bipolar_alpha;
}

EXPORT int compute_lfnn_policy(const int board[64], int is_white_turn, int castling_rights) {
    if (!g_lfnn.loaded) return 0;

    // Timeline 4: LFNN v5 Bipolar Spatial SE-ResNet full 4096 logits (for diagnostics & parity tests)
    if (g_lfnn.version == 5 && g_lfnn.w5) {
        alignas(64) float q_atk[64 * 128];
        alignas(64) float k_atk[64 * 128];
        alignas(64) float q_def[64 * 128];
        alignas(64) float k_def[64 * 128];
        float alpha = 0.5f;
        if (!lfnn_v5_compute_bipolar(board, is_white_turn, castling_rights,
                                     q_atk, k_atk, q_def, k_def, alpha)) return 0;
        const auto& v5 = *g_lfnn.w5;
        const int move_mask = !is_white_turn ? core::LFNN_FLIP_MOVE_MASK : 0;
        for (int from = 0; from < 64; ++from) {
            for (int to = 0; to < 64; ++to) {
                const int stm_idx = (from << 6) | to;
                const float val = lfnn_v5_score_move(stm_idx, q_atk, k_atk, q_def, k_def, alpha, v5);
                core::g_neural_policy[stm_idx ^ move_mask] = val;
            }
        }
        core::g_use_neural_policy = true;
        return 1;
    }

    // Timeline 2: LFNN v3 Spatial SE-ResNet full 4096 logits (for diagnostics & parity tests)
    if (g_lfnn.version == 3 && g_lfnn.w3) {
        alignas(64) float q_buf[64 * 128];
        alignas(64) float k_buf[64 * 128];
        if (!lfnn_v3_compute_qk(board, is_white_turn, castling_rights, q_buf, k_buf)) return 0;
        const auto& v3 = *g_lfnn.w3;
        const int move_mask = !is_white_turn ? core::LFNN_FLIP_MOVE_MASK : 0;
        for (int from = 0; from < 64; ++from) {
            for (int to = 0; to < 64; ++to) {
                const int stm_idx = (from << 6) | to;
                const float val = lfnn_v3_score_move(stm_idx, q_buf, k_buf, v3);
                core::g_neural_policy[stm_idx ^ move_mask] = val;
            }
        }
        core::g_use_neural_policy = true;
        return 1;
    }

    alignas(64) float h2[128];
    if (!core::lfnn_compute_h2(board, is_white_turn, castling_rights, h2)) return 0;

    const auto& ws = *g_lfnn.w;
    int nz2_idx[128];
    float nz2_val[128];
    int nnz2 = 0;
    for (int i = 0; i < 128; ++i) {
        if (h2[i] > 0.0f) {
            nz2_idx[nnz2] = i;
            nz2_val[nnz2] = h2[i];
            ++nnz2;
        }
    }

    if (core::lfnn_is_stm() && !is_white_turn) {
        alignas(64) float pol_stm[4096];
        lfnn_gemv64_sparse<false, 64, 128>(ws.b_out, ws.w_out_blk, nz2_idx, nz2_val, nnz2, pol_stm);
        for (int i = 0; i < 4096; ++i) {
            core::g_neural_policy[i] = pol_stm[i ^ core::LFNN_FLIP_MOVE_MASK];
        }
    } else {
        lfnn_gemv64_sparse<false, 64, 128>(ws.b_out, ws.w_out_blk, nz2_idx, nz2_val, nnz2, core::g_neural_policy);
    }

    core::g_use_neural_policy = true;
    return 1;
}

EXPORT int compute_lfnn_policy_fast(const int board[64], int is_white_turn, int castling_rights, int ep_square) {
    core::compute_lfnn_root_fast(board, is_white_turn != 0, castling_rights, ep_square);
    return core::g_use_root_neural_policy ? 1 : 0;
}

EXPORT int compute_lfnn_h2(const int board[64], int is_white_turn, int castling_rights, float* out_h2_128) {
    if (!out_h2_128) return 0;
    alignas(64) float h2[128];
    if (!core::lfnn_compute_h2(board, is_white_turn, castling_rights, h2)) return 0;
    std::memcpy(out_h2_128, h2, sizeof(h2));
    return 1;
}

EXPORT float score_lfnn_move(int move_idx, const float* h2_128) {
    if (!h2_128 || !g_lfnn.loaded || !g_lfnn.w || move_idx < 0 || move_idx >= 4096) return 0.0f;
    return core::lfnn_score_move(move_idx, h2_128);
}

EXPORT void set_lfnn_enabled(int enabled) {
    core::g_lfnn_search_enabled = (enabled != 0);
}

EXPORT int get_lfnn_enabled() {
    return core::g_lfnn_search_enabled ? 1 : 0;
}

EXPORT void set_lfnn_max_ply(int max_ply) {
    core::g_lfnn_max_ply = std::clamp(max_ply, 0, 8);
}

EXPORT int get_lfnn_max_ply() {
    return core::g_lfnn_max_ply;
}

EXPORT void set_lfnn_scale(int scale_pct) {
    core::g_lfnn_scale_pct = std::clamp(scale_pct, 0, 400);
}

EXPORT int get_lfnn_scale() {
    return core::g_lfnn_scale_pct;
}

EXPORT void set_lfnn_min_depth(int min_depth) {
    core::g_lfnn_min_depth = std::clamp(min_depth, 1, 32);
}

EXPORT int get_lfnn_min_depth() {
    return core::g_lfnn_min_depth;
}

EXPORT void set_bipolar_wiring_mask(int mask) {
    core::g_bipolar_wiring_mask = std::clamp(mask, 0, 15);
}

static bool load_tlfn_v6_file(const char* path, TinyLFNNModel& dst) {
    if (!path) return false;
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) return false;

    char magic[4];
    f.read(magic, 4);
    if (!f || std::memcmp(magic, "TLFN", 4) != 0) return false;

    uint32_t ver = 0, in_d = 0, ch_d = 0, n_blk = 0, head_d = 0, games = 0;
    float c0 = 10.0f;
    uint64_t ts = 0;
    char reserved[24]{};

    f.read(reinterpret_cast<char*>(&ver), 4);
    f.read(reinterpret_cast<char*>(&in_d), 4);
    f.read(reinterpret_cast<char*>(&ch_d), 4);
    f.read(reinterpret_cast<char*>(&n_blk), 4);
    f.read(reinterpret_cast<char*>(&head_d), 4);
    f.read(reinterpret_cast<char*>(&c0), 4);
    f.read(reinterpret_cast<char*>(&games), 4);
    f.read(reinterpret_cast<char*>(&ts), 8);
    f.read(reserved, 24);
    if (!f || ver != 6) return false;

    uint32_t se_dim = 0;
    std::memcpy(&se_dim, reserved, sizeof(uint32_t));
    if (in_d != 24 || ch_d == 0 || ch_d > 64 || n_blk == 0 || n_blk > 16 || head_d != 16 || se_dim > 64) {
        return false;
    }

    const int C = static_cast<int>(ch_d);
    const int D = static_cast<int>(head_d);
    const int S = static_cast<int>(se_dim);
    auto net = std::make_unique<LFNNModel::LFNNv3Storage>();
    net->in_ch = static_cast<int>(in_d);
    net->channels = C;
    net->num_blocks = static_cast<int>(n_blk);
    net->head_dim = D;
    net->se_dim = S;
    net->inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(D));

    std::vector<float> tmp(static_cast<size_t>(C) * in_d * 9);
    f.read(reinterpret_cast<char*>(tmp.data()), static_cast<std::streamsize>(tmp.size() * sizeof(float)));
    lfnn_v3_transpose_conv3x3(tmp, C, net->in_ch, net->w_stem_nhwc);

    net->b_stem.resize(C);
    f.read(reinterpret_cast<char*>(net->b_stem.data()), static_cast<std::streamsize>(C * sizeof(float)));

    net->blocks.resize(net->num_blocks);
    for (int b = 0; b < net->num_blocks; ++b) {
        auto& blk = net->blocks[b];
        tmp.resize(static_cast<size_t>(C) * C * 9);
        f.read(reinterpret_cast<char*>(tmp.data()), static_cast<std::streamsize>(tmp.size() * sizeof(float)));
        lfnn_v3_transpose_conv3x3(tmp, C, C, blk.w1_nhwc);

        blk.b1.resize(C);
        f.read(reinterpret_cast<char*>(blk.b1.data()), static_cast<std::streamsize>(C * sizeof(float)));

        f.read(reinterpret_cast<char*>(tmp.data()), static_cast<std::streamsize>(tmp.size() * sizeof(float)));
        lfnn_v3_transpose_conv3x3(tmp, C, C, blk.w2_nhwc);

        blk.b2.resize(C);
        f.read(reinterpret_cast<char*>(blk.b2.data()), static_cast<std::streamsize>(C * sizeof(float)));

        if (S > 0) {
            blk.w_se1.resize(static_cast<size_t>(S) * C);
            blk.b_se1.resize(S);
            blk.w_se2.resize(static_cast<size_t>(C) * S);
            blk.b_se2.resize(C);
            f.read(reinterpret_cast<char*>(blk.w_se1.data()), static_cast<std::streamsize>(blk.w_se1.size() * sizeof(float)));
            f.read(reinterpret_cast<char*>(blk.b_se1.data()), static_cast<std::streamsize>(blk.b_se1.size() * sizeof(float)));
            f.read(reinterpret_cast<char*>(blk.w_se2.data()), static_cast<std::streamsize>(blk.w_se2.size() * sizeof(float)));
            f.read(reinterpret_cast<char*>(blk.b_se2.data()), static_cast<std::streamsize>(blk.b_se2.size() * sizeof(float)));
        }
    }

    tmp.resize(static_cast<size_t>(D) * C);
    f.read(reinterpret_cast<char*>(tmp.data()), static_cast<std::streamsize>(tmp.size() * sizeof(float)));
    lfnn_v3_transpose_conv1x1(tmp, D, C, net->w_q_nhwc);
    net->b_q.resize(D);
    f.read(reinterpret_cast<char*>(net->b_q.data()), static_cast<std::streamsize>(D * sizeof(float)));

    f.read(reinterpret_cast<char*>(tmp.data()), static_cast<std::streamsize>(tmp.size() * sizeof(float)));
    lfnn_v3_transpose_conv1x1(tmp, D, C, net->w_k_nhwc);
    net->b_k.resize(D);
    f.read(reinterpret_cast<char*>(net->b_k.data()), static_cast<std::streamsize>(D * sizeof(float)));

    f.read(reinterpret_cast<char*>(net->b_move), static_cast<std::streamsize>(4096 * sizeof(float)));
    if (!f) return false;

    auto fast = std::make_unique<TinyFastStorage>();
    tiny_build_fast_storage(*net, *fast);
    dst.net = std::move(net);
    dst.fast = std::move(fast);
    dst.version = ver;
    dst.games = games;
    dst.c_0 = c0;
    dst.loaded = true;
    return true;
}

static int tiny_score_4096(
    const TinyLFNNModel& model,
    const int board[64], int is_white_turn, int castling_rights,
    float out_logits[4096]) {
    if (!board || !out_logits || !model.loaded || !model.net) return 0;
    alignas(64) float q_buf[64 * 16];
    alignas(64) float k_buf[64 * 16];
    if (!tiny_fast_compute_qk(model, board, is_white_turn, castling_rights, q_buf, k_buf)) return 0;

    const auto& net = *model.net;
    const int D = net.head_dim;
    const int move_mask = (is_white_turn == 0) ? core::LFNN_FLIP_MOVE_MASK : 0;
    for (int from = 0; from < 64; ++from) {
        const float* qrow = q_buf + from * D;
        for (int to = 0; to < 64; ++to) {
            const int stm_idx = (from << 6) | to;
            const int out_idx = stm_idx ^ move_mask;
            out_logits[out_idx] = lfnn_v3_dot(qrow, k_buf + to * D, D) * net.inv_sqrt_d + net.b_move[stm_idx];
        }
    }
    return 1;
}

EXPORT int load_tiny_lfnn_model(const char* path) {
    if (!load_tlfn_v6_file(path, g_tiny_lfnn)) return 0;
    g_tiny_lfnn_epoch.fetch_add(1, std::memory_order_relaxed);
    return 1;
}

EXPORT int is_tiny_lfnn_loaded() {
    return core::tiny_lfnn_is_loaded() ? 1 : 0;
}

EXPORT void set_tiny_lfnn_enabled(int enabled) {
    core::g_use_tiny_ply1 = (enabled != 0);
}

EXPORT int get_tiny_lfnn_enabled() {
    return core::g_use_tiny_ply1 ? 1 : 0;
}

EXPORT void set_tiny_lfnn_scale(int scale_pct) {
    core::g_tiny_lfnn_scale_pct = std::clamp(scale_pct, 0, 400);
}

EXPORT int get_tiny_lfnn_scale() {
    return core::g_tiny_lfnn_scale_pct;
}

EXPORT void set_tiny_lfnn_lmr_scale(int scale) {
    core::g_tiny_lfnn_lmr_scale = std::clamp(scale, 0, 1536);
}

EXPORT int get_tiny_lfnn_lmr_scale() {
    return core::g_tiny_lfnn_lmr_scale;
}

EXPORT int compute_tiny_lfnn_qk(
    const int board[64], int is_white_turn, int castling_rights,
    float* out_q, float* out_k) {
    if (!board || !out_q || !out_k || !core::tiny_lfnn_is_loaded()) return 0;
    return tiny_lfnn_compute_qk(board, is_white_turn, castling_rights, out_q, out_k) ? 1 : 0;
}

EXPORT int compute_tiny_lfnn_policy(
    const int board[64], int is_white_turn, int castling_rights,
    float out_logits[4096]) {
    return tiny_score_4096(g_tiny_lfnn, board, is_white_turn, castling_rights, out_logits);
}

EXPORT int load_root_rescue_model(const char* path) {
    return load_tlfn_v6_file(path, g_rescue_lfnn) ? 1 : 0;
}

EXPORT int is_root_rescue_loaded() {
    return (g_rescue_lfnn.loaded && g_rescue_lfnn.net != nullptr) ? 1 : 0;
}

EXPORT void set_root_rescue_enabled(int enabled) {
    core::g_use_root_rescue = (enabled != 0);
}

EXPORT int get_root_rescue_enabled() {
    return core::g_use_root_rescue ? 1 : 0;
}

EXPORT void set_root_rescue_scale(int scale_pct) {
    core::g_root_rescue_scale_pct = std::clamp(scale_pct, 0, 400);
}

EXPORT int get_root_rescue_scale() {
    return core::g_root_rescue_scale_pct;
}

EXPORT void set_root_history_seed(int enabled) {
    core::g_use_root_history_seed = (enabled != 0);
}

EXPORT int get_root_history_seed() {
    return core::g_use_root_history_seed ? 1 : 0;
}

EXPORT void set_root_heatmap(int enabled) {
    core::g_use_root_heatmap = (enabled != 0);
}

EXPORT int get_root_heatmap() {
    return core::g_use_root_heatmap ? 1 : 0;
}

EXPORT void set_root_from_heatmap(int enabled) {
    core::g_use_root_from_heatmap = (enabled != 0);
}

EXPORT int get_root_from_heatmap() {
    return core::g_use_root_from_heatmap ? 1 : 0;
}

EXPORT void set_root_lmr_tail(int enabled) {
    core::g_use_root_lmr_tail = (enabled != 0);
}

EXPORT int get_root_lmr_tail() {
    return core::g_use_root_lmr_tail ? 1 : 0;
}

EXPORT int load_future_heads_model(const char* path) {
    if (!path || !*path) return 0;
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) return 0;
    char magic[4];
    f.read(magic, 4);
    if (!f || std::memcmp(magic, "FHNN", 4) != 0) return 0;
    uint32_t ver = 0, C = 0, num_blocks = 0, se_dim = 0, out_ch = 0;
    f.read(reinterpret_cast<char*>(&ver), 4);
    f.read(reinterpret_cast<char*>(&C), 4);
    f.read(reinterpret_cast<char*>(&num_blocks), 4);
    f.read(reinterpret_cast<char*>(&se_dim), 4);
    f.read(reinterpret_cast<char*>(&out_ch), 4);
    if (!f || (ver != 1 && ver != 2) || C < 8 || C > 128 || (C % 8) != 0 || num_blocks < 1 || num_blocks > 8 || se_dim > 64 || out_ch != 4) {
        return 0;
    }
    FutureHeadsStorage next;
    next.channels = static_cast<int>(C);
    next.num_blocks = static_cast<int>(num_blocks);
    next.se_dim = static_cast<int>(se_dim);
    next.out_ch = static_cast<int>(out_ch);
    next.blocks.resize(next.num_blocks);

    std::vector<float> tmp_w(static_cast<size_t>(C) * C * 9);
    for (int b = 0; b < next.num_blocks; ++b) {
        auto& blk = next.blocks[b];
        blk.b1.resize(C);
        blk.b2.resize(C);
        f.read(reinterpret_cast<char*>(tmp_w.data()), tmp_w.size() * sizeof(float));
        f.read(reinterpret_cast<char*>(blk.b1.data()), blk.b1.size() * sizeof(float));
        if (!f) return 0;
        lfnn_v3_transpose_conv3x3(tmp_w, static_cast<int>(C), static_cast<int>(C), blk.w1_nhwc);
        lfnn_build_winograd_weights(blk.w1_nhwc.data(), static_cast<int>(C), blk.u1_wino);

        f.read(reinterpret_cast<char*>(tmp_w.data()), tmp_w.size() * sizeof(float));
        f.read(reinterpret_cast<char*>(blk.b2.data()), blk.b2.size() * sizeof(float));
        if (!f) return 0;
        lfnn_v3_transpose_conv3x3(tmp_w, static_cast<int>(C), static_cast<int>(C), blk.w2_nhwc);
        lfnn_build_winograd_weights(blk.w2_nhwc.data(), static_cast<int>(C), blk.u2_wino);

        if (se_dim > 0) {
            blk.w_se1.resize(static_cast<size_t>(se_dim) * C);
            blk.b_se1.resize(se_dim);
            blk.w_se2.resize(static_cast<size_t>(C) * se_dim);
            blk.b_se2.resize(C);
            f.read(reinterpret_cast<char*>(blk.w_se1.data()), blk.w_se1.size() * sizeof(float));
            f.read(reinterpret_cast<char*>(blk.b_se1.data()), blk.b_se1.size() * sizeof(float));
            f.read(reinterpret_cast<char*>(blk.w_se2.data()), blk.w_se2.size() * sizeof(float));
            f.read(reinterpret_cast<char*>(blk.b_se2.data()), blk.b_se2.size() * sizeof(float));
            if (!f) return 0;
        }
    }
    tmp_w.resize(static_cast<size_t>(4) * C);
    f.read(reinterpret_cast<char*>(tmp_w.data()), tmp_w.size() * sizeof(float));
    f.read(reinterpret_cast<char*>(next.b_head), sizeof(next.b_head));
    if (!f) return 0;
    lfnn_v3_transpose_conv1x1(tmp_w, 4, static_cast<int>(C), next.w_head_nhwc);
    if (ver == 2) {
        uint32_t ml_h = 0;
        f.read(reinterpret_cast<char*>(&ml_h), 4);
        if (!f || ml_h < 1 || ml_h > 64) return 0;
        next.ml_hidden = static_cast<int>(ml_h);
        next.ml_w1.resize(static_cast<size_t>(ml_h) * C);
        next.ml_b1.resize(ml_h);
        next.ml_w2.resize(ml_h);
        f.read(reinterpret_cast<char*>(next.ml_w1.data()), next.ml_w1.size() * sizeof(float));
        f.read(reinterpret_cast<char*>(next.ml_b1.data()), next.ml_b1.size() * sizeof(float));
        f.read(reinterpret_cast<char*>(next.ml_w2.data()), next.ml_w2.size() * sizeof(float));
        f.read(reinterpret_cast<char*>(&next.ml_b2), sizeof(float));
        if (!f) return 0;
        next.has_moves_left = true;
    }
    next.loaded = true;
    g_future_heads = std::move(next);
    return 1;
}

EXPORT int is_future_heads_loaded() {
    return g_future_heads.loaded ? 1 : 0;
}

EXPORT void set_root_future_heads(int enabled) {
    core::g_use_root_future_heads = (enabled != 0);
}

EXPORT int get_root_future_heads() {
    return core::g_use_root_future_heads ? 1 : 0;
}

EXPORT void set_root_opp_heads(int enabled) {
    core::g_use_root_opp_heads = (enabled != 0);
}

EXPORT int get_root_opp_heads() {
    return core::g_use_root_opp_heads ? 1 : 0;
}

EXPORT int debug_compute_future_probs(const int board[64], int is_white_turn, int castling_rights, float out_probs256[256]) {
    if (!g_lfnn.loaded || g_lfnn.version != 5 || !g_lfnn.w5 || !g_future_heads.loaded) return 0;
    alignas(64) float q1[64 * 128], k1[64 * 128], q2[64 * 128], k2[64 * 128], trunk[64 * 128];
    float alpha = 0.5f;
    if (!lfnn_v5_compute_bipolar(board, is_white_turn, castling_rights, q1, k1, q2, k2, alpha, trunk)) return 0;
    return core::compute_future_marginals_from_trunk(trunk, g_lfnn.w5->channels, out_probs256) ? 1 : 0;
}

EXPORT void set_smart_tm(int enabled) {
    core::g_use_smart_tm = (enabled != 0);
}

EXPORT int get_smart_tm() {
    return core::g_use_smart_tm ? 1 : 0;
}

EXPORT void set_moves_left(int enabled) {
    core::g_use_moves_left = (enabled != 0);
}

EXPORT int get_moves_left() {
    return core::g_use_moves_left ? 1 : 0;
}

EXPORT int is_moves_left_loaded() {
    return (g_future_heads.loaded && g_future_heads.has_moves_left) ? 1 : 0;
}

EXPORT int init_v5_for_external(const char* lfnn_path, const char* fhnn_path, int enable_opp_m1) {
    if (!lfnn_path || !*lfnn_path) return 0;
    if (!load_lfnn_model(lfnn_path)) return 0;
    if (fhnn_path && *fhnn_path) {
        (void)load_future_heads_model(fhnn_path);
    }
    core::g_use_root_lmr_tail = false;
    core::g_use_moves_left = false;
    core::g_use_root_future_heads = false;
    core::g_use_root_heatmap = true;
    core::g_use_root_from_heatmap = true;
    core::g_use_root_opp_heads = (enable_opp_m1 != 0) && g_future_heads.loaded;
    return (g_lfnn.loaded && g_lfnn.version == 5) ? 1 : 0;
}

EXPORT int eval_v5_root_bundle(
    const int board[64], int white, int rights, int ep, int scale_pct,
    float out_policy4096[4096],
    int out_dest64[64], int out_from64[64],
    int out_opp_from64[64], int out_opp_to64[64],
    float out_scalars[4], int out_flags[4]) {
    if (!g_lfnn.loaded) return 0;
    core::g_lfnn_scale_pct = scale_pct;
    core::g_use_root_lmr_tail = false;
    core::g_use_moves_left = false;
    core::compute_lfnn_root_fast(board, white != 0, rights, ep);
    if (!core::g_use_root_neural_policy) return 0;
    std::memcpy(out_policy4096, core::g_root_neural_policy, sizeof(float) * 4096);
    std::memcpy(out_dest64, core::g_root_dest_bonus, sizeof(int) * 64);
    std::memcpy(out_from64, core::g_root_from_bonus, sizeof(int) * 64);
    std::memcpy(out_opp_from64, core::g_root_opp_from_bonus, sizeof(int) * 64);
    std::memcpy(out_opp_to64, core::g_root_opp_to_bonus, sizeof(int) * 64);
    out_scalars[0] = core::g_root_bipolar_alpha;
    out_scalars[1] = core::g_root_top1_prob;
    out_scalars[2] = core::g_root_top1_gap;
    out_scalars[3] = core::g_root_opp_max_prob;
    out_flags[0] = core::g_root_bipolar_active ? 1 : 0;
    out_flags[1] = core::g_root_bipolar_tension ? 1 : 0;
    out_flags[2] = core::g_root_top1_idx;
    out_flags[3] = core::g_root_opp_valid ? 1 : 0;
    return 1;
}

EXPORT int compute_root_rescue_policy(
    const int board[64], int is_white_turn, int castling_rights,
    float out_logits[4096]) {
    return tiny_score_4096(g_rescue_lfnn, board, is_white_turn, castling_rights, out_logits);
}

EXPORT int load_policy_nnue_model(const char* path) {
    return pure_nnue::load_unified_policy_binary(path) ? 1 : 0;
}

EXPORT int is_policy_nnue_loaded() {
    return core::policy_nnue_is_loaded() ? 1 : 0;
}

EXPORT void set_policy_nnue_enabled(int enabled) {
    core::g_use_policy_nnue = (enabled != 0);
}

EXPORT int get_policy_nnue_enabled() {
    return core::g_use_policy_nnue ? 1 : 0;
}

EXPORT void set_policy_nnue_scale(int scale_pct) {
    core::g_policy_nnue_scale_pct = std::clamp(scale_pct, 0, 400);
}

EXPORT int get_policy_nnue_scale() {
    return core::g_policy_nnue_scale_pct;
}

EXPORT void set_policy_nnue_lmr_scale(int scale) {
    core::g_policy_nnue_lmr_scale = std::clamp(scale, 0, 1536);
}

EXPORT int get_policy_nnue_lmr_scale() {
    return core::g_policy_nnue_lmr_scale;
}

EXPORT int load_handoff_model(const char* path) {
    if (!path) return 0;
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) return 0;

    char magic[8];
    f.read(magic, 8);
    if (!f || std::memcmp(magic, "HSNN0001", 8) != 0) return 0;

    uint32_t hdr[6]{};
    f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if (!f) return 0;
    const uint32_t ver = hdr[0], c_big = hdr[1], f_dim = hdr[2], h_pw = hdr[3], head_d = hdr[4], traj_cnt = hdr[5];
    if (ver != 1 || f_dim != 32 || h_pw != 48 || head_d != 16 || c_big < 32 || c_big > 128 || (c_big % 32) != 0) {
        return 0;
    }

    auto read_f32 = [&](float* dst, size_t n) -> bool {
        f.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(n * sizeof(float)));
        return static_cast<bool>(f);
    };
    auto read_dw_k_ch = [&](float* dst_k_ch, int ch) -> bool {
        std::vector<float> tmp(static_cast<size_t>(ch) * 9);
        if (!read_f32(tmp.data(), tmp.size())) return false;
        for (int c = 0; c < ch; ++c) {
            for (int k = 0; k < 9; ++k) {
                dst_k_ch[k * ch + c] = tmp[c * 9 + k];
            }
        }
        return true;
    };

    HandoffSmallNetStorage tmp_h;
    tmp_h.c_big = static_cast<int>(c_big);
    tmp_h.traj_count = traj_cnt;
    tmp_h.inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_d));

    std::vector<float> tmp_w(static_cast<size_t>(32) * c_big);
    if (!read_f32(tmp_w.data(), tmp_w.size())) return 0;
    if (!read_f32(tmp_h.b_root_proj, 32)) return 0;
    lfnn_v3_transpose_conv1x1(tmp_w, 32, static_cast<int>(c_big), tmp_h.w_root_proj_nhwc);

    if (!read_f32(tmp_h.piece_emb, 13 * 32)) return 0;
    if (!read_f32(tmp_h.from_emb, 6 * 32)) return 0;
    if (!read_f32(tmp_h.to_emb, 6 * 32)) return 0;
    if (!read_f32(tmp_h.turn_emb, 2 * 32)) return 0;

    if (!read_dw_k_ch(&tmp_h.dw1_w[0][0], 32)) return 0;
    if (!read_f32(tmp_h.dw1_b, 32)) return 0;

    std::vector<float> tmp_pw1(48 * 32);
    if (!read_f32(tmp_pw1.data(), tmp_pw1.size())) return 0;
    if (!read_f32(tmp_h.pw1_b, 48)) return 0;
    std::vector<float> nhwc_pw1;
    lfnn_v3_transpose_conv1x1(tmp_pw1, 48, 32, nhwc_pw1);
    std::memcpy(tmp_h.pw1_w, nhwc_pw1.data(), sizeof(tmp_h.pw1_w));

    if (!read_dw_k_ch(&tmp_h.dw2_w[0][0], 48)) return 0;
    if (!read_f32(tmp_h.dw2_b, 48)) return 0;

    std::vector<float> tmp_pw2(32 * 48);
    if (!read_f32(tmp_pw2.data(), tmp_pw2.size())) return 0;
    if (!read_f32(tmp_h.pw2_b, 32)) return 0;
    std::vector<float> nhwc_pw2;
    lfnn_v3_transpose_conv1x1(tmp_pw2, 32, 48, nhwc_pw2);
    std::memcpy(tmp_h.pw2_w, nhwc_pw2.data(), sizeof(tmp_h.pw2_w));

    auto read_qk = [&](float* q_dst, float* qb, float* k_dst, float* kb, float* b_mv) -> bool {
        std::vector<float> tq(16 * 32), nhwc;
        if (!read_f32(tq.data(), tq.size()) || !read_f32(qb, 16)) return false;
        lfnn_v3_transpose_conv1x1(tq, 16, 32, nhwc);
        std::memcpy(q_dst, nhwc.data(), sizeof(float) * 32 * 16);
        if (!read_f32(tq.data(), tq.size()) || !read_f32(kb, 16)) return false;
        lfnn_v3_transpose_conv1x1(tq, 16, 32, nhwc);
        std::memcpy(k_dst, nhwc.data(), sizeof(float) * 32 * 16);
        if (!read_f32(b_mv, 4096)) return false;
        return true;
    };
    if (!read_qk(tmp_h.q_opp_w, tmp_h.q_opp_b, tmp_h.k_opp_w, tmp_h.k_opp_b, tmp_h.b_opp)) return 0;
    if (!read_qk(tmp_h.q_self_w, tmp_h.q_self_b, tmp_h.k_self_w, tmp_h.k_self_b, tmp_h.b_self)) return 0;

    tmp_h.loaded = true;
    g_handoff = std::move(tmp_h);
    return 1;
}

EXPORT int is_handoff_loaded() { return g_handoff.loaded ? 1 : 0; }
EXPORT void set_handoff_enabled(int enabled) { core::g_use_handoff_net = (enabled != 0); }
EXPORT int get_handoff_enabled() { return core::g_use_handoff_net ? 1 : 0; }
EXPORT void set_handoff_max_ply(int max_ply) { core::g_handoff_max_ply = std::clamp(max_ply, 0, core::MAX_HANDOFF_PLY); }
EXPORT int get_handoff_max_ply() { return core::g_handoff_max_ply; }
EXPORT void set_handoff_scale(int scale_pct) { core::g_handoff_scale_pct = std::clamp(scale_pct, 0, 400); }
EXPORT int get_handoff_scale() { return core::g_handoff_scale_pct; }
EXPORT void set_handoff_lmr_scale(int scale) { core::g_handoff_lmr_scale = std::clamp(scale, 0, 1536); }
EXPORT int get_handoff_lmr_scale() { return core::g_handoff_lmr_scale; }

EXPORT int handoff_eval_root_and_step(
    const int root_board[64], int root_white, int root_rights,
    const int8_t* step_changes_flat, const int8_t* from_r, const int8_t* to_r, const int8_t* moved_pt,
    int num_steps, float* out_logits_4096) {
    if (!root_board || !out_logits_4096 || !g_handoff.loaded || !g_lfnn.loaded || g_lfnn.version != 5 || !g_lfnn.w5) return 0;
    if (num_steps < 1 || num_steps > 3 || !step_changes_flat || !from_r || !to_r || !moved_pt) return 0;
    alignas(64) float q1[64 * 128], k1[64 * 128], q2[64 * 128], k2[64 * 128], trunk[64 * 128];
    float alpha = 0.5f;
    if (!lfnn_v5_compute_bipolar(root_board, root_white, root_rights, q1, k1, q2, k2, alpha, trunk)) return 0;
    alignas(64) float s_cur[64 * 32], s_next[64 * 32];
    if (!core::handoff_encode_root_from_trunk(trunk, g_lfnn.w5->channels, s_cur)) return 0;

    int is_root_turn = 0;
    for (int st_i = 0; st_i < num_steps; ++st_i) {
        is_root_turn = ((st_i + 1) & 1) == 0 ? 1 : 0;
        core::HandoffPlyStep st;
        std::memcpy(st.changes, step_changes_flat + st_i * 12, 12);
        st.from_r = from_r[st_i];
        st.to_r = to_r[st_i];
        st.moved_pt = moved_pt[st_i];
        st.valid = true;
        if (!core::handoff_step_state(s_cur, st, is_root_turn, s_next)) return 0;
        std::memcpy(s_cur, s_next, sizeof(s_cur));
    }

    alignas(64) float q[64 * 16], k[64 * 16];
    if (!core::handoff_compute_qk(s_cur, is_root_turn, q, k)) return 0;
    const float* b_mv = (is_root_turn == 0) ? g_handoff.b_opp : g_handoff.b_self;
    for (int r_idx = 0; r_idx < 4096; ++r_idx) {
        const int fr = (r_idx >> 6) & 63;
        const int tr = r_idx & 63;
        out_logits_4096[r_idx] = core::handoff_dot16(q + fr * 16, k + tr * 16) * g_handoff.inv_sqrt_d + b_mv[r_idx];
    }
    return 1;
}

EXPORT int compute_policy_nnue_full(
    const int board[64], int is_white_turn, int castling_rights,
    float out_logits[4096]) {
    if (!board || !out_logits || !core::policy_nnue_is_loaded()) return 0;
    const auto& up = pure_nnue::unified_policy();
    core::TeslaPosition pos(board);
    pos.ensure_small_nnue();

    alignas(64) float q_buf[pure_nnue::UPOL_QK_OUT];
    alignas(64) float k_buf[pure_nnue::UPOL_QK_OUT];
    const bool white = (is_white_turn != 0);
    pos.current_small_acc().eval_unified_policy_qk(white, castling_rights, up, q_buf, k_buf);

    const int move_mask = white ? 0 : core::LFNN_FLIP_MOVE_MASK;
    for (int stm_idx = 0; stm_idx < 4096; ++stm_idx) {
        out_logits[stm_idx ^ move_mask] = pure_nnue::score_unified_policy_move(stm_idx, q_buf, k_buf, up);
    }
    return 1;
}

EXPORT int verify_policy_nnue_incremental(const int init_board[64], int init_white, int init_rights, int init_ep,
                                          int* out_max_acc_diff, int* out_tested_nodes) {
    if (!init_board || !pure_nnue::small_runtime().loaded) return 0;
    int board[64];
    std::memcpy(board, init_board, sizeof(board));
    core::TeslaPosition inc_pos(board);
    int max_diff = 0;
    int tested = 0;

    auto walk = [&](auto& self, int depth, bool white, int rights, int ep, int max_branch) -> void {
        const core::KingRayInfo rays = core::king_ray_info(board, white, inc_pos.king_sq[white ? 0 : 1], inc_pos);
        core::Move moves[core::MAX_MOVES];
        const int n = core::generate_legal_moves_with_rays(
            board, white, moves, inc_pos.king_sq[white ? 0 : 1], rights, ep, rays, inc_pos);
        if (n <= 0) return;
        const int lim = std::min(n, max_branch);
        for (int i = 0; i < lim; ++i) {
            const core::Move& m = moves[(i * 7 + depth) % n];
            int cap = 0, moved = 0;
            core::make_move(board, m, white, 0ULL, cap, moved);
            const int moved_type = std::abs(moved);
            const int nr = core::updated_castling_rights(rights, m, moved_type, white);
            const int ne = core::updated_ep_square(ep, m, moved_type);
            {
                core::TeslaMoveGuard guard(inc_pos, m, moved, cap, true);
                inc_pos.ensure_small_nnue();
                core::TeslaPosition fresh_pos(board);
                fresh_pos.ensure_small_nnue();
                const auto& a_inc = inc_pos.current_small_acc();
                const auto& a_ref = fresh_pos.current_small_acc();
                for (int pov = 0; pov < 2; ++pov) {
                    for (int k = 0; k < pure_nnue::LEGACY_HIDDEN; ++k) {
                        const int d = std::abs(int(a_inc.vals[pov][k]) - int(a_ref.vals[pov][k]));
                        if (d > max_diff) max_diff = d;
                    }
                }
                ++tested;
                if (depth > 1) self(self, depth - 1, !white, nr, ne, std::max(3, max_branch - 2));
            }
            core::unmake_move(board, m, cap, moved);
        }
    };
    walk(walk, 3, init_white != 0, init_rights, init_ep, 8);
    if (out_max_acc_diff) *out_max_acc_diff = max_diff;
    if (out_tested_nodes) *out_tested_nodes = tested;
    return 1;
}

// =============================== Search Controls ==============================
EXPORT int alpha_beta(int board[64], int depth, int alpha, int beta, int is_white_turn) {
    bool white = is_white_turn != 0;
    KingSq king_sq{ {core::find_king(board, true), core::find_king(board, false)} };
    uint64_t hash = core::compute_hash(board, white);
    core::TeslaPosition eval_state(board);
    g_nodes = 0; g_search_calls = g_qnodes = g_eval_calls = g_tt_eval_hits = 0;
    g_stop = false; g_time_limit_ms = -1; g_node_limit = -1;
    reset_search_diagnostics();
    g_rfs_iteration = std::max(1, depth);
    int score = negamax(board, depth, alpha, beta, 0, white, hash, 0, king_sq, core::NO_MOVE, true, 0, core::EP_DISABLED, eval_state, tesla_search_scratch);
    g_last_completed_depth = std::max(0, depth);
    g_last_root_score = score;
    return score;
}

EXPORT int get_best_move_cpp(int board[64], int depth, int is_white_turn,
                              int* out_from, int* out_to, int* out_promo) {
    bool white = is_white_turn != 0;
    core::Move best; int score;
    search_root(board, std::max(1, depth), white, -1, -1, 0, core::EP_DISABLED, 0, best, score);
    if (core::is_null(best)) return 0;
    *out_from = best.from; *out_to = best.to; *out_promo = best.promo;
    return 1;
}

EXPORT int get_best_move_timed(int board[64], int max_depth, int time_limit_ms, int is_white_turn,
                                int* out_from, int* out_to, int* out_promo) {
    bool white = is_white_turn != 0;
    core::Move best; int score;
    search_root(board, std::max(1, max_depth), white, time_limit_ms, -1, 0, core::EP_DISABLED, 0, best, score);
    if (core::is_null(best)) return 0;
    *out_from = best.from; *out_to = best.to; *out_promo = best.promo;
    return 1;
}

EXPORT int get_best_move_nodes(int board[64], int max_depth, long long node_limit, int is_white_turn,
                                int* out_from, int* out_to, int* out_promo) {
    bool white = is_white_turn != 0;
    core::Move best; int score;
    search_root(board, std::max(1, max_depth), white, -1, node_limit, 0, core::EP_DISABLED, 0, best, score);
    if (core::is_null(best)) return 0;
    *out_from = best.from; *out_to = best.to; *out_promo = best.promo;
    return 1;
}

EXPORT int get_best_move_timed_full(int board[64], int castling_rights, int ep_square, int halfmove_clock,
                                     int max_depth, int time_limit_ms, int is_white_turn,
                                     int* out_from, int* out_to, int* out_promo) {
    bool white = is_white_turn != 0;
    core::Move best; int score;
    search_root(board, std::max(1, max_depth), white, time_limit_ms, -1,
                castling_rights, ep_square, halfmove_clock, best, score);
    if (core::is_null(best)) return 0;
    *out_from = best.from; *out_to = best.to; *out_promo = best.promo;
    return 1;
}

EXPORT int get_best_move_nodes_full(int board[64], int castling_rights, int ep_square, int halfmove_clock,
                                     int max_depth, long long node_limit, int is_white_turn,
                                     int* out_from, int* out_to, int* out_promo) {
    bool white = is_white_turn != 0;
    core::Move best; int score;
    search_root(board, std::max(1, max_depth), white, -1, node_limit,
                castling_rights, ep_square, halfmove_clock, best, score);
    if (core::is_null(best)) return 0;
    *out_from = best.from; *out_to = best.to; *out_promo = best.promo;
    return 1;
}

EXPORT int get_best_move_varied_timed_full(int board[64], int castling, int ep, int halfmove,
    int depth, int time_ms, int white, int game_ply, unsigned long long seed, int margin,
    int* from, int* to, int* promo) {
    core::Move best; int score;
    search_root_varied(board, std::max(1, depth), white != 0, time_ms, -1, castling, ep, halfmove,
                       game_ply, seed, margin, best, score);
    if (core::is_null(best)) return 0;
    *from = best.from; *to = best.to; *promo = best.promo;
    return 1;
}

EXPORT int get_best_move_varied_nodes_full(int board[64], int castling, int ep, int halfmove,
    int depth, long long nodes, int white, int game_ply, unsigned long long seed, int margin,
    int* from, int* to, int* promo) {
    core::Move best; int score;
    search_root_varied(board, std::max(1, depth), white != 0, -1, nodes, castling, ep, halfmove,
                       game_ply, seed, margin, best, score);
    if (core::is_null(best)) return 0;
    *from = best.from; *to = best.to; *promo = best.promo;
    return 1;
}

EXPORT int evaluate_position(int board[64], int is_white_turn) {
    return core::evaluate_position(board, is_white_turn != 0);
}

EXPORT int is_in_check(int board[64], int is_white_turn) {
    bool white = is_white_turn != 0;
    int ksq = core::find_king(board, white);
    if (ksq < 0) return 0;
    return core::in_check(board, white, ksq) ? 1 : 0;
}

EXPORT void clear_history() {
    engine_clear_history();
}

EXPORT void clear_game_history_only() {
    engine_clear_game_history_only();
}

EXPORT void push_board_history(const int board[64]) {
    engine_push_board_history(board);
}

EXPORT long long classify_quiet_batch(const int8_t* boards, const uint8_t* white, long long count, uint8_t* out) {
    long long loud = 0;
    for (long long i = 0; i < count; ++i) {
        int board[64]; int kings = 0;
        for (int sq = 0; sq < 64; ++sq) {
            board[sq] = boards[i * 64 + sq];
            if (board[sq] < -6 || board[sq] > 6) return -1;
            if (std::abs(board[sq]) == core::KING) ++kings;
        }
        if (kings != 2) return -1;
        const bool side = white[i] != 0;
        const int king = core::find_king(board, side);
        bool flag = core::in_check(board, side, king);
        if (!flag) {
            core::Move moves[core::MAX_MOVES];
            const int n = core::generate_legal_moves(board, side, moves, king);
            for (int m = 0; m < n && !flag; ++m)
                flag = moves[m].promo != 0 || (moves[m].is_capture && core::static_exchange_eval(board, moves[m], side) > 0);
        }
        out[i] = flag ? 1 : 0; loud += flag;
    }
    return loud;
}

// =============================== Pure NNUE & Eval Cache =======================
EXPORT int load_pure_nnue_model(const char* path) {
    if (!pure_nnue::load_binary(path)) return 0;
    invalidate_evaluator_caches();
    return 1;
}

EXPORT int is_pure_nnue_loaded() {
    return pure_nnue::runtime().loaded ? 1 : 0;
}

EXPORT int get_pure_nnue_steps() {
    return static_cast<int>(pure_nnue::runtime().trained_steps);
}

EXPORT const char* get_pure_nnue_error() {
    return pure_nnue::runtime().error.c_str();
}

EXPORT int load_small_nnue_model(const char* path) {
    if (!pure_nnue::load_small_binary(path)) return 0;
    invalidate_evaluator_caches();
    return 1;
}

EXPORT int is_small_nnue_loaded() {
    return pure_nnue::small_runtime().loaded ? 1 : 0;
}

EXPORT int set_dual_nnue(int enabled) {
    if (enabled < 0 || enabled > 1) return 0;
    if (bool(enabled) != core::g_use_dual_nnue) {
        core::g_use_dual_nnue = bool(enabled);
        invalidate_evaluator_caches();
        clear_tt_table();
        reset_ordering_tables();
    }
    return 1;
}
EXPORT int get_dual_nnue() { return int(core::g_use_dual_nnue); }

EXPORT void set_dual_nnue_threshold(int abs_cp) {
    core::g_dual_nnue_abs_thresh = std::clamp(abs_cp, 50, 2000);
    invalidate_evaluator_caches();
}
EXPORT void set_dual_nnue_margin(int margin_cp) {
    core::g_dual_nnue_win_margin = std::clamp(margin_cp, 20, 1000);
    invalidate_evaluator_caches();
}

EXPORT int set_wave_eval_cache(int value) {
    if (value != 0 && value != 1) return 0;
    core::tesla_eval_cache().enabled = (value != 0);
    invalidate_evaluator_caches();
    return 1;
}
EXPORT long long get_last_wave_cache_hit_count() { return core::tesla_eval_cache().hits; }
EXPORT long long get_last_wave_cache_miss_count() { return core::tesla_eval_cache().misses; }

// =============================== Diagnostics Getters ==========================
EXPORT long long get_last_node_count() { return g_nodes; }
EXPORT long long get_last_search_call_count() { return g_search_calls; }
EXPORT long long get_last_qnode_count() { return g_qnodes; }
EXPORT long long get_last_eval_call_count() { return g_eval_calls; }
EXPORT long long get_last_tt_eval_hit_count() { return g_tt_eval_hits; }
EXPORT long long get_last_flow_prune_count() { return g_flow_prunes; }
EXPORT long long get_last_rfs_reduction_count() { return g_rfs_reductions; }
EXPORT long long get_last_rfs_research_count() { return g_rfs_researches; }
EXPORT int get_last_completed_depth() { return g_last_completed_depth; }
EXPORT int get_last_seldepth() { return g_last_seldepth; }
EXPORT int get_last_root_score() { return g_last_root_score; }
EXPORT int get_tt_hashfull() { return tt_hashfull_permille(); }

EXPORT int get_last_pv(int* out_from, int* out_to, int* out_promo, int max_len) {
    if (!out_from || !out_to || !out_promo || max_len <= 0) return 0;
    const int n = std::min(g_last_pv_len, max_len);
    for (int i = 0; i < n; ++i) {
        out_from[i]  = g_last_pv[i].from;
        out_to[i]    = g_last_pv[i].to;
        out_promo[i] = g_last_pv[i].promo;
    }
    return n;
}

EXPORT int get_last_opening_candidate_count() { return g_last_opening_candidate_count; }
EXPORT int get_last_opening_score_gap() { return g_last_opening_score_gap; }
EXPORT int get_last_search_worker_count() { return g_last_search_workers; }
EXPORT long long get_last_worker_node_count(int index) {
    return index < 0 || index >= g_last_search_workers ? 0 : g_last_search_workers == 1 ? g_nodes : g_last_worker_nodes[index];
}
EXPORT long long get_last_phase_aspiration_widened_count() { return g_phase_aspiration_widened; }
EXPORT long long get_last_phase_aspiration_retry_count() { return g_phase_aspiration_retry; }

// =============================== SPSA Tuning Parameters ========================
EXPORT int get_param_count() { return PARAM_COUNT; }

EXPORT const char* get_param_name(int index) {
    if (index < 0 || index >= PARAM_COUNT) return "";
    return PARAM_NAMES[index];
}

EXPORT void get_params(double* out_values) {
    params_to_array(P, out_values);
}

EXPORT void set_params(const double* values) {
    array_to_params(values, P);
    SC.rebuild(P);
    g_flow_tables.rebuild(P.flow_order_weight, P.flow_order_sigma, P.piece_mult_knight_bishop,
                          P.piece_mult_rook_queen, P.endgame_sigma_scale, P.flow_prune_threshold);
    refresh_rfs_tables();
    clear_tt_table();
    reset_ordering_tables();
}

EXPORT void reset_params_to_default() {
    engine_reset_params_to_default();
}

// =============================== Configuration & Sense Stubs ===================
EXPORT int set_search_threads(int count) {
    if (count < 1 || count > MAX_SMP_THREADS) return 0;
    g_search_threads = count;
    return 1;
}

EXPORT int get_max_search_threads() {
    return MAX_SMP_THREADS;
}

EXPORT int load_opening_book(const char* path) {
    return polyglot::global_book().load(path ? std::string(path) : std::string()) ? 1 : 0;
}

EXPORT void clear_opening_book() {
    polyglot::global_book().clear();
}

EXPORT int get_opening_book_entries() {
    return static_cast<int>(polyglot::global_book().entry_count());
}

EXPORT unsigned long long get_polyglot_hash(const int* board, int white_to_move,
                                            int castling_rights, int ep_square) {
    if (!board) return 0ULL;
    return static_cast<unsigned long long>(
        polyglot::polyglot_hash(board, white_to_move != 0, castling_rights, ep_square)
    );
}

EXPORT int probe_opening_book(const int* board, int white_to_move, int castling_rights,
                              int ep_square, int ply_count, int best_move_only,
                              int max_book_depth, unsigned long long rng_seed,
                              int* out_from, int* out_to, int* out_promo) {
    if (!board || !out_from || !out_to || !out_promo) return 0;
    if (!polyglot::global_book().is_loaded()) return 0;
    int b[64];
    std::memcpy(b, board, sizeof(b));
    core::Board pos(b);
    const int king = pos.king_sq[white_to_move ? 0 : 1];
    if (king < 0) return 0;
    core::Move legals[core::MAX_MOVES];
    const int n_legal = core::generate_legal_moves_fast(
        b, white_to_move != 0, legals, king, castling_rights, ep_square, pos
    );
    core::Move picked = core::NO_MOVE;
    if (!polyglot::global_book().probe_move(
            b, white_to_move != 0, castling_rights, ep_square, ply_count,
            legals, n_legal, best_move_only != 0, max_book_depth,
            static_cast<uint64_t>(rng_seed), picked)) {
        return 0;
    }
    *out_from = picked.from;
    *out_to = picked.to;
    *out_promo = picked.promo;
    return 1;
}
EXPORT int get_search_threads() { return g_search_threads; }

EXPORT void stop_search() {
    request_stop_search();
}

EXPORT void reset_stop_search() {
    reset_stop_search_flag();
}

EXPORT void set_uci_info_callback(TeslaUciInfoFn cb, void* user_data) {
    ::set_uci_info_callback_internal(cb, user_data);
}

EXPORT void set_search_multipv(int multipv) {
    ::set_search_multipv_internal(multipv);
}

EXPORT void clear_search_moves() {
    ::set_searchmoves_filter(nullptr, 0);
}

EXPORT void set_search_moves(const int* from, const int* to, const int* promo, int count) {
    if (!from || !to || count <= 0) {
        ::set_searchmoves_filter(nullptr, 0);
        return;
    }
    std::vector<core::Move> list;
    list.reserve(count);
    for (int i = 0; i < count; ++i) {
        if ((unsigned)from[i] < 64u && (unsigned)to[i] < 64u) {
            list.emplace_back(from[i], to[i], promo ? promo[i] : 0, 0, 0, core::MOVE_NORMAL);
        }
    }
    ::set_searchmoves_filter(list.data(), static_cast<int>(list.size()));
}

EXPORT void set_ponder_mode(int enabled) {
    ::set_ponder_active(enabled != 0);
}

EXPORT void engine_ponderhit(long long budget_ms) {
    ::notify_ponderhit(budget_ms);
}

EXPORT void set_search_time_bounds(long long soft_ms, long long hard_ms) {
    ::set_search_time_bounds_internal(soft_ms, hard_ms);
}

EXPORT void engine_ponderhit_bounds(long long soft_ms, long long hard_ms) {
    ::notify_ponderhit_bounds(soft_ms, hard_ms);
}

EXPORT int set_syzygy_path(const char* path) {
    const auto st = syzygy::manager().init(path ? std::string(path) : std::string());
    return st.max_cardinality;
}

EXPORT void set_syzygy_probe_depth(int depth) {
    ::set_syzygy_probe_depth_internal(depth);
}

EXPORT void set_syzygy_probe_limit(int limit) {
    ::set_syzygy_probe_limit_internal(limit);
}

EXPORT void set_syzygy_50_move_rule(int enabled) {
    ::set_syzygy_50_move_rule_internal(enabled != 0);
}

EXPORT int get_syzygy_max_cardinality() {
    return syzygy::manager().max_cardinality();
}

EXPORT long long get_last_tbhits() {
    return g_last_tbhits.load(std::memory_order_relaxed);
}

EXPORT void clear_tt() {
    clear_tt_table();
}

EXPORT int set_hash_mb(int mb) {
    return set_tt_hash_mb(mb);
}

EXPORT void set_contempt(int cp) {
    set_contempt_internal(cp);
}

EXPORT int get_contempt() {
    return get_contempt_internal();
}

EXPORT void set_eval_optimism(int scale) {
    set_eval_optimism_internal(scale);
}

EXPORT int get_eval_optimism() {
    return get_eval_optimism_internal();
}

EXPORT int get_root_wdl_material() {
    return g_root_material.load(std::memory_order_relaxed);
}


EXPORT int set_phase_aspiration(int enabled) {
    if (enabled < 0 || enabled > 1) return 0;
    if (bool(enabled) != g_phase_aspiration_enabled) {
        g_phase_aspiration_enabled = bool(enabled);
        clear_tt_table();
        reset_ordering_tables();
    }
    return 1;
}
EXPORT int get_phase_aspiration() { return int(g_phase_aspiration_enabled); }

EXPORT int extract_lfnn_v4_features(const int board[64], int is_white_turn, int castling_rights, int* out_feats) {
    if (!board || !out_feats) return -1;
    return lfnn_v4::extract_features_v4(board, is_white_turn != 0, castling_rights, out_feats);
}

EXPORT unsigned long long run_perft(const int* board, int white_to_move, int castling_rights,
                                    int ep_square, int depth, int use_bitboard) {
    int b[64];
    std::memcpy(b, board, sizeof(b));
    return static_cast<unsigned long long>(
        core::perft_root(b, white_to_move != 0, castling_rights, ep_square, depth, use_bitboard != 0)
    );
}

} // extern "C"
