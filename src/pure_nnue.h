#pragma once
// =============================================================================
// pure_nnue.h - Pure Perspective Chess NNUE Evaluator (AVX2 Accelerated)
// Supports ALL 4 formats:
//   - PNNUE001: (10 King Buckets x 768) -> 512 x 2 (SCReLU) -> 8 Output Buckets
//   - PNNUE002: Deep NNUE (16 King Buckets x 768) -> 1024 x 2 (SCReLU, QA=127)
//               -> 256 (int8) -> ResBlock(256->256->256) -> 8 Output Buckets
//   - PNNUE003: HalfKA-16 SmallNet (16 x 768) -> 512 x 2 (SCReLU, QA=181) + PSQT[8] -> 8 Output Buckets
//   - PNNUE004: Deep NNUE Gen-4 (16 x 768) -> 1024 x 2 (SCReLU, QA=127) + PSQT[8]
//               -> 256 (int8) -> ResBlock(256->256->256) -> 8 Output Buckets
//   - PNNUE005: Compact Deep NNUE (16 x 768) -> {1024|1536} x 2 (SCReLU, QA=127) + PSQT[8]
//               -> 8 Output Buckets x (32 -> 32 -> 64 skip -> 1)
// =============================================================================
#include "board.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <immintrin.h>
#include <memory>
#include <pthread.h>
#include <string>
#include <vector>

namespace pure_nnue {

constexpr int LEGACY_INPUT_BUCKETS = 10;
constexpr int MAX_INPUT_BUCKETS = 16;
constexpr int INPUT_BUCKETS = MAX_INPUT_BUCKETS;
constexpr int OUTPUT_BUCKETS = 8;
constexpr int FEATURES_PER_BUCKET = 12 * 64; // 768
constexpr int NUM_FEATURES = MAX_INPUT_BUCKETS * FEATURES_PER_BUCKET; // 12288
constexpr int LEGACY_HIDDEN = 512;
constexpr int DEEP_BASE_HIDDEN = 1024;
constexpr int HIDDEN = 1536;
constexpr int DEEP_DIM = 256;
constexpr int COMPACT_L1 = 32;
constexpr int COMPACT_L2 = 32;
constexpr int UPOL_L1 = 256;
constexpr int UPOL_L2 = 256;
constexpr int UPOL_HEAD_DIM = 16;
constexpr int UPOL_QK_OUT = 64 * UPOL_HEAD_DIM; // 1024

// V1 (PNNUE001): QA = 181 -> QA^2 = 32,761 <= 32,767
constexpr int QA = 181;
constexpr int QB = 64;
constexpr int SCALE = 400;
constexpr int64_t DENOM = int64_t(QA) * QA * QB; // 2,096,704

// V2 Deep (PNNUE002): QA_V2 = 127, SCReLU = (clamp(x, 0, 127)^2 >> 7) in [0..126]
constexpr int QA_V2 = 127;
constexpr int QB_V2 = 64;
constexpr int64_t DENOM_V2 = int64_t(QA_V2) * QB_V2; // 8,128

// Legacy 10-bucket King layout (PNNUE001)
alignas(16) inline constexpr int KING_BUCKET_LAYOUT[64] = {
    0, 1, 2, 3, 3, 2, 1, 0,
    4, 5, 6, 7, 7, 6, 5, 4,
    8, 8, 8, 8, 8, 8, 8, 8,
    9, 9, 9, 9, 9, 9, 9, 9,
    9, 9, 9, 9, 9, 9, 9, 9,
    9, 9, 9, 9, 9, 9, 9, 9,
    9, 9, 9, 9, 9, 9, 9, 9,
    9, 9, 9, 9, 9, 9, 9, 9
};

// Deep 16-bucket HalfKA King layout (PNNUE002)
alignas(16) inline constexpr int KING_BUCKET_16_LAYOUT[64] = {
     0,  1,  2,  3,  3,  2,  1,  0,
     4,  5,  6,  7,  7,  6,  5,  4,
     8,  8,  9,  9,  9,  9,  8,  8,
    10, 10, 11, 11, 11, 11, 10, 10,
    12, 12, 13, 13, 13, 13, 12, 12,
    12, 12, 13, 13, 13, 13, 12, 12,
    14, 14, 15, 15, 15, 15, 14, 14,
    14, 14, 15, 15, 15, 15, 14, 14
};

struct alignas(64) DeepBackbone {
    // Packed as [g = 0..7][k = 0..IN_DIM/4-1][r = 0..3][lane = 0..7][j = 0..3]
    std::vector<int8_t> fc1_w_packed;   // 256 * 2048
    alignas(64) int32_t fc1_b[DEEP_DIM]{};
    std::vector<int8_t> res1_w_packed;  // 256 * 256
    alignas(64) int32_t res1_b[DEEP_DIM]{};
    std::vector<int8_t> res2_w_packed;  // 256 * 256
    alignas(64) int32_t res2_b[DEEP_DIM]{};
    alignas(64) int16_t out_w[OUTPUT_BUCKETS][DEEP_DIM]{};
    alignas(64) int32_t out_b[OUTPUT_BUCKETS]{};
};

struct alignas(64) CompactBackbone {
    // Per output bucket: fc1 (32 x 2048), fc2 (32 x 32), out ([h1(32), h2(32)] -> 1)
    std::vector<int8_t> fc1_w_packed[OUTPUT_BUCKETS];
    alignas(64) int32_t fc1_b[OUTPUT_BUCKETS][COMPACT_L1]{};
    std::vector<int8_t> fc2_w_packed[OUTPUT_BUCKETS];
    alignas(64) int32_t fc2_b[OUTPUT_BUCKETS][COMPACT_L2]{};
    alignas(64) int16_t out_w[OUTPUT_BUCKETS][COMPACT_L1 + COMPACT_L2]{};
    alignas(64) int32_t out_b[OUTPUT_BUCKETS]{};
};

// Timeline 6 v2 (Con duong A): Zero-Tax Unified Small-NNUE Q/K Policy (UPOL0007)
struct alignas(64) UnifiedPolicyWeights {
    std::vector<int8_t> fc1_w_packed; // 256 x 1024
    alignas(64) int32_t fc1_b[UPOL_L1]{};
    alignas(64) int32_t castling_b[4][UPOL_L1]{};
    std::vector<int8_t> fc2_w_packed; // 256 x 256
    alignas(64) int32_t fc2_b[UPOL_L2]{};
    std::vector<int8_t> q_w_packed;   // 1024 x 256
    alignas(64) float q_b[UPOL_QK_OUT]{};
    std::vector<int8_t> k_w_packed;   // 1024 x 256
    alignas(64) float k_b[UPOL_QK_OUT]{};
    alignas(64) float b_move[4096]{};
    float inv_qk_scale = 1.0f / (128.0f * 32.0f);
    float inv_sqrt_d = 0.25f;
    uint32_t games_trained = 0;
    bool loaded = false;
    std::string loaded_path;
    std::string error;
};

struct alignas(64) Weights {
    struct alignas(64) FeatureStorage {
        alignas(64) int16_t data[size_t(NUM_FEATURES) * HIDDEN];
    };
    struct alignas(64) PsqtStorage {
        alignas(64) int32_t data[size_t(NUM_FEATURES) * OUTPUT_BUCKETS];
    };
    std::unique_ptr<FeatureStorage> ft_weights;
    std::unique_ptr<PsqtStorage> psqt_weights;
    alignas(64) int16_t ft_biases[HIDDEN]{};
    alignas(64) int16_t out_weights[OUTPUT_BUCKETS][2 * LEGACY_HIDDEN]{};
    alignas(64) int32_t out_biases[OUTPUT_BUCKETS]{};
    bool out_weights_vnni_safe[OUTPUT_BUCKETS]{};
    std::unique_ptr<DeepBackbone> deep;
    std::unique_ptr<CompactBackbone> compact;

    bool is_deep = false;
    bool has_psqt = false;
    int active_hidden = LEGACY_HIDDEN;
    int active_in_buckets = LEGACY_INPUT_BUCKETS;
    bool loaded = false;
    uint32_t trained_steps = 0;
    uint64_t revision = 1;
    std::string loaded_path;
    std::string error;

    const int16_t* row(int feat_idx) const {
        return ft_weights->data + size_t(feat_idx) * active_hidden;
    }
    const int32_t* psqt_row(int feat_idx) const {
        return psqt_weights->data + size_t(feat_idx) * OUTPUT_BUCKETS;
    }
};

inline void pack_dense_int8(const int8_t* raw, int out_dim, int in_dim, std::vector<int8_t>& packed) {
    const int k_blocks = in_dim / 4;
    const int groups = out_dim / 64;
    packed.resize(size_t(out_dim) * in_dim);
    for (int g = 0; g < groups; ++g) {
        for (int k = 0; k < k_blocks; ++k) {
            int8_t* dst = packed.data() + (size_t(g) * k_blocks + k) * 256;
            for (int r = 0; r < 8; ++r) {
                for (int l = 0; l < 8; ++l) {
                    const int o = g * 64 + r * 8 + l;
                    for (int j = 0; j < 4; ++j) {
                        dst[(r * 8 + l) * 4 + j] = raw[size_t(o) * in_dim + 4 * k + j];
                    }
                }
            }
        }
    }
}

inline void pack_dense32_int8(const int8_t* raw, int out_dim, int in_dim, std::vector<int8_t>& packed) {
    const int k_blocks = in_dim / 4;
    packed.resize(size_t(k_blocks) * 128);
    for (int k = 0; k < k_blocks; ++k) {
        int8_t* dst = packed.data() + size_t(k) * 128;
        for (int r = 0; r < 4; ++r) {
            for (int l = 0; l < 8; ++l) {
                const int o = r * 8 + l;
                const int8_t* src_row = (o < out_dim) ? (raw + size_t(o) * in_dim + 4 * k) : nullptr;
                for (int j = 0; j < 4; ++j) {
                    dst[(r * 8 + l) * 4 + j] = src_row ? src_row[j] : int8_t(0);
                }
            }
        }
    }
}

inline int8_t read_i8(uint8_t v) {
    return v < 128u ? int8_t(v) : int8_t(int(v) - 256);
}

inline Weights g_runtime_weights;
inline Weights g_small_runtime_weights;

__attribute__((always_inline)) inline Weights& runtime() {
    return g_runtime_weights;
}

__attribute__((always_inline)) inline Weights& small_runtime() {
    return g_small_runtime_weights;
}

inline uint32_t read_u32(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

inline int16_t read_i16(const uint8_t* p) {
    unsigned v = unsigned(p[0]) | (unsigned(p[1]) << 8);
    return int16_t(v < 32768u ? int(v) : int(v) - 65536);
}

inline int32_t read_i32(const uint8_t* p) {
    uint32_t v = read_u32(p);
    return v <= 0x7fffffffu ? int32_t(v) : int32_t(int64_t(v) - 0x100000000ll);
}

inline bool load_binary_into(const char* path, Weights& w) {
    if (!path || !*path) { w.error = "Empty Pure NNUE path"; return false; }
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) { w.error = std::string("Cannot open Pure NNUE file: ") + path; return false; }

    const size_t total = static_cast<size_t>(in.tellg());
    constexpr size_t HEADER_BYTES = 32;
    if (total < HEADER_BYTES) {
        w.error = "Pure NNUE file too small";
        return false;
    }

    std::vector<uint8_t> buf(total);
    in.seekg(0);
    if (!in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(total))) {
        w.error = "Failed reading Pure NNUE file";
        return false;
    }

    if (std::memcmp(buf.data(), "PNNUE001", 8) == 0) {
        constexpr size_t FT_W_ELEMS = size_t(LEGACY_INPUT_BUCKETS * FEATURES_PER_BUCKET) * LEGACY_HIDDEN;
        constexpr size_t EXPECTED_PAYLOAD =
            FT_W_ELEMS * sizeof(int16_t)
            + size_t(LEGACY_HIDDEN) * sizeof(int16_t)
            + size_t(OUTPUT_BUCKETS) * 2 * LEGACY_HIDDEN * sizeof(int16_t)
            + size_t(OUTPUT_BUCKETS) * sizeof(int32_t);
        if (total != HEADER_BYTES + EXPECTED_PAYLOAD) {
            w.error = "Unexpected PNNUE001 file size";
            return false;
        }
        const uint32_t version = read_u32(buf.data() + 8);
        const uint32_t steps = read_u32(buf.data() + 12);
        const uint32_t hidden = read_u32(buf.data() + 16);
        const uint32_t in_buckets = read_u32(buf.data() + 20);
        const uint32_t out_buckets = read_u32(buf.data() + 24);
        const uint32_t flags = read_u32(buf.data() + 28);
        if (version != 1 || hidden != LEGACY_HIDDEN || in_buckets != LEGACY_INPUT_BUCKETS ||
            out_buckets != OUTPUT_BUCKETS || flags != 0) {
            w.error = "Incompatible PNNUE001 dimensions";
            return false;
        }

        if (!w.ft_weights) w.ft_weights = std::make_unique<Weights::FeatureStorage>();
        std::memset(w.ft_biases, 0, sizeof(w.ft_biases));
        const uint8_t* p = buf.data() + HEADER_BYTES;
        for (size_t i = 0; i < FT_W_ELEMS; ++i) { w.ft_weights->data[i] = read_i16(p); p += 2; }
        for (int i = 0; i < LEGACY_HIDDEN; ++i) { w.ft_biases[i] = read_i16(p); p += 2; }
        for (int b = 0; b < OUTPUT_BUCKETS; ++b) {
            int max_abs_w = 0;
            for (int i = 0; i < 2 * LEGACY_HIDDEN; ++i) {
                const int val = std::clamp<int>(read_i16(p), -16000, 16000);
                w.out_weights[b][i] = int16_t(val);
                max_abs_w = std::max(max_abs_w, std::abs(val));
                p += 2;
            }
            w.out_weights_vnni_safe[b] = (max_abs_w <= 511);
        }
        for (int b = 0; b < OUTPUT_BUCKETS; ++b) { w.out_biases[b] = read_i32(p); p += 4; }

        w.deep.reset();
        w.compact.reset();
        w.psqt_weights.reset();
        w.is_deep = false;
        w.has_psqt = false;
        w.active_hidden = LEGACY_HIDDEN;
        w.active_in_buckets = LEGACY_INPUT_BUCKETS;
        w.trained_steps = steps;
        w.loaded = true;
        w.loaded_path = path;
        w.error.clear();
        ++w.revision;
        return true;
    }

    if (std::memcmp(buf.data(), "PNNUE003", 8) == 0) {
        const uint32_t version = read_u32(buf.data() + 8);
        const uint32_t steps = read_u32(buf.data() + 12);
        const uint32_t hidden = read_u32(buf.data() + 16);
        const uint32_t in_buckets = read_u32(buf.data() + 20);
        const uint32_t out_buckets = read_u32(buf.data() + 24);
        const uint32_t flags = read_u32(buf.data() + 28);
        const bool has_psqt = (flags & 1u) != 0;
        if (version != 3 || hidden != LEGACY_HIDDEN || in_buckets != MAX_INPUT_BUCKETS ||
            out_buckets != OUTPUT_BUCKETS || (flags & ~1u) != 0) {
            w.error = "Incompatible PNNUE003 dimensions";
            return false;
        }
        constexpr size_t FT_W_ELEMS = size_t(NUM_FEATURES) * LEGACY_HIDDEN;
        constexpr size_t PSQT_ELEMS = size_t(NUM_FEATURES) * OUTPUT_BUCKETS;
        const size_t expected_payload =
            FT_W_ELEMS * sizeof(int16_t)
            + size_t(LEGACY_HIDDEN) * sizeof(int16_t)
            + (has_psqt ? PSQT_ELEMS * sizeof(int32_t) : 0)
            + size_t(OUTPUT_BUCKETS) * 2 * LEGACY_HIDDEN * sizeof(int16_t)
            + size_t(OUTPUT_BUCKETS) * sizeof(int32_t);
        if (total != HEADER_BYTES + expected_payload) {
            w.error = "Unexpected PNNUE003 file size";
            return false;
        }

        if (!w.ft_weights) w.ft_weights = std::make_unique<Weights::FeatureStorage>();
        std::memset(w.ft_biases, 0, sizeof(w.ft_biases));
        const uint8_t* p = buf.data() + HEADER_BYTES;
        for (size_t i = 0; i < FT_W_ELEMS; ++i) { w.ft_weights->data[i] = read_i16(p); p += 2; }
        for (int i = 0; i < LEGACY_HIDDEN; ++i) { w.ft_biases[i] = read_i16(p); p += 2; }
        if (has_psqt) {
            if (!w.psqt_weights) w.psqt_weights = std::make_unique<Weights::PsqtStorage>();
            for (size_t i = 0; i < PSQT_ELEMS; ++i) { w.psqt_weights->data[i] = read_i32(p); p += 4; }
        } else {
            w.psqt_weights.reset();
        }
        for (int b = 0; b < OUTPUT_BUCKETS; ++b) {
            int max_abs_w = 0;
            for (int i = 0; i < 2 * LEGACY_HIDDEN; ++i) {
                const int val = std::clamp<int>(read_i16(p), -16000, 16000);
                w.out_weights[b][i] = int16_t(val);
                max_abs_w = std::max(max_abs_w, std::abs(val));
                p += 2;
            }
            w.out_weights_vnni_safe[b] = (max_abs_w <= 511);
        }
        for (int b = 0; b < OUTPUT_BUCKETS; ++b) { w.out_biases[b] = read_i32(p); p += 4; }

        w.deep.reset();
        w.compact.reset();
        w.is_deep = false;
        w.has_psqt = has_psqt;
        w.active_hidden = LEGACY_HIDDEN;
        w.active_in_buckets = MAX_INPUT_BUCKETS;
        w.trained_steps = steps;
        w.loaded = true;
        w.loaded_path = path;
        w.error.clear();
        ++w.revision;
        return true;
    }

    if (std::memcmp(buf.data(), "PNNUE002", 8) == 0 || std::memcmp(buf.data(), "PNNUE004", 8) == 0) {
        const bool is_v4 = (std::memcmp(buf.data(), "PNNUE004", 8) == 0);
        const uint32_t version = read_u32(buf.data() + 8);
        const uint32_t steps = read_u32(buf.data() + 12);
        const uint32_t hidden = read_u32(buf.data() + 16);
        const uint32_t in_buckets = read_u32(buf.data() + 20);
        const uint32_t deep_dim = read_u32(buf.data() + 24);
        const uint32_t out_buckets = read_u32(buf.data() + 28);
        const uint32_t expected_ver = is_v4 ? 4u : 2u;
        if (version != expected_ver || hidden != DEEP_BASE_HIDDEN || in_buckets != MAX_INPUT_BUCKETS ||
            deep_dim != DEEP_DIM || out_buckets != OUTPUT_BUCKETS) {
            w.error = is_v4 ? "Incompatible PNNUE004 dimensions" : "Incompatible PNNUE002 dimensions";
            return false;
        }
        constexpr size_t FT_W_ELEMS = size_t(NUM_FEATURES) * DEEP_BASE_HIDDEN;
        constexpr size_t PSQT_ELEMS = size_t(NUM_FEATURES) * OUTPUT_BUCKETS;
        const size_t expected_payload =
            FT_W_ELEMS * sizeof(int16_t)
            + size_t(DEEP_BASE_HIDDEN) * sizeof(int16_t)
            + (is_v4 ? PSQT_ELEMS * sizeof(int32_t) : 0)
            + size_t(DEEP_DIM) * (2 * DEEP_BASE_HIDDEN) * sizeof(int8_t)
            + size_t(DEEP_DIM) * sizeof(int32_t)
            + size_t(DEEP_DIM) * DEEP_DIM * sizeof(int8_t)
            + size_t(DEEP_DIM) * sizeof(int32_t)
            + size_t(DEEP_DIM) * DEEP_DIM * sizeof(int8_t)
            + size_t(DEEP_DIM) * sizeof(int32_t)
            + size_t(OUTPUT_BUCKETS) * DEEP_DIM * sizeof(int16_t)
            + size_t(OUTPUT_BUCKETS) * sizeof(int32_t);
        if (total != HEADER_BYTES + expected_payload) {
            w.error = is_v4 ? "Unexpected PNNUE004 file size" : "Unexpected PNNUE002 file size";
            return false;
        }

        if (!w.ft_weights) w.ft_weights = std::make_unique<Weights::FeatureStorage>();
        auto dw = std::make_unique<DeepBackbone>();
        const uint8_t* p = buf.data() + HEADER_BYTES;
        for (size_t i = 0; i < FT_W_ELEMS; ++i) { w.ft_weights->data[i] = read_i16(p); p += 2; }
        for (int i = 0; i < DEEP_BASE_HIDDEN; ++i) { w.ft_biases[i] = read_i16(p); p += 2; }
        if (is_v4) {
            if (!w.psqt_weights) w.psqt_weights = std::make_unique<Weights::PsqtStorage>();
            for (size_t i = 0; i < PSQT_ELEMS; ++i) { w.psqt_weights->data[i] = read_i32(p); p += 4; }
        } else {
            w.psqt_weights.reset();
        }

        std::vector<int8_t> raw_w(size_t(DEEP_DIM) * 2 * DEEP_BASE_HIDDEN);
        for (size_t i = 0; i < raw_w.size(); ++i) raw_w[i] = read_i8(*p++);
        pack_dense_int8(raw_w.data(), DEEP_DIM, 2 * DEEP_BASE_HIDDEN, dw->fc1_w_packed);
        for (int i = 0; i < DEEP_DIM; ++i) { dw->fc1_b[i] = read_i32(p); p += 4; }

        std::vector<int8_t> raw_res(size_t(DEEP_DIM) * DEEP_DIM);
        for (size_t i = 0; i < raw_res.size(); ++i) raw_res[i] = read_i8(*p++);
        pack_dense_int8(raw_res.data(), DEEP_DIM, DEEP_DIM, dw->res1_w_packed);
        for (int i = 0; i < DEEP_DIM; ++i) { dw->res1_b[i] = read_i32(p); p += 4; }

        for (size_t i = 0; i < raw_res.size(); ++i) raw_res[i] = read_i8(*p++);
        pack_dense_int8(raw_res.data(), DEEP_DIM, DEEP_DIM, dw->res2_w_packed);
        for (int i = 0; i < DEEP_DIM; ++i) { dw->res2_b[i] = read_i32(p); p += 4; }

        for (int b = 0; b < OUTPUT_BUCKETS; ++b) {
            for (int i = 0; i < DEEP_DIM; ++i) {
                dw->out_w[b][i] = static_cast<int16_t>(std::clamp<int>(read_i16(p), -16000, 16000));
                p += 2;
            }
        }
        for (int b = 0; b < OUTPUT_BUCKETS; ++b) { dw->out_b[b] = read_i32(p); p += 4; }

        w.deep = std::move(dw);
        w.compact.reset();
        w.is_deep = true;
        w.has_psqt = is_v4;
        w.active_hidden = DEEP_BASE_HIDDEN;
        w.active_in_buckets = MAX_INPUT_BUCKETS;
        w.trained_steps = steps;
        w.loaded = true;
        w.loaded_path = path;
        w.error.clear();
        ++w.revision;
        return true;
    }

    if (std::memcmp(buf.data(), "PNNUE005", 8) == 0) {
        const uint32_t version = read_u32(buf.data() + 8);
        const uint32_t steps = read_u32(buf.data() + 12);
        const uint32_t hidden = read_u32(buf.data() + 16);
        const uint32_t in_buckets = read_u32(buf.data() + 20);
        const uint32_t packed_dims = read_u32(buf.data() + 24);
        const uint32_t l1 = packed_dims & 0xFFFFu;
        const uint32_t l2 = packed_dims >> 16;
        const uint32_t out_buckets = read_u32(buf.data() + 28);
        if (version != 5u || (hidden != DEEP_BASE_HIDDEN && hidden != HIDDEN) || in_buckets != MAX_INPUT_BUCKETS ||
            l1 != COMPACT_L1 || l2 != COMPACT_L2 || out_buckets != OUTPUT_BUCKETS) {
            w.error = "Incompatible PNNUE005 dimensions";
            return false;
        }
        const int h_dim = static_cast<int>(hidden);
        const size_t FT_W_ELEMS = size_t(NUM_FEATURES) * size_t(h_dim);
        constexpr size_t PSQT_ELEMS = size_t(NUM_FEATURES) * OUTPUT_BUCKETS;
        const size_t EXPECTED_PAYLOAD =
            FT_W_ELEMS * sizeof(int16_t)
            + size_t(h_dim) * sizeof(int16_t)
            + PSQT_ELEMS * sizeof(int32_t)
            + size_t(OUTPUT_BUCKETS) * COMPACT_L1 * (2 * size_t(h_dim)) * sizeof(int8_t)
            + size_t(OUTPUT_BUCKETS) * COMPACT_L1 * sizeof(int32_t)
            + size_t(OUTPUT_BUCKETS) * COMPACT_L2 * COMPACT_L1 * sizeof(int8_t)
            + size_t(OUTPUT_BUCKETS) * COMPACT_L2 * sizeof(int32_t)
            + size_t(OUTPUT_BUCKETS) * (COMPACT_L1 + COMPACT_L2) * sizeof(int16_t)
            + size_t(OUTPUT_BUCKETS) * sizeof(int32_t);
        if (total != HEADER_BYTES + EXPECTED_PAYLOAD) {
            w.error = "Unexpected PNNUE005 file size";
            return false;
        }

        if (!w.ft_weights) w.ft_weights = std::make_unique<Weights::FeatureStorage>();
        if (!w.psqt_weights) w.psqt_weights = std::make_unique<Weights::PsqtStorage>();
        auto cw = std::make_unique<CompactBackbone>();
        const uint8_t* p = buf.data() + HEADER_BYTES;
        std::memset(w.ft_biases, 0, sizeof(w.ft_biases));
        for (size_t i = 0; i < FT_W_ELEMS; ++i) { w.ft_weights->data[i] = read_i16(p); p += 2; }
        for (int i = 0; i < h_dim; ++i) { w.ft_biases[i] = read_i16(p); p += 2; }
        for (size_t i = 0; i < PSQT_ELEMS; ++i) { w.psqt_weights->data[i] = read_i32(p); p += 4; }

        std::vector<int8_t> raw_fc1(size_t(COMPACT_L1) * 2 * size_t(h_dim));
        for (int b = 0; b < OUTPUT_BUCKETS; ++b) {
            for (size_t i = 0; i < raw_fc1.size(); ++i) raw_fc1[i] = read_i8(*p++);
            pack_dense32_int8(raw_fc1.data(), COMPACT_L1, 2 * h_dim, cw->fc1_w_packed[b]);
        }
        for (int b = 0; b < OUTPUT_BUCKETS; ++b) {
            for (int o = 0; o < COMPACT_L1; ++o) { cw->fc1_b[b][o] = read_i32(p); p += 4; }
        }
        std::vector<int8_t> raw_fc2(size_t(COMPACT_L2) * COMPACT_L1);
        for (int b = 0; b < OUTPUT_BUCKETS; ++b) {
            for (size_t i = 0; i < raw_fc2.size(); ++i) raw_fc2[i] = read_i8(*p++);
            pack_dense32_int8(raw_fc2.data(), COMPACT_L2, COMPACT_L1, cw->fc2_w_packed[b]);
        }
        for (int b = 0; b < OUTPUT_BUCKETS; ++b) {
            for (int o = 0; o < COMPACT_L2; ++o) { cw->fc2_b[b][o] = read_i32(p); p += 4; }
        }
        for (int b = 0; b < OUTPUT_BUCKETS; ++b) {
            for (int j = 0; j < COMPACT_L1 + COMPACT_L2; ++j) {
                cw->out_w[b][j] = static_cast<int16_t>(std::clamp<int>(read_i16(p), -16000, 16000));
                p += 2;
            }
        }
        for (int b = 0; b < OUTPUT_BUCKETS; ++b) { cw->out_b[b] = read_i32(p); p += 4; }

        w.deep.reset();
        w.compact = std::move(cw);
        w.is_deep = true;
        w.has_psqt = true;
        w.active_hidden = h_dim;
        w.active_in_buckets = MAX_INPUT_BUCKETS;
        w.trained_steps = steps;
        w.loaded = true;
        w.loaded_path = path;
        w.error.clear();
        ++w.revision;
        return true;
    }

    w.error = "Invalid Pure NNUE magic header (expected PNNUE001..PNNUE005)";
    return false;
}

inline bool load_binary(const char* path) {
    return load_binary_into(path, runtime());
}

inline bool load_small_binary(const char* path) {
    Weights tmp;
    if (!load_binary_into(path, tmp)) {
        small_runtime().error = tmp.error;
        return false;
    }
    if (tmp.is_deep || tmp.active_hidden != LEGACY_HIDDEN) {
        small_runtime().error = "Small NNUE must be PNNUE001 or PNNUE003 (hidden=512)";
        return false;
    }
    const uint64_t next_rev = small_runtime().revision + 1;
    small_runtime() = std::move(tmp);
    small_runtime().revision = next_rev;
    return true;
}

inline UnifiedPolicyWeights g_unified_policy_weights;

__attribute__((always_inline)) inline UnifiedPolicyWeights& unified_policy() {
    return g_unified_policy_weights;
}

inline bool load_unified_policy_binary(const char* path) {
    UnifiedPolicyWeights& up = unified_policy();
    if (!path || !*path) { up.error = "Empty Unified Policy NNUE path"; return false; }
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) { up.error = std::string("Cannot open Unified Policy file: ") + path; return false; }

    const size_t total = static_cast<size_t>(in.tellg());
    constexpr size_t HEADER_BYTES = 64;
    if (total < HEADER_BYTES) { up.error = "Unified Policy file too small"; return false; }

    std::vector<uint8_t> buf(total);
    in.seekg(0);
    if (!in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(total))) {
        up.error = "Failed reading Unified Policy file";
        return false;
    }
    if (std::memcmp(buf.data(), "UPOL0007", 8) != 0) {
        up.error = "Invalid Unified Policy magic (expected UPOL0007)";
        return false;
    }

    const uint32_t version = read_u32(buf.data() + 8);
    const uint32_t small_hidden = read_u32(buf.data() + 12);
    const uint32_t l1 = read_u32(buf.data() + 16);
    const uint32_t l2 = read_u32(buf.data() + 20);
    const uint32_t head_dim = read_u32(buf.data() + 24);
    const uint32_t small_qa = read_u32(buf.data() + 28);
    const uint32_t games = read_u32(buf.data() + 32);
    float qk_scale = 32.0f;
    std::memcpy(&qk_scale, buf.data() + 36, sizeof(float));
    if (version != 7u || small_hidden != LEGACY_HIDDEN || l1 != UPOL_L1 || l2 != UPOL_L2
        || head_dim != UPOL_HEAD_DIM || small_qa != QA || qk_scale <= 0.0f) {
        up.error = "Incompatible UPOL0007 dimensions";
        return false;
    }

    constexpr size_t EXPECTED_PAYLOAD =
        size_t(UPOL_L1) * (2 * LEGACY_HIDDEN) * sizeof(int8_t)
        + size_t(UPOL_L1) * sizeof(int32_t)
        + size_t(4) * UPOL_L1 * sizeof(int32_t)
        + size_t(UPOL_L2) * UPOL_L1 * sizeof(int8_t)
        + size_t(UPOL_L2) * sizeof(int32_t)
        + size_t(UPOL_QK_OUT) * UPOL_L2 * sizeof(int8_t)
        + size_t(UPOL_QK_OUT) * sizeof(float)
        + size_t(UPOL_QK_OUT) * UPOL_L2 * sizeof(int8_t)
        + size_t(UPOL_QK_OUT) * sizeof(float)
        + size_t(4096) * sizeof(float);
    if (total != HEADER_BYTES + EXPECTED_PAYLOAD) {
        up.error = "Unexpected UPOL0007 file size";
        return false;
    }

    UnifiedPolicyWeights tmp;
    tmp.inv_qk_scale = 1.0f / (128.0f * qk_scale);
    tmp.inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));
    tmp.games_trained = games;

    const uint8_t* p = buf.data() + HEADER_BYTES;
    std::vector<int8_t> raw_fc1(size_t(UPOL_L1) * (2 * LEGACY_HIDDEN));
    for (size_t i = 0; i < raw_fc1.size(); ++i) raw_fc1[i] = read_i8(*p++);
    pack_dense_int8(raw_fc1.data(), UPOL_L1, 2 * LEGACY_HIDDEN, tmp.fc1_w_packed);
    for (int i = 0; i < UPOL_L1; ++i) { tmp.fc1_b[i] = read_i32(p); p += 4; }
    for (int c = 0; c < 4; ++c) {
        for (int i = 0; i < UPOL_L1; ++i) { tmp.castling_b[c][i] = read_i32(p); p += 4; }
    }

    std::vector<int8_t> raw_fc2(size_t(UPOL_L2) * UPOL_L1);
    for (size_t i = 0; i < raw_fc2.size(); ++i) raw_fc2[i] = read_i8(*p++);
    pack_dense_int8(raw_fc2.data(), UPOL_L2, UPOL_L1, tmp.fc2_w_packed);
    for (int i = 0; i < UPOL_L2; ++i) { tmp.fc2_b[i] = read_i32(p); p += 4; }

    std::vector<int8_t> raw_qk(size_t(UPOL_QK_OUT) * UPOL_L2);
    for (size_t i = 0; i < raw_qk.size(); ++i) raw_qk[i] = read_i8(*p++);
    pack_dense_int8(raw_qk.data(), UPOL_QK_OUT, UPOL_L2, tmp.q_w_packed);
    std::memcpy(tmp.q_b, p, size_t(UPOL_QK_OUT) * sizeof(float));
    p += size_t(UPOL_QK_OUT) * sizeof(float);

    for (size_t i = 0; i < raw_qk.size(); ++i) raw_qk[i] = read_i8(*p++);
    pack_dense_int8(raw_qk.data(), UPOL_QK_OUT, UPOL_L2, tmp.k_w_packed);
    std::memcpy(tmp.k_b, p, size_t(UPOL_QK_OUT) * sizeof(float));
    p += size_t(UPOL_QK_OUT) * sizeof(float);

    std::memcpy(tmp.b_move, p, size_t(4096) * sizeof(float));
    tmp.loaded = true;
    tmp.loaded_path = path;
    up = std::move(tmp);
    return true;
}

inline int compute_hmirror(int pov, int ksq) {
    if (ksq < 0 || ksq >= 64) ksq = (pov == 0 ? 4 : 60);
    const int ksq_pov = (pov == 0) ? ksq : (ksq ^ 56);
    return ((ksq_pov & 7) >= 4) ? 7 : 0;
}

inline int compute_bucket(int pov, int ksq, const Weights& w) {
    if (ksq < 0 || ksq >= 64) ksq = (pov == 0 ? 4 : 60);
    const int ksq_pov = (pov == 0) ? ksq : (ksq ^ 56);
    return (w.active_in_buckets == MAX_INPUT_BUCKETS)
        ? KING_BUCKET_16_LAYOUT[ksq_pov]
        : KING_BUCKET_LAYOUT[ksq_pov];
}

inline int compute_bucket(int pov, int ksq) {
    return compute_bucket(pov, ksq, runtime());
}

inline int feature_index(int pov, int bucket, int hmirror, int piece, int sq) {
    const int is_white = (piece > 0) ? 1 : 0;
    const int rel_opp = ((is_white ? 0 : 1) != pov) ? 1 : 0;
    const int type_0 = std::abs(piece) - 1; // 0..5
    const int rel_sq = (pov == 0 ? sq : (sq ^ 56)) ^ hmirror;
    return ((bucket * 2 + rel_opp) * 6 + type_0) * 64 + rel_sq;
}

template <int MAX_H>
struct alignas(64) FinnyEntryT {
    alignas(64) int16_t acc[MAX_H]{};
    alignas(32) int32_t psqt[OUTPUT_BUCKETS]{};
    uint64_t by_plane[12]{};
    uint64_t revision = 0;
};

template <int MAX_H>
struct alignas(64) FinnyTableT {
    FinnyEntryT<MAX_H> entries[2][INPUT_BUCKETS][2];
};

using FinnyEntry = FinnyEntryT<HIDDEN>;
using FinnyTable = FinnyTableT<HIDDEN>;
using SmallFinnyTable = FinnyTableT<LEGACY_HIDDEN>;

template <int MAX_H>
inline void destroy_finny_table_t(void* p) {
    delete static_cast<FinnyTableT<MAX_H>*>(p);
}

template <int ID, int MAX_H = HIDDEN>
inline pthread_key_t finny_pthread_key() {
    struct KeyHolder {
        pthread_key_t key{};
        bool valid = false;
        KeyHolder() { valid = (pthread_key_create(&key, destroy_finny_table_t<MAX_H>) == 0); }
        ~KeyHolder() { if (valid) pthread_key_delete(key); }
    };
    static KeyHolder holder;
    return holder.key;
}

template <int ID = 0, int MAX_H = HIDDEN>
inline FinnyTableT<MAX_H>& worker_finny() {
    static thread_local FinnyTableT<MAX_H>* tls_finny_ptr = nullptr;
    if (__builtin_expect(tls_finny_ptr != nullptr, 1)) return *tls_finny_ptr;
    const pthread_key_t key = finny_pthread_key<ID, MAX_H>();
    auto* tbl = static_cast<FinnyTableT<MAX_H>*>(pthread_getspecific(key));
    if (!tbl) {
        tbl = new FinnyTableT<MAX_H>();
        pthread_setspecific(key, tbl);
    }
    tls_finny_ptr = tbl;
    return *tbl;
}

// =============================================================================
// PSQT (8 x int32_t = 1 single __m256i register) SIMD Helpers
// =============================================================================
__attribute__((always_inline)) inline void psqt_add_vec(int32_t* __restrict dst, const int32_t* row, bool add) {
#if defined(__AVX2__)
    const __m256i a = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst));
    const __m256i b = _mm256_load_si256(reinterpret_cast<const __m256i*>(row));
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst), add ? _mm256_add_epi32(a, b) : _mm256_sub_epi32(a, b));
#else
    if (add) { for (int i = 0; i < OUTPUT_BUCKETS; ++i) dst[i] += row[i]; }
    else     { for (int i = 0; i < OUTPUT_BUCKETS; ++i) dst[i] -= row[i]; }
#endif
}

__attribute__((always_inline)) inline void psqt_transfer_to(
    int32_t* __restrict dst, const int32_t* __restrict src,
    const int32_t* r_from, const int32_t* r_to) {
#if defined(__AVX2__)
    const __m256i a = _mm256_load_si256(reinterpret_cast<const __m256i*>(src));
    const __m256i d = _mm256_sub_epi32(
        _mm256_load_si256(reinterpret_cast<const __m256i*>(r_to)),
        _mm256_load_si256(reinterpret_cast<const __m256i*>(r_from)));
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst), _mm256_add_epi32(a, d));
#else
    for (int i = 0; i < OUTPUT_BUCKETS; ++i) dst[i] = src[i] + r_to[i] - r_from[i];
#endif
}

__attribute__((always_inline)) inline void psqt_transfer_cap_to(
    int32_t* __restrict dst, const int32_t* __restrict src,
    const int32_t* r_from, const int32_t* r_to, const int32_t* r_cap) {
#if defined(__AVX2__)
    const __m256i a = _mm256_load_si256(reinterpret_cast<const __m256i*>(src));
    const __m256i d = _mm256_sub_epi32(
        _mm256_sub_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(r_to)),
                         _mm256_load_si256(reinterpret_cast<const __m256i*>(r_from))),
        _mm256_load_si256(reinterpret_cast<const __m256i*>(r_cap)));
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst), _mm256_add_epi32(a, d));
#else
    for (int i = 0; i < OUTPUT_BUCKETS; ++i) dst[i] = src[i] + r_to[i] - r_from[i] - r_cap[i];
#endif
}

__attribute__((always_inline)) inline void psqt_transfer_castle_to(
    int32_t* __restrict dst, const int32_t* __restrict src,
    const int32_t* k_from, const int32_t* k_to,
    const int32_t* r_from, const int32_t* r_to) {
#if defined(__AVX2__)
    const __m256i a = _mm256_load_si256(reinterpret_cast<const __m256i*>(src));
    const __m256i dk = _mm256_sub_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(k_to)),
                                        _mm256_load_si256(reinterpret_cast<const __m256i*>(k_from)));
    const __m256i dr = _mm256_sub_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(r_to)),
                                        _mm256_load_si256(reinterpret_cast<const __m256i*>(r_from)));
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst), _mm256_add_epi32(a, _mm256_add_epi32(dk, dr)));
#else
    for (int i = 0; i < OUTPUT_BUCKETS; ++i) dst[i] = src[i] + (k_to[i] - k_from[i]) + (r_to[i] - r_from[i]);
#endif
}

template <bool DUAL_DST>
__attribute__((always_inline)) inline void apply_psqt_delta_multi(
    int32_t* __restrict dst, int32_t* __restrict copy_dst,
    const int32_t* const* add_rows, int n_add,
    const int32_t* const* sub_rows, int n_sub) {
#if defined(__AVX2__)
    __m256i a = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst));
    for (int k = 0; k < n_add; ++k) {
        a = _mm256_add_epi32(a, _mm256_load_si256(reinterpret_cast<const __m256i*>(add_rows[k])));
    }
    for (int k = 0; k < n_sub; ++k) {
        a = _mm256_sub_epi32(a, _mm256_load_si256(reinterpret_cast<const __m256i*>(sub_rows[k])));
    }
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst), a);
    if constexpr (DUAL_DST) {
        _mm256_store_si256(reinterpret_cast<__m256i*>(copy_dst), a);
    }
#else
    for (int i = 0; i < OUTPUT_BUCKETS; ++i) {
        int32_t v = dst[i];
        for (int k = 0; k < n_add; ++k) v += add_rows[k][i];
        for (int k = 0; k < n_sub; ++k) v -= sub_rows[k][i];
        dst[i] = v;
        if constexpr (DUAL_DST) copy_dst[i] = v;
    }
#endif
}

inline void add_vec(int16_t* dst, const int16_t* row, bool add, int h) {
#if defined(__AVX512F__) && defined(__AVX512BW__)
    if (add) {
        for (int i = 0; i < h; i += 64) {
            const auto a0 = _mm512_load_si512(dst + i);
            const auto b0 = _mm512_load_si512(row + i);
            const auto a1 = _mm512_load_si512(dst + i + 32);
            const auto b1 = _mm512_load_si512(row + i + 32);
            _mm512_store_si512(dst + i, _mm512_add_epi16(a0, b0));
            _mm512_store_si512(dst + i + 32, _mm512_add_epi16(a1, b1));
        }
    } else {
        for (int i = 0; i < h; i += 64) {
            const auto a0 = _mm512_load_si512(dst + i);
            const auto b0 = _mm512_load_si512(row + i);
            const auto a1 = _mm512_load_si512(dst + i + 32);
            const auto b1 = _mm512_load_si512(row + i + 32);
            _mm512_store_si512(dst + i, _mm512_sub_epi16(a0, b0));
            _mm512_store_si512(dst + i + 32, _mm512_sub_epi16(a1, b1));
        }
    }
#elif defined(__AVX2__)
    if (add) {
        for (int i = 0; i < h; i += 64) {
            const auto a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i));
            const auto b0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(row + i));
            const auto a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i + 16));
            const auto b1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(row + i + 16));
            const auto a2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i + 32));
            const auto b2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(row + i + 32));
            const auto a3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i + 48));
            const auto b3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(row + i + 48));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_add_epi16(a0, b0));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 16), _mm256_add_epi16(a1, b1));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 32), _mm256_add_epi16(a2, b2));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 48), _mm256_add_epi16(a3, b3));
        }
    } else {
        for (int i = 0; i < h; i += 64) {
            const auto a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i));
            const auto b0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(row + i));
            const auto a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i + 16));
            const auto b1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(row + i + 16));
            const auto a2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i + 32));
            const auto b2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(row + i + 32));
            const auto a3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i + 48));
            const auto b3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(row + i + 48));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_sub_epi16(a0, b0));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 16), _mm256_sub_epi16(a1, b1));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 32), _mm256_sub_epi16(a2, b2));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 48), _mm256_sub_epi16(a3, b3));
        }
    }
#else
    if (add) {
        for (int i = 0; i < h; ++i) dst[i] = int16_t(dst[i] + row[i]);
    } else {
        for (int i = 0; i < h; ++i) dst[i] = int16_t(dst[i] - row[i]);
    }
#endif
}

inline void transfer_vec(int16_t* dst, const int16_t* row_from, const int16_t* row_to, bool add, int h) {
#if defined(__AVX512F__) && defined(__AVX512BW__)
    if (add) {
        for (int i = 0; i < h; i += 64) {
            const auto a0 = _mm512_load_si512(dst + i);
            const auto d0 = _mm512_sub_epi16(_mm512_load_si512(row_to + i), _mm512_load_si512(row_from + i));
            const auto a1 = _mm512_load_si512(dst + i + 32);
            const auto d1 = _mm512_sub_epi16(_mm512_load_si512(row_to + i + 32), _mm512_load_si512(row_from + i + 32));
            _mm512_store_si512(dst + i, _mm512_add_epi16(a0, d0));
            _mm512_store_si512(dst + i + 32, _mm512_add_epi16(a1, d1));
        }
    } else {
        for (int i = 0; i < h; i += 64) {
            const auto a0 = _mm512_load_si512(dst + i);
            const auto d0 = _mm512_sub_epi16(_mm512_load_si512(row_to + i), _mm512_load_si512(row_from + i));
            const auto a1 = _mm512_load_si512(dst + i + 32);
            const auto d1 = _mm512_sub_epi16(_mm512_load_si512(row_to + i + 32), _mm512_load_si512(row_from + i + 32));
            _mm512_store_si512(dst + i, _mm512_sub_epi16(a0, d0));
            _mm512_store_si512(dst + i + 32, _mm512_sub_epi16(a1, d1));
        }
    }
#elif defined(__AVX2__)
    if (add) {
        for (int i = 0; i < h; i += 64) {
            const auto a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i));
            const auto d0 = _mm256_sub_epi16(
                _mm256_load_si256(reinterpret_cast<const __m256i*>(row_to + i)),
                _mm256_load_si256(reinterpret_cast<const __m256i*>(row_from + i)));
            const auto a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i + 16));
            const auto d1 = _mm256_sub_epi16(
                _mm256_load_si256(reinterpret_cast<const __m256i*>(row_to + i + 16)),
                _mm256_load_si256(reinterpret_cast<const __m256i*>(row_from + i + 16)));
            const auto a2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i + 32));
            const auto d2 = _mm256_sub_epi16(
                _mm256_load_si256(reinterpret_cast<const __m256i*>(row_to + i + 32)),
                _mm256_load_si256(reinterpret_cast<const __m256i*>(row_from + i + 32)));
            const auto a3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i + 48));
            const auto d3 = _mm256_sub_epi16(
                _mm256_load_si256(reinterpret_cast<const __m256i*>(row_to + i + 48)),
                _mm256_load_si256(reinterpret_cast<const __m256i*>(row_from + i + 48)));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_add_epi16(a0, d0));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 16), _mm256_add_epi16(a1, d1));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 32), _mm256_add_epi16(a2, d2));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 48), _mm256_add_epi16(a3, d3));
        }
    } else {
        for (int i = 0; i < h; i += 64) {
            const auto a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i));
            const auto d0 = _mm256_sub_epi16(
                _mm256_load_si256(reinterpret_cast<const __m256i*>(row_to + i)),
                _mm256_load_si256(reinterpret_cast<const __m256i*>(row_from + i)));
            const auto a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i + 16));
            const auto d1 = _mm256_sub_epi16(
                _mm256_load_si256(reinterpret_cast<const __m256i*>(row_to + i + 16)),
                _mm256_load_si256(reinterpret_cast<const __m256i*>(row_from + i + 16)));
            const auto a2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i + 32));
            const auto d2 = _mm256_sub_epi16(
                _mm256_load_si256(reinterpret_cast<const __m256i*>(row_to + i + 32)),
                _mm256_load_si256(reinterpret_cast<const __m256i*>(row_from + i + 32)));
            const auto a3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i + 48));
            const auto d3 = _mm256_sub_epi16(
                _mm256_load_si256(reinterpret_cast<const __m256i*>(row_to + i + 48)),
                _mm256_load_si256(reinterpret_cast<const __m256i*>(row_from + i + 48)));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_sub_epi16(a0, d0));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 16), _mm256_sub_epi16(a1, d1));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 32), _mm256_sub_epi16(a2, d2));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 48), _mm256_sub_epi16(a3, d3));
        }
    }
#else
    if (add) {
        for (int i = 0; i < h; ++i) dst[i] = int16_t(dst[i] + (row_to[i] - row_from[i]));
    } else {
        for (int i = 0; i < h; ++i) dst[i] = int16_t(dst[i] - (row_to[i] - row_from[i]));
    }
#endif
}

// Single-pass fused move + capture accumulator update to avoid reloading dst.
inline void transfer_cap_vec(int16_t* dst, const int16_t* row_from,
                             const int16_t* row_to, const int16_t* row_cap, bool add, int h) {
#if defined(__AVX512F__) && defined(__AVX512BW__)
    if (add) {
        for (int i = 0; i < h; i += 64) {
            const auto a0 = _mm512_load_si512(dst + i);
            const auto d0 = _mm512_sub_epi16(
                _mm512_sub_epi16(_mm512_load_si512(row_to + i), _mm512_load_si512(row_from + i)),
                _mm512_load_si512(row_cap + i));
            const auto a1 = _mm512_load_si512(dst + i + 32);
            const auto d1 = _mm512_sub_epi16(
                _mm512_sub_epi16(_mm512_load_si512(row_to + i + 32), _mm512_load_si512(row_from + i + 32)),
                _mm512_load_si512(row_cap + i + 32));
            _mm512_store_si512(dst + i, _mm512_add_epi16(a0, d0));
            _mm512_store_si512(dst + i + 32, _mm512_add_epi16(a1, d1));
        }
    } else {
        for (int i = 0; i < h; i += 64) {
            const auto a0 = _mm512_load_si512(dst + i);
            const auto d0 = _mm512_sub_epi16(
                _mm512_sub_epi16(_mm512_load_si512(row_to + i), _mm512_load_si512(row_from + i)),
                _mm512_load_si512(row_cap + i));
            const auto a1 = _mm512_load_si512(dst + i + 32);
            const auto d1 = _mm512_sub_epi16(
                _mm512_sub_epi16(_mm512_load_si512(row_to + i + 32), _mm512_load_si512(row_from + i + 32)),
                _mm512_load_si512(row_cap + i + 32));
            _mm512_store_si512(dst + i, _mm512_sub_epi16(a0, d0));
            _mm512_store_si512(dst + i + 32, _mm512_sub_epi16(a1, d1));
        }
    }
#elif defined(__AVX2__)
    if (add) {
        for (int i = 0; i < h; i += 64) {
            const auto a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i));
            const auto d0 = _mm256_sub_epi16(
                _mm256_sub_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(row_to + i)),
                                 _mm256_load_si256(reinterpret_cast<const __m256i*>(row_from + i))),
                _mm256_load_si256(reinterpret_cast<const __m256i*>(row_cap + i)));
            const auto a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i + 16));
            const auto d1 = _mm256_sub_epi16(
                _mm256_sub_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(row_to + i + 16)),
                                 _mm256_load_si256(reinterpret_cast<const __m256i*>(row_from + i + 16))),
                _mm256_load_si256(reinterpret_cast<const __m256i*>(row_cap + i + 16)));
            const auto a2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i + 32));
            const auto d2 = _mm256_sub_epi16(
                _mm256_sub_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(row_to + i + 32)),
                                 _mm256_load_si256(reinterpret_cast<const __m256i*>(row_from + i + 32))),
                _mm256_load_si256(reinterpret_cast<const __m256i*>(row_cap + i + 32)));
            const auto a3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i + 48));
            const auto d3 = _mm256_sub_epi16(
                _mm256_sub_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(row_to + i + 48)),
                                 _mm256_load_si256(reinterpret_cast<const __m256i*>(row_from + i + 48))),
                _mm256_load_si256(reinterpret_cast<const __m256i*>(row_cap + i + 48)));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_add_epi16(a0, d0));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 16), _mm256_add_epi16(a1, d1));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 32), _mm256_add_epi16(a2, d2));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 48), _mm256_add_epi16(a3, d3));
        }
    } else {
        for (int i = 0; i < h; i += 64) {
            const auto a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i));
            const auto d0 = _mm256_sub_epi16(
                _mm256_sub_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(row_to + i)),
                                 _mm256_load_si256(reinterpret_cast<const __m256i*>(row_from + i))),
                _mm256_load_si256(reinterpret_cast<const __m256i*>(row_cap + i)));
            const auto a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i + 16));
            const auto d1 = _mm256_sub_epi16(
                _mm256_sub_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(row_to + i + 16)),
                                 _mm256_load_si256(reinterpret_cast<const __m256i*>(row_from + i + 16))),
                _mm256_load_si256(reinterpret_cast<const __m256i*>(row_cap + i + 16)));
            const auto a2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i + 32));
            const auto d2 = _mm256_sub_epi16(
                _mm256_sub_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(row_to + i + 32)),
                                 _mm256_load_si256(reinterpret_cast<const __m256i*>(row_from + i + 32))),
                _mm256_load_si256(reinterpret_cast<const __m256i*>(row_cap + i + 32)));
            const auto a3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i + 48));
            const auto d3 = _mm256_sub_epi16(
                _mm256_sub_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(row_to + i + 48)),
                                 _mm256_load_si256(reinterpret_cast<const __m256i*>(row_from + i + 48))),
                _mm256_load_si256(reinterpret_cast<const __m256i*>(row_cap + i + 48)));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_sub_epi16(a0, d0));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 16), _mm256_sub_epi16(a1, d1));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 32), _mm256_sub_epi16(a2, d2));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 48), _mm256_sub_epi16(a3, d3));
        }
    }
#else
    if (add) {
        for (int i = 0; i < h; ++i) dst[i] = int16_t(dst[i] + row_to[i] - row_from[i] - row_cap[i]);
    } else {
        for (int i = 0; i < h; ++i) dst[i] = int16_t(dst[i] - row_to[i] + row_from[i] + row_cap[i]);
    }
#endif
}

// Out-of-place forward accumulator updates (src -> dst in a single pass, zero unmake needed)
template <int LIM>
__attribute__((always_inline)) inline void transfer_vec_to_n(
    int16_t* __restrict dst, const int16_t* __restrict src,
    const int16_t* row_from, const int16_t* row_to) {
#if defined(__AVX512F__) && defined(__AVX512BW__)
    for (int i = 0; i < LIM; i += 64) {
        const auto a0 = _mm512_load_si512(src + i);
        const auto d0 = _mm512_sub_epi16(_mm512_load_si512(row_to + i), _mm512_load_si512(row_from + i));
        const auto a1 = _mm512_load_si512(src + i + 32);
        const auto d1 = _mm512_sub_epi16(_mm512_load_si512(row_to + i + 32), _mm512_load_si512(row_from + i + 32));
        _mm512_store_si512(dst + i, _mm512_add_epi16(a0, d0));
        _mm512_store_si512(dst + i + 32, _mm512_add_epi16(a1, d1));
    }
#elif defined(__AVX2__)
    for (int i = 0; i < LIM; i += 64) {
        const auto a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i));
        const auto d0 = _mm256_sub_epi16(
            _mm256_load_si256(reinterpret_cast<const __m256i*>(row_to + i)),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(row_from + i)));
        const auto a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 16));
        const auto d1 = _mm256_sub_epi16(
            _mm256_load_si256(reinterpret_cast<const __m256i*>(row_to + i + 16)),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(row_from + i + 16)));
        const auto a2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 32));
        const auto d2 = _mm256_sub_epi16(
            _mm256_load_si256(reinterpret_cast<const __m256i*>(row_to + i + 32)),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(row_from + i + 32)));
        const auto a3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 48));
        const auto d3 = _mm256_sub_epi16(
            _mm256_load_si256(reinterpret_cast<const __m256i*>(row_to + i + 48)),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(row_from + i + 48)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_add_epi16(a0, d0));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 16), _mm256_add_epi16(a1, d1));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 32), _mm256_add_epi16(a2, d2));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 48), _mm256_add_epi16(a3, d3));
    }
#else
    for (int i = 0; i < LIM; ++i) dst[i] = int16_t(src[i] + (row_to[i] - row_from[i]));
#endif
}

template <int LIM>
__attribute__((always_inline)) inline void transfer_cap_vec_to_n(
    int16_t* __restrict dst, const int16_t* __restrict src,
    const int16_t* row_from, const int16_t* row_to, const int16_t* row_cap) {
#if defined(__AVX512F__) && defined(__AVX512BW__)
    for (int i = 0; i < LIM; i += 64) {
        const auto a0 = _mm512_load_si512(src + i);
        const auto d0 = _mm512_sub_epi16(
            _mm512_sub_epi16(_mm512_load_si512(row_to + i), _mm512_load_si512(row_from + i)),
            _mm512_load_si512(row_cap + i));
        const auto a1 = _mm512_load_si512(src + i + 32);
        const auto d1 = _mm512_sub_epi16(
            _mm512_sub_epi16(_mm512_load_si512(row_to + i + 32), _mm512_load_si512(row_from + i + 32)),
            _mm512_load_si512(row_cap + i + 32));
        _mm512_store_si512(dst + i, _mm512_add_epi16(a0, d0));
        _mm512_store_si512(dst + i + 32, _mm512_add_epi16(a1, d1));
    }
#elif defined(__AVX2__)
    for (int i = 0; i < LIM; i += 64) {
        const auto a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i));
        const auto d0 = _mm256_sub_epi16(
            _mm256_sub_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(row_to + i)),
                             _mm256_load_si256(reinterpret_cast<const __m256i*>(row_from + i))),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(row_cap + i)));
        const auto a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 16));
        const auto d1 = _mm256_sub_epi16(
            _mm256_sub_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(row_to + i + 16)),
                             _mm256_load_si256(reinterpret_cast<const __m256i*>(row_from + i + 16))),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(row_cap + i + 16)));
        const auto a2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 32));
        const auto d2 = _mm256_sub_epi16(
            _mm256_sub_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(row_to + i + 32)),
                             _mm256_load_si256(reinterpret_cast<const __m256i*>(row_from + i + 32))),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(row_cap + i + 32)));
        const auto a3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 48));
        const auto d3 = _mm256_sub_epi16(
            _mm256_sub_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(row_to + i + 48)),
                             _mm256_load_si256(reinterpret_cast<const __m256i*>(row_from + i + 48))),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(row_cap + i + 48)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_add_epi16(a0, d0));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 16), _mm256_add_epi16(a1, d1));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 32), _mm256_add_epi16(a2, d2));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 48), _mm256_add_epi16(a3, d3));
    }
#else
    for (int i = 0; i < LIM; ++i) dst[i] = int16_t(src[i] + row_to[i] - row_from[i] - row_cap[i]);
#endif
}

template <int LIM>
__attribute__((always_inline)) inline void transfer_castle_vec_to_n(
    int16_t* __restrict dst, const int16_t* __restrict src,
    const int16_t* k_from, const int16_t* k_to,
    const int16_t* r_from, const int16_t* r_to) {
#if defined(__AVX512F__) && defined(__AVX512BW__)
    for (int i = 0; i < LIM; i += 64) {
        const auto a0 = _mm512_load_si512(src + i);
        const auto dk0 = _mm512_sub_epi16(_mm512_load_si512(k_to + i), _mm512_load_si512(k_from + i));
        const auto dr0 = _mm512_sub_epi16(_mm512_load_si512(r_to + i), _mm512_load_si512(r_from + i));
        const auto a1 = _mm512_load_si512(src + i + 32);
        const auto dk1 = _mm512_sub_epi16(_mm512_load_si512(k_to + i + 32), _mm512_load_si512(k_from + i + 32));
        const auto dr1 = _mm512_sub_epi16(_mm512_load_si512(r_to + i + 32), _mm512_load_si512(r_from + i + 32));
        _mm512_store_si512(dst + i, _mm512_add_epi16(a0, _mm512_add_epi16(dk0, dr0)));
        _mm512_store_si512(dst + i + 32, _mm512_add_epi16(a1, _mm512_add_epi16(dk1, dr1)));
    }
#elif defined(__AVX2__)
    for (int i = 0; i < LIM; i += 64) {
        const auto a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i));
        const auto dk0 = _mm256_sub_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(k_to + i)),
                                          _mm256_load_si256(reinterpret_cast<const __m256i*>(k_from + i)));
        const auto dr0 = _mm256_sub_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(r_to + i)),
                                          _mm256_load_si256(reinterpret_cast<const __m256i*>(r_from + i)));
        const auto a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 16));
        const auto dk1 = _mm256_sub_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(k_to + i + 16)),
                                          _mm256_load_si256(reinterpret_cast<const __m256i*>(k_from + i + 16)));
        const auto dr1 = _mm256_sub_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(r_to + i + 16)),
                                          _mm256_load_si256(reinterpret_cast<const __m256i*>(r_from + i + 16)));
        const auto a2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 32));
        const auto dk2 = _mm256_sub_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(k_to + i + 32)),
                                          _mm256_load_si256(reinterpret_cast<const __m256i*>(k_from + i + 32)));
        const auto dr2 = _mm256_sub_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(r_to + i + 32)),
                                          _mm256_load_si256(reinterpret_cast<const __m256i*>(r_from + i + 32)));
        const auto a3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 48));
        const auto dk3 = _mm256_sub_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(k_to + i + 48)),
                                          _mm256_load_si256(reinterpret_cast<const __m256i*>(k_from + i + 48)));
        const auto dr3 = _mm256_sub_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(r_to + i + 48)),
                                          _mm256_load_si256(reinterpret_cast<const __m256i*>(r_from + i + 48)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_add_epi16(a0, _mm256_add_epi16(dk0, dr0)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 16), _mm256_add_epi16(a1, _mm256_add_epi16(dk1, dr1)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 32), _mm256_add_epi16(a2, _mm256_add_epi16(dk2, dr2)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 48), _mm256_add_epi16(a3, _mm256_add_epi16(dk3, dr3)));
    }
#else
    for (int i = 0; i < LIM; ++i) dst[i] = int16_t(src[i] + (k_to[i] - k_from[i]) + (r_to[i] - r_from[i]));
#endif
}

template <bool DUAL_DST, int LIM>
__attribute__((always_inline)) inline void apply_delta_multi_n(
    int16_t* __restrict dst,
    int16_t* __restrict copy_dst,
    const int16_t* const* add_rows, int n_add,
    const int16_t* const* sub_rows, int n_sub) {
#if defined(__AVX512F__) && defined(__AVX512BW__)
    for (int i = 0; i < LIM; i += 256) {
        __m512i a0 = _mm512_load_si512(dst + i + 0);
        __m512i a1 = _mm512_load_si512(dst + i + 32);
        __m512i a2 = _mm512_load_si512(dst + i + 64);
        __m512i a3 = _mm512_load_si512(dst + i + 96);
        __m512i a4 = _mm512_load_si512(dst + i + 128);
        __m512i a5 = _mm512_load_si512(dst + i + 160);
        __m512i a6 = _mm512_load_si512(dst + i + 192);
        __m512i a7 = _mm512_load_si512(dst + i + 224);
        for (int k = 0; k < n_add; ++k) {
            const int16_t* r = add_rows[k] + i;
            a0 = _mm512_add_epi16(a0, _mm512_load_si512(r + 0));
            a1 = _mm512_add_epi16(a1, _mm512_load_si512(r + 32));
            a2 = _mm512_add_epi16(a2, _mm512_load_si512(r + 64));
            a3 = _mm512_add_epi16(a3, _mm512_load_si512(r + 96));
            a4 = _mm512_add_epi16(a4, _mm512_load_si512(r + 128));
            a5 = _mm512_add_epi16(a5, _mm512_load_si512(r + 160));
            a6 = _mm512_add_epi16(a6, _mm512_load_si512(r + 192));
            a7 = _mm512_add_epi16(a7, _mm512_load_si512(r + 224));
        }
        for (int k = 0; k < n_sub; ++k) {
            const int16_t* r = sub_rows[k] + i;
            a0 = _mm512_sub_epi16(a0, _mm512_load_si512(r + 0));
            a1 = _mm512_sub_epi16(a1, _mm512_load_si512(r + 32));
            a2 = _mm512_sub_epi16(a2, _mm512_load_si512(r + 64));
            a3 = _mm512_sub_epi16(a3, _mm512_load_si512(r + 96));
            a4 = _mm512_sub_epi16(a4, _mm512_load_si512(r + 128));
            a5 = _mm512_sub_epi16(a5, _mm512_load_si512(r + 160));
            a6 = _mm512_sub_epi16(a6, _mm512_load_si512(r + 192));
            a7 = _mm512_sub_epi16(a7, _mm512_load_si512(r + 224));
        }
        _mm512_store_si512(dst + i + 0,   a0); _mm512_store_si512(dst + i + 32,  a1);
        _mm512_store_si512(dst + i + 64,  a2); _mm512_store_si512(dst + i + 96,  a3);
        _mm512_store_si512(dst + i + 128, a4); _mm512_store_si512(dst + i + 160, a5);
        _mm512_store_si512(dst + i + 192, a6); _mm512_store_si512(dst + i + 224, a7);
        if constexpr (DUAL_DST) {
            _mm512_store_si512(copy_dst + i + 0,   a0); _mm512_store_si512(copy_dst + i + 32,  a1);
            _mm512_store_si512(copy_dst + i + 64,  a2); _mm512_store_si512(copy_dst + i + 96,  a3);
            _mm512_store_si512(copy_dst + i + 128, a4); _mm512_store_si512(copy_dst + i + 160, a5);
            _mm512_store_si512(copy_dst + i + 192, a6); _mm512_store_si512(copy_dst + i + 224, a7);
        }
    }
#elif defined(__AVX2__)
    for (int i = 0; i < LIM; i += 128) {
        __m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i + 0));
        __m256i a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i + 16));
        __m256i a2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i + 32));
        __m256i a3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i + 48));
        __m256i a4 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i + 64));
        __m256i a5 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i + 80));
        __m256i a6 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i + 96));
        __m256i a7 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i + 112));
        for (int k = 0; k < n_add; ++k) {
            const int16_t* r = add_rows[k] + i;
            a0 = _mm256_add_epi16(a0, _mm256_load_si256(reinterpret_cast<const __m256i*>(r + 0)));
            a1 = _mm256_add_epi16(a1, _mm256_load_si256(reinterpret_cast<const __m256i*>(r + 16)));
            a2 = _mm256_add_epi16(a2, _mm256_load_si256(reinterpret_cast<const __m256i*>(r + 32)));
            a3 = _mm256_add_epi16(a3, _mm256_load_si256(reinterpret_cast<const __m256i*>(r + 48)));
            a4 = _mm256_add_epi16(a4, _mm256_load_si256(reinterpret_cast<const __m256i*>(r + 64)));
            a5 = _mm256_add_epi16(a5, _mm256_load_si256(reinterpret_cast<const __m256i*>(r + 80)));
            a6 = _mm256_add_epi16(a6, _mm256_load_si256(reinterpret_cast<const __m256i*>(r + 96)));
            a7 = _mm256_add_epi16(a7, _mm256_load_si256(reinterpret_cast<const __m256i*>(r + 112)));
        }
        for (int k = 0; k < n_sub; ++k) {
            const int16_t* r = sub_rows[k] + i;
            a0 = _mm256_sub_epi16(a0, _mm256_load_si256(reinterpret_cast<const __m256i*>(r + 0)));
            a1 = _mm256_sub_epi16(a1, _mm256_load_si256(reinterpret_cast<const __m256i*>(r + 16)));
            a2 = _mm256_sub_epi16(a2, _mm256_load_si256(reinterpret_cast<const __m256i*>(r + 32)));
            a3 = _mm256_sub_epi16(a3, _mm256_load_si256(reinterpret_cast<const __m256i*>(r + 48)));
            a4 = _mm256_sub_epi16(a4, _mm256_load_si256(reinterpret_cast<const __m256i*>(r + 64)));
            a5 = _mm256_sub_epi16(a5, _mm256_load_si256(reinterpret_cast<const __m256i*>(r + 80)));
            a6 = _mm256_sub_epi16(a6, _mm256_load_si256(reinterpret_cast<const __m256i*>(r + 96)));
            a7 = _mm256_sub_epi16(a7, _mm256_load_si256(reinterpret_cast<const __m256i*>(r + 112)));
        }
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 0),   a0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 16),  a1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 32),  a2);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 48),  a3);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 64),  a4);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 80),  a5);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 96),  a6);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 112), a7);
        if constexpr (DUAL_DST) {
            _mm256_store_si256(reinterpret_cast<__m256i*>(copy_dst + i + 0),   a0);
            _mm256_store_si256(reinterpret_cast<__m256i*>(copy_dst + i + 16),  a1);
            _mm256_store_si256(reinterpret_cast<__m256i*>(copy_dst + i + 32),  a2);
            _mm256_store_si256(reinterpret_cast<__m256i*>(copy_dst + i + 48),  a3);
            _mm256_store_si256(reinterpret_cast<__m256i*>(copy_dst + i + 64),  a4);
            _mm256_store_si256(reinterpret_cast<__m256i*>(copy_dst + i + 80),  a5);
            _mm256_store_si256(reinterpret_cast<__m256i*>(copy_dst + i + 96),  a6);
            _mm256_store_si256(reinterpret_cast<__m256i*>(copy_dst + i + 112), a7);
        }
    }
#else
    for (int i = 0; i < LIM; ++i) {
        int v = dst[i];
        for (int k = 0; k < n_add; ++k) v += add_rows[k][i];
        for (int k = 0; k < n_sub; ++k) v -= sub_rows[k][i];
        dst[i] = int16_t(v);
        if constexpr (DUAL_DST) copy_dst[i] = int16_t(v);
    }
#endif
}

enum AccState : uint8_t {
    ACC_COMPUTED = 0,
    ACC_NEED_UPDATE = 1,
    ACC_NEED_REFRESH = 2
};

template <int MAX_H>
struct alignas(64) AccumulatorT {
    alignas(64) int16_t vals[2][MAX_H]{};
    alignas(32) int32_t psqt[2][OUTPUT_BUCKETS]{};
    int ksq[2]{4, 60};
    int bucket[2]{-1, -1};
    int hmirror[2]{0, 0};
    bool side_dirty[2]{true, true};
    uint8_t state[2]{ACC_NEED_REFRESH, ACC_NEED_REFRESH};
    core::Move move{};
    int16_t moved = 0;
    int16_t captured = 0;
    uint64_t revision = 0;

    bool current() const {
        return runtime().loaded && revision == runtime().revision;
    }

    template <int H_DIM>
    __attribute__((always_inline)) void apply_step_pov_dim(int pov, const AccumulatorT& prev, const Weights& w) {
        const int bk = bucket[pov];
        const int hm = hmirror[pov];
        int16_t* __restrict dst = vals[pov];
        const int16_t* __restrict src = prev.vals[pov];
        const int mv = moved;
        const int cap = captured;
        const bool do_psqt = w.has_psqt;
        if (!move.promo && move.flags == core::MOVE_NORMAL) {
            const int f_from = feature_index(pov, bk, hm, mv, move.from);
            const int f_to = feature_index(pov, bk, hm, mv, move.to);
            if (!cap) {
                transfer_vec_to_n<H_DIM>(dst, src, w.row(f_from), w.row(f_to));
                if (do_psqt) psqt_transfer_to(psqt[pov], prev.psqt[pov], w.psqt_row(f_from), w.psqt_row(f_to));
            } else {
                const int f_cap = feature_index(pov, bk, hm, cap, move.to);
                transfer_cap_vec_to_n<H_DIM>(dst, src, w.row(f_from), w.row(f_to), w.row(f_cap));
                if (do_psqt) psqt_transfer_cap_to(psqt[pov], prev.psqt[pov], w.psqt_row(f_from), w.psqt_row(f_to), w.psqt_row(f_cap));
            }
        } else if (move.flags == core::MOVE_CASTLE_KING || move.flags == core::MOVE_CASTLE_QUEEN) {
            const bool wh = mv > 0;
            const int rank = wh ? 0 : 56;
            const int rfrom = rank + (move.flags == core::MOVE_CASTLE_KING ? 7 : 0);
            const int rto = rank + (move.flags == core::MOVE_CASTLE_KING ? 5 : 3);
            const int rook_piece = wh ? core::ROOK : -core::ROOK;
            const int fk_from = feature_index(pov, bk, hm, mv, move.from);
            const int fk_to = feature_index(pov, bk, hm, mv, move.to);
            const int fr_from = feature_index(pov, bk, hm, rook_piece, rfrom);
            const int fr_to = feature_index(pov, bk, hm, rook_piece, rto);
            transfer_castle_vec_to_n<H_DIM>(dst, src, w.row(fk_from), w.row(fk_to), w.row(fr_from), w.row(fr_to));
            if (do_psqt) psqt_transfer_castle_to(psqt[pov], prev.psqt[pov], w.psqt_row(fk_from), w.psqt_row(fk_to), w.psqt_row(fr_from), w.psqt_row(fr_to));
        } else {
            const bool wh = mv > 0;
            const int placed = move.promo ? (wh ? int(move.promo) : -int(move.promo)) : mv;
            const int f_from = feature_index(pov, bk, hm, mv, move.from);
            const int f_to = feature_index(pov, bk, hm, placed, move.to);
            if (!cap) {
                transfer_vec_to_n<H_DIM>(dst, src, w.row(f_from), w.row(f_to));
                if (do_psqt) psqt_transfer_to(psqt[pov], prev.psqt[pov], w.psqt_row(f_from), w.psqt_row(f_to));
            } else {
                const int cap_sq = (move.flags == core::MOVE_EN_PASSANT) ? (move.to + (wh ? -8 : 8)) : move.to;
                const int f_cap = feature_index(pov, bk, hm, cap, cap_sq);
                transfer_cap_vec_to_n<H_DIM>(dst, src, w.row(f_from), w.row(f_to), w.row(f_cap));
                if (do_psqt) psqt_transfer_cap_to(psqt[pov], prev.psqt[pov], w.psqt_row(f_from), w.psqt_row(f_to), w.psqt_row(f_cap));
            }
        }
        state[pov] = ACC_COMPUTED;
        side_dirty[pov] = false;
    }

    __attribute__((always_inline)) void apply_step_pov(int pov, const AccumulatorT& prev, const Weights& w) {
        if constexpr (MAX_H == LEGACY_HIDDEN) {
            apply_step_pov_dim<LEGACY_HIDDEN>(pov, prev, w);
        } else {
            if (__builtin_expect(w.active_hidden == HIDDEN, 1)) {
                apply_step_pov_dim<HIDDEN>(pov, prev, w);
            } else if (w.active_hidden == DEEP_BASE_HIDDEN) {
                apply_step_pov_dim<DEEP_BASE_HIDDEN>(pov, prev, w);
            } else {
                apply_step_pov_dim<LEGACY_HIDDEN>(pov, prev, w);
            }
        }
    }

    void refresh_pov(int pov, const core::Board& b, const Weights& w, FinnyTableT<MAX_H>& finny) {
        if (!w.loaded) { side_dirty[pov] = true; state[pov] = ACC_NEED_REFRESH; revision = 0; return; }
        const int h = (MAX_H == LEGACY_HIDDEN) ? LEGACY_HIDDEN : w.active_hidden;
        const int king_sq = (b.king_sq[pov] >= 0 && b.king_sq[pov] < 64) ? b.king_sq[pov] : (pov == 0 ? 4 : 60);
        const int bk = compute_bucket(pov, king_sq, w);
        const int hm = compute_hmirror(pov, king_sq);
        ksq[pov] = king_sq;
        bucket[pov] = bk;
        hmirror[pov] = hm;

        FinnyEntryT<MAX_H>& fe = finny.entries[pov][bk][hm ? 1 : 0];
        if (fe.revision != w.revision) {
            std::memcpy(fe.acc, w.ft_biases, size_t(h) * sizeof(int16_t));
            std::memset(fe.psqt, 0, sizeof(fe.psqt));
            std::memset(fe.by_plane, 0, sizeof(fe.by_plane));
            fe.revision = w.revision;
        }

        const int16_t* adds[64];
        const int16_t* subs[64];
        const int32_t* padds[64];
        const int32_t* psubs[64];
        const bool do_psqt = w.has_psqt;
        int na = 0, ns = 0;
        for (int side = 0; side < 2; ++side) {
            for (int type = core::PAWN; type <= core::KING; ++type) {
                const int p_idx = side * 6 + (type - 1);
                const int piece = (side == 0) ? type : -type;
                const uint64_t cur = b.occupied[side] & b.by_type[type];
                const uint64_t prev = fe.by_plane[p_idx];
                if (cur == prev) continue;

                uint64_t removed = prev & ~cur;
                while (removed) {
                    const int sq = __builtin_ctzll(removed);
                    removed &= removed - 1;
                    const int f = feature_index(pov, bk, hm, piece, sq);
                    subs[ns] = w.row(f);
                    if (do_psqt) psubs[ns] = w.psqt_row(f);
                    ++ns;
                }
                uint64_t added = cur & ~prev;
                while (added) {
                    const int sq = __builtin_ctzll(added);
                    added &= added - 1;
                    const int f = feature_index(pov, bk, hm, piece, sq);
                    adds[na] = w.row(f);
                    if (do_psqt) padds[na] = w.psqt_row(f);
                    ++na;
                }
                fe.by_plane[p_idx] = cur;
            }
        }
        if (na || ns) {
            if constexpr (MAX_H == LEGACY_HIDDEN) {
                apply_delta_multi_n<true, LEGACY_HIDDEN>(fe.acc, vals[pov], adds, na, subs, ns);
            } else {
                if (__builtin_expect(h == HIDDEN, 1)) {
                    apply_delta_multi_n<true, HIDDEN>(fe.acc, vals[pov], adds, na, subs, ns);
                } else if (h == DEEP_BASE_HIDDEN) {
                    apply_delta_multi_n<true, DEEP_BASE_HIDDEN>(fe.acc, vals[pov], adds, na, subs, ns);
                } else {
                    apply_delta_multi_n<true, LEGACY_HIDDEN>(fe.acc, vals[pov], adds, na, subs, ns);
                }
            }
            if (do_psqt) {
                apply_psqt_delta_multi<true>(fe.psqt, psqt[pov], padds, na, psubs, ns);
            }
        } else {
            std::memcpy(vals[pov], fe.acc, size_t(h) * sizeof(int16_t));
            if (do_psqt) std::memcpy(psqt[pov], fe.psqt, sizeof(fe.psqt));
        }
        side_dirty[pov] = false;
        state[pov] = ACC_COMPUTED;
        revision = w.revision;
    }

    void refresh_pov(int pov, const core::Board& b) {
        refresh_pov(pov, b, runtime(), worker_finny<0, MAX_H>());
    }

    void refresh(const core::Board& b, const Weights& w, FinnyTableT<MAX_H>& finny) {
        if (!w.loaded) {
            side_dirty[0] = side_dirty[1] = true;
            state[0] = state[1] = ACC_NEED_REFRESH;
            revision = 0;
            return;
        }
        refresh_pov(0, b, w, finny);
        refresh_pov(1, b, w, finny);
    }

    void refresh(const core::Board& b) {
        refresh(b, runtime(), worker_finny<0, MAX_H>());
    }

    void change(int piece, int sq, int direction) {
        if (!piece || !current()) return;
        const auto& w = runtime();
        const int h = w.active_hidden;
        const int type = std::abs(piece);
        if (type == core::KING) {
            const int pov = (piece > 0) ? 0 : 1;
            const int opp = pov ^ 1;
            side_dirty[pov] = true;
            if (!side_dirty[opp]) {
                const int f = feature_index(opp, bucket[opp], hmirror[opp], piece, sq);
                add_vec(vals[opp], w.row(f), direction > 0, h);
                if (w.has_psqt) psqt_add_vec(psqt[opp], w.psqt_row(f), direction > 0);
            }
            return;
        }
        const bool add = (direction > 0);
        for (int pov = 0; pov < 2; ++pov) {
            if (side_dirty[pov]) continue;
            const int f = feature_index(pov, bucket[pov], hmirror[pov], piece, sq);
            add_vec(vals[pov], w.row(f), add, h);
            if (w.has_psqt) psqt_add_vec(psqt[pov], w.psqt_row(f), add);
        }
    }

    void transfer(int piece, int from, int to, int direction) {
        if (!piece || !current()) return;
        const auto& w = runtime();
        const int h = w.active_hidden;
        const int type = std::abs(piece);
        if (type == core::KING) {
            const int pov = (piece > 0) ? 0 : 1;
            const int opp = pov ^ 1;
            if (!side_dirty[opp]) {
                const int ff = feature_index(opp, bucket[opp], hmirror[opp], piece, from);
                const int ft = feature_index(opp, bucket[opp], hmirror[opp], piece, to);
                transfer_vec(vals[opp], w.row(ff), w.row(ft), direction > 0, h);
                if (w.has_psqt) {
                    psqt_add_vec(psqt[opp], w.psqt_row(ft), direction > 0);
                    psqt_add_vec(psqt[opp], w.psqt_row(ff), !(direction > 0));
                }
            }
            const int new_ksq = (direction > 0) ? to : from;
            ksq[pov] = new_ksq;
            const int nb = compute_bucket(pov, new_ksq);
            const int nh = compute_hmirror(pov, new_ksq);
            if (nb != bucket[pov] || nh != hmirror[pov]) {
                side_dirty[pov] = true;
            } else if (!side_dirty[pov]) {
                const int ff = feature_index(pov, bucket[pov], hmirror[pov], piece, from);
                const int ft = feature_index(pov, bucket[pov], hmirror[pov], piece, to);
                transfer_vec(vals[pov], w.row(ff), w.row(ft), direction > 0, h);
                if (w.has_psqt) {
                    psqt_add_vec(psqt[pov], w.psqt_row(ft), direction > 0);
                    psqt_add_vec(psqt[pov], w.psqt_row(ff), !(direction > 0));
                }
            }
            return;
        }
        const bool add = (direction > 0);
        for (int pov = 0; pov < 2; ++pov) {
            if (side_dirty[pov]) continue;
            const int ff = feature_index(pov, bucket[pov], hmirror[pov], piece, from);
            const int ft = feature_index(pov, bucket[pov], hmirror[pov], piece, to);
            transfer_vec(vals[pov], w.row(ff), w.row(ft), add, h);
            if (w.has_psqt) {
                psqt_add_vec(psqt[pov], w.psqt_row(ft), add);
                psqt_add_vec(psqt[pov], w.psqt_row(ff), !add);
            }
        }
    }

    void transfer_and_remove(int piece, int from, int to, int captured, int cap_sq, int direction) {
        if (!piece || !captured || !current()) return;
        if (std::abs(piece) == core::KING) {
            transfer(piece, from, to, direction);
            change(captured, cap_sq, -direction);
            return;
        }
        const auto& w = runtime();
        const int h = w.active_hidden;
        const bool add = (direction > 0);
        for (int pov = 0; pov < 2; ++pov) {
            if (side_dirty[pov]) continue;
            const int ff = feature_index(pov, bucket[pov], hmirror[pov], piece, from);
            const int ft = feature_index(pov, bucket[pov], hmirror[pov], piece, to);
            const int fc = feature_index(pov, bucket[pov], hmirror[pov], captured, cap_sq);
            transfer_cap_vec(vals[pov], w.row(ff), w.row(ft), w.row(fc), add, h);
            if (w.has_psqt) {
                psqt_add_vec(psqt[pov], w.psqt_row(ft), add);
                psqt_add_vec(psqt[pov], w.psqt_row(ff), !add);
                psqt_add_vec(psqt[pov], w.psqt_row(fc), !add);
            }
        }
    }

#if defined(__AVX2__)
    __attribute__((always_inline)) static inline __m256i maddub8_add(__m256i acc, __m256i u8a, __m256i s8b, __m256i ones) {
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
        (void)ones;
        return _mm256_dpbusd_epi32(acc, u8a, s8b);
#elif defined(__AVXVNNI__)
        (void)ones;
        return _mm256_dpbusd_avx_epi32(acc, u8a, s8b);
#else
        return _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(u8a, s8b), ones));
#endif
    }

    template <int OUT_GROUPS, bool APPLY_SCRELU, int K_BLOCKS, bool SHIFT6 = true>
    __attribute__((always_inline)) static inline void dense_groups_i8_avx2_from_nz(
        const uint16_t* __restrict nz_k, const int32_t* __restrict nz_v, int nnz,
        const int8_t* __restrict w_packed, const int32_t* __restrict bias, void* __restrict out) {
        const __m256i zero = _mm256_setzero_si256();
        const __m256i ones = _mm256_set1_epi16(1);
        const __m256i max127 = _mm256_set1_epi16(QA_V2);
        for (int g = 0; g < OUT_GROUPS; ++g) {
            const int8_t* wg = w_packed + size_t(g) * (size_t(K_BLOCKS) * 256);
            __m256i acc0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(bias + g * 64 + 0));
            __m256i acc1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(bias + g * 64 + 8));
            __m256i acc2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(bias + g * 64 + 16));
            __m256i acc3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(bias + g * 64 + 24));
            __m256i acc4 = _mm256_load_si256(reinterpret_cast<const __m256i*>(bias + g * 64 + 32));
            __m256i acc5 = _mm256_load_si256(reinterpret_cast<const __m256i*>(bias + g * 64 + 40));
            __m256i acc6 = _mm256_load_si256(reinterpret_cast<const __m256i*>(bias + g * 64 + 48));
            __m256i acc7 = _mm256_load_si256(reinterpret_cast<const __m256i*>(bias + g * 64 + 56));
            for (int m = 0; m < nnz; ++m) {
                if constexpr (K_BLOCKS > 64) {
                    const char* pf = reinterpret_cast<const char*>(wg + size_t(nz_k[m + 2]) * 256);
                    _mm_prefetch(pf, _MM_HINT_T0);
                    _mm_prefetch(pf + 128, _MM_HINT_T0);
                }
                const __m256i vx = _mm256_set1_epi32(nz_v[m]);
                const __m256i* wp = reinterpret_cast<const __m256i*>(wg + size_t(nz_k[m]) * 256);
                acc0 = maddub8_add(acc0, vx, _mm256_load_si256(wp + 0), ones);
                acc1 = maddub8_add(acc1, vx, _mm256_load_si256(wp + 1), ones);
                acc2 = maddub8_add(acc2, vx, _mm256_load_si256(wp + 2), ones);
                acc3 = maddub8_add(acc3, vx, _mm256_load_si256(wp + 3), ones);
                acc4 = maddub8_add(acc4, vx, _mm256_load_si256(wp + 4), ones);
                acc5 = maddub8_add(acc5, vx, _mm256_load_si256(wp + 5), ones);
                acc6 = maddub8_add(acc6, vx, _mm256_load_si256(wp + 6), ones);
                acc7 = maddub8_add(acc7, vx, _mm256_load_si256(wp + 7), ones);
            }
            const __m256i s0 = SHIFT6 ? _mm256_srai_epi32(acc0, 6) : acc0;
            const __m256i s1 = SHIFT6 ? _mm256_srai_epi32(acc1, 6) : acc1;
            const __m256i s2 = SHIFT6 ? _mm256_srai_epi32(acc2, 6) : acc2;
            const __m256i s3 = SHIFT6 ? _mm256_srai_epi32(acc3, 6) : acc3;
            const __m256i s4 = SHIFT6 ? _mm256_srai_epi32(acc4, 6) : acc4;
            const __m256i s5 = SHIFT6 ? _mm256_srai_epi32(acc5, 6) : acc5;
            const __m256i s6 = SHIFT6 ? _mm256_srai_epi32(acc6, 6) : acc6;
            const __m256i s7 = SHIFT6 ? _mm256_srai_epi32(acc7, 6) : acc7;
            if constexpr (APPLY_SCRELU) {
                auto pack_screlu32 = [&](__m256i a, __m256i b, __m256i c, __m256i d) __attribute__((always_inline)) {
                    const __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(a, b), 0xD8);
                    const __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(c, d), 0xD8);
                    const __m256i v0 = _mm256_max_epi16(zero, _mm256_min_epi16(max127, p01));
                    const __m256i v1 = _mm256_max_epi16(zero, _mm256_min_epi16(max127, p23));
                    const __m256i q0 = _mm256_srli_epi16(_mm256_mullo_epi16(v0, v0), 7);
                    const __m256i q1 = _mm256_srli_epi16(_mm256_mullo_epi16(v1, v1), 7);
                    return _mm256_permute4x64_epi64(_mm256_packus_epi16(q0, q1), 0xD8);
                };
                uint8_t* o = static_cast<uint8_t*>(out) + g * 64;
                _mm256_store_si256(reinterpret_cast<__m256i*>(o + 0),  pack_screlu32(s0, s1, s2, s3));
                _mm256_store_si256(reinterpret_cast<__m256i*>(o + 32), pack_screlu32(s4, s5, s6, s7));
            } else {
                int32_t* o = static_cast<int32_t*>(out) + g * 64;
                _mm256_store_si256(reinterpret_cast<__m256i*>(o + 0),  s0);
                _mm256_store_si256(reinterpret_cast<__m256i*>(o + 8),  s1);
                _mm256_store_si256(reinterpret_cast<__m256i*>(o + 16), s2);
                _mm256_store_si256(reinterpret_cast<__m256i*>(o + 24), s3);
                _mm256_store_si256(reinterpret_cast<__m256i*>(o + 32), s4);
                _mm256_store_si256(reinterpret_cast<__m256i*>(o + 40), s5);
                _mm256_store_si256(reinterpret_cast<__m256i*>(o + 48), s6);
                _mm256_store_si256(reinterpret_cast<__m256i*>(o + 56), s7);
            }
        }
    }

    template <bool APPLY_SCRELU, int K_BLOCKS>
    __attribute__((always_inline)) static inline void dense_256_i8_avx2_from_nz(
        const uint16_t* __restrict nz_k, const int32_t* __restrict nz_v, int nnz,
        const int8_t* __restrict w_packed, const int32_t* __restrict bias, void* __restrict out) {
        dense_groups_i8_avx2_from_nz<DEEP_DIM / 64, APPLY_SCRELU, K_BLOCKS>(nz_k, nz_v, nnz, w_packed, bias, out);
    }

    template <int OUT_GROUPS, bool APPLY_SCRELU, int IN_DIM, bool SHIFT6 = true>
    __attribute__((always_inline)) static inline void dense_groups_i8_avx2(
        const uint8_t* __restrict x_u8, const int8_t* __restrict w_packed,
        const int32_t* __restrict bias, void* __restrict out) {
        constexpr int K_BLOCKS = IN_DIM / 4;
        uint16_t nz_k[K_BLOCKS + 4];
        int32_t nz_v[K_BLOCKS + 4];
        int nnz = 0;
        const int32_t* x32 = reinterpret_cast<const int32_t*>(x_u8);
        for (int k8 = 0; k8 < K_BLOCKS; k8 += 8) {
            const __m256i v256 = _mm256_load_si256(reinterpret_cast<const __m256i*>(x32 + k8));
            if (_mm256_testz_si256(v256, v256)) continue;
            for (int b = 0; b < 8; ++b) {
                const int32_t v = x32[k8 + b];
                nz_k[nnz] = static_cast<uint16_t>(k8 + b);
                nz_v[nnz] = v;
                nnz += (v != 0);
            }
        }
        nz_k[nnz] = nz_k[nnz + 1] = 0;
        dense_groups_i8_avx2_from_nz<OUT_GROUPS, APPLY_SCRELU, K_BLOCKS, SHIFT6>(nz_k, nz_v, nnz, w_packed, bias, out);
    }

    template <bool APPLY_SCRELU, int IN_DIM>
    __attribute__((always_inline)) static inline void dense_256_i8_avx2(
        const uint8_t* __restrict x_u8, const int8_t* __restrict w_packed,
        const int32_t* __restrict bias, void* __restrict out) {
        dense_groups_i8_avx2<DEEP_DIM / 64, APPLY_SCRELU, IN_DIM>(x_u8, w_packed, bias, out);
    }

    static inline int64_t eval_screlu_avx2_exact(const int16_t* const persp[2], const int16_t* out_w) {
        const __m256i zero = _mm256_setzero_si256();
        const __m256i max_qa = _mm256_set1_epi16(QA);
        __m256i acc0 = zero, acc1 = zero, acc2 = zero, acc3 = zero;
        for (int p = 0; p < 2; ++p) {
            const int16_t* a = persp[p];
            const int16_t* wt = out_w + p * LEGACY_HIDDEN;
            for (int i = 0; i < LEGACY_HIDDEN; i += 64) {
                const __m256i v0 = _mm256_max_epi16(zero, _mm256_min_epi16(max_qa, _mm256_load_si256(reinterpret_cast<const __m256i*>(a + i))));
                const __m256i v1 = _mm256_max_epi16(zero, _mm256_min_epi16(max_qa, _mm256_load_si256(reinterpret_cast<const __m256i*>(a + i + 16))));
                const __m256i v2 = _mm256_max_epi16(zero, _mm256_min_epi16(max_qa, _mm256_load_si256(reinterpret_cast<const __m256i*>(a + i + 32))));
                const __m256i v3 = _mm256_max_epi16(zero, _mm256_min_epi16(max_qa, _mm256_load_si256(reinterpret_cast<const __m256i*>(a + i + 48))));
                const __m256i p0 = _mm256_madd_epi16(_mm256_mullo_epi16(v0, v0), _mm256_load_si256(reinterpret_cast<const __m256i*>(wt + i)));
                const __m256i p1 = _mm256_madd_epi16(_mm256_mullo_epi16(v1, v1), _mm256_load_si256(reinterpret_cast<const __m256i*>(wt + i + 16)));
                const __m256i p2 = _mm256_madd_epi16(_mm256_mullo_epi16(v2, v2), _mm256_load_si256(reinterpret_cast<const __m256i*>(wt + i + 32)));
                const __m256i p3 = _mm256_madd_epi16(_mm256_mullo_epi16(v3, v3), _mm256_load_si256(reinterpret_cast<const __m256i*>(wt + i + 48)));
                // Safe 32-bit pairwise sum: |p0 + p1| <= 4 * 181^2 * 16000 = 2.097e9 < INT32_MAX.
                const __m256i sum01 = _mm256_add_epi32(p0, p1);
                const __m256i sum23 = _mm256_add_epi32(p2, p3);
                const __m256i s01 = _mm256_srai_epi32(sum01, 31);
                const __m256i s23 = _mm256_srai_epi32(sum23, 31);
                acc0 = _mm256_add_epi64(acc0, _mm256_unpacklo_epi32(sum01, s01));
                acc1 = _mm256_add_epi64(acc1, _mm256_unpackhi_epi32(sum01, s01));
                acc2 = _mm256_add_epi64(acc2, _mm256_unpacklo_epi32(sum23, s23));
                acc3 = _mm256_add_epi64(acc3, _mm256_unpackhi_epi32(sum23, s23));
            }
        }
        int64_t lanes[4];
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(lanes),
                            _mm256_add_epi64(_mm256_add_epi64(acc0, acc1), _mm256_add_epi64(acc2, acc3)));
        return (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    }
#endif

    static inline int evaluate_deep_impl(const int16_t* const persp[2], int out_bucket, const Weights& w,
                                         int64_t psqt_diff, int16_t* out_y256 = nullptr) {
        const auto& dw = *w.deep;
        alignas(64) uint8_t x_u8[DEEP_DIM];
        alignas(64) uint8_t r1_u8[DEEP_DIM];
        alignas(64) int32_t r2_i32[DEEP_DIM];

#if defined(__AVX2__)
        constexpr int FC1_K_BLOCKS = (2 * DEEP_BASE_HIDDEN) / 4;
        uint16_t fc1_nz_k[FC1_K_BLOCKS + 4];
        int32_t fc1_nz_v[FC1_K_BLOCKS + 4];
        int fc1_nnz = 0;
        alignas(32) int32_t blk[8];
        const __m256i zero = _mm256_setzero_si256();
        const __m256i max127 = _mm256_set1_epi16(QA_V2);
        for (int p = 0; p < 2; ++p) {
            const int16_t* a = persp[p];
            const int base_k = p * (DEEP_BASE_HIDDEN / 4);
            for (int i = 0; i < DEEP_BASE_HIDDEN; i += 32) {
                const __m256i a0 = _mm256_max_epi16(zero, _mm256_min_epi16(max127, _mm256_load_si256(reinterpret_cast<const __m256i*>(a + i))));
                const __m256i a1 = _mm256_max_epi16(zero, _mm256_min_epi16(max127, _mm256_load_si256(reinterpret_cast<const __m256i*>(a + i + 16))));
                const __m256i s0 = _mm256_srli_epi16(_mm256_mullo_epi16(a0, a0), 7);
                const __m256i s1 = _mm256_srli_epi16(_mm256_mullo_epi16(a1, a1), 7);
                const __m256i packed = _mm256_permute4x64_epi64(_mm256_packus_epi16(s0, s1), 0xD8);
                if (_mm256_testz_si256(packed, packed)) continue;
                _mm256_store_si256(reinterpret_cast<__m256i*>(blk), packed);
                const int k8 = base_k + (i >> 2);
                for (int b = 0; b < 8; ++b) {
                    const int32_t v = blk[b];
                    fc1_nz_k[fc1_nnz] = static_cast<uint16_t>(k8 + b);
                    fc1_nz_v[fc1_nnz] = v;
                    fc1_nnz += (v != 0);
                }
            }
        }
        fc1_nz_k[fc1_nnz] = fc1_nz_k[fc1_nnz + 1] = 0;
        dense_256_i8_avx2_from_nz<true, FC1_K_BLOCKS>(fc1_nz_k, fc1_nz_v, fc1_nnz, dw.fc1_w_packed.data(), dw.fc1_b, x_u8);
        dense_256_i8_avx2<true, DEEP_DIM>(x_u8, dw.res1_w_packed.data(), dw.res1_b, r1_u8);
        dense_256_i8_avx2<false, DEEP_DIM>(r1_u8, dw.res2_w_packed.data(), dw.res2_b, r2_i32);

        const __m256i lo_y = _mm256_set1_epi32(-4096);
        const __m256i hi_y = _mm256_set1_epi32(4096);
        __m256i oacc0 = zero, oacc1 = zero;
        for (int j = 0; j < DEEP_DIM; j += 16) {
            const __m128i xu_lo = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(x_u8 + j));
            const __m128i xu_hi = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(x_u8 + j + 8));
            const __m256i s_lo = _mm256_add_epi32(_mm256_cvtepu8_epi32(xu_lo), _mm256_load_si256(reinterpret_cast<const __m256i*>(r2_i32 + j)));
            const __m256i s_hi = _mm256_add_epi32(_mm256_cvtepu8_epi32(xu_hi), _mm256_load_si256(reinterpret_cast<const __m256i*>(r2_i32 + j + 8)));
            const __m256i c_lo = _mm256_max_epi32(lo_y, _mm256_min_epi32(hi_y, s_lo));
            const __m256i c_hi = _mm256_max_epi32(lo_y, _mm256_min_epi32(hi_y, s_hi));
            const __m256i yv = _mm256_permute4x64_epi64(_mm256_packs_epi32(c_lo, c_hi), 0xD8);
            if (out_y256) _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_y256 + j), yv);
            const __m256i ow = _mm256_load_si256(reinterpret_cast<const __m256i*>(dw.out_w[out_bucket] + j));
            const __m256i prod = _mm256_madd_epi16(yv, ow);
            const __m256i sgn = _mm256_srai_epi32(prod, 31);
            oacc0 = _mm256_add_epi64(oacc0, _mm256_unpacklo_epi32(prod, sgn));
            oacc1 = _mm256_add_epi64(oacc1, _mm256_unpackhi_epi32(prod, sgn));
        }
        alignas(32) int64_t lanes[4];
        _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), _mm256_add_epi64(oacc0, oacc1));
        const int64_t total = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]) + dw.out_b[out_bucket];
#else
        alignas(64) uint8_t ft_u8[2 * DEEP_BASE_HIDDEN];
        alignas(64) int16_t y_i16[DEEP_DIM];
        for (int p = 0; p < 2; ++p) {
            const int16_t* a = persp[p];
            for (int i = 0; i < DEEP_BASE_HIDDEN; ++i) {
                const int v = std::clamp<int>(a[i], 0, QA_V2);
                ft_u8[p * DEEP_BASE_HIDDEN + i] = static_cast<uint8_t>((v * v) >> 7);
            }
        }
        auto scalar_dense = [](const uint8_t* x, const int8_t* wp, const int32_t* b, int in_dim, int32_t* dst) {
            const int k_blocks = in_dim / 4;
            for (int g = 0; g < DEEP_DIM / 64; ++g) {
                for (int r = 0; r < 8; ++r) {
                    for (int l = 0; l < 8; ++l) {
                        const int o = g * 64 + r * 8 + l;
                        int32_t acc = b[o];
                        for (int k = 0; k < k_blocks; ++k) {
                            const int8_t* wptr = wp + (size_t(g) * k_blocks + k) * 256 + (r * 8 + l) * 4;
                            for (int j = 0; j < 4; ++j) {
                                acc += int32_t(x[4 * k + j]) * int32_t(wptr[j]);
                            }
                        }
                        dst[o] = acc >> 6;
                    }
                }
            }
        };
        alignas(64) int32_t tmp_i32[DEEP_DIM];
        scalar_dense(ft_u8, dw.fc1_w_packed.data(), dw.fc1_b, 2 * DEEP_BASE_HIDDEN, tmp_i32);
        for (int j = 0; j < DEEP_DIM; ++j) {
            const int v = std::clamp<int>(tmp_i32[j], 0, QA_V2);
            x_u8[j] = static_cast<uint8_t>((v * v) >> 7);
        }
        scalar_dense(x_u8, dw.res1_w_packed.data(), dw.res1_b, DEEP_DIM, tmp_i32);
        for (int j = 0; j < DEEP_DIM; ++j) {
            const int v = std::clamp<int>(tmp_i32[j], 0, QA_V2);
            r1_u8[j] = static_cast<uint8_t>((v * v) >> 7);
        }
        scalar_dense(r1_u8, dw.res2_w_packed.data(), dw.res2_b, DEEP_DIM, r2_i32);
        int64_t total = dw.out_b[out_bucket];
        for (int j = 0; j < DEEP_DIM; ++j) {
            y_i16[j] = static_cast<int16_t>(std::clamp<int32_t>(int32_t(x_u8[j]) + r2_i32[j], -4096, 4096));
            if (out_y256) out_y256[j] = y_i16[j];
            total += int64_t(y_i16[j]) * int64_t(dw.out_w[out_bucket][j]);
        }
#endif
        int64_t cp = (total * SCALE) / DENOM_V2;
        if (w.has_psqt) cp += (psqt_diff >> 7);
        return std::clamp<int>(static_cast<int>(cp), -28000, 28000);
    }

    template <int H_DIM>
    static inline int evaluate_compact_dim(const int16_t* const persp[2], int out_bucket, const Weights& w, int64_t psqt_diff) {
        const auto& cb = *w.compact;
        alignas(32) uint8_t h1_u8[COMPACT_L1];
        alignas(32) uint8_t h2_u8[COMPACT_L2];

#if defined(__AVX2__)
        constexpr int FC1_K_BLOCKS = (2 * H_DIM) / 4;
        uint16_t fc1_nz_k[FC1_K_BLOCKS + 4];
        int32_t fc1_nz_v[FC1_K_BLOCKS + 4];
        int fc1_nnz = 0;
        alignas(32) int32_t blk[8];
        const __m256i zero = _mm256_setzero_si256();
        const __m256i ones = _mm256_set1_epi16(1);
        const __m256i max127 = _mm256_set1_epi16(QA_V2);

        for (int p = 0; p < 2; ++p) {
            const int16_t* a = persp[p];
            const int base_k = p * (H_DIM / 4);
            for (int i = 0; i < H_DIM; i += 32) {
                const __m256i a0 = _mm256_max_epi16(zero, _mm256_min_epi16(max127, _mm256_load_si256(reinterpret_cast<const __m256i*>(a + i))));
                const __m256i a1 = _mm256_max_epi16(zero, _mm256_min_epi16(max127, _mm256_load_si256(reinterpret_cast<const __m256i*>(a + i + 16))));
                const __m256i s0 = _mm256_srli_epi16(_mm256_mullo_epi16(a0, a0), 7);
                const __m256i s1 = _mm256_srli_epi16(_mm256_mullo_epi16(a1, a1), 7);
                const __m256i packed = _mm256_permute4x64_epi64(_mm256_packus_epi16(s0, s1), 0xD8);
                if (_mm256_testz_si256(packed, packed)) continue;
                _mm256_store_si256(reinterpret_cast<__m256i*>(blk), packed);
                const int k8 = base_k + (i >> 2);
                for (int b = 0; b < 8; ++b) {
                    const int32_t v = blk[b];
                    fc1_nz_k[fc1_nnz] = static_cast<uint16_t>(k8 + b);
                    fc1_nz_v[fc1_nnz] = v;
                    fc1_nnz += (v != 0);
                }
            }
        }
        fc1_nz_k[fc1_nnz] = fc1_nz_k[fc1_nnz + 1] = 0;

        auto pack_screlu32 = [&](__m256i a, __m256i b, __m256i c, __m256i d) __attribute__((always_inline)) {
            const __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(a, b), 0xD8);
            const __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(c, d), 0xD8);
            const __m256i v0 = _mm256_max_epi16(zero, _mm256_min_epi16(max127, p01));
            const __m256i v1 = _mm256_max_epi16(zero, _mm256_min_epi16(max127, p23));
            const __m256i q0 = _mm256_srli_epi16(_mm256_mullo_epi16(v0, v0), 7);
            const __m256i q1 = _mm256_srli_epi16(_mm256_mullo_epi16(v1, v1), 7);
            return _mm256_permute4x64_epi64(_mm256_packus_epi16(q0, q1), 0xD8);
        };

        // Layer 1: (2*H_DIM) -> 32 (4 YMM accumulators, single 128B chunk per nz block)
        {
            const int8_t* wg = cb.fc1_w_packed[out_bucket].data();
            const int32_t* b1 = cb.fc1_b[out_bucket];
            __m256i acc0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(b1 + 0));
            __m256i acc1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(b1 + 8));
            __m256i acc2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(b1 + 16));
            __m256i acc3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(b1 + 24));
            for (int m = 0; m < fc1_nnz; ++m) {
                const char* pf = reinterpret_cast<const char*>(wg + size_t(fc1_nz_k[m + 2]) * 128);
                _mm_prefetch(pf, _MM_HINT_T0);
                _mm_prefetch(pf + 64, _MM_HINT_T0);
                const __m256i vx = _mm256_set1_epi32(fc1_nz_v[m]);
                const __m256i* wp = reinterpret_cast<const __m256i*>(wg + size_t(fc1_nz_k[m]) * 128);
                acc0 = maddub8_add(acc0, vx, _mm256_load_si256(wp + 0), ones);
                acc1 = maddub8_add(acc1, vx, _mm256_load_si256(wp + 1), ones);
                acc2 = maddub8_add(acc2, vx, _mm256_load_si256(wp + 2), ones);
                acc3 = maddub8_add(acc3, vx, _mm256_load_si256(wp + 3), ones);
            }
            const __m256i h1_vec = pack_screlu32(
                _mm256_srai_epi32(acc0, 6), _mm256_srai_epi32(acc1, 6),
                _mm256_srai_epi32(acc2, 6), _mm256_srai_epi32(acc3, 6));
            _mm256_store_si256(reinterpret_cast<__m256i*>(h1_u8), h1_vec);
        }

        // Layer 2: 32 -> 32 (8 k-blocks directly)
        {
            const int8_t* wg2 = cb.fc2_w_packed[out_bucket].data();
            const int32_t* b2 = cb.fc2_b[out_bucket];
            const int32_t* h1_32 = reinterpret_cast<const int32_t*>(h1_u8);
            __m256i acc0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(b2 + 0));
            __m256i acc1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(b2 + 8));
            __m256i acc2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(b2 + 16));
            __m256i acc3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(b2 + 24));
            for (int k = 0; k < COMPACT_L1 / 4; ++k) {
                const int32_t v = h1_32[k];
                if (!v) continue;
                const __m256i vx = _mm256_set1_epi32(v);
                const __m256i* wp = reinterpret_cast<const __m256i*>(wg2 + size_t(k) * 128);
                acc0 = maddub8_add(acc0, vx, _mm256_load_si256(wp + 0), ones);
                acc1 = maddub8_add(acc1, vx, _mm256_load_si256(wp + 1), ones);
                acc2 = maddub8_add(acc2, vx, _mm256_load_si256(wp + 2), ones);
                acc3 = maddub8_add(acc3, vx, _mm256_load_si256(wp + 3), ones);
            }
            const __m256i h2_vec = pack_screlu32(
                _mm256_srai_epi32(acc0, 6), _mm256_srai_epi32(acc1, 6),
                _mm256_srai_epi32(acc2, 6), _mm256_srai_epi32(acc3, 6));
            _mm256_store_si256(reinterpret_cast<__m256i*>(h2_u8), h2_vec);
        }

        // Output: concat(h1, h2) [64] -> 1
        const int16_t* ow = cb.out_w[out_bucket];
        const __m256i y0 = _mm256_cvtepu8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(h1_u8 + 0)));
        const __m256i y1 = _mm256_cvtepu8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(h1_u8 + 16)));
        const __m256i y2 = _mm256_cvtepu8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(h2_u8 + 0)));
        const __m256i y3 = _mm256_cvtepu8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(h2_u8 + 16)));
        const __m256i p01 = _mm256_add_epi32(
            _mm256_madd_epi16(y0, _mm256_load_si256(reinterpret_cast<const __m256i*>(ow + 0))),
            _mm256_madd_epi16(y1, _mm256_load_si256(reinterpret_cast<const __m256i*>(ow + 16))));
        const __m256i p23 = _mm256_add_epi32(
            _mm256_madd_epi16(y2, _mm256_load_si256(reinterpret_cast<const __m256i*>(ow + 32))),
            _mm256_madd_epi16(y3, _mm256_load_si256(reinterpret_cast<const __m256i*>(ow + 48))));
        const __m256i sum32 = _mm256_add_epi32(p01, p23);
        const __m256i sgn = _mm256_srai_epi32(sum32, 31);
        const __m256i sum64 = _mm256_add_epi64(_mm256_unpacklo_epi32(sum32, sgn), _mm256_unpackhi_epi32(sum32, sgn));
        alignas(32) int64_t lanes[4];
        _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), sum64);
        const int64_t total = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]) + cb.out_b[out_bucket];
#else
        alignas(64) uint8_t ft_u8[2 * H_DIM];
        for (int p = 0; p < 2; ++p) {
            const int16_t* a = persp[p];
            for (int i = 0; i < H_DIM; ++i) {
                const int v = std::clamp<int>(a[i], 0, QA_V2);
                ft_u8[p * H_DIM + i] = static_cast<uint8_t>((v * v) >> 7);
            }
        }
        auto scalar_32 = [](const uint8_t* x, const int8_t* wp, const int32_t* b, int out_d, int in_d, uint8_t* dst) {
            const int k_blocks = in_d / 4;
            for (int o = 0; o < out_d; ++o) {
                const int r = o >> 3, l = o & 7;
                int32_t acc = b[o];
                for (int k = 0; k < k_blocks; ++k) {
                    const int8_t* wptr = wp + size_t(k) * 128 + (r * 8 + l) * 4;
                    for (int j = 0; j < 4; ++j) acc += int32_t(x[4 * k + j]) * int32_t(wptr[j]);
                }
                const int v = std::clamp<int>(acc >> 6, 0, QA_V2);
                dst[o] = static_cast<uint8_t>((v * v) >> 7);
            }
        };
        scalar_32(ft_u8, cb.fc1_w_packed[out_bucket].data(), cb.fc1_b[out_bucket], COMPACT_L1, 2 * H_DIM, h1_u8);
        scalar_32(h1_u8, cb.fc2_w_packed[out_bucket].data(), cb.fc2_b[out_bucket], COMPACT_L2, COMPACT_L1, h2_u8);
        int64_t total = cb.out_b[out_bucket];
        for (int j = 0; j < COMPACT_L1; ++j) total += int64_t(h1_u8[j]) * cb.out_w[out_bucket][j];
        for (int j = 0; j < COMPACT_L2; ++j) total += int64_t(h2_u8[j]) * cb.out_w[out_bucket][COMPACT_L1 + j];
#endif
        int64_t cp = (total * SCALE) / DENOM_V2 + (psqt_diff >> 7);
        return std::clamp<int>(static_cast<int>(cp), -28000, 28000);
    }

    static inline int evaluate_compact_impl(const int16_t* const persp[2], int out_bucket, const Weights& w, int64_t psqt_diff) {
        if (__builtin_expect(w.active_hidden == HIDDEN, 1)) {
            return evaluate_compact_dim<HIDDEN>(persp, out_bucket, w, psqt_diff);
        }
        return evaluate_compact_dim<DEEP_BASE_HIDDEN>(persp, out_bucket, w, psqt_diff);
    }

    int evaluate(bool white_to_move, int piece_count, const Weights& w) const {
        if (!w.loaded) return 0;
        const int out_bucket = std::clamp((piece_count - 2) / 4, 0, OUTPUT_BUCKETS - 1);
        const int stm = white_to_move ? 0 : 1;
        const int nstm = stm ^ 1;
        const int16_t* persp[2] = {vals[stm], vals[nstm]};
        const int64_t psqt_diff = w.has_psqt
            ? (int64_t(psqt[stm][out_bucket]) - int64_t(psqt[nstm][out_bucket]))
            : 0;

        if constexpr (MAX_H == HIDDEN) {
            if (w.is_deep) {
                if (w.compact) return evaluate_compact_impl(persp, out_bucket, w, psqt_diff);
                if (w.deep) return evaluate_deep_impl(persp, out_bucket, w, psqt_diff);
            }
        }

        int64_t total = 0;
#if defined(__AVX512F__) && defined(__AVX512BW__)
        const __m512i zero512 = _mm512_setzero_si512();
        const __m512i max_qa512 = _mm512_set1_epi16(QA);
#if defined(__AVX512VNNI__)
        if (w.out_weights_vnni_safe[out_bucket]) {
            __m512i acc0 = zero512, acc1 = zero512;
            for (int p = 0; p < 2; ++p) {
                const int16_t* a = persp[p];
                const int16_t* wt = w.out_weights[out_bucket] + p * LEGACY_HIDDEN;
#if defined(__GNUC__) && !defined(__clang__) && !defined(__AVXVNNI__)
#pragma GCC unroll 1
#endif
                for (int i = 0; i < LEGACY_HIDDEN; i += 64) {
                    const __m512i v0 = _mm512_max_epi16(zero512, _mm512_min_epi16(max_qa512, _mm512_load_si512(a + i)));
                    const __m512i v1 = _mm512_max_epi16(zero512, _mm512_min_epi16(max_qa512, _mm512_load_si512(a + i + 32)));
                    acc0 = _mm512_dpwssd_epi32(acc0, _mm512_mullo_epi16(v0, v0), _mm512_load_si512(wt + i));
                    acc1 = _mm512_dpwssd_epi32(acc1, _mm512_mullo_epi16(v1, v1), _mm512_load_si512(wt + i + 32));
                }
            }
            const __m512i sum32 = _mm512_add_epi32(acc0, acc1);
            const __m512i sum64 = _mm512_add_epi64(
                _mm512_cvtepi32_epi64(_mm512_castsi512_si256(sum32)),
                _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(sum32, 1)));
            const __m256i red = _mm256_add_epi64(_mm512_castsi512_si256(sum64), _mm512_extracti64x4_epi64(sum64, 1));
            alignas(32) int64_t lanes[4];
            _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), red);
            total = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
        } else
#endif
        {
            __m512i sum64 = zero512;
            for (int p = 0; p < 2; ++p) {
                const int16_t* a = persp[p];
                const int16_t* wt = w.out_weights[out_bucket] + p * LEGACY_HIDDEN;
#if defined(__GNUC__) && !defined(__clang__) && !defined(__AVXVNNI__)
#pragma GCC unroll 1
#endif
                for (int i = 0; i < LEGACY_HIDDEN; i += 64) {
                    const __m512i v0 = _mm512_max_epi16(zero512, _mm512_min_epi16(max_qa512, _mm512_load_si512(a + i)));
                    const __m512i v1 = _mm512_max_epi16(zero512, _mm512_min_epi16(max_qa512, _mm512_load_si512(a + i + 32)));
                    const __m512i p0 = _mm512_madd_epi16(_mm512_mullo_epi16(v0, v0), _mm512_load_si512(wt + i));
                    const __m512i p1 = _mm512_madd_epi16(_mm512_mullo_epi16(v1, v1), _mm512_load_si512(wt + i + 32));
                    const __m512i s = _mm512_add_epi32(p0, p1);
                    sum64 = _mm512_add_epi64(sum64, _mm512_cvtepi32_epi64(_mm512_castsi512_si256(s)));
                    sum64 = _mm512_add_epi64(sum64, _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(s, 1)));
                }
            }
            const __m256i red = _mm256_add_epi64(_mm512_castsi512_si256(sum64), _mm512_extracti64x4_epi64(sum64, 1));
            alignas(32) int64_t lanes[4];
            _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), red);
            total = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
        }
#elif defined(__AVX2__)
        if (w.out_weights_vnni_safe[out_bucket]) {
            const __m256i zero = _mm256_setzero_si256();
            const __m256i max_qa = _mm256_set1_epi16(QA);
            __m256i acc0 = zero, acc1 = zero, acc2 = zero, acc3 = zero;
            auto madd_step = [](__m256i acc, __m256i v, const int16_t* wt_ptr) __attribute__((always_inline)) {
                const __m256i sq = _mm256_mullo_epi16(v, v);
                const __m256i ww = _mm256_load_si256(reinterpret_cast<const __m256i*>(wt_ptr));
#if defined(__AVXVNNI__)
                return _mm256_dpwssd_avx_epi32(acc, sq, ww);
#else
                return _mm256_add_epi32(acc, _mm256_madd_epi16(sq, ww));
#endif
            };
            for (int p = 0; p < 2; ++p) {
                const int16_t* a = persp[p];
                const int16_t* wt = w.out_weights[out_bucket] + p * LEGACY_HIDDEN;
#if defined(__GNUC__) && !defined(__clang__) && !defined(__AVXVNNI__)
#pragma GCC unroll 1
#endif
                for (int i = 0; i < LEGACY_HIDDEN; i += 64) {
                    const __m256i v0 = _mm256_max_epi16(zero, _mm256_min_epi16(max_qa, _mm256_load_si256(reinterpret_cast<const __m256i*>(a + i))));
                    const __m256i v1 = _mm256_max_epi16(zero, _mm256_min_epi16(max_qa, _mm256_load_si256(reinterpret_cast<const __m256i*>(a + i + 16))));
                    const __m256i v2 = _mm256_max_epi16(zero, _mm256_min_epi16(max_qa, _mm256_load_si256(reinterpret_cast<const __m256i*>(a + i + 32))));
                    const __m256i v3 = _mm256_max_epi16(zero, _mm256_min_epi16(max_qa, _mm256_load_si256(reinterpret_cast<const __m256i*>(a + i + 48))));
                    acc0 = madd_step(acc0, v0, wt + i);
                    acc1 = madd_step(acc1, v1, wt + i + 16);
                    acc2 = madd_step(acc2, v2, wt + i + 32);
                    acc3 = madd_step(acc3, v3, wt + i + 48);
                }
            }
            const __m256i sum32 = _mm256_add_epi32(_mm256_add_epi32(acc0, acc1), _mm256_add_epi32(acc2, acc3));
            const __m256i total64 = _mm256_add_epi64(
                _mm256_cvtepi32_epi64(_mm256_castsi256_si128(sum32)),
                _mm256_cvtepi32_epi64(_mm256_extracti128_si256(sum32, 1)));
            alignas(32) int64_t lanes[4];
            _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), total64);
            total = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
        } else {
            total = eval_screlu_avx2_exact(persp, w.out_weights[out_bucket]);
        }
#else
        for (int p = 0; p < 2; ++p) {
            const int16_t* a = persp[p];
            const int16_t* wt = w.out_weights[out_bucket] + p * LEGACY_HIDDEN;
            for (int i = 0; i < LEGACY_HIDDEN; ++i) {
                const int64_t v = std::clamp<int>(a[i], 0, QA);
                total += (v * v) * wt[i];
            }
        }
#endif
        total += w.out_biases[out_bucket];
        int64_t cp = (total * SCALE) / DENOM;
        if (w.has_psqt) cp += (psqt_diff >> 7);
        return std::clamp<int>(static_cast<int>(cp), -28000, 28000);
    }

    int evaluate(bool white_to_move, int piece_count) const {
        return evaluate(white_to_move, piece_count, runtime());
    }

    int evaluate_ex(bool white_to_move, int piece_count, int16_t* out_y256) const {
        const auto& w = runtime();
        if (!w.loaded) return 0;
        if constexpr (MAX_H == HIDDEN) {
            if (w.is_deep && w.deep) {
                const int out_bucket = std::clamp((piece_count - 2) / 4, 0, OUTPUT_BUCKETS - 1);
                const int stm = white_to_move ? 0 : 1;
                const int nstm = stm ^ 1;
                const int16_t* persp[2] = {vals[stm], vals[nstm]};
                const int64_t psqt_diff = w.has_psqt
                    ? (int64_t(psqt[stm][out_bucket]) - int64_t(psqt[nstm][out_bucket]))
                    : 0;
                return evaluate_deep_impl(persp, out_bucket, w, psqt_diff, out_y256);
            }
        }
        return evaluate(white_to_move, piece_count, w);
    }

    // Timeline 6 v2 (Con duong A): Zero-Tax Q/K MoveHead directly on SmallAccumulator (LEGACY_HIDDEN=512, QA=181)
    void eval_unified_policy_qk(
        bool white_to_move, int castling_rights, const UnifiedPolicyWeights& up,
        float* __restrict q_out, float* __restrict k_out) const {
        const int stm = white_to_move ? 0 : 1;
        const int nstm = stm ^ 1;
        const int16_t* persp[2] = {vals[stm], vals[nstm]};

        alignas(64) int32_t eff_b1[UPOL_L1];
        std::memcpy(eff_b1, up.fc1_b, sizeof(eff_b1));
        const int c_us_k = white_to_move ? (castling_rights & 1) : (castling_rights & 4);
        const int c_us_q = white_to_move ? (castling_rights & 2) : (castling_rights & 8);
        const int c_op_k = white_to_move ? (castling_rights & 4) : (castling_rights & 1);
        const int c_op_q = white_to_move ? (castling_rights & 8) : (castling_rights & 2);
        auto add_cb = [&](int bit_idx) {
            for (int o = 0; o < UPOL_L1; ++o) eff_b1[o] += up.castling_b[bit_idx][o];
        };
        if (c_us_k) add_cb(0);
        if (c_us_q) add_cb(1);
        if (c_op_k) add_cb(2);
        if (c_op_q) add_cb(3);

        alignas(64) static constexpr int32_t ZERO_BIAS[UPOL_QK_OUT]{};
        alignas(64) uint8_t h1_u8[UPOL_L1];
        alignas(64) uint8_t h2_u8[UPOL_L2];
        alignas(64) int32_t q_i32[UPOL_QK_OUT];
        alignas(64) int32_t k_i32[UPOL_QK_OUT];

#if defined(__AVX2__)
        constexpr int FC1_K_BLOCKS = (2 * LEGACY_HIDDEN) / 4; // 256
        uint16_t fc1_nz_k[FC1_K_BLOCKS + 4];
        int32_t fc1_nz_v[FC1_K_BLOCKS + 4];
        int fc1_nnz = 0;
        alignas(32) int32_t blk[8];
        const __m256i zero = _mm256_setzero_si256();
        const __m256i max_qa = _mm256_set1_epi16(QA);
        for (int p = 0; p < 2; ++p) {
            const int16_t* a = persp[p];
            const int base_k = p * (LEGACY_HIDDEN / 4);
            for (int i = 0; i < LEGACY_HIDDEN; i += 32) {
                const __m256i a0 = _mm256_max_epi16(zero, _mm256_min_epi16(max_qa, _mm256_load_si256(reinterpret_cast<const __m256i*>(a + i))));
                const __m256i a1 = _mm256_max_epi16(zero, _mm256_min_epi16(max_qa, _mm256_load_si256(reinterpret_cast<const __m256i*>(a + i + 16))));
                const __m256i s0 = _mm256_srli_epi16(_mm256_mullo_epi16(a0, a0), 8);
                const __m256i s1 = _mm256_srli_epi16(_mm256_mullo_epi16(a1, a1), 8);
                const __m256i packed = _mm256_permute4x64_epi64(_mm256_packus_epi16(s0, s1), 0xD8);
                if (_mm256_testz_si256(packed, packed)) continue;
                _mm256_store_si256(reinterpret_cast<__m256i*>(blk), packed);
                const int k8 = base_k + (i >> 2);
                for (int b = 0; b < 8; ++b) {
                    const int32_t v = blk[b];
                    fc1_nz_k[fc1_nnz] = static_cast<uint16_t>(k8 + b);
                    fc1_nz_v[fc1_nnz] = v;
                    fc1_nnz += (v != 0);
                }
            }
        }
        fc1_nz_k[fc1_nnz] = fc1_nz_k[fc1_nnz + 1] = 0;
        dense_groups_i8_avx2_from_nz<UPOL_L1 / 64, true, FC1_K_BLOCKS, true>(
            fc1_nz_k, fc1_nz_v, fc1_nnz, up.fc1_w_packed.data(), eff_b1, h1_u8);
        dense_groups_i8_avx2<UPOL_L2 / 64, true, UPOL_L1, true>(
            h1_u8, up.fc2_w_packed.data(), up.fc2_b, h2_u8);

        constexpr int QK_K_BLOCKS = UPOL_L2 / 4; // 64
        uint16_t h2_nz_k[QK_K_BLOCKS + 4];
        int32_t h2_nz_v[QK_K_BLOCKS + 4];
        int h2_nnz = 0;
        const int32_t* h2_32 = reinterpret_cast<const int32_t*>(h2_u8);
        for (int k8 = 0; k8 < QK_K_BLOCKS; k8 += 8) {
            const __m256i v256 = _mm256_load_si256(reinterpret_cast<const __m256i*>(h2_32 + k8));
            if (_mm256_testz_si256(v256, v256)) continue;
            for (int b = 0; b < 8; ++b) {
                const int32_t v = h2_32[k8 + b];
                h2_nz_k[h2_nnz] = static_cast<uint16_t>(k8 + b);
                h2_nz_v[h2_nnz] = v;
                h2_nnz += (v != 0);
            }
        }
        h2_nz_k[h2_nnz] = h2_nz_k[h2_nnz + 1] = 0;
        dense_groups_i8_avx2_from_nz<UPOL_QK_OUT / 64, false, QK_K_BLOCKS, false>(
            h2_nz_k, h2_nz_v, h2_nnz, up.q_w_packed.data(), ZERO_BIAS, q_i32);
        dense_groups_i8_avx2_from_nz<UPOL_QK_OUT / 64, false, QK_K_BLOCKS, false>(
            h2_nz_k, h2_nz_v, h2_nnz, up.k_w_packed.data(), ZERO_BIAS, k_i32);

        const __m256 vscale = _mm256_set1_ps(up.inv_qk_scale);
        for (int i = 0; i < UPOL_QK_OUT; i += 8) {
            const __m256 qf = _mm256_cvtepi32_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(q_i32 + i)));
            const __m256 kf = _mm256_cvtepi32_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(k_i32 + i)));
            _mm256_storeu_ps(q_out + i, _mm256_add_ps(_mm256_mul_ps(qf, vscale), _mm256_load_ps(up.q_b + i)));
            _mm256_storeu_ps(k_out + i, _mm256_add_ps(_mm256_mul_ps(kf, vscale), _mm256_load_ps(up.k_b + i)));
        }
#else
        alignas(64) uint8_t ft_u8[2 * LEGACY_HIDDEN];
        for (int p = 0; p < 2; ++p) {
            const int16_t* a = persp[p];
            for (int i = 0; i < LEGACY_HIDDEN; ++i) {
                const int v = std::clamp<int>(a[i], 0, QA);
                ft_u8[p * LEGACY_HIDDEN + i] = static_cast<uint8_t>((v * v) >> 8);
            }
        }
        auto scalar_groups = [](const uint8_t* x, const int8_t* wp, const int32_t* b,
                                int out_d, int in_d, bool screlu, bool shift6, void* dst) {
            const int k_blocks = in_d / 4;
            const int groups = out_d / 64;
            for (int g = 0; g < groups; ++g) {
                for (int r = 0; r < 8; ++r) {
                    for (int l = 0; l < 8; ++l) {
                        const int o = g * 64 + r * 8 + l;
                        int32_t acc = b ? b[o] : 0;
                        for (int k = 0; k < k_blocks; ++k) {
                            const int8_t* wptr = wp + (size_t(g) * k_blocks + k) * 256 + (r * 8 + l) * 4;
                            for (int j = 0; j < 4; ++j) acc += int32_t(x[4 * k + j]) * int32_t(wptr[j]);
                        }
                        if (shift6) acc >>= 6;
                        if (screlu) {
                            const int v = std::clamp<int>(acc, 0, QA_V2);
                            static_cast<uint8_t*>(dst)[o] = static_cast<uint8_t>((v * v) >> 7);
                        } else {
                            static_cast<int32_t*>(dst)[o] = acc;
                        }
                    }
                }
            }
        };
        scalar_groups(ft_u8, up.fc1_w_packed.data(), eff_b1, UPOL_L1, 2 * LEGACY_HIDDEN, true, true, h1_u8);
        scalar_groups(h1_u8, up.fc2_w_packed.data(), up.fc2_b, UPOL_L2, UPOL_L1, true, true, h2_u8);
        scalar_groups(h2_u8, up.q_w_packed.data(), ZERO_BIAS, UPOL_QK_OUT, UPOL_L2, false, false, q_i32);
        scalar_groups(h2_u8, up.k_w_packed.data(), ZERO_BIAS, UPOL_QK_OUT, UPOL_L2, false, false, k_i32);
        for (int i = 0; i < UPOL_QK_OUT; ++i) {
            q_out[i] = static_cast<float>(q_i32[i]) * up.inv_qk_scale + up.q_b[i];
            k_out[i] = static_cast<float>(k_i32[i]) * up.inv_qk_scale + up.k_b[i];
        }
#endif
    }
};

__attribute__((always_inline)) inline float score_unified_policy_move(
    int stm_idx, const float* __restrict q_buf, const float* __restrict k_buf, const UnifiedPolicyWeights& up) {
    const float* qr = q_buf + ((stm_idx >> 6) & 63) * UPOL_HEAD_DIM;
    const float* kr = k_buf + (stm_idx & 63) * UPOL_HEAD_DIM;
    float dot = 0.0f;
#if defined(__AVX2__)
    const __m256 q0 = _mm256_loadu_ps(qr + 0);
    const __m256 q1 = _mm256_loadu_ps(qr + 8);
    const __m256 k0 = _mm256_loadu_ps(kr + 0);
    const __m256 k1 = _mm256_loadu_ps(kr + 8);
#if defined(__FMA__)
    const __m256 s = _mm256_fmadd_ps(q1, k1, _mm256_mul_ps(q0, k0));
#else
    const __m256 s = _mm256_add_ps(_mm256_mul_ps(q0, k0), _mm256_mul_ps(q1, k1));
#endif
    const __m128 hi = _mm256_extractf128_ps(s, 1);
    const __m128 lo = _mm256_castps256_ps128(s);
    __m128 sum128 = _mm_add_ps(lo, hi);
    sum128 = _mm_hadd_ps(sum128, sum128);
    sum128 = _mm_hadd_ps(sum128, sum128);
    dot = _mm_cvtss_f32(sum128);
#else
    for (int i = 0; i < UPOL_HEAD_DIM; ++i) dot += qr[i] * kr[i];
#endif
    return dot * up.inv_sqrt_d + up.b_move[stm_idx];
}

using Accumulator = AccumulatorT<HIDDEN>;
using SmallAccumulator = AccumulatorT<LEGACY_HIDDEN>;

static constexpr int ACC_STACK_SIZE = core::MAX_PLY + 64;

template <int MAX_H>
struct alignas(64) AccumulatorStackPoolT {
    static constexpr int POOL_SLOTS = 4;
    alignas(64) AccumulatorT<MAX_H> stacks[POOL_SLOTS][ACC_STACK_SIZE];
    uint32_t in_use_mask = 0;

    AccumulatorT<MAX_H>* acquire(int& slot_out) {
        const uint32_t free_mask = ~in_use_mask & ((1u << POOL_SLOTS) - 1u);
        if (__builtin_expect(free_mask != 0, 1)) {
            const int s = __builtin_ctz(free_mask);
            in_use_mask |= (1u << s);
            slot_out = s;
            return stacks[s];
        }
        slot_out = -1;
        return new AccumulatorT<MAX_H>[ACC_STACK_SIZE];
    }

    void release(AccumulatorT<MAX_H>* ptr, int slot) {
        if (!ptr) return;
        if (__builtin_expect(slot >= 0 && slot < POOL_SLOTS, 1)) {
            in_use_mask &= ~(1u << slot);
        } else {
            delete[] ptr;
        }
    }
};

using AccumulatorStackPool = AccumulatorStackPoolT<HIDDEN>;

template <int MAX_H>
inline void destroy_acc_pool_t(void* p) {
    delete static_cast<AccumulatorStackPoolT<MAX_H>*>(p);
}

template <int ID, int MAX_H = HIDDEN>
inline pthread_key_t acc_pool_pthread_key() {
    struct KeyHolder {
        pthread_key_t key{};
        bool valid = false;
        KeyHolder() { valid = (pthread_key_create(&key, destroy_acc_pool_t<MAX_H>) == 0); }
        ~KeyHolder() { if (valid) pthread_key_delete(key); }
    };
    static KeyHolder holder;
    return holder.key;
}

template <int ID = 0, int MAX_H = HIDDEN>
inline AccumulatorStackPoolT<MAX_H>& worker_acc_pool() {
    static thread_local AccumulatorStackPoolT<MAX_H>* tls_pool_ptr = nullptr;
    if (__builtin_expect(tls_pool_ptr != nullptr, 1)) return *tls_pool_ptr;
    const pthread_key_t key = acc_pool_pthread_key<ID, MAX_H>();
    auto* pool = static_cast<AccumulatorStackPoolT<MAX_H>*>(pthread_getspecific(key));
    if (!pool) {
        pool = new AccumulatorStackPoolT<MAX_H>();
        pthread_setspecific(key, pool);
    }
    tls_pool_ptr = pool;
    return *pool;
}

// Simple material + symmetric PST fallback used only if PNNUE binary is not yet loaded
inline int evaluate_fallback(const int board[64], bool white_to_move) {
    static constexpr int MAT[7] = {0, 100, 320, 330, 500, 900, 0};
    static constexpr int CENTER[64] = {
         0,  2,  4,  6,  6,  4,  2,  0,
         2,  6,  8, 10, 10,  8,  6,  2,
         4,  8, 14, 18, 18, 14,  8,  4,
         6, 10, 18, 24, 24, 18, 10,  6,
         6, 10, 18, 24, 24, 18, 10,  6,
         4,  8, 14, 18, 18, 14,  8,  4,
         2,  6,  8, 10, 10,  8,  6,  2,
         0,  2,  4,  6,  6,  4,  2,  0
    };
    int score_white = 0;
    for (int sq = 0; sq < 64; ++sq) {
        const int p = board[sq];
        if (!p) continue;
        const int t = std::abs(p);
        const int bonus = (t >= 2 && t <= 4) ? CENTER[sq] : 0;
        const int val = MAT[t] + bonus;
        score_white += (p > 0) ? val : -val;
    }
    score_white += white_to_move ? 15 : -15;
    return white_to_move ? score_white : -score_white;
}

} // namespace pure_nnue
