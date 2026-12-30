#pragma once
#include "board.h"
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>
#include <immintrin.h>

namespace tesla_wave {
constexpr int LANES=128,FIELD_SCALE=256,HEAD_SCALE=16,HEAD_BOUND=25600;
constexpr int DC_LANES=5,DC_BOUND=200000,V4_BUCKETS=512;
constexpr int V5_BUCKETS=32,V5_OUT_BUCKETS=8;
constexpr int V6_BUCKETS=32,V6_OUT_BUCKETS=16,V6_HARMONICS=32;
constexpr int V6_LANES=256,V6_COH_LANES=128,V6_COH_HALF=64,V6_RECT_LANES=128,V6_RECT_MAX=2048;
constexpr int MAX_WAVE_LANES=V6_LANES;
constexpr size_t LEGACY_PAYLOAD=6*64*128*2+2*128*2+2*64*2+8;
constexpr size_t PAYLOAD=LEGACY_PAYLOAD+2*DC_LANES*2;
constexpr size_t V4_FEATURE_ELEMENTS=size_t(V4_BUCKETS)*2*6*64*LANES;
constexpr size_t V4_PAYLOAD=V4_FEATURE_ELEMENTS*2+2*128*2+2*64*2+8+2*DC_LANES*2;
constexpr size_t V5_FEATURE_ELEMENTS=size_t(V5_BUCKETS)*2*6*64*LANES;
constexpr size_t V5_PAYLOAD=V5_FEATURE_ELEMENTS*2+V5_OUT_BUCKETS*(128+64+64)*2+V5_OUT_BUCKETS*4+V5_OUT_BUCKETS*DC_LANES*4;
constexpr size_t V6_FEATURE_ELEMENTS=size_t(V6_BUCKETS)*2*6*64*V6_LANES;
constexpr size_t V6_PAYLOAD=V6_FEATURE_ELEMENTS*2+V6_RECT_LANES*2
    +V6_OUT_BUCKETS*(V6_COH_LANES*2+V6_COH_HALF*4+V6_RECT_LANES*2)*2
    +V6_OUT_BUCKETS*4+V6_OUT_BUCKETS*DC_LANES*4;
static_assert(V6_PAYLOAD==12608128,"V6_PAYLOAD must be 12,608,128 bytes");
constexpr size_t HEADER=40;
constexpr int PHASE[7]={0,0,1,1,2,4,0};

inline int own_king_bucket(int own_ksq,int& hmirror){
    if(own_ksq<0||own_ksq>=64)own_ksq=4;
    hmirror=((own_ksq&7)>=4)?7:0;
    const int ok=own_ksq^hmirror;
    return ((ok>>3)<<2)|(ok&3);                   // 0..31
}

inline int v5_output_bucket(int piece_count){
    return std::clamp((piece_count-2)/4,0,V5_OUT_BUCKETS-1);
}

inline int v6_output_bucket(int piece_count){
    return std::clamp((piece_count-2)/2,0,V6_OUT_BUCKETS-1);
}

inline int king_pair_bucket(int own_ksq,int opp_ksq,int& hmirror){
    if(own_ksq<0||own_ksq>=64)own_ksq=4;
    if(opp_ksq<0||opp_ksq>=64)opp_ksq=60;
    hmirror=((own_ksq&7)>=4)?7:0;
    const int ok=own_ksq^hmirror,ek=opp_ksq^hmirror;
    const int b_own=((ok>>3)<<2)|(ok&3);           // 0..31
    const int b_opp=((ek>>4)<<2)|((ek&7)>>1);      // 0..15
    return (b_own<<4)|b_opp;                       // 0..511
}

struct Model {
    struct alignas(64) V5FeatureStorage {
        int16_t data[V5_FEATURE_ELEMENTS];
    };
    struct alignas(64) V6FeatureStorage {
        int16_t data[V6_FEATURE_ELEMENTS];
    };
    alignas(32) int16_t feature[6][64][128]{};
    std::vector<int16_t> v4_feature;
    std::unique_ptr<V5FeatureStorage> v5_storage;
    std::unique_ptr<V6FeatureStorage> v6_storage;
    int16_t linear[2][128]{},power[2][64]{};
    int32_t tempo[2]{};
    int16_t dc[2][DC_LANES]{};
    // v5: 8 output buckets + antisymmetric cross-interference + int32 dc
    alignas(32) int16_t v5_linear[V5_OUT_BUCKETS][128]{};
    alignas(32) int16_t v5_power[V5_OUT_BUCKETS][64]{};
    alignas(32) int16_t v5_cross[V5_OUT_BUCKETS][64]{};
    int32_t v5_tempo[V5_OUT_BUCKETS]{};
    int32_t v5_dc[V5_OUT_BUCKETS][DC_LANES]{};
    // v6: 256 lanes (128 coherent + 128 rectified) + [STM, NSTM] heads + 16 output buckets
    alignas(32) int16_t v6_rect_bias[V6_RECT_LANES]{};
    alignas(32) int16_t v6_lin_stm[V6_OUT_BUCKETS][V6_COH_LANES]{};
    alignas(32) int16_t v6_lin_nstm[V6_OUT_BUCKETS][V6_COH_LANES]{};
    alignas(32) int16_t v6_pow_stm[V6_OUT_BUCKETS][V6_COH_HALF]{};
    alignas(32) int16_t v6_pow_nstm[V6_OUT_BUCKETS][V6_COH_HALF]{};
    alignas(32) int16_t v6_crs_im[V6_OUT_BUCKETS][V6_COH_HALF]{};
    alignas(32) int16_t v6_crs_re[V6_OUT_BUCKETS][V6_COH_HALF]{};
    alignas(32) int16_t v6_rect_stm[V6_OUT_BUCKETS][V6_RECT_LANES]{};
    alignas(32) int16_t v6_rect_nstm[V6_OUT_BUCKETS][V6_RECT_LANES]{};
    int32_t v6_tempo[V6_OUT_BUCKETS]{};
    int32_t v6_dc[V6_OUT_BUCKETS][DC_LANES]{};
    int harmonics=16,head_scale=HEAD_SCALE,version=3;

    int lanes()const{return version==6?V6_LANES:LANES;}

    const int16_t* v4_row(int bucket,int is_enemy,int kind,int sq)const{
        const size_t stride=(version==6)?size_t(V6_LANES):size_t(LANES);
        const size_t idx=(((size_t(bucket)*2+size_t(is_enemy))*6+size_t(kind))*64+size_t(sq))*stride;
        const int16_t* base=(version==6&&v6_storage)?v6_storage->data
                           :(version==5&&v5_storage)?v5_storage->data
                           :v4_feature.data();
        return base+idx;
    }
};

struct Runtime {Model model;uint64_t revision=1;bool loaded=false;std::string error;};
inline Runtime& runtime(){static Runtime value;return value;}
inline uint32_t u32(const uint8_t* p){return uint32_t(p[0])|(uint32_t(p[1])<<8)|(uint32_t(p[2])<<16)|(uint32_t(p[3])<<24);}
inline int16_t i16(const uint8_t* p){unsigned v=p[0]|unsigned(p[1])<<8;return int16_t(v<32768?int(v):int(v)-65536);}
inline int32_t i32(const uint8_t* p){uint32_t v=u32(p);return v<=0x7fffffff?int32_t(v):int32_t(int64_t(v)-0x100000000ll);}
inline uint32_t checksum(const uint8_t* p,size_t length){uint32_t h=2166136261;while(length--)h=(h^*p++)*16777619;return h;}
inline bool fail(const char* text){runtime().error=text;return false;}

inline bool load_bytes(const uint8_t* data,size_t length){
    if(!data||(length!=HEADER+LEGACY_PAYLOAD&&length!=HEADER+PAYLOAD&&length!=HEADER+V4_PAYLOAD&&length!=HEADER+V5_PAYLOAD&&length!=HEADER+V6_PAYLOAD))
        return fail("Unexpected wave model size");
    const int k=int(u32(data+12));
    const int version=int(u32(data+8)),head_scale=int(u32(data+24));
    const size_t payload=(version==6)?V6_PAYLOAD:(version==5)?V5_PAYLOAD:(version==4)?V4_PAYLOAD:(version==3)?PAYLOAD:LEGACY_PAYLOAD;
    const unsigned expect_lanes=unsigned((version==6?V6_LANES:LANES)+(version>=3?DC_LANES:0));
    if(std::memcmp(data,"TSWAVE01",8)||!((version==1&&head_scale==256)||(version>=2&&version<=6&&head_scale==HEAD_SCALE))
        ||(k!=8&&k!=16&&k!=32&&k!=64)||u32(data+16)!=expect_lanes
        ||u32(data+20)!=256||u32(data+28)!=payload||length!=HEADER+payload||u32(data+36)!=0)
        return fail("Unsupported wave header");
    if(checksum(data+HEADER,payload)!=u32(data+32))return fail("Wave checksum mismatch");
    auto next=std::make_unique<Model>();next->harmonics=k;next->version=version;next->head_scale=head_scale;
    const int head_bound=version==1?4096:HEAD_BOUND;const uint8_t* p=data+HEADER;
    if(version==6){
        next->v6_storage=std::make_unique<Model::V6FeatureStorage>();
        for(size_t i=0;i<V6_FEATURE_ELEMENTS;++i){
            int16_t val=i16(p);p+=2;
            if(val<-256||val>256)return fail("Wave v6 source exceeds bound");
            next->v6_storage->data[i]=val;
        }
        for(auto& value:next->v6_rect_bias){value=i16(p);p+=2;if(value<-V6_RECT_MAX||value>V6_RECT_MAX)return fail("Wave v6 rect bias exceeds bound");}
        for(auto& head:next->v6_lin_stm)for(auto& value:head){value=i16(p);p+=2;if(value<-head_bound||value>head_bound)return fail("Wave v6 lin_stm exceeds bound");}
        for(auto& head:next->v6_lin_nstm)for(auto& value:head){value=i16(p);p+=2;if(value<-head_bound||value>head_bound)return fail("Wave v6 lin_nstm exceeds bound");}
        for(auto& head:next->v6_pow_stm)for(auto& value:head){value=i16(p);p+=2;if(value<-head_bound||value>head_bound)return fail("Wave v6 pow_stm exceeds bound");}
        for(auto& head:next->v6_pow_nstm)for(auto& value:head){value=i16(p);p+=2;if(value<-head_bound||value>head_bound)return fail("Wave v6 pow_nstm exceeds bound");}
        for(auto& head:next->v6_crs_im)for(auto& value:head){value=i16(p);p+=2;if(value<-head_bound||value>head_bound)return fail("Wave v6 crs_im exceeds bound");}
        for(auto& head:next->v6_crs_re)for(auto& value:head){value=i16(p);p+=2;if(value<-head_bound||value>head_bound)return fail("Wave v6 crs_re exceeds bound");}
        for(auto& head:next->v6_rect_stm)for(auto& value:head){value=i16(p);p+=2;if(value<-head_bound||value>head_bound)return fail("Wave v6 rect_stm exceeds bound");}
        for(auto& head:next->v6_rect_nstm)for(auto& value:head){value=i16(p);p+=2;if(value<-head_bound||value>head_bound)return fail("Wave v6 rect_nstm exceeds bound");}
        for(auto& value:next->v6_tempo){value=i32(p);p+=4;if(value<-4096||value>4096)return fail("Wave v6 tempo exceeds bound");}
        for(auto& head:next->v6_dc)for(auto& value:head){value=i32(p);p+=4;if(value<-DC_BOUND||value>DC_BOUND)return fail("Wave v6 DC head exceeds bound");}
        runtime().model=std::move(*next);runtime().loaded=true;++runtime().revision;runtime().error.clear();return true;
    }
    if(version==5){
        next->v5_storage=std::make_unique<Model::V5FeatureStorage>();
        for(size_t i=0;i<V5_FEATURE_ELEMENTS;++i){
            int16_t val=i16(p);p+=2;
            if(val<-256||val>256)return fail("Wave v5 source exceeds bound");
            next->v5_storage->data[i]=val;
        }
        for(auto& head:next->v5_linear)for(auto& value:head){value=i16(p);p+=2;if(value<-head_bound||value>head_bound)return fail("Wave v5 linear head exceeds bound");}
        for(auto& head:next->v5_power)for(auto& value:head){value=i16(p);p+=2;if(value<-head_bound||value>head_bound)return fail("Wave v5 power head exceeds bound");}
        for(auto& head:next->v5_cross)for(auto& value:head){value=i16(p);p+=2;if(value<-head_bound||value>head_bound)return fail("Wave v5 cross head exceeds bound");}
        for(auto& value:next->v5_tempo){value=i32(p);p+=4;if(value<-4096||value>4096)return fail("Wave v5 tempo exceeds bound");}
        for(auto& head:next->v5_dc)for(auto& value:head){value=i32(p);p+=4;if(value<-DC_BOUND||value>DC_BOUND)return fail("Wave v5 DC head exceeds bound");}
        runtime().model=std::move(*next);runtime().loaded=true;++runtime().revision;runtime().error.clear();return true;
    }
    if(version==4){
        next->v4_feature.resize(V4_FEATURE_ELEMENTS);
        for(size_t i=0;i<V4_FEATURE_ELEMENTS;++i){
            int16_t val=i16(p);p+=2;
            if(val<-256||val>256)return fail("Wave v4 source exceeds bound");
            next->v4_feature[i]=val;
        }
    }else{
        for(auto& kind:next->feature)for(auto& row:kind)for(auto& value:row){
            value=i16(p);p+=2;if(value<-256||value>256)return fail("Wave source exceeds bound");
        }
    }
    for(auto& head:next->linear)for(auto& value:head){value=i16(p);p+=2;if(value<-head_bound||value>head_bound)return fail("Wave linear head exceeds bound");}
    for(auto& head:next->power)for(auto& value:head){value=i16(p);p+=2;if(value<-head_bound||value>head_bound)return fail("Wave power head exceeds bound");}
    for(auto& value:next->tempo){value=i32(p);p+=4;if(value<-4096||value>4096)return fail("Wave tempo exceeds bound");}
    if(version>=3)for(auto& head:next->dc)for(auto& value:head){value=i16(p);p+=2;if(value<-HEAD_BOUND||value>HEAD_BOUND)return fail("Wave DC head exceeds bound");}
    runtime().model=std::move(*next);runtime().loaded=true;++runtime().revision;runtime().error.clear();return true;
}

inline bool load(const char* path){
    if(!path)return fail("Missing wave model path");
    std::ifstream stream(std::filesystem::u8path(path),std::ios::binary|std::ios::ate);
    if(!stream)return fail("Cannot read wave model");
    auto size=stream.tellg();
    if(size!=std::streampos(HEADER+LEGACY_PAYLOAD)&&size!=std::streampos(HEADER+PAYLOAD)
        &&size!=std::streampos(HEADER+V4_PAYLOAD)&&size!=std::streampos(HEADER+V5_PAYLOAD)
        &&size!=std::streampos(HEADER+V6_PAYLOAD))
        return fail("Wrong wave model size");
    stream.seekg(0);std::vector<uint8_t> bytes(static_cast<size_t>(size));
    if(!stream.read(reinterpret_cast<char*>(bytes.data()),bytes.size()))return fail("Incomplete wave model");
    return load_bytes(bytes.data(),bytes.size());
}

#if defined(__AVX2__)
inline __m256i mul_epi32_sum64(__m256i x, __m256i w) {
    const __m256i even = _mm256_mul_epi32(x, w);
    const __m256i odd  = _mm256_mul_epi32(_mm256_srli_epi64(x, 32), _mm256_srli_epi64(w, 32));
    return _mm256_add_epi64(even, odd);
}

inline int64_t hsum_epi64(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    lo = _mm_add_epi64(lo, hi);
    __m128i sh = _mm_unpackhi_epi64(lo, lo);
    return _mm_cvtsi128_si64(_mm_add_epi64(lo, sh));
}
#endif

inline int evaluate_v5_avx2_fields(const int16_t* __restrict f0, const int16_t* __restrict f1,
                                   const int16_t dc[DC_LANES], int piece_count, bool white) {
    const auto& m = runtime().model;
    const int ob = v5_output_bucket(piece_count);
    int64_t lin = 0, pw = 0, crs = 0;
#if defined(__AVX2__)
    const __m256i zero    = _mm256_setzero_si256();
    __m256i       lin_acc = zero;
    __m256i       pw_acc  = zero;
    __m256i       crs_acc = zero;

    for (int i = 0; i < 64; i += 16) {
        const __m256i ar = _mm256_load_si256(reinterpret_cast<const __m256i*>(f0 + i));
        const __m256i ai = _mm256_load_si256(reinterpret_cast<const __m256i*>(f0 + i + 64));
        const __m256i br = _mm256_load_si256(reinterpret_cast<const __m256i*>(f1 + i));
        const __m256i bi = _mm256_load_si256(reinterpret_cast<const __m256i*>(f1 + i + 64));

        // Linear: (ar - br)*lr + (ai - bi)*li
        const __m256i dr  = _mm256_sub_epi16(ar, br);
        const __m256i di  = _mm256_sub_epi16(ai, bi);
        const __m256i lr  = _mm256_load_si256(reinterpret_cast<const __m256i*>(m.v5_linear[ob] + i));
        const __m256i li  = _mm256_load_si256(reinterpret_cast<const __m256i*>(m.v5_linear[ob] + i + 64));
        const __m256i l32 = _mm256_add_epi32(_mm256_madd_epi16(dr, lr), _mm256_madd_epi16(di, li));
        lin_acc = _mm256_add_epi64(lin_acc, _mm256_cvtepi32_epi64(_mm256_castsi256_si128(l32)));
        lin_acc = _mm256_add_epi64(lin_acc, _mm256_cvtepi32_epi64(_mm256_extracti128_si256(l32, 1)));

        // Power: ((ar^2 + ai^2) - (br^2 + bi^2)) * v5_power
        const __m256i a_lo = _mm256_unpacklo_epi16(ar, ai);
        const __m256i a_hi = _mm256_unpackhi_epi16(ar, ai);
        const __m256i b_lo = _mm256_unpacklo_epi16(br, bi);
        const __m256i b_hi = _mm256_unpackhi_epi16(br, bi);
        const __m256i e_lo = _mm256_sub_epi32(_mm256_madd_epi16(a_lo, a_lo), _mm256_madd_epi16(b_lo, b_lo));
        const __m256i e_hi = _mm256_sub_epi32(_mm256_madd_epi16(a_hi, a_hi), _mm256_madd_epi16(b_hi, b_hi));
        const __m256i p16  = _mm256_load_si256(reinterpret_cast<const __m256i*>(m.v5_power[ob] + i));
        const __m256i p_lo = _mm256_srai_epi32(_mm256_unpacklo_epi16(p16, p16), 16);
        const __m256i p_hi = _mm256_srai_epi32(_mm256_unpackhi_epi16(p16, p16), 16);
        pw_acc = _mm256_add_epi64(pw_acc, mul_epi32_sum64(e_lo, p_lo));
        pw_acc = _mm256_add_epi64(pw_acc, mul_epi32_sum64(e_hi, p_hi));

        // Cross: (ar*bi - ai*br) * v5_cross
        const __m256i neg_ai = _mm256_sub_epi16(zero, ai);
        const __m256i c_lo   = _mm256_madd_epi16(_mm256_unpacklo_epi16(ar, neg_ai), _mm256_unpacklo_epi16(bi, br));
        const __m256i c_hi   = _mm256_madd_epi16(_mm256_unpackhi_epi16(ar, neg_ai), _mm256_unpackhi_epi16(bi, br));
        const __m256i c16    = _mm256_load_si256(reinterpret_cast<const __m256i*>(m.v5_cross[ob] + i));
        const __m256i cw_lo  = _mm256_srai_epi32(_mm256_unpacklo_epi16(c16, c16), 16);
        const __m256i cw_hi  = _mm256_srai_epi32(_mm256_unpackhi_epi16(c16, c16), 16);
        crs_acc = _mm256_add_epi64(crs_acc, mul_epi32_sum64(c_lo, cw_lo));
        crs_acc = _mm256_add_epi64(crs_acc, mul_epi32_sum64(c_hi, cw_hi));
    }
    lin = hsum_epi64(lin_acc);
    pw  = hsum_epi64(pw_acc);
    crs = hsum_epi64(crs_acc);
#else
    for (int i = 0; i < 64; ++i) {
        const int64_t ar = f0[i], ai = f0[i + 64];
        const int64_t br = f1[i], bi = f1[i + 64];
        lin += (ar - br) * m.v5_linear[ob][i] + (ai - bi) * m.v5_linear[ob][i + 64];
        pw  += (ar * ar + ai * ai - br * br - bi * bi) * m.v5_power[ob][i];
        crs += (ar * bi - ai * br) * m.v5_cross[ob][i];
    }
#endif
    int64_t total = int64_t(FIELD_SCALE) * lin + pw + crs;
    for (int k = 0; k < DC_LANES; ++k) {
        total += int64_t(2) * FIELD_SCALE * FIELD_SCALE * dc[k] * m.v5_dc[ob][k];
    }
    const int64_t divisor = int64_t(2) * FIELD_SCALE * FIELD_SCALE * m.head_scale;
    total += (white ? 1 : -1) * int64_t(m.v5_tempo[ob]) * divisor;
    const int score = int(std::clamp(total / divisor, int64_t(-28000), int64_t(28000)));
    return white ? score : -score;
}

inline int evaluate_v6_avx2_fields(const int16_t* __restrict f0, const int16_t* __restrict f1,
                                   const int16_t dc[DC_LANES], int piece_count, bool white) {
    const auto& m = runtime().model;
    const int ob = v6_output_bucket(piece_count);
    const int16_t* __restrict s = white ? f0 : f1;
    const int16_t* __restrict n = white ? f1 : f0;
    const int64_t dc_sign = white ? 1 : -1;
    int64_t lin = 0, pw = 0, crs = 0, rect = 0;
#if defined(__AVX2__)
    const __m256i zero     = _mm256_setzero_si256();
    const __m256i qmax     = _mm256_set1_epi16(V6_RECT_MAX);
    __m256i       lin_acc  = zero;
    __m256i       pw_acc   = zero;
    __m256i       crs_acc  = zero;
    __m256i       rect_acc = zero;

    // Coherent wave block: lanes 0..127 (64 complex harmonic pairs)
    for (int i = 0; i < V6_COH_HALF; i += 16) {
        const __m256i sr = _mm256_load_si256(reinterpret_cast<const __m256i*>(s + i));
        const __m256i si = _mm256_load_si256(reinterpret_cast<const __m256i*>(s + i + V6_COH_HALF));
        const __m256i nr = _mm256_load_si256(reinterpret_cast<const __m256i*>(n + i));
        const __m256i ni = _mm256_load_si256(reinterpret_cast<const __m256i*>(n + i + V6_COH_HALF));

        // Linear [STM, NSTM]
        const __m256i lsr = _mm256_load_si256(reinterpret_cast<const __m256i*>(m.v6_lin_stm[ob] + i));
        const __m256i lsi = _mm256_load_si256(reinterpret_cast<const __m256i*>(m.v6_lin_stm[ob] + i + V6_COH_HALF));
        const __m256i lnr = _mm256_load_si256(reinterpret_cast<const __m256i*>(m.v6_lin_nstm[ob] + i));
        const __m256i lni = _mm256_load_si256(reinterpret_cast<const __m256i*>(m.v6_lin_nstm[ob] + i + V6_COH_HALF));
        const __m256i l32 = _mm256_add_epi32(
            _mm256_add_epi32(_mm256_madd_epi16(sr, lsr), _mm256_madd_epi16(si, lsi)),
            _mm256_add_epi32(_mm256_madd_epi16(nr, lnr), _mm256_madd_epi16(ni, lni)));
        lin_acc = _mm256_add_epi64(lin_acc, _mm256_cvtepi32_epi64(_mm256_castsi256_si128(l32)));
        lin_acc = _mm256_add_epi64(lin_acc, _mm256_cvtepi32_epi64(_mm256_extracti128_si256(l32, 1)));

        // Power [STM, NSTM]: (sr^2+si^2)*pow_stm + (nr^2+ni^2)*pow_nstm
        const __m256i s_lo  = _mm256_unpacklo_epi16(sr, si);
        const __m256i s_hi  = _mm256_unpackhi_epi16(sr, si);
        const __m256i n_lo  = _mm256_unpacklo_epi16(nr, ni);
        const __m256i n_hi  = _mm256_unpackhi_epi16(nr, ni);
        const __m256i es_lo = _mm256_madd_epi16(s_lo, s_lo);
        const __m256i es_hi = _mm256_madd_epi16(s_hi, s_hi);
        const __m256i en_lo = _mm256_madd_epi16(n_lo, n_lo);
        const __m256i en_hi = _mm256_madd_epi16(n_hi, n_hi);
        const __m256i ps16  = _mm256_load_si256(reinterpret_cast<const __m256i*>(m.v6_pow_stm[ob] + i));
        const __m256i pn16  = _mm256_load_si256(reinterpret_cast<const __m256i*>(m.v6_pow_nstm[ob] + i));
        pw_acc = _mm256_add_epi64(pw_acc, mul_epi32_sum64(es_lo, _mm256_srai_epi32(_mm256_unpacklo_epi16(ps16, ps16), 16)));
        pw_acc = _mm256_add_epi64(pw_acc, mul_epi32_sum64(es_hi, _mm256_srai_epi32(_mm256_unpackhi_epi16(ps16, ps16), 16)));
        pw_acc = _mm256_add_epi64(pw_acc, mul_epi32_sum64(en_lo, _mm256_srai_epi32(_mm256_unpacklo_epi16(pn16, pn16), 16)));
        pw_acc = _mm256_add_epi64(pw_acc, mul_epi32_sum64(en_hi, _mm256_srai_epi32(_mm256_unpackhi_epi16(pn16, pn16), 16)));

        // Cross: (sr*ni - si*nr)*crs_im + (sr*nr + si*ni)*crs_re
        const __m256i neg_si = _mm256_sub_epi16(zero, si);
        const __m256i ci_lo  = _mm256_madd_epi16(_mm256_unpacklo_epi16(sr, neg_si), _mm256_unpacklo_epi16(ni, nr));
        const __m256i ci_hi  = _mm256_madd_epi16(_mm256_unpackhi_epi16(sr, neg_si), _mm256_unpackhi_epi16(ni, nr));
        const __m256i cr_lo  = _mm256_madd_epi16(s_lo, n_lo);
        const __m256i cr_hi  = _mm256_madd_epi16(s_hi, n_hi);
        const __m256i cwi16  = _mm256_load_si256(reinterpret_cast<const __m256i*>(m.v6_crs_im[ob] + i));
        const __m256i cwr16  = _mm256_load_si256(reinterpret_cast<const __m256i*>(m.v6_crs_re[ob] + i));
        crs_acc = _mm256_add_epi64(crs_acc, mul_epi32_sum64(ci_lo, _mm256_srai_epi32(_mm256_unpacklo_epi16(cwi16, cwi16), 16)));
        crs_acc = _mm256_add_epi64(crs_acc, mul_epi32_sum64(ci_hi, _mm256_srai_epi32(_mm256_unpackhi_epi16(cwi16, cwi16), 16)));
        crs_acc = _mm256_add_epi64(crs_acc, mul_epi32_sum64(cr_lo, _mm256_srai_epi32(_mm256_unpacklo_epi16(cwr16, cwr16), 16)));
        crs_acc = _mm256_add_epi64(crs_acc, mul_epi32_sum64(cr_hi, _mm256_srai_epi32(_mm256_unpackhi_epi16(cwr16, cwr16), 16)));
    }

    // Half-wave rectified envelope block: lanes 128..255
    for (int j = 0; j < V6_RECT_LANES; j += 16) {
        const __m256i bias = _mm256_load_si256(reinterpret_cast<const __m256i*>(m.v6_rect_bias + j));
        const __m256i sv   = _mm256_load_si256(reinterpret_cast<const __m256i*>(s + V6_COH_LANES + j));
        const __m256i nv   = _mm256_load_si256(reinterpret_cast<const __m256i*>(n + V6_COH_LANES + j));
        const __m256i us   = _mm256_min_epi16(_mm256_max_epi16(_mm256_adds_epi16(sv, bias), zero), qmax);
        const __m256i un   = _mm256_min_epi16(_mm256_max_epi16(_mm256_adds_epi16(nv, bias), zero), qmax);

        const __m256i us_lo  = _mm256_unpacklo_epi16(us, zero);
        const __m256i us_hi  = _mm256_unpackhi_epi16(us, zero);
        const __m256i un_lo  = _mm256_unpacklo_epi16(un, zero);
        const __m256i un_hi  = _mm256_unpackhi_epi16(un, zero);
        const __m256i sqs_lo = _mm256_madd_epi16(us_lo, us_lo);
        const __m256i sqs_hi = _mm256_madd_epi16(us_hi, us_hi);
        const __m256i sqn_lo = _mm256_madd_epi16(un_lo, un_lo);
        const __m256i sqn_hi = _mm256_madd_epi16(un_hi, un_hi);

        const __m256i ws16 = _mm256_load_si256(reinterpret_cast<const __m256i*>(m.v6_rect_stm[ob] + j));
        const __m256i wn16 = _mm256_load_si256(reinterpret_cast<const __m256i*>(m.v6_rect_nstm[ob] + j));
        rect_acc = _mm256_add_epi64(rect_acc, mul_epi32_sum64(sqs_lo, _mm256_srai_epi32(_mm256_unpacklo_epi16(ws16, ws16), 16)));
        rect_acc = _mm256_add_epi64(rect_acc, mul_epi32_sum64(sqs_hi, _mm256_srai_epi32(_mm256_unpackhi_epi16(ws16, ws16), 16)));
        rect_acc = _mm256_add_epi64(rect_acc, mul_epi32_sum64(sqn_lo, _mm256_srai_epi32(_mm256_unpacklo_epi16(wn16, wn16), 16)));
        rect_acc = _mm256_add_epi64(rect_acc, mul_epi32_sum64(sqn_hi, _mm256_srai_epi32(_mm256_unpackhi_epi16(wn16, wn16), 16)));
    }

    lin  = hsum_epi64(lin_acc);
    pw   = hsum_epi64(pw_acc);
    crs  = hsum_epi64(crs_acc);
    rect = hsum_epi64(rect_acc);
#else
    for (int i = 0; i < V6_COH_HALF; ++i) {
        const int64_t sr = s[i], si = s[i + V6_COH_HALF];
        const int64_t nr = n[i], ni = n[i + V6_COH_HALF];
        lin += sr * m.v6_lin_stm[ob][i] + si * m.v6_lin_stm[ob][i + V6_COH_HALF]
             + nr * m.v6_lin_nstm[ob][i] + ni * m.v6_lin_nstm[ob][i + V6_COH_HALF];
        pw  += (sr * sr + si * si) * m.v6_pow_stm[ob][i]
             + (nr * nr + ni * ni) * m.v6_pow_nstm[ob][i];
        crs += (sr * ni - si * nr) * m.v6_crs_im[ob][i]
             + (sr * nr + si * ni) * m.v6_crs_re[ob][i];
    }
    for (int j = 0; j < V6_RECT_LANES; ++j) {
        const int64_t us = std::clamp(int(s[V6_COH_LANES + j]) + int(m.v6_rect_bias[j]), 0, V6_RECT_MAX);
        const int64_t un = std::clamp(int(n[V6_COH_LANES + j]) + int(m.v6_rect_bias[j]), 0, V6_RECT_MAX);
        rect += us * us * m.v6_rect_stm[ob][j] + un * un * m.v6_rect_nstm[ob][j];
    }
#endif
    int64_t total = int64_t(FIELD_SCALE) * lin + pw + crs + rect;
    for (int k = 0; k < DC_LANES; ++k) {
        total += int64_t(2) * FIELD_SCALE * FIELD_SCALE * (dc_sign * int64_t(dc[k])) * m.v6_dc[ob][k];
    }
    const int64_t divisor = int64_t(2) * FIELD_SCALE * FIELD_SCALE * m.head_scale;
    total += int64_t(m.v6_tempo[ob]) * divisor;
    return int(std::clamp(total / divisor, int64_t(-28000), int64_t(28000)));
}

struct Accumulator;
// Per-thread "Finny" cache of v4 viewpoint fields keyed by (viewpoint, king
// bucket, mirror). Refreshing a viewpoint after a king-bucket change applies only
// the squares that differ from the cached snapshot instead of all pieces.
// int16 adds/subs are exact here (|field| <= 32*256), so results are identical.
struct V4FinnyEntry {
    alignas(32) int16_t field[MAX_WAVE_LANES];
    alignas(16) int8_t squares[64];
    uint64_t revision;
};
constexpr int V4_KEYS=V4_BUCKETS*2;
inline V4FinnyEntry* v4_finny(){
    // Heap-backed per-thread cache to keep Windows static .tls small.
    static thread_local std::unique_ptr<V4FinnyEntry[]> tbl;
    if(__builtin_expect(!tbl,0))tbl=std::make_unique<V4FinnyEntry[]>(2*V4_KEYS);
    return tbl.get();
}

struct Accumulator {
    alignas(32) mutable int16_t field[2][MAX_WAVE_LANES]{};
    int16_t dc[DC_LANES]{};
    alignas(16) int8_t squares[64]{};
    mutable int8_t ksq[2]={4,60};
    mutable bool dirty=false;          // v4: true when any viewpoint needs a refresh
    mutable bool side_dirty[2]={false,false};
    mutable int16_t side_key[2]={0,0}; // v4: bucket | (mirror ? 512 : 0) of a clean viewpoint
    int phase=0;int piece_count=0;uint64_t revision=0;

    bool current()const{return runtime().loaded&&revision==runtime().revision;}

    int v4_key(int side)const{
        const int own_k=side?(int(ksq[1])^56):int(ksq[0]);
        int hmirror=0;
        if(runtime().model.version>=5){
            const int bucket=own_king_bucket(own_k,hmirror);
            return bucket|(hmirror?512:0);
        }
        const int opp_k=side?(int(ksq[0])^56):int(ksq[1]);
        const int bucket=king_pair_bucket(own_k,opp_k,hmirror);
        return bucket|(hmirror?512:0);
    }
    static const int16_t* v4_piece_row(int key,int side,int piece,int square,bool& enemy){
        const int kind=std::abs(piece)-1;
        enemy=(piece>0)!=(side==0);
        const int rel_sq=(side?(square^56):square)^((key&512)?7:0);
        return runtime().model.v4_row(key&511,enemy?1:0,kind,rel_sq);
    }
    static void add_row(int16_t* dst,const int16_t* row,bool add,int nl){
        for(int i=0;i<nl;i+=8){
            auto a=_mm_load_si128(reinterpret_cast<const __m128i*>(dst+i));
            auto b=_mm_loadu_si128(reinterpret_cast<const __m128i*>(row+i));
            _mm_store_si128(reinterpret_cast<__m128i*>(dst+i),add?_mm_add_epi16(a,b):_mm_sub_epi16(a,b));
        }
    }
    void v4_piece(int side,int piece,int square,int direction)const{
        bool enemy;const auto* row=v4_piece_row(side_key[side],side,piece,square,enemy);
        add_row(field[side],row,(enemy?-1:1)*direction>0,runtime().model.lanes());
    }
    // A king moved (ksq already updated). Keep clean viewpoints whose bucket
    // is unchanged; others are marked dirty and refreshed via Finny in rebuild_v4().
    void v4_king_update(int piece,int from,int to,int direction){
        for(int side=0;side<2;++side){
            if(side_dirty[side])continue;
            if(v4_key(side)!=side_key[side]){side_dirty[side]=true;dirty=true;continue;}
            if(from>=0)v4_piece(side,piece,from,-direction);
            if(to>=0)v4_piece(side,piece,to,direction);
        }
    }

    void accum_v4_piece(int piece,int square,int direction)const{
        const int nl=runtime().model.lanes();
        for(int side=0;side<2;++side){
            bool enemy;const auto* row=v4_piece_row(v4_key(side),side,piece,square,enemy);
            add_row(field[side],row,(enemy?-1:1)*direction>0,nl);
        }
    }

    void rebuild_v4()const{
        if(unsigned(ksq[0])>=64||squares[ksq[0]]!=6||unsigned(ksq[1])>=64||squares[ksq[1]]!=-6){
            for(int sq=0;sq<64;++sq){
                if(squares[sq]==6)ksq[0]=int8_t(sq);
                else if(squares[sq]==-6)ksq[1]=int8_t(sq);
            }
        }
        const uint64_t rev=runtime().revision;
        V4FinnyEntry* finny=nullptr;
        for(int side=0;side<2;++side){
            const int key=v4_key(side);
            if(!side_dirty[side]&&key==side_key[side])continue;
            if(!finny)finny=v4_finny();
            auto& e=finny[side*V4_KEYS+key];
            side_key[side]=int16_t(key);
            if(e.revision==rev){
                std::memcpy(field[side],e.field,sizeof(e.field));
                for(int b=0;b<64;b+=16){
                    const __m128i eq=_mm_cmpeq_epi8(
                        _mm_load_si128(reinterpret_cast<const __m128i*>(e.squares+b)),
                        _mm_load_si128(reinterpret_cast<const __m128i*>(squares+b)));
                    unsigned diff=unsigned(_mm_movemask_epi8(eq))^0xFFFFu;
                    while(diff){
                        const int sq=b+__builtin_ctz(diff);
                        diff&=diff-1;
                        if(e.squares[sq])v4_piece(side,e.squares[sq],sq,-1);
                        if(squares[sq])v4_piece(side,squares[sq],sq,1);
                    }
                }
            }else{
                std::memset(field[side],0,sizeof(field[side]));
                const __m128i zero=_mm_setzero_si128();
                for(int b=0;b<64;b+=16){
                    const __m128i eq=_mm_cmpeq_epi8(
                        _mm_load_si128(reinterpret_cast<const __m128i*>(squares+b)),zero);
                    unsigned mask=unsigned(_mm_movemask_epi8(eq))^0xFFFFu;
                    while(mask){
                        const int sq=b+__builtin_ctz(mask);
                        mask&=mask-1;
                        v4_piece(side,squares[sq],sq,1);
                    }
                }
            }
            std::memcpy(e.field,field[side],sizeof(e.field));
            std::memcpy(e.squares,squares,sizeof(e.squares));
            e.revision=rev;
            side_dirty[side]=false;
        }
        dirty=false;
    }

    void change(int piece,int square,int direction){
        if(!piece)return;
        const auto& m=runtime().model;
        const int kind=std::abs(piece)-1,sign=(piece>0?1:-1)*direction;
        if(kind<DC_LANES)dc[kind]+=int16_t(sign);
        phase+=direction*PHASE[kind+1];
        piece_count+=direction;
        if(m.version>=4){
            if(kind==5){
                // Special king moves (castling or update_wave's 3-step sequence)
                // go through change(); mark dirty rather than caching partial states.
                squares[square]=int8_t(squares[square]+piece*direction);
                if(squares[square]==6)ksq[0]=int8_t(square);
                else if(squares[square]==-6)ksq[1]=int8_t(square);
                else for(int s=0;s<64;++s){if(squares[s]==6)ksq[0]=int8_t(s);else if(squares[s]==-6)ksq[1]=int8_t(s);}
                if(m.version>=5){
                    // In v5/v6 only the moving king's own viewpoint can change bucket;
                    // the opponent viewpoint keeps its bucket and updates the enemy king row.
                    const int moved_side=piece>0?0:1;
                    const int other_side=moved_side^1;
                    side_dirty[moved_side]=true;dirty=true;
                    if(!side_dirty[other_side])v4_piece(other_side,piece,square,direction);
                }else{
                    side_dirty[0]=side_dirty[1]=dirty=true;
                }
                return;
            }
            squares[square]=int8_t(squares[square]+piece*direction);
            for(int side=0;side<2;++side)if(!side_dirty[side])v4_piece(side,piece,square,direction);
            return;
        }
        squares[square]=int8_t(squares[square]+piece*direction);
        for(int side=0;side<2;++side){
            const auto* row=m.feature[kind][side?square^56:square];
            const int factor=side?-sign:sign;
            for(int i=0;i<128;i+=8){
                auto a=_mm_loadu_si128(reinterpret_cast<const __m128i*>(field[side]+i));
                auto b=_mm_loadu_si128(reinterpret_cast<const __m128i*>(row+i));
                auto result=factor>0?_mm_add_epi16(a,b):_mm_sub_epi16(a,b);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(field[side]+i),result);
            }
        }
    }

    void transfer(int piece,int from,int to,int direction){
        if(!piece)return;
        const auto& m=runtime().model;
        const int kind=std::abs(piece)-1,sign=(piece>0?1:-1)*direction;
        if(m.version>=4){
            if(kind==5){
                squares[from]=int8_t(squares[from]-piece*direction);
                squares[to]=int8_t(squares[to]+piece*direction);
                // direction>0: king goes from->to; direction<0: it returns to->from.
                ksq[piece>0?0:1]=int8_t(direction>0?to:from);
                v4_king_update(piece,from,to,direction);
                return;
            }
            squares[from]=int8_t(squares[from]-piece*direction);
            squares[to]=int8_t(squares[to]+piece*direction);
            const int nl=m.lanes();
            for(int side=0;side<2;++side){
                if(side_dirty[side])continue;
                bool enemy;
                const auto* r_from=v4_piece_row(side_key[side],side,piece,from,enemy);
                const auto* r_to=v4_piece_row(side_key[side],side,piece,to,enemy);
                const bool add=(enemy?-1:1)*direction>0;
                int16_t* dst=field[side];
                for(int i=0;i<nl;i+=8){
                    auto a=_mm_load_si128(reinterpret_cast<const __m128i*>(dst+i));
                    auto bf=_mm_loadu_si128(reinterpret_cast<const __m128i*>(r_from+i));
                    auto bt=_mm_loadu_si128(reinterpret_cast<const __m128i*>(r_to+i));
                    auto delta=_mm_sub_epi16(bt,bf);
                    _mm_store_si128(reinterpret_cast<__m128i*>(dst+i),add?_mm_add_epi16(a,delta):_mm_sub_epi16(a,delta));
                }
            }
            return;
        }
        squares[from]=int8_t(squares[from]-piece*direction);
        squares[to]=int8_t(squares[to]+piece*direction);
        for(int side=0;side<2;++side){
            const auto* r_from=m.feature[kind][side?from^56:from];
            const auto* r_to=m.feature[kind][side?to^56:to];
            const int factor=side?-sign:sign;
            for(int i=0;i<128;i+=8){
                auto a=_mm_loadu_si128(reinterpret_cast<const __m128i*>(field[side]+i));
                auto bf=_mm_loadu_si128(reinterpret_cast<const __m128i*>(r_from+i));
                auto bt=_mm_loadu_si128(reinterpret_cast<const __m128i*>(r_to+i));
                auto delta=_mm_sub_epi16(bt,bf);
                auto result=factor>0?_mm_add_epi16(a,delta):_mm_sub_epi16(a,delta);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(field[side]+i),result);
            }
        }
    }

    void refresh(const int* board){
        std::memset(field,0,sizeof(field));std::memset(dc,0,sizeof(dc));
        std::memset(squares,0,sizeof(squares));phase=0;piece_count=0;dirty=false;
        const bool bucketed=runtime().model.version>=4;
        // v4/v5: build both viewpoints once at the end instead of per piece.
        side_dirty[0]=side_dirty[1]=bucketed;dirty=bucketed;
        int pieces=0;
        for(int square=0;square<64;++square){
            if(board[square]<-6||board[square]>6||(board[square]&&++pieces>32)){
                fail("Invalid board for wave accumulator");revision=0;return;
            }
            if(board[square]==6)ksq[0]=int8_t(square);
            else if(board[square]==-6)ksq[1]=int8_t(square);
        }
        for(int square=0;square<64;++square)change(board[square],square,1);
        if(bucketed)rebuild_v4();
        revision=runtime().revision;
    }

    int evaluate(bool white)const{
        if(!current())return 0;
        const auto& m=runtime().model;
        if(m.version>=4&&dirty)rebuild_v4();
        if(m.version==6){
            return evaluate_v6_avx2_fields(field[0],field[1],dc,piece_count,white);
        }
        if(m.version==5){
            return evaluate_v5_avx2_fields(field[0],field[1],dc,piece_count,white);
        }
        // SSE2 form of the original per-lane int64 loop; results are bit-identical.
        // Invariant: every source row is bounded by +-256 (checked at load) and a
        // position has at most 32 pieces, so |field| <= 8192. Hence ar-br fits int16,
        // madd pair sums fit int32, energy fits int32 and every partial sum of
        // energy*power (< 2^48) is an exact integer in double precision.
        __m128i lin_acc[2]={_mm_setzero_si128(),_mm_setzero_si128()};
        __m128d pow_acc[2]={_mm_setzero_pd(),_mm_setzero_pd()};
        for(int i=0;i<64;i+=8){
            const __m128i ar=_mm_load_si128(reinterpret_cast<const __m128i*>(field[0]+i));
            const __m128i ai=_mm_load_si128(reinterpret_cast<const __m128i*>(field[0]+i+64));
            const __m128i br=_mm_load_si128(reinterpret_cast<const __m128i*>(field[1]+i));
            const __m128i bi=_mm_load_si128(reinterpret_cast<const __m128i*>(field[1]+i+64));
            const __m128i dr=_mm_sub_epi16(ar,br),di=_mm_sub_epi16(ai,bi);
            const __m128i a_lo=_mm_unpacklo_epi16(ar,ai),a_hi=_mm_unpackhi_epi16(ar,ai);
            const __m128i b_lo=_mm_unpacklo_epi16(br,bi),b_hi=_mm_unpackhi_epi16(br,bi);
            const __m128i e_lo=_mm_sub_epi32(_mm_madd_epi16(a_lo,a_lo),_mm_madd_epi16(b_lo,b_lo)); // lanes i..i+3
            const __m128i e_hi=_mm_sub_epi32(_mm_madd_epi16(a_hi,a_hi),_mm_madd_epi16(b_hi,b_hi)); // lanes i+4..i+7
            const __m128d e0=_mm_cvtepi32_pd(e_lo),e1=_mm_cvtepi32_pd(_mm_unpackhi_epi64(e_lo,e_lo));
            const __m128d e2=_mm_cvtepi32_pd(e_hi),e3=_mm_cvtepi32_pd(_mm_unpackhi_epi64(e_hi,e_hi));
            for(int h=0;h<2;++h){
                const __m128i l32=_mm_add_epi32(
                    _mm_madd_epi16(dr,_mm_loadu_si128(reinterpret_cast<const __m128i*>(m.linear[h]+i))),
                    _mm_madd_epi16(di,_mm_loadu_si128(reinterpret_cast<const __m128i*>(m.linear[h]+i+64))));
                const __m128i sign=_mm_srai_epi32(l32,31);
                lin_acc[h]=_mm_add_epi64(lin_acc[h],_mm_add_epi64(_mm_unpacklo_epi32(l32,sign),_mm_unpackhi_epi32(l32,sign)));
                const __m128i p16=_mm_loadu_si128(reinterpret_cast<const __m128i*>(m.power[h]+i));
                const __m128i p_lo=_mm_srai_epi32(_mm_unpacklo_epi16(p16,p16),16);
                const __m128i p_hi=_mm_srai_epi32(_mm_unpackhi_epi16(p16,p16),16);
                __m128d s=_mm_add_pd(_mm_mul_pd(e0,_mm_cvtepi32_pd(p_lo)),
                                     _mm_mul_pd(e1,_mm_cvtepi32_pd(_mm_unpackhi_epi64(p_lo,p_lo))));
                s=_mm_add_pd(s,_mm_add_pd(_mm_mul_pd(e2,_mm_cvtepi32_pd(p_hi)),
                                          _mm_mul_pd(e3,_mm_cvtepi32_pd(_mm_unpackhi_epi64(p_hi,p_hi)))));
                pow_acc[h]=_mm_add_pd(pow_acc[h],s);
            }
        }
        int64_t heads[2];
        for(int h=0;h<2;++h){
            alignas(16) int64_t l[2];alignas(16) double pw[2];
            _mm_store_si128(reinterpret_cast<__m128i*>(l),lin_acc[h]);
            _mm_store_pd(pw,pow_acc[h]);
            heads[h]=int64_t(FIELD_SCALE)*(l[0]+l[1])+int64_t(pw[0]+pw[1]);
        }
        for(int h=0;h<2;++h)for(int p=0;p<DC_LANES;++p)
            heads[h]+=int64_t(2)*FIELD_SCALE*FIELD_SCALE*dc[p]*m.dc[h][p];
        const int64_t divisor=int64_t(2)*FIELD_SCALE*FIELD_SCALE*m.head_scale;
        int p=std::min(phase,24);
        int64_t total=heads[0]*p+heads[1]*(24-p);
        total+=(white?1:-1)*(int64_t(m.tempo[0])*p+int64_t(m.tempo[1])*(24-p))*divisor;
        const int score=int(std::clamp(total/(24*divisor),int64_t(-28000),int64_t(28000)));
        return white?score:-score;
    }
};

// =============================================================================
// True Lazy Per-Move Incremental Accumulator Stack + Bitboard Finny Table (v5)
// =============================================================================
enum WaveAccState : uint8_t {
    WAVE_NEED_REFRESH = 0,
    WAVE_NEED_UPDATE  = 1,
    WAVE_COMPUTED     = 2
};
static constexpr int WAVE_STACK_SIZE = core::MAX_PLY + 64;

template <int NL>
__attribute__((always_inline)) inline void wave_add_sub_n(int16_t* __restrict dst, const int16_t* __restrict r, bool add) {
#if defined(__AVX2__)
    for (int i = 0; i < NL; i += 16) {
        const __m256i a = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i));
        const __m256i b = _mm256_load_si256(reinterpret_cast<const __m256i*>(r + i));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), add ? _mm256_add_epi16(a, b) : _mm256_sub_epi16(a, b));
    }
#else
    if (add) { for (int i = 0; i < NL; ++i) dst[i] = int16_t(dst[i] + r[i]); }
    else     { for (int i = 0; i < NL; ++i) dst[i] = int16_t(dst[i] - r[i]); }
#endif
}

template <int NL>
__attribute__((always_inline)) inline void wave_transfer_n(
    int16_t* __restrict dst, const int16_t* __restrict src,
    const int16_t* __restrict rf, const int16_t* __restrict rt, bool own_move) {
#if defined(__AVX2__)
    for (int i = 0; i < NL; i += 16) {
        const __m256i s = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i));
        const __m256i d = _mm256_sub_epi16(
            _mm256_load_si256(reinterpret_cast<const __m256i*>(rt + i)),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(rf + i)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), own_move ? _mm256_add_epi16(s, d) : _mm256_sub_epi16(s, d));
    }
#else
    for (int i = 0; i < NL; ++i) {
        const int16_t d = int16_t(rt[i] - rf[i]);
        dst[i] = own_move ? int16_t(src[i] + d) : int16_t(src[i] - d);
    }
#endif
}

template <int NL>
__attribute__((always_inline)) inline void wave_transfer_cap_n(
    int16_t* __restrict dst, const int16_t* __restrict src,
    const int16_t* __restrict rf, const int16_t* __restrict rt,
    const int16_t* __restrict rc, bool own_move) {
#if defined(__AVX2__)
    for (int i = 0; i < NL; i += 16) {
        const __m256i s = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i));
        const __m256i d = _mm256_add_epi16(
            _mm256_sub_epi16(
                _mm256_load_si256(reinterpret_cast<const __m256i*>(rt + i)),
                _mm256_load_si256(reinterpret_cast<const __m256i*>(rf + i))),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(rc + i)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), own_move ? _mm256_add_epi16(s, d) : _mm256_sub_epi16(s, d));
    }
#else
    for (int i = 0; i < NL; ++i) {
        const int16_t d = int16_t((rt[i] - rf[i]) + rc[i]);
        dst[i] = own_move ? int16_t(src[i] + d) : int16_t(src[i] - d);
    }
#endif
}

template <int NL>
__attribute__((always_inline)) inline void wave_transfer_castle_n(
    int16_t* __restrict dst, const int16_t* __restrict src,
    const int16_t* __restrict kf, const int16_t* __restrict kt,
    const int16_t* __restrict rf, const int16_t* __restrict rt, bool own_move) {
#if defined(__AVX2__)
    for (int i = 0; i < NL; i += 16) {
        const __m256i s  = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i));
        const __m256i dk = _mm256_sub_epi16(
            _mm256_load_si256(reinterpret_cast<const __m256i*>(kt + i)),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(kf + i)));
        const __m256i dr = _mm256_sub_epi16(
            _mm256_load_si256(reinterpret_cast<const __m256i*>(rt + i)),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(rf + i)));
        const __m256i d  = _mm256_add_epi16(dk, dr);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), own_move ? _mm256_add_epi16(s, d) : _mm256_sub_epi16(s, d));
    }
#else
    for (int i = 0; i < NL; ++i) {
        const int16_t d = int16_t((kt[i] - kf[i]) + (rt[i] - rf[i]));
        dst[i] = own_move ? int16_t(src[i] + d) : int16_t(src[i] - d);
    }
#endif
}

__attribute__((always_inline)) inline const int16_t* wave_v5_row(int pov, int bk, int hm, int piece, int sq) {
    const int kind   = std::abs(piece) - 1;
    const int enemy  = ((piece > 0) != (pov == 0)) ? 1 : 0;
    const int rel_sq = (pov ? (sq ^ 56) : sq) ^ hm;
    return runtime().model.v4_row(bk, enemy, kind, rel_sq);
}

struct WaveFinnyEntry {
    alignas(32) int16_t field[MAX_WAVE_LANES]{};
    uint64_t bb[2][6]{};
    uint64_t revision = 0;
};

struct WaveFinnyTable {
    WaveFinnyEntry entries[2][V5_BUCKETS][2]{};
};

inline WaveFinnyTable& worker_wave_finny() {
    static thread_local std::unique_ptr<WaveFinnyTable> t;
    if (__builtin_expect(!t, 0)) t = std::make_unique<WaveFinnyTable>();
    return *t;
}

struct WaveAccNode {
    alignas(32) int16_t field[2][MAX_WAVE_LANES]{};
    int16_t bucket[2]{-1, -1};
    int16_t hmirror[2]{0, 0};
    int16_t ksq[2]{4, 60};
    uint8_t state[2]{WAVE_NEED_REFRESH, WAVE_NEED_REFRESH};
    core::Move move{};
    int16_t moved = 0;
    int16_t captured = 0;
    uint64_t revision = 0;

    template <int NL>
    __attribute__((always_inline)) void apply_step_pov_n(int pov, const WaveAccNode& prev) {
        const int bk = bucket[pov];
        const int hm = hmirror[pov];
        const int mv = moved;
        const int cap = captured;
        const bool own_move = ((mv > 0) == (pov == 0));
        int16_t* __restrict dst = field[pov];
        const int16_t* __restrict src = prev.field[pov];

        if (__builtin_expect(!move.promo && move.flags == core::MOVE_NORMAL, 1)) {
            const int16_t* rf = wave_v5_row(pov, bk, hm, mv, move.from);
            const int16_t* rt = wave_v5_row(pov, bk, hm, mv, move.to);
            if (!cap) {
                wave_transfer_n<NL>(dst, src, rf, rt, own_move);
            } else {
                const int16_t* rc = wave_v5_row(pov, bk, hm, cap, move.to);
                wave_transfer_cap_n<NL>(dst, src, rf, rt, rc, own_move);
            }
        } else if (move.flags == core::MOVE_CASTLE_KING || move.flags == core::MOVE_CASTLE_QUEEN) {
            const bool wh = mv > 0;
            const int rank = wh ? 0 : 56;
            const int rfrom = rank + (move.flags == core::MOVE_CASTLE_KING ? 7 : 0);
            const int rto   = rank + (move.flags == core::MOVE_CASTLE_KING ? 5 : 3);
            const int rook_piece = wh ? core::ROOK : -core::ROOK;
            wave_transfer_castle_n<NL>(
                dst, src,
                wave_v5_row(pov, bk, hm, mv, move.from),
                wave_v5_row(pov, bk, hm, mv, move.to),
                wave_v5_row(pov, bk, hm, rook_piece, rfrom),
                wave_v5_row(pov, bk, hm, rook_piece, rto),
                own_move);
        } else {
            const bool wh = mv > 0;
            const int placed = move.promo ? (wh ? int(move.promo) : -int(move.promo)) : mv;
            const int16_t* rf = wave_v5_row(pov, bk, hm, mv, move.from);
            const int16_t* rt = wave_v5_row(pov, bk, hm, placed, move.to);
            if (!cap) {
                wave_transfer_n<NL>(dst, src, rf, rt, own_move);
            } else {
                const int cap_sq = (move.flags == core::MOVE_EN_PASSANT) ? (move.to + (wh ? -8 : 8)) : move.to;
                const int16_t* rc = wave_v5_row(pov, bk, hm, cap, cap_sq);
                wave_transfer_cap_n<NL>(dst, src, rf, rt, rc, own_move);
            }
        }
        state[pov] = WAVE_COMPUTED;
    }

    __attribute__((always_inline)) void apply_step_pov(int pov, const WaveAccNode& prev) {
        if (runtime().model.version == 6) apply_step_pov_n<V6_LANES>(pov, prev);
        else apply_step_pov_n<LANES>(pov, prev);
    }

    void refresh_pov(int pov, const core::TeslaPositionBase& b, WaveFinnyTable& finny) {
        const int ver = runtime().model.version;
        if (!runtime().loaded || (ver != 5 && ver != 6)) {
            state[pov] = WAVE_NEED_REFRESH;
            revision = 0;
            return;
        }
        const int king_sq = (b.king_sq[pov] >= 0 && b.king_sq[pov] < 64) ? b.king_sq[pov] : (pov == 0 ? 4 : 60);
        const int own_k = pov ? (king_sq ^ 56) : king_sq;
        int hm = 0;
        const int bk = own_king_bucket(own_k, hm);
        ksq[pov] = int16_t(king_sq);
        bucket[pov] = int16_t(bk);
        hmirror[pov] = int16_t(hm);

        WaveFinnyEntry& fe = finny.entries[pov][bk][hm ? 1 : 0];
        const uint64_t rev = runtime().revision;
        if (fe.revision != rev) {
            std::memset(fe.field, 0, sizeof(fe.field));
            std::memset(fe.bb, 0, sizeof(fe.bb));
            fe.revision = rev;
        }

        const bool is_v6 = (ver == 6);
        for (int c = 0; c < 2; ++c) {
            const bool own = (c == pov);
            for (int pt = 1; pt <= 6; ++pt) {
                const uint64_t cur_bb = b.occupied[c] & b.by_type[pt];
                const uint64_t old_bb = fe.bb[c][pt - 1];
                if (cur_bb == old_bb) continue;
                const int piece = (c == 0) ? pt : -pt;
                uint64_t rem = old_bb & ~cur_bb;
                uint64_t add = cur_bb & ~old_bb;
                while (rem) {
                    const int sq = __builtin_ctzll(rem);
                    rem &= rem - 1;
                    if (is_v6) wave_add_sub_n<V6_LANES>(fe.field, wave_v5_row(pov, bk, hm, piece, sq), !own);
                    else       wave_add_sub_n<LANES>(fe.field, wave_v5_row(pov, bk, hm, piece, sq), !own);
                }
                while (add) {
                    const int sq = __builtin_ctzll(add);
                    add &= add - 1;
                    if (is_v6) wave_add_sub_n<V6_LANES>(fe.field, wave_v5_row(pov, bk, hm, piece, sq), own);
                    else       wave_add_sub_n<LANES>(fe.field, wave_v5_row(pov, bk, hm, piece, sq), own);
                }
                fe.bb[c][pt - 1] = cur_bb;
            }
        }
        std::memcpy(field[pov], fe.field, sizeof(int16_t) * (is_v6 ? V6_LANES : LANES));
        state[pov] = WAVE_COMPUTED;
        revision = rev;
    }

    void refresh(const core::TeslaPositionBase& b, WaveFinnyTable& finny) {
        refresh_pov(0, b, finny);
        refresh_pov(1, b, finny);
    }

    __attribute__((always_inline)) int evaluate(bool white, const core::TeslaPositionBase& b) const {
        const int piece_count = __builtin_popcountll(b.occupied[0] | b.occupied[1]);
        int16_t dc[DC_LANES];
        for (int k = 0; k < DC_LANES; ++k) {
            const uint64_t bt = b.by_type[k + 1];
            dc[k] = int16_t(__builtin_popcountll(bt & b.occupied[0]) - __builtin_popcountll(bt & b.occupied[1]));
        }
        if (runtime().model.version == 6) return evaluate_v6_avx2_fields(field[0], field[1], dc, piece_count, white);
        return evaluate_v5_avx2_fields(field[0], field[1], dc, piece_count, white);
    }
};

struct WaveAccPool {
    static constexpr int POOL_SLOTS = 8;
    alignas(64) WaveAccNode stacks[POOL_SLOTS][WAVE_STACK_SIZE];
    uint32_t used_mask = 0;

    WaveAccNode* acquire(int& slot) {
        if (used_mask != ((1u << POOL_SLOTS) - 1u)) {
            slot = __builtin_ctz(~used_mask);
            used_mask |= (1u << slot);
            return stacks[slot];
        }
        slot = -1;
        return new WaveAccNode[WAVE_STACK_SIZE];
    }

    void release(WaveAccNode* ptr, int slot) {
        if (slot >= 0) used_mask &= ~(1u << slot);
        else delete[] ptr;
    }
};

inline WaveAccPool& worker_wave_pool() {
    static thread_local std::unique_ptr<WaveAccPool> pool;
    if (__builtin_expect(!pool, 0)) pool = std::make_unique<WaveAccPool>();
    return *pool;
}

} // namespace tesla_wave