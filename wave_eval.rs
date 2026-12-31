use crate::board::Board;
use crate::types::*;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

pub const HEADER_SIZE: usize = 40;
pub const FIELD_SCALE: i64 = 256;
pub const HEAD_SCALE: i32 = 16;
pub const HEAD_BOUND: i16 = 25600;
pub const DC_LANES: usize = 5;
pub const DC_BOUND: i32 = 200000;

pub const V5_BUCKETS: usize = 32;
pub const V5_OUT_BUCKETS: usize = 8;
pub const V5_LANES: usize = 128;
pub const V5_FEATURE_ELEMENTS: usize = V5_BUCKETS * 2 * 6 * 64 * V5_LANES;
pub const V5_PAYLOAD: usize = V5_FEATURE_ELEMENTS * 2
    + V5_OUT_BUCKETS * (128 + 64 + 64) * 2
    + V5_OUT_BUCKETS * 4
    + V5_OUT_BUCKETS * DC_LANES * 4;

pub const V6_BUCKETS: usize = 32;
pub const V6_OUT_BUCKETS: usize = 16;
pub const V6_LANES: usize = 256;
pub const V6_COH_LANES: usize = 128;
pub const V6_COH_HALF: usize = 64;
pub const V6_RECT_LANES: usize = 128;
pub const V6_RECT_MAX: i32 = 2048;
pub const V6_FEATURE_ELEMENTS: usize = V6_BUCKETS * 2 * 6 * 64 * V6_LANES;
pub const V6_PAYLOAD: usize = V6_FEATURE_ELEMENTS * 2
    + V6_RECT_LANES * 2
    + V6_OUT_BUCKETS * (V6_COH_LANES * 2 + V6_COH_HALF * 4 + V6_RECT_LANES * 2) * 2
    + V6_OUT_BUCKETS * 4
    + V6_OUT_BUCKETS * DC_LANES * 4;

const _: () = assert!(V5_PAYLOAD == 6_295_744);
const _: () = assert!(V6_PAYLOAD == 12_608_128);

pub const MAX_WAVE_LANES: usize = V6_LANES;
pub const WAVE_STACK_SIZE: usize = MAX_PLY + 64;

#[inline(always)]
pub fn own_king_bucket(own_ksq: usize) -> (usize, usize) {
    let sq = if own_ksq < 64 { own_ksq } else { 4 };
    let hm = if (sq & 7) >= 4 { 7 } else { 0 };
    let ok = sq ^ hm;
    let bucket = ((ok >> 3) << 2) | (ok & 3);
    (bucket, hm)
}

#[inline(always)]
pub fn v5_output_bucket(piece_count: usize) -> usize {
    let pc = piece_count as i32;
    ((pc - 2) / 4).clamp(0, (V5_OUT_BUCKETS - 1) as i32) as usize
}

#[inline(always)]
pub fn v6_output_bucket(piece_count: usize) -> usize {
    let pc = piece_count as i32;
    ((pc - 2) / 2).clamp(0, (V6_OUT_BUCKETS - 1) as i32) as usize
}

#[inline(always)]
fn read_u32(p: &[u8]) -> u32 {
    u32::from_le_bytes([p[0], p[1], p[2], p[3]])
}

#[inline(always)]
fn read_i16(p: &[u8]) -> i16 {
    i16::from_le_bytes([p[0], p[1]])
}

#[inline(always)]
fn read_i32(p: &[u8]) -> i32 {
    i32::from_le_bytes([p[0], p[1], p[2], p[3]])
}

fn fnv1a_32(data: &[u8]) -> u32 {
    let mut h: u32 = 2166136261;
    for &b in data {
        h = (h ^ (b as u32)).wrapping_mul(16777619);
    }
    h
}

#[repr(C, align(32))]
#[derive(Copy, Clone)]
pub struct AlignedField(pub [i16; MAX_WAVE_LANES]);

impl Default for AlignedField {
    fn default() -> Self {
        Self([0; MAX_WAVE_LANES])
    }
}

pub struct V5Weights {
    pub feature: Box<[i16]>,
    pub linear: [[i16; 128]; V5_OUT_BUCKETS],
    pub power: [[i16; 64]; V5_OUT_BUCKETS],
    pub cross: [[i16; 64]; V5_OUT_BUCKETS],
    pub tempo: [i32; V5_OUT_BUCKETS],
    pub dc: [[i32; DC_LANES]; V5_OUT_BUCKETS],
}

pub struct V6Weights {
    pub feature: Box<[i16]>,
    pub rect_bias: [i16; V6_RECT_LANES],
    pub lin_stm: [[i16; V6_COH_LANES]; V6_OUT_BUCKETS],
    pub lin_nstm: [[i16; V6_COH_LANES]; V6_OUT_BUCKETS],
    pub pow_stm: [[i16; V6_COH_HALF]; V6_OUT_BUCKETS],
    pub pow_nstm: [[i16; V6_COH_HALF]; V6_OUT_BUCKETS],
    pub crs_im: [[i16; V6_COH_HALF]; V6_OUT_BUCKETS],
    pub crs_re: [[i16; V6_COH_HALF]; V6_OUT_BUCKETS],
    pub rect_stm: [[i16; V6_RECT_LANES]; V6_OUT_BUCKETS],
    pub rect_nstm: [[i16; V6_RECT_LANES]; V6_OUT_BUCKETS],
    pub tempo: [i32; V6_OUT_BUCKETS],
    pub dc: [[i32; DC_LANES]; V6_OUT_BUCKETS],
}

pub enum WaveWeights {
    V5(Box<V5Weights>),
    V6(Box<V6Weights>),
}

pub struct WaveModel {
    pub version: u32,
    pub harmonics: u32,
    pub head_scale: i32,
    pub revision: u64,
    pub weights: WaveWeights,
}

impl WaveModel {
    #[inline(always)]
    pub fn lanes(&self) -> usize {
        if self.version == 6 {
            V6_LANES
        } else {
            V5_LANES
        }
    }

    #[inline(always)]
    pub fn row(&self, pov: usize, bk: usize, hm: usize, piece: i8, sq: usize) -> &[i16] {
        let kind = (piece.unsigned_abs() as usize) - 1;
        let enemy = usize::from((piece > 0) != (pov == 0));
        let rel_sq = (if pov != 0 { sq ^ 56 } else { sq }) ^ hm;
        let stride = self.lanes();
        let idx = (((bk * 2 + enemy) * 6 + kind) * 64 + rel_sq) * stride;
        let data = match &self.weights {
            WaveWeights::V5(w) => &w.feature,
            WaveWeights::V6(w) => &w.feature,
        };
        unsafe { data.get_unchecked(idx..idx + stride) }
    }
}

static MODEL_SLOT: OnceLock<RwLock<Option<Arc<WaveModel>>>> = OnceLock::new();
static NEXT_REVISION: AtomicU64 = AtomicU64::new(1);
static USE_META_EVAL: AtomicBool = AtomicBool::new(true);

fn model_slot() -> &'static RwLock<Option<Arc<WaveModel>>> {
    MODEL_SLOT.get_or_init(|| RwLock::new(None))
}

pub fn set_enabled(enabled: bool) {
    USE_META_EVAL.store(enabled, Ordering::Relaxed);
}

pub fn is_enabled() -> bool {
    USE_META_EVAL.load(Ordering::Relaxed)
}

pub fn current_model() -> Option<Arc<WaveModel>> {
    if !is_enabled() {
        return None;
    }
    model_slot().read().ok().and_then(|g| g.clone())
}

pub fn loaded_info() -> Option<(u32, u32)> {
    model_slot()
        .read()
        .ok()
        .and_then(|g| g.as_ref().map(|m| (m.version, m.harmonics)))
}

pub fn load_file<P: AsRef<Path>>(path: P) -> Result<Arc<WaveModel>, String> {
    let bytes = fs::read(path.as_ref())
        .map_err(|e| format!("Cannot read wave model {:?}: {}", path.as_ref(), e))?;
    let model = parse_bytes(&bytes)?;
    let arc = Arc::new(model);
    if let Ok(mut g) = model_slot().write() {
        *g = Some(arc.clone());
    }
    Ok(arc)
}

fn read_i16_checked(p: &mut &[u8], bound: i16, label: &str) -> Result<i16, String> {
    let v = read_i16(&p[..2]);
    *p = &p[2..];
    if v < -bound || v > bound {
        return Err(format!("{} exceeds bound: {}", label, v));
    }
    Ok(v)
}

fn read_i32_checked(p: &mut &[u8], bound: i32, label: &str) -> Result<i32, String> {
    let v = read_i32(&p[..4]);
    *p = &p[4..];
    if v < -bound || v > bound {
        return Err(format!("{} exceeds bound: {}", label, v));
    }
    Ok(v)
}

pub fn parse_bytes(data: &[u8]) -> Result<WaveModel, String> {
    if data.len() != HEADER_SIZE + V5_PAYLOAD && data.len() != HEADER_SIZE + V6_PAYLOAD {
        return Err(format!("Unexpected wave model size: {}", data.len()));
    }
    if &data[0..8] != b"TSWAVE01" {
        return Err("Invalid wave magic".to_string());
    }
    let version = read_u32(&data[8..12]);
    let harmonics = read_u32(&data[12..16]);
    let lanes_field = read_u32(&data[16..20]);
    let field_scale = read_u32(&data[20..24]);
    let head_scale = read_u32(&data[24..28]) as i32;
    let payload_len = read_u32(&data[28..32]) as usize;
    let expected_crc = read_u32(&data[32..36]);
    let reserved = read_u32(&data[36..40]);

    let expect_payload = match version {
        5 => V5_PAYLOAD,
        6 => V6_PAYLOAD,
        _ => return Err(format!("Unsupported wave version: {}", version)),
    };
    let expect_lanes = ((if version == 6 { V6_LANES } else { V5_LANES }) + DC_LANES) as u32;
    if head_scale != HEAD_SCALE
        || !matches!(harmonics, 8 | 16 | 32 | 64)
        || lanes_field != expect_lanes
        || field_scale != 256
        || payload_len != expect_payload
        || data.len() != HEADER_SIZE + expect_payload
        || reserved != 0
    {
        return Err("Unsupported wave header".to_string());
    }

    let payload = &data[HEADER_SIZE..];
    if fnv1a_32(payload) != expected_crc {
        return Err("Wave checksum mismatch".to_string());
    }

    let mut p = payload;
    let revision = NEXT_REVISION.fetch_add(1, Ordering::Relaxed);

    if version == 6 {
        let mut feature = vec![0i16; V6_FEATURE_ELEMENTS].into_boxed_slice();
        for dst in feature.iter_mut() {
            *dst = read_i16_checked(&mut p, 256, "Wave v6 source")?;
        }
        let mut rect_bias = [0i16; V6_RECT_LANES];
        for dst in &mut rect_bias {
            *dst = read_i16_checked(&mut p, V6_RECT_MAX as i16, "Wave v6 rect_bias")?;
        }
        let mut lin_stm = [[0i16; V6_COH_LANES]; V6_OUT_BUCKETS];
        for head in &mut lin_stm {
            for dst in head {
                *dst = read_i16_checked(&mut p, HEAD_BOUND, "Wave v6 lin_stm")?;
            }
        }
        let mut lin_nstm = [[0i16; V6_COH_LANES]; V6_OUT_BUCKETS];
        for head in &mut lin_nstm {
            for dst in head {
                *dst = read_i16_checked(&mut p, HEAD_BOUND, "Wave v6 lin_nstm")?;
            }
        }
        let mut pow_stm = [[0i16; V6_COH_HALF]; V6_OUT_BUCKETS];
        for head in &mut pow_stm {
            for dst in head {
                *dst = read_i16_checked(&mut p, HEAD_BOUND, "Wave v6 pow_stm")?;
            }
        }
        let mut pow_nstm = [[0i16; V6_COH_HALF]; V6_OUT_BUCKETS];
        for head in &mut pow_nstm {
            for dst in head {
                *dst = read_i16_checked(&mut p, HEAD_BOUND, "Wave v6 pow_nstm")?;
            }
        }
        let mut crs_im = [[0i16; V6_COH_HALF]; V6_OUT_BUCKETS];
        for head in &mut crs_im {
            for dst in head {
                *dst = read_i16_checked(&mut p, HEAD_BOUND, "Wave v6 crs_im")?;
            }
        }
        let mut crs_re = [[0i16; V6_COH_HALF]; V6_OUT_BUCKETS];
        for head in &mut crs_re {
            for dst in head {
                *dst = read_i16_checked(&mut p, HEAD_BOUND, "Wave v6 crs_re")?;
            }
        }
        let mut rect_stm = [[0i16; V6_RECT_LANES]; V6_OUT_BUCKETS];
        for head in &mut rect_stm {
            for dst in head {
                *dst = read_i16_checked(&mut p, HEAD_BOUND, "Wave v6 rect_stm")?;
            }
        }
        let mut rect_nstm = [[0i16; V6_RECT_LANES]; V6_OUT_BUCKETS];
        for head in &mut rect_nstm {
            for dst in head {
                *dst = read_i16_checked(&mut p, HEAD_BOUND, "Wave v6 rect_nstm")?;
            }
        }
        let mut tempo = [0i32; V6_OUT_BUCKETS];
        for dst in &mut tempo {
            *dst = read_i32_checked(&mut p, 4096, "Wave v6 tempo")?;
        }
        let mut dc = [[0i32; DC_LANES]; V6_OUT_BUCKETS];
        for head in &mut dc {
            for dst in head {
                *dst = read_i32_checked(&mut p, DC_BOUND, "Wave v6 dc")?;
            }
        }
        debug_assert!(p.is_empty());
        Ok(WaveModel {
            version,
            harmonics,
            head_scale,
            revision,
            weights: WaveWeights::V6(Box::new(V6Weights {
                feature,
                rect_bias,
                lin_stm,
                lin_nstm,
                pow_stm,
                pow_nstm,
                crs_im,
                crs_re,
                rect_stm,
                rect_nstm,
                tempo,
                dc,
            })),
        })
    } else {
        let mut feature = vec![0i16; V5_FEATURE_ELEMENTS].into_boxed_slice();
        for dst in feature.iter_mut() {
            *dst = read_i16_checked(&mut p, 256, "Wave v5 source")?;
        }
        let mut linear = [[0i16; 128]; V5_OUT_BUCKETS];
        for head in &mut linear {
            for dst in head {
                *dst = read_i16_checked(&mut p, HEAD_BOUND, "Wave v5 linear")?;
            }
        }
        let mut power = [[0i16; 64]; V5_OUT_BUCKETS];
        for head in &mut power {
            for dst in head {
                *dst = read_i16_checked(&mut p, HEAD_BOUND, "Wave v5 power")?;
            }
        }
        let mut cross = [[0i16; 64]; V5_OUT_BUCKETS];
        for head in &mut cross {
            for dst in head {
                *dst = read_i16_checked(&mut p, HEAD_BOUND, "Wave v5 cross")?;
            }
        }
        let mut tempo = [0i32; V5_OUT_BUCKETS];
        for dst in &mut tempo {
            *dst = read_i32_checked(&mut p, 4096, "Wave v5 tempo")?;
        }
        let mut dc = [[0i32; DC_LANES]; V5_OUT_BUCKETS];
        for head in &mut dc {
            for dst in head {
                *dst = read_i32_checked(&mut p, DC_BOUND, "Wave v5 dc")?;
            }
        }
        debug_assert!(p.is_empty());
        Ok(WaveModel {
            version,
            harmonics,
            head_scale,
            revision,
            weights: WaveWeights::V5(Box::new(V5Weights {
                feature,
                linear,
                power,
                cross,
                tempo,
                dc,
            })),
        })
    }
}

// =============================================================================
// SIMD & Scalar Kernels
// =============================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn mul_epi32_sum64(x: std::arch::x86_64::__m256i, w: std::arch::x86_64::__m256i) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let even = _mm256_mul_epi32(x, w);
    let odd = _mm256_mul_epi32(_mm256_srli_epi64(x, 32), _mm256_srli_epi64(w, 32));
    _mm256_add_epi64(even, odd)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hsum_epi64(v: std::arch::x86_64::__m256i) -> i64 {
    use std::arch::x86_64::*;
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256(v, 1);
    let s = _mm_add_epi64(lo, hi);
    let sh = _mm_unpackhi_epi64(s, s);
    _mm_cvtsi128_si64(_mm_add_epi64(s, sh))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_sub_avx2(dst: &mut [i16], row: &[i16], add: bool, nl: usize) {
    use std::arch::x86_64::*;
    let mut i = 0;
    while i < nl {
        let a = _mm256_load_si256(dst.as_ptr().add(i) as *const __m256i);
        let b = _mm256_loadu_si256(row.as_ptr().add(i) as *const __m256i);
        let r = if add {
            _mm256_add_epi16(a, b)
        } else {
            _mm256_sub_epi16(a, b)
        };
        _mm256_store_si256(dst.as_mut_ptr().add(i) as *mut __m256i, r);
        i += 16;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn transfer_avx2(dst: &mut [i16], src: &[i16], rf: &[i16], rt: &[i16], own_move: bool, nl: usize) {
    use std::arch::x86_64::*;
    let mut i = 0;
    while i < nl {
        let s = _mm256_load_si256(src.as_ptr().add(i) as *const __m256i);
        let d = _mm256_sub_epi16(
            _mm256_loadu_si256(rt.as_ptr().add(i) as *const __m256i),
            _mm256_loadu_si256(rf.as_ptr().add(i) as *const __m256i),
        );
        let r = if own_move {
            _mm256_add_epi16(s, d)
        } else {
            _mm256_sub_epi16(s, d)
        };
        _mm256_store_si256(dst.as_mut_ptr().add(i) as *mut __m256i, r);
        i += 16;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn transfer_cap_avx2(
    dst: &mut [i16],
    src: &[i16],
    rf: &[i16],
    rt: &[i16],
    rc: &[i16],
    own_move: bool,
    nl: usize,
) {
    use std::arch::x86_64::*;
    let mut i = 0;
    while i < nl {
        let s = _mm256_load_si256(src.as_ptr().add(i) as *const __m256i);
        let d = _mm256_add_epi16(
            _mm256_sub_epi16(
                _mm256_loadu_si256(rt.as_ptr().add(i) as *const __m256i),
                _mm256_loadu_si256(rf.as_ptr().add(i) as *const __m256i),
            ),
            _mm256_loadu_si256(rc.as_ptr().add(i) as *const __m256i),
        );
        let r = if own_move {
            _mm256_add_epi16(s, d)
        } else {
            _mm256_sub_epi16(s, d)
        };
        _mm256_store_si256(dst.as_mut_ptr().add(i) as *mut __m256i, r);
        i += 16;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn transfer_castle_avx2(
    dst: &mut [i16],
    src: &[i16],
    kf: &[i16],
    kt: &[i16],
    rf: &[i16],
    rt: &[i16],
    own_move: bool,
    nl: usize,
) {
    use std::arch::x86_64::*;
    let mut i = 0;
    while i < nl {
        let s = _mm256_load_si256(src.as_ptr().add(i) as *const __m256i);
        let dk = _mm256_sub_epi16(
            _mm256_loadu_si256(kt.as_ptr().add(i) as *const __m256i),
            _mm256_loadu_si256(kf.as_ptr().add(i) as *const __m256i),
        );
        let dr = _mm256_sub_epi16(
            _mm256_loadu_si256(rt.as_ptr().add(i) as *const __m256i),
            _mm256_loadu_si256(rf.as_ptr().add(i) as *const __m256i),
        );
        let d = _mm256_add_epi16(dk, dr);
        let r = if own_move {
            _mm256_add_epi16(s, d)
        } else {
            _mm256_sub_epi16(s, d)
        };
        _mm256_store_si256(dst.as_mut_ptr().add(i) as *mut __m256i, r);
        i += 16;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn eval_v5_avx2(
    w: &V5Weights,
    head_scale: i32,
    f0: &[i16; MAX_WAVE_LANES],
    f1: &[i16; MAX_WAVE_LANES],
    dc: &[i16; DC_LANES],
    piece_count: usize,
    white: bool,
) -> i32 {
    use std::arch::x86_64::*;
    let ob = v5_output_bucket(piece_count);
    let zero = _mm256_setzero_si256();
    let mut lin_acc = zero;
    let mut pw_acc = zero;
    let mut crs_acc = zero;

    let mut i = 0;
    while i < 64 {
        let ar = _mm256_load_si256(f0.as_ptr().add(i) as *const __m256i);
        let ai = _mm256_load_si256(f0.as_ptr().add(i + 64) as *const __m256i);
        let br = _mm256_load_si256(f1.as_ptr().add(i) as *const __m256i);
        let bi = _mm256_load_si256(f1.as_ptr().add(i + 64) as *const __m256i);

        let dr = _mm256_sub_epi16(ar, br);
        let di = _mm256_sub_epi16(ai, bi);
        let lr = _mm256_loadu_si256(w.linear[ob].as_ptr().add(i) as *const __m256i);
        let li = _mm256_loadu_si256(w.linear[ob].as_ptr().add(i + 64) as *const __m256i);
        let l32 = _mm256_add_epi32(_mm256_madd_epi16(dr, lr), _mm256_madd_epi16(di, li));
        lin_acc = _mm256_add_epi64(lin_acc, _mm256_cvtepi32_epi64(_mm256_castsi256_si128(l32)));
        lin_acc = _mm256_add_epi64(lin_acc, _mm256_cvtepi32_epi64(_mm256_extracti128_si256(l32, 1)));

        let a_lo = _mm256_unpacklo_epi16(ar, ai);
        let a_hi = _mm256_unpackhi_epi16(ar, ai);
        let b_lo = _mm256_unpacklo_epi16(br, bi);
        let b_hi = _mm256_unpackhi_epi16(br, bi);
        let e_lo = _mm256_sub_epi32(_mm256_madd_epi16(a_lo, a_lo), _mm256_madd_epi16(b_lo, b_lo));
        let e_hi = _mm256_sub_epi32(_mm256_madd_epi16(a_hi, a_hi), _mm256_madd_epi16(b_hi, b_hi));
        let p16 = _mm256_loadu_si256(w.power[ob].as_ptr().add(i) as *const __m256i);
        let p_lo = _mm256_srai_epi32(_mm256_unpacklo_epi16(p16, p16), 16);
        let p_hi = _mm256_srai_epi32(_mm256_unpackhi_epi16(p16, p16), 16);
        pw_acc = _mm256_add_epi64(pw_acc, mul_epi32_sum64(e_lo, p_lo));
        pw_acc = _mm256_add_epi64(pw_acc, mul_epi32_sum64(e_hi, p_hi));

        let neg_ai = _mm256_sub_epi16(zero, ai);
        let c_lo = _mm256_madd_epi16(_mm256_unpacklo_epi16(ar, neg_ai), _mm256_unpacklo_epi16(bi, br));
        let c_hi = _mm256_madd_epi16(_mm256_unpackhi_epi16(ar, neg_ai), _mm256_unpackhi_epi16(bi, br));
        let c16 = _mm256_loadu_si256(w.cross[ob].as_ptr().add(i) as *const __m256i);
        let cw_lo = _mm256_srai_epi32(_mm256_unpacklo_epi16(c16, c16), 16);
        let cw_hi = _mm256_srai_epi32(_mm256_unpackhi_epi16(c16, c16), 16);
        crs_acc = _mm256_add_epi64(crs_acc, mul_epi32_sum64(c_lo, cw_lo));
        crs_acc = _mm256_add_epi64(crs_acc, mul_epi32_sum64(c_hi, cw_hi));

        i += 16;
    }

    let lin = hsum_epi64(lin_acc);
    let pw = hsum_epi64(pw_acc);
    let crs = hsum_epi64(crs_acc);
    let mut total = FIELD_SCALE * lin + pw + crs;
    for k in 0..DC_LANES {
        total += 2 * FIELD_SCALE * FIELD_SCALE * (dc[k] as i64) * (w.dc[ob][k] as i64);
    }
    let divisor = 2 * FIELD_SCALE * FIELD_SCALE * (head_scale as i64);
    total += (if white { 1i64 } else { -1i64 }) * (w.tempo[ob] as i64) * divisor;
    let score = (total / divisor).clamp(-28000, 28000) as i32;
    if white { score } else { -score }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn eval_v6_avx2(
    w: &V6Weights,
    head_scale: i32,
    f0: &[i16; MAX_WAVE_LANES],
    f1: &[i16; MAX_WAVE_LANES],
    dc: &[i16; DC_LANES],
    piece_count: usize,
    white: bool,
) -> i32 {
    use std::arch::x86_64::*;
    let ob = v6_output_bucket(piece_count);
    let s = if white { f0 } else { f1 };
    let n = if white { f1 } else { f0 };
    let dc_sign: i64 = if white { 1 } else { -1 };

    let zero = _mm256_setzero_si256();
    let qmax = _mm256_set1_epi16(V6_RECT_MAX as i16);
    let mut lin_acc = zero;
    let mut pw_acc = zero;
    let mut crs_acc = zero;
    let mut rect_acc = zero;

    let mut i = 0;
    while i < V6_COH_HALF {
        let sr = _mm256_load_si256(s.as_ptr().add(i) as *const __m256i);
        let si = _mm256_load_si256(s.as_ptr().add(i + V6_COH_HALF) as *const __m256i);
        let nr = _mm256_load_si256(n.as_ptr().add(i) as *const __m256i);
        let ni = _mm256_load_si256(n.as_ptr().add(i + V6_COH_HALF) as *const __m256i);

        let lsr = _mm256_loadu_si256(w.lin_stm[ob].as_ptr().add(i) as *const __m256i);
        let lsi = _mm256_loadu_si256(w.lin_stm[ob].as_ptr().add(i + V6_COH_HALF) as *const __m256i);
        let lnr = _mm256_loadu_si256(w.lin_nstm[ob].as_ptr().add(i) as *const __m256i);
        let lni = _mm256_loadu_si256(w.lin_nstm[ob].as_ptr().add(i + V6_COH_HALF) as *const __m256i);
        let l32 = _mm256_add_epi32(
            _mm256_add_epi32(_mm256_madd_epi16(sr, lsr), _mm256_madd_epi16(si, lsi)),
            _mm256_add_epi32(_mm256_madd_epi16(nr, lnr), _mm256_madd_epi16(ni, lni)),
        );
        lin_acc = _mm256_add_epi64(lin_acc, _mm256_cvtepi32_epi64(_mm256_castsi256_si128(l32)));
        lin_acc = _mm256_add_epi64(lin_acc, _mm256_cvtepi32_epi64(_mm256_extracti128_si256(l32, 1)));

        let s_lo = _mm256_unpacklo_epi16(sr, si);
        let s_hi = _mm256_unpackhi_epi16(sr, si);
        let n_lo = _mm256_unpacklo_epi16(nr, ni);
        let n_hi = _mm256_unpackhi_epi16(nr, ni);
        let es_lo = _mm256_madd_epi16(s_lo, s_lo);
        let es_hi = _mm256_madd_epi16(s_hi, s_hi);
        let en_lo = _mm256_madd_epi16(n_lo, n_lo);
        let en_hi = _mm256_madd_epi16(n_hi, n_hi);
        let ps16 = _mm256_loadu_si256(w.pow_stm[ob].as_ptr().add(i) as *const __m256i);
        let pn16 = _mm256_loadu_si256(w.pow_nstm[ob].as_ptr().add(i) as *const __m256i);
        pw_acc = _mm256_add_epi64(pw_acc, mul_epi32_sum64(es_lo, _mm256_srai_epi32(_mm256_unpacklo_epi16(ps16, ps16), 16)));
        pw_acc = _mm256_add_epi64(pw_acc, mul_epi32_sum64(es_hi, _mm256_srai_epi32(_mm256_unpackhi_epi16(ps16, ps16), 16)));
        pw_acc = _mm256_add_epi64(pw_acc, mul_epi32_sum64(en_lo, _mm256_srai_epi32(_mm256_unpacklo_epi16(pn16, pn16), 16)));
        pw_acc = _mm256_add_epi64(pw_acc, mul_epi32_sum64(en_hi, _mm256_srai_epi32(_mm256_unpackhi_epi16(pn16, pn16), 16)));

        let neg_si = _mm256_sub_epi16(zero, si);
        let ci_lo = _mm256_madd_epi16(_mm256_unpacklo_epi16(sr, neg_si), _mm256_unpacklo_epi16(ni, nr));
        let ci_hi = _mm256_madd_epi16(_mm256_unpackhi_epi16(sr, neg_si), _mm256_unpackhi_epi16(ni, nr));
        let cr_lo = _mm256_madd_epi16(s_lo, n_lo);
        let cr_hi = _mm256_madd_epi16(s_hi, n_hi);
        let cwi16 = _mm256_loadu_si256(w.crs_im[ob].as_ptr().add(i) as *const __m256i);
        let cwr16 = _mm256_loadu_si256(w.crs_re[ob].as_ptr().add(i) as *const __m256i);
        crs_acc = _mm256_add_epi64(crs_acc, mul_epi32_sum64(ci_lo, _mm256_srai_epi32(_mm256_unpacklo_epi16(cwi16, cwi16), 16)));
        crs_acc = _mm256_add_epi64(crs_acc, mul_epi32_sum64(ci_hi, _mm256_srai_epi32(_mm256_unpackhi_epi16(cwi16, cwi16), 16)));
        crs_acc = _mm256_add_epi64(crs_acc, mul_epi32_sum64(cr_lo, _mm256_srai_epi32(_mm256_unpacklo_epi16(cwr16, cwr16), 16)));
        crs_acc = _mm256_add_epi64(crs_acc, mul_epi32_sum64(cr_hi, _mm256_srai_epi32(_mm256_unpackhi_epi16(cwr16, cwr16), 16)));

        i += 16;
    }

    let mut j = 0;
    while j < V6_RECT_LANES {
        let bias = _mm256_loadu_si256(w.rect_bias.as_ptr().add(j) as *const __m256i);
        let sv = _mm256_load_si256(s.as_ptr().add(V6_COH_LANES + j) as *const __m256i);
        let nv = _mm256_load_si256(n.as_ptr().add(V6_COH_LANES + j) as *const __m256i);
        let us = _mm256_min_epi16(_mm256_max_epi16(_mm256_adds_epi16(sv, bias), zero), qmax);
        let un = _mm256_min_epi16(_mm256_max_epi16(_mm256_adds_epi16(nv, bias), zero), qmax);

        let us_lo = _mm256_unpacklo_epi16(us, zero);
        let us_hi = _mm256_unpackhi_epi16(us, zero);
        let un_lo = _mm256_unpacklo_epi16(un, zero);
        let un_hi = _mm256_unpackhi_epi16(un, zero);
        let sqs_lo = _mm256_madd_epi16(us_lo, us_lo);
        let sqs_hi = _mm256_madd_epi16(us_hi, us_hi);
        let sqn_lo = _mm256_madd_epi16(un_lo, un_lo);
        let sqn_hi = _mm256_madd_epi16(un_hi, un_hi);

        let ws16 = _mm256_loadu_si256(w.rect_stm[ob].as_ptr().add(j) as *const __m256i);
        let wn16 = _mm256_loadu_si256(w.rect_nstm[ob].as_ptr().add(j) as *const __m256i);
        rect_acc = _mm256_add_epi64(rect_acc, mul_epi32_sum64(sqs_lo, _mm256_srai_epi32(_mm256_unpacklo_epi16(ws16, ws16), 16)));
        rect_acc = _mm256_add_epi64(rect_acc, mul_epi32_sum64(sqs_hi, _mm256_srai_epi32(_mm256_unpackhi_epi16(ws16, ws16), 16)));
        rect_acc = _mm256_add_epi64(rect_acc, mul_epi32_sum64(sqn_lo, _mm256_srai_epi32(_mm256_unpacklo_epi16(wn16, wn16), 16)));
        rect_acc = _mm256_add_epi64(rect_acc, mul_epi32_sum64(sqn_hi, _mm256_srai_epi32(_mm256_unpackhi_epi16(wn16, wn16), 16)));

        j += 16;
    }

    let lin = hsum_epi64(lin_acc);
    let pw = hsum_epi64(pw_acc);
    let crs = hsum_epi64(crs_acc);
    let rect = hsum_epi64(rect_acc);
    let mut total = FIELD_SCALE * lin + pw + crs + rect;
    for k in 0..DC_LANES {
        total += 2 * FIELD_SCALE * FIELD_SCALE * (dc_sign * (dc[k] as i64)) * (w.dc[ob][k] as i64);
    }
    let divisor = 2 * FIELD_SCALE * FIELD_SCALE * (head_scale as i64);
    total += (w.tempo[ob] as i64) * divisor;
    (total / divisor).clamp(-28000, 28000) as i32
}

#[allow(dead_code)]
fn eval_v5_scalar(
    w: &V5Weights,
    head_scale: i32,
    f0: &[i16; MAX_WAVE_LANES],
    f1: &[i16; MAX_WAVE_LANES],
    dc: &[i16; DC_LANES],
    piece_count: usize,
    white: bool,
) -> i32 {
    let ob = v5_output_bucket(piece_count);
    let mut lin = 0i64;
    let mut pw = 0i64;
    let mut crs = 0i64;
    for i in 0..64 {
        let ar = f0[i] as i64;
        let ai = f0[i + 64] as i64;
        let br = f1[i] as i64;
        let bi = f1[i + 64] as i64;
        lin += (ar - br) * (w.linear[ob][i] as i64) + (ai - bi) * (w.linear[ob][i + 64] as i64);
        pw += (ar * ar + ai * ai - br * br - bi * bi) * (w.power[ob][i] as i64);
        crs += (ar * bi - ai * br) * (w.cross[ob][i] as i64);
    }
    let mut total = FIELD_SCALE * lin + pw + crs;
    for k in 0..DC_LANES {
        total += 2 * FIELD_SCALE * FIELD_SCALE * (dc[k] as i64) * (w.dc[ob][k] as i64);
    }
    let divisor = 2 * FIELD_SCALE * FIELD_SCALE * (head_scale as i64);
    total += (if white { 1i64 } else { -1i64 }) * (w.tempo[ob] as i64) * divisor;
    let score = (total / divisor).clamp(-28000, 28000) as i32;
    if white { score } else { -score }
}

#[allow(dead_code)]
fn eval_v6_scalar(
    w: &V6Weights,
    head_scale: i32,
    f0: &[i16; MAX_WAVE_LANES],
    f1: &[i16; MAX_WAVE_LANES],
    dc: &[i16; DC_LANES],
    piece_count: usize,
    white: bool,
) -> i32 {
    let ob = v6_output_bucket(piece_count);
    let s = if white { f0 } else { f1 };
    let n = if white { f1 } else { f0 };
    let dc_sign: i64 = if white { 1 } else { -1 };
    let mut lin = 0i64;
    let mut pw = 0i64;
    let mut crs = 0i64;
    let mut rect = 0i64;
    for i in 0..V6_COH_HALF {
        let sr = s[i] as i64;
        let si = s[i + V6_COH_HALF] as i64;
        let nr = n[i] as i64;
        let ni = n[i + V6_COH_HALF] as i64;
        lin += sr * (w.lin_stm[ob][i] as i64)
            + si * (w.lin_stm[ob][i + V6_COH_HALF] as i64)
            + nr * (w.lin_nstm[ob][i] as i64)
            + ni * (w.lin_nstm[ob][i + V6_COH_HALF] as i64);
        pw += (sr * sr + si * si) * (w.pow_stm[ob][i] as i64)
            + (nr * nr + ni * ni) * (w.pow_nstm[ob][i] as i64);
        crs += (sr * ni - si * nr) * (w.crs_im[ob][i] as i64)
            + (sr * nr + si * ni) * (w.crs_re[ob][i] as i64);
    }
    for j in 0..V6_RECT_LANES {
        let us = (s[V6_COH_LANES + j] as i32 + w.rect_bias[j] as i32).clamp(0, V6_RECT_MAX) as i64;
        let un = (n[V6_COH_LANES + j] as i32 + w.rect_bias[j] as i32).clamp(0, V6_RECT_MAX) as i64;
        rect += us * us * (w.rect_stm[ob][j] as i64) + un * un * (w.rect_nstm[ob][j] as i64);
    }
    let mut total = FIELD_SCALE * lin + pw + crs + rect;
    for k in 0..DC_LANES {
        total += 2 * FIELD_SCALE * FIELD_SCALE * (dc_sign * (dc[k] as i64)) * (w.dc[ob][k] as i64);
    }
    let divisor = 2 * FIELD_SCALE * FIELD_SCALE * (head_scale as i64);
    total += (w.tempo[ob] as i64) * divisor;
    (total / divisor).clamp(-28000, 28000) as i32
}

#[inline(always)]
fn add_sub_row(dst: &mut [i16; MAX_WAVE_LANES], row: &[i16], add: bool, nl: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            unsafe {
                add_sub_avx2(dst, row, add, nl);
            }
            return;
        }
    }
    if add {
        for i in 0..nl {
            dst[i] = dst[i].wrapping_add(row[i]);
        }
    } else {
        for i in 0..nl {
            dst[i] = dst[i].wrapping_sub(row[i]);
        }
    }
}

#[inline(always)]
fn transfer_row(
    dst: &mut [i16; MAX_WAVE_LANES],
    src: &[i16; MAX_WAVE_LANES],
    rf: &[i16],
    rt: &[i16],
    own_move: bool,
    nl: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            unsafe {
                transfer_avx2(dst, src, rf, rt, own_move, nl);
            }
            return;
        }
    }
    for i in 0..nl {
        let d = rt[i].wrapping_sub(rf[i]);
        dst[i] = if own_move {
            src[i].wrapping_add(d)
        } else {
            src[i].wrapping_sub(d)
        };
    }
}

#[inline(always)]
fn transfer_cap_row(
    dst: &mut [i16; MAX_WAVE_LANES],
    src: &[i16; MAX_WAVE_LANES],
    rf: &[i16],
    rt: &[i16],
    rc: &[i16],
    own_move: bool,
    nl: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            unsafe {
                transfer_cap_avx2(dst, src, rf, rt, rc, own_move, nl);
            }
            return;
        }
    }
    for i in 0..nl {
        let d = rt[i].wrapping_sub(rf[i]).wrapping_add(rc[i]);
        dst[i] = if own_move {
            src[i].wrapping_add(d)
        } else {
            src[i].wrapping_sub(d)
        };
    }
}

#[inline(always)]
fn transfer_castle_row(
    dst: &mut [i16; MAX_WAVE_LANES],
    src: &[i16; MAX_WAVE_LANES],
    kf: &[i16],
    kt: &[i16],
    rf: &[i16],
    rt: &[i16],
    own_move: bool,
    nl: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            unsafe {
                transfer_castle_avx2(dst, src, kf, kt, rf, rt, own_move, nl);
            }
            return;
        }
    }
    for i in 0..nl {
        let d = kt[i].wrapping_sub(kf[i]).wrapping_add(rt[i].wrapping_sub(rf[i]));
        dst[i] = if own_move {
            src[i].wrapping_add(d)
        } else {
            src[i].wrapping_sub(d)
        };
    }
}

// =============================================================================
// Lazy Per-Move Accumulator Stack + Per-Thread Finny Table
// =============================================================================

#[derive(Copy, Clone, Eq, PartialEq)]
#[repr(u8)]
pub enum AccState {
    NeedRefresh = 0,
    NeedUpdate = 1,
    Computed = 2,
}

#[derive(Clone)]
pub struct WaveFinnyEntry {
    pub field: AlignedField,
    pub bb: [[u64; 6]; 2],
    pub revision: u64,
}

impl Default for WaveFinnyEntry {
    fn default() -> Self {
        Self {
            field: AlignedField::default(),
            bb: [[0; 6]; 2],
            revision: 0,
        }
    }
}

pub struct WaveFinnyTable {
    entries: Box<[WaveFinnyEntry]>,
}

impl Default for WaveFinnyTable {
    fn default() -> Self {
        Self::new()
    }
}

impl WaveFinnyTable {
    pub fn new() -> Self {
        Self {
            entries: vec![WaveFinnyEntry::default(); 2 * V5_BUCKETS * 2].into_boxed_slice(),
        }
    }

    #[inline(always)]
    fn entry_mut(&mut self, pov: usize, bk: usize, hm_idx: usize) -> &mut WaveFinnyEntry {
        &mut self.entries[(pov * V5_BUCKETS + bk) * 2 + hm_idx]
    }
}

#[derive(Clone)]
pub struct WaveAccNode {
    pub field: [AlignedField; 2],
    pub bucket: [i16; 2],
    pub hmirror: [i16; 2],
    pub ksq: [i16; 2],
    pub state: [AccState; 2],
    pub mv: Move,
    pub moved: i8,
    pub captured: i8,
    pub revision: u64,
}

impl Default for WaveAccNode {
    fn default() -> Self {
        Self {
            field: [AlignedField::default(), AlignedField::default()],
            bucket: [-1, -1],
            hmirror: [0, 0],
            ksq: [4, 60],
            state: [AccState::NeedRefresh, AccState::NeedRefresh],
            mv: Move::NONE,
            moved: 0,
            captured: 0,
            revision: 0,
        }
    }
}

pub struct WaveEvaluator {
    pub stack: Vec<WaveAccNode>,
    pub finny: WaveFinnyTable,
    pub has_avx2: bool,
}

impl WaveEvaluator {
    pub fn new() -> Self {
        let has_avx2 = {
            #[cfg(target_arch = "x86_64")]
            {
                is_x86_feature_detected!("avx2")
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                false
            }
        };
        Self {
            stack: vec![WaveAccNode::default(); WAVE_STACK_SIZE],
            finny: WaveFinnyTable::new(),
            has_avx2,
        }
    }

    pub fn reset_root(&mut self, b: &Board, model: &WaveModel) {
        self.refresh_pov(0, 0, b, model);
        self.refresh_pov(0, 1, b, model);
    }

    #[inline(always)]
    pub fn push_move(&mut self, ply: usize, m: Move, moved: i8, captured: i8, model: &WaveModel) {
        let next = ply + 1;
        if next >= self.stack.len() {
            return;
        }
        let rev = model.revision;
        let prev_ksq = self.stack[ply].ksq;
        let prev_bk = self.stack[ply].bucket;
        let prev_hm = self.stack[ply].hmirror;
        let prev_rev = self.stack[ply].revision;

        let mut ksq = prev_ksq;
        let mut bucket = prev_bk;
        let mut hmirror = prev_hm;
        let mut state = [AccState::NeedUpdate, AccState::NeedUpdate];

        if moved.unsigned_abs() as usize == KING {
            let side = if moved > 0 { WHITE } else { BLACK };
            let to = m.to();
            ksq[side] = to as i16;
            let own_k = if side != 0 { to ^ 56 } else { to };
            let (new_bk, new_hm) = own_king_bucket(own_k);
            if new_bk as i16 != prev_bk[side] || new_hm as i16 != prev_hm[side] {
                bucket[side] = new_bk as i16;
                hmirror[side] = new_hm as i16;
                state[side] = AccState::NeedRefresh;
            }
        }
        if prev_rev != rev {
            state = [AccState::NeedRefresh, AccState::NeedRefresh];
        }

        let node = &mut self.stack[next];
        node.ksq = ksq;
        node.bucket = bucket;
        node.hmirror = hmirror;
        node.state = state;
        node.mv = m;
        node.moved = moved;
        node.captured = captured;
        node.revision = rev;
    }

    #[inline(always)]
    pub fn push_null(&mut self, ply: usize) {
        let next = ply + 1;
        if next >= self.stack.len() {
            return;
        }
        let (left, right) = self.stack.split_at_mut(next);
        let prev = &left[ply];
        let cur = &mut right[0];
        cur.ksq = prev.ksq;
        cur.bucket = prev.bucket;
        cur.hmirror = prev.hmirror;
        cur.state = prev.state;
        cur.mv = Move::NONE;
        cur.moved = 0;
        cur.captured = 0;
        cur.revision = prev.revision;
        if prev.state[0] == AccState::Computed {
            cur.field[0] = prev.field[0];
        }
        if prev.state[1] == AccState::Computed {
            cur.field[1] = prev.field[1];
        }
    }

    fn refresh_pov(&mut self, ply: usize, pov: usize, b: &Board, model: &WaveModel) {
        let king_sq = (b.king_sq[pov] as usize).min(63);
        let own_k = if pov != 0 { king_sq ^ 56 } else { king_sq };
        let (bk, hm) = own_king_bucket(own_k);
        let hm_idx = usize::from(hm != 0);
        let nl = model.lanes();
        let rev = model.revision;

        let fe = self.finny.entry_mut(pov, bk, hm_idx);
        if fe.revision != rev {
            fe.field = AlignedField::default();
            fe.bb = [[0; 6]; 2];
            fe.revision = rev;
        }

        for c in 0..2 {
            let own = c == pov;
            for pt in 1..=6 {
                let cur_bb = b.occupied[c] & b.by_type[pt];
                let old_bb = fe.bb[c][pt - 1];
                if cur_bb == old_bb {
                    continue;
                }
                let piece = if c == WHITE { pt as i8 } else { -(pt as i8) };
                let mut rem = old_bb & !cur_bb;
                let mut add = cur_bb & !old_bb;
                while rem != 0 {
                    let sq = pop_lsb(&mut rem);
                    add_sub_row(&mut fe.field.0, model.row(pov, bk, hm, piece, sq), !own, nl);
                }
                while add != 0 {
                    let sq = pop_lsb(&mut add);
                    add_sub_row(&mut fe.field.0, model.row(pov, bk, hm, piece, sq), own, nl);
                }
                fe.bb[c][pt - 1] = cur_bb;
            }
        }

        let node = &mut self.stack[ply];
        node.ksq[pov] = king_sq as i16;
        node.bucket[pov] = bk as i16;
        node.hmirror[pov] = hm as i16;
        node.field[pov].0[..nl].copy_from_slice(&fe.field.0[..nl]);
        node.state[pov] = AccState::Computed;
        node.revision = rev;
    }

    fn ensure_pov(&mut self, ply: usize, pov: usize, b: &Board, model: &WaveModel) {
        if self.stack[ply].revision != model.revision {
            self.refresh_pov(ply, pov, b, model);
            return;
        }
        if self.stack[ply].state[pov] == AccState::Computed {
            return;
        }

        // Walk back to find the nearest Computed ancestor (or NeedRefresh)
        let mut cur = ply;
        while cur > 0
            && self.stack[cur].revision == model.revision
            && self.stack[cur].state[pov] == AccState::NeedUpdate
        {
            cur -= 1;
        }

        if self.stack[cur].revision != model.revision
            || self.stack[cur].state[pov] != AccState::Computed
        {
            self.refresh_pov(ply, pov, b, model);
            return;
        }

        let nl = model.lanes();
        for p in (cur + 1)..=ply {
            if self.stack[p].state[pov] == AccState::Computed {
                continue;
            }
            if self.stack[p].moved == 0 {
                // Null move copy
                let (left, right) = self.stack.split_at_mut(p);
                right[0].field[pov].0[..nl].copy_from_slice(&left[p - 1].field[pov].0[..nl]);
                right[0].state[pov] = AccState::Computed;
                continue;
            }

            let (left, right) = self.stack.split_at_mut(p);
            let prev = &left[p - 1];
            let node = &mut right[0];
            let bk = node.bucket[pov] as usize;
            let hm = node.hmirror[pov] as usize;
            let mv = node.moved;
            let cap = node.captured;
            let m = node.mv;
            let own_move = (mv > 0) == (pov == 0);
            let from = m.from();
            let to = m.to();

            if m.is_castle() {
                let wh = mv > 0;
                let rank = if wh { 0 } else { 56 };
                let (rfrom, rto) = if to > from {
                    (rank + 7, rank + 5)
                } else {
                    (rank, rank + 3)
                };
                let rook = if wh { ROOK as i8 } else { -(ROOK as i8) };
                transfer_castle_row(
                    &mut node.field[pov].0,
                    &prev.field[pov].0,
                    model.row(pov, bk, hm, mv, from),
                    model.row(pov, bk, hm, mv, to),
                    model.row(pov, bk, hm, rook, rfrom),
                    model.row(pov, bk, hm, rook, rto),
                    own_move,
                    nl,
                );
            } else {
                let wh = mv > 0;
                let placed = if m.is_promo() {
                    if wh {
                        m.promo_type() as i8
                    } else {
                        -(m.promo_type() as i8)
                    }
                } else {
                    mv
                };
                let rf = model.row(pov, bk, hm, mv, from);
                let rt = model.row(pov, bk, hm, placed, to);
                if cap == 0 && !m.is_ep() {
                    transfer_row(&mut node.field[pov].0, &prev.field[pov].0, rf, rt, own_move, nl);
                } else {
                    let cap_sq = if m.is_ep() {
                        if wh { to - 8 } else { to + 8 }
                    } else {
                        to
                    };
                    let cap_piece = if m.is_ep() {
                        if wh { -(PAWN as i8) } else { PAWN as i8 }
                    } else {
                        cap
                    };
                    let rc = model.row(pov, bk, hm, cap_piece, cap_sq);
                    transfer_cap_row(
                        &mut node.field[pov].0,
                        &prev.field[pov].0,
                        rf,
                        rt,
                        rc,
                        own_move,
                        nl,
                    );
                }
            }
            node.state[pov] = AccState::Computed;
        }
    }

    #[inline(always)]
    pub fn evaluate(&mut self, ply: usize, b: &Board, model: &WaveModel) -> i32 {
        let idx = if ply < self.stack.len() {
            ply
        } else {
            self.stack.len() - 1
        };
        if self.stack[idx].state[0] != AccState::Computed
            || self.stack[idx].revision != model.revision
        {
            self.ensure_pov(idx, 0, b, model);
        }
        if self.stack[idx].state[1] != AccState::Computed
            || self.stack[idx].revision != model.revision
        {
            self.ensure_pov(idx, 1, b, model);
        }
        let piece_count = b.piece_count() as usize;
        let mut dc = [0i16; DC_LANES];
        for k in 0..DC_LANES {
            let bt = b.by_type[k + 1];
            dc[k] = ((bt & b.occupied[WHITE]).count_ones() as i16)
                - ((bt & b.occupied[BLACK]).count_ones() as i16);
        }
        let white = b.side == WHITE;
        let node = &self.stack[idx];
        let f0 = &node.field[0].0;
        let f1 = &node.field[1].0;
        match &model.weights {
            WaveWeights::V6(w) => {
                #[cfg(target_arch = "x86_64")]
                if self.has_avx2 {
                    return unsafe { eval_v6_avx2(w, model.head_scale, f0, f1, &dc, piece_count, white) };
                }
                eval_v6_scalar(w, model.head_scale, f0, f1, &dc, piece_count, white)
            }
            WaveWeights::V5(w) => {
                #[cfg(target_arch = "x86_64")]
                if self.has_avx2 {
                    return unsafe { eval_v5_avx2(w, model.head_scale, f0, f1, &dc, piece_count, white) };
                }
                eval_v5_scalar(w, model.head_scale, f0, f1, &dc, piece_count, white)
            }
        }
    }

    pub fn eval_fresh(&mut self, b: &Board, model: &WaveModel) -> i32 {
        self.reset_root(b, model);
        self.evaluate(0, b, model)
    }
}

pub fn eval_material_fallback(b: &Board) -> i32 {
    let mut score = 0i32;
    for pt in 1..=5 {
        let w = (b.occupied[WHITE] & b.by_type[pt]).count_ones() as i32;
        let bl = (b.occupied[BLACK] & b.by_type[pt]).count_ones() as i32;
        score += (w - bl) * piece_value(pt);
    }
    if b.side == WHITE {
        score
    } else {
        -score
    }
}
