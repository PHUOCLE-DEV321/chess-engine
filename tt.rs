use crate::types::*;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};

pub const FLAG_NONE: u8 = 0;
pub const FLAG_EXACT: u8 = 1;
pub const FLAG_LOWER: u8 = 2;
pub const FLAG_UPPER: u8 = 3;

#[derive(Copy, Clone, Default)]
pub struct TTEntry {
    pub mv: Move,
    pub score: i16,
    pub eval: i16,
    pub depth: i8,
    pub flag: u8,
    pub gen: u8,
}

#[inline(always)]
fn pack_data(e: TTEntry) -> u64 {
    (e.mv.0 as u64)
        | ((e.score as u16 as u64) << 16)
        | ((e.eval as u16 as u64) << 32)
        | ((e.depth as u8 as u64) << 48)
        | (((e.flag & 3) as u64) << 56)
        | (((e.gen & 0x3F) as u64) << 58)
}

#[inline(always)]
fn unpack_data(data: u64) -> TTEntry {
    TTEntry {
        mv: Move(data as u16),
        score: (data >> 16) as u16 as i16,
        eval: (data >> 32) as u16 as i16,
        depth: (data >> 48) as u8 as i8,
        flag: ((data >> 56) & 3) as u8,
        gen: ((data >> 58) & 0x3F) as u8,
    }
}

#[inline(always)]
pub fn score_to_tt(score: i32, ply: usize) -> i16 {
    if score >= SCORE_MATE_IN_MAX {
        (score + ply as i32) as i16
    } else if score <= -SCORE_MATE_IN_MAX {
        (score - ply as i32) as i16
    } else {
        score as i16
    }
}

#[inline(always)]
pub fn score_from_tt(score: i16, ply: usize) -> i32 {
    let s = score as i32;
    if s >= SCORE_MATE_IN_MAX {
        s - ply as i32
    } else if s <= -SCORE_MATE_IN_MAX {
        s + ply as i32
    } else {
        s
    }
}

struct TTSlot {
    key: AtomicU64,
    data: AtomicU64,
}

pub struct TranspositionTable {
    slots: Box<[TTSlot]>,
    mask: usize,
    generation: AtomicU8,
}

impl TranspositionTable {
    pub fn new(mb: usize) -> Self {
        let mut tt = Self {
            slots: Vec::new().into_boxed_slice(),
            mask: 0,
            generation: AtomicU8::new(0),
        };
        tt.resize(mb);
        tt
    }

    pub fn resize(&mut self, mb: usize) {
        let bytes = mb.clamp(1, 65536) * 1024 * 1024;
        let slot_size = std::mem::size_of::<TTSlot>();
        let mut count = (bytes / slot_size).max(1024);
        // Round down to power of two
        count = 1usize << (usize::BITS - 1 - count.leading_zeros());
        let mut v = Vec::with_capacity(count);
        for _ in 0..count {
            v.push(TTSlot {
                key: AtomicU64::new(0),
                data: AtomicU64::new(0),
            });
        }
        self.slots = v.into_boxed_slice();
        self.mask = count - 1;
        self.generation.store(0, Ordering::Relaxed);
    }

    pub fn clear(&self) {
        for slot in self.slots.iter() {
            slot.key.store(0, Ordering::Relaxed);
            slot.data.store(0, Ordering::Relaxed);
        }
        self.generation.store(0, Ordering::Relaxed);
    }

    #[inline(always)]
    pub fn new_search(&self) {
        let g = self.generation.load(Ordering::Relaxed);
        self.generation.store(g.wrapping_add(1) & 0x3F, Ordering::Relaxed);
    }

    #[inline(always)]
    pub fn probe(&self, hash: u64) -> Option<TTEntry> {
        let idx = (hash as usize) & self.mask;
        let slot = unsafe { self.slots.get_unchecked(idx) };
        let data = slot.data.load(Ordering::Relaxed);
        let key = slot.key.load(Ordering::Relaxed);
        if (key ^ data) == hash {
            let entry = unpack_data(data);
            if entry.flag != FLAG_NONE || !entry.mv.is_none() {
                return Some(entry);
            }
        }
        None
    }

    #[inline(always)]
    pub fn store(&self, hash: u64, mv: Move, score: i32, eval: i32, depth: i32, flag: u8, ply: usize) {
        let idx = (hash as usize) & self.mask;
        let slot = unsafe { self.slots.get_unchecked(idx) };
        let old_data = slot.data.load(Ordering::Relaxed);
        let old_key = slot.key.load(Ordering::Relaxed);
        let same_key = (old_key ^ old_data) == hash;
        let old = unpack_data(old_data);
        let cur_gen = self.generation.load(Ordering::Relaxed);

        let replace = !same_key
            || old.gen != cur_gen
            || flag == FLAG_EXACT
            || depth >= (old.depth as i32) - 2;

        if !replace {
            return;
        }

        let keep_mv = if mv.is_none() && same_key { old.mv } else { mv };
        let entry = TTEntry {
            mv: keep_mv,
            score: score_to_tt(score, ply),
            eval: eval.clamp(-30000, 30000) as i16,
            depth: depth.clamp(-128, 127) as i8,
            flag,
            gen: cur_gen,
        };
        let data = pack_data(entry);
        slot.key.store(hash ^ data, Ordering::Relaxed);
        slot.data.store(data, Ordering::Relaxed);
    }

    pub fn hashfull(&self) -> u32 {
        let sample = self.slots.len().min(1000);
        if sample == 0 {
            return 0;
        }
        let cur_gen = self.generation.load(Ordering::Relaxed);
        let mut used = 0u32;
        for slot in &self.slots[..sample] {
            let data = slot.data.load(Ordering::Relaxed);
            if data != 0 {
                let e = unpack_data(data);
                if e.flag != FLAG_NONE && e.gen == cur_gen {
                    used += 1;
                }
            }
        }
        (used * 1000) / (sample as u32)
    }
}
