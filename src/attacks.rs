use std::sync::OnceLock;

#[derive(Copy, Clone)]
struct Magic {
    mask: u64,
    magic: u64,
    offset: u32,
    shift: u8,
}

pub struct AttackTables {
    pub pawn_attacks: [[u64; 64]; 2],
    pub knight_attacks: [u64; 64],
    pub king_attacks: [u64; 64],
    bishop_magics: [Magic; 64],
    rook_magics: [Magic; 64],
    bishop_table: Box<[u64]>,
    rook_table: Box<[u64]>,
}

const NOT_A_FILE: u64 = 0xFEFE_FEFE_FEFE_FEFE;
const NOT_H_FILE: u64 = 0x7F7F_7F7F_7F7F_7F7F;
const NOT_AB_FILE: u64 = 0xFCFC_FCFC_FCFC_FCFC;
const NOT_GH_FILE: u64 = 0x3F3F_3F3F_3F3F_3F3F;

#[inline(always)]
fn next_rand(s: &mut u64) -> u64 {
    *s ^= *s >> 12;
    *s ^= *s << 25;
    *s ^= *s >> 27;
    s.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

#[inline(always)]
fn sparse_rand(s: &mut u64) -> u64 {
    next_rand(s) & next_rand(s) & next_rand(s)
}

fn sliding_attacks(sq: usize, occ: u64, dirs: &[(i32, i32)]) -> u64 {
    let mut atk = 0u64;
    let r0 = (sq >> 3) as i32;
    let f0 = (sq & 7) as i32;
    for &(dr, df) in dirs {
        let mut r = r0 + dr;
        let mut f = f0 + df;
        while (0..8).contains(&r) && (0..8).contains(&f) {
            let bit = 1u64 << ((r as usize) * 8 + (f as usize));
            atk |= bit;
            if (occ & bit) != 0 {
                break;
            }
            r += dr;
            f += df;
        }
    }
    atk
}

fn bishop_mask(sq: usize) -> u64 {
    let mut mask = 0u64;
    let r0 = (sq >> 3) as i32;
    let f0 = (sq & 7) as i32;
    for &(dr, df) in &[(1, 1), (1, -1), (-1, 1), (-1, -1)] {
        let mut r = r0 + dr;
        let mut f = f0 + df;
        while r > 0 && r < 7 && f > 0 && f < 7 {
            mask |= 1u64 << ((r as usize) * 8 + (f as usize));
            r += dr;
            f += df;
        }
    }
    mask
}

fn rook_mask(sq: usize) -> u64 {
    let mut mask = 0u64;
    let r0 = (sq >> 3) as i32;
    let f0 = (sq & 7) as i32;
    for r in (r0 + 1)..7 {
        mask |= 1u64 << ((r as usize) * 8 + f0 as usize);
    }
    for r in 1..r0 {
        mask |= 1u64 << ((r as usize) * 8 + f0 as usize);
    }
    for f in (f0 + 1)..7 {
        mask |= 1u64 << ((r0 as usize) * 8 + f as usize);
    }
    for f in 1..f0 {
        mask |= 1u64 << ((r0 as usize) * 8 + f as usize);
    }
    mask
}

fn build_magics(is_rook: bool) -> ([Magic; 64], Box<[u64]>) {
    let dirs: &[(i32, i32)] = if is_rook {
        &[(1, 0), (-1, 0), (0, 1), (0, -1)]
    } else {
        &[(1, 1), (1, -1), (-1, 1), (-1, -1)]
    };

    let total_size = if is_rook { 102_400 } else { 5_248 };
    let mut table = vec![0u64; total_size];
    let mut magics = [Magic {
        mask: 0,
        magic: 0,
        offset: 0,
        shift: 0,
    }; 64];

    let mut seed = if is_rook {
        0x9E37_79B9_7F4A_7C15u64
    } else {
        0xC2B2_AE3D_27D4_EB4Fu64
    };
    let mut offset = 0usize;
    let mut occs = [0u64; 4096];
    let mut atks = [0u64; 4096];
    let mut epoch = vec![0u32; 4096];
    let mut cur_epoch = 0u32;

    for sq in 0..64 {
        let mask = if is_rook {
            rook_mask(sq)
        } else {
            bishop_mask(sq)
        };
        let bits = mask.count_ones() as usize;
        let shift = (64 - bits) as u8;
        let size = 1usize << bits;

        let mut subset = 0u64;
        for i in 0..size {
            occs[i] = subset;
            atks[i] = sliding_attacks(sq, subset, dirs);
            subset = subset.wrapping_sub(mask) & mask;
        }

        let found_magic;
        loop {
            let candidate = sparse_rand(&mut seed);
            if ((mask.wrapping_mul(candidate)) & 0xFF00_0000_0000_0000).count_ones() < 6 {
                continue;
            }
            cur_epoch = cur_epoch.wrapping_add(1);
            if cur_epoch == 0 {
                epoch.fill(0);
                cur_epoch = 1;
            }
            let slice = &mut table[offset..offset + size];
            let mut ok = true;
            for i in 0..size {
                let idx = (occs[i].wrapping_mul(candidate) >> shift) as usize;
                if epoch[idx] != cur_epoch {
                    epoch[idx] = cur_epoch;
                    slice[idx] = atks[i];
                } else if slice[idx] != atks[i] {
                    ok = false;
                    break;
                }
            }
            if ok {
                found_magic = candidate;
                break;
            }
        }

        magics[sq] = Magic {
            mask,
            magic: found_magic,
            offset: offset as u32,
            shift,
        };
        offset += size;
    }

    (magics, table.into_boxed_slice())
}

pub fn attacks() -> &'static AttackTables {
    static T: OnceLock<AttackTables> = OnceLock::new();
    T.get_or_init(|| {
        let mut pawn_attacks = [[0u64; 64]; 2];
        let mut knight_attacks = [0u64; 64];
        let mut king_attacks = [0u64; 64];

        for sq in 0..64 {
            let b = 1u64 << sq;
            pawn_attacks[0][sq] = ((b & NOT_A_FILE) << 7) | ((b & NOT_H_FILE) << 9);
            pawn_attacks[1][sq] = ((b & NOT_H_FILE) >> 7) | ((b & NOT_A_FILE) >> 9);

            knight_attacks[sq] = ((b & NOT_A_FILE) << 15)
                | ((b & NOT_H_FILE) << 17)
                | ((b & NOT_AB_FILE) << 6)
                | ((b & NOT_GH_FILE) << 10)
                | ((b & NOT_H_FILE) >> 15)
                | ((b & NOT_A_FILE) >> 17)
                | ((b & NOT_GH_FILE) >> 6)
                | ((b & NOT_AB_FILE) >> 10);

            let h = b | ((b & NOT_A_FILE) >> 1) | ((b & NOT_H_FILE) << 1);
            king_attacks[sq] = (h | (h << 8) | (h >> 8)) ^ b;
        }

        let (bishop_magics, bishop_table) = build_magics(false);
        let (rook_magics, rook_table) = build_magics(true);

        AttackTables {
            pawn_attacks,
            knight_attacks,
            king_attacks,
            bishop_magics,
            rook_magics,
            bishop_table,
            rook_table,
        }
    })
}

impl AttackTables {
    #[inline(always)]
    pub fn bishop_attacks(&self, sq: usize, occ: u64) -> u64 {
        let m = unsafe { *self.bishop_magics.get_unchecked(sq) };
        let idx = ((occ & m.mask).wrapping_mul(m.magic) >> m.shift) as usize;
        unsafe { *self.bishop_table.get_unchecked(m.offset as usize + idx) }
    }

    #[inline(always)]
    pub fn rook_attacks(&self, sq: usize, occ: u64) -> u64 {
        let m = unsafe { *self.rook_magics.get_unchecked(sq) };
        let idx = ((occ & m.mask).wrapping_mul(m.magic) >> m.shift) as usize;
        unsafe { *self.rook_table.get_unchecked(m.offset as usize + idx) }
    }

    #[allow(dead_code)]
    #[inline(always)]
    pub fn queen_attacks(&self, sq: usize, occ: u64) -> u64 {
        self.bishop_attacks(sq, occ) | self.rook_attacks(sq, occ)
    }
}
