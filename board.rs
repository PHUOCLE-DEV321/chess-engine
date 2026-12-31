use crate::attacks::attacks;
use crate::types::*;
use crate::zobrist::zobrist;

#[derive(Copy, Clone)]
pub struct Undo {
    pub moved: i8,
    pub captured: i8,
    pub castling: u8,
    pub ep_sq: i8,
    pub halfmove: u16,
    pub hash: u64,
    pub pawn_hash: u64,
}

#[derive(Clone)]
pub struct Board {
    pub occupied: [u64; 2],
    pub by_type: [u64; 7],
    pub squares: [i8; 64],
    pub king_sq: [u8; 2],
    pub side: usize,
    pub castling: u8,
    pub ep_sq: i8,
    pub halfmove: u16,
    pub fullmove: u16,
    pub hash: u64,
    pub pawn_hash: u64,
    pub key_history: Vec<u64>,
}

impl Default for Board {
    fn default() -> Self {
        Self::startpos()
    }
}

impl Board {
    pub const STARTPOS: &'static str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

    pub fn startpos() -> Self {
        Self::from_fen(Self::STARTPOS).expect("valid startpos FEN")
    }

    pub fn from_fen(fen: &str) -> Result<Self, String> {
        let mut parts = fen.split_whitespace();
        let board_part = parts.next().ok_or("Missing board part in FEN")?;
        let side_part = parts.next().unwrap_or("w");
        let castle_part = parts.next().unwrap_or("-");
        let ep_part = parts.next().unwrap_or("-");
        let hm_part = parts.next().unwrap_or("0");
        let fm_part = parts.next().unwrap_or("1");

        let mut b = Board {
            occupied: [0; 2],
            by_type: [0; 7],
            squares: [0; 64],
            king_sq: [4, 60],
            side: WHITE,
            castling: 0,
            ep_sq: -1,
            halfmove: 0,
            fullmove: 1,
            hash: 0,
            pawn_hash: 0,
            key_history: Vec::with_capacity(256),
        };

        let mut rank = 7i32;
        let mut file = 0i32;
        for ch in board_part.chars() {
            match ch {
                '/' => {
                    rank -= 1;
                    file = 0;
                }
                '1'..='8' => {
                    file += (ch as u8 - b'0') as i32;
                }
                _ => {
                    if !(0..8).contains(&rank) || !(0..8).contains(&file) {
                        return Err(format!("Invalid square in FEN: {}", fen));
                    }
                    let (c, pt) = match ch {
                        'P' => (WHITE, PAWN),
                        'N' => (WHITE, KNIGHT),
                        'B' => (WHITE, BISHOP),
                        'R' => (WHITE, ROOK),
                        'Q' => (WHITE, QUEEN),
                        'K' => (WHITE, KING),
                        'p' => (BLACK, PAWN),
                        'n' => (BLACK, KNIGHT),
                        'b' => (BLACK, BISHOP),
                        'r' => (BLACK, ROOK),
                        'q' => (BLACK, QUEEN),
                        'k' => (BLACK, KING),
                        _ => return Err(format!("Invalid piece '{}' in FEN", ch)),
                    };
                    let sq = (rank as usize) * 8 + (file as usize);
                    let piece = if c == WHITE { pt as i8 } else { -(pt as i8) };
                    b.put_piece(sq, c, pt, piece);
                    if pt == KING {
                        b.king_sq[c] = sq as u8;
                    }
                    file += 1;
                }
            }
        }

        b.side = match side_part {
            "w" => WHITE,
            "b" => BLACK,
            _ => return Err(format!("Invalid side '{}' in FEN", side_part)),
        };

        for ch in castle_part.chars() {
            match ch {
                'K' => b.castling |= WK_CASTLE,
                'Q' => b.castling |= WQ_CASTLE,
                'k' => b.castling |= BK_CASTLE,
                'q' => b.castling |= BQ_CASTLE,
                '-' => {}
                _ => return Err(format!("Invalid castling '{}' in FEN", castle_part)),
            }
        }

        if ep_part != "-" {
            if let Some(sq) = square_from_str(ep_part) {
                b.ep_sq = sq as i8;
            }
        }

        b.halfmove = hm_part.parse::<u16>().unwrap_or(0);
        b.fullmove = fm_part.parse::<u16>().unwrap_or(1).max(1);
        b.recompute_hashes();
        b.key_history.push(b.hash);
        Ok(b)
    }

    pub fn to_fen(&self) -> String {
        let mut s = String::with_capacity(80);
        for rank in (0..8).rev() {
            let mut empty = 0;
            for file in 0..8 {
                let p = self.squares[rank * 8 + file];
                if p == 0 {
                    empty += 1;
                } else {
                    if empty > 0 {
                        s.push((b'0' + empty) as char);
                        empty = 0;
                    }
                    let ch = match p {
                        1 => 'P',
                        2 => 'N',
                        3 => 'B',
                        4 => 'R',
                        5 => 'Q',
                        6 => 'K',
                        -1 => 'p',
                        -2 => 'n',
                        -3 => 'b',
                        -4 => 'r',
                        -5 => 'q',
                        -6 => 'k',
                        _ => '?',
                    };
                    s.push(ch);
                }
            }
            if empty > 0 {
                s.push((b'0' + empty) as char);
            }
            if rank > 0 {
                s.push('/');
            }
        }
        s.push(' ');
        s.push(if self.side == WHITE { 'w' } else { 'b' });
        s.push(' ');
        if self.castling == 0 {
            s.push('-');
        } else {
            if (self.castling & WK_CASTLE) != 0 {
                s.push('K');
            }
            if (self.castling & WQ_CASTLE) != 0 {
                s.push('Q');
            }
            if (self.castling & BK_CASTLE) != 0 {
                s.push('k');
            }
            if (self.castling & BQ_CASTLE) != 0 {
                s.push('q');
            }
        }
        s.push(' ');
        if self.ep_sq >= 0 {
            let sq = self.ep_sq as usize;
            s.push((b'a' + (sq & 7) as u8) as char);
            s.push((b'1' + (sq >> 3) as u8) as char);
        } else {
            s.push('-');
        }
        s.push_str(&format!(" {} {}", self.halfmove, self.fullmove));
        s
    }

    pub fn recompute_hashes(&mut self) {
        let z = zobrist();
        let mut h = 0u64;
        let mut ph = 0u64;
        for sq in 0..64 {
            let p = self.squares[sq];
            if p != 0 {
                let c = if p > 0 { WHITE } else { BLACK };
                let pt = p.unsigned_abs() as usize;
                let k = z.psq[c][pt][sq];
                h ^= k;
                if pt == PAWN {
                    ph ^= k;
                }
            }
        }
        if self.side == BLACK {
            h ^= z.side;
        }
        h ^= z.castling[self.castling as usize];
        if self.ep_sq >= 0 {
            h ^= z.ep[(self.ep_sq as usize) & 7];
        }
        self.hash = h;
        self.pawn_hash = ph;
    }

    #[inline(always)]
    fn put_piece(&mut self, sq: usize, c: usize, pt: usize, piece: i8) {
        let bit = 1u64 << sq;
        self.occupied[c] |= bit;
        self.by_type[pt] |= bit;
        self.squares[sq] = piece;
    }

    #[inline(always)]
    fn remove_piece(&mut self, sq: usize, c: usize, pt: usize) {
        let bit = 1u64 << sq;
        self.occupied[c] &= !bit;
        self.by_type[pt] &= !bit;
        self.squares[sq] = 0;
    }

    #[inline(always)]
    pub fn all_occupied(&self) -> u64 {
        self.occupied[0] | self.occupied[1]
    }

    #[inline(always)]
    pub fn piece_count(&self) -> u32 {
        self.all_occupied().count_ones()
    }

    #[inline(always)]
    pub fn has_non_pawn_material(&self, side: usize) -> bool {
        (self.occupied[side] & (self.by_type[KNIGHT] | self.by_type[BISHOP] | self.by_type[ROOK] | self.by_type[QUEEN])) != 0
    }

    #[inline(always)]
    pub fn is_square_attacked(&self, sq: usize, by_side: usize) -> bool {
        let atk = attacks();
        let occ = self.all_occupied();
        let them = self.occupied[by_side];

        if (atk.pawn_attacks[by_side ^ 1][sq] & (them & self.by_type[PAWN])) != 0 {
            return true;
        }
        if (atk.knight_attacks[sq] & (them & self.by_type[KNIGHT])) != 0 {
            return true;
        }
        if (atk.king_attacks[sq] & (them & self.by_type[KING])) != 0 {
            return true;
        }
        let bq = them & (self.by_type[BISHOP] | self.by_type[QUEEN]);
        if bq != 0 && (atk.bishop_attacks(sq, occ) & bq) != 0 {
            return true;
        }
        let rq = them & (self.by_type[ROOK] | self.by_type[QUEEN]);
        if rq != 0 && (atk.rook_attacks(sq, occ) & rq) != 0 {
            return true;
        }
        false
    }

    #[inline(always)]
    pub fn in_check(&self) -> bool {
        self.is_square_attacked(self.king_sq[self.side] as usize, self.side ^ 1)
    }

    #[inline(always)]
    pub fn is_capture(&self, m: Move) -> bool {
        self.squares[m.to()] != 0 || m.is_ep()
    }

    #[inline(always)]
    pub fn is_noisy(&self, m: Move) -> bool {
        self.is_capture(m) || m.is_promo()
    }

    #[inline(always)]
    pub fn captured_piece_type(&self, m: Move) -> usize {
        if m.is_ep() {
            PAWN
        } else {
            self.squares[m.to()].unsigned_abs() as usize
        }
    }

    pub fn make_move(&mut self, m: Move) -> Undo {
        let z = zobrist();
        let us = self.side;
        let them = us ^ 1;
        let from = m.from();
        let to = m.to();
        let moved = self.squares[from];
        let pt = moved.unsigned_abs() as usize;

        let mut captured = self.squares[to];
        let undo = Undo {
            moved,
            captured,
            castling: self.castling,
            ep_sq: self.ep_sq,
            halfmove: self.halfmove,
            hash: self.hash,
            pawn_hash: self.pawn_hash,
        };

        if self.ep_sq >= 0 {
            self.hash ^= z.ep[(self.ep_sq as usize) & 7];
            self.ep_sq = -1;
        }
        self.hash ^= z.castling[self.castling as usize];

        let mut h_delta = z.side;
        let mut ph_delta = 0u64;

        // Remove moving piece
        self.remove_piece(from, us, pt);
        let k_from = z.psq[us][pt][from];
        h_delta ^= k_from;
        if pt == PAWN {
            ph_delta ^= k_from;
        }

        // Remove captured piece
        if m.is_ep() {
            let cap_sq = if us == WHITE { to - 8 } else { to + 8 };
            captured = self.squares[cap_sq];
            self.remove_piece(cap_sq, them, PAWN);
            let k_cap = z.psq[them][PAWN][cap_sq];
            h_delta ^= k_cap;
            ph_delta ^= k_cap;
        } else if captured != 0 {
            let cpt = captured.unsigned_abs() as usize;
            self.remove_piece(to, them, cpt);
            let k_cap = z.psq[them][cpt][to];
            h_delta ^= k_cap;
            if cpt == PAWN {
                ph_delta ^= k_cap;
            }
        }

        // Place destination piece
        let placed_pt = if m.is_promo() { m.promo_type() } else { pt };
        let placed = if us == WHITE {
            placed_pt as i8
        } else {
            -(placed_pt as i8)
        };
        self.put_piece(to, us, placed_pt, placed);
        let k_to = z.psq[us][placed_pt][to];
        h_delta ^= k_to;
        if placed_pt == PAWN {
            ph_delta ^= k_to;
        }

        // Special updates
        if pt == KING {
            self.king_sq[us] = to as u8;
            if m.is_castle() {
                let (rfrom, rto) = if to > from {
                    (from + 3, from + 1)
                } else {
                    (from - 4, from - 1)
                };
                let rook_piece = if us == WHITE { ROOK as i8 } else { -(ROOK as i8) };
                self.remove_piece(rfrom, us, ROOK);
                self.put_piece(rto, us, ROOK, rook_piece);
                h_delta ^= z.psq[us][ROOK][rfrom] ^ z.psq[us][ROOK][rto];
            }
            if us == WHITE {
                self.castling &= !(WK_CASTLE | WQ_CASTLE);
            } else {
                self.castling &= !(BK_CASTLE | BQ_CASTLE);
            }
        } else if pt == PAWN && from.abs_diff(to) == 16 {
            let ep = (from + to) / 2;
            self.ep_sq = ep as i8;
            self.hash ^= z.ep[ep & 7];
        }

        // Update castling rights if a corner rook moves or is captured
        if self.castling != 0 {
            const MASK: [u8; 64] = {
                let mut m = [0xFFu8; 64];
                m[0] = !WQ_CASTLE;
                m[4] = !(WK_CASTLE | WQ_CASTLE);
                m[7] = !WK_CASTLE;
                m[56] = !BQ_CASTLE;
                m[60] = !(BK_CASTLE | BQ_CASTLE);
                m[63] = !BK_CASTLE;
                m
            };
            self.castling &= MASK[from] & MASK[to];
        }

        self.hash ^= z.castling[self.castling as usize] ^ h_delta;
        self.pawn_hash ^= ph_delta;

        if pt == PAWN || captured != 0 {
            self.halfmove = 0;
        } else {
            self.halfmove += 1;
        }
        if us == BLACK {
            self.fullmove += 1;
        }
        self.side = them;
        self.key_history.push(self.hash);
        undo
    }

    pub fn unmake_move(&mut self, m: Move, undo: Undo) {
        self.key_history.pop();
        let them = self.side;
        let us = them ^ 1;
        let from = m.from();
        let to = m.to();
        let moved = undo.moved;
        let pt = moved.unsigned_abs() as usize;
        let placed_pt = if m.is_promo() { m.promo_type() } else { pt };

        self.side = us;
        if us == BLACK {
            self.fullmove -= 1;
        }
        self.castling = undo.castling;
        self.ep_sq = undo.ep_sq;
        self.halfmove = undo.halfmove;
        self.hash = undo.hash;
        self.pawn_hash = undo.pawn_hash;

        self.remove_piece(to, us, placed_pt);
        self.put_piece(from, us, pt, moved);

        if pt == KING {
            self.king_sq[us] = from as u8;
            if m.is_castle() {
                let (rfrom, rto) = if to > from {
                    (from + 3, from + 1)
                } else {
                    (from - 4, from - 1)
                };
                let rook_piece = if us == WHITE { ROOK as i8 } else { -(ROOK as i8) };
                self.remove_piece(rto, us, ROOK);
                self.put_piece(rfrom, us, ROOK, rook_piece);
            }
        }

        if m.is_ep() {
            let cap_sq = if us == WHITE { to - 8 } else { to + 8 };
            let cap_pawn = if them == WHITE { PAWN as i8 } else { -(PAWN as i8) };
            self.put_piece(cap_sq, them, PAWN, cap_pawn);
        } else if undo.captured != 0 {
            let cpt = undo.captured.unsigned_abs() as usize;
            self.put_piece(to, them, cpt, undo.captured);
        }
    }

    pub fn make_null_move(&mut self) -> (i8, u16, u64) {
        let z = zobrist();
        let saved = (self.ep_sq, self.halfmove, self.hash);
        if self.ep_sq >= 0 {
            self.hash ^= z.ep[(self.ep_sq as usize) & 7];
            self.ep_sq = -1;
        }
        self.hash ^= z.side;
        self.halfmove += 1;
        self.side ^= 1;
        self.key_history.push(self.hash);
        saved
    }

    pub fn unmake_null_move(&mut self, saved: (i8, u16, u64)) {
        self.key_history.pop();
        self.side ^= 1;
        self.ep_sq = saved.0;
        self.halfmove = saved.1;
        self.hash = saved.2;
    }

    pub fn is_repetition(&self) -> bool {
        let n = self.key_history.len();
        let max_back = (self.halfmove as usize).min(n.saturating_sub(1));
        if max_back < 4 {
            return false;
        }
        let cur = self.hash;
        let start = n - 1;
        let mut back = 4;
        while back <= max_back {
            if self.key_history[start - back] == cur {
                return true;
            }
            back += 2;
        }
        false
    }

    pub fn is_insufficient_material(&self) -> bool {
        if (self.by_type[PAWN] | self.by_type[ROOK] | self.by_type[QUEEN]) != 0 {
            return false;
        }
        let knights = self.by_type[KNIGHT].count_ones();
        let bishops = self.by_type[BISHOP].count_ones();
        if knights + bishops <= 1 {
            return true;
        }
        if knights == 0 && bishops == 2 {
            let light = self.by_type[BISHOP] & 0x55AA_55AA_55AA_55AA;
            let dark = self.by_type[BISHOP] & 0xAA55_AA55_AA55_AA55;
            return light == 0 || dark == 0;
        }
        false
    }

    pub fn attackers_to(&self, sq: usize, occ: u64) -> u64 {
        let atk = attacks();
        let wp = self.occupied[WHITE] & self.by_type[PAWN];
        let bp = self.occupied[BLACK] & self.by_type[PAWN];
        (atk.pawn_attacks[BLACK][sq] & wp)
            | (atk.pawn_attacks[WHITE][sq] & bp)
            | (atk.knight_attacks[sq] & self.by_type[KNIGHT])
            | (atk.king_attacks[sq] & self.by_type[KING])
            | (atk.bishop_attacks(sq, occ) & (self.by_type[BISHOP] | self.by_type[QUEEN]))
            | (atk.rook_attacks(sq, occ) & (self.by_type[ROOK] | self.by_type[QUEEN]))
    }

    pub fn see_ge(&self, m: Move, threshold: i32) -> bool {
        let from = m.from();
        let to = m.to();
        let mut gain = piece_value(self.captured_piece_type(m)) - threshold;
        if m.is_promo() {
            gain += piece_value(m.promo_type()) - piece_value(PAWN);
        }
        if gain < 0 {
            return false;
        }
        let next_pt = if m.is_promo() {
            m.promo_type()
        } else {
            self.squares[from].unsigned_abs() as usize
        };
        gain -= piece_value(next_pt);
        if gain >= 0 {
            return true;
        }

        let atk = attacks();
        let mut occ = self.all_occupied() ^ (1u64 << from) ^ (1u64 << to);
        if m.is_ep() {
            let cap_sq = if self.side == WHITE { to - 8 } else { to + 8 };
            occ ^= 1u64 << cap_sq;
        }

        let mut attackers = self.attackers_to(to, occ) & occ;
        let bq = self.by_type[BISHOP] | self.by_type[QUEEN];
        let rq = self.by_type[ROOK] | self.by_type[QUEEN];
        let mut side = self.side ^ 1;
        let mut res = 1;

        loop {
            let side_atk = attackers & self.occupied[side];
            if side_atk == 0 {
                break;
            }
            let (lva_pt, lva_sq) = if (side_atk & self.by_type[PAWN]) != 0 {
                (PAWN, (side_atk & self.by_type[PAWN]).trailing_zeros() as usize)
            } else if (side_atk & self.by_type[KNIGHT]) != 0 {
                (KNIGHT, (side_atk & self.by_type[KNIGHT]).trailing_zeros() as usize)
            } else if (side_atk & self.by_type[BISHOP]) != 0 {
                (BISHOP, (side_atk & self.by_type[BISHOP]).trailing_zeros() as usize)
            } else if (side_atk & self.by_type[ROOK]) != 0 {
                (ROOK, (side_atk & self.by_type[ROOK]).trailing_zeros() as usize)
            } else if (side_atk & self.by_type[QUEEN]) != 0 {
                (QUEEN, (side_atk & self.by_type[QUEEN]).trailing_zeros() as usize)
            } else {
                (KING, (side_atk & self.by_type[KING]).trailing_zeros() as usize)
            };

            res ^= 1;
            let val = piece_value(lva_pt);
            gain = -gain - 1 - val;
            if gain >= 0 {
                if lva_pt == KING && (attackers & self.occupied[side ^ 1]) != 0 {
                    res ^= 1;
                }
                break;
            }

            occ ^= 1u64 << lva_sq;
            if lva_pt == PAWN || lva_pt == BISHOP || lva_pt == QUEEN {
                attackers |= atk.bishop_attacks(to, occ) & bq;
            }
            if lva_pt == ROOK || lva_pt == QUEEN {
                attackers |= atk.rook_attacks(to, occ) & rq;
            }
            attackers &= occ;
            side ^= 1;
        }
        res != 0
    }

    pub fn print_board(&self) {
        println!(" +---+---+---+---+---+---+---+---+");
        for rank in (0..8).rev() {
            print!(" |");
            for file in 0..8 {
                let ch = match self.squares[rank * 8 + file] {
                    1 => 'P',
                    2 => 'N',
                    3 => 'B',
                    4 => 'R',
                    5 => 'Q',
                    6 => 'K',
                    -1 => 'p',
                    -2 => 'n',
                    -3 => 'b',
                    -4 => 'r',
                    -5 => 'q',
                    -6 => 'k',
                    _ => ' ',
                };
                print!(" {} |", ch);
            }
            println!(" {}", rank + 1);
            println!(" +---+---+---+---+---+---+---+---+");
        }
        println!("   a   b   c   d   e   f   g   h");
        println!("FEN: {}", self.to_fen());
        println!("Hash: {:016x}", self.hash);
    }
}
