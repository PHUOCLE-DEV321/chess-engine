pub const WHITE: usize = 0;
pub const BLACK: usize = 1;

pub const EMPTY: usize = 0;
pub const PAWN: usize = 1;
pub const KNIGHT: usize = 2;
pub const BISHOP: usize = 3;
pub const ROOK: usize = 4;
pub const QUEEN: usize = 5;
pub const KING: usize = 6;

pub const WK_CASTLE: u8 = 1;
pub const WQ_CASTLE: u8 = 2;
pub const BK_CASTLE: u8 = 4;
pub const BQ_CASTLE: u8 = 8;

pub const MAX_PLY: usize = 128;
pub const SCORE_INF: i32 = 32000;
pub const SCORE_MATE: i32 = 30000;
pub const SCORE_MATE_IN_MAX: i32 = SCORE_MATE - 256;
pub const SCORE_NONE: i32 = -32767;

pub const FLAG_NORMAL: u16 = 0;
pub const FLAG_CASTLE: u16 = 1;
pub const FLAG_EP: u16 = 2;
pub const FLAG_PROMO: u16 = 3;

#[derive(Copy, Clone, Eq, PartialEq, Debug, Default)]
#[repr(transparent)]
pub struct Move(pub u16);

impl Move {
    pub const NONE: Move = Move(0);

    #[inline(always)]
    pub const fn new(from: usize, to: usize, flag: u16, promo: usize) -> Self {
        let p = if flag == FLAG_PROMO {
            (promo - KNIGHT) as u16
        } else {
            0
        };
        Move((from as u16) | ((to as u16) << 6) | (p << 12) | (flag << 14))
    }

    #[inline(always)]
    pub const fn normal(from: usize, to: usize) -> Self {
        Self::new(from, to, FLAG_NORMAL, 0)
    }

    #[inline(always)]
    pub const fn castle(from: usize, to: usize) -> Self {
        Self::new(from, to, FLAG_CASTLE, 0)
    }

    #[inline(always)]
    pub const fn en_passant(from: usize, to: usize) -> Self {
        Self::new(from, to, FLAG_EP, 0)
    }

    #[inline(always)]
    pub const fn promo(from: usize, to: usize, pt: usize) -> Self {
        Self::new(from, to, FLAG_PROMO, pt)
    }

    #[inline(always)]
    pub const fn from(self) -> usize {
        (self.0 & 0x3F) as usize
    }

    #[inline(always)]
    pub const fn to(self) -> usize {
        ((self.0 >> 6) & 0x3F) as usize
    }

    #[inline(always)]
    pub const fn flag(self) -> u16 {
        (self.0 >> 14) & 3
    }

    #[inline(always)]
    pub const fn is_promo(self) -> bool {
        self.flag() == FLAG_PROMO
    }

    #[inline(always)]
    pub const fn is_castle(self) -> bool {
        self.flag() == FLAG_CASTLE
    }

    #[inline(always)]
    pub const fn is_ep(self) -> bool {
        self.flag() == FLAG_EP
    }

    #[inline(always)]
    pub const fn promo_type(self) -> usize {
        if self.is_promo() {
            (((self.0 >> 12) & 3) as usize) + KNIGHT
        } else {
            EMPTY
        }
    }

    #[inline(always)]
    pub const fn is_none(self) -> bool {
        self.0 == 0
    }

    pub fn to_uci(self) -> String {
        if self.is_none() {
            return "0000".to_string();
        }
        let f = self.from();
        let t = self.to();
        let mut s = String::with_capacity(5);
        s.push((b'a' + (f & 7) as u8) as char);
        s.push((b'1' + (f >> 3) as u8) as char);
        s.push((b'a' + (t & 7) as u8) as char);
        s.push((b'1' + (t >> 3) as u8) as char);
        if self.is_promo() {
            let c = match self.promo_type() {
                KNIGHT => 'n',
                BISHOP => 'b',
                ROOK => 'r',
                QUEEN => 'q',
                _ => 'q',
            };
            s.push(c);
        }
        s
    }
}

#[derive(Clone)]
pub struct MoveList {
    pub moves: [Move; 256],
    pub len: usize,
}

impl Default for MoveList {
    fn default() -> Self {
        Self::new()
    }
}

impl MoveList {
    #[inline(always)]
    pub const fn new() -> Self {
        Self {
            moves: [Move::NONE; 256],
            len: 0,
        }
    }

    #[inline(always)]
    pub fn push(&mut self, m: Move) {
        debug_assert!(self.len < 256);
        unsafe {
            *self.moves.get_unchecked_mut(self.len) = m;
        }
        self.len += 1;
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[Move] {
        &self.moves[..self.len]
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    pub fn clear(&mut self) {
        self.len = 0;
    }
}

#[inline(always)]
pub const fn pop_lsb(bb: &mut u64) -> usize {
    let sq = bb.trailing_zeros() as usize;
    *bb &= *bb - 1;
    sq
}

#[inline(always)]
pub const fn piece_value(pt: usize) -> i32 {
    match pt {
        PAWN => 100,
        KNIGHT => 320,
        BISHOP => 330,
        ROOK => 500,
        QUEEN => 950,
        KING => 20000,
        _ => 0,
    }
}

#[inline(always)]
pub fn square_from_str(s: &str) -> Option<usize> {
    let b = s.as_bytes();
    if b.len() < 2 {
        return None;
    }
    let file = b[0].wrapping_sub(b'a');
    let rank = b[1].wrapping_sub(b'1');
    if file < 8 && rank < 8 {
        Some((rank as usize) * 8 + (file as usize))
    } else {
        None
    }
}
