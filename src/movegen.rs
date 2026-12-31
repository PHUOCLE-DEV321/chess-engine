use crate::attacks::attacks;
use crate::board::Board;
use crate::types::*;

#[inline(always)]
fn push_promos(list: &mut MoveList, from: usize, to: usize, noisy_only: bool) {
    list.push(Move::promo(from, to, QUEEN));
    if !noisy_only {
        list.push(Move::promo(from, to, ROOK));
        list.push(Move::promo(from, to, BISHOP));
        list.push(Move::promo(from, to, KNIGHT));
    } else {
        list.push(Move::promo(from, to, KNIGHT));
        list.push(Move::promo(from, to, ROOK));
        list.push(Move::promo(from, to, BISHOP));
    }
}

pub fn generate_pseudo_legal(b: &Board, list: &mut MoveList, noisy_only: bool) {
    list.clear();
    let atk = attacks();
    let us = b.side;
    let them = us ^ 1;
    let occ = b.all_occupied();
    let empty = !occ;
    let enemy = b.occupied[them];
    let target = if noisy_only { enemy } else { !b.occupied[us] };

    // Pawns
    let mut pawns = b.occupied[us] & b.by_type[PAWN];
    if us == WHITE {
        let promo_rank = 0xFF00_0000_0000_0000u64;
        let not_a = 0xFEFE_FEFE_FEFE_FEFEu64;
        let not_h = 0x7F7F_7F7F_7F7F_7F7Fu64;

        let mut single = (pawns << 8) & empty;
        let mut promos = single & promo_rank;
        let mut quiet_push = single & !promo_rank;
        while promos != 0 {
            let to = pop_lsb(&mut promos);
            push_promos(list, to - 8, to, noisy_only);
        }
        if !noisy_only {
            let mut dbl = ((quiet_push & 0x0000_0000_00FF_0000u64) << 8) & empty;
            while quiet_push != 0 {
                let to = pop_lsb(&mut quiet_push);
                list.push(Move::normal(to - 8, to));
            }
            while dbl != 0 {
                let to = pop_lsb(&mut dbl);
                list.push(Move::normal(to - 16, to));
            }
        }
        let _ = &mut single;

        let mut cap_l = ((pawns & not_a) << 7) & enemy;
        let mut cap_r = ((pawns & not_h) << 9) & enemy;
        let mut cap_lp = cap_l & promo_rank;
        let mut cap_rp = cap_r & promo_rank;
        cap_l &= !promo_rank;
        cap_r &= !promo_rank;
        while cap_lp != 0 {
            let to = pop_lsb(&mut cap_lp);
            push_promos(list, to - 7, to, noisy_only);
        }
        while cap_rp != 0 {
            let to = pop_lsb(&mut cap_rp);
            push_promos(list, to - 9, to, noisy_only);
        }
        while cap_l != 0 {
            let to = pop_lsb(&mut cap_l);
            list.push(Move::normal(to - 7, to));
        }
        while cap_r != 0 {
            let to = pop_lsb(&mut cap_r);
            list.push(Move::normal(to - 9, to));
        }
        if b.ep_sq >= 0 {
            let ep = b.ep_sq as usize;
            let mut ep_from = atk.pawn_attacks[BLACK][ep] & pawns;
            while ep_from != 0 {
                let from = pop_lsb(&mut ep_from);
                list.push(Move::en_passant(from, ep));
            }
        }
    } else {
        let promo_rank = 0x0000_0000_0000_00FFu64;
        let not_a = 0xFEFE_FEFE_FEFE_FEFEu64;
        let not_h = 0x7F7F_7F7F_7F7F_7F7Fu64;

        let single = (pawns >> 8) & empty;
        let mut promos = single & promo_rank;
        let mut quiet_push = single & !promo_rank;
        while promos != 0 {
            let to = pop_lsb(&mut promos);
            push_promos(list, to + 8, to, noisy_only);
        }
        if !noisy_only {
            let mut dbl = ((quiet_push & 0x0000_FF00_0000_0000u64) >> 8) & empty;
            while quiet_push != 0 {
                let to = pop_lsb(&mut quiet_push);
                list.push(Move::normal(to + 8, to));
            }
            while dbl != 0 {
                let to = pop_lsb(&mut dbl);
                list.push(Move::normal(to + 16, to));
            }
        }

        let mut cap_l = ((pawns & not_a) >> 9) & enemy;
        let mut cap_r = ((pawns & not_h) >> 7) & enemy;
        let mut cap_lp = cap_l & promo_rank;
        let mut cap_rp = cap_r & promo_rank;
        cap_l &= !promo_rank;
        cap_r &= !promo_rank;
        while cap_lp != 0 {
            let to = pop_lsb(&mut cap_lp);
            push_promos(list, to + 9, to, noisy_only);
        }
        while cap_rp != 0 {
            let to = pop_lsb(&mut cap_rp);
            push_promos(list, to + 7, to, noisy_only);
        }
        while cap_l != 0 {
            let to = pop_lsb(&mut cap_l);
            list.push(Move::normal(to + 9, to));
        }
        while cap_r != 0 {
            let to = pop_lsb(&mut cap_r);
            list.push(Move::normal(to + 7, to));
        }
        if b.ep_sq >= 0 {
            let ep = b.ep_sq as usize;
            let mut ep_from = atk.pawn_attacks[WHITE][ep] & pawns;
            while ep_from != 0 {
                let from = pop_lsb(&mut ep_from);
                list.push(Move::en_passant(from, ep));
            }
        }
    }
    let _ = &mut pawns;

    // Knights
    let mut knights = b.occupied[us] & b.by_type[KNIGHT];
    while knights != 0 {
        let from = pop_lsb(&mut knights);
        let mut m = atk.knight_attacks[from] & target;
        while m != 0 {
            list.push(Move::normal(from, pop_lsb(&mut m)));
        }
    }

    // Bishops + Queens
    let mut bq = b.occupied[us] & (b.by_type[BISHOP] | b.by_type[QUEEN]);
    while bq != 0 {
        let from = pop_lsb(&mut bq);
        let mut m = atk.bishop_attacks(from, occ) & target;
        while m != 0 {
            list.push(Move::normal(from, pop_lsb(&mut m)));
        }
    }

    // Rooks + Queens
    let mut rq = b.occupied[us] & (b.by_type[ROOK] | b.by_type[QUEEN]);
    while rq != 0 {
        let from = pop_lsb(&mut rq);
        let mut m = atk.rook_attacks(from, occ) & target;
        while m != 0 {
            list.push(Move::normal(from, pop_lsb(&mut m)));
        }
    }

    // King
    let ksq = b.king_sq[us] as usize;
    let mut km = atk.king_attacks[ksq] & target;
    while km != 0 {
        list.push(Move::normal(ksq, pop_lsb(&mut km)));
    }

    // Castling
    if !noisy_only {
        if us == WHITE {
            if (b.castling & WK_CASTLE) != 0
                && (occ & 0x60) == 0
                && !b.is_square_attacked(4, BLACK)
                && !b.is_square_attacked(5, BLACK)
                && !b.is_square_attacked(6, BLACK)
            {
                list.push(Move::castle(4, 6));
            }
            if (b.castling & WQ_CASTLE) != 0
                && (occ & 0x0E) == 0
                && !b.is_square_attacked(4, BLACK)
                && !b.is_square_attacked(3, BLACK)
                && !b.is_square_attacked(2, BLACK)
            {
                list.push(Move::castle(4, 2));
            }
        } else {
            if (b.castling & BK_CASTLE) != 0
                && (occ & (0x60u64 << 56)) == 0
                && !b.is_square_attacked(60, WHITE)
                && !b.is_square_attacked(61, WHITE)
                && !b.is_square_attacked(62, WHITE)
            {
                list.push(Move::castle(60, 62));
            }
            if (b.castling & BQ_CASTLE) != 0
                && (occ & (0x0Eu64 << 56)) == 0
                && !b.is_square_attacked(60, WHITE)
                && !b.is_square_attacked(59, WHITE)
                && !b.is_square_attacked(58, WHITE)
            {
                list.push(Move::castle(60, 58));
            }
        }
    }
}

pub fn generate_legal(b: &mut Board, out: &mut MoveList, noisy_only: bool) {
    let mut pseudo = MoveList::new();
    generate_pseudo_legal(b, &mut pseudo, noisy_only);
    out.clear();
    let us = b.side;
    for &m in pseudo.as_slice() {
        let undo = b.make_move(m);
        if !b.is_square_attacked(b.king_sq[us] as usize, us ^ 1) {
            out.push(m);
        }
        b.unmake_move(m, undo);
    }
}

pub fn parse_uci_move(b: &mut Board, text: &str) -> Option<Move> {
    let mut list = MoveList::new();
    generate_legal(b, &mut list, false);
    list.as_slice().iter().copied().find(|m| m.to_uci() == text)
}

pub fn perft(b: &mut Board, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let mut list = MoveList::new();
    generate_pseudo_legal(b, &mut list, false);
    let us = b.side;
    let mut nodes = 0u64;
    if depth == 1 {
        for &m in list.as_slice() {
            let undo = b.make_move(m);
            if !b.is_square_attacked(b.king_sq[us] as usize, us ^ 1) {
                nodes += 1;
            }
            b.unmake_move(m, undo);
        }
        return nodes;
    }
    for &m in list.as_slice() {
        let undo = b.make_move(m);
        if !b.is_square_attacked(b.king_sq[us] as usize, us ^ 1) {
            nodes += perft(b, depth - 1);
        }
        b.unmake_move(m, undo);
    }
    nodes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perft_startpos_d5() {
        let mut b = Board::startpos();
        assert_eq!(perft(&mut b, 5), 4_865_609);
    }

    #[test]
    fn perft_kiwipete_d4() {
        let mut b = Board::from_fen(
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        )
        .unwrap();
        assert_eq!(perft(&mut b, 4), 4_085_603);
    }

    #[test]
    fn perft_pos3_d5() {
        let mut b = Board::from_fen("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1").unwrap();
        assert_eq!(perft(&mut b, 5), 674_624);
    }

    #[test]
    fn perft_pos4_d4() {
        let mut b = Board::from_fen(
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        )
        .unwrap();
        assert_eq!(perft(&mut b, 4), 422_333);
    }

    #[test]
    fn perft_pos5_d4() {
        let mut b = Board::from_fen(
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        )
        .unwrap();
        assert_eq!(perft(&mut b, 4), 2_103_487);
    }
}
