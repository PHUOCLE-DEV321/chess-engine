use crate::board::Board;
use crate::movegen::{generate_legal, generate_pseudo_legal};
use crate::timeman::{SearchLimits, TimeManager};
use crate::tt::{score_from_tt, TranspositionTable, FLAG_EXACT, FLAG_LOWER, FLAG_UPPER};
use crate::types::*;
use crate::wave_eval::{eval_material_fallback, WaveEvaluator, WaveModel};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

const MAX_HISTORY: i32 = 16384;
const CORR_SIZE: usize = 16384;
const CORR_MASK: usize = CORR_SIZE - 1;
const CORR_SCALE: i32 = 256;
const CORR_MAX: i32 = 64 * CORR_SCALE;

fn lmr_table() -> &'static [[i32; 64]; 64] {
    static TABLE: OnceLock<[[i32; 64]; 64]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = [[0i32; 64]; 64];
        for d in 1..64 {
            for m in 1..64 {
                let r = 0.75 + (d as f64).ln() * (m as f64).ln() / 2.25;
                t[d][m] = r.max(0.0) as i32;
            }
        }
        t
    })
}

#[derive(Clone)]
pub struct SearchResult {
    pub best_move: Move,
    #[allow(dead_code)]
    pub score: i32,
    #[allow(dead_code)]
    pub depth: i32,
    pub nodes: u64,
    pub elapsed_ms: u64,
}

struct Worker<'a> {
    tid: usize,
    board: Board,
    tt: &'a TranspositionTable,
    model: Option<&'a WaveModel>,
    eval: WaveEvaluator,
    stop: &'a AtomicBool,
    global_nodes: &'a AtomicU64,
    tm: &'a TimeManager,

    local_nodes: u64,
    reported_nodes: u64,
    seldepth: usize,
    aborted: bool,

    pv_table: [[Move; MAX_PLY]; MAX_PLY],
    pv_len: [usize; MAX_PLY],
    static_evals: [i32; MAX_PLY + 4],
    prev_moves: [Move; MAX_PLY + 4],
    killers: [[Move; 2]; MAX_PLY + 4],
    countermoves: Box<[[Move; 64]; 64]>,
    history: Box<[[[i32; 64]; 64]; 2]>,
    pawn_corr: Box<[[i32; CORR_SIZE]; 2]>,
}

impl<'a> Worker<'a> {
    fn new(
        tid: usize,
        board: Board,
        tt: &'a TranspositionTable,
        model: Option<&'a WaveModel>,
        stop: &'a AtomicBool,
        global_nodes: &'a AtomicU64,
        tm: &'a TimeManager,
    ) -> Self {
        let mut eval = WaveEvaluator::new();
        if let Some(m) = model {
            eval.reset_root(&board, m);
        }
        Self {
            tid,
            board,
            tt,
            model,
            eval,
            stop,
            global_nodes,
            tm,
            local_nodes: 0,
            reported_nodes: 0,
            seldepth: 0,
            aborted: false,
            pv_table: [[Move::NONE; MAX_PLY]; MAX_PLY],
            pv_len: [0; MAX_PLY],
            static_evals: [SCORE_NONE; MAX_PLY + 4],
            prev_moves: [Move::NONE; MAX_PLY + 4],
            killers: [[Move::NONE; 2]; MAX_PLY + 4],
            countermoves: Box::new([[Move::NONE; 64]; 64]),
            history: Box::new([[[0i32; 64]; 64]; 2]),
            pawn_corr: Box::new([[0i32; CORR_SIZE]; 2]),
        }
    }

    #[inline(always)]
    fn flush_nodes(&mut self) {
        let delta = self.local_nodes - self.reported_nodes;
        if delta > 0 {
            self.global_nodes.fetch_add(delta, Ordering::Relaxed);
            self.reported_nodes = self.local_nodes;
        }
    }

    #[inline(always)]
    fn check_limits(&mut self) -> bool {
        if self.aborted {
            return true;
        }
        if (self.local_nodes & 2047) == 0 {
            if self.stop.load(Ordering::Relaxed) {
                self.aborted = true;
                return true;
            }
            self.flush_nodes();
            if self.tid == 0 {
                let total = self.global_nodes.load(Ordering::Relaxed);
                if self.tm.should_stop_hard(total) {
                    self.stop.store(true, Ordering::Relaxed);
                    self.aborted = true;
                    return true;
                }
            }
        }
        false
    }

    #[inline(always)]
    fn eval_raw(&mut self, ply: usize) -> i32 {
        if let Some(m) = self.model {
            self.eval.evaluate(ply, &self.board, m)
        } else {
            eval_material_fallback(&self.board)
        }
    }

    #[inline(always)]
    fn eval_corrected(&mut self, ply: usize) -> (i32, i32) {
        let raw = self.eval_raw(ply);
        let idx = (self.board.pawn_hash as usize) & CORR_MASK;
        let corr = self.pawn_corr[self.board.side][idx] / CORR_SCALE;
        let adjusted = (raw + corr).clamp(-SCORE_MATE_IN_MAX + 1, SCORE_MATE_IN_MAX - 1);
        (raw, adjusted)
    }

    #[inline(always)]
    fn update_pawn_corr(&mut self, static_eval: i32, best_score: i32, depth: i32) {
        let idx = (self.board.pawn_hash as usize) & CORR_MASK;
        let diff = (best_score - static_eval).clamp(-256, 256);
        let weight = (depth * depth).min(128);
        let entry = &mut self.pawn_corr[self.board.side][idx];
        let delta = (diff * CORR_SCALE - *entry) * weight / 512;
        *entry = (*entry + delta).clamp(-CORR_MAX, CORR_MAX);
    }

    #[inline(always)]
    fn update_history(&mut self, side: usize, m: Move, bonus: i32) {
        let entry = &mut self.history[side][m.from()][m.to()];
        let clamped = bonus.clamp(-MAX_HISTORY, MAX_HISTORY);
        *entry += clamped - ((*entry as i64 * clamped.abs() as i64) / MAX_HISTORY as i64) as i32;
    }

    #[inline(always)]
    fn score_move(&self, m: Move, tt_move: Move, ply: usize) -> i32 {
        if m == tt_move {
            return 2_000_000;
        }
        let is_cap = self.board.is_capture(m);
        if is_cap || m.is_promo() {
            let mut s = 0;
            if m.is_promo() {
                s += 1_000_000 + piece_value(m.promo_type()) * 16;
            }
            if is_cap {
                let victim = piece_value(self.board.captured_piece_type(m));
                let attacker = piece_value(self.board.squares[m.from()].unsigned_abs() as usize);
                let mvv_lva = victim * 16 - attacker;
                if self.board.see_ge(m, 0) {
                    s += 1_000_000 + mvv_lva;
                } else {
                    s -= 100_000 - mvv_lva;
                }
            }
            return s;
        }
        if m == self.killers[ply][0] {
            return 900_000;
        }
        if m == self.killers[ply][1] {
            return 800_000;
        }
        if ply > 0 {
            let prev = self.prev_moves[ply - 1];
            if !prev.is_none() && m == self.countermoves[prev.from()][prev.to()] {
                return 700_000;
            }
        }
        self.history[self.board.side][m.from()][m.to()]
    }

    #[inline(always)]
    fn pick_next(moves: &mut [Move], scores: &mut [i32], start: usize) -> Move {
        let mut best = start;
        let mut best_score = scores[start];
        for i in (start + 1)..moves.len() {
            if scores[i] > best_score {
                best_score = scores[i];
                best = i;
            }
        }
        moves.swap(start, best);
        scores.swap(start, best);
        moves[start]
    }

    fn qsearch(&mut self, mut alpha: i32, beta: i32, ply: usize) -> i32 {
        self.local_nodes += 1;
        if ply > self.seldepth {
            self.seldepth = ply;
        }
        if self.check_limits() {
            return 0;
        }
        if ply >= MAX_PLY - 1 {
            return self.eval_corrected(ply).1;
        }
        if self.board.halfmove >= 100 || self.board.is_repetition() || self.board.is_insufficient_material() {
            return 0;
        }

        let in_check = self.board.in_check();
        let tt_entry = self.tt.probe(self.board.hash);
        let mut tt_move = Move::NONE;
        if let Some(e) = tt_entry {
            tt_move = e.mv;
            let s = score_from_tt(e.score, ply);
            if e.flag == FLAG_EXACT
                || (e.flag == FLAG_LOWER && s >= beta)
                || (e.flag == FLAG_UPPER && s <= alpha)
            {
                return s;
            }
        }

        let mut best_score = -SCORE_INF;
        let mut raw_eval = SCORE_NONE;
        let mut stand_pat = -SCORE_INF;

        if !in_check {
            let (re, adj) = self.eval_corrected(ply);
            raw_eval = re;
            stand_pat = adj;
            if let Some(e) = tt_entry {
                let ts = score_from_tt(e.score, ply);
                if e.flag == FLAG_EXACT
                    || (e.flag == FLAG_LOWER && ts > stand_pat)
                    || (e.flag == FLAG_UPPER && ts < stand_pat)
                {
                    stand_pat = ts;
                }
            }
            if stand_pat >= beta {
                return stand_pat;
            }
            if stand_pat > alpha {
                alpha = stand_pat;
            }
            best_score = stand_pat;
        }

        let mut list = MoveList::new();
        generate_pseudo_legal(&self.board, &mut list, !in_check);
        let n = list.len;
        let mut scores = [0i32; 256];
        for i in 0..n {
            scores[i] = self.score_move(list.moves[i], tt_move, ply);
        }

        let orig_alpha = alpha;
        let mut best_move = Move::NONE;
        let mut legal_moves = 0;
        let us = self.board.side;

        for i in 0..n {
            let m = Self::pick_next(&mut list.moves[..n], &mut scores[..n], i);
            let is_cap = self.board.is_capture(m);
            if !in_check && is_cap {
                let gain = piece_value(self.board.captured_piece_type(m))
                    + if m.is_promo() {
                        piece_value(m.promo_type())
                    } else {
                        0
                    };
                if stand_pat + gain + 200 < alpha {
                    continue;
                }
                if !self.board.see_ge(m, 0) {
                    continue;
                }
            }

            let undo = self.board.make_move(m);
            if self.board.is_square_attacked(self.board.king_sq[us] as usize, us ^ 1) {
                self.board.unmake_move(m, undo);
                continue;
            }
            legal_moves += 1;

            if let Some(model) = self.model {
                self.eval.push_move(ply, m, undo.moved, undo.captured, model);
            }
            let score = -self.qsearch(-beta, -alpha, ply + 1);
            self.board.unmake_move(m, undo);

            if self.aborted {
                return 0;
            }
            if score > best_score {
                best_score = score;
                best_move = m;
                if score > alpha {
                    alpha = score;
                    if score >= beta {
                        break;
                    }
                }
            }
        }

        if in_check && legal_moves == 0 {
            return -SCORE_MATE + ply as i32;
        }

        let flag = if best_score >= beta {
            FLAG_LOWER
        } else if best_score > orig_alpha {
            FLAG_EXACT
        } else {
            FLAG_UPPER
        };
        let store_eval = if raw_eval != SCORE_NONE { raw_eval } else { 0 };
        self.tt.store(self.board.hash, best_move, best_score, store_eval, 0, flag, ply);
        best_score
    }

    fn negamax(&mut self, mut depth: i32, mut alpha: i32, mut beta: i32, ply: usize, cutnode: bool) -> i32 {
        let is_root = ply == 0;
        let is_pv = beta - alpha > 1;
        if ply < MAX_PLY {
            self.pv_len[ply] = 0;
        }

        if !is_root {
            if self.board.halfmove >= 100
                || self.board.is_repetition()
                || self.board.is_insufficient_material()
            {
                return 0;
            }
            alpha = alpha.max(-SCORE_MATE + ply as i32);
            beta = beta.min(SCORE_MATE - ply as i32 - 1);
            if alpha >= beta {
                return alpha;
            }
        }

        let in_check = self.board.in_check();
        if in_check && ply < MAX_PLY - 2 {
            depth += 1;
        }
        if depth <= 0 {
            return self.qsearch(alpha, beta, ply);
        }

        self.local_nodes += 1;
        if ply > self.seldepth {
            self.seldepth = ply;
        }
        if self.check_limits() {
            return 0;
        }
        if ply >= MAX_PLY - 1 {
            return self.eval_corrected(ply).1;
        }

        let orig_alpha = alpha;
        let tt_entry = self.tt.probe(self.board.hash);
        let mut tt_move = Move::NONE;
        if let Some(e) = tt_entry {
            tt_move = e.mv;
            if !is_pv && (e.depth as i32) >= depth {
                let ts = score_from_tt(e.score, ply);
                if e.flag == FLAG_EXACT
                    || (e.flag == FLAG_LOWER && ts >= beta)
                    || (e.flag == FLAG_UPPER && ts <= alpha)
                {
                    return ts;
                }
            }
        }

        let mut raw_eval = SCORE_NONE;
        let static_eval = if in_check {
            self.static_evals[ply] = SCORE_NONE;
            SCORE_NONE
        } else {
            let (re, adj) = self.eval_corrected(ply);
            raw_eval = re;
            self.static_evals[ply] = adj;
            adj
        };

        let improving = !in_check
            && ply >= 2
            && self.static_evals[ply - 2] != SCORE_NONE
            && static_eval > self.static_evals[ply - 2];

        // Reverse Futility Pruning (RFP)
        if !is_pv && !in_check && depth <= 7 && beta.abs() < SCORE_MATE_IN_MAX {
            let margin = 80 * depth - if improving { 45 } else { 0 };
            if static_eval - margin >= beta {
                return static_eval;
            }
        }

        // Razoring
        if !is_pv && !in_check && depth <= 2 && alpha.abs() < SCORE_MATE_IN_MAX {
            let margin = 260 * depth;
            if static_eval + margin < alpha {
                let q = self.qsearch(alpha, beta, ply);
                if q <= alpha {
                    return q;
                }
            }
        }

        // Null Move Pruning (NMP)
        if !is_pv
            && !in_check
            && depth >= 3
            && static_eval >= beta
            && self.board.has_non_pawn_material(self.board.side)
            && ply > 0
            && !self.prev_moves[ply - 1].is_none()
        {
            let r = 3 + depth / 4 + ((static_eval - beta) / 220).clamp(0, 3);
            let saved = self.board.make_null_move();
            self.prev_moves[ply] = Move::NONE;
            if self.model.is_some() {
                self.eval.push_null(ply);
            }
            let score = -self.negamax(depth - 1 - r, -beta, -beta + 1, ply + 1, !cutnode);
            self.board.unmake_null_move(saved);
            if self.aborted {
                return 0;
            }
            if score >= beta && score < SCORE_MATE_IN_MAX {
                return beta;
            }
        }

        // Internal Iterative Reduction (IIR)
        if depth >= 4 && tt_move.is_none() && (is_pv || cutnode) {
            depth -= 1;
        }

        let mut list = MoveList::new();
        generate_pseudo_legal(&self.board, &mut list, false);
        let n = list.len;
        let mut scores = [0i32; 256];
        for i in 0..n {
            scores[i] = self.score_move(list.moves[i], tt_move, ply);
        }

        let lmr = lmr_table();
        let mut best_score = -SCORE_INF;
        let mut best_move = Move::NONE;
        let mut legal_moves = 0usize;
        let mut quiets_tried = [Move::NONE; 64];
        let mut quiets_count = 0usize;
        let us = self.board.side;

        for i in 0..n {
            let m = Self::pick_next(&mut list.moves[..n], &mut scores[..n], i);
            let is_noisy = self.board.is_noisy(m);

            // Late Move Pruning (LMP) and Futility Pruning for quiet moves
            if !is_root && !is_pv && !in_check && !is_noisy && legal_moves > 0 {
                if depth <= 6 && best_score > -SCORE_MATE_IN_MAX {
                    let lmp_limit = (3 + depth * depth) / if improving { 1 } else { 2 } + 2;
                    if legal_moves >= lmp_limit as usize {
                        continue;
                    }
                }
                if depth <= 3 && best_score > -SCORE_MATE_IN_MAX {
                    let fmargin = 100 + 110 * depth;
                    if static_eval + fmargin <= alpha {
                        continue;
                    }
                }
                // SEE pruning for bad quiet moves at shallow depth
                if depth <= 4 && legal_moves > 3 && !self.board.see_ge(m, -50 * depth) {
                    continue;
                }
            } else if !is_root && !is_pv && !in_check && is_noisy && depth <= 3 && best_score > -SCORE_MATE_IN_MAX {
                if !m.is_promo() && !self.board.see_ge(m, -90 * depth) {
                    continue;
                }
            }

            let undo = self.board.make_move(m);
            if self.board.is_square_attacked(self.board.king_sq[us] as usize, us ^ 1) {
                self.board.unmake_move(m, undo);
                continue;
            }
            legal_moves += 1;
            self.prev_moves[ply] = m;

            if let Some(model) = self.model {
                self.eval.push_move(ply, m, undo.moved, undo.captured, model);
            }

            let gives_check = self.board.in_check();
            let mut score;

            if legal_moves == 1 {
                score = -self.negamax(depth - 1, -beta, -alpha, ply + 1, false);
            } else {
                let mut r = 0i32;
                if depth >= 3 && legal_moves >= 3 && !is_noisy && !in_check && !gives_check {
                    r = lmr[(depth as usize).min(63)][legal_moves.min(63)];
                    if is_pv {
                        r -= 1;
                    }
                    if improving {
                        r -= 1;
                    }
                    if cutnode {
                        r += 1;
                    }
                    if m == self.killers[ply][0] || m == self.killers[ply][1] {
                        r -= 1;
                    }
                    let hist = self.history[us][m.from()][m.to()];
                    r -= hist / 4096;
                    r = r.clamp(0, depth - 2);
                }

                score = -self.negamax(depth - 1 - r, -alpha - 1, -alpha, ply + 1, true);
                if score > alpha && r > 0 {
                    score = -self.negamax(depth - 1, -alpha - 1, -alpha, ply + 1, !cutnode);
                }
                if score > alpha && score < beta {
                    score = -self.negamax(depth - 1, -beta, -alpha, ply + 1, false);
                }
            }

            self.board.unmake_move(m, undo);
            if self.aborted {
                return 0;
            }

            if !is_noisy && quiets_count < 64 {
                quiets_tried[quiets_count] = m;
                quiets_count += 1;
            }

            if score > best_score {
                best_score = score;
                best_move = m;
                if score > alpha {
                    alpha = score;
                    if is_pv || is_root {
                        self.pv_table[ply][0] = m;
                        let child_len = if ply + 1 < MAX_PLY {
                            self.pv_len[ply + 1].min(MAX_PLY - ply - 2)
                        } else {
                            0
                        };
                        for k in 0..child_len {
                            self.pv_table[ply][k + 1] = self.pv_table[ply + 1][k];
                        }
                        self.pv_len[ply] = child_len + 1;
                    }
                    if score >= beta {
                        if !is_noisy {
                            if self.killers[ply][0] != m {
                                self.killers[ply][1] = self.killers[ply][0];
                                self.killers[ply][0] = m;
                            }
                            if ply > 0 {
                                let prev = self.prev_moves[ply - 1];
                                if !prev.is_none() {
                                    self.countermoves[prev.from()][prev.to()] = m;
                                }
                            }
                            let bonus = (depth * depth * 16).min(1600);
                            self.update_history(us, m, bonus);
                            for &qm in &quiets_tried[..quiets_count] {
                                if qm != m {
                                    self.update_history(us, qm, -bonus / 2);
                                }
                            }
                        }
                        break;
                    }
                }
            }
        }

        if legal_moves == 0 {
            return if in_check { -SCORE_MATE + ply as i32 } else { 0 };
        }

        let flag = if best_score >= beta {
            FLAG_LOWER
        } else if best_score > orig_alpha {
            FLAG_EXACT
        } else {
            FLAG_UPPER
        };

        let store_eval = if raw_eval != SCORE_NONE { raw_eval } else { 0 };
        self.tt.store(self.board.hash, best_move, best_score, store_eval, depth, flag, ply);

        if !in_check
            && (best_move.is_none() || !self.board.is_noisy(best_move))
            && best_score.abs() < SCORE_MATE_IN_MAX
            && ((flag == FLAG_EXACT)
                || (flag == FLAG_LOWER && best_score > static_eval)
                || (flag == FLAG_UPPER && best_score < static_eval))
        {
            self.update_pawn_corr(static_eval, best_score, depth);
        }

        best_score
    }

    fn format_pv(&self) -> String {
        let len = self.pv_len[0];
        let mut s = String::with_capacity(len * 6);
        for i in 0..len {
            if i > 0 {
                s.push(' ');
            }
            s.push_str(&self.pv_table[0][i].to_uci());
        }
        s
    }

    fn run_iterative_deepening(&mut self, print_info: bool) -> SearchResult {
        let mut legal = MoveList::new();
        generate_legal(&mut self.board, &mut legal, false);
        let fallback_move = if !legal.is_empty() {
            legal.moves[0]
        } else {
            Move::NONE
        };

        let mut best_move = fallback_move;
        let mut best_score = 0i32;
        let mut completed_depth = 0i32;
        let mut stability = 0u32;

        for depth in 1..=self.tm.max_depth {
            if self.tid > 0 && depth > 2 && ((depth + self.tid as i32) & 3) == 0 {
                continue;
            }
            self.seldepth = 0;

            let score = if depth >= 5 && best_score.abs() < SCORE_MATE_IN_MAX - 100 {
                let mut delta = 25;
                let mut alpha = (best_score - delta).max(-SCORE_INF);
                let mut beta = (best_score + delta).min(SCORE_INF);
                loop {
                    let s = self.negamax(depth, alpha, beta, 0, false);
                    if self.aborted {
                        break s;
                    }
                    if s <= alpha {
                        beta = (alpha + beta) / 2;
                        alpha = (alpha - delta).max(-SCORE_INF);
                        delta *= 2;
                    } else if s >= beta {
                        beta = (beta + delta).min(SCORE_INF);
                        delta *= 2;
                    } else {
                        break s;
                    }
                    if delta > 1000 {
                        alpha = -SCORE_INF;
                        beta = SCORE_INF;
                    }
                }
            } else {
                self.negamax(depth, -SCORE_INF, SCORE_INF, 0, false)
            };

            self.flush_nodes();
            if self.aborted {
                break;
            }

            completed_depth = depth;
            best_score = score;
            if self.pv_len[0] > 0 && !self.pv_table[0][0].is_none() {
                if self.pv_table[0][0] == best_move {
                    stability += 1;
                } else {
                    stability = 0;
                    best_move = self.pv_table[0][0];
                }
            }

            let total_nodes = self.global_nodes.load(Ordering::Relaxed);
            if print_info && self.tid == 0 {
                let ms = self.tm.elapsed_ms();
                let nps = if ms > 0 {
                    total_nodes * 1000 / ms
                } else {
                    total_nodes * 1000
                };
                let score_str = if score >= SCORE_MATE_IN_MAX {
                    let plies = SCORE_MATE - score;
                    format!("mate {}", (plies + 1) / 2)
                } else if score <= -SCORE_MATE_IN_MAX {
                    let plies = SCORE_MATE + score;
                    format!("mate -{}", (plies + 1) / 2)
                } else {
                    format!("cp {}", score)
                };
                let pv = self.format_pv();
                println!(
                    "info depth {} seldepth {} score {} nodes {} nps {} hashfull {} time {} pv {}",
                    depth,
                    self.seldepth,
                    score_str,
                    total_nodes,
                    nps,
                    self.tt.hashfull(),
                    ms,
                    pv
                );
            }

            if self.tid == 0 && (self.tm.should_stop_soft(stability, total_nodes) || legal.len == 1) {
                self.stop.store(true, Ordering::Relaxed);
                break;
            }
        }

        self.flush_nodes();
        SearchResult {
            best_move,
            score: best_score,
            depth: completed_depth,
            nodes: self.global_nodes.load(Ordering::Relaxed),
            elapsed_ms: self.tm.elapsed_ms(),
        }
    }
}

pub fn search(
    board: &Board,
    tt: &TranspositionTable,
    model: Option<Arc<WaveModel>>,
    limits: &SearchLimits,
    threads: usize,
    overhead_ms: u64,
    stop: Arc<AtomicBool>,
    print_info: bool,
) -> SearchResult {
    stop.store(false, Ordering::Relaxed);
    tt.new_search();
    let tm = TimeManager::new(limits, board.side, overhead_ms);
    let global_nodes = AtomicU64::new(0);
    let n_threads = threads.clamp(1, 128);
    let model_ref = model.as_deref();

    if n_threads == 1 {
        let mut main = Worker::new(0, board.clone(), tt, model_ref, &stop, &global_nodes, &tm);
        return main.run_iterative_deepening(print_info);
    }

    let mut result = SearchResult {
        best_move: Move::NONE,
        score: 0,
        depth: 0,
        nodes: 0,
        elapsed_ms: 0,
    };

    std::thread::scope(|s| {
        let mut helpers = Vec::with_capacity(n_threads - 1);
        for tid in 1..n_threads {
            let b = board.clone();
            let stop_ref = &stop;
            let nodes_ref = &global_nodes;
            let tm_ref = &tm;
            helpers.push(s.spawn(move || {
                let mut w = Worker::new(tid, b, tt, model_ref, stop_ref, nodes_ref, tm_ref);
                let _ = w.run_iterative_deepening(false);
            }));
        }

        let mut main = Worker::new(0, board.clone(), tt, model_ref, &stop, &global_nodes, &tm);
        result = main.run_iterative_deepening(print_info);
        stop.store(true, Ordering::Relaxed);

        for h in helpers {
            let _ = h.join();
        }
    });

    result.nodes = global_nodes.load(Ordering::Relaxed);
    result.elapsed_ms = tm.elapsed_ms();
    result
}
