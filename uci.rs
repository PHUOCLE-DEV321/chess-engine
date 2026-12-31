use crate::board::Board;
use crate::movegen::{generate_legal, parse_uci_move, perft};
use crate::search::search;
use crate::timeman::SearchLimits;
use crate::tt::TranspositionTable;
use crate::types::*;
use crate::wave_eval::{self, eval_material_fallback, WaveEvaluator};
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Instant;

pub const BENCH_FENS: [&str; 24] = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 10",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "r1bqkbnr/pp1ppppp/2n5/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
    "r1bqk1nr/pppp1ppp/2n5/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    "rnbqkb1r/ppp2ppp/4pn2/3p4/2PP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 0 4",
    "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 4 7",
    "r2q1rk1/1pp2ppp/p1np1n2/2b1p1B1/4P3/1BNP1N2/PPP2PPP/R2Q1RK1 b - - 1 9",
    "r2qkb1r/pp1bpppp/2np1n2/8/3NP3/2N5/PPP1BPPP/R1BQK2R w KQkq - 2 7",
    "r1b2rk1/2q1bppp/p2p1n2/np2p3/3PP3/1BN2N2/PPB2PPP/R1BQR1K1 w - - 0 12",
    "r2qr1k1/pbpn1ppp/1p1bpn2/3p4/2PP4/1PN1PN2/PB2BPPP/R2QR1K1 w - - 0 11",
    "2rr3k/1p3pp1/p2bpq1p/3n4/3P4/1B3NP1/PP1Q1P1P/3RR1K1 w - - 0 21",
    "r1b1k2r/pp2qppp/2n1pn2/3p4/1bPP4/2N1PN2/PP2BPPP/R1BQK2R w KQkq - 2 8",
    "3r2k1/p4ppp/1p2p3/2q1P3/2P5/1P3QP1/P4P1P/3R2K1 w - - 0 25",
    "8/5pk1/6p1/3P3p/4B3/6P1/5P1P/2b3K1 w - - 0 40",
    "8/p3k1pp/1p6/8/2P5/1P2K3/P5PP/8 w - - 0 35",
    "4r1k1/p4ppp/1p6/3B4/8/2n2P2/P5PP/2R3K1 w - - 0 28",
    "8/1p3pk1/p5p1/P2p3p/1P1P3P/2P3P1/5PK1/8 b - - 0 40",
    "2r3k1/1p1qbppp/p2p1n2/4p3/4P3/1NN1BP2/PPPQ2PP/2KR3R w - - 0 14",
    "r3r1k1/pp1n1ppp/2pbpn2/3p4/2PP4/1PN1PN2/PB1QBPPP/R3R1K1 w - - 0 12",
    "8/3k4/8/3PK3/8/8/8/8 w - - 0 50",
];

struct UciState {
    board: Board,
    tt: Arc<TranspositionTable>,
    threads: usize,
    hash_mb: usize,
    overhead_ms: u64,
    model_path: String,
    stop: Arc<AtomicBool>,
    search_thread: Option<JoinHandle<()>>,
}

impl UciState {
    fn new() -> Self {
        let mut s = Self {
            board: Board::startpos(),
            tt: Arc::new(TranspositionTable::new(16)),
            threads: 1,
            hash_mb: 16,
            overhead_ms: 30,
            model_path: "models/tsw_v6.tsw".to_string(),
            stop: Arc::new(AtomicBool::new(false)),
            search_thread: None,
        };
        s.try_autoload_model();
        s
    }

    fn try_autoload_model(&mut self) {
        let mut candidates: Vec<PathBuf> = vec![
            PathBuf::from("models/tsw_v6.tsw"),
            PathBuf::from("tsw_v6.tsw"),
        ];
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                candidates.push(dir.join("models/tsw_v6.tsw"));
                candidates.push(dir.join("tsw_v6.tsw"));
            }
        }
        for c in candidates {
            if c.exists() {
                if wave_eval::load_file(&c).is_ok() {
                    self.model_path = c.to_string_lossy().to_string();
                    return;
                }
            }
        }
    }

    fn stop_search(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.search_thread.take() {
            let _ = h.join();
        }
    }

    fn handle_position(&mut self, args: &[&str]) {
        self.stop_search();
        if args.is_empty() {
            return;
        }
        let mut i;
        let mut b = if args[0] == "startpos" {
            i = 1;
            Board::startpos()
        } else if args[0] == "fen" {
            i = 1;
            let mut fen_parts = Vec::with_capacity(6);
            while i < args.len() && args[i] != "moves" {
                fen_parts.push(args[i]);
                i += 1;
            }
            match Board::from_fen(&fen_parts.join(" ")) {
                Ok(pos) => pos,
                Err(e) => {
                    println!("info string FEN error: {}", e);
                    return;
                }
            }
        } else {
            return;
        };

        if i < args.len() && args[i] == "moves" {
            i += 1;
            while i < args.len() {
                if let Some(m) = parse_uci_move(&mut b, args[i]) {
                    b.make_move(m);
                } else {
                    break;
                }
                i += 1;
            }
        }
        self.board = b;
    }

    fn handle_setoption(&mut self, args: &[&str]) {
        self.stop_search();
        let mut name_parts = Vec::new();
        let mut value_parts = Vec::new();
        let mut mode = 0;
        for &tok in args {
            match tok.to_ascii_lowercase().as_str() {
                "name" if mode == 0 => mode = 1,
                "value" if mode == 1 => mode = 2,
                _ => {
                    if mode == 1 {
                        name_parts.push(tok);
                    } else if mode == 2 {
                        value_parts.push(tok);
                    }
                }
            }
        }
        let name = name_parts.join(" ").to_ascii_lowercase();
        let value = value_parts.join(" ");

        match name.as_str() {
            "threads" => {
                if let Ok(t) = value.parse::<usize>() {
                    self.threads = t.clamp(1, 128);
                }
            }
            "hash" => {
                if let Ok(mb) = value.parse::<usize>() {
                    self.hash_mb = mb.clamp(1, 65536);
                    self.tt = Arc::new(TranspositionTable::new(self.hash_mb));
                }
            }
            "clear hash" => {
                self.tt.clear();
            }
            "move overhead" => {
                if let Ok(ms) = value.parse::<u64>() {
                    self.overhead_ms = ms.min(5000);
                }
            }
            "usemetaeval" => {
                let on = matches!(value.to_ascii_lowercase().as_str(), "true" | "1" | "yes" | "on");
                wave_eval::set_enabled(on);
            }
            "wavemodelpath" | "metaevalpath" => {
                if !value.is_empty() && value != "<empty>" {
                    match wave_eval::load_file(&value) {
                        Ok(m) => {
                            self.model_path = value;
                            println!(
                                "info string Loaded TSWAVE01 v{} (harmonics={}, path={})",
                                m.version, m.harmonics, self.model_path
                            );
                        }
                        Err(e) => {
                            println!("info string Wave load failed: {}", e);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    fn handle_go(&mut self, args: &[&str]) {
        self.stop_search();
        let mut limits = SearchLimits::default();
        let mut i = 0;
        while i < args.len() {
            match args[i] {
                "wtime" if i + 1 < args.len() => {
                    limits.wtime = args[i + 1].parse().ok();
                    i += 2;
                }
                "btime" if i + 1 < args.len() => {
                    limits.btime = args[i + 1].parse().ok();
                    i += 2;
                }
                "winc" if i + 1 < args.len() => {
                    limits.winc = args[i + 1].parse().unwrap_or(0);
                    i += 2;
                }
                "binc" if i + 1 < args.len() => {
                    limits.binc = args[i + 1].parse().unwrap_or(0);
                    i += 2;
                }
                "movestogo" if i + 1 < args.len() => {
                    limits.movestogo = args[i + 1].parse().ok();
                    i += 2;
                }
                "movetime" if i + 1 < args.len() => {
                    limits.movetime = args[i + 1].parse().ok();
                    i += 2;
                }
                "depth" if i + 1 < args.len() => {
                    limits.depth = args[i + 1].parse().ok();
                    i += 2;
                }
                "nodes" if i + 1 < args.len() => {
                    limits.nodes = args[i + 1].parse().ok();
                    i += 2;
                }
                "infinite" => {
                    limits.infinite = true;
                    i += 1;
                }
                _ => i += 1,
            }
        }

        let b = self.board.clone();
        let tt = self.tt.clone();
        let model = wave_eval::current_model();
        let threads = self.threads;
        let overhead_ms = self.overhead_ms;
        let stop = self.stop.clone();

        self.search_thread = Some(std::thread::spawn(move || {
            let res = search(&b, &tt, model, &limits, threads, overhead_ms, stop, true);
            println!("bestmove {}", res.best_move.to_uci());
            let _ = io::stdout().flush();
        }));
    }

    fn handle_eval(&self) {
        let model = wave_eval::current_model();
        let score = if let Some(m) = model.as_deref() {
            let mut ev = WaveEvaluator::new();
            ev.eval_fresh(&self.board, m)
        } else {
            eval_material_fallback(&self.board)
        };
        let label = if let Some((v, _)) = wave_eval::loaded_info() {
            if wave_eval::is_enabled() {
                format!("TSWAVE01 v{}", v)
            } else {
                "material (UseMetaEval=false)".to_string()
            }
        } else {
            "material (no model)".to_string()
        };
        println!("Static eval ({}): {} cp (STM)", label, score);
    }

    fn handle_perft(&mut self, args: &[&str]) {
        self.stop_search();
        let depth = args.first().and_then(|s| s.parse::<u32>().ok()).unwrap_or(1);
        let mut legal = MoveList::new();
        generate_legal(&mut self.board, &mut legal, false);
        let start = Instant::now();
        let mut total = 0u64;
        for &m in legal.as_slice() {
            let undo = self.board.make_move(m);
            let cnt = perft(&mut self.board, depth.saturating_sub(1));
            self.board.unmake_move(m, undo);
            total += cnt;
            println!("{}: {}", m.to_uci(), cnt);
        }
        let ms = start.elapsed().as_millis().max(1) as u64;
        println!("Nodes searched: {} ({} ms, {} nps)", total, ms, total * 1000 / ms);
    }
}

pub fn run_bench(hash_mb: usize, threads: usize, depth: i32) {
    let use_hash = hash_mb.clamp(1, 65536);
    let use_threads = threads.clamp(1, 128);
    let use_depth = depth.clamp(1, 32);

    let tt = TranspositionTable::new(use_hash);
    let model = wave_eval::current_model();
    let stop = Arc::new(AtomicBool::new(false));
    let limits = SearchLimits {
        depth: Some(use_depth),
        ..SearchLimits::default()
    };

    let mut total_nodes = 0u64;
    let start = Instant::now();
    for fen in BENCH_FENS {
        let b = Board::from_fen(fen).expect("valid bench FEN");
        let res = search(&b, &tt, model.clone(), &limits, use_threads, 0, stop.clone(), false);
        total_nodes += res.nodes;
    }
    let elapsed_ms = start.elapsed().as_millis() as u64;
    let nps = if elapsed_ms > 0 {
        total_nodes * 1000 / elapsed_ms
    } else {
        total_nodes * 1000
    };
    println!("===========================");
    println!("Total time (ms) : {}", elapsed_ms);
    println!("Nodes searched  : {}", total_nodes);
    println!("Nodes/second    : {}", nps);
    println!("===========================");
}

pub fn uci_loop() {
    let mut state = UciState::new();
    let stdin = io::stdin();
    let stdout = io::stdout();

    for line in stdin.lock().lines() {
        let Ok(line) = line else {
            break;
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let tokens: Vec<&str> = trimmed.split_whitespace().collect();
        match tokens[0] {
            "uci" => {
                println!("id name Tesla-TSW 1.0 Rust");
                println!("id author Tesla Chess");
                println!("option name Threads type spin default 1 min 1 max 128");
                println!("option name Hash type spin default 16 min 1 max 65536");
                println!("option name Clear Hash type button");
                println!("option name Move Overhead type spin default 30 min 0 max 5000");
                println!(
                    "option name UseMetaEval type check default {}",
                    if wave_eval::is_enabled() { "true" } else { "false" }
                );
                println!("option name WaveModelPath type string default {}", state.model_path);
                println!("option name MetaEvalPath type string default {}", state.model_path);
                println!("uciok");
            }
            "isready" => {
                println!("readyok");
            }
            "ucinewgame" => {
                state.stop_search();
                state.tt.clear();
                state.board = Board::startpos();
            }
            "setoption" => state.handle_setoption(&tokens[1..]),
            "position" => state.handle_position(&tokens[1..]),
            "go" => state.handle_go(&tokens[1..]),
            "stop" => state.stop_search(),
            "d" => {
                state.board.print_board();
                state.handle_eval();
            }
            "eval" => state.handle_eval(),
            "perft" => state.handle_perft(&tokens[1..]),
            "bench" => {
                state.stop_search();
                let h = tokens.get(1).and_then(|s| s.parse().ok()).unwrap_or(16);
                let t = tokens.get(2).and_then(|s| s.parse().ok()).unwrap_or(1);
                let d = tokens.get(3).and_then(|s| s.parse().ok()).unwrap_or(8);
                run_bench(h, t, d);
            }
            "quit" => {
                state.stop_search();
                break;
            }
            _ => {}
        }
        let _ = stdout.lock().flush();
    }
}

pub fn autoload_for_cli() {
    let mut s = UciState::new();
    let _ = &mut s;
}
