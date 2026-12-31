mod attacks;
mod board;
mod movegen;
mod search;
mod timeman;
mod tt;
mod types;
mod uci;
mod wave_eval;
mod zobrist;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() >= 2 && args[1] == "bench" {
        uci::autoload_for_cli();
        let h = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(16);
        let t = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(1);
        let d = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(8);
        uci::run_bench(h, t, d);
        return;
    }
    uci::uci_loop();
}
