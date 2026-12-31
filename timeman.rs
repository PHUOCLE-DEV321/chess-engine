use crate::types::WHITE;
use std::time::Instant;

#[derive(Clone, Default)]
pub struct SearchLimits {
    pub wtime: Option<u64>,
    pub btime: Option<u64>,
    pub winc: u64,
    pub binc: u64,
    pub movestogo: Option<u64>,
    pub movetime: Option<u64>,
    pub depth: Option<i32>,
    pub nodes: Option<u64>,
    pub infinite: bool,
}

#[derive(Clone)]
pub struct TimeManager {
    start: Instant,
    pub soft_ms: Option<u64>,
    pub hard_ms: Option<u64>,
    pub max_depth: i32,
    pub max_nodes: Option<u64>,
}

impl TimeManager {
    pub fn new(limits: &SearchLimits, side: usize, overhead_ms: u64) -> Self {
        let max_depth = limits.depth.unwrap_or(64).clamp(1, 64);
        let max_nodes = limits.nodes;

        let (soft_ms, hard_ms) = if limits.infinite {
            (None, None)
        } else if let Some(mt) = limits.movetime {
            let safe = mt.saturating_sub(overhead_ms).max(1);
            (Some(safe), Some(safe))
        } else if let Some(time_left) = if side == WHITE {
            limits.wtime
        } else {
            limits.btime
        } {
            let inc = if side == WHITE {
                limits.winc
            } else {
                limits.binc
            };
            let usable = time_left.saturating_sub(overhead_ms).max(1);
            let mtg = limits.movestogo.unwrap_or(28).clamp(1, 60);
            let base = usable / mtg + (inc * 3) / 4;
            let hard = (base * 3).min((usable * 4) / 5).max(1);
            let soft = base.min(hard).max(1);
            (Some(soft), Some(hard))
        } else {
            (None, None)
        };

        Self {
            start: Instant::now(),
            soft_ms,
            hard_ms,
            max_depth,
            max_nodes,
        }
    }

    #[inline(always)]
    pub fn elapsed_ms(&self) -> u64 {
        self.start.elapsed().as_millis() as u64
    }

    #[inline(always)]
    pub fn should_stop_hard(&self, nodes: u64) -> bool {
        if let Some(limit) = self.max_nodes {
            if nodes >= limit {
                return true;
            }
        }
        if let Some(hard) = self.hard_ms {
            if self.elapsed_ms() >= hard {
                return true;
            }
        }
        false
    }

    #[inline(always)]
    pub fn should_stop_soft(&self, stability: u32, nodes: u64) -> bool {
        if let Some(limit) = self.max_nodes {
            if nodes >= limit {
                return true;
            }
        }
        if let Some(soft) = self.soft_ms {
            let factor = match stability {
                0..=1 => 115,
                2 => 100,
                3..=4 => 85,
                _ => 72,
            };
            let target = (soft * factor) / 100;
            if self.elapsed_ms() >= target.min(self.hard_ms.unwrap_or(target)) {
                return true;
            }
        }
        false
    }
}
