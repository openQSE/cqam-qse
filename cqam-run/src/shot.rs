//! Shot-mode sampling utilities and result types.

use cqam_core::lru::CacheStats;
use cqam_core::sampling::{Cdf, pick};
use cqam_core::shot::ShotHistogram;
use cqam_vm::context::ExecutionContext;
use cqam_vm::isr::UnhandledTrap;
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Result of program execution, exact or shot-sampled.
pub struct RunResult {
    /// Final state of thread 0. When a shot replay halted the run, this is
    /// that shot's state.
    pub ctx: ExecutionContext,
    /// `Some(N)` for a shot-sampled run (`--shots N`): histograms are in the
    /// H registers as `HybridValue::Hist`.
    pub shots: Option<u32>,
    /// Why the run stopped before the program ended, other than HALT or an
    /// unhandled trap of the program's own run (those are in the PSW and
    /// `ctx.unhandled_traps`).
    pub stop: Option<EarlyStop>,
    /// What the run's user should know that is not an error, such as QPU
    /// observations the shot budget ended before their estimates
    /// converged.
    pub notes: Vec<String>,
    /// What the run's caches did (`--verbose` prints it).
    pub caches: Vec<CacheUse>,
}

/// What one of a run's caches did.
#[derive(Debug, Clone, PartialEq)]
pub struct CacheUse {
    /// What the cache holds, such as "compiled circuits".
    pub name: &'static str,
    pub stats: CacheStats,
    /// More about it, if anything, such as the time the misses took.
    pub detail: Option<String>,
}

impl RunResult {
    /// An exact (non-shot) run.
    pub fn exact(ctx: ExecutionContext, stop: Option<EarlyStop>) -> Self {
        RunResult { ctx, shots: None, stop, notes: Vec::new(), caches: Vec::new() }
    }

    /// Get a reference to the underlying ExecutionContext.
    pub fn ctx(&self) -> &ExecutionContext {
        &self.ctx
    }

    /// Whether this was a shot-sampled run.
    pub fn is_shots(&self) -> bool {
        self.shots.is_some()
    }
}

/// Why a run stopped early.
#[derive(Debug, Clone, PartialEq)]
pub enum EarlyStop {
    /// `thread` reached the cycle limit (`max_cycles`) at `pc`; `shot` is
    /// the 0-based shot when it happened in a shot-mode replay.
    CycleLimit { thread: u16, pc: usize, limit: usize, shot: Option<u32> },
    /// A shot-mode replay (0-based `shot` of `shots`) halted at `pc`, which
    /// halts the run: by an unhandled `trap`, or (`None`) by HALT or by
    /// running off the end of the program before its quantum section ended.
    ShotHalted { shot: u32, shots: u32, pc: usize, trap: Option<UnhandledTrap> },
}

/// What a shot-mode random stream is for (see [`derive_seed`]).
pub const STREAM_BACKEND: u64 = 0;
/// Sampling H register `i` uses stream `STREAM_SAMPLE + i`.
pub const STREAM_SAMPLE: u64 = 0x100;
/// Resampling H register `i` into a histogram uses `STREAM_RESAMPLE + i`.
pub const STREAM_RESAMPLE: u64 = 0x200;

/// An independent seed for one purpose in one shot of one quantum section.
///
/// Every (section, shot, purpose) gets its own stream. Seeds that differ
/// by small offsets of one base (e.g. `seed` and `seed + 1000 * i`) are
/// not safe here: seeding the simulator and a sampler alike makes them draw
/// the same numbers, which correlates outcomes that are independent.
pub fn derive_seed(base: u64, section: u64, shot: u64, purpose: u64) -> u64 {
    const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;
    fn mix(mut z: u64) -> u64 {
        // SplitMix64 finalizer.
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    [section, shot, purpose]
        .iter()
        .fold(mix(base ^ GOLDEN), |h, &v| mix(h ^ v.wrapping_add(GOLDEN)))
}

/// Sample one outcome from a probability distribution.
pub fn sample_from_dist(dist: &[(u64, f64)], rng: &mut ChaCha8Rng) -> u64 {
    let r: f64 = rng.gen_range(0.0..1.0);
    match pick(dist.iter().map(|&(_, p)| p), r) {
        Some(k) => dist[k].0,
        None => dist.last().map(|&(s, _)| s).unwrap_or(0),
    }
}

/// Sample one outcome from a probability distribution using a seed.
pub fn sample_from_dist_seeded(dist: &[(u64, f64)], seed: u64) -> u64 {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    sample_from_dist(dist, &mut rng)
}

/// The uniform number [`sample_from_dist_seeded`] draws with `seed`.
pub fn uniform_seeded(seed: u64) -> f64 {
    ChaCha8Rng::seed_from_u64(seed).gen_range(0.0..1.0)
}

/// Resample an exact distribution N times into a ShotHistogram.
///
/// The draws are those of [`sample_from_dist`], by binary search of a
/// cumulative distribution built once.
pub fn resample_dist(dist: &[(u64, f64)], shots: u32, base_seed: u64) -> ShotHistogram {
    let mut rng = ChaCha8Rng::seed_from_u64(base_seed);
    let cdf = Cdf::new(dist.iter().map(|&(_, p)| p));
    let fallback = dist.len().checked_sub(1);
    let mut counts = vec![0u32; dist.len()];
    let mut none = 0u32;
    for _ in 0..shots {
        let r: f64 = rng.gen_range(0.0..1.0);
        match cdf.pick(r).or(fallback) {
            Some(k) => counts[k] += 1,
            None => none += 1,
        }
    }
    let mut hist = ShotHistogram::new(shots);
    for (&(state, _), &count) in dist.iter().zip(&counts) {
        if count > 0 {
            *hist.counts.entry(state).or_insert(0) += count;
        }
    }
    // An empty distribution: outcome 0, as sample_from_dist reports.
    if none > 0 {
        *hist.counts.entry(0).or_insert(0) += none;
    }
    hist
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One draw per shot from the same stream: the histogram before
    /// resampling searched a cumulative distribution.
    fn scanned(dist: &[(u64, f64)], shots: u32, seed: u64) -> ShotHistogram {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut hist = ShotHistogram::new(shots);
        for _ in 0..shots {
            hist.record(sample_from_dist(dist, &mut rng));
        }
        hist
    }

    #[test]
    fn resampling_draws_what_one_draw_per_shot_draws() {
        let dists: [Vec<(u64, f64)>; 5] = [
            vec![(0, 0.5), (3, 0.5)],
            (0..1000u64).map(|k| (k * 7, 1.0 / 1000.0)).collect(),
            // Rounding noise and a total short of 1.
            vec![(1, 0.3), (2, -1e-17), (5, 0.2), (6, 0.0), (9, 0.4999)],
            vec![(4, 1.0)],
            vec![],
        ];
        for dist in &dists {
            for seed in [1, 2, 99] {
                assert_eq!(resample_dist(dist, 5000, seed), scanned(dist, 5000, seed));
            }
        }
    }
}
