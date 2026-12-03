//! Shot-mode sampling utilities and result types.

use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use cqam_core::shot::ShotHistogram;
use cqam_vm::context::ExecutionContext;
use cqam_vm::isr::UnhandledTrap;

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
}

impl RunResult {
    /// An exact (non-shot) run.
    pub fn exact(ctx: ExecutionContext, stop: Option<EarlyStop>) -> Self {
        RunResult { ctx, shots: None, stop }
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
pub fn sample_from_dist(dist: &[(u32, f64)], rng: &mut ChaCha8Rng) -> u32 {
    let r: f64 = rng.gen_range(0.0..1.0);
    let mut cumulative = 0.0;
    for &(state, prob) in dist {
        cumulative += prob;
        if r < cumulative {
            return state;
        }
    }
    dist.last().map(|&(s, _)| s).unwrap_or(0)
}

/// Sample one outcome from a probability distribution using a seed.
pub fn sample_from_dist_seeded(dist: &[(u32, f64)], seed: u64) -> u32 {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    sample_from_dist(dist, &mut rng)
}

/// Resample an exact distribution N times into a ShotHistogram.
pub fn resample_dist(
    dist: &[(u32, f64)],
    shots: u32,
    base_seed: u64,
) -> ShotHistogram {
    let mut rng = ChaCha8Rng::seed_from_u64(base_seed);
    let mut hist = ShotHistogram::new(shots);
    for _ in 0..shots {
        let outcome = sample_from_dist(dist, &mut rng);
        hist.record(outcome);
    }
    hist
}
