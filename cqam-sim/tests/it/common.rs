//! Helpers the test modules share.

use cqam_sim::complex::C64;

/// Deterministic pseudo-random normalised amplitudes, with complex
/// entries.
pub fn state(dim: usize, seed: u64) -> Vec<C64> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    let v: Vec<C64> = (0..dim).map(|_| C64(next(), next())).collect();
    let norm = v.iter().map(|z| z.norm_sq()).sum::<f64>().sqrt();
    v.into_iter().map(|z| z.scale(1.0 / norm)).collect()
}

/// A diagonal of `dim` unit-modulus entries.
pub fn unit_diagonal(dim: usize, seed: u64) -> Vec<C64> {
    state(dim, seed).into_iter().map(|z| z.scale(1.0 / z.norm())).collect()
}
