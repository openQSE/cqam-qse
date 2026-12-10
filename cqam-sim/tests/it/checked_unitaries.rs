//! The cache of `qcustom` matrices found unitary: a repeated matrix is
//! not checked again, copies of the backend share the cache, and a matrix
//! that is not unitary fails every time.

use cqam_core::complex::C64;
use cqam_core::instruction::DistId;
use cqam_core::lru::CacheLimits;
use cqam_core::quantum_backend::QuantumBackend;
use cqam_sim::backend::SimulationBackend;

/// The 2-qubit shift |k> -> |k + 1 mod 4>, row-major.
fn shift() -> Vec<C64> {
    let mut m = vec![C64::ZERO; 16];
    for k in 0..4 {
        m[((k + 1) % 4) * 4 + k] = C64::ONE;
    }
    m
}

#[test]
fn a_repeated_matrix_is_checked_once() {
    let mut backend = SimulationBackend::new();
    let (h, _) = backend.prep(DistId::Zero, 2, false).unwrap();
    let (h, _) = backend.apply_custom_unitary(h, &shift(), 4).unwrap();
    let (h, _) = backend.apply_custom_unitary(h, &shift(), 4).unwrap();
    let stats = backend.cache_stats();
    assert_eq!((stats.hits, stats.misses), (1, 1));
    // A copy (a replay's or a worker's backend) shares what was checked.
    let mut copy = backend.clone();
    copy.apply_custom_unitary(h, &shift(), 4).unwrap();
    assert_eq!(backend.cache_stats().hits, 2);
    // Twice the shift: |00> -> |10>, as without the cache.
    let amplitude = backend.amplitude(h, 2).unwrap();
    assert!((amplitude.0 - 1.0).abs() < 1e-12 && amplitude.1.abs() < 1e-12, "{amplitude:?}");
}

#[test]
fn a_matrix_that_is_not_unitary_fails_every_time() {
    let mut backend = SimulationBackend::new();
    let (h, _) = backend.prep(DistId::Zero, 1, false).unwrap();
    let not_unitary = [C64::ONE, C64::ONE, C64::ZERO, C64::ONE];
    for _ in 0..2 {
        let err = backend.apply_custom_unitary(h, &not_unitary, 2).unwrap_err();
        assert!(err.to_string().contains("not unitary"), "{err}");
    }
    assert_eq!(backend.cache_stats().hits, 0);
}

#[test]
fn an_off_cache_checks_every_time() {
    let mut backend = SimulationBackend::new();
    backend.set_cache_limits(CacheLimits::OFF);
    let (h, _) = backend.prep(DistId::Zero, 2, false).unwrap();
    for _ in 0..3 {
        backend.apply_custom_unitary(h, &shift(), 4).unwrap();
    }
    let stats = backend.cache_stats();
    assert_eq!((stats.hits, stats.misses), (0, 3));
}
