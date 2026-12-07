//! SimulationBackend: per-thread random streams for HFORK and the
//! density-matrix memory limit.

use cqam_core::complex::C64;
use cqam_core::error::CqamError;
use cqam_core::instruction::{DistId, KernelId};
use cqam_core::quantum_backend::{KernelParams, QuantumBackend};
use cqam_sim::backend::SimulationBackend;
use cqam_sim::constants::DEFAULT_DENSITY_MATRIX_LIMIT;
use cqam_sim::noise::profile::density_matrix_bytes;

/// 64 single-qubit measurements of |+>, packed into a u64.
fn draw_bits(backend: &mut SimulationBackend) -> u64 {
    let mut bits = 0u64;
    for i in 0..64 {
        let (handle, _) = backend.prep(DistId::Uniform, 1, false).unwrap();
        let (post, meas) = backend.measure_qubit(handle, 0).unwrap();
        backend.release(post);
        bits |= (meas.outcome as u64) << i;
    }
    bits
}

fn seeded(seed: u64) -> SimulationBackend {
    let mut backend = SimulationBackend::new();
    backend.set_rng_seed(seed);
    backend
}

fn forked(parent: &SimulationBackend, thread_id: u16) -> SimulationBackend {
    parent.fork_thread(thread_id)
}

#[test]
fn a_threads_backend_keeps_the_settings_and_stream_but_no_state() {
    let mut parent = seeded(11);
    parent.set_density_matrix_limit(Some(density_matrix_bytes(3)));
    let (stored, _) = parent.prep(DistId::Zero, 2, false).unwrap();

    let mut worker = forked(&parent, 1);
    assert!(worker.purity(stored).is_err(), "the worker copied a state");
    assert!(parent.purity(stored).is_ok());
    assert!(matches!(
        worker.prep(DistId::Zero, 4, true),
        Err(CqamError::DensityMatrixTooLarge { qubits: 4, .. })
    ));
    // The stream is the one a whole copy would get.
    let mut whole = parent.clone();
    whole.fork_rng(1);
    assert_eq!(draw_bits(&mut forked(&parent, 1)), draw_bits(&mut whole));
}

#[test]
fn forked_threads_draw_independent_reproducible_streams() {
    let parent = seeded(42);
    let streams: Vec<u64> = (0..4).map(|tid| draw_bits(&mut forked(&parent, tid))).collect();
    for i in 0..streams.len() {
        for j in i + 1..streams.len() {
            assert_ne!(streams[i], streams[j], "threads {} and {} drew the same numbers", i, j);
        }
    }
    // Same seed, same thread: same numbers.
    assert_eq!(draw_bits(&mut forked(&seeded(42), 2)), streams[2]);
    // Without fork_rng a clone replays its parent: the bug fork_rng fixes.
    assert_eq!(draw_bits(&mut parent.clone()), draw_bits(&mut parent.clone()));
}

#[test]
fn a_later_fork_does_not_repeat_an_earlier_one() {
    let mut thread0 = forked(&seeded(7), 0);
    let first_region_worker = draw_bits(&mut forked(&thread0, 1));
    // Thread 0 reaches a second HFORK without drawing anything in between.
    thread0.fork_rng(0);
    let second_region_worker = draw_bits(&mut forked(&thread0, 1));
    assert_ne!(first_region_worker, second_region_worker);
}

#[test]
fn density_matrices_over_the_limit_are_refused() {
    let mut backend = SimulationBackend::new();
    backend.set_density_matrix_limit(Some(density_matrix_bytes(3)));
    assert!(backend.prep(DistId::Zero, 3, true).is_ok());
    let err = backend.prep(DistId::Zero, 4, true).unwrap_err();
    assert!(
        matches!(err, CqamError::DensityMatrixTooLarge { qubits: 4, .. }),
        "unexpected error: {}",
        err
    );
    assert!(err.to_string().contains("max_density_matrix_gib"), "{}", err);

    // A tensor product that would cross the limit fails before allocating.
    let (a, _) = backend.prep(DistId::Zero, 2, true).unwrap();
    let (b, _) = backend.prep(DistId::Zero, 2, true).unwrap();
    assert!(matches!(
        backend.tensor_product(a, b),
        Err(CqamError::DensityMatrixTooLarge { qubits: 4, .. })
    ));

    // Statevectors are not affected by the limit.
    assert!(backend.prep(DistId::Zero, 12, false).is_ok());

    // No limit: allowed again.
    backend.set_density_matrix_limit(None);
    assert!(backend.prep(DistId::Zero, 4, true).is_ok());
}

#[test]
fn default_limit_refuses_fifteen_qubit_density_matrices() {
    assert_eq!(DEFAULT_DENSITY_MATRIX_LIMIT, 8 << 30);
    let mut backend = SimulationBackend::new();
    backend.set_force_density_matrix(true);
    // 16 GiB: refused without trying to allocate it.
    assert!(matches!(
        backend.prep(DistId::Zero, 15, false),
        Err(CqamError::DensityMatrixTooLarge { qubits: 15, .. })
    ));
}

#[test]
fn float_and_complex_kernel_arguments_do_not_wrap() {
    // They went through `as u8`: a NaN control became qubit 0, a 2.0 + 258i
    // sub-kernel id became Fourier (258 = 256 + 2).
    let mut backend = SimulationBackend::new();
    let (h, _) = backend.prep(DistId::Zero, 2, false).unwrap();
    let nan_control = KernelParams::Float { param0: f64::NAN, param1: 0.5 };
    assert!(backend.apply_kernel(h, KernelId::ControlledU, &nan_control).is_err());
    let wrapped_sub = KernelParams::Complex { param0: C64(0.0, 258.0), param1: C64(0.5, 0.0) };
    assert!(backend.apply_kernel(h, KernelId::ControlledU, &wrapped_sub).is_err());
}

#[test]
fn kernel_errors_on_large_statevectors_are_returned() {
    // A kernel error on a statevector used to promote the register to a
    // density matrix and retry: a panic above 16 qubits, a 16 GiB allocation
    // at 15 qubits.
    let mut backend = SimulationBackend::new();
    let (h, _) = backend.prep(DistId::Zero, 17, false).unwrap();
    let params = KernelParams::Float { param0: 30.0, param1: 0.5 };
    assert!(matches!(
        backend.apply_kernel(h, KernelId::ControlledU, &params),
        Err(CqamError::AddressOutOfRange { .. })
    ));
}

#[test]
fn partial_trace_respects_the_density_matrix_limit() {
    let mut backend = SimulationBackend::new();
    backend.set_density_matrix_limit(Some(density_matrix_bytes(3)));
    let (h, _) = backend.prep(DistId::Uniform, 6, false).unwrap();
    assert!(backend.partial_trace(h, 3).is_ok());
    assert!(matches!(
        backend.partial_trace(h, 4),
        Err(CqamError::DensityMatrixTooLarge { qubits: 4, .. })
    ));

    // Default limit: a 15-qubit reduced state (16 GiB) is refused up front.
    let mut backend = SimulationBackend::new();
    let (h, _) = backend.prep(DistId::Zero, 20, false).unwrap();
    assert!(matches!(
        backend.partial_trace(h, 15),
        Err(CqamError::DensityMatrixTooLarge { qubits: 15, .. })
    ));
}

/// A tensor product over the statevector limit fails, and both registers
/// are still there: the backend removed them before computing the product.
#[test]
fn a_failed_tensor_product_keeps_its_operands() {
    let mut backend = SimulationBackend::new();
    let (a, _) = backend.prep(DistId::Zero, 13, false).unwrap();
    let (b, _) = backend.prep(DistId::Uniform, 13, false).unwrap();
    assert!(matches!(backend.tensor_product(a, b), Err(CqamError::QubitLimitExceeded { .. })));
    assert_eq!(backend.num_qubits(a).unwrap(), 13);
    assert_eq!(backend.num_qubits(b).unwrap(), 13);
    assert!((backend.amplitude(b, 0).unwrap().0 - (1.0 / 8192f64).sqrt()).abs() < 1e-12);
}

/// With no density-matrix limit, a mixed tensor product over MAX_QUBITS is
/// an error. It was an assertion, so the VM panicked.
#[test]
fn a_mixed_tensor_product_over_the_qubit_limit_is_an_error() {
    let mut backend = SimulationBackend::new();
    backend.set_density_matrix_limit(None);
    for (mixed_a, mixed_b) in [(true, true), (true, false), (false, true)] {
        let (a, _) = backend.prep(DistId::Zero, 9, mixed_a).unwrap();
        let (b, _) = backend.prep(DistId::Zero, 8, mixed_b).unwrap();
        assert!(
            matches!(
                backend.tensor_product(a, b),
                Err(CqamError::QubitLimitExceeded { required: 17, max: 16, .. })
            ),
            "mixed: {} and {}",
            mixed_a,
            mixed_b
        );
        assert_eq!(backend.num_qubits(a).unwrap(), 9);
    }
}

/// The CPU backend names its engine, computes in f64, and its limits are
/// the statevector and density-matrix limits; max_qubits() follows the
/// forced representation.
#[test]
fn capabilities_report_the_engine_and_its_limits() {
    use cqam_core::quantum_backend::Precision;
    use cqam_sim::constants::{MAX_QUBITS, MAX_SV_QUBITS};
    let mut backend = SimulationBackend::new();
    let caps = backend.capabilities();
    assert_eq!(caps.name, "cpu");
    assert_eq!(caps.precision, Precision::F64);
    assert_eq!((caps.max_pure_qubits, caps.max_mixed_qubits), (MAX_SV_QUBITS, MAX_QUBITS));
    assert_eq!(backend.max_qubits(), MAX_SV_QUBITS);
    backend.set_force_density_matrix(true);
    assert_eq!(backend.max_qubits(), MAX_QUBITS);
    assert!(backend.flush().is_ok());
}

/// A partial trace keeping no qubits, or all of them, is an error for a
/// mixed register as for a pure one. On a mixed register it was an
/// assertion, so it panicked.
#[test]
fn partial_trace_partitions_out_of_range_are_errors() {
    let mut backend = SimulationBackend::new();
    for mixed in [false, true] {
        let (h, _) = backend.prep(DistId::Ghz, 3, mixed).unwrap();
        for keep in [0, 3, 4] {
            assert!(
                matches!(backend.partial_trace(h, keep), Err(CqamError::TypeMismatch { .. })),
                "mixed {} keep {}",
                mixed,
                keep
            );
        }
        assert_eq!(backend.num_qubits(h).unwrap(), 3);
    }
}
