//! SimulationBackend: malformed kernel arguments and CMEM data are errors,
//! not panics, and out-of-range values do not alias valid ones.

use cqam_core::error::CqamError;
use cqam_core::instruction::{DistId, KernelId};
use cqam_core::quantum_backend::{KernelParams, QuantumBackend};
use cqam_sim::backend::SimulationBackend;

fn int_params(param0: i64, param1: i64, cmem_data: Vec<i64>) -> KernelParams {
    KernelParams::Int { param0, param1, param2: None, cmem_data }
}

/// Apply `kernel` to a fresh `num_qubits` register.
fn apply(
    num_qubits: u8,
    kernel: KernelId,
    params: &KernelParams,
) -> Result<SimulationBackend, CqamError> {
    let mut backend = SimulationBackend::new();
    let (h, _) = backend.prep(DistId::Uniform, num_qubits, false).unwrap();
    backend.apply_kernel(h, kernel, params)?;
    Ok(backend)
}

fn assert_type_mismatch(result: Result<SimulationBackend, CqamError>) {
    match result {
        Err(CqamError::TypeMismatch { .. }) => {}
        Err(e) => panic!("expected TypeMismatch, got {}", e),
        Ok(_) => panic!("expected TypeMismatch, got Ok"),
    }
}

#[test]
fn grover_multi_target_count_beyond_data_is_an_error() {
    // Count 5 but only one target supplied; count 0 (no targets).
    assert_type_mismatch(apply(2, KernelId::GroverIter, &int_params(0, 100, vec![5, 1])));
    assert_type_mismatch(apply(2, KernelId::GroverIter, &int_params(0, 100, vec![0])));
    assert_type_mismatch(apply(2, KernelId::GroverIter, &int_params(0, 100, vec![-1, 1])));
    // A target outside the register.
    assert_type_mismatch(apply(2, KernelId::GroverIter, &int_params(0, 100, vec![2, 1, 4])));
    assert!(apply(2, KernelId::GroverIter, &int_params(0, 100, vec![2, 1, 3])).is_ok());
}

#[test]
fn grover_targets_above_u16_do_not_alias() {
    // 17 qubits: target 65539 is a valid state, and must not wrap to 3.
    let mut backend = SimulationBackend::new();
    let (h, _) = backend.prep(DistId::Uniform, 17, false).unwrap();
    let (h, _) =
        backend.apply_kernel(h, KernelId::GroverIter, &int_params(65539, 0, vec![])).unwrap();
    let probs = backend.diagonal_probabilities(h).unwrap();
    assert!(probs[65539] > 5.0 * probs[3], "target 65539 was not amplified");

    // Float targets saturated at 65535 instead.
    let (h, _) = backend.prep(DistId::Uniform, 17, false).unwrap();
    let params = KernelParams::Float { param0: 70000.0, param1: 0.0 };
    let (h, _) = backend.apply_kernel(h, KernelId::GroverIter, &params).unwrap();
    let probs = backend.diagonal_probabilities(h).unwrap();
    assert!(probs[70000] > 5.0 * probs[65535], "target 70000 was not amplified");

    // Negative targets are errors, not state 65535 (or 0).
    assert_type_mismatch(apply(17, KernelId::GroverIter, &int_params(-1, 0, vec![])));
    let params = KernelParams::Float { param0: -1.0, param1: 0.0 };
    assert_type_mismatch(apply(3, KernelId::GroverIter, &params));
    let params = KernelParams::Complex {
        param0: cqam_sim::complex::C64(f64::NAN, 0.0),
        param1: cqam_sim::complex::C64::ZERO,
    };
    assert_type_mismatch(apply(3, KernelId::GroverIter, &params));
}

#[test]
fn short_diagonal_and_permutation_data_is_an_error() {
    // DIAGONAL_UNITARY on 2 qubits needs 8 values (4 complex entries).
    assert_type_mismatch(apply(2, KernelId::DiagonalUnitary, &int_params(0, 4, vec![0; 3])));
    // PERMUTATION on 2 qubits needs 4 values.
    assert_type_mismatch(apply(2, KernelId::Permutation, &int_params(0, 0, vec![1, 0])));
    assert!(apply(2, KernelId::Permutation, &int_params(0, 0, vec![1, 0, 3, 2])).is_ok());
}

/// ControlledU CMEM block: [sub_kernel, power, param_re, param_im, target_qubits, extra...].
fn controlled_u(sub: KernelId, power: i64, target_qubits: i64, extra: &[i64]) -> KernelParams {
    let mut data = vec![sub as i64, power, 0, 0, target_qubits];
    data.extend_from_slice(extra);
    int_params(0, 100, data)
}

#[test]
fn controlled_u_short_sub_kernel_data_is_an_error() {
    // One target qubit: a diagonal needs 4 values, a permutation 2.
    assert_type_mismatch(apply(
        3,
        KernelId::ControlledU,
        &controlled_u(KernelId::DiagonalUnitary, 0, 1, &[0]),
    ));
    assert_type_mismatch(apply(
        3,
        KernelId::ControlledU,
        &controlled_u(KernelId::Permutation, 0, 2, &[0]),
    ));
    assert!(
        apply(3, KernelId::ControlledU, &controlled_u(KernelId::Permutation, 0, 1, &[1, 0]))
            .is_ok()
    );
}

#[test]
fn controlled_u_out_of_range_fields_are_errors() {
    // Power outside 0..=63 (negative values used to wrap to huge u32s).
    for power in [-1, 64, 1 << 40] {
        assert_type_mismatch(apply(
            3,
            KernelId::ControlledU,
            &controlled_u(KernelId::Diffuse, power, 0, &[]),
        ));
    }
    // target_qubits past the register (1 << 200 overflowed).
    assert_type_mismatch(apply(
        3,
        KernelId::ControlledU,
        &controlled_u(KernelId::DiagonalUnitary, 0, 200, &[0]),
    ));
    assert_type_mismatch(apply(
        3,
        KernelId::ControlledU,
        &controlled_u(KernelId::Diffuse, 0, -1, &[]),
    ));
    // A sub-kernel id that only matched after truncation to u8 (256 + 3).
    let mut params = controlled_u(KernelId::Diffuse, 0, 0, &[]);
    if let KernelParams::Int { cmem_data, .. } = &mut params {
        cmem_data[0] = 259;
    }
    assert_type_mismatch(apply(3, KernelId::ControlledU, &params));
    // A control qubit that wrapped to 0.
    let mut params = controlled_u(KernelId::Diffuse, 0, 0, &[]);
    if let KernelParams::Int { param0, .. } = &mut params {
        *param0 = 256;
    }
    assert!(matches!(
        apply(3, KernelId::ControlledU, &params),
        Err(CqamError::AddressOutOfRange { .. })
    ));
}

#[test]
fn controlled_u_power_63_finishes() {
    // Diffuse is not power-foldable; 2^63 applications used to be looped.
    let start = std::time::Instant::now();
    assert!(apply(4, KernelId::ControlledU, &controlled_u(KernelId::Diffuse, 63, 0, &[])).is_ok());
    assert!(start.elapsed().as_secs() < 10, "took {:?}", start.elapsed());
}

#[test]
fn non_unit_diagonal_entries_are_an_error() {
    let entries = |values: &[(f64, f64)]| -> Vec<i64> {
        values.iter().flat_map(|&(re, im)| [re.to_bits() as i64, im.to_bits() as i64]).collect()
    };
    let scaled = entries(&[(1.0, 0.0), (0.5, 0.0), (1.0, 0.0), (1.0, 0.0)]);
    assert_type_mismatch(apply(2, KernelId::DiagonalUnitary, &int_params(0, 4, scaled.clone())));
    // Also as a ControlledU sub-kernel on the two target qubits.
    assert_type_mismatch(apply(
        3,
        KernelId::ControlledU,
        &controlled_u(KernelId::DiagonalUnitary, 0, 2, &scaled),
    ));
    let unit = entries(&[(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)]);
    assert!(apply(2, KernelId::DiagonalUnitary, &int_params(0, 4, unit)).is_ok());
}
