//! Integration test: validate kernel decompositions against sim kernel unitaries.
//!
//! For each of the 11 kernels at n=2, n=3, and n=4 qubits, this test:
//!   1. Extracts the reference unitary by probing the cqam-sim kernel with basis states.
//!   2. Decomposes the kernel op via `decompose_to_standard`.
//!   3. Extracts the decomposed unitary from the resulting gate sequence.
//!   4. Compares the two unitaries exactly, phase included (Frobenius norm of
//!      the difference < 1e-10): decompositions record their global phase as
//!      `Op::GlobalPhase`, which matters once the sequence is controlled.

use std::f64::consts::PI;

use cqam_core::circuit_ir::{ApplyKernel, MicroProgram, Op, QWire};
use cqam_core::circuit_ir::{Gate1q, Gate2q};
use cqam_core::complex::C64;
use cqam_core::gate_sim::{apply_1q, apply_2q, qubit_mask};
use cqam_core::instruction::KernelId;
use cqam_core::quantum_backend::KernelParams;

use cqam_sim::kernel::Kernel as SimKernel;
use cqam_sim::kernels::controlled_u::ControlledU;
use cqam_sim::kernels::diagonal::DiagonalUnitary;
use cqam_sim::kernels::diffuse::Diffuse;
use cqam_sim::kernels::entangle::Entangle;
use cqam_sim::kernels::fourier::Fourier;
use cqam_sim::kernels::fourier_inv::FourierInv;
use cqam_sim::kernels::grover::GroverIter;
use cqam_sim::kernels::init::Init;
use cqam_sim::kernels::permutation::Permutation;
use cqam_sim::kernels::phase::PhaseShift;
use cqam_sim::kernels::rotate::Rotate;
use cqam_sim::statevector::Statevector;

use cqam_micro::decompose::decompose_to_standard;

// =============================================================================
// Statevector simulation helpers (duplicated from decompose/mod.rs tests
// since those are pub(super) inside #[cfg(test)])
// =============================================================================

/// The gate's matrix (cqam-core's), refusing gates the decomposer should not emit.
fn gate1q_matrix(gate: &Gate1q) -> [C64; 4] {
    match gate {
        Gate1q::U3(..) => panic!("U3 not expected in decomposition output"),
        Gate1q::Custom(_) => panic!("Custom gate not expected in decomposition output"),
        _ => gate.matrix().expect("decomposition output has resolved parameters"),
    }
}

/// The gate's matrix (cqam-core's), refusing gates the decomposer should not emit.
fn gate2q_matrix(gate: &Gate2q) -> [C64; 16] {
    match gate {
        Gate2q::EchoCrossResonance => panic!("ECR not expected in decomposition output"),
        Gate2q::Custom(_) => panic!("Custom gate not expected in decomposition output"),
        _ => gate.matrix(),
    }
}

fn apply_ops_to_sv(amps: &[C64], ops: &[Op], n: u8) -> Vec<C64> {
    let mut state = amps.to_vec();
    for op in ops {
        match op {
            Op::Gate1q(g) => {
                apply_1q(
                    &mut state,
                    qubit_mask(n as usize, g.wire.0 as usize),
                    &gate1q_matrix(&g.gate),
                );
            }
            Op::Gate2q(g) => {
                let (a, b) = (g.wire_a.0 as usize, g.wire_b.0 as usize);
                let (a, b) = (qubit_mask(n as usize, a), qubit_mask(n as usize, b));
                apply_2q(&mut state, a, b, &gate2q_matrix(&g.gate));
            }
            Op::GlobalPhase(phi) => {
                let f = C64::exp_i(*phi);
                state.iter_mut().for_each(|a| *a = f * *a);
            }
            _ => {}
        }
    }
    state
}

/// Unitary of a decomposed program on its first `n` wires.
///
/// The decomposer may append ancilla wires (wire indices `n..num_wires`) for
/// multi-controlled gates. Each column is computed with the ancillas starting
/// in |0>; the ancillas must end in |0> as well, which is asserted, and the
/// returned matrix is the block on the `n` program wires.
fn decomposed_unitary(program: &MicroProgram, n: usize) -> Vec<C64> {
    let total = program.num_wires as usize;
    assert!(total >= n, "decomposed program has fewer wires than the kernel");
    let anc = total - n;
    let dim = 1usize << n;
    let mut unitary = vec![C64::ZERO; dim * dim];
    for col in 0..dim {
        let mut amps = vec![C64::ZERO; 1usize << total];
        // Big-endian: program wires are the high bits, ancillas the low bits.
        amps[col << anc] = C64::ONE;
        let result = apply_ops_to_sv(&amps, &program.ops, total as u8);
        for (idx, amp) in result.iter().enumerate() {
            if idx & ((1usize << anc) - 1) == 0 {
                unitary[(idx >> anc) * dim + col] = *amp;
            } else {
                assert!(
                    amp.norm() < 1e-10,
                    "ancilla not returned to |0> (column {}, index {}, |amp| = {})",
                    col,
                    idx,
                    amp.norm()
                );
            }
        }
    }
    unitary
}

fn kernel_unitary(kernel: &dyn SimKernel, n: u8) -> Vec<C64> {
    let dim = 1usize << n;
    let mut unitary = vec![C64::ZERO; dim * dim];
    for col in 0..dim {
        let mut amps = vec![C64::ZERO; dim];
        amps[col] = C64::ONE;
        let sv = Statevector::from_amplitudes(amps).unwrap();
        let result = kernel.apply_sv(&sv).unwrap();
        let result_amps = result.amplitudes();
        for row in 0..dim {
            unitary[row * dim + col] = result_amps[row];
        }
    }
    unitary
}

/// Compare two unitaries exactly, global phase included: ||A - B||_F < tol.
fn unitaries_equal_exact(a: &[C64], b: &[C64], tol: f64) -> bool {
    assert_eq!(a.len(), b.len());
    let frob_sq: f64 = a.iter().zip(b).map(|(x, y)| (*x - *y).norm_sq()).sum();
    frob_sq.sqrt() < tol
}

fn make_wires(n: usize) -> Vec<QWire> {
    (0..n).map(|i| QWire(i as u32)).collect()
}

// =============================================================================
// Helpers for complex kernel params
// =============================================================================

fn make_kernel_program(n: usize, kernel_id: KernelId, params: KernelParams) -> MicroProgram {
    let wires = make_wires(n);
    let mut mp = MicroProgram::new(n as u32);
    mp.push(Op::Kernel(ApplyKernel { wires, kernel: kernel_id, params }));
    mp
}

fn make_controlled_u_params(
    control_qubit: u8,
    sub_kernel_id: KernelId,
    target_qubits: u8,
    power: u8,
    sub_param: f64,
) -> KernelParams {
    // New encoding: param0 = control qubit index, param1 = CMEM base (unused in tests),
    // cmem_data = [sub_kernel_id, power, param_re_bits, param_im_bits, target_qubits]
    KernelParams::Int {
        param0: control_qubit as i64,
        param1: 0, // CMEM base (not used by decomposer)
        param2: None,
        cmem_data: vec![
            u8::from(sub_kernel_id) as i64,
            power as i64,
            sub_param.to_bits() as i64,
            0i64, // param_im_bits = 0.0
            target_qubits as i64,
        ],
    }
}

fn make_diagonal_sim(n: usize) -> DiagonalUnitary {
    let dim = 1usize << n;
    let diagonal: Vec<C64> = (0..dim).map(|k| C64::exp_i(PI * k as f64 / dim as f64)).collect();
    DiagonalUnitary { first: 0, diagonal }
}

fn make_diagonal_params(n: usize) -> KernelParams {
    let dim = 1usize << n;
    let mut cmem_data = Vec::with_capacity(2 * dim);
    for k in 0..dim {
        let c = C64::exp_i(PI * k as f64 / dim as f64);
        cmem_data.push(c.0.to_bits() as i64);
        cmem_data.push(c.1.to_bits() as i64);
    }
    // The VM passes the dimension in param1.
    KernelParams::Int { param0: 0, param1: dim as i64, param2: None, cmem_data }
}

fn make_permutation_sim(n: usize) -> Permutation {
    let dim = 1usize << n;
    let table: Vec<usize> = (0..dim).map(|k| (k + 1) % dim).collect();
    Permutation::new(table).unwrap()
}

fn make_permutation_params(n: usize) -> KernelParams {
    let dim = 1usize << n;
    let cmem_data: Vec<i64> = (0..dim).map(|k| ((k + 1) % dim) as i64).collect();
    KernelParams::Int { param0: 0, param1: 0, param2: None, cmem_data }
}

// =============================================================================
// Test macro
// =============================================================================

macro_rules! default_int_params {
    () => {
        KernelParams::Int { param0: 0, param1: 0, param2: None, cmem_data: vec![] }
    };
}

macro_rules! validate_kernel {
    ($test_name:ident, $kernel_id:expr, $sim_kernel:expr, $params:expr, $n:expr) => {
        #[test]
        fn $test_name() {
            let n: usize = $n;
            let kernel_id: KernelId = $kernel_id;
            let params: KernelParams = $params;
            let sim_kernel: Box<dyn SimKernel> = Box::new($sim_kernel);

            let ref_u = kernel_unitary(sim_kernel.as_ref(), n as u8);

            let program = make_kernel_program(n, kernel_id, params);
            let decomposed = decompose_to_standard(&program).unwrap_or_else(|e| {
                panic!("{:?} decomposition failed for n={}: {:?}", kernel_id, n, e)
            });
            let decomp_u = decomposed_unitary(&decomposed, n);

            assert!(
                unitaries_equal_exact(&decomp_u, &ref_u, 1e-10),
                "{:?} {}-qubit unitary mismatch (Frobenius norm exceeded tolerance)",
                kernel_id,
                n
            );
        }
    };
}

// =============================================================================
// Init (3 tests)
//
// The Init kernel is not a proper unitary transformation: it ignores its input
// and always returns the uniform superposition state H^n|0> regardless of the
// basis state fed in. As a result, kernel_unitary() returns a rank-1 matrix
// (all columns identical) that is not unitary and cannot be compared with the
// H^n gate-sequence unitary.
//
// Instead, we validate Init by confirming that the decomposed gate sequence
// (H on each wire) produces the same statevector as Init.apply_sv when both
// start from |0...0>. This matches the semantics of Init in the pipeline
// (it always follows a QPREP Zero, so input is always |0...0>).
// =============================================================================

#[test]
fn init_2q() {
    let n = 2usize;
    let program = make_kernel_program(n, KernelId::Init, default_int_params!());
    let decomposed = decompose_to_standard(&program).expect("Init decomposition failed for n=2");

    let dim = 1usize << n;
    let mut zero_state = vec![C64::ZERO; dim];
    zero_state[0] = C64::ONE;

    let decomp_sv = apply_ops_to_sv(&zero_state, &decomposed.ops, n as u8);
    let sv = Statevector::from_amplitudes(zero_state).unwrap();
    let ref_sv = Init.apply_sv(&sv).unwrap();

    // Both should produce the uniform superposition from |0...0>
    for (i, (d, r)) in decomp_sv.iter().zip(ref_sv.amplitudes().iter()).enumerate() {
        assert!(
            (d.0 - r.0).abs() < 1e-10 && (d.1 - r.1).abs() < 1e-10,
            "Init 2q: amplitude[{}] mismatch: decomp=({},{}) ref=({},{})",
            i,
            d.0,
            d.1,
            r.0,
            r.1
        );
    }
}

#[test]
fn init_3q() {
    let n = 3usize;
    let program = make_kernel_program(n, KernelId::Init, default_int_params!());
    let decomposed = decompose_to_standard(&program).expect("Init decomposition failed for n=3");

    let dim = 1usize << n;
    let mut zero_state = vec![C64::ZERO; dim];
    zero_state[0] = C64::ONE;

    let decomp_sv = apply_ops_to_sv(&zero_state, &decomposed.ops, n as u8);
    let sv = Statevector::from_amplitudes(zero_state).unwrap();
    let ref_sv = Init.apply_sv(&sv).unwrap();

    for (i, (d, r)) in decomp_sv.iter().zip(ref_sv.amplitudes().iter()).enumerate() {
        assert!(
            (d.0 - r.0).abs() < 1e-10 && (d.1 - r.1).abs() < 1e-10,
            "Init 3q: amplitude[{}] mismatch",
            i
        );
    }
}

#[test]
fn init_4q() {
    let n = 4usize;
    let program = make_kernel_program(n, KernelId::Init, default_int_params!());
    let decomposed = decompose_to_standard(&program).expect("Init decomposition failed for n=4");

    let dim = 1usize << n;
    let mut zero_state = vec![C64::ZERO; dim];
    zero_state[0] = C64::ONE;

    let decomp_sv = apply_ops_to_sv(&zero_state, &decomposed.ops, n as u8);
    let sv = Statevector::from_amplitudes(zero_state).unwrap();
    let ref_sv = Init.apply_sv(&sv).unwrap();

    for (i, (d, r)) in decomp_sv.iter().zip(ref_sv.amplitudes().iter()).enumerate() {
        assert!(
            (d.0 - r.0).abs() < 1e-10 && (d.1 - r.1).abs() < 1e-10,
            "Init 4q: amplitude[{}] mismatch",
            i
        );
    }
}

// =============================================================================
// Entangle (3 tests)
// =============================================================================

validate_kernel!(entangle_2q, KernelId::Entangle, Entangle, default_int_params!(), 2);
validate_kernel!(entangle_3q, KernelId::Entangle, Entangle, default_int_params!(), 3);
validate_kernel!(entangle_4q, KernelId::Entangle, Entangle, default_int_params!(), 4);

// =============================================================================
// Fourier (3 tests)
// =============================================================================

validate_kernel!(fourier_2q, KernelId::Fourier, Fourier, default_int_params!(), 2);
validate_kernel!(fourier_3q, KernelId::Fourier, Fourier, default_int_params!(), 3);
validate_kernel!(fourier_4q, KernelId::Fourier, Fourier, default_int_params!(), 4);

// =============================================================================
// FourierInv (3 tests)
// =============================================================================

validate_kernel!(fourier_inv_2q, KernelId::FourierInv, FourierInv, default_int_params!(), 2);
validate_kernel!(fourier_inv_3q, KernelId::FourierInv, FourierInv, default_int_params!(), 3);
validate_kernel!(fourier_inv_4q, KernelId::FourierInv, FourierInv, default_int_params!(), 4);

// =============================================================================
// Diffuse (3 tests)
// =============================================================================

validate_kernel!(diffuse_2q, KernelId::Diffuse, Diffuse, default_int_params!(), 2);
validate_kernel!(diffuse_3q, KernelId::Diffuse, Diffuse, default_int_params!(), 3);

// n=4 Diffuse decomposes its MCZ with a shared ancilla wire.
#[test]
fn diffuse_4q() {
    let n = 4usize;
    let sim_kernel: Box<dyn SimKernel> = Box::new(Diffuse);
    let ref_u = kernel_unitary(sim_kernel.as_ref(), n as u8);
    let program = make_kernel_program(n, KernelId::Diffuse, default_int_params!());
    let decomposed = decompose_to_standard(&program).expect("Diffuse decomposition failed for n=4");
    let decomp_u = decomposed_unitary(&decomposed, n);
    assert!(unitaries_equal_exact(&decomp_u, &ref_u, 1e-8), "Diffuse 4-qubit unitary mismatch");
}

// =============================================================================
// GroverIter target=0 (3 tests)
// =============================================================================

validate_kernel!(
    grover_2q,
    KernelId::GroverIter,
    GroverIter::single(0),
    KernelParams::Int { param0: 0, param1: 0, param2: None, cmem_data: vec![] },
    2
);
validate_kernel!(
    grover_3q,
    KernelId::GroverIter,
    GroverIter::single(0),
    KernelParams::Int { param0: 0, param1: 0, param2: None, cmem_data: vec![] },
    3
);

// Multi-target mode: param1 is the CMEM address of the target list, and the
// VM passes it as [count, t0, t1, ...]. The count is not a target.
validate_kernel!(
    grover_multi_target_3q,
    KernelId::GroverIter,
    GroverIter::multi(vec![5, 6]),
    KernelParams::Int { param0: 0, param1: 100, param2: None, cmem_data: vec![2, 5, 6] },
    3
);
// Only the first `count` entries are targets.
validate_kernel!(
    grover_multi_target_count_limits_targets_3q,
    KernelId::GroverIter,
    GroverIter::multi(vec![7]),
    KernelParams::Int { param0: 0, param1: 100, param2: None, cmem_data: vec![1, 7, 3] },
    3
);

// A target listed twice is marked once, as the simulator's target set has
// it: two oracles for it would unmark it.
validate_kernel!(
    grover_duplicate_targets_are_marked_once_3q,
    KernelId::GroverIter,
    GroverIter::multi(vec![5, 3, 5]),
    KernelParams::Int { param0: 0, param1: 100, param2: None, cmem_data: vec![3, 5, 3, 5] },
    3
);

// n=4 GroverIter uses the ancilla-assisted MCZ in both oracle and diffusion.
#[test]
fn grover_4q() {
    let n = 4usize;
    let sim_kernel: Box<dyn SimKernel> = Box::new(GroverIter::single(0));
    let ref_u = kernel_unitary(sim_kernel.as_ref(), n as u8);
    let program = make_kernel_program(
        n,
        KernelId::GroverIter,
        KernelParams::Int { param0: 0, param1: 0, param2: None, cmem_data: vec![] },
    );
    let decomposed =
        decompose_to_standard(&program).expect("GroverIter decomposition failed for n=4");
    let decomp_u = decomposed_unitary(&decomposed, n);
    assert!(unitaries_equal_exact(&decomp_u, &ref_u, 1e-8), "GroverIter 4-qubit unitary mismatch");
}

// =============================================================================
// Rotate theta=1.0 (3 tests)
// =============================================================================

validate_kernel!(
    rotate_2q,
    KernelId::Rotate,
    Rotate { theta: 1.0 },
    KernelParams::Float { param0: 1.0, param1: 0.0 },
    2
);
validate_kernel!(
    rotate_3q,
    KernelId::Rotate,
    Rotate { theta: 1.0 },
    KernelParams::Float { param0: 1.0, param1: 0.0 },
    3
);
validate_kernel!(
    rotate_4q,
    KernelId::Rotate,
    Rotate { theta: 1.0 },
    KernelParams::Float { param0: 1.0, param1: 0.0 },
    4
);

// =============================================================================
// PhaseShift amplitude=C64(1.0, 0.0) (3 tests)
// =============================================================================

validate_kernel!(
    phase_shift_2q,
    KernelId::PhaseShift,
    PhaseShift { amplitude: C64(1.0, 0.0) },
    KernelParams::Complex { param0: C64(1.0, 0.0), param1: C64::ZERO },
    2
);
validate_kernel!(
    phase_shift_3q,
    KernelId::PhaseShift,
    PhaseShift { amplitude: C64(1.0, 0.0) },
    KernelParams::Complex { param0: C64(1.0, 0.0), param1: C64::ZERO },
    3
);
validate_kernel!(
    phase_shift_4q,
    KernelId::PhaseShift,
    PhaseShift { amplitude: C64(1.0, 0.0) },
    KernelParams::Complex { param0: C64(1.0, 0.0), param1: C64::ZERO },
    4
);

// =============================================================================
// ControlledU (ctrl=0, sub=Rotate, theta=1.0) (3 tests)
//
// Note: ControlledU requires >= 2 qubits (1 control + >= 1 target).
// The decomposer only supports Rotate and PhaseShift as sub-kernels.
// =============================================================================

validate_kernel!(
    controlled_u_2q,
    KernelId::ControlledU,
    ControlledU {
        control_qubit: 0,
        sub_kernel_id: KernelId::Rotate,
        power: 0,
        param_re: 1.0,
        param_im: 0.0,
        target_qubits: 0,
        sub_kernel_override: None,
    },
    make_controlled_u_params(0, KernelId::Rotate, 0, 0, 1.0),
    2
);
validate_kernel!(
    controlled_u_3q,
    KernelId::ControlledU,
    ControlledU {
        control_qubit: 0,
        sub_kernel_id: KernelId::Rotate,
        power: 0,
        param_re: 1.0,
        param_im: 0.0,
        target_qubits: 0,
        sub_kernel_override: None,
    },
    make_controlled_u_params(0, KernelId::Rotate, 0, 0, 1.0),
    3
);
validate_kernel!(
    controlled_u_4q,
    KernelId::ControlledU,
    ControlledU {
        control_qubit: 0,
        sub_kernel_id: KernelId::Rotate,
        power: 0,
        param_re: 1.0,
        param_im: 0.0,
        target_qubits: 0,
        sub_kernel_override: None,
    },
    make_controlled_u_params(0, KernelId::Rotate, 0, 0, 1.0),
    4
);

// =============================================================================
// DiagonalUnitary (phases 0..dim scaled) (3 tests)
// =============================================================================

#[test]
fn diagonal_2q() {
    let n = 2usize;
    let sim_kernel = make_diagonal_sim(n);
    let params = make_diagonal_params(n);
    let ref_u = kernel_unitary(&sim_kernel, n as u8);
    let program = make_kernel_program(n, KernelId::DiagonalUnitary, params);
    let decomposed = decompose_to_standard(&program)
        .unwrap_or_else(|e| panic!("DiagonalUnitary decomposition failed for n={}: {:?}", n, e));
    let decomp_u = decomposed_unitary(&decomposed, n);
    assert!(
        unitaries_equal_exact(&decomp_u, &ref_u, 1e-10),
        "DiagonalUnitary {}-qubit unitary mismatch",
        n
    );
}

#[test]
fn diagonal_3q() {
    let n = 3usize;
    let sim_kernel = make_diagonal_sim(n);
    let params = make_diagonal_params(n);
    let ref_u = kernel_unitary(&sim_kernel, n as u8);
    let program = make_kernel_program(n, KernelId::DiagonalUnitary, params);
    let decomposed = decompose_to_standard(&program)
        .unwrap_or_else(|e| panic!("DiagonalUnitary decomposition failed for n={}: {:?}", n, e));
    let decomp_u = decomposed_unitary(&decomposed, n);
    assert!(
        unitaries_equal_exact(&decomp_u, &ref_u, 1e-10),
        "DiagonalUnitary {}-qubit unitary mismatch",
        n
    );
}

#[test]
fn diagonal_4q() {
    let n = 4usize;
    let sim_kernel = make_diagonal_sim(n);
    let params = make_diagonal_params(n);
    let ref_u = kernel_unitary(&sim_kernel, n as u8);
    let program = make_kernel_program(n, KernelId::DiagonalUnitary, params);
    let decomposed = decompose_to_standard(&program)
        .unwrap_or_else(|e| panic!("DiagonalUnitary decomposition failed for n={}: {:?}", n, e));
    let decomp_u = decomposed_unitary(&decomposed, n);
    assert!(
        unitaries_equal_exact(&decomp_u, &ref_u, 1e-10),
        "DiagonalUnitary {}-qubit unitary mismatch",
        n
    );
}

// =============================================================================
// Permutation (cyclic shift +1 mod dim) (3 tests)
// =============================================================================

#[test]
fn permutation_2q() {
    let n = 2usize;
    let sim_kernel = make_permutation_sim(n);
    let params = make_permutation_params(n);
    let ref_u = kernel_unitary(&sim_kernel, n as u8);
    let program = make_kernel_program(n, KernelId::Permutation, params);
    let decomposed = decompose_to_standard(&program)
        .unwrap_or_else(|e| panic!("Permutation decomposition failed for n={}: {:?}", n, e));
    let decomp_u = decomposed_unitary(&decomposed, n);
    assert!(
        unitaries_equal_exact(&decomp_u, &ref_u, 1e-10),
        "Permutation {}-qubit unitary mismatch",
        n
    );
}

#[test]
fn permutation_3q() {
    let n = 3usize;
    let sim_kernel = make_permutation_sim(n);
    let params = make_permutation_params(n);
    let ref_u = kernel_unitary(&sim_kernel, n as u8);
    let program = make_kernel_program(n, KernelId::Permutation, params);
    let decomposed = decompose_to_standard(&program)
        .unwrap_or_else(|e| panic!("Permutation decomposition failed for n={}: {:?}", n, e));
    let decomp_u = decomposed_unitary(&decomposed, n);
    assert!(
        unitaries_equal_exact(&decomp_u, &ref_u, 1e-10),
        "Permutation {}-qubit unitary mismatch",
        n
    );
}

// n=4 permutation uses 3-control Toffolis built with a shared ancilla wire.
#[test]
fn permutation_4q() {
    let n = 4usize;
    let sim_kernel = make_permutation_sim(n);
    let params = make_permutation_params(n);
    let ref_u = kernel_unitary(&sim_kernel, n as u8);
    let program = make_kernel_program(n, KernelId::Permutation, params);
    let decomposed = decompose_to_standard(&program)
        .unwrap_or_else(|e| panic!("Permutation decomposition failed for n={}: {:?}", n, e));
    let decomp_u = decomposed_unitary(&decomposed, n);
    assert!(
        unitaries_equal_exact(&decomp_u, &ref_u, 1e-10),
        "Permutation {}-qubit unitary mismatch",
        n
    );
}

// =============================================================================
// ControlledU through the generic path: decompose the sub-kernel, then control
// every gate. The decomposition must match the simulator's ControlledU exactly;
// any global phase of the sub-kernel's gate sequence would show up here as a
// relative phase on the control qubit.
// =============================================================================

/// ControlledU params with control qubit 0 and all other qubits as targets:
/// cmem_data = [sub_kernel_id, power, re_bits, im_bits, target_qubits, extra...].
fn cu_params(sub: KernelId, power: i64, re: f64, im: f64, extra: &[i64]) -> KernelParams {
    let mut cmem_data =
        vec![u8::from(sub) as i64, power, re.to_bits() as i64, im.to_bits() as i64, 0];
    cmem_data.extend_from_slice(extra);
    KernelParams::Int { param0: 0, param1: 0, param2: None, cmem_data }
}

fn cu_sim(
    sub: KernelId,
    power: u32,
    re: f64,
    im: f64,
    sub_kernel_override: Option<Box<dyn SimKernel>>,
) -> ControlledU {
    ControlledU {
        control_qubit: 0,
        sub_kernel_id: sub,
        power,
        param_re: re,
        param_im: im,
        target_qubits: 0,
        sub_kernel_override,
    }
}

fn assert_controlled_matches(n: usize, params: KernelParams, sim: ControlledU) {
    let ref_u = kernel_unitary(&sim, n as u8);
    let program = make_kernel_program(n, KernelId::ControlledU, params);
    let decomposed = decompose_to_standard(&program)
        .unwrap_or_else(|e| panic!("ControlledU decomposition failed for n={}: {:?}", n, e));
    let decomp_u = decomposed_unitary(&decomposed, n);
    assert!(
        unitaries_equal_exact(&decomp_u, &ref_u, 1e-10),
        "ControlledU({:?}) {}-qubit unitary mismatch",
        sim.sub_kernel_id,
        n
    );
}

#[test]
fn controlled_diffuse_3q() {
    assert_controlled_matches(
        3,
        cu_params(KernelId::Diffuse, 0, 0.0, 0.0, &[]),
        cu_sim(KernelId::Diffuse, 0, 0.0, 0.0, None),
    );
}

#[test]
fn controlled_diffuse_4q() {
    assert_controlled_matches(
        4,
        cu_params(KernelId::Diffuse, 0, 0.0, 0.0, &[]),
        cu_sim(KernelId::Diffuse, 0, 0.0, 0.0, None),
    );
}

#[test]
fn controlled_grover_3q() {
    // The simulator reads the Grover target from param_re.
    assert_controlled_matches(
        3,
        cu_params(KernelId::GroverIter, 0, 1.0, 0.0, &[]),
        cu_sim(KernelId::GroverIter, 0, 1.0, 0.0, None),
    );
}

#[test]
fn controlled_fourier_3q() {
    assert_controlled_matches(
        3,
        cu_params(KernelId::Fourier, 0, 0.0, 0.0, &[]),
        cu_sim(KernelId::Fourier, 0, 0.0, 0.0, None),
    );
}

#[test]
fn controlled_fourier_inv_3q() {
    assert_controlled_matches(
        3,
        cu_params(KernelId::FourierInv, 0, 0.0, 0.0, &[]),
        cu_sim(KernelId::FourierInv, 0, 0.0, 0.0, None),
    );
}

#[test]
fn controlled_entangle_3q() {
    assert_controlled_matches(
        3,
        cu_params(KernelId::Entangle, 0, 0.0, 0.0, &[]),
        cu_sim(KernelId::Entangle, 0, 0.0, 0.0, None),
    );
}

#[test]
fn controlled_permutation_3q() {
    let table = vec![1usize, 2, 3, 0];
    let extra: Vec<i64> = table.iter().map(|&v| v as i64).collect();
    assert_controlled_matches(
        3,
        cu_params(KernelId::Permutation, 0, 0.0, 0.0, &extra),
        cu_sim(
            KernelId::Permutation,
            0,
            0.0,
            0.0,
            Some(Box::new(Permutation::new(table).unwrap())),
        ),
    );
}

#[test]
fn controlled_phase_shift_complex_param_3q() {
    // theta = |z| = 0.5 for z = 0.3 + 0.4i: the imaginary part counts.
    assert_controlled_matches(
        3,
        cu_params(KernelId::PhaseShift, 0, 0.3, 0.4, &[]),
        cu_sim(KernelId::PhaseShift, 0, 0.3, 0.4, None),
    );
}

// n=5 Diffuse and GroverIter build their MCZ with the clean-ancilla MCX.
validate_kernel!(diffuse_5q, KernelId::Diffuse, Diffuse, default_int_params!(), 5);
validate_kernel!(
    grover_5q,
    KernelId::GroverIter,
    GroverIter::single(0),
    KernelParams::Int { param0: 0, param1: 0, param2: None, cmem_data: vec![] },
    5
);

// ControlledU over a 4-target Diffuse/GroverIter needs the shared ancilla
// (it used to panic: none was allocated for ControlledU sub-kernels).
#[test]
fn controlled_diffuse_5q() {
    assert_controlled_matches(
        5,
        cu_params(KernelId::Diffuse, 0, 0.0, 0.0, &[]),
        cu_sim(KernelId::Diffuse, 0, 0.0, 0.0, None),
    );
}

#[test]
fn controlled_grover_5q() {
    assert_controlled_matches(
        5,
        cu_params(KernelId::GroverIter, 0, 6.0, 0.0, &[]),
        cu_sim(KernelId::GroverIter, 0, 6.0, 0.0, None),
    );
}

/// A kernel on part of a wider program borrows a wire it does not act on
/// as a dirty ancilla for its multi-controlled gates with 4 or more controls
/// (here the MCZ of Diffuse and GroverIter on 5 wires, and of a Diffuse on
/// the 5 targets of a ControlledU), so the program needs no extra qubit. The
/// borrowed wire may be in any state, so the gates must be exactly kernel x
/// identity on all n + 1 wires, which is checked column by column. The idle
/// wire is the first or the last; the control of the ControlledU is never
/// borrowed.
#[test]
fn kernels_borrow_an_idle_wire_as_a_dirty_ancilla() {
    let none = || KernelParams::Int { param0: 0, param1: 0, param2: None, cmem_data: vec![] };
    let cases: Vec<(usize, KernelId, KernelParams, Box<dyn SimKernel>)> = vec![
        (5, KernelId::Diffuse, none(), Box::new(Diffuse)),
        (5, KernelId::GroverIter, none(), Box::new(GroverIter::single(0))),
        (
            6,
            KernelId::ControlledU,
            cu_params(KernelId::Diffuse, 0, 0.0, 0.0, &[]),
            Box::new(cu_sim(KernelId::Diffuse, 0, 0.0, 0.0, None)),
        ),
    ];
    for (n, kernel, params, sim) in cases {
        let k = kernel_unitary(sim.as_ref(), n as u8);
        let dim = 1usize << n;
        for idle in [0, n] {
            let wires: Vec<QWire> =
                (0..=n as u32).filter(|&w| w != idle as u32).map(QWire).collect();
            let mut mp = MicroProgram::new(n as u32 + 1);
            mp.push(Op::Kernel(ApplyKernel { wires, kernel, params: params.clone() }));
            let out = decompose_to_standard(&mp).unwrap();
            assert_eq!(out.num_wires, n as u32 + 1, "{:?} grew the program", kernel);
            // Basis index of (kernel index r, idle bit a): the idle wire is
            // the MSB (wire 0) or the LSB (wire n).
            let at = |r: usize, a: usize| if idle == 0 { a << n | r } else { r << 1 | a };
            for c in 0..dim {
                for b in 0..2 {
                    let mut amps = vec![C64::ZERO; 2 * dim];
                    amps[at(c, b)] = C64::ONE;
                    let got = apply_ops_to_sv(&amps, &out.ops, n as u8 + 1);
                    for r in 0..dim {
                        for a in 0..2 {
                            let want = if a == b { k[r * dim + c] } else { C64::ZERO };
                            assert!(
                                (got[at(r, a)] - want).norm() < 1e-10,
                                "{:?}, idle wire {}: column ({}, {}), row ({}, {})",
                                kernel,
                                idle,
                                c,
                                b,
                                r,
                                a
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn controlled_permutation_5q() {
    let table: Vec<usize> = (0..16).map(|k| (k + 3) % 16).collect();
    let extra: Vec<i64> = table.iter().map(|&v| v as i64).collect();
    assert_controlled_matches(
        5,
        cu_params(KernelId::Permutation, 0, 0.0, 0.0, &extra),
        cu_sim(
            KernelId::Permutation,
            0,
            0.0,
            0.0,
            Some(Box::new(Permutation::new(table).unwrap())),
        ),
    );
}

// =============================================================================
// ControlledU powers: U^(2^power) is folded (Fourier, Diffuse, Entangle,
// Permutation) or repeated (GroverIter) and must match the simulator, which
// applies the sub-kernel 2^power times.
// =============================================================================

#[test]
fn controlled_fourier_powers() {
    // (5, 1): the x -> -x permutation on 4 targets, built without an ancilla.
    for (n, power) in [(3usize, 1u32), (3, 2), (3, 3), (4, 1), (5, 1)] {
        for kernel in [KernelId::Fourier, KernelId::FourierInv] {
            assert_controlled_matches(
                n,
                cu_params(kernel, power as i64, 0.0, 0.0, &[]),
                cu_sim(kernel, power, 0.0, 0.0, None),
            );
        }
    }
}

#[test]
fn controlled_involution_powers() {
    for power in [1u32, 3] {
        assert_controlled_matches(
            3,
            cu_params(KernelId::Diffuse, power as i64, 0.0, 0.0, &[]),
            cu_sim(KernelId::Diffuse, power, 0.0, 0.0, None),
        );
        assert_controlled_matches(
            3,
            cu_params(KernelId::Entangle, power as i64, 0.0, 0.0, &[]),
            cu_sim(KernelId::Entangle, power, 0.0, 0.0, None),
        );
    }
}

#[test]
fn controlled_permutation_power() {
    let table = vec![1usize, 2, 0, 5, 6, 7, 3, 4]; // a 3-cycle and a 5-cycle
    let extra: Vec<i64> = table.iter().map(|&v| v as i64).collect();
    for power in [1u32, 2, 3] {
        assert_controlled_matches(
            4,
            cu_params(KernelId::Permutation, power as i64, 0.0, 0.0, &extra),
            cu_sim(
                KernelId::Permutation,
                power,
                0.0,
                0.0,
                Some(Box::new(Permutation::new(table.clone()).unwrap())),
            ),
        );
    }
}

#[test]
fn controlled_grover_power() {
    assert_controlled_matches(
        3,
        cu_params(KernelId::GroverIter, 2, 1.0, 0.0, &[]),
        cu_sim(KernelId::GroverIter, 2, 1.0, 0.0, None),
    );
}

#[test]
fn controlled_power_limits() {
    let decompose = |kernel: KernelId, power: i64| {
        let program =
            make_kernel_program(3, KernelId::ControlledU, cu_params(kernel, power, 1.0, 0.0, &[]));
        decompose_to_standard(&program)
    };
    // Folded: the circuit does not grow with 2^power.
    let folded = decompose(KernelId::Fourier, 63).expect("Fourier^(2^63) is the identity");
    assert!(folded.ops.is_empty());
    // 2^64 does not fit; negative powers come from bad CMEM data.
    assert!(decompose(KernelId::Fourier, 64).is_err());
    assert!(decompose(KernelId::Fourier, -1).is_err());
    // GroverIter is repeated, so a huge power is refused rather than built.
    assert!(decompose(KernelId::GroverIter, 40).is_err());
}

#[test]
fn controlled_power_fold_equals_repetition() {
    // Folding must give what repeating the power-0 circuit 2^power times
    // gives.
    let table: Vec<i64> = vec![1, 2, 0, 5, 6, 7, 3, 4];
    let cases: Vec<(KernelId, Vec<i64>)> = vec![
        (KernelId::Entangle, vec![]),
        (KernelId::Diffuse, vec![]),
        (KernelId::Fourier, vec![]),
        (KernelId::FourierInv, vec![]),
        (KernelId::Permutation, table),
    ];
    let n = 4;
    for (kernel, extra) in cases {
        let once = decompose_to_standard(&make_kernel_program(
            n,
            KernelId::ControlledU,
            cu_params(kernel, 0, 0.0, 0.0, &extra),
        ))
        .unwrap();
        for power in 1..=2u32 {
            let folded = decompose_to_standard(&make_kernel_program(
                n,
                KernelId::ControlledU,
                cu_params(kernel, power as i64, 0.0, 0.0, &extra),
            ))
            .unwrap();
            let mut repeated = once.clone();
            repeated.ops = std::iter::repeat_n(once.ops.clone(), 1 << power).flatten().collect();
            assert!(
                unitaries_equal_exact(
                    &decomposed_unitary(&folded, n),
                    &decomposed_unitary(&repeated, n),
                    1e-9
                ),
                "{:?}^(2^{}) folded differs from repetition",
                kernel,
                power
            );
        }
    }
}

#[test]
fn controlled_init_is_an_error() {
    // INIT resets its input before the Hadamards: it is not unitary, so
    // there is no controlled version (the simulator refuses it too).
    let program =
        make_kernel_program(3, KernelId::ControlledU, cu_params(KernelId::Init, 0, 0.0, 0.0, &[]));
    assert!(decompose_to_standard(&program).is_err());
    let sv = Statevector::from_amplitudes(vec![C64::ONE; 8]).unwrap();
    assert!(cu_sim(KernelId::Init, 0, 0.0, 0.0, None).apply_sv(&sv).is_err());
}

// =============================================================================
// Parameter forms: micro decodes with the simulator's KernelSpec decoder, so
// it accepts the float and complex encodings and refuses what the simulator
// refuses.
// =============================================================================

fn assert_kernel_matches(n: usize, kernel: KernelId, params: KernelParams, sim: &dyn SimKernel) {
    let program = make_kernel_program(n, kernel, params);
    let decomposed = decompose_to_standard(&program)
        .unwrap_or_else(|e| panic!("{:?} decomposition failed for n={}: {:?}", kernel, n, e));
    assert!(
        unitaries_equal_exact(
            &decomposed_unitary(&decomposed, n),
            &kernel_unitary(sim, n as u8),
            1e-10
        ),
        "{:?} {}-qubit unitary mismatch",
        kernel,
        n
    );
}

#[test]
fn rotate_and_phase_shift_take_float_and_complex_params() {
    // micro used to accept Rotate only as Float and PhaseShift only as Complex.
    assert_kernel_matches(
        3,
        KernelId::Rotate,
        KernelParams::Complex { param0: C64(0.7, 0.0), param1: C64::ZERO },
        &Rotate { theta: 0.7 },
    );
    assert_kernel_matches(
        3,
        KernelId::PhaseShift,
        KernelParams::Float { param0: 0.4, param1: 0.0 },
        &PhaseShift { amplitude: C64(0.4, 0.0) },
    );
}

#[test]
fn controlled_u_float_and_complex_forms() {
    // QKERNELF: control param0, Rotate(param1) on the other qubits.
    assert_controlled_matches(
        3,
        KernelParams::Float { param0: 0.0, param1: 1.25 },
        cu_sim(KernelId::Rotate, 0, 1.25, 0.0, None),
    );
    // QKERNELZ: control z0.re, sub-kernel z0.im, sub-kernel parameter z1.
    assert_controlled_matches(
        3,
        KernelParams::Complex {
            param0: C64(0.0, u8::from(KernelId::PhaseShift) as f64),
            param1: C64(0.6, 0.8),
        },
        cu_sim(KernelId::PhaseShift, 0, 0.6, 0.8, None),
    );
}

#[test]
fn controlled_diagonal_with_power() {
    // micro used to refuse a controlled DiagonalUnitary.
    let diagonal: Vec<C64> = (0..4).map(|k| C64::exp_i(0.3 + 0.9 * k as f64)).collect();
    let extra: Vec<i64> =
        diagonal.iter().flat_map(|d| [d.0.to_bits() as i64, d.1.to_bits() as i64]).collect();
    for power in 0..=3u32 {
        assert_controlled_matches(
            3,
            cu_params(KernelId::DiagonalUnitary, power as i64, 0.0, 0.0, &extra),
            cu_sim(
                KernelId::DiagonalUnitary,
                power,
                0.0,
                0.0,
                Some(Box::new(DiagonalUnitary { first: 0, diagonal: diagonal.clone() })),
            ),
        );
    }
}

#[test]
fn invalid_params_are_refused_like_the_simulator() {
    // A diagonal entry of modulus 2 is not unitary; micro used to synthesise
    // its phase.
    let two = C64(2.0, 0.0);
    let mut cmem_data = vec![two.0.to_bits() as i64, two.1.to_bits() as i64];
    cmem_data.extend((0..3).flat_map(|_| [1.0f64.to_bits() as i64, 0.0f64.to_bits() as i64]));
    let program = make_kernel_program(
        2,
        KernelId::DiagonalUnitary,
        KernelParams::Int { param0: 0, param1: 4, param2: None, cmem_data },
    );
    assert!(decompose_to_standard(&program).is_err());

    // Control qubit 256 used to wrap to qubit 0.
    let KernelParams::Int { cmem_data, .. } = cu_params(KernelId::Rotate, 0, 1.0, 0.0, &[]) else {
        unreachable!()
    };
    let program = make_kernel_program(
        3,
        KernelId::ControlledU,
        KernelParams::Int { param0: 256, param1: 0, param2: None, cmem_data },
    );
    assert!(decompose_to_standard(&program).is_err());
}

// =============================================================================
// diag and perm with a range
// =============================================================================

/// A diagonal or a permutation on the k wires from `first` of a 6-wire
/// register decomposes to the gates of that range: the reference kernel on
/// the range. A permutation on wires 1 to 5 borrows wire 0, idle, for its
/// 4-control gates.
#[test]
fn ranged_tables_decompose_on_their_wires() {
    let n = 6usize;
    for (first, k) in [(1u8, 5u32), (2, 4), (0, 2), (2, 3), (5, 1)] {
        let size = 1usize << k;
        let table: Vec<usize> = (0..size).map(|j| (5 * j + 3) % size).collect();
        let params = KernelParams::Int {
            param0: 0,
            param1: size as i64,
            param2: Some(i64::from(first)),
            cmem_data: table.iter().map(|&v| v as i64).collect(),
        };
        let program = make_kernel_program(n, KernelId::Permutation, params);
        let decomposed = decompose_to_standard(&program)
            .unwrap_or_else(|e| panic!("perm on {k} wires from {first}: {e:?}"));
        if (first, k) == (1, 5) {
            let touches_0 = decomposed.ops.iter().any(|op| match op {
                Op::Gate1q(g) => g.wire == QWire(0),
                Op::Gate2q(g) => g.wire_a == QWire(0) || g.wire_b == QWire(0),
                _ => false,
            });
            assert!(touches_0, "the idle wire 0 is borrowed");
        }
        let reference = Permutation::on_range(first, table).unwrap();
        assert!(
            unitaries_equal_exact(
                &decomposed_unitary(&decomposed, n),
                &kernel_unitary(&reference, n as u8),
                1e-10
            ),
            "perm on {k} wires from {first}"
        );

        let diagonal: Vec<C64> =
            (0..size).map(|j| C64::exp_i(0.3 + 1.7 * (j * j) as f64 / size as f64)).collect();
        let params = KernelParams::Int {
            param0: 0,
            param1: size as i64,
            param2: Some(i64::from(first)),
            cmem_data: diagonal
                .iter()
                .flat_map(|z| [z.0.to_bits() as i64, z.1.to_bits() as i64])
                .collect(),
        };
        let program = make_kernel_program(n, KernelId::DiagonalUnitary, params);
        let decomposed = decompose_to_standard(&program)
            .unwrap_or_else(|e| panic!("diag on {k} wires from {first}: {e:?}"));
        let reference = DiagonalUnitary::on_range(first, diagonal).unwrap();
        assert!(
            unitaries_equal_exact(
                &decomposed_unitary(&decomposed, n),
                &kernel_unitary(&reference, n as u8),
                1e-10
            ),
            "diag on {k} wires from {first}"
        );
    }
}
