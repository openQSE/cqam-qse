//! The Pauli frame: corrections kept as bits, carried through Clifford
//! gates, read into measurements, and applied only where an operation
//! cannot pass them.

use cqam_core::error::CqamError;
use cqam_core::parser::parse_program;
use cqam_core::quantum_backend::QuantumBackend;
use cqam_core::register::HybridValue;
use cqam_sim::backend::SimulationBackend;
use cqam_vm::context::ExecutionContext;
use cqam_vm::fork::ForkManager;

/// Run `body` on `n` qubits after the constants r10 = 0 .. r13 = 3, on a
/// simulator seeded with `seed`.
fn run_seeded(n: u8, body: &str, seed: u64) -> Result<ExecutionContext, CqamError> {
    let source =
        format!("#! qubits {n}\nildi r10, 0\nildi r11, 1\nildi r12, 2\nildi r13, 3\n{body}halt\n");
    let parsed = parse_program(&source).expect("parse");
    let mut ctx = ExecutionContext::new(parsed.instructions);
    ctx.config.default_qubits = n;
    let mut backend = SimulationBackend::new();
    backend.set_rng_seed(seed);
    cqam_vm::step::run(&mut ctx, &mut ForkManager::new(), &mut backend)?;
    Ok(ctx)
}

fn run(n: u8, body: &str) -> ExecutionContext {
    run_seeded(n, body, 3).expect("run")
}

fn r(ctx: &ExecutionContext, reg: u8) -> i64 {
    ctx.iregs.get(reg).unwrap()
}

/// The distribution H0 holds.
fn dist(ctx: &ExecutionContext) -> Vec<(u64, f64)> {
    match ctx.hregs.get(0).unwrap() {
        HybridValue::Dist(pairs) => pairs.clone(),
        other => panic!("not a distribution: {other:?}"),
    }
}

fn assert_same_dist(a: &[(u64, f64)], b: &[(u64, f64)]) {
    let significant = |d: &[(u64, f64)]| -> Vec<(u64, f64)> {
        d.iter().copied().filter(|&(_, p)| p > 1e-12).collect()
    };
    let (a, b) = (significant(a), significant(b));
    assert_eq!(a.len(), b.len(), "{a:?} vs {b:?}");
    for ((ka, pa), (kb, pb)) in a.iter().zip(&b) {
        assert_eq!(ka, kb, "{a:?} vs {b:?}");
        assert!((pa - pb).abs() < 1e-12, "{a:?} vs {b:?}");
    }
}

/// An X kept in the frame reads as applied: the measurement flips, the
/// state does not.
#[test]
fn a_correction_reads_as_applied() {
    let ctx = run(
        2,
        "qprep q0, zero\nqframe q0, r11, r10\nqinfo r1, q0, xframe, r10\n\
         qinfo r2, q0, values, r10\nqmeas r0, q0, r10\n",
    );
    assert_eq!((r(&ctx, 0), r(&ctx, 1), r(&ctx, 2)), (1, 1, 0));
    let f = ctx.structures.frame_stats;
    assert_eq!((f.corrections, f.outcomes, f.flushes), (1, 1, 0));
}

/// Clifford gates carry the frame: H exchanges X and Z, a CNOT copies X
/// from control to target, a CZ turns X on one qubit into Z on the other.
#[test]
fn clifford_gates_carry_the_frame() {
    let frame_after = |body: &str| {
        let query = "qinfo r1, q0, xframe, r10\nqinfo r2, q0, zframe, r10\n";
        let ctx = run(3, &format!("qprep q0, zero\nqframe q0, r11, r10\n{body}{query}"));
        (r(&ctx, 1), r(&ctx, 2))
    };
    assert_eq!(frame_after(""), (0b001, 0));
    assert_eq!(frame_after("qhadm q0, q0, r11\n"), (0, 0b001));
    assert_eq!(frame_after("qcnot q0, q0, r10, r11\n"), (0b011, 0));
    assert_eq!(frame_after("qcz q0, q0, r10, r12\n"), (0b001, 0b100));
    assert_eq!(frame_after("qswap q0, q0, r10, r12\n"), (0b100, 0));
    assert_eq!(frame_after("qkernel entg, q0, q0, r10, r10\n"), (0b011, 0));
    // X and Z gates commute with the frame up to a phase.
    assert_eq!(frame_after("ildi r5, 7\nqflip q0, q0, r5\nqphase q0, q0, r5\n"), (0b001, 0));
    // A CNOT through the frame: X on qubit 0 then CNOT is |11>.
    let ctx =
        run(2, "qprep q0, zero\nqframe q0, r11, r10\nqcnot q0, q0, r10, r11\nqobserve h0, q0\n");
    assert_same_dist(&dist(&ctx), &[(0b11, 1.0)]);
}

/// Every observation mode reads through the frame's X.
#[test]
fn observations_are_relabelled() {
    // X on qubit 1 of |00>: the state |01>, index 1.
    let prep = "qprep q0, zero\nqframe q0, r12, r10\n";
    assert_same_dist(&dist(&run(2, &format!("{prep}qobserve h0, q0\n"))), &[(1, 1.0)]);
    let sample = run(2, &format!("{prep}qobserve h0, q0, sample, r10, r10\n"));
    assert_eq!(sample.hregs.get(0).unwrap(), &HybridValue::Int(1));
    assert!(!sample.psw.zf);
    let prob = run(2, &format!("{prep}qobserve h0, q0, prob, r11, r10\n"));
    assert_eq!(prob.hregs.get(0).unwrap(), &HybridValue::Float(1.0));
    // Z alone is a phase: nothing to relabel.
    let z = run(2, "qprep q0, zero\nqframe q0, r10, r13\nqobserve h0, q0\n");
    assert_same_dist(&dist(&z), &[(0, 1.0)]);
}

/// A parity measurement reads the X on an odd number of its qubits.
#[test]
fn a_parity_reads_through_the_frame() {
    let ctx = run(2, "qprep q0, bell\nqframe q0, r11, r10\nqmeasp r0, q0, r13\n");
    assert_eq!(r(&ctx, 0), 1);
    let ctx = run(2, "qprep q0, bell\nqframe q0, r13, r10\nqmeasp r0, q0, r13\n");
    assert_eq!(r(&ctx, 0), 0);
}

/// Measuring drops the Z on the measured qubit; a reset drops both.
#[test]
fn measurement_and_reset_drop_frame_bits() {
    let query = "qinfo r1, q0, xframe, r10\nqinfo r2, q0, zframe, r10\n";
    let measured =
        run(2, &format!("qprep q0, zero\nqframe q0, r13, r13\nqmeas r0, q0, r10\n{query}"));
    assert_eq!((r(&measured, 1), r(&measured, 2)), (0b11, 0b10));
    let reset =
        run(2, &format!("qprep q0, zero\nqframe q0, r13, r13\nqreset q0, q0, r10\n{query}"));
    assert_eq!((r(&reset, 1), r(&reset, 2)), (0b10, 0b10));
}

/// A kernel the frame cannot pass applies it first, as gates: the result
/// is the one with the correction applied.
#[test]
fn a_non_clifford_kernel_flushes_the_frame() {
    let tail = "qkernel qfft, q0, q0, r10, r10\nqinfo r1, q0, xframe, r10\nqobserve h0, q0\n";
    let kept = run(3, &format!("qprep q0, zero\nildi r5, 5\nqframe q0, r5, r10\n{tail}"));
    let applied = run(3, &format!("qprep q0, zero\nildi r5, 5\nqflip q0, q0, r5\n{tail}"));
    assert_same_dist(&dist(&kept), &dist(&applied));
    assert_eq!(r(&kept, 1), 0);
    let f = kept.structures.frame_stats;
    // A correction the program fixed is applied without waiting.
    assert_eq!((f.flushes, f.paulis, f.waiting_flushes), (1, 2, 0));
    assert_eq!(kept.outcome_uses.quantum, 0);
    // A diagonal kernel needs only the X part applied.
    let diag = run(
        2,
        "qprep q0, uniform\nqframe q0, r11, r12\nfldi f0, 1\n\
                       qkernelf drot, q0, q0, f0, f0\nqinfo r1, q0, zframe, r10\n",
    );
    assert_eq!(r(&diag, 1), 0b10);
    assert_eq!(diag.structures.frame_stats.paulis, 1);
}

/// A rotation that anticommutes with the frame runs by -theta: no gate.
/// It waits only for a frame that depends on outcomes.
#[test]
fn a_rotation_under_the_frame_is_adapted() {
    for axis in ["x", "y", "z"] {
        for (x, z) in [(1, 0), (0, 1), (1, 1)] {
            let tail = format!("fldi f0, 1\nqrot q0, q0, r10, {axis}, f0\nqobserve h0, q0\n");
            let prep = format!("qprep q0, uniform\nildi r5, {x}\nildi r6, {z}\n");
            let kept = run(1, &format!("{prep}qframe q0, r5, r6\n{tail}"));
            let applied = run(1, &format!("{prep}qphase q0, q0, r6\nqflip q0, q0, r5\n{tail}"));
            assert_same_dist(&dist(&kept), &dist(&applied));
            let f = kept.structures.frame_stats;
            assert_eq!((f.rotations, f.flushes), (0, 0));
        }
    }
    // From an outcome, the angle waits for it.
    let waiting = "qprep q1, uniform\nqmeas r5, q1, r10\nqprep q0, zero\n\
                   qframe q0, r5, r10\nfldi f0, 1\nqrot q0, q0, r10, z, f0\n";
    let ctx = run(1, waiting);
    assert_eq!(ctx.structures.frame_stats.rotations, 1);
    assert_eq!(ctx.outcome_uses.quantum, 1);
}

/// Teleportation with its corrections in the frame instead of branches:
/// Ry(1)|0> moves from qubit 0 to qubit 2, and Ry(-1) there, a rotation
/// through the frame, gives |0> on every run.
#[test]
fn teleportation_with_a_pauli_frame() {
    let body = "qprep q0, zero\nfldi f0, 1\nqrot q0, q0, r10, y, f0\n\
                qhadm q0, q0, r12\nqcnot q0, q0, r11, r12\n\
                qcnot q0, q0, r10, r11\nqhadm q0, q0, r11\n\
                qmeas r6, q0, r10\nqmeas r7, q0, r11\n\
                ishl r6, r6, 2\nishl r7, r7, 2\nqframe q0, r7, r6\n\
                fldi f1, 0\nfsub f1, f1, f0\nqrot q0, q0, r12, y, f1\nqmeas r0, q0, r12\n";
    let mut corrected = 0;
    for seed in 0..16 {
        let ctx = run_seeded(3, body, seed).expect("run");
        assert_eq!(r(&ctx, 0), 0, "seed {seed}");
        // The final rotation, and only it, reacts to the outcomes.
        assert_eq!(ctx.structures.frame_stats.rotations, 1);
        assert_eq!(ctx.outcome_uses.quantum, 1);
        corrected += ctx.structures.frame_stats.outcomes;
    }
    // Some runs needed X on qubit 2, read into the last outcome.
    assert!(corrected > 0);
}

/// A flush of a frame that depends on outcomes waits for them, whatever
/// their values: on another run (or a QPU) its gates differ.
#[test]
fn a_flush_of_outcomes_waits_for_them() {
    let body = "qprep q1, uniform\nqmeas r5, q1, r10\nqprep q0, zero\nqframe q0, r5, r10\n\
                qkernel qfft, q0, q0, r10, r10\nqinfo r1, q0, xframe, r10\n";
    for seed in 0..4 {
        let ctx = run_seeded(2, body, seed).expect("run");
        let f = ctx.structures.frame_stats;
        assert_eq!((f.flushes, f.waiting_flushes), (1, 1));
        assert_eq!(ctx.outcome_uses.quantum, 1);
        // Applied, the frame no longer depends on the outcome.
        assert_eq!(r(&ctx, 1), 0);
        assert!(!ctx.iregs.tag(1).is_measured());
    }
}

/// The frame owes its corrections' outcomes; recording one is not a use.
#[test]
fn the_frame_carries_its_outcomes_tag() {
    let ctx = run(
        1,
        "qprep q1, uniform\nqmeas r5, q1, r10\nqprep q0, zero\nqframe q0, r5, r10\n\
         qinfo r1, q0, xframe, r10\nqinfo r2, q0, known, r10\n",
    );
    assert!(ctx.iregs.tag(1).is_measured());
    assert!(!ctx.iregs.tag(2).is_measured());
    assert_eq!(ctx.outcome_uses.quantum, 0);
}

#[test]
fn qframe_needs_qubits_of_the_register() {
    let err = run_seeded(2, "qprep q0, zero\nildi r5, 4\nqframe q0, r10, r5\n", 3).err().unwrap();
    assert!(matches!(err, CqamError::QuantumIndexOutOfRange { index: 2, limit: 2, .. }), "{err:?}");
    let err = run_seeded(2, "qframe q1, r11, r10\n", 3).err().unwrap();
    assert!(matches!(err, CqamError::UninitializedRegister { index: 1, .. }), "{err:?}");
}
