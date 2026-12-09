//! Structure tracking and `qinfo`: which qubits may be entangled, and which
//! are in a basis state the program determines, kept from the program
//! alone.

use cqam_core::error::CqamError;
use cqam_core::parser::parse_program;
use cqam_core::quantum_backend::QuantumBackend;
use cqam_sim::backend::SimulationBackend;
use cqam_vm::context::ExecutionContext;
use cqam_vm::fork::ForkManager;

/// Run `body` after `#! qubits n` and the constants r10 = 0 .. r13 = 3,
/// on a seeded simulator.
fn run(n: u8, body: &str) -> Result<ExecutionContext, CqamError> {
    run_on(n, body)
}

/// The error `body` stops with.
fn error(n: u8, body: &str) -> CqamError {
    match run_on(n, body) {
        Ok(_) => panic!("{body} ran"),
        Err(e) => e,
    }
}

fn run_on(n: u8, body: &str) -> Result<ExecutionContext, CqamError> {
    let source =
        format!("#! qubits {n}\nildi r10, 0\nildi r11, 1\nildi r12, 2\nildi r13, 3\n{body}halt\n");
    let parsed = parse_program(&source).expect("parse");
    let mut ctx = ExecutionContext::new(parsed.instructions);
    // The pragma takes effect through the runner; here, set it.
    ctx.config.default_qubits = n;
    let mut backend = SimulationBackend::new();
    backend.set_rng_seed(3);
    cqam_vm::step::run(&mut ctx, &mut ForkManager::new(), &mut backend)?;
    Ok(ctx)
}

fn r(ctx: &ExecutionContext, reg: u8) -> i64 {
    ctx.iregs.get(reg).unwrap()
}

/// `qinfo` of Q0 into r0 (block of qubit 0), r1 (block of qubit 2),
/// r2 (known), r3 (values), after `body`.
fn info(n: u8, body: &str) -> [i64; 4] {
    let query = "qinfo r0, q0, block, r10\nqinfo r1, q0, block, r12\n\
                 qinfo r2, q0, known, r10\nqinfo r3, q0, values, r10\n";
    let ctx = run(n, &format!("{body}{query}")).expect("run");
    [r(&ctx, 0), r(&ctx, 1), r(&ctx, 2), r(&ctx, 3)]
}

#[test]
fn preparations() {
    assert_eq!(info(3, "qprep q0, zero\n"), [0b001, 0b100, 0b111, 0]);
    assert_eq!(info(3, "qprep q0, uniform\n"), [0b001, 0b100, 0, 0]);
    // bell entangles qubits 0 and 1; the others are |0>.
    assert_eq!(info(3, "qprep q0, bell\n"), [0b011, 0b100, 0b100, 0]);
    assert_eq!(info(3, "qprep q0, ghz\n"), [0b111, 0b111, 0, 0]);
}

#[test]
fn gates_join_blocks_unless_a_qubit_is_known() {
    // X on qubit 1 and 2 of |000>: known, values 110.
    let flipped = "qprep q0, zero\nildi r5, 6\nqflip q0, q0, r5\n";
    assert_eq!(info(3, flipped), [0b001, 0b100, 0b111, 0b110]);
    // A CNOT controlled by a known 1 is X on its target: no entanglement.
    let known_control = format!("{flipped}qcnot q0, q0, r11, r10\n");
    assert_eq!(info(3, &known_control), [0b001, 0b100, 0b111, 0b111]);
    // Controlled by a qubit in superposition, it entangles.
    let superposed = "qprep q0, zero\nqhadm q0, q0, r11\nqcnot q0, q0, r10, r12\n";
    assert_eq!(info(3, superposed), [0b101, 0b101, 0b010, 0]);
    // CZ with a qubit in a known state is Z or I on the other.
    let cz = "qprep q0, zero\nildi r5, 5\nqhadm q0, q0, r5\nqcz q0, q0, r10, r11\n";
    assert_eq!(info(3, cz), [0b001, 0b100, 0b010, 0]);
    let cz_superposed = "qprep q0, uniform\nqcz q0, q0, r10, r12\n";
    assert_eq!(info(3, cz_superposed), [0b101, 0b101, 0, 0]);
    // Z rotations are diagonal: known qubits stay known.
    let rz = "qprep q0, zero\nfldi f0, 1\nqrot q0, q0, r10, z, f0\n";
    assert_eq!(info(3, rz)[2], 0b111);
    let rx = "qprep q0, zero\nfldi f0, 1\nqrot q0, q0, r10, x, f0\n";
    assert_eq!(info(3, rx)[2], 0b110);
}

#[test]
fn a_swap_moves_blocks_and_values() {
    // Bell on 0, 1; qubit 2 known 1; swap qubits 1 and 2.
    let body = "qprep q0, bell\nildi r5, 4\nqflip q0, q0, r5\nqswap q0, q0, r11, r12\n";
    assert_eq!(info(3, body), [0b101, 0b101, 0b010, 0b010]);
}

#[test]
fn measurement_and_reset_split_a_qubit_out() {
    // ghz on 3: measuring qubit 0 leaves 1, 2 together; its value is the
    // outcome, which the program has, not a value it determines.
    let measured = "qprep q0, ghz\nqmeas r7, q0, r10\n";
    assert_eq!(info(3, measured), [0b001, 0b110, 0, 0]);
    let reset = "qprep q0, ghz\nqreset q0, q0, r12\n";
    assert_eq!(info(3, reset), [0b011, 0b100, 0b100, 0]);
    // A parity measurement entangles the unknown qubits it covers.
    let parity = "qprep q0, uniform\nildi r5, 5\nqmeasp r7, q0, r5\n";
    assert_eq!(info(3, parity), [0b101, 0b101, 0, 0]);
}

#[test]
fn kernels_join_the_qubits_they_mix() {
    // A Fourier transform on qubits 1..3 of |000>.
    let qft = "qprep q0, zero\nqkernel qfft, q0, q0, r11, r12\n";
    assert_eq!(info(3, qft), [0b001, 0b110, 0b001, 0]);
    // entg is a CNOT from qubit 0 to qubit 1: on |000> it does nothing.
    assert_eq!(
        info(3, "qprep q0, zero\nqkernel entg, q0, q0, r10, r10\n"),
        [0b001, 0b100, 0b111, 0]
    );
    let entangled = "qprep q0, uniform\nqkernel entg, q0, q0, r10, r10\n";
    assert_eq!(info(3, entangled), [0b011, 0b100, 0, 0]);
    // Grover diffusion mixes the whole register; unit (init) leaves a
    // product state whatever its input.
    assert_eq!(info(3, "qprep q0, zero\nqkernel diff, q0, q0, r10, r10\n"), [0b111, 0b111, 0, 0]);
    let init = "qprep q0, ghz\nqkernel unit, q0, q0, r10, r10\n";
    assert_eq!(info(3, init), [0b001, 0b100, 0, 0]);
    // drot is a product of one-qubit phases: known qubits stay known, also
    // when the state moves to another register.
    let drot = "qprep q1, zero\nfldi f0, 1\nqkernelf drot, q0, q1, f0, f0\n";
    assert_eq!(info(3, drot), [0b001, 0b100, 0b111, 0]);
}

/// qpreps rotates the first qubits of the register as it is: on a GHZ
/// state they stay entangled.
#[test]
fn qpreps_rotates_qubits_in_place() {
    let amplitudes = "zldi z0, 1, 0\nzldi z1, 1, 0\n";
    let fresh = format!("qprep q0, zero\n{amplitudes}qpreps q0, z0, 1\n");
    assert_eq!(info(3, &fresh), [0b001, 0b100, 0b110, 0]);
    let ghz = format!("qprep q0, ghz\n{amplitudes}qpreps q0, z0, 1\n");
    assert_eq!(info(3, &ghz), [0b111, 0b111, 0, 0]);
}

#[test]
fn a_tensor_product_places_the_blocks_side_by_side() {
    let body = "qprep q0, bell\nqprepn q1, zero, r11\nqtensor q0, q0, q1\n";
    // Q1's qubit, |0>, is qubit 3 of the product.
    assert_eq!(info(3, body), [0b0011, 0b0100, 0b1100, 0]);
}

/// The tracked structure follows the register through qxch and QMEM.
#[test]
fn the_structure_moves_with_the_register() {
    let body = "qprep q0, zero\nqprep q1, bell\nqxch q0, q1\nqstore q0, 4\nqload q0, 4\n";
    assert_eq!(info(3, body), [0b011, 0b100, 0b100, 0]);
}

#[test]
fn partial_traces_are_certified_by_the_blocks() {
    // Bell (x) |0>: keeping qubits 0, 1 drops only |0>: certified.
    let certified = run(3, "qprep q0, bell\nqptrace q1, q0, r12\nqobserve h0, q1\n").unwrap();
    let t = certified.structures.stats;
    assert_eq!((t.traces, t.certified), (1, 1));
    // Keeping qubit 0 of a Bell pair is lossy.
    let lossy = run(2, "qprep q0, bell\nqptrace q1, q0, r11\nqobserve h0, q1\n").unwrap();
    let t = lossy.structures.stats;
    assert_eq!((t.traces, t.certified, t.lossless_uncertified, t.lossy), (1, 0, 0, 1));
    // Two CNOTs undo each other, but the blocks stay joined: the trace is
    // lossless though not certified.
    let undone = "qprep q0, zero\nqhadm q0, q0, r11\nqcnot q0, q0, r10, r11\n\
                  qcnot q0, q0, r10, r11\nqptrace q1, q0, r11\nqobserve h0, q1\n";
    let t = run(2, undone).unwrap().structures.stats;
    assert_eq!((t.traces, t.certified, t.lossless_uncertified, t.lossy), (1, 0, 1, 0));
}

/// A mask computed from an outcome shapes the structure, which then owes
/// it: qinfo's result carries the outcome's tag.
#[test]
fn a_structure_shaped_by_an_outcome_carries_its_tag() {
    let body = "qprep q1, uniform\nqmeas r5, q1, r10\nqprep q0, zero\nqflip q0, q0, r5\n\
                qinfo r0, q0, values, r10\nqinfo r1, q1, known, r10\n";
    let ctx = run(2, body).unwrap();
    assert!(ctx.iregs.tag(0).is_measured());
    assert!(!ctx.iregs.tag(1).is_measured());
}

#[test]
fn qinfo_needs_a_qubit_of_the_register_and_a_live_one() {
    let err = error(2, "qprep q0, zero\nildi r5, 2\nqinfo r0, q0, block, r5\n");
    assert!(matches!(err, CqamError::QuantumIndexOutOfRange { index: 2, limit: 2, .. }), "{err:?}");
    let err = error(2, "qinfo r0, q3, known, r10\n");
    assert!(matches!(err, CqamError::UninitializedRegister { index: 3, .. }), "{err:?}");
    // Its result sets zf and nf as a move does.
    let ctx = run(2, "qprep q0, uniform\nqinfo r0, q0, known, r10\n").unwrap();
    assert!(ctx.psw.zf);
}

/// qinfof reads the selected monitor now: the ideal one reads a Bell
/// pair's half as mixed.
#[test]
fn qinfof_reads_the_monitor() {
    let ctx =
        run(2, "qprep q0, bell\nqptrace q1, q0, r11\nqinfof f1, q1\nqobserve h0, q1\n").unwrap();
    assert!((ctx.fregs.get(1).unwrap() - 0.5).abs() < 1e-12);
    let ctx = run(2, "qprep q0, bell\nqinfof f1, q0\nqobserve h0, q0\n").unwrap();
    assert!((ctx.fregs.get(1).unwrap() - 1.0).abs() < 1e-12);
}
