//! `qmeasp`: the joint parity measurement {(I + Z_m)/2, (I - Z_m)/2}.
//! The outcome is the parity, zf says it is even, and the register keeps
//! the projected state, coherent within the parity sector.

use std::sync::Arc;

use cqam_core::complex::C64;
use cqam_core::error::CqamError;
use cqam_core::instruction::{DistId, Instruction};
use cqam_core::quantum_backend::{QRegHandle, QuantumBackend};
use cqam_sim::backend::SimulationBackend;
use cqam_sim::noise::{NoiseMethod, SuperconductingNoise};
use cqam_vm::context::ExecutionContext;
use cqam_vm::qop::execute_qop;

const S: f64 = std::f64::consts::FRAC_1_SQRT_2;

/// Q0 prepared as `dist` on `qubits` qubits.
fn prepared(dist: DistId, qubits: i64, seed: u64) -> (ExecutionContext, SimulationBackend) {
    let mut ctx = ExecutionContext::new(vec![]);
    let mut backend = SimulationBackend::new();
    backend.set_rng_seed(seed);
    ctx.iregs.set(15, qubits).unwrap();
    let prep = Instruction::QPrepN { dst: 0, dist, qubit_count_reg: 15 };
    execute_qop(&mut ctx, &prep, &mut backend).unwrap();
    (ctx, backend)
}

/// Measure the parity of Q0's qubits in `mask` into R0.
fn parity(
    ctx: &mut ExecutionContext,
    backend: &mut SimulationBackend,
    mask: i64,
) -> Result<i64, CqamError> {
    ctx.iregs.set(1, mask)?;
    execute_qop(ctx, &Instruction::QMeasP { dst_r: 0, src_q: 0, mask_reg: 1 }, backend)?;
    ctx.iregs.get(0)
}

fn q0(ctx: &ExecutionContext) -> QRegHandle {
    ctx.qregs[0].expect("Q0 is live")
}

/// Q0's amplitudes (qubit 0 is the index's most significant bit).
fn amplitudes(ctx: &ExecutionContext, backend: &SimulationBackend) -> Vec<C64> {
    let h = q0(ctx);
    (0..backend.dimension(h).unwrap()).map(|i| backend.amplitude(h, i).unwrap()).collect()
}

fn assert_amplitudes(actual: &[C64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (a, e) in actual.iter().zip(expected) {
        assert!((a.0 - e).abs() < 1e-12 && a.1.abs() < 1e-12, "{:?} vs {:?}", actual, expected);
    }
}

#[test]
fn a_bell_pair_has_even_parity_and_keeps_its_state() {
    let (mut ctx, mut backend) = prepared(DistId::Bell, 2, 1);
    assert_eq!(parity(&mut ctx, &mut backend, 0b11).unwrap(), 0);
    assert!(ctx.psw.zf && ctx.psw.cf && ctx.psw.df);
    assert_amplitudes(&amplitudes(&ctx, &backend), &[S, 0.0, 0.0, S]);
    let stats = ctx.parity_stats;
    assert_eq!((stats.measurements, stats.ladder_cnots, stats.widest), (1, 2, 2));
}

/// |++> has either parity; each outcome leaves its sector's superposition,
/// not a basis state, as measuring both qubits would.
#[test]
fn the_parity_projects_coherently() {
    let mut seen = [false; 2];
    for seed in 0..20 {
        let (mut ctx, mut backend) = prepared(DistId::Uniform, 2, seed);
        let outcome = parity(&mut ctx, &mut backend, 0b11).unwrap();
        assert_eq!(ctx.psw.zf, outcome == 0);
        let expected = if outcome == 0 { [S, 0.0, 0.0, S] } else { [0.0, S, S, 0.0] };
        assert_amplitudes(&amplitudes(&ctx, &backend), &expected);
        assert!((backend.purity(q0(&ctx)).unwrap() - 1.0).abs() < 1e-12);
        seen[outcome as usize] = true;
    }
    assert_eq!(seen, [true, true]);
}

/// On (|000> + |111>)/sqrt 2 any two qubits agree, and all three's parity
/// picks one branch.
#[test]
fn the_parity_of_some_or_all_ghz_qubits() {
    for seed in 0..10 {
        let (mut ctx, mut backend) = prepared(DistId::Ghz, 3, seed);
        assert_eq!(parity(&mut ctx, &mut backend, 0b011).unwrap(), 0);
        assert_eq!(parity(&mut ctx, &mut backend, 0b101).unwrap(), 0);
        let all = parity(&mut ctx, &mut backend, 0b111).unwrap();
        let mut expected = [0.0; 8];
        expected[if all == 0 { 0 } else { 7 }] = 1.0;
        assert_amplitudes(&amplitudes(&ctx, &backend), &expected);
    }
}

/// A one-qubit mask measures that qubit.
#[test]
fn a_one_qubit_parity_is_the_qubit() {
    let (mut ctx, mut backend) = prepared(DistId::Zero, 3, 1);
    ctx.iregs.set(2, 0b010).unwrap();
    execute_qop(&mut ctx, &Instruction::QFlip { dst: 0, src: 0, mask_reg: 2 }, &mut backend)
        .unwrap();
    assert_eq!(parity(&mut ctx, &mut backend, 0b001).unwrap(), 0);
    assert_eq!(parity(&mut ctx, &mut backend, 0b010).unwrap(), 1);
    assert!(!ctx.psw.zf);
    assert_eq!(ctx.parity_stats.ladder_cnots, 0);
}

#[test]
fn an_empty_or_too_wide_mask_is_refused_and_the_register_kept() {
    let (mut ctx, mut backend) = prepared(DistId::Bell, 2, 1);
    match parity(&mut ctx, &mut backend, 0) {
        Err(CqamError::TypeMismatch { instruction, .. }) => assert_eq!(instruction, "QMEASP"),
        other => panic!("expected TypeMismatch, got {:?}", other),
    }
    match parity(&mut ctx, &mut backend, 0b101) {
        Err(CqamError::QuantumIndexOutOfRange { index: 2, limit: 2, .. }) => {}
        other => panic!("expected QuantumIndexOutOfRange, got {:?}", other),
    }
    // A negative mask has bit 63 set.
    assert!(parity(&mut ctx, &mut backend, -1).is_err());
    assert_amplitudes(&amplitudes(&ctx, &backend), &[S, 0.0, 0.0, S]);
    assert_eq!(ctx.parity_stats.measurements, 0);
}

/// The simulator's parity measurement is the ideal projector: its CNOTs
/// carry no gate noise, and only the readout errs.
#[test]
fn the_simulated_parity_has_no_ladder_noise() {
    let noise = SuperconductingNoise {
        single_gate_error: 0.01,
        two_gate_error: 0.05,
        thermal_population: 0.0,
        ..Default::default()
    };
    let (p01, p10) = noise.readout_error;
    let mut backend = SimulationBackend::new();
    backend.set_noise_model(Some(Arc::new(noise)), NoiseMethod::DensityMatrix);
    let (h, before) = backend.prep(DistId::Bell, 2, false).unwrap();
    let (h, after) = backend.measure_parity(h, 0b11).unwrap();
    // Even parity is certain, and the readout flips the reported bit at
    // most: the state, and its purity, are unchanged.
    assert!((after.purity - before.purity).abs() < 1e-12, "{} vs {}", after.purity, before.purity);
    let readout = 1.0 - (p01 + p10) / 2.0;
    let esp = after.esp.unwrap();
    assert!((esp - before.esp.unwrap() * readout).abs() < 1e-12, "{}", esp);
    assert!(backend.num_qubits(h).is_ok());
}
