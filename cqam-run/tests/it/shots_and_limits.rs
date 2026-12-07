//! Shot-mode replays and cycle limits: independent sampling, a trapping
//! replay halts the run, and the cycle limit is reported (exit status 4),
//! including for HFORK worker threads.

use std::process::Command;

use cqam_core::parser::{SharedSection, parse_program};
use cqam_core::register::HybridValue;
use cqam_run::report::EXIT_CYCLE_LIMIT;
use cqam_run::runner::run_program_with_data;
use cqam_run::shot::{EarlyStop, RunResult};
use cqam_run::simconfig::SimConfig;
use cqam_vm::isr::{MaskableTrap, UnhandledTrap};

fn run(src: &str, config: &SimConfig) -> RunResult {
    let parsed = parse_program(src).unwrap();
    run_program_with_data(
        parsed.instructions,
        config,
        &parsed.metadata,
        &parsed.data_section,
        &SharedSection::default(),
    )
    .unwrap()
}

fn shots(n: u32, seed: u64) -> SimConfig {
    SimConfig { shots: Some(n), rng_seed: Some(seed), ..SimConfig::default() }
}

// Qubit 0 is measured mid-circuit, then qubit 1 is put in superposition
// independently: all four outcomes are equally likely. Replays used to seed
// the simulator and the sampler alike, so only 00 and 11 appeared.
const MEASURE_THEN_INDEPENDENT_GATE: &str = "#! qubits 2
ILDI R1, 1
ILDI R4, 2
QPREP Q0, ZERO
QHADM Q0, Q0, R1
QMEAS R2, Q0, R0
QHADM Q0, Q0, R4
QOBSERVE H0, Q0
HALT
";

#[test]
fn replays_after_a_mid_circuit_measurement_sample_independently() {
    for seed in [2, 9, 42] {
        let result = run(MEASURE_THEN_INDEPENDENT_GATE, &shots(4000, seed));
        let Ok(HybridValue::Hist(hist)) = result.ctx().hregs.get(0) else {
            panic!("H0 is not a histogram");
        };
        assert_eq!(hist.counts.len(), 4, "seed {}: {:?}", seed, hist.counts);
        for (&outcome, &count) in &hist.counts {
            let p = count as f64 / 4000.0;
            assert!((0.2..0.3).contains(&p), "seed {}: P({}) = {}", seed, outcome, p);
        }
    }
}

fn histogram(result: &RunResult, h: u8) -> std::collections::BTreeMap<u64, u32> {
    match result.ctx().hregs.get(h) {
        Ok(HybridValue::Hist(hist)) => hist.counts.clone(),
        other => panic!("H{} is not a histogram: {:?}", h, other),
    }
}

/// Each of `outcomes` holds about half of the shots, and nothing else occurs.
fn assert_even_split(result: &RunResult, n: u32, outcomes: [u64; 2], what: &str) {
    let counts = histogram(result, 0);
    assert_eq!(counts.keys().copied().collect::<Vec<_>>(), outcomes, "{}: {:?}", what, counts);
    for (&outcome, &count) in &counts {
        let p = count as f64 / n as f64;
        assert!((0.45..0.55).contains(&p), "{}: P({}) = {}", what, outcome, p);
    }
}

// A Bell pair, qubit 0 measured, then observed with no gate in between. The
// section used to be resampled from the first shot's collapsed state, so
// every shot gave the first shot's outcome.
const BELL_MEASURED_THEN_OBSERVED: &str = "#! qubits 2
ildi r1, 1
ildi r6, 1
qprep q0, zero
qhadm q0, q0, r1
qcnot q0, q0, r0, r6
qmeas r2, q0, r0
qobserve h0, q0
halt
";

#[test]
fn a_measurement_then_observation_is_drawn_every_shot() {
    for seed in [1, 7, 42] {
        let result = run(BELL_MEASURED_THEN_OBSERVED, &shots(2000, seed));
        assert_even_split(&result, 2000, [0, 3], &format!("seed {}", seed));
    }
}

// qreset measures the qubit: on a Bell pair it leaves |00> or |10>.
const BELL_RESET_THEN_OBSERVED: &str = "#! qubits 2
ildi r1, 1
ildi r6, 1
qprep q0, zero
qhadm q0, q0, r1
qcnot q0, q0, r0, r6
qreset q0, q0, r0
qobserve h0, q0
halt
";

#[test]
fn a_reset_is_drawn_every_shot() {
    for seed in [1, 7, 42] {
        let result = run(BELL_RESET_THEN_OBSERVED, &shots(2000, seed));
        let counts = histogram(&result, 0);
        assert_eq!(counts.len(), 2, "seed {}: {:?}", seed, counts);
        assert!(counts.contains_key(&0), "seed {}: {:?}", seed, counts);
        for (&outcome, &count) in &counts {
            let p = count as f64 / 2000.0;
            assert!((0.45..0.55).contains(&p), "seed {}: P({}) = {}", seed, outcome, p);
        }
    }
}

// A sampled observation is one draw: it used to be copied into every shot.
const SAMPLED_SUPERPOSITION: &str = "#! qubits 1
ildi r1, 1
qprep q0, zero
qhadm q0, q0, r1
qobserve h0, q0, sample
halt
";

#[test]
fn a_sampled_observation_is_drawn_every_shot() {
    for seed in [1, 7, 42] {
        let result = run(SAMPLED_SUPERPOSITION, &shots(2000, seed));
        assert_even_split(&result, 2000, [0, 1], &format!("seed {}", seed));
    }
}

// Two Hadamards per iteration: noiseless, the register stays |00>.
const NOISY_IDENTITY: &str = "#! qubits 2
ildi r3, 3
ildi r4, 100
qprep q0, zero
loop:
qhadm q0, q0, r3
qhadm q0, q0, r3
idec r4, r4
jif r4, loop
qobserve h0, q0
halt
";

#[test]
fn trajectory_noise_draws_a_trajectory_every_shot() {
    // Each shot is its own trajectory, so the shots sample the same mixed
    // state the density-matrix method computes. Every shot used to resample
    // the first shot's trajectory.
    let n = 2000;
    let p00 = |method: &str| {
        let config = SimConfig {
            noise_model: Some("superconducting".into()),
            noise_method: Some(method.into()),
            fidelity_threshold: Some(0.0),
            max_cycles: Some(100_000),
            ..shots(n, 1)
        };
        let result = run(NOISY_IDENTITY, &config);
        *histogram(&result, 0).get(&0).unwrap_or(&0) as f64 / n as f64
    };
    let exact = p00("density-matrix");
    let sampled = p00("trajectory");
    assert!(exact < 0.95, "the noise must be visible: P(00) = {}", exact);
    // Resampling one trajectory gave 0.977 against 0.885 here.
    assert!(
        (sampled - exact).abs() < 0.04,
        "trajectory P(00) = {}, density matrix {}",
        sampled,
        exact
    );
}

// Shots whose mid-circuit outcome is 0 divide by zero.
const SOME_SHOTS_DIVIDE_BY_ZERO: &str = "#! qubits 1
ILDI R1, 1
QPREP Q0, ZERO
QHADM Q0, Q0, R1
QMEAS R2, Q0, R0
QHADM Q0, Q0, R1
IDIV R3, R1, R2
QOBSERVE H0, Q0
HALT
";

#[test]
fn a_replay_that_traps_halts_the_run() {
    // Seed 2: shot 1 (the canonical run) measures 1; a later shot measures 0.
    let result = run(SOME_SHOTS_DIVIDE_BY_ZERO, &shots(20, 2));
    let trap = UnhandledTrap { trap: MaskableTrap::Arithmetic, pc: 5, thread_id: 0 };
    match &result.stop {
        Some(EarlyStop::ShotHalted { shot, shots: 20, pc: 5, trap: Some(t) }) => {
            assert!(*shot >= 1, "a replay, not the canonical shot");
            assert_eq!(t, &trap);
        }
        other => panic!("expected a halted shot, got {:?}", other),
    }
    // The final state is the halted shot's: the trap is recorded, and no
    // histogram was built from the incomplete shots.
    assert_eq!(result.ctx().unhandled_traps, vec![trap]);
    assert!(result.ctx().psw.trap_halt);
    assert!(!matches!(result.ctx().hregs.get(0), Ok(HybridValue::Hist(_))));
}

const LOOP: &str = "ILDI R1, 1\nLABEL: top\nIADD R2, R2, R1\nJMP top\n";

#[test]
fn the_cycle_limit_is_a_reported_stop_not_a_halt() {
    let config = SimConfig { max_cycles: Some(50), ..SimConfig::default() };
    let result = run(LOOP, &config);
    assert!(
        matches!(result.stop, Some(EarlyStop::CycleLimit { thread: 0, limit: 50, shot: None, .. })),
        "{:?}",
        result.stop
    );
    assert!(!result.ctx().psw.trap_halt);
    assert_eq!(result.ctx().cycle_count, 50);

    let in_shot_mode = run(LOOP, &SimConfig { max_cycles: Some(50), ..shots(10, 1) });
    assert!(matches!(in_shot_mode.stop, Some(EarlyStop::CycleLimit { thread: 0, .. })));
    assert_eq!(in_shot_mode.ctx().cycle_count, 50);
}

#[test]
fn a_looping_worker_is_stopped_by_the_cycle_limit() {
    // Thread 1 spins while thread 0 waits at HMERGE, or at HATMS. Both used
    // to hang; the worker's limit is reported, whichever wait thread 0 is in.
    let at_hmerge =
        "#! threads 2\nHFORK\nITID R0\nJIF R0, spin\nHMERGE\nHALT\nLABEL: spin\nJMP spin\n";
    let at_hatms = "#! threads 2\nHFORK\nITID R0\nJIF R0, spin\nHATMS\nHATME\nHMERGE\nHALT\nLABEL: spin\nJMP spin\n";
    let config = SimConfig { max_cycles: Some(100), ..SimConfig::default() };
    for src in [at_hmerge, at_hatms] {
        let result = run(src, &config);
        assert!(
            matches!(result.stop, Some(EarlyStop::CycleLimit { thread: 1, limit: 100, .. })),
            "{:?}",
            result.stop
        );
    }
}

#[test]
fn a_workers_trap_is_kept_when_another_worker_runs_out_of_cycles() {
    // One worker halts at a division by zero; the other spins until the
    // cycle limit stops the run. The trap is reported either way round.
    for (one, two) in [("fault", "spin"), ("spin", "fault")] {
        let src = format!(
            "#! threads 3\nhfork\nitid r0\nildi r1, 1\nieq r2, r0, r1\njif r2, {one}\n\
             ildi r1, 2\nieq r2, r0, r1\njif r2, {two}\nhmerge\nhalt\n\
             fault:\nildi r3, 0\nidiv r4, r1, r3\nhmerge\nhalt\nspin:\njmp spin\n"
        );
        let result = run(&src, &SimConfig { max_cycles: Some(200), ..SimConfig::default() });
        let spinner = if one == "spin" { 1 } else { 2 };
        assert!(
            matches!(result.stop, Some(EarlyStop::CycleLimit { thread, .. }) if thread == spinner),
            "{:?}",
            result.stop
        );
        let traps: Vec<_> = result.ctx().unhandled_traps.iter().map(|t| t.thread_id).collect();
        assert_eq!(traps, vec![3 - spinner], "{} first", one);
    }
}

#[test]
fn binary_exits_with_status_4_at_the_cycle_limit() {
    let dir = std::env::temp_dir().join(format!("cqam-run-limits-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("loop.cqam");
    std::fs::write(&path, LOOP).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_cqam-run"))
        .arg(&path)
        .args(["--max-cycles", "50"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(EXIT_CYCLE_LIMIT));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("cycle limit (50) reached at PC 2"), "{}", stderr);
}

#[test]
fn a_result_observed_after_its_section_closed_is_resampled_at_exit() {
    // QOBSERVE h0 ends the section (QF goes off); h1, observed after it,
    // is resampled when the program ends.
    let src = "#! qubits 2\nqprep q0, uniform\nqprep q1, uniform\nqobserve h0, q0\n\
               qobserve h1, q1\nhalt\n";
    let result = run(src, &shots(64, 3));
    for h in [0, 1] {
        match result.ctx().hregs.get(h) {
            Ok(HybridValue::Hist(hist)) => {
                assert_eq!(hist.counts.values().sum::<u32>(), 64, "H{}", h);
            }
            other => panic!("H{}: {:?}", h, other),
        }
    }
}

#[test]
fn an_ecall_in_a_replayed_section_runs_once() {
    // The section is random (a measurement): its other shots replay it,
    // skipping the ECALL, whose output is the first run's.
    let src = "#! qubits 2\nildi r1, 0\nqprep q0, uniform\nqmeas r2, q0, r1\n\
               ildi r0, 27183\necall print_int\nqobserve h0, q0\nhalt\n";
    let dir = std::env::temp_dir().join(format!("cqam-run-ecall-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("ecall.cqam");
    std::fs::write(&path, src).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_cqam-run"))
        .arg(&path)
        .args(["--shots", "20"])
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(stdout.matches("27183").count(), 1, "{}", stdout);
}

/// Two random sections, the second's first run continuing the stream the
/// first's last replay left.
const TWO_SECTIONS: &str = "#! qubits 4\nildi r1, 1\nqprep q0, uniform\nqmeas r2, q0, r1\n\
    qobserve h0, q0\nildi r1, 3\nqprep q1, ghz\nqkernel qfft, q1, q1, r0, r0\n\
    qmeas r3, q1, r1\nqobserve h1, q1\nhalt\n";

/// A replay halts when its measurement gives 1, or spins to the cycle limit.
const STOPS: [&str; 2] = [
    "#! qubits 3\nildi r1, 0\nqprep q0, uniform\nqmeas r2, q0, r1\njif r2, stop\n\
     qobserve h0, q0\nhalt\nstop:\nhalt\n",
    "#! qubits 3\nildi r1, 0\nqprep q0, uniform\nqmeas r2, q0, r1\njif r2, spin\n\
     qobserve h0, q0\nhalt\nspin:\njmp spin\n",
];

#[test]
fn a_replay_counts_the_cycles_before_its_section() {
    // A shot whose measurement gives 1 spins; the run stops when the
    // thread's cycles, those before the section included, reach the limit.
    let mut replays = 0;
    for seed in [1, 5, 8] {
        let result = run(STOPS[1], &SimConfig { max_cycles: Some(300), ..shots(150, seed) });
        match result.stop {
            Some(EarlyStop::CycleLimit { thread: 0, limit: 300, shot, .. }) => {
                replays += shot.is_some() as usize;
            }
            other => panic!("seed {}: {:?}", seed, other),
        }
        assert_eq!(result.ctx().cycle_count, 300, "seed {}", seed);
    }
    assert!(replays > 0, "no replay reached the limit");
}

#[test]
fn shot_replays_give_the_same_results_on_any_number_of_threads() {
    let on = |threads: usize, src: &str, config: &SimConfig| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        let result = pool.install(|| run(src, config));
        let ctx = result.ctx();
        (ctx.hregs.clone(), ctx.iregs.clone(), format!("{:?}", result.stop))
    };
    for seed in [1, 5, 8] {
        let noisy = SimConfig {
            noise_model: Some("superconducting".to_string()),
            noise_method: Some("trajectory".to_string()),
            ..shots(150, seed)
        };
        let limited = SimConfig { max_cycles: Some(300), ..shots(150, seed) };
        let cases = [(TWO_SECTIONS, &noisy), (STOPS[0], &limited), (STOPS[1], &limited)];
        for (src, config) in cases {
            assert_eq!(on(1, src, config), on(4, src, config), "seed {}: {}", seed, src);
        }
    }
}
