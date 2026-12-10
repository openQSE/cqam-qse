//! cqam-run's command line and configuration.

use std::process::Command;
use std::sync::atomic::Ordering;

use clap::Parser;
use cqam_run::cli::SimArgs;
use cqam_run::simconfig::SimConfig;
use cqam_sim::noise::BUILTIN_PROFILES;

const PROGRAM: &str = "qprep q0, uniform\nqobserve h0, q0\nhalt\n";

/// Each call writes its own file: tests run in parallel, and rewriting a
/// shared one truncates it under a cqam-run another test started, which
/// then runs an empty program.
static CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Run the binary on `PROGRAM` with `args`: (exit status, stdout, stderr).
fn cli(args: &[&str]) -> (Option<i32>, String, String) {
    cli_on(PROGRAM, args)
}

/// Run the binary on `program` with `args`: (exit status, stdout, stderr).
fn cli_on(program: &str, args: &[&str]) -> (Option<i32>, String, String) {
    let dir = std::env::temp_dir().join(format!("cqam-run-cli-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let call = CALLS.fetch_add(1, Ordering::Relaxed);
    let path = dir.join(format!("program-{call}.cqam"));
    std::fs::write(&path, program).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_cqam-run")).arg(&path).args(args).output().unwrap();
    let text = |bytes: &[u8]| String::from_utf8_lossy(bytes).to_string();
    (out.status.code(), text(&out.stdout), text(&out.stderr))
}

/// The error and the batch sizes of the QPU's convergence criterion can
/// be set, as the confidence could.
#[test]
fn the_qpu_error_and_batches_can_be_set() {
    // At +-0.1 the 200 shots that left the default unconverged suffice.
    let args = ["--backend", "mock", "--qpu-shots", "200", "--seed", "1", "--qpu-error", "0.1"];
    let (status, _, stderr) = cli(&args);
    assert_eq!(status, Some(0), "{stderr}");
    assert!(!stderr.contains("note:"), "{stderr}");
    let args = ["--backend", "mock", "--qpu-min-batch", "50", "--qpu-max-batch", "60", "--verbose"];
    let (status, _, stderr) = cli(&args);
    assert_eq!(status, Some(0), "{stderr}");
    assert!(stderr.contains("min_batch_size: 50, max_batch_size: 60"), "{stderr}");
    // A larger minimum raises the default maximum with it.
    let (status, _, stderr) = cli(&["--backend", "mock", "--qpu-min-batch", "2000", "--verbose"]);
    assert_eq!(status, Some(0), "{stderr}");
    assert!(stderr.contains("min_batch_size: 2000, max_batch_size: 2000"), "{stderr}");
}

/// A criterion that cannot work is refused before the run.
#[test]
fn a_qpu_criterion_that_cannot_work_is_refused() {
    let args = ["--backend", "mock", "--qpu-min-batch", "300", "--qpu-max-batch", "200"];
    let (status, _, stderr) = cli(&args);
    assert_eq!(status, Some(1), "{stderr}");
    assert!(
        stderr.contains("max_batch_size must be at least min_batch_size (300), got 200"),
        "{stderr}"
    );
    for (flag, value) in [("--qpu-error", "0"), ("--qpu-error", "inf"), ("--qpu-min-batch", "0")] {
        let (status, _, stderr) = cli(&["--backend", "mock", flag, value]);
        assert_eq!(status, Some(2), "{flag} {value}: {stderr}");
        assert!(stderr.contains(flag), "{stderr}");
    }
}

/// A seeded run on the mock QPU prints the same state every time.
#[test]
fn a_seeded_mock_run_is_reproducible() {
    let args = ["--backend", "mock", "--seed", "3", "--qpu-shots", "300", "--print-final-state"];
    let (status, first, stderr) = cli(&args);
    assert_eq!(status, Some(0), "{stderr}");
    assert!(first.contains("H0 = Dist"), "{first}");
    let (_, second, _) = cli(&args);
    assert_eq!(first, second);
}

#[test]
fn a_config_shows_its_credentials_as_stars() {
    let config = SimConfig {
        ibm_token: Some("ibm-SECRET".into()),
        ionq_api_key: Some("ionq-SECRET".into()),
        iqm_token: Some("iqm-SECRET".into()),
        ..SimConfig::default()
    };
    let shown = format!("{:?}", config);
    assert!(!shown.contains("SECRET"), "{}", shown);
    assert_eq!(shown.matches("\"***\"").count(), 3, "{}", shown);
}

#[test]
fn verbose_output_shows_no_credential() {
    let (status, _, stderr) = cli(&[
        "--verbose",
        "--ibm-token",
        "ibm-SECRET",
        "--ionq-api-key",
        "ionq-SECRET",
        "--iqm-token",
        "iqm-SECRET",
    ]);
    assert_eq!(status, Some(0), "{}", stderr);
    assert!(stderr.contains("Config: "), "{}", stderr);
    assert!(!stderr.contains("SECRET"), "{}", stderr);
}

/// Load `content` as a config file.
fn load_config(name: &str, content: &str) -> Result<SimConfig, String> {
    let dir = std::env::temp_dir().join(format!("cqam-run-config-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(name);
    std::fs::write(&path, content).unwrap();
    SimConfig::load(path.to_str().unwrap()).map_err(|e| e.to_string())
}

#[test]
fn a_misspelt_config_key_is_an_error() {
    let err = load_config("typo.toml", "max_cycle = 5\n").unwrap_err();
    assert!(err.contains("unknown field `max_cycle`"), "{}", err);
    // Credentials are not read from files.
    let err = load_config("token.toml", "ibm_token = \"abc\"\n").unwrap_err();
    assert!(err.contains("unknown field `ibm_token`"), "{}", err);
    let example = concat!(env!("CARGO_MANIFEST_DIR"), "/example_config.toml");
    assert_eq!(SimConfig::load(example).unwrap().max_cycles, Some(500));
}

#[test]
fn the_help_gives_the_shot_budgets_in_use() {
    use cqam_run::simconfig::{DEFAULT_MOCK_QPU_SHOTS, DEFAULT_QPU_SHOTS};
    let (_, help, _) = cli(&["--help"]);
    let shown = format!("(default: {}; mock: {})", DEFAULT_QPU_SHOTS, DEFAULT_MOCK_QPU_SHOTS);
    assert!(words(&help).contains(&shown), "{}", help);
    // `--verbose` prints the configuration before the run starts (or fails,
    // for a provider this build does not include).
    for (backend, budget) in [("mock", DEFAULT_MOCK_QPU_SHOTS), ("ionq", DEFAULT_QPU_SHOTS)] {
        let (_, _, stderr) = cli(&["--backend", backend, "--verbose"]);
        assert!(stderr.contains(&format!("shot_budget: {},", budget)), "{}", stderr);
    }
}

#[test]
fn a_seeded_run_repeats() {
    let dir = std::env::temp_dir().join(format!("cqam-run-seed-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("sample.cqam");
    std::fs::write(&path, "#! qubits 16\nqprep q0, uniform\nqobserve h0, q0, sample\nhalt\n")
        .unwrap();
    let h0 = |seed: &str| {
        let out = Command::new(env!("CARGO_BIN_EXE_cqam-run"))
            .arg(&path)
            .args(["--print-final-state", "--seed", seed])
            .output()
            .unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        let stdout = String::from_utf8_lossy(&out.stdout).to_string();
        stdout.lines().find(|l| l.trim_start().starts_with("H0 =")).unwrap().to_string()
    };
    assert_eq!(h0("7"), h0("7"));
    assert_ne!(h0("7"), h0("8"));
    let (status, _, stderr) = cli(&["--seed", "x"]);
    assert_eq!(status, Some(2));
    assert!(stderr.contains("--seed"), "{}", stderr);
}

/// `text` with its whitespace runs as single spaces, as help text wraps.
fn words(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// The shared options alone, as a tool flattens them.
#[derive(Parser)]
struct Sim {
    #[command(flatten)]
    sim: SimArgs,
}

#[test]
fn the_shared_options_override_the_config_file() {
    let dir = std::env::temp_dir().join(format!("cqam-run-simargs-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("base.toml");
    std::fs::write(&path, "max_cycles = 500\ndefault_qubits = 3\nrng_seed = 1\n").unwrap();
    let path = path.to_str().unwrap();

    let file_only = Sim::try_parse_from(["t", "--config", path]).unwrap().sim.config().unwrap();
    assert_eq!((file_only.max_cycles, file_only.file_qubits), (Some(500), Some(3)));

    let args = [
        "t",
        "--config",
        path,
        "--qubits",
        "4",
        "--max-cycles",
        "9",
        "--density-matrix",
        "--max-dm-gib",
        "0.5",
        "--noise",
        "spin",
        "--noise-method",
        "trajectory",
        "--seed",
        "7",
    ];
    let config = Sim::try_parse_from(args).unwrap().sim.config().unwrap();
    assert_eq!(config.default_qubits, Some(4));
    assert_eq!(config.max_cycles, Some(9));
    assert!(config.force_density_matrix);
    assert_eq!(config.max_density_matrix_gib, Some(0.5));
    assert_eq!(config.noise_profile(), Some("spin"));
    assert_eq!(config.noise_method.as_deref(), Some("trajectory"));
    assert_eq!(config.rng_seed, Some(7));

    let missing = Sim::try_parse_from(["t", "--config", "/nonexistent.toml"]).unwrap();
    assert!(missing.sim.config().unwrap_err().contains("/nonexistent.toml"));
}

#[test]
fn the_shared_options_reject_bad_values() {
    for bad in [
        &["--qubits", "0"][..],
        &["--qubits", "17"],
        &["--max-dm-gib", "-1"],
        &["--max-dm-gib", "inf"],
        &["--noise-method", "trajectry"],
        &["--seed", "-1"],
    ] {
        let args = std::iter::once("t").chain(bad.iter().copied());
        assert!(Sim::try_parse_from(args).is_err(), "{:?}", bad);
    }
    assert!(Sim::try_parse_from(["t", "--noise-method", "auto"]).is_ok());
}

#[test]
fn the_help_names_every_noise_profile() {
    let (_, help, _) = cli(&["--help"]);
    for name in BUILTIN_PROFILES {
        assert!(help.contains(name), "{} is not in the help:\n{}", name, help);
    }
}

/// A QPU observation whose shot budget ran out before its estimates
/// converged is noted; one that converged is not.
#[test]
fn an_unconverged_qpu_observation_is_noted() {
    let (status, _, stderr) = cli(&["--backend", "mock", "--qpu-shots", "200", "--seed", "1"]);
    assert_eq!(status, Some(0), "{stderr}");
    assert!(
        stderr.contains("note: 1 of 1 QPU observation(s) spent the whole shot budget (200)"),
        "{stderr}"
    );
    let (status, _, stderr) = cli(&["--backend", "mock", "--qpu-shots", "100000", "--seed", "1"]);
    assert_eq!(status, Some(0), "{stderr}");
    assert!(!stderr.contains("note:"), "{stderr}");
}

#[test]
fn the_old_report_flags_still_work() {
    let (status, stdout, stderr) = cli(&["--psw-report", "--resource-usage"]);
    assert_eq!(status, Some(0), "{}", stderr);
    let (_, expected, _) = cli(&["--psw", "--resources"]);
    assert_eq!(stdout, expected);
}

/// `--resources` reports the hardware gaps: here, the uses of mid-circuit
/// outcomes, by kind.
#[test]
fn the_gap_report_counts_uses_of_outcomes() {
    let program = "ildi r0, 0\nqprep q0, zero\nqmeas r1, q0, r0\njif r1, done\n\
                   qflip q0, q0, r1\ndone:\nqobserve h0, q0\nhalt\n";
    let (status, stdout, stderr) = cli_on(program, &["--resources", "--seed", "1"]);
    assert_eq!(status, Some(0), "{}", stderr);
    assert!(stdout.contains("=== Hardware Gaps ==="), "{}", stdout);
    assert!(
        stdout.contains(
            "measurement feedback (ideal, each outcome known at once): 2 uses of mid-circuit \
             outcomes while their circuit runs: 1 branch, 1 quantum operand, 0 outputs, \
             0 addresses"
        ),
        "{}",
        stdout
    );
    assert!(
        stdout.contains(
            "decoherence monitor (ideal, purity or quantum jumps): 2 quantum operations read, \
             0 below the threshold"
        ),
        "{}",
        stdout
    );
    let (_, stdout, _) = cli(&["--resources"]);
    assert!(stdout.contains("no mid-circuit outcome used while its circuit runs"), "{}", stdout);
    // On the mock QPU the outcome is fixed at 0 by postselection: |0>
    // reads 0 on every shot.
    let (status, stdout, stderr) = cli_on(program, &["--resources", "--backend", "mock"]);
    assert_eq!(status, Some(0), "{}", stderr);
    assert!(
        stdout.contains(
            "measurement feedback (emulated or native, per use as the lines below say): 2 uses"
        ),
        "{}",
        stdout
    );
    assert!(
        stdout.contains("postselection (emulated feedback): 1 outcome fixed at 0 for 2 uses;"),
        "{}",
        stdout
    );
    assert!(
        stderr.contains("note: 1 mid-circuit outcome(s) the program used were fixed"),
        "{stderr}"
    );
    let gate = "ildi r0, 1\nqprep q0, zero\nqhadm q0, q0, r0\nqobserve h0, q0\nhalt\n";
    // With noise, the simulator compares the predicted monitor's alarms
    // with the ideal one's.
    let noisy = ["--resources", "--noise", "superconducting", "--seed", "1"];
    let (status, stdout, stderr) = cli_on(gate, &noisy);
    assert_eq!(status, Some(0), "{}", stderr);
    assert!(
        stdout.contains(
            "monitor agreement (predicted vs ideal, below 0.95): 1 operation: 0 true alarms, \
             0 false alarms, 0 missed, 1 quiet; first alarm: ideal never, predicted never"
        ),
        "{}",
        stdout
    );
    // A branch on a mid-circuit outcome is a reaction: at once without
    // noise, after the profile's feedforward latency with it.
    let react = "#! qubits 2\nildi r1, 0\nqprep q0, bell\nqmeas r0, q0, r1\njmpf zf, a\na:\n\
                 qobserve h0, q0\nhalt\n";
    let (status, stdout, stderr) = cli_on(react, &["--resources"]);
    assert_eq!(status, Some(0), "{}", stderr);
    assert!(
        stdout.contains(
            "feedforward latency (ideal, each outcome ready at once): 1 reaction to mid-circuit \
             outcomes, reaction depth 1"
        ),
        "{}",
        stdout
    );
    let (status, stdout, stderr) =
        cli_on(react, &["--resources", "--noise", "superconducting", "--seed", "1"]);
    assert_eq!(status, Some(0), "{}", stderr);
    assert!(
        stdout.contains(
            "feedforward latency (emulated, 500 ns from the noise profile): 1 reaction to \
             mid-circuit outcomes, reaction depth 1; 1 stalled, 500 ns in all, with 0.99"
        ),
        "{}",
        stdout
    );
    // A parity measurement: the projector on the simulator, a ladder on
    // the mock QPU.
    let parity =
        "#! qubits 2\nqprep q0, bell\nildi r1, 3\nqmeasp r0, q0, r1\nqobserve h0, q0\nhalt\n";
    let (status, stdout, stderr) = cli_on(parity, &["--resources"]);
    assert_eq!(status, Some(0), "{}", stderr);
    assert!(
        stdout.contains(
            "parity measurement (ideal, a projector): 1 parity measurement of up to 2 qubits; \
             without native parity measurement, a device's ladders take 2 CNOTs"
        ),
        "{}",
        stdout
    );
    let (status, stdout, stderr) = cli_on(parity, &["--resources", "--backend", "mock"]);
    assert_eq!(status, Some(0), "{}", stderr);
    assert!(
        stdout.contains(
            "parity measurement (emulated, a CNOT ladder around one readout): 1 parity \
             measurement of up to 2 qubits; the ladders take 2 CNOTs"
        ),
        "{}",
        stdout
    );
    // Partial traces: one the blocks certify (|00>, one qubit dropped), one
    // they cannot (two CNOTs that undo each other still join the qubits),
    // which the simulator finds lossless and the mock QPU cannot check.
    let traces = "#! qubits 2\nildi r0, 0\nildi r1, 1\nqprep q2, zero\nqptrace q3, q2, r1\n\
                  qobserve h1, q3\nqprep q0, zero\nqhadm q0, q0, r1\nqcnot q0, q0, r0, r1\n\
                  qcnot q0, q0, r0, r1\nqptrace q1, q0, r1\nqobserve h0, q1\nhalt\n";
    let (status, stdout, stderr) = cli_on(traces, &["--resources"]);
    assert_eq!(status, Some(0), "{}", stderr);
    assert!(
        stdout.contains(
            "structure tracking (emulated, from the program alone): 2 partial traces, 1 \
             certified lossless by the tracked blocks; of the other 1, 1 lossless after all \
             (the blocks were coarser than the state), 0 not"
        ),
        "{}",
        stdout
    );
    let (status, stdout, stderr) = cli_on(traces, &["--resources", "--backend", "mock"]);
    assert_eq!(status, Some(0), "{}", stderr);
    assert!(
        stdout.contains(
            "structure tracking (emulated, from the program alone): 2 partial traces, 1 \
             certified lossless by the tracked blocks; the other 1 unchecked (no state to read)"
        ),
        "{}",
        stdout
    );
    // Teleportation with its corrections in the Pauli frame, then Ry(-1)
    // on the teleported Ry(1)|0>: the angle waits for the outcomes, which
    // the mock QPU fixes by postselection; without that rotation it needs
    // nothing.
    let teleport = "#! qubits 3\nildi r10, 0\nildi r11, 1\nildi r12, 2\nqprep q0, zero\n\
                    fldi f0, 1\nqrot q0, q0, r10, y, f0\nqhadm q0, q0, r12\n\
                    qcnot q0, q0, r11, r12\nqcnot q0, q0, r10, r11\nqhadm q0, q0, r11\n\
                    qmeas r6, q0, r10\nqmeas r7, q0, r11\nishl r6, r6, 2\nishl r7, r7, 2\n\
                    qframe q0, r7, r6\nfldi f1, 0\nfsub f1, f1, f0\n";
    let undo = "qrot q0, q0, r12, y, f1\n";
    let program = format!("{teleport}{undo}qmeas r0, q0, r12\nhalt\n");
    let (status, stdout, stderr) = cli_on(&program, &["--resources", "--seed", "1"]);
    assert_eq!(status, Some(0), "{}", stderr);
    assert!(
        stdout.contains(
            "pauli frame (emulated, corrections kept as bits): 1 correction recorded, 0 \
             measurement results corrected; 0 flushes before operations it cannot pass (0 \
             Pauli gates; 0 waiting for outcomes), 1 rotation whose angle waits for outcomes"
        ),
        "{}",
        stdout
    );
    let (status, stdout, stderr) =
        cli_on(&program, &["--resources", "--backend", "mock", "--seed", "1"]);
    assert_eq!(status, Some(0), "{}", stderr);
    assert!(
        stdout.contains("postselection (emulated feedback): 2 outcomes fixed at 0 for 1 use;"),
        "{}",
        stdout
    );
    let program = format!("{teleport}qmeas r0, q0, r12\nhalt\n");
    let (status, stdout, stderr) = cli_on(&program, &["--resources", "--backend", "mock"]);
    assert_eq!(status, Some(0), "{}", stderr);
    assert!(
        stdout.contains(
            "pauli frame (emulated, corrections kept as bits): 1 correction recorded, 0 \
             measurement results corrected; nothing it could not pass"
        ),
        "{}",
        stdout
    );
    let (status, stdout, stderr) = cli_on(gate, &["--resources", "--backend", "mock"]);
    assert_eq!(status, Some(0), "{}", stderr);
    assert!(
        stdout.contains(
            "decoherence monitor (none: the ideal monitor has no reading on this backend): 1 \
             quantum operation unmonitored"
        ),
        "{}",
        stdout
    );
}

/// `--monitor` and the config file's `monitor` choose the decoherence
/// monitor the fidelity threshold applies to; an unknown one is refused.
#[test]
fn the_decoherence_monitor_can_be_chosen() {
    // Preparing 6 qubits in |0>, each flipped with the profile's thermal
    // population 0.01, has an estimated success probability of
    // 0.99^6 = 0.94, under the default threshold 0.95: the predicted
    // monitor traps at the first operation after it, whatever the draw.
    let program = "qprep q0, zero\nildi r0, 63\nqhadm q0, q0, r0\nqobserve h0, q0\nhalt\n";
    let noisy = ["--noise", "superconducting", "--qubits", "6", "--seed", "1"];
    let run = |args: &[&str]| cli_on(program, args);
    let (status, _, stderr) = run(&[&noisy[..], &["--monitor", "predicted"]].concat());
    assert_eq!(status, Some(3), "{}", stderr);
    assert!(stderr.contains("QuantumError"), "{}", stderr);
    let (status, _, stderr) = cli(&["--monitor", "predicted"]);
    assert_eq!(status, Some(0), "noiseless: {}", stderr);
    let (status, _, stderr) = cli(&["--monitor", "exact"]);
    assert_ne!(status, Some(0));
    assert!(stderr.contains("Unknown decoherence monitor 'exact'"), "{}", stderr);

    let dir = std::env::temp_dir().join(format!("cqam-run-monitor-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let config = |text: &str| {
        let path = dir.join(format!("c{}.toml", CALLS.fetch_add(1, Ordering::Relaxed)));
        std::fs::write(&path, text).unwrap();
        path.to_str().unwrap().to_string()
    };
    let predicted = config("monitor = \"predicted\"\n");
    let (status, _, stderr) = run(&[&noisy[..], &["--config", &predicted]].concat());
    assert_eq!(status, Some(3), "{}", stderr);
    // At 0.9 the estimate (0.94) passes, but the density matrix's purity
    // (0.98^6 = 0.89) does not: the command line overrides the file.
    let lenient = config("monitor = \"predicted\"\nfidelity_threshold = 0.9\n");
    let (status, _, stderr) = run(&[&noisy[..], &["--config", &lenient]].concat());
    assert_eq!(status, Some(0), "{}", stderr);
    let (status, _, stderr) =
        run(&[&noisy[..], &["--config", &lenient, "--monitor", "ideal"]].concat());
    assert_eq!(status, Some(3), "{}", stderr);
    let (status, _, stderr) = cli(&["--config", &config("monitor = \"exact\"\n")]);
    assert_ne!(status, Some(0));
    assert!(stderr.contains("Unknown decoherence monitor 'exact'"), "{}", stderr);
}

/// A program's pragmas override the config file's defaults; the command
/// line overrides both.
#[test]
fn a_pragma_overrides_the_config_file() {
    let dir = std::env::temp_dir().join(format!("cqam-run-pragma-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let config = dir.join("defaults.toml");
    std::fs::write(&config, "default_qubits = 3\ndefault_threads = 3\n").unwrap();
    let run = |source: &str, args: &[&str]| {
        let path = dir.join(format!("p{}.cqam", CALLS.fetch_add(1, Ordering::Relaxed)));
        std::fs::write(&path, source).unwrap();
        let out = Command::new(env!("CARGO_BIN_EXE_cqam-run"))
            .arg(&path)
            .args(["--print-final-state", "--config", config.to_str().unwrap()])
            .args(args)
            .output()
            .unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        let stdout = String::from_utf8_lossy(&out.stdout).to_string();
        let reg = |r: &str| {
            stdout.lines().find(|l| l.trim_start().starts_with(r)).map(str::trim).map(String::from)
        };
        (reg("R 1 ="), reg("R 2 ="))
    };
    let both = "#! qubits 4\n#! threads 2\niqcfg r1\niccfg r2\nhalt\n";
    let neither = "iqcfg r1\niccfg r2\nhalt\n";
    let some = |r: &str, n: u32| Some(format!("{r} = {n}"));
    assert_eq!(run(both, &[]), (some("R 1", 4), some("R 2", 2)));
    assert_eq!(run(neither, &[]), (some("R 1", 3), some("R 2", 3)));
    assert_eq!(run(both, &["--qubits", "5", "--threads", "6"]), (some("R 1", 5), some("R 2", 6)));
}

/// Shot mode is the simulator's: on a QPU `--shots` does nothing, and the
/// warning says so.
#[test]
fn shots_have_no_effect_on_a_qpu() {
    let (status, stdout, stderr) =
        cli(&["--backend", "mock", "--shots", "50", "--seed", "1", "--print-final-state"]);
    assert_eq!(status, Some(0), "{stderr}");
    assert!(stderr.contains("warning: --shots has no effect with QPU backends"), "{stderr}");
    assert!(stdout.contains("H0 = Dist"), "{stdout}");
}

/// A QPU's distribution is measured frequencies, which print_hist does not
/// call exact.
#[test]
fn print_hist_calls_a_qpus_distribution_measured() {
    let program = "qprep q0, uniform\nqobserve h0, q0\necall print_hist\nhalt\n";
    let (status, stdout, stderr) = cli_on(program, &["--seed", "1"]);
    assert_eq!(status, Some(0), "{stderr}");
    assert!(stdout.contains("H0 (exact, 4 outcomes):"), "{stdout}");
    let (status, stdout, stderr) = cli_on(program, &["--backend", "mock", "--seed", "1"]);
    assert_eq!(status, Some(0), "{stderr}");
    assert!(stdout.contains("H0 (measured, 4 outcomes):"), "{stdout}");
}

/// On a QPU, print_hist's standard errors (mode 4) divide by the shots the
/// distribution came from, which the program need not give: all of a
/// budget the estimates did not converge within, fewer when they did. An
/// `r2` above 0 overrides them, and a JSON record carries them.
#[test]
fn print_hist_mode_4_knows_a_qpus_shots() {
    let program = |r2: i64| {
        format!(
            "#! qubits 2\nqprep q0, bell\nqobserve h0, q0\nildi r0, 0\nildi r1, 4\n\
             ildi r2, {r2}\necall print_hist\nhalt\n"
        )
    };
    let mock = ["--backend", "mock", "--seed", "1"];
    // 500 shots leave a 50/50 split unconverged: the whole budget ran.
    let (status, stdout, stderr) =
        cli_on(&program(0), &[&mock[..], &["--qpu-shots", "500"]].concat());
    assert_eq!(status, Some(0), "{stderr}");
    assert!(stdout.starts_with("H0 (500 shots, 2 outcomes):\n"), "{stdout}");
    // The default budget (8192) outlasts convergence: the error is that of
    // the shots that ran.
    let (status, stdout, stderr) = cli_on(&program(0), &mock);
    assert_eq!(status, Some(0), "{stderr}");
    let shots: f64 = stdout
        .strip_prefix("H0 (")
        .and_then(|rest| rest.split(' ').next())
        .and_then(|n| n.parse().ok())
        .unwrap_or_else(|| panic!("{stdout}"));
    assert!(100.0 < shots && shots < 8192.0, "{stdout}");
    let row = stdout.lines().nth(1).unwrap();
    let numbers: Vec<f64> =
        row.split([':', '±']).skip(1).map(|x| x.trim().parse().unwrap()).collect();
    let p = numbers[0];
    assert!((numbers[1] - (p * (1.0 - p) / shots).sqrt()).abs() < 1e-6, "{stdout}");
    // r2 gives another count.
    let (status, stdout, stderr) = cli_on(&program(1000), &mock);
    assert_eq!(status, Some(0), "{stderr}");
    assert!(stdout.starts_with("H0 (1000 shots, 2 outcomes):\n"), "{stdout}");
    // The record of a measured distribution holds its shots.
    let jsonl = [&mock[..], &["--qpu-shots", "500", "--output", "jsonl"]].concat();
    let (status, stdout, stderr) = cli_on(&program(0), &jsonl);
    assert_eq!(status, Some(0), "{stderr}");
    assert!(
        stdout.contains("{\"h\":0,\"exact\":false,\"shots\":500,\"probabilities\":"),
        "{stdout}"
    );
}

/// Output to a pipe whose reader has gone (`cqam-run ... | head`) ends the
/// run as it ends cat's, by SIGPIPE (13 on Linux and macOS): no panic.
#[cfg(unix)]
#[test]
fn a_closed_pipe_ends_the_run_quietly() {
    use std::os::unix::process::ExitStatusExt;
    let dir = std::env::temp_dir().join(format!("cqam-run-pipe-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("hello.cqam");
    let program = ".data\nmsg:\n    .ascii \"hello\\n\"\n.code\n    ildi r0, @msg\n    \
                   ildi r1, @msg.strlen\n    ecall print_str\n    halt\n";
    std::fs::write(&path, program).unwrap();
    let (reader, writer) = std::io::pipe().unwrap();
    drop(reader);
    let out =
        Command::new(env!("CARGO_BIN_EXE_cqam-run")).arg(&path).stdout(writer).output().unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.signal(), Some(13), "{:?}: {stderr}", out.status);
    assert!(!stderr.contains("panicked"), "{stderr}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A program that ends with `ecall exit` sets cqam-run's exit status.
#[test]
fn ecall_exit_sets_the_exit_status() {
    let (status, stdout, stderr) = cli_on("ildi r0, 9\necall exit\necall print_int\nhalt\n", &[]);
    assert_eq!(status, Some(9), "{stderr}");
    assert!(!stdout.contains('9'), "nothing runs after it: {stdout}");
    let (status, _, stderr) = cli_on("ildi r0, 0\necall exit\n", &[]);
    assert_eq!(status, Some(0), "{stderr}");
}

/// A QPU's state cannot be read: `ecall dump_state` is an error there.
#[test]
fn dump_state_is_refused_on_a_qpu() {
    let program =
        "#! qubits 1\nqprep q0, zero\nildi r0, 0\necall dump_state\nqobserve h0, q0\nhalt\n";
    let (status, _, stderr) = cli_on(program, &["--backend", "mock"]);
    assert_eq!(status, Some(1), "{stderr}");
    assert!(stderr.contains("dump_state runs on the simulator"), "{stderr}");
}

/// `--output jsonl`: a JSON record a line on stdout for each `ecall`, and
/// the reports on stderr.
#[test]
fn jsonl_output_gives_each_ecall_a_record() {
    let program = "#! qubits 2\n.data\nf:\n    .ascii \"x=%d\\n\"\ne:\n    .ascii \"\\\"warn\\\"\\t\\n\"\n.code\n\
                   ildi r1, 1\nildi r0, 0\nqprep q0, zero\nqhadm q0, q0, r1\nqcnot q0, q0, r0, r1\n\
                   qobserve h0, q0\nildi r1, 0\necall print_hist\nildi r2, 5\nildi r0, @f\n\
                   ildi r1, @f.strlen\necall print_str\nildi r0, @e\nildi r1, @e.strlen\n\
                   ecall eprint_str\nhalt\n";
    let (status, stdout, stderr) = cli_on(program, &["--output", "jsonl", "--print-final-state"]);
    assert_eq!(status, Some(0), "{stderr}");
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 3, "{stdout}");
    assert!(
        lines[0].starts_with(
            "{\"cycle\":8,\"thread\":0,\"proc\":\"print_hist\",\"stream\":\"stdout\",\
             \"text\":\"H0 (exact, 2 outcomes):\\n  |00> : 0.500000\\n  |11> : 0.500000\\n\",\
             \"hist\":[{\"h\":0,\"exact\":true,\"probabilities\":[[0,0.5"
        ),
        "{}",
        lines[0]
    );
    assert_eq!(
        lines[1],
        "{\"cycle\":12,\"thread\":0,\"proc\":\"print_str\",\"stream\":\"stdout\",\"text\":\"x=5\\n\"}"
    );
    assert_eq!(
        lines[2],
        "{\"cycle\":15,\"thread\":0,\"proc\":\"eprint_str\",\"stream\":\"stderr\",\
         \"text\":\"\\\"warn\\\"\\t\\n\"}"
    );
    assert!(stderr.contains("=== Integer Registers (non-zero) ==="), "{stderr}");
}
