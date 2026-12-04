//! The simulation engine is chosen by configuration (`engine`, or
//! `--engine`): "cpu" by default, "wgpu" with the `gpu` feature.

use cqam_core::error::CqamError;
use cqam_core::parser::{PrivateSection, SharedSection, parse_program};
use cqam_run::runner::run_program_with_data;
use cqam_run::shot::RunResult;
use cqam_run::simconfig::SimConfig;

fn run(src: &str, config: &SimConfig) -> Result<RunResult, CqamError> {
    run_parsed(src, config)
}

/// The error a run fails with.
fn error(src: &str, config: &SimConfig) -> CqamError {
    match run_parsed(src, config) {
        Ok(_) => panic!("the run succeeded"),
        Err(e) => e,
    }
}

fn run_parsed(src: &str, config: &SimConfig) -> Result<RunResult, CqamError> {
    let parsed = parse_program(src).unwrap();
    run_program_with_data(
        parsed.instructions,
        config,
        &parsed.metadata,
        &parsed.data_section,
        &SharedSection::default(),
        &PrivateSection::default(),
    )
}

fn with_engine(engine: &str) -> SimConfig {
    SimConfig {
        engine: Some(engine.to_string()),
        rng_seed: Some(7),
        max_cycles: Some(1_000_000),
        ..SimConfig::default()
    }
}

const PROGRAM: &str = "qprep q0, uniform\nqmeas r0, q0, r1\nhalt\n";

#[test]
fn unknown_engines_are_configuration_errors() {
    let err = error(PROGRAM, &with_engine("tpu"));
    assert!(matches!(&err, CqamError::ConfigError(m) if m.contains("cpu, wgpu")), "{:?}", err);
    assert!(run(PROGRAM, &with_engine("cpu")).is_ok());
}

#[cfg(not(feature = "gpu"))]
#[test]
fn the_gpu_engine_needs_the_gpu_feature() {
    let err = error(PROGRAM, &with_engine("wgpu"));
    assert!(matches!(&err, CqamError::ConfigError(m) if m.contains("--features gpu")), "{:?}", err);
}

/// Every basic example gives the same classical registers on both engines
/// with one seed: integers exactly, floats to f32 rounding.
#[cfg(feature = "gpu")]
#[test]
fn examples_run_alike_on_both_engines() {
    if let Err(e) = cqam_sim::engine::WgpuEngine::new() {
        eprintln!("skipped: {}", e);
        return;
    }
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../examples/basic");
    let mut paths: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "cqam"))
        // Written for QPU backends.
        .filter(|p| !p.to_string_lossy().contains("_ionq"))
        .collect();
    paths.sort();
    assert!(paths.len() > 10);
    for path in paths {
        let src = std::fs::read_to_string(&path).unwrap();
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        let cpu = run(&src, &with_engine("cpu")).unwrap_or_else(|e| panic!("{}: {}", name, e));
        let gpu = run(&src, &with_engine("wgpu")).unwrap_or_else(|e| panic!("{}: {}", name, e));
        let (c, g) = (cpu.ctx(), gpu.ctx());
        for r in 0..16u8 {
            assert_eq!(g.iregs.get(r).unwrap(), c.iregs.get(r).unwrap(), "{}: r{}", name, r);
            let (x, y) = (g.fregs.get(r).unwrap(), c.fregs.get(r).unwrap());
            assert!(
                (x - y).abs() <= 1e-3 * y.abs().max(1.0) || (x.is_nan() && y.is_nan()),
                "{}: f{}: gpu {} cpu {}",
                name,
                r,
                x,
                y
            );
        }
    }
}

/// Run the binary on `PROGRAM` with `args`: (exit status, stderr).
fn cli(args: &[&str]) -> (Option<i32>, String) {
    let dir = std::env::temp_dir().join(format!("cqam-run-engine-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("measure.cqam");
    std::fs::write(&path, PROGRAM).unwrap();
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_cqam-run"))
        .arg(&path)
        .args(args)
        .output()
        .unwrap();
    (out.status.code(), String::from_utf8_lossy(&out.stderr).to_string())
}

#[test]
fn the_engine_flag_reaches_the_configuration() {
    let (status, stderr) = cli(&["--engine", "tpu"]);
    assert_eq!(status, Some(1));
    assert!(stderr.contains("unknown engine: 'tpu'"), "{}", stderr);
    let (status, stderr) = cli(&["--engine", "cpu"]);
    assert_eq!(status, Some(0), "{}", stderr);
    let (_, stderr) = cli(&["--engine"]);
    assert!(stderr.contains("--engine requires"), "{}", stderr);
}

#[test]
fn the_engine_flag_warns_with_a_qpu_backend() {
    let (status, stderr) = cli(&["--engine", "wgpu", "--backend", "mock"]);
    assert_eq!(status, Some(0), "{}", stderr);
    assert!(stderr.contains("--engine has no effect with QPU backends"), "{}", stderr);
    let (_, stderr) = cli(&["--engine", "cpu", "--backend", "mock"]);
    assert!(!stderr.contains("--engine"), "{}", stderr);
}

/// A random section ending in an observation: with shots, each replay
/// draws from the observed distribution.
#[cfg(feature = "gpu")]
const OBSERVED: &str = "#! qubits 6\nildi r1, 2\nqprep q0, uniform\nqmeas r2, q0, r1\n\
    qobserve h0, q0\nhreduce meant, h0, f0\nhreduce varnc, h0, f1\nhreduce modev, h0, r3\nhalt\n";

/// Device distributions are read back before a run returns, and shot
/// histograms drawn from them match the CPU's under one seed.
#[cfg(feature = "gpu")]
#[test]
fn observed_distributions_come_back_as_on_the_cpu() {
    use cqam_core::register::HybridValue;
    if cqam_sim::engine::WgpuEngine::new().is_err() {
        return;
    }
    let cpu = run(OBSERVED, &with_engine("cpu")).unwrap_or_else(|e| panic!("{}", e));
    let gpu = run(OBSERVED, &with_engine("wgpu")).unwrap_or_else(|e| panic!("{}", e));
    let (c, g) = (cpu.ctx(), gpu.ctx());
    let (HybridValue::Dist(dc), HybridValue::Dist(dg)) =
        (c.hregs.get(0).unwrap(), g.hregs.get(0).unwrap())
    else {
        panic!("{:?}", g.hregs.get(0))
    };
    assert_eq!(
        dg.iter().map(|x| x.0).collect::<Vec<_>>(),
        dc.iter().map(|x| x.0).collect::<Vec<_>>()
    );
    for r in 0..2 {
        assert!((g.fregs.get(r).unwrap() - c.fregs.get(r).unwrap()).abs() < 1e-3, "f{}", r);
    }
    assert_eq!(g.iregs.get(3).unwrap(), c.iregs.get(3).unwrap());

    let shots = |engine: &str| SimConfig { shots: Some(300), ..with_engine(engine) };
    let cpu = run(OBSERVED, &shots("cpu")).unwrap_or_else(|e| panic!("{}", e));
    let gpu = run(OBSERVED, &shots("wgpu")).unwrap_or_else(|e| panic!("{}", e));
    let (HybridValue::Hist(hc), HybridValue::Hist(hg)) =
        (cpu.ctx().hregs.get(0).unwrap(), gpu.ctx().hregs.get(0).unwrap())
    else {
        panic!("{:?}", gpu.ctx().hregs.get(0))
    };
    assert_eq!(hg, hc);
    assert!(hc.num_outcomes() > 10);
}
