//! The simulation engine is chosen by configuration (`engine`, or
//! `--engine`): "cpu" by default, "wgpu" with the `gpu` feature.

use cqam_core::error::CqamError;
use cqam_core::parser::{SharedSection, parse_program};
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
    )
}

/// A noisy configuration with noise method `method`.
fn with_noise_method(method: Option<&str>) -> SimConfig {
    SimConfig {
        noise_model: Some("superconducting".to_string()),
        noise_method: method.map(str::to_string),
        rng_seed: Some(7),
        ..SimConfig::default()
    }
}

#[test]
fn an_unknown_noise_method_is_an_error() {
    // It used to print a warning and choose a method itself.
    let e = error("#! qubits 2\nqprep q0, zero\nhalt\n", &with_noise_method(Some("trajectry")));
    assert!(matches!(&e, CqamError::ConfigError(m) if m.contains("'trajectry'")), "{}", e);
}

#[test]
fn the_auto_noise_method_is_the_default_choice() {
    use cqam_sim::noise::NoiseMethod::{DensityMatrix, Trajectory};
    for method in [None, Some("auto")] {
        let config = with_noise_method(method);
        assert_eq!(config.noise_method_for(12), Ok(Some(DensityMatrix)), "{:?}", method);
        assert_eq!(config.noise_method_for(13), Ok(Some(Trajectory)), "{:?}", method);
        // Shots allow smaller density matrices than a single run.
        let shots = SimConfig { shots: Some(100), ..config };
        assert_eq!(shots.noise_method_for(10), Ok(Some(DensityMatrix)), "{:?}", method);
        assert_eq!(shots.noise_method_for(11), Ok(Some(Trajectory)), "{:?}", method);
    }
    assert_eq!(with_noise_method(Some("dm")).noise_method_for(20), Ok(Some(DensityMatrix)));
    assert_eq!(SimConfig::default().noise_method_for(2), Ok(None), "no noise");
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

#[test]
fn unknown_precisions_are_configuration_errors() {
    let config = SimConfig { precision: Some("f16".to_string()), ..with_engine("cpu") };
    let err = error(PROGRAM, &config);
    assert!(matches!(&err, CqamError::ConfigError(m) if m.contains("f32, df64, f64")), "{:?}", err);
}

/// The CPU engine computes in f64: it takes that precision, and no other.
#[test]
fn the_cpu_engine_computes_in_f64() {
    let config = |p: &str| SimConfig { precision: Some(p.to_string()), ..with_engine("cpu") };
    assert!(run(PROGRAM, &config("f64")).is_ok());
    for p in ["f32", "df64"] {
        let err = error(PROGRAM, &config(p));
        assert!(
            matches!(&err, CqamError::ConfigError(m) if m.contains("--engine wgpu")),
            "{}: {:?}",
            p,
            err
        );
    }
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

/// Each call writes its own file: tests run in parallel, and rewriting a
/// shared one truncates it under a cqam-run another test started, which
/// then runs an empty program.
static CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Run the binary on `PROGRAM` with `args`: (exit status, stderr).
fn cli(args: &[&str]) -> (Option<i32>, String) {
    let dir = std::env::temp_dir().join(format!("cqam-run-engine-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let call = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!("measure-{call}.cqam"));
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
    let (status, stderr) = cli(&["--engine"]);
    assert_eq!(status, Some(2));
    assert!(stderr.contains("a value is required for '--engine"), "{}", stderr);
}

#[test]
fn the_precision_flag_reaches_the_configuration() {
    let (status, stderr) = cli(&["--precision", "f16"]);
    assert_eq!(status, Some(1));
    assert!(stderr.contains("unknown precision: 'f16'"), "{}", stderr);
    let (status, stderr) = cli(&["--precision", "df64"]);
    assert_eq!(status, Some(1));
    assert!(stderr.contains("needs --engine wgpu"), "{}", stderr);
    let (status, stderr) = cli(&["--precision"]);
    assert_eq!(status, Some(2));
    assert!(stderr.contains("a value is required for '--precision"), "{}", stderr);
    let (status, stderr) = cli(&["--precision", "df64", "--backend", "mock"]);
    assert_eq!(status, Some(0), "{}", stderr);
    assert!(stderr.contains("--precision has no effect with QPU backends"), "{}", stderr);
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

/// The precision reaches the GPU engine: in df64 a run's observed
/// distribution, mean and variance match the CPU's to double precision,
/// which f32 does not. Native f64 runs where the adapter has it, and
/// elsewhere fails with a message naming the alternatives.
#[cfg(feature = "gpu")]
#[test]
fn the_precision_reaches_the_gpu_engine() {
    use cqam_core::register::HybridValue;
    if cqam_sim::engine::WgpuEngine::new().is_err() {
        return;
    }
    let at = |p: &str| SimConfig { precision: Some(p.to_string()), ..with_engine("wgpu") };
    let cpu = run(OBSERVED, &with_engine("cpu")).unwrap_or_else(|e| panic!("{}", e));
    // The largest difference from the CPU in H0's probabilities and in f0, f1.
    let diff = |result: &RunResult| -> f64 {
        let (c, g) = (cpu.ctx(), result.ctx());
        let (HybridValue::Dist(dc), HybridValue::Dist(dg)) =
            (c.hregs.get(0).unwrap(), g.hregs.get(0).unwrap())
        else {
            panic!("{:?}", g.hregs.get(0))
        };
        assert_eq!(dg.len(), dc.len());
        let probs = dg.iter().zip(dc).map(|(a, b)| (a.1 - b.1).abs());
        let floats = (0..2).map(|r| (g.fregs.get(r).unwrap() - c.fregs.get(r).unwrap()).abs());
        probs.chain(floats).fold(0.0, f64::max)
    };
    let f32 = run(OBSERVED, &at("f32")).unwrap_or_else(|e| panic!("{}", e));
    let df64 = run(OBSERVED, &at("df64")).unwrap_or_else(|e| panic!("{}", e));
    assert!(diff(&df64) < 1e-11, "df64: {:e}", diff(&df64));
    assert!(diff(&f32) > 1e-9, "f32: {:e}", diff(&f32));
    match cqam_sim::engine::WgpuEngine::with_precision(cqam_core::quantum_backend::Precision::F64) {
        Ok(_) => {
            let f64 = run(OBSERVED, &at("f64")).unwrap_or_else(|e| panic!("{}", e));
            assert!(diff(&f64) < 1e-12, "f64: {:e}", diff(&f64));
        }
        Err(_) => {
            let err = error(OBSERVED, &at("f64"));
            assert!(
                matches!(&err, CqamError::ConfigError(m) if m.contains("SHADER_F64")),
                "{:?}",
                err
            );
        }
    }
}
