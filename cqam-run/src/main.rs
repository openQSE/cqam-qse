//! `cqam-run` -- command-line runner for CQAM programs.
//!
//! Loads a `.cqam` source file or `.cqb` binary, optionally a TOML
//! simulator configuration, executes the program on the [`cqam_vm`]
//! execution engine, and optionally prints a final-state report.
//! `cqam-run --help` lists the options; the simulation ones are
//! [`SimArgs`], shared with `cqam-dbg`.

use clap::Parser;
use cqam_qpu::traits::ConvergenceCriterion;
use cqam_run::cli::SimArgs;
use cqam_run::loader::load_program;
use cqam_run::report::{
    EXIT_CYCLE_LIMIT, EXIT_UNHANDLED_TRAP, describe_early_stop, describe_unhandled_trap, gap_lines,
    unhandled_trap_hint, write_report,
};
use cqam_run::runner::run_program_with_data;
use cqam_run::shot::EarlyStop;
use cqam_run::simconfig::{BackendChoice, DEFAULT_MOCK_QPU_SHOTS, DEFAULT_QPU_SHOTS};
use std::process;

/// Execute a CQAM program.
#[derive(Parser)]
#[command(version, about, after_help = exit_status_help())]
struct RunArgs {
    /// The program: CQAM source (.cqam) or binary (.cqb)
    #[arg(value_name = "FILE")]
    input: String,

    #[command(flatten)]
    sim: SimArgs,

    /// Default thread count for HFORK, 1-256 (overrides `#! threads`)
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u16).range(1..=256))]
    threads: Option<u16>,

    /// Number of shots for QPU-realistic sampling
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u32).range(1..))]
    shots: Option<u32>,

    /// Qubits a gate does not act on decay for its duration
    #[arg(long)]
    idle_noise: bool,

    /// Simulation engine: cpu (f64), wgpu (GPU) [default: cpu]
    #[arg(long, value_name = "ENGINE")]
    engine: Option<String>,

    /// wgpu arithmetic: f32, df64 (emulated double), f64 [default: f32]
    #[arg(long, value_name = "P")]
    precision: Option<String>,

    /// Dump all non-zero registers and memory after execution
    #[arg(long = "print-final-state")]
    print_state: bool,

    /// Print the Program State Word
    #[arg(long, alias = "psw-report")]
    psw: bool,

    /// Print cumulative resource usage counters
    #[arg(long, alias = "resource-usage")]
    resources: bool,

    /// Print config and execution summary
    #[arg(long)]
    verbose: bool,

    /// Output: text, or jsonl for each ecall's output as a JSON record a line (reports go to stderr)
    #[arg(long, value_name = "FORMAT", value_parser = ["text", "jsonl"], default_value = "text")]
    output: String,

    /// Backend [default: simulation]
    #[arg(long, value_name = "BACKEND", value_parser = ["simulation", "mock", "ibm", "ionq", "iqm"])]
    backend: Option<String>,

    #[arg(
        long,
        value_name = "N",
        value_parser = clap::value_parser!(u32).range(1..),
        help = format!(
            "Shot budget of each QPU observation (default: {}; mock: {})",
            DEFAULT_QPU_SHOTS, DEFAULT_MOCK_QPU_SHOTS
        )
    )]
    qpu_shots: Option<u32>,

    /// Probability that all estimates are within the error at once, 0.0-1.0 [default: 0.95]
    #[arg(long, value_name = "F", value_parser = parse_confidence)]
    qpu_confidence: Option<f64>,

    /// Largest error allowed in each estimated probability, above 0 [default: 0.02]
    #[arg(long, value_name = "E", value_parser = parse_error)]
    qpu_error: Option<f64>,

    /// Fewest shots per QPU job, and the first job's [default: 100]
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u32).range(1..))]
    qpu_min_batch: Option<u32>,

    /// Most shots per QPU job [default: 1000, or the minimum if larger]
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u32).range(1..))]
    qpu_max_batch: Option<u32>,

    /// QPU device name (provider-specific)
    #[arg(long, value_name = "NAME")]
    qpu_device: Option<String>,

    /// IBM Quantum API token
    #[arg(long, value_name = "TOKEN")]
    ibm_token: Option<String>,

    /// Qiskit transpiler optimization level, 0-3 [default: 1]
    #[arg(long, value_name = "N")]
    ibm_optimization_level: Option<u8>,

    /// IonQ Cloud API key (or set IONQ_API_KEY)
    #[arg(long, value_name = "KEY")]
    ionq_api_key: Option<String>,

    /// IQM Server URL (or set IQM_SERVER_URL)
    #[arg(long, value_name = "URL")]
    iqm_server_url: Option<String>,

    /// IQM bearer token (or set IQM_TOKEN)
    #[arg(long, value_name = "TOKEN")]
    iqm_token: Option<String>,

    /// Job polling timeout in seconds (default: ibm 1800, ionq and iqm 14400)
    #[arg(long, value_name = "SECS")]
    qpu_timeout: Option<u64>,
}

/// The exit statuses, after the options in `--help`.
fn exit_status_help() -> String {
    format!(
        "Exit status: 0 on success, 1 on errors, 2 for a bad command line, {} when a\n\
         trap with no handler (QuantumError, Arithmetic, SyncFailure) halted the\n\
         program, {} when the cycle limit (--max-cycles) stopped it. A program that\n\
         ended with `ecall exit` exits with the status it set (0-255) otherwise.",
        EXIT_UNHANDLED_TRAP, EXIT_CYCLE_LIMIT
    )
}

/// A `--qpu-confidence` value, in [0, 1].
fn parse_confidence(text: &str) -> Result<f64, String> {
    match text.parse::<f64>() {
        Ok(f) if (0.0..=1.0).contains(&f) => Ok(f),
        _ => Err("expected a number between 0.0 and 1.0".to_string()),
    }
}

/// A `--qpu-error` value: positive and finite.
fn parse_error(text: &str) -> Result<f64, String> {
    match text.parse::<f64>() {
        Ok(e) if e.is_finite() && e > 0.0 => Ok(e),
        _ => Err("expected a number above 0".to_string()),
    }
}

/// The QPU convergence criterion the options give, defaults filled in.
fn convergence(cli: &RunArgs) -> ConvergenceCriterion {
    let defaults = ConvergenceCriterion::default();
    let min_batch_size = cli.qpu_min_batch.unwrap_or(defaults.min_batch_size);
    ConvergenceCriterion {
        confidence: cli.qpu_confidence.unwrap_or(defaults.confidence),
        max_error: cli.qpu_error.unwrap_or(defaults.max_error),
        min_batch_size,
        // A larger minimum raises the default maximum with it.
        max_batch_size: cli.qpu_max_batch.unwrap_or(defaults.max_batch_size.max(min_batch_size)),
        target: None,
    }
}

fn main() {
    // A reader that closes the pipe (`cqam-run ... | head`) ends the process,
    // as it does cat's, instead of the next write failing or panicking.
    #[cfg(unix)]
    // SAFETY: restores SIGPIPE's default action; no other thread runs yet.
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_DFL);
    }
    env_logger::init();

    let cli = RunArgs::parse();

    // The config file, overridden by the simulation options.
    let mut config = match cli.sim.config() {
        Ok(config) => config,
        Err(e) => {
            eprintln!("Error: {}", e);
            process::exit(1);
        }
    };

    // Overrides only cqam-run takes.
    if cli.idle_noise {
        config.idle_noise = true;
    }
    if let Some(n) = cli.threads {
        config.default_threads = Some(n);
    }
    if let Some(n) = cli.shots {
        config.shots = Some(n);
    }
    if let Some(ref engine) = cli.engine {
        config.engine = Some(engine.clone());
    }
    if let Some(ref precision) = cli.precision {
        config.precision = Some(precision.clone());
    }
    config.json_output = cli.output == "jsonl";

    // The backend: the simulator, or a QPU provider.
    let convergence = convergence(&cli);
    if let Err(e) = convergence.validate() {
        eprintln!("Error: {}", e);
        process::exit(1);
    }
    config.backend = Some(match cli.backend.as_deref() {
        None | Some("simulation") => BackendChoice::Simulation,
        Some(provider) => BackendChoice::Qpu {
            provider: provider.to_string(),
            device: cli.qpu_device.clone(),
            shot_budget: cli.qpu_shots.unwrap_or(if provider == "mock" {
                DEFAULT_MOCK_QPU_SHOTS
            } else {
                DEFAULT_QPU_SHOTS
            }),
            convergence,
        },
    });

    // Wire backend-specific CLI args into SimConfig
    if let Some(ref token) = cli.ibm_token {
        config.ibm_token = Some(token.as_str().into());
    }
    if let Some(level) = cli.ibm_optimization_level {
        if level > 3 {
            eprintln!("warning: --ibm-optimization-level {} clamped to 3", level);
        }
        config.ibm_optimization_level = Some(level.min(3));
    }
    if let Some(ref key) = cli.ionq_api_key {
        config.ionq_api_key = Some(key.as_str().into());
    }
    if let Some(ref url) = cli.iqm_server_url {
        config.iqm_server_url = Some(url.clone());
    }
    if let Some(ref token) = cli.iqm_token {
        config.iqm_token = Some(token.as_str().into());
    }
    if let Some(secs) = cli.qpu_timeout {
        config.qpu_timeout = Some(secs);
    }

    // Incompatible-flag validation for QPU backends
    if !matches!(config.backend_choice(), BackendChoice::Simulation) {
        if config.noise_model.is_some() && config.noise_model.as_deref() != Some("none") {
            eprintln!(
                "Error: --noise is not compatible with QPU backends. \
                       Noise injection is simulation-only."
            );
            process::exit(1);
        }
        if config.noise_method.is_some() {
            eprintln!(
                "Error: --noise-method is not compatible with QPU backends. \
                       Noise injection is simulation-only."
            );
            process::exit(1);
        }
        if config.force_density_matrix {
            eprintln!(
                "warning: --density-matrix has no effect with QPU backends \
                       (QPU mode has no density-matrix representation)."
            );
        }
        if config.engine.as_deref().is_some_and(|e| e != "cpu") {
            eprintln!(
                "warning: --engine has no effect with QPU backends (it selects a simulator)."
            );
        }
        if config.precision.is_some() {
            eprintln!(
                "warning: --precision has no effect with QPU backends (it sets the simulator's \
                 arithmetic)."
            );
        }
        if config.shots.is_some() {
            eprintln!(
                "warning: --shots has no effect with QPU backends (shot mode samples the \
                 simulator); --qpu-shots sets each observation's shot budget."
            );
        }
    }

    // D-03: warn if --noise-method given without --noise
    if matches!(config.backend_choice(), BackendChoice::Simulation)
        && config.noise_method.is_some()
        && (config.noise_model.is_none() || config.noise_model.as_deref() == Some("none"))
    {
        eprintln!("warning: --noise-method has no effect without --noise <model>");
    }
    if matches!(config.backend_choice(), BackendChoice::Simulation)
        && config.idle_noise
        && (config.noise_model.is_none() || config.noise_model.as_deref() == Some("none"))
    {
        eprintln!("warning: --idle-noise has no effect without --noise <model>");
    }

    if cli.verbose {
        // Credentials show as "***" (see Secret).
        eprintln!("Config: {:?}", config);
    }

    let parsed = match load_program(&cli.input) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("Error: {}", e);
            process::exit(1);
        }
    };

    for warning in &parsed.warnings {
        eprintln!("warning: {}: {}", cli.input, warning);
    }

    if cli.verbose {
        eprintln!("Loaded {} instructions from {}", parsed.instructions.len(), cli.input);
    }

    let result = match run_program_with_data(
        parsed.instructions,
        &config,
        &parsed.metadata,
        &parsed.data_section,
        &parsed.shared_section,
    ) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("Runtime error: {}", e);
            process::exit(1);
        }
    };

    if cli.verbose {
        let ctx = result.ctx();
        eprintln!("Execution complete (PC={}, halted={})", ctx.pc, ctx.psw.trap_halt);
        // The caches the run looked anything up in.
        for cache in result.caches.iter().filter(|c| c.stats.hits + c.stats.misses > 0) {
            let detail = cache.detail.as_deref().map(|d| format!("; {d}")).unwrap_or_default();
            let off = if config.no_cache { " (off: --no-cache)" } else { "" };
            eprintln!("Cache of {}{}: {}{}", cache.name, off, cache.stats, detail);
        }
    }

    // The reports: on stdout, unless it carries JSON records.
    let mut out: Box<dyn std::io::Write> =
        if config.json_output { Box::new(std::io::stderr()) } else { Box::new(std::io::stdout()) };
    let report = write_report(&mut out, &result, cli.print_state, cli.psw, cli.resources);
    let mut gaps = || -> std::io::Result<()> {
        if cli.resources {
            let feedback = matches!(config.backend_choice(), BackendChoice::Simulation);
            writeln!(out, "\n=== Hardware Gaps ===")?;
            for line in gap_lines(result.ctx(), feedback) {
                writeln!(out, "{}", line)?;
            }
        }
        Ok(())
    };
    // A closed pipe ends the reports, as it would println!'s output.
    let _ = report.and_then(|()| gaps());
    for note in &result.notes {
        eprintln!("note: {}", note);
    }

    // A trap with no handler halts the program (CQAM semantics); say so,
    // and exit with a distinct status so scripts notice.
    let ctx = result.ctx();
    if !ctx.unhandled_traps.is_empty() {
        let mut hinted = Vec::new();
        for trap in &ctx.unhandled_traps {
            // In shot mode, say which shot halted.
            let line = match &result.stop {
                Some(stop @ EarlyStop::ShotHalted { trap: Some(t), .. }) if t == trap => {
                    describe_early_stop(stop)
                }
                _ => describe_unhandled_trap(trap),
            };
            eprintln!("error: {}", line);
            if !hinted.contains(&trap.trap) {
                eprintln!(
                    "  {}",
                    unhandled_trap_hint(&trap.trap, ctx.config.min_purity, ctx.config.monitor)
                );
                hinted.push(trap.trap.clone());
            }
        }
        process::exit(EXIT_UNHANDLED_TRAP);
    }

    // Stopped before the program ended for another reason.
    match &result.stop {
        Some(stop @ EarlyStop::CycleLimit { .. }) => {
            eprintln!("error: {}", describe_early_stop(stop));
            process::exit(EXIT_CYCLE_LIMIT);
        }
        Some(stop @ EarlyStop::ShotHalted { trap: None, .. }) => {
            eprintln!("note: {}", describe_early_stop(stop));
        }
        _ => {}
    }

    // The status the program set with `ecall exit`, after its reports.
    if let Some(status) = ctx.exit_status.filter(|&s| s != 0) {
        process::exit(i32::from(status));
    }
}
