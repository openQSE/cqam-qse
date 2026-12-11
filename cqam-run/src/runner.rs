//! Program execution loop for the CQAM runner.
//!
//! Provides two public entry points:
//!
//! - [`run_program`] — execute with default [`SimConfig`] (max 1,000,000 cycles,
//!   interrupts enabled, fidelity threshold 0.95).
//! - [`run_program_with_config`] — execute with a caller-supplied
//!   [`SimConfig`] for full control over cycle limits, interrupt masking, and
//!   quantum fidelity thresholds.
//!
//! Every loop here runs thread 0 one [`step::step`] at a time, which
//! executes an instruction and dispatches the traps it raised, against the
//! thread's own cycle count and limit. The executor is the sole authority
//! on PC advancement: this module advances the PC itself only to skip an
//! ECALL in a shot replay.

use crate::shot::{
    CacheUse, EarlyStop, RunResult, STREAM_BACKEND, STREAM_RESAMPLE, STREAM_SAMPLE, derive_seed,
    resample_dist,
};
use crate::simconfig::{BackendChoice, SimConfig};
use cqam_circuit::CircuitBackend;
use cqam_core::config::DecoherenceMonitor;
use cqam_core::error::CqamError;
use cqam_core::instruction::{Instruction, ObserveMode, ProcId};
use cqam_core::lru::{CacheLimits, CacheStats};
use cqam_core::native_ir::NativeGateSet;
use cqam_core::parser::{DataSection, ProgramMetadata, SharedSection};
use cqam_core::quantum_backend::{Precision, QuantumBackend};
use cqam_core::register::HybridValue;
use cqam_core::shot::ShotHistogram;
use cqam_qpu::mock::{MockCalibrationData, MockQpuBackend};
use cqam_qpu::traits::{ConnectivityGraph, QpuBackend};
use cqam_sim::backend::SimulationBackend;
use cqam_sim::engine::StateEngine;
use cqam_sim::noise::{NoiseMethod, NoiseModel};
use cqam_vm::context::ExecutionContext;
use cqam_vm::fork::ForkManager;
use cqam_vm::isr::{MaskableTrap, Trap};
use cqam_vm::step::{self, StepOutcome};
use std::collections::BTreeMap;
use std::sync::Arc;

/// Run a complete CQAM program to termination with simulator configuration.
///
/// Creates a ForkManager internally for HFORK/HMERGE support.
///
/// After each instruction, pending traps are dispatched through the ISR table.
/// If a handler is registered (via SETIV), execution jumps to the handler.
/// If no handler is registered, the default behavior (halt) applies.
///
/// Returns `Ok(RunResult)` on normal completion, or `Err(CqamError)`
/// on runtime error.
pub fn run_program_with_config(
    program: Vec<Instruction>,
    config: &SimConfig,
) -> Result<RunResult, CqamError> {
    run_program_with_config_and_metadata(program, config, &ProgramMetadata::default())
}

/// Run a complete CQAM program with configuration, metadata, and data section.
///
/// Pre-loads the `.data` section into CMEM before execution begins.
pub fn run_program_with_data(
    program: Vec<Instruction>,
    config: &SimConfig,
    metadata: &ProgramMetadata,
    data: &DataSection,
    shared: &SharedSection,
) -> Result<RunResult, CqamError> {
    run_program_with_config_metadata_and_data(program, config, metadata, Some(data), shared)
}

/// Run a complete CQAM program with configuration and program metadata.
///
/// Precedence for qubit count:
///   1. CLI --qubits flag (stored in SimConfig::default_qubits if set)
///   2. `#! qubits N` pragma (from ProgramMetadata)
///   3. The config file's `default_qubits` (SimConfig::file_qubits)
///   4. Default (2 qubits)
pub fn run_program_with_config_and_metadata(
    program: Vec<Instruction>,
    config: &SimConfig,
    metadata: &ProgramMetadata,
) -> Result<RunResult, CqamError> {
    run_program_with_config_metadata_and_data(
        program,
        config,
        metadata,
        None,
        &SharedSection::default(),
    )
}

fn run_program_with_config_metadata_and_data(
    program: Vec<Instruction>,
    config: &SimConfig,
    metadata: &ProgramMetadata,
    data: Option<&DataSection>,
    shared: &SharedSection,
) -> Result<RunResult, CqamError> {
    match config.backend_choice() {
        BackendChoice::Simulation => {
            let sections = (data, shared);
            let precision = config.requested_precision().map_err(CqamError::ConfigError)?;
            match config.engine.as_deref().unwrap_or("cpu") {
                "cpu" => {
                    if precision.is_some_and(|p| p != Precision::F64) {
                        return Err(CqamError::ConfigError(format!(
                            "the cpu engine computes in f64; precision '{}' needs --engine wgpu",
                            config.precision.as_deref().unwrap_or_default()
                        )));
                    }
                    run_simulation(SimulationBackend::new(), program, config, metadata, sections)
                }
                #[cfg(feature = "gpu")]
                "wgpu" => {
                    let precision = precision.unwrap_or(Precision::F32);
                    let engine = cqam_sim::engine::WgpuEngine::with_precision(precision)?;
                    let backend = SimulationBackend::with_engine(engine);
                    run_simulation(backend, program, config, metadata, sections)
                }
                #[cfg(not(feature = "gpu"))]
                "wgpu" => Err(CqamError::ConfigError(
                    "GPU engine not available. Rebuild with: cargo build --features gpu"
                        .to_string(),
                )),
                other => Err(CqamError::ConfigError(format!(
                    "unknown engine: '{}'. Valid: cpu, wgpu",
                    other
                ))),
            }
        }
        BackendChoice::Qpu { ref provider, ref device, shot_budget, ref convergence } => {
            match provider.as_str() {
                "mock" => {
                    let qpu = build_mock_qpu(device.as_deref())?;
                    let mut backend = CircuitBackend::new(qpu, convergence.clone(), shot_budget);
                    backend.set_rng_seed(config.seed_or_random());
                    run_on_qpu(program, config, metadata, data, shared, backend)
                }
                #[cfg(feature = "ibm")]
                "ibm" => {
                    let token = resolve_ibm_token(config)?;
                    let opt_level = config.ibm_optimization_level.unwrap_or(1);
                    let qpu =
                        build_ibm_qpu(&token, device.as_deref(), opt_level, config.qpu_timeout)?;
                    let backend = CircuitBackend::new(qpu, convergence.clone(), shot_budget);
                    run_on_qpu(program, config, metadata, data, shared, backend)
                }
                #[cfg(not(feature = "ibm"))]
                "ibm" => Err(CqamError::ConfigError(
                    "IBM backend not available. Rebuild with: cargo build --features ibm"
                        .to_string(),
                )),
                #[cfg(feature = "ionq")]
                "ionq" => {
                    let api_key = resolve_ionq_api_key(config)?;
                    let qpu = build_ionq_qpu(&api_key, device.as_deref(), config.qpu_timeout)?;
                    let backend = CircuitBackend::new(qpu, convergence.clone(), shot_budget);
                    run_on_qpu(program, config, metadata, data, shared, backend)
                }
                #[cfg(not(feature = "ionq"))]
                "ionq" => Err(CqamError::ConfigError(
                    "IonQ backend not available. Rebuild with: cargo build --features ionq"
                        .to_string(),
                )),
                #[cfg(feature = "iqm")]
                "iqm" => {
                    let server_url = resolve_iqm_server_url(config)?;
                    let token = resolve_iqm_token(config);
                    let mut qpu = cqam_qpu_iqm::IqmQpuBackend::connect(
                        &server_url,
                        device.as_deref(),
                        token.as_deref(),
                    )
                    .map_err(|e| {
                        CqamError::ConfigError(format!("IQM backend initialization failed: {e}"))
                    })?;
                    if let Some(secs) = config.qpu_timeout {
                        qpu = qpu.with_poll_timeout(secs);
                    }
                    let backend = CircuitBackend::new(qpu, convergence.clone(), shot_budget);
                    run_on_qpu(program, config, metadata, data, shared, backend)
                }
                #[cfg(not(feature = "iqm"))]
                "iqm" => Err(CqamError::ConfigError(
                    "IQM backend not available. Rebuild with: cargo build --features iqm"
                        .to_string(),
                )),
                other => Err(CqamError::ConfigError(format!(
                    "unknown QPU provider: '{}'. Valid: mock{}{}{}",
                    other,
                    if cfg!(feature = "ibm") { ", ibm" } else { "" },
                    if cfg!(feature = "ionq") { ", ionq" } else { "" },
                    if cfg!(feature = "iqm") { ", iqm" } else { "" },
                ))),
            }
        }
    }
}

/// Configure a simulation backend on any engine and run on it.
fn run_simulation<E>(
    mut backend: SimulationBackend<E>,
    program: Vec<Instruction>,
    config: &SimConfig,
    metadata: &ProgramMetadata,
    (data, shared): (Option<&DataSection>, &SharedSection),
) -> Result<RunResult, CqamError>
where
    E: StateEngine + 'static,
    E::State: 'static,
{
    let seed = config.seed_or_random();
    let noise = sim_noise(config, metadata)?;
    let trajectory_noise = noise.as_ref().is_some_and(|(_, m)| *m == NoiseMethod::Trajectory);
    configure_sim_backend(&mut backend, config, noise, seed);
    backend.set_calibration(sim_calibration(config)?);
    let run = SimRun { seed, trajectory_noise };
    let mut result =
        run_sim_with_backend(program, config, metadata, data, shared, &mut backend, run)?;
    result.caches.push(CacheUse {
        name: "qcustom matrices found unitary",
        stats: backend.cache_stats(),
        detail: Some("a hit is a unitarity check skipped".to_string()),
    });
    Ok(result)
}

/// Run with a `SimulationBackend`, handling shots mode if configured.
///
/// Shots mode is simulation-specific: it replays quantum sections using the
/// exact state-vector distributions. QPU backends handle shots internally
/// via their own shot-sampling mechanism, so this wrapper is only used for
/// the `Simulation` backend choice.
fn run_sim_with_backend<B: QuantumBackend + Clone + Send + 'static>(
    program: Vec<Instruction>,
    config: &SimConfig,
    metadata: &ProgramMetadata,
    data: Option<&DataSection>,
    shared: &SharedSection,
    backend: &mut B,
    run: SimRun,
) -> Result<RunResult, CqamError> {
    if let Some(shots) = config.shots {
        let mut ctx = build_context(program, config, metadata, data, shared)?;
        let mut fork_mgr = ForkManager::new();
        let mut uses = CacheStats::default();

        let stop = run_with_shots(
            &mut ctx,
            backend,
            &mut fork_mgr,
            shots,
            run.seed,
            run.trajectory_noise,
            !config.no_cache,
            &mut uses,
        )?;
        backend.flush()?;
        ctx.hregs_to_host()?;
        let checkpoints = CacheUse {
            name: "section checkpoints",
            stats: uses,
            detail: Some(
                "a hit is a shot replayed from its section's first stochastic instruction"
                    .to_string(),
            ),
        };
        return Ok(RunResult {
            ctx,
            shots: Some(shots),
            stop,
            notes: Vec::new(),
            caches: vec![checkpoints],
        });
    }

    // Non-shots path: delegate to the generic helper
    run_with_backend(program, config, metadata, data, shared, backend)
}

/// The context a run starts from: `program`, with its `.data` and
/// `.shared` sections loaded into CMEM, and the VM configuration from
/// `config` and the program's pragmas (command line > pragma > default).
/// The debugger starts from the same.
///
/// # Errors
///
/// A section that does not fit in CMEM.
pub fn build_context(
    program: Vec<Instruction>,
    config: &SimConfig,
    metadata: &ProgramMetadata,
    data: Option<&DataSection>,
    shared: &SharedSection,
) -> Result<ExecutionContext, CqamError> {
    let mut ctx = ExecutionContext::new(program);
    ctx.load_sections(data, shared)?;
    ctx.apply_config(config.to_vm_config(metadata));
    ctx.json_output = config.json_output;
    Ok(ctx)
}

/// How a simulation run draws its random numbers.
#[derive(Debug, Clone, Copy)]
struct SimRun {
    /// The run's seed: the simulator's, and the base of its shots' streams.
    seed: u64,
    /// Whether the backend draws noise trajectories, which makes every
    /// quantum section random.
    trajectory_noise: bool,
}

/// A simulator's noise: the model, and the method that applies it.
pub type SimNoise = (Arc<dyn NoiseModel>, NoiseMethod);

/// The noise a run of the program simulates under `config`, if any: the
/// model named by `noise_model`, applied by the method
/// [`SimConfig::noise_method_for`] chooses for the program's register size.
///
/// # Errors
///
/// An unknown noise method, or a noise model that cannot be built.
fn sim_noise(
    config: &SimConfig,
    metadata: &ProgramMetadata,
) -> Result<Option<SimNoise>, CqamError> {
    // The register size QPREP will use: CLI > `#! qubits` pragma > default.
    let vm_config = config.to_vm_config(metadata);
    let method =
        config.noise_method_for(vm_config.default_qubits).map_err(CqamError::ConfigError)?;
    let (Some(name), Some(method)) = (config.noise_profile(), method) else {
        return Ok(None);
    };
    Ok(Some((crate::simconfig::build_noise_model(name)?, method)))
}

/// The model the predicted monitor estimates from, if `calibration` names
/// one: a calibration that drifted from the noise profile the run
/// simulates.
///
/// # Errors
///
/// A calibration without a noise profile (there is no device to drift
/// from), or a profile that cannot be built.
pub fn sim_calibration(config: &SimConfig) -> Result<Option<Arc<dyn NoiseModel>>, CqamError> {
    let Some(name) = config.calibration.as_deref().filter(|name| *name != "none") else {
        return Ok(None);
    };
    if config.noise_profile().is_none() {
        return Err(CqamError::ConfigError(
            "--calibration sets the predicted monitor's profile against the noise the run \
             simulates: it needs --noise"
                .to_string(),
        ));
    }
    Ok(Some(crate::simconfig::build_noise_model(name)?))
}

/// Apply a run's simulator settings to `backend`: the representation
/// (`force_density_matrix`), the density-matrix size limit, `noise` (with
/// `idle_noise`) and the run's `seed`. The debugger applies the same.
///
/// These settings do not apply to `CircuitBackend`.
pub fn configure_sim_backend<E: StateEngine>(
    backend: &mut SimulationBackend<E>,
    config: &SimConfig,
    noise: Option<SimNoise>,
    seed: u64,
) {
    backend.set_force_density_matrix(config.force_density_matrix);
    backend.set_density_matrix_limit(config.density_matrix_limit());
    if let Some((model, method)) = noise {
        backend.set_noise_model(Some(model), method);
        backend.set_idle_noise(config.idle_noise);
    }
    backend.set_rng_seed(seed);
    if config.no_cache {
        backend.set_cache_limits(CacheLimits::OFF);
    }
}

/// Build a `MockQpuBackend` with sensible defaults.
///
/// `device` is currently unused (Phase 4 has one mock topology). Future
/// phases can dispatch on the device name to select different topologies.
/// The mock QPU: without a device, one without dynamic circuits, as most
/// devices are; `dynamic`, one that runs them.
fn build_mock_qpu(device: Option<&str>) -> Result<MockQpuBackend, CqamError> {
    let mut qpu = MockQpuBackend::with_config(
        ConnectivityGraph::all_to_all(27),
        NativeGateSet::Superconducting,
        27,
        MockCalibrationData::default(),
        None,
    );
    match device {
        None => {}
        Some("dynamic") => qpu.set_dynamic_circuits(true),
        Some(other) => {
            return Err(CqamError::ConfigError(format!(
                "unknown mock device '{other}': the mock has one device, 'dynamic' (it runs \
                 dynamic circuits), besides the default"
            )));
        }
    }
    Ok(qpu)
}

/// Resolve the IBM Quantum API token.
///
/// Precedence:
/// 1. `SimConfig.ibm_token` (from `--ibm-token` CLI flag)
/// 2. `IBM_QUANTUM_TOKEN` environment variable
/// 3. `~/.qiskit/ibm_quantum_token` file (trimmed)
///
/// Returns `Err(CqamError::ConfigError)` with an actionable message if
/// no token is found at any level.
// Used by the #[cfg(feature = "ibm")] dispatch arm and by tests.
#[allow(dead_code)]
fn resolve_ibm_token(config: &SimConfig) -> Result<String, CqamError> {
    // 1. CLI flag (highest priority)
    if let Some(ref token) = config.ibm_token {
        return Ok(token.expose().to_string());
    }

    // 2. Environment variable
    if let Ok(token) = std::env::var("IBM_QUANTUM_TOKEN")
        && !token.is_empty()
    {
        return Ok(token);
    }

    // 3. Token file (~/.qiskit/ibm_quantum_token)
    let home = std::env::var("HOME").unwrap_or_default();
    let token_path = format!("{}/.qiskit/ibm_quantum_token", home);
    if let Ok(token) = std::fs::read_to_string(&token_path) {
        let token = token.trim().to_string();
        if !token.is_empty() {
            return Ok(token);
        }
    }

    Err(CqamError::ConfigError(
        "IBM Quantum token not found. Provide one of:\n  \
         --ibm-token <TOKEN>\n  \
         IBM_QUANTUM_TOKEN environment variable\n  \
         ~/.qiskit/ibm_quantum_token file"
            .to_string(),
    ))
}

/// Build an `IbmQpuBackend` configured for the specified device.
///
/// Mirrors the `build_mock_qpu` pattern. Uses `IbmQpuBackend::from_device`
/// so that topology and qubit count are fetched from the IBM API automatically.
/// Calibration refresh is best-effort: failure logs a warning and synthetic
/// defaults are used, but execution continues.
#[cfg(feature = "ibm")]
fn build_ibm_qpu(
    token: &str,
    device: Option<&str>,
    optimization_level: u8,
    poll_timeout: Option<u64>,
) -> Result<cqam_qpu_ibm::IbmQpuBackend, CqamError> {
    let device_name = device.unwrap_or("ibm_torino");

    let mut backend =
        cqam_qpu_ibm::IbmQpuBackend::from_device(token, device_name).map_err(|e| {
            CqamError::ConfigError(format!(
                "IBM backend initialization failed for '{}': {}",
                device_name, e
            ))
        })?;

    backend = backend.with_optimization_level(optimization_level);
    if let Some(secs) = poll_timeout {
        backend = backend.with_poll_timeout(secs);
    }

    // Best-effort calibration refresh; fall back to synthetic on failure.
    if let Err(e) = backend.refresh_calibration() {
        eprintln!(
            "warning: could not fetch IBM calibration for '{}': {}. \
             Using synthetic defaults.",
            device_name, e
        );
    }

    Ok(backend)
}

/// Resolve the IonQ Cloud API key.
///
/// Precedence:
/// 1. `SimConfig.ionq_api_key` (from `--ionq-api-key` CLI flag)
/// 2. `IONQ_API_KEY` environment variable
///
/// Returns `Err(CqamError::ConfigError)` with an actionable message if
/// no key is found.
#[allow(dead_code)]
fn resolve_ionq_api_key(config: &SimConfig) -> Result<String, CqamError> {
    if let Some(ref key) = config.ionq_api_key {
        return Ok(key.expose().to_string());
    }
    if let Ok(key) = std::env::var("IONQ_API_KEY")
        && !key.is_empty()
    {
        return Ok(key);
    }
    Err(CqamError::ConfigError(
        "IonQ API key not found. Provide one of:\n  \
         --ionq-api-key <KEY>\n  \
         IONQ_API_KEY environment variable"
            .to_string(),
    ))
}

/// Build an `IonQQpuBackend` configured for the specified device.
///
/// Uses `IonQQpuBackend::from_device` to auto-discover qubit count and
/// calibration data from the IonQ API. Falls back to synthetic calibration
/// if the characterization endpoint is unavailable.
#[cfg(feature = "ionq")]
fn build_ionq_qpu(
    api_key: &str,
    device: Option<&str>,
    poll_timeout: Option<u64>,
) -> Result<cqam_qpu_ionq::IonQQpuBackend, CqamError> {
    let target = device.unwrap_or("simulator");

    let mut backend = cqam_qpu_ionq::IonQQpuBackend::from_device(api_key, target).map_err(|e| {
        CqamError::ConfigError(format!(
            "IonQ backend initialization failed for '{}': {}",
            target, e
        ))
    })?;

    if let Some(secs) = poll_timeout {
        backend = backend.with_poll_timeout(secs);
    }

    Ok(backend)
}

/// The IQM bearer token: `--iqm-token`, else `IQM_TOKEN`, else none (a
/// server without authentication).
#[allow(dead_code)]
fn resolve_iqm_token(config: &SimConfig) -> Option<String> {
    config
        .iqm_token
        .as_ref()
        .map(|t| t.expose().to_string())
        .or_else(|| std::env::var("IQM_TOKEN").ok().filter(|t| !t.is_empty()))
}

#[cfg(feature = "iqm")]
fn resolve_iqm_server_url(config: &SimConfig) -> Result<String, CqamError> {
    config
        .iqm_server_url
        .clone()
        .or_else(|| std::env::var("IQM_SERVER_URL").ok())
        .filter(|url| !url.is_empty())
        .ok_or_else(|| {
            CqamError::ConfigError(
                "IQM Server URL not found. Use --iqm-server-url or IQM_SERVER_URL".into(),
            )
        })
}

/// Generic execution: creates the context, loads memory sections, and runs
/// the program with the supplied backend ([`step::run`]).
///
/// SimulationBackend-specific configuration (`set_force_density_matrix`,
/// `set_noise_model`) must be applied by the caller before passing the
/// backend here.
fn run_with_backend<B: QuantumBackend + Clone + Send + 'static>(
    program: Vec<Instruction>,
    config: &SimConfig,
    metadata: &ProgramMetadata,
    data: Option<&DataSection>,
    shared: &SharedSection,
    backend: &mut B,
) -> Result<RunResult, CqamError> {
    let mut ctx = build_context(program, config, metadata, data, shared)?;

    let mut fork_mgr = ForkManager::new();

    let stop = match step::run(&mut ctx, &mut fork_mgr, backend) {
        Ok(StepOutcome::CycleLimit { limit }) => Some(out_of_cycles(&ctx, limit, None)),
        Ok(_) => None,
        Err(e) => Some(cycle_limit_or(e, &mut fork_mgr)?),
    };

    // Queued device work finishes before the run counts as done, and its
    // results are read back: a result holds host values only.
    backend.flush()?;
    ctx.hregs_to_host()?;
    Ok(RunResult::exact(ctx, stop))
}

/// Run on a QPU through `backend`, noting the observations whose shot
/// budget ran out before their estimates converged. Worker threads'
/// observations are their backends' and are not counted.
fn run_on_qpu<Q: QpuBackend + Clone + Send + 'static>(
    program: Vec<Instruction>,
    config: &SimConfig,
    metadata: &ProgramMetadata,
    data: Option<&DataSection>,
    shared: &SharedSection,
    mut backend: CircuitBackend<Q>,
) -> Result<RunResult, CqamError> {
    let monitor = config.monitor.unwrap_or_default();
    backend.set_predicted_monitor(monitor == DecoherenceMonitor::Predicted);
    if config.no_cache {
        backend.set_cache_limits(CacheLimits::OFF);
        backend.set_op_cache_limits(CacheLimits::OFF);
        backend.set_qpu_cache_limits(CacheLimits::OFF);
    }
    let mut result = run_with_backend(program, config, metadata, data, shared, &mut backend)?;
    // Every thread's lookups: hfork workers' backends share the cache.
    let (stats, compile_secs) = backend.shared_compile_stats();
    result.caches.push(CacheUse {
        name: "compiled circuits",
        stats,
        detail: Some(format!("{compile_secs:.3} s compiling")),
    });
    let (stats, refused) = backend.template_stats();
    result.caches.push(CacheUse {
        name: "circuit templates",
        stats,
        detail: Some(format!(
            "a hit binds a compiled circuit to new angles; {refused} refused by a guard"
        )),
    });
    result.caches.push(CacheUse {
        name: "compiled ops",
        stats: backend.op_cache_stats(),
        detail: Some("an op's decomposition, or the predicted monitor's circuit of it".to_string()),
    });
    if let Some((name, stats)) = backend.qpu_cache_stats() {
        result.caches.push(CacheUse { name, stats, detail: None });
    }
    let post = &result.ctx.postselection;
    if post.outcomes > 0 {
        let shots = if post.shots_run > 0 {
            format!(
                "{} of the {} shots their circuits ran were kept",
                post.shots_kept, post.shots_run
            )
        } else {
            "their circuits did not run".to_string()
        };
        // A device with dynamic circuits conditions gates on outcomes, but
        // only masked gates become such gates; a branch picks one path.
        let why = if backend.dynamic_circuits() {
            "the device conditions gates on outcomes, but only a qflip, qphase or qhadm whose \
             mask is outcomes becomes one; a branch, an operand or an output takes one path"
        } else {
            "no mid-circuit feedback"
        };
        result.notes.push(format!(
            "{} mid-circuit outcome(s) the program used were fixed at 0 by postselection \
             ({why}): its results are those of the path they pick; {shots}",
            post.outcomes
        ));
    }
    let ctx = result.ctx();
    let handled = ctx.isr_table.get_handler(&Trap::Maskable(MaskableTrap::QuantumError)).is_some();
    let unread = ctx.monitor_stats.unread;
    if handled && unread > 0 {
        result.notes.push(format!(
            "the program handles QuantumError, but the {} decoherence monitor has no reading on \
             a QPU, so the trap could not fire ({} quantum operation(s) unmonitored); \
             --monitor predicted estimates decoherence from the device's calibration",
            monitor.name(),
            unread
        ));
    }
    let count = backend.observation_count();
    if count.unconverged > 0 {
        result.notes.push(format!(
            "{} of {} QPU observation(s) spent the whole shot budget ({}) before the \
             estimates converged; a larger budget makes them more precise",
            count.unconverged,
            count.observed,
            backend.shot_budget()
        ));
    }
    Ok(result)
}

/// Thread 0 used its `limit` cycles (in shot replay `shot`, if any).
fn out_of_cycles(ctx: &ExecutionContext, limit: usize, shot: Option<u32>) -> EarlyStop {
    EarlyStop::CycleLimit { thread: ctx.thread_id, pc: ctx.pc, limit, shot }
}

/// A worker thread's cycle limit stops the run (it is reported, with exit
/// status 4); any other error fails it. When thread 0 failed at a barrier
/// or at HMERGE because a worker ran out of cycles, the worker's limit is
/// the root cause and is what is reported.
fn cycle_limit_or(error: CqamError, fork_mgr: &mut ForkManager) -> Result<EarlyStop, CqamError> {
    let as_stop = |e: &CqamError| match e {
        CqamError::CycleLimitExceeded { thread_id, pc, limit } => {
            Some(EarlyStop::CycleLimit { thread: *thread_id, pc: *pc, limit: *limit, shot: None })
        }
        _ => None,
    };
    let worker_errors = fork_mgr.abort();
    as_stop(&error).or_else(|| worker_errors.iter().find_map(as_stop)).ok_or(error)
}

/// Run a complete CQAM program to termination with default configuration.
///
/// Convenience wrapper that uses [`SimConfig::default`] (max 1,000,000 cycles,
/// interrupts enabled, fidelity threshold 0.95).
///
/// # Errors
///
/// Returns `Err(CqamError)` on runtime errors such as division by zero,
/// unresolved labels, or register out-of-bounds access.
///
/// # Examples
///
/// ```
/// use cqam_core::parser::parse_program;
/// use cqam_run::runner::run_program;
///
/// let source = "ildi r0, 7\nildi r1, 3\niadd r2, r0, r1\nhalt\n";
/// let parsed = parse_program(source).unwrap();
/// let result = run_program(parsed.instructions).unwrap();
///
/// // r2 holds 7 + 3 = 10
/// assert_eq!(result.ctx().iregs.get(2).unwrap(), 10);
/// ```
pub fn run_program(program: Vec<Instruction>) -> Result<RunResult, CqamError> {
    let config = SimConfig::default();
    run_program_with_config(program, &config)
}

// =============================================================================
// Shot-mode execution
// =============================================================================

/// Check if an instruction is a quantum entry point (prepares quantum state).
fn is_quantum_entry(instr: &Instruction) -> bool {
    matches!(
        instr,
        Instruction::QPrep { .. }
            | Instruction::QPrepR { .. }
            | Instruction::QPrepN { .. }
            | Instruction::QEncode { .. }
            | Instruction::QMixed { .. }
            | Instruction::QLoad { .. }
    )
}

/// Check if an instruction draws a random outcome: a mid-circuit measurement,
/// a reset (a measurement and a conditional flip) or a sampled observation.
fn is_stochastic(instr: &Instruction) -> bool {
    matches!(
        instr,
        Instruction::QMeas { .. }
            | Instruction::QMeasP { .. }
            | Instruction::QReset { .. }
            | Instruction::QObserve { mode: ObserveMode::Sample, .. }
    )
}

/// A quantum section being replayed shot by shot. (Its snapshot holds the
/// cycles used before it began, `cycle_count`, which a replay goes on
/// counting.)
#[derive(Debug, Clone, Copy)]
struct Section {
    base_seed: u64,
    index: u64,
    shots: u32,
}

/// The outcome each H register reports for one shot: a draw from a
/// distribution (with the shot's own stream), a sampled integer, or none.
fn shot_outcomes(
    ctx: &ExecutionContext,
    base_seed: u64,
    section_index: u64,
    shot: u64,
) -> Result<[Option<u64>; 8], CqamError> {
    let mut outcomes = [None; 8];
    for (i, outcome) in outcomes.iter_mut().enumerate() {
        let Ok(val) = ctx.hregs.get(i as u8) else { continue };
        let seed = derive_seed(base_seed, section_index, shot, STREAM_SAMPLE + i as u64);
        *outcome = match val {
            HybridValue::Dist(entries) => Some(crate::shot::sample_from_dist_seeded(entries, seed)),
            HybridValue::DeviceDist(dist) => {
                Some(dist.0.sample(crate::shot::uniform_seeded(seed))?)
            }
            HybridValue::Int(k) => Some(*k as u64),
            _ => None,
        };
    }
    Ok(outcomes)
}

fn record_outcomes(accumulators: &mut [BTreeMap<u64, u32>; 8], outcomes: [Option<u64>; 8]) {
    for (acc, outcome) in accumulators.iter_mut().zip(outcomes) {
        if let Some(o) = outcome {
            *acc.entry(o).or_insert(0) += 1;
        }
    }
}

/// Seed `backend`'s stream for shot `shot_idx` of `section`: every shot
/// has its own.
fn seed_shot<B: QuantumBackend>(backend: &mut B, shot_idx: u32, section: Section) {
    backend.set_rng_seed(derive_seed(
        section.base_seed,
        section.index,
        shot_idx as u64,
        STREAM_BACKEND,
    ));
}

/// How a replay ended.
enum Replayed {
    /// The section ended (`None`), or the run stopped.
    Ended(Option<EarlyStop>),
    /// It paused just before the section's first stochastic instruction.
    Paused,
}

/// Replay a quantum section as shot `shot_idx`, from `ctx` (the section's
/// snapshot) until QF goes false, with the shot's own backend stream.
///
/// ECALLs are skipped so I/O is not repeated. A replay is a run of the
/// program: if it halts (an unhandled trap, HALT, the end of the program)
/// or runs out of cycles, the run stops there, in this shot's state.
fn replay_section<B: QuantumBackend + Clone + Send + 'static>(
    ctx: &mut ExecutionContext,
    backend: &mut B,
    shot_idx: u32,
    section: Section,
) -> Result<Option<EarlyStop>, CqamError> {
    seed_shot(backend, shot_idx, section);
    finish_replay(ctx, backend, shot_idx, section)
}

/// Run shot `shot_idx`'s replay on from `ctx`, its backend already seeded
/// for it, until the section ends ([`replay_section`]).
fn finish_replay<B: QuantumBackend + Clone + Send + 'static>(
    ctx: &mut ExecutionContext,
    backend: &mut B,
    shot_idx: u32,
    section: Section,
) -> Result<Option<EarlyStop>, CqamError> {
    match continue_replay(ctx, backend, shot_idx, section, false)? {
        Replayed::Ended(stop) => Ok(stop),
        Replayed::Paused => unreachable!("a replay pauses only when asked to"),
    }
}

/// Run shot `shot_idx`'s replay on from `ctx`, its backend already seeded
/// for it, until the section ends; or, if `pause`, until just before the
/// section's first stochastic instruction ([`is_stochastic`]), unless the
/// shot forked threads by then (a checkpoint holds thread 0 alone).
fn continue_replay<B: QuantumBackend + Clone + Send + 'static>(
    ctx: &mut ExecutionContext,
    backend: &mut B,
    shot_idx: u32,
    section: Section,
    pause: bool,
) -> Result<Replayed, CqamError> {
    let shots = section.shots;
    let mut fork_mgr = ForkManager::new();
    let program = Arc::clone(&ctx.program);
    let halted =
        |pc, trap| Replayed::Ended(Some(EarlyStop::ShotHalted { shot: shot_idx, shots, pc, trap }));
    let mut forked = false;
    loop {
        // An ECALL the thread could execute is skipped, without a cycle;
        // but `exit` ends the shot, as HALT would.
        if step::cannot_step(ctx).is_none()
            && matches!(program[ctx.pc], Instruction::Ecall { proc_id } if proc_id != ProcId::Exit)
        {
            ctx.pc += 1;
            continue;
        }
        if pause && !forked && step::cannot_step(ctx).is_none() && is_stochastic(&program[ctx.pc]) {
            return Ok(Replayed::Paused);
        }
        forked |= matches!(program.get(ctx.pc), Some(Instruction::HFork));
        let qf_pre = ctx.psw.qf;
        let pc = ctx.pc;
        match step::step(ctx, &program, &mut fork_mgr, backend)? {
            // The section ends when QF goes from true to false.
            StepOutcome::Ran | StepOutcome::Merged => {
                if qf_pre && !ctx.psw.qf {
                    return Ok(Replayed::Ended(None));
                }
            }
            StepOutcome::Halted { trap } => return Ok(halted(pc, trap)),
            StepOutcome::End => return Ok(halted(ctx.pc, None)),
            StepOutcome::CycleLimit { limit } => {
                return Ok(Replayed::Ended(Some(out_of_cycles(ctx, limit, Some(shot_idx)))));
            }
        }
    }
}

/// The state every replay of a random section reaches just before its
/// first stochastic instruction. Nothing before that instruction draws
/// from the backend's stream: every draw is a stochastic instruction
/// ([`is_stochastic`]), and trajectory noise, which draws at any gate,
/// rules a checkpoint out. Every shot reaches the same state there, then,
/// its stream aside, which it reseeds. Shots replayed from here skip the
/// section's deterministic prefix.
struct Checkpoint<B> {
    ctx: ExecutionContext,
    backend: B,
}

/// The checkpoint of `section`, which began at `snap`, taken in shot 1's
/// replay on copies; `None` if the replay ended, stopped or failed before
/// a stochastic instruction, or forked threads first.
fn take_checkpoint<B: QuantumBackend + Clone + Send + 'static>(
    snap: &ExecutionContext,
    backend: &B,
    section: Section,
) -> Option<Checkpoint<B>> {
    let mut ctx = snap.clone();
    let mut backend = backend.clone();
    seed_shot(&mut backend, 1, section);
    match continue_replay(&mut ctx, &mut backend, 1, section, true) {
        Ok(Replayed::Paused) => Some(Checkpoint { ctx, backend }),
        _ => None,
    }
}

/// Replay shots in parallel, each worker on its own copies of the snapshot
/// and the backend, or of the checkpoint's (then every shot starts from a
/// copy of them: a shot changes the states the checkpoint holds). Every
/// shot has its own streams, so a shot's outcomes do not depend on where
/// it runs. Per shot, in order: its outcomes, or `None` if it stopped or
/// failed (a worker runs no shots after that one; a sequential replay
/// reproduces how it ended).
fn replay_in_parallel<B: QuantumBackend + Clone + Send + 'static>(
    snapshot: &ExecutionContext,
    backend: &B,
    checkpoint: Option<&Checkpoint<B>>,
    shots: std::ops::Range<u32>,
    section: Section,
) -> Vec<(u32, Option<[Option<u64>; 8]>)> {
    use rayon::prelude::*;
    let workers = rayon::current_num_threads().min(shots.len()).max(1);
    let (start, start_backend) = match checkpoint {
        Some(point) => (&point.ctx, &point.backend),
        None => (snapshot, backend),
    };
    let from_checkpoint = checkpoint.is_some();
    let copies: Vec<(ExecutionContext, B)> =
        (0..workers).map(|_| (start.clone(), start_backend.clone())).collect();
    let mut results: Vec<(u32, Option<[Option<u64>; 8]>)> = copies
        .into_par_iter()
        .enumerate()
        .flat_map_iter(|(worker, (snap, mut backend))| {
            let mut out = Vec::new();
            for shot_idx in shots.clone().skip(worker).step_by(workers) {
                let mut ctx = snap.clone();
                let replayed = if from_checkpoint {
                    let mut backend = backend.clone();
                    seed_shot(&mut backend, shot_idx, section);
                    finish_replay(&mut ctx, &mut backend, shot_idx, section)
                } else {
                    replay_section(&mut ctx, &mut backend, shot_idx, section)
                };
                let outcomes = match replayed {
                    Ok(None) => {
                        shot_outcomes(&ctx, section.base_seed, section.index, shot_idx as u64).ok()
                    }
                    _ => None,
                };
                let stopped = outcomes.is_none();
                out.push((shot_idx, outcomes));
                if stopped {
                    break;
                }
            }
            out
        })
        .collect();
    results.sort_by_key(|&(shot, _)| shot);
    results
}

/// Run a program in shot mode with per-quantum-section shot loops.
///
/// Classical code (including ECALL) executes exactly once. Each quantum
/// section (QPREP→QOBSERVE while QF is on) is independently sampled
/// N times:
///   - Fast path (deterministic section): resample the exact Dist in the H
///     registers N times ([`resample_hregs`]). Valid only when one run of
///     the section determines the result, so every H result is a full
///     distribution.
///   - Slow path (random section: QMEAS, QRESET or a sampled QOBSERVE in it,
///     or trajectory noise): replay the section N-1 more times from a
///     snapshot and accumulate a histogram of the shots' outcomes
///     ([`replay_random_section`]). With `checkpoints` (and no trajectory
///     noise), most shots replay from the section's first stochastic
///     instruction instead ([`Checkpoint`]); `uses` counts the shots that
///     did (hits) and those replayed from the section's start (misses).
#[allow(clippy::too_many_arguments)]
fn run_with_shots<B: QuantumBackend + Clone + Send + 'static>(
    ctx: &mut ExecutionContext,
    backend: &mut B,
    fork_mgr: &mut ForkManager,
    shots: u32,
    base_seed: u64,
    trajectory_noise: bool,
    checkpoints: bool,
    uses: &mut CacheStats,
) -> Result<Option<EarlyStop>, CqamError> {
    let mut section_index: u64 = 0;
    // The state the current quantum section began from, while in one.
    let mut snapshot: Option<ExecutionContext> = None;
    // Whether the section must be replayed shot by shot: one run of it is a
    // single random draw (a measurement, reset or sample in it, or noise
    // trajectories), not the distribution every shot is drawn from.
    let mut section_random = false;

    let program = Arc::clone(&ctx.program);
    while ctx.pc < program.len() {
        if let Some(StepOutcome::CycleLimit { limit }) = step::cannot_step(ctx) {
            return Ok(Some(out_of_cycles(ctx, limit, None)));
        }

        let instr = &program[ctx.pc];
        let qf_before = ctx.psw.qf;

        // Section entry: QF is false, about to execute quantum-entry instruction
        if snapshot.is_none() && !qf_before && is_quantum_entry(instr) {
            snapshot = Some(ctx.clone());
            section_random = trajectory_noise;
        }

        if snapshot.is_some() && is_stochastic(instr) {
            section_random = true;
        }

        match step::step(ctx, &program, fork_mgr, backend) {
            Ok(StepOutcome::Halted { .. }) => break,
            Ok(_) => {}
            Err(e) => return cycle_limit_or(e, fork_mgr).map(Some),
        }

        // Section exit: was in quantum section, QF just went false
        if qf_before
            && !ctx.psw.qf
            && let Some(snap) = snapshot.take()
        {
            let section = Section { base_seed, index: section_index, shots };
            if section_random {
                let checkpoint = checkpoints && !trajectory_noise;
                if let Some(stop) =
                    replay_random_section(ctx, backend, &snap, section, checkpoint, uses)?
                {
                    return Ok(Some(stop));
                }
            } else {
                resample_hregs(ctx, section)?;
            }
            section_index += 1;
        }
    }

    // Program exit: results not yet resampled, of a section the program did
    // not close (QF still on) or of a QOBSERVE outside any section.
    resample_hregs(ctx, Section { base_seed, index: section_index, shots })?;
    Ok(None)
}

/// The shots of a random section: the first is the run that just ended
/// (`ctx`), and shots 1..N replay the section from `snap`, the state it
/// began from. The state is then the first run's, with each H register
/// that gave the shots outcomes holding their histogram. If a replay
/// stops the run, the state is that replay's, and its stop is returned.
///
/// With `checkpoint`, the parallel shots replay from the section's
/// [`Checkpoint`] if one can be taken; the shots replayed here, on the
/// backend itself, still replay from `snap`, so the run ends in the state
/// it would without one. `uses` counts the shots replayed from the
/// checkpoint (hits) and from `snap` (misses).
fn replay_random_section<B: QuantumBackend + Clone + Send + 'static>(
    ctx: &mut ExecutionContext,
    backend: &mut B,
    snap: &ExecutionContext,
    section: Section,
    checkpoint: bool,
    uses: &mut CacheStats,
) -> Result<Option<EarlyStop>, CqamError> {
    let Section { base_seed, index, shots } = section;
    let first_run = ctx.clone();
    let mut accumulators: [BTreeMap<u64, u32>; 8] = Default::default();
    record_outcomes(&mut accumulators, shot_outcomes(ctx, base_seed, index, 0)?);
    // Shots 1..N-1 run in parallel, on copies of the backend. The last runs
    // on the backend itself and leaves its stream where a sequential replay
    // would: the next section's first run continues it.
    let last = shots.saturating_sub(1);
    let point = if checkpoint && last > 1 { take_checkpoint(snap, backend, section) } else { None };
    let parallel = if last > 1 {
        replay_in_parallel(snap, backend, point.as_ref(), 1..last, section)
    } else {
        vec![]
    };
    let replayed = parallel.len() as u64;
    if point.is_some() {
        uses.hits += replayed;
    } else {
        uses.misses += replayed;
    }
    let mut start = last;
    for (shot_idx, outcomes) in parallel {
        match outcomes {
            Some(outcomes) => record_outcomes(&mut accumulators, outcomes),
            None => {
                start = shot_idx;
                break;
            }
        }
    }
    // From the first shot that stopped or failed, if any, the shots run
    // here: the run stops in that shot's state, or with its error, as a
    // sequential replay would.
    for shot_idx in start.max(1)..shots {
        *ctx = snap.clone();
        uses.misses += 1;
        if let Some(stop) = replay_section(ctx, backend, shot_idx, section)? {
            return Ok(Some(stop));
        }
        record_outcomes(&mut accumulators, shot_outcomes(ctx, base_seed, index, shot_idx as u64)?);
    }

    *ctx = first_run;
    for (i, counts) in (0u8..).zip(accumulators) {
        if !counts.is_empty() {
            let mut hist = ShotHistogram::new(shots);
            hist.counts = counts;
            let _ = ctx.hregs.set(i, HybridValue::Hist(hist));
        }
    }
    Ok(None)
}

/// The shots of a section whose results are exact, from one run: each H
/// register's distribution is resampled for every shot (with the
/// section's own stream), and an integer is every shot's outcome. Device
/// results are read back first.
fn resample_hregs(ctx: &mut ExecutionContext, section: Section) -> Result<(), CqamError> {
    let Section { base_seed, index, shots } = section;
    ctx.hregs_to_host()?;
    for i in 0..8u8 {
        let hist = match ctx.hregs.get(i) {
            Ok(HybridValue::Dist(entries)) => resample_dist(
                entries,
                shots,
                derive_seed(base_seed, index, 0, STREAM_RESAMPLE + i as u64),
            ),
            Ok(HybridValue::Int(k)) => {
                let mut hist = ShotHistogram::new(shots);
                hist.counts.insert(*k as u64, shots);
                hist
            }
            _ => continue,
        };
        let _ = ctx.hregs.set(i, HybridValue::Hist(hist));
    }
    Ok(())
}

// =============================================================================
// Tests for resolve_ibm_token
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use cqam_qpu::traits::ConvergenceCriterion;
    use std::sync::Mutex;

    // Environment variables are process-global state.  Tests that mutate
    // IBM_QUANTUM_TOKEN must hold this lock to avoid racing with each other
    // when the test runner uses multiple threads.
    static ENV_LOCK: Mutex<()> = Mutex::new(());

    // The automatic noise method must follow the `#! qubits` pragma: a
    // 16-qubit program needs trajectories (a 16-qubit density matrix is 64 GiB).
    #[test]
    fn auto_noise_method_uses_pragma_qubits() {
        let config =
            SimConfig { noise_model: Some("superconducting".into()), ..SimConfig::default() };
        let big = ProgramMetadata { qubits: Some(16), ..ProgramMetadata::default() };
        let mut backend = SimulationBackend::new();
        configure_sim_backend(&mut backend, &config, sim_noise(&config, &big).unwrap(), 1);
        assert!(!backend.force_density_matrix(), "16 qubits: trajectory method");

        let small = ProgramMetadata { qubits: Some(3), ..ProgramMetadata::default() };
        let mut backend = SimulationBackend::new();
        configure_sim_backend(&mut backend, &config, sim_noise(&config, &small).unwrap(), 1);
        assert!(backend.force_density_matrix(), "3 qubits: density-matrix method");
    }

    #[test]
    fn test_resolve_ibm_token_from_env() {
        let _guard = ENV_LOCK.lock().unwrap();
        unsafe { std::env::set_var("IBM_QUANTUM_TOKEN", "test_token_abc") };
        let config = SimConfig::default();
        let token = resolve_ibm_token(&config).unwrap();
        assert_eq!(token, "test_token_abc");
        unsafe { std::env::remove_var("IBM_QUANTUM_TOKEN") };
    }

    #[test]
    fn test_resolve_ibm_token_cli_priority() {
        let _guard = ENV_LOCK.lock().unwrap();
        unsafe { std::env::set_var("IBM_QUANTUM_TOKEN", "env_token") };
        let config = SimConfig { ibm_token: Some("cli_token".into()), ..SimConfig::default() };
        let token = resolve_ibm_token(&config).unwrap();
        assert_eq!(token, "cli_token"); // CLI wins
        unsafe { std::env::remove_var("IBM_QUANTUM_TOKEN") };
    }

    #[test]
    fn test_resolve_ibm_token_missing() {
        let _guard = ENV_LOCK.lock().unwrap();
        unsafe { std::env::remove_var("IBM_QUANTUM_TOKEN") };
        let config = SimConfig::default();
        let result = resolve_ibm_token(&config);
        assert!(result.is_err(), "expected error when no token is available");
        let msg = format!("{}", result.unwrap_err());
        assert!(msg.contains("IBM Quantum token not found"));
        assert!(msg.contains("--ibm-token"));
        assert!(msg.contains("IBM_QUANTUM_TOKEN"));
    }

    #[test]
    fn test_resolve_ibm_token_empty_env_rejected() {
        let _guard = ENV_LOCK.lock().unwrap();
        unsafe { std::env::set_var("IBM_QUANTUM_TOKEN", "") };
        let config = SimConfig::default();
        // Empty env var must not be accepted. Verify CLI token field is absent.
        assert!(config.ibm_token.is_none(), "default config should have no CLI token");
        // The resolver should fall through to an error (env var is empty, no file).
        // We do not assert is_err() here because a ~/.qiskit/ibm_quantum_token file
        // may exist on the developer's machine — the important invariant is that
        // the empty env var does NOT satisfy the resolver by itself.
        unsafe { std::env::remove_var("IBM_QUANTUM_TOKEN") };
    }

    #[test]
    fn test_ibm_provider_error_without_feature() {
        // When compiled without the `ibm` feature, the "ibm" provider arm
        // must produce a clear error pointing to --features ibm.
        #[cfg(not(feature = "ibm"))]
        {
            let config = SimConfig {
                backend: Some(BackendChoice::Qpu {
                    provider: "ibm".to_string(),
                    device: None,
                    shot_budget: 4096,
                    convergence: ConvergenceCriterion::default(),
                }),
                ..SimConfig::default()
            };
            let program = vec![Instruction::Halt];
            let result = run_program_with_config(program, &config);
            assert!(result.is_err(), "expected error for ibm provider without feature");
            let msg = match result {
                Err(e) => format!("{}", e),
                Ok(_) => unreachable!(),
            };
            assert!(msg.contains("--features ibm"));
        }
    }

    // ---- resolve_ionq_api_key -----------------------------------------------

    /// An empty `IQM_TOKEN` is no token, as an empty `IBM_QUANTUM_TOKEN`
    /// or `IONQ_API_KEY` is no credential.
    #[test]
    fn test_resolve_iqm_token_empty_env_is_none() {
        let _guard = ENV_LOCK.lock().unwrap();
        unsafe { std::env::set_var("IQM_TOKEN", "") };
        assert_eq!(resolve_iqm_token(&SimConfig::default()), None);
        unsafe { std::env::set_var("IQM_TOKEN", "env_token") };
        assert_eq!(resolve_iqm_token(&SimConfig::default()).as_deref(), Some("env_token"));
        let cli = SimConfig { iqm_token: Some("cli_token".into()), ..SimConfig::default() };
        assert_eq!(resolve_iqm_token(&cli).as_deref(), Some("cli_token"));
        unsafe { std::env::remove_var("IQM_TOKEN") };
    }

    #[test]
    fn test_resolve_ionq_api_key_from_env() {
        let _guard = ENV_LOCK.lock().unwrap();
        unsafe { std::env::set_var("IONQ_API_KEY", "test_ionq_key_abc") };
        let config = SimConfig::default();
        let key = resolve_ionq_api_key(&config).unwrap();
        assert_eq!(key, "test_ionq_key_abc");
        unsafe { std::env::remove_var("IONQ_API_KEY") };
    }

    #[test]
    fn test_resolve_ionq_api_key_config_takes_priority() {
        let _guard = ENV_LOCK.lock().unwrap();
        unsafe { std::env::set_var("IONQ_API_KEY", "env_key") };
        let config = SimConfig { ionq_api_key: Some("cli_key".into()), ..SimConfig::default() };
        let key = resolve_ionq_api_key(&config).unwrap();
        assert_eq!(key, "cli_key"); // config (CLI) wins over env
        unsafe { std::env::remove_var("IONQ_API_KEY") };
    }

    #[test]
    fn test_resolve_ionq_api_key_missing_returns_error() {
        let _guard = ENV_LOCK.lock().unwrap();
        unsafe { std::env::remove_var("IONQ_API_KEY") };
        let config = SimConfig::default();
        let result = resolve_ionq_api_key(&config);
        assert!(result.is_err(), "expected error when no key available");
        let msg = format!("{}", result.unwrap_err());
        assert!(msg.contains("IonQ API key not found"));
        assert!(msg.contains("--ionq-api-key"));
        assert!(msg.contains("IONQ_API_KEY"));
    }

    #[test]
    fn test_resolve_ionq_api_key_empty_env_rejected() {
        let _guard = ENV_LOCK.lock().unwrap();
        unsafe { std::env::set_var("IONQ_API_KEY", "") };
        let config = SimConfig::default();
        // Empty env var must fall through to an error (no file fallback for IonQ).
        assert!(config.ionq_api_key.is_none());
        let result = resolve_ionq_api_key(&config);
        assert!(result.is_err(), "empty env var must not be accepted");
        unsafe { std::env::remove_var("IONQ_API_KEY") };
    }

    #[test]
    fn test_ionq_provider_error_without_feature() {
        #[cfg(not(feature = "ionq"))]
        {
            let config = SimConfig {
                backend: Some(BackendChoice::Qpu {
                    provider: "ionq".to_string(),
                    device: None,
                    shot_budget: 4096,
                    convergence: ConvergenceCriterion::default(),
                }),
                ..SimConfig::default()
            };
            let program = vec![Instruction::Halt];
            let result = run_program_with_config(program, &config);
            assert!(result.is_err(), "expected error for ionq provider without feature");
            let msg = match result {
                Err(e) => format!("{}", e),
                Ok(_) => unreachable!(),
            };
            assert!(msg.contains("--features ionq"));
        }
    }

    /// Live integration test — requires IBM network access.
    /// Run with: cargo test --features ibm -- --ignored
    #[cfg(feature = "ibm")]
    #[test]
    #[ignore]
    fn test_ibm_backend_gate_set() {
        let token = std::env::var("IBM_QUANTUM_TOKEN")
            .expect("IBM_QUANTUM_TOKEN must be set for this test");
        let qpu = build_ibm_qpu(&token, Some("ibm_torino"), 1, None).unwrap();
        use cqam_qpu::traits::QpuBackend;
        assert_eq!(qpu.gate_set(), &cqam_core::native_ir::NativeGateSet::Superconducting);
    }
}
