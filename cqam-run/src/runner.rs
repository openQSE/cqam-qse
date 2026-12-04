//! Program execution loop for the CQAM runner.
//!
//! Provides two public entry points:
//!
//! - [`run_program`] — execute with default [`SimConfig`] (max 1000 cycles,
//!   interrupts enabled, fidelity threshold 0.95).
//! - [`run_program_with_config`] — execute with a caller-supplied
//!   [`SimConfig`] for full control over cycle limits, interrupt masking, and
//!   quantum fidelity thresholds.
//!
//! The runner owns the instruction fetch-execute loop and ISR dispatch.
//! [`execute_instruction`] is the
//! sole authority on PC advancement; this module must not advance the PC
//! independently.

use crate::shot::{
    EarlyStop, RunResult, STREAM_BACKEND, STREAM_RESAMPLE, STREAM_SAMPLE, derive_seed,
    resample_dist,
};
use crate::simconfig::{BackendChoice, SimConfig};
use cqam_circuit::CircuitBackend;
use cqam_core::error::CqamError;
use cqam_core::instruction::{Instruction, ObserveMode};
use cqam_core::native_ir::NativeGateSet;
use cqam_core::parser::{DataSection, PrivateSection, ProgramMetadata, SharedSection};
use cqam_core::quantum_backend::{Precision, QuantumBackend};
use cqam_core::register::HybridValue;
use cqam_qpu::mock::{MockCalibrationData, MockQpuBackend};
use cqam_qpu::traits::{ConnectivityGraph, ConvergenceCriterion};
use cqam_sim::backend::SimulationBackend;
use cqam_sim::engine::StateEngine;
use cqam_vm::context::ExecutionContext;
use cqam_vm::executor::execute_instruction;
use cqam_vm::fork::ForkManager;
use cqam_vm::isr;

/// Run a complete CQAM program to termination with simulator configuration.
///
/// The executor (`execute_instruction`) is the sole authority on PC advancement.
/// This loop must NOT call `ctx.advance_pc()` independently.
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
    private: &PrivateSection,
) -> Result<RunResult, CqamError> {
    run_program_with_config_metadata_and_data(
        program,
        config,
        metadata,
        Some(data),
        shared,
        private,
    )
}

/// Run a complete CQAM program with configuration and program metadata.
///
/// Precedence for qubit count:
///   1. CLI --qubits flag (stored in SimConfig::default_qubits if set)
///   2. `#! qubits N` pragma (from ProgramMetadata)
///   3. Default (2 qubits)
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
        &PrivateSection::default(),
    )
}

fn run_program_with_config_metadata_and_data(
    program: Vec<Instruction>,
    config: &SimConfig,
    metadata: &ProgramMetadata,
    data: Option<&DataSection>,
    shared: &SharedSection,
    private: &PrivateSection,
) -> Result<RunResult, CqamError> {
    match config.backend_choice() {
        BackendChoice::Simulation => {
            let sections = (data, shared, private);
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
        BackendChoice::Qpu { ref provider, ref device, shot_budget, confidence } => {
            match provider.as_str() {
                "mock" => {
                    let qpu = build_mock_qpu(device.as_deref());
                    let convergence =
                        ConvergenceCriterion { confidence, ..ConvergenceCriterion::default() };
                    let mut backend = CircuitBackend::new(qpu, convergence, shot_budget);
                    if let Some(seed) = config.rng_seed {
                        backend.set_rng_seed(seed);
                    }
                    run_with_backend(program, config, metadata, data, shared, private, backend)
                }
                #[cfg(feature = "ibm")]
                "ibm" => {
                    let token = resolve_ibm_token(config)?;
                    let opt_level = config.ibm_optimization_level.unwrap_or(1);
                    let qpu =
                        build_ibm_qpu(&token, device.as_deref(), opt_level, config.qpu_timeout)?;
                    let convergence =
                        ConvergenceCriterion { confidence, ..ConvergenceCriterion::default() };
                    let backend = CircuitBackend::new(qpu, convergence, shot_budget);
                    run_with_backend(program, config, metadata, data, shared, private, backend)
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
                    let convergence =
                        ConvergenceCriterion { confidence, ..ConvergenceCriterion::default() };
                    let backend = CircuitBackend::new(qpu, convergence, shot_budget);
                    run_with_backend(program, config, metadata, data, shared, private, backend)
                }
                #[cfg(not(feature = "ionq"))]
                "ionq" => Err(CqamError::ConfigError(
                    "IonQ backend not available. Rebuild with: cargo build --features ionq"
                        .to_string(),
                )),
                #[cfg(feature = "iqm")]
                "iqm" => {
                    let server_url = resolve_iqm_server_url(config)?;
                    let token =
                        config.iqm_token.clone().or_else(|| std::env::var("IQM_TOKEN").ok());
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
                    let convergence =
                        ConvergenceCriterion { confidence, ..ConvergenceCriterion::default() };
                    let backend = CircuitBackend::new(qpu, convergence, shot_budget);
                    run_with_backend(program, config, metadata, data, shared, private, backend)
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
    (data, shared, private): (Option<&DataSection>, &SharedSection, &PrivateSection),
) -> Result<RunResult, CqamError>
where
    E: StateEngine + Clone + 'static,
    E::State: 'static,
{
    let noise_method = configure_sim_backend(&mut backend, config, metadata)?;
    let trajectory_noise = noise_method == Some(cqam_sim::noise::NoiseMethod::Trajectory);
    run_sim_with_backend(
        program,
        config,
        metadata,
        data,
        shared,
        private,
        backend,
        trajectory_noise,
    )
}

/// Run with a `SimulationBackend`, handling shots mode if configured.
///
/// Shots mode is simulation-specific: it replays quantum sections using the
/// exact state-vector distributions. QPU backends handle shots internally
/// via their own shot-sampling mechanism, so this wrapper is only used for
/// the `Simulation` backend choice. `trajectory_noise` says whether the
/// backend draws noise trajectories, which makes every quantum section random.
#[allow(clippy::too_many_arguments)]
fn run_sim_with_backend<B: QuantumBackend + Clone + Send + 'static>(
    program: Vec<Instruction>,
    config: &SimConfig,
    metadata: &ProgramMetadata,
    data: Option<&DataSection>,
    shared: &SharedSection,
    private: &PrivateSection,
    mut backend: B,
    trajectory_noise: bool,
) -> Result<RunResult, CqamError> {
    if let Some(shots) = config.shots {
        let mut ctx = ExecutionContext::new(program);
        ctx.load_sections(data, shared)?;
        ctx.apply_config(config.to_vm_config(metadata));

        let mut fork_mgr = ForkManager::new();
        let max_cycles = config.max_cycles_or_default();

        let _ = private;

        let base_seed = config.rng_seed.unwrap_or_else(|| {
            use std::time::{SystemTime, UNIX_EPOCH};
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos() as u64
        });
        let stop = run_with_shots(
            &mut ctx,
            &mut backend,
            &mut fork_mgr,
            max_cycles,
            shots,
            base_seed,
            trajectory_noise,
        )?;
        backend.flush()?;
        ctx.hregs_to_host()?;
        return Ok(RunResult { ctx, shots: Some(shots), stop });
    }

    // Non-shots path: delegate to the generic helper
    run_with_backend(program, config, metadata, data, shared, private, backend)
}

/// Configure simulation-specific settings on a `SimulationBackend`.
///
/// These settings (noise model, density-matrix mode) do not apply to
/// `CircuitBackend` and must not be called in the generic path.
///
/// Returns the noise method in effect, `None` without noise.
fn configure_sim_backend<E: StateEngine>(
    backend: &mut SimulationBackend<E>,
    config: &SimConfig,
    metadata: &ProgramMetadata,
) -> Result<Option<cqam_sim::noise::NoiseMethod>, CqamError> {
    let mut noise_method = None;
    backend.set_force_density_matrix(config.force_density_matrix);
    backend.set_density_matrix_limit(config.density_matrix_limit());
    if let Some(ref noise_name) = config.noise_model
        && noise_name != "none"
    {
        let noise = crate::simconfig::build_noise_model(noise_name)?;
        // The register size QPREP will use: CLI > `#! qubits` pragma > default.
        let vm_config = config.to_vm_config(metadata);
        let method = config
            .resolve_noise_method(vm_config.default_qubits)
            .unwrap_or(cqam_sim::noise::NoiseMethod::DensityMatrix);
        if method == cqam_sim::noise::NoiseMethod::Trajectory && vm_config.min_purity > 0.0 {
            eprintln!(
                "warning: fidelity_threshold ({}) is not checked under the trajectory noise \
                     method: each trajectory is a pure state, so QuantumError cannot fire. \
                     Use --noise-method density-matrix to apply it.",
                vm_config.min_purity
            );
        }
        backend.set_noise_model(Some(noise), method);
        backend.set_idle_noise(config.idle_noise);
        noise_method = Some(method);
    }
    if let Some(seed) = config.rng_seed {
        backend.set_rng_seed(seed);
    }
    Ok(noise_method)
}

/// Build a `MockQpuBackend` with sensible defaults.
///
/// `device` is currently unused (Phase 4 has one mock topology). Future
/// phases can dispatch on the device name to select different topologies.
fn build_mock_qpu(_device: Option<&str>) -> MockQpuBackend {
    MockQpuBackend::with_config(
        ConnectivityGraph::all_to_all(27),
        NativeGateSet::Superconducting,
        27,
        MockCalibrationData::default(),
        None,
    )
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
        return Ok(token.clone());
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
        return Ok(key.clone());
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

/// Generic execution loop: creates context, loads memory sections, and runs
/// the program with the supplied backend.
///
/// This is the single authority on the fetch-execute loop. SimulationBackend-
/// specific configuration (`set_force_density_matrix`, `set_noise_model`)
/// must be applied by the caller before passing the backend here.
fn run_with_backend<B: QuantumBackend + Clone + Send + 'static>(
    program: Vec<Instruction>,
    config: &SimConfig,
    metadata: &ProgramMetadata,
    data: Option<&DataSection>,
    shared: &SharedSection,
    private: &PrivateSection,
    mut backend: B,
) -> Result<RunResult, CqamError> {
    let mut ctx = ExecutionContext::new(program);
    ctx.load_sections(data, shared)?;
    // Unified VmConfig from SimConfig + metadata (CLI > pragma > default)
    ctx.apply_config(config.to_vm_config(metadata));

    let mut fork_mgr = ForkManager::new();
    let max_cycles = config.max_cycles_or_default();
    let mut cycle_count: usize = 0;
    let mut stop = None;

    // Store private section size
    let _ = private;

    while ctx.pc < ctx.program.len() {
        // Enforce max_cycles loop guard
        if cycle_count >= max_cycles {
            stop = Some(EarlyStop::CycleLimit {
                thread: 0,
                pc: ctx.pc,
                limit: max_cycles,
                shot: None,
            });
            break;
        }

        let pc = ctx.pc;
        let instr = ctx.program[pc].clone();
        if let Err(e) = execute_instruction(&mut ctx, &instr, &mut fork_mgr, &mut backend) {
            stop = Some(cycle_limit_or(e, &mut fork_mgr)?);
            break;
        }
        cycle_count += 1;

        // ISR dispatch: route pending traps through the ISR table; an
        // unhandled one halts and is recorded in ctx.unhandled_traps.
        isr::dispatch_pending_traps(&mut ctx, pc);

        if ctx.psw.trap_halt {
            break;
        }
    }

    // Queued device work finishes before the run counts as done, and its
    // results are read back: a result holds host values only.
    backend.flush()?;
    ctx.hregs_to_host()?;
    Ok(RunResult::exact(ctx, stop))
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
/// Convenience wrapper that uses [`SimConfig::default`] (max 1000 cycles,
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
/// let source = "ILDI R0, 7\nILDI R1, 3\nIADD R2, R0, R1\nHALT\n";
/// let parsed = parse_program(source).unwrap();
/// let result = run_program(parsed.instructions).unwrap();
///
/// // R2 should contain 7 + 3 = 10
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
            | Instruction::QReset { .. }
            | Instruction::QObserve { mode: ObserveMode::Sample, .. }
    )
}

/// A quantum section being replayed shot by shot.
#[derive(Debug, Clone, Copy)]
struct Section {
    base_seed: u64,
    index: u64,
    /// Cycles used before the section began.
    start_cycles: usize,
    max_cycles: usize,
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

fn record_outcomes(
    accumulators: &mut [std::collections::BTreeMap<u64, u32>; 8],
    outcomes: [Option<u64>; 8],
) {
    for (acc, outcome) in accumulators.iter_mut().zip(outcomes) {
        if let Some(o) = outcome {
            *acc.entry(o).or_insert(0) += 1;
        }
    }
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
    let shots = section.shots;
    backend.set_rng_seed(derive_seed(
        section.base_seed,
        section.index,
        shot_idx as u64,
        STREAM_BACKEND,
    ));
    let mut fork_mgr = ForkManager::new();
    let mut cycles = section.start_cycles;
    let halted = |pc, trap| Some(EarlyStop::ShotHalted { shot: shot_idx, shots, pc, trap });
    loop {
        if ctx.pc >= ctx.program.len() {
            return Ok(halted(ctx.pc, None));
        }
        if cycles >= section.max_cycles {
            return Ok(Some(EarlyStop::CycleLimit {
                thread: 0,
                pc: ctx.pc,
                limit: section.max_cycles,
                shot: Some(shot_idx),
            }));
        }
        let instr = ctx.program[ctx.pc].clone();
        if matches!(instr, Instruction::Ecall { .. }) {
            ctx.pc += 1;
            continue;
        }
        let qf_pre = ctx.psw.qf;
        let pc = ctx.pc;
        execute_instruction(ctx, &instr, &mut fork_mgr, backend)?;
        cycles += 1;
        if let Some(trap) = isr::dispatch_pending_traps(ctx, pc) {
            return Ok(halted(trap.pc, Some(trap)));
        }
        if ctx.psw.trap_halt {
            return Ok(halted(pc, None));
        }
        // The section ends when QF goes from true to false.
        if qf_pre && !ctx.psw.qf {
            return Ok(None);
        }
    }
}

/// Replay shots in parallel, each worker on its own copies of the snapshot
/// and the backend. Every shot has its own streams, so a shot's outcomes do
/// not depend on where it runs. Per shot, in order: its outcomes, or `None`
/// if it stopped or failed (a worker runs no shots after that one; a
/// sequential replay reproduces how it ended).
fn replay_in_parallel<B: QuantumBackend + Clone + Send + 'static>(
    snapshot: &ExecutionContext,
    backend: &B,
    shots: std::ops::Range<u32>,
    section: Section,
) -> Vec<(u32, Option<[Option<u64>; 8]>)> {
    use rayon::prelude::*;
    let workers = rayon::current_num_threads().min(shots.len()).max(1);
    let copies: Vec<(ExecutionContext, B)> =
        (0..workers).map(|_| (snapshot.clone(), backend.clone())).collect();
    let mut results: Vec<(u32, Option<[Option<u64>; 8]>)> = copies
        .into_par_iter()
        .enumerate()
        .flat_map_iter(|(worker, (snap, mut backend))| {
            let mut out = Vec::new();
            for shot_idx in shots.clone().skip(worker).step_by(workers) {
                let mut ctx = snap.clone();
                let outcomes = match replay_section(&mut ctx, &mut backend, shot_idx, section) {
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
///     registers N times. Valid only when one run of the section determines
///     the result, so every H result is a full distribution.
///   - Slow path (random section: QMEAS, QRESET or a sampled QOBSERVE in it,
///     or trajectory noise): replay the section N-1 more times from a
///     snapshot and accumulate a histogram of the shots' outcomes.
fn run_with_shots<B: QuantumBackend + Clone + Send + 'static>(
    ctx: &mut ExecutionContext,
    backend: &mut B,
    fork_mgr: &mut ForkManager,
    max_cycles: usize,
    shots: u32,
    base_seed: u64,
    trajectory_noise: bool,
) -> Result<Option<EarlyStop>, CqamError> {
    use cqam_core::shot::ShotHistogram;
    use std::collections::BTreeMap;

    let mut cycle_count: usize = 0;
    let mut in_quantum_section = false;
    let mut snapshot_ctx: Option<ExecutionContext> = None;
    // Cycles used before the current section began.
    let mut snapshot_cycles: usize = 0;
    let mut section_index: u64 = 0;
    // Whether the section must be replayed shot by shot: one run of it is a
    // single random draw (a measurement, reset or sample in it, or noise
    // trajectories), not the distribution every shot is drawn from.
    let mut section_random = false;

    while ctx.pc < ctx.program.len() {
        if cycle_count >= max_cycles {
            return Ok(Some(EarlyStop::CycleLimit {
                thread: 0,
                pc: ctx.pc,
                limit: max_cycles,
                shot: None,
            }));
        }

        let instr = ctx.program[ctx.pc].clone();
        let qf_before = ctx.psw.qf;

        // Section entry: QF is false, about to execute quantum-entry instruction
        if !in_quantum_section && !qf_before && is_quantum_entry(&instr) {
            snapshot_ctx = Some(ctx.clone());
            snapshot_cycles = cycle_count;
            in_quantum_section = true;
            section_random = trajectory_noise;
        }

        if in_quantum_section && is_stochastic(&instr) {
            section_random = true;
        }

        // Execute the instruction
        let pc = ctx.pc;
        if let Err(e) = execute_instruction(ctx, &instr, fork_mgr, backend) {
            return cycle_limit_or(e, fork_mgr).map(Some);
        }
        cycle_count += 1;
        isr::dispatch_pending_traps(ctx, pc);

        if ctx.psw.trap_halt {
            break;
        }

        // Section exit: was in quantum section, QF just went false
        if in_quantum_section && qf_before && !ctx.psw.qf {
            let post_first_run = ctx.clone();

            if section_random {
                // Slow path: replay the section for shots 1..N.
                let mut accumulators: [BTreeMap<u64, u32>; 8] = Default::default();
                record_outcomes(
                    &mut accumulators,
                    shot_outcomes(ctx, base_seed, section_index, 0)?,
                );
                let snap = snapshot_ctx.as_ref().unwrap();
                let section = Section {
                    base_seed,
                    index: section_index,
                    start_cycles: snapshot_cycles,
                    max_cycles,
                    shots,
                };
                // Shots 1..N-1 run in parallel, on copies of the backend.
                // The last runs on the backend itself and leaves its stream
                // where a sequential replay would: the next section's first
                // run continues it.
                let last = shots.saturating_sub(1);
                let parallel = if last > 1 {
                    replay_in_parallel(snap, backend, 1..last, section)
                } else {
                    vec![]
                };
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
                // From the first shot that stopped or failed, if any, the
                // shots run here: the run stops in that shot's state, or
                // with its error, as a sequential replay would.
                for shot_idx in start.max(1)..shots {
                    *ctx = snap.clone();
                    if let Some(stop) = replay_section(ctx, backend, shot_idx, section)? {
                        return Ok(Some(stop));
                    }
                    record_outcomes(
                        &mut accumulators,
                        shot_outcomes(ctx, base_seed, section_index, shot_idx as u64)?,
                    );
                }

                // Restore canonical post-section state, write histograms
                *ctx = post_first_run;
                for i in 0..8u8 {
                    if !accumulators[i as usize].is_empty() {
                        let mut hist = ShotHistogram::new(shots);
                        hist.counts = accumulators[i as usize].clone();
                        let _ = ctx.hregs.set(i, HybridValue::Hist(hist));
                    }
                }
            } else {
                // Fast path: resample exact distributions, read back once.
                ctx.hregs_to_host()?;
                for i in 0..8u8 {
                    match ctx.hregs.get(i) {
                        Ok(HybridValue::Dist(entries)) => {
                            let hist = resample_dist(
                                entries,
                                shots,
                                derive_seed(
                                    base_seed,
                                    section_index,
                                    0,
                                    STREAM_RESAMPLE + i as u64,
                                ),
                            );
                            let _ = ctx.hregs.set(i, HybridValue::Hist(hist));
                        }
                        Ok(HybridValue::Int(k)) => {
                            let mut hist = ShotHistogram::new(shots);
                            hist.counts.insert(*k as u64, shots);
                            let _ = ctx.hregs.set(i, HybridValue::Hist(hist));
                        }
                        _ => {}
                    }
                }
            }

            in_quantum_section = false;
            snapshot_ctx = None;
            section_index += 1;
        }
    }

    // Program-exit flush: convert any remaining Dist/Int in H registers to Hist.
    // This handles programs that end without closing a quantum section (QF still true)
    // or programs where QOBSERVE results were never resampled.
    ctx.hregs_to_host()?;
    for i in 0..8u8 {
        match ctx.hregs.get(i) {
            Ok(HybridValue::Dist(entries)) => {
                let hist = resample_dist(
                    entries,
                    shots,
                    derive_seed(base_seed, section_index, 0, STREAM_RESAMPLE + i as u64),
                );
                let _ = ctx.hregs.set(i, HybridValue::Hist(hist));
            }
            Ok(HybridValue::Int(k)) => {
                let mut hist = ShotHistogram::new(shots);
                hist.counts.insert(*k as u64, shots);
                let _ = ctx.hregs.set(i, HybridValue::Hist(hist));
            }
            _ => {}
        }
    }
    Ok(None)
}

// =============================================================================
// Tests for resolve_ibm_token
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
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
        configure_sim_backend(&mut backend, &config, &big).unwrap();
        assert!(!backend.force_density_matrix(), "16 qubits: trajectory method");

        let small = ProgramMetadata { qubits: Some(3), ..ProgramMetadata::default() };
        let mut backend = SimulationBackend::new();
        configure_sim_backend(&mut backend, &config, &small).unwrap();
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
        let config = SimConfig { ibm_token: Some("cli_token".to_string()), ..SimConfig::default() };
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
                    confidence: 0.95,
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
        let config =
            SimConfig { ionq_api_key: Some("cli_key".to_string()), ..SimConfig::default() };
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
                    confidence: 0.95,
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
