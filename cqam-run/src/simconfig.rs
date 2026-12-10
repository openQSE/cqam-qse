//! Simulator configuration for the CQAM runner.
//!
//! [`SimConfig`] is loaded from a TOML file at startup (via `--config`) or
//! constructed with [`SimConfig::default`]. It controls cycle limits, interrupt
//! masking, and the quantum fidelity threshold that triggers a
//! `QuantumError` interrupt when a register's superposition or entanglement
//! metric drops below the specified value.
//!
//! # TOML format
//!
//! ```toml
//! fidelity_threshold = 0.95
//! monitor            = "ideal"     # or "predicted"
//! calibration        = "trapped-ion" # the predicted monitor's profile
//! max_cycles         = 1000000
//! enable_interrupts  = true
//! default_qubits     = 2
//! ```

use cqam_core::config::{DecoherenceMonitor, VmConfig};
use cqam_core::error::CqamError;
use cqam_core::parser::ProgramMetadata;
use cqam_core::quantum_backend::Precision;
use cqam_qpu::traits::ConvergenceCriterion;
use serde::Deserialize;
use std::fmt;
use std::fs;

// =============================================================================
// Secret
// =============================================================================

/// A credential. Its `Debug` form is `"***"`, so a printed configuration
/// (`--verbose` prints one) cannot leak it.
#[derive(Clone, PartialEq, Eq)]
pub struct Secret(String);

impl Secret {
    /// The credential itself, for its provider.
    pub fn expose(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for Secret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("\"***\"")
    }
}

impl From<String> for Secret {
    fn from(value: String) -> Self {
        Secret(value)
    }
}

impl From<&str> for Secret {
    fn from(value: &str) -> Self {
        Secret(value.to_string())
    }
}

/// A config file's `monitor`: a monitor's name.
fn deserialize_monitor<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<DecoherenceMonitor>, D::Error> {
    let name = String::deserialize(deserializer)?;
    DecoherenceMonitor::parse(&name).map(Some).map_err(serde::de::Error::custom)
}

/// A noise method's name: `auto` (`None`: chosen from the register size),
/// `density-matrix` or `trajectory`.
///
/// # Errors
///
/// Any other name.
pub fn parse_noise_method(name: &str) -> Result<Option<cqam_sim::noise::NoiseMethod>, String> {
    if name == "auto" {
        return Ok(None);
    }
    cqam_sim::noise::NoiseMethod::parse(name).map(Some).ok_or_else(|| {
        format!("Unknown noise method '{}'. Valid: auto, density-matrix, trajectory", name)
    })
}

// =============================================================================
// BackendChoice
// =============================================================================

/// Which execution backend to use for this run.
#[derive(Debug, Clone, Default)]
pub enum BackendChoice {
    /// Full statevector / density-matrix simulation (default).
    #[default]
    Simulation,
    /// QPU execution via circuit compilation and submission.
    Qpu {
        /// Provider name: "mock", "ibm", "ionq", or "iqm".
        provider: String,
        /// Device name (provider-specific, optional).
        device: Option<String>,
        /// Shot budget of each observation (`qobserve`).
        shot_budget: u32,
        /// When an observation's shots stop: its confidence, error and
        /// batch sizes (`--qpu-confidence`, `--qpu-error`,
        /// `--qpu-min-batch`, `--qpu-max-batch`).
        convergence: ConvergenceCriterion,
    },
}

/// Default minimum purity before a QuantumError trap.
pub const DEFAULT_FIDELITY_THRESHOLD: f64 = 0.95;

/// Default instruction-cycle limit: enough for a variational loop or a
/// grid search, and about a second of a runaway classical loop.
pub const DEFAULT_MAX_CYCLES: usize = 1_000_000;

/// Default shot budget of a run on a QPU provider (`--qpu-shots`).
pub const DEFAULT_QPU_SHOTS: u32 = 4096;

/// Default shot budget on the mock QPU, whose shots cost nothing.
pub const DEFAULT_MOCK_QPU_SHOTS: u32 = 8192;

fn default_fidelity_threshold() -> Option<f64> {
    Some(DEFAULT_FIDELITY_THRESHOLD)
}

/// Simulator configuration loaded from a TOML file or built from defaults.
///
/// Shared by `cqam-run` and `cqam-dbg`, so one file configures both.
/// All fields are `Option<T>` to support partial TOML files; `None` means
/// "use the hardcoded default" and is handled by the runner at startup.
/// A key that is not a field is an error, so a misspelt one is not
/// silently ignored; the fields set from the command line only (`backend`
/// and the QPU settings) cannot be read from a file.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SimConfig {
    /// Minimum acceptable purity Tr(rho^2) of a quantum register.
    ///
    /// When a quantum operation leaves a register's purity below this value,
    /// the VM raises a QuantumError trap; without a handler (SETIV) the
    /// program halts. `0` disables the check. Default: `0.95`, also when a
    /// config file omits the key. Under the trajectory noise method each
    /// trajectory is a pure state; the trap fires at a register's first
    /// quantum jump (an error event) instead.
    #[serde(default = "default_fidelity_threshold")]
    pub fidelity_threshold: Option<f64>,

    /// The decoherence monitor `fidelity_threshold` applies to: `ideal`
    /// (a register's purity, or its trajectory's jumps; the default) or
    /// `predicted` (the estimated success probability from the noise
    /// model's calibration).
    #[serde(default, deserialize_with = "deserialize_monitor")]
    pub monitor: Option<DecoherenceMonitor>,

    /// Maximum number of instructions to execute before forcing a halt.
    ///
    /// Prevents infinite loops in untrusted programs. Default:
    /// [`DEFAULT_MAX_CYCLES`].
    pub max_cycles: Option<usize>,

    /// Whether maskable interrupts (Arithmetic, QuantumError, SyncFailure) are
    /// dispatched through the ISR table.
    ///
    /// When `false`, all maskable traps are silently discarded.
    /// Default: `true`.
    pub enable_interrupts: Option<bool>,

    /// Qubits per quantum register (1-16) from the command line
    /// (`--qubits`): overrides the program's `#! qubits` pragma.
    /// Default: None (the pragma, else [`Self::file_qubits`], else 2).
    #[serde(skip)]
    pub default_qubits: Option<u8>,

    /// Qubits per quantum register (1-16) from the config file's
    /// `default_qubits` key, for programs without a `#! qubits` pragma.
    #[serde(rename = "default_qubits")]
    pub file_qubits: Option<u8>,

    /// Force use of the density-matrix backend for all quantum registers.
    ///
    /// When `true`, quantum registers always use the full 2^n x 2^n density
    /// matrix representation, even when a statevector backend would be more
    /// memory-efficient. Useful for debugging mixed-state behavior or when
    /// decoherence modeling is required.
    /// Default: `false`.
    #[serde(default)]
    pub force_density_matrix: bool,

    /// Thread count for HFORK parallelism (1-256) from the command line
    /// (`--threads`): overrides the program's `#! threads` pragma.
    /// Default: None (the pragma, else [`Self::file_threads`], else 1).
    #[serde(skip)]
    pub default_threads: Option<u16>,

    /// Thread count for HFORK (1-256) from the config file's
    /// `default_threads` key, for programs without a `#! threads` pragma.
    #[serde(rename = "default_threads")]
    pub file_threads: Option<u16>,

    /// RNG seed for reproducible quantum measurements.
    /// Default: None (a random seed for each run, see
    /// [`seed_or_random`](Self::seed_or_random)).
    pub rng_seed: Option<u64>,

    /// Number of shots for QPU-realistic sampling mode.
    /// When set, measurement distributions are resampled N times
    /// to produce shot histograms instead of exact distributions.
    /// Default: None (exact simulation).
    #[serde(default)]
    pub shots: Option<u32>,

    /// Noise model name: "none", "superconducting", "trapped-ion",
    /// "neutral-atom", "photonic", "spin".
    #[serde(default)]
    pub noise_model: Option<String>,

    /// Noise simulation method override.
    #[serde(default)]
    pub noise_method: Option<String>,

    /// The noise profile the predicted monitor estimates from, when it is
    /// not `noise_model`: a calibration that has drifted from the device.
    /// Default: None (the noise profile's own).
    #[serde(default)]
    pub calibration: Option<String>,

    /// Let the qubits a gate does not act on decay for its duration
    /// (gates run one after another). Default: false.
    #[serde(default)]
    pub idle_noise: bool,

    /// State engine of the simulation backend: "cpu" (f64, the default)
    /// or "wgpu" (a GPU through wgpu, at `precision`; cqam-run built with
    /// the `gpu` feature).
    #[serde(default)]
    pub engine: Option<String>,

    /// Arithmetic of the wgpu engine: "f32" (the default), "df64" (double
    /// precision emulated with pairs of f32, on every GPU) or "f64"
    /// (native, on GPUs that have it; not Metal). The cpu engine computes
    /// in f64 and accepts only "f64".
    #[serde(default)]
    pub precision: Option<String>,

    /// Bell pair budget for QSTORE/QLOAD teleportation. 0 = unlimited.
    /// Default: None (use VmConfig default of 256).
    #[serde(default)]
    pub bell_pair_budget: Option<u32>,

    /// Backend selection. Set via CLI flags; not deserialized from TOML.
    /// Default: Simulation.
    #[serde(skip)]
    pub backend: Option<BackendChoice>,

    /// IBM Quantum API token (from --ibm-token CLI flag).
    /// Not persisted in TOML -- tokens should not be written to config files.
    #[serde(skip)]
    pub ibm_token: Option<Secret>,

    /// IonQ Cloud API key (from --ionq-api-key CLI flag or IONQ_API_KEY env var).
    /// Not persisted in TOML -- tokens should not be written to config files.
    #[serde(skip)]
    pub ionq_api_key: Option<Secret>,

    /// IQM Server URL (from --iqm-server-url or IQM_SERVER_URL).
    #[serde(skip)]
    pub iqm_server_url: Option<String>,

    /// IQM bearer token (from --iqm-token or IQM_TOKEN).
    #[serde(skip)]
    pub iqm_token: Option<Secret>,

    /// IBM transpiler optimization level (0-3, from --ibm-optimization-level).
    /// Forwarded to `qk_transpile` during circuit compilation.
    #[serde(skip)]
    pub ibm_optimization_level: Option<u8>,

    /// QPU job polling timeout in seconds (from --qpu-timeout).
    #[serde(skip)]
    pub qpu_timeout: Option<u64>,

    /// Whether each `ecall`'s output is a JSON Lines record on stdout
    /// (from --output jsonl).
    #[serde(skip)]
    pub json_output: bool,

    /// Whether every cache is off (from --no-cache). Caches change no
    /// result, so this is a diagnostic switch, not a setting of the file.
    #[serde(skip)]
    pub no_cache: bool,

    /// Largest density matrix the simulator may allocate, in GiB. A QPREP
    /// (or tensor product) that would exceed it fails with an error instead
    /// of exhausting memory. `0` = unlimited. Default: 8 (up to 14 qubits).
    #[serde(default)]
    pub max_density_matrix_gib: Option<f64>,
}

impl Default for SimConfig {
    fn default() -> Self {
        SimConfig {
            fidelity_threshold: Some(0.95),
            monitor: None,
            max_cycles: Some(DEFAULT_MAX_CYCLES),
            enable_interrupts: Some(true),
            default_qubits: None, // use VM default (2 qubits)
            file_qubits: None,
            force_density_matrix: false,
            default_threads: None,
            file_threads: None,
            rng_seed: None,
            shots: None,
            noise_model: None,
            noise_method: None,
            calibration: None,
            idle_noise: false,
            engine: None,
            precision: None,
            bell_pair_budget: None,
            backend: None,
            ibm_token: None,
            ibm_optimization_level: None,
            ionq_api_key: None,
            iqm_server_url: None,
            iqm_token: None,
            qpu_timeout: None,
            json_output: false,
            no_cache: false,
            max_density_matrix_gib: None,
        }
    }
}

impl SimConfig {
    /// Resolve the backend choice, defaulting to `Simulation`.
    pub fn backend_choice(&self) -> BackendChoice {
        self.backend.clone().unwrap_or_default()
    }

    /// Load simulator configuration from a TOML file.
    ///
    /// # Errors
    ///
    /// Returns [`CqamError::IoError`] if the file cannot be read, or
    /// [`CqamError::ConfigError`] if the TOML cannot be parsed.
    pub fn load(path: &str) -> Result<Self, CqamError> {
        let content = fs::read_to_string(path)?;
        toml::from_str(&content)
            .map_err(|e| CqamError::ConfigError(format!("Failed to parse config TOML: {}", e)))
    }

    /// The noise profile in effect, if any (`none` counts as no noise).
    pub fn noise_profile(&self) -> Option<&str> {
        self.noise_model.as_deref().filter(|name| *name != "none")
    }

    /// The explicitly requested noise method; `None` for automatic selection.
    pub fn requested_noise_method(&self) -> Result<Option<cqam_sim::noise::NoiseMethod>, String> {
        self.noise_method.as_deref().map_or(Ok(None), parse_noise_method)
    }

    /// The explicitly requested precision; `None` for the engine's default.
    pub fn requested_precision(&self) -> Result<Option<Precision>, String> {
        match self.precision.as_deref() {
            None => Ok(None),
            Some("f32") => Ok(Some(Precision::F32)),
            Some("df64") => Ok(Some(Precision::Df64)),
            Some("f64") => Ok(Some(Precision::F64)),
            Some(name) => Err(format!("unknown precision: '{}'. Valid: f32, df64, f64", name)),
        }
    }

    /// A run's seed: `rng_seed`, or a [`random_seed`]. Drawn once for a run,
    /// it seeds its simulator and its shots' streams.
    pub fn seed_or_random(&self) -> u64 {
        self.rng_seed.unwrap_or_else(random_seed)
    }

    /// The cycle limit in effect (`max_cycles`, or [`DEFAULT_MAX_CYCLES`]).
    pub fn max_cycles_or_default(&self) -> usize {
        self.max_cycles.unwrap_or(DEFAULT_MAX_CYCLES)
    }

    /// The density-matrix size limit in bytes; `None` means unlimited.
    pub fn density_matrix_limit(&self) -> Option<u64> {
        match self.max_density_matrix_gib {
            None => Some(cqam_sim::constants::DEFAULT_DENSITY_MATRIX_LIMIT),
            Some(gib) if gib > 0.0 => Some((gib * (1u64 << 30) as f64) as u64),
            Some(_) => None,
        }
    }

    /// The noise method used when none is requested, for registers of
    /// `num_qubits` qubits: the automatic choice, which allows smaller
    /// density matrices for shots than for a single run.
    pub fn auto_noise_method(&self, num_qubits: u8) -> cqam_sim::noise::NoiseMethod {
        cqam_sim::noise::NoiseMethod::auto_select(num_qubits, self.shots.is_some())
    }

    /// The noise method in effect for registers of `num_qubits` qubits:
    /// `None` without noise, otherwise the requested method or
    /// [`auto_noise_method`](Self::auto_noise_method).
    ///
    /// # Errors
    ///
    /// An unknown method name (see
    /// [`requested_noise_method`](Self::requested_noise_method)).
    pub fn noise_method_for(
        &self,
        num_qubits: u8,
    ) -> Result<Option<cqam_sim::noise::NoiseMethod>, String> {
        if self.noise_profile().is_none() {
            return Ok(None);
        }
        let requested = self.requested_noise_method()?;
        Ok(Some(requested.unwrap_or_else(|| self.auto_noise_method(num_qubits))))
    }

    /// Convert this runner config into a [`VmConfig`]. Qubit and thread
    /// counts take the precedence command line > pragma > config file >
    /// VM default.
    pub fn to_vm_config(&self, metadata: &ProgramMetadata) -> VmConfig {
        let mut vm = VmConfig::default();

        if let Some(threshold) = self.fidelity_threshold {
            vm.min_purity = threshold;
        }
        vm.monitor = self.monitor.unwrap_or_default();

        if let Some(qubits) = self.default_qubits.or(metadata.qubits).or(self.file_qubits) {
            vm.default_qubits = qubits;
        }

        vm.force_density_matrix = self.force_density_matrix;
        vm.measured = matches!(self.backend_choice(), BackendChoice::Qpu { .. });

        if let Some(budget) = self.bell_pair_budget {
            vm.bell_pair_budget = budget;
        }

        vm.enable_interrupts = self.enable_interrupts.unwrap_or(true);
        // Worker threads stop at the same per-thread limit.
        vm.max_cycles = Some(self.max_cycles_or_default());

        if let Some(threads) = self.default_threads.or(metadata.threads).or(self.file_threads) {
            vm.default_threads = threads;
        }

        vm
    }
}

/// A random seed, for runs that did not ask for one.
pub fn random_seed() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64);
    let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
    hasher.write_u64(nanos);
    hasher.finish()
}

/// Construct a noise model from a model name string or a `.toml` file path.
///
/// Shared with the debugger; see [`cqam_sim::noise::profile::build_noise_model`].
pub use cqam_sim::noise::profile::build_noise_model;
