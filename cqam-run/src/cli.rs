//! The command-line options `cqam-run` and `cqam-dbg` share: the
//! simulation settings ([`SimArgs`]), each of which overrides the config
//! file's.

use clap::Args;
use cqam_core::config::DecoherenceMonitor;

use crate::simconfig::{SimConfig, parse_noise_method};

/// The simulation options of `cqam-run` and `cqam-dbg`, flattened into
/// each tool's own (`#[command(flatten)]`).
#[derive(Args, Debug, Clone, Default)]
pub struct SimArgs {
    /// TOML simulator config file
    #[arg(long = "config", value_name = "PATH")]
    pub config_path: Option<String>,

    /// Default qubits per quantum register, 1-16 (overrides `#! qubits`)
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u8).range(1..=16))]
    pub qubits: Option<u8>,

    /// Instruction cycles each thread may execute [default: 1000000]
    #[arg(long, value_name = "N")]
    pub max_cycles: Option<usize>,

    /// Represent quantum registers as density matrices (no statevector)
    #[arg(long)]
    pub density_matrix: bool,

    /// Largest density matrix to allocate, in GiB; 0 = unlimited [default: 8]
    #[arg(long, value_name = "GIB", value_parser = parse_gib)]
    pub max_dm_gib: Option<f64>,

    /// Noise profile (superconducting, trapped-ion, neutral-atom, photonic,
    /// spin) or a .toml profile file
    #[arg(long, value_name = "MODEL|PATH")]
    pub noise: Option<String>,

    /// Noise method: auto, density-matrix or trajectory [default: auto]
    #[arg(long, value_name = "METHOD", value_parser = |s: &str| parse_noise_method(s).map(|_| s.to_string()))]
    pub noise_method: Option<String>,

    /// Profile the predicted monitor estimates from, if not the noise
    /// profile: a drifted calibration [default: the noise profile]
    #[arg(long, value_name = "MODEL|PATH")]
    pub calibration: Option<String>,

    /// Decoherence monitor the fidelity threshold applies to: ideal (purity,
    /// or a trajectory's jumps) or predicted (estimated success probability
    /// from calibration) [default: ideal]
    #[arg(long, value_name = "MONITOR", value_parser = DecoherenceMonitor::parse)]
    pub monitor: Option<DecoherenceMonitor>,

    /// RNG seed for measurements and noise [default: random]
    #[arg(long, value_name = "N")]
    pub seed: Option<u64>,

    /// Turn every cache off: results are the same, only slower
    #[arg(long)]
    pub no_cache: bool,
}

/// A `--max-dm-gib` value: a finite, non-negative number of GiB.
fn parse_gib(text: &str) -> Result<f64, String> {
    match text.parse::<f64>() {
        Ok(gib) if gib.is_finite() && gib >= 0.0 => Ok(gib),
        _ => Err("expected a number of GiB (0 = unlimited)".to_string()),
    }
}

impl SimArgs {
    /// The settings these options give: the `--config` file's (the
    /// defaults without one), each overridden by its option if given.
    ///
    /// # Errors
    ///
    /// The config file cannot be read or parsed.
    pub fn config(&self) -> Result<SimConfig, String> {
        let mut config = match &self.config_path {
            Some(path) => SimConfig::load(path)
                .map_err(|e| format!("Could not load config '{}': {}", path, e))?,
            None => SimConfig::default(),
        };
        if let Some(n) = self.qubits {
            config.default_qubits = Some(n);
        }
        if let Some(n) = self.max_cycles {
            config.max_cycles = Some(n);
        }
        if self.density_matrix {
            config.force_density_matrix = true;
        }
        if let Some(gib) = self.max_dm_gib {
            config.max_density_matrix_gib = Some(gib);
        }
        if let Some(noise) = &self.noise {
            config.noise_model = Some(noise.clone());
        }
        if let Some(method) = &self.noise_method {
            config.noise_method = Some(method.clone());
        }
        if let Some(monitor) = self.monitor {
            config.monitor = Some(monitor);
        }
        if let Some(calibration) = &self.calibration {
            config.calibration = Some(calibration.clone());
        }
        if let Some(seed) = self.seed {
            config.rng_seed = Some(seed);
        }
        config.no_cache = self.no_cache;
        Ok(config)
    }
}
