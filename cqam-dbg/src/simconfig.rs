//! Simulation settings used by the debugger.
//!
//! The TOML keys match `cqam-run`'s config file, so one file configures both
//! tools (keys the debugger does not use, such as `shots`, are ignored).

use std::fs;

use cqam_core::config::VmConfig;
use cqam_core::error::CqamError;
use cqam_core::parser::ProgramMetadata;
use cqam_sim::noise::NoiseMethod;
use serde::Deserialize;

/// Debugger settings loaded from TOML or supplied by the command line.
#[derive(Clone, Debug, Deserialize)]
pub struct SimConfig {
    pub fidelity_threshold: Option<f64>,
    pub max_cycles: Option<usize>,
    pub enable_interrupts: Option<bool>,
    pub default_qubits: Option<u8>,
    /// Represent every quantum register as a density matrix.
    #[serde(default)]
    pub force_density_matrix: bool,
    pub default_threads: Option<u16>,
    /// RNG seed for measurements and noise trajectories. `None` picks a
    /// random seed once per session; restarts reuse it either way.
    pub rng_seed: Option<u64>,
    #[serde(default)]
    pub bell_pair_budget: Option<u32>,
    /// Noise profile: a built-in name (see `cqam_sim::noise::BUILTIN_PROFILES`),
    /// a path to a `.toml` profile, or `none`.
    #[serde(default)]
    pub noise_model: Option<String>,
    /// Noise method: `density-matrix` or `trajectory`. `None` auto-selects
    /// from the register size.
    #[serde(default)]
    pub noise_method: Option<String>,
}

impl Default for SimConfig {
    fn default() -> Self {
        Self {
            fidelity_threshold: Some(0.95),
            max_cycles: Some(1000),
            enable_interrupts: Some(true),
            default_qubits: None,
            force_density_matrix: false,
            default_threads: None,
            rng_seed: None,
            bell_pair_budget: None,
            noise_model: None,
            noise_method: None,
        }
    }
}

impl SimConfig {
    /// Load debugger simulation settings from a TOML file.
    pub fn load(path: &str) -> Result<Self, CqamError> {
        let content = fs::read_to_string(path)?;
        toml::from_str(&content)
            .map_err(|e| CqamError::ConfigError(format!("Failed to parse config TOML: {}", e)))
    }

    /// The noise profile in effect, if any (`none` counts as no noise).
    pub fn noise_profile(&self) -> Option<&str> {
        self.noise_model.as_deref().filter(|name| *name != "none")
    }

    /// The requested noise method, or `None` for automatic selection.
    pub fn requested_noise_method(&self) -> Result<Option<NoiseMethod>, String> {
        match self.noise_method.as_deref() {
            None | Some("auto") => Ok(None),
            Some(name) => NoiseMethod::parse(name).map(Some).ok_or_else(|| {
                format!("Unknown noise method '{}'. Valid: auto, density-matrix, trajectory", name)
            }),
        }
    }

    /// Apply CLI settings, program pragmas, and VM defaults in that order.
    pub fn to_vm_config(&self, metadata: &ProgramMetadata) -> VmConfig {
        let mut vm = VmConfig::default();
        if let Some(threshold) = self.fidelity_threshold {
            vm.min_purity = threshold;
        }
        if let Some(qubits) = self.default_qubits.or(metadata.qubits) {
            vm.default_qubits = qubits;
        }
        vm.force_density_matrix = self.force_density_matrix;
        if let Some(budget) = self.bell_pair_budget {
            vm.bell_pair_budget = budget;
        }
        if let Some(threads) = self.default_threads.or(metadata.threads) {
            vm.default_threads = threads;
        }
        vm
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_cqam_run_config_keys() {
        let cfg: SimConfig = toml::from_str(
            "noise_model = \"trapped-ion\"\nnoise_method = \"trajectory\"\nshots = 100\n",
        )
        .unwrap();
        assert_eq!(cfg.noise_profile(), Some("trapped-ion"));
        assert_eq!(cfg.requested_noise_method(), Ok(Some(NoiseMethod::Trajectory)));
    }

    #[test]
    fn none_and_auto_mean_unset() {
        let cfg = SimConfig {
            noise_model: Some("none".into()),
            noise_method: Some("auto".into()),
            ..SimConfig::default()
        };
        assert_eq!(cfg.noise_profile(), None);
        assert_eq!(cfg.requested_noise_method(), Ok(None));
        let bad = SimConfig { noise_method: Some("exact".into()), ..SimConfig::default() };
        assert!(bad.requested_noise_method().is_err());
    }
}
