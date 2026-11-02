//! Simulation settings used by the debugger.

use std::fs;

use cqam_core::config::VmConfig;
use cqam_core::error::CqamError;
use cqam_core::parser::ProgramMetadata;
use serde::Deserialize;

/// Debugger settings loaded from TOML or supplied by the command line.
#[derive(Clone, Debug, Deserialize)]
pub struct SimConfig {
    pub fidelity_threshold: Option<f64>,
    pub max_cycles: Option<usize>,
    pub enable_interrupts: Option<bool>,
    pub default_qubits: Option<u8>,
    #[serde(default)]
    pub force_density_matrix: bool,
    pub default_threads: Option<u16>,
    pub rng_seed: Option<u64>,
    #[serde(default)]
    pub bell_pair_budget: Option<u32>,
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
