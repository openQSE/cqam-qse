//! Unified VM configuration for the CQAM virtual machine.
//!
//! [`VmConfig`] holds all runtime-tunable parameters that control quantum
//! fidelity thresholds, default qubit counts, backend selection, and
//! threading. It lives in `cqam-core` so that both the VM (`cqam-vm`) and
//! the runner (`cqam-run`) can share a single type without manual field
//! copying.

/// Unified configuration for the CQAM virtual machine.
///
/// Controls quantum fidelity thresholds, default register sizes,
/// backend selection, and parallelism settings. The runner deserializes
/// TOML into its own wrapper and converts to `VmConfig` before handing
/// it to the VM.
/// The decoherence monitor that sets DF's dynamic part and triggers the
/// quantum-error trap (`min_purity` is its threshold).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum DecoherenceMonitor {
    /// What a simulator knows and no QPU reports: a register's purity
    /// (a density matrix), or 0 once its trajectory has jumped (the
    /// trajectory noise method).
    #[default]
    Ideal,
    /// The estimated success probability from calibration: the product,
    /// over the noise since the register's preparation (gates, idling,
    /// mid-circuit readout), of each one's chance of no error. What
    /// hardware can provide for free, but blind to the actual state and to
    /// drift.
    Predicted,
}

impl DecoherenceMonitor {
    /// The monitors, by name.
    pub const ALL: [DecoherenceMonitor; 2] =
        [DecoherenceMonitor::Ideal, DecoherenceMonitor::Predicted];

    /// The monitor's name: `ideal` or `predicted`.
    pub fn name(self) -> &'static str {
        match self {
            DecoherenceMonitor::Ideal => "ideal",
            DecoherenceMonitor::Predicted => "predicted",
        }
    }

    /// The monitor named `name`.
    ///
    /// # Errors
    ///
    /// A message listing the valid names.
    pub fn parse(name: &str) -> Result<Self, String> {
        Self::ALL.into_iter().find(|m| m.name() == name).ok_or_else(|| {
            format!("Unknown decoherence monitor '{}'. Valid: ideal, predicted", name)
        })
    }
}

#[derive(Debug, Clone)]
pub struct VmConfig {
    /// Minimum acceptable purity Tr(rho^2).
    ///
    /// When purity drops below this value after a quantum operation, the VM
    /// raises int_quantum_err. A value of 0.0 disables the check.
    /// Default: 0.0 (disabled; the runner wires the configured threshold).
    pub min_purity: f64,

    /// The monitor whose reading `min_purity` bounds and DF's dynamic part
    /// follows. Default: [`DecoherenceMonitor::Ideal`].
    pub monitor: DecoherenceMonitor,

    /// Default number of qubits per quantum register for `QPREP`.
    ///
    /// This value is used when no kernel-level qubit count is specified.
    /// Default: 2 (4-state distribution).
    pub default_qubits: u8,

    /// Force use of the density-matrix backend for all quantum registers.
    ///
    /// When `true`, `QPREP` always allocates a full density matrix even when
    /// a statevector would suffice. Default: `false`.
    pub force_density_matrix: bool,

    /// Default number of threads for HFORK parallelism.
    /// Default: 1 (single-threaded). Overridden by --threads CLI flag.
    pub default_threads: u16,

    /// Initial Bell pair budget for QSTORE/QLOAD teleportation. 0 = unlimited.
    pub bell_pair_budget: u32,

    /// Whether maskable traps (Arithmetic, QuantumError, SyncFailure) are
    /// dispatched. When `false` they are acknowledged and discarded: no
    /// handler runs and the thread does not halt. Default: `true`.
    pub enable_interrupts: bool,

    /// Cycle limit per thread, counting from the start of the program (a
    /// worker's count starts where thread 0's was at HFORK). Worker threads
    /// that reach it stop with `CqamError::CycleLimitExceeded`; thread 0's
    /// limit is enforced by the front end's run loop. `None` = no limit.
    pub max_cycles: Option<usize>,

    /// Whether observations are measured frequencies, as on a QPU, rather
    /// than exact probabilities. `print_hist` labels a distribution
    /// `measured` instead of `exact`. Default: `false`.
    pub measured: bool,
}

impl Default for VmConfig {
    fn default() -> Self {
        Self {
            min_purity: 0.0,
            monitor: DecoherenceMonitor::Ideal,
            default_qubits: 2, // backward compatible with current 4-state tests
            force_density_matrix: false,
            default_threads: 1,
            bell_pair_budget: 256,
            enable_interrupts: true,
            max_cycles: None,
            measured: false,
        }
    }
}
