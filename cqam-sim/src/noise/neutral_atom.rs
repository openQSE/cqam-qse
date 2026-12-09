//! Neutral atom noise model (QuEra/Harvard-MIT Rydberg-class).

use super::{NoiseModel, channels};
use crate::complex::C64;
use serde::Deserialize;

/// Noise parameters for neutral atom (Rydberg) qubits.
#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct NeutralAtomNoise {
    /// T1 (trap lifetime) in seconds.
    pub t1: f64,
    /// T2 dephasing time in seconds.
    pub t2: f64,
    /// Rydberg two-qubit gate error probability.
    pub rydberg_error: f64,
    /// Rydberg gate duration in seconds.
    pub rydberg_gate_time: f64,
    /// Single-qubit gate error probability.
    pub single_gate_error: f64,
    /// Single-qubit gate duration in seconds.
    pub single_gate_time: f64,
    /// Atom loss probability per gate cycle.
    pub atom_loss_rate: f64,
    /// Position disorder: standard deviation of gate fidelity variation.
    pub position_disorder: f64,
    /// Readout error probability.
    pub readout_error: f64,
    /// Readout duration in seconds: the device clock advances by it; idle
    /// qubits do not decay during it.
    pub readout_time: f64,
    /// Feedforward latency in seconds: from a readout's end to the
    /// controller acting on its outcome (see
    /// [`NoiseModel::feedforward_latency`]).
    pub feedforward_latency: f64,
    /// Coherence time of the quantum memory (QMEM), in seconds (hyperfine ground states under dynamical decoupling: seconds).
    /// A stored state relaxes and dephases with T1 = T2 = `t_mem` for its
    /// time there ([`NoiseModel::kraus_memory`]).
    pub t_mem: f64,
}

impl Default for NeutralAtomNoise {
    fn default() -> Self {
        Self {
            t1: 4.0,
            t2: 10e-3,
            rydberg_error: 5e-3,
            rydberg_gate_time: 0.5e-6,
            single_gate_error: 3e-3,
            single_gate_time: 5e-6,
            atom_loss_rate: 3e-3,
            position_disorder: 1e-3,
            readout_error: 0.01,
            readout_time: 5e-3,
            feedforward_latency: 1e-3,
            t_mem: 1.0,
        }
    }
}

impl NoiseModel for NeutralAtomNoise {
    fn readout_noise(&self, probabilities: &mut [f64], _qubit: u8) {
        channels::apply_readout_confusion(probabilities, self.readout_error, self.readout_error);
    }

    fn bell_pair_fidelity(&self) -> f64 {
        1.0 - self.rydberg_error
    }

    // No kraus_prep: No thermal population for neutral atoms (optical pumping).

    fn name(&self) -> &str {
        "neutral-atom"
    }

    fn has_readout_noise(&self) -> bool {
        self.readout_error > 0.0
    }

    fn single_gate_time(&self) -> f64 {
        self.single_gate_time
    }
    fn two_gate_time(&self) -> f64 {
        self.rydberg_gate_time
    }

    fn readout_time(&self) -> f64 {
        self.readout_time
    }

    fn feedforward_latency(&self) -> f64 {
        self.feedforward_latency
    }

    fn kraus_single_gate(&self, _target_qubit: u8, gate_time: f64) -> Vec<Vec<[C64; 4]>> {
        let mut result = vec![channels::thermal_relaxation(self.t1, self.t2, gate_time, 0.0)];
        let total_error = (self.single_gate_error + self.position_disorder).min(1.0);
        if total_error > 0.0 {
            result.push(channels::depolarizing_single(total_error));
        }
        if self.atom_loss_rate > 0.0 {
            result.push(channels::amplitude_damping(self.atom_loss_rate));
        }
        result
    }

    fn kraus_two_qubit_gate(
        &self,
        _qubit_a: u8,
        _qubit_b: u8,
        _gate_time: f64,
    ) -> Vec<Vec<[C64; 16]>> {
        if self.rydberg_error > 0.0 {
            vec![channels::depolarizing_two_qubit(self.rydberg_error)]
        } else {
            vec![]
        }
    }

    fn kraus_two_qubit_per_qubit(&self, gate_time: f64) -> Vec<Vec<[C64; 4]>> {
        let mut result = vec![channels::thermal_relaxation(self.t1, self.t2, gate_time, 0.0)];
        if self.atom_loss_rate > 0.0 {
            result.push(channels::amplitude_damping(self.atom_loss_rate));
        }
        result
    }

    fn kraus_memory(&self, duration: f64) -> Vec<[C64; 4]> {
        channels::thermal_relaxation(self.t_mem, self.t_mem, duration, 0.0)
    }

    fn kraus_idle(&self, duration: f64) -> Vec<[C64; 4]> {
        channels::thermal_relaxation(self.t1, self.t2, duration, 0.0)
    }
}
