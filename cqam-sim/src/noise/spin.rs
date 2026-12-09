//! Spin qubit noise model (Silicon quantum dots).

use super::{NoiseModel, channels};
use crate::complex::C64;
use serde::Deserialize;

/// Noise parameters for semiconductor spin qubits.
#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SpinQubitNoise {
    /// T1 relaxation time in seconds.
    pub t1: f64,
    /// T2 (Hahn echo) dephasing time in seconds.
    pub t2: f64,
    /// T2* (free induction decay) time in seconds.
    pub t2_star: f64,
    /// Single-qubit gate error probability (depolarizing).
    pub single_gate_error: f64,
    /// Single-qubit gate duration in seconds.
    pub single_gate_time: f64,
    /// Exchange-based two-qubit gate error probability.
    pub exchange_error: f64,
    /// Two-qubit gate duration in seconds.
    pub two_gate_time: f64,
    /// Charge noise amplitude (dimensionless).
    pub charge_noise: f64,
    /// Readout error probability.
    pub readout_error: f64,
    /// Readout duration in seconds: the device clock advances by it; idle
    /// qubits do not decay during it.
    pub readout_time: f64,
    /// Feedforward latency in seconds: from a readout's end to the
    /// controller acting on its outcome (see
    /// [`NoiseModel::feedforward_latency`]).
    pub feedforward_latency: f64,
    /// Coherence time of the quantum memory (QMEM), in seconds (a nuclear spin memory: seconds).
    /// A stored state relaxes and dephases with T1 = T2 = `t_mem` for its
    /// time there ([`NoiseModel::kraus_memory`]).
    pub t_mem: f64,
    /// Nearest-neighbor capacitive crosstalk fraction. Not simulated.
    pub crosstalk_fraction: f64,
}

impl Default for SpinQubitNoise {
    fn default() -> Self {
        Self {
            t1: 10e-3,
            t2: 10e-3,
            t2_star: 20e-6,
            single_gate_error: 4e-4,
            single_gate_time: 1e-6,
            exchange_error: 5e-3,
            two_gate_time: 1e-6,
            charge_noise: 0.01,
            readout_error: 0.01,
            readout_time: 10e-6,
            feedforward_latency: 1e-6,
            t_mem: 1.0,
            crosstalk_fraction: 0.03,
        }
    }
}

impl NoiseModel for SpinQubitNoise {
    fn readout_noise(&self, probabilities: &mut [f64], _qubit: u8) {
        channels::apply_readout_confusion(probabilities, self.readout_error, self.readout_error);
    }

    fn bell_pair_fidelity(&self) -> f64 {
        1.0 - self.exchange_error
    }

    // No kraus_prep: Spin qubits: initialization by measurement-based reset, no thermal population.

    fn name(&self) -> &str {
        "spin"
    }

    fn has_readout_noise(&self) -> bool {
        self.readout_error > 0.0
    }

    fn single_gate_time(&self) -> f64 {
        self.single_gate_time
    }
    fn two_gate_time(&self) -> f64 {
        self.two_gate_time
    }

    fn readout_time(&self) -> f64 {
        self.readout_time
    }

    fn feedforward_latency(&self) -> f64 {
        self.feedforward_latency
    }

    fn kraus_single_gate(&self, _target_qubit: u8, gate_time: f64) -> Vec<Vec<[C64; 4]>> {
        let mut result = vec![channels::thermal_relaxation(self.t1, self.t2, gate_time, 0.0)];
        let total_error = (self.single_gate_error + self.charge_noise).min(1.0);
        if total_error > 0.0 {
            result.push(channels::depolarizing_single(total_error));
        }
        result
    }

    fn kraus_two_qubit_gate(
        &self,
        _qubit_a: u8,
        _qubit_b: u8,
        _gate_time: f64,
    ) -> Vec<Vec<[C64; 16]>> {
        if self.exchange_error > 0.0 {
            vec![channels::depolarizing_two_qubit(self.exchange_error)]
        } else {
            vec![]
        }
    }

    fn kraus_two_qubit_per_qubit(&self, gate_time: f64) -> Vec<Vec<[C64; 4]>> {
        let mut result = vec![channels::thermal_relaxation(self.t1, self.t2, gate_time, 0.0)];
        if self.charge_noise > 0.0 {
            result.push(channels::depolarizing_single(self.charge_noise.min(1.0)));
        }
        result
    }

    fn kraus_memory(&self, duration: f64) -> Vec<[C64; 4]> {
        channels::thermal_relaxation(self.t_mem, self.t_mem, duration, 0.0)
    }

    fn kraus_idle(&self, duration: f64) -> Vec<[C64; 4]> {
        channels::thermal_relaxation(self.t1, self.t2_star, duration, 0.0)
    }

    fn unmodelled_parameters(&self) -> Vec<&'static str> {
        if self.crosstalk_fraction != 0.0 { vec!["crosstalk_fraction"] } else { vec![] }
    }
}
