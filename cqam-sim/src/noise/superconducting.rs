//! Superconducting qubit noise model (IBM Eagle/Heron-class).

use super::{Erasure, NoiseModel, channels};
use crate::complex::C64;
use serde::Deserialize;

/// Noise parameters for superconducting transmon qubits.
#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SuperconductingNoise {
    /// T1 relaxation time in seconds.
    pub t1: f64,
    /// T2 dephasing time in seconds (must satisfy T2 <= 2*T1).
    pub t2: f64,
    /// Single-qubit gate error probability (depolarizing).
    pub single_gate_error: f64,
    /// Single-qubit gate duration in seconds.
    pub single_gate_time: f64,
    /// Two-qubit gate error probability (depolarizing).
    pub two_gate_error: f64,
    /// Two-qubit gate duration in seconds.
    pub two_gate_time: f64,
    /// Readout error probabilities: (P(1|0), P(0|1)).
    pub readout_error: (f64, f64),
    /// Readout duration in seconds: the device clock advances by it; idle
    /// qubits do not decay during it.
    pub readout_time: f64,
    /// Feedforward latency in seconds: from a readout's end to the
    /// controller acting on its outcome (see
    /// [`NoiseModel::feedforward_latency`]).
    pub feedforward_latency: f64,
    /// Coherence time of the quantum memory (QMEM), in seconds (a 3D cavity memory: milliseconds).
    /// A stored state relaxes and dephases with T1 = T2 = `t_mem` for its
    /// time there ([`NoiseModel::kraus_memory`]).
    pub t_mem: f64,
    /// ZZ crosstalk strength in radians per second. Not simulated.
    pub crosstalk_zz: f64,
    /// Leakage probability per gate, on each qubit it touches: an erasure
    /// ([`NoiseModel::erasure`]).
    pub leakage_rate: f64,
    /// Probability that a leak is heralded (erasure conversion and
    /// detection). 0 by default: a plain transmon does not see its leaks.
    pub erasure_herald_efficiency: f64,
    /// Thermal excited-state population at equilibrium.
    pub thermal_population: f64,
}

impl Default for SuperconductingNoise {
    fn default() -> Self {
        Self {
            t1: 300e-6,
            t2: 200e-6,
            single_gate_error: 3e-4,
            single_gate_time: 35e-9,
            two_gate_error: 7e-3,
            two_gate_time: 400e-9,
            readout_error: (0.01, 0.02),
            readout_time: 700e-9,
            feedforward_latency: 500e-9,
            t_mem: 1e-3,
            crosstalk_zz: 2.0 * std::f64::consts::PI * 50e3,
            leakage_rate: 5e-4,
            erasure_herald_efficiency: 0.0,
            thermal_population: 0.01,
        }
    }
}

impl NoiseModel for SuperconductingNoise {
    fn readout_noise(&self, probabilities: &mut [f64], _qubit: u8) {
        channels::apply_readout_confusion(
            probabilities,
            self.readout_error.0,
            self.readout_error.1,
        );
    }

    fn kraus_prep(&self) -> Vec<Vec<[C64; 4]>> {
        // Residual thermal excitation after reset.
        if self.thermal_population > 0.0 {
            vec![channels::bit_flip(self.thermal_population)]
        } else {
            vec![]
        }
    }

    fn bell_pair_fidelity(&self) -> f64 {
        1.0 - self.two_gate_error
    }

    fn name(&self) -> &str {
        "superconducting"
    }

    fn has_readout_noise(&self) -> bool {
        self.readout_error.0 > 0.0 || self.readout_error.1 > 0.0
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
        let mut result = vec![channels::thermal_relaxation(
            self.t1,
            self.t2,
            gate_time,
            self.thermal_population,
        )];
        if self.single_gate_error > 0.0 {
            result.push(channels::depolarizing_single(self.single_gate_error));
        }
        result
    }

    fn kraus_two_qubit_gate(
        &self,
        _qubit_a: u8,
        _qubit_b: u8,
        _gate_time: f64,
    ) -> Vec<Vec<[C64; 16]>> {
        if self.two_gate_error > 0.0 {
            vec![channels::depolarizing_two_qubit(self.two_gate_error)]
        } else {
            vec![]
        }
    }

    fn kraus_two_qubit_per_qubit(&self, gate_time: f64) -> Vec<Vec<[C64; 4]>> {
        vec![channels::thermal_relaxation(self.t1, self.t2, gate_time, self.thermal_population)]
    }

    fn kraus_memory(&self, duration: f64) -> Vec<[C64; 4]> {
        channels::thermal_relaxation(self.t_mem, self.t_mem, duration, 0.0)
    }

    fn kraus_idle(&self, duration: f64) -> Vec<[C64; 4]> {
        channels::thermal_relaxation(self.t1, self.t2, duration, self.thermal_population)
    }

    fn unmodelled_parameters(&self) -> Vec<&'static str> {
        [("crosstalk_zz", self.crosstalk_zz)]
            .into_iter()
            .filter(|&(_, value)| value != 0.0)
            .map(|(name, _)| name)
            .collect()
    }

    fn erasure(&self) -> Option<Erasure> {
        (self.leakage_rate > 0.0).then_some(Erasure {
            rate: self.leakage_rate,
            herald_efficiency: self.erasure_herald_efficiency,
        })
    }
}
