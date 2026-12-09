//! Photonic qubit noise model (PsiQuantum/Xanadu-class).

use super::{NoiseModel, channels};
use crate::complex::C64;
use serde::Deserialize;

/// Noise parameters for photonic qubits.
#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PhotonicNoise {
    /// Photon loss per optical component in linear scale.
    pub loss_per_component: f64,
    /// Number of components per single-qubit gate.
    pub components_per_single_gate: u32,
    /// Number of components per two-qubit gate.
    pub components_per_two_gate: u32,
    /// Detector efficiency (0 to 1).
    pub detector_efficiency: f64,
    /// Dark count probability per detector per gate cycle.
    pub dark_count_prob: f64,
    /// Hong-Ou-Mandel visibility (0 to 1).
    pub hom_visibility: f64,
    /// Phase error standard deviation in radians.
    pub phase_error_std: f64,
    /// Fusion success probability (for FBQC): a fusion is heralded, and a
    /// teleportation retries a failed one with a fresh pair
    /// ([`NoiseModel::bell_pair_success`]).
    pub fusion_success_prob: f64,
    /// Feedforward latency in seconds: from a detection to the switch
    /// acting on it (see [`NoiseModel::feedforward_latency`]). Photons wait
    /// in a delay line meanwhile, and lose light there.
    pub feedforward_latency: f64,
    /// Loss of the delay lines photons wait in, in dB per km of fiber:
    /// light covers about 204 m of it per microsecond. Photons idle only
    /// there ([`NoiseModel::kraus_idle`]).
    pub delay_line_loss_db_per_km: f64,
}

impl Default for PhotonicNoise {
    fn default() -> Self {
        Self {
            loss_per_component: 0.023,
            components_per_single_gate: 3,
            components_per_two_gate: 6,
            detector_efficiency: 0.95,
            dark_count_prob: 1e-8,
            hom_visibility: 0.98,
            phase_error_std: 5e-3,
            fusion_success_prob: 0.5,
            feedforward_latency: 50e-9,
            delay_line_loss_db_per_km: 0.2,
        }
    }
}

/// Group velocity of light in optical fiber, in m/s (group index 1.468).
const FIBER_GROUP_VELOCITY: f64 = 299_792_458.0 / 1.468;

impl PhotonicNoise {
    /// Compute total transmission for a given number of components.
    fn transmission(&self, num_components: u32) -> f64 {
        (1.0 - self.loss_per_component).powi(num_components as i32)
    }

    /// The fraction of light a delay line keeps over `duration` seconds.
    pub fn delay_line_transmission(&self, duration: f64) -> f64 {
        let km = FIBER_GROUP_VELOCITY * duration.max(0.0) / 1000.0;
        10f64.powf(-self.delay_line_loss_db_per_km * km / 10.0)
    }
}

impl NoiseModel for PhotonicNoise {
    fn readout_noise(&self, probabilities: &mut [f64], _qubit: u8) {
        // Detector inefficiency modeled as readout confusion
        let p_miss = 1.0 - self.detector_efficiency;
        if p_miss > 0.0 || self.dark_count_prob > 0.0 {
            channels::apply_readout_confusion(probabilities, self.dark_count_prob, p_miss);
        }
    }

    /// A heralded fusion's pair: photons distinguishable with probability
    /// 1 - V leave the right and the wrong Bell state mixed, (1 + V)/2.
    fn bell_pair_fidelity(&self) -> f64 {
        (1.0 + self.hom_visibility) / 2.0
    }

    fn bell_pair_success(&self) -> f64 {
        self.fusion_success_prob
    }

    // No kraus_prep: No thermal population for photonic qubits.

    fn name(&self) -> &str {
        "photonic"
    }

    fn has_readout_noise(&self) -> bool {
        self.detector_efficiency < 1.0 || self.dark_count_prob > 0.0
    }

    fn single_gate_time(&self) -> f64 {
        // Photonic gates are effectively instantaneous (speed of light)
        0.0
    }

    fn two_gate_time(&self) -> f64 {
        0.0
    }

    fn feedforward_latency(&self) -> f64 {
        self.feedforward_latency
    }

    fn kraus_single_gate(&self, _target_qubit: u8, _gate_time: f64) -> Vec<Vec<[C64; 4]>> {
        let mut result = Vec::new();
        let eta = self.transmission(self.components_per_single_gate);
        if eta < 1.0 {
            result.push(channels::photon_loss(eta));
        }
        let lambda = self.phase_error_std * self.phase_error_std;
        if lambda > 0.0 {
            result.push(channels::phase_damping(lambda.min(1.0)));
        }
        result
    }

    fn kraus_two_qubit_gate(
        &self,
        _qubit_a: u8,
        _qubit_b: u8,
        _gate_time: f64,
    ) -> Vec<Vec<[C64; 16]>> {
        let hom_error = 1.0 - self.hom_visibility;
        if hom_error > 0.0 { vec![channels::depolarizing_two_qubit(hom_error)] } else { vec![] }
    }

    fn kraus_two_qubit_per_qubit(&self, _gate_time: f64) -> Vec<Vec<[C64; 4]>> {
        let mut result = Vec::new();
        let eta = self.transmission(self.components_per_two_gate);
        if eta < 1.0 {
            result.push(channels::photon_loss(eta));
        }
        let lambda = self.phase_error_std * self.phase_error_std;
        if lambda > 0.0 {
            result.push(channels::phase_damping(lambda.min(1.0)));
        }
        result
    }

    fn kraus_memory(&self, duration: f64) -> Vec<[C64; 4]> {
        // A photonic quantum memory is a delay line.
        self.kraus_idle(duration)
    }

    fn kraus_idle(&self, duration: f64) -> Vec<[C64; 4]> {
        // A waiting photon is in a delay line: loss for the fiber it covers.
        let eta = self.delay_line_transmission(duration);
        if eta < 1.0 {
            channels::photon_loss(eta)
        } else {
            vec![[C64::ONE, C64::ZERO, C64::ZERO, C64::ONE]]
        }
    }
}
