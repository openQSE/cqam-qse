//! Noise model framework for quantum simulation.
//!
//! Provides the `NoiseModel` trait, Kraus channel library, trajectory
//! sampling, and five modality-specific noise profiles.
//!
//! # What is not simulated
//!
//! - Idle decoherence, by default. CQAM programs have no gate schedule:
//!   instructions run one after another, and nothing says which gates would
//!   run in parallel on hardware. By default T1/T2 decay is applied only to
//!   the qubits a gate acts on, for that gate's duration.
//!   `SimulationBackend::set_idle_noise(true)` (config `idle_noise = true`,
//!   `cqam-run --idle-noise`) schedules gates one after another instead: the
//!   register's other qubits decay with [`NoiseModel::kraus_idle`] for each
//!   gate's duration, which over-counts decay for gates hardware runs in
//!   parallel. Kernels act on the whole register and leave no qubit idle.
//!   A readout's `readout_time` advances the device clock (see
//!   `feedforward_latency`) but decays no idle qubit.
//! - Feedforward stalls: each profile has a `feedforward_latency`, the time
//!   from a readout to the controller acting on its outcome. A branch on
//!   an outcome, or a gate that takes one as an operand, before that time
//!   stalls, and every qubit of every live register decays with
//!   [`NoiseModel::kraus_idle`] while it waits, with or without idle noise.
//!   The default latencies are orders of magnitude, not a device's figures:
//!   set the field in a profile file to model one.
//! - Crosstalk, leakage and shuttling heating. Profiles accept these
//!   parameters, but no channel uses them; [`profile::build_noise_model`]
//!   prints a warning (once per process) when a profile sets one to a
//!   non-zero value. See [`NoiseModel::unmodelled_parameters`].

pub mod channels;
pub mod neutral_atom;
pub mod photonic;
pub mod profile;
pub mod spin;
pub mod superconducting;
pub mod trajectory;
pub mod trapped_ion;

use crate::complex::C64;
use crate::density_matrix::DensityMatrix;
use cqam_engine::prim::Prim;
use rand_chacha::ChaCha8Rng;

pub use neutral_atom::NeutralAtomNoise;
pub use photonic::PhotonicNoise;
pub use profile::{BUILTIN_PROFILES, build_noise_model};
pub use spin::SpinQubitNoise;
pub use superconducting::SuperconductingNoise;
pub use trapped_ion::TrappedIonNoise;

/// Leakage as erasure ([`NoiseModel::erasure`]): after each gate, each
/// qubit it touches leaks out of the qubit space with probability `rate`,
/// and its state is lost (the simulator depolarizes it fully). The device
/// heralds a leak with probability `herald_efficiency`: erasure
/// conversion, which tells a decoder where the error is.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Erasure {
    /// Probability per gate, per qubit it touches, of an erasure.
    pub rate: f64,
    /// Probability that an erasure is heralded.
    pub herald_efficiency: f64,
}

/// Noise simulation method.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NoiseMethod {
    /// Deterministic Kraus on density matrix. O(4^n).
    DensityMatrix,
    /// Stochastic trajectory on statevector. O(2^n) per shot.
    Trajectory,
}

/// Backend-agnostic noise model interface.
///
/// A model supplies its channels as Kraus operators (the `kraus_*`
/// methods). The density-matrix method (`post_*`, `idle_noise`,
/// `prep_noise`) and the trajectory method (`trajectory_*`) both apply those
/// channels, in the same order, so averaging trajectories gives the
/// density-matrix result.
///
/// Implementations must be Send + Sync to support shot-mode parallelism.
/// The `gate_time` parameter is in seconds (SI units).
pub trait NoiseModel: Send + Sync {
    /// The channels after a single-qubit gate on `target_qubit`, in the
    /// order they apply: the [`NoiseModel::kraus_single_gate`] channels.
    fn single_gate_channels(&self, target_qubit: u8, gate_time: f64) -> Vec<Prim> {
        let kraus = self.kraus_single_gate(target_qubit, gate_time);
        kraus.into_iter().map(|k| channel(&[target_qubit], k)).collect()
    }

    /// The channels after a two-qubit gate on `(qubit_a, qubit_b)`, in the
    /// order they apply: each [`NoiseModel::kraus_two_qubit_per_qubit`]
    /// channel on both qubits, then the [`NoiseModel::kraus_two_qubit_gate`]
    /// channels.
    fn two_qubit_gate_channels(&self, qubit_a: u8, qubit_b: u8, gate_time: f64) -> Vec<Prim> {
        let mut channels = Vec::new();
        for k in self.kraus_two_qubit_per_qubit(gate_time) {
            channels.push(channel(&[qubit_a], k.clone()));
            channels.push(channel(&[qubit_b], k));
        }
        let two = self.kraus_two_qubit_gate(qubit_a, qubit_b, gate_time);
        channels.extend(two.into_iter().map(|k| channel(&[qubit_a, qubit_b], k)));
        channels
    }

    /// The channels of state preparation on a register of `num_qubits`
    /// qubits: each [`NoiseModel::kraus_prep`] channel on every qubit.
    fn prep_channels(&self, num_qubits: u8) -> Vec<Prim> {
        let kraus = self.kraus_prep();
        kraus
            .into_iter()
            .flat_map(|k| (0..num_qubits).map(move |q| channel(&[q], k.clone())))
            .collect()
    }

    /// The channels of `duration` seconds of idling on `qubits`: the
    /// [`NoiseModel::kraus_idle`] channel on each.
    fn idle_channels(&self, qubits: &[u8], duration: f64) -> Vec<Prim> {
        let kraus = self.kraus_idle(duration);
        qubits.iter().map(|&q| channel(&[q], kraus.clone())).collect()
    }

    /// Apply noise after a single-qubit gate on `target_qubit`
    /// ([`NoiseModel::single_gate_channels`]).
    fn post_single_gate(&self, state: &mut DensityMatrix, target_qubit: u8, gate_time: f64) {
        self.single_gate_channels(target_qubit, gate_time).iter().for_each(|c| state.apply_prim(c));
    }

    /// Apply noise after a two-qubit gate on `(qubit_a, qubit_b)`
    /// ([`NoiseModel::two_qubit_gate_channels`]).
    fn post_two_qubit_gate(
        &self,
        state: &mut DensityMatrix,
        qubit_a: u8,
        qubit_b: u8,
        gate_time: f64,
    ) {
        let channels = self.two_qubit_gate_channels(qubit_a, qubit_b, gate_time);
        channels.iter().for_each(|c| state.apply_prim(c));
    }

    /// Apply idle decoherence for `duration` seconds on all qubits: the
    /// [`NoiseModel::kraus_idle`] channel on each.
    ///
    /// The backend applies [`NoiseModel::kraus_idle`] directly to the idle
    /// qubits instead (see the module documentation).
    fn idle_noise(&self, state: &mut DensityMatrix, duration: f64) {
        let qubits: Vec<u8> = (0..state.num_qubits()).collect();
        self.idle_channels(&qubits, duration).iter().for_each(|c| state.apply_prim(c));
    }

    /// Apply readout noise to measurement probabilities.
    fn readout_noise(&self, probabilities: &mut [f64], qubit: u8);

    /// Per-qubit Kraus channels of state-preparation error, applied in
    /// sequence to every qubit of a freshly prepared register. Default: none.
    fn kraus_prep(&self) -> Vec<Vec<[C64; 4]>> {
        vec![]
    }

    /// Apply state preparation errors: the [`NoiseModel::kraus_prep`]
    /// channels on every qubit.
    fn prep_noise(&self, state: &mut DensityMatrix) {
        self.prep_channels(state.num_qubits()).iter().for_each(|c| state.apply_prim(c));
    }

    /// Bell pair fidelity for teleportation noise (0.0 to 1.0).
    /// 1.0 = perfect Bell pairs. Default: 1.0 (no teleportation noise).
    fn bell_pair_fidelity(&self) -> f64 {
        1.0
    }

    /// Probability that one attempt to share a Bell pair succeeds, a
    /// heralded event: a failed attempt costs its pair, and the
    /// teleportation tries again. Default: 1.
    fn bell_pair_success(&self) -> f64 {
        1.0
    }

    /// Leakage as erasure after each gate, if the model has it. Default:
    /// none.
    fn erasure(&self) -> Option<Erasure> {
        None
    }

    /// The channel each qubit of a state in quantum memory (QMEM)
    /// undergoes over `duration` seconds there, applied when the state is
    /// loaded, for its whole stay. A stored state does not idle with the
    /// processor's qubits. Default: none, an ideal memory.
    fn kraus_memory(&self, _duration: f64) -> Vec<[C64; 4]> {
        vec![[C64::ONE, C64::ZERO, C64::ZERO, C64::ONE]]
    }

    /// Return the name of this noise model.
    fn name(&self) -> &str;

    /// Whether this noise model has any readout noise.
    fn has_readout_noise(&self) -> bool;

    /// Typical single-qubit gate time in seconds.
    fn single_gate_time(&self) -> f64;

    /// Typical two-qubit gate time in seconds.
    fn two_gate_time(&self) -> f64;

    /// Readout duration in seconds: the device clock advances by it at each
    /// mid-circuit measurement. Default: 0.
    fn readout_time(&self) -> f64 {
        0.0
    }

    /// Feedforward latency in seconds: how long after a mid-circuit
    /// measurement's readout ends the controller can act on its outcome
    /// (a branch, or a gate it parameterizes). A reaction to a younger
    /// outcome stalls, and every live register idles meanwhile. Default: 0.
    fn feedforward_latency(&self) -> f64 {
        0.0
    }

    /// Return the Kraus operators for single-qubit post-gate noise.
    /// Each inner Vec is a channel to be applied in sequence.
    fn kraus_single_gate(&self, target_qubit: u8, gate_time: f64) -> Vec<Vec<[C64; 4]>>;

    /// Return the Kraus operators for two-qubit post-gate noise.
    fn kraus_two_qubit_gate(&self, qubit_a: u8, qubit_b: u8, gate_time: f64)
    -> Vec<Vec<[C64; 16]>>;

    /// Return per-qubit single-qubit Kraus channels to apply to each qubit
    /// after a two-qubit gate (e.g., thermal relaxation, atom loss).
    /// Each inner Vec is one channel; all channels are applied sequentially
    /// to **both** qubits. Default returns nothing.
    fn kraus_two_qubit_per_qubit(&self, _gate_time: f64) -> Vec<Vec<[C64; 4]>> {
        vec![]
    }

    /// Return the Kraus operators for idle noise on a single qubit.
    ///
    /// Used for idle qubits when idle noise is enabled (see the module
    /// documentation).
    fn kraus_idle(&self, duration: f64) -> Vec<[C64; 4]>;

    /// Names of parameters this model sets to a non-zero value although no
    /// channel simulates them, so they have no effect. Default: none.
    fn unmodelled_parameters(&self) -> Vec<&'static str> {
        vec![]
    }

    /// Apply stochastic noise to a statevector after a single-qubit gate:
    /// one sampled branch of each [`NoiseModel::single_gate_channels`]
    /// channel. Returns `true` if a quantum jump occurred.
    fn trajectory_single_gate(
        &self,
        amplitudes: &mut [C64],
        num_qubits: u8,
        target_qubit: u8,
        gate_time: f64,
        rng: &mut ChaCha8Rng,
    ) -> bool {
        let channels = self.single_gate_channels(target_qubit, gate_time);
        sample_all(amplitudes, num_qubits, &channels, rng)
    }

    /// Apply stochastic noise to a statevector after a two-qubit gate
    /// ([`NoiseModel::two_qubit_gate_channels`]). Returns `true` if a
    /// quantum jump occurred.
    fn trajectory_two_qubit_gate(
        &self,
        amplitudes: &mut [C64],
        num_qubits: u8,
        qubit_a: u8,
        qubit_b: u8,
        gate_time: f64,
        rng: &mut ChaCha8Rng,
    ) -> bool {
        let channels = self.two_qubit_gate_channels(qubit_a, qubit_b, gate_time);
        sample_all(amplitudes, num_qubits, &channels, rng)
    }

    /// Sample state-preparation errors on every qubit of a statevector, the
    /// trajectory counterpart of [`NoiseModel::prep_noise`].
    /// Returns `true` if a quantum jump occurred.
    fn trajectory_prep(
        &self,
        amplitudes: &mut [C64],
        num_qubits: u8,
        rng: &mut ChaCha8Rng,
    ) -> bool {
        sample_all(amplitudes, num_qubits, &self.prep_channels(num_qubits), rng)
    }

    /// Apply stochastic idle noise to all qubits in a statevector.
    ///
    /// The backend samples [`NoiseModel::kraus_idle`] directly on the idle
    /// qubits instead (see the module documentation).
    fn trajectory_idle(
        &self,
        amplitudes: &mut [C64],
        num_qubits: u8,
        duration: f64,
        rng: &mut ChaCha8Rng,
    ) {
        let qubits: Vec<u8> = (0..num_qubits).collect();
        sample_all(amplitudes, num_qubits, &self.idle_channels(&qubits, duration), rng);
    }
}

/// A channel of `kraus` operators on `targets`, as the engine applies it.
pub fn channel<const N: usize>(targets: &[u8], kraus: Vec<[C64; N]>) -> Prim {
    Prim::Channel { targets: targets.to_vec(), kraus: kraus.into_iter().map(Vec::from).collect() }
}

/// Sample one branch of each channel; `true` if any was a jump.
fn sample_all(
    amplitudes: &mut [C64],
    num_qubits: u8,
    channels: &[Prim],
    rng: &mut ChaCha8Rng,
) -> bool {
    channels.iter().fold(false, |jumped, c| {
        trajectory::sample_channel(amplitudes, num_qubits, c, rng) | jumped
    })
}
