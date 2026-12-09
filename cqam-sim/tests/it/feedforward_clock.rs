//! The device clock and feedforward waits: gates and mid-circuit readouts
//! take their profile's times, and a wait lets every live register decay.

use std::sync::Arc;

use cqam_core::complex::C64;
use cqam_core::instruction::DistId;
use cqam_core::quantum_backend::QuantumBackend;
use cqam_sim::backend::SimulationBackend;
use cqam_sim::noise::profile::{BUILTIN_PROFILES, build_noise_model, build_noise_model_from_toml};
use cqam_sim::noise::{NoiseMethod, SuperconductingNoise};

const X: [C64; 4] = [C64::ZERO, C64::ONE, C64::ONE, C64::ZERO];

fn noisy(method: NoiseMethod) -> SimulationBackend {
    let mut b = SimulationBackend::new();
    b.set_rng_seed(5);
    let noise = SuperconductingNoise { thermal_population: 0.0, ..Default::default() };
    b.set_noise_model(Some(Arc::new(noise)), method);
    b
}

#[test]
fn every_profile_has_a_latency_and_a_file_can_set_it() {
    for name in BUILTIN_PROFILES {
        let model = build_noise_model(name).unwrap();
        assert!(model.feedforward_latency() > 0.0, "{}", name);
    }
    let model = build_noise_model_from_toml(
        "modality = \"trapped-ion\"\nfeedforward_latency = 2e-6\nreadout_time = 3e-6\n",
        "inline",
    )
    .unwrap();
    assert_eq!((model.feedforward_latency(), model.readout_time()), (2e-6, 3e-6));
}

#[test]
fn gates_and_readouts_advance_the_clock() {
    let defaults = SuperconductingNoise::default();
    let mut b = noisy(NoiseMethod::DensityMatrix);
    let (h, _) = b.prep(DistId::Zero, 2, false).unwrap();
    assert_eq!(b.clock(), 0.0);
    let (h, _) = b.apply_single_gate(h, 0, &X).unwrap();
    let (h, _) = b.measure_qubit(h, 0).unwrap();
    let (_, _) = b.measure_parity(h, 0b11).unwrap();
    let expected = defaults.single_gate_time + 2.0 * defaults.readout_time;
    assert!((b.clock() - expected).abs() < 1e-18, "{} vs {}", b.clock(), expected);
    assert_eq!(b.feedforward_latency(), defaults.feedforward_latency);
    // Without a noise model there is no clock, and outcomes are ready at
    // once.
    let mut ideal = SimulationBackend::new();
    let (h, _) = ideal.prep(DistId::Zero, 1, false).unwrap();
    ideal.apply_single_gate(h, 0, &X).unwrap();
    assert_eq!((ideal.clock(), ideal.feedforward_latency()), (0.0, 0.0));
    assert_eq!(ideal.wait(1e-6).unwrap(), 1.0);
    assert_eq!(ideal.clock(), 1e-6);
}

/// A wait decays every live register, not only one a gate touches, and
/// the factor it returns is what the registers' estimates lose.
#[test]
fn a_wait_decays_every_live_register() {
    let mut b = noisy(NoiseMethod::DensityMatrix);
    let (a, _) = b.prep(DistId::Uniform, 1, false).unwrap();
    let (c, _) = b.prep(DistId::Uniform, 2, false).unwrap();
    let esp = |b: &SimulationBackend| b.esp(a).unwrap() * b.esp(c).unwrap();
    let before = esp(&b);
    let factor = b.wait(20e-6).unwrap();
    assert!(factor < 1.0, "{}", factor);
    assert!((esp(&b) - before * factor).abs() < 1e-12);
    // Dephasing mixes |+>: both registers lose purity.
    assert!(b.purity(a).unwrap() < 1.0 - 1e-6 && b.purity(c).unwrap() < 1.0 - 1e-6);
    assert_eq!(b.clock(), 20e-6);
}

/// Photons wait out a stall in a fiber delay line and lose light there:
/// 0.2 dB/km by default, about 204 m per microsecond.
#[test]
fn a_photonic_wait_loses_light_in_the_delay_line() {
    let mut b = SimulationBackend::new();
    b.set_noise_model(Some(build_noise_model("photonic").unwrap()), NoiseMethod::DensityMatrix);
    let (h, _) = b.prep(DistId::Zero, 1, false).unwrap();
    let (h, _) = b.apply_single_gate(h, 0, &X).unwrap();
    let before = b.diagonal_probabilities(h).unwrap()[1];
    let factor = b.wait(1e-6).unwrap();
    let after = b.diagonal_probabilities(h).unwrap()[1];
    let km = 299_792_458.0 / 1.468 * 1e-6 / 1000.0;
    let eta = 10f64.powf(-0.2 * km / 10.0);
    assert!((after / before - eta).abs() < 1e-12, "{} vs {}", after / before, eta);
    assert!(factor < 1.0, "{}", factor);
    // A lossless delay line keeps every photon.
    let model = build_noise_model_from_toml(
        "modality = \"photonic\"\ndelay_line_loss_db_per_km = 0.0\n",
        "inline",
    )
    .unwrap();
    let mut b = SimulationBackend::new();
    b.set_noise_model(Some(model), NoiseMethod::DensityMatrix);
    let (h, _) = b.prep(DistId::Zero, 1, false).unwrap();
    let (h, _) = b.apply_single_gate(h, 0, &X).unwrap();
    let before = b.diagonal_probabilities(h).unwrap()[1];
    assert_eq!(b.wait(1e-6).unwrap(), 1.0);
    assert_eq!(b.diagonal_probabilities(h).unwrap()[1], before);
}

/// Under the trajectory method a long wait draws jumps, on record.
#[test]
fn a_trajectory_wait_records_its_jumps() {
    let mut b = noisy(NoiseMethod::Trajectory);
    let (h, _) = b.prep(DistId::Uniform, 4, false).unwrap();
    b.wait(1e-3).unwrap();
    // A millisecond is several T1s and T2s: some qubit jumped.
    let (_, r) = b.apply_single_gate(h, 0, &X).unwrap();
    assert!(r.jumps.unwrap() > 0, "{:?}", r.jumps);
}
