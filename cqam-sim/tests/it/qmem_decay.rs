//! Quantum memory decay: a state in QMEM decays as the memory does
//! (`NoiseModel::kraus_memory`), for its whole stay, when it is loaded;
//! the processor's idle decay passes it by.

use std::sync::Arc;

use cqam_core::complex::C64;
use cqam_core::instruction::DistId;
use cqam_core::quantum_backend::QuantumBackend;
use cqam_sim::backend::SimulationBackend;
use cqam_sim::noise::profile::{BUILTIN_PROFILES, build_noise_model, build_noise_model_from_toml};
use cqam_sim::noise::{NoiseMethod, NoiseModel, SuperconductingNoise};

const X: [C64; 4] = [C64::ZERO, C64::ONE, C64::ONE, C64::ZERO];
const IDENTITY: [C64; 4] = [C64::ONE, C64::ZERO, C64::ZERO, C64::ONE];

fn backend(model: Arc<dyn NoiseModel>) -> SimulationBackend {
    let mut b = SimulationBackend::new();
    b.set_rng_seed(3);
    b.set_noise_model(Some(model), NoiseMethod::DensityMatrix);
    b
}

/// |1> in one qubit, and its probability of reading 1.
fn excited(b: &mut SimulationBackend) -> (cqam_core::quantum_backend::QRegHandle, f64) {
    let (h, _) = b.prep(DistId::Zero, 1, false).unwrap();
    let (h, _) = b.apply_single_gate(h, 0, &X).unwrap();
    (h, b.diagonal_probabilities(h).unwrap()[1])
}

#[test]
fn a_stored_state_decays_for_its_stay_when_loaded() {
    let noise = SuperconductingNoise { thermal_population: 0.0, t_mem: 1e-3, ..Default::default() };
    let mut b = backend(Arc::new(noise));
    let (stored, before) = excited(&mut b);
    let (idle, idle_before) = excited(&mut b);
    b.store_in_memory(stored).unwrap();
    b.wait(1e-4).unwrap();
    let p1 = |b: &SimulationBackend, h| b.diagonal_probabilities(h).unwrap()[1];
    // The wait decays the processor's register, not the stored one.
    assert!(p1(&b, idle) < idle_before);
    assert_eq!(p1(&b, stored), before);
    // The load decays it for the whole stay, with T1 = t_mem.
    b.load_from_memory(stored).unwrap();
    let expected = before * (-1e-4f64 / 1e-3).exp();
    assert!((p1(&b, stored) - expected).abs() < 1e-12, "{} vs {}", p1(&b, stored), expected);
    // Out of memory, it decays no more at a second load.
    b.load_from_memory(stored).unwrap();
    assert!((p1(&b, stored) - expected).abs() < 1e-12);
}

/// Every built-in profile has a memory that decays (the photonic one is a
/// delay line), and a profile file sets `t_mem`.
#[test]
fn every_profile_has_a_memory_and_a_file_can_set_it() {
    for name in BUILTIN_PROFILES {
        let kraus = build_noise_model(name).unwrap().kraus_memory(1e-2);
        assert!(kraus.len() > 1 || kraus[0] != IDENTITY, "{name}");
    }
    let model =
        build_noise_model_from_toml("modality = \"trapped-ion\"\nt_mem = 2.0\n", "inline").unwrap();
    let mut b = backend(model);
    let (h, before) = excited(&mut b);
    b.store_in_memory(h).unwrap();
    b.wait(1.0).unwrap();
    b.load_from_memory(h).unwrap();
    let after = b.diagonal_probabilities(h).unwrap()[1];
    assert!((after / before - (-0.5f64).exp()).abs() < 1e-12, "{}", after / before);
}

/// Without a noise model the memory is ideal.
#[test]
fn an_ideal_memory_keeps_the_state() {
    let mut b = SimulationBackend::new();
    let (h, _) = b.prep(DistId::Zero, 1, false).unwrap();
    let (h, _) = b.apply_single_gate(h, 0, &X).unwrap();
    b.store_in_memory(h).unwrap();
    b.wait(1.0).unwrap();
    b.load_from_memory(h).unwrap();
    assert_eq!(b.diagonal_probabilities(h).unwrap()[1], 1.0);
}
