//! Heralded Bell pairs: under the photonic profile a fusion succeeds with
//! `fusion_success_prob`, heralded, and a teleportation retries a failed
//! one, each attempt costing a pair.

use std::sync::Arc;

use cqam_core::quantum_backend::QuantumBackend;
use cqam_sim::backend::SimulationBackend;
use cqam_sim::noise::profile::build_noise_model_from_toml;
use cqam_sim::noise::{NoiseMethod, NoiseModel, PhotonicNoise};

#[test]
fn a_photonic_pair_is_heralded_and_its_fidelity_is_the_interference() {
    let photonic = PhotonicNoise::default();
    assert_eq!(photonic.bell_pair_success(), photonic.fusion_success_prob);
    assert_eq!(photonic.bell_pair_fidelity(), (1.0 + photonic.hom_visibility) / 2.0);
}

/// Attempts are geometric: 1/p on average.
#[test]
fn sharing_a_pair_takes_one_over_p_attempts_on_average() {
    let mut b = SimulationBackend::new();
    b.set_rng_seed(9);
    let noise = PhotonicNoise { fusion_success_prob: 0.25, ..Default::default() };
    b.set_noise_model(Some(Arc::new(noise) as Arc<dyn NoiseModel>), NoiseMethod::DensityMatrix);
    let draws = 4000;
    let total: u64 = (0..draws).map(|_| u64::from(b.share_bell_pair().unwrap())).sum();
    let mean = total as f64 / draws as f64;
    assert!((mean - 4.0).abs() < 0.25, "{mean}");
    // Without a model, or with certain pairs, one attempt.
    let mut ideal = SimulationBackend::new();
    assert_eq!(ideal.share_bell_pair().unwrap(), 1);
}

#[test]
fn a_fusion_that_never_succeeds_is_an_error() {
    let model = build_noise_model_from_toml(
        "modality = \"photonic\"\nfusion_success_prob = 0.0\n",
        "inline",
    )
    .unwrap();
    let mut b = SimulationBackend::new();
    b.set_noise_model(Some(model), NoiseMethod::DensityMatrix);
    let err = b.share_bell_pair().unwrap_err().to_string();
    assert!(err.contains("no teleportation can succeed"), "{err}");
}
