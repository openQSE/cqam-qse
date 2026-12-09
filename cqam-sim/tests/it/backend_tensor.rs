//! SimulationBackend::tensor_product records the product's purity as the
//! product of its factors' purities, which agrees with Tr(rho^2) summed
//! from the product's entries.

use cqam_core::complex::C64;
use cqam_core::instruction::DistId;
use cqam_core::quantum_backend::{QRegHandle, QuantumBackend};
use cqam_sim::backend::SimulationBackend;

/// Tr(rho^2) = sum over i, j of |rho_ij|^2 for a Hermitian rho.
fn purity_from_entries(backend: &SimulationBackend, handle: QRegHandle) -> f64 {
    let dim = backend.dimension(handle).unwrap();
    (0..dim)
        .flat_map(|i| (0..dim).map(move |j| (i, j)))
        .map(|(i, j)| {
            let C64(re, im) = backend.get_element(handle, i, j).unwrap();
            re * re + im * im
        })
        .sum()
}

#[test]
fn a_tensor_products_purity_is_the_product_of_its_factors() {
    let mut backend = SimulationBackend::new();
    let (o, l, s) = (C64(0.0, 0.0), C64(1.0, 0.0), C64(std::f64::consts::FRAC_1_SQRT_2, 0.0));
    // 0.75 |0><0| + 0.25 |+><+|: off-diagonal entries, purity 0.8125.
    let (a, ra) = backend.prep_mixed(&[(0.75, &[l, o][..]), (0.25, &[s, s][..])]).unwrap();
    assert!((ra.purity - 0.8125).abs() < 1e-12, "{}", ra.purity);
    // 0.5 |00><00| + 0.5 |11><11|: purity 0.5.
    let (b, rb) =
        backend.prep_mixed(&[(0.5, &[l, o, o, o][..]), (0.5, &[o, o, o, l][..])]).unwrap();
    assert!((rb.purity - 0.5).abs() < 1e-12, "{}", rb.purity);

    let (ab, r) = backend.tensor_product(a, b).unwrap();
    assert_eq!(r.num_qubits, 3);
    assert!((r.purity - 0.40625).abs() < 1e-12, "{}", r.purity);
    assert!((r.purity - purity_from_entries(&backend, ab)).abs() < 1e-12);
    assert_eq!(backend.purity(ab).unwrap(), r.purity);

    // A pure factor leaves the other's purity.
    let (pure, _) = backend.prep(DistId::Uniform, 1, false).unwrap();
    let (abp, r) = backend.tensor_product(ab, pure).unwrap();
    assert!((r.purity - 0.40625).abs() < 1e-12, "{}", r.purity);
    assert!((r.purity - purity_from_entries(&backend, abp)).abs() < 1e-12);

    // The same handle twice is rho (x) rho: purity squared. (The VM
    // refuses qtensor of one register; the backend takes it.)
    let (c, _) = backend.prep_mixed(&[(0.75, &[l, o][..]), (0.25, &[s, s][..])]).unwrap();
    let (cc, r) = backend.tensor_product(c, c).unwrap();
    assert!((r.purity - 0.8125 * 0.8125).abs() < 1e-12, "{}", r.purity);
    assert!((r.purity - purity_from_entries(&backend, cc)).abs() < 1e-12);

    // Two pure factors: pure.
    let (p, _) = backend.prep(DistId::Bell, 2, false).unwrap();
    let (q, _) = backend.prep(DistId::Zero, 1, false).unwrap();
    let (_, r) = backend.tensor_product(p, q).unwrap();
    assert_eq!(r.purity, 1.0);
}
