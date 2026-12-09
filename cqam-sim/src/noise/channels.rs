//! Kraus operator constructors for standard quantum noise channels.
//!
//! Each function returns a `Vec` of Kraus operators (2x2 or 4x4 matrices
//! in row-major order) that define the channel. These are consumed by
//! `DensityMatrix::apply_single_qubit_channel` / `apply_two_qubit_channel`
//! or by the trajectory sampling functions.

use crate::complex::C64;

/// Kraus operators for a single-qubit amplitude damping channel.
///
/// Models T1 energy decay: |1> -> |0> with probability gamma.
///
///   K0 = [[1, 0], [0, sqrt(1 - gamma)]]
///   K1 = [[0, sqrt(gamma)], [0, 0]]
///
/// gamma = 1 - exp(-t / T1)
pub fn amplitude_damping(gamma: f64) -> Vec<[C64; 4]> {
    assert!((0.0..=1.0).contains(&gamma), "gamma must be in [0, 1], got {}", gamma);
    let sg = (1.0 - gamma).sqrt();
    let sqg = gamma.sqrt();
    vec![
        [C64::ONE, C64::ZERO, C64::ZERO, C64(sg, 0.0)],
        [C64::ZERO, C64(sqg, 0.0), C64::ZERO, C64::ZERO],
    ]
}

/// Kraus operators for a single-qubit phase damping channel.
///
/// Models pure dephasing (T_phi): off-diagonal elements decay
/// without energy exchange.
///
///   K0 = [[1, 0], [0, sqrt(1 - lambda)]]
///   K1 = [[0, 0], [0, sqrt(lambda)]]
///
/// The coherence rho_01 is multiplied by sqrt(1 - lambda). For a pure
/// dephasing time T_phi defined by 1/T2 = 1/(2*T1) + 1/T_phi, the
/// coherence decays as exp(-t / T_phi), so lambda = 1 - exp(-2t / T_phi).
pub fn phase_damping(lambda: f64) -> Vec<[C64; 4]> {
    assert!((0.0..=1.0).contains(&lambda), "lambda must be in [0, 1], got {}", lambda);
    let sl = (1.0 - lambda).sqrt();
    let sql = lambda.sqrt();
    vec![
        [C64::ONE, C64::ZERO, C64::ZERO, C64(sl, 0.0)],
        [C64::ZERO, C64::ZERO, C64::ZERO, C64(sql, 0.0)],
    ]
}

/// Kraus operators for a single-qubit depolarizing channel.
///
///   E(rho) = (1 - p) rho + (p/3)(X rho X + Y rho Y + Z rho Z)
///
/// Equivalent Kraus form with 4 operators:
///   K0 = sqrt(1 - p) * I
///   K1 = sqrt(p/3) * X
///   K2 = sqrt(p/3) * Y
///   K3 = sqrt(p/3) * Z
pub fn depolarizing_single(p: f64) -> Vec<[C64; 4]> {
    assert!((0.0..=1.0).contains(&p), "p must be in [0, 1], got {}", p);
    let s0 = (1.0 - p).sqrt();
    let s1 = (p / 3.0).sqrt();
    vec![
        // K0 = sqrt(1-p) * I
        [C64(s0, 0.0), C64::ZERO, C64::ZERO, C64(s0, 0.0)],
        // K1 = sqrt(p/3) * X
        [C64::ZERO, C64(s1, 0.0), C64(s1, 0.0), C64::ZERO],
        // K2 = sqrt(p/3) * Y
        [C64::ZERO, C64(0.0, -s1), C64(0.0, s1), C64::ZERO],
        // K3 = sqrt(p/3) * Z
        [C64(s1, 0.0), C64::ZERO, C64::ZERO, C64(-s1, 0.0)],
    ]
}

/// Kraus operators for a two-qubit depolarizing channel.
///
///   E(rho) = (1 - p) rho + (p/15) sum_{P != I4} P rho P^dag
///
/// where the sum runs over the 15 non-identity two-qubit Pauli operators
/// {I,X,Y,Z}^{tensor 2} \ {I tensor I}.
pub fn depolarizing_two_qubit(p: f64) -> Vec<[C64; 16]> {
    assert!((0.0..=1.0).contains(&p), "p must be in [0, 1], got {}", p);

    let s0 = (1.0 - p).sqrt();
    let s1 = (p / 15.0).sqrt();

    let paulis_1q: [[C64; 4]; 4] = [
        // I
        [C64::ONE, C64::ZERO, C64::ZERO, C64::ONE],
        // X
        [C64::ZERO, C64::ONE, C64::ONE, C64::ZERO],
        // Y
        [C64::ZERO, C64(0.0, -1.0), C64(0.0, 1.0), C64::ZERO],
        // Z
        [C64::ONE, C64::ZERO, C64::ZERO, -C64::ONE],
    ];

    let mut ops = Vec::with_capacity(16);
    for a in 0..4 {
        for b in 0..4 {
            let scale = if a == 0 && b == 0 { s0 } else { s1 };
            let mut mat = [C64::ZERO; 16];
            for i in 0..2 {
                for j in 0..2 {
                    let pa = paulis_1q[a][i * 2 + j];
                    for k in 0..2 {
                        for l in 0..2 {
                            let pb = paulis_1q[b][k * 2 + l];
                            mat[(i * 2 + k) * 4 + (j * 2 + l)] = (pa * pb).scale(scale);
                        }
                    }
                }
            }
            ops.push(mat);
        }
    }
    ops
}

/// Kraus operators for thermal relaxation (combined T1 + T2).
///
/// Models a qubit coupled to a thermal bath at finite temperature: a
/// generalized amplitude damping (GAD) channel with
/// gamma = 1 - exp(-time / T1) towards the equilibrium excited-state
/// population `p_exc`, followed by pure dephasing. The dephasing rate comes
/// from 1/T2 = 1/(2*T1) + 1/T_phi, so that the off-diagonal elements of rho
/// decay by exactly exp(-time / T2) and the populations relax as
///
///   rho_11(t) = rho_11 * exp(-t/T1) + p_exc * (1 - exp(-t/T1)).
///
/// The returned set is the product {D_j G_i} of the GAD operators G_i and
/// the phase damping operators D_j (see [`phase_damping`], with
/// lambda = 1 - exp(-2 * time / T_phi)), which is complete
/// (sum_k K_k^dag K_k = I). Operators that are identically zero (e.g. the
/// excited-state branch when `p_exc == 0`) are omitted.
///
/// If T2 > 2*T1 (unphysical), T2 is clamped to 2*T1, i.e. no pure dephasing
/// is added beyond what T1 decay implies.
pub fn thermal_relaxation(t1: f64, t2: f64, time: f64, p_exc: f64) -> Vec<[C64; 4]> {
    assert!(t1 > 0.0, "T1 must be positive");
    let t2_clamped = t2.min(2.0 * t1);
    assert!(t2_clamped > 0.0, "T2 must be positive");

    if time <= 0.0 {
        // No evolution: return identity channel
        return vec![[C64::ONE, C64::ZERO, C64::ZERO, C64::ONE]];
    }

    let gamma = 1.0 - (-time / t1).exp();
    let p0 = 1.0 - p_exc; // ground state population at equilibrium

    let sg = (1.0 - gamma).sqrt();
    let sqg0 = (p0 * gamma).sqrt();
    let sqg1 = (p_exc * gamma).sqrt();
    let sp0 = p0.sqrt();
    let sp1 = p_exc.sqrt();

    // GAD Kraus operators:
    // G0 = sqrt(p0) * [[1, 0], [0, sqrt(1-gamma)]]
    // G1 = sqrt(p0) * [[0, sqrt(gamma)], [0, 0]]
    // G2 = sqrt(p_exc) * [[sqrt(1-gamma), 0], [0, 1]]
    // G3 = sqrt(p_exc) * [[0, 0], [sqrt(gamma), 0]]
    // GAD alone multiplies the coherence rho_01 by sqrt(1-gamma) = exp(-t/(2 T1)).
    let gad = [
        [C64(sp0, 0.0), C64::ZERO, C64::ZERO, C64(sp0 * sg, 0.0)],
        [C64::ZERO, C64(sqg0, 0.0), C64::ZERO, C64::ZERO],
        [C64(sp1 * sg, 0.0), C64::ZERO, C64::ZERO, C64(sp1, 0.0)],
        [C64::ZERO, C64::ZERO, C64(sqg1, 0.0), C64::ZERO],
    ];

    // Pure dephasing: the remaining coherence factor is
    // exp(-t/T2) / exp(-t/(2 T1)) = exp(-t/T_phi), and phase damping
    // multiplies rho_01 by sqrt(1 - lambda), so lambda = 1 - exp(-2t/T_phi).
    let inv_t_phi = (1.0 / t2_clamped - 1.0 / (2.0 * t1)).max(0.0);
    let lambda = 1.0 - (-2.0 * time * inv_t_phi).exp();
    let dephasing = phase_damping(lambda);

    let mut kraus_ops = Vec::with_capacity(gad.len() * dephasing.len());
    for d in &dephasing {
        for g in &gad {
            // K = D * G (apply G first, then D).
            let k = [
                d[0] * g[0] + d[1] * g[2],
                d[0] * g[1] + d[1] * g[3],
                d[2] * g[0] + d[3] * g[2],
                d[2] * g[1] + d[3] * g[3],
            ];
            if k.iter().any(|z| z.norm_sq() != 0.0) {
                kraus_ops.push(k);
            }
        }
    }

    kraus_ops
}

/// Kraus operators for photon loss channel.
///
/// Models the loss of a photon in a dual-rail encoded qubit.
/// eta is the transmission probability (1 = no loss, 0 = total loss).
///
/// Mathematically identical to amplitude damping with gamma = 1 - eta.
pub fn photon_loss(eta: f64) -> Vec<[C64; 4]> {
    amplitude_damping(1.0 - eta)
}

/// Kraus operators for an erasure with probability `p` whose herald is not
/// read: the qubit is replaced by the maximally mixed state,
///
///   E(rho) = (1 - p) rho + p I/2,
///
/// a depolarizing channel of parameter 3p/4.
pub fn erasure(p: f64) -> Vec<[C64; 4]> {
    depolarizing_single(0.75 * p)
}

/// Kraus operators for a bit-flip channel.
///
///   E(rho) = (1 - p) rho + p X rho X
pub fn bit_flip(p: f64) -> Vec<[C64; 4]> {
    assert!((0.0..=1.0).contains(&p), "p must be in [0, 1], got {}", p);
    let s0 = (1.0 - p).sqrt();
    let s1 = p.sqrt();
    vec![
        [C64(s0, 0.0), C64::ZERO, C64::ZERO, C64(s0, 0.0)],
        [C64::ZERO, C64(s1, 0.0), C64(s1, 0.0), C64::ZERO],
    ]
}

/// Apply readout confusion matrix to a probability vector.
///
/// For an n-qubit measurement, applies per-qubit 2x2 confusion matrices
/// sequentially. `p01` = P(1|0), `p10` = P(0|1).
pub fn apply_readout_confusion(probs: &mut [f64], p01: f64, p10: f64) {
    let n_states = probs.len();
    let n_qubits = (n_states as f64).log2() as usize;
    assert_eq!(1 << n_qubits, n_states, "probs length must be a power of 2");

    for q in 0..n_qubits {
        let mask = 1 << (n_qubits - 1 - q);
        for base in 0..n_states {
            if base & mask != 0 {
                continue;
            }
            let idx0 = base; // bit q = 0
            let idx1 = base | mask; // bit q = 1
            let p0_val = probs[idx0];
            let p1_val = probs[idx1];
            probs[idx0] = (1.0 - p01) * p0_val + p10 * p1_val;
            probs[idx1] = p01 * p0_val + (1.0 - p10) * p1_val;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Verify sum_k K_k^dag K_k = I for single-qubit Kraus ops.
    fn verify_completeness_1q(ops: &[[C64; 4]]) {
        verify_completeness_1q_tol(ops, 1e-10);
    }

    /// Verify sum_k K_k^dag K_k = I with a custom tolerance.
    fn verify_completeness_1q_tol(ops: &[[C64; 4]], tol: f64) {
        let mut sum = [C64::ZERO; 4];
        for k in ops {
            let [k00, k01, k10, k11] = *k;
            sum[0] += k00.conj() * k00 + k10.conj() * k10;
            sum[1] += k00.conj() * k01 + k10.conj() * k11;
            sum[2] += k01.conj() * k00 + k11.conj() * k10;
            sum[3] += k01.conj() * k01 + k11.conj() * k11;
        }
        assert!((sum[0].0 - 1.0).abs() < tol, "sum[0,0] = {:?}", sum[0]);
        assert!(sum[1].norm_sq() < tol * tol, "sum[0,1] = {:?}", sum[1]);
        assert!(sum[2].norm_sq() < tol * tol, "sum[1,0] = {:?}", sum[2]);
        assert!((sum[3].0 - 1.0).abs() < tol, "sum[1,1] = {:?}", sum[3]);
    }

    #[test]
    fn amplitude_damping_completeness() {
        for &gamma in &[0.0, 0.01, 0.1, 0.5, 0.99, 1.0] {
            verify_completeness_1q(&amplitude_damping(gamma));
        }
    }

    #[test]
    fn phase_damping_completeness() {
        for &lambda in &[0.0, 0.01, 0.1, 0.5, 0.99, 1.0] {
            verify_completeness_1q(&phase_damping(lambda));
        }
    }

    #[test]
    fn depolarizing_single_completeness() {
        for &p in &[0.0, 0.01, 0.1, 0.5, 0.99, 1.0] {
            verify_completeness_1q(&depolarizing_single(p));
        }
    }

    #[test]
    fn bit_flip_completeness() {
        for &p in &[0.0, 0.01, 0.1, 0.5, 0.99, 1.0] {
            verify_completeness_1q(&bit_flip(p));
        }
    }

    #[test]
    fn thermal_relaxation_completeness() {
        let ops = thermal_relaxation(300e-6, 200e-6, 35e-9, 0.01);
        verify_completeness_1q_tol(&ops, 1e-12);
    }

    /// Apply a single-qubit channel to a 2x2 density matrix (row-major).
    fn apply_channel_1q(ops: &[[C64; 4]], rho: [C64; 4]) -> [C64; 4] {
        let mut out = [C64::ZERO; 4];
        for k in ops {
            for i in 0..2 {
                for j in 0..2 {
                    let mut acc = C64::ZERO;
                    for a in 0..2 {
                        for b in 0..2 {
                            acc += k[i * 2 + a] * rho[a * 2 + b] * k[j * 2 + b].conj();
                        }
                    }
                    out[i * 2 + j] += acc;
                }
            }
        }
        out
    }

    #[test]
    fn thermal_relaxation_is_complete_and_decays_at_t1_t2() {
        let (t1, t2) = (100e-6, 50e-6);
        for &(time, p_exc) in &[(50e-6, 0.0), (50e-6, 0.05), (35e-9, 0.01), (1e-3, 0.0)] {
            let ops = thermal_relaxation(t1, t2, time, p_exc);
            verify_completeness_1q_tol(&ops, 1e-12);

            // |1><1| relaxes towards the thermal population.
            let one = [C64::ZERO, C64::ZERO, C64::ZERO, C64::ONE];
            let rho = apply_channel_1q(&ops, one);
            let e1 = (-time / t1).exp();
            let expected_11 = e1 + p_exc * (1.0 - e1);
            assert!(
                (rho[3].0 - expected_11).abs() < 1e-12,
                "rho11 = {}, expected {}",
                rho[3].0,
                expected_11
            );
            assert!((rho[0].0 + rho[3].0 - 1.0).abs() < 1e-12, "trace not preserved");

            // |+><+| loses coherence as exp(-t/T2).
            let plus = [C64(0.5, 0.0); 4];
            let rho = apply_channel_1q(&ops, plus);
            let expected_01 = 0.5 * (-time / t2).exp();
            assert!(
                (rho[1].0 - expected_01).abs() < 1e-12 && rho[1].1.abs() < 1e-12,
                "rho01 = {:?}, expected {}",
                rho[1],
                expected_01
            );
        }
    }

    #[test]
    fn thermal_relaxation_clamps_t2_to_twice_t1() {
        // T2 > 2*T1 is unphysical: the coherence decays as exp(-t/(2 T1)).
        let (t1, time) = (100e-6, 50e-6);
        let ops = thermal_relaxation(t1, 500e-6, time, 0.0);
        verify_completeness_1q_tol(&ops, 1e-12);
        let rho = apply_channel_1q(&ops, [C64(0.5, 0.0); 4]);
        let expected_01 = 0.5 * (-time / (2.0 * t1)).exp();
        assert!((rho[1].0 - expected_01).abs() < 1e-12, "rho01 = {:?}", rho[1]);
    }

    #[test]
    fn photon_loss_completeness() {
        for &eta in &[0.0, 0.5, 0.95, 1.0] {
            verify_completeness_1q(&photon_loss(eta));
        }
    }

    #[test]
    fn readout_confusion_preserves_normalization() {
        let mut probs = vec![0.25, 0.25, 0.25, 0.25];
        apply_readout_confusion(&mut probs, 0.01, 0.02);
        let total: f64 = probs.iter().sum();
        assert!((total - 1.0).abs() < 1e-10);
    }

    #[test]
    fn readout_confusion_identity_at_zero() {
        let original = vec![0.3, 0.2, 0.4, 0.1];
        let mut probs = original.clone();
        apply_readout_confusion(&mut probs, 0.0, 0.0);
        for (a, b) in probs.iter().zip(original.iter()) {
            assert!((a - b).abs() < 1e-15);
        }
    }
}
