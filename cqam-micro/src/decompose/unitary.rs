//! Synthesis of arbitrary two-qubit unitaries into one-qubit gates and at
//! most three CX gates, by the KAK (Cartan) decomposition
//!
//! ```text
//! U = e^{iψ} (A0 ⊗ A1) · exp(i(a XX + b YY + c ZZ)) · (B0 ⊗ B1).
//! ```
//!
//! In the magic basis the local gates SU(2) ⊗ SU(2) are the real rotations
//! SO(4), and the middle factor is diagonal. With U' = U / det(U)^{1/4} in
//! that basis, M = U'^T U' is symmetric and unitary, so its real and
//! imaginary parts commute and one real rotation P diagonalizes both:
//! M = P D P^T. Then K = U' P D^{-1/2} is real, and U' = K D^{1/2} P^T.
//! The middle factor takes three CX gates (Vatan and Williams, "Optimal
//! quantum circuits for general two-qubit gates", Phys. Rev. A 69, 032315,
//! 2004); a product of one-qubit gates takes none.

use super::helpers::cx;
use crate::error::MicroError;
use cqam_core::circuit_ir::{ApplyGate1q, Gate2q, Op, QWire, Zyz};
use cqam_core::complex::C64;
use std::f64::consts::{FRAC_PI_2, PI};

type M4 = [C64; 16];
type M2 = [C64; 4];

/// How far a reconstructed gate may be from its matrix, entrywise.
const TOLERANCE: f64 = 1e-9;

fn arg(z: C64) -> f64 {
    z.1.atan2(z.0)
}

fn mul4(a: &M4, b: &M4) -> M4 {
    let mut out = [C64::ZERO; 16];
    for i in 0..4 {
        for k in 0..4 {
            let aik = a[i * 4 + k];
            for j in 0..4 {
                out[i * 4 + j] += aik * b[k * 4 + j];
            }
        }
    }
    out
}

fn adjoint4(a: &M4) -> M4 {
    std::array::from_fn(|n| a[(n % 4) * 4 + n / 4].conj())
}

fn transpose4(a: &M4) -> M4 {
    std::array::from_fn(|n| a[(n % 4) * 4 + n / 4])
}

fn mul2(a: &M2, b: &M2) -> M2 {
    [
        a[0] * b[0] + a[1] * b[2],
        a[0] * b[1] + a[1] * b[3],
        a[2] * b[0] + a[3] * b[2],
        a[2] * b[1] + a[3] * b[3],
    ]
}

/// `a ⊗ b`: `a` acts on the first qubit, the more significant bit.
fn kron(a: &M2, b: &M2) -> M4 {
    std::array::from_fn(|n| {
        let (row, col) = (n / 4, n % 4);
        a[(row / 2) * 2 + col / 2] * b[(row % 2) * 2 + col % 2]
    })
}

const I2: M2 = [C64::ONE, C64::ZERO, C64::ZERO, C64::ONE];

/// The magic basis, as columns: (|00> + |11>)/√2, i(|01> + |10>)/√2,
/// (|01> - |10>)/√2, i(|00> - |11>)/√2. On them XX, YY and ZZ are diagonal,
/// with eigenvalues (1, 1, -1, -1), (-1, 1, -1, 1) and (1, -1, -1, 1).
#[rustfmt::skip]
fn magic() -> M4 {
    let h = std::f64::consts::FRAC_1_SQRT_2;
    let (o, r, i) = (C64::ZERO, C64(h, 0.0), C64(0.0, h));
    [
        r, o,  o,  i,
        o, i,  r,  o,
        o, i, -r,  o,
        r, o,  o, -i,
    ]
}

/// The determinant, by Gaussian elimination with partial pivoting.
fn det4(m: &M4) -> C64 {
    let mut a = *m;
    let mut det = C64::ONE;
    for col in 0..4 {
        let pivot = (col..4)
            .max_by(|&x, &y| a[x * 4 + col].norm().total_cmp(&a[y * 4 + col].norm()))
            .expect("rows remain");
        if a[pivot * 4 + col].norm() == 0.0 {
            return C64::ZERO;
        }
        if pivot != col {
            for k in 0..4 {
                a.swap(pivot * 4 + k, col * 4 + k);
            }
            det = -det;
        }
        let p = a[col * 4 + col];
        det *= p;
        let inv = p.conj().scale(1.0 / p.norm_sq());
        for row in col + 1..4 {
            let f = a[row * 4 + col] * inv;
            for k in col..4 {
                let v = a[col * 4 + k];
                a[row * 4 + k] -= f * v;
            }
        }
    }
    det
}

/// The eigenvalues of a Hermitian matrix of order `d` (row-major), and its
/// eigenvectors as the columns of a unitary matrix, by cyclic Jacobi
/// rotations. A real symmetric matrix has real eigenvectors.
pub(super) fn hermitian_eigen(a: &[C64], d: usize) -> (Vec<f64>, Vec<C64>) {
    let mut a = a.to_vec();
    let mut v = vec![C64::ZERO; d * d];
    for i in 0..d {
        v[i * d + i] = C64::ONE;
    }
    let scale: f64 = a.iter().map(|z| z.norm_sq()).sum::<f64>().max(f64::MIN_POSITIVE);
    for _ in 0..100 {
        let off: f64 = (0..d)
            .flat_map(|p| (p + 1..d).map(move |q| (p, q)))
            .map(|(p, q)| a[p * d + q].norm_sq())
            .sum();
        if off <= 1e-32 * scale {
            break;
        }
        for p in 0..d {
            for q in p + 1..d {
                let apq = a[p * d + q];
                let g = apq.norm();
                if g <= 1e-300 {
                    continue;
                }
                // G = diag(1, e^{-iφ}) R, with φ = arg(a_pq) and R the real
                // rotation that zeroes the then real a_pq.
                let tau = (a[q * d + q].0 - a[p * d + p].0) / (2.0 * g);
                let t = tau.signum() / (tau.abs() + (1.0 + tau * tau).sqrt());
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                let e = C64(apq.0 / g, -apq.1 / g);
                let (gqp, gqq) = (e.scale(-s), e.scale(c));
                for k in 0..d {
                    let (akp, akq) = (a[k * d + p], a[k * d + q]);
                    a[k * d + p] = akp.scale(c) + akq * gqp;
                    a[k * d + q] = akp.scale(s) + akq * gqq;
                    let (vkp, vkq) = (v[k * d + p], v[k * d + q]);
                    v[k * d + p] = vkp.scale(c) + vkq * gqp;
                    v[k * d + q] = vkp.scale(s) + vkq * gqq;
                }
                for k in 0..d {
                    let (apk, aqk) = (a[p * d + k], a[q * d + k]);
                    a[p * d + k] = apk.scale(c) + aqk * gqp.conj();
                    a[q * d + k] = apk.scale(s) + aqk * gqq.conj();
                }
                a[p * d + q] = C64::ZERO;
                a[q * d + p] = C64::ZERO;
            }
        }
    }
    ((0..d).map(|i| a[i * d + i].0).collect(), v)
}

/// The factors of a product `a ⊗ b` of 2x2 unitaries; `b` has determinant 1.
fn factor_kron(m: &M4) -> (M2, M2) {
    let block = |i: usize, j: usize| -> M2 {
        std::array::from_fn(|n| m[(2 * i + n / 2) * 4 + 2 * j + n % 2])
    };
    let weight = |b: &M2| b.iter().map(|z| z.norm_sq()).sum::<f64>();
    let (i, j) = (0..4)
        .map(|n| (n / 2, n % 2))
        .max_by(|&(a, b), &(c, d)| weight(&block(a, b)).total_cmp(&weight(&block(c, d))))
        .expect("four blocks");
    // That block is a_ij b, with a_ij the largest entry of a.
    let big = block(i, j);
    let det = big[0] * big[3] - big[1] * big[2];
    let root = C64::exp_i(arg(det) / 2.0).scale(det.norm().sqrt());
    let inv = root.conj().scale(1.0 / root.norm_sq());
    let b: M2 = std::array::from_fn(|n| big[n] * inv);
    // b is unitary, so tr(b† a_kl b) / 2 = a_kl.
    let a: M2 = std::array::from_fn(|n| {
        let blk = block(n / 2, n % 2);
        (0..4).fold(C64::ZERO, |acc, k| acc + b[k].conj() * blk[k]).scale(0.5)
    });
    (a, b)
}

fn is_identity_up_to_phase(m: &M2) -> bool {
    m[1].norm() < 1e-12 && m[2].norm() < 1e-12 && (m[0] - m[3]).norm() < 1e-12
}

#[rustfmt::skip]
fn rz_matrix(theta: f64) -> M2 {
    [C64::exp_i(-theta / 2.0), C64::ZERO, C64::ZERO, C64::exp_i(theta / 2.0)]
}

#[rustfmt::skip]
fn ry_matrix(theta: f64) -> M2 {
    let (s, c) = (theta / 2.0).sin_cos();
    [C64(c, 0.0), C64(-s, 0.0), C64(s, 0.0), C64(c, 0.0)]
}

/// One CX between two layers of one-qubit gates, on wires (q0, q1).
#[derive(Clone, Copy)]
enum Cx {
    /// Control q0, target q1.
    Down,
    /// Control q1, target q0.
    Up,
}

/// Decompose a two-qubit unitary on `(q0, q1)`, row-major over |q0 q1>,
/// into U3 and CX gates and a global phase: three CX gates, or none for a
/// product of one-qubit gates.
pub(super) fn decompose_two_qubit(q0: QWire, q1: QWire, u: &M4) -> Result<Vec<Op>, MicroError> {
    let failed =
        |why: &str| MicroError::UnsupportedGate { gate: format!("two-qubit unitary: {why}") };
    let product = mul4(&adjoint4(u), u);
    if (0..16).any(|n| (product[n] - if n % 5 == 0 { C64::ONE } else { C64::ZERO }).norm() > 1e-8) {
        return Err(failed("the matrix is not unitary"));
    }

    // U' = U / det(U)^{1/4}, in the magic basis.
    let unit = C64::exp_i(-arg(det4(u)) / 4.0);
    let special: M4 = std::array::from_fn(|n| u[n] * unit);
    let b = magic();
    let ub = mul4(&mul4(&adjoint4(&b), &special), &b);
    let m = mul4(&transpose4(&ub), &ub);

    // A real rotation diagonalizing Re(M) and Im(M) together diagonalizes
    // Re(M) + r Im(M); for r that separates their joint eigenvalues, it is
    // the only one. A few fixed values of r are tried.
    let mut joint = None;
    for r in [1.0, 0.618_033_988_7, 2.236_067_977, 0.414_213_562_4, 3.302_775_638] {
        let mixed: Vec<C64> = m.iter().map(|z| C64(z.0 + r * z.1, 0.0)).collect();
        let (_, vectors) = hermitian_eigen(&mixed, 4);
        let mut p: M4 = std::array::from_fn(|n| C64(vectors[n].0, 0.0));
        if det4(&p).0 < 0.0 {
            (0..4).for_each(|row| p[row * 4] = -p[row * 4]);
        }
        let d = mul4(&mul4(&transpose4(&p), &m), &p);
        if (0..16).all(|n| n % 5 == 0 || d[n].norm() < 1e-9) {
            joint = Some((p, [d[0], d[5], d[10], d[15]]));
            break;
        }
    }
    let (p, eigenvalues) = joint.ok_or_else(|| failed("no joint eigenbasis found"))?;

    // D^{1/2} = diag(e^{iθ}), the roots taken within π/2 of the first, so a
    // product of one-qubit gates, whose eigenvalues are all equal, gets
    // a = b = c = 0. K = U' P D^{-1/2} is real orthogonal; if its
    // determinant is -1, the other root of one entry makes it 1.
    let mut theta: [f64; 4] = std::array::from_fn(|k| arg(eigenvalues[k]) / 2.0);
    for k in 1..4 {
        theta[k] -= PI * ((theta[k] - theta[0]) / PI).round();
    }
    let k_of = |theta: &[f64; 4]| -> M4 {
        let half: M4 =
            std::array::from_fn(|n| if n % 5 == 0 { C64::exp_i(-theta[n / 5]) } else { C64::ZERO });
        mul4(&mul4(&ub, &p), &half)
    };
    let mut k = k_of(&theta);
    if det4(&k).0 < 0.0 {
        theta[0] += PI;
        k = k_of(&theta);
    }
    // D^{1/2} = e^{iφ} exp(i(a XX + b YY + c ZZ)) in the magic basis.
    let ca = (theta[0] + theta[1] - theta[2] - theta[3]) / 4.0;
    let cb = (-theta[0] + theta[1] - theta[2] + theta[3]) / 4.0;
    let cc = (theta[0] - theta[1] - theta[2] + theta[3]) / 4.0;

    let (a0, a1) = factor_kron(&mul4(&mul4(&b, &k), &adjoint4(&b)));
    let (b0, b1) = factor_kron(&mul4(&mul4(&b, &transpose4(&p)), &adjoint4(&b)));

    // Layers of one-qubit gates (q0, q1) and the CX after each but the last.
    let layers: Vec<(M2, M2, Option<Cx>)> = if [ca, cb, cc].iter().all(|x| x.abs() < 1e-12) {
        vec![(mul2(&a0, &b0), mul2(&a1, &b1), None)]
    } else {
        // exp(i(a XX + b YY + c ZZ)), up to a global phase.
        vec![
            (b0, mul2(&rz_matrix(-FRAC_PI_2), &b1), Some(Cx::Up)),
            (rz_matrix(FRAC_PI_2 - 2.0 * cc), ry_matrix(2.0 * ca - FRAC_PI_2), Some(Cx::Down)),
            (I2, ry_matrix(FRAC_PI_2 - 2.0 * cb), Some(Cx::Up)),
            (mul2(&a0, &rz_matrix(FRAC_PI_2)), a1, None),
        ]
    };

    let mut ops = Vec::new();
    let mut circuit: M4 = std::array::from_fn(|n| if n % 5 == 0 { C64::ONE } else { C64::ZERO });
    for (g0, g1, link) in layers {
        let mut layer = (I2, I2);
        for (wire, g, slot) in [(q0, g0, &mut layer.0), (q1, g1, &mut layer.1)] {
            if !is_identity_up_to_phase(&g) {
                let gate = Zyz::of(&g).gate();
                *slot = gate.matrix().expect("U3 angles are resolved");
                ops.push(Op::Gate1q(ApplyGate1q { wire, gate }));
            }
        }
        circuit = mul4(&kron(&layer.0, &layer.1), &circuit);
        if let Some(link) = link {
            let (control, target, matrix) = match link {
                Cx::Down => (q0, q1, Gate2q::Cx.matrix()),
                Cx::Up => (q1, q0, swap_roles(&Gate2q::Cx.matrix())),
            };
            ops.push(cx(control, target));
            circuit = mul4(&matrix, &circuit);
        }
    }

    // U = e^{iψ} circuit; tr(circuit† U) = 4 e^{iψ}.
    let overlap = (0..16).fold(C64::ZERO, |acc, n| acc + circuit[n].conj() * u[n]);
    let psi = arg(overlap);
    let phase = C64::exp_i(psi);
    if (0..16).any(|n| (circuit[n] * phase - u[n]).norm() > TOLERANCE) {
        return Err(failed("the synthesized circuit does not reproduce the matrix"));
    }
    ops.push(Op::GlobalPhase(psi));
    Ok(ops)
}

/// The matrix of a two-qubit gate with its qubits exchanged.
fn swap_roles(m: &M4) -> M4 {
    let s = |i: usize| (i >> 1) | ((i & 1) << 1);
    std::array::from_fn(|n| m[s(n / 4) * 4 + s(n % 4)])
}

#[cfg(test)]
pub(super) mod tests {
    use super::super::tests::{gate_sequence_unitary, make_wires, unitaries_equal};
    use super::*;

    /// A Haar-ish random unitary of order `d`: Gram-Schmidt on a matrix of
    /// uniform entries.
    pub(in crate::decompose) fn random_unitary(d: usize, seed: u64) -> Vec<C64> {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
        };
        let mut cols: Vec<Vec<C64>> =
            (0..d).map(|_| (0..d).map(|_| C64(next(), next())).collect()).collect();
        for j in 0..d {
            for _ in 0..2 {
                for i in 0..j {
                    let dot = (0..d).fold(C64::ZERO, |acc, k| acc + cols[i][k].conj() * cols[j][k]);
                    let basis = cols[i].clone();
                    for (z, v) in cols[j].iter_mut().zip(basis) {
                        *z -= dot * v;
                    }
                }
            }
            let norm = cols[j].iter().map(|z| z.norm_sq()).sum::<f64>().sqrt();
            cols[j].iter_mut().for_each(|z| *z = z.scale(1.0 / norm));
        }
        (0..d * d).map(|n| cols[n % d][n / d]).collect()
    }

    fn check(u: &M4) -> usize {
        let ops = decompose_two_qubit(QWire(0), QWire(1), u).unwrap();
        let got = gate_sequence_unitary(&ops, 2);
        assert!(unitaries_equal(&got, u, 1e-9), "{:?}", ops);
        ops.iter().filter(|op| matches!(op, Op::Gate2q(_))).count()
    }

    #[test]
    fn test_hermitian_eigen() {
        for (d, seed) in [(2, 1), (4, 2), (8, 3), (16, 4)] {
            let v = random_unitary(d, seed);
            // H = V diag(0, 1, 1, 2, ...) V†: a repeated eigenvalue.
            let values: Vec<f64> = (0..d).map(|i: usize| i.div_ceil(2) as f64).collect();
            let h: Vec<C64> = (0..d * d)
                .map(|n| {
                    let (i, j) = (n / d, n % d);
                    (0..d).fold(C64::ZERO, |acc, k| {
                        acc + v[i * d + k].scale(values[k]) * v[j * d + k].conj()
                    })
                })
                .collect();
            let (got, w) = hermitian_eigen(&h, d);
            let mut sorted = got.clone();
            sorted.sort_by(f64::total_cmp);
            for (x, y) in sorted.iter().zip(&values) {
                assert!((x - y).abs() < 1e-12, "{sorted:?}");
            }
            for i in 0..d {
                for j in 0..d {
                    // (W† H W)_ij = λ_i δ_ij
                    let entry = (0..d).fold(C64::ZERO, |acc, k| {
                        acc + w[k * d + i].conj()
                            * (0..d).fold(C64::ZERO, |a, l| a + h[k * d + l] * w[l * d + j])
                    });
                    let want = if i == j { got[i] } else { 0.0 };
                    assert!((entry - C64(want, 0.0)).norm() < 1e-12);
                }
            }
        }
    }

    #[test]
    fn test_random_unitaries_take_three_cx() {
        for seed in 0..200 {
            let u: M4 = random_unitary(4, seed).try_into().unwrap();
            assert_eq!(check(&u), 3, "seed {seed}");
        }
    }

    #[test]
    fn test_standard_gates() {
        let (o, l) = (C64::ZERO, C64::ONE);
        let cx = Gate2q::Cx.matrix();
        let swap = Gate2q::Swap.matrix();
        let ecr = Gate2q::EchoCrossResonance.matrix();
        #[rustfmt::skip]
        let cphase: M4 = [l, o, o, o, o, l, o, o, o, o, l, o, o, o, o, C64::exp_i(0.7)];
        #[rustfmt::skip]
        let iswap: M4 = [l, o, o, o, o, o, C64::I, o, o, C64::I, o, o, o, o, o, l];
        // √iSWAP: Re(M) + Im(M) has a triple eigenvalue where M has two
        // (1 and i), so the first r does not separate them.
        let (h, ih) =
            (C64(std::f64::consts::FRAC_1_SQRT_2, 0.0), C64(0.0, std::f64::consts::FRAC_1_SQRT_2));
        #[rustfmt::skip]
        let sqrt_iswap: M4 = [l, o, o, o, o, h, ih, o, o, ih, h, o, o, o, o, l];
        let gates = [
            ("cx", cx),
            ("swap", swap),
            ("ecr", ecr),
            ("cphase", cphase),
            ("iswap", iswap),
            ("sqrt_iswap", sqrt_iswap),
        ];
        for (name, u) in gates {
            assert!(check(&u) <= 3, "{name}");
            // Between random one-qubit gates, so that the joint eigenbasis
            // is not the standard one.
            for seed in 0..10 {
                let local = |k: u64| -> M2 { random_unitary(2, 4 * seed + k).try_into().unwrap() };
                let dressed =
                    mul4(&kron(&local(0), &local(1)), &mul4(&u, &kron(&local(2), &local(3))));
                assert!(check(&dressed) <= 3, "{name}, seed {seed}");
            }
        }
    }

    #[test]
    fn test_products_take_no_cx() {
        let a = Zyz { theta: 0.3, phi: 1.1, lambda: -0.4, phase: 0.2 };
        let b = Zyz { theta: 2.0, phi: -2.5, lambda: 0.9, phase: -1.0 };
        let m = |z: &Zyz| -> M2 {
            let g = z.gate().matrix().unwrap();
            std::array::from_fn(|n| g[n] * C64::exp_i(z.phase))
        };
        for u in [kron(&m(&a), &m(&b)), kron(&I2, &m(&b)), kron(&m(&a), &I2), kron(&I2, &I2)] {
            assert_eq!(check(&u), 0);
        }
        // The X ⊗ Y of determinant 1, and i times the identity.
        let (o, l) = (C64::ZERO, C64::ONE);
        let x: M2 = [o, l, l, o];
        let y: M2 = [o, C64(0.0, -1.0), C64::I, o];
        assert_eq!(check(&kron(&x, &y)), 0);
        assert_eq!(check(&std::array::from_fn(|n| if n % 5 == 0 { C64::I } else { o })), 0);
    }

    #[test]
    fn test_wires_and_order() {
        // On wires (2, 0) of three: the matrix is over |w2 w0>.
        let u: M4 = random_unitary(4, 77).try_into().unwrap();
        let wires = make_wires(3);
        let ops = decompose_two_qubit(wires[2], wires[0], &u).unwrap();
        let got = gate_sequence_unitary(&ops, 3);
        // Reference: apply u to wires (2, 0) by permuting it into (0, 1, 2).
        let mut want = vec![C64::ZERO; 64];
        for col in 0..8usize {
            for row in 0..8usize {
                let bit = |s: usize, w: usize| (s >> (2 - w)) & 1;
                if bit(row, 1) != bit(col, 1) {
                    continue;
                }
                let r = bit(row, 2) * 2 + bit(row, 0);
                let c = bit(col, 2) * 2 + bit(col, 0);
                want[row * 8 + col] = u[r * 4 + c];
            }
        }
        assert!(unitaries_equal(&got, &want, 1e-9));
    }

    #[test]
    fn test_not_unitary_is_refused() {
        let mut u: M4 = random_unitary(4, 5).try_into().unwrap();
        u[3] += C64(0.01, 0.0);
        assert!(decompose_two_qubit(QWire(0), QWire(1), &u).is_err());
    }
}
