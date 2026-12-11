//! Synthesis of arbitrary unitaries into one-qubit gates, CX gates and a
//! global phase.
//!
//! # Two qubits
//!
//! At most three CX gates, by the KAK (Cartan) decomposition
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
//!
//! # More qubits
//!
//! The quantum Shannon decomposition (Shende, Bullock and Markov,
//! "Synthesis of quantum-logic circuits", IEEE Trans. CAD 25, 1000, 2006).
//! With the first wire selecting the 2x2 blocks of U, a cosine-sine
//! decomposition gives
//!
//! ```text
//! U = (A0 ⊕ A1) · [[C, -S], [S, C]] · (B0 ⊕ B1),
//! ```
//!
//! whose middle factor is a Ry on the first wire multiplexed by the others.
//! Each X0 ⊕ X1 is (I ⊗ V) (D ⊕ D†) (I ⊗ W), with X0 X1† = V D² V†: two
//! unitaries on the other wires around an Rz on the first, multiplexed by
//! them. The four unitaries recurse down to two qubits. A multiplexed
//! rotation with k controls takes 2^k CX gates (Möttönen, Vartiainen,
//! Bergholm and Salomaa, Phys. Rev. Lett. 93, 130502, 2004), so n qubits
//! take c(n) = 4 c(n-1) + 3 2^(n-1) CX gates: 24 on three, 120 on four.

use super::helpers::cx;
use crate::error::MicroError;
use cqam_core::circuit_ir::{ApplyGate1q, Gate1q, Gate2q, Op, Param, QWire, Zyz};
use cqam_core::complex::C64;
use std::f64::consts::{FRAC_PI_2, PI};

type M4 = [C64; 16];
type M2 = [C64; 4];

/// How far a reconstructed gate may be from its matrix, entrywise.
const TOLERANCE: f64 = 1e-9;

/// An error that a step with a choice (of the r in Re + r Im) takes as
/// good as it gets, and stops trying others: rounding of matrices of these
/// orders.
const ACCURATE: f64 = 1e-12;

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
    // the only one. A few fixed values of r are tried, and the one whose
    // rotation diagonalizes M best is kept: an r that nearly merges two
    // eigenvalues (e^{iα} and e^{i(π/2-α)} for r = 1) leaves their
    // eigenvectors mixed by ε over the gap between them, which the check
    // below lets through.
    let mut joint: Option<(f64, M4, [C64; 4])> = None;
    for r in [1.0, 0.618_033_988_7, 2.236_067_977, 0.414_213_562_4, 3.302_775_638] {
        let mixed: Vec<C64> = m.iter().map(|z| C64(z.0 + r * z.1, 0.0)).collect();
        let (_, vectors) = hermitian_eigen(&mixed, 4);
        let mut p: M4 = std::array::from_fn(|n| C64(vectors[n].0, 0.0));
        if det4(&p).0 < 0.0 {
            (0..4).for_each(|row| p[row * 4] = -p[row * 4]);
        }
        let d = mul4(&mul4(&transpose4(&p), &m), &p);
        let off = (0..16).filter(|n| n % 5 != 0).map(|n| d[n].norm()).fold(0.0, f64::max);
        if joint.as_ref().is_none_or(|(best, ..)| off < *best) {
            joint = Some((off, p, [d[0], d[5], d[10], d[15]]));
        }
        if off <= ACCURATE {
            break;
        }
    }
    let (p, eigenvalues) = joint
        .filter(|(off, ..)| *off < 1e-9)
        .map(|(_, p, eigenvalues)| (p, eigenvalues))
        .ok_or_else(|| failed("no joint eigenbasis found"))?;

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

// =============================================================================
// More qubits
// =============================================================================

/// A square matrix of order `d`, row-major.
#[derive(Clone, Debug)]
struct Mat {
    d: usize,
    e: Vec<C64>,
}

impl Mat {
    fn at(&self, i: usize, j: usize) -> C64 {
        self.e[i * self.d + j]
    }

    fn mul(&self, other: &Mat) -> Mat {
        let d = self.d;
        let mut e = vec![C64::ZERO; d * d];
        for i in 0..d {
            for k in 0..d {
                let a = self.e[i * d + k];
                if a == C64::ZERO {
                    continue;
                }
                for j in 0..d {
                    e[i * d + j] += a * other.e[k * d + j];
                }
            }
        }
        Mat { d, e }
    }

    fn adjoint(&self) -> Mat {
        let d = self.d;
        Mat { d, e: (0..d * d).map(|n| self.e[(n % d) * d + n / d].conj()).collect() }
    }

    /// Block (r, c) of the matrix cut in four.
    fn quarter(&self, r: usize, c: usize) -> Mat {
        let m = self.d / 2;
        Mat { d: m, e: (0..m * m).map(|n| self.at(r * m + n / m, c * m + n % m)).collect() }
    }

    /// The matrix times diag(f(0), f(1), ...) on the right (`cols`) or on
    /// the left.
    fn scaled(&self, cols: bool, f: impl Fn(usize) -> C64) -> Mat {
        let d = self.d;
        let e = (0..d * d).map(|n| self.e[n] * f(if cols { n % d } else { n / d })).collect();
        Mat { d, e }
    }

    fn column(&self, k: usize) -> Vec<C64> {
        (0..self.d).map(|i| self.at(i, k)).collect()
    }

    fn max_diff(&self, other: &Mat) -> f64 {
        self.e.iter().zip(&other.e).map(|(a, b)| (*a - *b).norm()).fold(0.0, f64::max)
    }
}

fn norm(v: &[C64]) -> f64 {
    v.iter().map(|z| z.norm_sq()).sum::<f64>().sqrt()
}

/// Remove from `v` its components along the orthonormal `basis`, twice.
fn orthogonalize(v: &mut [C64], basis: &[Vec<C64>]) {
    for _ in 0..2 {
        for b in basis {
            let dot = b.iter().zip(v.iter()).fold(C64::ZERO, |acc, (x, y)| acc + x.conj() * *y);
            for (z, x) in v.iter_mut().zip(b) {
                *z -= dot * *x;
            }
        }
    }
}

/// A unitary whose column k is column k of `cols` over `norms[k]` for each
/// k with `keep(k)`; each other column is the unit vector along its column
/// of `cols`, made orthogonal to the columns found before it (any unit
/// vector that is, if nothing of it is left). They are found longest
/// first: a column with nothing left takes an arbitrary direction, which
/// must not be one a longer column still needs. (With equal cosines and
/// sines, as at angles of π/4, rounding decides which of A0 and A1 keeps a
/// column and which completes it, so a completed column can be as long as
/// a kept one.)
fn complete(cols: &Mat, norms: &[f64], keep: impl Fn(usize) -> bool) -> Mat {
    let m = cols.d;
    let mut out: Vec<Option<Vec<C64>>> = (0..m)
        .map(|k| keep(k).then(|| cols.column(k).iter().map(|z| z.scale(1.0 / norms[k])).collect()))
        .collect();
    let mut rest: Vec<usize> = (0..m).filter(|&k| out[k].is_none()).collect();
    rest.sort_by(|&a, &b| norms[b].total_cmp(&norms[a]));
    for k in rest {
        let basis: Vec<Vec<C64>> = out.iter().flatten().cloned().collect();
        let mut v = cols.column(k);
        orthogonalize(&mut v, &basis);
        if norm(&v) < 1e-13 {
            v = (0..m)
                .map(|j| {
                    let mut e = vec![C64::ZERO; m];
                    e[j] = C64::ONE;
                    orthogonalize(&mut e, &basis);
                    e
                })
                .max_by(|a, b| norm(a).total_cmp(&norm(b)))
                .expect("m > 0");
        }
        let length = norm(&v);
        out[k] = Some(v.iter().map(|z| z.scale(1.0 / length)).collect());
    }
    let columns: Vec<Vec<C64>> = out.into_iter().flatten().collect();
    Mat { d: m, e: (0..m * m).map(|n| columns[n % m][n / m]).collect() }
}

/// Rotate the columns `set` of `q` among themselves until those of `a q`
/// are orthogonal for their lengths, by one-sided Jacobi rotations: each
/// pair's rotation diagonalizes their 2x2 block of (a q)† (a q). Unlike
/// the eigenvectors of that matrix, this tells apart columns of lengths
/// below √ε, down to rounding.
fn orthogonalize_columns(q: &mut Mat, a: &Mat, set: &[usize]) {
    let m = q.d;
    let mut y = a.mul(q);
    for _ in 0..30 {
        let mut rotated = false;
        for (i, &p) in set.iter().enumerate() {
            for &r in &set[i + 1..] {
                let (yp, yr) = (y.column(p), y.column(r));
                let (alpha, beta) = (norm(&yp).powi(2), norm(&yr).powi(2));
                let gamma = yp.iter().zip(&yr).fold(C64::ZERO, |acc, (x, z)| acc + x.conj() * *z);
                let g = gamma.norm();
                // A column shorter than rounding (1e-15) has no direction
                // worth finding, and rotating it against the others only
                // shrinks it, toward underflow, where e below is no longer
                // of modulus 1.
                if alpha.min(beta) <= 1e-30 || g <= 1e-14 * (alpha * beta).sqrt() {
                    continue;
                }
                rotated = true;
                // As in hermitian_eigen, for the block [[α, γ], [γ*, β]].
                let tau = (beta - alpha) / (2.0 * g);
                let t = tau.signum() / (tau.abs() + (1.0 + tau * tau).sqrt());
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                let e = C64(gamma.0 / g, -gamma.1 / g);
                let (grp, grr) = (e.scale(-s), e.scale(c));
                for mat in [&mut y, &mut *q] {
                    for k in 0..m {
                        let (xp, xr) = (mat.e[k * m + p], mat.e[k * m + r]);
                        mat.e[k * m + p] = xp.scale(c) + xr * grp;
                        mat.e[k * m + r] = xp.scale(s) + xr * grr;
                    }
                }
            }
        }
        if !rotated {
            break;
        }
    }
}

/// A cosine-sine decomposition, U = (A0 ⊕ A1) · [[C, -S], [S, C]] ·
/// (B0 ⊕ B1), with C = diag(cos φ) and S = diag(sin φ).
struct CosineSine {
    a0: Mat,
    a1: Mat,
    phi: Vec<f64>,
    b0: Mat,
    b1: Mat,
}

/// U00† U00 = Q C² Q†, so U00 Q = A0 C and U10 Q = A1 S have orthogonal
/// columns, of lengths c_k and s_k. Of A0 and A1, the columns whose length
/// is at least 1/√2 are those divided by it; the others are completed to a
/// unitary (their lengths being small, how well they are known matters
/// little). B0 = Q†, and B1 = C A1† U11 - S A0† U01.
///
/// The eigenvalues c_k² tell apart sines near 0 (cosines near 1) only to
/// within √ε: of sines of 1e-9, Q's columns are any basis of their span,
/// and the columns of U10 Q, tiny, are far from orthogonal for their
/// length, so completing A1 would lose them. [`orthogonalize_columns`]
/// rotates Q's columns among those with s_k ≤ c_k until the columns of
/// U10 Q are orthogonal for their lengths, and likewise those with
/// c_k < s_k for U00 Q. Exactly, the rotations only mix columns of equal
/// c_k, so Q stays an eigenbasis of U00† U00.
fn cosine_sine(u: &Mat) -> Option<CosineSine> {
    let m = u.d / 2;
    let (u00, u01, u10, u11) = (u.quarter(0, 0), u.quarter(0, 1), u.quarter(1, 0), u.quarter(1, 1));
    let (_, q) = hermitian_eigen(&u00.adjoint().mul(&u00).e, m);
    let mut q = Mat { d: m, e: q };
    let (x, y) = (u00.mul(&q), u10.mul(&q));
    let (small_s, small_c): (Vec<usize>, Vec<usize>) =
        (0..m).partition(|&k| norm(&y.column(k)) <= norm(&x.column(k)));
    orthogonalize_columns(&mut q, &u10, &small_s);
    orthogonalize_columns(&mut q, &u00, &small_c);
    let (x, y) = (u00.mul(&q), u10.mul(&q));
    let c: Vec<f64> = (0..m).map(|k| norm(&x.column(k))).collect();
    let s: Vec<f64> = (0..m).map(|k| norm(&y.column(k))).collect();
    let a0 = complete(&x, &c, |k| c[k] >= s[k]);
    let a1 = complete(&y, &s, |k| c[k] < s[k]);
    let phi: Vec<f64> = (0..m).map(|k| s[k].atan2(c[k])).collect();
    let cos = |k: usize| C64(phi[k].cos(), 0.0);
    let sin = |k: usize| C64(phi[k].sin(), 0.0);
    let b0 = q.adjoint();
    let (p, r) = (a1.adjoint().mul(&u11), a0.adjoint().mul(&u01));
    let b1 =
        Mat { d: m, e: (0..m * m).map(|n| p.e[n] * cos(n / m) - r.e[n] * sin(n / m)).collect() };

    let neg_sin = |k: usize| -sin(k);
    let ok = [
        (&u00, a0.scaled(true, cos).mul(&b0)),
        (&u10, a1.scaled(true, sin).mul(&b0)),
        (&u01, a0.scaled(true, neg_sin).mul(&b1)),
        (&u11, a1.scaled(true, cos).mul(&b1)),
    ]
    .iter()
    .all(|(block, back)| block.max_diff(back) <= TOLERANCE);
    ok.then_some(CosineSine { a0, a1, phi, b0, b1 })
}

/// V, D and W of a demultiplexing.
type Demultiplexed = (Mat, Vec<C64>, Mat);

/// X0 ⊕ X1 = (I ⊗ V) (D ⊕ D†) (I ⊗ W): V and D² from the eigenvectors and
/// eigenvalues of the unitary X0 X1†, found as those of the Hermitian
/// Re + r Im for a few fixed r (as for M in the two-qubit case, the most
/// accurate kept), and W = D V† X1.
fn demultiplex(x0: &Mat, x1: &Mat) -> Option<Demultiplexed> {
    let m = x0.d;
    let w = x0.mul(&x1.adjoint());
    let wa = w.adjoint();
    let mut best: Option<(f64, Demultiplexed)> = None;
    for r in [1.0, 0.618_033_988_7, 2.236_067_977, 0.414_213_562_4, 3.302_775_638] {
        // (W + W†)/2 + r (W - W†)/(2i)
        let h: Vec<C64> = (0..m * m)
            .map(|n| (w.e[n] + wa.e[n]).scale(0.5) + (w.e[n] - wa.e[n]) * C64(0.0, -0.5 * r))
            .collect();
        let (_, v) = hermitian_eigen(&h, m);
        let v = Mat { d: m, e: v };
        // If V is not an eigenbasis of X0 X1†, the check below fails.
        let lambda = v.adjoint().mul(&w).mul(&v);
        let d: Vec<C64> = (0..m).map(|k| C64::exp_i(arg(lambda.at(k, k)) / 2.0)).collect();
        let right = v.adjoint().mul(x1).scaled(false, |k| d[k]);
        let error = v.scaled(true, |k| d[k]).mul(&right).max_diff(x0);
        if best.as_ref().is_none_or(|(least, _)| error < *least) {
            best = Some((error, (v, d, right)));
        }
        if error <= ACCURATE {
            break;
        }
    }
    best.filter(|(error, _)| *error <= TOLERANCE).map(|(_, found)| found)
}

/// The rotation about Y or Z on `target` by `angles[j]` when `controls`
/// hold j (`controls[0]` the most significant bit): Gray-code order, each
/// rotation's angle a Walsh-Hadamard coefficient of `angles`, and one CX
/// between consecutive rotations; 2^k CX for k controls.
fn multiplexed_rotation(target: QWire, controls: &[QWire], angles: &[f64], y: bool) -> Vec<Op> {
    let k = controls.len();
    let count = angles.len();
    debug_assert_eq!(count, 1 << k);
    let coefficient = |s: usize| {
        (0..count)
            .map(|j| if (s & j).count_ones().is_multiple_of(2) { angles[j] } else { -angles[j] })
            .sum::<f64>()
            / count as f64
    };
    let mut ops = Vec::new();
    for i in 0..count {
        if i > 0 {
            // Code words i-1 and i differ in the lowest set bit of i.
            ops.push(cx(controls[k - 1 - i.trailing_zeros() as usize], target));
        }
        let angle = coefficient(i ^ (i >> 1));
        if angle.abs() > 1e-15 {
            let p = Param::Resolved(angle);
            let gate = if y { Gate1q::Ry(p) } else { Gate1q::Rz(p) };
            ops.push(Op::Gate1q(ApplyGate1q { wire: target, gate }));
        }
    }
    if k > 0 {
        // The last code word is the top bit alone.
        ops.push(cx(controls[0], target));
    }
    ops
}

/// Decompose a unitary on `wires`, row-major with `wires[0]` as the most
/// significant bit, into U3, Ry, Rz and CX gates and global phases.
pub(super) fn decompose_unitary(wires: &[QWire], matrix: &[C64]) -> Result<Vec<Op>, MicroError> {
    let n = wires.len();
    let failed =
        |why: &str| MicroError::UnsupportedGate { gate: format!("{n}-qubit unitary: {why}") };
    let d = 1usize << n;
    if n == 0 || matrix.len() != d * d {
        return Err(failed(&format!("a matrix of {} entries", matrix.len())));
    }
    let u = Mat { d, e: matrix.to_vec() };
    let product = u.adjoint().mul(&u);
    if (0..d * d)
        .any(|i| (product.e[i] - if i / d == i % d { C64::ONE } else { C64::ZERO }).norm() > 1e-8)
    {
        return Err(failed("the matrix is not unitary"));
    }
    let mut ops = Vec::new();
    shannon(wires, &u, &mut ops).ok_or_else(|| failed("a factorization did not converge"))?;
    Ok(ops)
}

fn shannon(wires: &[QWire], u: &Mat, ops: &mut Vec<Op>) -> Option<()> {
    match wires.len() {
        1 => {
            let m: M2 = u.e.as_slice().try_into().expect("a 2x2 matrix");
            let zyz = Zyz::of(&m);
            ops.push(Op::Gate1q(ApplyGate1q { wire: wires[0], gate: zyz.gate() }));
            ops.push(Op::GlobalPhase(zyz.phase));
        }
        2 => {
            let m: M4 = u.e.as_slice().try_into().expect("a 4x4 matrix");
            ops.extend(decompose_two_qubit(wires[0], wires[1], &m).ok()?);
        }
        _ => {
            let cs = cosine_sine(u)?;
            let (first, rest) = (wires[0], &wires[1..]);
            let demultiplexed = |x0: &Mat, x1: &Mat, ops: &mut Vec<Op>| -> Option<()> {
                let (v, d, w) = demultiplex(x0, x1)?;
                shannon(rest, &w, ops)?;
                // D ⊕ D† is Rz(-2 arg d_j) on the first wire when the rest hold j.
                let angles: Vec<f64> = d.iter().map(|z| -2.0 * arg(*z)).collect();
                ops.extend(multiplexed_rotation(first, rest, &angles, false));
                shannon(rest, &v, ops)
            };
            demultiplexed(&cs.b0, &cs.b1, ops)?;
            // [[cos φ_j, -sin φ_j], [sin φ_j, cos φ_j]] is Ry(2 φ_j).
            let angles: Vec<f64> = cs.phi.iter().map(|p| 2.0 * p).collect();
            ops.extend(multiplexed_rotation(first, rest, &angles, true));
            demultiplexed(&cs.a0, &cs.a1, ops)?;
        }
    }
    Some(())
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

    fn cx_count(ops: &[Op]) -> usize {
        ops.iter().filter(|op| matches!(op, Op::Gate2q(_))).count()
    }

    /// Synthesize `u` on n wires and check the circuit's matrix, global
    /// phase included; the CX count.
    fn check_n(n: usize, u: &[C64]) -> usize {
        let ops = decompose_unitary(&make_wires(n), u).unwrap();
        assert!(unitaries_equal(&gate_sequence_unitary(&ops, n as u8), u, 1e-9));
        cx_count(&ops)
    }

    /// The matrix of a permutation of basis states, with a phase on each.
    fn permutation(table: &[usize], phases: &[f64]) -> Vec<C64> {
        let d = table.len();
        let mut u = vec![C64::ZERO; d * d];
        for (col, &row) in table.iter().enumerate() {
            u[row * d + col] = C64::exp_i(phases[col]);
        }
        u
    }

    #[test]
    fn test_multiplexed_rotation() {
        let mut seed = 3u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 11) as f64 / (1u64 << 53) as f64 * 6.0 - 3.0
        };
        for k in 0..=3usize {
            for y in [true, false] {
                let angles: Vec<f64> = (0..1 << k).map(|_| next()).collect();
                let wires = make_wires(k + 1);
                let ops = multiplexed_rotation(wires[0], &wires[1..], &angles, y);
                assert_eq!(cx_count(&ops), if k == 0 { 0 } else { 1 << k });
                // The rotation by angles[j] on the first wire, the rest holding j.
                let d = 2usize << k;
                let mut want = vec![C64::ZERO; d * d];
                for (j, &a) in angles.iter().enumerate() {
                    let r = if y { ry_matrix(a) } else { rz_matrix(a) };
                    for (t, s) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                        want[((t << k) | j) * d + ((s << k) | j)] = r[t * 2 + s];
                    }
                }
                let got = gate_sequence_unitary(&ops, k as u8 + 1);
                assert!(unitaries_equal(&got, &want, 1e-12), "k = {k}, y = {y}");
            }
        }
    }

    /// The CX count of the Shannon decomposition on n qubits: four halves
    /// and three multiplexed rotations of 2^(n-1) CX each.
    fn cx_bound(n: usize) -> usize {
        (3..=n).fold(3, |c, k| 4 * c + 3 * (1 << (k - 1)))
    }

    #[test]
    fn test_random_unitaries_on_more_qubits() {
        assert_eq!((cx_bound(3), cx_bound(4)), (24, 120));
        for (n, seeds) in [(3usize, 0..20u64), (4, 20..24), (5, 24..25)] {
            for seed in seeds {
                let u = random_unitary(1 << n, seed);
                assert!(check_n(n, &u) <= cx_bound(n), "n = {n}, seed {seed}");
            }
        }
    }

    /// Matrices with exactly degenerate cosine-sine and demultiplexing
    /// steps: blocks that are zero, equal, or the identity.
    #[test]
    fn test_structured_unitaries_on_three_qubits() {
        let h = std::f64::consts::FRAC_1_SQRT_2;
        let hadamard: M2 = [C64(h, 0.0), C64(h, 0.0), C64(h, 0.0), C64(-h, 0.0)];
        let x: M2 = [C64::ZERO, C64::ONE, C64::ONE, C64::ZERO];
        let kron_n = |a: &M2, b: &[C64]| -> Vec<C64> {
            let m = (b.len() as f64).sqrt() as usize;
            let d = 2 * m;
            (0..d * d)
                .map(|n| {
                    let (r, c) = (n / d, n % d);
                    a[(r / m) * 2 + c / m] * b[(r % m) * m + c % m]
                })
                .collect()
        };
        let direct_sum = |a: &[C64], b: &[C64]| -> Vec<C64> {
            let m = (a.len() as f64).sqrt() as usize;
            let d = 2 * m;
            (0..d * d)
                .map(|n| {
                    let (r, c) = (n / d, n % d);
                    match (r < m, c < m) {
                        (true, true) => a[r * m + c],
                        (false, false) => b[(r - m) * m + c - m],
                        _ => C64::ZERO,
                    }
                })
                .collect()
        };
        let identity4: Vec<C64> =
            (0..16).map(|n| if n % 5 == 0 { C64::ONE } else { C64::ZERO }).collect();
        let zeros = [0.0; 8];
        let random4 = random_unitary(4, 90);
        let phases: Vec<f64> = (0..8).map(|k| 0.37 * k as f64 - 1.0).collect();
        let cases: Vec<(&str, Vec<C64>)> = vec![
            ("identity", permutation(&[0, 1, 2, 3, 4, 5, 6, 7], &zeros)),
            ("toffoli", permutation(&[0, 1, 2, 3, 4, 5, 7, 6], &zeros)),
            ("fredkin", permutation(&[0, 1, 2, 3, 4, 6, 5, 7], &zeros)),
            (
                "ccz",
                permutation(&[0, 1, 2, 3, 4, 5, 6, 7], &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, PI]),
            ),
            ("diagonal", permutation(&[0, 1, 2, 3, 4, 5, 6, 7], &phases)),
            ("cycle", permutation(&[3, 6, 0, 7, 1, 2, 5, 4], &phases)),
            ("hhh", kron_n(&hadamard, &kron_n(&hadamard, &hadamard))),
            ("x first", kron_n(&x, &random4)),
            ("h first", kron_n(&hadamard, &random4)),
            ("controlled", direct_sum(&identity4, &random4)),
            ("equal blocks", direct_sum(&random4, &random4)),
            (
                "i x random",
                direct_sum(&random4, &random4.iter().map(|z| *z * C64::I).collect::<Vec<_>>()),
            ),
        ];
        for (name, u) in cases {
            let ops =
                decompose_unitary(&make_wires(3), &u).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert!(unitaries_equal(&gate_sequence_unitary(&ops, 3), &u, 1e-9), "{name}");
            assert!(cx_count(&ops) <= 24, "{name}");
        }
    }

    /// The unitaries on `n` qubits that `test_structured_unitaries_on_more_qubits`
    /// synthesizes: permutations (with and without phases), diagonals, H⊗n,
    /// the QFT and Grover's diffusion.
    fn structured_unitaries(n: usize) -> Vec<(&'static str, Vec<C64>)> {
        let d = 1usize << n;
        let none = vec![0.0; d];
        let perm = |f: &dyn Fn(usize) -> usize| (0..d).map(f).collect::<Vec<_>>();
        let mut seed = 11 + n as u64;
        let mut shuffled: Vec<usize> = (0..d).collect();
        for i in (1..d).rev() {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            shuffled.swap(i, (seed >> 33) as usize % (i + 1));
        }
        let phases: Vec<f64> = (0..d).map(|k| 0.37 * k as f64 - 1.0).collect();
        let mut minus_last = none.clone();
        minus_last[d - 1] = PI;
        let reverse = |k: usize| (0..n).fold(0, |r, b| r | (((k >> b) & 1) << (n - 1 - b)));
        let swap_ends = |k: usize| {
            let (high, low) = ((k >> (n - 1)) & 1, k & 1);
            (k & !(1 | (1 << (n - 1)))) | (low << (n - 1)) | high
        };
        let h = 1.0 / (d as f64).sqrt();
        let dense = |f: &dyn Fn(usize, usize) -> C64| -> Vec<C64> {
            (0..d * d).map(|e| f(e / d, e % d)).collect()
        };
        let sign = |r: usize, c: usize| if (r & c).count_ones().is_multiple_of(2) { h } else { -h };
        let delta = |r: usize, c: usize| if r == c { 1.0 } else { 0.0 };
        vec![
            ("identity", permutation(&perm(&|k| k), &none)),
            ("shift by 1", permutation(&perm(&|k| (k + 1) % d), &none)),
            ("shift by -1", permutation(&perm(&|k| (k + d - 1) % d), &none)),
            ("shift by 3", permutation(&perm(&|k| (k + 3) % d), &none)),
            ("shift by half", permutation(&perm(&|k| (k + d / 2) % d), &none)),
            ("shift with phases", permutation(&perm(&|k| (k + 1) % d), &phases)),
            ("multiply by 3", permutation(&perm(&|k| (3 * k) % d), &none)),
            ("bit reversal", permutation(&perm(&reverse), &none)),
            ("swap ends", permutation(&perm(&swap_ends), &none)),
            (
                "multi-controlled x",
                permutation(&perm(&|k| if k >= d - 2 { k ^ 1 } else { k }), &none),
            ),
            ("multi-controlled z", permutation(&perm(&|k| k), &minus_last)),
            ("diagonal", permutation(&perm(&|k| k), &phases)),
            ("shuffled", permutation(&shuffled, &none)),
            ("shuffled with phases", permutation(&shuffled, &phases)),
            ("h on every qubit", dense(&|r, c| C64(sign(r, c), 0.0))),
            ("qft", dense(&|r, c| C64::exp_i(2.0 * PI * (r * c) as f64 / d as f64).scale(h))),
            ("grover diffusion", dense(&|r, c| C64(2.0 / d as f64 - delta(r, c), 0.0))),
        ]
    }

    /// Matrices whose cosine-sine and demultiplexing steps meet equal
    /// angles (cosines and sines of 1/√2), clusters of sines below √ε,
    /// and columns no longer than rounding. The circuits are held to 1e-10:
    /// taking the first acceptable r in the eigen steps left errors of
    /// 4e-10. One six-qubit matrix, of the three that took a column at
    /// rounding's length toward underflow, keeps the test short.
    #[test]
    fn test_structured_unitaries_on_more_qubits() {
        let mut cases: Vec<(usize, &str, Vec<C64>)> = Vec::new();
        for n in [4, 5] {
            cases.extend(structured_unitaries(n).into_iter().map(|(name, u)| (n, name, u)));
        }
        let six = structured_unitaries(6).into_iter().find(|(name, _)| *name == "multiply by 3");
        cases.extend(six.map(|(name, u)| (6, name, u)));
        for (n, name, u) in cases {
            let ops = decompose_unitary(&make_wires(n), &u)
                .unwrap_or_else(|e| panic!("{n} qubits, {name}: {e}"));
            let got = gate_sequence_unitary(&ops, n as u8);
            assert!(unitaries_equal(&got, &u, 1e-10), "{n} qubits, {name}");
            assert!(cx_count(&ops) <= cx_bound(n), "{n} qubits, {name}");
        }
    }

    #[test]
    fn test_not_unitary_is_refused() {
        let mut u: M4 = random_unitary(4, 5).try_into().unwrap();
        u[3] += C64(0.01, 0.0);
        assert!(decompose_two_qubit(QWire(0), QWire(1), &u).is_err());
        let mut v = random_unitary(8, 6);
        v[9] += C64(0.0, 0.01);
        assert!(decompose_unitary(&make_wires(3), &v).is_err());
        assert!(decompose_unitary(&make_wires(3), &v[..63]).is_err());
    }
}
