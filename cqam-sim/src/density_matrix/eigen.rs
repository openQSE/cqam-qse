//! Eigenvalues of a complex Hermitian matrix, in O(dim^3).
//!
//! Householder reflections reduce the matrix to a Hermitian tridiagonal
//! one. Its off-diagonal entries can be made real by a diagonal unitary
//! similarity, which changes no eigenvalue, so the eigenvalues are those of
//! the real symmetric tridiagonal matrix with their moduli. The implicit QL
//! algorithm with Wilkinson shifts then finds them in O(dim^2) (Numerical
//! Recipes' tqli, without eigenvectors).

use crate::complex::C64;
use crate::par;

/// The eigenvalues of the `dim` x `dim` Hermitian matrix `a` (row-major;
/// overwritten), in descending order, with negative ones (rounding error,
/// for a positive semidefinite matrix) clamped to 0.
pub(super) fn hermitian_eigenvalues(a: &mut [C64], dim: usize) -> Vec<f64> {
    let (mut d, mut e) = tridiagonalize(a, dim);
    tridiagonal_eigenvalues(&mut d, &mut e);
    let mut eigenvalues: Vec<f64> = d.into_iter().map(|x| x.max(0.0)).collect();
    eigenvalues.sort_by(|x, y| y.total_cmp(x));
    eigenvalues
}

/// Reduce `a` to tridiagonal form: the diagonal `d`, and in `e[i]` the
/// modulus of the entry coupling i and i + 1 (`e[dim - 1]` is 0).
fn tridiagonalize(a: &mut [C64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut d = vec![0.0; n];
    let mut e = vec![0.0; n];
    for k in 0..n.saturating_sub(2) {
        d[k] = a[k * n + k].0;
        // The reflection H = I - tau v v^dagger maps x, column k below the
        // diagonal, to -phase * |x| e_1, phase that of x's first entry.
        let m = n - k - 1;
        let x: Vec<C64> = (k + 1..n).map(|i| a[i * n + k]).collect();
        let alpha = x.iter().map(|z| z.norm_sq()).sum::<f64>().sqrt();
        e[k] = alpha;
        if alpha == 0.0 {
            continue;
        }
        let phase = if x[0].norm() > 0.0 { x[0].scale(1.0 / x[0].norm()) } else { C64::ONE };
        let mut v = x;
        v[0] += phase.scale(alpha);
        let tau = 2.0 / v.iter().map(|z| z.norm_sq()).sum::<f64>();
        // On the trailing block B: H B H = B - v q^dagger - q v^dagger, with
        // p = tau B v, K = tau (v^dagger p) / 2 and q = p - K v.
        let block = |i: usize, j: usize| a[(k + 1 + i) * n + k + 1 + j];
        let p = par::map(m, |i| (0..m).fold(C64::ZERO, |s, j| s + block(i, j) * v[j]).scale(tau));
        let kk = tau * v.iter().zip(&p).fold(C64::ZERO, |s, (vi, pi)| s + vi.conj() * *pi).0 / 2.0;
        let q: Vec<C64> = p.iter().zip(&v).map(|(pi, vi)| *pi - vi.scale(kk)).collect();
        par::for_each_row(&mut a[(k + 1) * n..], n, |i, row| {
            for j in 0..m {
                row[k + 1 + j] -= v[i] * q[j].conj() + q[i] * v[j].conj();
            }
        });
    }
    // The trailing 2 x 2 (or 1 x 1) block is already tridiagonal.
    if n >= 2 {
        d[n - 2] = a[(n - 2) * n + n - 2].0;
        e[n - 2] = a[(n - 1) * n + n - 2].norm();
    }
    if n >= 1 {
        d[n - 1] = a[(n - 1) * n + n - 1].0;
    }
    (d, e)
}

/// Replace the diagonal `d` of the symmetric tridiagonal matrix with
/// off-diagonal `e` (`e[i]` couples i and i + 1; `e` is destroyed) by its
/// eigenvalues, unsorted: implicit QL with Wilkinson shifts.
fn tridiagonal_eigenvalues(d: &mut [f64], e: &mut [f64]) {
    let n = d.len();
    for l in 0..n {
        // Each eigenvalue converges in a few iterations; the cap only
        // guards against a matrix that is not Hermitian (NaN entries).
        for _ in 0..60 {
            // The block that starts at l ends at the first negligible e[m].
            let m = (l..n - 1)
                .find(|&m| e[m].abs() <= f64::EPSILON * (d[m].abs() + d[m + 1].abs()))
                .unwrap_or(n - 1);
            if m == l {
                break;
            }
            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let mut r = g.hypot(1.0);
            g = d[m] - d[l] + e[l] / (g + if g >= 0.0 { r } else { -r });
            let (mut s, mut c, mut p) = (1.0, 1.0, 0.0);
            let mut deflated = false;
            for i in (l..m).rev() {
                let f = s * e[i];
                let b = c * e[i];
                r = f.hypot(g);
                e[i + 1] = r;
                if r == 0.0 {
                    // Underflow: the block splits at i + 1; start again.
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    deflated = true;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
            }
            if deflated {
                continue;
            }
            d[l] -= p;
            e[l] = g;
            e[m] = 0.0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_matrices() {
        assert!(hermitian_eigenvalues(&mut [], 0).is_empty());
        assert_eq!(hermitian_eigenvalues(&mut [C64(0.3, 0.0)], 1), vec![0.3]);
        // [[0.5, 0.5i], [-0.5i, 0.5]] = |v><v|, v = (1, -i)/sqrt(2).
        let mut a = [C64(0.5, 0.0), C64(0.0, 0.5), C64(0.0, -0.5), C64(0.5, 0.0)];
        let ev = hermitian_eigenvalues(&mut a, 2);
        assert!((ev[0] - 1.0).abs() < 1e-15 && ev[1].abs() < 1e-15, "{:?}", ev);
    }

    #[test]
    fn a_real_tridiagonal_matrix() {
        // The n x n matrix with 2 on the diagonal and -1 beside it has
        // eigenvalues 2 - 2 cos(k pi / (n + 1)), k = 1..n.
        let n = 9;
        let mut a = vec![C64::ZERO; n * n];
        for i in 0..n {
            a[i * n + i] = C64(2.0, 0.0);
            if i + 1 < n {
                a[i * n + i + 1] = C64(-1.0, 0.0);
                a[(i + 1) * n + i] = C64(-1.0, 0.0);
            }
        }
        let got = hermitian_eigenvalues(&mut a, n);
        let mut want: Vec<f64> = (1..=n)
            .map(|k| 2.0 - 2.0 * (k as f64 * std::f64::consts::PI / (n + 1) as f64).cos())
            .collect();
        want.sort_by(|x, y| y.total_cmp(x));
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() < 1e-12, "{:?} != {:?}", got, want);
        }
    }
}
