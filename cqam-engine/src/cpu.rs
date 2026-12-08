//! In-place CPU kernels for [`Prim`]s, in f64.
//!
//! A pure state is its amplitude vector. A mixed state is its density
//! matrix, row-major, read as a vector over 2n qubits: `rho[i][j]` sits at
//! index i * 2^n + j, so the row's qubit q is bit 2n-1-q and the column's is
//! bit n-1-q. U rho U^dagger is then U on the row qubits followed by U* on
//! the column qubits, and a channel is one superoperator matrix on both. One
//! set of kernels serves both representations, and nothing is copied.
//!
//! Every primitive acts on blocks: the 2^k entries that share the bits of
//! the non-target qubits, with every control bit set. Blocks are disjoint,
//! so large states process them in parallel; no block reads another, so the
//! result does not depend on the split.

use crate::prim::Prim;
use cqam_core::complex::C64;
use cqam_core::error::CqamError;
use rayon::prelude::*;
use std::f64::consts::PI;

/// States at least this long (in entries) are processed in parallel.
pub const PAR_MIN_LEN: usize = 1 << 12;

/// Apply `prim` to the amplitudes of an `num_qubits`-qubit pure state.
pub fn apply_pure(amps: &mut [C64], num_qubits: u8, prim: &Prim) -> Result<(), CqamError> {
    check_len(amps.len(), num_qubits as u32)?;
    prim.validate(num_qubits)?;
    if let Prim::Channel { .. } = prim {
        return Err(CqamError::TypeMismatch {
            instruction: "engine".to_string(),
            detail: "a channel needs a mixed state".to_string(),
        });
    }
    let parallel = amps.len() >= PAR_MIN_LEN;
    apply_bits(amps, &Layout::new(num_qubits as u32, 0, prim), prim, parallel);
    Ok(())
}

/// Apply `prim` to the density matrix (row-major) of an `num_qubits`-qubit
/// mixed state.
pub fn apply_mixed(rho: &mut [C64], num_qubits: u8, prim: &Prim) -> Result<(), CqamError> {
    let n = num_qubits as u32;
    check_len(rho.len(), 2 * n)?;
    prim.validate(num_qubits)?;
    let parallel = rho.len() >= PAR_MIN_LEN;
    match prim {
        Prim::Channel { targets, kraus } => {
            // Rows first, then columns: sub-index (i, j) of rho[i][j].
            let both: Vec<u8> = targets.iter().chain(targets).copied().collect();
            let m = superoperator(kraus, 1 << targets.len());
            let superop = Prim::Mat { targets: both, controls: vec![], m };
            let mut layout = Layout::new(2 * n, 0, &superop);
            let k = targets.len();
            for (i, &q) in targets.iter().enumerate() {
                layout.target_bits[i] = 2 * n - 1 - q as u32;
                layout.target_bits[k + i] = n - 1 - q as u32;
            }
            layout.refresh();
            apply_bits(rho, &layout, &superop, parallel);
        }
        _ => {
            apply_bits(rho, &Layout::new(2 * n, 0, prim), prim, parallel);
            let conj = prim.conj().expect("only channels lack a conjugate");
            apply_bits(rho, &Layout::new(2 * n, n, &conj), &conj, parallel);
        }
    }
    Ok(())
}

fn check_len(len: usize, bits: u32) -> Result<(), CqamError> {
    if bits < usize::BITS && len == 1usize << bits {
        Ok(())
    } else {
        Err(CqamError::TypeMismatch {
            instruction: "engine".to_string(),
            detail: format!("a state of {} entries is not 2^{}", len, bits),
        })
    }
}

/// S = sum_i K_i (x) K_i^*, so that S vec(rho) = vec(sum_i K_i rho K_i^dagger)
/// for row-major vec.
fn superoperator(kraus: &[Vec<C64>], dim: usize) -> Vec<C64> {
    let big = dim * dim;
    let mut s = vec![C64::ZERO; big * big];
    for k in kraus {
        for i in 0..dim {
            for ip in 0..dim {
                let a = k[i * dim + ip];
                for j in 0..dim {
                    for jp in 0..dim {
                        s[(i * dim + j) * big + ip * dim + jp] += a * k[j * dim + jp].conj();
                    }
                }
            }
        }
    }
    s
}

// =============================================================================
// Blocks
// =============================================================================

/// Where a primitive's qubits sit in the index of an `nbits`-bit vector.
struct Layout {
    nbits: u32,
    /// Bit position of each target, `targets[0]` first (the sub-index MSB).
    target_bits: Vec<u32>,
    /// Bit positions of the controls.
    control_bits: Vec<u32>,
    /// Target and control positions, ascending: zero bits to insert into a
    /// block number to get its base index.
    fixed_bits: Vec<u32>,
    control_mask: usize,
    /// Index offset of each sub-basis state within a block.
    offsets: Vec<usize>,
}

impl Layout {
    /// The layout of `prim`'s qubits, qubit q at bit nbits - 1 - (q + shift).
    fn new(nbits: u32, shift: u32, prim: &Prim) -> Layout {
        let bit = |&q: &u8| nbits - 1 - (q as u32 + shift);
        let mut layout = Layout {
            nbits,
            target_bits: prim.targets().iter().map(bit).collect(),
            control_bits: prim.controls().iter().map(bit).collect(),
            fixed_bits: vec![],
            control_mask: 0,
            offsets: vec![],
        };
        layout.refresh();
        layout
    }

    /// Recompute the derived fields after the bit positions change.
    fn refresh(&mut self) {
        self.fixed_bits = self.target_bits.iter().chain(&self.control_bits).copied().collect();
        self.fixed_bits.sort_unstable();
        self.control_mask = self.control_bits.iter().fold(0, |m, &b| m | 1 << b);
        // offsets[s] sets target i's bit where s has bit k - 1 - i. Each
        // target, the last first, doubles the table: the new half adds its
        // bit, the most significant of s so far. That is O(2^k); a loop
        // over the targets for each entry, O(2^k k), took four fifths of a
        // whole-register diffusion's time.
        let mut offsets = Vec::with_capacity(1 << self.target_bits.len());
        offsets.push(0usize);
        for &b in self.target_bits.iter().rev() {
            for s in 0..offsets.len() {
                let offset = offsets[s] | 1 << b;
                offsets.push(offset);
            }
        }
        self.offsets = offsets;
    }

    fn num_blocks(&self) -> usize {
        1 << (self.nbits as usize - self.fixed_bits.len())
    }

    /// The base index of block `b`: its bits spread over the free positions,
    /// with every control bit set.
    fn base(&self, b: usize) -> usize {
        let spread =
            self.fixed_bits.iter().fold(b, |x, &p| ((x >> p) << (p + 1)) | (x & ((1 << p) - 1)));
        spread | self.control_mask
    }
}

/// A pointer into the state shared by the workers, each of which touches
/// only its own blocks.
#[derive(Clone, Copy)]
struct Shared(*mut C64);
// SAFETY: workers write through it only to indices of their own block, and
// blocks are disjoint (see `Block`).
unsafe impl Send for Shared {}
// SAFETY: as above.
unsafe impl Sync for Shared {}

/// The entries of one block. Distinct blocks have distinct bases, which
/// differ in a bit outside the targets; the offsets set target bits only, so
/// two blocks never share an index, and every index is below 2^nbits, the
/// length of the state.
struct Block<'a> {
    data: Shared,
    base: usize,
    offsets: &'a [usize],
}

impl Block<'_> {
    #[inline]
    fn get(&self, s: usize) -> C64 {
        // SAFETY: see `Block`: the index is in bounds and no other worker
        // touches it.
        unsafe { *self.data.0.add(self.base + self.offsets[s]) }
    }

    #[inline]
    fn set(&self, s: usize, z: C64) {
        // SAFETY: as in `get`.
        unsafe { *self.data.0.add(self.base + self.offsets[s]) = z }
    }

    fn gather(&self, into: &mut Vec<C64>) {
        into.clear();
        into.extend((0..self.offsets.len()).map(|s| self.get(s)));
    }
}

/// Run `f` on every block of `layout` in `data`, with a scratch vector.
fn for_each_block<F>(data: &mut [C64], layout: &Layout, parallel: bool, f: F)
where
    F: Fn(&Block<'_>, &mut Vec<C64>) + Sync + Send,
{
    assert_eq!(data.len(), 1 << layout.nbits);
    let ptr = Shared(data.as_mut_ptr());
    let run = |b: usize, scratch: &mut Vec<C64>| {
        let block = Block { data: ptr, base: layout.base(b), offsets: &layout.offsets };
        f(&block, scratch);
    };
    if parallel {
        (0..layout.num_blocks()).into_par_iter().for_each_init(Vec::new, |s, b| run(b, s));
    } else {
        let mut scratch = Vec::new();
        (0..layout.num_blocks()).for_each(|b| run(b, &mut scratch));
    }
}

fn apply_bits(data: &mut [C64], layout: &Layout, prim: &Prim, parallel: bool) {
    let dim = layout.offsets.len();
    match prim {
        Prim::Mat { m, .. } if dim == 2 => for_each_block(data, layout, parallel, |b, _| {
            let (x, y) = (b.get(0), b.get(1));
            b.set(0, m[0] * x + m[1] * y);
            b.set(1, m[2] * x + m[3] * y);
        }),
        Prim::Mat { m, .. } => for_each_block(data, layout, parallel, |b, v| {
            b.gather(v);
            for (r, row) in m.chunks_exact(dim).enumerate() {
                b.set(r, row.iter().zip(v.iter()).fold(C64::ZERO, |acc, (&a, &x)| acc + a * x));
            }
        }),
        Prim::Diag { d, .. } => for_each_block(data, layout, parallel, |b, _| {
            for (s, &z) in d.iter().enumerate() {
                b.set(s, b.get(s) * z);
            }
        }),
        Prim::Phases { entries, .. } => for_each_block(data, layout, parallel, |b, _| {
            for &(s, z) in entries {
                b.set(s as usize, b.get(s as usize) * z);
            }
        }),
        Prim::Perm { table, .. } => for_each_block(data, layout, parallel, |b, v| {
            b.gather(v);
            for (s, &t) in table.iter().enumerate() {
                b.set(t as usize, v[s]);
            }
        }),
        Prim::Reflect { .. } => for_each_block(data, layout, parallel, |b, v| {
            b.gather(v);
            let two_mean = v.iter().fold(C64::ZERO, |acc, &x| acc + x).scale(2.0 / dim as f64);
            for (s, &x) in v.iter().enumerate() {
                b.set(s, two_mean - x);
            }
        }),
        Prim::Fourier { inverse, .. } => {
            let twiddles = twiddles(dim, if *inverse { -1.0 } else { 1.0 });
            let norm = 1.0 / (dim as f64).sqrt();
            for_each_block(data, layout, parallel, |b, v| {
                b.gather(v);
                fft(v, &twiddles);
                for (s, &x) in v.iter().enumerate() {
                    b.set(s, x.scale(norm));
                }
            })
        }
        Prim::Channel { .. } => unreachable!("channels arrive as superoperator matrices"),
    }
}

/// e^{sign * 2 pi i j / n} for j < n / 2.
fn twiddles(n: usize, sign: f64) -> Vec<C64> {
    (0..n / 2).map(|j| C64::exp_i(sign * 2.0 * PI * j as f64 / n as f64)).collect()
}

/// In-place radix-2 DFT: `v[j] <- sum_k v[k] e^{sign * 2 pi i jk / n}`, the
/// sign being the one `twiddles` was built with. `v.len()` is a power of two.
fn fft(v: &mut [C64], twiddles: &[C64]) {
    let n = v.len();
    if n < 2 {
        return;
    }
    let bits = n.trailing_zeros();
    for i in 0..n {
        let j = i.reverse_bits() >> (usize::BITS - bits);
        if i < j {
            v.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let stride = n / len;
        for start in (0..n).step_by(len) {
            for j in 0..len / 2 {
                let w = twiddles[j * stride];
                let (a, b) = (v[start + j], v[start + j + len / 2] * w);
                v[start + j] = a + b;
                v[start + j + len / 2] = a - b;
            }
        }
        len *= 2;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic pseudo-random amplitudes, normalised.
    pub(crate) fn state(dim: usize, seed: u64) -> Vec<C64> {
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        let v: Vec<C64> = (0..dim).map(|_| C64(next(), next())).collect();
        let norm = v.iter().map(|z| z.norm_sq()).sum::<f64>().sqrt();
        v.into_iter().map(|z| z.scale(1.0 / norm)).collect()
    }

    /// The matrix of `prim` on its own targets, from the definitions.
    fn sub_matrix(prim: &Prim) -> Vec<C64> {
        let k = prim.targets().len();
        let dim = 1usize << k;
        let mut m = vec![C64::ZERO; dim * dim];
        let diag = |m: &mut Vec<C64>, d: &[C64]| (0..dim).for_each(|s| m[s * dim + s] = d[s]);
        match prim {
            Prim::Mat { m: mat, .. } => m.clone_from(mat),
            Prim::Diag { d, .. } => diag(&mut m, d),
            Prim::Phases { entries, .. } => {
                let mut d = vec![C64::ONE; dim];
                entries.iter().for_each(|&(s, z)| d[s as usize] *= z);
                diag(&mut m, &d);
            }
            Prim::Perm { table, .. } => {
                table.iter().enumerate().for_each(|(s, &t)| m[t as usize * dim + s] = C64::ONE)
            }
            Prim::Reflect { .. } => (0..dim * dim).for_each(|i| {
                m[i] = C64(2.0 / dim as f64 - if i / dim == i % dim { 1.0 } else { 0.0 }, 0.0)
            }),
            Prim::Fourier { inverse, .. } => (0..dim * dim).for_each(|i| {
                let sign = if *inverse { -1.0 } else { 1.0 };
                let angle = sign * 2.0 * PI * ((i / dim) * (i % dim)) as f64 / dim as f64;
                m[i] = C64::exp_i(angle).scale(1.0 / (dim as f64).sqrt());
            }),
            Prim::Channel { .. } => unreachable!(),
        }
        m
    }

    /// The full 2^n x 2^n matrix of `prim` on an n-qubit register.
    fn full_matrix(prim: &Prim, n: u8) -> Vec<C64> {
        let dim = 1usize << n;
        let sub = sub_matrix(prim);
        let k = prim.targets().len();
        let bit = |q: u8| 1usize << (n - 1 - q);
        let target_mask = prim.targets().iter().fold(0, |m, &q| m | bit(q));
        let sub_index =
            |i: usize| prim.targets().iter().fold(0, |s, &q| s << 1 | usize::from(i & bit(q) != 0));
        let active = |i: usize| prim.controls().iter().all(|&q| i & bit(q) != 0);
        let mut full = vec![C64::ZERO; dim * dim];
        for r in 0..dim {
            for c in 0..dim {
                if r & !target_mask != c & !target_mask {
                    continue;
                }
                full[r * dim + c] = if active(c) {
                    sub[sub_index(r) * (1 << k) + sub_index(c)]
                } else if r == c {
                    C64::ONE
                } else {
                    C64::ZERO
                };
            }
        }
        full
    }

    fn mat_vec(m: &[C64], v: &[C64]) -> Vec<C64> {
        let dim = v.len();
        (0..dim).map(|r| (0..dim).fold(C64::ZERO, |acc, c| acc + m[r * dim + c] * v[c])).collect()
    }

    fn mat_mul(a: &[C64], b: &[C64], dim: usize) -> Vec<C64> {
        let mut out = vec![C64::ZERO; dim * dim];
        for i in 0..dim {
            for k in 0..dim {
                for j in 0..dim {
                    out[i * dim + j] += a[i * dim + k] * b[k * dim + j];
                }
            }
        }
        out
    }

    fn dagger(m: &[C64], dim: usize) -> Vec<C64> {
        (0..dim * dim).map(|i| m[(i % dim) * dim + i / dim].conj()).collect()
    }

    fn close(a: &[C64], b: &[C64]) {
        assert_eq!(a.len(), b.len());
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            assert!(x.approx_eq(*y, 1e-12), "entry {}: {:?} != {:?}", i, x, y);
        }
    }

    fn sample_prims() -> Vec<Prim> {
        let h = std::f64::consts::FRAC_1_SQRT_2;
        let hm = vec![C64(h, 0.0), C64(h, 0.0), C64(h, 0.0), C64(-h, 0.0)];
        let two_q: Vec<C64> = state(16, 3);
        vec![
            Prim::Mat { targets: vec![2], controls: vec![], m: hm.clone() },
            Prim::Mat { targets: vec![0], controls: vec![3, 1], m: hm },
            Prim::Mat { targets: vec![3, 1], controls: vec![], m: two_q.clone() },
            Prim::Mat { targets: vec![1, 3], controls: vec![0], m: two_q },
            Prim::Diag { targets: vec![2, 0], controls: vec![], d: state(4, 5) },
            Prim::Phases {
                targets: vec![1, 2, 3],
                controls: vec![0],
                entries: vec![(5, C64::I), (0, C64(-1.0, 0.0))],
            },
            Prim::Perm {
                targets: vec![3, 2, 0],
                controls: vec![],
                table: vec![3, 7, 0, 1, 6, 2, 5, 4],
            },
            Prim::Reflect { targets: vec![0, 1, 2, 3], controls: vec![] },
            Prim::Reflect { targets: vec![1, 3], controls: vec![2] },
            Prim::Fourier { targets: vec![0, 1, 2, 3], controls: vec![], inverse: false },
            Prim::Fourier { targets: vec![3, 0, 2], controls: vec![1], inverse: true },
        ]
    }

    #[test]
    fn pure_states_match_the_full_matrix() {
        let n = 4;
        for (i, prim) in sample_prims().into_iter().enumerate() {
            let psi = state(16, i as u64);
            let mut out = psi.clone();
            apply_pure(&mut out, n, &prim).unwrap();
            close(&out, &mat_vec(&full_matrix(&prim, n), &psi));
        }
    }

    #[test]
    fn mixed_states_are_conjugated_by_the_full_matrix() {
        let (n, dim) = (4, 16);
        for (i, prim) in sample_prims().into_iter().enumerate() {
            // 0.7 |a><a| + 0.3 |b><b|
            let (a, b) = (state(dim, 100 + i as u64), state(dim, 200 + i as u64));
            let rho: Vec<C64> = (0..dim * dim)
                .map(|x| {
                    (a[x / dim] * a[x % dim].conj()).scale(0.7)
                        + (b[x / dim] * b[x % dim].conj()).scale(0.3)
                })
                .collect();
            let mut out = rho.clone();
            apply_mixed(&mut out, n, &prim).unwrap();
            let u = full_matrix(&prim, n);
            close(&out, &mat_mul(&mat_mul(&u, &rho, dim), &dagger(&u, dim), dim));
        }
    }

    #[test]
    fn channels_are_sums_over_kraus_operators() {
        let (n, dim) = (3, 8);
        let p: f64 = 0.3;
        // Amplitude damping on qubit 1, and a 2-qubit channel on (2, 0).
        let k0 = vec![C64::ONE, C64::ZERO, C64::ZERO, C64((1.0 - p).sqrt(), 0.0)];
        let k1 = vec![C64::ZERO, C64(p.sqrt(), 0.0), C64::ZERO, C64::ZERO];
        let u = state(16, 9);
        let two = vec![
            u.iter().map(|z| z.scale(0.6f64.sqrt())).collect(),
            (0..16)
                .map(|i| if i % 5 == 0 { C64(0.4f64.sqrt(), 0.0) } else { C64::ZERO })
                .collect::<Vec<_>>(),
        ];
        for (targets, kraus) in [(vec![1u8], vec![k0, k1]), (vec![2, 0], two)] {
            let a = state(dim, 7);
            let rho: Vec<C64> = (0..dim * dim).map(|x| a[x / dim] * a[x % dim].conj()).collect();
            let mut out = rho.clone();
            let channel = Prim::Channel { targets: targets.clone(), kraus: kraus.clone() };
            apply_mixed(&mut out, n, &channel).unwrap();
            let mut want = vec![C64::ZERO; dim * dim];
            for k in kraus {
                let full =
                    full_matrix(&Prim::Mat { targets: targets.clone(), controls: vec![], m: k }, n);
                let term = mat_mul(&mat_mul(&full, &rho, dim), &dagger(&full, dim), dim);
                want.iter_mut().zip(term).for_each(|(w, t)| *w += t);
            }
            close(&out, &want);
        }
        let mut psi = state(dim, 1);
        let channel = Prim::Channel { targets: vec![0], kraus: vec![vec![C64::ONE; 4]] };
        assert!(apply_pure(&mut psi, n, &channel).is_err());
    }

    #[test]
    fn parallel_and_sequential_results_are_identical() {
        let n = 13;
        for prim in sample_prims() {
            let psi = state(1 << n, 42);
            let (mut seq, mut par) = (psi.clone(), psi);
            let layout = Layout::new(n as u32, 0, &prim);
            apply_bits(&mut seq, &layout, &prim, false);
            apply_bits(&mut par, &layout, &prim, true);
            assert!(
                seq.iter()
                    .zip(&par)
                    .all(|(a, b)| a.0.to_bits() == b.0.to_bits() && a.1.to_bits() == b.1.to_bits())
            );
        }
    }

    #[test]
    fn wrong_lengths_are_refused() {
        let prim = Prim::Reflect { targets: vec![0], controls: vec![] };
        assert!(apply_pure(&mut [C64::ONE; 3], 2, &prim).is_err());
        assert!(apply_mixed(&mut [C64::ONE; 4], 2, &prim).is_err());
    }
}
