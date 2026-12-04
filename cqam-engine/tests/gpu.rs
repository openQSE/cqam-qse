//! The wgpu kernels against the CPU reference, on random states: every
//! primitive, pure and mixed, with targets out of order and with controls;
//! the reductions; and the structural operations. Each runs in f32, in df64
//! and, where the adapter has it, in native f64, with tolerances scaled to
//! the precision. Skipped without a GPU adapter.

#![cfg(feature = "gpu")]

use cqam_core::complex::C64;
use cqam_engine::cpu;
use cqam_engine::gpu::{Gpu, Layout, PROBABILITY_BLOCK, Precision};
use cqam_engine::prim::Prim;
use std::sync::OnceLock;

/// The devices under test, each with a factor for the f32 tolerances: f32;
/// df64, about 1e-7 of f32's error; native f64 where the adapter has it.
fn gpus() -> &'static [(Gpu, f64)] {
    static GPUS: OnceLock<Vec<(Gpu, f64)>> = OnceLock::new();
    GPUS.get_or_init(|| {
        let mut out = vec![];
        for (precision, scale) in
            [(Precision::F32, 1.0), (Precision::Df64, 1e-7), (Precision::F64, 1e-7)]
        {
            match Gpu::with_precision(precision) {
                Ok(gpu) => out.push((gpu, scale)),
                Err(e) => eprintln!("skipped {:?}: {}", precision, e),
            }
        }
        out
    })
}

/// Run `test` on each device with its tolerance factor.
fn on_each(test: impl Fn(&Gpu, f64)) {
    for (gpu, s) in gpus() {
        test(gpu, *s);
    }
}

/// A small deterministic generator (xorshift64*).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn uniform(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn complex(&mut self) -> C64 {
        C64(self.uniform() * 2.0 - 1.0, self.uniform() * 2.0 - 1.0)
    }

    fn complexes(&mut self, n: usize) -> Vec<C64> {
        (0..n).map(|_| self.complex()).collect()
    }

    fn state(&mut self, num_qubits: u8) -> Vec<C64> {
        let v = self.complexes(1 << num_qubits);
        let norm = v.iter().map(|z| z.norm_sq()).sum::<f64>().sqrt();
        v.iter().map(|z| z.scale(1.0 / norm)).collect()
    }

    /// A density matrix: a mixture of three random pure states.
    fn density(&mut self, num_qubits: u8) -> Vec<C64> {
        let d = 1usize << num_qubits;
        let mut rho = vec![C64::ZERO; d * d];
        for w in [0.5, 0.3, 0.2] {
            let psi = self.state(num_qubits);
            for r in 0..d {
                for c in 0..d {
                    rho[r * d + c] += (psi[r] * psi[c].conj()).scale(w);
                }
            }
        }
        rho
    }

    fn permutation(&mut self, n: usize) -> Vec<u64> {
        let mut t: Vec<u64> = (0..n as u64).collect();
        for i in (1..n).rev() {
            t.swap(i, (self.next() % (i as u64 + 1)) as usize);
        }
        t
    }
}

fn assert_close(gpu: &[C64], cpu: &[C64], tol: f64, what: &str) {
    assert_eq!(gpu.len(), cpu.len());
    for (i, (g, c)) in gpu.iter().zip(cpu).enumerate() {
        let err = ((g.0 - c.0).powi(2) + (g.1 - c.1).powi(2)).sqrt();
        assert!(err < tol, "{}: entry {}: gpu {:?} cpu {:?}", what, i, g, c);
    }
}

/// Apply `prims` to `state` on both, and compare (`s` scales the tolerance).
fn check(
    gpu: &Gpu,
    s: f64,
    state: &[C64],
    num_qubits: u8,
    mixed: bool,
    prims: &[Prim],
    what: &str,
) {
    let mut expected = state.to_vec();
    for prim in prims {
        if mixed {
            cpu::apply_mixed(&mut expected, num_qubits, prim).unwrap();
        } else {
            cpu::apply_pure(&mut expected, num_qubits, prim).unwrap();
        }
    }
    let mut v = gpu.upload(state).unwrap();
    gpu.apply(&mut v, Layout { num_qubits, mixed }, prims);
    let got = gpu.download(&v, 0..state.len()).unwrap();
    assert_close(&got, &expected, 2e-5 * s, what);
}

/// Unitary primitives of every kind on `n` qubits.
fn unitaries(rng: &mut Rng, n: u8) -> Vec<(String, Prim)> {
    let mut out = vec![];
    let target_sets: Vec<(Vec<u8>, Vec<u8>)> = vec![
        (vec![0], vec![]),
        (vec![n - 1], vec![0]),
        (vec![1, 0], vec![]),
        (vec![n - 1, 1], vec![2]),
        (vec![2, 0, n - 1], vec![1]),
        ((0..n).rev().collect(), vec![]),
    ];
    for (targets, controls) in target_sets {
        let d = 1usize << targets.len();
        let tag = format!("{:?}|{:?}", targets, controls);
        if targets.len() <= 5 {
            let m = rng.complexes(d * d);
            out.push((
                format!("mat {}", tag),
                Prim::Mat { targets: targets.clone(), controls: controls.clone(), m },
            ));
        }
        out.push((
            format!("diag {}", tag),
            Prim::Diag {
                targets: targets.clone(),
                controls: controls.clone(),
                d: rng.complexes(d),
            },
        ));
        let entries = (0..d.min(6))
            .map(|_| (rng.next() % d as u64, rng.complex()))
            .chain([(0, C64(0.0, 1.0)), (0, C64(0.6, 0.8))])
            .collect();
        out.push((
            format!("phases {}", tag),
            Prim::Phases { targets: targets.clone(), controls: controls.clone(), entries },
        ));
        out.push((
            format!("perm {}", tag),
            Prim::Perm {
                targets: targets.clone(),
                controls: controls.clone(),
                table: rng.permutation(d),
            },
        ));
        out.push((
            format!("reflect {}", tag),
            Prim::Reflect { targets: targets.clone(), controls: controls.clone() },
        ));
        for inverse in [false, true] {
            out.push((
                format!("fourier {} {}", inverse, tag),
                Prim::Fourier { targets: targets.clone(), controls: controls.clone(), inverse },
            ));
        }
    }
    out
}

#[test]
fn unitaries_on_pure_states_match_the_cpu() {
    on_each(|gpu, s| {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        let n = 6;
        for (what, prim) in unitaries(&mut rng, n) {
            let state = rng.state(n);
            check(gpu, s, &state, n, false, &[prim], &what);
        }
    });
}

#[test]
fn unitaries_on_density_matrices_match_the_cpu() {
    on_each(|gpu, s| {
        let mut rng = Rng(7);
        let n = 4;
        for (what, prim) in unitaries(&mut rng, n) {
            let rho = rng.density(n);
            check(gpu, s, &rho, n, true, &[prim], &what);
        }
    });
}

#[test]
fn channels_match_the_cpu() {
    on_each(|gpu, s| {
        let mut rng = Rng(11);
        let n = 4;
        for targets in [vec![0], vec![3], vec![2, 0], vec![1, 3], vec![0, 1, 3]] {
            let d = 1usize << targets.len();
            let kraus = (0..3).map(|_| rng.complexes(d * d)).collect();
            let rho = rng.density(n);
            let what = format!("channel {:?}", targets);
            check(gpu, s, &rho, n, true, &[Prim::Channel { targets, kraus }], &what);
        }
    });
}

#[test]
fn a_sequence_runs_in_one_submission() {
    on_each(|gpu, s| {
        let mut rng = Rng(3);
        let n = 5;
        let prims: Vec<Prim> = unitaries(&mut rng, n).into_iter().map(|(_, p)| p).collect();
        let state = rng.state(n);
        check(gpu, s, &state, n, false, &prims, "sequence");
    });
}

/// 2^20 amplitudes: a 2-D grid of workgroups and three levels of block sums.
#[test]
fn large_registers_match_the_cpu() {
    on_each(|gpu, s| {
        let mut rng = Rng(5);
        let n = 20;
        let state = rng.state(n);
        let prims = [
            Prim::Mat { targets: vec![0], controls: vec![], m: rng.complexes(4) },
            Prim::Reflect { targets: (0..n).collect(), controls: vec![] },
            Prim::Fourier { targets: (0..n).collect(), controls: vec![], inverse: false },
        ];
        check(gpu, s, &state, n, false, &prims, "large");
    });
}

#[test]
fn reductions_match_the_host() {
    on_each(|gpu, s| {
        let mut rng = Rng(13);
        let n = 7;
        let psi = rng.complexes(1 << n);
        let v = gpu.upload(&psi).unwrap();
        for (mask, value) in [(0, 0), (1 << 3, 0), (1 << 3, 1 << 3), (0b101, 0b100)] {
            let host: f64 = psi
                .iter()
                .enumerate()
                .filter(|&(i, _)| i as u64 & mask == value)
                .map(|(_, z)| z.norm_sq())
                .sum();
            let got = gpu.norm_sq_sum(&v, mask, value).unwrap();
            assert!((got - host).abs() < 1e-4 * s * host.max(1.0), "{} vs {}", got, host);
        }

        let m = 4;
        let rho = rng.density(m);
        let r = gpu.upload(&rho).unwrap();
        let d = 1usize << m;
        for (mask, value) in [(0, 0), (1 << 2, 0), (1 << 2, 1 << 2)] {
            let host: f64 =
                (0..d).filter(|&i| i as u64 & mask == value).map(|i| rho[i * d + i].0).sum();
            let got = gpu.diag_sum(&r, m, mask, value).unwrap();
            assert!((got - host).abs() < 1e-5 * s, "{} vs {}", got, host);
        }
        let diag = gpu.diagonal(&r, m, 3..9).unwrap();
        let host: Vec<C64> = (3..9).map(|i| rho[i * d + i]).collect();
        assert_close(&diag, &host, 1e-6 * s, "diagonal");

        // |K psi|^2 for K on qubits (1, 4) of a 7-qubit state.
        let k = rng.complexes(16);
        let mut kpsi = psi.clone();
        cpu::apply_pure(
            &mut kpsi,
            n,
            &Prim::Mat { targets: vec![1, 4], controls: vec![], m: k.clone() },
        )
        .unwrap();
        let host: f64 = kpsi.iter().map(|z| z.norm_sq()).sum();
        let mut g = vec![C64::ZERO; 16];
        for r in 0..4 {
            for c in 0..4 {
                g[r * 4 + c] =
                    (0..4).fold(C64::ZERO, |acc, j| acc + k[j * 4 + r].conj() * k[j * 4 + c]);
            }
        }
        let got = gpu.quad_form(&v, &[n as u32 - 2, n as u32 - 5], &g).unwrap();
        assert!((got - host).abs() < 1e-4 * s * host, "{} vs {}", got, host);
    });
}

#[test]
fn probability_blocks_sum_consecutive_basis_states() {
    on_each(|gpu, s| {
        let mut rng = Rng(17);
        // Four blocks of a pure state's probabilities, then one
        // partial block of a density matrix's diagonal.
        let n = 14;
        let psi = rng.state(n);
        let v = gpu.upload(&psi).unwrap();
        let blocks = gpu.probability_blocks(&v, n, false).unwrap();
        assert_eq!(blocks.len(), (1 << n) / PROBABILITY_BLOCK);
        for (b, &sum) in blocks.iter().enumerate() {
            let host: f64 = psi[b * PROBABILITY_BLOCK..(b + 1) * PROBABILITY_BLOCK]
                .iter()
                .map(|z| z.norm_sq())
                .sum();
            assert!((sum - host).abs() < 1e-6 * s, "block {}: {} vs {}", b, sum, host);
        }
        let m = 5;
        let rho = rng.density(m);
        let r = gpu.upload(&rho).unwrap();
        let d = 1usize << m;
        let host: f64 = (0..d).map(|i| rho[i * d + i].0).sum();
        let blocks = gpu.probability_blocks(&r, m, true).unwrap();
        assert_eq!(blocks.len(), 1);
        assert!((blocks[0] - host).abs() < 1e-6 * s, "{} vs {}", blocks[0], host);
    });
}

/// Mean and variance (sum of k P(k), sum of (k - m)^2 P(k)) of probabilities.
fn moments(probs: &[f64]) -> (f64, f64) {
    let mean: f64 = probs.iter().enumerate().map(|(k, p)| k as f64 * p).sum();
    let var = probs.iter().enumerate().map(|(k, p)| (k as f64 - mean).powi(2) * p).sum();
    (mean, var)
}

#[test]
fn index_moments_and_argmax_match_the_host() {
    on_each(|gpu, s| {
        let mut rng = Rng(19);
        // Four blocks of a random pure state.
        let n = 14;
        let mut psi = rng.state(n);
        // Two equal largest probabilities in different blocks: the higher wins.
        psi[5] = C64(0.3, 0.0);
        psi[9000] = C64(0.3, 0.0);
        let v = gpu.upload(&psi).unwrap();
        let probs: Vec<f64> = psi.iter().map(|z| z.norm_sq()).collect();
        let (mean, var) = moments(&probs);
        let m = gpu.index_moment(&v, n, false, 0.0, 1).unwrap();
        assert!((m - mean).abs() < 1e-5 * s * mean, "{} vs {}", m, mean);
        let w = gpu.index_moment(&v, n, false, mean, 2).unwrap();
        assert!((w - var).abs() < 1e-5 * s * var, "{} vs {}", w, var);
        assert_eq!(gpu.argmax(&v, n, false).unwrap(), 9000);

        // A narrow distribution at indices f32 cannot shift by exactly: mean
        // 4194300.3 rounds to 4194300.5 in f32, which would give 0.25.
        let n = 22;
        let mut psi = vec![C64::ZERO; 1 << n];
        psi[4_194_300] = C64(0.7f64.sqrt(), 0.0);
        psi[4_194_301] = C64(0.3f64.sqrt(), 0.0);
        let v = gpu.upload(&psi).unwrap();
        let m = gpu.index_moment(&v, n, false, 0.0, 1).unwrap();
        assert!((m - 4_194_300.3).abs() < 1.0 * s, "{}", m);
        let w = gpu.index_moment(&v, n, false, 4_194_300.3, 2).unwrap();
        assert!((w - 0.21).abs() < 1e-3 * s, "{}", w);
        assert_eq!(gpu.argmax(&v, n, false).unwrap(), 4_194_300);

        // The diagonal of a density matrix.
        let m = 5;
        let rho = rng.density(m);
        let r = gpu.upload(&rho).unwrap();
        let d = 1usize << m;
        let probs: Vec<f64> = (0..d).map(|i| rho[i * d + i].0).collect();
        let (mean, var) = moments(&probs);
        let got = gpu.index_moment(&r, m, true, 0.0, 1).unwrap();
        assert!((got - mean).abs() < 1e-4 * s, "{} vs {}", got, mean);
        let got = gpu.index_moment(&r, m, true, mean, 2).unwrap();
        assert!((got - var).abs() < 1e-3 * s, "{} vs {}", got, var);
        let top = (0..d).max_by(|&a, &b| probs[a].total_cmp(&probs[b])).unwrap();
        assert_eq!(gpu.argmax(&r, m, true).unwrap(), top as u64);
    });
}

#[test]
fn structure_matches_the_host() {
    on_each(|gpu, s| {
        let mut rng = Rng(17);
        let (na, nb) = (3u8, 2u8);
        let a = rng.state(na);
        let b = rng.state(nb);
        let (mut va, vb) = (gpu.upload(&a).unwrap(), gpu.upload(&b).unwrap());

        // Pure tensor product.
        let ab: Vec<C64> = a.iter().flat_map(|&x| b.iter().map(move |&y| x * y)).collect();
        let got = gpu.tensor(&va, &vb, None).unwrap();
        assert_close(&gpu.download(&got, 0..ab.len()).unwrap(), &ab, 1e-6 * s, "tensor pure");

        // Promotion.
        let outer = |psi: &[C64]| -> Vec<C64> {
            psi.iter().flat_map(|&x| psi.iter().map(move |&y| x * y.conj())).collect()
        };
        let pa = gpu.promote(&va).unwrap();
        assert_close(&gpu.download(&pa, 0..64).unwrap(), &outer(&a), 1e-6 * s, "promote");

        // Mixed tensor product: rho_a (x) rho_b is |ab><ab|.
        let pb = gpu.promote(&vb).unwrap();
        let got = gpu.tensor(&pa, &pb, Some((na, nb))).unwrap();
        assert_close(&gpu.download(&got, 0..1024).unwrap(), &outer(&ab), 1e-6 * s, "tensor mixed");

        // Partial trace of |ab><ab| over b is |a><a|, from either form.
        let vab = gpu.upload(&ab).unwrap();
        let from_pure = gpu.partial_trace(&vab, na + nb, na, false).unwrap();
        assert_close(
            &gpu.download(&from_pure, 0..64).unwrap(),
            &outer(&a),
            1e-5 * s,
            "ptrace pure",
        );
        let from_mixed = gpu.partial_trace(&got, na + nb, na, true).unwrap();
        assert_close(
            &gpu.download(&from_mixed, 0..64).unwrap(),
            &outer(&a),
            1e-5 * s,
            "ptrace mixed",
        );

        // Collapse qubit 1 of a onto |1>, scaled.
        let mut expected = a.clone();
        for (i, z) in expected.iter_mut().enumerate() {
            *z = if i >> 1 & 1 == 1 { z.scale(2.0) } else { C64::ZERO };
        }
        gpu.collapse(&mut va, 1, None, 1, 2.0);
        assert_close(&gpu.download(&va, 0..8).unwrap(), &expected, 1e-6 * s, "collapse");
    });
}

#[test]
fn the_adapter_is_named() {
    on_each(|gpu, _| {
        eprintln!(
            "adapter: {} in {:?} (vectors up to 2^{})",
            gpu.name(),
            gpu.precision(),
            gpu.max_bits()
        );
        assert!(!gpu.name().is_empty());
    });
}
