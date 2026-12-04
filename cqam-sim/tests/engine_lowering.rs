//! Kernels lowered to engine primitives give the simulator's results.

use cqam_core::complex::C64;
use cqam_core::kernel_spec::{ControlledUSpec, KernelSpec};
use cqam_engine::{cpu, lower::lower};
use cqam_sim::density_matrix::DensityMatrix;
use cqam_sim::kernel::from_spec;
use cqam_sim::statevector::Statevector;

/// Deterministic pseudo-random normalised amplitudes.
fn state(dim: usize, seed: u64) -> Vec<C64> {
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

fn unit_diagonal(dim: usize, seed: u64) -> Vec<C64> {
    state(dim, seed).into_iter().map(|z| z.scale(1.0 / z.norm())).collect()
}

fn cu(sub: KernelSpec, control: u8, target_qubits: u8, power: u32) -> KernelSpec {
    KernelSpec::ControlledU(ControlledUSpec { control, target_qubits, power, sub: Box::new(sub) })
}

/// Specs on a 4-qubit register, sub-kernels sized for their targets.
fn specs() -> Vec<KernelSpec> {
    let mut specs = vec![
        KernelSpec::Entangle,
        KernelSpec::Fourier,
        KernelSpec::FourierInv,
        KernelSpec::Diffuse,
        KernelSpec::GroverIter { targets: vec![5] },
        KernelSpec::GroverIter { targets: vec![2, 9, 2, 14] },
        KernelSpec::Rotate { theta: 0.37 },
        KernelSpec::PhaseShift { amplitude: C64(0.3, -0.4) },
        KernelSpec::DiagonalUnitary { diagonal: unit_diagonal(16, 1) },
        KernelSpec::Permutation {
            table: vec![3, 0, 7, 1, 2, 15, 4, 5, 6, 8, 9, 10, 11, 14, 12, 13],
        },
    ];
    // Controlled: three targets (all others) or two, various controls and powers.
    let subs3 = |power: u32| {
        vec![
            KernelSpec::Entangle,
            KernelSpec::Fourier,
            KernelSpec::FourierInv,
            KernelSpec::Diffuse,
            KernelSpec::GroverIter { targets: vec![6] },
            KernelSpec::Rotate { theta: 0.9 },
            KernelSpec::PhaseShift { amplitude: C64(0.0, 0.7) },
            KernelSpec::DiagonalUnitary { diagonal: unit_diagonal(8, 2 + power as u64) },
            KernelSpec::Permutation { table: vec![2, 5, 0, 7, 1, 3, 6, 4] },
        ]
    };
    for power in [0, 1, 2, 3, 5] {
        for (i, sub) in subs3(power).into_iter().enumerate() {
            specs.push(cu(sub, (i % 4) as u8, 0, power));
        }
        specs.push(cu(KernelSpec::GroverIter { targets: vec![1, 2] }, 1, 2, power));
        specs.push(cu(KernelSpec::Fourier, 3, 2, power));
    }
    specs
}

fn close(a: &[C64], b: &[C64], what: &str) {
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(x.approx_eq(*y, 1e-10), "{}: entry {}: {:?} != {:?}", what, i, x, y);
    }
}

#[test]
fn lowered_kernels_match_the_simulator_on_pure_states() {
    for (i, spec) in specs().iter().enumerate() {
        let psi = state(16, i as u64);
        let want = from_spec(spec)
            .unwrap()
            .apply_sv(&Statevector::from_amplitudes(psi.clone()).unwrap())
            .unwrap();
        let mut got = psi;
        for prim in lower(spec, 4).unwrap() {
            cpu::apply_pure(&mut got, 4, &prim).unwrap();
        }
        close(&got, want.amplitudes(), &format!("{:?}", spec));
    }
}

#[test]
fn lowered_kernels_match_the_simulator_on_mixed_states() {
    let dim = 16;
    for (i, spec) in specs().iter().enumerate() {
        let (a, b) = (state(dim, 100 + i as u64), state(dim, 200 + i as u64));
        let rho = DensityMatrix::from_mixture(&[(0.6, &a), (0.4, &b)]).unwrap();
        let want = from_spec(spec).unwrap().apply(&rho).unwrap();
        let mut got: Vec<C64> = (0..dim * dim).map(|x| rho.get(x / dim, x % dim)).collect();
        for prim in lower(spec, 4).unwrap() {
            cpu::apply_mixed(&mut got, 4, &prim).unwrap();
        }
        let want: Vec<C64> = (0..dim * dim).map(|x| want.get(x / dim, x % dim)).collect();
        close(&got, &want, &format!("{:?}", spec));
    }
}
