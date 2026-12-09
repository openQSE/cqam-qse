//! Kernels lowered to engine primitives give the simulator's results.

use cqam_core::complex::C64;
use cqam_core::kernel_spec::{ControlledUSpec, KernelSpec};
use cqam_engine::{cpu, lower::lower};
use cqam_sim::density_matrix::DensityMatrix;
use cqam_sim::kernel::from_spec;
use cqam_sim::statevector::Statevector;

use crate::common::{state, unit_diagonal};

fn cu(sub: KernelSpec, control: u8, target_qubits: u8, power: u32) -> KernelSpec {
    KernelSpec::ControlledU(ControlledUSpec { control, target_qubits, power, sub: Box::new(sub) })
}

/// Specs on a 4-qubit register, sub-kernels sized for their targets.
fn specs() -> Vec<KernelSpec> {
    let mut specs = vec![
        KernelSpec::Entangle,
        KernelSpec::Fourier { first: 0, count: 4 },
        KernelSpec::FourierInv { first: 0, count: 4 },
        KernelSpec::Fourier { first: 1, count: 2 },
        KernelSpec::FourierInv { first: 2, count: 2 },
        KernelSpec::Fourier { first: 3, count: 1 },
        KernelSpec::Diffuse,
        KernelSpec::GroverIter { targets: vec![5] },
        KernelSpec::GroverIter { targets: vec![2, 9, 2, 14] },
        KernelSpec::Rotate { theta: 0.37 },
        KernelSpec::PhaseShift { amplitude: C64(0.3, -0.4) },
        KernelSpec::DiagonalUnitary { first: 0, diagonal: unit_diagonal(16, 1) },
        KernelSpec::Permutation {
            first: 0,
            table: vec![3, 0, 7, 1, 2, 15, 4, 5, 6, 8, 9, 10, 11, 14, 12, 13],
        },
        // Tables on a range of the qubits.
        KernelSpec::DiagonalUnitary { first: 1, diagonal: unit_diagonal(4, 3) },
        KernelSpec::DiagonalUnitary { first: 3, diagonal: unit_diagonal(2, 4) },
        KernelSpec::DiagonalUnitary { first: 0, diagonal: unit_diagonal(8, 5) },
        KernelSpec::Permutation { first: 1, table: vec![2, 0, 3, 1] },
        KernelSpec::Permutation { first: 2, table: vec![1, 3, 0, 2] },
        KernelSpec::Permutation { first: 0, table: vec![1, 0] },
    ];
    // Controlled: three targets (all others) or two, various controls and powers.
    let subs3 = |power: u32| {
        vec![
            KernelSpec::Entangle,
            KernelSpec::Fourier { first: 0, count: 3 },
            KernelSpec::FourierInv { first: 0, count: 3 },
            KernelSpec::Diffuse,
            KernelSpec::GroverIter { targets: vec![6] },
            KernelSpec::Rotate { theta: 0.9 },
            KernelSpec::PhaseShift { amplitude: C64(0.0, 0.7) },
            KernelSpec::DiagonalUnitary { first: 0, diagonal: unit_diagonal(8, 2 + power as u64) },
            KernelSpec::Permutation { first: 0, table: vec![2, 5, 0, 7, 1, 3, 6, 4] },
        ]
    };
    for power in [0, 1, 2, 3, 5] {
        for (i, sub) in subs3(power).into_iter().enumerate() {
            specs.push(cu(sub, (i % 4) as u8, 0, power));
        }
        specs.push(cu(KernelSpec::GroverIter { targets: vec![1, 2] }, 1, 2, power));
        specs.push(cu(KernelSpec::Fourier { first: 0, count: 2 }, 3, 2, power));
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

/// A permutation of 0..dim from `seed`.
fn permutation(dim: usize, seed: u64) -> Vec<usize> {
    let mut table: Vec<usize> = (0..dim).collect();
    let mut x = seed | 1;
    for i in (1..dim).rev() {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        table.swap(i, (x % (i as u64 + 1)) as usize);
    }
    table
}

/// Specs on an `n`-qubit register, every kind of kernel, controlled ones
/// on all other qubits.
fn specs_for(n: u8) -> Vec<KernelSpec> {
    let dim = 1usize << n;
    let sub_dim = dim / 2;
    let mut specs = vec![
        KernelSpec::Entangle,
        KernelSpec::Fourier { first: 0, count: n },
        KernelSpec::FourierInv { first: 0, count: n },
        KernelSpec::Fourier { first: n / 2, count: n - n / 2 },
        KernelSpec::FourierInv { first: 0, count: n / 2 },
        KernelSpec::Diffuse,
        KernelSpec::GroverIter { targets: vec![dim - 3] },
        KernelSpec::GroverIter { targets: vec![1, dim / 2, dim - 1] },
        KernelSpec::Rotate { theta: -0.71 },
        KernelSpec::PhaseShift { amplitude: C64(0.2, 0.5) },
        KernelSpec::DiagonalUnitary { first: 0, diagonal: unit_diagonal(dim, u64::from(n)) },
        KernelSpec::Permutation { first: 0, table: permutation(dim, u64::from(n)) },
        KernelSpec::DiagonalUnitary { first: 1, diagonal: unit_diagonal(dim / 4, 11) },
        KernelSpec::Permutation { first: n / 2, table: permutation(1 << (n - n / 2), 13) },
    ];
    // The reference ControlledU builds its sub-kernel's matrix column by
    // column: for Fourier that is O(dim^3), 14 s at 12 qubits.
    if n <= 8 {
        specs.push(cu(KernelSpec::Fourier { first: 0, count: n - 1 }, 0, 0, 1));
    }
    for (control, sub) in [
        (n - 1, KernelSpec::Diffuse),
        (n / 2, KernelSpec::DiagonalUnitary { first: 0, diagonal: unit_diagonal(sub_dim, 7) }),
        (1, KernelSpec::Permutation { first: 0, table: permutation(sub_dim, 9) }),
    ] {
        specs.push(cu(sub, control, 0, 1));
    }
    specs
}

/// At 12 qubits (4096 amplitudes) the engine's pure-state kernels and the
/// reference kernels both take their parallel paths; they agree.
#[test]
fn lowered_kernels_match_the_simulator_on_large_pure_states() {
    let n = 12;
    for (i, spec) in specs_for(n).iter().enumerate() {
        let psi = state(1 << n, 300 + i as u64);
        let want = from_spec(spec)
            .unwrap()
            .apply_sv(&Statevector::from_amplitudes(psi.clone()).unwrap())
            .unwrap();
        let mut got = psi;
        for prim in lower(spec, n).unwrap() {
            cpu::apply_pure(&mut got, n, &prim).unwrap();
        }
        close(&got, want.amplitudes(), &format!("{n} qubits: {:?}", kind(spec)));
    }
}

/// At 6 and 8 qubits (4096 and 65536 matrix entries) the engine's
/// mixed-state kernels take their parallel paths, and at 8 so do the
/// reference kernels; they agree.
#[test]
fn lowered_kernels_match_the_simulator_on_large_mixed_states() {
    for n in [6u8, 8] {
        let dim = 1usize << n;
        for (i, spec) in specs_for(n).iter().enumerate() {
            let (a, b) = (state(dim, 400 + i as u64), state(dim, 500 + i as u64));
            let rho = DensityMatrix::from_mixture(&[(0.7, &a), (0.3, &b)]).unwrap();
            let want = from_spec(spec).unwrap().apply(&rho).unwrap();
            let mut got: Vec<C64> = (0..dim * dim).map(|x| rho.get(x / dim, x % dim)).collect();
            for prim in lower(spec, n).unwrap() {
                cpu::apply_mixed(&mut got, n, &prim).unwrap();
            }
            let want: Vec<C64> = (0..dim * dim).map(|x| want.get(x / dim, x % dim)).collect();
            close(&got, &want, &format!("{n} qubits: {:?}", kind(spec)));
        }
    }
}

/// The engine's two representations agree: a kernel applied to |psi> and
/// to |psi><psi| gives |psi'> and |psi'><psi'|, at 7 qubits (mixed path
/// parallel, pure path serial).
#[test]
fn lowered_kernels_agree_on_pure_and_mixed_states() {
    let n = 7;
    let dim = 1usize << n;
    for (i, spec) in specs_for(n).iter().enumerate() {
        let mut psi = state(dim, 600 + i as u64);
        let mut rho: Vec<C64> =
            (0..dim * dim).map(|x| psi[x / dim] * psi[x % dim].conj()).collect();
        for prim in lower(spec, n).unwrap() {
            cpu::apply_pure(&mut psi, n, &prim).unwrap();
            cpu::apply_mixed(&mut rho, n, &prim).unwrap();
        }
        let outer: Vec<C64> = (0..dim * dim).map(|x| psi[x / dim] * psi[x % dim].conj()).collect();
        close(&rho, &outer, &format!("{n} qubits: {:?}", kind(spec)));
    }
}

/// A spec's kind, without its tables.
fn kind(spec: &KernelSpec) -> String {
    format!("{spec:?}").chars().take(40).collect()
}

/// The whole-register table a table on the `k` qubits from `first` of an
/// `n`-qubit register stands for: entry `s` is the table's entry for those
/// qubits' bits of `s`, qubit `first` the most significant.
fn bits_of(s: usize, first: u8, k: u8, n: u8) -> usize {
    s >> (n - first - k) & ((1 << k) - 1)
}

/// A diagonal or a permutation on a range is the whole-register one its
/// table expands to, on the engine and on the reference kernels.
#[test]
fn a_ranged_table_is_the_whole_table_it_expands_to() {
    let n = 5;
    let dim = 1usize << n;
    for (first, k) in [(0, 1), (0, 3), (1, 2), (2, 3), (4, 1), (1, 4)] {
        let sub = 1usize << k;
        let d = unit_diagonal(sub, u64::from(first) * 8 + u64::from(k));
        let full_d: Vec<C64> = (0..dim).map(|s| d[bits_of(s, first, k, n)]).collect();
        let t = permutation(sub, u64::from(first) * 8 + u64::from(k));
        let shift = n - first - k;
        let full_t: Vec<usize> = (0..dim)
            .map(|s| s & !((sub - 1) << shift) | t[bits_of(s, first, k, n)] << shift)
            .collect();
        for (ranged, whole) in [
            (
                KernelSpec::DiagonalUnitary { first, diagonal: d.clone() },
                KernelSpec::DiagonalUnitary { first: 0, diagonal: full_d },
            ),
            (
                KernelSpec::Permutation { first, table: t.clone() },
                KernelSpec::Permutation { first: 0, table: full_t },
            ),
        ] {
            let what = format!("{} qubits from {}: {}", k, first, kind(&ranged));
            let psi = state(dim, 700 + u64::from(first) * 8 + u64::from(k));
            let sv = Statevector::from_amplitudes(psi.clone()).unwrap();
            let want = from_spec(&whole).unwrap().apply_sv(&sv).unwrap();
            let reference = from_spec(&ranged).unwrap().apply_sv(&sv).unwrap();
            close(reference.amplitudes(), want.amplitudes(), &what);
            let mut got = psi;
            for prim in lower(&ranged, n).unwrap() {
                cpu::apply_pure(&mut got, n, &prim).unwrap();
            }
            close(&got, want.amplitudes(), &what);
        }
    }
}

/// A table that does not fit the register from its first qubit is refused
/// by the engine and the reference kernels alike.
#[test]
fn a_range_past_the_register_is_refused() {
    let sv = Statevector::from_amplitudes(state(16, 1)).unwrap();
    for spec in [
        KernelSpec::DiagonalUnitary { first: 3, diagonal: unit_diagonal(4, 1) },
        KernelSpec::DiagonalUnitary { first: 0, diagonal: unit_diagonal(32, 1) },
        KernelSpec::DiagonalUnitary { first: 0, diagonal: unit_diagonal(3, 1) },
        KernelSpec::Permutation { first: 4, table: vec![1, 0] },
        KernelSpec::Permutation { first: 1, table: (0..16).collect() },
    ] {
        assert!(lower(&spec, 4).is_err(), "{}", kind(&spec));
        let refused = from_spec(&spec).and_then(|kernel| kernel.apply_sv(&sv));
        assert!(refused.is_err(), "{}", kind(&spec));
    }
}
