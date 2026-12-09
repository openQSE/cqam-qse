//! The kernel circuits do what the simulator's kernels do: for registers of
//! 1 to 5 qubits and several input states, applying a circuit's gates gives
//! the kernel's output up to a global phase. So do the preparation circuits
//! of `qprep`, from any state.

use std::f64::consts::{FRAC_1_SQRT_2, PI};

use cqam_codegen::qasm::{Gate, fourier_range_circuit, kernel_circuit, prep_circuit, takes_angle};
use cqam_core::complex::C64;
use cqam_core::instruction::{DistId, KernelId};
use cqam_core::kernel_spec::KernelSpec;
use cqam_core::quantum_backend::KernelParams;
use cqam_sim::kernel::from_spec;
use cqam_sim::statevector::Statevector;

const ONE: C64 = C64(1.0, 0.0);
const ZERO: C64 = C64(0.0, 0.0);

/// A normalized state of `qubits` qubits, every amplitude drawn from `seed`.
fn state(qubits: u8, seed: u64) -> Statevector {
    let mut x = seed;
    let mut next = || {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (x >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    let amplitudes: Vec<C64> = (0..1usize << qubits).map(|_| C64(next(), next())).collect();
    let norm = amplitudes.iter().map(|a| a.norm_sq()).sum::<f64>().sqrt();
    Statevector::from_amplitudes(amplitudes.into_iter().map(|a| a * (1.0 / norm)).collect())
        .unwrap()
}

/// Apply `gate` to `sv`; `angle` is the kernel's angle.
fn apply(gate: &Gate, angle: f64, sv: &mut Statevector) {
    let n = sv.num_qubits();
    let two = |entries: [(usize, usize, C64); 4]| {
        let mut m = [ZERO; 16];
        for (row, col, value) in entries {
            m[row * 4 + col] = value;
        }
        m
    };
    match *gate {
        Gate::Reset => *sv = Statevector::new_zero_state(n),
        Gate::H(q) => {
            let h = C64(FRAC_1_SQRT_2, 0.0);
            sv.apply_single_qubit_gate(q, &[h, h, h, C64(-FRAC_1_SQRT_2, 0.0)]);
        }
        Gate::X(q) => sv.apply_single_qubit_gate(q, &[ZERO, ONE, ONE, ZERO]),
        Gate::Cx { control, target } => sv.apply_two_qubit_gate(
            control,
            target,
            &two([(0, 0, ONE), (1, 1, ONE), (2, 3, ONE), (3, 2, ONE)]),
        ),
        Gate::Cp { power, inverse, control, target } => {
            let phase = PI / f64::from(1u32 << power) * if inverse { -1.0 } else { 1.0 };
            sv.apply_two_qubit_gate(
                control,
                target,
                &two([(0, 0, ONE), (1, 1, ONE), (2, 2, ONE), (3, 3, C64::exp_i(phase))]),
            );
        }
        Gate::Swap(a, b) => sv.apply_two_qubit_gate(
            a,
            b,
            &two([(0, 0, ONE), (1, 2, ONE), (2, 1, ONE), (3, 3, ONE)]),
        ),
        Gate::Mcz(count) => {
            let mask: usize = (0..count).map(|q| 1usize << (n - 1 - q)).sum();
            for (k, a) in sv.amplitudes_mut().iter_mut().enumerate() {
                if k & mask == mask {
                    *a *= -1.0;
                }
            }
        }
        Gate::P { scale, qubit } => {
            sv.apply_single_qubit_gate(qubit, &[ONE, ZERO, ZERO, C64::exp_i(angle * scale)])
        }
    }
}

/// Whether `actual` is `expected` times a phase.
fn equal_up_to_phase(actual: &[C64], expected: &[C64]) -> bool {
    let (k, _) = expected
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.norm_sq().total_cmp(&b.norm_sq()))
        .unwrap();
    let ratio = actual[k] * expected[k].conj() * (1.0 / expected[k].norm_sq());
    (ratio.norm() - 1.0).abs() < 1e-9
        && actual.iter().zip(expected).all(|(a, e)| (*a - ratio * *e).norm() < 1e-9)
}

#[test]
fn kernel_circuits_match_the_simulator() {
    let mut with_circuit = Vec::new();
    for id in 0..=10u8 {
        let kernel = KernelId::try_from(id).unwrap();
        // rotate takes theta; phase_shift the modulus of a complex amplitude.
        let (params, angle) = match kernel {
            KernelId::Rotate => (KernelParams::Float { param0: -1.3, param1: 0.0 }, -1.3),
            KernelId::PhaseShift => {
                (KernelParams::Complex { param0: C64(0.3, -0.4), param1: ZERO }, 0.5)
            }
            _ => (KernelParams::Int { param0: 0, param1: 0, param2: None, cmem_data: vec![] }, 0.0),
        };
        assert_eq!(takes_angle(kernel), angle != 0.0, "{}", kernel.name());
        for qubits in 1..=5u8 {
            let Ok(gates) = kernel_circuit(kernel, qubits) else {
                continue;
            };
            with_circuit.push((kernel, qubits));
            let spec = KernelSpec::decode(kernel, &params, qubits).unwrap();
            let simulated = from_spec(&spec).unwrap();
            for seed in 1..=4 {
                let input = state(qubits, seed * 7919 + u64::from(id));
                let mut circuit = input.clone();
                for gate in &gates {
                    apply(gate, angle, &mut circuit);
                }
                let expected = simulated.apply_sv(&input).unwrap();
                assert!(
                    equal_up_to_phase(circuit.amplitudes(), expected.amplitudes()),
                    "{} on {} qubits, seed {}: {:?}",
                    kernel.name(),
                    qubits,
                    seed,
                    gates
                );
            }
        }
    }
    // Every kernel but those that need memory or run-time values has a
    // circuit on every size the simulator allows; entangle needs 2 qubits.
    let names: Vec<&str> = KernelId::try_from(0u8)
        .into_iter()
        .chain((1..=10u8).map(|id| KernelId::try_from(id).unwrap()))
        .filter(|&k| with_circuit.iter().filter(|(kernel, _)| *kernel == k).count() >= 4)
        .map(KernelId::name)
        .collect();
    assert_eq!(
        names,
        ["init", "entangle", "fourier", "diffuse", "rotate", "phase_shift", "fourier_inv"]
    );
    assert!(!with_circuit.contains(&(KernelId::Entangle, 1)));
}

/// For every range of qubits, the gates of the guarded Fourier circuit whose
/// guard holds are the simulator's transform on that range.
#[test]
fn fourier_range_circuits_match_the_simulator() {
    let mut ranges = 0;
    for qubits in 1..=5u8 {
        for kernel in [KernelId::Fourier, KernelId::FourierInv] {
            let guarded = fourier_range_circuit(qubits, kernel == KernelId::FourierInv);
            for first in 0..qubits {
                for count in 0..=qubits - first {
                    let last = if count == 0 { qubits } else { first + count };
                    let params = KernelParams::Int {
                        param0: i64::from(first),
                        param1: i64::from(count),
                        param2: None,
                        cmem_data: vec![],
                    };
                    let spec = KernelSpec::decode(kernel, &params, qubits).unwrap();
                    let simulated = from_spec(&spec).unwrap();
                    for seed in 1..=2 {
                        let input = state(qubits, seed * 31 + u64::from(first));
                        let mut circuit = input.clone();
                        for (_, gate) in guarded.iter().filter(|(g, _)| g.holds(first, last)) {
                            apply(gate, 0.0, &mut circuit);
                        }
                        let expected = simulated.apply_sv(&input).unwrap();
                        assert!(
                            equal_up_to_phase(circuit.amplitudes(), expected.amplitudes()),
                            "{} on qubits {}..{} of {}",
                            kernel.name(),
                            first,
                            last,
                            qubits
                        );
                    }
                    ranges += 1;
                }
            }
        }
    }
    // (n + 1) n / 2 ranges with count > 0, and n with count 0, per kernel.
    assert_eq!(ranges, 2 * (1..=5).map(|n| n * (n + 1) / 2 + n).sum::<usize>());
}

#[test]
fn prep_circuits_match_the_simulator() {
    let mut prepared = Vec::new();
    for dist in [DistId::Zero, DistId::Uniform, DistId::Bell, DistId::Ghz] {
        for qubits in 1..=5u8 {
            let expected = match dist {
                DistId::Zero => Statevector::new_zero_state(qubits),
                DistId::Uniform => Statevector::new_uniform(qubits),
                DistId::Bell => match Statevector::new_bell(qubits) {
                    Ok(state) => state,
                    Err(_) => {
                        assert!(prep_circuit(dist, qubits).is_err(), "bell on {qubits} qubits");
                        continue;
                    }
                },
                DistId::Ghz => match Statevector::new_ghz(qubits) {
                    Ok(state) => state,
                    Err(_) => {
                        assert!(prep_circuit(dist, qubits).is_err(), "ghz on {qubits} qubits");
                        continue;
                    }
                },
            };
            let gates = prep_circuit(dist, qubits).unwrap();
            for seed in 1..=3 {
                let mut circuit = state(qubits, seed);
                for gate in &gates {
                    apply(gate, 0.0, &mut circuit);
                }
                assert!(
                    equal_up_to_phase(circuit.amplitudes(), expected.amplitudes()),
                    "{} on {} qubits: {:?}",
                    dist.name(),
                    qubits,
                    gates
                );
            }
            prepared.push((dist, qubits));
        }
    }
    assert_eq!(prepared.len(), 5 + 5 + 4 + 4);
}

/// `let q2_1 = q0 ++ q1;` puts q0's qubits first: qubit i of the alias is
/// qubit i of q0 for i < n0, and qubit i - n0 of q1 after. The VM's
/// tensor product orders its qubits the same way, so a gate on qubit i of
/// the alias is a gate on qubit i of the product: X on each qubit of
/// either source, then the product, is X on that qubit of the product.
#[test]
fn a_products_qubits_are_its_first_sources_first() {
    for (n0, n1) in [(1u8, 1u8), (1, 2), (2, 1), (2, 3), (3, 2)] {
        let (a, b) = (state(n0, u64::from(n0)), state(n1, 7 + u64::from(n1)));
        for qubit in 0..n0 + n1 {
            let (mut a1, mut b1) = (a.clone(), b.clone());
            if qubit < n0 {
                apply(&Gate::X(qubit), 0.0, &mut a1);
            } else {
                apply(&Gate::X(qubit - n0), 0.0, &mut b1);
            }
            let mut product = a.tensor_product(&b).unwrap();
            apply(&Gate::X(qubit), 0.0, &mut product);
            let expected = a1.tensor_product(&b1).unwrap();
            assert!(
                equal_up_to_phase(product.amplitudes(), expected.amplitudes()),
                "{n0} + {n1} qubits, X on qubit {qubit}"
            );
        }
    }
}
