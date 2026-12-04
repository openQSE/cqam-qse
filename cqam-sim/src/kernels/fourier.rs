//! Quantum Fourier Transform (QFT) kernel, and the circuit it shares with
//! its inverse ([`super::fourier_inv`]).
//!
//! The QFT is a Hadamard on each qubit j, followed by the phase
//! P(2 pi / 2^(m+1)) controlled by each later qubit j + m, and then swaps
//! that reverse the qubit order. Its inverse is the same circuit run
//! backwards with the angles negated. Both representations walk the
//! circuit: the density matrix with its gate methods, the statevector with
//! loops of its own over the amplitudes, in O(n^2 * 2^n) for a state of n
//! qubits.

use crate::complex::C64;
use crate::density_matrix::DensityMatrix;
use crate::kernel::Kernel;
use crate::par;
use crate::statevector::Statevector;
use cqam_core::circuit_ir::{Gate1q, Gate2q};
use cqam_core::error::CqamError;
use std::f64::consts::{FRAC_1_SQRT_2, PI};

/// Quantum Fourier Transform kernel (kernel_id = 2).
///
/// Constructs the QFT unitary:
///   `QFT[j][k] = (1/sqrt(N)) * exp(2*pi*i*j*k/N)`
pub struct Fourier;

impl Kernel for Fourier {
    fn apply(&self, input: &DensityMatrix) -> Result<DensityMatrix, CqamError> {
        Ok(apply_mixed(input, false))
    }

    fn supports_statevector(&self) -> bool {
        true
    }

    fn apply_sv(&self, input: &Statevector) -> Result<Statevector, CqamError> {
        Ok(apply_pure(input, false))
    }
}

/// One gate of the circuit; qubits are numbered as the register's.
enum Step {
    H(u8),
    /// The phase e^(i angle) on |11> of the two qubits.
    Cp {
        control: u8,
        target: u8,
        angle: f64,
    },
    Swap(u8, u8),
}

/// The QFT circuit on `n` qubits, or with `inverse` its inverse.
fn circuit(n: u8, inverse: bool) -> Vec<Step> {
    let mut steps = Vec::new();
    for j in 0..n {
        steps.push(Step::H(j));
        for k in (j + 1)..n {
            // Qubits m apart are coupled by R_(m+1) = P(2*pi / 2^(m+1)).
            let angle = 2.0 * PI / (1u64 << (k - j + 1)) as f64;
            steps.push(Step::Cp { control: k, target: j, angle });
        }
    }
    steps.extend((0..n / 2).map(|i| Step::Swap(i, n - 1 - i)));
    if inverse {
        steps.reverse();
        for step in &mut steps {
            if let Step::Cp { angle, .. } = step {
                *angle = -*angle;
            }
        }
    }
    steps
}

/// The 4x4 controlled phase: e^(i angle) on |11>.
#[rustfmt::skip]
fn controlled_phase(angle: f64) -> [C64; 16] {
    let (o, l) = (C64::ZERO, C64::ONE);
    [
        l, o, o, o,
        o, l, o, o,
        o, o, l, o,
        o, o, o, C64::exp_i(angle),
    ]
}

/// The QFT, or its inverse, of a density matrix.
pub(crate) fn apply_mixed(input: &DensityMatrix, inverse: bool) -> DensityMatrix {
    let h = Gate1q::H.matrix().expect("H has no parameter");
    let mut result = input.clone();
    for step in circuit(input.num_qubits(), inverse) {
        match step {
            Step::H(q) => result.apply_single_qubit_gate(q, &h),
            Step::Cp { control, target, angle } => {
                result.apply_two_qubit_gate(control, target, &controlled_phase(angle))
            }
            Step::Swap(a, b) => result.apply_two_qubit_gate(a, b, &Gate2q::Swap.matrix()),
        }
    }
    result
}

/// The QFT, or its inverse, of a statevector.
pub(crate) fn apply_pure(input: &Statevector, inverse: bool) -> Statevector {
    let n = input.num_qubits();
    let bit = |q: u8| 1usize << (n - 1 - q);
    let mut amps = input.amplitudes().to_vec();
    for step in circuit(n, inverse) {
        match step {
            Step::H(q) => {
                // Blocks of 2 * half amplitudes: the first half has qubit q
                // at 0, the second the same states with it at 1.
                let half = bit(q);
                par::for_each_row(&mut amps, 2 * half, |_, block| {
                    let (zeros, ones) = block.split_at_mut(half);
                    for (a, b) in zeros.iter_mut().zip(ones) {
                        let (x, y) = (*a, *b);
                        *a = (x + y).scale(FRAC_1_SQRT_2);
                        *b = (x - y).scale(FRAC_1_SQRT_2);
                    }
                });
            }
            Step::Cp { control, target, angle } => {
                let mask = bit(control) | bit(target);
                let phase = C64::exp_i(angle);
                par::for_each_mut(&mut amps, |state, amp| {
                    if state & mask == mask {
                        *amp = phase * *amp;
                    }
                });
            }
            Step::Swap(a, b) => {
                let both = bit(a) | bit(b);
                let old = std::mem::take(&mut amps);
                amps = par::map(old.len(), |state| {
                    // Exchange the two bits when they differ.
                    let differ = (state & both).count_ones() == 1;
                    old[if differ { state ^ both } else { state }]
                });
            }
        }
    }
    Statevector::from_amplitudes(amps).expect("the QFT is unitary")
}
