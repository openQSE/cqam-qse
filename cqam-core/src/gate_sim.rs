//! One- and two-qubit gate matrices applied to a dense statevector: the
//! simulation that the mock QPU, cqam-micro's equivalence check and the
//! compiler's tests share.
//!
//! Of n qubits, qubit q is bit n - 1 - q of a basis index (qubit 0 is the
//! most significant), as in cqam-sim. A qubit is given by its bit's mask,
//! [`qubit_mask`].

use crate::complex::C64;

/// The mask of qubit `qubit`'s bit in a basis index of `num_qubits` qubits.
pub fn qubit_mask(num_qubits: usize, qubit: usize) -> usize {
    1 << (num_qubits - 1 - qubit)
}

/// Apply the 2x2 matrix `m` (row-major) to the qubit whose mask is `q`.
pub fn apply_1q(state: &mut [C64], q: usize, m: &[C64; 4]) {
    for i in 0..state.len() {
        if i & q == 0 {
            let (x, y) = (state[i], state[i | q]);
            state[i] = m[0] * x + m[1] * y;
            state[i | q] = m[2] * x + m[3] * y;
        }
    }
}

/// Apply the 4x4 matrix `m`, row-major over |ab>, to the qubits whose
/// masks are `a` and `b`.
pub fn apply_2q(state: &mut [C64], a: usize, b: usize, m: &[C64; 16]) {
    for i in 0..state.len() {
        if i & (a | b) == 0 {
            let index = [i, i | b, i | a, i | a | b];
            let v = index.map(|j| state[j]);
            for (row, &j) in index.iter().enumerate() {
                state[j] = (0..4).fold(C64::ZERO, |acc, col| acc + m[4 * row + col] * v[col]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_ir::{NativeGate1, NativeGate2};

    fn basis(n: usize, index: usize) -> Vec<C64> {
        let mut state = vec![C64::ZERO; 1 << n];
        state[index] = C64::ONE;
        state
    }

    #[test]
    fn test_qubit_zero_is_the_most_significant_bit() {
        assert_eq!((qubit_mask(3, 0), qubit_mask(3, 2)), (0b100, 0b001));
        let mut state = basis(3, 0);
        apply_1q(&mut state, qubit_mask(3, 0), &NativeGate1::X.matrix());
        assert_eq!(state, basis(3, 0b100));
    }

    #[test]
    fn test_the_first_qubit_of_a_two_qubit_gate_is_its_control() {
        // CX on (control 2, target 0) of three: |001> -> |101>; on
        // (control 0, target 2), |001> is left alone.
        let cx = NativeGate2::Cx.matrix();
        let mut state = basis(3, 0b001);
        apply_2q(&mut state, qubit_mask(3, 2), qubit_mask(3, 0), &cx);
        assert_eq!(state, basis(3, 0b101));
        apply_2q(&mut state, qubit_mask(3, 0), qubit_mask(3, 2), &cx);
        assert_eq!(state, basis(3, 0b100));
    }

    #[test]
    fn test_native_matrices() {
        // SX SX = X, Rz(π) = -i Z, and the identity.
        let sx = NativeGate1::Sx.matrix();
        let mut state = basis(1, 0);
        apply_1q(&mut state, 1, &sx);
        apply_1q(&mut state, 1, &sx);
        assert!((state[1] - C64::ONE).norm() < 1e-15 && state[0].norm() < 1e-15);
        let rz = NativeGate1::Rz(std::f64::consts::PI).matrix();
        assert!((rz[0] - C64(0.0, -1.0)).norm() < 1e-15 && (rz[3] - C64::I).norm() < 1e-15);
        assert_eq!(NativeGate1::Id.matrix(), [C64::ONE, C64::ZERO, C64::ZERO, C64::ONE]);
    }
}
