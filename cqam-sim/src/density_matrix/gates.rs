//! Unitary gate application methods for `DensityMatrix`.

use super::DensityMatrix;
use crate::complex::C64;
use crate::constants::{MAX_QUBITS, PAR_THRESHOLD};
use cqam_engine::prim::Prim;
use rayon::prelude::*;

// =============================================================================
// Unitary Application
// =============================================================================

impl DensityMatrix {
    /// Apply `prim` in place with the engine's CPU kernels. The caller has
    /// checked the qubits.
    pub(crate) fn apply_prim(&mut self, prim: &Prim) {
        cqam_engine::cpu::apply_mixed(&mut self.data, self.num_qubits, prim)
            .expect("the caller checked the operation");
    }

    /// Apply a unitary transformation in-place: rho <- U * rho * U^dagger.
    ///
    /// The `unitary` slice must contain dim*dim elements in row-major order.
    ///
    /// # Panics
    /// Panics if `unitary.len() != dim * dim`.
    pub fn apply_unitary(&mut self, unitary: &[C64]) {
        let dim = self.dimension();
        assert_eq!(
            unitary.len(),
            dim * dim,
            "Unitary size mismatch: expected {}, got {}",
            dim * dim,
            unitary.len()
        );
        if self.num_qubits == 0 {
            return; // a 1x1 unitary is a phase, which cancels
        }
        let targets = (0..self.num_qubits).collect();
        self.apply_prim(&Prim::Mat { targets, controls: vec![], m: unitary.to_vec() });
    }

    /// Apply a diagonal unitary in-place: `rho'[i][j] = phases[i] * conj(phases[j]) * rho[i][j]`.
    ///
    /// This is O(dim^2) instead of O(dim^3) for the general apply_unitary path.
    /// The `phases` slice must have exactly `dim` elements, where `phases[k]` is
    /// the diagonal entry `U[k][k]` of the unitary.
    ///
    /// # Panics
    /// Panics if `phases.len() != dim`.
    pub fn apply_diagonal_unitary(&mut self, phases: &[C64]) {
        let dim = self.dimension();
        assert_eq!(
            phases.len(),
            dim,
            "Diagonal unitary size mismatch: expected {}, got {}",
            dim,
            phases.len()
        );

        if dim >= PAR_THRESHOLD {
            let data = &mut self.data;
            // Process each row in parallel
            data.par_chunks_mut(dim).enumerate().for_each(|(i, row)| {
                let pi = phases[i];
                for (j, entry) in row.iter_mut().enumerate() {
                    // rho'[i][j] = phases[i] * conj(phases[j]) * rho[i][j]
                    let pj_conj = phases[j].conj();
                    *entry = pi * (pj_conj * *entry);
                }
            });
        } else {
            for (i, &pi) in phases.iter().enumerate() {
                for (j, &pj) in phases.iter().enumerate() {
                    let pj_conj = pj.conj();
                    self.data[i * dim + j] = pi * (pj_conj * self.data[i * dim + j]);
                }
            }
        }
    }
}

// =============================================================================
// Qubit-Level Gate Application
// =============================================================================

impl DensityMatrix {
    /// Apply a two-qubit gate to specific control and target qubits.
    ///
    /// The `gate` parameter is a 4x4 unitary matrix in row-major order,
    /// acting on the 2-qubit subspace of (ctrl, tgt).
    ///
    /// The basis ordering for the 4x4 gate is:
    ///   index 0 = (ctrl=0, tgt=0), index 1 = (ctrl=0, tgt=1),
    ///   index 2 = (ctrl=1, tgt=0), index 3 = (ctrl=1, tgt=1).
    ///
    /// # Panics
    /// Panics if ctrl or tgt >= num_qubits, or if ctrl == tgt.
    pub fn apply_two_qubit_gate(&mut self, ctrl: u8, tgt: u8, gate: &[C64; 16]) {
        let n = self.num_qubits as usize;
        assert!(
            (ctrl as usize) < n && (tgt as usize) < n,
            "qubit indices ({}, {}) out of range for {}-qubit system",
            ctrl,
            tgt,
            n
        );
        assert!(ctrl != tgt, "ctrl ({}) must differ from tgt ({})", ctrl, tgt);
        self.apply_prim(&Prim::Mat {
            targets: vec![ctrl, tgt],
            controls: vec![],
            m: gate.to_vec(),
        });
    }

    /// Apply a single-qubit gate to a specific qubit in the register.
    ///
    /// Performs the transformation rho' = U * rho * U^dagger where U is the
    /// full-register unitary constructed by embedding the 2x2 gate at the
    /// target qubit position via Kronecker product.
    ///
    /// # Panics
    /// Panics if `target >= self.num_qubits`.
    pub fn apply_single_qubit_gate(&mut self, target: u8, gate: &[C64; 4]) {
        let n = self.num_qubits as usize;
        assert!(
            (target as usize) < n,
            "target qubit {} out of range for {}-qubit system",
            target,
            n
        );
        self.apply_prim(&Prim::Mat { targets: vec![target], controls: vec![], m: gate.to_vec() });
    }

    /// Compute the tensor product of two density matrices.
    ///
    /// rho_AB = rho_A tensor rho_B
    ///
    /// The resulting matrix has dimension dim_A * dim_B and
    /// (num_qubits_A + num_qubits_B) qubits.
    ///
    /// # Panics
    /// Panics if combined qubit count exceeds MAX_QUBITS.
    pub fn tensor_product(&self, other: &DensityMatrix) -> DensityMatrix {
        let n0 = self.num_qubits;
        let n1 = other.num_qubits;
        let n_total = n0 + n1;
        assert!(
            n_total <= MAX_QUBITS,
            "tensor_product: combined qubits {} + {} = {} exceeds MAX_QUBITS ({})",
            n0,
            n1,
            n_total,
            MAX_QUBITS
        );

        let dim_a = self.dimension();
        let dim_b = other.dimension();
        let dim_ab = dim_a * dim_b;

        // Kronecker product: result[i*dim_b + j][k*dim_b + l] = self[i][k] * other[j][l]
        let data: Vec<C64> = if dim_ab >= PAR_THRESHOLD {
            let self_data = &self.data;
            let other_data = &other.data;
            (0..dim_a)
                .into_par_iter()
                .flat_map(|i| {
                    let mut block = vec![C64::ZERO; dim_b * dim_ab];
                    for j in 0..dim_b {
                        let row = i * dim_b + j;
                        for k in 0..dim_a {
                            let a_ik = self_data[i * dim_a + k];
                            for l in 0..dim_b {
                                let col = k * dim_b + l;
                                let b_jl = other_data[j * dim_b + l];
                                block[j * dim_ab + col] = a_ik * b_jl;
                            }
                        }
                        let _ = row; // used for clarity
                    }
                    block
                })
                .collect()
        } else {
            let mut data = vec![C64::ZERO; dim_ab * dim_ab];
            for i in 0..dim_a {
                for j in 0..dim_b {
                    let row = i * dim_b + j;
                    for k in 0..dim_a {
                        let a_ik = self.data[i * dim_a + k];
                        for l in 0..dim_b {
                            let col = k * dim_b + l;
                            let b_jl = other.data[j * dim_b + l];
                            data[row * dim_ab + col] = a_ik * b_jl;
                        }
                    }
                }
            }
            data
        };

        DensityMatrix { num_qubits: n_total, data }
    }
}
