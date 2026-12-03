//! Controlled-U kernel (kernel_id = 8).
//!
//! Applies a sub-kernel conditioned on a control qubit within the register.
//! When the control qubit is |1>, the sub-kernel U is applied to the target
//! qubits (bottom `target_qubits` of the register, excluding the control);
//! when |0>, the state is unchanged.
//!
//! Supports power application: U^{2^k} for k in 0..=63. For ROTATE and
//! PHASE_SHIFT kernels, the power is folded into the parameter
//! (theta * 2^k) in O(1). For other kernels, the sub-kernel is applied
//! 2^k times or its target unitary is squared k times, whichever is cheaper.
//!
//! When `target_qubits = 0`, the sub-kernel acts on ALL (n-1) non-control
//! qubits (original behavior). When `target_qubits > 0`, only the bottom t
//! qubits of the register are targeted; the remaining spectator qubits pass
//! through as identity. This is essential for QPE where counting qubits must
//! not be affected by the sub-kernel.

use crate::complex::C64;
use crate::density_matrix::DensityMatrix;
use crate::kernel::Kernel;
use crate::kernels::diffuse::Diffuse;
use crate::kernels::entangle::Entangle;
use crate::kernels::fourier::Fourier;
use crate::kernels::fourier_inv::FourierInv;
use crate::kernels::grover::GroverIter;
use crate::kernels::phase::PhaseShift;
use crate::kernels::rotate::Rotate;
use crate::statevector::Statevector;
use cqam_core::error::CqamError;
use cqam_core::instruction::KernelId;

/// Controlled-U kernel parameterized by control qubit, sub-kernel, power,
/// and optional target qubit count.
pub struct ControlledU {
    pub control_qubit: u8,
    pub sub_kernel_id: KernelId,
    pub power: u32,
    pub param_re: f64,
    pub param_im: f64,
    /// Number of bottom qubits in the register to target with the sub-kernel.
    /// 0 means all (n-1) non-control qubits (backward compatible).
    pub target_qubits: u8,
    /// Pre-built sub-kernel for CMEM-dependent kernels (DIAGONAL_UNITARY,
    /// PERMUTATION) that cannot be constructed from scalar parameters alone.
    /// When set, `build_sub_kernel()` is bypassed.
    pub sub_kernel_override: Option<Box<dyn Kernel>>,
}

impl ControlledU {
    /// Largest supported `power` (U^{2^63}); 2^power must fit in a u64.
    pub const MAX_POWER: u32 = 63;

    /// Build the sub-kernel from scalar parameters, with power-folded params
    /// where possible. For CMEM-dependent kernels (DIAGONAL_UNITARY,
    /// PERMUTATION), `sub_kernel_override` must be set instead.
    fn build_sub_kernel_owned(&self) -> Result<Box<dyn Kernel>, CqamError> {
        let scale = if self.power == 0 { 1.0 } else { (1u64 << self.power) as f64 };
        match self.sub_kernel_id {
            // INIT discards its input (reset, then H^n), so there is no
            // unitary to control: probing it gives a rank-one matrix.
            KernelId::Init => Err(CqamError::TypeMismatch {
                instruction: "QKERNEL/CONTROLLED_U".to_string(),
                detail: "INIT is not unitary (it ignores its input state) and cannot be controlled"
                    .to_string(),
            }),
            KernelId::Entangle => Ok(Box::new(Entangle)),
            KernelId::Fourier => Ok(Box::new(Fourier)),
            KernelId::Diffuse => Ok(Box::new(Diffuse)),
            KernelId::GroverIter => {
                // A negative or NaN target must not truncate to state 0.
                if self.param_re.is_nan() || self.param_re < 0.0 {
                    return Err(CqamError::TypeMismatch {
                        instruction: "QKERNEL/CONTROLLED_U".to_string(),
                        detail: format!("Grover target {} is negative", self.param_re),
                    });
                }
                Ok(Box::new(GroverIter::single(self.param_re as usize)))
            }
            KernelId::Rotate => Ok(Box::new(Rotate { theta: self.param_re * scale })),
            KernelId::PhaseShift => Ok(Box::new(PhaseShift {
                amplitude: C64(self.param_re * scale, self.param_im * scale),
            })),
            KernelId::FourierInv => Ok(Box::new(FourierInv)),
            _ => Err(CqamError::TypeMismatch {
                instruction: "QKERNEL/CONTROLLED_U".to_string(),
                detail: format!(
                    "unsupported sub-kernel ID {} without sub_kernel_override",
                    self.sub_kernel_id
                ),
            }),
        }
    }

    /// Build the target-qubit sub-unitary matrix by probing the sub-kernel
    /// with basis states. Uses `sub_kernel_override` if set, otherwise builds
    /// the sub-kernel from scalar parameters.
    fn build_target_unitary(&self, target_dim: usize) -> Result<Vec<C64>, CqamError> {
        if self.power > Self::MAX_POWER {
            return Err(CqamError::TypeMismatch {
                instruction: "QKERNEL/CONTROLLED_U".to_string(),
                detail: format!("power {} out of range 0..={}", self.power, Self::MAX_POWER),
            });
        }

        // Resolve the sub-kernel: prefer override, fall back to building from params.
        let owned_kernel = if self.sub_kernel_override.is_none() {
            Some(self.build_sub_kernel_owned()?)
        } else {
            None
        };
        let sub_ref: &dyn Kernel = match self.sub_kernel_override {
            Some(ref k) => k.as_ref(),
            None => owned_kernel.as_ref().unwrap().as_ref(),
        };

        // U^{2^power} (the power is already in the parameter for foldable
        // kernels). Applying the sub-kernel 2^power times to each column costs
        // about 2^power * d^2 * log2(d); squaring the d x d matrix power times
        // costs up to power * d^3. Take the cheaper: repetition for small
        // powers on large targets, squaring otherwise.
        let doublings = if self.is_power_foldable() { 0 } else { self.power };
        let log_d = target_dim.max(2).ilog2() as u128;
        let repeat =
            doublings > 0 && (1u128 << doublings) * log_d <= doublings as u128 * target_dim as u128;
        let applications: u64 = if repeat { 1 << doublings } else { 1 };

        let mut target_u = vec![C64::ZERO; target_dim * target_dim];
        for col in 0..target_dim {
            let mut basis = vec![C64::ZERO; target_dim];
            basis[col] = C64::ONE;
            let mut result_sv = Statevector::from_amplitudes(basis)?;
            for _ in 0..applications {
                result_sv = sub_ref.apply_sv(&result_sv)?;
            }
            let result_amps = result_sv.amplitudes();
            for row in 0..target_dim {
                target_u[row * target_dim + col] = result_amps[row];
            }
        }

        if !repeat {
            for _ in 0..doublings {
                target_u = square_matrix(&target_u, target_dim);
            }
        }
        Ok(target_u)
    }

    /// Whether the power can be folded into the parameter.
    fn is_power_foldable(&self) -> bool {
        matches!(self.sub_kernel_id, KernelId::Rotate | KernelId::PhaseShift)
    }

    /// Effective number of target qubits for the sub-kernel, given register size n.
    fn effective_target_qubits(&self, n: u8) -> u8 {
        if self.target_qubits == 0 {
            n - 1 // all non-control qubits
        } else {
            self.target_qubits
        }
    }
}

/// The product M * M of a dim x dim row-major matrix. Zero entries are
/// skipped, so permutation and diagonal matrices square in O(dim^2).
fn square_matrix(m: &[C64], dim: usize) -> Vec<C64> {
    let mut out = vec![C64::ZERO; dim * dim];
    for i in 0..dim {
        for k in 0..dim {
            let a = m[i * dim + k];
            if a == C64::ZERO {
                continue;
            }
            for j in 0..dim {
                out[i * dim + j] += a * m[k * dim + j];
            }
        }
    }
    out
}

/// Remove bit at position `bit_pos` from index `k`, collapsing to (n-1)-bit index.
#[inline]
fn remove_bit(k: usize, bit_pos: usize) -> usize {
    let above = (k >> (bit_pos + 1)) << bit_pos;
    let below = k & ((1 << bit_pos) - 1);
    above | below
}

/// Insert a bit value at position `bit_pos`, expanding from (n-1)-bit to n-bit index.
#[inline]
#[cfg(test)]
fn insert_bit(sub_k: usize, bit_pos: usize, bit_val: usize) -> usize {
    let above = (sub_k >> bit_pos) << (bit_pos + 1);
    let below = sub_k & ((1 << bit_pos) - 1);
    above | (bit_val << bit_pos) | below
}

impl Kernel for ControlledU {
    fn apply(&self, input: &DensityMatrix) -> Result<DensityMatrix, CqamError> {
        let n = input.num_qubits();
        if n < 2 {
            return Err(CqamError::TypeMismatch {
                instruction: "QKERNEL/CONTROLLED_U".to_string(),
                detail: format!("Controlled-U requires >= 2 qubits, got {}", n),
            });
        }
        if self.control_qubit >= n {
            return Err(CqamError::AddressOutOfRange {
                instruction: "QKERNEL/CONTROLLED_U".to_string(),
                address: self.control_qubit as i64,
            });
        }

        let t = self.effective_target_qubits(n);
        if t >= n {
            return Err(CqamError::TypeMismatch {
                instruction: "QKERNEL/CONTROLLED_U".to_string(),
                detail: format!("target_qubits {} >= register size {}", t, n),
            });
        }

        let dim = input.dimension();
        let target_dim = 1usize << t;
        let ctrl_bit_pos = (n - 1 - self.control_qubit) as usize;

        // Build sub-unitary for the target qubits only (t-qubit system).
        let target_u = self.build_target_unitary(target_dim)?;

        // Build full C_U matrix.
        // For |ctrl=0>: identity.
        // For |ctrl=1>: sub_u on target qubits (bottom t bits of (n-1)-bit index),
        //               identity on spectator qubits (upper bits).
        let target_mask = target_dim - 1; // mask for bottom t bits of sub-index
        let mut cu = vec![C64::ZERO; dim * dim];
        for row in 0..dim {
            for col in 0..dim {
                let row_ctrl = (row >> ctrl_bit_pos) & 1;
                let col_ctrl = (col >> ctrl_bit_pos) & 1;

                if row_ctrl != col_ctrl {
                    continue;
                }

                if row_ctrl == 0 {
                    if row == col {
                        cu[row * dim + col] = C64::ONE;
                    }
                } else {
                    let sub_row = remove_bit(row, ctrl_bit_pos);
                    let sub_col = remove_bit(col, ctrl_bit_pos);
                    // Spectator bits must match (identity on spectators)
                    let spec_row = sub_row >> t;
                    let spec_col = sub_col >> t;
                    if spec_row != spec_col {
                        continue;
                    }
                    // Target bits: apply sub-unitary
                    let tgt_row = sub_row & target_mask;
                    let tgt_col = sub_col & target_mask;
                    cu[row * dim + col] = target_u[tgt_row * target_dim + tgt_col];
                }
            }
        }

        let mut result = input.clone();
        result.apply_unitary(&cu);
        Ok(result)
    }

    fn supports_statevector(&self) -> bool {
        true
    }

    fn apply_sv(&self, input: &Statevector) -> Result<Statevector, CqamError> {
        let n = input.num_qubits();
        if n < 2 {
            return Err(CqamError::TypeMismatch {
                instruction: "QKERNEL/CONTROLLED_U".to_string(),
                detail: format!("Controlled-U requires >= 2 qubits, got {}", n),
            });
        }
        if self.control_qubit >= n {
            return Err(CqamError::AddressOutOfRange {
                instruction: "QKERNEL/CONTROLLED_U".to_string(),
                address: self.control_qubit as i64,
            });
        }

        let t = self.effective_target_qubits(n);
        if t >= n {
            return Err(CqamError::TypeMismatch {
                instruction: "QKERNEL/CONTROLLED_U".to_string(),
                detail: format!("target_qubits {} >= register size {}", t, n),
            });
        }

        let target_dim = 1usize << t;
        let ctrl_bit_pos = (n - 1 - self.control_qubit) as usize;
        let ctrl_mask = 1usize << ctrl_bit_pos;

        let amps = input.amplitudes();

        // Build sub-kernel unitary on target qubits
        let target_u = self.build_target_unitary(target_dim)?;

        // Apply: for each |ctrl=1> amplitude, transform target bits using target_u,
        // keeping spectator bits fixed.
        let mut out_amps = amps.to_vec();

        // Group amplitudes by (ctrl=1, spectator bits) and apply target_u
        let sub_n = (n - 1) as usize;
        let num_spectator_configs = 1usize << (sub_n - t as usize);

        for spec in 0..num_spectator_configs {
            // Collect target amplitudes for this spectator configuration
            let mut target_amps = vec![C64::ZERO; target_dim];
            let mut full_indices = vec![0usize; target_dim];

            for tgt in 0..target_dim {
                // Reconstruct sub-index: spectator bits in upper, target in lower
                let sub_idx = (spec << t) | tgt;
                // Reconstruct full index by inserting control bit = 1
                let above = (sub_idx >> ctrl_bit_pos) << (ctrl_bit_pos + 1);
                let below = sub_idx & ((1 << ctrl_bit_pos) - 1);
                let full_idx = above | ctrl_mask | below;
                full_indices[tgt] = full_idx;
                target_amps[tgt] = amps[full_idx];
            }

            // Apply target_u to these amplitudes
            let mut new_target = vec![C64::ZERO; target_dim];
            for row in 0..target_dim {
                let mut sum = C64::ZERO;
                for col in 0..target_dim {
                    let u_elem = target_u[row * target_dim + col];
                    let a = target_amps[col];
                    sum.0 += u_elem.0 * a.0 - u_elem.1 * a.1;
                    sum.1 += u_elem.0 * a.1 + u_elem.1 * a.0;
                }
                new_target[row] = sum;
            }

            // Write back
            for tgt in 0..target_dim {
                out_amps[full_indices[tgt]] = new_target[tgt];
            }
        }

        Ok(Statevector::from_amplitudes(out_amps)
            .expect("ControlledU apply_sv produced invalid amplitudes"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_remove_insert_bit() {
        assert_eq!(remove_bit(0b11010, 2), 0b1110);
        assert_eq!(insert_bit(0b1110, 2, 0), 0b11010);
        assert_eq!(insert_bit(0b1110, 2, 1), 0b11110);
        let k = 0b10110;
        let bit_pos = 1;
        let bit_val = (k >> bit_pos) & 1;
        let sub = remove_bit(k, bit_pos);
        assert_eq!(insert_bit(sub, bit_pos, bit_val), k);
    }

    #[test]
    fn test_controlled_rotate_ctrl0_identity() {
        let sv = Statevector::new_zero_state(2);
        let cu = ControlledU {
            control_qubit: 0,
            sub_kernel_id: KernelId::Rotate,
            power: 0,
            param_re: 1.0,
            param_im: 0.0,
            target_qubits: 0,
            sub_kernel_override: None,
        };
        let result = cu.apply_sv(&sv).unwrap();
        let amps = result.amplitudes();
        assert!((amps[0].0 - 1.0).abs() < 1e-10);
        assert!(amps[1].0.abs() < 1e-10);
        assert!(amps[2].0.abs() < 1e-10);
        assert!(amps[3].0.abs() < 1e-10);
    }

    #[test]
    fn test_controlled_rotate_ctrl1_applies() {
        let sv =
            Statevector::from_amplitudes(vec![C64::ZERO, C64::ZERO, C64::ONE, C64::ZERO]).unwrap();
        let cu = ControlledU {
            control_qubit: 0,
            sub_kernel_id: KernelId::Rotate,
            power: 0,
            param_re: std::f64::consts::PI,
            param_im: 0.0,
            target_qubits: 0,
            sub_kernel_override: None,
        };
        let result = cu.apply_sv(&sv).unwrap();
        let amps = result.amplitudes();
        assert!((amps[2].0 - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_controlled_u_density_matrix() {
        let sv =
            Statevector::from_amplitudes(vec![C64::ZERO, C64::ZERO, C64::ONE, C64::ZERO]).unwrap();
        let dm = sv.to_density_matrix();
        let cu = ControlledU {
            control_qubit: 0,
            sub_kernel_id: KernelId::Rotate,
            power: 0,
            param_re: 1.0,
            param_im: 0.0,
            target_qubits: 0,
            sub_kernel_override: None,
        };
        let result_sv = cu.apply_sv(&sv).unwrap();
        let result_dm = cu.apply(&dm).unwrap();

        let sv_probs: Vec<f64> = result_sv.amplitudes().iter().map(|a| a.norm_sq()).collect();
        let dm_dim = result_dm.dimension();
        let dm_probs: Vec<f64> = (0..dm_dim).map(|i| result_dm.get(i, i).0).collect();
        for i in 0..sv_probs.len() {
            assert!(
                (sv_probs[i] - dm_probs[i]).abs() < 1e-9,
                "Mismatch at {}: sv={}, dm={}",
                i,
                sv_probs[i],
                dm_probs[i]
            );
        }
    }

    #[test]
    fn test_target_qubits_selective() {
        // 3-qubit register: qubit 0 = control, qubit 1 = spectator, qubit 2 = target
        // State: |1>|0>|1> = |101> = basis state 5
        // C-ROTATE(theta=pi) on target_qubits=1 should only phase qubit 2
        #[rustfmt::skip]
        let sv = Statevector::from_amplitudes(vec![
            C64::ZERO, C64::ZERO, C64::ZERO, C64::ZERO,
            C64::ZERO, C64::ONE, C64::ZERO, C64::ZERO,
        ]).unwrap(); // |101>

        let cu = ControlledU {
            control_qubit: 0,
            sub_kernel_id: KernelId::Rotate,
            power: 0,
            param_re: std::f64::consts::PI,
            param_im: 0.0,
            target_qubits: 1, // only bottom 1 qubit
            sub_kernel_override: None,
        };

        let result = cu.apply_sv(&sv).unwrap();
        let amps = result.amplitudes();
        // Target qubit (qubit 2) has value 1, so ROTATE(pi) gives exp(i*pi*1) = -1
        // State should become -|101>
        let prob_5 = amps[5].norm_sq();
        assert!((prob_5 - 1.0).abs() < 1e-10, "Expected all probability at |101>");
        // Phase should be exp(i*pi) = -1
        assert!((amps[5].0 - (-1.0)).abs() < 1e-10, "Expected phase -1");
    }

    #[test]
    fn test_target_qubits_spectator_unchanged() {
        // 3-qubit register: qubit 0 = control, qubit 1 = spectator, qubit 2 = target
        // Superposition of |100> and |110> (different spectator values)
        let h = std::f64::consts::FRAC_1_SQRT_2;
        #[rustfmt::skip]
        let sv = Statevector::from_amplitudes(vec![
            C64::ZERO, C64::ZERO, C64::ZERO, C64::ZERO,
            C64(h, 0.0), C64::ZERO, C64(h, 0.0), C64::ZERO,
        ]).unwrap(); // (|100> + |110>)/sqrt(2)

        let cu = ControlledU {
            control_qubit: 0,
            sub_kernel_id: KernelId::Rotate,
            power: 0,
            param_re: std::f64::consts::PI,
            param_im: 0.0,
            target_qubits: 1,
            sub_kernel_override: None,
        };

        let result = cu.apply_sv(&sv).unwrap();
        let amps = result.amplitudes();
        // Target qubit = 0 in both cases, ROTATE(pi)*|0> = exp(i*pi*0)|0> = |0>
        // So state should be unchanged
        assert!((amps[4].norm_sq() - 0.5).abs() < 1e-10);
        assert!((amps[6].norm_sq() - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_target_qubits_sv_dm_consistency() {
        // Verify SV and DM paths agree with target_qubits
        let h = std::f64::consts::FRAC_1_SQRT_2;
        #[rustfmt::skip]
        let sv = Statevector::from_amplitudes(vec![
            C64::ZERO, C64::ZERO, C64::ZERO, C64::ZERO,
            C64(h, 0.0), C64(h, 0.0), C64::ZERO, C64::ZERO,
        ]).unwrap(); // (|100> + |101>)/sqrt(2)

        let dm = sv.to_density_matrix();
        let cu = ControlledU {
            control_qubit: 0,
            sub_kernel_id: KernelId::Rotate,
            power: 0,
            param_re: 1.0,
            param_im: 0.0,
            target_qubits: 1,
            sub_kernel_override: None,
        };

        let result_sv = cu.apply_sv(&sv).unwrap();
        let result_dm = cu.apply(&dm).unwrap();

        let sv_probs: Vec<f64> = result_sv.amplitudes().iter().map(|a| a.norm_sq()).collect();
        let dm_probs: Vec<f64> =
            (0..result_dm.dimension()).map(|i| result_dm.get(i, i).0).collect();
        for i in 0..sv_probs.len() {
            assert!(
                (sv_probs[i] - dm_probs[i]).abs() < 1e-9,
                "Mismatch at {}: sv={}, dm={}",
                i,
                sv_probs[i],
                dm_probs[i]
            );
        }
    }

    fn controlled(sub_kernel_id: KernelId, power: u32, param_re: f64) -> ControlledU {
        ControlledU {
            control_qubit: 0,
            sub_kernel_id,
            power,
            param_re,
            param_im: 0.0,
            target_qubits: 0,
            sub_kernel_override: None,
        }
    }

    #[test]
    fn test_power_matches_repeated_application() {
        // Control |1> on qubit 0, a superposition on the 3 target qubits.
        let target_amps: Vec<C64> = (0..8).map(|k| C64(1.0 + k as f64, 0.5 * k as f64)).collect();
        let mut amps = vec![C64::ZERO; 8];
        amps.extend_from_slice(&target_amps);
        let sv = Statevector::from_amplitudes(amps).unwrap();
        let mut expected = Statevector::from_amplitudes(target_amps).unwrap();
        let grover = GroverIter::single(2);

        for power in 0..=4u32 {
            let reps = if power == 0 { 1 } else { 1 << (power - 1) };
            for _ in 0..reps {
                expected = grover.apply_sv(&expected).unwrap();
            }
            // expected now holds G^(2^power) applied to the target state.
            let result = controlled(KernelId::GroverIter, power, 2.0).apply_sv(&sv).unwrap();
            for k in 0..8 {
                assert!(result.amplitude(k).norm_sq() < 1e-20, "control |0> branch changed");
                let diff = result.amplitude(8 + k) - expected.amplitude(k);
                assert!(diff.norm_sq() < 1e-20, "power {}: amplitude {} differs", power, k);
            }
        }
    }

    #[test]
    fn test_small_powers_on_wide_targets_match_squaring() {
        // 7 targets (d = 128): powers 1..=7 take the repetition path
        // (2^p * 7 <= p * 128), power 8 squares. Both must give G^(2^p).
        let n = 8usize;
        let half = 1usize << (n - 1);
        let target_amps: Vec<C64> =
            (0..half).map(|k| C64(1.0 + (k % 5) as f64, 0.25 * (k % 3) as f64)).collect();
        let mut amps = vec![C64::ZERO; half];
        amps.extend_from_slice(&target_amps);
        let sv = Statevector::from_amplitudes(amps).unwrap();
        let grover = GroverIter::single(5);
        let mut expected = Statevector::from_amplitudes(target_amps).unwrap();
        let mut applied = 0u64;
        for power in [1u32, 2, 3, 8] {
            while applied < (1u64 << power) {
                expected = grover.apply_sv(&expected).unwrap();
                applied += 1;
            }
            let result = controlled(KernelId::GroverIter, power, 5.0).apply_sv(&sv).unwrap();
            for k in 0..half {
                let diff = result.amplitude(half + k) - expected.amplitude(k);
                assert!(diff.norm_sq() < 1e-18, "power {}: amplitude {} differs", power, k);
            }
        }
    }

    #[test]
    fn test_power_63_is_fast_and_exact() {
        // Diffuse is a reflection (D^2 = I), so D^(2^63) = I. Control |1>,
        // the targets in |011>, which D does change.
        let mut amps = vec![C64::ZERO; 16];
        amps[8 + 3] = C64::ONE;
        let sv = Statevector::from_amplitudes(amps).unwrap();

        let once = controlled(KernelId::Diffuse, 0, 0.0).apply_sv(&sv).unwrap();
        assert!(once.amplitude(8 + 3).norm_sq() < 0.9);

        // 2^63 applications of the sub-kernel used to be looped.
        let start = std::time::Instant::now();
        let result = controlled(KernelId::Diffuse, 63, 0.0).apply_sv(&sv).unwrap();
        assert!((result.amplitude(8 + 3) - C64::ONE).norm_sq() < 1e-18);
        let dm = sv.to_density_matrix();
        let result = controlled(KernelId::Diffuse, 63, 0.0).apply(&dm).unwrap();
        assert!((result.get(8 + 3, 8 + 3).0 - 1.0).abs() < 1e-9);
        assert!(start.elapsed().as_secs() < 10, "took {:?}", start.elapsed());
    }

    #[test]
    fn test_power_above_63_is_an_error() {
        let sv = Statevector::new_zero_state(2);
        for power in [64, u32::MAX] {
            for sub in [KernelId::Fourier, KernelId::Rotate] {
                assert!(matches!(
                    controlled(sub, power, 1.0).apply_sv(&sv),
                    Err(CqamError::TypeMismatch { .. })
                ));
            }
        }
        assert!(controlled(KernelId::GroverIter, 0, -1.0).apply_sv(&sv).is_err());
    }
}
