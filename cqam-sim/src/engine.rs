//! The CPU state engine: the simulator's own f64 statevectors and density
//! matrices, with unitaries and channels applied in place by
//! [`cqam_engine::cpu`]. It is the reference the other engines are checked
//! against, and the default.

use crate::complex::C64;
use crate::constants::{MAX_QUBITS, MAX_SV_QUBITS};
use crate::density_matrix::DensityMatrix;
use crate::noise::trajectory;
use crate::quantum_register::QuantumRegister;
use cqam_core::error::CqamError;
use cqam_core::instruction::DistId;
use cqam_core::quantum_backend::{check_basis_index, check_basis_range};
/// The engine interface, for `SimulationBackend<E>` (from `cqam-engine`).
pub use cqam_engine::engine::StateEngine;
use cqam_engine::engine::{Capabilities, Precision};
use cqam_engine::prim::Prim;
use std::ops::Range;

#[cfg(feature = "gpu")]
mod gpu;
#[cfg(feature = "gpu")]
pub use gpu::{GpuState, WgpuEngine};

/// The CPU engine. It holds no state of its own; states are
/// [`QuantumRegister`]s.
#[derive(Debug, Clone, Copy, Default)]
pub struct CpuEngine;

impl StateEngine for CpuEngine {
    type State = QuantumRegister;

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            name: "cpu".to_string(),
            precision: Precision::F64,
            max_pure_qubits: MAX_SV_QUBITS,
            max_mixed_qubits: MAX_QUBITS,
        }
    }

    fn prepare(
        &self,
        dist: DistId,
        num_qubits: u8,
        mixed: bool,
    ) -> Result<QuantumRegister, CqamError> {
        Ok(match dist {
            DistId::Uniform => QuantumRegister::new_uniform(num_qubits, mixed),
            DistId::Zero => QuantumRegister::new_zero_state(num_qubits, mixed),
            DistId::Bell => QuantumRegister::new_bell(num_qubits, mixed)?,
            DistId::Ghz => QuantumRegister::new_ghz(num_qubits, mixed)?,
        })
    }

    fn prepare_amplitudes(&self, amplitudes: Vec<C64>) -> Result<QuantumRegister, CqamError> {
        QuantumRegister::from_amplitudes(amplitudes)
    }

    fn prepare_mixture(&self, ensemble: &[(f64, &[C64])]) -> Result<QuantumRegister, CqamError> {
        Ok(QuantumRegister::Mixed(DensityMatrix::from_mixture(ensemble)?))
    }

    fn duplicate(&self, state: &QuantumRegister) -> Result<QuantumRegister, CqamError> {
        Ok(state.clone())
    }

    fn num_qubits(&self, state: &QuantumRegister) -> u8 {
        state.num_qubits()
    }

    fn is_mixed(&self, state: &QuantumRegister) -> bool {
        matches!(state, QuantumRegister::Mixed(_))
    }

    fn promote(&self, state: &mut QuantumRegister) -> Result<(), CqamError> {
        state.ensure_mixed()
    }

    fn apply(&self, state: &mut QuantumRegister, prims: &[Prim]) -> Result<(), CqamError> {
        state.apply_prims(prims)
    }

    fn sample_channel(
        &self,
        state: &mut QuantumRegister,
        channel: &Prim,
        r: f64,
    ) -> Result<(), CqamError> {
        let n = state.num_qubits();
        channel.validate(n)?;
        let small = matches!(channel, Prim::Channel { targets, .. } if targets.len() <= 2);
        match state {
            QuantumRegister::Pure(sv) if small => {
                trajectory::sample_channel_with_uniform(sv.amplitudes_mut(), n, channel, r);
                Ok(())
            }
            _ => Err(CqamError::TypeMismatch {
                instruction: "engine".to_string(),
                detail: "trajectories sample one- or two-qubit channels on pure states".to_string(),
            }),
        }
    }

    fn measure(&self, state: &mut QuantumRegister, qubit: u8, r: f64) -> Result<u8, CqamError> {
        check_basis_index(qubit as usize, state.num_qubits() as usize)?;
        let (outcome, post) = state.measure_qubit_with_uniform(qubit, r);
        *state = post;
        Ok(outcome)
    }

    fn tensor(
        &self,
        a: &QuantumRegister,
        b: &QuantumRegister,
    ) -> Result<QuantumRegister, CqamError> {
        a.tensor_product(b)
    }

    fn partial_trace(
        &self,
        state: &QuantumRegister,
        keep: u8,
    ) -> Result<QuantumRegister, CqamError> {
        state.partial_trace_b(keep)
    }

    fn probabilities(
        &self,
        state: &QuantumRegister,
        range: Range<usize>,
    ) -> Result<Vec<f64>, CqamError> {
        check_basis_range(&range, state.dimension())?;
        Ok(match state {
            QuantumRegister::Pure(sv) => {
                sv.amplitudes()[range].iter().map(|a| a.norm_sq()).collect()
            }
            QuantumRegister::Mixed(dm) => range.map(|k| dm.get(k, k).0).collect(),
        })
    }

    fn amplitudes(
        &self,
        state: &QuantumRegister,
        range: Range<usize>,
    ) -> Result<Vec<C64>, CqamError> {
        check_basis_range(&range, state.dimension())?;
        Ok(match state {
            QuantumRegister::Pure(sv) => sv.amplitudes()[range].to_vec(),
            QuantumRegister::Mixed(dm) => range.map(|k| C64(dm.get(k, k).0.sqrt(), 0.0)).collect(),
        })
    }

    fn row(
        &self,
        state: &QuantumRegister,
        row: usize,
        cols: Range<usize>,
    ) -> Result<Vec<C64>, CqamError> {
        check_basis_index(row, state.dimension())?;
        check_basis_range(&cols, state.dimension())?;
        Ok(match state {
            QuantumRegister::Pure(sv) => {
                let a = sv.amplitude(row);
                sv.amplitudes()[cols].iter().map(|b| a * b.conj()).collect()
            }
            QuantumRegister::Mixed(dm) => dm.row(row)[cols].to_vec(),
        })
    }

    fn purity(&self, state: &QuantumRegister) -> f64 {
        state.purity()
    }
}
