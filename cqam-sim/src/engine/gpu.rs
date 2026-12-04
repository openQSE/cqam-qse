//! The wgpu state engine: states live on a GPU, in f32, df64 or native f64
//! ([`cqam_engine::gpu`]).
//!
//! States are created with the simulator's own constructors and then
//! uploaded, so creation validates exactly as [`CpuEngine`] does; from then
//! on everything runs on the device, and only reductions and reads come
//! back.

use super::CpuEngine;
use crate::complex::C64;
use crate::constants::{MAX_QUBITS, MAX_SV_QUBITS};
use crate::density_matrix::DensityMatrix;
use crate::quantum_register::QuantumRegister;
use cqam_core::error::CqamError;
use cqam_core::instruction::DistId;
use cqam_core::quantum_backend::{DIST_FLOOR, check_basis_index, check_basis_range};
use cqam_core::register::{DeviceDist, DistributionSource};
use cqam_core::sampling::pick;
use cqam_engine::engine::{Capabilities, Precision, StateEngine};
use cqam_engine::gpu::{Gpu, GpuVec, Layout, PROBABILITY_BLOCK};
use cqam_engine::prim::Prim;
use std::ops::Range;
use std::sync::Arc;

/// The GPU engine. Clones share the device.
///
/// It computes at one [`Precision`]: f32 (the default), df64 (double
/// precision emulated with pairs of f32, on every adapter) or native f64
/// (adapters with `SHADER_F64`; not Metal). df64 costs about twice the
/// memory of f32, so registers one qubit smaller (half the qubits for
/// mixed states) fit, and several times the arithmetic.
///
/// Probabilities match the CPU's to the rounding of the precision:
/// measurement and trajectory draws compare the same uniform number against
/// them, so a seed gives the same outcomes except when a draw falls within
/// rounding of a boundary.
///
/// Where an exact probability is zero, f32 leaves rounding noise: about
/// 1e-12 per outcome for a pure state and 1e-7 for a mixed one after a few
/// hundred kernels; df64 leaves about 1e-15 for a mixed state and far less
/// for a pure one. A distribution (`qobserve` in dist mode) keeps every
/// outcome down to 1e-15 on every engine, so it can list such outcomes,
/// with negligible total probability. No
/// higher floor would do: real probabilities can be as small (the tails of
/// a 16-qubit Fourier transform lie near 1e-11, and this engine computes
/// them correctly), and dropping them changes statistics such as the
/// variance.
#[derive(Debug, Clone)]
pub struct WgpuEngine {
    gpu: Arc<Gpu>,
}

impl WgpuEngine {
    /// An engine on the default (high-performance) adapter, in f32; an
    /// error if there is none.
    pub fn new() -> Result<Self, CqamError> {
        Self::with_precision(Precision::F32)
    }

    /// An engine on the default (high-performance) adapter at `precision`;
    /// an error if there is none, or for `F64` if it has no native f64.
    pub fn with_precision(precision: Precision) -> Result<Self, CqamError> {
        Ok(Self { gpu: Arc::new(Gpu::with_precision(precision)?) })
    }

    /// The device.
    pub fn gpu(&self) -> &Gpu {
        &self.gpu
    }

    fn max_pure(&self) -> u8 {
        self.gpu.max_bits().min(MAX_SV_QUBITS as u32) as u8
    }

    fn max_mixed(&self) -> u8 {
        (self.gpu.max_bits() / 2).min(MAX_QUBITS as u32) as u8
    }

    /// Fail unless the device holds a register of this size.
    fn check_size(&self, num_qubits: u8, mixed: bool) -> Result<(), CqamError> {
        let max = if mixed { self.max_mixed() } else { self.max_pure() };
        if num_qubits > max {
            return Err(CqamError::QubitLimitExceeded {
                instruction: format!("GPU {} state", if mixed { "mixed" } else { "pure" }),
                required: num_qubits,
                max,
            });
        }
        Ok(())
    }

    fn upload(&self, qr: &QuantumRegister) -> Result<GpuState, CqamError> {
        let (data, mixed) = match qr {
            QuantumRegister::Pure(sv) => (sv.amplitudes(), false),
            QuantumRegister::Mixed(dm) => (dm.data(), true),
        };
        self.check_size(qr.num_qubits(), mixed)?;
        Ok(GpuState { vec: self.gpu.upload(data)?, num_qubits: qr.num_qubits(), mixed })
    }

    /// A density-matrix copy of `state`.
    fn as_mixed(&self, state: &GpuState) -> Result<GpuVec, CqamError> {
        if state.mixed {
            self.gpu.duplicate(&state.vec)
        } else {
            self.check_size(state.num_qubits, true)?;
            self.gpu.promote(&state.vec)
        }
    }
}

/// A register on the device.
#[derive(Debug)]
pub struct GpuState {
    vec: GpuVec,
    num_qubits: u8,
    mixed: bool,
}

impl GpuState {
    fn layout(&self) -> Layout {
        Layout { num_qubits: self.num_qubits, mixed: self.mixed }
    }

    fn dim(&self) -> usize {
        1 << self.num_qubits
    }
}

fn mismatch(instruction: &str, detail: String) -> CqamError {
    CqamError::TypeMismatch { instruction: instruction.to_string(), detail }
}

impl StateEngine for WgpuEngine {
    type State = GpuState;

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            name: format!("wgpu: {}", self.gpu.name()),
            precision: self.gpu.precision(),
            max_pure_qubits: self.max_pure(),
            max_mixed_qubits: self.max_mixed(),
        }
    }

    fn flush(&self) -> Result<(), CqamError> {
        self.gpu.flush()
    }

    fn prepare(&self, dist: DistId, num_qubits: u8, mixed: bool) -> Result<GpuState, CqamError> {
        let qubits = if dist == DistId::Bell { 2 } else { num_qubits };
        self.check_size(qubits, mixed)?;
        self.upload(&CpuEngine.prepare(dist, num_qubits, mixed)?)
    }

    fn prepare_amplitudes(&self, amplitudes: Vec<C64>) -> Result<GpuState, CqamError> {
        self.upload(&QuantumRegister::from_amplitudes(amplitudes)?)
    }

    fn prepare_mixture(&self, ensemble: &[(f64, &[C64])]) -> Result<GpuState, CqamError> {
        self.upload(&QuantumRegister::Mixed(DensityMatrix::from_mixture(ensemble)?))
    }

    fn duplicate(&self, state: &GpuState) -> Result<GpuState, CqamError> {
        Ok(GpuState {
            vec: self.gpu.duplicate(&state.vec)?,
            num_qubits: state.num_qubits,
            mixed: state.mixed,
        })
    }

    fn num_qubits(&self, state: &GpuState) -> u8 {
        state.num_qubits
    }

    fn is_mixed(&self, state: &GpuState) -> bool {
        state.mixed
    }

    fn promote(&self, state: &mut GpuState) -> Result<(), CqamError> {
        if state.mixed {
            return Ok(());
        }
        // The CPU's limit first, with its error.
        if state.num_qubits > MAX_QUBITS {
            return Err(CqamError::QubitLimitExceeded {
                instruction: "DensityMatrix::from_statevector".to_string(),
                required: state.num_qubits,
                max: MAX_QUBITS,
            });
        }
        state.vec = self.as_mixed(state)?;
        state.mixed = true;
        Ok(())
    }

    fn apply(&self, state: &mut GpuState, prims: &[Prim]) -> Result<(), CqamError> {
        for prim in prims {
            prim.validate(state.num_qubits)?;
            if !state.mixed && matches!(prim, Prim::Channel { .. }) {
                return Err(mismatch("engine", "a channel needs a mixed state".to_string()));
            }
        }
        let layout = state.layout();
        self.gpu.apply(&mut state.vec, layout, prims);
        Ok(())
    }

    fn sample_channel(
        &self,
        state: &mut GpuState,
        channel: &Prim,
        r: f64,
    ) -> Result<(), CqamError> {
        channel.validate(state.num_qubits)?;
        let (targets, kraus) = match channel {
            Prim::Channel { targets, kraus } if targets.len() <= 2 && !state.mixed => {
                (targets, kraus)
            }
            _ => {
                return Err(mismatch(
                    "engine",
                    "trajectories sample one- or two-qubit channels on pure states".to_string(),
                ));
            }
        };
        let layout = state.layout();
        let positions: Vec<u32> = targets.iter().map(|&q| layout.row(q)).collect();
        let d = 1usize << targets.len();
        // p_k = |K_k psi|^2 = <psi| K_k^dagger K_k |psi>.
        let mut weights = Vec::with_capacity(kraus.len());
        for k in kraus {
            let g: Vec<C64> = (0..d * d)
                .map(|rc| {
                    let (r, c) = (rc / d, rc % d);
                    (0..d).fold(C64::ZERO, |acc, j| acc + k[j * d + r].conj() * k[j * d + c])
                })
                .collect();
            weights.push(self.gpu.quad_form(&state.vec, &positions, &g)?.max(0.0));
        }
        // The CPU's rule, on weights normalised against rounding drift.
        let total: f64 = weights.iter().sum();
        let selected = pick(weights.iter().map(|p| p / total), r)
            .unwrap_or_else(|| weights.iter().rposition(|&p| p > 0.0).unwrap_or(weights.len() - 1));
        let w = weights[selected];
        let scale = if w > 0.0 { 1.0 / w.sqrt() } else { 1.0 };
        let m: Vec<C64> = kraus[selected].iter().map(|z| z.scale(scale)).collect();
        self.gpu.apply_matrix(&mut state.vec, &positions, &m);
        Ok(())
    }

    fn measure(&self, state: &mut GpuState, qubit: u8, r: f64) -> Result<u8, CqamError> {
        check_basis_index(qubit as usize, state.num_qubits as usize)?;
        let n = state.num_qubits;
        let layout = state.layout();
        // The qubit's bit in a basis index (a row index of a density matrix).
        let mask = 1u64 << (n - 1 - qubit);
        let (s0, s1) = if state.mixed {
            let s0 = self.gpu.diag_sum(&state.vec, n, mask, 0)?;
            (s0, self.gpu.diag_sum(&state.vec, n, mask, mask)?)
        } else {
            let s0 = self.gpu.norm_sq_sum(&state.vec, mask, 0)?;
            (s0, self.gpu.norm_sq_sum(&state.vec, mask, mask)?)
        };
        let total = s0 + s1;
        let p0 = if total > 0.0 { (s0 / total).clamp(0.0, 1.0) } else { 0.0 };
        let outcome: u8 = if r < p0 { 0 } else { 1 };
        let kept = if outcome == 0 { s0 } else { s1 };
        let (row, col, scale) = if state.mixed {
            let scale = if kept > 1e-30 { 1.0 / kept } else { 1.0 };
            (layout.row(qubit), Some(layout.col(qubit)), scale)
        } else {
            let scale = if kept > 1e-30 { 1.0 / kept.sqrt() } else { 1.0 };
            (layout.row(qubit), None, scale)
        };
        self.gpu.collapse(&mut state.vec, row, col, outcome, scale);
        Ok(outcome)
    }

    fn tensor(&self, a: &GpuState, b: &GpuState) -> Result<GpuState, CqamError> {
        let num_qubits = a.num_qubits + b.num_qubits;
        if !a.mixed && !b.mixed {
            if num_qubits > MAX_SV_QUBITS {
                return Err(CqamError::QubitLimitExceeded {
                    instruction: "Statevector::tensor_product".to_string(),
                    required: num_qubits,
                    max: MAX_SV_QUBITS,
                });
            }
            self.check_size(num_qubits, false)?;
            let vec = self.gpu.tensor(&a.vec, &b.vec, None)?;
            return Ok(GpuState { vec, num_qubits, mixed: false });
        }
        if num_qubits > MAX_QUBITS {
            return Err(CqamError::QubitLimitExceeded {
                instruction: "QTENSOR".to_string(),
                required: num_qubits,
                max: MAX_QUBITS,
            });
        }
        self.check_size(num_qubits, true)?;
        let (ra, rb) = (self.as_mixed(a)?, self.as_mixed(b)?);
        let vec = self.gpu.tensor(&ra, &rb, Some((a.num_qubits, b.num_qubits)))?;
        Ok(GpuState { vec, num_qubits, mixed: true })
    }

    fn partial_trace(&self, state: &GpuState, keep: u8) -> Result<GpuState, CqamError> {
        let n = state.num_qubits;
        let instruction = if state.mixed {
            "DensityMatrix::partial_trace_b"
        } else {
            "Statevector::partial_trace_b"
        };
        if keep == 0 || keep >= n {
            return Err(mismatch(
                instruction,
                format!("num_qubits_a must be 1..{}, got {}", n, keep),
            ));
        }
        if keep > MAX_QUBITS {
            return Err(CqamError::QubitLimitExceeded {
                instruction: instruction.to_string(),
                required: keep,
                max: MAX_QUBITS,
            });
        }
        self.check_size(keep, true)?;
        let vec = self.gpu.partial_trace(&state.vec, n, keep, state.mixed)?;
        Ok(GpuState { vec, num_qubits: keep, mixed: true })
    }

    fn probabilities(&self, state: &GpuState, range: Range<usize>) -> Result<Vec<f64>, CqamError> {
        check_basis_range(&range, state.dim())?;
        Ok(if state.mixed {
            self.gpu.diagonal(&state.vec, state.num_qubits, range)?.iter().map(|z| z.0).collect()
        } else {
            self.gpu.download(&state.vec, range)?.iter().map(|z| z.norm_sq()).collect()
        })
    }

    /// Sums blocks of probabilities on the device, then reads only the
    /// block the draw falls in.
    fn sample(&self, state: &GpuState, r: f64) -> Result<u64, CqamError> {
        let blocks = self.gpu.probability_blocks(&state.vec, state.num_qubits, state.mixed)?;
        let total: f64 = blocks.iter().sum();
        let dim = state.dim();
        if total.is_nan() || total <= 0.0 {
            return Ok(dim as u64 - 1);
        }
        // r against probabilities normalised against rounding drift.
        let target = r * total;
        let mut before = 0.0;
        let mut last = None;
        for (b, &sum) in blocks.iter().enumerate() {
            if sum <= 0.0 {
                continue;
            }
            last = Some((b, before));
            if target < before + sum {
                break;
            }
            before += sum;
        }
        // The block the draw falls in: the last nonzero one if rounding put
        // the target past them all.
        let (b, before) = last.expect("a positive total has a positive block");
        let start = b * PROBABILITY_BLOCK;
        let probs = self.probabilities(state, start..(start + PROBABILITY_BLOCK).min(dim))?;
        let mut cumulative = before;
        for (k, &p) in probs.iter().enumerate() {
            cumulative += p;
            if target < cumulative {
                return Ok((start + k) as u64);
            }
        }
        // The block's own sum rounded differently: its last outcome.
        let k = probs.iter().rposition(|&p| p > 0.0).unwrap_or(probs.len() - 1);
        Ok((start + k) as u64)
    }

    fn keeps_distributions(&self) -> bool {
        true
    }

    fn keep_distribution(&self, state: GpuState) -> Result<DeviceDist, CqamError> {
        Ok(DeviceDist(Arc::new(GpuDistribution { engine: self.clone(), state })))
    }

    fn amplitudes(&self, state: &GpuState, range: Range<usize>) -> Result<Vec<C64>, CqamError> {
        check_basis_range(&range, state.dim())?;
        if state.mixed {
            // Rounding can leave a zero probability slightly negative.
            let diag = self.gpu.diagonal(&state.vec, state.num_qubits, range)?;
            Ok(diag.iter().map(|z| C64(z.0.max(0.0).sqrt(), 0.0)).collect())
        } else {
            self.gpu.download(&state.vec, range)
        }
    }

    fn row(&self, state: &GpuState, row: usize, cols: Range<usize>) -> Result<Vec<C64>, CqamError> {
        let dim = state.dim();
        check_basis_index(row, dim)?;
        check_basis_range(&cols, dim)?;
        if state.mixed {
            self.gpu.download(&state.vec, row * dim + cols.start..row * dim + cols.end)
        } else {
            let a = self.gpu.download(&state.vec, row..row + 1)?[0];
            Ok(self.gpu.download(&state.vec, cols)?.iter().map(|b| a * b.conj()).collect())
        }
    }

    fn purity(&self, state: &GpuState) -> f64 {
        if state.mixed {
            self.gpu.norm_sq_sum(&state.vec, 0, 0).expect("the GPU could not compute a purity")
        } else {
            1.0
        }
    }
}

/// An observed register's distribution, left on the device: its state, which
/// QOBSERVE consumed.
struct GpuDistribution {
    engine: WgpuEngine,
    state: GpuState,
}

impl std::fmt::Debug for GpuDistribution {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let kind = if self.state.mixed { "mixed" } else { "pure" };
        write!(f, "GpuDistribution({} qubits, {})", self.state.num_qubits, kind)
    }
}

impl DistributionSource for GpuDistribution {
    fn read(&self) -> Result<Vec<(u64, f64)>, CqamError> {
        let probs = self.engine.probabilities(&self.state, 0..self.state.dim())?;
        Ok(probs
            .into_iter()
            .enumerate()
            .filter(|&(_, p)| p >= DIST_FLOOR)
            .map(|(k, p)| (k as u64, p))
            .collect())
    }

    fn mean(&self) -> Result<f64, CqamError> {
        let s = &self.state;
        self.engine.gpu.index_moment(&s.vec, s.num_qubits, s.mixed, 0.0, 1)
    }

    fn variance(&self, mean: f64) -> Result<f64, CqamError> {
        let s = &self.state;
        self.engine.gpu.index_moment(&s.vec, s.num_qubits, s.mixed, mean, 2)
    }

    fn mode(&self) -> Result<u64, CqamError> {
        let s = &self.state;
        self.engine.gpu.argmax(&s.vec, s.num_qubits, s.mixed)
    }

    fn sample(&self, r: f64) -> Result<u64, CqamError> {
        self.engine.sample(&self.state, r)
    }
}
