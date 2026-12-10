//! Backend-agnostic quantum execution interface.
//!
//! Defines the `QuantumBackend` trait and associated types (`QRegHandle`,
//! `QOpResult`, `ObserveResult`, `MeasResult`, `KernelParams`) that allow
//! the CQAM VM to execute quantum instructions without depending on a
//! specific simulation implementation.
//!
//! The concrete `SimulationBackend` lives in `cqam-sim`; future backends
//! (QPU, cloud, etc.) will also implement this trait.

use crate::circuit_ir::{Gate1q, Gate2q};
use crate::complex::C64;
use crate::config::DecoherenceMonitor;
use crate::error::CqamError;
use crate::instruction::{DistId, KernelId, ObserveMode};
use crate::register::DeviceDist;
use std::ops::Range;

/// The smallest probability a distribution lists ([`ObserveResult::Dist`]):
/// below it, an outcome is rounding noise.
pub const DIST_FLOOR: f64 = 1e-15;

// =============================================================================
// Handle type
// =============================================================================

/// Opaque handle to a quantum register managed by the backend.
///
/// The VM stores these in Q0-Q7 and QMEM slots. The backend maps
/// handles to its internal state representation (DensityMatrix,
/// circuit, cloud job, etc.).
///
/// Handles are Copy + Clone + Eq so they can be stored in arrays
/// and compared. The backend is responsible for reference counting
/// or copy-on-write semantics when a handle is cloned (QStore copies
/// a Q register into QMEM; both the register and the QMEM slot
/// must hold independent copies).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct QRegHandle(pub u64);

// =============================================================================
// Result types
// =============================================================================

/// Metadata returned by backend operations that produce a new quantum state.
///
/// The VM uses `purity` and `jumps` to drive PSW decoherence flags and
/// fidelity interrupts. `num_qubits` is informational.
#[derive(Debug, Clone)]
pub struct QOpResult {
    /// Purity Tr(rho^2) of the resulting state.
    pub purity: f64,
    /// Number of qubits in the resulting state.
    pub num_qubits: u8,
    /// The quantum jumps (error events) in the state's sampled trajectory
    /// since it was prepared, when it is one (a simulator's trajectory noise
    /// method, whose states stay pure); `None` when there is no such
    /// record: no noise, the density-matrix method, a QPU.
    pub jumps: Option<u64>,
    /// The estimated success probability of the state since it was
    /// prepared, from the backend's calibration (a simulator's noise
    /// model): the product of each noise event's chance of no error.
    /// `None` without calibration.
    pub esp: Option<f64>,
}

impl QOpResult {
    /// What the decoherence monitors read on the state.
    pub fn readings(&self) -> MonitorReadings {
        MonitorReadings { purity: self.purity, jumps: self.jumps, esp: self.esp }
    }
}

/// What the decoherence monitors read on the state an operation left.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MonitorReadings {
    /// Its purity Tr(rho^2).
    pub purity: f64,
    /// Its trajectory's quantum jumps since preparation, if recorded.
    pub jumps: Option<u64>,
    /// Its estimated success probability, if the backend has calibration.
    pub esp: Option<f64>,
}

impl MonitorReadings {
    /// The reading of `monitor`, in [0, 1], 1 when it sees no sign of
    /// error: for [`Ideal`](DecoherenceMonitor::Ideal) the purity, or 0
    /// once the trajectory has jumped; for
    /// [`Predicted`](DecoherenceMonitor::Predicted) the estimated success
    /// probability, `None` without calibration. (Whether the purity is
    /// one at all is the backend's to say:
    /// [`QuantumBackend::reports_purity`].)
    pub fn reading(&self, monitor: DecoherenceMonitor) -> Option<f64> {
        match monitor {
            DecoherenceMonitor::Ideal if self.jumps.is_some_and(|n| n > 0) => Some(0.0),
            DecoherenceMonitor::Ideal => Some(self.purity),
            DecoherenceMonitor::Predicted => self.esp,
        }
    }
}

/// Result of a quantum observation (QOBSERVE).
///
/// The VM converts these into `HybridValue` for the hybrid register file.
#[derive(Debug, Clone)]
pub enum ObserveResult {
    /// Full probability distribution: Vec of (basis_state_index, probability)
    /// with entries below [`DIST_FLOOR`] filtered out.
    Dist(Vec<(u64, f64)>),
    /// The same distribution, left on the device that computed it.
    DeviceDist(DeviceDist),
    /// Single probability value (for PROB mode).
    Prob(f64),
    /// Sampled measurement outcome (for SAMPLE mode).
    Sample(i64),
}

/// The qubits of an `n`-qubit register that a parity mask selects (bit i:
/// qubit i), in increasing order. An empty mask selects nothing to measure,
/// and a bit past the register a qubit that is not there: both are errors
/// of `instruction`.
pub fn parity_qubits(mask: u64, n: u8, instruction: &str) -> Result<Vec<u8>, CqamError> {
    if mask == 0 {
        return Err(CqamError::TypeMismatch {
            instruction: instruction.to_string(),
            detail: "the mask selects no qubit, so there is no parity to measure".to_string(),
        });
    }
    let highest = 63 - mask.leading_zeros() as usize;
    if highest >= usize::from(n) {
        return Err(CqamError::QuantumIndexOutOfRange {
            instruction: instruction.to_string(),
            index: highest,
            limit: usize::from(n),
        });
    }
    Ok((0..n).filter(|&q| (mask >> q) & 1 == 1).collect())
}

/// Result of a single-qubit measurement (QMEAS) or a parity measurement
/// (QMEASP).
#[derive(Debug, Clone)]
pub struct MeasResult {
    /// Measurement outcome: 0 or 1.
    pub outcome: u8,
    /// Purity of the post-measurement state.
    pub purity: f64,
    /// The post-measurement state's jump record, as in
    /// [`QOpResult::jumps`].
    pub jumps: Option<u64>,
    /// The post-measurement state's estimated success probability, its
    /// readout included, as in [`QOpResult::esp`].
    pub esp: Option<f64>,
}

impl MeasResult {
    /// What the decoherence monitors read on the post-measurement state.
    pub fn readings(&self) -> MonitorReadings {
        MonitorReadings { purity: self.purity, jumps: self.jumps, esp: self.esp }
    }
}

// =============================================================================
// Kernel parameters
// =============================================================================

/// Classical parameters for kernel application.
///
/// Each variant carries the context values extracted from the instruction's
/// register operands. The backend interprets these based on the KernelId.
#[derive(Debug, Clone)]
pub enum KernelParams {
    /// Integer context from R-file (QKERNEL).
    /// Also carries CMEM data that was pre-read by the VM for kernels
    /// that need memory access (GroverIter multi-target, ControlledU,
    /// DiagonalUnitary, Permutation).
    Int {
        param0: i64,
        param1: i64,
        /// `R[ctx2]`, for `qkernel diag` and `qkernel perm` with a range:
        /// the first qubit their table acts on. `None` without one.
        param2: Option<i64>,
        /// Pre-read CMEM data for kernels that need it.
        /// Empty for kernels that don't access CMEM.
        cmem_data: Vec<i64>,
    },
    /// Float context from F-file (QKERNELF).
    Float { param0: f64, param1: f64 },
    /// Complex context from Z-file (QKERNELZ).
    Complex { param0: C64, param1: C64 },
}

// =============================================================================
// Register operations
// =============================================================================

/// One state-changing operation on a register, for
/// [`QuantumBackend::apply`] and [`QuantumBackend::apply_in_place`].
///
/// Gates are structured ([`Gate1q`], [`Gate2q`]), so a backend that has its
/// own gate set (a circuit compiler, a GPU kernel per gate) need not recover
/// them from matrices; `Custom` carries any other unitary.
#[derive(Debug, Clone)]
pub enum RegisterOp<'a> {
    /// A named kernel ([`QuantumBackend::apply_kernel`]).
    Kernel { kernel: KernelId, params: &'a KernelParams },
    /// A gate on one qubit ([`QuantumBackend::apply_single_gate`]).
    SingleGate { qubit: u8, gate: Gate1q },
    /// A gate on two qubits ([`QuantumBackend::apply_two_qubit_gate`]);
    /// `qubit_a` is the first (the control of Cx and Cz).
    TwoQubitGate { qubit_a: u8, qubit_b: u8, gate: Gate2q },
    /// A `dim` x `dim` unitary on the whole register
    /// ([`QuantumBackend::apply_custom_unitary`]).
    CustomUnitary { unitary: &'a [C64], dim: usize },
    /// `gate` on `qubit`, on the shots where the outcome of the mid-circuit
    /// measurement in postselection slot `slot` read 1, inside the circuit
    /// (a dynamic circuit). Only a backend that
    /// [`can_condition`](QuantumBackend::can_condition) on the slot takes
    /// it.
    Conditioned { slot: u8, qubit: u8, gate: Gate1q },
}

// =============================================================================
// Trait definition
// =============================================================================

/// Backend-agnostic quantum execution interface.
///
/// The VM calls these methods to execute quantum instructions. The backend
/// owns all quantum state internally and exposes it through opaque handles.
///
/// # Lifetime and ownership
///
/// The backend is created once at VM startup and passed by `&mut` to the
/// executor. It is NOT stored inside ExecutionContext -- it is a separate
/// parameter to execute_qop, which avoids borrow conflicts with ctx fields.
///
/// # Error convention
///
/// All fallible operations return `Result<_, CqamError>`. The backend should
/// use CqamError::TypeMismatch for validation failures and
/// CqamError::QubitLimitExceeded for resource limits.
pub trait QuantumBackend: Send {
    // =========================================================================
    // State preparation
    // =========================================================================

    /// Prepare a new quantum register with the given distribution and qubit count.
    ///
    /// Maps to: QPREP, QPREPR, QPREPN
    fn prep(
        &mut self,
        dist: DistId,
        num_qubits: u8,
        force_mixed: bool,
    ) -> Result<(QRegHandle, QOpResult), CqamError>;

    /// Prepare a quantum register from explicit amplitude data.
    ///
    /// Maps to: QENCODE
    /// The amplitudes are (re, im) pairs. The backend must normalize.
    fn prep_from_amplitudes(
        &mut self,
        amplitudes: &[C64],
    ) -> Result<(QRegHandle, QOpResult), CqamError>;

    /// Prepare a mixed state from a weighted ensemble of statevectors.
    ///
    /// Maps to: QMIXED
    /// Each entry is (weight, amplitudes). The backend constructs
    /// rho = sum_i w_i |psi_i><psi_i|.
    fn prep_mixed(
        &mut self,
        ensemble: &[(f64, &[C64])],
    ) -> Result<(QRegHandle, QOpResult), CqamError>;

    // =========================================================================
    // Kernel / gate application
    // =========================================================================

    /// Apply a named kernel to a quantum register.
    ///
    /// Maps to: QKERNEL, QKERNELF, QKERNELZ
    ///
    /// `params` carries the classical context that parameterizes the kernel.
    /// The interpretation depends on the kernel ID (see KernelParams).
    ///
    /// Returns a NEW handle (the source handle remains valid and unchanged --
    /// the VM is responsible for overwriting the destination slot).
    fn apply_kernel(
        &mut self,
        handle: QRegHandle,
        kernel: KernelId,
        params: &KernelParams,
    ) -> Result<(QRegHandle, QOpResult), CqamError>;

    /// Apply a single-qubit gate (2x2 unitary) to a specific qubit.
    ///
    /// Maps to: QHADM, QFLIP, QPHASE, QROT (called per-qubit in a mask loop)
    /// The gate is a flat [(f64,f64); 4] in row-major order.
    fn apply_single_gate(
        &mut self,
        handle: QRegHandle,
        target_qubit: u8,
        gate: &[C64; 4],
    ) -> Result<(QRegHandle, QOpResult), CqamError>;

    /// Apply a two-qubit gate (4x4 unitary) to specific qubit pair.
    ///
    /// Maps to: QCNOT, QCZ, QSWAP
    fn apply_two_qubit_gate(
        &mut self,
        handle: QRegHandle,
        qubit_a: u8,
        qubit_b: u8,
        gate: &[C64; 16],
    ) -> Result<(QRegHandle, QOpResult), CqamError>;

    /// Apply a full-register custom unitary matrix.
    ///
    /// Maps to: QCUSTOM
    /// The unitary is a dim x dim matrix in row-major order as (re, im) pairs.
    /// The backend should validate unitarity.
    fn apply_custom_unitary(
        &mut self,
        handle: QRegHandle,
        unitary: &[C64],
        dim: usize,
    ) -> Result<(QRegHandle, QOpResult), CqamError>;

    /// Apply one operation, returning a new handle as the method for that
    /// operation does; the source handle remains valid.
    fn apply(
        &mut self,
        handle: QRegHandle,
        op: &RegisterOp<'_>,
    ) -> Result<(QRegHandle, QOpResult), CqamError> {
        match op {
            RegisterOp::Kernel { kernel, params } => self.apply_kernel(handle, *kernel, params),
            RegisterOp::SingleGate { qubit, gate } => {
                self.apply_single_gate(handle, *qubit, &gate.try_matrix()?)
            }
            RegisterOp::TwoQubitGate { qubit_a, qubit_b, gate } => {
                self.apply_two_qubit_gate(handle, *qubit_a, *qubit_b, &gate.matrix())
            }
            RegisterOp::CustomUnitary { unitary, dim } => {
                self.apply_custom_unitary(handle, unitary, *dim)
            }
            RegisterOp::Conditioned { .. } => Err(CqamError::QpuUnsupportedOperation {
                operation: "conditioned gate".to_string(),
                detail: "this backend runs no dynamic circuits".to_string(),
            }),
        }
    }

    /// Apply `ops` in order to the register `handle`, which then holds the
    /// result. The VM calls this when an instruction writes back to its
    /// source register, so a backend can update the state in place rather
    /// than copying it for every operation.
    ///
    /// If an operation fails, the register holds the state left by the
    /// operations before it, and the error is returned. With no operations
    /// the state is unchanged and its metadata is returned; a backend that
    /// cannot inspect purity (a circuit backend) reports 1.0, as its
    /// operations do.
    ///
    /// The default applies each operation with [`Self::apply`], releases the
    /// intermediate states, and moves the last into `handle` with
    /// [`Self::replace_state`].
    fn apply_in_place(
        &mut self,
        handle: QRegHandle,
        ops: &[RegisterOp<'_>],
    ) -> Result<QOpResult, CqamError> {
        let mut current = handle;
        let mut last = None;
        let mut failure = None;
        for op in ops {
            match self.apply(current, op) {
                Ok((next, result)) => {
                    if current != handle {
                        self.release(current);
                    }
                    current = next;
                    last = Some(result);
                }
                Err(err) => {
                    failure = Some(err);
                    break;
                }
            }
        }
        if current != handle {
            self.replace_state(handle, current)?;
        }
        if let Some(err) = failure {
            return Err(err);
        }
        match last {
            Some(result) => Ok(result),
            None => {
                let num_qubits = self.num_qubits(handle)?;
                // A zero mask (QFLIP, QHADM) applies nothing; on a circuit
                // backend it must not fail for want of a state to inspect.
                let purity = match self.purity(handle) {
                    Err(CqamError::QpuUnsupportedOperation { .. }) => 1.0,
                    other => other?,
                };
                Ok(QOpResult { purity, num_qubits, jumps: None, esp: self.esp(handle) })
            }
        }
    }

    // =========================================================================
    // Observation / measurement
    // =========================================================================

    /// Destructively observe a quantum register.
    ///
    /// Maps to: QOBSERVE
    /// After observation, the handle is invalidated (the backend may free
    /// the underlying state). The VM must not use it again.
    fn observe(
        &mut self,
        handle: QRegHandle,
        mode: ObserveMode,
        ctx0: usize,
        ctx1: usize,
    ) -> Result<ObserveResult, CqamError>;

    /// Measure a single qubit (projective measurement with collapse).
    ///
    /// Maps to: QMEAS
    /// Returns the measurement outcome and a new handle for the
    /// post-measurement state. The old handle is invalidated. Under a noise
    /// model with readout error the reported outcome may differ from the
    /// one the state collapsed to.
    fn measure_qubit(
        &mut self,
        handle: QRegHandle,
        target_qubit: u8,
    ) -> Result<(QRegHandle, MeasResult), CqamError>;

    /// Measure the joint parity of the qubits `mask` selects (bit i: qubit
    /// i): the projective measurement {(I + Z_m)/2, (I - Z_m)/2}, outcome
    /// 0 for even parity. Like [`Self::measure_qubit`] it returns a new
    /// handle for the post-measurement state and invalidates the old one.
    ///
    /// Maps to: QMEASP
    /// The default is what a device without native parity measurement runs,
    /// with no ancilla: CNOTs from the other selected qubits onto the
    /// highest one gather the parity there, that qubit is measured, and the
    /// same CNOTs undo the gathering. For k qubits, 2(k - 1) CNOTs and one
    /// readout, each with its error. A backend that can project exactly
    /// overrides it.
    fn measure_parity(
        &mut self,
        handle: QRegHandle,
        mask: u64,
    ) -> Result<(QRegHandle, MeasResult), CqamError> {
        let qubits = parity_qubits(mask, self.num_qubits(handle)?, "QMEASP")?;
        let (&target, others) = qubits.split_last().expect("parity_qubits selects some qubit");
        let ladder: Vec<RegisterOp<'_>> = others
            .iter()
            .map(|&c| RegisterOp::TwoQubitGate { qubit_a: c, qubit_b: target, gate: Gate2q::Cx })
            .collect();
        // Each step's handle replaces the one before; `handle` itself is
        // released only once the measurement has consumed its successor.
        let mut current = handle;
        for op in &ladder {
            let (next, _) = self.apply(current, op)?;
            if current != handle {
                self.release(current);
            }
            current = next;
        }
        let (measured, mut result) = self.measure_qubit(current, target)?;
        if current != handle {
            self.release(handle);
        }
        current = measured;
        for op in &ladder {
            let (next, after) = self.apply(current, op)?;
            self.release(current);
            current = next;
            (result.purity, result.jumps, result.esp) = (after.purity, after.jumps, after.esp);
        }
        Ok((current, result))
    }

    // =========================================================================
    // Composite operations
    // =========================================================================

    /// Tensor product of two quantum registers.
    ///
    /// Maps to: QTENSOR
    /// Both source handles are consumed (invalidated) if it succeeds; on
    /// error they remain valid.
    /// Returns a new handle for the combined register.
    fn tensor_product(
        &mut self,
        handle_a: QRegHandle,
        handle_b: QRegHandle,
    ) -> Result<(QRegHandle, QOpResult), CqamError>;

    /// Partial trace over subsystem B.
    ///
    /// Maps to: QPTRACE
    /// The source handle remains valid (non-destructive).
    /// Returns a new handle for the reduced state of subsystem A.
    fn partial_trace(
        &mut self,
        handle: QRegHandle,
        num_qubits_a: u8,
    ) -> Result<(QRegHandle, QOpResult), CqamError>;

    /// Reset a single qubit to |0> (measure + conditional X).
    ///
    /// Maps to: QRESET
    /// The source handle is consumed. Returns a new handle.
    fn reset_qubit(
        &mut self,
        handle: QRegHandle,
        target_qubit: u8,
    ) -> Result<(QRegHandle, QOpResult), CqamError>;

    /// Prepare a product state on an existing zero-state register.
    ///
    /// Maps to: QPREPS, QPREPSM
    /// Each qubit i is independently rotated from |0> to alpha_i|0> + beta_i|1>.
    /// The amplitudes MUST be pre-normalized by the caller (the VM handles
    /// normalization and zero-checks before calling this method).
    ///
    /// Returns a NEW handle; the source handle is consumed.
    fn prep_product_state(
        &mut self,
        handle: QRegHandle,
        amplitudes: &[(C64, C64)],
    ) -> Result<(QRegHandle, QOpResult), CqamError> {
        let _ = (handle, amplitudes);
        Err(CqamError::QpuUnsupportedOperation {
            operation: "QPREPS/QPREPSM".to_string(),
            detail: "prep_product_state not implemented for this backend".to_string(),
        })
    }

    // =========================================================================
    // Handle lifecycle
    // =========================================================================

    /// Apply teleportation noise to a quantum state after QSTORE/QLOAD transfer.
    /// Default: no-op (perfect teleportation with ideal Bell pairs).
    fn apply_teleportation_noise(&mut self, handle: QRegHandle) -> Result<(), CqamError> {
        let _ = handle;
        Ok(())
    }

    /// The qubits of the state under `handle` whose erasure (a leak out of
    /// the qubit space) the device heralded since its preparation, bit q
    /// for qubit q; a reset qubit's herald is spent. Default: an error, a
    /// backend that reports no heralds.
    fn heralded_erasures(&self, _handle: QRegHandle) -> Result<u64, CqamError> {
        Err(CqamError::QpuUnsupportedOperation {
            operation: "erasure heralds".to_string(),
            detail: "this backend reports none".to_string(),
        })
    }

    /// Share a Bell pair for a teleportation (`qstore`, `qload`): the
    /// attempts it took, each costing a pair, until one succeeded (a
    /// heralded event, as photonic fusion is). Default: 1.
    fn share_bell_pair(&mut self) -> Result<u32, CqamError> {
        Ok(1)
    }

    /// `qstore` put the state under `handle` in quantum memory (QMEM): it
    /// decays from now as the memory does, not as the processor's idle
    /// qubits ([`wait`](Self::wait) passes it by). Default: nothing.
    fn store_in_memory(&mut self, _handle: QRegHandle) -> Result<(), CqamError> {
        Ok(())
    }

    /// `qload` takes the state under `handle` out of quantum memory: it
    /// decays for its whole stay there, as the memory does. Default:
    /// nothing, an ideal memory.
    fn load_from_memory(&mut self, _handle: QRegHandle) -> Result<(), CqamError> {
        Ok(())
    }

    /// Clone a handle's quantum state, producing an independent copy.
    ///
    /// Maps to: QLOAD (clone QMEM slot into Q register),
    ///          QSTORE (clone Q register into QMEM slot)
    ///
    /// The original handle remains valid. The new handle refers to an
    /// independent copy of the quantum state.
    fn clone_state(&mut self, handle: QRegHandle) -> Result<QRegHandle, CqamError>;

    /// Move the state of `src` into `dst`: `dst` then refers to it, its
    /// previous state is freed, and `src` is released.
    fn replace_state(&mut self, dst: QRegHandle, src: QRegHandle) -> Result<(), CqamError>;

    /// Release a handle, freeing the associated quantum state.
    ///
    /// Called when QOBSERVE consumes a register, or when a register
    /// is overwritten. The backend may defer cleanup (e.g., arena GC).
    fn release(&mut self, handle: QRegHandle);

    /// Query the number of qubits for a handle.
    fn num_qubits(&self, handle: QRegHandle) -> Result<u8, CqamError>;

    /// Query the Hilbert space dimension for a handle.
    fn dimension(&self, handle: QRegHandle) -> Result<usize, CqamError>;

    // =========================================================================
    // Backend capabilities / limits
    // =========================================================================

    /// Maximum number of qubits this backend supports.
    ///
    /// Used by IQCfg, QPrepN, QTensor for limit checks.
    fn max_qubits(&self) -> u8;

    /// Whether a `qmeas` outcome reaches the program while the register's
    /// circuit runs, so the program can act on it (mid-circuit feedback).
    /// A simulator's does. A backend whose outcomes do not returns a
    /// placeholder from [`measure_qubit`](Self::measure_qubit); the VM tags
    /// it unavailable, and a use of it is either postselected (see
    /// [`Self::postselect`]) or stops the program.
    fn mid_circuit_feedback(&self) -> bool {
        true
    }

    /// The postselection slot of the mid-circuit measurement just made (by
    /// [`measure_qubit`](Self::measure_qubit), or the readout of
    /// [`measure_parity`](Self::measure_parity)) on a backend without
    /// mid-circuit feedback: the slot [`Self::postselect`] fixes its
    /// outcome through. `None` if it cannot (the default; or no slot is
    /// left).
    fn measurement_slot(&self) -> Option<u8> {
        None
    }

    /// Fix the outcome of the mid-circuit measurement in `slot` to the
    /// placeholder its [`measure_qubit`](Self::measure_qubit) returned, 0:
    /// the circuit it belongs to keeps only the shots where it read 0, and
    /// the program's results are those of the path that outcome chooses
    /// (the F1 emulation by postselection). `true` again for a slot already
    /// fixed, even once its circuit has run; `false` if its circuit ran
    /// before it was fixed.
    fn postselect(&mut self, _slot: u8) -> Result<bool, CqamError> {
        Ok(false)
    }

    /// The qubit of `handle` that still holds, in the computational basis,
    /// the outcome of the mid-circuit measurement in `slot`: measured, its
    /// circuit not run, and touched since only by gates diagonal on it. A
    /// gate controlled by that qubit acts on every shot as the gate
    /// classically controlled by the outcome would (deferred measurement).
    /// `None` if there is none (the default).
    fn outcome_qubit(&self, _handle: QRegHandle, _slot: u8) -> Option<u8> {
        None
    }

    /// Whether a gate on `handle` can be conditioned, inside its circuit, on
    /// the outcome of the mid-circuit measurement in `slot`
    /// ([`RegisterOp::Conditioned`]): the device runs dynamic circuits, the
    /// measured qubit is one of the register's, and its circuit has not run.
    /// Default false.
    fn can_condition(&self, _handle: QRegHandle, _slot: u8) -> bool {
        false
    }

    /// The shots postselection has kept since the last call, and the shots
    /// the circuits it filtered ran: (kept, run). The VM takes them after
    /// each observation.
    fn take_postselected_shots(&mut self) -> (u64, u64) {
        (0, 0)
    }

    /// The shots behind the latest observation's result, when its
    /// probabilities are the frequencies of shots a device ran (those
    /// postselection kept): `print_hist` divides by them for standard
    /// errors. `None` for exact probabilities, the default. The VM reads
    /// it after each observation.
    fn observed_shots(&self) -> Option<u32> {
        None
    }

    /// Seconds of device time this backend's operations have taken: gates
    /// and mid-circuit readouts, one after another, and waits. Default: 0,
    /// no clock.
    fn clock(&self) -> f64 {
        0.0
    }

    /// Seconds from a mid-circuit readout's end until the controller can
    /// act on its outcome. Default: 0, at once.
    fn feedforward_latency(&self) -> f64 {
        0.0
    }

    /// Let every live register idle for `duration` seconds, as hardware
    /// does while its controller stalls on an outcome, advancing the clock.
    /// Returns the probability that no register suffered a quantum jump
    /// meanwhile (the predicted monitor's factor for the wait). Default:
    /// time costs nothing, 1.
    fn wait(&mut self, _duration: f64) -> Result<f64, CqamError> {
        Ok(1.0)
    }

    /// Whether [`QOpResult::purity`] is the state's purity. A backend that
    /// sees no state (a QPU) reports 1 and says false: the ideal
    /// decoherence monitor has nothing to read there.
    fn reports_purity(&self) -> bool {
        true
    }

    /// The estimated success probability of the state under `handle`, as
    /// [`QOpResult::esp`] reports it; `None` without calibration.
    fn esp(&self, _handle: QRegHandle) -> Option<f64> {
        None
    }

    /// What the decoherence monitors read on the state under `handle` now,
    /// as an operation leaving it would report (`qinfof`). The default
    /// takes [`Self::purity`] (1 where [`Self::reports_purity`] is false:
    /// no monitor reads it there) and [`Self::esp`], and no jump record.
    fn monitor_readings(&self, handle: QRegHandle) -> Result<MonitorReadings, CqamError> {
        let purity = if self.reports_purity() { self.purity(handle)? } else { 1.0 };
        Ok(MonitorReadings { purity, jumps: None, esp: self.esp(handle) })
    }

    /// What this backend is, the precision it computes in, and its limits.
    /// Default: "unknown", f64, and [`QuantumBackend::max_qubits`] for
    /// both kinds of state.
    fn capabilities(&self) -> Capabilities {
        let max = self.max_qubits();
        Capabilities {
            name: "unknown".to_string(),
            precision: Precision::F64,
            max_pure_qubits: max,
            max_mixed_qubits: max,
        }
    }

    /// Wait until every operation submitted so far has finished, for a
    /// backend that queues work on a device. Results do not depend on it:
    /// reads wait anyway. Default: nothing is queued.
    fn flush(&mut self) -> Result<(), CqamError> {
        Ok(())
    }

    /// Set the RNG seed for reproducible measurements.
    fn set_rng_seed(&mut self, seed: u64);

    /// Give this copy of the backend the random stream of SPMD thread
    /// `thread_id` in a new HFORK region. Called on thread 0's backend, and
    /// on each worker's copy by [`fork_thread`](Self::fork_thread), all of
    /// which start from the same state, so threads draw independent numbers
    /// and a seeded run stays reproducible. Backends without local
    /// randomness ignore it.
    fn fork_rng(&mut self, _thread_id: u16) {}

    /// A backend for worker thread `thread_id` of a new HFORK region, made
    /// from thread 0's before its own [`fork_rng`](Self::fork_rng): the same
    /// configuration, on the thread's random stream, but none of the quantum
    /// states. A worker starts with no Q registers and an empty QMEM, so it
    /// could never reach them, and a copy of a state costs as much memory as
    /// the state. Default: a clone, then `fork_rng(thread_id)`; a backend
    /// that holds states overrides it.
    fn fork_thread(&self, thread_id: u16) -> Self
    where
        Self: Clone,
    {
        let mut copy = self.clone();
        copy.fork_rng(thread_id);
        copy
    }

    // =========================================================================
    // State inspection (for debugger / reporting)
    // =========================================================================

    /// Query the purity Tr(rho^2) of a quantum register.
    fn purity(&self, handle: QRegHandle) -> Result<f64, CqamError>;

    /// Query whether the state is pure (statevector) or mixed (density matrix).
    fn is_pure(&self, handle: QRegHandle) -> Result<bool, CqamError>;

    /// Get the diagonal probabilities (all basis states) for a quantum register.
    fn diagonal_probabilities(&self, handle: QRegHandle) -> Result<Vec<f64>, CqamError>;

    /// Get a single matrix element `rho[i][j]` as (re, im).
    fn get_element(&self, handle: QRegHandle, row: usize, col: usize) -> Result<C64, CqamError>;

    /// Get the amplitude of basis state `index` (only meaningful for pure states).
    /// For mixed states, returns (sqrt(p), 0.0).
    fn amplitude(&self, handle: QRegHandle, index: usize) -> Result<C64, CqamError>;

    /// The probabilities of the basis states in `range`: that slice of
    /// [`Self::diagonal_probabilities`], which a backend whose state lives
    /// elsewhere (on a device) can read without transferring the rest. A
    /// range past the dimension is a `QuantumIndexOutOfRange`.
    fn probabilities_in(
        &self,
        handle: QRegHandle,
        range: Range<usize>,
    ) -> Result<Vec<f64>, CqamError> {
        let probs = self.diagonal_probabilities(handle)?;
        check_basis_range(&range, probs.len())?;
        Ok(probs[range].to_vec())
    }

    /// The amplitudes of the basis states in `range` ([`Self::amplitude`]).
    fn amplitudes_in(
        &self,
        handle: QRegHandle,
        range: Range<usize>,
    ) -> Result<Vec<C64>, CqamError> {
        check_basis_range(&range, self.dimension(handle)?)?;
        range.map(|k| self.amplitude(handle, k)).collect()
    }

    /// The elements `rho[row][c]` for `c` in `cols` ([`Self::get_element`]).
    fn row_elements(
        &self,
        handle: QRegHandle,
        row: usize,
        cols: Range<usize>,
    ) -> Result<Vec<C64>, CqamError> {
        let dim = self.dimension(handle)?;
        check_basis_index(row, dim)?;
        check_basis_range(&cols, dim)?;
        cols.map(|c| self.get_element(handle, row, c)).collect()
    }
}

/// The arithmetic a backend computes amplitudes in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    /// IEEE single precision.
    F32,
    /// Double precision emulated with pairs of f32 ("double-single").
    Df64,
    /// IEEE double precision.
    F64,
}

impl Precision {
    /// A tolerance for comparing probabilities computed at this precision
    /// with exact values, after a few hundred operations.
    pub fn tolerance(self) -> f64 {
        match self {
            Precision::F32 => 1e-4,
            Precision::Df64 => 1e-9,
            Precision::F64 => 1e-12,
        }
    }
}

/// What a backend can do ([`QuantumBackend::capabilities`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Capabilities {
    /// A short name for messages ("cpu", "wgpu: Apple M5").
    pub name: String,
    /// The arithmetic of the states it holds.
    pub precision: Precision,
    /// Largest pure state, in qubits.
    pub max_pure_qubits: u8,
    /// Largest mixed state, in qubits.
    pub max_mixed_qubits: u8,
}

/// `QuantumIndexOutOfRange` unless `index < dim`.
pub fn check_basis_index(index: usize, dim: usize) -> Result<(), CqamError> {
    if index < dim {
        Ok(())
    } else {
        Err(CqamError::QuantumIndexOutOfRange {
            instruction: "state read".to_string(),
            index,
            limit: dim,
        })
    }
}

/// `QuantumIndexOutOfRange` unless `range` is a (possibly empty) range of
/// indices below `dim`.
pub fn check_basis_range(range: &Range<usize>, dim: usize) -> Result<(), CqamError> {
    if range.start <= range.end && range.end <= dim {
        Ok(())
    } else {
        Err(CqamError::QuantumIndexOutOfRange {
            instruction: "state read".to_string(),
            index: range.end.max(range.start),
            limit: dim,
        })
    }
}
