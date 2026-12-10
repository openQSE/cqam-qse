//! ISA instruction set for the CQAM virtual machine.
//!
//! Defines the complete `Instruction` enum and the enums of its selector
//! operands: [`DistId`], [`KernelId`], [`FlagId`], [`TrapId`],
//! [`ObserveMode`], [`ReduceFn`], [`RotAxis`], [`FileSel`] and [`ProcId`].

/// A single operation in the CQAM ISA.
///
/// All register operands are `u8` indices into their respective register files:
/// - Integer registers: R0-R15 (index 0-15)
/// - Float registers: F0-F15 (index 0-15)
/// - Complex registers: Z0-Z15 (index 0-15)
/// - Quantum registers: Q0-Q7 (index 0-7)
/// - Hybrid registers: H0-H7 (index 0-7)
///
/// Memory addresses are `u32` (CMEM: 2^20 cells, 20-bit addresses) or `u8`
/// (QMEM: 256 slots).
/// Kernel, distribution, flag, and reduction function selectors are `u8` IDs.
/// Jump targets are label names (`String`) resolved to numeric addresses during
/// binary encoding by `cqam_core::opcode::encode`.
#[derive(Debug, Clone, PartialEq)]
pub enum Instruction {
    // -- No-op / pseudo -------------------------------------------------------
    /// No operation: an explicit `nop` (or a `qxch` self-swap). Occupies one
    /// instruction word like any other instruction.
    Nop,

    /// Label definition: a named jump target, resolved during program loading.
    /// Labels are pseudo-instructions that occupy no execution time.
    Label(String),

    // -- Integer arithmetic (R-file: i64 x 16) --------------------------------
    /// Integer addition: `R[dst] = R[lhs] + R[rhs]`
    IAdd { dst: u8, lhs: u8, rhs: u8 },

    /// Integer subtraction: `R[dst] = R[lhs] - R[rhs]`
    ISub { dst: u8, lhs: u8, rhs: u8 },

    /// Integer multiplication: `R[dst] = R[lhs] * R[rhs]`
    IMul { dst: u8, lhs: u8, rhs: u8 },

    /// Integer division: `R[dst] = R[lhs] / R[rhs]`
    /// Traps on division by zero (Arithmetic trap).
    IDiv { dst: u8, lhs: u8, rhs: u8 },

    /// Integer modulo: `R[dst] = R[lhs] % R[rhs]`
    /// Traps on division by zero (Arithmetic trap).
    IMod { dst: u8, lhs: u8, rhs: u8 },

    // -- Integer bitwise (R-file) ---------------------------------------------
    /// Bitwise AND: `R[dst] = R[lhs] & R[rhs]`
    IAnd { dst: u8, lhs: u8, rhs: u8 },

    /// Bitwise OR: `R[dst] = R[lhs] | R[rhs]`
    IOr { dst: u8, lhs: u8, rhs: u8 },

    /// Bitwise XOR: `R[dst] = R[lhs] ^ R[rhs]`
    IXor { dst: u8, lhs: u8, rhs: u8 },

    /// Bitwise NOT: `R[dst] = !R[src]`
    INot { dst: u8, src: u8 },

    /// Integer increment: `R[dst] = R[src] + 1`
    /// Single-operand form: IINC Rd  (src = dst, in-place)
    /// Two-operand form:    IINC Rd, Rs
    IInc { dst: u8, src: u8 },

    /// Integer decrement: `R[dst] = R[src] - 1`
    /// Single-operand form: IDEC Rd  (src = dst, in-place)
    /// Two-operand form:    IDEC Rd, Rs
    IDec { dst: u8, src: u8 },

    /// Integer register copy: `R[dst] = R[src]`
    /// Updates ZF/SF from the copied value.
    IMov { dst: u8, src: u8 },

    /// Shift left: `R[dst] = R[src] << amt`
    /// amt is a literal shift amount (0-63).
    IShl { dst: u8, src: u8, amt: u8 },

    /// Shift right (arithmetic): `R[dst] = R[src] >> amt`
    /// amt is a literal shift amount (0-63).
    IShr { dst: u8, src: u8, amt: u8 },

    // -- Integer memory -------------------------------------------------------
    /// Load 16-bit signed immediate into integer register.
    /// `R[dst] = sign_extend(imm)`
    ILdi { dst: u8, imm: i16 },

    /// Load from classical memory: `R[dst] = CMEM[addr]`
    ILdm { dst: u8, addr: u32 },

    /// Store to classical memory: `CMEM[addr] = R[src]`
    IStr { src: u8, addr: u32 },

    // -- Integer comparison ---------------------------------------------------
    /// Integer equality: `R[dst] = (R[lhs] == R[rhs]) ? 1 : 0`
    IEq { dst: u8, lhs: u8, rhs: u8 },

    /// Integer less-than: `R[dst] = (R[lhs] < R[rhs]) ? 1 : 0`
    ILt { dst: u8, lhs: u8, rhs: u8 },

    /// Integer greater-than: `R[dst] = (R[lhs] > R[rhs]) ? 1 : 0`
    IGt { dst: u8, lhs: u8, rhs: u8 },

    /// Integer compare: compute `R[lhs] - R[rhs]`, set ZF/NF/OF, discard result.
    ICmp { lhs: u8, rhs: u8 },

    /// Integer compare immediate: compute `R[src] - imm`, set ZF/NF/OF, discard result.
    ICmpI { src: u8, imm: i16 },

    // -- Float arithmetic (F-file: f64 x 16) ----------------------------------
    /// Float addition: `F[dst] = F[lhs] + F[rhs]`
    FAdd { dst: u8, lhs: u8, rhs: u8 },

    /// Float subtraction: `F[dst] = F[lhs] - F[rhs]`
    FSub { dst: u8, lhs: u8, rhs: u8 },

    /// Float multiplication: `F[dst] = F[lhs] * F[rhs]`
    FMul { dst: u8, lhs: u8, rhs: u8 },

    /// Float division: `F[dst] = F[lhs] / F[rhs]`
    FDiv { dst: u8, lhs: u8, rhs: u8 },

    /// Load scaled immediate into float register.
    /// `F[dst] = imm as f64`
    FLdi { dst: u8, imm: i16 },

    /// Load from CMEM, reinterpret i64 bits as f64.
    /// `F[dst] = f64::from_bits(CMEM[addr] as u64)`
    FLdm { dst: u8, addr: u32 },

    /// Store f64 bits to CMEM.
    /// `CMEM[addr] = F[src].to_bits() as i64`
    FStr { src: u8, addr: u32 },

    /// Float register copy: `F[dst] = F[src]`
    /// Does NOT update PSW (no arithmetic).
    FMov { dst: u8, src: u8 },

    /// Float equality (exact): result stored as i64 in R-file.
    /// `R[dst] = (F[lhs] == F[rhs]) ? 1 : 0`
    ///
    /// NOTE: Result is written to the integer register file, not the float file,
    /// because the result is boolean (0 or 1 as i64).
    FEq { dst: u8, lhs: u8, rhs: u8 },

    /// Float less-than: `R[dst] = (F[lhs] < F[rhs]) ? 1 : 0`
    FLt { dst: u8, lhs: u8, rhs: u8 },

    /// Float greater-than: `R[dst] = (F[lhs] > F[rhs]) ? 1 : 0`
    FGt { dst: u8, lhs: u8, rhs: u8 },

    // -- Complex arithmetic (Z-file: (f64, f64) x 16) ------------------------
    /// Complex addition: `Z[dst] = Z[lhs] + Z[rhs]`
    ZAdd { dst: u8, lhs: u8, rhs: u8 },

    /// Complex subtraction: `Z[dst] = Z[lhs] - Z[rhs]`
    ZSub { dst: u8, lhs: u8, rhs: u8 },

    /// Complex multiplication: `Z[dst] = Z[lhs] * Z[rhs]`
    /// (a+bi)(c+di) = (ac-bd) + (ad+bc)i
    ZMul { dst: u8, lhs: u8, rhs: u8 },

    /// Complex division: `Z[dst] = Z[lhs] / Z[rhs]`
    /// Traps if `Z[rhs] == (0, 0)`.
    ZDiv { dst: u8, lhs: u8, rhs: u8 },

    /// Complex register copy: `Z[dst] = Z[src]`
    /// Does NOT update PSW (no arithmetic).
    ZMov { dst: u8, src: u8 },

    /// Load complex immediate: `Z[dst] = (imm_re as f64, imm_im as f64)`
    ZLdi { dst: u8, imm_re: i8, imm_im: i8 },

    /// Load complex from two consecutive CMEM cells.
    /// `Z[dst] = (f64::from_bits(CMEM[addr] as u64), f64::from_bits(CMEM[addr+1] as u64))`
    ZLdm { dst: u8, addr: u32 },

    /// Store complex to two consecutive CMEM cells.
    /// `CMEM[addr]   = Z[src].0.to_bits() as i64`
    /// `CMEM[addr+1] = Z[src].1.to_bits() as i64`
    ZStr { src: u8, addr: u32 },

    // -- Register-indirect memory ---------------------------------------------
    /// Indirect integer load: `R[dst] = CMEM[R[addr_reg]]`
    ILdx { dst: u8, addr_reg: u8 },

    /// Indirect integer store: `CMEM[R[addr_reg]] = R[src]`
    IStrx { src: u8, addr_reg: u8 },

    /// Indirect float load: `F[dst] = f64::from_bits(CMEM[R[addr_reg]])`
    FLdx { dst: u8, addr_reg: u8 },

    /// Indirect float store: `CMEM[R[addr_reg]] = F[src].to_bits()`
    FStrx { src: u8, addr_reg: u8 },

    /// Indirect complex load: `Z[dst]` = the complex number in `CMEM[R[addr_reg]]` and `CMEM[R[addr_reg] + 1]`
    ZLdx { dst: u8, addr_reg: u8 },

    /// Indirect complex store: `Z[src]` into `CMEM[R[addr_reg]]` and `CMEM[R[addr_reg] + 1]`
    ZStrx { src: u8, addr_reg: u8 },

    // -- Type conversion ------------------------------------------------------
    /// Convert integer to float: `F[dst_f] = R[src_i] as f64`
    CvtIF { dst_f: u8, src_i: u8 },

    /// Convert float to integer (truncation): `R[dst_i] = F[src_f] as i64`
    CvtFI { dst_i: u8, src_f: u8 },

    /// Convert float to complex (zero imaginary): `Z[dst_z] = (F[src_f], 0.0)`
    CvtFZ { dst_z: u8, src_f: u8 },

    /// Convert complex to float (real part): `F[dst_f] = Z[src_z].0`
    CvtZF { dst_f: u8, src_z: u8 },

    // -- Configuration query --------------------------------------------------
    /// Load the configured qubit count into an integer register.
    /// `R[dst] = ctx.config.default_qubits as i64`
    ///
    /// Traps (Arithmetic) if the value is 0 or exceeds the architectural
    /// maximum for the active backend.
    IQCfg { dst: u8 },

    /// Load the configured thread count into an integer register.
    /// `R[dst] = ctx.thread_count as i64`
    /// Mirrors IQCFG for qubits.
    ICCfg { dst: u8 },

    /// Load the current thread index into an integer register.
    /// `R[dst] = ctx.thread_id as i64`
    /// Returns 0 when not inside an HFORK/HMERGE block.
    ITid { dst: u8 },

    /// Environment call: invoke a built-in host procedure.
    /// Does not push the call stack (executes synchronously, falls through to PC+1).
    /// Arguments are passed via registers per the calling convention.
    Ecall { proc_id: ProcId },

    // -- Control flow ---------------------------------------------------------
    /// Unconditional jump to label.
    /// PC = address_of(target)
    Jmp { target: String },

    /// Conditional jump: if `R[pred] != 0`, jump to label.
    /// `PC = address_of(target)` if `R[pred] != 0`, else `PC += 1`
    Jif { pred: u8, target: String },

    /// Call subroutine: push PC+1 onto call stack, jump to label.
    Call { target: String },

    /// Return from subroutine: pop call stack, jump to saved address.
    /// If call stack is empty, acts as HALT.
    Ret,

    /// Halt execution. Sets trap_halt flag in PSW.
    Halt,

    // -- Quantum (Q-file: 8 handles to backend-held states) ------------------
    /// Prepare quantum register with distribution.
    /// `Q[dst] = prep(dist)`
    /// dist: 0=zero, 1=uniform, 2=bell, 3=ghz (see [`DistId`])
    QPrep { dst: u8, dist: DistId },

    /// Apply quantum kernel transformation.
    /// `Q[dst] = kernel(Q[src], R[ctx0], R[ctx1])`
    ///
    /// A state is never copied: when `dst != src` it moves, and `Q[src]` is
    /// left empty. Every instruction with `dst, src` quantum operands
    /// (kernels, masked gates, `qcnot`, `qcz`, `qswap`, `qrot`, `qcustom`,
    /// `qreset`, `qptrace`) follows this rule.
    /// kernel: kernel ID (see [`KernelId`])
    /// ctx0, ctx1: integer register indices providing classical context
    /// ctx2: for `diag` and `perm` only, the register holding the first
    /// qubit of the range the table acts on; `R[ctx1]` is then the table's
    /// size, 2^k for k qubits. `None` (the sixth operand left out): the
    /// table acts on the whole register.
    QKernel { dst: u8, src: u8, kernel: KernelId, ctx0: u8, ctx1: u8, ctx2: Option<u8> },

    /// Destructively observe (measure) a quantum register.
    /// `H[dst_h] = measure(Q[src_q])`
    /// The quantum register `Q[src_q]` is consumed (set to None).
    /// mode: 0=DIST (full distribution), 1=PROB (single probability), 3=SAMPLE (projective)
    /// ctx0, ctx1: integer register indices providing classical context for PROB mode
    QObserve { dst_h: u8, src_q: u8, mode: ObserveMode, ctx0: u8, ctx1: u8 },

    /// Teleport the state in a QMEM slot into a quantum register.
    /// `Q[dst_q] = QMEM[addr]`; the slot is emptied, and one Bell pair of the
    /// budget is spent.
    QLoad { dst_q: u8, addr: u8 },

    /// Teleport a quantum register's state into a QMEM slot.
    /// `QMEM[addr] = Q[src_q]`; the register is consumed, and one Bell pair
    /// of the budget is spent.
    QStore { src_q: u8, addr: u8 },

    /// Apply quantum kernel with float context parameters from F-file.
    /// `Q[dst] = kernel(Q[src], F[fctx0], F[fctx1])`
    /// kernel: kernel ID (see [`KernelId`])
    /// fctx0, fctx1: float register indices providing classical context
    QKernelF { dst: u8, src: u8, kernel: KernelId, fctx0: u8, fctx1: u8 },

    /// Apply quantum kernel with complex context parameters from Z-file.
    /// `Q[dst] = kernel(Q[src], Z[zctx0], Z[zctx1])`
    /// kernel: kernel ID (see [`KernelId`])
    /// zctx0, zctx1: complex register indices providing classical context
    QKernelZ { dst: u8, src: u8, kernel: KernelId, zctx0: u8, zctx1: u8 },

    /// Prepare quantum register with distribution ID from integer register.
    /// `Q[dst] = prep(R[dist_reg] as u8)`
    /// dist_reg: integer register index whose value is a [`DistId`].
    /// At runtime, the value is cast to u8 and read as QPrep's
    /// (ZERO=0, UNIFORM=1, BELL=2, GHZ=3).
    QPrepR { dst: u8, dist_reg: u8 },

    /// Encode classical register values as quantum state amplitudes.
    /// `Q[dst] = from_statevector(read_regs(file_sel, src_base, count))`
    /// src_base: first register index in the selected file (R, F, or Z)
    /// count: number of consecutive registers to read (must be power of 2)
    /// file_sel: register file selector (0=R, 1=F, 2=Z; see [`FileSel`])
    QEncode { dst: u8, src_base: u8, count: u8, file_sel: FileSel },

    /// Apply Hadamard gate to each qubit selected by a classical bitmask.
    ///
    /// For each bit i of `R[mask_reg]` that is 1, apply H to qubit i of `Q[src]`.
    /// Store the result in `Q[dst]`. Bits beyond num_qubits are ignored.
    ///
    /// This is a register-level operation: the mask provides classical control
    /// over which qubits enter superposition.
    QHadM { dst: u8, src: u8, mask_reg: u8 },

    /// Apply Pauli-X (bit flip) to each qubit selected by a classical bitmask.
    ///
    /// For each bit i of `R[mask_reg]` that is 1, apply X to qubit i of `Q[src]`.
    /// Store the result in `Q[dst]`. Bits beyond num_qubits are ignored.
    QFlip { dst: u8, src: u8, mask_reg: u8 },

    /// Apply Pauli-Z (phase flip) to each qubit selected by a classical bitmask.
    ///
    /// For each bit i of `R[mask_reg]` that is 1, apply Z to qubit i of `Q[src]`.
    /// Store the result in `Q[dst]`. Bits beyond num_qubits are ignored.
    QPhase { dst: u8, src: u8, mask_reg: u8 },

    /// Apply two-qubit CNOT gate to specific qubits within a quantum register.
    ///
    /// `Q[dst] = CNOT(Q[src], ctrl=R[ctrl_qubit_reg], tgt=R[tgt_qubit_reg])`
    /// The control and target qubit indices are read from integer registers.
    /// Traps if ctrl == tgt or either index >= num_qubits.
    QCnot { dst: u8, src: u8, ctrl_qubit_reg: u8, tgt_qubit_reg: u8 },

    /// Apply parameterized single-qubit rotation to a specific qubit.
    ///
    /// `Q[dst] = R_axis(F[angle_freg])(Q[src], qubit=R[qubit_reg])`
    /// axis: 0=X, 1=Y, 2=Z (see [`RotAxis`])
    /// The rotation angle theta is read from `F[angle_freg]` in radians.
    /// The target qubit index is read from `R[qubit_reg]`.
    QRot { dst: u8, src: u8, qubit_reg: u8, axis: RotAxis, angle_freg: u8 },

    /// Measure a single qubit within a quantum register.
    ///
    /// `R[dst_r] = measure_qubit(Q[src_q], qubit=R[qubit_reg])`
    /// Stores the measurement outcome (0 or 1) in integer register `R[dst_r]`.
    /// The quantum register `Q[src_q]` is updated to the post-measurement state
    /// (projected and renormalized, NOT consumed).
    QMeas { dst_r: u8, src_q: u8, qubit_reg: u8 },

    /// Measure the joint parity of some qubits of a quantum register.
    ///
    /// `R[dst_r] = parity(Q[src_q], mask=R[mask_reg])`
    /// The projective measurement {(I + Z_m)/2, (I - Z_m)/2}, Z_m the
    /// product of Z on the qubits the mask selects (bit i: qubit i). The
    /// outcome, 0 for even parity and 1 for odd, goes to `R[dst_r]`, and
    /// zf is set on even parity. The register keeps the projected state
    /// (NOT consumed): within each parity sector the qubits stay coherent,
    /// as a stabilizer measurement leaves them. An empty mask, or one with
    /// a bit past the register, is an error.
    QMeasP { dst_r: u8, src_q: u8, mask_reg: u8 },

    /// Query what the program alone says about a quantum register: its
    /// tracked structure, kept from the instructions applied to it, never
    /// from its state (see [`InfoSel`]).
    ///
    /// `R[dst_r] = info(Q[src_q], sel, R[arg_reg])`
    /// ZF/NF are set from the result, as by `imov`. `Q[src_q]` is unchanged.
    QInfo { dst_r: u8, src_q: u8, sel: InfoSel, arg_reg: u8 },

    /// Read the selected decoherence monitor on a quantum register now.
    ///
    /// `F[dst_f] = monitor(Q[src_q])`, in [0, 1]: what the quantum-error
    /// threshold is compared with (the purity, or 0 after a quantum jump;
    /// or the estimated success probability). A monitor with no reading on
    /// the backend is an error (`MonitorUnavailable`). No PSW update.
    QInfoF { dst_f: u8, src_q: u8 },

    /// Record Pauli corrections in a quantum register's Pauli frame instead
    /// of applying them: the frame's x bits ^= `R[x_reg]`, its z bits ^=
    /// `R[z_reg]` (bit i: qubit i). The register then stands for
    /// X^x Z^z applied to its state. Clifford gates carry the frame through,
    /// measurements correct their outcomes by it, and an operation it cannot
    /// pass applies it first (see the VM's `frame` module). `Q[src_q]`'s
    /// state is unchanged; no PSW update.
    QFrame { src_q: u8, x_reg: u8, z_reg: u8 },

    /// Tensor product of two quantum registers.
    ///
    /// `Q[dst] = Q[src0] tensor Q[src1]`
    /// Both source registers are consumed (set to None).
    /// The resulting register has num_qubits(src0) + num_qubits(src1) qubits.
    /// Traps if the combined qubit count exceeds MAX_QUBITS. `src0` and
    /// `src1` must differ: a register with itself would copy its state.
    QTensor { dst: u8, src0: u8, src1: u8 },

    /// Apply a custom unitary matrix read from classical memory.
    ///
    /// `Q[dst] = U * Q[src] * U^dagger`
    /// where U is read from `CMEM[R[base_addr_reg]..]` as consecutive (re, im) pairs.
    /// `R[dim_reg]` specifies the matrix dimension (must equal `Q[src].dimension()`).
    /// Total cells consumed: 2 * dim * dim.
    QCustom { dst: u8, src: u8, base_addr_reg: u8, dim_reg: u8 },

    /// Apply two-qubit Controlled-Z gate to specific qubits within a quantum register.
    ///
    /// `Q[dst] = CZ(Q[src], ctrl=R[ctrl_qubit_reg], tgt=R[tgt_qubit_reg])`
    QCz { dst: u8, src: u8, ctrl_qubit_reg: u8, tgt_qubit_reg: u8 },

    /// Apply two-qubit SWAP gate to specific qubits within a quantum register.
    ///
    /// `Q[dst] = SWAP(Q[src], qubit_a=R[qubit_a_reg], qubit_b=R[qubit_b_reg])`
    QSwap { dst: u8, src: u8, qubit_a_reg: u8, qubit_b_reg: u8 },

    /// Prepare a mixed quantum state from weighted statevectors in CMEM.
    ///
    /// `Q[dst] = sum_i w_i * |psi_i><psi_i|`
    /// `R[base_addr_reg]` = base address in CMEM for state data.
    /// `R[count_reg]` = number of statevector/weight entries.
    ///
    /// CMEM layout per entry: `[weight_f64][dim_u64][re_0][im_0][re_1][im_1]...`
    /// where weight is f64 bits, dim is the statevector dimension (power of 2),
    /// and (re, im) pairs are f64 bits for each amplitude.
    QMixed { dst: u8, base_addr_reg: u8, count_reg: u8 },

    /// Prepare quantum register with a specified number of qubits.
    ///
    /// `Q[dst] = prep(dist, num_qubits=R[qubit_count_reg])`
    /// dist: distribution ID (0=zero, 1=uniform, 2=bell, 3=ghz)
    /// The qubit count is read from `R[qubit_count_reg]` at runtime.
    QPrepN { dst: u8, dist: DistId, qubit_count_reg: u8 },

    /// Float sine: `F[dst] = sin(F[src])`
    FSin { dst: u8, src: u8 },

    /// Float cosine: `F[dst] = cos(F[src])`
    FCos { dst: u8, src: u8 },

    /// Float atan2: `F[dst] = atan2(F[lhs], F[rhs])`
    /// lhs = y, rhs = x (following standard math convention)
    FAtan2 { dst: u8, lhs: u8, rhs: u8 },

    /// Float square root: `F[dst] = sqrt(F[src])`
    /// Traps if `F[src] < 0`.
    FSqrt { dst: u8, src: u8 },

    /// Compute partial trace over subsystem B.
    ///
    /// `Q[dst] = Tr_B(Q[src])`, where subsystem A has `R[num_qubits_a_reg]` qubits.
    /// The resulting register has fewer qubits than `Q[src]`, which is
    /// consumed.
    QPtrace { dst: u8, src: u8, num_qubits_a_reg: u8 },

    /// Reset a single qubit to |0> within a quantum register.
    ///
    /// `Q[dst] = reset_qubit(Q[src], qubit=R[qubit_reg])`
    /// Semantics: measure the target qubit; if outcome is 1, apply X to flip it.
    /// The result is a state where the target qubit is guaranteed to be |0>.
    /// Implemented via `measure_qubit` followed by a conditional X gate.
    QReset { dst: u8, src: u8, qubit_reg: u8 },

    /// Prepare product state from Z-register pairs (register-direct).
    ///
    /// For each qubit i (0..count), reads alpha from Z[z_start + 2*i]
    /// and beta from Z[z_start + 2*i + 1]. Each qubit is independently
    /// prepared in state alpha_i|0> + beta_i|1> via a U3 gate.
    /// Precondition: Qdst must hold a valid handle from QPREP Qdst, ZERO.
    QPreps { dst: u8, z_start: u8, count: u8 },

    /// Prepare product state from CMEM-indirect amplitudes.
    ///
    /// Reads `R[r_count]` as qubit count, `R[r_base]` as CMEM base address.
    /// For each qubit i (0..count), reads 4 CMEM cells:
    ///   CMEM[base + 4*i + 0..3] = re(alpha), im(alpha), re(beta), im(beta)
    /// Each qubit is independently prepared via U3.
    /// Precondition: Qdst must hold a valid handle from QPREP Qdst, ZERO.
    QPrepsm { dst: u8, r_base: u8, r_count: u8 },

    /// Swap quantum register handles between Qa and Qb.
    ///
    /// Pure handle-level swap — no quantum gates are emitted. The quantum states
    /// do not move; only the pointers (handles) in the Q-register file are
    /// exchanged. Both Qa and Qb must hold valid (non-None) handles.
    /// PSW is untouched.
    QXch { qa: u8, qb: u8 },

    // -- Hybrid (H-file: HybridValue x 8) ------------------------------------
    /// Fork hybrid execution into parallel threads. Sets PSW fork flags.
    HFork,

    /// Merge hybrid execution branches by joining all forked threads.
    HMerge,

    /// Hybrid Atomic Section Start. Full barrier: all threads must arrive.
    /// Then each thread executes the atomic section in its turn, one at a
    /// time, in thread-ID order.
    /// No quantum operations are allowed until HATME.
    HAtmS,

    /// Hybrid Atomic Section End. Ends this thread's turn; the last thread
    /// commits shared memory; a full barrier resumes all threads.
    HAtmE,

    /// Conditional execution based on PSW flag.
    /// If `PSW.flag[flag]`: `PC = address_of(target)`
    /// flag: flag ID (see [`FlagId`])
    JmpF { flag: FlagId, target: String },

    /// Conditional jump if PSW flag is NOT set.
    /// If `!PSW.flag[flag]`: `PC = address_of(target)`
    JmpFN { flag: FlagId, target: String },

    /// Signed greater-than jump: jump if ZF=0 AND NF==OF.
    Jgt { target: String },

    /// Signed less-or-equal jump: jump if ZF=1 OR NF!=OF.
    Jle { target: String },

    /// Reduce hybrid value to classical value.
    /// The output register file depends on the reduction function
    /// ([`ReduceFn::output_file`]):
    /// - round, floor, ceil, trunc, abs, negate (0-5), mode, argmax (11, 12):
    ///   `H[src]` -> `R[dst]` (int)
    /// - magnitude, phase, real, imag (6-9), mean, variance (10, 13),
    ///   expect (16): `H[src]` -> `F[dst]` (float)
    /// - conjz, negatez (14, 15): `H[src]` -> `Z[dst]` (complex)
    ///   func: reduction function ID (see [`ReduceFn`])
    HReduce { src: u8, dst: u8, func: ReduceFn },

    // -- Interrupt handling ---------------------------------------------------
    /// Return from interrupt handler.
    /// Pop saved PC from call stack, clear maskable trap flags, resume.
    Reti,

    /// Set interrupt vector: register a handler address for a trap ID.
    /// trap_id: 0=Arithmetic, 1=QuantumError, 2=SyncFailure
    /// target: label name (resolved to address during encoding)
    SetIV { trap_id: TrapId, target: String },
}

impl Instruction {
    /// The jump, call or interrupt-vector target, for instructions that have one.
    pub fn target(&self) -> Option<&str> {
        match self {
            Instruction::Jmp { target }
            | Instruction::Jif { target, .. }
            | Instruction::Call { target }
            | Instruction::JmpF { target, .. }
            | Instruction::JmpFN { target, .. }
            | Instruction::Jgt { target }
            | Instruction::Jle { target }
            | Instruction::SetIV { target, .. } => Some(target),
            _ => None,
        }
    }

    /// The class of the instruction: what it works on. The match has no
    /// catch-all arm, so a new instruction must be given a class.
    pub fn class(&self) -> InstrClass {
        match self {
            Instruction::IAdd { .. }
            | Instruction::ISub { .. }
            | Instruction::IMul { .. }
            | Instruction::IDiv { .. }
            | Instruction::IMod { .. }
            | Instruction::IAnd { .. }
            | Instruction::IOr { .. }
            | Instruction::IXor { .. }
            | Instruction::INot { .. }
            | Instruction::IInc { .. }
            | Instruction::IDec { .. }
            | Instruction::IMov { .. }
            | Instruction::IShl { .. }
            | Instruction::IShr { .. }
            | Instruction::ILdi { .. }
            | Instruction::IEq { .. }
            | Instruction::ILt { .. }
            | Instruction::IGt { .. }
            | Instruction::ICmp { .. }
            | Instruction::ICmpI { .. } => InstrClass::Integer,
            Instruction::FAdd { .. }
            | Instruction::FSub { .. }
            | Instruction::FMul { .. }
            | Instruction::FDiv { .. }
            | Instruction::FLdi { .. }
            | Instruction::FMov { .. }
            | Instruction::FEq { .. }
            | Instruction::FLt { .. }
            | Instruction::FGt { .. }
            | Instruction::FSin { .. }
            | Instruction::FCos { .. }
            | Instruction::FAtan2 { .. }
            | Instruction::FSqrt { .. } => InstrClass::Float,
            Instruction::ZAdd { .. }
            | Instruction::ZSub { .. }
            | Instruction::ZMul { .. }
            | Instruction::ZDiv { .. }
            | Instruction::ZMov { .. }
            | Instruction::ZLdi { .. } => InstrClass::Complex,
            Instruction::CvtIF { .. }
            | Instruction::CvtFI { .. }
            | Instruction::CvtFZ { .. }
            | Instruction::CvtZF { .. } => InstrClass::Conversion,
            Instruction::ILdm { .. }
            | Instruction::IStr { .. }
            | Instruction::FLdm { .. }
            | Instruction::FStr { .. }
            | Instruction::ZLdm { .. }
            | Instruction::ZStr { .. }
            | Instruction::ILdx { .. }
            | Instruction::IStrx { .. }
            | Instruction::FLdx { .. }
            | Instruction::FStrx { .. }
            | Instruction::ZLdx { .. }
            | Instruction::ZStrx { .. } => InstrClass::Memory,
            Instruction::Jmp { .. }
            | Instruction::Jif { .. }
            | Instruction::Jgt { .. }
            | Instruction::Jle { .. }
            | Instruction::Call { .. }
            | Instruction::Ret
            | Instruction::Halt => InstrClass::Branch,
            Instruction::QPrep { .. }
            | Instruction::QPrepR { .. }
            | Instruction::QPrepN { .. }
            | Instruction::QPreps { .. }
            | Instruction::QPrepsm { .. }
            | Instruction::QEncode { .. }
            | Instruction::QKernel { .. }
            | Instruction::QKernelF { .. }
            | Instruction::QKernelZ { .. }
            | Instruction::QObserve { .. }
            | Instruction::QLoad { .. }
            | Instruction::QStore { .. }
            | Instruction::QHadM { .. }
            | Instruction::QFlip { .. }
            | Instruction::QPhase { .. }
            | Instruction::QCnot { .. }
            | Instruction::QCz { .. }
            | Instruction::QSwap { .. }
            | Instruction::QRot { .. }
            | Instruction::QMeas { .. }
            | Instruction::QMeasP { .. }
            | Instruction::QInfo { .. }
            | Instruction::QInfoF { .. }
            | Instruction::QFrame { .. }
            | Instruction::QTensor { .. }
            | Instruction::QCustom { .. }
            | Instruction::QMixed { .. }
            | Instruction::QPtrace { .. }
            | Instruction::QReset { .. }
            | Instruction::QXch { .. } => InstrClass::Quantum,
            Instruction::HFork
            | Instruction::HMerge
            | Instruction::HAtmS
            | Instruction::HAtmE
            | Instruction::JmpF { .. }
            | Instruction::JmpFN { .. }
            | Instruction::HReduce { .. } => InstrClass::Hybrid,
            Instruction::Reti | Instruction::SetIV { .. } => InstrClass::Interrupt,
            Instruction::Ecall { .. } => InstrClass::Ecall,
            Instruction::IQCfg { .. } | Instruction::ICCfg { .. } | Instruction::ITid { .. } => {
                InstrClass::Config
            }
            Instruction::Nop | Instruction::Label(_) => InstrClass::Nop,
        }
    }

    /// The registers the instruction reads or writes, as (file, index):
    /// its register operands, the context registers its mode uses, and the
    /// registers an `ecall` reads by its calling convention. Registers
    /// chosen at run time (`ecall print_cmpx`'s Z register, `dump_regs`)
    /// are not listed. The order is unspecified, and a register can appear
    /// twice.
    pub fn registers(&self) -> Vec<(RegFile, u8)> {
        use RegFile::{F, H, Q, R, Z};
        // `count` registers of `file` from `base`, stopping at index 255.
        let run = |file: RegFile, base: u8, count: u16| {
            (0..count).filter_map(move |i| u8::try_from(base as u16 + i).ok().map(|r| (file, r)))
        };
        match self {
            Instruction::Nop
            | Instruction::Label(_)
            | Instruction::Jmp { .. }
            | Instruction::Call { .. }
            | Instruction::Ret
            | Instruction::Halt
            | Instruction::HFork
            | Instruction::HMerge
            | Instruction::HAtmS
            | Instruction::HAtmE
            | Instruction::JmpF { .. }
            | Instruction::JmpFN { .. }
            | Instruction::Jgt { .. }
            | Instruction::Jle { .. }
            | Instruction::Reti
            | Instruction::SetIV { .. } => vec![],

            Instruction::IAdd { dst, lhs, rhs }
            | Instruction::ISub { dst, lhs, rhs }
            | Instruction::IMul { dst, lhs, rhs }
            | Instruction::IDiv { dst, lhs, rhs }
            | Instruction::IMod { dst, lhs, rhs }
            | Instruction::IAnd { dst, lhs, rhs }
            | Instruction::IOr { dst, lhs, rhs }
            | Instruction::IXor { dst, lhs, rhs }
            | Instruction::IEq { dst, lhs, rhs }
            | Instruction::ILt { dst, lhs, rhs }
            | Instruction::IGt { dst, lhs, rhs } => vec![(R, *dst), (R, *lhs), (R, *rhs)],
            Instruction::INot { dst, src }
            | Instruction::IInc { dst, src }
            | Instruction::IDec { dst, src }
            | Instruction::IMov { dst, src }
            | Instruction::IShl { dst, src, .. }
            | Instruction::IShr { dst, src, .. } => vec![(R, *dst), (R, *src)],
            Instruction::ILdi { dst, .. }
            | Instruction::ILdm { dst, .. }
            | Instruction::IQCfg { dst }
            | Instruction::ICCfg { dst }
            | Instruction::ITid { dst } => vec![(R, *dst)],
            Instruction::IStr { src, .. } | Instruction::ICmpI { src, .. } => vec![(R, *src)],
            Instruction::ICmp { lhs, rhs } => vec![(R, *lhs), (R, *rhs)],
            Instruction::Jif { pred, .. } => vec![(R, *pred)],

            Instruction::FAdd { dst, lhs, rhs }
            | Instruction::FSub { dst, lhs, rhs }
            | Instruction::FMul { dst, lhs, rhs }
            | Instruction::FDiv { dst, lhs, rhs }
            | Instruction::FAtan2 { dst, lhs, rhs } => vec![(F, *dst), (F, *lhs), (F, *rhs)],
            Instruction::FEq { dst, lhs, rhs }
            | Instruction::FLt { dst, lhs, rhs }
            | Instruction::FGt { dst, lhs, rhs } => vec![(R, *dst), (F, *lhs), (F, *rhs)],
            Instruction::FMov { dst, src }
            | Instruction::FSin { dst, src }
            | Instruction::FCos { dst, src }
            | Instruction::FSqrt { dst, src } => vec![(F, *dst), (F, *src)],
            Instruction::FLdi { dst, .. } | Instruction::FLdm { dst, .. } => vec![(F, *dst)],
            Instruction::FStr { src, .. } => vec![(F, *src)],

            Instruction::ZAdd { dst, lhs, rhs }
            | Instruction::ZSub { dst, lhs, rhs }
            | Instruction::ZMul { dst, lhs, rhs }
            | Instruction::ZDiv { dst, lhs, rhs } => vec![(Z, *dst), (Z, *lhs), (Z, *rhs)],
            Instruction::ZMov { dst, src } => vec![(Z, *dst), (Z, *src)],
            Instruction::ZLdi { dst, .. } | Instruction::ZLdm { dst, .. } => vec![(Z, *dst)],
            Instruction::ZStr { src, .. } => vec![(Z, *src)],

            Instruction::ILdx { dst, addr_reg } => vec![(R, *dst), (R, *addr_reg)],
            Instruction::IStrx { src, addr_reg } => vec![(R, *src), (R, *addr_reg)],
            Instruction::FLdx { dst, addr_reg } => vec![(F, *dst), (R, *addr_reg)],
            Instruction::FStrx { src, addr_reg } => vec![(F, *src), (R, *addr_reg)],
            Instruction::ZLdx { dst, addr_reg } => vec![(Z, *dst), (R, *addr_reg)],
            Instruction::ZStrx { src, addr_reg } => vec![(Z, *src), (R, *addr_reg)],

            Instruction::CvtIF { dst_f, src_i } => vec![(F, *dst_f), (R, *src_i)],
            Instruction::CvtFI { dst_i, src_f } => vec![(R, *dst_i), (F, *src_f)],
            Instruction::CvtFZ { dst_z, src_f } => vec![(Z, *dst_z), (F, *src_f)],
            Instruction::CvtZF { dst_f, src_z } => vec![(F, *dst_f), (Z, *src_z)],

            Instruction::Ecall { proc_id } => match proc_id {
                ProcId::PrintInt
                | ProcId::PrintChar
                | ProcId::PrintCmpx
                | ProcId::Exit
                | ProcId::DumpState => vec![(R, 0)],
                ProcId::PrintFloat => vec![(F, 0)],
                ProcId::PrintStr | ProcId::EprintStr => vec![(R, 0), (R, 1)],
                ProcId::PrintHist => vec![(R, 0), (R, 1), (R, 2)],
                ProcId::PrintArray => vec![(R, 0), (R, 1), (R, 2), (R, 3)],
                ProcId::DumpRegs => vec![],
            },

            Instruction::QPrep { dst, .. } => vec![(Q, *dst)],
            Instruction::QPreps { dst, z_start, count } => {
                std::iter::once((Q, *dst)).chain(run(Z, *z_start, 2 * *count as u16)).collect()
            }
            Instruction::QPrepR { dst, dist_reg } => vec![(Q, *dst), (R, *dist_reg)],
            Instruction::QPrepN { dst, qubit_count_reg, .. } => {
                vec![(Q, *dst), (R, *qubit_count_reg)]
            }
            Instruction::QPrepsm { dst, r_base, r_count } => {
                vec![(Q, *dst), (R, *r_base), (R, *r_count)]
            }
            Instruction::QMixed { dst, base_addr_reg, count_reg } => {
                vec![(Q, *dst), (R, *base_addr_reg), (R, *count_reg)]
            }
            Instruction::QEncode { dst, src_base, count, file_sel } => {
                let file = RegFile::from(*file_sel);
                std::iter::once((Q, *dst)).chain(run(file, *src_base, *count as u16)).collect()
            }
            Instruction::QKernel { dst, src, ctx0, ctx1, ctx2, .. } => {
                let mut regs = vec![(Q, *dst), (Q, *src), (R, *ctx0), (R, *ctx1)];
                regs.extend(ctx2.map(|r| (R, r)));
                regs
            }
            Instruction::QKernelF { dst, src, fctx0, fctx1, .. } => {
                vec![(Q, *dst), (Q, *src), (F, *fctx0), (F, *fctx1)]
            }
            Instruction::QKernelZ { dst, src, zctx0, zctx1, .. } => {
                vec![(Q, *dst), (Q, *src), (Z, *zctx0), (Z, *zctx1)]
            }
            Instruction::QObserve { dst_h, src_q, mode, ctx0, .. } => match mode {
                ObserveMode::Prob => vec![(H, *dst_h), (Q, *src_q), (R, *ctx0)],
                ObserveMode::Dist | ObserveMode::Sample => vec![(H, *dst_h), (Q, *src_q)],
            },
            Instruction::QLoad { dst_q, .. } => vec![(Q, *dst_q)],
            Instruction::QStore { src_q, .. } => vec![(Q, *src_q)],
            Instruction::QHadM { dst, src, mask_reg }
            | Instruction::QFlip { dst, src, mask_reg }
            | Instruction::QPhase { dst, src, mask_reg } => {
                vec![(Q, *dst), (Q, *src), (R, *mask_reg)]
            }
            Instruction::QCnot { dst, src, ctrl_qubit_reg: a, tgt_qubit_reg: b }
            | Instruction::QCz { dst, src, ctrl_qubit_reg: a, tgt_qubit_reg: b }
            | Instruction::QSwap { dst, src, qubit_a_reg: a, qubit_b_reg: b }
            | Instruction::QCustom { dst, src, base_addr_reg: a, dim_reg: b } => {
                vec![(Q, *dst), (Q, *src), (R, *a), (R, *b)]
            }
            Instruction::QRot { dst, src, qubit_reg, angle_freg, .. } => {
                vec![(Q, *dst), (Q, *src), (R, *qubit_reg), (F, *angle_freg)]
            }
            Instruction::QPtrace { dst, src, num_qubits_a_reg: reg }
            | Instruction::QReset { dst, src, qubit_reg: reg } => {
                vec![(Q, *dst), (Q, *src), (R, *reg)]
            }
            Instruction::QMeas { dst_r, src_q, qubit_reg: reg }
            | Instruction::QMeasP { dst_r, src_q, mask_reg: reg }
            | Instruction::QInfo { dst_r, src_q, arg_reg: reg, .. } => {
                vec![(R, *dst_r), (Q, *src_q), (R, *reg)]
            }
            Instruction::QInfoF { dst_f, src_q } => vec![(F, *dst_f), (Q, *src_q)],
            Instruction::QFrame { src_q, x_reg, z_reg } => {
                vec![(Q, *src_q), (R, *x_reg), (R, *z_reg)]
            }
            Instruction::QTensor { dst, src0, src1 } => vec![(Q, *dst), (Q, *src0), (Q, *src1)],
            Instruction::QXch { qa, qb } => vec![(Q, *qa), (Q, *qb)],

            // EXPECT also reads its eigenvalues' CMEM base from R[dst].
            Instruction::HReduce { src, dst, func } => {
                let out = match func.output_file() {
                    ReduceOutput::IntReg => R,
                    ReduceOutput::FloatReg => F,
                    ReduceOutput::ComplexReg => Z,
                };
                let mut regs = vec![(H, *src), (out, *dst)];
                if *func == ReduceFn::Expect {
                    regs.push((R, *dst));
                }
                regs
            }
        }
    }

    /// Call `f` with each register the instruction reads, as (file, index):
    /// the registers of [`registers`](Self::registers) that hold an input,
    /// without those it only writes. Registers an `ecall` chooses at run
    /// time (`print_str`'s arguments, `print_cmpx`'s Z register,
    /// `print_hist`'s H register, `dump_regs`) are not visited. A register
    /// can be visited twice.
    pub fn for_each_source(&self, mut f: impl FnMut(RegFile, u8)) {
        use RegFile::{F, H, Q, R, Z};
        // `count` registers of `file` from `base`, stopping at index 255.
        let mut run = |file: RegFile, base: u8, count: u16| {
            (0..count).filter_map(|i| u8::try_from(base as u16 + i).ok()).for_each(|r| f(file, r))
        };
        match self {
            Instruction::Nop
            | Instruction::Label(_)
            | Instruction::Jmp { .. }
            | Instruction::Call { .. }
            | Instruction::Ret
            | Instruction::Halt
            | Instruction::HFork
            | Instruction::HMerge
            | Instruction::HAtmS
            | Instruction::HAtmE
            | Instruction::JmpF { .. }
            | Instruction::JmpFN { .. }
            | Instruction::Jgt { .. }
            | Instruction::Jle { .. }
            | Instruction::Reti
            | Instruction::SetIV { .. }
            | Instruction::ILdi { .. }
            | Instruction::ILdm { .. }
            | Instruction::IQCfg { .. }
            | Instruction::ICCfg { .. }
            | Instruction::ITid { .. }
            | Instruction::FLdi { .. }
            | Instruction::FLdm { .. }
            | Instruction::ZLdi { .. }
            | Instruction::ZLdm { .. }
            | Instruction::QPrep { .. }
            | Instruction::QLoad { .. } => {}

            Instruction::IAdd { lhs, rhs, .. }
            | Instruction::ISub { lhs, rhs, .. }
            | Instruction::IMul { lhs, rhs, .. }
            | Instruction::IDiv { lhs, rhs, .. }
            | Instruction::IMod { lhs, rhs, .. }
            | Instruction::IAnd { lhs, rhs, .. }
            | Instruction::IOr { lhs, rhs, .. }
            | Instruction::IXor { lhs, rhs, .. }
            | Instruction::IEq { lhs, rhs, .. }
            | Instruction::ILt { lhs, rhs, .. }
            | Instruction::IGt { lhs, rhs, .. }
            | Instruction::ICmp { lhs, rhs } => {
                run(R, *lhs, 1);
                run(R, *rhs, 1);
            }
            Instruction::INot { src, .. }
            | Instruction::IInc { src, .. }
            | Instruction::IDec { src, .. }
            | Instruction::IMov { src, .. }
            | Instruction::IShl { src, .. }
            | Instruction::IShr { src, .. }
            | Instruction::IStr { src, .. }
            | Instruction::ICmpI { src, .. }
            | Instruction::Jif { pred: src, .. } => run(R, *src, 1),
            Instruction::ILdx { addr_reg, .. }
            | Instruction::FLdx { addr_reg, .. }
            | Instruction::ZLdx { addr_reg, .. } => run(R, *addr_reg, 1),
            Instruction::IStrx { src, addr_reg } => {
                run(R, *src, 1);
                run(R, *addr_reg, 1);
            }
            Instruction::FStrx { src, addr_reg } => {
                run(F, *src, 1);
                run(R, *addr_reg, 1);
            }
            Instruction::ZStrx { src, addr_reg } => {
                run(Z, *src, 1);
                run(R, *addr_reg, 1);
            }

            Instruction::FAdd { lhs, rhs, .. }
            | Instruction::FSub { lhs, rhs, .. }
            | Instruction::FMul { lhs, rhs, .. }
            | Instruction::FDiv { lhs, rhs, .. }
            | Instruction::FAtan2 { lhs, rhs, .. }
            | Instruction::FEq { lhs, rhs, .. }
            | Instruction::FLt { lhs, rhs, .. }
            | Instruction::FGt { lhs, rhs, .. } => {
                run(F, *lhs, 1);
                run(F, *rhs, 1);
            }
            Instruction::FMov { src, .. }
            | Instruction::FSin { src, .. }
            | Instruction::FCos { src, .. }
            | Instruction::FSqrt { src, .. }
            | Instruction::FStr { src, .. }
            | Instruction::CvtFI { src_f: src, .. }
            | Instruction::CvtFZ { src_f: src, .. } => run(F, *src, 1),

            Instruction::ZAdd { lhs, rhs, .. }
            | Instruction::ZSub { lhs, rhs, .. }
            | Instruction::ZMul { lhs, rhs, .. }
            | Instruction::ZDiv { lhs, rhs, .. } => {
                run(Z, *lhs, 1);
                run(Z, *rhs, 1);
            }
            Instruction::ZMov { src, .. }
            | Instruction::ZStr { src, .. }
            | Instruction::CvtZF { src_z: src, .. } => run(Z, *src, 1),
            Instruction::CvtIF { src_i, .. } => run(R, *src_i, 1),

            Instruction::Ecall { proc_id } => match proc_id {
                ProcId::PrintInt
                | ProcId::PrintChar
                | ProcId::PrintCmpx
                | ProcId::Exit
                | ProcId::DumpState => run(R, 0, 1),
                ProcId::PrintFloat => run(F, 0, 1),
                ProcId::PrintStr | ProcId::EprintStr => run(R, 0, 2),
                ProcId::PrintHist => run(R, 0, 3),
                ProcId::PrintArray => run(R, 0, 4),
                ProcId::DumpRegs => {}
            },

            Instruction::QPreps { z_start, count, .. } => run(Z, *z_start, 2 * *count as u16),
            Instruction::QPrepR { dist_reg: reg, .. }
            | Instruction::QPrepN { qubit_count_reg: reg, .. } => run(R, *reg, 1),
            Instruction::QPrepsm { r_base: a, r_count: b, .. }
            | Instruction::QMixed { base_addr_reg: a, count_reg: b, .. } => {
                run(R, *a, 1);
                run(R, *b, 1);
            }
            Instruction::QEncode { src_base, count, file_sel, .. } => {
                run(RegFile::from(*file_sel), *src_base, *count as u16)
            }
            Instruction::QKernel { src, ctx0, ctx1, ctx2, .. } => {
                run(Q, *src, 1);
                run(R, *ctx0, 1);
                run(R, *ctx1, 1);
                if let Some(r) = ctx2 {
                    run(R, *r, 1);
                }
            }
            Instruction::QKernelF { src, fctx0, fctx1, .. } => {
                run(Q, *src, 1);
                run(F, *fctx0, 1);
                run(F, *fctx1, 1);
            }
            Instruction::QKernelZ { src, zctx0, zctx1, .. } => {
                run(Q, *src, 1);
                run(Z, *zctx0, 1);
                run(Z, *zctx1, 1);
            }
            Instruction::QObserve { src_q, mode, ctx0, .. } => {
                run(Q, *src_q, 1);
                if *mode == ObserveMode::Prob {
                    run(R, *ctx0, 1);
                }
            }
            Instruction::QStore { src_q, .. } => run(Q, *src_q, 1),
            Instruction::QHadM { src, mask_reg: reg, .. }
            | Instruction::QFlip { src, mask_reg: reg, .. }
            | Instruction::QPhase { src, mask_reg: reg, .. }
            | Instruction::QPtrace { src, num_qubits_a_reg: reg, .. }
            | Instruction::QReset { src, qubit_reg: reg, .. }
            | Instruction::QMeas { src_q: src, qubit_reg: reg, .. }
            | Instruction::QMeasP { src_q: src, mask_reg: reg, .. }
            | Instruction::QInfo { src_q: src, arg_reg: reg, .. } => {
                run(Q, *src, 1);
                run(R, *reg, 1);
            }
            Instruction::QInfoF { src_q, .. } => run(Q, *src_q, 1),
            Instruction::QFrame { src_q, x_reg, z_reg } => {
                run(Q, *src_q, 1);
                run(R, *x_reg, 1);
                run(R, *z_reg, 1);
            }
            Instruction::QCnot { src, ctrl_qubit_reg: a, tgt_qubit_reg: b, .. }
            | Instruction::QCz { src, ctrl_qubit_reg: a, tgt_qubit_reg: b, .. }
            | Instruction::QSwap { src, qubit_a_reg: a, qubit_b_reg: b, .. }
            | Instruction::QCustom { src, base_addr_reg: a, dim_reg: b, .. } => {
                run(Q, *src, 1);
                run(R, *a, 1);
                run(R, *b, 1);
            }
            Instruction::QRot { src, qubit_reg, angle_freg, .. } => {
                run(Q, *src, 1);
                run(R, *qubit_reg, 1);
                run(F, *angle_freg, 1);
            }
            Instruction::QTensor { src0: a, src1: b, .. } | Instruction::QXch { qa: a, qb: b } => {
                run(Q, *a, 1);
                run(Q, *b, 1);
            }

            // EXPECT also reads its eigenvalues' CMEM base from R[dst].
            Instruction::HReduce { src, dst, func } => {
                run(H, *src, 1);
                if *func == ReduceFn::Expect {
                    run(R, *dst, 1);
                }
            }
        }
    }

    /// Call `f` with each flag the instruction reads: the one `jmpf` or
    /// `jmpfn` tests, and zf, nf and of for `jgt` and `jle`.
    pub fn for_each_flag_read(&self, mut f: impl FnMut(FlagId)) {
        match self {
            Instruction::JmpF { flag, .. } | Instruction::JmpFN { flag, .. } => f(*flag),
            Instruction::Jgt { .. } | Instruction::Jle { .. } => {
                [FlagId::Zf, FlagId::Nf, FlagId::Of].into_iter().for_each(f)
            }
            _ => {}
        }
    }

    /// Mutable access to the target; see [`Instruction::target`].
    pub fn target_mut(&mut self) -> Option<&mut String> {
        match self {
            Instruction::Jmp { target }
            | Instruction::Jif { target, .. }
            | Instruction::Call { target }
            | Instruction::JmpF { target, .. }
            | Instruction::JmpFN { target, .. }
            | Instruction::Jgt { target }
            | Instruction::Jle { target }
            | Instruction::SetIV { target, .. } => Some(target),
            _ => None,
        }
    }
}

/// What an instruction works on; see [`Instruction::class`]. The debugger's
/// `break class` takes these names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InstrClass {
    /// Integer arithmetic, logic, comparisons and moves (R registers).
    Integer,
    /// Float arithmetic, comparisons, moves and math (F registers).
    Float,
    /// Complex arithmetic and moves (Z registers).
    Complex,
    /// Conversions between register files.
    Conversion,
    /// Loads and stores between registers and CMEM.
    Memory,
    /// Jumps, calls, returns and halt.
    Branch,
    /// Quantum preparation, kernels, gates, measurement, QMEM and qxch.
    Quantum,
    /// Threads, atomic sections, flag jumps and H-register reductions.
    Hybrid,
    /// Interrupt handlers: reti and setiv.
    Interrupt,
    /// Host procedure calls.
    Ecall,
    /// Configuration and thread queries: iqcfg, iccfg and itid.
    Config,
    /// No operation: nop and labels.
    Nop,
}

impl InstrClass {
    /// Every class, in the order above.
    pub const ALL: [InstrClass; 12] = [
        InstrClass::Integer,
        InstrClass::Float,
        InstrClass::Complex,
        InstrClass::Conversion,
        InstrClass::Memory,
        InstrClass::Branch,
        InstrClass::Quantum,
        InstrClass::Hybrid,
        InstrClass::Interrupt,
        InstrClass::Ecall,
        InstrClass::Config,
        InstrClass::Nop,
    ];

    /// The class's name, in lowercase.
    pub fn name(self) -> &'static str {
        match self {
            InstrClass::Integer => "integer",
            InstrClass::Float => "float",
            InstrClass::Complex => "complex",
            InstrClass::Conversion => "conversion",
            InstrClass::Memory => "memory",
            InstrClass::Branch => "branch",
            InstrClass::Quantum => "quantum",
            InstrClass::Hybrid => "hybrid",
            InstrClass::Interrupt => "interrupt",
            InstrClass::Ecall => "ecall",
            InstrClass::Config => "config",
            InstrClass::Nop => "nop",
        }
    }

    /// The class named `name`, in any case.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|class| class.name().eq_ignore_ascii_case(name))
    }
}

/// The instruction index named by an `@N` target (`@` and decimal digits).
///
/// Decoding a binary without labels gives targets in this form; `N` counts
/// instructions as the program lists them, label lines included.
pub fn address_target(target: &str) -> Option<usize> {
    let digits = target.strip_prefix('@')?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse().ok()
}

// =============================================================================
// Type-safe ID enums
// =============================================================================

mod display;

use crate::error::CqamError;
use crate::register::RegFile;
use std::fmt;

/// Trap IDs for SetIV instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum TrapId {
    /// Arithmetic fault (division by zero, overflow).
    Arithmetic = 0,
    /// Quantum fidelity dropped below threshold.
    QuantumError = 1,
    /// Hybrid branch synchronization failure.
    SyncFailure = 2,
}

impl TryFrom<u8> for TrapId {
    type Error = CqamError;
    fn try_from(v: u8) -> Result<Self, CqamError> {
        match v {
            0 => Ok(TrapId::Arithmetic),
            1 => Ok(TrapId::QuantumError),
            2 => Ok(TrapId::SyncFailure),
            _ => Err(CqamError::InvalidId { domain: "TrapId", value: v }),
        }
    }
}

impl From<TrapId> for u8 {
    fn from(v: TrapId) -> u8 {
        v as u8
    }
}

impl fmt::Display for TrapId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl TrapId {
    /// Human-readable name.
    pub fn name(self) -> &'static str {
        match self {
            TrapId::Arithmetic => "arithmetic",
            TrapId::QuantumError => "quantum_error",
            TrapId::SyncFailure => "sync_failure",
        }
    }

    /// Parse from name string (case-insensitive) or numeric.
    pub fn from_token(token: &str) -> Option<Self> {
        match token.to_lowercase().as_str() {
            "arithmetic" => Some(TrapId::Arithmetic),
            "quantum_error" => Some(TrapId::QuantumError),
            "sync_failure" => Some(TrapId::SyncFailure),
            _ => token.parse::<u8>().ok().and_then(|v| Self::try_from(v).ok()),
        }
    }
}

/// Distribution IDs for QPrep / QPrepN.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum DistId {
    /// Zero state: delta distribution at |0>.
    Zero = 0,
    /// Uniform distribution: equal probability over all basis states.
    Uniform = 1,
    /// Bell state: correlated pair distribution.
    Bell = 2,
    /// GHZ state: multi-register correlation.
    Ghz = 3,
}

impl TryFrom<u8> for DistId {
    type Error = CqamError;
    fn try_from(v: u8) -> Result<Self, CqamError> {
        match v {
            0 => Ok(DistId::Zero),
            1 => Ok(DistId::Uniform),
            2 => Ok(DistId::Bell),
            3 => Ok(DistId::Ghz),
            _ => Err(CqamError::InvalidId { domain: "DistId", value: v }),
        }
    }
}

impl From<DistId> for u8 {
    fn from(v: DistId) -> u8 {
        v as u8
    }
}

impl fmt::Display for DistId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl DistId {
    /// Human-readable name.
    pub fn name(self) -> &'static str {
        match self {
            DistId::Uniform => "uniform",
            DistId::Zero => "zero",
            DistId::Bell => "bell",
            DistId::Ghz => "ghz",
        }
    }

    /// Parse from token: accepts "UNIFORM", "ZERO", "BELL", "GHZ" (any case)
    /// or numeric.
    pub fn from_token(token: &str) -> Option<Self> {
        match token.to_ascii_uppercase().as_str() {
            "ZERO" => Some(DistId::Zero),
            "UNIF" | "UNIFORM" => Some(DistId::Uniform),
            "BELL" => Some(DistId::Bell),
            "GHZS" | "GHZ" => Some(DistId::Ghz),
            _ => token.parse::<u8>().ok().and_then(|v| Self::try_from(v).ok()),
        }
    }
}

/// Kernel IDs for QKernel / QKernelF / QKernelZ.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum KernelId {
    /// Initialization kernel.
    Init = 0,
    /// Entanglement kernel.
    Entangle = 1,
    /// Quantum Fourier Transform.
    Fourier = 2,
    /// Grover diffusion operator.
    Diffuse = 3,
    /// Grover iteration (oracle + diffusion).
    GroverIter = 4,
    /// Diagonal rotation kernel.
    Rotate = 5,
    /// Phase shift kernel.
    PhaseShift = 6,
    /// Inverse Quantum Fourier Transform.
    FourierInv = 7,
    /// Controlled-U kernel.
    ControlledU = 8,
    /// Diagonal unitary kernel.
    DiagonalUnitary = 9,
    /// Permutation kernel.
    Permutation = 10,
}

impl TryFrom<u8> for KernelId {
    type Error = CqamError;
    fn try_from(v: u8) -> Result<Self, CqamError> {
        match v {
            0 => Ok(KernelId::Init),
            1 => Ok(KernelId::Entangle),
            2 => Ok(KernelId::Fourier),
            3 => Ok(KernelId::Diffuse),
            4 => Ok(KernelId::GroverIter),
            5 => Ok(KernelId::Rotate),
            6 => Ok(KernelId::PhaseShift),
            7 => Ok(KernelId::FourierInv),
            8 => Ok(KernelId::ControlledU),
            9 => Ok(KernelId::DiagonalUnitary),
            10 => Ok(KernelId::Permutation),
            _ => Err(CqamError::InvalidId { domain: "KernelId", value: v }),
        }
    }
}

impl From<KernelId> for u8 {
    fn from(v: KernelId) -> u8 {
        v as u8
    }
}

impl fmt::Display for KernelId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl KernelId {
    /// Four-letter assembly mnemonic.
    pub fn mnemonic(self) -> &'static str {
        match self {
            KernelId::Init => "UNIT",
            KernelId::Entangle => "ENTG",
            KernelId::Fourier => "QFFT",
            KernelId::Diffuse => "DIFF",
            KernelId::GroverIter => "GROV",
            KernelId::Rotate => "DROT",
            KernelId::PhaseShift => "PHSH",
            KernelId::FourierInv => "QIFT",
            KernelId::ControlledU => "CTLU",
            KernelId::DiagonalUnitary => "DIAG",
            KernelId::Permutation => "PERM",
        }
    }

    /// Human-readable name.
    pub fn name(self) -> &'static str {
        match self {
            KernelId::Init => "init",
            KernelId::Entangle => "entangle",
            KernelId::Fourier => "fourier",
            KernelId::Diffuse => "diffuse",
            KernelId::GroverIter => "grover_iter",
            KernelId::Rotate => "rotate",
            KernelId::PhaseShift => "phase_shift",
            KernelId::FourierInv => "fourier_inv",
            KernelId::ControlledU => "controlled_u",
            KernelId::DiagonalUnitary => "diagonal_unitary",
            KernelId::Permutation => "permutation",
        }
    }

    /// Whether `qkernel` may give the kernel a range, a sixth operand: the
    /// table kernels `diag` and `perm`, whose table may cover fewer qubits
    /// than the register.
    pub fn takes_range(self) -> bool {
        matches!(self, KernelId::DiagonalUnitary | KernelId::Permutation)
    }

    /// Parse from mnemonic string (any case).
    pub fn from_mnemonic(name: &str) -> Option<Self> {
        match name.to_ascii_uppercase().as_str() {
            "UNIT" => Some(KernelId::Init),
            "ENTG" => Some(KernelId::Entangle),
            "QFFT" => Some(KernelId::Fourier),
            "DIFF" => Some(KernelId::Diffuse),
            "GROV" => Some(KernelId::GroverIter),
            "DROT" => Some(KernelId::Rotate),
            "PHSH" => Some(KernelId::PhaseShift),
            "QIFT" => Some(KernelId::FourierInv),
            "CTLU" => Some(KernelId::ControlledU),
            "DIAG" => Some(KernelId::DiagonalUnitary),
            "PERM" => Some(KernelId::Permutation),
            _ => None,
        }
    }
}

/// PSW flag IDs for JmpF.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum FlagId {
    /// Zero flag.
    Zf = 0,
    /// Negative flag.
    Nf = 1,
    /// Overflow flag.
    Of = 2,
    /// Predicate flag.
    Pf = 3,
    /// Quantum active flag.
    Qf = 4,
    /// Superposition flag.
    Sf = 5,
    /// Entanglement flag.
    Ef = 6,
    /// Hybrid mode flag.
    Hf = 7,
    /// Decoherence flag (sticky).
    Df = 8,
    /// Collapsed flag (transient).
    Cf = 9,
    /// Forked flag.
    Fk = 10,
    /// Merged flag.
    Mg = 11,
    /// Interference flag.
    If = 12,
    /// Atomic section flag.
    Af = 13,
    /// Normalization warning flag (set by QPREPS/QPREPSM on unnormalized input).
    Nw = 14,
}

impl TryFrom<u8> for FlagId {
    type Error = CqamError;
    fn try_from(v: u8) -> Result<Self, CqamError> {
        match v {
            0 => Ok(FlagId::Zf),
            1 => Ok(FlagId::Nf),
            2 => Ok(FlagId::Of),
            3 => Ok(FlagId::Pf),
            4 => Ok(FlagId::Qf),
            5 => Ok(FlagId::Sf),
            6 => Ok(FlagId::Ef),
            7 => Ok(FlagId::Hf),
            8 => Ok(FlagId::Df),
            9 => Ok(FlagId::Cf),
            10 => Ok(FlagId::Fk),
            11 => Ok(FlagId::Mg),
            12 => Ok(FlagId::If),
            13 => Ok(FlagId::Af),
            14 => Ok(FlagId::Nw),
            _ => Err(CqamError::InvalidId { domain: "FlagId", value: v }),
        }
    }
}

impl From<FlagId> for u8 {
    fn from(v: FlagId) -> u8 {
        v as u8
    }
}

impl fmt::Display for FlagId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.mnemonic())
    }
}

impl FlagId {
    /// Two-letter mnemonic.
    pub fn mnemonic(self) -> &'static str {
        match self {
            FlagId::Zf => "ZF",
            FlagId::Nf => "NF",
            FlagId::Of => "OF",
            FlagId::Pf => "PF",
            FlagId::Qf => "QF",
            FlagId::Sf => "SF",
            FlagId::Ef => "EF",
            FlagId::Hf => "HF",
            FlagId::Df => "DF",
            FlagId::Cf => "CF",
            FlagId::Fk => "FK",
            FlagId::Mg => "MG",
            FlagId::If => "IF",
            FlagId::Af => "AF",
            FlagId::Nw => "NW",
        }
    }

    /// Parse from mnemonic string (any case).
    pub fn from_mnemonic(name: &str) -> Option<Self> {
        match name.to_ascii_uppercase().as_str() {
            "ZF" => Some(FlagId::Zf),
            "NF" => Some(FlagId::Nf),
            "OF" => Some(FlagId::Of),
            "PF" => Some(FlagId::Pf),
            "QF" => Some(FlagId::Qf),
            "SF" => Some(FlagId::Sf),
            "EF" => Some(FlagId::Ef),
            "HF" => Some(FlagId::Hf),
            "DF" => Some(FlagId::Df),
            "CF" => Some(FlagId::Cf),
            "FK" => Some(FlagId::Fk),
            "MG" => Some(FlagId::Mg),
            "IF" => Some(FlagId::If),
            "AF" => Some(FlagId::Af),
            "NW" => Some(FlagId::Nw),
            _ => None,
        }
    }
}

/// Observation mode IDs for QObserve.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ObserveMode {
    /// Full diagonal distribution.
    Dist = 0,
    /// Probability of basis state at index `R[ctx0]`.
    Prob = 1,
    // 2 is reserved (was AMP — removed: density matrix element access is not
    // physically realizable on hardware).
    /// Projective measurement sample.
    Sample = 3,
}

impl TryFrom<u8> for ObserveMode {
    type Error = CqamError;
    fn try_from(v: u8) -> Result<Self, CqamError> {
        match v {
            0 => Ok(ObserveMode::Dist),
            1 => Ok(ObserveMode::Prob),
            2 => Err(CqamError::InvalidId { domain: "ObserveMode", value: v }), // reserved (was AMP, removed)
            3 => Ok(ObserveMode::Sample),
            _ => Err(CqamError::InvalidId { domain: "ObserveMode", value: v }),
        }
    }
}

impl From<ObserveMode> for u8 {
    fn from(v: ObserveMode) -> u8 {
        v as u8
    }
}

impl fmt::Display for ObserveMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl ObserveMode {
    /// Human-readable name.
    pub fn name(self) -> &'static str {
        match self {
            ObserveMode::Dist => "dist",
            ObserveMode::Prob => "prob",
            ObserveMode::Sample => "sample",
        }
    }
}

/// What `qinfo` reads of a register's tracked structure. Masks have bit i
/// for qubit i (qubits 0..64).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum InfoSel {
    /// The qubits that may be entangled with qubit `R[arg_reg]` (its
    /// block, itself included). A qubit outside the register is an error.
    Block = 0,
    /// The qubits in a computational basis state the program determines.
    Known = 1,
    /// Those qubits' values (0 for the others).
    Values = 2,
    /// The Pauli frame's x bits: the qubits an X is pending on.
    XFrame = 3,
    /// The Pauli frame's z bits: the qubits a Z is pending on.
    ZFrame = 4,
    /// The qubits whose erasure the device heralded since the register's
    /// preparation (a leak out of the qubit space it detected): what the
    /// hardware says, not the program
    /// ([`QuantumBackend::heralded_erasures`](crate::quantum_backend::QuantumBackend::heralded_erasures)).
    Erased = 5,
}

impl InfoSel {
    /// Every selector, by value.
    pub const ALL: [InfoSel; 6] = [
        InfoSel::Block,
        InfoSel::Known,
        InfoSel::Values,
        InfoSel::XFrame,
        InfoSel::ZFrame,
        InfoSel::Erased,
    ];

    /// The text-format name.
    pub fn name(self) -> &'static str {
        match self {
            InfoSel::Block => "block",
            InfoSel::Known => "known",
            InfoSel::Values => "values",
            InfoSel::XFrame => "xframe",
            InfoSel::ZFrame => "zframe",
            InfoSel::Erased => "erased",
        }
    }

    /// The selector a name (any case) or number names.
    pub fn parse(token: &str) -> Option<Self> {
        let token = token.trim();
        if let Ok(v) = token.parse::<u8>() {
            return Self::try_from(v).ok();
        }
        Self::ALL.into_iter().find(|s| s.name().eq_ignore_ascii_case(token))
    }
}

impl TryFrom<u8> for InfoSel {
    type Error = CqamError;
    fn try_from(v: u8) -> Result<Self, CqamError> {
        Self::ALL
            .get(usize::from(v))
            .copied()
            .ok_or(CqamError::InvalidId { domain: "InfoSel", value: v })
    }
}

impl From<InfoSel> for u8 {
    fn from(v: InfoSel) -> u8 {
        v as u8
    }
}

impl fmt::Display for InfoSel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Which output register file a reduction function targets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReduceOutput {
    /// Result goes to integer register file (R).
    IntReg,
    /// Result goes to float register file (F).
    FloatReg,
    /// Result goes to complex register file (Z).
    ComplexReg,
}

/// Reduction function IDs for HReduce.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ReduceFn {
    Round = 0,
    Floor = 1,
    Ceil = 2,
    Trunc = 3,
    Abs = 4,
    Negate = 5,
    Magnitude = 6,
    Phase = 7,
    Real = 8,
    Imag = 9,
    Mean = 10,
    Mode = 11,
    Argmax = 12,
    Variance = 13,
    ConjZ = 14,
    NegateZ = 15,
    Expect = 16,
}

impl TryFrom<u8> for ReduceFn {
    type Error = CqamError;
    fn try_from(v: u8) -> Result<Self, CqamError> {
        match v {
            0 => Ok(ReduceFn::Round),
            1 => Ok(ReduceFn::Floor),
            2 => Ok(ReduceFn::Ceil),
            3 => Ok(ReduceFn::Trunc),
            4 => Ok(ReduceFn::Abs),
            5 => Ok(ReduceFn::Negate),
            6 => Ok(ReduceFn::Magnitude),
            7 => Ok(ReduceFn::Phase),
            8 => Ok(ReduceFn::Real),
            9 => Ok(ReduceFn::Imag),
            10 => Ok(ReduceFn::Mean),
            11 => Ok(ReduceFn::Mode),
            12 => Ok(ReduceFn::Argmax),
            13 => Ok(ReduceFn::Variance),
            14 => Ok(ReduceFn::ConjZ),
            15 => Ok(ReduceFn::NegateZ),
            16 => Ok(ReduceFn::Expect),
            _ => Err(CqamError::InvalidId { domain: "ReduceFn", value: v }),
        }
    }
}

impl From<ReduceFn> for u8 {
    fn from(v: ReduceFn) -> u8 {
        v as u8
    }
}

impl fmt::Display for ReduceFn {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl ReduceFn {
    /// Human-readable name.
    pub fn name(self) -> &'static str {
        match self {
            ReduceFn::Round => "round",
            ReduceFn::Floor => "floor",
            ReduceFn::Ceil => "ceil",
            ReduceFn::Trunc => "trunc",
            ReduceFn::Abs => "abs",
            ReduceFn::Negate => "negate",
            ReduceFn::Magnitude => "magnitude",
            ReduceFn::Phase => "phase",
            ReduceFn::Real => "real",
            ReduceFn::Imag => "imag",
            ReduceFn::Mean => "mean",
            ReduceFn::Mode => "mode",
            ReduceFn::Argmax => "argmax",
            ReduceFn::Variance => "variance",
            ReduceFn::ConjZ => "conj_z",
            ReduceFn::NegateZ => "negate_z",
            ReduceFn::Expect => "expect",
        }
    }

    /// Five-letter assembly mnemonic.
    pub fn mnemonic(self) -> &'static str {
        match self {
            ReduceFn::Round => "ROUND",
            ReduceFn::Floor => "FLOOR",
            ReduceFn::Ceil => "CEILI",
            ReduceFn::Trunc => "TRUNC",
            ReduceFn::Abs => "ABSOL",
            ReduceFn::Negate => "NEGAT",
            ReduceFn::Magnitude => "MAGNI",
            ReduceFn::Phase => "PHASE",
            ReduceFn::Real => "REALP",
            ReduceFn::Imag => "IMAGP",
            ReduceFn::Mean => "MEANT",
            ReduceFn::Mode => "MODEV",
            ReduceFn::Argmax => "ARGMX",
            ReduceFn::Variance => "VARNC",
            ReduceFn::ConjZ => "CONJZ",
            ReduceFn::NegateZ => "NEGTZ",
            ReduceFn::Expect => "EXPCT",
        }
    }

    /// Parse from mnemonic string (any case).
    pub fn from_mnemonic(name: &str) -> Option<Self> {
        match name.to_ascii_uppercase().as_str() {
            "ROUND" => Some(ReduceFn::Round),
            "FLOOR" => Some(ReduceFn::Floor),
            "CEILI" => Some(ReduceFn::Ceil),
            "TRUNC" => Some(ReduceFn::Trunc),
            "ABSOL" => Some(ReduceFn::Abs),
            "NEGAT" => Some(ReduceFn::Negate),
            "MAGNI" => Some(ReduceFn::Magnitude),
            "PHASE" => Some(ReduceFn::Phase),
            "REALP" => Some(ReduceFn::Real),
            "IMAGP" => Some(ReduceFn::Imag),
            "MEANT" => Some(ReduceFn::Mean),
            "MODEV" => Some(ReduceFn::Mode),
            "ARGMX" => Some(ReduceFn::Argmax),
            "VARNC" => Some(ReduceFn::Variance),
            "CONJZ" => Some(ReduceFn::ConjZ),
            "NEGTZ" => Some(ReduceFn::NegateZ),
            "EXPCT" => Some(ReduceFn::Expect),
            _ => None,
        }
    }

    /// Which register file the output goes to.
    pub fn output_file(self) -> ReduceOutput {
        match self {
            ReduceFn::Round
            | ReduceFn::Floor
            | ReduceFn::Ceil
            | ReduceFn::Trunc
            | ReduceFn::Abs
            | ReduceFn::Negate
            | ReduceFn::Mode
            | ReduceFn::Argmax => ReduceOutput::IntReg,
            ReduceFn::Magnitude
            | ReduceFn::Phase
            | ReduceFn::Real
            | ReduceFn::Imag
            | ReduceFn::Mean
            | ReduceFn::Variance
            | ReduceFn::Expect => ReduceOutput::FloatReg,
            ReduceFn::ConjZ | ReduceFn::NegateZ => ReduceOutput::ComplexReg,
        }
    }
}

/// Rotation axis for QROT instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum RotAxis {
    /// Rotation about X axis.
    X = 0,
    /// Rotation about Y axis.
    Y = 1,
    /// Rotation about Z axis.
    Z = 2,
}

impl TryFrom<u8> for RotAxis {
    type Error = CqamError;
    fn try_from(v: u8) -> Result<Self, CqamError> {
        match v {
            0 => Ok(RotAxis::X),
            1 => Ok(RotAxis::Y),
            2 => Ok(RotAxis::Z),
            _ => Err(CqamError::InvalidId { domain: "RotAxis", value: v }),
        }
    }
}

impl From<RotAxis> for u8 {
    fn from(v: RotAxis) -> u8 {
        v as u8
    }
}

impl fmt::Display for RotAxis {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl RotAxis {
    /// Human-readable name.
    pub fn name(self) -> &'static str {
        match self {
            RotAxis::X => "X",
            RotAxis::Y => "Y",
            RotAxis::Z => "Z",
        }
    }
}

/// Register file selector for QEncode instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum FileSel {
    /// Integer register file.
    RFile = 0,
    /// Float register file.
    FFile = 1,
    /// Complex register file.
    ZFile = 2,
}

impl TryFrom<u8> for FileSel {
    type Error = CqamError;
    fn try_from(v: u8) -> Result<Self, CqamError> {
        match v {
            0 => Ok(FileSel::RFile),
            1 => Ok(FileSel::FFile),
            2 => Ok(FileSel::ZFile),
            _ => Err(CqamError::InvalidId { domain: "FileSel", value: v }),
        }
    }
}

impl From<FileSel> for u8 {
    fn from(v: FileSel) -> u8 {
        v as u8
    }
}

impl fmt::Display for FileSel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl FileSel {
    /// Short name.
    pub fn name(self) -> &'static str {
        match self {
            FileSel::RFile => "R",
            FileSel::FFile => "F",
            FileSel::ZFile => "Z",
        }
    }
}

/// Built-in procedure IDs for ECALL instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ProcId {
    /// Print `R[0]` as a signed decimal integer followed by newline.
    PrintInt = 0,
    /// Print `F[0]` as a floating-point number followed by newline.
    PrintFloat = 1,
    /// Print formatted string from CMEM.
    PrintStr = 2,
    /// Print the Unicode character `R[0]` (no newline).
    PrintChar = 3,
    /// Debug dump: print all non-zero registers to stderr.
    DumpRegs = 4,
    /// Print H register histogram to stdout.
    PrintHist = 5,
    /// Print `Z[R[0]]` as `a + ib` or `a - ib` to stdout.
    PrintCmpx = 6,
    /// End the thread as HALT does, with exit status `R[0]` (0-255).
    Exit = 7,
    /// Print formatted string from CMEM to stderr, as `PrintStr` does to
    /// stdout.
    EprintStr = 8,
    /// Print the state in `Q[R[0]]` to stderr: its amplitudes, or its
    /// density matrix's elements (a simulator's backend only).
    DumpState = 9,
    /// Print the `R[1]` values at CMEM address `R[0]`, of kind `R[2]`
    /// (0 int, 1 float, 2 complex), as `[a, b, c]` to stdout.
    PrintArray = 10,
}

impl TryFrom<u8> for ProcId {
    type Error = CqamError;
    fn try_from(v: u8) -> Result<Self, CqamError> {
        match v {
            0 => Ok(ProcId::PrintInt),
            1 => Ok(ProcId::PrintFloat),
            2 => Ok(ProcId::PrintStr),
            3 => Ok(ProcId::PrintChar),
            4 => Ok(ProcId::DumpRegs),
            5 => Ok(ProcId::PrintHist),
            6 => Ok(ProcId::PrintCmpx),
            7 => Ok(ProcId::Exit),
            8 => Ok(ProcId::EprintStr),
            9 => Ok(ProcId::DumpState),
            10 => Ok(ProcId::PrintArray),
            _ => Err(CqamError::InvalidId { domain: "ProcId", value: v }),
        }
    }
}

impl From<ProcId> for u8 {
    fn from(v: ProcId) -> u8 {
        v as u8
    }
}

impl fmt::Display for ProcId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl ProcId {
    /// Canonical name string.
    pub fn name(self) -> &'static str {
        match self {
            ProcId::PrintInt => "PRINT_INT",
            ProcId::PrintFloat => "PRINT_FLOAT",
            ProcId::PrintStr => "PRINT_STR",
            ProcId::PrintChar => "PRINT_CHAR",
            ProcId::DumpRegs => "DUMP_REGS",
            ProcId::PrintHist => "PRINT_HIST",
            ProcId::PrintCmpx => "PRINT_CMPX",
            ProcId::Exit => "EXIT",
            ProcId::EprintStr => "EPRINT_STR",
            ProcId::DumpState => "DUMP_STATE",
            ProcId::PrintArray => "PRINT_ARRAY",
        }
    }

    /// Parse from name string (any case).
    pub fn from_name(name: &str) -> Option<Self> {
        match name.to_ascii_uppercase().as_str() {
            "PRINT_INT" => Some(ProcId::PrintInt),
            "PRINT_FLOAT" => Some(ProcId::PrintFloat),
            "PRINT_STR" => Some(ProcId::PrintStr),
            "PRINT_CHAR" => Some(ProcId::PrintChar),
            "DUMP_REGS" => Some(ProcId::DumpRegs),
            "PRINT_HIST" => Some(ProcId::PrintHist),
            "PRINT_CMPX" => Some(ProcId::PrintCmpx),
            "EXIT" => Some(ProcId::Exit),
            "EPRINT_STR" => Some(ProcId::EprintStr),
            "DUMP_STATE" => Some(ProcId::DumpState),
            "PRINT_ARRAY" => Some(ProcId::PrintArray),
            _ => None,
        }
    }
}
