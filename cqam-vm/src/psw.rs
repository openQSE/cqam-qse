//! Program Status Word (PSW) for the CQAM virtual machine.
//!
//! Holds all condition flags (arithmetic, quantum state, hybrid control),
//! trap flags, and provides methods for updating flags from instruction results
//! and for querying pending traps in priority order.

use cqam_core::instruction::FlagId;
use cqam_core::tag::MeasTag;

/// Program Status Word: holds all condition, quantum, hybrid, and trap flags.
///
/// Condition flags are updated by arithmetic, comparison, and quantum
/// instructions. Trap flags are set by runtime faults and checked by the ISR
/// dispatch loop after each instruction. The flag IDs used by `JMPF` and
/// `get_flag` are defined by [`cqam_core::instruction::FlagId`].
#[derive(Debug, Default, Clone)]
pub struct ProgramStateWord {
    // --- Classical condition flags ---
    /// Zero flag: set when the last arithmetic result was zero.
    pub zf: bool,
    /// Negative flag: set when the last arithmetic result was negative.
    pub nf: bool,
    /// Overflow flag: set on signed integer overflow (not yet fully implemented).
    pub of: bool,
    /// Predicate flag: set by comparison instructions (IEq, ILt, FEq, etc.).
    pub pf: bool,

    // --- Quantum state flags ---
    /// Quantum section active: set by QPREP, cleared by QOBSERVE.
    /// Acts as a section delimiter, not a register occupancy tracker.
    pub qf: bool,
    /// Superposition intent: the last quantum operation intends to
    /// create or maintain superposition.
    pub sf: bool,
    /// Entanglement intent: the last quantum operation intends to
    /// create or maintain entanglement.
    pub ef: bool,
    /// Interference intent: the last quantum operation intends to
    /// use interference to prune computational paths.
    pub inf: bool,
    /// Decohered: the last QOBSERVE collapsed a quantum register.
    pub df: bool,
    /// Collapsed: a measurement outcome has been stored in an H register.
    pub cf: bool,

    // --- Hybrid execution context flags ---
    /// Hybrid mode: the VM is inside an HFORK/HMERGE block.
    pub hf: bool,
    /// Forked: at least one parallel thread has been spawned (HFORK executed).
    pub forked: bool,
    /// Merged: a HMERGE has completed since the last HFORK.
    pub merged: bool,
    /// Atomic section: inside HATMS/HATME block.
    pub af: bool,

    // --- Trap and interrupt flags ---
    /// Arithmetic trap: set by IDIV or IMOD with a zero divisor.
    /// Dispatched as a maskable interrupt in the ISR loop.
    pub trap_arith: bool,
    /// Halt trap: set by HALT or by the max-cycles limit.
    /// Non-maskable; causes the runner loop to terminate.
    pub trap_halt: bool,
    /// Quantum error interrupt: set when fidelity drops below threshold.
    pub int_quantum_err: bool,
    /// Synchronization failure interrupt: set when HMERGE cannot join threads.
    pub int_sync_fail: bool,

    // --- QPREPS/QPREPSM warning flags ---
    /// Normalization warning: set when QPREPS/QPREPSM received unnormalized
    /// amplitudes that were auto-corrected. Sticky, as IEEE 754 status
    /// flags are: a later QPREPS/QPREPSM that needs no correction leaves
    /// it set, so a program that loads many states checks it once. A named
    /// preparation (QPREP, QPREPR, QPREPN) clears it, as it clears df.
    pub norm_warn: bool,

    // --- Measurement tags ---
    /// What zf, nf, of and pf (in that order) owe to mid-circuit
    /// measurements: the tag of the instruction that last wrote each, which
    /// writes it through [`set_zf`](Self::set_zf) and the like.
    pub arith_tags: [MeasTag; 4],
    /// The tag the flags written now take: the executing instruction's
    /// inputs ([`MeasTag::NONE`] between instructions).
    pub write_tag: MeasTag,
    /// Whether df's value is unknown: false, but an operation since the
    /// last preparation left a state the selected decoherence monitor
    /// could not read (a QPU, whose purity no one sees), so df may be
    /// wrong. Reading df then stops the program.
    pub df_unknown: bool,
}

impl ProgramStateWord {
    /// Number of flags with an ID ([`FlagId`]): [`get_flag`](Self::get_flag)
    /// reads IDs `0..FLAG_COUNT`.
    pub const FLAG_COUNT: usize = FlagId::Nw as usize + 1;

    /// Create a new zero-initialised PSW with all flags cleared.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set zf; it takes the write tag.
    pub fn set_zf(&mut self, value: bool) {
        self.zf = value;
        self.arith_tags[0] = self.write_tag;
    }

    /// Set nf; it takes the write tag.
    pub fn set_nf(&mut self, value: bool) {
        self.nf = value;
        self.arith_tags[1] = self.write_tag;
    }

    /// Set of; it takes the write tag.
    pub fn set_of(&mut self, value: bool) {
        self.of = value;
        self.arith_tags[2] = self.write_tag;
    }

    /// Set pf; it takes the write tag.
    pub fn set_pf(&mut self, value: bool) {
        self.pf = value;
        self.arith_tags[3] = self.write_tag;
    }

    /// The tag of flag `flag`: an arithmetic flag's (zf, nf, of, pf), or
    /// [`MeasTag::NONE`] for the others, which no measurement outcome sets.
    pub fn flag_tag(&self, flag: FlagId) -> MeasTag {
        self.arith_tags.get(u8::from(flag) as usize).copied().unwrap_or_default()
    }

    /// Reset all flags to their default (false/cleared) state.
    pub fn clear(&mut self) {
        *self = Self::default();
    }

    /// Update arithmetic flags from an integer result value.
    pub fn update_from_arithmetic(&mut self, value: i64) {
        self.set_zf(value == 0);
        self.set_nf(value < 0);
        self.set_of(false);
    }

    /// Update arithmetic flags from an integer result with overflow info.
    pub fn update_from_arithmetic_with_overflow(&mut self, value: i64, overflowed: bool) {
        self.set_zf(value == 0);
        self.set_nf(value < 0);
        self.set_of(overflowed);
    }

    /// Update arithmetic flags from a float result value.
    pub fn update_from_float_arithmetic(&mut self, value: f64) {
        self.set_zf(value == 0.0);
        self.set_nf(value < 0.0);
        self.set_of(value.is_infinite());
    }

    /// Update arithmetic flags from a complex result value.
    pub fn update_from_complex_arithmetic(&mut self, re: f64, im: f64) {
        self.set_zf(re == 0.0 && im == 0.0);
        self.set_nf(false); // complex numbers have no total ordering
        self.set_of(re.is_infinite() || im.is_infinite());
    }

    /// Update the predicate flag from a boolean result.
    pub fn update_from_predicate(&mut self, result: bool) {
        self.set_pf(result);
    }

    /// Update quantum state flags from the decoherence monitor's `reading`
    /// of a register, in [0, 1]: 1 when it sees no sign of error (see
    /// `MonitorReadings::reading`: the purity, 0 once a trajectory has
    /// jumped, or the estimated success probability).
    ///
    /// Sets qf=true (callers always have a live register).
    /// SF, EF, and IF are NOT set here -- they are intent-based flags set
    /// directly by each quantum operation handler.
    /// QOBSERVE unconditionally clears qf (section delimiter semantics).
    /// Raises int_quantum_err when the reading drops below the threshold.
    pub fn update_from_qmeta(&mut self, reading: f64, threshold: f64) {
        self.qf = true;

        // DF is sticky: only set (pure->mixed transition, or a jump), never
        // cleared here.
        if reading < 1.0 - 1e-10 {
            self.mark_decohered();
        }

        // CF is transient: any new quantum kernel supersedes stale measurement signal.
        self.cf = false;

        if threshold > 0.0 && reading < threshold {
            self.int_quantum_err = true;
        }
    }

    /// Mark that decoherence has occurred (sticky flag).
    pub fn mark_decohered(&mut self) {
        self.df = true;
        self.df_unknown = false;
    }

    /// Update quantum state flags after an operation whose state the
    /// selected decoherence monitor cannot read: as
    /// [`update_from_qmeta`](Self::update_from_qmeta), but df, unless
    /// already set, becomes unknown, and no trap can be raised.
    pub fn mark_unmonitored(&mut self) {
        self.qf = true;
        self.cf = false;
        if !self.df {
            self.df_unknown = true;
        }
    }

    /// Mark that a measurement result has been collapsed into a hybrid register.
    pub fn mark_collapsed(&mut self) {
        self.cf = true;
    }

    /// Clear the collapsed flag (e.g., after HREDUCE consumes the result).
    pub fn clear_collapsed(&mut self) {
        self.cf = false;
    }

    /// Clear the decoherence flag (e.g., after QPREP re-initialises the register).
    pub fn clear_decoherence(&mut self) {
        self.df = false;
        self.df_unknown = false;
    }

    /// Clear all maskable trap/interrupt flags.
    ///
    /// Called by RETI to acknowledge that the interrupt handler has
    /// completed servicing the trap. Clears:
    /// - trap_arith
    /// - int_quantum_err
    /// - int_sync_fail
    ///
    /// Does NOT clear trap_halt (that is an NMI-level flag).
    pub fn clear_maskable_traps(&mut self) {
        self.trap_arith = false;
        self.int_quantum_err = false;
        self.int_sync_fail = false;
    }

    /// Read a PSW flag by numeric ID.
    ///
    /// Flag IDs (matching `flag_id` constants in `instruction.rs`):
    ///   0 = ZF (zero)
    ///   1 = NF (negative)
    ///   2 = OF (overflow)
    ///   3 = PF (predicate)
    ///   4 = QF (quantum active)
    ///   5 = SF (superposition)
    ///   6 = EF (entanglement)
    ///   7 = HF (hybrid mode)
    ///   8..=14 = DF, CF, FK, MG, IF, AF, NW
    ///
    /// IDs run from 0 to [`FLAG_COUNT`](Self::FLAG_COUNT) - 1.
    /// Returns `false` for any unrecognized flag ID.
    pub fn get_flag(&self, flag_id: u8) -> bool {
        match flag_id {
            0 => self.zf,
            1 => self.nf,
            2 => self.of,
            3 => self.pf,
            4 => self.qf,
            5 => self.sf,
            6 => self.ef,
            7 => self.hf,
            8 => self.df,
            9 => self.cf,
            10 => self.forked,
            11 => self.merged,
            12 => self.inf,
            13 => self.af,
            14 => self.norm_warn,
            _ => false,
        }
    }

    /// Check for pending interrupts.
    ///
    /// Returns the highest-priority pending trap, if any.
    /// Priority order: trap_halt > trap_arith > int_quantum_err > int_sync_fail.
    pub fn check_pending_traps(&self) -> Option<PendingTrap> {
        if self.trap_halt {
            Some(PendingTrap::Halt)
        } else if self.trap_arith {
            Some(PendingTrap::Arithmetic)
        } else if self.int_quantum_err {
            Some(PendingTrap::QuantumError)
        } else if self.int_sync_fail {
            Some(PendingTrap::SyncFailure)
        } else {
            None
        }
    }
}

/// Pending trap enumeration for [`ProgramStateWord::check_pending_traps`].
///
/// This is a local convenience type used to communicate trap priority to the
/// runner loop. The authoritative two-level NMI/maskable hierarchy is defined
/// in [`crate::isr`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PendingTrap {
    /// Halt trap (non-maskable): HALT instruction or max-cycle limit reached.
    Halt,
    /// Arithmetic trap (maskable): division by zero or overflow.
    Arithmetic,
    /// Quantum error trap (maskable): fidelity dropped below threshold.
    QuantumError,
    /// Synchronization failure trap (maskable): HMERGE thread join failed.
    SyncFailure,
}
