//! Interrupt service routine (ISR) table and trap handling.
//!
//! Implements a two-level interrupt model: non-maskable interrupts (NMI) that
//! always fire, and maskable interrupts that are gated by an enable flag.
//! Handlers are registered as instruction-index addresses in the running program.

use std::collections::HashMap;
use std::fmt;
use crate::context::ExecutionContext;

// --- Trap type hierarchy -----------------------------------------------------

/// Non-maskable traps that always fire regardless of the interrupt enable flag.
/// These represent unrecoverable or critical conditions.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum NmiTrap {
    /// Explicit HALT instruction encountered.
    Halt,
    /// Program counter went out of bounds (past end of program without HALT).
    IllegalPC,
}

/// Maskable traps that are gated by the `enable_interrupts` configuration.
/// These represent recoverable conditions.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum MaskableTrap {
    /// Arithmetic fault (division by zero, overflow, etc.).
    Arithmetic,
    /// Quantum fidelity dropped below threshold.
    QuantumError,
    /// Hybrid branch synchronization failure.
    SyncFailure,
}

impl MaskableTrap {
    /// Every maskable trap, in dispatch priority order.
    pub const ALL: [MaskableTrap; 3] =
        [MaskableTrap::Arithmetic, MaskableTrap::QuantumError, MaskableTrap::SyncFailure];

    /// The trap's name as used in messages, e.g. `QuantumError`.
    pub fn name(&self) -> &'static str {
        match self {
            MaskableTrap::Arithmetic => "Arithmetic",
            MaskableTrap::QuantumError => "QuantumError",
            MaskableTrap::SyncFailure => "SyncFailure",
        }
    }

    /// Whether this trap was raised and not yet dispatched; clears the flag.
    fn take_pending(&self, ctx: &mut ExecutionContext) -> bool {
        let flag = match self {
            MaskableTrap::Arithmetic => &mut ctx.psw.trap_arith,
            MaskableTrap::QuantumError => &mut ctx.psw.int_quantum_err,
            MaskableTrap::SyncFailure => &mut ctx.psw.int_sync_fail,
        };
        std::mem::take(flag)
    }
}

impl fmt::Display for MaskableTrap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// A maskable trap that halted a thread because no handler was installed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnhandledTrap {
    pub trap: MaskableTrap,
    /// Address of the instruction that raised the trap.
    pub pc: usize,
    /// The SPMD thread that halted (0 outside HFORK..HMERGE).
    pub thread_id: u16,
}

/// What to do with a raised maskable trap that has no handler installed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnhandledAction {
    /// The architectural default: halt the thread and record the trap in
    /// `ctx.unhandled_traps`. Runners always use this.
    Halt,
    /// Acknowledge the trap without halting. For front ends such as the
    /// debugger, which may pause before the halt or explore past it; the
    /// caller is responsible for reporting the departure from the default.
    Suppress,
}

/// Dispatch the maskable traps raised by the instruction at `instr_pc`,
/// with the architectural default for traps that have no handler (halt).
///
/// Returns the trap that halted the thread, if one did.
pub fn dispatch_pending_traps(ctx: &mut ExecutionContext, instr_pc: usize) -> Option<UnhandledTrap> {
    dispatch_pending_traps_with(ctx, instr_pc, |_| UnhandledAction::Halt)
}

/// Dispatch the maskable traps raised by the instruction at `instr_pc`, in
/// priority order (Arithmetic, QuantumError, SyncFailure), acknowledging
/// each. With interrupts disabled (`ctx.config.enable_interrupts`) they are
/// discarded. A trap with a handler installed by SETIV jumps to it. For a
/// trap with no handler, `on_unhandled` decides between the architectural
/// default and suppressing it.
///
/// Returns the first trap that halted the thread, if any.
pub fn dispatch_pending_traps_with(
    ctx: &mut ExecutionContext,
    instr_pc: usize,
    mut on_unhandled: impl FnMut(&MaskableTrap) -> UnhandledAction,
) -> Option<UnhandledTrap> {
    let mut halted_by = None;
    for trap in MaskableTrap::ALL {
        if !trap.take_pending(ctx) || !ctx.config.enable_interrupts {
            continue;
        }
        let as_trap = Trap::Maskable(trap.clone());
        if let Some(handler) = ctx.isr_table.get_handler(&as_trap) {
            handle_trap(as_trap, ctx, Some(handler), true);
            continue;
        }
        if on_unhandled(&trap) == UnhandledAction::Suppress {
            continue;
        }
        ctx.psw.trap_halt = true;
        let record = UnhandledTrap { trap, pc: instr_pc, thread_id: ctx.thread_id };
        ctx.unhandled_traps.push(record.clone());
        halted_by.get_or_insert(record);
    }
    halted_by
}

/// Unified trap type that can be either NMI or maskable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Trap {
    /// Non-maskable interrupt.
    Nmi(NmiTrap),
    /// Maskable interrupt.
    Maskable(MaskableTrap),
}

// --- ISR vector table --------------------------------------------------------

/// Interrupt Service Routine vector table.
///
/// Maps trap types to handler addresses (instruction indices in the program).
/// When a trap fires and has a registered handler, execution jumps to the
/// handler address. The current PC is pushed onto the call stack so that
/// a RET instruction can resume execution after the handler.
///
/// If no handler is registered for a trap, the default behavior applies:
/// - NMI Halt: sets trap_halt flag
/// - NMI IllegalPC: sets trap_halt flag
/// - Maskable Arithmetic: sets trap_arith flag, continues with default value
/// - Maskable QuantumError: sets int_quantum_err flag
/// - Maskable SyncFailure: sets int_sync_fail flag
#[derive(Clone)]
pub struct IsrTable {
    /// Handlers for non-maskable interrupts.
    nmi_handlers: HashMap<NmiTrap, usize>,

    /// Handlers for maskable interrupts.
    maskable_handlers: HashMap<MaskableTrap, usize>,
}

impl IsrTable {
    /// Create a new ISR table with no handlers registered.
    pub fn new() -> Self {
        Self {
            nmi_handlers: HashMap::new(),
            maskable_handlers: HashMap::new(),
        }
    }

    /// Register a handler for a trap type.
    ///
    /// `handler_addr` is the instruction index in the program to jump to
    /// when the trap fires.
    pub fn set_handler(&mut self, trap: &Trap, handler_addr: usize) {
        match trap {
            Trap::Nmi(nmi) => {
                self.nmi_handlers.insert(nmi.clone(), handler_addr);
            }
            Trap::Maskable(maskable) => {
                self.maskable_handlers.insert(maskable.clone(), handler_addr);
            }
        }
    }

    /// Look up the handler address for a trap type.
    ///
    /// Returns `None` if no handler is registered.
    pub fn get_handler(&self, trap: &Trap) -> Option<usize> {
        match trap {
            Trap::Nmi(nmi) => self.nmi_handlers.get(nmi).copied(),
            Trap::Maskable(maskable) => self.maskable_handlers.get(maskable).copied(),
        }
    }
}

impl Default for IsrTable {
    fn default() -> Self {
        Self::new()
    }
}

// --- Trap handling -----------------------------------------------------------

/// Handle a trap according to the two-level interrupt model.
///
/// - NMI traps always fire. If a handler address is provided, execution jumps
///   to the handler (with the current PC saved on the call stack for RETI).
///   If no handler is provided, the default action (usually halt) applies.
///
/// - Maskable traps check `enable_interrupts`. If interrupts are disabled,
///   the trap is silently ignored. If enabled, the handler is invoked (or
///   default action applies if no handler is provided).
///
/// # Parameters
///
/// - `trap`: The trap to handle.
/// - `ctx`: The execution context.
/// - `handler_addr`: Pre-looked-up handler address (avoids borrow conflict
///   since IsrTable lives inside ExecutionContext).
/// - `enable_interrupts`: Whether maskable interrupts are enabled.
pub fn handle_trap(
    trap: Trap,
    ctx: &mut ExecutionContext,
    handler_addr: Option<usize>,
    enable_interrupts: bool,
) {
    match &trap {
        Trap::Nmi(nmi) => {
            // NMI always fires
            if let Some(addr) = handler_addr {
                ctx.call_stack.push(ctx.pc);
                ctx.pc = addr;
            } else {
                // Default NMI behavior
                match nmi {
                    NmiTrap::Halt => {
                        ctx.psw.trap_halt = true;
                    }
                    NmiTrap::IllegalPC => {
                        log::error!("TRAP: Illegal PC at {}", ctx.pc);
                        ctx.psw.trap_halt = true;
                    }
                }
            }
        }

        Trap::Maskable(maskable) => {
            if !enable_interrupts {
                // Interrupts disabled: silently ignore
                return;
            }

            if let Some(addr) = handler_addr {
                ctx.call_stack.push(ctx.pc);
                ctx.pc = addr;
            } else {
                // Default maskable behavior
                match maskable {
                    MaskableTrap::Arithmetic => {
                        ctx.psw.trap_halt = true;
                    }
                    MaskableTrap::QuantumError => {
                        ctx.psw.trap_halt = true;
                    }
                    MaskableTrap::SyncFailure => {
                        ctx.psw.trap_halt = true;
                    }
                }
            }
        }
    }
}
