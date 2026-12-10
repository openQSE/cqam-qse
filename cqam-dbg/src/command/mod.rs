//! Command parser and dispatcher for the debugger command language.

pub mod exec;
pub mod parse;

use cqam_sim::noise::NoiseMethod;

/// A parsed debugger command.
#[derive(Debug, Clone)]
pub enum Command {
    // Execution control
    Step(usize),
    Next,
    Continue,
    Run,
    /// `run to`, `until`, `advance`.
    RunTo(Location),
    Finish,

    // HFORK worker threads
    /// Select the thread the panes show and `step` steps (`None`: show
    /// which one is selected).
    Thread(Option<u16>),

    // Breakpoints
    BreakAddr(usize, Option<String>), // address, optional condition string
    BreakLabel(String, Option<String>), // label, optional condition string
    BreakLine(usize, Option<String>), // 1-based source line, optional condition string
    BreakClass(String),
    /// A `break` command whose breakpoint is deleted when first hit.
    TBreak(Box<Command>),
    Delete(DeleteTarget),
    Enable(usize),
    Disable(usize),

    // Watchpoints
    Watch(String),
    Unwatch(UnwatchTarget),

    // Inspection
    Print(PrintTarget),
    /// The code around a location, or around the PC (`None`; a second
    /// `list` goes on where the first stopped).
    List(Option<Location>),
    /// Print this after every stop (its text and what to print), or, with
    /// `None`, every display now.
    Display(Option<(String, PrintTarget)>),
    Undisplay(DeleteTarget),
    Info(InfoSubcommand),

    // Display settings
    SetThreshold(f64),
    SetTopK(usize),
    SetQReg(u8),
    Focus(FocusTarget),

    // Quantum backend settings (applied by restarting the program)
    /// `true` = density matrix, `false` = statevector.
    SetBackend(bool),
    /// Noise profile name or `.toml` path; `None` turns noise off.
    SetNoise(Option<String>),
    /// `None` selects the method from the register size.
    SetNoiseMethod(Option<NoiseMethod>),
    /// `None` picks a new random seed.
    SetSeed(Option<u64>),

    // Execution semantics
    /// Purity below which QuantumError is raised (0 = off). Applies at once.
    SetFidelityThreshold(f64),
    /// Cycle limit.
    SetMaxCycles(usize),
    /// Write a register or a CMEM cell (`set var`).
    SetVar(crate::engine::Assignment),
    /// Density-matrix memory limit in GiB (0 = unlimited).
    SetDmLimit(f64),
    /// What to do with unhandled traps of these kinds (thread 0).
    Trap(Vec<cqam_vm::isr::MaskableTrap>, crate::engine::TrapPolicy),

    // Program control
    Load(String),
    Restart,
    Quit,
    Help(Option<String>),

    // Internal
    Empty,
}

/// A place in the program: an address, a label or a source line.
#[derive(Debug, Clone)]
pub enum Location {
    Addr(usize),
    Label(String),
    /// A 1-based source line.
    Line(usize),
}

/// Target for `delete`.
#[derive(Debug, Clone)]
pub enum DeleteTarget {
    Id(usize),
    All,
}

/// Target for `unwatch`.
#[derive(Debug, Clone)]
pub enum UnwatchTarget {
    Register(String),
    All,
}

/// Target for `print`.
#[derive(Debug, Clone)]
pub enum PrintTarget {
    Register(String),
    CmemAddr(u32),
    CmemRange(u32, u32),
}

/// Subcommand for `info`.
#[derive(Debug, Clone)]
pub enum InfoSubcommand {
    Breakpoints,
    Watchpoints,
    Registers(Option<String>),
    Quantum(Option<u8>),
    Psw,
    Resources,
    Stack,
    Labels,
    Program,
    Backend,
    Traps,
    Threads,
    /// What the TUI's status bar shows, as text.
    Status,
    Display,
}

/// Target for `focus`.
#[derive(Debug, Clone)]
pub enum FocusTarget {
    Code,
    State,
    Quantum,
    Output,
}
