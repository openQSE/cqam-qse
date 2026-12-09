//! The QASM register behind each CQAM quantum register, in program order.
//!
//! A CQAM register holds a handle, and the state behind it can change size:
//! `qtensor q2, q0, q1` makes q2 the n0 + n1 qubits of q0 and q1. An
//! OpenQASM register has one name and a fixed size. So each instruction
//! sees each CQAM register through a QASM register ([`QReg`]):
//!
//! - at first `q{r}`, of the configured size, declared with the others;
//! - after `qtensor`, an alias of its sources' qubits, `let q2_1 = q0 ++
//!   q1;` (the first source's qubits first: CQAM's qubit 0 is the most
//!   significant, and the first source's qubits are the product's first);
//! - after a register's qubits went into a `qtensor`, or when it has
//!   another size than the configured one, a state prepared in it gets
//!   fresh qubits, `qubit[n] q0_1;`, as the VM gives it a new state.
//!
//! The bindings follow the program in order, as the QASM runs: jumps are
//! comments there.

use cqam_core::instruction::Instruction;

/// The QASM register a CQAM register names at one point of the program.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct QReg {
    /// `q{r}`, or `q{r}_{v}` for its v-th fresh register or alias.
    pub name: String,
    /// Its number of qubits.
    pub qubits: u8,
}

/// What one instruction sees, and declares.
#[derive(Debug, Clone)]
pub(super) struct Step {
    /// The QASM register of each CQAM register, as the instruction reads
    /// and writes it.
    pub regs: Vec<QReg>,
    /// Fresh qubits for the register the instruction prepares, declared
    /// before it runs.
    pub declare: Option<QReg>,
    /// The alias `qtensor` makes of its sources' qubits.
    pub alias: Option<QReg>,
}

/// The [`Step`] of each instruction of a program.
#[derive(Debug, Clone)]
pub(super) struct Layout {
    pub steps: Vec<Step>,
}

/// A CQAM register's binding as the walk goes.
#[derive(Debug, Clone)]
struct Slot {
    reg: QReg,
    /// Whether its qubits are its own: not taken into a `qtensor` alias.
    own: bool,
    /// The fresh registers and aliases it has had.
    versions: u32,
}

/// The register an instruction writes a new state to (the VM's previous
/// state there is gone), if it is one.
fn prepared(instr: &Instruction) -> Option<u8> {
    match *instr {
        Instruction::QPrep { dst, .. }
        | Instruction::QPrepR { dst, .. }
        | Instruction::QPrepN { dst, .. }
        | Instruction::QEncode { dst, .. }
        | Instruction::QMixed { dst, .. }
        | Instruction::QPreps { dst, .. }
        | Instruction::QPrepsm { dst, .. }
        | Instruction::QPtrace { dst, .. }
        | Instruction::QLoad { dst_q: dst, .. } => Some(dst),
        _ => None,
    }
}

impl Layout {
    /// The steps of `program`, whose registers start with `qubits` qubits.
    /// A prepared state has `qubits` qubits too: that is all `qprep` makes,
    /// and the size the QASM assumes for the preparations it does not
    /// implement.
    pub(super) fn of(program: &[Instruction], qubits: u8) -> Layout {
        let mut slots: Vec<Slot> = (0..8)
            .map(|r| Slot { reg: QReg { name: format!("q{r}"), qubits }, own: true, versions: 0 })
            .collect();
        let fresh = |slot: &mut Slot, r: u8, size: u8| {
            slot.versions += 1;
            slot.reg = QReg { name: format!("q{r}_{}", slot.versions), qubits: size };
            slot.own = true;
            slot.reg.clone()
        };
        let steps = program
            .iter()
            .map(|instr| {
                let declare = prepared(instr).and_then(|r| {
                    let slot = &mut slots[usize::from(r)];
                    (!slot.own || slot.reg.qubits != qubits).then(|| fresh(slot, r, qubits))
                });
                let regs = slots.iter().map(|slot| slot.reg.clone()).collect();
                let alias = match *instr {
                    // The VM refuses a register with itself, and so does
                    // `++`: no alias.
                    Instruction::QTensor { dst, src0, src1 } if src0 != src1 => {
                        let size = slots[usize::from(src0)]
                            .reg
                            .qubits
                            .saturating_add(slots[usize::from(src1)].reg.qubits);
                        slots[usize::from(src0)].own = false;
                        slots[usize::from(src1)].own = false;
                        Some(fresh(&mut slots[usize::from(dst)], dst, size))
                    }
                    _ => None,
                };
                Step { regs, declare, alias }
            })
            .collect();
        Layout { steps }
    }
}

/// `name` for registers of `qubits` qubits, when the program's registers
/// have `configured`: `name` itself for those, `name_{qubits}q` for the
/// others (`cx_at_4q`, `fourier_4q`, `H0_4q`).
pub(super) fn sized(name: &str, qubits: u8, configured: u8) -> String {
    if qubits == configured { name.to_string() } else { format!("{name}_{qubits}q") }
}
