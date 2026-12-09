//! Gates on qubits that registers name.
//!
//! CQAM gives the qubits of `qcnot`, `qcz`, `qswap`, `qrot`, `qreset` and
//! `qmeas` as R registers, and those of `qhadm`, `qflip`, `qphase` and
//! `qmeasp` as a mask in an R register, all known at run time. OpenQASM 3 only requires
//! implementations to index a quantum register with a constant, and lets
//! them refuse an index of non-`const` type. So each such gate is a call of
//! a subroutine that compares the register with each qubit's constant
//! index:
//!
//! ```text
//! cx_at(q0, R0, R1);
//!
//! def cx_at(qubit[2] q, int[64] a, int[64] b) {
//!     if (a == 0 && b == 1) { cx q[0], q[1]; }
//!     if (a == 1 && b == 0) { cx q[1], q[0]; }
//! }
//! ```
//!
//! An index the VM refuses, out of range or equal for a two-qubit gate,
//! stops the VM with an error, which no handler can catch. The subroutine
//! first ends the program on such an index (`end;`, which "immediately
//! terminates the program, no matter what scope it is called from"),
//! so nothing after it runs either; the QASM cannot report an error. The VM
//! accepts any mask for a gate: bits past the register select nothing. A
//! parity mask must select some qubit and none past the register.
//!
//! `qmeasp` measures a parity as a device without native parity
//! measurement does: CNOTs from the other selected qubits onto the highest
//! one, a measurement of it, and the same CNOTs again. The highest selected
//! qubit is t when `(m >> t) == 1`:
//!
//! ```text
//! def measure_parity(qubit[2] q, int[64] m) -> bit {
//!     if (m <= 0 || m >= 4) { end; }
//!     bit b;
//!     if ((m >> 0) == 1) { b = measure q[0]; }
//!     if ((m >> 1) == 1) {
//!         if (((m >> 0) & 1) == 1) { cx q[0], q[1]; }
//!         b = measure q[1];
//!         if (((m >> 0) & 1) == 1) { cx q[0], q[1]; }
//!     }
//!     return b;
//! }
//! ```
//!
//! ```text
//! def cx_at(qubit[2] q, int[64] a, int[64] b) {
//!     if (a < 0 || a >= 2 || b < 0 || b >= 2 || a == b) { end; }
//!     ...
//! }
//! ```
//!
//! A subroutine takes registers of one size. For a register of another
//! size than the program's (a `qtensor` product), its name has the size:
//! `cx_at_4q(q2_1, R0, R1);`.

use super::layout::{QReg, sized};
use cqam_core::instruction::{Instruction, RotAxis};

/// A gate whose qubits registers name, as one subroutine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Indexed {
    Cx,
    Cz,
    Swap,
    Rx,
    Ry,
    Rz,
    Reset,
    Measure,
    Parity,
    HMask,
    XMask,
    ZMask,
    Frame,
}

impl Indexed {
    /// The subroutine `instr` calls, if it is a gate on qubits registers name.
    pub(super) fn of(instr: &Instruction) -> Option<Indexed> {
        Some(match instr {
            Instruction::QCnot { .. } => Indexed::Cx,
            Instruction::QCz { .. } => Indexed::Cz,
            Instruction::QSwap { .. } => Indexed::Swap,
            Instruction::QRot { axis: RotAxis::X, .. } => Indexed::Rx,
            Instruction::QRot { axis: RotAxis::Y, .. } => Indexed::Ry,
            Instruction::QRot { axis: RotAxis::Z, .. } => Indexed::Rz,
            Instruction::QReset { .. } => Indexed::Reset,
            Instruction::QMeas { .. } => Indexed::Measure,
            Instruction::QMeasP { .. } => Indexed::Parity,
            Instruction::QHadM { .. } => Indexed::HMask,
            Instruction::QFlip { .. } => Indexed::XMask,
            Instruction::QPhase { .. } => Indexed::ZMask,
            Instruction::QFrame { .. } => Indexed::Frame,
            _ => return None,
        })
    }

    /// The subroutine's name, for registers of the program's size.
    fn name(self) -> &'static str {
        match self {
            Indexed::Cx => "cx_at",
            Indexed::Cz => "cz_at",
            Indexed::Swap => "swap_at",
            Indexed::Rx => "rx_at",
            Indexed::Ry => "ry_at",
            Indexed::Rz => "rz_at",
            Indexed::Reset => "reset_at",
            Indexed::Measure => "measure_at",
            Indexed::Parity => "measure_parity",
            Indexed::HMask => "h_mask",
            Indexed::XMask => "x_mask",
            Indexed::ZMask => "z_mask",
            Indexed::Frame => "pauli_frame",
        }
    }

    /// The subroutine's name for registers of `qubits` qubits, in a program
    /// whose registers have `configured`.
    fn sized_name(self, qubits: u8, configured: u8) -> String {
        sized(self.name(), qubits, configured)
    }

    /// The subroutine's definition for registers of `qubits` qubits, in a
    /// program whose registers have `configured`.
    pub(super) fn definition(self, qubits: u8, configured: u8) -> Vec<String> {
        let name = self.sized_name(qubits, configured);
        let all = 0..qubits;
        let out_of_range = |i: &str| format!("{i} < 0 || {i} >= {qubits}");
        let end_unless_valid = |refused: String| format!("    if ({refused}) {{ end; }}");
        // The parameters, the indices the VM refuses, and the cases.
        let (params, refused, cases): (&str, Option<String>, Vec<String>) = match self {
            Indexed::Cx | Indexed::Cz | Indexed::Swap => {
                let gate = &self.name()[..self.name().len() - 3];
                let cases = all
                    .clone()
                    .flat_map(|a| all.clone().map(move |b| (a, b)))
                    .filter(|(a, b)| a != b)
                    .map(|(a, b)| format!("if (a == {a} && b == {b}) {{ {gate} q[{a}], q[{b}]; }}"))
                    .collect();
                let refused = format!("{} || {} || a == b", out_of_range("a"), out_of_range("b"));
                ("int[64] a, int[64] b", Some(refused), cases)
            }
            Indexed::Rx | Indexed::Ry | Indexed::Rz => {
                let gate = &self.name()[..2];
                let cases =
                    all.map(|i| format!("if (i == {i}) {{ {gate}(theta) q[{i}]; }}")).collect();
                ("int[64] i, float[64] theta", Some(out_of_range("i")), cases)
            }
            Indexed::Reset => {
                let cases = all.map(|i| format!("if (i == {i}) {{ reset q[{i}]; }}")).collect();
                ("int[64] i", Some(out_of_range("i")), cases)
            }
            Indexed::Measure => {
                let mut lines = vec![
                    format!("def {name}(qubit[{qubits}] q, int[64] i) -> bit {{"),
                    end_unless_valid(out_of_range("i")),
                ];
                lines.push("    bit b;".to_string());
                lines.extend(all.map(|i| format!("    if (i == {i}) {{ b = measure q[{i}]; }}")));
                lines.push("    return b;".to_string());
                lines.push("}".to_string());
                return lines;
            }
            Indexed::Parity => {
                // A mask selecting no qubit, or one past the register (a
                // negative one has bit 63), is refused.
                let refused = match qubits {
                    0..63 => format!("m <= 0 || m >= {}", 1u64 << qubits),
                    63 => "m <= 0".to_string(),
                    _ => "m == 0".to_string(),
                };
                let mut lines = vec![
                    format!("def {name}(qubit[{qubits}] q, int[64] m) -> bit {{"),
                    end_unless_valid(refused),
                    "    bit b;".to_string(),
                ];
                for t in 0..qubits.min(64) {
                    let ladder: Vec<String> = (0..t)
                        .map(|c| {
                            format!("        if (((m >> {c}) & 1) == 1) {{ cx q[{c}], q[{t}]; }}")
                        })
                        .collect();
                    if ladder.is_empty() {
                        lines.push(format!("    if ((m >> {t}) == 1) {{ b = measure q[{t}]; }}"));
                        continue;
                    }
                    lines.push(format!("    if ((m >> {t}) == 1) {{"));
                    lines.extend(ladder.iter().cloned());
                    lines.push(format!("        b = measure q[{t}];"));
                    lines.extend(ladder);
                    lines.push("    }".to_string());
                }
                lines.push("    return b;".to_string());
                lines.push("}".to_string());
                return lines;
            }
            Indexed::Frame => {
                // The frame's corrections, applied at once: Z where z has a
                // bit, then X where x has one. A bit past the register (a
                // negative mask has bit 63) is refused, as the VM refuses it.
                let refused = |m: &str| match qubits {
                    0..63 => format!("{m} < 0 || {m} >= {}", 1u64 << qubits),
                    63 => format!("{m} < 0"),
                    _ => "false".to_string(),
                };
                let cases = (0..qubits.min(64))
                    .flat_map(|i| {
                        [
                            format!("if (((z >> {i}) & 1) == 1) {{ z q[{i}]; }}"),
                            format!("if (((x >> {i}) & 1) == 1) {{ x q[{i}]; }}"),
                        ]
                    })
                    .collect();
                let refused = format!("{} || {}", refused("x"), refused("z"));
                ("int[64] x, int[64] z", Some(refused), cases)
            }
            Indexed::HMask | Indexed::XMask | Indexed::ZMask => {
                // Bit i of the mask selects qubit i; a 64-bit mask reaches
                // qubits 0 to 63.
                let gate = &self.name()[..1];
                let cases = (0..qubits.min(64))
                    .map(|i| format!("if (((m >> {i}) & 1) == 1) {{ {gate} q[{i}]; }}"))
                    .collect();
                ("int[64] m", None, cases)
            }
        };
        let mut lines = vec![format!("def {}(qubit[{}] q, {}) {{", name, qubits, params)];
        lines.extend(refused.map(end_unless_valid));
        lines.extend(cases.into_iter().map(|case| format!("    {}", case)));
        lines.push("}".to_string());
        lines
    }

    /// The register `instr` applies its gate to.
    pub(super) fn register(instr: &Instruction) -> u8 {
        match *instr {
            Instruction::QMeas { src_q, .. } | Instruction::QMeasP { src_q, .. } => src_q,
            Instruction::QCnot { dst, .. }
            | Instruction::QCz { dst, .. }
            | Instruction::QSwap { dst, .. }
            | Instruction::QRot { dst, .. }
            | Instruction::QReset { dst, .. }
            | Instruction::QHadM { dst, .. }
            | Instruction::QFlip { dst, .. }
            | Instruction::QPhase { dst, .. } => dst,
            Instruction::QFrame { src_q, .. } => src_q,
            _ => unreachable!("Indexed::of names only these instructions"),
        }
    }

    /// The QASM line of `instr`, whose subroutine is `self`, applied to
    /// `reg` in a program whose registers have `configured` qubits.
    pub(super) fn call(self, instr: &Instruction, reg: &QReg, configured: u8) -> String {
        let name = self.sized_name(reg.qubits, configured);
        let q = &reg.name;
        match *instr {
            Instruction::QCnot { ctrl_qubit_reg: a, tgt_qubit_reg: b, .. }
            | Instruction::QCz { ctrl_qubit_reg: a, tgt_qubit_reg: b, .. }
            | Instruction::QSwap { qubit_a_reg: a, qubit_b_reg: b, .. } => {
                format!("{name}({q}, R{a}, R{b});")
            }
            Instruction::QRot { qubit_reg, angle_freg, .. } => {
                format!("{name}({q}, R{qubit_reg}, F{angle_freg});")
            }
            Instruction::QReset { qubit_reg, .. } => format!("{name}({q}, R{qubit_reg});"),
            Instruction::QMeas { dst_r, qubit_reg: reg, .. }
            | Instruction::QMeasP { dst_r, mask_reg: reg, .. } => {
                format!("R{dst_r} = int[64]({name}({q}, R{reg}));")
            }
            Instruction::QHadM { mask_reg, .. }
            | Instruction::QFlip { mask_reg, .. }
            | Instruction::QPhase { mask_reg, .. } => format!("{name}({q}, R{mask_reg});"),
            Instruction::QFrame { x_reg, z_reg, .. } => format!("{name}({q}, R{x_reg}, R{z_reg});"),
            _ => unreachable!("Indexed::of names only these instructions"),
        }
    }
}
