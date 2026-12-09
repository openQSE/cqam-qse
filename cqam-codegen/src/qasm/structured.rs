//! Forward branches the QASM writes as `if` statements.
//!
//! OpenQASM 3 has no jumps, but it branches on classical values, and a
//! `jif` forward over straight code is such a branch:
//!
//! - `jif rP, end; <then> end:` is `if (RP == 0) { <then> }`;
//! - `jif rP, other; <then> jmp end; other: <else> end:` is
//!   `if (RP == 0) { <then> } else { <else> }`, or `if (RP != 0) { <else> }`
//!   when there is no `<then>`: the shape a correction by a mid-circuit
//!   outcome takes.
//!
//! Straight code has no label, jump, call, return, halt, thread, interrupt
//! or host call, prepares no fresh qubits and makes no `qtensor` alias:
//! their declarations cannot go inside a block, and the registers after
//! it would depend on the branch taken. The label between the two blocks
//! must be the target of the `jif` alone. Other jumps stay comments.

use std::collections::HashMap;
use std::ops::Range;

use cqam_core::instruction::{InstrClass, Instruction};

use super::layout::Layout;

/// A forward branch the QASM writes as an `if`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Branch {
    /// The `jif`'s predicate register.
    pub pred: u8,
    /// The instructions that run when it is 0.
    pub then: Range<usize>,
    /// The instructions that run when it is not (empty for none).
    pub otherwise: Range<usize>,
    /// The instructions the `if` stands for: from the `jif` up to the
    /// label after the blocks, which stays a label.
    pub span: Range<usize>,
}

/// The branches of `program` the QASM writes as `if`s, by the index of
/// their `jif`.
pub(super) fn branches(program: &[Instruction], layout: &Layout) -> HashMap<usize, Branch> {
    let mut labels: HashMap<&str, usize> = HashMap::new();
    let mut uses: HashMap<&str, usize> = HashMap::new();
    for (i, instr) in program.iter().enumerate() {
        if let Instruction::Label(name) = instr {
            labels.entry(name.as_str()).or_insert(i);
        }
        if let Some(target) = instr.target() {
            *uses.entry(target).or_default() += 1;
        }
    }
    let straight = |range: Range<usize>| {
        program[range.clone()].iter().zip(&layout.steps[range]).all(|(instr, step)| {
            !matches!(
                instr.class(),
                InstrClass::Branch | InstrClass::Hybrid | InstrClass::Interrupt | InstrClass::Ecall
            ) && !matches!(instr, Instruction::Label(_))
                && step.declare.is_none()
                && step.alias.is_none()
        })
    };
    let mut found = HashMap::new();
    for (i, instr) in program.iter().enumerate() {
        let Instruction::Jif { pred, target } = instr else { continue };
        let Some(&other) = labels.get(target.as_str()).filter(|&&at| at > i) else { continue };
        let branch = match &program[other - 1] {
            Instruction::Jmp { target: end } => labels
                .get(end.as_str())
                .copied()
                .filter(|&end| {
                    end > other
                        && uses[target.as_str()] == 1
                        && straight(i + 1..other - 1)
                        && straight(other + 1..end)
                })
                .map(|end| Branch {
                    pred: *pred,
                    then: i + 1..other - 1,
                    otherwise: other + 1..end,
                    span: i..end,
                }),
            _ => straight(i + 1..other).then(|| Branch {
                pred: *pred,
                then: i + 1..other,
                otherwise: other..other,
                span: i..other,
            }),
        };
        if let Some(branch) = branch.filter(|b| !b.then.is_empty() || !b.otherwise.is_empty()) {
            found.insert(i, branch);
        }
    }
    found
}

/// The `if` statement of `branch`, given the QASM lines of an instruction.
pub(super) fn if_lines(
    branch: &Branch,
    mut lines_of: impl FnMut(usize) -> Vec<String>,
) -> Vec<String> {
    let mut block = |range: &Range<usize>| -> Vec<String> {
        range
            .clone()
            .flat_map(&mut lines_of)
            .flat_map(|text| text.lines().map(indent).collect::<Vec<_>>())
            .collect()
    };
    let r = branch.pred;
    let (then, otherwise) = (block(&branch.then), block(&branch.otherwise));
    let mut out = Vec::new();
    if branch.then.is_empty() {
        out.push(format!("if (R{r} != 0) {{"));
        out.extend(otherwise);
    } else {
        out.push(format!("if (R{r} == 0) {{"));
        out.extend(then);
        if !branch.otherwise.is_empty() {
            out.push("} else {".to_string());
            out.extend(otherwise);
        }
    }
    out.push("}".to_string());
    out
}

/// `line` inside a block.
fn indent(line: &str) -> String {
    if line.is_empty() { String::new() } else { format!("    {line}") }
}
