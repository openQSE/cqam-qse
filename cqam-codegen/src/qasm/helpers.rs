//! Helper utilities for QASM code generation.
//!
//! Contains HReduce destination file lookup and comparison emission.

use cqam_core::instruction::ReduceFn;

// ---------------------------------------------------------------------------
// Helper: determine HReduce target register file
// ---------------------------------------------------------------------------

/// Returns "R" for int-producing reduction functions (func 0-5),
/// "Z" for complex-to-Z reductions (func 14-15),
/// "F" for float-producing reduction functions (func 6-13).
pub(super) fn hreduce_dst_file(func: ReduceFn) -> &'static str {
    match func.output_file() {
        cqam_core::instruction::ReduceOutput::IntReg => "R",
        cqam_core::instruction::ReduceOutput::FloatReg => "F",
        cqam_core::instruction::ReduceOutput::ComplexReg => "Z",
    }
}

// ---------------------------------------------------------------------------
// Helper: emit comparison as if/else (valid QASM 3.0)
// ---------------------------------------------------------------------------

/// Emit an if/else comparison block for comparison instructions.
///
/// Produces valid OpenQASM 3.0 (no ternary `?:` operator).
pub(super) fn emit_comparison(
    dst: u8,
    lhs_prefix: &str,
    lhs: u8,
    op: &str,
    rhs_prefix: &str,
    rhs: u8,
) -> Vec<String> {
    vec![format!(
        "if ({}{} {} {}{}) {{ R{} = 1; }} else {{ R{} = 0; }}",
        lhs_prefix, lhs, op, rhs_prefix, rhs, dst, dst
    )]
}
