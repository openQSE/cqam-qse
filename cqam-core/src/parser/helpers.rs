//! Low-level parsing utilities for tokenizing and interpreting operands.
//!
//! Contains `strip_comments`, register/immediate parsers, and compound
//! operand helpers (RRR, RR, etc.) used by the instruction and section parsers.

use super::types::ParseResult;
use crate::error::CqamError;
use crate::instruction::{FileSel, Instruction, ReduceOutput};

// =============================================================================
// Internal helpers
// =============================================================================

/// Strip comments from a line.
///
/// Removes everything from the first `//` or `#` outside a double-quoted
/// string to end of line, so `.ascii "#1 // ok"` keeps its text.
/// Lines starting with `#!` are NOT stripped (they are pragmas, handled
/// before this function is called).
pub(crate) fn strip_comments(line: &str) -> &str {
    // Guard: pragma lines are never stripped
    if line.trim_start().starts_with("#!") {
        return line;
    }

    match comment_start(line) {
        Some(pos) => line[..pos].trim_end(),
        None => line,
    }
}

/// Byte offset of the `#` or `//` that starts a comment, skipping strings
/// (where `\"` does not end the string).
fn comment_start(line: &str) -> Option<usize> {
    let bytes = line.as_bytes();
    let mut in_string = false;
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' if in_string => i += 1,
            b'"' => in_string = !in_string,
            b'#' if !in_string => return Some(i),
            b'/' if !in_string && bytes.get(i + 1) == Some(&b'/') => return Some(i),
            _ => {}
        }
        i += 1;
    }
    None
}

/// Extract the opcode token and operand remainder from a line.
pub(crate) fn extract_opcode_and_remainder(line: &str) -> (&str, &str) {
    let boundary = line.find(|c: char| c.is_whitespace() || c == ',').unwrap_or(line.len());

    let opcode = &line[..boundary];
    let remainder = if boundary < line.len() { line[boundary..].trim_start() } else { "" };

    (opcode, remainder)
}

/// Parse a comma-separated operand string into trimmed tokens.
pub(crate) fn parse_operands(remainder: &str) -> Vec<&str> {
    remainder.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()).collect()
}

/// `line` without `prefix`, matched in any case (`LABEL:`, `.ascii`, ...).
pub(crate) fn strip_prefix_ignore_case<'a>(line: &'a str, prefix: &str) -> Option<&'a str> {
    let head = line.get(..prefix.len())?;
    head.eq_ignore_ascii_case(prefix).then(|| &line[prefix.len()..])
}

/// Parse a register name with any recognized prefix (R, F, Z, Q, H, in
/// either case) and return the numeric index.
///
/// This does not check which register file the name belongs to; the
/// instruction parser uses [`parse_reg_of`], which does.
///
/// Examples:
/// - `parse_reg("R3")` -> `Some(3)`
/// - `parse_reg("F15")` -> `Some(15)`
/// - `parse_reg("Q7")` -> `Some(7)`
/// - `parse_reg("r3")` -> `Some(3)`
/// - `parse_reg("42")` -> `None` (no prefix match)
pub fn parse_reg(token: &str) -> Option<u8> {
    let token = token.trim();
    if token.is_empty() {
        return None;
    }

    let first = token.as_bytes()[0].to_ascii_uppercase();
    match first {
        b'R' | b'F' | b'Z' | b'Q' | b'H' => {
            let num_part = &token[1..];
            let idx: u8 = num_part.parse().ok()?;
            // Validate range: R/F/Z allow 0-15, Q/H allow 0-7
            match first {
                b'R' | b'F' | b'Z' => {
                    if idx < 16 {
                        Some(idx)
                    } else {
                        None
                    }
                }
                b'Q' | b'H' => {
                    if idx < 8 {
                        Some(idx)
                    } else {
                        None
                    }
                }
                _ => None,
            }
        }
        _ => None,
    }
}

/// A register file, as an operand names it: `r0`-`r15`, `f0`-`f15`,
/// `z0`-`z15`, `q0`-`q7` or `h0`-`h7`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RegFile {
    /// Integer registers.
    R,
    /// Float registers.
    F,
    /// Complex registers.
    Z,
    /// Quantum registers.
    Q,
    /// Hybrid registers.
    H,
}

impl RegFile {
    /// The register-name prefix (uppercase).
    pub fn prefix(self) -> char {
        match self {
            RegFile::R => 'R',
            RegFile::F => 'F',
            RegFile::Z => 'Z',
            RegFile::Q => 'Q',
            RegFile::H => 'H',
        }
    }

    /// Number of registers in the file.
    pub fn size(self) -> u8 {
        match self {
            RegFile::R | RegFile::F | RegFile::Z => 16,
            RegFile::Q | RegFile::H => 8,
        }
    }

    /// What an operand of this file looks like, for error messages.
    fn describe(self) -> &'static str {
        match self {
            RegFile::R => "an integer register r0-r15",
            RegFile::F => "a float register f0-f15",
            RegFile::Z => "a complex register z0-z15",
            RegFile::Q => "a quantum register q0-q7",
            RegFile::H => "a hybrid register h0-h7",
        }
    }
}

impl From<FileSel> for RegFile {
    fn from(sel: FileSel) -> Self {
        match sel {
            FileSel::RFile => RegFile::R,
            FileSel::FFile => RegFile::F,
            FileSel::ZFile => RegFile::Z,
        }
    }
}

impl From<ReduceOutput> for RegFile {
    fn from(out: ReduceOutput) -> Self {
        match out {
            ReduceOutput::IntReg => RegFile::R,
            ReduceOutput::FloatReg => RegFile::F,
            ReduceOutput::ComplexReg => RegFile::Z,
        }
    }
}

/// Parse a register of `file`: its prefix (either case) and an index in range.
///
/// Examples:
/// - `parse_reg_of("f3", RegFile::F)` -> `Some(3)`
/// - `parse_reg_of("R3", RegFile::R)` -> `Some(3)`
/// - `parse_reg_of("r3", RegFile::F)` -> `None` (another file)
/// - `parse_reg_of("q8", RegFile::Q)` -> `None` (out of range)
pub fn parse_reg_of(token: &str, file: RegFile) -> Option<u8> {
    let token = token.trim();
    let first = *token.as_bytes().first()?;
    if first.to_ascii_uppercase() != file.prefix() as u8 {
        return None;
    }
    let digits = &token[1..];
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let idx: u8 = digits.parse().ok()?;
    (idx < file.size()).then_some(idx)
}

/// Operand `token` of instruction `name` as a register of `file`. The error
/// gives the line and the register file the operand needs.
pub(crate) fn reg(
    token: &str,
    file: RegFile,
    name: &str,
    line_num: usize,
) -> Result<u8, CqamError> {
    parse_reg_of(token, file).ok_or_else(|| CqamError::ParseError {
        line: line_num,
        message: format!("{}: invalid register '{}' (expected {})", name, token, file.describe()),
    })
}

/// One instruction's operands, once their number is checked. The errors
/// name the instruction and give its line.
pub(crate) struct Operands<'a> {
    ops: &'a [&'a str],
    name: &'a str,
    line: usize,
}

impl<'a> Operands<'a> {
    /// The operands of instruction `name`, which must number `count`.
    pub(crate) fn exactly(
        ops: &'a [&'a str],
        count: usize,
        name: &'a str,
        line: usize,
    ) -> Result<Self, CqamError> {
        if ops.len() != count {
            let plural = if count == 1 { "" } else { "s" };
            return Err(CqamError::ParseError {
                line,
                message: format!(
                    "{} requires {} operand{}, got {}",
                    name,
                    count,
                    plural,
                    ops.len()
                ),
            });
        }
        Ok(Operands { ops, name, line })
    }

    /// Operand `k` as a register of `file`.
    pub(crate) fn reg(&self, k: usize, file: RegFile) -> Result<u8, CqamError> {
        reg(self.ops[k], file, self.name, self.line)
    }

    /// Operand `k` read by `parse`; if it reads nothing, the error calls the
    /// operand an invalid `what`.
    pub(crate) fn value<T>(
        &self,
        k: usize,
        what: &str,
        parse: impl FnOnce(&str) -> Option<T>,
    ) -> Result<T, CqamError> {
        parse(self.ops[k]).ok_or_else(|| CqamError::ParseError {
            line: self.line,
            message: format!("{}: invalid {} '{}'", self.name, what, self.ops[k]),
        })
    }
}

/// Parse a bare integer token as u8.
pub fn parse_u8(token: &str) -> Option<u8> {
    let token = token.trim();
    if let Some(hex) = token.strip_prefix("0x").or_else(|| token.strip_prefix("0X")) {
        u8::from_str_radix(hex, 16).ok()
    } else {
        token.parse().ok()
    }
}

/// Parse a kernel mnemonic or numeric ID.
pub(crate) fn parse_kernel_id(
    token: &str,
    instr: &str,
    line_num: usize,
) -> Result<crate::instruction::KernelId, CqamError> {
    if let Some(id) = crate::instruction::KernelId::from_mnemonic(token) {
        Ok(id)
    } else if let Some(raw) = parse_u8(token) {
        crate::instruction::KernelId::try_from(raw).map_err(|_| CqamError::ParseError {
            line: line_num,
            message: format!(
                "{}: invalid kernel ID {} (expected UNIT, ENTG, QFFT, DIFF, GROV, DROT, PHSH, QIFT, CTLU, DIAG, PERM, or numeric ID 0-10)",
                instr, raw
            ),
        })
    } else {
        Err(CqamError::ParseError {
            line: line_num,
            message: format!(
                "{}: unknown kernel '{}' (expected UNIT, ENTG, QFFT, DIFF, GROV, DROT, PHSH, QIFT, CTLU, DIAG, PERM, or numeric ID)",
                instr, token
            ),
        })
    }
}

/// Parse a bare integer token as i8.
pub fn parse_i8(token: &str) -> Option<i8> {
    let token = token.trim();
    token.parse().ok()
}

/// Parse a bare integer token as i16, supporting decimal and hex (0x prefix).
pub(crate) fn parse_i16(token: &str) -> Option<i16> {
    let token = token.trim();
    if let Some(hex) = token.strip_prefix("0x").or_else(|| token.strip_prefix("0X")) {
        i16::from_str_radix(hex, 16).ok()
    } else {
        token.parse().ok()
    }
}

/// Parse a bare integer token as u16, supporting decimal and hex (0x prefix).
pub(crate) fn parse_u16(token: &str) -> Option<u16> {
    let token = token.trim();
    if let Some(hex) = token.strip_prefix("0x").or_else(|| token.strip_prefix("0X")) {
        u16::from_str_radix(hex, 16).ok()
    } else {
        token.parse().ok()
    }
}

/// Helper: parse a 3-register instruction (RRR-type) whose operands belong
/// to `files`.
pub(crate) fn parse_rrr<F>(
    ops: &[&str],
    files: [RegFile; 3],
    build: F,
    name: &str,
    line_num: usize,
) -> ParseResult
where
    F: FnOnce(u8, u8, u8) -> Instruction,
{
    let o = Operands::exactly(ops, 3, name, line_num)?;
    let a = o.reg(0, files[0])?;
    let b = o.reg(1, files[1])?;
    let c = o.reg(2, files[2])?;
    Ok(build(a, b, c))
}

/// Helper: parse a 2-register instruction (RR-type) whose operands belong
/// to `files`.
pub(crate) fn parse_rr<F>(
    ops: &[&str],
    files: [RegFile; 2],
    build: F,
    name: &str,
    line_num: usize,
) -> ParseResult
where
    F: FnOnce(u8, u8) -> Instruction,
{
    let o = Operands::exactly(ops, 2, name, line_num)?;
    let a = o.reg(0, files[0])?;
    let b = o.reg(1, files[1])?;
    Ok(build(a, b))
}

/// Helper: parse R-reg, R-reg, u8 instruction (e.g. ISHL, ISHR).
pub(crate) fn parse_rr_u8<F>(ops: &[&str], build: F, name: &str, line_num: usize) -> ParseResult
where
    F: FnOnce(u8, u8, u8) -> Instruction,
{
    let o = Operands::exactly(ops, 3, name, line_num)?;
    let dst = o.reg(0, RegFile::R)?;
    let src = o.reg(1, RegFile::R)?;
    let val = o.value(2, "value", parse_u8)?;
    Ok(build(dst, src, val))
}

/// Helper: parse a masked quantum instruction (Q-reg dst, Q-reg src, R-reg mask).
pub(crate) fn parse_qqr<F>(ops: &[&str], build: F, name: &str, line_num: usize) -> ParseResult
where
    F: FnOnce(u8, u8, u8) -> Instruction,
{
    parse_rrr(ops, [RegFile::Q, RegFile::Q, RegFile::R], build, name, line_num)
}

/// Helper: parse reg, i16 instruction (e.g. ILDI, FLDI), the register in `file`.
pub(crate) fn parse_reg_i16<F>(
    ops: &[&str],
    file: RegFile,
    build: F,
    name: &str,
    line_num: usize,
) -> ParseResult
where
    F: FnOnce(u8, i16) -> Instruction,
{
    let o = Operands::exactly(ops, 2, name, line_num)?;
    let idx = o.reg(0, file)?;
    let imm = o.value(1, "immediate", parse_i16)?;
    Ok(build(idx, imm))
}

/// Parse a rotation axis token: numeric (0-2) or named (X, Y, Z, any case).
pub(crate) fn parse_rot_axis(token: &str) -> Option<crate::instruction::RotAxis> {
    use crate::instruction::RotAxis;
    match token.trim().to_ascii_uppercase().as_str() {
        "X" | "0" => Some(RotAxis::X),
        "Y" | "1" => Some(RotAxis::Y),
        "Z" | "2" => Some(RotAxis::Z),
        _ => None,
    }
}

/// Parse an observe mode token: numeric (0, 1, 3) or named (DIST, PROB, SAMPLE).
///
/// Note: mode 2 (AMP) has been removed from the ISA. Numeric value 2 and the
/// token "AMP"/"amp" are rejected.
pub(crate) fn parse_observe_mode(token: &str) -> Option<crate::instruction::ObserveMode> {
    use crate::instruction::ObserveMode;
    let token = token.trim();
    match token.to_ascii_uppercase().as_str() {
        "DIST" => Some(ObserveMode::Dist),
        "PROB" => Some(ObserveMode::Prob),
        "SAMPLE" => Some(ObserveMode::Sample),
        _ => parse_u8(token).and_then(|v| ObserveMode::try_from(v).ok()),
    }
}

/// Helper: parse QOBSERVE with 2-5 operands.
///
/// Syntax forms:
///   QOBSERVE H0, Q0              -> mode=0, ctx0=0, ctx1=0 (backward compat)
///   QOBSERVE H0, Q0, PROB        -> mode=1, ctx0=0, ctx1=0
///   QOBSERVE H0, Q0, PROB, R3    -> mode=1, ctx0=3, ctx1=0
///   QOBSERVE H0, Q0, SAMPLE      -> mode=3
pub(crate) fn parse_qobserve(ops: &[&str], name: &str, line_num: usize) -> ParseResult {
    if ops.len() < 2 || ops.len() > 5 {
        return Err(CqamError::ParseError {
            line: line_num,
            message: format!("{} requires 2-5 operands, got {}", name, ops.len()),
        });
    }
    let dst_h = reg(ops[0], RegFile::H, name, line_num)?;
    let src_q = reg(ops[1], RegFile::Q, name, line_num)?;
    let mode = if ops.len() >= 3 {
        parse_observe_mode(ops[2]).ok_or_else(|| CqamError::ParseError {
            line: line_num,
            message: format!("{}: invalid mode '{}'", name, ops[2]),
        })?
    } else {
        crate::instruction::ObserveMode::Dist
    };
    let ctx0 = if ops.len() >= 4 { reg(ops[3], RegFile::R, name, line_num)? } else { 0 };
    let ctx1 = if ops.len() >= 5 { reg(ops[4], RegFile::R, name, line_num)? } else { 0 };
    Ok(Instruction::QObserve { dst_h, src_q, mode, ctx0, ctx1 })
}

/// Helper: parse reg, u16 instruction (e.g. ILDM, ISTR), the register in `file`.
pub(crate) fn parse_reg_u16<F>(
    ops: &[&str],
    file: RegFile,
    build: F,
    name: &str,
    line_num: usize,
) -> ParseResult
where
    F: FnOnce(u8, u16) -> Instruction,
{
    let o = Operands::exactly(ops, 2, name, line_num)?;
    let idx = o.reg(0, file)?;
    let addr = o.value(1, "address", parse_u16)?;
    Ok(build(idx, addr))
}
