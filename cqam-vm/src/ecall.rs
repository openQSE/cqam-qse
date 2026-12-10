//! ECALL output: rendering and delivery.
//!
//! [`render`] turns an `ECALL` into the text it produces, without doing any
//! I/O. [`ExecutionContext::emit`](crate::context::ExecutionContext::emit)
//! then either writes that text to the process's stdout/stderr (the default,
//! used by `cqam-run`) or appends it to an [`OutputCapture`] buffer (used by
//! front ends such as the debugger, which own the terminal).
//!
//! Keeping rendering here means every front end shows exactly what the VM
//! would print, including output from HFORK worker threads: workers clone the
//! context, so they share the same capture buffer.

use cqam_core::complex::C64;
use std::sync::{Arc, Mutex};

use cqam_core::constants::CMEM_SIZE;
use cqam_core::error::CqamError;
use cqam_core::instruction::ProcId;
use cqam_core::register::RegFile;

use crate::context::ExecutionContext;

/// The stream an ECALL writes to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputStream {
    Stdout,
    Stderr,
}

/// Text produced by one ECALL. `text` carries its own line endings: some
/// procedures (`PRINT_INT`) end the line, others (`PRINT_CHAR`) do not.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EcallOutput {
    pub stream: OutputStream,
    pub text: String,
}

/// Shared buffer that receives ECALL output instead of stdout/stderr.
pub type OutputCapture = Arc<Mutex<Vec<EcallOutput>>>;

/// Create an empty capture buffer.
pub fn new_capture() -> OutputCapture {
    Arc::new(Mutex::new(Vec::new()))
}

/// Take everything captured so far, leaving the buffer empty.
pub fn drain_capture(capture: &OutputCapture) -> Vec<EcallOutput> {
    std::mem::take(&mut *crate::sync::lock(capture))
}

/// Render the output of `ECALL proc_id` against the current machine state.
///
/// Performs no I/O. Errors are the same runtime errors the instruction
/// raises (e.g. an out-of-range H register for `PRINT_HIST`).
pub fn render(ctx: &ExecutionContext, proc_id: ProcId) -> Result<EcallOutput, CqamError> {
    let stdout = |text: String| EcallOutput { stream: OutputStream::Stdout, text };

    Ok(match proc_id {
        ProcId::PrintInt => stdout(format!("{}\n", ctx.iregs.get(0)?)),
        ProcId::PrintFloat => stdout(format!("{}\n", ctx.fregs.get(0)?)),
        ProcId::PrintChar => {
            let code = ctx.iregs.get(0)?;
            let ch = u32::try_from(code).ok().and_then(char::from_u32).ok_or_else(|| {
                CqamError::TypeMismatch {
                    instruction: "ECALL PRINT_CHAR".to_string(),
                    detail: format!("r0 = {} is not a Unicode character", code),
                }
            })?;
            stdout(ch.to_string())
        }
        ProcId::PrintStr => stdout(render_format_string(ctx)?),
        ProcId::DumpRegs => {
            let mut text = String::new();
            for r in 0..16u8 {
                if let Some(v) = ctx.iregs.get(r).ok().filter(|v| *v != 0) {
                    text.push_str(&format!("  R{:2} = {}\n", r, v));
                }
            }
            for r in 0..16u8 {
                if let Some(v) = ctx.fregs.get(r).ok().filter(|v| *v != 0.0) {
                    text.push_str(&format!("  F{:2} = {}\n", r, v));
                }
            }
            EcallOutput { stream: OutputStream::Stderr, text }
        }
        ProcId::PrintHist => {
            let h_index = ctx.iregs.get(0)?;
            let mode = ctx.iregs.get(1)? as u32;
            let top_k = match ctx.iregs.get(2) {
                Ok(v) if v > 0 => v as u32,
                _ => 5,
            };

            // Checked before narrowing: 256 must not wrap to H0.
            if !(0..8).contains(&h_index) {
                return Err(CqamError::TypeMismatch {
                    instruction: "ECALL PRINT_HIST".to_string(),
                    detail: format!("H register index {} out of range 0-7", h_index),
                });
            }
            let h_index = h_index as u8;

            let value = ctx.hregs.get(h_index)?.to_host()?;
            let output = crate::histogram_fmt::format_histogram(
                h_index,
                &value,
                mode,
                top_k,
                ctx.config.default_qubits,
                !ctx.config.measured,
            );
            stdout(format!("{}\n", output))
        }
        ProcId::PrintCmpx => {
            // Out-of-range indices (negative or >= 256 included) must reach
            // zregs.get's bounds error rather than wrap to a valid register.
            let z_idx = u8::try_from(ctx.iregs.get(0)?).unwrap_or(u8::MAX);
            let C64(re, im) = ctx.zregs.get(z_idx)?;
            stdout(format_complex(re, im, None))
        }
    })
}

/// `PRINT_STR`: R0 = CMEM base, R1 = length. The string may contain `%d`
/// (R2, R3, ...), `%f` (F1, F2, ...), `%c` (Z0, Z1, ...) and `%%`; `%.Nf`
/// and `%.Nc` print N digits after the point (N at most two digits).
///
/// The string must lie within CMEM: 0 <= R0 and R0 + R1 <= CMEM size.
fn render_format_string(ctx: &ExecutionContext) -> Result<String, CqamError> {
    let mut output = Vec::new();
    for piece in pieces(&format_bytes(ctx)?)? {
        match piece {
            Piece::Byte(b) => output.push(b),
            Piece::Int(r) => {
                let v = ctx.iregs.get(r).map_err(|_| past_the_end("%d", 'r', r))?;
                output.extend_from_slice(format!("{}", v).as_bytes());
            }
            Piece::Float(r, precision) => {
                let v = ctx.fregs.get(r).map_err(|_| past_the_end("%f", 'f', r))?;
                output.extend_from_slice(format_float(v, precision).as_bytes());
            }
            Piece::Cmpx(r, precision) => {
                let C64(re, im) = ctx.zregs.get(r).map_err(|_| past_the_end("%c", 'z', r))?;
                output.extend_from_slice(format_complex(re, im, precision).as_bytes());
            }
        }
    }
    // The string is UTF-8 and every specifier ASCII, so the text is too.
    Ok(String::from_utf8_lossy(&output).into_owned())
}

/// The error for a specifier whose register is past its file's end.
fn past_the_end(spec: &str, file: char, r: u8) -> CqamError {
    CqamError::TypeMismatch {
        instruction: "ECALL PRINT_STR".to_string(),
        detail: format!(
            "a {} would print {}{}, past the register file's end: a string prints at most \
             14 integers (r2-r15), 15 floats (f1-f15) and 16 complex numbers (z0-z15)",
            spec, file, r
        ),
    }
}

/// The registers an `ecall` reads that its instruction does not name: the
/// ones `print_str`'s specifiers take, `print_cmpx`'s Z register,
/// `print_hist`'s H register, and every R and F register for `dump_regs`.
/// Nothing for a string or a register index the `ecall` would refuse.
pub fn registers_read(ctx: &ExecutionContext, proc_id: ProcId) -> Vec<(RegFile, u8)> {
    let indexed = |file: RegFile| {
        let index = ctx.iregs.get(0).ok().and_then(|v| u8::try_from(v).ok());
        index.map(|i| vec![(file, i)]).unwrap_or_default()
    };
    match proc_id {
        ProcId::PrintStr => format_bytes(ctx)
            .map(|fmt| {
                pieces(&fmt)
                    .unwrap_or_default()
                    .into_iter()
                    .filter_map(|piece| match piece {
                        Piece::Byte(_) => None,
                        Piece::Int(r) => Some((RegFile::R, r)),
                        Piece::Float(r, _) => Some((RegFile::F, r)),
                        Piece::Cmpx(r, _) => Some((RegFile::Z, r)),
                    })
                    .collect()
            })
            .unwrap_or_default(),
        ProcId::PrintCmpx => indexed(RegFile::Z),
        ProcId::PrintHist => indexed(RegFile::H),
        ProcId::DumpRegs => (0..16).flat_map(|r| [(RegFile::R, r), (RegFile::F, r)]).collect(),
        ProcId::PrintInt | ProcId::PrintFloat | ProcId::PrintChar => vec![],
    }
}

/// `print_str`'s string: the R1 cells from CMEM address R0, each a byte
/// of the string's UTF-8 encoding.
fn format_bytes(ctx: &ExecutionContext) -> Result<Vec<u8>, CqamError> {
    let base = ctx.iregs.get(0)?;
    let len = ctx.iregs.get(1)?;
    let cmem_size = CMEM_SIZE as i64;
    let error = |detail: String| CqamError::TypeMismatch {
        instruction: "ECALL PRINT_STR".to_string(),
        detail,
    };
    if !(0..cmem_size).contains(&base) || !(0..=cmem_size - base).contains(&len) {
        return Err(error(format!(
            "string at {} of length {} does not fit in CMEM ({} cells)",
            base, len, CMEM_SIZE
        )));
    }
    let bytes = (base..base + len)
        .map(|addr| {
            let cell = ctx.cmem.load(addr as u32);
            u8::try_from(cell).map_err(|_| {
                error(format!("CMEM[{}] holds {}, not a byte of a string", addr, cell))
            })
        })
        .collect::<Result<Vec<u8>, _>>()?;
    if let Err(e) = std::str::from_utf8(&bytes) {
        let at = base + e.valid_up_to() as i64;
        return Err(error(format!("the string at {} is not UTF-8 from CMEM[{}]", base, at)));
    }
    Ok(bytes)
}

/// A piece of a `print_str` string: a byte to print as it is, or a
/// specifier and the register it prints, with its precision.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Piece {
    Byte(u8),
    Int(u8),
    Float(u8, Option<usize>),
    Cmpx(u8, Option<usize>),
}

/// The pieces of `print_str` string `fmt`. `%d` takes R2, R3, ...; `%f`
/// F1, F2, ...; `%c` Z0, Z1, ...; `%%` is a `%`, and a `%` that ends the
/// string is printed as it is. A `%` before anything else is an error.
fn pieces(fmt: &[u8]) -> Result<Vec<Piece>, CqamError> {
    let mut int_cursor = 2u8;
    let mut float_cursor = 1u8;
    let mut cmpx_cursor = 0u8;
    let next = |cursor: &mut u8| {
        let r = *cursor;
        *cursor = cursor.saturating_add(1);
        r
    };
    let mut out = Vec::new();
    let mut i = 0;
    while i < fmt.len() {
        if fmt[i] == b'%' && i + 1 < fmt.len() {
            if let Some((precision, spec, used)) = precise_spec(&fmt[i + 1..]) {
                out.push(if spec == b'f' {
                    Piece::Float(next(&mut float_cursor), Some(precision))
                } else {
                    Piece::Cmpx(next(&mut cmpx_cursor), Some(precision))
                });
                i += 1 + used;
                continue;
            }
            match fmt[i + 1] {
                b'd' => out.push(Piece::Int(next(&mut int_cursor))),
                b'f' => out.push(Piece::Float(next(&mut float_cursor), None)),
                b'c' => out.push(Piece::Cmpx(next(&mut cmpx_cursor), None)),
                b'%' => out.push(Piece::Byte(b'%')),
                _ => return Err(unknown_specifier(fmt, i)),
            }
            i += 2;
        } else {
            out.push(Piece::Byte(fmt[i]));
            i += 1;
        }
    }
    Ok(out)
}

/// The error for the unknown specifier at byte `at` of `fmt`: shown as
/// `%` and the character after it, or up to the first letter after a `.`.
fn unknown_specifier(fmt: &[u8], at: usize) -> CqamError {
    let rest = std::str::from_utf8(&fmt[at + 1..]).unwrap_or("");
    let shown: String = if rest.starts_with('.') {
        let letter = rest.find(|c: char| c.is_ascii_alphabetic()).map_or(rest.len(), |p| p + 1);
        rest[..letter].chars().take(4).collect()
    } else {
        rest.chars().take(1).collect()
    };
    CqamError::TypeMismatch {
        instruction: "ECALL PRINT_STR".to_string(),
        detail: format!(
            "unknown format specifier \"%{}\" at byte {} of the string (a % prints as %%)",
            shown.escape_debug(),
            at
        ),
    }
}

/// A `.N` precision at the start of `rest`, then `f` or `c`: N, the
/// specifier and the bytes the three take.
fn precise_spec(rest: &[u8]) -> Option<(usize, u8, usize)> {
    let rest = rest.strip_prefix(b".")?;
    let digits = rest.iter().take(2).take_while(|b| b.is_ascii_digit()).count();
    let precision = std::str::from_utf8(&rest[..digits]).ok()?.parse().ok()?;
    let spec = rest.get(digits).copied().filter(|b| matches!(b, b'f' | b'c'))?;
    Some((precision, spec, 1 + digits + 1))
}

/// `v` in its shortest exact form, or with `precision` digits after the
/// point; a value that rounds to zero has no minus sign.
fn format_float(v: f64, precision: Option<usize>) -> String {
    let Some(precision) = precision else { return format!("{}", v) };
    let text = format!("{:.*}", precision, v);
    match text.strip_prefix('-') {
        Some(magnitude) if magnitude.bytes().all(|b| b == b'0' || b == b'.') => {
            magnitude.to_string()
        }
        _ => text,
    }
}

/// `re + i im` or `re - i |im|`, each part as [`format_float`] gives it.
fn format_complex(re: f64, im: f64, precision: Option<usize>) -> String {
    let magnitude = format_float(im.abs(), precision);
    let negative = im < 0.0 && magnitude.bytes().any(|b| (b'1'..=b'9').contains(&b));
    format!("{} {} i{}", format_float(re, precision), if negative { '-' } else { '+' }, magnitude)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cqam_core::instruction::Instruction;

    fn ctx() -> ExecutionContext {
        ExecutionContext::new(vec![Instruction::Halt])
    }

    #[test]
    fn print_int_ends_the_line_print_char_does_not() {
        let mut c = ctx();
        c.iregs.set(0, 72).unwrap();
        assert_eq!(render(&c, ProcId::PrintInt).unwrap().text, "72\n");
        assert_eq!(render(&c, ProcId::PrintChar).unwrap().text, "H");
    }

    #[test]
    fn print_str_expands_format_specifiers() {
        let mut c = ctx();
        for (i, b) in b"n=%d x=%f 100%%".iter().enumerate() {
            c.cmem.store(10 + i as u32, *b as i64);
        }
        c.iregs.set(0, 10).unwrap();
        c.iregs.set(1, 15).unwrap();
        c.iregs.set(2, 7).unwrap();
        c.fregs.set(1, 0.5).unwrap();
        assert_eq!(render(&c, ProcId::PrintStr).unwrap().text, "n=7 x=0.5 100%");
    }

    #[test]
    fn print_str_rounds_to_a_precision() {
        let mut c = ctx();
        let fmt = b"p=%.3f q=%.0f z=%.2c r=%f";
        for (i, b) in fmt.iter().enumerate() {
            c.cmem.store(10 + i as u32, *b as i64);
        }
        c.iregs.set(0, 10).unwrap();
        c.iregs.set(1, fmt.len() as i64).unwrap();
        c.fregs.set(1, 0.12499999999999997).unwrap();
        c.fregs.set(2, -0.4).unwrap();
        c.fregs.set(3, 2.5).unwrap();
        c.zregs.set(0, C64(0.712, -1e-17)).unwrap();
        // -0.4 rounds to 0, without a sign; so does -1e-17.
        assert_eq!(render(&c, ProcId::PrintStr).unwrap().text, "p=0.125 q=0 z=0.71 + i0.00 r=2.5");
    }

    #[test]
    fn print_cmpx_signs_the_imaginary_part() {
        assert_eq!(format_complex(1.0, -0.5, None), "1 - i0.5");
        assert_eq!(format_complex(1.0, -0.0, None), "1 + i0");
        assert_eq!(format_complex(-0.25, 2.0, Some(1)), "-0.2 + i2.0");
    }

    #[test]
    fn dump_regs_goes_to_stderr() {
        let mut c = ctx();
        c.iregs.set(3, 9).unwrap();
        c.fregs.set(2, 1.5).unwrap();
        let out = render(&c, ProcId::DumpRegs).unwrap();
        assert_eq!(out.stream, OutputStream::Stderr);
        assert_eq!(out.text, "  R 3 = 9\n  F 2 = 1.5\n");
    }

    #[test]
    fn print_hist_rejects_bad_register() {
        let mut c = ctx();
        c.iregs.set(0, 8).unwrap();
        assert!(render(&c, ProcId::PrintHist).is_err());
    }

    #[test]
    fn capture_is_shared_by_clones() {
        let mut c = ctx();
        c.output_capture = Some(new_capture());
        let worker = c.clone();
        worker.emit(EcallOutput { stream: OutputStream::Stdout, text: "w".into() });
        c.emit(EcallOutput { stream: OutputStream::Stdout, text: "m".into() });
        let got: Vec<String> =
            drain_capture(c.output_capture.as_ref().unwrap()).into_iter().map(|o| o.text).collect();
        assert_eq!(got, vec!["w", "m"]);
    }
}
