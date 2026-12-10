//! ECALL output: rendering and delivery.
//!
//! [`render`] turns an `ECALL` into the text it produces, without doing any
//! I/O. [`ExecutionContext::emit`](crate::context::ExecutionContext::emit)
//! then either writes that text to the process's stdout/stderr (the default,
//! used by `cqam-run`) or appends it to an [`OutputCapture`] buffer (used by
//! front ends such as the debugger, which own the terminal).
//!
//! Keeping rendering here means every front end shows exactly what the VM
//! would print. Between HFORK and HMERGE each thread's output waits in its
//! own buffer and is written in thread order when the region ends, so a
//! parallel program prints the same text on every run.

use cqam_core::complex::C64;
use std::sync::{Arc, Mutex};

use cqam_core::constants::CMEM_SIZE;
use cqam_core::error::CqamError;
use cqam_core::instruction::{FlagId, ProcId};
use cqam_core::quantum_backend::QuantumBackend;
use cqam_core::register::{HybridValue, RegFile};
use cqam_core::tag::MeasTag;

use crate::context::ExecutionContext;
use crate::psw::ProgramStateWord;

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

/// Write `output` to `sink`, or to stdout/stderr when there is none.
pub(crate) fn deliver(sink: Option<&OutputCapture>, output: EcallOutput) {
    match sink {
        Some(capture) => crate::sync::lock(capture).push(output),
        None => match output.stream {
            OutputStream::Stdout => print!("{}", output.text),
            OutputStream::Stderr => eprint!("{}", output.text),
        },
    }
}

/// A parallel region's output: each thread's held back while the region
/// runs, and written in thread order (thread 0's first) when it ends.
pub(crate) struct RegionOutput {
    /// Where it goes: the run's capture, or stdout/stderr when `None`.
    sink: Option<OutputCapture>,
    /// Each thread's output, by thread index.
    threads: Vec<OutputCapture>,
}

impl RegionOutput {
    /// Empty buffers for `threads` threads, to be written to `sink`.
    pub(crate) fn new(sink: Option<OutputCapture>, threads: u16) -> Self {
        Self { sink, threads: (0..threads).map(|_| new_capture()).collect() }
    }

    /// Thread `tid`'s buffer.
    pub(crate) fn thread(&self, tid: u16) -> OutputCapture {
        Arc::clone(&self.threads[usize::from(tid)])
    }

    /// Write every thread's output to the sink, in thread order.
    pub(crate) fn write(self) {
        for buffer in &self.threads {
            for output in drain_capture(buffer) {
                deliver(self.sink.as_ref(), output);
            }
        }
    }
}

/// Render the output of `ECALL proc_id` against the current machine state,
/// and for `DUMP_STATE` the quantum state `backend` holds.
///
/// Performs no I/O. Errors are the same runtime errors the instruction
/// raises (e.g. an out-of-range H register for `PRINT_HIST`).
pub fn render<B: QuantumBackend + ?Sized>(
    ctx: &ExecutionContext,
    proc_id: ProcId,
    backend: &B,
) -> Result<EcallOutput, CqamError> {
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
        ProcId::PrintArray => stdout(print_array(ctx)?),
        ProcId::EprintStr => EcallOutput {
            stream: OutputStream::Stderr,
            text: render_format_string(ctx).map_err(as_eprint_str)?,
        },
        ProcId::DumpRegs => EcallOutput { stream: OutputStream::Stderr, text: dump(ctx) },
        ProcId::DumpState => {
            EcallOutput { stream: OutputStream::Stderr, text: dump_state(ctx, backend)? }
        }
        ProcId::PrintHist => {
            use crate::histogram_fmt::{format_comparison, format_errors, format_histogram};
            let error = |detail: String| CqamError::TypeMismatch {
                instruction: "ECALL PRINT_HIST".to_string(),
                detail,
            };
            // Checked before narrowing: 256 must not wrap to H0.
            let h_register = |v: i64| {
                u8::try_from(v)
                    .ok()
                    .filter(|&h| h < 8)
                    .ok_or_else(|| error(format!("H register index {} out of range 0-7", v)))
            };
            let h_index = h_register(ctx.iregs.get(0)?)?;
            let mode = ctx.iregs.get(1)? as u32;
            let r2 = ctx.iregs.get(2)?;
            let (qubits, exact) = (ctx.config.default_qubits, !ctx.config.measured);

            let value = ctx.hregs.get(h_index)?.to_host()?;
            let output = match mode {
                4 => {
                    // r2 > 0 overrides the shots the QPU ran.
                    let given = (r2 > 0).then(|| u32::try_from(r2).unwrap_or(u32::MAX));
                    let shots = given.or(ctx.hreg_shots[usize::from(h_index)]);
                    format_errors(h_index, &value, qubits, exact, shots).map_err(error)?
                }
                5 => {
                    let other = h_register(r2)?;
                    let other_value = ctx.hregs.get(other)?.to_host()?;
                    format_comparison((h_index, &value), (other, &other_value), qubits, exact)
                        .map_err(error)?
                }
                _ => {
                    let top_k = if r2 > 0 { r2 as u32 } else { 5 };
                    format_histogram(h_index, &value, mode, top_k, qubits, exact)
                }
            };
            stdout(format!("{}\n", output))
        }
        ProcId::PrintCmpx => {
            // Out-of-range indices (negative or >= 256 included) must reach
            // zregs.get's bounds error rather than wrap to a valid register.
            let z_idx = u8::try_from(ctx.iregs.get(0)?).unwrap_or(u8::MAX);
            let C64(re, im) = ctx.zregs.get(z_idx)?;
            stdout(crate::format::format_complex(re, im, None))
        }
        // `exit` ends the thread (see the executor) and prints nothing.
        ProcId::Exit => stdout(String::new()),
    })
}

/// `DUMP_REGS`: the non-zero R, F and Z registers, the non-empty H
/// registers (their kind and size), and the flags set, a line each; a
/// value that depends on a mid-circuit outcome names the cycle it owes.
fn dump(ctx: &ExecutionContext) -> String {
    let mut text = String::new();
    let mut line = |file: char, r: u8, value: String, tag: MeasTag| {
        text.push_str(&format!("  {}{:2} = {}{}\n", file, r, value, owed(tag)));
    };
    for r in 0..16u8 {
        if let Some(v) = ctx.iregs.get(r).ok().filter(|v| *v != 0) {
            line('R', r, v.to_string(), ctx.iregs.tag(r));
        }
    }
    for r in 0..16u8 {
        if let Some(v) = ctx.fregs.get(r).ok().filter(|v| *v != 0.0) {
            line('F', r, v.to_string(), ctx.fregs.tag(r));
        }
    }
    for r in 0..16u8 {
        if let Some(C64(re, im)) = ctx.zregs.get(r).ok().filter(|z| z.0 != 0.0 || z.1 != 0.0) {
            line('Z', r, crate::format::format_complex(re, im, None), ctx.zregs.tag(r));
        }
    }
    let outcomes = |n: usize| format!("{} outcome{}", n, if n == 1 { "" } else { "s" });
    for r in 0..16u8 {
        let value = match ctx.hregs.get(r) {
            Ok(HybridValue::Int(v)) => format!("int {}", v),
            Ok(HybridValue::Float(v)) => format!("float {}", v),
            Ok(HybridValue::Dist(dist)) => format!("dist, {}", outcomes(dist.len())),
            Ok(HybridValue::Hist(hist)) => {
                format!("hist, {}, {} shots", outcomes(hist.counts.len()), hist.total_shots)
            }
            // Reading it back would cost a transfer: a debug dump need not.
            Ok(HybridValue::DeviceDist(_)) => "dist, on the device".to_string(),
            Ok(HybridValue::Empty) | Err(_) => continue,
        };
        line('H', r, value, ctx.hregs.tag(r));
    }
    let flags: Vec<String> =
        flags_set(ctx).into_iter().map(|f| format!("{}{}", f, owed(ctx.psw.flag_tag(f)))).collect();
    if !flags.is_empty() {
        text.push_str(&format!("  flags: {}\n", flags.join(", ")));
    }
    text
}

/// `DUMP_STATE`: the state in `Q[R0]`, a line each for its non-zero
/// amplitudes (a pure state) or density matrix elements (a mixed one),
/// read from `backend`. A QPU's state cannot be read: an error.
fn dump_state<B: QuantumBackend + ?Sized>(
    ctx: &ExecutionContext,
    backend: &B,
) -> Result<String, CqamError> {
    let error = |detail: String| CqamError::TypeMismatch {
        instruction: "ECALL DUMP_STATE".to_string(),
        detail,
    };
    let r0 = ctx.iregs.get(0)?;
    let last = ctx.qregs.len() - 1;
    let q = usize::try_from(r0)
        .ok()
        .filter(|&q| q <= last)
        .ok_or_else(|| error(format!("r0 = {} is not a Q register (0-{})", r0, last)))?;
    let handle = ctx.qregs[q].ok_or_else(|| error(format!("Q{} holds no state", q)))?;
    let readable = |e: CqamError| match e {
        CqamError::QpuUnsupportedOperation { .. } => CqamError::QpuUnsupportedOperation {
            operation: "ecall dump_state".to_string(),
            detail: "a QPU's state cannot be read; dump_state runs on the simulator".to_string(),
        },
        e => e,
    };
    let pure = backend.is_pure(handle).map_err(readable)?;
    let n = usize::from(backend.num_qubits(handle).map_err(readable)?);
    let dim = backend.dimension(handle).map_err(readable)?;
    let ket = |k: usize| format!("{:0n$b}", k, n = n);
    let qubits = format!("{} qubit{}", n, if n == 1 { "" } else { "s" });
    let nonzero = |z: &C64| z.0.abs() > 1e-12 || z.1.abs() > 1e-12;
    let mut text;
    if pure {
        text = format!("  Q{}: {}, pure\n", q, qubits);
        let amplitudes = backend.amplitudes_in(handle, 0..dim).map_err(readable)?;
        for (k, z) in amplitudes.iter().enumerate().filter(|(_, z)| nonzero(z)) {
            text.push_str(&format!("  |{}>  {}\n", ket(k), crate::format::amplitude(*z)));
        }
    } else {
        let purity = crate::format::significant(backend.purity(handle).map_err(readable)?);
        text = format!("  Q{}: {}, mixed, purity {}\n", q, qubits, purity);
        for row in 0..dim {
            let elements = backend.row_elements(handle, row, 0..dim).map_err(readable)?;
            for (col, z) in elements.iter().enumerate().filter(|(_, z)| nonzero(z)) {
                let element = crate::format::amplitude(*z);
                text.push_str(&format!("  |{}><{}|  {}\n", ket(row), ket(col), element));
            }
        }
    }
    Ok(text)
}

/// `PRINT_ARRAY`: the R1 values at CMEM address R0, of kind R2 (0 int,
/// 1 float, 2 complex in two cells), as `[a, b, c]` and a newline; the
/// floats with R3 digits after the point, in their shortest exact form
/// when R3 is negative.
fn print_array(ctx: &ExecutionContext) -> Result<String, CqamError> {
    let (addr, count, kind) = array(ctx)?;
    let digits = ctx.iregs.get(3)?;
    let precision = match digits {
        ..0 => None,
        0..=99 => Some(digits as usize),
        _ => {
            return Err(array_error(format!(
                "r3 = {} digits after the point is more than 99",
                digits
            )));
        }
    };
    let values: Vec<String> = (0..count)
        .map(|i| match kind {
            ArrayKind::Int => ctx.cmem_load(addr + i).to_string(),
            ArrayKind::Float => crate::format::format_float(ctx.cmem_load_f64(addr + i), precision),
            ArrayKind::Complex => {
                let C64(re, im) = ctx.cmem_load_c64(addr + 2 * i);
                crate::format::format_complex(re, im, precision)
            }
        })
        .collect();
    Ok(format!("[{}]\n", values.join(", ")))
}

/// What a `print_array` value is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ArrayKind {
    Int,
    Float,
    Complex,
}

/// The array `print_array` prints: its address, its length and its kind,
/// or the error for registers that name none in CMEM.
fn array(ctx: &ExecutionContext) -> Result<(u32, u32, ArrayKind), CqamError> {
    let (addr, count, kind) = (ctx.iregs.get(0)?, ctx.iregs.get(1)?, ctx.iregs.get(2)?);
    let (kind, cells) = match kind {
        0 => (ArrayKind::Int, 1),
        1 => (ArrayKind::Float, 1),
        2 => (ArrayKind::Complex, 2),
        _ => {
            return Err(array_error(format!(
                "r2 = {} is not an array kind (0 int, 1 float, 2 complex)",
                kind
            )));
        }
    };
    let size = CMEM_SIZE as i64;
    let fits = (0..size).contains(&addr)
        && count >= 0
        && count.checked_mul(cells).is_some_and(|n| n <= size - addr);
    if !fits {
        return Err(array_error(format!(
            "an array at {} of {} values ({} cell(s) each) does not fit in CMEM ({} cells)",
            addr, count, cells, CMEM_SIZE
        )));
    }
    Ok((addr as u32, count as u32, kind))
}

/// The CMEM cells `print_array` reads: its address and cells; `None` for
/// registers that name no array.
pub fn array_cells(ctx: &ExecutionContext) -> Option<(u32, u32)> {
    let (addr, count, kind) = array(ctx).ok()?;
    Some((addr, if kind == ArrayKind::Complex { 2 * count } else { count }))
}

/// A `print_array` error.
fn array_error(detail: String) -> CqamError {
    CqamError::TypeMismatch { instruction: "ECALL PRINT_ARRAY".to_string(), detail }
}

/// The flags set in `ctx`, in ID order: those `dump_regs` prints.
pub fn flags_set(ctx: &ExecutionContext) -> Vec<FlagId> {
    (0..ProgramStateWord::FLAG_COUNT as u8)
        .filter(|&id| ctx.psw.get_flag(id))
        .filter_map(|id| FlagId::try_from(id).ok())
        .collect()
}

/// What a value tagged `tag` owes to a mid-circuit measurement, for
/// `dump_regs`: nothing, or the cycle of the latest outcome it depends on.
fn owed(tag: MeasTag) -> String {
    match tag.latest() {
        Some(cycle) if tag.is_unavailable() => {
            format!(" (outcome of cycle {}, unavailable)", cycle)
        }
        Some(cycle) => format!(" (outcome of cycle {})", cycle),
        None => String::new(),
    }
}

/// `error`, which `PRINT_STR` would raise, as `EPRINT_STR`'s.
fn as_eprint_str(error: CqamError) -> CqamError {
    match error {
        CqamError::TypeMismatch { instruction, detail } if instruction == "ECALL PRINT_STR" => {
            CqamError::TypeMismatch { instruction: "ECALL EPRINT_STR".to_string(), detail }
        }
        error => error,
    }
}

/// `PRINT_STR`: the format string ([`crate::format`]) in the R1 cells of
/// CMEM from address R0. The string must lie within CMEM: 0 <= R0 and
/// R0 + R1 <= CMEM size.
fn render_format_string(ctx: &ExecutionContext) -> Result<String, CqamError> {
    crate::format::render(ctx, &format_bytes(ctx)?)
}

/// The CMEM cells `print_str`'s `%s` specifiers read: each string's
/// address and cells, its NUL included.
pub fn strings_read(ctx: &ExecutionContext) -> Vec<(u32, u32)> {
    format_bytes(ctx).map(|fmt| crate::format::strings(ctx, &fmt)).unwrap_or_default()
}

/// The registers an `ecall` reads that its instruction does not name: the
/// ones `print_str`'s specifiers take, `print_cmpx`'s Z register,
/// `print_hist`'s H register, and every R, F, Z and H register for
/// `dump_regs` (which reads the flags set too: see [`flags_set`]).
/// Nothing for a string or a register index the `ecall` would refuse.
pub fn registers_read(ctx: &ExecutionContext, proc_id: ProcId) -> Vec<(RegFile, u8)> {
    let indexed = |file: RegFile| {
        let index = ctx.iregs.get(0).ok().and_then(|v| u8::try_from(v).ok());
        index.map(|i| vec![(file, i)]).unwrap_or_default()
    };
    match proc_id {
        ProcId::PrintStr | ProcId::EprintStr => {
            format_bytes(ctx).map(|fmt| crate::format::registers(&fmt)).unwrap_or_default()
        }
        ProcId::PrintCmpx => indexed(RegFile::Z),
        ProcId::Exit | ProcId::DumpState | ProcId::PrintArray => Vec::new(),
        ProcId::PrintHist => {
            // Mode 5 compares H[r0] with H[r2].
            let mut regs = indexed(RegFile::H);
            let other = ctx.iregs.get(2).ok().and_then(|v| u8::try_from(v).ok());
            if ctx.iregs.get(1).ok() == Some(5)
                && let Some(h) = other
            {
                regs.push((RegFile::H, h));
            }
            regs
        }
        ProcId::DumpRegs => (0..16)
            .flat_map(|r| [RegFile::R, RegFile::F, RegFile::Z, RegFile::H].map(|file| (file, r)))
            .collect(),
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
            let cell = ctx.cmem_load(addr as u32);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::format_complex;
    use cqam_core::instruction::Instruction;

    fn ctx() -> ExecutionContext {
        ExecutionContext::new(vec![Instruction::Halt])
    }

    fn backend() -> cqam_sim::backend::SimulationBackend {
        cqam_sim::backend::SimulationBackend::new()
    }

    #[test]
    fn print_int_ends_the_line_print_char_does_not() {
        let mut c = ctx();
        c.iregs.set(0, 72).unwrap();
        assert_eq!(render(&c, ProcId::PrintInt, &backend()).unwrap().text, "72\n");
        assert_eq!(render(&c, ProcId::PrintChar, &backend()).unwrap().text, "H");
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
        assert_eq!(render(&c, ProcId::PrintStr, &backend()).unwrap().text, "n=7 x=0.5 100%");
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
        assert_eq!(
            render(&c, ProcId::PrintStr, &backend()).unwrap().text,
            "p=0.125 q=0 z=0.71 + i0.00 r=2.5"
        );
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
        let out = render(&c, ProcId::DumpRegs, &backend()).unwrap();
        assert_eq!(out.stream, OutputStream::Stderr);
        assert_eq!(out.text, "  R 3 = 9\n  F 2 = 1.5\n");
    }

    #[test]
    fn print_hist_rejects_bad_register() {
        let mut c = ctx();
        c.iregs.set(0, 8).unwrap();
        assert!(render(&c, ProcId::PrintHist, &backend()).is_err());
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
