//! `ecall` output as JSON Lines (`cqam-run --output jsonl`): each call's
//! output becomes one JSON object, written on a line of stdout whatever
//! its stream, for a program that reads another's results.
//!
//! An object holds the call's `cycle` (counting from 1, as measurement tags
//! do), its `thread`, its `proc` (`print_str`, ...), the `stream` its text
//! is for, and the `text`. `print_hist` adds `hist`: what each register it
//! prints holds, as data, with the shots behind a distribution measured on
//! a QPU.

use cqam_core::error::CqamError;
use cqam_core::instruction::ProcId;
use cqam_core::register::HybridValue;

use crate::context::ExecutionContext;
use crate::ecall::{EcallOutput, OutputStream};

/// `output`, which `ecall proc_id` produced in `ctx`, as a JSON Lines
/// record for stdout.
///
/// # Errors
///
/// When an H register `print_hist` printed cannot be read back from its
/// device.
pub(crate) fn record(
    ctx: &ExecutionContext,
    proc_id: ProcId,
    output: EcallOutput,
) -> Result<EcallOutput, CqamError> {
    let stream = match output.stream {
        OutputStream::Stdout => "stdout",
        OutputStream::Stderr => "stderr",
    };
    let mut line = format!(
        "{{\"cycle\":{},\"thread\":{},\"proc\":{},\"stream\":\"{}\",\"text\":{}",
        ctx.cycle_count,
        ctx.thread_id,
        string(&proc_id.name().to_ascii_lowercase()),
        stream,
        string(&output.text)
    );
    if proc_id == ProcId::PrintHist {
        // The registers the call printed (it checked their indices): H[r0],
        // and H[r2] in mode 5.
        let mut regs = vec![ctx.iregs.get(0)?];
        if ctx.iregs.get(1)? == 5 {
            regs.push(ctx.iregs.get(2)?);
        }
        let mut hist = Vec::new();
        for r in regs {
            let h = u8::try_from(r).unwrap_or(u8::MAX);
            let value = ctx.hregs.get(h)?.to_host()?;
            let shots = ctx.hreg_shots.get(usize::from(h)).copied().flatten();
            hist.push(register(h, &value, !ctx.config.measured, shots));
        }
        line.push_str(&format!(",\"hist\":[{}]", hist.join(",")));
    }
    line.push_str("}\n");
    Ok(EcallOutput { stream: OutputStream::Stdout, text: line })
}

/// What H register `h` holds, as a JSON object: a distribution's
/// probabilities (`exact` unless measured on a QPU, then with the `shots`
/// behind them when they are known) or a histogram's counts, each
/// `[state, value]` in state order; a sample; a float.
fn register(h: u8, value: &HybridValue, exact: bool, shots: Option<u32>) -> String {
    let pairs = |entries: Vec<(u64, String)>| {
        let items: Vec<String> =
            entries.into_iter().map(|(k, v)| format!("[{},{}]", k, v)).collect();
        format!("[{}]", items.join(","))
    };
    match value {
        HybridValue::Dist(entries) => {
            let mut entries: Vec<(u64, String)> =
                entries.iter().map(|&(k, p)| (k, number(p))).collect();
            entries.sort_by_key(|&(k, _)| k);
            let shots = shots.map_or(String::new(), |n| format!(",\"shots\":{}", n));
            let probabilities = pairs(entries);
            format!(
                "{{\"h\":{},\"exact\":{}{},\"probabilities\":{}}}",
                h, exact, shots, probabilities
            )
        }
        HybridValue::Hist(hist) => {
            let counts = hist.counts.iter().map(|(&k, &c)| (k, c.to_string())).collect();
            format!("{{\"h\":{},\"shots\":{},\"counts\":{}}}", h, hist.total_shots, pairs(counts))
        }
        HybridValue::Int(k) => format!("{{\"h\":{},\"sample\":{}}}", h, k),
        HybridValue::Float(v) => format!("{{\"h\":{},\"float\":{}}}", h, number(*v)),
        // `record` reads device distributions back first.
        HybridValue::DeviceDist(_) | HybridValue::Empty => format!("{{\"h\":{}}}", h),
    }
}

/// `v` as a JSON number; `null` for one JSON has none for.
fn number(v: f64) -> String {
    if v.is_finite() { format!("{}", v) } else { "null".to_string() }
}

/// `s` as a JSON string.
fn string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if u32::from(c) < 0x20 => out.push_str(&format!("\\u{:04x}", u32::from(c))),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}
