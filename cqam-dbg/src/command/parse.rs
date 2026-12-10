//! Tokenizer and grammar for the debugger command language.
//!
//! Supports case-insensitive commands with unambiguous prefix matching.
//! See `design/cqam-dbg-architecture.md` Section 3 for the full command spec.

use super::{
    Command, DeleteTarget, FocusTarget, InfoSubcommand, Location, PrintTarget, UnwatchTarget,
};
use crate::engine::{Assignment, TrapPolicy};
use cqam_core::complex::C64;
use cqam_sim::noise::NoiseMethod;
use cqam_vm::isr::MaskableTrap;

/// All known top-level command names for prefix matching.
const COMMAND_NAMES: &[(&str, &[&str])] = &[
    ("step", &["s", "si", "stepi"]),
    ("next", &["n", "ni", "nexti"]),
    ("continue", &["c"]),
    ("run", &["r"]),
    ("until", &["u"]),
    ("advance", &[]),
    ("finish", &["fin"]),
    ("break", &["b"]),
    ("tbreak", &["tb"]),
    ("delete", &["del", "d"]),
    ("display", &[]),
    ("undisplay", &[]),
    ("enable", &[]),
    ("disable", &["dis"]),
    ("watch", &[]),
    ("unwatch", &[]),
    ("print", &["p"]),
    ("list", &["l"]),
    ("info", &[]),
    ("set", &[]),
    ("trap", &[]),
    ("thread", &[]),
    ("focus", &[]),
    ("load", &[]),
    ("restart", &[]),
    ("quit", &["q", "exit"]),
    ("help", &["h"]),
];

/// Parse a command string into a `Command`.
///
/// Supports case-insensitive commands and unambiguous prefix matching.
pub fn parse_command(input: &str) -> Result<Command, String> {
    // A leading ':' (vi-style) is accepted and ignored.
    let input = input.trim();
    let input = input.strip_prefix(':').unwrap_or(input).trim_start();
    if input.is_empty() {
        return Ok(Command::Empty);
    }

    let tokens: Vec<&str> = input.split_whitespace().collect();
    let cmd_token = tokens[0].to_lowercase();
    let rest = &tokens[1..];

    // gdb's names for the call stack.
    if matches!(cmd_token.as_str(), "bt" | "backtrace" | "where") {
        return Ok(Command::Info(InfoSubcommand::Stack));
    }

    // First try exact alias match.
    if let Some(resolved) = resolve_exact_alias(&cmd_token) {
        return dispatch_command(resolved, rest, input);
    }

    // Then try unambiguous prefix matching.
    let resolved = resolve_prefix(&cmd_token)?;
    dispatch_command(resolved, rest, input)
}

/// Check for exact alias matches (s, n, c, r, u, l, fin, b, d, p, q, h, ...).
fn resolve_exact_alias(token: &str) -> Option<&'static str> {
    for &(name, aliases) in COMMAND_NAMES {
        if token == name {
            return Some(name);
        }
        for &alias in aliases {
            if token == alias {
                return Some(name);
            }
        }
    }
    None
}

/// Resolve a prefix to a unique command name.
fn resolve_prefix(prefix: &str) -> Result<&'static str, String> {
    let mut matches: Vec<&str> = Vec::new();

    for &(name, _) in COMMAND_NAMES {
        if name.starts_with(prefix) {
            matches.push(name);
        }
    }

    match matches.len() {
        0 => Err(format!("Unknown command: '{}'", prefix)),
        1 => Ok(matches[0]),
        _ => {
            // Check if it's an exact match for one of them.
            for &m in &matches {
                if m == prefix {
                    return Ok(m);
                }
            }
            Err(format!("Ambiguous command '{}': could be {}", prefix, matches.join(", ")))
        }
    }
}

/// Dispatch to the appropriate command parser based on the resolved command name.
fn dispatch_command(name: &str, args: &[&str], _full_input: &str) -> Result<Command, String> {
    match name {
        "step" => parse_step(args),
        "next" => Ok(Command::Next),
        "continue" => Ok(Command::Continue),
        "run" => parse_run(args),
        // gdb's: run to a place, as 'run to' does.
        "until" | "advance" => parse_location(args, name).map(Command::RunTo),
        "finish" => Ok(Command::Finish),
        "break" => parse_break(args),
        "tbreak" => parse_break(args).map(|cmd| Command::TBreak(Box::new(cmd))),
        "delete" => parse_delete(args),
        "enable" => parse_enable(args),
        "disable" => parse_disable(args),
        "watch" => parse_watch(args),
        "unwatch" => parse_unwatch(args),
        "print" => parse_print(args),
        "display" => match args {
            [] => Ok(Command::Display(None)),
            _ => match parse_print(args)? {
                Command::Print(target) => Ok(Command::Display(Some((args.join(" "), target)))),
                _ => unreachable!("parse_print gives a Print"),
            },
        },
        "undisplay" => match args {
            [all] if all.eq_ignore_ascii_case("all") => Ok(Command::Undisplay(DeleteTarget::All)),
            [n] => n
                .parse::<usize>()
                .map(|id| Command::Undisplay(DeleteTarget::Id(id)))
                .map_err(|_| format!("Invalid display number: '{}'", n)),
            _ => Err("Usage: undisplay N|all".to_string()),
        },
        "list" => match args {
            [] => Ok(Command::List(None)),
            _ => parse_location(args, "list").map(|loc| Command::List(Some(loc))),
        },
        "info" => parse_info(args),
        "set" => parse_set(args),
        "trap" => parse_trap(args),
        "thread" => parse_thread(args),
        "focus" => parse_focus(args),
        "load" => parse_load(args),
        "restart" => Ok(Command::Restart),
        "quit" => Ok(Command::Quit),
        "help" => Ok(Command::Help(args.first().map(|s| s.to_string()))),
        _ => Err(format!("Unknown command: '{}'", name)),
    }
}

// ---------------------------------------------------------------------------
// Individual command parsers
// ---------------------------------------------------------------------------

fn parse_step(args: &[&str]) -> Result<Command, String> {
    let count = if args.is_empty() {
        1
    } else {
        args[0].parse::<usize>().map_err(|_| format!("Invalid step count: '{}'", args[0]))?
    };
    if count == 0 {
        return Err("Step count must be at least 1".to_string());
    }
    Ok(Command::Step(count))
}

fn parse_thread(args: &[&str]) -> Result<Command, String> {
    match args {
        [] => Ok(Command::Thread(None)),
        [n] => n
            .parse::<u16>()
            .map(|n| Command::Thread(Some(n)))
            .map_err(|_| format!("Invalid thread number: '{}'", n)),
        _ => Err("Usage: thread [N]".to_string()),
    }
}

fn parse_run(args: &[&str]) -> Result<Command, String> {
    if args.is_empty() {
        return Ok(Command::Run);
    }
    if args.len() >= 2 && args[0].to_lowercase() == "to" {
        return parse_location(&args[1..], "run to").map(Command::RunTo);
    }
    Err("Usage: run [to ADDR|LABEL|line N]".to_string())
}

fn parse_break(args: &[&str]) -> Result<Command, String> {
    if args.is_empty() {
        return Err("Usage: break ADDR|LABEL|line N|class CLASSNAME [if COND]".to_string());
    }

    // break class CLASSNAME
    if args[0].to_lowercase() == "class" {
        if args.len() < 2 {
            let names = cqam_core::instruction::InstrClass::ALL.map(|c| c.name()).join("|");
            return Err(format!("Usage: break class CLASSNAME ({names})"));
        }
        return Ok(Command::BreakClass(args[1].to_lowercase()));
    }

    // break line N [if COND]. A bare `break line` (or `break line if ...`)
    // still targets a label named "line".
    if args[0].eq_ignore_ascii_case("line")
        && args.len() >= 2
        && !args[1].eq_ignore_ascii_case("if")
    {
        let (target_args, cond_str) = split_condition(&args[1..])?;
        if target_args.len() != 1 {
            return Err("Usage: break line N [if COND]".to_string());
        }
        let line = target_args[0]
            .parse::<usize>()
            .map_err(|_| format!("Invalid line number: '{}'", target_args[0]))?;
        if line == 0 {
            return Err("Line numbers start at 1".to_string());
        }
        return Ok(Command::BreakLine(line, cond_str));
    }

    let (target_args, cond_str) = split_condition(args)?;

    if target_args.len() != 1 {
        return Err("Expected a single address or label for breakpoint target".to_string());
    }

    let target = target_args[0];

    if let Some(addr) = parse_address(target) {
        Ok(Command::BreakAddr(addr, cond_str))
    } else {
        Ok(Command::BreakLabel(target.to_string(), cond_str))
    }
}

/// Split breakpoint arguments at the `if` keyword into (target, condition).
fn split_condition<'a, 'b>(args: &'a [&'b str]) -> Result<(&'a [&'b str], Option<String>), String> {
    let Some(pos) = args.iter().position(|t| t.eq_ignore_ascii_case("if")) else {
        return Ok((args, None));
    };
    if pos == 0 {
        return Err("Missing breakpoint target before 'if'".to_string());
    }
    let cond_tokens = &args[pos + 1..];
    if cond_tokens.is_empty() {
        return Err("Missing condition after 'if'".to_string());
    }
    Ok((&args[..pos], Some(cond_tokens.join(" "))))
}

fn parse_delete(args: &[&str]) -> Result<Command, String> {
    if args.is_empty() {
        return Err("Usage: delete N|all".to_string());
    }
    if args[0].to_lowercase() == "all" {
        return Ok(Command::Delete(DeleteTarget::All));
    }
    let id =
        args[0].parse::<usize>().map_err(|_| format!("Invalid breakpoint ID: '{}'", args[0]))?;
    Ok(Command::Delete(DeleteTarget::Id(id)))
}

fn parse_enable(args: &[&str]) -> Result<Command, String> {
    if args.is_empty() {
        return Err("Usage: enable N".to_string());
    }
    let id =
        args[0].parse::<usize>().map_err(|_| format!("Invalid breakpoint ID: '{}'", args[0]))?;
    Ok(Command::Enable(id))
}

fn parse_disable(args: &[&str]) -> Result<Command, String> {
    if args.is_empty() {
        return Err("Usage: disable N".to_string());
    }
    let id =
        args[0].parse::<usize>().map_err(|_| format!("Invalid breakpoint ID: '{}'", args[0]))?;
    Ok(Command::Disable(id))
}

fn parse_watch(args: &[&str]) -> Result<Command, String> {
    if args.is_empty() {
        return Err("Usage: watch REG (e.g., R3, F0, Z1)".to_string());
    }
    Ok(Command::Watch(args[0].to_uppercase()))
}

fn parse_unwatch(args: &[&str]) -> Result<Command, String> {
    if args.is_empty() {
        return Err("Usage: unwatch REG|all".to_string());
    }
    if args[0].to_lowercase() == "all" {
        return Ok(Command::Unwatch(UnwatchTarget::All));
    }
    Ok(Command::Unwatch(UnwatchTarget::Register(args[0].to_uppercase())))
}

fn parse_print(args: &[&str]) -> Result<Command, String> {
    if args.is_empty() {
        return Err("Usage: print REG|CMEM[ADDR]|CMEM[ADDR..ADDR]".to_string());
    }

    let joined = args.join("");
    let lower = joined.to_lowercase();

    // CMEM[ADDR..ADDR] range
    if lower.starts_with("cmem[") && lower.ends_with(']') {
        let inner = &joined[5..joined.len() - 1]; // between [ and ]
        if let Some(dot_pos) = inner.find("..") {
            let lo_str = &inner[..dot_pos];
            let hi_str = &inner[dot_pos + 2..];
            let lo = cmem_address(lo_str)
                .ok_or_else(|| format!("Invalid CMEM start address: '{}'", lo_str))?;
            let hi = cmem_address(hi_str)
                .ok_or_else(|| format!("Invalid CMEM end address: '{}'", hi_str))?;
            return Ok(Command::Print(PrintTarget::CmemRange(lo, hi)));
        } else {
            let addr =
                cmem_address(inner).ok_or_else(|| format!("Invalid CMEM address: '{}'", inner))?;
            return Ok(Command::Print(PrintTarget::CmemAddr(addr)));
        }
    }

    // Register name
    Ok(Command::Print(PrintTarget::Register(args[0].to_uppercase())))
}

fn parse_info(args: &[&str]) -> Result<Command, String> {
    if args.is_empty() {
        return Err(
            "Usage: info breakpoints|watchpoints|registers|quantum|psw|resources|stack|labels|program|backend|traps|threads|status|display"
                .to_string(),
        );
    }

    let sub = args[0].to_lowercase();

    // Allow unambiguous prefix matching for info subcommands.
    let sub_names = [
        "breakpoints",
        "watchpoints",
        "registers",
        "quantum",
        "psw",
        "resources",
        "stack",
        "labels",
        "program",
        "backend",
        "noise",
        "traps",
        "threads",
        "status",
        "display",
    ];

    // `info b` stays `info breakpoints` and `info s` `info stack`, as in
    // gdb; so do `info st` and `info sta`, which `status` would make
    // ambiguous.
    let resolved = match sub.as_str() {
        "b" => "breakpoints",
        "s" | "st" | "sta" => "stack",
        _ => resolve_info_sub(&sub, &sub_names)?,
    };

    match resolved {
        "breakpoints" => Ok(Command::Info(InfoSubcommand::Breakpoints)),
        "watchpoints" => Ok(Command::Info(InfoSubcommand::Watchpoints)),
        "registers" => {
            let file = args.get(1).map(|s| s.to_uppercase());
            Ok(Command::Info(InfoSubcommand::Registers(file)))
        }
        "quantum" => {
            if let Some(qarg) = args.get(1) {
                let upper = qarg.to_uppercase();
                if let Some(rest) = upper.strip_prefix('Q') {
                    let idx = rest
                        .parse::<u8>()
                        .map_err(|_| format!("Invalid Q register: '{}'", qarg))?;
                    if idx > 7 {
                        return Err(format!("Q register index out of range: {}", idx));
                    }
                    Ok(Command::Info(InfoSubcommand::Quantum(Some(idx))))
                } else {
                    Err(format!("Expected Q register name (e.g., Q0), got '{}'", qarg))
                }
            } else {
                Ok(Command::Info(InfoSubcommand::Quantum(None)))
            }
        }
        "psw" => Ok(Command::Info(InfoSubcommand::Psw)),
        "resources" => Ok(Command::Info(InfoSubcommand::Resources)),
        "stack" => Ok(Command::Info(InfoSubcommand::Stack)),
        "labels" => Ok(Command::Info(InfoSubcommand::Labels)),
        "program" => Ok(Command::Info(InfoSubcommand::Program)),
        "backend" | "noise" => Ok(Command::Info(InfoSubcommand::Backend)),
        "traps" => Ok(Command::Info(InfoSubcommand::Traps)),
        "threads" => Ok(Command::Info(InfoSubcommand::Threads)),
        "status" => Ok(Command::Info(InfoSubcommand::Status)),
        "display" => Ok(Command::Info(InfoSubcommand::Display)),
        _ => Err(format!("Unknown info subcommand: '{}'", sub)),
    }
}

fn resolve_info_sub<'a>(prefix: &str, names: &[&'a str]) -> Result<&'a str, String> {
    // Exact match first.
    for &name in names {
        if name == prefix {
            return Ok(name);
        }
    }
    let matches: Vec<&str> = names.iter().filter(|n| n.starts_with(prefix)).copied().collect();
    match matches.len() {
        0 => Err(format!("Unknown info subcommand: '{}'. Available: {}", prefix, names.join(", "))),
        1 => Ok(matches[0]),
        _ => {
            Err(format!("Ambiguous info subcommand '{}': could be {}", prefix, matches.join(", ")))
        }
    }
}

fn parse_set(args: &[&str]) -> Result<Command, String> {
    if args.is_empty() {
        return Err(SET_USAGE.to_string());
    }

    let sub = args[0].to_lowercase();
    match sub.as_str() {
        "var" | "variable" => parse_assignment(&args[1..].join("")).map(Command::SetVar),
        "threshold" | "thresh" => {
            if args.len() < 2 {
                return Err("Usage: set threshold FLOAT".to_string());
            }
            let val: f64 =
                args[1].parse().map_err(|_| format!("Invalid threshold value: '{}'", args[1]))?;
            if !(0.0..=1.0).contains(&val) {
                return Err("Threshold must be between 0.0 and 1.0".to_string());
            }
            Ok(Command::SetThreshold(val))
        }
        "topk" => {
            if args.len() < 2 {
                return Err("Usage: set topk N".to_string());
            }
            let val: usize =
                args[1].parse().map_err(|_| format!("Invalid topk value: '{}'", args[1]))?;
            if val == 0 {
                return Err("topk must be at least 1".to_string());
            }
            Ok(Command::SetTopK(val))
        }
        "qreg" => {
            if args.len() < 2 {
                return Err("Usage: set qreg QN (e.g., Q0)".to_string());
            }
            let upper = args[1].to_uppercase();
            if let Some(rest) = upper.strip_prefix('Q') {
                let idx: u8 =
                    rest.parse().map_err(|_| format!("Invalid Q register: '{}'", args[1]))?;
                if idx > 7 {
                    return Err(format!("Q register index out of range: {}", idx));
                }
                Ok(Command::SetQReg(idx))
            } else {
                Err(format!("Expected Q register name (e.g., Q0), got '{}'", args[1]))
            }
        }
        "backend" => {
            let usage = "Usage: set backend sv|dm (statevector or density matrix)";
            match args.get(1).map(|a| a.to_lowercase()).as_deref() {
                Some("sv" | "statevector") => Ok(Command::SetBackend(false)),
                Some("dm" | "density-matrix" | "density") => Ok(Command::SetBackend(true)),
                _ => Err(usage.to_string()),
            }
        }
        "noise" => {
            if args.len() < 2 {
                return Err("Usage: set noise PROFILE|FILE.toml|none".to_string());
            }
            let spec = args[1..].join(" ");
            if spec.eq_ignore_ascii_case("none") || spec.eq_ignore_ascii_case("off") {
                Ok(Command::SetNoise(None))
            } else {
                Ok(Command::SetNoise(Some(spec)))
            }
        }
        "noise-method" | "noise_method" | "method" => {
            let usage = "Usage: set noise-method auto|density-matrix|trajectory";
            let arg = args.get(1).ok_or_else(|| usage.to_string())?;
            if arg.eq_ignore_ascii_case("auto") {
                return Ok(Command::SetNoiseMethod(None));
            }
            NoiseMethod::parse(arg)
                .map(|m| Command::SetNoiseMethod(Some(m)))
                .ok_or_else(|| format!("Unknown noise method '{}'. {}", arg, usage))
        }
        "seed" => {
            let usage = "Usage: set seed N|random";
            let arg = args.get(1).ok_or_else(|| usage.to_string())?;
            if arg.eq_ignore_ascii_case("random") {
                return Ok(Command::SetSeed(None));
            }
            arg.parse::<u64>()
                .map(|n| Command::SetSeed(Some(n)))
                .map_err(|_| format!("Invalid seed '{}'. {}", arg, usage))
        }
        "fidelity-threshold" | "fidelity_threshold" | "fidelity" => {
            let usage = "Usage: set fidelity-threshold FLOAT (0 turns the QuantumError check off)";
            let val: f64 = args
                .get(1)
                .ok_or_else(|| usage.to_string())?
                .parse()
                .map_err(|_| usage.to_string())?;
            if !(0.0..=1.0).contains(&val) {
                return Err("fidelity-threshold must be between 0.0 and 1.0".to_string());
            }
            Ok(Command::SetFidelityThreshold(val))
        }
        "max-cycles" | "max_cycles" | "maxcycles" => {
            let usage = "Usage: set max-cycles N";
            let val: usize = args
                .get(1)
                .ok_or_else(|| usage.to_string())?
                .parse()
                .map_err(|_| usage.to_string())?;
            if val == 0 {
                return Err("max-cycles must be at least 1".to_string());
            }
            Ok(Command::SetMaxCycles(val))
        }
        "dm-limit" | "dm_limit" | "max-dm-gib" => {
            let usage = "Usage: set dm-limit GiB (largest density matrix; 0 = unlimited)";
            let val: f64 = args
                .get(1)
                .ok_or_else(|| usage.to_string())?
                .parse()
                .map_err(|_| usage.to_string())?;
            if !val.is_finite() || val < 0.0 {
                return Err(usage.to_string());
            }
            Ok(Command::SetDmLimit(val))
        }
        _ => Err(format!("Unknown set option: '{}'. {}", sub, SET_USAGE)),
    }
}

/// `set var`'s usage.
const SET_VAR_USAGE: &str = "Usage: set var rN|fN|zN|cmem[ADDR] = VALUE";

/// `REG = VALUE` or `CMEM[ADDR] = VALUE` (spaces removed): an integer for
/// r and CMEM (decimal or 0x hex), a float for f, a complex for z (`0.5`,
/// `0.5+0.25i`, `-1i`).
fn parse_assignment(text: &str) -> Result<Assignment, String> {
    let (target, value) = text.split_once('=').ok_or(SET_VAR_USAGE)?;
    let lower = target.to_lowercase();
    if let Some(inner) = lower.strip_prefix("cmem[").and_then(|s| s.strip_suffix(']')) {
        let addr =
            cmem_address(inner).ok_or_else(|| format!("Invalid CMEM address: '{}'", inner))?;
        return Ok(Assignment::Cmem(addr, parse_int(value)?));
    }
    let mut chars = lower.chars();
    let file = chars.next().ok_or(SET_VAR_USAGE)?;
    let index: u8 =
        chars.as_str().parse().ok().filter(|&i| i < 16).ok_or_else(|| {
            format!("Invalid register: '{}' (r, f and z registers are 0-15)", target)
        })?;
    match file {
        'r' => Ok(Assignment::Int(index, parse_int(value)?)),
        'f' => value
            .parse()
            .map(|v| Assignment::Float(index, v))
            .map_err(|_| format!("Invalid float: '{}'", value)),
        'z' => parse_complex(value).map(|z| Assignment::Complex(index, z)),
        'q' => Err("A Q register's state cannot be set; set var writes r, f and z registers \
             and CMEM cells"
            .to_string()),
        'h' => Err("H registers hold measurement results; set var writes r, f and z \
             registers and CMEM cells"
            .to_string()),
        _ => Err(SET_VAR_USAGE.to_string()),
    }
}

/// A decimal integer, or hex after `0x`, with an optional `-`.
fn parse_int(text: &str) -> Result<i64, String> {
    let (negative, digits) = match text.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, text),
    };
    let magnitude = match digits.strip_prefix("0x").or_else(|| digits.strip_prefix("0X")) {
        Some(hex) => i128::from_str_radix(hex, 16),
        None => digits.parse::<i128>(),
    };
    magnitude
        .ok()
        .map(|m| if negative { -m } else { m })
        .and_then(|v| i64::try_from(v).ok())
        .ok_or_else(|| format!("Invalid integer: '{}'", text))
}

/// `RE`, `IMi`, or `RE+IMi` / `RE-IMi` (`j` for `i` too).
fn parse_complex(text: &str) -> Result<C64, String> {
    let invalid = || format!("Invalid complex number: '{}' (e.g. 0.5, 0.5+0.25i, -1i)", text);
    let number = |s: &str| match s {
        "" | "+" => Ok(1.0),
        "-" => Ok(-1.0),
        _ => s.parse::<f64>().map_err(|_| invalid()),
    };
    let Some(body) = text.strip_suffix(['i', 'j', 'I', 'J']) else {
        return text.parse().map(|re| C64::new(re, 0.0)).map_err(|_| invalid());
    };
    // The sign that starts the imaginary part: not the first character,
    // nor an exponent's.
    let bytes = body.as_bytes();
    let split = (1..bytes.len())
        .rev()
        .find(|&p| matches!(bytes[p], b'+' | b'-') && !matches!(bytes[p - 1], b'e' | b'E'));
    match split {
        Some(p) => Ok(C64::new(body[..p].parse().map_err(|_| invalid())?, number(&body[p..])?)),
        None => Ok(C64::new(0.0, number(body)?)),
    }
}

const SET_USAGE: &str = "Usage: set threshold FLOAT | topk N | qreg QN | backend sv|dm | \
                         noise PROFILE|none | noise-method auto|dm|trajectory | seed N|random | \
                         fidelity-threshold FLOAT | max-cycles N | dm-limit GiB | \
                         var REG|CMEM[ADDR] = VALUE";

const TRAP_USAGE: &str = "Usage: trap [quantum|arith|sync|all stop|halt|ignore] \
                          (no arguments: show the trap settings)";

/// `trap` alone shows the trap settings; `trap KIND POLICY` sets them.
fn parse_trap(args: &[&str]) -> Result<Command, String> {
    match args {
        [] => Ok(Command::Info(InfoSubcommand::Traps)),
        [kind, policy] => {
            let traps = match kind.to_ascii_lowercase().as_str() {
                "quantum" | "quantumerror" | "qerr" | "q" => vec![MaskableTrap::QuantumError],
                "arith" | "arithmetic" | "a" => vec![MaskableTrap::Arithmetic],
                "sync" | "syncfailure" => vec![MaskableTrap::SyncFailure],
                "all" | "*" => MaskableTrap::ALL.to_vec(),
                _ => return Err(format!("Unknown trap '{}'. {}", kind, TRAP_USAGE)),
            };
            let policy = TrapPolicy::parse(policy)
                .ok_or_else(|| format!("Unknown trap policy '{}'. {}", policy, TRAP_USAGE))?;
            Ok(Command::Trap(traps, policy))
        }
        _ => Err(TRAP_USAGE.to_string()),
    }
}

fn parse_focus(args: &[&str]) -> Result<Command, String> {
    if args.is_empty() {
        return Err("Usage: focus code|state|quantum|output".to_string());
    }
    let pane = args[0].to_lowercase();
    match pane.as_str() {
        "code" => Ok(Command::Focus(FocusTarget::Code)),
        "state" => Ok(Command::Focus(FocusTarget::State)),
        "quantum" => Ok(Command::Focus(FocusTarget::Quantum)),
        "output" => Ok(Command::Focus(FocusTarget::Output)),
        _ => Err(format!("Unknown pane: '{}'. Available: code, state, quantum, output", pane)),
    }
}

fn parse_load(args: &[&str]) -> Result<Command, String> {
    if args.is_empty() {
        return Err("Usage: load FILE".to_string());
    }
    Ok(Command::Load(args.join(" ")))
}

// ---------------------------------------------------------------------------
// Address parsing helpers
// ---------------------------------------------------------------------------

/// Parse a numeric address (decimal or 0xHEX). Returns None if not a number.
/// A CMEM address, below the size of CMEM; a larger one used to wrap
/// around to its low 16 bits.
/// `ADDR`, `LABEL` or `line N`, for `command`'s usage message.
fn parse_location(args: &[&str], command: &str) -> Result<Location, String> {
    let usage = || format!("Usage: {} ADDR|LABEL|line N", command);
    match args {
        [word, n] if word.eq_ignore_ascii_case("line") => match n.parse::<usize>() {
            Ok(0) => Err("Line numbers start at 1".to_string()),
            Ok(line) => Ok(Location::Line(line)),
            Err(_) => Err(format!("Invalid line number: '{}'", n)),
        },
        [target] => Ok(match parse_address(target) {
            Some(addr) => Location::Addr(addr),
            None => Location::Label(target.to_string()),
        }),
        _ => Err(usage()),
    }
}

fn cmem_address(s: &str) -> Option<u32> {
    parse_address(s).filter(|&a| a < cqam_core::constants::CMEM_SIZE).map(|a| a as u32)
}

fn parse_address(s: &str) -> Option<usize> {
    let s = s.trim();
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        usize::from_str_radix(hex, 16).ok()
    } else {
        s.parse::<usize>().ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_empty() {
        assert!(matches!(parse_command("").unwrap(), Command::Empty));
        assert!(matches!(parse_command("  ").unwrap(), Command::Empty));
    }

    #[test]
    fn test_step_default() {
        assert!(matches!(parse_command("step").unwrap(), Command::Step(1)));
        assert!(matches!(parse_command("s").unwrap(), Command::Step(1)));
    }

    #[test]
    fn test_step_n() {
        assert!(matches!(parse_command("step 5").unwrap(), Command::Step(5)));
        assert!(matches!(parse_command("s 10").unwrap(), Command::Step(10)));
    }

    #[test]
    fn test_step_invalid() {
        assert!(parse_command("step abc").is_err());
        assert!(parse_command("step 0").is_err());
    }

    #[test]
    fn test_next() {
        assert!(matches!(parse_command("next").unwrap(), Command::Next));
        assert!(matches!(parse_command("n").unwrap(), Command::Next));
    }

    #[test]
    fn test_continue() {
        assert!(matches!(parse_command("continue").unwrap(), Command::Continue));
        assert!(matches!(parse_command("c").unwrap(), Command::Continue));
    }

    #[test]
    fn test_run() {
        assert!(matches!(parse_command("run").unwrap(), Command::Run));
    }

    #[test]
    fn test_run_to_addr() {
        match parse_command("run to 0x0064").unwrap() {
            Command::RunTo(Location::Addr(addr)) => assert_eq!(addr, 0x0064),
            other => panic!("Expected RunTo(Addr), got {:?}", other),
        }
    }

    #[test]
    fn test_run_to_label() {
        match parse_command("run to loop").unwrap() {
            Command::RunTo(Location::Label(name)) => assert_eq!(name, "loop"),
            other => panic!("Expected RunTo(Label), got {:?}", other),
        }
    }

    #[test]
    fn set_var_values() {
        let assignment = |s: &str| match parse_command(s) {
            Ok(Command::SetVar(a)) => a,
            other => panic!("{}: {:?}", s, other),
        };
        assert_eq!(assignment("set var r3 = 5"), Assignment::Int(3, 5));
        assert_eq!(assignment("set var R15=-0x10"), Assignment::Int(15, -16));
        assert_eq!(assignment("set var f1 = 2.5e-3"), Assignment::Float(1, 2.5e-3));
        assert_eq!(assignment("set var cmem[0x64] = 7"), Assignment::Cmem(100, 7));
        for (text, re, im) in [
            ("0.5", 0.5, 0.0),
            ("0.5+0.25i", 0.5, 0.25),
            ("0.5 - 0.25j", 0.5, -0.25),
            ("-1i", 0.0, -1.0),
            ("i", 0.0, 1.0),
            ("1e-3-2e-3i", 1e-3, -2e-3),
            ("-2-i", -2.0, -1.0),
        ] {
            let parsed = assignment(&format!("set var z0 = {}", text));
            assert_eq!(parsed, Assignment::Complex(0, C64::new(re, im)), "{}", text);
        }
        for bad in [
            "set var r3",
            "set var r16 = 1",
            "set var r1 = 1.5",
            "set var f1 = x",
            "set var z1 = 1+",
            "set var q0 = 1",
            "set var h0 = 1",
            "set var cmem[-1] = 1",
        ] {
            assert!(parse_command(bad).is_err(), "{}", bad);
        }
    }

    #[test]
    fn tbreak_takes_what_break_takes() {
        let parsed = |s: &str| format!("{:?}", parse_command(s));
        for args in ["loop", "0x10", "line 12", "class quantum", "loop if R0 == 1"] {
            let break_ = parse_command(&format!("break {}", args)).unwrap();
            let tbreak = format!("{:?}", Ok::<_, String>(Command::TBreak(Box::new(break_))));
            assert_eq!(parsed(&format!("tbreak {}", args)), tbreak, "{}", args);
            assert_eq!(parsed(&format!("tb {}", args)), tbreak, "{}", args);
        }
        assert!(parse_command("tbreak").is_err());
    }

    #[test]
    fn gdb_names() {
        let parsed = |s: &str| format!("{:?}", parse_command(s).unwrap());
        for (gdb, ours) in [
            ("si", "step"),
            ("stepi 3", "step 3"),
            ("ni", "next"),
            ("nexti", "next"),
            ("r", "run"),
            ("l", "list"),
            ("d 2", "delete 2"),
            ("bt", "info stack"),
            ("backtrace", "info stack"),
            ("where", "info stack"),
            ("until loop", "run to loop"),
            ("u 0x10", "run to 0x10"),
            ("advance line 12", "run to line 12"),
        ] {
            assert_eq!(parsed(gdb), parsed(ours), "{}", gdb);
        }
        assert!(parse_command("until").is_err(), "until needs a place");
    }

    #[test]
    fn test_finish() {
        assert!(matches!(parse_command("finish").unwrap(), Command::Finish));
        assert!(matches!(parse_command("fin").unwrap(), Command::Finish));
    }

    #[test]
    fn test_break_addr() {
        match parse_command("break 0x0010").unwrap() {
            Command::BreakAddr(addr, None) => assert_eq!(addr, 0x0010),
            other => panic!("Expected BreakAddr, got {:?}", other),
        }
    }

    #[test]
    fn test_break_label() {
        match parse_command("break main").unwrap() {
            Command::BreakLabel(name, None) => assert_eq!(name, "main"),
            other => panic!("Expected BreakLabel, got {:?}", other),
        }
    }

    #[test]
    fn test_break_class() {
        match parse_command("break class quantum").unwrap() {
            Command::BreakClass(class) => assert_eq!(class, "quantum"),
            other => panic!("Expected BreakClass, got {:?}", other),
        }
    }

    #[test]
    fn test_break_conditional() {
        match parse_command("break 0x0015 if R3 == 42").unwrap() {
            Command::BreakAddr(addr, Some(cond)) => {
                assert_eq!(addr, 0x0015);
                assert_eq!(cond, "R3 == 42");
            }
            other => panic!("Expected conditional BreakAddr, got {:?}", other),
        }
    }

    #[test]
    fn test_break_line() {
        assert!(matches!(parse_command("break line 12").unwrap(), Command::BreakLine(12, None)));
        assert!(matches!(parse_command("b LINE 7").unwrap(), Command::BreakLine(7, None)));
    }

    #[test]
    fn test_break_line_conditional() {
        match parse_command("break line 12 if R3 == 42").unwrap() {
            Command::BreakLine(12, Some(cond)) => assert_eq!(cond, "R3 == 42"),
            other => panic!("Expected conditional BreakLine, got {:?}", other),
        }
    }

    #[test]
    fn test_break_line_invalid() {
        assert!(parse_command("break line abc").is_err());
        assert!(parse_command("break line 0").is_err());
        assert!(parse_command("break line 3 4").is_err());
        assert!(parse_command("break line 3 if").is_err());
    }

    #[test]
    fn test_break_label_named_line() {
        match parse_command("break line").unwrap() {
            Command::BreakLabel(name, None) => assert_eq!(name, "line"),
            other => panic!("Expected BreakLabel, got {:?}", other),
        }
        match parse_command("break line if R0 == 1").unwrap() {
            Command::BreakLabel(name, Some(_)) => assert_eq!(name, "line"),
            other => panic!("Expected conditional BreakLabel, got {:?}", other),
        }
    }

    #[test]
    fn test_break_alias() {
        assert!(matches!(parse_command("b 0x10").unwrap(), Command::BreakAddr(0x10, None)));
    }

    #[test]
    fn test_delete() {
        assert!(matches!(parse_command("delete 3").unwrap(), Command::Delete(DeleteTarget::Id(3))));
        assert!(matches!(parse_command("delete all").unwrap(), Command::Delete(DeleteTarget::All)));
        assert!(matches!(parse_command("del 1").unwrap(), Command::Delete(DeleteTarget::Id(1))));
    }

    #[test]
    fn test_enable_disable() {
        assert!(matches!(parse_command("enable 2").unwrap(), Command::Enable(2)));
        assert!(matches!(parse_command("disable 3").unwrap(), Command::Disable(3)));
    }

    #[test]
    fn test_watch() {
        match parse_command("watch R3").unwrap() {
            Command::Watch(reg) => assert_eq!(reg, "R3"),
            other => panic!("Expected Watch, got {:?}", other),
        }
    }

    #[test]
    fn test_unwatch() {
        match parse_command("unwatch F0").unwrap() {
            Command::Unwatch(UnwatchTarget::Register(reg)) => assert_eq!(reg, "F0"),
            other => panic!("Expected Unwatch(Register), got {:?}", other),
        }
        assert!(matches!(
            parse_command("unwatch all").unwrap(),
            Command::Unwatch(UnwatchTarget::All)
        ));
    }

    #[test]
    fn test_print_register() {
        match parse_command("print R3").unwrap() {
            Command::Print(PrintTarget::Register(reg)) => assert_eq!(reg, "R3"),
            other => panic!("Expected Print(Register), got {:?}", other),
        }
        match parse_command("p F0").unwrap() {
            Command::Print(PrintTarget::Register(reg)) => assert_eq!(reg, "F0"),
            other => panic!("Expected Print(Register), got {:?}", other),
        }
    }

    #[test]
    fn test_print_cmem() {
        match parse_command("print CMEM[0x10]").unwrap() {
            Command::Print(PrintTarget::CmemAddr(addr)) => assert_eq!(addr, 0x10),
            other => panic!("Expected Print(CmemAddr), got {:?}", other),
        }
    }

    #[test]
    fn test_print_cmem_range() {
        match parse_command("print CMEM[0..10]").unwrap() {
            Command::Print(PrintTarget::CmemRange(lo, hi)) => {
                assert_eq!(lo, 0);
                assert_eq!(hi, 10);
            }
            other => panic!("Expected Print(CmemRange), got {:?}", other),
        }
    }

    #[test]
    fn test_info_subcommands() {
        assert!(matches!(
            parse_command("info breakpoints").unwrap(),
            Command::Info(InfoSubcommand::Breakpoints)
        ));
        assert!(matches!(
            parse_command("info watchpoints").unwrap(),
            Command::Info(InfoSubcommand::Watchpoints)
        ));
        assert!(matches!(parse_command("info psw").unwrap(), Command::Info(InfoSubcommand::Psw)));
        assert!(matches!(
            parse_command("info resources").unwrap(),
            Command::Info(InfoSubcommand::Resources)
        ));
        assert!(matches!(
            parse_command("info stack").unwrap(),
            Command::Info(InfoSubcommand::Stack)
        ));
        assert!(matches!(
            parse_command("info labels").unwrap(),
            Command::Info(InfoSubcommand::Labels)
        ));
        assert!(matches!(
            parse_command("info program").unwrap(),
            Command::Info(InfoSubcommand::Program)
        ));
        // `info s`, `st` and `sta` stay `info stack`, as in gdb.
        for short in ["s", "st", "sta"] {
            let cmd = parse_command(&format!("info {}", short)).unwrap();
            assert!(matches!(cmd, Command::Info(InfoSubcommand::Stack)), "info {}", short);
        }
        for status in ["stat", "status"] {
            let cmd = parse_command(&format!("info {}", status)).unwrap();
            assert!(matches!(cmd, Command::Info(InfoSubcommand::Status)), "info {}", status);
        }
    }

    #[test]
    fn test_info_registers_with_file() {
        match parse_command("info registers R").unwrap() {
            Command::Info(InfoSubcommand::Registers(Some(file))) => assert_eq!(file, "R"),
            other => panic!("Expected Info(Registers(Some)), got {:?}", other),
        }
    }

    #[test]
    fn test_info_quantum_detail() {
        match parse_command("info quantum Q0").unwrap() {
            Command::Info(InfoSubcommand::Quantum(Some(0))) => {}
            other => panic!("Expected Info(Quantum(Some(0))), got {:?}", other),
        }
    }

    #[test]
    fn test_info_prefix_matching() {
        assert!(matches!(
            parse_command("info br").unwrap(),
            Command::Info(InfoSubcommand::Breakpoints)
        ));
        assert!(matches!(
            parse_command("info w").unwrap(),
            Command::Info(InfoSubcommand::Watchpoints)
        ));
    }

    #[test]
    fn test_set_threshold() {
        match parse_command("set threshold 0.05").unwrap() {
            Command::SetThreshold(v) => assert!((v - 0.05).abs() < 1e-10),
            other => panic!("Expected SetThreshold, got {:?}", other),
        }
    }

    #[test]
    fn test_set_topk() {
        assert!(matches!(parse_command("set topk 8").unwrap(), Command::SetTopK(8)));
    }

    #[test]
    fn test_set_qreg() {
        assert!(matches!(parse_command("set qreg Q2").unwrap(), Command::SetQReg(2)));
    }

    #[test]
    fn test_focus() {
        assert!(matches!(parse_command("focus code").unwrap(), Command::Focus(FocusTarget::Code)));
        assert!(matches!(
            parse_command("focus output").unwrap(),
            Command::Focus(FocusTarget::Output)
        ));
    }

    #[test]
    fn test_load() {
        match parse_command("load /path/to/file.cqam").unwrap() {
            Command::Load(path) => assert_eq!(path, "/path/to/file.cqam"),
            other => panic!("Expected Load, got {:?}", other),
        }
    }

    #[test]
    fn test_restart() {
        assert!(matches!(parse_command("restart").unwrap(), Command::Restart));
    }

    #[test]
    fn test_quit() {
        assert!(matches!(parse_command("quit").unwrap(), Command::Quit));
        assert!(matches!(parse_command("q").unwrap(), Command::Quit));
        assert!(matches!(parse_command("exit").unwrap(), Command::Quit));
    }

    #[test]
    fn test_help() {
        assert!(matches!(parse_command("help").unwrap(), Command::Help(None)));
        match parse_command("help step").unwrap() {
            Command::Help(Some(topic)) => assert_eq!(topic, "step"),
            other => panic!("Expected Help(Some), got {:?}", other),
        }
    }

    #[test]
    fn test_case_insensitive() {
        assert!(matches!(parse_command("STEP").unwrap(), Command::Step(1)));
        assert!(matches!(parse_command("Continue").unwrap(), Command::Continue));
        assert!(matches!(parse_command("QUIT").unwrap(), Command::Quit));
    }

    #[test]
    fn test_prefix_matching() {
        assert!(matches!(parse_command("ste").unwrap(), Command::Step(1)));
        assert!(matches!(parse_command("cont").unwrap(), Command::Continue));
        assert!(matches!(parse_command("fini").unwrap(), Command::Finish));
    }

    #[test]
    fn test_ambiguous_prefix() {
        // "dis" could be "disable" only (not ambiguous now since we removed duplicates)
        // But "en" matches "enable" uniquely
        assert!(parse_command("en 1").is_ok());
    }

    #[test]
    fn test_unknown_command() {
        assert!(parse_command("foobar").is_err());
    }

    #[test]
    fn test_missing_args() {
        assert!(parse_command("break").is_err());
        assert!(parse_command("delete").is_err());
        assert!(parse_command("enable").is_err());
        assert!(parse_command("disable").is_err());
        assert!(parse_command("watch").is_err());
        assert!(parse_command("unwatch").is_err());
        assert!(parse_command("print").is_err());
        assert!(parse_command("info").is_err());
        assert!(parse_command("set").is_err());
        assert!(parse_command("focus").is_err());
        assert!(parse_command("load").is_err());
    }

    #[test]
    fn test_leading_colon() {
        assert!(matches!(parse_command(":step").unwrap(), Command::Step(1)));
        assert!(matches!(parse_command(": c").unwrap(), Command::Continue));
    }

    #[test]
    fn test_info_b_is_breakpoints() {
        assert!(matches!(
            parse_command("info b").unwrap(),
            Command::Info(InfoSubcommand::Breakpoints)
        ));
        assert!(matches!(
            parse_command("info backend").unwrap(),
            Command::Info(InfoSubcommand::Backend)
        ));
        assert!(matches!(
            parse_command("info noise").unwrap(),
            Command::Info(InfoSubcommand::Backend)
        ));
    }

    #[test]
    fn test_set_backend() {
        assert!(matches!(parse_command("set backend dm").unwrap(), Command::SetBackend(true)));
        assert!(matches!(
            parse_command("set backend density-matrix").unwrap(),
            Command::SetBackend(true)
        ));
        assert!(matches!(parse_command("set backend SV").unwrap(), Command::SetBackend(false)));
        assert!(parse_command("set backend").is_err());
        assert!(parse_command("set backend gpu").is_err());
    }

    #[test]
    fn test_set_noise() {
        match parse_command("set noise trapped-ion").unwrap() {
            Command::SetNoise(Some(p)) => assert_eq!(p, "trapped-ion"),
            other => panic!("Expected SetNoise, got {:?}", other),
        }
        match parse_command("set noise my device.toml").unwrap() {
            Command::SetNoise(Some(p)) => assert_eq!(p, "my device.toml"),
            other => panic!("Expected SetNoise, got {:?}", other),
        }
        assert!(matches!(parse_command("set noise none").unwrap(), Command::SetNoise(None)));
        assert!(parse_command("set noise").is_err());
    }

    #[test]
    fn test_set_noise_method_and_seed() {
        assert!(matches!(
            parse_command("set noise-method traj").unwrap(),
            Command::SetNoiseMethod(Some(NoiseMethod::Trajectory))
        ));
        assert!(matches!(
            parse_command("set noise-method auto").unwrap(),
            Command::SetNoiseMethod(None)
        ));
        assert!(parse_command("set noise-method exact").is_err());
        assert!(matches!(parse_command("set seed 42").unwrap(), Command::SetSeed(Some(42))));
        assert!(matches!(parse_command("set seed random").unwrap(), Command::SetSeed(None)));
        assert!(parse_command("set seed -1").is_err());
    }
}
