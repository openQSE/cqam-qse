//! CLI tool: converts a `.cqam` source file to OpenQASM 3.0.

use std::fs;
use std::path::PathBuf;
use std::process;

use clap::Parser;
use cqam_codegen::qasm::{EmitConfig, EmitMode, Unsupported, emit_qasm};
use cqam_core::instruction::InstrClass;
use cqam_core::opcode::{OPCODES, decode};
use cqam_core::parser::parse_program;

/// Convert a CQAM program to OpenQASM 3.0.
#[derive(Parser)]
#[command(version, about)]
struct Cli {
    /// The .cqam program to convert
    #[arg(required_unless_present = "doc")]
    input: Option<PathBuf>,

    /// Write the QASM here instead of stdout
    #[arg(short = 'o', long = "out", value_name = "FILE")]
    out: Option<PathBuf>,

    /// Emit the body only: no header, declarations or gate stubs
    #[arg(long)]
    fragment: bool,

    /// Expand kernel templates (the default for a standalone program)
    #[arg(long, conflicts_with = "no_expand")]
    expand: bool,

    /// Emit kernel stubs instead of expanding templates (the default with
    /// --fragment)
    #[arg(long)]
    no_expand: bool,

    /// Refuse a program with an instruction the QASM does not implement,
    /// instead of warning about it and writing it as a comment
    #[arg(long)]
    strict: bool,

    /// Print the instruction mnemonics by class, and exit
    #[arg(long, conflicts_with_all = ["input", "out", "fragment", "expand", "no_expand", "strict"])]
    doc: bool,
}

/// The instruction set, one line per class, from the opcode table.
fn instruction_reference() -> String {
    let mut text = String::from("CQAM instructions, by class:\n\n");
    for class in InstrClass::ALL {
        let mnemonics: Vec<String> = OPCODES
            .iter()
            .filter(|&&(code, _)| {
                decode(u32::from(code) << 24).is_ok_and(|instr| instr.class() == class)
            })
            .map(|&(_, mnemonic)| mnemonic.to_lowercase())
            .collect();
        text.push_str(&format!("  {:<11} {}\n", class.name(), mnemonics.join(" ")));
    }
    text
}

/// Report the instructions the QASM does not carry out: one line per
/// reason, with the source lines it applies to, then a count. With
/// `strict` they are errors, and the program exits with status 1.
fn report_unsupported(
    unsupported: &[Unsupported],
    source_lines: &[usize],
    input: &std::path::Path,
    strict: bool,
) {
    if unsupported.is_empty() {
        return;
    }
    let mut by_reason: Vec<(&str, Vec<String>)> = Vec::new();
    for gap in unsupported {
        let line = source_lines.get(gap.index).map_or("?".to_string(), usize::to_string);
        match by_reason.iter_mut().find(|(reason, _)| *reason == gap.reason) {
            Some((_, lines)) => lines.push(line),
            None => by_reason.push((&gap.reason, vec![line])),
        }
    }
    let level = if strict { "error" } else { "warning" };
    for (reason, lines) in &by_reason {
        let at = if lines.len() == 1 { "line" } else { "lines" };
        eprintln!("{}: {}: {} ({} {})", level, input.display(), reason, at, lines.join(", "));
    }
    if strict {
        eprintln!(
            "error: {} instruction(s) have no QASM equivalent; no output written",
            unsupported.len()
        );
        process::exit(1);
    }
    eprintln!(
        "warning: {} instruction(s) have no QASM equivalent and are written as comments; \
         the QASM does not do what the program does (--strict refuses them)",
        unsupported.len()
    );
}

fn main() {
    let cli = Cli::parse();
    if cli.doc {
        print!("{}", instruction_reference());
        return;
    }
    let input_path = cli.input.expect("clap requires an input without --doc");

    let input = match fs::read_to_string(&input_path) {
        Ok(content) => content,
        Err(e) => {
            eprintln!("error: {}: {}", input_path.display(), e);
            process::exit(1);
        }
    };

    let parsed = match parse_program(&input) {
        Ok(p) => {
            for warning in &p.warnings {
                eprintln!("warning: {}: {}", input_path.display(), warning);
            }
            p
        }
        Err(e) => {
            eprintln!("error: {}: {}", input_path.display(), e);
            process::exit(1);
        }
    };

    let mode = if cli.fragment { EmitMode::Fragment } else { EmitMode::Standalone };

    // Template expansion defaults:
    //   Standalone -> true (expand by default)
    //   Fragment   -> false (no expansion by default)
    // --expand / --no-expand override the default
    let expand_templates = cli.expand || (!cli.no_expand && !cli.fragment);

    let config =
        EmitConfig { mode, expand_templates, template_dir: "kernels/qasm_templates".to_string() };

    let emitted = emit_qasm(&parsed.instructions, &config);
    report_unsupported(&emitted.unsupported, &parsed.source_lines, &input_path, cli.strict);
    let output = emitted.qasm;

    if let Some(out_path) = cli.out {
        if let Err(e) = fs::write(&out_path, output) {
            eprintln!("error: {}: {}", out_path.display(), e);
            process::exit(1);
        }
    } else {
        println!("{}", output);
    }
}
