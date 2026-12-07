//! CLI entry point for the CQAM assembler/disassembler.
//!
//! Usage (`cqam-as --help` lists the options):
//!   cqam-as --assemble input.cqam [-o output.cqb] [--debug] [--strip]
//!   cqam-as --disassemble input.cqb [-o output.cqam]
//!
//! Disassembly goes to stdout unless `-o` names a file: written next to
//! the binary, `input.cqam` would usually be the source it came from.

use std::path::{Path, PathBuf};
use std::process;

use clap::{ArgGroup, Parser};
use cqam_as::assembler::{self, AssemblyOptions};
use cqam_as::binary;
use cqam_as::disassembler;
use cqam_core::error::CqamError;

/// Assemble CQAM text to a .cqb binary, or disassemble one.
#[derive(Parser)]
#[command(version, about)]
#[command(group(ArgGroup::new("mode").required(true).args(["assemble", "disassemble"])))]
struct Cli {
    /// Assemble a .cqam source to a .cqb binary (default output: <input>.cqb)
    #[arg(long)]
    assemble: bool,

    /// Disassemble a .cqb binary to .cqam text (default output: stdout)
    #[arg(long)]
    disassemble: bool,

    /// The program to assemble or disassemble
    input: PathBuf,

    /// Write the output here
    #[arg(short = 'o', long = "output", value_name = "PATH")]
    output: Option<PathBuf>,

    /// Include the debug symbol table (label names) in the .cqb
    #[arg(long, conflicts_with = "disassemble")]
    debug: bool,

    /// Remove label pseudo-instructions from the binary
    #[arg(long, conflicts_with = "disassemble")]
    strip: bool,
}

/// The default assembler output: `input.cqam` -> `input.cqb`, in the same
/// directory.
fn default_binary_path(input: &Path) -> PathBuf {
    let stem = input.file_stem().unwrap_or_default();
    let parent = input.parent().unwrap_or(Path::new("."));
    parent.join(format!("{}.cqb", stem.to_string_lossy()))
}

fn main() {
    // A reader that closes the pipe (`cqam-as --disassemble ... | head`) ends the process,
    // as it does cat's, instead of the next write failing or panicking.
    #[cfg(unix)]
    // SAFETY: restores SIGPIPE's default action; no other thread runs yet.
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_DFL);
    }
    let cli = Cli::parse();
    let result = if cli.assemble {
        let output = cli.output.unwrap_or_else(|| default_binary_path(&cli.input));
        run_assemble(&cli.input, &output, cli.debug, cli.strip)
    } else {
        run_disassemble(&cli.input, cli.output.as_deref())
    };

    if let Err(e) = result {
        eprintln!("Error: {}", e);
        process::exit(1);
    }
}

/// Run the assembler pipeline: read .cqam -> parse -> assemble -> write .cqb.
fn run_assemble(
    input: &Path,
    output: &Path,
    include_debug: bool,
    strip_labels: bool,
) -> Result<(), CqamError> {
    let source = std::fs::read_to_string(input)?;
    let options = AssemblyOptions { strip_labels };
    let parsed = cqam_core::parser::parse_program(&source)?;
    for warning in &parsed.warnings {
        eprintln!("warning: {}: {}", input.display(), warning);
    }
    let result = assembler::assemble_parsed(parsed, &options)?;

    if strip_labels {
        eprintln!(
            "Assembled {} instructions ({} labels stripped, entry at word {})",
            result.code.len(),
            result.debug_symbols.len(),
            result.entry_point,
        );
    } else {
        eprintln!(
            "Assembled {} instructions ({} labels, entry at word {})",
            result.code.len(),
            result.debug_symbols.len(),
            result.entry_point,
        );
    }

    // Built in memory, so the size reported is the file's.
    let mut bytes = Vec::new();
    binary::write_cqb(&mut bytes, &result, include_debug)?;
    std::fs::write(output, &bytes)?;

    eprintln!("Wrote {} bytes to {}", bytes.len(), output.display());

    Ok(())
}

/// Run the disassembler pipeline: read .cqb -> decode -> .cqam text, to
/// `output` or else stdout.
fn run_disassemble(input: &Path, output: Option<&Path>) -> Result<(), CqamError> {
    let image = binary::read_cqb_file(input)?;

    eprintln!(
        "Loaded {} instruction words (entry at word {})",
        image.code.len(),
        image.entry_point,
    );

    let text = disassembler::disassemble_image(&image)?;

    match output {
        Some(path) => {
            std::fs::write(path, text.as_bytes())?;
            eprintln!("Wrote disassembly to {}", path.display());
        }
        None => std::io::Write::write_all(&mut std::io::stdout().lock(), text.as_bytes())?,
    }

    Ok(())
}
