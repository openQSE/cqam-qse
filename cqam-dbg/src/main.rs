//! `cqam-dbg` -- TUI debugger for CQAM programs.
//!
//! Provides an interactive terminal UI for stepping through CQAM programs,
//! inspecting registers, quantum state, and setting breakpoints/watchpoints.

use std::io;
use std::path::PathBuf;

use crossterm::event::{DisableMouseCapture, EnableMouseCapture};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;

use cqam_as::loader::load_program;
use cqam_dbg::app::AppState;
use cqam_dbg::engine::DebuggerEngine;
use cqam_dbg::simconfig::SimConfig;
use cqam_sim::noise::{BUILTIN_PROFILES, NoiseMethod};

const VERSION: &str = env!("CARGO_PKG_VERSION");

fn print_help() {
    eprintln!("cqam-dbg {}", VERSION);
    eprintln!("Interactive TUI debugger for CQAM programs.\n");
    eprintln!("Usage: cqam-dbg <file.cqam|file.cqb> [OPTIONS]\n");
    eprintln!("Options:");
    eprintln!("  --config <path>       TOML simulator config file");
    eprintln!("  --qubits <n>          Default qubits per quantum register (1-16)");
    eprintln!("  --max-cycles <n>      Maximum instruction cycles");
    eprintln!("  --density-matrix      Represent quantum registers as density matrices");
    eprintln!(
        "  --noise <model|path>  Noise profile ({}) or .toml file",
        BUILTIN_PROFILES.join(", ")
    );
    eprintln!("  --noise-method <m>    Noise method: density-matrix, trajectory (auto if omitted)");
    eprintln!("  --seed <n>            RNG seed for measurements and noise (random if omitted)");
    eprintln!("  --max-dm-gib <n>      Largest density matrix in GiB (default 8, 0 = unlimited)");
    eprintln!("  --version             Show version");
    eprintln!("  --help                Show this help message");
    eprintln!();
    eprintln!("Settings and defaults are cqam-run's, and --config reads the same file.");
    eprintln!("Backend settings can also be changed in the debugger: 'set backend',");
    eprintln!("'set noise', 'set noise-method', 'set seed'; 'info backend' shows them.");
    eprintln!("Unhandled traps pause where cqam-run halts; see 'help trap'.");
}

struct CliArgs {
    input: String,
    config_path: Option<String>,
    qubits: Option<u8>,
    max_cycles: Option<usize>,
    density_matrix: bool,
    noise: Option<String>,
    noise_method: Option<String>,
    seed: Option<u64>,
    max_dm_gib: Option<f64>,
}

fn parse_args() -> Result<CliArgs, String> {
    let args: Vec<String> = std::env::args().collect();

    if args.len() < 2 || args.contains(&"--help".to_string()) {
        print_help();
        std::process::exit(0);
    }

    if args.contains(&"--version".to_string()) {
        eprintln!("cqam-dbg {}", VERSION);
        std::process::exit(0);
    }

    let mut input: Option<String> = None;
    let mut config_path: Option<String> = None;
    let mut qubits: Option<u8> = None;
    let mut max_cycles: Option<usize> = None;
    let mut density_matrix = false;
    let mut noise: Option<String> = None;
    let mut noise_method: Option<String> = None;
    let mut seed: Option<u64> = None;
    let mut max_dm_gib: Option<f64> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--config" => {
                i += 1;
                config_path = Some(args.get(i).ok_or("--config requires a path")?.clone());
            }
            "--qubits" => {
                i += 1;
                let n: u8 = args
                    .get(i)
                    .ok_or("--qubits requires a number")?
                    .parse()
                    .map_err(|_| "--qubits must be a number 1-16")?;
                if n == 0 || n > 16 {
                    return Err("--qubits must be 1-16".to_string());
                }
                qubits = Some(n);
            }
            "--max-cycles" => {
                i += 1;
                let n: usize = args
                    .get(i)
                    .ok_or("--max-cycles requires a number")?
                    .parse()
                    .map_err(|_| "--max-cycles must be a positive integer")?;
                max_cycles = Some(n);
            }
            "--density-matrix" => density_matrix = true,
            "--noise" => {
                i += 1;
                noise =
                    Some(args.get(i).ok_or("--noise requires a model name or .toml path")?.clone());
            }
            "--noise-method" => {
                i += 1;
                let m = args
                    .get(i)
                    .ok_or("--noise-method requires 'density-matrix' or 'trajectory'")?;
                if m != "auto" && NoiseMethod::parse(m).is_none() {
                    return Err(format!(
                        "--noise-method must be auto, density-matrix, or trajectory (got '{}')",
                        m
                    ));
                }
                noise_method = Some(m.clone());
            }
            "--seed" => {
                i += 1;
                let n: u64 = args
                    .get(i)
                    .ok_or("--seed requires a number")?
                    .parse()
                    .map_err(|_| "--seed must be a non-negative integer")?;
                seed = Some(n);
            }
            "--max-dm-gib" => {
                i += 1;
                let usage = "--max-dm-gib must be a number of GiB (0 = unlimited)";
                let gib: f64 = args
                    .get(i)
                    .ok_or("--max-dm-gib requires a size in GiB")?
                    .parse()
                    .map_err(|_| usage)?;
                if !gib.is_finite() || gib < 0.0 {
                    return Err(usage.to_string());
                }
                max_dm_gib = Some(gib);
            }
            arg if arg.starts_with('-') => {
                return Err(format!("Unknown option: {}", arg));
            }
            _ => {
                if input.is_some() {
                    return Err(format!("Unexpected argument: {}", args[i]));
                }
                input = Some(args[i].clone());
            }
        }
        i += 1;
    }

    let input =
        input.ok_or("Missing input file. Usage: cqam-dbg <file.cqam|file.cqb> [OPTIONS]")?;

    Ok(CliArgs {
        input,
        config_path,
        qubits,
        max_cycles,
        density_matrix,
        noise,
        noise_method,
        seed,
        max_dm_gib,
    })
}

/// Set up the terminal for TUI mode: raw mode + alternate screen.
fn setup_terminal() -> io::Result<Terminal<CrosstermBackend<io::Stdout>>> {
    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen, EnableMouseCapture)?;
    let backend = CrosstermBackend::new(stdout);
    Terminal::new(backend)
}

/// Restore the terminal before a panic message is printed, so a crash does
/// not leave the shell in raw mode on the alternate screen.
fn install_panic_hook() {
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let _ = disable_raw_mode();
        let _ = execute!(io::stdout(), LeaveAlternateScreen, DisableMouseCapture);
        default_hook(info);
    }));
}

/// Restore the terminal to its original state.
fn restore_terminal(terminal: &mut Terminal<CrosstermBackend<io::Stdout>>) -> io::Result<()> {
    disable_raw_mode()?;
    execute!(terminal.backend_mut(), LeaveAlternateScreen, DisableMouseCapture)?;
    terminal.show_cursor()?;
    Ok(())
}

fn main() {
    let cli = match parse_args() {
        Ok(a) => a,
        Err(msg) => {
            eprintln!("Error: {}", msg);
            std::process::exit(1);
        }
    };

    // Load config.
    let mut config = if let Some(ref path) = cli.config_path {
        match SimConfig::load(path) {
            Ok(cfg) => cfg,
            Err(e) => {
                eprintln!("Error: Could not load config '{}': {}", path, e);
                std::process::exit(1);
            }
        }
    } else {
        SimConfig::default()
    };

    // CLI overrides.
    if let Some(n) = cli.qubits {
        config.default_qubits = Some(n);
    }
    if let Some(n) = cli.max_cycles {
        config.max_cycles = Some(n);
    }
    if cli.density_matrix {
        config.force_density_matrix = true;
    }
    if let Some(noise) = cli.noise {
        config.noise_model = Some(noise);
    }
    if let Some(method) = cli.noise_method {
        config.noise_method = Some(method);
    }
    if let Some(seed) = cli.seed {
        config.rng_seed = Some(seed);
    }
    if let Some(gib) = cli.max_dm_gib {
        config.max_density_matrix_gib = Some(gib);
    }
    if config.noise_method.is_some() && config.noise_profile().is_none() {
        eprintln!("warning: --noise-method has no effect without --noise <model>");
    }

    // Load the program.
    let parsed = match load_program(&cli.input) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("Error: {}", e);
            std::process::exit(1);
        }
    };

    let num_instructions = parsed.instructions.len();
    let warnings = parsed.warnings.clone();

    // Create the debugger engine with pragmas, data/shared sections, and lines.
    let engine = match DebuggerEngine::from_parsed(parsed, PathBuf::from(&cli.input), config) {
        Ok(engine) => engine,
        Err(e) => {
            eprintln!("Error: {}", e);
            std::process::exit(1);
        }
    };

    let mut app = AppState::new(engine);

    // Add a welcome message to the output buffer.
    app.add_diagnostic(format!(
        "cqam-dbg {} -- loaded {} instructions from '{}'",
        VERSION, num_instructions, cli.input,
    ));
    app.report_parse_warnings(&warnings);
    app.note_synthetic_lines();
    app.report_backend();
    app.add_diagnostic(
        "Type 'help' for commands. Press F10 or Space to step, F5 to continue.".to_string(),
    );

    // Initialize terminal.
    install_panic_hook();
    let mut terminal = match setup_terminal() {
        Ok(t) => t,
        Err(e) => {
            eprintln!("Error: Could not initialize terminal: {}", e);
            std::process::exit(1);
        }
    };

    // Run the event loop.
    let result = app.run(&mut terminal);

    // Restore terminal.
    if let Err(e) = restore_terminal(&mut terminal) {
        eprintln!("Error restoring terminal: {}", e);
    }

    // Print any final messages.
    match result {
        Ok(msg) => {
            if let Some(msg) = msg {
                eprintln!("{}", msg);
            }
        }
        Err(e) => {
            eprintln!("Error: {}", e);
            std::process::exit(1);
        }
    }
}
