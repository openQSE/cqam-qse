//! `cqam-dbg` -- debugger for CQAM programs.
//!
//! Provides an interactive terminal UI for stepping through CQAM programs,
//! inspecting registers, quantum state, and setting breakpoints/watchpoints;
//! with `--no-tui`, or off a terminal, the same commands at a prompt.

use std::io::{self, BufRead, IsTerminal};
use std::path::PathBuf;

use crossterm::event::{DisableMouseCapture, EnableMouseCapture};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;

use clap::{CommandFactory, FromArgMatches, Parser};
use cqam_as::loader::load_program;
use cqam_dbg::app::AppState;
use cqam_dbg::engine::DebuggerEngine;
use cqam_dbg::line_editor::LineEditor;
use cqam_dbg::line_mode::{ScriptEnd, Session};
use cqam_run::cli::SimArgs;

const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Interactive debugger for CQAM programs.
#[derive(Parser)]
#[command(version, about, after_help = AFTER_HELP)]
struct DbgArgs {
    /// The program: CQAM source (.cqam) or binary (.cqb)
    #[arg(value_name = "FILE")]
    input: String,

    /// Line mode, as gdb: commands at a prompt instead of the panes
    /// (automatic when stdin or stdout is not a terminal)
    #[arg(long)]
    no_tui: bool,

    /// Run FILE's commands (one a line; # comments) first, in line mode;
    /// repeatable, in order with -e
    #[arg(short = 'x', long = "command", value_name = "FILE")]
    command: Vec<String>,

    /// Run CMD first, in line mode (gdb's -ex); repeatable, in order with -x
    #[arg(short = 'e', long = "eval", value_name = "CMD")]
    eval: Vec<String>,

    /// Run the -x and -e commands (or, without them, stdin's), then exit:
    /// 1 if a command failed, else the program's exit status
    #[arg(long)]
    batch: bool,

    #[command(flatten)]
    sim: SimArgs,
}

const AFTER_HELP: &str = "\
Settings and defaults are cqam-run's, and --config reads the same file.
Backend settings can also be changed in the debugger: 'set backend',
'set noise', 'set noise-method', 'set seed'; 'info backend' shows them.
Unhandled traps pause where cqam-run halts; see 'help trap'.";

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

/// The `-x` files' and `-e` commands' lines, in command-line order.
fn script(matches: &clap::ArgMatches, cli: &DbgArgs) -> Result<Vec<String>, String> {
    let at = |id: &str| matches.indices_of(id).map(|i| i.collect::<Vec<_>>()).unwrap_or_default();
    let mut sources: Vec<(usize, Vec<String>)> = Vec::new();
    for (index, path) in at("command").into_iter().zip(&cli.command) {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("Could not read the command file '{}': {}", path, e))?;
        sources.push((index, text.lines().map(str::to_string).collect()));
    }
    for (index, command) in at("eval").into_iter().zip(&cli.eval) {
        sources.push((index, vec![command.clone()]));
    }
    sources.sort_by_key(|(index, _)| *index);
    Ok(sources.into_iter().flat_map(|(_, lines)| lines).collect())
}

fn main() {
    let matches = DbgArgs::command().get_matches();
    let cli = DbgArgs::from_arg_matches(&matches).unwrap_or_else(|e| e.exit());
    let commands = script(&matches, &cli).unwrap_or_else(|e| {
        eprintln!("Error: {}", e);
        std::process::exit(1);
    });

    // The config file, overridden by the options.
    let config = match cli.sim.config() {
        Ok(config) => config,
        Err(e) => {
            eprintln!("Error: {}", e);
            std::process::exit(1);
        }
    };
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

    let line_mode = cli.no_tui
        || cli.batch
        || !commands.is_empty()
        || !io::stdin().is_terminal()
        || !io::stdout().is_terminal();
    let mut app = AppState::new(engine);
    app.line_mode = line_mode;

    // Add a welcome message to the output buffer (not in a batch run, whose
    // output is the commands').
    if !cli.batch {
        app.add_diagnostic(format!(
            "cqam-dbg {} -- loaded {} instructions from '{}'",
            VERSION, num_instructions, cli.input,
        ));
    }
    app.report_parse_warnings(&warnings);
    app.note_synthetic_lines();
    if !cli.batch {
        app.report_backend();
    }
    if line_mode {
        if !cli.batch {
            app.add_diagnostic(
                "Type 'help' for commands; an empty line repeats a step.".to_string(),
            );
        }
        let status = run_line_mode(app, commands, cli.batch);
        std::process::exit(status);
    }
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

/// Line mode: `commands` (the -x and -e script) first, then commands from
/// stdin, a prompt when it is a terminal; with `batch`, the script (stdin
/// without one) and no more. The exit status.
fn run_line_mode(app: AppState, commands: Vec<String>, batch: bool) -> i32 {
    let stdin = io::stdin();
    let prompt = stdin.is_terminal();
    let mut session = Session::new(app, io::stdout(), io::stderr());
    // Ctrl+C interrupts a run instead of ending the debugger.
    if let Err(e) =
        signal_hook::flag::register(signal_hook::consts::SIGINT, session.interrupt_flag())
    {
        eprintln!("warning: Ctrl+C will end the debugger ({})", e);
    }
    let result = (|| -> io::Result<i32> {
        if batch {
            let end = match commands.is_empty() {
                true => session.script(stdin.lock().lines().map_while(Result::ok))?,
                false => session.script(commands)?,
            };
            return Ok(session.batch_status(end));
        }
        session.start()?;
        if session.script(commands)? == ScriptEnd::Quit {
            return Ok(0);
        }
        if prompt && io::stdout().is_terminal() {
            session.run_editor(&mut LineEditor::new())?;
        } else {
            session.run(stdin.lock(), prompt)?;
        }
        Ok(0)
    })();
    match result {
        Ok(status) => status,
        // The reader of our output has gone (`| head`): nothing to tell it.
        Err(e) if e.kind() == io::ErrorKind::BrokenPipe => 0,
        Err(e) => {
            eprintln!("Error: {}", e);
            1
        }
    }
}
