//! Render the TUI into an in-memory terminal and check what the user sees.

use cqam_dbg::app::AppState;
use cqam_dbg::engine::DebuggerEngine;
use cqam_dbg::simconfig::SimConfig;
use ratatui::Terminal;
use ratatui::backend::TestBackend;

const BELL: &str = "#! qubits 2\n\
                    ILDI R1, 1\n\
                    QPREP Q0, ZERO\n\
                    QHADM Q0, Q0, R1\n\
                    QCNOT Q0, Q0, R0, R1\n\
                    HALT\n";

/// Tests run in parallel threads: each needs its own file (`name`), or one
/// may read the file while another is rewriting it.
fn app_for(name: &str, src: &str, config: SimConfig) -> AppState {
    let dir = std::env::temp_dir().join(format!("cqam-dbg-tui-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(format!("{}.cqam", name));
    std::fs::write(&path, src).unwrap();
    let parsed = cqam_as::loader::load_program(path.to_str().unwrap()).unwrap();
    let engine = DebuggerEngine::from_parsed(parsed, path, config).unwrap();
    let mut app = AppState::new(engine);
    app.report_backend();
    app
}

/// Everything written to the OUTPUT pane, unwrapped.
fn output(app: &AppState) -> String {
    app.output_buffer.iter().map(|l| l.text.as_str()).collect::<Vec<_>>().join("\n")
}

/// Draw the whole UI and return the screen as text, one line per row.
fn screen(app: &AppState, width: u16, height: u16) -> String {
    let mut terminal = Terminal::new(TestBackend::new(width, height)).unwrap();
    terminal.draw(|frame| cqam_dbg::ui::render(frame, app)).unwrap();
    let buffer = terminal.backend().buffer();
    (0..height)
        .map(|y| (0..width).map(|x| buffer[(x, y)].symbol()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn noisy_density_matrix_session_is_visible() {
    let config = SimConfig { noise_model: Some("superconducting".into()), ..SimConfig::default() };
    let mut app = app_for("noisy", BELL, config);
    app.run_command("step 4");
    let paused = screen(&app, 160, 48);
    app.run_command("continue");
    app.run_command("info backend");
    let text = screen(&app, 160, 48);
    if std::env::var_os("CQAM_DBG_SHOW_SCREEN").is_some() {
        println!("{}", text);
    }

    assert!(text.contains("QUANTUM [DM noise=superconducting/dm]"), "pane title names the backend");
    assert!(text.contains("DM noise=superconducting/dm"), "status bar names the backend");
    assert!(text.contains("Q0: density matrix, 2 qubits"), "header names the representation");
    assert!(text.contains("(mixed)"), "noise made the state mixed");
    assert!(text.contains("Noise: superconducting, method density-matrix"), "info backend");
    // Purity fell below the default fidelity threshold (0.95) at the QCNOT:
    // the debugger pauses where cqam-run halts, then halts on resume, and
    // says it was the QuantumError trap rather than a plain HALT.
    assert!(paused.contains("TRAP QuantumError"), "status bar shows the pending trap");
    let log = output(&app);
    assert!(log.contains("Paused: unhandled QuantumError trap at PC 0x0003"), "{}", log);
    assert!(log.contains("Program halted: unhandled QuantumError trap at PC 0x0003"), "{}", log);
    assert!(log.contains("SETIV 1"), "hint names the handler to install");
    assert!(text.contains("HALTED"));
    assert!(text.contains("fidelity_threshold: 0.95"), "info backend");
    assert!(!text.contains("\u{2260}cqam-run"), "the run matches cqam-run");
}

#[test]
fn ignoring_a_trap_is_flagged_as_a_departure_from_cqam_run() {
    let config = SimConfig { noise_model: Some("superconducting".into()), ..SimConfig::default() };
    let mut app = app_for("ignore", BELL, config);
    app.run_command("trap quantum ignore");
    app.run_command("continue");
    let text = screen(&app, 160, 48);
    let log = output(&app);
    assert!(log.contains("** Program halted **"), "ran past the trap to HALT: {}", log);
    assert!(text.contains("\u{2260}cqam-run"), "status bar flags the departure");
    assert!(log.contains("This run differs from cqam-run"), "summary at the end");
    assert!(log.contains("ignored unhandled QuantumError trap at PC 0x0003 (1x)"), "{}", log);
}

// A pure state held as a density matrix still shows amplitudes and phases.
#[test]
fn pure_density_matrix_shows_amplitudes() {
    let src = "#! qubits 1\nILDI R1, 1\nQPREP Q0, ZERO\nQHADM Q0, Q0, R1\nHALT\n";
    let config = SimConfig { force_density_matrix: true, ..SimConfig::default() };
    let mut app = app_for("pure_dm", src, config);
    app.run_command("step 3");
    let text = screen(&app, 160, 48);
    assert!(text.contains("amplitudes up to a global phase (|0> real)"), "{}", text);
    assert!(!text.contains("|1>   0.5000   --"), "amplitude column filled");
}

// Up/Down in the CODE pane move a cursor; F9 sets a breakpoint there and
// F4 runs to it.
#[test]
fn code_cursor_breakpoint_and_run_to() {
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    let key = |code| KeyEvent::new(code, KeyModifiers::NONE);
    let mut app = app_for("cursor", BELL, SimConfig::default());
    app.run_command("focus code");
    app.handle_key(key(KeyCode::Down));
    app.handle_key(key(KeyCode::Down));
    assert_eq!(app.code_cursor, Some(2));
    app.handle_key(key(KeyCode::F(9)));
    assert!(app.engine.breakpoints.enabled_count() == 1);
    let text = screen(&app, 160, 48);
    assert!(text.contains("cursor 0002"), "CODE title shows the cursor");

    app.run_command("delete all");
    app.handle_key(key(KeyCode::Down));
    app.handle_key(key(KeyCode::F(4)));
    assert_eq!(app.engine.ctx.pc, 3);
    assert_eq!(app.code_cursor, None, "running returns the view to the PC");
}

#[test]
fn noiseless_statevector_session() {
    let mut app = app_for("noiseless", BELL, SimConfig::default());
    app.run_command("step 4");
    let text = screen(&app, 160, 48);
    assert!(text.contains("QUANTUM [SV]"));
    assert!(text.contains("Q0: statevector, 2 qubits"));
    assert!(!text.contains("(mixed)"));
}

// Long runs (continue, step N, next, finish, run to) go on a batch at a time
// so the UI stays responsive: keys can be typed, commands wait, and Ctrl+C
// interrupts.
#[test]
fn long_runs_are_interruptible() {
    use cqam_dbg::app::ExecState;
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    let key = |code| KeyEvent::new(code, KeyModifiers::NONE);
    let src = "ILDI R1, 1\nLABEL: top\nIADD R2, R2, R1\nJMP top\n";
    let config = SimConfig { max_cycles: Some(1_000_000), ..SimConfig::default() };
    let mut app = app_for("loop", src, config);

    app.run_command("step 250");
    assert!(matches!(app.execution_state, ExecState::Running), "first batch only");
    let after_first_batch = app.engine.cycle_count;
    assert_eq!(after_first_batch, app.run_batch_size);

    // Typing works while running; Enter does not run the command yet.
    app.handle_key(key(KeyCode::Char('p')));
    app.handle_key(key(KeyCode::Enter));
    assert_eq!(app.command_line, "p");
    assert!(output(&app).contains("Ctrl+C to interrupt"));

    app.finish_run();
    assert!(matches!(app.execution_state, ExecState::Stopped));
    assert_eq!(app.engine.cycle_count, 250, "step N stops after exactly N");

    app.run_command("continue");
    app.interrupt();
    assert!(matches!(app.execution_state, ExecState::Stopped));
    assert!(output(&app).contains("** Interrupted at PC"));
}

// Between HFORK and HMERGE the panes say what is going on, and the status
// bar counts the threads. (HFORK requires QF=0, so thread 0's Q file is
// normally empty there; registers from before the fork would be shown from
// the shared Q file.)
#[test]
fn fork_region_is_explained() {
    let src = "#! qubits 1\nHFORK\nITID R0\nHMERGE\nHALT\n";
    let config = SimConfig { default_threads: Some(2), ..SimConfig::default() };
    let mut app = app_for("fork", src, config);
    app.run_command("step");
    let text = screen(&app, 160, 48);
    assert!(text.contains("HFORK x2"), "status bar: {}", text);
    assert!(text.contains("Parallel region (2 threads): Q0 is not allocated in thread 0"));
    app.run_command("continue");
    let text = screen(&app, 160, 48);
    assert!(!text.contains("HFORK x2"));
    assert!(output(&app).contains("** Program halted **"), "{}", output(&app));
}
