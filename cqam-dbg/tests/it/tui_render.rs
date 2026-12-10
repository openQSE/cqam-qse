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

// qprepsm normalizes the unnormalized amplitudes and sets NW (norm_warn).
// The STATE pane and `info psw` left NW out.
#[test]
fn the_normalization_warning_flag_is_shown() {
    let src = "#! qubits 1
.data
    .org 50
amps:
    .f64 2.0, 0.0, 0.0, 0.0
.code
    qprep q0, zero
    ildi r0, 50
    ildi r1, 1
    qprepsm q0, r0, r1
    halt
";
    let mut app = app_for("norm_warn", src, SimConfig::default());
    app.run_command("step 3");
    assert!(screen(&app, 160, 48).contains("NW=0"));
    app.run_command("step");
    assert!(app.engine.ctx().psw.norm_warn);
    assert!(screen(&app, 160, 48).contains("NW=1"));
    app.run_command("info psw");
    assert!(output(&app).contains("IF=0 AF=0 NW=1"), "{}", output(&app));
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
    assert_eq!(app.engine.ctx().pc, 3);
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
    let after_first_batch = app.engine.cycle_count();
    assert_eq!(after_first_batch, app.run_batch_size);

    // Typing works while running; Enter does not run the command yet.
    app.handle_key(key(KeyCode::Char('p')));
    app.handle_key(key(KeyCode::Enter));
    assert_eq!(app.command_line, "p");
    assert!(output(&app).contains("Ctrl+C to interrupt"));

    app.finish_run();
    assert!(matches!(app.execution_state, ExecState::Stopped));
    assert_eq!(app.engine.cycle_count(), 250, "step N stops after exactly N");

    app.run_command("continue");
    app.interrupt();
    assert!(matches!(app.execution_state, ExecState::Stopped));
    assert!(output(&app).contains("** Interrupted at PC"));
}

// Between HFORK and HMERGE the panes say what is going on, and the status
// bar counts the threads. Q registers are thread-local there.
#[test]
fn fork_region_is_explained() {
    let src = "#! qubits 1\nHFORK\nITID R0\nHMERGE\nHALT\n";
    let config = SimConfig { default_threads: Some(2), ..SimConfig::default() };
    let mut app = app_for("fork", src, config);
    app.run_command("step");
    let text = screen(&app, 160, 48);
    assert!(text.contains("HFORK x2"), "status bar: {}", text);
    assert!(text.contains("Parallel region (2 threads): Q registers are thread-local"));
    app.run_command("continue");
    app.finish_run(); // thread 0 waits for thread 1 at HMERGE
    let text = screen(&app, 160, 48);
    assert!(!text.contains("HFORK x2"));
    assert!(output(&app).contains("** Program halted **"), "{}", output(&app));
}

/// Wait until every worker of the current region is in `state`.
fn wait_workers(app: &AppState, threads: u16, state: cqam_vm::monitor::WorkerState) {
    let monitor = app.engine.monitor().expect("parallel region").clone();
    for t in 1..threads {
        let status =
            monitor.wait_for(t, std::time::Duration::from_secs(5), |w| w.state == state).unwrap();
        assert_eq!(status.state, state, "thread {}", t);
    }
}

// All-stop: workers wait while the debugger is stopped, a breakpoint in
// any thread stops them all, and one thread can be stepped alone.
#[test]
fn threads_stop_together_and_can_be_stepped_alone() {
    use cqam_dbg::app::ExecState;
    use cqam_vm::monitor::WorkerState;
    let src = "HFORK\nITID R0\nIINC R1, R0\nHATMS\nHATME\nHMERGE\nHALT\n";
    let config = SimConfig { default_threads: Some(3), ..SimConfig::default() };
    let mut app = app_for("threads", src, config);

    // Stepping over HFORK: the workers wait before their first instruction.
    app.run_command("step");
    wait_workers(&app, 3, WorkerState::Paused);
    assert!(screen(&app, 160, 48).contains("HFORK x3: 2 paused"));

    // Thread 1 alone executes ITID.
    app.run_command("thread 1");
    app.run_command("step");
    assert_eq!(app.engine.monitor().unwrap().status(1).unwrap().pc, 2);
    assert_eq!(app.engine.monitor().unwrap().status(2).unwrap().pc, 1, "thread 2 did not move");
    assert_eq!(app.engine.ctx().pc, 1, "thread 0 did not move");
    let text = screen(&app, 160, 48);
    assert!(text.contains("STATE [thread 1]"), "{}", text);
    assert!(text.contains("R0=1*"), "thread 1's R0, changed: {}", text);
    assert!(text.contains("VIEW T1"));

    app.run_command("info threads");
    let out = output(&app);
    assert!(out.contains("  0  PC 0x0001"), "{}", out);
    assert!(out.contains("* 1  PC 0x0002"), "{}", out);
    assert!(out.contains("  2  PC 0x0001  cycles 1  paused"), "{}", out);

    // `next` follows thread 0: refused while thread 1 is selected.
    app.run_command("next");
    assert!(output(&app).contains("'next' follows thread 0, but thread 1 is selected"));
    assert_eq!(app.engine.ctx().pc, 1);

    // A breakpoint only thread 2 reaches stops every thread.
    app.run_command("thread 0");
    app.run_command("break 2 if R0 == 2");
    app.run_command("continue");
    app.finish_run();
    let out = output(&app);
    assert!(out.contains("Breakpoint 1 hit by thread 2 at PC 0x0002"), "{}", out);
    assert!(matches!(app.execution_state, ExecState::Stopped));
    assert_eq!(app.engine.selected_thread(), 2, "the thread that stopped is shown");
    assert!(screen(&app, 160, 48).contains("STATE [thread 2]"));

    // Thread 0 steps over a barrier: the others (stopped meanwhile) run
    // until it can go on, then stop again.
    app.run_command("thread 0");
    while app.engine.ctx().pc < 3 {
        app.run_command("step");
        app.finish_run();
    }
    app.run_command("step");
    app.finish_run();
    assert!(matches!(app.execution_state, ExecState::Stopped), "{}", output(&app));
    assert_eq!(app.engine.ctx().pc, 4, "thread 0 passed HATMS");

    app.run_command("continue");
    app.finish_run();
    assert!(output(&app).contains("** Program halted **"), "{}", output(&app));
}

// A worker that never arrives at the barrier: the run waits, and the wait
// can be interrupted.
#[test]
fn waiting_for_other_threads_is_reported_and_interruptible() {
    use cqam_dbg::app::ExecState;
    let src = "HFORK\nITID R0\nJIF R0, spin\nHATMS\nHATME\nHMERGE\nHALT\nLABEL: spin\nJMP spin\n";
    let config = SimConfig {
        default_threads: Some(2),
        max_cycles: Some(1_000_000_000),
        ..SimConfig::default()
    };
    let mut app = app_for("spin", src, config);
    app.run_command("continue");
    for _ in 0..1000 {
        if app.waiting.is_some() {
            break;
        }
        app.tick();
    }
    assert!(matches!(app.execution_state, ExecState::Running));
    let waiting = app.waiting.clone().expect("thread 0 waits at HATMS");
    assert!(
        waiting.contains("Thread 0 waiting at HATMS: 0 of 1 other threads arrived"),
        "{}",
        waiting
    );
    assert!(screen(&app, 200, 48).contains(&waiting));
    app.interrupt();
    assert!(
        output(&app).contains("** Interrupted at PC 0x0003: Thread 0 waiting at HATMS"),
        "{}",
        output(&app)
    );
    wait_workers(&app, 2, cqam_vm::monitor::WorkerState::Paused);
    app.run_command("info threads");
    let out = output(&app);
    let line = out.lines().find(|l| l.starts_with("  1  PC")).expect("thread 1");
    assert!(line.ends_with("paused"), "{}", line);
}

// A worker that loops forever stops at the cycle limit, as in cqam-run,
// instead of leaving thread 0 waiting at HMERGE for good.
#[test]
fn a_looping_worker_is_stopped_by_the_cycle_limit() {
    let src = "HFORK\nITID R0\nJIF R0, spin\nHMERGE\nHALT\nLABEL: spin\nJMP spin\n";
    let config =
        SimConfig { default_threads: Some(2), max_cycles: Some(100), ..SimConfig::default() };
    let mut app = app_for("worker-limit", src, config);
    app.run_command("continue");
    app.finish_run();
    let out = output(&app);
    assert!(out.contains("thread 1 reached the cycle limit (100)"), "{}", out);
    assert!(out.contains("'set max-cycles N' raises the limit"), "{}", out);
}

// Each thread has its own quantum registers: `thread N` shows thread N's,
// read from its own backend while it is paused.
#[test]
fn a_paused_worker_shows_its_own_quantum_registers() {
    let src = "#! qubits 1\nHFORK\nILDI R1, 1\nQPREP Q0, ZERO\nQHADM Q0, Q0, R1\nQOBSERVE H0, Q0\nHMERGE\nHALT\n";
    let config = SimConfig { default_threads: Some(2), ..SimConfig::default() };
    let mut app = app_for("worker-quantum", src, config);
    app.run_command("step");
    app.run_command("thread 1");
    app.run_command("step 3");
    assert_eq!(app.engine.monitor().unwrap().status(1).unwrap().pc, 4);

    let before = app.output_buffer.len();
    app.run_command("print Q0");
    let report: Vec<&str> = app.output_buffer[before..].iter().map(|l| l.text.as_str()).collect();
    assert!(report[0].contains("Q registers are thread-local; thread 1's"), "{:?}", report);
    assert_eq!(report.iter().filter(|l| l.contains("p=0.5000")).count(), 2, "{:?}", report);
    let text = screen(&app, 160, 48);
    assert!(text.contains("showing thread 1's"), "{}", text);
    assert!(text.contains("0.5000"), "{}", text);

    // Thread 0 has not prepared its Q0.
    app.run_command("thread 0");
    app.run_command("print Q0");
    assert!(output(&app).ends_with("Q0: not allocated"), "{}", output(&app));

    app.run_command("continue");
    app.finish_run();
    assert!(output(&app).contains("** Program halted **"), "{}", output(&app));
}

// Drawing never waits for a worker: the first draw asks the paused thread
// for its quantum state and shows that it is waiting; the event loop
// collects the answer and draws again.
#[test]
fn drawing_a_workers_quantum_state_does_not_wait_for_it() {
    let src = "#! qubits 1\nhfork\nildi r1, 1\nqprep q0, zero\nqhadm q0, q0, r1\nhmerge\nhalt\n";
    let config = SimConfig { default_threads: Some(2), ..SimConfig::default() };
    let mut app = app_for("worker-draw", src, config);
    app.run_command("step");
    app.run_command("thread 1");
    app.run_command("step 3");

    let text = screen(&app, 160, 48);
    assert!(text.contains("Q0: waiting for thread 1"), "{}", text);
    assert!(app.collect_quantum_answer(std::time::Duration::from_secs(5)));
    let text = screen(&app, 160, 48);
    assert!(text.contains("0.5000"), "{}", text);
    assert!(!app.collect_quantum_answer(std::time::Duration::ZERO), "nothing more to collect");
}

// A temporary breakpoint stops the first thread to reach it, whichever it
// is, and no other.
#[test]
fn a_temporary_breakpoint_stops_one_thread_once() {
    use cqam_dbg::app::ExecState;
    let src = "HFORK\nITID R0\nHATMS\nHATME\nHMERGE\nHALT\n";
    let config = SimConfig { default_threads: Some(3), ..SimConfig::default() };
    let mut app = app_for("barrier-tbreak", src, config);
    app.run_command("tbreak 2");
    for _ in 0..10 {
        app.run_command("continue");
        app.finish_run();
        if matches!(app.execution_state, ExecState::Halted) {
            break;
        }
    }
    let out = output(&app);
    assert!(out.contains("Temporary breakpoint 1 set at 0x0002"), "{}", out);
    assert!(out.contains("** Program halted **"), "{}", out);
    assert_eq!(out.matches("Temporary breakpoint 1 (now deleted) hit").count(), 1, "{}", out);
    assert_eq!(app.engine.breakpoints.len(), 0);
}

// A breakpoint on a barrier stops each thread there once: thread 0 does not
// stop again while it waits for the others.
#[test]
fn a_breakpoint_at_a_barrier_stops_each_thread_once() {
    use cqam_dbg::app::ExecState;
    let src = "HFORK\nITID R0\nHATMS\nHATME\nHMERGE\nHALT\n";
    let config = SimConfig { default_threads: Some(3), ..SimConfig::default() };
    let mut app = app_for("barrier-break", src, config);
    app.run_command("break 2");
    for _ in 0..10 {
        app.run_command("continue");
        app.finish_run();
        if matches!(app.execution_state, ExecState::Halted) {
            break;
        }
    }
    let out = output(&app);
    assert!(out.contains("** Program halted **"), "{}", out);
    assert_eq!(out.matches("** Breakpoint 1 hit at PC 0x0002 **").count(), 1, "{}", out);
    for t in 1..3 {
        assert_eq!(out.matches(&format!("hit by thread {} at PC 0x0002", t)).count(), 1, "{}", out);
    }
}

#[test]
fn an_exit_names_its_status() {
    let mut app = app_for("exit", "ildi r0, 3\necall exit\n", SimConfig::default());
    app.run_command("continue");
    app.finish_run();
    assert!(output(&app).contains("** Program exited with status 3 **"), "{}", output(&app));
}
