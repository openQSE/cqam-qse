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

fn app_for(src: &str, config: SimConfig) -> AppState {
    let dir = std::env::temp_dir().join(format!("cqam-dbg-tui-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("bell.cqam");
    std::fs::write(&path, src).unwrap();
    let parsed = cqam_as::loader::load_program(path.to_str().unwrap()).unwrap();
    let engine = DebuggerEngine::from_parsed(parsed, path, config).unwrap();
    let mut app = AppState::new(engine);
    app.report_backend();
    app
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
    let mut app = app_for(BELL, config);
    app.run_command("step 4");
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
    // Purity fell below the default fidelity threshold (0.95): the halt is
    // attributed to the QuantumError trap, not reported as a plain HALT.
    assert!(text.contains("halted by unhandled QuantumError trap"));
}

#[test]
fn noiseless_statevector_session() {
    let mut app = app_for(BELL, SimConfig::default());
    app.run_command("step 4");
    let text = screen(&app, 160, 48);
    assert!(text.contains("QUANTUM [SV]"));
    assert!(text.contains("Q0: statevector, 2 qubits"));
    assert!(!text.contains("(mixed)"));
}
