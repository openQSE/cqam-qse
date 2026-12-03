//! QUANTUM pane renderer: displays the quantum state of the selected Q register.

use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, List, ListItem};

use crate::app::{AppState, PaneFocus};
use crate::format::quantum::{
    format_amplitude, format_basis_ket, format_coherence, format_filter_summary, format_phase,
    format_quantum_header, format_suppressed, is_physically_pure, render_bar,
};
use crate::ui::theme;

/// Bar chart maximum width in terminal cells.
const BAR_MAX_WIDTH: usize = 20;

/// Render the QUANTUM pane into the given area.
pub fn render(frame: &mut Frame, area: Rect, app: &AppState) {
    let is_focused = app.focus == PaneFocus::Quantum;

    let border_style = if is_focused {
        theme::style_border_focus()
    } else {
        theme::style_border_normal()
    };

    // The title names the backend, e.g. " QUANTUM [DM noise=spin/dm] ".
    let title = format!(" QUANTUM [{}] ", app.engine.backend_info().short_label());
    let block = Block::default()
        .title(Span::styled(title, theme::style_title()))
        .borders(Borders::ALL)
        .border_style(border_style);

    let inner = block.inner(area);
    frame.render_widget(block, area);

    let visible_height = inner.height as usize;
    if visible_height == 0 {
        return;
    }

    let qreg_idx = app.display.selected_qreg;
    let mut lines: Vec<ListItem> = Vec::new();
    let note = |text: String| ListItem::new(Line::from(Span::styled(text, theme::style_dimmed())));

    // Between HFORK and HMERGE each thread has its own Q registers.
    if let Some(threads) = app.engine.parallel_region() {
        lines.push(note(format!(
            "Parallel region ({} threads): Q registers are thread-local; showing thread {}'s",
            threads, app.engine.selected_thread
        )));
    }
    // None while the selected worker thread runs.
    let qreg = app.engine.view_ctx().map(|ctx| ctx.qregs[qreg_idx as usize]);

    match qreg {
        None => lines.push(note(format!("Thread {} is running", app.engine.selected_thread))),
        Some(None) => {
            // No quantum register allocated.
            lines.push(note(format!("Q{}: not allocated", qreg_idx)));
        }
        Some(Some(handle)) => match app.quantum_view(handle) {
            Err(e) => lines.push(note(format!("Q{}: {}", qreg_idx, e))),
            Ok(view) => {
                // Top-K results, computed once per machine state.
                let result = view.result;

                // Header line: "Q0: Pure, 3 qubits, dim=8, purity=1.000"
                let header_text = format_quantum_header(&result, qreg_idx);
                let header_style = theme::style_quantum_type(is_physically_pure(&result));
                lines.push(ListItem::new(Line::from(Span::styled(
                    header_text,
                    header_style,
                ))));

                // Filter summary line.
                let summary_text =
                    format_filter_summary(&result, app.display.topk, app.display.threshold);
                lines.push(ListItem::new(Line::from(Span::styled(
                    summary_text,
                    theme::style_dimmed(),
                ))));

                // Blank line.
                lines.push(ListItem::new(Line::from("")));

                // Table header.
                let table_header = Line::from(vec![
                    Span::styled(
                        format!(
                            "{:<width$}",
                            "Basis",
                            width = result.num_qubits as usize + 3
                        ),
                        theme::style_dimmed(),
                    ),
                    Span::styled("  Prob     ", theme::style_dimmed()),
                    Span::styled("Amplitude         ", theme::style_dimmed()),
                    Span::styled("Phase     ", theme::style_dimmed()),
                    Span::styled("Bar", theme::style_dimmed()),
                ]);
                lines.push(ListItem::new(table_header));

                // Table entries.
                for entry in &result.entries {
                    let basis = format_basis_ket(entry.basis_index, result.num_qubits);
                    let prob_str = format!("{:.4}", entry.probability);
                    // Mixed states have no amplitudes.
                    let amp_str = if entry.phase.is_some() {
                        format_amplitude(entry.amplitude)
                    } else {
                        "--".to_string()
                    };
                    let phase_str = format_phase(entry.phase);
                    let bar_str = render_bar(entry.probability, BAR_MAX_WIDTH);

                    let prob_style = theme::style_prob(entry.probability);
                    let bar_color = theme::prob_color(entry.probability);

                    let basis_width = result.num_qubits as usize + 3;
                    let entry_line = Line::from(vec![
                        Span::styled(
                            format!("{:<width$}", basis, width = basis_width),
                            theme::style_normal(),
                        ),
                        Span::styled(format!("  {:<9}", prob_str), prob_style),
                        Span::styled(format!("{:<18}", amp_str), theme::style_normal()),
                        Span::styled(format!("{:<10}", phase_str), theme::style_normal()),
                        Span::styled(
                            bar_str,
                            ratatui::style::Style::default().fg(bar_color),
                        ),
                    ]);
                    lines.push(ListItem::new(entry_line));
                }

                // Suppressed count.
                let suppressed = format_suppressed(result.suppressed_count);
                if !suppressed.is_empty() {
                    lines.push(ListItem::new(Line::from(Span::styled(
                        suppressed,
                        theme::style_dimmed(),
                    ))));
                }

                if let Some(r) = result.phase_reference {
                    lines.push(note(format!(
                        "Pure state as a density matrix: amplitudes up to a global phase ({} real)",
                        format_basis_ket(r, result.num_qubits)
                    )));
                } else if !is_physically_pure(&result) {
                    lines.push(note("Mixed state: amplitudes and phases are undefined".to_string()));
                }

                // Coherence summary for density matrices.
                if let Some(coherence) = view.coherence {
                    lines.push(ListItem::new(Line::from("")));
                    let coherence_text = format_coherence(&coherence);
                    lines.push(ListItem::new(Line::from(Span::styled(
                        coherence_text,
                        theme::style_quantum_type(is_physically_pure(&result)),
                    ))));
                }
            }
        },
    }

    // Apply scroll offset; remember the limit so scrolling stops there.
    let max_scroll = lines.len().saturating_sub(visible_height);
    app.quantum_scroll_max.set(max_scroll);
    let scroll = app.quantum_scroll.min(max_scroll);
    let visible_items: Vec<ListItem> = lines
        .into_iter()
        .skip(scroll)
        .take(visible_height)
        .collect();

    let list = List::new(visible_items);
    frame.render_widget(list, inner);
}
