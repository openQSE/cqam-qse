//! OUTPUT pane renderer: displays ECALL output and debugger diagnostics.

use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, List, ListItem};

use crate::app::{AppState, PaneFocus};
use crate::ecall::OutputSource;
use crate::ui::theme;

/// Render the OUTPUT pane into the given area.
pub fn render(frame: &mut Frame, area: Rect, app: &AppState) {
    let is_focused = app.focus == PaneFocus::Output;

    let border_style = if is_focused {
        theme::style_border_focus()
    } else {
        theme::style_border_normal()
    };

    // Program output and diagnostics, then any program output still
    // waiting for its newline (e.g. from PRINT_CHAR).
    let pending = app.engine.output.pending();
    let lines = app.output_buffer.iter().map(|line| (line.cycle, &line.source, line.text.as_str()));
    let pending_line = (!pending.is_empty())
        .then_some((app.engine.cycle_count, &OutputSource::Ecall, pending));
    let all: Vec<(usize, &OutputSource, &str)> = lines.chain(pending_line).collect();

    // Wrap long lines to the pane width; continuation rows are indented
    // under the text.
    const PREFIX_WIDTH: usize = "[cycle 0000] ".len();
    let text_width = (area.width.saturating_sub(2) as usize).saturating_sub(PREFIX_WIDTH).max(8);
    let rows: Vec<(String, &OutputSource, String)> = all
        .iter()
        .flat_map(|&(cycle, source, text)| {
            wrap(text, text_width).into_iter().enumerate().map(move |(i, chunk)| {
                let prefix = if i == 0 {
                    format!("[cycle {:04}] ", cycle)
                } else {
                    " ".repeat(PREFIX_WIDTH)
                };
                (prefix, source, chunk)
            })
        })
        .collect();

    // `output_scroll` counts rows back from the newest; 0 follows new output.
    let visible_height = area.height.saturating_sub(2) as usize;
    let max_back = rows.len().saturating_sub(visible_height);
    let back = app.output_scroll.min(max_back);
    let start = max_back - back;

    let title = if back > 0 {
        format!(" OUTPUT (+{} newer, End to follow) ", back)
    } else {
        " OUTPUT ".to_string()
    };
    let block = Block::default()
        .title(Span::styled(title, theme::style_title()))
        .borders(Borders::ALL)
        .border_style(border_style);

    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.height == 0 {
        return;
    }

    let items: Vec<ListItem> = if rows.is_empty() {
        vec![ListItem::new(Line::from(Span::styled("(no output)", theme::style_dimmed())))]
    } else {
        rows[start..]
            .iter()
            .take(visible_height)
            .map(|(prefix, source, text)| {
                let text_style = match source {
                    OutputSource::Ecall => theme::style_normal(),
                    OutputSource::EcallStderr => theme::style_stderr(),
                    OutputSource::Debugger => theme::style_dimmed(),
                    OutputSource::Error => theme::style_error(),
                };
                ListItem::new(Line::from(vec![
                    Span::styled(prefix.clone(), theme::style_dimmed()),
                    Span::styled(text.clone(), text_style),
                ]))
            })
            .collect()
    };

    frame.render_widget(List::new(items), inner);
}

/// Hard-wrap `text` into rows of at most `width` characters.
fn wrap(text: &str, width: usize) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    if chars.is_empty() {
        return vec![String::new()];
    }
    chars.chunks(width.max(1)).map(|c| c.iter().collect()).collect()
}

#[cfg(test)]
mod tests {
    use super::wrap;

    #[test]
    fn wraps_on_character_boundaries() {
        assert_eq!(wrap("", 4), vec![""]);
        assert_eq!(wrap("abcdefghij", 4), vec!["abcd", "efgh", "ij"]);
        assert_eq!(wrap("|ψ⟩|ψ⟩", 3), vec!["|ψ⟩", "|ψ⟩"]);
    }
}
