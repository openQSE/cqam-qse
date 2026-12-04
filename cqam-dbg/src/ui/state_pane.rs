//! STATE pane renderer: displays register files, PSW, call stack, and resources.

use cqam_core::complex::C64;
use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, List, ListItem};

use cqam_core::instruction::FlagId;
use cqam_vm::context::ExecutionContext;

use crate::app::{AppState, PaneFocus};
use crate::engine::snapshot::RegisterSnapshot;
use crate::format::register::{
    format_complex, format_float, format_hybrid, format_int, format_qreg_summary, is_complex_zero,
    is_float_zero, is_hybrid_empty, is_int_zero,
};
use crate::ui::theme;

/// Render the STATE pane into the given area.
pub fn render(frame: &mut Frame, area: Rect, app: &AppState) {
    let is_focused = app.focus == PaneFocus::State;

    let border_style =
        if is_focused { theme::style_border_focus() } else { theme::style_border_normal() };

    // Between HFORK and HMERGE, `thread N` selects whose registers to show.
    let title = match app.engine.selected_thread {
        0 => " STATE ".to_string(),
        t => format!(" STATE [thread {}] ", t),
    };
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

    let mut lines: Vec<ListItem> = Vec::new();

    let Some(ctx) = app.engine.view_ctx() else {
        // The selected worker is running: its registers are not stable.
        if let Some(view) = app.engine.worker_view() {
            lines.push(ListItem::new(Line::from(Span::styled(
                format!(
                    "Thread {} is running (PC 0x{:04X}); it stops when execution stops",
                    view.status.thread_id, view.status.pc
                ),
                theme::style_dimmed(),
            ))));
        }
        frame.render_widget(List::new(lines), inner);
        return;
    };
    let snap = app.engine.view_prev_snapshot();

    // PSW flags (top for visibility).
    build_psw_lines(ctx, snap, &mut lines);

    // Trap flags.
    build_trap_lines(ctx, &mut lines);

    // Blank separator.
    lines.push(ListItem::new(Line::from("")));

    // R-file: 4 per row.
    build_ireg_lines(ctx, snap, &mut lines);

    // F-file: 4 per row.
    build_freg_lines(ctx, snap, &mut lines);

    // Z-file: 2 per row (wider values).
    build_zreg_lines(ctx, snap, &mut lines);

    // H-file: 4 per row.
    build_hreg_lines(ctx, &mut lines);

    // Q-file summary: 4 per row.
    build_qreg_lines(ctx, &mut lines);

    // Blank separator.
    lines.push(ListItem::new(Line::from("")));

    // Call stack.
    build_stack_line(ctx, &mut lines);

    // Cycle count.
    build_cycle_line(app, ctx, &mut lines);

    // Resources.
    build_resource_lines(ctx, &mut lines);

    // Apply scroll offset; remember the limit so scrolling stops there.
    let max_scroll = lines.len().saturating_sub(visible_height);
    app.state_scroll_max.set(max_scroll);
    let scroll = app.state_scroll.min(max_scroll);
    let end = (scroll + visible_height).min(lines.len());
    let visible_items: Vec<ListItem> = lines.into_iter().skip(scroll).take(end - scroll).collect();

    let list = List::new(visible_items);
    frame.render_widget(list, inner);
}

/// Build integer register display lines (4 per row).
fn build_ireg_lines(
    ctx: &ExecutionContext,
    snap: &RegisterSnapshot,
    lines: &mut Vec<ListItem<'static>>,
) {
    for chunk_start in (0..16).step_by(4) {
        let mut spans = vec![Span::styled("R-file  ", theme::style_dimmed())];
        for i in chunk_start..chunk_start + 4 {
            let val = ctx.iregs.as_slice()[i];
            let changed = snap.ireg_changed(ctx, i);
            let style = reg_style(changed, is_int_zero(val));
            let text = format!("R{}={}", i, format_int(val));
            let suffix = if changed { "*" } else { "" };
            spans.push(Span::styled(format!("{}{}  ", text, suffix), style));
        }
        lines.push(ListItem::new(Line::from(spans)));
    }
}

/// Build float register display lines (4 per row).
fn build_freg_lines(
    ctx: &ExecutionContext,
    snap: &RegisterSnapshot,
    lines: &mut Vec<ListItem<'static>>,
) {
    for chunk_start in (0..16).step_by(4) {
        let mut spans = vec![Span::styled("F-file  ", theme::style_dimmed())];
        for i in chunk_start..chunk_start + 4 {
            let val = ctx.fregs.as_slice()[i];
            let changed = snap.freg_changed(ctx, i);
            let style = reg_style(changed, is_float_zero(val));
            let text = format!("F{}={}", i, format_float(val));
            let suffix = if changed { "*" } else { "" };
            spans.push(Span::styled(format!("{}{}  ", text, suffix), style));
        }
        lines.push(ListItem::new(Line::from(spans)));
    }
}

/// Build complex register display lines (2 per row).
fn build_zreg_lines(
    ctx: &ExecutionContext,
    snap: &RegisterSnapshot,
    lines: &mut Vec<ListItem<'static>>,
) {
    for chunk_start in (0..16).step_by(2) {
        let mut spans = vec![Span::styled("Z-file  ", theme::style_dimmed())];
        for i in chunk_start..chunk_start + 2 {
            let C64(re, im) = ctx.zregs.as_slice()[i];
            let changed = snap.zreg_changed(ctx, i);
            let style = reg_style(changed, is_complex_zero(re, im));
            let text = format!("Z{}={}", i, format_complex(re, im));
            let suffix = if changed { "*" } else { "" };
            spans.push(Span::styled(format!("{}{}  ", text, suffix), style));
        }
        lines.push(ListItem::new(Line::from(spans)));
    }
}

/// Build hybrid register display lines (4 per row).
fn build_hreg_lines(ctx: &ExecutionContext, lines: &mut Vec<ListItem<'static>>) {
    for chunk_start in (0..8).step_by(4) {
        let mut spans = vec![Span::styled("H-file  ", theme::style_dimmed())];
        let end = (chunk_start + 4).min(8);
        for i in chunk_start..end {
            let val = &ctx.hregs.as_slice()[i];
            let style = if is_hybrid_empty(val) {
                theme::style_reg_empty()
            } else {
                theme::style_reg_unchanged()
            };
            let text = format!("H{}={}", i, format_hybrid(val));
            spans.push(Span::styled(format!("{}  ", text), style));
        }
        lines.push(ListItem::new(Line::from(spans)));
    }
}

/// Build quantum register summary lines (4 per row).
fn build_qreg_lines(ctx: &ExecutionContext, lines: &mut Vec<ListItem<'static>>) {
    for chunk_start in (0..8).step_by(4) {
        let mut spans = vec![Span::styled("Q-file  ", theme::style_dimmed())];
        let end = (chunk_start + 4).min(8);
        for i in chunk_start..end {
            let summary = format_qreg_summary(&ctx.qregs[i]);
            let style = if ctx.qregs[i].is_none() {
                theme::style_reg_empty()
            } else {
                theme::style_reg_unchanged()
            };
            let text = format!("Q{}={}", i, summary);
            spans.push(Span::styled(format!("{}  ", text), style));
        }
        lines.push(ListItem::new(Line::from(spans)));
    }
}

/// The PSW flags shown, grouped by resource type: (label, background,
/// flags). Every flag is in one group.
const FLAG_GROUPS: [(&str, ratatui::style::Color, &[FlagId]); 3] = [
    ("Classical", theme::BG_FLAG_CLASSICAL, &[FlagId::Zf, FlagId::Nf, FlagId::Of, FlagId::Pf]),
    (
        "Quantum",
        theme::BG_FLAG_QUANTUM,
        &[FlagId::Qf, FlagId::Sf, FlagId::Ef, FlagId::If, FlagId::Nw],
    ),
    (
        "Hybrid",
        theme::BG_FLAG_HYBRID,
        &[FlagId::Hf, FlagId::Df, FlagId::Cf, FlagId::Fk, FlagId::Mg, FlagId::Af],
    ),
];

/// Build PSW flag display lines, grouped by resource type with colored backgrounds.
fn build_psw_lines(
    ctx: &ExecutionContext,
    snap: &RegisterSnapshot,
    lines: &mut Vec<ListItem<'static>>,
) {
    let mut spans = vec![Span::styled("PSW  ", theme::style_dimmed())];
    for &(label, bg, flags) in &FLAG_GROUPS {
        spans.push(Span::styled(format!(" {} ", label), theme::style_sep_bg(bg)));
        for &flag in flags {
            let name = flag.mnemonic();
            let value = ctx.psw.get_flag(u8::from(flag));
            let changed = snap.psw_flag_changed(ctx, u8::from(flag) as usize);
            let flag_str = if value { "1" } else { "0" };
            let style = if changed {
                theme::style_flag_changed_bg(bg)
            } else if value {
                theme::style_flag_set_bg(bg)
            } else {
                theme::style_flag_clr_bg(bg)
            };
            spans.push(Span::styled(format!("{}={}", name, flag_str), style));
            spans.push(Span::styled(" ", theme::style_sep_bg(bg)));
        }
        spans.push(Span::styled(" ", theme::style_normal()));
    }
    lines.push(ListItem::new(Line::from(spans)));
}

/// Build trap flag display line with colored background.
fn build_trap_lines(ctx: &ExecutionContext, lines: &mut Vec<ListItem<'static>>) {
    let psw = &ctx.psw;
    let bg = theme::BG_FLAG_TRAP;

    let trap_names = ["halt", "arith", "qerr", "sync"];
    let trap_values = [psw.trap_halt, psw.trap_arith, psw.int_quantum_err, psw.int_sync_fail];

    let mut spans = vec![Span::styled("Traps", theme::style_dimmed())];
    spans.push(Span::styled(" ", theme::style_sep_bg(bg)));
    for (&name, &value) in trap_names.iter().zip(trap_values.iter()) {
        let flag_str = if value { "1" } else { "0" };
        let style = if value { theme::style_trap_set_bg(bg) } else { theme::style_trap_clr_bg(bg) };
        spans.push(Span::styled(format!("{}={}", name, flag_str), style));
        spans.push(Span::styled(" ", theme::style_sep_bg(bg)));
    }
    lines.push(ListItem::new(Line::from(spans)));
}

/// Build call stack display line.
fn build_stack_line(ctx: &ExecutionContext, lines: &mut Vec<ListItem<'static>>) {
    let stack = &ctx.call_stack;
    let depth = stack.len();

    let mut spans = vec![Span::styled("Stack   ", theme::style_dimmed())];
    spans.push(Span::styled(format!("depth={}", depth), theme::style_normal()));

    if !stack.is_empty() {
        let addrs: Vec<String> = stack.iter().map(|a| format!("0x{:04X}", a)).collect();
        // Show up to 8 most recent return addresses.
        let display: Vec<&str> = addrs.iter().rev().take(8).map(|s| s.as_str()).collect();
        spans.push(Span::styled(format!("  [{}]", display.join(", ")), theme::style_dimmed()));
    }

    lines.push(ListItem::new(Line::from(spans)));
}

/// Build cycle count display line.
fn build_cycle_line(app: &AppState, ctx: &ExecutionContext, lines: &mut Vec<ListItem<'static>>) {
    // A worker counts from where thread 0 was at HFORK, against the limit
    // it was forked with.
    let (cycle, max) = match app.engine.selected_thread {
        0 => (app.engine.cycle_count, app.engine.max_cycles),
        _ => (ctx.cycle_count, ctx.config.max_cycles.unwrap_or(usize::MAX)),
    };

    let spans = vec![
        Span::styled("Cycle   ", theme::style_dimmed()),
        Span::styled(format!("{} / {}", cycle, max), theme::style_normal()),
    ];
    lines.push(ListItem::new(Line::from(spans)));
}

/// Build resource tracker display line.
fn build_resource_lines(ctx: &ExecutionContext, lines: &mut Vec<ListItem<'static>>) {
    let rt = &ctx.resource_tracker;

    let spans = vec![
        Span::styled("Resources  ", theme::style_dimmed()),
        Span::styled(format!("T={}  ", rt.total_time), theme::style_normal()),
        Span::styled(format!("S={}  ", rt.total_space), theme::style_normal()),
        Span::styled(format!("Sup={:.1}  ", rt.total_superposition), theme::style_normal()),
        Span::styled(format!("Ent={:.1}  ", rt.total_entanglement), theme::style_normal()),
        Span::styled(format!("Int={:.1}", rt.total_interference), theme::style_normal()),
    ];
    lines.push(ListItem::new(Line::from(spans)));
}

/// Determine the style for a register value based on change status and zero-ness.
fn reg_style(changed: bool, is_zero: bool) -> ratatui::style::Style {
    if changed {
        theme::style_reg_changed()
    } else if is_zero {
        theme::style_reg_zero()
    } else {
        theme::style_reg_unchanged()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cqam_vm::psw::ProgramStateWord;

    // NW (norm_warn) was in no group, so the pane never showed it.
    #[test]
    fn every_psw_flag_is_shown_once() {
        let mut shown: Vec<u8> = FLAG_GROUPS
            .iter()
            .flat_map(|(_, _, flags)| flags.iter().map(|&f| u8::from(f)))
            .collect();
        shown.sort();
        assert_eq!(shown, (0..ProgramStateWord::FLAG_COUNT as u8).collect::<Vec<_>>());
    }
}
