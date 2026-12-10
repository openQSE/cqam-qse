//! The line editor of line mode's prompt, on crossterm: the terminal is in
//! raw mode only while a line is read, so a run's output and Ctrl+C (which
//! interrupts it) behave as usual.
//!
//! Keys: Left/Right, Home/End, Ctrl+A/E/B/F move; Backspace, Delete,
//! Ctrl+U (to the start), Ctrl+K (to the end) and Ctrl+W (a word) delete;
//! Up/Down (Ctrl+P/N) walk the session's history; Enter runs the line;
//! Ctrl+C discards it; Ctrl+D on an empty line ends the session. A line
//! wider than the terminal scrolls within its row.

use std::io::{self, Write};

use crossterm::cursor::MoveToColumn;
use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use crossterm::style::Print;
use crossterm::terminal::{self, Clear, ClearType};
use crossterm::{execute, queue};

/// What reading a line gave.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Input {
    /// A line (Enter).
    Line(String),
    /// The line was discarded (Ctrl+C): prompt again.
    Cancelled,
    /// The end of the session (Ctrl+D on an empty line).
    Eof,
}

/// What a key did to the line being edited.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Action {
    /// The line changed, or not: go on reading.
    Edit,
    /// The line is done.
    Done(Input),
}

/// The line being edited, apart from the terminal.
#[derive(Debug, Default)]
pub struct Edit {
    text: Vec<char>,
    cursor: usize,
    /// Which history entry is shown (`None`: the line being typed), and
    /// that line, kept while history is shown.
    shown: Option<usize>,
    draft: Vec<char>,
}

impl Edit {
    /// The line as it stands.
    pub fn text(&self) -> String {
        self.text.iter().collect()
    }

    /// Where the cursor is, in characters.
    pub fn cursor(&self) -> usize {
        self.cursor
    }

    /// Apply `key`, with the session's `history` (oldest first).
    pub fn key(&mut self, key: KeyEvent, history: &[String]) -> Action {
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        match key.code {
            KeyCode::Enter => return Action::Done(Input::Line(self.text())),
            KeyCode::Char('c') if ctrl => return Action::Done(Input::Cancelled),
            KeyCode::Char('d') if ctrl && self.text.is_empty() => {
                return Action::Done(Input::Eof);
            }
            KeyCode::Char('d') if ctrl => self.delete(),
            KeyCode::Delete => self.delete(),
            KeyCode::Char('a') if ctrl => self.cursor = 0,
            KeyCode::Home => self.cursor = 0,
            KeyCode::Char('e') if ctrl => self.cursor = self.text.len(),
            KeyCode::End => self.cursor = self.text.len(),
            KeyCode::Char('b') if ctrl => self.cursor = self.cursor.saturating_sub(1),
            KeyCode::Left => self.cursor = self.cursor.saturating_sub(1),
            KeyCode::Char('f') if ctrl => self.cursor = (self.cursor + 1).min(self.text.len()),
            KeyCode::Right => self.cursor = (self.cursor + 1).min(self.text.len()),
            KeyCode::Char('h') if ctrl => self.backspace(),
            KeyCode::Backspace => self.backspace(),
            KeyCode::Char('u') if ctrl => {
                self.text.drain(..self.cursor);
                self.cursor = 0;
            }
            KeyCode::Char('k') if ctrl => self.text.truncate(self.cursor),
            KeyCode::Char('w') if ctrl => {
                let mut start = self.cursor;
                while start > 0 && self.text[start - 1] == ' ' {
                    start -= 1;
                }
                while start > 0 && self.text[start - 1] != ' ' {
                    start -= 1;
                }
                self.text.drain(start..self.cursor);
                self.cursor = start;
            }
            KeyCode::Char('p') if ctrl => self.older(history),
            KeyCode::Up => self.older(history),
            KeyCode::Char('n') if ctrl => self.newer(history),
            KeyCode::Down => self.newer(history),
            KeyCode::Char(c) if !ctrl && !key.modifiers.contains(KeyModifiers::ALT) => {
                self.text.insert(self.cursor, c);
                self.cursor += 1;
            }
            _ => {}
        }
        Action::Edit
    }

    fn delete(&mut self) {
        if self.cursor < self.text.len() {
            self.text.remove(self.cursor);
        }
    }

    fn backspace(&mut self) {
        if self.cursor > 0 {
            self.cursor -= 1;
            self.text.remove(self.cursor);
        }
    }

    /// Show the history entry before the one shown.
    fn older(&mut self, history: &[String]) {
        let index = match self.shown {
            None if history.is_empty() => return,
            None => {
                self.draft = self.text.clone();
                history.len() - 1
            }
            Some(0) => return,
            Some(i) => i - 1,
        };
        self.show(Some(index), history[index].chars().collect());
    }

    /// Show the history entry after the one shown, or the line typed.
    fn newer(&mut self, history: &[String]) {
        match self.shown {
            None => {}
            Some(i) if i + 1 < history.len() => {
                self.show(Some(i + 1), history[i + 1].chars().collect())
            }
            Some(_) => {
                let draft = std::mem::take(&mut self.draft);
                self.show(None, draft);
            }
        }
    }

    fn show(&mut self, shown: Option<usize>, text: Vec<char>) {
        self.shown = shown;
        self.cursor = text.len();
        self.text = text;
    }
}

/// Reads lines from the terminal, keeping the session's history.
#[derive(Debug, Default)]
pub struct LineEditor {
    history: Vec<String>,
}

/// Leaves raw mode however reading a line ends.
struct RawMode;

impl RawMode {
    fn enter() -> io::Result<Self> {
        terminal::enable_raw_mode()?;
        Ok(RawMode)
    }
}

impl Drop for RawMode {
    fn drop(&mut self) {
        let _ = terminal::disable_raw_mode();
    }
}

impl LineEditor {
    pub fn new() -> Self {
        Self::default()
    }

    /// Read a line after `prompt`. A line typed is kept in the history
    /// (once, if it repeats the last).
    pub fn read_line(&mut self, prompt: &str) -> io::Result<Input> {
        let mut out = io::stdout();
        let mut edit = Edit::default();
        let input = {
            let _raw = RawMode::enter()?;
            loop {
                draw(&mut out, prompt, &edit)?;
                if let Event::Key(key) = event::read()?
                    && key.kind == KeyEventKind::Press
                    && let Action::Done(input) = edit.key(key, &self.history)
                {
                    if input == Input::Cancelled {
                        execute!(out, Print("^C"))?;
                    }
                    execute!(out, Print("\r\n"))?;
                    break input;
                }
            }
        };
        if let Input::Line(line) = &input
            && !line.trim().is_empty()
            && self.history.last() != Some(line)
        {
            self.history.push(line.clone());
        }
        Ok(input)
    }
}

/// Draw the prompt and the part of the line around the cursor that fits.
fn draw(out: &mut impl Write, prompt: &str, edit: &Edit) -> io::Result<()> {
    let width = terminal::size().map_or(80, |(w, _)| usize::from(w));
    let prompt_width = prompt.chars().count();
    let room = width.saturating_sub(prompt_width + 1).max(1);
    let start = (edit.cursor + 1).saturating_sub(room);
    let shown: String = edit.text.iter().skip(start).take(room).collect();
    let column = u16::try_from(prompt_width + edit.cursor - start).unwrap_or(u16::MAX);
    queue!(
        out,
        MoveToColumn(0),
        Print(prompt),
        Print(shown),
        Clear(ClearType::UntilNewLine),
        MoveToColumn(column)
    )?;
    out.flush()
}
