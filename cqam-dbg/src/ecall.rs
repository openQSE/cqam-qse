//! Program output for the OUTPUT pane.
//!
//! ECALLs run through the VM like every other instruction; the VM writes their
//! output into a capture buffer (see `cqam_vm::ecall`) instead of the terminal
//! the TUI owns. `OutputCollector` turns that stream of text into lines.

use cqam_vm::ecall::{self, OutputCapture, OutputStream};

/// Source of an output line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OutputSource {
    /// Program output written to stdout by an ECALL.
    Ecall,
    /// Program output written to stderr by an ECALL (e.g. DUMP_REGS).
    EcallStderr,
    /// Debugger diagnostic message (breakpoint hit, etc.).
    Debugger,
    /// Error message.
    Error,
}

/// A single line of captured output.
#[derive(Debug, Clone)]
pub struct OutputLine {
    /// The cycle count when this output was produced.
    pub cycle: usize,
    /// Where this output came from.
    pub source: OutputSource,
    /// The text content.
    pub text: String,
}

/// Collects ECALL output captured by the VM (from the main thread and any
/// HFORK workers) and splits it into lines. Text after the last newline
/// (e.g. from PRINT_CHAR) stays pending until its line is finished.
#[derive(Debug)]
pub struct OutputCollector {
    capture: OutputCapture,
    partial: String,
    partial_source: OutputSource,
}

impl OutputCollector {
    /// Create a collector with a fresh, empty capture buffer.
    pub fn new() -> Self {
        Self {
            capture: ecall::new_capture(),
            partial: String::new(),
            partial_source: OutputSource::Ecall,
        }
    }

    /// The buffer to install as the VM context's `output_capture`.
    pub fn capture(&self) -> OutputCapture {
        self.capture.clone()
    }

    /// Move newly captured output into complete lines, stamped with `cycle`.
    pub fn collect(&mut self, cycle: usize) -> Vec<OutputLine> {
        let mut lines = Vec::new();
        for chunk in ecall::drain_capture(&self.capture) {
            let source = match chunk.stream {
                OutputStream::Stdout => OutputSource::Ecall,
                OutputStream::Stderr => OutputSource::EcallStderr,
            };
            if source != self.partial_source && !self.partial.is_empty() {
                lines.extend(self.flush(cycle));
            }
            self.partial_source = source;
            for piece in chunk.text.split_inclusive('\n') {
                match piece.strip_suffix('\n') {
                    Some(rest) => {
                        self.partial.push_str(rest);
                        let text = std::mem::take(&mut self.partial);
                        lines.push(self.line(cycle, text));
                    }
                    None => self.partial.push_str(piece),
                }
            }
        }
        lines
    }

    /// Output not yet ended by a newline.
    pub fn pending(&self) -> &str {
        &self.partial
    }

    /// End the pending line, if any (e.g. when the program halts).
    pub fn flush(&mut self, cycle: usize) -> Option<OutputLine> {
        if self.partial.is_empty() {
            return None;
        }
        let text = std::mem::take(&mut self.partial);
        Some(self.line(cycle, text))
    }

    fn line(&self, cycle: usize, text: String) -> OutputLine {
        OutputLine { cycle, source: self.partial_source.clone(), text }
    }
}

impl Default for OutputCollector {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cqam_vm::ecall::EcallOutput;

    fn push(c: &OutputCollector, stream: OutputStream, text: &str) {
        c.capture().lock().unwrap().push(EcallOutput { stream, text: text.into() });
    }

    fn texts(lines: &[OutputLine]) -> Vec<&str> {
        lines.iter().map(|l| l.text.as_str()).collect()
    }

    #[test]
    fn chars_join_into_one_line() {
        let mut c = OutputCollector::new();
        push(&c, OutputStream::Stdout, "H");
        push(&c, OutputStream::Stdout, "i");
        assert!(c.collect(1).is_empty());
        assert_eq!(c.pending(), "Hi");
        push(&c, OutputStream::Stdout, "\n");
        assert_eq!(texts(&c.collect(2)), vec!["Hi"]);
        assert_eq!(c.pending(), "");
    }

    #[test]
    fn multi_line_chunks_and_blank_lines() {
        let mut c = OutputCollector::new();
        push(&c, OutputStream::Stdout, "a\n\nb\nc");
        assert_eq!(texts(&c.collect(0)), vec!["a", "", "b"]);
        assert_eq!(c.flush(0).unwrap().text, "c");
    }

    #[test]
    fn stderr_lines_are_tagged() {
        let mut c = OutputCollector::new();
        push(&c, OutputStream::Stdout, "x=");
        push(&c, OutputStream::Stderr, "  R 1 = 5\n");
        let lines = c.collect(0);
        assert_eq!(texts(&lines), vec!["x=", "  R 1 = 5"]);
        assert_eq!(lines[0].source, OutputSource::Ecall);
        assert_eq!(lines[1].source, OutputSource::EcallStderr);
    }
}
