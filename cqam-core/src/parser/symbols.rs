//! Assembly-time names: `.equ` constants and `@` references.
//!
//! `@name` is replaced by a number before an instruction or data directive
//! is parsed:
//!
//! | Reference | Value |
//! |-----------|-------|
//! | `@NAME` (from `.equ NAME, value`) | the constant's value |
//! | `@label` (`.data` / `.shared` label) | the label's CMEM address |
//! | `@label.len` | the label's length (cells; `.c64` entries) |
//! | `@label.strlen` | the cells before the first NUL (a string's length) |
//!
//! Names are case-sensitive; the `.len` / `.strlen` suffixes are not.
//! `@N` (digits) is an instruction address, as disassembled binaries write
//! jump targets, and is left as is.

use std::collections::HashMap;

use super::helpers::strip_prefix_ignore_case;
use super::types::{DataSection, SharedSection};
use crate::error::CqamError;

/// `.equ` constants: name -> (value, line of the definition). Integer values
/// are kept in decimal, so they can stand anywhere a number can.
pub(crate) type Constants = HashMap<String, (String, usize)>;

/// Whether `s` is a name: a letter or `_`, then letters, digits or `_`.
pub(crate) fn is_identifier(s: &str) -> bool {
    let mut chars = s.chars();
    matches!(chars.next(), Some(c) if c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// The number a constant stands for: a decimal or hex integer (optionally
/// signed), in decimal, or a decimal float as written. `None` if not a number.
fn number(value: &str) -> Option<String> {
    let (negative, unsigned) = match value.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, value.strip_prefix('+').unwrap_or(value)),
    };
    if let Some(hex) = unsigned.strip_prefix("0x").or_else(|| unsigned.strip_prefix("0X")) {
        let magnitude = i128::from_str_radix(hex, 16).ok()?;
        let n = i64::try_from(if negative { -magnitude } else { magnitude }).ok()?;
        return Some(n.to_string());
    }
    if let Ok(n) = value.parse::<i64>() {
        return Some(n.to_string());
    }
    let float_chars = unsigned.starts_with(|c: char| c.is_ascii_digit() || c == '.')
        && unsigned.chars().all(|c| c.is_ascii_digit() || matches!(c, '.' | 'e' | 'E' | '-' | '+'));
    (float_chars && value.parse::<f64>().is_ok()).then(|| value.to_string())
}

/// If `line` (comments stripped, trimmed) is `.equ NAME, value`, record the
/// constant and return `true`.
pub(crate) fn parse_equ(
    line: &str,
    line_num: usize,
    constants: &mut Constants,
) -> Result<bool, CqamError> {
    let Some(rest) = strip_prefix_ignore_case(line, ".equ") else {
        return Ok(false);
    };
    if !rest.is_empty() && !rest.starts_with(char::is_whitespace) {
        return Ok(false); // e.g. `.equals`: not this directive
    }
    let err = |message: String| CqamError::ParseError { line: line_num, message };
    let Some((name, value)) = rest.split_once(',') else {
        return Err(err(format!(".equ: expected '.equ NAME, value', got '{}'", line)));
    };
    let (name, value) = (name.trim(), value.trim());
    if !is_identifier(name) {
        return Err(err(format!(".equ: '{}' is not a valid name (letters, digits, _)", name)));
    }
    let Some(value) = number(value) else {
        return Err(err(format!(".equ {}: '{}' is not a number", name, value)));
    };
    if let Some((_, first)) = constants.get(name) {
        return Err(err(format!(".equ {}: already defined on line {}", name, first)));
    }
    constants.insert(name.to_string(), (value, line_num));
    Ok(true)
}

/// The names `@` references can use in one part of the program.
pub(crate) struct Symbols<'a> {
    pub constants: &'a Constants,
    pub data: Option<&'a DataSection>,
    pub shared: Option<&'a SharedSection>,
    /// The data section being parsed, up to the current line (its labels
    /// are absolute addresses). `Some` while parsing data directives.
    pub partial: Option<&'a DataSection>,
}

impl Symbols<'_> {
    /// A data or shared label: (base, length, cells from the base on).
    fn label(&self, name: &str) -> Option<(u16, u16, &[i64])> {
        for ds in [self.data, self.partial].into_iter().flatten() {
            if let Some(&(base, len)) = ds.labels.get(name) {
                return Some((base, len, ds.cells.get(base as usize..).unwrap_or(&[])));
            }
        }
        if let Some(ss) = self.shared
            && let Some(&(base, len)) = ss.labels.get(name)
        {
            let offset = base.saturating_sub(ss.base) as usize;
            return Some((base, len, ss.cells.get(offset..).unwrap_or(&[])));
        }
        None
    }

    fn resolve(
        &self,
        name: &str,
        suffix: Option<&str>,
        line_num: usize,
    ) -> Result<String, CqamError> {
        let err = |message: String| CqamError::ParseError { line: line_num, message };
        if let Some((value, _)) = self.constants.get(name) {
            return match suffix {
                None => Ok(value.clone()),
                Some(s) => {
                    Err(err(format!("@{}.{}: {} is a constant, not a data label", name, s, name)))
                }
            };
        }
        if let Some((base, len, cells)) = self.label(name) {
            return Ok(match suffix.map(str::to_ascii_lowercase).as_deref() {
                None => base.to_string(),
                Some("len") => len.to_string(),
                _ => {
                    let strlen = cells.iter().take(len as usize).take_while(|&&c| c != 0).count();
                    strlen.to_string()
                }
            });
        }
        Err(err(if self.partial.is_some() {
            format!(
                "unknown name '@{}': a data directive can use .equ constants and the labels defined above it",
                name
            )
        } else {
            format!("unknown name '@{}': not a .equ constant or a data label", name)
        }))
    }
}

/// Replace every `@` reference in `line` (outside strings and comments).
pub(crate) fn substitute_refs(
    line: &str,
    line_num: usize,
    symbols: &Symbols,
) -> Result<String, CqamError> {
    if !line.contains('@') {
        return Ok(line.to_string());
    }
    let mut out = String::with_capacity(line.len());
    let mut rest = line;
    let mut in_string = false;
    while let Some(c) = rest.chars().next() {
        if in_string {
            if c == '\\' {
                let n = rest.chars().take(2).map(char::len_utf8).sum();
                out.push_str(&rest[..n]);
                rest = &rest[n..];
                continue;
            }
            if c == '"' {
                in_string = false;
            }
        } else if c == '"' {
            in_string = true;
        } else if c == '#' || rest.starts_with("//") {
            out.push_str(rest); // a comment: kept as written
            break;
        } else if c == '@' {
            let after = &rest[1..];
            let name_len = after
                .find(|ch: char| !(ch.is_ascii_alphanumeric() || ch == '_'))
                .unwrap_or(after.len());
            let name = &after[..name_len];
            if !name.is_empty() && name.bytes().all(|b| b.is_ascii_digit()) {
                out.push_str(&rest[..1 + name_len]); // `@N`: an address
                rest = &rest[1 + name_len..];
                continue;
            }
            if !is_identifier(name) {
                return Err(CqamError::ParseError {
                    line: line_num,
                    message: format!("expected a name after '@' in '{}'", line.trim()),
                });
            }
            let mut consumed = 1 + name_len;
            let mut suffix = None;
            if let Some(tail) = after[name_len..].strip_prefix('.') {
                let word_len =
                    tail.find(|ch: char| !ch.is_ascii_alphanumeric()).unwrap_or(tail.len());
                let word = &tail[..word_len];
                if word.eq_ignore_ascii_case("len") || word.eq_ignore_ascii_case("strlen") {
                    suffix = Some(word);
                    consumed += 1 + word_len;
                }
            }
            out.push_str(&symbols.resolve(name, suffix, line_num)?);
            rest = &rest[consumed..];
            continue;
        }
        out.push(c);
        rest = &rest[c.len_utf8()..];
    }
    Ok(out)
}

/// `name: rest` where `name` is a plain label (an identifier other than the
/// `LABEL` keyword). Returns the name and the trimmed rest of the line.
pub(crate) fn split_plain_label(line: &str) -> Option<(&str, &str)> {
    let (name, rest) = line.split_once(':')?;
    let name = name.trim();
    (is_identifier(name) && !name.eq_ignore_ascii_case("label")).then(|| (name, rest.trim()))
}
