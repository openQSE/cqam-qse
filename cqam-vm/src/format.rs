//! `print_str`'s format strings: text, and specifiers that print registers.
//!
//! A specifier takes its register from a cursor, or names it in braces.
//! `%d` prints the next of r2, r3, ...; `%f` of f1, f2, ...; `%c` of z0,
//! z1, ...; and `%{r7}`, `%{f3:.4}` or `%{z0:c}` print the register they
//! name, moving no cursor. `%e` prints a float with an exponent, and `%g`
//! in the shorter of the two forms; a braced complex register takes them
//! too (`%{z0:.3e}`). `%.Nf`, `%.Ne` and `%.Nc` print N digits after the
//! point, `%.Ng` N significant digits. `%%` is a `%`, and a `%` that ends
//! the string prints as it is; any other `%` is an error.

use cqam_core::complex::C64;
use cqam_core::error::CqamError;
use cqam_core::register::RegFile;

use crate::context::ExecutionContext;

/// How a float prints.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Style {
    /// `f`: fixed point, in its shortest exact form or rounded.
    Fixed,
    /// `e`: a mantissa and an exponent, `2.5e-7`.
    Exp,
    /// `g`: fixed point, or with an exponent when that is shorter.
    General,
}

/// How a specifier prints its register.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Conv {
    /// `d`: a signed decimal integer.
    Int,
    /// `f`, `e`, `g`: a float.
    Float(Style),
    /// `c`: a complex number, `a + ib`, each part a float.
    Cmpx(Style),
}

impl Conv {
    /// The conversion a letter names.
    fn of(letter: u8) -> Option<Conv> {
        match letter {
            b'd' => Some(Conv::Int),
            b'f' => Some(Conv::Float(Style::Fixed)),
            b'e' => Some(Conv::Float(Style::Exp)),
            b'g' => Some(Conv::Float(Style::General)),
            b'c' => Some(Conv::Cmpx(Style::Fixed)),
            _ => None,
        }
    }

    /// The conversion a braced register prints with when it names none.
    fn default_for(file: RegFile) -> Option<Conv> {
        match file {
            RegFile::R => Some(Conv::Int),
            RegFile::F => Some(Conv::Float(Style::Fixed)),
            RegFile::Z => Some(Conv::Cmpx(Style::Fixed)),
            _ => None,
        }
    }

    /// The register file it prints from.
    fn file(self) -> RegFile {
        match self {
            Conv::Int => RegFile::R,
            Conv::Float(_) => RegFile::F,
            Conv::Cmpx(_) => RegFile::Z,
        }
    }

    /// Its letter, for errors.
    fn letter(self) -> char {
        match self {
            Conv::Int => 'd',
            Conv::Float(Style::Fixed) => 'f',
            Conv::Float(Style::Exp) => 'e',
            Conv::Float(Style::General) => 'g',
            Conv::Cmpx(_) => 'c',
        }
    }

    /// Whether a precision means anything to it.
    fn takes_precision(self) -> bool {
        self != Conv::Int
    }
}

/// A specifier: the register it prints, how, and to what precision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Spec {
    conv: Conv,
    reg: u8,
    precision: Option<usize>,
}

/// A piece of a format string: a byte to print as it is, or a specifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Piece {
    Byte(u8),
    Spec(Spec),
}

/// The text `fmt` prints in `ctx`. `fmt` is UTF-8.
pub fn render(ctx: &ExecutionContext, fmt: &[u8]) -> Result<String, CqamError> {
    let mut out = Vec::new();
    for piece in pieces(fmt)? {
        match piece {
            Piece::Byte(b) => out.push(b),
            Piece::Spec(spec) => out.extend_from_slice(value(ctx, spec)?.as_bytes()),
        }
    }
    // The string is UTF-8 and every specifier ASCII, so the text is too.
    Ok(String::from_utf8_lossy(&out).into_owned())
}

/// The registers `fmt`'s specifiers print; none if it has a bad one.
pub fn registers(fmt: &[u8]) -> Vec<(RegFile, u8)> {
    pieces(fmt)
        .unwrap_or_default()
        .into_iter()
        .filter_map(|piece| match piece {
            Piece::Byte(_) => None,
            Piece::Spec(spec) => Some((spec.conv.file(), spec.reg)),
        })
        .collect()
}

/// What `spec` prints in `ctx`.
fn value(ctx: &ExecutionContext, spec: Spec) -> Result<String, CqamError> {
    let past_the_end = |_| past_the_end(spec);
    Ok(match spec.conv {
        Conv::Int => ctx.iregs.get(spec.reg).map_err(past_the_end)?.to_string(),
        Conv::Float(style) => {
            format_part(ctx.fregs.get(spec.reg).map_err(past_the_end)?, style, spec.precision)
        }
        Conv::Cmpx(style) => {
            let C64(re, im) = ctx.zregs.get(spec.reg).map_err(past_the_end)?;
            complex(re, im, style, spec.precision)
        }
    })
}

/// The error for a specifier whose cursor ran past its file's end.
fn past_the_end(spec: Spec) -> CqamError {
    let file = match spec.conv.file() {
        RegFile::R => 'r',
        RegFile::F => 'f',
        _ => 'z',
    };
    CqamError::TypeMismatch {
        instruction: "ECALL PRINT_STR".to_string(),
        detail: format!(
            "a %{} would print {}{}, past the register file's end: a string prints at most \
             14 integers (r2-r15), 15 floats (f1-f15) and 16 complex numbers (z0-z15)",
            spec.conv.letter(),
            file,
            spec.reg
        ),
    }
}

/// The pieces of `fmt`, or the error for its first bad specifier.
fn pieces(fmt: &[u8]) -> Result<Vec<Piece>, CqamError> {
    // The next register of each file: r2, f1, z0 to begin with.
    let mut cursors = Cursors { r: 2, f: 1, z: 0 };
    let mut out = Vec::new();
    let mut i = 0;
    while i < fmt.len() {
        match (fmt[i], fmt.get(i + 1)) {
            (b'%', Some(b'%')) => {
                out.push(Piece::Byte(b'%'));
                i += 2;
            }
            (b'%', Some(_)) => {
                let mut scan = Scan { bytes: &fmt[i + 1..], pos: 0 };
                let spec =
                    specifier(&mut scan, &mut cursors).ok_or_else(|| unknown_specifier(fmt, i))?;
                out.push(Piece::Spec(spec));
                i += 1 + scan.pos;
            }
            (byte, _) => {
                out.push(Piece::Byte(byte));
                i += 1;
            }
        }
    }
    Ok(out)
}

/// The next register of each file.
struct Cursors {
    r: u8,
    f: u8,
    z: u8,
}

impl Cursors {
    /// The next register of `file`, and the cursor past it.
    fn next(&mut self, file: RegFile) -> u8 {
        let cursor = match file {
            RegFile::R => &mut self.r,
            RegFile::F => &mut self.f,
            _ => &mut self.z,
        };
        let reg = *cursor;
        *cursor = cursor.saturating_add(1);
        reg
    }
}

/// A position in the bytes after a `%`.
struct Scan<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl Scan<'_> {
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    /// Take `byte` if it comes next.
    fn eat(&mut self, byte: u8) -> bool {
        let next = self.peek() == Some(byte);
        self.pos += usize::from(next);
        next
    }

    /// One or two digits, if they come next.
    fn number(&mut self) -> Option<usize> {
        let start = self.pos;
        while self.pos < start + 2 && self.peek().is_some_and(|b| b.is_ascii_digit()) {
            self.pos += 1;
        }
        std::str::from_utf8(&self.bytes[start..self.pos]).ok()?.parse().ok()
    }

    /// A precision, `.` and one or two digits: `Some(None)` when there is
    /// none, and `None` for a `.` without digits.
    fn precision(&mut self) -> Option<Option<usize>> {
        if self.eat(b'.') { self.number().map(Some) } else { Some(None) }
    }

    /// The conversion letter, if one comes next.
    fn conversion(&mut self) -> Option<Conv> {
        let conv = Conv::of(self.peek()?)?;
        self.pos += 1;
        Some(conv)
    }
}

/// The specifier `scan` starts at, just after its `%`; `None` if it is
/// not one.
fn specifier(scan: &mut Scan, cursors: &mut Cursors) -> Option<Spec> {
    if scan.eat(b'{') {
        let file = match scan.peek()?.to_ascii_lowercase() {
            b'r' => RegFile::R,
            b'f' => RegFile::F,
            b'z' => RegFile::Z,
            _ => return None,
        };
        scan.pos += 1;
        let reg = u8::try_from(scan.number()?).ok().filter(|&r| r < 16)?;
        let (precision, conv) = if scan.eat(b':') {
            let precision = scan.precision()?;
            (precision, scan.conversion())
        } else {
            (None, None)
        };
        if !scan.eat(b'}') {
            return None;
        }
        // A complex register's parts print as `f`, `e` or `g` would.
        let conv = match (file, conv) {
            (RegFile::Z, Some(Conv::Float(style))) => Conv::Cmpx(style),
            (_, conv) => conv.or(Conv::default_for(file))?,
        };
        valid(Spec { conv, reg, precision }).filter(|spec| spec.conv.file() == file)
    } else {
        let precision = scan.precision()?;
        let conv = scan.conversion()?;
        valid(Spec { conv, reg: cursors.next(conv.file()), precision })
    }
}

/// `spec`, if its conversion takes the precision it has.
fn valid(spec: Spec) -> Option<Spec> {
    (spec.precision.is_none() || spec.conv.takes_precision()).then_some(spec)
}

/// The error for the bad specifier at byte `at` of `fmt`: shown as `%` and
/// the character after it, up to the first letter after a `.`, or up to
/// the `}` after a `{`.
fn unknown_specifier(fmt: &[u8], at: usize) -> CqamError {
    let rest = std::str::from_utf8(&fmt[at + 1..]).unwrap_or("");
    let upto = |end: Option<usize>, most: usize| -> String {
        rest[..end.map_or(rest.len(), |p| p + 1)].chars().take(most).collect()
    };
    let shown = if rest.starts_with('{') {
        upto(rest.find('}'), 12)
    } else if rest.starts_with('.') {
        upto(rest.find(|c: char| c.is_ascii_alphabetic()), 4)
    } else {
        rest.chars().take(1).collect()
    };
    CqamError::TypeMismatch {
        instruction: "ECALL PRINT_STR".to_string(),
        detail: format!(
            "unknown format specifier \"%{}\" at byte {} of the string (a % prints as %%)",
            shown.escape_debug(),
            at
        ),
    }
}

/// `v` in its shortest exact form, or with `precision` digits after the
/// point; a value that rounds to zero has no minus sign.
pub(crate) fn format_float(v: f64, precision: Option<usize>) -> String {
    match precision {
        Some(precision) => unsigned_zero(format!("{:.*}", precision, v)),
        None => format!("{}", v),
    }
}

/// `re + i im` or `re - i |im|`, each part as [`format_float`] gives it.
pub(crate) fn format_complex(re: f64, im: f64, precision: Option<usize>) -> String {
    complex(re, im, Style::Fixed, precision)
}

/// `re + i im` or `re - i |im|`, each part in `style`.
fn complex(re: f64, im: f64, style: Style, precision: Option<usize>) -> String {
    let magnitude = format_part(im.abs(), style, precision);
    let mantissa = magnitude.split('e').next().unwrap_or("");
    let negative = im < 0.0 && mantissa.bytes().any(|b| (b'1'..=b'9').contains(&b));
    let sign = if negative { '-' } else { '+' };
    format!("{} {} i{}", format_part(re, style, precision), sign, magnitude)
}

/// `v` in `style`, to `precision`.
fn format_part(v: f64, style: Style, precision: Option<usize>) -> String {
    match style {
        Style::Fixed => format_float(v, precision),
        Style::Exp => unsigned_zero(match precision {
            Some(precision) => format!("{:.*e}", precision, v),
            None => format!("{:e}", v),
        }),
        Style::General => format_general(v, precision),
    }
}

/// `v` as C's `%g` prints it: to `precision` significant digits (in its
/// shortest exact form when there is none), with an exponent when that
/// is below -4 or at least the precision (16 when there is none), and
/// without the zeros that end a fraction.
fn format_general(v: f64, precision: Option<usize>) -> String {
    if !v.is_finite() {
        return format!("{}", v);
    }
    let digits = precision.map(|p| p.max(1));
    let scientific = match digits {
        Some(p) => format!("{:.*e}", p - 1, v),
        None => format!("{:e}", v),
    };
    let (mantissa, exponent) = scientific.split_once('e').unwrap_or((&scientific, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let text = match digits {
        _ if exponent < -4 || exponent >= digits.map_or(16, |p| p as i32) => {
            format!("{}e{}", trim_zeros(mantissa), exponent)
        }
        Some(p) => {
            let decimals = (p as i32 - 1 - exponent).max(0) as usize;
            trim_zeros(&format!("{:.*}", decimals, v)).to_string()
        }
        None => format!("{}", v),
    };
    unsigned_zero(text)
}

/// `text` without the zeros that end its fraction, nor a `.` left last.
fn trim_zeros(text: &str) -> &str {
    if text.contains('.') { text.trim_end_matches('0').trim_end_matches('.') } else { text }
}

/// `text` without its minus sign when its digits (before any exponent)
/// are all zeros: a value that rounds to zero is not negative.
fn unsigned_zero(text: String) -> String {
    let zero = |magnitude: &str| {
        magnitude.split('e').next().is_some_and(|m| m.bytes().all(|b| b == b'0' || b == b'.'))
    };
    match text.strip_prefix('-') {
        Some(magnitude) if zero(magnitude) => magnitude.to_string(),
        _ => text,
    }
}
