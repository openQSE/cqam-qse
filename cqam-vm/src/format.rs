//! `print_str`'s format strings: text, and specifiers that print registers.
//!
//! A specifier takes its register from a cursor, or names it in braces.
//! `%d` prints the next of r2, r3, ...; `%f` of f1, f2, ...; `%c` of z0,
//! z1, ...; and `%{r7}`, `%{f3:.4}` or `%{z0:c}` print the register they
//! name, moving no cursor. `%e` prints a float with an exponent, and `%g`
//! in the shorter of the two forms; a braced complex register takes them
//! too (`%{z0:.3e}`). `%.Nf`, `%.Ne` and `%.Nc` print N digits after the
//! point, `%.Ng` N significant digits. Flags and a width come before the
//! precision: `-` aligns left, `+` signs positive numbers, `0` pads with
//! zeros after the sign, and a width of one or two digits pads with
//! spaces (`%-8d`, `%+08.3f`, `%{r7:6}`). `%b` prints an integer in
//! binary, at least the qubit count's digits, and `%x` in hex; their
//! precision is the fewest digits. A precision `.*` is the next integer
//! argument's value. `%s` prints the NUL-terminated string at the CMEM
//! address an integer register holds, to at most its precision's
//! characters; `%#s` prints a byte that is not part of valid UTF-8 as
//! `\xNN` where `%s` stops the program, and a backslash as `\\`. `%%` is
//! a `%`, and a `%` that ends the string prints as it is; any other `%` is
//! an error.

use cqam_core::complex::C64;
use cqam_core::constants::CMEM_SIZE;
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
    /// `b`: an integer in binary, its 64 bits two's complement.
    Bin,
    /// `x`: an integer in hex, its 64 bits two's complement.
    Hex,
    /// `s`: the NUL-terminated string at the address an integer holds.
    Str,
    /// `f`, `e`, `g`: a float.
    Float(Style),
    /// `c` or `z`: a complex number, `a + ib`, each part a float.
    Cmpx(Style),
}

impl Conv {
    /// The conversion a letter names.
    fn of(letter: u8) -> Option<Conv> {
        match letter {
            b'd' => Some(Conv::Int),
            b'b' => Some(Conv::Bin),
            b'x' => Some(Conv::Hex),
            b's' => Some(Conv::Str),
            b'f' => Some(Conv::Float(Style::Fixed)),
            b'e' => Some(Conv::Float(Style::Exp)),
            b'g' => Some(Conv::Float(Style::General)),
            // `z` reads better to those who know C, where `c` is a character.
            b'c' | b'z' => Some(Conv::Cmpx(Style::Fixed)),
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
            Conv::Int | Conv::Bin | Conv::Hex | Conv::Str => RegFile::R,
            Conv::Float(_) => RegFile::F,
            Conv::Cmpx(_) => RegFile::Z,
        }
    }

    /// Its letter, for errors.
    fn letter(self) -> char {
        match self {
            Conv::Int => 'd',
            Conv::Bin => 'b',
            Conv::Hex => 'x',
            Conv::Str => 's',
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

    /// Whether it prints a signed number, for `+`.
    fn signed(self) -> bool {
        !matches!(self, Conv::Bin | Conv::Hex | Conv::Str)
    }

    /// Whether it prints one number, for `0`.
    fn pads_with_zeros(self) -> bool {
        !matches!(self, Conv::Cmpx(_) | Conv::Str)
    }

    /// Whether it has an alternate form, for `#`: `%#s` escapes the bytes
    /// that are not UTF-8.
    fn has_alternate_form(self) -> bool {
        self == Conv::Str
    }
}

/// A specifier's flags: `-`, `+`, `0` and `#`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
struct Flags {
    left: bool,
    plus: bool,
    zero: bool,
    alternate: bool,
}

/// A precision: digits written in the string, or `.*`, an integer
/// register's value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Precision {
    Digits(usize),
    Reg(u8),
}

/// A specifier: the register it prints, how, and laid out how.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Spec {
    conv: Conv,
    reg: u8,
    flags: Flags,
    width: usize,
    precision: Option<Precision>,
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
            Piece::Spec(spec) => {
                out.extend_from_slice(laid_out(value(ctx, spec)?, spec).as_bytes())
            }
        }
    }
    // The string is UTF-8, and so is everything a specifier prints.
    Ok(String::from_utf8_lossy(&out).into_owned())
}

/// The registers `fmt`'s specifiers read; none if it has a bad one.
pub fn registers(fmt: &[u8]) -> Vec<(RegFile, u8)> {
    let mut regs = Vec::new();
    for piece in pieces(fmt).unwrap_or_default() {
        if let Piece::Spec(spec) = piece {
            if let Some(Precision::Reg(r)) = spec.precision {
                regs.push((RegFile::R, r));
            }
            regs.push((spec.conv.file(), spec.reg));
        }
    }
    regs
}

/// The CMEM cells `fmt`'s `%s` specifiers read in `ctx`: each string's
/// address and its cells, its NUL included. A string `%s` would refuse
/// (outside CMEM, no NUL) is left out.
pub fn strings(ctx: &ExecutionContext, fmt: &[u8]) -> Vec<(u32, u32)> {
    pieces(fmt)
        .unwrap_or_default()
        .into_iter()
        .filter_map(|piece| match piece {
            Piece::Spec(spec) if spec.conv == Conv::Str => {
                string_extent(ctx, ctx.iregs.get(spec.reg).ok()?)
            }
            _ => None,
        })
        .collect()
}

/// The string at CMEM address `addr`: its address and its cells, its NUL
/// included; `None` if `addr` is outside CMEM or no NUL follows it.
fn string_extent(ctx: &ExecutionContext, addr: i64) -> Option<(u32, u32)> {
    let start = u32::try_from(addr).ok().filter(|&a| (a as usize) < CMEM_SIZE)?;
    let nul = (start..CMEM_SIZE as u32).find(|&a| ctx.cmem_load(a) == 0)?;
    Some((start, nul - start + 1))
}

/// The NUL-terminated string `%s` prints from CMEM address `addr`, to at
/// most `most` characters. With `escape` (`%#s`) a byte that is not
/// part of valid UTF-8 is a character of its own, `\xNN`, and a backslash
/// is `\\`, so an escape cannot be mistaken for text; without, such a byte
/// is an error.
fn string_at(
    ctx: &ExecutionContext,
    addr: i64,
    escape: bool,
    most: Option<usize>,
) -> Result<String, CqamError> {
    let error = |detail: String| CqamError::TypeMismatch {
        instruction: "ECALL PRINT_STR".to_string(),
        detail,
    };
    if !(0..CMEM_SIZE as i64).contains(&addr) {
        return Err(error(format!("a %s string's address {} is outside CMEM", addr)));
    }
    let (start, cells) = string_extent(ctx, addr)
        .ok_or_else(|| error(format!("the %s string at {} has no NUL before CMEM's end", addr)))?;
    let bytes = (start..start + cells - 1)
        .map(|a| {
            let cell = ctx.cmem_load(a);
            u8::try_from(cell)
                .map_err(|_| error(format!("CMEM[{}] holds {}, not a byte of a string", a, cell)))
        })
        .collect::<Result<Vec<u8>, _>>()?;
    let most = most.unwrap_or(usize::MAX);
    if !escape {
        let text = String::from_utf8(bytes).map_err(|e| {
            let at = addr + e.utf8_error().valid_up_to() as i64;
            error(format!(
                "the %s string at {} is not UTF-8 from CMEM[{}] (%#s prints such bytes as \\xNN)",
                addr, at
            ))
        })?;
        return Ok(text.chars().take(most).collect());
    }
    let mut text = String::new();
    let characters = bytes.utf8_chunks().flat_map(|chunk| {
        let valid = chunk.valid().chars().map(Ok);
        valid.chain(chunk.invalid().iter().map(|&b| Err(b)))
    });
    for character in characters.take(most) {
        match character {
            Ok('\\') => text.push_str("\\\\"),
            Ok(c) => text.push(c),
            Err(b) => text.push_str(&format!("\\x{:02X}", b)),
        }
    }
    Ok(text)
}

/// What `spec` prints in `ctx`.
fn value(ctx: &ExecutionContext, spec: Spec) -> Result<String, CqamError> {
    let what = format!("%{}", spec.conv.letter());
    let past_the_end = |_| past_the_end(&what, spec.conv.file(), spec.reg);
    let precision = match spec.precision {
        None => None,
        Some(Precision::Digits(n)) => Some(n),
        Some(Precision::Reg(r)) => Some(precision_in(ctx, r)?),
    };
    Ok(match spec.conv {
        Conv::Int => ctx.iregs.get(spec.reg).map_err(past_the_end)?.to_string(),
        Conv::Str => {
            let addr = ctx.iregs.get(spec.reg).map_err(past_the_end)?;
            string_at(ctx, addr, spec.flags.alternate, precision)?
        }
        Conv::Bin | Conv::Hex => {
            // An integer's 64 bits, two's complement for a negative one.
            let bits = ctx.iregs.get(spec.reg).map_err(past_the_end)? as u64;
            if spec.conv == Conv::Bin {
                let qubits = usize::from(ctx.config.default_qubits.max(1));
                format!("{:0digits$b}", bits, digits = precision.unwrap_or(qubits))
            } else {
                format!("{:0digits$x}", bits, digits = precision.unwrap_or(1))
            }
        }
        Conv::Float(style) => {
            format_part(ctx.fregs.get(spec.reg).map_err(past_the_end)?, style, precision)
        }
        Conv::Cmpx(style) => {
            let C64(re, im) = ctx.zregs.get(spec.reg).map_err(past_the_end)?;
            complex(re, im, style, precision)
        }
    })
}

/// The precision a `.*` reads from integer register `r`: 0 to 99.
fn precision_in(ctx: &ExecutionContext, r: u8) -> Result<usize, CqamError> {
    let v = ctx.iregs.get(r).map_err(|_| past_the_end(".*", RegFile::R, r))?;
    usize::try_from(v).ok().filter(|&n| n <= 99).ok_or_else(|| CqamError::TypeMismatch {
        instruction: "ECALL PRINT_STR".to_string(),
        detail: format!("a .* precision of {} (r{}) is not 0-99", v, r),
    })
}

/// `text` with `spec`'s sign and padding. The width counts characters.
fn laid_out(mut text: String, spec: Spec) -> String {
    if spec.flags.plus && !text.starts_with('-') {
        text.insert(0, '+');
    }
    let fill = spec.width.saturating_sub(text.chars().count());
    let signed = text.starts_with(['+', '-']);
    let digits = text[usize::from(signed)..].starts_with(|c: char| c.is_ascii_digit());
    if fill == 0 {
        text
    } else if spec.flags.left {
        text + &" ".repeat(fill)
    } else if spec.flags.zero && digits {
        text.insert_str(usize::from(signed), &"0".repeat(fill));
        text
    } else {
        " ".repeat(fill) + &text
    }
}

/// The error for `what` (a specifier, or a `.*`), whose cursor ran past
/// its file's end to register `reg`.
fn past_the_end(what: &str, file: RegFile, reg: u8) -> CqamError {
    let file = match file {
        RegFile::R => 'r',
        RegFile::F => 'f',
        _ => 'z',
    };
    CqamError::TypeMismatch {
        instruction: "ECALL PRINT_STR".to_string(),
        detail: format!(
            "a {} would print {}{}, past the register file's end: a string prints at most \
             14 integers (r2-r15), 15 floats (f1-f15) and 16 complex numbers (z0-z15)",
            what, file, reg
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

    /// A precision, `.` and one or two digits or `*` (the next integer
    /// argument): `Some(None)` when there is none, and `None` for a `.`
    /// without either.
    fn precision(&mut self, cursors: &mut Cursors) -> Option<Option<Precision>> {
        if !self.eat(b'.') {
            Some(None)
        } else if self.eat(b'*') {
            Some(Some(Precision::Reg(cursors.next(RegFile::R))))
        } else {
            self.number().map(|n| Some(Precision::Digits(n)))
        }
    }

    /// The flags, width and precision that come next.
    fn layout(&mut self, cursors: &mut Cursors) -> Option<(Flags, usize, Option<Precision>)> {
        let mut flags = Flags::default();
        loop {
            match self.peek() {
                Some(b'-') => flags.left = true,
                Some(b'+') => flags.plus = true,
                Some(b'0') => flags.zero = true,
                Some(b'#') => flags.alternate = true,
                _ => break,
            }
            self.pos += 1;
        }
        let width = self.number().unwrap_or(0);
        Some((flags, width, self.precision(cursors)?))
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
        let ((flags, width, precision), conv) = if scan.eat(b':') {
            let layout = scan.layout(cursors)?;
            (layout, scan.conversion())
        } else {
            ((Flags::default(), 0, None), None)
        };
        if !scan.eat(b'}') {
            return None;
        }
        // A complex register's parts print as `f`, `e` or `g` would.
        let conv = match (file, conv) {
            (RegFile::Z, Some(Conv::Float(style))) => Conv::Cmpx(style),
            (_, conv) => conv.or(Conv::default_for(file))?,
        };
        valid(Spec { conv, reg, flags, width, precision }).filter(|spec| spec.conv.file() == file)
    } else {
        let (flags, width, precision) = scan.layout(cursors)?;
        let conv = scan.conversion()?;
        valid(Spec { conv, reg: cursors.next(conv.file()), flags, width, precision })
    }
}

/// `spec`, if its conversion takes the precision and flags it has.
fn valid(spec: Spec) -> Option<Spec> {
    let conv = spec.conv;
    let precision = spec.precision.is_none() || conv.takes_precision();
    let plus = !spec.flags.plus || conv.signed();
    let zero = !spec.flags.zero || conv.pads_with_zeros();
    let alternate = !spec.flags.alternate || conv.has_alternate_form();
    (precision && plus && zero && alternate).then_some(spec)
}

/// The error for the bad specifier at byte `at` of `fmt`: shown as `%` and
/// the character after it, up to the first letter after flags, a width or
/// a precision, or up to the `}` after a `{`.
fn unknown_specifier(fmt: &[u8], at: usize) -> CqamError {
    let rest = std::str::from_utf8(&fmt[at + 1..]).unwrap_or("");
    let upto = |end: Option<usize>, most: usize| -> String {
        rest[..end.map_or(rest.len(), |p| p + 1)].chars().take(most).collect()
    };
    let shown = if rest.starts_with('{') {
        upto(rest.find('}'), 12)
    } else if rest.starts_with(|c: char| "-+#.*".contains(c) || c.is_ascii_digit()) {
        upto(rest.find(|c: char| c.is_ascii_alphabetic()), 8)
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

/// `v` to six significant digits, as `%.6g` prints it.
pub(crate) fn significant(v: f64) -> String {
    format_general(v, Some(6))
}

/// An amplitude `z` as `%.6g` would print its parts: `0.707107 + i0`.
pub(crate) fn amplitude(C64(re, im): C64) -> String {
    complex(re, im, Style::General, Some(6))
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
