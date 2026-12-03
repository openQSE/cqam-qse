//! Section and pragma parsers for `.data`, `.shared`, `.private`, and `#!` directives.
//!
//! Also contains data directive helpers (`.ascii`, `.i64`, `.f64`, `.c64`).
//! `@` references are resolved in `symbols`.

use super::helpers::{strip_comments, strip_prefix_ignore_case};
use super::symbols::split_plain_label;
use super::types::{DataSection, PrivateSection, ProgramMetadata, SharedSection};
use crate::constants::CMEM_SIZE;
use crate::error::CqamError;

/// Parse `.data` section lines into a [`DataSection`].
///
/// Supported directives:
///   - `label:` — names the next allocation (must precede a data directive)
///   - `.ascii "string"` — stores one ASCII byte per cell, NUL-terminated
///   - `.asciiz "string"` — alias for `.ascii`
///   - `.i64 val1, val2, ...` — stores literal i64 values
///   - `.f64 val1, val2, ...` — stores f64 values bit-cast to i64
///   - `.c64 z1, z2, ...` — stores complex values (aJb format), 2 cells each;
///     a trailing comma continues on the next line
pub(crate) fn parse_data_section(
    lines: &[(usize, &str)],
    subst: &Subst,
) -> Result<DataSection, CqamError> {
    parse_data_cells(lines, subst).map(|(ds, _)| ds)
}

/// Resolves the `@` references in one data line, given the section parsed so
/// far (so a directive can use the labels defined above it).
pub(crate) type Subst<'a> = dyn Fn(&str, usize, &DataSection) -> Result<String, CqamError> + 'a;

/// Parse data directives into a flat cell vector starting at address 0
/// (`.org` zero-fills up to its address). Also returns the address of the
/// first data directive, i.e. where the data begins after any leading `.org`.
fn parse_data_cells(
    lines: &[(usize, &str)],
    subst: &Subst,
) -> Result<(DataSection, Option<usize>), CqamError> {
    let mut ds = DataSection::default();
    let mut first_data_addr: Option<usize> = None;
    let mut pending_label: Option<(String, usize)> = None; // (name, line_num)

    let mut i = 0;
    while i < lines.len() {
        let (line_num, raw_line) = lines[i];
        i += 1;
        let resolved = subst(raw_line, line_num, &ds)?;
        let mut line = strip_comments(&resolved).trim();
        if line.is_empty() {
            continue;
        }

        // `name: .directive` on one line: the label, then the directive.
        let mut same_line_label = None;
        if let Some((name, rest)) = split_plain_label(line)
            && rest.starts_with('.')
        {
            same_line_label = Some(name);
            line = rest;
        }

        // Label definition: `name:`
        if let Some(name) = same_line_label.or_else(|| {
            (!line.starts_with('.') && line.ends_with(':')).then(|| line[..line.len() - 1].trim())
        }) {
            if name.is_empty() {
                return Err(CqamError::ParseError {
                    line: line_num,
                    message: ".data label requires a name".to_string(),
                });
            }
            if ds.labels.contains_key(name) {
                return Err(CqamError::ParseError {
                    line: line_num,
                    message: format!("duplicate .data label '{}'", name),
                });
            }
            pending_label = Some((name.to_string(), line_num));
            if same_line_label.is_none() {
                continue;
            }
        }

        // Data directives
        let cells_before = ds.cells.len();
        let mut logical_count: Option<u16> = None;

        if let Some(rest) = strip_prefix_ignore_case(line, ".org") {
            // .org N — advance allocation pointer to address N
            let rest = rest.trim();
            let addr: usize = rest.parse().map_err(|_| CqamError::ParseError {
                line: line_num,
                message: format!(".org: invalid address '{}'", rest),
            })?;
            if addr < ds.cells.len() {
                return Err(CqamError::ParseError {
                    line: line_num,
                    message: format!(".org {} is below current position {}", addr, ds.cells.len()),
                });
            }
            // Checked before the zero fill allocates anything.
            if addr > CMEM_SIZE {
                return Err(CqamError::ParseError {
                    line: line_num,
                    message: format!(".org {} is past the end of CMEM ({} cells)", addr, CMEM_SIZE),
                });
            }
            ds.cells.resize(addr, 0);
            continue;
        }

        first_data_addr.get_or_insert(cells_before);

        if let Some(rest) = strip_prefix_ignore_case(line, ".ascii") {
            parse_ascii_directive(rest.trim_start_matches(['z', 'Z']), line_num, &mut ds.cells)?;
        } else if let Some(rest) = strip_prefix_ignore_case(line, ".i64") {
            // .i64 supports continuation: trailing ',' continues on the next line.
            let mut combined = rest.to_string();
            while combined.trim_end().ends_with(',') && i < lines.len() {
                let (next_num, next_raw) = lines[i];
                let next_resolved = subst(next_raw, next_num, &ds)?;
                let next = strip_comments(&next_resolved).trim();
                if next.is_empty() {
                    i += 1;
                    continue;
                }
                if next.starts_with('.') || next.ends_with(':') || split_plain_label(next).is_some()
                {
                    break;
                }
                i += 1;
                combined.push_str(", ");
                combined.push_str(next);
            }
            parse_i64_directive(&combined, line_num, &mut ds.cells)?;
        } else if let Some(rest) = strip_prefix_ignore_case(line, ".f64") {
            // .f64 supports continuation: trailing ',' continues on the next line.
            let mut combined = rest.to_string();
            while combined.trim_end().ends_with(',') && i < lines.len() {
                let (next_num, next_raw) = lines[i];
                let next_resolved = subst(next_raw, next_num, &ds)?;
                let next = strip_comments(&next_resolved).trim();
                if next.is_empty() {
                    i += 1;
                    continue;
                }
                if next.starts_with('.') || next.ends_with(':') || split_plain_label(next).is_some()
                {
                    break;
                }
                i += 1;
                combined.push_str(", ");
                combined.push_str(next);
            }
            parse_f64_directive(&combined, line_num, &mut ds.cells)?;
        } else if let Some(rest) = strip_prefix_ignore_case(line, ".c64") {
            // .c64 supports continuation: if a line ends with ',', the next
            // non-empty, non-comment line is a continuation of the same directive.
            let mut combined = rest.to_string();
            while combined.trim_end().ends_with(',') && i < lines.len() {
                let (next_num, next_raw) = lines[i];
                let next_resolved = subst(next_raw, next_num, &ds)?;
                let next = strip_comments(&next_resolved).trim();
                if next.is_empty() {
                    i += 1;
                    continue;
                }
                // Stop if next line is a label or another directive
                if next.starts_with('.') || next.ends_with(':') || split_plain_label(next).is_some()
                {
                    break;
                }
                i += 1;
                combined.push_str(", ");
                combined.push_str(next);
            }
            let n = parse_c64_directive(&combined, line_num, &mut ds.cells)?;
            logical_count = Some(n as u16);
        } else if let Some(rest) = strip_prefix_ignore_case(line, ".qstate") {
            // .qstate re_alpha, im_alpha, re_beta, im_beta
            // Produces exactly 4 CMEM cells. Validates normalization at assembly time.
            let tokens: Vec<&str> =
                rest.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()).collect();
            if tokens.len() != 4 {
                return Err(CqamError::ParseError {
                    line: line_num,
                    message: format!(
                        ".qstate requires exactly 4 values (re_a, im_a, re_b, im_b), got {}",
                        tokens.len()
                    ),
                });
            }
            let vals: Vec<f64> = tokens
                .iter()
                .enumerate()
                .map(|(j, t)| {
                    t.parse::<f64>().map_err(|_| CqamError::ParseError {
                        line: line_num,
                        message: format!(".qstate: invalid float '{}' at position {}", t, j),
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            let (re_a, im_a, re_b, im_b) = (vals[0], vals[1], vals[2], vals[3]);
            let norm_sq = re_a * re_a + im_a * im_a + re_b * re_b + im_b * im_b;
            if (norm_sq - 1.0).abs() > 1e-10 {
                return Err(CqamError::ParseError {
                    line: line_num,
                    message: format!(
                        ".qstate: amplitudes not normalized (|alpha|^2 + |beta|^2 = {:.12}, expected 1.0)",
                        norm_sq
                    ),
                });
            }
            ds.cells.push(re_a.to_bits() as i64);
            ds.cells.push(im_a.to_bits() as i64);
            ds.cells.push(re_b.to_bits() as i64);
            ds.cells.push(im_b.to_bits() as i64);
        } else {
            return Err(CqamError::ParseError {
                line: line_num,
                message: format!("unknown .data directive: {}", line),
            });
        }

        // CMEM addresses are 0..CMEM_SIZE; nothing may lie past its end.
        if ds.cells.len() > CMEM_SIZE {
            return Err(CqamError::ParseError {
                line: line_num,
                message: format!(
                    "data at addresses {}..{} runs past the end of CMEM ({} cells)",
                    cells_before,
                    ds.cells.len(),
                    CMEM_SIZE
                ),
            });
        }

        // Register the pending label at this base address
        if let Some((name, _)) = pending_label.take() {
            let len = ds.cells.len() - cells_before;
            let (Ok(base_addr), Ok(count)) = (
                u16::try_from(cells_before),
                u16::try_from(logical_count.map_or(len, usize::from)),
            ) else {
                return Err(CqamError::ParseError {
                    line: line_num,
                    message: format!(
                        "label '{}' at address {} with {} cells does not fit 16-bit CMEM addresses",
                        name, cells_before, len
                    ),
                });
            };
            ds.labels.insert(name, (base_addr, count));
        }
    }

    if let Some((name, ln)) = pending_label {
        return Err(CqamError::ParseError {
            line: ln,
            message: format!(".data label '{}' has no data directive", name),
        });
    }

    Ok((ds, first_data_addr))
}

/// Parse `.ascii "..."` — one ASCII byte per cell, auto NUL-terminated.
fn parse_ascii_directive(
    rest: &str,
    line_num: usize,
    cells: &mut Vec<i64>,
) -> Result<(), CqamError> {
    let rest = rest.trim();
    if !rest.starts_with('"') || !rest.ends_with('"') || rest.len() < 2 {
        return Err(CqamError::ParseError {
            line: line_num,
            message: ".ascii requires a quoted string".to_string(),
        });
    }
    let inner = &rest[1..rest.len() - 1];
    let mut chars = inner.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next() {
                Some('n') => cells.push(10),  // newline
                Some('t') => cells.push(9),   // tab
                Some('\\') => cells.push(92), // backslash
                Some('"') => cells.push(34),  // quote
                Some('0') => cells.push(0),   // NUL
                Some(c) => {
                    return Err(CqamError::ParseError {
                        line: line_num,
                        message: format!("unknown escape '\\{}'", c),
                    });
                }
                None => {
                    return Err(CqamError::ParseError {
                        line: line_num,
                        message: "trailing backslash in string".to_string(),
                    });
                }
            }
        } else {
            cells.push(ch as i64);
        }
    }
    // NUL terminator (so PRINT_STR can also detect end by zero)
    cells.push(0);
    Ok(())
}

/// Parse `.i64 val1, val2, ...`
fn parse_i64_directive(rest: &str, line_num: usize, cells: &mut Vec<i64>) -> Result<(), CqamError> {
    for tok in rest.split(',') {
        let tok = tok.trim();
        if tok.is_empty() {
            continue;
        }
        let val: i64 = tok.parse().map_err(|_| CqamError::ParseError {
            line: line_num,
            message: format!(".i64: invalid integer '{}'", tok),
        })?;
        cells.push(val);
    }
    Ok(())
}

/// Parse `.f64 val1, val2, ...` — stores f64 bit-patterns as i64.
fn parse_f64_directive(rest: &str, line_num: usize, cells: &mut Vec<i64>) -> Result<(), CqamError> {
    for tok in rest.split(',') {
        let tok = tok.trim();
        if tok.is_empty() {
            continue;
        }
        let val: f64 = tok.parse().map_err(|_| CqamError::ParseError {
            line: line_num,
            message: format!(".f64: invalid float '{}'", tok),
        })?;
        cells.push(val.to_bits() as i64);
    }
    Ok(())
}

/// Parse a single complex literal in `aJb` format into (re, im).
fn parse_complex_literal(tok: &str, line_num: usize) -> Result<(f64, f64), CqamError> {
    let pos = tok.find(['j', 'J']).ok_or_else(|| CqamError::ParseError {
        line: line_num,
        message: format!(".c64: missing 'J' separator in complex literal '{}'", tok),
    })?;
    let re_str = &tok[..pos];
    let im_str = &tok[pos + 1..];
    if re_str.is_empty() {
        return Err(CqamError::ParseError {
            line: line_num,
            message: format!(".c64: missing real part in complex literal '{}'", tok),
        });
    }
    if im_str.is_empty() {
        return Err(CqamError::ParseError {
            line: line_num,
            message: format!(".c64: missing imaginary part in complex literal '{}'", tok),
        });
    }
    let re: f64 = re_str.parse().map_err(|_| CqamError::ParseError {
        line: line_num,
        message: format!(".c64: invalid real part '{}' in '{}'", re_str, tok),
    })?;
    let im: f64 = im_str.parse().map_err(|_| CqamError::ParseError {
        line: line_num,
        message: format!(".c64: invalid imaginary part '{}' in '{}'", im_str, tok),
    })?;
    Ok((re, im))
}

/// Parse `.c64 z1, z2, ...` — stores complex values (aJb format) as pairs of
/// f64 bit-patterns. Returns the number of complex values parsed (NOT the
/// number of cells, which is 2x that).
fn parse_c64_directive(
    rest: &str,
    line_num: usize,
    cells: &mut Vec<i64>,
) -> Result<usize, CqamError> {
    let mut value_count = 0;
    for tok in rest.split(',') {
        let tok = tok.trim();
        if tok.is_empty() {
            continue;
        }
        let (re, im) = parse_complex_literal(tok, line_num)?;
        cells.push(re.to_bits() as i64);
        cells.push(im.to_bits() as i64);
        value_count += 1;
    }
    Ok(value_count)
}

/// Parse `.shared` section lines into a [`SharedSection`].
///
/// Reuses the same directive syntax as `.data` (labels, `.org`, `.i64`, etc.).
/// A leading `.org N` sets the region's base address to N; its cells start
/// there rather than being zero-padded from address 0, so the region does not
/// overlap (and, when preloaded, overwrite) memory below it such as `.data`.
/// A later `.org` reserves zero-filled cells inside the region. Labels keep
/// their absolute CMEM addresses.
pub(crate) fn parse_shared_section(
    lines: &[(usize, &str)],
    subst: &Subst,
) -> Result<SharedSection, CqamError> {
    if lines.is_empty() {
        return Ok(SharedSection::default());
    }
    let (mut ds, first_data_addr) = parse_data_cells(lines, subst)?;
    // No data at all (only `.org`): an empty region at the final position.
    let base = first_data_addr.unwrap_or(ds.cells.len());
    let base = u16::try_from(base).map_err(|_| CqamError::ParseError {
        line: lines[0].0,
        message: format!(".shared base address {} exceeds CMEM", base),
    })?;
    ds.cells.drain(..base as usize);
    Ok(SharedSection { base, cells: ds.cells, labels: ds.labels })
}

/// Parse `.private` section lines into a [`PrivateSection`].
///
/// Supported directives:
///   - `.size N` — per-thread private memory size in cells
pub(crate) fn parse_private_section(lines: &[(usize, &str)]) -> Result<PrivateSection, CqamError> {
    let mut ps = PrivateSection::default();

    for &(line_num, raw_line) in lines {
        let line = strip_comments(raw_line).trim();
        if line.is_empty() {
            continue;
        }

        if let Some(rest) = strip_prefix_ignore_case(line, ".size") {
            let rest = rest.trim();
            let n: u16 = rest.parse().map_err(|_| CqamError::ParseError {
                line: line_num,
                message: format!(".size: invalid value '{}'", rest),
            })?;
            ps.size = n;
        } else {
            return Err(CqamError::ParseError {
                line: line_num,
                message: format!("unknown .private directive: {}", line),
            });
        }
    }

    Ok(ps)
}

/// Parse a single pragma line (without the `#!` prefix).
///
/// Returns Ok(()) and updates metadata, or Err on malformed pragma.
pub(crate) fn parse_pragma(
    line: &str,
    line_num: usize,
    metadata: &mut ProgramMetadata,
) -> Result<(), CqamError> {
    let tokens: Vec<&str> = line.split_whitespace().collect();
    if tokens.is_empty() {
        // Empty pragma -- ignore
        return Ok(());
    }

    match tokens[0].to_ascii_lowercase().as_str() {
        "qubits" => {
            if tokens.len() < 2 {
                return Err(CqamError::ParseError {
                    line: line_num,
                    message: "#! qubits requires a number".to_string(),
                });
            }
            let n: u8 = tokens[1].parse().map_err(|_| CqamError::ParseError {
                line: line_num,
                message: format!("#! qubits value must be a number, got '{}'", tokens[1]),
            })?;
            if n == 0 || n > 16 {
                return Err(CqamError::ParseError {
                    line: line_num,
                    message: format!("#! qubits must be 1..16, got {}", n),
                });
            }
            metadata.qubits = Some(n);
        }
        "threads" => {
            if tokens.len() < 2 {
                return Err(CqamError::ParseError {
                    line: line_num,
                    message: "#! threads requires a number".to_string(),
                });
            }
            let n: u16 = tokens[1].parse().map_err(|_| CqamError::ParseError {
                line: line_num,
                message: format!("#! threads value must be a number, got '{}'", tokens[1]),
            })?;
            if n == 0 || n > 256 {
                return Err(CqamError::ParseError {
                    line: line_num,
                    message: format!("#! threads must be 1..256, got {}", n),
                });
            }
            metadata.threads = Some(n);
        }
        _ => {
            // Unknown pragma -- ignore for forward compatibility
        }
    }
    Ok(())
}
