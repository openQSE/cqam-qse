//! Histogram formatting for ECALL PRINT_HIST.

use cqam_core::register::HybridValue;
use cqam_core::shot::ShotHistogram;

/// Format an H register value as a human-readable histogram.
///
/// # Arguments
/// * `h_index` - H register index (0-7)
/// * `value` - The HybridValue to format
/// * `mode` - Visualization mode (0=table, 1=bar, 2=sorted-by-state, 3=top-k;
///   modes 4 and 5 are [`format_errors`] and [`format_comparison`])
/// * `top_k` - Number of top outcomes to show (mode 3 only)
/// * `num_qubits` - Qubit count: the fewest digits of a state label
/// * `exact` - Whether a distribution holds exact probabilities, or
///   frequencies measured on a QPU
pub fn format_histogram(
    h_index: u8,
    value: &HybridValue,
    mode: u32,
    top_k: u32,
    num_qubits: u8,
    exact: bool,
) -> String {
    match value {
        HybridValue::Empty => format!("H{}: (empty)", h_index),
        HybridValue::Int(k) => {
            let width = num_qubits as usize;
            format!("H{}: |{:0width$b}> (single sample)", h_index, *k as u64, width = width,)
        }
        HybridValue::Float(f) => format!("H{}: {:.6}", h_index, f),
        HybridValue::Dist(entries) => format_dist(h_index, entries, mode, top_k, num_qubits, exact),
        HybridValue::Hist(hist) => format_hist(h_index, hist, mode, top_k, num_qubits),
        HybridValue::DeviceDist(dist) => match dist.0.read() {
            Ok(entries) => format_dist(h_index, &entries, mode, top_k, num_qubits, exact),
            Err(e) => format!("H{}: (the device could not read it back: {})", h_index, e),
        },
    }
}

/// The digits of a table's state labels: the program's qubit count, or
/// more when an outcome needs more (that of a register `qtensor` widened),
/// so that every label in the table has as many.
fn label_width(num_qubits: u8, outcomes: impl Iterator<Item = u64>) -> usize {
    let widest = outcomes.max().map_or(0, |k| (u64::BITS - k.leading_zeros()) as usize);
    usize::from(num_qubits).max(widest)
}

fn format_dist(
    h_index: u8,
    entries: &[(u64, f64)],
    mode: u32,
    top_k: u32,
    num_qubits: u8,
    exact: bool,
) -> String {
    let width = label_width(num_qubits, entries.iter().map(|&(state, _)| state));
    let kind = if exact { "exact" } else { "measured" };
    let mut lines = Vec::new();

    // Sort entries
    let mut sorted: Vec<(u64, f64)> = entries.to_vec();
    match mode {
        2 => sorted.sort_by_key(|(state, _)| *state),
        _ => sorted.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)),
    }

    let total_outcomes = sorted.len();

    // Header
    lines.push(format!("H{} ({}, {} outcomes):", h_index, kind, total_outcomes));

    match mode {
        0 | 2 => {
            for &(state, prob) in &sorted {
                lines.push(format!("  |{:0width$b}> : {:.6}", state, prob, width = width,));
            }
        }
        1 => {
            let max_prob = sorted.iter().map(|(_, p)| *p).fold(0.0_f64, f64::max);
            let bar_max: usize = 50;
            for &(state, prob) in &sorted {
                let bar_len = if max_prob > 0.0 {
                    ((prob / max_prob) * bar_max as f64).round() as usize
                } else {
                    0
                };
                let bar: String = "\u{2588}".repeat(bar_len);
                let padding = " ".repeat(bar_max.saturating_sub(bar_len));
                lines.push(format!(
                    "  |{:0width$b}> {}{} {:.2}%",
                    state,
                    bar,
                    padding,
                    prob * 100.0,
                    width = width,
                ));
            }
        }
        3 => {
            let k = (top_k as usize).min(sorted.len());
            lines[0] = format!("H{} ({}, top {} of {}):", h_index, kind, k, total_outcomes);
            for &(state, prob) in sorted.iter().take(k) {
                lines.push(format!("  |{:0width$b}> : {:.6}", state, prob, width = width,));
            }
            if k < total_outcomes {
                let rest_prob: f64 = sorted.iter().skip(k).map(|(_, p)| p).sum();
                lines.push(format!(
                    "  ... {} more outcomes ({:.2}% total)",
                    total_outcomes - k,
                    rest_prob * 100.0,
                ));
            }
        }
        _ => {
            for &(state, prob) in &sorted {
                lines.push(format!("  |{:0width$b}> : {:.6}", state, prob, width = width,));
            }
        }
    }

    lines.join("\n")
}

fn format_hist(h_index: u8, hist: &ShotHistogram, mode: u32, top_k: u32, num_qubits: u8) -> String {
    let width = label_width(num_qubits, hist.counts.keys().copied());
    let total = hist.total_shots;
    let mut lines = Vec::new();

    // Sort entries
    let mut sorted: Vec<(u64, u32)> = hist.counts.iter().map(|(&s, &c)| (s, c)).collect();
    match mode {
        2 => sorted.sort_by_key(|(state, _)| *state),
        _ => sorted.sort_by_key(|&(_, count)| std::cmp::Reverse(count)),
    }

    let total_outcomes = sorted.len();

    // Header
    lines.push(format!("H{} ({} shots, {} outcomes):", h_index, total, total_outcomes,));

    match mode {
        0 | 2 => {
            for &(state, count) in &sorted {
                let pct = 100.0 * count as f64 / total as f64;
                lines.push(format!(
                    "  |{:0width$b}> : {:6} ({:6.2}%)",
                    state,
                    count,
                    pct,
                    width = width,
                ));
            }
        }
        1 => {
            let max_count = sorted.iter().map(|(_, c)| *c).max().unwrap_or(1);
            let bar_max: usize = 50;
            for &(state, count) in &sorted {
                let bar_len = if max_count > 0 {
                    ((count as f64 / max_count as f64) * bar_max as f64).round() as usize
                } else {
                    0
                };
                let bar: String = "\u{2588}".repeat(bar_len);
                let padding = " ".repeat(bar_max.saturating_sub(bar_len));
                let pct = 100.0 * count as f64 / total as f64;
                lines.push(format!(
                    "  |{:0width$b}> {}{} {:6.2}%",
                    state,
                    bar,
                    padding,
                    pct,
                    width = width,
                ));
            }
        }
        3 => {
            let k = (top_k as usize).min(sorted.len());
            lines[0] = format!("H{} ({} shots, top {} of {}):", h_index, total, k, total_outcomes,);
            for &(state, count) in sorted.iter().take(k) {
                let pct = 100.0 * count as f64 / total as f64;
                lines.push(format!(
                    "  |{:0width$b}> : {:6} ({:6.2}%)",
                    state,
                    count,
                    pct,
                    width = width,
                ));
            }
            if k < total_outcomes {
                let rest_count: u32 = sorted.iter().skip(k).map(|(_, c)| c).sum();
                let rest_pct = 100.0 * rest_count as f64 / total as f64;
                lines.push(format!(
                    "  ... {} more outcomes ({:.2}% total)",
                    total_outcomes - k,
                    rest_pct,
                ));
            }
        }
        _ => {
            for &(state, count) in &sorted {
                let pct = 100.0 * count as f64 / total as f64;
                lines.push(format!(
                    "  |{:0width$b}> : {:6} ({:6.2}%)",
                    state,
                    count,
                    pct,
                    width = width,
                ));
            }
        }
    }

    lines.join("\n")
}

/// How a distribution's probabilities were found, for a header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Source {
    /// Exact probabilities (a simulator's `qobserve`).
    Exact,
    /// Frequencies of a QPU's shots, whose number the value does not hold.
    Measured,
    /// Frequencies of this many shots (a shot histogram).
    Shots(u32),
}

impl Source {
    fn describe(self) -> String {
        match self {
            Source::Exact => "exact".to_string(),
            Source::Measured => "measured".to_string(),
            Source::Shots(n) => format!("{} shots", n),
        }
    }
}

/// The outcome probabilities `value` holds, by state, and how they were
/// found; an error for a value that holds no distribution.
fn probabilities(
    h_index: u8,
    value: &HybridValue,
    exact: bool,
) -> Result<(Vec<(u64, f64)>, Source), String> {
    match value {
        HybridValue::Dist(entries) => {
            let mut entries = entries.clone();
            entries.sort_by_key(|&(state, _)| state);
            Ok((entries, if exact { Source::Exact } else { Source::Measured }))
        }
        HybridValue::Hist(hist) => {
            let total = f64::from(hist.total_shots.max(1));
            let entries = hist.counts.iter().map(|(&k, &c)| (k, f64::from(c) / total)).collect();
            Ok((entries, Source::Shots(hist.total_shots)))
        }
        HybridValue::DeviceDist(dist) => {
            let mut entries = dist.0.read().map_err(|e| e.to_string())?;
            entries.sort_by_key(|&(state, _)| state);
            Ok((entries, if exact { Source::Exact } else { Source::Measured }))
        }
        HybridValue::Empty => Err(format!("H{} is empty: it holds no distribution", h_index)),
        HybridValue::Int(_) => {
            Err(format!("H{} holds a single sample, not a distribution", h_index))
        }
        HybridValue::Float(_) => Err(format!("H{} holds a float, not a distribution", h_index)),
    }
}

/// `print_hist` mode 4: each outcome's probability and its standard error,
/// sqrt(p(1 - p) / N), most probable first. A shot histogram holds its N;
/// a QPU's measured distribution does not, so `shots` gives it (the shots
/// the QPU ran, or the program's `r2`); an exact distribution's errors
/// are 0.
///
/// # Errors
///
/// For a value that holds no distribution, or a measured one with no
/// `shots` (a backend that did not report them).
pub fn format_errors(
    h_index: u8,
    value: &HybridValue,
    num_qubits: u8,
    exact: bool,
    shots: Option<u32>,
) -> Result<String, String> {
    let (mut entries, source) = probabilities(h_index, value, exact)?;
    let (source, n) = match (source, shots) {
        (Source::Exact, _) => (source, None),
        (Source::Shots(n), _) => (source, Some(n)),
        (Source::Measured, Some(n)) => (Source::Shots(n), Some(n)),
        (Source::Measured, None) => {
            return Err(format!(
                "H{} holds frequencies measured on a QPU, but not their shot count: \
                 give it in r2 for their standard errors",
                h_index
            ));
        }
    };
    entries.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let width = label_width(num_qubits, entries.iter().map(|&(state, _)| state));
    let mut lines =
        vec![format!("H{} ({}, {} outcomes):", h_index, source.describe(), entries.len())];
    for (state, p) in entries {
        let error = n.map_or(0.0, |n| (p * (1.0 - p) / f64::from(n.max(1))).sqrt());
        lines.push(format!("  |{:0width$b}> : {:.6} ± {:.6}", state, p, error, width = width));
    }
    Ok(lines.join("\n"))
}

/// `print_hist` mode 5: two values' probabilities side by side, by state,
/// with the second's minus the first's, and their total variation
/// distance, half the sum of the differences' sizes.
///
/// # Errors
///
/// For a value that holds no distribution.
pub fn format_comparison(
    (a_index, a): (u8, &HybridValue),
    (b_index, b): (u8, &HybridValue),
    num_qubits: u8,
    exact: bool,
) -> Result<String, String> {
    let (a_entries, a_source) = probabilities(a_index, a, exact)?;
    let (b_entries, b_source) = probabilities(b_index, b, exact)?;
    let mut states: Vec<u64> =
        a_entries.iter().chain(&b_entries).map(|&(state, _)| state).collect();
    states.sort_unstable();
    states.dedup();
    let p = |entries: &[(u64, f64)], state: u64| {
        entries.binary_search_by_key(&state, |&(k, _)| k).map_or(0.0, |i| entries[i].1)
    };
    let width = label_width(num_qubits, states.iter().copied());
    let mut lines = vec![format!(
        "H{} ({}) vs H{} ({}), {} outcomes:",
        a_index,
        a_source.describe(),
        b_index,
        b_source.describe(),
        states.len()
    )];
    let mut distance = 0.0;
    for state in states {
        let (pa, pb) = (p(&a_entries, state), p(&b_entries, state));
        distance += (pb - pa).abs() / 2.0;
        let diff = format!("{:+.6}", pb - pa).replace("-0.000000", "+0.000000");
        lines.push(format!(
            "  |{:0width$b}> : {:.6}  {:.6}  {}",
            state,
            pa,
            pb,
            diff,
            width = width
        ));
    }
    lines.push(format!("  total variation distance: {:.6}", distance));
    Ok(lines.join("\n"))
}
