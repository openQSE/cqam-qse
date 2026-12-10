//! `print_hist`'s text: state labels.

use cqam_core::register::HybridValue;
use cqam_core::shot::ShotHistogram;
use cqam_vm::histogram_fmt::{format_comparison, format_errors, format_histogram};

/// The `|...>` labels of `text`, in order.
fn labels(text: &str) -> Vec<&str> {
    text.lines().filter_map(|l| Some(&l[l.find('|')?..=l.find('>')?])).collect()
}

#[test]
fn a_table_labels_every_state_with_as_many_digits() {
    // A 4-qubit register (qtensor of 2 and 2, say) in a 3-qubit program.
    let dist = HybridValue::Dist(vec![(0, 0.25), (3, 0.25), (8, 0.25), (12, 0.25)]);
    let mut hist = ShotHistogram::new(4);
    for outcome in [0, 3, 8, 12] {
        hist.record(outcome);
    }
    for value in [dist, HybridValue::Hist(hist)] {
        for mode in 0..3 {
            let text = format_histogram(0, &value, mode, 0, 3, true);
            let labels = labels(&text);
            assert_eq!(labels.len(), 4, "mode {}: {}", mode, text);
            assert!(labels.iter().all(|l| l.len() == "|0000>".len()), "mode {}: {}", mode, text);
        }
    }
}

#[test]
fn a_narrow_table_keeps_the_programs_width() {
    let value = HybridValue::Dist(vec![(0, 0.5), (1, 0.5)]);
    let text = format_histogram(0, &value, 0, 0, 3, true);
    assert_eq!(labels(&text), ["|000>", "|001>"], "{}", text);
}

/// A histogram of 1000 shots: 600 of |00>, 400 of |11>.
fn shots() -> HybridValue {
    let mut hist = ShotHistogram::new(1000);
    hist.counts.extend([(0, 600), (3, 400)]);
    HybridValue::Hist(hist)
}

#[test]
fn mode_4_gives_each_frequency_its_standard_error() {
    assert_eq!(
        format_errors(0, &shots(), 2, true, None).unwrap(),
        "H0 (1000 shots, 2 outcomes):\n  |00> : 0.600000 ± 0.015492\n  |11> : 0.400000 ± 0.015492"
    );
    let dist = HybridValue::Dist(vec![(0, 0.5), (3, 0.5)]);
    let exact = format_errors(1, &dist, 2, true, None).unwrap();
    assert_eq!(
        exact,
        "H1 (exact, 2 outcomes):\n  |00> : 0.500000 ± 0.000000\n  |11> : 0.500000 ± 0.000000"
    );
    // Measured on a QPU: the shots come from r2.
    let measured = format_errors(1, &dist, 2, false, Some(100)).unwrap();
    assert!(
        measured.starts_with("H1 (100 shots, 2 outcomes):\n  |00> : 0.500000 ± 0.050000"),
        "{measured}"
    );
    let err = format_errors(1, &dist, 2, false, None).unwrap_err();
    assert!(err.contains("give it in r2"), "{err}");
}

#[test]
fn mode_5_compares_two_distributions() {
    let mut hist = ShotHistogram::new(1000);
    hist.counts.extend([(0, 480), (1, 20), (3, 500)]);
    let exact = HybridValue::Dist(vec![(0, 0.5), (3, 0.5)]);
    let text = format_comparison((0, &exact), (1, &HybridValue::Hist(hist)), 2, true).unwrap();
    assert_eq!(
        text,
        "H0 (exact) vs H1 (1000 shots), 3 outcomes:\n  |00> : 0.500000  0.480000  -0.020000\n\
         \x20 |01> : 0.000000  0.020000  +0.020000\n  |11> : 0.500000  0.500000  +0.000000\n\
         \x20 total variation distance: 0.020000"
    );
    let err = format_comparison((0, &exact), (2, &HybridValue::Empty), 2, true).unwrap_err();
    assert!(err.contains("H2 is empty"), "{err}");
}
