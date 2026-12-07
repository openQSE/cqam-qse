//! `print_hist`'s text: state labels.

use cqam_core::register::HybridValue;
use cqam_core::shot::ShotHistogram;
use cqam_vm::histogram_fmt::format_histogram;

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
