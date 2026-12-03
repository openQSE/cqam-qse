//! Parallel sums whose result does not depend on thread scheduling.

use rayon::prelude::*;
use std::ops::Add;

/// Terms per chunk in [`ordered_sum`].
const CHUNK: usize = 1024;

/// `term(0) + term(1) + ... + term(len - 1)`, computed in parallel but
/// always in the same order.
///
/// A rayon `sum()` or `reduce()` adds partial results in an order that
/// depends on how the work was split between threads at run time, so a
/// float sum can differ in its last bits from one run to the next. Here
/// fixed-size chunks are summed in parallel and their sums are then added
/// in index order, so the result depends only on the terms.
pub fn ordered_sum<T, F>(len: usize, zero: T, term: F) -> T
where
    T: Copy + Send + Sync + Add<Output = T>,
    F: Fn(usize) -> T + Sync,
{
    let partials: Vec<T> = (0..len.div_ceil(CHUNK))
        .into_par_iter()
        .map(|chunk| {
            let start = chunk * CHUNK;
            (start..len.min(start + CHUNK)).fold(zero, |acc, i| acc + term(i))
        })
        .collect();
    partials.into_iter().fold(zero, |acc, partial| acc + partial)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sums_every_term_once() {
        for len in [0, 1, CHUNK - 1, CHUNK, CHUNK + 1, 5 * CHUNK + 7] {
            let expected = (len * len.saturating_sub(1) / 2) as u64;
            assert_eq!(ordered_sum(len, 0u64, |i| i as u64), expected, "len {}", len);
        }
    }

    #[test]
    fn float_sums_are_identical_across_runs() {
        // Terms of very different sizes, so the order of the additions shows.
        let term = |i: usize| if i.is_multiple_of(3) { 1e16 } else { 1.0 / (i as f64 + 1.0) };
        let first = ordered_sum(200_000, 0.0, term);
        for _ in 0..50 {
            assert_eq!(ordered_sum(200_000, 0.0, term).to_bits(), first.to_bits());
        }
    }
}
