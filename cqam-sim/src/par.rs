//! Loops that run on rayon's threads when they are long enough to gain from
//! it.
//!
//! Each helper runs serially below [`PAR_THRESHOLD`] items, where the
//! threads cost more than they save, and gives the same result, to the bit,
//! on both sides of the threshold and from one run to the next. Sums and
//! maxima are taken over fixed chunks combined in index order; every other
//! helper computes each item on its own.

use crate::constants::PAR_THRESHOLD;
use rayon::prelude::*;
use std::cmp::Ordering;
use std::ops::{Add, Range};

/// Items per chunk in [`ordered_sum`] and [`max_by`].
const CHUNK: usize = 1024;

/// Whether `items` items are worth spreading over threads.
fn parallel(items: usize) -> bool {
    items >= PAR_THRESHOLD
}

/// `[f(0), f(1), ..., f(len - 1)]`.
pub fn map<T, F>(len: usize, f: F) -> Vec<T>
where
    T: Send,
    F: Fn(usize) -> T + Sync + Send,
{
    if parallel(len) {
        (0..len).into_par_iter().map(f).collect()
    } else {
        (0..len).map(f).collect()
    }
}

/// `f(i, &mut data[i])` for every index `i` of `data`.
pub fn for_each_mut<T, F>(data: &mut [T], f: F)
where
    T: Send,
    F: Fn(usize, &mut T) + Sync + Send,
{
    if parallel(data.len()) {
        data.par_iter_mut().enumerate().for_each(|(i, x)| f(i, x));
    } else {
        data.iter_mut().enumerate().for_each(|(i, x)| f(i, x));
    }
}

/// `f(r, row)` for each row `r` of `data`, a row-major matrix with rows of
/// `row_len` entries. Whether it runs in parallel depends on the number of
/// entries, not of rows.
///
/// # Panics
/// Panics if `row_len` is 0.
pub fn for_each_row<T, F>(data: &mut [T], row_len: usize, f: F)
where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync + Send,
{
    if parallel(data.len()) {
        data.par_chunks_mut(row_len).enumerate().for_each(|(r, row)| f(r, row));
    } else {
        data.chunks_mut(row_len).enumerate().for_each(|(r, row)| f(r, row));
    }
}

/// `per_chunk` of each fixed chunk of `0..len`, in order.
fn chunks<R, F>(len: usize, per_chunk: F) -> Vec<R>
where
    R: Send,
    F: Fn(Range<usize>) -> R + Sync + Send,
{
    let range = |chunk: usize| chunk * CHUNK..len.min((chunk + 1) * CHUNK);
    map(len.div_ceil(CHUNK), |chunk| per_chunk(range(chunk)))
}

/// `term(0) + term(1) + ... + term(len - 1)`, always added in the same
/// order.
///
/// A rayon `sum()` or `reduce()` adds partial results in an order that
/// depends on how the work was split between threads at run time, so a
/// float sum can differ in its last bits from one run to the next. Here
/// fixed-size chunks are summed, in parallel for long sums, and their sums
/// are then added in index order, so the result depends only on the terms.
pub fn ordered_sum<T, F>(len: usize, zero: T, term: F) -> T
where
    T: Copy + Send + Sync + Add<Output = T>,
    F: Fn(usize) -> T + Sync,
{
    chunks(len, |range| range.fold(zero, |acc, i| acc + term(i)))
        .into_iter()
        .fold(zero, |acc, partial| acc + partial)
}

/// The item of `items` that `cmp` ranks highest, the last of equal ones, as
/// `Iterator::max_by` picks it; `None` if `items` is empty.
///
/// Chunks are compared in index order, so the result does not depend on
/// scheduling even where `cmp` is not a total order (a float comparison
/// that calls NaN equal to everything).
pub fn max_by<T, F>(items: &[T], cmp: F) -> Option<&T>
where
    T: Sync,
    F: Fn(&T, &T) -> Ordering + Sync,
{
    chunks(items.len(), |range| items[range].iter().max_by(|a, b| cmp(a, b)))
        .into_iter()
        .flatten()
        .max_by(|a, b| cmp(a, b))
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

    #[test]
    fn short_sums_add_in_index_order() {
        // Below the threshold the chunks are summed serially; a sum just
        // under it equals its terms added in the same chunked order.
        let term = |i: usize| 1.0 / (i as f64 + 1.0);
        let len = PAR_THRESHOLD - 1;
        let serial = (0..len).fold(0.0, |acc, i| acc + term(i));
        assert_eq!(ordered_sum(len, 0.0, term).to_bits(), serial.to_bits());
    }

    #[test]
    fn maps_and_loops_visit_every_index_once() {
        for len in [0, 1, PAR_THRESHOLD - 1, PAR_THRESHOLD, 3 * PAR_THRESHOLD + 1] {
            assert_eq!(map(len, |i| i), (0..len).collect::<Vec<_>>());
            let mut data = vec![0; len];
            for_each_mut(&mut data, |i, x| *x += i);
            assert_eq!(data, (0..len).collect::<Vec<_>>());
            let mut data = vec![0; 4 * len];
            for_each_row(&mut data, 4, |r, row| row.iter_mut().for_each(|x| *x += r));
            assert_eq!(data, (0..4 * len).map(|i| i / 4).collect::<Vec<_>>());
        }
    }

    #[test]
    fn max_by_picks_the_last_of_equal_maxima() {
        for len in [1, 7, PAR_THRESHOLD, CHUNK + 3, 5 * CHUNK] {
            // Two equal maxima, the second in the last chunk.
            let mut items: Vec<(usize, u32)> = (0..len).map(|i| (i, (i % 5) as u32)).collect();
            items[0].1 = 9;
            items[len - 1].1 = 9;
            let want = items.iter().max_by(|a, b| a.1.cmp(&b.1));
            assert_eq!(max_by(&items, |a, b| a.1.cmp(&b.1)), want, "len {}", len);
        }
        assert_eq!(max_by(&[] as &[u8], |a, b| a.cmp(b)), None);
    }
}
