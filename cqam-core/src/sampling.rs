//! Drawing outcomes from weights with a uniform number: one rule for every
//! sampler in the workspace.
//!
//! The outcome of a draw `r` in \[0, 1) is the first index k with
//! `r < w[0] + ... + w[k]`, the sum taken left to right; callers choose the
//! fallback when there is none (all weights zero, or rounding left the
//! total at or below `r`).

/// The outcome of one draw: `None` if `r` is not below the total.
pub fn pick(weights: impl IntoIterator<Item = f64>, r: f64) -> Option<usize> {
    let mut cumulative = 0.0;
    for (k, w) in weights.into_iter().enumerate() {
        cumulative += w;
        if r < cumulative {
            return Some(k);
        }
    }
    None
}

/// The cumulative weights, built once for many draws. A draw is a binary
/// search, with the outcome of [`pick`].
#[derive(Debug, Clone)]
pub struct Cdf {
    /// The running maximum of the cumulative sums: they dip when rounding
    /// leaves a weight slightly negative, and the first sum above `r` is
    /// the first maximum above it.
    bounds: Vec<f64>,
}

impl Cdf {
    /// The distribution of `weights`.
    pub fn new(weights: impl IntoIterator<Item = f64>) -> Self {
        let mut cumulative = 0.0;
        let mut max = f64::NEG_INFINITY;
        let bounds = weights
            .into_iter()
            .map(|w| {
                cumulative += w;
                max = max.max(cumulative);
                max
            })
            .collect();
        Self { bounds }
    }

    /// The number of outcomes.
    pub fn len(&self) -> usize {
        self.bounds.len()
    }

    /// Whether there are no outcomes.
    pub fn is_empty(&self) -> bool {
        self.bounds.is_empty()
    }

    /// The outcome of one draw, as [`pick`] gives it.
    pub fn pick(&self, r: f64) -> Option<usize> {
        let k = self.bounds.partition_point(|&b| b <= r);
        (k < self.bounds.len()).then_some(k)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn draws() -> impl Iterator<Item = f64> {
        (0..=1000).map(|i| i as f64 / 1000.0)
    }

    #[test]
    fn the_first_cumulative_weight_above_r_is_drawn() {
        let w = [0.25, 0.0, 0.5, 0.25];
        assert_eq!(pick(w, 0.0), Some(0));
        assert_eq!(pick(w, 0.25), Some(2));
        assert_eq!(pick(w, 0.749), Some(2));
        assert_eq!(pick(w, 0.75), Some(3));
        assert_eq!(pick(w, 1.0), None);
        assert_eq!(pick([0.0, 0.0], 0.0), None);
        assert_eq!(pick([], 0.5), None);
    }

    #[test]
    fn the_cdf_draws_what_a_scan_draws() {
        let cases: [&[f64]; 5] = [
            &[0.25, 0.0, 0.5, 0.25],
            &[0.1; 10],
            &[0.0, 0.0, 1.0],
            // Rounding noise: a dip below an earlier cumulative sum.
            &[0.3, -1e-17, 0.2, 0.0, -1e-3, 0.5],
            &[],
        ];
        for w in cases {
            let cdf = Cdf::new(w.iter().copied());
            assert_eq!(cdf.len(), w.len());
            let mut edges: Vec<f64> = w
                .iter()
                .scan(0.0, |c, &x| {
                    *c += x;
                    Some(*c)
                })
                .collect();
            edges.extend(draws());
            for r in edges {
                assert_eq!(cdf.pick(r), pick(w.iter().copied(), r), "{:?} at {}", w, r);
            }
        }
    }
}
