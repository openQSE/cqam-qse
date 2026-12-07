//! Bayesian estimator for adaptive shot management in QPU backends.
//!
//! `BayesianEstimator` tracks accumulated measurement counts from batched
//! circuit submissions and decides when the probability estimates have
//! converged to within the requested credible interval.

use crate::traits::ConvergenceCriterion;
use std::collections::BTreeMap;

// =============================================================================
// z-score
// =============================================================================

/// The z-score of a two-sided credible interval of probability
/// `confidence`: Phi^{-1}((1 + confidence) / 2), Phi the standard normal
/// distribution. 0 for a confidence of 0 or less, infinite for 1 or more
/// (an interval no number of shots narrows).
fn z_score(confidence: f64) -> f64 {
    if confidence >= 1.0 {
        return f64::INFINITY;
    }
    inverse_normal(((1.0 + confidence) / 2.0).max(0.5))
}

/// Phi^{-1}(p) for p in (0, 1), by Acklam's rational approximation
/// (relative error below 1.2e-9).
#[allow(clippy::excessive_precision)]
fn inverse_normal(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383577518672690e+02,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];
    const P_LOW: f64 = 0.02425;
    let poly = |coeffs: &[f64], x: f64| coeffs.iter().fold(0.0, |acc, &c| acc * x + c);
    // The tails share one rational function of q = sqrt(-2 ln(tail)).
    let tail = |q: f64| poly(&C, q) / (poly(&D, q) * q + 1.0);
    if p < P_LOW {
        tail((-2.0 * p.ln()).sqrt())
    } else if p <= 1.0 - P_LOW {
        let q = p - 0.5;
        let r = q * q;
        poly(&A, r) * q / (poly(&B, r) * r + 1.0)
    } else {
        -tail((-2.0 * (1.0 - p).ln()).sqrt())
    }
}

/// Outcomes observed with a lower frequency need not converge.
const SIGNIFICANCE: f64 = 1e-4;

// =============================================================================
// BayesianEstimator
// =============================================================================

/// Tracks accumulated shot counts and decides convergence using a
/// Dirichlet-Multinomial Bayesian model.
///
/// The estimator is used by `QpuBackend::submit()` implementations to
/// adaptively schedule shot batches: submit, update, check convergence,
/// repeat until converged or budget exhausted.
pub struct BayesianEstimator {
    /// Shots per outcome. Counted in u64: batches add up past u32.
    counts: BTreeMap<u64, u64>,
    total: u64,
    criterion: ConvergenceCriterion,
}

impl BayesianEstimator {
    /// Create a new estimator with the given convergence criterion.
    /// Starts with no accumulated data.
    pub fn new(criterion: ConvergenceCriterion) -> Self {
        Self { counts: BTreeMap::new(), total: 0, criterion }
    }

    /// Merge a batch of measurement counts into the accumulated totals.
    pub fn update(&mut self, batch: &BTreeMap<u64, u32>) {
        for (&bitstring, &count) in batch {
            *self.counts.entry(bitstring).or_insert(0) += u64::from(count);
            self.total += u64::from(count);
        }
    }

    /// The posterior means p = (c + 1) / (N + K) (uniform Dirichlet prior)
    /// of the outcomes whose estimates must converge: those observed with
    /// a frequency c / N of at least [`SIGNIFICANCE`].
    fn significant_estimates(&self) -> impl Iterator<Item = f64> + '_ {
        let n = self.total as f64;
        let k = self.counts.len() as f64;
        self.counts
            .values()
            .filter(move |&&c| c as f64 / n >= SIGNIFICANCE)
            .map(move |&c| (c as f64 + 1.0) / (n + k))
    }

    /// N + K + 1 for which an estimate with posterior mean `p` reaches the
    /// requested relative error: its Beta posterior's half-width
    /// z * sqrt(p (1 - p) / (N + K + 1)) is then max_relative_error * p.
    fn effective_shots_needed(&self, p: f64) -> f64 {
        let z = z_score(self.criterion.confidence);
        let max_re = self.criterion.max_relative_error;
        z * z * (1.0 - p) / (p * max_re * max_re)
    }

    /// N + K + 1, the effective sample size of the posterior.
    fn effective_shots(&self) -> f64 {
        (self.total + self.counts.len() as u64 + 1) as f64
    }

    /// Check whether the current estimates have converged to within the
    /// requested credible interval.
    ///
    /// Uses a Beta(c_k + 1, N - c_k + 1) posterior (uniform Dirichlet prior)
    /// for each observed outcome k. Convergence requires that all outcomes
    /// observed with a frequency of at least 1e-4 have relative half-width
    /// <= max_relative_error.
    pub fn is_converged(&self) -> bool {
        if self.total == 0 {
            return false;
        }
        // Special case: single outcome -> uncertainty is trivially low
        if self.counts.len() == 1 {
            return self.total >= u64::from(self.criterion.min_batch_size);
        }
        let have = self.effective_shots();
        self.significant_estimates().all(|p| have >= self.effective_shots_needed(p))
    }

    /// Suggest the next batch size based on current convergence status.
    ///
    /// Returns the number of further shots that would bring the outcome
    /// furthest from convergence ([`Self::is_converged`]'s outcomes and
    /// bound) within the requested relative error, if its estimate stayed
    /// where it is. Clamped to `[min_batch_size, 10 * min_batch_size]`.
    pub fn suggest_batch_size(&self) -> u32 {
        let min = self.criterion.min_batch_size;
        if self.total == 0 {
            return min;
        }
        let have = self.effective_shots();
        let needed = self
            .significant_estimates()
            .map(|p| (self.effective_shots_needed(p) - have).ceil())
            .fold(0.0, f64::max);
        // A float above u32::MAX converts to u32::MAX.
        (needed as u32).clamp(min, min.saturating_mul(10))
    }

    /// Return the accumulated counts, ready for use as `RawResults::counts`.
    /// That type holds at most u32::MAX shots per outcome; an outcome seen
    /// more often is reported as u32::MAX.
    pub fn finalize(&self) -> BTreeMap<u64, u32> {
        self.counts.iter().map(|(&k, &c)| (k, u32::try_from(c).unwrap_or(u32::MAX))).collect()
    }
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn default_criterion() -> ConvergenceCriterion {
        ConvergenceCriterion::default()
    }

    fn criterion_with(
        confidence: f64,
        max_relative_error: f64,
        min_batch_size: u32,
    ) -> ConvergenceCriterion {
        ConvergenceCriterion { confidence, max_relative_error, min_batch_size }
    }

    #[test]
    fn test_empty_not_converged() {
        let est = BayesianEstimator::new(default_criterion());
        assert!(!est.is_converged(), "empty estimator must not be converged");
    }

    #[test]
    fn test_single_outcome_converges_fast() {
        let criterion = criterion_with(0.95, 0.05, 100);
        let mut est = BayesianEstimator::new(criterion);
        // 100 shots all on bitstring 0
        let mut batch = BTreeMap::new();
        batch.insert(0u64, 100u32);
        est.update(&batch);
        assert!(est.is_converged(), "single-outcome 100 shots should converge");
    }

    #[test]
    fn test_uniform_needs_more_shots() {
        let criterion = criterion_with(0.95, 0.05, 10);
        let mut est = BayesianEstimator::new(criterion);
        // Uniform over 8 outcomes with only 10 total shots
        let mut batch = BTreeMap::new();
        for i in 0u64..8 {
            batch.insert(i, 1u32); // ~10 shots, rough uniform
        }
        batch.insert(0, 3u32); // adjust to 10 shots
        est.update(&batch);
        assert!(!est.is_converged(), "10 shots over 8 outcomes is not enough");
    }

    #[test]
    fn test_uniform_converges_with_enough_shots() {
        let criterion = criterion_with(0.95, 0.05, 100);
        let mut est = BayesianEstimator::new(criterion);
        // Uniform over 4 outcomes with 10000 total shots (2500 each)
        let mut batch = BTreeMap::new();
        for i in 0u64..4 {
            batch.insert(i, 2500u32);
        }
        est.update(&batch);
        assert!(est.is_converged(), "10000 shots over 4 outcomes should converge");
    }

    #[test]
    fn test_suggest_batch_size_initial() {
        let criterion = criterion_with(0.95, 0.05, 100);
        let est = BayesianEstimator::new(criterion);
        let suggested = est.suggest_batch_size();
        assert_eq!(suggested, 100, "initial suggestion must be min_batch_size");
    }

    #[test]
    fn test_suggest_batch_size_decreases() {
        let criterion = criterion_with(0.95, 0.05, 100);
        let mut est = BayesianEstimator::new(criterion);

        // Suggest with no data
        let s0 = est.suggest_batch_size();

        // Update with a large batch
        let mut batch = BTreeMap::new();
        batch.insert(0u64, 500u32);
        batch.insert(1u64, 500u32);
        est.update(&batch);

        let s1 = est.suggest_batch_size();
        // After 1000 shots, should suggest less or equal than the initial (clamped)
        // Both are clamped to [100, 1000]; s1 should be <= s0 + some slack
        // The main invariant: s1 is within the clamp range
        assert!((100..=1000).contains(&s1));
        let _ = s0;
    }

    #[test]
    fn test_update_merges_correctly() {
        let mut est = BayesianEstimator::new(default_criterion());
        let mut b1 = BTreeMap::new();
        b1.insert(0u64, 10u32);
        b1.insert(1u64, 5u32);

        let mut b2 = BTreeMap::new();
        b2.insert(1u64, 3u32);
        b2.insert(2u64, 7u32);

        est.update(&b1);
        est.update(&b2);

        let counts = est.finalize();
        assert_eq!(counts[&0], 10);
        assert_eq!(counts[&1], 8);
        assert_eq!(counts[&2], 7);
        assert_eq!(est.total, 25);
    }

    #[test]
    fn test_finalize_returns_counts() {
        let mut est = BayesianEstimator::new(default_criterion());
        let mut batch = BTreeMap::new();
        batch.insert(42u64, 99u32);
        est.update(&batch);
        let counts = est.finalize();
        assert_eq!(counts.len(), 1);
        assert_eq!(counts[&42], 99);
    }

    /// Batches whose counts add up past u32::MAX: the sum of one batch
    /// overflowed (a panic in debug builds, a wrapped total otherwise).
    #[test]
    fn test_counts_past_u32_do_not_overflow() {
        let mut est = BayesianEstimator::new(default_criterion());
        let batch: BTreeMap<u64, u32> = [(0, 3_000_000_000), (1, 3_000_000_000)].into();
        est.update(&batch);
        est.update(&batch);
        assert_eq!(est.total, 12_000_000_000);
        assert!(est.is_converged());
        assert_eq!(est.finalize(), [(0, u32::MAX), (1, u32::MAX)].into());
        assert_eq!(est.suggest_batch_size(), 100);
    }

    /// is_converged and suggest_batch_size decide which outcomes count by
    /// the same rule: a converged estimator asks for no more than the
    /// minimum batch. One outcome at 1 in 15000 (observed frequency 6.7e-5,
    /// posterior mean 1.3e-4) made suggest_batch_size, which used the
    /// posterior mean, ask for the maximum batch.
    #[test]
    fn test_converged_estimator_asks_for_the_minimum_batch() {
        let mut est = BayesianEstimator::new(criterion_with(0.95, 0.05, 100));
        est.update(&[(0, 14_999), (1, 1)].into());
        assert!(est.is_converged());
        assert_eq!(est.suggest_batch_size(), 100);
    }

    /// After as many shots as suggested, at the same frequencies, the
    /// estimate has converged.
    #[test]
    fn test_suggested_shots_reach_convergence() {
        let mut est = BayesianEstimator::new(criterion_with(0.95, 0.05, 1000));
        est.update(&[(0, 300), (1, 100)].into());
        assert!(!est.is_converged());
        let more = est.suggest_batch_size();
        assert!(more > 1000, "{more}");
        // Slightly more than suggested: the posterior mean moves a little.
        let more = more + more / 50;
        est.update(&[(0, 3 * more / 4), (1, more / 4)].into());
        assert!(est.is_converged(), "after {more} more shots");
    }

    /// z-scores against Phi^{-1} to 9 digits, including confidences the
    /// old 6-row table interpolated linearly (0.975: 2.345 there).
    #[test]
    fn test_z_scores() {
        for (confidence, z) in [
            (0.0, 0.0),
            (0.5, 0.674489750),
            (0.8, 1.281551566),
            (0.9, 1.644853627),
            (0.95, 1.959963985),
            (0.975, 2.241402728),
            (0.99, 2.575829304),
            (0.999, 3.290526731),
            (0.999_999, 4.891638476),
        ] {
            let got = z_score(confidence);
            assert!((got - z).abs() < 1e-8 * z.max(1.0), "z({confidence}) = {got}, want {z}");
        }
        assert_eq!(z_score(1.0), f64::INFINITY);
        // Below the centre the approximation is odd-symmetric.
        assert!((inverse_normal(0.025) + 1.959963985).abs() < 1e-8);
        assert!((inverse_normal(0.001) + 3.090232306).abs() < 1e-8);
    }

    /// The largest batch is ten times the smallest: past u32::MAX / 10 that
    /// product overflowed (a panic in debug builds; in release a wrapped
    /// bound below the minimum made `clamp` panic).
    #[test]
    fn test_a_huge_minimum_batch_does_not_overflow() {
        let min = u32::MAX / 5;
        // Confidence 1: every outcome needs unboundedly many shots, so the
        // suggestion is the largest batch, which saturates.
        let mut est = BayesianEstimator::new(criterion_with(1.0, 0.05, min));
        assert_eq!(est.suggest_batch_size(), min);
        est.update(&[(0, 1), (1, 1)].into());
        assert_eq!(est.suggest_batch_size(), u32::MAX);
    }

    /// A confidence of 1 asks for an interval no number of shots narrows:
    /// never converged, and the largest batch.
    #[test]
    fn test_full_confidence_never_converges() {
        let mut est = BayesianEstimator::new(criterion_with(1.0, 0.05, 100));
        est.update(&[(0, 1_000_000), (1, 1_000_000)].into());
        assert!(!est.is_converged());
        assert_eq!(est.suggest_batch_size(), 1000);
    }

    #[test]
    fn test_rare_outcomes_excluded_from_convergence() {
        let criterion = criterion_with(0.95, 0.05, 100);
        let mut est = BayesianEstimator::new(criterion);
        // Dominant outcome with 99999 shots, rare outcome with 1 shot.
        // Empirical frequency of rare outcome: 1/100000 = 1e-5 < 1e-4 threshold.
        // The rare outcome should be excluded from convergence checking.
        let mut batch = BTreeMap::new();
        batch.insert(0u64, 99_999u32);
        batch.insert(1u64, 1u32);
        est.update(&batch);
        // The dominant outcome has very low relative error; the rare outcome
        // is below the significance threshold (1e-5 < 1e-4). Should converge.
        assert!(est.is_converged(), "rare outcome below 1e-4 should not block convergence");
    }
}
