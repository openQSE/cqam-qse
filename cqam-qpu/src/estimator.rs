//! Bayesian estimator for adaptive shot management in QPU backends.
//!
//! `BayesianEstimator` tracks accumulated measurement counts from batched
//! circuit submissions and decides when the probability estimates have
//! converged to within the requested credible interval.

use crate::traits::ConvergenceCriterion;
use std::collections::BTreeMap;

// =============================================================================
// Beta distribution
// =============================================================================

/// ln Gamma(x) for x >= 0.5, by Lanczos's approximation (g = 7, 9 terms;
/// relative error near 1e-15).
#[allow(clippy::excessive_precision)]
fn ln_gamma(x: f64) -> f64 {
    const G: f64 = 7.0;
    const P: [f64; 9] = [
        0.999_999_999_999_809_93,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_13,
        -176.615_029_162_140_59,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_571_6e-6,
        1.505_632_735_149_311_6e-7,
    ];
    // Gamma(z + 1) = sqrt(2 pi) t^(z + 1/2) e^-t (P0 + sum_i Pi / (z + i)).
    let z = x - 1.0;
    let t = z + G + 0.5;
    let series = (1..P.len()).fold(P[0], |acc, i| acc + P[i] / (z + i as f64));
    0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + series.ln()
}

/// ln Gamma(x) - ((x - 1/2) ln x - x + ln(2 pi) / 2), the error of
/// Stirling's formula, about 1 / (12 x): from its series past 15, where the
/// next term is below 3e-14.
fn stirling_correction(x: f64) -> f64 {
    if x < 15.0 {
        ln_gamma(x) - ((x - 0.5) * x.ln() - x + 0.5 * (2.0 * std::f64::consts::PI).ln())
    } else {
        let r = 1.0 / (x * x);
        (1.0 / 12.0 - r * (1.0 / 360.0 - r * (1.0 / 1260.0 - r / 1680.0))) / x
    }
}

/// I_x(a, b), the regularized incomplete beta function: the probability
/// that a Beta(a, b) variable is at most x. For a, b >= 0.5.
fn beta_cdf(x: f64, a: f64, b: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    // ln(x^a (1 - x)^b / B(a, b)), written around the mean p: from the
    // ln Gammas directly, terms near 1e11 cancelled at a, b near 6e9 and
    // lost 1e-5 of the result.
    let (p, q) = (a / (a + b), b / (a + b));
    let ln_front = a * ((x - p) / p).ln_1p()
        + b * ((p - x) / q).ln_1p()
        + 0.5 * (a * b / (2.0 * std::f64::consts::PI * (a + b))).ln()
        + stirling_correction(a + b)
        - stirling_correction(a)
        - stirling_correction(b);
    // The continued fraction converges fast below the mean; above it,
    // I_x(a, b) = 1 - I_{1-x}(b, a).
    let below = x < (a + 1.0) / (a + b + 2.0);
    // Past e^-745 the front is 0 in f64: the tail is empty.
    let tail = if ln_front < -745.0 {
        0.0
    } else if below {
        ln_front.exp() * beta_fraction(x, a, b) / a
    } else {
        ln_front.exp() * beta_fraction(1.0 - x, b, a) / b
    };
    if below { tail } else { 1.0 - tail }
}

/// The continued fraction of I_x(a, b), for x below the mean, by the
/// modified Lentz method (Numerical Recipes, 3rd ed., 6.4). It takes
/// about sqrt(max(a, b)) terms at worst.
fn beta_fraction(x: f64, a: f64, b: f64) -> f64 {
    const TINY: f64 = 1e-300;
    // A term this close to 1 changes nothing in f64.
    const DONE: f64 = 1e-15;
    let away_from_zero = |v: f64| if v.abs() < TINY { TINY } else { v };
    let terms = 100 + 10 * (a.max(b).sqrt() as u64);
    let mut c = 1.0;
    let mut d = 1.0 / away_from_zero(1.0 - (a + b) * x / (a + 1.0));
    let mut h = d;
    for m in 1..=terms {
        let m = m as f64;
        let even = m * (b - m) * x / ((a + 2.0 * m - 1.0) * (a + 2.0 * m));
        let odd = -(a + m) * (a + b + m) * x / ((a + 2.0 * m) * (a + 2.0 * m + 1.0));
        for coefficient in [even, odd] {
            d = 1.0 / away_from_zero(1.0 + coefficient * d);
            c = away_from_zero(1.0 + coefficient / c);
            h *= d * c;
        }
        if (d * c - 1.0).abs() < DONE {
            break;
        }
    }
    h
}

/// The posterior Beta(c + 1/2, n - c + 1/2) of the probability of an
/// outcome seen `c` times in `n` shots, from Jeffreys's prior
/// Beta(1/2, 1/2): it depends on that outcome's count alone.
fn jeffreys_posterior(c: u64, n: u64) -> (f64, f64) {
    (c as f64 + 0.5, (n - c) as f64 + 0.5)
}

/// The posterior probability that the probability of an outcome seen `c`
/// times in `n` shots lies within `e` of its estimate, the posterior mean.
fn mass_within(c: u64, n: u64, e: f64) -> f64 {
    let (a, b) = jeffreys_posterior(c, n);
    let p = a / (a + b);
    beta_cdf(p + e, a, b) - beta_cdf(p - e, a, b)
}

/// The posterior probability that some outcome's probability lies further
/// than `e` from its estimate, after `n` shots in which `outcomes[c]`
/// outcomes were seen `c` times. By Bonferroni's inequality it is at most
/// the sum of each outcome's chance, which is what is returned (capped at
/// 1). The outcomes not seen are one more, by their total probability;
/// with a single outcome seen that is 1 minus its probability, the same
/// statement as its own.
fn chance_any_is_off(outcomes: &BTreeMap<u64, u64>, n: u64, e: f64) -> f64 {
    let off = |c: u64| (1.0 - mass_within(c, n, e)).max(0.0);
    let seen: f64 = outcomes.iter().map(|(&c, &k)| k as f64 * off(c)).sum();
    let unseen = if outcomes.values().sum::<u64>() > 1 { off(0) } else { 0.0 };
    (seen + unseen).min(1.0)
}

// =============================================================================
// BayesianEstimator
// =============================================================================

/// Tracks accumulated shot counts and decides convergence from each
/// outcome's Bayesian posterior.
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

    /// The counts whose estimates must converge: every outcome's, or with a
    /// target the target's alone, all its outcomes' together. That is a
    /// yes-or-no event, one statement: its complement's estimate is off
    /// exactly when its own is.
    fn judged_counts(&self) -> Vec<u64> {
        match &self.criterion.target {
            None => self.counts.values().copied().collect(),
            Some(target) => {
                vec![self.counts.iter().filter(|(o, _)| target.matches(**o)).map(|(_, c)| c).sum()]
            }
        }
    }

    /// Whether the estimates would have converged after `n` shots in all,
    /// had the outcomes kept their frequencies: at `n` = the shots so far,
    /// whether they have.
    fn converged_at(&self, n: u64) -> bool {
        let mut outcomes = BTreeMap::new();
        for c in self.judged_counts() {
            let c = if n == self.total {
                c
            } else {
                ((c as f64 * (n as f64 / self.total as f64)).round() as u64).min(n)
            };
            *outcomes.entry(c).or_insert(0) += 1;
        }
        let chance = chance_any_is_off(&outcomes, n, self.criterion.max_error);
        chance <= 1.0 - self.criterion.confidence
    }

    /// Check whether the current estimates have converged to within the
    /// requested credible interval.
    ///
    /// Each observed outcome's probability has the posterior
    /// Beta(c + 1/2, N - c + 1/2) (Jeffreys's prior), whatever the other
    /// outcomes. The estimates have converged when, by the posterior, every
    /// outcome's probability lies within max_error of its estimate (the
    /// posterior mean) at once with probability at least the confidence.
    /// The chance that some does not is bounded by the sum of each one's
    /// (Bonferroni's inequality), computed exactly; the outcomes not seen
    /// count as one more, by their total. A confidence of 1 is never
    /// reached.
    pub fn is_converged(&self) -> bool {
        self.total > 0 && self.criterion.confidence < 1.0 && self.converged_at(self.total)
    }

    /// Suggest the next batch size based on current convergence status.
    ///
    /// Returns the fewest further shots after which the estimates would
    /// have converged, had the outcomes kept their frequencies, clamped to
    /// `[min_batch_size, max_batch_size]`: the largest batch if not even
    /// that would do. A maximum below the minimum (which
    /// [`ConvergenceCriterion::validate`] refuses) counts as the minimum.
    pub fn suggest_batch_size(&self) -> u32 {
        let min = self.criterion.min_batch_size;
        let max = self.criterion.max_batch_size.max(min);
        if self.total == 0 {
            return min;
        }
        let converged_after = |more: u32| {
            self.criterion.confidence < 1.0 && self.converged_at(self.total + u64::from(more))
        };
        if !converged_after(max) {
            return max;
        }
        // The fewest: converged_after(high) holds throughout.
        let (mut low, mut high) = (0, max);
        while low < high {
            let mid = low + (high - low) / 2;
            if converged_after(mid) {
                high = mid;
            } else {
                low = mid + 1;
            }
        }
        high.clamp(min, max)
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
    use crate::traits::TargetOutcome;

    fn default_criterion() -> ConvergenceCriterion {
        ConvergenceCriterion::default()
    }

    fn criterion_with(
        confidence: f64,
        max_error: f64,
        min_batch_size: u32,
    ) -> ConvergenceCriterion {
        // The largest batch ten times the smallest, as the default's.
        let max_batch_size = min_batch_size.saturating_mul(10);
        ConvergenceCriterion { confidence, max_error, min_batch_size, max_batch_size, target: None }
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

    /// The more shots at the same frequencies, the fewer further shots
    /// are asked for, down to the minimum near convergence: a 50/50 split
    /// needs about 3138 (it only checked the range, and dropped the first
    /// suggestion unread).
    #[test]
    fn test_suggest_batch_size_decreases() {
        let suggest = |each: u32| {
            let mut est = BayesianEstimator::new(criterion_with(0.95, 0.02, 100));
            est.update(&[(0, each), (1, each)].into());
            est.suggest_batch_size()
        };
        let suggested = [1200, 1300, 1400, 1560].map(suggest);
        let [a, b, c, d] = suggested;
        assert!(1000 > a && a > b && b > c && c > 100, "{suggested:?}");
        assert_eq!(d, 100, "{suggested:?}");
        // Each about what the 3138 needed leave.
        for (got, shots) in [(a, 2400), (b, 2600), (c, 2800)] {
            assert!(got.abs_diff(3138 - shots) <= 10, "{suggested:?}");
        }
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

    /// A converged estimator asks for no more than the minimum batch. An
    /// outcome at 1 in 15000 once made suggest_batch_size, which judged it
    /// by a different rule than is_converged, ask for the maximum batch.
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
        let mut est = BayesianEstimator::new(criterion_with(0.95, 0.02, 1000));
        est.update(&[(0, 300), (1, 100)].into());
        assert!(!est.is_converged());
        let more = est.suggest_batch_size();
        assert!(more > 1000, "{more}");
        // Slightly more than suggested: the posterior mean moves a little.
        let more = more + more / 50;
        est.update(&[(0, 3 * more / 4), (1, more / 4)].into());
        assert!(est.is_converged(), "after {more} more shots");
    }

    /// ln Gamma against factorials, sqrt(pi) and Stirling's series.
    #[test]
    fn test_ln_gamma() {
        let close = |got: f64, want: f64| (got - want).abs() <= 1e-13 * want.abs().max(1.0);
        assert!(close(ln_gamma(0.5), 0.5 * std::f64::consts::PI.ln()));
        assert!(close(ln_gamma(1.0), 0.0) && close(ln_gamma(2.0), 0.0));
        let mut ln_factorial = 0.0;
        for n in 1..=170u32 {
            ln_factorial += f64::from(n).ln();
            let got = ln_gamma(f64::from(n) + 1.0);
            assert!(close(got, ln_factorial), "ln Gamma({}) = {got}, want {ln_factorial}", n + 1);
        }
        let x = 1e10_f64;
        let stirling =
            (x - 0.5) * x.ln() - x + 0.5 * (2.0 * std::f64::consts::PI).ln() + 1.0 / (12.0 * x);
        assert!(close(ln_gamma(x), stirling), "{} vs {stirling}", ln_gamma(x));
    }

    /// I_x(a, b) against closed forms: x for Beta(1, 1), (2 / pi) asin(sqrt x)
    /// for Beta(1/2, 1/2), and for whole a, b the binomial tail
    /// P(Bin(a + b - 1, x) >= a).
    #[test]
    fn test_beta_cdf_closed_forms() {
        for x in [0.001, 0.1, 0.3, 0.5, 0.77, 0.999] {
            assert!((beta_cdf(x, 1.0, 1.0) - x).abs() < 1e-14);
            let arcsine = 2.0 / std::f64::consts::PI * x.sqrt().asin();
            assert!((beta_cdf(x, 0.5, 0.5) - arcsine).abs() < 1e-13, "{x}");
        }
        for (a, b, x) in [(3u32, 5u32, 0.3_f64), (10, 20, 0.4), (50, 50, 0.45), (2, 90, 0.05)] {
            let n = a + b - 1;
            let mut tail = 0.0;
            for j in a..=n {
                let ln_choose = ln_gamma(f64::from(n) + 1.0)
                    - ln_gamma(f64::from(j) + 1.0)
                    - ln_gamma(f64::from(n - j) + 1.0);
                tail += (ln_choose + f64::from(j) * x.ln() + f64::from(n - j) * (-x).ln_1p()).exp();
            }
            let got = beta_cdf(x, f64::from(a), f64::from(b));
            assert!((got - tail).abs() < 1e-12, "I_{x}({a}, {b}) = {got}, want {tail}");
            let mirrored = 1.0 - beta_cdf(1.0 - x, f64::from(b), f64::from(a));
            assert!((got - mirrored).abs() < 1e-12);
        }
        // Far past u32 the median stays at 1/2, and the tails vanish.
        let a = 6e9 + 0.5;
        assert!((beta_cdf(0.5, a, a) - 0.5).abs() < 1e-9, "{}", beta_cdf(0.5, a, a));
        assert_eq!((beta_cdf(0.49, a, a), beta_cdf(0.51, a, a)), (0.0, 1.0));
    }

    /// The posterior mass within 0.02 of the estimate, against the Beta
    /// density integrated numerically (midpoint rule, 200000 steps).
    #[test]
    fn test_posterior_mass_against_integration() {
        for (c, n, mass) in [
            (1150u64, 2300u64, 0.945055),
            (1200, 2400, 0.950072),
            (900, 2200, 0.943735),
            (300, 400, 0.644766),
            (1, 100, 0.930511),
            (3, 10, 0.110309),
            (2, 200, 0.977903),
        ] {
            let got = mass_within(c, n, 0.02);
            assert!((got - mass).abs() < 2e-6, "{c} of {n}: {got}, want {mass}");
        }
        // c = 0 and its mirror c = n, integrated with x = t^2 (Beta(1/2, .)
        // has a 1/sqrt(x) singularity at 0). At +-0.001 the interval is
        // [0.00395, 0.00595]: it does not reach 0.
        for (n, e, mass) in [(69, 0.02, 0.949092), (70, 0.02, 0.950308), (100, 0.001, 0.099006)] {
            for c in [0, n] {
                let got = mass_within(c, n, e);
                assert!((got - mass).abs() < 2e-6, "{c} of {n}, +-{e}: {got}, want {mass}");
            }
        }
    }

    /// Suggestions stay within [min_batch_size, max_batch_size]; a maximum
    /// below the minimum counts as the minimum (`clamp` would panic).
    #[test]
    fn test_batches_stay_within_their_bounds() {
        let bounded = ConvergenceCriterion {
            min_batch_size: 100,
            max_batch_size: 300,
            ..default_criterion()
        };
        let mut est = BayesianEstimator::new(bounded.clone());
        assert_eq!(est.suggest_batch_size(), 100);
        est.update(&[(0, 50), (1, 50)].into());
        assert_eq!(est.suggest_batch_size(), 300);
        let mut est =
            BayesianEstimator::new(ConvergenceCriterion { max_batch_size: 10, ..bounded });
        est.update(&[(0, 50), (1, 50)].into());
        assert_eq!(est.suggest_batch_size(), 100);
        // The largest batch may be all of u32.
        let huge = ConvergenceCriterion {
            confidence: 1.0,
            min_batch_size: u32::MAX / 5,
            max_batch_size: u32::MAX,
            ..default_criterion()
        };
        let mut est = BayesianEstimator::new(huge);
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

    /// The error is absolute: a rare outcome converges once its probability
    /// is known to within max_error, as a common one does. Relative to its
    /// probability, an outcome at 1 in 1000 needed about 1.4 million shots
    /// at the old default (5%): such a run never converged on hardware.
    #[test]
    fn test_a_rare_outcome_converges_with_the_rest() {
        let mut est = BayesianEstimator::new(default_criterion());
        est.update(&[(0, 9_990), (1, 10)].into());
        assert!(est.is_converged());
    }

    /// One outcome seen N times converges as any other does: when the
    /// probability left for the outcomes not seen is within max_error of
    /// 0 (posterior mass 0.94909 at 69 shots, 0.95031 at 70). It converged
    /// at min_batch_size shots, whatever the criterion asked.
    #[test]
    fn test_a_single_outcome_converges_by_its_posterior() {
        let converged = |criterion: ConvergenceCriterion, shots: u32| {
            let mut est = BayesianEstimator::new(criterion);
            est.update(&[(5, shots)].into());
            est.is_converged()
        };
        assert!(!converged(default_criterion(), 69));
        assert!(converged(default_criterion(), 70));
        let strict = ConvergenceCriterion { max_error: 0.001, ..default_criterion() };
        assert!(!converged(strict, 100));
        let big_batches = ConvergenceCriterion { min_batch_size: 1000, ..default_criterion() };
        assert!(converged(big_batches, 100));
        let certain = ConvergenceCriterion { confidence: 1.0, ..default_criterion() };
        assert!(!converged(certain, 1_000_000));
    }

    /// Outcomes seen once add nothing to what is known of the others. The
    /// old prior, uniform over the K outcomes observed, counted each as a
    /// further shot and pulled every estimate toward 1/K: with 400 of them
    /// it took 900 of 2200 shots (0.409 +- 0.0205 at 95%) as converged.
    #[test]
    fn test_singletons_do_not_add_certainty() {
        let mut est = BayesianEstimator::new(default_criterion());
        let mut counts: BTreeMap<u64, u32> = (2..402).map(|k| (k, 1)).collect();
        counts.extend([(0, 900), (1, 900)]);
        est.update(&counts);
        assert!(!est.is_converged());
    }

    /// A 50/50 split at the default +-0.02 and 95%: both estimates, and the
    /// outcomes not seen, must hold at once. The posterior tails add up to
    /// 0.05004 at 3136 shots and 0.04995 at 3138, within the hardware
    /// budget's default of 4096. Each held to 95% alone, 2400 shots did.
    #[test]
    fn test_an_even_split_needs_about_3100_shots() {
        let mut est = BayesianEstimator::new(default_criterion());
        est.update(&[(0, 1_568), (1, 1_568)].into());
        assert!(!est.is_converged());
        est.update(&[(0, 1), (1, 1)].into());
        assert!(est.is_converged());
    }

    /// The confidence is that every estimate holds at once. Eight equal
    /// outcomes held to 95% each converged at 1048 shots, when the chance
    /// that all eight held could be near 0.6; the tails add up to 0.05042
    /// at 2048 shots and 0.04962 at 2056.
    #[test]
    fn test_the_confidence_holds_for_all_outcomes_at_once() {
        let eight = |each: u32| -> BTreeMap<u64, u32> { (0..8).map(|k| (k, each)).collect() };
        let mut est = BayesianEstimator::new(default_criterion());
        est.update(&eight(256));
        assert!(!est.is_converged());
        est.update(&eight(1));
        assert!(est.is_converged());
    }

    /// The outcomes not seen are held to the confidence too: with 159 and
    /// 1 of 160 shots the two seen outcomes' tails add up to 0.0465, and
    /// the unseen ones' total takes it to 0.0527. At 164 shots, 0.0489.
    #[test]
    fn test_outcomes_not_seen_count_too() {
        let converged = |shots: u32| {
            let mut est = BayesianEstimator::new(default_criterion());
            est.update(&[(0, shots - 1), (1, 1)].into());
            est.is_converged()
        };
        assert!(!converged(160));
        assert!(converged(164));
    }

    /// The suggestion is the fewest further shots after which, at the same
    /// frequencies, the estimates would have converged.
    #[test]
    fn test_the_suggestion_is_the_fewest_shots_that_would_do() {
        for split in [[300, 100], [200, 200], [340, 60], [250, 150], [333, 67], [280, 120]] {
            let mut est = BayesianEstimator::new(criterion_with(0.95, 0.02, 1000));
            est.update(&[(0, split[0]), (1, split[1])].into());
            let more = u64::from(est.suggest_batch_size());
            assert!((1001..10_000).contains(&more), "{split:?}: {more}");
            assert!(est.converged_at(400 + more), "{split:?}: {more}");
            assert!(!est.converged_at(400 + more - 1), "{split:?}: {more}");
        }
    }

    /// With a target, its probability alone must converge, from all its
    /// outcomes together; the suggestion asks for what it needs.
    #[test]
    fn test_a_target_alone_must_converge() {
        let target = |shift, mask, value| ConvergenceCriterion {
            target: Some(TargetOutcome { shift, mask, value }),
            ..criterion_with(0.95, 0.02, 100)
        };
        let converged = |criterion: ConvergenceCriterion| {
            let mut est = BayesianEstimator::new(criterion);
            est.update(&[(0, 450), (1, 450), (2, 50), (3, 50)].into());
            est.is_converged()
        };
        assert!(!converged(criterion_with(0.95, 0.02, 100)));
        // 50 of 1000: within 0.02 with probability above 0.99.
        assert!(converged(target(0, 3, 2)));
        // 450 of 1000.
        assert!(!converged(target(0, 3, 0)));
        // Bit 1 set: outcomes 2 and 3, 100 of 1000 (0.965 within 0.02).
        assert!(converged(target(1, 1, 1)));
        // Bit 1 clear: outcomes 0 and 1, 900 of 1000 together (450 alone
        // would not do).
        assert!(converged(target(1, 1, 0)));
        // Never seen.
        assert!(converged(target(0, 7, 6)));

        let suggest = |criterion: ConvergenceCriterion| {
            let mut est = BayesianEstimator::new(criterion);
            est.update(&[(0, 45), (1, 45), (2, 5), (3, 5)].into());
            est.suggest_batch_size()
        };
        assert_eq!(suggest(criterion_with(0.95, 0.02, 100)), 1000);
        let more = suggest(target(0, 3, 2));
        assert!((200..600).contains(&more), "{more}");
    }

    /// Outcomes known well cost the others nothing: 98 outcomes seen once
    /// beside a 50/50 split leave it converged at 3298 shots (the tails add
    /// up to 0.0417). Held to 1 - 0.05 / 101 each, an equal share of the
    /// confidence, the split would need about 7500.
    #[test]
    fn test_rare_outcomes_take_little_of_the_confidence() {
        let mut est = BayesianEstimator::new(default_criterion());
        let mut counts: BTreeMap<u64, u32> = (2..100).map(|k| (k, 1)).collect();
        counts.extend([(0, 1_600), (1, 1_600)]);
        est.update(&counts);
        assert!(est.is_converged());
    }
}
