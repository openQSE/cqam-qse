//! The adaptive shot loop of every QPU backend's `submit`.
//!
//! A backend runs one job of a given number of shots; [`run`] decides how
//! many jobs, of how many shots each, from the [`BayesianEstimator`]: the
//! first asks for `min_batch_size` shots, each later one for the shots the
//! estimator expects convergence to need, until the estimates converge or
//! the budget is spent.

use std::collections::BTreeMap;

use cqam_core::error::CqamError;

use crate::estimator::BayesianEstimator;
use crate::traits::ConvergenceCriterion;

/// One job's result.
#[derive(Debug, Clone, Default)]
pub struct Batch {
    /// Shots per classical outcome.
    pub counts: BTreeMap<u64, u32>,
    /// The shots the job took, as the provider reports them.
    pub shots: u32,
}

/// What [`run`] did.
#[derive(Debug, Clone)]
pub struct AdaptiveRun {
    /// Shots per classical outcome, over every job.
    pub counts: BTreeMap<u64, u32>,
    /// The shots the jobs reported, saturating at u32::MAX.
    pub shots: u32,
    /// The number of jobs.
    pub batches: u32,
    /// Whether the estimates converged; if not, the budget ended the run.
    pub converged: bool,
}

/// Run jobs through `job`, which takes the number of shots to ask for,
/// until the estimates meet `criterion` or `budget` shots are spent.
///
/// The budget pays for the shots each job asks for, which is what a
/// provider bills, so the loop ends within `budget / min_batch_size` jobs
/// whatever the jobs return. A budget of 0 runs no job.
///
/// # Errors
///
/// The criterion's [`ConvergenceCriterion::validate`] error, before any
/// job; otherwise the first error of `job`, which ends the run.
pub fn run(
    criterion: &ConvergenceCriterion,
    budget: u32,
    mut job: impl FnMut(u32) -> Result<Batch, CqamError>,
) -> Result<AdaptiveRun, CqamError> {
    criterion.validate()?;
    let mut estimator = BayesianEstimator::new(criterion.clone());
    let mut remaining = budget;
    let mut shots = 0u32;
    let mut batches = 0u32;
    let mut converged = false;
    while remaining > 0 && !converged {
        // min_batch_size with no data; then the estimator's suggestion.
        let ask = estimator.suggest_batch_size().min(remaining);
        let batch = job(ask)?;
        remaining -= ask;
        shots = shots.saturating_add(batch.shots);
        batches += 1;
        estimator.update(&batch.counts);
        converged = estimator.is_converged();
    }
    Ok(AdaptiveRun { counts: estimator.finalize(), shots, batches, converged })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A job that answers `ask` shots at the frequencies `split`, recording
    /// what it was asked for.
    fn split_job<'a>(
        split: &'a [(u64, f64)],
        asked: &'a mut Vec<u32>,
    ) -> impl FnMut(u32) -> Result<Batch, CqamError> + 'a {
        move |ask| {
            asked.push(ask);
            let counts =
                split.iter().map(|&(k, f)| (k, (f * f64::from(ask)).round() as u32)).collect();
            Ok(Batch { counts, shots: ask })
        }
    }

    #[test]
    fn jobs_follow_the_estimator_until_the_budget() {
        let mut asked = Vec::new();
        let criterion = ConvergenceCriterion::default();
        let run = run(&criterion, 1000, split_job(&[(0, 0.75), (1, 0.25)], &mut asked)).unwrap();
        // 75/25 wants about 1700 more shots after the first 100.
        assert_eq!(asked, [100, 900]);
        assert_eq!((run.shots, run.batches, run.converged), (1000, 2, false));
        assert_eq!(run.counts, BTreeMap::from([(0, 750), (1, 250)]));
    }

    #[test]
    fn the_run_stops_when_the_estimates_converge() {
        let mut asked = Vec::new();
        let criterion = ConvergenceCriterion::default();
        let run = run(&criterion, 100_000, split_job(&[(0, 0.5), (1, 0.5)], &mut asked)).unwrap();
        assert!(run.converged);
        assert!(run.shots < 100_000, "{}", run.shots);
        assert_eq!(asked.iter().sum::<u32>(), run.shots);
    }

    /// Jobs that return nothing still spend the budget: the loop ends.
    #[test]
    fn empty_jobs_spend_the_budget() {
        let mut calls = 0;
        let run = run(&ConvergenceCriterion::default(), 1000, |_| {
            calls += 1;
            Ok(Batch::default())
        })
        .unwrap();
        // With no data the estimator keeps asking for the minimum, 100.
        assert_eq!(calls, 10);
        assert_eq!((run.shots, run.converged), (0, false));
        assert!(run.counts.is_empty());
    }

    #[test]
    fn reported_shots_saturate() {
        let never = ConvergenceCriterion { confidence: 1.0, ..ConvergenceCriterion::default() };
        let run = run(&never, 1100, |_| {
            Ok(Batch { counts: [(0, 1), (1, 1)].into(), shots: u32::MAX / 2 + 1 })
        })
        .unwrap();
        assert_eq!((run.batches, run.shots), (2, u32::MAX));
    }

    #[test]
    fn a_bad_criterion_runs_no_job() {
        let zero = ConvergenceCriterion { min_batch_size: 0, ..ConvergenceCriterion::default() };
        let err = run(&zero, 100, |_| panic!("no job should run")).unwrap_err();
        assert!(err.to_string().contains("min_batch_size"), "{err}");
    }

    #[test]
    fn a_zero_budget_runs_no_job() {
        let run = run(&ConvergenceCriterion::default(), 0, |_| panic!("no job should run"));
        assert_eq!(run.unwrap().batches, 0);
    }

    /// SplitMix64, a small seeded generator: cqam-qpu has rand only with
    /// the mock.
    struct SplitMix(u64);

    impl SplitMix {
        /// A uniform draw in [0, 1).
        fn uniform(&mut self) -> f64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            (z >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    /// Of `runs` runs on shots drawn from `truth`, how many converged with
    /// every frequency within the default max_error of its probability.
    fn runs_within_the_error(truth: &[f64], runs: u32, seed: u64) -> u32 {
        let criterion = ConvergenceCriterion::default();
        let mut rng = SplitMix(seed);
        let mut within = 0;
        for _ in 0..runs {
            let result = run(&criterion, 1_000_000, |shots| {
                let mut counts = BTreeMap::new();
                for _ in 0..shots {
                    let mut u = rng.uniform();
                    let k = truth.iter().position(|&p| {
                        u -= p;
                        u < 0.0
                    });
                    *counts.entry(k.unwrap_or(truth.len() - 1) as u64).or_insert(0) += 1;
                }
                Ok(Batch { counts, shots })
            })
            .unwrap();
            let n = f64::from(result.shots);
            let off = truth.iter().enumerate().fold(0.0_f64, |worst, (k, &p)| {
                let seen = result.counts.get(&(k as u64)).copied().unwrap_or(0);
                worst.max((f64::from(seen) / n - p).abs())
            });
            if result.converged && off <= criterion.max_error {
                within += 1;
            }
        }
        within
    }

    /// The confidence is kept over repeated runs, stopping included: from
    /// known distributions, runs converge with every frequency within
    /// max_error of its probability in at least 92% of 400 (the confidence
    /// is 95%; at this seed 95% to 98%). Held to the confidence one
    /// outcome at a time, eight equal outcomes were within it in 76%.
    #[test]
    fn runs_are_within_the_error_about_as_often_as_promised() {
        let truths: [&[f64]; 4] =
            [&[0.5, 0.5], &[0.5, 0.3, 0.15, 0.05], &[0.125; 8], &[0.9, 0.05, 0.03, 0.02]];
        for truth in truths {
            let within = runs_within_the_error(truth, 400, 2026);
            assert!(within >= 368, "{} outcomes: {within} of 400 within the error", truth.len());
        }
    }

    #[test]
    fn a_failed_job_ends_the_run() {
        let mut calls = 0;
        let err = run(&ConvergenceCriterion::default(), 1000, |_| {
            calls += 1;
            Err(CqamError::ConfigError("job failed".into()))
        })
        .unwrap_err();
        assert_eq!(calls, 1);
        assert!(err.to_string().contains("job failed"));
    }
}
