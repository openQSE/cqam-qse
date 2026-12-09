//! The decoherence monitors at run time.
//!
//! After each quantum operation that leaves a state, the VM reads the
//! register with the selected monitor (`VmConfig::monitor`): the ideal one
//! (purity, or a trajectory's jumps), which only a simulator has, or the
//! predicted one (the estimated success probability from calibration),
//! which hardware can emulate. The reading sets DF and, below the
//! threshold, raises the quantum-error trap ([`update`]). A monitor with no
//! reading leaves DF unknown, and reading DF then stops the program
//! ([`check_df_read`]).
//!
//! Where both monitors read the state (a simulator), [`Agreement`] counts
//! how the predicted monitor's alarms match the ideal one's: the
//! hardware-gap metric of the emulated monitor.

use cqam_core::config::DecoherenceMonitor;
use cqam_core::error::CqamError;
use cqam_core::instruction::{FlagId, Instruction};
use cqam_core::quantum_backend::MonitorReadings;

use crate::context::ExecutionContext;

/// How a thread's quantum operations met the selected decoherence monitor.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MonitorStats {
    /// Operations whose state the monitor read.
    pub read: u64,
    /// Of those, the ones it read below the threshold (each raised the
    /// quantum-error trap).
    pub below: u64,
    /// Operations whose state it could not read (no trap could fire).
    pub unread: u64,
    /// The predicted monitor's agreement with the ideal one, where both
    /// read the state.
    pub agreement: Agreement,
}

impl MonitorStats {
    /// Count an operation the monitor read as `reading` (`None`: could
    /// not), against `threshold` (0: no check).
    pub fn count(&mut self, reading: Option<f64>, threshold: f64) {
        match reading {
            Some(r) => {
                self.read += 1;
                self.below += u64::from(threshold > 0.0 && r < threshold);
            }
            None => self.unread += 1,
        }
    }

    /// Add another thread's counts.
    pub fn add(&mut self, other: &MonitorStats) {
        self.read += other.read;
        self.below += other.below;
        self.unread += other.unread;
        self.agreement.add(&other.agreement);
    }
}

/// How the predicted monitor's alarms (a reading below the threshold)
/// match the ideal one's, operation by operation: a true alarm when both
/// alarm, a false alarm when only the predicted one does, a missed one when
/// only the ideal one does.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Agreement {
    /// Both alarmed.
    pub true_alarms: u64,
    /// Only the predicted monitor alarmed.
    pub false_alarms: u64,
    /// Only the ideal monitor alarmed.
    pub missed: u64,
    /// Neither alarmed.
    pub quiet: u64,
    /// The cycle of the ideal monitor's first alarm.
    pub first_ideal: Option<usize>,
    /// The cycle of the predicted monitor's first alarm.
    pub first_predicted: Option<usize>,
}

impl Agreement {
    /// Count an operation at `cycle` that the ideal and the predicted
    /// monitors did or did not alarm at.
    pub fn count(&mut self, ideal: bool, predicted: bool, cycle: usize) {
        match (ideal, predicted) {
            (true, true) => self.true_alarms += 1,
            (false, true) => self.false_alarms += 1,
            (true, false) => self.missed += 1,
            (false, false) => self.quiet += 1,
        }
        if ideal {
            self.first_ideal.get_or_insert(cycle);
        }
        if predicted {
            self.first_predicted.get_or_insert(cycle);
        }
    }

    /// The operations compared.
    pub fn total(&self) -> u64 {
        self.true_alarms + self.false_alarms + self.missed + self.quiet
    }

    /// Add another thread's counts; the first alarms are the earliest.
    pub fn add(&mut self, other: &Agreement) {
        self.true_alarms += other.true_alarms;
        self.false_alarms += other.false_alarms;
        self.missed += other.missed;
        self.quiet += other.quiet;
        let earliest = |a: Option<usize>, b: Option<usize>| match (a, b) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        self.first_ideal = earliest(self.first_ideal, other.first_ideal);
        self.first_predicted = earliest(self.first_predicted, other.first_predicted);
    }
}

/// Read the state an operation left, `readings` on a backend that does or
/// does not report purity, with the selected monitor: count it, set DF
/// (or leave it unknown) and raise the trap below the threshold. Where both
/// monitors read it and a threshold is set, compare their alarms.
pub fn update(ctx: &mut ExecutionContext, reports_purity: bool, readings: MonitorReadings) {
    let threshold = ctx.config.min_purity;
    let ideal = reading(DecoherenceMonitor::Ideal, reports_purity, &readings);
    let predicted = reading(DecoherenceMonitor::Predicted, reports_purity, &readings);
    let reading = reading(ctx.config.monitor, reports_purity, &readings);
    ctx.monitor_stats.count(reading, threshold);
    if let (Some(ideal), Some(predicted), true) = (ideal, predicted, threshold > 0.0) {
        let cycle = ctx.cycle_count;
        ctx.monitor_stats.agreement.count(ideal < threshold, predicted < threshold, cycle);
    }
    match reading {
        Some(reading) => ctx.psw.update_from_qmeta(reading, threshold),
        None => ctx.psw.mark_unmonitored(),
    }
}

/// The reading of `monitor` on a state the readings describe, on a backend
/// that does or does not report purity; `None` if it has none there.
pub fn reading(
    monitor: DecoherenceMonitor,
    reports_purity: bool,
    readings: &MonitorReadings,
) -> Option<f64> {
    match monitor {
        DecoherenceMonitor::Ideal if !reports_purity => None,
        monitor => readings.reading(monitor),
    }
}

/// [`CqamError::MonitorUnavailable`] if `instr` reads df while it is
/// unknown (see [`ProgramStateWord::df_unknown`](crate::psw::ProgramStateWord::df_unknown)).
pub fn check_df_read(ctx: &ExecutionContext, instr: &Instruction) -> Result<(), CqamError> {
    if !ctx.psw.df_unknown {
        return Ok(());
    }
    let mut reads_df = false;
    instr.for_each_flag_read(|flag| reads_df |= flag == FlagId::Df);
    if reads_df {
        return Err(CqamError::MonitorUnavailable {
            instruction: instr.to_string(),
            monitor: ctx.config.monitor.name().to_string(),
        });
    }
    Ok(())
}
