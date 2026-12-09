//! Measurement tags: what a classical value owes to mid-circuit
//! measurements.
//!
//! Every register, every arithmetic flag and every CMEM cell carries a tag.
//! A value computed by an instruction takes the join of the tags of the
//! values the instruction read; a `qmeas` outcome takes a fresh tag naming
//! the cycle of the measurement. A tag therefore says whether a value
//! depends on a mid-circuit measurement, how recent the latest such
//! measurement is, and whether any of the outcomes it depends on is
//! unavailable: measured on a backend that cannot feed an outcome back
//! while its circuit runs. This is dynamic information-flow tracking, as
//! taint tracking does for untrusted input; flows through branches are not
//! followed (a branch on a tagged value is itself the use that matters).

/// What a value owes to mid-circuit measurements: nothing ([`MeasTag::NONE`]),
/// or the cycle of the latest measurement it depends on, and whether some
/// outcome it depends on is unavailable.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MeasTag {
    latest: Option<usize>,
    unavailable: bool,
}

impl MeasTag {
    /// A value that owes nothing to a mid-circuit measurement.
    pub const NONE: MeasTag = MeasTag { latest: None, unavailable: false };

    /// The tag of an outcome measured at `cycle`: `available` unless the
    /// backend cannot feed it back while its circuit runs.
    pub fn outcome(cycle: usize, available: bool) -> MeasTag {
        MeasTag { latest: Some(cycle), unavailable: !available }
    }

    /// The tag of a value computed from values tagged `self` and `other`:
    /// the later of their latest measurements, unavailable if either is.
    #[must_use]
    pub fn join(self, other: MeasTag) -> MeasTag {
        MeasTag {
            latest: self.latest.max(other.latest),
            unavailable: self.unavailable || other.unavailable,
        }
    }

    /// Whether the value depends on a mid-circuit measurement.
    pub fn is_measured(self) -> bool {
        self.latest.is_some()
    }

    /// Whether some outcome the value depends on is unavailable.
    pub fn is_unavailable(self) -> bool {
        self.unavailable
    }

    /// The cycle of the latest measurement the value depends on, if any.
    pub fn latest(self) -> Option<usize> {
        self.latest
    }
}

impl FromIterator<MeasTag> for MeasTag {
    /// The join of the tags (`NONE` for none).
    fn from_iter<I: IntoIterator<Item = MeasTag>>(iter: I) -> MeasTag {
        iter.into_iter().fold(MeasTag::NONE, MeasTag::join)
    }
}
