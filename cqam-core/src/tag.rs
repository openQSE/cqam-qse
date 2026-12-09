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
//! while its circuit runs. An unavailable outcome the backend can
//! postselect has a slot, and the tag keeps the slots of those it depends
//! on, so that a use can fix them. This is dynamic information-flow tracking, as
//! taint tracking does for untrusted input; flows through branches are not
//! followed (a branch on a tagged value is itself the use that matters).

/// What a value owes to mid-circuit measurements: nothing ([`MeasTag::NONE`]),
/// or the cycle of the latest measurement it depends on, and which of the
/// outcomes it depends on are unavailable.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MeasTag {
    latest: Option<usize>,
    /// Bit s: it depends on the unavailable outcome in the backend's
    /// postselection slot s.
    slots: u64,
    /// It depends on an unavailable outcome with no slot: nothing can fix
    /// it.
    unslotted: bool,
}

impl MeasTag {
    /// A value that owes nothing to a mid-circuit measurement.
    pub const NONE: MeasTag = MeasTag { latest: None, slots: 0, unslotted: false };

    /// The tag of an outcome measured at `cycle`: `available` unless the
    /// backend cannot feed it back while its circuit runs (and cannot
    /// postselect it either).
    pub fn outcome(cycle: usize, available: bool) -> MeasTag {
        MeasTag { latest: Some(cycle), slots: 0, unslotted: !available }
    }

    /// The tag of an unavailable outcome measured at `cycle` that the
    /// backend can postselect, in its slot `slot` (0 to 63).
    pub fn pending(cycle: usize, slot: u8) -> MeasTag {
        match 1u64.checked_shl(u32::from(slot)) {
            Some(bit) => MeasTag { latest: Some(cycle), slots: bit, unslotted: false },
            None => MeasTag::outcome(cycle, false),
        }
    }

    /// The tag of a value computed from values tagged `self` and `other`:
    /// the later of their latest measurements, and the unavailable outcomes
    /// of both.
    #[must_use]
    pub fn join(self, other: MeasTag) -> MeasTag {
        MeasTag {
            latest: self.latest.max(other.latest),
            slots: self.slots | other.slots,
            unslotted: self.unslotted || other.unslotted,
        }
    }

    /// Whether the value depends on a mid-circuit measurement.
    pub fn is_measured(self) -> bool {
        self.latest.is_some()
    }

    /// Whether some outcome the value depends on is unavailable.
    pub fn is_unavailable(self) -> bool {
        self.slots != 0 || self.unslotted
    }

    /// The postselection slots of the unavailable outcomes the value
    /// depends on, if they all have one (and there is one): fixing them
    /// makes it available. `None` if some has none, or none is unavailable.
    pub fn postselectable(self) -> Option<u64> {
        (self.slots != 0 && !self.unslotted).then_some(self.slots)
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
