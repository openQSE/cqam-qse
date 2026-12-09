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
    /// The value is exactly the unavailable outcomes of these slots, each
    /// at its bit position, and 0 elsewhere: (slot, position) for the
    /// first `exact_len`; the rest are (0, 0).
    exact: [(u8, u8); EXACT_TERMS],
    exact_len: u8,
}

/// The most outcomes a value can be known to be exactly (see
/// [`MeasTag::exact_bits`]).
pub const EXACT_TERMS: usize = 4;

impl MeasTag {
    /// A value that owes nothing to a mid-circuit measurement.
    pub const NONE: MeasTag = MeasTag {
        latest: None,
        slots: 0,
        unslotted: false,
        exact: [(0, 0); EXACT_TERMS],
        exact_len: 0,
    };

    /// The tag of an outcome measured at `cycle`: `available` unless the
    /// backend cannot feed it back while its circuit runs (and cannot
    /// postselect it either).
    pub fn outcome(cycle: usize, available: bool) -> MeasTag {
        MeasTag { latest: Some(cycle), unslotted: !available, ..MeasTag::NONE }
    }

    /// The tag of an unavailable outcome measured at `cycle` that the
    /// backend can postselect, in its slot `slot` (0 to 63): the value is
    /// exactly that outcome.
    pub fn pending(cycle: usize, slot: u8) -> MeasTag {
        match 1u64.checked_shl(u32::from(slot)) {
            Some(bit) => {
                let mut exact = [(0, 0); EXACT_TERMS];
                exact[0] = (slot, 0);
                MeasTag { latest: Some(cycle), slots: bit, exact, exact_len: 1, ..MeasTag::NONE }
            }
            None => MeasTag::outcome(cycle, false),
        }
    }

    /// The tag of a value computed from values tagged `self` and `other`:
    /// the later of their latest measurements, and the unavailable outcomes
    /// of both. It is not known to be exactly any outcomes.
    #[must_use]
    pub fn join(self, other: MeasTag) -> MeasTag {
        MeasTag {
            latest: self.latest.max(other.latest),
            slots: self.slots | other.slots,
            unslotted: self.unslotted || other.unslotted,
            ..MeasTag::NONE
        }
    }

    /// The unavailable outcomes the value is exactly, as (slot, bit
    /// position) pairs: bit `position` of the value is the outcome in
    /// `slot`, and its other bits are 0. Empty if it is not known to be.
    pub fn exact_bits(&self) -> &[(u8, u8)] {
        &self.exact[..usize::from(self.exact_len)]
    }

    /// The tag of the value shifted left by `amount`: still exact if every
    /// outcome's bit stays in the value.
    #[must_use]
    pub fn shifted(self, amount: u32) -> MeasTag {
        let mut tag = self;
        for term in &mut tag.exact[..usize::from(self.exact_len)] {
            match u8::try_from(u32::from(term.1) + amount) {
                Ok(position) if position < 64 => term.1 = position,
                _ => return self.join(MeasTag::NONE),
            }
        }
        tag
    }

    /// The tag of the sum of values tagged `self` and `other` whose bits do
    /// not overlap (their OR, XOR and sum then agree): exact if both are,
    /// their outcomes' bits differ, and there are at most [`EXACT_TERMS`].
    #[must_use]
    pub fn combined(self, other: MeasTag) -> MeasTag {
        let mut tag = self.join(other);
        let (a, b) = (self.exact_bits(), other.exact_bits());
        let overlap = a.iter().any(|x| b.iter().any(|y| x.1 == y.1));
        if a.is_empty() || b.is_empty() || overlap || a.len() + b.len() > EXACT_TERMS {
            return tag;
        }
        tag.exact[..a.len()].copy_from_slice(a);
        tag.exact[a.len()..a.len() + b.len()].copy_from_slice(b);
        tag.exact_len = self.exact_len + other.exact_len;
        tag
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
