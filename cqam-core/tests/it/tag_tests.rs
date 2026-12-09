//! Measurement tags: the join, and a register's tag from the write tag.

use cqam_core::register::IntRegFile;
use cqam_core::tag::MeasTag;

#[test]
fn the_join_keeps_the_latest_cycle_and_any_unavailable_outcome() {
    let early = MeasTag::outcome(3, true);
    let late_unavailable = MeasTag::outcome(9, false);
    let joined = early.join(late_unavailable);
    assert_eq!(joined.latest(), Some(9));
    assert!(joined.is_measured() && joined.is_unavailable());
    assert_eq!(early.join(MeasTag::NONE), early);
    assert_eq!(MeasTag::NONE.join(MeasTag::NONE), MeasTag::NONE);
    assert!(!MeasTag::NONE.is_measured());
    let collected: MeasTag =
        [early, MeasTag::NONE, MeasTag::outcome(5, true)].into_iter().collect();
    assert_eq!(collected, MeasTag::outcome(5, true));
}

#[test]
fn a_write_takes_the_write_tag() {
    let mut regs = IntRegFile::new();
    regs.set_write_tag(MeasTag::outcome(4, true));
    regs.set(2, 1).unwrap();
    regs.set_write_tag(MeasTag::NONE);
    regs.set(3, 1).unwrap();
    assert_eq!(regs.tag(2), MeasTag::outcome(4, true));
    assert_eq!(regs.tag(3), MeasTag::NONE);
    assert_eq!(regs.tag(200), MeasTag::NONE, "past the end");
    regs.set(2, 0).unwrap();
    assert_eq!(regs.tag(2), MeasTag::NONE, "overwritten untagged");
}
