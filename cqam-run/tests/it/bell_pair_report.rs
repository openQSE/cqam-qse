//! The hardware-gap report's line on Bell pairs: those `qstore` and
//! `qload` spent, failed heralded attempts included.

use cqam_run::report::gap_lines;
use cqam_vm::context::{BellPairs, ExecutionContext};

fn bell_line(ctx: &ExecutionContext) -> Option<String> {
    gap_lines(ctx, true).into_iter().find(|line| line.contains("Bell pairs"))
}

#[test]
fn the_report_counts_the_pairs_and_the_failed_attempts() {
    let mut ctx = ExecutionContext::new(vec![]);
    assert_eq!(bell_line(&ctx), None, "no teleportation, no line");
    ctx.config.bell_pair_budget = 256;
    ctx.bell_pairs = BellPairs { transfers: 2, pairs: 2 };
    assert_eq!(
        bell_line(&ctx).unwrap(),
        "  Bell pairs (processor to QMEM): 2 spent of a budget of 256 on 2 teleportations \
         (qstore, qload)"
    );
    ctx.config.bell_pair_budget = 0;
    ctx.bell_pairs = BellPairs { transfers: 1, pairs: 5 };
    assert_eq!(
        bell_line(&ctx).unwrap(),
        "  Bell pairs (processor to QMEM): 5 spent on 1 teleportation (qstore, qload); 4 on \
         failed attempts (heralded)"
    );
}
