//! Integration tests: `.shared` sections placed with `.org`, run through the
//! full parse -> preload -> HFORK/HMERGE pipeline.

use cqam_core::parser::parse_program;
use cqam_run::runner::run_program_with_data;
use cqam_run::simconfig::SimConfig;

/// Four threads; `.data` at CMEM[0], `.shared` moved up to 2000 with `.org`.
/// Each thread writes private scratch at 3000 outside an atomic section, and
/// in its turn sums the shared inputs into `total` (each writes the same).
const SOURCE: &str = "\
#! qubits 1
#! threads 4
.data
    .i64 11, 22
.shared
    .org 2000
vals:
    .i64 0, 10, 20, 30
total:
    .i64 0
.code
    HFORK
    ITID R2
    ISTR R2, 3000
    HATMS
    ILDM R5, 2000
    ILDM R6, 2001
    IADD R5, R5, R6
    ILDM R6, 2002
    IADD R5, R5, R6
    ILDM R6, 2003
    IADD R5, R5, R6
    ISTR R5, @total
    HATME
    HMERGE
    HALT
";

#[test]
fn shared_section_with_org_runs_threaded() {
    let parsed = parse_program(SOURCE).unwrap();
    let config = SimConfig { max_cycles: Some(10_000), rng_seed: Some(42), ..SimConfig::default() };
    let result = run_program_with_data(
        parsed.instructions,
        &config,
        &parsed.metadata,
        &parsed.data_section,
        &parsed.shared_section,
    )
    .unwrap_or_else(|e| panic!("program failed: {:?}", e));
    let ctx = result.ctx();

    // The shared region is exactly the .shared cells, as (base, size).
    assert_eq!(ctx.shared_region, Some((2000, 5)));
    // .data was not overwritten by .shared preloading.
    assert_eq!((ctx.cmem.load(0), ctx.cmem.load(1)), (11, 22));
    // The sum was written back from shared memory after HMERGE.
    assert_eq!(ctx.cmem.load(2004), 60);
}

/// Every thread runs the atomic section once, in thread-ID order, and sees
/// what the threads before it wrote: each adds its ID + 1 to `sum` and
/// appends its ID to `log`.
const TURNS: &str = "\
#! qubits 1
#! threads 4
.shared
sum:
    .i64 0
count:
    .i64 0
log:
    .i64 -1, -1, -1, -1
.code
    hfork
    itid r2
    hatms
    ildm r5, @sum
    iadd r5, r5, r2
    iinc r5, r5
    istr r5, @sum
    ildm r6, @count
    ildi r7, @log
    iadd r7, r7, r6
    istrx r2, r7
    iinc r6, r6
    istr r6, @count
    hatme
    ildm r8, @sum
    hmerge
    halt
";

#[test]
fn every_thread_runs_the_atomic_section_in_turn() {
    let parsed = parse_program(TURNS).unwrap();
    let config = SimConfig { max_cycles: Some(10_000), rng_seed: Some(1), ..SimConfig::default() };
    let result = run_program_with_data(
        parsed.instructions,
        &config,
        &parsed.metadata,
        &parsed.data_section,
        &parsed.shared_section,
    )
    .unwrap_or_else(|e| panic!("program failed: {:?}", e));
    let ctx = result.ctx();
    let (base, _) = ctx.shared_region.unwrap();
    let cells: Vec<i64> = (0..6).map(|i| ctx.cmem.load(base + i)).collect();
    // sum = 1 + 2 + 3 + 4, count = 4, log = thread IDs in order.
    assert_eq!(cells, [10, 4, 0, 1, 2, 3]);
    // After hatme, every thread reads the committed sum.
    assert_eq!(ctx.iregs.get(8).unwrap(), 10);
}
