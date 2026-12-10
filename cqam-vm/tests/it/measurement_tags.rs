//! Measurement tags: a `qmeas` outcome's tag follows it through registers,
//! flags and memory, and the uses of outcomes are counted by kind.

use cqam_core::parser::parse_program;
use cqam_core::quantum_backend::QuantumBackend;
use cqam_core::tag::MeasTag;
use cqam_sim::backend::SimulationBackend;
use cqam_vm::context::ExecutionContext;
use cqam_vm::ecall::new_capture;
use cqam_vm::fork::ForkManager;
use cqam_vm::tags::OutcomeUses;

/// Run `source` on the simulator (seeded), its output captured; the context
/// after it halts.
fn run(source: &str) -> ExecutionContext {
    let parsed = parse_program(source).expect("parse");
    let mut ctx = ExecutionContext::new(parsed.instructions);
    ctx.load_sections(Some(&parsed.data_section), &parsed.shared_section).unwrap();
    ctx.output_capture = Some(new_capture());
    let mut backend = SimulationBackend::new();
    backend.set_rng_seed(1);
    cqam_vm::step::run(&mut ctx, &mut ForkManager::new(), &mut backend).expect("run");
    ctx
}

/// A program measuring qubit 0 of a |+> state into r1 (r0 = 0, r9 = 1),
/// then running `rest`.
fn measured(rest: &str) -> String {
    format!(
        "#! qubits 2\nqprep q0, zero\nildi r0, 0\nildi r9, 1\nqhadm q0, q0, r9\n\
         qmeas r1, q0, r0\n{}\nhalt\n",
        rest
    )
}

#[test]
fn an_outcome_is_tagged_with_its_cycle() {
    let ctx = run("#! qubits 2\nqprep q0, zero\nildi r0, 0\nqmeas r1, q0, r0\nhalt\n");
    let tag = ctx.iregs.tag(1);
    assert!(tag.is_measured() && !tag.is_unavailable(), "{:?}", tag);
    assert_eq!(tag.latest(), Some(3), "qmeas is the third instruction: cycle 3");
    assert!(ctx.psw.arith_tags[0].is_measured(), "zf comes from the outcome");
    assert!(!ctx.iregs.tag(0).is_measured(), "the qubit index is not an outcome");
}

#[test]
fn a_program_without_qmeas_tags_nothing() {
    let ctx =
        run("#! qubits 2\nqprep q0, uniform\nqobserve h0, q0, sample\nhreduce modev, h0, r1\n\
                   ieq r2, r1, r1\nhalt\n");
    assert!(!ctx.tags_live);
    assert_eq!(ctx.iregs.tag(1), MeasTag::NONE, "an observation ends the circuit: no feedback");
    assert_eq!(ctx.outcome_uses, OutcomeUses::default());
}

#[test]
fn tags_follow_arithmetic_and_overwrites_clear_them() {
    let ctx = run(&measured("iadd r2, r1, r0\ncvtif f1, r2\nildi r3, 5\nimov r4, r3\nildi r1, 7"));
    assert!(ctx.iregs.tag(2).is_measured(), "computed from the outcome");
    assert!(ctx.fregs.tag(1).is_measured(), "converted from it");
    assert!(!ctx.iregs.tag(3).is_measured() && !ctx.iregs.tag(4).is_measured());
    assert!(!ctx.iregs.tag(1).is_measured(), "overwritten by a constant");
}

#[test]
fn tags_follow_values_through_memory() {
    let ctx = run(&measured("istr r1, 100\nildm r2, 100\nildi r5, 7\nistr r5, 100\nildm r3, 100"));
    assert!(ctx.iregs.tag(2).is_measured(), "loaded while the cell held the outcome");
    assert!(!ctx.iregs.tag(3).is_measured(), "the cell was overwritten untagged");
    assert!(ctx.cmem_tags.is_empty());
}

#[test]
fn flags_take_the_tag_of_the_instruction_that_set_them() {
    let ctx = run(&measured("icmpi r1, 1\nildi r2, 0\nicmp r2, r2"));
    assert!(!ctx.psw.arith_tags[0].is_measured(), "the last icmp read no outcome");
    let ctx = run(&measured("icmpi r1, 1"));
    assert!(ctx.psw.arith_tags[0].is_measured() && ctx.psw.arith_tags[1].is_measured());
}

#[test]
fn branches_on_outcomes_are_counted() {
    let ctx = run(&measured("jif r1, a\na:\nicmpi r1, 0\njeq b\nb:\nildi r2, 0\njif r2, c\nc:"));
    assert_eq!(ctx.outcome_uses.branches, 2, "jif r1 and jeq after icmpi r1; not jif r2");
}

#[test]
fn quantum_operands_from_outcomes_are_counted() {
    let ctx =
        run(&measured("qflip q0, q0, r1\nqflip q0, q0, r9\nishl r2, r1, 1\nqphase q0, q0, r2"));
    assert_eq!(ctx.outcome_uses.quantum, 2, "the masks from r1, not r9");
}

#[test]
fn outputs_count_only_the_registers_printed() {
    let source = format!(
        ".data\nwith:\n    .ascii \"%d\\n\"\nwithout:\n    .ascii \"no outcome\\n\"\n.code\n{}",
        measured(
            "imov r2, r1\nildi r0, @with\nildi r1, @with.strlen\necall print_str\n\
             imov r3, r2\nildi r2, 4\nildi r0, @without\nildi r1, @without.strlen\necall print_str"
        )
    );
    let ctx = run(&source);
    assert_eq!(ctx.outcome_uses.outputs, 1, "the second string prints no register");
}

#[test]
fn a_string_printed_with_s_owes_the_outcome_it_holds() {
    // The outcome, as '0' or '1', in a string's cell: %s (or %#s) prints
    // it. The second call prints a string no outcome wrote.
    for (print, s) in [("print_str", "%s"), ("eprint_str", "%s"), ("print_str", "%#s")] {
        let source = format!(
            ".data\nfmt:\n    .ascii \"{s}\\n\"\nbit:\n    .ascii \"?\"\nplain:\n    .ascii \"-\"\n.code\n{}",
            measured(&format!(
                "ildi r5, 48\niadd r5, r5, r1\nistr r5, @bit\nildi r2, @bit\nildi r0, @fmt\n\
                 ildi r1, @fmt.strlen\necall {print}\nildi r2, @plain\necall {print}"
            ))
        );
        let ctx = run(&source);
        assert_eq!(
            ctx.outcome_uses.outputs, 1,
            "{print} {s}: the first string's cell holds the outcome"
        );
    }
}

#[test]
fn dump_regs_owes_the_outcome_a_flag_holds() {
    // Only ZF holds the outcome when dump_regs prints it.
    let ctx = run(&measured("isub r5, r1, r9\nildi r1, 0\nildi r5, 0\necall dump_regs"));
    assert_eq!(ctx.outcome_uses.outputs, 1);
}

#[test]
fn an_array_printed_owes_the_outcomes_it_holds() {
    // The outcome stored at 501, inside the array 500..503; then an array
    // no outcome wrote.
    let ctx = run(&measured(
        "istr r1, 501\nildi r0, 500\nildi r1, 3\nildi r2, 0\nildi r3, -1\necall print_array\n\
         ildi r0, 600\necall print_array",
    ));
    assert_eq!(ctx.outcome_uses.outputs, 1);
}

#[test]
fn addresses_from_outcomes_are_counted() {
    let ctx = run(&measured("iadd r2, r1, r9\nildi r3, 100\nistrx r3, r2\nildx r4, r9"));
    assert_eq!(ctx.outcome_uses.addresses, 1, "istrx at r2; ildx at r9 is untagged");
    assert_eq!(ctx.outcome_uses.total(), 1);
}

#[test]
fn a_table_written_from_an_outcome_tags_a_kernel() {
    // perm reads its table from CMEM: sigma = (r1, 1 - r1, 2, 3), a
    // permutation chosen by the outcome, is feedback.
    let ctx = run(&measured(
        "istr r1, 200\nisub r2, r9, r1\nistr r2, 201\nildi r5, 2\nistr r5, 202\n\
         ildi r5, 3\nistr r5, 203\nildi r6, 200\nqkernel perm, q0, q0, r6, r0",
    ));
    assert_eq!(ctx.outcome_uses.quantum, 1);
}

#[test]
fn every_thread_s_uses_are_counted_at_hmerge() {
    // Each of 3 threads measures and branches on its outcome once; thread 0
    // also does so once before the fork.
    let source = "#! qubits 2\nqprep q0, zero\nildi r0, 0\nqmeas r1, q0, r0\njif r1, a\na:\nqobserve h0, q0\nhfork\n\
                  qprep q1, zero\nqmeas r2, q1, r0\njif r2, b\nb:\nqobserve h1, q1\nhmerge\nhalt\n";
    let parsed = parse_program(source).expect("parse");
    let mut ctx = ExecutionContext::new(parsed.instructions);
    ctx.thread_count = 3;
    let mut backend = SimulationBackend::new();
    backend.set_rng_seed(1);
    cqam_vm::step::run(&mut ctx, &mut ForkManager::new(), &mut backend).expect("run");
    assert_eq!(ctx.outcome_uses.branches, 4, "1 before the fork, 1 per thread in it");
}

/// `hreduce expct` reads its eigenvalues from its base up to the
/// distribution's largest outcome, not every tagged cell.
#[test]
fn expct_reads_only_its_table() {
    let read = |base: i32| {
        run(&measured(&format!(
            "istr r1, 500\nqobserve h0, q0\nildi r0, {base}\nhreduce expct, h0, f0"
        )))
    };
    assert!(!read(100).fregs.tag(0).is_measured(), "cells 100..104 are untagged");
    assert!(read(500).fregs.tag(0).is_measured(), "cell 500 holds the outcome");
}

/// `qprepsm` reads 4 cells a qubit from its base, not every tagged cell.
#[test]
fn qprepsm_reads_only_its_amplitudes() {
    let prep = |base: i32| {
        run(&measured(&format!(
            "istr r1, 500\nfldi f1, 1\nfstr f1, {base}\nqprep q1, zero\nildi r2, {base}\n\
             qprepsm q1, r2, r9"
        )))
    };
    assert_eq!(prep(100).outcome_uses.quantum, 0, "cells 100..104 are untagged");
    assert_eq!(prep(497).outcome_uses.quantum, 1, "cell 500 is the fourth of 497..501");
}
