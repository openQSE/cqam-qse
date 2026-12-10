//! What the print `ecall`s write, and the strings they refuse.

use cqam_core::complex::C64;
use cqam_core::instruction::Instruction;
use cqam_core::parser::parse_program;
use cqam_sim::backend::SimulationBackend;
use cqam_vm::context::ExecutionContext;
use cqam_vm::ecall::{OutputStream, drain_capture, new_capture};
use cqam_vm::fork::ForkManager;

/// Run `source`: what it printed to stdout, or the error that stopped it.
fn printed(source: &str) -> Result<String, String> {
    let (text, result) = printed_by(source, 1);
    result.map(|()| text)
}

/// Run `source` with `threads` threads: what it printed to stdout, and
/// whether it ran to its end or the error that stopped it.
fn printed_by(source: &str, threads: u16) -> (String, Result<(), String>) {
    let (_, text, result) = run_by(source, threads);
    (text, result)
}

/// Run `source` with `threads` threads: the context it ended with, what
/// it printed to stdout, and whether it ran to its end.
fn run_by(source: &str, threads: u16) -> (ExecutionContext, String, Result<(), String>) {
    let parsed = parse_program(source).expect("parse");
    let mut ctx = ExecutionContext::new(parsed.instructions);
    ctx.load_sections(Some(&parsed.data_section), &parsed.shared_section).expect("sections");
    ctx.thread_count = threads;
    let capture = new_capture();
    ctx.output_capture = Some(capture.clone());
    let mut backend = SimulationBackend::new();
    let mut fork_mgr = ForkManager::new();
    let result = cqam_vm::step::run(&mut ctx, &mut fork_mgr, &mut backend);
    // As cqam-run's does, the manager ends a region the run left.
    drop(fork_mgr);
    let text = drain_capture(&capture)
        .into_iter()
        .filter(|o| o.stream == OutputStream::Stdout)
        .map(|o| o.text)
        .collect();
    (ctx, text, result.map(|_| ()).map_err(|e| e.to_string()))
}

/// A program that runs `setup`, then prints the string `text` (as an
/// `.ascii` directive writes it) with `print_str`.
fn print_str(text: &str, setup: &str) -> String {
    format!(
        ".data\ns:\n    .ascii \"{text}\"\nt:\n    .ascii \"ψ\"\n.code\n{setup}\n\
         ildi r0, @s\nildi r1, @s.strlen\necall print_str\nhalt\n"
    )
}

#[test]
fn utf8_text_prints_as_written() {
    assert_eq!(printed(&print_str("ψ: |0⟩, é\\n", "")).unwrap(), "ψ: |0⟩, é\n");
}

#[test]
fn a_string_holds_its_utf8_bytes() {
    // ψ is two bytes, so two cells.
    let source = print_str(
        "%d %d %d",
        "ildi r2, @t.strlen\nildm r3, @t\nildi r9, @t\niinc r9, r9\nildx r4, r9",
    );
    assert_eq!(printed(&source).unwrap(), "2 207 136");
}

#[test]
fn a_cell_that_is_not_a_byte_stops_print_str() {
    let err = printed(&print_str("ab", "ildi r2, 968\nistr r2, @s")).unwrap_err();
    assert!(err.contains("holds 968, not a byte"), "{err}");
}

#[test]
fn bytes_that_are_not_utf8_stop_print_str() {
    let err = printed(&print_str("ab", "ildi r2, 255\nistr r2, @s")).unwrap_err();
    assert!(err.contains("not UTF-8"), "{err}");
}

#[test]
fn a_specifier_past_the_register_file_stops_print_str() {
    // r2..r15 hold 14 integers; the 15th %d would print r16.
    let err = printed(&print_str(&"%d ".repeat(15), "")).unwrap_err();
    assert!(err.contains("r16, past the register file's end"), "{err}");
    assert_eq!(printed(&print_str(&"%d".repeat(14), "")).unwrap(), "0".repeat(14));
}

/// A program that loads r0 with `setup` and prints it with `print_char`.
fn print_char(setup: &str) -> Result<String, String> {
    printed(&format!("{setup}\necall print_char\nhalt\n"))
}

#[test]
fn print_char_prints_a_unicode_character() {
    assert_eq!(print_char("ildi r0, 72").unwrap(), "H");
    assert_eq!(print_char("ildi r0, 233").unwrap(), "é");
    assert_eq!(print_char("ildi r0, 968").unwrap(), "ψ");
}

#[test]
fn print_char_refuses_what_is_not_a_character() {
    // -1, and 0x110000, one past the last code point.
    for (setup, code) in [("ildi r0, -1", -1), ("ildi r0, 17\nishl r0, r0, 16", 0x110000)] {
        let err = print_char(setup).unwrap_err();
        assert!(err.contains(&format!("r0 = {code} is not a Unicode character")), "{err}");
    }
}

#[test]
fn an_unknown_specifier_stops_print_str() {
    for (text, at) in [("%q", 0), ("p=%.f", 2), ("50% off", 2), ("%.123f", 0)] {
        let err = printed(&print_str(text, "")).unwrap_err();
        assert!(err.contains("unknown format specifier"), "{text}: {err}");
        assert!(err.contains(&format!("at byte {at} of the string")), "{text}: {err}");
    }
    let err = printed(&print_str("%.4d", "")).unwrap_err();
    assert!(err.contains("\"%.4d\" at byte 0"), "{err}");
}

#[test]
fn a_percent_sign_that_ends_the_string_prints() {
    assert_eq!(printed(&print_str("100%", "")).unwrap(), "100%");
    assert_eq!(printed(&print_str("100%%", "")).unwrap(), "100%");
}

/// What format string `fmt` prints after `setup` sets the registers.
fn rendered(fmt: &str, setup: impl FnOnce(&mut ExecutionContext)) -> Result<String, String> {
    let mut ctx = ExecutionContext::new(vec![Instruction::Halt]);
    setup(&mut ctx);
    cqam_vm::format::render(&ctx, fmt.as_bytes()).map_err(|e| e.to_string())
}

#[test]
fn a_braced_specifier_prints_the_register_it_names() {
    let text = rendered("%{r7} %{f3:.4} %{R7:d} %{z1:.2} %{z1:c} %{f3:f}", |ctx| {
        ctx.iregs.set(7, 42).unwrap();
        ctx.fregs.set(3, 2.0 / 3.0).unwrap();
        ctx.zregs.set(1, C64(0.5, -0.25)).unwrap();
    });
    assert_eq!(text.unwrap(), "42 0.6667 42 0.50 - i0.25 0.5 - i0.25 0.6666666666666666");
}

#[test]
fn a_braced_specifier_moves_no_cursor() {
    let text = rendered("%d %{r2} %d %{r9}", |ctx| {
        ctx.iregs.set(2, 1).unwrap();
        ctx.iregs.set(3, 2).unwrap();
        ctx.iregs.set(9, 9).unwrap();
    });
    assert_eq!(text.unwrap(), "1 1 2 9");
}

#[test]
fn a_bad_braced_specifier_is_an_error() {
    for fmt in ["%{r16}", "%{q1}", "%{r7:f}", "%{r7:.3}", "%{f1", "%{f1:.}", "%{z2:d}", "%{}"] {
        let err = rendered(fmt, |_| {}).unwrap_err();
        assert!(err.contains("unknown format specifier \"%{"), "{fmt}: {err}");
    }
}

#[test]
fn e_prints_an_exponent() {
    let text = rendered("%e %.3e %e %.2e %e", |ctx| {
        for (r, v) in [(1, 2.5e-7), (2, 2.5e-7), (3, 1e-300), (4, 12345.678), (5, -0.0)] {
            ctx.fregs.set(r, v).unwrap();
        }
    });
    assert_eq!(text.unwrap(), "2.5e-7 2.500e-7 1e-300 1.23e4 0e0");
}

#[test]
fn g_prints_the_shorter_form() {
    let values = [2.5e-7, 0.0001, 123456.0, 1e20, 0.00012345, 1234567.0, 2.5, 99.9, -0.0];
    let text = rendered("%g %g %g %g %.3g %.3g %.3g %.2g %g", |ctx| {
        for (r, v) in values.iter().enumerate() {
            ctx.fregs.set(r as u8 + 1, *v).unwrap();
        }
    });
    assert_eq!(text.unwrap(), "2.5e-7 0.0001 123456 1e20 0.000123 1.23e6 2.5 1e2 0");
}

#[test]
fn a_braced_complex_register_prints_its_parts_as_e_or_g() {
    // -0.00012 to one decimal is 0.0, which has no sign.
    let text = rendered("%{z0:.2e} %{z0:g} %{z0:.1f}", |ctx| {
        ctx.zregs.set(0, C64(1234.5, -0.00012)).unwrap();
    });
    assert_eq!(text.unwrap(), "1.23e3 - i1.20e-4 1234.5 - i0.00012 1234.5 + i0.0");
}

#[test]
fn flags_and_a_width_lay_a_value_out() {
    let text = rendered(
        "[%5d] [%-5d] [%05d] [%+d] [%+d] [%8.3f] [%-8.2f] [%+.2f] [%08.3f] [%+08.2f]",
        |ctx| {
            for (r, v) in [(2, 42), (3, 42), (4, -42), (5, 7), (6, -7)] {
                ctx.iregs.set(r, v).unwrap();
            }
            for (r, v) in [(1, 1.23456), (2, 2.5), (3, -0.001), (4, -1.23456), (5, 2.5)] {
                ctx.fregs.set(r, v).unwrap();
            }
        },
    );
    // -0.001 rounds to 0.00, which takes a + as any other zero.
    assert_eq!(
        text.unwrap(),
        "[   42] [42   ] [-0042] [+7] [-7] [   1.235] [2.50    ] [+0.00] [-001.235] [+0002.50]"
    );
}

#[test]
fn a_braced_specifier_takes_flags_and_a_width() {
    let text = rendered("[%{r7:6}] [%{f3:-9.4}] [%{z0:+.1}] [%{z0:16.1}] [%{f3:+}]", |ctx| {
        ctx.iregs.set(7, 5).unwrap();
        ctx.fregs.set(3, 2.0 / 3.0).unwrap();
        ctx.zregs.set(0, C64(1.0, -0.5)).unwrap();
    });
    assert_eq!(
        text.unwrap(),
        "[     5] [0.6667   ] [+1.0 - i0.5] [      1.0 - i0.5] [+0.6666666666666666]"
    );
}

#[test]
fn a_value_wider_than_its_width_prints_whole() {
    let text = rendered("[%2d] [%3.4f]", |ctx| {
        ctx.iregs.set(2, 12345).unwrap();
        ctx.fregs.set(1, 1.23456).unwrap();
    });
    assert_eq!(text.unwrap(), "[12345] [1.2346]");
}

#[test]
fn flags_that_do_not_suit_a_conversion_are_errors() {
    // Zeros cannot pad a complex number; a width has at most two digits.
    for fmt in ["%08c", "%{z0:08.1}", "%123d"] {
        let err = rendered(fmt, |_| {}).unwrap_err();
        assert!(err.contains("unknown format specifier"), "{fmt}: {err}");
    }
}

#[test]
fn b_and_x_print_binary_and_hex() {
    let text = rendered("%b %.4b %x %.4x %08b %{r9:b} %{r9:.2x}", |ctx| {
        ctx.config.default_qubits = 3;
        for (r, v) in [(2, 5), (3, 5), (4, 255), (5, 255), (6, 5), (9, 10)] {
            ctx.iregs.set(r, v).unwrap();
        }
    });
    // %b has the 3 qubits' digits at least: 10 needs 4.
    assert_eq!(text.unwrap(), "101 0101 ff 00ff 00000101 1010 0a");
}

#[test]
fn b_and_x_print_a_negative_integer_s_64_bits() {
    let text = rendered("%x %b", |ctx| {
        ctx.iregs.set(2, -1).unwrap();
        ctx.iregs.set(3, -2).unwrap();
    });
    assert_eq!(text.unwrap(), format!("ffffffffffffffff {}0", "1".repeat(63)));
}

#[test]
fn a_star_precision_is_the_next_integer_argument() {
    let text = rendered("%.*b and %{r9:.*b}, %.*f", |ctx| {
        for (r, v) in [(2, 6), (3, 5), (4, 2), (9, 1), (5, 3)] {
            ctx.iregs.set(r, v).unwrap();
        }
        ctx.fregs.set(1, 2.0 / 3.0).unwrap();
    });
    assert_eq!(text.unwrap(), "000101 and 01, 0.667");
}

#[test]
fn a_star_precision_outside_0_to_99_is_an_error() {
    for v in [100, -1] {
        let err = rendered("%.*b", |ctx| ctx.iregs.set(2, v).unwrap()).unwrap_err();
        assert!(err.contains(&format!("a .* precision of {v} (r2) is not 0-99")), "{err}");
    }
}

#[test]
fn b_and_x_take_no_sign() {
    for fmt in ["%+b", "%{r1:+x}"] {
        let err = rendered(fmt, |_| {}).unwrap_err();
        assert!(err.contains("unknown format specifier"), "{fmt}: {err}");
    }
}

/// A program that prints `fmt` with r2 = the address of the string `word`
/// and r3 = the address of the string "two".
fn print_word(fmt: &str, word: &str) -> Result<String, String> {
    printed(&format!(
        ".data\nf:\n    .ascii \"{fmt}\"\nw:\n    .ascii \"{word}\"\nother:\n    .ascii \"two\"\n.code\n\
         ildi r2, @w\nildi r3, @other\nildi r0, @f\nildi r1, @f.strlen\necall print_str\nhalt\n"
    ))
}

#[test]
fn s_prints_a_string_from_memory() {
    assert_eq!(print_word("check: %s, then %s", "ok").unwrap(), "check: ok, then two");
    // Widths and precisions count characters: ψ|0⟩ is 4, in 8 bytes.
    assert_eq!(print_word("[%5s] [%-5s]", "ψ|0⟩").unwrap(), "[ ψ|0⟩] [two  ]");
    assert_eq!(print_word("[%.2s] [%.9s]", "ψ|0⟩").unwrap(), "[ψ|] [two]");
}

#[test]
fn s_prints_its_string_as_it_is() {
    // A % in the string is text, not a specifier.
    assert_eq!(print_word("%s", "50%% off").unwrap(), "50%% off");
}

#[test]
fn s_refuses_an_address_outside_cmem() {
    let err = rendered("%s", |ctx| ctx.iregs.set(2, -1).unwrap()).unwrap_err();
    assert!(err.contains("a %s string's address -1 is outside CMEM"), "{err}");
}

#[test]
fn s_takes_no_sign_and_no_zeros() {
    for fmt in ["%+s", "%05s"] {
        let err = rendered(fmt, |_| {}).unwrap_err();
        assert!(err.contains("unknown format specifier"), "{fmt}: {err}");
    }
}

/// What `fmt` prints with r2 = the address of a string whose cells are
/// `cells`, then a NUL.
fn print_cells(fmt: &str, cells: &str) -> Result<String, String> {
    printed(&format!(
        ".data\nf:\n    .ascii \"{fmt}\"\nw:\n    .i64 {cells}, 0\n.code\n\
         ildi r2, @w\nimov r3, r2\nimov r4, r2\nildi r0, @f\nildi r1, @f.strlen\n\
         ecall print_str\nhalt\n"
    ))
}

/// "q", the byte 0xF1 (ñ's code point, but not UTF-8 alone), "bit".
const NOT_UTF8: &str = "113, 241, 98, 105, 116";

#[test]
fn s_with_a_hash_escapes_the_bytes_that_are_not_utf8() {
    assert_eq!(print_cells("%#s", NOT_UTF8).unwrap(), "q\\xF1bit");
    // The braced form, and a precision: an escape counts as one character
    // and is never cut. A width counts what prints.
    assert_eq!(
        print_cells("%{r2:#s} %#.2s [%-#9s] [%{r4:#.3s}]", NOT_UTF8).unwrap(),
        "q\\xF1bit q\\xF1 [q\\xF1bit ] [q\\xF1b]"
    );
    // Each byte of a sequence cut short: ⟩ is E2 9F A9.
    assert_eq!(print_cells("%#s", "226, 159, 97").unwrap(), "\\xE2\\x9Fa");
    // UTF-8 prints as %s prints it.
    assert_eq!(print_word("%#s", "ψ|0⟩").unwrap(), "ψ|0⟩");
    // A backslash doubles, so the text `\x41` and the byte 0xF1 differ;
    // it counts as one character. %s prints it as it is.
    let backslashes = "92, 120, 52, 49, 241"; // \x41, then 0xF1
    assert_eq!(print_cells("%#s", backslashes).unwrap(), "\\\\x41\\xF1");
    assert_eq!(print_cells("[%#.2s] [%-#7s]", "92, 97, 98").unwrap(), "[\\\\a] [\\\\ab   ]");
    assert_eq!(print_cells("%s", "92, 120, 52, 49").unwrap(), "\\x41");
}

#[test]
fn s_without_a_hash_refuses_bytes_that_are_not_utf8() {
    let err = print_cells("%s", NOT_UTF8).unwrap_err();
    assert!(err.contains("is not UTF-8 from CMEM["), "{err}");
    assert!(err.contains("%#s prints such bytes as \\xNN"), "{err}");
}

#[test]
fn a_cell_that_is_not_a_byte_stops_s_in_both_forms() {
    for fmt in ["%s", "%#s", "%{r2:#.1s}"] {
        let err = print_cells(fmt, "113, 300").unwrap_err();
        assert!(err.contains("holds 300, not a byte of a string"), "{fmt}: {err}");
    }
}

#[test]
fn only_s_takes_a_hash() {
    for fmt in ["%#d", "%#b", "%#x", "%#f", "%#e", "%#g", "%#c", "%{r2:#d}", "%{f1:#.2}"] {
        let err = rendered(fmt, |_| {}).unwrap_err();
        assert!(err.contains("unknown format specifier"), "{fmt}: {err}");
    }
    let err = rendered("%#d", |_| {}).unwrap_err();
    assert!(err.contains("\"%#d\" at byte 0"), "{err}");
}

#[test]
fn z_is_c() {
    let text = rendered("%z %.1c %.1z %{z0:z}", |ctx| {
        for r in 0..3 {
            ctx.zregs.set(r, C64(f64::from(r), -0.5)).unwrap();
        }
    });
    // One cursor for both: z0, z1, z2.
    assert_eq!(text.unwrap(), "0 - i0.5 1.0 - i0.5 2.0 - i0.5 0 - i0.5");
}

/// A program whose threads print `t<id> a` and `t<id> b` between `hfork`
/// and `hmerge`, a loop between them, with a line before and after.
const REGION: &str = ".data\nbefore:\n    .ascii \"before\\n\"\na:\n    .ascii \"t%d a\\n\"\n\
                      b:\n    .ascii \"t%d b\\n\"\nafter:\n    .ascii \"after\\n\"\n.code\n\
                      ildi r0, @before\nildi r1, @before.strlen\necall print_str\nhfork\nitid r2\n\
                      ildi r0, @a\nildi r1, @a.strlen\necall print_str\nildi r5, 200\nspin:\n\
                      idec r5\njnz spin\nildi r0, @b\nildi r1, @b.strlen\necall print_str\nhmerge\n\
                      ildi r0, @after\nildi r1, @after.strlen\necall print_str\nhalt\n";

#[test]
fn a_region_prints_in_thread_order() {
    let expected = "before\nt0 a\nt0 b\nt1 a\nt1 b\nt2 a\nt2 b\nt3 a\nt3 b\nafter\n";
    for _ in 0..10 {
        let (text, result) = printed_by(REGION, 4);
        result.unwrap();
        assert_eq!(text, expected);
    }
}

#[test]
fn a_halt_inside_a_region_writes_what_it_printed() {
    // hatms is a full barrier: every thread has printed when thread 0, the
    // first in turn, halts; the others are cancelled.
    let source = ".data\nf:\n    .ascii \"t%d\\n\"\n.code\nhfork\nitid r2\nildi r0, @f\n\
                  ildi r1, @f.strlen\necall print_str\nhatms\nildi r4, 0\nieq r5, r2, r4\n\
                  jif r5, stop\nhatme\nhmerge\nhalt\nstop:\nhalt\n";
    let (text, result) = printed_by(source, 3);
    result.unwrap();
    assert_eq!(text, "t0\nt1\nt2\n");
}

#[test]
fn a_worker_s_output_comes_before_its_error() {
    // Thread 1 prints, then prints the character -1, an error; thread 0
    // reaches hmerge.
    let source = ".data\nf:\n    .ascii \"t%d\\n\"\n.code\nhfork\nitid r2\nildi r0, @f\n\
                  ildi r1, @f.strlen\necall print_str\nildi r4, 0\nieq r5, r2, r4\njif r5, merge\n\
                  ildi r0, -1\necall print_char\nmerge:\nhmerge\nhalt\n";
    let (text, result) = printed_by(source, 2);
    let err = result.unwrap_err();
    assert!(err.contains("r0 = -1 is not a Unicode character"), "{err}");
    assert_eq!(text, "t0\nt1\n");
}

#[test]
fn exit_ends_the_program_with_a_status() {
    let (ctx, text, result) =
        run_by("ildi r0, 7\necall exit\nildi r0, 1\necall print_int\nhalt\n", 1);
    result.unwrap();
    assert_eq!((ctx.exit_status, text.as_str()), (Some(7), ""), "nothing runs after it");
    let (ctx, _, _) = run_by("ildi r0, 1\necall print_int\nhalt\n", 1);
    assert_eq!(ctx.exit_status, None, "halt sets no status");
}

#[test]
fn exit_refuses_a_status_outside_0_to_255() {
    for v in [256, -1] {
        let (_, _, result) = run_by(&format!("ildi r0, {v}\necall exit\nhalt\n"), 1);
        let err = result.unwrap_err();
        assert!(err.contains(&format!("r0 = {v} is not an exit status (0-255)")), "{err}");
    }
}

#[test]
fn a_program_s_status_is_the_largest_any_thread_set() {
    // Thread t > 0 exits with 3t; thread 0 with 5, after hmerge.
    let source = "hfork\nitid r2\njif r2, worker\nhmerge\nildi r0, 5\necall exit\nworker:\n\
                  ildi r3, 3\nimul r0, r2, r3\necall exit\n";
    let (ctx, _, result) = run_by(source, 3);
    result.unwrap();
    assert_eq!(ctx.exit_status, Some(6));
}

#[test]
fn eprint_str_prints_a_format_string_to_stderr() {
    let source = ".data\ns:\n    .ascii \"r2 = %d\\n\"\n.code\nildi r2, 5\nildi r0, @s\n\
                  ildi r1, @s.strlen\necall eprint_str\necall print_str\nhalt\n";
    let parsed = parse_program(source).expect("parse");
    let mut ctx = ExecutionContext::new(parsed.instructions);
    ctx.load_sections(Some(&parsed.data_section), &parsed.shared_section).unwrap();
    let capture = new_capture();
    ctx.output_capture = Some(capture.clone());
    let mut backend = SimulationBackend::new();
    cqam_vm::step::run(&mut ctx, &mut ForkManager::new(), &mut backend).unwrap();
    let streams: Vec<_> = drain_capture(&capture).into_iter().map(|o| (o.stream, o.text)).collect();
    assert_eq!(
        streams,
        [
            (OutputStream::Stderr, "r2 = 5\n".to_string()),
            (OutputStream::Stdout, "r2 = 5\n".to_string())
        ]
    );
}

#[test]
fn eprint_str_s_errors_name_it() {
    let source = ".data\ns:\n    .ascii \"%q\"\n.code\nildi r0, @s\nildi r1, @s.strlen\n\
                  ecall eprint_str\nhalt\n";
    let err = printed(source).unwrap_err();
    assert!(err.contains("EPRINT_STR") && err.contains("unknown format specifier"), "{err}");
}

/// What `source` wrote to stderr.
fn stderr_of(source: &str) -> String {
    stderr_after(source, |_| {}).unwrap()
}

/// What `source` wrote to stderr when run after `setup`, or its error.
fn stderr_after(source: &str, setup: impl FnOnce(&mut ExecutionContext)) -> Result<String, String> {
    let parsed = parse_program(source).expect("parse");
    let mut ctx = ExecutionContext::new(parsed.instructions);
    ctx.load_sections(Some(&parsed.data_section), &parsed.shared_section).unwrap();
    setup(&mut ctx);
    let capture = new_capture();
    ctx.output_capture = Some(capture.clone());
    let mut backend = SimulationBackend::new();
    cqam_vm::step::run(&mut ctx, &mut ForkManager::new(), &mut backend)
        .map_err(|e| e.to_string())?;
    Ok(drain_capture(&capture)
        .into_iter()
        .filter(|o| o.stream == OutputStream::Stderr)
        .map(|o| o.text)
        .collect())
}

#[test]
fn dump_regs_lists_every_file_the_flags_and_what_values_owe() {
    // r4 is an outcome (qubit 0 flipped to 1), and r5 = r4 - 1 sets ZF.
    let text = stderr_of(
        "#! qubits 2\nildi r2, 5\nildi r9, 1\ncvtif f1, r9\ncvtfz z0, f1\nqprep q0, zero\n\
         qobserve h0, q0\nqprep q1, zero\nqflip q1, q1, r9\nildi r0, 0\nqmeas r4, q1, r0\n\
         qobserve h1, q1\nisub r5, r4, r9\necall dump_regs\nhalt\n",
    );
    assert_eq!(
        text,
        "  R 2 = 5\n  R 4 = 1 (outcome of cycle 10)\n  R 9 = 1\n  F 1 = 1\n  Z 0 = 1 + i0\n\
         \x20 H 0 = dist, 1 outcome\n  H 1 = dist, 1 outcome\n  flags: ZF (outcome of cycle 10), DF, CF\n"
    );
}

#[test]
fn dump_state_prints_a_pure_state_s_amplitudes() {
    let bell = "#! qubits 2\nildi r1, 1\nqprep q0, zero\nqhadm q0, q0, r1\nqcnot q0, q0, r0, r1\n\
                ildi r0, 0\necall dump_state\nqobserve h0, q0\nhalt\n";
    assert_eq!(
        stderr_of(bell),
        "  Q0: 2 qubits, pure\n  |00>  0.707107 + i0\n  |11>  0.707107 + i0\n"
    );
}

#[test]
fn dump_state_prints_a_mixed_state_s_elements() {
    // An even mixture of |0> and |1>: weight, dimension, amplitudes.
    let source = "#! qubits 1\nildi r0, 0\nildi r1, 2\nqmixed q2, r0, r1\nildi r0, 2\n\
                  ecall dump_state\nqobserve h0, q2\nhalt\n";
    let text = stderr_after(source, |ctx| {
        let (half, one) = (0.5f64.to_bits() as i64, 1.0f64.to_bits() as i64);
        for (addr, cell) in [half, 2, one, 0, 0, 0, half, 2, 0, 0, one, 0].into_iter().enumerate() {
            ctx.cmem.store(addr as u32, cell);
        }
    });
    assert_eq!(
        text.unwrap(),
        "  Q2: 1 qubit, mixed, purity 0.5\n  |0><0|  0.5 + i0\n  |1><1|  0.5 + i0\n"
    );
}

#[test]
fn dump_state_refuses_a_register_with_no_state() {
    for (r0, error) in [(3, "Q3 holds no state"), (8, "r0 = 8 is not a Q register (0-7)")] {
        let source = format!("ildi r0, {r0}\necall dump_state\nhalt\n");
        let err = stderr_after(&source, |_| {}).unwrap_err();
        assert!(err.contains(error), "{err}");
    }
}

/// A program that prints the array at `label` with `print_array`, of kind
/// `kind` with `digits` digits.
fn print_array(data: &str, label: &str, kind: i64, digits: i64) -> Result<String, String> {
    printed(&format!(
        ".data\n{data}\n.code\nildi r0, @{label}\nildi r1, @{label}.len\nildi r2, {kind}\n\
         ildi r3, {digits}\necall print_array\nhalt\n"
    ))
}

#[test]
fn print_array_prints_ints_floats_and_complex_numbers() {
    let data = "ints:\n    .i64 3, -1, 40\nfloats:\n    .f64 0.5, 1.25, 2.0\n\
                zs:\n    .c64 1.0J0.5, 0.0J-2.0\nnone:\n    .i64 7";
    assert_eq!(print_array(data, "ints", 0, -1).unwrap(), "[3, -1, 40]\n");
    assert_eq!(print_array(data, "floats", 1, -1).unwrap(), "[0.5, 1.25, 2]\n");
    assert_eq!(print_array(data, "floats", 1, 2).unwrap(), "[0.50, 1.25, 2.00]\n");
    assert_eq!(print_array(data, "zs", 2, 1).unwrap(), "[1.0 + i0.5, 0.0 - i2.0]\n");
    // No values: r1 = 0.
    let empty = printed(".code\nildi r1, 0\necall print_array\nhalt\n");
    assert_eq!(empty.unwrap(), "[]\n");
}

#[test]
fn print_array_refuses_what_is_not_an_array() {
    let data = "xs:\n    .i64 1, 2";
    for (kind, digits, error) in [
        (3, -1, "r2 = 3 is not an array kind (0 int, 1 float, 2 complex)"),
        (1, 100, "r3 = 100 digits after the point is more than 99"),
    ] {
        let err = print_array(data, "xs", kind, digits).unwrap_err();
        assert!(err.contains(error), "{err}");
    }
    let err = printed("ildi r0, -1\nildi r1, 1\necall print_array\nhalt\n").unwrap_err();
    assert!(err.contains("an array at -1 of 1 values (1 cell(s) each) does not fit"), "{err}");
}

#[test]
fn a_string_in_shared_memory_prints_as_loads_read_it() {
    // Each thread writes 'b' into the shared string in its atomic turn,
    // then prints it, as a format string and through %s and %#s.
    let source = ".shared\n.org 100\nbuf:\n    .ascii \"a\"\n.data\nf:\n    .ascii \"[%s|%#s]\"\n.code\n\
                  hfork\nhatms\nildi r5, 98\nistr r5, @buf\nhatme\nildi r0, @buf\nildi r1, @buf.strlen\n\
                  ecall print_str\nildi r2, @buf\nimov r3, r2\nildi r0, @f\nildi r1, @f.strlen\n\
                  ecall print_str\nhmerge\nhalt\n";
    let (text, result) = printed_by(source, 2);
    result.unwrap();
    assert_eq!(text, "b[b|b]b[b|b]");
}

#[test]
fn print_hist_mode_5_compares_two_registers() {
    // A Bell pair against a uniform state on 2 qubits.
    let source = "#! qubits 2\nildi r1, 1\nqprep q0, zero\nqhadm q0, q0, r1\nqcnot q0, q0, r0, r1\n\
                  qobserve h0, q0\nqprep q1, uniform\nqobserve h1, q1\nildi r0, 0\nildi r1, 5\n\
                  ildi r2, 1\necall print_hist\nildi r2, 8\necall print_hist\nhalt\n";
    let (text, result) = printed_by(source, 1);
    assert_eq!(
        text,
        "H0 (exact) vs H1 (exact), 4 outcomes:\n  |00> : 0.500000  0.250000  -0.250000\n\
         \x20 |01> : 0.000000  0.250000  +0.250000\n  |10> : 0.000000  0.250000  +0.250000\n\
         \x20 |11> : 0.500000  0.250000  -0.250000\n  total variation distance: 0.500000\n"
    );
    let err = result.unwrap_err();
    assert!(err.contains("H register index 8 out of range 0-7"), "{err}");
}
