//! Line mode (`--no-tui`): sessions driven through `Session` with
//! in-memory streams, as a pipe drives the binary.

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use cqam_as::loader::load_program;
use cqam_dbg::app::AppState;
use cqam_dbg::engine::DebuggerEngine;
use cqam_dbg::line_mode::{ScriptEnd, Session};
use cqam_dbg::simconfig::SimConfig;

/// Counts to three, then prints `x=` with no newline before its end.
const COUNT: &str = "\
# count.cqam: counts to three
.data
fmt:
    .ascii \"i = %{r2}\\n\"
part:
    .ascii \"x=\"

.code
    ildi r2, 0
    ildi r3, 1
    ildi r9, 3
loop:
    iadd r2, r2, r3
    ildi r0, @fmt
    ildi r1, @fmt.strlen
    ecall print_str
    ilt r4, r2, r9
    jif r4, loop
    ildi r0, @part
    ildi r1, @part.strlen
    ecall print_str
    nop
    halt
";

type Buffers = Session<Vec<u8>, Vec<u8>>;

/// Write `src` to a file of its own, named after `name`: tests run in
/// parallel, and one writing a file another is loading would hand it a
/// truncated program.
fn write_program(name: &str, src: &str) -> PathBuf {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!("cqam-dbg-line-mode-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(format!("{}-{}", NEXT.fetch_add(1, Ordering::Relaxed), name));
    std::fs::write(&path, src).unwrap();
    path
}

/// A session on `src`, written to `name` in a directory of this test
/// process's own.
fn session(name: &str, src: &str) -> Buffers {
    let config =
        SimConfig { max_cycles: Some(usize::MAX), rng_seed: Some(1), ..SimConfig::default() };
    session_with(name, src, config)
}

/// [`session`] with `config`.
fn session_with(name: &str, src: &str, config: SimConfig) -> Buffers {
    let path = write_program(name, src);
    let parsed = load_program(path.to_str().unwrap()).unwrap();
    let engine = DebuggerEngine::from_parsed(parsed, PathBuf::from(&path), config).unwrap();
    Session::new(AppState::new(engine), Vec::new(), Vec::new())
}

/// Run `commands` (one a line) to the end of the input: (stdout, stderr).
fn transcript(mut session: Buffers, commands: &str) -> (String, String) {
    session.start().unwrap();
    session.run(commands.as_bytes(), false).unwrap();
    let (out, err) = session.into_outputs();
    (String::from_utf8(out).unwrap(), String::from_utf8(err).unwrap())
}

#[test]
fn each_stop_says_where_execution_stands() {
    let (out, err) = transcript(
        session("count.cqam", COUNT),
        "break loop\ncontinue\nstep 2\nprint r2\ndelete all\ncontinue\n",
    );
    assert_eq!(
        out,
        "\
=> 0000  line 9  ildi r2, 0
Breakpoint 1 set at loop (0x0003)
** Breakpoint 1 hit at PC 0x0003 **
=> 0003 <loop>  line 12  loop:
=> 0005 <loop+2>  line 14  ildi r0, 0
R2 = 1 (0x0000000000000001)
Deleted 1 breakpoint(s)
i = 1
i = 2
i = 3
x=
** Program halted **
"
    );
    assert_eq!(err, "");
}

#[test]
fn output_a_program_has_not_ended_shows_before_a_stop() {
    let (out, _) = transcript(session("count.cqam", COUNT), "break 13\ncontinue\n");
    assert!(
        out.contains(
            "i = 3\nx=\n** Breakpoint 1 hit at PC 0x000D **\n=> 000D <loop+10>  line 22  nop\n"
        ),
        "{}",
        out
    );
}

#[test]
fn errors_and_the_programs_stderr_go_to_stderr() {
    let src = "\
.data
msg:
    .ascii \"to stderr\\n\"
.code
    ildi r0, @msg
    ildi r1, @msg.strlen
    ecall eprint_str
    halt
";
    let (out, err) = transcript(session("stderr.cqam", src), "continue\nbogus\n");
    assert_eq!(err, "to stderr\nUnknown command: 'bogus'\n");
    assert!(out.ends_with("** Program halted **\n"), "{}", out);
}

#[test]
fn the_interrupt_flag_stops_a_run() {
    let session = session("spin.cqam", ".code\nspin:\n    jmp spin\n");
    let flag = session.interrupt_flag();
    let ctrl_c = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(200));
        flag.store(true, Ordering::Relaxed);
    });
    let (out, _) = transcript(session, "continue\nprint r0\n");
    ctrl_c.join().unwrap();
    let stop = out.find("** Interrupted at PC 0x000").unwrap_or_else(|| panic!("{}", out));
    assert!(out[stop..].contains("\n=> 000"), "{}", out);
    assert!(out.ends_with("R0 = 0 (0x0000000000000000)\n"), "{}", out);
}

#[test]
fn there_are_no_panes_or_keys() {
    let (out, err) = transcript(session("count.cqam", COUNT), "focus code\nhelp\n");
    assert!(err.contains("no panes in line mode"), "{}", err);
    assert!(out.contains("Ctrl+C interrupts a run"), "{}", out);
    assert!(!out.contains("F5") && !out.contains("focus PANE"), "{}", out);
}

#[test]
fn quit_ends_the_session() {
    let (out, _) = transcript(session("count.cqam", COUNT), "quit\ncontinue\n");
    assert!(!out.contains("i = 1"), "{}", out);
}

#[test]
fn list_shows_the_code_around_the_pc_and_goes_on() {
    let (out, err) = transcript(
        session("count.cqam", COUNT),
        "break 6\ndisable 1\nbreak 8\nlist\nlist\nlist\nstep 5\nlist\nlist loop\nlist line 22\n",
    );
    let first = " => 0000           line  9  ildi r2, 0
    0001           line 10  ildi r3, 1
    0002           line 11  ildi r9, 3
    0003 <loop>    line 12  loop:
    0004 <loop+1>  line 13  iadd r2, r2, r3
    0005 <loop+2>  line 14  ildi r0, 0
d   0006 <loop+3>  line 15  ildi r1, 10
    0007 <loop+4>  line 16  ecall print_str
b   0008 <loop+5>  line 17  ilt r4, r2, r9
    0009 <loop+6>  line 18  jif r4, loop
";
    let second = "    000A <loop+7>   line 19  ildi r0, 11
    000B <loop+8>   line 20  ildi r1, 2
    000C <loop+9>   line 21  ecall print_str
    000D <loop+10>  line 22  nop
    000E <loop+11>  line 23  halt
";
    assert!(out.contains(&format!("Breakpoint 2 set at 0x0008\n{}{}", first, second)), "{}", out);
    assert!(
        err.starts_with("The listing is at the end of the program (15 instructions)\n"),
        "{}",
        err
    );
    // After a step, `list` starts again from the PC: 4 instructions before it.
    let (_, after_step) = out.split_once("\n=> 0005 <loop+2>  line 14  ildi r0, 0\n").unwrap();
    assert!(after_step.starts_with("    0001           line 10  ildi r3, 1\n"), "{}", after_step);
    assert!(after_step.contains(" => 0005 <loop+2>  line 14  ildi r0, 0\n"), "{}", after_step);
    // A label at 3 lists from 0; line 22 (0x000D) from 0x0009.
    assert_eq!(out.matches("    0000           line  9  ildi r2, 0\n").count(), 1, "{}", out);
    assert!(out.ends_with("    000E <loop+11>  line 23  halt\n"), "{}", out);
    assert!(out.contains("    0009 <loop+6>   line 18  jif r4, loop\n    000A"), "{}", out);
}

#[test]
fn info_status_says_what_the_status_bar_shows() {
    let (out, _) = transcript(session("count.cqam", COUNT), "info status\n");
    assert!(
        out.ends_with(
            "Stopped at PC 0x0000, cycle 0\n\
             Backend: statevector, no noise, seed 1\n\
             Breakpoints: 0 enabled; watchpoints: 0\n\
             This run matches cqam-run with the same settings\n"
        ),
        "{}",
        out
    );

    let (out, _) = transcript(
        session("exit.cqam", ".code\n    ildi r0, 3\n    ecall exit\n"),
        "continue\ninfo status\n",
    );
    assert!(
        out.contains("** Program exited with status 3 **\nExited with status 3 at PC"),
        "{}",
        out
    );

    let config = SimConfig { default_threads: Some(2), rng_seed: Some(1), ..SimConfig::default() };
    let src = ".code\n    hfork\n    ildi r1, 1\n    hmerge\n    halt\n";
    let (out, _) =
        transcript(session_with("fork.cqam", src, config), "step\nthread 1\ninfo status\n");
    assert!(out.contains("\n[thread 1] => 0001  line 3  ildi r1, 1\n"), "{}", out);
    let status = out.split_once("Stopped at PC").unwrap().1;
    assert!(status.contains("\nThreads: ") && status.contains("; showing thread 1\n"), "{}", out);
}

#[test]
fn displays_print_after_every_stop() {
    let (out, err) = transcript(
        session("count.cqam", COUNT),
        "display r2\ndisplay bogus\nbreak loop\ncontinue\ncontinue\ninfo display\n\
         undisplay 1\ncontinue\n",
    );
    assert!(
        out.starts_with("=> 0000  line 9  ildi r2, 0\n1: R2 = 0 (0x0000000000000000)\n"),
        "{}",
        out
    );
    assert!(
        out.contains(
            "i = 1\n** Breakpoint 1 hit at PC 0x0003 **\n=> 0003 <loop>  line 12  loop:\n\
             1: R2 = 1 (0x0000000000000001)\n"
        ),
        "{}",
        out
    );
    assert!(out.contains("Displayed after every stop:\n  1: r2\nDisplay 1 deleted\n"), "{}", out);
    assert!(!out.contains("1: R2 = 2"), "undisplay removed it: {}", out);
    assert_eq!(err, "Unknown register name: BOGUS\n", "a bad expression is not added");
}

/// The TUI shows displays in OUTPUT when a run stops.
#[test]
fn displays_show_in_the_tui_output_too() {
    let mut app = AppState::new({
        let path = write_program("count.cqam", COUNT);
        let parsed = load_program(path.to_str().unwrap()).unwrap();
        DebuggerEngine::from_parsed(parsed, path, SimConfig::default()).unwrap()
    });
    app.run_command("display r2");
    app.run_command("break loop");
    app.run_command("continue");
    app.finish_run();
    app.run_command("continue");
    app.finish_run();
    let text: Vec<&str> = app.output_buffer.iter().map(|l| l.text.as_str()).collect();
    let at = text.iter().rposition(|t| t.starts_with("** Breakpoint 1 hit")).unwrap();
    assert_eq!(text[at + 1], "1: R2 = 1 (0x0000000000000001)", "{:?}", text);
}

#[test]
fn an_empty_line_repeats_a_step_or_a_list() {
    let (out, err) =
        transcript(session("count.cqam", COUNT), "\nsi\n\n\nprint r2\n\nl\n\nuntil line 17\n");
    assert!(
        out.starts_with(
            "=> 0000  line 9  ildi r2, 0\n\
             => 0001  line 10  ildi r3, 1\n\
             => 0002  line 11  ildi r9, 3\n\
             => 0003 <loop>  line 12  loop:\n\
             R2 = 0 (0x0000000000000000)\n    0000"
        ),
        "nothing before the first command; nothing after print: {}",
        out
    );
    // The second list goes on from the first: 0x0000-0x0009, then 0x000A.
    assert!(out.contains("jif r4, loop\n    000A <loop+7>"), "{}", out);
    assert!(
        out.ends_with("Reached target PC 0x0008\n=> 0008 <loop+5>  line 17  ilt r4, r2, r9\n"),
        "{}",
        out
    );
    assert_eq!(err, "");
}

#[test]
fn a_script_stops_at_its_first_failing_command() {
    let exit7 = ".code\n    ildi r0, 7\n    ecall exit\n";
    let lines = |text: &str| text.lines().map(str::to_string).collect::<Vec<_>>();

    let mut s = session("exit.cqam", exit7);
    let end = s.script(lines("# set up\n\nstep\nbogus\ncontinue\n")).unwrap();
    assert_eq!(end, ScriptEnd::Failed);
    assert_eq!(s.batch_status(end), 1);
    let (out, err) = s.into_outputs();
    let (out, err) = (String::from_utf8(out).unwrap(), String::from_utf8(err).unwrap());
    assert_eq!(out, "=> 0001  line 3  ecall exit\n", "continue did not run");
    assert_eq!(err, "Unknown command: 'bogus'\n");

    let mut s = session("exit.cqam", exit7);
    let end = s.script(lines("continue\nprint r0\n")).unwrap();
    assert_eq!((end, s.batch_status(end)), (ScriptEnd::Done, 7), "the program's status");
    let mut s = session("exit.cqam", exit7);
    let end = s.script(lines("step\nquit\nbogus\n")).unwrap();
    assert_eq!((end, s.batch_status(end)), (ScriptEnd::Quit, 0));
}

#[test]
fn comments_are_skipped_at_the_prompt_too() {
    let (out, err) = transcript(session("count.cqam", COUNT), "# where are we\ninfo program\n");
    assert_eq!(err, "");
    assert!(out.contains("Program: '"), "{}", out);
}

#[test]
fn set_var_changes_a_value_and_the_run_says_it_differs() {
    let (out, err) = transcript(
        session("count.cqam", COUNT),
        "break loop\ncontinue\nset var r9 = 1\nset var cmem[200] = 0x10\ninfo status\n\
         delete all\ncontinue\nset var r1 = 2\n",
    );
    // r9 bounds the loop: it now runs once.
    assert!(out.contains("R9 = 1 (0x0000000000000001)\nCMEM[0x000C8] = 16"), "{}", out);
    assert!(out.contains("i = 1\nx=\n** Program halted **\n"), "{}", out);
    assert!(!out.contains("i = 2"), "{}", out);
    assert!(
        out.contains(
            "This run differs from cqam-run:\n  \
             - set var r9 = 1 at cycle 3; cqam-run cannot change it\n  \
             - set var cmem[200] = 16 at cycle 3; cqam-run cannot change it\n"
        ),
        "{}",
        out
    );
    assert_eq!(err.matches("This run now differs from cqam-run").count(), 1, "once: {}", err);
    assert!(err.contains("This run differs from cqam-run with the same settings:\n"), "{}", err);
    assert!(err.contains("Program has terminated"), "{}", err);
}

#[test]
fn a_temporary_breakpoint_is_deleted_when_first_hit() {
    let (out, _) = transcript(
        session("count.cqam", COUNT),
        "tbreak loop\nbreak line 17\ninfo breakpoints\ncontinue\ninfo breakpoints\ncontinue\n\
         continue\n",
    );
    assert!(out.contains("Temporary breakpoint 1 set at loop (0x0003)\n"), "{}", out);
    assert!(out.contains("  #1: at loop (0x0003) [enabled, temporary] hits=0\n"), "{}", out);
    assert!(
        out.contains(
            "** Temporary breakpoint 1 (now deleted) hit at PC 0x0003 **\n\
             => 0003 <loop>  line 12  loop:\n1 breakpoint(s):\n  #2: "
        ),
        "{}",
        out
    );
    // The loop comes back to its label, but the temporary breakpoint is gone.
    assert_eq!(out.matches("hit at PC 0x0003").count(), 1, "{}", out);
    assert_eq!(out.matches("** Breakpoint 2 hit at PC 0x0008 **").count(), 2, "{}", out);
}
