//! Line mode (`--no-tui`): sessions driven through `Session` with
//! in-memory streams, as a pipe drives the binary.

use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::time::Duration;

use cqam_as::loader::load_program;
use cqam_dbg::app::AppState;
use cqam_dbg::engine::DebuggerEngine;
use cqam_dbg::line_mode::Session;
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

/// A session on `src`, written to `name` in a directory of this test
/// process's own.
fn session(name: &str, src: &str) -> Buffers {
    let dir = std::env::temp_dir().join(format!("cqam-dbg-line-mode-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(name);
    std::fs::write(&path, src).unwrap();
    let parsed = load_program(path.to_str().unwrap()).unwrap();
    let config =
        SimConfig { max_cycles: Some(usize::MAX), rng_seed: Some(1), ..SimConfig::default() };
    let engine = DebuggerEngine::from_parsed(parsed, PathBuf::from(&path), config).unwrap();
    Session::new(AppState::new(engine), Vec::new(), Vec::new())
}

/// Run `commands` (one a line) to the end of the input: (stdout, stderr).
fn transcript(mut session: Buffers, commands: &str) -> (String, String) {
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
