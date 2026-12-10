//! cqam-dbg's command line. The options it shares with cqam-run
//! (`cqam_run::cli::SimArgs`) are tested in cqam-run; these check that the
//! debugger takes them. None of them gets as far as the terminal UI: off a
//! terminal, the debugger runs in line mode.

use std::io::Write;
use std::process::{Command, Stdio};

/// Run the binary with `args`: (exit status, stdout, stderr).
fn dbg(args: &[&str]) -> (Option<i32>, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_cqam-dbg")).args(args).output().unwrap();
    let text = |bytes: &[u8]| String::from_utf8_lossy(bytes).to_string();
    (out.status.code(), text(&out.stdout), text(&out.stderr))
}

#[test]
fn the_debugger_takes_the_shared_options() {
    let (status, help, _) = dbg(&["--help"]);
    assert_eq!(status, Some(0));
    for option in [
        "--config",
        "--qubits",
        "--max-cycles",
        "--density-matrix",
        "--max-dm-gib",
        "--noise",
        "--noise-method",
        "--seed",
        "--no-tui",
        "--batch",
        "--command",
        "--eval",
    ] {
        assert!(help.contains(option), "{} is not in the help:\n{}", option, help);
    }
    assert!(help.contains("'help trap'"), "{}", help);
}

#[test]
fn a_bad_command_line_stops_before_the_debugger_starts() {
    let (status, _, stderr) = dbg(&["prog.cqam", "--noise-method", "trajectry"]);
    assert_eq!(status, Some(2));
    assert!(stderr.contains("Unknown noise method 'trajectry'"), "{}", stderr);
    let (status, _, stderr) = dbg(&[]);
    assert_eq!(status, Some(2));
    assert!(stderr.contains("<FILE>"), "{}", stderr);
    let (status, _, stderr) = dbg(&["prog.cqam", "--config", "/nonexistent.toml"]);
    assert_eq!(status, Some(1));
    assert!(stderr.contains("Could not load config '/nonexistent.toml'"), "{}", stderr);
}

/// Run the binary with `args`, `input` on its stdin: (exit status, stdout,
/// stderr).
fn dbg_with_input(args: &[&str], input: &str) -> (Option<i32>, String, String) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_cqam-dbg"))
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(input.as_bytes()).unwrap();
    let out = child.wait_with_output().unwrap();
    let text = |bytes: &[u8]| String::from_utf8_lossy(bytes).to_string();
    (out.status.code(), text(&out.stdout), text(&out.stderr))
}

#[test]
fn a_pipe_drives_line_mode() {
    let dir = std::env::temp_dir().join(format!("cqam-dbg-cli-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("hello.cqam");
    std::fs::write(&path, ".data\nmsg:\n    .ascii \"hello\\n\"\n.code\n    ildi r0, @msg\n    ildi r1, @msg.strlen\n    ecall print_str\n    halt\n")
        .unwrap();
    let path = path.to_str().unwrap();
    // --no-tui, or no terminal: the same session.
    for args in [vec![path], vec!["--no-tui", path]] {
        let (status, out, err) = dbg_with_input(&args, "step\ncontinue\n");
        assert_eq!(status, Some(0), "{}", err);
        assert!(
            out.contains("=> 0001  line 6  ildi r1, 6\nhello\n** Program halted **\n"),
            "{}",
            out
        );
        assert_eq!(err, "");
    }
}

#[test]
fn batch_runs_the_scripts_in_order_and_exits_with_their_status() {
    let dir = std::env::temp_dir().join(format!("cqam-dbg-cli-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let program = dir.join("exit7.cqam");
    std::fs::write(&program, ".code\n    ildi r0, 7\n    ecall exit\n").unwrap();
    let script = dir.join("script.txt");
    std::fs::write(&script, "# a script\nstep\n\nprint r0\n").unwrap();
    let (program, script) = (program.to_str().unwrap(), script.to_str().unwrap());

    // -e and -x run in the order given; the program's status is the exit status.
    let args = ["--batch", "-e", "print r0", "-x", script, "--eval", "continue", program];
    let (status, out, err) = dbg(&args);
    assert_eq!(status, Some(7), "{}", err);
    assert_eq!(
        out,
        "R0 = 0 (0x0000000000000000)\n=> 0001  line 3  ecall exit\n\
         R0 = 7 (0x0000000000000007)\n** Program exited with status 7 **\n"
    );

    // A failing command stops the script: status 1.
    let (status, out, err) = dbg(&["--batch", "-e", "bogus", "-e", "continue", program]);
    assert_eq!((status, out.as_str(), err.as_str()), (Some(1), "", "Unknown command: 'bogus'\n"));

    // Without -x or -e, --batch runs stdin's commands.
    let (status, out, _) = dbg_with_input(&["--batch", program], "continue\n");
    assert_eq!((status, out.as_str()), (Some(7), "** Program exited with status 7 **\n"));

    let (status, _, err) = dbg(&["--batch", "-x", "/nonexistent.txt", program]);
    assert_eq!(status, Some(1));
    assert!(err.contains("Could not read the command file '/nonexistent.txt'"), "{}", err);
}
