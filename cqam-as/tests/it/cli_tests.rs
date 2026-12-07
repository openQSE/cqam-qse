//! The `cqam-as` command line, run as the binary cargo built for the tests,
//! in a directory outside the source tree.

use std::fs;
use std::process::Command;

/// `--disassemble foo.cqb` prints the disassembly and writes no file: next
/// to the binary, `foo.cqam` would usually be its source. With `-o` it
/// writes there.
#[test]
fn test_disassembly_goes_to_stdout_without_o() {
    let dir = std::env::temp_dir().join(format!("cqam-as-cli-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let source = dir.join("prog.cqam");
    fs::write(&source, "ildi r0, 7\nhalt\n").unwrap();
    let cqam_as = || Command::new(env!("CARGO_BIN_EXE_cqam-as"));

    let assembled = cqam_as().arg("--assemble").arg(&source).output().unwrap();
    assert!(assembled.status.success(), "{}", String::from_utf8_lossy(&assembled.stderr));
    let binary = dir.join("prog.cqb");
    assert!(binary.exists());

    let shown = cqam_as().arg("--disassemble").arg(&binary).output().unwrap();
    assert!(shown.status.success(), "{}", String::from_utf8_lossy(&shown.stderr));
    let text = String::from_utf8(shown.stdout).unwrap();
    assert!(text.contains("ildi r0, 7"), "{text}");
    assert_eq!(fs::read_to_string(&source).unwrap(), "ildi r0, 7\nhalt\n");

    let out = dir.join("out.cqam");
    let written = cqam_as().arg("--disassemble").arg(&binary).arg("-o").arg(&out).output().unwrap();
    assert!(written.status.success() && written.stdout.is_empty());
    assert_eq!(fs::read_to_string(&out).unwrap(), text);

    fs::remove_dir_all(&dir).unwrap();
}

/// The size `--assemble` reports is the size of the file it wrote, data
/// and debug sections included.
#[test]
fn test_assemble_reports_the_file_size() {
    let dir = std::env::temp_dir().join(format!("cqam-as-size-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let source = dir.join("data.cqam");
    fs::write(&source, ".data\n    .i64 1, 2, 3\n.code\nstart:\n    halt\n").unwrap();
    let binary = dir.join("data.cqb");

    let run = Command::new(env!("CARGO_BIN_EXE_cqam-as"))
        .args(["--assemble".as_ref(), source.as_os_str(), "-o".as_ref(), binary.as_os_str()])
        .arg("--debug")
        .output()
        .unwrap();
    assert!(run.status.success());
    let size = fs::metadata(&binary).unwrap().len();
    let stderr = String::from_utf8(run.stderr).unwrap();
    assert!(stderr.contains(&format!("Wrote {size} bytes")), "{size}: {stderr}");

    fs::remove_dir_all(&dir).unwrap();
}

/// Arguments are checked: exactly one of --assemble and --disassemble,
/// --debug and --strip only when assembling, no unknown flags, no second
/// input. Each mistake exits with status 2 and a message, before any file
/// is read. --version prints to stdout.
#[test]
fn test_arguments_are_checked() {
    let run =
        |args: &[&str]| Command::new(env!("CARGO_BIN_EXE_cqam-as")).args(args).output().unwrap();
    for args in [
        &["missing.cqam"][..],
        &["--assemble", "--disassemble", "missing.cqam"],
        &["--disassemble", "missing.cqb", "--debug"],
        &["--disassemble", "missing.cqb", "--strip"],
        &["--assemble", "missing.cqam", "--bogus"],
        &["--assemble", "missing.cqam", "extra.cqam"],
        &["--assemble"],
    ] {
        let out = run(args);
        assert_eq!(out.status.code(), Some(2), "{args:?}");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.starts_with("error:") && !stderr.contains("No such file"),
            "{args:?}: {stderr}"
        );
    }
    let version = run(&["--version"]);
    assert!(version.status.success());
    assert!(String::from_utf8_lossy(&version.stdout).starts_with("cqam-as "));
}

/// A disassembly written to a pipe whose reader has gone
/// (`cqam-as --disassemble ... | head`) ends the process by SIGPIPE (13 on
/// Linux and macOS), as it ends cat's: no error, no panic.
#[cfg(unix)]
#[test]
fn test_a_closed_pipe_ends_the_disassembly_quietly() {
    use std::os::unix::process::ExitStatusExt;
    let dir = std::env::temp_dir().join(format!("cqam-as-pipe-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let source = dir.join("prog.cqam");
    fs::write(&source, "ildi r0, 7\nhalt\n").unwrap();
    let assembled = Command::new(env!("CARGO_BIN_EXE_cqam-as"))
        .arg("--assemble")
        .arg(&source)
        .output()
        .unwrap();
    assert!(assembled.status.success(), "{}", String::from_utf8_lossy(&assembled.stderr));

    let (reader, writer) = std::io::pipe().unwrap();
    drop(reader);
    let shown = Command::new(env!("CARGO_BIN_EXE_cqam-as"))
        .arg("--disassemble")
        .arg(dir.join("prog.cqb"))
        .stdout(writer)
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&shown.stderr);
    assert_eq!(shown.status.signal(), Some(13), "{:?}: {stderr}", shown.status);
    assert!(!stderr.contains("Error") && !stderr.contains("panicked"), "{stderr}");
    fs::remove_dir_all(&dir).unwrap();
}
