//! CLI integration tests for `cqam2qasm`: verifies end-to-end QASM output.

use std::fs;
use std::path::PathBuf;
use std::process::Command;

/// `cqam2qasm tests/data/sample.cqam` writes `tests/data/expected.qasm`.
/// The test runs the binary cargo built for it, and writes outside the
/// source tree.
#[test]
fn test_cqam2qasm_cli_output() {
    let test_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data");
    let input_path = test_dir.join("sample.cqam");
    let expected = fs::read_to_string(test_dir.join("expected.qasm")).unwrap();

    let out_dir = std::env::temp_dir().join(format!("cqam2qasm-cli-{}", std::process::id()));
    fs::create_dir_all(&out_dir).unwrap();
    let output_path = out_dir.join("output.qasm");

    let status = Command::new(env!("CARGO_BIN_EXE_cqam2qasm"))
        .arg(&input_path)
        .arg("--out")
        .arg(&output_path)
        .status()
        .expect("Failed to execute cqam2qasm CLI");
    assert!(status.success(), "CLI execution failed");

    let output = fs::read_to_string(&output_path).expect("Failed to read output.qasm");
    fs::remove_dir_all(&out_dir).unwrap();
    assert_eq!(output, expected);
}

/// The input may come after the flags; unknown flags and contradictory
/// ones are errors (status 2); --doc lists every opcode's mnemonic, in
/// lowercase, on stdout; --version prints to stdout.
#[test]
fn test_cqam2qasm_arguments() {
    let run =
        |args: &[&str]| Command::new(env!("CARGO_BIN_EXE_cqam2qasm")).args(args).output().unwrap();
    let sample = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/sample.cqam");
    let sample = sample.to_str().unwrap();

    let flags_first = run(&["--fragment", sample]);
    assert!(flags_first.status.success(), "{}", String::from_utf8_lossy(&flags_first.stderr));
    assert!(!String::from_utf8_lossy(&flags_first.stdout).contains("OPENQASM"));

    for args in
        [&[sample, "--bogus"][..], &[sample, "--expand", "--no-expand"], &[], &["--doc", sample]]
    {
        assert_eq!(run(args).status.code(), Some(2), "{args:?}");
    }

    let doc = run(&["--doc"]);
    assert!(doc.status.success());
    let doc = String::from_utf8(doc.stdout).unwrap();
    for (_, mnemonic) in cqam_core::opcode::OPCODES {
        let word = mnemonic.to_lowercase();
        assert!(doc.split_whitespace().any(|w| w == word), "--doc lacks {word}");
    }

    let version = run(&["--version"]);
    assert!(String::from_utf8_lossy(&version.stdout).starts_with("cqam2qasm "));
}

/// Instructions the QASM does not carry out are warnings, one line per
/// reason with its source lines; --strict makes them errors and writes
/// nothing. A program the QASM carries out entirely gets no warning.
#[test]
fn test_cqam2qasm_reports_unsupported_instructions() {
    let dir = std::env::temp_dir().join(format!("cqam2qasm-gaps-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let input = dir.join("gaps.cqam");
    fs::write(&input, "ildi r0, 1\nildm r1, 4\nildm r2, 5\nstart:\njmp start\n").unwrap();
    let out = dir.join("gaps.qasm");
    let run = |args: &[&std::ffi::OsStr]| {
        Command::new(env!("CARGO_BIN_EXE_cqam2qasm")).args(args).output().unwrap()
    };

    let warned = run(&[input.as_os_str(), "-o".as_ref(), out.as_os_str()]);
    assert!(warned.status.success());
    let stderr = String::from_utf8(warned.stderr).unwrap();
    assert!(
        stderr.contains("ildm: classical memory (CMEM) has no QASM equivalent (lines 2, 3)"),
        "{stderr}"
    );
    assert!(stderr.contains("jmp: a jump has no QASM equivalent (line 5)"), "{stderr}");
    assert!(stderr.contains("3 instruction(s)"), "{stderr}");
    assert!(out.exists());
    fs::remove_file(&out).unwrap();

    let refused = run(&["--strict".as_ref(), input.as_os_str(), "-o".as_ref(), out.as_os_str()]);
    assert_eq!(refused.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&refused.stderr).starts_with("error: "));
    assert!(!out.exists());

    let sample = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/sample.cqam");
    let clean = run(&["--strict".as_ref(), sample.as_os_str()]);
    assert!(
        clean.status.success() && clean.stderr.is_empty(),
        "{}",
        String::from_utf8_lossy(&clean.stderr)
    );
    fs::remove_dir_all(&dir).unwrap();
}

/// The library's defaults are the command's: `EmitConfig::default()` is
/// what cqam2qasm writes without options (standalone, kernels inline), and
/// `EmitConfig::fragment()` what it writes with --fragment (kernels
/// called).
#[test]
fn test_cqam2qasm_defaults_match_the_library() {
    use cqam_codegen::qasm::{EmitConfig, emit_qasm};
    let dir = std::env::temp_dir().join(format!("cqam2qasm-defaults-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let input = dir.join("kernels.cqam");
    let source = "#! qubits 3\nqprep q0, zero\nqkernel qfft, q0, q0, r0, r0\nqobserve h0, q0\n";
    fs::write(&input, source).unwrap();
    let parsed = cqam_core::parser::parse_program(source).unwrap();
    let run = |args: &[&str]| {
        let out =
            Command::new(env!("CARGO_BIN_EXE_cqam2qasm")).args(args).arg(&input).output().unwrap();
        assert!(out.status.success());
        String::from_utf8(out.stdout).unwrap()
    };

    let standalone = run(&[]);
    assert!(standalone.contains("h q0[0];"), "{standalone}");
    assert_eq!(standalone.trim_end(), emit_qasm(&parsed, &EmitConfig::default()).qasm.trim_end());
    let fragment = run(&["--fragment"]);
    assert!(fragment.contains("fourier(q0, R0, R0);"), "{fragment}");
    assert_eq!(fragment.trim_end(), emit_qasm(&parsed, &EmitConfig::fragment()).qasm.trim_end());
    fs::remove_dir_all(&dir).unwrap();
}

/// QASM written to a pipe whose reader has gone (`cqam2qasm ... | head`)
/// ends the process by SIGPIPE (13 on Linux and macOS), as it ends cat's:
/// no panic.
#[cfg(unix)]
#[test]
fn test_cqam2qasm_a_closed_pipe_ends_it_quietly() {
    use std::os::unix::process::ExitStatusExt;
    let input = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/sample.cqam");
    let (reader, writer) = std::io::pipe().unwrap();
    drop(reader);
    let out =
        Command::new(env!("CARGO_BIN_EXE_cqam2qasm")).arg(&input).stdout(writer).output().unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.signal(), Some(13), "{:?}: {stderr}", out.status);
    assert!(!stderr.contains("panicked"), "{stderr}");
}
