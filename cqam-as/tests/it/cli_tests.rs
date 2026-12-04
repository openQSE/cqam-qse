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
    assert!(text.to_lowercase().contains("ildi r0, 7"), "{text}");
    assert_eq!(fs::read_to_string(&source).unwrap(), "ildi r0, 7\nhalt\n");

    let out = dir.join("out.cqam");
    let written = cqam_as().arg("--disassemble").arg(&binary).arg("-o").arg(&out).output().unwrap();
    assert!(written.status.success() && written.stdout.is_empty());
    assert_eq!(fs::read_to_string(&out).unwrap(), text);

    fs::remove_dir_all(&dir).unwrap();
}
