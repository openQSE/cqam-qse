//! Every program under examples/ and cqam-run/tests/programs survives the
//! binary and the disassembler:
//! assembled, written, read and disassembled, its text assembles to the
//! same bytes; stripped, to the same code.

use std::io::Cursor;
use std::path::{Path, PathBuf};

use cqam_as::assembler::{AssemblyOptions, assemble_source, assemble_source_with_options};
use cqam_as::binary::{read_cqb, write_cqb};
use cqam_as::disassemble_image;

/// The .cqam files under `dir`, recursively, sorted.
fn programs(dir: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            found.extend(programs(&path));
        } else if path.extension().is_some_and(|e| e == "cqam") {
            found.push(path);
        }
    }
    found.sort();
    found
}

/// The bytes of `program` written to a .cqb, with debug symbols or not.
fn bytes(program: &cqam_as::Program, debug: bool) -> Vec<u8> {
    let mut buf = Vec::new();
    write_cqb(&mut buf, program, debug).unwrap();
    buf
}

#[test]
fn every_example_reassembles_from_its_disassembly() {
    let workspace = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let examples = programs(&workspace.join("examples"));
    let tests = programs(&workspace.join("cqam-run/tests/programs"));
    assert!(examples.len() >= 40 && !tests.is_empty(), "{} and {}", examples.len(), tests.len());
    let strip = AssemblyOptions { strip_labels: true };

    for path in examples.into_iter().chain(tests) {
        let name = path.strip_prefix(&workspace).unwrap().display().to_string();
        let source = std::fs::read_to_string(&path).unwrap();

        let assembled = assemble_source(&source).unwrap_or_else(|e| panic!("{name}: {e}"));
        let written = bytes(&assembled, true);
        let text = disassemble_image(&read_cqb(&mut Cursor::new(&written)).unwrap()).unwrap();
        let again = assemble_source(&text).unwrap_or_else(|e| panic!("{name}: {e}\n{text}"));
        assert!(bytes(&again, true) == written, "{name}: disassembly differs:\n{text}");

        let stripped = assemble_source_with_options(&source, &strip).unwrap();
        let written = bytes(&stripped, false);
        let text = disassemble_image(&read_cqb(&mut Cursor::new(&written)).unwrap()).unwrap();
        let again =
            assemble_source(&text).unwrap_or_else(|e| panic!("{name} stripped: {e}\n{text}"));
        assert_eq!(again.code, stripped.code, "{name} stripped");
        assert!(bytes(&again, false) == written, "{name} stripped: sections differ");
    }
}
