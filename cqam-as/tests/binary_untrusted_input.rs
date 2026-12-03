//! `read_cqb` on crafted input: counts in the file must not decide how much
//! memory is reserved, and bytes after the last section are an error.
//!
//! The global allocator records the largest single allocation, so a test can
//! check that a count of 4 billion with a few bytes of input did not reserve
//! gigabytes.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use cqam_as::assembler::assemble_source;
use cqam_as::binary::{read_cqb, write_cqb};
use cqam_core::error::CqamError;

struct RecordLargest;

static LARGEST: AtomicUsize = AtomicUsize::new(0);

// SAFETY (all three methods): the caller's contract is forwarded unchanged
// to the system allocator.
unsafe impl GlobalAlloc for RecordLargest {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        LARGEST.fetch_max(layout.size(), Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        LARGEST.fetch_max(new_size, Ordering::Relaxed);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: RecordLargest = RecordLargest;

/// No allocation in this test binary needs anywhere near this much (the
/// largest input here is CMEM's 512 KiB of cells); reserving from a count
/// of u32::MAX asks for 16 GiB or more.
const SMALL: usize = 64 << 20;

/// A v2 header claiming `code_length` words.
fn header(code_length: u32) -> Vec<u8> {
    let mut buf = b"CQAM".to_vec();
    buf.extend_from_slice(&2u16.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&code_length.to_le_bytes());
    buf
}

/// The `InvalidBinary` message `read_cqb` must give for `buf`.
fn invalid(buf: &[u8]) -> String {
    match read_cqb(&mut &buf[..]) {
        Err(CqamError::InvalidBinary(message)) => message,
        other => panic!("expected InvalidBinary, got {:?}", other.map(|image| image.code.len())),
    }
}

/// A valid image with every section.
fn full_image() -> Vec<u8> {
    let source = "\
#! qubits 3
#! threads 2
.data
    .i64 1, 2, 3
.shared
    .org 100
    .i64 7
.private
    .size 4
.code
start:
    ildi r0, 1
    jmp start
";
    let result = assemble_source(source).unwrap();
    let mut buf = Vec::new();
    write_cqb(&mut buf, &result, true).unwrap();
    buf
}

#[test]
fn huge_code_length_with_tiny_input_does_not_reserve_it() {
    let mut buf = header(u32::MAX);
    buf.extend_from_slice(&0u32.to_le_bytes());
    let message = invalid(&buf);
    assert!(message.contains("code section"), "{}", message);
    assert!(
        LARGEST.load(Ordering::Relaxed) < SMALL,
        "reserved {} bytes",
        LARGEST.load(Ordering::Relaxed)
    );
}

#[test]
fn huge_data_and_shared_counts_are_rejected_without_reserving_them() {
    for (magic, extra) in [(&b"CQDT"[..], &[][..]), (&b"CQSH"[..], &[0u8, 0][..])] {
        let mut buf = header(0);
        buf.extend_from_slice(magic);
        buf.extend_from_slice(extra); // CQSH: base address
        buf.extend_from_slice(&u32::MAX.to_le_bytes());
        buf.extend_from_slice(&5i64.to_le_bytes());
        let message = invalid(&buf);
        assert!(message.contains("CMEM"), "{}", message);
    }
    assert!(
        LARGEST.load(Ordering::Relaxed) < SMALL,
        "reserved {} bytes",
        LARGEST.load(Ordering::Relaxed)
    );
}

#[test]
fn data_count_within_cmem_but_past_the_input_is_truncated() {
    let mut buf = header(0);
    buf.extend_from_slice(b"CQDT");
    buf.extend_from_slice(&65536u32.to_le_bytes());
    buf.extend_from_slice(&5i64.to_le_bytes());
    let message = invalid(&buf);
    assert!(message.contains("CQDT section truncated"), "{}", message);
}

#[test]
fn data_and_shared_must_fit_in_cmem() {
    let mut buf = header(0);
    buf.extend_from_slice(b"CQDT");
    buf.extend_from_slice(&65537u32.to_le_bytes());
    assert!(invalid(&buf).contains("CMEM"));

    let mut buf = header(0);
    buf.extend_from_slice(b"CQSH");
    buf.extend_from_slice(&65530u16.to_le_bytes());
    buf.extend_from_slice(&7u32.to_le_bytes());
    buf.extend(std::iter::repeat(0u8).take(7 * 8));
    assert!(invalid(&buf).contains("CMEM"));
}

#[test]
fn data_filling_cmem_exactly_is_read() {
    let mut buf = header(0);
    buf.extend_from_slice(b"CQDT");
    buf.extend_from_slice(&65536u32.to_le_bytes());
    for i in 0..65536i64 {
        buf.extend_from_slice(&i.to_le_bytes());
    }
    let image = read_cqb(&mut &buf[..]).unwrap();
    assert_eq!(image.data_cells.len(), 65536);
    assert_eq!(image.data_cells[65535], 65535);
}

#[test]
fn trailing_partial_magic_is_an_error() {
    let valid = full_image();
    assert!(read_cqb(&mut &valid[..]).is_ok());
    for extra in [&b"C"[..], b"CQ", b"CQD", b"\0", b"\0\0\0"] {
        let mut buf = valid.clone();
        buf.extend_from_slice(extra);
        let message = invalid(&buf);
        assert!(message.contains("trailing"), "{:?}: {}", extra, message);
    }
    // After a header with no sections at all, too.
    let mut buf = header(0);
    buf.extend_from_slice(b"CQ");
    assert!(invalid(&buf).contains("trailing"));
}

#[test]
fn valid_images_still_read() {
    let image = read_cqb(&mut &full_image()[..]).unwrap();
    assert_eq!(image.data_cells, vec![1, 2, 3]);
    assert_eq!(image.shared_base, 100);
    assert_eq!(image.shared_cells, vec![7]);
    assert_eq!(image.private_size, 4);
    assert_eq!(image.metadata.qubits, Some(3));
    assert_eq!(image.metadata.threads, Some(2));
    assert_eq!(image.code.len(), 3);
    assert_eq!(image.debug_symbols.unwrap()[&0], "start");

    // Header only: no sections.
    let image = read_cqb(&mut &header(0)[..]).unwrap();
    assert!(image.code.is_empty());
}
