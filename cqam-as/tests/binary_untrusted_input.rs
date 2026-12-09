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
use cqam_core::constants::CMEM_SIZE;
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
/// largest input here is CMEM's 8 MiB of cells); reserving from a count
/// of u32::MAX asks for 16 GiB or more.
const SMALL: usize = 64 << 20;

/// A v2 header claiming `code_length` words.
fn header(code_length: u32) -> Vec<u8> {
    header_v(2, code_length)
}

/// A header of format `version` claiming `code_length` words.
fn header_v(version: u16, code_length: u32) -> Vec<u8> {
    let mut buf = b"CQAM".to_vec();
    buf.extend_from_slice(&version.to_le_bytes());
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
    let size = CMEM_SIZE as u32;
    let mut buf = header(0);
    buf.extend_from_slice(b"CQDT");
    buf.extend_from_slice(&(size + 1).to_le_bytes());
    assert!(invalid(&buf).contains("CMEM"));

    // Version 2: a u16 base.
    let mut buf = header(0);
    buf.extend_from_slice(b"CQSH");
    buf.extend_from_slice(&65530u16.to_le_bytes());
    buf.extend_from_slice(&(size - 65529).to_le_bytes());
    assert!(invalid(&buf).contains("CMEM"));

    // Version 3: a u32 base.
    let mut buf = header_v(3, 0);
    buf.extend_from_slice(b"CQSH");
    buf.extend_from_slice(&(size - 6).to_le_bytes());
    buf.extend_from_slice(&7u32.to_le_bytes());
    buf.extend(std::iter::repeat_n(0u8, 7 * 8));
    assert!(invalid(&buf).contains("CMEM"));

    let mut buf = header_v(3, 0);
    buf.extend_from_slice(b"CQPV");
    buf.extend_from_slice(&(size + 1).to_le_bytes());
    assert!(invalid(&buf).contains("CMEM"));
}

#[test]
fn data_filling_cmem_exactly_is_read() {
    let mut buf = header(0);
    buf.extend_from_slice(b"CQDT");
    buf.extend_from_slice(&(CMEM_SIZE as u32).to_le_bytes());
    for i in 0..CMEM_SIZE as i64 {
        buf.extend_from_slice(&i.to_le_bytes());
    }
    let image = read_cqb(&mut &buf[..]).unwrap();
    assert_eq!(image.data_cells.len(), CMEM_SIZE);
    assert_eq!(image.data_cells[CMEM_SIZE - 1], CMEM_SIZE as i64 - 1);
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
    assert_eq!(image.debug_map()[&0], "start");

    // Header only: no sections.
    let image = read_cqb(&mut &header(0)[..]).unwrap();
    assert!(image.code.is_empty());
}

/// Version 3 writes the CQSH base and the CQPV size as u32, so a shared
/// section can sit past the first 64K cells; version 2 files, with u16
/// fields, still read.
#[test]
fn shared_base_and_private_size_are_u32_from_version_3() {
    let source = "\
.data
    .org 70000
    .i64 1
.shared
    .org 70001
    .i64 7, 8
.private
    .size 100000
.code
    halt
";
    let result = assemble_source(source).unwrap();
    assert_eq!((result.shared_base, result.private_size), (70001, 100000));
    let mut buf = Vec::new();
    write_cqb(&mut buf, &result, false).unwrap();
    assert_eq!(u16::from_le_bytes([buf[4], buf[5]]), 3);
    let image = read_cqb(&mut &buf[..]).unwrap();
    assert_eq!((image.shared_base, image.private_size), (70001, 100000));
    assert_eq!(image.shared_cells, vec![7, 8]);

    let mut v2 = header(0);
    v2.extend_from_slice(b"CQSH");
    v2.extend_from_slice(&500u16.to_le_bytes());
    v2.extend_from_slice(&1u32.to_le_bytes());
    v2.extend_from_slice(&9i64.to_le_bytes());
    v2.extend_from_slice(b"CQPV");
    v2.extend_from_slice(&40u16.to_le_bytes());
    let image = read_cqb(&mut &v2[..]).unwrap();
    assert_eq!((image.shared_base, image.private_size, image.shared_cells), (500, 40, vec![9]));
    // A version after 3 is refused.
    assert!(invalid(&header_v(4, 0)).starts_with("Unsupported version: 4"));
}
