//! Tests for `CMem` and `QMem` covering store/load,
//! boundary addresses, take, overwrite, and emptiness checks.

use cqam_core::constants::CMEM_SIZE;
use cqam_core::memory::{CMem, QMem};

// --- CMem --------------------------------------------------------------------

/// The last CMEM address.
const LAST: u32 = CMEM_SIZE as u32 - 1;

#[test]
fn test_cmem_new_is_zeroed() {
    let mem = CMem::new();
    assert_eq!(mem.load(0), 0);
    assert_eq!(mem.load(65535), 0);
    assert_eq!(mem.load(LAST), 0);
}

#[test]
fn test_cmem_has_2_to_the_20_cells() {
    assert_eq!(CMEM_SIZE, 1 << 20);
    assert_eq!(CMem::new().len(), CMEM_SIZE);
}

#[test]
fn test_cmem_store_and_load() {
    let mut mem = CMem::new();
    mem.store(100, 42);
    assert_eq!(mem.load(100), 42);
    assert_eq!(mem.load(101), 0); // adjacent cell unchanged
}

#[test]
fn test_cmem_overwrite() {
    let mut mem = CMem::new();
    mem.store(500, 10);
    mem.store(500, 20);
    assert_eq!(mem.load(500), 20);
}

#[test]
fn test_cmem_negative_values() {
    let mut mem = CMem::new();
    mem.store(0, -12345);
    assert_eq!(mem.load(0), -12345);
}

#[test]
fn test_cmem_addresses_past_16_bits() {
    let mut mem = CMem::new();
    for (addr, val) in [(65535, 1), (65536, 2), (700_000, 3), (LAST, 999)] {
        mem.store(addr, val);
    }
    for (addr, val) in [(65535, 1), (65536, 2), (700_000, 3), (LAST, 999)] {
        assert_eq!(mem.load(addr), val, "CMEM[{addr}]");
    }
    // No address wraps onto another.
    assert_eq!(mem.load(0), 0);
    assert_eq!(mem.load(700_000 - 65536), 0);
}

#[test]
#[should_panic]
fn test_cmem_past_the_end_panics() {
    CMem::new().load(CMEM_SIZE as u32);
}

#[test]
fn test_cmem_non_zero_entries() {
    let mut mem = CMem::new();
    mem.store(LAST, 3);
    mem.store(1000, 2);
    mem.store(0, 1);
    mem.store(5000, 0);

    let entries: Vec<(u32, i64)> = mem.non_zero_entries().collect();
    assert_eq!(entries, vec![(0, 1), (1000, 2), (LAST, 3)], "by address");
}

#[test]
fn test_cmem_is_empty_when_new() {
    let mem = CMem::default();
    assert_eq!(mem.len(), CMEM_SIZE);
    assert!(mem.is_empty());
}

#[test]
fn test_cmem_is_empty_after_zero_writes() {
    let mut mem = CMem::new();
    mem.store(12, 0);
    assert!(mem.is_empty());
    mem.store(12, 5);
    assert!(!mem.is_empty());
    mem.store(12, 0);
    assert!(mem.is_empty());
}

#[test]
fn test_cmem_copies_are_independent() {
    let mut a = CMem::new();
    a.store(10, 1);
    a.store(LAST, 2);
    let mut b = a.clone();
    b.store(10, 7);
    b.store(11, 8);
    a.store(LAST, 9);
    assert_eq!((a.load(10), a.load(11), a.load(LAST)), (1, 0, 9));
    assert_eq!((b.load(10), b.load(11), b.load(LAST)), (7, 8, 2));
}

#[test]
fn test_cmem_debug_lists_the_nonzero_cells() {
    let mut mem = CMem::new();
    mem.store(3, 4);
    assert_eq!(format!("{mem:?}"), "{3: 4}");
}

#[test]
fn test_cmem_load_data_fills_from_address_zero() {
    let mut mem = CMem::new();
    mem.load_data(&[7, 8, 9]).unwrap();
    assert_eq!((mem.load(0), mem.load(1), mem.load(2), mem.load(3)), (7, 8, 9, 0));
}

#[test]
fn test_cmem_load_data_fills_all_of_cmem() {
    let mut mem = CMem::new();
    let mut data = vec![0i64; CMEM_SIZE];
    data[CMEM_SIZE - 1] = -1;
    mem.load_data(&data).unwrap();
    assert_eq!(mem.load(LAST), -1);
}

#[test]
fn test_cmem_load_data_past_the_end_is_an_error() {
    let mut mem = CMem::new();
    let data = vec![5i64; CMEM_SIZE + 1];
    let err = mem.load_data(&data).unwrap_err();
    assert!(
        matches!(
            err,
            cqam_core::error::CqamError::AddressOutOfRange { address, .. }
                if address == CMEM_SIZE as i64
        ),
        "{:?}",
        err
    );
    // Nothing was written.
    assert!(mem.is_empty());
}

// --- QMem --------------------------------------------------------------------
// Use a lightweight mock instead of DensityMatrix to avoid a circular
// dev-dependency from cqam-core → cqam-sim.

#[derive(Debug, Clone, PartialEq)]
struct MockQState {
    num_qubits: u8,
}

#[test]
fn test_qmem_new_all_empty() {
    let qmem: QMem<MockQState> = QMem::new();
    for addr in 0..=255u8 {
        assert!(qmem.load(addr).is_none());
    }
}

#[test]
fn test_qmem_store_and_load() {
    let mut qmem: QMem<MockQState> = QMem::new();
    let state = MockQState { num_qubits: 2 };
    qmem.store(10, state.clone());
    let loaded = qmem.load(10).unwrap();
    assert_eq!(loaded.num_qubits, 2);
}

#[test]
fn test_qmem_take_removes_slot() {
    let mut qmem: QMem<MockQState> = QMem::new();
    qmem.store(5, MockQState { num_qubits: 2 });
    assert!(qmem.is_occupied(5));
    let taken = qmem.take(5);
    assert!(taken.is_some());
    assert!(!qmem.is_occupied(5));
    assert!(qmem.load(5).is_none());
}

#[test]
fn test_qmem_take_returns_correct_value() {
    let mut qmem: QMem<MockQState> = QMem::new();
    qmem.store(42, MockQState { num_qubits: 3 });
    let taken = qmem.take(42).unwrap();
    assert_eq!(taken.num_qubits, 3);
}

#[test]
fn test_qmem_take_empty_slot_returns_none() {
    let mut qmem: QMem<MockQState> = QMem::new();
    assert!(qmem.take(100).is_none());
}

#[test]
fn test_qmem_is_occupied() {
    let mut qmem: QMem<MockQState> = QMem::new();
    assert!(!qmem.is_occupied(0));
    qmem.store(0, MockQState { num_qubits: 1 });
    assert!(qmem.is_occupied(0));
}

#[test]
fn test_qmem_overwrite() {
    let mut qmem: QMem<MockQState> = QMem::new();
    qmem.store(0, MockQState { num_qubits: 1 });
    qmem.store(0, MockQState { num_qubits: 2 });
    let loaded = qmem.load(0).unwrap();
    assert_eq!(loaded.num_qubits, 2);
}

#[test]
fn test_qmem_max_address() {
    let mut qmem: QMem<MockQState> = QMem::new();
    qmem.store(255, MockQState { num_qubits: 1 });
    assert!(qmem.is_occupied(255));
    let loaded = qmem.load(255).unwrap();
    assert_eq!(loaded.num_qubits, 1);
}

#[test]
fn test_qmem_default() {
    let qmem: QMem<MockQState> = QMem::default();
    assert!(!qmem.is_occupied(0));
    assert!(!qmem.is_occupied(255));
}
