//! Classical and quantum memory abstractions for the CQAM virtual machine.
//!
//! Provides `CMem` (2^20 cells of i64, addressed by u32) and `QMem<Q>` (256
//! slots, addressed by u8). `QMem` is generic over what a slot holds (the VM
//! keeps backend handles there), so that `cqam-core` has no compile-time
//! dependency on a backend.

use std::sync::Arc;

use crate::constants::{CMEM_SIZE, QMEM_SLOTS};
use crate::error::CqamError;

/// Cells per CMEM page. A page is allocated on its first nonzero write;
/// copies of a memory share their pages until one of them writes to one.
const PAGE_CELLS: usize = 4096;

/// Classical memory: [`CMEM_SIZE`] (2^20) cells of i64, addressed by `u32`.
///
/// Every cell starts at zero. The cells live in pages of 4096 cells,
/// allocated on their first nonzero write and shared, copy-on-write, by the
/// copies of the memory: a fresh memory holds no page, and a copy (the
/// runner snapshots the context at each quantum section) costs one pointer
/// per page, not 8 MiB.
///
/// Accessed by `ildm`, `istr`, `fldm`, `fstr`, `zldm`, `zstr` and their
/// register-indirect forms.
#[derive(Clone)]
pub struct CMem {
    pages: Vec<Option<Arc<[i64; PAGE_CELLS]>>>,
}

impl Default for CMem {
    fn default() -> Self {
        Self { pages: vec![None; CMEM_SIZE / PAGE_CELLS] }
    }
}

impl std::fmt::Debug for CMem {
    /// The nonzero cells, by address.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_map().entries(self.non_zero_entries()).finish()
    }
}

impl CMem {
    /// Create a new zero-initialized classical memory.
    pub fn new() -> Self {
        Self::default()
    }

    /// Load the value at `CMEM[addr]`.
    ///
    /// # Panics
    ///
    /// If `addr` is not below [`CMEM_SIZE`]; the VM checks addresses first.
    pub fn load(&self, addr: u32) -> i64 {
        let addr = addr as usize;
        self.pages[addr / PAGE_CELLS].as_ref().map_or(0, |page| page[addr % PAGE_CELLS])
    }

    /// Store a value at `CMEM[addr]`.
    ///
    /// # Panics
    ///
    /// If `addr` is not below [`CMEM_SIZE`]; the VM checks addresses first.
    pub fn store(&mut self, addr: u32, val: i64) {
        let addr = addr as usize;
        let slot = &mut self.pages[addr / PAGE_CELLS];
        if slot.is_none() && val == 0 {
            return;
        }
        let page = slot.get_or_insert_with(|| Arc::new([0; PAGE_CELLS]));
        Arc::make_mut(page)[addr % PAGE_CELLS] = val;
    }

    /// Return the number of cells, [`CMEM_SIZE`].
    pub fn len(&self) -> usize {
        CMEM_SIZE
    }

    /// Whether every cell is zero; a cell written with 0 counts as unwritten.
    pub fn is_empty(&self) -> bool {
        self.non_zero_entries().next().is_none()
    }

    /// Pre-load a slice of values into CMEM starting at address 0.
    ///
    /// Used by the runner to install `.data` section content before execution.
    ///
    /// # Errors
    ///
    /// [`CqamError::AddressOutOfRange`] if `data` has more cells than CMEM;
    /// CMEM is left unchanged.
    pub fn load_data(&mut self, data: &[i64]) -> Result<(), CqamError> {
        if data.len() > CMEM_SIZE {
            return Err(CqamError::AddressOutOfRange {
                instruction: ".data preload".to_string(),
                address: data.len() as i64 - 1,
            });
        }
        for (addr, &val) in data.iter().enumerate() {
            self.store(addr as u32, val);
        }
        Ok(())
    }

    /// Iterate over all non-zero (addr, value) pairs, by address. Only the
    /// pages written to are visited.
    pub fn non_zero_entries(&self) -> impl Iterator<Item = (u32, i64)> + '_ {
        self.pages.iter().enumerate().flat_map(|(p, page)| {
            page.iter().flat_map(move |cells| {
                cells
                    .iter()
                    .enumerate()
                    .filter(|(_, v)| **v != 0)
                    .map(move |(i, v)| ((p * PAGE_CELLS + i) as u32, *v))
            })
        })
    }
}

// --- Quantum memory ----------------------------------------------------------

/// Quantum memory: 256 slots of quantum state, addressed by u8.
///
/// Generic over `Q: Clone + Debug` so that cqam-core has zero dependency
/// on the concrete simulation backend (cqam-sim).
///
/// Each slot is initially unoccupied (None). Slots are populated by QStore
/// and read by QLoad. This is separate from the quantum register file
/// (Q0-Q7 in ExecutionContext).
#[derive(Debug, Clone)]
pub struct QMem<Q: Clone + std::fmt::Debug> {
    slots: Vec<Option<Q>>,
}

impl<Q: Clone + std::fmt::Debug> Default for QMem<Q> {
    fn default() -> Self {
        Self { slots: (0..QMEM_SLOTS).map(|_| None).collect() }
    }
}

impl<Q: Clone + std::fmt::Debug> QMem<Q> {
    /// Create a new quantum memory with 256 empty slots.
    pub fn new() -> Self {
        Self::default()
    }

    /// Load the quantum state at `QMEM[addr]`.
    ///
    /// Returns None if the slot is unoccupied.
    pub fn load(&self, addr: u8) -> Option<&Q> {
        self.slots[addr as usize].as_ref()
    }

    /// Store a quantum state at `QMEM[addr]`.
    ///
    /// Overwrites any existing state in that slot.
    pub fn store(&mut self, addr: u8, state: Q) {
        self.slots[addr as usize] = Some(state);
    }

    /// Take (remove and return) the quantum state at `QMEM[addr]`.
    ///
    /// Leaves the slot empty (None). Useful for destructive operations.
    pub fn take(&mut self, addr: u8) -> Option<Q> {
        self.slots[addr as usize].take()
    }

    /// Check if a slot is occupied.
    pub fn is_occupied(&self, addr: u8) -> bool {
        self.slots[addr as usize].is_some()
    }
}
