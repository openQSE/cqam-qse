//! Cache of compiled circuits with LRU eviction.
//!
//! Entries are keyed by an exact fingerprint of the input `MicroProgram`:
//! every op, wire and parameter value takes part in it, so a hit returns a
//! circuit compiled from an identical program. (Two programs that differ only
//! in parameter values compile to different native circuits: the optimizer
//! merges and drops rotations by value, so no fixed set of slots in a compiled
//! circuit can be rebound to new values.)

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use cqam_core::circuit_ir::{Gate1q, Gate2q, MicroProgram, Op, Param};
use cqam_core::complex::C64;
use cqam_core::native_ir::Circuit;
use cqam_core::quantum_backend::KernelParams;

/// LRU circuit cache using a simple Vec-based approach.
pub struct CircuitCache {
    /// Entries ordered by recency: most-recently-used at the end.
    entries: Vec<(u128, Circuit)>,
    /// Maximum number of entries (0 disables caching).
    capacity: usize,
    /// Cache statistics.
    hits: u64,
    misses: u64,
}

impl CircuitCache {
    pub fn new(capacity: usize) -> Self {
        Self {
            entries: Vec::with_capacity(capacity),
            capacity,
            hits: 0,
            misses: 0,
        }
    }

    /// Look up a compiled circuit by program key.
    /// On hit, moves the entry to the end (most recent).
    pub fn lookup(&mut self, key: u128) -> Option<&Circuit> {
        if let Some(pos) = self.entries.iter().position(|(k, _)| *k == key) {
            self.hits += 1;
            let entry = self.entries.remove(pos);
            self.entries.push(entry);
            self.entries.last().map(|(_, c)| c)
        } else {
            self.misses += 1;
            None
        }
    }

    /// Insert a compiled circuit. Evicts the LRU entry if at capacity.
    pub fn insert(&mut self, key: u128, circuit: Circuit) {
        if self.capacity == 0 {
            return;
        }
        if let Some(pos) = self.entries.iter().position(|(k, _)| *k == key) {
            self.entries.remove(pos);
        }
        if self.entries.len() >= self.capacity {
            self.entries.remove(0); // evict LRU (oldest = front)
        }
        self.entries.push((key, circuit));
    }

    /// Cache hit rate as a fraction in [0.0, 1.0].
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 { 0.0 } else { self.hits as f64 / total as f64 }
    }

    /// Number of cache hits.
    pub fn hits(&self) -> u64 {
        self.hits
    }

    /// Number of cache misses.
    pub fn misses(&self) -> u64 {
        self.misses
    }

    /// Maximum number of entries this cache can hold.
    pub fn capacity(&self) -> usize {
        self.capacity
    }
}

/// Exact 128-bit fingerprint of a program: two independently salted 64-bit
/// hashes over the wire count and every op with all of its parameter values.
pub fn program_key(program: &MicroProgram) -> u128 {
    let half = |salt: u64| {
        let mut h = DefaultHasher::new();
        salt.hash(&mut h);
        program.num_wires.hash(&mut h);
        program.ops.len().hash(&mut h);
        for op in &program.ops {
            hash_op(op, &mut h);
        }
        h.finish()
    };
    ((half(0x9e37_79b9_7f4a_7c15) as u128) << 64) | half(0xc2b2_ae3d_27d4_eb4f) as u128
}

fn hash_c64<H: Hasher>(c: &C64, h: &mut H) {
    c.0.to_bits().hash(h);
    c.1.to_bits().hash(h);
}

fn hash_param<H: Hasher>(p: &Param, h: &mut H) {
    match p {
        Param::Resolved(v) => {
            0u8.hash(h);
            v.to_bits().hash(h);
        }
        Param::Symbolic { name, tier } => {
            1u8.hash(h);
            name.hash(h);
            tier.hash(h);
        }
    }
}

fn hash_kernel_params<H: Hasher>(p: &KernelParams, h: &mut H) {
    match p {
        KernelParams::Int { param0, param1, cmem_data } => {
            0u8.hash(h);
            param0.hash(h);
            param1.hash(h);
            cmem_data.hash(h);
        }
        KernelParams::Float { param0, param1 } => {
            1u8.hash(h);
            param0.to_bits().hash(h);
            param1.to_bits().hash(h);
        }
        KernelParams::Complex { param0, param1 } => {
            2u8.hash(h);
            hash_c64(param0, h);
            hash_c64(param1, h);
        }
    }
}

fn hash_gate1q<H: Hasher>(g: &Gate1q, h: &mut H) {
    std::mem::discriminant(g).hash(h);
    match g {
        Gate1q::Rx(p) | Gate1q::Ry(p) | Gate1q::Rz(p) => hash_param(p, h),
        Gate1q::U3(a, b, c) => {
            hash_param(a, h);
            hash_param(b, h);
            hash_param(c, h);
        }
        Gate1q::Custom(m) => m.iter().for_each(|c| hash_c64(c, h)),
        _ => {}
    }
}

fn hash_gate2q<H: Hasher>(g: &Gate2q, h: &mut H) {
    std::mem::discriminant(g).hash(h);
    if let Gate2q::Custom(m) = g {
        m.iter().for_each(|c| hash_c64(c, h));
    }
}

fn hash_op<H: Hasher>(op: &Op, h: &mut H) {
    std::mem::discriminant(op).hash(h);
    match op {
        Op::Prep(p) => {
            p.wires.hash(h);
            (p.dist as u8).hash(h);
        }
        Op::Kernel(k) => {
            k.wires.hash(h);
            (k.kernel as u8).hash(h);
            hash_kernel_params(&k.params, h);
        }
        Op::Gate1q(g) => {
            g.wire.hash(h);
            hash_gate1q(&g.gate, h);
        }
        Op::Gate2q(g) => {
            g.wire_a.hash(h);
            g.wire_b.hash(h);
            hash_gate2q(&g.gate, h);
        }
        Op::CustomUnitary { wires, matrix } => {
            wires.hash(h);
            matrix.len().hash(h);
            matrix.iter().for_each(|c| hash_c64(c, h));
        }
        Op::Measure(o) => {
            o.wires.hash(h);
            (o.mode as u8).hash(h);
            o.ctx0.hash(h);
            o.ctx1.hash(h);
        }
        Op::Barrier(b) => b.wires.hash(h),
        Op::MeasQubit { wire } => wire.hash(h),
        Op::Reset(r) => r.wire.hash(h),
        Op::GlobalPhase(phi) => phi.to_bits().hash(h),
        Op::PrepProduct(pp) => {
            pp.wires.hash(h);
            pp.amplitudes.len().hash(h);
            for (a, b) in &pp.amplitudes {
                hash_c64(a, h);
                hash_c64(b, h);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cqam_core::circuit_ir::{ApplyGate1q as CApplyGate1q, QWire};
    use cqam_core::native_ir::{ApplyGate1q, NativeGate1, Op as NOp, PhysicalQubit};

    fn make_circuit() -> Circuit {
        let mut c = Circuit::new(1);
        c.ops.push(NOp::Gate1q(ApplyGate1q {
            qubit: PhysicalQubit(0),
            gate: NativeGate1::Rz(1.0),
        }));
        c
    }

    fn rz_program(angle: f64) -> MicroProgram {
        let mut mp = MicroProgram::new(1);
        mp.push(Op::Gate1q(CApplyGate1q {
            wire: QWire(0),
            gate: Gate1q::Rz(Param::Resolved(angle)),
        }));
        mp
    }

    #[test]
    fn test_cache_insert_and_lookup() {
        let mut cache = CircuitCache::new(10);
        cache.insert(42, make_circuit());
        assert!(cache.lookup(42).is_some());
    }

    #[test]
    fn test_cache_miss() {
        let mut cache = CircuitCache::new(10);
        assert!(cache.lookup(99).is_none());
    }

    #[test]
    fn test_cache_lru_eviction() {
        let mut cache = CircuitCache::new(2);
        cache.insert(1, make_circuit());
        cache.insert(2, make_circuit());
        cache.insert(3, make_circuit()); // evicts key 1
        assert!(cache.lookup(1).is_none());
        assert!(cache.lookup(2).is_some());
        assert!(cache.lookup(3).is_some());
    }

    #[test]
    fn test_cache_hit_rate() {
        let mut cache = CircuitCache::new(10);
        cache.insert(1, make_circuit());
        let _ = cache.lookup(1); // hit
        let _ = cache.lookup(2); // miss
        assert!((cache.hit_rate() - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_cache_same_key_updates() {
        let mut cache = CircuitCache::new(10);
        cache.insert(1, make_circuit());
        cache.insert(1, make_circuit());
        assert!(cache.lookup(1).is_some());
        assert_eq!(cache.entries.len(), 1);
    }

    #[test]
    fn test_cache_lookup_promotes_to_mru() {
        let mut cache = CircuitCache::new(3);
        cache.insert(1, make_circuit());
        cache.insert(2, make_circuit());
        cache.insert(3, make_circuit());
        let _ = cache.lookup(1);
        cache.insert(4, make_circuit()); // evicts key 2 (now LRU)
        assert!(cache.lookup(1).is_some());
        assert!(cache.lookup(2).is_none());
    }

    #[test]
    fn test_zero_capacity_cache_stores_nothing() {
        let mut cache = CircuitCache::new(0);
        cache.insert(1, make_circuit());
        assert!(cache.lookup(1).is_none());
    }

    #[test]
    fn test_program_key_depends_on_parameter_values() {
        assert_eq!(program_key(&rz_program(1.0)), program_key(&rz_program(1.0)));
        assert_ne!(program_key(&rz_program(1.0)), program_key(&rz_program(2.0)));
    }
}
