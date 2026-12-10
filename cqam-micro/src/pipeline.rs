//! Compilation pipeline: the passes of a [`PassManager`] (by default
//! decompose, route, lower to native gates, optimize), with a cache.
//!
//! `CompilationPipeline::synthesize()` is the main entry point, transforming
//! a `circuit_ir::MicroProgram` into a hardware-ready `native_ir::Circuit`.

use crate::cache::{OP_CACHE, OpCache, ProgramKey, calibration_bits, circuit_size, program_key};
use crate::error::MicroError;
use crate::pass::{OptLevel, PassContext, PassManager};
use cqam_core::circuit_ir;
use cqam_core::lru::{CacheLimits, CacheStats, Lru, MIB};
use cqam_core::native_ir::{self, Circuit, NativeGateSet};
use cqam_qpu::traits::{CalibrationData, ConnectivityGraph, QpuMetrics};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;

/// The byte limit of a pipeline's circuit cache.
pub const CIRCUIT_CACHE_BYTES: usize = 64 * MIB;

pub struct CompilationPipeline {
    gate_set: NativeGateSet,
    connectivity: ConnectivityGraph,
    passes: PassManager,
    /// Shared with the pipeline's clones (`hfork` workers' backends').
    cache: Arc<Mutex<SharedCache>>,
    /// Shared with the pipeline's clones, and kept by `set_passes`: what
    /// it holds does not depend on the passes.
    ops: Arc<OpCache>,
    metrics: QpuMetrics,
}

/// The circuits a pipeline and its clones compiled, and the time they all
/// spent compiling. It is not locked while compiling: two clones that miss
/// the same program both compile it, to the same circuit.
struct SharedCache {
    circuits: Lru<ProgramKey, Circuit>,
    compile_secs: f64,
}

impl SharedCache {
    fn new(limits: CacheLimits) -> Arc<Mutex<Self>> {
        Arc::new(Mutex::new(Self { circuits: Lru::new(limits), compile_secs: 0.0 }))
    }
}

/// The cache. A panic elsewhere leaves it consistent: every change to it
/// is a single call.
fn lock(cache: &Mutex<SharedCache>) -> MutexGuard<'_, SharedCache> {
    cache.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

impl CompilationPipeline {
    /// A pipeline running the passes of [`OptLevel::Full`], caching up to
    /// `cache_capacity` circuits ([`CIRCUIT_CACHE_BYTES`] in all; 0 caches
    /// nothing).
    pub fn new(
        gate_set: NativeGateSet,
        connectivity: ConnectivityGraph,
        cache_capacity: usize,
    ) -> Self {
        Self {
            gate_set,
            connectivity,
            passes: PassManager::default(),
            cache: SharedCache::new(CacheLimits::new(cache_capacity, CIRCUIT_CACHE_BYTES)),
            ops: Arc::new(OpCache::new(OP_CACHE)),
            metrics: QpuMetrics::default(),
        }
    }

    /// Bound the op cache by `limits` from now on ([`OP_CACHE`] to start;
    /// [`CacheLimits::OFF`]: compile every op anew). The clones sharing
    /// the cache share the limits.
    pub fn set_op_cache_limits(&self, limits: CacheLimits) {
        self.ops.set_limits(limits);
    }

    /// What the op cache did, for this pipeline and every clone sharing it.
    pub fn op_cache_stats(&self) -> CacheStats {
        self.ops.stats()
    }

    /// Bound the circuit cache by `limits` from now on
    /// ([`CacheLimits::OFF`]: compile every program anew). The clones
    /// sharing the cache share the limits.
    pub fn set_cache_limits(&mut self, limits: CacheLimits) {
        lock(&self.cache).circuits.set_limits(limits);
    }

    /// The circuit cache's limits.
    pub fn cache_limits(&self) -> CacheLimits {
        lock(&self.cache).circuits.limits()
    }

    /// What the circuit cache did, for this pipeline and every clone
    /// sharing it; [`Self::metrics`] counts this pipeline's alone.
    pub fn shared_cache_stats(&self) -> CacheStats {
        lock(&self.cache).circuits.stats()
    }

    /// The seconds this pipeline and every clone sharing its cache spent
    /// compiling.
    pub fn shared_compile_secs(&self) -> f64 {
        lock(&self.cache).compile_secs
    }

    /// The passes the pipeline runs.
    pub fn passes(&self) -> &PassManager {
        &self.passes
    }

    /// Run `passes` from now on, with a cache of the pipeline's own,
    /// empty: the old one holds circuits the old passes compiled, and the
    /// clones made before keep it.
    pub fn set_passes(&mut self, passes: PassManager) {
        self.passes = passes;
        self.cache = SharedCache::new(self.cache_limits());
    }

    /// Run the passes of `level` from now on (see [`Self::set_passes`]).
    pub fn set_opt_level(&mut self, level: OptLevel) {
        self.set_passes(PassManager::new(level));
    }

    pub fn synthesize(
        &mut self,
        program: &circuit_ir::MicroProgram,
        calibration: Option<&dyn CalibrationData>,
    ) -> Result<Circuit, MicroError> {
        // 1. Exact program key: a hit means an identical program was
        // compiled with the same calibration.
        let calibration_key = calibration_bits(&self.connectivity, calibration);
        let key = program_key(program, calibration_key.as_deref());

        // 2. Check cache
        let cached = lock(&self.cache).circuits.get(&key).cloned();
        if let Some(cached) = cached {
            self.metrics.cache_hits += 1;
            self.metrics.compilations += 1;
            return Ok(cached);
        }
        self.metrics.cache_misses += 1;

        // 3. Compile.
        let native = self.compile(program, calibration)?;

        // 4. Update metrics
        self.metrics.swap_count += native.swap_count;
        self.metrics.circuit_depth = native.depth;
        self.metrics.physical_qubits_used = native.num_physical_qubits;
        self.metrics.compilations += 1;

        // 5. Cache the result
        let size = key.size() + circuit_size(&native);
        let mut cache = lock(&self.cache);
        let evicted = cache.circuits.stats().evictions;
        cache.circuits.insert(key, native.clone(), size);
        self.metrics.cache_evictions += cache.circuits.stats().evictions - evicted;

        Ok(native)
    }

    /// Compile `program`, an op on its own (the predicted monitor compiles
    /// each op so), through the op cache rather than the circuit cache, so
    /// that the ops of a long program do not crowd its circuits out. The
    /// metrics count the time compiling took, and nothing else: they
    /// describe the circuits the device runs.
    pub fn synthesize_op(
        &mut self,
        program: &circuit_ir::MicroProgram,
        calibration: Option<&dyn CalibrationData>,
    ) -> Result<Circuit, MicroError> {
        let calibration_key = calibration_bits(&self.connectivity, calibration);
        let ops = Arc::clone(&self.ops);
        ops.circuit(program, calibration_key.as_deref(), || self.compile(program, calibration))
    }

    /// Run the passes on `program`, its decompositions through the op
    /// cache, and check that the circuit fits the device: the passes are
    /// configurable, and may not route.
    fn compile(
        &mut self,
        program: &circuit_ir::MicroProgram,
        calibration: Option<&dyn CalibrationData>,
    ) -> Result<Circuit, MicroError> {
        let start = Instant::now();
        let mut ctx = PassContext::new(&self.gate_set, &self.connectivity, calibration);
        ctx.op_cache = Some(&self.ops);
        let native = self.passes.run(program, &mut ctx);
        let secs = start.elapsed().as_secs_f64();
        self.metrics.compile_secs += secs;
        lock(&self.cache).compile_secs += secs;
        let mut native = native?;
        check_fits(&native, &self.connectivity)?;
        if let Some(routing) = ctx.routing {
            native.swap_count = routing.swaps_inserted;
            native.qubit_map =
                routing.virtual_to_physical.iter().map(|&p| native_ir::PhysicalQubit(p)).collect();
        }
        Ok(native)
    }

    pub fn metrics(&self) -> &QpuMetrics {
        &self.metrics
    }
}

/// Check that `circuit` fits on the device: no wider than it, and every
/// two-qubit gate on coupled qubits.
fn check_fits(circuit: &Circuit, connectivity: &ConnectivityGraph) -> Result<(), MicroError> {
    if circuit.num_physical_qubits > connectivity.num_qubits {
        return Err(MicroError::TooManyQubits {
            required: circuit.num_physical_qubits,
            available: connectivity.num_qubits,
        });
    }
    for op in &circuit.ops {
        if let native_ir::Op::Gate2q(g) = op
            && !connectivity.are_connected(g.qubit_a.0, g.qubit_b.0)
        {
            return Err(MicroError::RoutingFailed {
                detail: format!(
                    "a two-qubit gate on qubits {} and {}, which are not coupled",
                    g.qubit_a.0, g.qubit_b.0
                ),
            });
        }
    }
    Ok(())
}

impl Clone for CompilationPipeline {
    /// Clone the pipeline, sharing its cache: an `hfork` worker's backend
    /// finds the circuits the other threads compiled, which are those it
    /// would compile (compiling is deterministic).
    fn clone(&self) -> Self {
        Self {
            gate_set: self.gate_set.clone(),
            connectivity: self.connectivity.clone(),
            passes: self.passes.clone(),
            cache: Arc::clone(&self.cache),
            ops: Arc::clone(&self.ops),
            metrics: self.metrics.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cqam_core::circuit_ir::{
        ApplyGate1q as CApplyGate1q, ApplyGate2q as CApplyGate2q, ApplyKernel, Gate1q, Gate2q,
        MicroProgram, Op, Param, QWire,
    };
    use cqam_core::instruction::KernelId;
    use cqam_core::quantum_backend::KernelParams;

    #[test]
    fn test_synthesize_bell_circuit() {
        let mut mp = MicroProgram::new(2);
        mp.push(Op::Gate1q(CApplyGate1q { wire: QWire(0), gate: Gate1q::H }));
        mp.push(Op::Gate2q(CApplyGate2q { wire_a: QWire(0), wire_b: QWire(1), gate: Gate2q::Cx }));

        let conn = ConnectivityGraph::all_to_all(2);
        let mut pipeline = CompilationPipeline::new(NativeGateSet::Superconducting, conn, 16);
        let circuit = pipeline.synthesize(&mp, None).unwrap();
        assert!(!circuit.is_empty());
        assert!(circuit.gate2q_count() >= 1);
    }

    #[test]
    fn test_synthesize_cache_hit() {
        let mut mp = MicroProgram::new(1);
        mp.push(Op::Gate1q(CApplyGate1q {
            wire: QWire(0),
            gate: Gate1q::Rz(Param::Resolved(1.0)),
        }));

        let conn = ConnectivityGraph::all_to_all(1);
        let mut pipeline = CompilationPipeline::new(NativeGateSet::Superconducting, conn, 16);

        let c1 = pipeline.synthesize(&mp, None).unwrap();
        let c2 = pipeline.synthesize(&mp, None).unwrap();
        assert_eq!(pipeline.metrics().compilations, 2);
        assert_eq!(pipeline.metrics().cache_hits, 1);
        assert_eq!(format!("{:?}", c1.ops), format!("{:?}", c2.ops));
    }

    /// Calibration with one two-qubit error rate on every edge.
    struct TwoQubitError(f64);

    impl CalibrationData for TwoQubitError {
        fn t1(&self, _: u32) -> f64 {
            1e-4
        }
        fn t2(&self, _: u32) -> f64 {
            1e-4
        }
        fn single_gate_error(&self, _: u32) -> f64 {
            1e-4
        }
        fn two_gate_error(&self, _: u32, _: u32) -> f64 {
            self.0
        }
        fn readout_error(&self, _: u32) -> f64 {
            0.01
        }
        fn single_gate_time(&self) -> f64 {
            3.5e-8
        }
        fn two_gate_time(&self) -> f64 {
            3e-7
        }
        fn estimate_circuit_fidelity(&self, _: &Circuit) -> f64 {
            1.0
        }
    }

    /// A circuit is cached for the calibration it was routed with: a
    /// different calibration (or none) compiles anew, the same one hits.
    #[test]
    fn test_a_different_calibration_misses() {
        let mut mp = MicroProgram::new(2);
        mp.push(Op::Gate2q(CApplyGate2q { wire_a: QWire(0), wire_b: QWire(1), gate: Gate2q::Cx }));
        let conn = ConnectivityGraph::linear(3);
        let mut pipeline = CompilationPipeline::new(NativeGateSet::Superconducting, conn, 16);
        let low = TwoQubitError(0.01);
        let high = TwoQubitError(0.02);
        pipeline.synthesize(&mp, Some(&low)).unwrap();
        pipeline.synthesize(&mp, Some(&high)).unwrap();
        pipeline.synthesize(&mp, None).unwrap();
        assert_eq!(pipeline.metrics().cache_misses, 3);
        pipeline.synthesize(&mp, Some(&TwoQubitError(0.02))).unwrap();
        pipeline.synthesize(&mp, None).unwrap();
        assert_eq!(pipeline.metrics().cache_hits, 2);
        assert_eq!(pipeline.metrics().cache_misses, 3);
    }

    fn rx_program(theta: f64) -> MicroProgram {
        let mut mp = MicroProgram::new(1);
        mp.push(Op::Gate1q(CApplyGate1q {
            wire: QWire(0),
            gate: Gate1q::Rx(Param::Resolved(theta)),
        }));
        mp
    }

    #[test]
    fn test_init_on_fresh_wires_compiles_without_resets() {
        // INIT resets its wires; at the start of a circuit they are already
        // |0>, so the compiled circuit must not carry the resets.
        let mp = kernel_program(
            3,
            KernelId::Init,
            KernelParams::Int { param0: 0, param1: 0, param2: None, cmem_data: vec![] },
        );
        let mut pipeline = CompilationPipeline::new(
            NativeGateSet::Superconducting,
            ConnectivityGraph::all_to_all(3),
            16,
        );
        let circuit = pipeline.synthesize(&mp, None).unwrap();
        assert!(!circuit.ops.iter().any(|op| matches!(op, native_ir::Op::Reset(_))));
        assert!(!circuit.ops.is_empty());
    }

    fn kernel_program(n: u32, kernel: KernelId, params: KernelParams) -> MicroProgram {
        let mut mp = MicroProgram::new(n);
        mp.push(Op::Kernel(ApplyKernel { wires: (0..n).map(QWire).collect(), kernel, params }));
        mp
    }

    /// Compile `first` and then `second` with one pipeline, and `second` alone
    /// with a fresh one: the two compilations of `second` must agree.
    fn assert_second_matches_fresh(first: &MicroProgram, second: &MicroProgram) {
        let n = first.num_wires;
        let mut warm = CompilationPipeline::new(
            NativeGateSet::Superconducting,
            ConnectivityGraph::all_to_all(n),
            16,
        );
        let _ = warm.synthesize(first, None).unwrap();
        let after_first = warm.synthesize(second, None).unwrap();
        let mut cold = CompilationPipeline::new(
            NativeGateSet::Superconducting,
            ConnectivityGraph::all_to_all(n),
            16,
        );
        let fresh = cold.synthesize(second, None).unwrap();
        assert_eq!(format!("{:?}", after_first.ops), format!("{:?}", fresh.ops));
    }

    #[test]
    fn test_cache_does_not_reuse_circuit_for_new_rotation_angle() {
        assert_second_matches_fresh(&rx_program(1.0), &rx_program(2.0));
    }

    #[test]
    fn test_cache_does_not_reuse_circuit_for_new_kernel_params() {
        let rot =
            |t| kernel_program(2, KernelId::Rotate, KernelParams::Float { param0: t, param1: 0.0 });
        assert_second_matches_fresh(&rot(0.5), &rot(1.5));

        let grover = |t| {
            kernel_program(
                2,
                KernelId::GroverIter,
                KernelParams::Int { param0: t, param1: 0, param2: None, cmem_data: vec![] },
            )
        };
        assert_second_matches_fresh(&grover(0), &grover(3));

        let perm = |table: Vec<i64>| {
            kernel_program(
                2,
                KernelId::Permutation,
                KernelParams::Int { param0: 0, param1: 0, param2: None, cmem_data: table },
            )
        };
        assert_second_matches_fresh(&perm(vec![1, 2, 3, 0]), &perm(vec![1, 0, 2, 3]));
    }

    #[test]
    fn test_synthesize_linear_connectivity_swaps() {
        // A triangle of interactions does not fit on a line, whatever the
        // initial layout.
        let mut mp = MicroProgram::new(3);
        for (a, b) in [(0, 1), (1, 2), (0, 2)] {
            mp.push(Op::Gate2q(CApplyGate2q {
                wire_a: QWire(a),
                wire_b: QWire(b),
                gate: Gate2q::Cx,
            }));
        }

        let conn = ConnectivityGraph::linear(3);
        let mut pipeline = CompilationPipeline::new(NativeGateSet::Superconducting, conn, 16);
        let circuit = pipeline.synthesize(&mp, None).unwrap();
        assert!(circuit.swap_count >= 1, "Expected SWAP insertion on linear topology");
    }

    #[test]
    fn test_synthesize_kernel_fourier() {
        let mut mp = MicroProgram::new(2);
        mp.push(Op::Kernel(ApplyKernel {
            wires: vec![QWire(0), QWire(1)],
            kernel: KernelId::Fourier,
            params: KernelParams::Int { param0: 0, param1: 0, param2: None, cmem_data: vec![] },
        }));

        let conn = ConnectivityGraph::all_to_all(2);
        let mut pipeline = CompilationPipeline::new(NativeGateSet::Superconducting, conn, 16);
        let circuit = pipeline.synthesize(&mp, None).unwrap();
        assert!(!circuit.is_empty());
    }

    fn program(n: u32, ops: Vec<Op>) -> MicroProgram {
        let mut mp = MicroProgram::new(n);
        for op in ops {
            mp.push(op);
        }
        mp
    }

    fn x(w: u32) -> Op {
        Op::Gate1q(CApplyGate1q { wire: QWire(w), gate: Gate1q::X })
    }

    fn cx(a: u32, b: u32) -> Op {
        Op::Gate2q(CApplyGate2q { wire_a: QWire(a), wire_b: QWire(b), gate: Gate2q::Cx })
    }

    /// Minimal routes from the identity layout and keeps every gate; Full
    /// finds a layout that needs no SWAP, and cancels X X.
    #[test]
    fn test_opt_levels() {
        let mp = program(3, vec![x(0), x(0), cx(0, 2)]);
        let compile = |level| {
            let mut pipeline = CompilationPipeline::new(
                NativeGateSet::Superconducting,
                ConnectivityGraph::linear(3),
                16,
            );
            pipeline.set_opt_level(level);
            pipeline.synthesize(&mp, None).unwrap()
        };
        let minimal = compile(OptLevel::Minimal);
        assert_eq!(minimal.swap_count, 1);
        assert_eq!(minimal.gate1q_count(), 2);
        let full = compile(OptLevel::Full);
        assert_eq!(full.swap_count, 0);
        assert_eq!(full.gate1q_count(), 0);
        assert_eq!(full.gate2q_count(), 1);
    }

    /// The cache holds circuits compiled by the passes in use.
    #[test]
    fn test_changing_the_passes_empties_the_cache() {
        let mp = program(1, vec![x(0), x(0)]);
        let mut pipeline = CompilationPipeline::new(
            NativeGateSet::Superconducting,
            ConnectivityGraph::all_to_all(1),
            16,
        );
        assert_eq!(pipeline.synthesize(&mp, None).unwrap().ops.len(), 0);
        pipeline.set_opt_level(OptLevel::Minimal);
        assert_eq!(pipeline.synthesize(&mp, None).unwrap().ops.len(), 2);
        assert_eq!(pipeline.metrics().cache_hits, 0);
    }

    /// A kernel's decomposition is kept in the op cache: a program that
    /// differs elsewhere misses the circuit cache but finds it, and
    /// compiles to what it compiles to without the cache.
    #[test]
    fn test_a_kernel_is_decomposed_once() {
        let fourier = Op::Kernel(ApplyKernel {
            wires: vec![QWire(0), QWire(1), QWire(2)],
            kernel: KernelId::Fourier,
            params: KernelParams::Int { param0: 0, param1: 0, param2: None, cmem_data: vec![] },
        });
        let rz = |angle| {
            Op::Gate1q(CApplyGate1q { wire: QWire(0), gate: Gate1q::Rz(Param::Resolved(angle)) })
        };
        let new = || {
            CompilationPipeline::new(
                NativeGateSet::Superconducting,
                ConnectivityGraph::all_to_all(3),
                16,
            )
        };
        let mut pipeline = new();
        let mut uncached = new();
        uncached.set_cache_limits(CacheLimits::OFF);
        uncached.set_op_cache_limits(CacheLimits::OFF);
        for angle in [0.1, 0.2, 0.3] {
            let mp = program(3, vec![fourier.clone(), rz(angle)]);
            let circuit = pipeline.synthesize(&mp, None).unwrap();
            let fresh = uncached.synthesize(&mp, None).unwrap();
            assert_eq!(format!("{circuit:?}"), format!("{fresh:?}"));
        }
        let ops = pipeline.op_cache_stats();
        assert_eq!((ops.hits, ops.misses), (2, 1));
        assert_eq!(pipeline.shared_cache_stats().misses, 3);
        assert_eq!(uncached.op_cache_stats().hits, 0);
    }

    /// The predicted monitor's programs of one op go through the op cache:
    /// the circuit cache does not see them.
    #[test]
    fn test_one_op_programs_skip_the_circuit_cache() {
        let mut pipeline = CompilationPipeline::new(
            NativeGateSet::Superconducting,
            ConnectivityGraph::all_to_all(1),
            16,
        );
        let mp = program(1, vec![x(0)]);
        let first = pipeline.synthesize_op(&mp, None).unwrap();
        let again = pipeline.synthesize_op(&mp, None).unwrap();
        assert_eq!(format!("{first:?}"), format!("{again:?}"));
        let ops = pipeline.op_cache_stats();
        assert_eq!((ops.hits, ops.misses), (1, 1));
        let circuits = pipeline.shared_cache_stats();
        assert_eq!((circuits.hits, circuits.misses), (0, 0));
        assert_eq!(pipeline.metrics().compilations, 0);
    }

    /// Clones (hfork workers' backends) share the cache, and its counts; a
    /// clone given other passes starts a cache of its own.
    #[test]
    fn test_clones_share_the_cache() {
        let mp = program(1, vec![x(0), x(0)]);
        let mut pipeline = CompilationPipeline::new(
            NativeGateSet::Superconducting,
            ConnectivityGraph::all_to_all(1),
            16,
        );
        pipeline.synthesize(&mp, None).unwrap();
        let mut worker = pipeline.clone();
        assert_eq!(worker.synthesize(&mp, None).unwrap().ops.len(), 0);
        assert_eq!(worker.metrics().cache_hits, 1);
        let shared = pipeline.shared_cache_stats();
        assert_eq!((shared.hits, shared.misses), (1, 1));

        let mut minimal = pipeline.clone();
        minimal.set_opt_level(OptLevel::Minimal);
        assert_eq!(minimal.synthesize(&mp, None).unwrap().ops.len(), 2);
        // The others keep the old passes' circuit.
        assert_eq!(worker.synthesize(&mp, None).unwrap().ops.len(), 0);
        assert_eq!(pipeline.shared_cache_stats().hits, 2);
        assert_eq!(minimal.shared_cache_stats().misses, 1);
    }

    /// Passes that do not route cannot put a gate on uncoupled qubits.
    #[test]
    fn test_a_circuit_that_does_not_fit_is_refused() {
        let mut pipeline = CompilationPipeline::new(
            NativeGateSet::Superconducting,
            ConnectivityGraph::linear(3),
            16,
        );
        let mut passes = PassManager::new(OptLevel::Full);
        passes.program_passes.retain(|p| p.name() != "route");
        pipeline.set_passes(passes);
        let err = pipeline.synthesize(&program(3, vec![cx(0, 2)]), None).unwrap_err();
        assert!(matches!(&err, MicroError::RoutingFailed { detail } if detail.contains("0 and 2")));
        assert!(pipeline.synthesize(&program(3, vec![cx(0, 1)]), None).is_ok());
    }

    #[test]
    fn test_metrics_accumulation() {
        let mut mp = MicroProgram::new(2);
        mp.push(Op::Gate1q(CApplyGate1q { wire: QWire(0), gate: Gate1q::H }));

        let conn = ConnectivityGraph::all_to_all(2);
        let mut pipeline = CompilationPipeline::new(NativeGateSet::Superconducting, conn, 16);

        let _ = pipeline.synthesize(&mp, None).unwrap();
        let _ = pipeline.synthesize(&mp, None).unwrap();
        assert_eq!(pipeline.metrics().compilations, 2);
    }
}
