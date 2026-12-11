//! Compilation pipeline: the passes of a [`PassManager`] (by default
//! decompose, route, lower to native gates, optimize), with a cache.
//!
//! `CompilationPipeline::synthesize()` is the main entry point, transforming
//! a `circuit_ir::MicroProgram` into a hardware-ready `native_ir::Circuit`.

use crate::cache::{OP_CACHE, OpCache, ProgramKey, calibration_bits, circuit_size, program_key};
use crate::error::MicroError;
use crate::pass::{OptLevel, PassContext, PassManager};
use crate::template::{Slotted, Template};
use crate::trace::Trace;
use cqam_core::circuit_ir;
use cqam_core::lru::{CacheLimits, CacheStats, ExactKey, Lru, MIB};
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

/// The circuits a pipeline and its clones compiled, their templates, and
/// the time they all spent compiling. It is not locked while compiling:
/// two clones that miss the same program both compile it, to the same
/// circuit. Every part has the circuit cache's limits.
struct SharedCache {
    circuits: Lru<ProgramKey, Circuit>,
    /// Templates, by structure ([`crate::template`]).
    templates: Lru<ExactKey, Arc<Template>>,
    /// The structures that missed once, without a template: the next miss
    /// makes one.
    seen: Lru<ExactKey, ()>,
    /// Binds a guard refused.
    refused: u64,
    compile_secs: f64,
}

impl SharedCache {
    fn new(limits: CacheLimits) -> Arc<Mutex<Self>> {
        Arc::new(Mutex::new(Self {
            circuits: Lru::new(limits),
            templates: Lru::new(limits),
            seen: Lru::new(limits),
            refused: 0,
            compile_secs: 0.0,
        }))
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
        let mut cache = lock(&self.cache);
        cache.circuits.set_limits(limits);
        cache.templates.set_limits(limits);
        cache.seen.set_limits(limits);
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

    /// What the templates did, for this pipeline and every clone sharing
    /// them: a hit is a program bound to a template, unless a guard refused
    /// it (the count that follows), and then compiled.
    pub fn template_stats(&self) -> (CacheStats, u64) {
        let cache = lock(&self.cache);
        (cache.templates.stats(), cache.refused)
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

        // 3. Bind the structure's template, or compile.
        let native = self.bind_or_compile(program, calibration, calibration_key.as_deref())?;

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
        ops.circuit(program, calibration_key.as_deref(), || {
            self.compile(program, calibration, None).map(|(circuit, _)| circuit)
        })
    }

    /// The circuit of `program`, which missed the circuit cache: bound to
    /// its structure's template if there is one and its guards hold;
    /// compiled traced, its template kept, if the structure missed once
    /// before; compiled otherwise. Templates need passes that all trace,
    /// and a program with angles.
    fn bind_or_compile(
        &mut self,
        program: &circuit_ir::MicroProgram,
        calibration: Option<&dyn CalibrationData>,
        calibration_key: Option<&[u64]>,
    ) -> Result<Circuit, MicroError> {
        let plain =
            |this: &mut Self| this.compile(program, calibration, None).map(|(circuit, _)| circuit);
        if !self.passes.traces() {
            return plain(self);
        }
        let slotted = Slotted::of(program, calibration_key);
        if slotted.values.is_empty() {
            return plain(self);
        }
        let template = lock(&self.cache).templates.get(&slotted.key).cloned();
        if let Some(template) = template {
            let start = Instant::now();
            let bound = template.bind(&slotted.values);
            let secs = start.elapsed().as_secs_f64();
            self.metrics.compile_secs += secs;
            lock(&self.cache).compile_secs += secs;
            let Some(circuit) = bound else {
                lock(&self.cache).refused += 1;
                return plain(self);
            };
            if cfg!(debug_assertions) {
                let fresh = self.fresh(program, calibration)?;
                let encoded = |c: &Circuit| ExactKey::of(|e| c.encode(e));
                assert!(
                    encoded(&circuit) == encoded(&fresh),
                    "a bound template differs from a compile:\n{circuit:?}\n{fresh:?}"
                );
            }
            return Ok(circuit);
        }
        let seen = {
            let mut cache = lock(&self.cache);
            let seen = cache.seen.get(&slotted.key).is_some();
            if !seen {
                let size = slotted.key.size();
                cache.seen.insert(slotted.key.clone(), (), size);
            }
            seen
        };
        if !seen {
            return plain(self);
        }
        let (circuit, trace) =
            self.compile(&slotted.program, calibration, Some(slotted.trace()))?;
        let template = Template::new(circuit.clone(), trace.expect("compiled traced"));
        let size = slotted.key.size() + template.size();
        lock(&self.cache).templates.insert(slotted.key, Arc::new(template), size);
        Ok(circuit)
    }

    /// Run the passes on `program`, its decompositions through the op
    /// cache, tracing its angles if `trace` is given, and check that the
    /// circuit fits the device: the passes are configurable, and may not
    /// route. The trace comes back with the circuit's payload.
    fn compile(
        &mut self,
        program: &circuit_ir::MicroProgram,
        calibration: Option<&dyn CalibrationData>,
        trace: Option<Trace>,
    ) -> Result<(Circuit, Option<Trace>), MicroError> {
        let start = Instant::now();
        let mut ctx = PassContext::new(&self.gate_set, &self.connectivity, calibration);
        ctx.op_cache = Some(&self.ops);
        ctx.trace = trace;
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
        Ok((native, ctx.trace))
    }

    /// `program` compiled without a cache, a trace or a count: what a bound
    /// template is checked against in debug builds. The passes' checks
    /// ([`PassManager::verify`]) are off: they checked the template's
    /// compile, and would only slow every bind.
    fn fresh(
        &self,
        program: &circuit_ir::MicroProgram,
        calibration: Option<&dyn CalibrationData>,
    ) -> Result<Circuit, MicroError> {
        let mut ctx = PassContext::new(&self.gate_set, &self.connectivity, calibration);
        let passes = PassManager { verify: false, ..self.passes.clone() };
        let mut native = passes.run(program, &mut ctx)?;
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
    use std::f64::consts::PI;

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
    /// differs elsewhere (in its structure: one that differs in angles
    /// alone binds a template) misses the circuit cache but finds it, and
    /// compiles to what it compiles to without the cache.
    #[test]
    fn test_a_kernel_is_decomposed_once() {
        let fourier = Op::Kernel(ApplyKernel {
            wires: vec![QWire(0), QWire(1), QWire(2)],
            kernel: KernelId::Fourier,
            params: KernelParams::Int { param0: 0, param1: 0, param2: None, cmem_data: vec![] },
        });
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
        for xs in 1..=3 {
            let mp = program(3, [vec![fourier.clone()], vec![x(1); xs]].concat());
            let circuit = pipeline.synthesize(&mp, None).unwrap();
            let fresh = uncached.synthesize(&mp, None).unwrap();
            assert_eq!(format!("{circuit:?}"), format!("{fresh:?}"));
        }
        let ops = pipeline.op_cache_stats();
        assert_eq!((ops.hits, ops.misses), (2, 1));
        assert_eq!(pipeline.shared_cache_stats().misses, 3);
        assert_eq!(uncached.op_cache_stats().hits, 0);
    }

    /// A pipeline that caches nothing: what a bound template must equal.
    fn uncached(connectivity: ConnectivityGraph) -> CompilationPipeline {
        let mut pipeline =
            CompilationPipeline::new(NativeGateSet::Superconducting, connectivity, 16);
        pipeline.set_cache_limits(CacheLimits::OFF);
        pipeline.set_op_cache_limits(CacheLimits::OFF);
        pipeline
    }

    /// Equal circuits, bit for bit.
    fn same(a: &Circuit, b: &Circuit) -> bool {
        ExactKey::of(|e| a.encode(e)) == ExactKey::of(|e| b.encode(e))
    }

    fn gate(w: u32, gate: Gate1q) -> Op {
        Op::Gate1q(CApplyGate1q { wire: QWire(w), gate })
    }

    /// A sweep's programs differ only in their angles: the second compiles
    /// the structure's template, and the others bind it, each to the
    /// circuit a compile gives.
    #[test]
    fn test_a_sweep_binds_its_template() {
        let r = Param::Resolved;
        let sweep = |t: f64| {
            program(
                2,
                vec![
                    gate(0, Gate1q::Rx(r(t))),
                    cx(0, 1),
                    gate(1, Gate1q::Rz(r(2.0 * t))),
                    gate(0, Gate1q::Ry(r(-t))),
                    gate(1, Gate1q::U3(r(t), r(0.5), r(1.0 - t))),
                    gate(0, Gate1q::H),
                ],
            )
        };
        let mut pipeline = CompilationPipeline::new(
            NativeGateSet::Superconducting,
            ConnectivityGraph::linear(2),
            16,
        );
        let mut fresh = uncached(ConnectivityGraph::linear(2));
        for k in 0..7 {
            let mp = sweep(0.1 + 0.37 * k as f64);
            let circuit = pipeline.synthesize(&mp, None).unwrap();
            assert!(same(&circuit, &fresh.synthesize(&mp, None).unwrap()), "k = {k}");
        }
        let (templates, refused) = pipeline.template_stats();
        assert_eq!((templates.hits, templates.misses, refused), (5, 2, 0));
        assert_eq!(pipeline.shared_cache_stats().misses, 7);
    }

    /// Where new angles make an Rz vanish, a guard refuses the bind, and
    /// the program is compiled.
    #[test]
    fn test_a_guard_refuses_a_bind() {
        let r = Param::Resolved;
        let pair = |a: f64, b: f64| {
            program(
                1,
                vec![gate(0, Gate1q::Rz(r(a))), gate(0, Gate1q::H), gate(0, Gate1q::Rz(r(b)))],
            )
        };
        let mut pipeline = CompilationPipeline::new(
            NativeGateSet::Superconducting,
            ConnectivityGraph::linear(1),
            16,
        );
        let mut fresh = uncached(ConnectivityGraph::linear(1));
        // H's Rz(pi/2) merge with the angles: Rz(a + pi/2) SX Rz(pi/2 + b).
        let angles = [(0.1, 0.2), (0.3, 0.4), (-PI / 2.0, 0.5), (0.7, 0.9)];
        for (a, b) in angles {
            let mp = pair(a, b);
            let circuit = pipeline.synthesize(&mp, None).unwrap();
            assert!(same(&circuit, &fresh.synthesize(&mp, None).unwrap()), "{a}, {b}");
        }
        let (templates, refused) = pipeline.template_stats();
        assert_eq!((templates.hits, refused), (2, 1));
    }

    /// A pass that does not trace leaves templates out.
    #[test]
    fn test_templates_need_tracing_passes() {
        struct Nothing;
        impl crate::pass::Pass<Circuit> for Nothing {
            fn name(&self) -> &'static str {
                "nothing"
            }
            fn run(&self, _: &mut Circuit, _: &mut PassContext<'_>) -> Result<(), MicroError> {
                Ok(())
            }
        }
        let mut passes = PassManager::default();
        passes.circuit_passes.push(Arc::new(Nothing));
        let mut pipeline = CompilationPipeline::new(
            NativeGateSet::Superconducting,
            ConnectivityGraph::linear(1),
            16,
        );
        pipeline.set_passes(passes);
        for t in [0.1, 0.2, 0.3, 0.4] {
            let mp = program(1, vec![gate(0, Gate1q::Rx(Param::Resolved(t)))]);
            pipeline.synthesize(&mp, None).unwrap();
        }
        let (templates, _) = pipeline.template_stats();
        assert_eq!((templates.hits, templates.misses), (0, 0));
    }

    /// Random programs on a line of four qubits (so routing inserts SWAPs),
    /// each compiled for several random sets of angles, some of them
    /// multiples of pi/2 that make an Rz vanish: every circuit, bound or
    /// compiled, is the one a pipeline without caches compiles. Guards
    /// refuse some binds.
    #[test]
    fn test_bound_templates_equal_compiles() {
        let mut seed = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = |n: u64| {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (seed >> 33) % n
        };
        let line = ConnectivityGraph::linear(4);
        let mut pipeline =
            CompilationPipeline::new(NativeGateSet::Superconducting, line.clone(), 64);
        let mut fresh = uncached(line);
        for structure in 0..30 {
            // A structure: (kind, wires) per op; kind < 5 takes angles.
            let shape: Vec<(u64, u32, u32)> = (0..12)
                .map(|_| {
                    let a = next(4) as u32;
                    let b = (a + 1 + next(3) as u32) % 4;
                    (next(9), a, b)
                })
                .collect();
            for set in 0..6 {
                let mut angle = || match next(4) {
                    0 => [0.0, PI / 2.0, PI, -PI, 2.0 * PI, -PI / 2.0][next(6) as usize],
                    _ => (next(20_000) as f64 - 10_000.0) / 1_000.0,
                };
                let ops = shape
                    .iter()
                    .map(|&(kind, a, b)| {
                        let r = Param::Resolved;
                        match kind {
                            0 => gate(a, Gate1q::Rx(r(angle()))),
                            1 => gate(a, Gate1q::Ry(r(angle()))),
                            2 | 3 => gate(a, Gate1q::Rz(r(angle()))),
                            4 => gate(a, Gate1q::U3(r(angle()), r(angle()), r(angle()))),
                            5 => gate(a, Gate1q::H),
                            6 => gate(a, Gate1q::T),
                            _ => cx(a, b),
                        }
                    })
                    .collect();
                let mp = program(4, ops);
                let circuit = pipeline.synthesize(&mp, None).unwrap();
                let want = fresh.synthesize(&mp, None).unwrap();
                assert!(
                    same(&circuit, &want),
                    "structure {structure}, set {set}:\n{circuit:?}\n{want:?}"
                );
            }
        }
        let (templates, refused) = pipeline.template_stats();
        assert!(templates.hits > 60 && refused > 0, "{templates}, {refused} refused");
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
