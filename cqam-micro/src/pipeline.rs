//! Compilation pipeline: decompose -> route -> native_map -> optimize -> cache.
//!
//! `CompilationPipeline::synthesize()` is the main entry point, transforming
//! a `circuit_ir::MicroProgram` into a hardware-ready `native_ir::Circuit`.

use crate::cache::{CircuitCache, program_key};
use crate::decompose::decompose_to_standard;
use crate::error::MicroError;
use crate::native_map::map_to_native;
use crate::optimize::optimize;
use crate::routing::route;
use cqam_core::circuit_ir;
use cqam_core::native_ir::{self, Circuit, NativeGateSet};
use cqam_qpu::traits::{CalibrationData, ConnectivityGraph, QpuMetrics};

pub struct CompilationPipeline {
    gate_set: NativeGateSet,
    connectivity: ConnectivityGraph,
    cache: CircuitCache,
    metrics: QpuMetrics,
}

impl CompilationPipeline {
    pub fn new(
        gate_set: NativeGateSet,
        connectivity: ConnectivityGraph,
        cache_capacity: usize,
    ) -> Self {
        Self {
            gate_set,
            connectivity,
            cache: CircuitCache::new(cache_capacity),
            metrics: QpuMetrics::default(),
        }
    }

    pub fn synthesize(
        &mut self,
        program: &circuit_ir::MicroProgram,
        calibration: Option<&dyn CalibrationData>,
    ) -> Result<Circuit, MicroError> {
        // 1. Exact program key: a hit means an identical program was compiled.
        let key = program_key(program);

        // 2. Check cache
        if let Some(cached) = self.cache.lookup(&key) {
            self.metrics.cache_hits += 1;
            self.metrics.compilations += 1;
            return Ok(cached.clone());
        }

        // 3. Full compilation pipeline
        // 3a. Decompose kernels to standard gate set
        let decomposed = decompose_to_standard(program)?;

        // 3b. Route on connectivity graph
        let (routed, routing_result) = route(&decomposed, &self.connectivity, calibration)?;

        // 3c. Map to native gate set
        let mut native = map_to_native(&routed, &self.gate_set)?;

        // 3d. Optimize
        optimize(&mut native);

        // 4. Update metrics
        native.swap_count = routing_result.swaps_inserted;
        native.qubit_map = routing_result
            .virtual_to_physical
            .iter()
            .map(|&p| native_ir::PhysicalQubit(p))
            .collect();
        self.metrics.swap_count += routing_result.swaps_inserted;
        self.metrics.circuit_depth = native.depth;
        self.metrics.physical_qubits_used = native.num_physical_qubits;
        self.metrics.compilations += 1;

        // 5. Cache the result
        self.cache.insert(key, native.clone());

        Ok(native)
    }

    pub fn metrics(&self) -> &QpuMetrics {
        &self.metrics
    }
}

impl Clone for CompilationPipeline {
    /// Clone the pipeline, but start with a fresh empty cache.
    ///
    /// Fork threads run short-lived quantum sections that will not benefit from
    /// the parent's cached compiled circuits, so the cache is not copied.
    fn clone(&self) -> Self {
        Self {
            gate_set: self.gate_set.clone(),
            connectivity: self.connectivity.clone(),
            cache: CircuitCache::new(self.cache.capacity()),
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
            KernelParams::Int { param0: 0, param1: 0, cmem_data: vec![] },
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
                KernelParams::Int { param0: t, param1: 0, cmem_data: vec![] },
            )
        };
        assert_second_matches_fresh(&grover(0), &grover(3));

        let perm = |table: Vec<i64>| {
            kernel_program(
                2,
                KernelId::Permutation,
                KernelParams::Int { param0: 0, param1: 0, cmem_data: table },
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
            params: KernelParams::Int { param0: 0, param1: 0, cmem_data: vec![] },
        }));

        let conn = ConnectivityGraph::all_to_all(2);
        let mut pipeline = CompilationPipeline::new(NativeGateSet::Superconducting, conn, 16);
        let circuit = pipeline.synthesize(&mp, None).unwrap();
        assert!(!circuit.is_empty());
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
