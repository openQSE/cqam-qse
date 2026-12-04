//! Compiler passes, and the pass manager that runs them.
//!
//! Compilation has three stages: passes over the [`MicroProgram`]
//! (decomposition into standard gates, then routing), the lowering of the
//! program to the target's native gates, and passes over the native
//! [`Circuit`] (optimization). A [`PassManager`] holds the passes of the two
//! pass stages, in order; [`PassManager::new`] gives the passes of an
//! [`OptLevel`], and any [`Pass`] can be added to them.

use std::sync::Arc;

use cqam_core::circuit_ir::MicroProgram;
use cqam_core::native_ir::{Circuit, NativeGateSet};
use cqam_qpu::traits::{CalibrationData, ConnectivityGraph};

use crate::decompose::decompose_to_standard;
use crate::error::MicroError;
use crate::native_map::map_to_native;
use crate::optimize::optimize;
use crate::routing::{InitialLayout, RoutingResult, route_from};

/// What passes share besides the code they transform: the target, and what
/// earlier passes found out.
pub struct PassContext<'a> {
    /// The target's native gate set, which the lowering maps to.
    pub gate_set: &'a NativeGateSet,
    /// The target's coupling graph.
    pub connectivity: &'a ConnectivityGraph,
    /// The target's latest calibration, if it reports one.
    pub calibration: Option<&'a dyn CalibrationData>,
    /// Where routing put the program's qubits; `None` until a pass routes.
    pub routing: Option<RoutingResult>,
}

impl<'a> PassContext<'a> {
    /// A context for compiling to a target, before any pass has run.
    pub fn new(
        gate_set: &'a NativeGateSet,
        connectivity: &'a ConnectivityGraph,
        calibration: Option<&'a dyn CalibrationData>,
    ) -> Self {
        Self { gate_set, connectivity, calibration, routing: None }
    }
}

/// A transformation of code of type `Ir`: [`MicroProgram`] before the
/// lowering, [`Circuit`] after it.
pub trait Pass<Ir>: Send + Sync {
    /// The pass's name, for errors and logs.
    fn name(&self) -> &'static str;

    /// Transform `ir` in place.
    fn run(&self, ir: &mut Ir, ctx: &mut PassContext<'_>) -> Result<(), MicroError>;
}

/// Decomposes kernels, preparations and custom unitaries into standard
/// gates ([`decompose_to_standard`]).
pub struct Decompose;

impl Pass<MicroProgram> for Decompose {
    fn name(&self) -> &'static str {
        "decompose"
    }

    fn run(&self, ir: &mut MicroProgram, _ctx: &mut PassContext<'_>) -> Result<(), MicroError> {
        *ir = decompose_to_standard(ir)?;
        Ok(())
    }
}

/// Places the program's qubits on the device's and inserts SWAPs
/// ([`route_from`]); records the layouts in [`PassContext::routing`].
pub struct Route {
    /// Where routing starts the qubits.
    pub layout: InitialLayout,
}

impl Pass<MicroProgram> for Route {
    fn name(&self) -> &'static str {
        "route"
    }

    fn run(&self, ir: &mut MicroProgram, ctx: &mut PassContext<'_>) -> Result<(), MicroError> {
        let (routed, result) = route_from(ir, ctx.connectivity, ctx.calibration, self.layout)?;
        *ir = routed;
        ctx.routing = Some(result);
        Ok(())
    }
}

/// The peephole optimizer ([`optimize`]).
pub struct Peephole;

impl Pass<Circuit> for Peephole {
    fn name(&self) -> &'static str {
        "peephole"
    }

    fn run(&self, ir: &mut Circuit, _ctx: &mut PassContext<'_>) -> Result<(), MicroError> {
        optimize(ir);
        Ok(())
    }
}

/// How hard compilation works on the circuit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OptLevel {
    /// Decompose, and route from the identity layout: the quickest
    /// compilation, which leaves every gate the decompositions emit.
    Minimal,
    /// Also search for the initial layout, and run the peephole optimizer.
    #[default]
    Full,
}

/// A program pass, shareable between pipelines.
pub type ProgramPass = Arc<dyn Pass<MicroProgram>>;
/// A circuit pass, shareable between pipelines.
pub type CircuitPass = Arc<dyn Pass<Circuit>>;

/// The passes of a compilation, in order.
#[derive(Clone)]
pub struct PassManager {
    /// Run on the program, before the lowering to native gates.
    pub program_passes: Vec<ProgramPass>,
    /// Run on the native circuit.
    pub circuit_passes: Vec<CircuitPass>,
}

impl PassManager {
    /// The passes of `level`.
    pub fn new(level: OptLevel) -> Self {
        match level {
            OptLevel::Minimal => Self {
                program_passes: vec![
                    Arc::new(Decompose),
                    Arc::new(Route { layout: InitialLayout::Identity }),
                ],
                circuit_passes: vec![],
            },
            OptLevel::Full => Self {
                program_passes: vec![
                    Arc::new(Decompose),
                    Arc::new(Route { layout: InitialLayout::Search }),
                ],
                circuit_passes: vec![Arc::new(Peephole)],
            },
        }
    }

    /// The names of the passes, in the order they run (the lowering is
    /// `lower`).
    pub fn names(&self) -> Vec<&'static str> {
        let program = self.program_passes.iter().map(|p| p.name());
        let circuit = self.circuit_passes.iter().map(|p| p.name());
        program.chain(["lower"]).chain(circuit).collect()
    }

    /// Run the passes on `program`, lowering it to `ctx.gate_set` between
    /// the two stages.
    pub fn run(
        &self,
        program: &MicroProgram,
        ctx: &mut PassContext<'_>,
    ) -> Result<Circuit, MicroError> {
        let mut program = program.clone();
        for pass in &self.program_passes {
            pass.run(&mut program, ctx)?;
        }
        let mut circuit = map_to_native(&program, ctx.gate_set)?;
        for pass in &self.circuit_passes {
            pass.run(&mut circuit, ctx)?;
        }
        Ok(circuit)
    }
}

impl Default for PassManager {
    /// The passes of [`OptLevel::Full`].
    fn default() -> Self {
        Self::new(OptLevel::default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cqam_core::circuit_ir::{ApplyGate1q, Gate1q, Op, QWire};
    use std::sync::Mutex;

    #[test]
    fn test_levels_run_their_passes_in_order() {
        assert_eq!(PassManager::new(OptLevel::Minimal).names(), ["decompose", "route", "lower"]);
        assert_eq!(PassManager::default().names(), ["decompose", "route", "lower", "peephole"]);
    }

    /// Records what it sees: the circuit's size and whether routing ran.
    struct Probe(Mutex<Vec<(usize, bool)>>);

    impl Pass<Circuit> for Probe {
        fn name(&self) -> &'static str {
            "probe"
        }

        fn run(&self, ir: &mut Circuit, ctx: &mut PassContext<'_>) -> Result<(), MicroError> {
            self.0.lock().unwrap().push((ir.ops.len(), ctx.routing.is_some()));
            Ok(())
        }
    }

    /// Added passes run where they are put, and see what earlier passes
    /// recorded.
    #[test]
    fn test_added_passes_run_in_place() {
        let probe = Arc::new(Probe(Mutex::new(vec![])));
        let mut passes = PassManager::default();
        passes.circuit_passes.insert(0, probe.clone());
        passes.circuit_passes.push(probe.clone());
        let mut mp = MicroProgram::new(1);
        for _ in 0..2 {
            mp.push(Op::Gate1q(ApplyGate1q { wire: QWire(0), gate: Gate1q::X }));
        }
        let (gate_set, graph) = (NativeGateSet::Superconducting, ConnectivityGraph::linear(1));
        let circuit = passes.run(&mp, &mut PassContext::new(&gate_set, &graph, None)).unwrap();
        assert!(circuit.ops.is_empty());
        assert_eq!(*probe.0.lock().unwrap(), [(2, true), (0, true)]);
    }
}
