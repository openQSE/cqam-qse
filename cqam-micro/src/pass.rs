//! Compiler passes, and the pass manager that runs them.
//!
//! Compilation has three stages: passes over the [`MicroProgram`]
//! (decomposition into standard gates, then routing), the lowering of the
//! program to the target's native gates, and passes over the native
//! [`Circuit`] (optimization). A [`PassManager`] holds the passes of the two
//! pass stages, in order; [`PassManager::new`] gives the passes of an
//! [`OptLevel`], and any [`Pass`] can be added to them. In debug builds the
//! manager also checks that each pass, and the lowering, kept what the
//! circuit computes ([`crate::verify`]).

use std::sync::Arc;

use cqam_core::circuit_ir::MicroProgram;
use cqam_core::native_ir::{Circuit, NativeGateSet};
use cqam_qpu::traits::{CalibrationData, ConnectivityGraph};

use crate::cache::OpCache;
use crate::decompose::decompose_to_standard_cached;
use crate::error::MicroError;
use crate::native_map::{map_to_native, map_to_native_traced};
use crate::optimize::{optimize, optimize_traced};
use crate::routing::{InitialLayout, RoutingResult, route_from};
use crate::trace::Trace;
use crate::verify;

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
    /// The cache of op decompositions the decompose pass uses, if any.
    pub op_cache: Option<&'a OpCache>,
    /// The tracing of the program's traced angles (`Param::Traced`), if
    /// the compile traces them ([`crate::trace`]).
    pub trace: Option<Trace>,
}

impl<'a> PassContext<'a> {
    /// A context for compiling to a target, before any pass has run.
    pub fn new(
        gate_set: &'a NativeGateSet,
        connectivity: &'a ConnectivityGraph,
        calibration: Option<&'a dyn CalibrationData>,
    ) -> Self {
        Self { gate_set, connectivity, calibration, routing: None, op_cache: None, trace: None }
    }
}

/// A transformation of code of type `Ir`: [`MicroProgram`] before the
/// lowering, [`Circuit`] after it.
pub trait Pass<Ir>: Send + Sync {
    /// The pass's name, for errors and logs.
    fn name(&self) -> &'static str;

    /// Transform `ir` in place.
    fn run(&self, ir: &mut Ir, ctx: &mut PassContext<'_>) -> Result<(), MicroError>;

    /// Whether the pass keeps traced angles exact ([`crate::trace`]): it
    /// moves an op's traced parameters, and its payload, with the op, and
    /// computes and decides on them only through [`PassContext::trace`].
    /// A compile can be bound to new angles only if every pass does; a
    /// pass that does not say so is taken not to.
    fn traces(&self) -> bool {
        false
    }

    /// For a pass that moves qubits between wires, after it has run: the
    /// wire each wire's qubit ended on, by the wire it started on. `None`
    /// (the default) means each stays on its own wire.
    fn moved_to<'c>(&self, _ctx: &'c PassContext<'_>) -> Option<&'c [u32]> {
        None
    }
}

/// Decomposes kernels, preparations and custom unitaries into standard
/// gates ([`crate::decompose::decompose_to_standard`]), through the
/// context's op cache if it has one.
pub struct Decompose;

impl Pass<MicroProgram> for Decompose {
    fn name(&self) -> &'static str {
        "decompose"
    }

    fn run(&self, ir: &mut MicroProgram, ctx: &mut PassContext<'_>) -> Result<(), MicroError> {
        *ir = decompose_to_standard_cached(ir, ctx.op_cache)?;
        Ok(())
    }

    /// One-qubit gates, whose parameters are the traced angles, pass
    /// through; what it computes, it computes from the other ops'
    /// parameters, which are not traced.
    fn traces(&self) -> bool {
        true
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

    /// Ops move with their gates, parameters included; no parameter is
    /// read.
    fn traces(&self) -> bool {
        true
    }

    fn moved_to<'c>(&self, ctx: &'c PassContext<'_>) -> Option<&'c [u32]> {
        ctx.routing.as_ref().map(|r| r.virtual_to_physical.as_slice())
    }
}

/// The peephole optimizer ([`optimize`]).
pub struct Peephole;

impl Pass<Circuit> for Peephole {
    fn name(&self) -> &'static str {
        "peephole"
    }

    fn run(&self, ir: &mut Circuit, ctx: &mut PassContext<'_>) -> Result<(), MicroError> {
        match ctx.trace.as_mut() {
            Some(trace) => optimize_traced(ir, trace),
            None => optimize(ir),
        }
        Ok(())
    }

    fn traces(&self) -> bool {
        true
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
    /// Whether to check that each pass kept what the circuit computes,
    /// failing with [`MicroError::PassChangedCircuit`] if one did not
    /// ([`crate::verify`]). On in debug builds.
    pub verify: bool,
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
                verify: cfg!(debug_assertions),
            },
            OptLevel::Full => Self {
                program_passes: vec![
                    Arc::new(Decompose),
                    Arc::new(Route { layout: InitialLayout::Search }),
                ],
                circuit_passes: vec![Arc::new(Peephole)],
                verify: cfg!(debug_assertions),
            },
        }
    }

    /// Whether every pass keeps traced angles exact ([`Pass::traces`]),
    /// so that a compile of traced angles can be bound to new ones.
    pub fn traces(&self) -> bool {
        self.program_passes.iter().all(|p| p.traces())
            && self.circuit_passes.iter().all(|p| p.traces())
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
            let before = self.verify.then(|| verify::program_steps(&program)).flatten();
            pass.run(&mut program, ctx)?;
            if let Some(before) = before
                && let Some(after) = verify::program_steps(&program)
            {
                verify::check(pass.name(), &before, &after, pass.moved_to(ctx))?;
            }
        }
        let mut circuit = match ctx.trace.as_mut() {
            Some(trace) => map_to_native_traced(&program, ctx.gate_set, trace)?,
            None => map_to_native(&program, ctx.gate_set)?,
        };
        if self.verify
            && let Some(before) = verify::program_steps(&program)
        {
            verify::check("lower", &before, &verify::circuit_steps(&circuit), None)?;
        }
        for pass in &self.circuit_passes {
            let before = self.verify.then(|| verify::circuit_steps(&circuit));
            pass.run(&mut circuit, ctx)?;
            if let Some(before) = before {
                let after = verify::circuit_steps(&circuit);
                verify::check(pass.name(), &before, &after, pass.moved_to(ctx))?;
            }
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

    /// Drops a program's last op.
    struct DropLast;

    impl Pass<MicroProgram> for DropLast {
        fn name(&self) -> &'static str {
            "drop-last"
        }

        fn run(&self, ir: &mut MicroProgram, _: &mut PassContext<'_>) -> Result<(), MicroError> {
            ir.ops.pop();
            Ok(())
        }
    }

    /// Negates every Rz angle.
    struct NegateRz;

    impl Pass<Circuit> for NegateRz {
        fn name(&self) -> &'static str {
            "negate-rz"
        }

        fn run(&self, ir: &mut Circuit, _: &mut PassContext<'_>) -> Result<(), MicroError> {
            for op in &mut ir.ops {
                if let cqam_core::native_ir::Op::Gate1q(g) = op
                    && let cqam_core::native_ir::NativeGate1::Rz(t) = &mut g.gate
                {
                    *t = -*t;
                }
            }
            Ok(())
        }
    }

    /// H then T on wire 0, and a CX to wire 2.
    fn h_t_cx() -> MicroProgram {
        use cqam_core::circuit_ir::{ApplyGate2q, Gate2q};
        let mut mp = MicroProgram::new(3);
        mp.push(Op::Gate1q(ApplyGate1q { wire: QWire(0), gate: Gate1q::H }));
        mp.push(Op::Gate1q(ApplyGate1q { wire: QWire(0), gate: Gate1q::T }));
        mp.push(Op::Gate2q(ApplyGate2q { wire_a: QWire(0), wire_b: QWire(2), gate: Gate2q::Cx }));
        mp
    }

    /// With the check on, a pass that changes what the circuit computes
    /// fails the compilation; without it, it does not. The real passes,
    /// routing included, pass it.
    /// The built-in passes keep traced angles exact; a pass that does not
    /// say so, like these, makes a pass list that does not.
    #[test]
    fn test_only_the_builtin_passes_trace() {
        assert!(PassManager::new(OptLevel::Full).traces());
        assert!(PassManager::new(OptLevel::Minimal).traces());
        let mut custom = PassManager::default();
        custom.circuit_passes.push(Arc::new(NegateRz));
        assert!(!custom.traces());
        let mut custom = PassManager::default();
        custom.program_passes.push(Arc::new(DropLast));
        assert!(!custom.traces());
    }

    #[test]
    fn test_the_check_finds_broken_passes() {
        let (gate_set, graph) = (NativeGateSet::Superconducting, ConnectivityGraph::linear(3));
        let compile = |passes: &PassManager| {
            passes.run(&h_t_cx(), &mut PassContext::new(&gate_set, &graph, None))
        };
        let passes = PassManager { verify: true, ..PassManager::default() };
        let circuit = compile(&passes).unwrap();
        assert!(circuit.gate2q_count() >= 1);

        let mut broken = passes.clone();
        broken.program_passes.push(Arc::new(DropLast));
        let err = compile(&broken).unwrap_err();
        assert!(matches!(&err, MicroError::PassChangedCircuit { pass, .. } if pass == "drop-last"));
        broken.verify = false;
        assert!(compile(&broken).is_ok());

        let mut broken = passes.clone();
        broken.circuit_passes.push(Arc::new(NegateRz));
        let err = compile(&broken).unwrap_err();
        assert!(matches!(&err, MicroError::PassChangedCircuit { pass, .. } if pass == "negate-rz"));
    }

    /// Every standard gate the lowering maps, applied to a generic state of
    /// two qubits, compiles and passes the check.
    #[test]
    fn test_every_lowered_gate_is_checked() {
        use cqam_core::circuit_ir::{ApplyGate2q, Gate2q, Param};
        let r = Param::Resolved;
        let gates1 = [
            Gate1q::H,
            Gate1q::X,
            Gate1q::Y,
            Gate1q::Z,
            Gate1q::S,
            Gate1q::Sdg,
            Gate1q::T,
            Gate1q::Tdg,
            Gate1q::Rx(r(0.3)),
            Gate1q::Ry(r(-1.1)),
            Gate1q::Rz(r(2.2)),
            Gate1q::U3(r(0.4), r(1.3), r(-0.8)),
        ];
        let gates2 = [Gate2q::Cx, Gate2q::Cz, Gate2q::Swap];
        let (gate_set, graph) = (NativeGateSet::Superconducting, ConnectivityGraph::linear(2));
        let mut passes = PassManager::new(OptLevel::Minimal);
        passes.verify = true;
        let generic = |mp: &mut MicroProgram| {
            for (w, (t, p, l)) in [(0, (0.7, 0.2, 1.9)), (1, (2.1, -0.6, 0.5))] {
                let gate = Gate1q::U3(r(t), r(p), r(l));
                mp.push(Op::Gate1q(ApplyGate1q { wire: QWire(w), gate }));
            }
            let gate = Gate2q::Cx;
            mp.push(Op::Gate2q(ApplyGate2q { wire_a: QWire(0), wire_b: QWire(1), gate }));
        };
        let programs = gates1
            .into_iter()
            .flat_map(|gate| {
                (0..2).map(move |w| Op::Gate1q(ApplyGate1q { wire: QWire(w), gate: gate.clone() }))
            })
            .chain(gates2.into_iter().flat_map(|gate| {
                [(0, 1), (1, 0)].map(|(a, b)| {
                    Op::Gate2q(ApplyGate2q {
                        wire_a: QWire(a),
                        wire_b: QWire(b),
                        gate: gate.clone(),
                    })
                })
            }));
        for op in programs {
            let mut mp = MicroProgram::new(2);
            generic(&mut mp);
            mp.push(op.clone());
            let result = passes.run(&mp, &mut PassContext::new(&gate_set, &graph, None));
            assert!(result.is_ok(), "{:?}: {:?}", op, result.err());
        }
    }

    #[test]
    fn test_the_check_is_on_in_debug_builds() {
        assert_eq!(PassManager::default().verify, cfg!(debug_assertions));
        assert_eq!(PassManager::new(OptLevel::Minimal).verify, cfg!(debug_assertions));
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
