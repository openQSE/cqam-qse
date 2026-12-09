//! Native gate mapping: translates standard gates to a native gate set,
//! `{SX, X, Rz, CX}` ([`NativeGateSet`]).

use std::f64::consts::PI;

use crate::error::MicroError;
use cqam_core::circuit_ir;
use cqam_core::instruction::DistId;
use cqam_core::native_ir::{
    self, ApplyGate1q as NApplyGate1q, ApplyGate2q as NApplyGate2q, Circuit, NativeGate1,
    NativeGate2, NativeGateSet, PhysicalQubit,
};

/// The number of classical bits `op` reads into: one per wire of a
/// `Measure`, one for a `MeasQubit`, none for anything else.
///
/// [`map_to_native`] numbers classical bits in program order, from 0: each
/// op takes the next `clbits_read(op)` of them. So the bits of an op are
/// `clbits_read` summed over the ops before it, and up.
pub fn clbits_read(op: &circuit_ir::Op) -> u32 {
    match op {
        circuit_ir::Op::Measure(o) => o.wires.len() as u32,
        circuit_ir::Op::MeasQubit { .. } => 1,
        _ => 0,
    }
}

/// Map a decomposed standard-gate MicroProgram to a native gate circuit.
///
/// Wire indices are mapped 1:1 to PhysicalQubit indices (routing has already
/// remapped wires if needed). Classical bits are numbered in program order
/// ([`clbits_read`]).
pub fn map_to_native(
    program: &circuit_ir::MicroProgram,
    gate_set: &NativeGateSet,
) -> Result<Circuit, MicroError> {
    match gate_set {
        NativeGateSet::Superconducting => map_superconducting(program),
    }
}

/// Map to the IBM superconducting gate set: {SX, X, Rz, CX}.
fn map_superconducting(program: &circuit_ir::MicroProgram) -> Result<Circuit, MicroError> {
    let mut circuit = Circuit::new(program.num_wires);
    circuit.qubit_map = (0..program.num_wires).map(PhysicalQubit).collect();

    let mut next_clbit = 0;
    // Wires an op has acted on: a preparation of any other is in |0> already.
    let mut touched = vec![false; program.num_wires as usize];
    for op in &program.ops {
        let base = next_clbit;
        next_clbit += clbits_read(op);
        let acted_on: Vec<u32> = match op {
            circuit_ir::Op::Gate1q(g) => vec![g.wire.0],
            circuit_ir::Op::Gate2q(g) => vec![g.wire_a.0, g.wire_b.0],
            circuit_ir::Op::Measure(o) => o.wires.iter().map(|w| w.0).collect(),
            circuit_ir::Op::MeasQubit { wire } => vec![wire.0],
            _ => vec![],
        };
        let was_touched = |w: u32| touched.get(w as usize).copied().unwrap_or(false);
        match op {
            circuit_ir::Op::Gate1q(g) => {
                let q = PhysicalQubit(g.wire.0);
                let native_ops = map_gate1q_superconducting(q, &g.gate)?;
                circuit.ops.extend(native_ops);
            }
            circuit_ir::Op::Gate2q(g) => {
                let qa = PhysicalQubit(g.wire_a.0);
                let qb = PhysicalQubit(g.wire_b.0);
                let native_ops = map_gate2q_superconducting(qa, qb, &g.gate)?;
                circuit.ops.extend(native_ops);
            }
            circuit_ir::Op::Prep(p) if p.dist == DistId::Zero => {
                // The circuit starts in |0...0>: only a wire something has
                // acted on needs a reset.
                for w in p.wires.iter().filter(|w| was_touched(w.0)) {
                    circuit.ops.push(native_ir::Op::Reset(native_ir::QubitReset {
                        qubit: PhysicalQubit(w.0),
                    }));
                }
            }
            circuit_ir::Op::Prep(p) => {
                return Err(MicroError::UnsupportedGate {
                    gate: format!(
                        "Prep of {:?} should have been decomposed before native mapping",
                        p.dist
                    ),
                });
            }
            circuit_ir::Op::GlobalPhase(_) => {
                // A global phase of the whole circuit is unobservable.
            }
            circuit_ir::Op::Measure(o) => {
                // The register's value has its first wire as the most
                // significant bit, and outcome bit c is classical bit c
                // (cqam_qpu::traits::RawResults::counts), so wire i of k is
                // the op's classical bit k-1-i.
                let k = o.wires.len() as u32;
                for (i, w) in o.wires.iter().enumerate() {
                    circuit.ops.push(native_ir::Op::Measure(native_ir::Observe {
                        qubit: PhysicalQubit(w.0),
                        clbit: base + k - 1 - i as u32,
                    }));
                }
            }
            circuit_ir::Op::Barrier(b) => {
                circuit.ops.push(native_ir::Op::Barrier(native_ir::Barrier {
                    qubits: b.wires.iter().map(|w| PhysicalQubit(w.0)).collect(),
                }));
            }
            circuit_ir::Op::Reset(r) => {
                circuit.ops.push(native_ir::Op::Reset(native_ir::QubitReset {
                    qubit: PhysicalQubit(r.wire.0),
                }));
            }
            circuit_ir::Op::MeasQubit { wire } => {
                circuit.ops.push(native_ir::Op::Measure(native_ir::Observe {
                    qubit: PhysicalQubit(wire.0),
                    clbit: base,
                }));
            }
            circuit_ir::Op::Kernel(_) => {
                return Err(MicroError::UnsupportedGate {
                    gate: "Kernel op should have been decomposed".to_string(),
                });
            }
            circuit_ir::Op::CustomUnitary { .. } => {
                return Err(MicroError::UnsupportedGate { gate: "CustomUnitary".to_string() });
            }
            circuit_ir::Op::PrepProduct(_) => {
                return Err(MicroError::UnsupportedGate {
                    gate: "PrepProduct op should have been decomposed before native mapping"
                        .to_string(),
                });
            }
            circuit_ir::Op::Conditioned(_) => {
                return Err(MicroError::UnsupportedGate {
                    gate: "a gate conditioned on a mid-circuit outcome (a dynamic circuit's; \
                           native mapping has none)"
                        .to_string(),
                });
            }
        }
        for w in acted_on {
            if let Some(t) = touched.get_mut(w as usize) {
                *t = true;
            }
        }
    }

    // Calculate initial depth
    recalculate_depth(&mut circuit);

    Ok(circuit)
}

/// Map a single-qubit gate to superconducting native gates.
fn map_gate1q_superconducting(
    q: PhysicalQubit,
    gate: &circuit_ir::Gate1q,
) -> Result<Vec<native_ir::Op>, MicroError> {
    use circuit_ir::Gate1q;
    match gate {
        Gate1q::H => {
            // H = Rz(pi/2).SX.Rz(pi/2) up to global phase e^{-i*pi/4}.
            // This follows the IBM superconducting decomposition convention.
            // Using Rz(pi) instead would produce the wrong relative phase between
            // |0> and |1> components, breaking multi-gate circuits such as QFT.
            Ok(vec![
                g1(q, NativeGate1::Rz(PI / 2.0)),
                g1(q, NativeGate1::Sx),
                g1(q, NativeGate1::Rz(PI / 2.0)),
            ])
        }
        Gate1q::X => Ok(vec![g1(q, NativeGate1::X)]),
        Gate1q::Y => {
            // Y = Rz(pi).X up to global phase
            Ok(vec![g1(q, NativeGate1::Rz(PI)), g1(q, NativeGate1::X)])
        }
        Gate1q::Z => Ok(vec![g1(q, NativeGate1::Rz(PI))]),
        Gate1q::S => Ok(vec![g1(q, NativeGate1::Rz(PI / 2.0))]),
        Gate1q::Sdg => Ok(vec![g1(q, NativeGate1::Rz(-PI / 2.0))]),
        Gate1q::T => Ok(vec![g1(q, NativeGate1::Rz(PI / 4.0))]),
        Gate1q::Tdg => Ok(vec![g1(q, NativeGate1::Rz(-PI / 4.0))]),
        Gate1q::Rx(p) => {
            let t = p
                .value()
                .ok_or_else(|| MicroError::UnresolvedParam { context: "Rx".to_string() })?;
            // Rx(t) = Rz(-pi/2).SX.Rz(pi-t).SX.Rz(-pi/2)
            Ok(vec![
                g1(q, NativeGate1::Rz(-PI / 2.0)),
                g1(q, NativeGate1::Sx),
                g1(q, NativeGate1::Rz(PI - t)),
                g1(q, NativeGate1::Sx),
                g1(q, NativeGate1::Rz(-PI / 2.0)),
            ])
        }
        Gate1q::Ry(p) => {
            let t = p
                .value()
                .ok_or_else(|| MicroError::UnresolvedParam { context: "Ry".to_string() })?;
            // Ry(t) = U3(t, 0, 0) = SX.Rz(t+pi).SX.Rz(pi), as U3 below.
            Ok(vec![
                g1(q, NativeGate1::Sx),
                g1(q, NativeGate1::Rz(t + PI)),
                g1(q, NativeGate1::Sx),
                g1(q, NativeGate1::Rz(PI)),
            ])
        }
        Gate1q::Rz(p) => {
            let t = p
                .value()
                .ok_or_else(|| MicroError::UnresolvedParam { context: "Rz".to_string() })?;
            Ok(vec![g1(q, NativeGate1::Rz(t))])
        }
        Gate1q::U3(theta, phi, lambda) => {
            let t = theta
                .value()
                .ok_or_else(|| MicroError::UnresolvedParam { context: "U3.theta".to_string() })?;
            let p = phi
                .value()
                .ok_or_else(|| MicroError::UnresolvedParam { context: "U3.phi".to_string() })?;
            let l = lambda
                .value()
                .ok_or_else(|| MicroError::UnresolvedParam { context: "U3.lambda".to_string() })?;
            // U3(t,p,l) = Rz(l).SX.Rz(t+pi).SX.Rz(p+pi)
            Ok(vec![
                g1(q, NativeGate1::Rz(l)),
                g1(q, NativeGate1::Sx),
                g1(q, NativeGate1::Rz(t + PI)),
                g1(q, NativeGate1::Sx),
                g1(q, NativeGate1::Rz(p + PI)),
            ])
        }
        Gate1q::Custom(_) => {
            Err(MicroError::UnsupportedGate { gate: "Custom 1q gate".to_string() })
        }
    }
}

/// Map a two-qubit gate to superconducting native gates.
fn map_gate2q_superconducting(
    qa: PhysicalQubit,
    qb: PhysicalQubit,
    gate: &circuit_ir::Gate2q,
) -> Result<Vec<native_ir::Op>, MicroError> {
    use circuit_ir::Gate2q;
    match gate {
        Gate2q::Cx => Ok(vec![g2(qa, qb, NativeGate2::Cx)]),
        Gate2q::Cz => {
            // CZ = H(b).CX(a,b).H(b), where H = Rz(pi/2).SX.Rz(pi/2) (IBM convention).
            Ok(vec![
                g1(qb, NativeGate1::Rz(PI / 2.0)),
                g1(qb, NativeGate1::Sx),
                g1(qb, NativeGate1::Rz(PI / 2.0)),
                g2(qa, qb, NativeGate2::Cx),
                g1(qb, NativeGate1::Rz(PI / 2.0)),
                g1(qb, NativeGate1::Sx),
                g1(qb, NativeGate1::Rz(PI / 2.0)),
            ])
        }
        Gate2q::Swap => {
            // SWAP = CX(a,b).CX(b,a).CX(a,b)
            Ok(vec![
                g2(qa, qb, NativeGate2::Cx),
                g2(qb, qa, NativeGate2::Cx),
                g2(qa, qb, NativeGate2::Cx),
            ])
        }
        Gate2q::EchoCrossResonance => {
            Err(MicroError::UnsupportedGate { gate: "EchoCrossResonance".to_string() })
        }
        Gate2q::Custom(_) => {
            Err(MicroError::UnsupportedGate { gate: "Custom 2q gate".to_string() })
        }
    }
}

/// Helper: construct a native single-qubit gate op.
fn g1(q: PhysicalQubit, gate: NativeGate1) -> native_ir::Op {
    native_ir::Op::Gate1q(NApplyGate1q { qubit: q, gate })
}

/// Helper: construct a native two-qubit gate op.
fn g2(qa: PhysicalQubit, qb: PhysicalQubit, gate: NativeGate2) -> native_ir::Op {
    native_ir::Op::Gate2q(NApplyGate2q { qubit_a: qa, qubit_b: qb, gate })
}

/// Recalculate circuit depth.
pub(crate) fn recalculate_depth(circuit: &mut Circuit) {
    let n = circuit.num_physical_qubits as usize;
    if n == 0 {
        circuit.depth = 0;
        return;
    }
    let mut qubit_depth = vec![0u32; n];
    for op in &circuit.ops {
        match op {
            native_ir::Op::Gate1q(g) => {
                let idx = g.qubit.0 as usize;
                if idx < n {
                    qubit_depth[idx] += 1;
                }
            }
            native_ir::Op::Gate2q(g) => {
                let ia = g.qubit_a.0 as usize;
                let ib = g.qubit_b.0 as usize;
                if ia < n && ib < n {
                    let d = qubit_depth[ia].max(qubit_depth[ib]) + 1;
                    qubit_depth[ia] = d;
                    qubit_depth[ib] = d;
                }
            }
            _ => {}
        }
    }
    circuit.depth = qubit_depth.iter().copied().max().unwrap_or(0);
}

#[cfg(test)]
mod tests {
    use super::*;
    use cqam_core::circuit_ir::{
        ApplyGate1q, ApplyGate2q, Barrier as CBarrier, Gate1q, Gate2q, MicroProgram, Observe, Op,
        Param, QWire,
    };
    use cqam_core::instruction::ObserveMode;

    fn make_program_with_gate1q(gate: Gate1q) -> MicroProgram {
        let mut mp = MicroProgram::new(1);
        mp.push(Op::Gate1q(ApplyGate1q { wire: QWire(0), gate }));
        mp
    }

    fn make_program_with_gate2q(gate: Gate2q) -> MicroProgram {
        let mut mp = MicroProgram::new(2);
        mp.push(Op::Gate2q(ApplyGate2q { wire_a: QWire(0), wire_b: QWire(1), gate }));
        mp
    }

    #[test]
    fn test_h_to_native() {
        let mp = make_program_with_gate1q(Gate1q::H);
        let circuit = map_to_native(&mp, &NativeGateSet::Superconducting).unwrap();
        assert_eq!(circuit.ops.len(), 3); // Rz, SX, Rz
    }

    #[test]
    fn test_x_to_native() {
        let mp = make_program_with_gate1q(Gate1q::X);
        let circuit = map_to_native(&mp, &NativeGateSet::Superconducting).unwrap();
        assert_eq!(circuit.ops.len(), 1);
    }

    #[test]
    fn test_rz_to_native() {
        let mp = make_program_with_gate1q(Gate1q::Rz(Param::Resolved(1.5)));
        let circuit = map_to_native(&mp, &NativeGateSet::Superconducting).unwrap();
        assert_eq!(circuit.ops.len(), 1);
    }

    #[test]
    fn test_rx_to_native() {
        let mp = make_program_with_gate1q(Gate1q::Rx(Param::Resolved(1.0)));
        let circuit = map_to_native(&mp, &NativeGateSet::Superconducting).unwrap();
        assert_eq!(circuit.ops.len(), 5); // Rz, SX, Rz, SX, Rz
    }

    #[test]
    fn test_ry_to_native() {
        let mp = make_program_with_gate1q(Gate1q::Ry(Param::Resolved(1.0)));
        let circuit = map_to_native(&mp, &NativeGateSet::Superconducting).unwrap();
        assert_eq!(circuit.ops.len(), 4);
    }

    /// Each one-qubit gate lowers to native gates whose product is its
    /// matrix, up to a global phase.
    #[test]
    fn test_one_qubit_lowerings_keep_the_matrix() {
        use cqam_core::complex::C64;
        let mul = |a: [C64; 4], b: [C64; 4]| {
            [
                a[0] * b[0] + a[1] * b[2],
                a[0] * b[1] + a[1] * b[3],
                a[2] * b[0] + a[3] * b[2],
                a[2] * b[1] + a[3] * b[3],
            ]
        };
        let native = |g: &NativeGate1| {
            let (o, l) = (C64::ZERO, C64::ONE);
            match *g {
                NativeGate1::X => [o, l, l, o],
                NativeGate1::Sx => {
                    let (p, m) = (C64(0.5, 0.5), C64(0.5, -0.5));
                    [p, m, m, p]
                }
                NativeGate1::Rz(t) => [C64::exp_i(-t / 2.0), o, o, C64::exp_i(t / 2.0)],
                NativeGate1::Id => [l, o, o, l],
            }
        };
        let r = Param::Resolved;
        for t in [0.0, 0.3, -1.1, 2.0, PI] {
            for gate in [
                Gate1q::H,
                Gate1q::X,
                Gate1q::Y,
                Gate1q::Z,
                Gate1q::S,
                Gate1q::Sdg,
                Gate1q::T,
                Gate1q::Tdg,
                Gate1q::Rx(r(t)),
                Gate1q::Ry(r(t)),
                Gate1q::Rz(r(t)),
                Gate1q::U3(r(t), r(0.4 - t), r(1.7 * t)),
            ] {
                let ops = map_gate1q_superconducting(PhysicalQubit(0), &gate).unwrap();
                let product =
                    ops.iter().fold([C64::ONE, C64::ZERO, C64::ZERO, C64::ONE], |m, op| {
                        let native_ir::Op::Gate1q(g) = op else { unreachable!() };
                        mul(native(&g.gate), m)
                    });
                let expected = gate.matrix().unwrap();
                let k = (0..4)
                    .max_by(|&i, &j| expected[i].norm().total_cmp(&expected[j].norm()))
                    .unwrap();
                let phase = product[k] * expected[k].conj().scale(1.0 / expected[k].norm_sq());
                for i in 0..4 {
                    assert!(
                        (phase * expected[i] - product[i]).norm() < 1e-12,
                        "{:?}: {:?} is not {:?}",
                        gate,
                        product,
                        expected
                    );
                }
            }
        }
    }

    /// A register's first wire is its value's most significant bit, so it
    /// is read into the highest classical bit.
    #[test]
    fn test_measured_wires_are_read_most_significant_first() {
        let mut mp = MicroProgram::new(3);
        mp.push(Op::Measure(Observe {
            wires: vec![QWire(2), QWire(0), QWire(1)],
            mode: ObserveMode::Dist,
            ctx0: 0,
            ctx1: 0,
        }));
        let circuit = map_to_native(&mp, &NativeGateSet::Superconducting).unwrap();
        let read: Vec<(u32, u32)> = circuit
            .ops
            .iter()
            .map(|op| match op {
                native_ir::Op::Measure(m) => (m.qubit.0, m.clbit),
                other => panic!("{other:?}"),
            })
            .collect();
        assert_eq!(read, [(2, 2), (0, 1), (1, 0)]);
    }

    /// Classical bits are numbered in program order, whatever wires are
    /// read.
    #[test]
    fn test_classical_bits_are_numbered_in_program_order() {
        let mut mp = MicroProgram::new(4);
        mp.push(Op::MeasQubit { wire: QWire(3) });
        mp.push(Op::Measure(Observe {
            wires: vec![QWire(0), QWire(1)],
            mode: ObserveMode::Dist,
            ctx0: 0,
            ctx1: 0,
        }));
        mp.push(Op::MeasQubit { wire: QWire(0) });
        let circuit = map_to_native(&mp, &NativeGateSet::Superconducting).unwrap();
        let read: Vec<(u32, u32)> = circuit
            .ops
            .iter()
            .map(|op| match op {
                native_ir::Op::Measure(m) => (m.qubit.0, m.clbit),
                other => panic!("{other:?}"),
            })
            .collect();
        assert_eq!(read, [(3, 0), (0, 2), (1, 1), (0, 3)]);
        assert_eq!(mp.ops.iter().map(clbits_read).collect::<Vec<_>>(), [1, 2, 1]);
    }

    /// A preparation resets the wires something acted on, and only those;
    /// a distribution other than |0> must have been decomposed.
    #[test]
    fn test_prep_resets_wires_already_acted_on() {
        use cqam_core::circuit_ir::Prepare;
        use cqam_core::instruction::DistId;
        let mut mp = MicroProgram::new(3);
        mp.push(Op::Gate1q(ApplyGate1q { wire: QWire(0), gate: Gate1q::X }));
        mp.push(Op::MeasQubit { wire: QWire(2) });
        mp.push(Op::Prep(Prepare {
            wires: vec![QWire(0), QWire(1), QWire(2)],
            dist: DistId::Zero,
        }));
        let circuit = map_to_native(&mp, &NativeGateSet::Superconducting).unwrap();
        let resets: Vec<u32> = circuit
            .ops
            .iter()
            .filter_map(|op| match op {
                native_ir::Op::Reset(r) => Some(r.qubit.0),
                _ => None,
            })
            .collect();
        assert_eq!(resets, [0, 2]);

        let mut fresh = MicroProgram::new(1);
        fresh.push(Op::Prep(Prepare { wires: vec![QWire(0)], dist: DistId::Zero }));
        assert!(map_to_native(&fresh, &NativeGateSet::Superconducting).unwrap().ops.is_empty());
        fresh.ops[0] = Op::Prep(Prepare { wires: vec![QWire(0)], dist: DistId::Bell });
        assert!(map_to_native(&fresh, &NativeGateSet::Superconducting).is_err());
    }

    /// X, then a preparation of |0>, reads 0 on the mock QPU; the
    /// preparation used to be dropped, and it read 1.
    #[test]
    fn test_a_prep_after_a_gate_reads_zero() {
        use cqam_core::circuit_ir::Prepare;
        use cqam_core::instruction::DistId;
        use cqam_qpu::mock::{MockCalibrationData, MockQpuBackend};
        use cqam_qpu::traits::{ConnectivityGraph, ConvergenceCriterion, QpuBackend};
        let mut mp = MicroProgram::new(1);
        mp.push(Op::Gate1q(ApplyGate1q { wire: QWire(0), gate: Gate1q::X }));
        mp.push(Op::Prep(Prepare { wires: vec![QWire(0)], dist: DistId::Zero }));
        mp.push(Op::Measure(Observe {
            wires: vec![QWire(0)],
            mode: ObserveMode::Dist,
            ctx0: 0,
            ctx1: 0,
        }));
        let mut pipeline = crate::pipeline::CompilationPipeline::new(
            NativeGateSet::Superconducting,
            ConnectivityGraph::all_to_all(1),
            4,
        );
        let circuit = pipeline.synthesize(&mp, None).unwrap();
        let mut qpu = MockQpuBackend::with_config(
            ConnectivityGraph::all_to_all(1),
            NativeGateSet::Superconducting,
            1,
            MockCalibrationData::default(),
            Some(7),
        );
        let raw = qpu.submit(&circuit, &ConvergenceCriterion::default(), 200).unwrap();
        assert_eq!(raw.counts.keys().copied().collect::<Vec<_>>(), [0]);
    }

    #[test]
    fn test_cx_to_native() {
        let mp = make_program_with_gate2q(Gate2q::Cx);
        let circuit = map_to_native(&mp, &NativeGateSet::Superconducting).unwrap();
        assert_eq!(circuit.gate2q_count(), 1);
    }

    #[test]
    fn test_cz_to_native() {
        let mp = make_program_with_gate2q(Gate2q::Cz);
        let circuit = map_to_native(&mp, &NativeGateSet::Superconducting).unwrap();
        // H(b) + CX + H(b) = 3 + 1 + 3 = 7 ops
        assert_eq!(circuit.ops.len(), 7);
    }

    #[test]
    fn test_swap_to_native() {
        let mp = make_program_with_gate2q(Gate2q::Swap);
        let circuit = map_to_native(&mp, &NativeGateSet::Superconducting).unwrap();
        assert_eq!(circuit.gate2q_count(), 3);
    }

    #[test]
    fn test_s_to_native() {
        let mp = make_program_with_gate1q(Gate1q::S);
        let circuit = map_to_native(&mp, &NativeGateSet::Superconducting).unwrap();
        assert_eq!(circuit.ops.len(), 1);
    }

    #[test]
    fn test_t_to_native() {
        let mp = make_program_with_gate1q(Gate1q::T);
        let circuit = map_to_native(&mp, &NativeGateSet::Superconducting).unwrap();
        assert_eq!(circuit.ops.len(), 1);
    }

    #[test]
    fn test_u3_to_native() {
        let mp = make_program_with_gate1q(Gate1q::U3(
            Param::Resolved(1.0),
            Param::Resolved(2.0),
            Param::Resolved(3.0),
        ));
        let circuit = map_to_native(&mp, &NativeGateSet::Superconducting).unwrap();
        assert_eq!(circuit.ops.len(), 5); // Rz, SX, Rz, SX, Rz
    }

    #[test]
    fn test_custom_gate_error() {
        let mp = make_program_with_gate1q(Gate1q::Custom(Box::new([
            cqam_core::complex::C64::ONE,
            cqam_core::complex::C64::ZERO,
            cqam_core::complex::C64::ZERO,
            cqam_core::complex::C64::ONE,
        ])));
        assert!(map_to_native(&mp, &NativeGateSet::Superconducting).is_err());
    }

    #[test]
    fn test_measure_mapping() {
        let mut mp = MicroProgram::new(2);
        mp.push(Op::Measure(Observe {
            wires: vec![QWire(0), QWire(1)],
            mode: ObserveMode::Dist,
            ctx0: 0,
            ctx1: 0,
        }));
        let circuit = map_to_native(&mp, &NativeGateSet::Superconducting).unwrap();
        let meas_count =
            circuit.ops.iter().filter(|op| matches!(op, native_ir::Op::Measure(_))).count();
        assert_eq!(meas_count, 2);
    }

    #[test]
    fn test_barrier_mapping() {
        let mut mp = MicroProgram::new(2);
        mp.push(Op::Barrier(CBarrier { wires: vec![QWire(0), QWire(1)] }));
        let circuit = map_to_native(&mp, &NativeGateSet::Superconducting).unwrap();
        let barrier_count =
            circuit.ops.iter().filter(|op| matches!(op, native_ir::Op::Barrier(_))).count();
        assert_eq!(barrier_count, 1);
    }
}
