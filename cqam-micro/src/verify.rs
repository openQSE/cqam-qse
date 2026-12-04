//! Checks that a compiler pass kept what the circuit computes.
//!
//! A circuit runs from |0...0>, so a pass is correct for it if its input and
//! its output leave |0...0> in the same state, up to a global phase, with
//! each of the program's qubits on the wire the pass moved it to (routing
//! moves them; other passes leave them in place). Both are simulated, over
//! the wires they act on, when there are at most [`MAX_QUBITS`] of them.
//!
//! Measurements, barriers and global phases are skipped, and a reset of a
//! wire nothing has acted on yet does nothing. A circuit with anything else
//! the check cannot simulate (kernels, preparations other than |0>, a
//! multi-qubit custom unitary, symbolic parameters, a reset after the wire
//! was acted on) is not checked.

use cqam_core::circuit_ir::{self, Gate2q, MicroProgram};
use cqam_core::complex::C64;
use cqam_core::instruction::DistId;
use cqam_core::native_ir::{self, Circuit, NativeGate1, NativeGate2};

use crate::error::MicroError;

/// Circuits acting on more wires than this are not checked.
pub const MAX_QUBITS: usize = 10;

/// How far from 1 the overlap of the two final states may be.
const TOLERANCE: f64 = 1e-8;

/// One step of a circuit, as the check simulates it.
pub(crate) enum Step {
    /// A one-qubit gate, row-major.
    Gate1(u32, [C64; 4]),
    /// A two-qubit gate, row-major over |ab>.
    Gate2(u32, u32, [C64; 16]),
    /// A reset to |0>.
    Reset(u32),
}

/// The steps of a program, or `None` if it has an op the check cannot
/// simulate.
pub(crate) fn program_steps(program: &MicroProgram) -> Option<Vec<Step>> {
    use circuit_ir::Op;
    let mut steps = Vec::with_capacity(program.ops.len());
    for op in &program.ops {
        match op {
            Op::Gate1q(g) => steps.push(Step::Gate1(g.wire.0, g.gate.matrix()?)),
            Op::Gate2q(g) => steps.push(Step::Gate2(g.wire_a.0, g.wire_b.0, g.gate.matrix())),
            Op::CustomUnitary { wires, matrix } if wires.len() == 1 => {
                steps.push(Step::Gate1(wires[0].0, matrix.as_slice().try_into().ok()?));
            }
            Op::Prep(p) if p.dist == DistId::Zero => {
                steps.extend(p.wires.iter().map(|w| Step::Reset(w.0)));
            }
            Op::Reset(r) => steps.push(Step::Reset(r.wire.0)),
            Op::Measure(_) | Op::MeasQubit { .. } | Op::Barrier(_) | Op::GlobalPhase(_) => {}
            Op::Prep(_) | Op::Kernel(_) | Op::CustomUnitary { .. } | Op::PrepProduct(_) => {
                return None;
            }
        }
    }
    Some(steps)
}

/// The steps of a native circuit.
pub(crate) fn circuit_steps(circuit: &Circuit) -> Vec<Step> {
    use native_ir::Op;
    let (o, l) = (C64::ZERO, C64::ONE);
    let (p, m) = (C64(0.5, 0.5), C64(0.5, -0.5));
    circuit
        .ops
        .iter()
        .filter_map(|op| match op {
            Op::Gate1q(g) => Some(Step::Gate1(
                g.qubit.0,
                match g.gate {
                    NativeGate1::X => [o, l, l, o],
                    NativeGate1::Sx => [p, m, m, p],
                    NativeGate1::Rz(t) => [C64::exp_i(-t / 2.0), o, o, C64::exp_i(t / 2.0)],
                    NativeGate1::Id => [l, o, o, l],
                },
            )),
            Op::Gate2q(g) => {
                let NativeGate2::Cx = g.gate;
                Some(Step::Gate2(g.qubit_a.0, g.qubit_b.0, Gate2q::Cx.matrix()))
            }
            Op::Reset(r) => Some(Step::Reset(r.qubit.0)),
            Op::Measure(_) | Op::Barrier(_) => None,
        })
        .collect()
}

/// The wires the steps act on.
fn wires(steps: &[Step]) -> impl Iterator<Item = u32> + '_ {
    steps.iter().flat_map(|step| match *step {
        Step::Gate1(w, _) | Step::Reset(w) => vec![w],
        Step::Gate2(a, b, _) => vec![a, b],
    })
}

/// The state the steps leave |0...0> in, wire `lines[i]` being bit
/// `lines.len() - 1 - i` of a basis index; `None` if a reset acts on a wire
/// after a gate has.
fn simulate(steps: &[Step], lines: &[u32]) -> Option<Vec<C64>> {
    let k = lines.len();
    let bit = |w: u32| 1usize << (k - 1 - lines.iter().position(|&l| l == w).unwrap());
    let mut state = vec![C64::ZERO; 1 << k];
    state[0] = C64::ONE;
    let mut touched = vec![false; k];
    for step in steps {
        match step {
            Step::Gate1(w, u) => {
                let b = bit(*w);
                touched[k - 1 - b.trailing_zeros() as usize] = true;
                for i in (0..state.len()).filter(|i| i & b == 0) {
                    let (x, y) = (state[i], state[i | b]);
                    state[i] = u[0] * x + u[1] * y;
                    state[i | b] = u[2] * x + u[3] * y;
                }
            }
            Step::Gate2(a, c, u) => {
                let (ba, bc) = (bit(*a), bit(*c));
                touched[k - 1 - ba.trailing_zeros() as usize] = true;
                touched[k - 1 - bc.trailing_zeros() as usize] = true;
                for i in (0..state.len()).filter(|i| i & (ba | bc) == 0) {
                    let idx = [i, i | bc, i | ba, i | ba | bc];
                    let v = idx.map(|j| state[j]);
                    for (r, &j) in idx.iter().enumerate() {
                        state[j] = (0..4).fold(C64::ZERO, |acc, col| acc + u[4 * r + col] * v[col]);
                    }
                }
            }
            Step::Reset(w) => {
                if touched[k - 1 - bit(*w).trailing_zeros() as usize] {
                    return None;
                }
            }
        }
    }
    Some(state)
}

/// Check that `after`, the output of the pass `pass`, leaves |0...0> in the
/// state `before` does, up to a global phase, with the qubit of wire `v`
/// moved to wire `moved_to[v]` (to wire `v` without `moved_to`, or past its
/// end).
pub(crate) fn check(
    pass: &str,
    before: &[Step],
    after: &[Step],
    moved_to: Option<&[u32]>,
) -> Result<(), MicroError> {
    let image = |v: u32| moved_to.and_then(|m| m.get(v as usize).copied()).unwrap_or(v);
    let mut before_lines: Vec<u32> = wires(before).collect();
    before_lines.sort_unstable();
    before_lines.dedup();
    let mut after_lines: Vec<u32> =
        wires(after).chain(before_lines.iter().map(|&v| image(v))).collect();
    after_lines.sort_unstable();
    after_lines.dedup();
    if before_lines.len().max(after_lines.len()) > MAX_QUBITS {
        return Ok(());
    }
    let (Some(expected), Some(actual)) =
        (simulate(before, &before_lines), simulate(after, &after_lines))
    else {
        return Ok(());
    };

    // The overlap of `actual` with `expected` moved to the new wires: of
    // modulus 1 exactly when they are equal up to a phase.
    let (kb, ka) = (before_lines.len(), after_lines.len());
    let moves: Vec<(usize, usize)> = before_lines
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let j = after_lines.iter().position(|&w| w == image(v)).unwrap();
            (1 << (kb - 1 - i), 1 << (ka - 1 - j))
        })
        .collect();
    let overlap = expected.iter().enumerate().fold(C64::ZERO, |acc, (x, amp)| {
        let y = moves.iter().filter(|(from, _)| x & from != 0).fold(0, |y, (_, to)| y | to);
        acc + amp.conj() * actual[y]
    });
    let fidelity = overlap.norm();
    if (1.0 - fidelity).abs() > TOLERANCE {
        return Err(MicroError::PassChangedCircuit { pass: pass.to_string(), overlap: fidelity });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use cqam_core::circuit_ir::{ApplyGate1q, ApplyGate2q, Gate1q, Op, Param, QWire};

    fn program(n: u32, ops: Vec<Op>) -> MicroProgram {
        let mut mp = MicroProgram::new(n);
        for op in ops {
            mp.push(op);
        }
        mp
    }

    fn g1(w: u32, gate: Gate1q) -> Op {
        Op::Gate1q(ApplyGate1q { wire: QWire(w), gate })
    }

    fn g2(a: u32, b: u32, gate: Gate2q) -> Op {
        Op::Gate2q(ApplyGate2q { wire_a: QWire(a), wire_b: QWire(b), gate })
    }

    fn steps(ops: Vec<Op>) -> Vec<Step> {
        program_steps(&program(8, ops)).unwrap()
    }

    /// A GHZ state on wires 0, 1, 2.
    fn ghz() -> Vec<Op> {
        vec![g1(0, Gate1q::H), g2(0, 1, Gate2q::Cx), g2(1, 2, Gate2q::Cx), g1(2, Gate1q::T)]
    }

    #[test]
    fn test_equal_up_to_phase_passes() {
        let rz = |t| g1(0, Gate1q::Rz(Param::Resolved(t)));
        let u1 =
            |t| g1(0, Gate1q::U3(Param::Resolved(0.0), Param::Resolved(0.0), Param::Resolved(t)));
        // Rz and U3(0, 0, t) differ by a global phase.
        let (a, b) =
            (steps(vec![g1(0, Gate1q::H), rz(0.7)]), steps(vec![g1(0, Gate1q::H), u1(0.7)]));
        assert!(check("p", &a, &b, None).is_ok());
        assert!(check("p", &steps(ghz()), &steps(ghz()), None).is_ok());
    }

    #[test]
    fn test_a_changed_state_fails() {
        let mut wrong = ghz();
        wrong[3] = g1(2, Gate1q::Tdg);
        let err = check("p", &steps(ghz()), &steps(wrong), None).unwrap_err();
        assert!(matches!(&err, MicroError::PassChangedCircuit { pass, .. } if pass == "p"));
        // A wire left in |1> that the input never touched.
        let mut dirty = ghz();
        dirty.push(g1(5, Gate1q::X));
        assert!(check("p", &steps(ghz()), &steps(dirty), None).is_err());
    }

    /// A Bell pair on wires 0 and 1, and wire 2 in |1>, moved to wires 4, 2
    /// and 0.
    #[test]
    fn test_moved_qubits_are_followed() {
        let bell_one = |a, b, c| vec![g1(a, Gate1q::H), g2(a, b, Gate2q::Cx), g1(c, Gate1q::X)];
        let before = steps(bell_one(0, 1, 2));
        let moved = steps(bell_one(4, 2, 0));
        assert!(check("route", &before, &moved, Some(&[4, 2, 0])).is_ok());
        assert!(check("route", &before, &moved, Some(&[0, 2, 4])).is_err());
        assert!(check("route", &before, &moved, None).is_err());
        // Swapping wires 1 and 3 at the end moves qubit 1 to wire 3.
        let mut swapped = bell_one(0, 1, 2);
        swapped.push(g2(1, 3, Gate2q::Swap));
        assert!(check("route", &before, &steps(swapped.clone()), Some(&[0, 3, 2])).is_ok());
        assert!(check("route", &before, &steps(swapped), None).is_err());
    }

    /// A reset of a fresh wire does nothing; of a used one, it stops the
    /// check; so do kernels and symbolic parameters.
    #[test]
    fn test_what_is_not_checked() {
        use cqam_core::circuit_ir::{Prepare, Reset};
        let reset = |w| Op::Reset(Reset { wire: QWire(w) });
        let mut fresh =
            vec![reset(0), Op::Prep(Prepare { wires: vec![QWire(1)], dist: DistId::Zero })];
        fresh.extend(ghz());
        assert!(check("p", &steps(ghz()), &steps(fresh), None).is_ok());
        // X then a reset is |0>, as is nothing; a reset that did nothing
        // would see |1> against |0>.
        let late = vec![g1(0, Gate1q::X), reset(0)];
        assert!(check("p", &steps(late), &[], None).is_ok());
        let prep = Op::Prep(Prepare { wires: vec![QWire(0)], dist: DistId::Uniform });
        assert!(program_steps(&program(1, vec![prep])).is_none());
        assert!(
            program_steps(&program(
                1,
                vec![g1(0, Gate1q::Rz(Param::Symbolic { name: "t".to_string(), tier: None }))]
            ))
            .is_none()
        );
    }

    /// Native gates simulate as the standard gates they stand for: SX is
    /// sqrt(X), and Rz has det 1.
    #[test]
    fn test_native_gates() {
        use native_ir::{ApplyGate1q as N1, ApplyGate2q as N2, PhysicalQubit as Q};
        let mut c = Circuit::new(2);
        for gate in [NativeGate1::Sx, NativeGate1::Sx, NativeGate1::Rz(0.4), NativeGate1::Id] {
            c.ops.push(native_ir::Op::Gate1q(N1 { qubit: Q(0), gate }));
        }
        c.ops.push(native_ir::Op::Gate2q(N2 {
            qubit_a: Q(0),
            qubit_b: Q(1),
            gate: NativeGate2::Cx,
        }));
        let standard = steps(vec![
            g1(0, Gate1q::X),
            g1(0, Gate1q::Rz(Param::Resolved(0.4))),
            g2(0, 1, Gate2q::Cx),
        ]);
        assert!(check("lower", &standard, &circuit_steps(&c), None).is_ok());
        c.ops.swap(0, 2);
        assert!(check("lower", &standard, &circuit_steps(&c), None).is_ok());
        c.ops.truncate(1);
        assert!(check("lower", &standard, &circuit_steps(&c), None).is_err());
    }

    /// Wider circuits are not checked.
    #[test]
    fn test_wide_circuits_are_not_checked() {
        let wide = |n: u32| (0..n).map(|w| g1(w, Gate1q::H)).collect::<Vec<_>>();
        let (n, m) = (MAX_QUBITS as u32, MAX_QUBITS as u32 + 1);
        assert!(check("p", &steps_n(wide(n)), &steps_n(wide(n - 1)), None).is_err());
        assert!(check("p", &steps_n(wide(m)), &steps_n(wide(m - 1)), None).is_ok());
    }

    fn steps_n(ops: Vec<Op>) -> Vec<Step> {
        program_steps(&program(16, ops)).unwrap()
    }
}
