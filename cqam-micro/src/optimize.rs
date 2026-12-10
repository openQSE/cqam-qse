//! Peephole optimization of native gate circuits.
//!
//! Resets of qubits nothing has touched yet are dropped first. Then one pass
//! over the ops keeps, for each qubit, the surviving ops on it; each
//! incoming gate is compared with the last ops on its qubits, looking back
//! past the ops it commutes with:
//!
//! - X X and CX CX (same control and target) cancel, and SX SX becomes X;
//! - Rz(a) Rz(b) becomes Rz(a + b), and an Rz by a multiple of 2pi vanishes
//!   (up to a global phase, which a whole circuit cannot observe);
//! - an Rz looks back past CX gates it is the control of, an X or SX past CX
//!   gates it is the target of;
//! - a CX looks back past Rz on its control, X and SX on its target, CX
//!   gates with its control and another target, and CX gates with its
//!   target and another control.
//!
//! A merge's result goes through the pass again, so reductions cascade
//! (SX SX SX SX vanishes). Measurements, resets, barriers and Id gates are
//! never looked past. A look-back stops after [`LOOKBACK`] ops, which keeps
//! the pass linear in the circuit's length.
//!
//! Traced ([`optimize_traced`]), each op carries its angle's node: a merge
//! adds the nodes, and the test of an Rz for a multiple of 2pi is a guard.

use cqam_core::native_ir::{ApplyGate1q, ApplyGate2q, Circuit, NativeGate1, NativeGate2, Op};
use std::f64::consts::PI;

use crate::native_map::recalculate_depth;
use crate::trace::{Angle, Trace};

/// Ops a gate looks back past, at most, on each of its qubits.
pub const LOOKBACK: usize = 32;

/// Apply the optimizations to a native circuit in place, and recompute its
/// depth.
pub fn optimize(circuit: &mut Circuit) {
    optimize_traced(circuit, &mut Trace::default());
}

/// [`optimize`], carrying `trace`'s payload (each op's angle node) with the
/// ops, computing merged angles through it, and recording its decisions on
/// traced angles as guards. The ops are those [`optimize`] leaves.
pub fn optimize_traced(circuit: &mut Circuit, trace: &mut Trace) {
    let mut payload = std::mem::take(&mut trace.payload);
    payload.resize(circuit.ops.len(), None);
    pass_drop_initial_resets(circuit, &mut payload);
    let width = circuit
        .ops
        .iter()
        .flat_map(qubits)
        .map(|q| q as usize + 1)
        .max()
        .unwrap_or(0)
        .max(circuit.num_physical_qubits as usize);
    let mut peephole = Peephole {
        out: Vec::with_capacity(circuit.ops.len()),
        nodes: Vec::with_capacity(circuit.ops.len()),
        on: vec![Vec::new(); width],
        trace,
    };
    for (op, node) in std::mem::take(&mut circuit.ops).into_iter().zip(payload) {
        peephole.push(op, node);
    }
    let Peephole { out, nodes, trace, .. } = peephole;
    (circuit.ops, trace.payload) =
        out.into_iter().zip(nodes).filter_map(|(op, node)| Some((op?, node))).unzip();
    recalculate_depth(circuit);
}

/// Pass 0: remove resets of qubits that no operation has touched yet.
///
/// A circuit starts in |0...0>, so a reset before anything else acts on its
/// qubit does nothing. Decompositions emit resets unconditionally (INIT resets
/// its wires), and most land at the start of the circuit. The payload loses
/// the entries of the resets dropped.
fn pass_drop_initial_resets(circuit: &mut Circuit, payload: &mut Vec<Option<u32>>) {
    let mut touched = vec![false; circuit.num_physical_qubits as usize];
    let mark = |q: u32, touched: &mut Vec<bool>| {
        if let Some(t) = touched.get_mut(q as usize) {
            *t = true;
        }
    };
    let kept: Vec<bool> = circuit
        .ops
        .iter()
        .map(|op| match op {
            Op::Reset(r) => touched.get(r.qubit.0 as usize).copied().unwrap_or(true),
            Op::Gate1q(g) => {
                mark(g.qubit.0, &mut touched);
                true
            }
            Op::Gate2q(g) => {
                mark(g.qubit_a.0, &mut touched);
                mark(g.qubit_b.0, &mut touched);
                true
            }
            Op::Measure(m) => {
                mark(m.qubit.0, &mut touched);
                true
            }
            Op::Barrier(_) => true,
        })
        .collect();
    let mut keep = kept.iter();
    circuit.ops.retain(|_| *keep.next().expect("one flag per op"));
    let mut keep = kept.iter();
    payload.retain(|_| *keep.next().expect("one flag per op"));
}

/// The qubits an op acts on.
fn qubits(op: &Op) -> Vec<u32> {
    match op {
        Op::Gate1q(g) => vec![g.qubit.0],
        Op::Gate2q(g) => vec![g.qubit_a.0, g.qubit_b.0],
        Op::Measure(m) => vec![m.qubit.0],
        Op::Reset(r) => vec![r.qubit.0],
        Op::Barrier(b) => b.qubits.iter().map(|q| q.0).collect(),
    }
}

/// Whether an Rz by `angle` is the identity up to a global phase.
fn is_trivial_rz(angle: f64) -> bool {
    let turns = angle.rem_euclid(2.0 * PI);
    turns < 1e-10 || 2.0 * PI - turns < 1e-10
}

/// The optimized circuit so far.
struct Peephole<'t> {
    /// The ops kept, `None` where one was removed after being kept.
    out: Vec<Option<Op>>,
    /// The angle node of each op in `out`.
    nodes: Vec<Option<u32>>,
    /// For each qubit, the indices in `out` of the kept ops on it, in order.
    on: Vec<Vec<usize>>,
    trace: &'t mut Trace,
}

impl Peephole<'_> {
    fn push(&mut self, op: Op, node: Option<u32>) {
        match op {
            Op::Gate1q(g) => self.push_1q(g, node),
            Op::Gate2q(g) => self.push_2q(g),
            other => self.keep(other, node),
        }
    }

    fn keep(&mut self, op: Op, node: Option<u32>) {
        let at = self.out.len();
        for q in qubits(&op) {
            self.on[q as usize].push(at);
        }
        self.out.push(Some(op));
        self.nodes.push(node);
    }

    /// Remove the kept op at `on[q][pos]`, a one-qubit gate on `q`, with
    /// its angle node.
    fn take_1q(&mut self, q: u32, pos: usize) -> (ApplyGate1q, Option<u32>) {
        let at = self.on[q as usize].remove(pos);
        match self.out[at].take() {
            Some(Op::Gate1q(g)) => (g, self.nodes[at]),
            other => unreachable!("a one-qubit partner, found {:?}", other),
        }
    }

    fn push_1q(&mut self, g: ApplyGate1q, node: Option<u32>) {
        let q = g.qubit.0;
        if let NativeGate1::Rz(value) = g.gate
            && self.trace.decide(Angle { value, node }, is_trivial_rz)
        {
            return;
        }
        let Some(pos) = self.partner_1q(q, &g.gate) else {
            return self.keep(Op::Gate1q(g), node);
        };
        let (earlier, earlier_node) = self.take_1q(q, pos);
        let (merged, merged_node) = match (earlier.gate, &g.gate) {
            (NativeGate1::X, NativeGate1::X) => return,
            (NativeGate1::Sx, NativeGate1::Sx) => (NativeGate1::X, None),
            (NativeGate1::Rz(a), NativeGate1::Rz(b)) => {
                let sum = self
                    .trace
                    .add(Angle { value: a, node: earlier_node }, Angle { value: *b, node });
                (NativeGate1::Rz(sum.value), sum.node)
            }
            (earlier, gate) => unreachable!("{:?} and {:?} are not partners", earlier, gate),
        };
        // The merged gate commutes with everything its parts did, so it may
        // stand here, and look back again.
        self.push_1q(ApplyGate1q { qubit: g.qubit, gate: merged }, merged_node);
    }

    /// The position in `on[q]` of an earlier gate `gate` merges with: the
    /// same kind of gate (X, SX or Rz), reached past ops `gate` commutes
    /// with.
    fn partner_1q(&self, q: u32, gate: &NativeGate1) -> Option<usize> {
        let ops = &self.on[q as usize];
        for pos in (0..ops.len()).rev().take(LOOKBACK + 1) {
            match self.out[ops[pos]].as_ref()? {
                Op::Gate1q(h) => {
                    let same = matches!(
                        (&h.gate, gate),
                        (NativeGate1::X, NativeGate1::X)
                            | (NativeGate1::Sx, NativeGate1::Sx)
                            | (NativeGate1::Rz(_), NativeGate1::Rz(_))
                    );
                    return same.then_some(pos);
                }
                Op::Gate2q(cx) => {
                    let control = cx.qubit_a.0 == q;
                    let commutes = match gate {
                        NativeGate1::Rz(_) => control,
                        NativeGate1::X | NativeGate1::Sx => !control,
                        NativeGate1::Id => false,
                    };
                    if !commutes {
                        return None;
                    }
                }
                _ => return None,
            }
        }
        None
    }

    fn push_2q(&mut self, g: ApplyGate2q) {
        let NativeGate2::Cx = g.gate;
        let (a, b) = (g.qubit_a.0, g.qubit_b.0);
        if a != b
            && let Some(pa) = self.partner_cx(a, a, b)
        {
            let at = self.on[a as usize][pa];
            if let Some(pb) = self.reaches(b, a, b, at) {
                self.on[a as usize].remove(pa);
                self.on[b as usize].remove(pb);
                self.out[at] = None;
                return;
            }
        }
        self.keep(Op::Gate2q(g), None);
    }

    /// Whether an op on qubit `q` commutes with CX(a, b), for `q` one of a
    /// and b; a CX(a, b) itself is a partner, not commuting.
    fn commutes_with_cx(&self, op: &Op, q: u32, a: u32, b: u32) -> bool {
        match op {
            Op::Gate1q(g) => match g.gate {
                NativeGate1::Rz(_) => q == a,
                NativeGate1::X | NativeGate1::Sx => q == b,
                NativeGate1::Id => false,
            },
            // The same control and another target, or the same target and
            // another control.
            Op::Gate2q(cx) => {
                let (c, t) = (cx.qubit_a.0, cx.qubit_b.0);
                (c == a && t != b && t != a) || (t == b && c != a && c != b)
            }
            _ => false,
        }
    }

    /// The position in `on[q]` of an earlier CX(a, b), reached past ops on
    /// `q` that commute with it.
    fn partner_cx(&self, q: u32, a: u32, b: u32) -> Option<usize> {
        let ops = &self.on[q as usize];
        for pos in (0..ops.len()).rev().take(LOOKBACK + 1) {
            let op = self.out[ops[pos]].as_ref()?;
            if let Op::Gate2q(cx) = op
                && (cx.qubit_a.0, cx.qubit_b.0) == (a, b)
            {
                return Some(pos);
            }
            if !self.commutes_with_cx(op, q, a, b) {
                return None;
            }
        }
        None
    }

    /// The position in `on[q]` of the op at `at`, if every later op on `q`
    /// commutes with CX(a, b).
    fn reaches(&self, q: u32, a: u32, b: u32, at: usize) -> Option<usize> {
        let ops = &self.on[q as usize];
        for pos in (0..ops.len()).rev().take(LOOKBACK + 1) {
            if ops[pos] == at {
                return Some(pos);
            }
            if ops[pos] < at || !self.commutes_with_cx(self.out[ops[pos]].as_ref()?, q, a, b) {
                return None;
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cqam_core::complex::C64;
    use cqam_core::gate_sim::{apply_1q, apply_2q, qubit_mask};
    use cqam_core::native_ir::{
        ApplyGate1q, ApplyGate2q, Barrier, Circuit, NativeGate1, NativeGate2, Op, PhysicalQubit,
    };

    fn reset_op(qubit: u32) -> Op {
        Op::Reset(cqam_core::native_ir::QubitReset { qubit: PhysicalQubit(qubit) })
    }

    #[test]
    fn test_resets_of_untouched_qubits_are_removed() {
        let mut c = make_circuit(vec![
            reset_op(0),
            reset_op(1),
            x_op(0),
            reset_op(0), // after X: needed
            reset_op(1), // qubit 1 still untouched
            reset_op(2),
            x_op(2),
        ]);
        // Each op's payload entry, its index, follows it.
        let mut payload: Vec<Option<u32>> = (0..7).map(Some).collect();
        pass_drop_initial_resets(&mut c, &mut payload);
        assert_eq!(c.ops.len(), 3);
        assert!(matches!(c.ops[0], Op::Gate1q(_)));
        assert!(matches!(&c.ops[1], Op::Reset(r) if r.qubit.0 == 0));
        assert!(matches!(c.ops[2], Op::Gate1q(_)));
        assert_eq!(payload, [Some(2), Some(3), Some(6)]);
    }

    /// Traced, the peephole leaves the ops it leaves untraced; a merged
    /// angle's node gives, for other slot values, the angle a peephole of
    /// those values merges; and a guard fails where a merge would vanish.
    #[test]
    fn test_traced_merges_and_guards() {
        use crate::trace::Node;
        // Rz(s0) SX Rz(s1) Rz(pi/2) Rz(s2) on qubit 0, CX(0, 1), Rz(s3) on 0:
        // the Rz after SX merge, and Rz(s3) merges with them past the CX.
        let circuit = |s: &[f64]| {
            make_circuit(vec![
                rz_op(0, s[0]),
                sx_op(0),
                rz_op(0, s[1]),
                rz_op(0, PI / 2.0),
                rz_op(0, s[2]),
                cx_op(0, 1),
                rz_op(0, s[3]),
            ])
        };
        let slots = [0.3, 0.2, -0.9, 1.1];
        let mut trace = Trace::default();
        let nodes: Vec<u32> = (0..4).map(|i| trace.tape.push(Node::Slot(i))).collect();
        trace.payload = vec![Some(nodes[0]), None, Some(nodes[1]), None, Some(nodes[2]), None];
        trace.payload.push(Some(nodes[3]));
        let mut traced = circuit(&slots);
        optimize_traced(&mut traced, &mut trace);
        let mut plain = circuit(&slots);
        optimize(&mut plain);
        assert_eq!(format!("{traced:?}"), format!("{plain:?}"));
        assert_eq!(trace.payload.len(), traced.ops.len());
        assert_eq!(traced.ops.len(), 4, "{traced:?}");

        let other = [-2.0, 0.75, 0.125, 3.0];
        let values = trace.tape.eval(&other);
        assert!(trace.guards_hold(&values));
        let mut fresh = circuit(&other);
        optimize(&mut fresh);
        for ((op, node), want) in traced.ops.iter().zip(&trace.payload).zip(&fresh.ops) {
            match (op, node, want) {
                (Op::Gate1q(_), Some(node), Op::Gate1q(w)) => {
                    let NativeGate1::Rz(angle) = w.gate else { panic!("{w:?}") };
                    assert_eq!(values[*node as usize].to_bits(), angle.to_bits());
                }
                _ => assert_eq!(format!("{op:?}"), format!("{want:?}")),
            }
        }
        // s1 + pi/2 + s2 + s3 = 2 pi: the merged Rz vanishes, and a guard says so.
        let vanishing = [0.3, 1.0, PI, PI / 2.0 - 1.0];
        assert!(!trace.guards_hold(&trace.tape.eval(&vanishing)));
    }

    fn make_circuit(ops: Vec<Op>) -> Circuit {
        let mut c = Circuit::new(4);
        c.ops = ops;
        c
    }

    fn rz_op(qubit: u32, angle: f64) -> Op {
        Op::Gate1q(ApplyGate1q { qubit: PhysicalQubit(qubit), gate: NativeGate1::Rz(angle) })
    }

    fn x_op(qubit: u32) -> Op {
        Op::Gate1q(ApplyGate1q { qubit: PhysicalQubit(qubit), gate: NativeGate1::X })
    }

    fn sx_op(qubit: u32) -> Op {
        Op::Gate1q(ApplyGate1q { qubit: PhysicalQubit(qubit), gate: NativeGate1::Sx })
    }

    fn cx_op(ctrl: u32, tgt: u32) -> Op {
        Op::Gate2q(ApplyGate2q {
            qubit_a: PhysicalQubit(ctrl),
            qubit_b: PhysicalQubit(tgt),
            gate: NativeGate2::Cx,
        })
    }

    fn barrier_op(qubits: Vec<u32>) -> Op {
        Op::Barrier(Barrier { qubits: qubits.into_iter().map(PhysicalQubit).collect() })
    }

    #[test]
    fn test_cancel_x_x() {
        let mut c = make_circuit(vec![x_op(0), x_op(0)]);
        optimize(&mut c);
        assert_eq!(c.ops.len(), 0);
    }

    #[test]
    fn test_cancel_cx_cx() {
        let mut c = make_circuit(vec![cx_op(0, 1), cx_op(0, 1)]);
        optimize(&mut c);
        assert_eq!(c.ops.len(), 0);
    }

    #[test]
    fn test_merge_rz_rz() {
        let mut c = make_circuit(vec![rz_op(0, 1.0), rz_op(0, 2.0)]);
        optimize(&mut c);
        assert_eq!(c.ops.len(), 1);
        if let Op::Gate1q(g) = &c.ops[0] {
            if let NativeGate1::Rz(angle) = g.gate {
                assert!((angle - 3.0).abs() < 1e-10);
            } else {
                panic!("Expected Rz gate");
            }
        }
    }

    #[test]
    fn test_merge_rz_to_zero() {
        let mut c = make_circuit(vec![rz_op(0, PI), rz_op(0, -PI)]);
        optimize(&mut c);
        assert_eq!(c.ops.len(), 0, "Rz(pi)+Rz(-pi) should cancel");
    }

    #[test]
    fn test_merge_rz_to_2pi() {
        let mut c = make_circuit(vec![rz_op(0, PI), rz_op(0, PI)]);
        optimize(&mut c);
        assert_eq!(c.ops.len(), 0, "Rz(pi)+Rz(pi) = Rz(2pi) should be removed");
    }

    #[test]
    fn test_sx_sx_to_x() {
        let mut c = make_circuit(vec![sx_op(0), sx_op(0)]);
        optimize(&mut c);
        assert_eq!(c.ops.len(), 1);
        if let Op::Gate1q(g) = &c.ops[0] {
            assert!(matches!(g.gate, NativeGate1::X));
        } else {
            panic!("Expected X gate");
        }
    }

    #[test]
    fn test_commute_rz_through_cx_control() {
        // Rz on qubit 0 (CX control) should commute past CX(0,1)
        let mut c = make_circuit(vec![rz_op(0, 1.0), cx_op(0, 1), rz_op(0, 2.0)]);
        optimize(&mut c);
        // After commutation, Rz(1.0) and Rz(2.0) are adjacent -> merge to Rz(3.0)
        let rz_count = c
            .ops
            .iter()
            .filter(|op| matches!(op, Op::Gate1q(g) if matches!(g.gate, NativeGate1::Rz(_))))
            .count();
        assert!(
            rz_count <= 1,
            "Expected Rz gates to merge after commutation, got {} Rz gates",
            rz_count
        );
    }

    #[test]
    fn test_no_commute_rz_through_cx_target() {
        // Rz on qubit 1 (CX target) should NOT commute
        let mut c = make_circuit(vec![rz_op(1, 1.0), cx_op(0, 1), rz_op(1, 2.0)]);
        let before = c.ops.len();
        optimize(&mut c);
        // Rz gates should remain separate (cannot merge through CX target)
        assert_eq!(c.ops.len(), before, "Rz should not commute through CX target");
    }

    #[test]
    fn test_barrier_blocks_cancellation() {
        let mut c = make_circuit(vec![x_op(0), barrier_op(vec![0]), x_op(0)]);
        optimize(&mut c);
        // X.X should NOT cancel because barrier blocks
        assert!(c.ops.len() >= 3);
    }

    #[test]
    fn test_depth_recalculation() {
        let mut c = make_circuit(vec![rz_op(0, 1.0), sx_op(0), cx_op(0, 1), rz_op(1, 2.0)]);
        optimize(&mut c);
        assert!(c.depth > 0);
    }

    /// The unitary of a circuit of native gates on `n` qubits (qubit q is
    /// bit n-1-q of a basis index), columns first.
    fn native_unitary(ops: &[Op], n: usize) -> Vec<Vec<C64>> {
        (0..1usize << n)
            .map(|col| {
                let mut state = vec![C64::ZERO; 1 << n];
                state[col] = C64::ONE;
                for op in ops {
                    match op {
                        Op::Gate1q(g) => {
                            let q = qubit_mask(n, g.qubit.0 as usize);
                            apply_1q(&mut state, q, &g.gate.matrix());
                        }
                        Op::Gate2q(g) => {
                            let a = qubit_mask(n, g.qubit_a.0 as usize);
                            let b = qubit_mask(n, g.qubit_b.0 as usize);
                            apply_2q(&mut state, a, b, &g.gate.matrix());
                        }
                        _ => {}
                    }
                }
                state
            })
            .collect()
    }

    /// Whether two unitaries are equal up to a global phase.
    fn equal_up_to_phase(a: &[Vec<C64>], b: &[Vec<C64>]) -> bool {
        let (col, row) = (0..a.len())
            .flat_map(|c| (0..a.len()).map(move |r| (c, r)))
            .max_by(|&(c, r), &(d, s)| a[c][r].norm().total_cmp(&a[d][s].norm()))
            .unwrap();
        let phase = b[col][row] * a[col][row].conj().scale(1.0 / a[col][row].norm_sq());
        a.iter().zip(b).all(|(x, y)| x.iter().zip(y).all(|(u, v)| (phase * *u - *v).norm() < 1e-9))
    }

    /// Random circuits of Rz (multiples of pi/4 and other angles), SX, X,
    /// CX and barriers on 3 qubits, dense enough that much cancels, keep
    /// their unitary (up to a global phase) and never grow.
    #[test]
    fn test_optimized_random_circuits_keep_their_unitary() {
        let mut s = 11u64;
        let mut next = |m: u64| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 33) % m
        };
        let mut removed = 0;
        for _ in 0..300 {
            let ops: Vec<Op> = (0..40)
                .map(|_| {
                    let q = next(3) as u32;
                    match next(9) {
                        0 | 1 => rz_op(q, next(8) as f64 * PI / 4.0),
                        2 => rz_op(q, next(1000) as f64 / 300.0),
                        3 => sx_op(q),
                        4 => x_op(q),
                        5 => barrier_op(vec![q]),
                        _ => cx_op(q, (q + 1 + next(2) as u32) % 3),
                    }
                })
                .collect();
            let mut c = make_circuit(ops.clone());
            optimize(&mut c);
            assert!(c.ops.len() <= ops.len());
            removed += ops.len() - c.ops.len();
            assert!(
                equal_up_to_phase(&native_unitary(&ops, 3), &native_unitary(&c.ops, 3)),
                "{:?}\n-> {:?}",
                ops,
                c.ops
            );
        }
        assert!(removed > 300 * 5, "only {removed} ops removed");
    }

    /// Each rule, alone: what is kept and what goes.
    #[test]
    fn test_peephole_rules() {
        let cases: Vec<(Vec<Op>, usize)> = vec![
            // Rz merges back past a CX it controls; not past one it targets.
            (vec![cx_op(0, 1), rz_op(0, 1.0), cx_op(1, 2), rz_op(0, 2.0)], 3),
            (vec![rz_op(1, 1.0), cx_op(0, 1), rz_op(1, 2.0)], 3),
            // X and SX cancel or merge past CX gates they are the target of.
            (vec![x_op(1), cx_op(0, 1), x_op(1)], 1),
            (vec![sx_op(1), cx_op(0, 1), sx_op(1), cx_op(2, 1), x_op(1)], 2),
            (vec![x_op(0), cx_op(0, 1), x_op(0)], 3),
            // SX four times, and Rz by multiples of 2pi, vanish.
            (vec![sx_op(0), sx_op(0), sx_op(0), sx_op(0)], 0),
            (vec![rz_op(0, 0.0), rz_op(1, 4.0 * PI), rz_op(2, -2.0 * PI)], 0),
            // CX cancels past ops that commute with it on both qubits.
            (vec![cx_op(0, 1), rz_op(0, 0.3), x_op(1), cx_op(0, 2), cx_op(2, 1), cx_op(0, 1)], 4),
            (vec![cx_op(0, 1), cx_op(1, 0), cx_op(0, 1)], 3),
            (vec![cx_op(0, 1), x_op(0), cx_op(0, 1)], 3),
            (vec![cx_op(0, 1), rz_op(1, 0.3), cx_op(0, 1)], 3),
            (vec![cx_op(0, 1), cx_op(1, 2), cx_op(0, 1)], 3),
            // A barrier blocks only its own qubits; Id blocks too.
            (vec![x_op(0), barrier_op(vec![1]), x_op(0)], 1),
            (vec![x_op(0), barrier_op(vec![0]), x_op(0)], 3),
            (
                vec![
                    x_op(0),
                    Op::Gate1q(ApplyGate1q { qubit: PhysicalQubit(0), gate: NativeGate1::Id }),
                    x_op(0),
                ],
                3,
            ),
        ];
        for (ops, kept) in cases {
            let mut c = make_circuit(ops.clone());
            optimize(&mut c);
            assert_eq!(c.ops.len(), kept, "{:?}\n-> {:?}", ops, c.ops);
            assert!(equal_up_to_phase(&native_unitary(&ops, 3), &native_unitary(&c.ops, 3)));
        }
    }

    /// A gate looks back past at most LOOKBACK ops on its qubit: an X
    /// cancels another past LOOKBACK CX gates it is the target of, not past
    /// one more. (The SX gates on the control keep the CX gates from
    /// cancelling each other.)
    #[test]
    fn test_lookback_is_bounded() {
        for (between, cancelled) in [(LOOKBACK, true), (LOOKBACK + 1, false)] {
            let mut ops = vec![x_op(1)];
            for _ in 0..between {
                ops.extend([cx_op(0, 1), sx_op(0)]);
            }
            ops.push(x_op(1));
            let mut c = make_circuit(ops);
            optimize(&mut c);
            assert_eq!(c.ops.len(), 2 * between + if cancelled { 0 } else { 2 });
        }
    }

    #[test]
    fn test_preserve_unitary() {
        // Simple circuit: X, Rz, CX -- should not be modified
        let mut c = make_circuit(vec![x_op(0), rz_op(1, 1.5), cx_op(0, 1)]);
        optimize(&mut c);
        assert_eq!(c.ops.len(), 3);
    }
}
