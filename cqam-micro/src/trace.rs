//! Angles traced through compilation, so that a circuit compiled for one
//! set of angles can be bound to another exactly.
//!
//! A traced compile's input angles are slots: `circuit_ir::Param::Traced`,
//! whose node is a [`Node::Slot`]. Each angle a pass computes from a traced
//! angle is a node of the [`Tape`] that records the f64 operation it took.
//! Computing the tape again for new slot values ([`Tape::eval`]) repeats the
//! same operations, on the same operands, in the same order, so every value
//! is bit for bit the one a compile of the new angles computes. An angle
//! computed from constants alone gets no node: it is the same for any slot
//! values.
//!
//! A decision a pass makes on a traced value is a guard ([`Trace::decide`]):
//! the circuit holds for new values only if each guard decides as it did.
//!
//! The lowering gives each native op the node of its angle (the payload),
//! for the circuit passes to carry with the op.

use cqam_core::circuit_ir::Param;

use crate::error::MicroError;

/// An operation of the tape, on earlier nodes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Node {
    /// The value of slot `i`.
    Slot(u32),
    /// A value computed from constants only.
    Const(f64),
    /// The sum of two nodes, in that order.
    Add(u32, u32),
    /// The first node less the second.
    Sub(u32, u32),
}

/// The operations a traced compile did on its angles, in order.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Tape {
    nodes: Vec<Node>,
}

impl Tape {
    /// Record `node`, returning its index.
    pub fn push(&mut self, node: Node) -> u32 {
        self.nodes.push(node);
        (self.nodes.len() - 1) as u32
    }

    /// The nodes, in order.
    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }

    /// The value of every node for the slot values `slots`: each computed
    /// by the operation it records, as the compile computed it.
    ///
    /// # Panics
    ///
    /// If a slot is out of `slots`' range.
    pub fn eval(&self, slots: &[f64]) -> Vec<f64> {
        let mut values: Vec<f64> = Vec::with_capacity(self.nodes.len());
        for node in &self.nodes {
            let value = match *node {
                Node::Slot(i) => slots[i as usize],
                Node::Const(c) => c,
                Node::Add(a, b) => values[a as usize] + values[b as usize],
                Node::Sub(a, b) => values[a as usize] - values[b as usize],
            };
            values.push(value);
        }
        values
    }
}

/// An angle a pass computes: its value, and its node if it was computed
/// from a traced angle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Angle {
    pub value: f64,
    pub node: Option<u32>,
}

impl Angle {
    /// A constant angle.
    pub fn constant(value: f64) -> Self {
        Self { value, node: None }
    }

    /// The angle `param` holds, traced if it is; `gate` names it in the
    /// error if it is symbolic.
    pub fn of(param: &Param, gate: &str) -> Result<Self, MicroError> {
        match param {
            Param::Traced { value, node } => Ok(Self { value: *value, node: Some(*node) }),
            other => other
                .value()
                .map(Self::constant)
                .ok_or_else(|| MicroError::UnresolvedParam { context: gate.to_string() }),
        }
    }
}

/// A compile's tracing: the tape, each native op's angle node, and the
/// guards.
#[derive(Debug, Clone, Default)]
pub struct Trace {
    pub tape: Tape,
    /// For each op of the native circuit, in order, the node of its angle
    /// (`None`: no angle, or a constant one).
    pub payload: Vec<Option<u32>>,
    /// Each decision taken on a traced value: the node decided on, and
    /// the outcome.
    pub guards: Vec<Guard>,
}

/// A decision taken on a traced value.
#[derive(Debug, Clone, Copy)]
pub struct Guard {
    /// The node decided on.
    pub node: u32,
    /// What decided: the test, applied to the node's value.
    pub test: fn(f64) -> bool,
    /// What it decided.
    pub outcome: bool,
}

impl Trace {
    /// `a + b`, as a pass computes it.
    pub fn add(&mut self, a: Angle, b: Angle) -> Angle {
        let value = a.value + b.value;
        self.record(value, a, b, Node::Add)
    }

    /// `a - b`, as a pass computes it.
    pub fn sub(&mut self, a: Angle, b: Angle) -> Angle {
        let value = a.value - b.value;
        self.record(value, a, b, Node::Sub)
    }

    /// `test(angle.value)`, recorded as a guard if the angle is traced.
    pub fn decide(&mut self, angle: Angle, test: fn(f64) -> bool) -> bool {
        let outcome = test(angle.value);
        if let Some(node) = angle.node {
            self.guards.push(Guard { node, test, outcome });
        }
        outcome
    }

    /// Whether every guard decides on `values` (the tape's, from
    /// [`Tape::eval`]) as it did in the compile.
    pub fn guards_hold(&self, values: &[f64]) -> bool {
        self.guards.iter().all(|g| (g.test)(values[g.node as usize]) == g.outcome)
    }

    fn record(&mut self, value: f64, a: Angle, b: Angle, op: fn(u32, u32) -> Node) -> Angle {
        if a.node.is_none() && b.node.is_none() {
            return Angle::constant(value);
        }
        let (x, y) = (self.node_of(a), self.node_of(b));
        Angle { value, node: Some(self.tape.push(op(x, y))) }
    }

    fn node_of(&mut self, angle: Angle) -> u32 {
        angle.node.unwrap_or_else(|| self.tape.push(Node::Const(angle.value)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tape computes each node as the trace did, constants folded
    /// where no traced angle is involved.
    #[test]
    fn test_the_tape_repeats_the_operations() {
        let mut trace = Trace::default();
        let s0 = Angle { value: 0.1, node: Some(trace.tape.push(Node::Slot(0))) };
        let s1 = Angle { value: 0.2, node: Some(trace.tape.push(Node::Slot(1))) };
        let k = Angle::constant(std::f64::consts::PI);
        let constant = trace.add(k, k);
        assert_eq!(constant.node, None);
        let sum = trace.add(s0, s1);
        let diff = trace.sub(k, sum);
        assert_eq!(diff.value.to_bits(), (std::f64::consts::PI - (0.1 + 0.2)).to_bits());
        let values = trace.tape.eval(&[0.7, -0.3]);
        let want = std::f64::consts::PI - (0.7 + -0.3);
        assert_eq!(values[diff.node.unwrap() as usize].to_bits(), want.to_bits());
        // The slots, the sum, the constant pi and the difference.
        assert_eq!(trace.tape.nodes().len(), 5);
    }

    /// A guard holds while its test decides as it did; constant angles
    /// make none.
    #[test]
    fn test_guards() {
        let mut trace = Trace::default();
        let s0 = Angle { value: 0.0, node: Some(trace.tape.push(Node::Slot(0))) };
        let zero = |v: f64| v == 0.0;
        assert!(trace.decide(s0, zero));
        assert!(trace.decide(Angle::constant(0.0), zero));
        assert_eq!(trace.guards.len(), 1);
        assert!(trace.guards_hold(&trace.tape.eval(&[0.0])));
        assert!(!trace.guards_hold(&trace.tape.eval(&[0.5])));
    }
}
