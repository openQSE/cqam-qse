//! Parametric templates: a circuit compiled for one set of angles, bound
//! to another without compiling again.
//!
//! A loop whose angles change (a variational algorithm, a sweep) compiles
//! one structure again and again, and misses the circuit cache each time.
//! The second time a structure misses, the pipeline compiles it traced
//! ([`crate::trace`]): the angles of its one-qubit gates are slots, the
//! tape records how each native angle is computed from them, and the guards
//! record each decision taken on one. Later programs of that structure bind
//! the template: the tape, computed for their angles, gives every native
//! angle, bit for bit as a compile would; if a guard decides otherwise,
//! the program is compiled.
//!
//! A structure is the program with its one-qubit gates' angles left out
//! (every other parameter, a kernel's or a matrix's, is part of it), with
//! the calibration the passes read: two programs of one structure differ
//! only in those angles. Nothing before the lowering reads them, so they
//! decompose and route the same way.

use std::hash::Hash;

use cqam_core::circuit_ir::{Gate1q, MicroProgram, Op, Param};
use cqam_core::lru::ExactKey;
use cqam_core::native_ir::{self, Circuit, NativeGate1};

use crate::cache::circuit_size;
use crate::trace::{Guard, Node, Trace};

/// A program as a template sees it.
pub(crate) struct Slotted {
    /// The program, each one-qubit gate's angle a slot: `Param::Traced`,
    /// its node the slot's index.
    pub program: MicroProgram,
    /// The slots' values, in the program's order.
    pub values: Vec<f64>,
    /// The program's structure, with the calibration's bits.
    pub key: ExactKey,
}

impl Slotted {
    /// `program` with its angles as slots, and its structure's key.
    pub fn of(program: &MicroProgram, calibration: Option<&[u64]>) -> Self {
        let mut program = program.clone();
        let mut values = Vec::new();
        for param in program.ops.iter_mut().flat_map(angles) {
            if let Param::Resolved(value) = *param {
                *param = Param::Traced { value, node: values.len() as u32 };
                values.push(value);
            }
        }
        let mut shape = program.clone();
        for param in shape.ops.iter_mut().flat_map(angles) {
            if let Param::Traced { value, .. } = param {
                *value = 0.0;
            }
        }
        let key = ExactKey::of(|e| {
            shape.encode(e);
            calibration.hash(e);
        });
        Self { program, values, key }
    }

    /// A trace whose tape starts with the slots, for compiling `program`.
    pub fn trace(&self) -> Trace {
        let mut trace = Trace::default();
        for i in 0..self.values.len() {
            trace.tape.push(Node::Slot(i as u32));
        }
        trace
    }
}

/// The angles of `op`, if it is a one-qubit gate.
fn angles(op: &mut Op) -> Vec<&mut Param> {
    match op {
        Op::Gate1q(g) => match &mut g.gate {
            Gate1q::Rx(p) | Gate1q::Ry(p) | Gate1q::Rz(p) => vec![p],
            Gate1q::U3(theta, phi, lambda) => vec![theta, phi, lambda],
            _ => vec![],
        },
        _ => vec![],
    }
}

/// A circuit compiled traced, with its trace.
pub(crate) struct Template {
    circuit: Circuit,
    trace: Trace,
}

impl Template {
    /// The template of `circuit`, compiled with `trace`, whose payload is
    /// aligned with the circuit's ops.
    pub fn new(circuit: Circuit, trace: Trace) -> Self {
        debug_assert_eq!(trace.payload.len(), circuit.ops.len());
        Self { circuit, trace }
    }

    /// The circuit for the slot values `values`, or `None` if a guard
    /// decides otherwise for them.
    pub fn bind(&self, values: &[f64]) -> Option<Circuit> {
        let computed = self.trace.tape.eval(values);
        if !self.trace.guards_hold(&computed) {
            return None;
        }
        let mut circuit = self.circuit.clone();
        for (op, node) in circuit.ops.iter_mut().zip(&self.trace.payload) {
            let Some(node) = node else { continue };
            match op {
                native_ir::Op::Gate1q(native_ir::ApplyGate1q {
                    gate: NativeGate1::Rz(angle),
                    ..
                }) => *angle = computed[*node as usize],
                other => unreachable!("a traced angle on {other:?}"),
            }
        }
        Some(circuit)
    }

    /// The bytes the template holds, for the cache's byte limit.
    pub fn size(&self) -> usize {
        circuit_size(&self.circuit)
            + size_of_val(self.trace.tape.nodes())
            + self.trace.payload.len() * size_of::<Option<u32>>()
            + self.trace.guards.len() * size_of::<Guard>()
    }
}
