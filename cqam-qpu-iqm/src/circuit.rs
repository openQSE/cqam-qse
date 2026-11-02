use std::f64::consts::{FRAC_PI_2, PI, TAU};

use cqam_core::native_ir::{Circuit, NativeGate1, Op};
use cqam_qpu::traits::ConnectivityGraph;
use serde::Serialize;
use serde_json::{Value, json};

use crate::IqmError;

#[derive(Debug, Clone, Serialize)]
pub(crate) struct IqmInstruction {
    name: &'static str,
    locus: Vec<String>,
    args: Value,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct IqmCircuit {
    name: &'static str,
    instructions: Vec<IqmInstruction>,
}

fn instruction(name: &'static str, locus: Vec<String>, args: Value) -> IqmInstruction {
    IqmInstruction { name, locus, args }
}

/// Lower CQAM's {SX, X, RZ, CX} gates to IQM {PRX, CZ}.
///
/// RZ is tracked as a virtual frame. This is exact for PRX and CZ, and a
/// trailing RZ has no effect on a Z-basis measurement. IQM PRX angles use
/// radians in the current circuit API.
pub(crate) fn convert(
    circuit: &Circuit,
    qubits: &[String],
    graph: &ConnectivityGraph,
) -> Result<IqmCircuit, IqmError> {
    if circuit.num_physical_qubits > qubits.len() as u32 {
        return Err(IqmError::InvalidCircuit(format!(
            "{} qubits requested; device has {}",
            circuit.num_physical_qubits,
            qubits.len()
        )));
    }
    let mut frames = vec![0.0; qubits.len()];
    let mut instructions = Vec::new();
    let mut measurement_index = 0u32;
    let name = |q: u32| -> Result<String, IqmError> {
        if q >= circuit.num_physical_qubits {
            return Err(IqmError::InvalidCircuit(format!(
                "qubit {q} is outside circuit width {}",
                circuit.num_physical_qubits
            )));
        }
        qubits
            .get(q as usize)
            .cloned()
            .ok_or_else(|| IqmError::InvalidCircuit(format!("qubit {q} is unavailable")))
    };
    let prx = |q: u32,
               angle: f64,
               phase: f64,
               frames: &[f64],
               output: &mut Vec<IqmInstruction>|
     -> Result<(), IqmError> {
        let physical = name(q)?;
        output.push(instruction(
            "prx",
            vec![physical],
            json!({"angle": angle, "phase": phase - frames[q as usize]}),
        ));
        Ok(())
    };
    let hadamard =
        |q: u32, frames: &mut Vec<f64>, output: &mut Vec<IqmInstruction>| -> Result<(), IqmError> {
            frames[q as usize] = (frames[q as usize] + PI).rem_euclid(TAU);
            prx(q, FRAC_PI_2, FRAC_PI_2, frames, output)
        };

    for op in &circuit.ops {
        match op {
            Op::Gate1q(g) => {
                let q = g.qubit.0;
                name(q)?;
                match g.gate {
                    NativeGate1::Sx => prx(q, FRAC_PI_2, 0.0, &frames, &mut instructions)?,
                    NativeGate1::X => prx(q, PI, 0.0, &frames, &mut instructions)?,
                    NativeGate1::Rz(theta) if theta.is_finite() => {
                        frames[q as usize] =
                            (frames[q as usize] + theta.rem_euclid(TAU)).rem_euclid(TAU)
                    }
                    NativeGate1::Rz(_) => {
                        return Err(IqmError::InvalidCircuit("non-finite RZ angle".into()));
                    }
                    NativeGate1::Id => {}
                }
            }
            Op::Gate2q(g) => {
                let a = g.qubit_a.0;
                let b = g.qubit_b.0;
                let na = name(a)?;
                let nb = name(b)?;
                if a == b || !graph.are_connected(a, b) {
                    return Err(IqmError::InvalidCircuit(format!(
                        "CZ is not calibrated on {na}, {nb}"
                    )));
                }
                // CX(a,b) = H(b) CZ(a,b) H(b).
                hadamard(b, &mut frames, &mut instructions)?;
                instructions.push(instruction("cz", vec![na, nb], json!({})));
                hadamard(b, &mut frames, &mut instructions)?;
            }
            Op::Measure(m) => {
                let q = m.qubit.0;
                let physical = name(q)?;
                if m.clbit >= 64 {
                    return Err(IqmError::InvalidCircuit(format!(
                        "classical bit {} exceeds 63",
                        m.clbit
                    )));
                }
                instructions.push(instruction(
                    "measure",
                    vec![physical],
                    json!({"key": format!("cqam_m{}_c{}", measurement_index, m.clbit)}),
                ));
                measurement_index = measurement_index
                    .checked_add(1)
                    .ok_or_else(|| IqmError::InvalidCircuit("too many measurements".into()))?;
            }
            Op::Reset(r) => {
                let q = r.qubit.0;
                instructions.push(instruction("reset", vec![name(q)?], json!({})));
                frames[q as usize] = 0.0;
            }
            Op::Barrier(b) => {
                if !b.qubits.is_empty() {
                    let locus = b
                        .qubits
                        .iter()
                        .map(|q| name(q.0))
                        .collect::<Result<Vec<_>, _>>()?;
                    instructions.push(instruction("barrier", locus, json!({})));
                }
            }
        }
    }
    if measurement_index == 0 {
        return Err(IqmError::InvalidCircuit(
            "at least one measurement is required".into(),
        ));
    }
    Ok(IqmCircuit {
        name: "cqam",
        instructions,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use cqam_core::native_ir::{ApplyGate1q, ApplyGate2q, NativeGate2, Observe, PhysicalQubit};

    #[test]
    fn converts_bell_circuit_with_device_names() {
        let mut c = Circuit::new(2);
        c.ops.push(Op::Gate1q(ApplyGate1q {
            qubit: PhysicalQubit(0),
            gate: NativeGate1::Sx,
        }));
        c.ops.push(Op::Gate2q(ApplyGate2q {
            qubit_a: PhysicalQubit(0),
            qubit_b: PhysicalQubit(1),
            gate: NativeGate2::Cx,
        }));
        c.ops.push(Op::Measure(Observe {
            qubit: PhysicalQubit(0),
            clbit: 0,
        }));
        c.ops.push(Op::Measure(Observe {
            qubit: PhysicalQubit(1),
            clbit: 1,
        }));
        let out = convert(
            &c,
            &["QB1".into(), "QB7".into()],
            &ConnectivityGraph::from_edges(2, &[(0, 1)]),
        )
        .unwrap();
        let value = serde_json::to_value(out).unwrap();
        let gates = value["instructions"].as_array().unwrap();
        assert_eq!(gates.iter().filter(|g| g["name"] == "cz").count(), 1);
        assert_eq!(gates[2]["locus"], json!(["QB1", "QB7"]));
        assert_eq!(gates[4]["args"]["key"], "cqam_m0_c0");
    }

    #[test]
    fn rejects_unrouted_cx() {
        let mut c = Circuit::new(2);
        c.ops.push(Op::Gate2q(ApplyGate2q {
            qubit_a: PhysicalQubit(0),
            qubit_b: PhysicalQubit(1),
            gate: NativeGate2::Cx,
        }));
        c.ops.push(Op::Measure(Observe {
            qubit: PhysicalQubit(0),
            clbit: 0,
        }));
        assert!(
            convert(
                &c,
                &["QB1".into(), "QB2".into()],
                &ConnectivityGraph::from_edges(2, &[])
            )
            .is_err()
        );
    }

    #[test]
    fn virtual_rz_changes_following_prx_phase() {
        let mut c = Circuit::new(1);
        c.ops.push(Op::Gate1q(ApplyGate1q {
            qubit: PhysicalQubit(0),
            gate: NativeGate1::Rz(0.7),
        }));
        c.ops.push(Op::Gate1q(ApplyGate1q {
            qubit: PhysicalQubit(0),
            gate: NativeGate1::Sx,
        }));
        c.ops.push(Op::Measure(Observe {
            qubit: PhysicalQubit(0),
            clbit: 0,
        }));
        let out = convert(&c, &["QB4".into()], &ConnectivityGraph::from_edges(1, &[])).unwrap();
        let v = serde_json::to_value(out).unwrap();
        assert_eq!(v["instructions"][0]["args"]["phase"], -0.7);
    }
}
