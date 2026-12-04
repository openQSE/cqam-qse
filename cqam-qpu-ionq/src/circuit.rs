//! IonQ native JSON circuit serializer.
//!
//! Converts a `native_ir::Circuit` to the IonQ QIS JSON circuit format used
//! by the v0.4 REST API. The IonQ "qis" gateset maps directly from the
//! `{SX, X, Rz, CX}` superconducting native gate set emitted by `cqam-micro`.
//!
//! Gate mapping:
//! - `NativeGate1::Sx`   → `{"gate": "v", "target": q}` (V gate ≡ √X)
//! - `NativeGate1::X`    → `{"gate": "x", "target": q}`
//! - `NativeGate1::Rz(θ)` → `{"gate": "rz", "target": q, "rotation": θ}`
//! - `NativeGate1::Id`   → omitted (identity has no observable effect)
//! - `NativeGate2::Cx`   → `{"gate": "cnot", "control": a, "target": b}`
//! - `Op::Measure` at the end of its qubit, and `Op::Barrier` → omitted (IonQ
//!   measures all qubits implicitly at the end of the circuit, and keys its
//!   histogram by qubit: qubit q is bit q; [`counts_by_clbit`] rekeys it by
//!   the circuit's classical bits)
//! - `Op::Reset` of a qubit nothing has acted on yet → omitted (it is in |0>)
//! - any other `Op::Reset`, or a `Op::Measure` followed by an operation on
//!   its qubit → `IonQError::ConversionError`: the QIS gateset has no
//!   mid-circuit reset or measurement, and dropping one changes the result

use std::collections::BTreeMap;

use serde_json::{Value, json};

use cqam_core::native_ir::{Circuit, NativeGate1, NativeGate2, Op};

use crate::error::IonQError;

/// Serialize a `native_ir::Circuit` to an IonQ v0.4 JSON circuit input object.
///
/// Returns the full `input` object ready for embedding in a job submission:
/// ```json
/// {
///   "gateset": "qis",
///   "qubits": 2,
///   "circuit": [
///     {"gate": "v", "target": 0},
///     {"gate": "cnot", "control": 0, "target": 1}
///   ]
/// }
/// ```
///
/// # Errors
///
/// Returns `IonQError::ConversionError` if an operation cannot be represented
/// in the IonQ QIS gateset (should not occur with the standard Superconducting
/// gate set, but is caught defensively).
pub fn circuit_to_ionq_json(circuit: &Circuit) -> Result<Value, IonQError> {
    let mut gates: Vec<Value> = Vec::with_capacity(circuit.ops.len());
    // Qubits an operation has acted on so far.
    let mut touched = vec![false; circuit.num_physical_qubits as usize];
    let touch = |q: u32, touched: &mut Vec<bool>| {
        if let Some(t) = touched.get_mut(q as usize) {
            *t = true;
        }
    };

    for (i, op) in circuit.ops.iter().enumerate() {
        match op {
            Op::Gate1q(g) => touch(g.qubit.0, &mut touched),
            Op::Gate2q(g) => {
                touch(g.qubit_a.0, &mut touched);
                touch(g.qubit_b.0, &mut touched);
            }
            _ => {}
        }
        match op {
            Op::Gate1q(g) => {
                let q = g.qubit.0;
                match &g.gate {
                    NativeGate1::Sx => {
                        gates.push(json!({"gate": "v", "target": q}));
                    }
                    NativeGate1::X => {
                        gates.push(json!({"gate": "x", "target": q}));
                    }
                    NativeGate1::Rz(theta) => {
                        if !theta.is_finite() {
                            return Err(IonQError::ConversionError {
                                detail: format!(
                                    "Rz rotation angle must be finite (got {theta}); \
                                     NaN and Infinity serialize as JSON null and are rejected by the IonQ API"
                                ),
                            });
                        }
                        gates.push(json!({"gate": "rz", "target": q, "rotation": theta}));
                    }
                    // Identity gates are no-ops; omit them from the circuit body.
                    NativeGate1::Id => {}
                }
            }
            Op::Gate2q(g) => {
                let a = g.qubit_a.0;
                let b = g.qubit_b.0;
                match g.gate {
                    NativeGate2::Cx => {
                        gates.push(json!({"gate": "cnot", "control": a, "target": b}));
                    }
                }
            }
            // IonQ measures all qubits implicitly at circuit end: a final
            // measurement needs no instruction, a mid-circuit one cannot be
            // expressed.
            Op::Measure(m) => {
                let q = m.qubit.0;
                let later = circuit.ops[i + 1..].iter().any(|later| match later {
                    Op::Gate1q(g) => g.qubit.0 == q,
                    Op::Gate2q(g) => g.qubit_a.0 == q || g.qubit_b.0 == q,
                    Op::Reset(r) => r.qubit.0 == q,
                    Op::Measure(_) | Op::Barrier(_) => false,
                });
                if later {
                    return Err(IonQError::ConversionError {
                        detail: format!(
                            "qubit {q} is measured mid-circuit; the IonQ QIS gateset only measures at the end"
                        ),
                    });
                }
            }
            // A qubit nothing has acted on is already |0>; any other reset
            // cannot be expressed.
            Op::Reset(r) => {
                if touched.get(r.qubit.0 as usize).copied().unwrap_or(false) {
                    return Err(IonQError::ConversionError {
                        detail: format!(
                            "qubit {} is reset mid-circuit; the IonQ QIS gateset has no reset",
                            r.qubit.0
                        ),
                    });
                }
            }
            Op::Barrier(_) => {}
        }
    }

    let input = json!({
        "gateset": "qis",
        "qubits": circuit.num_physical_qubits,
        "circuit": gates,
    });

    Ok(input)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// Rekey counts that IonQ keyed by qubit (qubit q is bit q) by the
/// circuit's classical bits (classical bit c is bit c,
/// `cqam_qpu::traits::RawResults::counts`): each `Measure` op reads its
/// qubit's bit into its classical bit, and qubits no `Measure` op reads are
/// dropped, their counts summed. Without `Measure` ops qubit q is
/// classical bit q already, and the counts are returned unchanged.
pub fn counts_by_clbit(circuit: &Circuit, counts: BTreeMap<u64, u32>) -> BTreeMap<u64, u32> {
    let reads: Vec<(u32, u32)> = circuit
        .ops
        .iter()
        .filter_map(|op| match op {
            Op::Measure(m) => Some((m.qubit.0, m.clbit)),
            _ => None,
        })
        .collect();
    if reads.is_empty() {
        return counts;
    }
    let mut out = BTreeMap::new();
    for (key, count) in counts {
        let outcome = reads.iter().fold(0u64, |outcome, &(q, c)| {
            let bit = key.checked_shr(q).unwrap_or(0) & 1;
            (outcome & !(1u64 << c)) | (bit << c)
        });
        *out.entry(outcome).or_insert(0) += count;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use cqam_core::native_ir::{
        ApplyGate1q, ApplyGate2q, Barrier, NativeGate1, NativeGate2, Observe, PhysicalQubit,
        QubitReset,
    };

    #[test]
    fn test_counts_by_clbit() {
        let read = |q, c| Op::Measure(Observe { qubit: PhysicalQubit(q), clbit: c });
        let mut circuit = Circuit::new(3);
        // Qubit 0 into classical bit 1, qubit 1 into bit 0; qubit 2 unread.
        circuit.ops = vec![read(0, 1), read(1, 0)];
        let counts = BTreeMap::from([(0b001, 3), (0b101, 4), (0b010, 5), (0b111, 6)]);
        assert_eq!(
            counts_by_clbit(&circuit, counts.clone()),
            BTreeMap::from([(0b10, 7), (0b01, 5), (0b11, 6)])
        );
        // Two reads of one classical bit: the last one counts.
        circuit.ops = vec![read(0, 0), read(1, 0)];
        assert_eq!(
            counts_by_clbit(&circuit, BTreeMap::from([(0b01, 2), (0b10, 3)])),
            BTreeMap::from([(0, 2), (1, 3)])
        );
        // Without Measure ops qubit q is classical bit q already.
        circuit.ops.clear();
        assert_eq!(counts_by_clbit(&circuit, counts.clone()), counts);
    }

    fn gate1(qubit: u32, gate: NativeGate1) -> Op {
        Op::Gate1q(ApplyGate1q { qubit: PhysicalQubit(qubit), gate })
    }

    fn gate2(a: u32, b: u32) -> Op {
        Op::Gate2q(ApplyGate2q {
            qubit_a: PhysicalQubit(a),
            qubit_b: PhysicalQubit(b),
            gate: NativeGate2::Cx,
        })
    }

    fn measure(qubit: u32, clbit: u32) -> Op {
        Op::Measure(Observe { qubit: PhysicalQubit(qubit), clbit })
    }

    #[test]
    fn test_empty_circuit_structure() {
        let c = Circuit::new(3);
        let v = circuit_to_ionq_json(&c).unwrap();
        assert_eq!(v["gateset"], "qis");
        assert_eq!(v["qubits"], 3);
        assert_eq!(v["circuit"].as_array().unwrap().len(), 0);
    }

    #[test]
    fn test_bell_circuit() {
        let mut c = Circuit::new(2);
        c.ops.push(gate1(0, NativeGate1::Sx));
        c.ops.push(gate2(0, 1));
        c.ops.push(measure(0, 0));
        c.ops.push(measure(1, 1));

        let v = circuit_to_ionq_json(&c).unwrap();
        let gates = v["circuit"].as_array().unwrap();

        // Only two gates — measure ops are omitted.
        assert_eq!(gates.len(), 2);
        assert_eq!(gates[0]["gate"], "v");
        assert_eq!(gates[0]["target"], 0);
        assert_eq!(gates[1]["gate"], "cnot");
        assert_eq!(gates[1]["control"], 0);
        assert_eq!(gates[1]["target"], 1);
    }

    #[test]
    fn test_x_gate() {
        let mut c = Circuit::new(1);
        c.ops.push(gate1(0, NativeGate1::X));
        let v = circuit_to_ionq_json(&c).unwrap();
        let gates = v["circuit"].as_array().unwrap();
        assert_eq!(gates.len(), 1);
        assert_eq!(gates[0]["gate"], "x");
        assert_eq!(gates[0]["target"], 0);
    }

    #[test]
    fn test_rz_gate_includes_rotation() {
        let angle = std::f64::consts::FRAC_PI_4;
        let mut c = Circuit::new(1);
        c.ops.push(gate1(0, NativeGate1::Rz(angle)));
        let v = circuit_to_ionq_json(&c).unwrap();
        let gates = v["circuit"].as_array().unwrap();
        assert_eq!(gates.len(), 1);
        assert_eq!(gates[0]["gate"], "rz");
        assert_eq!(gates[0]["target"], 0);
        let rotation = gates[0]["rotation"].as_f64().unwrap();
        assert!((rotation - angle).abs() < 1e-12);
    }

    #[test]
    fn test_identity_gate_omitted() {
        let mut c = Circuit::new(1);
        c.ops.push(gate1(0, NativeGate1::Id));
        c.ops.push(gate1(0, NativeGate1::X));
        let v = circuit_to_ionq_json(&c).unwrap();
        let gates = v["circuit"].as_array().unwrap();
        // Id is skipped, only X remains.
        assert_eq!(gates.len(), 1);
        assert_eq!(gates[0]["gate"], "x");
    }

    #[test]
    fn test_measure_omitted() {
        let mut c = Circuit::new(1);
        c.ops.push(measure(0, 0));
        let v = circuit_to_ionq_json(&c).unwrap();
        assert_eq!(v["circuit"].as_array().unwrap().len(), 0);
    }

    #[test]
    fn test_reset_of_untouched_qubit_omitted() {
        let mut c = Circuit::new(1);
        c.ops.push(Op::Reset(QubitReset { qubit: PhysicalQubit(0) }));
        let v = circuit_to_ionq_json(&c).unwrap();
        assert_eq!(v["circuit"].as_array().unwrap().len(), 0);
    }

    #[test]
    fn test_mid_circuit_reset_is_an_error() {
        // Dropping it would leave the qubit in |1>.
        let mut c = Circuit::new(1);
        c.ops.push(gate1(0, NativeGate1::X));
        c.ops.push(Op::Reset(QubitReset { qubit: PhysicalQubit(0) }));
        assert!(matches!(circuit_to_ionq_json(&c), Err(IonQError::ConversionError { .. })));
    }

    #[test]
    fn test_mid_circuit_measurement_is_an_error() {
        let mut c = Circuit::new(2);
        c.ops.push(measure(0, 0));
        c.ops.push(gate2(0, 1));
        assert!(matches!(circuit_to_ionq_json(&c), Err(IonQError::ConversionError { .. })));
        // Measuring one qubit does not end the others.
        let mut c = Circuit::new(2);
        c.ops.push(measure(0, 0));
        c.ops.push(gate1(1, NativeGate1::X));
        c.ops.push(measure(1, 1));
        assert!(circuit_to_ionq_json(&c).is_ok());
    }

    #[test]
    fn test_barrier_omitted() {
        let mut c = Circuit::new(2);
        c.ops.push(Op::Barrier(Barrier { qubits: vec![PhysicalQubit(0), PhysicalQubit(1)] }));
        let v = circuit_to_ionq_json(&c).unwrap();
        assert_eq!(v["circuit"].as_array().unwrap().len(), 0);
    }

    #[test]
    fn test_qubit_count_from_circuit() {
        let c = Circuit::new(7);
        let v = circuit_to_ionq_json(&c).unwrap();
        assert_eq!(v["qubits"], 7);
    }

    #[test]
    fn test_multi_gate_ordering_preserved() {
        let mut c = Circuit::new(3);
        c.ops.push(gate1(0, NativeGate1::X));
        c.ops.push(gate1(1, NativeGate1::Sx));
        c.ops.push(gate2(0, 2));
        c.ops.push(gate1(2, NativeGate1::Rz(1.0)));

        let v = circuit_to_ionq_json(&c).unwrap();
        let gates = v["circuit"].as_array().unwrap();
        assert_eq!(gates.len(), 4);
        assert_eq!(gates[0]["gate"], "x");
        assert_eq!(gates[1]["gate"], "v");
        assert_eq!(gates[2]["gate"], "cnot");
        assert_eq!(gates[3]["gate"], "rz");
    }

    #[test]
    fn test_cnot_control_and_target_fields() {
        let mut c = Circuit::new(4);
        c.ops.push(gate2(2, 3));
        let v = circuit_to_ionq_json(&c).unwrap();
        let gates = v["circuit"].as_array().unwrap();
        assert_eq!(gates[0]["control"], 2);
        assert_eq!(gates[0]["target"], 3);
    }

    #[test]
    fn test_rz_zero_rotation() {
        let mut c = Circuit::new(1);
        c.ops.push(gate1(0, NativeGate1::Rz(0.0)));
        let v = circuit_to_ionq_json(&c).unwrap();
        let gates = v["circuit"].as_array().unwrap();
        assert_eq!(gates.len(), 1);
        let rot = gates[0]["rotation"].as_f64().unwrap();
        assert!((rot - 0.0).abs() < 1e-15);
    }

    #[test]
    fn test_rz_negative_rotation() {
        // Negative angles must serialize faithfully — IonQ accepts them.
        let angle = -std::f64::consts::FRAC_PI_4;
        let mut c = Circuit::new(1);
        c.ops.push(gate1(0, NativeGate1::Rz(angle)));
        let v = circuit_to_ionq_json(&c).unwrap();
        let gates = v["circuit"].as_array().unwrap();
        assert_eq!(gates.len(), 1);
        assert_eq!(gates[0]["gate"], "rz");
        let rot = gates[0]["rotation"].as_f64().unwrap();
        assert!((rot - angle).abs() < 1e-12, "negative Rz angle must round-trip: {rot}");
    }

    #[test]
    fn test_high_qubit_indices_preserved() {
        // Verify that qubit index 28 (max for simulator) is preserved exactly.
        let mut c = Circuit::new(29);
        c.ops.push(gate1(28, NativeGate1::X));
        c.ops.push(gate2(0, 28));
        let v = circuit_to_ionq_json(&c).unwrap();
        let gates = v["circuit"].as_array().unwrap();
        assert_eq!(gates[0]["target"], 28);
        assert_eq!(gates[1]["control"], 0);
        assert_eq!(gates[1]["target"], 28);
    }

    #[test]
    fn test_output_is_valid_json_string() {
        // The returned Value must be serializable to a JSON string without error.
        let mut c = Circuit::new(2);
        c.ops.push(gate1(0, NativeGate1::Sx));
        c.ops.push(gate2(0, 1));
        let v = circuit_to_ionq_json(&c).unwrap();
        let s = serde_json::to_string(&v).unwrap();
        assert!(s.contains("\"gateset\""));
        assert!(s.contains("\"qis\""));
        assert!(s.contains("\"circuit\""));
    }

    #[test]
    fn test_rz_nan_angle_returns_conversion_error() {
        // f64::NAN serializes as JSON null via serde_json, which IonQ rejects.
        // circuit_to_ionq_json must catch this before it reaches the API.
        let mut c = Circuit::new(1);
        c.ops.push(gate1(0, NativeGate1::Rz(f64::NAN)));
        let err = circuit_to_ionq_json(&c).unwrap_err();
        match err {
            IonQError::ConversionError { ref detail } => {
                assert!(detail.contains("finite"), "error must say 'finite': {detail}");
            }
            other => panic!("expected ConversionError, got {:?}", other),
        }
    }

    #[test]
    fn test_rz_positive_infinity_returns_conversion_error() {
        let mut c = Circuit::new(1);
        c.ops.push(gate1(0, NativeGate1::Rz(f64::INFINITY)));
        assert!(
            circuit_to_ionq_json(&c).is_err(),
            "Rz(+∞) must return ConversionError — serializes as null without this guard"
        );
    }

    #[test]
    fn test_rz_negative_infinity_returns_conversion_error() {
        let mut c = Circuit::new(1);
        c.ops.push(gate1(0, NativeGate1::Rz(f64::NEG_INFINITY)));
        assert!(circuit_to_ionq_json(&c).is_err(), "Rz(-∞) must return ConversionError");
    }

    #[test]
    fn test_rz_non_finite_gate_does_not_poison_preceding_gates() {
        // Ensure that valid gates before the NaN gate are NOT emitted —
        // the function must fail fast, not return a partial circuit.
        let mut c = Circuit::new(1);
        c.ops.push(gate1(0, NativeGate1::X)); // valid
        c.ops.push(gate1(0, NativeGate1::Rz(f64::NAN))); // invalid
        assert!(
            circuit_to_ionq_json(&c).is_err(),
            "a NaN gate after valid gates must still fail the whole circuit"
        );
    }

    #[test]
    fn test_rz_two_pi_serializes_faithfully() {
        // 2π should round-trip exactly; code must NOT reduce angles modulo 2π.
        let angle = 2.0 * std::f64::consts::PI;
        let mut c = Circuit::new(1);
        c.ops.push(gate1(0, NativeGate1::Rz(angle)));
        let v = circuit_to_ionq_json(&c).unwrap();
        let rot = v["circuit"][0]["rotation"].as_f64().unwrap();
        assert!((rot - angle).abs() < 1e-12, "2π angle must round-trip: {rot}");
    }

    #[test]
    fn test_rz_very_small_angle_precision() {
        // A near-zero angle (1e-15) must serialize without being rounded to 0.
        let angle = 1e-15_f64;
        let mut c = Circuit::new(1);
        c.ops.push(gate1(0, NativeGate1::Rz(angle)));
        let v = circuit_to_ionq_json(&c).unwrap();
        let rot = v["circuit"][0]["rotation"].as_f64().unwrap();
        assert!((rot - angle).abs() < 1e-25, "tiny angle must round-trip exactly: {rot}");
    }

    #[test]
    fn test_circuit_all_identity_gates_produces_empty_gate_array() {
        // A circuit with nothing but identity gates (all skipped) must produce an
        // empty gate array — it should NOT include any gate objects.
        let mut c = Circuit::new(3);
        c.ops.push(gate1(0, NativeGate1::Id));
        c.ops.push(gate1(1, NativeGate1::Id));
        c.ops.push(gate1(2, NativeGate1::Id));
        let v = circuit_to_ionq_json(&c).unwrap();
        let gates = v["circuit"].as_array().unwrap();
        assert!(gates.is_empty(), "all-identity circuit must produce zero gate ops");
        assert_eq!(v["qubits"], 3, "qubit count must still be reported");
    }

    #[test]
    fn test_all_ops_mixed_with_skipped() {
        // Verify that only real gates are emitted, skipped ops don't displace indices.
        let mut c = Circuit::new(2);
        c.ops.push(Op::Reset(QubitReset { qubit: PhysicalQubit(1) })); // skipped: still |0>
        c.ops.push(gate1(0, NativeGate1::Id)); // skipped
        c.ops.push(gate1(0, NativeGate1::X)); // kept → index 0
        c.ops.push(Op::Barrier(Barrier { qubits: vec![PhysicalQubit(0)] })); // skipped
        c.ops.push(gate2(0, 1)); // kept → index 1
        c.ops.push(measure(0, 0)); // skipped: final
        c.ops.push(measure(1, 1)); // skipped: final

        let v = circuit_to_ionq_json(&c).unwrap();
        let gates = v["circuit"].as_array().unwrap();
        assert_eq!(gates.len(), 2);
        assert_eq!(gates[0]["gate"], "x");
        assert_eq!(gates[1]["gate"], "cnot");
    }
}
