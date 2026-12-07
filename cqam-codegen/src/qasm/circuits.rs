//! Kernels and state preparations as circuits.
//!
//! [`prep_circuit`] gives the circuit of a `qprep` distribution.
//!
//! A kernel acts on a whole quantum register. For each kernel whose effect
//! depends only on the register size and, for `rotate` and `phase_shift`,
//! on one angle, [`kernel_circuit`] gives a circuit of standard gates that
//! does the same on a register of n qubits, up to a global phase. The
//! emitter writes it as QASM. The other kernels read CMEM or choose their
//! targets at run time; they have no circuit.
//!
//! `qkernel qfft` and `qkernel qift` transform the qubits `R[ctx0]` to
//! `R[ctx0]` + `R[ctx1]` - 1 (to the last qubit if `R[ctx1]` is 0), known at run
//! time. [`fourier_range_circuit`] gives the gates of the transform on every
//! such range at once, each with the [`Guard`] that says on which ranges it
//! applies; the emitter writes each gate under an `if` on the registers.
//!
//! Qubit i of the circuit is qubit i of the VM's register: bit n-1-i of a
//! basis state's index, so qubit 0 is the most significant.

use cqam_core::instruction::{DistId, Instruction, KernelId};

/// A gate of a kernel circuit, on the qubits of one register.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Gate {
    /// Reset every qubit of the register to |0>.
    Reset,
    /// Hadamard.
    H(u8),
    /// Pauli X.
    X(u8),
    /// Controlled NOT.
    Cx {
        /// The control qubit.
        control: u8,
        /// The target qubit.
        target: u8,
    },
    /// Controlled phase: |11> gains the phase ±pi / 2^`power`, negative if
    /// `inverse`.
    Cp {
        /// The phase is pi / 2^power.
        power: u8,
        /// The phase is negated.
        inverse: bool,
        /// The control qubit.
        control: u8,
        /// The target qubit.
        target: u8,
    },
    /// Swap two qubits.
    Swap(u8, u8),
    /// Z on qubit `count - 1`, controlled by qubits 0 to `count - 2`: the
    /// basis state with all `count` qubits |1> gains the phase -1.
    Mcz(u8),
    /// Phase gate: |1> on `qubit` gains `scale` times the kernel's angle.
    P {
        /// The multiple of the angle.
        scale: f64,
        /// The qubit.
        qubit: u8,
    },
}

/// The circuit that prepares `dist` on a register of `qubits` qubits, from
/// any state, or why there is none. Each starts with [`Gate::Reset`].
///
/// - `zero`: the reset alone.
/// - `uniform`: H on each qubit.
/// - `bell`: (|00> + |11>)/sqrt(2) on qubits 0 and 1, the others |0>: H on
///   qubit 0, then a CNOT from it to qubit 1; at least 2 qubits.
/// - `ghz`: (|0...0> + |1...1>)/sqrt(2), H on qubit 0 then a CNOT from it
///   to every other qubit; at least 2 qubits.
pub fn prep_circuit(dist: DistId, qubits: u8) -> Result<Vec<Gate>, String> {
    if qubits == 0 {
        return Err("the registers have no qubits".to_string());
    }
    let mut gates = vec![Gate::Reset];
    match dist {
        DistId::Zero => {}
        DistId::Uniform => gates.extend((0..qubits).map(Gate::H)),
        DistId::Bell | DistId::Ghz if qubits < 2 => {
            return Err(format!(
                "{} needs at least 2 qubits; the registers have {}",
                dist.name(),
                qubits
            ));
        }
        DistId::Bell => gates.extend([Gate::H(0), Gate::Cx { control: 0, target: 1 }]),
        DistId::Ghz => {
            gates.push(Gate::H(0));
            gates.extend((1..qubits).map(|target| Gate::Cx { control: 0, target }));
        }
    }
    Ok(gates)
}

/// Whether `kernel` takes an angle: `rotate` and `phase_shift`, whose
/// circuits are [`Gate::P`] gates.
pub fn takes_angle(kernel: KernelId) -> bool {
    matches!(kernel, KernelId::Rotate | KernelId::PhaseShift)
}

/// The circuit of `kernel` on a register of `qubits` qubits, or why it has
/// none.
///
/// - `init`: reset, then H on each qubit (the VM ignores the input state).
/// - `entangle`: CNOT from qubit 0 to qubit 1; at least 2 qubits.
/// - `fourier`, `fourier_inv`: the QFT `|j> -> sum_k e^(±2 pi i j k / N) |k>`
///   with its bit-reversing swaps.
/// - `diffuse`: `2|s><s| - I` as H, X, multi-controlled Z, X, H, which is
///   its negative: a global phase.
/// - `rotate`, `phase_shift`: `|k> -> e^(i angle k) |k>`, a P gate on
///   each qubit, of `angle * 2^(n-1-i)` on qubit i. The angle is the
///   instruction's: see [`takes_angle`].
pub fn kernel_circuit(kernel: KernelId, qubits: u8) -> Result<Vec<Gate>, String> {
    if qubits == 0 {
        return Err("the registers have no qubits".to_string());
    }
    let all = 0..qubits;
    match kernel {
        KernelId::Init => Ok(std::iter::once(Gate::Reset).chain(all.map(Gate::H)).collect()),
        KernelId::Entangle if qubits < 2 => {
            Err(format!("entangle needs at least 2 qubits; the registers have {}", qubits))
        }
        KernelId::Entangle => Ok(vec![Gate::Cx { control: 0, target: 1 }]),
        KernelId::Fourier => Ok(fourier(qubits)),
        KernelId::FourierInv => {
            let mut gates = fourier(qubits);
            invert(&mut gates, |gate| gate);
            Ok(gates)
        }
        KernelId::Diffuse => {
            let mut gates: Vec<Gate> = all.clone().map(Gate::H).collect();
            gates.extend(all.clone().map(Gate::X));
            gates.push(Gate::Mcz(qubits));
            gates.extend(all.clone().map(Gate::X));
            gates.extend(all.map(Gate::H));
            Ok(gates)
        }
        KernelId::Rotate | KernelId::PhaseShift => Ok(all
            .map(|qubit| Gate::P { scale: 2f64.powi(i32::from(qubits - 1 - qubit)), qubit })
            .collect()),
        KernelId::GroverIter => Err("grover_iter takes its targets at run time".to_string()),
        KernelId::ControlledU => {
            Err("controlled_u takes its control qubit and sub-kernel at run time".to_string())
        }
        KernelId::DiagonalUnitary | KernelId::Permutation => {
            Err(format!("{} reads its table from CMEM at run time", kernel.name()))
        }
    }
}

/// A kernel instruction whose kernel has a circuit.
#[derive(Debug, Clone)]
pub(super) struct KernelCall {
    /// The kernel.
    pub kernel: KernelId,
    /// Its circuit on the whole register.
    pub gates: Vec<Gate>,
    /// The QASM expression of its angle, for a kernel that
    /// [`takes_angle`].
    pub angle: Option<String>,
    /// For `qkernel qfft` and `qkernel qift`, the QASM expressions of the
    /// first qubit and the qubit count (`R{ctx0}`, `R{ctx1}`). `qkernelf`
    /// and `qkernelz` transform the whole register.
    pub range: Option<(String, String)>,
}

/// Whether `kernel` is a Fourier transform, whose subroutine takes a range.
pub(super) fn is_fourier(kernel: KernelId) -> bool {
    matches!(kernel, KernelId::Fourier | KernelId::FourierInv)
}

/// For a kernel instruction (`qkernel`, `qkernelf`, `qkernelz`), its kernel
/// with its circuit, or why it has none; `None` for any other instruction.
///
/// The angle of `rotate` is `F[fctx0]` or `Z[zctx0].re`; that of
/// `phase_shift` is `|F[fctx0]|` or `|Z[zctx0]|`. The VM refuses both
/// with integer parameters (`qkernel`).
pub(super) fn kernel_call(instr: &Instruction, qubits: u8) -> Option<Result<KernelCall, String>> {
    let (kernel, angle) = match *instr {
        Instruction::QKernel { kernel, .. } if takes_angle(kernel) => {
            return Some(Err(format!(
                "{} takes a float or complex angle (qkernelf, qkernelz)",
                kernel.name()
            )));
        }
        Instruction::QKernel { kernel, ctx0, ctx1, .. } if is_fourier(kernel) => {
            return Some(kernel_circuit(kernel, qubits).map(|gates| KernelCall {
                kernel,
                gates,
                angle: None,
                range: Some((format!("R{ctx0}"), format!("R{ctx1}"))),
            }));
        }
        Instruction::QKernel { kernel, .. } => (kernel, None),
        Instruction::QKernelF { kernel, fctx0: f, .. } => (
            kernel,
            Some(match kernel {
                KernelId::PhaseShift => format!("sqrt(F{f} * F{f})"),
                _ => format!("F{f}"),
            }),
        ),
        Instruction::QKernelZ { kernel, zctx0: z, .. } => (
            kernel,
            Some(match kernel {
                KernelId::PhaseShift => format!("sqrt(Z{z}_re * Z{z}_re + Z{z}_im * Z{z}_im)"),
                _ => format!("Z{z}_re"),
            }),
        ),
        _ => return None,
    };
    let angle = angle.filter(|_| takes_angle(kernel));
    Some(kernel_circuit(kernel, qubits).map(|gates| KernelCall {
        kernel,
        gates,
        angle,
        range: None,
    }))
}

/// When a gate of [`fourier_range_circuit`] applies, for the range of qubits
/// `first..last`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Guard {
    /// The qubit is in the range.
    In(u8),
    /// Both qubits are in the range: `first <= a` and `b < last`, `a < b`.
    Both(u8, u8),
    /// Both qubits are in the range, at mirror places in it:
    /// `a + b == first + last - 1`, `first <= a < b`.
    Mirror(u8, u8),
}

impl Guard {
    /// Whether the gate applies to the range `first..last`.
    pub fn holds(self, first: u8, last: u8) -> bool {
        match self {
            Guard::In(q) => first <= q && q < last,
            Guard::Both(a, b) => first <= a && b < last,
            Guard::Mirror(a, b) => {
                first <= a && u16::from(a) + u16::from(b) + 1 == u16::from(first) + u16::from(last)
            }
        }
    }

    /// The guard as a QASM condition on `first` and `count`, the QASM
    /// expressions of the range's first qubit and size in a register of
    /// `qubits` qubits; a count of 0 reaches the last qubit.
    pub(super) fn condition(self, first: &str, count: &str, qubits: u8) -> String {
        // q < last, with last = qubits when count is 0.
        let below_last = |q: u8| format!("({count} == 0 || {q} < {first} + {count})");
        match self {
            Guard::In(q) => format!("{first} <= {q} && {}", below_last(q)),
            Guard::Both(a, b) => format!("{first} <= {a} && {}", below_last(b)),
            Guard::Mirror(a, b) => {
                let sum = u16::from(a) + u16::from(b) + 1;
                format!(
                    "{first} <= {a} && (({count} == 0 && {first} + {qubits} == {sum}) || ({count} != 0 && {first} + {count} == {sum}))"
                )
            }
        }
    }
}

/// The QASM condition under which the VM refuses a Fourier transform of
/// `count` qubits from `first` (QASM expressions) in a register of `qubits`
/// qubits.
pub(super) fn fourier_range_refused(first: &str, count: &str, qubits: u8) -> String {
    format!("{first} < 0 || {first} >= {qubits} || {count} < 0 || {count} > {qubits} - {first}")
}

/// The QFT, or with `inverse` its inverse, on a range of qubits of a
/// register of `qubits` qubits that is known only at run time: the gates of
/// the transform on every range, in order, each with the guard on which
/// ranges it belongs to. The gates whose guard holds for a range are the
/// transform on that range, as [`kernel_circuit`] gives it on a register of
/// that size.
pub fn fourier_range_circuit(qubits: u8, inverse: bool) -> Vec<(Guard, Gate)> {
    let mut gates = Vec::new();
    for target in 0..qubits {
        gates.push((Guard::In(target), Gate::H(target)));
        for control in target + 1..qubits {
            let cp = Gate::Cp { power: control - target, inverse: false, control, target };
            gates.push((Guard::Both(target, control), cp));
        }
    }
    for low in 0..qubits {
        for high in low + 1..qubits {
            gates.push((Guard::Mirror(low, high), Gate::Swap(low, high)));
        }
    }
    if inverse {
        invert(&mut gates, |(_, gate)| gate);
    }
    gates
}

/// The QASM lines of the Fourier transform `kernel` on register `reg`, on
/// the `count` qubits from `first` (QASM expressions) of its `qubits`: end
/// the program on a range the VM refuses, then each gate of
/// [`fourier_range_circuit`] under its guard.
pub(super) fn fourier_range_lines(
    kernel: KernelId,
    reg: &str,
    (first, count): (&str, &str),
    qubits: u8,
) -> Vec<String> {
    let refused = fourier_range_refused(first, count, qubits);
    std::iter::once(format!("if ({refused}) {{ end; }}"))
        .chain(fourier_range_circuit(qubits, kernel == KernelId::FourierInv).into_iter().map(
            |(guard, gate)| {
                let condition = guard.condition(first, count, qubits);
                format!("if ({}) {{ {} }}", condition, render(&gate, reg, ""))
            },
        ))
        .collect()
}

/// Invert a circuit of H, controlled phases and swaps, whose `gate`s are
/// their own inverses but for the phases: reverse it and negate the phases.
fn invert<T>(circuit: &mut [T], gate: impl Fn(&mut T) -> &mut Gate) {
    circuit.reverse();
    for item in circuit {
        if let Gate::Cp { inverse, .. } = gate(item) {
            *inverse = !*inverse;
        }
    }
}

/// The QFT with qubit 0 most significant: H on each qubit, then phases
/// controlled by the qubits after it, then swaps that reverse the order.
fn fourier(qubits: u8) -> Vec<Gate> {
    let mut gates = Vec::new();
    for target in 0..qubits {
        gates.push(Gate::H(target));
        for control in target + 1..qubits {
            gates.push(Gate::Cp { power: control - target, inverse: false, control, target });
        }
    }
    for low in 0..qubits / 2 {
        gates.push(Gate::Swap(low, qubits - 1 - low));
    }
    gates
}

/// `gate` as one line of QASM on register `reg`; `angle` is the QASM
/// expression of the kernel's angle, used by [`Gate::P`].
pub(super) fn render(gate: &Gate, reg: &str, angle: &str) -> String {
    match *gate {
        Gate::Reset => format!("reset {};", reg),
        Gate::H(q) => format!("h {}[{}];", reg, q),
        Gate::X(q) => format!("x {}[{}];", reg, q),
        Gate::Cx { control, target } => format!("cx {r}[{}], {r}[{}];", control, target, r = reg),
        Gate::Cp { power, inverse, control, target } => format!(
            "cp({}pi / {:?}) {r}[{}], {r}[{}];",
            if inverse { "-" } else { "" },
            2f64.powi(i32::from(power)),
            control,
            target,
            r = reg
        ),
        Gate::Swap(a, b) => format!("swap {r}[{}], {r}[{}];", a, b, r = reg),
        Gate::Mcz(1) => format!("z {}[0];", reg),
        Gate::Mcz(count) => {
            let qubits: Vec<String> = (0..count).map(|q| format!("{}[{}]", reg, q)).collect();
            format!("ctrl({}) @ z {};", count - 1, qubits.join(", "))
        }
        Gate::P { scale, qubit } => format!("p({} * {:?}) {}[{}];", angle, scale, reg, qubit),
    }
}
