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
/// - `bell`: (|00> + |11>)/sqrt(2), H then CNOT. The VM's bell register
///   always has 2 qubits, so registers of another size have no circuit.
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
            // The inverse: the gates of the QFT in reverse order, each
            // phase negated.
            let mut gates = fourier(qubits);
            gates.reverse();
            for gate in &mut gates {
                if let Gate::Cp { inverse, .. } = gate {
                    *inverse = true;
                }
            }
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
    /// Its circuit.
    pub gates: Vec<Gate>,
    /// The QASM expression of its angle, for a kernel that
    /// [`takes_angle`].
    pub angle: Option<String>,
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
    Some(kernel_circuit(kernel, qubits).map(|gates| KernelCall { kernel, gates, angle }))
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
