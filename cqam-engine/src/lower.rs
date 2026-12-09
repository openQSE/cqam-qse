//! Lowering of kernels to primitives.
//!
//! [`lower`] turns a decoded kernel into the [`Prim`]s that implement it,
//! with the simulator's semantics, so a backend that applies primitives
//! gets all eleven kernels.

use crate::prim::Prim;
use cqam_core::complex::C64;
use cqam_core::error::CqamError;
use cqam_core::instruction::KernelId;
use cqam_core::kernel_spec::{ControlledUSpec, KernelSpec};

/// The primitives that apply `spec` to a register of `num_qubits` qubits.
///
/// `Init` is refused: it replaces the state (by the uniform superposition)
/// instead of transforming it, so the caller prepares that state itself.
pub fn lower(spec: &KernelSpec, num_qubits: u8) -> Result<Vec<Prim>, CqamError> {
    let all: Vec<u8> = (0..num_qubits).collect();
    let plain = |targets: &[u8]| (targets.to_vec(), Vec::new());
    Ok(match spec {
        KernelSpec::Init => {
            return Err(mismatch(
                "QKERNEL/INIT",
                "INIT prepares a state; it has no unitary".to_string(),
            ));
        }
        KernelSpec::Entangle => {
            if num_qubits < 2 {
                return Err(mismatch(
                    "QKERNEL/ENTANGLE",
                    format!("Entangle requires >= 2 qubits, got {}", num_qubits),
                ));
            }
            let x = vec![C64::ZERO, C64::ONE, C64::ONE, C64::ZERO];
            vec![Prim::Mat { targets: vec![1], controls: vec![0], m: x }]
        }
        KernelSpec::Fourier { first, count } | KernelSpec::FourierInv { first, count } => {
            let targets: Vec<u8> = (*first..first + count).collect();
            if targets.last().is_none_or(|&q| q >= num_qubits) {
                return Err(mismatch(
                    "QKERNEL/FOURIER",
                    format!("qubits {:?} outside a {}-qubit register", targets, num_qubits),
                ));
            }
            let inverse = matches!(spec, KernelSpec::FourierInv { .. });
            vec![Prim::Fourier { targets, controls: vec![], inverse }]
        }
        KernelSpec::Diffuse => {
            let (targets, controls) = plain(&all);
            vec![Prim::Reflect { targets, controls }]
        }
        KernelSpec::GroverIter { targets: marked } => grover(&all, marked),
        KernelSpec::Rotate { theta } => vec![linear_phase(&all, *theta)],
        KernelSpec::PhaseShift { amplitude } => vec![linear_phase(&all, amplitude.norm())],
        KernelSpec::DiagonalUnitary { first, diagonal } => {
            let targets = table_targets(spec.id(), *first, diagonal.len(), num_qubits)?;
            vec![Prim::Diag { targets, controls: vec![], d: diagonal.clone() }]
        }
        KernelSpec::Permutation { first, table } => vec![Prim::Perm {
            targets: table_targets(spec.id(), *first, table.len(), num_qubits)?,
            controls: vec![],
            table: table.iter().map(|&t| t as u64).collect(),
        }],
        KernelSpec::ControlledU(cu) => controlled(cu, num_qubits)?,
    })
}

/// The qubits a table of `size` entries acts on from qubit `first`: k
/// qubits for 2^k entries, all within the register.
fn table_targets(
    kernel: KernelId,
    first: u8,
    size: usize,
    num_qubits: u8,
) -> Result<Vec<u8>, CqamError> {
    let count = size.trailing_zeros();
    let end = u32::from(first) + count;
    if !size.is_power_of_two() || count == 0 || end > u32::from(num_qubits) {
        return Err(mismatch(
            &format!("QKERNEL/{}", kernel.name().to_uppercase()),
            format!(
                "a table of {} entries from qubit {} does not fit a {}-qubit register",
                size, first, num_qubits
            ),
        ));
    }
    Ok((first..end as u8).collect())
}

/// diag(e^{i theta k}) over the `targets`' sub-index k.
fn linear_phase(targets: &[u8], theta: f64) -> Prim {
    let d = (0..1u64 << targets.len()).map(|k| C64::exp_i(theta * k as f64)).collect();
    Prim::Diag { targets: targets.to_vec(), controls: vec![], d }
}

/// The oracle (each marked state's sign flipped once) and the diffusion.
fn grover(targets: &[u8], marked: &[usize]) -> Vec<Prim> {
    let mut marked: Vec<u64> = marked.iter().map(|&t| t as u64).collect();
    marked.sort_unstable();
    marked.dedup();
    let entries = marked.into_iter().map(|s| (s, C64(-1.0, 0.0))).collect();
    vec![
        Prim::Phases { targets: targets.to_vec(), controls: vec![], entries },
        Prim::Reflect { targets: targets.to_vec(), controls: vec![] },
    ]
}

/// The sub-kernel, raised to 2^power, on the bottom target qubits (once the
/// control is set aside), controlled by the control qubit.
fn controlled(cu: &ControlledUSpec, num_qubits: u8) -> Result<Vec<Prim>, CqamError> {
    const INSTR: &str = "QKERNEL/CONTROLLED_U";
    if num_qubits < 2 {
        return Err(mismatch(
            INSTR,
            format!("Controlled-U requires >= 2 qubits, got {}", num_qubits),
        ));
    }
    let t = cu.target_count(num_qubits);
    let others: Vec<u8> = (0..num_qubits).filter(|&q| q != cu.control).collect();
    if t as usize > others.len() {
        return Err(mismatch(
            INSTR,
            format!("target_qubits {} >= register size {}", t, num_qubits),
        ));
    }
    let targets = &others[others.len() - t as usize..];
    let sub = power_of(&cu.sub, cu.power, t)?;
    Ok(sub
        .into_iter()
        .map(|prim| {
            let mut prim = remap(prim, targets);
            push_control(&mut prim, cu.control);
            prim
        })
        .collect())
}

/// The primitives of `sub`^(2^power) on a `t`-qubit register.
fn power_of(sub: &KernelSpec, power: u32, t: u8) -> Result<Vec<Prim>, CqamError> {
    if power == 0 {
        return lower(sub, t);
    }
    let scale = (1u64 << power) as f64;
    let dim = 1usize << t;
    let all: Vec<u8> = (0..t).collect();
    Ok(match sub {
        // The power folds into the angle, as in the simulator.
        KernelSpec::Rotate { theta } => lower(&KernelSpec::Rotate { theta: theta * scale }, t)?,
        KernelSpec::PhaseShift { amplitude } => {
            lower(&KernelSpec::PhaseShift { amplitude: amplitude.scale(scale) }, t)?
        }
        // Involutions: CNOT and the reflection square to the identity.
        KernelSpec::Entangle | KernelSpec::Diffuse => {
            lower(sub, t)?; // the same checks as power 0
            vec![]
        }
        // F^2 maps |k> to |-k mod N> on its qubits, and F^4 = I.
        KernelSpec::Fourier { first, count } | KernelSpec::FourierInv { first, count } => {
            lower(sub, t)?; // the same checks as power 0
            if power == 1 {
                let span = 1u64 << count;
                let table = (0..span).map(|k| (span - k) % span).collect();
                vec![Prim::Perm {
                    targets: (*first..first + count).collect(),
                    controls: vec![],
                    table,
                }]
            } else {
                vec![]
            }
        }
        KernelSpec::DiagonalUnitary { first, diagonal } => {
            let mut d = diagonal.clone();
            for _ in 0..power {
                d.iter_mut().for_each(|z| {
                    let sq = *z * *z;
                    *z = sq.scale(1.0 / sq.norm());
                });
            }
            lower(&KernelSpec::DiagonalUnitary { first: *first, diagonal: d }, t)?
        }
        KernelSpec::Permutation { first, table } => {
            let mut table = table.clone();
            for _ in 0..power {
                table = table.iter().map(|&k| table[k]).collect();
            }
            lower(&KernelSpec::Permutation { first: *first, table }, t)?
        }
        KernelSpec::GroverIter { targets } if power < usize::BITS && 1usize << power <= dim => {
            let once = grover(&all, targets);
            (0..1u64 << power).flat_map(|_| once.iter().cloned()).collect()
        }
        KernelSpec::GroverIter { targets } => {
            // G = R O, R = 2|u><u| - I and O = diag(+-1); squared `power` times.
            let mut sign = vec![1.0; dim];
            targets.iter().for_each(|&s| sign[s] = -1.0);
            let mut g: Vec<C64> = (0..dim * dim)
                .map(|x| {
                    let (i, j) = (x / dim, x % dim);
                    C64((2.0 / dim as f64 - if i == j { 1.0 } else { 0.0 }) * sign[j], 0.0)
                })
                .collect();
            for _ in 0..power {
                g = square(&g, dim);
            }
            vec![Prim::Mat { targets: all, controls: vec![], m: g }]
        }
        KernelSpec::Init | KernelSpec::ControlledU(_) => {
            return Err(mismatch(
                "QKERNEL/CONTROLLED_U",
                format!("{:?} cannot be controlled", sub.id()),
            ));
        }
    })
}

fn square(m: &[C64], dim: usize) -> Vec<C64> {
    let mut out = vec![C64::ZERO; dim * dim];
    for i in 0..dim {
        for k in 0..dim {
            let a = m[i * dim + k];
            for j in 0..dim {
                out[i * dim + j] += a * m[k * dim + j];
            }
        }
    }
    out
}

/// Rename qubit j of a primitive to `qubits[j]`.
fn remap(prim: Prim, qubits: &[u8]) -> Prim {
    let map = |v: Vec<u8>| v.into_iter().map(|q| qubits[q as usize]).collect::<Vec<_>>();
    match prim {
        Prim::Mat { targets, controls, m } => {
            Prim::Mat { targets: map(targets), controls: map(controls), m }
        }
        Prim::Diag { targets, controls, d } => {
            Prim::Diag { targets: map(targets), controls: map(controls), d }
        }
        Prim::Phases { targets, controls, entries } => {
            Prim::Phases { targets: map(targets), controls: map(controls), entries }
        }
        Prim::Perm { targets, controls, table } => {
            Prim::Perm { targets: map(targets), controls: map(controls), table }
        }
        Prim::Reflect { targets, controls } => {
            Prim::Reflect { targets: map(targets), controls: map(controls) }
        }
        Prim::Fourier { targets, controls, inverse } => {
            Prim::Fourier { targets: map(targets), controls: map(controls), inverse }
        }
        Prim::Channel { targets, kraus } => Prim::Channel { targets: map(targets), kraus },
    }
}

fn push_control(prim: &mut Prim, control: u8) {
    match prim {
        Prim::Mat { controls, .. }
        | Prim::Diag { controls, .. }
        | Prim::Phases { controls, .. }
        | Prim::Perm { controls, .. }
        | Prim::Reflect { controls, .. }
        | Prim::Fourier { controls, .. } => controls.push(control),
        Prim::Channel { .. } => unreachable!("kernels lower to unitaries"),
    }
}

fn mismatch(instruction: &str, detail: String) -> CqamError {
    CqamError::TypeMismatch { instruction: instruction.to_string(), detail }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cu(sub: KernelSpec, control: u8, target_qubits: u8, power: u32) -> KernelSpec {
        KernelSpec::ControlledU(ControlledUSpec {
            control,
            target_qubits,
            power,
            sub: Box::new(sub),
        })
    }

    #[test]
    fn a_fourier_transform_acts_on_its_range() {
        let spec = KernelSpec::FourierInv { first: 1, count: 2 };
        assert_eq!(
            lower(&spec, 4).unwrap(),
            vec![Prim::Fourier { targets: vec![1, 2], controls: vec![], inverse: true }]
        );
        assert!(lower(&spec, 2).is_err());
        assert!(lower(&KernelSpec::Fourier { first: 0, count: 0 }, 2).is_err());
    }

    #[test]
    fn controlled_targets_skip_the_control() {
        // Control 3 of 5, two targets: the bottom two of [0, 1, 2, 4].
        let prims = lower(&cu(KernelSpec::Diffuse, 3, 2, 0), 5).unwrap();
        assert_eq!(prims, vec![Prim::Reflect { targets: vec![2, 4], controls: vec![3] }]);
        // target_qubits 0: every other qubit.
        let prims = lower(&cu(KernelSpec::Fourier { first: 0, count: 2 }, 0, 0, 0), 3).unwrap();
        assert_eq!(
            prims,
            vec![Prim::Fourier { targets: vec![1, 2], controls: vec![0], inverse: false }]
        );
    }

    #[test]
    fn powers_fold_where_they_can() {
        assert!(
            lower(&cu(KernelSpec::Fourier { first: 0, count: 2 }, 0, 0, 2), 3).unwrap().is_empty()
        );
        assert!(lower(&cu(KernelSpec::Diffuse, 0, 0, 5), 3).unwrap().is_empty());
        let neg = lower(&cu(KernelSpec::FourierInv { first: 0, count: 2 }, 0, 0, 1), 3).unwrap();
        assert_eq!(
            neg,
            vec![Prim::Perm { targets: vec![1, 2], controls: vec![0], table: vec![0, 3, 2, 1] }]
        );
        let perm = KernelSpec::Permutation { first: 0, table: vec![1, 2, 3, 0] };
        let p2 = lower(&cu(perm, 0, 0, 1), 3).unwrap();
        assert_eq!(
            p2,
            vec![Prim::Perm { targets: vec![1, 2], controls: vec![0], table: vec![2, 3, 0, 1] }]
        );
        let rot = lower(&cu(KernelSpec::Rotate { theta: 0.25 }, 0, 0, 3), 2).unwrap();
        assert_eq!(
            rot,
            vec![Prim::Diag {
                targets: vec![1],
                controls: vec![0],
                d: vec![C64::ONE, C64::exp_i(2.0)]
            }]
        );
    }

    #[test]
    fn grover_flips_each_target_once() {
        let prims = lower(&KernelSpec::GroverIter { targets: vec![3, 1, 3] }, 2).unwrap();
        let minus = C64(-1.0, 0.0);
        assert_eq!(
            prims[0],
            Prim::Phases {
                targets: vec![0, 1],
                controls: vec![],
                entries: vec![(1, minus), (3, minus)]
            }
        );
    }

    #[test]
    fn small_registers_are_refused_like_the_simulator() {
        assert!(lower(&KernelSpec::Entangle, 1).is_err());
        assert!(lower(&cu(KernelSpec::Rotate { theta: 1.0 }, 0, 0, 0), 1).is_err());
        assert!(lower(&cu(KernelSpec::Entangle, 0, 1, 0), 3).is_err(), "Entangle on one target");
        assert!(lower(&cu(KernelSpec::Entangle, 0, 1, 4), 3).is_err(), "and at any power");
        assert!(lower(&KernelSpec::Init, 2).is_err());
    }
}
