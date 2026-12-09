//! The primitive operations a state engine implements.
//!
//! Every kernel and gate lowers to a short list of [`Prim`]s, so an engine
//! (CPU, GPU) implements these six instead of the eleven kernels. Each acts
//! on a list of target qubits, optionally under control qubits that must all
//! be |1>.
//!
//! Qubit 0 is the most significant bit of a basis index, as everywhere in
//! CQAM. A primitive's `targets` index its own sub-space the same way:
//! `targets[0]` is the most significant bit of the sub-index, so for
//! `targets = [0, 1, .., n-1]` the sub-index is the basis index.

use cqam_core::complex::C64;
use cqam_core::error::CqamError;

/// One primitive operation on a register.
#[derive(Debug, Clone, PartialEq)]
pub enum Prim {
    /// The 2^k x 2^k matrix `m` (row-major) on the k `targets`.
    Mat { targets: Vec<u8>, controls: Vec<u8>, m: Vec<C64> },
    /// The diagonal matrix diag(`d`) on the k `targets` (2^k entries).
    Diag { targets: Vec<u8>, controls: Vec<u8>, d: Vec<C64> },
    /// Each listed sub-basis state `s` is multiplied by its phase; the rest
    /// are unchanged. A sparse [`Prim::Diag`].
    Phases { targets: Vec<u8>, controls: Vec<u8>, entries: Vec<(u64, C64)> },
    /// The basis permutation `|s> -> |table[s]>` on the `targets`.
    Perm { targets: Vec<u8>, controls: Vec<u8>, table: Vec<u64> },
    /// 2|u><u| - I on the `targets`, u the uniform superposition (Grover
    /// diffusion).
    Reflect { targets: Vec<u8>, controls: Vec<u8> },
    /// The Fourier transform on the `targets`: `F[j][k] = e^{2 pi i jk/N}/sqrt(N)`,
    /// or its inverse (the conjugate).
    Fourier { targets: Vec<u8>, controls: Vec<u8>, inverse: bool },
    /// The channel rho -> sum_i K_i rho K_i^dagger on the `targets`, each
    /// Kraus operator 2^k x 2^k row-major. Mixed states only.
    Channel { targets: Vec<u8>, kraus: Vec<Vec<C64>> },
}

/// Whether the Kraus operator `k` (d x d, row-major) is a quantum jump: an
/// error event rather than the no-jump evolution. A no-jump operator only
/// reweights the basis states: it is diagonal with positive real entries,
/// like the identity branch of a Pauli channel or the branch of amplitude
/// damping in which no energy is lost. Any other operator flips, dephases
/// or projects a qubit: a Pauli, a decay, a dephasing event, or a
/// singular diagonal (the environment learnt a qubit's value).
///
/// Which branches are jumps depends on how a channel is unravelled into
/// Kraus operators; for the noise models' channels the no-jump branches
/// are the diagonal positive ones. Generalized amplitude damping has two,
/// one per thermal branch, so "any branch but the first" would count
/// thermal no-decay branches as errors.
pub fn is_jump(k: &[C64]) -> bool {
    let d = (k.len() as f64).sqrt().round() as usize;
    let tiny = 1e-12;
    !(0..d).all(|r| {
        (0..d).all(|c| {
            let z = k[r * d + c];
            if r == c { z.0 > tiny && z.1.abs() <= tiny } else { z.norm_sq() <= tiny * tiny }
        })
    })
}

/// The probability that the channel with Kraus operators `kraus` (each
/// d x d, row-major) causes no jump ([`is_jump`]) on the maximally mixed
/// state: the sum over its no-jump operators of Tr(K^dagger K) / d. A
/// figure of merit independent of the state, as calibration data gives:
/// 1 - p for a Pauli channel that errs with probability p, 1 - gamma/2 for
/// amplitude damping.
pub fn no_jump_probability(kraus: &[Vec<C64>]) -> f64 {
    let d = kraus.first().map_or(1.0, |k| (k.len() as f64).sqrt().round());
    let weight = |k: &Vec<C64>| k.iter().map(|z| z.norm_sq()).sum::<f64>() / d;
    kraus.iter().filter(|k| !is_jump(k)).map(weight).sum::<f64>().min(1.0)
}

impl Prim {
    /// The target qubits.
    pub fn targets(&self) -> &[u8] {
        match self {
            Prim::Mat { targets, .. }
            | Prim::Diag { targets, .. }
            | Prim::Phases { targets, .. }
            | Prim::Perm { targets, .. }
            | Prim::Reflect { targets, .. }
            | Prim::Fourier { targets, .. }
            | Prim::Channel { targets, .. } => targets,
        }
    }

    /// The control qubits (none for a channel).
    pub fn controls(&self) -> &[u8] {
        match self {
            Prim::Mat { controls, .. }
            | Prim::Diag { controls, .. }
            | Prim::Phases { controls, .. }
            | Prim::Perm { controls, .. }
            | Prim::Reflect { controls, .. }
            | Prim::Fourier { controls, .. } => controls,
            Prim::Channel { .. } => &[],
        }
    }

    /// The element-wise complex conjugate of the operation (U*), which a
    /// density matrix applies to its column index. `None` for a channel.
    pub fn conj(&self) -> Option<Prim> {
        let conj = |v: &[C64]| v.iter().map(|z| z.conj()).collect::<Vec<_>>();
        Some(match self {
            Prim::Mat { targets, controls, m } => {
                Prim::Mat { targets: targets.clone(), controls: controls.clone(), m: conj(m) }
            }
            Prim::Diag { targets, controls, d } => {
                Prim::Diag { targets: targets.clone(), controls: controls.clone(), d: conj(d) }
            }
            Prim::Phases { targets, controls, entries } => Prim::Phases {
                targets: targets.clone(),
                controls: controls.clone(),
                entries: entries.iter().map(|&(s, z)| (s, z.conj())).collect(),
            },
            Prim::Perm { .. } | Prim::Reflect { .. } => self.clone(),
            Prim::Fourier { targets, controls, inverse } => Prim::Fourier {
                targets: targets.clone(),
                controls: controls.clone(),
                inverse: !inverse,
            },
            Prim::Channel { .. } => return None,
        })
    }

    /// Check the operation against a register of `num_qubits` qubits: the
    /// qubits are distinct and in range, and the data has the size the
    /// number of targets implies. Unitarity is the producer's business.
    pub fn validate(&self, num_qubits: u8) -> Result<(), CqamError> {
        let targets = self.targets();
        let controls = self.controls();
        let mut seen = [false; 256];
        for &q in targets.iter().chain(controls) {
            if q >= num_qubits {
                return Err(CqamError::QuantumIndexOutOfRange {
                    instruction: "engine".to_string(),
                    index: q as usize,
                    limit: num_qubits as usize,
                });
            }
            if std::mem::replace(&mut seen[q as usize], true) {
                return Err(invalid(format!("qubit {} appears twice", q)));
            }
        }
        if targets.is_empty() {
            return Err(invalid("no target qubits".to_string()));
        }
        let k = targets.len() as u32;
        let dim = 1usize
            .checked_shl(k)
            .filter(|_| k < usize::BITS / 2)
            .ok_or_else(|| invalid(format!("{} targets is too many", k)))?;
        let expect = |what: &str, len: usize, want: usize| {
            if len == want {
                Ok(())
            } else {
                Err(invalid(format!("{} has {} entries, {} targets need {}", what, len, k, want)))
            }
        };
        match self {
            Prim::Mat { m, .. } => expect("matrix", m.len(), dim * dim),
            Prim::Diag { d, .. } => expect("diagonal", d.len(), dim),
            Prim::Phases { entries, .. } => match entries.iter().find(|&&(s, _)| s >= dim as u64) {
                Some(&(s, _)) => Err(invalid(format!("phase entry {} is past {}", s, dim))),
                None => Ok(()),
            },
            Prim::Perm { table, .. } => {
                expect("permutation", table.len(), dim)?;
                let mut hit = vec![false; dim];
                for &t in table {
                    match hit.get_mut(t as usize) {
                        Some(h) if !*h => *h = true,
                        _ => return Err(invalid(format!("{} is not a permutation", "table"))),
                    }
                }
                Ok(())
            }
            Prim::Reflect { .. } | Prim::Fourier { .. } => Ok(()),
            Prim::Channel { kraus, .. } => {
                if kraus.is_empty() {
                    return Err(invalid("a channel needs a Kraus operator".to_string()));
                }
                kraus.iter().try_for_each(|op| expect("Kraus operator", op.len(), dim * dim))
            }
        }
    }
}

fn invalid(detail: String) -> CqamError {
    CqamError::TypeMismatch { instruction: "engine".to_string(), detail }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn x() -> Vec<C64> {
        vec![C64::ZERO, C64::ONE, C64::ONE, C64::ZERO]
    }

    #[test]
    fn validation_catches_bad_qubits_and_sizes() {
        let ok = Prim::Mat { targets: vec![1], controls: vec![0], m: x() };
        assert!(ok.validate(2).is_ok());
        assert!(ok.validate(1).is_err(), "qubit 1 of a 1-qubit register");
        let twice = Prim::Mat { targets: vec![1], controls: vec![1], m: x() };
        assert!(twice.validate(2).is_err());
        let short = Prim::Mat { targets: vec![0, 1], controls: vec![], m: x() };
        assert!(short.validate(2).is_err());
        let not_perm = Prim::Perm { targets: vec![0], controls: vec![], table: vec![1, 1] };
        assert!(not_perm.validate(1).is_err());
        let far = Prim::Phases { targets: vec![0], controls: vec![], entries: vec![(2, C64::I)] };
        assert!(far.validate(1).is_err());
        let none = Prim::Reflect { targets: vec![], controls: vec![] };
        assert!(none.validate(1).is_err());
    }

    #[test]
    fn conjugation() {
        let f = Prim::Fourier { targets: vec![0], controls: vec![], inverse: false };
        assert_eq!(
            f.conj(),
            Some(Prim::Fourier { targets: vec![0], controls: vec![], inverse: true })
        );
        let d = Prim::Diag { targets: vec![0], controls: vec![], d: vec![C64::ONE, C64::I] };
        assert_eq!(
            d.conj(),
            Some(Prim::Diag {
                targets: vec![0],
                controls: vec![],
                d: vec![C64::ONE, C64(0.0, -1.0)]
            })
        );
        let ch = Prim::Channel { targets: vec![0], kraus: vec![x()] };
        assert_eq!(ch.conj(), None);
    }
}
