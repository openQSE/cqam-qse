//! Kernel invocations decoded from their encoded parameters.
//!
//! A `QKERNEL`, `QKERNELF` or `QKERNELZ` instruction names a kernel and passes
//! it two register values plus, for some kernels, data the VM read from CMEM
//! ([`KernelParams`]). [`KernelSpec::decode`] turns that encoding into a typed
//! description of the operation and validates it against the register size,
//! so that every consumer (the simulator, the microcode compiler, future
//! engines) accepts the same programs and reads them the same way.
//!
//! Integer fields are checked in full before any narrowing: an out-of-range
//! value is an error, never a valid value reached by wrapping.

use crate::complex::C64;
use crate::error::CqamError;
use crate::instruction::KernelId;
use crate::quantum_backend::KernelParams;

/// Largest accepted deviation of |d_k| from 1 in a diagonal unitary.
pub const UNIT_MODULUS_TOLERANCE: f64 = 1e-9;

/// Largest `power` of a controlled kernel: it applies U^(2^power), and
/// 2^power must fit in a `u64`.
pub const MAX_CONTROLLED_POWER: u32 = 63;

/// Number of CMEM cells, which bounds a permutation table read from CMEM.
const CMEM_CELLS: usize = 65536;

/// A kernel invocation with its parameters decoded and validated.
#[derive(Debug, Clone, PartialEq)]
pub enum KernelSpec {
    /// Reset every qubit, then H on each: the uniform superposition.
    Init,
    /// Entangle the register.
    Entangle,
    /// Quantum Fourier transform on the `count` qubits from `first`, qubit
    /// `first` the most significant; the other qubits are untouched. At
    /// least one qubit, all within the register.
    Fourier { first: u8, count: u8 },
    /// Inverse quantum Fourier transform on the `count` qubits from `first`.
    FourierInv { first: u8, count: u8 },
    /// Grover diffusion operator.
    Diffuse,
    /// One Grover iteration: flip the sign of each target, then diffuse.
    /// At least one target; each is a basis state of the register.
    GroverIter { targets: Vec<usize> },
    /// `U[k][k] = exp(i * theta * k)`.
    Rotate { theta: f64 },
    /// `U[k][k] = exp(i * |amplitude| * k)`.
    PhaseShift { amplitude: C64 },
    /// Arbitrary diagonal unitary on the k qubits from `first`, qubit
    /// `first` the most significant, 2^k the number of entries (k >= 1);
    /// the other qubits are untouched. One entry per basis state of those
    /// qubits, each of unit modulus.
    DiagonalUnitary { first: u8, diagonal: Vec<C64> },
    /// Basis permutation `|k> -> |table[k]>` on the k qubits from `first`,
    /// qubit `first` the most significant, 2^k the table's size (k >= 1);
    /// the other qubits are untouched. A bijection on the basis states of
    /// those qubits.
    Permutation { first: u8, table: Vec<usize> },
    /// A sub-kernel controlled by one qubit of the register.
    ControlledU(ControlledUSpec),
}

/// A controlled kernel: `sub`, raised to the power 2^`power`, applied to the
/// target qubits when the control qubit is |1>.
#[derive(Debug, Clone, PartialEq)]
pub struct ControlledUSpec {
    /// The control qubit, less than the register size.
    pub control: u8,
    /// Target qubits as encoded: the bottom `target_qubits` qubits of the
    /// register, or all qubits but the control when 0. See
    /// [`ControlledUSpec::target_count`].
    pub target_qubits: u8,
    /// The sub-kernel is applied 2^`power` times, `power` in
    /// 0..=[`MAX_CONTROLLED_POWER`].
    pub power: u32,
    /// The sub-kernel, decoded for a register of `target_count` qubits. Never
    /// `Init` (not unitary) or another `ControlledU`.
    pub sub: Box<KernelSpec>,
}

impl ControlledUSpec {
    /// Number of qubits the sub-kernel acts on in a register of
    /// `num_qubits` qubits.
    pub fn target_count(&self, num_qubits: u8) -> u8 {
        target_count(self.target_qubits, num_qubits)
    }
}

fn target_count(target_qubits: u8, num_qubits: u8) -> u8 {
    if target_qubits == 0 { num_qubits.saturating_sub(1) } else { target_qubits }
}

impl KernelSpec {
    /// The kernel this invocation runs.
    pub fn id(&self) -> KernelId {
        match self {
            KernelSpec::Init => KernelId::Init,
            KernelSpec::Entangle => KernelId::Entangle,
            KernelSpec::Fourier { .. } => KernelId::Fourier,
            KernelSpec::FourierInv { .. } => KernelId::FourierInv,
            KernelSpec::Diffuse => KernelId::Diffuse,
            KernelSpec::GroverIter { .. } => KernelId::GroverIter,
            KernelSpec::Rotate { .. } => KernelId::Rotate,
            KernelSpec::PhaseShift { .. } => KernelId::PhaseShift,
            KernelSpec::DiagonalUnitary { .. } => KernelId::DiagonalUnitary,
            KernelSpec::Permutation { .. } => KernelId::Permutation,
            KernelSpec::ControlledU(_) => KernelId::ControlledU,
        }
    }

    /// Decode `kernel` with `params` for a register of `num_qubits` qubits.
    ///
    /// The encodings, by parameter file:
    ///
    /// - Integer (`QKERNEL`, `param0`, `param1`, CMEM data):
    ///   - Fourier, FourierInv: `param0` is the first qubit and `param1` the
    ///     number of qubits, 0 for every qubit from the first on.
    ///   - GroverIter: `param1 == 0` marks one target, `param0`; otherwise
    ///     the data is `[count, t0, t1, ...]` and the first `count` (at least
    ///     one) are the targets.
    ///   - DiagonalUnitary: `param1` is the dimension, which must be the
    ///     register's; the data is `(re_bits, im_bits)` per entry.
    ///   - Permutation: the data is the table, one entry per basis state.
    ///   - DiagonalUnitary and Permutation with a range (`param2`, the
    ///     first qubit): `param1` is the table's size, 2^k for the k qubits
    ///     from `param2` it acts on ([`table_range`]). Other kernels take no
    ///     range.
    ///   - ControlledU: `param0` is the control qubit; the data is
    ///     `[sub_kernel, power, param_re_bits, param_im_bits, target_qubits]`,
    ///     followed by the sub-kernel's table or diagonal for those kernels.
    ///     The sub-kernel's parameters come from `param_re`/`param_im`: the
    ///     Grover target (truncated), the Rotate angle, the PhaseShift
    ///     amplitude.
    ///   - Rotate and PhaseShift take float or complex parameters only.
    /// - Float (`QKERNELF`, `param0`, `param1`): Fourier and FourierInv on
    ///   the whole register; GroverIter target `param0`
    ///   (truncated); Rotate angle `param0`; PhaseShift amplitude
    ///   `(param0, 0)`; ControlledU of Rotate(`param1`) on all other qubits,
    ///   control `param0`.
    /// - Complex (`QKERNELZ`, `z0`, `z1`): Fourier and FourierInv on the
    ///   whole register; GroverIter target `z0.re`; Rotate
    ///   angle `z0.re`; PhaseShift amplitude `z0`; ControlledU with control
    ///   `z0.re`, sub-kernel `z0.im` and sub-kernel parameter `z1`, on all
    ///   other qubits.
    ///
    /// Kernels without parameters ignore them.
    pub fn decode(
        kernel: KernelId,
        params: &KernelParams,
        num_qubits: u8,
    ) -> Result<KernelSpec, CqamError> {
        if matches!(params, KernelParams::Int { param2: Some(_), .. }) && !kernel.takes_range() {
            return Err(mismatch(
                &format!("QKERNEL/{}", kernel.name().to_uppercase()),
                "takes no range; only diag and perm do".to_string(),
            ));
        }
        if let Some(spec) = Self::parameterless(kernel) {
            return Ok(spec);
        }
        if let KernelId::Fourier | KernelId::FourierInv = kernel {
            let (first, count) = match params {
                KernelParams::Int { param0, param1, .. } => {
                    fourier_range(kernel, *param0, *param1, num_qubits)?
                }
                _ => (0, num_qubits),
            };
            return Ok(fourier(kernel, first, count));
        }
        match params {
            KernelParams::Int { param0, param1, param2, cmem_data } => {
                decode_int(kernel, *param0, *param1, *param2, cmem_data, num_qubits)
            }
            KernelParams::Float { param0, param1 } => {
                decode_float(kernel, *param0, *param1, num_qubits)
            }
            KernelParams::Complex { param0, param1 } => {
                decode_complex(kernel, *param0, *param1, num_qubits)
            }
        }
    }

    fn parameterless(kernel: KernelId) -> Option<KernelSpec> {
        match kernel {
            KernelId::Init => Some(KernelSpec::Init),
            KernelId::Entangle => Some(KernelSpec::Entangle),
            KernelId::Diffuse => Some(KernelSpec::Diffuse),
            _ => None,
        }
    }
}

/// The Fourier transform `kernel` (Fourier or FourierInv) on `count` qubits
/// from `first`.
fn fourier(kernel: KernelId, first: u8, count: u8) -> KernelSpec {
    if kernel == KernelId::FourierInv {
        KernelSpec::FourierInv { first, count }
    } else {
        KernelSpec::Fourier { first, count }
    }
}

/// The qubits a Fourier transform acts on in a register of `num_qubits`
/// qubits, as `(first, count)`: `count` qubits from `first`, or every qubit
/// from `first` on when `count` is 0.
fn fourier_range(
    kernel: KernelId,
    first: i64,
    count: i64,
    num_qubits: u8,
) -> Result<(u8, u8), CqamError> {
    let instruction = format!("QKERNEL/{}", kernel.name().to_uppercase());
    let n = i64::from(num_qubits);
    if !(0..n).contains(&first) {
        return Err(mismatch(&instruction, format!("first qubit {} out of range 0..{}", first, n)));
    }
    let available = n - first;
    let resolved = if count == 0 { available } else { count };
    if !(1..=available).contains(&resolved) {
        return Err(mismatch(
            &instruction,
            format!(
                "qubit count {} out of range 0..={} from qubit {} of {}",
                count, available, first, n
            ),
        ));
    }
    Ok((first as u8, resolved as u8))
}

/// The qubits a table kernel (`diag`, `perm`) with a range acts on in a
/// register of `num_qubits` qubits, as `(first, count)`: a table of `size`
/// = 2^`count` entries, `count` >= 1, on the `count` qubits from `first`.
pub fn table_range(
    kernel: KernelId,
    size: i64,
    first: i64,
    num_qubits: u8,
) -> Result<(u8, u8), CqamError> {
    let instruction = format!("QKERNEL/{}", kernel.name().to_uppercase());
    if size < 2 || size & (size - 1) != 0 {
        return Err(mismatch(
            &instruction,
            format!("table size {} is not a power of 2 of at least 2", size),
        ));
    }
    let count = i64::from(size.trailing_zeros());
    let n = i64::from(num_qubits);
    if !(0..n).contains(&first) || count > n - first {
        return Err(mismatch(
            &instruction,
            format!(
                "a table of {} entries acts on {} qubits; from qubit {} they leave the {}-qubit register",
                size, count, first, n
            ),
        ));
    }
    Ok((first as u8, count as u8))
}

fn decode_int(
    kernel: KernelId,
    param0: i64,
    param1: i64,
    param2: Option<i64>,
    cmem_data: &[i64],
    num_qubits: u8,
) -> Result<KernelSpec, CqamError> {
    let dim = dimension(num_qubits);
    match kernel {
        KernelId::GroverIter => {
            const INSTR: &str = "QKERNEL/GROVER_ITER";
            if param1 == 0 {
                let target = index(INSTR, "target", param0, dim)?;
                return Ok(KernelSpec::GroverIter { targets: vec![target] });
            }
            let Some((&count, listed)) = cmem_data.split_first() else {
                return Err(mismatch(INSTR, "multi-target mode requires cmem_data".to_string()));
            };
            if count < 1 || count as u64 > listed.len() as u64 {
                return Err(mismatch(
                    INSTR,
                    format!(
                        "target count {} out of range 1..={} (targets supplied)",
                        count,
                        listed.len()
                    ),
                ));
            }
            let targets = listed[..count as usize]
                .iter()
                .map(|&t| index(INSTR, "target", t, dim))
                .collect::<Result<_, _>>()?;
            Ok(KernelSpec::GroverIter { targets })
        }
        KernelId::DiagonalUnitary => {
            const INSTR: &str = "QKERNEL/DIAGONAL_UNITARY";
            let (first, count) = match param2 {
                Some(first) => table_range(kernel, param1, first, num_qubits)?,
                None if param1 != dim as i64 => {
                    return Err(mismatch(
                        INSTR,
                        format!("dim_reg={} but Q[src] dimension={}", param1, dim),
                    ));
                }
                None => (0, num_qubits),
            };
            let diagonal = diagonal(INSTR, cmem_data, dimension(count))?;
            Ok(KernelSpec::DiagonalUnitary { first, diagonal })
        }
        KernelId::Permutation => {
            const INSTR: &str = "QKERNEL/PERMUTATION";
            let (first, count) = match param2 {
                Some(first) => table_range(kernel, param1, first, num_qubits)?,
                None => (0, num_qubits),
            };
            let size = dimension(count);
            if size > CMEM_CELLS {
                return Err(mismatch(
                    INSTR,
                    format!(
                        "permutation table needs {} entries but CMEM has only {} cells",
                        size, CMEM_CELLS
                    ),
                ));
            }
            Ok(KernelSpec::Permutation { first, table: permutation(INSTR, cmem_data, size)? })
        }
        KernelId::ControlledU => {
            const INSTR: &str = "QKERNEL/CONTROLLED_U";
            require(INSTR, cmem_data, 5)?;
            let control =
                u8::try_from(param0).ok().filter(|&c| c < num_qubits).ok_or_else(|| {
                    CqamError::AddressOutOfRange { instruction: INSTR.to_string(), address: param0 }
                })?;
            let sub_id = u8::try_from(cmem_data[0])
                .ok()
                .and_then(|id| KernelId::try_from(id).ok())
                .ok_or_else(|| {
                    mismatch(INSTR, format!("sub-kernel id {} is not a kernel", cmem_data[0]))
                })?;
            let power = u32::try_from(cmem_data[1])
                .ok()
                .filter(|&p| p <= MAX_CONTROLLED_POWER)
                .ok_or_else(|| {
                    mismatch(
                        INSTR,
                        format!("power {} out of range 0..={}", cmem_data[1], MAX_CONTROLLED_POWER),
                    )
                })?;
            let param =
                C64(f64::from_bits(cmem_data[2] as u64), f64::from_bits(cmem_data[3] as u64));
            let target_qubits =
                index(INSTR, "target_qubits", cmem_data[4], num_qubits as usize)? as u8;
            let sub = decode_controlled_sub(
                INSTR,
                sub_id,
                param,
                &cmem_data[5..],
                target_count(target_qubits, num_qubits),
            )?;
            Ok(KernelSpec::ControlledU(ControlledUSpec {
                control,
                target_qubits,
                power,
                sub: Box::new(sub),
            }))
        }
        _ => Err(CqamError::UnknownKernel(format!(
            "Kernel {} not supported in QKERNEL (integer context); use QKERNELF or QKERNELZ",
            kernel
        ))),
    }
}

fn decode_float(
    kernel: KernelId,
    param0: f64,
    param1: f64,
    num_qubits: u8,
) -> Result<KernelSpec, CqamError> {
    match kernel {
        KernelId::GroverIter => Ok(KernelSpec::GroverIter {
            targets: vec![index_f64(
                "QKERNELF/GROVER_ITER",
                "target",
                param0,
                dimension(num_qubits),
            )?],
        }),
        KernelId::Rotate => Ok(KernelSpec::Rotate { theta: param0 }),
        KernelId::PhaseShift => Ok(KernelSpec::PhaseShift { amplitude: C64(param0, 0.0) }),
        KernelId::ControlledU => {
            let control = control_f64("QKERNELF/CONTROLLED_U", param0, num_qubits)?;
            Ok(KernelSpec::ControlledU(ControlledUSpec {
                control,
                target_qubits: 0,
                power: 0,
                sub: Box::new(KernelSpec::Rotate { theta: param1 }),
            }))
        }
        _ => Err(CqamError::UnknownKernel(format!("Unknown kernel ID: {}", kernel))),
    }
}

fn decode_complex(
    kernel: KernelId,
    param0: C64,
    param1: C64,
    num_qubits: u8,
) -> Result<KernelSpec, CqamError> {
    match kernel {
        KernelId::GroverIter => Ok(KernelSpec::GroverIter {
            targets: vec![index_f64(
                "QKERNELZ/GROVER_ITER",
                "target",
                param0.0,
                dimension(num_qubits),
            )?],
        }),
        KernelId::Rotate => Ok(KernelSpec::Rotate { theta: param0.0 }),
        KernelId::PhaseShift => Ok(KernelSpec::PhaseShift { amplitude: param0 }),
        KernelId::ControlledU => {
            const INSTR: &str = "QKERNELZ/CONTROLLED_U";
            let control = control_f64(INSTR, param0.0, num_qubits)?;
            let sub_raw = index_f64(INSTR, "sub-kernel id", param0.1, 256)? as u8;
            let sub_id = KernelId::try_from(sub_raw)?;
            let sub =
                decode_controlled_sub(INSTR, sub_id, param1, &[], target_count(0, num_qubits))?;
            Ok(KernelSpec::ControlledU(ControlledUSpec {
                control,
                target_qubits: 0,
                power: 0,
                sub: Box::new(sub),
            }))
        }
        _ => Err(CqamError::UnknownKernel(format!("Unknown kernel ID: {}", kernel))),
    }
}

/// The sub-kernel of a controlled kernel, on `targets` qubits. `param` is
/// its scalar parameter; `data` the table or diagonal of the kernels that
/// read one.
fn decode_controlled_sub(
    instruction: &str,
    sub: KernelId,
    param: C64,
    data: &[i64],
    targets: u8,
) -> Result<KernelSpec, CqamError> {
    let dim = dimension(targets);
    match sub {
        KernelId::Init => Err(mismatch(
            instruction,
            "INIT is not unitary (it ignores its input state) and cannot be controlled".to_string(),
        )),
        KernelId::ControlledU => {
            Err(mismatch(instruction, "a controlled kernel cannot control another".to_string()))
        }
        KernelId::Entangle => Ok(KernelSpec::Entangle),
        KernelId::Fourier | KernelId::FourierInv => Ok(fourier(sub, 0, targets)),
        KernelId::Diffuse => Ok(KernelSpec::Diffuse),
        KernelId::GroverIter => Ok(KernelSpec::GroverIter {
            targets: vec![index_f64(instruction, "Grover target", param.0, dim)?],
        }),
        KernelId::Rotate => Ok(KernelSpec::Rotate { theta: param.0 }),
        KernelId::PhaseShift => Ok(KernelSpec::PhaseShift { amplitude: param }),
        KernelId::DiagonalUnitary => Ok(KernelSpec::DiagonalUnitary {
            first: 0,
            diagonal: diagonal(instruction, data, dim)?,
        }),
        KernelId::Permutation => {
            Ok(KernelSpec::Permutation { first: 0, table: permutation(instruction, data, dim)? })
        }
    }
}

/// Number of basis states of a `num_qubits`-qubit register.
fn dimension(num_qubits: u8) -> usize {
    1usize.checked_shl(num_qubits as u32).unwrap_or(usize::MAX)
}

fn mismatch(instruction: &str, detail: String) -> CqamError {
    CqamError::TypeMismatch { instruction: instruction.to_string(), detail }
}

/// Fail unless `data` holds at least `needed` values.
fn require(instruction: &str, data: &[i64], needed: usize) -> Result<(), CqamError> {
    if data.len() < needed {
        return Err(mismatch(
            instruction,
            format!("needs {} CMEM values, got {}", needed, data.len()),
        ));
    }
    Ok(())
}

/// An integer argument as an index in `0..limit`. Checks the full value, so
/// out-of-range values cannot alias valid ones through a narrowing cast.
fn index(instruction: &str, what: &str, value: i64, limit: usize) -> Result<usize, CqamError> {
    match usize::try_from(value) {
        Ok(v) if v < limit => Ok(v),
        _ => Err(mismatch(instruction, format!("{} {} out of range 0..{}", what, value, limit))),
    }
}

/// A float argument as an index in `0..limit`, truncated toward zero; NaN,
/// negative and too large values are errors.
fn index_f64(instruction: &str, what: &str, value: f64, limit: usize) -> Result<usize, CqamError> {
    if value >= 0.0 && value < limit as f64 {
        Ok(value as usize)
    } else {
        Err(mismatch(instruction, format!("{} {} out of range 0..{}", what, value, limit)))
    }
}

/// A float control qubit, truncated toward zero, as for the integer
/// encoding: an address outside the register is `AddressOutOfRange`, a NaN
/// or infinite value a type error.
fn control_f64(instruction: &str, value: f64, num_qubits: u8) -> Result<u8, CqamError> {
    if !value.is_finite() {
        return Err(mismatch(instruction, format!("control qubit {} is not a number", value)));
    }
    if value >= 0.0 && value < num_qubits as f64 {
        Ok(value as u8)
    } else {
        Err(CqamError::AddressOutOfRange {
            instruction: instruction.to_string(),
            address: value as i64,
        })
    }
}

/// `dim` complex entries stored as `(re_bits, im_bits)` pairs, each of unit
/// modulus.
fn diagonal(instruction: &str, data: &[i64], dim: usize) -> Result<Vec<C64>, CqamError> {
    require(instruction, data, dim.saturating_mul(2))?;
    let diagonal: Vec<C64> = data[..2 * dim]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&[re, im]| C64(f64::from_bits(re as u64), f64::from_bits(im as u64)))
        .collect();
    check_unit_modulus(instruction, &diagonal)?;
    Ok(diagonal)
}

/// Fail unless every entry of a diagonal unitary has modulus 1 (within
/// [`UNIT_MODULUS_TOLERANCE`]); NaN entries fail too.
pub fn check_unit_modulus(instruction: &str, diagonal: &[C64]) -> Result<(), CqamError> {
    for (k, d) in diagonal.iter().enumerate() {
        let modulus = d.norm();
        let unit = (modulus - 1.0).abs() <= UNIT_MODULUS_TOLERANCE;
        if !unit {
            return Err(mismatch(
                instruction,
                format!("entry {} = ({}, {}) has modulus {}, not 1", k, d.0, d.1, modulus),
            ));
        }
    }
    Ok(())
}

/// The first `dim` values of `data` as a permutation of `0..dim`.
fn permutation(instruction: &str, data: &[i64], dim: usize) -> Result<Vec<usize>, CqamError> {
    require(instruction, data, dim)?;
    let table: Vec<usize> = data[..dim]
        .iter()
        .enumerate()
        .map(|(k, &v)| match usize::try_from(v) {
            Ok(v) if v < dim => Ok(v),
            _ => Err(mismatch(
                instruction,
                format!("permutation entry {}={} out of range 0..{}", k, v, dim),
            )),
        })
        .collect::<Result<_, _>>()?;
    check_permutation(instruction, &table)?;
    Ok(table)
}

/// Fail unless `table` is a bijection on `0..table.len()`.
pub fn check_permutation(instruction: &str, table: &[usize]) -> Result<(), CqamError> {
    let dim = table.len();
    let mut seen = vec![false; dim];
    for (k, &v) in table.iter().enumerate() {
        if v >= dim {
            return Err(mismatch(
                instruction,
                format!("permutation entry {}={} out of range 0..{}", k, v, dim),
            ));
        }
        if std::mem::replace(&mut seen[v], true) {
            return Err(mismatch(
                instruction,
                format!(
                    "permutation entry {} appears more than once (duplicate at index {})",
                    v, k
                ),
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn int(param0: i64, param1: i64, cmem_data: Vec<i64>) -> KernelParams {
        KernelParams::Int { param0, param1, param2: None, cmem_data }
    }

    fn bits(x: f64) -> i64 {
        x.to_bits() as i64
    }

    #[test]
    fn parameterless_kernels_ignore_their_parameters() {
        for (id, spec) in [
            (KernelId::Init, KernelSpec::Init),
            (KernelId::Entangle, KernelSpec::Entangle),
            (KernelId::Diffuse, KernelSpec::Diffuse),
        ] {
            let params = KernelParams::Float { param0: f64::NAN, param1: -1.0 };
            assert_eq!(KernelSpec::decode(id, &params, 3).unwrap(), spec);
            assert_eq!(spec.id(), id);
        }
    }

    #[test]
    fn fourier_ranges() {
        let decode = |id, p| KernelSpec::decode(id, &p, 4);
        let fourier = |first, count| KernelSpec::Fourier { first, count };
        // A count of 0 reaches the last qubit.
        assert_eq!(decode(KernelId::Fourier, int(0, 0, vec![])).unwrap(), fourier(0, 4));
        assert_eq!(decode(KernelId::Fourier, int(1, 0, vec![])).unwrap(), fourier(1, 3));
        assert_eq!(decode(KernelId::Fourier, int(1, 2, vec![])).unwrap(), fourier(1, 2));
        assert_eq!(decode(KernelId::Fourier, int(3, 1, vec![])).unwrap(), fourier(3, 1));
        assert_eq!(
            decode(KernelId::FourierInv, int(2, 2, vec![])).unwrap(),
            KernelSpec::FourierInv { first: 2, count: 2 }
        );
        for (first, count) in [(4, 0), (-1, 0), (0, 5), (2, 3), (1, -1), (0, i64::MAX), (256, 0)] {
            assert!(
                decode(KernelId::Fourier, int(first, count, vec![])).is_err(),
                "{first}, {count}"
            );
        }
        // QKERNELF and QKERNELZ transform the whole register.
        let float = KernelParams::Float { param0: 2.0, param1: 1.0 };
        assert_eq!(decode(KernelId::Fourier, float).unwrap(), fourier(0, 4));
        assert_eq!(KernelSpec::Fourier { first: 1, count: 2 }.id(), KernelId::Fourier);
    }

    #[test]
    fn grover_targets() {
        let decode = |p| KernelSpec::decode(KernelId::GroverIter, &p, 3);
        assert_eq!(decode(int(5, 0, vec![])).unwrap(), KernelSpec::GroverIter { targets: vec![5] });
        assert!(decode(int(8, 0, vec![])).is_err());
        assert!(decode(int(-1, 0, vec![])).is_err());
        // Multi-target: [count, targets...]; only `count` of them count.
        assert_eq!(
            decode(int(0, 100, vec![2, 5, 6, 7])).unwrap(),
            KernelSpec::GroverIter { targets: vec![5, 6] }
        );
        assert!(decode(int(0, 100, vec![])).is_err());
        assert!(decode(int(0, 100, vec![0, 5])).is_err());
        assert!(decode(int(0, 100, vec![3, 5, 6])).is_err());
        assert!(decode(int(0, 100, vec![1, 8])).is_err());
        // Float and complex: truncated, range-checked.
        let f = KernelParams::Float { param0: 6.9, param1: 0.0 };
        assert_eq!(decode(f).unwrap(), KernelSpec::GroverIter { targets: vec![6] });
        for bad in [f64::NAN, -0.5, 8.0] {
            assert!(decode(KernelParams::Float { param0: bad, param1: 0.0 }).is_err());
        }
        let z = KernelParams::Complex { param0: C64(3.0, 9.0), param1: C64::ZERO };
        assert_eq!(decode(z).unwrap(), KernelSpec::GroverIter { targets: vec![3] });
    }

    #[test]
    fn rotate_and_phase_shift_take_float_or_complex_parameters() {
        let f = KernelParams::Float { param0: 0.25, param1: 9.0 };
        let z = KernelParams::Complex { param0: C64(0.5, 0.75), param1: C64::ONE };
        assert_eq!(
            KernelSpec::decode(KernelId::Rotate, &f, 2).unwrap(),
            KernelSpec::Rotate { theta: 0.25 }
        );
        assert_eq!(
            KernelSpec::decode(KernelId::Rotate, &z, 2).unwrap(),
            KernelSpec::Rotate { theta: 0.5 }
        );
        assert_eq!(
            KernelSpec::decode(KernelId::PhaseShift, &f, 2).unwrap(),
            KernelSpec::PhaseShift { amplitude: C64(0.25, 0.0) }
        );
        assert_eq!(
            KernelSpec::decode(KernelId::PhaseShift, &z, 2).unwrap(),
            KernelSpec::PhaseShift { amplitude: C64(0.5, 0.75) }
        );
        for id in [KernelId::Rotate, KernelId::PhaseShift] {
            assert!(matches!(
                KernelSpec::decode(id, &int(1, 0, vec![]), 2),
                Err(CqamError::UnknownKernel(_))
            ));
        }
    }

    #[test]
    fn diagonal_unitary() {
        let i = C64(0.0, 1.0);
        let data = vec![bits(1.0), bits(0.0), bits(i.0), bits(i.1)];
        assert_eq!(
            KernelSpec::decode(KernelId::DiagonalUnitary, &int(0, 2, data.clone()), 1).unwrap(),
            KernelSpec::DiagonalUnitary { first: 0, diagonal: vec![C64::ONE, i] }
        );
        // The dimension must be the register's, the data complete, the
        // entries of unit modulus.
        assert!(
            KernelSpec::decode(KernelId::DiagonalUnitary, &int(0, 4, data.clone()), 1).is_err()
        );
        assert!(
            KernelSpec::decode(KernelId::DiagonalUnitary, &int(0, 2, data[..3].to_vec()), 1)
                .is_err()
        );
        let half = vec![bits(0.5), bits(0.0), bits(1.0), bits(0.0)];
        assert!(KernelSpec::decode(KernelId::DiagonalUnitary, &int(0, 2, half), 1).is_err());
        let nan = vec![bits(f64::NAN), bits(0.0), bits(1.0), bits(0.0)];
        assert!(KernelSpec::decode(KernelId::DiagonalUnitary, &int(0, 2, nan), 1).is_err());
    }

    #[test]
    fn permutation_tables_must_be_bijections() {
        let decode = |data| KernelSpec::decode(KernelId::Permutation, &int(0, 0, data), 2);
        assert_eq!(
            decode(vec![1, 2, 3, 0]).unwrap(),
            KernelSpec::Permutation { first: 0, table: vec![1, 2, 3, 0] }
        );
        assert!(decode(vec![1, 2, 3]).is_err(), "short");
        assert!(decode(vec![1, 1, 2, 3]).is_err(), "duplicate");
        assert!(decode(vec![0, 1, 2, 4]).is_err(), "out of range");
        assert!(decode(vec![0, 1, 2, -1]).is_err(), "negative");
        // -2^64 + 3 must not wrap to 3.
        assert!(decode(vec![0, 1, 2, i64::MIN + 3]).is_err());
    }

    fn cu(control: i64, data: Vec<i64>, n: u8) -> Result<KernelSpec, CqamError> {
        KernelSpec::decode(KernelId::ControlledU, &int(control, 300, data), n)
    }

    #[test]
    fn controlled_u_integer_encoding() {
        let rotate = KernelId::Rotate as i64;
        let spec = cu(0, vec![rotate, 3, bits(0.5), bits(0.0), 2], 3).unwrap();
        assert_eq!(
            spec,
            KernelSpec::ControlledU(ControlledUSpec {
                control: 0,
                target_qubits: 2,
                power: 3,
                sub: Box::new(KernelSpec::Rotate { theta: 0.5 }),
            })
        );
        let KernelSpec::ControlledU(c) = spec else { unreachable!() };
        assert_eq!(c.target_count(3), 2);
        // target_qubits 0: every qubit but the control.
        let KernelSpec::ControlledU(all) =
            cu(0, vec![rotate, 0, bits(0.5), bits(0.0), 0], 4).unwrap()
        else {
            unreachable!()
        };
        assert_eq!(all.target_count(4), 3);
    }

    #[test]
    fn controlled_u_rejects_values_that_used_to_wrap() {
        let rotate = KernelId::Rotate as i64;
        let ok = vec![rotate, 0, bits(0.5), bits(0.0), 0];
        assert!(cu(0, ok.clone(), 3).is_ok());
        // A control qubit outside the register, or one that wraps to 0.
        assert!(matches!(cu(3, ok.clone(), 3), Err(CqamError::AddressOutOfRange { .. })));
        assert!(cu(256, ok.clone(), 3).is_err());
        // A sub-kernel id that wraps to Fourier (256 + 2).
        let mut wraps = ok.clone();
        wraps[0] = 256 + KernelId::Fourier as i64;
        assert!(cu(0, wraps, 3).is_err());
        // Power out of 0..=63, and one that wraps into it.
        for power in [-1, 64, (1 << 32) + 1] {
            let mut p = ok.clone();
            p[1] = power;
            assert!(cu(0, p, 3).is_err(), "power {}", power);
        }
        // target_qubits outside the register, or wrapping to 2.
        for t in [3, 256 + 2, -1] {
            let mut p = ok.clone();
            p[4] = t;
            assert!(cu(0, p, 3).is_err(), "target_qubits {}", t);
        }
        assert!(cu(0, ok[..4].to_vec(), 3).is_err(), "short block");
    }

    #[test]
    fn controlled_u_sub_kernels() {
        // INIT is not unitary; a controlled kernel cannot control another.
        for sub in [KernelId::Init, KernelId::ControlledU] {
            assert!(cu(0, vec![sub as i64, 0, 0, 0, 0], 3).is_err());
        }
        // Grover target from param_re, truncated, within the 2 target qubits.
        let grover = KernelId::GroverIter as i64;
        let KernelSpec::ControlledU(c) = cu(0, vec![grover, 0, bits(3.7), 0, 0], 3).unwrap() else {
            unreachable!()
        };
        assert_eq!(*c.sub, KernelSpec::GroverIter { targets: vec![3] });
        assert!(cu(0, vec![grover, 0, bits(4.0), 0, 0], 3).is_err());
        assert!(cu(0, vec![grover, 0, bits(f64::NAN), 0, 0], 3).is_err());
        // PhaseShift takes both parts.
        let phase = KernelId::PhaseShift as i64;
        let KernelSpec::ControlledU(c) =
            cu(0, vec![phase, 0, bits(0.25), bits(0.5), 0], 2).unwrap()
        else {
            unreachable!()
        };
        assert_eq!(*c.sub, KernelSpec::PhaseShift { amplitude: C64(0.25, 0.5) });
        // A table follows the block, sized by the target qubits.
        let perm = KernelId::Permutation as i64;
        let KernelSpec::ControlledU(c) = cu(0, vec![perm, 0, 0, 0, 1, 1, 0], 3).unwrap() else {
            unreachable!()
        };
        assert_eq!(*c.sub, KernelSpec::Permutation { first: 0, table: vec![1, 0] });
        assert!(cu(0, vec![perm, 0, 0, 0, 1, 1], 3).is_err(), "table too short");
        assert!(cu(0, vec![perm, 0, 0, 0, 1, 1, 1], 3).is_err(), "not a bijection");
        let diag = KernelId::DiagonalUnitary as i64;
        let one = [bits(1.0), bits(0.0)];
        let data = [&[diag, 0, 0, 0, 1][..], &one, &one].concat();
        assert!(cu(0, data.clone(), 3).is_ok());
        assert!(cu(0, data[..8].to_vec(), 3).is_err(), "diagonal too short");
    }

    #[test]
    fn controlled_u_float_and_complex_encodings() {
        let f = KernelParams::Float { param0: 1.0, param1: 0.75 };
        assert_eq!(
            KernelSpec::decode(KernelId::ControlledU, &f, 3).unwrap(),
            KernelSpec::ControlledU(ControlledUSpec {
                control: 1,
                target_qubits: 0,
                power: 0,
                sub: Box::new(KernelSpec::Rotate { theta: 0.75 }),
            })
        );
        // The control used to go through `as u8`: NaN became 0, 300.0 became 255.
        for bad in [-1.0, 3.0, 300.0] {
            let f = KernelParams::Float { param0: bad, param1: 0.75 };
            assert!(
                matches!(
                    KernelSpec::decode(KernelId::ControlledU, &f, 3),
                    Err(CqamError::AddressOutOfRange { .. })
                ),
                "{}",
                bad
            );
        }
        for bad in [f64::NAN, f64::INFINITY] {
            let f = KernelParams::Float { param0: bad, param1: 0.75 };
            assert!(KernelSpec::decode(KernelId::ControlledU, &f, 3).is_err(), "{}", bad);
        }
        let phase = KernelId::PhaseShift as u8 as f64;
        let z = KernelParams::Complex { param0: C64(2.0, phase), param1: C64(0.5, 0.25) };
        assert_eq!(
            KernelSpec::decode(KernelId::ControlledU, &z, 3).unwrap(),
            KernelSpec::ControlledU(ControlledUSpec {
                control: 2,
                target_qubits: 0,
                power: 0,
                sub: Box::new(KernelSpec::PhaseShift { amplitude: C64(0.5, 0.25) }),
            })
        );
        // Sub-kernel ids: not a kernel, wrapping, or needing CMEM data.
        for sub in [-1.0, 256.0 + 2.0, 42.0, KernelId::Permutation as u8 as f64] {
            let z = KernelParams::Complex { param0: C64(0.0, sub), param1: C64::ZERO };
            assert!(KernelSpec::decode(KernelId::ControlledU, &z, 3).is_err(), "{}", sub);
        }
    }
}
