//! Structure tracking: what the program alone says about each register.
//!
//! For each live register the VM keeps, from the instructions applied to
//! it and their operands (never from its state, so the same on every
//! backend):
//!
//! - **blocks**, a partition of its qubits such that no two blocks are
//!   entangled: `zero`, `uniform` and the `init` kernel give one block per
//!   qubit, `bell` and `ghz` join the qubits they entangle, one-qubit gates
//!   (and `qpreps`, a U3 per qubit) change no block, a two-qubit gate joins its
//!   qubits' blocks (unless one is in a known basis state, so the gate
//!   acts on the other alone), a kernel joins the qubits it mixes, and a
//!   measurement or reset of a qubit gives it a block of its own. The
//!   blocks may be coarser than the state's (two gates that undo each
//!   other still join), never finer.
//! - **known qubits**, in a computational basis state whose value the
//!   program determines, and their values: `zero` prepares them, `qflip`
//!   flips them, diagonal operations keep them, `qreset` sets one to 0; any
//!   other operation on a qubit forgets it. A measured qubit is in a basis
//!   state, but its value is the outcome, not the program's, so it is not
//!   known.
//!
//! `qinfo` reads them ([`Structure::block_mask`], [`Structure::known`],
//! [`Structure::values`]); a value computed from a mid-circuit outcome
//! (a mask, a qubit index) taints the register's structure with the
//! outcome's tag, which `qinfo`'s result carries, unless the change does
//! not depend on it: a Z (`qphase`) changes no structure, and a gate the
//! device conditions on outcomes forgets its targets whatever they are.
//!
//! `qptrace` uses the blocks: a trace whose kept and dropped qubits share
//! no block is certified lossless (a pure register stays pure). The
//! hardware-gap report counts the traces and the certified ones, and on the
//! simulator how many of the others were lossless after all, which is
//! where the tracking is coarser than the state.

use std::collections::HashMap;

use cqam_core::instruction::{DistId, Instruction, KernelId, RotAxis};
use cqam_core::kernel_spec::table_range;
use cqam_core::quantum_backend::{QRegHandle, QuantumBackend};
use cqam_core::tag::MeasTag;

use crate::context::ExecutionContext;
use crate::deferred;
use crate::frame::FrameStats;

/// One register's structure (see the module documentation).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Structure {
    /// `block[q]`: the least qubit of q's block.
    block: Vec<u8>,
    /// Bit q: qubit q is in a known basis state (qubits 0..64 only).
    known: u64,
    /// Bit q: that state, for known qubits; 0 elsewhere.
    values: u64,
    /// The join of the tags of every value that shaped it.
    tag: MeasTag,
    /// Its Pauli frame (see [`crate::frame`]).
    frame: Frame,
}

/// A register's Pauli frame: the Paulis X^x Z^z (bit q: qubit q) pending on
/// its state. The program's state is the frame applied to the register's.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Frame {
    /// The qubits an X is pending on.
    pub x: u64,
    /// The qubits a Z is pending on.
    pub z: u64,
    /// The qubits whose x bit may depend on a mid-circuit outcome: what
    /// it is on another run, or on a QPU (where the outcome is not known
    /// while the circuit runs), is not what it is here.
    pub dep_x: u64,
    /// The same for the z bits.
    pub dep_z: u64,
    /// The join of the tags of the outcomes they depend on.
    pub tag: MeasTag,
}

/// The mask `m` with bits `a` and `b` exchanged.
fn exchange(m: u64, a: u8, b: u8) -> u64 {
    let (ba, bb) = (m & bit(a) != 0, m & bit(b) != 0);
    (m & !(bit(a) | bit(b))) | if ba { bit(b) } else { 0 } | if bb { bit(a) } else { 0 }
}

/// Copy bit `from` of `m` into bit `to` (OR).
fn spread(m: u64, from: u8, to: u8) -> u64 {
    if m & bit(from) != 0 { m | bit(to) } else { m }
}

impl Frame {
    /// The tag a value computed from the x bits of `mask` owes.
    pub fn tag_of_x(&self, mask: u64) -> MeasTag {
        if self.dep_x & mask != 0 { self.tag } else { MeasTag::NONE }
    }

    /// The Paulis on the qubits of `x` and `z` are gone (applied, or made
    /// irrelevant): their bits are 0 on every run.
    pub fn clear(&mut self, x: u64, z: u64) {
        self.x &= !x;
        self.z &= !z;
        self.dep_x &= !x;
        self.dep_z &= !z;
        if self.dep_x == 0 && self.dep_z == 0 {
            self.tag = MeasTag::NONE;
        }
    }

    /// H on the qubits of `mask`: X and Z exchange.
    fn hadamard(&mut self, mask: u64) {
        let swap = |x: &mut u64, z: &mut u64| {
            let (xm, zm) = (*x & mask, *z & mask);
            *x = (*x & !mask) | zm;
            *z = (*z & !mask) | xm;
        };
        swap(&mut self.x, &mut self.z);
        swap(&mut self.dep_x, &mut self.dep_z);
    }

    /// CNOT from `c` to `t`: X_c becomes X_c X_t, Z_t becomes Z_c Z_t.
    fn cnot(&mut self, c: u8, t: u8) {
        if self.x & bit(c) != 0 {
            self.x ^= bit(t);
        }
        if self.z & bit(t) != 0 {
            self.z ^= bit(c);
        }
        self.dep_x = spread(self.dep_x, c, t);
        self.dep_z = spread(self.dep_z, t, c);
    }

    /// CZ on `a` and `b`: X_a becomes X_a Z_b, and X_b X_b Z_a.
    fn cz(&mut self, a: u8, b: u8) {
        if self.x & bit(a) != 0 {
            self.z ^= bit(b);
        }
        if self.x & bit(b) != 0 {
            self.z ^= bit(a);
        }
        if self.dep_x & bit(a) != 0 {
            self.dep_z |= bit(b);
        }
        if self.dep_x & bit(b) != 0 {
            self.dep_z |= bit(a);
        }
    }

    /// Exchange qubits `a` and `b`.
    fn swap(&mut self, a: u8, b: u8) {
        self.x = exchange(self.x, a, b);
        self.z = exchange(self.z, a, b);
        self.dep_x = exchange(self.dep_x, a, b);
        self.dep_z = exchange(self.dep_z, a, b);
    }

    /// `qframe`: X^x Z^z recorded; if the masks owe outcomes (`tag`), any
    /// bit of the `n` qubits may depend on them.
    fn record(&mut self, x: u64, z: u64, tag: MeasTag, n: u8) {
        self.x ^= x;
        self.z ^= z;
        if tag.is_measured() {
            self.dep_x |= range(0, n);
            self.dep_z |= range(0, n);
            self.tag = self.tag.join(tag);
        }
    }
}

/// Bit `q` of a 64-bit mask, or 0 past it.
fn bit(q: u8) -> u64 {
    1u64.checked_shl(u32::from(q)).unwrap_or(0)
}

impl Structure {
    /// `n` qubits in a product state, none known.
    pub fn product(n: u8) -> Self {
        Self {
            block: (0..n).collect(),
            known: 0,
            values: 0,
            tag: MeasTag::NONE,
            frame: Frame::default(),
        }
    }

    /// `n` qubits that may all be entangled, none known: what is assumed
    /// of a register whose history is not known.
    pub fn opaque(n: u8) -> Self {
        Self {
            block: vec![0; usize::from(n)],
            known: 0,
            values: 0,
            tag: MeasTag::NONE,
            frame: Frame::default(),
        }
    }

    /// The structure of `dist` prepared on `n` qubits.
    pub fn prepared(dist: DistId, n: u8) -> Self {
        let mut s = Self::product(n);
        match dist {
            DistId::Zero => s.known = (0..n).fold(0, |m, q| m | bit(q)),
            DistId::Uniform => {}
            DistId::Bell => {
                s.join([0, 1]);
                s.known = (2..n).fold(0, |m, q| m | bit(q));
            }
            DistId::Ghz => s.join(0..n),
        }
        s
    }

    /// The number of qubits.
    pub fn num_qubits(&self) -> u8 {
        self.block.len() as u8
    }

    /// The qubits in `q`'s block, as a mask (qubits 0..64), or `None` if
    /// `q` is not a qubit of the register.
    pub fn block_mask(&self, q: u8) -> Option<u64> {
        let b = *self.block.get(usize::from(q))?;
        Some(self.block.iter().zip(0u8..).filter(|&(&r, _)| r == b).fold(0, |m, (_, p)| m | bit(p)))
    }

    /// The qubits in a known basis state, as a mask.
    pub fn known(&self) -> u64 {
        self.known
    }

    /// The values of the known qubits, as a mask.
    pub fn values(&self) -> u64 {
        self.values
    }

    /// The join of the tags of the values that shaped it.
    pub fn tag(&self) -> MeasTag {
        self.tag
    }

    /// Its Pauli frame.
    pub fn frame(&self) -> Frame {
        self.frame
    }

    /// Apply the frame's Paulis on the qubits of `x` and `z` to the state:
    /// an X flips a known value; none is pending there any more.
    pub(crate) fn flush(&mut self, x: u64, z: u64) {
        self.values ^= x & self.frame.x & self.known;
        self.frame.clear(x, z);
    }

    fn is_known(&self, q: u8) -> bool {
        self.known & bit(q) != 0
    }

    /// Join the blocks of `qubits` into one.
    fn join(&mut self, qubits: impl IntoIterator<Item = u8>) {
        let roots: Vec<u8> =
            qubits.into_iter().filter_map(|q| self.block.get(usize::from(q)).copied()).collect();
        let Some(&least) = roots.iter().min() else { return };
        for r in self.block.iter_mut() {
            if roots.contains(r) {
                *r = least;
            }
        }
    }

    /// Give `q` a block of its own; the rest of its block stays together.
    fn split(&mut self, q: u8) {
        let Some(&root) = self.block.get(usize::from(q)) else { return };
        let rest = (0..self.num_qubits()).filter(|&p| p != q && self.block[usize::from(p)] == root);
        let rest_root = rest.clone().min();
        if let Some(rest_root) = rest_root {
            for p in rest.collect::<Vec<_>>() {
                self.block[usize::from(p)] = rest_root;
            }
        }
        self.block[usize::from(q)] = q;
    }

    /// Forget the values of the qubits in `mask`.
    fn forget(&mut self, mask: u64) {
        self.known &= !mask;
        self.values &= !mask;
    }

    /// Qubit `q` is in basis state `value`.
    fn set(&mut self, q: u8, value: bool) {
        self.known |= bit(q);
        self.values = (self.values & !bit(q)) | if value { bit(q) } else { 0 };
    }

    /// Exchange qubits `a` and `b`.
    fn swap(&mut self, a: u8, b: u8) {
        let n = self.block.len();
        if usize::from(a) >= n || usize::from(b) >= n {
            return;
        }
        // Qubit p moves to pos(p) (an involution); each block's new
        // representative is the least position its members move to.
        let pos = |p: usize| match p {
            p if p == usize::from(a) => usize::from(b),
            p if p == usize::from(b) => usize::from(a),
            p => p,
        };
        let mut root = vec![u8::MAX; n];
        for p in 0..n {
            let r = usize::from(self.block[p]);
            root[r] = root[r].min(pos(p) as u8);
        }
        self.block = (0..n).map(|np| root[usize::from(self.block[pos(np)])]).collect();
        let (ka, kb) = (self.is_known(a), self.is_known(b));
        let (va, vb) = (self.values & bit(a) != 0, self.values & bit(b) != 0);
        self.forget(bit(a) | bit(b));
        if kb {
            self.set(a, vb);
        }
        if ka {
            self.set(b, va);
        }
        self.frame.swap(a, b);
    }

    /// The structure of `self` (x) `other`: the blocks side by side.
    fn tensor(&self, other: &Structure) -> Structure {
        let n = self.num_qubits();
        let mut block = self.block.clone();
        block.extend(other.block.iter().map(|&r| r + n));
        let shift = |m: u64| m.checked_shl(u32::from(n)).unwrap_or(0);
        Structure {
            block,
            known: self.known | shift(other.known),
            values: self.values | shift(other.values),
            tag: self.tag.join(other.tag),
            frame: Frame {
                x: self.frame.x | shift(other.frame.x),
                z: self.frame.z | shift(other.frame.z),
                dep_x: self.frame.dep_x | shift(other.frame.dep_x),
                dep_z: self.frame.dep_z | shift(other.frame.dep_z),
                tag: self.frame.tag.join(other.frame.tag),
            },
        }
    }

    /// The structure of the first `k` qubits after the rest are traced
    /// out, and whether the trace is certified lossless: no block holds
    /// both a kept and a dropped qubit.
    fn restrict(&self, k: u8) -> (Structure, bool) {
        let k = k.min(self.num_qubits());
        let certified = self.block[usize::from(k)..].iter().all(|&r| r >= k);
        let keep = (0..k).fold(0, |m, q| m | bit(q));
        let s = Structure {
            block: self.block[..usize::from(k)].to_vec(),
            known: self.known & keep,
            values: self.values & keep,
            tag: self.tag,
            // Paulis on dropped qubits do not change the kept ones' state.
            frame: {
                let mut frame = self.frame;
                frame.clear(!keep, !keep);
                frame
            },
        };
        (s, certified)
    }
}

/// How the program's partial traces met the structure tracking.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StructureStats {
    /// `qptrace`s run.
    pub traces: u64,
    /// Those the blocks certified lossless.
    pub certified: u64,
    /// Of the others, those whose source was pure and whose result was
    /// pure too: lossless after all, where the blocks were coarser than
    /// the state (only a backend that reports purity can tell).
    pub lossless_uncertified: u64,
    /// Of the others, those whose result was mixed (or whose source was).
    pub lossy: u64,
}

impl StructureStats {
    /// Add another thread's counts.
    pub fn add(&mut self, other: &StructureStats) {
        self.traces += other.traces;
        self.certified += other.certified;
        self.lossless_uncertified += other.lossless_uncertified;
        self.lossy += other.lossy;
    }
}

/// The structures of a thread's live registers, by handle, and its counts.
#[derive(Debug, Clone, Default)]
pub struct Structures {
    by_handle: HashMap<u64, Structure>,
    /// The counts for the gap report.
    pub stats: StructureStats,
    /// The Pauli frames' counts for the gap report.
    pub frame_stats: FrameStats,
}

impl Structures {
    /// The structure of the register `handle` of `n` qubits: as tracked,
    /// or [`Structure::opaque`] if its history is not known.
    pub fn of(&self, handle: QRegHandle, n: u8) -> Structure {
        match self.by_handle.get(&handle.0) {
            Some(s) if s.num_qubits() == n => s.clone(),
            _ => Structure::opaque(n),
        }
    }

    /// The tracked structure of `handle`, if any.
    pub(crate) fn get_mut(&mut self, handle: QRegHandle) -> Option<&mut Structure> {
        self.by_handle.get_mut(&handle.0)
    }

    /// Add a worker thread's counts.
    pub fn add_stats(&mut self, other: &Structures) {
        self.stats.add(&other.stats);
        self.frame_stats.add(&other.frame_stats);
    }

    fn take(&mut self, handle: QRegHandle, n: u8) -> Structure {
        match self.by_handle.remove(&handle.0) {
            Some(s) if s.num_qubits() == n => s,
            _ => Structure::opaque(n),
        }
    }
}

/// The change an instruction makes, with the operands it reads captured
/// before it runs (it may overwrite them).
#[derive(Debug)]
enum Change {
    /// A new register, as `dist`.
    Prepare(DistId),
    /// A new register that may be entangled throughout.
    OpaqueNew,
    /// The register may become entangled throughout; nothing known.
    Opaque,
    /// The kernel `init`: the uniform superposition, whatever the input.
    Init,
    /// A diagonal operation that is a product of one-qubit phases: no
    /// change, but the register may move.
    Keep,
    /// Join the blocks of `mask`; forget its values unless `diagonal`.
    Mix {
        mask: u64,
        diagonal: bool,
    },
    /// One-qubit gates, not diagonal, on the qubits of the mask (`qpreps`):
    /// no block changes, and their values are forgotten.
    Local(u64),
    /// H on the qubits of the mask: as [`Change::Local`], and the frame's X
    /// and Z exchange there.
    Hadamard(u64),
    /// `qframe`: Paulis recorded in the frame, with the tag of the masks.
    Frame {
        x: u64,
        z: u64,
        tag: MeasTag,
    },
    /// X on the qubits of the mask.
    Flip(u64),
    /// A rotation of qubit `q` about `axis`.
    Rot(u8, RotAxis),
    Cnot(u8, u8),
    Cz(u8, u8),
    Swap(u8, u8),
    Measure(u8),
    Parity(u64),
    Reset(u8),
    Tensor,
    /// Trace out all but the first `k` qubits; the source's purity, if
    /// the trace is not certified and the backend reports purity.
    Ptrace(u8, Option<f64>),
    Observe,
}

/// An instruction's change to the structures, to apply once it succeeds.
#[derive(Debug)]
pub struct Pending {
    change: Change,
    /// The source registers' handles and sizes.
    sources: Vec<(QRegHandle, u8)>,
    /// The destination Q register, if the instruction writes one.
    dst: Option<u8>,
    /// The tag of the values the instruction reads.
    tag: MeasTag,
}

/// The mask of qubits `first..first + count`.
pub(crate) fn range(first: u8, count: u8) -> u64 {
    (first..first.saturating_add(count)).fold(0, |m, q| m | bit(q))
}

/// The qubits of an `n`-qubit register the kernel `instr` acts on, as a
/// mask: `qfft`/`qift`'s and `diag`/`perm`'s range, else all; `None` if its
/// operands are not valid (it will fail).
pub(crate) fn kernel_qubits(ctx: &ExecutionContext, instr: &Instruction, n: u8) -> Option<u64> {
    let r = |reg: u8| ctx.iregs.get(reg).ok();
    let q = |reg: u8| -> Option<u8> { u8::try_from(r(reg)?).ok() };
    let Instruction::QKernel { kernel, ctx0, ctx1, ctx2, .. } = *instr else {
        return Some(range(0, n));
    };
    Some(match kernel {
        KernelId::Fourier | KernelId::FourierInv => {
            let first = q(ctx0)?;
            let count = match q(ctx1)? {
                0 => n.checked_sub(first)?,
                count => count,
            };
            range(first, count)
        }
        KernelId::DiagonalUnitary | KernelId::Permutation => match ctx2 {
            Some(reg) => {
                let (first, count) = table_range(kernel, r(ctx1)?, r(reg)?, n).ok()?;
                range(first, count)
            }
            None => range(0, n),
        },
        _ => range(0, n),
    })
}

/// The change `instr` will make, read before it runs; `None` if it changes
/// no structure, or if its operands are not valid (it will fail).
pub fn before<B: QuantumBackend + ?Sized>(
    ctx: &ExecutionContext,
    instr: &Instruction,
    backend: &B,
) -> Option<Pending> {
    let r = |reg: u8| ctx.iregs.get(reg).ok();
    let q = |reg: u8| -> Option<u8> { u8::try_from(r(reg)?).ok() };
    let source = |reg: u8| -> Option<(QRegHandle, u8)> {
        let h = ctx.qregs[usize::from(reg)]?;
        Some((h, backend.num_qubits(h).ok()?))
    };
    let tag = ctx.iregs.write_tag();
    let on = |src: u8, dst: u8, change: Change| -> Option<Pending> {
        Some(Pending { change, sources: vec![source(src)?], dst: Some(dst), tag })
    };
    let new =
        |dst: u8, change: Change| Some(Pending { change, sources: vec![], dst: Some(dst), tag });
    match *instr {
        Instruction::QPrep { dst, dist } => new(dst, Change::Prepare(dist)),
        Instruction::QPrepN { dst, dist, .. } => new(dst, Change::Prepare(dist)),
        Instruction::QPrepR { dst, dist_reg } => {
            let dist = DistId::try_from(u8::try_from(r(dist_reg)?).ok()?).ok()?;
            new(dst, Change::Prepare(dist))
        }
        // A U3 on each of the first `count` qubits of the register as it
        // is (|0> on a fresh one).
        Instruction::QPreps { dst, count, .. } => on(dst, dst, Change::Local(range(0, count))),
        Instruction::QPrepsm { dst, r_count, .. } => {
            on(dst, dst, Change::Local(range(0, q(r_count)?)))
        }
        Instruction::QEncode { dst, .. } | Instruction::QMixed { dst, .. } => {
            new(dst, Change::OpaqueNew)
        }
        Instruction::QCustom { dst, src, .. } => on(src, dst, Change::Opaque),
        Instruction::QKernel { dst, src, kernel, .. } => {
            let n = source(src)?.1;
            let change = match kernel {
                KernelId::Init => Change::Init,
                KernelId::Entangle => Change::Cnot(0, 1),
                KernelId::Rotate | KernelId::PhaseShift => Change::Keep,
                KernelId::Fourier
                | KernelId::FourierInv
                | KernelId::DiagonalUnitary
                | KernelId::Permutation => Change::Mix {
                    mask: kernel_qubits(ctx, instr, n)?,
                    diagonal: kernel == KernelId::DiagonalUnitary,
                },
                _ => Change::Opaque,
            };
            on(src, dst, change)
        }
        Instruction::QKernelF { dst, src, kernel, .. }
        | Instruction::QKernelZ { dst, src, kernel, .. } => {
            let change = match kernel {
                KernelId::Init => Change::Init,
                KernelId::Entangle => Change::Cnot(0, 1),
                KernelId::Rotate | KernelId::PhaseShift => Change::Keep,
                _ => Change::Opaque,
            };
            on(src, dst, change)
        }
        // Gates conditioned on outcomes or controlled by measured qubits
        // (crate::deferred): H or X on a target, or not, by an outcome the
        // program does not know. The controls are classical bits or basis
        // states, so no block joins; the frame on the targets of H was
        // flushed first.
        // Which qubits it may touch is known, and they are forgotten
        // whatever the outcome: the structure owes the outcome nothing.
        Instruction::QHadM { dst, src, .. } | Instruction::QFlip { dst, src, .. }
            if deferred::plan(ctx, instr, backend).is_some() =>
        {
            let targets = deferred::plan(ctx, instr, backend)?.targets();
            Some(Pending { tag: MeasTag::NONE, ..on(src, dst, Change::Local(targets))? })
        }
        Instruction::QHadM { dst, src, mask_reg } => {
            on(src, dst, Change::Hadamard(r(mask_reg)? as u64))
        }
        Instruction::QFlip { dst, src, mask_reg } => {
            on(src, dst, Change::Flip(r(mask_reg)? as u64))
        }
        // Z is diagonal: it changes no structure, but the register moves;
        // the structure owes its mask nothing.
        Instruction::QPhase { dst, src, .. } => {
            Some(Pending { tag: MeasTag::NONE, ..on(src, dst, Change::Keep)? })
        }
        Instruction::QRot { dst, src, qubit_reg, axis, .. } => {
            on(src, dst, Change::Rot(q(qubit_reg)?, axis))
        }
        Instruction::QCnot { dst, src, ctrl_qubit_reg, tgt_qubit_reg } => {
            on(src, dst, Change::Cnot(q(ctrl_qubit_reg)?, q(tgt_qubit_reg)?))
        }
        Instruction::QCz { dst, src, ctrl_qubit_reg, tgt_qubit_reg } => {
            on(src, dst, Change::Cz(q(ctrl_qubit_reg)?, q(tgt_qubit_reg)?))
        }
        Instruction::QSwap { dst, src, qubit_a_reg, qubit_b_reg } => {
            on(src, dst, Change::Swap(q(qubit_a_reg)?, q(qubit_b_reg)?))
        }
        Instruction::QMeas { src_q, qubit_reg, .. } => {
            on(src_q, src_q, Change::Measure(q(qubit_reg)?))
        }
        Instruction::QMeasP { src_q, mask_reg, .. } => {
            on(src_q, src_q, Change::Parity(r(mask_reg)? as u64))
        }
        Instruction::QReset { dst, src, qubit_reg } => on(src, dst, Change::Reset(q(qubit_reg)?)),
        Instruction::QTensor { dst, src0, src1 } => Some(Pending {
            change: Change::Tensor,
            sources: vec![source(src0)?, source(src1)?],
            dst: Some(dst),
            tag,
        }),
        Instruction::QPtrace { dst, src, num_qubits_a_reg } => {
            let (handle, n) = source(src)?;
            let k = q(num_qubits_a_reg)?;
            let certified = k <= n && ctx.structures.of(handle, n).restrict(k).1;
            let purity = (!certified && backend.reports_purity())
                .then(|| backend.purity(handle).ok())
                .flatten();
            on(src, dst, Change::Ptrace(k, purity))
        }
        Instruction::QFrame { src_q, x_reg, z_reg } => {
            on(src_q, src_q, Change::Frame { x: r(x_reg)? as u64, z: r(z_reg)? as u64, tag })
        }
        Instruction::QObserve { src_q, .. } => {
            Some(Pending { change: Change::Observe, sources: vec![source(src_q)?], dst: None, tag })
        }
        _ => None,
    }
}

/// Apply `pending`, the change of an instruction that has succeeded.
pub fn after<B: QuantumBackend + ?Sized>(
    ctx: &mut ExecutionContext,
    pending: Pending,
    backend: &B,
) {
    let Pending { change, sources, dst, tag } = pending;
    // A correction's tag goes to the frame, not to what qinfo reads of
    // the blocks and known qubits.
    let frame_change = matches!(change, Change::Frame { .. });
    let mut taken: Vec<Structure> =
        sources.iter().map(|&(h, n)| ctx.structures.take(h, n)).collect();
    let Some(dst) = dst else { return };
    let Some(handle) = ctx.qregs[usize::from(dst)] else { return };
    let Ok(n) = backend.num_qubits(handle) else { return };
    let mut s = match change {
        Change::Prepare(dist) => Structure::prepared(dist, n),
        Change::OpaqueNew => Structure::opaque(n),
        Change::Tensor => {
            let b = taken.pop().unwrap_or_else(|| Structure::opaque(0));
            let a = taken.pop().unwrap_or_else(|| Structure::opaque(0));
            a.tensor(&b)
        }
        Change::Ptrace(k, source_purity) => {
            let source = taken.pop().unwrap_or_else(|| Structure::opaque(n));
            let (s, certified) = source.restrict(k);
            let stats = &mut ctx.structures.stats;
            stats.traces += 1;
            if certified {
                stats.certified += 1;
            } else if let Some(before) = source_purity {
                let after = backend.purity(handle).unwrap_or(0.0);
                if before > 1.0 - 1e-9 && after > 1.0 - 1e-9 {
                    stats.lossless_uncertified += 1;
                } else {
                    stats.lossy += 1;
                }
            }
            s
        }
        change => {
            let mut s = taken.pop().unwrap_or_else(|| Structure::opaque(n));
            apply(&mut s, change);
            s
        }
    };
    if !frame_change {
        s.tag = s.tag.join(tag);
    }
    ctx.structures.by_handle.insert(handle.0, s);
    prune(ctx);
}

/// `change` on one register.
fn apply(s: &mut Structure, change: Change) {
    let n = s.num_qubits();
    match change {
        // The frame was applied on the qubits it could not pass (see
        // crate::frame::flush_before).
        Change::Opaque => *s = Structure { tag: s.tag, frame: s.frame, ..Structure::opaque(n) },
        Change::Init => *s = Structure { tag: s.tag, ..Structure::product(n) },
        Change::Mix { mask, diagonal } => {
            s.join((0..n).filter(|&q| mask & bit(q) != 0));
            if !diagonal {
                s.forget(mask);
            }
        }
        Change::Keep => {}
        Change::Local(mask) => s.forget(mask),
        Change::Hadamard(mask) => {
            s.forget(mask);
            s.frame.hadamard(mask);
        }
        Change::Frame { x, z, tag } => s.frame.record(x, z, tag, n),
        Change::Flip(mask) => s.values ^= mask & s.known,
        Change::Rot(q, axis) => {
            if axis != RotAxis::Z {
                s.forget(bit(q));
            }
        }
        Change::Cnot(c, t) => {
            s.frame.cnot(c, t);
            if s.is_known(c) {
                // A known control: X on the target, or nothing.
                if s.values & bit(c) != 0 {
                    s.values ^= bit(t) & s.known;
                }
            } else {
                s.join([c, t]);
                s.forget(bit(t));
            }
        }
        Change::Cz(a, b) => {
            s.frame.cz(a, b);
            // CZ with a qubit in a known state is Z or I on the other.
            if !s.is_known(a) && !s.is_known(b) {
                s.join([a, b]);
            }
        }
        Change::Swap(a, b) => s.swap(a, b),
        Change::Measure(q) => {
            s.split(q);
            s.forget(bit(q));
            // Z on a qubit in a basis state is a phase.
            s.frame.clear(0, bit(q));
        }
        // A parity measurement entangles the qubits not known; the known
        // ones only fix a sign.
        Change::Parity(mask) => {
            let unknown = mask & !s.known;
            s.join((0..n).filter(|&q| unknown & bit(q) != 0));
        }
        Change::Reset(q) => {
            s.split(q);
            s.set(q, false);
            s.frame.clear(bit(q), bit(q));
        }
        Change::Prepare(_)
        | Change::OpaqueNew
        | Change::Tensor
        | Change::Ptrace(..)
        | Change::Observe => {}
    }
}

/// Drop the structures of handles no register holds any more, once there
/// are more than the registers could hold.
fn prune(ctx: &mut ExecutionContext) {
    if ctx.structures.by_handle.len() <= 64 {
        return;
    }
    let live: Vec<u64> = ctx
        .qregs
        .iter()
        .flatten()
        .map(|h| h.0)
        .chain((0..=u8::MAX).filter_map(|a| ctx.qmem.load(a).map(|h| h.0)))
        .collect();
    ctx.structures.by_handle.retain(|h, _| live.contains(h));
}
