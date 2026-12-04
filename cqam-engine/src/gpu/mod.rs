//! A wgpu compute device that applies [`Prim`]s to state vectors.
//!
//! [`Gpu`] owns the device, its queue and one compute pipeline per kernel
//! (`kernels.wgsl`), compiled for one [`Precision`]:
//!
//! - `F32`: single precision, on every adapter;
//! - `Df64`: double precision emulated with pairs of f32 (about 48 bits of
//!   mantissa), on every adapter;
//! - `F64`: native double precision, on adapters with `SHADER_F64` (not on
//!   Metal).
//!
//! A [`GpuVec`] is a power-of-two vector of complex numbers resident on the
//! device: the amplitudes of a pure state, or a density matrix in the
//! row-major layout of [`crate::cpu`] (a vector over twice the qubits).
//! Primitives are recorded into one command buffer per call and stay on the
//! device; only reductions and reads come back.
//!
//! It runs wherever wgpu does: Metal, Vulkan, DX12. Results match
//! [`crate::cpu`] to the rounding of the precision.

use crate::prim::Prim;
use cqam_core::complex::C64;
use cqam_core::error::CqamError;
pub use cqam_core::quantum_backend::Precision;
use std::collections::HashMap;
use std::ops::Range;
use wgpu::util::DeviceExt;

const WG: u64 = 256;
/// Elements one thread of a reduction sums before the workgroup combines.
const REDUCE_CHUNK: u32 = 16;
/// Basis states per sum of [`Gpu::probability_blocks`]: one workgroup's
/// share of a reduction.
pub const PROBABILITY_BLOCK: usize = (WG as usize) * (REDUCE_CHUNK as usize);
/// Elements one thread of a block sum adds.
const BLOCK_CHUNK: u32 = 256;
/// Largest k the in-place matrix kernels take (2^k entries per thread).
const SMALL_K: usize = 4;

/// Kernel parameters, as `Params` in `kernels.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    /// Always 0 (the df64 arithmetic hides values behind it).
    zero: u32,
    k: u32,
    ctrl: u32,
    total: u32,
    row_x: u32,
    a: u32,
    b: u32,
    c: u32,
    /// A real parameter: `f[0] + f[1]` ([`split`]).
    f: [f32; 4],
    pos: [u32; 64],
}

impl Params {
    fn new() -> Self {
        bytemuck::Zeroable::zeroed()
    }

    /// Targets at bit `positions` (in target order) and control bits `ctrl`.
    fn on(positions: &[u32], ctrl: u32) -> Self {
        let mut p = Self::new();
        p.k = positions.len() as u32;
        p.ctrl = ctrl;
        p.pos[..positions.len()].copy_from_slice(positions);
        let mut sorted = positions.to_vec();
        sorted.sort_unstable();
        p.pos[32..32 + sorted.len()].copy_from_slice(&sorted);
        p
    }

    /// Set the real parameter (`param()` in the kernels).
    fn set_real(&mut self, x: f64) {
        self.f[..2].copy_from_slice(&split(x));
    }
}

/// The kernels of `kernels.wgsl`, with the bindings each uses besides the
/// parameters (binding 0).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Kernel {
    MatSmall,
    MatLarge,
    Diag,
    Phases,
    Perm,
    Bitrev,
    FftStage,
    BlockPartial,
    RowSum,
    ReflectApply,
    NormSqSum,
    DiagSum,
    QuadForm,
    Collapse,
    Promote,
    TensorPure,
    TensorMixed,
    PtracePure,
    PtraceMixed,
    DiagExtract,
    Moment,
    Argmax,
}

impl Kernel {
    const ALL: [Kernel; 22] = [
        Kernel::MatSmall,
        Kernel::MatLarge,
        Kernel::Diag,
        Kernel::Phases,
        Kernel::Perm,
        Kernel::Bitrev,
        Kernel::FftStage,
        Kernel::BlockPartial,
        Kernel::RowSum,
        Kernel::ReflectApply,
        Kernel::NormSqSum,
        Kernel::DiagSum,
        Kernel::QuadForm,
        Kernel::Collapse,
        Kernel::Promote,
        Kernel::TensorPure,
        Kernel::TensorMixed,
        Kernel::PtracePure,
        Kernel::PtraceMixed,
        Kernel::DiagExtract,
        Kernel::Moment,
        Kernel::Argmax,
    ];

    fn entry(self) -> &'static str {
        match self {
            Kernel::MatSmall => "mat_small",
            Kernel::MatLarge => "mat_large",
            Kernel::Diag => "diag",
            Kernel::Phases => "phases",
            Kernel::Perm => "perm",
            Kernel::Bitrev => "bitrev",
            Kernel::FftStage => "fft_stage",
            Kernel::BlockPartial => "block_partial",
            Kernel::RowSum => "row_sum",
            Kernel::ReflectApply => "reflect_apply",
            Kernel::NormSqSum => "norm_sq_sum",
            Kernel::DiagSum => "diag_sum",
            Kernel::QuadForm => "quad_form",
            Kernel::Collapse => "collapse",
            Kernel::Promote => "promote",
            Kernel::TensorPure => "tensor_pure",
            Kernel::TensorMixed => "tensor_mixed",
            Kernel::PtracePure => "ptrace_pure",
            Kernel::PtraceMixed => "ptrace_mixed",
            Kernel::DiagExtract => "diag_extract",
            Kernel::Moment => "moment",
            Kernel::Argmax => "argmax",
        }
    }
}

/// Binding numbers of `kernels.wgsl`.
const V: u32 = 1;
const SRC: u32 = 2;
const CDATA: u32 = 3;
const UDATA: u32 = 4;
const FOUT: u32 = 5;
const SRC2: u32 = 6;
const COUT: u32 = 7;
const UOUT: u32 = 8;

/// A vector of 2^bits complex numbers on the device, at its [`Gpu`]'s
/// precision.
#[derive(Debug)]
pub struct GpuVec {
    buf: wgpu::Buffer,
    bits: u32,
}

impl GpuVec {
    /// log2 of the length.
    pub fn bits(&self) -> u32 {
        self.bits
    }

    fn len(&self) -> u64 {
        1u64 << self.bits
    }
}

/// How a vector holds a register: the bit position of each qubit, for
/// the rows and (for a density matrix) the columns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layout {
    /// The register's qubits.
    pub num_qubits: u8,
    /// Whether the vector is a density matrix.
    pub mixed: bool,
}

impl Layout {
    fn bits(self) -> u32 {
        self.num_qubits as u32 * if self.mixed { 2 } else { 1 }
    }

    /// Bit position of qubit `q` in a row index (the index of a pure state).
    pub fn row(self, q: u8) -> u32 {
        self.bits() - 1 - q as u32
    }

    /// Bit position of qubit `q` in a column index.
    pub fn col(self, q: u8) -> u32 {
        self.num_qubits as u32 - 1 - q as u32
    }
}

/// A wgpu device and the CQAM kernels compiled for it.
pub struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    name: String,
    precision: Precision,
    max_binding: u64,
    max_groups: u32,
    pipelines: HashMap<Kernel, wgpu::ComputePipeline>,
}

impl std::fmt::Debug for Gpu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Gpu")
            .field("name", &self.name)
            .field("precision", &self.precision)
            .finish_non_exhaustive()
    }
}

fn device_error(what: &str, e: impl std::fmt::Display) -> CqamError {
    CqamError::ConfigError(format!("GPU: {}: {}", what, e))
}

/// `x` as two f32 whose sum is `x` to about 48 bits: the df64 form, and
/// how real parameters reach the kernels.
fn split(x: f64) -> [f32; 2] {
    let hi = x as f32;
    [hi, (x - hi as f64) as f32]
}

/// The WGSL of the kernels at `precision`: its arithmetic prelude, then
/// `kernels.wgsl`.
pub fn kernels_source(precision: Precision) -> String {
    let prelude = match precision {
        Precision::F32 => include_str!("f32.wgsl"),
        Precision::Df64 => include_str!("df64.wgsl"),
        Precision::F64 => include_str!("f64.wgsl"),
    };
    format!("{}\n{}", prelude, include_str!("kernels.wgsl"))
}

impl Gpu {
    /// The default adapter (high performance) in f32, with its own limits.
    pub fn new() -> Result<Gpu, CqamError> {
        Self::with_precision(Precision::F32)
    }

    /// The default adapter (high performance) at `precision`, with its own
    /// limits. `F64` needs an adapter with native f64 (`SHADER_F64`).
    pub fn with_precision(precision: Precision) -> Result<Gpu, CqamError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .map_err(|e| device_error("no adapter", e))?;
        let info = adapter.get_info();
        let name = format!("{} ({:?})", info.name, info.backend);
        let features = match precision {
            Precision::F64 if !adapter.features().contains(wgpu::Features::SHADER_F64) => {
                return Err(CqamError::ConfigError(format!(
                    "GPU: {} has no native f64 (SHADER_F64). Use f32 or df64",
                    name
                )));
            }
            Precision::F64 => wgpu::Features::SHADER_F64,
            _ => wgpu::Features::empty(),
        };
        let limits = adapter.limits();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("cqam"),
            required_features: features,
            required_limits: limits.clone(),
            ..Default::default()
        }))
        .map_err(|e| device_error("no device", e))?;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cqam kernels"),
            source: wgpu::ShaderSource::Wgsl(kernels_source(precision).into()),
        });
        let pipelines = Kernel::ALL
            .iter()
            .map(|&kernel| {
                let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(kernel.entry()),
                    layout: None,
                    module: &module,
                    entry_point: Some(kernel.entry()),
                    compilation_options: Default::default(),
                    cache: None,
                });
                (kernel, pipeline)
            })
            .collect();
        Ok(Gpu {
            device,
            queue,
            name,
            precision,
            max_binding: limits.max_storage_buffer_binding_size.min(limits.max_buffer_size),
            max_groups: limits.max_compute_workgroups_per_dimension,
            pipelines,
        })
    }

    /// The adapter's name and backend.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The arithmetic of the kernels.
    pub fn precision(&self) -> Precision {
        self.precision
    }

    /// The longest vector the device can bind, as log2 of its length.
    pub fn max_bits(&self) -> u32 {
        (self.max_binding / self.complex_bytes()).max(1).ilog2().min(31)
    }

    /// Bytes per complex number on the device.
    fn complex_bytes(&self) -> u64 {
        2 * self.real_bytes()
    }

    /// Bytes per real number on the device.
    fn real_bytes(&self) -> u64 {
        match self.precision {
            Precision::F32 => 4,
            Precision::Df64 | Precision::F64 => 8,
        }
    }

    /// Complex numbers in the device's form.
    fn device_form(&self, data: &[C64]) -> Vec<u8> {
        let reals = data.iter().flat_map(|z| [z.0, z.1]);
        match self.precision {
            Precision::F32 => {
                bytemuck::cast_slice(&reals.map(|x| x as f32).collect::<Vec<f32>>()).to_vec()
            }
            Precision::Df64 => bytemuck::cast_slice(&reals.map(split).collect::<Vec<_>>()).to_vec(),
            Precision::F64 => bytemuck::cast_slice(&reals.collect::<Vec<f64>>()).to_vec(),
        }
    }

    /// Real numbers from the device's form.
    fn decode_reals(&self, bytes: &[u8]) -> Vec<f64> {
        match self.precision {
            Precision::F32 => {
                bytemuck::pod_collect_to_vec::<u8, f32>(bytes).iter().map(|&x| x as f64).collect()
            }
            Precision::Df64 => bytemuck::pod_collect_to_vec::<u8, [f32; 2]>(bytes)
                .iter()
                .map(|&[hi, lo]| hi as f64 + lo as f64)
                .collect(),
            Precision::F64 => bytemuck::pod_collect_to_vec::<u8, f64>(bytes),
        }
    }

    /// Complex numbers from the device's form.
    fn decode(&self, bytes: &[u8]) -> Vec<C64> {
        self.decode_reals(bytes).as_chunks::<2>().0.iter().map(|&[re, im]| C64(re, im)).collect()
    }

    fn check_bits(&self, bits: u32) -> Result<(), CqamError> {
        if bits > self.max_bits() {
            return Err(CqamError::QubitLimitExceeded {
                instruction: format!("GPU vector of 2^{} entries", bits),
                required: bits.min(255) as u8,
                max: self.max_bits() as u8,
            });
        }
        Ok(())
    }

    fn storage(&self, bytes: u64, label: &str) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes.max(16),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn vector(&self, bits: u32) -> Result<GpuVec, CqamError> {
        self.check_bits(bits)?;
        Ok(GpuVec { buf: self.storage(self.complex_bytes() << bits, "state"), bits })
    }

    fn data<T: bytemuck::Pod>(&self, data: &[T]) -> wgpu::Buffer {
        let bytes: &[u8] = bytemuck::cast_slice(data);
        let mut contents = bytes.to_vec();
        contents.resize(bytes.len().max(16).next_multiple_of(4), 0);
        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("data"),
            contents: &contents,
            usage: wgpu::BufferUsages::STORAGE,
        })
    }

    fn complex_data(&self, data: &[C64]) -> wgpu::Buffer {
        self.data(&self.device_form(data))
    }

    /// A vector holding `data` (a power-of-two length).
    pub fn upload(&self, data: &[C64]) -> Result<GpuVec, CqamError> {
        assert!(data.len().is_power_of_two(), "length {} is not a power of 2", data.len());
        let v = self.vector(data.len().ilog2())?;
        self.queue.write_buffer(&v.buf, 0, &self.device_form(data));
        Ok(v)
    }

    /// The entries of `v` in `range`.
    pub fn download(&self, v: &GpuVec, range: Range<usize>) -> Result<Vec<C64>, CqamError> {
        assert!(range.start <= range.end && range.end as u64 <= v.len());
        let cb = self.complex_bytes();
        let bytes =
            self.read_back(&v.buf, range.start as u64 * cb, (range.end - range.start) as u64 * cb)?;
        Ok(self.decode(&bytes))
    }

    /// An independent copy of `v`.
    pub fn duplicate(&self, v: &GpuVec) -> Result<GpuVec, CqamError> {
        let copy = self.vector(v.bits)?;
        let mut enc = self.encoder();
        enc.copy_buffer_to_buffer(&v.buf, 0, &copy.buf, 0, v.len() * self.complex_bytes());
        self.queue.submit([enc.finish()]);
        Ok(copy)
    }

    /// Wait for all submitted work.
    pub fn flush(&self) -> Result<(), CqamError> {
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map(|_| ())
            .map_err(|e| device_error("poll", e))
    }

    fn encoder(&self) -> wgpu::CommandEncoder {
        self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None })
    }

    fn read_back(&self, buf: &wgpu::Buffer, offset: u64, bytes: u64) -> Result<Vec<u8>, CqamError> {
        if bytes == 0 {
            return Ok(vec![]);
        }
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("read back"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.encoder();
        enc.copy_buffer_to_buffer(buf, offset, &staging, 0, bytes);
        self.queue.submit([enc.finish()]);
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.flush()?;
        rx.recv()
            .map_err(|e| device_error("read back", e))?
            .map_err(|e| device_error("read back", e))?;
        let bytes = {
            let view = slice.get_mapped_range().map_err(|e| device_error("read back", e))?;
            view.to_vec()
        };
        staging.unmap();
        Ok(bytes)
    }

    /// The workgroup grid for `threads` threads: x by y groups.
    fn grid(&self, threads: u64) -> (u64, u64) {
        let groups = threads.div_ceil(WG).max(1);
        let x = groups.min(self.max_groups as u64);
        (x, groups.div_ceil(x))
    }

    /// Record `kernel` over `items` work items, one thread each.
    fn dispatch(
        &self,
        enc: &mut wgpu::CommandEncoder,
        kernel: Kernel,
        params: Params,
        items: u64,
        bindings: &[(u32, &wgpu::Buffer)],
    ) {
        self.dispatch_on(enc, kernel, params, items, self.grid(items), bindings);
    }

    /// Record `kernel` on a grid of workgroups, with `total` work items.
    fn dispatch_on(
        &self,
        enc: &mut wgpu::CommandEncoder,
        kernel: Kernel,
        mut params: Params,
        total: u64,
        (x, y): (u64, u64),
        bindings: &[(u32, &wgpu::Buffer)],
    ) {
        params.total = u32::try_from(total).expect("work items fit in u32");
        params.row_x = (x * WG) as u32;
        let uniform = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(kernel.entry()),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let pipeline = &self.pipelines[&kernel];
        let mut entries =
            vec![wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() }];
        entries.extend(bindings.iter().map(|&(binding, buf)| wgpu::BindGroupEntry {
            binding,
            resource: buf.as_entire_binding(),
        }));
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(kernel.entry()),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(kernel.entry()),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(x as u32, y as u32, 1);
    }

    /// Run `fill` to compute `out` from `v` out of place, then copy it back.
    fn out_of_place(
        &self,
        enc: &mut wgpu::CommandEncoder,
        v: &GpuVec,
        fill: impl FnOnce(&mut wgpu::CommandEncoder, &wgpu::Buffer),
    ) {
        let bytes = v.len() * self.complex_bytes();
        let out = self.storage(bytes, "scratch");
        fill(enc, &out);
        enc.copy_buffer_to_buffer(&out, 0, &v.buf, 0, bytes);
    }

    // --- Primitives ---------------------------------------------------------

    /// Apply `prims` (validated by the caller, channels only on a density
    /// matrix) to `v`, which holds a register laid out as `layout`.
    pub fn apply(&self, v: &mut GpuVec, layout: Layout, prims: &[Prim]) {
        assert_eq!(v.bits, layout.bits());
        let mut enc = self.encoder();
        for prim in prims {
            match prim {
                Prim::Channel { targets, kraus } => {
                    let row: Vec<u32> = targets.iter().map(|&q| layout.row(q)).collect();
                    let col: Vec<u32> = targets.iter().map(|&q| layout.col(q)).collect();
                    let positions = [row, col].concat();
                    let s = superoperator(kraus, 1 << targets.len());
                    self.record_mat(&mut enc, v, &positions, 0, &s);
                }
                _ if layout.mixed => {
                    self.record(&mut enc, v, prim, |q| layout.row(q));
                    let conj = prim.conj().expect("only channels have no conjugate");
                    self.record(&mut enc, v, &conj, |q| layout.col(q));
                }
                _ => self.record(&mut enc, v, prim, |q| layout.row(q)),
            }
        }
        self.queue.submit([enc.finish()]);
    }

    /// Record one unitary primitive, its qubits at bit positions `at(q)`.
    fn record(
        &self,
        enc: &mut wgpu::CommandEncoder,
        v: &GpuVec,
        prim: &Prim,
        at: impl Fn(u8) -> u32,
    ) {
        let positions: Vec<u32> = prim.targets().iter().map(|&q| at(q)).collect();
        let ctrl = prim.controls().iter().fold(0u32, |m, &q| m | 1 << at(q));
        let n = v.len();
        match prim {
            Prim::Mat { m, .. } => self.record_mat(enc, v, &positions, ctrl, m),
            Prim::Diag { d, .. } => {
                let d = self.complex_data(d);
                self.dispatch(
                    enc,
                    Kernel::Diag,
                    Params::on(&positions, ctrl),
                    n,
                    &[(V, &v.buf), (CDATA, &d)],
                );
            }
            Prim::Phases { entries, .. } => {
                // Sorted keys, with a repeated key's phases multiplied.
                let mut merged: Vec<(u32, C64)> = Vec::with_capacity(entries.len());
                let mut sorted = entries.clone();
                sorted.sort_by_key(|&(s, _)| s);
                for (s, z) in sorted {
                    match merged.last_mut() {
                        Some((last, acc)) if *last as u64 == s => *acc *= z,
                        _ => merged.push((s as u32, z)),
                    }
                }
                if merged.is_empty() {
                    return;
                }
                let keys = self.data(&merged.iter().map(|&(s, _)| s).collect::<Vec<u32>>());
                let vals = self.complex_data(&merged.iter().map(|&(_, z)| z).collect::<Vec<C64>>());
                let mut p = Params::on(&positions, ctrl);
                p.a = merged.len() as u32;
                self.dispatch(
                    enc,
                    Kernel::Phases,
                    p,
                    n,
                    &[(V, &v.buf), (CDATA, &vals), (UDATA, &keys)],
                );
            }
            Prim::Perm { table, .. } => {
                let mut inverse = vec![0u32; table.len()];
                for (s, &t) in table.iter().enumerate() {
                    inverse[t as usize] = s as u32;
                }
                let inverse = self.data(&inverse);
                let p = Params::on(&positions, ctrl);
                self.out_of_place(enc, v, |enc, out| {
                    self.dispatch(
                        enc,
                        Kernel::Perm,
                        p,
                        n,
                        &[(V, out), (SRC, &v.buf), (UDATA, &inverse)],
                    );
                });
            }
            Prim::Reflect { .. } => self.record_reflect(enc, v, &positions, ctrl),
            Prim::Fourier { inverse, .. } => {
                let p = Params::on(&positions, ctrl);
                self.out_of_place(enc, v, |enc, out| {
                    self.dispatch(enc, Kernel::Bitrev, p, n, &[(V, out), (SRC, &v.buf)]);
                });
                let k = positions.len();
                let w = self.complex_data(&twiddles(k, *inverse));
                for stage in 1..=k {
                    let mut p = Params::on(&positions, ctrl);
                    p.a = positions[k - stage];
                    p.b = 1 << (stage - 1);
                    p.c = (k - stage) as u32;
                    p.set_real(std::f64::consts::FRAC_1_SQRT_2);
                    self.dispatch(enc, Kernel::FftStage, p, n / 2, &[(V, &v.buf), (CDATA, &w)]);
                }
            }
            Prim::Channel { .. } => unreachable!("channels are superoperators"),
        }
    }

    /// Record the matrix `m` on the targets at `positions`.
    fn record_mat(
        &self,
        enc: &mut wgpu::CommandEncoder,
        v: &GpuVec,
        positions: &[u32],
        ctrl: u32,
        m: &[C64],
    ) {
        let m = self.complex_data(m);
        let p = Params::on(positions, ctrl);
        if positions.len() <= SMALL_K {
            let blocks = v.len() >> positions.len();
            self.dispatch(enc, Kernel::MatSmall, p, blocks, &[(V, &v.buf), (CDATA, &m)]);
        } else {
            self.out_of_place(enc, v, |enc, out| {
                self.dispatch(
                    enc,
                    Kernel::MatLarge,
                    p,
                    v.len(),
                    &[(V, out), (SRC, &v.buf), (CDATA, &m)],
                );
            });
        }
    }

    /// Record 2|u><u| - I on each block of the targets at `positions`.
    fn record_reflect(
        &self,
        enc: &mut wgpu::CommandEncoder,
        v: &GpuVec,
        positions: &[u32],
        ctrl: u32,
    ) {
        let block = 1u64 << positions.len();
        let blocks = v.len() / block;
        // Partial sums of each block, then of the partial sums, until one
        // per block remains.
        let mut row = block.div_ceil(BLOCK_CHUNK as u64);
        let mut p = Params::on(positions, ctrl);
        p.a = row as u32;
        p.b = block as u32;
        p.c = BLOCK_CHUNK;
        let cb = self.complex_bytes();
        let mut sums = self.storage(blocks * row * cb, "block sums");
        self.dispatch(enc, Kernel::BlockPartial, p, blocks * row, &[(SRC, &v.buf), (COUT, &sums)]);
        while row > 1 {
            let next = row.div_ceil(BLOCK_CHUNK as u64);
            let mut p = Params::new();
            p.a = row as u32;
            p.b = next as u32;
            p.c = BLOCK_CHUNK;
            let out = self.storage(blocks * next * cb, "block sums");
            self.dispatch(enc, Kernel::RowSum, p, blocks * next, &[(SRC, &sums), (COUT, &out)]);
            sums = out;
            row = next;
        }
        let mut p = Params::on(positions, ctrl);
        p.set_real(2.0 / block as f64);
        self.dispatch(enc, Kernel::ReflectApply, p, v.len(), &[(V, &v.buf), (CDATA, &sums)]);
    }

    // --- Reductions ----------------------------------------------------------

    /// The sum of `|v[i]|^2` over the `i` with `i & mask == value`.
    pub fn norm_sq_sum(&self, v: &GpuVec, mask: u64, value: u64) -> Result<f64, CqamError> {
        let mut p = Params::new();
        p.a = mask as u32;
        p.b = value as u32;
        self.reduce_items(Kernel::NormSqSum, p, v.len(), &[(SRC, &v.buf)])
    }

    /// The sum of the real diagonal entries rho\[i\]\[i\] of the density
    /// matrix `v` of `num_qubits` qubits over the i with `i & mask == value`.
    pub fn diag_sum(
        &self,
        v: &GpuVec,
        num_qubits: u8,
        mask: u64,
        value: u64,
    ) -> Result<f64, CqamError> {
        let dim = 1u64 << num_qubits;
        let mut p = Params::new();
        p.a = mask as u32;
        p.b = value as u32;
        p.k = (dim + 1) as u32;
        self.reduce_items(Kernel::DiagSum, p, dim, &[(SRC, &v.buf)])
    }

    /// The squared norm of K v, given G = K^dagger K on the targets at
    /// `positions` (at most 4).
    pub fn quad_form(&self, v: &GpuVec, positions: &[u32], g: &[C64]) -> Result<f64, CqamError> {
        assert!(positions.len() <= SMALL_K);
        let g = self.complex_data(g);
        let p = Params::on(positions, 0);
        self.reduce_items(
            Kernel::QuadForm,
            p,
            v.len() >> positions.len(),
            &[(SRC, &v.buf), (CDATA, &g)],
        )
    }

    /// The probabilities of the basis states of `v` (a pure state, or a
    /// density matrix of `num_qubits` qubits if `mixed`), summed over
    /// consecutive blocks of [`PROBABILITY_BLOCK`] basis states, in order.
    pub fn probability_blocks(
        &self,
        v: &GpuVec,
        num_qubits: u8,
        mixed: bool,
    ) -> Result<Vec<f64>, CqamError> {
        let dim = 1u64 << num_qubits;
        let bits = if mixed { 2 * num_qubits as u32 } else { num_qubits as u32 };
        assert_eq!(v.bits, bits, "not a state of {} qubits", num_qubits);
        let mut p = Params::new();
        let kernel = if mixed {
            p.k = (dim + 1) as u32;
            Kernel::DiagSum
        } else {
            Kernel::NormSqSum
        };
        let blocks = self.partials(kernel, p, dim, &[(SRC, &v.buf)])?;
        Ok(blocks.into_iter().take(dim.div_ceil(PROBABILITY_BLOCK as u64) as usize).collect())
    }

    /// Parameters for a per-basis-state kernel over `v` (pure, or a density
    /// matrix of `num_qubits` qubits if `mixed`), and the number of states.
    fn basis_params(v: &GpuVec, num_qubits: u8, mixed: bool) -> (Params, u64) {
        let dim = 1u64 << num_qubits;
        let bits = if mixed { 2 * num_qubits as u32 } else { num_qubits as u32 };
        assert_eq!(v.bits, bits, "not a state of {} qubits", num_qubits);
        let mut p = Params::new();
        if mixed {
            p.b = 1;
            p.k = (dim + 1) as u32;
        }
        (p, dim)
    }

    /// The sum over the basis states k of `v` of (k - shift)^power P(k), for
    /// power 1 or 2.
    pub fn index_moment(
        &self,
        v: &GpuVec,
        num_qubits: u8,
        mixed: bool,
        shift: f64,
        power: u32,
    ) -> Result<f64, CqamError> {
        assert!(power == 1 || power == 2);
        let (mut p, dim) = Self::basis_params(v, num_qubits, mixed);
        let whole = shift.floor().max(0.0);
        p.a = power;
        p.ctrl = whole as u32;
        p.set_real(shift - whole);
        self.reduce_items(Kernel::Moment, p, dim, &[(SRC, &v.buf)])
    }

    /// The most probable basis state of `v`; the highest on ties.
    pub fn argmax(&self, v: &GpuVec, num_qubits: u8, mixed: bool) -> Result<u64, CqamError> {
        let (mut p, dim) = Self::basis_params(v, num_qubits, mixed);
        p.c = REDUCE_CHUNK;
        let (x, y) = self.grid(dim.div_ceil(REDUCE_CHUNK as u64));
        let groups = x * y;
        let probs = self.storage(groups * self.real_bytes(), "argmax");
        let indices = self.storage(groups * 4, "argmax");
        let mut enc = self.encoder();
        let bindings = [(SRC, &v.buf), (FOUT, &probs), (UOUT, &indices)];
        self.dispatch_on(&mut enc, Kernel::Argmax, p, dim, (x, y), &bindings);
        self.queue.submit([enc.finish()]);
        let probs = self.decode_reals(&self.read_back(&probs, 0, groups * self.real_bytes())?);
        let indices = self.read_back(&indices, 0, groups * 4)?;
        let indices = bytemuck::pod_collect_to_vec::<u8, u32>(&indices);
        // Workgroups cover increasing indices: a later tie wins.
        let mut best = (f64::NEG_INFINITY, 0u64);
        for (&p, &i) in probs.iter().zip(&indices) {
            if p >= best.0 {
                best = (p, i as u64);
            }
        }
        Ok(best.1)
    }

    /// Run a reduction kernel over `items` items and sum its partials in
    /// f64, in order.
    fn reduce_items(
        &self,
        kernel: Kernel,
        params: Params,
        items: u64,
        bindings: &[(u32, &wgpu::Buffer)],
    ) -> Result<f64, CqamError> {
        Ok(self.partials(kernel, params, items, bindings)?.iter().sum())
    }

    /// Run a reduction kernel over `items` items, REDUCE_CHUNK per thread:
    /// one partial sum per workgroup, each over [`PROBABILITY_BLOCK`]
    /// consecutive items (zero past the end).
    fn partials(
        &self,
        kernel: Kernel,
        mut params: Params,
        items: u64,
        bindings: &[(u32, &wgpu::Buffer)],
    ) -> Result<Vec<f64>, CqamError> {
        params.c = REDUCE_CHUNK;
        let (x, y) = self.grid(items.div_ceil(REDUCE_CHUNK as u64));
        let bytes = x * y * self.real_bytes();
        let partials = self.storage(bytes, "partials");
        let mut all = bindings.to_vec();
        all.push((FOUT, &partials));
        let mut enc = self.encoder();
        self.dispatch_on(&mut enc, kernel, params, items, (x, y), &all);
        self.queue.submit([enc.finish()]);
        Ok(self.decode_reals(&self.read_back(&partials, 0, bytes)?))
    }

    // --- Measurement and structure ---------------------------------------------

    /// Keep the entries of `v` whose bit `row` (and bit `col`, for a density
    /// matrix) equals `outcome`, scaled by `scale`; zero the rest.
    pub fn collapse(&self, v: &mut GpuVec, row: u32, col: Option<u32>, outcome: u8, scale: f64) {
        let mut p = Params::new();
        p.a = row;
        p.b = col.unwrap_or(32);
        p.c = outcome as u32;
        p.set_real(scale);
        let mut enc = self.encoder();
        self.dispatch(&mut enc, Kernel::Collapse, p, v.len(), &[(V, &v.buf)]);
        self.queue.submit([enc.finish()]);
    }

    /// The density matrix |psi><psi| of the pure state `v`.
    pub fn promote(&self, v: &GpuVec) -> Result<GpuVec, CqamError> {
        let out = self.vector(2 * v.bits)?;
        let mut p = Params::new();
        p.a = v.bits;
        self.run(Kernel::Promote, p, out.len(), &[(V, &out.buf), (SRC, &v.buf)]);
        Ok(out)
    }

    /// a (x) b: pure states if `mixed` is false, else density matrices of
    /// `qubits_a` and `qubits_b` qubits.
    pub fn tensor(
        &self,
        a: &GpuVec,
        b: &GpuVec,
        mixed: Option<(u8, u8)>,
    ) -> Result<GpuVec, CqamError> {
        let out = self.vector(a.bits + b.bits)?;
        let mut p = Params::new();
        let kernel = match mixed {
            None => {
                p.a = b.bits;
                Kernel::TensorPure
            }
            Some((na, nb)) => {
                p.a = na as u32;
                p.b = nb as u32;
                Kernel::TensorMixed
            }
        };
        self.run(kernel, p, out.len(), &[(V, &out.buf), (SRC, &a.buf), (SRC2, &b.buf)]);
        Ok(out)
    }

    /// The reduced density matrix of the first `keep` of the `num_qubits`
    /// qubits of `v` (pure, or a density matrix if `mixed`).
    pub fn partial_trace(
        &self,
        v: &GpuVec,
        num_qubits: u8,
        keep: u8,
        mixed: bool,
    ) -> Result<GpuVec, CqamError> {
        let out = self.vector(2 * keep as u32)?;
        let mut p = Params::new();
        p.a = keep as u32;
        p.b = (num_qubits - keep) as u32;
        let kernel = if mixed { Kernel::PtraceMixed } else { Kernel::PtracePure };
        self.run(kernel, p, out.len(), &[(V, &out.buf), (SRC, &v.buf)]);
        Ok(out)
    }

    /// The diagonal entries rho\[k\]\[k\], k in `range`, of the density
    /// matrix `v` of `num_qubits` qubits.
    pub fn diagonal(
        &self,
        v: &GpuVec,
        num_qubits: u8,
        range: Range<usize>,
    ) -> Result<Vec<C64>, CqamError> {
        let len = range.end - range.start;
        if len == 0 {
            return Ok(vec![]);
        }
        let bytes = len as u64 * self.complex_bytes();
        let out = self.storage(bytes, "diagonal");
        let mut p = Params::new();
        p.a = range.start as u32;
        p.b = (1u32 << num_qubits) + 1;
        self.run(Kernel::DiagExtract, p, len as u64, &[(V, &out), (SRC, &v.buf)]);
        Ok(self.decode(&self.read_back(&out, 0, bytes)?))
    }

    /// Apply the matrix `m` to the targets at `positions` of `v`.
    pub fn apply_matrix(&self, v: &mut GpuVec, positions: &[u32], m: &[C64]) {
        let mut enc = self.encoder();
        self.record_mat(&mut enc, v, positions, 0, m);
        self.queue.submit([enc.finish()]);
    }

    fn run(&self, kernel: Kernel, params: Params, items: u64, bindings: &[(u32, &wgpu::Buffer)]) {
        let mut enc = self.encoder();
        self.dispatch(&mut enc, kernel, params, items, bindings);
        self.queue.submit([enc.finish()]);
    }
}

/// The twiddle tables of a Fourier transform on `k` targets, computed in
/// f64: with w = exp(+-i pi / 2^(k-1)) (+ forward) and L = k / 2,
/// w^(m 2^L) for m < 2^(k-1-L), then w^l for l < 2^L. A stage multiplies
/// one entry of each, so each table has about the square root of the
/// 2^(k-1) twiddles' entries.
fn twiddles(k: usize, inverse: bool) -> Vec<C64> {
    let half = 1u64 << (k - 1);
    let lo_bits = k / 2;
    let sign = if inverse { -1.0 } else { 1.0 };
    let w = |e: u64| {
        let th = sign * std::f64::consts::PI * e as f64 / half as f64;
        C64(th.cos(), th.sin())
    };
    let hi = (0..half >> lo_bits).map(|m| w(m << lo_bits));
    let lo = (0..1u64 << lo_bits).map(w);
    hi.chain(lo).collect()
}

/// S = sum_i K_i (x) conj(K_i) for `d` x `d` Kraus operators: the channel as
/// a matrix on (row sub-index, column sub-index), rows first.
fn superoperator(kraus: &[Vec<C64>], d: usize) -> Vec<C64> {
    let dd = d * d;
    let mut s = vec![C64::ZERO; dd * dd];
    for k in kraus {
        for r1 in 0..d {
            for c1 in 0..d {
                let a = k[r1 * d + c1];
                for r2 in 0..d {
                    for c2 in 0..d {
                        // Row (r1, r2), column (c1, c2): K[r1][c1] conj(K[r2][c2]).
                        s[(r1 * d + r2) * dd + (c1 * d + c2)] += a * k[r2 * d + c2].conj();
                    }
                }
            }
        }
    }
    s
}
