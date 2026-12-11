# CQAM: Classical-Quantum Abstract Machine - openQSE edition


Santiago Núñez-Corrales (<nunezcorrals@ornl.gov>)

*CSSD/CSED/QIS/QCS*

*Oak Ridge National Laboratory*



Based on prior work performed at: *National Center for Supercomputing Applications, University of Illinois Urbana-Champaign*


## Overview

CQAM is a register-based virtual machine and instruction set architecture
designed to model the integration of classical and quantum computing within a
unified execution environment. Unlike gate-level quantum assembly languages
(OpenQASM, Quil), CQAM operates at the *systems* level: it defines a complete
machine model with classical register files, memory banks, a hardware call
stack, an interrupt controller, and a program status word alongside first-class
quantum registers and kernel-based quantum operations.

The architecture is motivated by the observation that practical quantum
computation is inherently hybrid — quantum processors do not operate in
isolation but are orchestrated by classical control logic that prepares inputs,
dispatches quantum kernels, interprets measurement results, and makes branching
decisions conditioned on those results.

The full lifecycle of a hybrid computation in CQAM:

1. **Classical setup.** Integer, floating-point, and complex arithmetic
   instructions prepare parameters and loop counters using conventional
   register-to-register operations. Transcendental functions (`fsin`, `fcos`,
   `fatan2`, `fsqrt`) support angle computations for rotation-based algorithms.
2. **Quantum state preparation.** `qprep` initialises a quantum register to a
   named state (uniform superposition, zero state, Bell pair, GHZ state).
   `qprepn` selects the qubit count at runtime from an integer register.
   `qmixed` assembles an explicit mixed state from weighted statevectors stored
   in classical memory.
3. **Quantum evolution.** `qkernel` applies a unitary transformation — selected
   by a four-letter kernel mnemonic (`qfft`, `entg`, `grov`, `diff`, `drot`, `phsh`, `qift`,
   `ctlu`, `diag`, `perm`, `unit`) and parameterised by classical registers. Kernels
   (Fourier, inverse Fourier, Grover iteration, diffusion, entanglement,
   rotation, phase-shift, controlled-unitary, diagonal unitary, permutation)
   encapsulate multi-gate circuits as atomic ISA-level operations.
   Individual qubit-level gates (`qcnot`, `qcz`, `qswap`, `qrot`, `qhadm`, `qflip`,
   `qphase`) provide fine-grained control. `qcustom` applies a user-defined
   unitary read from classical memory. `qtensor` composes two registers via
   tensor product. A state is never copied: an operation whose destination
   register differs from its source moves the state, leaving the source empty.
4. **Measurement.** `qobserve` reads a quantum register into the hybrid
   register file under the Born rule: the whole distribution (`dist`, the
   default), one basis-state probability (`prob`), or one sampled outcome, as a
   projective measurement gives (`sample`). Observation is always destructive:
   Q[src] is consumed. `qmeas`
   measures a single qubit and stores the 0/1 result in an integer register;
   the remaining qubits retain their coherence and the register is not consumed.
   `qmeasp` measures the joint parity of the qubits a mask selects (a
   stabilizer measurement): the register keeps each parity sector's
   superposition.
5. **Structural operations.** `qptrace` computes the partial trace over
   subsystem B, producing a reduced density matrix. `qreset` resets a single
   qubit to |0>. `qstore` and `qload` move quantum state to and from QMEM via
   quantum teleportation (each operation consumes the source and one Bell pair a qubit).
   `qinfo` reads what the program alone says about a register: which qubits
   may be entangled with a given one, and which are in a basis state the
   program determines, with their values; `qinfof` reads its decoherence
   monitor now. `qframe` keeps a Pauli correction as bits, in the register's
   Pauli frame, instead of applying it: Clifford gates carry it and
   measurements read through it, so an outcome-dependent correction needs
   no mid-circuit feedback until an operation that cannot pass it.
6. **Classical post-processing.** `hreduce` applies one of 17 reduction
   functions (mean, mode, variance, magnitude, phase, expectation value, etc.)
   to extract a classical scalar from a measurement distribution, depositing it
   in an integer, float, or complex register.
7. **Hybrid control flow.** `hfork` and `hmerge` delimit parallel execution
   regions, in which each thread has its own quantum registers (see Parallel
   regions). `jmpf flag, label` (and `jmpfn`, its negation) branches on any of
   the 15 named PSW flags (`zf`, `nf`, `of`, `pf`, `qf`, `sf`, `ef`, `hf`,
   `df`, `cf`, `fk`, `mg`, `if`, `af`, `nw`) set by quantum and classical
   operations.
8. **Interrupt-driven error handling.** A two-level interrupt model supports
   handler registration via `setiv` and return via `reti`, enabling the
   classical control layer to respond to arithmetic faults, quantum fidelity
   violations, and synchronisation failures.

All instructions encode into a fixed-width 32-bit word with an 8-bit opcode
prefix. The ISA has 101 instructions, plus `nop` and the `label`
pseudo-instruction, grouped in the [ISA reference card](reference/isa.md).

## Quantum Simulation Model

CQAM provides two quantum simulation backends, selected automatically based on
the operation being performed and optionally overridden by the `--density-matrix`
flag.

**Statevector backend (default).** Pure quantum states are represented as a
length-2^n complex amplitude vector |psi>. Gate applications are O(2^n) per
operation. This is the default for all standard preparations and kernel
operations.

**Density matrix backend.** Mixed quantum states are represented as 2^n x 2^n
Hermitian, trace-1, positive semi-definite matrices rho. Gate applications
are O(4^n) per operation via the conjugation rho' = U rho U†. Required for
partial trace (`qptrace`), explicit mixing (`qmixed`), noise channel application,
and purity-based fidelity monitoring.

The `QuantumRegister` enum dispatches between `Pure(Statevector)` and
`Mixed(DensityMatrix)` variants at runtime. Operations that require a density
matrix automatically promote a Pure register to Mixed. When `--density-matrix`
is passed on the command line (or `force_density_matrix = true` in the config),
all registers start as Mixed regardless of the operation.

Fidelity metrics available on density matrices:

- `purity()`: Tr(rho^2), equals 1.0 for pure states, < 1.0 for mixed states.
- `von_neumann_entropy()`: true S(rho) = -Tr(rho log rho) computed from the
  eigenvalues of rho, normalized to [0, 1].
- `diagonal_entropy()`: Shannon entropy of the measurement probability
  distribution (fast approximation, does not require eigendecomposition).
- `entanglement_entropy()`: von Neumann entropy of the reduced density matrix
  after partial trace, quantifying bipartite entanglement.

Eleven quantum kernels are provided as ISA-level operations:

| Kernel ID | Mnemonic | Description |
|-----------|----------|-------------|
| 0 | `unit` | Re-initialise to uniform superposition |
| 1 | `entg` | CNOT-based entanglement circuit |
| 2 | `qfft` | Quantum Fourier Transform on the whole register or a range of its qubits (R[ctx0] first, R[ctx1] count, 0 to the end) |
| 3 | `diff` | Grover diffusion (inversion about the mean) |
| 4 | `grov` | Complete Grover iteration: phase flip of one target, or of a list of them in CMEM, then diffusion |
| 5 | `drot` | Diagonal rotation: U[k][k] = exp(i * theta * k) |
| 6 | `phsh` | Phase shift: U[k][k] = exp(i * |z| * k), z from complex register |
| 7 | `qift` | Inverse Quantum Fourier Transform, on a range as `qfft` |
| 8 | `ctlu` | Controlled-U: applies any sub-kernel conditioned on a control qubit |
| 9 | `diag` | Diagonal unitary: applies arbitrary diagonal phases from CMEM, to the register or a range of its qubits |
| 10 | `perm` | Permutation: reorders basis states according to a permutation table in CMEM, of the register or a range of its qubits |

## Data Parallelism

The CPU simulation uses [Rayon](https://github.com/rayon-rs/rayon) to spread
large loops over the machine's cores. Small registers stay sequential, where
the threads would cost more than they save, and the results are the same, to
the bit, on either side of the thresholds and from one run to the next.

- **Gates, kernels and noise channels** (`cqam-engine`): each primitive is
  applied in place, in parallel blocks from 4096 entries (`PAR_MIN_LEN`): a
  statevector of 12 or more qubits, a density matrix of 6 or more.
- **Other state operations** (`cqam-sim`, from `PAR_THRESHOLD = 256` items):
  `measure_qubit`, `diagonal_probabilities`, `tensor_product`,
  `partial_trace_b`, `purity`, `eigenvalues` and `von_neumann_entropy`, and
  the `Kernel` implementations of `diffuse`, `rotate`, `fourier`, `diagonal`
  and `permutation` (the library API; the VM's kernels run in the engine).
- **`hreduce`** (`cqam-vm`): `mean`, `variance`, `mode`, `argmax` and
  `expect`.
- **Shot mode** (`cqam-run`): the shots of a section that must be replayed
  (see Shot Mode) run on several threads, each shot on its own random
  streams.

Rayon's work-stealing thread pool is cross-platform and runs without modification on Linux,
macOS, and Windows.

## Architecture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="reference/architecture-dark.svg">
  <img alt="CQAM architecture: classical layer (r, f, z registers, CMEM, PSW, call stack, ISR); ensemble (h0-h7); quantum layer (q0-q7, QMEM, kernels, gates); execution on the CPU or wgpu simulator or on a QPU through cqam-micro" src="reference/architecture.svg" width="880">
</picture>

This layered architecture enforces physical realism throughout. The no-cloning
theorem is respected at every boundary: quantum state cannot be copied into the
classical subsystem without measurement, `qstore` and `qload` move state via
teleportation (consuming the source), and all observation is destructive.

## Crate Structure

The CQAM toolchain is implemented as a Rust workspace of these crates:

| Crate | Role | Description |
|-------|------|-------------|
| `cqam-core` | ISA definition | Instruction enum, text parser, pragma support, 32-bit opcode encoding and decoding, error types, register and memory abstractions, `QuantumBackend` trait |
| `cqam-sim` | Quantum backend | Statevector and density matrix backends, `QuantumRegister` dispatch enum, complex arithmetic, the `Kernel` trait, eleven concrete kernel implementations, noise model framework |
| `cqam-engine` | State engines | The primitive operations kernels, gates and noise channels lower to (a k-qubit matrix, a diagonal, sparse phases, a permutation, the Grover reflection, the Fourier transform, a Kraus channel); the CPU engine (f64) and the wgpu engine (feature `gpu`) that apply them |
| `cqam-micro` | Microcode compiler | Five-stage pipeline from circuit IR to a device's native gates: kernel decomposition, routing, native mapping, optimization, caching |
| `cqam-qpu` | QPU infrastructure | `QpuBackend` trait, connectivity and calibration types, `ConvergenceCriterion` and the adaptive shot loop every provider shares, Bayesian shot estimator, `MockQpuBackend` (feature `mock`) |
| `cqam-circuit` | QPU backend | `CircuitBackend`: buffers quantum operations into a circuit, compiles it with `cqam-micro`, and runs it on a `QpuBackend` (mock or hardware) |
| `cqam-vm` | Execution engine | Instruction dispatch, program status word, fork/merge parallelism, ISR table, resource accounting, purity-based fidelity monitoring |
| `cqam-run` | CLI runner | Program loader, execution driver, shot-mode sampling, state and resource reporting |
| `cqam-as` | Assembler | Two-pass assembler (label resolution + encoding), binary `.cqb` format reader/writer, disassembler |
| `cqam-codegen` | Code generation | Three-stage OpenQASM 3.0 emission pipeline (scan, declare, emit); kernels as circuits checked against the simulator |
| `cqam2qasm` | CLI translator | Command-line interface for CQAM-to-OpenQASM 3.0 translation |
| `cqam-qpu-ibm`, `cqam-qpu-ionq`, `cqam-qpu-iqm` | Vendor clients | `QpuBackend`s for IBM Quantum (needs the Qiskit C library), IonQ Cloud and IQM Server; enabled in `cqam-run` with `--features ibm`, `ionq`, `iqm` |
| `cqam-dbg` | Debugger | Step-through debugger, in a TUI or at a gdb-like prompt: breakpoints, watchpoints, state inspection, statevector or density-matrix backend, noise profiles |

## Build and Test

Requires Rust 1.88 or newer (edition 2024).

`cqam-qpu-ibm` links the Qiskit C library: the first build of that crate
clones Qiskit into `~/.local/qiskit` and builds it (needs `git`, `make` and
`python3`; see `cqam-qpu-ibm/build.rs`). Cargo commands run without `-p`
or `--workspace` leave it out (it is not one of the workspace's
`default-members`):

```bash
# Compile all crates except the IBM client
cargo build

# Run the test suite
cargo test

# Static analysis, as CI runs it (aliases in .cargo/config.toml)
cargo lint       # clippy --all-targets -- -D warnings
cargo lint-qpu   # cqam-run with the ionq and iqm features
cargo lint-gpu   # cqam-engine, cqam-sim and cqam-run with the gpu feature
cargo fmt --check --all

# Generate and view API documentation
cargo doc --no-deps --open
```

`cargo build`, `cargo run` and `cargo test` share one build profile, so
switching between them reuses what is compiled. Each crate's integration
tests are modules of one test binary, `tests/it/main.rs`. Add a new test
file there, not directly under `tests/`, where cargo would link it as a
program of its own. To run one file's tests:
`cargo test -p cqam-vm --test it qop_tests::`.

The GPU simulation engine (`--engine wgpu`) is behind the `gpu` feature. It
runs on any adapter wgpu supports (Metal, Vulkan, Direct3D 12), at the
precision `--precision` (or `precision` in the config file) chooses:

- `f32`, the default;
- `df64`: double precision emulated with pairs of f32 (about 48 bits of
  mantissa), on every adapter. On an Apple M5 it takes 1.6–2.2× as long as
  f32, and registers one qubit smaller fit;
- `f64`: native double precision, on adapters that have it (`SHADER_F64`:
  many Vulkan and Direct3D 12 GPUs; not Metal).

```bash
cargo run --release --features gpu --bin cqam-run -- program.cqam --engine wgpu
cargo run --release --features gpu --bin cqam-run -- program.cqam --engine wgpu --precision df64
cargo test -p cqam-engine -p cqam-sim -p cqam-run --features gpu
```

Its tests compare it with the CPU engine at each precision and are skipped
when no adapter is found (the shader check, which needs no adapter, also
covers native f64). In f32, probabilities agree with the CPU's to about 1e-6;
where an exact probability is zero, f32 leaves rounding noise (about 1e-12
per outcome for statevectors, 1e-7 for density matrices), so a `qobserve`
distribution can list extra outcomes of negligible total probability. In
df64 they agree to about 1e-13, and the noise falls to about 1e-15 for
density matrices and below the distribution floor for statevectors.

On the GPU, a `qobserve` distribution stays on the device: `hreduce` computes
the mean, variance, mode and argmax (and the rounding reductions of the mean)
there, and shot mode draws from it there. Anything else (`expect`,
`print_hist`, the final report) reads it back.

## Usage

### cqam-run: Execute a CQAM program

```
cargo run --bin cqam-run -- <file.cqam|file.cqb> [OPTIONS]
```

| Option | Description |
|--------|-------------|
| `--config <path>` | Path to TOML simulator configuration file |
| `--qubits <n>` | Default qubits per quantum register (1-16, overrides config) |
| `--max-cycles <n>` | Instruction cycles each thread may execute (default 1,000,000); reaching it stops the run with exit status 4 |
| `--density-matrix` | Force density-matrix backend for all quantum registers |
| `--max-dm-gib <n>` | Largest density matrix allowed, in GiB (default 8, i.e. up to 14 qubits; 0 = unlimited) |
| `--threads <n>` | Default thread count for `hfork` parallelism (1-256) |
| `--shots <n>` | Number of shots for QPU-realistic sampling on the simulator (see Shot Mode) |
| `--seed <n>` | RNG seed for measurements and noise, also the mock QPU's (random if omitted; `rng_seed` in a config file) |
| `--noise <model\|path>` | Built-in noise modality name or path to a custom `.toml` file (see Noise Models) |
| `--noise-method <m>` | Noise simulation method: `density-matrix` or `trajectory` (auto-selected if omitted) |
| `--idle-noise` | While a gate runs, the register's other qubits decay for its duration (see Noise Models) |
| `--monitor <m>` | Decoherence monitor the fidelity threshold applies to: `ideal` (default: purity, or a trajectory's jumps) or `predicted` (estimated success probability from calibration); see Traps and the fidelity check |
| `--calibration <p>` | Profile the predicted monitor estimates from (default: the noise profile); see Traps and the fidelity check |
| `--engine <e>` | Simulation engine: `cpu` (default, f64) or `wgpu` (a GPU; needs a build with `--features gpu`) |
| `--precision <p>` | Arithmetic of the `wgpu` engine: `f32` (default), `df64` (emulated double) or `f64` (native, where the GPU has it) |
| `--no-cache` | Turn every cache off; the output is the same, only slower |
| `--backend <b>`, `--qpu-*`, ... | Run on a QPU (see Running on a QPU) |
| `--print-final-state` | Dump all non-zero registers and memory after execution |
| `--output jsonl` | Each `ecall`'s output as a JSON record a line; reports go to stderr |
| `--psw` | Print the Program State Word |
| `--resources` | Print the resource usage counters and the hardware-gap report (see Hardware gaps) |
| `--verbose` | Print configuration, execution summary and cache counts |
| `--version` | Show version |
| `--help` | Show help message |

The simulator configuration file (TOML) takes the simulation settings above
and a few more; the report options, `--backend` and the QPU options are
command-line only (credentials are never read from this file). An unknown key
is an error:

```toml
fidelity_threshold  = 0.95   # minimum purity before QuantumError interrupt (0 = off)
max_cycles          = 1000000 # instruction cycle limit
enable_interrupts   = true   # enable maskable interrupt dispatch
default_qubits      = 2      # default qubits per QPREP
force_density_matrix = false # force density-matrix backend globally
default_threads     = 1      # default thread count for HFORK
rng_seed            = 42     # fix RNG for reproducible measurements
shots               = 1000   # shot count (equivalent to --shots 1000)
noise_model         = "superconducting"  # built-in noise modality
noise_method        = "density-matrix"  # noise simulation method
idle_noise          = false  # idle qubits decay during each gate (gates run one at a time)
monitor             = "ideal"  # decoherence monitor: "ideal" or "predicted"
# calibration       = "trapped-ion"  # the predicted monitor's profile (default: the noise profile)
engine              = "cpu"  # simulation engine: "cpu" or "wgpu" (GPU)
# precision         = "f32"  # wgpu arithmetic: "f32" (default), "df64" or "f64"; not with "cpu"
bell_pair_budget    = 256    # Bell pairs available for QSTORE/QLOAD teleportation; 0 = unlimited
max_density_matrix_gib = 8   # largest density matrix, in GiB; 0 = unlimited
```

Keys left out of the file keep their defaults (no shots, no noise, a random
seed, and the command-line options' defaults); in particular, omitting
`fidelity_threshold` keeps the check at 0.95 rather than turning it off.

Programs may also embed a qubit hint via the `#! qubits N` pragma, which sets
the default qubit count for that program and overrides the config file (but
not the `--qubits` CLI flag). The thread count obeys the same
precedence: CLI flag > `#! threads N` pragma > config file default.

Quick start examples:

```bash
cargo run --bin cqam-run -- examples/tour/qrng.cqam --print-final-state --resources
cargo run --bin cqam-run -- examples/variational/vqe.cqam --density-matrix --qubits 6 --verbose
cargo run --bin cqam-run -- examples/protocols/ghz_witness.cqam --shots 2000 --noise superconducting
```

#### Exit status

| Status | Meaning |
|--------|---------|
| 0 | The program ran to completion |
| 1 | Error: a config file, assembly or runtime error |
| 2 | A bad command line: an unknown option or a bad value (see `--help`) |
| 3 | An unhandled trap halted the program (see Traps and the fidelity check) |
| 4 | A thread reached the cycle limit (`--max-cycles`) |
| `r0` | The program ended with `ecall exit`, which sets the status (0–255) |

When a trap with no handler halts the program, `cqam-run` prints the trap, the
PC and thread where it was raised, and how to handle it, then exits with status
3. In shot mode, the first shot halted before its quantum section ends stops
the whole run, so no histogram mixes complete and cut-short shots: `cqam-run`
names the shot (`shot k of N: ...`) and exits with status 3 for a trap, or
prints a note for `halt`.

The cycle limit counts each thread's instructions from the start of the
program (a worker starts from thread 0's count at `hfork`), so a worker stuck in
a loop is stopped too. `cqam-run` reports the thread and PC on stderr and exits
with status 4; the program's state is left as it was, without the halt flag.

#### Hardware gaps

`--resources` ends with a hardware-gap report: how the run relied on
features a device may lack, each line naming the tier the run used (ideal,
emulated or native) and what it cost. It covers:

- measurement feedback: the uses of mid-circuit outcomes while their
  circuit runs (branches, quantum operands, outputs, addresses), and the
  reactions to them with the feedforward latency they wait for;
- on a QPU, the uses made gates conditioned on the outcomes inside the
  circuit (dynamic circuits), or controlled by the measured qubits
  (deferred measurement), and those fixed by postselection, with the
  shots it kept;
- parity measurements, and the CNOTs a device without them spends;
- partial traces the tracked structure certifies lossless, and on the
  simulator how many others were lossless after all;
- the Pauli frame's corrections, and the reactions it could not avoid;
- the decoherence monitor, and on the simulator how the predicted
  monitor's alarms matched the ideal one's;
- the Bell pairs `qstore` and `qload` spent, failed heralded attempts
  (photonic fusion) included.

### Shot Mode

By default, CQAM computes exact probability distributions from the quantum
state. The `--shots N` flag enables QPU-realistic sampling: rather than
returning the full Born-rule distribution, each `qobserve` in `dist` or
`sample` mode is resampled N independent times to produce an empirical
histogram stored as a `HybridValue::Hist` in the H register file. A `prob`
observation stays exact.

Shot mode mirrors the behavior of a real QPU, where a circuit is executed
repeatedly to accumulate outcome statistics. It is the simulator's: on a QPU,
`--qpu-shots` and the convergence options set the shots instead (see Running
on a QPU). This mode is particularly
meaningful when combined with a noise model, since each shot experiences
independent noise realizations under the trajectory method.

```bash
# 1000-shot run with superconducting noise on the trajectory method
cargo run --bin cqam-run -- examples/error_correction/bitflip_code.cqam \
    --shots 1000 --noise superconducting --noise-method trajectory

# 500-shot run using the density-matrix noise method (deterministic per shot)
cargo run --bin cqam-run -- examples/qpu/ghz.cqam \
    --shots 500 --noise trapped-ion --noise-method density-matrix
```

When `--noise-method` is not specified, the runner auto-selects the noise
method from the register size: `density-matrix` up to 12 qubits (10 with
`--shots`) for deterministic accuracy, `trajectory` above that to keep memory
tractable.

By default T1/T2 decay acts only on the qubits a gate acts on, for that gate's
duration: a CQAM program has no schedule saying which gates hardware would run
in parallel. `--idle-noise` (`idle_noise = true`) schedules gates one after
another, as the VM executes them, and lets every other qubit of the register
decay for each gate's duration. That over-counts decay for gates hardware runs
in parallel, so treat it as a pessimistic bound.

A branch on a mid-circuit outcome, or a gate that takes one as an operand,
is a reaction the device's controller must make while the circuit runs, and
it has the outcome only some time after the readout. Each profile has a
`feedforward_latency` (an order of magnitude: 500 ns superconducting, 50 µs
trapped-ion, 1 ms neutral-atom, 50 ns photonic, 1 µs spin; set it in a
profile file to model a device). Gates and readouts take their profile's
times on a device clock; a reaction that comes sooner than the latency
stalls, and every live register decays for the rest of it, idle noise or
not. Photons wait in a fiber delay line, which loses
`delay_line_loss_db_per_km` (0.2 dB by default; light covers about 204 m
per microsecond). `--resources` reports the reactions, their depth and the
stalls.

A state in quantum memory (`qstore` to `qload`) decays as the memory does,
not as the processor's idle qubits: when it is loaded, it relaxes and
dephases for its whole stay on the device clock, with T1 = T2 = `t_mem`.
Each profile has a `t_mem` (1 ms superconducting, a 3D cavity memory; 1 s
trapped-ion, neutral-atom and spin); the photonic memory is the delay
line.

Superconducting leakage (`leakage_rate`, per gate on each qubit it
touches) is an erasure: the qubit's state is lost. Hardware that converts
leaks into erasures it detects heralds them, with probability
`erasure_herald_efficiency` (0 by default), and `qinfo rD, qS, erased, rA`
reads the heralded qubits, so a decoder knows where its errors are. The
trajectory method samples the heralds; the density-matrix method averages
erasures over shots and has none to read.

A quantum section (from the instruction that prepares a register to the
`qobserve` that ends it) is resampled from its final distribution only when
one run of it determines that distribution. A section that draws random
outcomes cannot be: one with a `qmeas`, a `qmeasp`, a `qreset` or a `qobserve ... sample`
in it, and every section under the trajectory noise method. Each shot replays
such a section from where it started. Every shot draws its own measurement
outcomes and noise from a seed derived from `rng_seed`, the section and the
shot number, so shots are independent of each other and a seeded run is
reproducible. Nothing random happens before the section's first random
instruction (without trajectory noise), so most shots replay from there: the
state every shot reaches is kept the first time (`--no-cache` replays every
shot from the start, with the same results).

### Parallel regions

`hfork` starts the thread count's threads (`--threads`, `#! threads N`); each
runs the code after it with its own copy of the classical registers and CMEM,
its own quantum registers and its own random-number stream, until `hmerge`,
after which thread 0 goes on alone. `hatms`/`hatme` delimit an atomic section:
all threads wait for each other there, then each executes it in turn, one at
a time, in thread-ID order.

A `.shared` section (laid out like `.data`) declares the CMEM cells all
threads share. Outside an atomic section they read the values last committed
and may not write them (a `SharedMemoryViolation`); inside it each thread, in
its turn, reads what the threads before it wrote and writes them, and the last
thread's `hatme` commits the writes. At `hmerge` the shared cells are copied
into thread 0's CMEM. See the [ISA reference](reference/isa.md), §5.3.

Quantum registers are thread-local, so no state may cross the region's
boundaries:

- No Q register may be live (prepared and not yet observed with `qobserve`)
  at `hfork`, nor in any thread at `hmerge`.
- Worker threads start with an empty QMEM and must leave it empty.

`cqam-run` reports a violation as an error naming the thread and register.
A thread that leaves the region before `hmerge` (a trap, `halt`, an error, the
cycle limit) or reaches `hmerge` breaks the barrier: threads waiting at
`hatms`/`hatme`, now or later, fail with an error naming it instead of waiting
forever.

### Noise Models

CQAM ships five built-in noise modalities covering the major QPU technology
families. Each modality applies a physically motivated combination of Kraus
channels — amplitude damping, phase damping, depolarizing, thermal relaxation,
and readout confusion — with parameters derived from published device
characteristics.

| Modality name | Technology | Reference device class |
|---------------|------------|------------------------|
| `superconducting` | Transmon qubits | IBM Eagle/Heron class |
| `trapped-ion` | Optical qubits in ion chains | Quantinuum `h2` class |
| `neutral-atom` | Rydberg tweezer arrays | QuEra/Harvard-MIT class |
| `photonic` | Dual-rail photonic qubits | PsiQuantum/Xanadu class |
| `spin` | Semiconductor spin qubits | Silicon quantum dots |

Activate a built-in modality by name:

```bash
cargo run --bin cqam-run -- program.cqam --noise superconducting
cargo run --bin cqam-run -- program.cqam --noise trapped-ion --shots 1000
```

#### Noise simulation methods

Two noise simulation methods are available:

- **`density-matrix`**: Applies Kraus operators directly to the density matrix
  rho via the channel E(rho) = sum_k K_k rho K_k†. Deterministic and exact
  for a given noise model, but scales as O(4^n).
- **`trajectory`**: Applies stochastic quantum jumps to a statevector. Each
  shot samples an independent trajectory through the channel. Scales as O(2^n)
  per shot and is preferred for high qubit counts with large shot counts.

A density matrix of n qubits takes 16·4^n bytes: 4 GiB at 14 qubits, 16 GiB at
15. Allocations over `max_density_matrix_gib` (default 8 GiB) fail with an
error naming the instruction, rather than exhausting memory; raise the limit
with `--max-dm-gib`, or use the trajectory method.

#### Traps and the fidelity check

`cqam-run` follows CQAM semantics: after each instruction, a register whose
purity has fallen below `fidelity_threshold` (default 0.95) raises a
`QuantumError` trap, and a trap with no handler halts the program (exit status
3). This holds with or without noise, so a noisy program either installs a
handler or lowers the threshold:

```
    setiv quantum_error, on_fidelity    # arithmetic (0), quantum_error (1), sync_failure (2)
    ...
label: on_fidelity
    ...                     # e.g. count the event, re-prepare, or give up
    reti
```

```bash
# Purity drops below 0.95 at the first noisy gate; the program's handler lets
# it go on, and the noise fails its check (exit status 1)
cargo run --bin cqam-run -- examples/error_correction/bitflip_code.cqam --noise superconducting
# Same run with the purity check off
cargo run --bin cqam-run -- examples/error_correction/bitflip_code.cqam --noise superconducting \
    --config <(echo 'fidelity_threshold = 0.0')
```

Under the trajectory method each trajectory is a pure state, whose purity
says nothing; the simulator records its quantum jumps instead (an error event:
a Pauli, a decay, a dephasing event, not the no-jump branch of a channel), and
`QuantumError` fires at a register's first jump since its preparation, as `df`
is set then. QPU backends report neither purity nor jumps.

Purity and jumps are the *ideal* monitor: what a simulator knows and no QPU
reports. `--monitor predicted` (`monitor = "predicted"`) applies the threshold
to what hardware can offer instead: the estimated success probability (ESP)
from calibration, the product over the register's noise since its preparation
(each gate's, idling's and mid-circuit readout's) of its chance of no error.
It costs nothing and is the same under both noise methods, but it is blind to
the state: a bit flip on |+> changes nothing, yet counts against it. It is
also only as good as the calibration: `--calibration <profile>` takes the
estimate from another profile than the noise the run simulates, as a device
whose calibration has drifted does (the noise still comes from `--noise`). A
preparation itself is not checked; the first operation after it is. Arithmetic
traps (e.g. division by zero) and `SyncFailure` follow the same rule. Worker
threads in an `hfork` region obey it too: an unhandled trap halts the worker,
`cqam-run` reports it after `hmerge`, and threads waiting at a barrier for a
halted worker fail with an error naming it instead of waiting forever.

#### Custom noise profiles via TOML

Any built-in noise model can be customized by writing a TOML file. The
`modality` field selects which noise model struct to instantiate; all remaining
fields override the default parameters for that modality (unspecified fields
retain their defaults).

Example custom superconducting profile:

```toml
# my_device.toml
modality = "superconducting"

t1 = 500e-6              # T1 relaxation time (seconds)
t2 = 350e-6              # T2 dephasing time (seconds)
single_gate_error = 1e-4 # single-qubit gate error (depolarizing)
single_gate_time  = 20e-9
two_gate_error    = 2e-3 # two-qubit gate error
two_gate_time     = 60e-9
readout_error     = [0.005, 0.015]  # [P(1|0), P(0|1)]
thermal_population = 0.005
feedforward_latency = 300e-9  # from a readout to acting on its outcome
```

```bash
cargo run --bin cqam-run -- program.cqam --noise my_device.toml --shots 1000
```

Six annotated example profiles are provided in `examples/noise_profiles/`:

| File | Modality | Device scenario |
|------|----------|----------------|
| `superconducting_transmon.toml` | `superconducting` | Next-generation tantalum-capacitor transmon with tunable-coupler CZ gates |
| `trapped_ion_optical.toml` | `trapped-ion` | Cryogenic Yb-171+ chain with optical qubits and Molmer-Sorensen gates |
| `neutral_atom_rydberg.toml` | `neutral-atom` | Cs-133 Rydberg tweezer array with zoned architecture |
| `photonic_fusion.toml` | `photonic` | Fusion-based photonic architecture with high-efficiency SNSPDs |
| `spin_silicon.toml` | `spin` | Silicon quantum dot spin qubits with isotopic purification |
| `superconducting_erasure.toml` | `superconducting` | Dual-rail erasure qubits: most errors heralded as erasures |

#### Noise channels

The channel library in `cqam-sim/src/noise/channels.rs` provides the
following Kraus operator constructors, all verified to satisfy the
completeness relation sum_k K_k† K_k = I:

| Channel | Function | Use |
|---------|----------|-----|
| Amplitude damping | `amplitude_damping(gamma)` | T1 energy decay: gamma = 1 - exp(-t/T1) |
| Phase damping | `phase_damping(lambda)` | Pure dephasing: lambda = 1 - exp(-t/T_phi) |
| Depolarizing (1q) | `depolarizing_single(p)` | Symmetric single-qubit error |
| Depolarizing (2q) | `depolarizing_two_qubit(p)` | 15-term two-qubit Pauli channel |
| Thermal relaxation | `thermal_relaxation(t1, t2, time, p_exc)` | Generalized amplitude damping + dephasing at finite temperature |
| Photon loss | `photon_loss(eta)` | Amplitude damping with gamma = 1 - eta |
| Bit flip | `bit_flip(p)` | X error with probability p |
| Readout confusion | `apply_readout_confusion(probs, p01, p10)` | Asymmetric measurement errors |

### Running on a QPU

`--backend` runs the program on a QPU instead of the simulator: `mock` (a
noiseless 27-qubit sampler, always built in), `ibm`, `ionq` or `iqm`. A
vendor client is compiled into `cqam-run` only with its feature, and
`--features ibm` also builds the Qiskit C library (see Build and Test):

```bash
cargo run --bin cqam-run -- examples/qpu/ghz.cqam --backend mock --seed 1
cargo run --features ionq --bin cqam-run -- examples/qpu/ghz.cqam --backend ionq
cargo run --features iqm --bin cqam-run -- program.cqam --backend iqm --qpu-device <alias>
cargo run --features ibm --bin cqam-run -- program.cqam --backend ibm
```

The quantum operations from a register's `qprep` to its `qobserve` are
buffered as a circuit. `qobserve` compiles it with `cqam-micro` to the
device's native gates and qubits, and runs it in jobs of a batch of shots
each, until the estimates it needs are precise enough or its shot budget is
spent:

- `dist` estimates every outcome's probability and gives the measured
  frequencies;
- `prob` estimates only the probability it asks for;
- `sample` takes one shot.

A circuit is compiled once: one compiled before, for the same calibration,
is taken from a cache, which the threads `hfork` starts share. A circuit
that differs from earlier ones only in its rotation angles (`qrot`, as a
sweep or a variational loop changes them) is not compiled either: the
compiled circuit is bound to the new angles, the same, bit for bit, as
compiling it would give. `--no-cache` compiles every circuit, with the
same results.

The estimates are precise enough when, with probability `--qpu-confidence`,
all of them are within `--qpu-error` of the true probabilities at once (each
estimated with a Bayesian posterior, under the Jeffreys prior). At the
defaults a 50/50 outcome takes about 3140 shots. Every observation has the
whole budget to itself; when observations spend it before converging,
`cqam-run` says so on stderr after the report (and still exits with status
0):

```
note: 1 of 1 QPU observation(s) spent the whole shot budget (200) before the estimates converged; a larger budget makes them more precise
```

| Option | Description |
|--------|-------------|
| `--backend <b>` | `simulation` (default), `mock`, `ibm`, `ionq` or `iqm` |
| `--qpu-device <name>` | IBM: a device name (default `ibm_torino`). IonQ: `simulator` (default), `qpu.forte-1`, ... IQM: the computer's alias, needed when the server has several. The mock: `dynamic` (see below) |
| `--qpu-shots <n>` | Shot budget of each observation (default 4096; mock 8192) |
| `--qpu-confidence <p>` | Probability that all estimates are within the error at once (default 0.95) |
| `--qpu-error <e>` | Largest error allowed in each estimated probability (default 0.02) |
| `--qpu-min-batch <n>` | Fewest shots per job, and the first job's (default 100) |
| `--qpu-max-batch <n>` | Most shots per job (default 1000, or the minimum if larger) |
| `--qpu-timeout <s>` | How long to wait for each job, in seconds (default: IBM 1800, IonQ and IQM 14400) |
| `--ibm-token <t>`, `--ibm-optimization-level <n>` | IBM credentials, and Qiskit's transpiler level, 0-3 (default 1) |
| `--ionq-api-key <k>` | IonQ credentials |
| `--iqm-server-url <url>`, `--iqm-token <t>` | The IQM Server, and its token if it needs one |

Credentials are never read from the `--config` file, and `--verbose` shows
them as `***`. Each provider looks for them in this order:

- IBM: `--ibm-token`, then `IBM_QUANTUM_TOKEN`, then the file
  `~/.qiskit/ibm_quantum_token`;
- IonQ: `--ionq-api-key`, then `IONQ_API_KEY`;
- IQM: `--iqm-server-url`, then `IQM_SERVER_URL` (required); `--iqm-token`,
  then `IQM_TOKEN`.

An empty environment variable or token file counts as unset.

`--seed` fixes the mock's shots, so a seeded mock run repeats. A QPU cannot do
everything the simulator does:

- `qencode` and `qmixed` fail with an error, as do `qstore` and `qload` of a
  state a gate has changed (`qptrace` works: the qubits it drops are never
  measured);
- a `qmeas` outcome is not known until the circuit runs (there is no
  mid-circuit feedback). A program that uses one while the circuit runs
  (to branch, as a gate's operand, or to print it) gets 0, and the outcome
  is fixed there by postselection: the observation of its circuit keeps
  only the shots where it read 0, so the results are those of the path 0
  picks, at the cost of the shots discarded (a note and `--resources` say
  how many were kept). A `qflip`, `qphase` or `qhadm` whose mask is
  exactly outcomes (one, copied or kept in CMEM, shifted by `ishl`, or several at
  different bits joined by `ior`) instead becomes CX, CZ or controlled-H
  from the measured qubits (deferred measurement), which keeps every
  shot, while only gates diagonal on a measured qubit have touched it. On
  a device that runs dynamic circuits (the mock with `--qpu-device
  dynamic`) such a gate is conditioned on the outcome inside the circuit
  instead, which also serves a measured qubit reset since, or the
  measured qubit itself (an active reset); a branch is still postselected,
  since the program runs one path. A use after its circuit has run
  unfixed, or past the run's 64th mid-circuit measurement, stops the
  program with an error instead of handing it a made-up value;
- `qmeasp` runs as a device without native parity measurement does: CNOTs
  gather the parity onto the highest selected qubit, it is read out, and
  the CNOTs are undone (2(k - 1) CNOTs for k qubits, each with its error;
  the simulator projects exactly);
- there is no state to inspect, so the ideal decoherence monitor has nothing
  to read: after a quantum operation df is unknown and a branch on it stops
  the program, as does a `qinfof`, and a `QuantumError` handler cannot fire
  (a note says so). `qinfo` works on every backend: it reads the program,
  not the state;
- a correction kept in the Pauli frame (`qframe`) needs no feedback while
  Clifford gates and measurements follow; a rotation or another operation
  that must wait for its outcomes fixes them by postselection, as a branch
  does;
  `--monitor predicted` estimates each register's success probability from
  the device's calibration instead (each operation compiled on its own, its
  native gates' and readouts' errors multiplied), and the trap and df follow
  that;
- `--noise` and `--noise-method` are errors; `--shots`, `--density-matrix`,
  `--engine` and `--precision` have no effect (a warning says so).

The [IBM QPU Backend](reference/IBM_integration.md) guide and the
[IQM backend setup](cqam-qpu-iqm/README.md) cover those providers in detail.

### cqam-dbg: Debug a CQAM program

```
cargo run --bin cqam-dbg -- examples/protocols/ghz_witness.cqam
cargo run --bin cqam-dbg -- program.cqam --density-matrix
cargo run --bin cqam-dbg -- program.cqam --no-tui         # a gdb-like prompt
cargo run --bin cqam-dbg -- program.cqam --noise superconducting --seed 7
cargo run --bin cqam-dbg -- program.cqam --noise examples/noise_profiles/spin_silicon.toml \
    --noise-method trajectory
```

| Option | Description |
|--------|-------------|
| `--no-tui` | Line mode: a gdb-like prompt instead of the panes |
| `-x, --command <file>` | Run the file's debugger commands first |
| `-e, --eval <cmd>` | Run a debugger command first |
| `--batch` | Run the commands, then exit |
| `--config <path>` | TOML config (same keys as `cqam-run`; the debugger runs once, so `shots` only chooses the automatic noise method, and `engine` and `precision` are ignored) |
| `--qubits <n>` | Default qubits per quantum register (overrides `#! qubits`) |
| `--max-cycles <n>` | Cycle limit (default 1,000,000, as in `cqam-run`) |
| `--density-matrix` | Represent quantum registers as density matrices |
| `--noise <model\|path>` | Built-in noise profile or `.toml` file (see Noise Models) |
| `--noise-method <m>` | `density-matrix` or `trajectory`; auto-selected from the register size if omitted |
| `--seed <n>` | RNG seed for measurements and noise trajectories (random if omitted) |
| `--monitor <m>` | Decoherence monitor: `ideal` (default) or `predicted` |
| `--max-dm-gib <n>` | Largest density matrix in GiB (default 8; 0 = unlimited) |
| `--no-cache` | Turn every cache off; the output is the same, only slower |

The debugger uses `cqam-run`'s configuration and defaults, so by default a
session behaves as `cqam-run` does with the same settings. Settings that make
a run depart from that are opt-in, shown in the status bar (`≠cqam-run`), and
summarized when the program ends.

Commands are typed at the prompt (any case, unambiguous prefixes accepted);
`help` lists them all and `help CMD` explains one:

```
step [N]                                   # N instructions (F10 or Space: one)
next                                       # step over a call
finish                                     # run until the current call returns
continue                                   # run to a breakpoint or the end (F5)
run to loop                                # run until the PC reaches a label or address
break loop if r3 == 42                     # also: break ADDR, break line N, break class NAME
tbreak loop                                # a breakpoint deleted when first hit
delete 1                                   # or: delete all, enable N, disable N
watch r3                                   # stop when a register changes; unwatch r3|all
print CMEM[100..108]                       # a register, a cell or a range of cells
display r3                                 # print it after every stop; undisplay N|all
set var r3 = 7                             # write an r, f or z register or CMEM[ADDR]
list                                       # the code around the PC; list LABEL|ADDR|line N
info registers                             # also: breakpoints, psw, quantum, stack, status, ...
```

The backend can also be changed inside the debugger. Each change restarts the
program, keeping breakpoints and watchpoints:

```
set backend sv|dm                          # statevector or density matrix
set noise superconducting                  # built-in profile, a .toml path, or none
set noise-method auto|density-matrix|trajectory
set seed 42                                # or: set seed random
info backend                               # representation, noise, method, seed
```

The seed is kept across restarts, so a session replays the same measurement
outcomes and noise trajectories.

Traps with no handler (see Traps and the fidelity check) pause execution where
`cqam-run` would halt, with the trap, its PC and a hint in the OUTPUT pane and
`TRAP` in the status bar. Resuming halts, as `cqam-run` does. To run past a
trap instead, for example to see what the rest of a noisy program does:

```
trap                                       # show the trap settings (also: info traps)
trap quantum ignore                        # run past QuantumError; the run now differs from cqam-run
trap all halt                              # halt at once, without pausing first
trap arith stop                            # the default: pause, then halt on resume
set fidelity-threshold 0.8                 # applies at once and after restarts; 0 = off
```

Choosing `ignore`, changing `fidelity-threshold` mid-run, or writing a value
with `set var` is recorded: the status bar shows `≠cqam-run` and the end of the
run lists each departure.
Changing the threshold before running, or restarting after changing it, matches
`cqam-run` run with that threshold. Worker threads always halt on unhandled
traps; the debugger reports them after `hmerge`.

Other limits can be raised for a session: `set max-cycles N` (a run stopped at
the limit can then go on; worker threads get the new limit at the next `hfork`)
and `set dm-limit GiB` (0 = unlimited).

Long runs (`continue`, `step N`, `next`, `finish`, `run to`) keep the interface
responsive: panes scroll, commands can be typed, and Ctrl+C interrupts. Tab to
the CODE pane to move a cursor with the arrow keys; `f9` toggles a breakpoint at
the cursor, `f4` runs to it, and Esc returns to the PC.

Between `hfork` and `hmerge`, all threads stop together. When execution stops (a
step, a breakpoint, Ctrl+C), the worker threads stop before their next
instruction. A breakpoint reached by any thread stops them all and shows that
thread. `continue`, `next`, `finish` and `run to` run every thread. `step`
steps thread 0 alone; the others run only while thread 0 waits for them at
`hatms`, `hatme` or `hmerge`. Such waits never freeze the debugger: the status
bar says what thread 0 is waiting for, and Ctrl+C interrupts.

```
info threads                               # each thread's PC, cycles and state
thread 2                                   # show thread 2 in the panes
step                                       # step thread 2 alone
thread 0                                   # back to thread 0
```

The status bar summarizes the region, e.g. `hfork x4: 2 paused, 1 at hatms`.
Each thread has its own quantum registers: the QUANTUM pane and `print Qn` show
the selected thread's, read from a worker's own backend while it is paused.
`next`, `finish` and `run to` follow thread 0.

#### Line mode

With `--no-tui`, or when stdin or stdout is not a terminal, the debugger
reads commands at a prompt, as gdb does. Each stop prints where execution
stands, displays follow it, and the program's output comes between:

```
(cqam-dbg) break size
Breakpoint 1 set at size (0x0004)
(cqam-dbg) display r13
1: R13 = 0 (0x0000000000000000)
(cqam-dbg) continue
** Breakpoint 1 hit at PC 0x0004 **
=> 0004 <size>  line 49  size:
1: R13 = 1 (0x0000000000000001)
(cqam-dbg) delete 1
Breakpoint 1 deleted
(cqam-dbg) tbreak report
Temporary breakpoint 2 set at report (0x0039)
(cqam-dbg) continue
5 qubits: P(0...0) + P(1...1) = 1.0000, <X...X> = 1.0000
** Temporary breakpoint 2 (now deleted) hit at PC 0x0039 **
=> 0039 <report>  line 110  report:
1: R13 = 32 (0x0000000000000020)
```

The commands are the TUI's; `list` and `info status` show what its panes and
status bar would. gdb's names work too (`si`, `ni`, `r`, `l`, `bt`, `until
LOC`, `tb`), and an empty line repeats `step`, `next`, `finish`, `continue` or
`list`. At a terminal, the prompt edits lines (arrows, Home/End, Ctrl+A/E/U/K/W)
and Up/Down recall earlier ones. Ctrl+C interrupts a run, or discards the line
being typed; Ctrl+D or `quit` ends the session. The program's stderr and the
debugger's errors go to stderr, everything else to stdout.

Commands can also come from files (`-x`, one a line, `#` comments) and the
command line (`-e`). They run in the order given, up to the first that fails,
before the prompt appears. With `--batch` there is no prompt: the commands run
(or, without any, stdin's lines), and the exit status is 1 if one failed, else
the program's `ecall exit` status, else 0:

```
cargo run --bin cqam-dbg -- --batch -e 'tbreak report' -e continue -e 'print f1' \
    examples/protocols/ghz_witness.cqam
cargo run --bin cqam-dbg -- --batch program.cqam < commands.txt
```

### cqam-as: Assemble or disassemble

```
# Assemble text source to binary .cqb
cargo run --bin cqam-as -- --assemble <file.cqam> [-o <output.cqb>] [--debug] [--strip]

# Disassemble binary .cqb back to text (to stdout without -o)
cargo run --bin cqam-as -- --disassemble <file.cqb> [-o <output.cqam>]
```

The `.cqb` binary format uses a fixed 12-byte header (magic, version, entry
point, code length) followed by 32-bit instruction words, then sections for
the `.data`, `.shared` and `.private` contents and the pragmas, and, with
`--debug`, the label names that disassembly restores (see the
[ISA reference](reference/isa.md), §6). A `.cqb` runs as its source does.

| Option | Description |
|--------|-------------|
| `--debug` | Include debug symbol table (label names) in `.cqb` output |
| `--strip` | Remove label pseudo-instructions from the binary word stream |

The disassembly of a stripped binary has no labels: jump, call and `setiv`
targets read `@N`, the address of instruction N. It assembles back to the same
code, and a stripped binary runs like its source.

Example:

```bash
cargo run --bin cqam-as -- --assemble examples/tour/qrng.cqam -o out.cqb --debug
cargo run --bin cqam-as -- --disassemble out.cqb
```

### cqam2qasm: Convert to OpenQASM 3.0

```
cargo run --bin cqam2qasm -- <file.cqam> [OPTIONS]
```

| Option | Description |
|--------|-------------|
| `-o, --out <file>` | Output file path (default: stdout) |
| `--fragment` | Emit body only — no header, no declarations, no kernel or gate subroutine definitions (the body still calls them) |
| `--expand` | Write each kernel's circuit inline (the default without `--fragment`) |
| `--no-expand` | Call kernels as subroutines instead (the default with `--fragment`) |
| `--strict` | Refuse a program with an instruction the QASM does not implement |
| `--doc` | Print the instruction mnemonics by class |

Example:

```bash
cargo run --bin cqam2qasm -- examples/qpu/ghz.cqam -o ghz.qasm --expand
cargo run --bin cqam2qasm -- examples/qpu/teleportation.cqam --fragment
```

## Assembly Language

### Letter case

Mnemonics, register names, `label:`, directives, pragmas and keyword operands
(kernels, flags, `ecall` procedures, reduction functions, observation modes,
distributions, rotation axes, trap names) may be written in any case:

```
label: loop
    iadd r2, r2, r1          # same as IADD R2, R2, R1
    qkernel grov, q0, q0, r3, r4
    jmpf zf, loop
    ecall print_int
```

Names keep their case: `loop` and `Loop` are different labels, and `@msg` and
`@Msg` refer to different data labels.

### Labels

A jump target is a name followed by a colon, on its own line or before an
instruction. `label: name` is the same thing:

```
loop:
    iinc r2
    icmp r2, r3
    jlt loop
done: halt
```

A name starts with a letter or `_` and continues with letters, digits and `_`.

### Named constants

`.equ name, value` names a number. Use it anywhere a number goes, as `@name`:
in instructions and in data directives. It can appear in any section, before or
after its uses.

```
.equ steps, 10
.equ base, 200

.data
    .org @base
table:
    .i64 @steps, 0, 0

.code
    ildi r5, @steps
```

The value is an integer (decimal or `0x` hex, optionally signed) or a decimal
float (for `.f64`). A name is either a constant or a data label, not both.

### Data Section

CQAM programs may include a `.data` section before `.code` for declaring
initialized classical memory (CMEM) contents. The assembler processes data
directives and populates CMEM before execution begins.

```
.data
    .org 200
my_label:
    .c64 1.0j0.0, -1.0j0.0,
         0.5j0.5,  0.0j1.0

    .org 1000
msg:
    .ascii "Hello, CQAM!\n"

.code
    ildi r0, @my_label       # r0 = 200 (CMEM base address)
    ildi r1, @my_label.len   # r1 = 4 (number of complex entries)
    ildi r0, @msg
    ildi r1, @msg.strlen     # r1 = 13: the text, without the NUL
    ecall print_str
    ...
```

A label and its directive can share a line: `msg: .ascii "Hello\n"`.

#### Directives

| Directive | Description |
|-----------|-------------|
| `.org N` | Advance the allocation pointer to CMEM address N |
| `.ascii "str"` | Store the string's UTF-8 bytes, one per CMEM cell, NUL-terminated (the string's text keeps its case) |
| `.asciiz "str"` | Alias for `.ascii` |
| `.i64 v1, v2, ...` | Store literal i64 values |
| `.f64 v1, v2, ...` | Store f64 values as bit-cast i64 |
| `.c64 z1, z2, ...` | Store complex values in `aJb` format (2 CMEM cells per entry) |

#### Complex Literals (`.c64`)

The `.c64` directive stores complex numbers in the format `realJimag` (or
`realJImag` — case-insensitive separator). Each entry occupies two consecutive
CMEM cells: `f64::to_bits(re) as i64` at the base address and
`f64::to_bits(im) as i64` at base+1.

Supported number formats include integers, decimals, and scientific notation:

```
.c64 1.0j0.0              # 1 + 0i
.c64 -1.5j2.5             # -1.5 + 2.5i
.c64 1.5e-3j-2.0e1        # 0.0015 - 20.0i
.c64 0j1.0                # pure imaginary
.c64 3.14j0               # pure real
```

**Line continuation:** A trailing comma continues the `.c64` directive on the
next line. This avoids long lines when declaring large arrays:

```
.c64 1.0j0.0,  1.0j0.0,  1.0j0.0,  1.0j0.0,
     1.0j0.0, -1.0j0.0,  1.0j0.0,  1.0j0.0
```

#### `@` References

Labels defined in `.data` or `.shared`, and `.equ` constants, are referenced
with the `@` prefix:

| Syntax | Resolves to |
|--------|-------------|
| `@label` | CMEM base address of the label |
| `@label.len` | Logical entry count (for `.c64`, the number of complex entries, not CMEM cells; for `.ascii`, the cells including the NUL) |
| `@label.strlen` | Cells before the first NUL: the length to pass to `print_str` |
| `@name` | The value of the constant `name` |

Code can use every label and constant. A data directive can use constants and
the labels defined above it, so a parameter block can point at a table:

```
.data
    .org 100
cycle:
    .i64 1, 2, 3, 0
params:
    .i64 10, 0, @cycle, 0, @cycle.len   # sub-kernel, power, table, -, qubits
```

`.shared` directives can also use every `.data` label. An unknown name is an
error. `@` inside strings and comments is left alone, and `@N` with digits is
instruction N, counting label lines (disassembled stripped binaries write jump
targets that way).

### Pragmas

Pragmas are lines that start with `#!`, usually at the top of a `.cqam` file
(any line will do), and set program-level metadata consumed by the runner
before execution. An unknown pragma is ignored:

| Pragma | Effect |
|--------|--------|
| `#! qubits N` | Default qubit count per `qprep` for this program |
| `#! threads N` | Default thread count for `hfork` in this program |

CLI flags override pragmas; pragmas override the config file default.

## Example Programs

[`examples/README.md`](examples/README.md) is the guide to the example
programs, in reading order. Each program in its topic folders explains its
idea in its header, prints what it found next to the exact value, and ends
with `check: ok` (or `check: failed` and exit status 1); the tests run each
one as its header says.

| Folder | Programs | Contents |
|--------|----------|----------|
| `examples/tour/` | 11 | the machine, one area at a time |
| `examples/protocols/` | 11 | entanglement at work |
| `examples/algorithms/` | 15 | textbook algorithms, each checked against the classical answer |
| `examples/hybrid/` | 6 | measurements that steer the computation |
| `examples/variational/` | 5 | quantum states in classical optimization and learning |
| `examples/simulation/` | 3 | time evolution under a Hamiltonian |
| `examples/error_correction/` | 5 | codes that find and undo errors without looking at the state |
| `examples/noise/` | 5 | noise measured and mitigated |
| `examples/parallel/` | 3 | threads in hybrid workflows |
| `examples/qpu/` | 2 | programs for hardware |
| `examples/noise_profiles/` | 6 | noise models for `--noise` |

The tour covers printing, flags, traps, kernels, gates, complex numbers,
mixed states and threads. The protocols are a GHZ witness, a GHZ state in
constant depth with feedback, teleportation, superdense coding, CHSH, BB84,
entanglement swapping, a repeater chain, entanglement distillation, a
rotation by measurements on a photonic cluster, and a CNOT between two QPUs.
The algorithms are Deutsch-Jozsa, Bernstein-Vazirani, Simon, Grover, the
QFT, phase estimation, quantum counting, amplitude estimation, Shor, a
quantum walk, the swap test, a reversible adder, state tomography, HHL for a
linear system, and quantum signal processing with fixed-point search.

The hybrid programs are iterative phase estimation, search with an unknown
number of solutions, minimum finding, repeat-until-success gates, T gates by
magic-state injection, and Wald's sequential test, which tells two
preparations apart shot by shot. The variational ones are VQE, ADAPT-VQE, QAOA for MaxCut, a quantum
kernel and a variational classifier; the simulation ones, product formulas
of first and second order, spectroscopy from a time signal, and the Trotter
steps a noisy device affords. Error correction has the three-qubit bit-flip
and phase-flip codes, a memory experiment decoded round by round, a
real-time decoder's backlog, and a syndrome read as a decoherence flag;
noise has readout error mitigation, zero-noise extrapolation, randomized
benchmarking, three decoherence monitors compared, and what erasure
detection is worth. The parallel programs split shots, the hydrogen
molecule's binding curve and QAOA's starting points over threads; the qpu
ones are a GHZ smoke test and teleportation with deferred measurement.

Run any example:

```bash
cargo run --bin cqam-run -- examples/tour/qrng.cqam --print-final-state
cargo run --bin cqam-run -- examples/protocols/chsh.cqam --shots 4000
cargo run --bin cqam-run -- examples/variational/vqe.cqam --resources
cargo run --bin cqam-run -- examples/algorithms/grover.cqam --density-matrix
cargo run --bin cqam-run -- examples/parallel/parallel_shots.cqam --threads 8
```

## Register Architecture

| File | Size | Element type | Description |
|------|------|--------------|-------------|
| `r0-r15` | 16 | i64 | Integer general-purpose registers |
| `f0-f15` | 16 | f64 | Floating-point general-purpose registers |
| `z0-z15` | 16 | C64 | Complex general-purpose registers |
| `h0-h7` | 8 | HybridValue | Hybrid bridge: holds what `qobserve` (or shot mode) leaves: a distribution, a probability, an outcome or a histogram |
| `q0-q7` | 8 | QRegHandle | Quantum register handles (live quantum states) |
| CMEM | 2^20 (1M) | i64 | Classical random-access memory |
| QMEM | 256 | QRegHandle | Quantum memory (stored quantum states) |
| PSW | 1 | flags | Program Status Word: condition codes, traps, quantum flags |
| CS | - | usize stack | Call stack for subroutine linkage |
| ISR | 3 | usize table | Interrupt service routine vector table: a handler per maskable trap (`arithmetic`, `quantum_error`, `sync_failure`), set by `setiv` |

`HybridValue` variants:
- `Empty` — not yet written
- `Dist(Vec<(u64, f64)>)` — full Born-rule distribution over basis states (`qobserve ... dist`)
- `DeviceDist` — a distribution left on the GPU that computed it (`--engine wgpu`); `hreduce` reduces it there, and anything else reads it back as a `Dist`
- `Float(f64)` — one basis-state probability (`qobserve ... prob`)
- `Int(i64)` — one sampled outcome (`qobserve ... sample`)
- `Hist(ShotHistogram)` — shot-sampled outcome histogram (from `--shots N`)

On a QPU, `Dist` and `Float` hold measured frequencies, and there is no
`Hist`.

`hreduce` reads an H register and writes its result to an R, F or Z register.

## Quantum Backend Interface

The `QuantumBackend` trait in `cqam-core/src/quantum_backend.rs` is the
sole interface between the VM and any quantum execution engine. It uses
an opaque handle model: the VM stores `QRegHandle(u64)` values in `q0-q7`
and QMEM slots, and the backend maps handles to its internal state
representation.

The `SimulationBackend` in `cqam-sim/src/backend.rs` is the reference
implementation, backed by `QuantumRegister` (Pure/Mixed dispatch). The
`CircuitBackend` in `cqam-circuit` is the QPU implementation: it buffers the
operations into a circuit, compiles it with `cqam-micro`, and runs it on a
`QpuBackend` (`cqam-qpu`), which `MockQpuBackend` and the `cqam-qpu-ibm`,
`cqam-qpu-ionq` and `cqam-qpu-iqm` crates implement (see Running on a QPU).

The trait groups methods into seven categories:

| Category | Methods |
|----------|---------|
| State preparation | `prep`, `prep_from_amplitudes`, `prep_mixed`, `prep_product_state` |
| Gate / kernel application | `apply_kernel`, `apply_single_gate`, `apply_two_qubit_gate`, `apply_custom_unitary`, `apply`, `apply_in_place` |
| Observation / measurement | `observe`, `measure_qubit`, `apply_teleportation_noise` |
| Composite operations | `tensor_product`, `partial_trace`, `reset_qubit` |
| Handle lifecycle | `clone_state`, `replace_state`, `release`, `num_qubits`, `dimension`, `max_qubits`, `capabilities`, `flush` |
| Random streams | `set_rng_seed`, `fork_rng`, `fork_thread` |
| State inspection | `purity`, `is_pure`, `diagonal_probabilities`, `get_element`, `amplitude`, `probabilities_in`, `amplitudes_in`, `row_elements` |

The `apply_teleportation_noise` method is called by `qstore` and `qload` when a
noise model is active. Its default implementation is a no-op (perfect Bell
pairs). `store_in_memory` and `load_from_memory` mark a state's stay in
QMEM, so the simulator decays it as the memory does; their defaults do
nothing. Each noise modality provides a `bell_pair_fidelity()` value that
controls the strength of the depolarizing channel applied during teleportation,
and a `bell_pair_success()`: under the photonic profile a fusion succeeds with
`fusion_success_prob`, heralded, and `share_bell_pair` retries a failed one,
each attempt costing a pair of the budget.
`clone_state` is used by `qstore` and `qload`, and by a masked gate with an
empty mask whose destination differs from its source.

`prep_product_state` serves `qpreps` and `qprepsm`. `fork_rng` and
`fork_thread` give each `hfork` thread its own random stream (and a worker
its own empty backend), so a seeded run is reproducible. A backend whose
states live on a device (the GPU) reads back only what is asked for through
`probabilities_in`, `amplitudes_in` and `row_elements`, and `flush` waits for
the work it has queued.

The `apply_*` methods return a new handle and leave the source unchanged.
When an instruction writes back to its source register (`qkernel q0, q0, ...`,
`qhadm q0, q0, r1`) the VM calls `apply_in_place` instead, with a batch of
`RegisterOp`s; the simulator then updates the state without copying it. Its
default implementation uses the `apply_*` methods and `replace_state`.

## Reference Documentation

| Document | Contents |
|----------|----------|
| [ISA Reference Card](reference/isa.md) | Complete instruction table, encoding formats, all named constants, binary file format |
| [Machine Specification](reference/spec.md) | Register files, memory banks, PSW, interrupt model, quantum simulation model (dual backends, fidelity metrics), hybrid execution model, formal operational semantics |
| [Binary Opcode Reference](reference/opcodes.md) | 32-bit word layout, opcode table, bit-field assignments for all encoding formats |
| [QASM Generation Semantics](reference/qasm.md) | Codegen pipeline, emit modes, kernel circuits |
| [Instruction Examples](reference/examples.md) | Text-format syntax for every instruction with annotated usage examples |
| [Printing Reference](reference/printing.md) | The `ecall` procedures: format strings, histogram modes, dumps, `exit`, JSON output |
| [Changelog](CHANGELOG.md) | What each release changed; ISA changes under *ISA* |
| [IBM QPU Backend](reference/IBM_integration.md) | Building against the Qiskit C library, authentication, the execution pipeline, the adaptive shot loop, troubleshooting |
| [IQM backend setup](cqam-qpu-iqm/README.md) | Running on IQM Radiance through IQM Server |
| [cqam2qasm](cqam2qasm/README.md) | The OpenQASM 3.0 translator's options and output |
| [Vim](vim/cqam-syntax/README.md), [VS Code](vscode/cqam-syntax/README.md) | Syntax highlighting for `.cqam` files |

API documentation from inline Rust doc comments:

```bash
cargo doc --no-deps --open
```

## Disclaimers

This repository was developed with AI coding assistance using Claude Code v2.1.68 under Opus 4.6. The architecture design was entirely devised by the author, and an agentic pipeline was created to translate the architecture into code design, implementation, critique and debugging tasks divided into multiple phases. Agents were driven by conservative and precise prompts in which high friction to change the implementation was the default behavior when facing test errors. Corrections to the code structure, details and extensive review of the source code was performed by the author. Any errors that remain are the author's.

## Acknowledgments


Open-source contributions to this code from July 2026 and onwards are supported by the Laboratory Directed Research and Development (LDRD) Program at Oak Ridge National Laboratory (ORNL). This manuscript has been authored by UT-Battelle, LLC, under contract DE-AC05-00OR22725 with the US Department of Energy (DOE). The US government retains and the publisher, by accepting the article for publication, acknowledges that the US government retains a nonexclusive, paid-up, irrevocable, worldwide license to publish or reproduce the published form of this manuscript, or allow others to do so, for US government purposes. DOE will provide public access to these results of federally sponsored research in accordance with the DOE Public Access Plan (https://www.energy.gov/doe-public-access-plan).

This project was partially funded by the IBM-Illinois Discovery Accelerator Institute for the UIUC component of performance up to before July 2026.

## Related literature

Núñez-Corrales, S., Di Matteo, O., Dumbell, J., Edwards, M., Giusto, E., Pakin, S. and Stirbu, V., 2025, August. [Productive Quantum Programming Needs Better Abstract Machines](https://ieeexplore.ieee.org/abstract/document/11250286). *In 2025 IEEE International Conference on Quantum Computing and Engineering (QCE)* (Vol. 1, pp. 816-826). IEEE.

## License

Apache 2.0.
