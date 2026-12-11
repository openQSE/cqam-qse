# Changelog

What changed in each release of CQAM. Before 1.0, a minor release (0.x.0)
may change the ISA, a tool's options or the library API, and lists each such
change here; a patch release (0.x.y) changes none of them.

## 0.3.0 (2026-12-11)

Caches at every level of the toolchain, so that a run computes once what
does not change: compiled circuits and their templates, each op's
decomposition, the mock QPU's outcome distributions, the simulator's
unitarity checks and shot mode's replay. Each cache is bounded in entries
and bytes, `--verbose` counts what it did, and `--no-cache` turns all of
them off. No cache changes a result: a seeded run prints the same with and
without them, and the tests check this on every example. **The ISA is
unchanged, at version 0.2**; the release is a minor one for its new tool
option and its library API changes.

### Tools

- `cqam-run` and `cqam-dbg` take `--no-cache`, which turns every cache off.
  No cache changes a result, so a seeded run's output is the same either way.
- `cqam-run --verbose` prints what the caches did: the hits, misses and
  evictions of the compiled circuits (with the time compiling took), the
  circuit templates, the compiler's op cache, the mock QPU's
  distributions, the simulator's `qcustom` checks and shot mode's section
  checkpoints. It prints only the caches a run looked anything up in.

### Simulation

- In shot mode, a random section's shots replay from its first random
  instruction (`qmeas`, `qmeasp`, `qreset` or a sampled `qobserve`)
  instead of from its start. Nothing before that instruction draws a random
  number, so every shot reaches the same state there, which is kept the
  first time; each shot then draws its own outcomes, as before. Sections
  under trajectory noise, which draws at every gate, replay from their
  start. A 12-qubit section with a 200-round prefix took 42 s at 2000
  shots, and takes 0.4 s; all 66 examples give the same output either way.
- The simulator keeps the `qcustom` matrices it found unitary, up to 16 in
  64 MiB, and does not check a repeated one again: the check is O(dim³),
  against the O(dim²) of comparing the matrix. A matrix that is not
  unitary fails every time. A 9-qubit `qcustom` applied 20 times took 6.0 s
  and takes 0.45 s.

### QPU

- The mock QPU keeps the outcome distribution of each circuit (and dynamic
  program) it ran, up to 16 of them in 64 MiB, and draws a repeated
  circuit's shots from it instead of simulating the circuit again. A
  distribution is computed deterministically, so the shots are those a new
  simulation would give. `hfork` workers share the cache. A program that
  runs a circuit shot by shot gains most: `amplitude_estimation` at 6
  qubits took 28 s and takes 1.8 s; `simon`, 38 s and 7.6 s.
- The threads `hfork` starts share the compiled-circuit cache: a circuit
  one thread compiled, the others find, where each worker's backend began
  with an empty cache. `parallel_shots` on four threads compiles 4
  circuits instead of 4000. `--verbose` counts every thread's lookups
  (it counted thread 0's).
- The compiler keeps each op's decomposition into standard gates, up to
  256 ops in 64 MiB, so an expensive one is done once for programs that
  differ elsewhere: a sweep of 50 programs around one 8-qubit permutation
  compiles in 3.9 s instead of 5.4 s. The predicted monitor's circuits of
  one op are kept there too, rather than in the circuit cache, which they
  crowded programs out of.
- A program that differs from earlier ones only in its one-qubit gates'
  angles (`qrot`, as a sweep or a variational loop changes them) is not
  compiled: the circuit compiled for other angles is bound to its angles,
  each native angle computed again by the operations that computed it,
  so the circuit is the one compiling gives, bit for bit. A structure gets
  its template on its second miss. Where new angles would change what the
  compiler does (an Rz that vanishes), the program is compiled.
  `variational_classifier` on the mock compiles in 0.004 s instead of
  0.107 s, and runs in 0.53 s instead of 0.65 s. Angles in a kernel's
  parameters (`qkernel diag`, as `qaoa_maxcut` and `vqe` use) are part of
  the structure: those programs still compile each time.

### Fixed

- A compiled circuit is cached for the calibration it was routed with. The
  cache was keyed by the program only, so a pipeline given a different
  calibration could return a circuit routed for the old error rates.
  `CircuitBackend` now fetches the device's calibration once, for every
  compile, instead of again for each circuit.
- A `qcustom` of four or more qubits compiles for a QPU when its matrix is
  structured, such as a cyclic shift of the basis states or the 5-qubit
  QFT. Synthesis failed on these ("a factorization did not converge"):
  where cosines and sines of a split were equal, or a sine was near zero,
  one factor's columns were completed wrongly. Synthesized circuits are
  also more exact, within 1e-11 of the matrix where they were within
  4e-10.

### Library API

The crates' Rust API is not stable before 1.0. This release's breaking
changes: `circuit_ir::Param` has a new variant, `Traced`, and `QpuMetrics`
new fields (neither type is `non_exhaustive`); `program_key` takes the
calibration's bits; `cqam_micro::cache::CircuitCache` is gone, for `Lru`;
`MicroProgram::encode` moved out of `cqam_micro::cache`; and a clone of a
`CompilationPipeline` shares its cache. The new `QpuBackend` methods have
defaults. In full:

- `cqam_core::lru`: `Lru`, the bounded cache the toolchain's caches share,
  with `CacheLimits` (entries and bytes) and `CacheStats`. It replaces
  `cqam_micro::cache::CircuitCache`, whose byte size was not bounded.
- `QpuMetrics` adds `cache_misses`, `cache_evictions` and `compile_secs`.
- `cqam_core::lru::ExactKey`, a key compared bit for bit, and its
  `Encoder`; `MicroProgram::encode` (moved from `cqam_micro::cache`) and
  `native_ir::Circuit::encode` write one. `cqam_micro::cache::ProgramKey`
  is an `ExactKey`.
- `QpuBackend::set_cache_limits` and `QpuBackend::cache_stats`, for a
  backend's own cache (by default it has none);
  `CircuitBackend::set_qpu_cache_limits` and `qpu_cache_stats`.
- `cqam_micro::cache::program_key` takes the calibration's bits
  (`calibration_bits`) besides the program.
- `CompilationPipeline::set_cache_limits`, `CircuitBackend::set_cache_limits`
  and `CircuitBackend::compile_metrics`; `RunResult::caches`;
  `SimConfig::no_cache`.
- `SimulationBackend::set_cache_limits` and `SimulationBackend::cache_stats`,
  for its cache of `qcustom` matrices found unitary
  (`backend::UNITARY_CHECK_CACHE`); `configure_sim_backend` turns it off
  under `SimConfig::no_cache`.
- A clone of a `CompilationPipeline` shares its cache (it began empty);
  `set_passes` gives the pipeline a cache of its own.
  `CompilationPipeline::shared_cache_stats` and `shared_compile_secs`,
  and `CircuitBackend::shared_compile_stats`, count every sharer's.
- `cqam_micro::cache::OpCache` (`OP_CACHE`), `PassContext::op_cache`,
  `decompose_to_standard_cached`, `CompilationPipeline::synthesize_op`,
  `set_op_cache_limits` and `op_cache_stats`;
  `CircuitBackend::set_op_cache_limits` and `op_cache_stats`;
  `circuit_ir::Op::encode`.
- `circuit_ir::Param::Traced`, a value the compiler traces; the
  `cqam_micro::trace` module (`Tape`, `Node`, `Angle`, `Trace`, `Guard`);
  `native_map::map_to_native_traced`, `optimize::optimize_traced`,
  `PassContext::trace`; `Pass::traces` (by default `false`: a custom pass
  turns templates off) and `PassManager::traces`;
  `CompilationPipeline::template_stats` and
  `CircuitBackend::template_stats`.

## 0.2.0 (2026-12-10)

The first release of this repository: the more than 600 commits since 0.1.0,
the commit it was forked from. **The ISA is fixed at version 0.2.**
`reference/isa.md`, `reference/spec.md` and `reference/opcodes.md` describe
it, and a later change to it will be listed here under *ISA*.

### ISA

New instructions, at opcodes that were unassigned:

| Opcode | Instruction | What it does |
|--------|-------------|--------------|
| 0x50 | `qmeasp rD, qS, rMask` | Measures the parity of the masked qubits; the state stays coherent within the parity sector |
| 0x5F | `qinfo rD, qS, SEL, rA` | Reads what the program's own instructions say about a register: entangled blocks, known qubits, their values, the Pauli frame, erasures |
| 0x6B | `qinfof fD, qS` | Reads the decoherence monitor on a register |
| 0x6C | `qframe qS, rX, rZ` | Records Pauli corrections in the register's frame instead of applying them |

New `ecall` procedures: `exit` (7) ends the program with an exit status;
`eprint_str` (8) is `print_str` to stderr; `dump_state` (9) prints a quantum
register's state; `print_array` (10) prints an array from memory.

Changed operands and memory. These keep 0.1.0's programs and `.cqb` files
valid:

- `qkernel diag` and `perm` take an optional sixth operand, the first qubit of
  the range their table acts on. It is encoded in five spare bits that are
  zero in older binaries.
- `qfft` and `qift` transform the qubits that `ctx0` and `ctx1` select
  (`0, 0` is the whole register, as before).
- CMEM has 2^20 cells (it had 65,536), addressed by 20 bits. The `.cqb`
  format is now version 3, with wider section fields; versions 1 and 2 still
  read.

Changed semantics: programs may notice these.

- A quantum instruction whose destination differs from its source moves the
  state: the source register is left empty. Before, the simulator copied it.
  `qptrace` now consumes its source.
- Every thread runs an atomic section (`hatms`..`hatme`) in turn, in
  thread-ID order. Before, one thread ran it while the others skipped it.
  A quantum instruction inside one is an error.
- Between `hfork` and `hmerge`, each thread has its own quantum registers and
  QMEM, which start empty. A parallel region's output prints in thread
  order. Traps fire in worker threads too: an unhandled one halts the
  worker, and is reported with thread 0's at `hmerge`.
- `qprep bell` fills a full-width register, with the pair on qubits 0 and 1.
  `bell` and `ghzs` need at least two qubits.
- `qtensor` of a register with itself is refused, because no-cloning
  forbids it.
- `nw` stays set until a named preparation (`qprep`, `qprepr`, `qprepn`)
  clears it. `qmixed` and `qencode` set the PSW from the register they make.
- `qobserve ..., prob` and `qmeas` include the noise model's readout error,
  as `dist` and `sample` did.
- `hreduce varnc` of a single value is 0.
- `.ascii` stores UTF-8 bytes, one per cell (it stored code points). Strings
  that are not UTF-8, and cells that are not bytes, stop `print_str`.
- Measurement tags: every value records the mid-circuit outcomes it depends
  on. On a QPU, which cannot feed back an outcome mid-circuit, using one
  either fixes it at 0 by postselection or stops the run. It no longer
  silently uses 0.
- Out-of-range qubit indices and kernel tables, integer edge cases
  (`idiv`, `imod`, sizes), and `.data` or `.shared` beyond CMEM are errors,
  not panics or wrapped addresses. `.shared` may not overlap `.data`.

The assembler:

- It accepts mnemonics, registers, directives and keyword operands in any
  case; label names stay case-sensitive.
- `.equ name, value` defines a constant, used as `@name`.
- `name:` defines a label on its own or before an instruction.
  `@label.strlen` gives a string's length, and `@N` names an instruction by
  its index.
- `#` and `//` inside a string are not comments.
- A register operand must name the right file (`iadd f0, ...` is refused).
- A jump takes one label or `@address`.
- A word with a reserved bit set does not decode.

`print_str` has a format language: flags, a width and a precision;
`%b %x %e %g %s %z`; `.*`; `%{r7:...}` naming a register; `%#s` escaping
bytes that are not UTF-8. `print_char` prints a Unicode character.
`print_hist` gains mode 4 (standard errors) and mode 5 (two registers
compared). `dump_regs` includes the Z and H registers and the flags. See
`reference/printing.md`.

### Fixed

- `qfft` and `qift` doubled every controlled-phase angle for two or more
  qubits, on the simulator and in the QPU compiler, so they were not the DFT.
  The QASM output was right.
- The QPU compiler's `init` now resets its wires before the Hadamards, and a
  multi-target `grov` marks only the listed targets.
- A controlled kernel now decomposes to the exact controlled unitary.
- `qpreps` and `qprepsm` keep the phase of alpha.
- Fixes to breakpoints, traps and barriers in threads and in the debugger.
  A panicking worker fails the run instead of hanging it.
- Parallel float sums no longer depend on scheduling.
- Conditions that panicked (malformed kernel tables, zero states, registers
  over 16 or 32 qubits, bad `.cqb` counts) are now errors.

### Tools

- **cqam-run**
  - Options are parsed by clap.
  - New options:
    - `--seed`;
    - `--engine wgpu` with `--precision f32|df64|f64`;
    - `--monitor ideal|predicted` with `--calibration`;
    - `--idle-noise`, `--max-dm-gib`, `--output jsonl`;
    - `--qpu-error`, `--qpu-min-batch`, `--qpu-max-batch`;
    - `--iqm-server-url`, `--iqm-token`.
  - The default cycle limit is 1,000,000 per thread (it was 1,000).
  - An unhandled trap exits with status 3, and a program's `ecall exit`
    status becomes the run's.
  - `--resources` reports hardware gaps: feedback, parity, feedforward,
    Bell pairs.
  - Unknown config keys are errors, and program pragmas override the config
    file.
  - `--psw-report` and `--resource-usage` are gone; use `--psw` and
    `--resources`.
- **cqam-dbg**
  - Runs as `cqam-run` does by default; anything that departs from that is
    shown and listed.
  - Controls for traps, the backend, noise, the seed and limits.
  - All-stop debugging of `hfork` threads; long runs are interruptible.
  - `--no-tui` gives a gdb-like line mode, with `list`, `display`, `tbreak`,
    `set var`, `info status`, gdb's command names, line editing and history.
  - `-x`, `-e` and `--batch` run commands from scripts.
- **cqam-as**
  - Options are parsed by clap, and disassembly goes to stdout unless `-o`
    is given.
  - Disassembly includes the data and metadata and names jump targets, and
    every example reassembles from it.
  - The `.cqb` reader checks counts, versions and section order.
- **cqam2qasm**
  - Options are parsed by clap; `--strict` refuses what the QASM does not
    implement, and `--doc` lists the instructions.
  - Kernels are circuits checked against the simulator, `qtensor` aliases
    its sources, and a forward `jif` becomes an `if`.

### Simulation

- **GPU engine.** A new crate, cqam-engine, defines the primitive operations
  every kernel lowers to, with CPU kernels and a GPU engine on wgpu (f32,
  df64 or native f64).
- **Noise and decoherence:**
  - Thermal relaxation is a complete T1/T2 channel.
  - Idle qubits decay.
  - Trajectories record quantum jumps.
  - The noise model covers feedforward latency, QMEM decay, leakage as
    erasure, and photonic loss and fusion.
  - A decoherence monitor predicts from calibration, as a QPU must.
- **Determinism and speed.** Every random draw comes from a stream the caller
  controls. Shot replay runs in parallel. A density-matrix memory limit
  applies.

### QPU

- New crate cqam-circuit: the QPU backend, which compiles programs through
  cqam-micro.
- New crate cqam-qpu-iqm: IQM Server, alongside IonQ and IBM.
- One adaptive shot loop for every provider: Jeffreys posteriors, and a
  confidence that holds across all outcomes.
- Dynamic circuits: a backend that runs them gets gates conditioned on
  outcomes. So far only the mock QPU does.
- cqam-micro:
  - SABRE routing that weighs two-qubit error rates;
  - configurable passes;
  - exact synthesis of custom unitaries, Gray-code diagonals and affine
    permutations.

### Examples and documentation

- The examples are rewritten in topic folders (tour, protocols, algorithms,
  hybrid, variational, simulation, error_correction, noise, parallel, qpu):
  66 programs. Each checks its result and exits with status 1 if the check
  fails, and the tests hold each one to its expected output.
- The README and the reference documents describe the code as it is,
  `reference/printing.md` every printing procedure. The vim and VS Code
  syntax files cover the whole language.

### Build and tests

- Edition 2024 and Rust 1.88 throughout, workspace lints, rustfmt, and a
  tracked `Cargo.lock`.
- Clippy and rustdoc run without warnings.
- One integration-test binary per crate, with property tests and fuzz
  targets for the parser and the `.cqb` reader: about 2,900 tests, plus 480
  GPU tests.
- A CI workflow, started by hand for now.
- Plain `cargo` commands leave out cqam-qpu-ibm, whose build clones
  Qiskit.

### Library API

The crates' Rust API is not stable before 1.0. Among this release's breaking
changes:

- `CqamError` is `non_exhaustive` and lost six unused variants.
- `HybridValue::Complex` and four `NativeGateSet` variants are gone.
- `QuantumBackend` gained methods for capabilities, flushing, mid-circuit
  feedback, postselection and observed shots.
- `executor::run_program` and `ForkManager::spawn_fork` are gone; the VM
  has one fetch-execute step.

### Known limitations

On a QPU:

- mid-circuit outcomes have no feedback: no provider's backend runs dynamic
  circuits yet;
- `qobserve ..., prob` is estimated from shots;
- a register's state cannot be read.

cqam-qpu-ibm has not been built or tested in this release's checks.

## 0.1.0 (2026-04-27)

The version this repository was forked from (commit 56a9cd5).
