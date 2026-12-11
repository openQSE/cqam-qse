# CQAM Machine Specification

This specification describes ISA version 0.2 (since CQAM 0.2.0); see
`reference/isa.md` for what the version covers.

## 1. Overview

The Classical-Quantum Abstract Machine (CQAM) is a register-based virtual machine
with a 32-bit fixed-width instruction word architecture. It combines classical
integer, floating-point, and complex arithmetic with a hybrid quantum simulation
model and a classical-quantum execution bridge.

Design philosophy:
- Quantum state is internally represented by a unified `QuantumRegister` enum
  that dispatches between a pure-state `Statevector` (O(2^n) memory, default)
  and a mixed-state `DensityMatrix` (O(4^n) memory, required for decoherence
  and partial-trace operations). The VM promotes Pure to Mixed automatically
  when a mixed-state operation is applied.
- All instructions encode into a single 32-bit word with an 8-bit opcode prefix.
- The machine supports five register files, two memory banks, a hardware call
  stack, and a two-level interrupt model.
- Programs may use `#! qubits N` pragma directives to specify the default qubit
  count for that program, and `#! threads N` to declare the default thread count
  for `hfork` parallel regions.

## 2. Machine State

### 2.1 Program Counter (PC)

- Type: `usize` (index into instruction memory)
- The executor is the sole authority on PC advancement.
- Non-jump instructions advance PC by 1 after execution.
- Jump instructions (`jmp`, `jif`, `jmpf`, `jmpfn`, `jgt`, `jle`, `call`, `ret`,
  `reti`) set PC directly.

### 2.2 Register Files

| File | Notation | Count | Element Type | Description |
|------|----------|-------|--------------|-------------|
| IntRegFile | `r0-r15` | 16 | i64 | Integer arithmetic, comparisons, predicates |
| FloatRegFile | `f0-f15` | 16 | f64 | Floating-point arithmetic |
| ComplexRegFile | `z0-z15` | 16 | C64 (re, im: f64) | Complex number arithmetic |
| Quantum registers | `q0-q7` | 8 | Option\<QRegHandle\> | A pure or mixed state the backend holds (see 6.1) |
| HybridRegFile | `h0-h7` | 8 | HybridValue | Measurement results (Dist, DeviceDist, Hist, Int, Float, Empty) |

### 2.3 Memory Banks

| Bank | Address Type | Size | Element Type | Description |
|------|-------------|------|--------------|-------------|
| CMEM | 20 bits | 2^20 cells | i64 | Classical memory, in 4096-cell pages allocated on first write |
| QMEM | u8 | 256 slots | Option\<QRegHandle\> | Quantum memory (teleportation semantics) |

CMEM is accessed by `ildm`, `istr`, `fldm`, `fstr`, `zldm`, `zstr` and their
register-indirect variants (`ildx`, `istrx`, `fldx`, `fstrx`, `zldx`, `zstrx`).
QMEM is accessed by `qload` and `qstore`. Both operations consume a Bell pair
for each qubit of the register from `bell_pair_budget` (see section 2.5), or
more where sharing one is a heralded event that can fail. The state exists in exactly one location
before and after each operation.

### 2.4 Call Stack

- Type: `Vec<usize>` (hardware stack for `call`/`ret`)
- `call` pushes PC+1 onto the stack and jumps to the target label.
- `ret` pops the top address and jumps to it. If the stack is empty, `ret` acts as `halt`.
- ISR handlers also push the current PC for return via `reti`.

### 2.5 Bell Pair Budget

- Type: `u32` (counter on ExecutionContext, initialized from VmConfig)
- Each `qstore` or `qload` of an n-qubit register consumes n Bell pairs
  (decrements by n): teleportation sends each qubit on its own pair. Where
  sharing a pair is a heralded event that can fail (photonic fusion,
  `NoiseModel::bell_pair_success`), each qubit's pair costs one per attempt
  until one succeeds (`QuantumBackend::share_bell_pair`): a geometric
  number, 1/p on average.
- Default value: 256.
- A budget of 0 means unlimited: no budget check is performed.
- When the budget is non-zero and cannot pay for a transfer's attempts, the
  `qstore` or `qload` sets `psw.int_quantum_err = true` and fails with
  `CqamError::BellPairExhausted`.
  The error stops the program: no QuantumError handler runs.
- Configurable via the `bell_pair_budget` field in `VmConfig` / TOML config.

## 3. Program Status Word (PSW)

### 3.1 Classical Condition Flags

| Flag | Description |
|------|-------------|
| ZF | Zero flag: set when result == 0; loads and conversions set it to whether the value is 0 (see isa.md §1.4) |
| NF | Negative flag: set when result < 0 |
| OF | Overflow flag: signed overflow of the last `iadd`, `isub`, `imul`, `iinc`, `idec`, `icmp` or `icmpi`; an infinite float result; a lossy conversion |
| PF | Predicate flag: set from comparison results |

### 3.2 Quantum State Flags

SF, EF, and IF are intent-based flags. Every quantum operation that leaves a
state sets or clears all three by what it does, not by dynamic state
inspection, and `qobserve`, `qload` and `qstore` clear them:

- SF: kernels `unit`, `entg`, `qfft`, `qift`, `diff`, `grov`, `drot`, `ctlu`;
  `qhadm`, `qrot`, `qencode`, `qmixed`, `qcustom`; `qpreps`/`qprepsm` when
  some qubit has a |1> part; `qprep` of `unif`, `bell` or `ghzs`.
- EF: kernels `entg`, `ctlu`; `qcnot`, `qcz`, `qcustom`; `qprep` of `bell` or
  `ghzs`.
- IF: kernels `qfft`, `qift`, `diff`, `grov`, `phsh`, `diag`.

| Flag | ID | Description |
|------|----|-------------|
| QF | 4 | Quantum section active: set by preparations and gates, cleared by `qobserve` |
| SF | 5 | Superposition intended by the last quantum operation |
| EF | 6 | Entanglement intended by the last quantum operation |
| DF | 8 | Decohered: set by `qobserve`, `qmeas`, `qmeasp`, an operation leaving a mixed state, or a quantum jump under the trajectory noise method; cleared by a preparation |
| CF | 9 | Collapsed: set by `qobserve`, `qmeas` and `qmeasp`; cleared by `hreduce` and by later quantum operations |
| IF | 12 | Interference intended by the last quantum operation |
| AF | 13 | Atomic section: set on a thread during its turn between `hatms` and `hatme` |
| NW | 14 | Normalization warning: set by `qpreps`/`qprepsm` when auto-correction applied; sticky until `qprep`, `qprepr` or `qprepn` |

### 3.3 Hybrid Flags

| Flag | Description |
|------|-------------|
| HF (ID 7) | Hybrid mode: set by `hfork` and `hmerge`, never cleared |
| forked (FK, ID 10) | Set by `hfork`, cleared by `hmerge` |
| merged (MG, ID 11) | Set by `hmerge`, cleared by `hfork` |
| AF (ID 13) | Atomic section active: set on a thread during its turn between `hatms` and `hatme`; cleared at `hatme` and `hmerge` |

### 3.4 Trap/Interrupt Flags

| Flag | Description |
|------|-------------|
| trap_halt | `halt` requested (terminates execution loop) |
| trap_arith | Arithmetic fault: `idiv`/`imod` by zero, or of -2^63 by -1 (the quotient overflows), setting R[dst] to 0; `fsqrt` of a negative (F[dst] = NaN); `iqcfg` with no valid qubit count (R[dst] = 0) |
| int_quantum_err | Quantum fidelity violation |
| int_sync_fail | Synchronization failure: reserved, never set (failed synchronization is a `ForkError`) |

Priority order for pending traps: trap_halt > trap_arith > int_quantum_err > int_sync_fail.

## 4. Interrupt Model

### 4.1 Two-Level Hierarchy

- **NMI (Non-Maskable):** Halt -- always fires regardless of the interrupt
  enable flag. Running past the last instruction ends the program.
- **Maskable:** Arithmetic, QuantumError, SyncFailure -- gated by the
  `enable_interrupts` configuration flag. When interrupts are disabled, maskable
  traps are silently ignored.

### 4.2 ISR Vector Table

The ISR table maps trap types to handler addresses (instruction indices).
When a trap fires and has a registered handler:
1. The address of the instruction after the one that trapped is pushed onto
   the call stack.
2. Execution jumps to the handler address.
3. The handler returns via `reti` to resume normal execution.

Handlers are registered via `setiv trap_id, label`. `reti` pops the saved PC and
clears all maskable trap flags before resuming.

### 4.3 Default Behavior (no handler registered)

| Trap | Default Action |
|------|---------------|
| Halt | Sets trap_halt |
| Arithmetic, QuantumError, SyncFailure | Sets trap_halt, halting the thread, and records an unhandled trap (`cqam-run` reports it and exits with status 3) |

## 5. Execution Model

### 5.1 Instruction Fetch-Execute Cycle

The runner loop iterates while `PC < program.len()` and `!psw.trap_halt`.
Each iteration:
1. Fetch the instruction at the current PC.
2. Dispatch to the executor, which performs the operation and returns `Result`.
3. Apply the resource cost delta for the instruction.
4. Advance the PC (unless a jump instruction already set it).

### 5.2 Label Resolution

Labels are resolved once during `ExecutionContext` construction into a
`HashMap<String, usize>`. All subsequent label lookups are O(1).

Assembly-time names never reach the VM: the assembler replaces `@label`,
`@label.len`, `@label.strlen` (data and shared labels) and `@name` (`.equ`
constants) with numbers before parsing each instruction or data directive.

### 5.3 Pragma Directives

The parser recognizes two `#!` pragma forms. Parsed values are stored in
`ProgramMetadata` and applied by the runner before execution, subject to CLI
override.

| Pragma | Syntax | Effect |
|--------|--------|--------|
| `qubits` | `#! qubits N` | Default qubit count for `qprep` and related instructions. Overridden by `--qubits`. |
| `threads` | `#! threads N` | Default thread count for `hfork` (1-256). Overridden by `--threads`. |

Precedence, for both: command line > pragma > config file (`default_qubits`,
`default_threads`) > default (2 qubits, 1 thread). A pragma may be on any line;
an unknown one is ignored.

## 6. Quantum Model

### 6.1 QuantumRegister -- Dual-Backend Representation

Each quantum register slot Q[k] holds an `Option<QRegHandle>`: a handle to
a state that the simulation backend keeps. On the CPU engine that state is a
`QuantumRegister`, an enum with two variants:

- **`Pure(Statevector)`**: A length-2^n complex amplitude vector. Stores
  |psi> = sum_k alpha_k |k>. Gate application is O(2^n). This is the default
  representation for all state preparations and kernel operations.
- **`Mixed(DensityMatrix)`**: A 2^n x 2^n Hermitian, trace-1, positive
  semi-definite matrix rho. Gate application is O(4^n) via rho' = U rho U†.
  Required for partial trace (`qptrace`), explicit mixing (`qmixed`), and
  purity-based fidelity monitoring.

Auto-promotion rules:
- `qptrace` always produces a Mixed result.
- `qmixed` always produces a Mixed result.
- Tensor product of (Pure, Pure) produces Pure; any Mixed operand yields Mixed.
- Kernel application: Pure uses the fast statevector path; if the kernel does
  not support statevector mode, it promotes the register to Mixed and retries.
- The `--density-matrix` CLI flag (or `force_density_matrix = true` in config)
  causes all `qprep`/`qprepn`/`qprepr` constructions to create Mixed registers.

**The move rule.** A quantum state cannot be copied, so a state lives in one
Q register at a time. An instruction of the form `op dst, src, ...` that
transforms a state (the kernels `qkernel`, `qkernelf` and `qkernelz`; the
masked gates `qhadm`, `qflip` and `qphase`; `qcnot`, `qcz`, `qswap`,
`qrot`, `qcustom`, `qreset` and `qptrace`) leaves the result in Q[dst].
When dst = src the register is updated in place; otherwise the state moves:
Q[dst] receives the result, its previous state is released, and Q[src] is
left empty, so reading it is an `UninitializedRegister` error. Every backend
follows the rule. If the VM refuses the instruction (a qubit index out of
range, a unitary of the wrong size), Q[src] keeps its state and Q[dst] is
unchanged. `qtensor` consumes both its sources, `qobserve` its
register, and `qstore` and `qload` move a state between Q and QMEM.

### 6.2 Measurement

CQAM enforces physical realism: all observation is destructive or partial.
Non-destructive reading of a quantum state (sampling without collapse) has no
physical basis and is not supported by the ISA.

- **Full measurement (`qobserve`):** Reads the register's Born distribution.
  Destructive: Q[src] is set to None and PSW.DF is set. Supports three modes
  (`dist`, `prob`, `sample`) controlled by the `mode` field: the whole
  distribution, one probability, or one sampled outcome. All modes consume Q[src].
- **Single-qubit measurement (`qmeas`):** Measures one qubit via a projective
  measurement, stores the 0/1 outcome in an integer register. The quantum
  register is updated to the post-measurement state (projected and renormalized)
  but is not fully consumed; remaining qubits retain their coherence.
- **Parity measurement (`qmeasp`):** Measures the joint parity of the qubits
  a mask selects (bit i: qubit i), the projective measurement
  {(I + Z_m)/2, (I - Z_m)/2} with Z_m the product of their Z operators. The
  outcome, 0 for even parity, goes to an integer register and sets ZF when
  even. The register keeps the projected state, coherent within the parity
  sector: on (|00> + |01> + |10> + |11>)/2 even parity leaves
  (|00> + |11>)/sqrt 2, where measuring both qubits would leave a basis
  state. A mask selecting no qubit, or one past the register, is an error.
  The simulator projects exactly; only the readout errs, as a native parity
  measurement's would. Backends without one (the QPU path) run the trait's
  default: CNOTs from the other selected qubits onto the highest gather the
  parity there, it is measured, and the CNOTs are undone, 2(k - 1) CNOTs and
  one readout for k qubits. The hardware-gap report counts parity
  measurements and those CNOTs.
- **Deterministic measurement:** `measure_deterministic()` returns argmax of
  |alpha_k|^2 or rho_kk (for testing only; not exposed as an ISA instruction).

**Measurement tags.** A `qmeas` or `qmeasp` outcome, and the zf it sets, carry a tag:
the cycle of the measurement. Every R, F, Z and H register, the flags zf,
nf, of and pf, and every CMEM cell carry a tag, and a value an instruction
writes takes the join of the tags of what the instruction read: its source
registers, the flags it tests, the CMEM cells it loads, and the registers
an `ecall` prints. The join keeps the latest measurement cycle.
`qprepsm` reads 4 cells a qubit from its base, and `hreduce expct` one
cell an outcome, up to the distribution's largest. A table whose extent is
not known in advance (a kernel's, `qcustom`'s, `qmixed`'s, `expct`'s for a
distribution left on a GPU) counts as reading every tagged cell. Writes by the host, between instructions, are untagged, and tags do
not cross threads. An outcome from `qobserve` is not tagged: the
observation ends the register's circuit, so a branch on it needs no
feedback within a circuit.

An instruction that reads a tagged value and acts on it outside the
classical registers is a use of an outcome, counted by kind: a branch
(`jif`, `jgt`, `jle`, `jmpf`, `jmpfn`), a quantum operation (an operand or
a table from an outcome: feedback into the state), an output (an `ecall`,
or a store to shared memory), or a memory access at an address from an
outcome. These are what a QPU must do in real time, while the circuit
runs, to run the program as written. A worker's uses join thread 0's at
`hmerge`, and `cqam-run --resources` prints them in its hardware-gap
report.

A backend without mid-circuit feedback (`QuantumBackend::mid_circuit_feedback`
false: the QPU backends) runs a register's circuit only when it is observed,
so a `qmeas` outcome is not known when the program reads it: the program
reads the placeholder 0, and the tag marks the outcome unavailable.
Computing with it is allowed. A use emulates feedback by postselection,
when the backend can (`QuantumBackend::measurement_slot`, a slot per
measurement, at most 64 per run): each unavailable outcome the used value
depends on is fixed at 0 (`QuantumBackend::postselect`), and the
observation of its circuit keeps only the shots where every fixed outcome
read 0. The program's results are then exactly those of the path the
placeholders pick, conditioned on it; the cost is the shots discarded, 1/P
of them for a path of probability P, which `--resources` reports with the
count of outcomes fixed (both join thread 0's at `hmerge`). A use the
backend cannot postselect (the outcome has no slot, or its circuit has
run), and a store of such a value to shared memory, stops the program with
`OutcomeUnavailable`, naming the instruction, the cycle of the
measurement and why postselection could not help, instead of letting the
program act on a placeholder.

**Deferred measurement.** A tag also records when a value is exactly some
unavailable outcomes, each at a bit position (`MeasTag::exact_bits`): a
`qmeas` outcome no frame bit flips is, and `imov`, `ishl` by a constant,
`ior`, `ixor` or `iadd` of such values at different bits (or with an
untagged 0), and a store and load through CMEM at an address no outcome
chose keep it; any other computation forgets it. `qflip`, `qphase`
or `qhadm` whose mask is exactly outcomes, on a backend without
mid-circuit feedback, applies CX, CZ or controlled-H from each measured
qubit onto the qubit its outcome's bit selects, instead of postselecting:
a measured qubit that only gates diagonal on it have touched since
(`QuantumBackend::outcome_qubit`) still holds its outcome, so the gate it
controls acts on every shot as the classically controlled one would. It
is not a reaction (no feedforward latency) and discards no shot. A mask
bit that selects a measured qubit itself, or an outcome whose qubit has
been disturbed or has left the register, falls back to postselection. The
frame on the targets of a controlled-H is flushed first; the structure
forgets the targets' values but joins no blocks, the controls being in
basis states. `--resources` counts the uses and the controlled gates.

**Dynamic circuits.** On a device that runs them
(`QpuBackend::dynamic_circuits`; the mock's `dynamic` device), such a
masked gate is instead conditioned on the outcomes inside the circuit
(`QuantumBackend::can_condition`, `RegisterOp::Conditioned`): the gate on
the qubit each outcome's bit selects, on the shots where it read 1. This
is the native tier: a reaction in real time (counted, and waiting for the
feedforward latency where the backend has one), needing neither the
measured qubit's state (it may have been reset, or be the target: an
active reset) nor postselection. A circuit with conditioned gates goes to
the device decomposed to standard gates (`QpuBackend::submit_dynamic`),
since native mapping has none. A branch on an outcome is still
postselected: the VM runs one path of the program. `--resources` counts
the uses and the conditioned gates.

**Feedforward latency.** A branch on an outcome and a quantum operation
that takes one are reactions: the controller carries them out while the
circuit runs, and it has the outcome only some time after the readout
(`QuantumBackend::feedforward_latency`). Under a noise model the
simulator keeps a device clock (`QuantumBackend::clock`): each gate takes
its profile's gate time and each mid-circuit readout its `readout_time`,
one after another (kernels and preparations take none). A reaction before
its outcome's readout end plus the latency stalls for the rest of it, and
every qubit of every live register decays with the profile's idle channel
meanwhile (`QuantumBackend::wait`), whether or not idle noise is on (a
state in QMEM decays as the memory does instead: below); gates run
between the readout and the reaction overlap the latency. The decay counts in the monitors' readings at the next
quantum operation. Each profile's `feedforward_latency` is an order of
magnitude (500 ns superconducting, 50 µs trapped-ion, 1 ms neutral-atom,
50 ns photonic, 1 µs spin), overridable in a profile file; without a
noise model outcomes are ready at once. The photonic idle channel is the
loss of the fiber delay line photons wait in
(`delay_line_loss_db_per_km`, 0.2 by default, at a group index of 1.468).
The reaction depth is the longest chain of reactions each waiting on an
outcome measured after the one before (a measurement is taken to depend
on every reaction before it). The hardware-gap report prints the
reactions, the depth, the stalls, the time stalled, and the probability
that no register jumped while waiting.

**Quantum memory decay.** `qstore` marks the state's entry in QMEM on the
device clock (`QuantumBackend::store_in_memory`) and `qload` its exit
(`load_from_memory`): the state then decays for its whole stay with the
profile's memory channel (`NoiseModel::kraus_memory`) on every qubit,
before the teleportation noise of the load. Each profile's memory relaxes
and dephases with T1 = T2 = `t_mem` (1 ms superconducting, 1 s
trapped-ion, neutral-atom and spin); the photonic memory is the delay
line. Without a noise model the memory is ideal.

**Leakage as erasure.** A model may erase qubits (`NoiseModel::erasure`):
after each gate, each qubit it touches leaks out of the qubit space with
probability `rate`, and its state is lost; the device heralds the leak
with probability `herald_efficiency`. The superconducting profile's
`leakage_rate` is such a rate, with `erasure_herald_efficiency` (0 by
default). The density-matrix method applies the erasure channel,
(1 - p) rho + p I/2, whose heralds no one reads; the trajectory method
samples each erasure (a uniformly random Pauli on the qubit, a jump on
record) and its herald, which `qinfo ..., erased` reads (§6.9). Heralds
follow a register's qubits through `qtensor` and `qptrace`; a reset spends
its qubit's.

### 6.3 Fidelity Metrics

Fidelity metrics are computed on `DensityMatrix` (Mixed registers). Pure
registers report purity = 1.0 by definition.

- `purity()`: Tr(rho^2) = sum_{i,j} |rho[i][j]|^2. Equals 1.0 for pure
  states; strictly less than 1.0 for mixed states.
- `von_neumann_entropy()`: True S(rho) = -Tr(rho log rho), computed from
  the eigenvalues {lambda_k} of rho (Householder reduction to tridiagonal
  form, then implicit QL).
  S = -sum_k lambda_k * log(lambda_k) (zero terms skipped). Normalized to [0,1]
  by dividing by log(dim). Equals 0 for pure states; equals 1 for maximally
  mixed states.
- `diagonal_entropy()`: Shannon entropy of the diagonal probabilities
  p_k = rho_kk. Fast approximation; does not capture off-diagonal coherences.
- `entanglement_entropy()`: Von Neumann entropy of the reduced density matrix
  Tr_B(rho), obtained via partial trace. Quantifies bipartite entanglement.
- `concentration_metric()`: Inverse Herfindahl index on a QDist; measures
  how concentrated the measurement outcome distribution is.

Fidelity monitoring: after each quantum operation that leaves a state
(kernels, gates, `qencode`, `qmixed`, `qtensor`, `qptrace`, `qreset`,
`qmeas`, `qmeasp`, `qpreps`/`qprepsm`), the VM reads the register's decoherence
monitor, the one `VmConfig::monitor` selects (`--monitor`):

- `ideal` (the default): its purity, or 0 once its trajectory has jumped.
  What a simulator knows and no QPU reports.
- `predicted`: its estimated success probability (ESP), the product over the
  noise since its preparation of each event's chance of no error. For a
  channel that chance is the weight of its no-jump branches on the maximally
  mixed state, sum Tr(K^dagger K)/d (1 - p for a Pauli channel of error p);
  for a mid-circuit readout, 1 - (P(1|0) + P(0|1))/2. `qtensor` multiplies its
  sources' ESPs and `qptrace` keeps its source's. It is what calibration
  gives hardware for free; it does not depend on the state or the noise
  method, and sees no drift. A calibration that drifted is modelled by
  taking the estimate from another model than the noise
  (`SimulationBackend::set_calibration`, `--calibration`): each event's
  chance of no error is that model's channels' for the same event, while
  the state takes the noise model's.

If the reading falls below `SimConfig::fidelity_threshold`, the VM sets
`int_quantum_err`; below 1, it sets DF. `qobserve` leaves no state and is not
checked; neither is a preparation (`qprep`, which clears DF), only the first
operation after it.

A monitor may have no reading: the ideal one on a backend that sees no state
(`QuantumBackend::reports_purity` false: the QPUs), or the predicted one
without calibration. Then no trap is raised, and DF, unless already set,
becomes unknown until the next preparation: an instruction that reads it
stops the program with `MonitorUnavailable` rather than act on a value no
device produced. On a QPU the circuit backend keeps the predicted monitor's
ESP when it is selected: each operation is compiled on its own and the
estimated fidelity of its native circuit (gate and readout errors from the
device's calibration) multiplies its register's ESP. `cqam-run --resources`
reports, in the hardware-gap report, how many operations the monitor read,
found below the threshold, or could not read. Where both monitors read the
states (a simulator) and a threshold is set, it also compares them, which is
the emulated monitor's gap metric: operations at which both alarmed (read
below the threshold), only the predicted one did (false alarms), only the
ideal one did (missed), or neither, and the cycle of each one's first
alarm.

The jump record is the trajectory noise method's monitor. A trajectory stays a
pure state whatever errors it suffers, so its purity is always 1; instead, the
simulator counts the quantum jumps sampled in it since the register's
preparation. A jump is a Kraus branch that flips, dephases or projects a qubit
(a Pauli, a decay, a dephasing event); the no-jump branches, diagonal with
positive entries, only reweight the basis states. `qtensor` adds its sources'
counts and `qptrace` keeps its source's. The record is the per-run counterpart
of the density matrix's purity: the fraction of trajectories with no jump is
the probability that the run had no error.

### 6.4 Kernels (11 implemented)

| ID | Name              | Description |
|----|-------------------|-------------|
| 0  | init              | Re-initialize to uniform superposition H^n|0> |
| 1  | entangle          | CNOT with control qubit 0 and target qubit 1 |
| 2  | fourier           | Quantum Fourier Transform on R[ctx1] qubits from qubit R[ctx0], the most significant; R[ctx1] = 0 reaches the last qubit; the others are untouched. `qkernelf`/`qkernelz`: the whole register. A controlled Fourier sub-kernel transforms all its targets |
| 3  | diffuse           | Grover diffusion (inversion about the mean) |
| 4  | grover_iter       | Complete Grover iteration (phase flip of each target + diffusion); one target R[ctx0] when R[ctx1] = 0, else `[count, t0, t1, ...]` from CMEM[R[ctx1]..] |
| 5  | rotate            | Diagonal rotation: U[k][k] = exp(i * theta * k); theta from F-file |
| 6  | phase_shift       | Phase shift: U[k][k] = exp(i * |z| * k); amplitude from Z-file |
| 7  | fourier_inv       | Inverse Quantum Fourier Transform, on the same qubits as fourier |
| 8  | controlled_u      | Controlled-U: applies any sub-kernel conditioned on a control qubit, supports C-U^{2^k} |
| 9  | diagonal_unitary  | Arbitrary diagonal unitary from CMEM complex pairs: d_k = (re, im) at CMEM[base+2k], CMEM[base+2k+1]; the dimension (R[ctx1]) must equal the register's |
| 10 | permutation       | Basis-state permutation from CMEM: sigma(k) at CMEM[base+k] as plain i64 |

### 6.5 Observation Modes

`qobserve` supports three extraction modes, selected by the `mode` field. All
modes are destructive: Q[src] is consumed (set to None) and PSW.DF is marked.

| Mode | ID | Output Type | Semantics |
|------|----|-------------|-----------|
| `dist` | 0 | Dist(Vec<(u64, f64)>) | Full diagonal probability distribution (default mode); DeviceDist on the wgpu engine. |
| `prob` | 1 | Float(f64) | Probability of a single basis state at index R[ctx0]. Returns p_k = |alpha_k|^2 or rho_kk. |
| `sample` | 3 | Int(i64) | One basis-state index k drawn with probability p_k, as a projective measurement gives. Sets PSW.ZF when k = 0. |

Mode 2 is reserved: a mode 2 word does not decode.

When partial classical information is needed without fully consuming a quantum
register, use `qmeas` to measure individual qubits, or `qmeasp` to measure a
parity of several. The register is updated to the post-measurement
(projected) state but is not set to None.

### 6.6 Masked Gate Operations

Three masked gate instructions apply single-qubit Pauli gates to selected
qubits of a quantum register. The selection mask is read from an integer
register R[mask_reg]. For each bit i (0-indexed from LSB) that is set in the
mask, the corresponding gate is applied to qubit i. Bits beyond num_qubits
are silently ignored.

| Instruction | Gate | Matrix |
|-------------|------|--------|
| `qhadm` | Hadamard | (1/sqrt(2)) [[1,1],[1,-1]] |
| `qflip` | Pauli-X | [[0,1],[1,0]] |
| `qphase` | Pauli-Z | [[1,0],[0,-1]] |

### 6.7 Qubit-Level Gate Operations

| Instruction | Description |
|-------------|-------------|
| `qcnot` | CNOT gate: ctrl=R[ctrl_qubit_reg], tgt=R[tgt_qubit_reg]. Fails with an error if ctrl==tgt or either index >= num_qubits (as do `qcz` and `qswap`). |
| `qcz` | Controlled-Z gate: ctrl=R[ctrl_qubit_reg], tgt=R[tgt_qubit_reg]. |
| `qswap` | SWAP gate: swaps qubits at R[qubit_a_reg] and R[qubit_b_reg]. |
| `qrot` | Parameterized single-qubit rotation R_axis(theta): axis in {X=0,Y=1,Z=2}, theta from F[angle_freg], qubit from R[qubit_reg]. |
| `qmeas` | Measure one qubit: R[dst_r] = 0 or 1; Q[src_q] updated to post-measurement state (not consumed). |
| `qmeasp` | Measure the parity of the qubits R[mask_reg] selects: R[dst_r] = 0 (even, ZF set) or 1; Q[src_q] keeps the projected state (not consumed). |

### 6.8 Mixed-State Operations

| Instruction | Description |
|-------------|-------------|
| `qmixed` | Build rho = sum_i w_i |psi_i><psi_i| from CMEM. Always produces Mixed, and updates the PSW from it as `qkernel` does (`update_qmeta`: DF if the state is not pure, the `min_purity` interrupt). The count must be 1..=262144 (a quarter of CMEM), each dim at least 1, and the entries must fit in CMEM (2^20 cells); otherwise an error. |
| `qprepn` | Prepare with runtime-specified qubit count: Q[dst] = new_state(dist, num_qubits=R[qubit_count_reg]). |
| `qptrace` | Partial trace: Q[dst] = Tr_B(Q[src]); num_qubits_a=R[reg]; Q[src] is consumed unless dst = src; always Mixed. |
| `qreset` | Reset one qubit to |0>: measure the qubit; if outcome=1, apply X to flip. Q[dst] receives the result; Q[src] is consumed unless dst = src. |
| `qtensor` | Tensor product: Q[dst] = Q[src0] tensor Q[src1]; both sources are consumed. The same register twice is refused, as it would copy the state: a parse error, or a type error at run time from a binary. |
| `qcustom` | Custom unitary: Q[dst] = U * Q[src] * U†; U read from CMEM[R[base_addr_reg]], dim from R[dim_reg]. dim must equal Q[src]'s dimension, and U's 2 * dim * dim cells must fit in CMEM (at most 9 qubits); otherwise an error. |

### 6.9 Structure Tracking (`qinfo`, `qinfof`)

A QPU cannot report which of a register's qubits are entangled, or which hold
a definite value: that would take tomography. The program says much of it,
though, and the VM keeps what it says for each live register, from the
instructions applied to it and their operands, never from its state, so the
same on every backend:

- **Blocks**, a partition of its qubits such that no two blocks are
  entangled. `zero`, `uniform` and the `init` kernel give each qubit its own
  block; `bell` joins qubits 0 and 1, `ghz` all of them. One-qubit gates
  change no block, nor do `qpreps` and `qprepsm` (a U3 on each of their
  qubits). A two-qubit gate joins its qubits' blocks, unless one of them is
  in a known basis state, where the gate acts on the other alone (a CNOT
  controlled by a known qubit is X or nothing; a CZ with a known qubit is Z
  or nothing). A kernel joins the qubits it mixes: `entg` is a CNOT from
  qubit 0 to qubit 1, `qfft`/`qift` and `diag`/`perm` join their range,
  `drot` and `phsh` (products of one-qubit phases) nothing, the others the
  whole register. `qmeasp` joins the masked qubits that are not known. `qmeas` and `qreset` give their qubit a block of its own, `qswap`
  exchanges two qubits' places, `qtensor` puts its sources' blocks side by
  side, and `qptrace` keeps its first qubits' blocks. `qencode`, `qmixed` and
  `qcustom` may entangle anything: one block.
- **Known qubits**, in a computational basis state whose value the program
  determines, and their values. `zero` prepares every qubit known as 0 (and
  `bell` the qubits past the pair); `qflip` flips known values; diagonal
  operations (`qphase`, `qcz`, Z rotations, `phsh`, `diag`) keep them;
  `qreset` sets its qubit known as 0; any other operation on a qubit forgets
  it. A measured qubit is in a basis state, but its value is the outcome,
  not the program's: it is not known.

The blocks may be coarser than the state's (two CNOTs that undo each other
still join their qubits; `uniform` followed by H on every qubit is |0...0>,
not known), never finer: two qubits in different blocks are never entangled.
`qxch`, `qstore` and `qload` move a register's structure with it; a register
whose history is not known (none is, in practice) counts as one block,
nothing known.

`qinfo rD, qS, sel, rA` reads it into R[rD], qubit i at bit i (qubits 0 to
63): `block` (0) the mask of the qubits in qubit R[rA]'s block, itself
included, an error if R[rA] is not a qubit of the register; `known` (1) the
mask of the known qubits; `values` (2) their values, 0 elsewhere;
`xframe` (3) and `zframe` (4) the Pauli frame's bits (§6.10). `erased`
(5) reads what the device says instead: the qubits whose erasure it
heralded since the register's preparation (a reset spends a qubit's
herald; `QuantumBackend::heralded_erasures`). The simulator samples the
heralds under the trajectory method; the density-matrix method averages
erasures over shots, and reading heralds there is an error, as it is on a
backend that reports none. ZF and NF are set from the result, as by
`imov`. A value computed from a mid-circuit
outcome that shapes a register's structure (a mask, a qubit index) taints
it: `qinfo`'s result carries the outcome's measurement tag, so a use of it
while the outcome's circuit runs is a use of the outcome. A `qphase`
changes no structure, and a `qflip` or `qhadm` the device conditions on
outcomes (or controls by measured qubits) forgets its targets whatever the
outcomes are: neither taints. `qinfo` is not a
quantum operation for the outcome-use count or the decoherence monitor, and
emits no QASM.

`qptrace` uses the blocks: a trace whose kept and dropped qubits share no
block is **certified** lossless: from a pure state it leaves a pure one, on
any backend. The hardware-gap report counts the partial traces and the
certified ones; on the simulator it also checks the others against the
purity before and after, and counts those that were lossless after all
(where the tracking was coarser than the state) and those that were not.

`qinfof fD, qS` reads the selected decoherence monitor (§6.3) on Q[qS] now
into F[fD], in [0, 1]: what `min_purity` is compared with after a quantum
operation. A monitor with no reading there (the ideal one on a QPU, the
predicted one without calibration) stops the program with
`MonitorUnavailable`. It updates no flag.

### 6.10 The Pauli Frame (`qframe`)

Teleportation, gate injection, error correction and measurement-based
computation end their steps with a Pauli correction that depends on an
outcome. Applied as a gate, it waits for the outcome (feedforward latency,
§6.2) and needs mid-circuit feedback. Kept as bits, it waits only where an
operation cannot pass it.

Each register has a frame, X^x Z^z with x and z masks (bit i: qubit i): the
program's state is the frame applied to the register's. `qframe qS, rX, rZ`
XORs R[rX] into x and R[rZ] into z; a bit past the register is an error. It
touches no state and updates no flag. Then:

- **Clifford gates carry it**, as U P U^dagger: `qhadm` exchanges x and z
  on its qubits; `qcnot` (and `entg`, the CNOT(0, 1)) sets x_t ^= x_c and
  z_c ^= z_t; `qcz` sets z_a ^= x_b and z_b ^= x_a; `qswap` exchanges two
  qubits' bits; `qflip` and `qphase` leave it (a Pauli commutes with
  another up to a phase).
- **Measurements read through it**: `qmeas` XORs x_q into its outcome,
  `qmeasp` the parity of the x bits it covers; `qobserve` relabels its
  result, basis state k reading as k XOR the x bits (`prob` reads the
  index's relabelled state). Z is a phase on a measured qubit: `qmeas`
  drops z_q, and `qreset` both bits. `qptrace` keeps the kept qubits'
  bits; `qtensor` places the frames side by side; the frame moves with the
  register through `qxch`, `qstore` and `qload`.
- **A rotation** whose axis the frame anticommutes with (Z for `qrot ... x`,
  X for `z`, X or Z but not both for `y`) runs by -theta: no gate.
- **Any other operation** applies the frame first, as Z then X gates, on
  the qubits it acts on: a kernel other than `init` (which discards its
  input) and `entg` (on its range for `qfft`, `qift`, `diag` and `perm`;
  only the X part for the diagonal `drot`, `phsh` and `diag`), `qcustom`,
  and `qpreps`/`qprepsm`. This is a flush.

The frame also keeps which bits may depend on outcomes: a mask computed
from one (tagged, §6.2) may have any bit, so `qframe` with tagged masks
makes every bit of the register depend on them, and the Clifford rules
carry the dependence as they carry the bits. A flush, or a rotation, over
bits that depend on outcomes is a reaction to them, whatever their values
on this run: it is counted as a quantum use of the outcomes, waits for
them under the feedforward latency, and on a backend without mid-circuit
feedback fixes them by postselection (or stops the program with
`OutcomeUnavailable` when it cannot). A measurement read
through such bits carries their outcomes' tag. `qframe` itself is not a
use: on a QPU a program whose corrections stay in the frame until its
measurements runs without feedback. The values `qinfo` reads are the
state's; the program's are `values` XOR `xframe`.

The hardware-gap report counts the corrections recorded, the measurement
results the frame changed, the flushes (with their Pauli gates, and those
that waited for outcomes), and the rotations whose angle waited for
outcomes.

## 7. Float Math Instructions

CQAM provides four transcendental float operations for use in angle computations
and classical preprocessing of quantum parameters:

| Instruction | Description |
|-------------|-------------|
| `fsin`  | F[dst] = sin(F[src]) |
| `fcos`  | F[dst] = cos(F[src]) |
| `fatan2` | F[dst] = atan2(F[lhs], F[rhs]) (lhs=y, rhs=x, standard math convention) |
| `fsqrt` | F[dst] = sqrt(F[src]); traps if F[src] < 0 |

## 8. Hybrid Execution Model

### 8.1 SPMD Execution Model

CQAM parallel execution uses the Single Program Multiple Data (SPMD) model:
all threads execute the same instruction stream simultaneously, differentiated
only by their thread identity. The thread count N is determined by pragma or
CLI (see section 5.3). Thread IDs are 0-based; thread 0 is the primary thread.

Programs query the execution context with two instructions:
- `iccfg r_dst` — loads the configured thread count into R[dst].
- `itid r_dst` — loads the current thread's ID (0-based) into R[dst]; returns
  0 outside an `hfork`/`hmerge` block.

Both instructions encode in the RR format with the source field set to 0.

### 8.2 `hfork` / `hmerge`

`hfork` begins a parallel execution region:
1. Requires that no quantum register is live (prepared and not yet consumed
   by `qobserve`). Otherwise `hfork` raises `ForkError` naming the register:
   quantum registers are thread-local (section 13.3), so a live register
   cannot cross into the region. Liveness is checked on the registers
   themselves, not on PSW.QF, which `qobserve` clears even while other
   registers are still live.
2. If a `.shared` section is declared, the relevant CMEM cells are copied into
   a `SharedMemory` object with snapshot-commit consistency (see section 8.4).
3. A `ThreadBarrier` is constructed for N threads to support `hatms`/`hatme`.
4. N-1 worker threads are spawned via `std::thread::Builder`. Each worker
   receives a cloned `ExecutionContext` with PC set to `hfork`+1, its thread ID
   set, its Q registers and QMEM empty, and references to the shared
   resources. It runs on its own copy of the quantum backend, with a random
   stream derived from its thread ID.
5. All N threads (including thread 0) proceed at `hfork`+1. Each thread counts
   its own cycles, workers starting from thread 0's count at `hfork`; the cycle
   limit (`max_cycles`) applies to each thread.

When N=1, `hfork` is a no-op aside from the register check and setting the
hybrid PSW flags, allowing single-threaded programs to execute SPMD code
without modification.

`hmerge` ends the parallel region:
1. Requires that the thread holds no live Q register, and for workers,
   nothing in QMEM: each thread's quantum state ends with the region, so
   state left behind would be lost. Otherwise `hmerge` raises `ForkError`
   naming the thread and the register.
2. Breaks the barrier: a thread past `hmerge` never waits at `hatms`/`hatme` again,
   so threads waiting there now or later fail with `ForkError` naming it
   instead of waiting forever.
3. Worker threads detect `hmerge` by observing `psw.merged = true` at the top
   of their execution loop and exit.
4. Thread 0 calls `join_all()`, collecting results from all worker handles.
   A worker's error fails `hmerge` (a worker stopped by the cycle limit is
   reported as such). Unhandled traps that halted workers are added to
   thread 0's list of unhandled traps.
5. The final committed shared memory state is written back into thread 0's CMEM.

A worker that leaves the region before `hmerge` (an unhandled trap, `halt`, an
error, the cycle limit) also breaks the barrier, so thread 0 and the other
workers never wait for a thread that will not arrive.

### 8.3 `hatms` / `hatme` — Atomic Sections

Atomic sections provide a safe, serialized region for shared-memory updates
inside an `hfork`/`hmerge` block. Every thread runs the section once, one
thread at a time, in thread-ID order, so each can fold its own result into
shared memory.

`hatms` (Hybrid Atomic Section Start):
1. Raises `ForkError` if called outside a forked region.
2. All N threads arrive at a full `ThreadBarrier`: all threads block until
   the last one arrives, so every thread has done what comes before the
   section.
3. Each thread then waits for its turn: thread 0 first, then 1, and so on.
   In its turn it runs the section with `psw.af = true` and
   `in_atomic_section = true`, and reads the live shared memory, which holds
   what the threads before it wrote.

`hatme` (Hybrid Atomic Section End):
1. The thread clears `in_atomic_section` and `psw.af`, and ends its turn: the
   next thread's begins.
2. The last thread to take its turn commits the `SharedMemory` live data as the
   new snapshot (visible to all threads on their next snapshot read).
3. A second full barrier synchronizes all threads: all proceed past `hatme`
   together, after every thread's turn, and read the committed snapshot.

The PSW flag `AF` (ID 13) is set on a thread for the duration of its turn in
the atomic section. It can be tested with `jmpf af, label`.

Constraints enforced at runtime:
- Writes to `.shared` CMEM cells outside an atomic section raise
  `SharedMemoryViolation` (in a region running more than one thread).
- Quantum instructions (`qprep`, `qkernel`, etc.) inside an atomic section raise
  `QuantumInAtomicSection`.

### 8.4 Shared Memory Consistency

`SharedMemory` implements a snapshot-commit model over a declared CMEM region.
Two independent copies are maintained internally:
- **live data** (`RwLock<Vec<i64>>`): written only inside an atomic section,
  by the one thread whose turn it is.
- **snapshot** (`RwLock<Vec<i64>>`): a frozen copy promoted from live data at
  each `hatme`.

Read semantics:
- Outside atomic section: returns the snapshot value (last committed state).
- Inside atomic section (the thread whose turn it is): returns the live value.

This ensures threads see a consistent view of shared data between atomic
sections and do not observe partial writes from the thread in its turn.

At `hmerge`, the final live data is written back to thread 0's CMEM via
`write_back()`.

### 8.5 `jmpf` and `jmpfn`

Conditional execution based on PSW flags. Both instructions use flag-name syntax:
`jmpf flag_name, target` and `jmpfn flag_name, target`. The flag name is assembled
to the corresponding flag ID in the binary encoding.

- `jmpf`: jumps if the named flag **is set**.
- `jmpfn`: jumps if the named flag **is not set** (negated sense).

All 15 named flags (ZF through NW, IDs 0–14) are valid operands for both instructions.

The signed-comparison jumps `jgt` and `jle` test a compound two-flag condition
(ZF and the NF==OF relationship) and require a preceding `icmp` or `icmpi` to have
set those flags correctly. They use the J encoding format and do not take a flag
operand.

### 8.6 `hreduce`

Syntax: `hreduce mnem, h_src, r/f/z_dst` (e.g., `hreduce argmx, h0, r2`).

17 reduction functions in five-letter mnemonics, organized into five categories:

| IDs | Category | Output | Mnemonics |
|-----|----------|--------|-----------|
| 0-5 | Float-to-Int | R[dst] (i64) | `round`, `floor`, `ceili`, `trunc`, `absol`, `negat` |
| 6-9 | Complex-to-Float | F[dst] (f64) | `magni`, `phase`, `realp`, `imagp` |
| 10-13 | Distribution | F[dst] or R[dst] | `meant` (F), `modev` (R), `argmx` (R), `varnc` (F) |
| 14-15 | Complex-to-Complex | Z[dst] (f64, f64) | `conjz`, `negtz` |
| 16 | Expectation | F[dst] (f64) | `expct`: sum_k eigenvalue_k * p_k |

The complex functions (6-9, 14 and 15) take a Float H value x as the
complex number x + 0i: no instruction puts a complex value in an H
register. Any other H value is a type error.

The `expct` function (ID 16) reads the eigenvalue of outcome k as the f64 bits
in CMEM[R[dst] + k], R[dst] being the R register numbered like the F
destination, and computes the weighted sum against the distribution's
probabilities. The eigenvalues are indexed by outcome value, not by position
in the distribution.

## 9. Resource Tracking

Each instruction has an associated `ResourceDelta` with five fields:

| Field | Description |
|-------|-------------|
| time | Execution cycles consumed |
| space | Register/memory slots written |
| superposition | Superposition created or consumed |
| entanglement | Entanglement created or consumed |
| interference | Interference effects (from measurement) |

The `ResourceTracker` accumulates deltas across execution for reporting.

## 10. Formal Operational Semantics

### 10.1 Machine State

The machine state is a tuple:

```
Sigma = (PC, R, F, Z, Q, H, CMEM, QMEM, PSW, CS, TID, N_threads, BPB)
```

where:
- `PC : N` -- program counter (instruction index)
- `R : [0..15] -> Z` -- integer register file (64-bit signed integers)
- `F : [0..15] -> R` -- floating-point register file (64-bit IEEE 754)
- `Z : [0..15] -> C` -- complex register file (pairs of f64)
- `Q : [0..7] -> QuantumRegister | NULL` -- quantum register file
- `H : [0..7] -> HybridValue | EMPTY` -- hybrid register file
- `CMEM : [0..2^20 - 1] -> Z` -- classical memory (64-bit cells)
- `QMEM : [0..255] -> QuantumRegister | NULL` -- quantum memory (consume-on-use)
- `PSW : PSW_State` -- program status word (all flags)
- `CS : List<N>` -- call stack (return addresses)
- `TID : N` -- thread identity (0-based index; 0 in single-threaded context)
- `N_threads : N` -- configured thread count (from pragma or CLI)
- `BPB : N | unlimited` -- Bell pair budget; 0 encodes unlimited

### 10.2 State Transition Function

The single-step transition function is:

```
step : Sigma x Program -> Sigma
step(sigma, P) = dispatch(sigma, P[sigma.PC])
```

### 10.3 Transition Rules

Notation: `sigma' = sigma[field := value]` denotes a state identical to
`sigma` except that `field` is updated to `value`.

**Arithmetic (`iadd`):**
```
                  v = R[lhs] + R[rhs]
  -------------------------------------------------------
  sigma --iadd(dst, lhs, rhs)--> sigma[R[dst] := v,
                                       PSW := update_arith(PSW, v),
                                       PC := PC + 1]
```

**Increment (`iinc`):**
```
                  v = R[src] + 1
  -------------------------------------------------------
  sigma --iinc(dst, src)--> sigma[R[dst] := v,
                                   PSW := update_arith(PSW, v),
                                   PC := PC + 1]
```

**Decrement (`idec`):**
```
                  v = R[src] - 1
  -------------------------------------------------------
  sigma --idec(dst, src)--> sigma[R[dst] := v,
                                   PSW := update_arith(PSW, v),
                                   PC := PC + 1]
```

**Integer Register Copy (`imov`):**
```
                  v = R[src]
  -------------------------------------------------------
  sigma --imov(dst, src)--> sigma[R[dst] := v,
                                   PSW.ZF := (v == 0),
                                   PSW.NF := (v < 0),
                                   PSW.OF := false,
                                   PC := PC + 1]
```

**Float Register Copy (`fmov`):**
```
                  v = F[src]
  -------------------------------------------------------
  sigma --fmov(dst, src)--> sigma[F[dst] := v,
                                   PC := PC + 1]
```

PSW is not modified by `fmov`.

**Complex Register Copy (`zmov`):**
```
                  v = Z[src]
  -------------------------------------------------------
  sigma --zmov(dst, src)--> sigma[Z[dst] := v,
                                   PC := PC + 1]
```

PSW is not modified by `zmov`.

**Unconditional Jump (`jmp`):**
```
                  addr = labels(target)
  -------------------------------------------------------
  sigma --jmp(target)--> sigma[PC := addr]
```

**Conditional Jump (`jif`):**
```
          R[pred] != 0       addr = labels(target)
  -------------------------------------------------------
  sigma --jif(pred, target)--> sigma[PC := addr]

          R[pred] == 0
  -------------------------------------------------------
  sigma --jif(pred, target)--> sigma[PC := PC + 1]
```

**Subroutine Call (`call`):**
```
                  addr = labels(target)
  -------------------------------------------------------
  sigma --call(target)--> sigma[CS := (PC + 1) :: CS,
                                PC := addr]
```

**Interrupt Handler Setup (`setiv`):**
```
                  addr = labels(target)
  -------------------------------------------------------
  sigma --setiv(trap_id, target)--> sigma[ISR[trap_id] := addr,
                                          PC := PC + 1]
```

**Interrupt Return (`reti`):**
```
                  addr = CS.top     CS' = CS.pop
  -------------------------------------------------------
  sigma --reti--> sigma[PC := addr,
                         CS := CS',
                         PSW := clear_maskable_traps(PSW)]
```

**Thread Count Query (`iccfg`):**
```
  -------------------------------------------------------
  sigma --iccfg(dst)--> sigma[R[dst] := sigma.N_threads,
                               PSW.ZF := (N_threads == 0),
                               PC := PC + 1]
```

**Thread Identity Query (`itid`):**
```
  -------------------------------------------------------
  sigma --itid(dst)--> sigma[R[dst] := sigma.TID,
                              PSW.ZF := (TID == 0),
                              PC := PC + 1]
```

**Register Compare (`icmp`):**
```
                  temp = R[ra] - R[rb]
  -------------------------------------------------------
  sigma --icmp(ra, rb)--> sigma[PSW.ZF := (temp == 0),
                                 PSW.NF := (temp < 0),
                                 PSW.OF := signed_overflow(R[ra], R[rb]),
                                 PC := PC + 1]
```

No destination register is written. The temporary difference is computed and discarded after flag update.

**Immediate Compare (`icmpi`):**
```
                  v = sign_extend(imm)
                  temp = R[ra] - v
  -------------------------------------------------------
  sigma --icmpi(ra, imm)--> sigma[PSW.ZF := (temp == 0),
                                   PSW.NF := (temp < 0),
                                   PSW.OF := signed_overflow(R[ra], v),
                                   PC := PC + 1]
```

**Negated Flag-Conditional Jump (`jmpfn`):**
```
          PSW[flag] == false     addr = labels(target)
  -------------------------------------------------------
  sigma --jmpfn(flag, target)--> sigma[PC := addr]

          PSW[flag] == true
  -------------------------------------------------------
  sigma --jmpfn(flag, target)--> sigma[PC := PC + 1]
```

This is the exact complement of `jmpf`: the branch is taken when the flag is **clear**.

**Signed Greater-Than Jump (`jgt`):**
```
          PSW.ZF == false  AND  PSW.NF == PSW.OF
          addr = labels(target)
  -------------------------------------------------------
  sigma --jgt(target)--> sigma[PC := addr]

          PSW.ZF == true  OR  PSW.NF != PSW.OF
  -------------------------------------------------------
  sigma --jgt(target)--> sigma[PC := PC + 1]
```

The condition `NF == OF` ensures that signed overflow does not invert the branch direction: when both flags agree, the subtraction result was non-negative and non-zero, meaning the left operand of the preceding `icmp` was strictly greater.

**Signed Less-or-Equal Jump (`jle`):**
```
          PSW.ZF == true  OR  PSW.NF != PSW.OF
          addr = labels(target)
  -------------------------------------------------------
  sigma --jle(target)--> sigma[PC := addr]

          PSW.ZF == false  AND  PSW.NF == PSW.OF
  -------------------------------------------------------
  sigma --jle(target)--> sigma[PC := PC + 1]
```

`jle` is the exact logical complement of `jgt`. For any machine state, exactly one of `jgt` and `jle` will be taken.

**Atomic Section Start (`hatms`):**
```
    PSW.forked = true
    barrier.wait(TID)        // full barrier
    barrier.wait_turn(TID)   // turns in thread-ID order, from thread 0
  -------------------------------------------------------
  sigma --hatms-->
    sigma[PSW.af := true,
          in_atomic_section := true,
          PC := PC + 1]
```

The full barrier ensures all N threads have arrived before any proceeds;
then each thread runs the section in its turn.

**Atomic Section End (`hatme`):**
```
    in_atomic_section = true
    last = barrier.end_turn(TID)                 // the next thread's turn
    last => SharedMemory.commit_snapshot()
    barrier.wait(TID)                            // second full barrier
  -------------------------------------------------------
  sigma --hatme-->
    sigma[PSW.af := false,
          in_atomic_section := false,
          PC := PC + 1]
```

All threads synchronize at the second barrier inside `hatme`, after the last
turn, before any proceeds past it.

**Quantum Preparation (`qprep`):**
```
                  qr = new_quantum_register(dist, default_qubits, force_dm)
  -------------------------------------------------------
  sigma --qprep(dst, dist)--> sigma[Q[dst] := qr,
                                     PC := PC + 1]
```

**Quantum Preparation with Runtime Qubit Count (`qprepn`):**
```
                  n = R[qubit_count_reg]
                  qr = new_quantum_register(dist, n, force_dm)
  -------------------------------------------------------
  sigma --qprepn(dst, dist, qubit_count_reg)--> sigma[Q[dst] := qr,
                                                       PC := PC + 1]
```

**Quantum Kernel (`qkernel`):**
```
    Q[src] != NULL     qr' = apply_kernel(Q[src], k, R[c0], R[c1])
  -------------------------------------------------------
  sigma --qkernel(dst, src, k, c0, c1)--> sigma[Q[src] := NULL,
                                                  Q[dst] := qr',
                                                  PSW := update_qmeta(PSW, qr'),
                                                  PC := PC + 1]
```

The updates apply in order: with dst = src the register holds qr'. The same
holds for every rule of the move rule (§6.1) below.

**Quantum Observation (`qobserve`):**
```
    Q[src] != NULL     p = diagonal_probabilities(Q[src])
  -------------------------------------------------------
  sigma --qobserve(dst_h, src_q, mode, ctx0, ctx1)--> sigma[H[dst_h] := obs(mode),
                                           Q[src_q] := NULL,
                                           PSW.DF := true,
                                           PC := PC + 1]

  obs(dist)   = Dist([(k, p_k) for p_k >= 1e-15])   (DIST_FLOOR)
  obs(prob)   = Float(p_{R[ctx0]})
  obs(sample) = Int(v), v drawn with probability p_v   (and PSW.ZF := (v == 0))
```

**Single-Qubit Measurement (`qmeas`):**
```
    Q[src_q] != NULL     (outcome, qr') = measure_qubit(Q[src_q], R[qubit_reg])
  -------------------------------------------------------
  sigma --qmeas(dst_r, src_q, qubit_reg)--> sigma[R[dst_r] := outcome as i64,
                                                    Q[src_q] := qr',
                                                    PC := PC + 1]
```

**Parity Measurement (`qmeasp`):**
```
    Q[src_q] != NULL     m = R[mask_reg] != 0     m < 2^n
    (outcome, qr') = measure_parity(Q[src_q], m)
  -------------------------------------------------------
  sigma --qmeasp(dst_r, src_q, mask_reg)--> sigma[R[dst_r] := outcome as i64,
                                                     Q[src_q] := qr',
                                                     PSW.ZF := (outcome == 0),
                                                     PC := PC + 1]

  P(outcome) = Tr(Pi_outcome rho),  qr' = Pi_outcome rho Pi_outcome / P(outcome),
  Pi_0 = (I + Z_m)/2,  Pi_1 = (I - Z_m)/2,  Z_m = prod_{i: bit i of m} Z_i
```

**Structure Query (`qinfo`):**
```
    Q[src_q] != NULL     S = structure(Q[src_q])  (§6.9)
    v = block_S(R[arg_reg])  if sel = block,  R[arg_reg] < n
        known_S              if sel = known
        values_S             if sel = values
        x of frame(Q[src_q]) if sel = xframe
        z of frame(Q[src_q]) if sel = zframe
        heralds(Q[src_q])    if sel = erased
  -------------------------------------------------------
  sigma --qinfo(dst_r, src_q, sel, arg_reg)--> sigma[R[dst_r] := v,
                                                     PSW.ZF := (v == 0),
                                                     PSW.NF := (v < 0),
                                                     PC := PC + 1]
```

**Pauli Frame Correction (`qframe`):**
```
    Q[src_q] != NULL     x = R[x_reg]     z = R[z_reg]     x, z < 2^n
  -------------------------------------------------------
  sigma --qframe(src_q, x_reg, z_reg)--> sigma[frame(Q[src_q]) := frame(Q[src_q]) XOR (x, z),
                                                PC := PC + 1]
```

**Monitor Query (`qinfof`):**
```
    Q[src_q] != NULL     m = monitor(Q[src_q]) defined
  -------------------------------------------------------
  sigma --qinfof(dst_f, src_q)--> sigma[F[dst_f] := m, PC := PC + 1]
```

**CNOT Gate (`qcnot`):**
```
    Q[src] != NULL     ctrl = R[ctrl_qubit_reg]     tgt = R[tgt_qubit_reg]
    qr' = apply_cnot(Q[src], ctrl, tgt)
  -------------------------------------------------------
  sigma --qcnot(dst, src, ctrl_qubit_reg, tgt_qubit_reg)--> sigma[Q[src] := NULL,
                                                                    Q[dst] := qr',
                                                                    PC := PC + 1]
```

**Partial Trace (`qptrace`):**
```
    Q[src] != NULL     na = R[num_qubits_a_reg]
    qr' = partial_trace_b(Q[src], na)     // always Mixed
  -------------------------------------------------------
  sigma --qptrace(dst, src, num_qubits_a_reg)--> sigma[Q[src] := NULL,
                                                         Q[dst] := qr',
                                                         PC := PC + 1]
```

The traced-out qubits are discarded, and Q[src] is consumed (§6.1).

**Tensor Product (`qtensor`):**
```
    src0 != src1     Q[src0] != NULL     Q[src1] != NULL
    qr' = tensor_product(Q[src0], Q[src1])
  -------------------------------------------------------
  sigma --qtensor(dst, src0, src1)--> sigma[Q[dst] := qr',
                                            Q[src0] := NULL,
                                            Q[src1] := NULL,
                                            PC := PC + 1]
```

**Quantum Register Handle Exchange (`qxch`):**
```
    Q[a] != NULL     Q[b] != NULL     a != b
    tmp = Q[a]
  -------------------------------------------------------
  sigma --qxch(a, b)--> sigma[Q[a] := Q[b],
                               Q[b] := tmp,
                               PC  := PC + 1]

    a == b
  -------------------------------------------------------
  sigma --qxch(a, a)--> sigma[PC := PC + 1]
```

PSW is not modified by `qxch`. When `a == b`, the assembler encodes `nop`; the
transition rule above states the equivalent runtime identity for completeness.
No quantum state is evolved, no gate is applied, and the Bell pair budget is
unchanged. The operation is total provided both handles are non-NULL; if either
slot is NULL, the VM raises `CqamError::UninitializedRegister`.

**Hybrid Reduce (`hreduce`):**
```
    H[src] = val     result = reduce(val, func_mnem)
  -------------------------------------------------------
  sigma --hreduce(func_mnem, src, dst)--> sigma[target_reg[dst] := result,
                                                PC := PC + 1]
```

**Halt (`halt`):**
```
  -------------------------------------------------------
  sigma --halt--> sigma[PSW.trap_halt := true]
```

**Quantum Store -- Teleportation (`qstore`):**
```
    Q[src] != NULL     BPB_cfg = 0 (unlimited)  or  BPB >= n
    handle = Q[src]     n = qubits(handle)
  -------------------------------------------------------
  sigma --qstore(src_q, addr)-->
    sigma[QMEM[addr] := handle,
          Q[src_q]   := NULL,
          BPB        := if BPB_cfg = 0 then BPB else BPB - n,
          PC         := PC + 1]

    Q[src] != NULL     BPB_cfg > 0     BPB < n  (budget used up)
  -------------------------------------------------------
  sigma --qstore(src_q, addr)--> sigma[PSW.int_quantum_err := true]
    => CqamError::BellPairExhausted { instruction: "QSTORE" }  (stops the program)
```

Note: Q[src_q] is consumed; the state moves to QMEM[addr]. If a noise model
is active, a depolarizing channel proportional to `(1 - bell_pair_fidelity)`
is applied to QMEM[addr] after the move.

**Quantum Load -- Teleportation (`qload`):**
```
    QMEM[addr] != NULL     BPB_cfg = 0 (unlimited)  or  BPB >= n
    handle = QMEM[addr]     n = qubits(handle)
  -------------------------------------------------------
  sigma --qload(dst_q, addr)-->
    sigma[Q[dst_q]   := handle,
          QMEM[addr] := NULL,
          BPB        := if BPB_cfg = 0 then BPB else BPB - n,
          PC         := PC + 1]

    QMEM[addr] != NULL     BPB_cfg > 0     BPB < n  (budget used up)
  -------------------------------------------------------
  sigma --qload(dst_q, addr)--> sigma[PSW.int_quantum_err := true]
    => CqamError::BellPairExhausted { instruction: "QLOAD" }  (stops the program)
```

Note: QMEM[addr] is consumed; the state moves to Q[dst_q]. Teleportation noise
is applied in the same way as for `qstore`. A `qstore` followed by a `qload` is a
move round-trip: the state returns to the Q register file, but two Bell pairs
a qubit have been consumed and noise has been applied twice (once per
operation).

**Quantum Kernel with Float Context (`qkernelf`):**
```
    Q[src] != NULL     qr' = apply_kernel(Q[src], k, F[fctx0], F[fctx1])
  -------------------------------------------------------
  sigma --qkernelf(dst, src, k, fctx0, fctx1)-->
    sigma[Q[src] := NULL,
          Q[dst] := qr',
          PSW := update_qmeta(PSW, qr'),
          PC := PC + 1]
```

**Quantum Kernel with Complex Context (`qkernelz`):**

Same form as `qkernelf`, context parameters read from Z-file: Z[zctx0], Z[zctx1].

**Register-Parameterized Preparation (`qprepr`):**
```
                  dist_id = R[dist_reg] as u8
                  qr = new_quantum_register(dist_id, default_qubits, force_dm)
  -------------------------------------------------------
  sigma --qprepr(dst, dist_reg)--> sigma[Q[dst] := qr,
                                          PC := PC + 1]
```

**Amplitude Encoding (`qencode`):**
```
    psi = read_regs(file_sel, src_base, count)
    qr = Pure(normalize(psi))
  -------------------------------------------------------
  sigma --qencode(dst, src_base, count, file_sel)-->
    sigma[Q[dst] := qr,
          PSW := update_qmeta(PSW, qr),
          PC := PC + 1]
```

count must be a power of 2. file_sel selects R (0), F (1), or Z (2).
`qencode` always produces a Pure register.

### 10.4 Execution Semantics

A program P executes from initial state sigma_0:

```
run(sigma_0, P) = sigma_n
  where sigma_n = step^n(sigma_0, P)
  and   sigma_n.PSW.trap_halt = true
  or    sigma_n.PC >= |P|
```

### 10.5 Resource Accounting

Each transition produces a resource delta:

```
step_r : Sigma x Program -> (Sigma, ResourceDelta)
R_total = sum_{i=0}^{n-1} delta_i
```

## 11. Data Section

CQAM programs support a `.data` section for declaring initialized CMEM contents
at assembly time. The data section is processed before `.code` and populates
CMEM cells that are available to the program at address 0 onward.

### 11.1 Directives

| Directive | Syntax | Description |
|-----------|--------|-------------|
| `.org` | `.org N` | Set allocation pointer to address N |
| `.ascii` | `.ascii "string"` | The string's UTF-8 bytes, one per cell, NUL-terminated |
| `.asciiz` | `.asciiz "string"` | Alias for `.ascii` |
| `.i64` | `.i64 v1, v2, ...` | Literal i64 values |
| `.f64` | `.f64 v1, v2, ...` | f64 values stored as `to_bits() as i64` |
| `.c64` | `.c64 z1, z2, ...` | Complex values in `aJb` format; 2 cells per entry |
| `.qstate` | `.qstate re_a, im_a, re_b, im_b` | One qubit's amplitudes (alpha, beta) as 4 f64 cells, as `qprepsm` reads them; they must be normalized |
| `.equ` | `.equ name, value` | Names a number, used as `@name` (any section) |

### 11.2 Label Resolution

Labels declared in `.data` (e.g., `mydata:`) create three reference forms
available in `.code`:
- `@mydata` -- resolves to the CMEM base address of that label
- `@mydata.len` -- resolves to the logical entry count (for `.c64`, the number
  of complex entries, not the raw cell count; for `.ascii`, the cell count
  including the NUL terminator)
- `@mydata.strlen` -- the cells before the first NUL: a string's length,
  without its terminator

### 11.3 `.c64` Format

Complex literals use `realJimag` format. Both parts support scientific notation.
A trailing comma continues the directive on the next line:

```
.c64 1.0j0.0               # 1 + 0i
.c64 -1.5j2.5              # -1.5 + 2.5i
.c64 1.5e-3j-2.0e1         # scientific notation
.c64 0j1.0                 # pure imaginary

.c64 1.0j0.0,  1.0j0.0,
     1.0j0.0, -1.0j0.0     # continuation across lines
```

Each `.c64` entry occupies two consecutive CMEM cells: the real part as
`f64::to_bits() as i64` at `base + 2k`, and the imaginary part at
`base + 2k + 1`.

### 11.4 Example

```
.data
    .org 200
diag:
    .c64 1.0j0.0, -1.0j0.0,
         1.0j0.0,  1.0j0.0

    .org 1000
msg:
    .ascii "Result = %d\n"

.code
    ildi r0, @diag         # r0 = 200 (CMEM base address of diag)
    ildi r1, @diag.len     # r1 = 4  (complex entry count)
    qkernel diag, q1, q0, r0, r1
```

## 12. Shared and Private Memory Sections

### 12.1 `.shared` Section

The `.shared` section declares a CMEM region shared across all threads in an
`hfork`/`hmerge` block. It is declared at the top level alongside `.data` and
`.code`. Several `.shared` lines continue one region.

Syntax:

```
.shared
    .org 4096
shared_counter:
    .i64 0
lanes:
    .i64 0, 0, 0, 0
```

- The section is laid out like `.data`. The region starts at the address of
  its first directive (`.org` sets it; without one it is 0).
- It spans the cells its directives declare: here five, 4096 to 4100.
- It may not overlap cells a `.data` directive declares: loading it would
  overwrite them, so the assembler reports the overlap as an error.
- Labels declared inside the section follow the same `@label` / `@label.len`
  reference syntax as `.data` labels.

Consistency: snapshot-commit (see section 8.4). The initial cell values are
copied from the program's CMEM at `hfork` time. After `hmerge`, the final
committed state is written back to thread 0's CMEM.

### 12.2 `.private` Section

The `.private` section declares per-thread scratch space that is independent
across all threads. If `.size` appears more than once, the last one counts.

Syntax:

```
.private
    .size 64
```

`.size` specifies the number of cells. The VM does not use it: outside
`.shared`, every thread already receives an isolated copy of CMEM, so writes by
one thread are never visible to another. Private memory is not involved in
snapshot-commit consistency and is not written back at `hmerge`.

### 12.3 Section Interaction Rules

| Section | Visible to all threads | Needs atomic section for writes | Written back at `hmerge` |
|---------|----------------------|--------------------------------|------------------------|
| `.data` / general CMEM | Thread-local copy | N/A (no sharing) | No (each thread independent) |
| `.shared` | Yes (snapshot outside atomic, live inside) | Yes | Yes (from thread 0) |
| `.private` | No (per-thread copy) | N/A | No |

## 13. Parallel Execution Programming Guide

### 13.1 SPMD Pattern

All threads execute the same instruction stream. The canonical idiom for
data-parallel work:

```
#! threads 4

.shared
    .org 4096
lanes:
    .i64 0, 0, 0, 0       # one cell per thread

.code
    hfork
    itid  r0              # r0 = this thread's ID (0-3)
    iccfg r1              # r1 = total threads (4)

    # ... per-thread work using r0 as lane index ...

    hmerge
    halt
```

### 13.2 Atomic Section Pattern

Use `hatms`/`hatme` to perform serialized reductions into shared memory:

```
    hfork
    itid  r0
    # ... compute per-thread result in r2 ...

    hatms                       # all threads rendezvous; then one at a time
    ildm r3, @shared_counter    # r3 = current shared value (live data)
    iadd r3, r3, r2             # accumulate this thread's result
    istr r3, @shared_counter
    hatme                       # the last turn commits; all threads resume

    ildm r4, @shared_counter    # every thread reads the total
    hmerge
    halt
```

After `hatme`, every thread reads the sum of all threads' results, and after
`hmerge` it is in thread 0's CMEM.

### 13.3 Quantum State in Parallel Regions

Quantum registers are thread-local within a parallel region: each thread has
its own Q file, its own QMEM and its own quantum backend, so registers are
never shared between threads and no locking is involved.
- No Q register may be live at `hfork`, nor in any thread at `hmerge`. Workers
  start with an empty QMEM and must leave it empty. Violations raise
  `ForkError` naming the thread and register. The rule is the same for every
  thread count, so whether a program is valid does not depend on `--threads`.
- Liveness is a property of each register: PSW.QF does not decide it, since
  `qobserve` clears QF even while other registers are still live.
- Quantum operations (`qkernel`, `qobserve`, etc.) are permitted in the parallel
  region but NOT inside `hatms`/`hatme` atomic sections.

### 13.4 CLI Thread Override

The `--threads <n>` flag on `cqam-run` overrides the pragma value:

```
cqam-run myprogram.cqam --threads 8
```

Valid range: 1-256. Specifying `--threads 1` reverts to single-threaded
execution (`hfork`/`hmerge` become flag-only no-ops, `hatms`/`hatme` become trivial
single-thread atomic sections).
