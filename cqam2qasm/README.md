# cqam2qasm — CQAM to OpenQASM 3.0 Translator

A command-line tool for converting CQAM (Classical-Quantum Abstract Machine)
assembly files into OpenQASM 3.0 format. The translator is built on the
three-stage `cqam-codegen` pipeline: scan (identify quantum resources),
declare (emit register and gate declarations), and emit (translate each
instruction).

## Usage

```bash
cargo run --bin cqam2qasm -- <file.cqam> [OPTIONS]
```

### Options

| Option | Description |
|--------|-------------|
| `-o, --out <file>` | Write output to `<file>` (default: stdout) |
| `--fragment` | Emit the circuit body only — no QASM header, no register declarations, no gate or kernel subroutine definitions |
| `--expand` | Write each kernel's circuit inline (the default without `--fragment`) |
| `--no-expand` | Call kernels as subroutines, defined in standalone output (the default with `--fragment`) |
| `--strict` | Refuse a program with an instruction the QASM does not implement (exit status 1, no output) |
| `--doc` | Print the CQAM instruction mnemonics by class and exit |

### Examples

Translate a program to a complete standalone QASM file with kernel expansion:

```bash
cargo run --bin cqam2qasm -- examples/qpu/ghz.cqam -o ghz.qasm --expand
```

Emit only the circuit body for embedding in a larger QASM program:

```bash
cargo run --bin cqam2qasm -- examples/qpu/teleportation.cqam --fragment
```

Print output to stdout:

```bash
cargo run --bin cqam2qasm -- examples/protocols/ghz_witness.cqam --expand
```

## Emit Modes

**Full mode (default):** Emits a complete OpenQASM 3.0 file: the version
header, `include "stdgates.inc"`, a declaration for each register the
program uses (quantum and hybrid registers as wide as its `#! qubits`
pragma, 2 qubits without one), the subroutines its gates and kernels call,
and the translated body.

**Fragment mode (`--fragment`):** Emits only the circuit body. Useful when
the CQAM snippet is to be embedded in a hand-written QASM context where
declarations and the subroutines it calls already exist.

**Kernel expansion (`--expand`):** Rather than calling a subroutine such as
`entangle(q0);`, the translator writes the kernel's circuit inline. A
Fourier transform's qubits come from registers at run time, so its gates
are written under conditions on them. init,
entangle, fourier, fourier_inv, diffuse, rotate and phase_shift have
circuits, for the register size of the program's `#! qubits` pragma, and
each equals the simulator's kernel up to a global phase. grover_iter, controlled_u,
diagonal_unitary and permutation take their targets or tables at run time
and have none; see [the QASM reference](../reference/qasm.md#5-kernel-circuits).

## Instruction Translation

Integer, float and complex arithmetic, preparations of `zero`, `unif`,
`bell` and `ghzs`, kernels with circuits and `qobserve` in `dist` mode
translate to QASM statements. The gates take their qubits from integer
registers, known at run time, so each becomes a call of a subroutine that
compares the registers with every qubit index: `qcnot`, `qcz`, `qswap`,
`qrot`, `qreset` and `qmeas` (`cx_at(q0, R0, R1);`), and the masked gates
`qhadm`, `qflip` and `qphase` (`h_mask(q0, R2);`), and the parity
measurement `qmeasp` (`R0 = int[64](measure_parity(q0, R1));`, a CNOT
ladder around one measurement). A standalone program
defines the subroutines it calls. Instructions with no QASM equivalent —
classical memory, jumps, flag comparisons, threads, hybrid reductions,
interrupts, host calls, `prob` and `sample` observations and the others
[the QASM reference](../reference/qasm.md#7-what-the-qasm-does-not-implement)
lists — are written as comments, so the program still reads in order, but
the QASM then does not do what the CQAM program does. `cqam2qasm` warns
about each of them on stderr, with its source lines, and `--strict` refuses
the program instead.

## Dependencies

- `cqam-core` — instruction types and text parser
- `cqam-codegen` — three-stage QASM emission pipeline

## Testing

```bash
cargo test --package cqam2qasm
```

---

Built as part of the CQAM toolchain. For a project overview see the top-level
[README.md](../README.md).
