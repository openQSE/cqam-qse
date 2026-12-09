# CQAM QASM Generation Semantics

## 1. Overview

The `cqam-codegen` crate translates CQAM instruction sequences into OpenQASM 3.0
output. The emission follows a three-phase pipeline:

1. **SCAN** -- Walk all instructions, collect used register indices and metadata.
2. **DECLARE** -- Emit one type declaration per used register (standalone mode only).
3. **EMIT** -- Translate each instruction to QASM body lines.

The entry point is `emit_qasm()` in `cqam-codegen/src/qasm/emit.rs`. It
takes the parsed program, whose `#! qubits` pragma sizes the quantum
registers, and returns the QASM with the list of instructions it does not
implement (§7). `emit_qasm_program()` takes bare instructions and returns
the QASM alone.

## 2. Emit Modes

| Mode | Description |
|------|-------------|
| Standalone | Full program: OPENQASM header, includes, declarations, gate subroutines (§4.12), kernel subroutine definitions (§6), body, footer. |
| Fragment | Body only: no header, no includes, no declarations, no gate or kernel subroutine definitions. Suitable for embedding in a larger QASM program, which defines the subroutines the body calls. |

## 3. Register Declaration Mapping

In standalone mode, the emitter declares only registers that appear in the program:

| CQAM Register | QASM Declaration |
|---------------|-----------------|
| r{n} | `int[64] R{n};` |
| f{n} | `float[64] F{n};` |
| z{n} | `float[64] Z{n}_re;` and `float[64] Z{n}_im;` |
| q{n} | `qubit[N] q{n};`, N the `#! qubits` pragma, 2 without one (the VM's default) |
| h{n} | `bit[N] H{n};` |
| CMEM (if used) | `// @cqam.cmem: classical memory (1048576 x int[64]) -- no QASM equivalent` |

Complex registers are lowered to paired floats (real and imaginary parts).
A program with `zmul` or `zdiv` also declares their temporaries once:
`float[64] _tmp_re;`, `float[64] _tmp_im;` and `float[64] _denom;`.

### 3.1 Registers that change size

A CQAM quantum register holds a handle, and `qtensor` gives it a state of
another size: `qtensor q2, q0, q1` makes q2 the qubits of q0 and q1. An
OpenQASM register has one name and a fixed size. So the emitter follows
each register through the program, in order (as the QASM runs: jumps are
comments there, or `if`s over code that keeps every register's name, §4.9),
and names the QASM register it is at each point:

- `q{n}` at first, declared as above;
- after `qtensor`, an alias of its sources' qubits, the first source's
  first: `let q2_1 = q0 ++ q1;`, a `qubit[4]` for registers of 2 qubits.
  CQAM's qubit 0 is the most significant bit of a basis state, and the
  first source's qubits are the product's first, so qubit i of `q2_1` is
  the VM's qubit i of q2. The alias is used for q2 until q2 gets another
  state; an alias of an alias is one more `let`;
- after its qubits went into a `qtensor`, a register given a new state
  (by `qprep`, or by a preparation the QASM does not implement) gets fresh
  qubits, as the VM gives it a new state: `qubit[2] q0_1;`, declared with
  the others, or, in a fragment, in the body before the instruction. So
  does a `qtensor` product given a new state, whose size is not the
  registers'.

The suffix `_v` counts a register's fresh registers and aliases. Gate and
kernel subroutines (§4.12, §6) take registers of one size: those for
another size than N have it in their name, `cx_at_4q(q2_1, R0, R1);`, and
a hybrid register measuring such a register is `bit[4] H0_4q;`.

## 4. Instruction Translation

### 4.1 Integer Arithmetic

| CQAM | QASM |
|------|------|
| `iadd r2, r0, r1` | `R2 = R0 + R1;` |
| `isub r3, r1, r0` | `R3 = R1 - R0;` |
| `imul r4, r0, r1` | `R4 = R0 * R1;` |
| `idiv r4, r2, r1` | `R4 = R2 / R1;` |
| `imod r5, r1, r0` | `R5 = R1 % R0;` |
| `iinc r0` | `R0 = R0 + 1;` |
| `idec r0` | `R0 = R0 - 1;` |
| `imov r1, r0` | `R1 = R0;` |

### 4.2 Integer Bitwise

| CQAM | QASM |
|------|------|
| `iand r2, r0, r1` | `R2 = R0 & R1;` |
| `ior r2, r0, r1` | `R2 = R0 \| R1;` |
| `ixor r2, r0, r1` | `R2 = R0 ^ R1;` |
| `inot r2, r0` | `R2 = R0 ^ -1;` |
| `ishl r2, r0, 4` | `R2 = R0 << 4;` |
| `ishr r2, r0, 4` | `R2 = R0 >> 4;` |

### 4.3 Integer Memory

| CQAM | QASM |
|------|------|
| `ildi r0, 42` | `R0 = 42;` |
| `ildm r0, 100` | `// @cqam.ldm R0, CMEM[100]` (no QASM equivalent; likewise `fldm`, `zldm`) |
| `istr r0, 100` | `// @cqam.str CMEM[100], R0` (no QASM equivalent; likewise `fstr`, `zstr`) |
| `ildx r1, r0` | `// @cqam.ldx R1, CMEM[R0]` (no QASM equivalent; likewise `fldx`, and `zldx` for each part) |
| `istrx r0, r1` | `// @cqam.strx CMEM[R1], R0` (no QASM equivalent; likewise `fstrx`, and `zstrx` for each part) |

### 4.4 Integer Comparison

| CQAM | QASM |
|------|------|
| `ieq r3, r0, r1` | `if (R0 == R1) { R3 = 1; } else { R3 = 0; }` |
| `ilt r3, r0, r1` | `if (R0 < R1) { R3 = 1; } else { R3 = 0; }` |
| `igt r3, r0, r1` | `if (R0 > R1) { R3 = 1; } else { R3 = 0; }` |
| `icmp r0, r1` | `// @cqam.cmp R0, R1` (sets the PSW flags: no QASM equivalent) |
| `icmpi r0, 5` | `// @cqam.cmpi R0, 5` (no QASM equivalent) |

### 4.5 Float Arithmetic

Same pattern as integer, using F-prefixed registers. Float comparison results
are written to integer registers (since the result is boolean 0 or 1).

| CQAM | QASM |
|------|------|
| `fldi f0, 3` | `F0 = 3.0;` |
| `fadd f2, f0, f1` | `F2 = F0 + F1;` (likewise `fsub`, `fmul`, `fdiv`) |
| `fmov f1, f0` | `F1 = F0;` |
| `feq r3, f0, f1` | `if (F0 == F1) { R3 = 1; } else { R3 = 0; }` (likewise `flt`, `fgt`) |

### 4.6 Float Math

| CQAM | QASM |
|------|------|
| `fsin f1, f0` | `F1 = sin(F0);` |
| `fcos f1, f0` | `F1 = cos(F0);` |
| `fatan2 f2, f0, f1` | atan2(F0, F1) by quadrant: `if (F1 > 0.0) { F2 = arctan(F0 / F1); }`, then `else if` branches adding or subtracting `pi` for `F1 < 0.0`, and `pi / 2.0`, `-pi / 2.0` or `0.0` for `F1 == 0.0` (QASM's `arctan` takes one argument) |
| `fsqrt f1, f0` | `F1 = sqrt(F0);` |

### 4.7 Complex Arithmetic

Complex operations are lowered to paired float operations:

| CQAM | QASM |
|------|------|
| `zadd z2, z0, z1` | `Z2_re = Z0_re + Z1_re;` and `Z2_im = Z0_im + Z1_im;` |
| `zsub z2, z0, z1` | `Z2_re = Z0_re - Z1_re;` and `Z2_im = Z0_im - Z1_im;` |
| `zmov z1, z0` | `Z1_re = Z0_re;` and `Z1_im = Z0_im;` |
| `zmul z2, z0, z1` | Standard (a+bi)(c+di) expansion, through `_tmp_re` and `_tmp_im` |
| `zdiv z2, z0, z1` | Division by the conjugate, through `_denom`, `_tmp_re` and `_tmp_im` |
| `zldi z0, 3, -2` | `Z0_re = 3.0;` and `Z0_im = -2.0;` |

### 4.8 Type Conversion

| CQAM | QASM |
|------|------|
| `cvtif f0, r0` | `F0 = float[64](R0);` |
| `cvtfi r0, f0` | `R0 = int[64](F0);` |
| `cvtfz z0, f0` | `Z0_re = F0;` and `Z0_im = 0.0;` |
| `cvtzf f0, z0` | `F0 = Z0_re;` |

### 4.9 Control Flow

| CQAM | QASM |
|------|------|
| `jmp target` | `// @cqam.jmp target` |
| `jif r0, target` | `// @cqam.jif R0, target` |
| `jgt target` | `// @cqam.jgt target` (likewise `jle`) |
| `call target` | `// CALL target [no QASM equivalent]` |
| `ret` | `// RET [no QASM equivalent]` |
| `halt` | `// HALT` |
| `nop` | nothing |
| `target:` | `// @cqam.label target` |

OpenQASM 3 has no jumps or labels, but it branches on classical values. A
`jif` forward over straight code is written as an `if` on its predicate
register:

| Shape | CQAM | QASM |
|-------|------|------|
| skip | `jif r3, end`, *then*, `end:` | `if (R3 == 0) {` *then* `}` |
| either | `jif r3, other`, *then*, `jmp end`, `other:`, *else*, `end:` | `if (R3 == 0) {` *then* `} else {` *else* `}` |
| correction | `jif r3, other`, `jmp end`, `other:`, *else*, `end:` | `if (R3 != 0) {` *else* `}` |

A correction by a mid-circuit outcome (`qmeas r3, ...`, then a gate when
it read 1) takes the last shape, which a device with dynamic circuits
runs. Straight code has no label, jump, call, return, `halt`, thread
instruction, interrupt or host call, and no preparation that needs fresh
qubits or `qtensor` alias (their declarations cannot go in a block, and
the registers after it would depend on the branch taken); the label
between the blocks must be the `jif`'s target alone. The label at the end
stays a comment. Every other jump is a comment, and there the QASM does
not branch where the program does.

### 4.10 Quantum State Preparation

| CQAM | QASM |
|------|------|
| `qprep q0, zero` | distribution comment, then `reset q0;` |
| `qprep q0, uniform` | distribution comment, `reset q0;`, then `h` on each qubit |
| `qprep q0, bell` | distribution comment, `reset q0;`, `h q0[0];`, `cx q0[0], q0[1];` |
| `qprep q0, ghz` | distribution comment, `reset q0;`, `h q0[0];`, then `cx q0[0], q0[i];` for each other qubit (at least 2 qubits) |
| `qprepr q0, r0` | `// @cqam.qprepr Q0 = prep(R[0]);` (distribution chosen at run time: no QASM equivalent) |
| `qprepn q0, 0, r1` | `// @cqam.qprepn Q0 = prep(dist=zero, qubits=R1)` (register size chosen at run time: no QASM equivalent) |
| `qencode q0, f0, 4, 1` | `// @cqam.qencode Q0 = encode(F, base=0, count=4);` (no QASM equivalent) |
| `qmixed q0, r5, r6` | `// @cqam.qmixed Q0 = mixed_state(CMEM[R5], count=R6) [no QASM equivalent]` |
| `qpreps q0, z0, 2` | `// @cqam.qpreps Q0 from Z0 count 2` (no QASM equivalent) |
| `qprepsm q0, r0, r1` | `// @cqam.qprepsm Q0 base R0 count R1` (no QASM equivalent) |

### 4.11 Quantum Kernel Operations

| CQAM | QASM |
|------|------|
| `qkernel qfft, q0, q0, r0, r1` | Kernel header comment, then the kernel's circuit or a subroutine call (§5) |
| `qkernelf drot, q0, q0, f0, f1` | `rotate(q0, F0);` (expanded: its circuit; the angle from F0, §5) |
| `qkernelz phsh, q0, q0, z0, z1` | `phase_shift(q0, sqrt(Z0_re * Z0_re + Z0_im * Z0_im));` (expanded: its circuit, §5) |

### 4.12 Qubit-Level Gate Operations

| CQAM | QASM |
|------|------|
| `qcnot q0, q0, r0, r1` | `cx_at(q0, R0, R1);` |
| `qcz q0, q0, r0, r1` | `cz_at(q0, R0, R1);` |
| `qswap q0, q0, r0, r1` | `swap_at(q0, R0, R1);` |
| `qrot q0, q0, r0, y, f0` | `ry_at(q0, R0, F0);` (`rx_at`, `ry_at`, `rz_at` by axis) |
| `qreset q0, q0, r0` | `reset_at(q0, R0);` |
| `qhadm q0, q0, r2` | `h_mask(q0, R2);` (H on each qubit i whose bit i of R2 is set) |
| `qflip q0, q0, r2` | `x_mask(q0, R2);` |
| `qphase q0, q0, r2` | `z_mask(q0, R2);` |
| `qcustom q1, q0, r3, r4` | `// @cqam.qcustom Q1 = custom_unitary(Q0, CMEM[R3], dim=R4)` (no QASM equivalent) |

The qubits of these gates are R-register values, known at run time.
OpenQASM 3 only requires implementations to index a quantum register with
a constant (an index of non-`const` type may be refused), so each gate is a
call of a subroutine that compares the registers with every constant
index. A standalone program defines the subroutines it calls, for its
register size, before the body:

```qasm
def cx_at(qubit[2] q, int[64] a, int[64] b) {
    if (a < 0 || a >= 2 || b < 0 || b >= 2 || a == b) { end; }
    if (a == 0 && b == 1) { cx q[0], q[1]; }
    if (a == 1 && b == 0) { cx q[1], q[0]; }
}
def h_mask(qubit[2] q, int[64] m) {
    if (((m >> 0) & 1) == 1) { h q[0]; }
    if (((m >> 1) & 1) == 1) { h q[1]; }
}
```

A fragment calls them, and the program it is embedded in defines them
(`emit_gate_definitions` with a standalone configuration gives the
definitions). A gate on a register of another size, a `qtensor` product,
calls the subroutine for that size, defined the same way: `cx_at_4q(q2_1,
R0, R1);` and `def cx_at_4q(qubit[4] q, int[64] a, int[64] b)` (§3.1). An index the VM refuses, out of range or the same qubit twice,
stops the VM with an error that no handler can catch; the subroutine ends
the program there (`end;`), so nothing after it runs either, though QASM
has no way to report the error. Masks have no such check: the VM accepts
any mask, and bits past the register select nothing. A
gate whose destination register differs from its source (`qcnot q1, q0,
...`) moves the state in the VM; the QASM applies it to the destination in
place, and lists the instruction as unsupported.

### 4.13 Measurement Operations

All CQAM measurement operations are destructive or partial; non-destructive
observation does not exist in the ISA.

| CQAM | QASM |
|------|------|
| `qobserve h0, q1, 0, r0, r0` | `H0 = measure q1;` (mode=`dist`). `prob` and `sample` modes emit annotation comments. Destructive: q1 is consumed. |
| `qmeas r3, q0, r0` | `R3 = int[64](measure_at(q0, R0));`: `measure_at` measures the qubit R0 names and returns the bit, cast to the integer register |
| `qmeasp r3, q0, r1` | `R3 = int[64](measure_parity(q0, R1));`: `measure_parity` gathers the parity of the qubits mask R1 selects onto the highest of them with `cx`, measures it and undoes the `cx`s; a mask selecting none, or a qubit past the register, ends the program |

### 4.14 Mixed-State / Structural Operations

| CQAM | QASM |
|------|------|
| `qtensor q2, q0, q1` | `let q2_1 = q0 ++ q1;` (an alias of the sources' qubits, §3.1; the same register twice is refused, as the VM refuses it) |
| `qptrace q1, q0, r0` | `// @cqam.qptrace Q1 = Tr_B(Q0, qubits_a=R0) [no QASM equivalent]` |
| `qload q0, 10` | `// QLOAD q0 from QMEM[10] [no QASM equivalent]` |
| `qstore q0, 10` | `// QSTORE q0 to QMEM[10] [no QASM equivalent]` |
| `qxch q0, q1` | `// @cqam.qxch Q0 <-> Q1 [handle swap, no gates]` (no QASM equivalent) |
| `qinfo r0, q1, known, r2` | `// @cqam.qinfo R0 = known(Q1, R2)` (no QASM equivalent: a query of the VM's bookkeeping) |
| `qinfof f0, q1` | `// @cqam.qinfof F0 = monitor(Q1)` (no QASM equivalent: a decoherence monitor reading) |
| `qframe q0, r1, r2` | `pauli_frame(q0, R1, R2);`: applies the correction at once, `z` on the qubits R2 selects, then `x` on those R1 selects; the results are those of the frame. A bit past the register ends the program |

### 4.15 Hybrid Operations

All hybrid operations emit CQAM-specific annotation comments:

| CQAM | QASM |
|------|------|
| `hfork` | `// @cqam.hfork: begin parallel execution region` |
| `hmerge` | `// @cqam.hmerge: end parallel execution region, merge results` |
| `hatms` | `// @cqam.hatms` |
| `hatme` | `// @cqam.hatme` |
| `jmpf ef, target` | `// @cqam.jmpf: if PSW.EF goto target` |
| `jmpfn ef, target` | `// @cqam.jmpfn EF, target` |
| `hreduce modev, h0, r2` | `// @cqam.hreduce: R2 = mode(H0)` |

### 4.16 Interrupt Operations

| CQAM | QASM |
|------|------|
| `setiv 0, handler` | `// @cqam.setiv trap=arithmetic, target=handler` (no QASM equivalent) |
| `reti` | `// @cqam.reti` (no QASM equivalent) |

### 4.17 Host Calls and Machine Configuration

| CQAM | QASM |
|------|------|
| `ecall print_int` | `// ECALL PRINT_INT (host I/O)` (no QASM equivalent) |
| `iqcfg r0` | `// R0 = IQCFG (qubit count from pragma)` (no QASM equivalent) |
| `iccfg r0` | `// @cqam.iccfg R0` (no QASM equivalent) |
| `itid r0` | `// @cqam.itid R0` (no QASM equivalent) |

## 5. Kernel Circuits

A kernel acts on a whole quantum register. The emitter writes the kernels
below as circuits of standard gates on registers of n qubits (n as in §3).
Each circuit equals the simulator's kernel up to a global phase: a test
applies both to the same states on 1 to 5 qubits. Qubit i of `q{r}` is the
VM's qubit i, qubit 0 being the most significant bit of a basis state.

| Kernel | Circuit |
|--------|---------|
| init (ID 0) | `reset`, then `h` on each qubit: the uniform superposition, whatever the input |
| entangle (ID 1) | `cx q[0], q[1];`; at least 2 qubits |
| fourier (ID 2) | for each qubit i: `h`, then `cp(pi / 2^(j-i))` controlled by each later qubit j; then swaps that reverse the order. On a range of qubits, see below |
| fourier_inv (ID 7) | the fourier circuit backwards, each phase negated |
| diffuse (ID 3) | `h` and `x` on each qubit, `ctrl(n-1) @ z` on all of them, `x` and `h` again |
| rotate (ID 5) | `p(angle * 2^(n-1-i))` on qubit i: `\|k> -> e^(i angle k) \|k>` |
| phase_shift (ID 6) | the same as rotate |

The angle of rotate and phase_shift comes from the instruction; the VM
refuses both with integer parameters (`qkernel`):

| Instruction | rotate | phase_shift |
|-------------|--------|-------------|
| `qkernelf k, qd, qs, f0, f1` | `F0` | `sqrt(F0 * F0)` |
| `qkernelz k, qd, qs, z0, z1` | `Z0_re` | `sqrt(Z0_re * Z0_re + Z0_im * Z0_im)` |

`qkernel qfft` and `qkernel qift` transform R[ctx1] qubits from qubit
R[ctx0] (to the last qubit when R[ctx1] is 0), known only at run time. The
circuit is the transform's gates on every range at once, each under the
condition that it belongs to the range the registers give, after a line that
ends the program on a range the VM refuses:

```qasm
if (R2 < 0 || R2 >= 2 || R3 < 0 || R3 > 2 - R2) { end; }
if (R2 <= 0 && (R3 == 0 || 0 < R2 + R3)) { h q1[0]; }
if (R2 <= 0 && (R3 == 0 || 1 < R2 + R3)) { cp(pi / 2.0) q1[1], q1[0]; }
if (R2 <= 1 && (R3 == 0 || 1 < R2 + R3)) { h q1[1]; }
if (R2 <= 0 && ((R3 == 0 && R2 + 2 == 2) || (R3 != 0 && R2 + R3 == 2))) { swap q1[0], q1[1]; }
```

A test checks, for every range of registers of 1 to 5 qubits, that the
gates whose condition holds are the simulator's transform on that range.
`qkernelf` and `qkernelz` transform the whole register, and are written as
the plain circuit.

grover_iter (ID 4), controlled_u (ID 8), diagonal_unitary (ID 9) and
permutation (ID 10) have no circuit: they take their targets, control
qubit or table at run time. Such a kernel is written as a comment,
`// no QASM circuit: <reason>`, and listed among the instructions the QASM
does not implement.

When `EmitConfig.expand_kernels` is true, a kernel's circuit is written
inline on `q{dst}`. It is by default (`EmitConfig::default()` and
`EmitConfig::standalone()`, and `cqam2qasm` without options), and not in a
fragment (`EmitConfig::fragment()`, `cqam2qasm --fragment`). Otherwise the kernel is called as a subroutine:
`entangle(q0);`, `rotate(q0, F1);` for a kernel with an angle, and
`fourier(q0, R2, R3);` for a Fourier transform, with its range (`0, 0`, the
whole register, for `qkernelf` and `qkernelz`).

## 6. Kernel Subroutines

When `expand_kernels` is false and the mode is Standalone, the emitter
defines each kernel the program calls that has a circuit:

```qasm
def entangle(qubit[2] q) {
    cx q[0], q[1];
}
def rotate(qubit[2] q, float[64] theta) {
    p(theta * 2.0) q[0];
    p(theta * 1.0) q[1];
}
```

`fourier` and `fourier_inv` take their range, `def fourier(qubit[2] q,
int[64] first, int[64] count)`, and their body is the guarded circuit of §5
on `first` and `count`. A kernel called on a register of another size (a
`qtensor` product, §3.1) is defined for that size too, with the size in its
name: `def entangle_4q(qubit[4] q)`.

Fragment mode defines nothing: the program the fragment is embedded in
defines the subroutines it calls.

## 7. What the QASM Does Not Implement

An instruction with no OpenQASM 3.0 equivalent is written as a comment, so
the output still reads in program order, but the QASM then does not do
what the program does: classical memory, jumps (but those of §4.9's
`if`s), calls and returns,
comparisons that set the PSW flags (`icmp`, `icmpi`), the machine
configuration (`iqcfg`, `iccfg`, `itid`), threads, hybrid reductions,
interrupts, host calls, `prob` and `sample` observations, quantum memory,
and the quantum instructions marked "no QASM equivalent" above. Labels and
`halt` are written as comments and change nothing. So are a kernel or a distribution without a circuit
(§5, §4.10), and a gate whose destination register differs from its source.

`emit_qasm()` returns these with the QASM: each `Unsupported` holds the
instruction's index and a reason that starts with its mnemonic, such as
`ildm: classical memory (CMEM) has no QASM equivalent`. `cqam2qasm` prints
them as warnings on stderr, one line per reason with its source lines;
with `--strict` they are errors and it writes nothing.
