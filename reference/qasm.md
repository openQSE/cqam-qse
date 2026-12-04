# CQAM QASM Generation Semantics

## 1. Overview

The `cqam-codegen` crate translates CQAM instruction sequences into OpenQASM 3.0
output. The emission follows a three-phase pipeline:

1. **SCAN** -- Walk all instructions, collect used register indices and metadata.
2. **DECLARE** -- Emit one type declaration per used register (standalone mode only).
3. **EMIT** -- Translate each instruction to QASM body lines.

The entry point is `emit_qasm_program()` in `cqam-codegen/src/qasm.rs`.

## 2. Emit Modes

| Mode | Description |
|------|-------------|
| Standalone | Full program: OPENQASM header, includes, declarations, gate subroutines (§4.12), kernel subroutine definitions (§6), body, footer. |
| Fragment | Body only: no header, no includes, no declarations. Suitable for embedding in a larger QASM program. |

## 3. Register Declaration Mapping

In standalone mode, the emitter declares only registers that appear in the program:

| CQAM Register | QASM Declaration |
|---------------|-----------------|
| R{n} | `int[64] R{n};` |
| F{n} | `float[64] F{n};` |
| Z{n} | `float[64] Z{n}_re;` and `float[64] Z{n}_im;` |
| Q{n} | `qubit[16] q{n};` |
| H{n} | `bit[16] H{n};` |
| CMEM (if used) | `array[int[64], 65536] CMEM;` |

Complex registers are lowered to paired floats (real and imaginary parts).
A program with `zmul` or `zdiv` also declares their temporaries once:
`float[64] _tmp_re;`, `float[64] _tmp_im;` and `float[64] _denom;`.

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

### 4.2 Integer Bitwise

| CQAM | QASM |
|------|------|
| `iand r2, r0, r1` | `R2 = R0 & R1;` |
| `ior r2, r0, r1` | `R2 = R0 \| R1;` |
| `ixor r2, r0, r1` | `R2 = R0 ^ R1;` |
| `inot r2, r0` | `R2 = ~R0;` |
| `ishl r2, r0, 4` | `R2 = R0 << 4;` |
| `ishr r2, r0, 4` | `R2 = R0 >> 4;` |

### 4.3 Integer Memory

| CQAM | QASM |
|------|------|
| `ildi r0, 42` | `R0 = 42;` |
| `ildm r0, 100` | `R0 = CMEM[100];` |
| `istr r0, 100` | `CMEM[100] = R0;` |
| `ildx r1, r0` | `R1 = CMEM[R0];` |
| `istrx r0, r1` | `CMEM[R1] = R0;` |

### 4.4 Integer Comparison

| CQAM | QASM |
|------|------|
| `ieq r3, r0, r1` | `R3 = (R0 == R1) ? 1 : 0;` |
| `ilt r3, r0, r1` | `R3 = (R0 < R1) ? 1 : 0;` |
| `igt r3, r0, r1` | `R3 = (R0 > R1) ? 1 : 0;` |

### 4.5 Float Arithmetic

Same pattern as integer, using F-prefixed registers. Float comparison results
are written to integer registers (since the result is boolean 0 or 1).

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
| `jmp target` | `goto target;` |
| `jif r0, target` | `if (R0 != 0) goto target;` |
| `call target` | `// CALL target [no QASM equivalent]` |
| `ret` | `// RET [no QASM equivalent]` |
| `halt` | `// HALT` |
| `label: name` | `name:` |

### 4.10 Quantum State Preparation

| CQAM | QASM |
|------|------|
| `qprep q0, zero` | distribution comment, then `reset q0;` |
| `qprep q0, uniform` | distribution comment, `reset q0;`, then `h` on each qubit |
| `qprep q0, bell` | distribution comment, `reset q0;`, `h q0[0];`, `cx q0[0], q0[1];` (2-qubit registers only: the VM's bell register has 2 qubits) |
| `qprep q0, ghz` | distribution comment, `reset q0;`, `h q0[0];`, then `cx q0[0], q0[i];` for each other qubit (at least 2 qubits) |
| `qprepr q0, r0` | `// @cqam.qprepr q0 = prep(R[0]);` (distribution chosen at run time: no QASM equivalent) |
| `qprepn q0, 0, r1` | `// @cqam.qprepn ...` (register size chosen at run time: no QASM equivalent) |
| `qencode q0, f0, 4, 1` | `// @cqam.qencode: q0 = encode(F0..F3, file=F)` (no QASM equivalent) |
| `qmixed q0, r5, r6` | `// @cqam.qmixed: q0 = mixed_state(CMEM[R5], count=R6)` (no QASM equivalent) |

### 4.11 Quantum Kernel Operations

| CQAM | QASM |
|------|------|
| `qkernel qfft, q1, q0, r0, r1` | Kernel header comment, then the kernel's circuit or a subroutine call (§5) |
| `qkernelf drot, q1, q0, f0, f1` | Same as `qkernel` but params from F-file |
| `qkernelz phsh, q1, q0, z0, z1` | Same as `qkernel` but params from Z-file |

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
| `qcustom q1, q0, r3, r4` | `// @cqam.qcustom: apply U from CMEM[R3] (dim=R4) to q0` (no QASM equivalent) |

The qubits of these gates are R-register values, known at run time.
OpenQASM 3 only requires implementations to index a quantum register with
a constant (an index of non-`const` type may be refused), so each gate is a
call of a subroutine that compares the registers with every constant
index. A standalone program defines the subroutines it calls, for its
register size, before the body:

```qasm
def cx_at(qubit[2] q, int[64] a, int[64] b) {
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
definitions). An index the VM refuses, out of range or the same qubit twice,
matches no case: the QASM does nothing where the VM stops with an error. A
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

### 4.14 Mixed-State / Structural Operations

| CQAM | QASM |
|------|------|
| `qtensor q2, q0, q1` | `// @cqam.qtensor: q2 = q0 tensor q1` (no QASM equivalent) |
| `qptrace q1, q0, r0` | `// @cqam.qptrace: q1 = partial_trace_b(q0, num_qubits_a=R0)` |
| `qreset q1, q0, r0` | `reset q0[R0]; // @cqam.qreset: qubit `r0` -> |0>` |
| `qload q0, 10` | `// @cqam.qload: q0 = teleport(QMEM[10]); QMEM[10] consumed` (no QASM equivalent) |
| `qstore q0, 10` | `// @cqam.qstore: QMEM[10] = teleport(q0); q0 consumed` (no QASM equivalent) |

### 4.15 Hybrid Operations

All hybrid operations emit CQAM-specific annotation comments:

| CQAM | QASM |
|------|------|
| `hfork` | `// @cqam.hfork: begin parallel execution region` |
| `hmerge` | `// @cqam.hmerge: end parallel execution region, merge results` |
| `jmpf ef, target` | `// @cqam.jmpf: if PSW.EF goto target` |
| `hreduce modev, h0, r2` | `// @cqam.hreduce: R2 = mode(H0)` |

### 4.16 Interrupt Operations

| CQAM | QASM |
|------|------|
| `setiv 0, handler` | `// @cqam.setiv: trap[0] -> handler` (no QASM equivalent) |
| `reti` | `// @cqam.reti: return from interrupt handler` (no QASM equivalent) |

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
| fourier (ID 2) | for each qubit i: `h`, then `cp(pi / 2^(j-i))` controlled by each later qubit j; then swaps that reverse the order |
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

grover_iter (ID 4), controlled_u (ID 8), diagonal_unitary (ID 9) and
permutation (ID 10) have no circuit: they take their targets, control
qubit or table at run time. Such a kernel is written as a comment,
`// no QASM circuit: <reason>`, and listed among the instructions the QASM
does not implement.

When `EmitConfig.expand_kernels` is true, a kernel's circuit is written
inline on `q{dst}`. It is by default (`EmitConfig::default()` and
`EmitConfig::standalone()`, and `cqam2qasm` without options), and not in a
fragment (`EmitConfig::fragment()`, `cqam2qasm --fragment`). Otherwise the kernel is called as a subroutine:
`fourier(q0);`, or `rotate(q0, F1);` for a kernel with an angle.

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

Fragment mode defines nothing: the program the fragment is embedded in
defines the subroutines it calls.
