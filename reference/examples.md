# CQAM Instruction Reference Examples

This document provides examples and explanations for each instruction type
in the CQAM architecture using the flat-prefix ISA syntax.

## Syntax

All instructions use space-delimited operands with comma separation:

```
mnemonic dst, src1, src2
```

Register prefixes indicate the register file:
- `r0`-`r15` -- integer registers
- `f0`-`f15` -- float registers
- `z0`-`z15` -- complex registers
- `q0`-`q7` -- quantum registers
- `h0`-`h7` -- hybrid registers

Comments use `#` or `//` and run to the end of the line; inside a string
(`.ascii "#1"`) both are text. Blank lines are ignored.

## Pragma Directives

Programs may include a qubit hint, usually at the top, using the `#!` pragma
syntax. This sets the default qubit count for `qprep` and related instructions
in that program, overriding the config file but not the `--qubits` CLI flag:

```
#! qubits 4
qprep q0, unif       # Prepares a 4-qubit uniform state
```

## Integer Instructions

| Instruction | Example | Description |
|-------------|---------|-------------|
| `ildi` | `ildi r0, 42` | Load immediate: `r0` = 42 |
| `ildm` | `ildm r1, 100` | Load from memory: `r1` = CMEM[100] |
| `istr` | `istr r0, 200` | Store to memory: CMEM[200] = `r0` |
| `ildx` | `ildx r1, r0` | Indirect load: `r1` = CMEM[r0] |
| `istrx` | `istrx r0, r1` | Indirect store: CMEM[r1] = `r0` |
| `iadd` | `iadd r2, r0, r1` | Integer add: `r2` = `r0` + `r1` |
| `isub` | `isub r3, r1, r0` | Integer subtract: `r3` = `r1 - r0` |
| `imul` | `imul r4, r0, r1` | Integer multiply: `r4` = `r0` * `r1` |
| `idiv` | `idiv r5, r4, r1` | Integer divide: `r5` = `r4` / `r1` |
| `imod` | `imod r6, r1, r0` | Integer modulo: `r6` = `r1` % `r0` |
| `iand` | `iand r2, r0, r1` | Bitwise AND: `r2` = `r0` & `r1` |
| `ior` | `ior r2, r0, r1` | Bitwise OR: `r2` = `r0` \| `r1` |
| `ixor` | `ixor r2, r0, r1` | Bitwise XOR: `r2` = `r0` ^ `r1` |
| `inot` | `inot r2, r0` | Bitwise NOT: `r2` = ~`r0` |
| `ishl` | `ishl r2, r0, 4` | Shift left: `r2` = `r0` << 4 |
| `ishr` | `ishr r2, r0, 4` | Shift right: `r2` = `r0` >> 4 |
| `ieq` | `ieq r3, r0, r1` | Equality: `r3` = (`r0` == `r1`) ? 1 : 0 |
| `ilt` | `ilt r3, r0, r1` | Less than: `r3` = (`r0` < `r1`) ? 1 : 0 |
| `igt` | `igt r3, r0, r1` | Greater than: `r3` = (`r0` > `r1`) ? 1 : 0 |
| `iinc` | `iinc r0` | Increment: `r0` = `r0` + 1 |
| `iinc` | `iinc r1, r0` | Increment into dst: `r1` = `r0` + 1 |
| `idec` | `idec r0` | Decrement: `r0` = `r0 - 1` |
| `idec` | `idec r1, r0` | Decrement into dst: `r1` = `r0 - 1` |
| `imov` | `imov r1, r0` | Register copy: `r1` = `r0`; ZF/NF updated |

## Float Instructions

| Instruction | Example | Description |
|-------------|---------|-------------|
| `fldi` | `fldi f0, 7` | Load immediate: `f0` = 7.0 |
| `fldm` | `fldm f1, 100` | Load from memory: `f1` = f64::from_bits(CMEM[100]) |
| `fstr` | `fstr f0, 200` | Store to memory: CMEM[200] = `f0`.to_bits() |
| `fldx` | `fldx f1, r0` | Indirect load: `f1` = f64::from_bits(CMEM[r0]) |
| `fstrx` | `fstrx f0, r1` | Indirect store: CMEM[r1] = `f0`.to_bits() |
| `fadd` | `fadd f2, f0, f1` | Float add: `f2` = `f0` + `f1` |
| `fsub` | `fsub f3, f1, f0` | Float subtract: `f3` = `f1 - f0` |
| `fmul` | `fmul f4, f0, f1` | Float multiply: `f4` = `f0` * `f1` |
| `fdiv` | `fdiv f5, f1, f0` | Float divide: `f5` = `f1` / `f0` |
| `feq` | `feq r3, f0, f1` | Float equality (result in R): `r3` = (`f0` == `f1`) ? 1 : 0 |
| `flt` | `flt r3, f0, f1` | Float less than (result in R): `r3` = (`f0` < `f1`) ? 1 : 0 |
| `fgt` | `fgt r3, f0, f1` | Float greater than (result in R): `r3` = (`f0` > `f1`) ? 1 : 0 |
| `fsin` | `fsin f1, f0` | Sine: `f1` = sin(`f0`) |
| `fcos` | `fcos f1, f0` | Cosine: `f1` = cos(`f0`) |
| `fatan2` | `fatan2 f2, f0, f1` | Arctangent: `f2` = atan2(`f0`, `f1`) (`f0`=y, `f1`=x) |
| `fsqrt` | `fsqrt f1, f0` | Square root: `f1` = sqrt(`f0`); traps if `f0` < 0 |
| `fmov` | `fmov f1, f0` | Register copy: `f1` = `f0`; no PSW update |

### Transcendental function example

    # Compute rotation angle for Ry(pi/3)
    fldi f0, 1               # numerator = 1
    fldi f1, 3               # denominator = 3
    fdiv f2, f0, f1          # f2 = 1/3
    fsin f3, f2              # f3 = sin(1/3) [just an example; typically use fldm for pi]
    fcos f4, f2              # f4 = cos(1/3)
    qrot q1, q0, r0, 1, f2  # Ry(1/3) on qubit r0

## Complex Instructions

| Instruction | Example | Description |
|-------------|---------|-------------|
| `zldi` | `zldi z0, 3, -2` | Load complex immediate: `z0` = (3.0, -2.0) |
| `zldm` | `zldm z0, 100` | Load complex from CMEM[100..101] |
| `zstr` | `zstr z0, 200` | Store complex to CMEM[200..201] |
| `zldx` | `zldx z0, r0` | Indirect complex load from CMEM[r0]..+1 |
| `zstrx` | `zstrx z0, r1` | Indirect complex store to CMEM[r1]..+1 |
| `zadd` | `zadd z2, z0, z1` | Complex add |
| `zsub` | `zsub z3, z1, z0` | Complex subtract |
| `zmul` | `zmul z4, z0, z1` | Complex multiply: (a+bi)(c+di) |
| `zdiv` | `zdiv z5, z1, z0` | Complex divide |
| `zmov` | `zmov z1, z0` | Register copy: `z1` = `z0`; no PSW update |

## Type Conversion Instructions

| Instruction | Example | Description |
|-------------|---------|-------------|
| `cvtif` | `cvtif f0, r0` | Integer to float: `f0` = `r0` as f64 |
| `cvtfi` | `cvtfi r0, f0` | Float to integer (truncation): `r0` = `f0` as i64 |
| `cvtfz` | `cvtfz z0, f0` | Float to complex: `z0` = (`f0`, 0.0) |
| `cvtzf` | `cvtzf f0, z0` | Complex to float (real part): `f0` = `z0`.real |

## Control Flow Instructions

| Instruction | Example | Description |
|-------------|---------|-------------|
| label | `my_label:` or `label: my_label` | Define a jump target (`my_label: instr` also works) |
| `jmp` | `jmp my_label` | Unconditional jump |
| `jif` | `jif r0, my_label` | Conditional jump if `r0` != 0 |
| `jmpf` | `jmpf zf, my_label` | Jump if PSW flag is set |
| `jmpfn` | `jmpfn zf, my_label` | Jump if PSW flag is NOT set |
| `icmp` | `icmp r0, r1` | Compare `r0` and `r1`; set ZF/NF/OF; no dst |
| `icmpi` | `icmpi r0, 42` | Compare `r0` with 42; set ZF/NF/OF; no dst |
| `jgt` | `jgt greater` | Jump if signed greater than (ZF=0 AND NF==OF) |
| `jle` | `jle le_or_eq` | Jump if signed less or equal (ZF=1 OR NF!=OF) |
| `call` | `call subroutine` | Call subroutine (push PC+1, jump) |
| `ret` | `ret` | Return from subroutine (pop PC) |
| `halt` | `halt` | Terminate execution |

### `icmp` / `jgt` / `jle` example

    # Find minimum of r0 and r1; result in r2
    imov r2, r0               # assume r0 is smaller
    icmp r0, r1               # compare r0 and r1
    jle r0_is_smaller         # branch if r0 <= r1 (assumption holds)
    imov r2, r1               # r1 is actually smaller; overwrite r2
    label: r0_is_smaller
    # r2 now holds min(r0, r1)

### `icmpi` loop guard example

    # Sum integers 0..N-1 into r1
    ildi r0, 0                # counter = 0
    ildi r1, 0                # accumulator = 0
    ildi r2, 16               # limit = 16
    label: sum_loop
      iadd r1, r1, r0         # accumulator += counter
      iinc r0                 # counter++
      icmpi r0, 16            # compare counter with 16
      jlt sum_loop            # continue while counter < 16 (jlt = jmpf nf)
    halt

### `jmpfn` example

    # Branch if quantum register is NOT active
    jmpfn qf, no_quantum       # taken if QF is clear
    # ... quantum code ...
    label: no_quantum
    # ... classical fallback ...

### Quantum intent aliases

    qkernel grov, q0, q0, r0, r1   # one Grover iteration
    jsup superpos_active            # always taken: grov sets SF
    jent entangled                  # not taken: grov does not set EF
    jinf interference_present       # always taken: grov sets IF

    qkernel entg, q1, q0, r0, r1   # entangle
    jent yes_entangled              # taken
    jinf no_interference            # NOT taken: entg does not set IF

## System / Interrupt Instructions

| Instruction | Example | Description |
|-------------|---------|-------------|
| `nop` | `nop` | No operation |
| `setiv` | `setiv 0, arith_handler` | Register handler for trap 0 (arithmetic) at label |
| `reti` | `reti` | Return from interrupt, clear maskable traps |

### Interrupt handler example

    # Register arithmetic fault handler before any arithmetic
    setiv 0, on_arith_fault  # trap_id 0 = arithmetic

    ildi r0, 10
    ildi r1, 0
    idiv r2, r0, r1          # division by zero -> fires trap 0 -> jumps to handler

    jmp done

    label: on_arith_fault
    # Handle arithmetic fault here
    ildi r2, -1              # store sentinel
    reti                     # return from handler, execution resumes after idiv

    label: done
    halt

## Quantum State Preparation

| Instruction | Example | Description |
|-------------|---------|-------------|
| `qprep` | `qprep q0, zero` | Prepare `q0` with distribution (`zero`=0, `unif`=1, `bell`=2, `ghzs`=3) |
| `qprepr` | `qprepr q0, r0` | Prepare with dist ID from `r0` at runtime |
| `qprepn` | `qprepn q0, unif, r1` | Prepare uniform state with `r1` qubits |
| `qencode` | `qencode q0, f0, 4, 1` | Encode `f0..f3` (4 float regs) as quantum amplitudes |
| `qmixed` | `qmixed q0, r5, r6` | Build mixed state from CMEM[r5], `r6` entries |

### `qprepn` example

    ildi r1, 4               # num_qubits = 4
    qprepn q0, unif, r1      # q0 = uniform 4-qubit state (16-dimensional)

### `qmixed` example

    # Prepare a 50/50 mixture of |0> and |+> (2-qubit, 1-qubit illustrative)
    # See reference/opcodes.md section 12 for CMEM layout details
    qmixed q0, r5, r6        # q0 = sum_i w_i |psi_i><psi_i|

## Quantum Kernel Operations

`qkernel` uses mnemonic-first operand order: `qkernel mnem, q_dst, q_src, r_ctx0, r_ctx1`.

A quantum state cannot be copied. When `q_dst` is `q_src` the register is updated in
place; when it differs, the state moves: `q_dst` receives the result and `q_src` is left
empty. Every instruction with `dst, src` operands (kernels, masked gates, `qcnot`, `qcz`,
`qswap`, `qrot`, `qcustom`, `qreset`, `qptrace`) follows this rule.

| Instruction | Example | Description |
|-------------|---------|-------------|
| `qkernel` | `qkernel qfft, q1, q0, r0, r1` | `q1` = QFT of `r1` qubits of `q0` from qubit `r0` (`r0 = r1 = 0`: all of them); `q0` is consumed |
| `qkernelf` | `qkernelf drot, q1, q0, f0, f1` | Apply diagonal rotation with float params `f0`, `f1` |
| `qkernelz` | `qkernelz phsh, q1, q0, z0, z1` | Apply phase-shift with complex params `z0`, `z1` |

Four-letter kernel mnemonics: `unit` (init), `entg` (entangle), `qfft` (fourier),
`diff` (diffuse), `grov` (grover_iter), `drot` (rotate), `phsh` (phase_shift),
`qift` (fourier_inv), `ctlu` (controlled_u), `diag` (diagonal_unitary), `perm` (permutation).

### `ctlu` example (controlled_u, kernel 8)

    # Controlled rotation: control qubit 0, sub-kernel=drot (drot)
    # Parameter block at CMEM[200..204]:
    #   [200]=5 (sub_kernel_id for drot), [201]=0 (power k; applies C-U^{2^k}),
    #   [202]=theta_re bits,              [203]=theta_im bits,
    #   [204]=target qubits (0 = all other qubits)
    ildi r8, 0               # control qubit index
    ildi r9, 200             # CMEM base of parameter block
    qkernel ctlu, q1, q0, r8, r9

### `diag` example (diagonal_unitary, kernel 9)

    # Apply diagonal phases from .c64 data declared in .data section
    # diag: .c64 1.0J0.0, -1.0J0.0, 1.0J0.0, 1.0J0.0
    ildi r0, @diag           # CMEM base of diagonal entries
    ildi r1, @diag.len       # number of complex entries (= dimension)
    qkernel diag, q1, q0, r0, r1

### `perm` example (permutation, kernel 10)

    # Apply cyclic permutation sigma = [1, 2, 3, 0] from CMEM[100..103]
    ildi r0, 100             # CMEM base of permutation table
    ildi r1, 0               # unused (dimension inferred from register size)
    qkernel perm, q1, q0, r0, r1

### `diag` and `perm` on a range of qubits

A sixth operand names the first qubit of the range the table acts on; `R[ctx1]` is
then the table's size, 2^k for its k qubits, the first the most significant. The other
qubits are untouched, and the table stays small whatever the register's size:

    #! qubits 12
    # cz: .c64 1.0J0.0, 1.0J0.0, 1.0J0.0, -1.0J0.0
    ildi r0, @cz             # CMEM base of the diagonal
    ildi r1, @cz.len         # 4 entries: 2 qubits
    ildi r2, 5               # on qubits 5 and 6: a CZ between them
    qkernel diag, q0, q0, r0, r1, r2
    # swap: .i64 0, 2, 1, 3
    ildi r0, @swap
    ildi r1, 4
    ildi r2, 10              # swap qubits 10 and 11
    qkernel perm, q0, q0, r0, r1, r2

### `qfft` on a range of qubits

`qfft` and `qift` transform `R[ctx1]` qubits from qubit `R[ctx0]`, the first the most
significant; a count of 0 reaches the last qubit, so `r0 = r1 = 0` transforms the whole
register. Phase estimation applies the inverse QFT to its counting qubits alone:

    #! qubits 4
    ildi r0, 0               # first qubit
    ildi r1, 3               # three counting qubits; qubit 3 holds the eigenstate
    qkernel qift, q0, q0, r0, r1

## Qubit-Level Gate Operations

| Instruction | Example | Description |
|-------------|---------|-------------|
| `qcnot` | `qcnot q1, q0, r0, r1` | CNOT: ctrl=`r0`, tgt=`r1`, applied within `q0` |
| `qcz` | `qcz q1, q0, r0, r1` | Controlled-Z: ctrl=`r0`, tgt=`r1` |
| `qswap` | `qswap q1, q0, r0, r1` | SWAP qubits `r0` and `r1` within `q0` |
| `qrot` | `qrot q1, q0, r0, 1, f0` | Ry rotation (axis=1) by `f0` radians on qubit `r0` |
| `qhadm` | `qhadm q1, q0, r2` | Hadamard on qubits selected by bitmask `r2` |
| `qflip` | `qflip q1, q0, r2` | Pauli-X on qubits selected by bitmask `r2` |
| `qphase` | `qphase q1, q0, r2` | Pauli-Z on qubits selected by bitmask `r2` |
| `qcustom` | `qcustom q1, q0, r3, r4` | Custom unitary U from CMEM[r3], dim=`r4` |

### `qcnot` example

    qprep q0, zero           # |00> state (2 qubits)
    ildi r0, 0               # ctrl = qubit 0
    ildi r1, 1               # tgt  = qubit 1
    ildi r2, 1               # mask = qubit 0
    qhadm q0, q0, r2         # Hadamard on qubit 0 -> (|00>+|10>)/sqrt(2)
    qcnot q0, q0, r0, r1     # CNOT -> Bell state (|00>+|11>)/sqrt(2)

### `qrot` example (Rx rotation)

    qprep q0, zero           # |0> state (1 qubit)
    ildi r0, 0               # target qubit = 0
    fldi f0, 1               # angle = 1.0 radian
    qrot q1, q0, r0, 0, f0  # Rx(1.0) on qubit 0

### `qswap` example

    ildi r0, 0               # qubit a = 0
    ildi r1, 1               # qubit b = 1
    qswap q1, q0, r0, r1    # swap qubits 0 and 1 in q0

## Measurement Instructions

All observation in CQAM is destructive or partial. Non-destructive observation
has no physical basis and is not supported by the ISA. Use `qobserve` for full
destructive measurement or `qmeas` for partial single-qubit measurement.

| Instruction | Example | Description |
|-------------|---------|-------------|
| `qobserve` | `qobserve h0, q1, 0, r0, r0` | Measure `q1` into `h0` (destructive, mode=`dist`); `q1` consumed |
| `qmeas` | `qmeas r3, q0, r0` | Measure qubit `r0` of `q0`; outcome (0 or 1) -> `r3`; `q0` updated (not consumed) |

### `qmeas` example

    qprep q0, unif           # uniform 2-qubit superposition
    ildi r0, 0               # measure qubit 0
    qmeas r1, q0, r0         # r1 = 0 or 1; q0 = post-measurement state
    ildi r0, 1               # now measure qubit 1
    qmeas r2, q0, r0         # r2 = 0 or 1

## Observation Mode Examples

`qobserve` supports three modes for extracting classical information from a
quantum register: `dist` (0), `prob` (1) and `sample` (3). All modes are
destructive: Q[src] is consumed. Mode 2 is reserved.

### Mode 0 (`dist`): Full distribution (default)

    qprep q0, unif           # Uniform 2-qubit superposition
    qobserve h0, q0          # h0 = Dist([(0,0.25),(1,0.25),(2,0.25),(3,0.25)]); q0 consumed

`qobserve h0, q0, dist` is the same. ctx0 and ctx1 are ignored in `dist` mode.

### Mode 1 (`prob`): Single basis-state probability

    qprep q0, bell           # Bell state (fresh copy needed per query, since qobserve is destructive)
    ildi r0, 0               # Query basis state |0>
    qobserve h0, q0, prob, r0    # h0 = Float(0.5); q0 consumed

ctx0 selects the basis state index; ctx1 is ignored. Each `prob` query
consumes the register; prepare a fresh state for each distinct query.

### Mode 3 (`sample`): One measurement outcome

    qprep q0, bell           # Bell state
    qobserve h0, q0, sample  # h0 = Int(0) or Int(3), drawn from the Born distribution

The outcome is the measured basis-state index, as one real measurement gives.
ZF is set when it is 0. ctx0 and ctx1 are ignored.

## Quantum Memory Instructions

`qstore` and `qload` implement quantum teleportation. Each operation consumes one
Bell pair from the VM's Bell pair budget (default 256). The source is destroyed
in each case: the state exists in exactly one location at all times, consistent
with the no-cloning theorem. A `qstore` followed by a `qload` is a move round-trip,
not a copy. When a noise model is active, each operation applies a depolarizing
channel proportional to `(1 - bell_pair_fidelity)` on the transferred state.

| Instruction | Example | Description |
|-------------|---------|-------------|
| `qstore` | `qstore q0, 10` | Teleport `q0` into QMEM[10]; `q0` is consumed; costs one Bell pair |
| `qload` | `qload q0, 10` | Teleport QMEM[10] into `q0`; QMEM[10] is emptied; costs one Bell pair |
| `qxch` | `qxch q0, q1` | Swap Q-file handles between `q0` and `q1`; zero-cost, no gates emitted |

### `qstore` / `qload` move example

    qprep q0, unif           # prepare 2-qubit uniform superposition in q0
    qkernel qfft, q1, q0, r0, r1  # QFT (r0 = r1 = 0: every qubit); result in q1
    qstore q1, 5             # teleport q1 to QMEM[5]; q1 is now None
    # ... intervening classical computation ...
    qload q2, 5              # teleport QMEM[5] back into q2; QMEM[5] is now empty
    qobserve h0, q2, 0, r0, r0   # measure q2; q2 consumed

One Bell pair is spent on `qstore` and one on `qload` (two total for the round trip).

### `qxch` example

`qxch` swaps the register handles held in two Q-file slots. No gate is emitted,
no quantum state is modified, and no Bell pair is consumed. It is a pure
bookkeeping operation on the register file.

    qprep q0, unif           # q0 = uniform superposition
    qprep q1, zero           # q1 = |0...0>
    qkernel qfft, q2, q0, r0, r1   # q2 = QFT result; q0 is consumed

    # A downstream routine expects its input in q1, but the result is in q2.
    # Rename the slots at zero cost:
    qxch q1, q2              # q1 now holds the QFT result; q2 holds |0>

    qobserve h0, q1, 0, r0, r0    # measure (the formerly q2) QFT result

Self-swap is a no-op and generates an assembler warning:

    qxch q3, q3              # warning: self-swap has no effect; encoded as nop

Note: `qxch` moves register handles, not qubit indices. To physically reorder
qubits within a register, use `qswap` instead.

## Masked Gate Operations

Masked gates apply single-qubit gates to qubits selected by a classical bitmask:

    qprep q0, zero           # |00> state
    ildi r0, 1               # mask = 0b01 (qubit 0 only)
    qhadm q0, q0, r0         # Hadamard on qubit 0 only -> (|00>+|10>)/sqrt(2)
    qphase q0, q0, r0        # Z on qubit 0 -> (|00>-|10>)/sqrt(2)

    qprep q1, zero           # |00> state
    ildi r1, 3               # mask = 0b11 (both qubits)
    qflip q2, q1, r1         # X on both qubits: q2 = |11>; the state moved, q1 is empty

## Tensor Product and Partial Trace

### `qtensor` example

    #! qubits 1
    qprep q0, zero           # 1-qubit state |0>
    qprep q1, zero           # 1-qubit state |0>
    ildi r0, 1               # mask = qubit 0
    qhadm q2, q0, r0         # q2 = |+>
    qtensor q3, q2, q1       # q3 = |+> tensor |0> = (|00>+|10>)/sqrt(2); q2, q1 consumed

### `qptrace` example

    qprep q0, bell           # Bell state (2 qubits)
    ildi r0, 1               # num_qubits_a = 1 (keep subsystem A)
    qptrace q1, q0, r0      # q1 = Tr_B(Bell state) = I/2 (maximally mixed 1-qubit state)
    # q0 is consumed; q1 is always Mixed (DensityMatrix)

### `qreset` example

    qprep q0, unif           # Uniform 2-qubit superposition
    ildi r0, 1               # target qubit = 1
    qreset q1, q0, r0       # q1 = state with qubit 1 guaranteed |0>

## Classical-to-Quantum Amplitude Encoding

`qencode` reads consecutive registers from a selected file and constructs a
normalized quantum state:

    # Encode 4 float registers as a 2-qubit state
    fldi f0, 1               # amplitude for |00>
    fldi f1, 0               # amplitude for |01>
    fldi f2, 0               # amplitude for |10>
    fldi f3, 1               # amplitude for |11>
    qencode q0, f0, 4, 1    # q0 = normalized |psi> from f0..f3, file_sel=1 (F-file)
    # q0 is now (|00> + |11>) / sqrt(2)

    # Encode from complex registers for phase control
    zldi z0, 1, 0            # (1.0, 0.0)
    zldi z1, 0, 1            # (0.0, 1.0) = i
    qencode q1, z0, 2, 2    # q1 = normalized from z0..z1, file_sel=2 (Z-file)
    # q1 encodes a state with a relative phase of pi/2

## Register-Parameterized Preparation

`qprepr` reads the distribution ID from an integer register at runtime:

    ildi r0, 2               # dist_id = bell (value 2)
    qprepr q0, r0            # Equivalent to qprep q0, bell

This enables data-driven state preparation in loops:

    ildi r5, 0               # loop counter
    ildi r6, 4               # limit (4 distributions)
    ildi r3, 1               # increment
    label: prep_loop
    qprepr q0, r5            # Prepare with dist_id = r5
    qobserve h0, q0, 0, r0, r0  # Measure and consume q0
    iadd r5, r5, r3          # r5 += 1
    ilt r7, r5, r6           # r7 = (r5 < 4)
    jif r7, prep_loop        # re-prepare fresh state each iteration

## Hybrid Instructions

| Instruction | Example | Description |
|-------------|---------|-------------|
| `hfork` | `hfork` | Fork hybrid execution (set fork flags) |
| `hmerge` | `hmerge` | Merge hybrid branches (set merge flags) |
| `jmpf` | `jmpf ef, label` | Conditional jump if PSW flag EF is set |
| `jmpfn` | `jmpfn qf, label` | Conditional jump if PSW flag QF is NOT set |
| `hreduce` | `hreduce modev, h0, r2` | Reduce `h0` using `modev` (mode), store result in `r2` |

`hreduce` uses mnemonic-first operand order: `hreduce mnem, h_src, r/f/z_dst`.
Five-letter reduction mnemonics: `round`, `floor`, `ceili`, `trunc`, `absol`, `negat`,
`magni`, `phase`, `realp`, `imagp`, `meant`, `modev`, `argmx`, `varnc`, `conjz`, `negtz`, `expct`.

### Expectation value example (`expct`)

The `expct` function computes sum_k eigenvalue_k * p_k, reading the eigenvalue
of outcome k (f64 bits) from CMEM[R[dst] + k], where R[dst] is the R register
numbered like the F destination. Usage: `hreduce expct, h_src, f_dst`:

    ildi r1, 300             # eigenvalues of outcomes 0, 1, ... at CMEM[300..]
    hreduce expct, h0, f1    # f1 = sum_k CMEM[300 + k] * p_k

## Data Section

The `.data` section allows declaring initialized CMEM contents at assembly time.
Labels in `.data` are referenced via `@label` (base address), `@label.len`
(logical entry count) and `@label.strlen` (a string's length without the NUL).
`.equ name, value` defines a constant, referenced as `@name`. A data directive
can use constants and the labels defined above it.

    .data
        .org 200
    diag:
        .c64 1.0j0.0, -1.0j0.0,
             1.0j0.0,  1.0j0.0

        .org 1000
    msg:
        .ascii "Result = %d\n"

    .code
        ildi r0, @diag         # r0 = 200 (base address)
        ildi r1, @diag.len     # r1 = 4 (complex entry count)
        qkernel diag, q1, q0, r0, r1

### .c64 complex literal format

    .c64 1.0j0.0               # 1 + 0i
    .c64 -1.5j2.5              # -1.5 + 2.5i
    .c64 1.5e-3j-2.0e1         # scientific notation
    .c64 0j1.0                 # pure imaginary

A trailing comma continues on the next line:

    .c64 1.0j0.0,  1.0j0.0,
         1.0j0.0, -1.0j0.0

Each entry occupies two consecutive CMEM cells: real part at `base + 2k`,
imaginary part at `base + 2k + 1`, both stored as `f64::to_bits() as i64`.

---
For more details, see `cqam-core/src/instruction.rs` and `reference/opcodes.md`.
