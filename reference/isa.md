# CQAM ISA Reference Card

This document is the authoritative quick-reference for the CQAM instruction
set architecture. It is derived directly from `cqam-core/src/instruction.rs`
and `cqam-core/src/opcode/`. For the bit-level encoding of every format see
`reference/opcodes.md`.

It describes **ISA version 0.2**, the instruction set of CQAM since 0.2.0. A later
change to an instruction, its operands or encoding, an `ecall` procedure or
the assembler's language comes in a new minor release, and `CHANGELOG.md`
lists it under *ISA*.

---

## 1. Instruction Set Summary

Every instruction encodes into a fixed-width 32-bit word. The top 8 bits are
the opcode; the remaining 24 bits carry operands according to one of the
encoding formats listed in section 3.

All register operands are numeric indices. The register file prefix (R, F, Z,
Q, H) is determined by the instruction mnemonic, not by the operand encoding.
In text-format source, register names include the prefix (e.g. `r0`, `f3`,
`q1`).

Mnemonics, register names, `label:`, directives and keyword operands are
case-insensitive (`iadd r0, r1, r2` is `IADD R0, R1, R2`). This card writes
them in lowercase. Label and data-label names are case-sensitive.

A label name is a letter or `_`, then letters, digits or `_`. A jump, call
or `setiv` target is one label name, or `@` and a word address (`jmp @12`,
as the disassembler writes a target with no label); `jmp foo bar` is an
error.

### 1.1 No-operation and pseudo-instructions

| Mnemonic | Operands | Description | Encoding |
|----------|----------|-------------|----------|
| `nop` | — | No operation. No side effects. | N |
| name`:` / `label:` name | name | Label definition (text source only). Sets a jump target; occupies one word in unstripped binary. `name: instr` puts a label before an instruction on one line. | L |

### 1.2 Integer arithmetic (R-file: 16 x i64)

| Mnemonic | Operands | Operation | Encoding |
|----------|----------|-----------|----------|
| `iadd` | dst, lhs, rhs | R[dst] = R[lhs] + R[rhs] (wrapping) | RRR |
| `isub` | dst, lhs, rhs | R[dst] = R[lhs] - R[rhs] (wrapping) | RRR |
| `imul` | dst, lhs, rhs | R[dst] = R[lhs] * R[rhs] (wrapping) | RRR |
| `idiv` | dst, lhs, rhs | R[dst] = R[lhs] / R[rhs]; traps if rhs == 0 or on overflow (-2^63 / -1), setting R[dst] = 0 | RRR |
| `imod` | dst, lhs, rhs | R[dst] = R[lhs] % R[rhs]; traps if rhs == 0 or for -2^63 % -1 (the quotient overflows), setting R[dst] = 0 | RRR |
| `iinc` | dst [, src] | R[dst] = R[src] + 1 (src defaults to dst) | RR |
| `idec` | dst [, src] | R[dst] = R[src] - 1 (src defaults to dst) | RR |
| `imov` | dst, src | R[dst] = R[src]; ZF/NF updated, OF cleared | RR |

### 1.3 Integer bitwise (R-file)

| Mnemonic | Operands | Operation | Encoding |
|----------|----------|-----------|----------|
| `iand` | dst, lhs, rhs | R[dst] = R[lhs] & R[rhs] | RRR |
| `ior` | dst, lhs, rhs | R[dst] = R[lhs] \| R[rhs] | RRR |
| `ixor` | dst, lhs, rhs | R[dst] = R[lhs] ^ R[rhs] | RRR |
| `inot` | dst, src | R[dst] = !R[src] (bitwise NOT) | RR |
| `ishl` | dst, src, amt | R[dst] = R[src] << amt; amt in 0..63 | RRS |
| `ishr` | dst, src, amt | R[dst] = R[src] >> amt (arithmetic); amt in 0..63 | RRS |

### 1.4 Integer memory and comparison (R-file)

| Mnemonic | Operands | Operation | Encoding |
|----------|----------|-----------|----------|
| `ildi` | dst, imm16 | R[dst] = sign_extend(imm16) | RI |
| `ildm` | dst, addr20 | R[dst] = CMEM[addr20] | RA |
| `istr` | src, addr20 | CMEM[addr20] = R[src] | RA |
| `ildx` | dst, addr_reg | R[dst] = CMEM[R[addr_reg]] | RR |
| `istrx` | src, addr_reg | CMEM[R[addr_reg]] = R[src] | RR |
| `ieq` | dst, lhs, rhs | R[dst] = (R[lhs] == R[rhs]) ? 1 : 0 | RRR |
| `ilt` | dst, lhs, rhs | R[dst] = (R[lhs] < R[rhs]) ? 1 : 0 | RRR |
| `igt` | dst, lhs, rhs | R[dst] = (R[lhs] > R[rhs]) ? 1 : 0 | RRR |
| `icmp` | ra, rb | PSW ← flags(R[ra] - R[rb]); no dst written | RRR (dst field 0) |
| `icmpi` | ra, imm16 | PSW ← flags(R[ra] - sign_extend(imm16)); no dst written | RI |

**Which instructions set the flags.** Arithmetic sets ZF, NF and OF from its
result; `ieq`, `ilt`, `igt` (and `feq`, `flt`, `fgt`) set PF to the result, ZF to
whether the operands are equal and NF to whether the first is the smaller. A load (`ildi`, `ildm`, `ildx`, `fldi`, `fldm`, `fldx`,
`zldi`, `zldm`, `zldx`) and a conversion (`cvtif`, `cvtfi`, `cvtfz`, `cvtzf`)
set ZF to whether the value is 0, both parts for a complex value, and leave NF
and OF (`cvtfi` sets OF when it truncates); `iccfg`, `itid` and `iqcfg` also
clear NF. Stores, `fmov`, `zmov`, jumps, `call`, `ret` and `ecall` leave every
flag. So `ildi r0, 0` between an `icmp` and its `jeq` changes the outcome:
branch right after the comparison.

### 1.5 Float arithmetic and memory (F-file: 16 x f64)

| Mnemonic | Operands | Operation | Encoding |
|----------|----------|-----------|----------|
| `fadd` | dst, lhs, rhs | F[dst] = F[lhs] + F[rhs] | RRR |
| `fsub` | dst, lhs, rhs | F[dst] = F[lhs] - F[rhs] | RRR |
| `fmul` | dst, lhs, rhs | F[dst] = F[lhs] * F[rhs] | RRR |
| `fdiv` | dst, lhs, rhs | F[dst] = F[lhs] / F[rhs]; fails with a `DivisionByZero` error if F[rhs] == 0 | RRR |
| `fldi` | dst, imm16 | F[dst] = imm16 as f64 | RI |
| `fldm` | dst, addr20 | F[dst] = f64::from_bits(CMEM[addr20] as u64) | RA |
| `fstr` | src, addr20 | CMEM[addr20] = F[src].to_bits() as i64 | RA |
| `fldx` | dst, addr_reg | F[dst] = f64::from_bits(CMEM[R[addr_reg]]) | RR |
| `fstrx` | src, addr_reg | CMEM[R[addr_reg]] = F[src].to_bits() | RR |
| `feq` | dst, lhs, rhs | **R**[dst] = (F[lhs] == F[rhs]) ? 1 : 0 | RRR |
| `flt` | dst, lhs, rhs | **R**[dst] = (F[lhs] < F[rhs]) ? 1 : 0 | RRR |
| `fgt` | dst, lhs, rhs | **R**[dst] = (F[lhs] > F[rhs]) ? 1 : 0 | RRR |
| `fmov` | dst, src | F[dst] = F[src]; no PSW update | RR |
| `fsin` | dst, src | F[dst] = sin(F[src]) | RR |
| `fcos` | dst, src | F[dst] = cos(F[src]) | RR |
| `fatan2` | dst, lhs, rhs | F[dst] = atan2(F[lhs], F[rhs]) (lhs = y, rhs = x) | RRR |
| `fsqrt` | dst, src | F[dst] = sqrt(F[src]); if F[src] < 0, F[dst] = NaN and the arithmetic trap is raised | RR |

Note: float comparison results are written to the **integer** register file.

### 1.6 Complex arithmetic and memory (Z-file: 16 x (f64, f64))

Each Z register holds a complex number (re, im). `zldm`/`zstr` access two
consecutive CMEM cells (addr and addr+1 for re and im respectively).

| Mnemonic | Operands | Operation | Encoding |
|----------|----------|-----------|----------|
| `zadd` | dst, lhs, rhs | Z[dst] = Z[lhs] + Z[rhs] | RRR |
| `zsub` | dst, lhs, rhs | Z[dst] = Z[lhs] - Z[rhs] | RRR |
| `zmul` | dst, lhs, rhs | Z[dst] = Z[lhs] * Z[rhs] | RRR |
| `zdiv` | dst, lhs, rhs | Z[dst] = Z[lhs] / Z[rhs]; fails with a `DivisionByZero` error if Z[rhs] == 0 | RRR |
| `zldi` | dst, re8, im8 | Z[dst] = (re8 as f64, im8 as f64) | ZI |
| `zldm` | dst, addr20 | Z[dst] = (f64::from_bits(CMEM[addr]), f64::from_bits(CMEM[addr+1])) | RA |
| `zstr` | src, addr20 | CMEM[addr] = Z[src].re.to_bits(); CMEM[addr+1] = Z[src].im.to_bits() | RA |
| `zldx` | dst, addr_reg | Z[dst] from CMEM[R[addr_reg]] and CMEM[R[addr_reg]+1] | RR |
| `zstrx` | src, addr_reg | CMEM[R[addr_reg]] = Z[src].re; CMEM[R[addr_reg]+1] = Z[src].im | RR |
| `zmov` | dst, src | Z[dst] = Z[src]; no PSW update | RR |

### 1.7 Type conversion

| Mnemonic | Operands | Operation | Encoding |
|----------|----------|-----------|----------|
| `cvtif` | dst_f, src_i | F[dst_f] = R[src_i] as f64 | RR |
| `cvtfi` | dst_i, src_f | R[dst_i] = F[src_f] as i64 (truncation) | RR |
| `cvtfz` | dst_z, src_f | Z[dst_z] = (F[src_f], 0.0) | RR |
| `cvtzf` | dst_f, src_z | F[dst_f] = Z[src_z].re | RR |

### 1.8 Control flow

| Mnemonic | Operands | Operation | Encoding |
|----------|----------|-----------|----------|
| `jmp` | target | PC = address_of(target) | J |
| `jif` | pred, target | if R[pred] != 0: PC = address_of(target) | JR |
| `jmpf` | flag_name, target | if PSW.flag[flag_name]: PC = address_of(target) | JR |
| `jmpfn` | flag_name, target | if !PSW.flag[flag_name]: PC = address_of(target) | JR |
| `jgt` | target | if ZF=0 AND NF==OF: PC = address_of(target) | J |
| `jle` | target | if ZF=1 OR NF!=OF: PC = address_of(target) | J |
| `call` | target | push PC+1; PC = address_of(target) | J |
| `ret` | — | pop call stack; PC = saved address (`halt` if empty) | N |
| `halt` | — | Sets trap_halt in PSW; terminates execution | N |
| `ecall` | proc | Host procedure: `print_int` (R0), `print_float` (F0), `print_str`, `print_char` (R0), `dump_regs`, `print_hist`, `print_cmpx`, `exit` (R0), `eprint_str`, `dump_state` (R0), `print_array`, or its number 0-10 (see [printing.md](printing.md)) | RR (proc in the dst field) |

Note: `jgt` and `jle` test the compound signed-comparison condition produced by `icmp` or `icmpi`. They differ from single-flag branches (`jmpf`/`jmpfn`) in that they inspect the NF==OF relationship, which handles signed overflow correctly.

### 1.8a Assembler jump aliases (no new opcodes)

The following aliases are resolved by the assembler at parse time. They produce the existing instructions shown in the expansion column and do not introduce additional opcodes.

**Signed comparison aliases (require preceding `icmp`/`icmpi`):**

| Alias | Expands to | Condition |
|-------|-----------|-----------|
| `jeq target` | `jmpf zf, target` | Equal (ZF=1) |
| `jne target` | `jmpfn zf, target` | Not equal (ZF=0) |
| `jlt target` | `jmpf nf, target` | Less than (NF=1, assumes OF=0) |
| `jge target` | `jmpfn nf, target` | Greater or equal (NF=0, assumes OF=0) |

**Zero and overflow aliases:**

| Alias | Expands to | Condition |
|-------|-----------|-----------|
| `jz target` | `jmpf zf, target` | Zero |
| `jnz target` | `jmpfn zf, target` | Non-zero |
| `jov target` | `jmpf of, target` | Overflow |
| `jno target` | `jmpfn of, target` | No overflow |

**Quantum intent aliases:**

| Alias | Expands to | Condition |
|-------|-----------|-----------|
| `jqact target` | `jmpf qf, target` | Quantum section active |
| `jsup target` | `jmpf sf, target` | Superposition |
| `jent target` | `jmpf ef, target` | Entanglement |
| `jinf target` | `jmpf if, target` | Interference |
| `jcol target` | `jmpf cf, target` | Collapsed |
| `jdec target` | `jmpf df, target` | Decohered |
| `jnrm target` | `jmpf nw, target` | Norm warning |

### 1.9 Quantum operations (Q-file: 8 handles to backend-held states)

| Mnemonic | Operands | Operation | Encoding |
|----------|----------|-----------|----------|
| `qprep` | dst, dist_id | Q[dst] = new quantum state with distribution dist_id | QP |
| `qkernel` | kern_mnem, dst, src, ctx0, ctx1[, ctx2] | Q[dst] = kernel(Q[src], R[ctx0], R[ctx1]); `diag` and `perm` take a sixth operand, the first qubit R[ctx2] of the range their table acts on (§4.2) | Q |
| `qobserve` | dst_h, src_q, mode, ctx0, ctx1 | H[dst_h] = observe(Q[src_q], mode, R[ctx0], R[ctx1]); Q[src_q] = None | QO_EXT |
| `qload` | dst_q, addr8 | Teleport QMEM[addr8] into Q[dst_q]; QMEM[addr8] consumed; costs one Bell pair | QS |
| `qstore` | src_q, addr8 | Teleport Q[src_q] into QMEM[addr8]; Q[src_q] consumed; costs one Bell pair | QS |
| `qkernelf` | kern_mnem, dst, src, fctx0, fctx1 | Q[dst] = kernel(Q[src], F[fctx0], F[fctx1]) | Q |
| `qkernelz` | kern_mnem, dst, src, zctx0, zctx1 | Q[dst] = kernel(Q[src], Z[zctx0], Z[zctx1]) | Q |
| `qprepr` | dst, dist_reg | Q[dst] = new quantum state with distribution R[dist_reg] | QR |
| `qprepn` | dst, dist_id, count_reg | Q[dst] = new state with distribution dist_id on R[count_reg] qubits | QPN |
| `qpreps` | dst, z_start, count | Put qubits 0..count of Q[dst] (prepared before) in the product state with amplitudes (Z[z_start + 2i], Z[z_start + 2i + 1]); the pairs lie in z0-z7, so count <= 4 | QPS |
| `qprepsm` | dst, base_reg, count_reg | As `qpreps` for R[count_reg] qubits, qubit i's re α, im α, re β, im β (f64 bits) in CMEM[R[base_reg] + 4i ..] | QPSM |
| `qencode` | dst, src_base, count, file_sel | Q[dst] = from_statevector(regs[src_base..+count]); file_sel is 0 (R), 1 (F) or 2 (Z) | QE |
| `qhadm` | dst, src, mask_reg | Apply H to qubits selected by R[mask_reg] bitmask | QMK |
| `qflip` | dst, src, mask_reg | Apply X to qubits selected by R[mask_reg] bitmask | QMK |
| `qphase` | dst, src, mask_reg | Apply Z to qubits selected by R[mask_reg] bitmask | QMK |
| `qcnot` | dst, src, ctrl_reg, tgt_reg | Q[dst] = CNOT on Q[src], control qubit R[ctrl_reg], target R[tgt_reg] | Q2Q |
| `qcz` | dst, src, ctrl_reg, tgt_reg | Q[dst] = CZ on Q[src], qubits R[ctrl_reg] and R[tgt_reg] | Q2Q |
| `qswap` | dst, src, a_reg, b_reg | Q[dst] = SWAP on Q[src], qubits R[a_reg] and R[b_reg] | Q2Q |
| `qrot` | dst, src, qubit_reg, axis, angle_freg | Q[dst] = rotation about axis (x, y or z) by F[angle_freg] on qubit R[qubit_reg] of Q[src] | QROT_FMT |
| `qmeas` | dst_r, src_q, qubit_reg | R[dst_r] = outcome of measuring qubit R[qubit_reg]; Q[src_q] keeps the collapsed state | QMEAS_FMT |
| `qmeasp` | dst_r, src_q, mask_reg | R[dst_r] = parity of the qubits R[mask_reg] selects (0 even, zf set; 1 odd); Q[src_q] keeps the projected state, coherent within the parity sector; an empty mask or a bit past the register is an error | QMEAS_FMT |
| `qreset` | dst, src, qubit_reg | Q[dst] = Q[src] with qubit R[qubit_reg] reset to \|0>; Q[src] consumed unless dst = src | QRS |
| `qtensor` | dst, src0, src1 | Q[dst] = Q[src0] ⊗ Q[src1]; both sources consumed; src0 = src1 would copy the state: the assembler refuses it, and the VM refuses it from a binary | QTT |
| `qptrace` | dst, src, na_reg | Q[dst] = Q[src] with all but its first R[na_reg] qubits traced out; Q[src] consumed unless dst = src | QPT |
| `qcustom` | dst, src, base_reg, dim_reg | Q[dst] = U Q[src] U†, U (dimension R[dim_reg]) read from CMEM at R[base_reg] | QCU |
| `qmixed` | dst, base_reg, count_reg | Q[dst] = Σ w_i \|ψ_i><ψ_i\|, R[count_reg] weighted states read from CMEM at R[base_reg] | QMX |
| `qxch` | qa, qb | Swap Q-file handles between Q[qa] and Q[qb]; zero-cost, no gates emitted; self-swap encodes as `nop` | `q2` |
| `qinfo` | dst_r, src_q, sel, arg_reg | R[dst_r] = what the program alone says about Q[src_q], by sel: `block` (0), the mask of the qubits that may be entangled with qubit R[arg_reg]; `known` (1), the mask of the qubits in a basis state the program determines; `values` (2), their values; `xframe` (3) and `zframe` (4), the Pauli frame's x and z bits; `erased` (5), what the device says: the qubits whose erasure it heralded since the preparation. zf and nf as by `imov`; Q[src_q] unchanged; a qubit past the register is an error | QINFO_FMT |
| `qframe` | src_q, x_reg, z_reg | Record the Paulis X^R[x_reg] Z^R[z_reg] (bit i: qubit i) in Q[src_q]'s Pauli frame instead of applying them: they act on its results as if applied; a bit past the register is an error; no PSW update | QFRAME_FMT |
| `qinfof` | dst_f, src_q | F[dst_f] = the selected decoherence monitor's reading on Q[src_q] now (purity, or 0 after a quantum jump; or the estimated success probability); a monitor with no reading is an error (`MonitorUnavailable`); no PSW update | QINFOF_FMT |

**A state moves; it is never copied.** An instruction that transforms the state
in Q[src] into Q[dst] (the kernels, the masked gates, `qcnot`, `qcz`, `qswap`, `qrot`,
`qcustom`, `qreset`, `qptrace`) updates the register in place when dst = src. When dst
differs, the state moves: Q[dst] receives the result, its previous state is released,
and Q[src] is left empty, on every backend. `qkernel qfft, q1, q0, r0, r1` is
therefore `q1 = QFT(q0)` with q0 consumed; to keep a state, prepare it again.

**Structure queries.** The VM keeps, for each live register, what its
instructions alone say about it, never reading its state, so the same on every
backend (spec.md §6.9): a partition of its qubits into blocks no two of which
are entangled, and the qubits in a computational basis state the program
determines, with their values. `qinfo` reads it, so a program can skip a
disentangling step, pick a cheaper protocol, or check its own assumptions. The
blocks may be coarser than the state's (two CNOTs that undo each other still
join their qubits), never finer. A value computed from a mid-circuit outcome
(a mask, a qubit index) that shapes the structure lends its measurement tag to
`qinfo`'s result.

**The Pauli frame.** `qframe` keeps a correction, X and Z on the qubits two
masks select, as bits instead of gates (spec.md §6.10). Clifford gates carry
it through (`qhadm`, `qcnot`, `qcz`, `qswap`, `qflip`, `qphase`, `entg`),
measurements read through it (`qmeas`, `qmeasp`, `qobserve`), a rotation
under it runs by -theta, and any other operation applies it first, as gates.
Applied or kept, the results are the same; kept, a correction that depends on
an outcome waits for it only where a rotation or such an operation needs it,
and needs no mid-circuit feedback otherwise. The values `qinfo` reads are the
state's, before the frame: the program's are `values` XOR `xframe`.

**`qstore` and `qload` implement quantum teleportation.** Each operation consumes one Bell
pair from the VM's Bell pair budget (default 256, configurable via `VmConfig`). When a
non-zero budget is used up, the next `qstore` or `qload` fails with a `BellPairExhausted`
error, which stops the program (it sets the quantum error flag, but no handler runs). A
budget of 0 means unlimited. One
`qstore` followed by one `qload` is a move round-trip: the no-cloning theorem is respected
at all times — the quantum state exists in exactly one location before and after each
instruction. When a noise model is active, imperfect Bell pairs introduce a depolarizing
channel proportional to `(1 - bell_pair_fidelity)` on the transferred state.

### 1.10 Hybrid operations (H-file: 8 x HybridValue)

| Mnemonic | Operands | Operation | Encoding |
|----------|----------|-----------|----------|
| `hfork` | — | Spawn N-1 worker threads (SPMD model); requires no live Q register; workers start with empty Q registers and QMEM (quantum state is thread-local); creates SharedMemory, ThreadBarrier; sets PSW.forked | N |
| `hmerge` | — | Requires no live Q register in the thread (nor QMEM state, in workers); breaks the barrier; join all worker threads; write back shared memory; sets PSW.merged | N |
| `hatms` | — | Hybrid Atomic Section Start: full barrier across all threads; then each thread runs the section in its turn, in thread-ID order from thread 0, with PSW.AF set | N |
| `hatme` | — | Hybrid Atomic Section End: clear PSW.AF and end this thread's turn; the last turn commits the shared memory snapshot; full barrier resumes all threads | N |
| `hreduce` | func_mnem, src, dst | Reduce H[src] to classical value; write to R, F, or Z register | HR |

### 1.11 Configuration and thread-identity queries (R-file)

| Mnemonic | Operands | Operation | Encoding |
|----------|----------|-----------|----------|
| `iqcfg` | dst | R[dst] = configured qubit count; if it is 0 or above the backend's maximum, R[dst] = 0 and the arithmetic trap is raised | RR |
| `iccfg` | dst | R[dst] = configured thread count (command line, pragma or config file) | RR |
| `itid` | dst | R[dst] = current thread index (0-based); 0 when not inside `hfork`/`hmerge` | RR |

### 1.12 Interrupt handling

| Mnemonic | Operands | Operation | Encoding |
|----------|----------|-----------|----------|
| `setiv` | trap_id, target | Register target as the ISR handler for trap_id | JR |
| `reti` | — | Return from interrupt handler; clear maskable trap flags; halts if the call stack is empty | N |

---

## 2. Register Files

| File | Notation | Count | Element type | Used by |
|------|----------|-------|--------------|---------|
| Integer | `r0-r15` | 16 | `i64` | I-prefix, comparison results |
| Float | `f0-f15` | 16 | `f64` | F-prefix, `cvtif` output |
| Complex | `z0-z15` | 16 | `C64` (re, im: f64) | Z-prefix |
| Quantum | `q0-q7` | 8 | `Option<QRegHandle>` (a state the backend holds) | `qprep`, `qkernel`, `qkernelf`, `qkernelz`, `qprepr`, `qencode`, `qobserve`, `qhadm`, `qflip`, `qphase` |
| Hybrid | `h0-h7` | 8 | `HybridValue` | `qobserve` output, `hreduce` input |

`HybridValue` is a tagged union: `Empty`, `Int(i64)`, `Float(f64)`,
`Dist(Vec<(u64, f64)>)` (a distribution, from `qobserve`),
`Hist(ShotHistogram)` (the outcomes of a multi-shot run), or `DeviceDist` (a
distribution left on the GPU that computed it).

---

## 3. Instruction Encoding

All instructions are 32-bit little-endian words. The top 8 bits (bits 31-24)
are always the opcode. The remaining 24 bits carry operands according to the
following formats.

### 3.1 Format summary

| Format | Bits 31..24 | Bits 23..0 | Used by |
|--------|-------------|------------|---------|
| **N** | opcode[8] | — (zero) | `nop`, `ret`, `halt`, `hfork`, `hmerge`, `hatms`, `hatme`, `reti` |
| **RRR** | opcode[8] | dst[4] lhs[4] rhs[4] _[12] | Integer/float/complex 3-reg ops; `icmp` (dst 0) |
| **RR** | opcode[8] | dst[4] src[4] _[16] | `inot`, CVT*, indirect mem, moves, `iinc`, `idec`, `fsin`, `fcos`, `fsqrt`, `iqcfg`, `iccfg`, `itid`, `ecall` (proc in dst) |
| **RRS** | opcode[8] | dst[4] src[4] amt[6] _[10] | `ishl`, `ishr` |
| **RI** | opcode[8] | dst[4] _[4] imm16[16] | `ildi`, `fldi`, `icmpi` |
| **ZI** | opcode[8] | dst[4] _[4] re8[8] im8[8] | `zldi` |
| **RA** | opcode[8] | reg[4] addr20[20] | `ildm`, `istr`, `fldm`, `fstr`, `zldm`, `zstr` |
| **J** | opcode[8] | addr24[24] | `jmp`, `call`, `jgt`, `jle` |
| **JR** | opcode[8] | pred[4] _[4] addr16[16] | `jif`, `jmpf`, `jmpfn`, `setiv` |
| **QP** | opcode[8] | dst[3] dist[3] _[18] | `qprep` |
| **Q** | opcode[8] | dst[3] src[3] kernel[5] ctx0[4] ctx1[4] range[1] ctx2[4] | `qkernel`, `qkernelf`, `qkernelz`; range and ctx2 only for `qkernel diag` and `qkernel perm` with a range, 0 otherwise |
| **QO_EXT** | opcode[8] | dst_h[3] src_q[3] mode[2] ctx0[4] ctx1[4] _[8] | `qobserve` |
| **QS** | opcode[8] | qreg[3] _[5] addr8[8] _[8] | `qload`, `qstore` |
| **HR** | opcode[8] | src[4] dst[4] func[5] _[11] | `hreduce` (src is h0-h7) |
| **QR** | opcode[8] | dst_q[3] _[1] dist_reg[4] _[16] | `qprepr` |
| **QE** | opcode[8] | dst_q[3] _[1] src_base[4] count[4] file_sel[2] _[10] | `qencode` |
| **QMK** | opcode[8] | dst_q[3] src_q[3] _[4] mask_reg[4] _[10] | `qhadm`, `qflip`, `qphase` |
| **Q2Q** | opcode[8] | dst[3] src[3] ctrl_reg[4] tgt_reg[4] _[10] | `qcnot`, `qcz`, `qswap` |
| **QROT_FMT** | opcode[8] | dst[3] src[3] qubit_reg[4] axis[2] angle_freg[4] _[8] | `qrot` |
| **QMEAS_FMT** | opcode[8] | dst_r[4] src_q[3] qubit_reg[4] _[13] | `qmeas`, `qmeasp` (mask_reg in the qubit_reg field) |
| **QTT** | opcode[8] | dst[3] src0[3] src1[3] _[15] | `qtensor` |
| **QCU** | opcode[8] | dst[3] src[3] base_reg[4] dim_reg[4] _[10] | `qcustom` |
| **QMX** | opcode[8] | dst[3] base_reg[4] count_reg[4] _[13] | `qmixed` |
| **QPN** | opcode[8] | dst[3] dist[3] count_reg[4] _[14] | `qprepn` |
| **QPT** | opcode[8] | dst[3] src[3] _[4] na_reg[4] _[10] | `qptrace` (the QMK layout) |
| **QRS** | opcode[8] | dst[3] src[3] _[4] qubit_reg[4] _[10] | `qreset` (the QMK layout) |
| **QPS** | opcode[8] | dst[3] z_start[3] count[3] _[15] | `qpreps` (z_start + 2·count <= 8) |
| **QPSM** | opcode[8] | dst[3] base_reg[4] count_reg[4] _[13] | `qprepsm` |
| **`q2`** | opcode[8] | qa[3] qb[3] _[18] | `qxch` |
| **QINFO_FMT** | opcode[8] | dst_r[4] src_q[3] sel[3] arg_reg[4] _[10] | `qinfo` (sel 5 to 7 do not decode) |
| **QINFOF_FMT** | opcode[8] | dst_f[4] src_q[3] _[17] | `qinfof` |
| **QFRAME_FMT** | opcode[8] | src_q[3] x_reg[4] z_reg[4] _[13] | `qframe` |
| **L** | opcode[8] | label_id[16] _[8] | `label` pseudo-instruction |

### 3.2 Opcode byte assignments

| Range | Domain |
|-------|--------|
| 0x00 | `nop` |
| 0x01-0x11 | Integer operations (`iadd`..`igt`) |
| 0x12-0x1B | Float operations (`fadd`..`fgt`) |
| 0x1C-0x22 | Complex operations (`zadd`..`zstr`) |
| 0x23-0x26 | Type conversions (`cvtif`..`cvtzf`) |
| 0x27-0x2C | Control flow (`jmp`..`label`) |
| 0x2D-0x2E | Interrupt handling (`reti`, `setiv`) |
| 0x2F | Environment call (`ecall`) |
| 0x30-0x34 | Quantum operations (`qprep`..`qstore`) |
| 0x35-0x3E | Register-indirect memory + hybrid operations |
| 0x40 | Reserved |
| 0x41-0x4E | Extended quantum operations (`qkernelf`..`qswap`) |
| 0x4F-0x57 | Mixed-state, partial-trace, reset, and float math |
| 0x58 | Qubit-count query (`iqcfg`) |
| 0x59-0x5C | Thread-identity and atomic section instructions (`iccfg`, `itid`, `hatms`, `hatme`) |
| 0x5D-0x5E | Product-state preparation (`qpreps`, `qprepsm`) |
| 0x5F | Structure query (`qinfo`) |
| 0x60-0x62 | Integer increment/decrement/move (`iinc`, `idec`, `imov`) |
| 0x63 | Float register move (`fmov`) |
| 0x64 | Complex register move (`zmov`) |
| 0x65 | Quantum register handle exchange (`qxch`) |
| 0x66 | Integer compare register-register (`icmp`) |
| 0x67 | Integer compare register-immediate (`icmpi`) |
| 0x68 | Flag-conditional jump, negated sense (`jmpfn`) |
| 0x69 | Signed greater-than jump (`jgt`) |
| 0x6A | Signed less-or-equal jump (`jle`) |
| 0x6B | Decoherence monitor query (`qinfof`) |
| 0x6C | Pauli frame correction (`qframe`) |

---

## 4. Named Constants

### 4.1 Distribution IDs (`DistId`, used by `qprep`)

| Mnemonic | Value | Description |
|----------|-------|-------------|
| `zero` | 0 | Delta distribution at \|0...0> (computational zero state) |
| `unif` | 1 | Equal probability over all 2^n basis states (H^n\|0>) |
| `bell` | 2 | Bell pair \|Phi+> = (\|00> + \|11>) / sqrt(2) on qubits 0 and 1, the others \|0>: (\|00...0> + \|110...0>) / sqrt(2) |
| `ghzs` | 3 | n-qubit GHZ state (\|0...0> + \|1...1>) / sqrt(2); n must be at least 2 |

`uniform` and `ghz` are synonyms of `unif` and `ghzs`, and a number 0-3 is also accepted.
`bell` and `ghzs` on a register of fewer than 2 qubits are a type error.

### 4.2 Kernel IDs (`KernelId`, used by `qkernel`)

The text-format mnemonic is written as the first operand of `qkernel`, `qkernelf`, and `qkernelz`.

| Name | Value | Mnemonic | Unitary | Description |
|------|-------|----------|---------|-------------|
| `init` | 0 | `unit` | H^n | Uniform superposition (ignores input state) |
| `entangle` | 1 | `entg` | CNOT_{0,1} | CNOT gate between qubit 0 (control) and qubit 1 (target) |
| `fourier` | 2 | `qfft` | QFT | Quantum Fourier Transform: QFT[j][k] = exp(2pi i jk/N)/sqrt(N), on R[ctx1] qubits from qubit R[ctx0] (R[ctx1] = 0: from R[ctx0] to the last qubit), R[ctx0] the most significant; the other qubits are untouched. A range outside the register is a type error. `qkernelf`/`qkernelz`: the whole register |
| `diffuse` | 3 | `diff` | D = 2\|s><s\| - I | Grover diffusion operator; D[j][k] = 2/N - delta(j,k) |
| `grover_iter` | 4 | `grov` | D * O | One Grover iteration: phase flip of each target, then diffusion. R[ctx1] = 0: one target, R[ctx0]; otherwise R[ctx1] is the CMEM address of `[count, t0, t1, ...]`, the first `count` (at least 1) of which are the targets. `qkernelf`/`qkernelz`: one target, the first parameter's real part, truncated |
| `rotate` | 5 | `drot` | exp(i*theta*k) | Diagonal rotation; theta from F-file via `qkernelf` |
| `phase_shift` | 6 | `phsh` | exp(i*|z|*k) | Phase shift; amplitude from Z-file via `qkernelz` |
| `fourier_inv` | 7 | `qift` | QFT† | Inverse Quantum Fourier Transform, on the qubits `qfft` would transform |
| `controlled_u` | 8 | `ctlu` | C-U | Controlled-U: applies sub-kernel conditioned on a control qubit; C-U^{2^k} via CMEM parameter block |
| `diagonal_unitary` | 9 | `diag` | diag(d_0,...,d_{N-1}) | Arbitrary diagonal unitary: d_k from CMEM at R[ctx0] as (re,im) f64 pairs; R[ctx1] = N must equal the register's dimension. With a range (sixth operand): R[ctx1] = N = 2^k, k >= 1, and the diagonal acts on the k qubits from qubit R[ctx2], R[ctx2] the most significant; the other qubits are untouched |
| `permutation` | 10 | `perm` | P_sigma | Basis-state permutation: sigma(k) from CMEM at R[ctx0] as i64 values, one per basis state (R[ctx1] is not read). With a range (sixth operand): R[ctx1] = N = 2^k, k >= 1, and the table permutes the basis states of the k qubits from qubit R[ctx2], R[ctx2] the most significant; the other qubits are untouched |

A range lets a table act on part of a register, as `qfft` does: with R2 = 4
and R3 = 5, `qkernel diag, q0, q0, r1, r2, r3` applies the 4-entry diagonal
at CMEM[R1] to qubits 5 and 6 of q0. The table has 2^k entries for its k
qubits, not one per basis state of the register, so its size does not grow
with the register: a permutation on 20 qubits or a diagonal on 19 fits CMEM
whatever the register's size. A size other than a power of 2 of at least 2,
or a range past the register's last qubit, is a type error; a table that
runs past the end of CMEM, an address error.

### 4.3 PSW Flag IDs (used by `jmpf`)

`jmpf` and `jmpfn` take a flag name mnemonic as their first operand (e.g.,
`jmpf ef, label`). SF, EF, and IF are intent-based flags: every quantum
operation that leaves a state sets or clears all three by what it does, not by
inspecting the state, and `qobserve`, `qload` and `qstore` clear them.

| Name | ID | PSW field | Set by | Description |
|------|----|-----------|--------|-------------|
| `ZF` | 0 | `psw.zf` | arithmetic ops, comparisons, loads, conversions | Zero: the last such result or loaded value was zero (see §1.4) |
| `NF` | 1 | `psw.nf` | arithmetic ops | Negative: last arithmetic result was negative |
| `OF` | 2 | `psw.of` | arithmetic ops | Overflow: signed overflow of the last `iadd`, `isub`, `imul`, `iinc`, `idec`, `icmp` or `icmpi`; an infinite float result; a lossy `cvtif`, `cvtfi` or `cvtzf`. Bitwise ops, `imov`, `idiv` and `imod` clear it |
| `PF` | 3 | `psw.pf` | comparison ops | Predicate: set by comparison instructions |
| `QF` | 4 | `psw.qf` | quantum ops | Quantum section active: set by preparations and gates, cleared by `qobserve` |
| `SF` | 5 | `psw.sf` | quantum op intent | Superposition: kernels `unit`, `entg`, `qfft`, `qift`, `diff`, `grov`, `drot`, `ctlu`; `qhadm`, `qrot`, `qencode`, `qmixed`, `qpreps`/`qprepsm`, `qcustom`; `qprep` of a superposed distribution |
| `EF` | 6 | `psw.ef` | quantum op intent | Entanglement: kernels `entg`, `ctlu`; `qcnot`, `qcz`, `qcustom`; `qprep bell`/`ghzs` |
| `HF` | 7 | `psw.hf` | `hfork`/`hmerge` | Hybrid mode: set by `hfork` and `hmerge`, never cleared |
| `DF` | 8 | `psw.df` | measurement | Decohered: set by `qobserve`, `qmeas`, `qmeasp`, an operation leaving a mixed state, or a quantum jump under the trajectory noise method; cleared by a preparation |
| `CF` | 9 | `psw.cf` | measurement | Collapsed: set by `qobserve`, `qmeas` and `qmeasp`; cleared by `hreduce` and by later quantum operations |
| `FK` | 10 | `psw.forked` | `hfork` | Forked: set by `hfork`, cleared by `hmerge` |
| `MG` | 11 | `psw.merged` | `hmerge` | Merged: set by `hmerge`, cleared by `hfork` |
| `IF` | 12 | `psw.inf` | quantum op intent | Interference: kernels `qfft`, `qift`, `diff`, `grov`, `phsh`, `diag` |
| `AF` | 13 | `psw.af` | `hatms`/`hatme` | Atomic section: set on a thread during its turn between `hatms` and `hatme` |
| `NW` | 14 | `psw.norm_warn` | `qpreps`/`qprepsm` | Normalization warning: set when auto-correction was applied; sticky (a later `qpreps` that needs none leaves it), cleared by `qprep`, `qprepr` and `qprepn` |

### 4.4 Trap IDs (`TrapId`, used by `setiv`)

| Name | Value | Type | Description |
|------|-------|------|-------------|
| `arithmetic` | 0 | Maskable | `idiv`/`imod` by zero, or of -2^63 by -1 (the quotient overflows); `fsqrt` of a negative; `iqcfg` with no valid qubit count |
| `quantum_error` | 1 | Maskable | Quantum fidelity below threshold |
| `sync_failure` | 2 | Maskable | Reserved for synchronisation failures: no instruction raises it (they are `ForkError`s) |

Note: `halt` is a non-maskable trap and cannot be overridden with `setiv`.
Running past the last instruction ends the program.

Runtime errors produced by the parallel execution model are reported as
`CqamError` variants rather than ISA traps:

| Error | Trigger |
|-------|---------|
| `SharedMemoryViolation` | Write to `.shared` memory region outside an `hatms`/`hatme` atomic section, in a region running more than one thread |
| `QuantumInAtomicSection` | Quantum instruction issued between `hatms` and `hatme` |
| `ForkError` | `hfork`, `hmerge`, `hatms` or `hatme` misused, or a thread synchronization failure (e.g., a barrier a thread cannot reach) |

### 4.5 Reduction Function IDs (`ReduceFn`, used by `hreduce`)

`hreduce` uses mnemonic-first syntax: `hreduce mnem, h_src, r/f/z_dst`.

Output register file depends on the function ID:
- IDs 0-5: result written to integer register file (R).
- IDs 6-9, 10 (mean), 13, 16: result written to float register file (F).
- IDs 11-12: result written to integer register file (R).
- IDs 14-15: result written to complex register file (Z).

A distribution is a Dist, a Hist or a DeviceDist; functions 0-5 reduce one to
its mean. The complex functions (6-9, 14 and 15) take a Float H value x as the
complex number x + 0i: no instruction puts a complex value in an H
register. Any other H value is a type error.

| Name | ID | Mnemonic | Input | Output | Formula |
|------|----|----------|-------|--------|---------|
| `round` | 0 | `round` | Float/Int H value | R | round to nearest integer |
| `floor` | 1 | `floor` | Float/Int H value | R | floor toward -infinity |
| `ceil` | 2 | `ceili` | Float/Int H value | R | ceiling toward +infinity |
| `trunc` | 3 | `trunc` | Float/Int H value | R | truncate toward zero |
| `abs` | 4 | `absol` | Float/Int H value | R | absolute value as integer |
| `negate` | 5 | `negat` | Float/Int H value | R | negate as integer |
| `magnitude` | 6 | `magni` | Float H value (x + 0i) | F | sqrt(re^2 + im^2) |
| `phase` | 7 | `phase` | Float H value (x + 0i) | F | atan2(im, re) |
| `real` | 8 | `realp` | Float H value (x + 0i) | F | real part |
| `imag` | 9 | `imagp` | Float H value (x + 0i) | F | imaginary part |
| `mean` | 10 | `meant` | distribution; Int/Float as itself | F | sum(x_k * p_k) |
| `mode` | 11 | `modev` | distribution; Int as itself | R | most probable basis state |
| `argmax` | 12 | `argmx` | distribution; Int as itself | R | index of most probable state |
| `variance` | 13 | `varnc` | distribution; Int/Float (a point mass: 0) | F | sum(p_k * (x_k - mean)^2) |
| `conj_z` | 14 | `conjz` | Float H value (x + 0i) | Z | Z[dst] = (re, -im) |
| `negate_z` | 15 | `negtz` | Float H value (x + 0i) | Z | Z[dst] = (-re, -im) |
| `expect` | 16 | `expct` | distribution | F | sum_k eigenvalue_k * p_k; eigenvalue_k (f64 bits) in CMEM[R[dst] + k], R[dst] being the R register numbered like the F destination |

### 4.6 Observation Mode IDs (`ObserveMode`, used by `qobserve`)

Used by `qobserve`. All modes are destructive: Q[src] is consumed.

| Name | Value | Output Type | Description |
|------|-------|-------------|-------------|
| `dist` | 0 | Dist(Vec<(u64, f64)>) | Full diagonal probability distribution (DeviceDist on the wgpu engine) |
| `prob` | 1 | Float(f64) | Single basis-state probability at index R[ctx0] |
| `sample` | 3 | Int(i64) | One basis-state index drawn from the Born distribution; sets ZF when it is 0 |

Mode 2 is reserved: a mode 2 word does not decode.

### 4.7 File Selector IDs (`FileSel`, used by `qencode`)

The source text gives the selector as its number.

| Value | Register File | Element Type |
|-------|---------------|-------------|
| 0 | R (integer) | i64 cast to (f64, 0.0) |
| 1 | F (float) | f64 as (val, 0.0) |
| 2 | Z (complex) | (f64, f64) used directly |

---

## 5. Memory Map

### 5.1 Classical Memory (CMEM)

| Property | Value |
|----------|-------|
| Size | 2^20 = 1048576 cells (8 MiB) |
| Cell type | `i64` (64-bit signed integer) |
| Address type | 20 bits (0x00000 to 0xFFFFF) |
| Initial state | All zero |
| Access instructions | `ildm`, `istr`, `fldm`, `fstr`, `zldm`, `zstr`, `ildx`, `istrx`, `fldx`, `fstrx`, `zldx`, `zstrx` |

The direct forms (`ildm` ... `zstr`) hold the address in the instruction;
the indirect ones take it from an R register. An address past the last
cell, or a complex access at the last cell (its second cell would lie past
it), is an address error: nothing wraps around. `ildi` loads a 16-bit
signed immediate, so `ildi r, @label` reaches data labels below 32768; a
program builds a larger address with `ishl` and `iadd`, or keeps its tables
in the first 32K cells.

CMEM is stored in pages of 4096 cells, allocated on the first nonzero
write: a program pays for the cells it uses, and copying an execution
context (as shot replay does) shares the pages it does not change.

Float values are stored bit-for-bit: `f64::to_bits() as i64` on write,
`f64::from_bits(cell as u64)` on read. Complex values occupy two consecutive
cells (real part at addr, imaginary part at addr+1).

### 5.2 Quantum Memory (QMEM)

| Property | Value |
|----------|-------|
| Size | 256 slots |
| Slot type | `Option<QRegHandle>` (a state the backend holds) |
| Address type | `u8` (0x00 to 0xFF) |
| Initial state | All empty (None) |
| Access instructions | `qload`, `qstore` |
| Bell pair budget | default 256; 0 = unlimited |

QMEM is separate from the quantum register file (`q0-q7`). `qstore` teleports a
live Q register into a QMEM slot, consuming Q[src] in the process. `qload`
teleports a QMEM slot back into a Q register, consuming QMEM[addr] in the
process. Both operations consume one Bell pair from the VM's Bell pair budget
and raise a `QuantumError` trap when the budget is exhausted. This enforces the
no-cloning theorem: the state exists in exactly one location at all times.

### 5.3 Shared Memory (`.shared` section)

The `.shared` section declares a named CMEM region shared by all threads in
an `hfork`/`hmerge` block. It is declared in the program source alongside `.data`:

```
.shared
    .org 4096
counter:
    .i64 0
lanes:
    .i64 0, 0, 0, 0
```

It is laid out like `.data`. The region starts at the address of its first
directive (`.org` sets it; without one it is 0) and spans the cells its
directives declare: here five cells, 4096 to 4100. It may not overlap the
cells of `.data` (loading it would overwrite them): a program with `.data`
gives `.shared` an `.org` past its data. Labels defined inside
`.shared` are referenced with `@label` syntax (resolves to CMEM address)
exactly as in `.data`.

Access rules enforced at runtime, when the region runs more than one thread
(with one, the cells are ordinary CMEM):
- Reads outside `hatms`/`hatme`: return the last-committed snapshot value.
- Reads inside `hatms`/`hatme`: return live data, with the writes of the
  threads whose turns came before.
- Writes outside `hatms`/`hatme`: raise `SharedMemoryViolation`.
- Writes inside `hatms`/`hatme`: update live data; committed to the snapshot
  at the last thread's `hatme`. Each thread runs the section in turn, in
  thread-ID order.

At `hmerge`, the final committed state is written back into thread 0's CMEM.

### 5.4 Private Memory (`.private` section)

The `.private` section declares per-thread scratch space in CMEM:

```
.private
    .size 64
```

`.size` gives the number of cells of per-thread scratch space. The VM does not
use it: outside `.shared`, every thread already works on its own copy of
CMEM, so per-thread data needs no declaration. Private memory is not shared
across threads and does not participate in snapshot-commit consistency.

---

## 6. Binary File Format (`.cqb`)

All integers are little-endian. `cqam-as --assemble` writes version 3.

```
Offset  Size   Field
------  ----   -----
0       4      Magic: b"CQAM"
4       2      Version: u16 (3; readers also accept 1 and 2)
6       2      Entry point: u16, word offset of the first non-label instruction
               (0 in a stripped binary)
8       4      Code length: u32, number of instruction words N
12      N*4    Code: N u32 instruction words
12+N*4  ...    Sections
```

The entry point is informational: execution starts at word 0, and a label
does nothing when executed.

Each section starts with a 4-byte magic. A file holds each at most once, in
this order; a version 1 file has only CQDB.

```
Section  Body after the magic                         Present when
-------  -------------------                         ------------
CQDT     count: u32, then count i64 cells             .data has cells
         (loaded into CMEM from address 0)
CQMD     qubits: u8, threads: u16 (0 = not set)       always (version 2 on)
CQSH     base: u32, count: u32, then count i64 cells  .shared has cells
         (loaded into CMEM from base)
CQPV     size: u32, per-thread private cells          .private sets a size
CQDB     entry count: u16, then entries               --debug
         [id: u16][name_len: u16][name: UTF-8 bytes]
```

The CQSH base and the CQPV size are u16 in versions 1 and 2, which
addressed 64K cells. CQDT and CQSH must fit in CMEM, and the CQPV size
may not exceed it. A reader refuses a file that is shorter
than its counts say, has bytes after the last section, or has a section
twice, out of order or unknown.
