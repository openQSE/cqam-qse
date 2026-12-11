# CQAM Binary Opcode Reference

The encodings of ISA version 0.2 (since CQAM 0.2.0); see `reference/isa.md`.

## 1. Instruction Word Format

All instructions are 32 bits wide (4 bytes). Bit numbering is big-endian:
bits [31:24] contain the 8-bit opcode.

## 2. Encoding Formats

`_` marks reserved bits, which must be zero: a word with a reserved bit
set does not decode, and loading a binary that holds one fails with a
decode error at that word's address.

| Format | Layout | Used By |
|--------|--------|---------|
| N | `[opcode:8][_:24]` | `nop`, `ret`, `halt`, `hfork`, `hmerge`, `hatms`, `hatme`, `reti` |
| RRR | `[opcode:8][dst:4][lhs:4][rhs:4][_:12]` | Arithmetic, comparison, `fatan2`; `icmp` (dst field 0) |
| RR | `[opcode:8][dst:4][src:4][_:16]` | `inot`, CVTxx, `fsin`, `fcos`, `fsqrt`, `iinc`, `idec`, `imov`, `fmov`, `zmov`, the indexed memory ops (`ildx` ... `zstrx`), `iqcfg`, `iccfg`, `itid` (src field 0), `ecall` (proc in the dst field) |
| RRS | `[opcode:8][dst:4][src:4][amt:6][_:10]` | `ishl`, `ishr` |
| RI | `[opcode:8][dst:4][_:4][imm16:16]` | `ildi`, `fldi`, `icmpi` (the register compared in dst) |
| ZI | `[opcode:8][dst:4][_:4][re:8][im:8]` | `zldi` |
| RA | `[opcode:8][reg:4][addr20:20]` | Memory load/store |
| J | `[opcode:8][addr24:24]` | `jmp`, `call`, `jgt`, `jle` |
| JR | `[opcode:8][pred:4][_:4][addr16:16]` | `jif`, `jmpf`, `jmpfn`, `setiv` |
| QP | `[opcode:8][dst_q:3][dist:3][_:18]` | `qprep` |
| Q | `[opcode:8][dst:3][src:3][kern:5][c0:4][c1:4][r:1][c2:4]` | `qkernel`, `qkernelf`, `qkernelz`; r and c2 for `qkernel diag`/`perm` with a range, 0 otherwise |
| QO_EXT | `[opcode:8][dst_h:3][src_q:3][mode:2][ctx0:4][ctx1:4][_:8]` | `qobserve` |
| QS | `[opcode:8][qreg:3][_:5][addr:8][_:8]` | `qload`, `qstore` |
| HR | `[opcode:8][src:4][dst:4][func:5][_:11]` | `hreduce` (src is h0-h7) |
| QR | `[opcode:8][dst_q:3][_:1][dist_reg:4][_:16]` | `qprepr` |
| QE | `[opcode:8][dst_q:3][_:1][src_base:4][count:4][file_sel:2][_:10]` | `qencode` |
| QMK | `[opcode:8][dst_q:3][src_q:3][_:4][mask_reg:4][_:10]` | `qhadm`, `qflip`, `qphase` |
| Q2Q | `[opcode:8][dst_q:3][src_q:3][ctrl_reg:4][tgt_reg:4][_:10]` | `qcnot`, `qcz`, `qswap` |
| QROT_FMT | `[opcode:8][dst_q:3][src_q:3][qubit_reg:4][axis:2][angle_freg:4][_:8]` | `qrot` |
| QMEAS_FMT | `[opcode:8][dst_r:4][src_q:3][qubit_reg:4][_:13]` | `qmeas`, `qmeasp` (mask_reg in the qubit_reg field) |
| QTT | `[opcode:8][dst_q:3][src0_q:3][src1_q:3][_:15]` | `qtensor` |
| QCU | `[opcode:8][dst_q:3][src_q:3][base_addr_reg:4][dim_reg:4][_:10]` | `qcustom` |
| QMX | `[opcode:8][dst_q:3][base_addr_reg:4][count_reg:4][_:13]` | `qmixed` |
| QPN | `[opcode:8][dst_q:3][dist:3][qubit_count_reg:4][_:14]` | `qprepn` |
| QPT | `[opcode:8][dst_q:3][src_q:3][_:4][num_qubits_a_reg:4][_:10]` | `qptrace` (the QMK layout) |
| QRS | `[opcode:8][dst_q:3][src_q:3][_:4][qubit_reg:4][_:10]` | `qreset` (the QMK layout) |
| QPS | `[opcode:8][dst_q:3][z_start:3][count:3][_:15]` | `qpreps` (z_start + 2*count <= 8) |
| QPSM | `[opcode:8][dst_q:3][r_base:4][r_count:4][_:13]` | `qprepsm` |
| `q2` | `[opcode:8][qa:3][qb:3][_:18]` | `qxch` |
| QINFO_FMT | `[opcode:8][dst_r:4][src_q:3][sel:3][arg_reg:4][_:10]` | `qinfo` (sel 0 block, 1 known, 2 values, 3 xframe, 4 zframe, 5 erased; 6 and 7 do not decode) |
| QINFOF_FMT | `[opcode:8][dst_f:4][src_q:3][_:17]` | `qinfof` |
| QFRAME_FMT | `[opcode:8][src_q:3][x_reg:4][z_reg:4][_:13]` | `qframe` |
| L | `[opcode:8][label_id:16][_:8]` | `label` pseudo |

## 3. Opcode Table

| Hex  | Mnemonic | Format | Description |
|------|----------|--------|-------------|
| 0x00 | `nop`      | N      | No operation |
| 0x01 | `iadd`     | RRR    | R[dst] = R[lhs] + R[rhs] |
| 0x02 | `isub`     | RRR    | R[dst] = R[lhs] - R[rhs] |
| 0x03 | `imul`     | RRR    | R[dst] = R[lhs] * R[rhs] |
| 0x04 | `idiv`     | RRR    | R[dst] = R[lhs] / R[rhs] |
| 0x05 | `imod`     | RRR    | R[dst] = R[lhs] % R[rhs] |
| 0x06 | `iand`     | RRR    | R[dst] = R[lhs] & R[rhs] |
| 0x07 | `ior`      | RRR    | R[dst] = R[lhs] \| R[rhs] |
| 0x08 | `ixor`     | RRR    | R[dst] = R[lhs] ^ R[rhs] |
| 0x09 | `inot`     | RR     | R[dst] = ~R[src] |
| 0x0A | `ishl`     | RRS    | R[dst] = R[src] << amt |
| 0x0B | `ishr`     | RRS    | R[dst] = R[src] >> amt |
| 0x0C | `ildi`     | RI     | R[dst] = sign_extend(imm16) |
| 0x0D | `ildm`     | RA     | R[dst] = CMEM[addr] |
| 0x0E | `istr`     | RA     | CMEM[addr] = R[src] |
| 0x0F | `ieq`      | RRR    | R[dst] = (R[lhs] == R[rhs]) ? 1 : 0 |
| 0x10 | `ilt`      | RRR    | R[dst] = (R[lhs] < R[rhs]) ? 1 : 0 |
| 0x11 | `igt`      | RRR    | R[dst] = (R[lhs] > R[rhs]) ? 1 : 0 |
| 0x12 | `fadd`     | RRR    | F[dst] = F[lhs] + F[rhs] |
| 0x13 | `fsub`     | RRR    | F[dst] = F[lhs] - F[rhs] |
| 0x14 | `fmul`     | RRR    | F[dst] = F[lhs] * F[rhs] |
| 0x15 | `fdiv`     | RRR    | F[dst] = F[lhs] / F[rhs]; a zero divisor is a `DivisionByZero` error |
| 0x16 | `fldi`     | RI     | F[dst] = imm16 as f64 |
| 0x17 | `fldm`     | RA     | F[dst] = f64::from_bits(CMEM[addr]) |
| 0x18 | `fstr`     | RA     | CMEM[addr] = F[src].to_bits() |
| 0x19 | `feq`      | RRR    | R[dst] = (F[lhs] == F[rhs]) ? 1 : 0 |
| 0x1A | `flt`      | RRR    | R[dst] = (F[lhs] < F[rhs]) ? 1 : 0 |
| 0x1B | `fgt`      | RRR    | R[dst] = (F[lhs] > F[rhs]) ? 1 : 0 |
| 0x1C | `zadd`     | RRR    | Z[dst] = Z[lhs] + Z[rhs] |
| 0x1D | `zsub`     | RRR    | Z[dst] = Z[lhs] - Z[rhs] |
| 0x1E | `zmul`     | RRR    | Z[dst] = Z[lhs] * Z[rhs] |
| 0x1F | `zdiv`     | RRR    | Z[dst] = Z[lhs] / Z[rhs]; a zero divisor is a `DivisionByZero` error |
| 0x20 | `zldi`     | ZI     | Z[dst] = (re, im) as complex |
| 0x21 | `zldm`     | RA     | Z[dst] = complex from CMEM[addr..addr+1] |
| 0x22 | `zstr`     | RA     | CMEM[addr..addr+1] = Z[src] |
| 0x23 | `cvtif`    | RR     | F[dst] = R[src] as f64 |
| 0x24 | `cvtfi`    | RR     | R[dst] = F[src] as i64 |
| 0x25 | `cvtfz`    | RR     | Z[dst] = (F[src], 0.0) |
| 0x26 | `cvtzf`    | RR     | F[dst] = Z[src].real |
| 0x27 | `jmp`      | J      | PC = addr24 |
| 0x28 | `jif`      | JR     | if R[pred] != 0: PC = addr16 |
| 0x29 | `call`     | J      | push PC+1; PC = addr24 |
| 0x2A | `ret`      | N      | PC = pop(); halt if empty |
| 0x2B | `halt`     | N      | Set trap_halt |
| 0x2C | `label`    | L      | Pseudo: label_id marker |
| 0x2D | `reti`     | N      | Pop saved PC, clear maskable traps, resume |
| 0x2E | `setiv`    | JR     | Register handler for trap_id at label |
| 0x2F | `ecall`    | RR     | Host procedure call, proc (0-10) in the dst field; see [printing.md](printing.md) |
| 0x30 | `qprep`    | QP     | Q[dst] = new_state(dist_id) |
| 0x31 | `qkernel`  | Q      | Q[dst] = kernel(Q[src], R[c0], R[c1]); `diag`/`perm` with a range: R[c2] = first qubit |
| 0x32 | `qobserve` | QO_EXT | H[dst] = observe(Q[src], mode, ctx0, ctx1); destructive |
| 0x33 | `qload`    | QS     | Teleport QMEM[addr] into Q[dst]; QMEM[addr] consumed; costs one Bell pair |
| 0x34 | `qstore`   | QS     | Teleport Q[src] into QMEM[addr]; Q[src] consumed; costs one Bell pair |
| 0x35 | `ildx`     | RR     | R[dst] = CMEM[R[addr_reg]] |
| 0x36 | `istrx`    | RR     | CMEM[R[addr_reg]] = R[src] |
| 0x37 | `fldx`     | RR     | F[dst] = f64::from_bits(CMEM[R[addr_reg]]) |
| 0x38 | `hfork`    | N      | Spawn N-1 worker threads (SPMD); requires no live Q register (Q state is thread-local); creates SharedMemory, ThreadBarrier |
| 0x39 | `hmerge`   | N      | Requires no live Q register (nor QMEM state, in workers); join all worker threads; write back shared memory |
| 0x3A | `jmpf`   | JR     | if PSW.flag: PC = addr16 |
| 0x3B | `hreduce`  | HR     | dst = reduce(H[src], func) |
| 0x3C | `fstrx`    | RR     | CMEM[R[addr_reg]] = F[src].to_bits() |
| 0x3D | `zldx`     | RR     | Z[dst] from CMEM[R[addr_reg]]..+1 |
| 0x3E | `zstrx`    | RR     | CMEM[R[addr_reg]]..+1 = Z[src] |
| 0x40 | RESERVED | —      | Reserved |
| 0x41 | `qkernelf` | Q      | Q[dst] = kernel(Q[src], F[fctx0], F[fctx1]) |
| 0x42 | `qkernelz` | Q      | Q[dst] = kernel(Q[src], Z[zctx0], Z[zctx1]) |
| 0x43 | `qprepr`   | QR     | Q[dst] = new_state(R[dist_reg]) |
| 0x44 | `qencode`  | QE     | Q[dst] = from_amplitudes(regs[base..+count]) |
| 0x45 | `qhadm`    | QMK    | Apply H to qubits per R[mask] bitmask |
| 0x46 | `qflip`    | QMK    | Apply X to qubits per R[mask] bitmask |
| 0x47 | `qphase`   | QMK    | Apply Z to qubits per R[mask] bitmask |
| 0x48 | `qcnot`    | Q2Q    | Q[dst] = CNOT(Q[src], ctrl=R[ctrl_reg], tgt=R[tgt_reg]) |
| 0x49 | `qrot`     | QROT_FMT | Q[dst] = R_axis(F[angle_freg])(Q[src], qubit=R[qubit_reg]) |
| 0x4A | `qmeas`    | QMEAS_FMT | R[dst] = measure_qubit(Q[src], qubit=R[qubit_reg]); non-destructive |
| 0x4B | `qtensor`  | QTT    | Q[dst] = Q[src0] tensor Q[src1]; both sources consumed |
| 0x4C | `qcustom`  | QCU    | Q[dst] = U * Q[src] * U†; U from CMEM[R[base_addr_reg]], dim=R[dim_reg] |
| 0x4D | `qcz`      | Q2Q    | Q[dst] = CZ(Q[src], ctrl=R[ctrl_reg], tgt=R[tgt_reg]) |
| 0x4E | `qswap`    | Q2Q    | Q[dst] = SWAP(Q[src], a=R[qubit_a_reg], b=R[qubit_b_reg]) |
| 0x4F | `qmixed`   | QMX    | Q[dst] = sum_i w_i |psi_i><psi_i|; data in CMEM[R[base]], count=R[count] |
| 0x50 | `qmeasp`   | QMEAS_FMT | R[dst] = parity of the qubits R[mask_reg] selects (0 even, ZF set); Q[src] keeps the projected state; non-destructive |
| 0x51 | `qprepn`   | QPN    | Q[dst] = new_state(dist, num_qubits=R[qubit_count_reg]) |
| 0x52 | `fsin`     | RR     | F[dst] = sin(F[src]) |
| 0x53 | `fcos`     | RR     | F[dst] = cos(F[src]) |
| 0x54 | `fatan2`   | RRR    | F[dst] = atan2(F[lhs], F[rhs]) (lhs=y, rhs=x) |
| 0x55 | `fsqrt`    | RR     | F[dst] = sqrt(F[src]); traps if F[src] < 0 |
| 0x56 | `qptrace`  | QPT    | Q[dst] = Tr_B(Q[src]); num_qubits_a=R[reg]; Q[src] consumed unless dst = src |
| 0x57 | `qreset`   | QRS    | Q[dst] = reset_qubit(Q[src], qubit=R[qubit_reg]); the qubit is \|0\>; Q[src] consumed unless dst = src |
| 0x58 | `iqcfg`    | RR     | R[dst] = configured qubit count (0, and the arithmetic trap, if it is 0 or above the backend's maximum) |
| 0x59 | `iccfg`    | RR     | R[dst] = configured thread count |
| 0x5A | `itid`     | RR     | R[dst] = current thread index (0-based) |
| 0x5B | `hatms`    | N      | Atomic section start: full barrier, then each thread in turn (ID order) |
| 0x5C | `hatme`    | N      | Atomic section end: next thread's turn; the last commits the snapshot; barrier resume |
| 0x5D | `qpreps`   | QPS    | Product state on qubits 0..count of Q[dst] from amplitude pairs Z[z_start + 2i], Z[z_start + 2i + 1] (z0-z7) |
| 0x5E | `qprepsm`  | QPSM   | Product state on R[count_reg] qubits of Q[dst] from four CMEM cells per qubit at R[base_reg] + 4i |
| 0x5F | `qinfo`    | QINFO_FMT | R[dst] = tracked structure of Q[src] by sel (block of qubit R[arg_reg], known qubits, their values, the Pauli frame's x or z bits); ZF/NF updated; Q[src] unchanged |
| 0x60 | `iinc`     | RR     | R[dst] = R[src] + 1; ZF/NF/OF updated |
| 0x61 | `idec`     | RR     | R[dst] = R[src] - 1; ZF/NF/OF updated |
| 0x62 | `imov`     | RR     | R[dst] = R[src]; ZF/NF updated, OF cleared |
| 0x63 | `fmov`     | RR     | F[dst] = F[src]; no PSW update |
| 0x64 | `zmov`     | RR     | Z[dst] = Z[src]; no PSW update |
| 0x65 | `qxch`     | `q2`     | Swap Q-file handles between Q[qa] and Q[qb]; zero-cost, no gates emitted; self-swap (qa==qb) encodes as `nop` |
| 0x66 | `icmp`     | RRR    | PSW ← flags(R[ra] - R[rb]); ZF/NF/OF updated; no destination written |
| 0x67 | `icmpi`    | RI     | PSW ← flags(R[ra] - sign_extend(imm16)); ZF/NF/OF updated; no destination written |
| 0x68 | `jmpfn`    | JR     | if !PSW.flag[pred]: PC = addr16 |
| 0x69 | `jgt`      | J      | if ZF=0 AND NF==OF: PC = addr24 (signed greater-than) |
| 0x6A | `jle`      | J      | if ZF=1 OR NF!=OF: PC = addr24 (signed less-or-equal) |
| 0x6B | `qinfof`   | QINFOF_FMT | F[dst] = the selected decoherence monitor's reading on Q[src]; no PSW update |
| 0x6C | `qframe`   | QFRAME_FMT | Q[src]'s Pauli frame ^= (x: R[x_reg], z: R[z_reg]); the state is unchanged; no PSW update |

Unassigned: 0x3F, 0x6D-0xFF.

## 4. Distribution IDs (`qprep` / `qprepr` / `qprepn` dist field)

| ID | Name    | Description |
|----|---------|-------------|
| 0  | `zero`  | Delta distribution at \|0\> |
| 1  | `unif`  | Equal probability over all basis states (also `uniform`) |
| 2  | `bell`  | Bell pair on qubits 0 and 1: P(00...0) = P(110...0) = 0.5 |
| 3  | `ghzs`  | GHZ state: P(0000) = P(1111) = 0.5 (also `ghz`) |

## 5. Kernel IDs (`qkernel` / `qkernelf` / `qkernelz` kernel field)

In source text, the kernel is identified by its four-letter mnemonic as the
first operand (e.g., `qkernel entg, q1, q0, r0, r1`). The assembler encodes
the mnemonic to the 5-bit numeric ID in the `kern` field.

| ID | Name             | Mnemonic | Description |
|----|------------------|----------|-------------|
| 0  | init             | `unit` | Re-initialize to uniform superposition |
| 1  | entangle         | `entg` | CNOT with control qubit 0 and target qubit 1 |
| 2  | fourier          | `qfft` | Quantum Fourier Transform on R[ctx1] qubits from R[ctx0] (0: to the end) |
| 3  | diffuse          | `diff` | Grover diffusion operator (inversion about the mean) |
| 4  | grover_iter      | `grov` | Oracle phase-flip + diffusion step |
| 5  | rotate           | `drot` | Diagonal rotation: U[k][k] = exp(i * theta * k) |
| 6  | phase_shift      | `phsh` | Phase shift: U[k][k] = exp(i * |z| * k) |
| 7  | fourier_inv      | `qift` | Inverse Quantum Fourier Transform, on a range as `qfft` |
| 8  | controlled_u     | `ctlu` | Controlled-U: apply sub-kernel conditioned on control qubit |
| 9  | diagonal_unitary | `diag` | Arbitrary diagonal unitary from CMEM complex pairs; with a range, on the k qubits from R[c2], R[c1] = 2^k |
| 10 | permutation      | `perm` | Basis-state permutation from CMEM table; with a range, on the k qubits from R[c2], R[c1] = 2^k |

## 6. PSW Flag IDs (`jmpf` flag field)

`jmpf` and `jmpfn` use flag name syntax in source text: `jmpf ef, label`.
The assembler maps each name to its numeric ID for the binary `pred` field.
SF, EF, and IF are intent-based flags: each quantum operation sets them by
what it does (see [isa.md](isa.md) §4.3), not by inspecting the state.

| ID | Name | Description |
|----|------|-------------|
| 0  | ZF   | Zero flag |
| 1  | NF   | Negative flag |
| 2  | OF   | Overflow flag |
| 3  | PF   | Predicate flag |
| 4  | QF   | Quantum section active (from a preparation to its `qobserve`) |
| 5  | SF   | Superposition intended by the last quantum operation |
| 6  | EF   | Entanglement intended by the last quantum operation |
| 7  | HF   | Hybrid mode: set by `hfork` and `hmerge`, never cleared |
| 8  | DF   | Decohered: a measurement or a mixed state; cleared by a preparation |
| 9  | CF   | Collapsed: a measurement result is in a register; cleared by `hreduce` and later quantum operations |
| 10 | FK   | Forked: set by `hfork`, cleared by `hmerge` |
| 11 | MG   | Merged: set by `hmerge`, cleared by `hfork` |
| 12 | IF   | Interference intended by the last quantum operation |
| 13 | AF   | Atomic section active (set on a thread during its turn between `hatms` and `hatme`) |
| 14 | NW   | Normalization warning: set by `qpreps`/`qprepsm` when auto-correction was applied; sticky until `qprep`, `qprepr` or `qprepn` |

## 7. Reduction Function IDs (`hreduce` func field)

`hreduce` uses mnemonic-first syntax: `hreduce mnem, h_src, r/f/z_dst`
(e.g., `hreduce argmx, h0, r2`). The assembler maps each five-letter mnemonic
to its numeric ID for the binary `func` field.

| ID | Name      | Mnemonic | Output File | Description |
|----|-----------|----------|-------------|-------------|
| 0  | round     | `round` | R (i64) | Round to nearest integer |
| 1  | floor     | `floor` | R (i64) | Floor toward negative infinity |
| 2  | ceil      | `ceili` | R (i64) | Ceiling toward positive infinity |
| 3  | trunc     | `trunc` | R (i64) | Truncate toward zero |
| 4  | abs       | `absol` | R (i64) | Absolute value |
| 5  | negate    | `negat` | R (i64) | Negate |
| 6  | magnitude | `magni` | F (f64) | Complex magnitude: sqrt(re^2 + im^2) |
| 7  | phase     | `phase` | F (f64) | Complex phase: atan2(im, re) |
| 8  | real      | `realp` | F (f64) | Real part of complex |
| 9  | imag      | `imagp` | F (f64) | Imaginary part of complex |
| 10 | mean      | `meant` | F (f64) | Distribution mean |
| 11 | mode      | `modev` | R (i64) | Distribution mode (most probable value) |
| 12 | argmax    | `argmx` | R (i64) | Index of most probable state |
| 13 | variance  | `varnc` | F (f64) | Distribution variance |
| 14 | conj_z    | `conjz` | Z (f64,f64) | Complex conjugate: (re, -im) |
| 15 | negate_z  | `negtz` | Z (f64,f64) | Complex negation: (-re, -im) |
| 16 | expect    | `expct` | F (f64) | Expectation value: sum_k eigenvalue_k * p_k; eigenvalue_k (f64 bits) in CMEM[R[dst] + k], R[dst] being the R register numbered like the F destination |

Output register file depends on the function ID:
- IDs 0-5: result written to integer register file (R).
- IDs 6-10, 13, 16: result written to float register file (F).
- IDs 11-12: result written to integer register file (R).
- IDs 14-15: result written to complex register file (Z).

The complex functions (6-9, 14 and 15) take a Float H value x as the
complex number x + 0i: no instruction puts a complex value in an H
register. Any other H value is a type error.

## 8. Observation Mode IDs (`qobserve` mode field)

| ID | Name | Output Type | Description |
|----|------|-------------|-------------|
| 0  | `dist` | Dist(Vec<(u64,f64)>) | Full diagonal distribution (DeviceDist on the wgpu engine) |
| 1  | `prob` | Float(f64) | Single probability at R[ctx0] |
| 2  | —      | —          | Reserved: a mode 2 word does not decode |
| 3  | `sample` | Int(i64) | One basis-state index drawn from the distribution |

## 9. File Selector IDs (`qencode` file_sel field)

The source text gives the selector as its number.

| ID | Register File | Conversion |
|----|---------------|------------|
| 0  | R (integer)   | (val as f64, 0.0) |
| 1  | F (float)     | (val, 0.0) |
| 2  | Z (complex)   | (re, im) used directly |

## 10. Rotation Axis IDs (`qrot` axis field)

| ID | Name | Description |
|----|------|-------------|
| 0  | X    | Rotation about X axis: Rx(theta) |
| 1  | Y    | Rotation about Y axis: Ry(theta) |
| 2  | Z    | Rotation about Z axis: Rz(theta) |

## 11. Trap IDs (`setiv` trap_id field)

| ID | Name          | Description |
|----|---------------|-------------|
| 0  | arithmetic    | Arithmetic fault: `idiv`/`imod` by zero, or of -2^63 by -1; `fsqrt` of a negative; `iqcfg` with no valid qubit count |
| 1  | quantum_error | Quantum fidelity violation |
| 2  | sync_failure  | Synchronization failure (reserved: no instruction raises it; failed synchronization is an error) |

## 12. `qmixed` CMEM Layout

`qmixed` reads statevector/weight entries from CMEM starting at `R[base_addr_reg]`.
Each entry occupies `2 + 2*dim` consecutive CMEM cells:

```
CMEM[base + 0]        : weight (f64 bits, interpreted as float)
CMEM[base + 1]        : dim (u64 bits, statevector length = 2^num_qubits)
CMEM[base + 2]        : re(amplitude[0]) (f64 bits)
CMEM[base + 3]        : im(amplitude[0]) (f64 bits)
...
CMEM[base + 2 + 2*k]  : re(amplitude[k])
CMEM[base + 3 + 2*k]  : im(amplitude[k])
```

Entries are read consecutively for `R[count_reg]` statevectors. The resulting
density matrix is rho = sum_i w_i |psi_i><psi_i|, renormalized so Tr(rho) = 1.

`R[count_reg]` must be 1..=262144 (a quarter of CMEM) and each `dim` at least
1, and all entries must fit in CMEM (2^20 cells, counted from the base);
otherwise `qmixed`
fails with an error naming it.
