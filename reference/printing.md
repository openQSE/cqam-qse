# CQAM Printing Reference: the `ecall` Procedures

## Overview

The `ecall` instruction calls a host procedure, by its name or its number.  Most
print: text from memory, registers, histograms, arrays.  Two dump state for
debugging, and `exit` ends the program with a status.  None pushes the call stack:
execution resumes at PC+1, unless the procedure ends the thread.

The full set of `ecall` procedure IDs is:

| ID | Name          | Description                                          |
|----|---------------|------------------------------------------------------|
|  0 | `print_int`   | Print `r0` as a signed decimal integer, with newline   |
|  1 | `print_float` | Print `f0` in Rust's `{}` form, with newline           |
|  2 | `print_str`   | Print a formatted string from CMEM                  |
|  3 | `print_char`  | Print the Unicode character `r0` (no newline); one that is not an error |
|  4 | `dump_regs`   | Dump the registers and flags in use to stderr (debug) |
|  5 | `print_hist`  | Display the contents of an H register               |
|  6 | `print_cmpx`  | Print Z[r0] as a complex number in `a + ib` form    |
|  7 | `exit`        | End the program as `halt` does, with exit status `r0` (0–255) |
|  8 | `eprint_str`  | `print_str`, to stderr                              |
|  9 | `dump_state`  | Dump the state in Q[r0] to stderr (debug, simulator only) |
| 10 | `print_array` | Print an array from CMEM as `[a, b, c]`, with newline |

`print_str` and `eprint_str`, `print_hist` and `print_cmpx` have sections of their own
below; the others are under [Other Procedures](#other-procedures).

## Where Output Goes

Each procedure writes to stdout, or to stderr where the table says so (`eprint_str`,
`dump_regs`, `dump_state`).  `print_str`, `eprint_str`, `print_char` and `print_cmpx`
add no newline (a string ends a line only with a `\n` of its own); the others end
their output with one.

### Parallel Regions

Between `hfork` and `hmerge`, what each thread prints waits in a buffer of its own.
Thread 0 writes them when it reaches `hmerge`, thread 0's first, then thread 1's, and
so on, so a parallel program prints the same text on every run, its lines never
interleaved.  When the run ends inside the region (a `halt`, an error, or a worker's
error at `hmerge`), what the threads printed is written before the run's reports and
its error.  The region prints nothing until it ends; a long region that should show
its progress prints it before `hfork` or after `hmerge`.  The debugger's output pane
follows the same rule.

### JSON Lines Output

`cqam-run --output jsonl` writes each `ecall`'s output as a JSON object on a line of
stdout, whatever its stream, for a program that reads another's results; its own
reports (`--print-final-state`, `--resources`, ...) go to stderr.  An object holds the
call's `cycle` (counting from 1, as `dump_regs` names outcomes), its `thread`, its
`proc`, the `stream` the text is for, and the `text`.  `print_hist` adds `hist`, an
object for each register it printed: a distribution's `probabilities` (`exact` unless
measured on a QPU, then with the `shots` they came from), a histogram's `shots` and
`counts`, each as `[state, value]` pairs in state order, a `sample`, or a `float`:

```
{"cycle":12,"thread":0,"proc":"print_str","stream":"stdout","text":"x=5\n"}
{"cycle":15,"thread":0,"proc":"print_hist","stream":"stdout","text":"H0 (1000 shots, 2 outcomes):\n...","hist":[{"h":0,"shots":1000,"counts":[[0,507],[3,493]]}]}
```

A parallel region's records come in thread order, as its text does.

---

## `ecall print_str` (ProcId 2)

`ecall eprint_str` (ProcId 8) takes the same registers and format string and writes
to stderr: a diagnostic or a failed check stays out of the output a script reads.

### Purpose

Reads the `r1` cells of classical memory (CMEM) from the address in `r0` as the
bytes of a UTF-8 format string, processes format specifiers, and writes the result
to stdout without appending a newline unless `\n` appears in the string itself.
The NUL the assembler ends a string with plays no part: `r1` says how many cells
to read.

### Register Convention

| Register | Role                                                                           |
|----------|--------------------------------------------------------------------------------|
| `r0`       | CMEM base address of the format string                                         |
| `r1`       | Length in cells (the UTF-8 bytes `@label.strlen` counts), **excluding** the NUL |
| `r2`, `r3`, `r4`, ... | Integer arguments, consumed left-to-right for each `%d`, `%b`, `%x`, `%s` and `.*` |
| `f1`, `f2`, `f3`, ... | Float arguments, consumed left-to-right for each `%f`, `%e` and `%g` |
| `z0`, `z1`, `z2`, ... | Complex arguments, consumed left-to-right for each `%c` and `%z` |

Note that integer arguments begin at `r2` (`r0` and `r1` are reserved for the address and
length), float arguments begin at `f1` (`f0` is not consumed), and complex arguments begin
at `z0`.

The string must lie within CMEM: `r0` ≥ 0 and `r0 + r1` ≤ 2^20 (1048576). A negative length, or a
string that would run past the end of CMEM, returns `CqamError::TypeMismatch` and
terminates execution.

### Format Specifiers

| Specifier | Source register  | Output                                           |
|-----------|------------------|--------------------------------------------------|
| `%d`      | Next `r` register, from `r2` | Signed decimal integer from the R-file |
| `%f`      | Next `f` register, from `f1` | Floating-point number from the F-file  |
| `%c`      | Next `z` register, from `z0` | Complex number from the Z-file in `a + ib` / `a - ib` form |
| `%.Nf`    | Next `f` register | The float with N digits after the point (N: one or two digits) |
| `%.Nc`    | Next `z` register | The complex number, each part with N digits after the point |
| `%z`, `%.Nz` | Next `z` register | The same as `%c` and `%.Nc` (in C, `%c` prints a character) |
| `%b`      | Next `r` register | The integer in binary, at least the qubit count's digits: `101` |
| `%x`      | Next `r` register | The integer in hex: `ff` |
| `%.Nb`, `%.Nx` | Next `r` register | At least N digits: `%.4b` of 5 is `0101` |
| `%.*b`, `%.*f`, ... | Next two `r` registers, or one and the next of the conversion's file | The precision is the first integer argument's value, 0–99 |
| `%s`      | Next `r` register | The NUL-terminated string at the CMEM address it holds |
| `%.Ns`    | Next `r` register | At most N characters of it |
| `%#s`     | Next `r` register | The string, each byte that is not UTF-8 as `\xNN`, a backslash as `\\` |
| `%e`      | Next `f` register | The float with an exponent: `2.5e-7` |
| `%g`      | Next `f` register | Fixed point, or with an exponent when that is shorter |
| `%.Ne`    | Next `f` register | N digits after the mantissa's point: `%.3e` of 2.5e-7 is `2.500e-7` |
| `%.Ng`    | Next `f` register | N significant digits |
| `%{rN}`, `%{fN}`, `%{zN}` | The register named | As `%d`, `%f` and `%c` print it; no cursor moves |
| `%{fN:.P}`, `%{zN:.P}` | The register named | With P digits after the point |
| `%{rN:d}`, `%{fN:e}`, `%{zN:.3g}` | The register named | With the conversion named, which must suit the register's file |
| `%%`      | _(none)_         | Literal `%` character                            |
| Any other `%` | _(none)_   | An error, except a `%` that ends the string, which prints as it is |

`%d`, `%f` and `%c` use Rust's default `{}` format, which for an `f64` is the
shortest representation that reads back as the same value: a probability
computed as 0.125 may print as `0.12499999999999997`. A precision rounds it:
`%.3f` prints `0.125`. A value that rounds to zero prints without a minus sign
(`%.2f` of -0.001 is `0.00`, and `%.2c` of 1 - i0.001 is `1.00 + i0.00`).
`%.f` (no digits) is an unknown specifier.

`%f` never switches to an exponent: 1e-300 prints as 302 characters, and `%.4f`
prints 2.5e-7 as `0.0000`.  `%e` writes a mantissa and an exponent as Rust does:
`2.5e-7`, `1e-300`, and `%.2e` of 12345.678 is `1.23e4` (no `+` and no leading zeros
in the exponent, unlike C).  `%g` follows C's rule: with a precision P it rounds to P
significant digits and takes the exponent form when the exponent is below -4 or at
least P, dropping the zeros that end a fraction (`%.3g` of 0.00012345 is `0.000123`,
of 1234567 is `1.23e6`); without one it prints the shortest exact digits, with an
exponent below 1e-4 and from 1e16 up.  Neither prints a minus sign on a value that
rounds to zero.

An unknown specifier (`%q`, `%.4d`, `50% off`) returns `CqamError::TypeMismatch`
and terminates execution: write a literal `%` as `%%`.

### Argument Cursor Rules

Integer arguments use a cursor that starts at register index 2 and advances by 1
with each `%d`, `%b`, `%x`, `%s` and `.*` encountered.  Float arguments use a separate cursor that starts at
register index 1 and advances by 1 with each `%f`, `%e` and `%g` encountered.  Complex
arguments use a third independent cursor that starts at register index 0 and
advances by 1 with each `%c` and `%z` encountered.  A braced specifier moves none.  All three cursors advance independently; mixing
specifiers in the same format string interleaves each register file correctly.

Each file has 16 registers, so a string prints at most 14 integers (`r2`–`r15`),
15 floats (`f1`–`f15`) and 16 complex numbers (`z0`–`z15`).  A specifier past the
file's end (a 15th `%d` would print `r16`) returns `CqamError::TypeMismatch` and
terminates execution.

### Width, Alignment and Sign

Between the `%` and the precision come flags and a width, as in C: `%[flags][width][.precision]conversion`.

| Part | Effect | Example |
|------|--------|---------|
| width (one or two digits) | Pads the value with spaces on the left to that many characters | `%5d` of 42 is `   42` |
| `-` | Pads on the right instead: the value aligns left | `%-5d` of 42 is `42   ` |
| `0` | Pads with zeros after the sign (one number only: not `%c`) | `%05d` of -42 is `-0042`, `%08.3f` of -3.14159 is `-003.142` |
| `+` | Signs positive numbers and zeros too | `%+.2f` of 2.5 is `+2.50`, of -0.001 is `+0.00` |
| `#` | The alternate form: `%s` only (see [Strings](#strings)) | `%#s` of the bytes `q`, 0xF1, `b` is `q\xF1b` |

A value wider than its width prints whole.  A complex number pads as a whole, and `+`
signs its real part.  The width counts characters, not bytes.  In braces the flags and
width come after the colon: `%{r7:6}`, `%{f3:-9.4}`, `%{z0:+.1}`.

### Binary and Hex

`%b` prints an integer in binary with at least as many digits as the program's
qubit count (`--qubits`, `#! qubits`), qubit 0 the leftmost, as `print_hist` labels
outcomes: with 3 qubits, `|%b>` of 5 is `|101>`.  `%x` prints it in hex.  A precision
is the fewest digits (`%.4b` of 5 is `0101`, `%.2x` of 10 is `0a`); a value that
needs more prints them all.  A negative integer prints its 64 bits, two's
complement.  Neither takes `+`.

A precision `.*` takes its value from the next integer argument, as C's does, before
the value itself: `%.*b` prints `r3` with `r2` digits, for a bit string whose length
the program computes.  In braces, `.*` also takes the next integer argument:
`%{r9:.*b}`.  The value must be 0–99.

### Strings

`%s` prints the string at the CMEM address its integer argument holds, up to the
first NUL (every `.ascii` string ends with one), as UTF-8 and without reading
specifiers in it.  A precision is the most characters it prints, a width pads it, and
`-` aligns it left.  It spares a program the copies of a message that differ in one
word:

```
.data
verdict_fmt:
    .ascii "check: %s\n"
ok_word:
    .ascii "ok"
failed_word:
    .ascii "failed"
.code
    ...
    ildi r2, @failed_word
    jif r9, report
    ildi r2, @ok_word
report:
    ildi r0, @verdict_fmt
    ildi r1, @verdict_fmt.strlen
    ecall print_str
```

An address outside CMEM, a string with no NUL before CMEM's end, a cell that is not a
byte, or bytes that are not UTF-8 return `CqamError::TypeMismatch` and terminate
execution.  The string's cells count, as the format string's do, toward what the
call owes a mid-circuit outcome (its measurement tag).

Bytes that are not UTF-8 are a bug in a format string, but not always in what `%s`
prints: a string decoded from measurements on a noisy QPU can hold any byte.  `%#s`
prints such a string whole, each byte that is not part of valid UTF-8 as `\xNN`
(two uppercase hex digits) and the rest as text, as `%s` would:

```
.data
fmt:
    .ascii "Bob read \"%#s\"\n"
received:
    .i64 113, 241, 98, 105, 116, 0   # "q", 0xF1 (a flipped bit), "bit", NUL
.code
    ildi r2, @received
    ildi r0, @fmt
    ildi r1, @fmt.strlen
    ecall print_str                   # Bob read "q\xF1bit"
```

A backslash prints as `\\`, so an escape cannot be mistaken for text: the four
characters `\x41` print as `\\x41`, the byte 0x41 as `A`.  A precision counts an
escape, or a doubled backslash, as one character and never cuts one (`%#.2s` of
that string is `q\xF1`); a width counts the characters printed.  A cell outside 0–255
is still an error: it is not a byte.  In braces the `#` comes after the colon, with
the other flags: `%{r4:#s}`, `%{r4:-#12.3s}`.  No other conversion takes `#`.

### Naming the Register

A specifier can name its register in braces instead of taking a cursor's:
`%{r7}` prints `r7` as `%d` would, `%{f3:.4}` prints `f3` with four digits after the
point, and `%{z0:c}` prints `z0` as `%c`.  After the colon come a precision and a
conversion letter, both optional; the conversion must suit the register's file (`d`
for `r`; `f`, `e` or `g` for `f`; `c`, `f`, `e` or `g` for `z`, each part printed so),
and is `d`, `f` or `c` when the string names none.  A
braced specifier moves no cursor, so one string can use both: `"%d of %{r9}"`
prints `r2`, then `r9`.  The register's letter may be either case, and its number
is 0–15.  Anything else in braces is an unknown specifier.

Naming registers spares the moves into `r2`, `f1`, ... before a call:

```
.data
progress:
    .ascii "step %{r6} of %{r12}: energy %{f9:.6}\n"
.code
    ...
    ildi r0, @progress
    ildi r1, @progress.strlen
    ecall print_str
```

### String Storage in CMEM

Strings are declared with `.ascii` in the `.data` section.  The assembler stores
the string's UTF-8 encoding a byte to a CMEM cell (one i64 word): an ASCII
character takes one cell, `é` and `ψ` two, `⟩` three.  It appends a NUL byte
(value 0) as the final cell.  The `@label` pseudo-expression resolves to the
base CMEM address of the string.  The `@label.len` pseudo-expression resolves to the
total number of cells including the NUL terminator, and `@label.strlen` to the
number of cells before the NUL.

The length to pass in `r1` is `@label.strlen`:

```
ildi r0, @banner
ildi r1, @banner.strlen
ecall print_str
```

### Output

`print_str` writes to stdout and `eprint_str` to stderr, adding no newline: a line
ends with a `\n` in the `.ascii` string.

### Complete Example

```
.data
    .org 1000
banner:
    .ascii "=== Quantum RNG ===\n"
result_fmt:
    .ascii "Samples: %d, mean: %f\n"

.code
    # Print banner (no arguments)
    ildi r0, @banner
    ildi r1, @banner.strlen
    ecall print_str

    # Print formatted result: r2 = sample count, f1 = mean
    ildi  r2, 100          # integer argument -> %d
    fldi  f1, 0            # float argument   -> %f (placeholder; set by program logic)
    ildi r0, @result_fmt
    ildi r1, @result_fmt.strlen
    ecall print_str
```

**Output:**
```
=== Quantum RNG ===
Samples: 100, mean: 0
```

### Using `%c` to Print Complex Values Inline

`%c` lets a format string embed a complex number without a separate `ecall print_cmpx`
call.  The output format is identical to `ecall print_cmpx`: `a + ib` when the
imaginary part is non-negative, `a - ib` when negative.

```
.data
amp:
    .c64 0.5j0.0               # the amplitude of |00> in a uniform 2-qubit state
    .org 1000
amp_fmt:
    .ascii "|00> amplitude: %c\n"

.code
    zldm z0, @amp              # %c prints z0

    ildi r0, @amp_fmt
    ildi r1, @amp_fmt.strlen
    ecall print_str

    halt
```

**Output:**
```
|00> amplitude: 0.5 + i0
```

Multiple `%c` specifiers consume `z0`, `z1`, `z2`, ... in order:

```
.ascii "a0=%c  a1=%c\n"
```

| Specifier occurrence | Source |
|----------------------|--------|
| First `%c`           | `z0`     |
| Second `%c`          | `z1`     |

### Multiple Specifiers of the Same Type

When more than one `%d` or `%f` appears, arguments are drawn from consecutive
registers.  Given:

```
.ascii "Results: samples=%d, sum=%d, mean=%f, sq_deviation=%f\n"
```

The executor maps:

| Specifier occurrence | Source  |
|----------------------|---------|
| First `%d`           | `r2`      |
| Second `%d`          | `r3`      |
| First `%f`           | `f1`      |
| Second `%f`          | `f2`      |

So before calling `ecall print_str`, load the arguments as:

```
    ildm r2, 103      # sample count
    ildm r3, 104      # sum
    fldm f1, 100      # mean
    fldm f2, 102      # squared deviation
```

### Edge Cases

**Zero-length string.** If `r1` = 0, nothing is printed.

**A length that counts the NUL.** The `r1` cells print whatever they hold, so a
length of `@label.len` prints the NUL too, a U+0000 control character.  Load `r1`
from `@label.strlen` rather than by hand.

**More specifiers than argument registers.** A specifier past its register file's
end stops the program with an error (see the cursor rules above); nothing is printed
for that call.

**A cell that is not a byte, or bytes that are not UTF-8.** A cell of the string
outside 0–255 (a program can store anything there), or bytes that do not decode as
UTF-8, return `CqamError::TypeMismatch` and terminate execution.  `.ascii` strings
always decode; a string a program builds must hold UTF-8 bytes, or print with `%#s`,
which escapes the bytes that are not.

**String outside CMEM.** A negative `r0` or `r1`, or a string running past the
last cell (2^20 - 1), returns `CqamError::TypeMismatch` and terminates execution; addresses are not
wrapped.  Loading `r0` and `r1` from `@label` and `@label.strlen` keeps the string
in range.

**Register pressure.** `ecall print_str` writes no register, but its arguments take
`r0`, `r1`, `r2`, ...: callers that keep loop counters or results there spill them
to CMEM with `istr` or `fstr` before setting the arguments, and reload them with
`ildm` or `fldm` afterward.

---

## `ecall print_hist` (ProcId 5)

### Purpose

Reads a hybrid register H[r0] and renders its contents to stdout as a formatted
table, bar chart, or summary, depending on the mode in `r1`.  The output is followed by
a newline.  This is the primary way to inspect measurement results produced by
`qobserve` and the per-shot histograms produced by running with `--shots N`.

### Register Convention

| Register | Role                                                                          |
|----------|-------------------------------------------------------------------------------|
| `r0`       | Hybrid register index to display (0–7)                                        |
| `r1`       | Display mode (0 = table, 1 = bar chart, 2 = sorted-by-state, 3 = top-K, 4 = standard errors, 5 = comparison) |
| `r2`       | Mode 3: the top-K count (≤ 0 means 5); mode 4: a shot count for a measured distribution (≤ 0: the QPU's); mode 5: the second H register |

`r0` must be in [0, 7].  Values outside this range return
`CqamError::TypeMismatch` and terminate execution.

### Display Modes

#### Mode 0 — Table (probability-descending order)

Prints all outcomes sorted from highest probability (or highest count, for `Hist`) to
lowest.  Each row shows the basis state as a zero-padded binary string of width
`num_qubits` (read from the runtime configuration), followed by the probability or
count.

```
H0 (exact, 8 outcomes):
  |000> : 0.125000
  |001> : 0.125000
  |010> : 0.125000
  ...
```

For shot histograms, each row shows the count and the percentage:

```
H0 (1024 shots, 8 outcomes):
  |000> :    132 ( 12.89%)
  |001> :    130 ( 12.70%)
  ...
```

#### Mode 1 — Bar Chart

Renders a visual horizontal bar for each outcome, scaled so the highest-probability
outcome fills exactly 50 block characters (`█`).  Each bar is padded to 50 columns
and followed by the percentage.

```
H1 (exact, 2 outcomes):
  |000> ██████████████████████████████████████████████████ 50.00%
  |111> ██████████████████████████████████████████████████ 50.00%
```

For shot histograms the bar is scaled against the highest count and percentages are
computed against `total_shots`.

#### Mode 2 — Sorted by State Index

Identical output format to mode 0, but rows are sorted numerically by basis state
index rather than by probability.  Useful when scanning across the full Hilbert space
in a predictable order.

```
H0 (exact, 8 outcomes):
  |000> : 0.125000
  |001> : 0.125000
  |010> : 0.125000
  |011> : 0.125000
  |100> : 0.125000
  |101> : 0.125000
  |110> : 0.125000
  |111> : 0.125000
```

#### Mode 3 — Top-K

Sorts by probability (or count) descending, then shows only the K highest outcomes,
where K = `r2` (defaulting to 5 if `r2` ≤ 0).  The header counts the outcomes the
value holds: a distribution holds only the outcomes with probability at least 1e-15,
a histogram only those observed.  If any are left out, a summary line reports how
many and their aggregate probability.

```
H0 (exact, top 3 of 8):
  |000> : 0.125000
  |001> : 0.125000
  |010> : 0.125000
  ... 5 more outcomes (62.50% total)
```

#### Mode 4 — Standard Errors

Each outcome's probability and its standard error sqrt(p(1 − p)/N), most probable
first: how far a frequency of N shots may be from the probability it estimates.  A
shot histogram holds its N.  A distribution measured on a QPU holds frequencies, and
the VM keeps the shots they came from: those the observation ran, which is the whole
budget (`--qpu-shots`) only when the estimates did not converge first, less any that
postselection discarded.  An `r2` above 0 gives another N instead; an `r2` of 0 or
below uses the QPU's.  An exact distribution's errors are 0.

```
H0 (1000 shots, 2 outcomes):
  |00> : 0.600000 ± 0.015492
  |11> : 0.400000 ± 0.015492
```

#### Mode 5 — Comparison

H[r0] and H[r2] side by side, by state: the first's probability, the second's, and
the second's minus the first's, then their total variation distance, half the sum of
the differences' sizes (0 for equal distributions, 1 for disjoint ones).  It measures
the gap between two runs of a program: the ideal tier against an emulated or a native
one, a noise profile against none.

```
H0 (exact) vs H1 (1000 shots), 3 outcomes:
  |00> : 0.500000  0.480000  -0.020000
  |01> : 0.000000  0.020000  +0.020000
  |11> : 0.500000  0.500000  +0.000000
  total variation distance: 0.020000
```

Both modes need distributions: an empty H register, a single sample or a float is an
error, as is an `r2` outside 0–7 in mode 5.

Any mode value not in {0, 1, 2, 3, 4, 5} falls through to the default branch, which
behaves identically to mode 0 (probability-descending table).

### HybridValue Handling

The display is determined by the concrete variant held in the register:

| HybridValue variant | Display produced                                                          |
|---------------------|---------------------------------------------------------------------------|
| `Empty`             | `H{n}: (empty)`                                                           |
| `Int(k)`            | `H{n}: \|{binary}> (single sample)` — binary width = `num_qubits`        |
| `Float(f)`          | `H{n}: {:.6}` — six decimal places                                        |
| `Dist(entries)`     | Full distribution table/bar/top-K per mode (from `qobserve dist`); the header says `exact`, or `measured` on a QPU backend, where the probabilities are frequencies of its shots |
| `Hist(histogram)`   | Shot-count table/bar/top-K per mode (`dist` or `sample` with `--shots N`) |
| `DeviceDist`        | A distribution held on the GPU (`--engine wgpu`): read back, then shown as `Dist` |

The mode and `r2` matter for distributions and histograms.  Modes 0–3 print the
other variants (`Empty`, `Int`, `Float`) as the table shows; modes 4 and 5 refuse
them.

**`Int` variant.** This is the result of `qobserve` with mode `sample`, which produces
a single projective measurement outcome.  It is displayed as a binary state label
rather than a number, because the value represents a computational basis state index.

**`Dist` variant.** This is the result of `qobserve` with mode `dist` (the default).
It holds the full diagonal of the density matrix as a vector of (state, probability)
pairs.  Probabilities are `f64` values in [0.0, 1.0] that should sum to 1.0.

**`Hist` variant.** This is produced when the program is run with `--shots N`.  In
this mode a `qobserve` in `dist` or `sample` mode performs N projective measurements
and accumulates integer counts; a `prob` observation stays an exact `Float`.
The histogram holds N and each outcome's count; a percentage is 100 × count / N.

### Binary State Labels

All state labels are zero-padded to the qubit count's binary digits.  The qubit count
is the program's, set by the `--qubits N` command-line flag, the `#! qubits N` pragma or the config file's `default_qubits`, in that order
of precedence.  A 3-qubit program labels states as `|000>`
through `|111>`; a 16-qubit program labels them as `|0000000000000000>` through
`|1111111111111111>`.  When an outcome needs more digits (a register that `qtensor`
made wider than the qubit count), every label of that table has as many as the
largest outcome: a 4-qubit `qtensor` result in a 3-qubit program is labelled `|0000>`
through `|1111>`.

### Complete Example — Uniform Superposition

```
#! qubits 3

.code
    qprep q0, unif
    qobserve h0, q0, dist, r0, r0

    # Mode 0: table, probability-descending
    ildi r0, 0
    ildi r1, 0
    ecall print_hist

    # Mode 1: bar chart
    ildi r0, 0
    ildi r1, 1
    ecall print_hist

    # Mode 2: sorted by state index
    ildi r0, 0
    ildi r1, 2
    ecall print_hist

    # Mode 3: top 3 outcomes
    ildi r0, 0
    ildi r1, 3
    ildi r2, 3
    ecall print_hist

    halt
```

### Complete Example — GHZ Top-K

After observing a 16-qubit GHZ state, only the two non-zero
entries are meaningful.  Mode 3 with K = 10 makes this explicit:

```
    qprep q0, ghzs
    qobserve h3, q0

    ildi r0, 3    # H register index
    ildi r1, 3    # Mode 3: top-K
    ildi r2, 10   # show at most 10
    ecall print_hist
```

**Output (16 qubits):**
```
H3 (exact, top 2 of 2):
  |0000000000000000> : 0.500000
  |1111111111111111> : 0.500000
```

### Complete Example — Single Sample

As in `examples/tour/qrng.cqam`: `qobserve` with mode `sample` stores an `Int` in `h0`, so
`print_hist` displays it as a single-sample state label:

```
    qobserve h0, q0, sample
    ildi r0, 0
    ildi r1, 0    # mode has no effect on Int variant
    ecall print_hist
```

**Output (8 qubits, example):**
```
H0: |10110011> (single sample)
```

### Edge Cases

**Empty register.** Printing an unwritten H register (e.g., `h7` before any write)
produces `H7: (empty)`.  No error is raised.

**`r2` ≤ 0 in mode 3.** An `r2` of 0 or below shows the top 5.  If `r2` is never written, its
zero-initialized value triggers the default.

**K larger than the number of outcomes.** If `r2` exceeds the number of outcomes
the value holds, all of them are shown and the "... N more" line is omitted.

**H register index out of range.** `r0` ≥ 8 returns `CqamError::TypeMismatch` and
terminates execution.  Values are not wrapped.

---

## `ecall print_cmpx` (ProcId 6)

### Purpose

Reads the complex number stored in Z-register Z[r0] and writes it to stdout in
human-readable algebraic notation.  The output has the form `a + ib` when the
imaginary part is non-negative and `a - ib` when it is negative, where `a` and `b`
are formatted using Rust's default `{}` display for `f64` (shortest exact
representation, no trailing zeros beyond what is needed for exactness).  No newline
is appended; callers that need a line break must follow the call with
`ecall print_char` or embed the newline in a subsequent `ecall print_str`.

### Register Convention

| Register | Role                                      |
|----------|-------------------------------------------|
| `r0`       | Z-register index to display (0–15)        |

No other registers are read.  `r0` must be in [0, 15]; the Z-register file has
sixteen slots indexed from 0.

### Output Format Specification

The output follows this rule, where `re` and `im` are the real and imaginary
components of the stored complex number:

| Condition   | Output template      | Example            |
|-------------|----------------------|--------------------|
| `im >= 0.0` | `{re} + i{im}`       | `3.14 + i2.72`     |
| `im < 0.0`  | `{re} - i{-im}`      | `3.14 - i2.72`     |

The sign of `re` is part of its default `f64` rendering and is printed as-is.
The letter `i` precedes the magnitude of the imaginary part in both cases; the sign
is conveyed by the operator (`+` or `-`) between the two terms.

When `im` is exactly `0.0` the condition `im >= 0.0` is true, so the output is
`{re} + i0`.  There is no special-case suppression of the imaginary term.

#### Selected examples

| Z-register value       | Output            |
|------------------------|-------------------|
| `3.14 + 2.72i`         | `3.14 + i2.72`    |
| `3.14 - 2.72i`         | `3.14 - i2.72`    |
| `3.14 + 0.0i`          | `3.14 + i0`       |
| `0.0 + 2.72i`          | `0 + i2.72`       |
| `0.0 + 0.0i`           | `0 + i0`          |
| `-3.14 + 2.72i`        | `-3.14 + i2.72`   |
| `-3.14 - 2.72i`        | `-3.14 - i2.72`   |
| `1e-10 - 1e-10i`       | `0.0000000001 - i0.0000000001` |

The last row illustrates that Rust's default `f64` display writes the shortest
decimal that round-trips, which for small values may be a long decimal string rather
than scientific notation.

### Complete Example

```
.data
amp:
    .c64 0.5j0.0           # the amplitude of |00> in a uniform 2-qubit state
    .org 1000
prefix:
    .ascii "amplitude = "
newline:
    .ascii "\n"

.code
    zldm z0, @amp          # z0 = 0.5 + 0i

    # Print the prefix
    ildi r0, @prefix
    ildi r1, @prefix.strlen
    ecall print_str

    # Print the complex amplitude
    ildi r0, 0             # Z-register index
    ecall print_cmpx

    # Print newline
    ildi r0, @newline
    ildi r1, @newline.strlen
    ecall print_str

    halt
```

**Output:**
```
amplitude = 0.5 + i0
```

### Notes on Edge Cases

**Zero imaginary part.** When `im == 0.0`, the output is `{re} + i0`, not just
`{re}`.  The imaginary term is always present.  Programs that need to suppress it
must test and branch before calling `ecall print_cmpx`.

**Zero real part.** When `re == 0.0`, Rust's `{}` format renders it as `0`, so the
output is `0 + i{im}` or `0 - i{im}`.

**Both parts zero.** Output is `0 + i0`.

**Negative real part.** The minus sign for `re` is part of its `{}` rendering and
appears before `re` in the output, e.g. `-1 + i0`.  The `+` or `-` between the terms
still reflects the sign of `im` only.

**No newline appended.** A newline appears only if the program prints one
afterward.

**Register clobbering.** `ecall print_cmpx` reads only `r0` and the Z-register it
names.  No registers are written.  `r0` is consumed as an argument and remains
unchanged after the call.

**Z-register index out of range.** If `r0` is negative or ≥ 16, the call returns
`CqamError::RegisterOutOfBounds` and execution terminates.

---

## Other Procedures

### `print_int`, `print_float` and `print_char` (0, 1, 3)

`print_int` prints `r0` in decimal and a newline; `print_float` prints `f0` in its
shortest exact form, as `%f` does, and a newline.  `print_char` prints the character
whose Unicode code point `r0` holds, with no newline; an `r0` that is none (negative,
a surrogate, past 0x10FFFF) returns `CqamError::TypeMismatch` and terminates
execution.

### `dump_regs` (4)

`ecall dump_regs` writes to stderr a line for each non-zero R, F and Z register, each
non-empty H register (its kind and size), and the flags set.  A value that depends on
a mid-circuit outcome names the cycle of the latest one, as the measurement tags
count them, and says when the backend cannot feed that outcome back:

```
  R 2 = 5
  R 4 = 1 (outcome of cycle 10)
  R 9 = 1
  F 1 = 1
  Z 0 = 1 + i0
  H 0 = dist, 1 outcome
  H 1 = dist, 1 outcome
  flags: ZF (outcome of cycle 10), DF, CF
```

Here `r4` is a qubit measured at cycle 10, and `isub r5, r4, r9` set ZF from it.
Its values are an output: like a print, it needs the outcomes they hold.

### `exit` (7)

`ecall exit` ends the thread that calls it, as `halt` does, and sets its exit status;
`r0` outside 0–255 is an error.  `cqam-run` prints its reports, then exits with the
status, unless an unhandled trap (3) or the cycle limit (4) stopped the run.  A
self-checking program can report its verdict to a script:

```
    ieq r9, r6, r10            # every check passed?
    ildi r0, 0
    jif r9, done
    ildi r0, 1
done:
    ecall exit
```

In a parallel region, `ecall exit` ends that thread; the program's status is the
largest any thread set, its workers' joining thread 0's at `hmerge`.  In shot
mode a shot replay that reaches it ends, as one that reaches `halt` does.

### `dump_state` (9)

`ecall dump_state` writes to stderr the state in the Q register `r0` names: for a
pure state its non-zero amplitudes, for a mixed one its purity and its density
matrix's non-zero elements, each part to six significant digits and each basis state
qubit 0 first, as `print_hist` labels them.  A Bell pair:

```
  Q0: 2 qubits, pure
  |00>  0.707107 + i0
  |11>  0.707107 + i0
```

and an even mixture of `|0>` and `|1>`:

```
  Q0: 1 qubit, mixed, purity 0.5
  |0><0|  0.5 + i0
  |1><1|  0.5 + i0
```

A register of n qubits has 2^n amplitudes and 4^n elements, so a dump of a large one
is long.  A QPU's state cannot be read: on a QPU backend `dump_state` is an error.

### `print_array` (10)

`ecall print_array` prints the `r1` values at the CMEM address in `r0` as `[a, b, c]`
and a newline.  `r2` is their kind: 0 for integers (`.i64`), 1 for floats (`.f64`),
2 for complex numbers (`.c64`, two cells each, so `r1` is `@label.len`).  `r3` is the
digits after the point of each float or part, as `%.Nf` would print them; a negative
`r3` prints each in its shortest exact form, as `%f` does.  An array that does not fit
in CMEM, another kind, or more than 99 digits is an error.

```
.data
angles:
    .f64 0.5, 1.25, 2.0
.code
    ildi r0, @angles
    ildi r1, @angles.len
    ildi r2, 1                 # floats
    ildi r3, 2                 # [0.50, 1.25, 2.00]
    ecall print_array
```

---

## Common Patterns

### Banner + Formatted Output

The idiomatic CQAM output pattern prints a static header followed by parameterized
results:

```
.data
    .org 1000
banner:
    .ascii "=== My Program ===\n"
out_fmt:
    .ascii "n=%d, p=%f\n"

.code
    # Print banner (no format args)
    ildi r0, @banner
    ildi r1, @banner.strlen
    ecall print_str

    # ... compute results into r2 and f1 ...

    ildi r0, @out_fmt
    ildi r1, @out_fmt.strlen
    ecall print_str
```

### Spilling Registers Around `ecall`

A call takes its arguments in `r0`, `r1`, ...: a program that keeps loop state there
spills it to CMEM before setting them:

```
    # Spill loop registers
    istr r0, 90       # save loop counter
    istr r1, 91       # save constant 1

    # Set up print arguments
    ildi r0, 0        # H index
    ildi r1, 0        # mode
    ecall print_hist

    # Restore loop registers
    ildm r0, 90
    ildm r1, 91
```

### The `@label` / `@label.strlen` Mechanism

Every `.ascii` declaration creates three assembler pseudo-symbols:

| Symbol          | Value                                                        |
|-----------------|--------------------------------------------------------------|
| `@label`        | CMEM address of the first character cell                     |
| `@label.strlen` | Number of cells before the NUL terminator                    |
| `@label.len`    | Total number of cells including the NUL terminator           |

`print_str` reads exactly `r1` cells, so passing `.len` would print the NUL too (a
control character).  Pass `.strlen`.

Because `ildi` accepts a 16-bit signed immediate, strings whose base address or length
exceeds 32767 must use `ildm` with a pre-stored constant, though in practice `.data`
sections are placed well below this limit.

### Storing Results in CMEM Then Printing

When results from multiple loop iterations must be passed as format arguments, a common
approach is to compute all results first and write them to fixed CMEM slots, then load
them into the correct argument registers immediately before the `ecall`:

```
    # --- store results ---
    fstr f5, 100      # mean  -> CMEM[100]
    istr r2, 103      # count -> CMEM[103]
    istr r3, 104      # sum   -> CMEM[104]

    # --- load arguments into calling-convention positions ---
    ildm r2, 103      # first  %d <- count
    ildm r3, 104      # second %d <- sum
    fldm f1, 100      # first  %f <- mean

    ildi r0, @res_fmt
    ildi r1, @res_fmt.strlen
    ecall print_str
```

This separates the computation phase from the presentation phase and avoids register
aliasing issues.
