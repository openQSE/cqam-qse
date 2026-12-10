# CQAM Syntax (VS Code)

TextMate-based syntax highlighting and starter snippets for `.cqam`
source files — the Classical-Quantum Assembly Language used by the
CQAM runtime.

This extension is **grammar-only**: no LSP, no TypeScript, no runtime
dependencies. It contributes a language, a grammar, and a handful of
snippets. Nothing activates beyond the language contribution itself.

## Features

- Highlighting for all CQAM opcode families (integer, float, complex,
  conversion, control flow, interrupts, system, quantum, hybrid).
- Distinct scopes for kernel mnemonics (`qfft`, `grov`, …), reduce
  functions (`realp`, `modev`, `argmx`, …), `ecall` procedures
  (`print_str`, `exit`, …, only after `ecall`, so a label may be named
  `exit`), PSW flag names, distributions, modes, traps.
- Register highlighting for `r0..15`, `f0..15`, `z0..15`, `q0..7` and `h0..7`.
- Label definitions, `.equ` constants and `@label`, `@label.len`,
  `@label.strlen` and `@name` references.
- Keywords and registers in any letter case.
- Integer, hex (`0x`, in instruction operands), float and complex (`ajb`)
  numeric literals.
- String literals with `\n \t \\ \" \0` escapes and the `print_str`
  format specifiers: `%%`, `%[flags][width][.precision]conversion`
  (`%-8d`, `%+.4f`, `%.*b`, `%#s`) and the braced `%{r7}`, `%{f3:.4}`,
  `%{z0:.3e}`.
- `#` and `//` line comments (with `#!` pragma lines preserved).
- Starter snippets: program skeleton, quantum pipeline, observe-|0⟩,
  `hfork`/`hmerge` block, `print_str` boilerplate, `jmpf`.

## Install

Choose one of:

### 1. Development symlink (fastest)

```sh
ln -s "$PWD" ~/.vscode/extensions/cqam-local.cqam-syntax-0.1.0
```

Then *Developer: Reload Window* (`Cmd+Shift+P`). Edits to the grammar
take effect on the next reload.

### 2. Package and install

Requires [`@vscode/vsce`](https://github.com/microsoft/vscode-vsce):

```sh
npm i -g @vscode/vsce      # one-time
vsce package               # produces cqam-syntax-0.1.0.vsix
code --install-extension cqam-syntax-0.1.0.vsix
```

## Verifying the grammar

Open any file under `../../examples/` and run
*Developer: Inspect Editor Tokens and Scopes* (`Cmd+Shift+P`). Hover
tokens and confirm the scope chain contains `source.cqam`.

Suggested smoke-test files, under `../../examples/`:

| File | Exercises |
|---|---|
| `algorithms/deutsch_jozsa.cqam` | comments, pragmas, `.equ`, sections, `.ascii`, labels, `@label.strlen`, `ecall print_str`, quantum+classical opcodes, `qkernel diag`, `hreduce realp` |
| `algorithms/bernstein_vazirani.cqam` | `#! qubits N`, `iqcfg`, `qkernel diag`, `%{r12}`, `%{r8:b}`, `%s` |
| `algorithms/qft.cqam` | `qkernelf drot`, `qkernel qift`, `.f64`/`.i64` tables, subroutines, `%.4f`, `%{f12:.1}` |
| `tour/hello.cqam` | `.equ`, a loop, `print_str`/`print_char`, `%-2d`, `%{z1:g}`, `%{z1:.3}`, `ecall exit` |
| `algorithms/grover.cqam` | `grov`, `diag` and `diff` kernels, `hreduce expct/modev/realp`, `.equ`, subroutines |

## Out of scope

No LSP, diagnostics, formatting, completion, hover info, DAP, or custom
themes. The authoritative assembler in `cqam-as` remains the single
source of syntactic validation — this extension just colors tokens.

## Ground truth

Grammar scopes are derived from the lexer/parser in
`cqam-core/src/parser/text.rs` (instructions) and
`cqam-core/src/parser/sections.rs` (sections and directives), the
`Instruction`, `KernelId`, `ReduceFn`, and `ProcId` enums in
`cqam-core/src/instruction.rs`, and `cqam-vm/src/format.rs` (the
`print_str` format specifiers).
Keep this extension in sync with those files when the ISA changes.
