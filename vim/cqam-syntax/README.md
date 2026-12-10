# CQAM Syntax Highlighting for Vim/Neovim

Syntax highlighting, filetype detection, and auto-indentation for `.cqam` assembly files.

## Installation

### vim-plug

```vim
Plug 'openQSE/cqam-qse', { 'rtp': 'vim/cqam-syntax' }
```

### lazy.nvim (Neovim)

lazy.nvim adds only a plugin's root directory to the runtime path, so the
plugin's `config` adds `vim/cqam-syntax` and registers the `.cqam` filetype:

```lua
{
  "openQSE/cqam-qse",
  lazy = false,
  config = function(plugin)
    vim.opt.rtp:append(plugin.dir .. "/vim/cqam-syntax")
    vim.filetype.add({ extension = { cqam = "cqam" } })
  end,
}
```

### packer.nvim

```lua
use { 'openQSE/cqam-qse', rtp = 'vim/cqam-syntax' }
```

### Manual

Copy the directories into your Vim runtime path:

```bash
# Vim
cp -r ftdetect syntax indent ~/.vim/

# Neovim
cp -r ftdetect syntax indent ~/.config/nvim/
```

## Features

- Filetype detection for `.cqam` files
- Syntax highlighting for all 101 instructions, `nop`, `label` and the conditional
  jump aliases (`jeq`, `jz`, `jsup`, ...), in any case
- Quantum operations highlighted distinctly from classical
- Register files color-coded by type (R=integer, F=float, Z=complex, Q=quantum, H=hybrid)
- Named constants: distribution IDs (`zero`/`unif`/`bell`/`ghzs`), kernel IDs, reduce functions, the 15 PSW flags
- `ecall` procedure names, all eleven and only after `ecall` (a label may be named `exit`),
  observe modes, `qrot` axes (`x`/`y`/`z`)
- String literals with escape sequences (`\n`, `\t`, `\\`, `\"`, `\0`) and `print_str`'s format
  specifiers: `%%`, `%[flags][width][.precision]conv` (`%-8d`, `%+.4f`, `%.*b`, `%#s`) and the
  braced `%{r7}`, `%{f3:.4}`, `%{r2:-#12.3s}`, as `cqam-vm/src/format.rs` accepts them
- Complex number literals (`ajb` format)
- Label definitions and @label references
- Section headers (`.data`, `.code`, `.shared`, `.private`) and data directives
- `#` and `//` comments, with TODO/FIXME/XXX/NOTE support
- Auto-indentation (4 spaces for instructions, 0 for labels/sections)

## Highlight Groups

| Group | Color (typical) | Elements |
|-------|----------------|----------|
| Statement | Yellow | Integer, float, complex, conversion ops |
| Keyword | Purple | Quantum ops, `hreduce` |
| Conditional | Red | Control flow (`jmp`, `jif`, `halt`) |
| Function | Cyan | `ecall`, system instructions |
| Constant | Orange | Dist IDs, kernel IDs, flags, reduce fns |
| Identifier | White | R-registers |
| Type | Green | F-registers, Z-registers |
| Special | Magenta | Q-registers, H-registers, label refs |
| String | Green | String literals |
| Number | Orange | Integer and float literals |
| Comment | Gray | Comments (`#`, `//`) |
| PreProc | Blue | Pragmas (`#!`), directives (`.ascii`, `.org`, `.equ`, ...) |
| Label | Yellow bold | Label definitions |
