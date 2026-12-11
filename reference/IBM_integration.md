# CQAM IBM QPU Backend Reference

This document describes how to build, configure, and use the CQAM IBM Quantum
Platform integration. The integration compiles CQAM programs to OpenQASM 2.0
circuits and submits them to real IBM quantum hardware via the IBM Quantum
Platform v2 REST API using the Sampler primitive. It is gated behind an
optional Cargo feature flag and requires a linked native Qiskit C library for
circuit transpilation.

---

## 1. Prerequisites

### 1.1 Qiskit C API

The transpiler path calls into the Qiskit C API (`libqiskit`). The
`cqam-qpu-ibm` build script resolves the library location using the following
precedence:

1. **`QISKIT_C_DIR` environment variable** — explicit override pointing at a
   directory that contains `lib/libqiskit.{dylib,so}` and
   `include/qiskit/*.h`.
2. **`$HOME/.local/qiskit/dist/c`** — user-local canonical location. If
   absent, `build.rs` clones the upstream Qiskit repository into
   `$HOME/.local/qiskit` and runs `make c` there as part of the cargo
   build. Subsequent builds reuse the existing tree. No sudo required —
   `~/.local` is user-owned on macOS and Linux.

**Repository:** https://github.com/Qiskit/qiskit

**Typical first build:** nothing to prepare. Just run

```sh
cargo build --features ibm -p cqam-run
```

The build script will:

1. Check `$HOME/.local/qiskit/dist/c/lib` — if present, link it and stop.
2. Otherwise clone `https://github.com/Qiskit/qiskit.git` (shallow, default
   branch `main`) into `$HOME/.local/qiskit` and run `make c`.
3. Emit `cargo:rustc-link-search=native=$HOME/.local/qiskit/dist/c/lib` and
   `cargo:rustc-link-lib=dylib=qiskit`.

Requirements on `PATH`: `git`, `make`, `python3`, and a working Rust
toolchain. The first build downloads the Qiskit sources and compiles them,
which may take several minutes. Subsequent builds are instant.

**Custom location:**

```sh
export QISKIT_C_DIR=/path/to/qiskit/dist/c
```

Takes precedence over the default — useful for shared/system installs or
when building from a branch.

**Knobs:**

- `QISKIT_GIT_REV` — upstream revision (default `main`).
- `CQAM_NO_QISKIT_BUILD` — set to any value to disable the automatic
  clone+build and fail fast when the library is missing.

### 1.2 IBM Quantum Account and API Token

An IBM Quantum account with access to at least one real backend is required.
Obtain your API key (not a legacy token) from https://quantum.cloud.ibm.com/account.

The API key undergoes a two-step exchange before use: it is exchanged for an
IAM bearer token via IBM Cloud, and the runner auto-discovers the Service CRN
required by the IBM Quantum REST API. This process is handled automatically by
the runner at startup (see Section 3.2).

---

## 2. Building with IBM Support

The IBM backend is an optional feature of `cqam-run`. It is not compiled by
default so that users without the Qiskit C dependency are not affected.

**Build with IBM support:**

```sh
cargo build --features ibm -p cqam-run
```

**Build only the IBM crate (for development):**

```sh
cargo build -p cqam-qpu-ibm
```

**Run its tests (including the FFI layer):**

```sh
cargo test -p cqam-qpu-ibm
```

Prepend `QISKIT_C_DIR=/path/to/qiskit/dist/c` to any of the above to
override the default `~/.local/qiskit/dist/c`.

**What happens without the feature flag:**

If you pass `--backend ibm` to a binary built without `--features ibm`, the
runner returns an error at runtime with a clear instruction:

```
Runtime error: Configuration error: IBM backend not available. Rebuild with: cargo build --features ibm
```

This check is enforced by a `#[cfg(not(feature = "ibm"))]` branch in
`cqam-run/src/runner.rs`.

**Cargo feature definition (`cqam-run/Cargo.toml`):**

```toml
[features]
default = []
ibm = ["cqam-qpu-ibm"]
ionq = ["cqam-qpu-ionq"]
iqm = ["cqam-qpu-iqm"]
gpu = ["cqam-sim/gpu"]

[dependencies]
cqam-qpu-ibm = { workspace = true, optional = true }
```

`cqam-qpu-ibm` is a workspace member but not a default member: `cargo build`
and `cargo test` without `-p` or `--workspace` leave it out, so libqiskit is
needed only to build it (`-p cqam-qpu-ibm`, `--workspace`, or `cqam-run` with
`--features ibm`). It is linked into `cqam-run` only when the `ibm` feature is
active.

**Link-time note:** The `libqiskit` dynamic library must be discoverable at
runtime via `DYLD_LIBRARY_PATH` (macOS) or `LD_LIBRARY_PATH` (Linux):

```sh
# macOS
export DYLD_LIBRARY_PATH=$HOME/.local/qiskit/dist/c/lib:$DYLD_LIBRARY_PATH

# Linux
export LD_LIBRARY_PATH=$HOME/.local/qiskit/dist/c/lib:$LD_LIBRARY_PATH
```

If `QISKIT_C_DIR` is set, substitute `$QISKIT_C_DIR/lib` instead.

---

## 3. Authentication

### 3.1 Three-Level Token Resolution

The runner resolves the IBM API key through the following precedence chain,
stopping at the first successful source (implemented in
`cqam-run/src/runner.rs`, function `resolve_ibm_token`):

1. **CLI flag** — `--ibm-token <TOKEN>` (highest priority)
2. **Environment variable** — `IBM_QUANTUM_TOKEN`
3. **Token file** — `~/.qiskit/ibm_quantum_token` (contents trimmed of whitespace)

If no token is found at any level, execution halts with:

```
Runtime error: Configuration error: IBM Quantum token not found. Provide one of:
  --ibm-token <TOKEN>
  IBM_QUANTUM_TOKEN environment variable
  ~/.qiskit/ibm_quantum_token file
```

An empty environment variable or an empty token file is treated as absent and
the search continues to the next level. A token given with `--ibm-token` is
used as given, even if empty.

### 3.2 Two-Step Authentication Flow

IBM Quantum Platform requires more than a bare Bearer token in API requests.
The runner performs two steps automatically at startup inside `IbmRestClient::new`:

**Step 1 — IAM token exchange.**
The API key is exchanged for a short-lived IAM bearer token:

```
POST https://iam.cloud.ibm.com/identity/token
Content-Type: application/x-www-form-urlencoded

grant_type=urn:ibm:params:oauth:grant-type:apikey&apikey=<YOUR_KEY>
```

The response contains `access_token`, which is stored as the bearer token for
all subsequent IBM Quantum API calls.

**Step 2 — Service CRN auto-discovery.**
IBM Quantum REST endpoints require a `Service-CRN` header identifying the
specific quantum service instance in your account. The runner fetches all
resource instances and filters for the one whose CRN contains
`"quantum-computing"`:

```
GET https://resource-controller.cloud.ibm.com/v2/resource_instances
Authorization: Bearer <iam_token>
```

The CRN is extracted from the first matching instance and injected into every
subsequent IBM Quantum API request as the `Service-CRN` header.

**Per-request headers** (injected by `authed_get`/`authed_post`):

```
Authorization: Bearer <iam_token>
Service-CRN: <crn>
Accept: application/json
User-Agent: cqam-qpu-ibm/0.1
```

A POST also sends `Content-Type: application/json`, and a job submission
`IBM-API-Version: 2026-02-15`.

The `Accept: application/json` header is required to avoid 403 responses from
the Cloudflare-fronted API endpoints.

### 3.3 Security

The token field in `SimConfig` is marked `#[serde(skip)]`, so it is never
written to or read from TOML configuration files. Tokens in config files would
be a security risk; the design intentionally disallows it.

Credentials (the IBM token, the IonQ API key and the IQM token) are held as a
`Secret`, whose `Debug` form is always `"***"`, so the configuration
`--verbose` prints cannot show them:

```
Config: SimConfig { ..., ibm_token: Some("***"), ... }
```

---

## 4. CLI Usage

The IBM-specific flags are always accepted, and take effect only with
`--backend ibm`: `--ibm-token` with `--backend simulation` is silently
ignored.

### 4.1 Flag Reference

| Flag | Type | Default | Description |
|---|---|---|---|
| `--backend ibm` | string | `simulation` | Select the IBM QPU backend |
| `--ibm-token <TOKEN>` | string | (see Section 3) | IBM Quantum API key |
| `--qpu-device <NAME>` | string | `ibm_torino` | Target device name |
| `--ibm-optimization-level <N>` | u8, 0-3 | `1` | Qiskit transpiler optimization level |
| `--qpu-shots <N>` | u32, 1 or more | `4096` | Shot budget of each observation (`qobserve`) |
| `--qpu-confidence <F>` | f64, 0.0-1.0 | `0.95` | Probability that every outcome's estimate is within the error at once (1.0 never converges: each observation spends its whole budget) |
| `--qpu-error <E>` | f64, above 0 | `0.02` | Largest error allowed in each estimated probability |
| `--qpu-min-batch <N>` | u32, 1 or more | `100` | Fewest shots per job, and the first job's |
| `--qpu-max-batch <N>` | u32, 1 or more | `1000`, or the minimum if larger | Most shots per job |
| `--qpu-timeout <secs>` | u64 | `1800` | Polling timeout of each job, in seconds |

Values passed to `--ibm-optimization-level` greater than 3 are clamped to 3
with a warning; they do not cause an error.

### 4.2 Flags Incompatible with QPU Backends

The following simulation-only flags produce errors or warnings when combined
with `--backend ibm`:

- `--noise <model>` or `--noise-method <m>`: error — noise injection is
  simulation-only.
- `--density-matrix`, `--engine` and `--precision`: warning only — no effect
  on QPU backends.
- `--shots <N>`: warning, and ignored — shot mode samples the simulator;
  `--qpu-shots` sets each observation's shot budget.

### 4.3 Example Commands

**Minimal invocation using environment variable token:**

```sh
export IBM_QUANTUM_TOKEN=your_api_key_here
cqam-run program.cqam --backend ibm
```

**Specifying all relevant options:**

```sh
cqam-run program.cqam \
  --backend ibm \
  --ibm-token your_api_key_here \
  --qpu-device ibm_torino \
  --ibm-optimization-level 2 \
  --qpu-shots 8192 \
  --qpu-confidence 0.99 \
  --qpu-timeout 3600 \
  --verbose \
  --print-final-state
```

**Using a token file:**

```sh
mkdir -p ~/.qiskit
echo "your_api_key_here" > ~/.qiskit/ibm_quantum_token
chmod 600 ~/.qiskit/ibm_quantum_token
cqam-run program.cqam --backend ibm
```

**Live integration test (requires `IBM_QUANTUM_TOKEN` in environment):**

```sh
IBM_QUANTUM_TOKEN=your_api_key_here \
cargo test -p cqam-run --features ibm -- --ignored test_ibm_backend_gate_set
```

---

## 5. Execution Pipeline

When a CQAM program runs with `--backend ibm`, the following sequence executes
on each `qobserve` instruction. Each `qobserve` compiles the circuit buffered
since the register's `qprep` and runs it as one or more IBM jobs (Step 11).

### 5.1 Step-by-Step Flow

**Step 1 — VM execution of classical and quantum instructions.**

The CQAM VM (`cqam-vm`) executes instructions normally. Classical registers
(r, f, z, h) and CMEM operate identically to simulation mode. Quantum
instructions (`qprep`, `qhadm`, `qcnot`, `qrot`, `qprepsm`, etc.) are
intercepted by the `CircuitBackend` rather than being executed against a
statevector or density matrix.

**Step 2 — CircuitBackend buffers quantum operations.**

`CircuitBackend` (`cqam-circuit/src/lib.rs`) accumulates quantum gate
operations into an intermediate `MicroProgram`. No computation is performed
yet: gates are stored as typed IR nodes (`Op::Gate1q`, `Op::Gate2q`,
`Op::PrepProduct`, etc.). Arbitrary 2x2 unitary matrices from `apply_single_gate`
are recognized against known gate matrices (H, X, Y, Z, S, Sdg, T, Tdg with
tolerance 1e-8); unrecognized gates are decomposed to `Gate1q::U3` via ZYZ
Euler decomposition.

**Step 3 — On `qobserve`: flush the circuit buffer.**

When the VM executes `qobserve`, the `CircuitBackend` takes the accumulated
`MicroProgram`, compiles it with `cqam-micro` (Step 5), and only then calls
`IbmQpuBackend::submit` with the compiled circuit.

**Step 4 — Qubit allocation check.**

Routing places the program's qubits on the device's. If the program needs more
qubits than the device has, compilation stops with
`CqamError::QpuQubitAllocationFailed` before any job is submitted:

```
Runtime error: QPU qubit allocation failed: need 200 qubits, only 133 available
```

**Step 5 — Compilation pipeline.**

The `MicroProgram` passes through the `cqam-micro` pipeline, using the
device's calibration when there is any:

1. **Decompose** (`decompose_to_standard`): kernel ops and `PrepProduct` ops
   are expanded to the standard gate set {H, X, Y, Z, S, Sdg, T, Tdg, Rx, Ry,
   Rz, CX, CZ, SWAP}. Key decompositions:
   - `Gate1q::U3(theta, phi, lambda)` from `qpreps`/`qprepsm` and ZYZ decomposition
     passes through as-is to the native map stage.
   - MCZ (multi-controlled-Z) on n qubits: for n = 4, RCCX · Toffoli · RCCX on
     a clean ancilla (12 CX); for n >= 5, H · MCX with one ancilla · H, about
     16(n−1) CX. The ancilla is a program wire the kernel does not touch, or
     else one extra qubit (§7.1).
   - Cyclic shift permutations are recognized structurally and decomposed in
     O(p^2) gates using an increment/decrement circuit (§7.2).
2. **Route** (`route`): SABRE — a searched initial layout of the program's
   qubits on the device's, then SWAP insertion so that every two-qubit gate
   acts on coupled qubits. Edge costs are weighted by the calibration's
   two-qubit errors when there are any.
3. **Native map** (`map_to_native`): standard gates are translated to the IBM
   superconducting native set {SX, X, Rz, CX}. `Gate1q::U3(t, p, l)` maps to
   `Rz(l) . SX . Rz(t+pi) . SX . Rz(p+pi)` (5 native gates).
4. **Optimize**: a peephole pass: X X and CX CX cancel, SX SX becomes X, and
   Rz rotations merge (an Rz by a multiple of 2π vanishes).
5. **Cache**: compiled circuits are cached by the exact program, parameter
   values included, and by the calibration's two-qubit errors that routing
   weighed, so running the same program again skips compilation. The
   threads `hfork` starts share the cache: a circuit one compiled, the
   others find. A second cache keeps each op's decomposition, so an
   expensive one (a unitary's synthesis, a large permutation) is done once
   for programs that differ elsewhere, and the predicted monitor's
   circuits of one op. A program that differs from earlier ones only in
   its one-qubit gates' angles binds a template: the circuit compiled for
   other angles, with each native angle computed again from the new ones
   (`cqam-micro`'s `trace` and `template` modules), bit for bit as a
   compile would; a structure gets one on its second miss.

**Step 6 — Convert `native_ir::Circuit` to `QkCircuit`.**

The function `native_to_qk` (`cqam-qpu-ibm/src/convert.rs`) walks the native
IR and builds a `QkCircuit` by calling into the Qiskit C API:

- `qk_circuit_new(num_qubits, num_clbits)` allocates the opaque handle.
- `qk_circuit_gate(...)` appends each gate using the `QkGate` constants
  (e.g., `QK_GATE_SX`, `QK_GATE_CX`, `QK_GATE_RZ`).
- `qk_circuit_measure(...)` appends measurement operations.

**Step 7 — Transpile via the Qiskit C API.**

`transpile_for_device` (`cqam-qpu-ibm/src/transpile.rs`) builds a `QkTarget`
from the device's basis gates (Heron's `cz`, for instance) and its directed
coupling map, with no calibration properties: every duration and error in the
target is NaN. When the device reports no basis gates, `transpile_for_ibm`
builds a target of {SX, X, Rz, CX} with no edges instead.

```
qk_transpile(QkCircuit*, QkTarget*, QkTranspileOptions*, QkTranspileResult*, error**)
```

The `QkTranspileOptions` struct carries:

- `optimization_level`: 0–3 (forwarded from `--ibm-optimization-level`).
- `seed`: -1 (system entropy) unless overridden programmatically.
- `approximation_degree`: 1.0 (no approximation).

Device connectivity is provided as directed edge pairs from the backend's
coupling map. The calibration is used before transpilation, by `cqam-micro`'s
routing (Step 5), and for the estimated fidelity.

If transpilation fails, the transpiler writes a C string to the `error**`
output parameter. The Rust layer captures and frees this string with
`qk_str_free` and returns `IbmError::TranspileError`, which the runner reports
as `QPU submission to IBM failed: <message>`.

**Step 8 — Emit OpenQASM 2.0.**

`circuit_to_qasm3` (`cqam-qpu-ibm/src/qasm.rs`) walks the transpiled
`QkCircuit` using the instruction enumeration API and emits an OpenQASM 2.0
string. Despite the function name, the emitter produces OpenQASM 2.0 because
the IBM Sampler primitive accepts only 2.0 syntax:

```
OPENQASM 2.0;
include "qelib1.inc";
qreg q[5];
creg c[5];

sx q[0];
cx q[0], q[1];
rz(1.570796326794897) q[2];
measure q[0] -> c[0];
```

Parameterized gates emit floating-point angles with 15 digits after the
decimal point (`{:.15}`), which is not enough for an exact round trip of
every `f64`. Trailing zeros are trimmed for readability, but at least one
digit after the decimal point is always retained.
`delay` instructions (transpiler scheduling hints) are silently dropped because
the IBM REST API does not accept them.

Parameter values are extracted from transpiled gates via `qk_param_as_real(param)
-> f64`; the `QkParam` type is otherwise opaque in the C API.

**Step 9 — Submit to IBM Quantum Platform v2 (Sampler primitive).**

`IbmRestClient::submit_job` (`cqam-qpu-ibm/src/rest.rs`) posts the QASM string
to `https://quantum.cloud.ibm.com/api/v1/jobs` using the Sampler v2 primitive
format with PUBs (Primitive Unified Blocs):

```json
{
  "program_id": "sampler",
  "backend": "ibm_torino",
  "params": {
    "pubs": [["OPENQASM 2.0; ..."]],
    "version": 2,
    "options": { "default_shots": 100 }
  }
}
```

`default_shots` is the job's shot count, set by the adaptive loop (Step 11):
`--qpu-min-batch` shots for the first job. The response contains a job ID.

**Step 10 — Poll for completion with exponential backoff.**

`IbmRestClient::poll_until_done` polls `GET /api/v1/jobs/{id}` until the
status is `COMPLETED` or `DONE`. Between polls, it sleeps with an initial
interval of 2 seconds, growing by a factor of 1.5 per poll, capped at 30
seconds. The default timeout is 1800 seconds (configurable via `--qpu-timeout`).

Terminal failure statuses (`FAILED`, `CANCELLED`, `ERROR`) return immediately
with `IbmError::UnexpectedStatus`. A timeout returns `IbmError::Timeout`.

**Step 11 — Adaptive shot loop and convergence.**

`IbmQpuBackend::submit`, like every QPU backend's, runs the shared shot loop
`cqam_qpu::adaptive::run`, which need not spend the whole `shot_budget`. It
iterates:

1. Submit a job of `convergence.min_batch_size` shots (or the remaining
   budget, whichever is smaller). The budget is charged the shots asked for.
2. Pass the job's counts to `BayesianEstimator::update`.
3. If `BayesianEstimator::is_converged` returns true, stop.
4. Otherwise, if budget remains, submit another job of as many shots as
   `BayesianEstimator::suggest_batch_size` expects convergence to need,
   between `min_batch_size` and `max_batch_size`.

The QASM string is generated once before the loop and the transpilation is not
repeated across jobs. Only the shot count per job varies. The estimates have
converged when, by the posterior (a Jeffreys Beta posterior for each outcome's
probability), every outcome's probability lies within `max_error` (0.02) of
its estimate at once with probability `confidence` (0.95). At those defaults a
50/50 split converges at about 3140 shots, eight equal outcomes at about 2060,
and a deterministic outcome after its first 100. A `qobserve` in `prob` mode
waits only for its target's probability, and one in `sample` mode takes one
shot.

**Step 12 — Parse results and write to VM registers.**

The job result response contains per-shot bitstrings; `result_to_counts()`
aggregates hex-encoded samples (`"0x0"`, `"0x3"`, ...) across all PUBs into a
`BTreeMap<u64, u32>`. The finalized count distribution is returned as
`RawResults` to the `CircuitBackend`, which keeps the observed register's bits
(summing over the bits of earlier measurements) and stores in the H register,
by the observation's mode:

- `dist`: a `HybridValue::Dist` of measured frequencies, without those below
  `DIST_FLOOR` (1e-15);
- `prob`: a `Float`, the frequency of the outcome R[ctx0] names;
- `sample`: an `Int`, one shot's outcome (setting ZF when it is 0).

A QPU never produces a `Hist`. The CQAM program resumes execution from the instruction following
`qobserve`.

---

## 6. Product-State Preparation

### 6.1 `qpreps` — Register-Direct Product State Preparation

```
qpreps qdst, z_start, count
```

Prepares `count` qubits of register `qdst` in an arbitrary product state. Each
qubit `i` is independently placed in state `alpha_i|0> + beta_i|1>` by reading
the complex amplitudes `(alpha_i, beta_i)` from Z-register pairs:

- Z[start + 2*i] = alpha_i
- Z[start + 2*i + 1] = beta_i

Maximum 4 qubits (consumes 8 Z-registers; `z0–z7`). Requires a prior
`qprep qdst, zero`.

**Gate cost:** O(n) — one U3(theta, phi, lambda) per qubit, with a global
phase of arg(alpha), where:
- `theta = 2 * arccos(|alpha|)`
- `phi = arg(beta) - arg(alpha)`
- `lambda = 0`

Each U3 decomposes to 5 native gates (Rz, SX, Rz, SX, Rz).

**PSW flags:** SF is set when some qubit has a nonzero beta; NW (`norm_warn`)
is set if any amplitude pair required normalization (auto-corrected), and
stays set until a named preparation (`qprep`, `qprepr`, `qprepn`); a pair
(alpha, beta) = (0, 0) sets `trap_arith` and the instruction fails with an
error, which stops the program.

### 6.2 `qprepsm` — CMEM-Indirect Product State Preparation

```
qprepsm qdst, rbase, rcount
```

Prepares `R[rcount]` qubits of register `qdst` from amplitude data stored in
classical memory. For each qubit `i`, reads four CMEM cells starting at
`R[rbase] + 4*i`:

- CMEM[base + 4*i + 0] = re(alpha_i) as f64::to_bits() stored in i64
- CMEM[base + 4*i + 1] = im(alpha_i)
- CMEM[base + 4*i + 2] = re(beta_i)
- CMEM[base + 4*i + 3] = im(beta_i)

Supports arbitrary qubit counts (limited only by CMEM size). Same U3
decomposition and PSW logic as `qpreps`.

### 6.3 The `.qstate` Assembler Directive

The `.qstate` directive provides a convenient way to declare normalized
single-qubit amplitude data in `.data` sections:

```
.data
amps:
    .qstate 0.7071067811865476, 0.0, 0.7071067811865476, 0.0   # |+>: alpha=(0.707,0), beta=(0.707,0)
    .qstate 1.0, 0.0, 0.0, 0.0                    # |0>: alpha=(1,0),   beta=(0,0)
    .qstate 0.0, 0.0, 1.0, 0.0                    # |1>: alpha=(0,0),   beta=(1,0)
```

Each `.qstate` line produces 4 consecutive CMEM cells in the format expected by
`qprepsm`. The assembler validates normalization at assembly time and emits an
error if `|alpha|^2 + |beta|^2` deviates from 1.0 by more than 1e-10.

### 6.4 `qencode` on QPUs

`qencode` works on the simulator. The `CircuitBackend` rejects it with
`QpuUnsupportedOperation` because arbitrary statevector preparation has O(2^n)
gate cost and cannot be efficiently executed on hardware. Programs meant to
run on hardware use `qpreps` or `qprepsm` instead.

### 6.5 Reference Program

```
#! qubits 3
.data
    .org 500
amps:
    .qstate 0.7071067811865476, 0.0, 0.7071067811865476, 0.0   # qubit 0: |+>
    .qstate 1.0, 0.0, 0.0, 0.0                    # qubit 1: |0>
    .qstate 0.0, 0.0, 1.0, 0.0                    # qubit 2: |1>

.code
    qprep q0, zero             # allocate 3-qubit zero state (zero = dist_id 0)
    ildi r0, 500               # CMEM base address
    ildi r1, 3                 # qubit count
    qprepsm q0, r0, r1         # encode product state
    qobserve h0, q0            # measure
    halt
```

Expected: outcomes 1 (`|001>`) and 5 (`|101>`) each at approximately 50%
(qubit 0 is the most significant bit).

---

## 7. Decompositions

Two decompositions in the `cqam-micro` pipeline keep the circuits of large
algorithms small.

### 7.1 Multi-Controlled-Z

The Grover oracle and diffusion operator each contain one multi-controlled-Z
(MCZ) on the whole register. On n qubits, MCZ decomposes as:

| n | Decomposition | CX count |
|---|---|---|
| 2 | CZ | 0 |
| 3 | H · Toffoli · H | 6 |
| 4 | H · RCCX · Toffoli · RCCX · H, on a clean ancilla | 12 |
| 5 or more | H · MCX with one ancilla · H | about 16(n−1) |

The MCX with one ancilla (Barenco 1995, Lemma 7.3; Iten 2016) splits the
controls into two halves that serve each other as dirty ancillae, so the
ancilla itself may be in any state. It is a program wire the kernel does not
touch when there is one, and otherwise one extra qubit added to the circuit.
For n = 16 an MCZ takes about 240 CX. Without any ancilla, an MCZ of 4 or more
qubits falls back to a diagonal synthesis exponential in n.

### 7.2 Cyclic Shift Recognition for Permutation Circuits

The permutation decomposer recognizes cyclic shifts (increment and decrement
by 1 on a register) and emits an O(p^2) increment/decrement circuit on the p
position qubits, instead of decomposing the permutation's table of
transpositions:

```
# Cyclic increment on p qubits:
for i in (0..p-1).rev():
    MCX(qubits[0..i], target=qubits[i+1])
```

Each MCX uses the one-ancilla decomposition of §7.1 (O(i) gates), giving
O(p^2) in total.

---

## 8. Configuration Details

### 8.1 Transpiler Optimization Levels

The Qiskit transpiler accepts levels 0 through 3:

| Level | Effect |
|---|---|
| 0 | Basis translation and connectivity mapping only. No optimization passes. Fastest compilation, lowest circuit quality. |
| 1 | Layout and routing with basic gate cancellation. Default. Balances compile time and circuit depth. |
| 2 | Full optimization including commutation-based cancellation. |
| 3 | Most aggressive optimization. Slowest compilation. |

The target given to the transpiler carries no calibration (Step 7), so no
level can weigh gate durations or error rates.

Values greater than 3 are clamped to 3 with a warning printed to stderr.

### 8.2 HTTP Retry Policy

Calls to the IBM Quantum API use exponential backoff via
`request_with_retry`. The IAM token exchange and the Service CRN discovery
(Section 3.2) are single attempts. The default `RetryPolicy` is:

| Parameter | Value |
|---|---|
| `max_retries` | 5 |
| `initial_backoff` | 1 second |
| `max_backoff` | 60 seconds |
| `backoff_multiplier` | 2.0x |

Retries trigger on:
- HTTP 429 (Too Many Requests): respects `Retry-After` header if present and
  within 300 seconds; otherwise uses the exponential backoff value.
- HTTP 502, 503, 504: server-side transient errors.
- TCP connection failures and read/write timeouts (via `reqwest::Error::is_connect`
  and `is_timeout`).

All other HTTP status codes and errors are returned immediately without retry.

### 8.3 Polling Backoff and Timeout

Job status polling uses a separate, gentler backoff from the HTTP retry policy:

| Parameter | Value |
|---|---|
| Initial interval | 2 seconds |
| Backoff multiplier | 1.5x per poll |
| Maximum interval | 30 seconds |
| Default total timeout | 1800 seconds |

The interval reaches the 30-second cap after approximately 8 polls
(2 → 3 → 4.5 → 6.75 → ... → 30). The total timeout defaults to 1800 seconds
(30 minutes), which allows for long queues on busy devices, and can be
overridden at the CLI via `--qpu-timeout <secs>`.

### 8.4 Device Auto-Discovery

`IbmQpuBackend::from_device` calls `GET /api/v1/backends/{name}/configuration`
to fetch the device's coupling map and qubit count. The coupling map is a list
of directed `[control, target]` pairs; `ConnectivityGraph::from_edges`
normalizes these to undirected edges with deduplication.

To enumerate all available devices from Rust, call `list_backends` on an
initialized `IbmRestClient` (`cqam-run` has no command for it). Each `BackendInfo` contains `name`, `num_qubits`, `status`
(e.g. `"online"`, `"offline"`, `"maintenance"`), and `simulator` (bool).

### 8.5 Calibration

Calibration data is fetched on startup by `build_ibm_qpu` in `runner.rs`:

```rust
if let Err(e) = backend.refresh_calibration() {
    eprintln!("warning: could not fetch IBM calibration for '{}': {}. \
               Using synthetic defaults.", device_name, e);
}
```

`refresh_calibration` calls `GET /api/v1/backends/{name}/properties` and
parses the response into `IbmCalibrationData`. Extraction rules:

- **T1, T2**: read from the `qubits` array; units (`s`, `us`, `ms`, `ns`,
  `µs`) are normalized to seconds.
- **Single-qubit gate error**: `sx` error takes priority over `x`, which takes
  priority over `id`.
- **Two-qubit gate error**: read from `cx` or `ecr` gate entries (IBM Eagle
  uses ECR). `cz` entries are not read, so on Heron devices, the default
  `ibm_torino` among them, two-qubit errors stay unknown.
- **Gate times**: the last `sx`/`x` `gate_length` seen sets the single-qubit
  gate time; the last `cx`/`ecr` `gate_length` sets the two-qubit gate time
  (on Heron, the synthetic 660 ns stays).
- **Missing properties**: default to `f64::NAN`. In routing (Step 5), an edge
  without a finite error rate costs the mean of the device's edges.
- **Synthetic defaults** (used if properties endpoint fails): 35 ns
  single-qubit gate time, 660 ns two-qubit gate time.

If `refresh_calibration` fails, the existing synthetic calibration is preserved
and execution continues.

### 8.6 Convergence Criterion

The `ConvergenceCriterion` passed to `CircuitBackend` controls when the
adaptive shot loop terminates early:

| Field | Default | Description |
|---|---|---|
| `confidence` | 0.95 | Probability that every outcome's estimate lies within `max_error` at once (from `--qpu-confidence`) |
| `max_error` | 0.02 | Largest half-width of each outcome probability's credible interval (absolute: +-0.02; from `--qpu-error`) |
| `min_batch_size` | 100 | Minimum shots per REST submission, and the first submission's (from `--qpu-min-batch`) |
| `max_batch_size` | 1000, or `min_batch_size` if larger | Maximum shots per REST submission (from `--qpu-max-batch`) |
| `target` | none | The one outcome probability that must converge, set for `qobserve ... prob`; none means every outcome's |

cqam-run refuses a criterion that cannot work (a maximum batch below the
minimum, for one) before the run starts. If the shot budget is exhausted
before convergence, the accumulated results are returned, and cqam-run notes
how many observations that happened to (it is not an error).

---

## 9. Troubleshooting

### `error: could not find native library 'qiskit'`

The build script could not locate `libqiskit`. It searches `QISKIT_C_DIR`
first, then `$HOME/.local/qiskit/dist/c`, and clones + builds into
`$HOME/.local/qiskit` if neither is populated (unless `CQAM_NO_QISKIT_BUILD`
is set). Verify one of these exists:

```sh
ls $HOME/.local/qiskit/dist/c/lib/
# or
ls $QISKIT_C_DIR/lib/
# Expected: libqiskit.dylib (macOS) or libqiskit.so (Linux)
```

If the cargo-managed build is running but failing, ensure `git`, `make`, and
`python3` are on `PATH`, and check the build log for the upstream `make c`
error. The build script stops with messages of its own when it cannot go on,
such as `libqiskit not found at … and CQAM_NO_QISKIT_BUILD is set`,
`QISKIT_C_DIR=… is set but …/lib does not exist` or `` `make c` completed but
… is missing``.

If the file exists but the binary still fails to launch, the dynamic library
search path is not configured:

```sh
# macOS
export DYLD_LIBRARY_PATH=$HOME/.local/qiskit/dist/c/lib:$DYLD_LIBRARY_PATH

# Linux
export LD_LIBRARY_PATH=$HOME/.local/qiskit/dist/c/lib:$LD_LIBRARY_PATH
```

With `QISKIT_C_DIR` set, use `$QISKIT_C_DIR/lib` instead.

### `IBM backend not available. Rebuild with: cargo build --features ibm`

The full message is `Runtime error: Configuration error: IBM backend not
available. Rebuild with: cargo build --features ibm`. The `cqam-run` binary was built without the `ibm` feature flag. Rebuild:

```sh
cargo build --features ibm -p cqam-run
```

### `IBM Quantum token not found`

No token was found at any of the three resolution levels. Provide one via:

```sh
export IBM_QUANTUM_TOKEN=your_api_key_here
# or
cqam-run program.cqam --backend ibm --ibm-token your_api_key_here
# or
mkdir -p ~/.qiskit && echo "your_api_key_here" > ~/.qiskit/ibm_quantum_token
```

### `IBM backend initialization failed for 'ibm_torino': ...`

The `from_device` call to `GET /api/v1/backends/ibm_torino/configuration`
failed. Common causes:

- Invalid or expired API key — the IAM exchange may succeed but the subsequent
  IBM Quantum API calls return HTTP 401 or 403.
- Device name misspelled: check the device names in the IBM Quantum dashboard.
- Network connectivity issue: IBM Quantum API calls are retried 5 times
  before failing.
- IBM Quantum Platform outage: check https://quantum.cloud.ibm.com/services.

### `IAM token exchange HTTP <status>: ...`

Reported as `IBM backend initialization failed for '<device>': IBM Quantum
REST error: IAM token exchange HTTP <status>: <body>`. The API key could not be
exchanged for an IAM bearer token. This typically
means the API key is invalid, expired, or was copied with trailing whitespace.
Verify the key at https://cloud.ibm.com/iam/apikeys.

### `CRN discovery HTTP <status>: ...` or `No IBM Quantum service instance found`

The CRN request failed, or no quantum service instance was found in the account's resource instances. This
means either the IBM Quantum service is not provisioned in this IBM Cloud
account, or the account's API key does not have permission to list resource
instances. Verify at https://cloud.ibm.com/resources.

### `QPU qubit allocation failed: need N qubits, only M available`

The CQAM program requested more physical qubits than the target device has.
Options:

- Select a larger device with `--qpu-device <name>`.
- Reduce the qubit count in the CQAM program or use the `#! qubits N` pragma
  with a smaller value.
- Use `--backend simulation` for programs that exceed real hardware limits.

### `QPU submission to IBM failed: ...`

The Qiskit transpiler returned a non-zero exit code (`IbmError::TranspileError`),
or a job failed or timed out (below). The error message from the C API is
forwarded verbatim. Common causes:

- The optimization level is too aggressive for the circuit structure. Try
  `--ibm-optimization-level 0` to isolate whether the issue is in the optimizer.
- Very deep circuits may trigger internal Qiskit DAG errors (`QK_EXIT_DAG_ERROR`,
  code 500).

### Job status `FAILED`, `CANCELLED`, or `ERROR`

IBM returned a terminal failure for the submitted job. This is typically caused
by:

- The submitted QASM is invalid or uses gates not supported by the device.
- The device went offline between job submission and execution.
- The job exceeded the device's maximum circuit depth or shot count limits.

The message reads `QPU submission to IBM failed: Job <id> has unexpected
status: …`; the full IBM job ID is there for manual inspection via the IBM Quantum dashboard at https://quantum.cloud.ibm.com/jobs.

### Job timeout

`poll_until_done` timed out waiting for the job to complete: `QPU submission
to IBM failed: timeout waiting for job <id>`. IBM queue wait
times can be long on busy devices. Options:

- Retry later when the device queue is shorter.
- Increase the timeout with `--qpu-timeout <secs>` (default is 1800).

### `--noise is not compatible with QPU backends`

Noise injection operates at the simulation layer and has no meaning for real
hardware execution. Remove `--noise` when using `--backend ibm`.

---

## 10. Examples on Hardware

The example programs run on a QPU backend as on the simulator, except for the
operations a QPU cannot perform (Section 11); each program's header says
where it runs (`runs on:`). The programs in `examples/qpu/` are written for
hardware and compile to shallow circuits. Deep circuits execute and return
counts, but on current devices noise dominates their results.
`--backend mock`, a noiseless sampler that needs no account, compiles a
program through the same pipeline (for an all-to-all device of 27 qubits)
and samples the result, so a program can be tried there first.

---

## 11. Hardware-Compatible Patterns

`CircuitBackend` rejects `qencode`, `qmixed` and state inspection with
`QpuUnsupportedOperation`. A mid-circuit `qmeas` outcome is not known while
the circuit runs, so a use of it (a branch, a gate operand, an output)
fixes it at 0 by postselection: the observation of its circuit keeps only
the shots where it read 0. A use after that circuit has run stops the
program with `OutcomeUnavailable`. No purity is known either: after
a quantum operation `df` is unknown under the default (ideal) decoherence
monitor, and a branch on it stops the program with `MonitorUnavailable`;
`--monitor predicted` estimates each register's success probability from the
device's calibration, and `df` and the `QuantumError` trap follow it.
Programs meant for hardware use these patterns instead:

- **`qprepsm` instead of `qencode`**: product-state preparation for states
  with product structure (e.g., |+>, |0>, |1> per qubit), Section 6.
- **`qptrace` to read part of a register**: the qubits it drops stay in the
  circuit, unmeasured, so observing the rest gives their marginal
  distribution, whose mode no reduction of the whole register's outcomes
  gives.
- **`qobserve` in `dist` or `prob` mode, then `hreduce`**: extract classical
  quantities (mean, mode, expectation values) from measured frequencies.

---

## 12. Architecture Overview

### 12.1 Crate Dependency Diagram

```
cqam-run (binary; optional features: ibm, ionq, iqm, gpu)
  |
  +-- cqam-as          (assembler: .cqam text and .cqb binaries)
  |
  +-- cqam-vm          (instruction executor, hfork/hmerge)
  |     |
  |     +-- cqam-core, cqam-sim
  |
  +-- cqam-sim         (SimulationBackend, noise layer)
  |     |
  |     +-- cqam-core, cqam-engine (state-vector kernels, CPU and wgpu)
  |
  +-- cqam-circuit     (CircuitBackend: buffers, compiles and submits circuits)
  |     |
  |     +-- cqam-core, cqam-micro, cqam-qpu
  |
  +-- cqam-micro       (compilation pipeline: decompose, route, native map,
  |     |               optimize, cache)
  |     +-- cqam-core, cqam-qpu
  |
  +-- cqam-qpu         (QpuBackend trait, MockQpuBackend, BayesianEstimator,
  |     |               ConvergenceCriterion, ConnectivityGraph, adaptive
  |     |               shot loop)
  |     +-- cqam-core
  |
  +-- cqam-qpu-ibm     (IbmQpuBackend, IbmRestClient, transpile, qasm emitter,
  |     |               Qiskit C FFI bindings)
  |     |               [linked only with --features ibm]
  |     +-- cqam-core, cqam-qpu
  |     +-- libqiskit   (Qiskit C API, dynamic library, external)
  |
  +-- cqam-qpu-ionq    (IonQ backend) [linked only with --features ionq]
  |     +-- cqam-core, cqam-qpu
  |
  +-- cqam-qpu-iqm     (IQM backend) [linked only with --features iqm]
        +-- cqam-core, cqam-qpu
```

### 12.2 Crate Responsibilities

| Crate | Responsibility |
|---|---|
| `cqam-core` | ISA definition, `native_ir::Circuit` IR, error types |
| `cqam-vm` | Instruction fetch-execute loop, `hfork`/`hmerge`, ISR dispatch |
| `cqam-sim` | Statevector and density-matrix quantum simulation |
| `cqam-engine` | State-vector kernels, on the CPU or on a GPU through wgpu |
| `cqam-circuit` | `CircuitBackend`: buffers quantum operations into a circuit, compiles it with `cqam-micro`, runs it on a `QpuBackend` |
| `cqam-micro` | Compilation pipeline (decompose, route, native map, optimize, cache) |
| `cqam-qpu` | QPU backend trait (`QpuBackend`), mock backend, `BayesianEstimator`, `ConvergenceCriterion`, `ConnectivityGraph`, the adaptive shot loop |
| `cqam-qpu-ibm` | IBM-specific: REST client, FFI bindings to `libqiskit`, transpilation, OpenQASM 2.0 emission, calibration parsing |
| `cqam-qpu-ionq` | IonQ-specific: REST client for IonQ Cloud, circuit translation |
| `cqam-qpu-iqm` | IQM-specific: REST client for an IQM server, circuit translation |
| `cqam-run` | CLI argument parsing, config loading, backend selection and wiring, credential resolution |

### 12.3 Feature Flag Boundaries

The `ibm` feature in `cqam-run` gates exactly one dependency: `cqam-qpu-ibm`.
All IBM-specific code is isolated inside that crate or behind `#[cfg(feature = "ibm")]`
guards in `runner.rs`. The rest of the workspace compiles identically with or
without the feature.

This boundary means that the `libqiskit` dynamic library is required when:

1. `cqam-qpu-ibm` is compiled: with `-p cqam-qpu-ibm`, `--workspace`, or
   `cqam-run` built with `--features ibm` (it is not a default member, so
   `cargo build` and `cargo test` leave it out), AND
2. The resulting binary is launched (link-time search happens at runtime for
   dynamic libraries on macOS and Linux).

The rest of the workspace builds and tests without a Qiskit installation.

### 12.4 Key Source Files

| File | Role |
|---|---|
| `cqam-qpu-ibm/src/backend.rs` | `IbmQpuBackend`: QpuBackend impl, submit through the shared shot loop, `from_device`, `with_poll_timeout` |
| `cqam-qpu-ibm/src/rest.rs` | `IbmRestClient`: IAM auth, CRN discovery, job lifecycle, retry policy, result parsing |
| `cqam-qpu-ibm/src/qasm.rs` | OpenQASM 2.0 emitter: `circuit_to_qasm3`, `write_f64` |
| `cqam-qpu-ibm/src/ffi.rs` | Raw FFI bindings: `QkCircuit`, `QkTarget`, `QkGate` constants, `extern "C"` |
| `cqam-qpu-ibm/src/safe.rs` | Safe owners of the Qiskit handles |
| `cqam-qpu-ibm/src/convert.rs` | `native_to_qk`: native IR to `QkCircuit` |
| `cqam-qpu-ibm/src/transpile.rs` | `QkTarget` builders (global, calibrated, device-specific), 3 transpile entry points |
| `cqam-qpu-ibm/src/calibration.rs` | `IbmCalibrationData`: parsing of the device properties |
| `cqam-qpu-ibm/build.rs` | Locates, or clones and builds, `libqiskit` |
| `cqam-circuit/src/lib.rs` | `CircuitBackend`: gate buffering, `WireAllocator`, gate recognition, U3 by ZYZ (`cqam_core::circuit_ir::Zyz`) |
| `cqam-micro/src/decompose/mod.rs` | Kernel decomposition dispatch, `PrepProduct` decompose |
| `cqam-micro/src/decompose/controlled.rs` | `add_control` wrapper, Toffoli |
| `cqam-micro/src/decompose/grover.rs` | MCZ and MCX with one ancilla, RCCX, diffusion and Grover iteration |
| `cqam-micro/src/routing.rs` | SABRE layout and routing |
| `cqam-micro/src/optimize.rs` | Peephole optimizer |
| `cqam-micro/src/native_map.rs` | Native gate mapping (SX, X, Rz, CX), U3 decompose, depth calculation |
| `cqam-qpu/src/adaptive.rs` | The adaptive shot loop every QPU backend runs |
| `cqam-qpu/src/estimator.rs` | `BayesianEstimator`: convergence and batch sizes |
| `cqam-run/src/runner.rs` | `resolve_ibm_token`, `build_ibm_qpu`, `with_poll_timeout` wiring |
