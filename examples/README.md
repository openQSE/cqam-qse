# CQAM example programs

Each program here does one thing a reader can name, prints what it found
next to the exact value, and ends with `check: ok`, or with `check: failed`
and exit status 1 (`ecall exit`).
The folders are in reading order: the tour introduces the machine, the
protocols put a few qubits to work, the algorithms solve problems, the
hybrid programs let measurements steer the computation, the variational
ones tune a quantum state with a classical optimizer, the simulation ones
evolve a state under a Hamiltonian, the error-correction ones protect a
state from errors, the noise ones measure noise and mitigate it, the
parallel ones split hybrid work over threads, and the qpu folder runs on
hardware.

Run a program with cqam-run:

```bash
cargo run --bin cqam-run -- examples/tour/hello.cqam
cargo run --bin cqam-run -- examples/protocols/ghz_witness.cqam --qubits 9
cargo run --bin cqam-run -- examples/qpu/ghz.cqam --backend mock
```

and step through one with cqam-dbg:

```bash
cargo run --bin cqam-dbg -- examples/protocols/teleportation.cqam
```

## Reading a program

The comment at the top of each program explains the idea, then gives:

- `# qubits:` how many qubits it uses. Programs that read the count with
  `iqcfg` run at any width the range allows: try `--qubits N`.
- `runs on:` the simulator only, or a QPU too (`--backend mock`, `ionq`,
  `iqm`, `ibm`). On a QPU an outcome used in the middle of a circuit reads
  0, fixed by postselection (see the main README): a program whose result
  holds on that path runs there, at the cost of the shots discarded. One
  that gathers statistics over such outcomes, or loops until one reads 1,
  or loads arbitrary amplitudes, runs on the simulator only.
- `# expect:` lines the output contains, in order, with `--seed 1`.
- `# args:` the arguments of the run the expectations describe, such as a
  noise model.
- `# also:` other runs that must print `check: ok`, such as `--shots 1000`
  or `--backend mock`.

The tests run every program as its header says (cqam-run's `examples_run`)
and step each through the debugger to the same verdict (cqam-dbg's
`examples_debugged`).

Programs work on whole registers where they can: a diagonal phase is one
`qkernel diag`, a permutation one `qkernel perm`, a GHZ state one
`qprep ghzs`. The qubit-level instructions appear where the qubit is the
point, as in the protocols.

## tour/: the machine, one area at a time

| Program | What it shows |
|---------|---------------|
| `hello.cqam` | registers, `.data`, a loop, `print_str` and `print_char`, complex numbers, an exit status |
| `qrng.cqam` | the first quantum program: random numbers whose statistics are checked |
| `printing.cqam` | `qobserve` in dist, prob and sample mode; `print_hist` as tables, bars and side by side; reductions |
| `flags.cqam` | the program state word after each instruction; branching on flags |
| `traps.cqam` | arithmetic traps and a handler that lets the program go on |
| `kernels.cqam` | each kernel on a state that shows what it does |
| `gates.cqam` | the qubit-level gates, each next to the kernel it equals |
| `complex.cqam` | a discrete Fourier transform in complex registers against `qift` |
| `mixed_states.cqam` | ensembles from `qmixed` against superpositions; `qptrace` |
| `quantum_traps.cqam` | the quantum error trap, fired by a partial trace and by noise |
| `threads.cqam` | `hfork`, `itid`, `iccfg`, output in thread order, and an atomic section per thread |

## protocols/: entanglement at work

| Program | What it shows |
|---------|---------------|
| `ghz_witness.cqam` | a GHZ state on n qubits and a fidelity bound that shows it is entangled |
| `ghz_dynamic.cqam` | a GHZ state by a CNOT ladder or by fused Bell pairs and one layer of feedback: the latency at which constant depth pays, and the dynamic device conditioning the flips on outcomes |
| `teleportation.cqam` | a qubit's state sent with a bell pair and two classical bits |
| `superdense_coding.cqam` | two classical bits sent with one qubit; a word sent this way |
| `chsh.cqam` | the CHSH inequality: S = 2 sqrt(2) against the classical bound 2 |
| `bb84.cqam` | quantum key distribution, and the error rate an eavesdropper causes |
| `entanglement_swapping.cqam` | two qubits that never met left as a bell pair |
| `repeater_chain.cqam` | k bell pairs joined by `qtensor`, k - 1 swaps side by side, and the ends' Pauli frame kept as two bits |
| `entanglement_distillation.cqam` | DEJMPS distillation to three levels against its recurrence: the pairs each level costs, the Bell pairs its trips to quantum memory spend, and how long a stored pair may wait |
| `mbqc_photonic.cqam` | a rotation by measurements on a photonic cluster fused from 3-photon chains: adaptive angles and retried fusions with feedback, or 1 run in 32 kept without |
| `distributed_cnot.cqam` | a CNOT between two QPUs by gate teleportation, a Bell pair each, and the pairs a controller saves by knowing a control's basis state: tracked from the program, or exact |

## algorithms/: the textbook algorithms

Each algorithm runs on a problem whose answer the program also computes
classically, and checks that the two agree.

| Program | What it shows |
|---------|---------------|
| `deutsch_jozsa.cqam` | constant or balanced with one query; the oracle as one diagonal kernel |
| `bernstein_vazirani.cqam` | an n-bit secret from one query, against n classically |
| `simon.cqam` | a two-to-one function's period from about n queries: GF(2) elimination of the measured equations |
| `grover.cqam` | search in about sqrt(N) queries; the overshoot; a predicate oracle with many targets |
| `qft.cqam` | the QFT reads a frequency from the phases; a frequency between two spreads |
| `phase_estimation.cqam` | an eigenphase to m bits, the error halving per qubit; a superposition collapses to one |
| `quantum_counting.cqam` | how many items a predicate marks, by phase estimation of Grover's iteration |
| `amplitude_estimation.cqam` | pi from a quarter disc without the QFT: the error falls like 1/queries, Monte Carlo's like 1/sqrt |
| `shor.cqam` | 15 and 21 factored: order finding, continued fractions, gcd, and the cases that need another try |
| `quantum_walk.cqam` | a coined walk spreads like t, a random walk like sqrt(t): variance/t^2 tends to 1 - 1/sqrt(2) |
| `swap_test.cqam` | the overlap of two states from one ancilla, where measuring the states themselves cannot tell them apart |
| `reversible_adder.cqam` | addition as a permutation: sums of basis states, of a superposition, and the subtractor that undoes it |
| `quantum_tomography.cqam` | each qubit's Bloch vector from three measurement settings; a qubit of a GHZ state alone is mixed |
| `hhl.cqam` | the screened Poisson equation on a ring solved into a state: too few clock qubits miss the smallest eigenvalue, then the error halves per qubit; the success probability gives the solution's norm |
| `qsp.cqam` | quantum signal processing: zero phases give Chebyshev polynomials, which is Grover's search and its overshoot; the fixed-point phases succeed at every marked fraction above a bound, on one signal qubit and in the n-qubit search alike |

## hybrid/: measurements that steer the computation

| Program | What it shows |
|---------|---------------|
| `iterative_qpe.cqam` | phase estimation with one ancilla: each bit measured corrects the next round; without the corrections it fails |
| `bbht_search.cqam` | Grover search without knowing how many items are marked: random iteration counts, each outcome checked, and when to give up |
| `durr_hoyer.cqam` | the minimum of N values by searches for something smaller: about ln N improvements, about 11 sqrt(N) queries |
| `repeat_until_success.cqam` | an exact rotation by arccos(3/5) from a circuit that fails 3 times in 8, knows it, and undoes the failure |
| `magic_state_t.cqam` | T gates by magic-state injection, in the three tiers a device offers: feedback (a chain of reactions), deferred (a controlled-S per T, itself non-Clifford) and postselection (2^-t of the runs kept) |
| `sequential_readout.cqam` | Wald's sequential test with the readout errors in its likelihoods, shot by shot or in batches: fewer round trips for a few more shots |

## variational/: quantum states in classical optimization and learning

| Program | What it shows |
|---------|---------------|
| `vqe.cqam` | the ground-state energy of the Ising ring from above: the energy measured in two settings, gradient descent on the ansatz's angles |
| `adapt_vqe.cqam` | the same ground state with an ansatz grown by gradients: a pool chosen by the symmetries, exact gradients from parameter shifts, Rotosolve, and the energies it costs |
| `qaoa_maxcut.cqam` | QAOA at one layer on a random graph: a grid search of its two angles, <C> and P(a maximum cut) against random partitions, <C> against its closed form, and samples |
| `quantum_kernel.cqam` | data mapped to states, their overlap measured by compute-uncompute, and test points classified by it |
| `variational_classifier.cqam` | XOR learned by a two-qubit circuit trained with parameter-shift gradients; without the entangling CZ it cannot be |

## simulation/: time evolution

| Program | What it shows |
|---------|---------------|
| `trotter.cqam` | exp(-iHt) from steps of its two parts: the first-order error halves when the steps double, the second-order error quarters |
| `spectroscopy.cqam` | a molecule's vibrational levels from the Fourier transform of a signal the Hadamard test measures |
| `noise_aware_trotter.cqam` | how many Trotter steps a noisy device affords, chosen from its calibration (the predicted monitor) against the true best, and a drifted calibration that promises too much |

## error_correction/: errors found and undone

| Program | What it shows |
|---------|---------------|
| `bitflip_code.cqam` | a qubit spread over three: parity checks find a flip without reading the state, and undo it; two flips defeat the code |
| `phaseflip_code.cqam` | the bit-flip code through Hadamards corrects phase flips; a small rotation is digitized and corrected; an X slips through as a logical Z |
| `syndrome_rounds.cqam` | a logical bit kept through rounds of flips and misread syndromes: a decoder that waits for a syndrome to repeat beats one that trusts each round, and gains from a larger code |
| `realtime_decoding.cqam` | the decoder backlog: rounds every microsecond, a decoder whose time grows with the defects, and T gates that wait; bounded when rho/k < 1, growing at every T gate when not |
| `error_detection_flag.cqam` | the [[4,2,2]] code's syndrome as a decoherence flag a device can report, against the ideal monitor's jumps: most caught, a few false alarms, and the kept runs' logical error an order lower |

## noise/: errors measured and mitigated

These run with a noise model (`--noise`), or on a QPU, which brings its own.

| Program | What it shows |
|---------|---------------|
| `readout_mitigation.cqam` | each qubit's misread rates from two calibration runs; a GHZ state's populations and correlation corrected by the inverse confusion matrix, as one reduction each |
| `monitor_comparison.cqam` | three decoherence monitors on one circuit: the calibration's estimate (free), a SWAP test on two copies (shots), the exact purity; with a drifted calibration (`--calibration`) the SWAP test catches the estimate's error |
| `erasure_flag.cqam` | a repetition code that knows where its errors are: heralded leaks as erasures, d - 1 corrected against (d - 1)/2 flips, and the logical error as the detector's efficiency falls |
| `zero_noise_extrapolation.cqam` | a circuit folded to 3 and 5 times its noise, extrapolated back to none: linear, Richardson and exponential fits, and the noise that decides between them |
| `depth_decay.cqam` | randomized benchmarking: random Clifford layers and their inverse decay as A p^m + 1/2; p, the gates' error, does not change when the preparation errs |

## parallel/: hybrid work split over threads

Each program adapts to the thread count (`--threads N`, read with `iccfg`)
and checks its result whatever the count.

| Program | What it shows |
|---------|---------------|
| `parallel_shots.cqam` | 4000 shots split over the threads, each with its own random stream, merged into one histogram checked against the binomial |
| `parameter_sweep.cqam` | H2's binding curve: integrals computed classically at each bond length, the energy measured, bond lengths split over the threads, a coarse scan and a fine one around its merged minimum; correlation lengthens the bond, and only the correlated energy parts into two atoms |
| `multistart_qaoa.cqam` | QAOA at depth 2 climbed from 12 random starts by a damped Newton method, the starts split over the threads: the maxima they reach, the odds that k starts all miss the best, each end checked to be a maximum |

## qpu/: programs for hardware

| Program | What it shows |
|---------|---------------|
| `ghz.cqam` | a GHZ state and its population: the first program to run on a new QPU |
| `teleportation.cqam` | teleportation with deferred measurement, which a QPU can run |

## noise_profiles/

Noise models for `--noise` (a profile name, or a path to one of these
files): superconducting transmons, trapped ions, neutral atoms, silicon
spins and photonic fusion, and a superconducting processor whose errors
are mostly heralded erasures (`superconducting_erasure.toml`). See the
README's noise section for the fields.
