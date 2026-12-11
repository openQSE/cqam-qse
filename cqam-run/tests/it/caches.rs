//! The caches: what they hold, what `--verbose` says of them, and that
//! turning them off (`--no-cache`) changes no output.

use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Each call writes its own file, as tests run in parallel.
static CALLS: AtomicUsize = AtomicUsize::new(0);

/// Run cqam-run on `program` with `args`: (exit status, stdout, stderr).
fn run(program: &str, args: &[&str]) -> (Option<i32>, String, String) {
    let dir = std::env::temp_dir().join(format!("cqam-run-caches-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let call = CALLS.fetch_add(1, Ordering::Relaxed);
    let path = dir.join(format!("program-{call}.cqam"));
    std::fs::write(&path, program).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_cqam-run")).arg(&path).args(args).output().unwrap();
    let text = |bytes: &[u8]| String::from_utf8_lossy(bytes).to_string();
    (out.status.code(), text(&out.stdout), text(&out.stderr))
}

/// The same circuit observed three times, its distribution printed each
/// time.
const THRICE: &str = "\
    ildi r5, 0
again:
    qprep q0, uniform
    qobserve h0, q0
    ildi r0, 0
    ildi r1, 0
    ecall print_hist
    iinc r5
    icmpi r5, 3
    jlt again
    halt
";

/// The mock QPU compiles and simulates a repeated circuit once;
/// `--verbose` counts the caches' hits and misses.
#[test]
fn a_repeated_circuit_is_compiled_and_simulated_once() {
    let (status, _, stderr) = run(THRICE, &["--backend", "mock", "--seed", "1", "--verbose"]);
    assert_eq!(status, Some(0), "{stderr}");
    assert!(
        stderr.contains("Cache of compiled circuits: 2 hits, 1 miss, 0 evictions; "),
        "{stderr}"
    );
    assert!(
        stderr.contains("Cache of the mock QPU's distributions: 2 hits, 1 miss, 0 evictions\n"),
        "{stderr}"
    );
}

/// `--no-cache` compiles every circuit anew, and the output is the same.
#[test]
fn no_cache_compiles_anew_with_the_same_output() {
    let args = ["--backend", "mock", "--seed", "1", "--verbose"];
    let (status, cached, stderr) = run(THRICE, &args);
    assert_eq!(status, Some(0), "{stderr}");
    let (status, uncached, stderr) = run(THRICE, &[&args[..], &["--no-cache"]].concat());
    assert_eq!(status, Some(0), "{stderr}");
    assert!(
        stderr.contains("Cache of compiled circuits (off: --no-cache): 0 hits, 3 misses, "),
        "{stderr}"
    );
    assert!(
        stderr
            .contains("Cache of the mock QPU's distributions (off: --no-cache): 0 hits, 3 misses"),
        "{stderr}"
    );
    assert_eq!(cached, uncached);
}

/// A random section: a deterministic prefix, then qubit 0 measured
/// mid-circuit, then the register observed.
const RANDOM_SECTION: &str = "\
    ildi r1, 3
    ildi r3, 1
    fldi f1, 1
    qprep q0, zero
    qhadm q0, q0, r1
    qrot q0, q0, r3, y, f1
    ildi r4, 0
    qmeas r5, q0, r4
    qobserve h0, q0
    ildi r0, 0
    ildi r1, 0
    ecall print_hist
    halt
";

/// In shot mode, a random section's shots replay from its first
/// stochastic instruction, all but the last; with `--no-cache` from the
/// section's start, with the same output.
#[test]
fn shots_replay_from_a_checkpoint_with_the_same_output() {
    let args = ["--seed", "3", "--shots", "300", "--verbose"];
    let (status, cached, stderr) = run(RANDOM_SECTION, &args);
    assert_eq!(status, Some(0), "{stderr}");
    assert!(
        stderr.contains("Cache of section checkpoints: 298 hits, 1 miss, 0 evictions"),
        "{stderr}"
    );
    let (status, uncached, stderr) = run(RANDOM_SECTION, &[&args[..], &["--no-cache"]].concat());
    assert_eq!(status, Some(0), "{stderr}");
    assert!(
        stderr.contains("Cache of section checkpoints (off: --no-cache): 0 hits, 299 misses"),
        "{stderr}"
    );
    assert_eq!(cached, uncached);
    assert!(cached.matches(" : ").count() > 1, "several outcomes: {cached}");
}

/// Trajectory noise draws at any gate, so a section's shots replay from
/// its start.
#[test]
fn trajectory_noise_takes_no_checkpoint() {
    let args = ["--seed", "3", "--shots", "50", "--verbose", "--noise", "superconducting"];
    let args = [&args[..], &["--noise-method", "trajectory"]].concat();
    let (status, _, stderr) = run(RANDOM_SECTION, &args);
    assert_eq!(status, Some(0), "{stderr}");
    assert!(stderr.contains("Cache of section checkpoints: 0 hits, 49 misses"), "{stderr}");
}

/// The 2-qubit shift k -> k + 1 mod 4 built in CMEM, applied three times:
/// |0> -> |3>.
const SHIFT_THRICE: &str = "\
#! qubits 2
.equ matrix, 4096
.code
    fldi f2, 1
    ildi r14, 3
    ildi r4, 0
fill:
    iinc r5, r4
    iand r5, r5, r14
    ishl r5, r5, 2
    iadd r5, r5, r4
    iadd r5, r5, r5
    ildi r6, @matrix
    iadd r5, r5, r6
    fstrx f2, r5
    iinc r4
    icmpi r4, 4
    jlt fill
    qprep q0, zero
    ildi r7, 4
    ildi r8, 0
apply:
    qcustom q0, q0, r6, r7
    iinc r8
    icmpi r8, 3
    jlt apply
    qobserve h0, q0
    ildi r0, 0
    ildi r1, 0
    ecall print_hist
    halt
";

/// A repeated qcustom matrix is checked for unitarity once; with
/// `--no-cache` every time, with the same output. A run that looks
/// nothing up in a cache prints no line for it.
#[test]
fn a_repeated_qcustom_matrix_is_checked_once() {
    let (status, cached, stderr) = run(SHIFT_THRICE, &["--verbose"]);
    assert_eq!(status, Some(0), "{stderr}");
    assert!(stderr.contains("Cache of qcustom matrices found unitary: 2 hits, 1 miss"), "{stderr}");
    assert!(!stderr.contains("section checkpoints"), "{stderr}");
    let (status, uncached, stderr) = run(SHIFT_THRICE, &["--verbose", "--no-cache"]);
    assert_eq!(status, Some(0), "{stderr}");
    assert!(stderr.contains("(off: --no-cache): 0 hits, 3 misses"), "{stderr}");
    assert_eq!(cached, uncached);
    assert!(cached.contains("|11>"), "{cached}");
}

/// THRICE on four threads.
const THRICE_ON_FOUR_THREADS: &str = "\
#! threads 4
    hfork
    ildi r5, 0
again:
    qprep q0, uniform
    qobserve h0, q0
    ildi r0, 0
    ildi r1, 0
    ecall print_hist
    iinc r5
    icmpi r5, 3
    jlt again
    hmerge
    halt
";

/// The hits and misses `--verbose` prints for the cache named `name`.
fn counts(stderr: &str, name: &str) -> (u64, u64) {
    let line = stderr
        .lines()
        .find(|l| l.starts_with(&format!("Cache of {name}: ")))
        .unwrap_or_else(|| panic!("no line for {name}: {stderr}"));
    let number = |word: &str| -> u64 {
        let words: Vec<&str> = line.split([' ', ',', ';']).filter(|w| !w.is_empty()).collect();
        let at = words.iter().position(|w| w.starts_with(word)).unwrap();
        words[at - 1].parse().unwrap()
    };
    (number("hit"), number("miss"))
}

/// The threads' backends share the compiled circuits: the counts are all
/// the threads', and a thread compiles the circuit only if it looked
/// before any other had compiled it. The output is the same without.
#[test]
fn threads_share_the_compiled_circuits() {
    let args = ["--backend", "mock", "--seed", "1", "--verbose"];
    let (status, cached, stderr) = run(THRICE_ON_FOUR_THREADS, &args);
    assert_eq!(status, Some(0), "{stderr}");
    let (hits, misses) = counts(&stderr, "compiled circuits");
    assert_eq!(hits + misses, 12, "{stderr}");
    assert!((1..=4).contains(&misses), "{stderr}");
    let (status, uncached, stderr) =
        run(THRICE_ON_FOUR_THREADS, &[&args[..], &["--no-cache"]].concat());
    assert_eq!(status, Some(0), "{stderr}");
    assert_eq!(cached, uncached);
}

/// The predicted monitor compiles each op on its own, through the op
/// cache: the circuit cache counts the program's circuits alone, as
/// without the monitor. The output is the same without the caches.
#[test]
fn the_monitors_compiles_go_through_the_op_cache() {
    let args = ["--backend", "mock", "--seed", "1", "--verbose", "--monitor", "predicted"];
    let (status, cached, stderr) = run(THRICE, &args);
    assert_eq!(status, Some(0), "{stderr}");
    assert_eq!(counts(&stderr, "compiled circuits"), (2, 1), "{stderr}");
    let (hits, misses) = counts(&stderr, "compiled ops");
    assert!(hits > 0 && misses > 0, "{stderr}");
    let (status, uncached, stderr) = run(THRICE, &[&args[..], &["--no-cache"]].concat());
    assert_eq!(status, Some(0), "{stderr}");
    assert_eq!(cached, uncached);
}

/// A sweep: one rotation, its angle 0.1 larger each of five passes.
const SWEEP: &str = "\
    fldi f1, 0
    fldi f9, 1
    fldi f10, 10
    fdiv f9, f9, f10
    ildi r3, 0
    ildi r5, 0
again:
    qprep q0, zero
    qrot q0, q0, r3, y, f1
    qobserve h0, q0
    ildi r0, 0
    ildi r1, 0
    ecall print_hist
    fadd f1, f1, f9
    iinc r5
    icmpi r5, 5
    jlt again
    halt
";

/// A sweep's circuits differ in an angle alone: the second pass compiles
/// the template, and the last three bind it. The output is the same
/// without the caches.
#[test]
fn a_sweep_binds_a_template() {
    let args = ["--backend", "mock", "--seed", "1", "--verbose"];
    let (status, cached, stderr) = run(SWEEP, &args);
    assert_eq!(status, Some(0), "{stderr}");
    assert_eq!(counts(&stderr, "circuit templates"), (3, 2), "{stderr}");
    assert_eq!(counts(&stderr, "compiled circuits"), (0, 5), "{stderr}");
    let (status, uncached, stderr) = run(SWEEP, &[&args[..], &["--no-cache"]].concat());
    assert_eq!(status, Some(0), "{stderr}");
    assert_eq!(cached, uncached);
}
