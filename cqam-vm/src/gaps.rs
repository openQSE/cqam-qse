//! Counters for the hardware-gap report that belong to no other module.
//!
//! The report (`cqam-run --resources`) says how a run relied on features
//! hardware may lack. Measurement feedback is counted with the measurement
//! tags ([`crate::tags::OutcomeUses`]), the decoherence monitor in
//! [`crate::decoherence`]; the rest is here.

/// The joint parity measurements (`qmeasp`) a thread made. Some schemes
/// measure a parity natively (lattice surgery, Mølmer–Sørensen gates);
/// elsewhere a CNOT ladder gathers it onto one qubit, which is read out,
/// and the ladder is undone: 2(k - 1) CNOTs for k qubits, each with its
/// error.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ParityStats {
    /// Parity measurements made.
    pub measurements: u64,
    /// The CNOTs their ladders take.
    pub ladder_cnots: u64,
    /// The most qubits one parity covered.
    pub widest: usize,
}

impl ParityStats {
    /// Count a parity measurement of `qubits` qubits.
    pub fn count(&mut self, qubits: usize) {
        self.measurements += 1;
        self.ladder_cnots += 2 * (qubits.max(1) as u64 - 1);
        self.widest = self.widest.max(qubits);
    }

    /// Add another thread's counts.
    pub fn add(&mut self, other: &ParityStats) {
        self.measurements += other.measurements;
        self.ladder_cnots += other.ladder_cnots;
        self.widest = self.widest.max(other.widest);
    }
}
