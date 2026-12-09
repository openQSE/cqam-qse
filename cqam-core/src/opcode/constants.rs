//! Opcode byte constants and format-level limits for the CQAM ISA.
//!
//! Contains the opcode table (the `op` constants, `OPCODES` and `mnemonic`)
//! and the bit-width limits used by the encoder and decoder.

/// The opcode table: each instruction's mnemonic and opcode byte, once.
///
/// It defines the `op` constants, [`OPCODES`] and [`mnemonic`], and a
/// duplicate opcode byte fails the build.
macro_rules! opcode_table {
    ($($name:ident = $code:literal,)*) => {
        /// Opcode byte constants for every ISA instruction.
        ///
        /// Grouped by domain with reserved gaps for future expansion.
        /// See `reference/opcodes.md` for the complete opcode table.
        pub mod op {
            $(
                #[doc = concat!("`", stringify!($name), "`")]
                pub const $name: u8 = $code;
            )*
        }

        /// Every assigned opcode and its mnemonic (uppercase), in table order.
        pub const OPCODES: &[(u8, &str)] = &[$(($code, stringify!($name))),*];
    };
}

opcode_table! {
    // -- NOP (0x00) -----------------------------------------------------------
    NOP = 0x00,

    // -- Integer operations (0x01-0x11) ---------------------------------------
    IADD = 0x01,
    ISUB = 0x02,
    IMUL = 0x03,
    IDIV = 0x04,
    IMOD = 0x05,
    IAND = 0x06,
    IOR = 0x07,
    IXOR = 0x08,
    INOT = 0x09,
    ISHL = 0x0A,
    ISHR = 0x0B,
    ILDI = 0x0C,
    ILDM = 0x0D,
    ISTR = 0x0E,
    IEQ = 0x0F,
    ILT = 0x10,
    IGT = 0x11,

    // -- Float operations (0x12-0x1B) -----------------------------------------
    FADD = 0x12,
    FSUB = 0x13,
    FMUL = 0x14,
    FDIV = 0x15,
    FLDI = 0x16,
    FLDM = 0x17,
    FSTR = 0x18,
    FEQ = 0x19,
    FLT = 0x1A,
    FGT = 0x1B,

    // -- Complex operations (0x1C-0x22) ---------------------------------------
    ZADD = 0x1C,
    ZSUB = 0x1D,
    ZMUL = 0x1E,
    ZDIV = 0x1F,
    ZLDI = 0x20,
    ZLDM = 0x21,
    ZSTR = 0x22,

    // -- Type conversions (0x23-0x26) -----------------------------------------
    CVTIF = 0x23,
    CVTFI = 0x24,
    CVTFZ = 0x25,
    CVTZF = 0x26,

    // -- Control flow (0x27-0x2C) ---------------------------------------------
    JMP = 0x27,
    JIF = 0x28,
    CALL = 0x29,
    RET = 0x2A,
    HALT = 0x2B,
    LABEL = 0x2C,

    // -- Interrupt handling (0x2D-0x2E) ---------------------------------------
    RETI = 0x2D,
    SETIV = 0x2E,

    // -- Environment call (0x2F) -----------------------------------------------
    ECALL = 0x2F,

    // -- Quantum operations (0x30-0x34) ---------------------------------------
    QPREP = 0x30,
    QKERNEL = 0x31,
    QOBSERVE = 0x32,
    QLOAD = 0x33,
    QSTORE = 0x34,

    // -- Register-indirect memory (0x35-0x37, 0x3C-0x3E) ---------------------
    ILDX = 0x35,
    ISTRX = 0x36,
    FLDX = 0x37,
    FSTRX = 0x3C,
    ZLDX = 0x3D,
    ZSTRX = 0x3E,

    // -- Quantum kernel operations (0x40-0x44) --------------------------------
    // 0x40 reserved (was QSAMPLE, removed: violates physical realism)
    QKERNELF = 0x41,
    QKERNELZ = 0x42,
    QPREPR = 0x43,
    QENCODE = 0x44,

    // -- Masked register-level gate operations (0x45-0x47) --------------------
    QHADM = 0x45,
    QFLIP = 0x46,
    QPHASE = 0x47,

    // -- Qubit-level gate operations (0x48-0x4A) ------------------------------
    QCNOT = 0x48,
    QROT = 0x49,
    QMEAS = 0x4A,

    // -- Extended quantum operations (0x4B-0x4E) ------------------------------
    QTENSOR = 0x4B,
    QCUSTOM = 0x4C,
    QCZ = 0x4D,
    QSWAP = 0x4E,

    // -- Mixed-state, parity, partial-trace, reset, and float math (0x4F-0x57) -
    QMIXED = 0x4F,
    QMEASP = 0x50,
    QPREPN = 0x51,
    FSIN = 0x52,
    FCOS = 0x53,
    FATAN2 = 0x54,
    FSQRT = 0x55,
    QPTRACE = 0x56,
    QRESET = 0x57,

    // -- Product state preparation (0x5D-0x5E) --------------------------------
    QPREPS = 0x5D,
    QPREPSM = 0x5E,
    QINFO = 0x5F,

    // -- Configuration query (0x58) -------------------------------------------
    IQCFG = 0x58,

    // -- Thread configuration (0x59-0x5C) -------------------------------------
    ICCFG = 0x59,
    ITID = 0x5A,
    HATMS = 0x5B,
    HATME = 0x5C,

    // -- Integer increment/decrement (0x60-0x61) ------------------------------
    IINC = 0x60,
    IDEC = 0x61,

    // -- Register move (0x62-0x64) -------------------------------------------
    IMOV = 0x62,
    FMOV = 0x63,
    ZMOV = 0x64,

    // -- Quantum register handle swap (0x65) ----------------------------------
    QXCH = 0x65,

    // -- Conditional jump extensions (0x66-0x6A) ------------------------------
    ICMP = 0x66,
    ICMPI = 0x67,
    JMPFN = 0x68,
    JGT = 0x69,
    JLE = 0x6A,

    // -- Quantum queries, float form, and the Pauli frame (0x6B-0x6C) --------
    QINFOF = 0x6B,
    QFRAME = 0x6C,

    // -- Hybrid operations (0x38-0x3B) ----------------------------------------
    HFORK = 0x38,
    HMERGE = 0x39,
    JMPF = 0x3A,
    HREDUCE = 0x3B,
}

/// [`OPCODES`] indexed by opcode byte. Building it checks that no byte is
/// assigned twice.
const MNEMONICS: [Option<&str>; 256] = {
    let mut table = [None; 256];
    let mut i = 0;
    while i < OPCODES.len() {
        let (code, name) = OPCODES[i];
        assert!(table[code as usize].is_none(), "an opcode byte is assigned twice");
        table[code as usize] = Some(name);
        i += 1;
    }
    table
};

/// Return the mnemonic string for an opcode byte, or `None` if unrecognized.
///
/// # Examples
///
/// ```
/// use cqam_core::opcode::{mnemonic, op};
/// assert_eq!(mnemonic(op::IADD), Some("IADD"));
/// assert_eq!(mnemonic(0xFF), None);
/// ```
pub fn mnemonic(opcode: u8) -> Option<&'static str> {
    MNEMONICS[opcode as usize]
}

// =============================================================================
// Format helper constants
// =============================================================================

/// Maximum value for a 4-bit register index (R/F/Z files).
pub(super) const MAX_REG4: u8 = 15;

/// Maximum value for a 3-bit register index (Q/H files).
pub(super) const MAX_REG3: u8 = 7;

/// How many Z registers qpreps reads its amplitude pairs from (z0-z7): a
/// word needs z_start + 2*count <= 8.
pub(crate) const QPREPS_Z_REGS: u32 = 8;

/// Maximum value for a 6-bit shift amount.
pub(super) const MAX_SHIFT: u8 = 63;

/// Maximum value for a 5-bit kernel ID.
pub(super) const MAX_KERNEL: u8 = 31;

/// Maximum value for a 5-bit function ID.
pub(super) const MAX_FUNC: u8 = 31;

/// Maximum value for a 2-bit mode field.
pub(super) const MAX_MODE: u8 = 3;

/// Maximum value for a 3-bit distribution ID.
pub(super) const MAX_DIST: u8 = 7;

/// Maximum value for a 2-bit file selector field.
pub(super) const MAX_FILE_SEL: u8 = 2;

/// Maximum value for a 16-bit address.
pub(super) const MAX_ADDR16: u32 = 0xFFFF;

/// Maximum value for a 20-bit address: the last CMEM cell.
pub(super) const MAX_ADDR20: u32 = 0x000F_FFFF;

/// Maximum value for a 24-bit address.
pub(super) const MAX_ADDR24: u32 = 0x00FF_FFFF;
