//! RegisterSnapshot for change detection between execution steps.
//!
//! A lightweight copy of all classical register values taken before each step,
//! used to detect which values changed after execution.

use cqam_vm::context::ExecutionContext;
use cqam_vm::psw::ProgramStateWord;

/// A snapshot of all classical register values and PSW flags at a point in time.
///
/// Used to diff against the current state after an instruction executes, so
/// the STATE pane can highlight changed values.
#[derive(Debug, Clone)]
pub struct RegisterSnapshot {
    /// Integer register values: R0--R15.
    pub iregs: [i64; 16],
    /// Float register values: F0--F15.
    pub fregs: [f64; 16],
    /// Complex register values: Z0--Z15.
    pub zregs: [(f64, f64); 16],
    /// PSW flags by flag ID (`ProgramStateWord::get_flag`): ZF, NF, OF, PF,
    /// QF, SF, EF, HF, DF, CF, FK, MG, IF, AF, NW.
    pub psw_flags: [bool; ProgramStateWord::FLAG_COUNT],
}

impl RegisterSnapshot {
    /// Create a snapshot from the current execution context.
    pub fn capture(ctx: &ExecutionContext) -> Self {
        let mut iregs = [0i64; 16];
        iregs.copy_from_slice(ctx.iregs.as_slice());

        let mut fregs = [0.0f64; 16];
        fregs.copy_from_slice(ctx.fregs.as_slice());

        let mut zregs = [(0.0f64, 0.0f64); 16];
        zregs.copy_from_slice(ctx.zregs.as_slice());

        let psw_flags = std::array::from_fn(|id| ctx.psw.get_flag(id as u8));

        Self { iregs, fregs, zregs, psw_flags }
    }

    /// Check if integer register `idx` changed between this snapshot and current state.
    pub fn ireg_changed(&self, ctx: &ExecutionContext, idx: usize) -> bool {
        idx < 16 && self.iregs[idx] != ctx.iregs.as_slice()[idx]
    }

    /// Check if float register `idx` changed between this snapshot and current state.
    pub fn freg_changed(&self, ctx: &ExecutionContext, idx: usize) -> bool {
        idx < 16 && self.fregs[idx] != ctx.fregs.as_slice()[idx]
    }

    /// Check if complex register `idx` changed between this snapshot and current state.
    pub fn zreg_changed(&self, ctx: &ExecutionContext, idx: usize) -> bool {
        if idx >= 16 {
            return false;
        }
        let (old_re, old_im) = self.zregs[idx];
        let (new_re, new_im) = ctx.zregs.as_slice()[idx];
        old_re != new_re || old_im != new_im
    }

    /// Check if PSW flag `flag_id` changed between this snapshot and current state.
    pub fn psw_flag_changed(&self, ctx: &ExecutionContext, flag_id: usize) -> bool {
        if flag_id >= ProgramStateWord::FLAG_COUNT {
            return false;
        }
        let current = ctx.psw.get_flag(flag_id as u8);
        self.psw_flags[flag_id] != current
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cqam_core::instruction::{FlagId, Instruction};

    fn make_ctx() -> ExecutionContext {
        ExecutionContext::new(vec![Instruction::Halt])
    }

    #[test]
    fn test_capture_and_no_change() {
        let ctx = make_ctx();
        let snap = RegisterSnapshot::capture(&ctx);
        // No changes yet -- all should report false.
        for i in 0..16 {
            assert!(!snap.ireg_changed(&ctx, i));
            assert!(!snap.freg_changed(&ctx, i));
            assert!(!snap.zreg_changed(&ctx, i));
        }
    }

    #[test]
    fn test_detect_ireg_change() {
        let mut ctx = make_ctx();
        let snap = RegisterSnapshot::capture(&ctx);
        ctx.iregs.set(3, 42).unwrap();
        assert!(snap.ireg_changed(&ctx, 3));
        assert!(!snap.ireg_changed(&ctx, 0));
    }

    #[test]
    fn test_detect_freg_change() {
        let mut ctx = make_ctx();
        let snap = RegisterSnapshot::capture(&ctx);
        ctx.fregs.set(1, 2.5).unwrap();
        assert!(snap.freg_changed(&ctx, 1));
        assert!(!snap.freg_changed(&ctx, 0));
    }

    #[test]
    fn test_detect_zreg_change() {
        let mut ctx = make_ctx();
        let snap = RegisterSnapshot::capture(&ctx);
        ctx.zregs.set(5, (1.0, 2.0)).unwrap();
        assert!(snap.zreg_changed(&ctx, 5));
        assert!(!snap.zreg_changed(&ctx, 0));
    }

    /// The PSW field of each flag, set directly (not through `get_flag`).
    fn flag_field(psw: &mut ProgramStateWord, flag: FlagId) -> &mut bool {
        match flag {
            FlagId::Zf => &mut psw.zf,
            FlagId::Nf => &mut psw.nf,
            FlagId::Of => &mut psw.of,
            FlagId::Pf => &mut psw.pf,
            FlagId::Qf => &mut psw.qf,
            FlagId::Sf => &mut psw.sf,
            FlagId::Ef => &mut psw.ef,
            FlagId::Hf => &mut psw.hf,
            FlagId::Df => &mut psw.df,
            FlagId::Cf => &mut psw.cf,
            FlagId::Fk => &mut psw.forked,
            FlagId::Mg => &mut psw.merged,
            FlagId::If => &mut psw.inf,
            FlagId::Af => &mut psw.af,
            FlagId::Nw => &mut psw.norm_warn,
        }
    }

    // NW (norm_warn, ID 14) was left out of the snapshot, so a change to it
    // was never shown.
    #[test]
    fn test_detect_each_psw_flag_change() {
        let flags: Vec<FlagId> = (0..=u8::MAX).map_while(|id| FlagId::try_from(id).ok()).collect();
        assert_eq!(flags.len(), 15);
        for &flag in &flags {
            for value in [true, false] {
                let mut ctx = make_ctx();
                *flag_field(&mut ctx.psw, flag) = !value;
                let snap = RegisterSnapshot::capture(&ctx);
                *flag_field(&mut ctx.psw, flag) = value;
                for &other in &flags {
                    assert_eq!(
                        snap.psw_flag_changed(&ctx, u8::from(other) as usize),
                        other == flag,
                        "{} set to {}: is {} changed?",
                        flag,
                        value,
                        other
                    );
                }
            }
        }
    }
}
