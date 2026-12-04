//! H registers holding a distribution on a device: HREDUCE asks the device
//! for the reductions it computes, and everything else reads it back. A
//! host stand-in plays the device, so these run without a GPU.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use cqam_core::error::CqamError;
use cqam_core::instruction::*;
use cqam_core::register::{DeviceDist, DistributionSource, HybridValue};
use cqam_sim::backend::SimulationBackend;
use cqam_vm::context::ExecutionContext;
use cqam_vm::fork::ForkManager;
use cqam_vm::hybrid::execute_hybrid;

/// A distribution that answers from the host and counts read-backs.
#[derive(Debug)]
struct Stand {
    entries: Vec<(u64, f64)>,
    reads: AtomicUsize,
}

impl DistributionSource for Stand {
    fn read(&self) -> Result<Vec<(u64, f64)>, CqamError> {
        self.reads.fetch_add(1, Ordering::SeqCst);
        Ok(self.entries.clone())
    }
    // Deliberately off from the host's values, to tell the paths apart.
    fn mean(&self) -> Result<f64, CqamError> {
        Ok(2.25)
    }
    fn variance(&self, mean: f64) -> Result<f64, CqamError> {
        Ok(10.0 + mean)
    }
    fn mode(&self) -> Result<u64, CqamError> {
        Ok(7)
    }
    fn sample(&self, _r: f64) -> Result<u64, CqamError> {
        Ok(3)
    }
}

fn context() -> (ExecutionContext, Arc<Stand>) {
    let stand = Arc::new(Stand { entries: vec![(1, 0.25), (3, 0.75)], reads: AtomicUsize::new(0) });
    let mut ctx = ExecutionContext::new(vec![]);
    ctx.hregs.set(0, HybridValue::DeviceDist(DeviceDist(stand.clone()))).unwrap();
    (ctx, stand)
}

fn reduce(ctx: &mut ExecutionContext, func: ReduceFn, dst: u8) -> Result<bool, CqamError> {
    let mut fm = ForkManager::new();
    let mut backend = SimulationBackend::new();
    execute_hybrid(ctx, &Instruction::HReduce { src: 0, dst, func }, &mut fm, &mut backend)
}

#[test]
fn reductions_the_device_computes_do_not_read_it_back() {
    let (mut ctx, stand) = context();
    reduce(&mut ctx, ReduceFn::Mean, 0).unwrap();
    assert_eq!(ctx.fregs.get(0).unwrap(), 2.25);
    reduce(&mut ctx, ReduceFn::Variance, 1).unwrap();
    assert_eq!(ctx.fregs.get(1).unwrap(), 12.25);
    reduce(&mut ctx, ReduceFn::Mode, 2).unwrap();
    assert_eq!(ctx.iregs.get(2).unwrap(), 7);
    reduce(&mut ctx, ReduceFn::Argmax, 3).unwrap();
    assert_eq!(ctx.iregs.get(3).unwrap(), 7);
    // Rounding functions round the mean.
    reduce(&mut ctx, ReduceFn::Round, 4).unwrap();
    assert_eq!(ctx.iregs.get(4).unwrap(), 2);
    reduce(&mut ctx, ReduceFn::Ceil, 5).unwrap();
    assert_eq!(ctx.iregs.get(5).unwrap(), 3);
    assert_eq!(stand.reads.load(Ordering::SeqCst), 0);
    // The register still holds the distribution.
    assert!(matches!(ctx.hregs.get(0).unwrap(), HybridValue::DeviceDist(_)));
}

#[test]
fn expectations_read_it_back() {
    let (mut ctx, stand) = context();
    // Eigenvalues at CMEM[100 + k]: k = 1 -> 2.0, k = 3 -> -1.0.
    ctx.cmem.store(101, 2.0f64.to_bits() as i64);
    ctx.cmem.store(103, (-1.0f64).to_bits() as i64);
    ctx.iregs.set(5, 100).unwrap();
    reduce(&mut ctx, ReduceFn::Expect, 5).unwrap();
    assert_eq!(ctx.fregs.get(5).unwrap(), 0.25 * 2.0 - 0.75);
    assert_eq!(stand.reads.load(Ordering::SeqCst), 1);
}

#[test]
fn complex_reductions_are_type_errors_as_for_a_host_distribution() {
    let (mut ctx, _) = context();
    let err = reduce(&mut ctx, ReduceFn::Magnitude, 0).unwrap_err();
    assert!(matches!(err, CqamError::TypeMismatch { .. }), "{:?}", err);
}

#[test]
fn reading_back_gives_a_host_distribution() {
    let (mut ctx, stand) = context();
    assert_eq!(
        ctx.hregs.get(0).unwrap().to_host().unwrap().into_owned(),
        HybridValue::Dist(vec![(1, 0.25), (3, 0.75)])
    );
    ctx.hregs_to_host().unwrap();
    assert_eq!(ctx.hregs.get(0).unwrap(), &HybridValue::Dist(vec![(1, 0.25), (3, 0.75)]));
    assert_eq!(stand.reads.load(Ordering::SeqCst), 2);
}
