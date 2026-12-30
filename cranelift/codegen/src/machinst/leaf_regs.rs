//! Offscript: allocate functions without hot calls out of caller-saved
//! registers.
//!
//! The register allocator treats a callee-saved register as free. Saving and
//! restoring it costs a push and a pop in every run, though, including the
//! many of a runtime helper that return within a few instructions. A function
//! whose calls all are in cold blocks (`CallInfo::cold_saves`) or tail calls
//! rarely needs one: this allocates it again without them and keeps the
//! cheaper result.
//!
//! When a profile guides the compilation, how often each block runs is known
//! instead of guessed. Then every function that uses callee-saved registers
//! is tried with fewer of them, whatever it calls: a value that lives across
//! a call on one path can cost less in a spill slot than a register saved on
//! all of them.

use super::vcode::VCode;
use super::{BlockIndex, CallType, VCodeInst};
use alloc::vec;
use alloc::vec::Vec;
use regalloc2::{Edit, Function as _, MachineEnv, OperandKind, Output, PReg, PRegSet, RegClass};

/// Larger functions run long enough that saving registers does not matter,
/// and take long to allocate.
const MAX_INSTS: usize = 2048;
/// The limit when a profile guides the compilation, which happens once for a
/// distribution and only for the functions that ran.
const MAX_GUIDED_INSTS: usize = 16384;
/// A call that keeps the caller's registers clobbers at most its arguments.
const MAX_ARGUMENT_CLOBBERS: u32 = 8;

/// The frequency of the entry block.
const ENTRY: u64 = 1 << 20;
/// The least frequency of a block that is not cold: which way a branch goes is
/// not known, and guesses about a row of them only add up to a block looking
/// rare that may run every time.
const LEAST: u64 = ENTRY / 4;
/// How often a loop is assumed to run.
const LOOP: u64 = 8;
/// Costs of a register move, a store or load, and moving the stack pointer.
const MOVE: u64 = 2;
const MEMORY: u64 = 3;
const ADJUST: u64 = 2;

/// Off with `OFFSCRIPT_LEAF_REGS=0`, for measurement.
fn enabled() -> bool {
    #[cfg(feature = "std")]
    {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| std::env::var("OFFSCRIPT_LEAF_REGS").as_deref() != Ok("0"))
    }
    #[cfg(not(feature = "std"))]
    {
        true
    }
}

/// The callee-saved registers that `output` writes.
fn callee_saved<I: VCodeInst>(vcode: &VCode<I>, output: &Output, saved: PRegSet) -> PRegSet {
    let mut written = PRegSet::empty();
    let mut write = |preg: Option<PReg>| {
        if let Some(preg) = preg
            && saved.contains(preg)
        {
            written.add(preg);
        }
    };
    for (_, Edit::Move { to, .. }) in &output.edits {
        write(to.as_reg());
    }
    for inst in 0..vcode.num_insts() {
        let inst = regalloc2::Inst::new(inst);
        for (operand, alloc) in vcode.inst_operands(inst).iter().zip(output.inst_allocs(inst)) {
            if operand.kind() == OperandKind::Def {
                write(alloc.as_reg());
            }
        }
    }
    written
}

/// Whether each call that returns leaves the caller's registers alone, as
/// far as the register allocator knows.
fn calls_keep_registers<I: VCodeInst>(vcode: &VCode<I>) -> bool {
    (0..vcode.num_insts()).all(|inst| {
        let inst = regalloc2::Inst::new(inst);
        vcode.inst(inst).call_type() != CallType::Regular
            || vcode.inst_clobbers(inst).len() <= MAX_ARGUMENT_CLOBBERS
    })
}

/// Each block's estimated frequency: both sides of a branch are as likely,
/// except that cold blocks never run, and no other is rarer than `LEAST`.
fn frequencies<I: VCodeInst>(vcode: &VCode<I>) -> Vec<u64> {
    let blocks = vcode.num_blocks();
    let cold = |block: usize| vcode.is_cold_block(BlockIndex::new(block));
    let mut frequency = vec![0u64; blocks];
    let mut looping = vec![false; blocks];
    for block in 0..blocks {
        for next in vcode.block_succs(BlockIndex::new(block)) {
            looping[next.index()] |= next.index() <= block && !cold(block);
        }
    }
    frequency[vcode.entry_block().index()] = ENTRY;
    // Hot blocks come first, in reverse postorder.
    for block in 0..blocks {
        if cold(block) {
            frequency[block] = 0;
            continue;
        }
        if looping[block] {
            frequency[block] = frequency[block].saturating_mul(LOOP);
        }
        let next = vcode.block_succs(BlockIndex::new(block));
        let hot = next.iter().filter(|next| !cold(next.index())).count() as u64;
        for next in next {
            if hot != 0 && next.index() > block && !cold(next.index()) {
                frequency[next.index()] =
                    frequency[next.index()].saturating_add(frequency[block] / hot);
            }
        }
    }
    for block in 0..blocks {
        if !cold(block) {
            frequency[block] = frequency[block].max(LEAST);
        }
    }
    frequency
}

/// What the allocator added to each run of the function.
fn cost<I: VCodeInst>(
    vcode: &VCode<I>,
    output: &Output,
    frequency: &[u64],
    saved: u32,
    has_slots: bool,
) -> u64 {
    let mut cost = u64::from(saved) * 2 * MEMORY * ENTRY;
    if has_slots || saved % 2 != 0 || output.num_spillslots != 0 {
        cost += 2 * ADJUST * ENTRY;
    }
    let mut edits = output.edits.iter().peekable();
    for (block, &frequency) in frequency.iter().enumerate() {
        let end = vcode.block_insns(BlockIndex::new(block)).last();
        while let Some((point, edit)) = edits.peek() {
            if point.inst() > end {
                break;
            }
            let Edit::Move { from, to } = edit;
            let weight = match (from.as_reg(), to.as_reg()) {
                (Some(_), Some(_)) => MOVE,
                (None, None) => 2 * MEMORY,
                _ => MEMORY,
            };
            cost = cost.saturating_add(weight * frequency);
            edits.next();
        }
    }
    cost
}

/// Block frequencies from how often each block ran.
fn measured(weights: &[u64], entry: usize) -> Vec<u64> {
    let runs = u128::from(weights[entry].max(1));
    weights
        .iter()
        .map(|&weight| (u128::from(weight) * u128::from(ENTRY) / runs).min(1 << 40) as u64)
        .collect()
}

/// Allocate `vcode`'s registers again without callee-saved ones if `output`
/// uses some, and keep that if it is cheaper. `weights` is how often each
/// block ran, if known.
pub fn improve<I: VCodeInst>(
    vcode: &VCode<I>,
    env: &MachineEnv,
    saved: PRegSet,
    has_slots: bool,
    weights: Option<&[u64]>,
    ctx: &mut regalloc2::Ctx,
    options: &regalloc2::RegallocOptions,
) {
    let limit = if weights.is_some() { MAX_GUIDED_INSTS } else { MAX_INSTS };
    if !enabled() || vcode.num_insts() > limit {
        return;
    }
    let used = callee_saved(vcode, &ctx.output, saved);
    if used == PRegSet::empty() || (weights.is_none() && !calls_keep_registers(vcode)) {
        return;
    }
    let frequency = match weights {
        Some(weights) => measured(weights, vcode.entry_block().index()),
        None => frequencies(vcode),
    };
    let mut best = core::mem::take(&mut ctx.output);
    let mut least = cost(vcode, &best, &frequency, used.len(), has_slots);
    // How many callee-saved registers to leave the allocator.
    let choices = if weights.is_some() { used.len() } else { 1 };
    for keep in 0..choices {
        let mut env = env.clone();
        let int = RegClass::Int as usize;
        for preg in saved.into_iter().skip(keep as usize) {
            env.preferred_regs_by_class[int].remove(preg);
            env.non_preferred_regs_by_class[int].remove(preg);
        }
        if regalloc2::run_with_ctx(vcode, &env, options, ctx).is_err() {
            continue;
        }
        let used = if keep == 0 {
            0
        } else {
            callee_saved(vcode, &ctx.output, saved).len()
        };
        let cost = cost(vcode, &ctx.output, &frequency, used, has_slots);
        if cost < least {
            least = cost;
            core::mem::swap(&mut best, &mut ctx.output);
        }
    }
    ctx.output = best;
}
