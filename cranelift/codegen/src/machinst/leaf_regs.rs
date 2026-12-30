//! Offscript: allocate registers in more than one way and keep the cheapest
//! result, above all one that saves fewer callee-saved registers.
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
//! all of them. Before that, a guided function is allocated a few more times
//! with hints that the allocator does not derive itself: which registers to
//! try last, and which blocks are rare enough to spill in. Each attempt is
//! judged by the moves, spills and reloads that a run of the function executes,
//! so a hint that does not suit a function costs compile time only.

use super::vcode::VCode;
use super::{BlockIndex, CallType, VCodeInst};
use alloc::vec;
use alloc::vec::Vec;
use regalloc2::{
    Edit, Function as _, Inst, MachineEnv, Operand, OperandConstraint, OperandKind, Output, PReg,
    PRegSet, RegClass, VReg,
};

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
    // Rarely run code decides only between equals.
    cost += output.edits.len() as u64;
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

/// `vcode`, with other blocks marked as cold for the register allocator.
///
/// It weighs a use in such a block less, so that values are spilled there
/// rather than in the others. Nothing else depends on this mark.
struct Hinted<'a, I: VCodeInst> {
    vcode: &'a VCode<I>,
    cold: &'a [bool],
}

impl<I: VCodeInst> regalloc2::Function for Hinted<'_, I> {
    fn num_insts(&self) -> usize {
        regalloc2::Function::num_insts(self.vcode)
    }
    fn num_blocks(&self) -> usize {
        regalloc2::Function::num_blocks(self.vcode)
    }
    fn entry_block(&self) -> BlockIndex {
        self.vcode.entry_block()
    }
    fn block_insns(&self, block: BlockIndex) -> regalloc2::InstRange {
        self.vcode.block_insns(block)
    }
    fn block_succs(&self, block: BlockIndex) -> &[BlockIndex] {
        self.vcode.block_succs(block)
    }
    fn block_preds(&self, block: BlockIndex) -> &[BlockIndex] {
        self.vcode.block_preds(block)
    }
    fn block_params(&self, block: BlockIndex) -> &[VReg] {
        self.vcode.block_params(block)
    }
    fn is_ret(&self, inst: Inst) -> bool {
        self.vcode.is_ret(inst)
    }
    fn is_branch(&self, inst: Inst) -> bool {
        self.vcode.is_branch(inst)
    }
    fn branch_blockparams(&self, block: BlockIndex, inst: Inst, succ: usize) -> &[VReg] {
        self.vcode.branch_blockparams(block, inst, succ)
    }
    fn inst_operands(&self, inst: Inst) -> &[Operand] {
        self.vcode.inst_operands(inst)
    }
    fn inst_clobbers(&self, inst: Inst) -> PRegSet {
        self.vcode.inst_clobbers(inst)
    }
    fn num_vregs(&self) -> usize {
        regalloc2::Function::num_vregs(self.vcode)
    }
    fn debug_value_labels(&self) -> &[(VReg, Inst, Inst, u32)] {
        self.vcode.debug_value_labels()
    }
    fn spillslot_size(&self, class: RegClass) -> usize {
        self.vcode.spillslot_size(class)
    }
    fn allow_multiple_vreg_defs(&self) -> bool {
        self.vcode.allow_multiple_vreg_defs()
    }
    fn is_block_cold(&self, block: BlockIndex) -> bool {
        self.cold[block.index()]
    }
}

/// The registers that instructions of the entry block, or of every block that
/// is not cold, name themselves: mostly arguments, the function's own and
/// those of its calls.
fn named_registers<I: VCodeInst>(vcode: &VCode<I>, entry_only: bool) -> PRegSet {
    let mut named = PRegSet::empty();
    for block in 0..vcode.num_blocks() {
        let block = BlockIndex::new(block);
        if entry_only && block != vcode.entry_block() || vcode.is_cold_block(block) {
            continue;
        }
        for inst in vcode.block_insns(block).iter() {
            for operand in vcode.inst_operands(inst) {
                if let OperandConstraint::FixedReg(preg) = operand.constraint() {
                    named.add(preg);
                }
            }
            if entry_only {
                break;
            }
        }
    }
    named
}

/// Try the registers in `last` only after the others that need no save.
///
/// The allocator otherwise starts its search at a register that depends on
/// the instruction's number. A temporary then takes, say, the register of an
/// argument that is still needed, although others are free.
fn reorder(env: &MachineEnv, last: PRegSet) -> MachineEnv {
    let mut env = env.clone();
    let int = RegClass::Int as usize;
    for preg in last {
        if env.preferred_regs_by_class[int].contains(preg) {
            env.preferred_regs_by_class[int].remove(preg);
            env.non_preferred_regs_by_class[int].add(preg);
        }
    }
    env
}

/// Which functions to allocate with more hints, for measurement:
/// `OFFSCRIPT_RA_SEARCH=0` for none, 1 (the default) for guided ones, 2 for all.
fn searches() -> u8 {
    #[cfg(feature = "std")]
    {
        static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        *MODE.get_or_init(|| {
            std::env::var("OFFSCRIPT_RA_SEARCH").ok().and_then(|v| v.parse().ok()).unwrap_or(1)
        })
    }
    #[cfg(not(feature = "std"))]
    {
        1
    }
}

/// Blocks that run at most once in this many calls count as rare in one of
/// the attempts each.
const RARE: [u64; 3] = [32, 6, 2];

/// Allocate `vcode`'s registers again in other ways, and keep the result that
/// adds the least work to a run of the function. `weights` is how often each
/// block ran, if known.
///
/// Without a profile, that is one attempt without callee-saved registers, if
/// `output` uses some and no call needs them.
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
    let mode = searches();
    let search = mode > 1 || mode == 1 && weights.is_some();
    let used = callee_saved(vcode, &ctx.output, saved);
    let limited = used != PRegSet::empty() && (weights.is_some() || calls_keep_registers(vcode));
    if !limited && (!search || ctx.output.edits.is_empty()) {
        return;
    }
    let frequency = match weights {
        Some(weights) => measured(weights, vcode.entry_block().index()),
        None => frequencies(vcode),
    };
    let mut best = core::mem::take(&mut ctx.output);
    let mut used = used.len();
    let mut least = cost(vcode, &best, &frequency, used, has_slots);
    let mut env = env.clone();
    let mut cold: Vec<bool> =
        (0..vcode.num_blocks()).map(|block| vcode.is_block_cold(BlockIndex::new(block))).collect();
    let mut attempt = |env: &MachineEnv, cold: &[bool], best: &mut Output, least: &mut u64| {
        if regalloc2::run_with_ctx(&Hinted { vcode, cold }, env, options, ctx).is_err() {
            return None;
        }
        super::move_cleanup::clean(vcode, &mut ctx.output);
        let used = callee_saved(vcode, &ctx.output, saved).len();
        let cost = cost(vcode, &ctx.output, &frequency, used, has_slots);
        (cost < *least).then(|| {
            *least = cost;
            core::mem::swap(best, &mut ctx.output);
            used
        })
    };

    if search {
        // First the order of registers, then which blocks are rare.
        let entry = named_registers(vcode, true);
        let all = named_registers(vcode, false);
        let mut order = None;
        for last in [Some(entry), (all != entry).then_some(all)].into_iter().flatten() {
            let env = reorder(&env, last);
            if let Some(registers) = attempt(&env, &cold, &mut best, &mut least) {
                used = registers;
                order = Some(env);
            }
        }
        if let Some(order) = order {
            env = order;
        }
        if weights.is_some() {
            let mut before = cold.clone();
            for rare in RARE {
                let next: Vec<bool> =
                    frequency.iter().map(|&runs| runs.saturating_mul(rare) <= ENTRY).collect();
                if next == before {
                    continue;
                }
                if let Some(registers) = attempt(&env, &next, &mut best, &mut least) {
                    used = registers;
                    cold.clone_from(&next);
                }
                before = next;
            }
        }
    }

    // How many callee-saved registers to leave the allocator.
    let choices = if weights.is_some() { used } else { u32::from(limited && used != 0) };
    for keep in 0..choices {
        let mut env = env.clone();
        let int = RegClass::Int as usize;
        for preg in saved.into_iter().skip(keep as usize) {
            env.preferred_regs_by_class[int].remove(preg);
            env.non_preferred_regs_by_class[int].remove(preg);
        }
        attempt(&env, &cold, &mut best, &mut least);
    }
    ctx.output = best;
}
