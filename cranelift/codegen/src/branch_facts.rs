//! Offscript: branch-fact propagation and jump threading.
//!
//! Wasm GC type tests compile to a null check, an `i31` check and a header
//! comparison, merged into an `i32` block parameter that the following `if`
//! branches on again. A chain of tests on one reference repeats the first two
//! checks for every type, and a cast after a successful test repeats all
//! three. Neither GVN nor the backends remove any of that: the conditions are
//! equal, but each is consumed by its own conditional branch.
//!
//! This pass walks the blocks in reverse post-order carrying the set of
//! conditions whose outcome is known on every path into the block (a *fact*
//! is a canonical condition plus its truth value), and uses it three ways:
//!
//! - a `brif` whose condition is known becomes a `jump`;
//! - a `trapz`/`trapnz` that cannot fire is removed;
//! - an edge into a block that only computes pure values and then branches on
//!   a condition known along that edge (a constant block argument, or a fact)
//!   goes to that branch's target instead ("threading").
//!
//! Facts name SSA values, which never change, so a fact holds wherever the
//! walk carries it. A block with a predecessor that has not been walked yet
//! (a loop header) starts with no facts.
//!
//! Threading past a block is sound when the block's instructions are pure
//! and its values are used nowhere else: the skipped instructions have no
//! effect, and nothing after the block can name what it defined. Every other
//! value a threaded edge passes on is defined in a block that dominates the
//! skipped one, and so dominates the edge's source.

use crate::FxHashMap;
use crate::inst_predicates::is_pure_for_egraph;
use crate::ir::condcodes::{CondCode, IntCC};
use crate::ir::{
    Block, BlockArg, Function, Inst, InstructionData, Opcode, Value, ValueDef,
};
use alloc::rc::Rc;
use alloc::vec::Vec;
use cranelift_entity::{EntitySet, SecondaryMap};

/// A canonical condition.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Key {
    /// `value != 0`.
    NonZero(Value),
    /// `value & mask != 0`.
    Mask(Value, i64),
    /// `icmp cond a, b`, with `cond` and the operand order normalized.
    Icmp(IntCC, Value, Value),
}

/// What is known about a branch condition.
#[derive(Clone, Copy, Debug)]
enum Cond {
    Const(bool),
    /// The condition holds when `Key` evaluates to `bool`.
    Key(Key, bool),
}

impl Cond {
    fn negate(self) -> Self {
        match self {
            Cond::Const(value) => Cond::Const(!value),
            Cond::Key(key, value) => Cond::Key(key, !value),
        }
    }
}

type Facts = Rc<Vec<(Key, bool)>>;

/// Facts kept per block; older ones are dropped beyond this.
const MAX_FACTS: usize = 48;
/// Blocks an edge may be threaded past.
const MAX_HOPS: usize = 8;
/// Largest block an edge may be threaded past, in instructions.
const MAX_THREADED_INSTS: usize = 12;

fn lookup(facts: &[(Key, bool)], key: Key) -> Option<bool> {
    facts.iter().rev().find(|(k, _)| *k == key).map(|(_, value)| *value)
}

fn add_fact(facts: &mut Vec<(Key, bool)>, key: Key, value: bool) {
    if lookup(facts, key).is_none() {
        if facts.len() >= MAX_FACTS {
            facts.remove(0);
        }
        facts.push((key, value));
    }
}

fn intersect(sets: &[Facts]) -> Vec<(Key, bool)> {
    let Some((first, rest)) = sets.split_first() else {
        return Vec::new();
    };
    first
        .iter()
        .copied()
        .filter(|(key, value)| rest.iter().all(|set| lookup(set, *key) == Some(*value)))
        .collect()
}

struct Pass<'a> {
    func: &'a mut Function,
    /// Predecessor blocks of each block, one entry per edge.
    preds: SecondaryMap<Block, Vec<Block>>,
    /// Facts of each edge already walked into a block.
    incoming: SecondaryMap<Block, Vec<Facts>>,
    rpo_index: SecondaryMap<Block, u32>,
    processed: EntitySet<Block>,
    /// Blocks an edge may skip, given a known outcome.
    threadable: EntitySet<Block>,
    changed: bool,
}

/// The successors of `inst`, one per edge.
fn successors(func: &Function, inst: Inst) -> Vec<Block> {
    func.dfg.insts[inst]
        .branch_destination(&func.dfg.jump_tables, &func.dfg.exception_tables)
        .iter()
        .map(|call| call.block(&func.dfg.value_lists))
        .collect()
}

impl<'a> Pass<'a> {
    fn constant(&self, value: Value) -> Option<i64> {
        let ValueDef::Result(inst, 0) = self.func.dfg.value_def(value) else {
            return None;
        };
        match self.func.dfg.insts[inst] {
            InstructionData::UnaryImm { opcode: Opcode::Iconst, imm } => {
                let bits = self.func.dfg.value_type(value).bits();
                let raw = imm.bits();
                Some(if bits >= 64 { raw } else { raw & ((1i64 << bits) - 1) })
            }
            _ => None,
        }
    }

    fn resolve(&self, value: Value, subst: &[(Value, Value)]) -> Value {
        let value = self.func.dfg.resolve_aliases(value);
        match subst.iter().find(|(from, _)| *from == value) {
            Some((_, to)) => self.func.dfg.resolve_aliases(*to),
            None => value,
        }
    }

    /// The canonical form of "`value` is non-zero", with `subst` replacing
    /// the parameters of a block being threaded past by an edge's arguments.
    fn canon(&self, value: Value, subst: &[(Value, Value)], depth: u32) -> Cond {
        let value = self.resolve(value, subst);
        if let Some(constant) = self.constant(value) {
            return Cond::Const(constant != 0);
        }
        let ValueDef::Result(inst, 0) = self.func.dfg.value_def(value) else {
            return Cond::Key(Key::NonZero(value), true);
        };
        if depth > 6 {
            return Cond::Key(Key::NonZero(value), true);
        }
        match self.func.dfg.insts[inst] {
            InstructionData::Unary { opcode: Opcode::Uextend | Opcode::Sextend, arg } => {
                self.canon(arg, subst, depth + 1)
            }
            InstructionData::Binary { opcode: Opcode::Band, args } => {
                let (a, b) = (self.resolve(args[0], subst), self.resolve(args[1], subst));
                match (self.constant(a), self.constant(b)) {
                    (None, Some(mask)) => Cond::Key(Key::Mask(a, mask), true),
                    (Some(mask), None) => Cond::Key(Key::Mask(b, mask), true),
                    _ => Cond::Key(Key::NonZero(value), true),
                }
            }
            InstructionData::IntCompare { opcode: Opcode::Icmp, args, cond } => {
                let (a, b) = (self.resolve(args[0], subst), self.resolve(args[1], subst));
                // Comparisons with zero are the operand's own truth value.
                let zero = match (self.constant(a), self.constant(b)) {
                    (_, Some(0)) => Some((a, cond)),
                    (Some(0), _) => Some((b, cond.swap_args())),
                    _ => None,
                };
                match zero {
                    Some((operand, IntCC::Equal | IntCC::UnsignedLessThanOrEqual)) => {
                        return self.canon(operand, subst, depth + 1).negate();
                    }
                    Some((operand, IntCC::NotEqual | IntCC::UnsignedGreaterThan)) => {
                        return self.canon(operand, subst, depth + 1);
                    }
                    _ => {}
                }
                let (cond, a, b) = if a.as_u32() <= b.as_u32() {
                    (cond, a, b)
                } else {
                    (cond.swap_args(), b, a)
                };
                // One of each complementary pair is the key; the other is its
                // negation.
                match cond {
                    IntCC::NotEqual
                    | IntCC::SignedGreaterThanOrEqual
                    | IntCC::SignedGreaterThan
                    | IntCC::UnsignedGreaterThanOrEqual
                    | IntCC::UnsignedGreaterThan => {
                        Cond::Key(Key::Icmp(cond.complement(), a, b), false)
                    }
                    _ => Cond::Key(Key::Icmp(cond, a, b), true),
                }
            }
            _ => Cond::Key(Key::NonZero(value), true),
        }
    }

    fn decide(&self, cond: Cond, facts: &[(Key, bool)]) -> Option<bool> {
        match cond {
            Cond::Const(value) => Some(value),
            Cond::Key(key, when) => lookup(facts, key).map(|known| known == when),
        }
    }

    /// Follows `(block, args)` past blocks whose branch is decided by `facts`.
    fn thread(
        &self,
        source: Block,
        mut block: Block,
        mut args: Vec<BlockArg>,
        facts: &[(Key, bool)],
    ) -> (Block, Vec<BlockArg>) {
        let mut subst = Vec::new();
        for _ in 0..MAX_HOPS {
            if block == source || !self.threadable.contains(block) || self.processed.contains(block) {
                break;
            }
            let params = self.func.dfg.block_params(block);
            if params.len() != args.len() {
                break;
            }
            subst.clear();
            let mut plain = true;
            for (param, arg) in params.iter().zip(&args) {
                match arg {
                    BlockArg::Value(value) => subst.push((*param, *value)),
                    _ => plain = false,
                }
            }
            if !plain {
                break;
            }
            let terminator = self.func.layout.last_inst(block).unwrap();
            let call = match &self.func.dfg.insts[terminator] {
                InstructionData::Jump { destination, .. } => *destination,
                InstructionData::Brif { arg, blocks, .. } => {
                    match self.decide(self.canon(*arg, &subst, 0), facts) {
                        Some(true) => blocks[0],
                        Some(false) => blocks[1],
                        None => break,
                    }
                }
                _ => break,
            };
            let next = call.block(&self.func.dfg.value_lists);
            if next == block || next == source {
                break;
            }
            // Arguments passed on are the edge's own, or defined before the
            // skipped block; a value the skipped block computes is neither.
            let mut next_args = Vec::with_capacity(call.len(&self.func.dfg.value_lists));
            let mut available = true;
            for arg in call.args(&self.func.dfg.value_lists) {
                let BlockArg::Value(value) = arg else {
                    available = false;
                    break;
                };
                let value = self.func.dfg.resolve_aliases(value);
                if let Some((_, to)) = subst.iter().find(|(from, _)| *from == value) {
                    next_args.push(BlockArg::Value(*to));
                    continue;
                }
                let defined_here = match self.func.dfg.value_def(value) {
                    ValueDef::Result(inst, _) => self.func.layout.inst_block(inst) == Some(block),
                    ValueDef::Param(owner, _) => owner == block,
                    ValueDef::Union(..) => true,
                };
                if defined_here {
                    available = false;
                    break;
                }
                next_args.push(BlockArg::Value(value));
            }
            if !available {
                break;
            }
            block = next;
            args = next_args;
        }
        (block, args)
    }

    fn remove_pred(&mut self, block: Block, pred: Block) {
        let preds = &mut self.preds[block];
        if let Some(position) = preds.iter().position(|candidate| *candidate == pred) {
            preds.swap_remove(position);
        }
    }

    /// Walks one edge out of `source`: threads it, rewrites `call` when its
    /// target changed, and records its facts at the final target.
    fn finish_edge(
        &mut self,
        source: Block,
        call: crate::ir::BlockCall,
        facts: Facts,
    ) -> crate::ir::BlockCall {
        let block = call.block(&self.func.dfg.value_lists);
        let args: Vec<BlockArg> = call.args(&self.func.dfg.value_lists).collect();
        let (target, target_args) = self.thread(source, block, args, &facts);
        let call = if target != block {
            self.changed = true;
            self.remove_pred(block, source);
            self.preds[target].push(source);
            self.func.dfg.block_call(target, target_args.iter())
        } else {
            call
        };
        self.incoming[target].push(facts);
        call
    }

    /// Offscript: when the edge `source -> call` (an unconditional jump)
    /// enters a threadable block whose only instruction is `brif p, a, b` on
    /// a value the edge supplies, the condition and both targets as seen from
    /// `source`: the jump can become that `brif`. A boolean computed for the
    /// jump's argument (`icmp`, `select` of constants) then feeds the branch
    /// directly instead of being materialized (`setcc`, `movzx`), passed and
    /// tested again (`OFFSCRIPT_BRANCH_PAST=0` turns this off).
    fn branch_past(
        &self,
        source: Block,
        call: crate::ir::BlockCall,
    ) -> Option<(Value, Vec<(Block, Vec<BlockArg>)>)> {
        if !branch_past_enabled() {
            return None;
        }
        let block = call.block(&self.func.dfg.value_lists);
        if block == source || !self.threadable.contains(block) || self.processed.contains(block) {
            return None;
        }
        let terminator = self.func.layout.last_inst(block)?;
        if self.func.layout.first_inst(block) != Some(terminator) {
            return None;
        }
        let InstructionData::Brif { arg, blocks, .. } = self.func.dfg.insts[terminator] else {
            return None;
        };
        let params = self.func.dfg.block_params(block);
        let mut subst = Vec::with_capacity(params.len());
        for (param, edge_arg) in params.iter().zip(call.args(&self.func.dfg.value_lists)) {
            let BlockArg::Value(value) = edge_arg else {
                return None;
            };
            subst.push((*param, value));
        }
        // Values not defined by this block (it defines none but its
        // parameters) dominate it, and so dominate `source`.
        let condition = self.resolve(arg, &subst);
        let mut targets = Vec::with_capacity(2);
        for target in blocks {
            let next = target.block(&self.func.dfg.value_lists);
            if next == block || next == source {
                return None;
            }
            let mut next_args = Vec::new();
            for target_arg in target.args(&self.func.dfg.value_lists) {
                let BlockArg::Value(value) = target_arg else {
                    return None;
                };
                next_args.push(BlockArg::Value(self.resolve(value, &subst)));
            }
            targets.push((next, next_args));
        }
        if targets[0].0 == targets[1].0 {
            return None;
        }
        Some((condition, targets))
    }

    fn visit(&mut self, block: Block, entry: Block) {
        let terminator = self.func.layout.last_inst(block).unwrap();
        if block != entry && self.preds[block].is_empty() {
            // Every edge into this block was threaded past it or folded away.
            for successor in successors(self.func, terminator) {
                self.remove_pred(successor, block);
            }
            return;
        }
        let walked = block != entry
            && self.preds[block].iter().all(|pred| self.processed.contains(*pred));
        let mut facts = if walked { intersect(&self.incoming[block]) } else { Vec::new() };
        self.incoming[block] = Vec::new();

        // Conditional traps: one that cannot fire goes; any other establishes
        // its condition for what follows.
        let insts: Vec<Inst> = self.func.layout.block_insts(block).collect();
        for inst in insts {
            let (arg, traps_when) = match self.func.dfg.insts[inst] {
                InstructionData::CondTrap { opcode: Opcode::Trapz, arg, .. } => (arg, false),
                InstructionData::CondTrap { opcode: Opcode::Trapnz, arg, .. } => (arg, true),
                _ => continue,
            };
            let cond = self.canon(arg, &[], 0);
            match self.decide(cond, &facts) {
                Some(value) if value != traps_when => {
                    self.func.layout.remove_inst(inst);
                    self.changed = true;
                }
                Some(_) => {}
                None => {
                    if let Cond::Key(key, when) = cond {
                        add_fact(&mut facts, key, when != traps_when);
                    }
                }
            }
        }

        match self.func.dfg.insts[terminator] {
            InstructionData::Jump { destination, .. } => {
                let call = self.finish_edge(block, destination, Rc::new(facts.clone()));
                let target = call.block(&self.func.dfg.value_lists);
                if let Some((arg, targets)) = self.branch_past(block, call) {
                    // Undo the edge's bookkeeping, then walk the two new edges.
                    self.incoming[target].pop();
                    self.remove_pred(target, block);
                    self.changed = true;
                    let cond = self.canon(arg, &[], 0);
                    let mut calls = [call; 2];
                    for (index, (next, next_args)) in targets.into_iter().enumerate() {
                        self.preds[next].push(block);
                        let mut edge = facts.clone();
                        if let Cond::Key(key, when) = cond {
                            add_fact(&mut edge, key, when == (index == 0));
                        }
                        let next_call = self.func.dfg.block_call(next, next_args.iter());
                        calls[index] = self.finish_edge(block, next_call, Rc::new(edge));
                    }
                    self.func.dfg.insts[terminator] =
                        InstructionData::Brif { opcode: Opcode::Brif, arg, blocks: calls };
                } else {
                    self.func.dfg.insts[terminator] =
                        InstructionData::Jump { opcode: Opcode::Jump, destination: call };
                }
            }
            InstructionData::Brif { arg, blocks, .. } => {
                let cond = self.canon(arg, &[], 0);
                match self.decide(cond, &facts) {
                    Some(value) => {
                        let (taken, other) = if value { (blocks[0], blocks[1]) } else { (blocks[1], blocks[0]) };
                        let other = other.block(&self.func.dfg.value_lists);
                        self.remove_pred(other, block);
                        let call = self.finish_edge(block, taken, Rc::new(facts));
                        self.func.dfg.insts[terminator] =
                            InstructionData::Jump { opcode: Opcode::Jump, destination: call };
                        self.changed = true;
                    }
                    None => {
                        let mut calls = blocks;
                        for (index, outcome) in [(0, true), (1, false)] {
                            let mut edge = facts.clone();
                            if let Cond::Key(key, when) = cond {
                                add_fact(&mut edge, key, when == outcome);
                            }
                            calls[index] = self.finish_edge(block, blocks[index], Rc::new(edge));
                        }
                        self.func.dfg.insts[terminator] =
                            InstructionData::Brif { opcode: Opcode::Brif, arg, blocks: calls };
                    }
                }
            }
            _ => {
                let facts = Rc::new(facts);
                for successor in successors(self.func, terminator) {
                    self.incoming[successor].push(facts.clone());
                }
            }
        }
        self.processed.insert(block);
    }
}

fn branch_past_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OFFSCRIPT_BRANCH_PAST").as_deref() != Ok("0"))
}

/// Runs the pass. Returns whether the function changed; the caller then
/// recomputes the control-flow graph and removes unreachable blocks.
pub fn run(func: &mut Function) -> bool {
    let Some(entry) = func.layout.entry_block() else {
        return false;
    };

    // Reverse post-order of the reachable blocks.
    let mut rpo = Vec::new();
    {
        let mut seen = EntitySet::<Block>::new();
        let mut stack = alloc::vec![(entry, 0usize)];
        seen.insert(entry);
        let mut pending = alloc::vec![successors(func, func.layout.last_inst(entry).unwrap())];
        while let Some((block, index)) = stack.last().copied() {
            match pending.last().unwrap().get(index).copied() {
                Some(successor) => {
                    stack.last_mut().unwrap().1 += 1;
                    if seen.insert(successor) {
                        stack.push((successor, 0));
                        pending.push(successors(func, func.layout.last_inst(successor).unwrap()));
                    }
                }
                None => {
                    rpo.push(block);
                    stack.pop();
                    pending.pop();
                }
            }
        }
        rpo.reverse();
    }
    if rpo.len() < 3 {
        return false;
    }

    let mut rpo_index = SecondaryMap::<Block, u32>::with_default(u32::MAX);
    for (index, block) in rpo.iter().enumerate() {
        rpo_index[*block] = index as u32;
    }
    let mut preds = SecondaryMap::<Block, Vec<Block>>::new();
    // Blocks defining a value that another block uses.
    let mut escapes = EntitySet::<Block>::new();
    for &block in &rpo {
        for inst in func.layout.block_insts(block) {
            for value in func.dfg.inst_values(inst) {
                let value = func.dfg.resolve_aliases(value);
                let owner = match func.dfg.value_def(value) {
                    ValueDef::Result(def, _) => func.layout.inst_block(def),
                    ValueDef::Param(owner, _) => Some(owner),
                    ValueDef::Union(..) => None,
                };
                match owner {
                    Some(owner) if owner != block => {
                        escapes.insert(owner);
                    }
                    Some(_) => {}
                    // Not laid out, or a union: threading past nothing.
                    None => return false,
                }
            }
        }
        let terminator = func.layout.last_inst(block).unwrap();
        for successor in successors(func, terminator) {
            preds[successor].push(block);
        }
    }

    let mut threadable = EntitySet::<Block>::new();
    for &block in &rpo {
        if block == entry || escapes.contains(block) {
            continue;
        }
        // A loop header keeps its edges: threading one would hide the loop.
        if preds[block].iter().any(|pred| rpo_index[*pred] >= rpo_index[block]) {
            continue;
        }
        let terminator = func.layout.last_inst(block).unwrap();
        if !matches!(
            func.dfg.insts[terminator],
            InstructionData::Jump { .. } | InstructionData::Brif { .. }
        ) {
            continue;
        }
        let mut count = 0;
        let pure = func.layout.block_insts(block).all(|inst| {
            count += 1;
            inst == terminator || (count <= MAX_THREADED_INSTS && is_pure_for_egraph(func, inst))
        });
        if pure {
            threadable.insert(block);
        }
    }

    let mut pass = Pass {
        func,
        preds,
        incoming: SecondaryMap::new(),
        rpo_index,
        processed: EntitySet::new(),
        threadable,
        changed: false,
    };
    for &block in &rpo {
        pass.visit(block, entry);
    }
    let _ = &pass.rpo_index;
    pass.changed
}
