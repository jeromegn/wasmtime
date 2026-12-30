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
//! A condition `a | b` is known when either half is known to hold or neither
//! does; when one half is known not to hold, only the other is tested. A false
//! `a | b` and a true `a & b` make facts of both halves.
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
/// Levels of `|` and `&` that a condition is taken apart into.
const MAX_HALVES: u32 = 3;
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

/// Edges can disappear or change targets during threading. Count the live
/// edges and intersect their facts as they arrive, keeping the order of the
/// first set. No predecessor lists or per-edge storage are needed.
#[derive(Clone, Default)]
struct Incoming {
    expected: usize,
    seen: usize,
    common: Option<Facts>,
}

impl Incoming {
    fn record(&mut self, facts: Facts) {
        if self.seen == 0 {
            self.common = Some(facts);
        } else if let Some(common) = &mut self.common {
            if !common.is_empty() && !Rc::ptr_eq(common, &facts) {
                Rc::make_mut(common).retain(|&(key, val)| lookup(&facts, key) == Some(val));
            }
        }
        self.seen += 1;
    }

    fn take(&mut self) -> Vec<(Key, bool)> {
        let common = self.common.take();
        if self.seen == self.expected {
            common.map(Rc::unwrap_or_clone).unwrap_or_default()
        } else {
            // A predecessor has not been visited yet (a loop header).
            Vec::new()
        }
    }
}

/// Fork one path with room for the branch fact, reusing storage for the other.
fn fork(facts: Vec<(Key, bool)>) -> [Vec<(Key, bool)>; 2] {
    let mut taken = Vec::with_capacity((facts.len() + 1).min(MAX_FACTS));
    taken.extend_from_slice(&facts);
    [taken, facts]
}

struct Pass<'a> {
    func: &'a mut Function,
    incoming: SecondaryMap<Block, Incoming>,
    processed: EntitySet<Block>,
    /// Blocks an edge may skip, given a known outcome.
    threadable: EntitySet<Block>,
    changed: bool,
}

/// The successors of `inst`, one per edge.
fn successors(func: &Function, inst: Inst) -> impl Iterator<Item = Block> + '_ {
    func.dfg.insts[inst]
        .branch_destination(&func.dfg.jump_tables, &func.dfg.exception_tables)
        .iter()
        .map(|call| call.block(&func.dfg.value_lists))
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

    /// The halves of `a | b` (`true`) or `a & b` (`false`).
    fn halves(&self, value: Value) -> Option<(bool, Value, Value)> {
        match self.func.dfg.insts[self.func.dfg.value_def(value).inst()?] {
            InstructionData::Binary { opcode: Opcode::Bor, args: [a, b] } => Some((true, a, b)),
            InstructionData::Binary { opcode: Opcode::Band, args: [a, b] } => Some((false, a, b)),
            _ => None,
        }
    }

    fn decide(
        &self,
        cond: Cond,
        subst: &[(Value, Value)],
        facts: &[(Key, bool)],
        depth: u32,
    ) -> Option<bool> {
        let (key, when) = match cond {
            Cond::Const(value) => return Some(value),
            Cond::Key(key, when) => (key, when),
        };
        if let Some(known) = lookup(facts, key) {
            return Some(known == when);
        }
        let Key::NonZero(value) = key else {
            return None;
        };
        if depth > MAX_HALVES {
            return None;
        }
        let (either, a, b) = self.halves(value)?;
        let half = |half| self.decide(self.canon(half, subst, 0), subst, facts, depth + 1);
        let known = match (half(a), half(b)) {
            // One half decides: a true one of `a | b`, a false one of `a & b`.
            (Some(known), _) | (_, Some(known)) if known == either => known,
            (Some(false), Some(false)) => false,
            _ => return None,
        };
        Some(known == when)
    }

    /// Add what follows from `cond` being `outcome`.
    fn learn(&self, facts: &mut Vec<(Key, bool)>, cond: Cond, outcome: bool, depth: u32) {
        let Cond::Key(key, when) = cond else {
            return;
        };
        let holds = when == outcome;
        add_fact(facts, key, holds);
        if let Key::NonZero(value) = key
            && depth <= MAX_HALVES
            && let Some((either, a, b)) = self.halves(value)
            && either != holds
        {
            for half in [a, b] {
                self.learn(facts, self.canon(half, &[], 0), holds, depth + 1);
            }
        }
    }

    /// The part of the condition `value` that `facts` leave open: `b` of
    /// `a | b` if `a` is known not to hold.
    fn open_part(&self, mut value: Value, facts: &[(Key, bool)]) -> Value {
        for _ in 0..=MAX_HALVES {
            let mut plain = self.func.dfg.resolve_aliases(value);
            while let Some(inst) = self.func.dfg.value_def(plain).inst()
                && let InstructionData::Unary { opcode: Opcode::Uextend, arg } =
                    self.func.dfg.insts[inst]
            {
                plain = self.func.dfg.resolve_aliases(arg);
            }
            let Some((true, a, b)) = self.halves(plain) else {
                break;
            };
            let fails = |half| {
                self.decide(self.canon(half, &[], 0), &[], facts, 0) == Some(false)
            };
            value = if fails(a) {
                b
            } else if fails(b) {
                a
            } else {
                break;
            };
        }
        value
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
                    match self.decide(self.canon(*arg, &subst, 0), &subst, facts, 0) {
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

    /// Update edge counts now, but only propagate facts after deciding
    /// whether an unconditional jump becomes a pair of conditional edges.
    fn redirect(
        &mut self,
        source: Block,
        call: crate::ir::BlockCall,
        facts: &[(Key, bool)],
    ) -> crate::ir::BlockCall {
        let block = call.block(&self.func.dfg.value_lists);
        if !self.threadable.contains(block) || self.processed.contains(block) {
            return call;
        }
        let args = call.args(&self.func.dfg.value_lists).collect();
        let (target, target_args) = self.thread(source, block, args, facts);
        if target == block {
            return call;
        }
        self.changed = true;
        self.incoming[block].expected -= 1;
        self.incoming[target].expected += 1;
        self.func.dfg.block_call(target, target_args.iter())
    }

    fn finish_edge(
        &mut self,
        source: Block,
        call: crate::ir::BlockCall,
        facts: Vec<(Key, bool)>,
    ) -> crate::ir::BlockCall {
        let call = self.redirect(source, call, &facts);
        let target = call.block(&self.func.dfg.value_lists);
        if !self.processed.contains(target) {
            self.incoming[target].record(Rc::new(facts));
        }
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
        if block != entry && self.incoming[block].expected == 0 {
            // Every edge into this block was threaded past it or folded away.
            for successor in successors(self.func, terminator) {
                self.incoming[successor].expected -= 1;
            }
            return;
        }
        let mut facts = self.incoming[block].take();

        // Conditional traps: one that cannot fire goes; any other establishes
        // its condition for what follows.
        let mut next = self.func.layout.first_inst(block);
        while let Some(inst) = next {
            next = self.func.layout.next_inst(inst);
            let (arg, traps_when) = match self.func.dfg.insts[inst] {
                InstructionData::CondTrap { opcode: Opcode::Trapz, arg, .. } => (arg, false),
                InstructionData::CondTrap { opcode: Opcode::Trapnz, arg, .. } => (arg, true),
                _ => continue,
            };
            let open = self.open_part(arg, &facts);
            if open != arg
                && let InstructionData::CondTrap { arg, .. } = &mut self.func.dfg.insts[inst]
            {
                *arg = open;
            }
            let cond = self.canon(open, &[], 0);
            match self.decide(cond, &[], &facts, 0) {
                Some(value) if value != traps_when => {
                    self.func.layout.remove_inst(inst);
                    self.changed = true;
                }
                Some(_) => {}
                None => self.learn(&mut facts, cond, !traps_when, 0),
            }
        }

        match self.func.dfg.insts[terminator] {
            InstructionData::Jump { destination, .. } => {
                let call = self.redirect(block, destination, &facts);
                let target = call.block(&self.func.dfg.value_lists);
                if let Some((arg, targets)) = self.branch_past(block, call) {
                    self.incoming[target].expected -= 1;
                    self.changed = true;
                    let cond = self.canon(arg, &[], 0);
                    let mut calls = [call; 2];
                    for (index, ((next, next_args), mut edge)) in
                        targets.into_iter().zip(fork(facts)).enumerate()
                    {
                        self.incoming[next].expected += 1;
                        self.learn(&mut edge, cond, index == 0, 0);
                        let next_call = self.func.dfg.block_call(next, next_args.iter());
                        calls[index] = self.finish_edge(block, next_call, edge);
                    }
                    self.func.dfg.insts[terminator] =
                        InstructionData::Brif { opcode: Opcode::Brif, arg, blocks: calls };
                } else {
                    if !self.processed.contains(target) {
                        self.incoming[target].record(Rc::new(facts));
                    }
                    self.func.dfg.insts[terminator] =
                        InstructionData::Jump { opcode: Opcode::Jump, destination: call };
                }
            }
            InstructionData::Brif { arg, blocks, .. } => {
                let arg = self.open_part(arg, &facts);
                let cond = self.canon(arg, &[], 0);
                match self.decide(cond, &[], &facts, 0) {
                    Some(value) => {
                        let (taken, other) = if value { (blocks[0], blocks[1]) } else { (blocks[1], blocks[0]) };
                        let other = other.block(&self.func.dfg.value_lists);
                        self.incoming[other].expected -= 1;
                        let call = self.finish_edge(block, taken, facts);
                        self.func.dfg.insts[terminator] =
                            InstructionData::Jump { opcode: Opcode::Jump, destination: call };
                        self.changed = true;
                    }
                    None => {
                        let mut calls = blocks;
                        for (index, mut edge) in fork(facts).into_iter().enumerate() {
                            self.learn(&mut edge, cond, index == 0, 0);
                            calls[index] = self.finish_edge(block, blocks[index], edge);
                        }
                        self.func.dfg.insts[terminator] =
                            InstructionData::Brif { opcode: Opcode::Brif, arg, blocks: calls };
                    }
                }
            }
            _ => {
                let mut edges = successors(self.func, terminator);
                if let Some(first) = edges.next() {
                    let facts = Rc::new(facts);
                    for target in core::iter::once(first).chain(edges) {
                        if !self.processed.contains(target) {
                            self.incoming[target].record(facts.clone());
                        }
                    }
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
        let edges = |block| successors(func, func.layout.last_inst(block).unwrap());
        let mut stack = alloc::vec![(entry, edges(entry))];
        seen.insert(entry);
        while let Some((block, pending)) = stack.last_mut() {
            if let Some(successor) = pending.next() {
                if seen.insert(successor) {
                    stack.push((successor, edges(successor)));
                }
            } else {
                rpo.push(*block);
                stack.pop();
            }
        }
        rpo.reverse();
    }
    if rpo.len() < 3 {
        return false;
    }

    let mut incoming = SecondaryMap::<Block, Incoming>::new();
    // Blocks defining a value that another block uses, or entered by
    // a back-edge. Neither kind may be threaded past.
    let mut pinned = EntitySet::<Block>::new();
    let mut visited = EntitySet::<Block>::new();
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
                        pinned.insert(owner);
                    }
                    Some(_) => {}
                    // Not laid out, or a union: threading past nothing.
                    None => return false,
                }
            }
        }
        let terminator = func.layout.last_inst(block).unwrap();
        visited.insert(block);
        for successor in successors(func, terminator) {
            incoming[successor].expected += 1;
            if visited.contains(successor) {
                pinned.insert(successor);
            }
        }
    }

    let mut threadable = EntitySet::<Block>::new();
    for &block in &rpo {
        if block == entry || pinned.contains(block) {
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
        incoming,
        processed: EntitySet::new(),
        threadable,
        changed: false,
    };
    for &block in &rpo {
        pass.visit(block, entry);
    }
    pass.changed
}
