//! Offscript: what a function's earlier type tests and casts already proved
//! about a reference, so that a later `ref.test`, `ref.cast`, `br_on_cast`
//! or null check of the same reference can be answered without inspecting the
//! object again.
//!
//! A fact says that one SSA value (a reference) has a reference type. SSA
//! values never change, so the only question is where a fact holds:
//!
//! - after a `ref.cast` or `ref.as_non_null` that did not trap, after a
//!   `struct.get`/`array.get`-like access that did not trap on null, after a
//!   `br_on_null` fall-through, after the fall-through of a `br_on_cast_fail`,
//!   and when a narrower reference is stored into a wider local via
//!   `local.set`/`local.tee`: in the rest of the current Wasm control frame;
//! - in the consequent of an `if` whose condition is a `ref.test` of the
//!   value, and in the alternative of one whose condition is its `i32.eqz`;
//! - after a `br_if` on the `i32.eqz` of a `ref.test`: in the rest of the
//!   current frame;
//! - after an `if` whose condition decides a test and one of whose arms
//!   cannot reach the `end` (it returns, branches elsewhere or traps), when
//!   nothing branches to the `if`'s label: in the rest of the enclosing frame;
//! - across a loop header for a reference local that has no `local.set` or
//!   `local.tee` anywhere inside the `loop .. end` span: the unsealed header
//!   parameter aliases the exact SSA value entering the loop from its
//!   preheader, so every fact dominating the loop holds throughout the loop;
//! - at a single-reference-result join (`if .. else .. end`, `block .. end`,
//!   `loop .. end`, or `select`) when every incoming edge carries a proven
//!   subtype or non-null fact: the common supertype / non-nullness holds on
//!   the joined result value in the enclosing frame.
//!
//! Structured Wasm control flow cannot enter a frame in the middle: everything
//! after a point in a frame, nested frames included, is dominated by that
//! point, and the code after a frame's `end` is reached from wherever the
//! frame was left. So facts are kept in a stack that is cut back to its length
//! at a frame's entry when the frame ends (and when an `if` turns to its
//! `else`).
//!
//! Test results are recognized by SSA value too: the `i32` that
//! `translate_ref_test` produced, or the `i32.eqz` of one. A condition that is
//! any other value proves nothing.
//!
//! Scopes are pushed by `FuncTranslationStacks`'s `push_block_impl`,
//! `push_loop` and `push_if`, popped at every `end`, and record the kind of
//! frame they belong to. Each `if`, `else` and `end` checks that the scopes
//! match the control stack, in count and in the innermost kind, and the
//! function fails to compile otherwise (`code_translator.rs`), so a control
//! frame pushed or popped elsewhere cannot leave facts in force where they do
//! not hold.

use cranelift_codegen::ir::{Block, Value};
use std::collections::HashMap;
use std::vec::Vec;
use wasmparser::{FuncValidator, Operator, OperatorsReader, RefType, ValType, WasmModuleResources};

/// What is already known about the outcome of testing a reference against a
/// type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Known {
    /// The test succeeds: the reference's type is a subtype of the target.
    Always,
    /// The test succeeds exactly when the reference is not null.
    UnlessNull,
    /// The object must be inspected.
    Unknown,
}

#[derive(Clone, Copy)]
struct Test {
    reference: Value,
    ty: RefType,
    /// The value is 1 when the test failed (an `i32.eqz` of the test).
    negated: bool,
}

struct Entry {
    value: Value,
    ty: RefType,
    /// The previous entry for the same value, or `u32::MAX`.
    previous: u32,
}

/// Compact bitset of Wasm local indices: zero heap allocations for functions
/// with up to 128 locals.
#[derive(Clone, Default)]
pub(crate) struct LocalBitSet {
    low: u128,
    high: Vec<u64>,
}

impl LocalBitSet {
    fn clear(&mut self) {
        self.low = 0;
        self.high.clear();
    }

    pub(crate) fn insert(&mut self, index: u32) {
        if index < 128 {
            self.low |= 1u128 << index;
        } else {
            let bit = (index - 128) as usize;
            let word = bit / 64;
            if word >= self.high.len() {
                self.high.resize(word + 1, 0);
            }
            self.high[word] |= 1u64 << (bit % 64);
        }
    }

    pub(crate) fn remove(&mut self, index: u32) {
        if index < 128 {
            self.low &= !(1u128 << index);
        } else {
            let bit = (index - 128) as usize;
            let word = bit / 64;
            if let Some(slot) = self.high.get_mut(word) {
                *slot &= !(1u64 << (bit % 64));
            }
        }
    }

    #[inline]
    pub(crate) fn contains(&self, index: u32) -> bool {
        if index < 128 {
            (self.low & (1u128 << index)) != 0
        } else {
            let bit = (index - 128) as usize;
            let word = bit / 64;
            self.high
                .get(word)
                .is_some_and(|w| (*w & (1u64 << (bit % 64))) != 0)
        }
    }

    fn union_with(&mut self, other: &Self) {
        self.low |= other.low;
        if other.high.len() > self.high.len() {
            self.high.resize(other.high.len(), 0);
        }
        for (dst, &src) in self.high.iter_mut().zip(&other.high) {
            *dst |= src;
        }
    }

    /// Call `f` for every index present in `self` and absent from `excluded`.
    pub(crate) fn for_each_diff(&self, excluded: &Self, mut f: impl FnMut(u32)) {
        let mut bits = self.low & !excluded.low;
        while bits != 0 {
            let tz = bits.trailing_zeros();
            f(tz);
            bits &= bits - 1;
        }
        for (word_idx, &word) in self.high.iter().enumerate() {
            let excl = excluded.high.get(word_idx).copied().unwrap_or(0);
            let mut bits = word & !excl;
            let base = 128 + (word_idx as u32) * 64;
            while bits != 0 {
                let tz = bits.trailing_zeros();
                f(base + tz);
                bits &= bits - 1;
            }
        }
    }
}

/// Reference locals read and written anywhere inside a `Loop .. End` span.
pub(crate) struct LoopSummary {
    pub(crate) read_refs: LocalBitSet,
    pub(crate) written_refs: LocalBitSet,
}

/// A loop-invariant reference local with facts dominating `header`.
#[derive(Clone, Copy)]
struct LoopInvariant {
    header: Block,
    local_index: u32,
    pre_val: Value,
    non_null_at_entry: bool,
}

/// Joined reference-type fact across all exit edges of a single-reference-result
/// control frame.
#[derive(Clone, Copy, Debug)]
pub(crate) enum ResultJoin {
    /// Frame does not track a single reference result.
    None,
    /// Tracking a single reference result of canonical declared type `res_ty`;
    /// no incoming edge observed yet.
    Empty(RefType),
    /// Every observed edge so far is a subtype of `ty` (which is strictly
    /// tighter than `res_ty`).
    Known { res_ty: RefType, ty: RefType },
    /// At least one edge had no refinement over `res_ty`, or an untracked edge
    /// (such as `br_table` or `try_table` catch) targets this frame.
    Top,
}

impl ResultJoin {
    pub(crate) fn into_fact(self) -> Option<RefType> {
        match self {
            ResultJoin::Known { ty, .. } => Some(ty),
            ResultJoin::None | ResultJoin::Empty(_) | ResultJoin::Top => None,
        }
    }
}

/// The kind of control frame a scope belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FrameKind {
    Block,
    Loop,
    If,
}

/// The facts of one control frame.
#[derive(Clone, Copy)]
pub(crate) struct Scope {
    pub(crate) kind: FrameKind,
    mark: u32,
    init_mark: u32,
    invariant_mark: u32,
    /// For an `if`: the fact its consequent may assume, and its alternative.
    pub(crate) consequent: Option<(Value, RefType)>,
    pub(crate) alternative: Option<(Value, RefType)>,
    /// Joined reference-type fact for a single-reference-result frame.
    pub(crate) result_join: ResultJoin,
}

#[derive(Default)]
pub(crate) struct CastFacts {
    entries: Vec<Entry>,
    /// The latest entry for each value with facts.
    heads: HashMap<Value, u32>,
    scopes: Vec<Scope>,
    tests: HashMap<Value, Test>,
    /// Maps an unsealed loop-header parameter `v_loop` of a loop-invariant
    /// local to the exact SSA value `v_pre` entering the loop from its
    /// preheader. Since the local is unmodified in the loop, `v_loop` and
    /// `v_pre` are identically equal everywhere `v_loop` exists.
    aliases: HashMap<Value, Value>,
    /// Active loop-invariant reference locals with dominating facts, scoped
    /// to their enclosing `Loop` frames.
    loop_invariants: Vec<LoopInvariant>,
    /// Declared non-nullable reference locals that start uninitialized at
    /// function entry (parameters and nullable locals are always initialized).
    uninit_non_null_locals: LocalBitSet,
    /// Undo log of non-nullable locals initialized in active lexical scopes.
    non_null_local_inits: Vec<u32>,
    /// Set of non-nullable locals currently initialized in the active scope.
    non_null_local_init_set: LocalBitSet,
    /// Pre-scanned read/write summaries for reachable loops, keyed by the
    /// `Operator::Loop` byte offset.
    loop_summaries: HashMap<u64, LoopSummary>,
    /// End byte offset of the last top-level loop scanned; inner loops inside
    /// it already have summaries in `loop_summaries`.
    loop_scanned_until: u64,
    /// Byte offset of the `Operator::Loop` currently being translated.
    pub(crate) current_loop_pos: Option<u64>,
    /// The validator's type of the operand of the operator being translated,
    /// set before validation for the operators that read it.
    pub(crate) operand: Option<RefType>,
    /// Second reference operand type (used by `select` / `typed_select`).
    pub(crate) operand2: Option<RefType>,
    /// The reference of the struct or array access being translated, when it
    /// is known not to be null: the access needs no null check.
    pub(crate) non_null_access: Option<Value>,
}

impl CastFacts {
    pub(crate) fn clear(&mut self) {
        self.entries.clear();
        self.heads.clear();
        self.scopes.clear();
        self.tests.clear();
        self.aliases.clear();
        self.loop_invariants.clear();
        self.uninit_non_null_locals.clear();
        self.non_null_local_inits.clear();
        self.non_null_local_init_set.clear();
        self.loop_summaries.clear();
        self.loop_scanned_until = 0;
        self.current_loop_pos = None;
        self.operand = None;
        self.operand2 = None;
        self.non_null_access = None;
    }

    pub(crate) fn push_scope(&mut self, kind: FrameKind) {
        self.scopes.push(Scope {
            kind,
            mark: self.entries.len() as u32,
            init_mark: self.non_null_local_inits.len() as u32,
            invariant_mark: self.loop_invariants.len() as u32,
            consequent: None,
            alternative: None,
            result_join: ResultJoin::None,
        });
    }

    fn truncate(&mut self, len: u32) {
        while self.entries.len() as u32 > len {
            let entry = self.entries.pop().unwrap();
            if entry.previous == u32::MAX {
                self.heads.remove(&entry.value);
            } else {
                self.heads.insert(entry.value, entry.previous);
            }
        }
    }

    fn truncate_inits(&mut self, len: u32) {
        while self.non_null_local_inits.len() as u32 > len {
            let idx = self.non_null_local_inits.pop().unwrap();
            self.non_null_local_init_set.remove(idx);
        }
    }

    /// Leave the innermost frame; its facts no longer hold.
    pub(crate) fn pop_scope(&mut self) -> Option<Scope> {
        let scope = self.scopes.pop()?;
        self.truncate(scope.mark);
        self.truncate_inits(scope.init_mark);
        self.loop_invariants
            .truncate(scope.invariant_mark as usize);
        Some(scope)
    }

    /// Whether there is one scope per control frame and the innermost
    /// belongs to a frame of kind `innermost`.
    pub(crate) fn matches(&self, frames: usize, innermost: Option<FrameKind>) -> bool {
        self.scopes.len() == frames && self.scopes.last().map(|scope| scope.kind) == innermost
    }

    /// Mark a declared non-nullable local as initially uninitialized.
    pub(crate) fn declare_uninit_non_null_local(&mut self, index: u32) {
        self.uninit_non_null_locals.insert(index);
    }

    /// Record that `index` has been written in the current lexical scope.
    #[inline]
    pub(crate) fn mark_local_init(&mut self, index: u32) {
        if self.uninit_non_null_locals.contains(index)
            && !self.non_null_local_init_set.contains(index)
        {
            self.non_null_local_init_set.insert(index);
            self.non_null_local_inits.push(index);
        }
    }

    /// Whether `index` is definitely initialized at the current point.
    #[inline]
    pub(crate) fn is_local_initialized(&self, index: u32) -> bool {
        !self.uninit_non_null_locals.contains(index) || self.non_null_local_init_set.contains(index)
    }

    /// Lazily scan the `Loop .. End` span starting at `pos` (with `reader`
    /// positioned at the first operator inside the loop body) if it was not
    /// already covered by scanning an enclosing loop.
    pub(crate) fn scan_loop_if_needed(
        &mut self,
        pos: u64,
        mut reader: OperatorsReader<'_>,
        validator: &FuncValidator<impl WasmModuleResources>,
    ) {
        if pos < self.loop_scanned_until {
            return;
        }
        struct ActiveLoop {
            start_pos: u64,
            depth: u32,
            summary: LoopSummary,
        }
        let mut active = Vec::with_capacity(4);
        active.push(ActiveLoop {
            start_pos: pos,
            depth: 1,
            summary: LoopSummary {
                read_refs: LocalBitSet::default(),
                written_refs: LocalBitSet::default(),
            },
        });
        let mut depth: u32 = 1;
        let mut scanned: Vec<(u64, LoopSummary)> = Vec::new();
        while !reader.eof() {
            let op_pos = reader.original_position();
            let Ok(op) = reader.read() else {
                return;
            };
            match op {
                Operator::Block { .. } | Operator::If { .. } | Operator::TryTable { .. } => {
                    depth += 1;
                }
                Operator::Loop { .. } => {
                    depth += 1;
                    active.push(ActiveLoop {
                        start_pos: op_pos,
                        depth,
                        summary: LoopSummary {
                            read_refs: LocalBitSet::default(),
                            written_refs: LocalBitSet::default(),
                        },
                    });
                }
                Operator::End => {
                    if active.last().is_some_and(|l| l.depth == depth) {
                        let finished = active.pop().unwrap();
                        if let Some(parent) = active.last_mut() {
                            parent.summary.read_refs.union_with(&finished.summary.read_refs);
                            parent
                                .summary
                                .written_refs
                                .union_with(&finished.summary.written_refs);
                        }
                        scanned.push((finished.start_pos, finished.summary));
                    }
                    depth -= 1;
                    if depth == 0 {
                        let end_pos = reader.original_position();
                        for (start_pos, summary) in scanned {
                            self.loop_summaries.insert(start_pos, summary);
                        }
                        self.loop_scanned_until = end_pos;
                        return;
                    }
                }
                Operator::LocalGet { local_index } => {
                    if matches!(validator.get_local_type(local_index), Some(ValType::Ref(_))) {
                        active.last_mut().unwrap().summary.read_refs.insert(local_index);
                    }
                }
                Operator::LocalSet { local_index } | Operator::LocalTee { local_index } => {
                    if matches!(validator.get_local_type(local_index), Some(ValType::Ref(_))) {
                        active
                            .last_mut()
                            .unwrap()
                            .summary
                            .written_refs
                            .insert(local_index);
                    }
                }
                // Legacy EH has non-End frame terminators (`Delegate`), so
                // abort conservatively if encountered.
                Operator::Try { .. } | Operator::Delegate { .. } => return,
                _ => {}
            }
        }
    }

    pub(crate) fn take_loop_summary(&mut self) -> Option<LoopSummary> {
        let pos = self.current_loop_pos.take()?;
        self.loop_summaries.remove(&pos)
    }

    #[inline]
    pub(crate) fn has_any_facts(&self) -> bool {
        !self.entries.is_empty()
    }

    /// Record a loop-invariant local with dominating preheader value `pre_val`.
    /// Must be called after the loop's scope has been pushed, or right before
    /// pushing it — wait: we call it right AFTER `push_loop` so that
    /// `pop_scope` truncates it back to `scope.invariant_mark`.
    pub(crate) fn record_loop_invariant(
        &mut self,
        header: Block,
        local_index: u32,
        pre_val: Value,
        non_null_at_entry: bool,
    ) {
        self.loop_invariants.push(LoopInvariant {
            header,
            local_index,
            pre_val,
            non_null_at_entry,
        });
    }

    /// If `param_val` is a loop-header parameter for a loop-invariant local,
    /// alias `param_val -> pre_val` and return whether `pre_val` was proven
    /// non-null at loop entry (in the preheader).
    pub(crate) fn link_loop_param(
        &mut self,
        header: Block,
        local_index: u32,
        param_val: Value,
    ) -> bool {
        if self.loop_invariants.is_empty() {
            return false;
        }
        for inv in self.loop_invariants.iter().rev() {
            if inv.header == header && inv.local_index == local_index {
                if param_val != inv.pre_val {
                    self.aliases.entry(param_val).or_insert(inv.pre_val);
                }
                return inv.non_null_at_entry;
            }
        }
        false
    }

    /// `value` has type `ty` from here to the end of the current frame.
    pub(crate) fn add(&mut self, value: Value, ty: RefType) {
        let previous = self.heads.get(&value).copied().unwrap_or(u32::MAX);
        let index = self.entries.len() as u32;
        self.entries.push(Entry {
            value,
            ty,
            previous,
        });
        self.heads.insert(value, index);
    }

    /// `result` is 1 when `reference` has type `ty`, 0 otherwise.
    pub(crate) fn record_test(&mut self, result: Value, reference: Value, ty: RefType) {
        self.tests.insert(
            result,
            Test {
                reference,
                ty,
                negated: false,
            },
        );
    }

    /// `result` is the `i32.eqz` of `argument`.
    pub(crate) fn record_eqz(&mut self, argument: Value, result: Value) {
        if let Some(test) = self.tests.get(&argument).copied() {
            self.tests.insert(
                result,
                Test {
                    negated: !test.negated,
                    ..test
                },
            );
        }
    }

    /// An `if` on `condition` was just entered (its frame is the innermost).
    pub(crate) fn enter_if(&mut self, condition: Value) {
        let Some(test) = self.tests.get(&condition).copied() else {
            return;
        };
        let fact = Some((test.reference, test.ty));
        let scope = self.scopes.last_mut().unwrap();
        if test.negated {
            scope.alternative = fact;
        } else {
            scope.consequent = fact;
            self.add(test.reference, test.ty);
        }
    }

    /// The innermost `if` turns to its `else`; `reachable` is whether the
    /// alternative is.
    pub(crate) fn enter_else(&mut self, reachable: bool) {
        let scope = *self.scopes.last().unwrap();
        self.truncate(scope.mark);
        self.truncate_inits(scope.init_mark);
        self.loop_invariants
            .truncate(scope.invariant_mark as usize);
        if let (true, Some((value, ty))) = (reachable, scope.alternative) {
            self.add(value, ty);
        }
    }

    /// Execution continues past a `br_if` on `condition`.
    pub(crate) fn fall_through_br_if(&mut self, condition: Value) {
        if let Some(test) = self.tests.get(&condition).copied() {
            if test.negated {
                self.add(test.reference, test.ty);
            }
        }
    }

    /// Enable single-reference-result join tracking on the innermost scope.
    pub(crate) fn set_top_result_join(&mut self, res_ty: RefType) {
        if let Some(scope) = self.scopes.last_mut() {
            scope.result_join = ResultJoin::Empty(res_ty);
        }
    }

    /// Conservatively stop tracking the result join of `scope_idx`.
    pub(crate) fn invalidate_result_join(&mut self, scope_idx: usize) {
        if let Some(scope) = self.scopes.get_mut(scope_idx) {
            if !matches!(scope.result_join, ResultJoin::None) {
                scope.result_join = ResultJoin::Top;
            }
        }
    }

    /// Join an incoming exit edge carrying `value` (with optional validated
    /// type `operand_ty`) into `scope_idx`'s `result_join`.
    pub(crate) fn join_frame_result(
        &mut self,
        resources: &impl WasmModuleResources,
        scope_idx: usize,
        value: Value,
        operand_ty: Option<RefType>,
    ) {
        let Some(current) = self.scopes.get(scope_idx).map(|s| s.result_join) else {
            return;
        };
        let res_ty = match current {
            ResultJoin::Empty(res_ty) | ResultJoin::Known { res_ty, .. } => res_ty,
            ResultJoin::None | ResultJoin::Top => return,
        };
        let edge_ty = self.best_type(resources, value, operand_ty, res_ty);
        let next = if edge_ty == res_ty {
            ResultJoin::Top
        } else {
            match current {
                ResultJoin::Empty(_) => ResultJoin::Known {
                    res_ty,
                    ty: edge_ty,
                },
                ResultJoin::Known { ty, .. } => {
                    let joined = join_ref_types(resources, ty, edge_ty, res_ty);
                    if joined == res_ty {
                        ResultJoin::Top
                    } else {
                        ResultJoin::Known { res_ty, ty: joined }
                    }
                }
                ResultJoin::None | ResultJoin::Top => unreachable!(),
            }
        };
        self.scopes[scope_idx].result_join = next;
    }

    /// Join the two arms of a reference-typed `select` onto `result`.
    pub(crate) fn join_select(
        &mut self,
        resources: &impl WasmModuleResources,
        result: Value,
        arg1: Value,
        ty1: RefType,
        arg2: Value,
        ty2: RefType,
        res_ty: RefType,
    ) {
        let best1 = self.best_type(resources, arg1, Some(ty1), res_ty);
        if best1 == res_ty {
            return;
        }
        let best2 = self.best_type(resources, arg2, Some(ty2), res_ty);
        if best2 == res_ty {
            return;
        }
        let joined = join_ref_types(resources, best1, best2, res_ty);
        if joined != res_ty {
            self.add(result, joined);
        }
    }

    #[inline]
    fn for_each_fact(&self, mut value: Value, mut f: impl FnMut(RefType) -> bool) -> bool {
        let check_aliases = !self.aliases.is_empty();
        loop {
            let mut index = self.heads.get(&value).copied().unwrap_or(u32::MAX);
            while index != u32::MAX {
                let entry = &self.entries[index as usize];
                if f(entry.ty) {
                    return true;
                }
                index = entry.previous;
            }
            if !check_aliases {
                return false;
            }
            match self.aliases.get(&value) {
                Some(&parent) => value = parent,
                None => return false,
            }
        }
    }

    /// Whether `value` (or any loop-preheader alias of it) has at least one
    /// active fact.
    pub(crate) fn has_facts(&self, value: Value) -> bool {
        self.for_each_fact(value, |_| true)
    }

    /// Follow one step in the loop-invariant preheader alias chain, if any.
    #[inline]
    pub(crate) fn parent_alias(&self, value: Value) -> Option<Value> {
        if self.aliases.is_empty() {
            None
        } else {
            self.aliases.get(&value).copied()
        }
    }

    /// Most specific known `RefType` for `value`, bounded above by `res_ty`.
    fn best_type(
        &self,
        resources: &impl WasmModuleResources,
        value: Value,
        operand_ty: Option<RefType>,
        res_ty: RefType,
    ) -> RefType {
        let non_null = self.non_null(value, operand_ty);
        let mut best = if non_null && res_ty.is_nullable() {
            res_ty.as_non_null()
        } else {
            res_ty
        };
        let mut refine = |ty: RefType| {
            let candidate = if non_null && ty.is_nullable() {
                ty.as_non_null()
            } else {
                ty
            };
            if resources.is_subtype(ValType::Ref(candidate), ValType::Ref(best)) {
                best = candidate;
            }
        };
        if let Some(op_ty) = operand_ty {
            refine(op_ty);
        }
        self.for_each_fact(value, |ty| {
            refine(ty);
            false
        });
        best
    }

    /// What is known about testing `value`, whose validated type is
    /// `operand`, against `target`.
    pub(crate) fn known(
        &self,
        resources: &impl WasmModuleResources,
        value: Value,
        operand: RefType,
        target: RefType,
    ) -> Known {
        let is_subtype = |a: RefType| resources.is_subtype(ValType::Ref(a), ValType::Ref(target));
        if is_subtype(operand) {
            return Known::Always;
        }
        let mut non_null = !operand.is_nullable();
        if self.for_each_fact(value, |ty| {
            if is_subtype(ty) {
                return true;
            }
            non_null |= !ty.is_nullable();
            false
        }) {
            return Known::Always;
        }
        if non_null {
            if is_subtype(operand.as_non_null()) {
                return Known::Always;
            }
            if self.for_each_fact(value, |ty| is_subtype(ty.as_non_null())) {
                return Known::Always;
            }
            return Known::Unknown;
        }
        if is_subtype(operand.as_non_null()) {
            return Known::UnlessNull;
        }
        if self.for_each_fact(value, |ty| is_subtype(ty.as_non_null())) {
            return Known::UnlessNull;
        }
        Known::Unknown
    }

    /// Whether `value`, whose validated type is `operand`, is known not to be
    /// null.
    pub(crate) fn non_null(&self, value: Value, operand: Option<RefType>) -> bool {
        if operand.is_some_and(|ty| !ty.is_nullable()) {
            return true;
        }
        self.for_each_fact(value, |ty| !ty.is_nullable())
    }
}

/// Common supertype of `a` and `b`, bounded above by `res_ty`.
fn join_ref_types(
    resources: &impl WasmModuleResources,
    a: RefType,
    b: RefType,
    res_ty: RefType,
) -> RefType {
    let nullable = a.is_nullable() || b.is_nullable();
    if resources.is_subtype(ValType::Ref(a.as_non_null()), ValType::Ref(b.as_non_null())) {
        return RefType::new(nullable, b.heap_type()).unwrap_or(res_ty);
    }
    if resources.is_subtype(ValType::Ref(b.as_non_null()), ValType::Ref(a.as_non_null())) {
        return RefType::new(nullable, a.heap_type()).unwrap_or(res_ty);
    }
    if !nullable && res_ty.is_nullable() {
        return res_ty.as_non_null();
    }
    res_ty
}
