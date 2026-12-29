//! Offscript: what a function's earlier type tests and casts already proved
//! about a reference, so that a later `ref.test`, `ref.cast`, `br_on_cast`
//! or null check of the same reference can be answered without inspecting the
//! object again, or by comparing an already-loaded `VMGcHeader` type index.
//!
//! A fact says that one SSA value (a reference) has a reference type, lacks a
//! tested reference type / low-bit tag / nullability, or carries a cached
//! `VMGcHeader` shared type index (or `VMGcKind`) or safepoint-free native
//! object base pointer. SSA values never change, so the only question is where
//! a fact holds:
//!
//! - after a `ref.cast` or `ref.as_non_null` that did not trap, after a
//!   `struct.get`/`array.get`-like access that did not trap on null, after a
//!   `br_on_null` fall-through, after the fall-through of a `br_on_cast_fail`,
//!   after the fall-through of a `br_on_cast` (negative fact!), and when a
//!   narrower reference is stored into a wider local via `local.set`/`local.tee`:
//!   in the rest of the current Wasm control frame;
//! - in the consequent of an `if` whose condition is a `ref.test` / `ref.is_null`
//!   of the value, and in the alternative (positive on one side, negative on the
//!   other);
//! - after a `br_if` on a `ref.test` / `ref.is_null` or its `i32.eqz`: in the
//!   rest of the current frame;
//! - after an `if` whose condition decides a test and one of whose arms
//!   cannot reach the `end` (it returns, branches elsewhere or traps), when
//!   nothing branches to the `if`'s label: in the rest of the enclosing frame;
//! - across a loop header for a reference local that has no `local.set` or
//!   `local.tee` anywhere inside the `loop .. end` span: the unsealed header
//!   parameter aliases the exact SSA value entering the loop from its
//!   preheader, so every GC-invariant fact dominating the loop holds throughout
//!   the loop;
//! - at a single-reference-result join (`if .. else .. end`, `block .. end`,
//!   `loop .. end`, or `select`) when every incoming edge carries a proven
//!   subtype or non-null fact: the common supertype / non-nullness holds on
//!   the joined result value in the enclosing frame.

use cranelift_codegen::ir::{Block, Inst, Value};
use std::collections::HashMap;
use std::vec::Vec;
use wasmparser::{
    AbstractHeapType, FuncValidator, HeapType, Operator, OperatorsReader, RefType, ValType,
    WasmModuleResources,
};

/// Gate for Wave 10D dominated negative cast facts, `VMGcHeader` type-id CSE,
/// and safepoint-bounded `obj_ptr` reuse (`OFFSCRIPT_FAST_GC_CASTS=0` disables
/// for A/B measurement).
pub(crate) fn offscript_fast_gc_casts() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OFFSCRIPT_FAST_GC_CASTS").as_deref() != Ok("0"))
}

pub(crate) const FACT_NON_NULL: u8 = 1 << 0;
pub(crate) const FACT_NON_I31: u8 = 1 << 1;
pub(crate) const FACT_NON_SMI: u8 = 1 << 2;

/// What is already known about the outcome of testing a reference against a
/// type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Known {
    /// The test succeeds: the reference's type is a subtype of the target.
    Always,
    /// The test succeeds exactly when the reference is not null.
    UnlessNull,
    /// The test fails: the reference's type is disjoint from the target.
    Never,
    /// The test succeeds only when the reference is null.
    OnlyNull,
    /// The object must be inspected.
    Unknown,
}

#[derive(Clone, Copy)]
pub(crate) enum BranchFact {
    Positive {
        value: Value,
        ty: Option<RefType>,
        bits: u8,
    },
    Negative {
        value: Value,
        bits: u8,
        not_ty: Option<RefType>,
    },
}

#[derive(Clone, Copy)]
struct Test {
    reference: Value,
    /// Positive type when the underlying test succeeds (`None` for pure non-null).
    ty: Option<RefType>,
    /// Bits proven when the underlying test succeeds.
    pos_bits: u8,
    /// Bits proven when the underlying test fails.
    neg_bits: u8,
    /// The value is 1 when the underlying test failed (`i32.eqz` of `ref.test`,
    /// or `ref.is_null`).
    negated: bool,
}

#[derive(Clone, Copy)]
enum EntryKind {
    Positive(RefType),
    Negative {
        bits: u8,
        not_ty: Option<RefType>,
    },
    ObjPtr {
        ptr: Value,
        def_block: Block,
        def_inst: Inst,
        checked_size: u32,
        loop_id: u32,
    },
}

struct Entry {
    value: Value,
    kind: EntryKind,
    /// The previous entry for the same value, or `u32::MAX`.
    previous: u32,
}

struct HeaderEntry {
    value: Value,
    previous: Option<Value>,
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
    hdr_ty_mark: u32,
    hdr_kind_mark: u32,
    init_mark: u32,
    invariant_mark: u32,
    prev_loop_id: u32,
    /// True while this is a plain `Block` whose `next_block` has received zero
    /// branch/catch predecessors so far, so any point reached before the first
    /// exit branch dominates `next_block` and the code after `End`.
    unconditional: bool,
    /// For an `if`: the fact its consequent may assume, and its alternative.
    pub(crate) consequent: Option<BranchFact>,
    pub(crate) alternative: Option<BranchFact>,
    /// Joined reference-type fact for a single-reference-result frame.
    pub(crate) result_join: ResultJoin,
}

#[derive(Default)]
pub(crate) struct CastFacts {
    entries: Vec<Entry>,
    /// The latest entry for each value with facts.
    heads: HashMap<Value, u32>,
    /// Dominated GC-invariant `VMGcHeader` shared type-index SSA values (`I32`,
    /// with `u32::MAX` sentinel for null / `i31` / immediate `Number` / `extern`).
    header_type_ids: HashMap<Value, Value>,
    header_type_log: Vec<HeaderEntry>,
    /// Dominated GC-invariant `VMGcHeader` kind SSA values (`I32`, `0` sentinel
    /// for null / `i31` / immediate `Number`).
    header_kinds: HashMap<Value, Value>,
    header_kind_log: Vec<HeaderEntry>,
    scopes: Vec<Scope>,
    tests: HashMap<Value, Test>,
    /// Maps an unsealed loop-header parameter `v_loop` of a loop-invariant
    /// local to the exact SSA value `v_pre` entering the loop from its
    /// preheader.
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
    /// Monotonic counter assigning a distinct id to each `Loop` frame.
    next_loop_id: u32,
    /// Id of the innermost enclosing `Loop` frame (`0` outside all loops).
    active_loop_id: u32,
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

#[inline]
fn positive_type_bits(ty: RefType) -> u8 {
    let mut bits = 0;
    if !ty.is_nullable() {
        bits |= FACT_NON_NULL;
    }
    match ty.heap_type() {
        HeapType::Abstract {
            ty:
                AbstractHeapType::Struct
                | AbstractHeapType::Array
                | AbstractHeapType::None
                | AbstractHeapType::NoExtern
                | AbstractHeapType::Exn
                | AbstractHeapType::NoExn
                | AbstractHeapType::Func
                | AbstractHeapType::NoFunc,
            ..
        }
        | HeapType::Concrete(_)
        | HeapType::Exact(_) => {
            bits |= FACT_NON_I31;
        }
        _ => {}
    }
    match ty.heap_type() {
        HeapType::Abstract {
            ty:
                AbstractHeapType::I31
                | AbstractHeapType::Array
                | AbstractHeapType::None
                | AbstractHeapType::NoExtern
                | AbstractHeapType::Exn
                | AbstractHeapType::NoExn
                | AbstractHeapType::Func
                | AbstractHeapType::NoFunc,
            ..
        } => {
            bits |= FACT_NON_SMI;
        }
        _ => {}
    }
    bits
}

#[inline]
fn is_uninhabited_bottom(ty: RefType) -> bool {
    matches!(
        ty.heap_type(),
        HeapType::Abstract {
            ty: AbstractHeapType::None
                | AbstractHeapType::NoFunc
                | AbstractHeapType::NoExtern
                | AbstractHeapType::NoExn
                | AbstractHeapType::NoCont,
            ..
        }
    )
}

impl CastFacts {
    #[inline]
    pub(crate) fn fast_enabled(&self) -> bool {
        offscript_fast_gc_casts()
    }

    #[inline]
    pub(crate) fn failed_bits(
        &self,
        nullable: bool,
        proves_non_i31: bool,
        proves_non_smi: bool,
    ) -> u8 {
        if !offscript_fast_gc_casts() {
            return 0;
        }
        let mut bits = 0;
        if nullable {
            bits |= FACT_NON_NULL;
        }
        if proves_non_i31 {
            bits |= FACT_NON_I31;
        }
        if proves_non_smi {
            bits |= FACT_NON_SMI;
        }
        bits
    }

    pub(crate) fn clear(&mut self) {
        self.entries.clear();
        self.heads.clear();
        self.header_type_ids.clear();
        self.header_type_log.clear();
        self.header_kinds.clear();
        self.header_kind_log.clear();
        self.scopes.clear();
        self.tests.clear();
        self.aliases.clear();
        self.loop_invariants.clear();
        self.uninit_non_null_locals.clear();
        self.non_null_local_inits.clear();
        self.non_null_local_init_set.clear();
        self.loop_summaries.clear();
        self.loop_scanned_until = 0;
        self.next_loop_id = 0;
        self.active_loop_id = 0;
        self.current_loop_pos = None;
        self.operand = None;
        self.operand2 = None;
        self.non_null_access = None;
    }

    pub(crate) fn push_scope(&mut self, kind: FrameKind) {
        let prev_loop_id = self.active_loop_id;
        if kind == FrameKind::Loop {
            self.next_loop_id = self.next_loop_id.wrapping_add(1);
            self.active_loop_id = self.next_loop_id;
        }
        self.scopes.push(Scope {
            kind,
            mark: self.entries.len() as u32,
            hdr_ty_mark: self.header_type_log.len() as u32,
            hdr_kind_mark: self.header_kind_log.len() as u32,
            init_mark: self.non_null_local_inits.len() as u32,
            invariant_mark: self.loop_invariants.len() as u32,
            prev_loop_id,
            unconditional: kind == FrameKind::Block && self.scopes.len() > 0,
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

    fn truncate_header_types(&mut self, len: u32) {
        while self.header_type_log.len() as u32 > len {
            let entry = self.header_type_log.pop().unwrap();
            match entry.previous {
                Some(prev) => {
                    self.header_type_ids.insert(entry.value, prev);
                }
                None => {
                    self.header_type_ids.remove(&entry.value);
                }
            }
        }
    }

    fn truncate_header_kinds(&mut self, len: u32) {
        while self.header_kind_log.len() as u32 > len {
            let entry = self.header_kind_log.pop().unwrap();
            match entry.previous {
                Some(prev) => {
                    self.header_kinds.insert(entry.value, prev);
                }
                None => {
                    self.header_kinds.remove(&entry.value);
                }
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
        self.truncate_header_types(scope.hdr_ty_mark);
        self.truncate_header_kinds(scope.hdr_kind_mark);
        self.truncate_inits(scope.init_mark);
        self.loop_invariants
            .truncate(scope.invariant_mark as usize);
        self.active_loop_id = scope.prev_loop_id;
        Some(scope)
    }

    /// Record that a branch or catch edge targets `scope_idx`: `scope_idx`'s
    /// `next_block` (and every inner scope) now has a predecessor before any
    /// subsequent instruction.
    #[inline]
    pub(crate) fn mark_branched(&mut self, scope_idx: usize) {
        if let Some(tail) = self.scopes.get_mut(scope_idx..) {
            for s in tail {
                s.unconditional = false;
            }
        }
    }

    /// Mark the innermost scope non-unconditional (e.g. `TryTable`).
    #[inline]
    pub(crate) fn mark_top_non_unconditional(&mut self) {
        if let Some(scope) = self.scopes.last_mut() {
            scope.unconditional = false;
        }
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
            || !self.header_type_ids.is_empty()
            || !self.header_kinds.is_empty()
    }

    /// Record a loop-invariant local with dominating preheader value `pre_val`.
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

    fn push_entry(&mut self, value: Value, kind: EntryKind) {
        let previous = self.heads.get(&value).copied().unwrap_or(u32::MAX);
        let index = self.entries.len() as u32;
        self.entries.push(Entry {
            value,
            kind,
            previous,
        });
        self.heads.insert(value, index);
    }

    /// `value` has type `ty` from here to the end of the current frame.
    pub(crate) fn add(&mut self, value: Value, ty: RefType) {
        self.push_entry(value, EntryKind::Positive(ty));
    }

    /// Record negative / bit facts proven on `value` in the current frame.
    pub(crate) fn add_negative(&mut self, value: Value, bits: u8, not_ty: Option<RefType>) {
        if !offscript_fast_gc_casts() || (bits == 0 && not_ty.is_none()) {
            return;
        }
        self.push_entry(value, EntryKind::Negative { bits, not_ty });
    }

    /// Apply a `BranchFact` to the current frame.
    pub(crate) fn apply_branch_fact(&mut self, fact: BranchFact) {
        match fact {
            BranchFact::Positive { value, ty, bits } => {
                if let Some(ty) = ty {
                    self.add(value, ty);
                }
                if bits != 0 {
                    self.add_negative(value, bits, None);
                }
            }
            BranchFact::Negative {
                value,
                bits,
                not_ty,
            } => {
                self.add_negative(value, bits, not_ty);
            }
        }
    }

    /// Record a GC-invariant `VMGcHeader` shared type-index SSA value (`I32`)
    /// for `value`. Hoists across trailing `unconditional` `Block` scopes whose
    /// `next_block` has zero predecessors so far.
    pub(crate) fn record_header_type_id(&mut self, value: Value, type_id: Value) {
        if !offscript_fast_gc_casts() || self.header_type_ids.contains_key(&value) {
            return;
        }
        let old_len = self.header_type_log.len() as u32;
        let previous = self.header_type_ids.insert(value, type_id);
        self.header_type_log.push(HeaderEntry { value, previous });
        for s in self.scopes.iter_mut().rev().take_while(|s| s.unconditional) {
            if s.hdr_ty_mark == old_len {
                s.hdr_ty_mark = old_len + 1;
            }
        }
    }

    /// Look up a dominating GC-invariant `VMGcHeader` shared type-index SSA
    /// value (`I32`) for `value` (following loop-invariant preheader aliases).
    pub(crate) fn header_type_id(&self, mut value: Value) -> Option<Value> {
        if !offscript_fast_gc_casts() || self.header_type_ids.is_empty() {
            return None;
        }
        let check_aliases = !self.aliases.is_empty();
        loop {
            if let Some(&ty_id) = self.header_type_ids.get(&value) {
                return Some(ty_id);
            }
            if !check_aliases {
                return None;
            }
            value = *self.aliases.get(&value)?;
        }
    }

    /// Record a GC-invariant `VMGcHeader` kind SSA value (`I32`) for `value`.
    pub(crate) fn record_header_kind(&mut self, value: Value, kind_val: Value) {
        if !offscript_fast_gc_casts() || self.header_kinds.contains_key(&value) {
            return;
        }
        let old_len = self.header_kind_log.len() as u32;
        let previous = self.header_kinds.insert(value, kind_val);
        self.header_kind_log.push(HeaderEntry { value, previous });
        for s in self.scopes.iter_mut().rev().take_while(|s| s.unconditional) {
            if s.hdr_kind_mark == old_len {
                s.hdr_kind_mark = old_len + 1;
            }
        }
    }

    /// Look up a dominating GC-invariant `VMGcHeader` kind SSA value (`I32`).
    pub(crate) fn header_kind(&self, mut value: Value) -> Option<Value> {
        if !offscript_fast_gc_casts() || self.header_kinds.is_empty() {
            return None;
        }
        let check_aliases = !self.aliases.is_empty();
        loop {
            if let Some(&k) = self.header_kinds.get(&value) {
                return Some(k);
            }
            if !check_aliases {
                return None;
            }
            value = *self.aliases.get(&value)?;
        }
    }

    /// Record a dominating native heap object base pointer `ptr` (`gc_ref[0]`),
    /// bounds-checked for `checked_size` bytes at `(def_block, def_inst)`.
    pub(crate) fn record_obj_ptr(
        &mut self,
        value: Value,
        ptr: Value,
        def_block: Block,
        def_inst: Inst,
        checked_size: u32,
    ) {
        if !offscript_fast_gc_casts() || checked_size == 0 {
            return;
        }
        self.push_entry(
            value,
            EntryKind::ObjPtr {
                ptr,
                def_block,
                def_inst,
                checked_size,
                loop_id: self.active_loop_id,
            },
        );
    }

    /// Look up the latest dominating `ObjPtr` entry for `value` defined in the
    /// current `active_loop_id` with `checked_size >= needed_size`. Caller must
    /// still verify no safepoint instruction was emitted since `def_inst`.
    pub(crate) fn lookup_obj_ptr(
        &self,
        value: Value,
        needed_size: u32,
    ) -> Option<(Value, Block, Inst)> {
        if !offscript_fast_gc_casts() {
            return None;
        }
        let cur_loop = self.active_loop_id;
        let mut index = self.heads.get(&value).copied().unwrap_or(u32::MAX);
        while index != u32::MAX {
            let entry = &self.entries[index as usize];
            if let EntryKind::ObjPtr {
                ptr,
                def_block,
                def_inst,
                checked_size,
                loop_id,
            } = entry.kind
            {
                if loop_id == cur_loop && checked_size >= needed_size {
                    return Some((ptr, def_block, def_inst));
                }
            }
            index = entry.previous;
        }
        None
    }

    /// `result` is 1 when `reference` has type `ty`, 0 otherwise.
    pub(crate) fn record_test(
        &mut self,
        result: Value,
        reference: Value,
        ty: Option<RefType>,
        neg_bits: u8,
    ) {
        if ty.is_none() && neg_bits == 0 {
            return;
        }
        self.tests.insert(
            result,
            Test {
                reference,
                ty,
                pos_bits: 0,
                neg_bits: if offscript_fast_gc_casts() { neg_bits } else { 0 },
                negated: false,
            },
        );
    }

    /// `result` is `ref.is_null(reference)` (1 when null, 0 when non-null).
    pub(crate) fn record_is_null(&mut self, result: Value, reference: Value) {
        if !offscript_fast_gc_casts() {
            return;
        }
        self.tests.insert(
            result,
            Test {
                reference,
                ty: None,
                pos_bits: FACT_NON_NULL,
                neg_bits: 0,
                negated: true,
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

    #[inline]
    fn test_facts(test: Test) -> (Option<BranchFact>, Option<BranchFact>) {
        let pos = (test.ty.is_some() || test.pos_bits != 0).then_some(BranchFact::Positive {
            value: test.reference,
            ty: test.ty,
            bits: test.pos_bits,
        });
        let neg = (offscript_fast_gc_casts() && (test.neg_bits != 0 || test.ty.is_some()))
            .then_some(BranchFact::Negative {
                value: test.reference,
                bits: test.neg_bits,
                not_ty: test.ty,
            });
        if test.negated {
            (neg, pos)
        } else {
            (pos, neg)
        }
    }

    /// An `if` on `condition` was just entered (its frame is the innermost).
    pub(crate) fn enter_if(&mut self, condition: Value) {
        let Some(test) = self.tests.get(&condition).copied() else {
            return;
        };
        let (consequent, alternative) = Self::test_facts(test);
        let scope = self.scopes.last_mut().unwrap();
        scope.consequent = consequent;
        scope.alternative = alternative;
        if let Some(fact) = consequent {
            self.apply_branch_fact(fact);
        }
    }

    /// The innermost `if` turns to its `else`; `reachable` is whether the
    /// alternative is.
    pub(crate) fn enter_else(&mut self, reachable: bool) {
        let scope = *self.scopes.last().unwrap();
        self.truncate(scope.mark);
        self.truncate_header_types(scope.hdr_ty_mark);
        self.truncate_header_kinds(scope.hdr_kind_mark);
        self.truncate_inits(scope.init_mark);
        self.loop_invariants
            .truncate(scope.invariant_mark as usize);
        if let (true, Some(fact)) = (reachable, scope.alternative) {
            self.apply_branch_fact(fact);
        }
    }

    /// Execution continues past a `br_if` on `condition` (`condition == 0`).
    pub(crate) fn fall_through_br_if(&mut self, condition: Value) {
        if let Some(test) = self.tests.get(&condition).copied() {
            let (_when_nonzero, when_zero) = Self::test_facts(test);
            if let Some(fact) = when_zero {
                self.apply_branch_fact(fact);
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
        self.mark_branched(scope_idx);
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
    fn for_each_entry(&self, mut value: Value, mut f: impl FnMut(&EntryKind) -> bool) -> bool {
        let check_aliases = !self.aliases.is_empty();
        loop {
            let mut index = self.heads.get(&value).copied().unwrap_or(u32::MAX);
            while index != u32::MAX {
                let entry = &self.entries[index as usize];
                if f(&entry.kind) {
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

    #[inline]
    fn for_each_positive(&self, value: Value, mut f: impl FnMut(RefType) -> bool) -> bool {
        self.for_each_entry(value, |kind| match *kind {
            EntryKind::Positive(ty) => f(ty),
            _ => false,
        })
    }

    /// Whether `value` (or any loop-preheader alias of it) has at least one
    /// active GC-invariant fact.
    pub(crate) fn has_facts(&self, value: Value) -> bool {
        self.for_each_entry(value, |kind| {
            matches!(kind, EntryKind::Positive(_) | EntryKind::Negative { .. })
        }) || self.header_type_id(value).is_some()
            || self.header_kind(value).is_some()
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

    /// Combined representation bits (`FACT_NON_NULL | FACT_NON_I31 | FACT_NON_SMI`)
    /// proven for `value`.
    pub(crate) fn proven_bits(&self, value: Value) -> u8 {
        let mut bits = 0;
        self.for_each_entry(value, |kind| {
            match *kind {
                EntryKind::Positive(ty) => bits |= positive_type_bits(ty),
                EntryKind::Negative { bits: b, .. } => bits |= b,
                EntryKind::ObjPtr { .. } => {}
            }
            false
        });
        bits
    }

    #[inline]
    pub(crate) fn non_i31(&self, value: Value) -> bool {
        (self.proven_bits(value) & FACT_NON_I31) != 0
    }

    #[inline]
    pub(crate) fn non_smi(&self, value: Value) -> bool {
        (self.proven_bits(value) & FACT_NON_SMI) != 0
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
        self.for_each_positive(value, |ty| {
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
        let is_sub = |a: RefType, b: RefType| resources.is_subtype(ValType::Ref(a), ValType::Ref(b));
        if is_sub(operand, target) {
            return Known::Always;
        }
        let mut non_null = !operand.is_nullable();
        let mut bits = positive_type_bits(operand);
        if self.for_each_entry(value, |kind| match *kind {
            EntryKind::Positive(ty) => {
                if is_sub(ty, target) {
                    return true;
                }
                non_null |= !ty.is_nullable();
                bits |= positive_type_bits(ty);
                false
            }
            EntryKind::Negative { bits: b, .. } => {
                bits |= b;
                non_null |= (b & FACT_NON_NULL) != 0;
                false
            }
            EntryKind::ObjPtr { .. } => false,
        }) {
            return Known::Always;
        }
        if non_null {
            if is_sub(operand.as_non_null(), target) {
                return Known::Always;
            }
            if self.for_each_positive(value, |ty| is_sub(ty.as_non_null(), target)) {
                return Known::Always;
            }
        } else {
            if is_sub(operand.as_non_null(), target) {
                return Known::UnlessNull;
            }
            if self.for_each_positive(value, |ty| is_sub(ty.as_non_null(), target)) {
                return Known::UnlessNull;
            }
        }

        if offscript_fast_gc_casts() {
            let target_nn = target.as_non_null();
            let impossible_when_non_null = is_uninhabited_bottom(target_nn)
                || (target_nn == RefType::I31REF.as_non_null() && (bits & FACT_NON_I31) != 0)
                || (!is_uninhabited_bottom(operand)
                    && !is_sub(operand.as_non_null(), target_nn)
                    && !is_sub(target_nn, operand.as_non_null()))
                || self.for_each_entry(value, |kind| match *kind {
                    EntryKind::Positive(pos_ty) => {
                        !is_uninhabited_bottom(pos_ty)
                            && !is_sub(pos_ty.as_non_null(), target_nn)
                            && !is_sub(target_nn, pos_ty.as_non_null())
                    }
                    EntryKind::Negative {
                        not_ty: Some(not_ty),
                        ..
                    } => is_sub(target_nn, not_ty.as_non_null()),
                    _ => false,
                });
            if impossible_when_non_null {
                return if !target.is_nullable() || non_null {
                    Known::Never
                } else {
                    Known::OnlyNull
                };
            }
        }

        Known::Unknown
    }

    /// Whether `value`, whose validated type is `operand`, is known not to be
    /// null.
    pub(crate) fn non_null(&self, value: Value, operand: Option<RefType>) -> bool {
        if operand.is_some_and(|ty| !ty.is_nullable()) {
            return true;
        }
        self.for_each_entry(value, |kind| match *kind {
            EntryKind::Positive(ty) => !ty.is_nullable(),
            EntryKind::Negative { bits, .. } => (bits & FACT_NON_NULL) != 0,
            EntryKind::ObjPtr { .. } => false,
        })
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
