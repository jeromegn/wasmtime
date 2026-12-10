//! Offscript: what a function's earlier type tests and casts already proved
//! about a reference, so that a later `ref.test`, `ref.cast`, `br_on_cast`
//! or null check of the same reference can be answered without inspecting the
//! object again.
//!
//! A fact says that one SSA value (a reference) has a reference type. SSA
//! values never change, so the only question is where a fact holds:
//!
//! - after a `ref.cast` or `ref.as_non_null` that did not trap, after a
//!   `struct.get`/`array.get`-like access that did not trap on null, and after
//!   the fall-through of a `br_on_cast_fail`: in the rest of the current Wasm
//!   control frame;
//! - in the consequent of an `if` whose condition is a `ref.test` of the
//!   value, and in the alternative of one whose condition is its `i32.eqz`;
//! - after a `br_if` on the `i32.eqz` of a `ref.test`: in the rest of the
//!   current frame;
//! - after an `if` whose condition decides a test and one of whose arms
//!   cannot reach the `end` (it returns, branches elsewhere or traps), when
//!   nothing branches to the `if`'s label: in the rest of the enclosing frame.
//!
//! Structured Wasm control flow cannot enter a frame in the middle: everything
//! after a point in a frame, nested frames included, is dominated by that
//! point, and the code after a frame's `end` is reached from wherever the
//! frame was left. So facts are kept in a stack that is cut back to its length
//! at a frame's entry when the frame ends (and when an `if` turns to its
//! `else`). A reference read from a local at a join (a loop header, the code
//! after a block) is a new SSA value with no facts, which is conservative.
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

use cranelift_codegen::ir::Value;
use std::collections::HashMap;
use std::vec::Vec;
use wasmparser::{RefType, ValType, WasmModuleResources};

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
    /// For an `if`: the fact its consequent may assume, and its alternative.
    pub(crate) consequent: Option<(Value, RefType)>,
    pub(crate) alternative: Option<(Value, RefType)>,
}

#[derive(Default)]
pub(crate) struct CastFacts {
    entries: Vec<Entry>,
    /// The latest entry for each value with facts.
    heads: HashMap<Value, u32>,
    scopes: Vec<Scope>,
    tests: HashMap<Value, Test>,
    /// The validator's type of the operand of the operator being translated,
    /// set before validation for the operators below that read it.
    pub(crate) operand: Option<RefType>,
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
        self.operand = None;
        self.non_null_access = None;
    }

    pub(crate) fn push_scope(&mut self, kind: FrameKind) {
        self.scopes.push(Scope {
            kind,
            mark: self.entries.len() as u32,
            consequent: None,
            alternative: None,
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

    /// Leave the innermost frame; its facts no longer hold.
    pub(crate) fn pop_scope(&mut self) -> Option<Scope> {
        let scope = self.scopes.pop()?;
        self.truncate(scope.mark);
        Some(scope)
    }

    /// Whether there is one scope per control frame and the innermost
    /// belongs to a frame of kind `innermost`.
    pub(crate) fn matches(&self, frames: usize, innermost: Option<FrameKind>) -> bool {
        self.scopes.len() == frames && self.scopes.last().map(|scope| scope.kind) == innermost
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
        let mut index = self.heads.get(&value).copied().unwrap_or(u32::MAX);
        while index != u32::MAX {
            let entry = &self.entries[index as usize];
            if is_subtype(entry.ty) {
                return Known::Always;
            }
            non_null |= !entry.ty.is_nullable();
            index = entry.previous;
        }
        if non_null {
            if is_subtype(operand.as_non_null()) {
                return Known::Always;
            }
            let mut index = self.heads.get(&value).copied().unwrap_or(u32::MAX);
            while index != u32::MAX {
                let entry = &self.entries[index as usize];
                if is_subtype(entry.ty.as_non_null()) {
                    return Known::Always;
                }
                index = entry.previous;
            }
            return Known::Unknown;
        }
        if is_subtype(operand.as_non_null()) {
            return Known::UnlessNull;
        }
        let mut index = self.heads.get(&value).copied().unwrap_or(u32::MAX);
        while index != u32::MAX {
            let entry = &self.entries[index as usize];
            if is_subtype(entry.ty.as_non_null()) {
                return Known::UnlessNull;
            }
            index = entry.previous;
        }
        Known::Unknown
    }

    /// Whether `value`, whose validated type is `operand`, is known not to be
    /// null.
    pub(crate) fn non_null(&self, value: Value, operand: Option<RefType>) -> bool {
        if operand.is_some_and(|ty| !ty.is_nullable()) {
            return true;
        }
        let mut index = self.heads.get(&value).copied().unwrap_or(u32::MAX);
        while index != u32::MAX {
            let entry = &self.entries[index as usize];
            if !entry.ty.is_nullable() {
                return true;
            }
            index = entry.previous;
        }
        false
    }
}
