//! Conservative, bounded non-collecting call graphs for Offscript.
//!
//! Import annotations are *requirements*, checked against the actual linked
//! function before instantiation. They are not trusted assertions about host
//! functions. Definitions are inferred from their operators. Only finite,
//! acyclic graphs qualify, so their entry epoch checks can be omitted without
//! making loops or recursive cycles uninterruptible. Fuel/debug instrumentation
//! and collectors with reentrant drop barriers must disable this optimization.
use crate::prelude::*;
use wasmparser::{Operator as O, Parser, Payload, TypeRef};

const MAX_WORK: usize = 1024;

/// `VMFuncRef::facts`: a proven non-collecting function.
pub const FUNCTION_NON_COLLECTING: u32 = 1;
/// `VMFuncRef::facts`: a function no indirect call may enter (`DIRECT_EXPORTS`).
pub const FUNCTION_DIRECT_ONLY: u32 = 2;

/// Custom section: packed little-endian u32 function-import indices.
pub const NON_COLLECTING_IMPORTS: &str = "offscript.non-collecting-imports.v1";

/// A custom section with a bitmap of function imports, the first in the lowest
/// bit, that must all be functions of one instance. Their calls then load its
/// context from one place, and instantiation fails if it is not so.
pub const ONE_INSTANCE_IMPORTS: &str = "offscript.one-instance-imports.v1";

fn simple(op: &O<'_>) -> bool {
    // All MVP arithmetic, SIMD / relaxed-SIMD vector operations, loads/stores,
    // and structured forward branches are non-collecting. Explicitly exclude
    // every MVP call/grow/backedge below.
    macro_rules! classify {
        ($( @$proposal:ident $op:ident $({ $($arg:ident: $argty:ty),* })? => $visit:ident ($($ann:tt)*))*) => {
            match op {
                $( O::$op $( { $($arg: _),* } )? => classify!(@$proposal), )*
                _ => false,
            }
        };
        (@mvp) => { true };
        (@sign_extension) => { true };
        (@saturating_float_to_int) => { true };
        (@simd) => { true };
        (@relaxed_simd) => { true };
        (@$other:ident) => { false };
    }
    match op {
        O::Loop { .. } | O::Call { .. } | O::CallIndirect { .. } | O::MemoryGrow { .. } => false,
        O::RefNull { .. } | O::RefIsNull | O::RefEq | O::RefAsNonNull
        | O::RefFunc { .. } | O::TableGet { .. } | O::TableSize { .. } | O::TableSet { .. }
        | O::AnyConvertExtern | O::ExternConvertAny
        | O::RefTestNonNull { .. } | O::RefTestNullable { .. }
        | O::RefCastNonNull { .. } | O::RefCastNullable { .. }
        | O::BrOnNull { .. } | O::BrOnNonNull { .. }
        | O::BrOnCast { .. } | O::BrOnCastFail { .. }
        | O::RefI31 | O::I31GetS | O::I31GetU
        | O::StructGet { .. } | O::StructGetS { .. } | O::StructGetU { .. } | O::StructSet { .. }
        | O::ArrayGet { .. } | O::ArrayGetS { .. } | O::ArrayGetU { .. } | O::ArraySet { .. } | O::ArrayLen
        | O::TypedSelect { .. } => true,
        _ => wasmparser::for_each_operator!(classify),
    }
}

/// Infer non-collecting functions, indexed by module-wide function index.
///
/// The caller must still validate the entire binary before executing generated
/// code: this analysis is not a Wasm validator. Unknown operators and unknown imports fail
/// closed. Recursion is deliberately excluded, even allocation-free recursion.
pub fn non_collecting_functions(wasm: &[u8]) -> Result<Vec<bool>> {
    Ok(non_collecting_work(wasm)?.into_iter().map(|work| work.is_some()).collect())
}

/// [`non_collecting_functions`] with each proven function's bound: the most
/// operators one call can execute, its callees' included.
pub fn non_collecting_work(wasm: &[u8]) -> Result<Vec<Option<u16>>> {
    let mut imports = 0;
    let mut bodies = Vec::new();
    let mut requested = Vec::new();
    let mut malformed = false;
    for payload in Parser::new(0).parse_all(wasm) {
        match payload? {
            Payload::ImportSection(reader) => {
                for import in reader.into_imports() {
                    if matches!(import?.ty, TypeRef::Func(_) | TypeRef::FuncExact(_)) { imports += 1; }
                }
            }
            Payload::CustomSection(section) if section.name() == NON_COLLECTING_IMPORTS => {
                if section.data().len() % 4 != 0 { malformed = true; }
                for bytes in section.data().chunks_exact(4) {
                    requested.push(u32::from_le_bytes(bytes.try_into().unwrap()) as usize);
                }
            }
            Payload::CodeSectionEntry(body) => bodies.push(body),
            _ => {}
        }
    }
    // UNKNOWN, ACTIVE and UNSAFE are separate from proven upper bounds. An
    // imported requirement promises at most MAX_WORK, checked at linking.
    const UNKNOWN: u16 = 0;
    const ACTIVE: u16 = 1;
    const UNSAFE: u16 = 2;
    const SAFE: u16 = 3;
    let mut state = vec![UNKNOWN; imports + bodies.len()];
    state[..imports].fill(UNSAFE);
    if requested.iter().any(|&index| index >= imports) { malformed = true; }
    if !malformed { for index in requested { state[index] = SAFE + MAX_WORK as u16; } }

    struct Frame<'a> {
        index: usize,
        ops: wasmparser::OperatorsReader<'a>,
        work: usize,
        pending: Option<usize>,
    }
    let mut stack: Vec<Frame<'_>> = Vec::new();
    // Demand-driven, iterative DFS. A JavaScript body's budget helper cannot
    // be proved safe, so stop at that first call instead of decoding the rest
    // of every body. Each prefix is decoded once; there are no per-edge maps
    // or vectors. Bound the explicit stack as well as the proven work.
    for root in imports..state.len() {
        if state[root] != UNKNOWN { continue; }
        state[root] = ACTIVE;
        stack.push(Frame { index: root, ops: bodies[root - imports].get_operators_reader()?, work: 0, pending: None });
        while let Some(frame) = stack.last_mut() {
            let index = frame.index;
            let callee = if let Some(callee) = frame.pending.take() {
                Some(callee)
            } else if frame.ops.eof() {
                state[index] = SAFE + frame.work as u16;
                stack.pop();
                continue;
            } else {
                frame.work += 1;
                if frame.work > MAX_WORK {
                    state[index] = UNSAFE;
                    stack.pop();
                    continue;
                }
                match frame.ops.read()? {
                    O::Call { function_index } | O::ReturnCall { function_index } => Some(function_index as usize),
                    op if simple(&op) => None,
                    _ => { state[index] = UNSAFE; stack.pop(); continue; }
                }
            };
            if let Some(callee) = callee {
                let Some(&effect) = state.get(callee) else { bail!("non-collecting call index out of bounds"); };
                if effect == UNKNOWN && stack.len() < MAX_WORK {
                    stack.last_mut().unwrap().pending = Some(callee);
                    state[callee] = ACTIVE;
                    stack.push(Frame { index: callee, ops: bodies[callee - imports].get_operators_reader()?, work: 0, pending: None });
                } else if effect >= SAFE {
                    let frame = stack.last_mut().unwrap();
                    frame.work += usize::from(effect - SAFE);
                    if frame.work > MAX_WORK { state[index] = UNSAFE; stack.pop(); }
                } else {
                    // Includes recursive cycles and a bounded-stack refusal.
                    state[index] = UNSAFE;
                    stack.pop();
                }
            }
        }
    }
    Ok(state.into_iter().map(|effect| effect.checked_sub(SAFE)).collect())
}

/// Who can enter a function, for [`bounded_entry_functions`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EntryRole {
    /// An import. Another module or the host defines it.
    Import,
    /// Always checks on entry, such as the start function.
    Checked,
    /// Possibly referenced: the host, another module and any indirect call can
    /// enter it.
    Escaping,
    /// Exported and never referenced: only the host and direct calls of this
    /// and other modules enter it.
    Exported,
    /// Only direct calls of this module enter it.
    Internal,
}

/// The calls to targets a module does not know that a function can reach
/// before a check, for [`bounded_entry_functions`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Reach {
    None,
    /// Indirect calls, which enter a referenced function.
    Indirect,
    /// Calls of imports as well. A host function can enter an exported one.
    Import,
}

/// The most operators a call of an unchecked escaping function executes.
const MAX_ESCAPING_WORK: usize = 2 * MAX_WORK;
/// The same bound for an exported one.
const MAX_EXPORTED_WORK: usize = 4 * MAX_WORK;
/// The same bound for an unchecked function only its own module calls.
const MAX_INTERNAL_WORK: usize = 16 * MAX_WORK;

/// An empty custom section. The module promises that nothing but the host and
/// direct calls of other modules enters an exported function that it does not
/// reference itself. Instantiation fails if another module can reference one
/// that depends on this, and the host panics when it makes a reference.
pub const DIRECT_EXPORTS: &str = "offscript.direct-exports.v1";

/// The functions `wasm` makes references to, indexed by module-wide function
/// index. Exporting a function or declaring it in an element segment does not
/// count.
pub fn referenced_functions(wasm: &[u8], functions: usize) -> Result<Vec<bool>> {
    struct References(Vec<bool>);
    impl References {
        fn add(&mut self, index: u32) -> Result<()> {
            let Some(referenced) = self.0.get_mut(index as usize) else {
                bail!("referenced function index out of bounds");
            };
            *referenced = true;
            Ok(())
        }
        fn code(&mut self, mut ops: wasmparser::OperatorsReader<'_>) -> Result<()> {
            while !ops.eof() {
                if let O::RefFunc { function_index } = ops.read()? { self.add(function_index)?; }
            }
            Ok(())
        }
    }
    let mut found = References(vec![false; functions]);
    for payload in Parser::new(0).parse_all(wasm) {
        match payload? {
            Payload::TableSection(reader) => {
                for table in reader {
                    if let wasmparser::TableInit::Expr(init) = table?.init {
                        found.code(init.get_operators_reader())?;
                    }
                }
            }
            Payload::GlobalSection(reader) => {
                for global in reader { found.code(global?.init_expr.get_operators_reader())?; }
            }
            Payload::ElementSection(reader) => {
                for element in reader {
                    let element = element?;
                    if matches!(element.kind, wasmparser::ElementKind::Declared) { continue; }
                    match element.items {
                        wasmparser::ElementItems::Functions(functions) => {
                            for index in functions { found.add(index?)?; }
                        }
                        wasmparser::ElementItems::Expressions(_, items) => {
                            for item in items { found.code(item?.get_operators_reader())?; }
                        }
                    }
                }
            }
            Payload::CodeSectionEntry(body) => found.code(body.get_operators_reader()?)?,
            _ => {}
        }
    }
    Ok(found.0)
}

/// What [`bounded_entry_functions`] found for a function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Entry {
    /// Checks the epoch, or does not need to for another reason.
    Checked,
    /// Runs boundedly without a check.
    Unchecked,
    /// The same as long as no indirect call enters it.
    DirectOnly,
}

/// Infer defined functions that can omit their entry epoch check, indexed by
/// module-wide function index.
///
/// A branch back to a loop checks, so between two checks a function follows a
/// path without such branches. The entry check bounds the work of calls:
/// without it, recursion or a tree of calls ("zip bomb") could run for
/// unbounded or exponential time between two checks. A function without stack
/// switches can omit its check when
///
/// * the operators on its longest path, plus the bound of each callee on it,
///   stay within a limit. A direct callee that keeps its check adds nothing:
///   entering it checks. One that omits it adds its own bound. A call whose
///   target this module does not know adds the bound of an unchecked function
///   it can enter. Recursion fails at the call that closes the cycle, and
/// * a cycle of calls that this module cannot see has a check elsewhere.
///
/// Such a cycle leaves the module by an unknown call. Function imports belong
/// to instances made earlier, so a cycle of direct calls and imports alone
/// needs a host function that calls back. Any other cycle has an indirect
/// call, which enters a referenced function. It is therefore enough that
///
/// * a referenced (`Escaping`) function checks if it can reach any unknown call
///   without entering a function that checks, and
/// * an exported function checks if it can reach the call of an import like
///   that, because the import can be a host function that calls it.
///
/// This holds between modules compiled with the same rules. An export counts
/// as referenced unless its module promises otherwise (`DIRECT_EXPORTS`).
///
/// Every path between two checks then runs a bounded number of operators per
/// frame: a function that checks bounds its own operators between checks, and
/// each of its calls adds at most `MAX_INTERNAL_WORK`. A bulk operation on many
/// units checks after its work.
pub fn bounded_entry_functions(wasm: &[u8], roles: &[EntryRole], unchecked: &[Option<u16>]) -> Result<Vec<Entry>> {
    let mut imports = 0;
    let mut bodies = Vec::new();
    for payload in Parser::new(0).parse_all(wasm) {
        match payload? {
            Payload::ImportSection(reader) => {
                for import in reader.into_imports() {
                    if matches!(import?.ty, TypeRef::Func(_) | TypeRef::FuncExact(_)) { imports += 1; }
                }
            }
            Payload::CodeSectionEntry(body) => bodies.push(body),
            _ => {}
        }
    }
    let total = imports + bodies.len();
    ensure!(roles.len() == total && unchecked.len() == total, "bounded-entry function count mismatch");
    #[derive(Clone, Copy)]
    enum State {
        Unknown,
        Active,
        /// Keeps its entry check: entering it checks.
        Checked,
        /// Does not check on entry, runs at most `work` operators, and can
        /// reach these unknown calls before a check.
        Bounded { work: usize, reaches: Reach },
    }
    let mut state: Vec<State> = (0..total)
        .map(|index| match (unchecked[index], roles[index]) {
            (Some(work), _) => State::Bounded { work: usize::from(work), reaches: Reach::None },
            (None, EntryRole::Import) => State::Bounded { work: MAX_EXPORTED_WORK, reaches: Reach::Import },
            (None, EntryRole::Checked) => State::Checked,
            (None, EntryRole::Escaping | EntryRole::Exported | EntryRole::Internal) => State::Unknown,
        })
        .collect();

    struct Frame<'a> {
        index: usize,
        ops: wasmparser::OperatorsReader<'a>,
        path: LongestPath,
        reaches: Reach,
        pending: Option<usize>,
    }
    impl<'a> Frame<'a> {
        fn new(index: usize, body: &wasmparser::FunctionBody<'a>) -> Result<Self> {
            Ok(Frame { index, ops: body.get_operators_reader()?, path: LongestPath::new(), reaches: Reach::None, pending: None })
        }

        /// Add work, and whether the function still qualifies.
        fn add(&mut self, work: usize, reaches: Reach, role: EntryRole) -> bool {
            self.path.add(work);
            self.reaches = self.reaches.max(reaches);
            match role {
                EntryRole::Internal => self.path.longest <= MAX_INTERNAL_WORK,
                EntryRole::Exported => self.reaches < Reach::Import && self.path.longest <= MAX_EXPORTED_WORK,
                _ => self.reaches == Reach::None && self.path.longest <= MAX_ESCAPING_WORK,
            }
        }
    }
    // The same demand-driven, iterative DFS as `non_collecting_work`.
    let mut stack: Vec<Frame<'_>> = Vec::new();
    for root in imports..total {
        if !matches!(state[root], State::Unknown) { continue; }
        state[root] = State::Active;
        stack.push(Frame::new(root, &bodies[root - imports])?);
        while let Some(frame) = stack.last_mut() {
            let index = frame.index;
            let role = roles[index];
            let mut qualifies = true;
            let mut callee = frame.pending.take();
            if callee.is_none() {
                if frame.ops.eof() {
                    state[index] = State::Bounded { work: frame.path.longest, reaches: frame.reaches };
                    stack.pop();
                    continue;
                }
                qualifies = frame.add(1, Reach::None, role);
                let op = frame.ops.read()?;
                match op {
                    O::Call { function_index } | O::ReturnCall { function_index } => callee = Some(function_index as usize),
                    O::CallIndirect { .. } | O::ReturnCallIndirect { .. }
                    | O::CallRef { .. } | O::ReturnCallRef { .. } => {
                        qualifies = frame.add(MAX_ESCAPING_WORK, Reach::Indirect, role);
                    }
                    O::ContNew { .. } | O::ContBind { .. } | O::Suspend { .. } | O::Resume { .. }
                    | O::ResumeThrow { .. } | O::ResumeThrowRef { .. } | O::Switch { .. } => qualifies = false,
                    _ => {}
                }
                // A tail call ends the path, but its work counts first.
                if let O::ReturnCall { .. } = op {
                    frame.path.tail = true;
                } else {
                    qualifies &= frame.path.step(&op);
                }
            }
            if let Some(callee) = callee.filter(|_| qualifies) {
                let Some(&effect) = state.get(callee) else { bail!("bounded-entry call index out of bounds"); };
                match effect {
                    State::Unknown if stack.len() < MAX_WORK => {
                        stack.last_mut().unwrap().pending = Some(callee);
                        state[callee] = State::Active;
                        stack.push(Frame::new(callee, &bodies[callee - imports])?);
                        continue;
                    }
                    // Entering the callee checks.
                    State::Checked => {}
                    State::Bounded { work, reaches } => {
                        qualifies = stack.last_mut().unwrap().add(work, reaches, role);
                    }
                    // Closes a recursive cycle, or the explicit stack is full.
                    State::Unknown | State::Active => qualifies = false,
                }
                let path = &mut stack.last_mut().unwrap().path;
                if core::mem::take(&mut path.tail) { path.now = None; }
            }
            if !qualifies {
                state[index] = State::Checked;
                stack.pop();
            }
        }
    }
    Ok((0..total)
        .map(|index| match state[index] {
            State::Bounded { reaches, .. } if index >= imports && unchecked[index].is_none() => {
                if roles[index] == EntryRole::Exported && reaches != Reach::None { Entry::DirectOnly } else { Entry::Unchecked }
            }
            _ => Entry::Checked,
        })
        .collect())
}

/// The most work on any path through a function that does not follow a branch
/// back to a loop, which checks.
///
/// The body has not been validated yet, so its nesting can be wrong.
struct LongestPath {
    /// The most work before the current operator, unless it is unreachable.
    now: Option<usize>,
    /// The most so far on any path.
    longest: usize,
    /// The current operator is a tail call.
    tail: bool,
    /// The enclosing blocks, the function body first.
    labels: Vec<Label>,
}

struct Label {
    /// The most work on a path that branches to the end of the block.
    end: Option<usize>,
    /// The work before an `if` that has had no `else` yet.
    condition: Option<usize>,
    /// Branches go back to the start of a loop.
    is_loop: bool,
    /// The labels, counted from the outside, that a `try_table` branches to.
    catches: Vec<usize>,
}

impl LongestPath {
    fn new() -> Self {
        let mut path = LongestPath { now: Some(0), longest: 0, tail: false, labels: Vec::new() };
        path.enter(false);
        path
    }

    fn add(&mut self, work: usize) {
        if let Some(now) = &mut self.now {
            *now += work;
            self.longest = self.longest.max(*now);
        }
    }

    fn enter(&mut self, is_loop: bool) {
        self.labels.push(Label { end: None, condition: None, is_loop, catches: Vec::new() });
    }

    /// A branch out of `depth` blocks. False if there are not as many.
    fn branch(&mut self, depth: u32) -> bool {
        let Some(at) = self.labels.len().checked_sub(depth as usize + 1) else { return false; };
        let label = &mut self.labels[at];
        if !label.is_loop { label.end = label.end.max(self.now); }
        true
    }

    /// Follow `op`. False if the function is invalid or not understood.
    fn step(&mut self, op: &O<'_>) -> bool {
        match op {
            O::Block { .. } => self.enter(false),
            O::Loop { .. } => self.enter(true),
            O::If { .. } => {
                self.enter(false);
                self.labels.last_mut().unwrap().condition = self.now;
            }
            O::Else => {
                let Some(label) = self.labels.last_mut() else { return false; };
                label.end = label.end.max(self.now);
                self.now = label.condition.take();
            }
            O::TryTable { try_table } => {
                let mut catches = Vec::new();
                for catch in &try_table.catches {
                    let (wasmparser::Catch::One { label, .. } | wasmparser::Catch::OneRef { label, .. }
                    | wasmparser::Catch::All { label } | wasmparser::Catch::AllRef { label }) = catch;
                    let Some(at) = self.labels.len().checked_sub(*label as usize + 1) else { return false; };
                    catches.push(at);
                }
                self.enter(false);
                self.labels.last_mut().unwrap().catches = catches;
            }
            O::End => {
                let Some(label) = self.labels.pop() else { return false; };
                // Anything inside can throw.
                for at in label.catches {
                    let target = &mut self.labels[at];
                    if !target.is_loop { target.end = target.end.max(Some(self.longest)); }
                }
                self.now = self.now.max(label.end).max(label.condition);
            }
            O::Br { relative_depth } => {
                if !self.branch(*relative_depth) { return false; }
                self.now = None;
            }
            O::BrIf { relative_depth } | O::BrOnNull { relative_depth } | O::BrOnNonNull { relative_depth }
            | O::BrOnCast { relative_depth, .. } | O::BrOnCastFail { relative_depth, .. }
            | O::BrOnCastDescEq { relative_depth, .. } | O::BrOnCastDescEqFail { relative_depth, .. } => {
                return self.branch(*relative_depth);
            }
            O::BrTable { targets } => {
                for target in targets.targets() {
                    let Ok(target) = target else { return false; };
                    if !self.branch(target) { return false; }
                }
                if !self.branch(targets.default()) { return false; }
                self.now = None;
            }
            O::Return | O::Unreachable | O::Throw { .. } | O::ThrowRef
            | O::ReturnCallIndirect { .. } | O::ReturnCallRef { .. } => self.now = None,
            // Legacy exception handling.
            O::Try { .. } | O::Catch { .. } | O::CatchAll | O::Rethrow { .. } | O::Delegate { .. } => return false,
            _ => {}
        }
        true
    }
}

/// The longest chain of nested unchecked frames above an escaping function.
const MAX_ESCAPING_FRAMES: usize = 8;
/// The same bound for a function only its own module calls.
const MAX_INTERNAL_FRAMES: usize = 24;

/// Infer defined functions that can omit their stack limit check, indexed by
/// module-wide function index. `known` marks imports whose definition is a
/// proven non-collecting function.
///
/// The stack an unchecked function uses comes out of a reserve below the
/// limit, so what counts is how many unchecked frames can be live above the
/// last frame that checked. The code generator bounds each frame (it checks
/// after all in a function with a larger one) and this analysis bounds their
/// number. A tail call replaces the caller's frame. A function can omit its
/// check when
///
/// * the longest chain of nested unchecked frames that starts with it stays
///   within a limit. A direct callee that checks ends a chain. A call whose
///   target this module does not know (an import or an indirect call) adds
///   `MAX_ESCAPING_FRAMES`, because the target can be an unchecked escaping
///   function. Recursion fails at the call that closes the cycle, tail calls
///   included, and
/// * either it does not escape, or its frame, and those of the unchecked
///   functions it calls, are gone when control reaches an unknown target.
///
/// By the second rule a cycle this module cannot see, which leaves by an
/// unknown call and comes back into an escaping function, does not grow the
/// stack between checks: an escaping function either checks or leaves only by
/// tail calls. A host function that calls back into Wasm adds its own frames,
/// so entering Wasm from the host has to check as well.
///
/// At most `MAX_INTERNAL_FRAMES + MAX_ESCAPING_FRAMES` unchecked frames are
/// live at once. Unlike an epoch check, one stack check covers a whole loop.
///
/// Inlining a callee that checks into an unchecked function would lose the
/// check that ends a chain; the inliner makes such a caller check instead.
pub fn bounded_stack_functions(wasm: &[u8], roles: &[EntryRole], known: &[bool]) -> Result<Vec<bool>> {
    let mut imports = 0;
    let mut bodies = Vec::new();
    for payload in Parser::new(0).parse_all(wasm) {
        match payload? {
            Payload::ImportSection(reader) => {
                for import in reader.into_imports() {
                    if matches!(import?.ty, TypeRef::Func(_) | TypeRef::FuncExact(_)) { imports += 1; }
                }
            }
            Payload::CodeSectionEntry(body) => bodies.push(body),
            _ => {}
        }
    }
    let total = imports + bodies.len();
    ensure!(roles.len() == total && known.len() >= imports, "bounded-stack function count mismatch");

    /// What a call of an unchecked function can do before the next check.
    #[derive(Clone, Copy)]
    struct Chain {
        /// The most unchecked frames live at once, its own included.
        frames: usize,
        /// Reaches an unknown target while one of these frames is live.
        leaves: bool,
        /// Reaches an unknown target by tail calls only.
        tail_leaves: bool,
    }
    /// An unchecked escaping function, which leaves by tail calls only.
    const UNKNOWN_TARGET: Chain = Chain { frames: MAX_ESCAPING_FRAMES, leaves: false, tail_leaves: true };
    #[derive(Clone, Copy)]
    enum State {
        Unknown,
        Active,
        Checked,
        Unchecked(Chain),
    }
    let mut state: Vec<State> = (0..total)
        .map(|index| match roles[index] {
            // A proven function calls nothing unknown.
            EntryRole::Import => State::Unchecked(Chain { tail_leaves: !known[index], ..UNKNOWN_TARGET }),
            EntryRole::Checked => State::Checked,
            EntryRole::Escaping | EntryRole::Exported | EntryRole::Internal => State::Unknown,
        })
        .collect();
    struct Frame<'a> {
        index: usize,
        ops: wasmparser::OperatorsReader<'a>,
        chain: Chain,
        /// The callee being analyzed, and whether the call is a tail call.
        pending: Option<(usize, bool)>,
    }
    impl Frame<'_> {
        /// Add a call, and whether the function still qualifies.
        fn call(&mut self, callee: Chain, tail: bool, role: EntryRole) -> bool {
            let chain = &mut self.chain;
            chain.frames = chain.frames.max(callee.frames + usize::from(!tail));
            if tail {
                chain.leaves |= callee.leaves;
                chain.tail_leaves |= callee.tail_leaves;
            } else {
                chain.leaves |= callee.leaves | callee.tail_leaves;
            }
            match role {
                EntryRole::Internal => chain.frames <= MAX_INTERNAL_FRAMES,
                _ => !chain.leaves && chain.frames <= MAX_ESCAPING_FRAMES,
            }
        }
    }
    // The same demand-driven, iterative DFS as `non_collecting_work`. A
    // compiled JavaScript body escapes and calls imports, so most stop at
    // their first call.
    let start = Chain { frames: 1, leaves: false, tail_leaves: false };
    let mut stack: Vec<Frame<'_>> = Vec::new();
    for root in imports..total {
        if !matches!(state[root], State::Unknown) { continue; }
        state[root] = State::Active;
        stack.push(Frame { index: root, ops: bodies[root - imports].get_operators_reader()?, chain: start, pending: None });
        while let Some(frame) = stack.last_mut() {
            let index = frame.index;
            let role = roles[index];
            let mut qualifies = true;
            let mut callee = frame.pending.take();
            if callee.is_none() {
                if frame.ops.eof() {
                    state[index] = State::Unchecked(frame.chain);
                    stack.pop();
                    continue;
                }
                match frame.ops.read()? {
                    O::Call { function_index } => callee = Some((function_index as usize, false)),
                    O::ReturnCall { function_index } => callee = Some((function_index as usize, true)),
                    O::CallIndirect { .. } | O::CallRef { .. } => qualifies = frame.call(UNKNOWN_TARGET, false, role),
                    O::ReturnCallIndirect { .. } | O::ReturnCallRef { .. } => {
                        qualifies = frame.call(UNKNOWN_TARGET, true, role);
                    }
                    O::ContNew { .. } | O::ContBind { .. } | O::Suspend { .. } | O::Resume { .. }
                    | O::ResumeThrow { .. } | O::ResumeThrowRef { .. } | O::Switch { .. } => qualifies = false,
                    _ => {}
                }
            }
            if let Some((callee, tail)) = callee.filter(|_| qualifies) {
                let Some(&effect) = state.get(callee) else { bail!("bounded-stack call index out of bounds"); };
                match effect {
                    State::Unknown if stack.len() < MAX_WORK => {
                        stack.last_mut().unwrap().pending = Some((callee, tail));
                        state[callee] = State::Active;
                        stack.push(Frame { index: callee, ops: bodies[callee - imports].get_operators_reader()?, chain: start, pending: None });
                        continue;
                    }
                    State::Checked => {}
                    State::Unchecked(chain) => qualifies = stack.last_mut().unwrap().call(chain, tail, role),
                    // Closes a recursive cycle, or the explicit stack is full.
                    State::Unknown | State::Active => qualifies = false,
                }
            }
            if !qualifies {
                state[index] = State::Checked;
                stack.pop();
            }
        }
    }
    Ok((0..total).map(|index| index >= imports && matches!(state[index], State::Unchecked(_))).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// As with `Config::offscript_light_entries`.
    fn roles(wasm: &[u8]) -> Vec<EntryRole> {
        let mut imports = 0;
        let mut exported = Vec::new();
        let mut defined = 0;
        for payload in Parser::new(0).parse_all(wasm) {
            match payload.unwrap() {
                Payload::ImportSection(reader) => {
                    for import in reader.into_imports() {
                        if matches!(import.unwrap().ty, TypeRef::Func(_)) { imports += 1; }
                    }
                }
                Payload::ExportSection(reader) => {
                    for export in reader { exported.push(export.unwrap().index as usize); }
                }
                Payload::CodeSectionEntry(_) => defined += 1,
                _ => {}
            }
        }
        let referenced = referenced_functions(wasm, imports + defined).unwrap();
        (0..imports + defined)
            .map(|index| match index {
                index if index < imports => EntryRole::Import,
                index if referenced[index] => EntryRole::Escaping,
                index if exported.contains(&index) => EntryRole::Exported,
                _ => EntryRole::Internal,
            })
            .collect()
    }

    /// `bounded_entry_functions` without non-collecting functions.
    fn bounded(wat: &str) -> Vec<bool> {
        entries(wat).into_iter().map(|entry| entry != Entry::Checked).collect()
    }

    fn entries(wat: &str) -> Vec<Entry> {
        let wasm = wat::parse_str(wat).unwrap();
        let roles = roles(&wasm);
        bounded_entry_functions(&wasm, &roles, &vec![None; roles.len()]).unwrap()
    }

    #[test]
    fn straight_line_internal_helpers_are_bounded() {
        let facts = bounded(r#"(module
            (type $cell (struct (field i32)))
            (func $new (param i32) (result (ref $cell)) local.get 0 struct.new $cell)
            (func $slow (param i32) (result i32)
                (local $i i32)
                (loop $l (br_if $l (local.tee $i (i32.add (local.get $i) (i32.const 1)))))
                local.get 0)
            (func $hit (param i32) (result i32)
                local.get 0
                if (result i32) local.get 0 call $new struct.get $cell 0
                else local.get 0 call $slow call $slow end)
            (func (export "run") (result i32) i32.const 1 call $hit))"#);
        // The loop in $slow checks each time it repeats.
        assert_eq!(facts, [true; 4]);
    }

    #[test]
    fn unknown_calls_and_recursion_keep_a_check_in_every_cycle() {
        let facts = bounded(r#"(module
            (import "" "host" (func $host))
            (type $v (func))
            (table 1 funcref)
            (func $calls_host call $host)
            (func $indirect i32.const 0 call_indirect (type $v))
            (func $even (param i32) local.get 0 if local.get 0 i32.const 1 i32.sub call $odd end)
            (func $odd (param i32) local.get 0 if local.get 0 i32.const 1 i32.sub call $even end)
            (func (export "run") call $calls_host call $indirect i32.const 9 call $even)
            (func (export "even") i32.const 9 call $even)
            (func (export "host") call $host)
            (func $referenced i32.const 0 call_indirect (type $v))
            (elem (i32.const 0) func $referenced))"#);
        // An import can enter an exported function of this module, and an
        // indirect call a referenced one, so only internal functions omit
        // their check whatever they call.
        assert_eq!(facts[..3], [false, true, true]);
        // Exactly one function of the cycle keeps its check.
        assert!(facts[3] ^ facts[4], "{facts:?}");
        // "run" reaches unknown calls through unchecked helpers.
        assert!(!facts[5]);
        // "even" either enters a checked function or a bounded one.
        assert!(facts[6]);
        assert_eq!(facts[7..], [false, false]);
    }

    #[test]
    fn only_references_make_a_function_an_indirect_target() {
        let facts = entries(r#"(module
            (type $v (func))
            (table 1 funcref)
            (global funcref (ref.func $global))
            (func $exported (export "exported") i32.const 0 call_indirect (type $v))
            (func $declared (export "declared") i32.const 0 call_indirect (type $v))
            (func $body (export "body") i32.const 0 call_indirect (type $v))
            (func $segment (export "segment") i32.const 0 call_indirect (type $v))
            (func $expression (export "expression") i32.const 0 call_indirect (type $v))
            (func $global (export "global") i32.const 0 call_indirect (type $v))
            (func $passive (export "passive") i32.const 0 call_indirect (type $v))
            (func $leaf (export "leaf"))
            (func (export "take") ref.func $body ref.func $leaf drop drop)
            (elem declare func $declared $body)
            (elem (i32.const 0) func $segment)
            (elem funcref (ref.func $expression))
            (elem func $passive))"#);
        // Each of these makes an indirect call, which can enter every one that
        // is referenced, so those check. Exporting is no reference.
        use Entry::*;
        assert_eq!(
            facts,
            [DirectOnly, DirectOnly, Checked, Checked, Checked, Checked, Checked, Unchecked, Unchecked]
        );
    }

    /// The longest path of the last function of a module.
    fn longest(body: &str) -> Option<usize> {
        let wasm = wat::parse_str(format!("(module (tag $t) (func (param i32) {body}))")).unwrap();
        let mut path = LongestPath::new();
        for payload in Parser::new(0).parse_all(&wasm) {
            if let Payload::CodeSectionEntry(body) = payload.unwrap() {
                let mut ops = body.get_operators_reader().unwrap();
                while !ops.eof() {
                    path.add(1);
                    if !path.step(&ops.read().unwrap()) { return None; }
                }
                assert!(path.labels.is_empty());
            }
        }
        Some(path.longest)
    }

    #[test]
    fn work_is_that_of_the_longest_path() {
        // The function's `end` is an operator of its own.
        assert_eq!(longest("nop nop"), Some(3));
        // A path through the first arm ends the `if` at `else`.
        assert_eq!(longest("local.get 0 if nop nop nop else nop end"), Some(7));
        assert_eq!(longest("local.get 0 if nop else nop nop nop end"), Some(7));
        assert_eq!(longest("local.get 0 if nop nop nop end nop"), Some(8));
        assert_eq!(longest("local.get 0 if return end nop nop nop"), Some(6));
        assert_eq!(longest("local.get 0 if nop nop nop nop nop nop return end nop"), Some(9));
        // Code after an unconditional branch does not run.
        assert_eq!(longest("block br 0 nop nop nop end nop"), Some(4));
        assert_eq!(longest("block block local.get 0 br_table 0 1 end nop nop nop end nop"), Some(10));
        assert_eq!(longest("block block local.get 0 br_table 1 1 end nop nop nop end nop"), Some(6));
        // A path ends where it goes back to a loop, whose branch checks.
        assert_eq!(longest("loop local.get 0 br_if 0 nop end nop"), Some(7));
        assert_eq!(longest("loop nop nop nop br 0 end nop"), Some(5));
        assert_eq!(longest("block loop nop local.get 0 br_if 1 nop nop nop br 0 end end nop"), Some(9));
        // Everything in a `try_table` can throw.
        assert_eq!(
            longest("block try_table (catch $t 0) nop nop nop return end return end nop nop nop nop"),
            Some(11)
        );
        assert_eq!(longest("throw $t nop nop nop nop"), Some(1));
        assert_eq!(longest("unreachable if nop else nop end nop nop"), Some(1));
    }

    #[test]
    fn call_trees_check_before_exceeding_the_work_bound() {
        // Each level calls the next 10 times: 10^6 leaf calls in all.
        let mut wat = String::from("(module\n");
        for level in 0..6 {
            wat.push_str(&format!("(func $f{level}"));
            for _ in 0..10 { wat.push_str(&format!(" call $f{}", level + 1)); }
            wat.push_str(")\n");
        }
        wat.push_str("(func $f6 nop)\n(func (export \"run\") call $f0))");
        let facts = bounded(&wat);
        // Recompute the bound each unchecked function adds and check that no
        // path between checks exceeds MAX_WORK.
        let mut work = [0usize; 7];
        work[6] = 2;
        for level in (0..6).rev() {
            let callee = if facts[level + 1] { work[level + 1] } else { 0 };
            // Ten calls and `end`.
            work[level] = 11 + 10 * callee;
            if facts[level] { assert!(work[level] <= MAX_INTERNAL_WORK, "{facts:?}"); }
        }
        assert!(facts.iter().any(|bounded| !bounded), "{facts:?}");
        assert!(facts[6]);
    }

    /// `bounded_stack_functions` with the roles of `bounded`.
    fn unchecked_stack(wat: &str) -> Vec<bool> {
        let wasm = wat::parse_str(wat).unwrap();
        let roles = roles(&wasm);
        bounded_stack_functions(&wasm, &roles, &vec![false; roles.len()]).unwrap()
    }

    #[test]
    fn stack_checks_stay_in_every_growing_cycle() {
        let facts = unchecked_stack(r#"(module
            (import "" "host" (func $host))
            (type $v (func))
            (table 1 funcref)
            (func $calls_host call $host)
            (func $even (param i32) local.get 0 if local.get 0 i32.const 1 i32.sub call $odd end)
            (func $odd (param i32) local.get 0 if local.get 0 i32.const 1 i32.sub call $even end)
            (func $self (param i32) (loop local.get 0 call $even) local.get 0 return_call $self)
            (func (export "run") call $calls_host)
            (func (export "tail") i32.const 0 return_call_indirect (type $v))
            (func $hop i32.const 0 return_call_indirect (type $v))
            (func (export "through") call $hop)
            (func (export "loop") (loop $l call $calls_even br $l))
            (func $calls_even i32.const 2 call $even))"#);
        // Internal helpers may leave the module while their frame is live.
        assert!(facts[1]);
        // One function of the cycle checks.
        assert!(facts[2] ^ facts[3], "{facts:?}");
        // Recursion by tail calls stays checked as well.
        assert!(!facts[4]);
        // An export cannot leave with a frame of its own...
        assert!(!facts[5]);
        // ...but a tail call replaces it.
        assert!(facts[6] && facts[7]);
        // The tail call of a callee leaves this export's frame live.
        assert!(!facts[8]);
        // Loops do not grow the stack.
        assert!(facts[9] && facts[10]);
    }

    #[test]
    fn chains_of_unchecked_frames_are_bounded() {
        let mut wat = String::from("(module\n");
        for at in 0..100 { wat.push_str(&format!("(func $f{at} call $f{})\n", at + 1)); }
        wat.push_str("(func $f100))");
        let facts = unchecked_stack(&wat);
        let longest = facts.split(|unchecked| !unchecked).map(|run| run.len()).max().unwrap();
        assert_eq!(longest, MAX_INTERNAL_FRAMES);
        // An export that calls into such a chain has a lower limit.
        let mut wat = String::from("(module\n");
        for at in 0..10 { wat.push_str(&format!("(func $f{at} (export \"{at}\") call $f{})\n", at + 1)); }
        wat.push_str("(func $f10))");
        let facts = unchecked_stack(&wat);
        let longest = facts.split(|unchecked| !unchecked).map(|run| run.len()).max().unwrap();
        assert_eq!(longest, MAX_ESCAPING_FRAMES);
    }

    #[test]
    fn pure_simd_and_relaxed_simd_functions_are_non_collecting() {
        let wasm = wat::parse_str(r#"(module
            (memory 1)
            (func $simd_helper (param v128 v128) (result i32)
                local.get 0
                local.get 1
                i8x16.add
                local.get 1
                i8x16.swizzle
                i8x16.bitmask)
            (func $relaxed_simd_helper (param v128 v128 v128) (result i32)
                local.get 0
                local.get 1
                local.get 2
                f32x4.relaxed_madd
                local.get 1
                i8x16.relaxed_swizzle
                i8x16.bitmask)
            (func $simd_loop (param i32 v128) (result i32)
                (loop $l
                    (local.set 1 (i8x16.add (local.get 1) (v128.const i8x16 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1)))
                    (br_if $l (local.tee 0 (i32.sub (local.get 0) (i32.const 1)))))
                local.get 1
                i8x16.bitmask)
            (func $caller (param v128 v128) (result i32)
                local.get 0
                local.get 1
                call $simd_helper
                local.get 0
                local.get 1
                local.get 0
                call $relaxed_simd_helper
                i32.add)
            (func (export "run") (param v128 v128) (result i32)
                local.get 0
                local.get 1
                call $caller))"#).unwrap();
        let nc = non_collecting_functions(&wasm).unwrap();
        // $simd_helper, $relaxed_simd_helper, $caller, and export "run" are non-collecting;
        // $simd_loop has a loop and is excluded.
        assert_eq!(nc, [true, true, false, true, true]);
    }

    #[test]
    fn reference_types_table_get_size_and_ref_func_are_non_collecting() {
        let wasm = wat::parse_str(r#"(module
            (table $t 4 funcref)
            (elem declare func $target)
            (func $target (result i32) i32.const 42)
            (func $uses_ref_func (result funcref)
                ref.func $target)
            (func $uses_table_get (param i32) (result funcref)
                local.get 0
                table.get $t)
            (func $uses_table_size (result i32)
                table.size $t)
            (func $uses_table_set (param i32 funcref)
                local.get 0
                local.get 1
                table.set $t)
            (func $uses_convert (param anyref) (result anyref)
                local.get 0
                extern.convert_any
                any.convert_extern)
            (func $uses_table_grow (result i32)
                ref.null func
                i32.const 1
                table.grow $t)
            (func $uses_table_fill
                i32.const 0
                ref.null func
                i32.const 1
                table.fill $t)
            (func $uses_table_copy
                i32.const 0
                i32.const 0
                i32.const 1
                table.copy $t $t)
        )"#).unwrap();
        let nc = non_collecting_functions(&wasm).unwrap();
        // $target, $uses_ref_func, $uses_table_get, $uses_table_size, $uses_table_set, $uses_convert: true
        // $uses_table_grow, $uses_table_fill, $uses_table_copy: false
        assert_eq!(nc, [true, true, true, true, true, true, false, false, false]);
    }
}
