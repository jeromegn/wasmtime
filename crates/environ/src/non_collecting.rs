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

/// Custom section: packed little-endian u32 function-import indices.
pub const NON_COLLECTING_IMPORTS: &str = "offscript.non-collecting-imports.v1";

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
    /// Exported or possibly referenced: the host, another module and any
    /// indirect call can enter it.
    Escaping,
    /// Only direct calls of this module enter it.
    Internal,
}

/// The most operators a call of an unchecked escaping function executes.
const MAX_ESCAPING_WORK: usize = 2 * MAX_WORK;
/// The same bound for an unchecked function only its own module calls.
const MAX_INTERNAL_WORK: usize = 16 * MAX_WORK;

/// Infer defined functions that can omit their entry epoch check, indexed by
/// module-wide function index.
///
/// The entry check bounds the work between two checks when no loop is
/// involved: without it, recursion through indirect calls or a tree of calls
/// without loops ("zip bomb") could run for unbounded or exponential time. A
/// function without loops and stack switches can omit its check when
///
/// * its own operators plus the bound of each callee stay within a limit. A
///   direct callee that keeps its check adds nothing: entering it checks.
///   One that omits it adds its own bound. A call whose target this module
///   does not know (an import or an indirect call) adds `MAX_ESCAPING_WORK`,
///   because the target can be an unchecked escaping function. Recursion
///   fails at the call that closes the cycle, and
/// * either it does not escape, or it cannot reach an unknown call without
///   entering a function that checks.
///
/// The second rule breaks the cycles this module cannot see. Such a cycle
/// leaves the module by an unknown call and comes back into an escaping
/// function; that function either checks or returns without another unknown
/// call. It holds between modules compiled with the same rule, and a host
/// function that calls back into Wasm enters an escaping function as well.
///
/// Every path between two checks then runs a bounded number of operators per
/// frame: a function that checks bounds its own operators between checks, and
/// each of its calls adds at most `MAX_INTERNAL_WORK`. Bulk operations and
/// anything else that checks after its own work are allowed; the function
/// still defines the epoch state those checks use.
pub fn bounded_entry_functions(wasm: &[u8], roles: &[EntryRole], unchecked: &[Option<u16>]) -> Result<Vec<bool>> {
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
        /// reach a call to an unknown target before a check if `leaves`.
        Bounded { work: usize, leaves: bool },
    }
    let mut state: Vec<State> = (0..total)
        .map(|index| match (unchecked[index], roles[index]) {
            (Some(work), _) => State::Bounded { work: usize::from(work), leaves: false },
            (None, EntryRole::Import) => State::Bounded { work: MAX_ESCAPING_WORK, leaves: true },
            (None, EntryRole::Checked) => State::Checked,
            (None, EntryRole::Escaping | EntryRole::Internal) => State::Unknown,
        })
        .collect();

    struct Frame<'a> {
        index: usize,
        ops: wasmparser::OperatorsReader<'a>,
        work: usize,
        leaves: bool,
        pending: Option<usize>,
    }
    impl Frame<'_> {
        /// Add work, and whether the function still qualifies.
        fn add(&mut self, work: usize, leaves: bool, role: EntryRole) -> bool {
            self.work += work;
            self.leaves |= leaves;
            match role {
                EntryRole::Internal => self.work <= MAX_INTERNAL_WORK,
                _ => !self.leaves && self.work <= MAX_ESCAPING_WORK,
            }
        }
    }
    // The same demand-driven, iterative DFS as `non_collecting_work`.
    let mut stack: Vec<Frame<'_>> = Vec::new();
    for root in imports..total {
        if !matches!(state[root], State::Unknown) { continue; }
        state[root] = State::Active;
        stack.push(Frame { index: root, ops: bodies[root - imports].get_operators_reader()?, work: 0, leaves: false, pending: None });
        while let Some(frame) = stack.last_mut() {
            let index = frame.index;
            let role = roles[index];
            let mut qualifies = true;
            let mut callee = frame.pending.take();
            if callee.is_none() {
                if frame.ops.eof() {
                    state[index] = State::Bounded { work: frame.work, leaves: frame.leaves };
                    stack.pop();
                    continue;
                }
                qualifies = frame.add(1, false, role);
                match frame.ops.read()? {
                    O::Call { function_index } | O::ReturnCall { function_index } => callee = Some(function_index as usize),
                    O::CallIndirect { .. } | O::ReturnCallIndirect { .. }
                    | O::CallRef { .. } | O::ReturnCallRef { .. } => {
                        qualifies = frame.add(MAX_ESCAPING_WORK, true, role);
                    }
                    O::Loop { .. }
                    | O::ContNew { .. } | O::ContBind { .. } | O::Suspend { .. } | O::Resume { .. }
                    | O::ResumeThrow { .. } | O::ResumeThrowRef { .. } | O::Switch { .. } => qualifies = false,
                    _ => {}
                }
            }
            if let Some(callee) = callee.filter(|_| qualifies) {
                let Some(&effect) = state.get(callee) else { bail!("bounded-entry call index out of bounds"); };
                match effect {
                    State::Unknown if stack.len() < MAX_WORK => {
                        stack.last_mut().unwrap().pending = Some(callee);
                        state[callee] = State::Active;
                        stack.push(Frame { index: callee, ops: bodies[callee - imports].get_operators_reader()?, work: 0, leaves: false, pending: None });
                        continue;
                    }
                    // Entering the callee checks.
                    State::Checked => {}
                    State::Bounded { work, leaves } => {
                        qualifies = stack.last_mut().unwrap().add(work, leaves, role);
                    }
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
    Ok((0..total).map(|index| unchecked[index].is_none() && index >= imports && matches!(state[index], State::Bounded { .. })).collect())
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
            EntryRole::Escaping | EntryRole::Internal => State::Unknown,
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

    /// Exported and indirectly called functions escape.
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
                Payload::ElementSection(reader) => {
                    for element in reader {
                        if let wasmparser::ElementItems::Functions(functions) = element.unwrap().items {
                            exported.extend(functions.into_iter().map(|index| index.unwrap() as usize));
                        }
                    }
                }
                Payload::CodeSectionEntry(_) => defined += 1,
                _ => {}
            }
        }
        let total = imports + defined;
        (0..total)
            .map(|index| match index {
                index if index < imports => EntryRole::Import,
                index if exported.contains(&index) => EntryRole::Escaping,
                _ => EntryRole::Internal,
            })
            .collect()
    }

    /// `bounded_entry_functions` without non-collecting functions.
    fn bounded(wat: &str) -> Vec<bool> {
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
        // $slow has a loop. The others, exported or not, run boundedly.
        assert_eq!(facts, [true, false, true, true]);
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
        // An import or an indirect call can reach an escaping function of
        // this module, so only internal functions omit their check there.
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
            work[level] = 12 + 10 * callee;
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
