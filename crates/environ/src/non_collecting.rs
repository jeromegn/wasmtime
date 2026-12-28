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

/// Infer defined functions that can omit their entry epoch check, indexed by
/// module-wide function index.
///
/// The entry check bounds the work between two checks when no loop is
/// involved: without it, a tree of calls without loops ("zip bomb") could run
/// for exponential time. A function's entry check can be omitted when
///
/// * only Wasm calls it (`root`: the host cannot enter it, as it can an
///   export or the start function), so every entry from the host still
///   checks, and
/// * one call of it executes at most `MAX_WORK` operators before it returns
///   or enters a function that checks: its body has no loop, no indirect
///   call and no stack switch, and its own operators plus the bound of each
///   direct callee that does not check (`unchecked` for non-collecting
///   functions, which omit their check too, or another function proven here)
///   stay within `MAX_WORK`. A callee that keeps its check adds nothing:
///   entering it checks. A call to an import fails: it may reach another
///   module's unchecked function. Recursion fails at the call that closes
///   the cycle, so every cycle keeps at least one check.
///
/// Every path between two checks then runs at most `MAX_WORK` operators per
/// frame, as for a non-collecting function: a function that checks bounds
/// its own operators between checks, and each of its calls, direct or
/// indirect, adds at most `MAX_WORK`. Bulk operations and anything else that
/// checks after its own work are allowed; the function still defines the
/// epoch state those checks use.
pub fn bounded_entry_functions(wasm: &[u8], root: &[bool], unchecked: &[Option<u16>]) -> Result<Vec<bool>> {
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
    ensure!(root.len() == total && unchecked.len() == total, "bounded-entry function count mismatch");
    const UNKNOWN: u16 = 0;
    const ACTIVE: u16 = 1;
    // Keeps its entry check: entering it checks.
    const CHECKED: u16 = 2;
    // `BOUNDED + work`: does not check on entry and runs at most `work`.
    const BOUNDED: u16 = 3;
    let mut state: Vec<u16> = (0..total)
        .map(|index| match unchecked[index] {
            Some(work) => BOUNDED + work.min(MAX_WORK as u16),
            None if index < imports => BOUNDED + MAX_WORK as u16,
            None if root[index] => UNKNOWN,
            None => CHECKED,
        })
        .collect();

    struct Frame<'a> {
        index: usize,
        ops: wasmparser::OperatorsReader<'a>,
        work: usize,
        pending: Option<usize>,
    }
    // The same demand-driven, iterative DFS as `non_collecting_work`.
    let mut stack: Vec<Frame<'_>> = Vec::new();
    for root in imports..total {
        if state[root] != UNKNOWN { continue; }
        state[root] = ACTIVE;
        stack.push(Frame { index: root, ops: bodies[root - imports].get_operators_reader()?, work: 0, pending: None });
        while let Some(frame) = stack.last_mut() {
            let index = frame.index;
            let callee = if let Some(callee) = frame.pending.take() {
                Some(callee)
            } else if frame.ops.eof() {
                state[index] = BOUNDED + frame.work as u16;
                stack.pop();
                continue;
            } else {
                frame.work += 1;
                if frame.work > MAX_WORK {
                    state[index] = CHECKED;
                    stack.pop();
                    continue;
                }
                match frame.ops.read()? {
                    O::Call { function_index } | O::ReturnCall { function_index } => Some(function_index as usize),
                    O::Loop { .. } | O::CallIndirect { .. } | O::ReturnCallIndirect { .. }
                    | O::CallRef { .. } | O::ReturnCallRef { .. }
                    | O::ContNew { .. } | O::ContBind { .. } | O::Suspend { .. } | O::Resume { .. }
                    | O::ResumeThrow { .. } | O::ResumeThrowRef { .. } | O::Switch { .. } => {
                        state[index] = CHECKED;
                        stack.pop();
                        continue;
                    }
                    _ => None,
                }
            };
            if let Some(callee) = callee {
                let Some(&effect) = state.get(callee) else { bail!("bounded-entry call index out of bounds"); };
                if effect == UNKNOWN && stack.len() < MAX_WORK {
                    stack.last_mut().unwrap().pending = Some(callee);
                    state[callee] = ACTIVE;
                    stack.push(Frame { index: callee, ops: bodies[callee - imports].get_operators_reader()?, work: 0, pending: None });
                } else if effect == CHECKED {
                    // Entering the callee checks.
                } else if effect >= BOUNDED {
                    let frame = stack.last_mut().unwrap();
                    frame.work += usize::from(effect - BOUNDED);
                    if frame.work > MAX_WORK { state[index] = CHECKED; stack.pop(); }
                } else {
                    // Closes a recursive cycle, or the explicit stack is full.
                    state[index] = CHECKED;
                    stack.pop();
                }
            }
        }
    }
    Ok((0..total).map(|index| unchecked[index].is_none() && index >= imports && state[index] >= BOUNDED).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `bounded_entry_functions` with every defined function that is not
    /// exported as a root, and no non-collecting functions.
    fn bounded(wat: &str) -> Vec<bool> {
        let wasm = wat::parse_str(wat).unwrap();
        let mut imports = 0;
        let mut exported = Vec::new();
        let mut defined = 0;
        for payload in Parser::new(0).parse_all(&wasm) {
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
        let total = imports + defined;
        let root: Vec<bool> = (0..total).map(|index| index >= imports && !exported.contains(&index)).collect();
        bounded_entry_functions(&wasm, &root, &vec![None; total]).unwrap()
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
        // $new and $hit are bounded; $slow has a loop; the export checks.
        assert_eq!(facts, [true, false, true, false]);
    }

    #[test]
    fn imports_indirect_calls_and_recursion_keep_checks() {
        let facts = bounded(r#"(module
            (import "" "host" (func $host))
            (type $v (func))
            (table 1 funcref)
            (func $calls_host call $host)
            (func $indirect i32.const 0 call_indirect (type $v))
            (func $even (param i32) local.get 0 if local.get 0 i32.const 1 i32.sub call $odd end)
            (func $odd (param i32) local.get 0 if local.get 0 i32.const 1 i32.sub call $even end)
            (func (export "run") call $calls_host call $indirect i32.const 9 call $even))"#);
        assert_eq!(facts[..3], [false, false, false]);
        // Exactly one function of the cycle keeps its check.
        assert!(facts[3] ^ facts[4], "{facts:?}");
        assert!(!facts[5]);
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
            if facts[level] { assert!(work[level] <= MAX_WORK, "{facts:?}"); }
        }
        assert!(facts.iter().any(|bounded| !bounded), "{facts:?}");
        assert!(facts[6]);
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
