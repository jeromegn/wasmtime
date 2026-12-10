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
    // All MVP arithmetic, loads/stores and structured forward branches are
    // non-collecting. Explicitly exclude every MVP call/grow/backedge below.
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
        (@$other:ident) => { false };
    }
    match op {
        O::Loop { .. } | O::Call { .. } | O::CallIndirect { .. } | O::MemoryGrow { .. } => false,
        O::RefNull { .. } | O::RefIsNull | O::RefEq | O::RefAsNonNull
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
    Ok(state.into_iter().map(|effect| effect >= SAFE).collect())
}
