//! Offscript: finished trampolines that one compiler reuses across modules.
//!
//! A program made of many small modules needs the same few trampolines in each
//! of them. Those kept here do not depend on their module: apart from settings
//! that are fixed for a compiler, their input is only what `TrampolineKey`
//! holds, and their code refers to no other function.

use crate::CompiledFunction;
use cranelift_codegen::isa::unwind::UnwindInfo;
use cranelift_codegen::{MachBufferFinalized, ir};
use cranelift_entity::PrimaryMap;
use std::mem::size_of;
use std::sync::{Arc, Mutex};
use wasmtime_environ::BuiltinFunctionIndex;

const MAX_ENTRIES: usize = 128;
/// Everything a cache retains, without allocator overhead.
const MAX_BYTES: usize = 64 << 10;
/// Unusually long signatures must not crowd out the others.
const MAX_ENTRY_BYTES: usize = 4 << 10;

/// The strong and weak counts of an `Arc`.
const ARC_HEADER: usize = 2 * size_of::<usize>();
const EMPTY_BYTES: usize = size_of::<TrampolineCache>() + MAX_ENTRIES * size_of::<Entry>();

type Entry = (TrampolineKey, Arc<[u8]>);

/// All that distinguishes the reusable trampolines of one compiler.
#[derive(PartialEq, Eq)]
pub(crate) enum TrampolineKey {
    /// The lowered signature. The trampoline only moves values of these types,
    /// so Wasm types that are lowered alike, such as references to different
    /// structs, share one. Module-local type indices do not take part.
    WasmToArray(ir::Signature),
    WasmToBuiltin(BuiltinFunctionIndex),
}

/// Trampolines are encoded because a `CompiledFunction` has several KiB of
/// inline buffers for what is typically about a hundred bytes of code.
///
/// A full cache keeps what it has: replacing entries would only add work for
/// an engine that compiles more distinct trampolines than fit.
pub(crate) struct TrampolineCache(Mutex<State>);

struct State {
    entries: Vec<Entry>,
    retained: usize,
}

impl TrampolineCache {
    pub(crate) fn new() -> Self {
        TrampolineCache(Mutex::new(State {
            entries: Vec::with_capacity(MAX_ENTRIES),
            retained: EMPTY_BYTES,
        }))
    }

    pub(crate) fn get(&self, key: &TrampolineKey) -> Option<CompiledFunction> {
        let code = {
            let state = self.0.lock().unwrap();
            let (_, code) = state.entries.iter().find(|(k, _)| k == key)?;
            code.clone()
        };
        decode(&code)
    }

    pub(crate) fn insert(&self, mut key: TrampolineKey, function: &CompiledFunction) {
        // Another name would be resolved in the module that reuses the code.
        if function.buffer.data().len() > MAX_ENTRY_BYTES || !function.is_self_contained() {
            return;
        }
        let Some(code) = encode(function) else {
            return;
        };
        let mut bytes = ARC_HEADER + code.len();
        if let TrampolineKey::WasmToArray(signature) = &mut key {
            signature.params.shrink_to_fit();
            signature.returns.shrink_to_fit();
            bytes += (signature.params.capacity() + signature.returns.capacity())
                * size_of::<ir::AbiParam>();
        }
        let mut state = self.0.lock().unwrap();
        if bytes > MAX_ENTRY_BYTES
            || state.entries.len() == MAX_ENTRIES
            || state.retained + bytes > MAX_BYTES
            // Two threads can compile the same trampoline at once.
            || state.entries.iter().any(|(k, _)| *k == key)
        {
            return;
        }
        state.retained += bytes;
        state.entries.push((key, code));
    }
}

/// What `CompiledFunction` holds for a function without a Wasm body, names or
/// debug information. The buffer includes traps, stack maps, exception tables,
/// the frame layout and references to the function's own block counters.
fn encode(function: &CompiledFunction) -> Option<Arc<[u8]>> {
    let parts = (&function.buffer, function.alignment, function.unwind_info());
    Some(postcard::to_allocvec(&parts).ok()?.into())
}

fn decode(code: &[u8]) -> Option<CompiledFunction> {
    let (buffer, alignment, unwind) =
        postcard::from_bytes::<(MachBufferFinalized, u32, Option<UnwindInfo>)>(code).ok()?;
    let mut function = CompiledFunction::new(buffer, PrimaryMap::new(), alignment);
    if let Some(unwind) = unwind {
        function.set_unwind_info(unwind);
    }
    Some(function)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builder::LinkOptions;
    use crate::compiler::Compiler;
    use cranelift_codegen::isa::CallConv;
    use cranelift_codegen::settings::{self, Configurable};
    use wasmtime_environ::error::Result;
    use wasmtime_environ::{
        Compiler as _, FuncKey, InliningCompiler as _, ModuleTypesBuilder, Tunables,
    };

    fn compiler(counters: bool) -> Compiler {
        let mut flags = settings::builder();
        flags.enable("preserve_frame_pointers").unwrap();
        if counters {
            flags.enable("enable_block_counters").unwrap();
        }
        let isa = cranelift_native::builder()
            .unwrap()
            .finish(settings::Flags::new(flags))
            .unwrap();
        let tunables = Tunables::default_host();
        Compiler::new(
            tunables,
            isa,
            None,
            false,
            LinkOptions::default(),
            None,
            false,
        )
    }

    fn compile(
        compiler: &Compiler,
        key: FuncKey,
        types: &ModuleTypesBuilder,
    ) -> Result<Box<CompiledFunction>> {
        let mut body = compiler.compile_trampoline(None, key, types, "test")?;
        compiler.finish_compiling(&mut body, None, "test")?;
        Ok(body.code.downcast::<CompiledFunction>().unwrap())
    }

    #[test]
    fn a_reused_trampoline_equals_a_compiled_one() {
        let mut types = ModuleTypesBuilder::new(&wasmparser::Validator::new());
        let keys = [
            FuncKey::WasmToArrayTrampoline(types.startup_func_type()),
            FuncKey::WasmToBuiltinTrampoline(BuiltinFunctionIndex::memory_grow()),
            FuncKey::WasmToBuiltinTrampoline(BuiltinFunctionIndex::memory_copy()),
        ];
        for counters in [false, true] {
            let compiler = compiler(counters);
            let expected = keys.map(|key| compile(&compiler, key, &types).unwrap());
            assert!(compiler.trampolines.get().is_none());

            compiler.reuse_trampolines();
            let cache = compiler.trampolines.get().unwrap();
            for _ in 0..2 {
                for (key, expected) in keys.iter().zip(&expected) {
                    let function = compile(&compiler, *key, &types).unwrap();
                    function.assert_same(expected, "test");
                    assert_eq!(function.buffer.block_counters().is_some(), counters);
                }
                // The end of a compilation does not empty the cache.
                compiler.release_caches();
                assert_eq!(cache.0.lock().unwrap().entries.len(), keys.len());
            }
            let builtin = TrampolineKey::WasmToBuiltin(BuiltinFunctionIndex::memory_grow());
            cache
                .get(&builtin)
                .unwrap()
                .assert_same(&expected[1], "test");

            // A code limit applies as if nothing were cached.
            for key in keys {
                let limited =
                    crate::offscript_with_code_limit(1, || compile(&compiler, key, &types));
                assert!(limited.is_err());
            }
        }
    }

    #[test]
    fn retention_is_bounded() {
        let compiler = compiler(false);
        let types = ModuleTypesBuilder::new(&wasmparser::Validator::new());
        let builtin = FuncKey::WasmToBuiltinTrampoline(BuiltinFunctionIndex::memory_copy());
        let function = compile(&compiler, builtin, &types).unwrap();
        let key = |params: usize, returns: usize| {
            let mut signature = ir::Signature::new(CallConv::Tail);
            let value = ir::AbiParam::new(ir::types::I32);
            signature.params.resize(params, value);
            signature.returns.resize(returns, value);
            TrampolineKey::WasmToArray(signature)
        };

        // Many small entries, then fewer large ones.
        for size in [1, 100] {
            let cache = TrampolineCache::new();
            for params in 0..20 {
                for returns in 0..20 {
                    cache.insert(key(params * size, returns), &function);
                    cache.insert(key(params * size, returns), &function);
                }
            }
            let state = cache.0.lock().unwrap();
            assert!(!state.entries.is_empty() && state.entries.len() <= MAX_ENTRIES);
            assert_eq!(state.entries.capacity(), MAX_ENTRIES);
            assert!(state.retained <= MAX_BYTES);
            let heap = |(key, code): &Entry| {
                let TrampolineKey::WasmToArray(signature) = key else {
                    unreachable!()
                };
                let values = signature.params.capacity() + signature.returns.capacity();
                ARC_HEADER + code.len() + values * size_of::<ir::AbiParam>()
            };
            let retained = state.entries.iter().map(heap).sum::<usize>();
            assert_eq!(state.retained, EMPTY_BYTES + retained);
        }

        let cache = TrampolineCache::new();
        cache.insert(key(1000, 0), &function);
        assert!(cache.get(&key(1000, 0)).is_none());

        // Code that names another function belongs to its module.
        let mut names = PrimaryMap::new();
        names.push(ir::UserExternalName::new(0, 1));
        let named = CompiledFunction::new(function.buffer.clone(), names, 1);
        cache.insert(key(1, 0), &named);
        assert!(cache.get(&key(1, 0)).is_none());
    }
}
