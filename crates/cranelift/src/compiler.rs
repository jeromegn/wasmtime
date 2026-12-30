use crate::TRAP_INTERNAL_ASSERT;
use crate::function_cache_stats::{self as stats, Timer, Stamp};
use std::sync::atomic::Ordering::Relaxed;
use crate::alias_region::AliasRegions;
use crate::block_templates::{BlockTemplates, Replayed};
use crate::debug::DwarfSectionRelocTarget;
use crate::trampoline_cache::{TrampolineCache, TrampolineKey};
use crate::func_environ::FuncEnvironment;
use crate::translate::{FuncTranslator, VmctxLoadChain};
use crate::{
    BuiltinFunctionSignatures, builder::LinkOptions, wasm_call_signature,
    wasm_preserve_all_signature,
};
use crate::{CompiledFunction, ModuleTextBuilder, array_call_signature};
use cranelift_codegen::binemit::CodeOffset;
use cranelift_codegen::cursor::FuncCursor;
use cranelift_codegen::inline::InlineCommand;
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{
    self, InstBuilder, MemFlagsData, UserExternalName, UserFuncName, Value,
};
use cranelift_codegen::isa::CallConv;
use cranelift_codegen::isa::{
    OwnedTargetIsa, TargetIsa,
    unwind::{UnwindInfo, UnwindInfoKind},
};
use cranelift_codegen::print_errors::pretty_error;
use cranelift_codegen::{
    BlockProfile, CompiledCode, Context, MachBufferDebugTagList, MachBufferFrameLayout, MachCallSiteItem,
    MachDebugTagPos,
};
use cranelift_entity::PrimaryMap;
use cranelift_frontend::FunctionBuilder;
use object::write::{Object, StandardSegment, SymbolId};
use object::{RelocationEncoding, RelocationFlags, RelocationKind, SectionKind};
use std::any::Any;
use std::borrow::Cow;
use std::cmp;
use std::collections::HashMap;
use std::mem;
use std::ops::Range;
use std::path;
use std::sync::{Arc, Mutex, OnceLock};
use crate::pretranslation_cache::{self, Entry as PretranslationEntry, EntryRef as PretranslationEntryRef};
use wasmparser::{FuncValidatorAllocations, FunctionBody};
use wasmtime_environ::error::{Context as _, Result};
use wasmtime_environ::obj::{ELF_WASMTIME_EXCEPTIONS, ELF_WASMTIME_FRAMES};
use wasmtime_environ::{
    Abi, AddressMapSection, BlockReuse, BuiltinFunctionIndex, CacheStore, CompileError, CompiledFunctionBody,
    DefinedFuncIndex, FlagValue, FrameInstPos, FrameStackShape, FrameStateSlotBuilder,
    FrameTableBuilder, FuncKey, FunctionBodyData, FunctionCount, FunctionLoc, GetPtrSize, HostCall,
    InliningCompiler, KnownFunc, ModulePC, ModuleStartup, ModuleTranslation, ModuleTypesBuilder, PtrSize,
    StackMapSection, StaticModuleIndex, TrapEncodingBuilder, TrapSentinel, TripleExt, Tunables,
    WasmFuncType, WasmValType, prelude::*,
};
use wasmtime_unwinder::ExceptionTableBuilder;

pub(crate) mod component;

struct IncrementalCacheContext {
    cache_store: Arc<dyn CacheStore>,
    num_hits: usize,
    num_cached: usize,
}

struct CachedInlining {
    compiled: Option<CompiledFunction>,
}

/// Offscript: what to do with a function's emission template once the function
/// is compiled. Inlining can drop and translate a function again before that.
struct TemplateJob {
    templates: Arc<BlockTemplates>,
    functions: usize,
    slot: usize,
    needs_gc_heap: bool,
    /// Compare the replayed function with this one instead of recording.
    verify: bool,
}

struct CompilerContext {
    func_translator: FuncTranslator,
    codegen_context: Context,
    incremental_cache_ctx: Option<IncrementalCacheContext>,
    validator_allocations: FuncValidatorAllocations,
    debug_slot_descriptor: Option<FrameStateSlotBuilder>,
    abi: Option<Abi>,
    numeric_entry: Option<(Vec<u8>, FuncKey)>,
    pretranslation: Option<([u8; 32], bool)>,
    pretranslation_reloc_funcs: Vec<ir::UserExternalName>,
    verify_pretranslation: Option<Box<(CompiledCode, Vec<ir::UserExternalName>)>>,
    template_job: Option<TemplateJob>,
}

impl Default for CompilerContext {
    fn default() -> Self {
        Self {
            func_translator: FuncTranslator::new(),
            codegen_context: Context::new(),
            incremental_cache_ctx: None,
            validator_allocations: Default::default(),
            debug_slot_descriptor: None,
            abi: None,
            numeric_entry: None,
            pretranslation: None,
            pretranslation_reloc_funcs: Vec::new(),
            verify_pretranslation: None,
            template_job: None,
        }
    }
}

/// A compiler that compiles a WebAssembly module with Compiler, translating
/// the Wasm to Compiler IR, optimizing it and then translating to assembly.
pub struct Compiler {
    tunables: Tunables,
    // Note that `CompilerContext` is quite large so the `Box` here is intended
    // to ensure that this can be efficiently removed/added from this list.
    contexts: Mutex<Vec<Box<CompilerContext>>>,
    numeric_entries: Mutex<Vec<(Vec<u8>, CompiledFunction)>>,
    /// Offscript: set by `reuse_trampolines`.
    pub(crate) trampolines: OnceLock<TrampolineCache>,
    isa: OwnedTargetIsa,
    emit_debug_checks: bool,
    linkopts: LinkOptions,
    cache_store: Option<Arc<dyn CacheStore>>,
    clif_dir: Option<path::PathBuf>,
    pub(crate) wmemcheck: bool,
    pretranslation_engine_key: OnceLock<[u8; 32]>,
    pretranslation_enabled: bool,
    pretranslation_verify: bool,
    verify_replay: bool,
    profile_cache: bool,
}

impl Drop for Compiler {
    fn drop(&mut self) {
        if self.cache_store.is_none() {
            return;
        }

        let mut num_hits = 0;
        let mut num_cached = 0;
        for ctx in self.contexts.lock().unwrap().iter() {
            if let Some(ref cache_ctx) = ctx.incremental_cache_ctx {
                num_hits += cache_ctx.num_hits;
                num_cached += cache_ctx.num_cached;
            }
        }

        let total = num_hits + num_cached;
        if num_hits + num_cached > 0 {
            log::trace!(
                "Incremental compilation cache stats: {}/{} = {}% (hits/lookup)\ncached: {}",
                num_hits,
                total,
                (num_hits as f32) / (total as f32) * 100.0,
                num_cached
            );
        }
    }
}

impl Compiler {
    pub fn new(
        tunables: Tunables,
        isa: OwnedTargetIsa,
        cache_store: Option<Arc<dyn CacheStore>>,
        emit_debug_checks: bool,
        linkopts: LinkOptions,
        clif_dir: Option<path::PathBuf>,
        wmemcheck: bool,
    ) -> Compiler {
        let _ = wmemcheck;
        Compiler {
            contexts: Default::default(),
            numeric_entries: Default::default(),
            trampolines: OnceLock::new(),
            tunables,
            isa,
            emit_debug_checks,
            linkopts,
            cache_store,
            clif_dir,
            wmemcheck,
            pretranslation_engine_key: OnceLock::new(),
            pretranslation_enabled: std::env::var_os("WASMTIME_PRETRANSLATION_CACHE").as_deref() != Some(std::ffi::OsStr::new("0")),
            pretranslation_verify: std::env::var_os("WASMTIME_PRETRANSLATION_VERIFY").is_some(),
            verify_replay: std::env::var_os("OFFSCRIPT_VERIFY_REPLAY").is_some_and(|v| v != "0"),
            profile_cache: std::env::var_os("WASMTIME_FUNCTION_CACHE_PROFILE").is_some(),
        }
    }

    fn translate_function(
        &self,
        translation: &ModuleTranslation<'_>,
        key: FuncKey,
        input: FunctionBodyData<'_>,
        types: &ModuleTypesBuilder,
        symbol: &str,
    ) -> Result<CompiledFunctionBody, CompileError> {
        let _timer = Timer::new(self.profile_cache, &stats::TRANSLATE_NS);
        log::trace!("compiling Wasm function: {key:?} = {symbol:?}");

        let isa = &*self.isa;
        let module = &translation.module;

        let (module_index, def_func_index) = key.unwrap_defined_wasm_function();
        debug_assert_eq!(translation.module_index(), module_index);

        let func_index = module.func_index(def_func_index);
        let sig = translation.module.functions[func_index]
            .signature
            .unwrap_module_type_index();
        let wasm_func_ty = types[sig].unwrap_func();

        let mut compiler = self.function_compiler();

        let context = &mut compiler.cx.codegen_context;
        context.func.signature = if translation.module.functions[func_index].preserve_all {
            wasm_preserve_all_signature(isa, wasm_func_ty, &self.tunables)
        } else {
            wasm_call_signature(isa, wasm_func_ty, &self.tunables)
        };
        let (namespace, index) = key.into_raw_parts();
        context.func.name = UserFuncName::User(UserExternalName { namespace, index });
        context.func.params.block_profile = block_profile(translation, def_func_index);

        if self.tunables.debug_native {
            context.func.collect_debug_info();
        }

        // Branch hints are keyed by function-body-relative offset, so the body's
        // module-relative start is needed to convert source locations later.
        let FunctionBodyData { validator, body } = input;
        let func_body_offset = body.get_binary_reader().original_position();

        let mut func_env = FuncEnvironment::new(
            self,
            translation,
            types,
            wasm_func_ty,
            key,
            Some(func_index),
            func_body_offset,
        );

        // The `stack_limit` global value below is the implementation of stack
        // overflow checks in Wasmtime.
        //
        // The Wasm spec defines that stack overflows will raise a trap, and
        // there's also an added constraint where as an embedder you frequently
        // are running host-provided code called from wasm. WebAssembly and
        // native code currently share the same call stack, so Wasmtime needs to
        // make sure that host-provided code will have enough call-stack
        // available to it.
        //
        // The way that stack overflow is handled here is by adding a prologue
        // check to all functions for how much native stack is remaining. The
        // `VMContext` pointer is the first argument to all functions, and the
        // first field of this structure is `*const VMStoreContext` and the
        // third field of that is the stack limit. Note that the stack limit in
        // this case means "if the stack pointer goes below this, trap". Each
        // function which consumes stack space or isn't a leaf function starts
        // off by loading the stack limit, checking it against the stack
        // pointer, and optionally traps.
        //
        // This manual check allows the embedder to give wasm a relatively
        // precise amount of stack allocation. Using this scheme we reserve a
        // chunk of stack for wasm code relative from where wasm code was
        // called. This ensures that native code called by wasm should have
        // native stack space to run, and the numbers of stack spaces here
        // should all be configurable for various embeddings.
        //
        // Note that this check is independent of each thread's stack guard page
        // here. If the stack guard page is reached that's still considered an
        // abort for the whole program since the runtime limits configured by
        // the embedder should cause wasm to trap before it reaches that
        // (ensuring the host has enough space as well for its functionality).
        if self.tunables.gc_heap_segment {
            context.func.segment_base = Some(func_env.alias_regions.gc_heap_segment_base());
        }
        if !isa.triple().is_pulley() {
            let store_ctx = func_env
                .alias_regions
                .vmctx()
                .store_context()
                .to_deferred_load(&mut context.func);
            let stack_limit = func_env
                .alias_regions
                .vm_store_context()
                .stack_limit()
                .to_deferred_load(&mut context.func);
            let stack_limit = VmctxLoadChain::new([store_ctx, stack_limit].into());
            // In `CallConv::PreserveAll`, prologue `stack_limit` checks would
            // clobber `get_stacklimit_reg()` (e.g. `r10` on x64) before
            // `gen_clobber_save` saves it. Emit the check inside the body
            // after callee-saves instead.
            if self.tunables.signals_based_traps
                && context.func.signature.call_conv != CallConv::PreserveAll
            {
                let stack_limit = stack_limit.emit_global(&mut context.func);
                context.func.stack_limit = Some(stack_limit);
                context.func.bounded_stack =
                    translation.module.functions[func_index].bounded_stack;
            } else {
                func_env.stack_limit_at_function_entry = Some(stack_limit);
            }
        }
        let mut validator =
            validator.into_validator(mem::take(&mut compiler.cx.validator_allocations));
        compiler.cx.func_translator.translate_body(
            &mut validator,
            body.clone(),
            &mut context.func,
            &mut func_env,
        )?;

        // Reuse ordinary validator scratch, but do not pin the buffers of a
        // giant body or a compressed declaration of many locals in the Engine.
        compiler.cx.validator_allocations = if body.as_bytes().len() <= 64 * 1024 && validator.len_locals() <= 4096 {
            validator.into_allocations()
        } else { Default::default() };
        let needs_gc_heap = func_env.needs_gc_heap();
        // Keep the counted and learned pipelines identical. Ordinary
        // engines and instrumentation modes retain every check.
        if (isa.flags().enable_block_counters() || translation.block_profiles.is_some())
            && !self.tunables.consume_fuel
            && !self.tunables.debug_guest
            && !self.tunables.debug_native
            && !self.wmemcheck
            && !self.emit_debug_checks
        {
            context.func.params.entry_poll = func_env.entry_poll;
        }

        if let Some((_, slot_builder)) = func_env.state_slot {
            compiler.cx.debug_slot_descriptor = Some(slot_builder);
        }

        if let Some((templates, record)) = self.block_templates(translation) {
            let functions = template_slots(translation);
            let wanted = if record { templates.start(functions) } else { self.verify_replay };
            compiler.cx.template_job = wanted.then(|| TemplateJob {
                templates,
                functions,
                slot: def_func_index.as_u32() as usize,
                needs_gc_heap,
                verify: !record,
            });
        }

        #[cfg(feature = "timing")]
        {
            let timing = cranelift_codegen::timing::take_current();
            log::debug!("`{symbol}` translated to CLIF in {:?}", timing.total());
            log::trace!("`{symbol}` timing info\n{timing}");
        }

        Ok(CompiledFunctionBody {
            code: box_dyn_any_compiler_context(Some(compiler.cx)),
            needs_gc_heap,
        })
    }

    /// Offscript: the templates that this compilation records (`true`) or
    /// replays (`false`). Settings that need more than the emitted code, or
    /// that disable inlining, do neither. A template has no counters, so it
    /// cannot stand in for code that should count.
    fn block_templates(
        &self,
        translation: &ModuleTranslation<'_>,
    ) -> Option<(Arc<BlockTemplates>, bool)> {
        let (templates, record) = match translation.block_profiles.as_ref()?.reuse.as_ref()? {
            BlockReuse::Record(templates) => (templates, true),
            BlockReuse::Replay(templates) => (templates, false),
        };
        let flags = self.isa.flags();
        if !translation.pretranslation_inlining
            || flags.enable_block_counters() != record
            || flags.machine_code_cfg_info()
            || self.tunables.debug_native
            || self.tunables.debug_guest
            || self.wmemcheck
            || self.clif_dir.is_some()
        {
            return None;
        }
        let templates: Arc<BlockTemplates> = templates.clone().downcast().ok()?;
        templates
            .has_type_ids(&translation.module.fixed_type_ids, record)
            .then_some((templates, record))
    }

    /// Offscript: native code for a function from the module's templates.
    fn replay_function(
        &self,
        translation: &ModuleTranslation<'_>,
        key: FuncKey,
        body: &FunctionBody<'_>,
    ) -> Option<Replayed> {
        let (templates, record) = self.block_templates(translation)?;
        if record || self.verify_replay {
            return None;
        }
        let (_, function) = key.unwrap_defined_wasm_function();
        let replayed = templates.replay(
            template_slots(translation),
            function.as_u32() as usize,
            body.range(),
            block_profile(translation, function).as_ref(),
        );
        if replayed.is_none() {
            // The other functions need their IR for inlining, and the calls
            // that translate a dropped function again must not return native
            // code. Do not replay the rest of the module.
            templates.close();
        }
        replayed
    }

    /// Validate a replayed function's body under the current features, as
    /// translation would have, and turn it into a native hit.
    fn finish_replay(
        &self,
        replayed: Replayed,
        input: FunctionBodyData<'_>,
    ) -> Result<CompiledFunctionBody, CompileError> {
        // `release_caches` follows every function, so a pooled context would
        // be built here just for its validator allocations.
        let mut validator = input.validator.into_validator(Default::default());
        {
            let _timer = Timer::new(self.profile_cache, &stats::VALIDATE_NS);
            validator.validate(&input.body).map_err(wasmtime_environ::WasmError::from)?;
        }
        let function = self.materialize_pretranslated(replayed.names, replayed.code, Some(&input.body))?;
        Ok(CompiledFunctionBody {
            code: box_dyn_any(CachedInlining { compiled: Some(function) }),
            needs_gc_heap: replayed.needs_gc_heap,
        })
    }

    /// `OFFSCRIPT_VERIFY_REPLAY=1`: replay a function that was just compiled
    /// with `profile` and panic if the results differ.
    fn verify_replay(
        &self,
        job: &TemplateJob,
        profile: Option<&BlockProfile>,
        body: Option<&FunctionBody<'_>>,
        compiled: &CompiledFunction,
        symbol: &str,
    ) -> Result<(), CompileError> {
        let replayed = job.templates.replay(job.functions, job.slot, body.map_or(0..0, |b| b.range()), profile);
        let Some(replayed) = replayed else {
            panic!("no emission template to verify for {symbol}");
        };
        assert_eq!(replayed.needs_gc_heap, job.needs_gc_heap, "replayed GC heap use: {symbol}");
        self.materialize_pretranslated(replayed.names, replayed.code, body)?
            .assert_same(compiled, symbol);
        Ok(())
    }

    fn compile_function_cached(
        &self,
        translation: &ModuleTranslation<'_>,
        key: FuncKey,
        input: FunctionBodyData<'_>,
        types: &ModuleTypesBuilder,
        symbol: &str,
        inlining: bool,
    ) -> Result<CompiledFunctionBody, CompileError> {
        // The caller restricts this to standalone modules. Inlining uses an
        // exact-module key and requires a complete native hit before inlining
        // can be skipped. Partial hits are retranslated by the caller.
        // Debug source/value labels, branch hints and instrumentation need a
        // wider audit and retain ordinary translation. So do block profiles:
        // a hit would return code without the layout.
        let Some(store) = self.cache_store.as_ref().filter(|_| self.pretranslation_enabled
            && translation.block_profiles.is_none()
            && !self.tunables.debug_native && !self.tunables.debug_guest
            && !self.tunables.branch_hinting && !self.wmemcheck && self.clif_dir.is_none()) else {
            return self.translate_function(translation, key, input, types, symbol);
        };
        let key_timer = Timer::new(self.profile_cache, &stats::PRE_KEY_NS);
        let engine_key = self.pretranslation_engine_key.get_or_init(|| pretranslation_cache::engine_key(self, self.emit_debug_checks));
        let (_, def) = key.unwrap_defined_wasm_function();
        let cache_key = if inlining { Some((pretranslation_cache::inlining_key(engine_key, translation, types, key), Vec::new())) } else { pretranslation_cache::key(self, engine_key, translation, types, translation.module.func_index(def), &input.body) };
        let Some((cache_key, reloc_funcs)) = cache_key else {
            drop(key_timer);
            return self.translate_function(translation, key, input, types, symbol);
        };
        drop(key_timer);
        stats::PRE_LOOKUPS.fetch_add(1, Relaxed);
        let cached = (|| {
            let bytes = {
                let _timer = Timer::new(self.profile_cache, &stats::PRE_LOOKUP_NS);
                store.get(&cache_key)
            }?;
            let entry = {
                let _timer = Timer::new(self.profile_cache, &stats::PRE_DECODE_NS);
                let mut entry = postcard::from_bytes::<PretranslationEntry>(&bytes).ok()?;
                if entry.magic != *b"FSWASM1\0" { return None; }
                entry.remap_calls(&reloc_funcs)?;
                entry
            };
            let code_bytes = {
                let _timer = Timer::new(self.profile_cache, &stats::PRE_LOOKUP_NS);
                store.get(&entry.compiled_key)
            }?;
            let code = {
                let _timer = Timer::new(self.profile_cache, &stats::PRE_DECODE_NS);
                entry.decode_code(&input.body, &code_bytes)
            }?;
            Some((entry, code))
        })();
        let mut verify = None;
        let mut verify_needs_gc_heap = None;
        if let Some((entry, code)) = cached {
            stats::PRE_HITS.fetch_add(1, Relaxed);
            if self.pretranslation_verify || self.isa.flags().enable_incremental_compilation_cache_checks() {
                verify = Some(Box::new((code, entry.names)));
                verify_needs_gc_heap = Some(entry.needs_gc_heap);
            } else {
                // A cache hit never bypasses validation under the *current*
                // module resources and feature set.
                let mut compiler = self.function_compiler();
                let mut validator = input.validator.into_validator(mem::take(&mut compiler.cx.validator_allocations));
                let validation_timer = Timer::new(self.profile_cache, &stats::VALIDATE_NS);
                let result = validator.validate(&input.body);
                drop(validation_timer);
                compiler.cx.validator_allocations = if result.is_ok() && input.body.as_bytes().len() <= 64 * 1024 && validator.len_locals() <= 4096 {
                    validator.into_allocations()
                } else { Default::default() };
                self.contexts.lock().unwrap().push(compiler.cx);
                result.map_err(wasmtime_environ::WasmError::from)?;
                let needs_gc_heap = entry.needs_gc_heap;
                let function = self.materialize_pretranslated(entry.names, code, Some(&input.body))?;
                let code = if inlining {
                    box_dyn_any(CachedInlining { compiled: Some(function) })
                } else { box_dyn_any_compiled_function(function) };
                return Ok(CompiledFunctionBody { code, needs_gc_heap });
            }
        }
        let mut result = self.translate_function(translation, key, input, types, symbol)?;
        if let Some(expected) = verify_needs_gc_heap {
            assert_eq!(expected, result.needs_gc_heap, "pretranslation GC-heap verification: {symbol}");
        }
        let cx = result.code.downcast_mut::<Option<Box<CompilerContext>>>().unwrap().as_mut().unwrap();
        cx.pretranslation = Some((cache_key, result.needs_gc_heap));
        cx.pretranslation_reloc_funcs = reloc_funcs;
        cx.verify_pretranslation = verify;
        Ok(result)
    }

    fn materialize_pretranslated(
        &self,
        names: Vec<ir::UserExternalName>,
        code: CompiledCode,
        body: Option<&FunctionBody<'_>>,
    ) -> Result<CompiledFunction, CompileError> {
        let _timer = Timer::new(self.profile_cache, &stats::MATERIALIZE_NS);
        let alignment = if body.is_some() {
            code.buffer.min_alignment.max(self.isa.function_alignment().preferred)
        } else {
            code.buffer.min_alignment.max(1)
        };
        let unwind = if self.isa.flags().unwind_info() {
            code.create_unwind_info(&*self.isa).map_err(|e| CompileError::Codegen(e.to_string()))?
        } else { None };
        let mut result = CompiledFunction::new(code.buffer, PrimaryMap::from(names), alignment);
        if let Some(body) = body {
            result.set_address_map(
                body.range().start.try_into().unwrap(),
                body.as_bytes().len().try_into().unwrap(),
                self.tunables.generate_address_map,
            );
        }
        if let Some(unwind) = unwind { result.set_unwind_info(unwind); }
        Ok(result)
    }

    /// Perform an indirect call from Cranelift-generated code to native code in
    /// Wasmtime itself.
    ///
    /// For native platforms this is a simple `call_indirect` instruction but
    /// for the Pulley backend this is special as it's transitioning from
    /// Cranelift-generated bytecode to native code on the host. That requires a
    /// special opcode in the interpreter and is modeled slightly differently in
    /// Cranelift IR.
    fn call_indirect_host(
        &self,
        builder: &mut FunctionBuilder<'_>,
        hostcall: impl Into<HostCall>,
        sig: ir::SigRef,
        addr: Value,
        args: &[Value],
    ) -> ir::Inst {
        let signature = &builder.func.dfg.signatures[sig];

        // When calling the host we should always be using the platform's
        // default calling convention since it'll be calling Rust code in
        // Wasmtime itself.
        assert_eq!(signature.call_conv, self.isa.default_call_conv());

        // If this target is actually pulley then the goal is to emit the custom
        // `call_indirect_host` pulley opcode. That's encoded in Cranelift as a
        // `call` instruction where the name is `colocated: false`. This will
        // force a pulley-specific relocation to get emitted in addition to
        // using the `call_indirect_host` instruction.
        if self.isa.triple().is_pulley() {
            let mut new_signature = signature.clone();
            new_signature
                .params
                .insert(0, ir::AbiParam::new(self.isa.pointer_type()));
            let new_sig = builder.func.import_signature(new_signature);
            let key = FuncKey::PulleyHostCall(hostcall.into());
            let (namespace, index) = key.into_raw_parts();
            let name = ir::ExternalName::User(
                builder
                    .func
                    .declare_imported_user_function(ir::UserExternalName { namespace, index }),
            );
            let func = builder.func.import_function(ir::ExtFuncData {
                name,
                signature: new_sig,
                // This is the signal that a special `call_indirect_host`
                // opcode is used to jump from pulley to the host.
                colocated: false,
                patchable: false,
            });
            let mut raw_args = vec![addr];
            raw_args.extend_from_slice(args);
            return builder.ins().call(func, &raw_args);
        }

        builder.ins().call_indirect(sig, addr, args)
    }

    /// Offscript: the finished trampoline for `key` if this compiler reuses
    /// that kind, from its cache or compiled for it. `None` means to compile it
    /// as usual. Trampolines are never inlined, so nothing needs their IR.
    fn reuse_trampoline(
        &self,
        key: FuncKey,
        types: &ModuleTypesBuilder,
        symbol: &str,
    ) -> Result<Option<CompiledFunctionBody>, CompileError> {
        let Some(cache) = self.trampolines.get() else {
            return Ok(None);
        };
        // A bounded compilation must fail exactly where it would otherwise.
        if cranelift_codegen::offscript_code_limit() != u32::MAX {
            return Ok(None);
        }
        let cache_key = match key {
            FuncKey::WasmToArrayTrampoline(ty) => {
                let ty = types[ty].unwrap_func();
                // Bound the work of constructing and comparing keys, too.
                if ty.params().len() + ty.results().len() > 128 {
                    return Ok(None);
                }
                TrampolineKey::WasmToArray(wasm_call_signature(&*self.isa, ty, &self.tunables))
            }
            FuncKey::WasmToBuiltinTrampoline(builtin) => TrampolineKey::WasmToBuiltin(builtin),
            _ => return Ok(None),
        };
        let cached = cache.get(&cache_key);
        let function = match cached {
            Some(function) if !self.verify_replay => function,
            cached => {
                let body = match key {
                    FuncKey::WasmToArrayTrampoline(ty) => {
                        self.compile_wasm_to_array_trampoline(types[ty].unwrap_func(), key, symbol)?
                    }
                    _ => self.compile_wasm_to_builtin(key, symbol)?,
                };
                let cx = *body.code.downcast::<Option<Box<CompilerContext>>>().unwrap();
                let compiler = FunctionCompiler { compiler: self, cx: cx.unwrap() };
                let function = compiler.finish(symbol)?;
                match cached {
                    Some(cached) => cached.assert_same(&function, symbol),
                    None => cache.insert(cache_key, &function),
                }
                function
            }
        };
        Ok(Some(CompiledFunctionBody {
            code: box_dyn_any_compiled_function(function),
            needs_gc_heap: false,
        }))
    }

    fn compile_wasm_to_array_trampoline(
        &self,
        wasm_func_ty: &WasmFuncType,
        key: FuncKey,
        symbol: &str,
    ) -> Result<CompiledFunctionBody, CompileError> {
        log::trace!("compiling wasm-to-array trampoline: {key:?} = {symbol:?}");

        let isa = &*self.isa;
        let pointer_type = isa.pointer_type();
        let wasm_call_sig = wasm_call_signature(isa, wasm_func_ty, &self.tunables);
        let array_call_sig = array_call_signature(isa);
        let mut alias_regions = AliasRegions::new(isa.pointer_bytes());

        let mut compiler = self.function_compiler();
        let func = ir::Function::with_name_signature(key_to_name(key), wasm_call_sig);
        let (mut builder, block0) = compiler.builder(func);

        let args = builder.func.dfg.block_params(block0).to_vec();
        let callee_vmctx = args[0];
        let caller_vmctx = args[1];

        // We are exiting Wasm, so save our PC and FP.
        //
        // Assert that the caller vmctx really is a core Wasm vmctx, since
        // that's what we are assuming with our offsets below.
        self.debug_assert_vmctx_kind(
            &mut builder,
            &mut alias_regions,
            caller_vmctx,
            wasmtime_environ::VMCONTEXT_MAGIC,
        );
        let vm_store_context = alias_regions
            .vmctx()
            .store_context()
            .load(&mut builder.cursor(), caller_vmctx);
        save_last_wasm_exit_fp_and_pc(
            &mut builder,
            pointer_type,
            &mut alias_regions,
            vm_store_context,
        );

        // Spill all wasm arguments to the stack in `ValRaw` slots.
        let (args_base, args_len) = self.allocate_stack_array_and_spill_args(
            &mut alias_regions,
            wasm_func_ty,
            &mut builder,
            &args[2..],
        );
        let args_len = builder.ins().iconst(pointer_type, i64::from(args_len));

        // Load the actual callee out of the
        // `VMArrayCallHostFuncContext::host_func`.
        let func_ref_offset = alias_regions
            .offsets()
            .get_ptr_size()
            .vmarray_call_host_func_context_func_ref();
        let callee = alias_regions
            .vm_func_ref()
            .array_call()
            .relative_to(func_ref_offset.into())
            .load(&mut builder.cursor(), callee_vmctx);

        // Do an indirect call to the callee.
        let callee_signature = builder.func.import_signature(array_call_sig);
        let call = self.call_indirect_host(
            &mut builder,
            HostCall::ArrayCall,
            callee_signature,
            callee,
            &[callee_vmctx, caller_vmctx, args_base, args_len],
        );

        // Increment the "execution version" on the VMStoreContext if
        // guest debugging is enabled.
        if self.tunables.debug_guest {
            let vmstore_ctx_ptr = alias_regions
                .vmctx()
                .store_context()
                .load(&mut builder.cursor(), caller_vmctx);
            let old_version = alias_regions
                .vm_store_context()
                .execution_version()
                .load(&mut builder.cursor(), vmstore_ctx_ptr);
            let new_version = builder.ins().iadd_imm_s(old_version, 1);
            alias_regions.vm_store_context().execution_version().store(
                &mut builder.cursor(),
                vmstore_ctx_ptr,
                new_version,
            );
        }

        // Invoke `raise` if the callee (host) returned an error.
        let succeeded = builder.func.dfg.inst_results(call)[0];
        self.raise_if_host_trapped(&mut builder, &mut alias_regions, caller_vmctx, succeeded);

        // Return results from the array as native return values.
        let results = self.load_values_from_array(
            &mut alias_regions,
            wasm_func_ty.results(),
            &mut builder,
            args_base,
            args_len,
        );
        builder.ins().return_(&results);
        builder.finalize(self.isa().frontend_config());
        crate::alias_region::debug_assert_all_mem_insts_have_alias_regions(
            &compiler.cx.codegen_context.func,
        );

        Ok(CompiledFunctionBody {
            code: box_dyn_any_compiler_context(Some(compiler.cx)),
            needs_gc_heap: false,
        })
    }

    fn compile_wasm_to_builtin(
        &self,
        key: FuncKey,
        symbol: &str,
    ) -> Result<CompiledFunctionBody, CompileError> {
        log::trace!("compiling wasm-to-builtin trampoline: {key:?} = {symbol:?}");

        let isa = &*self.isa;
        let ptr_size = isa.pointer_bytes();
        let pointer_type = isa.pointer_type();
        let mut alias_regions = AliasRegions::new(ptr_size);
        let sigs = BuiltinFunctionSignatures::new(self);

        let (builtin_func_index, wasm_sig) = match key {
            FuncKey::WasmToBuiltinTrampoline(builtin) => (builtin, sigs.wasm_signature(builtin)),
            FuncKey::PatchableToBuiltinTrampoline(builtin) => {
                let mut sig = sigs.wasm_signature(builtin);
                // Patchable functions cannot return anything. We
                // raise any errors that occur below so this is fine.
                sig.returns.clear();
                sig.call_conv = CallConv::PreserveAll;
                (builtin, sig)
            }
            _ => unreachable!(),
        };
        let host_sig = sigs.host_signature(builtin_func_index);

        let mut compiler = self.function_compiler();
        let func = ir::Function::with_name_signature(key_to_name(key), wasm_sig.clone());
        let (mut builder, block0) = compiler.builder(func);
        let vmctx = builder.block_params(block0)[0];

        // Debug-assert that this is the right kind of vmctx, and then
        // additionally perform the "routine of the exit trampoline" of saving
        // fp/pc/etc.
        self.debug_assert_vmctx_kind(
            &mut builder,
            &mut alias_regions,
            vmctx,
            wasmtime_environ::VMCONTEXT_MAGIC,
        );
        let vm_store_context = alias_regions
            .vmctx()
            .store_context()
            .load(&mut builder.cursor(), vmctx);
        save_last_wasm_exit_fp_and_pc(
            &mut builder,
            pointer_type,
            &mut alias_regions,
            vm_store_context,
        );

        // Now it's time to delegate to the actual builtin. Forward all our own
        // arguments to the libcall itself.
        let args = builder.block_params(block0).to_vec();
        let call = self.call_builtin(
            &mut builder,
            &mut alias_regions,
            vmctx,
            &args,
            builtin_func_index,
            host_sig,
        );
        let results = builder.func.dfg.inst_results(call).to_vec();

        // Libcalls do not explicitly jump/raise on traps but instead return a
        // code indicating whether they trapped or not. This means that it's the
        // responsibility of the trampoline to check for an trapping return
        // value and raise a trap as appropriate. With the `results` above check
        // what `index` is and for each libcall that has a trapping return value
        // process it here.
        match builtin_func_index.trap_sentinel() {
            Some(TrapSentinel::Falsy) => {
                self.raise_if_host_trapped(&mut builder, &mut alias_regions, vmctx, results[0]);
            }
            Some(TrapSentinel::NegativeTwo) => {
                let ty = builder.func.dfg.value_type(results[0]);
                let trapped = builder.ins().iconst(ty, -2);
                let succeeded = builder.ins().icmp(IntCC::NotEqual, results[0], trapped);
                self.raise_if_host_trapped(&mut builder, &mut alias_regions, vmctx, succeeded);
            }
            Some(TrapSentinel::Negative) => {
                let ty = builder.func.dfg.value_type(results[0]);
                let zero = builder.ins().iconst(ty, 0);
                let succeeded =
                    builder
                        .ins()
                        .icmp(IntCC::SignedGreaterThanOrEqual, results[0], zero);
                self.raise_if_host_trapped(&mut builder, &mut alias_regions, vmctx, succeeded);
            }
            Some(TrapSentinel::NegativeOne) => {
                let ty = builder.func.dfg.value_type(results[0]);
                let minus_one = builder.ins().iconst(ty, -1);
                let succeeded = builder.ins().icmp(IntCC::NotEqual, results[0], minus_one);
                self.raise_if_host_trapped(&mut builder, &mut alias_regions, vmctx, succeeded);
            }
            None => {}
        }

        // And finally, return all the results of this libcall.
        if !wasm_sig.returns.is_empty() {
            builder.ins().return_(&results);
        } else {
            builder.ins().return_(&[]);
        }
        builder.finalize(self.isa().frontend_config());
        crate::alias_region::debug_assert_all_mem_insts_have_alias_regions(
            &compiler.cx.codegen_context.func,
        );

        Ok(CompiledFunctionBody {
            code: box_dyn_any_compiler_context(Some(compiler.cx)),
            needs_gc_heap: false,
        })
    }

    fn compile_module_startup(
        &self,
        translation: &ModuleTranslation<'_>,
        types: &ModuleTypesBuilder,
        key: FuncKey,
        ty: &WasmFuncType,
    ) -> Result<CompiledFunctionBody, CompileError> {
        let mut job = None;
        if let Some((templates, record)) = self.block_templates(translation) {
            let functions = template_slots(translation);
            let slot = functions - 1;
            if !record && !self.verify_replay {
                if let Some(replayed) = templates.replay(functions, slot, 0..0, None) {
                    let compiled = self.materialize_pretranslated(replayed.names, replayed.code, None)?;
                    return Ok(CompiledFunctionBody {
                        code: box_dyn_any_compiled_function(compiled),
                        needs_gc_heap: replayed.needs_gc_heap,
                    });
                }
            } else if !record || templates.start(functions) {
                job = Some(TemplateJob {
                    templates,
                    functions,
                    slot,
                    needs_gc_heap: false,
                    verify: !record,
                });
            }
        }
        let mut compiler = self.function_compiler();
        let context = &mut compiler.cx.codegen_context;
        context.func.signature = wasm_call_signature(&*self.isa, ty, &self.tunables);
        let (namespace, index) = key.into_raw_parts();
        context.func.name = UserFuncName::User(UserExternalName { namespace, index });
        let mut func_env = FuncEnvironment::new(self, translation, types, ty, key, None, 0);
        compiler
            .cx
            .func_translator
            .translate_module_startup(&mut context.func, &mut func_env)?;
        if let Some(job) = &mut job {
            job.needs_gc_heap = func_env.needs_gc_heap();
        }
        compiler.cx.template_job = job;
        Ok(CompiledFunctionBody {
            code: box_dyn_any_compiler_context(Some(compiler.cx)),
            needs_gc_heap: func_env.needs_gc_heap(),
        })
    }
}

fn box_dyn_any_compiled_function(f: CompiledFunction) -> Box<dyn Any + Send + Sync> {
    let b = box_dyn_any(f);
    debug_assert!(b.is::<CompiledFunction>());
    b
}

fn box_dyn_any_compiler_context(ctx: Option<Box<CompilerContext>>) -> Box<dyn Any + Send + Sync> {
    let b = box_dyn_any(ctx);
    debug_assert!(b.is::<Option<Box<CompilerContext>>>());
    b
}

fn box_dyn_any(x: impl Any + Send + Sync) -> Box<dyn Any + Send + Sync> {
    log::trace!(
        "making Box<dyn Any + Send + Sync> of {}",
        std::any::type_name_of_val(&x)
    );
    let b = Box::new(x);
    let r: &(dyn Any + Sync + Send) = &*b;
    log::trace!("  --> {r:#p}");
    b
}

impl wasmtime_environ::Compiler for Compiler {
    fn supports_offscript_code_limits(&self)->bool { true }
    fn supports_non_collecting_calls(&self) -> bool { true }
    fn supports_preserve_all_cold_helpers(&self) -> bool {
        crate::supports_preserve_all_with_returns(&*self.isa, &self.tunables)
    }

    fn inlining_compiler(&self) -> Option<&dyn wasmtime_environ::InliningCompiler> {
        Some(self)
    }

    fn compile_function(
        &self, translation: &ModuleTranslation<'_>, key: FuncKey,
        input: FunctionBodyData<'_>, types: &ModuleTypesBuilder, symbol: &str,
    ) -> Result<CompiledFunctionBody, CompileError> {
        if let Some(replayed) = self.replay_function(translation, key, &input.body) {
            return self.finish_replay(replayed, input);
        }
        if translation.pretranslation_inlining {
            self.compile_function_cached(translation, key, input, types, symbol, true)
        } else {
            self.translate_function(translation, key, input, types, symbol)
        }
    }

    fn compile_function_no_inlining(
        &self, translation: &ModuleTranslation<'_>, key: FuncKey,
        input: FunctionBodyData<'_>, types: &ModuleTypesBuilder, symbol: &str,
    ) -> Result<CompiledFunctionBody, CompileError> {
        self.compile_function_cached(translation, key, input, types, symbol, false)
    }

    fn retranslate_function(
        &self, translation: &ModuleTranslation<'_>, key: FuncKey,
        input: FunctionBodyData<'_>, types: &ModuleTypesBuilder, symbol: &str,
    ) -> Result<CompiledFunctionBody, CompileError> {
        // The module is inlined after all, so `compile_function` must not
        // return native code for it from here on.
        if let Some((templates, false)) = self.block_templates(translation) {
            templates.close();
        }
        self.translate_function(translation, key, input, types, symbol)
    }

    fn compile_trampoline(
        &self,
        translation: Option<&ModuleTranslation<'_>>,
        key: FuncKey,
        types: &ModuleTypesBuilder,
        symbol: &str,
    ) -> Result<CompiledFunctionBody, CompileError> {
        if let Some(reused) = self.reuse_trampoline(key, types, symbol)? {
            return Ok(reused);
        }
        let _timer = Timer::new(self.profile_cache, &stats::TRANSLATE_NS);
        match key {
            FuncKey::ArrayToWasmTrampoline(module_index, def_func_index) => {
                let translation = translation.unwrap();
                let func_index = translation.module.func_index(def_func_index);
                let sig = translation.module.functions[func_index]
                    .signature
                    .unwrap_module_type_index();
                self.array_to_wasm_trampoline(
                    key,
                    FuncKey::DefinedWasmFunction(module_index, def_func_index),
                    types[sig].unwrap_func(),
                    symbol,
                    wasmtime_environ::VMCONTEXT_MAGIC,
                    |alias_regions, _pointer_type, cursor, vmctx| {
                        alias_regions.vmctx().store_context().load(cursor, vmctx)
                    },
                )
            }

            FuncKey::WasmToArrayTrampoline(ty) => {
                let ty = types[ty].unwrap_func();
                self.compile_wasm_to_array_trampoline(ty, key, symbol)
            }
            FuncKey::ResourceDropTrampoline => {
                let ty = types.find_resource_drop_signature().unwrap();
                let ty = types[ty].unwrap_func();
                self.compile_wasm_to_array_trampoline(ty, key, symbol)
            }

            FuncKey::DefinedWasmFunction(..) => {
                panic!("use `compile_function` instead")
            }

            FuncKey::WasmToBuiltinTrampoline(..) | FuncKey::PatchableToBuiltinTrampoline(_) => {
                self.compile_wasm_to_builtin(key, symbol)
            }

            FuncKey::PulleyHostCall(_) => unreachable!(),

            FuncKey::ComponentTrampoline(..) | FuncKey::UnsafeIntrinsic(..) => {
                unreachable!()
            }

            FuncKey::ModuleStartup(abi, module) => {
                let translation = translation.unwrap();
                let ty = match translation.module.startup {
                    ModuleStartup::None => unreachable!(),
                    ModuleStartup::Always(t) | ModuleStartup::IfMemoriesNeedInit(t) => {
                        t.unwrap_module_type_index()
                    }
                };
                let ty = types[ty].unwrap_func();
                match abi {
                    // This is a thin array-to-wasm shim around the actual
                    // implementation.
                    Abi::Array => self.array_to_wasm_trampoline(
                        key,
                        FuncKey::ModuleStartup(Abi::Wasm, module),
                        ty,
                        symbol,
                        wasmtime_environ::VMCONTEXT_MAGIC,
                        |alias_regions, _pointer_type, cursor, vmctx| {
                            alias_regions.vmctx().store_context().load(cursor, vmctx)
                        },
                    ),
                    // Delegate to a helper to finish compiling this.
                    Abi::Wasm => self.compile_module_startup(translation, types, key, ty),
                    Abi::Patchable => unreachable!(),
                }
            }
        }
    }

    fn append_code(
        &self,
        obj: &mut Object<'static>,
        funcs: &[(String, FuncKey, Box<dyn Any + Send + Sync>)],
        heat: &dyn Fn(FuncKey) -> u64,
        import_links: wasmtime_environ::OffscriptImportLinks,
        resolve_reloc: &dyn Fn(usize, FuncKey) -> usize,
    ) -> Result<(Vec<(Option<SymbolId>, FunctionLoc)>, usize)> {
        let _timer = Timer::new(self.profile_cache, &stats::LINK_NS);
        log::trace!(
            "appending functions to object file: {:#?}",
            funcs.iter().map(|(sym, _, _)| sym).collect::<Vec<_>>()
        );

        // Offscript: one stub for each import that is called directly, labeled
        // after all the functions. Skip the search in modules without any.
        let mut stubs = std::collections::BTreeMap::<u32, usize>::new();
        if import_links.has_stubs() {
            for (_, _, func) in funcs {
                let func = func.downcast_ref::<CompiledFunction>().unwrap();
                for r in func.relocations() {
                    if let Some(slot) = r.reloc_target.offscript_import_slot() {
                        stubs.insert(slot, 0);
                    }
                }
            }
        }
        for (i, label) in stubs.values_mut().enumerate() {
            *label = funcs.len() + i;
        }
        // The calls that ran: where their distance is, and the import's slot.
        let mut link_sites: Vec<(u32, u32)> = Vec::new();

        let mut builder = ModuleTextBuilder::new(
            obj,
            self,
            self.isa.text_section_builder(funcs.len() + stubs.len()),
        );
        if self.linkopts.force_jump_veneers {
            builder.force_veneers();
        }
        let mut addrs = AddressMapSection::default();
        let mut traps = TrapEncodingBuilder::default();
        let mut stack_maps = StackMapSection::default();
        let mut exception_tables = ExceptionTableBuilder::default();
        let mut frame_tables = FrameTableBuilder::default();

        let funcs = funcs
            .iter()
            .map(|(sym, key, func)| {
                debug_assert!(!func.is::<Option<Box<CompilerContext>>>());
                debug_assert!(func.is::<CompiledFunction>());
                let func = func.downcast_ref::<CompiledFunction>().unwrap();
                (sym, *key, func)
            })
            .collect::<Vec<_>>();

        let mut frame_descriptors = HashMap::new();
        if self.tunables.debug_guest {
            for (_, key, func) in &funcs {
                frame_descriptors.insert(
                    *key,
                    func.debug_slot_descriptor
                        .as_ref()
                        .map(|builder| builder.serialize())
                        .unwrap_or_else(|| vec![]),
                );
            }
        }

        let mut breakpoint_table: Vec<(ModulePC, Range<u32>)> = Vec::new();
        let mut nop_units = None;

        // The text's labels number the functions in the order of the text, and
        // every table below is sorted by text offset.
        let order = text_order(&funcs, heat);
        let mut labels = vec![0; funcs.len()];
        for (label, &i) in order.iter().enumerate() {
            labels[i] = label;
        }

        let mut ret = vec![(None, FunctionLoc { start: 0, length: 0 }); funcs.len()];
        for &i in &order {
            let (sym, key, func) = &funcs[i];
            let (sym_id, range) =
                builder.append_func(&sym, func, |key| match key.offscript_import_slot() {
                    Some(slot) => stubs[&slot],
                    None => labels[resolve_reloc(i, key)],
                });
            if !stubs.is_empty() {
                match import_links {
                    wasmtime_environ::OffscriptImportLinks::ExecutedOnly => {
                        for r in func.executed_relocations() {
                            if let Some(slot) = r.reloc_target.offscript_import_slot() {
                                let site = u32::try_from(range.start).unwrap() + r.offset;
                                link_sites.push((site, slot));
                            }
                        }
                    }
                    wasmtime_environ::OffscriptImportLinks::All => {
                        for r in func.relocations() {
                            if let Some(slot) = r.reloc_target.offscript_import_slot() {
                                let site = u32::try_from(range.start).unwrap() + r.offset;
                                link_sites.push((site, slot));
                            }
                        }
                    }
                    wasmtime_environ::OffscriptImportLinks::None
                    | wasmtime_environ::OffscriptImportLinks::StubsOnly => {}
                }
            }
            log::trace!("symbol id {sym_id:?} = {sym:?}");
            builder.append_block_counters(*key, range.start, func)?;

            if self.tunables.generate_address_map {
                let addr = func.address_map();
                addrs.push(range.clone(), &addr.instructions);
            }

            clif_to_env_stack_maps(
                &mut stack_maps,
                range.clone(),
                func.buffer.user_stack_maps(),
            );

            traps.push(
                range.clone(),
                &func.traps(&self.tunables).collect::<Vec<_>>(),
            );
            clif_to_env_exception_tables(
                &mut exception_tables,
                range.clone(),
                func.buffer.call_sites(),
            )?;
            if self.tunables.debug_guest
                && let Some(frame_layout) = func.buffer.frame_layout()
            {
                clif_to_env_frame_tables(
                    &mut frame_tables,
                    range.clone(),
                    func.buffer.debug_tags(),
                    frame_layout,
                    &frame_descriptors,
                )?;
            }
            if self.tunables.debug_guest {
                clif_to_env_breakpoints(
                    range.clone(),
                    func.breakpoint_patches(),
                    &mut breakpoint_table,
                )?;
                nop_units.get_or_insert_with(|| func.buffer.nop_units.clone());
            }
            builder.append_padding(self.linkopts.padding_between_functions);

            let info = FunctionLoc {
                start: u32::try_from(range.start).unwrap(),
                length: u32::try_from(range.end - range.start).unwrap(),
            };
            ret[i] = (sym_id, info);
        }

        // Sort breakpoints by Wasm PC now. Note that the same Wasm PC
        // may appear in multiple functions (due to inlining) so it is
        // only now that we can aggregate all appearances of a PC
        // together for breakpoint metadata indexed by that PC.
        breakpoint_table.sort_by_key(|(wasm_pc, _text_range)| *wasm_pc);

        // In the order of their labels.
        let wasm_call = u32::from(self.isa.pointer_bytes().vm_function_import().wasm_call());
        let stub_offsets: HashMap<u32, u32> = stubs
            .keys()
            .map(|&slot| (slot, builder.append_import_stub(slot + wasm_call)))
            .collect();

        let mut native_len = 0;
        builder.finish(|text| {
            native_len = text.len();
            if !breakpoint_table.is_empty() {
                let nop_units = nop_units.as_ref().unwrap();
                let fill_with_nops = |mut slice: &mut [u8]| {
                    while !slice.is_empty() {
                        let nop_unit = nop_units
                            .iter()
                            .rev()
                            .find(|u| u.len() <= slice.len())
                            .expect("no NOP is small enough for remaining slice");
                        let (nop_sized_chunk, rest) = slice.split_at_mut(nop_unit.len());
                        nop_sized_chunk.copy_from_slice(&nop_unit);
                        slice = rest;
                    }
                };

                for (wasm_pc, text_range) in &breakpoint_table {
                    let start = usize::try_from(text_range.start).unwrap();
                    let end = usize::try_from(text_range.end).unwrap();
                    let text = &mut text[start..end];
                    frame_tables.add_breakpoint_patch(*wasm_pc, text_range.start, text);
                    fill_with_nops(text);
                }
            }
        })?;

        if self.tunables.generate_address_map {
            addrs.append_to(obj);
        }
        stack_maps.append_to(obj);
        traps.append_to(obj);
        if !link_sites.is_empty() {
            let section = obj.add_section(
                obj.segment_name(StandardSegment::Data).to_vec(),
                wasmtime_environ::obj::ELF_WASMTIME_IMPORT_LINKS.as_bytes().to_vec(),
                SectionKind::ReadOnlyData,
            );
            let mut data = Vec::with_capacity(link_sites.len() * 12);
            for (site, slot) in link_sites {
                for word in [site, stub_offsets[&slot], slot] {
                    data.extend_from_slice(&word.to_le_bytes());
                }
            }
            obj.set_section_data(section, data, 4);
        }

        let exception_section = obj.add_section(
            obj.segment_name(StandardSegment::Data).to_vec(),
            ELF_WASMTIME_EXCEPTIONS.as_bytes().to_vec(),
            SectionKind::ReadOnlyData,
        );
        exception_tables.serialize(|bytes| {
            obj.append_section_data(exception_section, bytes, 1);
        });

        if self.tunables.debug_guest {
            let frame_table_section = obj.add_section(
                obj.segment_name(StandardSegment::Data).to_vec(),
                ELF_WASMTIME_FRAMES.as_bytes().to_vec(),
                SectionKind::ReadOnlyData,
            );
            frame_tables.serialize(|bytes| {
                obj.append_section_data(frame_table_section, bytes, 1);
            });
        }

        Ok((ret, native_len))
    }

    fn triple(&self) -> &target_lexicon::Triple {
        self.isa.triple()
    }

    fn flags(&self) -> Vec<(&'static str, FlagValue<'static>)> {
        crate::clif_flags_to_wasmtime(self.isa.flags().iter())
    }

    fn isa_flags(&self) -> Vec<(&'static str, FlagValue<'static>)> {
        crate::clif_flags_to_wasmtime(self.isa.isa_flags())
    }

    fn is_branch_protection_enabled(&self) -> bool {
        self.isa.is_branch_protection_enabled()
    }

    fn component_compiler(&self) -> &dyn wasmtime_environ::component::ComponentCompiler {
        self
    }

    fn append_dwarf<'a>(
        &self,
        obj: &mut Object<'_>,
        translations: &'a PrimaryMap<StaticModuleIndex, ModuleTranslation<'a>>,
        get_func: &'a dyn Fn(
            StaticModuleIndex,
            DefinedFuncIndex,
        ) -> (Option<SymbolId>, &'a (dyn Any + Send + Sync)),
        dwarf_package_bytes: Option<&'a [u8]>,
        tunables: &'a Tunables,
    ) -> Result<()> {
        log::trace!("appending DWARF debug info");

        let get_func = move |m, f| {
            let (sym, any) = get_func(m, f);
            log::trace!("get_func({m:?}, {f:?}) -> ({sym:?}, {any:#p})");
            debug_assert!(!any.is::<Option<Box<CompilerContext>>>());
            debug_assert!(any.is::<CompiledFunction>());
            (
                sym,
                any.downcast_ref::<CompiledFunction>().unwrap().metadata(),
            )
        };

        let mut compilation = crate::debug::Compilation::new(
            &*self.isa,
            translations,
            &get_func,
            dwarf_package_bytes,
            tunables,
        );
        let dwarf_sections = crate::debug::emit_dwarf(&*self.isa, &mut compilation)
            .with_context(|| "failed to emit DWARF debug information")?;

        let (debug_bodies, debug_relocs): (Vec<_>, Vec<_>) = dwarf_sections
            .iter()
            .map(|s| ((s.name, &s.body), (s.name, &s.relocs)))
            .unzip();
        let mut dwarf_sections_ids = HashMap::new();
        for (name, body) in debug_bodies {
            let segment = obj.segment_name(StandardSegment::Debug).to_vec();
            let section_id = obj.add_section(segment, name.as_bytes().to_vec(), SectionKind::Debug);
            dwarf_sections_ids.insert(name, section_id);
            obj.append_section_data(section_id, &body, 1);
        }

        // Write all debug data relocations.
        for (name, relocs) in debug_relocs {
            let section_id = *dwarf_sections_ids.get(name).unwrap();
            for reloc in relocs {
                let target_symbol = match reloc.target {
                    DwarfSectionRelocTarget::Func(id) => compilation.symbol_id(id).unwrap(),
                    DwarfSectionRelocTarget::Section(name) => {
                        obj.section_symbol(dwarf_sections_ids[name])
                    }
                };
                obj.add_relocation(
                    section_id,
                    object::write::Relocation {
                        offset: u64::from(reloc.offset),
                        symbol: target_symbol,
                        addend: i64::from(reloc.addend),
                        flags: RelocationFlags::Generic {
                            size: reloc.size << 3,
                            kind: RelocationKind::Absolute,
                            encoding: RelocationEncoding::Generic,
                        },
                    },
                )?;
            }
        }

        Ok(())
    }

    fn create_systemv_cie(&self) -> Option<gimli::write::CommonInformationEntry> {
        self.isa.create_systemv_cie()
    }

    fn compiled_function_relocation_targets<'a>(
        &'a self,
        func: &'a dyn Any,
    ) -> Box<dyn Iterator<Item = FuncKey> + 'a> {
        debug_assert!(!func.is::<Option<Box<CompilerContext>>>());
        debug_assert!(func.is::<CompiledFunction>());
        let func = func.downcast_ref::<CompiledFunction>().unwrap();
        Box::new(func.relocations().map(|r| r.reloc_target))
    }

    fn reuse_trampolines(&self) {
        // Pulley's trampolines name their host calls, and the others need
        // debug information, files for each function or another ABI.
        if self.isa.triple().is_pulley()
            || self.tunables.winch_callable
            || self.tunables.debug_native
            || self.tunables.debug_guest
            || self.wmemcheck
            || self.clif_dir.is_some()
        {
            return;
        }
        self.trampolines.get_or_init(TrampolineCache::new);
    }

    fn release_caches(&self) {
        *self.contexts.lock().unwrap() = Vec::new();
        self.numeric_entries.lock().unwrap().clear();
    }
}

/// The largest callee `wasmtime::compile` inlines (`INLINING_CALLEE_CEILING`).
const INLINING_CALLEE_CEILING: u32 = 250;

/// Besides the defined functions, the compiler emits an initializer for
/// globals, table entries and data when the module needs one. It has no
/// Wasm function body and is never inlined or assigned profile counts.
fn template_slots(translation: &ModuleTranslation<'_>) -> usize {
    translation.module.functions.len() - translation.module.num_imported_funcs
        + usize::from(!translation.module.startup.is_none())
}

/// Offscript: the order of functions in the text (`Compiler::append_code`).
fn text_order(
    funcs: &[(&String, FuncKey, &CompiledFunction)],
    heat: &dyn Fn(FuncKey) -> u64,
) -> Vec<usize> {
    let mut hot = Vec::new();
    let mut cold = Vec::new();
    for (i, (_, key, func)) in funcs.iter().enumerate() {
        match heat(*key) {
            0 => cold.push(i),
            heat => {
                let bytes = func.buffer.data().len().max(1) as u128;
                hot.push((core::cmp::Reverse((u128::from(heat) << 32) / bytes), i));
            }
        }
    }
    hot.sort_unstable();
    hot.into_iter().map(|(_, i)| i).chain(cold).collect()
}

/// Offscript: a function's counts, unless it hardly ran.
fn block_profile(
    translation: &ModuleTranslation<'_>,
    function: DefinedFuncIndex,
) -> Option<BlockProfile> {
    let profiles = translation.block_profiles.as_ref()?;
    let (fingerprint, counts, range) = profiles.get(function)?;
    Some(
        BlockProfile::new(fingerprint, counts.clone(), range)
            .with_guided_codegen(profiles.guide_codegen && profiles.reuse.is_none())
            .with_call_weights(profiles.calls.is_some() && profiles.reuse.is_none())
            .with_executed_relocs(translation.offscript_import_stubs),
    )
}

fn loop_first_inlining() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OFFSCRIPT_INLINE_LOOPS_FIRST").is_none_or(|v| v != "0"))
}

/// The function's direct calls by loop depth, deepest first, when inlining
/// them all could exceed `threshold` values and one of them is in a loop.
/// `None` keeps the single walk in layout order, which then inlines the same
/// calls whatever the order.
fn loop_first_order(
    context: &mut cranelift_codegen::Context,
    threshold: u32,
) -> Option<Vec<std::collections::HashSet<ir::Inst>>> {
    fn direct_call(func: &ir::Function, inst: ir::Inst) -> bool {
        let (ir::InstructionData::Call { func_ref, .. }
        | ir::InstructionData::TryCall { func_ref, .. }) = func.dfg.insts[inst]
        else {
            return false;
        };
        // A call to an import's stub can never be inlined. Counting it would
        // change which calls are, compared with an indirect import call.
        match func.dfg.ext_funcs[func_ref].name {
            ir::ExternalName::User(name) => {
                let name = &func.params.user_named_funcs()[name];
                FuncKey::from_raw_parts(name.namespace, name.index)
                    .offscript_import_slot()
                    .is_none()
            }
            _ => true,
        }
    }
    if !loop_first_inlining() {
        return None;
    }
    let func = &context.func;
    let mut calls = 0u32;
    for block in func.layout.blocks() {
        for inst in func.layout.block_insts(block) {
            calls += u32::from(direct_call(func, inst));
        }
    }
    let size = u32::try_from(func.dfg.values().len()).unwrap_or(u32::MAX);
    if calls < 2 || size.saturating_add(calls.saturating_mul(INLINING_CALLEE_CEILING)) <= threshold {
        return None;
    }
    context.compute_cfg();
    context.compute_domtree();
    context.compute_loop_analysis();
    // Depths past three share a walk: the budget rarely reaches further in.
    let mut levels: Vec<std::collections::HashSet<ir::Inst>> = Vec::new();
    for block in context.func.layout.blocks() {
        let depth = context.loop_analysis.loop_level(block).level().min(3);
        for inst in context.func.layout.block_insts(block) {
            if direct_call(&context.func, inst) {
                if levels.len() <= depth {
                    levels.resize_with(depth + 1, Default::default);
                }
                levels[depth].insert(inst);
            }
        }
    }
    // Inlining changes the control flow these describe.
    context.cfg.clear();
    context.domtree.clear();
    context.loop_analysis.clear();
    if levels.len() < 2 {
        return None;
    }
    levels.reverse();
    Some(levels)
}

impl Compiler {
    /// `InliningCompiler::inline`, or `inline_hot` without `loops_first`.
    fn inline_calls<'a>(
        &self,
        func_body: &mut CompiledFunctionBody,
        get_callee: &'a mut dyn FnMut(FuncKey) -> Option<&'a CompiledFunctionBody>,
        loops_first: bool,
    ) -> Result<()> {
        let _timer = Timer::new(self.profile_cache, &stats::INLINE_NS);
        debug_assert!(!func_body.code.is::<CompiledFunction>());
        debug_assert!(func_body.code.is::<Option<Box<CompilerContext>>>());
        let code = func_body
            .code
            .downcast_mut::<Option<Box<CompilerContext>>>()
            .unwrap();
        let cx = code.as_mut().unwrap();

        // Offscript: the caller's size budget is spent in the order its
        // calls are offered. In layout order a large function gave it to the
        // helpers at its start and kept the calls of its innermost loops.
        // Offer the deepest loops first (docs/loop-first-inlining.md).
        let needs_gc_heap = func_body.needs_gc_heap;
        let mut inlined_any = false;
        let order = loops_first
            .then(|| loop_first_order(&mut cx.codegen_context, self.tunables.inlining_sum_size_threshold))
            .flatten();
        match order {
            None => {
                cx.codegen_context
                    .inline(Inliner(get_callee, None, &mut inlined_any))?;
            }
            Some(levels) => {
                for level in &levels {
                    cx.codegen_context
                        .inline(Inliner(&mut *get_callee, Some(level), &mut inlined_any))?;
                }
            }
        }
        #[cfg(feature = "gc")]
        if inlined_any {
            if needs_gc_heap {
                crate::func_environ::gc::post_inline_gc_optimize(
                    &self.tunables,
                    self.isa.pointer_bytes(),
                    self.isa.pointer_type(),
                    &mut cx.codegen_context.func,
                );
            } else {
                crate::func_environ::gc::post_inline_call_optimize(
                    self.isa.pointer_bytes(),
                    &mut cx.codegen_context.func,
                );
            }
        }
        return Ok(());

        struct Inliner<'a, 'b>(
            &'b mut (dyn FnMut(FuncKey) -> Option<&'a CompiledFunctionBody> + 'a),
            // The call instructions this walk may inline; a call an earlier
            // walk copied in from a callee is in none of them.
            Option<&'b std::collections::HashSet<ir::Inst>>,
            &'b mut bool,
        );

        impl cranelift_codegen::inline::Inline for Inliner<'_, '_> {
            fn inline(
                &mut self,
                caller: &ir::Function,
                call_inst: ir::Inst,
                _call_opcode: ir::Opcode,
                callee: ir::FuncRef,
                _call_args: &[ir::Value],
            ) -> InlineCommand<'_> {
                if self.1.is_some_and(|only| !only.contains(&call_inst)) {
                    return InlineCommand::KeepCall;
                }
                let callee = &caller.dfg.ext_funcs[callee].name;
                let callee = match callee {
                    ir::ExternalName::User(callee) => *callee,
                    ir::ExternalName::TestCase(_)
                    | ir::ExternalName::LibCall(_)
                    | ir::ExternalName::KnownSymbol(_) => return InlineCommand::KeepCall,
                };
                let callee = &caller.params.user_named_funcs()[callee];
                let callee = FuncKey::from_raw_parts(callee.namespace, callee.index);
                if callee.offscript_import_slot().is_some() {
                    return InlineCommand::KeepCall;
                }
                match callee {
                    FuncKey::DefinedWasmFunction(..) => {}
                    FuncKey::UnsafeIntrinsic(..) => {}
                    _ => return InlineCommand::KeepCall,
                }
                match (self.0)(callee) {
                    None => InlineCommand::KeepCall,
                    Some(func_body) => {
                        debug_assert!(!func_body.code.is::<CompiledFunction>());
                        debug_assert!(func_body.code.is::<Option<Box<CompilerContext>>>());
                        let cx = func_body
                            .code
                            .downcast_ref::<Option<Box<CompilerContext>>>()
                            .unwrap();
                        *self.2 = true;
                        InlineCommand::Inline {
                            callee: Cow::Borrowed(&cx.as_ref().unwrap().codegen_context.func),
                            // We've already visited the callee for inlining
                            // due to our bottom-up approach, no need to
                            // visit it again.
                            visit_callee: false,
                        }
                    }
                }
            }
        }
    }
}

impl InliningCompiler for Compiler {
    fn is_pretranslated(&self, body: &CompiledFunctionBody) -> bool {
        body.code.is::<CachedInlining>()
    }

    fn deferred_calls(
        &self,
        translation: &ModuleTranslation<'_>,
        body: &FunctionBody<'_>,
    ) -> Option<IndexSet<FuncKey>> {
        // Small functions usually keep their IR. Very large functions
        // generally finish in the first parallel pass. Scan only bodies
        // likely to be translated twice. Leave cache lookup and partial-hit
        // reconstruction on the ordinary path.
        if self.cache_store.is_some()
            || !translation.module.needs_gc_heap
            || !(192..=65_536).contains(&body.get_binary_reader().bytes_remaining())
        {
            return None;
        }
        // Offscript: a replayed function needs no translation to defer.
        if !self.verify_replay
            && self
                .block_templates(translation)
                .is_some_and(|(templates, record)| !record && templates.is_complete())
        {
            return None;
        }

        // An ordinary imported call is indirect and contributes no inlining
        // edge. Only statically resolved imports (another module or an unsafe
        // intrinsic) require the full translator here. An unreachable call
        // may add a conservative edge. The translator still validates each
        // deferred body before use.
        let mut calls = IndexSet::default();
        let module = translation.module_index();
        for op in body.get_operators_reader().ok()? {
            use wasmparser::Operator::{Call, ReturnCall};
            if let Call { function_index } | ReturnCall { function_index } = op.ok()? {
                if function_index as usize >= translation.module.functions.len() {
                    return None;
                }
                let func = wasmtime_environ::FuncIndex::from_u32(function_index);
                if let Some(def) = translation.module.defined_func_index(func) {
                    calls.insert(FuncKey::DefinedWasmFunction(module, def));
                } else {
                    // Offscript: a direct call to an import's stub names no
                    // body either.
                    match &translation.known_imported_functions[func] {
                        None => {}
                        Some(KnownFunc::FuncKey(key)) if key.offscript_import_slot().is_some() => {}
                        Some(_) => return None,
                    }
                }
            }
        }
        Some(calls)
    }

    fn calls(&self, func_body: &CompiledFunctionBody, calls: &mut IndexSet<FuncKey>) -> Result<()> {
        debug_assert!(!func_body.code.is::<CompiledFunction>());
        debug_assert!(func_body.code.is::<Option<Box<CompilerContext>>>());
        let cx = func_body
            .code
            .downcast_ref::<Option<Box<CompilerContext>>>()
            .unwrap()
            .as_ref()
            .unwrap();
        let func = &cx.codegen_context.func;
        calls.extend(
            func.params
                .user_named_funcs()
                .values()
                .map(|name| FuncKey::from_raw_parts(name.namespace, name.index))
                .filter(|key| key.offscript_import_slot().is_none())
                .filter(|key| match key {
                    FuncKey::DefinedWasmFunction(..) => true,
                    FuncKey::UnsafeIntrinsic(..) => true,
                    _ => false,
                }),
        );
        Ok(())
    }

    fn size(&self, func_body: &CompiledFunctionBody) -> u32 {
        debug_assert!(!func_body.code.is::<CompiledFunction>());
        debug_assert!(func_body.code.is::<Option<Box<CompilerContext>>>());
        let cx = func_body
            .code
            .downcast_ref::<Option<Box<CompilerContext>>>()
            .unwrap()
            .as_ref()
            .unwrap();
        let func = &cx.codegen_context.func;
        let size = func.dfg.values().len();
        u32::try_from(size).unwrap()
    }

    fn inline<'a>(
        &self,
        func_body: &mut CompiledFunctionBody,
        get_callee: &'a mut dyn FnMut(FuncKey) -> Option<&'a CompiledFunctionBody>,
    ) -> Result<()> {
        self.inline_calls(func_body, get_callee, true)
    }

    fn inline_hot<'a>(
        &self,
        func_body: &mut CompiledFunctionBody,
        get_callee: &'a mut dyn FnMut(FuncKey) -> Option<&'a CompiledFunctionBody>,
    ) -> Result<()> {
        self.inline_calls(func_body, get_callee, false)
    }

    fn visit_weighted_calls(
        &self,
        body: &CompiledFunctionBody,
        visit: &mut dyn FnMut(FuncKey, u64, bool),
    ) -> FunctionCount {
        let Some(code) = body.code.downcast_ref::<CompiledFunction>() else {
            return FunctionCount::default();
        };
        for (relocation, weight, tail) in code.weighted_relocations() {
            visit(relocation.reloc_target, weight, tail);
        }
        code.counts()
    }

    fn visit_function_targets(
        &self,
        body: &CompiledFunctionBody,
        visit: &mut dyn FnMut(FuncKey),
    ) -> bool {
        if let Some(code) = body.code.downcast_ref::<CompiledFunction>() {
            for relocation in code.relocations() {
                if relocation.reloc_target.offscript_import_slot().is_none() {
                    visit(relocation.reloc_target);
                }
            }
            return true;
        }
        let Some(cx) = body.code.downcast_ref::<Option<Box<CompilerContext>>>()
            .and_then(Option::as_ref) else {
            return false;
        };
        let func = &cx.codegen_context.func;
        if func.params.user_named_funcs().is_empty() {
            return true;
        }
        let mut keep = |name: &ir::ExternalName| {
            if let ir::ExternalName::User(id) = name {
                let name = &func.params.user_named_funcs()[*id];
                let key = FuncKey::from_raw_parts(name.namespace, name.index);
                if key.offscript_import_slot().is_none() {
                    visit(key);
                }
            }
        };
        for global in func.global_values.values() {
            if let ir::GlobalValueData::Symbol { name, .. } = global {
                keep(name);
            }
        }
        // The external function table also contains calls already replaced
        // by inlining. Only the instructions in the layout are emitted.
        for block in func.layout.blocks() {
            for inst in func.layout.block_insts(block) {
                match func.dfg.insts[inst] {
                    ir::InstructionData::Call { func_ref, .. }
                    | ir::InstructionData::TryCall { func_ref, .. }
                    | ir::InstructionData::FuncAddr { func_ref, .. } => {
                        keep(&func.dfg.ext_funcs[func_ref].name);
                    }
                    _ => {}
                }
            }
        }
        true
    }

    fn omit_unused_body(&self, body: &mut CompiledFunctionBody) {
        let Some(cx) = body.code.downcast_mut::<Option<Box<CompilerContext>>>()
            .and_then(Option::as_mut) else {
            return;
        };
        if cx.pretranslation.is_some() || cx.debug_slot_descriptor.is_some()
            || self.clif_dir.is_some() || self.wmemcheck
        {
            return;
        }
        let context = &mut cx.codegen_context;
        let name = mem::take(&mut context.func.name);
        let signature = mem::replace(&mut context.func.signature, ir::Signature::new(CallConv::Fast));
        context.clear();
        context.func.name = name;
        context.func.signature = signature;
        use cranelift_codegen::cursor::Cursor;
        let func = &mut context.func;
        let block = func.dfg.make_block();
        func.layout.append_block(block);
        for arg in &func.stencil.signature.params {
            func.stencil.dfg.append_block_param(block, arg.value_type);
        }
        FuncCursor::new(func).at_bottom(block).ins().trap(crate::TRAP_UNREACHABLE);
    }

    fn finish_compiling(
        &self,
        func_body: &mut CompiledFunctionBody,
        input: Option<wasmparser::FunctionBody<'_>>,
        symbol: &str,
    ) -> Result<()> {
        log::trace!("finish compiling {symbol:?}");
        if let Some(cached) = func_body.code.downcast_mut::<CachedInlining>() {
            stats::PRE_SKIPPED.fetch_add(1, Relaxed);
            let function = cached.compiled.take().unwrap();
            func_body.code = box_dyn_any_compiled_function(function);
            if let Some(body) = input { crate::compilation_progress::finished(body.as_bytes().len()); }
            return Ok(());
        }
        if func_body.code.is::<CompiledFunction>() {
            stats::PRE_SKIPPED.fetch_add(1, Relaxed);
            if let Some(body) = input { crate::compilation_progress::finished(body.as_bytes().len()); }
            return Ok(());
        }

        debug_assert!(!func_body.code.is::<CompiledFunction>());
        debug_assert!(func_body.code.is::<Option<Box<CompilerContext>>>());
        let cx = func_body
            .code
            .downcast_mut::<Option<Box<CompilerContext>>>()
            .unwrap()
            .take()
            .unwrap();
        let numeric_entry = cx.numeric_entry.clone();
        // Compilation orchestration can translate all entries before any is
        // finished. Look up again here to share codegen within that batch.
        if let Some((key, callee)) = &numeric_entry {
            let entries = self.numeric_entries.lock().unwrap();
            if let Some((_, template)) = entries.iter().find(|(k, _)| k == key) {
                if let Some(compiled) = template.numeric_entry_copy(*callee) {
                    drop(entries);
                    self.contexts.lock().unwrap().push(cx);
                    func_body.code = box_dyn_any_compiled_function(compiled);
                    return Ok(());
                }
            }
        }
        let compiler = FunctionCompiler { compiler: self, cx };

        let symbol = match compiler.cx.abi {
            None => Cow::Borrowed(symbol),
            Some(Abi::Wasm) => Cow::Owned(format!("{symbol}_wasm_call")),
            Some(Abi::Array) => Cow::Owned(format!("{symbol}_array_call")),
            Some(Abi::Patchable) => Cow::Owned(format!("{symbol}_patchable_call")),
        };

        let progress_bytes = input.as_ref().map(|body| body.get_binary_reader().bytes_remaining());
        let compiled_func = if let Some(input) = input {
            compiler.finish_with_info(Some((&input, &self.tunables)), &symbol)?
        } else {
            compiler.finish(&symbol)?
        };

        #[cfg(feature = "timing")]
        {
            let timing = cranelift_codegen::timing::take_current();
            log::debug!("`{symbol}` compiled in {:?}", timing.total());
            log::trace!("`{symbol}` timing info\n{timing}");
        }

        if let Some((key, callee)) = numeric_entry {
            // At most sixteen signatures, with at most 16 KiB of code each.
            // Do not hold the lock during compilation; duplicate cold builds
            // in parallel are harmless. This cache owns no store/GC values.
            if compiled_func.buffer.data().len() <= 16384 {
                if let Some(template) = compiled_func.numeric_entry_copy(callee) {
                    let mut entries = self.numeric_entries.lock().unwrap();
                    if !entries.iter().any(|(k, _)| *k == key) {
                        if entries.len() == 16 { entries.remove(0); }
                        entries.push((key, template));
                    }
                }
            }
        }
        func_body.code = box_dyn_any_compiled_function(compiled_func);
        if let Some(bytes) = progress_bytes { crate::compilation_progress::finished(bytes); }
        Ok(())
    }
}

struct CraneliftCacheStore {
    store: Arc<dyn CacheStore>,
    key: std::cell::Cell<Option<[u8; 32]>>,
    profile: bool,
    start: Option<Stamp>,
    excluded_ns: std::cell::Cell<u64>,
}

impl cranelift_codegen::incremental_cache::CacheKvStore for CraneliftCacheStore {
    fn get(&self, key: &[u8]) -> Option<std::borrow::Cow<'_, [u8]>> {
        stats::CLIF_LOOKUPS.fetch_add(1, Relaxed);
        if let Some(start) = self.start {
            let ns = start.elapsed_ns();
            stats::CLIF_KEY_NS.fetch_add(ns, Relaxed);
            self.excluded_ns.set(ns);
        }
        self.key.set(Some(key.try_into().unwrap()));
        let start = self.profile.then(Stamp::now);
        let value = self.store.get(key);
        if let Some(start) = start {
            let ns = start.elapsed_ns();
            stats::CLIF_LOOKUP_NS.fetch_add(ns, Relaxed);
            self.excluded_ns.set(self.excluded_ns.get() + ns);
        }
        value
    }
    fn insert(&mut self, key: &[u8], val: Vec<u8>) {
        let start = self.profile.then(Stamp::now);
        self.store.insert(key, val);
        if let Some(start) = start {
            let ns = start.elapsed_ns();
            stats::CLIF_STORE_NS.fetch_add(ns, Relaxed);
            self.excluded_ns.set(self.excluded_ns.get() + ns);
        }
    }
}

fn compile_maybe_cached<'a>(
    context: &'a mut Context,
    isa: &dyn TargetIsa,
    cache_ctx: Option<&mut IncrementalCacheContext>,
    compiled_key: &mut Option<[u8; 32]>,
    profile: bool,
) -> Result<CompiledCode, CompileError> {
    let cache_ctx = match cache_ctx {
        Some(ctx) => ctx,
        None => return compile_uncached(context, isa),
    };

    let start = profile.then(Stamp::now);
    let mut cache_store = CraneliftCacheStore { store: cache_ctx.cache_store.clone(), key: Default::default(), profile, start, excluded_ns: Default::default() };
    let (_compiled_code, from_cache) = context
        .compile_with_cache(isa, &mut cache_store, &mut Default::default())
        .map_err(|error| CompileError::Codegen(pretty_error(&error.func, error.inner)))?;

    if let Some(start) = start {
        stats::CLIF_REST_NS.fetch_add((start.elapsed_ns()).saturating_sub(cache_store.excluded_ns.get()), Relaxed);
    }
    *compiled_key = cache_store.key.get();
    if from_cache {
        stats::CLIF_HITS.fetch_add(1, Relaxed);
        cache_ctx.num_hits += 1;
    } else {
        cache_ctx.num_cached += 1;
    }

    Ok(context.take_compiled_code().unwrap())
}

fn compile_uncached<'a>(
    context: &'a mut Context,
    isa: &dyn TargetIsa,
) -> Result<CompiledCode, CompileError> {
    context
        .compile(isa, &mut Default::default())
        .map_err(|error| CompileError::Codegen(pretty_error(&error.func, error.inner)))?;
    Ok(context.take_compiled_code().unwrap())
}

impl Compiler {
    /// This function will allocate a stack slot suitable for storing both the
    /// arguments and return values of the function, and then the arguments will
    /// all be stored in this block.
    ///
    /// `block0` must be the entry block of the function and `ty` must be the
    /// Wasm function type of the trampoline.
    ///
    /// The stack slot pointer is returned in addition to the size, in units of
    /// `ValRaw`, of the stack slot.
    fn allocate_stack_array_and_spill_args<O>(
        &self,
        alias_regions: &mut AliasRegions<O>,
        ty: &WasmFuncType,
        builder: &mut FunctionBuilder,
        args: &[ir::Value],
    ) -> (Value, u32)
    where
        O: GetPtrSize,
    {
        let isa = &*self.isa;
        let pointer_type = isa.pointer_type();

        // Compute the size of the values vector.
        let value_size = mem::size_of::<u128>();
        let values_vec_len = cmp::max(ty.params().len(), ty.results().len());
        let values_vec_byte_size = u32::try_from(value_size * values_vec_len).unwrap();
        let values_vec_len = u32::try_from(values_vec_len).unwrap();

        let slot = builder.func.create_sized_stack_slot(ir::StackSlotData::new(
            ir::StackSlotKind::ExplicitSlot,
            values_vec_byte_size,
            4,
        ));
        let values_vec_ptr = builder.ins().stack_addr(pointer_type, slot, 0);

        {
            let values_vec_len = builder
                .ins()
                .iconst(ir::types::I32, i64::from(values_vec_len));
            self.store_values_to_array(
                alias_regions,
                builder,
                ty.params(),
                args,
                values_vec_ptr,
                values_vec_len,
            );
        }

        (values_vec_ptr, values_vec_len)
    }

    /// Store values to an array in the array calling convention.
    ///
    /// Used either to store arguments to the array when calling a function
    /// using the array calling convention, or used to store results to the
    /// array when implementing a function that exposes the array calling
    /// convention.
    fn store_values_to_array<O>(
        &self,
        alias_regions: &mut AliasRegions<O>,
        builder: &mut FunctionBuilder,
        types: &[WasmValType],
        values: &[Value],
        values_vec_ptr: Value,
        values_vec_capacity: Value,
    ) where
        O: GetPtrSize,
    {
        debug_assert_eq!(types.len(), values.len());
        self.debug_assert_enough_capacity_for_length(builder, types.len(), values_vec_capacity);
        if values.is_empty() {
            return;
        }

        // Note that loads and stores are unconditionally done in the
        // little-endian format rather than the host's native-endianness,
        // despite this load/store being unrelated to execution in Wasm itself.
        // For more details on this see the `ValRaw` type in
        // `wasmtime::runtime::vm`.
        let region = alias_regions.host_val_raw_region(builder.func);
        let flags = ir::MemFlagsData::new()
            .with_notrap()
            .with_endianness(ir::Endianness::Little)
            .with_alias_region(Some(region));

        let value_size = mem::size_of::<u128>();
        for (i, val) in values.iter().copied().enumerate() {
            crate::unbarriered_store_type_at_offset(
                &mut builder.cursor(),
                flags,
                values_vec_ptr,
                i32::try_from(i * value_size).unwrap(),
                val,
            );
        }
    }

    /// Used for loading the values of an array-call host function's value
    /// array.
    ///
    /// This can be used to load arguments out of the array if the trampoline we
    /// are building exposes the array calling convention, or it can be used to
    /// load results out of the array if the trampoline we are building calls a
    /// function that uses the array calling convention.
    fn load_values_from_array<O>(
        &self,
        alias_regions: &mut AliasRegions<O>,
        types: &[WasmValType],
        builder: &mut FunctionBuilder,
        values_vec_ptr: Value,
        values_vec_capacity: Value,
    ) -> Vec<ir::Value>
    where
        O: GetPtrSize,
    {
        let isa = &*self.isa;
        let value_size = mem::size_of::<u128>();

        self.debug_assert_enough_capacity_for_length(builder, types.len(), values_vec_capacity);
        if types.is_empty() {
            return Vec::new();
        }

        // Note that this is little-endian like `store_values_to_array` above,
        // see notes there for more information.
        let region = alias_regions.host_val_raw_region(builder.func);
        let flags = MemFlagsData::new()
            .with_notrap()
            .with_endianness(ir::Endianness::Little)
            .with_alias_region(Some(region));

        let mut results = Vec::new();
        for (i, ty) in types.iter().enumerate() {
            results.push(crate::unbarriered_load_type_at_offset(
                isa,
                &mut builder.cursor(),
                *ty,
                flags,
                values_vec_ptr,
                i32::try_from(i * value_size).unwrap(),
            ));
        }
        results
    }

    fn function_compiler(&self) -> FunctionCompiler<'_> {
        let saved_context = self.contexts.lock().unwrap().pop();
        FunctionCompiler {
            compiler: self,
            cx: saved_context
                .map(|mut ctx| {
                    ctx.codegen_context.clear();
                    ctx.numeric_entry = None;
                    ctx.template_job = None;
                    // Offscript: `DataFlowGraph::clear` (Cranelift 0.137)
                    // keeps the exception tables of earlier functions. They
                    // are hashed into the incremental cache key, so without
                    // this a function's key depended on what the context
                    // compiled before it, and the quick tier, which reuses
                    // contexts, almost never hit the cache.
                    ctx.codegen_context.func.dfg.exception_tables.clear();
                    ctx
                })
                .unwrap_or_else(|| {
                    Box::new(CompilerContext {
                        incremental_cache_ctx: self.cache_store.as_ref().map(|cache_store| {
                            IncrementalCacheContext {
                                cache_store: cache_store.clone(),
                                num_hits: 0,
                                num_cached: 0,
                            }
                        }),
                        ..Default::default()
                    })
                }),
        }
    }

    /// Invokes the `raise` libcall in `vmctx` if the `succeeded` value
    /// indicates if a trap happened.
    ///
    /// This helper is used when the host returns back to WebAssembly. The host
    /// returns a `bool` indicating whether the call succeeded. If the call
    /// failed then Cranelift needs to unwind back to the original invocation
    /// point. The unwind right now is then implemented in Wasmtime with an
    /// exceptional resume, one day this might be implemented differently with
    /// an unwind inside of Cranelift.
    ///
    /// Additionally in the future for pulley this will emit a special trap
    /// opcode for Pulley itself to cease interpretation and exit the
    /// interpreter.
    pub fn raise_if_host_trapped<O>(
        &self,
        builder: &mut FunctionBuilder<'_>,
        alias_regions: &mut AliasRegions<O>,
        vmctx: ir::Value,
        succeeded: ir::Value,
    ) where
        O: GetPtrSize,
    {
        let trapped_block = builder.create_block();
        let continuation_block = builder.create_block();
        builder.set_cold_block(trapped_block);
        builder
            .ins()
            .brif(succeeded, continuation_block, &[], trapped_block, &[]);

        builder.seal_block(trapped_block);
        builder.seal_block(continuation_block);

        builder.switch_to_block(trapped_block);
        let sigs = BuiltinFunctionSignatures::new(self);
        let sig = sigs.host_signature(BuiltinFunctionIndex::raise());
        self.call_builtin(
            builder,
            alias_regions,
            vmctx,
            &[vmctx],
            BuiltinFunctionIndex::raise(),
            sig,
        );
        builder.ins().trap(TRAP_INTERNAL_ASSERT);

        builder.switch_to_block(continuation_block);
    }

    /// Helper to load the core `builtin` from `vmctx` and invoke it with
    /// `args`.
    fn call_builtin<O>(
        &self,
        builder: &mut FunctionBuilder<'_>,
        alias_regions: &mut AliasRegions<O>,
        vmctx: ir::Value,
        args: &[ir::Value],
        builtin: BuiltinFunctionIndex,
        sig: ir::Signature,
    ) -> ir::Inst
    where
        O: GetPtrSize,
    {
        // Builtins are stored in an array in all `VMContext`s. First load the
        // base pointer of the array...
        let array_addr = alias_regions
            .vmctx()
            .builtin_functions()
            .load(&mut builder.cursor(), vmctx);
        // ... and then load the entry in the array that corresponds to this
        // builtin.
        let func_addr = alias_regions
            .vmctx()
            .builtin_functions_array(builtin)
            .load(&mut builder.cursor(), array_addr);

        let sig = builder.func.import_signature(sig);
        self.call_indirect_host(builder, builtin, sig, func_addr, args)
    }

    pub fn isa(&self) -> &(dyn TargetIsa + 'static) {
        &*self.isa
    }

    pub fn tunables(&self) -> &Tunables {
        &self.tunables
    }

    fn debug_assert_enough_capacity_for_length(
        &self,
        builder: &mut FunctionBuilder,
        length: usize,
        capacity: ir::Value,
    ) {
        if !self.emit_debug_checks {
            return;
        }
        let enough_capacity = builder.ins().icmp_imm_s(
            ir::condcodes::IntCC::UnsignedGreaterThanOrEqual,
            capacity,
            ir::immediates::Imm64::new(length.try_into().unwrap()),
        );
        builder.ins().trapz(enough_capacity, TRAP_INTERNAL_ASSERT);
    }

    fn debug_assert_vmctx_kind<O>(
        &self,
        builder: &mut FunctionBuilder,
        alias_regions: &mut AliasRegions<O>,
        vmctx: ir::Value,
        expected_vmctx_magic: u32,
    ) where
        O: GetPtrSize,
    {
        if !self.emit_debug_checks {
            return;
        }
        // NB: a `VMComponentContext`'s `magic` field is deliberately read
        // through the `VMContext` accessor: both types keep `magic` at offset
        // zero, and this check is the one place that reads a vmctx's magic
        // without knowing which of the two it has.
        let magic = alias_regions
            .vmctx()
            .magic()
            .load(&mut builder.cursor(), vmctx);
        let is_expected_vmctx = builder.ins().icmp_imm_s(
            ir::condcodes::IntCC::Equal,
            magic,
            i64::from(expected_vmctx_magic),
        );
        builder.ins().trapz(is_expected_vmctx, TRAP_INTERNAL_ASSERT);
    }

    fn array_to_wasm_trampoline(
        &self,
        trampoline_key: FuncKey,
        callee_key: FuncKey,
        callee_sig: &WasmFuncType,
        symbol: &str,
        expected_vmctx_magic: u32,
        mut load_vm_store_context: impl FnMut(
            &mut AliasRegions<u8>,
            ir::Type,
            &mut FuncCursor<'_>,
            ir::Value,
        ) -> ir::Value,
    ) -> Result<CompiledFunctionBody, CompileError> {
        log::trace!("compiling array-to-wasm trampoline: {trampoline_key:?} = {symbol:?}");

        // Only ordinary core-function entries have this invariant. Component
        // and startup entries can use different store-context accessors. Ref
        // signatures require type/collector metadata and are not templates.
        let numeric_entry = if matches!(trampoline_key, FuncKey::ArrayToWasmTrampoline(..))
            && matches!(self.tunables.inlining, wasmtime_environ::Inlining::No)
            && !self.tunables.debug_guest && !self.tunables.debug_native
            && callee_sig.params().len() <= 128 && callee_sig.results().len() <= 16 {
            let numeric = |ty: &WasmValType| Some(match ty {
                WasmValType::I32 => 1, WasmValType::I64 => 2,
                WasmValType::F32 => 3, WasmValType::F64 => 4,
                WasmValType::V128 => 5, _ => return None,
            });
            (|| {
                let mut key=Vec::with_capacity(callee_sig.params().len()+1+callee_sig.results().len());
                for ty in callee_sig.params() { key.push(numeric(ty)?); }
                key.push(0);
                for ty in callee_sig.results() { key.push(numeric(ty)?); }
                Some(key)
            })()
        } else { None };
        if let Some(key) = &numeric_entry {
            let entries = self.numeric_entries.lock().unwrap();
            if let Some((_, template)) = entries.iter().find(|(k, _)| k == key) {
                if let Some(compiled) = template.numeric_entry_copy(callee_key) {
                    return Ok(CompiledFunctionBody {
                        code: box_dyn_any_compiled_function(compiled), needs_gc_heap: false,
                    });
                }
            }
        }
        let isa = &*self.isa;
        let pointer_type = isa.pointer_type();
        let mut alias_regions = AliasRegions::new(isa.pointer_bytes());
        let wasm_call_sig = wasm_call_signature(isa, callee_sig, &self.tunables);
        let array_call_sig = array_call_signature(isa);

        let mut compiler = self.function_compiler();
        compiler.cx.numeric_entry = numeric_entry.map(|key| (key, callee_key));
        let func = ir::Function::with_name_signature(key_to_name(trampoline_key), array_call_sig);
        let (mut builder, block0) = compiler.builder(func);

        let try_call_block = builder.create_block();
        builder.ins().jump(try_call_block, []);
        builder.switch_to_block(try_call_block);

        let (vmctx, caller_vmctx, values_vec_ptr, values_vec_len) = {
            let params = builder.func.dfg.block_params(block0);
            (params[0], params[1], params[2], params[3])
        };

        // Validate `values_vec_len` as a defense-in-depth measure to ensure
        // it's large enough. This should always be verified dynamically by the
        // runtime, but should this be mistaken we want to halt ASAP as opposed
        // to reading or writing beyond host-side buffers.
        let required_capacity = cmp::max(callee_sig.params().len(), callee_sig.results().len());
        let required_capacity = u32::try_from(required_capacity).unwrap();
        let enough_capacity = builder.ins().icmp_imm_u(
            ir::condcodes::IntCC::UnsignedGreaterThanOrEqual,
            values_vec_len,
            i64::from(required_capacity),
        );
        builder.ins().trapz(enough_capacity, TRAP_INTERNAL_ASSERT);

        // Load the actual arguments out of the array.
        let mut args = self.load_values_from_array(
            &mut alias_regions,
            callee_sig.params(),
            &mut builder,
            values_vec_ptr,
            values_vec_len,
        );
        args.insert(0, caller_vmctx);
        args.insert(0, vmctx);

        // Just before we enter Wasm, save our context information.
        //
        // Assert that we were really given a core Wasm vmctx, since that's
        // what we are assuming with our offsets below.
        self.debug_assert_vmctx_kind(
            &mut builder,
            &mut alias_regions,
            vmctx,
            expected_vmctx_magic,
        );
        let vm_store_ctx = load_vm_store_context(
            &mut alias_regions,
            pointer_type,
            &mut builder.cursor(),
            vmctx,
        );
        save_last_wasm_entry_context(
            &mut builder,
            pointer_type,
            &mut alias_regions,
            vm_store_ctx,
            try_call_block,
        );

        // Create the invocation of wasm, which is notably done with a
        // `try_call` with an exception handler that's used to handle traps.
        let normal_return = builder.create_block();
        let exceptional_return = builder.create_block();
        let normal_return_values = wasm_call_sig
            .returns
            .iter()
            .map(|ty| {
                builder
                    .func
                    .dfg
                    .append_block_param(normal_return, ty.value_type)
            })
            .collect::<Vec<_>>();

        // Then call the Wasm function with those arguments.
        let signature = builder.func.import_signature(wasm_call_sig.clone());
        let callee = {
            let (namespace, index) = callee_key.into_raw_parts();
            let name = ir::ExternalName::User(
                builder
                    .func
                    .declare_imported_user_function(ir::UserExternalName { namespace, index }),
            );
            builder.func.dfg.ext_funcs.push(ir::ExtFuncData {
                name,
                signature,
                colocated: true,
                patchable: false,
            })
        };

        let dfg = &mut builder.func.dfg;
        let exception_table = dfg.exception_tables.push(ir::ExceptionTableData::new(
            signature,
            ir::BlockCall::new(
                normal_return,
                (0..wasm_call_sig.returns.len())
                    .map(|i| ir::BlockArg::TryCallRet(i.try_into().unwrap())),
                &mut dfg.value_lists,
            ),
            [ir::ExceptionTableItem::Default(ir::BlockCall::new(
                exceptional_return,
                None,
                &mut dfg.value_lists,
            ))],
        ));
        builder.ins().try_call(callee, &args, exception_table);

        builder.seal_block(try_call_block);
        builder.seal_block(normal_return);
        builder.seal_block(exceptional_return);

        // On the normal return path store all the results in the array we were
        // provided and return "true" for "returned successfully".
        builder.switch_to_block(normal_return);
        self.store_values_to_array(
            &mut alias_regions,
            &mut builder,
            callee_sig.results(),
            &normal_return_values,
            values_vec_ptr,
            values_vec_len,
        );
        let true_return = builder.ins().iconst(ir::types::I8, 1);
        builder.ins().return_(&[true_return]);

        // On the exceptional return path just return "false" for "did not
        // succeed". Note that register restoration is part of the `try_call`
        // and handler implementation.
        builder.switch_to_block(exceptional_return);
        if cfg!(feature = "component-model") && self.tunables().concurrency_support {
            // NB: A trap unwinds over any fused adapter frames without running
            // their `exit-sync-call`s. That can leave
            // `VMStoreContext::current_thread` pointing at an old, invalid
            // `VMDeferredThread` inside an old, since-unwound stack
            // frame. Therefore, we must reset `current_thread` to avoid
            // potential use-after-free bugs.
            let forced = builder.ins().iconst(
                pointer_type,
                i64::try_from(wasmtime_environ::VM_LAZY_THREAD_FORCED).unwrap(),
            );
            alias_regions.vm_store_context().current_thread().store(
                &mut builder.cursor(),
                vm_store_ctx,
                forced,
            );
        }
        let false_return = builder.ins().iconst(ir::types::I8, 0);
        builder.ins().return_(&[false_return]);

        builder.finalize(self.isa().frontend_config());
        crate::alias_region::debug_assert_all_mem_insts_have_alias_regions(
            &compiler.cx.codegen_context.func,
        );

        Ok(CompiledFunctionBody {
            code: box_dyn_any_compiler_context(Some(compiler.cx)),
            needs_gc_heap: false,
        })
    }
}

struct FunctionCompiler<'a> {
    compiler: &'a Compiler,
    cx: Box<CompilerContext>,
}

impl FunctionCompiler<'_> {
    fn builder(&mut self, func: ir::Function) -> (FunctionBuilder<'_>, ir::Block) {
        self.cx.codegen_context.func = func;
        let mut builder = FunctionBuilder::new(
            &mut self.cx.codegen_context.func,
            self.cx.func_translator.context(),
        );
        builder.make_stack_map_alias_region(Box::new(AliasRegions::<u8>::stack_map_region));

        let block0 = builder.create_block();
        builder.append_block_params_for_function_params(block0);
        builder.switch_to_block(block0);
        builder.ensure_inserted_block();
        builder.seal_block(block0);
        (builder, block0)
    }

    fn finish(self, symbol: &str) -> Result<CompiledFunction, CompileError> {
        self.finish_with_info(None, symbol)
    }

    fn finish_with_info(
        mut self,
        body_and_tunables: Option<(&FunctionBody<'_>, &Tunables)>,
        symbol: &str,
    ) -> Result<CompiledFunction, CompileError> {
        // Many functions can wait for inlining when the templates reach their
        // limit. Do not record those.
        let template_job =
            self.cx.template_job.take().filter(|job| job.verify || job.templates.is_open());
        let context = &mut self.cx.codegen_context;
        let isa = &*self.compiler.isa;
        crate::func_environ::gc::object_addresses::recompute_object_addresses(
            isa.pointer_bytes(),
            &mut context.func,
        );
        context.func.params.record_block_emission =
            template_job.as_ref().is_some_and(|job| !job.verify);
        // Cached code has no template, and verification needs a real compile.
        let cache_ctx = match template_job {
            Some(_) => None,
            None => self.cx.incremental_cache_ctx.as_mut(),
        };

        // Run compilation, but don't propagate the error just yet. This'll
        // mutate `context` and the IR contained within (optionally) but it may
        // fail if the backend has a bug in it. Use `context` after this
        // finishes to optionally emit CLIF and then after that's done actually
        // propagate the error if one happened.
        let mut compiled_key = None;
        let slow_probe_started = std::time::Instant::now();
        let compilation_result =
            compile_maybe_cached(context, isa, cache_ctx, &mut compiled_key, self.compiler.profile_cache);
        // The counts belong to this request, not to the pool of contexts.
        let block_profile = context.func.params.block_profile.take();
        context.func.params.record_block_emission = false;
        // Offscript: `OFFSCRIPT_SLOW_COMPILE_MS=N` reports each function
        // whose compile takes at least N ms (and writes its optimized CLIF
        // under `OFFSCRIPT_SLOW_COMPILE_DIR`), to find compile-time cliffs.
        static SLOW_COMPILE_MS: std::sync::OnceLock<Option<u128>> = std::sync::OnceLock::new();
        if let Some(limit) = *SLOW_COMPILE_MS.get_or_init(|| std::env::var("OFFSCRIPT_SLOW_COMPILE_MS").ok().and_then(|v| v.parse::<u128>().ok())) {
            let elapsed = slow_probe_started.elapsed().as_millis();
            if elapsed >= limit {
                let blocks = context.func.layout.blocks().count();
                let insts: usize = context.func.layout.blocks().map(|b| context.func.layout.block_insts(b).count()).sum();
                eprintln!("OFFSCRIPT_SLOW_COMPILE {symbol} ms={elapsed} blocks={blocks} insts={insts} values={}", context.func.dfg.num_values());
                if let Ok(dir) = std::env::var("OFFSCRIPT_SLOW_COMPILE_DIR") {
                    use std::io::Write;
                    let name = format!("{}-{}ms.clif", symbol.replace(":", "-").replace("/", "_"), elapsed);
                    if let Ok(mut output) = std::fs::File::create(std::path::Path::new(&dir).join(name)) {
                        let _ = write!(output, "{}", context.func.display());
                    }
                }
            }
        }

        if let Some(path) = &self.compiler.clif_dir {
            use std::io::Write;

            let mut path = path.join(symbol.replace(":", "-"));
            path.set_extension("clif");

            let mut output = std::fs::File::create(path).unwrap();
            write!(
                output,
                ";; Intermediate Representation of function <{symbol}>:\n",
            )
            .unwrap();
            write!(output, "{}", context.func.display()).unwrap();
        }

        let mut compiled_code = compilation_result?;
        if let Some(job) = &template_job {
            if !job.verify {
                job.templates.record(
                    job.slot,
                    body_and_tunables.map_or(0..0, |(body, _)| body.range()),
                    &context.func.params,
                    job.needs_gc_heap,
                    compiled_code.buffer.take_block_emission().as_ref(),
                );
            }
        }
        if let Some(expected) = self.cx.verify_pretranslation.take() {
            assert!(expected.0 == compiled_code, "pretranslation cache verification: {symbol}");
            assert_eq!(expected.1.as_slice(), context.func.params.user_named_funcs().values().as_slice(), "pretranslation relocation verification: {symbol}");
        }
        if let Some((key, needs_gc_heap)) = self.cx.pretranslation.take() {
            if let Some(compiled_key) = compiled_key {
                let _timer = Timer::new(self.compiler.profile_cache, &stats::PRE_STORE_NS);
                let entry = PretranslationEntryRef { magic: *b"FSWASM1\0", compiled_key, names: context.func.params.user_named_funcs().values().as_slice(), needs_gc_heap, base_srcloc_delta: if context.func.params.base_srcloc().is_default() { None } else { Some(context.func.params.base_srcloc().bits().checked_sub(u32::try_from(body_and_tunables.unwrap().0.range().start).unwrap()).expect("function source location precedes body")) }, reloc_funcs: &self.cx.pretranslation_reloc_funcs };
                if let Ok(bytes) = postcard::to_allocvec(&entry) {
                    self.compiler.cache_store.as_ref().unwrap().insert(&key, bytes);
                }
            }
        }


        let _materialize_timer = Timer::new(self.compiler.profile_cache, &stats::MATERIALIZE_NS);
        // Give wasm functions, user defined code, a "preferred" alignment
        // instead of the minimum alignment as this can help perf in niche
        // situations.
        let preferred_alignment = if body_and_tunables.is_some() {
            self.compiler.isa.function_alignment().preferred
        } else {
            1
        };

        let alignment = compiled_code.buffer.min_alignment.max(preferred_alignment);
        // Finish readers of the code buffer before transferring it to Wasmtime.
        // Cloning it duplicates the machine code, relocations, stack maps and
        // exception metadata for every function, only to drop the original.
        let unwind = if isa.flags().unwind_info() {
            compiled_code
                .create_unwind_info(isa)
                .map_err(|error| CompileError::Codegen(pretty_error(&context.func, error)))?
        } else {
            None
        };
        let debug_native = body_and_tunables.is_some_and(|(_, t)| t.debug_native);
        // DWARF debugging needs CFA-based unwind information even on Windows.
        let cfa_unwind = if debug_native && !matches!(unwind.as_ref(), Some(UnwindInfo::SystemV(_))) {
            compiled_code
                .create_unwind_info_of_kind(isa, UnwindInfoKind::SystemV)
                .map_err(|error| CompileError::Codegen(pretty_error(&context.func, error)))?
        } else {
            None
        };
        let mut compiled_function = CompiledFunction::new(
            compiled_code.buffer,
            context.func.params.user_named_funcs().clone(),
            alignment,
        );

        if let Some((body, tunables)) = body_and_tunables {
            let data = body.get_binary_reader();
            let offset = data.original_position();
            let len = data.bytes_remaining();
            compiled_function.set_address_map(
                offset.try_into().unwrap(),
                len.try_into().unwrap(),
                tunables.generate_address_map,
            );
        }

        if let Some(unwind_info) = unwind {
            compiled_function.set_unwind_info(unwind_info);
        }

        if let Some(builder) = self.cx.debug_slot_descriptor.take() {
            compiled_function.debug_slot_descriptor = Some(builder);
        }

        if debug_native {
            compiled_function.set_value_labels_ranges(compiled_code.value_labels_ranges);
            if let Some(UnwindInfo::SystemV(cfa_unwind_info)) = cfa_unwind {
                compiled_function.set_cfa_unwind_info(cfa_unwind_info);
            }
        }

        if let Some(job) = &template_job {
            if job.verify {
                self.compiler.verify_replay(
                    job,
                    block_profile.as_ref(),
                    body_and_tunables.map(|(body, _)| body),
                    &compiled_function,
                    symbol,
                )?;
            }
        }

        // Relocation bookkeeping belongs to this request, not to the pool.
        self.cx.pretranslation_reloc_funcs = Vec::new();
        self.compiler.contexts.lock().unwrap().push(self.cx);

        Ok(compiled_function)
    }
}

/// Convert from Cranelift's representation of a stack map to Wasmtime's
/// compiler-agnostic representation.
///
/// Here `section` is the wasmtime data section being created and `range` is the
/// range of the function being added. The `clif_stack_maps` entry is the raw
/// listing of stack maps from Cranelift.
fn clif_to_env_stack_maps(
    section: &mut StackMapSection,
    range: Range<u64>,
    clif_stack_maps: &[(CodeOffset, u32, ir::UserStackMap)],
) {
    for (offset, frame_size, stack_map) in clif_stack_maps {
        let mut frame_offsets = Vec::new();
        for (ty, frame_offset) in stack_map.entries() {
            assert_eq!(ty, ir::types::I32);
            frame_offsets.push(frame_offset);
        }
        let code_offset = range.start + u64::from(*offset);
        assert!(code_offset < range.end);
        section.push(code_offset, *frame_size, frame_offsets.into_iter());
    }
}

/// Convert from Cranelift's representation of exception handler
/// metadata to Wasmtime's compiler-agnostic representation.
///
/// Here `builder` is the wasmtime-unwinder exception section being
/// created and `range` is the range of the function being added. The
/// `call_sites` iterator is the raw iterator over callsite metadata
/// (including exception handlers) from Cranelift.
fn clif_to_env_exception_tables<'a>(
    builder: &mut ExceptionTableBuilder,
    range: Range<u64>,
    call_sites: impl Iterator<Item = MachCallSiteItem<'a>>,
) -> Result<()> {
    builder.add_func(CodeOffset::try_from(range.start).unwrap(), call_sites)
}

/// Convert from Cranelift's representation of frame state slots and
/// debug tags to Wasmtime's serialized metadata.
fn clif_to_env_frame_tables<'a>(
    builder: &mut FrameTableBuilder,
    range: Range<u64>,
    tag_sites: impl Iterator<Item = MachBufferDebugTagList<'a>>,
    frame_layout: &MachBufferFrameLayout,
    frame_descriptors: &HashMap<FuncKey, Vec<u8>>,
) -> Result<()> {
    let mut frame_descriptor_indices = HashMap::new();
    for tag_site in tag_sites {
        // Split into frames; each has three debug tags.
        let mut frames = vec![];
        for frame_tags in tag_site.tags.chunks_exact(3) {
            let &[
                ir::DebugTag::StackSlot(slot),
                ir::DebugTag::User(wasm_pc_raw),
                ir::DebugTag::User(stack_shape),
            ] = frame_tags
            else {
                panic!("Invalid tags");
            };

            let func_key = frame_layout.stackslots[slot]
                .key
                .expect("Key must be present on stackslot used as state slot")
                .bits();
            let func_key = FuncKey::from_raw_u64(func_key);
            let frame_descriptor = *frame_descriptor_indices.entry(slot).or_insert_with(|| {
                let slot_to_fp_offset =
                    frame_layout.frame_to_fp_offset - frame_layout.stackslots[slot].offset;
                let descriptor = frame_descriptors
                    .get(&func_key)
                    .expect("frame descriptor not present for FuncKey");
                builder.add_frame_descriptor(slot_to_fp_offset, &descriptor)
            });

            frames.push((
                ModulePC::new(wasm_pc_raw),
                frame_descriptor,
                FrameStackShape::from_raw(stack_shape),
            ));
        }

        let native_pc_in_code_section = u32::try_from(range.start)
            .unwrap()
            .checked_add(tag_site.offset)
            .unwrap();
        let pos = match tag_site.pos {
            MachDebugTagPos::Post => FrameInstPos::Post,
            MachDebugTagPos::Pre => FrameInstPos::Pre,
        };
        builder.add_program_point(native_pc_in_code_section, pos, &frames);
    }

    Ok(())
}

/// Convert from Cranelift's representation of breakpoint patches to
/// Wasmtime's serialized metadata.
fn clif_to_env_breakpoints(
    range: Range<u64>,
    breakpoint_patches: impl Iterator<Item = (ModulePC, Range<u32>)>,
    patch_table: &mut Vec<(ModulePC, Range<u32>)>,
) -> Result<()> {
    patch_table.extend(breakpoint_patches.map(|(wasm_pc, offset_range)| {
        let start = offset_range.start + u32::try_from(range.start).unwrap();
        let end = offset_range.end + u32::try_from(range.start).unwrap();
        (wasm_pc, start..end)
    }));
    Ok(())
}

fn save_last_wasm_entry_context<O>(
    builder: &mut FunctionBuilder,
    pointer_type: ir::Type,
    alias_regions: &mut AliasRegions<O>,
    vm_store_context: ir::Value,
    block: ir::Block,
) where
    O: GetPtrSize,
{
    // Save the current fp/sp of the entry trampoline into the `VMStoreContext`.
    let fp = builder.ins().get_frame_pointer(pointer_type);
    alias_regions.vm_store_context().last_wasm_entry_fp().store(
        &mut builder.cursor(),
        vm_store_context,
        fp,
    );
    let sp = builder.ins().get_stack_pointer(pointer_type);
    alias_regions.vm_store_context().last_wasm_entry_sp().store(
        &mut builder.cursor(),
        vm_store_context,
        sp,
    );

    // Also save the address of this function's exception handler. This is used
    // as a resumption point for traps, for example.
    let trap_handler = builder
        .ins()
        .get_exception_handler_address(pointer_type, block, 0);
    alias_regions
        .vm_store_context()
        .last_wasm_entry_trap_handler()
        .store(&mut builder.cursor(), vm_store_context, trap_handler);
}

fn save_last_wasm_exit_fp_and_pc<O>(
    builder: &mut FunctionBuilder,
    pointer_type: ir::Type,
    alias_regions: &mut AliasRegions<O>,
    limits: Value,
) where
    O: GetPtrSize,
{
    // Save the trampoline FP to the limits. Exception unwind needs
    // this so that it can know the SP (bottom of frame) for the very
    // last Wasm frame.
    let trampoline_fp = builder.ins().get_frame_pointer(pointer_type);
    alias_regions
        .vm_store_context()
        .last_wasm_exit_trampoline_fp()
        .store(&mut builder.cursor(), limits, trampoline_fp);

    // Finally save the Wasm return address to the limits.
    let wasm_pc = builder.ins().get_return_address(pointer_type);
    alias_regions.vm_store_context().last_wasm_exit_pc().store(
        &mut builder.cursor(),
        limits,
        wasm_pc,
    );
}

fn key_to_name(key: FuncKey) -> ir::UserFuncName {
    let (namespace, index) = key.into_raw_parts();
    ir::UserFuncName::User(ir::UserExternalName { namespace, index })
}
