//! Wasm compilation orchestration.
//!
//! It works roughly like this:
//!
//! * We walk over the Wasm module/component and make a list of all the things
//!   we need to compile. This is a `CompileInputs`.
//!
//! * The `CompileInputs::compile` method compiles each of these in parallel,
//!   producing a `UnlinkedCompileOutputs`. This is an unlinked set of compiled
//!   functions, bucketed by type of function.
//!
//! * The `UnlinkedCompileOutputs::pre_link` method re-arranges the compiled
//!   functions into a flat list. This is the order we will place them within
//!   the ELF file, so we must also keep track of all the functions' indices
//!   within this list, because we will need them for resolving
//!   relocations. These indices are kept track of in the resulting
//!   `FunctionIndices`.
//!
//! * The `FunctionIndices::link_and_append_code` method appends the functions
//!   to the given ELF file and resolves relocations. It produces an `Artifacts`
//!   which contains the data needed at runtime to find and call Wasm
//!   functions. It is up to the caller to serialize the relevant parts of the
//!   `Artifacts` into the ELF file.

use crate::Engine;
use crate::hash_map::HashMap;
use crate::hash_set::HashSet;
use crate::prelude::*;
use std::{any::Any, borrow::Cow, mem, ops::Range};
use wasmtime_environ::{
    Abi, CompiledFunctionBody, CompiledFunctionsTable, CompiledFunctionsTableBuilder,
    CompiledModuleInfo, Compiler, DefinedFuncIndex, EntityIndex, FilePos, FinishedObject, FuncIndex,
    FuncKey, FunctionBodyData, Inlining, InliningCompiler, ModuleEnvironment, ModuleTranslation,
    ModuleTypes, ModuleTypesBuilder, ObjectKind, PrimaryMap, StaticModuleIndex, Tunables,
    graphs::{EntityGraph, Graph, StronglyConnectedComponents},
};
#[cfg(feature = "component-model")]
use wasmtime_environ::{WasmChecksum, component::Translator};

mod stratify;

mod code_builder;
pub use self::code_builder::{CodeBuilder, CodeHint, HashedEngineCompileEnv};

#[cfg(feature = "runtime")]
mod runtime;

#[cfg(all(feature = "cranelift", feature = "runtime"))]
mod training;
#[cfg(all(feature = "cranelift", feature = "runtime"))]
pub use training::{OffscriptRecording, OffscriptTrainer};

/// Offscript: where the constants for type indices come from
/// (`Module::fixed_type_ids`).
pub(crate) struct TypeIds<'a> {
    /// The engine that will load the module.
    pub engine: &'a Engine,
    /// Whether to choose indices for types that have none yet.
    pub assign: bool,
    /// Keeps the indices until the module that has them is loaded.
    #[cfg(feature = "runtime")]
    pub held: core::cell::Cell<Option<crate::type_registry::OffscriptTypeIds>>,
}

impl<'a> TypeIds<'a> {
    pub fn new(engine: &'a Engine, assign: bool) -> Self {
        TypeIds {
            engine,
            assign,
            #[cfg(feature = "runtime")]
            held: Default::default(),
        }
    }
}

/// Converts an input binary-encoded WebAssembly module to compilation
/// artifacts and type information.
///
/// This is where compilation actually happens of WebAssembly modules and
/// translation/parsing/validation of the binary input occurs. The binary
/// artifact represented in the `MmapVec` returned here is an in-memory ELF
/// file in an owned area of virtual linear memory where permissions (such
/// as the executable bit) can be applied.
///
/// Additionally compilation returns an `Option` here which is always
/// `Some`, notably compiled metadata about the module in addition to the
/// type information found within.
pub(crate) fn build_module_artifacts<T: FinishedObject>(
    engine: &Engine,
    wasm: &[u8],
    dwarf_package: Option<&[u8]>,
    obj_state: &T::State,
    quick: bool,
    code_limit:Option<(usize,usize)>,
    author_gc: bool,
    block_profiles: Option<std::sync::Arc<wasmtime_environ::BlockProfiles>>,
    type_ids: &TypeIds<'_>,
    #[cfg(feature = "stack-switching")]
    owned_continuations: bool,
) -> Result<(
    T,
    Option<(CompiledModuleInfo, CompiledFunctionsTable, ModuleTypes)>,
)> {
    // Offscript: `CodeBuilder::offscript_quick`.
    ensure!(!author_gc || (code_limit.is_some() && matches!(engine.get_collector(), Some(crate::Collector::Copying | crate::Collector::MarkCompact | crate::Collector::Generational)) && wasmtime_environ::copying::HEADER_SIZE==12 && wasmtime_environ::copying::ALIGN==8),"author GC requires bounded compilation with Offscript's tracing collectors");
    #[cfg(feature = "stack-switching")]
    if owned_continuations { validate_owned_adapter(wasm)?; }
    // The public limit setter may follow the private opt-in. It can lower
    // these ceilings, but must not raise the trusted adapter's hard bounds.
    #[cfg(feature = "stack-switching")]
    let code_limit = if owned_continuations {
        let (function, module) = code_limit.context("private continuations require bounded compilation")?;
        Some((function.min(256 << 10), module.min(1 << 20)))
    } else { code_limit };
    let quick = quick && engine.offscript_has_quick_compiler();
    #[cfg(feature = "stack-switching")]
    let compiler = if owned_continuations {
        ensure!(code_limit.is_some(), "private continuations require bounded compilation");
        engine.try_owned_continuation_compiler()?
    } else { engine.try_compiler_for(quick)? };
    #[cfg(not(feature = "stack-switching"))]
    let compiler = engine.try_compiler_for(quick)?;
    ensure!(code_limit.is_none() || compiler.supports_offscript_code_limits(),"compiler does not support bounded native code emission");
    let tunables = engine.tunables();

    #[cfg(feature = "cranelift-timing")]
    let timings = std::env::var_os("OFFSCRIPT_WASM_PHASES")
        .map(|_| std::time::Instant::now());
    // First a `ModuleEnvironment` is created which records type information
    // about the wasm module. This is where the WebAssembly is parsed and
    // validated. Afterwards `types` will have all the type information for
    // this module.
    let mut parser = wasmparser::Parser::new(0);
    let features = engine.features();
    #[cfg(feature = "stack-switching")]
    let features = if owned_continuations {features | wasmparser::WasmFeatures::STACK_SWITCHING} else {features};
    let mut validator = wasmparser::Validator::new_with_features(features);
    parser.set_features(*validator.features());
    let mut types = ModuleTypesBuilder::new(&validator);
    let mut translation = ModuleEnvironment::new(
        tunables,
        &mut validator,
        &mut types,
        StaticModuleIndex::from_u32(0),
    )
    .translate(parser, wasm)
    .context("failed to parse WebAssembly module")?;
    types.offscript_author_gc(author_gc);
    // Infer effects on the parsed core module; ordinary function validation
    // must still succeed before exposing it. Instrumented code and DRC's reentrant
    // drop barriers do not satisfy the operator-level proof.
    if compiler.supports_non_collecting_calls() && tunables.offscript_non_collecting_calls && !tunables.consume_fuel && !tunables.debug_guest && !engine.config().wmemcheck
        && matches!(tunables.collector, Some(wasmtime_environ::Collector::Copying | wasmtime_environ::Collector::MarkCompact | wasmtime_environ::Collector::Generational))
    {
        let mut unchecked = wasmtime_environ::non_collecting_work(wasm)?;
        for (index, function) in translation.module.functions.iter_mut() {
            function.non_collecting = unchecked.get(index.as_u32() as usize).is_some_and(|work| work.is_some());
        }
        // Offscript: functions that run boundedly omit their entry epoch check
        // as well (`bounded_entry_functions`), exported ones included with
        // `Config::offscript_light_entries`, which also omits the stack check
        // of functions with bounded frames (`bounded_stack_functions`). They
        // share the gate of the effect analysis above: fuel and debugging keep
        // their instrumentation everywhere.
        // OFFSCRIPT_BOUNDED_ENTRY=0 and OFFSCRIPT_BOUNDED_STACK=0 disable them
        // (experiment hooks: the settings are not part of the engine's or
        // module's cache keys).
        let enabled = |name: &str| std::env::var_os(name).is_none_or(|value| value != "0");
        let light = engine.config().light_entries;
        let bounded_entry = tunables.epoch_interruption && enabled("OFFSCRIPT_BOUNDED_ENTRY");
        let bounded_stack = light && enabled("OFFSCRIPT_BOUNDED_STACK");
        if bounded_entry || bounded_stack {
            use wasmtime_environ::EntryRole;
            let module = &translation.module;
            // Without light entries, every entry from the host checks: the
            // exports, and any escaping function unless only exports have
            // host entries (`cont.new` uses them too).
            let exports_only = engine.config().host_entries_for_exports_only;
            #[cfg(feature = "stack-switching")]
            let exports_only = exports_only && !owned_continuations;
            let mut roles: Vec<EntryRole> = module
                .functions
                .iter()
                .map(|(index, function)| {
                    if module.is_imported_function(index) {
                        EntryRole::Import
                    } else if translation.start_func == Some(index) {
                        EntryRole::Checked
                    } else if function.is_escaping() {
                        if light || exports_only { EntryRole::Escaping } else { EntryRole::Checked }
                    } else {
                        EntryRole::Internal
                    }
                })
                .collect();
            for entity in module.exports.values() {
                if let EntityIndex::Function(index) = entity {
                    let role = &mut roles[index.as_u32() as usize];
                    *role = match *role {
                        EntryRole::Import | EntryRole::Checked => *role,
                        _ if light => EntryRole::Escaping,
                        _ => EntryRole::Checked,
                    };
                }
            }
            // Unless the module promises otherwise, another one can reference
            // what it exports.
            let promises = light && bounded_entry && translation.direct_exports;
            // `ModuleEnvironment` counts declared elements as references. The
            // import would then refuse a function it can call.
            let declares = module.functions.iter().any(|(index, function)| {
                module.is_imported_function(index) && !function.direct_only
            });
            if promises || declares {
                let mut referenced = wasmtime_environ::referenced_functions(wasm, roles.len())?;
                for entity in module.exports.values() {
                    if let EntityIndex::Function(index) = entity
                        && module.is_imported_function(*index)
                    {
                        referenced[index.as_u32() as usize] = true;
                    }
                }
                for (index, function) in translation.module.functions.iter_mut() {
                    let index = index.as_u32() as usize;
                    if referenced[index] {
                        continue;
                    }
                    if roles[index] == EntryRole::Import {
                        function.direct_only = true;
                    } else if promises && roles[index] == EntryRole::Escaping {
                        roles[index] = EntryRole::Exported;
                    }
                }
            }
            unchecked.resize(roles.len(), None);
            if bounded_entry {
                let bounded = wasmtime_environ::bounded_entry_functions(wasm, &roles, &unchecked)?;
                for (index, function) in translation.module.functions.iter_mut() {
                    let entry = bounded[index.as_u32() as usize];
                    function.bounded_entry = entry != wasmtime_environ::Entry::Checked;
                    // Imports keep what `ModuleEnvironment` found.
                    function.direct_only |= entry == wasmtime_environ::Entry::DirectOnly;
                }
            }
            if bounded_stack {
                let known: Vec<bool> = unchecked.iter().map(|work| work.is_some()).collect();
                let bounded = wasmtime_environ::bounded_stack_functions(wasm, &roles, &known)?;
                for (index, function) in translation.module.functions.iter_mut() {
                    function.bounded_stack = bounded[index.as_u32() as usize];
                }
            }
        }
    }
    // Offscript shared adapters snapshot an internal dispatch channel on
    // entry. StoreHookState prevents epoch/call hooks from reentering or
    // collecting. Guest-debug hooks and unproven collector prologues cannot
    // honor that ABI; the source compiler can use ordinary unshared entries.
    if tunables.debug_guest || !matches!(tunables.collector, Some(wasmtime_environ::Collector::Copying | wasmtime_environ::Collector::MarkCompact | wasmtime_environ::Collector::Generational)) {
        let mut parser = wasmparser::Parser::new(0);
        parser.set_features(wasmparser::WasmFeatures::all());
        for payload in parser.parse_all(wasm) {
            if let wasmparser::Payload::CustomSection(section) = payload? {
                if section.name() == "offscript.non-reentrant-entries.v1" {
                    bail!("configuration cannot honor the Offscript non-reentrant entry ABI; disable scalar call-argument optimization");
                }
            }
        }
    }
    prepare_translation(engine, compiler, &mut translation, &mut types);
    // The indices are those of the registry now, so nothing may keep the code
    // for an engine that has others: the global cache can.
    #[cfg(feature = "cache")]
    let cached = engine.cache().is_some();
    #[cfg(not(feature = "cache"))]
    let cached = false;
    #[cfg(feature = "runtime")]
    if !author_gc && code_limit.is_none() && !cached {
        let (ids, held) = type_ids
            .engine
            .offscript_type_ids(types.module_types(), type_ids.assign)?;
        translation.module.fixed_type_ids = ids;
        type_ids.held.set(held);
    }
    #[cfg(not(feature = "runtime"))]
    let _ = (type_ids, cached);
    infer_preserve_all_functions(engine, compiler, &mut translation, &types)?;
    translation.pretranslation_inlining = code_limit.is_none() && !quick && tunables.inlining != Inlining::No;
    translation.block_profiles = block_profiles;
    if code_limit.is_none() {
        offscript_link_imports(engine, compiler, &mut translation, &types);
    }
    // Offscript: tiering compiles many small modules with the same engine,
    // and most of their trampolines are the same. The quick compiler is a
    // separate `Compiler`, so it never shares code with the ordinary one.
    // Engines without an Offscript setting would rarely profit from retaining
    // trampolines.
    if (translation.block_profiles.is_some() || engine.config().host_entries_for_exports_only)
        && code_limit.is_none()
    {
        compiler.reuse_trampolines();
    }
    let functions = mem::take(&mut translation.function_body_inputs);

    let host_entries = engine.config().host_entries_for_exports_only;
    #[cfg(feature = "stack-switching")]
    let host_entries = host_entries && !owned_continuations;
    let compile_inputs = CompileInputs::for_module(
        &types,
        &translation,
        functions,
        // cont.new enters its target through an array-call trampoline,
        // including private, non-exported entry functions.
        host_entries,
        code_limit.is_some() || quick || tunables.inlining == Inlining::No,
    );
    #[cfg(feature = "cranelift-timing")]
    let timings = wasm_phase(timings, "module-decode-and-prepare");
    let unlinked_compile_outputs = compile_inputs.compile(engine, compiler, quick, &types,code_limit)?;
    #[cfg(feature = "cranelift-timing")]
    let timings = wasm_phase(timings, "function-compilation");
    let PreLinkOutput {
        needs_gc_heap,
        compiled_funcs,
        indices,
    } = unlinked_compile_outputs.pre_link();
    translation.module.needs_gc_heap |= needs_gc_heap;

    // Emplace all compiled functions into the object file with any other
    // sections associated with code as well.
    let mut object = compiler.object(ObjectKind::Module)?;
    // Insert `Engine` and type-level information into the compiled
    // artifact so if this module is deserialized later it contains all
    // information necessary.
    //
    // Note that `append_compiler_info` and `append_types` here in theory
    // can both be skipped if this module will never get serialized.
    // They're only used during deserialization and not during runtime for
    // the module itself. Currently there's no need for that, however, so
    // it's left as an exercise for later.
    engine.append_compiler_info(&mut object)?;
    engine.append_bti(&mut object);

    let (mut object, compilation_artifacts) = indices.link_and_append_code(
        object,
        engine,
        compiler,
        compiled_funcs,
        std::iter::once(translation).collect(),
        dwarf_package,
        code_limit.map(|(_,total)|total),
    )?;

    if tunables.debug_guest {
        object.append_wasm_bytecode(std::iter::once(wasm));
    }

    let (mut info, mut index) = compilation_artifacts.unwrap_as_module_info();
    let types = types.finish();
    // Preserve postcard locations for big-endian targets, including cross compilation.
    if compiler.triple().endianness().unwrap() == target_lexicon::Endianness::Little {
        object.serialize_module_info(&mut info, &mut index, &types);
    } else {
        object.serialize_info(&(&info, &index, &types));
    }
    let result = T::finish_object(object, obj_state)?;

    compiler.release_caches();

    #[cfg(feature = "cranelift-timing")]
    wasm_phase(timings, "native-link");
    Ok((result, Some((info, index, types))))
}

#[cfg(feature = "cranelift-timing")]
fn wasm_phase(started: Option<std::time::Instant>, name: &str) -> Option<std::time::Instant> {
    started.map(|start| {
        eprintln!("offscript-wasm-phase {name} ns={}", start.elapsed().as_nanos());
        std::time::Instant::now()
    })
}

/// Performs the compilation phase for a component, translating and
/// validating the provided wasm binary to machine code.
///
/// This method will compile all nested core wasm binaries in addition to
/// any necessary extra functions required for operation with components.
/// The output artifact here is the serialized object file contained within
/// an owned mmap along with metadata about the compilation itself.
#[cfg(feature = "component-model")]
pub(crate) fn build_component_artifacts<T: FinishedObject>(
    engine: &Engine,
    binary: &[u8],
    _dwarf_package: Option<&[u8]>,
    unsafe_intrinsics_import: Option<&str>,
    obj_state: &T::State,
) -> Result<(T, Option<wasmtime_environ::component::ComponentArtifacts>)> {
    use wasmtime_environ::ScopeVec;
    use wasmtime_environ::component::{
        CompiledComponentInfo, ComponentArtifacts, ComponentTypesBuilder,
    };

    let compiler = engine.try_compiler()?;
    let tunables = engine.tunables();

    let scope = ScopeVec::new();
    let mut validator = wasmparser::Validator::new_with_features(engine.features());
    let mut types = ComponentTypesBuilder::new(&validator);
    let mut translator = Translator::new(tunables, &mut validator, &mut types, &scope);
    if let Some(name) = unsafe_intrinsics_import {
        translator.expose_unsafe_intrinsics(name);
    }
    let (component, mut module_translations) = translator
        .translate(binary)
        .context("failed to parse WebAssembly module")?;

    for (_, translation) in module_translations.iter_mut() {
        prepare_translation(
            engine,
            compiler,
            translation,
            types.module_types_builder_mut(),
        );
    }

    let compile_inputs = CompileInputs::for_component(
        engine,
        &types,
        &component,
        module_translations.iter_mut().map(|(i, translation)| {
            let functions = mem::take(&mut translation.function_body_inputs);
            (i, &*translation, functions)
        }),
    );
    let unlinked_compile_outputs =
        compile_inputs.compile(&engine, compiler, false, types.module_types_builder(),None)?;

    let PreLinkOutput {
        needs_gc_heap,
        compiled_funcs,
        indices,
    } = unlinked_compile_outputs.pre_link();
    for (_, t) in &mut module_translations {
        t.module.needs_gc_heap |= needs_gc_heap
    }

    // Collect bytecode slices here before moving `module_translations` below.
    let module_wasms = if tunables.debug_guest {
        module_translations
            .values()
            .map(|t| t.wasm)
            .collect::<Vec<_>>()
    } else {
        vec![]
    };

    let mut object = compiler.object(ObjectKind::Component)?;
    engine.append_compiler_info(&mut object)?;
    engine.append_bti(&mut object);

    let (mut object, compilation_artifacts) = indices.link_and_append_code(
        object,
        engine,
        compiler,
        compiled_funcs,
        module_translations,
        None, // TODO: Support dwarf packages for components.
        None,
    )?;

    if tunables.debug_guest {
        object.append_wasm_bytecode(module_wasms);
    }

    let (types, ty) = types.finish(&component.component);

    let info = CompiledComponentInfo {
        component: component.component,
    };
    let artifacts = ComponentArtifacts {
        info,
        table: compilation_artifacts.table,
        ty,
        types,
        static_modules: compilation_artifacts.modules,
        checksum: WasmChecksum::from_binary(binary, tunables.recording),
    };
    object.serialize_info(&artifacts);

    compiler.release_caches();

    let result = T::finish_object(object, obj_state)?;
    Ok((result, Some(artifacts)))
}

fn prepare_translation(
    engine: &Engine,
    compiler: &dyn Compiler,
    translation: &mut ModuleTranslation<'_>,
    types: &mut ModuleTypesBuilder,
) {
    // If configured attempt to use static memory initialization
    // which can either at runtime be implemented as a single memcpy
    // to initialize memory or otherwise enabling
    // virtual-memory-tricks such as mmap'ing from a file to get
    // copy-on-write.
    let align = compiler.page_size_align();
    let max_always_allowed = engine.config().memory_guaranteed_dense_image_size;
    translation.finalize_memory_init(engine.tunables(), align, max_always_allowed, types);

    // Attempt to convert table initializer segments to FuncTable
    // representation where possible, to enable table lazy init.
    translation.finalize_table_init(engine.tunables(), types);
}

fn offscript_preserve_all_cold() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OFFSCRIPT_PRESERVE_ALL_COLD").as_deref() != Ok("0"))
}

/// Offscript: identify unescaped internal cold Wasm helpers that can be
/// compiled with `CallConv::PreserveAll` so direct calls to them preserve
/// caller registers.
fn infer_preserve_all_functions(
    engine: &Engine,
    compiler: &dyn Compiler,
    translation: &mut ModuleTranslation<'_>,
    types: &ModuleTypesBuilder,
) -> Result<()> {
    use wasmparser::Operator as O;
    use wasmtime_environ::{WasmHeapTopType, WasmValType};

    let tunables = engine.tunables();
    if !compiler.supports_preserve_all_cold_helpers()
        || tunables.consume_fuel
        || tunables.debug_guest
        || tunables.debug_native
        || engine.config().wmemcheck
        || !offscript_preserve_all_cold()
    {
        return Ok(());
    }

    let module = &translation.module;
    let total = module.functions.len();
    let num_imports = module.num_imported_funcs;
    if total <= num_imports {
        return Ok(());
    }

    let mut eligible = vec![false; total];
    for def_idx in module.defined_func_indices() {
        let func_idx = module.func_index(def_idx);
        let idx = func_idx.as_u32() as usize;
        let func = &module.functions[func_idx];
        if func.is_escaping() || translation.start_func == Some(func_idx) {
            continue;
        }
        let ty = func.signature.unwrap_module_type_index();
        let wasm_ty = types[ty].unwrap_func();
        // `PreserveAll` supports at most one register-carried return value and
        // no `i128` (`contref`) params/results.
        let has_cont = |t: &WasmValType| {
            matches!(t, WasmValType::Ref(r) if r.heap_type.top() == WasmHeapTopType::Cont)
        };
        if wasm_ty.results().len() <= 1
            && !wasm_ty.params().iter().any(has_cont)
            && !wasm_ty.results().iter().any(has_cont)
        {
            eligible[idx] = true;
        }
    }
    for entity in module.exports.values() {
        if let EntityIndex::Function(func_idx) = *entity {
            if let Some(slot) = eligible.get_mut(func_idx.as_u32() as usize) {
                *slot = false;
            }
        }
    }

    enum Frame {
        If {
            then_cold: bool,
            else_cold: bool,
            in_else: bool,
            extra_cold: usize,
        },
        Block {
            has_hot_exit: bool,
            has_cold_exit: bool,
            fallthrough: bool,
            extra_cold: usize,
        },
        Other {
            extra_cold: usize,
        },
    }

    impl Frame {
        fn extra_cold_mut(&mut self) -> &mut usize {
            match self {
                Frame::If { extra_cold, .. }
                | Frame::Block { extra_cold, .. }
                | Frame::Other { extra_cold } => extra_cold,
            }
        }
        fn set_no_fallthrough(&mut self) {
            if let Frame::Block { fallthrough, .. } = self {
                *fallthrough = false;
            }
        }
    }

    let mut has_direct_caller = vec![false; total];
    let mut non_cold_callers: Vec<Vec<usize>> = vec![Vec::new(); total];

    for (def_idx, body_data) in translation.function_body_inputs.iter() {
        let func_idx = module.func_index(def_idx);
        let caller = func_idx.as_u32() as usize;
        let func_body_offset = body_data.body.get_binary_reader().original_position();
        let mut hints = translation
            .branch_hints(func_idx)
            .map(|h| h.into_iter().peekable());
        let mut take_hint = |op_offset: u64| -> Option<bool> {
            let hints = hints.as_mut()?;
            let rel = u32::try_from(op_offset.checked_sub(func_body_offset)?).ok()?;
            loop {
                let hint = *hints.peek()?.as_ref().ok()?;
                if hint.func_offset < rel {
                    hints.next();
                    continue;
                }
                if hint.func_offset == rel {
                    hints.next();
                    return Some(hint.taken);
                }
                return None;
            }
        };

        let mut cold_depth: usize = 0;
        let mut frames: Vec<Frame> = vec![Frame::Other { extra_cold: 0 }];
        let mut ops = body_data.body.get_operators_reader()?;
        while !ops.eof() {
            let op_offset = ops.original_position();
            match ops.read()? {
                O::If { .. } => {
                    let hint = take_hint(op_offset);
                    let then_cold = hint == Some(false);
                    let else_cold = hint == Some(true);
                    if then_cold {
                        cold_depth += 1;
                    }
                    frames.push(Frame::If {
                        then_cold,
                        else_cold,
                        in_else: false,
                        extra_cold: 0,
                    });
                }
                O::Else => {
                    if let Some(Frame::If {
                        then_cold,
                        else_cold,
                        in_else,
                        extra_cold,
                    }) = frames.last_mut()
                    {
                        cold_depth -= *extra_cold;
                        *extra_cold = 0;
                        if *then_cold {
                            cold_depth -= 1;
                            *then_cold = false;
                        }
                        if *else_cold {
                            cold_depth += 1;
                        }
                        *in_else = true;
                    }
                }
                O::Block { .. } => {
                    frames.push(Frame::Block {
                        has_hot_exit: false,
                        has_cold_exit: false,
                        fallthrough: true,
                        extra_cold: 0,
                    });
                }
                O::Loop { .. } | O::TryTable { .. } | O::Try { .. } => {
                    frames.push(Frame::Other { extra_cold: 0 });
                }
                O::End => {
                    if let Some(frame) = frames.pop() {
                        match frame {
                            Frame::If {
                                then_cold,
                                else_cold,
                                in_else,
                                extra_cold,
                            } => {
                                cold_depth -= extra_cold;
                                if then_cold {
                                    cold_depth -= 1;
                                }
                                if in_else && else_cold {
                                    cold_depth -= 1;
                                }
                            }
                            Frame::Block {
                                has_hot_exit,
                                has_cold_exit,
                                fallthrough,
                                extra_cold,
                            } => {
                                cold_depth -= extra_cold;
                                if has_cold_exit && !has_hot_exit && !fallthrough {
                                    if let Some(parent) = frames.last_mut() {
                                        *parent.extra_cold_mut() += 1;
                                        cold_depth += 1;
                                    }
                                }
                            }
                            Frame::Other { extra_cold } => {
                                cold_depth -= extra_cold;
                            }
                        }
                    }
                }
                O::BrIf { relative_depth } => {
                    let hint = take_hint(op_offset);
                    let cold = cold_depth > 0 || hint == Some(false);
                    let depth = relative_depth as usize;
                    if let Some(target_idx) = frames.len().checked_sub(1 + depth) {
                        if let Frame::Block {
                            has_hot_exit,
                            has_cold_exit,
                            ..
                        } = &mut frames[target_idx]
                        {
                            if cold {
                                *has_cold_exit = true;
                            } else {
                                *has_hot_exit = true;
                            }
                        }
                    }
                }
                O::Br { relative_depth } => {
                    let depth = relative_depth as usize;
                    if let Some(target_idx) = frames.len().checked_sub(1 + depth) {
                        if let Frame::Block {
                            has_hot_exit,
                            has_cold_exit,
                            ..
                        } = &mut frames[target_idx]
                        {
                            if cold_depth > 0 {
                                *has_cold_exit = true;
                            } else {
                                *has_hot_exit = true;
                            }
                        }
                    }
                    if let Some(cur) = frames.last_mut() {
                        cur.set_no_fallthrough();
                    }
                }
                O::BrTable { targets } => {
                    let is_cold = cold_depth > 0;
                    for depth in targets.targets().flatten().chain(core::iter::once(targets.default())) {
                        if let Some(target_idx) = frames.len().checked_sub(1 + depth as usize) {
                            if let Frame::Block {
                                has_hot_exit,
                                has_cold_exit,
                                ..
                            } = &mut frames[target_idx]
                            {
                                if is_cold {
                                    *has_cold_exit = true;
                                } else {
                                    *has_hot_exit = true;
                                }
                            }
                        }
                    }
                    if let Some(cur) = frames.last_mut() {
                        cur.set_no_fallthrough();
                    }
                }
                O::BrOnNull { relative_depth }
                | O::BrOnNonNull { relative_depth }
                | O::BrOnCast { relative_depth, .. }
                | O::BrOnCastFail { relative_depth, .. } => {
                    let depth = relative_depth as usize;
                    if let Some(target_idx) = frames.len().checked_sub(1 + depth) {
                        if let Frame::Block {
                            has_hot_exit,
                            has_cold_exit,
                            ..
                        } = &mut frames[target_idx]
                        {
                            if cold_depth > 0 {
                                *has_cold_exit = true;
                            } else {
                                *has_hot_exit = true;
                            }
                        }
                    }
                }
                O::Return | O::Unreachable | O::Throw { .. } | O::ThrowRef => {
                    if let Some(cur) = frames.last_mut() {
                        cur.set_no_fallthrough();
                    }
                }
                O::ReturnCall { function_index } => {
                    eligible[caller] = false;
                    if let Some(slot) = eligible.get_mut(function_index as usize) {
                        *slot = false;
                    }
                    if let Some(cur) = frames.last_mut() {
                        cur.set_no_fallthrough();
                    }
                }
                O::ReturnCallIndirect { .. } | O::ReturnCallRef { .. } => {
                    eligible[caller] = false;
                    if let Some(cur) = frames.last_mut() {
                        cur.set_no_fallthrough();
                    }
                }
                O::RefFunc { function_index } => {
                    if let Some(slot) = eligible.get_mut(function_index as usize) {
                        *slot = false;
                    }
                }
                O::Call { function_index } => {
                    let callee = function_index as usize;
                    if callee < total {
                        has_direct_caller[callee] = true;
                        if cold_depth == 0 {
                            non_cold_callers[callee].push(caller);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    let mut named_cold = vec![false; total];
    for (&func_idx, &raw_name) in &translation.debuginfo.name_section.func_names {
        let name = raw_name.strip_prefix('$').unwrap_or(raw_name);
        if name.starts_with("fs_cold_") || name.ends_with("_slow") || name.ends_with("_miss") {
            let idx = func_idx.as_u32() as usize;
            if idx < total && eligible[idx] {
                named_cold[idx] = true;
            }
        }
    }

    let mut is_cold: Vec<bool> = (0..total)
        .map(|i| eligible[i] && (named_cold[i] || has_direct_caller[i]))
        .collect();
    loop {
        let mut changed = false;
        for i in num_imports..total {
            if is_cold[i]
                && !named_cold[i]
                && non_cold_callers[i].iter().any(|&caller| !is_cold[caller])
            {
                is_cold[i] = false;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    for i in num_imports..total {
        if is_cold[i] {
            translation.module.functions[FuncIndex::from_u32(i as u32)].preserve_all = true;
        }
    }
    Ok(())
}

/// Offscript: call the imports that `Config::offscript_link_imports` names
/// through stubs of this module, which the runtime can bypass.
///
/// Applies to both profiled/learned units (linking executed call sites) and
/// unprofiled/initial `.tier` units (linking direct import-stub call sites).
fn offscript_link_imports(
    engine: &Engine,
    compiler: &dyn Compiler,
    translation: &mut ModuleTranslation<'_>,
    types: &ModuleTypesBuilder,
) {
    use target_lexicon::{Architecture, OperatingSystem};
    use wasmtime_environ::{Initializer, KnownFunc, VMOffsets};
    let Some((prefix, _)) = &engine.config().import_links else {
        return;
    };
    if !cfg!(has_import_links)
        || engine.tunables().debug_guest
        || compiler.triple().operating_system != OperatingSystem::Linux
        || !matches!(
            compiler.triple().architecture,
            Architecture::X86_64 | Architecture::X86_64h
        )
    {
        return;
    }
    let module = &translation.module;
    let offsets = VMOffsets::new(8u8, module);
    for init in module.initializers.iter() {
        let Initializer::Import { name, index, .. } = init;
        let EntityIndex::Function(func) = *index else {
            continue;
        };
        if !module.strings[*name].starts_with(&**prefix)
            || translation.known_imported_functions[func].is_some()
        {
            continue;
        }
        // With a hidden return area the caller vmctx no longer lives in
        // rsi. Restrict stubs to the single-result Offscript ABI.
        let ty = module.functions[func].signature.unwrap_module_type_index();
        if types[ty].unwrap_func().results().len() > 1 {
            continue;
        }
        let slot = offsets.imported_functions().at(func);
        translation.known_imported_functions[func] =
            Some(KnownFunc::FuncKey(FuncKey::DefinedWasmFunction(
                StaticModuleIndex::from_u32(FuncKey::OFFSCRIPT_IMPORT_MODULE),
                DefinedFuncIndex::from_u32(slot),
            )));
        translation.offscript_import_stubs = true;
    }
}

type CompileInput<'a> = Box<dyn FnOnce(&dyn Compiler) -> Result<CompileOutput<'a>> + Send + 'a>;

struct CompileOutput<'a> {
    key: FuncKey,
    symbol: String,
    function: CompiledFunctionBody,
    start_srcloc: FilePos,

    // Only present when `self.key` is a `FuncKey::DefinedWasmFunction(..)`.
    translation: Option<&'a ModuleTranslation<'a>>,

    // Only present when `self.key` is a `FuncKey::DefinedWasmFunction(..)`.
    func_body: Option<wasmparser::FunctionBody<'a>>,

    // Offscript: what translating the function again needs (with
    // `func_body` and `translation`), for a `FuncKey::DefinedWasmFunction`.
    validator: Option<wasmparser::FuncToValidate<wasmparser::ValidatorResources>>,
}

/// Inputs to our inlining heuristics.
struct InlineHeuristicParams<'a> {
    tunables: &'a Tunables,
    caller_size: u32,
    caller_key: FuncKey,
    caller_needs_gc_heap: bool,
    callee_size: u32,
    callee_key: FuncKey,
    callee_needs_gc_heap: bool,
}

/// The collection of things we need to compile for a Wasm module or component.
#[derive(Default)]
struct CompileInputs<'a> {
    inputs: Vec<CompileInput<'a>>,
}

impl<'a> CompileInputs<'a> {
    fn push_input(
        &mut self,
        f: impl FnOnce(&dyn Compiler) -> Result<CompileOutput<'a>> + Send + 'a,
    ) {
        self.inputs.push(Box::new(f));
    }

    /// Create the `CompileInputs` for a core Wasm module.
    fn for_module(
        types: &'a ModuleTypesBuilder,
        translation: &'a ModuleTranslation<'a>,
        functions: PrimaryMap<DefinedFuncIndex, FunctionBodyData<'a>>,
        host_entries_for_exports_only: bool,
        pretranslation_cache: bool,
    ) -> Self {
        let mut ret = CompileInputs { inputs: vec![] };

        let module_index = StaticModuleIndex::from_u32(0);
        ret.collect_inputs_in_translations(
            types,
            [(module_index, translation, functions)],
            host_entries_for_exports_only,
            pretranslation_cache,
        );

        ret
    }

    /// Create a `CompileInputs` for a component.
    #[cfg(feature = "component-model")]
    fn for_component(
        engine: &'a Engine,
        types: &'a wasmtime_environ::component::ComponentTypesBuilder,
        component: &'a wasmtime_environ::component::ComponentTranslation,
        module_translations: impl IntoIterator<
            Item = (
                StaticModuleIndex,
                &'a ModuleTranslation<'a>,
                PrimaryMap<DefinedFuncIndex, FunctionBodyData<'a>>,
            ),
        >,
    ) -> Self {
        use wasmtime_environ::Abi;
        use wasmtime_environ::component::UnsafeIntrinsic;

        let mut ret = CompileInputs { inputs: vec![] };

        ret.collect_inputs_in_translations(types.module_types_builder(), module_translations, false, false);
        let tunables = engine.tunables();

        for i in component
            .component
            .unsafe_intrinsics
            .iter()
            .enumerate()
            .filter_map(|(i, ty)| if ty.is_some() { Some(i) } else { None })
        {
            let i = u32::try_from(i).unwrap();
            let intrinsic = UnsafeIntrinsic::from_u32(i);
            for abi in [Abi::Wasm, Abi::Array] {
                ret.push_input(move |compiler| {
                    let symbol = format!(
                        "unsafe-intrinsics-{}-{}",
                        match abi {
                            Abi::Wasm => "wasm-call",
                            Abi::Array => "array-call",
                            Abi::Patchable => "patchable-call",
                        },
                        intrinsic.name(),
                    );
                    Ok(CompileOutput {
                        key: FuncKey::UnsafeIntrinsic(abi, intrinsic),
                        function: compiler
                            .component_compiler()
                            .compile_intrinsic(tunables, component, types, intrinsic, abi, &symbol)
                            .with_context(|| format!("failed to compile `{symbol}`"))?,
                        symbol,
                        start_srcloc: FilePos::default(),
                        translation: None,
                        func_body: None,
                        validator: None,
                    })
                });
            }
        }

        for (idx, trampoline) in component.trampolines.iter() {
            for abi in [Abi::Wasm, Abi::Array] {
                ret.push_input(move |compiler| {
                    let key = FuncKey::ComponentTrampoline(abi, idx);
                    let symbol = format!(
                        "component-trampolines[{}]-{}-{}",
                        idx.as_u32(),
                        match abi {
                            Abi::Wasm => "wasm-call",
                            Abi::Array => "array-call",
                            Abi::Patchable => "patchable-call",
                        },
                        trampoline.symbol_name(),
                    );
                    let function = compiler
                        .component_compiler()
                        .compile_component_trampoline(component, types, key, abi, tunables, &symbol)
                        .with_context(|| format!("failed to compile {symbol}"))?;
                    Ok(CompileOutput {
                        key,
                        function,
                        symbol,
                        start_srcloc: FilePos::default(),
                        translation: None,
                        func_body: None,
                        validator: None,
                    })
                });
            }
        }

        // If there are any resources defined within this component, the
        // signature for `resource.drop` is mentioned somewhere, and the
        // wasm-to-native trampoline for `resource.drop` hasn't been created yet
        // then insert that here. This is possibly required by destruction of
        // resources from the embedder and otherwise won't be explicitly
        // requested through initializers above or such.
        if component.component.num_resources > 0 {
            if types
                .module_types_builder()
                .find_resource_drop_signature()
                .is_some()
            {
                ret.push_input(move |compiler| {
                    let key = FuncKey::ResourceDropTrampoline;
                    let symbol = "resource_drop_trampoline".to_string();
                    let function = compiler
                        .compile_trampoline(None, key, types.module_types_builder(), &symbol)
                        .with_context(|| format!("failed to compile `{symbol}`"))?;
                    Ok(CompileOutput {
                        key,
                        function,
                        symbol,
                        start_srcloc: FilePos::default(),
                        translation: None,
                        func_body: None,
                        validator: None,
                    })
                });
            }
        }

        ret
    }

    fn clean_symbol(name: &str) -> Cow<'_, str> {
        /// Maximum length of symbols generated in objects.
        const MAX_SYMBOL_LEN: usize = 96;

        // Just to be on the safe side, filter out characters that could
        // pose issues to tools such as "perf" or "objdump".  To avoid
        // having to update a list of allowed characters for each different
        // language that compiles to Wasm, allows only graphic ASCII
        // characters; replace runs of everything else with a "?".
        let bad_char = |c: char| !c.is_ascii_graphic();
        if name.chars().any(bad_char) {
            let mut last_char_seen = '\u{0000}';
            Cow::Owned(
                name.chars()
                    .map(|c| if bad_char(c) { '?' } else { c })
                    .filter(|c| {
                        let skip = last_char_seen == '?' && *c == '?';
                        last_char_seen = *c;
                        !skip
                    })
                    .take(MAX_SYMBOL_LEN)
                    .collect::<String>(),
            )
        } else if name.len() <= MAX_SYMBOL_LEN {
            Cow::Borrowed(&name[..])
        } else {
            Cow::Borrowed(&name[..MAX_SYMBOL_LEN])
        }
    }

    fn collect_inputs_in_translations(
        &mut self,
        types: &'a ModuleTypesBuilder,
        translations: impl IntoIterator<
            Item = (
                StaticModuleIndex,
                &'a ModuleTranslation<'a>,
                PrimaryMap<DefinedFuncIndex, FunctionBodyData<'a>>,
            ),
        >,
        host_entries_for_exports_only: bool,
        pretranslation_cache: bool,
    ) {
        for (module, translation, functions) in translations {
            // Offscript: see `Config::offscript_host_entries_for_exports_only`.
            let exported: Option<HashSet<FuncIndex>> = host_entries_for_exports_only.then(|| {
                translation
                    .module
                    .exports
                    .values()
                    .filter_map(|entity| match entity {
                        EntityIndex::Function(func) => Some(*func),
                        _ => None,
                    })
                    .collect()
            });
            for (def_func_index, func_body_data) in functions {
                self.push_input(move |compiler| {
                    let key = FuncKey::DefinedWasmFunction(module, def_func_index);
                    let func_index = translation.module.func_index(def_func_index);
                    let symbol = match translation
                        .debuginfo
                        .name_section
                        .func_names
                        .get(&func_index)
                    {
                        Some(name) => format!(
                            "wasm[{}]::function[{}]::{}",
                            module.as_u32(),
                            func_index.as_u32(),
                            Self::clean_symbol(&name)
                        ),
                        None => format!(
                            "wasm[{}]::function[{}]",
                            module.as_u32(),
                            func_index.as_u32()
                        ),
                    };
                    let func_body = func_body_data.body.clone();
                    let data = func_body.get_binary_reader();
                    let offset = data.original_position();
                    let start_srcloc = FilePos::new(u32::try_from(offset).unwrap());
                    let validator = Some(copy_validator(&func_body_data.validator));
                    let deferred = if translation.pretranslation_inlining && !pretranslation_cache {
                        compiler
                            .inlining_compiler()
                            .and_then(|c| c.deferred_calls(translation, &func_body))
                    } else {
                        None
                    };
                    let function = if let Some(calls) = deferred {
                        Ok(CompiledFunctionBody {
                            code: Box::new(Deferred(calls)),
                            needs_gc_heap: translation.module.needs_gc_heap,
                        })
                    } else if pretranslation_cache {
                        compiler.compile_function_no_inlining(translation, key, func_body_data, types, &symbol)
                    } else {
                        compiler.compile_function(translation, key, func_body_data, types, &symbol)
                    }
                        .with_context(|| format!("failed to compile: {symbol}"))?;

                    Ok(CompileOutput {
                        key,
                        symbol,
                        function,
                        start_srcloc,
                        translation: Some(translation),
                        func_body: Some(func_body),
                        validator,
                    })
                });

                let func_index = translation.module.func_index(def_func_index);
                if translation.module.functions[func_index].is_escaping()
                    && exported.as_ref().is_none_or(|exported| exported.contains(&func_index))
                {
                    self.push_input(move |compiler| {
                        let key = FuncKey::ArrayToWasmTrampoline(module, def_func_index);
                        let func_index = translation.module.func_index(def_func_index);
                        let symbol = format!(
                            "wasm[{}]::array_to_wasm_trampoline[{}]",
                            module.as_u32(),
                            func_index.as_u32()
                        );
                        let function = compiler
                            .compile_trampoline(Some(translation), key, types, &symbol)
                            .with_context(|| format!("failed to compile: {symbol}"))?;
                        Ok(CompileOutput {
                            key,
                            symbol,
                            function,
                            start_srcloc: FilePos::default(),
                            translation: None,
                            func_body: None,
                        validator: None,
                        })
                    });
                }
            }

            if !translation.module.startup.is_none() {
                for abi in [Abi::Wasm, Abi::Array] {
                    self.push_input(move |compiler| {
                        let key = FuncKey::ModuleStartup(abi, module);
                        let symbol = format!("module_start[{}]::{abi:?}", module.as_u32());
                        let function = compiler
                            .compile_trampoline(Some(translation), key, types, &symbol)
                            .with_context(|| format!("failed to compile: {symbol}"))?;
                        Ok(CompileOutput {
                            key,
                            function,
                            symbol,
                            start_srcloc: FilePos::default(),
                            translation: None,
                            func_body: None,
                        validator: None,
                        })
                    });
                }
            }
        }

        let mut trampoline_types_seen = HashSet::new();
        for (_func_type_index, trampoline_type_index) in types.trampoline_types() {
            let is_new = trampoline_types_seen.insert(trampoline_type_index);
            if !is_new {
                continue;
            }
            self.push_input(move |compiler| {
                let key = FuncKey::WasmToArrayTrampoline(trampoline_type_index);
                let symbol = format!(
                    "signatures[{}]::wasm_to_array_trampoline",
                    trampoline_type_index.as_u32()
                );
                let function = compiler
                    .compile_trampoline(None, key, types, &symbol)
                    .with_context(|| format!("failed to compile: {symbol}"))?;
                Ok(CompileOutput {
                    key,
                    function,
                    symbol,
                    start_srcloc: FilePos::default(),
                    translation: None,
                    func_body: None,
                    validator: None,
                })
            });
        }
    }

    /// Compile these `CompileInput`s (maybe in parallel) and return the
    /// resulting `UnlinkedCompileOutput`s.
    fn compile(
        self,
        engine: &Engine,
        compiler: &dyn Compiler,
        quick: bool,
        types: &'a ModuleTypesBuilder,
        code_limit:Option<(usize,usize)>,
    ) -> Result<UnlinkedCompileOutputs<'a>> {

        if self.inputs.len() > 0 && cfg!(miri) {
            bail!(
                "\
You are attempting to compile a WebAssembly module or component that contains
functions in Miri. Running Cranelift through Miri is known to take quite a long
time and isn't what we want in CI at least. If this is a mistake then you should
ignore this test in Miri with:

    #[cfg_attr(miri, ignore)]

If this is not a mistake then try to edit the `pulley_provenance_test` test
which runs Cranelift outside of Miri. If you still feel this is a mistake then
please open an issue or a topic on Zulip to talk about how best to accommodate
the use case.
"
            );
        }

        let used=std::sync::atomic::AtomicUsize::new(0);
        let charge=|compiled:&CompileOutput<'_>|->Result<()> {
            if let Some((per_function,total))=code_limit {
                #[cfg(feature="cranelift")]
                let bytes=wasmtime_cranelift::offscript_function_code_size(&*compiled.function.code).context("bounded compilation requires Cranelift")?;
                #[cfg(not(feature="cranelift"))]
                let bytes={bail!("bounded compilation requires Cranelift");0usize};
                ensure!(bytes<=per_function,"WebAssembly function native code limit exceeded");
                let charged=used.fetch_update(std::sync::atomic::Ordering::Relaxed,std::sync::atomic::Ordering::Relaxed,
                    |previous|previous.checked_add(bytes).filter(|&next|next<=total));
                ensure!(charged.is_ok(),"WebAssembly native code limit exceeded");
            }
            Ok(())
        };
        let run=|f:CompileInput<'a>|->Result<CompileOutput<'a>> {
            let work=|| {
                let mut compiled=f(compiler)?;
                if let Some(inliner)=compiler.inlining_compiler() {
                    inliner.finish_compiling(&mut compiled.function,compiled.func_body.take(),&compiled.symbol)?;
                }
                charge(&compiled)?;Ok(compiled)
            };
            if let Some((per_function,total))=code_limit {
                ensure!(used.load(std::sync::atomic::Ordering::Relaxed)<=total,"WebAssembly native code limit exceeded");
                #[cfg(feature="cranelift")]
                {return wasmtime_cranelift::offscript_with_code_limit(per_function,work);}
                #[cfg(not(feature="cranelift"))]
                {let _=per_function;bail!("bounded compilation requires Cranelift");}
            }
            work()
        };
        let mut raw_outputs = if let Some(inlining_compiler) = compiler.inlining_compiler() {
            if code_limit.is_none() && engine.tunables().inlining != Inlining::No && !quick {
                let outputs =
                    self.compile_with_inlining(engine, compiler, inlining_compiler, types)?;
                collect_calls(&outputs, inlining_compiler);
                outputs
            } else {
                // Inlining compiler but inlining is disabled: compile each
                // input and immediately finish its output in parallel, skipping
                // call graph computation and all that.
                engine.run_maybe_parallel::<_, _, Error, _>(self.inputs, run)?
            }
        } else {
            // No inlining: just compile each individual input in parallel.
            engine.run_maybe_parallel(self.inputs, run)?
        };

        if cfg!(debug_assertions) {
            let mut symbols: Vec<_> = raw_outputs.iter().map(|i| &i.symbol).collect();
            symbols.sort();
            for [a, b] in symbols.array_windows() {
                assert_ne!(
                    a, b,
                    "should never have duplicate symbols, but found two functions with the symbol `{a}`",
                );
            }
        }

        // Now that all functions have been compiled see if any
        // wasmtime-builtin functions are necessary. If so those need to be
        // collected and then those trampolines additionally need to be
        // compiled.
        let previous=raw_outputs.len();
        compile_required_builtins(engine, compiler, types, &mut raw_outputs)?;
        for output in &raw_outputs[previous..] {charge(output)?;}

        // Sort the outputs by their `FuncKey` which enables deterministically
        // linking this output by function kind.
        let mut outputs = raw_outputs;
        outputs.sort_unstable_by_key(|output| output.key);

        Ok(UnlinkedCompileOutputs { outputs })
    }

    fn prepare_inlining_output(
        output: &mut CompileOutput<'a>,
        inlining_compiler: &dyn InliningCompiler, tunables: &wasmtime_environ::Tunables,
    ) -> Result<Option<(IndexSet<FuncKey>, bool)>, Error> {
        if let Some(deferred) = output.function.code.downcast_mut::<Deferred>() {
            let calls = mem::take(&mut deferred.0);
            output.function.code = Box::new(Dropped);
            return Ok(Some((calls, false)));
        }
        let mut calls = None;
        let size = is_inlining_function(output.key)
            .then(|| inlining_compiler.size(&output.function))
            .filter(|&size| size > INLINING_CALLEE_CEILING);
        if let Some(size) = size {
            // Offscript: a function over the sum threshold still inlines
            // small callees (`should_inline`), so only one over the
            // small-callee caller ceiling, or one without a call to inline,
            // is finished here.
            let mut keys = IndexSet::default();
            inlining_compiler.calls(&output.function, &mut keys)?;
            let finish = size >= INLINING_SMALL_CALLEE_CALLER_CEILING
                || (size > tunables.inlining_sum_size_threshold && keys.is_empty());
            if finish || output.validator.is_some() {
                calls = Some((keys, finish));
            }
            if finish {
                inlining_compiler.finish_compiling(
                    &mut output.function,
                    output.func_body.take(),
                    &output.symbol,
                )?;
            } else if calls.is_some() {
                output.function = CompiledFunctionBody {
                    code: Box::new(Dropped),
                    needs_gc_heap: output.function.needs_gc_heap,
                };
            }
        }
        Ok(calls)
    }

    fn compile_with_inlining(
        self,
        engine: &Engine,
        compiler: &dyn Compiler,
        inlining_compiler: &dyn InliningCompiler,
        types: &ModuleTypesBuilder,
    ) -> Result<Vec<CompileOutput<'a>>, Error> {
        // Offscript: every function's IR waits here for the call graph, so
        // compiling a large module took far more memory than compiling its
        // functions one at a time (a 12 MB code section peaked at 10.7 GiB
        // instead of 1.3 GiB). Two things kept memory alive:
        //
        // * Finished functions return their Cranelift context, with the
        //   capacity of everything compiled in it, to the compiler's pool, and
        //   the next translation took it and kept it to the end. Every output
        //   here owns its context, so the pool only accumulates them: release
        //   it after each step.
        // * A function that can neither be inlined (larger than the callee
        //   ceiling) nor take a callee (at least the small-callee caller
        //   ceiling, or over the sum threshold without a call to inline)
        //   cannot take part, so it is finished as soon as it is
        //   translated. Its calls stay in the call graph, so the strata, and
        //   with them every inlining decision, are unchanged.
        // * A Wasm function over the callee ceiling that can still take a
        //   callee is needed only when its layer comes: its IR is dropped
        //   after translation and translated again then, which gives the
        //   same IR (most of the IR kept otherwise; YouTube's player:
        //   1.22 GiB peak instead of 0.66 GiB without inlining). When a
        //   direct-call scan supplies the edges instead, skip the first
        //   translation and use the same bounded layer processing.
        //
        // `early` holds the calls of the functions finished or dropped at
        // translation (the call graph's closure takes and drops it);
        // `finished` marks every output whose IR is gone for good.
        let tunables = engine.tunables();
        let (outputs, early): (Vec<_>, Vec<_>) = engine
            .run_maybe_parallel(self.inputs, |f| {
                let mut output = f(compiler)?;
                let pretranslated = !output.function.code.is::<Deferred>()
                    && inlining_compiler.is_pretranslated(&output.function);
                let calls = if pretranslated { None } else {
                    Self::prepare_inlining_output(&mut output, inlining_compiler, tunables)?
                };
                compiler.release_caches();
                crate::error::Ok((Some(output), (calls, pretranslated)))
            })?
            .into_iter()
            .unzip();
        // Exact-module native hits are useful only as a complete set. On any
        // miss, reconstruct cached functions before building the call graph.
        // This keeps inlineable CLIF out of the persistent store and preserves
        // the bounded early-finish policy on cold and partially evicted caches.
        let complete = outputs.iter().zip(&early)
            .filter(|(output, _)| is_inlining_function(output.as_ref().unwrap().key))
            .all(|(_, (_, cached))| *cached)
            && early.iter().any(|(_, cached)| *cached);
        if complete {
            return engine.run_maybe_parallel(outputs, |output| {
                let mut output = output.unwrap();
                inlining_compiler.finish_compiling(&mut output.function, output.func_body.take(), &output.symbol)?;
                compiler.release_caches();
                Ok(output)
            });
        }
        let (outputs, early): (Vec<_>, Vec<_>) = if early.iter().any(|(_, cached)| *cached) {
        let mut staged: Vec<_> = outputs.into_iter().zip(early).collect();
        engine.run_maybe_parallel_mut(&mut staged, |(output, (early, cached))| {
            if *cached {
                let output = output.as_mut().unwrap();
                output.function = compiler.retranslate_function(
                    output.translation.unwrap(), output.key,
                    FunctionBodyData { body: output.func_body.clone().unwrap(), validator: output.validator.take().unwrap() },
                    types, &output.symbol,
                )?;
                *early = Self::prepare_inlining_output(output, inlining_compiler, tunables)?;
                compiler.release_caches();
            }
            crate::error::Ok(())
        })?;
        staged.into_iter().map(|(output, (early, _))| (output, early)).unzip()
        } else {
            (outputs, early.into_iter().map(|(early, _)| early).collect())
        };
        // Our list of unlinked outputs.
        let mut outputs = PrimaryMap::<OutputIndex, Option<CompileOutput<'_>>>::from(outputs);
        let early = PrimaryMap::<OutputIndex, Option<(IndexSet<FuncKey>, bool)>>::from(early);
        let mut finished: PrimaryMap<OutputIndex, bool> =
            early.values().map(|early| early.as_ref().is_some_and(|(_, finished)| *finished)).collect();
        let mut dropped: PrimaryMap<OutputIndex, bool> =
            early.values().map(|early| early.as_ref().is_some_and(|(_, finished)| !*finished)).collect();

        // A map from a `FuncKey` to its index in our unlinked outputs.
        //
        // We will generally just be working with `OutputIndex`es, but
        // occasionally we must translate from keys back to our index space, for
        // example when we know that one module's function import is always
        // satisfied with a particular `FuncKey::DefinedWasmFunction`. This map
        // enables that translation.
        let key_to_output: HashMap<FuncKey, OutputIndex> = inlining_functions(&outputs)
            .map(|output_index| {
                let output = outputs[output_index].as_ref().unwrap();
                (output.key, output_index)
            })
            .collect();

        // Construct the call graph for inlining.
        //
        // We only inline Wasm functions, not trampolines, because we rely on
        // trampolines being in their own stack frame when we save the entry and
        // exit SP, FP, and PC for backtraces in trampolines.
        let mut known_caller: PrimaryMap<OutputIndex, bool> =
            outputs.values().map(|_| false).collect();
        // Exported helpers can receive frequent direct calls from other
        // modules even when no edge from this compilation points at them.
        let mut seen = HashSet::<StaticModuleIndex>::default();
        for output in outputs.values().flatten() {
            let Some(t) = output.translation else {
                continue;
            };
            let module = t.module_index();
            if !t.module.needs_gc_heap || !seen.insert(module) {
                continue;
            }
            for export in t.module.exports.values() {
                let EntityIndex::Function(func) = *export else {
                    continue;
                };
                if let Some(def) = t.module.defined_func_index(func) {
                    let key = FuncKey::DefinedWasmFunction(module, def);
                    known_caller[key_to_output[&key]] = true;
                }
            }
        }

        let call_graph = EntityGraph::<OutputIndex>::new(inlining_functions(&outputs), {
            let mut func_keys = IndexSet::default();
            let outputs = &outputs;
            let key_to_output = &key_to_output;
            let known_caller = &mut known_caller;
            move |output_index, calls| {
                let output = outputs[output_index].as_ref().unwrap();
                debug_assert!(is_inlining_function(output.key));

                // Get this function's call graph edges as `FuncKey`s.
                func_keys.clear();
                match &early[output_index] {
                    Some((calls, _)) => func_keys.extend(calls.iter().copied()),
                    None => inlining_compiler.calls(&output.function, &mut func_keys)?,
                }

                // Translate each of those to keys to output indices, which is
                // what we actually need.
                debug_assert!(calls.is_empty());
                calls.extend(
                    func_keys
                        .iter()
                        .copied()
                        .filter_map(|key| key_to_output.get(&key).copied()),
                );

                for &callee in calls.iter() {
                    known_caller[callee] = true;
                }

                log::trace!(
                    "call graph edges for {output_index:?} = {:?}: {calls:?}",
                    output.key
                );

                crate::error::Ok(())
            }
        })?;

        // Stratify the call graph into a sequence of layers. We process each
        // layer in order, but process functions within a layer in parallel
        // (because they either do not call each other or are part of a
        // mutual-recursion cycle; either way we won't inline members of the
        // same layer into each other).
        let inline_graph = (&call_graph).filter_nodes(|f| {
            let key = outputs[*f].as_ref().unwrap().key;
            is_inlining_function(key)
        });
        let acyclic = cut_rare_cycles(&outputs, &key_to_output, &inline_graph)?;
        let strata = match &acyclic {
            Some(graph) => stratify::Strata::<OutputIndex>::new(&graph.filter_nodes(|f| {
                is_inlining_function(outputs[*f].as_ref().unwrap().key)
            })),
            None => stratify::Strata::<OutputIndex>::new(&inline_graph),
        };
        let mut layer_outputs = vec![];
        let mut taken = vec![];
        for layer in strata.layers() {
            // Temporarily take this layer's outputs out of our unlinked outputs
            // list so that we can mutate these outputs (by inlining callee
            // functions into them) while also accessing shared borrows of the
            // unlinked outputs list (finding the callee functions we will
            // inline).
            debug_assert!(layer_outputs.is_empty());
            debug_assert!(taken.is_empty());
            taken.extend(layer.iter().copied().filter(|f| !finished[*f]));
            layer_outputs.extend(taken.iter().map(|f| (outputs[*f].take().unwrap(), false)));

            // Process this layer's members in parallel.
            engine.run_maybe_parallel_mut(
                &mut layer_outputs,
                |(output, done): &mut (CompileOutput<'_>, bool)| {
                    log::trace!("processing inlining for {:?}", output.key);
                    debug_assert!(is_inlining_function(output.key));

                    // Offscript: translate a dropped or deferred function.
                    if output.function.code.is::<Dropped>() {
                        let data = FunctionBodyData {
                            body: output.func_body.clone().unwrap(),
                            validator: output.validator.take().unwrap(),
                        };
                        let symbol = &output.symbol;
                        output.function = compiler
                            .compile_function(output.translation.unwrap(), output.key, data, types, symbol)
                            .with_context(|| format!("failed to compile: {symbol}"))?;
                        // A scanned function can be too large for the
                        // inliner. Match prepare_inlining_output's ceiling.
                        if inlining_compiler.size(&output.function)
                            >= INLINING_SMALL_CALLEE_CALLER_CEILING
                        {
                            inlining_compiler.finish_compiling(
                                &mut output.function,
                                output.func_body.take(),
                                &output.symbol,
                            )?;
                            compiler.release_caches();
                            *done = true;
                            return crate::error::Ok(());
                        }
                    }

                    let caller_key = output.key;
                    let caller_needs_gc_heap =
                        output.translation.is_some_and(|t| t.module.needs_gc_heap);
                    // Offscript lowers a large async body to a family of
                    // continuations passing a typed frame. Copying property
                    // and coercion helpers into every part multiplies compile
                    // work. Keep the ordinary budget for resume entries, loops
                    // and recursive parts with a call to another body
                    // (edges within the active layer).
                    let frame = continuation_frame(output, types).filter(|_| {
                        !call_graph
                            .successors(key_to_output[&caller_key])
                            .any(|to| outputs[to].is_none())
                            && output.func_body.as_ref().is_some_and(loop_free)
                    });
                    let caller = &mut output.function;

                    let mut caller_size = inlining_compiler.size(caller);
                    // Generated GC modules can have thousands of address-taken
                    // functions without exports or direct callers. Inlining
                    // helpers into each of them is expensive. Keep small helpers
                    // and small callbacks eligible for ordinary inlining.
                    let limit_growth = caller_needs_gc_heap
                        && caller_size >= 400
                        && !known_caller[key_to_output[&caller_key]]
                        && output.translation.is_some_and(|t| {
                            // The local graph says little about call frequency
                            // in shared libraries and dynamically linked units.
                            let m = &t.module;
                            let local = m.functions.len() - m.num_imported_funcs;
                            m.num_imported_tables == 0
                                && m.num_imported_funcs + m.exports.len() < local / 8
                        })
                        // A callback reached only indirectly can still execute
                        // helper calls many times per invocation. Preserve the
                        // ordinary inlining budget for loops. Only scan the
                        // otherwise eligible roots, after body validation.
                        && output.func_body.as_ref().is_some_and(loop_free);

                    // A linked GC module can have hundreds of lazy accessors.
                    // Calls inside them occur only on the initialization path.
                    // Keep the fast getter small enough to inline at its users,
                    // without copying the initializer into every accessor.
                    let lazy_getter = caller_needs_gc_heap
                        && output.translation.is_some_and(|t| t.module.num_imported_tables > 0)
                        && output.func_body.as_ref().is_some_and(returns_cached_reference);
                    inlining_compiler.inline(caller, &mut |callee_key: FuncKey| {
                        log::trace!("  --> considering call to {callee_key:?}");
                        if lazy_getter && matches!(callee_key, FuncKey::DefinedWasmFunction(..)) {
                            return None;
                        }
                        let callee_output_index: OutputIndex = key_to_output[&callee_key];
                        // A finished function is too large to inline. A
                        // dropped or deferred function has no IR yet.
                        if finished[callee_output_index] || dropped[callee_output_index] {
                            return None;
                        }

                        // NB: If the callee is not inside `outputs`, then it is
                        // in the same `Strata` layer as the caller (and
                        // therefore is in the same strongly-connected component
                        // as the caller, and they mutually recursive). In this
                        // case, we do not do any inlining; communicate this
                        // command via `?`-propagation.
                        let callee_output = outputs[callee_output_index].as_ref()?;

                        debug_assert_eq!(callee_output.key, callee_key);

                        let callee = &callee_output.function;
                        let callee_size = inlining_compiler.size(callee);
                        // Keep folding neighboring parts of the same
                        // continuation and small helpers into their caller.
                        if callee_size > tunables.inlining_small_callee_size
                            && frame.is_some()
                            && continuation_frame(callee_output, types) != frame
                        {
                            return None;
                        }
                        if limit_growth
                            && callee_size > tunables.inlining_small_callee_size
                            && matches!(
                                (caller_key, callee_key),
                                (FuncKey::DefinedWasmFunction(a, _), FuncKey::DefinedWasmFunction(b, _)) if a == b
                            )
                        {
                            return None;
                        }

                        let callee_needs_gc_heap = callee_output
                            .translation
                            .is_some_and(|t| t.module.needs_gc_heap);

                        if Self::should_inline(InlineHeuristicParams {
                            tunables: engine.tunables(),
                            caller_size,
                            caller_key,
                            caller_needs_gc_heap,
                            callee_size,
                            callee_key,
                            callee_needs_gc_heap,
                        }) {
                            caller_size = caller_size.saturating_add(callee_size);
                            Some(callee)
                        } else {
                            None
                        }
                    })?;

                    // Offscript: then the calls that a profile found frequent.
                    // Their callees can be larger, and so can their callers.
                    let mut ceiling = INLINING_CALLEE_CEILING;
                    if let FuncKey::DefinedWasmFunction(module, def) = caller_key
                        && let Some(hot) = output
                            .translation
                            .and_then(|t| t.block_profiles.as_ref())
                            .map(|profiles| &profiles.hot_calls)
                    {
                        ceiling = ceiling.max(hot.callee_limit(def));
                        if hot.has_caller(def) {
                            let mut caller_size = inlining_compiler.size(&output.function);
                            inlining_compiler.inline_hot(&mut output.function, &mut |callee_key| {
                                let limit = match callee_key {
                                    FuncKey::DefinedWasmFunction(m, callee) if m == module => {
                                        hot.limit(def, callee)?
                                    }
                                    _ => return None,
                                };
                                let index = key_to_output[&callee_key];
                                if finished[index] || dropped[index] {
                                    return None;
                                }
                                let callee = &outputs[index].as_ref()?.function;
                                let size = inlining_compiler.size(callee);
                                if size > limit
                                    || caller_size.saturating_add(size) > HOT_INLINING_CALLER_CEILING
                                {
                                    return None;
                                }
                                caller_size += size;
                                Some(callee)
                            })?;
                        }
                    }

                    // Offscript: no later caller can inline a function
                    // larger than the callee ceiling, so finish it now
                    // rather than keeping its IR to the end.
                    if inlining_compiler.size(&output.function) > ceiling {
                        inlining_compiler.finish_compiling(
                            &mut output.function,
                            output.func_body.take(),
                            &output.symbol,
                        )?;
                        compiler.release_caches();
                        *done = true;
                    }
                    crate::error::Ok(())
                },
            )?;

            for (f, (func, done)) in taken.drain(..).zip(layer_outputs.drain(..)) {
                debug_assert!(outputs[f].is_none());
                outputs[f] = Some(func);
                finished[f] = done;
                // A deferred body that turned out to be small is now a
                // valid callee for later layers.
                dropped[f] = false;
            }
        }

        // After inlining, a private helper can have no remaining callers.
        // Keep escapes (exports, table elements, ref.func etc.) and the start
        // function unconditionally. Count every reference even if its caller
        // is also dead. This avoids a reachability graph and is conservative
        // for recursion. Do not touch early-finished bodies.
        if engine.config().host_entries_for_exports_only
            && !tunables.debug_guest && !tunables.debug_native
            && outputs.values().any(|out| {
                out.as_ref().unwrap().translation.is_some_and(|t| {
                    t.module.needs_gc_heap && t.module.num_imported_tables > 0
                })
            })
        {
            let mut unused: PrimaryMap<OutputIndex, bool> = outputs.iter().map(|(i, output)| {
                let output = output.as_ref().unwrap();
                let (FuncKey::DefinedWasmFunction(_, def), Some(t)) =
                    (output.key, output.translation) else {
                    return false;
                };
                let func = t.module.func_index(def);
                !finished[i] && t.module.needs_gc_heap && t.module.num_imported_tables > 0
                    && t.start_func != Some(func) && !t.module.functions[func].is_escaping()
            }).collect();
            if unused.values().any(|b| *b) && outputs.values().all(|out| {
                inlining_compiler.visit_function_targets(&out.as_ref().unwrap().function, &mut |key| {
                    if let FuncKey::DefinedWasmFunction(..) = key
                        && let Some(&index) = key_to_output.get(&key)
                    {
                        unused[index] = false;
                    }
                })
            }) {
                for (i, omit) in unused.iter() {
                    if *omit {
                        inlining_compiler.omit_unused_body(&mut outputs[i].as_mut().unwrap().function);
                    }
                }
            }
        }

        // Fan out in parallel again and finish compiling each function.
        let outputs: Vec<_> = outputs.into();
        let finished: Vec<_> = finished.into();
        engine.run_maybe_parallel(outputs.into_iter().zip(finished).collect(), |(output, done)| {
            let mut output = output.unwrap();
            if !done {
                inlining_compiler.finish_compiling(
                    &mut output.function,
                    output.func_body.take(),
                    &output.symbol,
                )?;
                compiler.release_caches();
            }
            Ok(output)
        })
    }

    /// Implementation of our inlining heuristics.
    ///
    /// TODO: We should improve our heuristics:
    ///
    /// * One potentially promising hint that we don't currently make use of is
    ///   how many times a function appears as the callee in call sites. For
    ///   example, a function that appears in only a single call site, and does
    ///   not otherwise escape, is often beneficial to inline regardless of its
    ///   size (assuming we can then GC away the non-inlined version of the
    ///   function, which we do not currently attempt to do).
    ///
    /// * Another potentially promising hint would be whether any of the call
    ///   site's actual arguments are constants.
    ///
    /// * A general improvement would be removing the decision-tree style of
    ///   control flow below and replacing it with (1) a pure estimated-benefit
    ///   formula and (2) a benefit threshold. Whenever the estimated benefit
    ///   reaches the threshold, we would inline the call. Both the formula and
    ///   the threshold would be parameterized by tunables. This would
    ///   effectively allow reprioritizing the relative importance of different
    ///   hint sources, rather than being stuck with the sequence hard-coded in
    ///   the decision tree below.
    fn should_inline(
        InlineHeuristicParams {
            tunables,
            caller_size,
            caller_key,
            caller_needs_gc_heap,
            callee_size,
            callee_key,
            callee_needs_gc_heap,
        }: InlineHeuristicParams,
    ) -> bool {
        log::trace!(
            "considering inlining:\n\
             \tcaller = {caller_key:?}\n\
             \t\tsize = {caller_size}\n\
             \t\tneeds_gc_heap = {caller_needs_gc_heap}\n\
             \tcallee = {callee_key:?}\n\
             \t\tsize = {callee_size}\n\
             \t\tneeds_gc_heap = {callee_needs_gc_heap}"
        );

        debug_assert!(
            tunables.inlining != Inlining::No,
            "shouldn't even call this method if we aren't configured for inlining"
        );
        debug_assert_ne!(caller_key, callee_key, "we never inline recursion");

        // Skip inlining into array-abi functions which are entry
        // trampolines into wasm. ABI-wise it's required that these have a
        // single `try_call` into the module and it doesn't work if multiple
        // get inlined or if the `try_call` goes away. Prevent all inlining
        // to guarantee the structure of entry trampolines.
        if caller_key.abi() == Abi::Array {
            log::trace!("  --> not inlining: not inlining into array-abi caller");
            return false;
        }

        // Consider whether this is an intra-module call.
        //
        // Inlining within a single core module has most often already been done
        // by the toolchain that produced the module, e.g. LLVM, and any extant
        // function calls to small callees were presumably annotated with the
        // equivalent of `#[inline(never)]` or `#[cold]` but we don't have that
        // information anymore.
        match (caller_key, callee_key) {
            (
                FuncKey::DefinedWasmFunction(caller_module, _),
                FuncKey::DefinedWasmFunction(callee_module, _),
            ) => match tunables.inlining {
                Inlining::Yes => {}

                Inlining::InterModuleAndIntraGc => {
                    if caller_module == callee_module && !caller_needs_gc_heap {
                        log::trace!("  --> not inlining: intra-module call where GC is not used");
                        return false;
                    }
                }

                Inlining::InterModule => {
                    if caller_module == callee_module {
                        log::trace!("  --> not inlining: only inter-module calls inlined");
                        return false;
                    }
                }

                Inlining::Intrinsics => {
                    log::trace!("  --> not inlining: only inlining intrinsics");
                    return false;
                }

                Inlining::No => unreachable!(),
            },
            _ => {}
        }

        // Small callees are often worth inlining regardless of the size of the
        // caller. Offscript: this is checked before the sum threshold, which
        // otherwise kept every caller over the threshold (a JavaScript
        // program's largest and hottest functions) from inlining even
        // single-value helpers. A small callee replaces its call's argument
        // moves, spills and stack map, so it adds little code; the caller
        // ceiling still bounds the compile time of very large functions.
        if callee_size <= tunables.inlining_small_callee_size
            && caller_size < INLINING_SMALL_CALLEE_CALLER_CEILING + INLINING_SMALL_CALLEE_HEADROOM
        {
            log::trace!(
                "  --> inlining: callee's size is less than the small-callee size: \
                 {callee_size} <= {}",
                tunables.inlining_small_callee_size
            );
            return true;
        }

        // Put a limit on how large we can make a function via inlining to cap
        // code bloat.
        let sum_size = caller_size.saturating_add(callee_size);
        if sum_size > tunables.inlining_sum_size_threshold {
            log::trace!(
                "  --> not inlining: the sum of the caller's and callee's sizes is greater than \
                 the inlining-sum-size threshold: {callee_size} + {caller_size} > {}",
                tunables.inlining_sum_size_threshold
            );
            return false;
        }

        // Offscript: a combined caller/callee budget alone can duplicate
        // large helpers into many small callers. Keep those helpers shared,
        // while preserving small-callee inlining and the existing total budget.
        // This also bounds expansion through nested helper calls.
        let ceiling = {
            static CEILING: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
            *CEILING.get_or_init(|| std::env::var("OFFSCRIPT_INLINE_CEILING").ok()
                .and_then(|value| value.parse().ok()).unwrap_or(INLINING_CALLEE_CEILING))
        };
        let inline = callee_size <= ceiling;
        log::trace!("  --> inlining = {inline}: callee-size ceiling of {INLINING_CALLEE_CEILING}");
        inline
    }
}

/// A private continuation takes its frame as its final, non-null struct
/// argument and returns a JS value. This is only a profitability hint:
/// another function with this shape may also get a smaller inline budget.
fn continuation_frame(
    output: &CompileOutput<'_>,
    types: &ModuleTypesBuilder,
) -> Option<wasmtime_environ::EngineOrModuleTypeIndex> {
    use wasmtime_environ::{WasmHeapType, WasmRefType, WasmValType::Ref};
    let FuncKey::DefinedWasmFunction(_, def) = output.key else {
        return None;
    };
    let module = &output.translation?.module;
    if !module.needs_gc_heap || module.num_imported_tables == 0 {
        return None;
    }
    let function = &module.functions[module.func_index(def)];
    if function.is_escaping() {
        return None;
    }
    let ty = types[function.signature.unwrap_module_type_index()].as_func()?;
    match (ty.params().last()?, ty.results()) {
        (
            Ref(WasmRefType {
                nullable: false,
                heap_type: WasmHeapType::ConcreteStruct(frame),
            }),
            [Ref(WasmRefType {
                nullable: true,
                heap_type: WasmHeapType::Any,
            })],
        ) => Some(*frame),
        _ => None,
    }
}

fn loop_free(body: &wasmparser::FunctionBody<'_>) -> bool {
    body.get_operators_reader().is_ok_and(|ops| {
        ops.into_iter()
            .all(|op| !matches!(op, Ok(wasmparser::Operator::Loop { .. }) | Err(_)))
    })
}

/// Recognize an early return of a non-null global. This only influences
/// inlining profitability and makes no assumption that the global is stable.
fn returns_cached_reference(body: &wasmparser::FunctionBody<'_>) -> bool {
    use wasmparser::Operator::*;
    let Ok(mut ops) = body.get_operators_reader() else {
        return false;
    };
    if !matches!(ops.read(), Ok(GlobalGet { .. })) {
        return false;
    }
    let Ok(LocalTee { local_index: cached }) = ops.read() else {
        return false;
    };
    matches!(ops.read(), Ok(RefIsNull))
        && matches!(ops.read(), Ok(I32Eqz))
        && matches!(ops.read(), Ok(If { .. }))
        && matches!(ops.read(), Ok(LocalGet { local_index }) if local_index == cached)
        && matches!(ops.read(), Ok(Return))
}

/// Offscript: the largest callee `should_inline` accepts.
const INLINING_CALLEE_CEILING: u32 = 250;

/// Offscript: callers of this many values or more inline nothing, not even
/// small callees, which bounds the time and memory of compiling very large
/// generated functions. Smaller callers over the sum threshold still inline
/// small callees.
const INLINING_SMALL_CALLEE_CALLER_CEILING: u32 = 32_768;

/// Admission uses the original size. Give an admitted caller some room to
/// inline small helpers even when its initial size is just below the limit.
/// Otherwise an inner loop can exhaust the budget before we reach trivial
/// entry/exit helpers. Bound the extra growth to one eighth of the ceiling.
const INLINING_SMALL_CALLEE_HEADROOM: u32 = INLINING_SMALL_CALLEE_CALLER_CEILING / 8;

/// Offscript: the largest function that inlining the calls a profile found
/// frequent may make, in CLIF values.
const HOT_INLINING_CALLER_CEILING: u32 = 12_000;

/// Offscript: functions that can all reach each other are in one layer, where
/// none is inlined into another. In a large runtime that is most of the
/// frequent ones, because of a few rare paths. When a profile gives the
/// frequent calls (`HotCalls`), leave out the others inside such a group, and
/// then the least frequent ones that would still close a cycle.
fn cut_rare_cycles<G>(
    outputs: &PrimaryMap<OutputIndex, Option<CompileOutput<'_>>>,
    key_to_output: &HashMap<FuncKey, OutputIndex>,
    graph: &G,
) -> Result<Option<EntityGraph<OutputIndex>>>
where
    G: Graph<OutputIndex>,
{
    let Some((module, hot)) = outputs.values().flatten().find_map(|output| {
        let translation = output.translation?;
        let hot = &translation.block_profiles.as_ref()?.hot_calls;
        (!hot.is_empty()).then(|| (translation.module_index(), hot))
    }) else {
        return Ok(None);
    };
    let components = StronglyConnectedComponents::<OutputIndex>::new(graph);
    let mut group = HashMap::new();
    for (component, functions) in components.iter() {
        for &function in functions {
            group.insert(function, component);
        }
    }
    let same_group = |a: OutputIndex, b: OutputIndex| {
        group.get(&a).is_some_and(|a| group.get(&b) == Some(a))
    };

    let mut kept: HashMap<OutputIndex, Vec<OutputIndex>> = HashMap::new();
    for (caller, callee) in hot.by_frequency() {
        let index = |def| key_to_output.get(&FuncKey::DefinedWasmFunction(module, def));
        let (Some(&caller), Some(&callee)) = (index(caller), index(callee)) else {
            continue;
        };
        if caller == callee || !same_group(caller, callee) {
            continue;
        }
        // Would this close a cycle with the more frequent ones?
        let mut seen = HashSet::from([callee]);
        let mut queue = vec![callee];
        while let Some(at) = queue.pop() {
            for &next in kept.get(&at).into_iter().flatten() {
                if seen.insert(next) {
                    queue.push(next);
                }
            }
        }
        if !seen.contains(&caller) {
            kept.entry(caller).or_default().push(callee);
        }
    }
    let graph = EntityGraph::new(graph.nodes(), |function, calls| {
        calls.extend(graph.successors(function).filter(|callee| {
            !same_group(function, *callee)
                || kept.get(&function).is_some_and(|kept| kept.contains(callee))
        }));
        crate::error::Ok(())
    })?;
    Ok(Some(graph))
}

/// Offscript: hand out the calls that `BlockProfiles::calls` asks for.
fn collect_calls(outputs: &[CompileOutput<'_>], inlining_compiler: &dyn InliningCompiler) {
    for output in outputs {
        let FuncKey::DefinedWasmFunction(module, caller) = output.key else {
            continue;
        };
        let Some(counts) = output
            .translation
            .and_then(|t| t.block_profiles.as_ref())
            .and_then(|profiles| profiles.calls.as_ref())
        else {
            continue;
        };
        let mut counts = counts.lock().unwrap();
        let function =
            inlining_compiler.visit_weighted_calls(&output.function, &mut |key, count, tail| {
                if let FuncKey::DefinedWasmFunction(m, callee) = key
                    && m == module
                {
                    let count = wasmtime_environ::CallCount {
                        count,
                        tail: if tail { count } else { 0 },
                    };
                    let calls = &mut counts.calls;
                    *calls.entry((caller.as_u32(), callee.as_u32())).or_default() += count;
                }
            });
        if function.runs != 0 {
            counts.functions.insert(caller.as_u32(), function);
        }
    }
}

/// Offscript: a function awaiting translation in its inlining layer.
struct Dropped;

/// A function whose call graph can be computed before translation.
struct Deferred(IndexSet<FuncKey>);

/// Offscript: a second validator for a function, to translate it again.
fn copy_validator(
    validator: &wasmparser::FuncToValidate<wasmparser::ValidatorResources>,
) -> wasmparser::FuncToValidate<wasmparser::ValidatorResources> {
    wasmparser::FuncToValidate {
        resources: validator.resources.clone(),
        index: validator.index,
        ty: validator.ty,
        features: validator.features,
    }
}

/// The index of a function (of any kind: Wasm function, trampoline, or
/// etc...) in our list of unlinked outputs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct OutputIndex(u32);
wasmtime_environ::entity_impl!(OutputIndex);

/// Whether a function (as described by the given `FuncKey`) can
/// participate in inlining or not (either as a candidate for being
/// inlined into a caller or having a callee inlined into a callsite
/// within itself).
fn is_inlining_function(key: FuncKey) -> bool {
    match key {
        // Wasm functions can both be inlined into other functions and
        // have other functions inlined into them.
        FuncKey::DefinedWasmFunction(..) => true,

        // Intrinsics can be inlined into other functions.
        FuncKey::UnsafeIntrinsic(..) => true,

        // Trampolines cannot participate in inlining since our
        // unwinding and exceptions infrastructure relies on them being
        // in their own call frames.
        FuncKey::ArrayToWasmTrampoline(..)
        | FuncKey::WasmToArrayTrampoline(..)
        | FuncKey::WasmToBuiltinTrampoline(..)
        | FuncKey::PatchableToBuiltinTrampoline(..)
        | FuncKey::ModuleStartup(..) => false,
        FuncKey::ComponentTrampoline(..) | FuncKey::ResourceDropTrampoline => false,

        FuncKey::PulleyHostCall(_) => {
            unreachable!("we don't compile artifacts for Pulley host calls")
        }
    }
}

/// Get just the output indices of the functions that can participate in
/// inlining from our unlinked outputs.
fn inlining_functions<'a>(
    outputs: &'a PrimaryMap<OutputIndex, Option<CompileOutput<'_>>>,
) -> impl Iterator<Item = OutputIndex> + 'a {
    outputs.iter().filter_map(|(index, output)| {
        if is_inlining_function(output.as_ref().unwrap().key) {
            Some(index)
        } else {
            None
        }
    })
}

fn compile_required_builtins<'a>(
    engine: &Engine,
    compiler: &dyn Compiler,
    types: &'a ModuleTypesBuilder,
    raw_outputs: &mut Vec<CompileOutput<'a>>,
) -> Result<()> {
    let mut builtins = HashSet::new();
    let mut new_inputs: Vec<CompileInput<'_>> = Vec::new();

    let compile_builtin = |key: FuncKey| {
        Box::new(move |compiler: &dyn Compiler| {
            let symbol = match key {
                FuncKey::WasmToBuiltinTrampoline(builtin) => {
                    format!("wasmtime_builtin_{}", builtin.name())
                }
                FuncKey::PatchableToBuiltinTrampoline(builtin) => {
                    format!("wasmtime_patchable_builtin_{}", builtin.name())
                }
                _ => unreachable!(),
            };
            let mut function = compiler
                .compile_trampoline(None, key, types, &symbol)
                .with_context(|| format!("failed to compile `{symbol}`"))?;
            if let Some(compiler) = compiler.inlining_compiler() {
                compiler.finish_compiling(&mut function, None, &symbol)?;
            }
            Ok(CompileOutput {
                key,
                function,
                symbol,
                start_srcloc: FilePos::default(),
                translation: None,
                func_body: None,
                validator: None,
            })
        })
    };

    for output in raw_outputs.iter() {
        for reloc in compiler.compiled_function_relocation_targets(&*output.function.code) {
            match reloc {
                FuncKey::WasmToBuiltinTrampoline(builtin)
                | FuncKey::PatchableToBuiltinTrampoline(builtin) => {
                    if builtins.insert(builtin) {
                        new_inputs.push(compile_builtin(reloc));
                    }
                }
                _ => {}
            }
        }
    }
    raw_outputs.extend(engine.run_maybe_parallel(new_inputs, |c| c(compiler))?);
    Ok(())
}

#[derive(Default)]
struct UnlinkedCompileOutputs<'a> {
    // The compile outputs, sorted by `FuncKey`.
    outputs: Vec<CompileOutput<'a>>,
}

impl UnlinkedCompileOutputs<'_> {
    /// Flatten all our functions into a single list and remember each of their
    /// indices within it.
    fn pre_link(self) -> PreLinkOutput {
        // We must ensure that `compiled_funcs` contains the function bodies
        // sorted by their `FuncKey`, as `CompiledFunctionsTable` relies on that
        // property.
        //
        // Furthermore, note that, because the order functions end up in
        // `compiled_funcs` is the order they will ultimately be laid out inside
        // the object file, we will group all trampolines together, all defined
        // Wasm functions from the same module together, and etc... This is a
        // nice property, because it means that (a) cold functions, like builtin
        // trampolines, are not interspersed between hot Wasm functions, and (b)
        // Wasm functions that are likely to call each other (i.e. are in the
        // same module together) are grouped together.
        let num_funcs = self.outputs.len();
        let mut compiled_funcs = Vec::with_capacity(num_funcs);

        let mut indices = FunctionIndices {
            start_srclocs: HashMap::with_capacity(num_funcs),
            indices: HashMap::with_capacity(num_funcs),
        };
        let mut needs_gc_heap = false;

        for output in self.outputs {
            needs_gc_heap |= output.function.needs_gc_heap;

            let index = compiled_funcs.len();
            compiled_funcs.push((output.symbol, output.key, output.function.code));

            if output.start_srcloc != FilePos::none() {
                indices
                    .start_srclocs
                    .insert(output.key, output.start_srcloc);
            }

            indices.indices.insert(output.key, index);
        }

        PreLinkOutput {
            needs_gc_heap,
            compiled_funcs,
            indices,
        }
    }
}

/// Our pre-link functions that have been flattened into a single list.
struct PreLinkOutput {
    /// Whether or not any of these functions require a GC heap
    needs_gc_heap: bool,
    /// The flattened list of (symbol name, FuncKey, compiled
    /// function) triples, as they will be laid out in the object
    /// file.
    compiled_funcs: Vec<(String, FuncKey, Box<dyn Any + Send + Sync>)>,
    /// The `FunctionIndices` mapping our function keys to indices in that flat
    /// list.
    indices: FunctionIndices,
}

#[derive(Default)]
struct FunctionIndices {
    // A map of wasm functions and where they're located in the original file.
    start_srclocs: HashMap<FuncKey, FilePos>,

    // The index of each compiled function in `compiled_funcs`.
    indices: HashMap<FuncKey, usize>,
}

impl FunctionIndices {
    /// Link the compiled functions together, resolving relocations, and append
    /// them to the given ELF file.
    fn link_and_append_code<'a>(
        self,
        mut obj: object::write::Object<'static>,
        engine: &'a Engine,
        compiler: &dyn Compiler,
        compiled_funcs: Vec<(String, FuncKey, Box<dyn Any + Send + Sync>)>,
        translations: PrimaryMap<StaticModuleIndex, ModuleTranslation<'_>>,
        dwarf_package_bytes: Option<&[u8]>,
        code_limit:Option<usize>,
    ) -> Result<(wasmtime_environ::ObjectBuilder<'a>, Artifacts)> {
        // Append all the functions to the ELF file.
        //
        // The result is a vector parallel to `compiled_funcs` where
        // `symbol_ids_and_locs[i]` is the symbol ID and function location of
        // `compiled_funcs[i]`.
        let tunables = engine.tunables();
        let has_stubs = translations.values().any(|t| t.offscript_import_stubs);
        let counting = compiler.flags().iter().any(|(name, val)| {
            *name == "enable_block_counters" && matches!(val, wasmtime_environ::FlagValue::Bool(true))
        });
        let has_profiles = translations.values().any(|t| t.block_profiles.is_some());
        let import_links = if !has_stubs {
            wasmtime_environ::OffscriptImportLinks::None
        } else if counting {
            wasmtime_environ::OffscriptImportLinks::StubsOnly
        } else if has_profiles {
            wasmtime_environ::OffscriptImportLinks::ExecutedOnly
        } else {
            wasmtime_environ::OffscriptImportLinks::All
        };
        let heat = |key| match key {
            FuncKey::DefinedWasmFunction(module, function) => translations[module]
                .block_profiles
                .as_ref()
                .map_or(0, |profiles| profiles.heat(function)),
            _ => 0,
        };
        let (symbol_ids_and_locs, native_len) = compiler.append_code(
            &mut obj,
            &compiled_funcs,
            &heat,
            import_links,
            &|_caller_index: usize, callee: FuncKey| {
                self.indices.get(&callee).copied().unwrap_or_else(|| {
                    panic!("cannot resolve relocation! no index for callee {callee:?}")
                })
            },
        )?;

        if let Some(limit) = code_limit {
            ensure!(native_len <= limit, "WebAssembly native text limit exceeded");
        }
        // If requested, generate and add DWARF information.
        if tunables.debug_native {
            compiler.append_dwarf(
                &mut obj,
                &translations,
                &|module, func| {
                    let i = self.indices[&FuncKey::DefinedWasmFunction(module, func)];
                    let (symbol, _) = symbol_ids_and_locs[i];
                    let (_, _, compiled_func) = &compiled_funcs[i];
                    (symbol, &**compiled_func)
                },
                dwarf_package_bytes,
                tunables,
            )?;
        }

        let mut table_builder = CompiledFunctionsTableBuilder::new();
        for ((_, key, _), (_, func_loc)) in compiled_funcs.iter().zip(&symbol_ids_and_locs) {
            let src_loc = self
                .start_srclocs
                .get(key)
                .copied()
                .unwrap_or_else(FilePos::none);
            table_builder.push_func(*key, *func_loc, src_loc);
        }

        let mut obj = wasmtime_environ::ObjectBuilder::new(obj, tunables);
        let modules = translations
            .into_iter()
            .map(|(_, translation)| obj.append(translation))
            .collect::<Result<PrimaryMap<_, _>>>()?;

        let artifacts = Artifacts {
            modules,
            table: table_builder.finish(),
        };

        Ok((obj, artifacts))
    }
}

/// The artifacts necessary for finding and calling Wasm functions at runtime,
/// to be serialized into an ELF file.
struct Artifacts {
    modules: PrimaryMap<StaticModuleIndex, CompiledModuleInfo>,
    table: CompiledFunctionsTable,
}

impl Artifacts {
    /// Assuming this compilation was for a single core Wasm module, get the
    /// resulting `CompiledModuleInfo`.
    fn unwrap_as_module_info(self) -> (CompiledModuleInfo, CompiledFunctionsTable) {
        assert_eq!(self.modules.len(), 1);
        let info = self.modules.into_iter().next().unwrap().1;
        let table = self.table;
        (info, table)
    }
}

/// Extend `dest` with `items` and return the range of indices in `dest` where
/// they ended up.
fn extend_with_range<T>(dest: &mut Vec<T>, items: impl IntoIterator<Item = T>) -> Range<u32> {
    let start = dest.len();
    let start = u32::try_from(start).unwrap();

    dest.extend(items);

    let end = dest.len();
    let end = u32::try_from(end).unwrap();

    start..end
}

/// Private adapters need stack/global continuation references, never the GC
/// heap's non-reclaiming continuation-reference interner. Keep this trusted
/// template language bounded and distinct from ordinary author compilation.
#[cfg(feature = "stack-switching")]
fn validate_owned_adapter(wasm: &[u8]) -> Result<()> {
    use wasmparser::{AbstractHeapType as H, CompositeInnerType as C, HeapType, Payload, TypeRef, ValType};
    ensure!(wasm.len() <= 64 << 10, "private continuation adapter exceeds 64 KiB");
    let scalar = |ty: &ValType| match ty {
        ValType::Ref(r) => matches!(r.heap_type(), HeapType::Abstract { shared: false, ty }
            if !matches!(ty, H::Cont | H::NoCont)),
        _ => true,
    };
    let table = |ty: &wasmparser::TableType| -> Result<()> {
        ensure!(matches!(ty.element_type, wasmparser::RefType::FUNCREF | wasmparser::RefType::EXTERNREF)
            && ty.maximum.is_some_and(|n| n <= 64), "private adapter tables require at most 64 function/external references");
        Ok(())
    };
    let mut tag_types = [false; 128];
    let mut types: usize = 0;
    let mut functions: usize = 0;
    let mut globals: usize = 0;
    let mut tables: usize = 0;
    let mut tags: usize = 0;
    let mut parser = wasmparser::Parser::new(0);
    parser.set_features(wasmparser::WasmFeatures::all());
    for payload in parser.parse_all(wasm) {
        match payload? {
            Payload::TypeSection(reader) => for group in reader {
                for ty in group?.types() {
                    ensure!(types < tag_types.len(), "private continuation adapter metadata limit exceeded");
                    match &ty.composite_type.inner {
                        C::Func(f) => {
                            // Launch control data lives at the top of the
                            // owned stack. Keep it small enough to preserve
                            // native bridge headroom before guest checks run.
                            ensure!(f.params().len() <= 32 && f.results().len() <= 32,
                                "private adapter signatures permit at most 32 parameters/results");
                            tag_types[types] = f.params().iter().chain(f.results()).all(scalar);
                        },
                        C::Cont(_) => {},
                        _ => bail!("private adapters cannot define GC aggregates"),
                    }
                    types += 1;
                }
            },
            Payload::ImportSection(reader) => for import in reader.into_imports() {
                match import?.ty {
                    TypeRef::Func(t) | TypeRef::FuncExact(t) => {
                        ensure!(tag_types.get(t as usize) == Some(&true),
                            "private adapter function parameters/results cannot contain continuation references");
                        functions += 1;
                    },
                    TypeRef::Global(_) => globals += 1,
                    TypeRef::Table(t) => { table(&t)?; tables += 1; },
                    TypeRef::Tag(t) => {
                        ensure!(tag_types.get(t.func_type_idx as usize) == Some(&true),
                            "private adapter tag payloads cannot contain continuation references");
                        tags += 1;
                    },
                    _ => bail!("private adapters cannot import memory"),
                }
            },
            Payload::FunctionSection(reader) => for t in reader {
                ensure!(tag_types.get(t? as usize) == Some(&true),
                    "private adapter function parameters/results cannot contain continuation references");
                functions += 1;
            },
            Payload::GlobalSection(reader) => globals += reader.count() as usize,
            Payload::TagSection(reader) => for t in reader {
                ensure!(tag_types.get(t?.func_type_idx as usize) == Some(&true),
                    "private adapter tag payloads cannot contain continuation references");
                tags += 1;
            },
            Payload::TableSection(reader) => for t in reader { table(&t?.ty)?; tables += 1; },
            Payload::MemorySection(reader) => ensure!(reader.count() == 0, "private adapters cannot define memory"),
            _ => {},
        }
        ensure!(types <= 128 && functions <= 64 && globals <= 32 && tables <= 1 && tags <= 16,
            "private continuation adapter metadata limit exceeded");
    }
    Ok(())
}
