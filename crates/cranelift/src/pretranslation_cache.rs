//! Wasm-level index into Cranelift's existing compiled-stencil cache.
//!
//! Audit boundary: standalone modules without debug instrumentation. Inlining
//! uses an exact-module key; no-inlining uses per-function dependencies. Each
//! operator payload is explicitly classified below; an unrecognized payload
//! disables this level. Ordinary translation and CLIF caching remain the fallback.
use crate::compiler::Compiler;
use cranelift_codegen::{incremental_cache::try_finish_recompile, ir};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use wasmparser::{BlockType, FunctionBody, HeapType, Operator, ValType};
use wasmtime_environ::*;

type Key = [u8; 32];
struct HashState(Sha256);
impl Hasher for HashState {
    fn finish(&self) -> u64 {
        unreachable!()
    }
    fn write(&mut self, b: &[u8]) {
        self.0.update(b);
    }
}
fn digest(value: &impl Serialize) -> Key {
    Sha256::digest(postcard::to_allocvec(value).expect("cache context serialization")).into()
}
fn traced_digest(value: &(impl Serialize + TypeTrace), types: &[Key]) -> Key {
    let mut h = Sha256::new();
    h.update(digest(value));
    value
        .trace(&mut |i| -> Result<(), ()> {
            h.update(types[i.unwrap_module_type_index().as_u32() as usize]);
            Ok(())
        })
        .unwrap();
    h.finalize().into()
}

/// Immutable fingerprints, built once per translation and dropped with it. No
/// source, code or compiler context is retained across module compilations.
struct Metadata {
    /// Of the type indices that are constants in the code.
    fixed_type_ids: Key,
    types: Vec<Key>,
    functions: Vec<Key>,
    globals: Vec<Key>,
    tables: Vec<Key>,
    memories: Vec<Key>,
    tags: Vec<Key>,
    data: Vec<Key>,
    elements: Vec<Key>,
}
impl Metadata {
    fn new(t: &ModuleTranslation<'_>, types: &ModuleTypesBuilder, ptr: u8) -> Option<Self> {
        let m = &t.module;
        let offsets = VMOffsets::new(ptr, m);
        // Include transitive references, supertypes and recursion without
        // recursion on the native stack. Interned indices stay exact: renumbering
        // is a miss, never an assumed isomorphism.
        let n = types.wasm_types().count();
        // Bound the transitive fingerprint work (worst-case quadratic). Large
        // adversarial type graphs use the existing general compiler/cache.
        if n > 4096 {
            return None;
        }
        let encoded: Vec<_> = types.wasm_types().map(|(_, ty)| digest(ty)).collect();
        let mut type_hashes = Vec::with_capacity(n);
        let mut seen = vec![false; n];
        let mut pending = Vec::new();
        let mut work_left = 1_000_000usize;
        for root in 0..n {
            seen.fill(false);
            pending.push(ModuleInternedTypeIndex::from_u32(root as u32));
            let mut h = Sha256::new();
            while let Some(i) = pending.pop() {
                let index = i.as_u32() as usize;
                if std::mem::replace(&mut seen[index], true) {
                    continue;
                }
                h.update(i.as_u32().to_le_bytes());
                h.update(encoded[index]);
                types[i]
                    .trace(&mut |child| -> Result<(), ()> {
                        work_left = work_left.checked_sub(1).ok_or(())?;
                        pending.push(child.unwrap_module_type_index());
                        Ok(())
                    })
                    .ok()?;
            }
            // Allocations and casts read a type's shared index from the
            // instance's copy, whose place depends on the whole module.
            if (root as u32) < m.num_type_ids {
                let copy = ModuleInternedTypeIndex::from_u32(root as u32);
                h.update(offsets.own_type_ids().at(copy).to_le_bytes());
            }
            type_hashes.push(h.finalize().into());
        }
        // Signature values and global loads observe reference kind, nominal
        // identity, finality and the supertype chain, not the layouts of objects
        // reachable through their fields. Explicit GC operators below retain the
        // full transitive layout fingerprints. This avoids pulling a bundle's
        // changing closure-environment layout into every function's ABI key.
        let mut headers = Vec::with_capacity(n);
        for root in 0..n {
            let mut current = Some(ModuleInternedTypeIndex::from_u32(root as u32));
            let mut h = Sha256::new();
            while let Some(i) = current {
                work_left = work_left.checked_sub(1)?;
                let ty = &types[i];
                let kind = match &ty.composite_type.inner {
                    WasmCompositeInnerType::Func(_) => 0u8,
                    WasmCompositeInnerType::Array(_) => 1,
                    WasmCompositeInnerType::Struct(_) => 2,
                    WasmCompositeInnerType::Cont(_) => 3,
                    WasmCompositeInnerType::Exn(_) => 4,
                };
                h.update(digest(&(
                    i,
                    ty.is_final,
                    ty.supertype,
                    ty.composite_type.shared,
                    kind,
                )));
                current = ty.supertype.map(|i| i.unwrap_module_type_index());
            }
            headers.push(h.finalize().into());
        }
        let signatures: Vec<_> = types
            .wasm_types()
            .map(|(_, ty)| ty.is_func().then(|| traced_digest(ty, &headers)))
            .collect();
        // A direct call reads the ABI/effect flag and (for imports) its
        // VMFunctionImport slot. It does not read VMFuncRef placement. Keeping
        // escape layout here would invalidate every escaping function whenever
        // an unrelated defined global moves the func_refs array.
        // Offscript: calls to the bulk-search functions translate to the
        // search (`offscript_array_search_functions`), so that is part of
        // the callee's fingerprint.
        let searches = crate::func_environ::offscript_array_search_functions(t, types);
        let equals = crate::func_environ::offscript_array_equal_functions(t, types);
        let codecs = crate::func_environ::offscript_codec_functions(t, types);
        let scans = crate::func_environ::offscript_byte_scans(t, types);
        let functions: Vec<_> = m
            .functions
            .iter()
            .map(|(i, f)| {
                let import_offset = m
                    .is_imported_function(i)
                    .then(|| offsets.imported_functions().at(i));
                // A call can load the context from another import's slot.
                let context_offset = t.imported_func_vmctx_representative[i]
                    .expand()
                    .map(|i| offsets.imported_functions().at(i));
                let import_stub = t.known_imported_functions[i]
                    .as_ref()
                    .and_then(|k| match k {
                        KnownFunc::FuncKey(key) => key.offscript_import_slot(),
                        _ => None,
                    });
                let search = searches.iter().position(|entry| entry.is_some_and(|(index, _)| index == i));
                let equal = equals.iter().position(|entry| entry.is_some_and(|(index, _)| index == i));
                digest(&(
                    f.signature,
                    f.non_collecting,
                    f.bounded_entry,
                    f.bounded_stack,
                    f.preserve_all,
                    signatures[f.signature.unwrap_module_type_index().as_u32() as usize].unwrap(),
                    import_offset,
                    context_offset,
                    import_stub,
                    search,
                    equal,
                    codecs.iter().position(|entry| entry.is_some_and(|entry| entry.index == i)),
                    scans.iter().position(|entry| entry.is_some_and(|(index, _)| index == i)),
                ))
            })
            .collect();
        let globals = m
            .globals
            .iter()
            .map(|(i, g)| {
                let (offset, initial) = match m.defined_global_index(i) {
                    Some(def) => (
                        offsets.globals().at(def),
                        m.global_initializers
                            .binary_search_by_key(&def, |(d, _)| *d)
                            .ok()
                            .map(|i| &m.global_initializers[i]),
                    ),
                    None => (offsets.imported_globals().at(i), None),
                };
                let copy = m.copies_global(i).then(|| offsets.own_globals().at(i));
                digest(&(
                    traced_digest(g, &headers),
                    m.defined_global_index(i),
                    offset,
                    copy,
                    initial,
                    m.is_exported_global(i),
                ))
            })
            .collect();
        let tables = m
            .tables
            .iter()
            .map(|(i, table)| {
                let offset = match m.defined_table_index(i) {
                    Some(def) => offsets.tables().at(def),
                    None => offsets.imported_tables().at(i),
                };
                digest(&(
                    traced_digest(table, &type_hashes),
                    m.defined_table_index(i),
                    offset,
                    m.is_exported_table(i),
                ))
            })
            .collect();
        let memories = m
            .memories
            .iter()
            .map(|(i, memory)| {
                let (offset, owned) = match m.defined_memory_index(i) {
                    Some(def) if !memory.shared => (
                        offsets.memories().at(def),
                        Some(offsets.owned_memories().at(m.owned_memory_index(def))),
                    ),
                    Some(def) => (offsets.memories().at(def), None),
                    None => (offsets.imported_memories().at(i), None),
                };
                let defined = m.defined_memory_index(i);
                let owned_index = defined
                    .filter(|_| !memory.shared)
                    .map(|i| m.owned_memory_index(i));
                digest(&(
                    memory,
                    defined,
                    owned_index,
                    offset,
                    owned,
                    m.is_exported_memory(i),
                ))
            })
            .collect();
        let tags = m
            .tags
            .iter()
            .map(|(i, tag)| {
                let offset = m.is_imported_tag(i).then(|| offsets.imported_tags().at(i));
                digest(&(
                    traced_digest(tag, &type_hashes),
                    m.defined_tag_index(i),
                    offset,
                ))
            })
            .collect();
        let data = t
            .runtime_data_map
            .iter()
            .map(|(_, i)| {
                digest(&(
                    i,
                    i.map(|i| {
                        (
                            &m.runtime_data[i],
                            offsets.runtime_data_bases().at(i),
                            offsets.runtime_data_lengths().at(i),
                        )
                    }),
                ))
            })
            .collect();
        let elements = t
            .passive_elem_map
            .iter()
            .map(|(_, i)| digest(&(i, i.map(|i| &m.passive_elements[i]))))
            .collect();
        Some(Self {
            fixed_type_ids: digest(&m.fixed_type_ids),
            types: m
                .types
                .values()
                .map(|i| type_hashes[i.unwrap_module_type_index().as_u32() as usize])
                .collect(),
            functions,
            globals,
            tables,
            memories,
            tags,
            data,
            elements,
        })
    }
}

/// Small index entry. Native code, traps, relocations, stack maps, exception
/// tables, frame layout and unwind inputs live only in the ordinary CLIF entry.
#[derive(Deserialize)]
pub(crate) struct Entry {
    pub magic: [u8; 8],
    pub compiled_key: Key,
    pub names: Vec<ir::UserExternalName>,
    pub needs_gc_heap: bool,
    pub base_srcloc_delta: Option<u32>,
    pub reloc_funcs: Vec<ir::UserExternalName>,
}
// Same wire layout as Entry, borrowed to avoid cloning CLIF on stores.
#[derive(Serialize)]
pub(crate) struct EntryRef<'a> {
    pub magic: [u8; 8],
    pub compiled_key: Key,
    pub names: &'a [ir::UserExternalName],
    pub needs_gc_heap: bool,
    pub base_srcloc_delta: Option<u32>,
    pub reloc_funcs: &'a [ir::UserExternalName],
}

/// With module-wide inlining the local key is insufficient: callee bodies,
/// call-graph strata and the inlining heuristics can change the result. Use an
/// intentionally conservative exact-module namespace until those dependencies
/// have a separate audited representation. The caller may consume these native
/// bodies only when every function hits; a partial hit retranslates all hits to
/// restore the original inlining graph and decisions.
pub(crate) fn inlining_key(
    engine: &Key,
    t: &ModuleTranslation<'_>,
    types: &ModuleTypesBuilder,
    key: FuncKey,
) -> Key {
    let module = t
        .pretranslation_metadata
        .get_or_init(|| {
            let mut hash = Sha256::new();
            hash.update(Sha256::digest(t.wasm));
            hash.update([types.offscript_author_gc_enabled() as u8]);
            // Module preparation can depend on engine settings outside Tunables,
            // e.g. the guaranteed dense-image size. Hash its *result*, including
            // segment remapping and all canonical types, rather than assuming that
            // identical Wasm necessarily yields identical compilation context.
            hash.update(digest(&(
                &t.module,
                &t.runtime_data_map,
                &t.passive_elem_map,
            )));
            for (index, ty) in types.wasm_types() {
                hash.update(digest(&(index, ty)));
            }
            for trampoline in types.trampoline_types() {
                hash.update(digest(&trampoline));
            }
            Box::new(<Key>::from(hash.finalize()))
        })
        .downcast_ref::<Key>()
        .unwrap();
    digest(&(
        b"inlining-prepared-module-v4",
        engine,
        module,
        key.into_raw_parts(),
    ))
}

impl Entry {
    pub fn remap_calls(&mut self, current: &[ir::UserExternalName]) -> Option<()> {
        if self.reloc_funcs.len() != current.len() {
            return None;
        }
        // Most functions have no local direct calls. Allocate the map only when
        // there is work; unique targets preserve the original alias pattern.
        if current.is_empty() {
            return Some(());
        }
        if current.len() <= 8 {
            for name in &mut self.names {
                if let Some((_, new)) = self
                    .reloc_funcs
                    .iter()
                    .zip(current)
                    .find(|(old, _)| *old == name)
                {
                    *name = new.clone();
                }
            }
            return Some(());
        }
        let mapping: HashMap<_, _> = self.reloc_funcs.iter().zip(current).collect();
        for name in &mut self.names {
            if let Some(new) = mapping.get(name) {
                *name = (*new).clone();
            }
        }
        Some(())
    }

    pub fn function(&self, body: &FunctionBody<'_>) -> ir::Function {
        let mut func = ir::Function::new();
        if let Some(delta) = self.base_srcloc_delta {
            func.params.ensure_base_srcloc(ir::SourceLoc::new(
                u32::try_from(body.range().start)
                    .unwrap()
                    .checked_add(delta)
                    .unwrap(),
            ));
        }
        func
    }
    pub fn decode_code(
        &self,
        body: &FunctionBody<'_>,
        bytes: &[u8],
    ) -> Option<cranelift_codegen::CompiledCode> {
        try_finish_recompile(&self.function(body), bytes).ok()
    }
}

pub(crate) fn engine_key(compiler: &Compiler, emit_debug_checks: bool) -> Key {
    let isa = compiler.isa();
    let mut hash = HashState(Sha256::new());
    // The diagnostic fallback changes direct-call lowering even with module-
    // wide inlining, whose exact-module key does not use callee metadata.
    crate::func_environ::offscript_codec_bulk_enabled().hash(&mut hash);
    crate::func_environ::offscript_byte_scans_enabled().hash(&mut hash);
    // A separate namespace and exact vendored compiler/runtime ABI revision.
    hash.write(b"offscript.pretranslation.v3\0");
    hash.write(include_bytes!(concat!(
        env!("OUT_DIR"),
        "/offscript-cache-build-key"
    )));
    isa.name().hash(&mut hash);
    isa.triple().hash(&mut hash);
    isa.flags().hash(&mut hash);
    isa.isa_flags_hash_key().hash(&mut hash);
    compiler.tunables().hash(&mut hash);
    cfg!(debug_assertions).hash(&mut hash);
    cfg!(gc_zeal).hash(&mut hash);
    emit_debug_checks.hash(&mut hash);
    hash.0.finalize().into()
}

pub(crate) fn key(
    compiler: &Compiler,
    engine: &Key,
    t: &ModuleTranslation<'_>,
    types: &ModuleTypesBuilder,
    func: FuncIndex,
    body: &FunctionBody<'_>,
) -> Option<(Key, Vec<ir::UserExternalName>)> {
    let meta = t
        .pretranslation_metadata
        .get_or_init(|| Box::new(Metadata::new(t, types, compiler.isa().pointer_bytes())))
        .downcast_ref::<Option<Metadata>>()
        .unwrap()
        .as_ref()?;
    let mut h = Sha256::new();
    h.update(engine);
    h.update([types.offscript_author_gc_enabled() as u8]);
    h.update(meta.fixed_type_ids);
    // ref.test may read the reserved null header only with a mapped heap.
    h.update([t.module.needs_gc_heap as u8]);
    h.update(t.module_index().as_u32().to_le_bytes());
    h.update(meta.functions.get(func.as_u32() as usize)?);
    let mut scan = Scan { meta, h };
    for local in body.get_locals_reader().ok()? {
        scan.val(local.ok()?.1)?;
    }
    let mut reader = body.get_operators_reader().ok()?;
    let bytes = body.as_bytes();
    let base = body.range().start as usize;
    let locals_len = reader.original_position() as usize - base;
    scan.h.update((locals_len as u32).to_le_bytes());
    scan.h.update(&bytes[..locals_len]);
    let mut ordinals: HashMap<u32, u32> = HashMap::new();
    let mut reloc_funcs = Vec::new();
    while !reader.eof() {
        let start = reader.original_position() as usize - base;
        let op = reader.read().ok()?;
        let end = reader.original_position() as usize - base;
        match op {
            // A ref.func could share an ExternalName with a direct call. Until
            // that alias is independently represented, retain ordinary CLIF
            // translation for these bodies rather than remapping it implicitly.
            Operator::RefFunc { .. } => return None,
            Operator::Call { function_index } | Operator::ReturnCall { function_index }
                if function_index as usize >= t.module.num_imported_funcs =>
            {
                let callee_fingerprint = meta.functions.get(function_index as usize)?;
                let next = ordinals.len() as u32;
                let ordinal = *ordinals.entry(function_index).or_insert_with(|| {
                    let def = t
                        .module
                        .defined_func_index(FuncIndex::from_u32(function_index))
                        .unwrap();
                    let (namespace, index) =
                        FuncKey::DefinedWasmFunction(t.module_index(), def).into_raw_parts();
                    reloc_funcs.push(ir::UserExternalName { namespace, index });
                    next
                });
                // Preserve instruction kind, call aliasing, and encoded width.
                // Equal widths keep every relative source position unchanged.
                scan.h.update([1, bytes[start]]);
                scan.h.update(((end - start) as u32).to_le_bytes());
                scan.h.update(ordinal.to_le_bytes());
                scan.h.update(callee_fingerprint);
            }
            op => {
                scan.h.update([0]);
                scan.h.update(((end - start) as u32).to_le_bytes());
                scan.h.update(&bytes[start..end]);
                scan.op(op)?;
            }
        }
    }
    Some((scan.h.finalize().into(), reloc_funcs))
}
struct Scan<'a> {
    meta: &'a Metadata,
    h: Sha256,
}
impl Scan<'_> {
    fn entity(&mut self, kind: u8, i: u32) -> Option<()> {
        let list = match kind {
            0 => &self.meta.types,
            1 => &self.meta.functions,
            2 => &self.meta.globals,
            3 => &self.meta.tables,
            4 => &self.meta.memories,
            5 => &self.meta.tags,
            6 => &self.meta.data,
            7 => &self.meta.elements,
            _ => unreachable!(),
        };
        self.h.update([kind]);
        self.h.update(i.to_le_bytes());
        self.h.update(list.get(i as usize)?);
        Some(())
    }
    fn heap(&mut self, ty: HeapType) -> Option<()> {
        match ty {
            HeapType::Concrete(i) | HeapType::Exact(i) => self.entity(0, i.as_module_index()?),
            HeapType::Abstract { .. } => Some(()),
        }
    }
    fn val(&mut self, ty: ValType) -> Option<()> {
        if let ValType::Ref(r) = ty {
            self.heap(r.heap_type())?;
        }
        Some(())
    }
    fn block(&mut self, ty: BlockType) -> Option<()> {
        match ty {
            BlockType::FuncType(i) => self.entity(0, i),
            BlockType::Type(ty) => self.val(ty),
            BlockType::Empty => Some(()),
        }
    }
    #[allow(
        unreachable_code,
        unused_variables,
        reason = "operator payload macro fails closed for unknown fields"
    )]
    fn op(&mut self, op: Operator<'_>) -> Option<()> {
        if let Operator::RefFunc { function_index } = op {
            let _ = function_index;
            return None;
        }

        // Closed classification of payload *fields*. New immediate forms fail
        // closed, even if wasmparser adds an operator in an existing proposal.
        macro_rules! field {
            (function_index, $v:expr) => {
                self.entity(1, $v)?
            };
            (global_index, $v:expr) => {
                self.entity(2, $v)?
            };
            (table_index, $v:expr) => {
                self.entity(3, $v)?
            };
            (table, $v:expr) => {
                self.entity(3, $v)?
            };
            (dst_table, $v:expr) => {
                self.entity(3, $v)?
            };
            (src_table, $v:expr) => {
                self.entity(3, $v)?
            };
            (mem, $v:expr) => {
                self.entity(4, $v)?
            };
            (dst_mem, $v:expr) => {
                self.entity(4, $v)?
            };
            (src_mem, $v:expr) => {
                self.entity(4, $v)?
            };
            (memarg, $v:expr) => {
                self.entity(4, $v.memory)?
            };
            (tag_index, $v:expr) => {
                self.entity(5, $v)?
            };
            (data_index, $v:expr) => {
                self.entity(6, $v)?
            };
            (array_data_index, $v:expr) => {
                self.entity(6, $v)?
            };
            (elem_index, $v:expr) => {
                self.entity(7, $v)?
            };
            (array_elem_index, $v:expr) => {
                self.entity(7, $v)?
            };
            (type_index, $v:expr) => {
                self.entity(0, $v)?
            };
            (struct_type_index, $v:expr) => {
                self.entity(0, $v)?
            };
            (array_type_index, $v:expr) => {
                self.entity(0, $v)?
            };
            (array_type_index_dst, $v:expr) => {
                self.entity(0, $v)?
            };
            (array_type_index_src, $v:expr) => {
                self.entity(0, $v)?
            };
            (hty, $v:expr) => {
                self.heap($v)?
            };
            (ty, $v:expr) => {
                self.val($v)?
            };
            (blockty, $v:expr) => {
                self.block($v)?
            };
            (try_table, $v:expr) => {{
                self.block($v.ty)?;
                for catch in $v.catches {
                    match catch {
                        wasmparser::Catch::One { tag, .. }
                        | wasmparser::Catch::OneRef { tag, .. } => self.entity(5, tag)?,
                        _ => (),
                    }
                }
            }};
            (from_ref_type, $v:expr) => {
                self.heap($v.heap_type())?
            };
            (to_ref_type, $v:expr) => {
                self.heap($v.heap_type())?
            };
            // Pure immediates: all semantics are already in the body bytes.
            (value, $v:expr) => {
                let _ = $v;
            };
            (local_index, $v:expr) => {
                let _ = $v;
            };
            (relative_depth, $v:expr) => {
                let _ = $v;
            };
            (targets, $v:expr) => {
                let _ = $v;
            };
            (field_index, $v:expr) => {
                let _ = $v;
            };
            (array_size, $v:expr) => {
                let _ = $v;
            };
            (lane, $v:expr) => {
                let _ = $v;
            };
            (lanes, $v:expr) => {
                let _ = $v;
            };
            ($other:ident, $v:expr) => {
                let _ = $v;
                return None;
            };
        }
        macro_rules! operators {
            ($( @$proposal:ident $op:ident $( { $( $arg:ident: $ty:ty ),* } )? => $visit:ident ($($ann:tt)*))*) => {
                match op { $( Operator::$op $( { $($arg),* } )? => { $($(field!($arg, $arg);)*)? Some(()) }, )* _ => None }
            }
        }
        wasmparser::for_each_operator!(operators)
    }
}
