//! Offscript: releasing instances before their store is dropped, and the
//! GC heap census an embedder uses to decide which instances nothing refers
//! to any more.
//!
//! Wasmtime otherwise keeps every instance, and the compiled module it was
//! instantiated from, for as long as its store lives. An embedder that keeps
//! instantiating new modules into one long-lived store (Offscript compiles
//! every distinct `eval` and `new Function` source into a module of its own)
//! needs to drop the ones that can no longer run.
//!
//! Releasing is `unsafe`: the embedder promises that no Wasm code can still
//! reach the instance through anything Wasmtime cannot inspect (indices it
//! keeps in linear memory or in GC objects, for example). Everything Wasmtime
//! can inspect is checked here, and an instance that is still referenced is
//! left alone:
//!
//! - a frame of the instance's module on this store's Wasm stack;
//! - a function reference into the instance held by a global, by a table
//!   other than the ones the embedder asked to clear, by the GC heap's
//!   function-reference table, or a host function whose trampoline came from
//!   the module's code;
//! - another instance of the same module.

use crate::bail_bug;
use crate::offscript::StructI32Query;
use crate::module::RegisteredModuleId;
use crate::prelude::*;
use crate::store::{StoreInstanceKind, StoreOpaque};
use crate::vm::{Backtrace, InstanceAllocator, OnDemandInstanceAllocator, VMGcRef};
use crate::{ArrayRef, Instance, Result, Rooted, StorageType, StructType, Table, ValType};
use alloc::vec::Vec;
use core::ops::{ControlFlow, Range};
use smallvec::SmallVec;
use wasmtime_environ::{FuncKey, VMSharedTypeIndex};

struct Candidate {
    id: crate::store::InstanceId,
    module: Option<RegisteredModuleId>,
    vmctx: Range<usize>,
    text: Range<usize>,
    keep: bool,
}

struct CensusField<'visit> {
    target: VMSharedTypeIndex,
    offset: u32,
    is_final: bool,
    visit: &'visit mut dyn FnMut(i32),
}

/// The 32-bit word at `at` of the GC heap.
fn read_word(heap: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(heap.get(at..at + 4)?.try_into().ok()?))
}

impl StoreOpaque {
    /// See `crate::offscript::gc_heap_struct_i32_queries`.
    pub(crate) fn offscript_struct_i32_queries(
        &self,
        queries: &mut [StructI32Query<'_, '_>],
    ) -> Result<bool> {
        for (ty, field, _) in queries.iter() {
            self.offscript_check_i32_field(ty, *field)?;
        }
        let Some(gc) = self.gc_store.as_ref() else {
            return Ok(true);
        };
        let signatures = self.engine().signatures();
        let mut fields = SmallVec::<[CensusField<'_>; 4]>::new();
        for (ty, field, visit) in queries {
            let target = ty.type_index();
            let Some(wasmtime_environ::GcLayout::Struct(layout)) = signatures.layout(target) else {
                bail!("struct type without a struct layout");
            };
            // Subtypes keep their supertype's fields at the same offsets.
            fields.push(CensusField {
                target,
                offset: layout.fields[*field].offset,
                is_final: ty.finality().is_final(),
                visit: &mut **visit,
            });
        }

        let heap = gc.gc_heap.heap_slice();
        let mut out_of_bounds = false;
        let mut read_field = |at: u32, field: &mut CensusField<'_>| {
            let start = at as usize + field.offset as usize;
            match heap.get(start..start + 4) {
                Some(bytes) => (field.visit)(i32::from_le_bytes(bytes.try_into().unwrap())),
                None => out_of_bounds = true,
            }
        };
        let walked = match fields.as_mut_slice() {
            [] => return Ok(true),
            [field] if field.is_final => gc.gc_heap.visit_objects(&mut |at, object_ty| {
                if object_ty == Some(field.target) {
                    read_field(at, field);
                }
            })?,
            fields if fields.iter().all(|field| field.is_final) => {
                gc.gc_heap.visit_objects(&mut |at, object_ty| {
                    let Some(object_ty) = object_ty else { return };
                    for field in fields.iter_mut() {
                        if object_ty == field.target {
                            read_field(at, field);
                        }
                    }
                })?
            }
            fields => {
                // Keep subtype results for this walk only. Queries for
                // different fields of one type share the same cache entries.
                let mut matches: crate::hash_map::HashMap<_, _, foldhash::fast::RandomState> =
                    Default::default();
                gc.gc_heap.visit_objects(&mut |at, object_ty| {
                    let Some(object_ty) = object_ty else { return };
                    for field in fields.iter_mut() {
                        if object_ty == field.target
                            || (!field.is_final
                                && *matches.entry((object_ty, field.target)).or_insert_with(|| {
                                    signatures.is_subtype(object_ty, field.target)
                                }))
                        {
                            read_field(at, field);
                        }
                    }
                })?
            }
        };
        ensure!(!out_of_bounds, "census field outside the GC heap");
        Ok(walked)
    }

    pub(crate) fn offscript_exact_struct_addresses(
        &self,
        ty: &StructType,
    ) -> Result<Option<Vec<u32>>> {
        ensure!(ty.comes_from_same_engine(self.engine()), "struct type from another engine");
        let mut addresses = Vec::new();
        let Some(gc) = self.gc_store.as_ref() else {
            return Ok(Some(addresses));
        };
        let target = ty.type_index();
        let walked = gc.gc_heap.visit_objects(&mut |at, object_ty| {
            if object_ty == Some(target) {
                addresses.push(at);
            }
        })?;
        Ok(walked.then_some(addresses))
    }

    /// Require `field` of `ty`, a type of this engine, to be an `i32`.
    fn offscript_check_i32_field(&self, ty: &StructType, field: usize) -> Result<()> {
        ensure!(ty.comes_from_same_engine(self.engine()), "struct type from another engine");
        ensure!(
            ty.field(field).is_some_and(|f| {
                matches!(f.element_type(), StorageType::ValType(ValType::I32))
            }),
            "field {field} is not an i32 field"
        );
        Ok(())
    }

    /// The offset of `field`, an `i32` field, in objects of `ty`.
    fn offscript_i32_field_offset(&self, ty: &StructType, field: usize) -> Result<usize> {
        self.offscript_check_i32_field(ty, field)?;
        match self.engine().signatures().layout(ty.type_index()) {
            Some(wasmtime_environ::GcLayout::Struct(layout)) => Ok(layout.fields[field].offset as usize),
            _ => bail!("struct type without a struct layout"),
        }
    }

    /// See `crate::offscript::gc_heap_exact_struct_refs_where`.
    pub(crate) fn offscript_exact_struct_addresses_where(
        &self,
        ty: &StructType,
        field: usize,
        wanted: &mut dyn FnMut(i32) -> bool,
    ) -> Result<Option<Vec<u32>>> {
        let offset = self.offscript_i32_field_offset(ty, field)?;
        let mut addresses = Vec::new();
        let Some(gc) = self.gc_store.as_ref() else {
            return Ok(Some(addresses));
        };
        let target = ty.type_index();
        let heap = gc.gc_heap.heap_slice();
        let mut out_of_bounds = false;
        let walked = gc.gc_heap.visit_objects(&mut |at, object_ty| {
            if object_ty != Some(target) {
                return;
            }
            match read_word(heap, at as usize + offset) {
                Some(value) if wanted(value as i32) => addresses.push(at),
                Some(_) => {}
                None => out_of_bounds = true,
            }
        })?;
        if out_of_bounds {
            bail_bug!("struct field outside the GC heap");
        }
        Ok(walked.then_some(addresses))
    }

    /// See `crate::offscript::gc_array_struct_i32_values`.
    pub(crate) fn offscript_array_struct_i32_values(
        &self,
        array: &Rooted<ArrayRef>,
        ty: &StructType,
        field: usize,
        visit: &mut dyn FnMut(u32, i32),
    ) -> Result<()> {
        let offset = self.offscript_i32_field_offset(ty, field)?;
        ensure!(array.comes_from_same_store(self), "array from another store");
        let array_ty = array._ty(self)?;
        let layout = match self.engine().signatures().layout(array_ty.type_index()) {
            Some(wasmtime_environ::GcLayout::Array(layout)) if layout.elems_are_gc_refs => layout,
            _ => bail!("array elements are not references"),
        };
        let gc_ref = array.try_gc_ref(self)?;
        let len = gc_ref.as_arrayref_unchecked().len(self)?;
        let start = gc_ref.heap_index()?.get() as usize + layout.base_size as usize;
        let target = ty.type_index();
        let gc = self.require_gc_store()?;
        let heap = gc.gc_heap.heap_slice();
        for index in 0..len {
            let Some(raw) = read_word(heap, start + index as usize * layout.elem_size as usize) else {
                bail_bug!("array element outside the GC heap");
            };
            let Some(element) = VMGcRef::from_raw_u32(raw) else { continue };
            if element.is_i31() || gc.gc_heap.header(&element)?.ty() != Some(target) {
                continue;
            }
            let Some(value) = read_word(heap, element.heap_index()?.get() as usize + offset) else {
                bail_bug!("struct field outside the GC heap");
            };
            visit(index, value as i32);
        }
        Ok(())
    }

    /// See `crate::offscript::instances_on_stack`.
    pub(crate) fn offscript_instances_on_stack(&self, instances: &[Instance]) -> Vec<bool> {
        let ranges: Vec<Range<usize>> = instances
            .iter()
            .map(|instance| {
                instance.id.assert_belongs_to(self.id());
                match self.module_for_instance(instance.id) {
                    Some(module) => match self.modules.store_code(module.engine_code()) {
                        Some(code) => {
                            let text = code.text();
                            let start = text.as_ptr() as usize;
                            start..start + text.len()
                        }
                        None => 0..0,
                    },
                    None => 0..0,
                }
            })
            .collect();
        let mut found = vec![false; instances.len()];
        let mut visit = |frame: crate::vm::Frame| {
            let pc = frame.pc();
            for (found, range) in found.iter_mut().zip(&ranges) {
                if range.contains(&pc) {
                    *found = true;
                }
            }
            ControlFlow::Continue(())
        };
        Backtrace::trace(self, &mut visit);
        #[cfg(feature = "stack-switching")]
        for continuation in &self.continuations {
            if continuation.common_stack_information.state == crate::vm::VMStackState::Suspended {
                Backtrace::trace_suspended_continuation(self, continuation, &mut visit);
            }
        }
        found
    }

    /// See `crate::offscript::clear_struct_globals`.
    pub(crate) fn offscript_clear_struct_globals(
        &mut self,
        instance: Instance,
        ty: &StructType,
    ) -> Result<usize> {
        instance.id.assert_belongs_to(self.id());
        let id = instance.id.instance();
        let count = self.instance(id).env_module().num_defined_globals();
        let mut cleared = 0;
        for index in 0..count {
            let global = crate::Global::new_instance(self, id, wasmtime_environ::DefinedGlobalIndex::from_u32(index as u32));
            let global_ty = global._ty(self);
            let ValType::Ref(reference) = global_ty.content() else { continue };
            let matches = global_ty.mutability().is_var()
                && reference.is_nullable()
                && matches!(reference.heap_type(), crate::HeapType::ConcreteStruct(s) if StructType::eq(s, ty));
            if matches {
                global._set(self, crate::Val::AnyRef(None))?;
                cleared += 1;
            }
        }
        Ok(cleared)
    }

    /// See `crate::offscript::release_instances`.
    pub(crate) unsafe fn offscript_release_instances(
        &mut self,
        instances: &[Instance],
        clear: &[Table],
    ) -> Result<Vec<bool>> {
        #[cfg(feature = "stack-switching")]
        self.trim_owned_continuations();
        if instances.is_empty() {
            return Ok(Vec::new());
        }
        let mut candidates = Vec::with_capacity(instances.len());
        for instance in instances {
            instance.id.assert_belongs_to(self.id());
            let id = instance.id.instance();
            ensure!(!candidates.iter().any(|c:&Candidate|c.id==id),"duplicate release instance");
            let StoreInstanceKind::Real { module_id: module } = self.instances[id].kind else {
                candidates.push(Candidate { id, module: None, vmctx: 0..0, text: 0..0, keep: true });
                continue;
            };
            let registered = self
                .modules
                .module_by_id(module)
                .context("instance without a registered module")?;
            let env = registered.env_module();
            // Only an instance that owns nothing but its vmctx: a defined
            // memory, table or tag could be reachable in ways not checked here
            // (exception objects name their tag's instance, for example).
            let owns_more = env.num_defined_memories() > 0
                || env.num_defined_tables() > 0
                || env.num_defined_tags() > 0;
            let text = match self.modules.store_code(registered.engine_code()) {
                Some(code) => {
                    let text = code.text();
                    let start = text.as_ptr() as usize;
                    start..start + text.len()
                }
                None => 0..0,
            };
            candidates.push(Candidate {
                id,
                module: Some(module),
                vmctx: self.instance(id).vmctx_range(),
                text,
                keep: owns_more,
            });
        }
        // Instance roots and module/code ownership are separate: an unused
        // copy may retire while another instance of its module remains alive.
        // A frame of the module's code on the stack.
        let mut visit = |frame: crate::vm::Frame| {
            let pc = frame.pc();
            for candidate in candidates.iter_mut() {
                if candidate.text.contains(&pc) {
                    candidate.keep = true;
                }
            }
            ControlFlow::Continue(())
        };
        Backtrace::trace(self, &mut visit);
        #[cfg(feature = "stack-switching")]
        for continuation in &self.continuations {
            if continuation.common_stack_information.state == crate::vm::VMStackState::Suspended {
                Backtrace::trace_suspended_continuation(self, continuation, &mut visit);
            }
        }
        // A live owned lease can start again, and fresh continuations have
        // no frames yet. Keep their context/code until the lease is dropped.
        #[cfg(feature = "stack-switching")]
        for candidate in candidates.iter_mut() {
            if self.owned_continuation_keeps_code(&candidate.text) { candidate.keep = true; }
        }
        // Host functions whose Wasm trampoline is the module's code.
        for candidate in candidates.iter_mut() {
            if self.func_refs.uses_code(candidate.text.clone()) {
                candidate.keep = true;
            }
        }
        let inside = |candidates: &mut [Candidate], address: usize, keep: bool| -> bool {
            let mut found = false;
            for candidate in candidates.iter_mut() {
                if candidate.vmctx.contains(&address) {
                    found = true;
                    if keep {
                        candidate.keep = true;
                    }
                }
            }
            found
        };
        // Function references the GC heap has held.
        if let Some(gc) = self.gc_store.as_ref() {
            for address in gc.func_ref_table.interned_addresses() {
                inside(&mut candidates, address, true);
            }
        }
        // Globals, of host and of every instance (a candidate's own globals
        // can refer to itself).
        let mut globals = Vec::new();
        self.for_each_reference_global(|global| {
            if let Some(address) = global.offscript_func_ref_address(self) {
                globals.push((global, address));
            }
        });
        for (global, address) in globals {
            let owner = global.offscript_instance();
            let own = owner.is_some_and(|owner| candidates.iter().any(|c| c.id == owner && c.vmctx.contains(&address)));
            if !own {
                inside(&mut candidates, address, true);
            }
        }
        // Tables: the ones to clear may refer to the candidates; any other
        // reference keeps one.
        let mut tables = Vec::new();
        self.for_each_table(|_, table| tables.push(table));
        for table in &tables {
            let cleared = clear.iter().any(|c| c.offscript_same(table));
            let Some(elements) = table.offscript_func_table(self) else {
                continue;
            };
            for index in 0..elements.size() {
                if let Ok(Some(Some(element))) = elements.get_func_maybe_init(index as u64) {
                    let address = element.as_ptr() as usize;
                    if !cleared {
                        inside(&mut candidates, address, true);
                    }
                }
            }
        }
        if candidates.iter().all(|c| c.keep) {
            return Ok(candidates.iter().map(|_| false).collect());
        }
        // Collectors that cache where types' tracing information lives must
        // forget the modules about to go.
        if let Some(gc) = self.optional_gc_store_mut() {
            if !gc.gc_heap.forget_trace_infos() {
                return Ok(candidates.iter().map(|_| false).collect());
            }
        }

        // Nothing below fails for a reason the checks above could detect.
        self.released_instances.reserve(candidates.len())?;
        for table in clear {
            let Some(elements) = table.offscript_func_table(self) else {
                continue;
            };
            for index in 0..elements.size() {
                if let Ok(Some(Some(element))) = elements.get_func_maybe_init(index as u64) {
                    let address = element.as_ptr() as usize;
                    if candidates.iter().any(|c| !c.keep && c.vmctx.contains(&address)) {
                        elements.set_func(index as u64, None).map_err(|trap| crate::format_err!("{trap}"))?;
                    }
                }
            }
        }
        let engine = self.engine().clone();
        let allocator = engine.allocator();
        let ondemand = OnDemandInstanceAllocator::default();
        let ondemand: &dyn InstanceAllocator = &ondemand;
        let empty = engine.empty_module_runtime_info();
        let mut retired_modules=Vec::new();
        for candidate in candidates.iter().filter(|c| !c.keep) {
            // Objects of the module's GC types can outlive it: keep the types
            // registered, with their tracing information.
            let module_id = candidate.module.unwrap();
            let module = self.modules.module_by_id(module_id).unwrap().clone();
            for (_, &shared) in module.signatures().as_module_map().iter() {
                self.offscript_root_type(shared)?;
            }
            // A placeholder instance of the empty module takes the slot until
            // a new instance reuses it.
            let placeholder = unsafe {
                crate::vm::assert_ready(self.allocate_placeholder(ondemand, candidate.id, empty))?
            };
            self.offscript_unregister_gc_cache_globals(candidate.id)?;
            let mut released = core::mem::replace(&mut self.instances[candidate.id], placeholder);
            unsafe { allocator.deallocate_module(&mut released.handle) };
            drop(released);
            self.instance_count -= 1;
            self.released_instances
                .push(candidate.id)
                .expect("capacity was reserved above");
            if !retired_modules.contains(&module_id){retired_modules.push(module_id);}
            drop(module);
        }
        for module in retired_modules {
            let still_instantiated=self.instances.iter().any(|(_,instance)|matches!(instance.kind,StoreInstanceKind::Real{module_id}if module_id==module));
            if !still_instantiated {self.modules.unregister_module(module);}
        }
        Ok(candidates.iter().map(|c| !c.keep).collect())
    }

    /// See `crate::offscript::replace_instance_module`.
    pub(crate) unsafe fn offscript_replace_instance_module(
        &mut self,
        instance: Instance,
        module: &crate::Module,
    ) -> Result<bool> {
        instance.id.assert_belongs_to(self.id());
        ensure!(
            crate::Engine::same(self.engine(), module.engine()),
            "replacement module from another engine"
        );
        #[cfg(feature = "stack-switching")]
        self.trim_owned_continuations();
        let id = instance.id.instance();
        let StoreInstanceKind::Real { module_id: old_id } = self.instances[id].kind else {
            bail!("instance has no module");
        };
        let old = self
            .modules
            .module_by_id(old_id)
            .context("instance without a registered module")?
            .clone();
        if old.id() == module.id() {
            return Ok(true);
        }

        // Catch a wrong module. Equal Wasm is still the caller's promise.
        let (a, b) = (old.env_module(), module.env_module());
        let same = a.module_index == b.module_index
            && old.offsets().size_of_vmctx() == module.offsets().size_of_vmctx()
            && old.signatures().as_module_map().values().as_slice()
                == module.signatures().as_module_map().values().as_slice()
            && old.types().offscript_author_gc == module.types().offscript_author_gc
            // Data segments are ranges of `wasm_data`.
            && old.engine_code().wasm_data() == module.engine_code().wasm_data()
            && a.runtime_data.values().eq(b.runtime_data.values())
            && a.passive_elements.values().eq(b.passive_elements.values())
            && core::mem::discriminant(&a.startup) == core::mem::discriminant(&b.startup)
            && a.num_imported_funcs == b.num_imported_funcs
            && a.num_imported_tables == b.num_imported_tables
            && a.num_imported_memories == b.num_imported_memories
            && a.num_imported_globals == b.num_imported_globals
            && a.num_imported_tags == b.num_imported_tags
            && a.tables.len() == b.tables.len()
            && a.memories.len() == b.memories.len()
            && a.tags.len() == b.tags.len()
            && a.globals.values().eq(b.globals.values())
            && a.functions.len() == b.functions.len()
            && a.functions.values().zip(b.functions.values()).all(|(a, b)| {
                a.signature.unwrap_engine_type_index() == b.signature.unwrap_engine_type_index()
                    && a.func_ref == b.func_ref
                    && a.non_collecting == b.non_collecting
                    && a.bounded_entry == b.bounded_entry
                    && a.direct_only == b.direct_only
                    && a.bounded_stack == b.bounded_stack
                    && a.one_instance == b.one_instance
            })
            // The host can call the same functions.
            && a.defined_func_indices().all(|index| {
                let key = FuncKey::ArrayToWasmTrampoline(a.module_index, index);
                old.compiled_module().try_function_range(key).is_some()
                    == module.compiled_module().try_function_range(key).is_some()
            });
        ensure!(same, "replacement module does not match its instance");
        // Calls that bypass the import slots must go where the slots say.
        if let Some(links) = module.offscript_import_links() {
            let handle = self.instances[id].handle.get();
            links.check(|import| handle.offscript_import_code(import))?;
        }
        // As for release: what else a memory, table or tag needs is unproven.
        if a.num_defined_memories() > 0 || a.num_defined_tables() > 0 || a.num_defined_tags() > 0 {
            return Ok(false);
        }
        // A component keeps addresses into its image in places not checked
        // here, and an adapter's identity is its code.
        if [&old, module]
            .iter()
            .any(|module| module.engine_code().offscript_is_component())
        {
            return Ok(false);
        }
        #[cfg(feature = "stack-switching")]
        if [&old, module]
            .iter()
            .any(|module| module.is_private_continuation_adapter())
        {
            return Ok(false);
        }

        // Compiled code treats `VMFuncRef::wasm_call` as read-only, so any
        // frame, in any module, may hold an address across a call. Require an
        // empty stack and no suspended one.
        let mut busy = false;
        Backtrace::trace(self, |_| {
            busy = true;
            ControlFlow::Break(())
        });
        #[cfg(feature = "stack-switching")]
        {
            busy |= self.continuations.iter().any(|continuation| {
                continuation.common_stack_information.state == crate::vm::VMStackState::Suspended
            });
        }
        let Some(code) = self.modules.store_code(old.engine_code()) else {
            bail!("instance without registered code");
        };
        let text = code.text().as_ptr() as usize..code.text().as_ptr() as usize + code.text().len();
        // Guest debugging runs a private copy of the code, while trampolines
        // stay in the original, and it keys breakpoints by module.
        if old.engine_code().text().as_ptr() as usize != text.start {
            return Ok(false);
        }
        // These marks are set on a module's code after it is compiled.
        busy |= old.engine_code().offscript_has_trap_marks()
            || module.engine_code().offscript_has_trap_marks();
        // Imports are copies of a function's code addresses. Look at every
        // instance: this one's own imports can use its own trampolines.
        let vmctx = self.instance(id).vmctx_range();
        busy |= self
            .instances
            .iter()
            .any(|(_, instance)| instance.handle.get().offscript_imports_code(&vmctx, &text));
        // Host functions can borrow a trampoline from the old code.
        busy |= self.func_refs.uses_code(text.clone());
        #[cfg(feature = "stack-switching")]
        {
            busy |= self.owned_continuation_keeps_code(&text);
        }
        if busy {
            return Ok(false);
        }
        if let Some(gc) = self.optional_gc_store_mut() {
            if !gc.gc_heap.forget_trace_infos() {
                return Ok(false);
            }
        }

        let (modules, engine, breakpoints) = self.modules_and_engine_and_breakpoints_mut();
        let new_id = modules.register_module(module, engine, breakpoints)?;
        // Nothing below fails.
        // SAFETY: the module matches, is registered, and nothing runs.
        let previous = unsafe {
            self.instances[id]
                .handle
                .get_mut()
                .offscript_replace_module(&self.modules, module)
        };
        self.instances[id].kind = StoreInstanceKind::Real { module_id: new_id };
        drop(previous);
        let still_used = self.instances.iter().any(|(_, instance)| {
            matches!(instance.kind, StoreInstanceKind::Real { module_id } if module_id == old_id)
        });
        if !still_used {
            self.modules.unregister_module(old_id);
        }
        Ok(true)
    }
}
