//! Offscript additions to the embedding API: a census of the GC heap and
//! releasing instances before their store is dropped (`store/release.rs`).

use crate::{ArrayRef, AsContext, AsContextMut, Instance, Result, Rooted, StructType, Table};
use alloc::{vec::Vec,string::String};

/// Call `visit` with the value of the `i32` field `field` of every object in
/// the GC heap's active space whose type is `ty` or one of its subtypes, and
/// return `true`; return `false` without visiting anything when the
/// configured collector cannot walk its heap (the copying, mark-compact and
/// generational collectors can). Immediately after `gc` the objects visited are exactly the live
/// ones; at any other time they include garbage allocated since.
pub fn gc_heap_struct_i32_values(
    store: impl AsContext,
    ty: &StructType,
    field: usize,
    mut visit: impl FnMut(i32),
) -> Result<bool> {
    gc_heap_struct_i32_queries(store, &mut [(ty, field, &mut visit)])
}

/// One struct type, i32 field index and visitor for a GC heap census.
pub type StructI32Query<'ty, 'visit> = (&'ty StructType, usize, &'visit mut dyn FnMut(i32));

/// Run multiple queries with the semantics of [`gc_heap_struct_i32_values`]
/// in one heap walk. For each object, call its matching visitors in query
/// order, including multiple fields of the same type. Validate every query
/// before visiting any object. An empty batch succeeds without walking.
pub fn gc_heap_struct_i32_queries(
    store: impl AsContext,
    queries: &mut [StructI32Query<'_, '_>],
) -> Result<bool> {
    store.as_context().0.offscript_struct_i32_queries(queries)
}

/// Root the objects of exactly `ty` in the caller's current root scope.
/// After a full collection these are the surviving objects. No guest code
/// or collection runs between the heap walk and rooting the objects.
pub fn gc_heap_exact_struct_refs(
    mut store: impl AsContextMut,
    ty: &StructType,
) -> Result<Option<Vec<crate::Val>>> {
    let mut store = store.as_context_mut();
    let Some(addresses) = store.0.offscript_exact_struct_addresses(ty)? else {
        return Ok(None);
    };
    Ok(Some(addresses.into_iter().map(|at| {
        crate::Val::AnyRef(crate::AnyRef::from_raw(&mut store, at))
    }).collect()))
}

/// [`gc_heap_exact_struct_refs`] restricted to the objects whose `i32` field
/// `field` satisfies `wanted`. Objects that do not match are neither rooted
/// nor resolved to a host type, so a search for a few of them costs one heap
/// walk and never touches the engine's type registry, which every thread
/// that shares the engine locks.
pub fn gc_heap_exact_struct_refs_where(
    mut store: impl AsContextMut,
    ty: &StructType,
    field: usize,
    mut wanted: impl FnMut(i32) -> bool,
) -> Result<Option<Vec<crate::Val>>> {
    let mut store = store.as_context_mut();
    let Some(addresses) = store.0.offscript_exact_struct_addresses_where(ty, field, &mut wanted)? else {
        return Ok(None);
    };
    Ok(Some(addresses.into_iter().map(|at| {
        crate::Val::AnyRef(crate::AnyRef::from_raw(&mut store, at))
    }).collect()))
}

/// Call `visit` with the index and the value of the `i32` field `field` of
/// every element of `array` whose type is exactly `ty`, in index order. Null,
/// unboxed and other elements are skipped. This reads the heap directly:
/// `ArrayRef::get` and `StructRef::field` root each element and look its type
/// up in the engine's type registry.
pub fn gc_array_struct_i32_values(
    store: impl AsContext,
    array: &Rooted<ArrayRef>,
    ty: &StructType,
    field: usize,
    mut visit: impl FnMut(u32, i32),
) -> Result<()> {
    store.as_context().0.offscript_array_struct_i32_values(array, ty, field, &mut visit)
}

/// Release each of `instances` that nothing Wasmtime can inspect refers to,
/// first setting the elements of the `clear` tables that refer to it to null,
/// and return which were released. A released instance's code, vmctx and
/// registration are freed; its slot is reused by a later instance. Its
/// module registration stays until its last instance retires. Its types stay
/// registered in the store, since GC objects of those
/// types can outlive it.
///
/// An instance is kept when a frame of its module's code is on this store's
/// Wasm stack (including suspended owned stacks), when a live owned lease
/// admits its code, when a global, a table not in `clear`, the GC heap's
/// function-reference table or a host function's trampoline refers into it,
/// or when it defines a memory,
/// table or tag.
///
/// # Safety
///
/// No code may still reach a released instance through anything Wasmtime
/// does not inspect: an index into a `clear` table kept in linear memory, a
/// GC object or a Wasm local, for example. The `Instance` and every `Func`,
/// `Global` or other item taken from a released instance must not be used
/// again; a later instance can reuse the `Instance`'s slot.
pub unsafe fn release_instances(
    mut store: impl AsContextMut,
    instances: &[Instance],
    clear: &[Table],
) -> Result<Vec<bool>> {
    unsafe { store.as_context_mut().0.offscript_release_instances(instances, clear) }
}

/// Run `module`'s code in `instance` instead of its current code. The instance
/// keeps its identity, globals, imports and function references. No Wasm runs,
/// and nothing is instantiated. The old code is freed once no other instance
/// or store uses it.
///
/// Returns `false`, leaving the instance as it was, when:
///
/// - any Wasm frame or suspended stack exists in the store;
/// - an instance imports a function from this one;
/// - a host function, or a function import of any instance including this one,
///   uses a trampoline in the old code. Instantiating through a `Linker` takes
///   the trampolines of its host functions from the new instance's own module,
///   so such an instance is never replaced;
/// - the instance defines a memory, table or tag;
/// - either module belongs to a component, is a continuation adapter or has
///   language trap marks, or the engine compiles for guest debugging;
/// - the collector cannot forget where it found the old module's type data.
///
/// Fails when the modules visibly differ, or when `module` has calls linked to
/// other functions than the instance imports
/// ([`Module::offscript_deserialize_open_file_prefix`](crate::Module::offscript_deserialize_open_file_prefix)).
/// The instance then also stays as it was. A `ModuleExport` of the old module no
/// longer resolves in the instance; an `ExportKey` still does.
///
/// # Safety
///
/// `module` must be compiled from exactly the Wasm binary of the current
/// module, by the same engine, differing only in native code. The checks here
/// catch mistakes; they do not prove it. The embedder must forget everything it
/// keyed by a native code address.
pub unsafe fn replace_instance_module(
    mut store: impl AsContextMut,
    instance: Instance,
    module: &crate::Module,
) -> Result<bool> {
    unsafe { store.as_context_mut().0.offscript_replace_instance_module(instance, module) }
}

/// For each of `instances`, whether a frame of its module's code is on this
/// store's Wasm stack.
pub fn instances_on_stack(store: impl AsContext, instances: &[Instance]) -> Vec<bool> {
    store.as_context().0.offscript_instances_on_stack(instances)
}

/// Set every mutable, nullable global that `instance` defines whose type is a
/// reference to `ty` to null, and return how many there were. For globals
/// that only cache a value the code can compute again.
pub fn clear_struct_globals(
    mut store: impl AsContextMut,
    instance: Instance,
    ty: &StructType,
) -> Result<usize> {
    store.as_context_mut().0.offscript_clear_struct_globals(instance, ty)
}

/// Make explicitly disposable instance globals non-owning at collection points.
/// Each entry is a Wasm global index: `None` clears a nullable GC reference;
/// `Some(value)` resets an i32 validity word. Neither operation runs guest code.
/// References loaded before collection are preserved by ordinary stack maps.
/// The group belongs to the instance and is removed when it is released.
/// Register only caches that recompute their values after these resets.
pub fn register_gc_cache_globals(mut store: impl AsContextMut, instance: Instance,
    globals: &[(u32, Option<i32>)]) -> Result<()> {
    store.as_context_mut().0.offscript_register_gc_cache_globals(instance, globals)
}

/// Current retained native-instance payloads, for memory diagnostics. Counts
/// image mappings once, and excludes allocator bookkeeping and engine types.
#[derive(Clone, Debug, Default)]
pub struct InstanceRetentionStatistics {
    /// Real module instances, excluding host dummies and released slots.
    pub instances: usize,
    /// Instance header plus vmctx allocations; excludes allocator overhead.
    pub instance_allocation_bytes: usize,
    /// Host-created globals, including scalar unit-import contexts.
    pub host_globals: usize,
    /// Host globals whose declared type can hold a reference.
    pub host_reference_globals: usize,
    /// Host and guest definition slots visited by the reference-global scan.
    pub reference_global_scan_candidates: usize,
    /// Host global context payload bytes, excluding vector capacity/allocator overhead.
    pub host_global_bytes: usize,
    /// Instance-owned, private immutable i32 import definitions.
    pub private_i32_imports: usize,
    /// Distinct native image mapping sizes, including code and data.
    pub native_image_bytes: usize,
    /// Distinct native text section bytes.
    pub native_text_bytes: usize,
    /// Instances with registered disposable cache globals.
    pub cache_groups: usize,
    /// Registered cache globals and validity words.
    pub cache_entries: usize,
    /// Backing capacity of cache entry vectors; excludes map buckets.
    pub cache_entry_capacity_bytes: usize,
}
/// Snapshot retained native-instance payloads without collecting or executing guest code.
pub fn instance_retention_statistics(store: impl AsContext) -> InstanceRetentionStatistics {
    store.as_context().0.offscript_instance_retention_statistics()
}

/// Clear a disposable cache array's nullable GC elements before collection.
/// Named globals must be owned array exports of `instance`. Existing cache
/// hits must treat an empty element as a miss, or supply an optional mutable
/// i32 epoch export which is incremented (skipping zero). No guest code runs.
pub fn register_gc_cache_arrays(mut store:impl AsContextMut,instance:Instance,names:&[(&str,Option<&str>)])->Result<()> {
    store.as_context_mut().0.offscript_register_gc_cache_arrays(instance,names)
}

/// Snapshot shortest strong paths from collector roots to a concrete GC type.
/// May be called from a host import to include that caller's Wasm stack roots.
/// Module/global names are optional diagnostic labels; no guest code runs.
pub fn gc_retaining_paths(mut store:impl AsContextMut,type_id:u32,names:&[(crate::Module,Vec<String>)])->Result<Vec<String>> {
    store.as_context_mut().0.offscript_retaining_paths(type_id,names)
}

/// How the previous object (or root) reaches this node.
#[derive(Clone, Debug)]
pub enum PathEdge {
    /// Collector root label, optional instance and global index, or host slot.
    Root(String, Option<(u32, u32)>, Option<crate::GcRootIndex>),
    /// Struct field in declaration order.
    Field(u32),
    /// Zero-based array slot.
    Element(u32),
    /// Private collector edge.
    Private(&'static str),
}

/// A node of a selected shortest path. Only concrete Wasm GC nodes have values.
pub struct PathNode {
    /// Incoming edge.
    pub edge: PathEdge,
    /// Canonical engine type ID.
    pub ty: Option<u32>,
    /// Rooted after the walk, in the caller's current root scope.
    pub value: Option<crate::Rooted<crate::AnyRef>>,
}

/// Snapshot collector paths without adding diagnostic roots to the traversal.
/// Call in a RootScope to drop all returned handles together.
pub fn gc_path_nodes<T: 'static>(
    store: &mut impl AsContextMut<Data = T>,
    target: u32,
    global_names: &[(crate::Module, Vec<String>)],
) -> Result<Vec<Vec<PathNode>>> {
    let mut store = store.as_context_mut();
    let paths = store.0.offscript_path_snapshot(target, global_names, true)?;
    paths.into_iter().map(|path| path.into_iter().map(|(at, ty, edge)| {
        // Exceptions and private collector nodes cannot be wrapped as AnyRef.
        // No Wasm or GC runs between the BFS and rooting the selected values.
        let raw = crate::runtime::vm::VMGcRef::from_raw_u32(at).unwrap();
        let kind = store.0.unwrap_gc_store().kind(&raw)?;
        let value = if matches!(kind, wasmtime_environ::VMGcKind::ArrayRef | wasmtime_environ::VMGcKind::StructRef) {
            crate::AnyRef::from_raw(&mut store, at)
        } else { None };
        Ok(PathNode { edge, ty, value })
    }).collect()).collect()
}

/// Store-local instance number as printed by the collector.
pub fn instance_number(instance: Instance) -> u32 { instance.id().as_u32() }

/// Module-local indices paired with canonical IDs, including structural aliases.
pub fn module_type_ids(module: &crate::Module) -> impl Iterator<Item=(u32,u32)> + '_ {
    module.env_module().types.iter().filter_map(|(index, ty)|
        ty.as_engine_type_index().map(|ty| (index.as_u32(), ty.bits())))
}

/// Register every mutable nullable global of `ty` owned by `instance` as a
/// disposable GC cache. Only use types whose globals are entirely caches.
pub fn register_struct_gc_caches(mut store:impl AsContextMut,instance:Instance,ty:&StructType)->Result<usize>{
    store.as_context_mut().0.offscript_register_struct_gc_caches(instance,ty)
}

/// Create a private externref guard for a weak target and keep the target
/// alive for the current job. The guard must be held only by the WeakRef.
#[cfg(feature = "gc")]
pub fn weak_ref_new(
    mut store: impl AsContextMut,
    target: crate::Rooted<crate::AnyRef>,
    checkpoint: bool,
) -> Result<crate::Rooted<crate::AnyRef>> {
    weak_ref_create(&mut store, target, checkpoint, true)
}

/// Create an internal weak slot without adding a JavaScript kept-object root.
#[cfg(feature = "gc")]
pub fn weak_ref_new_scoped(
    store: impl AsContextMut, target: crate::Rooted<crate::AnyRef>,
) -> Result<crate::Rooted<crate::AnyRef>> {
    weak_ref_create(store, target, false, false)
}

#[cfg(feature = "gc")]
fn weak_ref_create(
    mut store: impl AsContextMut, target: crate::Rooted<crate::AnyRef>, checkpoint: bool, keep: bool,
) -> Result<crate::Rooted<crate::AnyRef>> {
    use crate::vm::{WeakRefs, WeakTarget};
    use alloc::{boxed::Box, sync::Arc};
    let mut store = store.as_context_mut();
    // Only collectors with weak-slot forwarding may accept a heap target.
    crate::ensure!(
        matches!(
            store.engine().get_collector(),
            Some(crate::Collector::Copying | crate::Collector::MarkCompact | crate::Collector::Generational)
        ),
        "collector does not support weak references"
    );
    let slot = Arc::new(WeakTarget::default());
    let guard = crate::ExternRef::new(&mut store, slot.clone())?;
    let guard = crate::AnyRef::convert_extern(&mut store, guard)?;
    // Externref allocation may collect. Read the already rooted target now.
    let raw = target.try_gc_ref(store.0)?.unchecked_copy();
    crate::ensure!(!raw.is_i31(), "weak target must be a heap object");
    let refs = store
        .0
        .require_gc_store_mut()?
        .weak_refs
        .get_or_insert_with(|| Box::new(WeakRefs::default()));
    refs.checkpoint |= checkpoint;
    refs.register(slot, raw, keep);
    Ok(guard)
}

/// Root a still-live guard target, if any, and add it to the job's kept list.
#[cfg(feature = "gc")]
pub fn weak_ref_get(
    mut store: impl AsContextMut,
    guard: crate::Rooted<crate::AnyRef>,
) -> Result<Option<crate::Rooted<crate::AnyRef>>> {
    weak_ref_read(&mut store, guard, true)
}

/// Read an engine-private weak slot into a scoped root without keeping its
/// target alive for the whole JavaScript job.
#[cfg(feature = "gc")]
pub fn weak_ref_get_scoped(
    store: impl AsContextMut,
    guard: crate::Rooted<crate::AnyRef>,
) -> Result<Option<crate::Rooted<crate::AnyRef>>> {
    weak_ref_read(store, guard, false)
}

#[cfg(feature = "gc")]
fn weak_ref_read(
    mut store: impl AsContextMut, guard: crate::Rooted<crate::AnyRef>, keep: bool,
) -> Result<Option<crate::Rooted<crate::AnyRef>>> {
    use crate::vm::{VMGcRef, WeakTarget};
    use alloc::sync::Arc;
    let mut store = store.as_context_mut();
    // The argument already roots the guard. Inspect its externref data
    // directly so deref only creates a root for the returned target.
    let guard = guard.try_gc_ref(store.0)?.unchecked_copy();
    let gc = store.0.require_gc_store_mut()?;
    let Some(guard) = guard.as_externref(&*gc.gc_heap) else {
        return Ok(None);
    };
    let Some(slot) = gc.externref_host_data(guard)?.downcast_ref::<Arc<WeakTarget>>() else {
        return Ok(None);
    };
    let raw = slot.get();
    let Some(target) = VMGcRef::from_raw_u32(raw) else {
        return Ok(None);
    };
    if keep { gc.weak_refs.as_mut().unwrap().keep(target); }
    // Root the target before any guest allocation can collect.
    Ok(crate::AnyRef::from_raw(&mut store, raw))
}

/// Drop the current job's temporary WeakRef roots. The caller must be at a
/// host job boundary, or at the end of the runtime's microtask checkpoint.
#[cfg(feature = "gc")]
pub fn clear_kept_objects(mut store: impl AsContextMut) {
    if let Some(refs) = store
        .as_context_mut()
        .0
        .optional_gc_store_mut()
        .and_then(|gc| gc.weak_refs.as_mut())
    {
        refs.clear_kept();
    }
}

/// Clear a completed checkpoint when the host has no outer Wasm caller.
#[cfg(feature = "gc")]
pub fn clear_kept_objects_at_host_boundary(mut store: impl AsContextMut) -> bool {
    let mut store = store.as_context_mut();
    let chain = store.0.vm_store_context().stack_chain.get();
    // SAFETY: the Store is exclusively borrowed and only its current thread
    // can change the active stack chain.
    if !matches!(unsafe { &*chain }, crate::vm::VMStackChain::Absent) {
        return false;
    }
    clear_kept_objects(&mut store);
    true
}

/// Link the runtime's private weak-table publisher. Publication cannot run
/// Wasm or collect, so after validating the layout on first use the import
/// can borrow its arguments for this call without creating four host roots.
///
/// With `stage`, a guest that exports `global/fs_weak_pending` and
/// `global/fs_weak_pending_count` only publishes its first table this way.
/// It stages the next ones in that array, and collections register them, so
/// `charge` does not see each table.
#[cfg(feature = "gc-copying")]
pub fn link_weak_table_publisher<T: 'static>(
    linker: &mut crate::Linker<T>,
    stage: bool,
    charge: impl Fn(&mut T) -> Result<()> + Send + Sync + 'static,
) -> Result<()> {
    let ty = crate::FuncType::new(linker.engine(), core::iter::repeat_n(crate::ValType::ANYREF, 4), []);
    // SAFETY: the signature initializes precisely four nullable anyrefs and
    // has no results. The arguments are used only with their calling store.
    unsafe {
        linker.func_new_unchecked("offscript:weak", "publish", ty, move |mut caller, args| {
            charge(caller.data_mut())?;
            let raw: [u32; 4] = core::array::from_fn(|i| args[i].assume_init_ref().get_anyref());
            let instance = caller.offscript_instance();
            let context = caller.as_context_mut();
            let gc = context.0.require_gc_store_mut()?;
            if let Some(tables) = gc.ephemerons.as_ref() {
                // The owner and empty array are layout exemplars on the
                // first call only. Both offsets kept here are checked.
                for (arg, ty) in [(raw[0], tables.ty), (raw[1], tables.array_ty)] {
                    let operand = crate::vm::VMGcRef::from_raw_u32(arg)
                        .filter(|r| !r.is_i31())
                        .ok_or_else(|| crate::format_err!("expected weak table heap operand"))?;
                    crate::ensure!(gc.header(&operand)?.ty() == Some(ty), "weak table layout changed");
                }
                // Neither the header reads nor publication can move a GC
                // object. Only the registry's host Vec may allocate here.
                gc.ephemerons.as_mut().unwrap().publish(&mut *gc.gc_heap, raw[0], raw[1])?;
                return if stage { context.0.offscript_stage_weak_tables(instance) } else { Ok(()) };
            }
            let mut scope = crate::RootScope::new(&mut caller);
            let [Some(table), Some(slots), Some(owner), Some(empty)] =
                raw.map(|r| crate::AnyRef::from_raw(&mut scope, r)) else {
                    crate::bail!("missing weak table operand");
                };
            initialize_weak_table(&mut scope, table, slots, owner, empty)?;
            if stage { scope.as_context_mut().0.offscript_stage_weak_tables(instance) } else { Ok(()) }
        })?;
    }
    Ok(())
}

/// Register a mutable nullable-anyref array for conditional tracing. Each
/// even element is the weak owner of the following value. An unreachable
/// owner clears both cells. The table, backing and exemplar are validated
/// once per layout; the registry contains only checked heap references.
#[cfg(feature = "gc-copying")]
fn initialize_weak_table(
    mut store: impl AsContextMut,
    table: crate::Rooted<crate::AnyRef>,
    backing: crate::Rooted<crate::AnyRef>,
    owner: crate::Rooted<crate::AnyRef>,
    empty: crate::Rooted<crate::AnyRef>,
) -> Result<()> {
    use crate::vm::ephemerons::Tables;
    use wasmtime_environ::GcLayout;
    let store = store.as_context_mut();
    let at = table.try_gc_ref(store.0)?.unchecked_copy();
    let array = backing.try_gc_ref(store.0)?.unchecked_copy();
    let owner_ref = owner.try_gc_ref(store.0)?.unchecked_copy();
    let empty_ref = empty.try_gc_ref(store.0)?.unchecked_copy();
    crate::ensure!(
        !at.is_i31() && !array.is_i31() && !owner_ref.is_i31() && !empty_ref.is_i31(),
        "expected heap references"
    );
    let gc = store.0.require_gc_store_mut()?;
    let ty = gc
        .header(&at)?
        .ty()
        .ok_or_else(|| crate::format_err!("missing weak table type"))?;
    let array_ty = gc
        .header(&array)?
        .ty()
        .ok_or_else(|| crate::format_err!("missing weak backing type"))?;
    let owner_ty = gc
        .header(&owner_ref)?
        .ty()
        .ok_or_else(|| crate::format_err!("missing weak collection type"))?;
    crate::ensure!(
        matches!(
            store.engine().get_collector(),
            Some(
                crate::Collector::Copying
                    | crate::Collector::MarkCompact
                    | crate::Collector::Generational
            )
        ),
        "unsupported weak table collector"
    );
    let registry = store.engine().signatures();
    let Some(GcLayout::Struct(layout)) = registry.layout(ty) else {
        crate::bail!("invalid weak table layout")
    };
    let Some(GcLayout::Struct(collection)) = registry.layout(owner_ty) else {
        crate::bail!("invalid weak collection layout")
    };
    let Some(GcLayout::Array(array_layout)) = registry.layout(array_ty) else {
        crate::bail!("invalid weak backing layout")
    };
    let st = table
        .as_struct(&store)?
        .ok_or_else(|| crate::format_err!("expected a weak table struct"))?
        .ty(&store)?;
    let arr = backing
        .as_array(&store)?
        .ok_or_else(|| crate::format_err!("expected a weak backing array"))?
        .ty(&store)?;
    let ot = owner
        .as_struct(&store)?
        .ok_or_else(|| crate::format_err!("expected a collection struct"))?
        .ty(&store)?;
    let zero = empty
        .as_array(&store)?
        .ok_or_else(|| crate::format_err!("expected an empty array"))?;
    crate::ensure!(
        zero.len(&store)? == 0 && crate::ArrayType::eq(&zero.ty(&store)?, &arr),
        "invalid empty weak backing"
    );
    let array_ref = crate::StorageType::ValType(crate::ValType::Ref(crate::RefType::new(
        false,
        crate::HeapType::ConcreteArray(arr.clone()),
    )));
    let i32_field = crate::StorageType::ValType(crate::ValType::I32);
    crate::ensure!(
        layout.fields.len() == 3
            && crate::StorageType::eq(st.field(0).unwrap().element_type(), &array_ref)
            && st.field(0).unwrap().mutability().is_var()
            && st.field(1).unwrap().mutability().is_var()
            && crate::StorageType::eq(st.field(1).unwrap().element_type(), &i32_field)
            && ot
                .field(0)
                .is_some_and(|f| crate::StorageType::eq(f.element_type(), &i32_field))
            && arr.mutability().is_var()
            && crate::StorageType::eq(
                &arr.element_type(),
                &crate::StorageType::ValType(crate::ValType::ANYREF)
            )
            && array_layout.elems_are_gc_refs
            && !array_layout.offscript_wrapper
            && array_layout.elem_size == 4,
        "unexpected weak table layout"
    );
    let fields = core::array::from_fn(|i| layout.fields[i].offset);
    store.0.require_gc_store_mut()?.ephemerons = Some(alloc::boxed::Box::new(Tables::new(
        ty,
        array_ty,
        owner_ty,
        array_layout,
        fields,
        collection.fields[0].offset,
        empty_ref,
    )));
    let gc = store.0.require_gc_store_mut()?;
    let tables = gc.ephemerons.as_mut().unwrap();
    tables.publish(&mut *gc.gc_heap, at.as_raw_u32(), array.as_raw_u32())
}

pub(crate) mod segment;

#[cfg(feature = "gc-copying")]
mod page_idle;
#[cfg(feature = "gc-copying")]
pub use page_idle::PageIdle;

#[cfg(all(feature = "gc-copying", feature = "std", target_arch = "x86_64"))]
pub(crate) mod realm_bank;
/// A leaf must never execute an embedder deadline callback. Declining before
/// touching the bank or committing to an idle result lets the original Wasm
/// checkpoints deliver traps, extensions and async yields on the guest stack.
#[cfg(feature = "gc-copying")]
#[inline]
fn deadline_due(store: &mut crate::store::StoreOpaque) -> bool {
    #[cfg(target_has_atomic = "64")]
    {
        store.engine().tunables().epoch_interruption
            && store.engine().current_epoch() >= store.get_epoch_deadline()
    }
    #[cfg(not(target_has_atomic = "64"))]
    {
        let _ = store;
        false
    }
}

/// Install the optional bulk realm transfer when this Store and CPU support it.
/// Other configurations retain the compiler's portable, typed Wasm transfers.
pub fn prepare_realm_transfers(mut store: impl AsContextMut, instance: Instance) -> Result<()> {
    #[cfg(all(feature = "gc-copying", feature = "std", target_arch = "x86_64"))]
    realm_bank::install(store.as_context_mut(), instance)?;
    let _ = (&mut store, instance);
    Ok(())
}
