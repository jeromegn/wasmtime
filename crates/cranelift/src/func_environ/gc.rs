//! Interface to compiling GC-related things.

use crate::TRAP_ARRAY_OUT_OF_BOUNDS;
use crate::alias_region::GcAccess;
use crate::bounds_checks::BoundsCheck;
use crate::func_environ::{CheckedEntity, Extension, FuncEnvironment, stack_switching::fatpointer};
use crate::translate::{
    Heap, HeapData, Load, MemoryKind, StructFieldsVec, TargetEnvironment, VmctxLoadChain,
};
use crate::trap::TranslateTrap;
use crate::{Reachability, TRAP_GC_HEAP_CORRUPT, TRAP_INTERNAL_ASSERT};
use cranelift_codegen::ir::{BlockArg, ExceptionTableData, ExceptionTableItem};
use cranelift_codegen::{
    cursor::FuncCursor,
    ir::{self, InstBuilder, condcodes::IntCC},
};
use cranelift_entity::packed_option::ReservedValue;
use cranelift_frontend::FunctionBuilder;
use smallvec::{SmallVec, smallvec};
use wasmtime_environ::{
    Collector, GcArrayLayout, GcLayout, GcStructLayout, GcTypeLayouts, I31_DISCRIMINANT,
    ModuleInternedTypeIndex, PtrSize, TagIndex, TypeIndex, VMGcKind, WasmCompositeInnerType,
    WasmHeapTopType, WasmHeapType, WasmRefType, WasmResult, WasmStorageType, WasmValType,
    wasm_unsupported,
};

/// A trait for different collectors to emit any GC barriers they might require.
pub trait GcCompiler {
    /// Get the GC type layouts for this GC compiler.
    fn layouts(&self) -> &dyn GcTypeLayouts;

    /// Whether or not this `GcCompiler`'s collector can move objects.
    fn is_moving_collector(&self) -> bool;

    /// Emit code to allocate a new array.
    ///
    /// The array should be of the given type and its elements initialized as
    /// described by the given `ArrayInit`.
    fn alloc_uninit_array(
        &mut self,
        func_env: &mut FuncEnvironment<'_>,
        builder: &mut FunctionBuilder<'_>,
        array_type_index: TypeIndex,
        len: ir::Value,
    ) -> WasmResult<ir::Value>;

    /// Offscript: `alloc_uninit_array`, plus the new array's native address
    /// when this collector has it at hand (its inline allocation does). The
    /// array is then known to be non-null, exactly `len` elements long and
    /// inside the GC heap, so its initialization needs no null, bounds or
    /// heap-range checks; the address stays valid until the next safepoint.
    fn alloc_uninit_array_raw(
        &mut self,
        func_env: &mut FuncEnvironment<'_>,
        builder: &mut FunctionBuilder<'_>,
        array_type_index: TypeIndex,
        len: ir::Value,
    ) -> WasmResult<(ir::Value, Option<ir::Value>)> {
        let array = self.alloc_uninit_array(func_env, builder, array_type_index, len)?;
        Ok((array, None))
    }

    /// Emit code to allocate a new struct.
    ///
    /// The struct should be of the given type and its fields initialized to the
    /// given values.
    fn alloc_struct(
        &mut self,
        func_env: &mut FuncEnvironment<'_>,
        builder: &mut FunctionBuilder<'_>,
        struct_type_index: TypeIndex,
        fields: &[ir::Value],
    ) -> WasmResult<ir::Value>;

    /// Emit code to allocate a new exception object.
    ///
    /// The exception object should be of the given type and its
    /// fields initialized to the given values. The tag field is left
    /// uninitialized; that is the responsibility of generated code to
    /// fill in. `tag_index` is used only to look up the appropriate
    /// exception object type.
    fn alloc_exn(
        &mut self,
        func_env: &mut FuncEnvironment<'_>,
        builder: &mut FunctionBuilder<'_>,
        tag_index: TagIndex,
        fields: &[ir::Value],
        instance_id: ir::Value,
        tag: ir::Value,
    ) -> WasmResult<ir::Value>;

    /// Emit a read barrier for when we are cloning a GC reference onto the Wasm
    /// stack.
    ///
    /// This is used, for example, when reading from a global or a table
    /// element.
    ///
    /// In pseudocode, this is the following operation:
    ///
    /// ```ignore
    /// x = *src;
    /// ```
    ///
    /// Parameters:
    ///
    /// * `func_env`: The function environment that this GC compiler is
    ///   operating within.
    ///
    /// * `builder`: Function builder. Currently at the position where the read
    ///   should be inserted. Upon return, should be positioned where control
    ///   continues just after the read completes. Any intermediate blocks
    ///   created in the process of emitting the read barrier should be added to
    ///   the layout and sealed.
    ///
    /// * `ty`: The Wasm reference type that is being read.
    ///
    /// * `src`: A pointer to the GC reference that should be read; this is an
    ///   instance of a `*mut Option<VMGcRef>`.
    ///
    /// * `flags`: The memory flags that should be used when accessing `src`.
    ///
    /// This method should return the cloned GC reference (an instance of
    /// `VMGcRef`) of type `i32`.
    fn translate_read_gc_reference(
        &mut self,
        func_env: &mut FuncEnvironment<'_>,
        builder: &mut FunctionBuilder,
        ty: WasmRefType,
        src: ir::Value,
        flags: ir::MemFlagsData,
    ) -> WasmResult<ir::Value>;

    /// Emit a write barrier for when we are writing a GC reference over another
    /// GC reference.
    ///
    /// This is used, for example, when writing to a global or a table element.
    ///
    /// In pseudocode, this is the following operation:
    ///
    /// ```ignore
    /// *dst = new_val;
    /// ```
    ///
    /// Parameters:
    ///
    /// * `func_env`: The function environment that this GC compiler is
    ///   operating within.
    ///
    /// * `builder`: Function builder. Currently at the position where the write
    ///   should be inserted. Upon return, should be positioned where control
    ///   continues just after the write completes. Any intermediate blocks
    ///   created in the process of emitting the read barrier should be added to
    ///   the layout and sealed.
    ///
    /// * `ty`: The Wasm reference type that is being written.
    ///
    /// * `dst`: A pointer to the GC reference that will be overwritten; note
    ///   that is this is an instance of a `*mut VMGcRef`, *not* a `VMGcRef`
    ///   itself or a `*mut VMGcHeader`!
    ///
    /// * `new_val`: The new value that should be written into `dst`. This is a
    ///   `VMGcRef` of Cranelift type `i32`; not a `*mut VMGcRef`.
    ///
    /// * `flags`: The memory flags that should be used when accessing `dst`.
    fn translate_write_gc_reference(
        &mut self,
        func_env: &mut FuncEnvironment<'_>,
        builder: &mut FunctionBuilder,
        ty: WasmRefType,
        dst: ir::Value,
        new_val: ir::Value,
        flags: ir::MemFlagsData,
    ) -> WasmResult<()>;

    /// Same as [`Self::translate_write_gc_reference`] except that the
    /// destination address has not been previously initialized.
    ///
    /// This will, for example, skip barriers on the destination address.
    fn translate_init_gc_reference(
        &mut self,
        func_env: &mut FuncEnvironment<'_>,
        builder: &mut FunctionBuilder,
        ty: WasmRefType,
        dst: ir::Value,
        new_val: ir::Value,
        flags: ir::MemFlagsData,
    ) -> WasmResult<()>;

    /// Stores `val` into `addr` with the `ty` specified.
    ///
    /// This initializes a previously-uninitialized field, so barriers on the
    /// value previously stored at `addr`, if necessary, should not be executed.
    fn init_field(
        &mut self,
        func_env: &mut FuncEnvironment<'_>,
        builder: &mut FunctionBuilder,
        ty: WasmStorageType,
        addr: ir::Value,
        access: GcAccess,
        val: ir::Value,
    ) -> WasmResult<()>;
}

mod copying;
mod drc;
mod null;

/// Get the default GC compiler.
pub fn gc_compiler(func_env: &mut FuncEnvironment<'_>) -> WasmResult<Box<dyn GcCompiler>> {
    // If this function requires a GC compiler, that is not too bad of an
    // over-approximation for it requiring a GC heap.
    func_env.needs_gc_heap = true;

    match func_env.tunables.collector {
        Some(Collector::DeferredReferenceCounting) => Ok(Box::new(drc::DrcCompiler::default())),

        Some(Collector::Null) => Ok(Box::new(null::NullCompiler::default())),

        // Offscript: the mark-compact collector allocates and lays out
        // objects as the copying collector does, without barriers.
        // Offscript: the mark-compact and generational collectors allocate
        // and lay out objects as the copying collector does; the generational
        // one adds a card mark to heap reference stores (`write_field_at_addr`).
        Some(Collector::Copying | Collector::MarkCompact | Collector::Generational) => {
            Ok(Box::new(copying::CopyingCompiler::default()))
        }

        None => Err(wasm_unsupported!(
            "support for GC types disabled at configuration time"
        )),
    }
}

fn unbarriered_load_gc_ref(
    builder: &mut FunctionBuilder,
    ty: WasmHeapType,
    ptr_to_gc_ref: ir::Value,
    flags: ir::MemFlagsData,
) -> WasmResult<ir::Value> {
    debug_assert!(ty.is_vmgcref_type());
    let gc_ref = builder.ins().load(ir::types::I32, flags, ptr_to_gc_ref, 0);
    if ty != WasmHeapType::I31 {
        builder.declare_value_needs_stack_map(gc_ref);
    }
    Ok(gc_ref)
}

fn unbarriered_store_gc_ref(
    builder: &mut FunctionBuilder,
    ty: WasmHeapType,
    dst: ir::Value,
    gc_ref: ir::Value,
    flags: ir::MemFlagsData,
) -> WasmResult<()> {
    debug_assert!(ty.is_vmgcref_type());
    builder.ins().store(flags, gc_ref, dst, 0);
    Ok(())
}

/// Emit CLIF to call the `gc_alloc_raw` libcall.
fn emit_gc_raw_alloc(
    func_env: &mut FuncEnvironment<'_>,
    builder: &mut FunctionBuilder<'_>,
    kind: VMGcKind,
    ty: ModuleInternedTypeIndex,
    size: ir::Value,
    align: u32,
    reserved_bits: u32,
) -> ir::Value {
    let gc_alloc_raw_builtin = func_env.builtin_functions.gc_alloc_raw(builder.func);
    let vmctx = func_env.vmctx_val(&mut builder.cursor());

    let kind = builder
        .ins()
        .iconst(ir::types::I32, i64::from(kind.as_u32() | reserved_bits));

    let ty = func_env.module_interned_to_shared_ty(&mut builder.cursor(), ty);

    assert!(align.is_power_of_two());
    let align = builder.ins().iconst(ir::types::I32, i64::from(align));

    let call_inst = builder
        .ins()
        .call(gc_alloc_raw_builtin, &[vmctx, kind, ty, size, align]);

    let gc_ref = builder.func.dfg.first_result(call_inst);
    builder.declare_value_needs_stack_map(gc_ref);
    gc_ref
}

/// Emit inline CLIF code that asserts an object's `VMGcKind` matches the
/// expected kind. Only emits code when `cfg(gc_zeal)` is enabled.
///
/// `gc_ref` must be a non-null, non-i31 GC reference (i32 heap index).
fn emit_gc_kind_assert(
    func_env: &mut FuncEnvironment<'_>,
    builder: &mut FunctionBuilder<'_>,
    gc_ref: ir::Value,
    expected_kind: VMGcKind,
) {
    if !cfg!(gc_zeal) {
        return;
    }

    func_env.trapz(builder, gc_ref, crate::TRAP_NULL_REFERENCE);

    let kind_addr = func_env.prepare_gc_ref_access(
        builder,
        gc_ref,
        BoundsCheck::StaticObjectField {
            offset: wasmtime_environ::VM_GC_HEADER_KIND_OFFSET,
            access_size: wasmtime_environ::VM_GC_KIND_SIZE,
            object_size: wasmtime_environ::VM_GC_HEADER_SIZE,
        },
    );
    let flags = func_env
        .gc_memflags(&mut builder.func, GcAccess::HeaderKind)
        .with_readonly();
    let kind_and_reserved_bits = builder.ins().load(ir::types::I32, flags, kind_addr, 0);
    let kind_mask = builder
        .ins()
        .iconst(ir::types::I32, i64::from(VMGcKind::MASK));
    let actual_kind = builder.ins().band(kind_and_reserved_bits, kind_mask);

    let expected_kind = builder
        .ins()
        .iconst(ir::types::I32, i64::from(expected_kind.as_u32()));

    // NB: Do a subtype check rather than a strict equality check. See
    // `VMGcKind::matches` for details.
    let and = builder.ins().band(actual_kind, expected_kind);
    let matches = builder.ins().icmp(IntCC::Equal, and, expected_kind);

    builder.ins().trapz(matches, TRAP_INTERNAL_ASSERT);
}

/// Read a struct field or array element from its raw address in the GC heap.
///
/// The given address MUST have already been bounds-checked via
/// `prepare_gc_ref_access`.
pub fn read_field_at_addr(
    func_env: &mut FuncEnvironment<'_>,
    builder: &mut FunctionBuilder<'_>,
    ty: WasmStorageType,
    addr: ir::Value,
    access: GcAccess,
    extension: Option<Extension>,
) -> WasmResult<ir::Value> {
    assert_eq!(extension.is_none(), matches!(ty, WasmStorageType::Val(_)));
    assert_eq!(
        extension.is_some(),
        matches!(ty, WasmStorageType::I8 | WasmStorageType::I16)
    );

    // Data inside GC objects is always little endian.
    let flags = func_env
        .gc_memflags(&mut builder.func, access)
        .with_endianness(ir::Endianness::Little);

    let value = match ty {
        WasmStorageType::I8 => builder.ins().load(ir::types::I8, flags, addr, 0),
        WasmStorageType::I16 => builder.ins().load(ir::types::I16, flags, addr, 0),
        WasmStorageType::Val(v) => match v {
            WasmValType::I32 => builder.ins().load(ir::types::I32, flags, addr, 0),
            WasmValType::I64 => builder.ins().load(ir::types::I64, flags, addr, 0),
            WasmValType::F32 => builder.ins().load(ir::types::F32, flags, addr, 0),
            WasmValType::F64 => builder.ins().load(ir::types::F64, flags, addr, 0),
            WasmValType::V128 => builder.ins().load(ir::types::I8X16, flags, addr, 0),
            WasmValType::Ref(r) => match r.heap_type.top() {
                WasmHeapTopType::Any | WasmHeapTopType::Extern | WasmHeapTopType::Exn => {
                    gc_compiler(func_env)?
                        .translate_read_gc_reference(func_env, builder, r, addr, flags)?
                }
                WasmHeapTopType::Func => {
                    let expected_ty = match r.heap_type {
                        WasmHeapType::Func => ModuleInternedTypeIndex::reserved_value(),
                        WasmHeapType::ConcreteFunc(ty) => ty.unwrap_module_type_index(),
                        WasmHeapType::NoFunc => {
                            let null = builder.ins().iconst(func_env.pointer_type(), 0);
                            if !r.nullable {
                                // Because `nofunc` is uninhabited, and this
                                // reference is non-null, this is unreachable
                                // code. Unconditionally trap via conditional
                                // trap instructions to avoid inserting block
                                // terminators in the middle of this block.
                                builder.ins().trapz(null, TRAP_INTERNAL_ASSERT);
                            }
                            return Ok(null);
                        }
                        _ => unreachable!("not a function heap type"),
                    };
                    let expected_ty = builder
                        .ins()
                        .iconst(ir::types::I32, i64::from(expected_ty.as_bits()));

                    let vmctx = func_env.vmctx_val(&mut builder.cursor());

                    let func_ref_id = builder.ins().load(ir::types::I32, flags, addr, 0);
                    let get_interned_func_ref = func_env
                        .builtin_functions
                        .get_interned_func_ref(builder.func);

                    let call_inst = builder
                        .ins()
                        .call(get_interned_func_ref, &[vmctx, func_ref_id, expected_ty]);
                    builder.func.dfg.first_result(call_inst)
                }
                WasmHeapTopType::Cont => read_cont_ref_at_addr(func_env, builder, addr, flags)?,
            },
        },
    };

    let value = match extension {
        Some(Extension::Sign) => builder.ins().sextend(ir::types::I32, value),
        Some(Extension::Zero) => builder.ins().uextend(ir::types::I32, value),
        None => value,
    };

    Ok(value)
}

pub fn intern_func_ref(
    func_env: &mut FuncEnvironment<'_>,
    builder: &mut FunctionBuilder<'_>,
    ref_type: WasmRefType,
    func_ref: ir::Value,
) -> WasmResult<ir::Value> {
    assert_eq!(ref_type.heap_type.top(), WasmHeapTopType::Func);

    let vmctx = func_env.vmctx_val(&mut builder.cursor());

    let intern_func_ref_for_gc_heap = func_env
        .builtin_functions
        .intern_func_ref_for_gc_heap(builder.func);

    let func_ref = if ref_type.heap_type == WasmHeapType::NoFunc {
        let null = builder.ins().iconst(func_env.pointer_type(), 0);
        if !ref_type.nullable {
            // Because `nofunc` is uninhabited, and this reference is
            // non-null, this is unreachable code. Unconditionally trap
            // via conditional trap instructions to avoid inserting
            // block terminators in the middle of this block.
            builder.ins().trapz(null, TRAP_INTERNAL_ASSERT);
        }
        null
    } else {
        func_ref
    };

    // Convert the raw `funcref` into a `FuncRefTableId` for use in the
    // GC heap.
    let call_inst = builder
        .ins()
        .call(intern_func_ref_for_gc_heap, &[vmctx, func_ref]);
    let func_ref_id = builder.func.dfg.first_result(call_inst);
    Ok(builder.ins().ireduce(ir::types::I32, func_ref_id))
}

fn intern_cont_ref(
    func_env: &mut FuncEnvironment<'_>,
    builder: &mut FunctionBuilder<'_>,
    ref_type: WasmRefType,
    contobj: ir::Value,
) -> ir::Value {
    assert_eq!(ref_type.heap_type.top(), WasmHeapTopType::Cont);

    if ref_type.heap_type == WasmHeapType::NoCont {
        let zero = builder.ins().iconst(ir::types::I32, 0);

        if !ref_type.nullable {
            builder.ins().trapz(zero, TRAP_INTERNAL_ASSERT);
        }

        return zero;
    }

    let (revision, contref) = fatpointer::deconstruct(func_env, &mut builder.cursor(), contobj);
    let vmctx = func_env.vmctx_val(&mut builder.cursor());
    let intern = func_env
        .builtin_functions
        .intern_contref_for_gc_heap(builder.func);
    let call = builder.ins().call(intern, &[vmctx, contref, revision]);
    let id = builder.func.dfg.first_result(call);
    builder.ins().ireduce(ir::types::I32, id)
}

fn read_cont_ref_at_addr(
    func_env: &mut FuncEnvironment<'_>,
    builder: &mut FunctionBuilder<'_>,
    addr: ir::Value,
    flags: ir::MemFlagsData,
) -> WasmResult<ir::Value> {
    let id = builder.ins().load(ir::types::I32, flags, addr, 0);

    // We either create or fetch an existing stack slot to hold the raw
    // continuation object, and pass its address as the out parameter to the
    // builtin.
    let pointer_type = func_env.pointer_type();
    let layout = func_env.offsets.ptr.vm_raw_cont_obj();
    let slot_size = u32::from(layout.size());
    let slot_align = u8::try_from(layout.align().trailing_zeros()).unwrap();
    let contref_offset = layout.contref();
    let revision_offset = layout.revision();

    let slot = func_env.get_or_create_contref_stack_slot(
        builder,
        ir::StackSlotData::new(ir::StackSlotKind::ExplicitSlot, slot_size, slot_align),
    );
    let out_result = builder.ins().stack_addr(pointer_type, slot, 0);

    let vmctx = func_env.vmctx_val(&mut builder.cursor());
    let get = func_env
        .builtin_functions
        .get_interned_contref(builder.func);
    builder.ins().call(get, &[vmctx, id, out_result]);

    let region = func_env.alias_regions.stack_slot_region(builder.func, slot);
    let flags = ir::MemFlagsData::trusted().with_alias_region(Some(region));
    let contref = builder
        .ins()
        .load(pointer_type, flags, out_result, contref_offset);
    let revision = builder
        .ins()
        .load(pointer_type, flags, out_result, revision_offset);
    Ok(fatpointer::construct(
        func_env,
        &mut builder.cursor(),
        revision,
        contref,
    ))
}

fn write_cont_ref_at_addr(
    func_env: &mut FuncEnvironment<'_>,
    builder: &mut FunctionBuilder<'_>,
    ref_type: WasmRefType,
    flags: ir::MemFlagsData,
    field_addr: ir::Value,
    contobj: ir::Value,
) {
    let id = intern_cont_ref(func_env, builder, ref_type, contobj);
    builder.ins().store(flags, id, field_addr, 0);
}

fn write_func_ref_at_addr(
    func_env: &mut FuncEnvironment<'_>,
    builder: &mut FunctionBuilder<'_>,
    ref_type: WasmRefType,
    flags: ir::MemFlagsData,
    field_addr: ir::Value,
    func_ref: ir::Value,
) -> WasmResult<()> {
    // Convert the raw `funcref` into a `FuncRefTableId` for use in the
    // GC heap.
    let func_ref_id = intern_func_ref(func_env, builder, ref_type, func_ref)?;

    // Store the id in the field.
    builder.ins().store(flags, func_ref_id, field_addr, 0);

    Ok(())
}

/// Offscript: the generational collector's biased card table
/// (`VMCopyingHeapData::card_table_biased`).
fn load_biased_card_table(
    func_env: &mut FuncEnvironment<'_>,
    builder: &mut FunctionBuilder<'_>,
) -> ir::Value {
    let vmctx = func_env.vmctx_val(&mut builder.cursor());
    let heap_data = func_env
        .alias_regions
        .vmctx()
        .gc_heap_data()
        .load(&mut builder.cursor(), vmctx);
    let mut load = func_env
        .alias_regions
        .vm_copying_heap_data()
        .card_table_biased()
        .to_deferred_load(&mut builder.func);
    let memory_tunables =
        wasmtime_environ::MemoryTunables::new(func_env.tunables, MemoryKind::GcHeap);
    // When the GC heap's base pointer cannot move, the fixed-size card table's
    // biased base (`card_table - (heap_base >> CARD_SHIFT)`) is immutable for
    // the lifetime of the store, so Cranelift can CSE and LICM-hoist it.
    if !func_env
        .tunables
        .gc_heap_memory_type()
        .memory_may_move(&memory_tunables)
    {
        load.flags.set_readonly();
        load.flags.set_can_move();
    }
    load.emit(&mut builder.cursor(), heap_data)
}

/// Offscript: the generational collector's write barrier. Mark the card of
/// the GC heap slot at the native address `field_addr`, into which a reference
/// was just stored: `card_table_biased[field_addr >> CARD_SHIFT] = 1`, which
/// is the card table's entry for the slot's heap index. The store came first,
/// so the slot is inside the heap, whose indices are 32-bit, and the card
/// table covers that whole index space. No branch.
fn emit_card_mark(
    func_env: &mut FuncEnvironment<'_>,
    builder: &mut FunctionBuilder<'_>,
    field_addr: ir::Value,
) -> WasmResult<ir::Inst> {
    let card = builder
        .ins()
        .ushr_imm_u(field_addr, i64::from(wasmtime_environ::copying::CARD_SHIFT));
    // A fixed GC heap's card table is at `UNIKERNEL_FIXED_GC_HEAP_BASE >>
    // CARD_SHIFT`, so the biased table is zero and the card is its address.
    let address = if func_env.tunables.unikernel_fixed_gc_heap {
        card
    } else {
        let table = load_biased_card_table(func_env, builder);
        builder.ins().iadd(table, card)
    };
    let dirty = builder.ins().iconst(ir::types::I8, 1);
    let region = func_env.alias_regions.gc_card_table_region(builder.func);
    let store = builder.ins().store(
        ir::MemFlagsData::trusted().with_alias_region(Some(region)),
        dirty,
        address,
        0,
    );
    Ok(store)
}

/// Offscript: the generational collector's barrier for a bulk copy of
/// references (`array.copy` as `memmove`): mark the cards of the `len` bytes
/// from the native address `addr` in the GC heap, one store per card.
pub(crate) fn emit_card_range_mark(
    func_env: &mut FuncEnvironment<'_>,
    builder: &mut FunctionBuilder<'_>,
    addr: ir::Value,
    len: ir::Value,
) -> WasmResult<()> {
    use wasmtime_environ::copying::{CARD_SHIFT, CARD_SIZE};
    let pointer_type = func_env.pointer_type();
    let end = builder.ins().iadd(addr, len);
    let first = builder.ins().ushr_imm_u(addr, i64::from(CARD_SHIFT));
    let end = builder.ins().iadd_imm(end, i64::from(CARD_SIZE - 1));
    let end_card = builder.ins().ushr_imm_u(end, i64::from(CARD_SHIFT));
    // As in `emit_card_mark`: a fixed GC heap's biased card table is zero.
    let table = (!func_env.tunables.unikernel_fixed_gc_heap)
        .then(|| load_biased_card_table(func_env, builder));
    let region = func_env.alias_regions.gc_card_table_region(builder.func);

    let head = builder.create_block();
    let body = builder.create_block();
    let done = builder.create_block();
    let card = builder.append_block_param(head, pointer_type);
    builder.ins().jump(head, &[first.into()]);
    builder.switch_to_block(head);
    let more = builder
        .ins()
        .icmp(ir::condcodes::IntCC::UnsignedLessThan, card, end_card);
    builder.ins().brif(more, body, &[], done, &[]);
    builder.switch_to_block(body);
    builder.seal_block(body);
    let address = match table {
        Some(table) => builder.ins().iadd(table, card),
        None => card,
    };
    let dirty = builder.ins().iconst(ir::types::I8, 1);
    builder.ins().store(
        ir::MemFlagsData::trusted().with_alias_region(Some(region)),
        dirty,
        address,
        0,
    );
    let next = builder.ins().iadd_imm(card, 1);
    builder.ins().jump(head, &[next.into()]);
    builder.seal_block(head);
    builder.switch_to_block(done);
    builder.seal_block(done);
    Ok(())
}

/// Offscript: whether a reference that compiled code stores into a GC object
/// is statically never a GC heap reference, so that the generational
/// collector's card mark can be left out: a minor collection only follows
/// heap references (`is_young` rejects null and every value with a
/// `VMGcRef::NOT_IN_HEAP_BITS` bit) from the old space's marked cards, and a
/// card left clean by such a store is one that no reference of interest was
/// stored into.
///
/// That holds for the bottom types (always null) and `i31ref`, for a constant
/// that is null or has a not-in-heap bit (a heap index is never a
/// compile-time constant, but this does not rely on it), and for an `or` with
/// such a constant (`ref.i31`, a small-integer immediate).
fn offscript_never_heap_reference(
    builder: &FunctionBuilder<'_>,
    ty: WasmRefType,
    value: ir::Value,
) -> bool {
    const NOT_IN_HEAP_BITS: u32 = I31_DISCRIMINANT | wasmtime_environ::SMALL_INTEGER_TAG;
    if matches!(
        ty.heap_type,
        WasmHeapType::I31 | WasmHeapType::None | WasmHeapType::NoExtern | WasmHeapType::NoExn
    ) {
        return true;
    }
    let func = &builder.func;
    let constant = |value: ir::Value| crate::bounds_checks::constant_u32(func, value);
    let value = func.dfg.resolve_aliases(value);
    if let Some(bits) = constant(value) {
        return bits == 0 || bits & NOT_IN_HEAP_BITS != 0;
    }
    match func.dfg.value_def(value).inst().map(|inst| func.dfg.insts[inst]) {
        Some(ir::InstructionData::Binary {
            opcode: ir::Opcode::Bor,
            args,
        }) => args
            .iter()
            .any(|&arg| constant(arg).is_some_and(|bits| bits & NOT_IN_HEAP_BITS != 0)),
        _ => false,
    }
}

/// Offscript: whether a fresh array's initialization (`array.new`,
/// `array.new_default`, `array.new_fixed`) stores through the address that
/// its inline allocation computed, without the null, bounds and heap-range
/// checks of a general access (`OFFSCRIPT_FRESH_ARRAY_INIT=0` restores
/// them, for measurement).
fn offscript_fresh_array_init() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OFFSCRIPT_FRESH_ARRAY_INIT").as_deref() != Ok("0"))
}

/// Offscript: fill the `len` elements of an array that was just allocated
/// at native address `object` with `elem`. This is `translate_entity_fill`'s
/// work (through `emit_raw_array_or_table_fill`) without its checks: the
/// array is not null, exactly `len` elements long, and its allocation placed
/// it inside the GC heap (the inline path checked the bump region's end, the
/// libcall returned a valid object), so neither the bounds check (with its
/// null check and length load) nor the defensive heap-range check can fail.
/// The fill itself is the same: `memset` (inline zero words for at most 128
/// bytes) when the value is a repeated byte, otherwise a loop of
/// initializing stores; funcref arrays keep `emit_raw_array_or_table_fill`
/// (their value is interned once, by a libcall).
fn fill_fresh_array(
    func_env: &mut FuncEnvironment<'_>,
    builder: &mut FunctionBuilder<'_>,
    array: ir::Value,
    ty: ModuleInternedTypeIndex,
    object: ir::Value,
    elem: ir::Value,
    len: ir::Value,
) -> WasmResult<()> {
    let (base_size, elem_size) = {
        let layout = func_env.array_layout(ty)?;
        (layout.base_size, layout.elem_size)
    };
    let pointer_type = func_env.pointer_type();
    let elems = builder.ins().iadd_imm_s(object, i64::from(base_size));
    let len = uextend_i32_to_pointer_type(builder, pointer_type, len);
    let entity = CheckedEntity::Array {
        array,
        ty,
        initialized: false,
    };
    let elem_ty = func_env.types.unwrap_array(ty)?.0.element_type;
    if let WasmStorageType::Val(WasmValType::Ref(r)) = elem_ty
        && r.heap_type.top() == WasmHeapTopType::Func
    {
        return func_env.emit_raw_array_or_table_fill(builder, entity, elems, elem, len);
    }
    let byte_len = builder.ins().imul_imm_s(len, i64::from(elem_size));
    let access = GcAccess::ArrayElements { ty };

    if entity.allows_memset(func_env)
        && let Some(byte) = func_env.fill_value_as_memset(builder, elem_ty, elem)
    {
        let zero = matches!(crate::bounds_checks::constant_u32(&builder.func, byte), Some(0));
        if !(zero && super::offscript_inline_zero_fill() && base_size % 8 == 0) {
            return func_env.raw_bulk_memory_operation(
                builder,
                super::BulkOp::MemoryFill {
                    dst: elems,
                    val: byte,
                    len: byte_len,
                },
            );
        }
        // As `emit_raw_array_or_table_fill`: up to 128 bytes of zeros as
        // 8-byte words (the object's size is a multiple of 8 and its
        // elements start on one, so the last word stays inside it), more
        // through the libcall.
        const INLINE_ZERO_MAX_BYTES: i64 = 128;
        let region = func_env
            .alias_regions
            .gc_access_region(builder.func, func_env.types, access);
        let flags = ir::MemFlagsData::trusted()
            .with_endianness(ir::Endianness::Little)
            .with_alias_region(Some(region));
        let current_block = builder.current_block().unwrap();
        let small_block = builder.create_block();
        let loop_block = builder.create_block();
        let libcall_block = builder.create_block();
        let continue_block = builder.create_block();
        builder.ensure_inserted_block();
        builder.insert_block_after(small_block, current_block);
        builder.insert_block_after(loop_block, small_block);
        builder.insert_block_after(libcall_block, loop_block);
        builder.insert_block_after(continue_block, libcall_block);
        builder.set_cold_block(libcall_block);
        let small = builder.ins().icmp_imm_u(
            IntCC::UnsignedLessThanOrEqual,
            byte_len,
            INLINE_ZERO_MAX_BYTES,
        );
        builder.ins().brif(small, small_block, &[], libcall_block, &[]);

        builder.switch_to_block(small_block);
        builder.seal_block(small_block);
        let end = builder.ins().iadd(elems, byte_len);
        let empty = builder.ins().icmp_imm_s(IntCC::Equal, byte_len, 0);
        builder
            .ins()
            .brif(empty, continue_block, &[], loop_block, &[elems.into()]);

        builder.switch_to_block(loop_block);
        let word = builder.append_block_param(loop_block, pointer_type);
        let zero = builder.ins().iconst(ir::types::I64, 0);
        builder.ins().store(flags, zero, word, 0);
        let next = builder.ins().iadd_imm_s(word, 8);
        let more = builder.ins().icmp(IntCC::UnsignedLessThan, next, end);
        builder
            .ins()
            .brif(more, loop_block, &[next.into()], continue_block, &[]);

        builder.switch_to_block(libcall_block);
        builder.seal_block(libcall_block);
        func_env.raw_bulk_memory_operation(
            builder,
            super::BulkOp::MemoryFill {
                dst: elems,
                val: byte,
                len: byte_len,
            },
        )?;
        builder.ins().jump(continue_block, &[]);

        builder.switch_to_block(continue_block);
        builder.seal_block(loop_block);
        builder.seal_block(continue_block);
        return Ok(());
    }

    // One initializing store per element (no barrier: the array is new).
    let current_block = builder.current_block().unwrap();
    let loop_block = builder.create_block();
    let continue_block = builder.create_block();
    builder.ensure_inserted_block();
    builder.insert_block_after(loop_block, current_block);
    builder.insert_block_after(continue_block, loop_block);
    let end = builder.ins().iadd(elems, byte_len);
    let empty = builder.ins().icmp_imm_s(IntCC::Equal, len, 0);
    builder
        .ins()
        .brif(empty, continue_block, &[], loop_block, &[elems.into()]);

    builder.switch_to_block(loop_block);
    let elem_addr = builder.append_block_param(loop_block, pointer_type);
    init_field_at_addr(func_env, builder, elem_ty, elem_addr, access, elem)?;
    let next = builder.ins().iadd_imm_s(elem_addr, i64::from(elem_size));
    let done = builder.ins().icmp(IntCC::Equal, next, end);
    builder
        .ins()
        .brif(done, continue_block, &[], loop_block, &[next.into()]);

    builder.switch_to_block(continue_block);
    builder.seal_block(loop_block);
    builder.seal_block(continue_block);
    Ok(())
}

pub fn init_field_at_addr(
    func_env: &mut FuncEnvironment<'_>,
    builder: &mut FunctionBuilder<'_>,
    field_ty: WasmStorageType,
    field_addr: ir::Value,
    access: GcAccess,
    new_val: ir::Value,
) -> WasmResult<()> {
    gc_compiler(func_env)?.init_field(func_env, builder, field_ty, field_addr, access, new_val)
}

pub fn write_field_at_addr(
    func_env: &mut FuncEnvironment<'_>,
    builder: &mut FunctionBuilder<'_>,
    field_ty: WasmStorageType,
    field_addr: ir::Value,
    access: GcAccess,
    new_val: ir::Value,
) -> WasmResult<()> {
    write_field_of(func_env, builder, None, field_ty, field_addr, access, new_val)
}

/// `write_field_at_addr` into a field of `object`, when the caller knows the
/// object (Offscript: for `elide_fresh_card_marks`).
fn write_field_of(
    func_env: &mut FuncEnvironment<'_>,
    builder: &mut FunctionBuilder<'_>,
    object: Option<ir::Value>,
    field_ty: WasmStorageType,
    field_addr: ir::Value,
    access: GcAccess,
    new_val: ir::Value,
) -> WasmResult<()> {
    // Data inside GC objects is always little endian.
    let flags = func_env
        .gc_memflags(&mut builder.func, access)
        .with_endianness(ir::Endianness::Little);

    match field_ty {
        WasmStorageType::I8 => {
            builder.ins().istore8(flags, new_val, field_addr, 0);
        }
        WasmStorageType::I16 => {
            builder.ins().istore16(flags, new_val, field_addr, 0);
        }
        WasmStorageType::Val(WasmValType::Ref(r)) => match r.heap_type.top() {
            WasmHeapTopType::Func => {
                write_func_ref_at_addr(func_env, builder, r, flags, field_addr, new_val)?
            }
            WasmHeapTopType::Extern | WasmHeapTopType::Any | WasmHeapTopType::Exn => {
                gc_compiler(func_env)?.translate_write_gc_reference(
                    func_env, builder, r, field_addr, new_val, flags,
                )?;
                if func_env.tunables.collector == Some(Collector::Generational)
                    && !offscript_never_heap_reference(builder, r, new_val)
                {
                    let store = emit_card_mark(func_env, builder, field_addr)?;
                    if let Some(object) = object {
                        func_env.stacks.array_lengths.card_marks.push((store, object));
                    }
                }
            }
            WasmHeapTopType::Cont => {
                write_cont_ref_at_addr(func_env, builder, r, flags, field_addr, new_val)
            }
        },
        WasmStorageType::Val(_) => {
            assert_eq!(
                builder.func.dfg.value_type(new_val).bytes(),
                wasmtime_environ::byte_size_of_wasm_ty_in_gc_heap(&field_ty)
            );
            builder.ins().store(flags, new_val, field_addr, 0);
        }
    }
    Ok(())
}

pub fn translate_struct_new(
    func_env: &mut FuncEnvironment<'_>,
    builder: &mut FunctionBuilder<'_>,
    struct_type_index: TypeIndex,
    fields: &[ir::Value],
) -> WasmResult<ir::Value> {
    // Offscript: a Number that is a small integer is created as an
    // immediate (`wasmtime_environ::offscript_small_integers`), so that
    // equal small integers are always the same reference. The value must
    // convert to an `i32` and back to the same bits, which excludes
    // fractions, NaN and -0, and lie in the immediate range.
    let interned = func_env.module.types[struct_type_index].unwrap_module_type_index();
    if wasmtime_environ::offscript_small_integers()
        && wasmtime_environ::offscript_is_number_type(&func_env.types[interned])
    {
        let bias = i64::from(wasmtime_environ::SMALL_INTEGER_BIAS);
        let value = fields[0];
        // A value just converted from an `i32` is that integer: only the
        // range is in question.
        let source = match builder.func.dfg.value_def(value) {
            ir::ValueDef::Result(inst, 0) => match builder.func.dfg.insts[inst] {
                // Module initializers contain many boxed numeric constants.
                // Make the same bitwise decision at compile time, before
                // emitting the allocation, slow path and merge block.
                ir::InstructionData::UnaryIeee64 {
                    opcode: ir::Opcode::F64const,
                    imm,
                } => {
                    let n = f64::from_bits(imm.bits()) as i32;
                    let limit = wasmtime_environ::SMALL_INTEGER_BIAS;
                    if (-limit..limit).contains(&n) && f64::from(n).to_bits() == imm.bits() {
                        let bits = (n.cast_unsigned() << 2) | wasmtime_environ::SMALL_INTEGER_TAG;
                        return Ok(builder.ins().iconst(ir::types::I32, i64::from(bits)));
                    }
                    return gc_compiler(func_env)?.alloc_struct(
                        func_env, builder, struct_type_index, fields,
                    );
                }
                ir::InstructionData::Unary { opcode, arg }
                    if builder.func.dfg.value_type(arg) == ir::types::I32
                        && matches!(opcode, ir::Opcode::FcvtFromSint | ir::Opcode::FcvtFromUint) =>
                {
                    Some((arg, opcode == ir::Opcode::FcvtFromSint))
                }
                _ => None,
            },
            _ => None,
        };
        let (integer, immediate) = match source {
            Some((integer, true)) => {
                let biased = builder.ins().iadd_imm_s(integer, bias);
                let in_range = builder
                    .ins()
                    .icmp_imm_u(ir::condcodes::IntCC::UnsignedLessThan, biased, 2 * bias);
                (integer, in_range)
            }
            Some((integer, false)) => {
                let in_range = builder
                    .ins()
                    .icmp_imm_u(ir::condcodes::IntCC::UnsignedLessThan, integer, bias);
                (integer, in_range)
            }
            None => {
                let integer = builder.ins().fcvt_to_sint_sat(ir::types::I32, value);
                let back = builder.ins().fcvt_from_sint(ir::types::F64, integer);
                let back_bits = builder.ins().bitcast(ir::types::I64, ir::MemFlagsData::new(), back);
                let bits = builder.ins().bitcast(ir::types::I64, ir::MemFlagsData::new(), value);
                let exact = builder.ins().icmp(ir::condcodes::IntCC::Equal, back_bits, bits);
                let biased = builder.ins().iadd_imm_s(integer, bias);
                let in_range = builder
                    .ins()
                    .icmp_imm_u(ir::condcodes::IntCC::UnsignedLessThan, biased, 2 * bias);
                (integer, builder.ins().band(exact, in_range))
            }
        };
        let immediate_block = builder.create_block();
        let boxed_block = builder.create_block();
        let continue_block = builder.create_block();
        builder.ins().brif(immediate, immediate_block, &[], boxed_block, &[]);

        builder.switch_to_block(immediate_block);
        builder.seal_block(immediate_block);
        let shifted = builder.ins().ishl_imm_u(integer, 2);
        let tagged = builder
            .ins()
            .bor_imm_u(shifted, i64::from(wasmtime_environ::SMALL_INTEGER_TAG));
        builder.ins().jump(continue_block, &[tagged.into()]);

        builder.switch_to_block(boxed_block);
        builder.seal_block(boxed_block);
        let boxed = gc_compiler(func_env)?.alloc_struct(func_env, builder, struct_type_index, &fields)?;
        builder.ins().jump(continue_block, &[boxed.into()]);

        builder.switch_to_block(continue_block);
        builder.seal_block(continue_block);
        let result = builder.append_block_param(continue_block, ir::types::I32);
        builder.declare_value_needs_stack_map(result);
        return Ok(result);
    }
    gc_compiler(func_env)?.alloc_struct(func_env, builder, struct_type_index, &fields)
}

fn default_value(
    cursor: &mut FuncCursor,
    func_env: &FuncEnvironment<'_>,
    ty: &WasmStorageType,
) -> ir::Value {
    match ty {
        WasmStorageType::I8 | WasmStorageType::I16 => cursor.ins().iconst(ir::types::I32, 0),
        WasmStorageType::Val(v) => match v {
            WasmValType::I32 => cursor.ins().iconst(ir::types::I32, 0),
            WasmValType::I64 => cursor.ins().iconst(ir::types::I64, 0),
            WasmValType::F32 => cursor.ins().f32const(0.0),
            WasmValType::F64 => cursor.ins().f64const(0.0),
            WasmValType::V128 => {
                let c = cursor.func.dfg.constants.insert(vec![0; 16].into());
                cursor.ins().vconst(ir::types::I8X16, c)
            }
            WasmValType::Ref(r) => {
                assert!(r.nullable);
                if r.heap_type.top() == WasmHeapTopType::Cont {
                    let zero = cursor.ins().iconst(func_env.pointer_type(), 0);
                    return fatpointer::construct(func_env, cursor, zero, zero);
                }
                let (ty, needs_stack_map) = func_env.reference_type(r.heap_type);

                // NB: The collector doesn't need to know about null references.
                let _ = needs_stack_map;

                cursor.ins().iconst(ty, 0)
            }
        },
    }
}

pub fn translate_struct_new_default(
    func_env: &mut FuncEnvironment<'_>,
    builder: &mut FunctionBuilder<'_>,
    struct_type_index: TypeIndex,
) -> WasmResult<ir::Value> {
    let interned_ty = func_env.module.types[struct_type_index].unwrap_module_type_index();
    let struct_ty = func_env.types.unwrap_struct(interned_ty)?;
    let fields = struct_ty
        .fields
        .iter()
        .map(|f| default_value(&mut builder.cursor(), func_env, &f.element_type))
        .collect::<StructFieldsVec>();
    gc_compiler(func_env)?.alloc_struct(func_env, builder, struct_type_index, &fields)
}

pub fn translate_struct_get(
    func_env: &mut FuncEnvironment<'_>,
    builder: &mut FunctionBuilder<'_>,
    struct_type_index: TypeIndex,
    field_index: u32,
    struct_ref: ir::Value,
    extension: Option<Extension>,
) -> WasmResult<ir::Value> {
    log::trace!(
        "translate_struct_get({struct_type_index:?}, {field_index:?}, {struct_ref:?}, {extension:?})"
    );

    // Offscript: no `trapz` when the reference is known not to be null
    // (`offscript_gc_access`).
    trap_null_access(func_env, builder, struct_ref);

    let field_index = usize::try_from(field_index).unwrap();
    let interned_type_index = func_env.module.types[struct_type_index].unwrap_module_type_index();

    // Offscript: an immediate Number's value is its payload, not a field
    // in the heap (`wasmtime_environ::offscript_small_integers`).
    if wasmtime_environ::offscript_small_integers()
        && wasmtime_environ::offscript_is_number_type(&func_env.types[interned_type_index])
    {
        let immediate_block = builder.create_block();
        let boxed_block = builder.create_block();
        let continue_block = builder.create_block();
        // The reference is of the Number type (never an `i31`, so bit 0 is 0):
        // testing `SMALL_INTEGER_MASK` (`0b11`) matches the canonical mask used
        // by `translate_ref_test`, so `branch_facts` elides this branch and
        // shares `gc_heap_base` after a Number type test.
        let is_immediate = builder
            .ins()
            .band_imm_u(struct_ref, i64::from(wasmtime_environ::SMALL_INTEGER_MASK));
        builder.ins().brif(is_immediate, immediate_block, &[], boxed_block, &[]);

        builder.switch_to_block(immediate_block);
        builder.seal_block(immediate_block);
        let integer = builder.ins().sshr_imm_u(struct_ref, 2);
        let value = builder.ins().fcvt_from_sint(ir::types::F64, integer);
        builder.ins().jump(continue_block, &[value.into()]);

        builder.switch_to_block(boxed_block);
        builder.seal_block(boxed_block);
        let struct_layout = func_env.struct_or_exn_layout(interned_type_index);
        let struct_size = struct_layout.size;
        let field_offset = struct_layout.fields[field_index].offset;
        let field_ty = func_env.types.unwrap_struct(interned_type_index)?.fields[field_index];
        let field_size = wasmtime_environ::byte_size_of_wasm_ty_in_gc_heap(&field_ty.element_type);
        let field_addr = func_env.prepare_gc_ref_access(
            builder,
            struct_ref,
            BoundsCheck::StaticObjectField {
                offset: field_offset,
                access_size: u8::try_from(field_size).unwrap(),
                object_size: struct_size,
            },
        );
        let value = read_field_at_addr(
            func_env,
            builder,
            field_ty.element_type,
            field_addr,
            GcAccess::StructField {
                ty: interned_type_index,
                field: u32::try_from(field_index).unwrap(),
            },
            extension,
        )?;
        builder.ins().jump(continue_block, &[value.into()]);

        builder.switch_to_block(continue_block);
        builder.seal_block(continue_block);
        return Ok(builder.append_block_param(continue_block, ir::types::F64));
    }

    emit_gc_kind_assert(func_env, builder, struct_ref, VMGcKind::StructRef);

    let struct_layout = func_env.struct_or_exn_layout(interned_type_index);
    let struct_size = struct_layout.size;

    let field_offset = struct_layout.fields[field_index].offset;
    let field_ty = &func_env.types.unwrap_struct(interned_type_index)?.fields[field_index];
    let field_size = wasmtime_environ::byte_size_of_wasm_ty_in_gc_heap(&field_ty.element_type);
    assert!(field_offset + field_size <= struct_size);

    let field_addr = func_env.prepare_gc_ref_access(
        builder,
        struct_ref,
        BoundsCheck::StaticObjectField {
            offset: field_offset,
            access_size: u8::try_from(field_size).unwrap(),
            object_size: struct_size,
        },
    );

    let result = read_field_at_addr(
        func_env,
        builder,
        field_ty.element_type,
        field_addr,
        GcAccess::StructField {
            ty: interned_type_index,
            field: u32::try_from(field_index).unwrap(),
        },
        extension,
    );
    log::trace!("translate_struct_get(..) -> {result:?}");
    result
}

pub fn translate_struct_set(
    func_env: &mut FuncEnvironment<'_>,
    builder: &mut FunctionBuilder<'_>,
    struct_type_index: TypeIndex,
    field_index: u32,
    struct_ref: ir::Value,
    new_val: ir::Value,
) -> WasmResult<()> {
    log::trace!(
        "translate_struct_set({struct_type_index:?}, {field_index:?}, struct_ref: {struct_ref:?}, new_val: {new_val:?})"
    );

    // Offscript: see `translate_struct_get` about the `trapz`.
    trap_null_access(func_env, builder, struct_ref);

    emit_gc_kind_assert(func_env, builder, struct_ref, VMGcKind::StructRef);

    let field_index = usize::try_from(field_index).unwrap();
    let interned_type_index = func_env.module.types[struct_type_index].unwrap_module_type_index();

    let struct_layout = func_env.struct_or_exn_layout(interned_type_index);
    let struct_size = struct_layout.size;

    let field_offset = struct_layout.fields[field_index].offset;
    let field_ty = &func_env.types.unwrap_struct(interned_type_index)?.fields[field_index];
    let field_size = wasmtime_environ::byte_size_of_wasm_ty_in_gc_heap(&field_ty.element_type);
    assert!(field_offset + field_size <= struct_size);

    let field_addr = func_env.prepare_gc_ref_access(
        builder,
        struct_ref,
        BoundsCheck::StaticObjectField {
            offset: field_offset,
            access_size: u8::try_from(field_size).unwrap(),
            object_size: struct_size,
        },
    );

    write_field_of(
        func_env,
        builder,
        Some(struct_ref),
        field_ty.element_type,
        field_addr,
        GcAccess::StructField {
            ty: interned_type_index,
            field: u32::try_from(field_index).unwrap(),
        },
        new_val,
    )?;

    log::trace!("translate_struct_set: finished");
    Ok(())
}

pub fn translate_exn_unbox(
    func_env: &mut FuncEnvironment<'_>,
    builder: &mut FunctionBuilder<'_>,
    tag_index: TagIndex,
    exn_ref: ir::Value,
) -> WasmResult<SmallVec<[ir::Value; 4]>> {
    log::trace!("translate_exn_unbox({tag_index:?}, {exn_ref:?})");

    // We know that the `exn_ref` is not null because we reach this
    // operation only in catch blocks, and throws are initiated from
    // runtime code that checks for nulls first.

    // Get the GcExceptionLayout associated with this tag's
    // function type, and generate loads for each field.
    let exception_ty_idx = func_env
        .exception_type_from_tag(tag_index)
        .unwrap_module_type_index();
    let exception_ty = func_env.types.unwrap_exn(exception_ty_idx)?;
    let exn_layout = func_env.struct_or_exn_layout(exception_ty_idx);
    let exn_size = exn_layout.size;

    // Gather accesses first because these require a borrow on
    // `func_env`, which we later mutate below via
    // `prepare_gc_ref_access()`.
    let mut accesses: SmallVec<[_; 4]> = smallvec![];
    for (i, (field_ty, field_layout)) in exception_ty
        .fields
        .iter()
        .zip(exn_layout.fields.iter())
        .enumerate()
    {
        accesses.push((
            u32::try_from(i).unwrap(),
            field_layout.offset,
            field_ty.element_type,
        ));
    }

    let mut result = smallvec![];
    for (field_index, field_offset, field_ty) in accesses {
        let field_size = wasmtime_environ::byte_size_of_wasm_ty_in_gc_heap(&field_ty);
        assert!(field_offset + field_size <= exn_size);
        let field_addr = func_env.prepare_gc_ref_access(
            builder,
            exn_ref,
            BoundsCheck::StaticObjectField {
                offset: field_offset,
                access_size: u8::try_from(field_size).unwrap(),
                object_size: exn_size,
            },
        );

        let value = read_field_at_addr(
            func_env,
            builder,
            field_ty,
            field_addr,
            GcAccess::ExnPayload {
                exn_ty: exception_ty_idx,
                field: field_index,
            },
            None,
        )?;
        result.push(value);
    }

    log::trace!("translate_exn_unbox(..) -> {result:?}");
    Ok(result)
}

pub fn translate_exn_throw(
    func_env: &mut FuncEnvironment<'_>,
    builder: &mut FunctionBuilder<'_>,
    tag_index: TagIndex,
    args: &[ir::Value],
) -> WasmResult<()> {
    let exnref = translate_exn_new(func_env, builder, tag_index, args)?;
    translate_exn_throw_ref(func_env, builder, exnref)
}

pub fn translate_exn_new(
    func_env: &mut FuncEnvironment<'_>,
    builder: &mut FunctionBuilder<'_>,
    tag_index: TagIndex,
    args: &[ir::Value],
) -> WasmResult<ir::Value> {
    let (instance_id, defined_tag_id) = func_env.get_instance_and_tag(builder, tag_index);
    gc_compiler(func_env)?.alloc_exn(
        func_env,
        builder,
        tag_index,
        args,
        instance_id,
        defined_tag_id,
    )
}

pub fn translate_exn_throw_ref(
    func_env: &mut FuncEnvironment<'_>,
    builder: &mut FunctionBuilder<'_>,
    exnref: ir::Value,
) -> WasmResult<()> {
    let builtin = func_env.builtin_functions.throw_ref(builder.func);
    let vmctx = func_env.vmctx_val(&mut builder.cursor());
    translate_throwing_builtin(func_env, builder, builtin, &[vmctx, exnref])
}

/// Re-raise the exception currently pending in the VM context.
///
/// Continuation stacks catch native unwinding at their array-call boundary.
/// When control returns to a parent continuation, this emits a new throwing
/// callsite with that parent's Wasm exception handlers attached.
pub fn translate_raise(
    func_env: &mut FuncEnvironment<'_>,
    builder: &mut FunctionBuilder<'_>,
) -> WasmResult<()> {
    let builtin = func_env.builtin_functions.raise(builder.func);
    let vmctx = func_env.vmctx_val(&mut builder.cursor());
    translate_throwing_builtin(func_env, builder, builtin, &[vmctx])
}

fn translate_throwing_builtin(
    func_env: &mut FuncEnvironment<'_>,
    builder: &mut FunctionBuilder<'_>,
    builtin: ir::FuncRef,
    args: &[ir::Value],
) -> WasmResult<()> {
    let sig = builder.func.dfg.ext_funcs[builtin].signature;
    let vmctx = func_env.vmctx_val(&mut builder.cursor());

    // Generate a `try_call` with handlers from the current stack. Both
    // `throw_ref` and `raise` deliberately throw, so local Wasm handlers must
    // be attached to these callsites like they are to ordinary throwing calls.
    let continuation = builder.create_block();
    let current_block = builder.current_block().unwrap();
    builder.insert_block_after(continuation, current_block);
    let continuation_call = builder.func.dfg.block_call(continuation, &[]);
    let mut table_items = vec![ExceptionTableItem::Context(vmctx)];
    for (tag, block) in func_env.stacks.handlers.handlers() {
        let block_call = builder
            .func
            .dfg
            .block_call(block, &[BlockArg::TryCallExn(0)]);
        table_items.push(match tag {
            Some(tag) => ExceptionTableItem::Tag(tag, block_call),
            None => ExceptionTableItem::Default(block_call),
        });
    }
    let etd = ExceptionTableData::new(sig, continuation_call, table_items);
    let et = builder.func.dfg.exception_tables.push(etd);

    builder.ins().try_call(builtin, args, et);

    builder.switch_to_block(continuation);
    builder.seal_block(continuation);
    func_env.trap(builder, crate::TRAP_UNREACHABLE);

    Ok(())
}

pub fn translate_array_new(
    func_env: &mut FuncEnvironment<'_>,
    builder: &mut FunctionBuilder,
    array_type_index: TypeIndex,
    elem: ir::Value,
    len: ir::Value,
) -> WasmResult<ir::Value> {
    log::trace!("translate_array_new({array_type_index:?}, {elem:?}, {len:?})");
    let cost = func_env
        .tunables
        .operator_cost
        .variable()
        .array_new_per_element;
    let fuel = func_env.pre_translate_bulk_op(builder, len, cost);

    let (result, object) =
        gc_compiler(func_env)?.alloc_uninit_array_raw(func_env, builder, array_type_index, len)?;
    let ty = func_env.module.types[array_type_index].unwrap_module_type_index();
    match object {
        Some(object) if offscript_fresh_array_init() => {
            fill_fresh_array(func_env, builder, result, ty, object, elem, len)?;
        }
        _ => {
            let zero = builder.ins().iconst(ir::types::I32, 0);
            func_env.translate_entity_fill(
                builder,
                CheckedEntity::Array {
                    array: result,
                    ty,
                    initialized: false,
                },
                zero,
                elem,
                len,
            )?;
        }
    }
    func_env.post_translate_bulk_op(builder, fuel)?;
    log::trace!("translate_array_new(..) -> {result:?}");
    Ok(result)
}

pub fn translate_array_new_default(
    func_env: &mut FuncEnvironment<'_>,
    builder: &mut FunctionBuilder,
    array_type_index: TypeIndex,
    len: ir::Value,
) -> WasmResult<ir::Value> {
    log::trace!("translate_array_new_default({array_type_index:?}, {len:?})");
    let cost = func_env
        .tunables
        .operator_cost
        .variable()
        .array_new_default_per_element;
    let fuel = func_env.pre_translate_bulk_op(builder, len, cost);

    let interned_ty = func_env.module.types[array_type_index].unwrap_module_type_index();
    let array_ty = func_env.types.unwrap_array(interned_ty)?;
    let (result, object) =
        gc_compiler(func_env)?.alloc_uninit_array_raw(func_env, builder, array_type_index, len)?;
    log::trace!("translate_array_new_default(..) -> {result:?}");
    let elem = default_value(&mut builder.cursor(), func_env, &array_ty.0.element_type);
    match object {
        Some(object) if offscript_fresh_array_init() => {
            fill_fresh_array(func_env, builder, result, interned_ty, object, elem, len)?;
        }
        _ => {
            let zero = builder.ins().iconst(ir::types::I32, 0);
            func_env.translate_entity_fill(
                builder,
                CheckedEntity::Array {
                    array: result,
                    ty: interned_ty,
                    initialized: false,
                },
                zero,
                elem,
                len,
            )?;
        }
    }
    func_env.post_translate_bulk_op(builder, fuel)?;
    Ok(result)
}

pub fn translate_array_new_fixed(
    func_env: &mut FuncEnvironment<'_>,
    builder: &mut FunctionBuilder,
    array_type_index: TypeIndex,
    elems: &[ir::Value],
) -> WasmResult<ir::Value> {
    log::trace!("translate_array_new_fixed({array_type_index:?}, {elems:?})");
    let len = builder
        .ins()
        .iconst(ir::types::I32, i64::try_from(elems.len()).unwrap());
    let (result, object) =
        gc_compiler(func_env)?.alloc_uninit_array_raw(func_env, builder, array_type_index, len)?;
    log::trace!("translate_array_new_fixed(..) -> {result:?}");
    let ty = func_env.module.types[array_type_index].unwrap_module_type_index();
    let array_ty = func_env.types.unwrap_array(ty)?;
    // Offscript: the elements of the fresh array are at constant offsets
    // from the address its allocation computed, all in bounds. A funcref
    // element's interning is a libcall, so those keep the checked path.
    let is_funcref = matches!(
        array_ty.0.element_type,
        WasmStorageType::Val(WasmValType::Ref(r)) if r.heap_type.top() == WasmHeapTopType::Func
    );
    let is_contref = matches!(
        array_ty.0.element_type,
        WasmStorageType::Val(WasmValType::Ref(r)) if r.heap_type.top() == WasmHeapTopType::Cont
    );
    let object = object.filter(|_| offscript_fresh_array_init() && !is_funcref);
    let (elem_size, base_size) = {
        let layout = func_env.array_layout(ty)?;
        (layout.elem_size, layout.base_size)
    };
    let can_coalesce_pairs = object.is_some()
        && !is_contref
        && elem_size == 4
        && base_size % 8 == 0
        && func_env.isa.triple().architecture == target_lexicon::Architecture::X86_64
        && matches!(
            func_env.tunables.collector,
            Some(Collector::Copying | Collector::MarkCompact | Collector::Generational)
        );
    let pair_flags = can_coalesce_pairs.then(|| {
        func_env
            .gc_memflags(&mut builder.func, GcAccess::ArrayElements { ty })
            .with_endianness(ir::Endianness::Little)
    });

    let mut i = 0;
    while i < elems.len() {
        if let (Some(object), Some(flags)) = (object, pair_flags)
            && i + 1 < elems.len()
            && i % 2 == 0
            && let (Some(lo), Some(hi)) = (
                constant_u32_eval(&builder.func, elems[i], 3),
                constant_u32_eval(&builder.func, elems[i + 1], 3),
            )
        {
            let combined = (u64::from(hi) << 32 | u64::from(lo)) as i64;
            // Only coalesce when the 64-bit constant fits in a sign-extended
            // 32-bit immediate (e.g. `(const_i31, null)` or `(0, 0)`), so x64
            // emits one `movq $imm32, disp(%reg)` instead of two `movl`s.
            if i32::try_from(combined).is_ok() {
                let offset =
                    u64::from(base_size) + u64::try_from(i).unwrap() * u64::from(elem_size);
                let val = builder.ins().iconst(ir::types::I64, combined);
                builder
                    .ins()
                    .store(flags, val, object, i32::try_from(offset).unwrap());
                i += 2;
                continue;
            }
        }
        let elem = &elems[i];
        let addr = match object {
            Some(object) => {
                let offset =
                    u64::from(base_size) + u64::try_from(i).unwrap() * u64::from(elem_size);
                builder
                    .ins()
                    .iadd_imm_s(object, i64::try_from(offset).unwrap())
            }
            None => {
                let index = builder
                    .ins()
                    .iconst(ir::types::I32, i64::try_from(i).unwrap());
                array_elem_addr(func_env, builder, ty, result, index)?
            }
        };
        gc_compiler(func_env)?.init_field(
            func_env,
            builder,
            array_ty.0.element_type,
            addr,
            GcAccess::ArrayElements { ty },
            *elem,
        )?;
        i += 1;
    }
    Ok(result)
}

pub fn translate_array_len(
    func_env: &mut FuncEnvironment<'_>,
    builder: &mut FunctionBuilder,
    array_ref: ir::Value,
) -> WasmResult<ir::Value> {
    log::trace!("translate_array_len({array_ref:?})");

    // Offscript: see `translate_struct_get` about the `trapz`.
    trap_null_access(func_env, builder, array_ref);

    let len_offset = gc_compiler(func_env)?.layouts().array_length_field_offset();
    let len_field = func_env.prepare_gc_ref_access(
        builder,
        array_ref,
        // Note: We can't bounds check the whole array object's size because we
        // don't know its length yet. Chicken and egg problem.
        BoundsCheck::StaticOffset {
            offset: len_offset,
            access_size: u8::try_from(ir::types::I32.bytes()).unwrap(),
        },
    );
    let flags = func_env
        .gc_memflags(&mut builder.func, GcAccess::ArrayLength)
        .with_readonly();
    let result = builder.ins().load(ir::types::I32, flags, len_field, 0);
    if let Some((header, non_null)) = func_env.stacks.array_lengths.param_info(array_ref) {
        let load = builder.func.dfg.value_def(result).unwrap_inst();
        func_env
            .stacks
            .array_lengths
            .loads
            .push((header, array_ref, non_null, load));
    }
    log::trace!("translate_array_len(..) -> {result:?}");
    Ok(result)
}

/// Offscript: what `hoist_loop_array_lengths` needs, gathered while a
/// function is translated. Empty unless the function has loops that read an
/// array-typed local.
#[derive(Default)]
pub(crate) struct LoopArrayLengths {
    /// Each reachable Wasm loop's header and its preheader, the block whose
    /// `jump` enters the loop (no other block outside the loop branches to
    /// its header), with the number of blocks created while the loop was
    /// translated (its body, nested loops and exits; `u32::MAX` until its
    /// `end`).
    preheaders: std::collections::HashMap<ir::Block, (ir::Block, u32)>,
    /// Loop-header parameters that `local.get` returned for a local whose
    /// type is a subtype of `(ref null array)`, with their header and whether
    /// the local is proven non-null at loop entry (statically or via
    /// `CastFacts` in the preheader).
    params: std::collections::HashMap<ir::Value, (ir::Block, bool)>,
    /// The array length loads of such parameters: header, reference, non-null
    /// at entry, load.
    loads: Vec<(ir::Block, ir::Value, bool, ir::Inst)>,
    /// Offscript: the generational collector's card marks of `struct.set`
    /// and `array.set` (the card's store and the object stored into), for
    /// `elide_fresh_card_marks`.
    card_marks: Vec<(ir::Inst, ir::Value)>,
    /// Offscript: objects allocated inline under the generational
    /// collector, with the block that defines each (its allocation's merge
    /// block, of which the reference is a parameter).
    fresh: std::collections::HashMap<ir::Value, ir::Block>,
}

impl LoopArrayLengths {
    pub(crate) fn clear(&mut self) {
        self.preheaders.clear();
        self.params.clear();
        self.loads.clear();
        self.card_marks.clear();
        self.fresh.clear();
    }

    /// Offscript: record an inline allocation's result (see `fresh`).
    pub(crate) fn record_fresh(&mut self, gc_ref: ir::Value, block: ir::Block) {
        if offscript_elide_fresh_card_marks() {
            self.fresh.insert(gc_ref, block);
        }
    }

    pub(crate) fn record_loop(&mut self, header: ir::Block, preheader: ir::Block, blocks: usize) {
        if offscript_hoist_array_lengths_mode() != HoistArrayLengthsMode::Off {
            // Until the loop's `end`, `u32::MAX - blocks` (the count is
            // `blocks_at_end - blocks_now`).
            let start = u32::try_from(blocks).unwrap_or(u32::MAX);
            self.preheaders.insert(header, (preheader, u32::MAX - start));
        }
    }

    pub(crate) fn end_loop(&mut self, header: ir::Block, blocks: usize) {
        if let Some((_, size)) = self.preheaders.get_mut(&header) {
            let start = u32::MAX - *size;
            *size = u32::try_from(blocks).unwrap_or(u32::MAX).saturating_sub(start);
        }
    }

    pub(crate) fn is_loop_header(&self, block: ir::Block) -> bool {
        !self.preheaders.is_empty() && self.preheaders.contains_key(&block)
    }

    pub(crate) fn record_param(&mut self, param: ir::Value, header: ir::Block, non_null: bool) {
        match offscript_hoist_array_lengths_mode() {
            HoistArrayLengthsMode::Off => {}
            HoistArrayLengthsMode::NonNullOnly => {
                if non_null {
                    self.params.insert(param, (header, true));
                }
            }
            HoistArrayLengthsMode::All => {
                self.params.insert(param, (header, non_null));
            }
        }
    }

    fn param_info(&self, value: ir::Value) -> Option<(ir::Block, bool)> {
        if self.params.is_empty() {
            return None;
        }
        self.params.get(&value).copied()
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HoistArrayLengthsMode {
    /// Disabled (`OFFSCRIPT_HOIST_ARRAY_LENGTHS=0`).
    Off,
    /// Default: hoist only array references proven non-null at loop entry
    /// (statically `(ref $Arr)` or via `CastFacts` in the preheader).
    NonNullOnly,
    /// Opt-in (`OFFSCRIPT_HOIST_ARRAY_LENGTHS=1`): also hoist nullable array
    /// locals (relying on a nonzero initial GC heap).
    All,
}

/// Offscript: whether loop-invariant array lengths are loaded once before
/// the loop (`hoist_loop_array_lengths`). Defaults to hoisting only non-null
/// proven array references; `OFFSCRIPT_HOIST_ARRAY_LENGTHS=0` disables it and
/// `OFFSCRIPT_HOIST_ARRAY_LENGTHS=1` also hoists nullable array locals.
fn offscript_hoist_array_lengths_mode() -> HoistArrayLengthsMode {
    static MODE: std::sync::OnceLock<HoistArrayLengthsMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("OFFSCRIPT_HOIST_ARRAY_LENGTHS").as_deref() {
        Ok("0") => HoistArrayLengthsMode::Off,
        Ok("1") => HoistArrayLengthsMode::All,
        _ => HoistArrayLengthsMode::NonNullOnly,
    })
}

/// Offscript: how many length loads of one array a loop needs before its
/// length is hoisted (`OFFSCRIPT_HOIST_ARRAY_LENGTHS_MIN`, default 2).
fn offscript_min_hoisted_loads() -> u32 {
    static MIN: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var("OFFSCRIPT_HOIST_ARRAY_LENGTHS_MIN")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(2)
    })
}

/// Offscript: the largest loop, in blocks created while translating it,
/// that an array length is hoisted out of
/// (`OFFSCRIPT_HOIST_ARRAY_LENGTHS_MAX_BLOCKS`, falling back to
/// `OFFSCRIPT_LICM_MAX_LOOP_BLOCKS`, default 128; 0: no limit). Larger
/// dispatch loops carry too much register pressure to hold extra hoisted
/// lengths across the loop.
fn offscript_hoist_max_loop_blocks() -> u32 {
    static MAX: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *MAX.get_or_init(|| {
        let raw = std::env::var("OFFSCRIPT_HOIST_ARRAY_LENGTHS_MAX_BLOCKS")
            .ok()
            .or_else(|| std::env::var("OFFSCRIPT_LICM_MAX_LOOP_BLOCKS").ok())
            .and_then(|value| value.parse().ok())
            .unwrap_or(128);
        match raw {
            0 => u32::MAX - 1,
            limit => limit,
        }
    })
}

/// Offscript: load the length of an array that a loop reads through an
/// unchanged local once, in the loop's preheader, instead of on every access.
///
/// Cranelift cannot hoist the length load itself: it may trap (a corrupt
/// reference faults, with `TRAP_GC_HEAP_CORRUPT`), so it stays where Wasm put
/// it, and a pure (`notrap`, `can_move`) load could be moved above the type
/// test that makes its reference an array (casts answered by `cast_facts` keep
/// the tested `anyref` value). The translator knows more. A loop header's
/// parameter for a local whose declared type is an array type, once sealed as
/// trivial (the local is not changed in the loop), is an alias of the value
/// the local holds on entry, and by Wasm typing that value is null or an
/// array. So at the end of the preheader:
///
/// - a non-null reference is an array, and its length field lies inside it;
/// - null addresses the length offset (heap index 12), mapped once the GC heap exists
///   (allocated at instantiation for any module whose functions use it, at
///   least `gc_heap_initial_size` bytes, required here to be nonzero). The
///   loaded value is then unused: every access in the loop still checks for
///   null first;
/// - with a guard-covered heap (`index_space_slack`) the address is inside
///   the reservation whatever the reference is.
///
/// The hoisted load keeps the original's flags (readonly, the trap code, the
/// array-length alias region), and every length load of that reference in the
/// loop becomes an alias of it. An array's length never changes and a moving
/// collector keeps it, so the value stays right across safepoints in the
/// loop. Runs before `FunctionBuilder::finalize`, so the safepoint pass sees
/// the new use of the reference.
pub(crate) fn hoist_loop_array_lengths(
    func_env: &mut FuncEnvironment<'_>,
    builder: &mut FunctionBuilder<'_>,
) {
    elide_fresh_card_marks(func_env, builder);
    hoist_gc_metadata(func_env, builder);
    if func_env.stacks.array_lengths.loads.is_empty() {
        return;
    }
    let loads = core::mem::take(&mut func_env.stacks.array_lengths.loads);
    let has_initial_gc_heap = func_env.tunables.gc_heap_initial_size > 0;
    let usable = func_env.pointer_type() == ir::types::I64;
    let gc_heap = func_env.get_gc_heap(&mut builder.func);
    let gc_heap = func_env.heaps[gc_heap].clone();
    let Ok(len_offset) = gc_compiler(func_env).map(|gc| gc.layouts().array_length_field_offset()) else {
        return;
    };
    let covered = crate::bounds_checks::index_space_slack(func_env, &gc_heap)
        .is_some_and(|slack| u64::from(len_offset) + 4 <= slack);
    if !(usable && covered) {
        func_env.stacks.array_lengths.loads = loads;
        func_env.stacks.array_lengths.loads.clear();
        return;
    }
    use cranelift_codegen::cursor::Cursor;
    // A loop with one length load of the array gains no instruction from the
    // hoist on x64, where the load folds into the bounds check's `cmp`, and
    // pays one per entry (and a register across the loop): measured, that
    // was a net loss on short runtime loops. Two or more loads of the same
    // length per loop (`array.len` in the condition and an access, or
    // accesses on different paths) save at least one load per iteration.
    let preheaders = &func_env.stacks.array_lengths.preheaders;
    // The value each candidate's local holds on entry to its loop, with the
    // preheader's `jump`.
    let entries: Vec<Option<(ir::Value, ir::Inst)>> = loads
        .iter()
        .map(|&(header, param, non_null, load)| {
            if !non_null && !has_initial_gc_heap {
                return None;
            }
            let func = &builder.func;
            func.layout.inst_block(load)?;
            let (preheader, size) = *preheaders.get(&header)?;
            // A huge loop (the interpreter's dispatch loop): a length held in
            // a register across it costs more in spills than it saves, as the
            // egraph's LICM limit (`OFFSCRIPT_LICM_MAX_LOOP_BLOCKS`) found.
            if size > offscript_hoist_max_loop_blocks() {
                return None;
            }
            let jump = func.layout.last_inst(preheader)?;
            let ir::InstructionData::Jump { destination, .. } = func.dfg.insts[jump] else {
                return None;
            };
            if destination.block(&func.dfg.value_lists) != header {
                return None;
            }
            let value = func.dfg.resolve_aliases(param);
            // Still a parameter: the local changes in the loop.
            if value == param {
                return None;
            }
            match func.dfg.value_def(value) {
                // Equal throughout the loop to another of the header's
                // parameters (a local that copies another): on entry, the
                // argument the preheader passes for it.
                ir::ValueDef::Param(block, index) if block == header => {
                    match destination.args(&func.dfg.value_lists).nth(index) {
                        Some(ir::BlockArg::Value(arg)) => Some((func.dfg.resolve_aliases(arg), jump)),
                        _ => None,
                    }
                }
                ir::ValueDef::Result(inst, _) if func.layout.inst_block(inst) == Some(header) => None,
                // Otherwise the value reaches the header from the preheader,
                // so it is defined before the loop.
                _ => Some((value, jump)),
            }
        })
        .collect();
    let mut counts: std::collections::HashMap<(ir::Block, ir::Value), u32> =
        std::collections::HashMap::new();
    for (&(header, _, _, _), entry) in loads.iter().zip(&entries) {
        if let Some((value, _)) = *entry {
            *counts.entry((header, value)).or_default() += 1;
        }
    }
    let mut hoisted: std::collections::HashMap<(ir::Block, ir::Value), ir::Inst> =
        std::collections::HashMap::new();
    for (&(header, _, _, load), entry) in loads.iter().zip(&entries) {
        let Some((value, jump)) = *entry else {
            continue;
        };
        if counts[&(header, value)] < offscript_min_hoisted_loads() {
            continue;
        }
        let func = &mut builder.func;
        let first = match hoisted.entry((header, value)) {
            std::collections::hash_map::Entry::Occupied(entry) => *entry.get(),
            std::collections::hash_map::Entry::Vacant(entry) => {
                let srcloc = func.srcloc(load);
                let copy = func.dfg.clone_inst(load);
                let mut pos = FuncCursor::new(func).at_inst(jump);
                pos.set_srcloc(srcloc);
                let index = pos.ins().uextend(ir::types::I64, value);
                let address = crate::bounds_checks::compute_addr(
                    &mut pos,
                    &gc_heap,
                    ir::types::I64,
                    index,
                    len_offset,
                );
                pos.insert_inst(copy);
                pos.func.dfg.inst_args_mut(copy)[0] = address;
                *entry.insert(copy)
            }
        };
        let func = &mut builder.func;
        func.layout.remove_inst(load);
        func.dfg.replace_with_aliases(load, first);
    }
    func_env.stacks.array_lengths.loads = loads;
    func_env.stacks.array_lengths.loads.clear();
}

/// Keep one copy of GC metadata loads used across multiple blocks. The egraph
/// can rematerialize pure loads in sibling branches. Pinning the shared load
/// at their common dominator removes that duplication without extending its
/// live range all the way to function entry.
fn hoist_gc_metadata(func_env: &mut FuncEnvironment<'_>, builder: &mut FunctionBuilder<'_>) {
    use cranelift_codegen::cursor::Cursor;

    if !func_env.needs_gc_heap && func_env.gc_heap.is_none() {
        return;
    }
    let Some(vmctx) = builder.func.special_param(ir::ArgumentPurpose::VMContext) else {
        return;
    };

    let type_ids = func_env
        .alias_regions
        .vmctx()
        .type_ids()
        .to_deferred_load(builder.func);
    let store_context = func_env
        .alias_regions
        .vmctx()
        .store_context()
        .to_deferred_load(builder.func);
    let memory_tunables =
        wasmtime_environ::MemoryTunables::new(func_env.tunables, MemoryKind::GcHeap);
    let stable_base = !func_env.tunables.unikernel_fixed_gc_heap
        && !func_env
            .tunables
            .gc_heap_memory_type()
            .memory_may_move(&memory_tunables);
    let heap_base = stable_base.then(|| {
        func_env.alias_regions.vmstore_context_gc_heap_base_load(
            builder.func,
            ir::MemFlagsData::trusted().with_readonly().with_can_move(),
        )
    });

    let func = &builder.func;
    let matches_load = |inst, load: &Load| -> Option<ir::Value> {
        let ir::InstructionData::Load {
            opcode: ir::Opcode::Load,
            arg,
            offset,
            flags,
        } = func.dfg.insts[inst]
        else {
            return None;
        };
        (i32::from(offset) == i32::try_from(load.offset).unwrap()
            && func.dfg.mem_flags[flags] == load.flags
            && func.dfg.value_type(func.dfg.first_result(inst)) == load.ty)
            .then(|| func.dfg.resolve_aliases(arg))
    };

    let mut type_id_loads = SmallVec::<[_; 4]>::new();
    let mut heap_base_loads = SmallVec::<[_; 4]>::new();
    for block in func.layout.blocks() {
        for inst in func.layout.block_insts(block) {
            if matches_load(inst, &type_ids) == Some(vmctx) {
                type_id_loads.push((block, inst));
            } else if let Some(base) = &heap_base
                && let Some(arg) = matches_load(inst, base)
                && let Some(context_inst) = func.dfg.value_def(arg).inst()
                && matches_load(context_inst, &store_context) == Some(vmctx)
            {
                heap_base_loads.push((block, inst));
            }
        }
    }
    let across_blocks = |loads: &[(ir::Block, ir::Inst)]| matches!((loads.first(), loads.last()), (Some(first), Some(last)) if first.0 != last.0);
    if !across_blocks(&type_id_loads) && !across_blocks(&heap_base_loads) {
        return;
    }

    let cfg = cranelift_codegen::flowgraph::ControlFlowGraph::with_function(func);
    let domtree = cranelift_codegen::dominator_tree::DominatorTree::with_function(func, &cfg);
    let mut loops = cranelift_codegen::loop_analysis::LoopAnalysis::new();
    loops.compute(func, &cfg, &domtree);

    for (loads, metadata, context) in [
        (&mut type_id_loads, Some(type_ids), None),
        (&mut heap_base_loads, heap_base, Some(store_context)),
    ] {
        let Some(mut pinned) = metadata else {
            continue;
        };
        loads.retain(|(block, _)| domtree.is_reachable(*block));
        if !across_blocks(loads) {
            continue;
        }
        let mut common = loads[0].0;
        for &(block, _) in &loads[1..] {
            while !domtree.block_dominates(common, block) {
                common = domtree
                    .idom(common)
                    .expect("reachable blocks have a common dominator");
            }
        }
        while let Some(lp) = loops.innermost_loop(common) {
            let Some(parent) = domtree.idom(loops.loop_header(lp)) else {
                break;
            };
            common = parent;
        }

        // The first matching load in this block may have users before the
        // terminator. Insert before it when one exists.
        let Some(anchor) = loads
            .iter()
            .find(|&&(block, _)| block == common)
            .map(|&(_, inst)| inst)
            .or_else(|| builder.func.layout.last_inst(common))
        else {
            continue;
        };
        let srcloc = builder.func.srcloc(anchor);
        let mut cursor = FuncCursor::new(builder.func).at_inst(anchor);
        cursor.set_srcloc(srcloc);
        pinned.flags = ir::MemFlagsData::trusted()
            .with_readonly()
            .with_alias_region(pinned.flags.alias_region());
        let arg = context.map_or(vmctx, |load| load.emit(&mut cursor, vmctx));
        let value = pinned.emit(&mut cursor, arg);
        let replacement = cursor.func.dfg.value_def(value).unwrap_inst();
        for &(_, inst) in loads.iter() {
            cursor.func.layout.remove_inst(inst);
            cursor.func.dfg.replace_with_aliases(inst, replacement);
        }
    }
}

/// Offscript: whether `elide_fresh_card_marks` runs
/// (`OFFSCRIPT_FRESH_CARD_MARKS=1` keeps every card mark, for
/// measurement).
fn offscript_elide_fresh_card_marks() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OFFSCRIPT_FRESH_CARD_MARKS").as_deref() != Ok("1"))
}

/// Offscript: remove the generational collector's card marks of stores
/// into objects that the same function allocated inline, when no safepoint
/// can run between the allocation and the store.
///
/// A collector observes the heap only at safepoints, which are calls (an
/// allocation's slow path, libcalls, Wasm calls, epoch and fuel checks), so
/// a store that follows its object's allocation with no call on any path in
/// between is, to every collector, part of the object's initialization, and
/// compiled code initializes new objects without barriers: a young object is
/// traced when a minor collection promotes it, an object allocated directly
/// in the old space has all its cards marked by the host until the next
/// collection, and incremental marking traces the objects allocated since
/// its last slice at its next one. The store's other part, the reference
/// written to the slot, is unchanged; only the `card_table[slot >> 9] = 1`
/// byte store goes (its address arithmetic and table loads, unused, are not
/// lowered).
///
/// Runs on the finished function (before `FunctionBuilder::finalize`), since
/// a loop around the store can be closed after it is translated. A path that
/// re-enters the allocation's merge block allocates a new object, so the
/// paths that matter start there and do not pass through it again. The
/// search is bounded; a store it does not settle keeps its mark.
fn elide_fresh_card_marks(func_env: &mut FuncEnvironment<'_>, builder: &mut FunctionBuilder<'_>) {
    let state = &mut func_env.stacks.array_lengths;
    if state.card_marks.is_empty() || state.fresh.is_empty() {
        state.card_marks.clear();
        state.fresh.clear();
        return;
    }
    let card_marks = core::mem::take(&mut state.card_marks);
    let fresh = core::mem::take(&mut state.fresh);
    let func = &mut builder.func;
    let candidates: Vec<(ir::Inst, ir::Block)> = card_marks
        .iter()
        .filter_map(|&(store, object)| {
            let object = func.dfg.resolve_aliases(object);
            Some((store, *fresh.get(&object)?))
        })
        .filter(|&(store, _)| func.layout.inst_block(store).is_some())
        .collect();
    if !candidates.is_empty() {
        let cfg = cranelift_codegen::flowgraph::ControlFlowGraph::with_function(func);
        let removable: Vec<ir::Inst> = candidates
            .into_iter()
            .filter(|&(store, block)| no_safepoint_between(func, &cfg, block, store))
            .map(|(store, _)| store)
            .collect();
        for store in removable {
            func.layout.remove_inst(store);
        }
    }
    // Keep the allocations for the next function.
    let state = &mut func_env.stacks.array_lengths;
    state.card_marks = card_marks;
    state.card_marks.clear();
    state.fresh = fresh;
    state.fresh.clear();
}

/// Offscript: whether every path from the start of `start` (an
/// allocation's merge block) to `store` that does not pass through `start`
/// again is free of safepoints (`elide_fresh_card_marks`).
fn no_safepoint_between(
    func: &ir::Function,
    cfg: &cranelift_codegen::flowgraph::ControlFlowGraph,
    start: ir::Block,
    store: ir::Inst,
) -> bool {
    // Blocks searched backwards from the store's block, at most.
    const MAX_BLOCKS: usize = 64;
    let Some(store_block) = func.layout.inst_block(store) else {
        return false;
    };
    let is_safepoint = |inst: ir::Inst| {
        let opcode = func.dfg.insts[inst].opcode();
        opcode.is_call() || opcode == ir::Opcode::StackSwitch
    };
    let clean_before = |block: ir::Block, stop: Option<ir::Inst>| {
        func.layout
            .block_insts(block)
            .take_while(|&inst| Some(inst) != stop)
            .all(|inst| !is_safepoint(inst))
    };
    if store_block == start {
        return clean_before(start, Some(store));
    }
    if !clean_before(start, None) {
        return false;
    }
    // The blocks that reach the store's block without passing through
    // `start`. Each is on a path from `start` (whose definition of the
    // object dominates the store), so each must be free of safepoints. If
    // the store's block reaches itself that way, its instructions after the
    // store are on such a path too.
    let mut seen = std::collections::HashSet::new();
    let mut stack: Vec<ir::Block> = cfg.pred_iter(store_block).map(|p| p.block).collect();
    let mut cyclic = false;
    while let Some(block) = stack.pop() {
        if block == start {
            continue;
        }
        if block == store_block {
            cyclic = true;
            continue;
        }
        if !seen.insert(block) {
            continue;
        }
        if seen.len() > MAX_BLOCKS || !clean_before(block, None) {
            return false;
        }
        stack.extend(cfg.pred_iter(block).map(|p| p.block));
    }
    clean_before(store_block, if cyclic { None } else { Some(store) })
}

struct ArraySizeInfo {
    /// The `i32` size of the whole array object, in bytes.
    obj_size: ir::Value,

    /// The `i32` size of each one of the array's elements, in bytes.
    one_elem_size: ir::Value,

    /// The `i32` size of the array's base object, in bytes. This is also the
    /// offset from the start of the array object to its elements.
    base_size: ir::Value,
}

/// Emit code to get the dynamic size (in bytes) of a whole array object, along
/// with some other related bits.
fn emit_array_size_info(
    func_env: &mut FuncEnvironment<'_>,
    builder: &mut FunctionBuilder<'_>,
    array_type_index: ModuleInternedTypeIndex,
    // `i32` value containing the array's length.
    array_len: ir::Value,
) -> WasmResult<ArraySizeInfo> {
    let array_layout = func_env.array_layout(array_type_index)?;

    // Note that we check for overflow below because we can't trust the array's
    // length: it came from inside the GC heap.
    //
    // We check for 32-bit multiplication overflow by performing a 64-bit
    // multiplication and testing the high bits.
    let one_elem_size = builder
        .ins()
        .iconst(ir::types::I64, i64::from(array_layout.elem_size));
    let array_len = builder.ins().uextend(ir::types::I64, array_len);
    let all_elems_size = builder.ins().imul(one_elem_size, array_len);

    let high_bits = builder.ins().ushr_imm_u(all_elems_size, 32);
    builder.ins().trapnz(high_bits, TRAP_GC_HEAP_CORRUPT);

    let all_elems_size = builder.ins().ireduce(ir::types::I32, all_elems_size);
    let base_size = builder
        .ins()
        .iconst(ir::types::I32, i64::from(array_layout.base_size));
    let obj_size =
        builder
            .ins()
            .uadd_overflow_trap(all_elems_size, base_size, TRAP_GC_HEAP_CORRUPT);

    let one_elem_size = builder.ins().ireduce(ir::types::I32, one_elem_size);

    Ok(ArraySizeInfo {
        obj_size,
        one_elem_size,
        base_size,
    })
}

/// Get the bounds-checked address of an element in an array.
///
/// The emitted code will trap if `index >= array.length`.
///
/// Returns the `ir::Value` containing the address of the `index`th element in
/// the array. You may read or write a value of the array's element type at this
/// address. You may not use it for any other kind of access, nor reuse this
/// value across GC safepoints.
fn array_elem_addr(
    func_env: &mut FuncEnvironment<'_>,
    builder: &mut FunctionBuilder<'_>,
    array_type_index: ModuleInternedTypeIndex,
    array_ref: ir::Value,
    index: ir::Value,
) -> WasmResult<ir::Value> {
    // First, assert that `index < array.length`.
    //
    // This check is visible at the Wasm-semantics level.
    //
    // TODO: We should emit spectre-safe bounds checks for array accesses (if
    // configured) but we don't currently have a great way to do that here. The
    // proper solution is to use linear memories to back GC heaps and reuse the
    // code in `bounds_check.rs` to implement these bounds checks. That is all
    // planned, but not yet implemented.

    let len = translate_array_len(func_env, builder, array_ref).unwrap();

    let in_bounds = builder.ins().icmp(IntCC::UnsignedLessThan, index, len);
    func_env.trapz(builder, in_bounds, TRAP_ARRAY_OUT_OF_BOUNDS);

    // Offscript: when the GC heap's reservation and guard region cover the
    // whole 32-bit index space (so that field accesses need no bounds check),
    // the implementation-internal check below only has to keep the element
    // inside that space. Computed in 64 bits, `array_ref + base_size + index *
    // elem_size` cannot overflow, and an element that starts below 4 GiB ends
    // in bounds or in the guard region. That is one comparison instead of the
    // array size's overflow checks (a 64-bit multiplication and two checked
    // additions) and the object-end computation; a corrupt length still traps
    // with `TRAP_GC_HEAP_CORRUPT` before any access outside the GC heap.
    //
    // The address is not computed from the 64-bit `start`: if both the index
    // check and this one are mispredicted, a speculative access must stay
    // within the reservation and guard region, as the general path's 32-bit
    // arithmetic keeps it. It is the GC heap base plus `start`'s low 32 bits,
    // which equal `start` whenever the check passes, or, for a constant index
    // whose offset fits in the guard region beyond 4 GiB, plus the reference
    // and that constant offset (which the load folds in, as for a struct
    // field).
    let gc_heap = func_env.get_gc_heap(&mut builder.func);
    let gc_heap = func_env.heaps[gc_heap].clone();
    let array_layout = func_env.array_layout(array_type_index)?;
    let (elem_size, base_size) = (array_layout.elem_size, array_layout.base_size);
    let slack = crate::bounds_checks::index_space_slack(func_env, &gc_heap)
        .filter(|slack| u64::from(elem_size) <= *slack);
    if let (Some(slack), ir::types::I64) = (slack, func_env.pointer_type()) {
        let constant_offset = crate::bounds_checks::constant_u32(&builder.func, index)
            .map(|index| u64::from(index) * u64::from(elem_size) + u64::from(base_size))
            .and_then(|offset| u32::try_from(offset).ok())
            .filter(|offset| u64::from(*offset) + u64::from(elem_size) <= slack);
        if offscript_elide_gc_address_check() {
            // Offscript: no heap-range check. The address is formed so that
            // it cannot leave the reservation and guard region whatever the
            // array's length field says, so the check below only turns a
            // corrupt length into `TRAP_GC_HEAP_CORRUPT` instead of an access
            // elsewhere in the GC heap (or a fault in its unmapped tail),
            // which a corrupt reference in any struct field, read with no
            // check at all, already allows:
            //
            // - a constant index: the reference (32 bits) plus a constant
            //   offset with `offset + elem_size <= slack`, as a struct field;
            // - otherwise: the heap base plus `array_ref + base_size + index
            //   * elem_size` in wrapping 32-bit arithmetic, which is below
            //   4 GiB, so the access ends at most `elem_size <= slack` bytes
            //   past 4 GiB.
            //
            // For a valid array the 32-bit sum is the exact element offset:
            // `index < length` was checked above, and an allocated array lies
            // wholly inside the GC heap, whose indices are 32-bit, so the sum
            // is below the array's end and does not wrap. Under a mispredicted
            // index check the address is still inside the reservation, as
            // before. On x64 the sum is one 32-bit `lea`, which also
            // zero-extends it. `OFFSCRIPT_GC_ADDRESS_CHECK=1` restores the
            // check.
            let (address_index, address_offset) = match constant_offset {
                Some(offset) => (builder.ins().uextend(ir::types::I64, array_ref), offset),
                None => {
                    let offset = builder.ins().imul_imm_u(index, i64::from(elem_size));
                    let offset = builder.ins().iadd_imm_u(offset, i64::from(base_size));
                    let start = builder.ins().iadd(array_ref, offset);
                    (builder.ins().uextend(ir::types::I64, start), 0)
                }
            };
            return Ok(crate::bounds_checks::compute_addr(
                &mut builder.cursor(),
                &gc_heap,
                ir::types::I64,
                address_index,
                address_offset,
            ));
        }
        let index = builder.ins().uextend(ir::types::I64, index);
        let offset = builder.ins().imul_imm_u(index, i64::from(elem_size));
        let offset = builder.ins().iadd_imm_u(offset, i64::from(base_size));
        let array_ref = builder.ins().uextend(ir::types::I64, array_ref);
        let start = builder.ins().iadd(array_ref, offset);
        let outside = builder.ins().ushr_imm_u(start, 32);
        builder.ins().trapnz(outside, TRAP_GC_HEAP_CORRUPT);
        let (address_index, address_offset) = match constant_offset {
            Some(offset) => (array_ref, offset),
            None => {
                let start = builder.ins().ireduce(ir::types::I32, start);
                (builder.ins().uextend(ir::types::I64, start), 0)
            }
        };
        return Ok(crate::bounds_checks::compute_addr(
            &mut builder.cursor(),
            &gc_heap,
            ir::types::I64,
            address_index,
            address_offset,
        ));
    }

    // Compute the size (in bytes) of the whole array object.
    let ArraySizeInfo {
        obj_size,
        one_elem_size,
        base_size,
    } = emit_array_size_info(func_env, builder, array_type_index, len)?;

    // Compute the offset of the `index`th element within the array object.
    //
    // NB: no need to check for overflow here, since at this point we know that
    // `len * elem_size + base_size` did not overflow and `i < len`.
    let offset_in_elems = builder.ins().imul(index, one_elem_size);
    let offset_in_array = builder.ins().iadd(offset_in_elems, base_size);

    // Finally, use the object size and element offset we just computed to
    // perform our implementation-internal bounds checks.
    //
    // Checking the whole object's size, rather than the `index`th element's
    // size allows these bounds checks to be deduplicated across repeated
    // accesses to the same array at different indices.
    //
    // This check should not be visible to Wasm, and serve to protect us from
    // our own implementation bugs. The goal is to keep any potential widgets
    // confined within the GC heap, and turn what would otherwise be a security
    // vulnerability into a simple bug.
    //
    // TODO: Ideally we should fold the first Wasm-visible bounds check into
    // this internal bounds check, so that we aren't performing multiple,
    // redundant bounds checks. But we should figure out how to do this in a way
    // that doesn't defeat the object-size bounds checking's deduplication
    // mentioned above.
    Ok(func_env.prepare_gc_ref_access(
        builder,
        array_ref,
        BoundsCheck::DynamicObjectField {
            offset: offset_in_array,
            object_size: obj_size,
        },
    ))
}

pub fn translate_array_get(
    func_env: &mut FuncEnvironment<'_>,
    builder: &mut FunctionBuilder,
    array_type_index: TypeIndex,
    array_ref: ir::Value,
    index: ir::Value,
    extension: Option<Extension>,
) -> WasmResult<ir::Value> {
    log::trace!("translate_array_get({array_type_index:?}, {array_ref:?}, {index:?})");

    emit_gc_kind_assert(func_env, builder, array_ref, VMGcKind::ArrayRef);

    let array_type_index = func_env.module.types[array_type_index].unwrap_module_type_index();
    let elem_addr = array_elem_addr(func_env, builder, array_type_index, array_ref, index)?;

    let array_ty = func_env.types.unwrap_array(array_type_index)?;
    let elem_ty = array_ty.0.element_type;

    let result = read_field_at_addr(
        func_env,
        builder,
        elem_ty,
        elem_addr,
        GcAccess::ArrayElements {
            ty: array_type_index,
        },
        extension,
    )?;
    log::trace!("translate_array_get(..) -> {result:?}");
    Ok(result)
}

pub fn translate_array_set(
    func_env: &mut FuncEnvironment<'_>,
    builder: &mut FunctionBuilder,
    array_type_index: TypeIndex,
    array_ref: ir::Value,
    index: ir::Value,
    value: ir::Value,
) -> WasmResult<()> {
    log::trace!("translate_array_set({array_type_index:?}, {array_ref:?}, {index:?}, {value:?})");

    emit_gc_kind_assert(func_env, builder, array_ref, VMGcKind::ArrayRef);

    let array_type_index = func_env.module.types[array_type_index].unwrap_module_type_index();
    let elem_addr = array_elem_addr(func_env, builder, array_type_index, array_ref, index)?;

    let array_ty = func_env.types.unwrap_array(array_type_index)?;
    let elem_ty = array_ty.0.element_type;

    write_field_of(
        func_env,
        builder,
        Some(array_ref),
        elem_ty,
        elem_addr,
        GcAccess::ArrayElements {
            ty: array_type_index,
        },
        value,
    )?;

    log::trace!("translate_array_set: finished");
    Ok(())
}

pub fn translate_ref_test(
    func_env: &mut FuncEnvironment<'_>,
    builder: &mut FunctionBuilder<'_>,
    test_ty: WasmRefType,
    val: ir::Value,
    val_ty: WasmRefType,
) -> WasmResult<ir::Value> {
    log::trace!("translate_ref_test({test_ty:?}, {val:?})");

    // First special case: testing for references to bottom types.
    if test_ty.heap_type.is_bottom() {
        let result = if test_ty.nullable {
            // All null references (within the same type hierarchy) match null
            // references to the bottom type.
            func_env.translate_ref_is_null(builder.cursor(), val, val_ty)?
        } else {
            // `ref.test` is always false for non-nullable bottom types, as the
            // bottom types are uninhabited.
            builder.ins().iconst(ir::types::I32, 0)
        };
        log::trace!("translate_ref_test(..) -> {result:?}");
        return Ok(result);
    }

    // And because `ref.test heap_ty` is only valid on operands whose type is in
    // the same type hierarchy as `heap_ty`, if `heap_ty` is its hierarchy's top
    // type, we only need to worry about whether we are testing for nullability
    // or not.
    if test_ty.heap_type.is_top() {
        let result = if test_ty.nullable {
            builder.ins().iconst(ir::types::I32, 1)
        } else {
            let is_null = func_env.translate_ref_is_null(builder.cursor(), val, val_ty)?;
            let zero = builder.ins().iconst(ir::types::I32, 0);
            let one = builder.ins().iconst(ir::types::I32, 1);
            builder.ins().select(is_null, zero, one)
        };
        log::trace!("translate_ref_test(..) -> {result:?}");
        return Ok(result);
    }

    // `i31ref`s are a little interesting because they don't point to GC
    // objects; we test the bit pattern of the reference itself.
    if test_ty.heap_type == WasmHeapType::I31 {
        let i31_mask = builder.ins().iconst(
            ir::types::I32,
            i64::from(wasmtime_environ::I31_DISCRIMINANT),
        );
        let is_i31 = builder.ins().band(val, i31_mask);
        let result = if test_ty.nullable {
            let is_null = func_env.translate_ref_is_null(builder.cursor(), val, val_ty)?;
            builder.ins().bor(is_null, is_i31)
        } else {
            is_i31
        };
        log::trace!("translate_ref_test(..) -> {result:?}");
        return Ok(result);
    }

    // Otherwise, in the general case, we need to inspect our given object's
    // actual type, which may require i31/SMI-checking and null-checking it.

    let is_any_hierarchy = test_ty.heap_type.top() == WasmHeapTopType::Any;
    let small = wasmtime_environ::offscript_small_integers();
    let val_might_be_null = val_ty.nullable && !func_env.stacks.cast_facts.non_null(val, None);
    let val_might_be_low_bit = is_any_hierarchy
        && match val_ty.heap_type {
            WasmHeapType::Any | WasmHeapType::Eq => true,
            WasmHeapType::Struct => small,
            WasmHeapType::ConcreteStruct(ty) => {
                small && {
                    let sub = &func_env.types[ty.unwrap_module_type_index()];
                    !sub.is_final || wasmtime_environ::offscript_is_number_type(sub)
                }
            }
            WasmHeapType::Array | WasmHeapType::ConcreteArray(_) | WasmHeapType::None => false,
            _ => true,
        };

    let continue_block = builder.create_block();

    // MarkCompactHeap::initialize_null_header reserves granule zero with
    // no matching kind and a type index unequal to every registered type.
    // Only read it when the heap is already required at instantiation. An
    // otherwise heap-free module may test a null reference without ever
    // allocating a heap. Never pass the reserved index to is_subtype: a
    // non-final type needs the kind check below to reject null first.
    let check_kind_before_subtype = val_ty.heap_type == WasmHeapType::Any;
    let null_fails_header_test = !test_ty.nullable
        && (func_env.needs_gc_heap || func_env.module.needs_gc_heap)
        && matches!(
            func_env.tunables.collector,
            Some(Collector::MarkCompact | Collector::Generational)
        )
        && func_env.tunables.gc_heap_initial_size >= u64::from(wasmtime_environ::VM_GC_HEADER_SIZE)
        && match test_ty.heap_type {
            WasmHeapType::Eq | WasmHeapType::Struct | WasmHeapType::Array => true,
            WasmHeapType::ConcreteArray(ty) | WasmHeapType::ConcreteStruct(ty) => {
                check_kind_before_subtype || func_env.types[ty.unwrap_module_type_index()].is_final
            }
            _ => false,
        };

    // Keep canonical `val == 0` and `(val & mask) != 0` predicates for
    // branch_facts to thread across chains of tests, including Number.
    if val_might_be_null && !null_fails_header_test {
        let is_null = func_env.translate_ref_is_null(builder.cursor(), val, val_ty)?;
        let result_when_is_null = builder
            .ins()
            .iconst(ir::types::I32, test_ty.nullable as i64);
        let non_null_block = builder.create_block();
        builder.ins().brif(
            is_null,
            continue_block,
            &[result_when_is_null.into()],
            non_null_block,
            &[],
        );
        builder.switch_to_block(non_null_block);
        builder.seal_block(non_null_block);
    }

    if val_might_be_low_bit {
        let is_low_bit = if small {
            builder
                .ins()
                .band_imm_u(val, i64::from(wasmtime_environ::SMALL_INTEGER_MASK))
        } else {
            builder
                .ins()
                .band_imm_u(val, i64::from(wasmtime_environ::I31_DISCRIMINANT))
        };
        let number_or_struct = small
            && match test_ty.heap_type {
                WasmHeapType::Struct => true,
                WasmHeapType::ConcreteStruct(ty) => wasmtime_environ::offscript_is_number_type(
                    &func_env.types[ty.unwrap_module_type_index()],
                ),
                _ => false,
            };
        let not_low_bit_block = builder.create_block();
        if number_or_struct {
            let low_block = builder.create_block();
            builder
                .ins()
                .brif(is_low_bit, low_block, &[], not_low_bit_block, &[]);
            builder.switch_to_block(low_block);
            builder.seal_block(low_block);
            // Inside `low_block`, `(val & 3) != 0`, so `val` is either an `i31`
            // (bit 0 = 1) or an immediate Number (bit 1 = 1, bit 0 = 0).
            let result_when_low_bit = if matches!(
                val_ty.heap_type,
                WasmHeapType::Struct | WasmHeapType::ConcreteStruct(_)
            ) {
                builder.ins().iconst(ir::types::I32, 1)
            } else {
                let is_i31_bit = builder
                    .ins()
                    .band_imm_u(val, i64::from(wasmtime_environ::I31_DISCRIMINANT));
                let is_smi = builder.ins().icmp_imm_u(IntCC::Equal, is_i31_bit, 0);
                builder.ins().uextend(ir::types::I32, is_smi)
            };
            builder
                .ins()
                .jump(continue_block, &[result_when_low_bit.into()]);
        } else {
            let result_when_low_bit = builder.ins().iconst(
                ir::types::I32,
                i64::from(test_ty.heap_type == WasmHeapType::Eq),
            );
            builder.ins().brif(
                is_low_bit,
                continue_block,
                &[result_when_low_bit.into()],
                not_low_bit_block,
                &[],
            );
        }
        builder.switch_to_block(not_low_bit_block);
        builder.seal_block(not_low_bit_block);
    }

    // The operand now addresses an object or the reserved null header.
    // The loads retain their trap metadata and cannot move above the guards.
    log::trace!("translate_ref_test: header test");
    let check_header_kind = |func_env: &mut FuncEnvironment<'_>,
                             builder: &mut FunctionBuilder,
                             val: ir::Value,
                             expected_kind: VMGcKind|
     -> ir::Value {
        let kind_addr = func_env.prepare_gc_ref_access(
            builder,
            val,
            BoundsCheck::StaticObjectField {
                offset: wasmtime_environ::VM_GC_HEADER_KIND_OFFSET,
                access_size: wasmtime_environ::VM_GC_KIND_SIZE,
                object_size: wasmtime_environ::VM_GC_HEADER_SIZE,
            },
        );
        let kind_flags = func_env
            .gc_memflags(&mut builder.func, GcAccess::HeaderKind)
            .with_readonly();
        let actual_kind = builder.ins().load(ir::types::I32, kind_flags, kind_addr, 0);
        // Match the complete kind mask. The other bits are used by the GC.
        let expected_kind = builder
            .ins()
            .iconst(ir::types::I32, i64::from(expected_kind.as_u32()));
        let and = builder.ins().band(actual_kind, expected_kind);
        let kind_matches = builder.ins().icmp(IntCC::Equal, and, expected_kind);
        builder.ins().uextend(ir::types::I32, kind_matches)
    };
    let result = match test_ty.heap_type {
        WasmHeapType::Any
        | WasmHeapType::None
        | WasmHeapType::Extern
        | WasmHeapType::NoExtern
        | WasmHeapType::Func
        | WasmHeapType::NoFunc
        | WasmHeapType::Cont
        | WasmHeapType::NoCont
        | WasmHeapType::Exn
        | WasmHeapType::NoExn
        | WasmHeapType::I31 => unreachable!("handled top, bottom, and i31 types above"),

        // For these abstract but non-top and non-bottom types, we check the
        // `VMGcKind` that is in the object's header.
        WasmHeapType::Eq => check_header_kind(func_env, builder, val, VMGcKind::EqRef),
        WasmHeapType::Struct => check_header_kind(func_env, builder, val, VMGcKind::StructRef),
        WasmHeapType::Array => check_header_kind(func_env, builder, val, VMGcKind::ArrayRef),

        // For concrete types, we need to do a full subtype check between the
        // `VMSharedTypeIndex` in the object's header and the
        // `ModuleInternedTypeIndex` we have here.
        //
        // TODO: This check should ideally be done inline, but we don't have a
        // good way to access the `TypeRegistry`'s supertypes arrays from Wasm
        // code at the moment.
        WasmHeapType::ConcreteArray(ty)
        | WasmHeapType::ConcreteStruct(ty)
        | WasmHeapType::ConcreteExn(ty) => {
            // An `anyref` can be a host `externref` internalized by
            // `any.convert_extern`, and such an object's header holds the
            // reserved type index rather than a real one, so check the object's
            // kind before reading it.
            //
            // Offscript: unless the expected type is final. Then the subtype
            // check below is a comparison with the expected type's index,
            // which is a registered one and never the reserved index.
            let expected_is_final = func_env.types[ty.unwrap_module_type_index()].is_final;
            if check_kind_before_subtype && !expected_is_final {
                let expected_kind = match test_ty.heap_type {
                    WasmHeapType::ConcreteArray(_) => VMGcKind::ArrayRef,
                    WasmHeapType::ConcreteStruct(_) => VMGcKind::StructRef,
                    _ => unreachable!(
                        "checked all of the `any` hierarchy (top, bottom, and i31ref further above)"
                    ),
                };
                let kind_matches = check_header_kind(func_env, builder, val, expected_kind);
                let kind_matches_block = builder.create_block();
                let zero = builder.ins().iconst(ir::types::I32, 0);
                builder.ins().brif(
                    kind_matches,
                    kind_matches_block,
                    &[],
                    continue_block,
                    &[zero.into()],
                );
                builder.seal_block(kind_matches_block);
                builder.switch_to_block(kind_matches_block);
            }

            let expected_interned_ty = ty.unwrap_module_type_index();
            let expected_shared_ty =
                func_env.module_interned_to_shared_ty(&mut builder.cursor(), expected_interned_ty);

            let ty_addr = func_env.prepare_gc_ref_access(
                builder,
                val,
                BoundsCheck::StaticOffset {
                    offset: wasmtime_environ::VM_GC_HEADER_TYPE_INDEX_OFFSET,
                    access_size: func_env.offsets.size_of_vmshared_type_index(),
                },
            );
            let ty_flags = func_env
                .gc_memflags(&mut builder.func, GcAccess::HeaderTypeIndex)
                .with_readonly();
            let actual_shared_ty = builder.ins().load(ir::types::I32, ty_flags, ty_addr, 0);

            func_env.is_subtype(
                builder,
                actual_shared_ty,
                expected_shared_ty,
                expected_interned_ty,
            )
        }

        // Same as for concrete arrays and structs except that a `VMFuncRef`
        // doesn't begin with a `VMGcHeader` and is a raw pointer rather than GC
        // heap index.
        WasmHeapType::ConcreteFunc(ty) => {
            let expected_interned_ty = ty.unwrap_module_type_index();
            let expected_shared_ty =
                func_env.module_interned_to_shared_ty(&mut builder.cursor(), expected_interned_ty);

            let actual_shared_ty = func_env
                .alias_regions
                .vm_func_ref()
                .type_index()
                .load(&mut builder.cursor(), val);

            func_env.is_subtype(
                builder,
                actual_shared_ty,
                expected_shared_ty,
                expected_interned_ty,
            )
        }
        WasmHeapType::ConcreteCont(_) => {
            // TODO(#10248) GC integration for stack switching
            return stack_switching_unsupported();
        }
    };
    builder.ins().jump(continue_block, &[result.into()]);

    // Control flow join point with the result.
    builder.switch_to_block(continue_block);
    let result = builder.append_block_param(continue_block, ir::types::I32);
    log::trace!("translate_ref_test(..) -> {result:?}");

    builder.seal_block(continue_block);

    Ok(result)
}

/// Offscript: evaluate a compile-time `u32` constant, folding simple shift/or
/// expressions such as `ref.i31(i32.const k)` before the egraph pass runs.
fn constant_u32_eval(func: &ir::Function, value: ir::Value, depth: u8) -> Option<u32> {
    let value = func.dfg.resolve_aliases(value);
    if let Some(c) = crate::bounds_checks::constant_u32(func, value) {
        return Some(c);
    }
    if depth == 0 {
        return None;
    }
    let inst = func.dfg.value_def(value).inst()?;
    match func.dfg.insts[inst] {
        ir::InstructionData::Binary {
            opcode: ir::Opcode::Ishl,
            args,
        } => {
            let lhs = constant_u32_eval(func, args[0], depth - 1)?;
            let rhs = constant_u32_eval(func, args[1], depth - 1)?;
            Some(lhs.wrapping_shl(rhs))
        }
        ir::InstructionData::Binary {
            opcode: ir::Opcode::Bor,
            args,
        } => {
            let lhs = constant_u32_eval(func, args[0], depth - 1)?;
            let rhs = constant_u32_eval(func, args[1], depth - 1)?;
            Some(lhs | rhs)
        }
        _ => None,
    }
}

/// Offscript: whether a GC array element address in a guard-covered GC heap
/// is formed without the heap-range check (`array_elem_addr`).
/// `OFFSCRIPT_GC_ADDRESS_CHECK=1` keeps the check, for measurement.
fn offscript_elide_gc_address_check() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OFFSCRIPT_GC_ADDRESS_CHECK").as_deref() != Ok("1"))
}

/// Offscript: trap if a struct or array access's reference is null, unless
/// it is known not to be (`offscript_gc_access` in `code_translator.rs`).
fn trap_null_access(
    func_env: &mut FuncEnvironment<'_>,
    builder: &mut FunctionBuilder<'_>,
    gc_ref: ir::Value,
) {
    if func_env.stacks.cast_facts.non_null_access != Some(gc_ref) {
        func_env.trapz(builder, gc_ref, crate::TRAP_NULL_REFERENCE);
    }
}

fn uextend_i32_to_pointer_type(
    builder: &mut FunctionBuilder,
    pointer_type: ir::Type,
    value: ir::Value,
) -> ir::Value {
    assert_eq!(builder.func.dfg.value_type(value), ir::types::I32);
    match pointer_type {
        ir::types::I32 => value,
        ir::types::I64 => builder.ins().uextend(ir::types::I64, value),
        _ => unreachable!(),
    }
}

/// Emit CLIF to compute an array object's total size, given the dynamic length
/// in its initialization.
///
/// Traps if the size overflows.
fn emit_array_size(
    func_env: &mut FuncEnvironment<'_>,
    builder: &mut FunctionBuilder<'_>,
    array_layout: &GcArrayLayout,
    len: ir::Value,
) -> ir::Value {
    let base_size = builder
        .ins()
        .iconst(ir::types::I32, i64::from(array_layout.base_size));

    // `elems_size = len * elem_size`
    //
    // Check for multiplication overflow and trap if it occurs, since that
    // means Wasm is attempting to allocate an array that is larger than our
    // implementation limits. (Note: there is no standard implementation
    // limit for array length beyond `u32::MAX`.)
    //
    // We implement this check by encoding our logically-32-bit operands as
    // i64 values, doing a 64-bit multiplication, and then checking the high
    // 32 bits of the multiplication's result. If the high 32 bits are not
    // all zeros, then the multiplication overflowed.
    debug_assert_eq!(builder.func.dfg.value_type(len), ir::types::I32);
    let len = builder.ins().uextend(ir::types::I64, len);
    let elems_size_64 = builder
        .ins()
        .imul_imm_s(len, i64::from(array_layout.elem_size));
    let high_bits = builder.ins().ushr_imm_u(elems_size_64, 32);
    func_env.trapnz(builder, high_bits, crate::TRAP_ALLOCATION_TOO_LARGE);
    let elems_size = builder.ins().ireduce(ir::types::I32, elems_size_64);

    // And if adding the base size and elements size overflows, then the
    // allocation is too large.
    let size = func_env.uadd_overflow_trap(
        builder,
        base_size,
        elems_size,
        crate::TRAP_ALLOCATION_TOO_LARGE,
    );

    size
}

/// Common helper for struct-field initialization that can be reused across
/// collectors.
fn initialize_struct_fields(
    func_env: &mut FuncEnvironment<'_>,
    builder: &mut FunctionBuilder<'_>,
    struct_ty: ModuleInternedTypeIndex,
    raw_ptr_to_struct: ir::Value,
    field_values: &[ir::Value],
) -> WasmResult<()> {
    let struct_layout = func_env.struct_or_exn_layout(struct_ty);
    let struct_size = struct_layout.size;
    let field_offsets: SmallVec<[_; 8]> = struct_layout.fields.iter().map(|f| f.offset).collect();
    assert_eq!(field_offsets.len(), field_values.len() + usize::from(struct_layout.is_exception || struct_layout.offscript_wrapper));
    let private_author=struct_layout.offscript_wrapper;
    let identity_offset=(struct_layout.is_exception||private_author).then(|| *field_offsets.last().unwrap());

    assert!(!func_env.types[struct_ty].composite_type.shared);
    // Struct and exception payloads use different alias region keys.
    let (fields, is_exn) = match &func_env.types[struct_ty].composite_type.inner {
        WasmCompositeInnerType::Struct(s) => (&s.fields, false),
        WasmCompositeInnerType::Exn(e) => (&e.fields, true),
        _ => panic!("Not a struct or exception type"),
    };

    let field_types: SmallVec<[_; 8]> = fields.iter().cloned().collect();
    assert_eq!(field_types.len(), field_values.len());

    for (i, ((ty, val), offset)) in field_types
        .into_iter()
        .zip(field_values)
        .zip(field_offsets)
        .enumerate()
    {
        let size_of_access = wasmtime_environ::byte_size_of_wasm_ty_in_gc_heap(&ty.element_type);
        assert!(offset + size_of_access <= struct_size);
        let field_addr = builder
            .ins()
            .iadd_imm_s(raw_ptr_to_struct, i64::from(offset));
        let field = u32::try_from(i).unwrap();
        let access = if is_exn {
            GcAccess::ExnPayload {
                exn_ty: struct_ty,
                field,
            }
        } else {
            GcAccess::StructField {
                ty: struct_ty,
                field,
            }
        };
        gc_compiler(func_env)?.init_field(
            func_env,
            builder,
            ty.element_type,
            field_addr,
            access,
            *val,
        )?;
    }

    if let Some(offset)=identity_offset {
        // Fresh objects have no JS wrapper. Use a plain null initialization;
        // no prior edge exists and no GC can run during field initialization.
        let zero=builder.ins().iconst(ir::types::I32,0);
        // Reserved field indices distinguish private traced edges from every public payload.
        let field=if private_author {u32::MAX}else{field_values.len() as u32};
        let flags=func_env.gc_memflags(&mut builder.func,GcAccess::ExnPayload {exn_ty:struct_ty,field});
        builder.ins().store(flags,zero,raw_ptr_to_struct,i32::try_from(offset).unwrap());
    }
    Ok(())
}

impl FuncEnvironment<'_> {
    /// Flags to use for a memory access of the given part of a GC object.
    ///
    /// These accesses aren't expected to trap, but retain internal assertion
    /// metadata to report if such a trap happens. This is here to ensure that
    /// in the face of GC heap corruption that there's no possible UB within
    /// Cranelift and/or the runtime.
    fn gc_memflags(&mut self, func: &mut ir::Function, access: GcAccess) -> ir::MemFlagsData {
        let region = self
            .alias_regions
            .gc_access_region(func, self.types, access);
        ir::MemFlagsData::new()
            .with_trap_code(Some(crate::TRAP_GC_HEAP_CORRUPT))
            .with_alias_region(Some(region))
    }

    fn gc_layout(&mut self, type_index: ModuleInternedTypeIndex) -> &GcLayout {
        // Lazily compute and cache the layout.
        if !self.ty_to_gc_layout.contains_key(&type_index) {
            let ty = &self.types[type_index].composite_type;
            let mut layout = gc_compiler(self)
                .unwrap()
                .layouts()
                .gc_layout(ty)
                .expect("gc_layout should not OOM at compile time")
                .expect("should only call `FuncEnvironment::gc_layout` for GC types");
            if self.types.offscript_author_gc_enabled() {layout=layout.offscript_author_wrapper().expect("author wrapper layout");}
            self.ty_to_gc_layout.insert(type_index, layout);
        }

        self.ty_to_gc_layout.get(&type_index).unwrap()
    }

    /// Get the `GcArrayLayout` for the array type at the given `type_index`.
    pub(crate) fn array_layout(
        &mut self,
        type_index: ModuleInternedTypeIndex,
    ) -> WasmResult<&GcArrayLayout> {
        Ok(self.gc_layout(type_index).unwrap_array())
    }

    /// Get the `GcStructLayout` for the struct or exception type at the given `type_index`.
    fn struct_or_exn_layout(&mut self, type_index: ModuleInternedTypeIndex) -> &GcStructLayout {
        let result = self.gc_layout(type_index).unwrap_struct();
        result
    }

    /// Get or create the global for our GC heap's base pointer.
    /// Get the GC heap's base.
    pub(crate) fn get_gc_heap_base(
        &mut self,
        builder: &mut FunctionBuilder,
    ) -> WasmResult<ir::Value> {
        if self.tunables.unikernel_fixed_gc_heap {
            return Ok(builder.ins().iconst(
                self.fixed_gc_heap_pointer_type(),
                wasmtime_environ::copying::UNIKERNEL_FIXED_GC_HEAP_BASE as i64,
            ));
        }
        let mut flags = ir::MemFlagsData::trusted();
        let memory_tunables =
            wasmtime_environ::MemoryTunables::new(self.tunables, MemoryKind::GcHeap);

        // If the memory cannot move (i.e. its base pointer cannot change across
        // calls) then the base pointer is readonly and this load instruction
        // can move (i.e. can be LICM'd out of a loop body).
        if !self
            .tunables
            .gc_heap_memory_type()
            .memory_may_move(&memory_tunables)
        {
            flags.set_readonly();
            flags.set_can_move();
        }

        let store_context_ptr = self.get_vmstore_context_ptr(builder);
        Ok(self.alias_regions.vmstore_context_gc_heap_base(
            &mut builder.cursor(),
            flags,
            store_context_ptr,
        ))
    }

    /// Get the GC heap's bound.
    pub(crate) fn get_gc_heap_bound(
        &mut self,
        builder: &mut FunctionBuilder,
    ) -> WasmResult<ir::Value> {
        let store_context_ptr = self.get_vmstore_context_ptr(builder);
        Ok(self
            .alias_regions
            .vmstore_context_gc_heap_current_length(&mut builder.cursor(), store_context_ptr))
    }

    /// Offscript: the pointer type of a GC heap at a fixed address, which
    /// `Config::unikernel_fixed_gc_heap` only allows on 64-bit targets.
    fn fixed_gc_heap_pointer_type(&self) -> ir::Type {
        let ty = self.pointer_type();
        assert_eq!(
            ty,
            ir::types::I64,
            "unikernel_fixed_gc_heap requires a 64-bit target"
        );
        ty
    }

    /// Get or create the `Heap` for our GC heap.
    fn get_gc_heap(&mut self, func: &mut ir::Function) -> Heap {
        if let Some(heap) = self.gc_heap {
            return heap;
        }

        if self.tunables.unikernel_fixed_gc_heap {
            let ty = self.fixed_gc_heap_pointer_type();
            let store_ctx = self
                .alias_regions
                .vmctx()
                .store_context()
                .to_deferred_load(func);
            let bound = self
                .alias_regions
                .vmstore_context_gc_heap_current_length_load(func);
            let memory = self.tunables.gc_heap_memory_type();
            let heap = self.heaps.push(HeapData {
                base: VmctxLoadChain::constant(
                    ty,
                    wasmtime_environ::copying::UNIKERNEL_FIXED_GC_HEAP_BASE as i64,
                ),
                bound: VmctxLoadChain::new(smallvec![store_ctx, bound]),
                memory,
                kind: MemoryKind::GcHeap,
            });
            self.gc_heap = Some(heap);
            return heap;
        }

        let store_ctx = self
            .alias_regions
            .vmctx()
            .store_context()
            .to_deferred_load(func);

        // The base pointer's load is `can_move` and `readonly` when the GC
        // heap's base can never move.
        let memory_tunables =
            wasmtime_environ::MemoryTunables::new(self.tunables, MemoryKind::GcHeap);
        let mut base_flags = ir::MemFlagsData::trusted();
        if !self
            .tunables
            .gc_heap_memory_type()
            .memory_may_move(&memory_tunables)
        {
            base_flags.set_readonly();
            base_flags.set_can_move();
        }
        let base = self
            .alias_regions
            .vmstore_context_gc_heap_base_load(func, base_flags);

        let bound = self
            .alias_regions
            .vmstore_context_gc_heap_current_length_load(func);

        let memory = self.tunables.gc_heap_memory_type();
        let heap = self.heaps.push(HeapData {
            base: VmctxLoadChain::new(smallvec![store_ctx, base]),
            bound: VmctxLoadChain::new(smallvec![store_ctx, bound]),
            memory,
            kind: MemoryKind::GcHeap,
        });
        self.gc_heap = Some(heap);
        heap
    }

    /// Get the raw pointer of `gc_ref[offset]` bounds checked for an access of
    /// `size` bytes.
    ///
    /// The given `gc_ref` must be a non-null, non-i31 GC reference.
    ///
    /// If `check` is a `BoundsCheck::Object`, then it is the callers
    /// responsibility to ensure that `offset + access_size <= object_size`.
    ///
    /// Returns a raw pointer to `gc_ref[offset]` -- not a raw pointer to the GC
    /// object itself (unless `offset` happens to be `0`). This raw pointer may
    /// be used to read or write up to as many bytes as described by `bound`. Do
    /// NOT attempt accesses bytes outside of `bound`; that may lead to
    /// unchecked out-of-bounds accesses.
    ///
    /// This method is collector-agnostic.
    fn prepare_gc_ref_access(
        &mut self,
        builder: &mut FunctionBuilder,
        gc_ref: ir::Value,
        bounds_check: BoundsCheck,
    ) -> ir::Value {
        log::trace!("prepare_gc_ref_access({gc_ref:?}, {bounds_check:?})");
        assert_eq!(builder.func.dfg.value_type(gc_ref), ir::types::I32);

        let gc_heap = self.get_gc_heap(&mut builder.func);
        let gc_heap = self.heaps[gc_heap].clone();
        let result = match crate::bounds_checks::bounds_check_and_compute_addr(
            builder,
            self,
            &gc_heap,
            gc_ref,
            bounds_check,
            crate::TRAP_GC_HEAP_CORRUPT,
        ) {
            Reachability::Reachable(v) => v,
            Reachability::Unreachable => {
                // We are now in unreachable code, but we don't want to plumb
                // through a bunch of `Reachability` through all of our callers,
                // so just assert we won't reach here and return `null`
                let null = builder.ins().iconst(self.pointer_type(), 0);
                builder.ins().trapz(null, crate::TRAP_INTERNAL_ASSERT);
                null
            }
        };
        log::trace!("prepare_gc_ref_access(..) -> {result:?}");
        result
    }

    /// Emit checks (if necessary) for whether the given `gc_ref` is null or is
    /// an `i31ref`.
    ///
    /// Takes advantage of static information based on `ty` as to whether the GC
    /// reference is nullable or can ever be an `i31`.
    ///
    /// Returns an `ir::Value` that is an `i32` will be non-zero if the GC
    /// reference is null or is an `i31ref`; otherwise, it will be zero.
    ///
    /// This method is collector-agnostic.
    fn gc_ref_is_null_or_i31(
        &mut self,
        builder: &mut FunctionBuilder,
        ty: WasmRefType,
        gc_ref: ir::Value,
    ) -> ir::Value {
        assert_eq!(builder.func.dfg.value_type(gc_ref), ir::types::I32);
        assert!(ty.is_vmgcref_type_and_not_i31());

        let might_be_i31 = match ty.heap_type {
            // If we are definitely dealing with an i31, we shouldn't be
            // emitting dynamic checks for it, and the caller shouldn't call
            // this function. Should have been caught by the assertion at the
            // start of the function.
            WasmHeapType::I31 => unreachable!(),

            // Could potentially be an i31.
            WasmHeapType::Any | WasmHeapType::Eq => true,

            // If it is definitely a struct, array, or uninhabited type, then it
            // is definitely not an i31.
            WasmHeapType::Array
            | WasmHeapType::ConcreteArray(_)
            | WasmHeapType::Struct
            | WasmHeapType::ConcreteStruct(_)
            | WasmHeapType::None => false,

            // Despite being a different type hierarchy, this *could* be an
            // `i31` if it is the result of
            //
            //     (extern.convert_any (ref.i31 ...))
            WasmHeapType::Extern => true,

            // Can only ever be `null`.
            WasmHeapType::NoExtern => false,

            WasmHeapType::Exn | WasmHeapType::ConcreteExn(_) | WasmHeapType::NoExn => false,

            // Wrong type hierarchy, and also funcrefs are not GC-managed
            // types. Should have been caught by the assertion at the start of
            // the function.
            WasmHeapType::Func | WasmHeapType::ConcreteFunc(_) | WasmHeapType::NoFunc => {
                unreachable!()
            }
            WasmHeapType::Cont | WasmHeapType::ConcreteCont(_) | WasmHeapType::NoCont => {
                unreachable!()
            }
        };

        match (ty.nullable, might_be_i31) {
            // This GC reference statically cannot be null nor an i31. (Let
            // Cranelift's optimizer const-propagate this value and erase any
            // unnecessary control flow resulting from branching on this value.)
            (false, false) => builder.ins().iconst(ir::types::I32, 0),

            // This GC reference is always non-null, but might be an i31.
            (false, true) => builder
                .ins()
                .band_imm_u(gc_ref, i64::from(I31_DISCRIMINANT)),

            // This GC reference might be null, but can never be an i31.
            (true, false) => builder.ins().icmp_imm_s(IntCC::Equal, gc_ref, 0),

            // Fully general case: this GC reference could be either null or an
            // i31.
            (true, true) => {
                let is_i31 = builder
                    .ins()
                    .band_imm_u(gc_ref, i64::from(I31_DISCRIMINANT));
                let is_null = builder.ins().icmp_imm_s(IntCC::Equal, gc_ref, 0);
                let is_null = builder.ins().uextend(ir::types::I32, is_null);
                builder.ins().bor(is_i31, is_null)
            }
        }
    }

    /// Emit code to check whether `a <: b` for two `VMSharedTypeIndex`es.
    pub(crate) fn is_subtype(
        &mut self,
        builder: &mut FunctionBuilder<'_>,
        a: ir::Value,
        b: ir::Value,
        b_ty: ModuleInternedTypeIndex,
    ) -> ir::Value {
        log::trace!("is_subtype({a:?}, {b:?})");

        // Current block: fast path for when `a == b`.
        log::trace!("is_subtype: fast path check for exact same types");
        let same_ty = builder.ins().icmp(IntCC::Equal, a, b);
        let same_ty = builder.ins().uextend(ir::types::I32, same_ty);

        // When `b` is final the equality check above is already a complete
        // subtype check, so there is nothing more to do: a final type cannot be
        // the supertype of any other type, so `a <: b` holds if and only if `a
        // == b`; in that case we can avoid emitting the slow-path `is_subtype`
        // libcall and its control flow entirely (the slow path would only ever
        // return `false` here anyway).
        let b_is_final = self.types[b_ty].is_final;
        if b_is_final {
            return same_ty;
        }

        let diff_tys_block = builder.create_block();
        let continue_block = builder.create_block();

        builder.ins().brif(
            same_ty,
            continue_block,
            &[same_ty.into()],
            diff_tys_block,
            &[],
        );

        // Different types block: fall back to the `is_subtype` libcall.
        builder.switch_to_block(diff_tys_block);
        log::trace!("is_subtype: slow path to do full `is_subtype` libcall");
        let is_subtype = self.builtin_functions.is_subtype(builder.func);
        let vmctx = self.vmctx_val(&mut builder.cursor());
        let call_inst = builder.ins().call(is_subtype, &[vmctx, a, b]);
        let result = builder.func.dfg.first_result(call_inst);
        builder.ins().jump(continue_block, &[result.into()]);

        // Continue block: join point for the result.
        builder.switch_to_block(continue_block);
        let result = builder.append_block_param(continue_block, ir::types::I32);
        log::trace!("is_subtype(..) -> {result:?}");

        builder.seal_block(diff_tys_block);
        builder.seal_block(continue_block);

        result
    }
}

fn stack_switching_unsupported<T>() -> WasmResult<T> {
    Err(wasmtime_environ::WasmError::Unsupported(
        "Stack switching feature not compatible with GC, yet".to_string(),
    ))
}

pub fn translate_array_new_entity(
    env: &mut FuncEnvironment<'_>,
    builder: &mut FunctionBuilder,
    array_type_index: TypeIndex,
    entity: CheckedEntity,
    entity_offset: ir::Value,
    len: ir::Value,
    cost_per_unit: u8,
) -> WasmResult<ir::Value> {
    let fuel = env.pre_translate_bulk_op(builder, len, cost_per_unit);

    // Before actually allocating this array first do a bounds-check on the
    // passive entity itself.
    let interned_type_index = env.module.types[array_type_index].unwrap_module_type_index();
    env.translate_entity_bounds_check(builder, entity, entity_offset, len)?;

    let array = gc_compiler(env)?.alloc_uninit_array(env, builder, array_type_index, len)?;
    let dst = builder.ins().iconst(ir::types::I32, 0);
    env.translate_entity_copy(
        builder,
        CheckedEntity::Array {
            array,
            ty: interned_type_index,
            initialized: false,
        },
        entity,
        dst,
        entity_offset,
        len,
    )?;

    env.post_translate_bulk_op(builder, fuel)?;
    Ok(array)
}
