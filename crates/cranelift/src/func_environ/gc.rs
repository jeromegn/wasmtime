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
pub(crate) mod object_addresses;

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

/// Offscript: the card table's address with `Tunables::gc_heap_segment`. The
/// backend folds the sum into the store's address, which needs no register.
fn load_card_table_below_heap(
    func_env: &mut FuncEnvironment<'_>,
    builder: &mut FunctionBuilder<'_>,
) -> WasmResult<ir::Value> {
    let base = func_env.get_gc_heap_base(builder)?;
    let below = i64::from(wasmtime_environ::copying::CARD_TABLE_BELOW_HEAP);
    Ok(builder.ins().iadd_imm_s(base, -below))
}

/// Offscript: the GC heap index of the native address `addr` in the heap, as a
/// pointer-sized integer. Object accesses compute `addr` as a sum with the
/// heap's base, so leave that term out instead of subtracting it again.
fn heap_relative(
    func_env: &mut FuncEnvironment<'_>,
    builder: &mut FunctionBuilder<'_>,
    addr: ir::Value,
) -> WasmResult<ir::Value> {
    /// `value` without the term that loads the base, `None` if it has none.
    fn without_base(
        builder: &mut FunctionBuilder<'_>,
        segment: ir::SegmentBase,
        value: ir::Value,
        depth: u32,
    ) -> Option<Option<ir::Value>> {
        let dfg = &builder.func.dfg;
        let inst = dfg.value_def(dfg.resolve_aliases(value)).inst()?;
        match dfg.insts[inst] {
            ir::InstructionData::Load { flags, offset, .. } => {
                let region = dfg.mem_flags[flags].alias_region()?;
                (i32::from(offset) == segment.offset
                    && dfg.alias_regions[region].user_id == segment.region)
                    .then_some(None)
            }
            ir::InstructionData::Binary {
                opcode: ir::Opcode::Iadd,
                args: [x, y],
            } if depth > 0 => {
                let (rest, other) = match without_base(builder, segment, x, depth - 1) {
                    Some(rest) => (rest, y),
                    None => (without_base(builder, segment, y, depth - 1)?, x),
                };
                Some(Some(match rest {
                    Some(rest) => builder.ins().iadd(rest, other),
                    None => other,
                }))
            }
            _ => None,
        }
    }
    let segment = func_env.alias_regions.gc_heap_segment_base();
    if let Some(Some(index)) = without_base(builder, segment, addr, 4) {
        return Ok(index);
    }
    let base = func_env.get_gc_heap_base(builder)?;
    Ok(builder.ins().isub(addr, base))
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
    let segment = func_env.tunables.gc_heap_segment;
    let slot = if segment {
        heap_relative(func_env, builder, field_addr)?
    } else {
        field_addr
    };
    let card = builder
        .ins()
        .ushr_imm_u(slot, i64::from(wasmtime_environ::copying::CARD_SHIFT));
    // A fixed GC heap's card table is at `UNIKERNEL_FIXED_GC_HEAP_BASE >>
    // CARD_SHIFT`, so the biased table is zero and the card is its address.
    let address = if func_env.tunables.unikernel_fixed_gc_heap {
        card
    } else if segment {
        let table = load_card_table_below_heap(func_env, builder)?;
        builder.ins().iadd(table, card)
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
    let segment = func_env.tunables.gc_heap_segment;
    let addr = if segment {
        heap_relative(func_env, builder, addr)?
    } else {
        addr
    };
    let end = builder.ins().iadd(addr, len);
    let first = builder.ins().ushr_imm_u(addr, i64::from(CARD_SHIFT));
    let end = builder.ins().iadd_imm(end, i64::from(CARD_SIZE - 1));
    let end_card = builder.ins().ushr_imm_u(end, i64::from(CARD_SHIFT));
    // As in `emit_card_mark`: a fixed GC heap's biased card table is zero.
    let table = if segment {
        Some(load_card_table_below_heap(func_env, builder)?)
    } else {
        (!func_env.tunables.unikernel_fixed_gc_heap)
            .then(|| load_biased_card_table(func_env, builder))
    };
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
/// object and optional slot key (Offscript: for `elide_fresh_card_marks`).
fn write_field_of(
    func_env: &mut FuncEnvironment<'_>,
    builder: &mut FunctionBuilder<'_>,
    object: Option<(ir::Value, Option<CardSlotKey>)>,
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
                    if let Some((object, slot)) = object {
                        func_env
                            .stacks
                            .array_lengths
                            .card_marks
                            .push(CardMarkRecord {
                                store,
                                object,
                                slot,
                            });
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
    let struct_ref_canon = builder.func.dfg.resolve_aliases(struct_ref);

    // Offscript: an immediate Number's value is its payload, not a field
    // in the heap (`wasmtime_environ::offscript_small_integers`).
    if wasmtime_environ::offscript_small_integers()
        && wasmtime_environ::offscript_is_number_type(&func_env.types[interned_type_index])
        && !(func_env.stacks.cast_facts.fast_enabled()
            && func_env.stacks.cast_facts.non_smi(struct_ref_canon))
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

    let field_addr = func_env.prepare_gc_ref_access_with_dom(
        builder,
        struct_ref,
        BoundsCheck::StaticObjectField {
            offset: field_offset,
            access_size: u8::try_from(field_size).unwrap(),
            object_size: struct_size,
        },
        true,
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

    let field_addr = func_env.prepare_gc_ref_access_with_dom(
        builder,
        struct_ref,
        BoundsCheck::StaticObjectField {
            offset: field_offset,
            access_size: u8::try_from(field_size).unwrap(),
            object_size: struct_size,
        },
        true,
    );

    write_field_of(
        func_env,
        builder,
        Some((
            struct_ref,
            Some(CardSlotKey::ConstOffset(u64::from(field_offset))),
        )),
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
        let field_addr = func_env.prepare_gc_ref_access_with_dom(
            builder,
            exn_ref,
            BoundsCheck::StaticObjectField {
                offset: field_offset,
                access_size: u8::try_from(field_size).unwrap(),
                object_size: exn_size,
            },
            true,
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
    if let Some(const_len) = constant_u32_eval(&builder.func, len, 3) {
        func_env
            .stacks
            .array_lengths
            .record_fresh_array_len(result, const_len);
    }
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
    if let Some(const_len) = constant_u32_eval(&builder.func, len, 3) {
        func_env
            .stacks
            .array_lengths
            .record_fresh_array_len(result, const_len);
    }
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
    if let Some(const_len) = constant_u32_eval(&builder.func, len, 3) {
        func_env
            .stacks
            .array_lengths
            .record_fresh_array_len(result, const_len);
    }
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

    if let Some(const_len) = func_env.fresh_array_const_len(&builder.func, array_ref) {
        let result = builder.ins().iconst(ir::types::I32, i64::from(const_len));
        log::trace!("translate_array_len(..) -> const {const_len} ({result:?})");
        return Ok(result);
    }

    // Offscript: see `translate_struct_get` about the `trapz`.
    trap_null_access(func_env, builder, array_ref);

    let len_offset = gc_compiler(func_env)?.layouts().array_length_field_offset();
    let len_field = func_env.prepare_gc_ref_access_with_dom(
        builder,
        array_ref,
        // Note: We can't bounds check the whole array object's size because we
        // don't know its length yet. Chicken and egg problem.
        BoundsCheck::StaticOffset {
            offset: len_offset,
            access_size: u8::try_from(ir::types::I32.bytes()).unwrap(),
        },
        true,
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

/// Slot identifier within a GC object for generational card-mark deduplication.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum CardSlotKey {
    /// Exact byte offset from the start of the object (`struct.set` or
    /// constant-index `array.set`).
    ConstOffset(u64),
    /// Dynamic-index `array.set` (`base_size + index * elem_size`).
    DynamicElem {
        base_size: u32,
        elem_size: u32,
        index: ir::Value,
    },
}

/// Recorded generational write-barrier card mark.
#[derive(Clone, Copy)]
pub(crate) struct CardMarkRecord {
    pub store: ir::Inst,
    pub object: ir::Value,
    pub slot: Option<CardSlotKey>,
}

/// Metadata for a constant-size inline bump allocation emitted by
/// `CopyingCompiler::emit_inline_alloc`, used by `coalesce_inline_gc_allocs`.
#[derive(Clone, Copy)]
pub(crate) struct InlineGcAlloc {
    pub entry_block: ir::Block,
    pub prelude_start_inst: ir::Inst,
    pub aligned_size_inst: ir::Inst,
    pub fast_block: ir::Block,
    pub fast_jump_inst: ir::Inst,
    pub bump_ptr: ir::Value,
    pub obj_ptr_fast: ir::Value,
    pub slow_block: ir::Block,
    pub slow_call_inst: ir::Inst,
    pub slow_jump_inst: ir::Inst,
    pub gc_ref_slow: ir::Value,
    pub obj_ptr_slow: ir::Value,
    pub merge_block: ir::Block,
    pub gc_ref: ir::Value,
    pub obj_ptr: ir::Value,
    pub kind: VMGcKind,
    pub ty: ModuleInternedTypeIndex,
    pub aligned_size: u32,
    pub reserved_bits: u32,
}

/// Offscript: what `hoist_loop_array_lengths` needs, gathered while a
/// function is translated.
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
    /// and `array.set`, for `elide_fresh_card_marks`.
    card_marks: Vec<CardMarkRecord>,
    /// Offscript: objects allocated inline under the generational
    /// collector, with the block that defines each (its allocation's merge
    /// block, of which the reference is a parameter).
    fresh: std::collections::HashMap<ir::Value, ir::Block>,
    /// Offscript: arrays allocated in this function with a compile-time
    /// constant length (`array.new_fixed` or constant-length `array.new*`).
    fresh_array_lens: std::collections::HashMap<ir::Value, u32>,
    /// Offscript: constant-size inline bump allocations emitted in this
    /// function, in translation order, for `coalesce_inline_gc_allocs`.
    inline_allocs: Vec<InlineGcAlloc>,
}

impl LoopArrayLengths {
    pub(crate) fn clear(&mut self) {
        self.preheaders.clear();
        self.params.clear();
        self.loads.clear();
        self.card_marks.clear();
        self.fresh.clear();
        self.fresh_array_lens.clear();
        self.inline_allocs.clear();
    }

    /// Offscript: record an inline allocation's result (see `fresh`).
    pub(crate) fn record_fresh(&mut self, gc_ref: ir::Value, block: ir::Block) {
        if offscript_elide_fresh_card_marks() {
            self.fresh.insert(gc_ref, block);
        }
    }

    /// Offscript: record a freshly allocated array's compile-time constant length.
    pub(crate) fn record_fresh_array_len(&mut self, array_ref: ir::Value, const_len: u32) {
        if offscript_fresh_array_checks() {
            self.fresh_array_lens.insert(array_ref, const_len);
        }
    }

    #[inline]
    pub(crate) fn has_fresh_array_lens(&self) -> bool {
        !self.fresh_array_lens.is_empty()
    }

    /// Offscript: record a constant-size inline bump allocation candidate.
    pub(crate) fn record_inline_alloc(&mut self, alloc: InlineGcAlloc) {
        if offscript_coalesce_gc_allocs() {
            self.inline_allocs.push(alloc);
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

/// Offscript: whether consecutive constant-size inline bump allocations are
/// coalesced into a single capacity check and bump store
/// (`OFFSCRIPT_COALESCE_GC_ALLOCS=0` disables it, for measurement).
fn offscript_coalesce_gc_allocs() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OFFSCRIPT_COALESCE_GC_ALLOCS").as_deref() != Ok("0"))
}

/// Offscript: whether length loads, null checks, and statically in-bounds
/// constant index checks are elided on freshly allocated constant-length arrays
/// (`OFFSCRIPT_FRESH_ARRAY_CHECKS=0` disables it, for measurement).
fn offscript_fresh_array_checks() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OFFSCRIPT_FRESH_ARRAY_CHECKS").as_deref() != Ok("0"))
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

/// Visit every SSA `Value` operand referenced by `inst` (instruction operands,
/// branch block-call arguments, and exception-table context operands).
fn for_each_inst_value(func: &ir::Function, inst: ir::Inst, mut f: impl FnMut(ir::Value)) {
    for &arg in func.dfg.inst_args(inst) {
        f(arg);
    }
    for block_call in func.dfg.insts[inst]
        .branch_destination(&func.dfg.jump_tables, &func.dfg.exception_tables)
    {
        for val in block_call
            .args(&func.dfg.value_lists)
            .filter_map(|arg| arg.as_value())
        {
            f(val);
        }
    }
    if let Some(et) = func.dfg.insts[inst].exception_table() {
        for item in func.dfg.exception_tables[et].items() {
            if let ir::ExceptionTableItem::Context(ctx) = item {
                f(ctx);
            }
        }
    }
}

/// Offscript: coalesce chains of 2..=6 consecutive constant-size inline bump
/// allocations (`total_size <= 4096`) into a single bump-pointer capacity check
/// and bump store on the fast path, while preserving individual `gc_alloc_raw`
/// safepoints and stack-map root relocation on the cold slow path.
fn coalesce_inline_gc_allocs(
    func_env: &mut FuncEnvironment<'_>,
    builder: &mut FunctionBuilder<'_>,
) {
    use cranelift_codegen::cursor::Cursor;

    const MAX_CHAIN_LEN: usize = 6;
    const MAX_CHAIN_BYTES: u32 = 4096;
    const MAX_EXTRA_MERGE_PARAMS: usize = 8;

    if !offscript_coalesce_gc_allocs() || func_env.stacks.array_lengths.inline_allocs.len() < 2 {
        func_env.stacks.array_lengths.inline_allocs.clear();
        return;
    }
    let allocs = core::mem::take(&mut func_env.stacks.array_lengths.inline_allocs);
    if !allocs
        .windows(2)
        .any(|pair| pair[0].merge_block == pair[1].entry_block)
    {
        func_env.stacks.array_lengths.inline_allocs = allocs;
        func_env.stacks.array_lengths.inline_allocs.clear();
        return;
    }

    let mut pred_count =
        cranelift_entity::SecondaryMap::<ir::Block, u32>::with_default(0);
    let mut use_count_total =
        cranelift_entity::SecondaryMap::<ir::Value, u32>::with_default(0);
    for block in builder.func.layout.blocks() {
        for inst in builder.func.layout.block_insts(block) {
            for bc in builder.func.dfg.insts[inst].branch_destination(
                &builder.func.dfg.jump_tables,
                &builder.func.dfg.exception_tables,
            ) {
                let target = bc.block(&builder.func.dfg.value_lists);
                pred_count[target] = pred_count[target].saturating_add(1);
            }
            for_each_inst_value(&builder.func, inst, |val| {
                let resolved = builder.func.dfg.resolve_aliases(val);
                use_count_total[resolved] = use_count_total[resolved].saturating_add(1);
            });
        }
    }

    let is_hoistable_const = |func: &ir::Function, inst: ir::Inst| -> bool {
        matches!(
            func.dfg.insts[inst].opcode(),
            ir::Opcode::Iconst | ir::Opcode::F32const | ir::Opcode::F64const
        )
    };

    let alloc_intact = |func: &ir::Function, a: &InlineGcAlloc| -> bool {
        func.layout.is_block_inserted(a.entry_block)
            && func.layout.is_block_inserted(a.fast_block)
            && func.layout.is_block_inserted(a.slow_block)
            && func.layout.is_block_inserted(a.merge_block)
            && func.layout.inst_block(a.prelude_start_inst) == Some(a.entry_block)
            && func.layout.inst_block(a.aligned_size_inst) == Some(a.entry_block)
            && func.layout.last_inst(a.fast_block) == Some(a.fast_jump_inst)
            && func.layout.last_inst(a.slow_block) == Some(a.slow_jump_inst)
            && func.layout.inst_block(a.slow_call_inst) == Some(a.slow_block)
    };

    let is_generational = func_env.tunables.collector == Some(Collector::Generational);

    let mut start = 0;
    while start + 1 < allocs.len() {
        if allocs[start].merge_block != allocs[start + 1].entry_block
            || allocs[start].aligned_size > MAX_CHAIN_BYTES
            || !alloc_intact(&builder.func, &allocs[start])
        {
            start += 1;
            continue;
        }

        let mut total_bytes = allocs[start].aligned_size;
        let mut step_inits: SmallVec<[Vec<ir::Inst>; 5]> = SmallVec::new();
        let mut step_raw_ptrs: SmallVec<[SmallVec<[ir::Value; 8]>; 5]> = SmallVec::new();
        let mut end = start + 1;

        while end < allocs.len() && (end - start) < MAX_CHAIN_LEN {
            let prev = &allocs[end - 1];
            let next = &allocs[end];
            if prev.merge_block != next.entry_block || pred_count[prev.merge_block] != 2 {
                break;
            }
            let Some(next_total) = total_bytes
                .checked_add(next.aligned_size)
                .filter(|&sum| sum <= MAX_CHAIN_BYTES)
            else {
                break;
            };
            if !alloc_intact(&builder.func, next) {
                break;
            }

            // Partition `prev.merge_block` into `init_insts` (before
            // `next.prelude_start_inst`) and `prelude_insts` (from
            // `next.prelude_start_inst` through the block's `brif`).
            let func = &builder.func;
            let mut init_insts = Vec::new();
            let mut prelude_insts = Vec::new();
            let mut in_prelude = false;
            for inst in func.layout.block_insts(prev.merge_block) {
                if inst == next.prelude_start_inst {
                    in_prelude = true;
                }
                if in_prelude {
                    prelude_insts.push(inst);
                } else {
                    init_insts.push(inst);
                }
            }
            if !in_prelude || prelude_insts.is_empty() {
                break;
            }

            // Verify every instruction in `init_insts` is non-trapping,
            // non-calling, and mutates only `prev.obj_ptr` slots, and that
            // `prev.obj_ptr` (and derived interior pointers) never escape
            // `init_insts`.
            let mut raw_ptrs: SmallVec<[ir::Value; 8]> = smallvec![prev.obj_ptr];
            let mut raw_ptr_uses: SmallVec<[u32; 8]> = smallvec![0];
            let mut init_valid = true;
            for &inst in &init_insts {
                let data = &func.dfg.insts[inst];
                let opcode = data.opcode();
                if opcode.is_call()
                    || opcode.is_branch()
                    || opcode.is_terminator()
                    || opcode.is_return()
                    || opcode == ir::Opcode::StackSwitch
                {
                    init_valid = false;
                    break;
                }

                let mut touches_raw_ptr = false;
                for_each_inst_value(func, inst, |val| {
                    let resolved = func.dfg.resolve_aliases(val);
                    if let Some(pos) = raw_ptrs.iter().position(|&p| p == resolved) {
                        raw_ptr_uses[pos] += 1;
                        touches_raw_ptr = true;
                    }
                });

                if touches_raw_ptr {
                    let is_iconst = |v: ir::Value| {
                        func.dfg.value_def(v).inst().is_some_and(|i| {
                            matches!(
                                func.dfg.insts[i],
                                ir::InstructionData::UnaryImm {
                                    opcode: ir::Opcode::Iconst,
                                    ..
                                }
                            )
                        })
                    };
                    match *data {
                        ir::InstructionData::Binary {
                            opcode: ir::Opcode::Iadd,
                            args: [a, b],
                        } => {
                            let ra = func.dfg.resolve_aliases(a);
                            let rb = func.dfg.resolve_aliases(b);
                            let valid_add = (raw_ptrs.contains(&ra)
                                && !raw_ptrs.contains(&rb)
                                && is_iconst(rb))
                                || (raw_ptrs.contains(&rb)
                                    && !raw_ptrs.contains(&ra)
                                    && is_iconst(ra));
                            if valid_add {
                                raw_ptrs.push(func.dfg.first_result(inst));
                                raw_ptr_uses.push(0);
                            } else {
                                init_valid = false;
                                break;
                            }
                        }
                        ir::InstructionData::Store {
                            opcode:
                                ir::Opcode::Store
                                | ir::Opcode::Istore8
                                | ir::Opcode::Istore16
                                | ir::Opcode::Istore32,
                            args: [val_arg, addr_arg],
                            ..
                        } => {
                            let r_val = func.dfg.resolve_aliases(val_arg);
                            let r_addr = func.dfg.resolve_aliases(addr_arg);
                            if !raw_ptrs.contains(&r_addr) || raw_ptrs.contains(&r_val) {
                                init_valid = false;
                                break;
                            }
                        }
                        _ => {
                            init_valid = false;
                            break;
                        }
                    }
                } else if opcode.can_store() {
                    init_valid = false;
                    break;
                } else if opcode.can_load() {
                    let notrap = match *data {
                        ir::InstructionData::Load { flags, .. }
                        | ir::InstructionData::LoadNoOffset { flags, .. } => {
                            func.dfg.mem_flags[flags].trap_code().is_none()
                        }
                        _ => false,
                    };
                    if !notrap {
                        init_valid = false;
                        break;
                    }
                } else if opcode.can_trap() {
                    init_valid = false;
                    break;
                }
            }
            if !init_valid
                || raw_ptrs
                    .iter()
                    .zip(&raw_ptr_uses)
                    .any(|(&p, &uses)| use_count_total[p] != uses)
            {
                break;
            }

            // Verify `prelude_insts` ends with `next`'s `brif` and none of its
            // results escape `{prelude_insts, next.fast_block, next.slow_block}`.
            let last_prelude = *prelude_insts.last().unwrap();
            let brif_ok = match func.dfg.insts[last_prelude] {
                ir::InstructionData::Brif {
                    blocks: [b_then, b_else],
                    ..
                } => {
                    b_then.block(&func.dfg.value_lists) == next.fast_block
                        && b_else.block(&func.dfg.value_lists) == next.slow_block
                        && b_then.len(&func.dfg.value_lists) == 0
                        && b_else.len(&func.dfg.value_lists) == 0
                }
                _ => false,
            };
            if !brif_ok {
                break;
            }
            let prelude_ops_ok = prelude_insts[..prelude_insts.len() - 1].iter().all(|&inst| {
                let data = &func.dfg.insts[inst];
                let op = data.opcode();
                !op.is_call()
                    && !op.can_store()
                    && !op.is_branch()
                    && !op.is_terminator()
                    && if op.can_load() {
                        matches!(
                            *data,
                            ir::InstructionData::Load { flags, .. }
                            if func.dfg.mem_flags[flags].trap_code().is_none()
                        )
                    } else {
                        !op.can_trap()
                    }
            });
            if !prelude_ops_ok {
                break;
            }
            let mut prelude_defs: SmallVec<[(ir::Value, u32); 12]> = SmallVec::new();
            for &inst in &prelude_insts {
                for &res in func.dfg.inst_results(inst) {
                    prelude_defs.push((res, 0));
                }
            }
            for &inst in prelude_insts
                .iter()
                .chain(
                    func.layout
                        .block_insts(next.fast_block)
                        .collect::<SmallVec<[_; 16]>>()
                        .iter(),
                )
                .chain(
                    func.layout
                        .block_insts(next.slow_block)
                        .collect::<SmallVec<[_; 16]>>()
                        .iter(),
                )
            {
                for_each_inst_value(func, inst, |val| {
                    let resolved = func.dfg.resolve_aliases(val);
                    if let Some(entry) = prelude_defs.iter_mut().find(|(v, _)| *v == resolved) {
                        entry.1 += 1;
                    }
                });
            }
            if prelude_defs
                .iter()
                .any(|&(v, local_uses)| use_count_total[v] != local_uses)
            {
                break;
            }
            // Also verify `next`'s slow-path `size` argument is not a non-constant
            // value defined inside `merge_0..merge_{end-1}` that would fail to
            // dominate `slow_0`: `constant_u32` already guarantees `size` is an
            // `Iconst` (which will be hoisted to `entry_0` if inside `step_inits`).
            let slow_size_arg =
                func.dfg.resolve_aliases(func.dfg.inst_args(next.slow_call_inst)[3]);
            if crate::bounds_checks::constant_u32(func, slow_size_arg).is_none() {
                break;
            }

            total_bytes = next_total;
            step_inits.push(init_insts);
            step_raw_ptrs.push(raw_ptrs);
            end += 1;
        }

        // Trim the chain if needed so `external_vals.len() <= MAX_EXTRA_MERGE_PARAMS`.
        while end - start >= 2 {
            let m = end - start;
            let chain = &allocs[start..end];
            let func = &builder.func;

            // Candidate values defined in `merge_0..merge_{m-2}` that could be
            // referenced in/after `merge_{m-1}` (excluding hoistable constants
            // and raw interior `obj_ptr`s, which already have 0 external uses).
            let mut candidate_defs: Vec<(ir::Value, u32)> = Vec::new();
            for j in 0..(m - 1) {
                candidate_defs.push((chain[j].gc_ref, 0));
                for &inst in &step_inits[j] {
                    if is_hoistable_const(func, inst) {
                        continue;
                    }
                    for &res in func.dfg.inst_results(inst) {
                        if !step_raw_ptrs[j].contains(&res) {
                            candidate_defs.push((res, 0));
                        }
                    }
                }
            }

            // Count internal uses across all instructions that will be deleted.
            if !candidate_defs.is_empty() {
                let mut count_inst = |inst: ir::Inst| {
                    for_each_inst_value(func, inst, |val| {
                        let resolved = func.dfg.resolve_aliases(val);
                        if let Some(entry) =
                            candidate_defs.iter_mut().find(|(v, _)| *v == resolved)
                        {
                            entry.1 += 1;
                        }
                    });
                };
                for j in 0..(m - 1) {
                    for inst in func.layout.block_insts(chain[j].merge_block) {
                        if !is_hoistable_const(func, inst) {
                            count_inst(inst);
                        }
                    }
                }
                for j in 1..m {
                    for inst in func.layout.block_insts(chain[j].fast_block) {
                        count_inst(inst);
                    }
                    count_inst(chain[j].slow_jump_inst);
                }
            }

            let external_vals: SmallVec<[ir::Value; 8]> = candidate_defs
                .into_iter()
                .filter(|&(v, deleted_uses)| use_count_total[v] > deleted_uses)
                .map(|(v, _)| v)
                .collect();

            if external_vals.len() > MAX_EXTRA_MERGE_PARAMS {
                total_bytes -= chain[m - 1].aligned_size;
                step_inits.pop();
                step_raw_ptrs.pop();
                end -= 1;
                continue;
            }

            // Validated! Perform the coalescing transformation on `chain[0..m]`.
            let first = chain[0];
            let last = chain[m - 1];

            // 1. Update `entry_0`'s bump check and `fast_0`'s bump store size
            //    to `total_bytes`.
            if let ir::InstructionData::UnaryImm {
                opcode: ir::Opcode::Iconst,
                imm,
            } = &mut builder.func.dfg.insts[first.aligned_size_inst]
            {
                *imm = ir::immediates::Imm64::new(i64::from(total_bytes));
            } else {
                unreachable!("aligned_size_inst must be iconst");
            }

            // 2. Hoist constant definitions out of `step_inits[0..m-1]` into
            //    `first.entry_block` right before `first.prelude_start_inst`.
            for j in 0..(m - 1) {
                step_inits[j].retain(|&inst| {
                    if is_hoistable_const(&builder.func, inst) {
                        builder.func.layout.remove_inst(inst);
                        let mut pos = FuncCursor::new(&mut builder.func)
                            .at_inst(first.prelude_start_inst);
                        pos.insert_inst(inst);
                        false
                    } else {
                        true
                    }
                });
            }

            // 3. Append extra block parameters on `last.merge_block` for any
            //    externally-used values from `merge_0..merge_{m-2}`.
            let mut merged_params: SmallVec<[ir::Value; 8]> =
                SmallVec::with_capacity(external_vals.len());
            for &ext_val in &external_vals {
                let ty = builder.func.dfg.value_type(ext_val);
                let param = builder.func.dfg.append_block_param(last.merge_block, ty);
                if builder.value_needs_stack_map(ext_val) {
                    builder.declare_value_needs_stack_map(param);
                }
                if is_generational {
                    // On the cold slow path, `gc_alloc_raw` for `chain[j+1..m]`
                    // runs after `chain[j]` is allocated and can promote
                    // `chain[j]` to old space, so post-chain `struct.set`
                    // mutations of `chain[j]` must keep their card mark.
                    func_env.stacks.array_lengths.fresh.remove(&ext_val);
                }
                if let Some(&arr_len) = func_env
                    .stacks
                    .array_lengths
                    .fresh_array_lens
                    .get(&ext_val)
                {
                    func_env
                        .stacks
                        .array_lengths
                        .record_fresh_array_len(param, arr_len);
                }
                merged_params.push(param);
            }

            // 4. Build the coalesced fast path in `first.fast_block` and cold
            //    slow path in `first.slow_block`.
            builder.func.layout.remove_inst(first.fast_jump_inst);
            builder.func.layout.remove_inst(first.slow_jump_inst);

            let mut fast_map: std::collections::HashMap<ir::Value, ir::Value> =
                std::collections::HashMap::new();
            let mut slow_map: std::collections::HashMap<ir::Value, ir::Value> =
                std::collections::HashMap::new();

            fast_map.insert(first.gc_ref, first.bump_ptr);
            fast_map.insert(first.obj_ptr, first.obj_ptr_fast);
            slow_map.insert(first.gc_ref, first.gc_ref_slow);
            slow_map.insert(first.obj_ptr, first.obj_ptr_slow);

            let kind_flags = func_env.gc_memflags(&mut builder.func, GcAccess::HeaderKind);
            let ty_flags = func_env.gc_memflags(&mut builder.func, GcAccess::HeaderTypeIndex);
            let size_flags =
                func_env.gc_memflags(&mut builder.func, GcAccess::CopyingObjectSize);
            let kind_offset =
                i32::try_from(wasmtime_environ::VM_GC_HEADER_KIND_OFFSET).unwrap();
            let ty_offset =
                i32::try_from(wasmtime_environ::VM_GC_HEADER_TYPE_INDEX_OFFSET).unwrap();
            let size_offset = i32::try_from(wasmtime_environ::VM_GC_HEADER_SIZE).unwrap();

            let mut byte_offset: u32 = 0;
            let mut last_fast_gc_ref = first.bump_ptr;
            let mut last_fast_obj_ptr = first.obj_ptr_fast;

            for j in 0..m {
                if j > 0 {
                    let cur = chain[j];
                    // Fast path: advance `gc_ref` and `obj_ptr` by constant
                    // `byte_offset` from `first` and write `cur`'s 3 header words.
                    let (gc_ref_j_fast, obj_ptr_j_fast) = {
                        let mut pos =
                            FuncCursor::new(&mut builder.func).at_bottom(first.fast_block);
                        let gc_ref_j =
                            pos.ins().iadd_imm_u(first.bump_ptr, i64::from(byte_offset));
                        let obj_ptr_j = pos
                            .ins()
                            .iadd_imm_u(first.obj_ptr_fast, i64::from(byte_offset));
                        let kind_val = pos.ins().iconst(
                            ir::types::I32,
                            i64::from(cur.kind.as_u32() | cur.reserved_bits),
                        );
                        pos.ins().store(kind_flags, kind_val, obj_ptr_j, kind_offset);
                        let shared_ty =
                            func_env.module_interned_to_shared_ty(&mut pos, cur.ty);
                        pos.ins().store(ty_flags, shared_ty, obj_ptr_j, ty_offset);
                        let size_val =
                            pos.ins().iconst(ir::types::I32, i64::from(cur.aligned_size));
                        pos.ins().store(size_flags, size_val, obj_ptr_j, size_offset);
                        (gc_ref_j, obj_ptr_j)
                    };
                    fast_map.insert(cur.gc_ref, gc_ref_j_fast);
                    fast_map.insert(cur.obj_ptr, obj_ptr_j_fast);
                    last_fast_gc_ref = gc_ref_j_fast;
                    last_fast_obj_ptr = obj_ptr_j_fast;

                    // Slow path: move `cur.slow_block`'s allocation call and
                    // pointer calculation into `first.slow_block`.
                    let mut inst_opt = builder.func.layout.first_inst(cur.slow_block);
                    while let Some(inst) = inst_opt {
                        let next_inst = builder.func.layout.next_inst(inst);
                        if inst == cur.slow_jump_inst {
                            break;
                        }
                        builder.func.layout.remove_inst(inst);
                        let mut pos =
                            FuncCursor::new(&mut builder.func).at_bottom(first.slow_block);
                        pos.insert_inst(inst);
                        inst_opt = next_inst;
                    }
                    slow_map.insert(cur.gc_ref, cur.gc_ref_slow);
                    slow_map.insert(cur.obj_ptr, cur.obj_ptr_slow);
                }

                // Emit `init_j` for `j < m - 1` (`init_{m-1}` stays in `last.merge_block`).
                if j + 1 < m {
                    for &inst in &step_inits[j] {
                        let srcloc = builder.func.srcloc(inst);
                        let resolved_args: SmallVec<[ir::Value; 4]> = builder
                            .func
                            .dfg
                            .inst_args(inst)
                            .iter()
                            .map(|&a| builder.func.dfg.resolve_aliases(a))
                            .collect();

                        let fast_clone = builder.func.dfg.clone_inst(inst);
                        if !srcloc.is_default() {
                            builder.func.set_srcloc(fast_clone, srcloc);
                        }
                        for (arg, &resolved) in builder
                            .func
                            .dfg
                            .inst_args_mut(fast_clone)
                            .iter_mut()
                            .zip(&resolved_args)
                        {
                            if let Some(&mapped) = fast_map.get(&resolved) {
                                *arg = mapped;
                            }
                        }
                        {
                            let mut pos =
                                FuncCursor::new(&mut builder.func).at_bottom(first.fast_block);
                            pos.insert_inst(fast_clone);
                        }

                        let slow_clone = builder.func.dfg.clone_inst(inst);
                        if !srcloc.is_default() {
                            builder.func.set_srcloc(slow_clone, srcloc);
                        }
                        for (arg, &resolved) in builder
                            .func
                            .dfg
                            .inst_args_mut(slow_clone)
                            .iter_mut()
                            .zip(&resolved_args)
                        {
                            if let Some(&mapped) = slow_map.get(&resolved) {
                                *arg = mapped;
                            }
                        }
                        {
                            let mut pos =
                                FuncCursor::new(&mut builder.func).at_bottom(first.slow_block);
                            pos.insert_inst(slow_clone);
                        }

                        let orig_results: SmallVec<[ir::Value; 2]> =
                            builder.func.dfg.inst_results(inst).iter().copied().collect();
                        let fast_results: SmallVec<[ir::Value; 2]> = builder
                            .func
                            .dfg
                            .inst_results(fast_clone)
                            .iter()
                            .copied()
                            .collect();
                        let slow_results: SmallVec<[ir::Value; 2]> = builder
                            .func
                            .dfg
                            .inst_results(slow_clone)
                            .iter()
                            .copied()
                            .collect();
                        for ((orig_r, fast_r), slow_r) in
                            orig_results.into_iter().zip(fast_results).zip(slow_results)
                        {
                            fast_map.insert(orig_r, fast_r);
                            slow_map.insert(orig_r, slow_r);
                            if builder.value_needs_stack_map(orig_r) {
                                builder.declare_value_needs_stack_map(slow_r);
                            }
                        }
                    }
                    byte_offset += chain[j].aligned_size;
                }
            }

            // 5. Terminate `first.fast_block` and `first.slow_block` with jumps
            //    to `last.merge_block`.
            let mut fast_args: SmallVec<[BlockArg; 10]> =
                smallvec![last_fast_gc_ref.into(), last_fast_obj_ptr.into()];
            let mut slow_args: SmallVec<[BlockArg; 10]> =
                smallvec![last.gc_ref_slow.into(), last.obj_ptr_slow.into()];
            for &ext_val in &external_vals {
                fast_args.push(fast_map[&ext_val].into());
                slow_args.push(slow_map[&ext_val].into());
            }
            {
                let mut pos = FuncCursor::new(&mut builder.func).at_bottom(first.fast_block);
                pos.ins().jump(last.merge_block, &fast_args);
            }
            {
                let mut pos = FuncCursor::new(&mut builder.func).at_bottom(first.slow_block);
                pos.ins().jump(last.merge_block, &slow_args);
            }

            // 6. Detach definitions, remove intermediate blocks, and alias
            //    external values to `last.merge_block`'s appended parameters.
            for j in 0..(m - 1) {
                builder.func.dfg.detach_block_params(chain[j].merge_block);
                for &inst in &step_inits[j] {
                    builder.func.dfg.detach_inst_results(inst);
                }
                builder
                    .func
                    .layout
                    .remove_block_and_insts(chain[j].merge_block);
            }
            for j in 1..m {
                builder
                    .func
                    .layout
                    .remove_block_and_insts(chain[j].fast_block);
                builder
                    .func
                    .layout
                    .remove_block_and_insts(chain[j].slow_block);
            }
            for (&ext_val, &param) in external_vals.iter().zip(&merged_params) {
                builder.func.dfg.change_to_alias(ext_val, param);
            }
            break;
        }

        if end - start >= 2 {
            start = end;
        } else {
            start += 1;
        }
    }

    func_env.stacks.array_lengths.inline_allocs = allocs;
    func_env.stacks.array_lengths.inline_allocs.clear();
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
    coalesce_inline_gc_allocs(func_env, builder);
    elide_fresh_card_marks(func_env, builder);
    hoist_gc_metadata(func_env, builder);
    func_env.stacks.array_lengths.fresh_array_lens.clear();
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
            let def_block = match func.dfg.value_def(value) {
                ir::ValueDef::Param(block, _) => block,
                ir::ValueDef::Result(inst, _) => func.layout.inst_block(inst)?,
                ir::ValueDef::Union(_, _) => return None,
            };
            // `header` (`loop_body`) is created at `Operator::Loop`, after
            // `preheader` and every block that can dominate `preheader`. If
            // `param` resolved to another parameter of `header` (which is still
            // loop-variant) or to a value defined inside the loop (`>= header`),
            // it is not loop-invariant and cannot be loaded in `preheader`.
            if def_block.as_u32() >= header.as_u32() {
                return None;
            }
            Some((value, jump))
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
    if !func_env.needs_gc_heap && func_env.gc_heap.is_none() {
        return;
    }
    hoist_gc_metadata_func(
        func_env.tunables,
        func_env.isa.pointer_bytes(),
        builder.func,
        false,
    );
}

fn hoist_gc_metadata_func(
    tunables: &wasmtime_environ::Tunables,
    ptr_size: u8,
    func: &mut ir::Function,
    post_inline: bool,
) {
    use cranelift_codegen::cursor::Cursor;

    let Some(vmctx) = func.special_param(ir::ArgumentPurpose::VMContext) else {
        return;
    };
    let num_blocks = func.layout.blocks().count();
    // After module-wide inlining, very large functions (`--link whole` megabodies
    // with 20+ inlined callees and many `tail` calls) saturate all 5 callee-saved
    // GPRs on x86-64; extending metadata live ranges across the whole megabody
    // evicts hot JS locals onto stack slots. Keep post-inlining metadata unification
    // scoped to compact/medium functions (`<= 48` blocks).
    if post_inline && num_blocks > 48 {
        return;
    }
    let mut alias_regions = crate::alias_region::AliasRegions::new(ptr_size);

    let type_ids = alias_regions.vmctx().type_ids().to_deferred_load(func);
    let gc_heap_data = alias_regions.vmctx().gc_heap_data().to_deferred_load(func);
    let store_context = alias_regions.vmctx().store_context().to_deferred_load(func);
    let memory_tunables = wasmtime_environ::MemoryTunables::new(tunables, MemoryKind::GcHeap);
    let stable_base = !tunables.unikernel_fixed_gc_heap
        && !tunables
            .gc_heap_memory_type()
            .memory_may_move(&memory_tunables);
    let heap_base = stable_base.then(|| {
        alias_regions.vmstore_context_gc_heap_base_load(
            func,
            ir::MemFlagsData::trusted().with_readonly().with_can_move(),
        )
    });
    let card_table_biased = stable_base.then(|| {
        let mut load = alias_regions
            .vm_copying_heap_data()
            .card_table_biased()
            .to_deferred_load(func);
        load.flags.set_readonly();
        load.flags.set_can_move();
        load
    });

    let pinned_flags = |load: &Load| {
        ir::MemFlagsData::trusted()
            .with_readonly()
            .with_alias_region(load.flags.alias_region())
    };
    let matches_load = |func: &ir::Function, inst, load: &Load| -> Option<ir::Value> {
        let ir::InstructionData::Load {
            opcode: ir::Opcode::Load,
            arg,
            offset,
            flags,
        } = func.dfg.insts[inst]
        else {
            return None;
        };
        let f = func.dfg.mem_flags[flags];
        (i32::from(offset) == i32::try_from(load.offset).unwrap()
            && (f == load.flags || f == pinned_flags(load))
            && func.dfg.value_type(func.dfg.first_result(inst)) == load.ty)
            .then(|| func.dfg.resolve_aliases(arg))
    };

    let mut type_id_loads = SmallVec::<[_; 4]>::new();
    let mut gc_heap_data_loads = SmallVec::<[_; 4]>::new();
    let mut heap_base_loads = SmallVec::<[_; 4]>::new();
    let mut card_table_loads = SmallVec::<[_; 4]>::new();
    for block in func.layout.blocks() {
        for inst in func.layout.block_insts(block) {
            if matches_load(func, inst, &type_ids) == Some(vmctx) {
                type_id_loads.push((block, inst));
            } else if matches_load(func, inst, &gc_heap_data) == Some(vmctx) {
                gc_heap_data_loads.push((block, inst));
            } else if let Some(base) = &heap_base
                && let Some(arg) = matches_load(func, inst, base)
                && let Some(context_inst) = func.dfg.value_def(arg).inst()
                && matches_load(func, context_inst, &store_context) == Some(vmctx)
            {
                heap_base_loads.push((block, inst));
            } else if let Some(ct) = &card_table_biased
                && let Some(arg) = matches_load(func, inst, ct)
                && let Some(hd_inst) = func.dfg.value_def(arg).inst()
                && matches_load(func, hd_inst, &gc_heap_data) == Some(vmctx)
            {
                card_table_loads.push((block, inst));
            }
        }
    }
    let should_hoist = |loads: &[(ir::Block, ir::Inst)]| {
        (post_inline && loads.len() >= 2)
            || matches!((loads.first(), loads.last()), (Some(first), Some(last)) if first.0 != last.0)
    };
    if !should_hoist(&type_id_loads)
        && !should_hoist(&gc_heap_data_loads)
        && !should_hoist(&heap_base_loads)
        && !should_hoist(&card_table_loads)
    {
        return;
    }

    let cfg = cranelift_codegen::flowgraph::ControlFlowGraph::with_function(func);
    let domtree = cranelift_codegen::dominator_tree::DominatorTree::with_function(func, &cfg);
    let mut loops = cranelift_codegen::loop_analysis::LoopAnalysis::new();
    loops.compute(func, &cfg, &domtree);

    #[derive(Clone, Copy)]
    enum BaseKind {
        Vmctx,
        GcHeapData,
        Load(Load),
        ReuseGcHeapData(Load),
    }

    let mut hoisted_gc_heap_data: Option<(ir::Block, ir::Value)> = None;
    for (loads, metadata, base_kind) in [
        (&mut type_id_loads, Some(type_ids), BaseKind::Vmctx),
        (
            &mut gc_heap_data_loads,
            Some(gc_heap_data),
            BaseKind::GcHeapData,
        ),
        (
            &mut heap_base_loads,
            heap_base,
            BaseKind::Load(store_context),
        ),
        (
            &mut card_table_loads,
            card_table_biased,
            BaseKind::ReuseGcHeapData(gc_heap_data),
        ),
    ] {
        let Some(mut pinned) = metadata else {
            continue;
        };
        loads.retain(|(block, _)| domtree.is_reachable(*block));
        if !should_hoist(loads) {
            if matches!(base_kind, BaseKind::GcHeapData)
                && let Some(&(b, inst)) = loads.first()
            {
                hoisted_gc_heap_data = Some((b, func.dfg.first_result(inst)));
            }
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
        let mut hoisted_from_loop = false;
        while let Some(lp) = loops.innermost_loop(common) {
            let Some(parent) = domtree.idom(loops.loop_header(lp)) else {
                break;
            };
            common = parent;
            hoisted_from_loop = true;
        }
        // Avoid speculatively hoisting `gc_heap_data` or `card_table_biased`
        // above fast-path SMI / IC early-return guards into an ancestor block
        // that did not already touch `gc_heap_data` (unless hoisting out of a
        // loop), and cap function size at 96 blocks to bound GPR pressure.
        if matches!(
            base_kind,
            BaseKind::GcHeapData | BaseKind::ReuseGcHeapData(_)
        ) && (num_blocks > 96
            || (!hoisted_from_loop && !loads.iter().any(|&(b, _)| b == common)))
        {
            continue;
        }

        // The first matching load in this block may have users before the
        // terminator. Insert before it when one exists.
        let Some(anchor) = loads
            .iter()
            .find(|&&(block, _)| block == common)
            .map(|&(_, inst)| inst)
            .or_else(|| func.layout.last_inst(common))
        else {
            continue;
        };
        let srcloc = func.srcloc(anchor);
        let mut cursor = FuncCursor::new(func).at_inst(anchor);
        cursor.set_srcloc(srcloc);
        pinned.flags = pinned_flags(&pinned);
        let arg = match base_kind {
            BaseKind::Vmctx | BaseKind::GcHeapData => vmctx,
            BaseKind::Load(load) => load.emit(&mut cursor, vmctx),
            BaseKind::ReuseGcHeapData(fallback) => match hoisted_gc_heap_data {
                Some((hd_block, hd_val)) if domtree.block_dominates(hd_block, common) => hd_val,
                _ => fallback.emit(&mut cursor, vmctx),
            },
        };
        let value = pinned.emit(&mut cursor, arg);
        if matches!(base_kind, BaseKind::GcHeapData) {
            hoisted_gc_heap_data = Some((common, value));
        }
        let replacement = cursor.func.dfg.value_def(value).unwrap_inst();
        for &(_, inst) in loads.iter() {
            cursor.func.layout.remove_inst(inst);
            cursor.func.dfg.replace_with_aliases(inst, replacement);
        }
    }
}

/// Offscript: after Wasmtime's function inliner splices GC helper callees
/// (e.g. `$make_js_array`, boxed-primitive constructors, wrapper helpers)
/// into a caller, unify duplicate pinned metadata loads across caller and
/// inlined callees and coalesce newly adjacent constant-size inline bump
/// allocations across single-predecessor jump bridges.
pub(crate) fn post_inline_gc_optimize(
    tunables: &wasmtime_environ::Tunables,
    ptr_size: u8,
    pointer_type: ir::Type,
    func: &mut ir::Function,
) {
    alias_single_pred_jump_params(func);
    hoist_gc_metadata_func(tunables, ptr_size, func, true);
    if offscript_fast_indirect_calls() {
        hoist_vm_func_ref_loads(ptr_size, func, true);
    }
    if pointer_type == ir::types::I64 && offscript_coalesce_gc_allocs() {
        coalesce_post_inline_gc_allocs(ptr_size, func);
    }
}

/// Offscript: post-inlining `VMFuncRef` deduplication and loop hoisting for
/// functions that do not allocate on the GC heap (`!needs_gc_heap`).
pub(crate) fn post_inline_call_optimize(ptr_size: u8, func: &mut ir::Function) {
    if !offscript_fast_indirect_calls() || !has_candidate_vm_func_ref_loads(ptr_size, func) {
        return;
    }
    alias_single_pred_jump_params(func);
    hoist_vm_func_ref_loads(ptr_size, func, true);
}

/// Offscript: fast indirect-call / `call_ref` lowering and dominated
/// `VMFuncRef` / `VMTableDefinition` load deduplication
/// (`OFFSCRIPT_FAST_INDIRECT_CALLS=0` disables for A/B measurement).
pub(crate) fn offscript_fast_indirect_calls() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OFFSCRIPT_FAST_INDIRECT_CALLS").as_deref() != Ok("0"))
}

pub(crate) fn optimize_indirect_calls_pre_finalize(
    func_env: &mut FuncEnvironment<'_>,
    builder: &mut FunctionBuilder<'_>,
) {
    if !offscript_fast_indirect_calls() {
        return;
    }
    if func_env.has_func_ref_loads {
        hoist_vm_func_ref_loads(func_env.isa.pointer_bytes(), builder.func, false);
    }
    if !func_env.non_collecting_calls.is_empty() && !func_env.dynamic_table_slots.is_empty() {
        dedup_table_def_loads_across_non_collecting(
            func_env.isa.pointer_bytes(),
            builder.func,
            &func_env.dynamic_table_slots,
            &func_env.non_collecting_calls,
        );
    }
}

fn has_candidate_vm_func_ref_loads(ptr_size: u8, func: &ir::Function) -> bool {
    let off_wasm_call = i32::from(ptr_size.vm_func_ref().wasm_call());
    let off_vmctx = i32::from(ptr_size.vm_func_ref().vmctx());
    let off_type_index = i32::from(ptr_size.vm_func_ref().type_index());
    for block in func.layout.blocks() {
        for inst in func.layout.block_insts(block) {
            if let ir::InstructionData::Load {
                opcode: ir::Opcode::Load,
                offset,
                flags,
                ..
            } = func.dfg.insts[inst]
            {
                let off = i32::from(offset);
                if (off == off_wasm_call || off == off_vmctx || off == off_type_index)
                    && func.dfg.mem_flags[flags].readonly()
                {
                    return true;
                }
            }
        }
    }
    false
}

fn hoist_vm_func_ref_loads(ptr_size: u8, func: &mut ir::Function, post_inline: bool) {
    use cranelift_codegen::cursor::Cursor;

    let num_blocks = func.layout.blocks().count();
    if post_inline && num_blocks > 48 {
        return;
    }
    if !has_candidate_vm_func_ref_loads(ptr_size, func) {
        return;
    }

    let mut alias_regions = crate::alias_region::AliasRegions::new(ptr_size);
    let descs = [
        alias_regions.vm_func_ref().wasm_call().to_deferred_load(func),
        alias_regions.vm_func_ref().vmctx().to_deferred_load(func),
        alias_regions.vm_func_ref().type_index().to_deferred_load(func),
    ];

    #[derive(Clone, Copy)]
    struct Entry {
        block: ir::Block,
        inst: ir::Inst,
        ptr: ir::Value,
        kind: u8,
        flags: ir::MemFlagsData,
        can_move: bool,
        has_trap: bool,
    }

    let mut loads: SmallVec<[Entry; 8]> = SmallVec::new();
    for block in func.layout.blocks() {
        for inst in func.layout.block_insts(block) {
            let ir::InstructionData::Load {
                opcode: ir::Opcode::Load,
                arg,
                offset,
                flags,
            } = func.dfg.insts[inst]
            else {
                continue;
            };
            let f = func.dfg.mem_flags[flags];
            if !f.readonly() || !f.aligned() {
                continue;
            }
            let off = i32::from(offset);
            let res_ty = func.dfg.value_type(func.dfg.first_result(inst));
            for (kind, desc) in descs.iter().enumerate() {
                if off == i32::try_from(desc.offset).unwrap()
                    && res_ty == desc.ty
                    && f.alias_region() == desc.flags.alias_region()
                {
                    loads.push(Entry {
                        block,
                        inst,
                        ptr: func.dfg.resolve_aliases(arg),
                        kind: kind as u8,
                        flags: f,
                        can_move: f.can_move(),
                        has_trap: f.trap_code().is_some(),
                    });
                    break;
                }
            }
        }
    }
    if loads.is_empty() {
        return;
    }

    let cfg = cranelift_codegen::flowgraph::ControlFlowGraph::with_function(func);
    let domtree = cranelift_codegen::dominator_tree::DominatorTree::with_function(func, &cfg);
    loads.retain(|e| domtree.is_reachable(e.block));
    if loads.is_empty() {
        return;
    }

    let pinned_notrap = |desc: &Load| {
        ir::MemFlagsData::trusted()
            .with_readonly()
            .with_alias_region(desc.flags.alias_region())
    };
    let set_inst_flags = |func: &mut ir::Function, inst: ir::Inst, new_f: ir::MemFlagsData| {
        let handle = func.dfg.mem_flags.insert(new_f).unwrap();
        if let ir::InstructionData::Load { flags, .. } = &mut func.dfg.insts[inst] {
            *flags = handle;
        }
    };

    // Pass 1: Call-free dominated redundant-load elimination (never extending
    // `(wasm_call, vmctx)` live ranges across `tail`-ABI calls, where turning
    // one `VMFuncRef*` into two live-across-call 64-bit values would evict
    // callee-saved GPRs and block direct `mov rdi, [ptr + 24]` into the first
    // argument register), plus full-CFG dominated null-trap elision across
    // calls and loops.
    let mut kept: SmallVec<[Entry; 8]> = SmallVec::with_capacity(loads.len());
    for mut cur in loads {
        if let Some(prev) = kept.iter().find(|prev| {
            prev.ptr == cur.ptr
                && prev.kind == cur.kind
                && (prev.block == cur.block || domtree.block_dominates(prev.block, cur.block))
                && no_safepoint_between_insts(func, &cfg, prev.inst, cur.inst)
        }) {
            func.layout.remove_inst(cur.inst);
            func.dfg.replace_with_aliases(cur.inst, prev.inst);
            continue;
        }
        if cur.has_trap
            && kept.iter().any(|prev| {
                prev.ptr == cur.ptr
                    && (prev.block == cur.block || domtree.block_dominates(prev.block, cur.block))
            })
        {
            let new_f = pinned_notrap(&descs[usize::from(cur.kind)]);
            set_inst_flags(func, cur.inst, new_f);
            cur.flags = new_f;
            cur.has_trap = false;
        }
        kept.push(cur);
    }

    // Pass 2: Hoist loop-invariant `VMFuncRef::type_index` (`kind == 2`) out of
    // compact loops (`<= 32` blocks) when `ptr` is defined before the loop and
    // guaranteed non-null at the loop preheader, while leaving `wasm_call` and
    // `vmctx` pinned at the `call_indirect` site to preserve 1-register
    // `VMFuncRef*` pressure across calls. Pin all surviving loads afterward so
    // Cranelift's egraph never speculates them above fast-path guards.
    if num_blocks <= 32
        && kept
            .iter()
            .any(|e| e.kind == 2 && !func.layout.is_cold(e.block))
    {
        let mut loops = cranelift_codegen::loop_analysis::LoopAnalysis::new();
        loops.compute(func, &cfg, &domtree);

        let mut keys: SmallVec<[(ir::Value, u8); 8]> = SmallVec::new();
        for e in &kept {
            if e.kind == 2 && !func.layout.is_cold(e.block) && !keys.contains(&(e.ptr, e.kind)) {
                keys.push((e.ptr, e.kind));
            }
        }

        for (ptr, kind) in keys {
            let ptr_def_block = match func.dfg.value_def(ptr) {
                ir::ValueDef::Result(def_inst, _) => func.layout.inst_block(def_inst),
                ir::ValueDef::Param(def_block, _) => Some(def_block),
                ir::ValueDef::Union(_, _) => None,
            };
            let Some(ptr_def_block) = ptr_def_block else {
                continue;
            };
            let group: SmallVec<[Entry; 4]> = kept
                .iter()
                .copied()
                .filter(|e| e.ptr == ptr && e.kind == kind && !func.layout.is_cold(e.block))
                .collect();
            if group.is_empty() {
                continue;
            }
            let statically_non_null = group.iter().any(|e| e.can_move);
            let mut common = group[0].block;
            for e in &group[1..] {
                while !domtree.block_dominates(common, e.block) {
                    common = domtree
                        .idom(common)
                        .expect("reachable blocks have a common dominator");
                }
            }
            if !domtree.block_dominates(ptr_def_block, common) {
                continue;
            }
            let mut hoisted_from_loop = false;
            while let Some(lp) = loops.innermost_loop(common) {
                let Some(parent) = domtree.idom(loops.loop_header(lp)) else {
                    break;
                };
                if !domtree.block_dominates(ptr_def_block, parent) {
                    break;
                }
                let non_null_at_parent = statically_non_null
                    || kept
                        .iter()
                        .any(|e| e.ptr == ptr && domtree.block_dominates(e.block, parent));
                if !non_null_at_parent {
                    break;
                }
                common = parent;
                hoisted_from_loop = true;
            }
            if !hoisted_from_loop {
                continue;
            }
            let Some(anchor) = group
                .iter()
                .find(|e| e.block == common)
                .map(|e| e.inst)
                .or_else(|| func.layout.last_inst(common))
            else {
                continue;
            };
            let srcloc = func.srcloc(anchor);
            let mut cursor = FuncCursor::new(func).at_inst(anchor);
            cursor.set_srcloc(srcloc);
            let mut desc = descs[usize::from(kind)];
            desc.flags = pinned_notrap(&desc);
            let value = desc.emit(&mut cursor, ptr);
            let replacement = cursor.func.dfg.value_def(value).unwrap_inst();
            kept.retain(|e| {
                if e.ptr == ptr && e.kind == kind && domtree.block_dominates(common, e.block) {
                    cursor.func.layout.remove_inst(e.inst);
                    cursor.func.dfg.replace_with_aliases(e.inst, replacement);
                    false
                } else {
                    true
                }
            });
            kept.push(Entry {
                block: common,
                inst: replacement,
                ptr,
                kind,
                flags: desc.flags,
                can_move: false,
                has_trap: false,
            });
        }
    }

    for e in &kept {
        if e.can_move {
            let new_f = pinned_notrap(&descs[usize::from(e.kind)]);
            set_inst_flags(func, e.inst, new_f);
        }
    }
}

fn dedup_table_def_loads_across_non_collecting(
    ptr_size: u8,
    func: &mut ir::Function,
    slots: &[ crate::func_environ::DynamicTableSlot ],
    non_collecting_calls: &[ir::Inst],
) {
    use crate::func_environ::DynamicTableSlot;

    if func.layout.blocks().count() > 24 {
        return;
    }
    let Some(vmctx) = func.special_param(ir::ArgumentPurpose::VMContext) else {
        return;
    };
    let mut alias_regions = crate::alias_region::AliasRegions::new(ptr_size);
    let base_desc = alias_regions.vm_table_definition().base().to_deferred_load(func);
    let elems_desc = alias_regions
        .vm_table_definition()
        .current_elements()
        .to_deferred_load(func);
    let from_desc = alias_regions.vm_table_import().from().to_deferred_load(func);

    let base_rel = i32::try_from(base_desc.offset).unwrap();
    let elems_rel = i32::try_from(elems_desc.offset).unwrap();
    let from_rel = i32::try_from(from_desc.offset).unwrap();

    #[derive(Clone, Copy)]
    struct TableLoad {
        block: ir::Block,
        inst: ir::Inst,
        key: (u8, u32, u8), // (0=defined/1=imported, table_slot_off, 0=base/1=elems)
        ty: ir::Type,
    }

    let match_imported_from = |arg: ir::Value| -> Option<u32> {
        let def_inst = func.dfg.value_def(arg).inst()?;
        let ir::InstructionData::Load {
            opcode: ir::Opcode::Load,
            arg: base_arg,
            offset,
            flags,
        } = func.dfg.insts[def_inst]
        else {
            return None;
        };
        if func.dfg.resolve_aliases(base_arg) != vmctx {
            return None;
        }
        let f = func.dfg.mem_flags[flags];
        if f.alias_region() != from_desc.flags.alias_region() {
            return None;
        }
        let off = i32::from(offset);
        slots.iter().find_map(|slot| match *slot {
            DynamicTableSlot::Imported(import_off)
                if off == i32::try_from(import_off).unwrap() + from_rel =>
            {
                Some(import_off)
            }
            _ => None,
        })
    };

    let mut candidates: SmallVec<[TableLoad; 8]> = SmallVec::new();
    for block in func.layout.blocks() {
        for inst in func.layout.block_insts(block) {
            let ir::InstructionData::Load {
                opcode: ir::Opcode::Load,
                arg,
                offset,
                flags,
            } = func.dfg.insts[inst]
            else {
                continue;
            };
            let f = func.dfg.mem_flags[flags];
            if f.readonly() {
                continue;
            }
            let region = f.alias_region();
            let field_kind = if region == base_desc.flags.alias_region() {
                0u8
            } else if region == elems_desc.flags.alias_region() {
                1u8
            } else {
                continue;
            };
            let rel_expected = if field_kind == 0 { base_rel } else { elems_rel };
            let off = i32::from(offset);
            let resolved_arg = func.dfg.resolve_aliases(arg);
            let ty = func.dfg.value_type(func.dfg.first_result(inst));
            if resolved_arg == vmctx {
                if let Some(vmctx_off) = slots.iter().find_map(|slot| match *slot {
                    DynamicTableSlot::Defined(vmctx_off)
                        if off == i32::try_from(vmctx_off).unwrap() + rel_expected =>
                    {
                        Some(vmctx_off)
                    }
                    _ => None,
                }) {
                    candidates.push(TableLoad {
                        block,
                        inst,
                        key: (0, vmctx_off, field_kind),
                        ty,
                    });
                }
            } else if off == rel_expected
                && let Some(import_off) = match_imported_from(resolved_arg)
            {
                candidates.push(TableLoad {
                    block,
                    inst,
                    key: (1, import_off, field_kind),
                    ty,
                });
            }
        }
    }
    if candidates.len() < 2 {
        return;
    }

    let cfg = cranelift_codegen::flowgraph::ControlFlowGraph::with_function(func);
    let domtree = cranelift_codegen::dominator_tree::DominatorTree::with_function(func, &cfg);
    candidates.retain(|c| domtree.is_reachable(c.block));
    if candidates.len() < 2 {
        return;
    }

    let mut kept: SmallVec<[TableLoad; 8]> = SmallVec::with_capacity(candidates.len());
    for cur in candidates {
        let found_prev = kept
            .iter()
            .rev()
            .find(|prev| {
                prev.key == cur.key
                    && prev.ty == cur.ty
                    && (prev.block == cur.block || domtree.block_dominates(prev.block, cur.block))
                    && no_barrier_between_insts(func, &cfg, prev.inst, cur.inst, |inst| {
                        let opcode = func.dfg.insts[inst].opcode();
                        (opcode.is_call() && !non_collecting_calls.contains(&inst))
                            || opcode == ir::Opcode::StackSwitch
                    })
            })
            .copied();
        if let Some(prev) = found_prev {
            func.layout.remove_inst(cur.inst);
            func.dfg.replace_with_aliases(cur.inst, prev.inst);
            continue;
        }
        kept.push(cur);
    }
}

/// Cranelift's inliner lowers `call callee(a0, a1, ...)` into
/// `jump callee_entry(a0, a1, ...)`, leaving `vmctx` and passed GC refs wrapped
/// in single-predecessor block parameters until egraph runs. Resolving those
/// trivial parameters in RPO exposes `vmctx` across nested inlined callees to
/// `hoist_gc_metadata_func` and turns call-entry jumps into 0-arg bridges for
/// `coalesce_post_inline_gc_allocs`.
fn alias_single_pred_jump_params(func: &mut ir::Function) {
    let Some(entry) = func.layout.entry_block() else {
        return;
    };
    let mut pred_count = cranelift_entity::SecondaryMap::<ir::Block, u32>::with_default(0);
    pred_count[entry] = 2; // Never strip function entry params.
    for block in func.layout.blocks() {
        for inst in func.layout.block_insts(block) {
            for bc in func
                .dfg
                .insts[inst]
                .branch_destination(&func.dfg.jump_tables, &func.dfg.exception_tables)
            {
                let target = bc.block(&func.dfg.value_lists);
                pred_count[target] = pred_count[target].saturating_add(1);
            }
        }
    }

    let mut visited = cranelift_entity::SecondaryMap::<ir::Block, bool>::with_default(false);
    let mut queue = std::collections::VecDeque::new();
    visited[entry] = true;
    queue.push_back(entry);

    while let Some(block) = queue.pop_front() {
        let Some(term) = func.layout.last_inst(block) else {
            continue;
        };
        if let ir::InstructionData::Jump { destination, .. } = func.dfg.insts[term] {
            let target = destination.block(&func.dfg.value_lists);
            let num_params = func.dfg.num_block_params(target);
            if target != block
                && pred_count[target] == 1
                && num_params > 0
                && destination.len(&func.dfg.value_lists) == num_params
            {
                let mut args: SmallVec<[ir::Value; 8]> = SmallVec::with_capacity(num_params);
                let mut all_values = true;
                for arg in destination.args(&func.dfg.value_lists) {
                    if let Some(v) = arg.as_value() {
                        args.push(v);
                    } else {
                        all_values = false;
                        break;
                    }
                }
                if all_values {
                    let params: SmallVec<[ir::Value; 8]> =
                        func.dfg.block_params(target).iter().copied().collect();
                    let mut cleared = destination;
                    cleared.clear(&mut func.dfg.value_lists);
                    if let ir::InstructionData::Jump {
                        destination: dst_mut,
                        ..
                    } = &mut func.dfg.insts[term]
                    {
                        *dst_mut = cleared;
                    }
                    func.dfg.detach_block_params(target);
                    for (p, a) in params.into_iter().zip(args) {
                        let resolved = func.dfg.resolve_aliases(a);
                        if p != resolved {
                            func.dfg.change_to_alias(p, resolved);
                        }
                    }
                }
            }
        }
        for bc in func
            .dfg
            .insts[term]
            .branch_destination(&func.dfg.jump_tables, &func.dfg.exception_tables)
        {
            let succ = bc.block(&func.dfg.value_lists);
            if !visited[succ] {
                visited[succ] = true;
                queue.push_back(succ);
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct PostInlineAlloc {
    entry_b: ir::Block,
    fast_b: ir::Block,
    slow_b: ir::Block,
    merge_b: ir::Block,
    heap_data: ir::Value,
    heap_base: ir::Value,
    bump_32: ir::Value,
    bump_64: ir::Value,
    bump_32_inst: ir::Inst,
    end_32_inst: ir::Inst,
    bump_64_inst: ir::Inst,
    new_bump_inst: ir::Inst,
    end_64_inst: ir::Inst,
    cond_inst: ir::Inst,
    brif_inst: ir::Inst,
    fast_bump_store_inst: ir::Inst,
    obj_ptr_fast: ir::Value,
    obj_ptr_fast_inst: ir::Inst,
    fast_jump_inst: ir::Inst,
    slow_jump_inst: ir::Inst,
    total_size: u32,
    chain_len: usize,
}

fn remap_inst_operands(
    dfg: &mut ir::DataFlowGraph,
    inst: ir::Inst,
    map: &std::collections::HashMap<ir::Value, ir::Value>,
) {
    let resolved_args: SmallVec<[ir::Value; 6]> = dfg
        .inst_args(inst)
        .iter()
        .map(|&a| dfg.resolve_aliases(a))
        .collect();
    for (slot, &resolved) in dfg.inst_args_mut(inst).iter_mut().zip(&resolved_args) {
        if let Some(&mapped) = map.get(&resolved) {
            *slot = mapped;
        }
    }
    let mut tmp_bcs: SmallVec<[ir::BlockCall; 2]> = dfg.insts[inst]
        .branch_destination(&dfg.jump_tables, &dfg.exception_tables)
        .iter()
        .copied()
        .collect();
    let mut changed_bc = false;
    for bc in &mut tmp_bcs {
        let orig: SmallVec<[ir::BlockArg; 8]> = bc.args(&dfg.value_lists).collect();
        let mut any = false;
        let mut updated: SmallVec<[ir::BlockArg; 8]> = SmallVec::with_capacity(orig.len());
        for arg in orig {
            if let ir::BlockArg::Value(v) = arg {
                let rv = dfg.resolve_aliases(v);
                if let Some(&mapped) = map.get(&rv) {
                    updated.push(ir::BlockArg::Value(mapped));
                    any = true;
                    continue;
                }
            }
            updated.push(arg);
        }
        if any {
            bc.clear(&mut dfg.value_lists);
            bc.extend(updated, &mut dfg.value_lists);
            changed_bc = true;
        }
    }
    if changed_bc {
        for (dst, src) in dfg.insts[inst]
            .branch_destination_mut(&mut dfg.jump_tables, &mut dfg.exception_tables)
            .iter_mut()
            .zip(tmp_bcs)
        {
            *dst = src;
        }
    }
}

fn coalesce_post_inline_gc_allocs(ptr_size: u8, func: &mut ir::Function) {
    use cranelift_codegen::cursor::Cursor;

    const MAX_CHAIN_LEN: usize = 6;
    const MAX_CHAIN_BYTES: u32 = 4096;
    const MAX_BETWEEN_INSTS: usize = 36;

    let Some(vmctx) = func.special_param(ir::ArgumentPurpose::VMContext) else {
        return;
    };
    let mut alias_regions = crate::alias_region::AliasRegions::new(ptr_size);
    let gc_heap_data_meta = alias_regions.vmctx().gc_heap_data().to_deferred_load(func);
    let store_ctx_meta = alias_regions.vmctx().store_context().to_deferred_load(func);
    let heap_base_meta = alias_regions.vmstore_context_gc_heap_base_load(
        func,
        ir::MemFlagsData::trusted().with_readonly().with_can_move(),
    );
    let bump_load = alias_regions
        .vm_copying_heap_data()
        .bump_ptr()
        .to_deferred_load(func);
    let end_load = alias_regions
        .vm_copying_heap_data()
        .active_space_end()
        .to_deferred_load(func);
    let bump_region = bump_load.flags.alias_region();
    let end_region = end_load.flags.alias_region();
    let bump_off = i32::try_from(bump_load.offset).unwrap();
    let end_off = i32::try_from(end_load.offset).unwrap();

    let recompute_counts = |func: &ir::Function,
                            pred_count: &mut cranelift_entity::SecondaryMap<ir::Block, u32>,
                            use_count: &mut cranelift_entity::SecondaryMap<ir::Value, u32>| {
        pred_count.clear();
        use_count.clear();
        for block in func.layout.blocks() {
            for inst in func.layout.block_insts(block) {
                for bc in func.dfg.insts[inst]
                    .branch_destination(&func.dfg.jump_tables, &func.dfg.exception_tables)
                {
                    let target = bc.block(&func.dfg.value_lists);
                    pred_count[target] = pred_count[target].saturating_add(1);
                }
                for_each_inst_value(func, inst, |val| {
                    let resolved = func.dfg.resolve_aliases(val);
                    use_count[resolved] = use_count[resolved].saturating_add(1);
                });
            }
        }
    };

    let detect_diamond = |func: &ir::Function,
                          pred_count: &cranelift_entity::SecondaryMap<ir::Block, u32>,
                          entry_b: ir::Block|
     -> Option<PostInlineAlloc> {
        let brif_inst = func.layout.last_inst(entry_b)?;
        let ir::InstructionData::Brif {
            arg: cond_arg,
            blocks: [b_then, b_else],
            ..
        } = func.dfg.insts[brif_inst]
        else {
            return None;
        };
        if b_then.len(&func.dfg.value_lists) != 0 || b_else.len(&func.dfg.value_lists) != 0 {
            return None;
        }
        let fast_b = b_then.block(&func.dfg.value_lists);
        let slow_b = b_else.block(&func.dfg.value_lists);
        if fast_b == slow_b
            || func.layout.is_cold(fast_b)
            || !func.layout.is_cold(slow_b)
            || pred_count[fast_b] != 1
            || pred_count[slow_b] != 1
        {
            return None;
        }
        let fast_jump_inst = func.layout.last_inst(fast_b)?;
        let slow_jump_inst = func.layout.last_inst(slow_b)?;
        let (
            ir::InstructionData::Jump {
                destination: fast_dest,
                ..
            },
            ir::InstructionData::Jump {
                destination: slow_dest,
                ..
            },
        ) = (func.dfg.insts[fast_jump_inst], func.dfg.insts[slow_jump_inst])
        else {
            return None;
        };
        let merge_b = fast_dest.block(&func.dfg.value_lists);
        let num_merge_params = func.dfg.num_block_params(merge_b);
        if slow_dest.block(&func.dfg.value_lists) != merge_b
            || pred_count[merge_b] != 2
            || num_merge_params < 2
            || fast_dest.len(&func.dfg.value_lists) != num_merge_params
            || slow_dest.len(&func.dfg.value_lists) != num_merge_params
        {
            return None;
        }

        let cond_val = func.dfg.resolve_aliases(cond_arg);
        let cond_inst = func.dfg.value_def(cond_val).inst()?;
        if func.layout.inst_block(cond_inst) != Some(entry_b) {
            return None;
        }
        let ir::InstructionData::IntCompare {
            opcode: ir::Opcode::Icmp,
            cond: ir::condcodes::IntCC::UnsignedLessThanOrEqual,
            args: [new_bump_arg, end_64_arg],
        } = func.dfg.insts[cond_inst]
        else {
            return None;
        };
        let new_bump_val = func.dfg.resolve_aliases(new_bump_arg);
        let new_bump_inst = func.dfg.value_def(new_bump_val).inst()?;
        if func.layout.inst_block(new_bump_inst) != Some(entry_b) {
            return None;
        }
        let ir::InstructionData::Binary {
            opcode: ir::Opcode::Iadd,
            args: [nb_a, nb_b],
        } = func.dfg.insts[new_bump_inst]
        else {
            return None;
        };
        let r_nba = func.dfg.resolve_aliases(nb_a);
        let r_nbb = func.dfg.resolve_aliases(nb_b);
        let const_i64 = |v: ir::Value| -> Option<u32> {
            let inst = func.dfg.value_def(v).inst()?;
            let ir::InstructionData::UnaryImm {
                opcode: ir::Opcode::Iconst,
                imm,
            } = func.dfg.insts[inst]
            else {
                return None;
            };
            let bits = u64::try_from(imm.bits()).ok()?;
            let sz = u32::try_from(bits).ok()?;
            (sz >= 8 && sz <= MAX_CHAIN_BYTES && sz % 8 == 0).then_some(sz)
        };
        let (bump_64, aligned_size) = if let Some(sz) = const_i64(r_nbb) {
            (r_nba, sz)
        } else if let Some(sz) = const_i64(r_nba) {
            (r_nbb, sz)
        } else {
            return None;
        };

        let bump_64_inst = func.dfg.value_def(bump_64).inst()?;
        if func.layout.inst_block(bump_64_inst) != Some(entry_b)
            || func.dfg.value_type(bump_64) != ir::types::I64
        {
            return None;
        }
        let ir::InstructionData::Unary {
            opcode: ir::Opcode::Uextend,
            arg: bump_32_arg,
        } = func.dfg.insts[bump_64_inst]
        else {
            return None;
        };
        let bump_32 = func.dfg.resolve_aliases(bump_32_arg);
        let bump_32_inst = func.dfg.value_def(bump_32).inst()?;
        if func.layout.inst_block(bump_32_inst) != Some(entry_b)
            || func.dfg.value_type(bump_32) != ir::types::I32
        {
            return None;
        }
        let ir::InstructionData::Load {
            opcode: ir::Opcode::Load,
            arg: hd1,
            offset: o1,
            flags: f1,
        } = func.dfg.insts[bump_32_inst]
        else {
            return None;
        };
        if i32::from(o1) != bump_off || func.dfg.mem_flags[f1] != bump_load.flags {
            return None;
        }

        let end_64 = func.dfg.resolve_aliases(end_64_arg);
        let end_64_inst = func.dfg.value_def(end_64).inst()?;
        if func.layout.inst_block(end_64_inst) != Some(entry_b)
            || func.dfg.value_type(end_64) != ir::types::I64
        {
            return None;
        }
        let ir::InstructionData::Unary {
            opcode: ir::Opcode::Uextend,
            arg: end_32_arg,
        } = func.dfg.insts[end_64_inst]
        else {
            return None;
        };
        let end_32 = func.dfg.resolve_aliases(end_32_arg);
        let end_32_inst = func.dfg.value_def(end_32).inst()?;
        if func.layout.inst_block(end_32_inst) != Some(entry_b)
            || func.dfg.value_type(end_32) != ir::types::I32
        {
            return None;
        }
        let ir::InstructionData::Load {
            opcode: ir::Opcode::Load,
            arg: hd2,
            offset: o2,
            flags: f2,
        } = func.dfg.insts[end_32_inst]
        else {
            return None;
        };
        let heap_data = func.dfg.resolve_aliases(hd1);
        if i32::from(o2) != end_off
            || func.dfg.mem_flags[f2] != end_load.flags
            || func.dfg.resolve_aliases(hd2) != heap_data
        {
            return None;
        }

        // Validate `fast_b` and extract `fast_bump_store_inst`, `obj_ptr_fast`, `heap_base`.
        let mut fast_args = fast_dest.args(&func.dfg.value_lists);
        let fj_arg0 = func.dfg.resolve_aliases(fast_args.next()?.as_value()?);
        let fj_arg1 = func.dfg.resolve_aliases(fast_args.next()?.as_value()?);
        if fj_arg0 != bump_32 {
            return None;
        }
        let obj_ptr_fast = fj_arg1;
        let obj_ptr_fast_inst = func.dfg.value_def(obj_ptr_fast).inst()?;
        if func.layout.inst_block(obj_ptr_fast_inst) != Some(fast_b) {
            return None;
        }
        let ir::InstructionData::Binary {
            opcode: ir::Opcode::Iadd,
            args: [op_a, op_b],
        } = func.dfg.insts[obj_ptr_fast_inst]
        else {
            return None;
        };
        let r_opa = func.dfg.resolve_aliases(op_a);
        let r_opb = func.dfg.resolve_aliases(op_b);
        let is_bump_64 = |v: ir::Value| -> bool {
            v == bump_64
                || func.dfg.value_def(v).inst().is_some_and(|ui| {
                    func.dfg.value_type(v) == ir::types::I64
                        && matches!(
                            func.dfg.insts[ui],
                            ir::InstructionData::Unary {
                                opcode: ir::Opcode::Uextend,
                                arg,
                            } if func.dfg.resolve_aliases(arg) == bump_32
                        )
                })
        };
        let heap_base = if is_bump_64(r_opa) {
            r_opb
        } else if is_bump_64(r_opb) {
            r_opa
        } else {
            return None;
        };
        if func
            .dfg
            .value_def(heap_base)
            .inst()
            .and_then(|i| func.layout.inst_block(i))
            == Some(fast_b)
        {
            return None;
        }

        let mut fast_bump_store_inst = None;
        for inst in func.layout.block_insts(fast_b) {
            if inst == fast_jump_inst {
                continue;
            }
            let data = &func.dfg.insts[inst];
            let op = data.opcode();
            if op.is_call() || op.is_branch() || op.is_terminator() || op.is_return() {
                return None;
            }
            if op.can_store() {
                match *data {
                    ir::InstructionData::Store {
                        opcode: ir::Opcode::Istore32,
                        args: [sval, saddr],
                        offset,
                        flags,
                    } if i32::from(offset) == bump_off
                        && func.dfg.mem_flags[flags] == bump_load.flags
                        && func.dfg.resolve_aliases(saddr) == heap_data =>
                    {
                        if fast_bump_store_inst.is_some() {
                            return None;
                        }
                        let rsval = func.dfg.resolve_aliases(sval);
                        let valid_bump_val = rsval == new_bump_val
                            || func.dfg.value_def(rsval).inst().is_some_and(|si| {
                                matches!(
                                    func.dfg.insts[si],
                                    ir::InstructionData::Binary {
                                        opcode: ir::Opcode::Iadd,
                                        args: [sa, sb],
                                    } if (is_bump_64(func.dfg.resolve_aliases(sa))
                                        && const_i64(func.dfg.resolve_aliases(sb))
                                            == Some(aligned_size))
                                        || (is_bump_64(func.dfg.resolve_aliases(sb))
                                            && const_i64(func.dfg.resolve_aliases(sa))
                                                == Some(aligned_size))
                                )
                            });
                        if !valid_bump_val {
                            return None;
                        }
                        fast_bump_store_inst = Some(inst);
                    }
                    ir::InstructionData::Store {
                        opcode: ir::Opcode::Store,
                        args: [sval, saddr],
                        ..
                    } if func.dfg.resolve_aliases(saddr) == obj_ptr_fast
                        && func.dfg.resolve_aliases(sval) != obj_ptr_fast => {}
                    _ => return None,
                }
            } else if op.can_load() {
                match *data {
                    ir::InstructionData::Load { flags, .. }
                        if func.dfg.mem_flags[flags].trap_code().is_none()
                            && func.dfg.mem_flags[flags].readonly() => {}
                    _ => return None,
                }
            } else if op.can_trap() {
                return None;
            }
        }
        let fast_bump_store_inst = fast_bump_store_inst?;

        // Validate `slow_b`: has at least one `call` (`gc_alloc_raw`) and no
        // branches/traps before `slow_jump_inst`.
        let mut has_slow_call = false;
        for inst in func.layout.block_insts(slow_b) {
            if inst == slow_jump_inst {
                continue;
            }
            let data = &func.dfg.insts[inst];
            let op = data.opcode();
            if op == ir::Opcode::Call {
                has_slow_call = true;
            } else if op.is_call()
                || op.is_branch()
                || op.is_terminator()
                || op.is_return()
            {
                return None;
            } else if op.can_load() {
                let ok = matches!(
                    *data,
                    ir::InstructionData::Load { flags, .. }
                    | ir::InstructionData::LoadNoOffset { flags, .. }
                    if func.dfg.mem_flags[flags].trap_code().is_none()
                );
                if !ok {
                    return None;
                }
            } else if op.can_store() {
                let ok = matches!(
                    *data,
                    ir::InstructionData::Store { flags, .. }
                    | ir::InstructionData::StoreNoOffset { flags, .. }
                    if func.dfg.mem_flags[flags].trap_code().is_none()
                );
                if !ok {
                    return None;
                }
            } else if op.can_trap() {
                return None;
            }
        }
        if !has_slow_call {
            return None;
        }

        Some(PostInlineAlloc {
            entry_b,
            fast_b,
            slow_b,
            merge_b,
            heap_data,
            heap_base,
            bump_32,
            bump_64,
            bump_32_inst,
            end_32_inst,
            bump_64_inst,
            new_bump_inst,
            end_64_inst,
            cond_inst,
            brif_inst,
            fast_bump_store_inst,
            obj_ptr_fast,
            obj_ptr_fast_inst,
            fast_jump_inst,
            slow_jump_inst,
            total_size: aligned_size,
            chain_len: 1,
        })
    };

    let mut pred_count = cranelift_entity::SecondaryMap::<ir::Block, u32>::with_default(0);
    let mut use_count = cranelift_entity::SecondaryMap::<ir::Value, u32>::with_default(0);
    recompute_counts(func, &mut pred_count, &mut use_count);

    let block_order: Vec<ir::Block> = func.layout.blocks().collect();
    for entry_b in block_order {
        if !func.layout.is_block_inserted(entry_b) {
            continue;
        }
        let Some(mut cur_alloc) = detect_diamond(func, &pred_count, entry_b) else {
            continue;
        };

        while cur_alloc.chain_len < MAX_CHAIN_LEN {
            // Walk 0..=4 single-predecessor 0-arg `jump` hops from `cur_alloc.merge_b`
            // to find a candidate next diamond `next_alloc`.
            let mut bridge_blocks: SmallVec<[ir::Block; 6]> = smallvec![cur_alloc.merge_b];
            let mut next_alloc_opt = detect_diamond(func, &pred_count, cur_alloc.merge_b);
            while next_alloc_opt.is_none() && bridge_blocks.len() < 5 {
                let tail = *bridge_blocks.last().unwrap();
                let Some(last_i) = func.layout.last_inst(tail) else {
                    break;
                };
                let ir::InstructionData::Jump { destination, .. } = func.dfg.insts[last_i] else {
                    break;
                };
                if destination.len(&func.dfg.value_lists) != 0 {
                    break;
                }
                let target = destination.block(&func.dfg.value_lists);
                if pred_count[target] != 1
                    || func.dfg.num_block_params(target) != 0
                    || target == cur_alloc.entry_b
                    || bridge_blocks.contains(&target)
                {
                    break;
                }
                bridge_blocks.push(target);
                next_alloc_opt = detect_diamond(func, &pred_count, target);
            }
            let Some(next_alloc) = next_alloc_opt else {
                break;
            };
            if next_alloc.entry_b == cur_alloc.entry_b {
                break;
            }
            let Some(new_total) = cur_alloc
                .total_size
                .checked_add(next_alloc.total_size)
                .filter(|&sum| sum <= MAX_CHAIN_BYTES)
            else {
                break;
            };
            let matches_meta_load = |val: ir::Value, load: &Load| -> Option<ir::Value> {
                let inst = func.dfg.value_def(val).inst()?;
                let ir::InstructionData::Load {
                    opcode: ir::Opcode::Load,
                    arg,
                    offset,
                    flags,
                } = func.dfg.insts[inst]
                else {
                    return None;
                };
                let f = func.dfg.mem_flags[flags];
                let pinned = ir::MemFlagsData::trusted()
                    .with_readonly()
                    .with_alias_region(load.flags.alias_region());
                (i32::from(offset) == i32::try_from(load.offset).unwrap()
                    && (f == load.flags || f == pinned)
                    && func.dfg.value_type(val) == load.ty)
                    .then(|| func.dfg.resolve_aliases(arg))
            };
            let is_vmctx_hd = |v: ir::Value| matches_meta_load(v, &gc_heap_data_meta) == Some(vmctx);
            let is_vmctx_hb = |v: ir::Value| {
                matches_meta_load(v, &heap_base_meta)
                    .and_then(|sc| matches_meta_load(sc, &store_ctx_meta))
                    == Some(vmctx)
            };
            let same_hd = cur_alloc.heap_data == next_alloc.heap_data
                || (is_vmctx_hd(cur_alloc.heap_data) && is_vmctx_hd(next_alloc.heap_data));
            let same_hb = cur_alloc.heap_base == next_alloc.heap_base
                || (is_vmctx_hb(cur_alloc.heap_base) && is_vmctx_hb(next_alloc.heap_base));
            if !same_hd || !same_hb {
                break;
            }
            let def_in_bridges = |v: ir::Value| -> bool {
                match func.dfg.value_def(v) {
                    ir::ValueDef::Param(b, _) => bridge_blocks.contains(&b),
                    ir::ValueDef::Result(i, _) => func
                        .layout
                        .inst_block(i)
                        .is_some_and(|b| bridge_blocks.contains(&b)),
                    ir::ValueDef::Union(_, _) => true,
                }
            };
            if def_in_bridges(cur_alloc.heap_data) || def_in_bridges(cur_alloc.heap_base) {
                break;
            }

            let b_prelude = [
                next_alloc.bump_32_inst,
                next_alloc.end_32_inst,
                next_alloc.bump_64_inst,
                next_alloc.new_bump_inst,
                next_alloc.end_64_inst,
                next_alloc.cond_inst,
                next_alloc.brif_inst,
            ];
            let mut bridge_jumps: SmallVec<[ir::Inst; 5]> = SmallVec::new();
            for &bb in &bridge_blocks[..bridge_blocks.len() - 1] {
                bridge_jumps.push(func.layout.last_inst(bb).unwrap());
            }

            // Verify that in `next_alloc.entry_b`, once `bump_32_inst` or
            // `end_32_inst` appears, only `b_prelude` or pure `Iconst`s follow.
            let mut seen_b_prelude = false;
            let mut prelude_clean = true;
            for inst in func.layout.block_insts(next_alloc.entry_b) {
                if b_prelude.contains(&inst) {
                    seen_b_prelude = true;
                } else if seen_b_prelude
                    && !matches!(
                        func.dfg.insts[inst],
                        ir::InstructionData::UnaryImm {
                            opcode: ir::Opcode::Iconst,
                            ..
                        }
                    )
                {
                    prelude_clean = false;
                    break;
                }
            }
            if !prelude_clean || !seen_b_prelude {
                break;
            }

            let mut between_insts: Vec<ir::Inst> = Vec::new();
            for &bb in &bridge_blocks {
                for inst in func.layout.block_insts(bb) {
                    if !bridge_jumps.contains(&inst) && !b_prelude.contains(&inst) {
                        between_insts.push(inst);
                    }
                }
            }
            if between_insts.len() > MAX_BETWEEN_INSTS {
                break;
            }

            let is_hoistable = |func: &ir::Function, inst: ir::Inst| -> bool {
                matches!(
                    func.dfg.insts[inst].opcode(),
                    ir::Opcode::Iconst
                        | ir::Opcode::F32const
                        | ir::Opcode::F64const
                        | ir::Opcode::StackAddr
                )
            };

            // Validate `between_insts`.
            let a_obj_ptr_param = func.dfg.block_params(cur_alloc.merge_b)[1];
            let mut raw_ptrs: SmallVec<[ir::Value; 8]> = smallvec![a_obj_ptr_param];
            let mut raw_ptr_uses: SmallVec<[u32; 8]> = smallvec![0];
            let mut between_ok = true;
            for &inst in &between_insts {
                let data = &func.dfg.insts[inst];
                let op = data.opcode();
                if op.is_call()
                    || op.is_branch()
                    || op.is_terminator()
                    || op.is_return()
                    || op == ir::Opcode::StackSwitch
                {
                    between_ok = false;
                    break;
                }
                let mut touches_raw = false;
                for_each_inst_value(func, inst, |val| {
                    let rv = func.dfg.resolve_aliases(val);
                    if let Some(pos) = raw_ptrs.iter().position(|&p| p == rv) {
                        raw_ptr_uses[pos] += 1;
                        touches_raw = true;
                    }
                });
                if touches_raw {
                    let is_iconst = |v: ir::Value| {
                        func.dfg.value_def(v).inst().is_some_and(|i| {
                            matches!(
                                func.dfg.insts[i],
                                ir::InstructionData::UnaryImm {
                                    opcode: ir::Opcode::Iconst,
                                    ..
                                }
                            )
                        })
                    };
                    match *data {
                        ir::InstructionData::Binary {
                            opcode: ir::Opcode::Iadd,
                            args: [a, b],
                        } => {
                            let ra = func.dfg.resolve_aliases(a);
                            let rb = func.dfg.resolve_aliases(b);
                            if (raw_ptrs.contains(&ra) && !raw_ptrs.contains(&rb) && is_iconst(rb))
                                || (raw_ptrs.contains(&rb)
                                    && !raw_ptrs.contains(&ra)
                                    && is_iconst(ra))
                            {
                                raw_ptrs.push(func.dfg.first_result(inst));
                                raw_ptr_uses.push(0);
                            } else {
                                between_ok = false;
                                break;
                            }
                        }
                        ir::InstructionData::Store {
                            opcode:
                                ir::Opcode::Store
                                | ir::Opcode::Istore8
                                | ir::Opcode::Istore16
                                | ir::Opcode::Istore32,
                            args: [v_arg, a_arg],
                            ..
                        } => {
                            let rv = func.dfg.resolve_aliases(v_arg);
                            let ra = func.dfg.resolve_aliases(a_arg);
                            if !raw_ptrs.contains(&ra) || raw_ptrs.contains(&rv) {
                                between_ok = false;
                                break;
                            }
                        }
                        _ => {
                            between_ok = false;
                            break;
                        }
                    }
                } else if op.can_store() {
                    // Permit only `safepoints.rs` stack-slot spill stores (`store notrap` to `stack_addr`).
                    let ok_spill = match *data {
                        ir::InstructionData::Store {
                            opcode: ir::Opcode::Store,
                            args: [_, a_arg],
                            flags,
                            ..
                        } if func.dfg.mem_flags[flags].trap_code().is_none() => {
                            let ra = func.dfg.resolve_aliases(a_arg);
                            func.dfg
                                .value_def(ra)
                                .inst()
                                .is_some_and(|ai| func.dfg.insts[ai].opcode() == ir::Opcode::StackAddr)
                        }
                        _ => false,
                    };
                    if !ok_spill {
                        between_ok = false;
                        break;
                    }
                } else if op.can_load() {
                    let ok_load = match *data {
                        ir::InstructionData::Load { flags, .. }
                        | ir::InstructionData::LoadNoOffset { flags, .. } => {
                            let mf = func.dfg.mem_flags[flags];
                            mf.trap_code().is_none()
                                && mf.alias_region() != bump_region
                                && mf.alias_region() != end_region
                        }
                        _ => false,
                    };
                    if !ok_load {
                        between_ok = false;
                        break;
                    }
                } else if op.can_trap() {
                    between_ok = false;
                    break;
                }
            }
            if !between_ok
                || raw_ptrs
                    .iter()
                    .zip(&raw_ptr_uses)
                    .any(|(&p, &u)| use_count[p] != u)
            {
                break;
            }

            // Ensure no non-hoistable value defined in `bridge_blocks` or `next_alloc.fast_b`
            // escapes `{bridge_blocks, next_alloc.fast_b, next_alloc.slow_b}`.
            let mut confined_defs: Vec<(ir::Value, u32)> = Vec::new();
            for &p in func.dfg.block_params(cur_alloc.merge_b) {
                confined_defs.push((p, 0));
            }
            for &inst in &between_insts {
                if !is_hoistable(func, inst) {
                    for &r in func.dfg.inst_results(inst) {
                        confined_defs.push((r, 0));
                    }
                }
            }
            for &inst in &b_prelude {
                for &r in func.dfg.inst_results(inst) {
                    confined_defs.push((r, 0));
                }
            }
            for inst in func.layout.block_insts(next_alloc.fast_b) {
                if !is_hoistable(func, inst) {
                    for &r in func.dfg.inst_results(inst) {
                        confined_defs.push((r, 0));
                    }
                }
            }
            for &blk in bridge_blocks
                .iter()
                .chain([&next_alloc.fast_b, &next_alloc.slow_b])
            {
                for inst in func.layout.block_insts(blk) {
                    for_each_inst_value(func, inst, |val| {
                        let rv = func.dfg.resolve_aliases(val);
                        if let Some(entry) = confined_defs.iter_mut().find(|(v, _)| *v == rv) {
                            entry.1 += 1;
                        }
                    });
                }
            }
            if confined_defs
                .iter()
                .any(|&(v, local_u)| use_count[v] != local_u)
            {
                break;
            }

            // All checks passed! Fold `next_alloc` into `cur_alloc`.
            // 1. Hoist constant / stack_addr defs out of `between_insts` and
            //    `next_alloc.fast_b` into `cur_alloc.entry_b` before `bump_32_inst`.
            let anchor_prelude = if func
                .layout
                .block_insts(cur_alloc.entry_b)
                .position(|i| i == cur_alloc.end_32_inst)
                < func
                    .layout
                    .block_insts(cur_alloc.entry_b)
                    .position(|i| i == cur_alloc.bump_32_inst)
            {
                cur_alloc.end_32_inst
            } else {
                cur_alloc.bump_32_inst
            };
            between_insts.retain(|&inst| {
                if is_hoistable(func, inst) {
                    func.layout.remove_inst(inst);
                    let mut pos = FuncCursor::new(func).at_inst(anchor_prelude);
                    pos.insert_inst(inst);
                    false
                } else {
                    true
                }
            });
            let fast_b_insts_snapshot: SmallVec<[ir::Inst; 16]> =
                func.layout.block_insts(next_alloc.fast_b).collect();
            for inst in fast_b_insts_snapshot {
                if is_hoistable(func, inst) {
                    func.layout.remove_inst(inst);
                    let mut pos = FuncCursor::new(func).at_inst(anchor_prelude);
                    pos.insert_inst(inst);
                }
            }

            // 2. Update `cur_alloc`'s bump capacity check and fast bump store to `new_total`.
            let new_total_val = {
                let mut pos = FuncCursor::new(func).at_inst(cur_alloc.new_bump_inst);
                pos.ins().iconst(ir::types::I64, i64::from(new_total))
            };
            let first_nb_is_bump = matches!(
                func.dfg.insts[cur_alloc.new_bump_inst],
                ir::InstructionData::Binary {
                    opcode: ir::Opcode::Iadd,
                    args: [a, _],
                } if func.dfg.resolve_aliases(a) == cur_alloc.bump_64
            );
            if let ir::InstructionData::Binary {
                opcode: ir::Opcode::Iadd,
                args: [a, b],
            } = &mut func.dfg.insts[cur_alloc.new_bump_inst]
            {
                if first_nb_is_bump {
                    *b = new_total_val;
                } else {
                    *a = new_total_val;
                }
            }
            let new_bump_res = func.dfg.first_result(cur_alloc.new_bump_inst);
            if let ir::InstructionData::Store {
                opcode: ir::Opcode::Istore32,
                args: [sval, _],
                ..
            } = &mut func.dfg.insts[cur_alloc.fast_bump_store_inst]
            {
                *sval = new_bump_res;
            }

            // 3. Build `fast_map` and `slow_map` from `cur_alloc`'s merge jumps,
            //    and remove `cur_alloc.fast_jump_inst` & `cur_alloc.slow_jump_inst`.
            let mut fast_map: std::collections::HashMap<ir::Value, ir::Value> =
                std::collections::HashMap::new();
            let mut slow_map: std::collections::HashMap<ir::Value, ir::Value> =
                std::collections::HashMap::new();
            {
                let ir::InstructionData::Jump {
                    destination: fj, ..
                } = func.dfg.insts[cur_alloc.fast_jump_inst]
                else {
                    unreachable!()
                };
                let ir::InstructionData::Jump {
                    destination: sj, ..
                } = func.dfg.insts[cur_alloc.slow_jump_inst]
                else {
                    unreachable!()
                };
                let f_vals: SmallVec<[ir::Value; 8]> = fj
                    .args(&func.dfg.value_lists)
                    .map(|a| func.dfg.resolve_aliases(a.as_value().unwrap()))
                    .collect();
                let s_vals: SmallVec<[ir::Value; 8]> = sj
                    .args(&func.dfg.value_lists)
                    .map(|a| func.dfg.resolve_aliases(a.as_value().unwrap()))
                    .collect();
                for ((&param, &fv), &sv) in func
                    .dfg
                    .block_params(cur_alloc.merge_b)
                    .iter()
                    .zip(&f_vals)
                    .zip(&s_vals)
                {
                    fast_map.insert(param, fv);
                    slow_map.insert(param, sv);
                }
            }
            func.layout.remove_inst(cur_alloc.fast_jump_inst);
            func.layout.remove_inst(cur_alloc.slow_jump_inst);

            // 4. Clone `between_insts` onto `cur_alloc.fast_b` and `cur_alloc.slow_b`.
            for &inst in &between_insts {
                let srcloc = func.srcloc(inst);

                let f_clone = func.dfg.clone_inst(inst);
                if !srcloc.is_default() {
                    func.set_srcloc(f_clone, srcloc);
                }
                remap_inst_operands(&mut func.dfg, f_clone, &fast_map);
                {
                    let mut pos = FuncCursor::new(func).at_bottom(cur_alloc.fast_b);
                    pos.insert_inst(f_clone);
                }

                let s_clone = func.dfg.clone_inst(inst);
                if !srcloc.is_default() {
                    func.set_srcloc(s_clone, srcloc);
                }
                remap_inst_operands(&mut func.dfg, s_clone, &slow_map);
                {
                    let mut pos = FuncCursor::new(func).at_bottom(cur_alloc.slow_b);
                    pos.insert_inst(s_clone);
                }

                let orig_res: SmallVec<[ir::Value; 2]> =
                    func.dfg.inst_results(inst).iter().copied().collect();
                let f_res: SmallVec<[ir::Value; 2]> =
                    func.dfg.inst_results(f_clone).iter().copied().collect();
                let s_res: SmallVec<[ir::Value; 2]> =
                    func.dfg.inst_results(s_clone).iter().copied().collect();
                for ((or, fr), sr) in orig_res.into_iter().zip(f_res).zip(s_res) {
                    fast_map.insert(or, fr);
                    slow_map.insert(or, sr);
                }
            }

            // 5. Append `next_alloc`'s fast-path header stores & jump onto `cur_alloc.fast_b`.
            let prev_offset = cur_alloc.total_size;
            let (b_bump_32_fast, b_obj_ptr_fast) = {
                let mut pos = FuncCursor::new(func).at_bottom(cur_alloc.fast_b);
                let off32 = pos.ins().iconst(ir::types::I32, i64::from(prev_offset));
                let b32 = pos.ins().iadd(cur_alloc.bump_32, off32);
                let off64 = pos.ins().iconst(ir::types::I64, i64::from(prev_offset));
                let ptr64 = pos.ins().iadd(cur_alloc.obj_ptr_fast, off64);
                (b32, ptr64)
            };
            fast_map.insert(next_alloc.bump_32, b_bump_32_fast);
            fast_map.insert(next_alloc.obj_ptr_fast, b_obj_ptr_fast);

            let remaining_fast: SmallVec<[ir::Inst; 16]> =
                func.layout.block_insts(next_alloc.fast_b).collect();
            for inst in remaining_fast {
                if inst == next_alloc.fast_bump_store_inst || inst == next_alloc.obj_ptr_fast_inst {
                    continue;
                }
                if matches!(
                    func.dfg.insts[inst],
                    ir::InstructionData::Unary {
                        opcode: ir::Opcode::Uextend,
                        arg,
                    } if func.dfg.resolve_aliases(arg) == next_alloc.bump_32
                ) {
                    continue;
                }
                let mut uses_b_bump64 = false;
                for_each_inst_value(func, inst, |v| {
                    let rv = func.dfg.resolve_aliases(v);
                    if rv == next_alloc.bump_64
                        || func.dfg.value_def(rv).inst().is_some_and(|ui| {
                            matches!(
                                func.dfg.insts[ui],
                                ir::InstructionData::Unary {
                                    opcode: ir::Opcode::Uextend,
                                    arg,
                                } if func.dfg.resolve_aliases(arg) == next_alloc.bump_32
                            )
                        })
                    {
                        uses_b_bump64 = true;
                    }
                });
                if uses_b_bump64 {
                    continue;
                }
                func.layout.remove_inst(inst);
                remap_inst_operands(&mut func.dfg, inst, &fast_map);
                let mut pos = FuncCursor::new(func).at_bottom(cur_alloc.fast_b);
                pos.insert_inst(inst);
            }

            // 6. Move all of `next_alloc.slow_b` (including its `gc_alloc_raw` call,
            //    preserved `user_stack_maps`, and `slow_jump_inst`) onto `cur_alloc.slow_b`.
            let remaining_slow: SmallVec<[ir::Inst; 24]> =
                func.layout.block_insts(next_alloc.slow_b).collect();
            for inst in remaining_slow {
                func.layout.remove_inst(inst);
                remap_inst_operands(&mut func.dfg, inst, &slow_map);
                let mut pos = FuncCursor::new(func).at_bottom(cur_alloc.slow_b);
                pos.insert_inst(inst);
            }

            // 7. Detach and remove `bridge_blocks`, `next_alloc.fast_b`, `next_alloc.slow_b`.
            for &bb in &bridge_blocks {
                func.dfg.detach_block_params(bb);
                let rem: SmallVec<[ir::Inst; 32]> = func.layout.block_insts(bb).collect();
                for inst in rem {
                    func.dfg.detach_inst_results(inst);
                }
                func.layout.remove_block_and_insts(bb);
            }
            for bb in [next_alloc.fast_b, next_alloc.slow_b] {
                let rem: SmallVec<[ir::Inst; 16]> = func.layout.block_insts(bb).collect();
                for inst in rem {
                    func.dfg.detach_inst_results(inst);
                }
                func.layout.remove_block_and_insts(bb);
            }

            cur_alloc.merge_b = next_alloc.merge_b;
            cur_alloc.fast_jump_inst = next_alloc.fast_jump_inst;
            cur_alloc.slow_jump_inst = next_alloc.slow_jump_inst;
            cur_alloc.total_size = new_total;
            cur_alloc.chain_len += 1;
            recompute_counts(func, &mut pred_count, &mut use_count);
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
/// can run between the allocation and the store, and deduplicate repeated
/// non-fresh card marks to the exact same `(object, slot)` when no safepoint
/// can run between them.
fn elide_fresh_card_marks(func_env: &mut FuncEnvironment<'_>, builder: &mut FunctionBuilder<'_>) {
    let state = &mut func_env.stacks.array_lengths;
    if !offscript_elide_fresh_card_marks() || state.card_marks.is_empty() {
        state.card_marks.clear();
        state.fresh.clear();
        return;
    }
    let card_marks = core::mem::take(&mut state.card_marks);
    let fresh = core::mem::take(&mut state.fresh);
    let func = &mut builder.func;

    let mut active: Vec<CardMarkRecord> = card_marks
        .iter()
        .filter(|rec| func.layout.inst_block(rec.store).is_some())
        .map(|rec| {
            let object = func.dfg.resolve_aliases(rec.object);
            let slot = rec.slot.map(|s| match s {
                CardSlotKey::ConstOffset(off) => CardSlotKey::ConstOffset(off),
                CardSlotKey::DynamicElem {
                    base_size,
                    elem_size,
                    index,
                } => CardSlotKey::DynamicElem {
                    base_size,
                    elem_size,
                    index: func.dfg.resolve_aliases(index),
                },
            });
            CardMarkRecord {
                store: rec.store,
                object,
                slot,
            }
        })
        .collect();

    if !active.is_empty() {
        let has_fresh_candidate = !fresh.is_empty()
            && active
                .iter()
                .any(|rec| fresh.contains_key(&rec.object));

        let has_duplicate_slot = if active.len() >= 2 {
            let mut seen = std::collections::HashSet::with_capacity(active.len());
            active.iter().any(|rec| {
                rec.slot
                    .is_some_and(|slot| !seen.insert((rec.object, slot)))
            })
        } else {
            false
        };

        if has_fresh_candidate || has_duplicate_slot {
            let cfg = cranelift_codegen::flowgraph::ControlFlowGraph::with_function(func);

            if has_fresh_candidate {
                let mut survivors = Vec::with_capacity(active.len());
                for rec in active {
                    if let Some(&alloc_block) = fresh.get(&rec.object)
                        && no_safepoint_between(func, &cfg, alloc_block, rec.store)
                    {
                        func.layout.remove_inst(rec.store);
                    } else {
                        survivors.push(rec);
                    }
                }
                active = survivors;
            }

            if active.len() >= 2 {
                let mut dup_check = std::collections::HashSet::with_capacity(active.len());
                let still_has_dups = active.iter().any(|rec| {
                    rec.slot
                        .is_some_and(|slot| !dup_check.insert((rec.object, slot)))
                });
                if still_has_dups {
                    let domtree =
                        cranelift_codegen::dominator_tree::DominatorTree::with_function(func, &cfg);
                    let mut kept_by_key: std::collections::HashMap<
                        (ir::Value, CardSlotKey),
                        SmallVec<[ir::Inst; 2]>,
                    > = std::collections::HashMap::new();
                    for rec in &active {
                        let Some(slot) = rec.slot else {
                            continue;
                        };
                        let Some(cur_block) = func.layout.inst_block(rec.store) else {
                            continue;
                        };
                        if !domtree.is_reachable(cur_block) {
                            continue;
                        }
                        let prior = kept_by_key.entry((rec.object, slot)).or_default();
                        let covered = prior.iter().any(|&prev_store| {
                            let Some(prev_block) = func.layout.inst_block(prev_store) else {
                                return false;
                            };
                            domtree.block_dominates(prev_block, cur_block)
                                && no_safepoint_between_insts(func, &cfg, prev_store, rec.store)
                        });
                        if covered {
                            func.layout.remove_inst(rec.store);
                        } else {
                            prior.push(rec.store);
                        }
                    }
                }
            }
        }
    }

    // Keep the allocations for the next function.
    let state = &mut func_env.stacks.array_lengths;
    state.card_marks = card_marks;
    state.card_marks.clear();
    state.fresh = fresh;
    state.fresh.clear();
}

/// Offscript: whether every instruction emitted into `func.layout` after
/// `def_inst` (in `def_block`) through `cur_block` (and any out-of-line blocks
/// inserted after `def_block`) is free of safepoints (`is_call` / `StackSwitch`).
/// Callers must first verify `def_inst` dominates `cur_block` within the same
/// `CastFacts::active_loop_id`.
fn no_safepoint_since_in_layout(
    func: &ir::Function,
    def_block: ir::Block,
    def_inst: ir::Inst,
    cur_block: ir::Block,
) -> bool {
    const MAX_BLOCKS: usize = 16;
    if func.layout.inst_block(def_inst) != Some(def_block) {
        return false;
    }
    let is_safepoint = |inst: ir::Inst| {
        let opcode = func.dfg.insts[inst].opcode();
        opcode.is_call() || opcode == ir::Opcode::StackSwitch
    };
    let mut seen_def = false;
    for inst in func.layout.block_insts(def_block) {
        if seen_def {
            if is_safepoint(inst) {
                return false;
            }
        } else if inst == def_inst {
            seen_def = true;
        }
    }
    if !seen_def {
        return false;
    }
    if def_block == cur_block {
        return true;
    }
    let mut scanned = 0usize;
    let mut seen_cur = false;
    let mut next = func.layout.next_block(def_block);
    while let Some(blk) = next {
        scanned += 1;
        if scanned > MAX_BLOCKS {
            return false;
        }
        if blk == cur_block {
            seen_cur = true;
        }
        for inst in func.layout.block_insts(blk) {
            if is_safepoint(inst) {
                return false;
            }
        }
        next = func.layout.next_block(blk);
    }
    seen_cur
}

/// Offscript: whether every path from immediately after `start_inst` to
/// `end_inst` that does not pass through `start_inst`'s block again is free
/// of safepoints. Assumes `start_inst`'s block dominates `end_inst`'s block.
fn no_safepoint_between_insts(
    func: &ir::Function,
    cfg: &cranelift_codegen::flowgraph::ControlFlowGraph,
    start_inst: ir::Inst,
    end_inst: ir::Inst,
) -> bool {
    no_barrier_between_insts(func, cfg, start_inst, end_inst, |inst| {
        let opcode = func.dfg.insts[inst].opcode();
        opcode.is_call() || opcode == ir::Opcode::StackSwitch
    })
}

fn no_barrier_between_insts(
    func: &ir::Function,
    cfg: &cranelift_codegen::flowgraph::ControlFlowGraph,
    start_inst: ir::Inst,
    end_inst: ir::Inst,
    is_barrier: impl Fn(ir::Inst) -> bool,
) -> bool {
    const MAX_BLOCKS: usize = 64;
    if start_inst == end_inst {
        return false;
    }
    let Some(start_block) = func.layout.inst_block(start_inst) else {
        return false;
    };
    let Some(end_block) = func.layout.inst_block(end_inst) else {
        return false;
    };
    if start_block == end_block {
        let mut seen_start = false;
        for inst in func.layout.block_insts(start_block) {
            if inst == end_inst {
                return seen_start;
            }
            if seen_start && is_barrier(inst) {
                return false;
            }
            if inst == start_inst {
                seen_start = true;
            }
        }
        return false;
    }
    let mut after_start = false;
    for inst in func.layout.block_insts(start_block) {
        if after_start && is_barrier(inst) {
            return false;
        }
        if inst == start_inst {
            after_start = true;
        }
    }
    if !after_start {
        return false;
    }
    let clean_before = |block: ir::Block, stop: Option<ir::Inst>| {
        func.layout
            .block_insts(block)
            .take_while(|&inst| Some(inst) != stop)
            .all(|inst| !is_barrier(inst))
    };
    let mut seen = std::collections::HashSet::new();
    let mut stack: Vec<ir::Block> = cfg.pred_iter(end_block).map(|p| p.block).collect();
    let mut cyclic = false;
    while let Some(block) = stack.pop() {
        if block == start_block {
            continue;
        }
        if block == end_block {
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
    clean_before(end_block, if cyclic { None } else { Some(end_inst) })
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

    let known_const_in_bounds = func_env
        .fresh_array_const_len(&builder.func, array_ref)
        .zip(constant_u32_eval(&builder.func, index, 3))
        .filter(|&(const_len, const_idx)| const_idx < const_len)
        .map(|(const_len, _)| const_len);
    let len = match known_const_in_bounds {
        Some(_) => None,
        None => {
            let len = translate_array_len(func_env, builder, array_ref).unwrap();
            let in_bounds = builder.ins().icmp(IntCC::UnsignedLessThan, index, len);
            func_env.trapz(builder, in_bounds, TRAP_ARRAY_OUT_OF_BOUNDS);
            Some(len)
        }
    };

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
        let constant_offset = constant_u32_eval(&builder.func, index, 3)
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
            if let Some(offset) = constant_offset
                && func_env.stacks.cast_facts.fast_enabled()
                && let Ok(access_size) = u8::try_from(elem_size)
            {
                return Ok(func_env.prepare_gc_ref_access_with_dom(
                    builder,
                    array_ref,
                    BoundsCheck::StaticOffset {
                        offset,
                        access_size,
                    },
                    true,
                ));
            }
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
    let len = len.unwrap_or_else(|| {
        builder
            .ins()
            .iconst(ir::types::I32, i64::from(known_const_in_bounds.unwrap()))
    });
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

    let (base_size, elem_size) = {
        let layout = func_env.array_layout(array_type_index)?;
        (layout.base_size, layout.elem_size)
    };
    let slot = match constant_u32_eval(&builder.func, index, 3) {
        Some(idx) => Some(CardSlotKey::ConstOffset(
            u64::from(base_size) + u64::from(idx) * u64::from(elem_size),
        )),
        None => Some(CardSlotKey::DynamicElem {
            base_size,
            elem_size,
            index,
        }),
    };

    let array_ty = func_env.types.unwrap_array(array_type_index)?;
    let elem_ty = array_ty.0.element_type;

    write_field_of(
        func_env,
        builder,
        Some((array_ref, slot)),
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

/// Offscript: whether an object's header `kind` is `expected` or a subtype of
/// it, as an `i32`. Of the bits that `VMGcKind::matches` compares, one is set
/// in no other kind, so a test of that one, which can read the header in place,
/// decides.
fn kind_matches(builder: &mut FunctionBuilder<'_>, kind: ir::Value, expected: VMGcKind) -> ir::Value {
    const EQ: u32 = VMGcKind::EqRef as u32;
    const ANY: u32 = VMGcKind::AnyRef as u32;
    const ARRAY: u32 = VMGcKind::ArrayRef as u32;
    const STRUCT: u32 = VMGcKind::StructRef as u32;
    const OTHERS: u32 = VMGcKind::ExternRef as u32 | VMGcKind::ExnRef as u32 | ANY;
    const _: () = {
        assert!((EQ & !ANY).is_power_of_two() && (EQ & !ANY) & OTHERS == 0);
        assert!((EQ & !ANY) & ARRAY & STRUCT != 0);
        assert!((ARRAY & !EQ).is_power_of_two() && (ARRAY & !EQ) & (OTHERS | STRUCT) == 0);
        assert!((STRUCT & !EQ).is_power_of_two() && (STRUCT & !EQ) & (OTHERS | ARRAY) == 0);
    };
    let bit = match expected {
        VMGcKind::EqRef => EQ & !ANY,
        VMGcKind::ArrayRef => ARRAY & !EQ,
        VMGcKind::StructRef => STRUCT & !EQ,
        _ => unreachable!("no type test asks for {expected:?}"),
    };
    let bit = builder.ins().iconst(ir::types::I32, i64::from(bit));
    let masked = builder.ins().band(kind, bit);
    let matches = builder.ins().icmp_imm_u(IntCC::NotEqual, masked, 0);
    builder.ins().uextend(ir::types::I32, matches)
}

pub fn translate_ref_test(
    func_env: &mut FuncEnvironment<'_>,
    builder: &mut FunctionBuilder<'_>,
    test_ty: WasmRefType,
    val: ir::Value,
    val_ty: WasmRefType,
) -> WasmResult<ir::Value> {
    log::trace!("translate_ref_test({test_ty:?}, {val:?})");

    if matches!(test_ty.heap_type, WasmHeapType::ConcreteCont(_)) {
        // TODO(#10248) GC integration for stack switching
        return stack_switching_unsupported();
    }

    let fast_casts = func_env.stacks.cast_facts.fast_enabled();
    let val_canon = builder.func.dfg.resolve_aliases(val);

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
        if fast_casts && func_env.stacks.cast_facts.non_i31(val_canon) {
            let result = if test_ty.nullable {
                func_env.translate_ref_is_null(builder.cursor(), val, val_ty)?
            } else {
                builder.ins().iconst(ir::types::I32, 0)
            };
            log::trace!("translate_ref_test(..) -> {result:?}");
            return Ok(result);
        }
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
    let proven_non_null = func_env.stacks.cast_facts.non_null(val_canon, None);
    let proven_non_i31 = fast_casts && func_env.stacks.cast_facts.non_i31(val_canon);
    let proven_non_smi = fast_casts && func_env.stacks.cast_facts.non_smi(val_canon);

    let val_might_be_null = val_ty.nullable && !proven_non_null;
    let static_might_be_i31 = is_any_hierarchy
        && match val_ty.heap_type {
            WasmHeapType::Any | WasmHeapType::Eq => true,
            WasmHeapType::Struct
            | WasmHeapType::ConcreteStruct(_)
            | WasmHeapType::Array
            | WasmHeapType::ConcreteArray(_)
            | WasmHeapType::None => false,
            _ => true,
        };
    let static_might_be_smi = is_any_hierarchy
        && small
        && match val_ty.heap_type {
            WasmHeapType::Any | WasmHeapType::Eq | WasmHeapType::Struct => true,
            WasmHeapType::ConcreteStruct(ty) => {
                let sub = &func_env.types[ty.unwrap_module_type_index()];
                !sub.is_final || wasmtime_environ::offscript_is_number_type(sub)
            }
            WasmHeapType::Array | WasmHeapType::ConcreteArray(_) | WasmHeapType::None => false,
            _ => true,
        };
    let val_might_be_i31 = static_might_be_i31 && !proven_non_i31;
    let val_might_be_smi = static_might_be_smi && !proven_non_smi;
    let val_might_be_low_bit = val_might_be_i31 || val_might_be_smi;

    // Wave 10D: If an earlier dominating test already loaded `VMGcHeader.ty`
    // (or `VMGcKind`) into a GC-invariant `I32` SSA value, answer concrete and
    // abstract kind tests directly from that SSA integer with zero heap loads!
    if fast_casts {
        match test_ty.heap_type {
            WasmHeapType::ConcreteArray(ty)
            | WasmHeapType::ConcreteStruct(ty)
            | WasmHeapType::ConcreteExn(ty)
            | WasmHeapType::ConcreteFunc(ty) => {
                if let Some(cached_ty) = func_env.stacks.cast_facts.header_type_id(val_canon) {
                    let expected_interned_ty = ty.unwrap_module_type_index();
                    let expected_shared_ty = func_env
                        .module_interned_to_shared_ty(&mut builder.cursor(), expected_interned_ty);
                    let mut result = func_env.is_subtype_with_sentinel(
                        builder,
                        cached_ty,
                        expected_shared_ty,
                        expected_interned_ty,
                        true,
                    );
                    if val_might_be_smi
                        && matches!(test_ty.heap_type, WasmHeapType::ConcreteStruct(_))
                        && wasmtime_environ::offscript_is_number_type(
                            &func_env.types[expected_interned_ty],
                        )
                    {
                        let is_smi = if !val_might_be_i31 {
                            let bit = builder
                                .ins()
                                .band_imm_u(val, i64::from(wasmtime_environ::SMALL_INTEGER_TAG));
                            builder.ins().ushr_imm_u(bit, 1)
                        } else {
                            let low = builder
                                .ins()
                                .band_imm_u(val, i64::from(wasmtime_environ::SMALL_INTEGER_MASK));
                            let eq = builder.ins().icmp_imm_u(
                                IntCC::Equal,
                                low,
                                i64::from(wasmtime_environ::SMALL_INTEGER_TAG),
                            );
                            builder.ins().uextend(ir::types::I32, eq)
                        };
                        result = builder.ins().bor(result, is_smi);
                    }
                    if test_ty.nullable && val_might_be_null {
                        let is_null =
                            func_env.translate_ref_is_null(builder.cursor(), val, val_ty)?;
                        result = builder.ins().bor(result, is_null);
                    }
                    log::trace!("translate_ref_test(cached_ty) -> {result:?}");
                    return Ok(result);
                }
            }
            WasmHeapType::Eq | WasmHeapType::Struct | WasmHeapType::Array => {
                if let Some(cached_kind) = func_env.stacks.cast_facts.header_kind(val_canon) {
                    let expected_kind = match test_ty.heap_type {
                        WasmHeapType::Eq => VMGcKind::EqRef,
                        WasmHeapType::Struct => VMGcKind::StructRef,
                        WasmHeapType::Array => VMGcKind::ArrayRef,
                        _ => unreachable!(),
                    };
                    let mut result = kind_matches(builder, cached_kind, expected_kind);
                    if test_ty.nullable && val_might_be_null {
                        let is_null =
                            func_env.translate_ref_is_null(builder.cursor(), val, val_ty)?;
                        result = builder.ins().bor(result, is_null);
                    }
                    log::trace!("translate_ref_test(cached_kind) -> {result:?}");
                    return Ok(result);
                }
            }
            _ => {}
        }
    }

    // MarkCompactHeap::initialize_null_header reserves granule zero with
    // no matching kind and a type index unequal to every registered type.
    // Only read it when the heap is already required at instantiation. An
    // otherwise heap-free module may test a null reference without ever
    // allocating a heap. Never pass the reserved index to is_subtype: a
    // non-final type checks `actual_shared_ty != u32::MAX` (or kind when
    // `!fast_casts`) before calling the `is_subtype` libcall.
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
                fast_casts
                    || check_kind_before_subtype
                    || func_env.types[ty.unwrap_module_type_index()].is_final
            }
            _ => false,
        };

    let is_concrete_test = matches!(
        test_ty.heap_type,
        WasmHeapType::ConcreteArray(_)
            | WasmHeapType::ConcreteStruct(_)
            | WasmHeapType::ConcreteExn(_)
            | WasmHeapType::ConcreteFunc(_)
    );
    let is_kind_test = matches!(
        test_ty.heap_type,
        WasmHeapType::Eq | WasmHeapType::Struct | WasmHeapType::Array
    );
    let needs_null_guard = val_might_be_null && !null_fails_header_test;
    let needs_kind_guard = !fast_casts
        && check_kind_before_subtype
        && match test_ty.heap_type {
            WasmHeapType::ConcreteArray(ty)
            | WasmHeapType::ConcreteStruct(ty)
            | WasmHeapType::ConcreteExn(ty) => {
                !func_env.types[ty.unwrap_module_type_index()].is_final
            }
            _ => false,
        };
    let needs_continue_block =
        !fast_casts || needs_null_guard || val_might_be_low_bit || needs_kind_guard;
    // Never add a second block parameter to `continue_block`: `branch_facts`
    // only jump-threads `continue_block` when its sole block parameter is
    // `result` (used nowhere else). When `!needs_continue_block`, the header
    // load executes in the dominating straight-line block and its `I32` SSA
    // result remains valid across moving-GC safepoints and calls.
    let track_meta = fast_casts && !needs_continue_block && (is_concrete_test || is_kind_test);
    let continue_block = needs_continue_block.then(|| builder.create_block());

    // Keep canonical `val == 0` and `(val & mask) != 0` predicates for
    // branch_facts to thread across chains of tests, including Number.
    if needs_null_guard {
        let continue_block = continue_block.unwrap();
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
        let continue_block = continue_block.unwrap();
        let is_low_bit = if val_might_be_smi {
            builder
                .ins()
                .band_imm_u(val, i64::from(wasmtime_environ::SMALL_INTEGER_MASK))
        } else {
            builder
                .ins()
                .band_imm_u(val, i64::from(wasmtime_environ::I31_DISCRIMINANT))
        };
        let is_number_or_struct = val_might_be_smi
            && match test_ty.heap_type {
                WasmHeapType::Struct => true,
                WasmHeapType::ConcreteStruct(ty) => wasmtime_environ::offscript_is_number_type(
                    &func_env.types[ty.unwrap_module_type_index()],
                ),
                _ => false,
            };
        let not_low_bit_block = builder.create_block();
        if is_number_or_struct {
            let low_block = builder.create_block();
            builder
                .ins()
                .brif(is_low_bit, low_block, &[], not_low_bit_block, &[]);
            builder.switch_to_block(low_block);
            builder.seal_block(low_block);
            // Inside `low_block`, `(val & 3) != 0`, so `val` is either an `i31`
            // (bit 0 = 1) or an immediate Number (bit 1 = 1, bit 0 = 0).
            let result_when_low_bit = if !val_might_be_i31
                || matches!(
                    val_ty.heap_type,
                    WasmHeapType::Struct | WasmHeapType::ConcreteStruct(_)
                )
            {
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
        } else if !val_might_be_i31 && test_ty.heap_type == WasmHeapType::Eq {
            let one = builder.ins().iconst(ir::types::I32, 1);
            builder.ins().brif(
                is_low_bit,
                continue_block,
                &[one.into()],
                not_low_bit_block,
                &[],
            );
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
    let dom_access = fast_casts && !needs_continue_block && !val_might_be_null;
    let load_and_check_kind = |func_env: &mut FuncEnvironment<'_>,
                               builder: &mut FunctionBuilder,
                               val: ir::Value,
                               expected_kind: VMGcKind|
     -> (ir::Value, ir::Value) {
        let kind_addr = func_env.prepare_gc_ref_access_with_dom(
            builder,
            val,
            BoundsCheck::StaticObjectField {
                offset: wasmtime_environ::VM_GC_HEADER_KIND_OFFSET,
                access_size: wasmtime_environ::VM_GC_KIND_SIZE,
                object_size: wasmtime_environ::VM_GC_HEADER_SIZE,
            },
            dom_access,
        );
        let kind_flags = func_env
            .gc_memflags(&mut builder.func, GcAccess::HeaderKind)
            .with_readonly();
        let actual_kind = builder.ins().load(ir::types::I32, kind_flags, kind_addr, 0);
        let masked_kind = if track_meta {
            let mask = builder
                .ins()
                .iconst(ir::types::I32, i64::from(VMGcKind::MASK));
            builder.ins().band(actual_kind, mask)
        } else {
            actual_kind
        };
        (kind_matches(builder, masked_kind, expected_kind), masked_kind)
    };
    let (result, heap_meta) = match test_ty.heap_type {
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
        | WasmHeapType::I31
        | WasmHeapType::ConcreteCont(_) => {
            unreachable!("handled top, bottom, i31, and cont types above")
        }

        // For these abstract but non-top and non-bottom types, we check the
        // `VMGcKind` that is in the object's header.
        WasmHeapType::Eq => load_and_check_kind(func_env, builder, val, VMGcKind::EqRef),
        WasmHeapType::Struct => load_and_check_kind(func_env, builder, val, VMGcKind::StructRef),
        WasmHeapType::Array => load_and_check_kind(func_env, builder, val, VMGcKind::ArrayRef),

        // For concrete types, we need to do a full subtype check between the
        // `VMSharedTypeIndex` in the object's header and the
        // `ModuleInternedTypeIndex` we have here.
        WasmHeapType::ConcreteArray(ty)
        | WasmHeapType::ConcreteStruct(ty)
        | WasmHeapType::ConcreteExn(ty) => {
            // An `anyref` can be a host `externref` internalized by
            // `any.convert_extern` (or granule-0 null header), and such an
            // object's header holds `VMSharedTypeIndex::reserved_value()`
            // (`u32::MAX`) rather than a registered type index. When
            // `fast_casts` is enabled, `is_subtype_with_sentinel` rejects
            // `u32::MAX` in the cold non-final slow path without reading
            // `HeaderKind` on the hot path.
            let expected_interned_ty = ty.unwrap_module_type_index();
            let expected_is_final = func_env.types[expected_interned_ty].is_final;
            if !fast_casts && check_kind_before_subtype && !expected_is_final {
                let continue_block = continue_block.unwrap();
                let expected_kind = match test_ty.heap_type {
                    WasmHeapType::ConcreteArray(_) => VMGcKind::ArrayRef,
                    WasmHeapType::ConcreteStruct(_) => VMGcKind::StructRef,
                    _ => unreachable!(
                        "checked all of the `any` hierarchy (top, bottom, and i31ref further above)"
                    ),
                };
                let (kind_matches, _) = load_and_check_kind(func_env, builder, val, expected_kind);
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

            let expected_shared_ty =
                func_env.module_interned_to_shared_ty(&mut builder.cursor(), expected_interned_ty);

            let bounds = if fast_casts {
                BoundsCheck::StaticObjectField {
                    offset: wasmtime_environ::VM_GC_HEADER_TYPE_INDEX_OFFSET,
                    access_size: func_env.offsets.size_of_vmshared_type_index(),
                    object_size: wasmtime_environ::VM_GC_HEADER_SIZE,
                }
            } else {
                BoundsCheck::StaticOffset {
                    offset: wasmtime_environ::VM_GC_HEADER_TYPE_INDEX_OFFSET,
                    access_size: func_env.offsets.size_of_vmshared_type_index(),
                }
            };
            let ty_addr =
                func_env.prepare_gc_ref_access_with_dom(builder, val, bounds, dom_access);
            let ty_flags = func_env
                .gc_memflags(&mut builder.func, GcAccess::HeaderTypeIndex)
                .with_readonly();
            let actual_shared_ty = builder.ins().load(ir::types::I32, ty_flags, ty_addr, 0);

            let may_be_reserved =
                fast_casts && (check_kind_before_subtype || null_fails_header_test);
            let res = func_env.is_subtype_with_sentinel(
                builder,
                actual_shared_ty,
                expected_shared_ty,
                expected_interned_ty,
                may_be_reserved,
            );
            (res, actual_shared_ty)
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

            let res = func_env.is_subtype(
                builder,
                actual_shared_ty,
                expected_shared_ty,
                expected_interned_ty,
            );
            (res, actual_shared_ty)
        }
    };

    let Some(continue_block) = continue_block else {
        if track_meta {
            if is_concrete_test {
                func_env
                    .stacks
                    .cast_facts
                    .record_header_type_id(val_canon, heap_meta);
            } else if is_kind_test {
                func_env
                    .stacks
                    .cast_facts
                    .record_header_kind(val_canon, heap_meta);
            }
        }
        log::trace!("translate_ref_test(direct) -> {result:?}");
        return Ok(result);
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
        self.prepare_gc_ref_access_with_dom(builder, gc_ref, bounds_check, false)
    }

    /// Same as `prepare_gc_ref_access`, additionally reusing a safepoint-free
    /// dominating `obj_ptr = heap_base + uextend(gc_ref)` (when the GC heap's
    /// virtual-memory guard region covers the access without explicit bounds
    /// checks) and recording `obj_ptr` into `CastFacts` when `dominating` holds.
    fn prepare_gc_ref_access_with_dom(
        &mut self,
        builder: &mut FunctionBuilder,
        gc_ref: ir::Value,
        bounds_check: BoundsCheck,
        dominating: bool,
    ) -> ir::Value {
        log::trace!("prepare_gc_ref_access({gc_ref:?}, {bounds_check:?}, dom={dominating})");
        assert_eq!(builder.func.dfg.value_type(gc_ref), ir::types::I32);

        let gc_heap = self.get_gc_heap(&mut builder.func);
        let gc_heap = self.heaps[gc_heap].clone();

        if self.stacks.cast_facts.fast_enabled()
            && self.pointer_type() == ir::types::I64
        {
            let static_req = match bounds_check {
                BoundsCheck::StaticObjectField {
                    offset,
                    access_size,
                    object_size,
                } => {
                    let end = offset.checked_add(u32::from(access_size)).unwrap();
                    assert!(end <= object_size);
                    Some((offset, object_size))
                }
                BoundsCheck::StaticOffset {
                    offset,
                    access_size,
                } => offset
                    .checked_add(u32::from(access_size))
                    .map(|needed| (offset, needed)),
                BoundsCheck::DynamicObjectField { .. } => None,
            };
            if let Some((offset, needed_size)) = static_req
                && let Some(slack) = crate::bounds_checks::index_space_slack(self, &gc_heap)
                && u64::from(needed_size) <= slack
            {
                builder.ensure_inserted_block();
                let cur_block = builder.current_block().unwrap();
                let val_canon = builder.func.dfg.resolve_aliases(gc_ref);
                if let Some((obj_ptr, def_block, def_inst)) =
                    self.stacks.cast_facts.lookup_obj_ptr(val_canon, needed_size)
                    && no_safepoint_since_in_layout(&builder.func, def_block, def_inst, cur_block)
                {
                    let addr = if offset == 0 {
                        obj_ptr
                    } else {
                        builder.ins().iadd_imm_s(obj_ptr, i64::from(offset))
                    };
                    log::trace!("prepare_gc_ref_access(reused obj_ptr) -> {addr:?}");
                    return addr;
                }
                let idx64 = builder.ins().uextend(ir::types::I64, gc_ref);
                let obj_ptr = crate::bounds_checks::compute_addr(
                    &mut builder.cursor(),
                    &gc_heap,
                    ir::types::I64,
                    idx64,
                    0,
                );
                if dominating
                    && let Some(def_inst) = builder.func.dfg.value_def(obj_ptr).inst()
                {
                    let max_checked =
                        u32::try_from(slack.min(u64::from(u32::MAX))).unwrap_or(needed_size);
                    self.stacks.cast_facts.record_obj_ptr(
                        val_canon,
                        obj_ptr,
                        cur_block,
                        def_inst,
                        max_checked,
                    );
                }
                let addr = if offset == 0 {
                    obj_ptr
                } else {
                    builder.ins().iadd_imm_s(obj_ptr, i64::from(offset))
                };
                log::trace!("prepare_gc_ref_access(obj_ptr) -> {addr:?}");
                return addr;
            }
        }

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

        let fast_casts = self.stacks.cast_facts.fast_enabled();
        let val_canon = builder.func.dfg.resolve_aliases(gc_ref);
        let might_be_null =
            ty.nullable && !(fast_casts && self.stacks.cast_facts.non_null(val_canon, None));
        let might_be_i31 = !((fast_casts && self.stacks.cast_facts.non_i31(val_canon)))
            && match ty.heap_type {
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

        match (might_be_null, might_be_i31) {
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
        self.is_subtype_with_sentinel(builder, a, b, b_ty, false)
    }

    /// Emit code to check whether `a <: b` for two `VMSharedTypeIndex`es,
    /// optionally guarding against `a == u32::MAX` (`VMSharedTypeIndex::reserved_value()`)
    /// in the cold slow path when `a` may come from an `externref`, granule-0
    /// null header, or `CastFacts` non-heap sentinel.
    pub(crate) fn is_subtype_with_sentinel(
        &mut self,
        builder: &mut FunctionBuilder<'_>,
        a: ir::Value,
        b: ir::Value,
        b_ty: ModuleInternedTypeIndex,
        may_be_reserved: bool,
    ) -> ir::Value {
        log::trace!("is_subtype({a:?}, {b:?}, may_be_reserved={may_be_reserved})");

        // Current block: fast path for when `a == b`.
        let same_ty = builder.ins().icmp(IntCC::Equal, a, b);
        let same_ty = builder.ins().uextend(ir::types::I32, same_ty);

        // When `b` is final (and `b` is always a registered type `!= u32::MAX`),
        // `a == b` is a complete check even when `a == u32::MAX`.
        let b_is_final = self.types[b_ty].is_final;
        if b_is_final {
            return same_ty;
        }

        let diff_tys_block = builder.create_block();
        builder.set_cold_block(diff_tys_block);
        let continue_block = builder.create_block();

        builder.ins().brif(
            same_ty,
            continue_block,
            &[same_ty.into()],
            diff_tys_block,
            &[],
        );

        // Different types block: reject reserved `u32::MAX` if possible, else
        // fall back to the `is_subtype` libcall.
        builder.switch_to_block(diff_tys_block);
        builder.seal_block(diff_tys_block);
        if may_be_reserved {
            let call_block = builder.create_block();
            builder.set_cold_block(call_block);
            let reserved = builder.ins().iconst(ir::types::I32, i64::from(u32::MAX));
            let is_res = builder.ins().icmp(IntCC::Equal, a, reserved);
            let zero = builder.ins().iconst(ir::types::I32, 0);
            builder.ins().brif(
                is_res,
                continue_block,
                &[zero.into()],
                call_block,
                &[],
            );
            builder.switch_to_block(call_block);
            builder.seal_block(call_block);
        }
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

        builder.seal_block(continue_block);

        result
    }

    /// Offscript: if `array_ref` resolves (through SSA aliases and loop-invariant
    /// preheader aliases) to an array allocated in this function with a known
    /// compile-time constant length, return that length.
    pub(crate) fn fresh_array_const_len(
        &self,
        func: &ir::Function,
        array_ref: ir::Value,
    ) -> Option<u32> {
        if !offscript_fresh_array_checks() || self.stacks.array_lengths.fresh_array_lens.is_empty()
        {
            return None;
        }
        let mut cur = func.dfg.resolve_aliases(array_ref);
        for _ in 0..8 {
            if let Some(&len) = self.stacks.array_lengths.fresh_array_lens.get(&cur) {
                return Some(len);
            }
            let Some(parent) = self.stacks.cast_facts.parent_alias(cur) else {
                break;
            };
            let resolved = func.dfg.resolve_aliases(parent);
            if resolved == cur {
                break;
            }
            cur = resolved;
        }
        None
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
    if let Some(const_len) = constant_u32_eval(&builder.func, len, 3) {
        env.stacks
            .array_lengths
            .record_fresh_array_len(array, const_len);
    }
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
