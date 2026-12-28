//! Compiler for the copying (semi-space/Cheney) collector.
//!
//! Allocation is performed inline with a bump pointer when possible, falling
//! back to the `gc_alloc_raw` libcall when the active semi-space is full.
//! Read and write barriers are unnecessary (e.g. no reference counting and
//! no concurrent mutation during collection) but we do need stack maps so the
//! collector can find and update roots when it relocates objects.

use super::*;
use crate::TRAP_INTERNAL_ASSERT;
use crate::func_environ::FuncEnvironment;
use crate::translate::TargetEnvironment;
use cranelift_codegen::ir::{self, InstBuilder};
use cranelift_frontend::FunctionBuilder;
use wasmtime_environ::copying::{
    ALIGN, EXCEPTION_TAG_DEFINED_OFFSET, EXCEPTION_TAG_INSTANCE_OFFSET, InlineTraceInfo,
};
use wasmtime_environ::{
    GcTypeLayouts, ModuleInternedTypeIndex, TypeIndex, VMGcKind, WasmHeapTopType, WasmHeapType,
    WasmRefType, WasmResult, WasmStorageType, WasmValType, copying::CopyingTypeLayouts,
};

/// Offscript: whether a dynamic-length array's size is computed in 64 bits
/// and checked only on the allocation's slow path (`emit_inline_alloc`);
/// `OFFSCRIPT_WIDE_ARRAY_SIZE=0` restores the two overflow traps of
/// `emit_array_size`, for measurement.
fn offscript_wide_array_size() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OFFSCRIPT_WIDE_ARRAY_SIZE").as_deref() != Ok("0"))
}

#[derive(Default)]
pub struct CopyingCompiler {
    layouts: CopyingTypeLayouts,
}

impl CopyingCompiler {
    /// Load the pointer to the `VMCopyingHeapData` from vmctx.
    fn load_vmcopying_heap_data_ptr(
        func_env: &mut FuncEnvironment<'_>,
        builder: &mut FunctionBuilder,
    ) -> ir::Value {
        let vmctx = func_env.vmctx_val(&mut builder.cursor());
        func_env
            .alias_regions
            .vmctx()
            .gc_heap_data()
            .load(&mut builder.cursor(), vmctx)
    }

    /// Load the current bump pointer and active-space end from a `*mut
    /// VMCopyingHeapData`.
    ///
    /// Returns `(bump_ptr, active_space_end)` as `i32` values.
    fn load_bump_state(
        func_env: &mut FuncEnvironment<'_>,
        builder: &mut FunctionBuilder,
        ptr_to_heap_data: ir::Value,
    ) -> (ir::Value, ir::Value) {
        let bump_ptr = func_env
            .alias_regions
            .vm_copying_heap_data()
            .bump_ptr()
            .load(&mut builder.cursor(), ptr_to_heap_data);
        let active_space_end = func_env
            .alias_regions
            .vm_copying_heap_data()
            .active_space_end()
            .load(&mut builder.cursor(), ptr_to_heap_data);
        (bump_ptr, active_space_end)
    }

    /// Store the new bump pointer into the given `*mut VMCopyingHeapData`.
    ///
    /// Offscript: `end_of_object` is the `i64` end that the capacity check
    /// compared, stored as its low 32 bits (it fits: it is at most the active
    /// space's end). On x64 that stores the register's low half directly; an
    /// `ireduce` would be folded into a second, 32-bit, addition.
    fn store_bump_pointer(
        func_env: &mut FuncEnvironment<'_>,
        builder: &mut FunctionBuilder<'_>,
        heap_data_ptr: ir::Value,
        end_of_object: ir::Value,
    ) {
        let field = func_env
            .alias_regions
            .vm_copying_heap_data()
            .bump_ptr()
            .to_deferred_load(&mut builder.func);
        debug_assert_eq!(field.ty, ir::types::I32);
        debug_assert_eq!(builder.func.dfg.value_type(end_of_object), ir::types::I64);
        builder.ins().istore32(
            field.flags,
            end_of_object,
            heap_data_ptr,
            i32::try_from(field.offset).unwrap(),
        );
    }

    /// Round `size` (an `i32`) up to `ALIGN`, returning the result as an `i64`.
    ///
    /// Uses `i64` arithmetic so that overflow produces a value larger than any
    /// valid heap index, which sends us to the slow allocation path instead of
    /// wrapping around.
    fn aligned_size(builder: &mut FunctionBuilder, size: ir::Value) -> ir::Value {
        let size_64 = builder.ins().uextend(ir::types::I64, size);
        let align_mask = builder.ins().iconst(ir::types::I64, i64::from(ALIGN - 1));
        let inv_align_mask = builder.ins().iconst(ir::types::I64, !i64::from(ALIGN - 1));
        let size_plus_mask = builder.ins().iadd(size_64, align_mask);
        builder.ins().band(size_plus_mask, inv_align_mask)
    }

    /// Emit inline bump allocation, falling back to `gc_alloc_raw` on failure.
    ///
    /// `size` must be an `i32` value >= `size_of(VMCopyingHeader)`.
    /// Offscript: or an `i64` below 2^63 that may exceed `u32::MAX`, which
    /// then traps with `TRAP_ALLOCATION_TOO_LARGE` on the slow path (the fast
    /// path's bump-region check fails for any such size).
    ///
    /// Returns `(gc_ref, raw_ptr_to_object)` where `gc_ref` is the `i32` GC
    /// heap index and `raw_ptr_to_object` is a native pointer into the GC heap.
    fn emit_inline_alloc(
        &mut self,
        func_env: &mut FuncEnvironment<'_>,
        builder: &mut FunctionBuilder,
        kind: VMGcKind,
        ty: ModuleInternedTypeIndex,
        size: ir::Value,
        reserved_bits: u32,
    ) -> WasmResult<(ir::Value, ir::Value)> {
        debug_assert_ne!(kind, VMGcKind::ExternRef);
        debug_assert!(!ty.is_reserved_value());
        let wide_size = builder.func.dfg.value_type(size) == ir::types::I64;
        assert!(wide_size || builder.func.dfg.value_type(size) == ir::types::I32);

        let pointer_type = func_env.pointer_type();
        let current_block = builder.current_block().unwrap();
        let fast_block = builder.create_block();
        let slow_block = builder.create_block();
        let merge_block = builder.create_block();

        builder.ensure_inserted_block();
        builder.insert_block_after(fast_block, current_block);
        builder.insert_block_after(slow_block, fast_block);
        builder.insert_block_after(merge_block, slow_block);

        let prev_last_inst = builder.func.layout.last_inst(current_block);
        let ptr_to_heap_data = Self::load_vmcopying_heap_data_ptr(func_env, builder);
        let (bump_ptr, active_space_end) =
            Self::load_bump_state(func_env, builder, ptr_to_heap_data);
        let prelude_start_inst = match prev_last_inst {
            Some(prev) => builder.func.layout.next_inst(prev),
            None => builder.func.layout.first_inst(current_block),
        };
        // Offscript: a constant size (every struct, and an array of constant
        // length) is aligned here, and its header's object size is stored as
        // a 32-bit immediate rather than through an `i64` constant (which x64
        // materializes in a register first).
        let raw_constant_size = crate::bounds_checks::constant_u32(&builder.func, size);
        let constant_size = raw_constant_size
            .map(|size| u64::from(size).next_multiple_of(u64::from(ALIGN)))
            .and_then(|size| u32::try_from(size).ok());
        let (aligned_size_64, aligned_size_inst) = match constant_size {
            Some(size) => {
                let val = builder.ins().iconst(ir::types::I64, i64::from(size));
                let inst = builder.func.dfg.value_def(val).unwrap_inst();
                (val, Some(inst))
            }
            None if wide_size => {
                let size_plus_mask = builder.ins().iadd_imm_u(size, i64::from(ALIGN - 1));
                let val = builder
                    .ins()
                    .band_imm_u(size_plus_mask, !i64::from(ALIGN - 1));
                (val, None)
            }
            None => (Self::aligned_size(builder, size), None),
        };

        // Compute `end_of_object = bump_ptr + aligned_size` (in i64) and check
        // whether it fits within the active semi-space.
        let bump_ptr_64 = builder.ins().uextend(ir::types::I64, bump_ptr);
        let end_64 = builder.ins().iadd(bump_ptr_64, aligned_size_64);
        let active_space_end_64 = builder.ins().uextend(ir::types::I64, active_space_end);
        let fits = builder.ins().icmp(
            ir::condcodes::IntCC::UnsignedLessThanOrEqual,
            end_64,
            active_space_end_64,
        );
        builder.ins().brif(fits, fast_block, &[], slow_block, &[]);

        // Slow path: when there isn't enough room in the bump region, call the
        // `gc_alloc_raw` libcall, which will collect or grow the GC heap as
        // necessary.
        let (gc_ref_slow, slow_call_inst, obj_ptr_slow, slow_jump_inst) = {
            builder.switch_to_block(slow_block);
            builder.seal_block(slow_block);
            builder.set_cold_block(slow_block);
            let size = if wide_size {
                let high = builder.ins().ushr_imm_u(size, 32);
                func_env.trapnz(builder, high, crate::TRAP_ALLOCATION_TOO_LARGE);
                builder.ins().ireduce(ir::types::I32, size)
            } else {
                size
            };
            let gc_ref = emit_gc_raw_alloc(func_env, builder, kind, ty, size, ALIGN, reserved_bits);
            let call_inst = builder.func.dfg.value_def(gc_ref).unwrap_inst();
            let base = func_env.get_gc_heap_base(builder)?;
            let heap_offset = uextend_i32_to_pointer_type(builder, pointer_type, gc_ref);
            let obj_ptr = builder.ins().iadd(base, heap_offset);
            let jump_inst = builder
                .ins()
                .jump(merge_block, &[gc_ref.into(), obj_ptr.into()]);
            (gc_ref, call_inst, obj_ptr, jump_inst)
        };

        // Fast path: there is capacity for the requested object in the bump
        // region, so finish the allocation inline, update our bump pointer,
        // etc...
        let (obj_ptr_fast, fast_jump_inst) = {
            builder.switch_to_block(fast_block);
            builder.seal_block(fast_block);

            // The old bump_ptr is the start of the new object.
            let gc_ref = bump_ptr;

            // Update the bump pointer.
            Self::store_bump_pointer(func_env, builder, ptr_to_heap_data, end_64);

            // Compute the raw pointer to the new object.
            let base = func_env.get_gc_heap_base(builder)?;
            let heap_offset = uextend_i32_to_pointer_type(builder, pointer_type, gc_ref);
            let obj_ptr = builder.ins().iadd(base, heap_offset);

            // Write `VMGcHeader::kind` with inline trace info bits included.
            let kind_flags = func_env.gc_memflags(&mut builder.func, GcAccess::HeaderKind);
            let kind_val = builder
                .ins()
                .iconst(ir::types::I32, i64::from(kind.as_u32() | reserved_bits));
            builder.ins().store(
                kind_flags,
                kind_val,
                obj_ptr,
                i32::try_from(wasmtime_environ::VM_GC_HEADER_KIND_OFFSET).unwrap(),
            );

            // Write `VMGcHeader::type_index`.
            let ty_flags = func_env.gc_memflags(&mut builder.func, GcAccess::HeaderTypeIndex);
            let shared_ty = func_env.module_interned_to_shared_ty(&mut builder.cursor(), ty);
            builder.ins().store(
                ty_flags,
                shared_ty,
                obj_ptr,
                i32::try_from(wasmtime_environ::VM_GC_HEADER_TYPE_INDEX_OFFSET).unwrap(),
            );

            // Write `VMCopyingHeader::object_size`.
            let size_flags = func_env.gc_memflags(&mut builder.func, GcAccess::CopyingObjectSize);
            let size_offset = i32::try_from(wasmtime_environ::VM_GC_HEADER_SIZE).unwrap();
            match constant_size {
                Some(size) => {
                    let size = builder.ins().iconst(ir::types::I32, i64::from(size));
                    builder.ins().store(size_flags, size, obj_ptr, size_offset);
                }
                None => {
                    builder
                        .ins()
                        .istore32(size_flags, aligned_size_64, obj_ptr, size_offset);
                }
            }

            let jump_inst = builder
                .ins()
                .jump(merge_block, &[gc_ref.into(), obj_ptr.into()]);
            (obj_ptr, jump_inst)
        };

        // Merge block: takes the GC ref and the raw pointer to the GC object as
        // block parameters.
        builder.switch_to_block(merge_block);
        let gc_ref = builder.append_block_param(merge_block, ir::types::I32);
        let ptr_to_object = builder.append_block_param(merge_block, pointer_type);
        builder.seal_block(merge_block);
        builder.declare_value_needs_stack_map(gc_ref);
        // Offscript: stores into the new object before the next safepoint
        // need no card mark (`gc::elide_fresh_card_marks`).
        if func_env.tunables.collector == Some(Collector::Generational) {
            func_env.stacks.array_lengths.record_fresh(gc_ref, merge_block);
        }
        if !wide_size
            && pointer_type == ir::types::I64
            && raw_constant_size.is_some()
            && let (Some(aligned_size), Some(prelude_start_inst), Some(aligned_size_inst)) =
                (constant_size, prelude_start_inst, aligned_size_inst)
        {
            func_env
                .stacks
                .array_lengths
                .record_inline_alloc(super::InlineGcAlloc {
                    entry_block: current_block,
                    prelude_start_inst,
                    aligned_size_inst,
                    fast_block,
                    fast_jump_inst,
                    bump_ptr,
                    obj_ptr_fast,
                    slow_block,
                    slow_call_inst,
                    slow_jump_inst,
                    gc_ref_slow,
                    obj_ptr_slow,
                    merge_block,
                    gc_ref,
                    obj_ptr: ptr_to_object,
                    kind,
                    ty,
                    aligned_size,
                    reserved_bits,
                });
        }

        Ok((gc_ref, ptr_to_object))
    }
}

impl GcCompiler for CopyingCompiler {
    fn layouts(&self) -> &dyn GcTypeLayouts {
        &self.layouts
    }

    fn is_moving_collector(&self) -> bool {
        true
    }

    fn alloc_uninit_array(
        &mut self,
        func_env: &mut FuncEnvironment<'_>,
        builder: &mut FunctionBuilder<'_>,
        array_type_index: TypeIndex,
        len: ir::Value,
    ) -> WasmResult<ir::Value> {
        let (array_ref, _) =
            self.alloc_uninit_array_raw(func_env, builder, array_type_index, len)?;
        Ok(array_ref)
    }

    fn alloc_uninit_array_raw(
        &mut self,
        func_env: &mut FuncEnvironment<'_>,
        builder: &mut FunctionBuilder<'_>,
        array_type_index: TypeIndex,
        len: ir::Value,
    ) -> WasmResult<(ir::Value, Option<ir::Value>)> {
        let interned_type_index =
            func_env.module.types[array_type_index].unwrap_module_type_index();

        let len_offset = gc_compiler(func_env)?.layouts().array_length_field_offset();
        let array_layout = func_env.array_layout(interned_type_index)?.clone();
        let reserved_bits = InlineTraceInfo::array(&array_layout).encode();

        // First, compute the array's total size.
        //
        // Offscript: for a constant length, at compile time. Otherwise as
        // an `i64`, which cannot overflow (`u32::MAX * 16 + base_size`):
        // `emit_inline_alloc` checks that it fits in the bump region (so in
        // 32 bits) on its fast path, and only its slow path traps on a size
        // above `u32::MAX`, instead of two overflow traps on every
        // allocation.
        let constant_size = crate::bounds_checks::constant_u32(&builder.func, len)
            .and_then(|len| array_layout.size_for_len(len));
        let size = match constant_size {
            Some(size) => builder.ins().iconst(ir::types::I32, i64::from(size)),
            None if offscript_wide_array_size() => {
                let len_64 = builder.ins().uextend(ir::types::I64, len);
                let elems_size = builder
                    .ins()
                    .imul_imm_u(len_64, i64::from(array_layout.elem_size));
                builder
                    .ins()
                    .iadd_imm_u(elems_size, i64::from(array_layout.base_size))
            }
            None => emit_array_size(func_env, builder, &array_layout, len),
        };

        // Allocate inline (with fallback to libcall).
        let (array_ref, object_addr) = self.emit_inline_alloc(
            func_env,
            builder,
            VMGcKind::ArrayRef,
            interned_type_index,
            size,
            reserved_bits,
        )?;
        let len_addr = builder.ins().iadd_imm_s(object_addr, i64::from(len_offset));
        let flags = func_env.gc_memflags(&mut builder.func, GcAccess::ArrayLength);
        builder.ins().store(flags, len, len_addr, 0);
        if array_layout.offscript_wrapper {
            let zero=builder.ins().iconst(ir::types::I32,0);
            let flags=func_env.gc_memflags(&mut builder.func,GcAccess::ExnPayload {exn_ty:interned_type_index,field:u32::MAX});
            builder.ins().store(flags,zero,object_addr,16);
        }
        if let Some(const_len) = super::constant_u32_eval(&builder.func, len, 3) {
            func_env
                .stacks
                .array_lengths
                .record_fresh_array_len(array_ref, const_len);
        }

        Ok((array_ref, Some(object_addr)))
    }

    fn alloc_struct(
        &mut self,
        func_env: &mut FuncEnvironment<'_>,
        builder: &mut FunctionBuilder<'_>,
        struct_type_index: TypeIndex,
        field_vals: &[ir::Value],
    ) -> WasmResult<ir::Value> {
        let interned_type_index =
            func_env.module.types[struct_type_index].unwrap_module_type_index();
        let struct_layout = func_env.struct_or_exn_layout(interned_type_index);

        let struct_size = struct_layout.size;
        let reserved_bits = InlineTraceInfo::r#struct(&struct_layout).encode();

        let struct_size_val = builder.ins().iconst(ir::types::I32, i64::from(struct_size));

        let (struct_ref, raw_ptr_to_struct) = self.emit_inline_alloc(
            func_env,
            builder,
            VMGcKind::StructRef,
            interned_type_index,
            struct_size_val,
            reserved_bits,
        )?;

        // Initialize fields.
        initialize_struct_fields(
            func_env,
            builder,
            interned_type_index,
            raw_ptr_to_struct,
            field_vals,
        )?;

        Ok(struct_ref)
    }

    fn alloc_exn(
        &mut self,
        func_env: &mut FuncEnvironment<'_>,
        builder: &mut FunctionBuilder<'_>,
        tag_index: TagIndex,
        field_vals: &[ir::Value],
        instance_id: ir::Value,
        tag: ir::Value,
    ) -> WasmResult<ir::Value> {
        let interned_type_index = func_env.module.tags[tag_index]
            .exception
            .unwrap_module_type_index();
        let exn_layout = func_env.struct_or_exn_layout(interned_type_index);

        let exn_size = exn_layout.size;
        let reserved_bits = InlineTraceInfo::r#struct(&exn_layout).encode();

        let exn_size_val = builder.ins().iconst(ir::types::I32, i64::from(exn_size));

        let (exn_ref, raw_ptr_to_exn) = self.emit_inline_alloc(
            func_env,
            builder,
            VMGcKind::ExnRef,
            interned_type_index,
            exn_size_val,
            reserved_bits,
        )?;

        // Initialize fields.
        initialize_struct_fields(
            func_env,
            builder,
            interned_type_index,
            raw_ptr_to_exn,
            field_vals,
        )?;

        // Initialize tag fields.
        let instance_id_addr = builder
            .ins()
            .iadd_imm_s(raw_ptr_to_exn, i64::from(EXCEPTION_TAG_INSTANCE_OFFSET));
        self.init_field(
            func_env,
            builder,
            WasmStorageType::Val(WasmValType::I32),
            instance_id_addr,
            GcAccess::ExnTagInstance,
            instance_id,
        )?;
        let tag_addr = builder
            .ins()
            .iadd_imm_s(raw_ptr_to_exn, i64::from(EXCEPTION_TAG_DEFINED_OFFSET));
        self.init_field(
            func_env,
            builder,
            WasmStorageType::Val(WasmValType::I32),
            tag_addr,
            GcAccess::ExnTagDefined,
            tag,
        )?;

        Ok(exn_ref)
    }

    fn translate_read_gc_reference(
        &mut self,
        func_env: &mut FuncEnvironment<'_>,
        builder: &mut FunctionBuilder,
        ty: WasmRefType,
        src: ir::Value,
        flags: ir::MemFlagsData,
    ) -> WasmResult<ir::Value> {
        assert!(ty.is_vmgcref_type());

        let (reference_type, _) = func_env.reference_type(ty.heap_type);

        // Special case for references to uninhabited bottom types.
        if let WasmHeapType::None = ty.heap_type {
            let null = builder.ins().iconst(reference_type, 0);
            if flags.trap_code().is_some() {
                let _ = builder.ins().load(reference_type, flags, src, 0);
            }
            if !ty.nullable {
                let zero = builder.ins().iconst(ir::types::I32, 0);
                builder.ins().trapz(zero, TRAP_INTERNAL_ASSERT);
            }
            return Ok(null);
        };

        // Special case for `i31` references: they don't need stack maps.
        if let WasmHeapType::I31 = ty.heap_type {
            return unbarriered_load_gc_ref(builder, ty.heap_type, src, flags);
        }

        // No read barrier needed for the copying collector, but we do need
        // stack maps so the collector can find and relocate roots.
        unbarriered_load_gc_ref(builder, ty.heap_type, src, flags)
    }

    fn translate_write_gc_reference(
        &mut self,
        _func_env: &mut FuncEnvironment<'_>,
        builder: &mut FunctionBuilder,
        ty: WasmRefType,
        dst: ir::Value,
        new_val: ir::Value,
        flags: ir::MemFlagsData,
    ) -> WasmResult<()> {
        // No write barrier needed for the copying collector.
        unbarriered_store_gc_ref(builder, ty.heap_type, dst, new_val, flags)
    }

    fn translate_init_gc_reference(
        &mut self,
        _func_env: &mut FuncEnvironment<'_>,
        builder: &mut FunctionBuilder,
        ty: WasmRefType,
        dst: ir::Value,
        new_val: ir::Value,
        flags: ir::MemFlagsData,
    ) -> WasmResult<()> {
        // No write barrier needed for the copying collector.
        unbarriered_store_gc_ref(builder, ty.heap_type, dst, new_val, flags)
    }

    fn init_field(
        &mut self,
        func_env: &mut FuncEnvironment<'_>,
        builder: &mut FunctionBuilder<'_>,
        ty: WasmStorageType,
        field_addr: ir::Value,
        access: GcAccess,
        val: ir::Value,
    ) -> WasmResult<()> {
        // Data inside GC objects is always little endian.
        let flags = func_env
            .gc_memflags(&mut builder.func, access)
            .with_endianness(ir::Endianness::Little);

        match ty {
            WasmStorageType::Val(WasmValType::Ref(r)) => match r.heap_type.top() {
                WasmHeapTopType::Func => {
                    write_func_ref_at_addr(func_env, builder, r, flags, field_addr, val)?
                }
                WasmHeapTopType::Extern | WasmHeapTopType::Any | WasmHeapTopType::Exn => {
                    // No init barrier needed for the copying collector; just
                    // store the reference directly.
                    unbarriered_store_gc_ref(builder, r.heap_type, field_addr, val, flags)?;
                }
                WasmHeapTopType::Cont => {
                    write_field_at_addr(func_env, builder, ty, field_addr, access, val)?
                }
            },
            WasmStorageType::I8 => {
                assert_eq!(builder.func.dfg.value_type(val), ir::types::I32);
                builder.ins().istore8(flags, val, field_addr, 0);
            }
            WasmStorageType::I16 => {
                assert_eq!(builder.func.dfg.value_type(val), ir::types::I32);
                builder.ins().istore16(flags, val, field_addr, 0);
            }
            WasmStorageType::Val(_) => {
                let size_of_access = wasmtime_environ::byte_size_of_wasm_ty_in_gc_heap(&ty);
                assert_eq!(builder.func.dfg.value_type(val).bytes(), size_of_access);
                builder.ins().store(flags, val, field_addr, 0);
            }
        }

        Ok(())
    }
}
