//! Copy the two typed realm banks while the guest is suspended. The public
//! signature, global types and object layout are validated once per Module.
//! The hook slot and callable are bound independently in every instance.
//! All addresses into the VMContext and moving heap are borrowed at the call.
use crate::prelude::*;
use crate::{
    Global, HeapType, Instance, Result, StoreContextMut, Val, ValRaw, ValType,
};
use core::fmt::Write as _;
use wasmtime_environ::{EntityIndex, GcLayout, WasmStorageType, WasmValType};

pub(crate) struct Plan {
    global: usize,
    saved: usize,
    count: usize,
    size: u32,
    first: usize,
    nonnull: Box<[usize]>,
}

pub(super) fn install<T: 'static>(
    mut store: StoreContextMut<'_, T>,
    instance: Instance,
) -> Result<()> {
    if store.engine().get_consume_fuel()
        || store.engine().get_guest_debug()
        || store.0.has_call_hooks()
        || !matches!(
            store.engine().get_collector(),
            Some(
                crate::Collector::Copying
                    | crate::Collector::MarkCompact
                    | crate::Collector::Generational
            )
        )
    {
        return Ok(());
    }
    let Some(slot) = instance.get_global(&mut store, "page_bank_transfer") else {
        return Ok(());
    };
    // The mutable hook value belongs to this instance. Only the immutable
    // signature, defined-global VMContext offsets and GC layout are shared.
    if !matches!(slot.get(&mut store), Val::FuncRef(None)) {
        return Ok(());
    }
    let owner = instance.module(&store).clone();
    let Some(layout) = owner.realm_bank_layout().get_or_init(|| {
        Plan::resolve(&mut store, instance, slot).map(alloc::sync::Arc::new)
    }).clone() else {
        return Ok(());
    };
    let module = store.0[instance.id].env_module().clone();
    // SAFETY: resolve requires exactly two non-null, final, concrete bank
    // references and one i32 result. An activation cannot move the heap
    // between reading those arguments and returning the initialized i32.
    let func = unsafe {
        let host = crate::func::HostFunc::scalar_import::<T, _, _>(
            store.engine(),
            layout.1.clone(),
            move |caller, args| {
                // With hooks the protected trampoline calls us with None. A hook
                // could have moved the heap; leave both reference slots unread.
                let copied = caller.is_some_and(|caller| {
                    crate::vm::Instance::borrow_leaf_store(caller, |store, id| {
                        id == instance.id.instance()
                            && alloc::sync::Arc::ptr_eq(store[instance.id].env_module(), &module)
                            && !super::deadline_due(store)
                            && layout.0.transfer(
                                store,
                                caller.as_ptr().cast(),
                                (*args).get_anyref(),
                                (*args.add(1)).get_anyref(),
                            )
                    })
                });
                args.write(ValRaw::i32(i32::from(copied)));
                true
            },
            |_, _| unreachable!("the bank leaf always initializes its i32 result"),
        )?;
        host.into_func(store.0)?
    };
    slot.set(store, Val::FuncRef(Some(func)))
}

impl Plan {
    fn resolve<T>(
        store: &mut StoreContextMut<'_, T>,
        instance: Instance,
        slot: Global,
    ) -> Option<(Self, crate::FuncType)> {
        let ty = slot.ty(&*store);
        let HeapType::ConcreteFunc(sig) = ty.content().as_ref()?.heap_type() else {
            return None;
        };
        if !ty.mutability().is_var()
            || sig.params().len() != 2
            || sig.results().len() != 1
            || !sig.result(0)?.is_i32()
        {
            return None;
        }
        let param = sig.param(0)?;
        let reference = param.as_ref()?;
        let HeapType::ConcreteStruct(bank) = reference.heap_type() else {
            return None;
        };
        if !bank.finality().is_final()
            || reference.is_nullable()
            || !ValType::eq(&param, &sig.param(1)?)
        {
            return None;
        }
        let GcLayout::Struct(layout) = store.engine().signatures().layout(bank.type_index())?
        else {
            return None;
        };
        let fields = &bank.as_wasm_struct_type().fields;
        if layout.offscript_wrapper
            || layout.is_exception
            || fields.len() != layout.fields.len()
        {
            return None;
        }
        let module = store.0[instance.id].env_module().clone();
        let first = layout.fields.iter().map(|f| f.offset as usize).min()?;
        let mut lanes = Vec::new();
        let mut padding = 0;
        let mut nonnull = Vec::new();
        let mut name = String::new();
        for (index, field) in fields.iter().enumerate() {
            let at = layout.fields[index].offset as usize;
            if padding > 0 {
                if !field.mutable
                    || !matches!(field.element_type, WasmStorageType::Val(WasmValType::I32))
                {
                    return None;
                }
                let end = first + lanes.len() * 16;
                if at != end - padding * 4 {
                    return None;
                }
                padding -= 1;
                continue;
            }
            let i = lanes.len();
            name.clear();
            write!(name, "bank/{i}w").ok()?;
            let lookup = |name: &str| module.exports.get(&module.strings.get_atom(name)?);
            let (global_index, save) = match lookup(&name) {
                Some(index) => (index, true),
                None => {
                    name.pop();
                    name.push('r');
                    (lookup(&name)?, false)
                }
            };
            let EntityIndex::Global(global_index) = *global_index else {
                return None;
            };
            let index = module.defined_global_index(global_index)?;
            let global = &module.globals[global_index];
            if !field.mutable || !global.mutability {
                return None;
            }
            // Both descriptors use this Engine's canonical heap type indices.
            // Compare the declarations directly, without materializing a rooted
            // GlobalType and FieldType for each four-byte lane.
            let WasmStorageType::Val(field) = field.element_type else {
                return None;
            };
            let (width, check) = match (global.wasm_ty, field) {
                (WasmValType::I32, WasmValType::I32) => (4, false),
                (WasmValType::I64, WasmValType::I64) => (8, false),
                (WasmValType::Ref(g), WasmValType::Ref(f))
                    if f.heap_type.is_vmgcref_type()
                        && g.heap_type == f.heap_type
                        && (f.nullable || !g.nullable) =>
                {
                    (4, !g.nullable && f.nullable)
                }
                _ => return None,
            };
            let offset = store.0[instance.id].global_ptr(index).addr().get()
                - store.0[instance.id].vmctx().addr().get();
            if width != (if i == 0 { 8 } else { 4 }) {
                return None;
            }
            if check {
                nonnull.push(at - first);
            }
            lanes.push((offset, save));
            padding = (16 - width) / 4;
        }
        let saved = lanes.iter().take_while(|(_, save)| *save).count();
        let count = lanes.len();
        let global = lanes.first()?.0;
        if padding != 0
            || saved == 0
            || first + count * 16 > layout.size as usize
            || lanes[saved..].iter().any(|(_, save)| *save)
            || lanes
                .iter()
                .enumerate()
                .any(|(i, (offset, _))| *offset != global + i * 16)
        {
            return None;
        }
        Some((
            Self {
                global,
                saved,
                count,
                size: layout.size,
                first,
                nonnull: nonnull.into_boxed_slice(),
            },
            sig.clone(),
        ))
    }

    #[inline(always)]
    fn transfer(
        &self,
        store: &mut crate::store::StoreOpaque,
        globals: *mut u8,
        source: u32,
        target: u32,
    ) -> bool {
        let Some(end) = source.checked_add(self.size) else {
            return false;
        };
        let Some(other_end) = target.checked_add(self.size) else {
            return false;
        };
        // Bounds are checked before changing any global or field.
        // The same live base/length pair that generated Wasm uses. Never
        // retain either between transfers: collection can replace the heap.
        let memory = unsafe { &*store.vm_store_context().gc_heap.get() };
        let heap = memory.base.as_ptr();
        let len = memory.current_length();
        if source == target
            || end as usize > len
            || other_end as usize > len
            || !store.unwrap_gc_store_mut().gc_heap.prepare_host_root_range(
                source + self.first as u32,
                source + (self.first + self.saved * 16) as u32,
            )
        {
            return false;
        }
        // SAFETY: exact typed bank operands, validated
        // non-overlapping fields and globals, live Store borrow, no safepoint.
        unsafe {
            self.copy(
                globals.add(self.global),
                heap.add(source as usize).cast(),
                heap.add(target as usize).cast(),
            )
        }
    }

    unsafe fn copy(&self, globals: *mut u8, from: *mut i32, to: *const i32) -> bool {
        // The portable load traps on null into a non-null global. Validate
        // every such field before modifying either bank and fall back on null.
        unsafe {
            let from = from.byte_add(self.first);
            let to = to.byte_add(self.first);
            if self.nonnull.iter().any(|&at| to.byte_add(at).read() == 0) {
                return false;
            }
            // Instance initialization zeroes all 16 bytes of every defined
            // global. The Wasm scalar store and Global::set_unchecked write
            // only their value lanes. Other instances can only alias these
            // exact typed cells. Unused lanes therefore carry only initialized
            // padding (or padding words from an earlier checked bank transfer).
            // Copy the 16-byte cells as bytes, preserving each actual GC root.
            unsafe fn move_cells(src: *const u8, dst: *mut u8, cells: usize) {
                unsafe {
                    core::arch::asm!(
                        "rep movsb",
                        inout("rsi") src => _, inout("rdi") dst => _,
                        inout("rcx") cells * 16 => _,
                        options(nostack, preserves_flags)
                    );
                }
            }
            move_cells(globals, from.cast(), self.saved);
            move_cells(to.cast(), globals, self.count);
        }
        true
    }
}
