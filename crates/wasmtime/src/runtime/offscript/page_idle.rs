use crate::{AsContextMut, Instance};

/// A read-only checkpoint predicate for a Offscript Browser instance. It
/// caches layout indices, never addresses into a Store or its moving GC heap.
pub struct PageIdle {
    instance: Instance,
    words: [usize; 8],
    serial: usize,
    serial_is_f64: bool,
    mask: usize,
    thenables: usize,
    elements: usize,
}

impl PageIdle {
    /// Resolve the compiler's checkpoint operands. Unsupported layouts use Wasm.
    pub fn new(mut store: impl AsContextMut, instance: Instance) -> Option<Self> {
        use wasmtime_environ::{EntityIndex, GcLayout, WasmValType as T};
        let mut store = store.as_context_mut();
        let config = store.engine();
        if config.get_consume_fuel()
            || config.get_guest_debug()
            || !matches!(
                store.engine().get_collector(),
                Some(
                    crate::Collector::Copying
                        | crate::Collector::MarkCompact
                        | crate::Collector::Generational
                )
            )
        {
            return None;
        }
        let module = store.0[instance.id].env_module().clone();
        let global = |name: &str| {
            let EntityIndex::Global(i) = *module.exports.get(&module.strings.get_atom(name)?)?
            else {
                return None;
            };
            Some((module.defined_global_index(i)?, module.globals[i].wasm_ty))
        };
        let offset = |idx| {
            store.0[instance.id].global_ptr(idx).addr().get()
                - store.0[instance.id].vmctx().addr().get()
        };
        let mut words = [0; 8];
        for (word, name) in words.iter_mut().zip([
            "global/fs_jobs_count",
            "global/fs_jobs_head",
            "global/fs_finalization_poll",
            "global/fs_atomics_waiters",
            "global/fs_weak_kept",
            "page_idle_abort",
            "page_idle_task",
            "page_idle_rejections",
        ]) {
            // The Browser compiler exports an i32 zero for an omitted Web feature.
            let (idx, ty) = global(name)?;
            if ty != T::I32 && !ty.is_vmgcref_type() {
                return None;
            }
            *word = offset(idx);
        }
        let (mask, T::I32) = global("global/fs_jobs_mask")? else {
            return None;
        };
        let (serial, serial_is_f64) = match global("page_idle_fetch")? {
            (idx, T::F64) => (offset(idx), true),
            (idx, T::I32) => (offset(idx), false),
            _ => return None,
        };
        let (thenables, _) = global("global/thenables")?;
        let mask = offset(mask);
        let thenables = offset(thenables);
        let ty = instance
            .get_global(&mut store, "global/thenables")?
            .ty(&store);
        let crate::HeapType::ConcreteArray(arr) = ty.content().as_ref()?.heap_type() else {
            return None;
        };
        let GcLayout::Array(layout) = store.engine().signatures().layout(arr.type_index())? else {
            return None;
        };
        if !arr.finality().is_final()
            || !layout.elems_are_gc_refs
            || layout.elem_size != 4
            || layout.offscript_wrapper
        {
            return None;
        }
        Some(Self {
            instance,
            words,
            mask,
            serial,
            serial_is_f64,
            thenables,
            elements: layout.base_size as usize,
        })
    }

    /// Read the live values under the Store borrow. No root or heap pointer
    /// survives the check. Any hook, nested entry or outstanding work uses Wasm.
    #[inline]
    pub fn is_idle(&self, mut store: impl AsContextMut) -> bool {
        let store = store.as_context_mut();
        if store.0.has_call_hooks() || store.0.validate_sync_call().is_err() {
            return false;
        }
        let instance = &store.0[self.instance.id];
        // SAFETY: exclusive Store access, checked instance ownership, and the
        // VMGlobalDefinition array indices and widths validated at resolution.
        let empty = unsafe {
            if !matches!(
                &*store.0.vm_store_context().stack_chain.get(),
                crate::vm::VMStackChain::Absent
            ) {
                return false;
            }
            let base = instance.vmctx().as_ptr().cast::<u8>();
            let slot = |offset| &*base.add(offset).cast::<crate::vm::VMGlobalDefinition>();
            let word = |offset| base.add(offset).cast::<u32>().read();
            let [a, b, c, d, e, f, g, h] = self.words;
            if word(a) != 0 {
                return false;
            }
            let pending = word(b) | word(c) | word(d) | word(e) | word(f) | word(g) | word(h);
            if pending != 0 || *slot(self.mask).as_i32() >= 256 {
                return false;
            }
            let fetch = slot(self.serial);
            if if self.serial_is_f64 {
                *fetch.as_u64() != 0
            } else {
                *fetch.as_i32() != 0
            } {
                return false;
            }
            let Some(a) = slot(self.thenables).as_gc_ref() else {
                return false;
            };
            let gc = store.0.unwrap_gc_store();
            if gc.weak_refs.as_ref().is_some_and(|refs| !refs.checkpoint) {
                return false;
            }
            // The static type is a final concrete array with checked
            // header and four-byte GC elements. Check the actual length of
            // the small legacy queue before reading its five elements.
            let heap = gc.gc_heap.heap_slice();
            let at = a.as_raw_u32() as usize;
            let Some(object) = heap.get(at..) else {
                return false;
            };
            let len = wasmtime_environ::copying::ARRAY_LENGTH_OFFSET as usize;
            let Some(length) = object.get(len..len + 4) else {
                return false;
            };
            length == 5u32.to_le_bytes()
                && object
                    .get(self.elements..self.elements + 20)
                    .is_some_and(|v| v == [0u8; 20])
        };
        // Commit to skipping the crossing only after checking all producers.
        // A tick during the scan therefore takes the original Wasm entry.
        empty && !super::deadline_due(store.0)
    }
}
