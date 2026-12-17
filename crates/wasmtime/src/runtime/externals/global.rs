use crate::prelude::*;
use crate::runtime::vm::{self, VMGlobalDefinition, VMGlobalKind, VMOpaqueContext};
use crate::{
    AnyRef, AsContext, AsContextMut, ExnRef, ExternRef, Func, GlobalType, Mutability,
    Ref, Val, ValType,
    store::{AutoAssertNoGc, InstanceId, StoreId, StoreInstanceId, StoreOpaque},
    trampoline::generate_global_export,
};
use core::ptr;
use core::ptr::NonNull;
use wasmtime_environ::DefinedGlobalIndex;

/// A WebAssembly `global` value which can be read and written to.
///
/// A `global` in WebAssembly is sort of like a global variable within an
/// [`Instance`](crate::Instance). The `global.get` and `global.set`
/// instructions will modify and read global values in a wasm module. Globals
/// can either be imported or exported from wasm modules.
///
/// A [`Global`] "belongs" to the store that it was originally created within
/// (either via [`Global::new`] or via instantiating a
/// [`Module`](crate::Module)). Operations on a [`Global`] only work with the
/// store it belongs to, and if another store is passed in by accident then
/// methods will panic.
#[derive(Copy, Clone, Debug)]
#[repr(C)] // here for the C API
pub struct Global {
    /// The store that this global belongs to.
    store: StoreId,
    /// Either `InstanceId` or `ComponentInstanceId` internals depending on
    /// `kind` below.
    instance: u32,
    /// Which method of definition was used when creating this global.
    kind: VMGlobalKind,
}

// Double-check that the C representation in `extern.h` matches our in-Rust
// representation here in terms of size/alignment/etc.
const _: () = {
    #[repr(C)]
    struct C(u64, u32, u32, u32);
    assert!(core::mem::size_of::<C>() == core::mem::size_of::<Global>());
    assert!(core::mem::align_of::<C>() == core::mem::align_of::<Global>());
    assert!(core::mem::offset_of!(Global, store) == 0);
};

impl Global {
    /// Creates a new WebAssembly `global` value with the provide type `ty` and
    /// initial value `val`.
    ///
    /// The `store` argument will be the owner of the [`Global`] returned. Using
    /// the returned [`Global`] other items in the store may access this global.
    /// For example this could be provided as an argument to
    /// [`Instance::new`](crate::Instance::new) or
    /// [`Linker::define`](crate::Linker::define).
    ///
    /// # Errors
    ///
    /// Returns an error if the `ty` provided does not match the type of the
    /// value `val`, or if `val` comes from a different store than `store`.
    ///
    /// Returns an error if the content type of `ty` was not created with the
    /// same [`Engine`](crate::Engine) as `store`.
    ///
    /// This function will return an [`OutOfMemory`][crate::OutOfMemory] error when
    /// memory allocation fails. See the `OutOfMemory` type's documentation for
    /// details on Wasmtime's out-of-memory handling.
    ///
    /// # Examples
    ///
    /// ```
    /// # use wasmtime::*;
    /// # fn main() -> Result<()> {
    /// let engine = Engine::default();
    /// let mut store = Store::new(&engine, ());
    ///
    /// let ty = GlobalType::new(ValType::I32, Mutability::Const);
    /// let i32_const = Global::new(&mut store, ty, 1i32.into())?;
    /// let ty = GlobalType::new(ValType::F64, Mutability::Var);
    /// let f64_mut = Global::new(&mut store, ty, 2.0f64.into())?;
    ///
    /// let module = Module::new(
    ///     &engine,
    ///     "(module
    ///         (global (import \"\" \"i32-const\") i32)
    ///         (global (import \"\" \"f64-mut\") (mut f64))
    ///     )"
    /// )?;
    ///
    /// let mut linker = Linker::new(&engine);
    /// linker.define(&store, "", "i32-const", i32_const)?;
    /// linker.define(&store, "", "f64-mut", f64_mut)?;
    ///
    /// let instance = linker.instantiate(&mut store, &module)?;
    /// // ...
    /// # Ok(())
    /// # }
    /// ```
    pub fn new(mut store: impl AsContextMut, ty: GlobalType, val: Val) -> Result<Global> {
        Global::_new(store.as_context_mut().0, ty, val)
    }

    fn _new(store: &mut StoreOpaque, ty: GlobalType, val: Val) -> Result<Global> {
        val.ensure_matches_ty(store, ty.content()).context(
            "type mismatch: initial value provided does not match the type of this global",
        )?;
        generate_global_export(store, ty, val)
    }

    pub(crate) fn new_host(store: &StoreOpaque, index: DefinedGlobalIndex) -> Global {
        Global {
            store: store.id(),
            instance: 0,
            kind: VMGlobalKind::Host(index),
        }
    }

    pub(crate) fn new_instance(
        store: &StoreOpaque,
        instance: InstanceId,
        index: DefinedGlobalIndex,
    ) -> Global {
        Global {
            store: store.id(),
            instance: instance.as_u32(),
            kind: VMGlobalKind::Instance(index),
        }
    }

    /// Returns the underlying type of this `global`.
    ///
    /// # Panics
    ///
    /// Panics if `store` does not own this global.
    pub fn ty(&self, store: impl AsContext) -> GlobalType {
        self._ty(store.as_context().0)
    }

    pub(crate) fn _ty(&self, store: &StoreOpaque) -> GlobalType {
        GlobalType::from_wasmtime_global(store.engine(), self.wasmtime_ty(store))
    }

    /// Returns the current [`Val`] of this global.
    ///
    /// # Panics
    ///
    /// Panics if `store` does not own this global.
    pub fn get(&self, mut store: impl AsContextMut) -> Val {
        let store = store.as_context_mut().0;
        let ty = self.wasmtime_ty(store).wasm_ty;
        self.read_value(&mut AutoAssertNoGc::for_typed_lanes(store, ty.is_vmgcref_type()), ty)
    }

    pub(crate) fn _get(&self, store: &mut AutoAssertNoGc<'_>) -> Val {
        let ty = self.wasmtime_ty(store).wasm_ty;
        self.read_value(store, ty)
    }

    fn read_value(&self, store: &mut AutoAssertNoGc<'_>, ty: wasmtime_environ::WasmValType) -> Val {
        use wasmtime_environ::{WasmHeapType as H, WasmValType as T};
        unsafe {
            let definition = self.definition(store).as_ref();
            match ty {
                T::I32 => Val::from(*definition.as_i32()),
                T::I64 => Val::from(*definition.as_i64()),
                T::F32 => Val::F32(*definition.as_u32()),
                T::F64 => Val::F64(*definition.as_u64()),
                T::V128 => Val::V128(definition.get_u128().into()),
                T::Ref(ref_ty) => {
                    let reference: Ref = match ref_ty.heap_type {
                        H::Func | H::ConcreteFunc(_) => {
                            Func::_from_raw(store, definition.as_func_ref().cast()).into()
                        }

                        H::NoFunc => Ref::Func(None),

                        H::Extern => Ref::Extern(definition.as_gc_ref().map(|r| {
                            let r = store.clone_gc_ref(r);
                            ExternRef::from_cloned_gc_ref(store, r)
                        })),

                        H::NoCont | H::ConcreteCont(_) | H::Cont => {
                            // TODO(#10248) Required to support stack switching in the embedder API.
                            unimplemented!()
                        }

                        H::NoExtern => Ref::Extern(None),

                        H::Exn | H::ConcreteExn(_) => definition
                            .as_gc_ref()
                            .map(|r| {
                                let r = store.clone_gc_ref(r);
                                ExnRef::from_cloned_gc_ref(store, r)
                            })
                            .into(),

                        H::Any
                        | H::Eq
                        | H::I31
                        | H::Struct
                        | H::ConcreteStruct(_)
                        | H::Array
                        | H::ConcreteArray(_) => definition
                            .as_gc_ref()
                            .map(|r| {
                                let r = store.clone_gc_ref(r);
                                AnyRef::from_cloned_gc_ref(store, r)
                            })
                            .into(),

                        H::NoExn => Ref::Exn(None),

                        H::None => Ref::Any(None),
                    };
                    debug_assert!(
                        ref_ty.nullable || !reference.is_null(),
                        "if the type is non-nullable, we better have a non-null reference"
                    );
                    reference.into()
                }
            }
        }
    }

    /// Attempts to set the current value of this global to [`Val`].
    ///
    /// # Errors
    ///
    /// Returns an error if this global has a different type than `Val`, if
    /// it's not a mutable global, or if `val` comes from a different store than
    /// the one provided.
    ///
    /// This function will return an [`OutOfMemory`][crate::OutOfMemory] error when
    /// memory allocation fails. See the `OutOfMemory` type's documentation for
    /// details on Wasmtime's out-of-memory handling.
    ///
    /// # Panics
    ///
    /// Panics if `store` does not own this global.
    pub fn set(&self, mut store: impl AsContextMut, val: Val) -> Result<()> {
        self._set(store.as_context_mut().0, val)
    }

    pub(crate) fn _set(&self, store: &mut StoreOpaque, val: Val) -> Result<()> {
        let global_ty = self._ty(&store);
        if global_ty.mutability() != Mutability::Var {
            bail!("immutable global cannot be set");
        }
        val.ensure_matches_ty(&store, global_ty.content())
            .context("type mismatch: attempt to set global to value of wrong type")?;

        // SAFETY: mutability and a type-check above makes this safe to perform.
        unsafe { self.set_unchecked(store, &val) }
    }

    /// Sets this global to `val`.
    ///
    /// # Safety
    ///
    /// This function requires that `val` is of the correct type for this
    /// global. Furthermore this requires that the global is mutable or this is
    /// the first time the global is initialized.
    pub(crate) unsafe fn set_unchecked(&self, store: &mut StoreOpaque, val: &Val) -> Result<()> {
        let mut store = AutoAssertNoGc::new(store);
        unsafe {
            let definition = self.definition(&store).as_mut();
            match val {
                Val::I32(i) => *definition.as_i32_mut() = *i,
                Val::I64(i) => *definition.as_i64_mut() = *i,
                Val::F32(f) => *definition.as_u32_mut() = *f,
                Val::F64(f) => *definition.as_u64_mut() = *f,
                Val::V128(i) => definition.set_u128((*i).into()),
                Val::FuncRef(f) => {
                    *definition.as_func_ref_mut() =
                        f.map_or(ptr::null_mut(), |f| f.vm_func_ref(&store).as_ptr().cast());
                }
                Val::ExternRef(e) => {
                    let new = match e {
                        None => None,
                        Some(e) => Some(e.try_gc_ref(&store)?.unchecked_copy()),
                    };
                    let new = new.as_ref();
                    definition.write_gc_ref(&mut store, new)?;
                }
                Val::AnyRef(a) => {
                    let new = match a {
                        None => None,
                        Some(a) => Some(a.try_gc_ref(&store)?.unchecked_copy()),
                    };
                    let new = new.as_ref();
                    definition.write_gc_ref(&mut store, new)?;
                }
                Val::ExnRef(e) => {
                    let new = match e {
                        None => None,
                        Some(e) => Some(e.try_gc_ref(&store)?.unchecked_copy()),
                    };
                    let new = new.as_ref();
                    definition.write_gc_ref(&mut store, new)?;
                }
                Val::ContRef(None) => {
                    // Allow null continuation references for globals - these are just placeholders
                    definition.write_gc_ref(&mut store, None)?;
                }
                Val::ContRef(Some(_)) => {
                    // TODO(#10248): Implement non-null global continuation reference handling
                    return Err(crate::format_err!(
                        "setting non-null continuation references in globals not yet supported"
                    ));
                }
            }
        }
        Ok(())
    }

    /// # Safety
    /// The caller must have exclusive access to the Store for the lifetime
    /// of the roots. A moving collector may update the definition in place.
    #[cfg(feature = "gc")]
    pub(crate) unsafe fn trace_root(&self, store: &StoreOpaque, gc_roots_list: &mut vm::GcRootsList) {
        // Offscript: decide from the module's Wasm type. Building the public
        // `GlobalType` (`_ty`) registers and roots the global's type, which
        // cost every collection that much per global. A global of a bottom
        // type only ever holds null, which `as_gc_ref_mut` skips, so the roots
        // are the same.
        let wasmtime_environ::WasmValType::Ref(ref_ty) = self.wasmtime_ty(store).wasm_ty else {
            return;
        };
        if !ref_ty.is_vmgcref_type_and_not_i31() {
            return;
        }
        if let Some(gc_ref) = unsafe { self.definition(store).as_mut().as_gc_ref_mut() } {
            unsafe {
                gc_roots_list.add_vmgcref_root(gc_ref.into(), "Wasm global");
            }
        }
    }

    #[cfg(feature="gc")]
    pub(crate) fn offscript_is_young_gc_ref(&self, store: &StoreOpaque, young_start: u32) -> bool {
        // SAFETY: registration validated that this definition holds a nullable GC ref.
        unsafe {
            self.definition(store)
                .as_ref()
                .as_gc_ref()
                .is_some_and(|r| !r.is_i31() && r.as_raw_u32() >= young_start)
        }
    }

    #[cfg(feature="gc")]
    pub(crate) fn offscript_clear_cache_array(&self, store:&mut StoreOpaque,
        layout:&wasmtime_environ::GcArrayLayout, minor_young_start: Option<u32>)->Result<bool> {
        // Registration proves nullable GC elements; reading the handle does not
        // create a host root. No guest allocation or collection occurs here.
        // SAFETY: registration validated that this definition holds a GC array.
        let Some(raw)=(unsafe{self.definition(store).as_ref().as_gc_ref().map(|r|r.unchecked_copy())})else{return Ok(false)};
        let mut store=AutoAssertNoGc::new(store);
        let array=raw.as_arrayref(&*store.unwrap_gc_store().gc_heap).ok_or_else(||crate::format_err!("cache global is not an array"))?;
        let length=store.unwrap_gc_store().gc_heap.array_len(array)?;
        // During a minor collection, old-space objects (< young_start) neither
        // move nor die. Only clear slots that hold a young heap reference so
        // warm old-space inline caches survive minor GC without refilling.
        if let Some(young_start) = minor_young_start
            && (raw.is_i31() || raw.as_raw_u32() < young_start)
        {
            let mut cleared = false;
            for index in 0..length {
                let offset = match layout.elem_offset(index) {
                    Some(offset) => offset,
                    None => continue,
                };
                let bits = store
                    .unwrap_gc_store()
                    .gc_heap
                    .gc_object_data(array.as_gc_ref())?
                    .read_u32(offset)?;
                if crate::runtime::vm::VMGcRef::from_raw_u32(bits)
                    .is_some_and(|r| !r.is_i31() && r.as_raw_u32() >= young_start)
                {
                    array.write_elem(&mut store,layout,&crate::StorageType::ValType(ValType::ANYREF),index,Val::AnyRef(None))?;
                    cleared = true;
                }
            }
            return Ok(cleared);
        }
        for index in 0..length {
            array.write_elem(&mut store,layout,&crate::StorageType::ValType(ValType::ANYREF),index,Val::AnyRef(None))?;
        }
        Ok(true)
    }

    #[cfg(feature="gc")]
    pub(crate) fn offscript_bump_cache_epoch(&self,store:&mut StoreOpaque) {
        // SAFETY: cache-array registration validated a mutable i32 global.
        unsafe {
            let word=self.definition(store).as_mut().as_i32_mut();
            *word=word.wrapping_add(1);
            if *word==0 {*word=1;} // zero is the native readers' invalid stamp
        }
    }

    /// Offscript: the address of the `VMFuncRef` a function-reference
    /// global holds, or `None` for a null or non-function global.
    pub(crate) fn offscript_func_ref_address(&self, store: &StoreOpaque) -> Option<usize> {
        match self._ty(store).content() {
            ValType::Ref(ref_ty) if ref_ty.heap_type().top() == crate::HeapTopType::Func => {
                let address = unsafe { self.definition(store).as_ref().as_func_ref() } as usize;
                (address != 0).then_some(address)
            }
            _ => None,
        }
    }

    /// Offscript: the instance that defines this global, if any.
    pub(crate) fn offscript_instance(&self) -> Option<InstanceId> {
        match self.kind {
            VMGlobalKind::Instance(_) => Some(InstanceId::from_u32(self.instance)),
            _ => None,
        }
    }

    pub(crate) fn from_host(store: StoreId, index: DefinedGlobalIndex) -> Global {
        Global {
            store,
            instance: 0,
            kind: VMGlobalKind::Host(index),
        }
    }

    pub(crate) fn from_core(instance: StoreInstanceId, index: DefinedGlobalIndex) -> Global {
        Global {
            store: instance.store_id(),
            instance: instance.instance().as_u32(),
            kind: VMGlobalKind::Instance(index),
        }
    }

    #[cfg(feature = "component-model")]
    pub(crate) fn from_component_flags(
        instance: crate::component::store::StoreComponentInstanceId,
        index: wasmtime_environ::component::RuntimeComponentInstanceIndex,
    ) -> Global {
        Global {
            store: instance.store_id(),
            instance: instance.instance().as_u32(),
            kind: VMGlobalKind::ComponentFlags(index),
        }
    }

    pub(crate) fn wasmtime_ty<'a>(&self, store: &'a StoreOpaque) -> &'a wasmtime_environ::Global {
        self.store.assert_belongs_to(store.id());
        match self.kind {
            VMGlobalKind::Instance(index) => {
                let instance = InstanceId::from_u32(self.instance);
                let module = store.instance(instance).env_module();
                let index = module.global_index(index);
                &module.globals[index]
            }
            VMGlobalKind::Host(index) => unsafe { &store.host_globals()[index].get().as_ref().ty },
            #[cfg(feature = "gc")]
            VMGlobalKind::PrivateI32 => unreachable!("private i32 imports have no Global handle"),
            #[cfg(feature = "component-model")]
            VMGlobalKind::ComponentFlags(_) => {
                const TY: wasmtime_environ::Global = wasmtime_environ::Global {
                    mutability: true,
                    wasm_ty: wasmtime_environ::WasmValType::I32,
                };
                &TY
            }
        }
    }

    pub(crate) fn vmimport(&self, store: &StoreOpaque) -> vm::VMGlobalImport {
        let vmctx = match self.kind {
            VMGlobalKind::Instance(_) => {
                let instance = InstanceId::from_u32(self.instance);
                Some(VMOpaqueContext::from_vmcontext(store.instance(instance).vmctx()).into())
            }
            VMGlobalKind::Host(_) => None,
            #[cfg(feature = "gc")]
            VMGlobalKind::PrivateI32 => unreachable!("private i32 imports have no Global handle"),
            #[cfg(feature = "component-model")]
            VMGlobalKind::ComponentFlags(_) => {
                let instance = crate::component::ComponentInstanceId::from_u32(self.instance);
                Some(
                    VMOpaqueContext::from_vmcomponent(store.component_instance(instance).vmctx())
                        .into(),
                )
            }
        };
        vm::VMGlobalImport {
            from: self.definition(store).into(),
            vmctx,
            kind: self.kind,
        }
    }

    pub(crate) fn comes_from_same_store(&self, store: &StoreOpaque) -> bool {
        store.id() == self.store
    }

    /// Bind a private growth signal to author resources in this Store.
    ///
    /// # Safety
    /// Every resource allocated under this quota must belong to this Store,
    /// whose lifetime must cover every subsequent grow. The global is reserved
    /// for this protocol and cannot be exposed to author modules.
    #[doc(hidden)]
    pub unsafe fn offscript_growth_signal(&self,store:impl AsContext,quota:&crate::OffscriptResourceQuota)->Result<()> {
        let context=store.as_context();
        ensure!(self.comes_from_same_store(context.0),"wrong store for growth signal");
        let ty=self.ty(&context);
        ensure!(matches!(ty.content(),ValType::I32)&&ty.mutability()==crate::Mutability::Var,"growth signal must be mutable i32");
        unsafe {quota.bind_signal(self.definition(context.0).as_ptr());}
        Ok(())
    }

    /// Bind this Store's shared-growth signal. A foreign grow never writes it.
    ///
    /// # Safety
    /// The global is private to this protocol, mutable i32, and its definition
    /// remains live until this Store is destroyed.
    #[doc(hidden)]
    pub unsafe fn offscript_shared_growth_signal(&self,mut store:impl AsContextMut)->Result<()> {
        let context=store.as_context_mut();
        ensure!(self.comes_from_same_store(context.0),"wrong store for shared growth signal");
        let ty=self.ty(&context);
        ensure!(matches!(ty.content(),ValType::I32)&&ty.mutability()==crate::Mutability::Var,"growth signal must be mutable i32");
        let signal=self.definition(context.0).as_ptr();
        context.0.offscript_set_shared_signal(signal);
        Ok(())
    }

    /// Private identity key for Offscript's per-store WebAssembly wrapper cache.
    /// The key identifies the definition, including re-exported imports, and
    /// remains stable when a linear memory grows. Never expose it to JavaScript.
    #[doc(hidden)]
    pub fn offscript_identity(&self, store: impl AsContext) -> usize {
        let context = store.as_context();
        let store = context.0;
        assert!(self.comes_from_same_store(store));
        self.definition(store).as_ptr().addr()
    }

    /// Returns a stable identifier for this global within its store.
    ///
    /// This allows distinguishing globals when introspecting them
    /// e.g. via debug APIs.
    #[cfg(feature = "debug")]
    pub fn debug_index_in_store(&self) -> u64 {
        match self.kind {
            VMGlobalKind::Instance(idx) => u64::from(self.instance) << 32 | u64::from(idx.as_u32()),
            VMGlobalKind::Host(idx) => u64::from(u32::MAX) << 32 | u64::from(idx.as_u32()),
            #[cfg(feature = "gc")]
            VMGlobalKind::PrivateI32 => unreachable!("private i32 imports have no Global handle"),
            #[cfg(feature = "component-model")]
            VMGlobalKind::ComponentFlags(idx) => {
                u64::from(self.instance) << 32 | u64::from(idx.as_u32())
            }
        }
    }

    /// Get a stable hash key for this global.
    ///
    /// Even if the same underlying global definition is added to the
    /// `StoreData` multiple times and becomes multiple `wasmtime::Global`s,
    /// this hash key will be consistent across all of these globals.
    #[cfg(feature = "coredump")]
    pub(crate) fn hash_key(&self, store: &StoreOpaque) -> impl core::hash::Hash + Eq + use<> {
        self.definition(store).as_ptr().addr()
    }

    fn definition(&self, store: &StoreOpaque) -> NonNull<VMGlobalDefinition> {
        self.store.assert_belongs_to(store.id());
        match self.kind {
            VMGlobalKind::Instance(index) => {
                let instance = InstanceId::from_u32(self.instance);
                store.instance(instance).global_ptr(index)
            }
            VMGlobalKind::Host(index) => unsafe {
                NonNull::from(&mut store.host_globals()[index].get().as_mut().global)
            }
            #[cfg(feature = "gc")]
            VMGlobalKind::PrivateI32 => unreachable!("private i32 imports have no Global handle"),
            #[cfg(feature = "component-model")]
            VMGlobalKind::ComponentFlags(index) => {
                let instance = crate::component::ComponentInstanceId::from_u32(self.instance);
                store
                    .component_instance(instance)
                    .instance_flags(index)
                    .as_raw()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Instance, Module, Store};

    #[test]
    fn hash_key_is_stable_across_duplicate_store_data_entries() -> Result<()> {
        let mut store = Store::<()>::default();
        let module = Module::new(
            store.engine(),
            r#"
                (module
                    (global (export "g") (mut i32) (i32.const 0))
                )
            "#,
        )?;
        let instance = Instance::new(&mut store, &module, &[])?;

        // Each time we `get_global`, we call `Global::from_wasmtime` which adds
        // a new entry to `StoreData`, so `g1` and `g2` will have different
        // indices into `StoreData`.
        let g1 = instance.get_global(&mut store, "g").unwrap();
        let g2 = instance.get_global(&mut store, "g").unwrap();

        // That said, they really point to the same global.
        assert_eq!(g1.get(&mut store).unwrap_i32(), 0);
        assert_eq!(g2.get(&mut store).unwrap_i32(), 0);
        g1.set(&mut store, Val::I32(42))?;
        assert_eq!(g1.get(&mut store).unwrap_i32(), 42);
        assert_eq!(g2.get(&mut store).unwrap_i32(), 42);

        // And therefore their hash keys are the same.
        assert!(g1.hash_key(&store.as_context().0) == g2.hash_key(&store.as_context().0));

        // But the hash keys are different from different globals.
        let instance2 = Instance::new(&mut store, &module, &[])?;
        let g3 = instance2.get_global(&mut store, "g").unwrap();
        assert!(g1.hash_key(&store.as_context().0) != g3.hash_key(&store.as_context().0));

        Ok(())
    }
}
