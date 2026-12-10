//! Store-owned guest stacks. No suspended Rust future or Store borrow.
use crate::prelude::*;
use crate::{ArrayRef, ArrayRefPre, AsContext, AsContextMut, Func, Instance, Module, Rooted, Val};
use crate::store::AutoAssertNoGc;
use crate::vm::SendSyncPtr;
use crate::store::{StoreId, StoreOpaque};
use crate::vm::{Backtrace, VMContRef, VMStackChain, VMStackState};
use alloc::sync::{Arc, Weak};
use core::ops::ControlFlow;

const MAX_ACTIVATIONS: usize = 32;
const MAX_STACK_BYTES: usize = 64 << 20;
const MAX_AUTHOR_MODULES: usize = 8;
const MAX_BOUNDARY_FRAMES: usize = 512;

/// A configured owned-stack limit prevented an allocation.
#[doc(hidden)]
#[derive(Debug)]
pub struct OwnedContinuationLimit(&'static str);

impl core::fmt::Display for OwnedContinuationLimit {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.0)
    }
}
impl core::error::Error for OwnedContinuationLimit {}

struct Lease {
    store: StoreId,
    adapter: Module,
    instance: Instance,
    entry: u32,
    authors: Vec<Module>,
    js_author_modules: bool,
}

/// An owned lease on one guest continuation, bound to its creating Store.
///
/// This is a lower-level service, not JSPI. The trusted caller supplies a
/// private adapter and its entry function index, and up to eight author
/// modules that may appear above that entry. The adapter must call
/// `check_current_suspend_boundary` and return from that host call before
/// executing `suspend`. Do not expose its continuation values to guest code.
///
/// Dropping a lease abandons its stack. Cleanup occurs before the next GC or
/// owned-stack operation, or when the Store is destroyed. No Store is borrowed
/// while the lease is held. Explicit `cancel` releases the mapping immediately.
/// Ordinary synchronous calls remain synchronous and allocate no guest stack.
#[must_use]
pub struct OwnedContinuation { lease: Arc<Lease> }

/// Logical reservation counts, distinct from resident anonymous memory.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct OwnedContinuationUsage {
    /// Live leases, including leases with no allocated stack.
    pub active_handles: usize,
    /// Currently mapped guest stacks.
    pub allocated_stacks: usize,
    /// Usable reserved bytes, excluding one guard page per stack.
    pub reserved_stack_bytes: usize,
    /// Stable affine-reference descriptors, bounded by 32 and reused.
    pub descriptor_slots: usize,
}

pub(crate) struct OwnedContinuations {
    leases: Vec<Weak<Lease>>,
    records: Vec<Record>,
    armed: Option<Weak<Lease>>,
}

struct Record {
    owner: Weak<Lease>,
    // When parked, the corresponding native slots contain zero. Only the
    // guest reaction owns the relocated values.
    parked: Option<Box<[SendSyncPtr<u32>]>>,
}

impl OwnedContinuation {
    /// Enable bounded owned stacks on a Store, lazily. Requires an explicitly
    /// privately compiled adapter (CodeBuilder::offscript_owned_continuations).
    /// This API does not change Engine settings and cannot enable JSPI itself.
    pub fn new(store: impl AsContextMut, adapter: Instance, entry: u32, authors: &[Module]) -> Result<Self> {
        Self::new_with_policy(store, adapter, entry, authors, false)
    }

    /// Admit the WebAssembly JS API's bounded author code and private bridges.
    /// Both must come from trusted compilation paths, never from runtime JS units.
    #[doc(hidden)]
    pub fn offscript_js(
        store: impl AsContextMut,
        adapter: Instance,
        entry: u32,
    ) -> Result<Self> {
        Self::new_with_policy(store, adapter, entry, &[], true)
    }

    fn new_with_policy(
        mut store: impl AsContextMut,
        adapter: Instance,
        entry: u32,
        authors: &[Module],
        js_author_modules: bool,
    ) -> Result<Self> {
        let store = store.as_context_mut();
        ensure!(cfg!(all(unix, target_arch = "x86_64")) && !cfg!(asan), "owned continuations require non-ASan x86-64 Unix");
        ensure!(authors.len() <= MAX_AUTHOR_MODULES, "too many author modules");
        ensure!(!store.engine().features().stack_switching(), "ordinary Engine stack switching must remain disabled");
        ensure!(adapter.id.store_id() == store.0.id(), "foreign Store adapter");
        let module = adapter._module(store.0).clone();
        ensure!(module.is_private_continuation_adapter(), "owned continuation requires a private adapter");
        let metadata = module.env_module();
        ensure!((entry as usize) >= metadata.num_imported_funcs && (entry as usize) < metadata.functions.len(),
            "owned continuation entry must be a defined function");
        ensure!(authors.iter().all(|m| crate::Engine::same(store.engine(), m.engine())), "foreign Engine module");
        ensure!(authors.iter().all(|m| m.types().offscript_author_gc && !m.is_private_continuation_adapter()),
            "only isolated author modules may be admitted");
        store.0.trim_owned_continuations();
        if store.0.owned_continuations.is_none() {
            ensure!(store.0.continuations.is_empty(), "cannot adopt unmanaged continuations");
            store.0.owned_continuations = Some(Box::new(OwnedContinuations {
                leases: Vec::new(), records: Vec::new(), armed: None,
            }));
        }
        let id = store.0.id();
        let state = store.0.owned_continuations.as_mut().unwrap();
        ensure!(!state.leases.iter().filter_map(Weak::upgrade).any(|l| l.instance == adapter), "adapter already leased");
        let empty = state.leases.iter().position(|lease| lease.strong_count() == 0);
        ensure!(empty.is_some() || state.leases.len() < MAX_ACTIVATIONS, "owned continuation limit exceeded");
        let lease = Arc::new(Lease { store: id, adapter: module, instance: adapter, entry, authors: authors.to_vec(), js_author_modules });
        let weak = Arc::downgrade(&lease);
        if let Some(at) = empty { state.leases[at] = weak; } else { state.leases.push(weak); }
        Ok(Self { lease })
    }

    /// Invoke a private start/resume/reject adapter. The call returns normally
    /// when the guest continuation yields. The vendor launch frame retains only
    /// raw pointers/scalars, with no borrowed Store or Rust rooting scope.
    /// At most one `cont.new` is admitted for this lease at a time.
    pub fn call<T: 'static>(&self, mut store: impl AsContextMut<Data = T>, func: &Func, params: &[Val], results: &mut [Val]) -> Result<()> {
        let mut store = store.as_context_mut();
        ensure!(store.0.id() == self.lease.store, "foreign Store continuation");
        ensure!(func.comes_from_same_store(store.0), "foreign Store adapter function");
        ensure!(func.offscript_defining_instance(&mut store) == Some(self.lease.instance), "foreign continuation adapter");
        store.0.trim_owned_continuations();
        let state = store.0.owned_continuations.as_mut().unwrap();
        let owner = Arc::downgrade(&self.lease);
        ensure!(!state.records.iter().any(|r| Weak::ptr_eq(&r.owner, &owner)
            && r.parked.is_some()), "restore parked continuation roots before resuming");
        // A resumed author frame may call out and start another activation.
        // Admission is lexical to this host call, not a global non-reentrancy
        // lock. Restore the outer token even when the inner call traps/panics.
        let previous = state.armed.replace(Arc::downgrade(&self.lease));
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| func.call(&mut store, params, results)));
        store.0.owned_continuations.as_mut().unwrap().armed = previous;
        match result {
            Ok(result) => {
                if result.is_err() { self.cancel(&mut store)?; }
                store.0.trim_owned_continuations();
                result
            }
            Err(panic) => {
                // The VM has unwound guest frames before returning a host
                // panic. Release this activation before propagating it.
                let _ = self.cancel(&mut store);
                std::panic::resume_unwind(panic)
            }
        }
    }

    /// Release a non-running activation. No guest cleanup code is executed.
    /// Reusing stale continuation values subsequently traps by revision check.
    pub fn cancel(&self, mut store: impl AsContextMut) -> Result<()> {
        let store = store.as_context_mut();
        ensure!(store.0.id() == self.lease.store, "foreign Store continuation");
        let weak = Arc::downgrade(&self.lease);
        let slots = store.0.owned_continuations.as_ref().unwrap().records.len();
        for i in 0..slots {
            if Weak::ptr_eq(&store.0.owned_continuations.as_ref().unwrap().records[i].owner, &weak) {
                ensure!(!matches!(store.0.continuations[i].common_stack_information.state,
                    VMStackState::Running | VMStackState::Parent), "cannot cancel a running continuation");
            }
        }
        for i in 0..slots {
            if Weak::ptr_eq(&store.0.owned_continuations.as_ref().unwrap().records[i].owner, &weak) {
                store.0.retire_owned_continuation(i);
            }
        }
        Ok(())
    }

    /// Gate a private suspension import. This host call must return before the
    /// adapter executes `suspend`. Rejects arbitrary host re-entry and frames
    /// outside the admitted author modules, including the JS runtime.
    pub fn check_current_suspend_boundary(mut store: impl AsContextMut) -> Result<()> {
        let store = store.as_context_mut();
        let opaque = &*store.0;
        let context = opaque.vm_store_context();
        let chain = unsafe { &*context.stack_chain.get() };
        let VMStackChain::Continuation(ptr) = chain else { bail!("no owned continuation is running"); };
        let at = opaque.continuations.iter().position(|c| core::ptr::eq(&**c, ptr.as_ptr()))
            .context("unknown continuation")?;
        let lease = opaque.owned_continuations.as_ref().and_then(|s| s.records.get(at))
            .and_then(|record| record.owner.upgrade()).context("continuation has no live owner")?;
        let range = opaque.continuations[at].stack.range().context("missing stack mapping")?;
        // The continuation's array-call trampoline itself sets entry_fp on
        // the guest stack. A *Rust* re-entry is distinguished by its TLS call
        // state living in that stack, not by the guest entry frame pointer.
        let reentered = crate::vm::tls::with(|state| state.is_some_and(|state|
            range.contains(&(state as *const _ as usize))));
        ensure!(!reentered, "cannot suspend across a host re-entry");
        let mut found_entry = false;
        let mut valid = true;
        let mut count = 0;
        Backtrace::trace(opaque, |frame| {
            count += 1;
            if count > MAX_BOUNDARY_FRAMES { valid = false; return ControlFlow::Break(()); }
            let Some((module, function)) = opaque.modules().lookup_module_function(frame.pc().saturating_sub(1)) else {
                valid = false; return ControlFlow::Break(());
            };
            if Module::same(module, &lease.adapter) {
                if function == lease.entry {
                    found_entry = true; return ControlFlow::Break(());
                }
            } else if !(lease.authors.iter().any(|m| Module::same(m, module))
                || lease.js_author_modules && (module.types().offscript_author_gc
                    || module.is_private_continuation_adapter()))
            {
                valid = false; return ControlFlow::Break(());
            }
            ControlFlow::Continue(())
        });
        ensure!(valid && found_entry, "cannot suspend across an unadmitted Wasm frame");
        Ok(())
    }

    /// Move the GC edges of a suspended Wasm stack to a private GC array.
    ///
    /// # Safety
    ///
    /// The array must stay internal. It contains raw GC edges from different
    /// reference hierarchies and must not be accessed as a guest Wasm array.
    /// Restore it only to this lease and only for this suspension.
    #[doc(hidden)]
    pub unsafe fn park_roots(
        &self,
        mut context: impl AsContextMut,
        array: &ArrayRefPre,
    ) -> Result<Rooted<ArrayRef>> {
        let mut context = context.as_context_mut();
        let at = self.suspended_record(context.0)?;
        ensure!(context.0.owned_continuations.as_ref().unwrap().records[at].parked.is_none(),
            "continuation roots already parked");
        ensure!(matches!(context.engine().get_collector(), Some(
            crate::Collector::Copying | crate::Collector::MarkCompact | crate::Collector::Generational)),
            "parking roots requires a tracing collector");
        let slots = context.0.suspended_continuation_gc_slots(at)?;
        let roots = ArrayRef::new(&mut context, array, &Val::AnyRef(None), slots.len() as u32)?;
        // Until the copy is complete, the stack remains the source of truth.
        // The array allocation above may have moved the values in these slots.
        let mut store = AutoAssertNoGc::new(context.0);
        roots.write_continuation_roots(&mut store, &slots)?;
        for slot in &slots {
            unsafe { slot.as_ptr().write(0); }
        }
        store.owned_continuations.as_mut().unwrap().records[at].parked = Some(slots);
        Ok(roots)
    }

    /// Inverse of `park_roots`, before entering the resume adapter.
    ///
    /// # Safety
    ///
    /// Pass exactly the private array from the matching call to `park_roots`.
    #[doc(hidden)]
    pub unsafe fn restore_roots(
        &self,
        mut context: impl AsContextMut,
        roots: Rooted<ArrayRef>,
    ) -> Result<()> {
        let context = context.as_context_mut();
        let at = self.suspended_record(context.0)?;
        let slots = context.0.owned_continuations.as_mut().unwrap().records[at].parked.take()
            .context("continuation roots were not parked")?;
        let mut store = AutoAssertNoGc::new(context.0);
        let result = roots.read_continuation_roots(&mut store, &slots);
        if result.is_err() {
            store.owned_continuations.as_mut().unwrap().records[at].parked = Some(slots);
        }
        result
    }

    fn suspended_record(&self, store: &StoreOpaque) -> Result<usize> {
        ensure!(store.id() == self.lease.store, "foreign Store continuation");
        let owner = Arc::downgrade(&self.lease);
        store.owned_continuations.as_ref().unwrap().records.iter().enumerate()
            .find(|(at, r)| Weak::ptr_eq(&r.owner, &owner)
                && store.continuations[*at].common_stack_information.state == VMStackState::Suspended)
            .map(|(at, _)| at).context("continuation is not suspended")
    }

    /// Report physical Store-owned reservations without causing cleanup.
    /// Abandoned mappings remain visible until the next GC or owned operation.
    pub fn usage(store: impl AsContext) -> OwnedContinuationUsage {
        let store = store.as_context();
        let Some(state) = &store.0.owned_continuations else { return OwnedContinuationUsage::default() };
        let allocated_stacks = store.0.continuations.iter().filter(|c| !c.stack.is_unallocated()).count();
        OwnedContinuationUsage {
            active_handles: state.leases.iter().filter(|w| w.strong_count() != 0).count(),
            allocated_stacks,
            reserved_stack_bytes: allocated_stacks * store.engine().config().async_stack_size,
            descriptor_slots: store.0.continuations.len(),
        }
    }
}

impl StoreOpaque {
    pub(crate) fn retire_owned_continuation(&mut self, at: usize) {
        let c = &mut self.continuations[at];
        if c.stack.is_unallocated() { return; }
        assert!(!matches!(c.common_stack_information.state, VMStackState::Running | VMStackState::Parent));
        let revision = c.revision.checked_add(1).expect("continuation revision exhausted");
        self.owned_continuations.as_mut().unwrap().records[at].parked = None;
        let stack = c.detach_stack();
        **c = VMContRef::empty();
        c.revision = revision;
        c.common_stack_information.state = VMStackState::Trapped;
        drop(stack);
    }

    pub(crate) fn trim_owned_continuations(&mut self) {
        let Some(state) = &self.owned_continuations else { return };
        // No allocation during GC. There are at most 32 records.
        for at in 0..state.records.len() {
            let abandoned = self.owned_continuations.as_ref().unwrap().records[at].owner.strong_count() == 0;
            let c = &self.continuations[at];
            if abandoned || matches!(c.common_stack_information.state, VMStackState::Returned | VMStackState::Trapped) {
                self.retire_owned_continuation(at);
            }
        }
    }

    pub(crate) fn owned_continuation_keeps_code(&self, range: &core::ops::Range<usize>) -> bool {
        let Some(state) = &self.owned_continuations else {return false};
        state.leases.iter().filter_map(Weak::upgrade).any(|lease| {
            core::iter::once(&lease.adapter).chain(lease.authors.iter()).any(|module| {
                let text = module.text();
                let start = text.as_ptr() as usize;
                start < range.end && range.start < start + text.len()
            })
        })
    }

    pub(crate) fn allocate_owned_continuation(&mut self) -> Result<*mut VMContRef> {
        self.trim_owned_continuations();
        let state = self.owned_continuations.as_mut().unwrap();
        let owner = state.armed.take().context("continuation creation requires an owned admission")?;
        ensure!(!state.records.iter().enumerate().any(|(i, w)| Weak::ptr_eq(&w.owner, &owner)
            && !self.continuations[i].stack.is_unallocated()), "lease already owns a continuation");
        let bytes = self.engine().config().async_stack_size;
        if bytes < 512 << 10 {
            return Err(OwnedContinuationLimit("owned continuation stack requires at least 512 KiB").into());
        }
        let active = self.continuations.iter().filter(|c| !c.stack.is_unallocated()).count();
        if active >= MAX_ACTIVATIONS || bytes > MAX_STACK_BYTES.saturating_sub(active * bytes) {
            return Err(OwnedContinuationLimit("owned continuation stack budget exceeded").into());
        }
        let slot = self.continuations.iter().position(|c| c.stack.is_unallocated());
        ensure!(slot.is_some() || self.continuations.len() < MAX_ACTIVATIONS, "owned continuation descriptor limit exceeded");
        let stack = crate::vm::VMContinuationStack::new(bytes)?;
        let at = match slot {
            Some(at) => at,
            None => { self.continuations.push(Box::new(VMContRef::empty())); self.owned_continuations.as_mut().unwrap().records.push(Record { owner: Weak::new(), parked: None }); self.continuations.len()-1 }
        };
        self.owned_continuations.as_mut().unwrap().records[at].owner = owner;
        let c = &mut self.continuations[at];
        c.stack = stack;
        Ok(&mut **c)
    }
}
