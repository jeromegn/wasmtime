//! GC-related methods for stores.

use crate::RootSet;
use crate::error::{Context, ensure};
use crate::hash_map::HashMap;
use crate::module::ModuleRegistry;
use crate::store::{
    Asyncness, AutoAssertNoGc, InstanceId, StoreOpaque, StoreResourceLimiter, yield_now,
};
use crate::type_registry::RegisteredType;
use crate::vm::{
    self, Backtrace, Frame, GcRootsList, GcStore, InstanceAllocationRequest, NopHasher,
    SendSyncPtr, StoreGcHostAllocTypes, TraceInfo, VMGcRef,
};
use crate::{
    Engine, ExnRef, GcHeapOutOfMemory, Result, Rooted, Store, StoreContextMut, Tag,
    ThrownException, bail,
};
use alloc::{vec::Vec, string::String};
use core::fmt;
use core::mem::ManuallyDrop;
use core::num::NonZeroU32;
use core::ops::{Deref, DerefMut};
use core::ptr::NonNull;
use wasmtime_environ::DefinedTagIndex;
use wasmtime_environ::packed_option::ReservedValue;

/// An instance's array of staged weak tables, and the count of its used cells.
/// The count is negative until the instance may stage.
#[cfg(feature = "gc-copying")]
#[derive(Clone, Copy)]
struct WeakStaging {
    pending: wasmtime_environ::DefinedGlobalIndex,
    count: wasmtime_environ::DefinedGlobalIndex,
}

#[derive(Default)]
pub(crate) struct StoreGcData {
    diagnostics: Option<GcDiagnostics>,
    // Explicit non-owning cache groups. Handles/indices only, never GC roots.
    // Instance removal unregisters its group before its slot can be reused.
    cache_globals: HashMap<InstanceId, Vec<(wasmtime_environ::DefinedGlobalIndex, Option<i32>)>>,
    cache_arrays: HashMap<InstanceId, Vec<(wasmtime_environ::DefinedGlobalIndex, wasmtime_environ::GcArrayLayout, Option<wasmtime_environ::DefinedGlobalIndex>)>>,
    /// Instances that published a weak table, and the globals of those that
    /// may stage the next ones (`offscript_stage_weak_tables`).
    #[cfg(feature = "gc-copying")]
    weak_staging: Vec<(InstanceId, Option<WeakStaging>)>,
    target_utilization_percent: Option<u8>,
    target_utilization_min_capacity: usize,
    growth_target_percent: Option<u8>,
    live_policy: Option<LivePolicy>,
    nursery_size_override: Option<u32>,
    tail_collections: bool,
    #[cfg(feature = "std")]
    trace_context: Option<(usize, usize)>,
    gc_roots: RootSet,
    gc_roots_list: GcRootsList,
    // Types for which the embedder has created an allocator for.
    gc_host_alloc_types: StoreGcHostAllocTypes,
    /// Pending exception, if any. This is also a GC root, because it
    /// needs to be rooted somewhere between the time that a pending
    /// exception is set and the time that the handling code takes the
    /// exception object. We use this rooting strategy rather than a
    /// root in an `Err` branch of a `Result` on the host side because
    /// it is less error-prone with respect to rooting behavior. See
    /// `throw()`, `take_pending_exception()`,
    /// `peek_pending_exception()`, `has_pending_exception()`, and
    /// `catch()`.
    ///
    /// Also note that the underlying reference here is a `VMExnRef`, a
    /// refinement of `VMGcRef`, but rooting APIs right now make it difficult to
    /// work with that directly so this is stored as `VMGcRef` instead.
    pending_exception: Option<VMGcRef>,

    /// A store-local cache of engine-level subtype checks.
    ///
    /// Dynamic subtype checks (e.g. for `ref.cast` instructions) consult the
    /// engine's type registry, which is protected by a read-write lock.
    /// Testing locally shows that parallel readers take a significant
    /// performance hit when using this lock (as measured with `wasmtime
    /// serve`). Thus this cache is intended to serve as a fast path where the
    /// lock need not be hit at all.
    ///
    /// Note that the size of this cache is currently bounded to a fixed size.
    /// Once this cache is full then all future consultations which aren't in
    /// the cache go upstream to the engine itself (slow). In the future
    /// this'll either be removed entirely (see #13484) or will have some sort
    /// of LRU-like behavior.
    ///
    /// FIXME(#13484) this field is a temporary workaround for a "true
    /// solution" where supertypes are stored inline in a compiled-code-visible
    /// location which means that a libcall isn't needed at all (nor
    /// synchronization) to determine subtype/supertype relationships.
    subtype_check_cache: HashMap<u64, bool, NopHasher>,
}

// Event-level accounting only: no instrumentation in the allocation fast path.
#[derive(Default)]
struct GcDiagnostics {
    collections: u64,
    reclaimed_bytes: u64,
    last_before_bytes: u64,
    peak_after_bytes: u64,
    /// Sum of post-collection occupancy: for a copying collector, the bytes
    /// each collection copied (the live set it traced).
    surviving_bytes: u64,
    growths: u64,
    grown_bytes: u64,
    #[cfg(feature = "std")]
    collection_ns: u64,
    #[cfg(feature = "std")]
    max_collection_ns: u64,
    #[cfg(feature = "std")]
    growth_ns: u64,
}

/// Offscript: heap sizing from the live set (`Store::set_gc_heap_live_policy`).
#[derive(Clone, Copy)]
struct LivePolicy {
    small_ratio_percent: u32,
    small_live: usize,
    large_ratio_percent: u32,
    large_live: usize,
    max_capacity: usize,
}

impl LivePolicy {
    /// The target capacity, as a multiple (in percent) of the capacity the
    /// live set `live` requires: `small_ratio_percent` up to `small_live`,
    /// `large_ratio_percent` from `large_live`, and in between linear in
    /// log(live).
    fn ratio_percent(&self, live: usize) -> u32 {
        #[inline]
        fn ln(x: f64) -> f64 {
            #[cfg(feature = "std")]
            {
                x.ln()
            }
            #[cfg(not(feature = "std"))]
            {
                wasmtime_core::math::f64_ln(x)
            }
        }
        #[inline]
        fn round(x: f64) -> f64 {
            #[cfg(feature = "std")]
            {
                x.round()
            }
            #[cfg(not(feature = "std"))]
            {
                wasmtime_core::math::f64_round(x)
            }
        }
        if live <= self.small_live || self.large_live <= self.small_live {
            return self.small_ratio_percent;
        }
        if live >= self.large_live {
            return self.large_ratio_percent;
        }
        let position = (ln(live as f64) - ln(self.small_live as f64))
            / (ln(self.large_live as f64) - ln(self.small_live as f64));
        let small = f64::from(self.small_ratio_percent);
        let large = f64::from(self.large_ratio_percent);
        round(small + (large - small) * position) as u32
    }

    /// The capacity to grow to for the live set `live`, which requires
    /// `required` bytes of capacity (both semi-spaces for a copying heap).
    fn target(&self, live: usize, required: usize) -> u64 {
        (required as u64).saturating_mul(u64::from(self.ratio_percent(live))) / 100
    }

    /// Whether a heap of `capacity` should collect rather than grow: after
    /// the allocation (`needed_required`: the capacity its `bytes_needed`
    /// require, with collector reserves) it keeps at least half the target
    /// headroom over the live set's requirement. At a ratio of 300% this is
    /// Wasmtime's own rule at its default 50% utilization target.
    fn collect_first(
        &self,
        bytes_needed: u64,
        needed_required: u64,
        capacity: usize,
        live: usize,
        required: usize,
    ) -> bool {
        if capacity == 0 {
            return false;
        }
        if bytes_needed == 0 {
            return true;
        }
        if bytes_needed > isize::MAX as u64 {
            return false;
        }
        if self.max_capacity != 0 && capacity >= self.max_capacity {
            return true;
        }
        let headroom = u64::from(self.ratio_percent(live).saturating_sub(100) / 2);
        let enough = (required as u64).saturating_mul(100 + headroom) / 100;
        enough.saturating_add(needed_required) < capacity as u64
    }
}

impl<T> Store<T> {
    /// Size the GC heap from the last collection's live set L: grow it to
    /// `ratio(L)` times the capacity L requires (with collector reserves:
    /// twice L for a copying heap, so a ratio of 300 makes each semi-space
    /// three times L), where the ratio, in percent, is `small_ratio_percent`
    /// for live sets up to `small_live` bytes, `large_ratio_percent` from
    /// `large_live` bytes and linear in log(L) in between; and collect rather
    /// than grow while the heap keeps at least half of that headroom. The
    /// heap grows by at least a quarter of its size and never past
    /// `max_capacity` bytes (0: no cap). Replaces the target utilization and
    /// growth target while set; `None` restores them. Ratios must exceed 100.
    pub fn set_gc_heap_live_policy(
        &mut self,
        policy: Option<(u32, usize, u32, usize, usize)>,
    ) -> Result<()> {
        self.inner.gc_data.live_policy = match policy {
            None => None,
            Some((small_ratio_percent, small_live, large_ratio_percent, large_live, max_capacity)) => {
                ensure!(
                    small_ratio_percent > 100 && large_ratio_percent > 100,
                    "GC heap live ratios must exceed 100 percent"
                );
                Some(LivePolicy {
                    small_ratio_percent,
                    small_live,
                    large_ratio_percent,
                    large_live,
                    max_capacity,
                })
            }
        };
        Ok(())
    }

    /// Enable/reset event counters. Counters exclude work before this call and
    /// failed collections/growth. No object census or collection is performed.
    pub fn enable_gc_diagnostics(&mut self) {
        self.inner.gc_data.diagnostics = Some(GcDiagnostics::default());
    }

    /// Read event counters and the most recent post-collection occupancy.
    /// Reclaimed bytes are an occupancy delta (including allocator padding),
    /// not OS page reclamation. Timings include root tracing; growth timing
    /// excludes any prerequisite collection. Last-live is historical, not a
    /// measurement of the current live set. This performs no GC or heap walk.
    pub fn gc_heap_diagnostics(&self) -> Vec<(&'static str, u64)> {
        let mut result = Vec::new();
        if let Some(gc) = &self.inner.gc_store {
            if let Some(live) = gc.last_post_gc_allocated_bytes {
                result.push(("last_post_gc_occupied_bytes", live as u64));
            }
            result.extend(gc.gc_heap.statistics());
        }
        if let Some(d) = &self.inner.gc_data.diagnostics {
            result.extend([
                ("collections", d.collections),
                ("reclaimed_occupancy_bytes", d.reclaimed_bytes),
                ("last_pre_gc_occupied_bytes", d.last_before_bytes),
                ("peak_post_gc_occupied_bytes", d.peak_after_bytes),
                ("surviving_bytes", d.surviving_bytes),
                ("growths", d.growths),
                ("grown_bytes", d.grown_bytes),
            ]);
            #[cfg(feature = "std")]
            result.extend([
                ("collection_nanoseconds", d.collection_ns),
                ("max_collection_nanoseconds", d.max_collection_ns),
                ("growth_nanoseconds", d.growth_ns),
            ]);
        }
        result
    }

    /// Active and reserve semi-space (offset, length), for collectors exposing
    /// this layout. Offsets can change at every collection; these are capacities.
    pub fn gc_heap_space_ranges(&self) -> Option<[(usize, usize); 2]> {
        self.inner.gc_store.as_ref()?.gc_heap.space_ranges()
    }
    /// Perform garbage collection.
    ///
    /// Note that it is not required to actively call this function. GC will
    /// automatically happen according to various internal heuristics. This is
    /// provided if fine-grained control over the GC is desired.
    ///
    /// If you are calling this method after an attempted allocation failed, you
    /// may pass in the [`GcHeapOutOfMemory`][crate::GcHeapOutOfMemory] error.
    /// When you do so, this method will attempt to create enough space in the
    /// GC heap for that allocation, so that it will succeed on the next
    /// attempt.
    ///
    /// # Errors
    ///
    /// This method will fail if an [async limiter is
    /// configured](Store::limiter_async) in which case [`Store::gc_async`] must
    /// be used instead.
    pub fn gc(&mut self, why: Option<&crate::GcHeapOutOfMemory<()>>) -> Result<()> {
        StoreContextMut(&mut self.inner).gc(why)
    }

    /// Perform a generational minor collection when old space has headroom,
    /// falling back to a full collection otherwise. Unlike `gc(None)`, this
    /// does not force a full compacting collection when a minor suffices.
    pub fn gc_minor(&mut self) -> Result<()> {
        StoreContextMut(&mut self.inner).gc_minor()
    }

    /// Allow the generational collector to reclaim recent promotions without
    /// moving the entire old generation. This favors pause times for stores
    /// with a large, stable live set. Objects present at a full collection
    /// (including weak targets) can remain live until the next full collection.
    /// Explicit `gc(None)` still traces the entire heap. Disabled by default.
    pub fn set_gc_tail_collections(&mut self, enabled: bool) {
        self.inner.gc_data.tail_collections = enabled;
        if let Some(gc) = self.inner.gc_store.as_mut() {
            gc.gc_heap.set_tail_collections(enabled);
        }
    }

    /// Override the generational nursery byte ceiling (`None` restores the
    /// collector's default; `Some(u32::MAX)` expands the nursery across all
    /// free space above old space for epoch-bump mode).
    pub fn set_gc_nursery_size(&mut self, bytes: Option<u32>) {
        self.inner.gc_data.nursery_size_override = bytes;
        if let Some(gc) = self.inner.gc_store.as_mut() {
            gc.gc_heap.set_nursery_size_override(bytes);
        }
    }

    /// Zero-allocation snapshot of GC heap/nursery occupancy and collection
    /// counts: `(nursery_used, nursery_capacity, old_used, capacity,
    /// minor_collections, full_collections)`.
    pub fn gc_heap_quick_stats(&self) -> (u32, u32, u32, u32, u64, u64) {
        crate::AsContext::as_context(self).gc_heap_quick_stats()
    }

    /// Returns the current capacity of the GC heap in bytes, or 0 if the GC
    /// heap has not been initialized yet.
    pub fn gc_heap_capacity(&self) -> usize {
        self.inner.gc_heap_capacity()
    }

    /// Base virtual address for diagnostic attribution of resident GC pages.
    /// This does not grant access to the memory. The address can change on growth.
    pub fn gc_heap_base_address(&self) -> usize {
        self.inner
            .gc_store
            .as_ref()
            .map_or(0, |gc| gc.vmmemory_definition().base.as_ptr() as usize)
    }

    /// Diagnostic counts and sizes by engine-local GC type id. Only a census
    /// immediately after `gc` describes live objects. Other collectors may return no data.
    pub fn gc_heap_object_statistics(&self) -> Result<Vec<(u32, u64, u64)>> {
        match &self.inner.gc_store {
            Some(gc) => gc.gc_heap.object_statistics(),
            None => Ok(Vec::new()),
        }
    }

    /// Diagnostic only: shortest strong root path to every object of `type_id`.
    /// Stops the world on the calling thread; allocates only host bookkeeping.
    /// `names` supplies optional Wasm global names (including imported indices).
    /// No tracing or bookkeeping is performed unless this method is called.
    pub fn gc_retaining_paths(&mut self, type_id: u32,
        names: &[(crate::Module, Vec<String>)]) -> Result<Vec<String>> {
        self.inner.offscript_retaining_paths(type_id, names)
    }

    /// Diagnostic engine-local id for a concrete GC type from this Store's engine.
    pub fn gc_heap_type_id(&self, ty: &crate::HeapType) -> Option<u32> {
        match ty {
            crate::HeapType::ConcreteStruct(ty) => Some(ty.type_index().bits()),
            crate::HeapType::ConcreteArray(ty) => Some(ty.type_index().bits()),
            _ => None,
        }
    }

    /// Bytes allocated in the active GC heap space. Before a collection this
    /// includes garbage; immediately after `gc(None)` it measures the live set.
    /// Excludes the copying collector's inactive space and host allocations.
    pub fn gc_heap_allocated_bytes(&self) -> usize {
        self.inner
            .gc_store
            .as_ref()
            .map_or(0, |gc| gc.gc_heap.allocated_bytes())
    }

    /// Set the live-capacity utilization at which growth is preferred to GC.
    /// Includes collector reserves (both semi-spaces for copying). Defaults to
    /// 50. Higher values trade more frequent collection for lower capacity.
    /// This is a heuristic, not a memory limit. Accepts 1 through 99.
    pub fn set_gc_heap_target_utilization(&mut self, percent: u8) -> Result<()> {
        self.set_gc_heap_target_utilization_above(percent, 0)
    }

    /// Use `percent` once the heap has reached `minimum_capacity` bytes, and
    /// the default 50% target below it. This allows an embedder to preserve
    /// allocation headroom in small heaps while favoring utilization in larger
    /// heaps. The threshold is logical capacity, including collector reserves.
    pub fn set_gc_heap_target_utilization_above(
        &mut self,
        percent: u8,
        minimum_capacity: usize,
    ) -> Result<()> {
        ensure!(
            (1..=99).contains(&percent),
            "GC target must be 1..=99 percent"
        );
        self.inner.gc_data.target_utilization_percent = Some(percent);
        self.inner.gc_data.target_utilization_min_capacity = minimum_capacity;
        Ok(())
    }

    /// Size each growth of the GC heap from the live set instead of doubling:
    /// grow to the capacity at which the last collection's live set (with
    /// collector reserves, as for the target utilization) uses `percent` of
    /// it, and by at least a quarter of the current capacity and the
    /// allocation that failed. Accepts 1 through 99; `None` restores doubling.
    pub fn set_gc_heap_growth_target(&mut self, percent: Option<u8>) -> Result<()> {
        ensure!(
            percent.is_none_or(|percent| (1..=99).contains(&percent)),
            "GC growth target must be 1..=99 percent"
        );
        self.inner.gc_data.growth_target_percent = percent;
        Ok(())
    }

    /// Discard unused GC backing pages while retaining logical capacity.
    /// Call `gc(None)` first to reclaim unreachable objects. This operation
    /// preserves all allocated objects and roots. It is intended for idle
    /// periods: subsequent allocation may incur page faults.
    /// Returns bytes submitted for discard, not necessarily resident bytes.
    /// Unsupported collectors/platforms return zero.
    pub fn reclaim_gc_heap_pages(&mut self, keep_bytes: usize) -> Result<usize> {
        match &mut self.inner.gc_store {
            Some(gc) => gc.gc_heap.reclaim_unused_pages(keep_bytes),
            None => Ok(0),
        }
    }

    /// Enable diagnostic GC/growth records with the embedder's current
    /// in-flight request/fetch counts. None disables recording (the default).
    #[cfg(feature = "std")]
    pub fn set_gc_trace_context(&mut self, context: Option<(usize, usize)>) {
        self.inner.gc_data.trace_context = context;
    }

    /// Manually grow the GC heap by at least `bytes` bytes.
    ///
    /// This method will attempt to increase the size of the GC heap used for GC
    /// objects by at least `bytes` bytes. The current capacity of the GC heap
    /// can be determined by looking at [`Store::gc_heap_capacity`].
    ///
    /// This method can be useful, for example, to pre-allocate space in the GC
    /// heap for guests that are known to have GC-heavy workloads. This can help
    /// amortize startup costs in some situations.
    ///
    /// Note that GC heap capacity does not mean that an `(array i8)` of size
    /// equal to the heap's capacity will succeed. Wasmtime's GC implementations
    /// are responsible for how the heap is used and divvy'd up. As a result
    /// the growth here does not have a precise semantic meaning and instead
    /// it's recommended to primarily use this for performance tuning.
    ///
    /// # Errors
    ///
    /// GC heap growth is a resource-consuming operation that can fail for a
    /// number of reasons:
    ///
    /// * The OS might reject growth of the GC heap.
    /// * The GC heap's configuration may not allow it to grow further.
    /// * The store's resource limiter might reject the growth.
    /// * This method was used when the [`Store::gc_heap_grow_async`] method
    ///   must be used instead.
    pub fn gc_heap_grow(&mut self, bytes: u64) -> Result<()> {
        StoreContextMut(&mut self.inner).gc_heap_grow(bytes)
    }

    /// Set an exception as the currently pending exception, and
    /// return an error that propagates the throw.
    ///
    /// This method takes an exception object and stores it in the
    /// `Store` as the currently pending exception. This is a special
    /// rooted slot that holds the exception as long as it is
    /// propagating. This method then returns a `ThrownException`
    /// error, which is a special type that indicates a pending
    /// exception exists. When this type propagates as an error
    /// returned from a Wasm-to-host call, the pending exception is
    /// thrown within the Wasm context, and either caught or
    /// propagated further to the host-to-Wasm call boundary. If an
    /// exception is thrown out of Wasm (or across Wasm from a
    /// hostcall) back to the host-to-Wasm call boundary, *that*
    /// invocation returns a `ThrownException`, and the pending
    /// exception slot is again set. In other words, the
    /// `ThrownException` error type should propagate upward exactly
    /// and only when a pending exception is set.
    ///
    /// To take the pending exception, use [`Self::take_pending_exception`].
    ///
    /// This method is parameterized over `R` for convenience, but
    /// will always return an `Err`.
    ///
    /// If there is already a pending exception in the store then the previous
    /// one will be overwritten.
    ///
    /// # Errors
    ///
    /// This method will return an error if `exception` is unrooted. Otherwise
    /// this method will always return `ThrownException`.
    pub fn throw<R>(&mut self, exception: Rooted<ExnRef>) -> Result<R> {
        self.inner.throw_impl(exception)
    }

    /// Take the currently pending exception, if any, and return it,
    /// removing it from the "pending exception" slot.
    ///
    /// If there is no pending exception, returns `None`.
    ///
    /// Note: the returned exception is a LIFO root (see
    /// [`crate::Rooted`]), rooted in the current handle scope. Take
    /// care to ensure that it is re-rooted or otherwise does not
    /// escape this scope! It is usually best to allow an exception
    /// object to be rooted in the store's "pending exception" slot
    /// until the final consumer has taken it, rather than root it and
    /// pass it up the callstack in some other way.
    ///
    /// This method is useful to implement ad-hoc exception plumbing
    /// in various ways, but for the most idiomatic handling, see
    /// [`StoreContextMut::throw`].
    pub fn take_pending_exception(&mut self) -> Option<Rooted<ExnRef>> {
        self.inner.take_pending_exception_rooted()
    }
}

impl<T> crate::StoreContext<'_, T> {
    /// See [`Store::gc_heap_quick_stats`].
    pub fn gc_heap_quick_stats(&self) -> (u32, u32, u32, u32, u64, u64) {
        self.0
            .gc_store
            .as_ref()
            .map_or((0, 0, 0, 0, 0, 0), |gc| gc.gc_heap.quick_stats())
    }

    /// The GC backing mapping (base address, logical byte capacity), for
    /// resident-page estimates. No permission to access its bytes is granted.
    pub fn gc_heap_memory_range(&self) -> (usize, usize) {
        self.0.gc_store.as_ref().map_or((0, 0), |gc| {
            (gc.vmmemory_definition().base.as_ptr() as usize, gc.gc_heap_capacity())
        })
    }
}

impl<'a, T> StoreContextMut<'a, T> {
    /// Same as [`Store::reclaim_gc_heap_pages`], including its requirement
    /// to call between guest turns when used for idle maintenance.
    pub fn reclaim_gc_heap_pages(&mut self, keep_bytes: usize) -> Result<usize> {
        match &mut self.0.gc_store {
            Some(gc) => gc.gc_heap.reclaim_unused_pages(keep_bytes),
            None => Ok(0),
        }
    }

    /// Perform garbage collection.
    ///
    /// Same as [`Store::gc`].
    pub fn gc(&mut self, why: Option<&GcHeapOutOfMemory<()>>) -> Result<()> {
        let (mut limiter, store) = self.0.validate_sync_resource_limiter_and_store_opaque()?;
        // Offscript: an explicit collection is a full one.
        if why.is_none()
            && let Some(gc) = store.optional_gc_store_mut()
        {
            gc.gc_heap.request_full_collection();
        }
        vm::assert_ready(store.gc(
            limiter.as_mut(),
            None,
            why.map(|e| e.bytes_needed()),
            Asyncness::No,
        ))?;
        Ok(())
    }

    /// Perform a generational minor collection when old space has headroom,
    /// falling back to a full collection otherwise.
    pub fn gc_minor(&mut self) -> Result<()> {
        let (mut limiter, store) = self.0.validate_sync_resource_limiter_and_store_opaque()?;
        vm::assert_ready(store.gc(limiter.as_mut(), None, None, Asyncness::No))?;
        Ok(())
    }

    /// Manually grow the GC heap by at least `bytes` bytes.
    ///
    /// For more information, see the documentation of [`Store::gc_heap_grow`].
    pub fn gc_heap_grow(&mut self, bytes: u64) -> Result<()> {
        let (mut limiter, store) = self.0.validate_sync_resource_limiter_and_store_opaque()?;
        vm::assert_ready(store.grow_gc_heap(limiter.as_mut(), bytes, crate::store::Asyncness::No))
    }

    /// Set an exception as the currently pending exception, and
    /// return an error that propagates the throw.
    ///
    /// See [`Store::throw`] for more details.
    #[cfg(feature = "gc")]
    pub fn throw<R>(&mut self, exception: Rooted<ExnRef>) -> Result<R> {
        self.0.inner.throw_impl(exception)
    }

    /// Take the currently pending exception, if any, and return it,
    /// removing it from the "pending exception" slot.
    ///
    /// See [`Store::take_pending_exception`] for more details.
    #[cfg(feature = "gc")]
    pub fn take_pending_exception(&mut self) -> Option<Rooted<ExnRef>> {
        self.0.inner.take_pending_exception_rooted()
    }
}

#[derive(Debug)]
struct GcHeapGrowthFailed;

impl fmt::Display for GcHeapGrowthFailed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("GC heap growth failed")
    }
}

impl core::error::Error for GcHeapGrowthFailed {}

impl StoreOpaque {
    /// Perform any growth or GC needed to allocate `bytes_needed` bytes.
    ///
    /// Note that even when this function returns it is not guaranteed
    /// that a GC allocation of size `bytes_needed` will succeed. Growing the GC
    /// heap could fail, and then performing a collection could succeed but
    /// might not free up enough space. Therefore, callers should not assume
    /// that a retried allocation will always succeed.
    ///
    /// The `root` argument passed in is considered a root for this GC operation
    /// and its new value is returned as well.
    pub(crate) async fn gc(
        &mut self,
        limiter: Option<&mut StoreResourceLimiter<'_>>,
        root: Option<VMGcRef>,
        bytes_needed: Option<u64>,
        asyncness: Asyncness,
    ) -> Result<Option<VMGcRef>> {
        // Numeric-only continuations may exist before any GC heap. Retire
        // abandoned stacks even when collection itself will be a no-op.
        #[cfg(feature = "stack-switching")]
        self.trim_owned_continuations();
        let mut scope = crate::OpaqueRootScope::new(self);
        scope.trim_gc_liveness_flags(true);
        let store_id = scope.id();
        let root = root.map(|r| scope.gc_roots_mut().push_lifo_root(store_id, r));

        scope
            .collect_and_maybe_grow_gc_heap(limiter, bytes_needed, asyncness)
            .await?;

        Ok(root.map(|r| {
            let r = r
                .get_gc_ref(&scope)
                .expect("still in scope")
                .unchecked_copy();
            scope.clone_gc_ref(&r)
        }))
    }

    // This lives on the Store because it must simultaneously borrow
    // `gc_store` and `gc_roots`, and is invoked from other modules to
    // which we do not want to expose the raw fields for piecewise
    // borrows.
    pub(crate) fn trim_gc_liveness_flags(&mut self, eager: bool) {
        if let Some(gc_store) = self.gc_store.as_mut() {
            self.gc_data.gc_roots.trim_liveness_flags(gc_store, eager);
        }
    }

    /// Helper invoked as part of `gc`, whose purpose is to GC and
    /// maybe grow for a pending allocation of a given size.
    async fn collect_and_maybe_grow_gc_heap(
        &mut self,
        limiter: Option<&mut StoreResourceLimiter<'_>>,
        bytes_needed: Option<u64>,
        asyncness: Asyncness,
    ) -> Result<()> {
        log::trace!("collect_and_maybe_grow_gc_heap(bytes_needed = {bytes_needed:#x?})");
        self.do_gc(asyncness).await?;
        if let Some(n) = bytes_needed
            && n > u64::try_from(self.gc_heap_capacity())?.saturating_sub(
                self.gc_store.as_ref().map_or(0, |gc| {
                    u64::try_from(gc.last_post_gc_capacity_required()).unwrap()
                }),
            )
        {
            if let Err(e) = self.grow_gc_heap(limiter, n, asyncness).await {
                if e.is::<GcHeapGrowthFailed>() {
                    log::trace!("ignoring GC heap growth failure: {e}");
                } else {
                    return Err(e);
                }
            }
        }
        Ok(())
    }

    /// Attempt to grow the GC heap by `bytes_needed` bytes.
    ///
    /// Returns an error if growing the GC heap fails.
    pub(crate) async fn grow_gc_heap(
        &mut self,
        mut limiter: Option<&mut StoreResourceLimiter<'_>>,
        bytes_needed: u64,
        asyncness: Asyncness,
    ) -> Result<()> {
        log::trace!("Attempting to grow the GC heap by at least {bytes_needed:#x} bytes");

        if bytes_needed == 0 {
            return Ok(());
        }

        self.trace_gc_event("grow-start", bytes_needed, self.gc_heap_capacity());
        // If the GC heap needs a collection before growth (e.g. the copying
        // collector's active space is the second half), do a GC first.
        if self
            .gc_store
            .as_ref()
            .map_or(false, |gc| gc.gc_heap.needs_gc_before_next_growth())
        {
            self.do_gc(asyncness).await?;
            debug_assert!(
                !self
                    .gc_store
                    .as_ref()
                    .map_or(false, |gc| gc.gc_heap.needs_gc_before_next_growth()),
                "needs_gc_before_next_growth should return false after a GC"
            );
        }

        // Make sure the GC heap is actually allocated to get grown.
        self.ensure_gc_store(limiter.as_deref_mut()).await?;

        let page_size = self.engine().tunables().gc_heap_memory_type().page_size();
        // Offscript: the capacity at which the last live set (with collector
        // reserves) would use the configured growth target, if any, or the
        // live policy's target.
        let required = self
            .gc_store
            .as_ref()
            .map_or(0, |gc| gc.last_post_gc_capacity_required());
        let live = self
            .gc_store
            .as_ref()
            .map_or(0, |gc| gc.last_post_gc_allocated_bytes.unwrap_or(0));
        let live_policy = self.gc_data.live_policy;
        let growth_target_bytes = match (live_policy, self.gc_data.growth_target_percent) {
            (Some(policy), _) => Some(policy.target(live, required)),
            (None, Some(percent)) => {
                Some(u64::try_from(required)?.saturating_mul(100) / u64::from(percent))
            }
            (None, None) => None,
        };
        #[cfg(feature = "std")]
        let diagnostic_start = self
            .gc_data
            .diagnostics
            .as_ref()
            .map(|_| std::time::Instant::now());

        // Take the GC heap's underlying memory out of the GC heap, attempt to
        // grow it, then replace it.
        let mut heap = TakenGcHeap::new(self);

        let current_size_in_bytes = u64::try_from(heap.memory.byte_size())?;
        let current_size_in_pages = current_size_in_bytes / page_size;

        // Aim to double the heap size, amortizing the cost of growth.
        let doubled_size_in_pages = current_size_in_pages.saturating_mul(2);
        assert!(doubled_size_in_pages >= current_size_in_pages);
        let mut delta_pages_for_doubling = doubled_size_in_pages - current_size_in_pages;
        // Offscript: or toward a capacity proportional to the live set, by
        // at least a quarter of the current size so growth stays amortized.
        if let Some(target) = growth_target_bytes {
            delta_pages_for_doubling = target
                .div_ceil(page_size)
                .saturating_sub(current_size_in_pages)
                .max(current_size_in_pages / 4)
                .max(1);
        }

        // When doubling our size, saturate at the maximum memory size in pages.
        //
        // TODO: we should consult the instance allocator for its configured
        // maximum memory size, if any, rather than assuming the index
        // type's maximum size.
        let max_size_in_bytes = 1 << 32;
        let max_size_in_pages = max_size_in_bytes / page_size;
        let delta_to_max_size_in_pages = max_size_in_pages - current_size_in_pages;
        let delta_pages_for_alloc = delta_pages_for_doubling.min(delta_to_max_size_in_pages);

        // But always make sure we are attempting to grow at least as many pages
        // as needed by the requested allocation. This must happen *after* the
        // max-size saturation, so that if we are at the max already, we do not
        // succeed in growing by zero delta pages, and then return successfully
        // to our caller, who would be assuming that there is now capacity for
        // their allocation.
        let pages_needed = bytes_needed.div_ceil(page_size);
        assert!(pages_needed > 0);
        let mut delta_pages_for_alloc = delta_pages_for_alloc.max(pages_needed);
        assert!(delta_pages_for_alloc > 0);
        // Offscript: the live policy's cap on the heap's capacity.
        if let Some(policy) = live_policy
            && policy.max_capacity != 0
        {
            let cap_pages = (policy.max_capacity as u64) / page_size;
            let room = cap_pages.saturating_sub(current_size_in_pages);
            if room < pages_needed {
                bail!(GcHeapGrowthFailed);
            }
            delta_pages_for_alloc = delta_pages_for_alloc.min(room);
        }

        // Safety: we pair growing the GC heap with updating its associated
        // `VMMemoryDefinition` in the `VMStoreContext` immediately
        // afterwards.
        unsafe {
            heap.memory
                .grow(delta_pages_for_alloc, limiter)
                .await
                .context(GcHeapGrowthFailed)?
                .ok_or(GcHeapGrowthFailed)?;
        }
        *heap.store.vm_store_context.gc_heap.get_mut() = heap.memory.vmmemory();

        let new_size_in_bytes = u64::try_from(heap.memory.byte_size())?;
        assert!(new_size_in_bytes > current_size_in_bytes);
        heap.delta_bytes_grown = new_size_in_bytes - current_size_in_bytes;
        let delta_bytes_for_alloc = delta_pages_for_alloc.checked_mul(page_size).unwrap();
        assert!(
            heap.delta_bytes_grown >= delta_bytes_for_alloc,
            "{} should be greater than or equal to {delta_bytes_for_alloc}",
            heap.delta_bytes_grown,
        );
        log::trace!(
            "  -> grew GC heap by {:#x} bytes: new size is {new_size_in_bytes:#x} bytes",
            heap.delta_bytes_grown
        );
        drop(heap);
        if let Some(d) = &mut self.gc_data.diagnostics {
            d.growths += 1;
            d.grown_bytes += new_size_in_bytes - current_size_in_bytes;
            #[cfg(feature = "std")]
            {
                d.growth_ns += diagnostic_start.unwrap().elapsed().as_nanos() as u64;
            }
        }
        self.trace_gc_event("grow-end", bytes_needed, current_size_in_bytes as usize);
        return Ok(());

        struct TakenGcHeap<'a> {
            store: &'a mut StoreOpaque,
            memory: ManuallyDrop<vm::Memory>,
            delta_bytes_grown: u64,
        }

        impl<'a> TakenGcHeap<'a> {
            fn new(store: &'a mut StoreOpaque) -> TakenGcHeap<'a> {
                TakenGcHeap {
                    memory: ManuallyDrop::new(store.unwrap_gc_store_mut().gc_heap.take_memory()),
                    store,
                    delta_bytes_grown: 0,
                }
            }
        }

        impl Drop for TakenGcHeap<'_> {
            fn drop(&mut self) {
                // SAFETY: this `Drop` guard ensures that this has exclusive
                // ownership of fields and is thus safe to take `self.memory`.
                // Additionally for `replace_memory` the memory was previously
                // taken when this was created so it should be safe to place
                // back inside the GC heap.
                unsafe {
                    self.store.unwrap_gc_store_mut().gc_heap.replace_memory(
                        ManuallyDrop::take(&mut self.memory),
                        self.delta_bytes_grown,
                    );
                }
            }
        }
    }

    fn replace_gc_zeal_alloc_counter(
        &mut self,
        new_value: Option<NonZeroU32>,
    ) -> Option<NonZeroU32> {
        if let Some(gc_store) = &mut self.gc_store {
            gc_store.replace_gc_zeal_alloc_counter(new_value)
        } else {
            None
        }
    }

    /// Attempt an allocation, if it fails due to GC OOM, apply the
    /// grow-or-collect heuristic and retry.
    ///
    /// The heuristic is:
    /// - If the last post-collection heap usage is below the configured target
    ///   utilization (50% by default), collect first, then retry. If that still fails, grow and
    ///   retry one final time.
    /// - Otherwise, grow first and retry.
    /// If growth itself requires a collection, refresh the heuristic after that
    /// collection before committing to growth.
    pub(crate) async fn retry_after_gc_async<T, U>(
        &mut self,
        mut limiter: Option<&mut StoreResourceLimiter<'_>>,
        value: T,
        asyncness: Asyncness,
        alloc_func: impl Fn(&mut Self, T) -> Result<U>,
    ) -> Result<U>
    where
        T: Send + Sync + 'static,
    {
        self.ensure_gc_store(limiter.as_deref_mut()).await?;

        match alloc_func(self, value) {
            Ok(x) => Ok(x),
            Err(e) => match e.downcast::<crate::GcHeapOutOfMemory<T>>() {
                Ok(oom) => {
                    log::trace!("Got GC heap OOM: {oom}");

                    let (value, oom) = oom.take_inner();
                    let bytes_needed = oom.bytes_needed();

                    let mut store = WithoutGcZealAllocCounter::new(self);

                    let gc_heap_capacity = store
                        .gc_store
                        .as_ref()
                        .map_or(0, |gc_store| gc_store.gc_heap_capacity());
                    let mut last_gc_heap_usage = store
                        .gc_store
                        .as_ref()
                        .map_or(0, |gc_store| gc_store.last_post_gc_capacity_required());
                    let target = if gc_heap_capacity < store.gc_data.target_utilization_min_capacity
                    {
                        50
                    } else {
                        store.gc_data.target_utilization_percent.unwrap_or(50)
                    };
                    // Offscript: with a live policy, its rule decides.
                    let live_policy = store.gc_data.live_policy;
                    let collect_first = |store: &StoreOpaque, required: usize| match live_policy {
                        Some(policy) => policy.collect_first(
                            bytes_needed,
                            store.gc_store.as_ref().map_or(bytes_needed, |gc| {
                                gc.capacity_required_for_bytes(
                                    usize::try_from(bytes_needed).unwrap_or(usize::MAX),
                                ) as u64
                            }),
                            gc_heap_capacity,
                            store.gc_store.as_ref().map_or(0, |gc| {
                                gc.last_post_gc_allocated_bytes.unwrap_or(0)
                            }),
                            required,
                        ),
                        None => should_collect_first(bytes_needed, gc_heap_capacity, required, target),
                    };

                    // Copying may already require a collection before growing.
                    // Reconsider the growth decision using that fresh live set:
                    // a previous busy collection can substantially overestimate
                    // retention after requests/continuations have completed.
                    let collected = !collect_first(&store, last_gc_heap_usage) && store
                        .gc_store
                        .as_ref()
                        .is_some_and(|gc| gc.gc_heap.needs_gc_before_next_growth());
                    if collected {
                        store
                            .gc(limiter.as_deref_mut(), None, None, asyncness)
                            .await?;
                        last_gc_heap_usage = store
                            .gc_store
                            .as_ref()
                            .map_or(0, |gc| gc.last_post_gc_capacity_required());
                        store.trace_gc_event("growth-recheck", bytes_needed, gc_heap_capacity);
                    }

                    if collect_first(&store, last_gc_heap_usage) {
                        log::trace!(
                            "Collecting first, then retrying; growing GC heap if collecting didn't \
                             free up enough space, then retrying again"
                        );
                        if !collected {
                            store
                                .gc(limiter.as_deref_mut(), None, None, asyncness)
                                .await?;
                        }

                        match alloc_func(&mut store, value) {
                            Ok(x) => Ok(x),
                            Err(e) => match e.downcast::<crate::GcHeapOutOfMemory<T>>() {
                                Ok(oom2) => {
                                    // Collection wasn't enough; grow and try
                                    // one final time.
                                    let (value, _) = oom2.take_inner();
                                    // Ignore error; we'll get one from
                                    // `alloc_func` below if growth failed and
                                    // failure to grow was fatal.
                                    let _ =
                                        store.grow_gc_heap(limiter, bytes_needed, asyncness).await;

                                    alloc_func(&mut store, value)
                                }
                                Err(e) => Err(e),
                            },
                        }
                    } else {
                        log::trace!(
                            "Grow GC heap first, collecting if growth failed, then retrying"
                        );

                        if let Err(e) = store
                            .grow_gc_heap(limiter.as_deref_mut(), bytes_needed.max(1), asyncness)
                            .await
                        {
                            log::trace!("growing GC heap failed: {e}");
                            store.gc(limiter, None, None, asyncness).await?;
                        }

                        alloc_func(&mut store, value)
                    }
                }
                Err(e) => Err(e),
            },
        }
    }

    /// Set a pending exception.
    ///
    /// The `exnref` is cloned internally and held on this store to be fetched
    /// later by an unwind. This method does *not* set up an unwind request on
    /// the TLS call state; that must be done separately.
    ///
    /// GC barriers are not required by the caller of this function.
    pub(crate) fn set_pending_exception(&mut self, exnref: &VMGcRef) -> crate::Error {
        debug_assert!(exnref.is_exnref(&*self.unwrap_gc_store_mut().gc_heap));
        let gc_store = self.gc_store.as_mut().unwrap();
        match gc_store.write_gc_ref(&mut self.gc_data.pending_exception, Some(exnref)) {
            Ok(()) => ThrownException.into(),
            Err(e) => e,
        }
    }

    /// Takes the pending exception from this store, if any, and exposes it to
    /// WebAssembly, returning the raw representation.
    pub(crate) fn expose_pending_exception_to_wasm(&mut self) -> Option<NonZeroU32> {
        let exnref = self.gc_data.pending_exception.take()?;
        let gc_store = self.unwrap_gc_store_mut();
        debug_assert!(exnref.is_exnref(&*gc_store.gc_heap));
        Some(gc_store.expose_gc_ref_to_wasm(exnref).unwrap())
    }

    /// Takes the pending exception of the store, yielding ownership of its
    /// reference to the `Rooted` that's returned.
    fn take_pending_exception_rooted(&mut self) -> Option<Rooted<ExnRef>> {
        let vmexnref = self.gc_data.pending_exception.take()?;
        debug_assert!(vmexnref.is_exnref(&*self.unwrap_gc_store().gc_heap));
        let mut nogc = AutoAssertNoGc::new(self);
        Some(Rooted::new(&mut nogc, vmexnref))
    }

    /// Returns the (instance,tag) pair that the pending exception in this
    /// store, if any, references.
    pub(crate) fn pending_exception_tag_and_instance(
        &mut self,
    ) -> Option<(InstanceId, DefinedTagIndex)> {
        let pending_exnref = self.gc_data.pending_exception.as_ref()?.unchecked_copy();
        debug_assert!(pending_exnref.is_exnref(&*self.unwrap_gc_store_mut().gc_heap));
        let mut store = AutoAssertNoGc::new(self);

        // Note that if the GC heap is corrupt this will return an error, and in
        // such as situation we return `None` here pretending that there's no
        // pending exception. This defers the GC heap corruption to get detected
        // later. This method is primarily called right now to determine if
        // there's a handler for an exception, and by returning `None` here this
        // turns into just any old embedder error.
        let (instance, index) = pending_exnref
            .into_exnref_unchecked()
            .tag(&mut store)
            .ok()?;

        // Validate the heap-derived indices: handler lookup only compares them
        // against live tags, so an unvalidated pair can match the wrong
        // handler, which then decodes the payload at the wrong types.
        Some(Tag::from_raw_indices(&store, instance, index)?.to_raw_indices())
    }

    /// Get an owned rooted reference to the pending exception,
    /// without taking it off the store.
    #[cfg(feature = "debug")]
    pub(crate) fn pending_exception_owned_rooted(
        &mut self,
    ) -> Result<Option<crate::OwnedRooted<ExnRef>>, crate::OutOfMemory> {
        let pending = match &self.gc_data.pending_exception {
            Some(r) => r,
            None => return Ok(None),
        };
        let cloned = self.gc_store.as_mut().unwrap().clone_gc_ref(pending);
        let mut nogc = AutoAssertNoGc::new(self);
        Ok(Some(crate::OwnedRooted::new(&mut nogc, cloned)?))
    }

    /// Stores `exception` within the store to later get thrown.
    ///
    /// Delegates to `self.set_pending_exception` after accessing the internal
    /// exception pointer.
    fn throw_impl<R>(&mut self, exception: Rooted<ExnRef>) -> Result<R> {
        let exception = exception.try_gc_ref(self)?.unchecked_copy();
        Err(self.set_pending_exception(&exception))
    }

    /// Helper method to require that a `GcStore` was previously allocated for
    /// this store, failing if it has not yet been allocated.
    ///
    /// Note that this should only be used in a context where allocation of a
    /// `GcStore` is sure to have already happened prior, otherwise this may
    /// return a confusing error to embedders which is a bug in Wasmtime.
    ///
    /// Some situations where it's safe to call this method:
    ///
    /// * There's already a non-null and non-i31 `VMGcRef` in scope. By existing
    ///   this shows proof that the `GcStore` was previously allocated.
    /// * During instantiation and instance's `needs_gc_heap` flag will be
    ///   handled and instantiation will automatically create a GC store.
    #[inline]
    pub(crate) fn require_gc_store(&self) -> Result<&GcStore> {
        match &self.gc_store {
            Some(gc_store) => Ok(gc_store),
            None => bail!("GC heap not initialized yet"),
        }
    }

    /// Same as [`Self::require_gc_store`], but mutable.
    #[inline]
    pub(crate) fn require_gc_store_mut(&mut self) -> Result<&mut GcStore> {
        match &mut self.gc_store {
            Some(gc_store) => Ok(gc_store),
            None => bail!("GC heap not initialized yet"),
        }
    }

    /// Returns the current capacity of the GC heap in bytes, or 0 if the GC
    /// heap has not been initialized yet.
    pub(crate) fn gc_heap_capacity(&self) -> usize {
        match self.gc_store.as_ref() {
            Some(gc_store) => gc_store.gc_heap_capacity(),
            None => 0,
        }
    }

    fn trace_gc_event(&self, event: &str, requested: u64, old_capacity: usize) {
        #[cfg(feature = "std")]
        if let Some((requests, fetches)) = self.gc_data.trace_context {
            if let Some(gc) = &self.gc_store {
                std::eprintln!(
                    "OFFSCRIPT_GC {{\"event\":\"{event}\",\"thread\":\"{:?}\",\"old_capacity\":{old_capacity},\"capacity\":{},\"allocated\":{},\"last_live\":{},\"requested\":{requested},\"requests\":{requests},\"fetches\":{fetches}}}",
                    std::thread::current().id(),
                    gc.gc_heap_capacity(),
                    gc.gc_heap.allocated_bytes(),
                    gc.last_post_gc_allocated_bytes.unwrap_or(0)
                );
                if event == "gc" && std::env::var_os("OFFSCRIPT_HTTP_GC_CENSUS").is_some() {
                    if let Ok(rows) = gc.gc_heap.object_statistics() {
                        let rows = rows
                            .iter()
                            .map(|(ty, n, b)| format!("[{ty},{n},{b}]"))
                            .collect::<Vec<_>>()
                            .join(",");
                        std::eprintln!(
                            "OFFSCRIPT_GC_CENSUS {{\"thread\":\"{:?}\",\"live\":{},\"requests\":{requests},\"fetches\":{fetches},\"types\":[{rows}]}}",
                            std::thread::current().id(),
                            gc.gc_heap.allocated_bytes()
                        );
                    }
                }
            }
        }
        let _ = (event, requested, old_capacity);
    }

    async fn do_gc(&mut self, asyncness: Asyncness) -> Result<()> {
        debug_assert_eq!(*self.vm_store_context.non_collecting_depth.get_mut(), 0,
            "collection reached from a non-safepoint callee");
        // If the GC heap hasn't been initialized, there is nothing to collect.
        if self.gc_store.is_none() {
            return Ok(());
        }
        let diagnostic_before = self
            .gc_data
            .diagnostics
            .as_ref()
            .map(|_| self.gc_store.as_ref().unwrap().gc_heap.allocated_bytes() as u64);
        #[cfg(feature = "std")]
        let diagnostic_start = diagnostic_before.map(|_| std::time::Instant::now());

        if log::log_enabled!(log::Level::Trace) {
            let gc_store = self.gc_store.as_ref().unwrap();
            let capacity = gc_store.gc_heap_capacity();
            let live_set_size = gc_store.last_post_gc_allocated_bytes.unwrap_or(0);
            let utilization = live_set_size as f64 / capacity as f64 * 100.0;
            log::trace!(
                "============ Begin GC ===========\n\
                 \t          GC heap capacity = {capacity:#010x} bytes\n\
                 \tlast post-GC live-set size = {live_set_size:#010x} bytes\n\
                 \t       GC heap utilization = {utilization:.02}%",
            );
        }

        // Staged weak tables are strong references until they are registered.
        #[cfg(feature = "gc-copying")]
        self.offscript_drain_weak_tables()?;

        // Caches are disposable, not owners. Clear their nullable references
        // and validity words before roots are traced. During a guaranteed minor
        // collection, old-space references (< young_start) cannot move or be
        // reclaimed, so only caches holding young references need clearing.
        let minor_young_start = self
            .gc_store
            .as_ref()
            .and_then(|gc| gc.gc_heap.minor_young_start());
        if !self.gc_data.cache_globals.is_empty() {
        let caches = core::mem::take(&mut self.gc_data.cache_globals);
        let result = (|| -> Result<()> {
            for (&id, globals) in &caches {
                if let Some(young_start) = minor_young_start {
                    let instance = self.instance(id);
                    // SAFETY: registration validated that a global without a
                    // reset value holds a nullable GC reference, and instance
                    // release unregisters the group before slot reuse.
                    let any_young = globals.iter().any(|&(index, reset)| unsafe {
                        reset.is_none()
                            && instance
                                .global_ptr(index)
                                .as_ref()
                                .as_gc_ref()
                                .is_some_and(|r| !r.is_i31() && r.as_raw_u32() >= young_start)
                    });
                    if !any_young {
                        continue;
                    }
                }
                // A group is cleared as a whole: a validity word must not
                // outlive a reference it describes.
                for &(index, reset) in globals {
                    // SAFETY: as above; the store is borrowed exclusively and
                    // no other reference to the definition exists.
                    unsafe {
                        let definition = self.instance(id).global_ptr(index).as_mut();
                        match reset {
                            Some(value) => *definition.as_i32_mut() = value,
                            None if definition.as_gc_ref().is_none() => {}
                            None => definition.write_gc_ref(self, None)?,
                        }
                    }
                }
            }
            Ok(())
        })();
        self.gc_data.cache_globals = caches;
        result?;
        }
        if !self.gc_data.cache_arrays.is_empty() {
        let arrays=core::mem::take(&mut self.gc_data.cache_arrays);
        let result=(||->Result<()>{
            for (&id,globals) in &arrays {for (index,layout,epoch) in globals {
                let cleared = crate::Global::new_instance(self,id,*index).offscript_clear_cache_array(self,layout,minor_young_start)?;
                if cleared {
                    if let Some(epoch)=epoch {crate::Global::new_instance(self,id,*epoch).offscript_bump_cache_epoch(self);}
                }
            }}
            Ok(())
        })();
        self.gc_data.cache_arrays=arrays;
        result?;
        }

        // Take the GC roots out of `self` so we can borrow it mutably but still
        // call mutable methods on `self`.
        let mut roots = core::mem::take(&mut self.gc_data.gc_roots_list);

        self.trace_roots(&mut roots, asyncness, minor_young_start).await;
        self.gc_store
            .as_mut()
            .unwrap()
            .gc(
                asyncness,
                unsafe { roots.iter() },
                &self.modules,
                &self.gc_data.gc_host_alloc_types,
                // TODO: Once `Config` has an optional `AsyncFn` field for
                // yielding to the current async runtime
                // (e.g. `tokio::task::yield_now`), use that if set; otherwise
                // fall back to the runtime-agnostic code.
                yield_now,
            )
            .await?;

        // Restore the GC roots for the next GC.
        roots.clear();
        self.gc_data.gc_roots_list = roots;
        // The collector may just have finalized abandoned reaction tokens.
        #[cfg(feature = "stack-switching")]
        self.trim_owned_continuations();
        if let Some(d) = &mut self.gc_data.diagnostics {
            let after = self.gc_store.as_ref().unwrap().gc_heap.allocated_bytes() as u64;
            d.collections += 1;
            d.last_before_bytes = diagnostic_before.unwrap();
            d.reclaimed_bytes += d.last_before_bytes.saturating_sub(after);
            d.peak_after_bytes = d.peak_after_bytes.max(after);
            d.surviving_bytes += after;
            #[cfg(feature = "std")]
            {
                let ns = diagnostic_start.unwrap().elapsed().as_nanos() as u64;
                d.collection_ns += ns;
                d.max_collection_ns = d.max_collection_ns.max(ns);
            }
        }

        if log::log_enabled!(log::Level::Trace) {
            let gc_store = self.gc_store.as_ref().unwrap();
            let capacity = gc_store.gc_heap_capacity();
            let live_set_size = gc_store.last_post_gc_allocated_bytes.unwrap_or(0);
            let utilization = live_set_size as f64 / capacity as f64 * 100.0;
            log::trace!(
                "============ End GC ===========\n\
                 \t     GC heap capacity = {capacity:#010x} bytes\n\
                 \tpost-GC live-set size = {live_set_size:#010x} bytes\n\
                 \t  GC heap utilization = {utilization:.02}%",
            );
        }
        self.trace_gc_event("gc", 0, self.gc_heap_capacity());
        Ok(())
    }

    /// `minor_young_start` is the start of the nursery when the collection to
    /// come is certain to be a minor one, which neither moves nor reclaims
    /// anything below it.
    async fn trace_roots(
        &mut self,
        gc_roots_list: &mut GcRootsList,
        asyncness: Asyncness,
        minor_young_start: Option<u32>,
    ) {
        log::trace!("Begin trace GC roots");

        // We shouldn't have any leftover, stale GC roots.
        assert!(gc_roots_list.is_empty());

        self.trace_wasm_stack_roots(gc_roots_list);
        if asyncness != Asyncness::No {
            self.yield_now().await;
        }

        #[cfg(feature = "stack-switching")]
        {
            self.trace_wasm_continuation_roots(gc_roots_list);
            if asyncness != Asyncness::No {
                self.yield_now().await;
            }
        }

        self.trace_vmctx_roots(gc_roots_list, minor_young_start.unwrap_or(0));
        if asyncness != Asyncness::No {
            self.yield_now().await;
        }

        self.trace_instance_roots(gc_roots_list);
        if asyncness != Asyncness::No {
            self.yield_now().await;
        }

        self.trace_user_roots(gc_roots_list);
        if asyncness != Asyncness::No {
            self.yield_now().await;
        }

        self.trace_pending_exception_roots(gc_roots_list);
        if let Some(weak_refs) = self.gc_store.as_mut().and_then(|gc| gc.weak_refs.as_mut()) {
            weak_refs.trace_kept(gc_roots_list);
        }

        #[cfg(feature = "gc-copying")]
        if let Some(tables) = self.gc_store.as_mut().and_then(|gc| gc.ephemerons.as_deref_mut()) {
            tables.trace_empty(gc_roots_list);
        }

        log::trace!("End trace GC roots")
    }

    pub(crate) fn trace_wasm_stack_frame(
        modules: &ModuleRegistry,
        gc_roots_list: &mut GcRootsList,
        frame: Frame,
    ) {
        let pc = frame.pc();
        debug_assert!(pc != 0, "we should always get a valid PC for Wasm frames");

        let fp = frame.fp() as *mut usize;
        debug_assert!(
            !fp.is_null(),
            "we should always get a valid frame pointer for Wasm frames"
        );

        let (store_code, offset) = modules
            .store_code_by_pc(pc)
            .expect("should have store code for Wasm frame");
        let offset = u32::try_from(offset).unwrap();

        let stack_map =
            wasmtime_environ::StackMap::lookup(offset, store_code.code_memory().stack_map_data());

        if let Some(stack_map) = stack_map {
            log::trace!(
                "We have a stack map that maps {} bytes in this Wasm frame",
                stack_map.frame_size()
            );

            let sp = unsafe { stack_map.sp(fp) };
            for stack_slot in unsafe { stack_map.live_gc_refs(sp) } {
                unsafe {
                    Self::trace_wasm_stack_slot(gc_roots_list, stack_slot);
                }
            }
        }

        #[cfg(feature = "debug")]
        if let Some(frame_table) = store_code.code_memory().frame_table() {
            for stack_slot in crate::debug::gc_refs_in_frame(frame_table, offset, fp) {
                unsafe {
                    Self::trace_wasm_stack_slot(gc_roots_list, stack_slot);
                }
            }
        }
    }

    unsafe fn trace_wasm_stack_slot(gc_roots_list: &mut GcRootsList, stack_slot: *mut u32) {
        let raw: u32 = unsafe { core::ptr::read(stack_slot) };
        log::trace!("Stack slot @ {stack_slot:p} = {raw:#x}");

        let gc_ref = vm::VMGcRef::from_raw_u32(raw);
        if gc_ref.is_some() {
            unsafe {
                gc_roots_list
                    .add_wasm_stack_root(SendSyncPtr::new(NonNull::new(stack_slot).unwrap()));
            }
        }
    }

    fn trace_wasm_stack_roots(&mut self, gc_roots_list: &mut GcRootsList) {
        log::trace!("Begin trace GC roots :: Wasm stack");

        Backtrace::trace(self, |frame| {
            Self::trace_wasm_stack_frame(self.modules(), gc_roots_list, frame);
            core::ops::ControlFlow::Continue(())
        });

        #[cfg(feature = "component-model-async")]
        if self.concurrency_support() {
            let unwind = self.unwinder();
            let StoreOpaque {
                modules,
                store_data,
                ..
            } = self;
            store_data
                .components
                .task_state_mut()
                .concurrent_state_mut()
                .trace_fiber_roots(modules, unwind, gc_roots_list);
        }

        log::trace!("End trace GC roots :: Wasm stack");
    }

    #[cfg(feature = "stack-switching")]
    pub(crate) fn suspended_continuation_gc_slots(&self, at: usize) -> Result<alloc::boxed::Box<[SendSyncPtr<u32>]>> {
        use crate::vm::VMStackState;
        let cont = &self.continuations[at];
        ensure!(cont.common_stack_information.state == VMStackState::Suspended,
            "continuation is not suspended");
        let mut list = GcRootsList::default();
        let payload = &cont.values.buffer;
        if let Some(types) = cont.values.gc_ref_data {
            let data = payload.data.context("missing continuation payload")?;
            for index in 0..payload.length as usize {
                // SAFETY: the private adapter's live payload comes from the
                // validated suspend tag and is bounded by its result arity.
                unsafe {
                    if types.as_ptr().add(index).read() == wasmtime_environ::CONTINUATION_PAYLOAD_GC_REF {
                        Self::trace_wasm_stack_slot(&mut list, data.as_ptr().add(index).cast());
                    }
                }
            }
        }
        const MAX_ROOTS: usize = 16 * 1024;
        Backtrace::trace_suspended_continuation(self, cont, |frame| {
            Self::trace_wasm_stack_frame(self.modules(), &mut list, frame);
            if list.len() > MAX_ROOTS {
                core::ops::ControlFlow::Break(())
            } else {
                core::ops::ControlFlow::Continue(())
            }
        });
        ensure!(list.len() <= MAX_ROOTS, "suspended continuation root limit exceeded");
        list.into_stack_slots()
    }

    #[cfg(feature = "stack-switching")]
    fn trace_wasm_continuation_roots(&mut self, gc_roots_list: &mut GcRootsList) {
        use crate::vm::{VMPayloads, VMStackState, ValRaw};

        unsafe fn trace_payload_roots(gc_roots_list: &mut GcRootsList, payloads: &VMPayloads) {
            let gc_ref_data = payloads.gc_ref_data;
            let payloads = &payloads.buffer;
            assert!(payloads.length <= payloads.capacity);
            let Some(gc_ref_data) = gc_ref_data else {
                return;
            };
            let gc_ref_data = gc_ref_data.as_ptr();
            let data = payloads
                .data
                .expect("payload GC metadata requires an allocated payload buffer")
                .as_ptr();

            for index in 0..usize::try_from(payloads.length).unwrap() {
                let marker = unsafe { gc_ref_data.add(index).read() };
                if marker == wasmtime_environ::CONTINUATION_PAYLOAD_GC_REF {
                    let slot = unsafe { data.cast::<ValRaw>().add(index).cast::<u32>() };
                    unsafe {
                        StoreOpaque::trace_wasm_stack_slot(gc_roots_list, slot);
                    }
                }
            }
        }

        log::trace!("Begin trace GC roots :: continuations");

        for continuation in &self.continuations {
            let state = continuation.common_stack_information.state;

            match state {
                VMStackState::Suspended => {
                    unsafe {
                        trace_payload_roots(gc_roots_list, &continuation.values);
                    }
                    Backtrace::trace_suspended_continuation(self, continuation.deref(), |frame| {
                        Self::trace_wasm_stack_frame(self.modules(), gc_roots_list, frame);
                        core::ops::ControlFlow::Continue(())
                    });
                }
                VMStackState::Running => {
                    // Handled by `trace_wasm_stack_roots`.
                }
                VMStackState::Parent => {
                    // We don't know whether our child is suspended or running, but in
                    // either case things should be handled correctly when traversing
                    // further along in the chain, nothing required at this point.
                }
                VMStackState::Fresh => unsafe {
                    trace_payload_roots(gc_roots_list, &continuation.args);
                },
                VMStackState::Returned | VMStackState::Trapped => {
                    // Terminal continuations have no live GC values.
                }
            }
        }

        log::trace!("End trace GC roots :: continuations");
    }

    /// References below `start` are left out.
    fn trace_vmctx_roots(&mut self, gc_roots_list: &mut GcRootsList, start: u32) {
        log::trace!("Begin trace GC roots :: vmctx");
        // SAFETY: the collection has exclusive access to the Store. The
        // iterator only borrows the index, and yields each definition once.
        self.for_each_traced_global(|definition| unsafe {
            let Some(gc_ref) = (*definition.as_ptr()).as_gc_ref_mut() else {
                return;
            };
            if !gc_ref.is_i31() && gc_ref.as_raw_u32() >= start {
                gc_roots_list.add_vmgcref_root(gc_ref.into(), "Wasm global");
            }
        });
        self.for_each_table(|store, table| table.trace_roots(store, gc_roots_list));
        log::trace!("End trace GC roots :: vmctx");
    }

    fn trace_instance_roots(&mut self, gc_roots_list: &mut GcRootsList) {
        log::trace!("Begin trace GC roots :: instance");
        for (_id, instance) in &mut self.instances {
            // SAFETY: the instance's GC roots will remain valid for the
            // duration of this GC cycle.
            unsafe {
                instance
                    .handle
                    .get_mut()
                    .trace_element_segment_roots(gc_roots_list);
            }
        }
        log::trace!("End trace GC roots :: instance");
    }

    fn trace_user_roots(&mut self, gc_roots_list: &mut GcRootsList) {
        log::trace!("Begin trace GC roots :: user");
        self.gc_data.gc_roots.trace_roots(gc_roots_list);
        log::trace!("End trace GC roots :: user");
    }

    fn trace_pending_exception_roots(&mut self, gc_roots_list: &mut GcRootsList) {
        log::trace!("Begin trace GC roots :: pending exception");
        if let Some(pending_exception) = self.gc_data.pending_exception.as_mut() {
            unsafe {
                gc_roots_list.add_vmgcref_root(pending_exception.into(), "Pending exception");
            }
        }
        log::trace!("End trace GC roots :: pending exception");
    }

    /// Insert a host-allocated GC type into this store.
    ///
    /// This makes it suitable for the embedder to allocate instances of this
    /// type in this store, and we don't have to worry about the type being
    /// reclaimed (since it is possible that none of the Wasm modules in this
    /// store are holding it alive).
    ///
    /// # Panics
    ///
    /// Panics if `ty` was not registered with this store's engine. The types
    /// here are keyed by their `VMSharedTypeIndex`, which only means anything
    /// within the engine that assigned it.
    pub(crate) fn insert_gc_host_alloc_type(&mut self, ty: RegisteredType) {
        assert!(
            Engine::same(self.engine(), ty.engine()),
            "type used with wrong engine"
        );
        let trace_info = ty.layout().map(TraceInfo::new);
        self.gc_data
            .gc_host_alloc_types
            .insert(ty.index(), (ty, trace_info));
    }

    /// Offscript: keep the type `index` registered, with its tracing
    /// information, for the rest of this store's life, as a module's types
    /// are while the module is registered (`release_instances`).
    pub(crate) fn offscript_root_type(&mut self, index: wasmtime_environ::VMSharedTypeIndex) -> Result<()> {
        if self.gc_data.gc_host_alloc_types.contains_key(&index) {
            return Ok(());
        }
        let ty = RegisteredType::try_root(self.engine(), index)
            .context("released module's type is not registered")?;
        self.insert_gc_host_alloc_type(ty);
        Ok(())
    }

    /// Performs a lazy allocation of the `GcStore` within this store, returning
    /// the previous allocation if it's already present.
    ///
    /// This method will, if necessary, allocate a new `GcStore` -- linear
    /// memory and all. This is a blocking operation due to
    /// `ResourceLimiterAsync` which means that this should only be executed
    /// in a fiber context at this time.
    #[inline]
    pub(crate) async fn ensure_gc_store(
        &mut self,
        limiter: Option<&mut StoreResourceLimiter<'_>>,
    ) -> Result<&mut GcStore> {
        if self.gc_store.is_some() {
            return Ok(self.gc_store.as_mut().unwrap());
        }
        self.allocate_gc_store(limiter).await
    }

    #[inline(never)]
    async fn allocate_gc_store(
        &mut self,
        limiter: Option<&mut StoreResourceLimiter<'_>>,
    ) -> Result<&mut GcStore> {
        log::trace!("allocating GC heap for store {:?}", self.id());

        assert!(self.gc_store.is_none());
        assert_eq!(
            self.vm_store_context.gc_heap.get_mut().base.as_non_null(),
            NonNull::dangling(),
        );
        assert_eq!(self.vm_store_context.gc_heap.get_mut().current_length(), 0);

        let engine = self.engine();
        let mem_ty = engine.tunables().gc_heap_memory_type();
        ensure!(
            engine.features().gc_types(),
            "cannot allocate a GC store when GC is disabled at configuration time"
        );
        let gc_runtime = engine
            .gc_runtime()
            .context("no GC runtime: GC disabled at compile time or configuration time")?;

        // First, allocate the memory that will be our GC heap's storage.
        let mut request = InstanceAllocationRequest {
            id: InstanceId::reserved_value(),
            runtime_info: engine.empty_module_runtime_info(),
            imports: vm::Imports::default(),
            store: self,
            limiter,
        };

        let (mem_alloc_index, mem) = engine
            .allocator()
            .allocate_memory(
                &mut request,
                &mem_ty,
                None,
                wasmtime_environ::MemoryKind::GcHeap,
            )
            .await?;

        // Then, allocate the actual GC heap, passing in that memory
        // storage.
        let (index, mut heap) =
            match engine
                .allocator()
                .allocate_gc_heap(engine, &**gc_runtime, mem_alloc_index)
            {
                Ok(pair) => pair,
                Err(e) => unsafe {
                    engine
                        .allocator()
                        .deallocate_memory(None, mem_alloc_index, mem);
                    return Err(e);
                },
            };
        heap.attach(mem);
        heap.set_tail_collections(self.gc_data.tail_collections);
        if let Some(nursery_bytes) = self.gc_data.nursery_size_override {
            heap.set_nursery_size_override(Some(nursery_bytes));
        }

        let gc_store = GcStore::new(index, heap, engine.tunables().gc_zeal_alloc_counter);
        let segment = engine.tunables().gc_heap_segment;
        *self.vm_store_context.gc_heap.get_mut() = gc_store.vmmemory_definition();
        if segment {
            let base = self.vm_store_context.gc_heap.get_mut().base.as_ptr() as usize;
            // The limit is set exactly while Wasm runs in this store.
            let running = *self.vm_store_context.stack_limit.get_mut() != usize::MAX;
            // SAFETY: `Config` leaves the tunable on only if it is supported.
            unsafe { crate::offscript::segment::heap_created(base, running) }
        }
        Ok(self.gc_store.insert(gc_store))
    }

    /// Tests whether there is a pending exception.
    pub fn has_pending_exception(&self) -> bool {
        self.gc_data.pending_exception.is_some()
    }

    #[inline]
    pub(crate) fn gc_roots(&self) -> &RootSet {
        &self.gc_data.gc_roots
    }

    #[inline]
    pub(crate) fn gc_roots_mut(&mut self) -> &mut RootSet {
        &mut self.gc_data.gc_roots
    }

    #[inline]
    pub(crate) fn enter_gc_lifo_scope(&self) -> usize {
        self.gc_data.gc_roots.enter_lifo_scope()
    }

    #[inline]
    pub(crate) fn exit_gc_lifo_scope(&mut self, scope: usize) {
        self.gc_data
            .gc_roots
            .exit_lifo_scope(self.gc_store.as_mut(), scope);
    }

    /// Is type `sub` a subtype of `sup`?
    ///
    /// Equivalent to `self.engine().signatures().is_subtype(sub, sup)` but
    /// caches results store-locally to avoid contention on the engine's type
    /// registry lock. See the documentation of the `subtype_check_cache` field
    /// for details.
    pub(crate) fn is_subtype_cached(
        &mut self,
        sub: wasmtime_environ::VMSharedTypeIndex,
        sup: wasmtime_environ::VMSharedTypeIndex,
    ) -> bool {
        const MAX_SIZE: usize = 1 << 16; // 64k entries

        let key = (u64::from(sub.as_u32()) << 32) | u64::from(sup.as_u32());
        let engine_answer = || self.engine.signatures().is_subtype(sub, sup);
        if self.gc_data.subtype_check_cache.len() < MAX_SIZE {
            *self
                .gc_data
                .subtype_check_cache
                .entry(key)
                .or_insert_with(engine_answer)
        } else {
            self.gc_data
                .subtype_check_cache
                .get(&key)
                .copied()
                .unwrap_or_else(engine_answer)
        }
    }
}

/// RAII type to temporarily disable the GC zeal allocation counter.
struct WithoutGcZealAllocCounter<'a> {
    store: &'a mut StoreOpaque,
    counter: Option<NonZeroU32>,
}

impl Deref for WithoutGcZealAllocCounter<'_> {
    type Target = StoreOpaque;

    fn deref(&self) -> &Self::Target {
        &self.store
    }
}

impl DerefMut for WithoutGcZealAllocCounter<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.store
    }
}

impl Drop for WithoutGcZealAllocCounter<'_> {
    fn drop(&mut self) {
        self.store.replace_gc_zeal_alloc_counter(self.counter);
    }
}

impl<'a> WithoutGcZealAllocCounter<'a> {
    pub fn new(store: &'a mut StoreOpaque) -> Self {
        let counter = store.replace_gc_zeal_alloc_counter(None);
        WithoutGcZealAllocCounter { store, counter }
    }
}

/// Given that we've hit a `GcHeapOutOfMemory` error, should we try freeing up
/// space by collecting first or by growing the GC heap first?
///
/// * `bytes_needed`: the number of bytes the mutator wants to allocate
///
/// * `gc_heap_capacity`: The current size of the GC heap.
///
/// * `last_gc_heap_usage`: The precise GC heap usage after the last collection.
#[track_caller]
fn should_collect_first(
    bytes_needed: u64,
    gc_heap_capacity: usize,
    last_gc_heap_usage: usize,
    target_percent: u8,
) -> bool {
    debug_assert!(last_gc_heap_usage <= gc_heap_capacity);

    // If we haven't allocated the GC heap yet, there's nothing to collect.
    //
    // Make sure to grow in this scenario even when the GC zeal infrastructure
    // passes `bytes_needed = 0`. This way our retry-after-gc logic doesn't
    // auto-fail on its second attempt, which would be bad because it doesn't
    // necessarily retry more than once.
    if gc_heap_capacity == 0 {
        return false;
    }

    // The GC zeal infrastructure will use `bytes_needed = 0` to trigger extra
    // collections.
    if bytes_needed == 0 {
        return true;
    }

    let Ok(bytes_needed) = usize::try_from(bytes_needed) else {
        // No point wasting time on collection if we will never be able to
        // satisfy the allocation.
        return false;
    };

    if bytes_needed > isize::MAX.cast_unsigned() {
        // Similarly, no allocation can be larger than `isize::MAX` in Rust (or
        // LLVM), so don't bother wasting time on collection if we will never be
        // able to satisfy the allocation.
        return false;
    }

    let Some(predicted_usage) = last_gc_heap_usage.checked_add(bytes_needed) else {
        // If we can't represent our predicted usage as a `usize`, we won't be
        // able to grow the GC heap to that size, so try collecting first to
        // free up space.
        return true;
    };

    // Common case: to balance collection frequency (and its time overhead) with
    // GC heap growth (and its space overhead), only prefer growing first if the
    // predicted GC heap utilization exceeds the configured target.
    let target = gc_heap_capacity / 100 * usize::from(target_percent)
        + (gc_heap_capacity % 100) * usize::from(target_percent) / 100;
    predicted_usage < target
}

#[cfg(test)]
mod live_policy_tests {
    use super::LivePolicy;

    const MIB: usize = 1 << 20;

    fn policy(max_capacity: usize) -> LivePolicy {
        LivePolicy {
            small_ratio_percent: 300,
            small_live: 8 * MIB,
            large_ratio_percent: 150,
            large_live: 128 * MIB,
            max_capacity,
        }
    }

    #[test]
    fn ratio_falls_with_the_log_of_the_live_set() {
        let p = policy(0);
        assert_eq!(p.ratio_percent(MIB), 300);
        assert_eq!(p.ratio_percent(8 * MIB), 300);
        assert_eq!(p.ratio_percent(32 * MIB), 225);
        assert_eq!(p.ratio_percent(128 * MIB), 150);
        assert_eq!(p.ratio_percent(1024 * MIB), 150);
        assert_eq!(p.target(MIB, 2 * MIB), 6 * MIB as u64);
    }

    #[test]
    fn collects_while_half_the_headroom_remains_or_at_the_cap() {
        let p = policy(0);
        // Live 1 MiB needs 2 MiB; half the 200% headroom makes 4 MiB enough,
        // plus the allocation with its reserve (8 KiB for 4 KiB).
        assert!(p.collect_first(4096, 8192, 4 * MIB + 8193, MIB, 2 * MIB));
        assert!(!p.collect_first(4096, 8192, 4 * MIB + 8192, MIB, 2 * MIB));
        assert!(!p.collect_first(4096, 8192, 0, 0, 0));
        assert!(p.collect_first(0, 0, MIB, 0, 0));
        assert!(policy(4 * MIB).collect_first(4096, 8192, 4 * MIB, MIB, 2 * MIB));
    }
}

#[cfg(test)]
mod tests {
    fn should_collect_first(bytes: u64, capacity: usize, live: usize) -> bool {
        super::should_collect_first(bytes, capacity, live, 50)
    }
    use crate::{AsContextMut, Config, Engine, ExternRef, Result, Store};

    #[test]
    fn test_should_collect_first() {
        // No GC heap yet special case.
        for bytes_needed in 0..256 {
            assert_eq!(should_collect_first(bytes_needed, 0, 0), false);
        }

        // GC zeal special case.
        for cap in 1..256 {
            for usage in 0..=cap {
                assert_eq!(should_collect_first(0, cap, usage), true);
            }
        }

        let max_alloc_usize = isize::MAX.cast_unsigned();
        let max_alloc_u64 = u64::try_from(max_alloc_usize).unwrap();

        // Allocation size larger than `isize::MAX` --> will never succeed, do
        // not bother collecting.
        assert_eq!(
            should_collect_first(max_alloc_u64 + 1, max_alloc_usize, 0),
            false,
        );

        // Predicted usage overflow --> growth will likely fail, collect first.
        assert_eq!(should_collect_first(1, usize::MAX, usize::MAX), true);

        // Common case: predicted usage is low --> we likely have more than
        // enough space already, so collect first.
        assert_eq!(should_collect_first(16, 1024, 64), true);

        // Common case: predicted usage is high --> plausible we may not have
        // enough space, and we want to amortize the cost of collections, so
        // grow first.
        assert_eq!(should_collect_first(16, 1024, 512), false);
    }

    #[test]
    fn gc_heap_initial_size() -> Result<()> {
        let mut config = Config::new();
        config.gc_heap_initial_size(1 << 20);
        let engine = Engine::new(&config)?;
        let mut store = Store::new(&engine, ());
        ExternRef::new(&mut store, 1)?;

        let gc_store = store.as_context_mut().0.unwrap_gc_store();
        assert_eq!(gc_store.gc_heap_capacity(), 1 << 20);
        Ok(())
    }
}

impl StoreOpaque {
    pub(crate) fn offscript_instance_retention_statistics(&self) -> crate::offscript::InstanceRetentionStatistics {
        use alloc::collections::BTreeSet;
        let mut result=crate::offscript::InstanceRetentionStatistics::default();
        result.host_globals=self.host_globals.len();
        result.host_reference_globals=self.host_reference_globals.len();
        self.for_each_reference_global(|_| result.reference_global_scan_candidates += 1);
        result.host_global_bytes=result.host_globals*core::mem::size_of::<crate::trampoline::VMHostGlobalContext>();
        let mut images=BTreeSet::new();
        for (_,instance) in &self.instances {
            let crate::store::StoreInstanceKind::Real{module_id}=instance.kind else {continue};
            result.instances+=1;
            result.private_i32_imports += instance.private_i32_imports.as_ref()
                .map_or(0, |imports| imports.get().len());
            result.instance_allocation_bytes+=instance.handle.get().offscript_allocation_bytes();
            if let Some(module)=self.modules.module_by_id(module_id) {
                let image=module.image_range();
                if images.insert(image.start as usize) {
                    result.native_image_bytes+=image.end as usize-image.start as usize;
                    if let Some(code)=self.modules.store_code(module.engine_code()) {result.native_text_bytes+=code.text().len();}
                }
            }
        }
        result.cache_groups=self.gc_data.cache_globals.len();
        for entries in self.gc_data.cache_globals.values() {
            result.cache_entries+=entries.len();
            result.cache_entry_capacity_bytes+=entries.capacity()*core::mem::size_of::<(wasmtime_environ::DefinedGlobalIndex,Option<i32>)>();
        }
        result
    }

    pub(crate) fn offscript_register_gc_cache_globals(&mut self, instance: crate::Instance,
        globals: &[(u32, Option<i32>)]) -> Result<()> {
        use wasmtime_environ::{DefinedGlobalIndex, GlobalIndex};
        instance.id.assert_belongs_to(self.id());
        let id=instance.id.instance();
        let mut entries=Vec::with_capacity(globals.len());
        for &(index, reset) in globals {
            let index=self.instance(id).env_module().defined_global_index(GlobalIndex::from_u32(index))
                .ok_or_else(||crate::format_err!("cache must be a defined global"))?;
            let global=crate::Global::new_instance(self,id,index);
            let ty=global._ty(self);
            ensure!(ty.mutability().is_var(),"cache global must be mutable");
            match reset {
                None=>ensure!(matches!(ty.content(),crate::ValType::Ref(r) if r.is_nullable() && r.heap_type().top()==crate::HeapTopType::Any),"cache must be a nullable GC reference"),
                Some(_)=>ensure!(matches!(ty.content(),crate::ValType::I32),"cache validity must be i32"),
            }
            entries.push((DefinedGlobalIndex::from_u32(index.as_u32()),reset));
        }
        if !entries.is_empty() {
            let group=self.gc_data.cache_globals.entry(id).or_default();group.extend(entries);
            group.sort_unstable_by_key(|(index,_)|index.as_u32());group.dedup_by_key(|(index,_)|index.as_u32());
        }
        Ok(())
    }
    pub(crate) fn offscript_register_struct_gc_caches(&mut self,instance:crate::Instance,ty:&crate::StructType)->Result<usize> {
        use wasmtime_environ::DefinedGlobalIndex;
        instance.id.assert_belongs_to(self.id());let id=instance.id.instance();let mut globals=Vec::new();
        for index in 0..self.instance(id).env_module().num_defined_globals() {
            let index=DefinedGlobalIndex::from_u32(index as u32);
            let global=crate::Global::new_instance(self,id,index);let global_ty=global._ty(self);
            if global_ty.mutability().is_var() && matches!(global_ty.content(),crate::ValType::Ref(r)if r.is_nullable() && matches!(r.heap_type(),crate::HeapType::ConcreteStruct(s)if crate::StructType::eq(s,ty))) {
                globals.push((self.instance(id).env_module().global_index(index).as_u32(),None));
            }
        }
        let count=globals.len();self.offscript_register_gc_cache_globals(instance,&globals)?;Ok(count)
    }

    pub(crate) fn offscript_register_gc_cache_arrays(&mut self,instance:crate::Instance,names:&[(&str,Option<&str>)])->Result<()> {
        use wasmtime_environ::EntityIndex;
        instance.id.assert_belongs_to(self.id());let id=instance.id.instance();
        let mut entries=Vec::new();
        for &(name,epoch_name) in names {
            let env=self.instance(id).env_module();
            let index=env.strings.get_atom(name).and_then(|name|env.exports.get(&name)).and_then(|entity|match entity {EntityIndex::Global(index)=>Some(*index),_=>None})
                .and_then(|index|env.defined_global_index(index)).ok_or_else(||crate::format_err!("cache array must be an owned exported global"))?;
            let ty=crate::Global::new_instance(self,id,index)._ty(self);
            let crate::ValType::Ref(reference)=ty.content()else{crate::bail!("cache array global must be reference")};
            let crate::HeapType::ConcreteArray(array)=reference.heap_type()else{crate::bail!("cache array global must have concrete array type")};
            ensure!(array.mutability().is_var(),"cache array must be mutable");
            ensure!(matches!(array.element_type(),crate::StorageType::ValType(crate::ValType::Ref(r))if r.is_nullable()&&r.heap_type().top()==crate::HeapTopType::Any),"cache array must contain nullable GC references");
            let layout=self.engine().signatures().layout(array.type_index()).ok_or_else(||crate::format_err!("cache array layout"))?.unwrap_array().clone();
            let epoch=if let Some(name)=epoch_name {
                let env=self.instance(id).env_module();
                let index=env.strings.get_atom(name).and_then(|name|env.exports.get(&name)).and_then(|entity|match entity{EntityIndex::Global(index)=>Some(*index),_=>None}).and_then(|index|env.defined_global_index(index)).ok_or_else(||crate::format_err!("cache epoch must be an owned exported global"))?;
                let ty=crate::Global::new_instance(self,id,index)._ty(self);
                ensure!(ty.mutability().is_var()&&matches!(ty.content(),crate::ValType::I32),"cache epoch must be mutable i32");Some(index)
            }else{None};
            entries.push((index,layout,epoch));
        }
        if !entries.is_empty(){let group=self.gc_data.cache_arrays.entry(id).or_default();for entry in entries {if !group.iter().any(|(index,_,_)|*index==entry.0){group.push(entry);}}}
        Ok(())
    }

    pub(crate) fn offscript_unregister_gc_cache_globals(&mut self, id: InstanceId) -> Result<()> {
        // The staged tables can outlive the instance.
        #[cfg(feature = "gc-copying")]
        {
            self.offscript_drain_weak_tables()?;
            self.gc_data.weak_staging.retain(|(instance, _)| *instance != id);
        }
        self.gc_data.cache_globals.remove(&id);
        self.gc_data.cache_arrays.remove(&id);
        Ok(())
    }

    /// Called when `instance` published a weak table through the host, which
    /// is how it learns that it may stage the next ones: the count it exports
    /// turns from negative to zero. An instance without both exports, or with
    /// others than expected, keeps publishing each table.
    #[cfg(feature = "gc-copying")]
    pub(crate) fn offscript_stage_weak_tables(&mut self, instance: crate::Instance) -> Result<()> {
        instance.id.assert_belongs_to(self.id());
        let id = instance.id.instance();
        if let Some((_, staging)) = self.gc_data.weak_staging.iter().find(|(known, _)| *known == id) {
            return if staging.is_some() { self.offscript_drain_weak_tables() } else { Ok(()) };
        }
        let staging = self.offscript_weak_staging_globals(id);
        self.gc_data.weak_staging.try_reserve(1)?;
        self.gc_data.weak_staging.push((id, staging));
        if let (Some(staging), Some(tables)) = (
            staging,
            self.gc_store.as_mut().and_then(|gc| gc.ephemerons.as_deref_mut()),
        ) {
            tables.staged = true;
            // SAFETY: the lookup validated a mutable i32 global of this live
            // instance, and the store is borrowed exclusively.
            unsafe {
                let count = self.instance(id).global_ptr(staging.count).as_mut().as_i32_mut();
                *count = (*count).max(0);
            }
        }
        self.offscript_drain_weak_tables()
    }

    #[cfg(feature = "gc-copying")]
    fn offscript_weak_staging_globals(&self, id: InstanceId) -> Option<WeakStaging> {
        use wasmtime_environ::EntityIndex;
        let array_ty = self.gc_store.as_ref()?.ephemerons.as_ref()?.array_ty;
        let find = |name: &str| {
            let env = self.instance(id).env_module();
            let EntityIndex::Global(index) = *env.exports.get(&env.strings.get_atom(name)?)? else {
                return None;
            };
            let index = env.defined_global_index(index)?;
            Some((index, crate::Global::new_instance(self, id, index)._ty(self)))
        };
        let (pending, ty) = find("global/fs_weak_pending")?;
        let (count, count_ty) = find("global/fs_weak_pending_count")?;
        let array = match ty.content() {
            crate::ValType::Ref(r) => match r.heap_type() {
                crate::HeapType::ConcreteArray(array) => array.type_index(),
                _ => return None,
            },
            _ => return None,
        };
        (array == array_ty
            && ty.mutability().is_var()
            && count_ty.mutability().is_var()
            && matches!(count_ty.content(), crate::ValType::I32))
        .then_some(WeakStaging { pending, count })
    }

    /// Register the weak tables the guest staged since the last collection.
    #[cfg(feature = "gc-copying")]
    fn offscript_drain_weak_tables(&mut self) -> Result<()> {
        for at in 0..self.gc_data.weak_staging.len() {
            let (id, Some(staging)) = self.gc_data.weak_staging[at] else {
                continue;
            };
            // SAFETY: the globals were validated for this instance, which is
            // removed from the list when it is released. The store is
            // borrowed exclusively.
            let (pending, cells) = unsafe {
                let instance = self.instance(id);
                let count = instance.global_ptr(staging.count).as_mut().as_i32_mut();
                if *count <= 0 {
                    continue;
                }
                let pending = instance.global_ptr(staging.pending).as_ref().as_gc_ref().map(|r| r.as_raw_u32());
                (pending, core::mem::take(count).unsigned_abs())
            };
            let gc = self.require_gc_store_mut()?;
            let (Some(pending), Some(tables)) = (pending, gc.ephemerons.as_mut()) else {
                bail!("staged weak tables without a registry");
            };
            tables.drain(&mut *gc.gc_heap, pending, cells)?;
        }
        Ok(())
    }

    pub(crate) fn offscript_retaining_paths(&mut self, target: u32,
        names: &[(crate::Module, Vec<String>)]) -> Result<Vec<String>> {
        use crate::offscript::PathEdge;
        Ok(self.offscript_path_snapshot(target, names, false)?.into_iter().map(|path| {
            let mut parts = Vec::with_capacity(path.len()+1);
            let mut previous = None;
            let mut last = 0;
            for (at, ty, edge) in path {
                parts.push(match edge {
                    PathEdge::Root(label, ..) => label,
                    PathEdge::Field(i) => alloc::format!("type {}.field[{i}]", previous.unwrap()),
                    PathEdge::Element(i) => alloc::format!("type {}.element[{i}]", previous.unwrap()),
                    PathEdge::Private(label) => label.into(),
                });
                previous = ty;
                last = at;
            }
            parts.push(alloc::format!("type {target} @ {last:#x}"));
            parts.join(" -> ")
        }).collect())
    }

    pub(crate) fn offscript_path_snapshot(&mut self, target: u32,
        names: &[(crate::Module, Vec<String>)], identify_host_slots: bool
    ) -> Result<Vec<Vec<(u32, Option<u32>, crate::offscript::PathEdge)>>> {
        use crate::offscript::PathEdge;
        use alloc::{collections::{BTreeMap, VecDeque}, format};
        use wasmtime_environ::{DefinedGlobalIndex, EntityIndex, GcLayout};
        self.trim_gc_liveness_flags(true);
        // Snapshot exactly the collector's root sources without rooting anything
        // new, executing guest code, allocating in its heap or moving objects.
        let mut roots = Vec::new();
        let host = identify_host_slots.then(|| self.gc_roots().diagnostic_indices(self.id()));
        let mut take = |list: &mut GcRootsList, label: &str, global: Option<(u32,u32)>| -> Result<()> {
            for (i, root) in unsafe { list.iter() }.enumerate() {
                let slot = if label == "host root" { host.as_ref().and_then(|ids| ids.get(i)).copied() } else { None };
                roots.push((root.get()?.as_raw_u32(), PathEdge::Root(format!("{label}[{i}]"), global, slot)));
            }
            list.clear(); Ok(())
        };
        let mut list = GcRootsList::default();
        self.trace_wasm_stack_roots(&mut list); take(&mut list,"Wasm stack",None)?;
        #[cfg(feature = "stack-switching")]
        { self.trace_wasm_continuation_roots(&mut list); take(&mut list,"continuation stack/payload",None)?; }
        self.trace_user_roots(&mut list); take(&mut list,"host root",None)?;
        if let Some(weak_refs) = self.gc_store.as_mut().and_then(|gc| gc.weak_refs.as_mut()) {
            weak_refs.trace_kept(&mut list);
            take(&mut list,"WeakRef kept object",None)?;
        }
        #[cfg(feature = "gc-copying")]
        if let Some(tables) = self.gc_store.as_mut().and_then(|gc| gc.ephemerons.as_deref_mut()) {
            tables.trace_empty(&mut list);
            take(&mut list,"weak table empty backing",None)?;
        }
        self.trace_pending_exception_roots(&mut list); take(&mut list,"pending exception",None)?;
        for id in self.instances.keys() {
            let env = self.instance(id).env_module().clone();
            let supplied = names.iter().find(|(module, _)|
                core::ptr::eq(module.env_module().as_ref(), env.as_ref()));
            // A linked unit can have tens of thousands of scalar relocations.
            // Resolve names only for globals the collector actually traces.
            let mut exports = BTreeMap::new();
            for (name, entity) in env.exports.iter() {
                if let EntityIndex::Global(index) = entity {
                    exports.entry(*index).or_insert(name);
                }
            }
            for i in 0..env.num_defined_globals() {
                let defined = DefinedGlobalIndex::from_u32(i as u32);
                // SAFETY: exclusive Store access; drain this temporary list
                // before the next instance or any GC operation.
                unsafe { crate::Global::new_instance(self, id, defined).trace_root(self, &mut list); }
                if list.is_empty() { continue; }
                let index = env.global_index(defined);
                let name = supplied.and_then(|(_, names)| names.get(index.as_u32() as usize).filter(|s| !s.is_empty()).cloned())
                    .or_else(|| exports.get(&index).map(|name| format!("{}", &env.strings[**name])))
                    .unwrap_or_else(|| format!("global[{}]", index.as_u32()));
                take(&mut list, &format!("instance {id:?}.{name}"), Some((id.as_u32(), index.as_u32())))?;
            }
        }
        // Host-created globals are not in an instance's defined-global range.
        for &id in &self.host_reference_globals {
            let global=crate::Global::new_host(self,id);
            // SAFETY: exclusive Store access and a single-use root list.
            unsafe {global.trace_root(self,&mut list);}
            take(&mut list,&format!("host global {global:?}"),None)?;
        }
        self.for_each_table(|store,table| {
            roots.extend(table.offscript_gc_root_slots(store).into_iter().map(|(at, label)| (at, PathEdge::Root(label,None,None))));
        });
        self.trace_instance_roots(&mut list);
        for (i,root) in unsafe {list.iter()}.enumerate() {
            roots.push((root.get()?.as_raw_u32(),PathEdge::Root(format!("passive element segment root[{i}]"),None,None)));
        }
        let Some(gc)=self.gc_store.as_ref() else {return Ok(Vec::new())};
        let heap=gc.gc_heap.heap_slice();
        let mut types=BTreeMap::new();
        ensure!(gc.gc_heap.visit_objects(&mut |at,ty|{types.insert(at,ty);})?,"collector cannot enumerate heap");
        // Once all conditional owners are known, an ordinary BFS returns
        // shortest paths independently of the order in which owners arrived.
        let mut allowed: Option<alloc::collections::BTreeSet<u32>> = None;
        loop {
        let mut saw_weak = false;
        let mut parents=BTreeMap::<u32,(u32,PathEdge)>::new();let mut queue=VecDeque::new();
        for (raw,label) in &roots {
            if types.contains_key(raw) && !parents.contains_key(raw) {
                parents.insert(*raw,(0,label.clone()));queue.push_back(*raw);
            }
        }
        let mut paths=Vec::new();
        let mut waiting = BTreeMap::<u32, Vec<(u32,u32,PathEdge)>>::new();
        while let Some(at)=queue.pop_front() {
            let ty=types[&at];
            if ty.is_some_and(|ty|ty.bits()==target) {
                let mut path=Vec::new();let mut node=at;
                while node!=0 {let (parent,label)=&parents[&node];path.push((node, types[&node].map(|t| t.bits()), label.clone()));node=*parent;}
                path.reverse();paths.push(path);
            }
            let word=|offset:u32|->Result<u32>{
                let i=at as usize+offset as usize;
                Ok(u32::from_le_bytes(heap.get(i..i+4).ok_or_else(||crate::format_err!("diagnostic edge outside heap"))?.try_into().unwrap()))
            };
            let mut edges=Vec::new();
            let mut conditional = waiting.remove(&at).unwrap_or_default();
            if let Some(layout)=ty.and_then(|ty|self.engine().signatures().layout(ty)) {
                match layout {
                    GcLayout::Struct(layout)=>for (i,field) in layout.fields.iter().enumerate() {
                        if field.is_gc_ref {edges.push((word(field.offset)?,PathEdge::Field(i as u32)));}
                    },
                    GcLayout::Array(layout)=>{
                        if layout.offscript_wrapper {edges.push((word(16)?,PathEdge::Private("private array wrapper")));}
                        if layout.elems_are_gc_refs {
                            let raw=VMGcRef::from_raw_u32(at).unwrap();
                            let array=raw.as_arrayref(&*gc.gc_heap).ok_or_else(||crate::format_err!("array layout on non-array"))?;
                            let n = gc.gc_heap.array_len(array)?;
                            #[cfg(not(feature = "gc-copying"))]
                            let weak = false;
                            #[cfg(feature = "gc-copying")]
                            let weak = gc.ephemerons.as_ref().is_some_and(|tables| Some(tables.array_ty) == ty)
                                && raw.gc_header(&*gc.gc_heap).is_some_and(|h| h.reserved_u26() == wasmtime_environ::copying::InlineTraceInfo::NO_GC_EDGES.encode());
                            if weak {
                                saw_weak = true;
                                for i in (0..n).step_by(2) {
                                    let owner = word(layout.elem_offset(i).unwrap())?;
                                    let child = word(layout.elem_offset(i+1).unwrap())?;
                                    if !types.contains_key(&child) { continue; }
                                    let edge = (at, child, PathEdge::Element(i+1));
                                    if allowed.as_ref().map_or_else(|| parents.contains_key(&owner), |live| live.contains(&owner)) {
                                        conditional.push(edge);
                                    } else if allowed.is_none() { waiting.entry(owner).or_default().push(edge); }
                                }
                            } else {
                                for i in 0..n {edges.push((word(layout.elem_offset(i).unwrap())?,PathEdge::Element(i)));}
                            }
                        }
                    }
                }
            } else if VMGcRef::from_raw_u32(at).unwrap().gc_header(&*gc.gc_heap).is_some_and(|h|h.offscript_js_box()) {
                edges.push((word(16)?,PathEdge::Private("private JS box payload")));
            }
            for (parent,raw,label) in edges.into_iter().map(|(r,l)| (at,r,l)).chain(conditional) {if types.contains_key(&raw) && !parents.contains_key(&raw) {
                parents.insert(raw,(parent,label));queue.push_back(raw);
            }}
        }
        if saw_weak && allowed.is_none() {
            allowed = Some(parents.keys().copied().collect());
        } else {
            return Ok(paths);
        }
        }
    }
}
