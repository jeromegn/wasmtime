use crate::Engine;
use crate::prelude::*;
use crate::runtime::vm::memory::{LocalMemory, MmapMemory, validate_atomic_addr};
use crate::runtime::vm::parking_spot::{ParkingSpot, Waiter};
use crate::runtime::vm::{self, Memory, VMMemoryDefinition, WaitResult};
use std::cell::RefCell;
use std::ops::Range;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, RwLock, OnceLock, Mutex, Weak};
use std::time::{Duration, Instant};
use wasmtime_environ::Trap;

/// For shared memory (and only for shared memory), this lock-version restricts
/// access when growing the memory or checking its size. This is to conform with
/// the [thread proposal]: "When `IsSharedArrayBuffer(...)` is true, the return
/// value should be the result of an atomic read-modify-write of the new size to
/// the internal `length` slot."
///
/// [thread proposal]:
///     https://github.com/WebAssembly/threads/blob/master/proposals/threads/Overview.md#webassemblymemoryprototypegrow
#[derive(Clone)]
pub struct SharedMemory(Arc<SharedMemoryInner>);

struct SharedMemoryInner {
    memory: RwLock<LocalMemory>,
    growing: AtomicBool,
    generation: AtomicU64,
    attachments: Mutex<Vec<Weak<crate::OffscriptSharedCharge>>>,
    spot: ParkingSpot,
    queue: OnceLock<Arc<dyn crate::OffscriptSharedWait>>,
    ty: wasmtime_environ::Memory,
    def: LongTermVMMemoryDefinition,
}

impl SharedMemory {
    /// Construct a new [`SharedMemory`].
    pub fn new(engine: &Engine, ty: &wasmtime_environ::Memory) -> Result<Self> {
        let tunables = engine.tunables();
        let memory_tunables = wasmtime_environ::MemoryTunables::new(
            tunables,
            wasmtime_environ::MemoryKind::LinearMemory,
        );
        // Note that without a limiter being passed to `limit_new` this
        // `assert_ready` should never panic.
        let (minimum_bytes, maximum_bytes) = vm::assert_ready(Memory::limit_new(ty, None))?;
        let mmap_memory = MmapMemory::new(ty, &memory_tunables, minimum_bytes, maximum_bytes)?;
        let boxed: Box<dyn crate::runtime::vm::RuntimeLinearMemory> =
            try_new::<Box<_>>(mmap_memory)?;
        Self::wrap(
            engine,
            ty,
            LocalMemory::new(ty, &memory_tunables, boxed, None, None)?,
        )
    }

    /// Wrap an existing [Memory] with the locking provided by a [SharedMemory].
    pub fn wrap(
        engine: &Engine,
        ty: &wasmtime_environ::Memory,
        memory: LocalMemory,
    ) -> Result<Self> {
        if !engine.config().shared_memory {
            bail!(
                "shared memory support is disabled for this engine -- see `Config::shared_memory`"
            );
        }
        if !ty.shared {
            bail!("shared memory must have a `shared` memory type");
        }
        Ok(Self(try_new::<Arc<_>>(SharedMemoryInner {
            ty: *ty,
            spot: ParkingSpot::default(),
            queue: OnceLock::new(),
            def: LongTermVMMemoryDefinition(memory.vmmemory()),
            memory: RwLock::new(memory),
            growing: AtomicBool::new(false),
            generation: AtomicU64::new(0),
            attachments: Mutex::new(Vec::new()),
        })?))
    }

    pub fn offscript_growth_generation(&self)->u64 {self.0.generation.load(Ordering::Acquire)}
    pub fn offscript_buffer_snapshot(&self)->(usize,u64) {
        let memory=self.0.memory.read().unwrap();
        (memory.byte_size(),self.0.generation.load(Ordering::Acquire))
    }

    pub fn offscript_attach_quota(&self,quota:Arc<crate::OffscriptResourceQuota>)->Result<Option<Arc<crate::OffscriptSharedCharge>>> {
        use crate::runtime::offscript_quota::ResourceCharge;
        // Same lock order as grow: allocation, then attachment list/charges.
        let memory=self.0.memory.read().unwrap();
        if memory.offscript_quota.as_ref().is_some_and(|c|c.is_for(&quota)) {return Ok(None);}
        let mut attachments=self.0.attachments.lock().unwrap();
        attachments.retain(|w|w.strong_count()!=0);
        for charge in attachments.iter().filter_map(Weak::upgrade) {
            if charge.0.lock().unwrap().is_for(&quota) {return Ok(Some(charge));}
        }
        ensure!(attachments.len()<256,"shared store attachment quota exceeded");
        let charge=Arc::new(crate::OffscriptSharedCharge(Mutex::new(ResourceCharge::allocate_for(quota,0,memory.byte_size())?)));
        attachments.push(Arc::downgrade(&charge));
        Ok(Some(charge))
    }

    pub fn offscript_set_wait_queue(&self, queue: Arc<dyn crate::OffscriptSharedWait>) -> Result<()> {
        self.0.queue.set(queue).map_err(|_| crate::format_err!("shared wait queue already installed"))
    }

    pub fn offscript_wait_queue(&self)->Option<Arc<dyn crate::OffscriptSharedWait>> {self.0.queue.get().cloned()}

    pub fn offscript_has_wait_queue(&self) -> bool { self.0.queue.get().is_some() }

    pub fn offscript_wait(&self, address: u64, expected: u64, wide: bool,
        timeout: Option<Duration>, poll: &mut dyn FnMut() -> Result<()>) -> Result<u32> {
        let width = if wide { 8 } else { 4 };
        let ptr = validate_atomic_addr(&self.0.def.0, address, width, width)?;
        let queue = self.0.queue.get().expect("installed shared wait queue");
        // Validation supplies alignment and bounds. Growth never moves the base.
        let mut load = || unsafe {
            if wide { u64::from_le(AtomicU64::from_ptr(ptr.cast()).load(Ordering::SeqCst)) }
            else { u32::from_le(AtomicU32::from_ptr(ptr.cast()).load(Ordering::SeqCst)) as u64 }
        };
        queue.wait(address, expected, wide, timeout, &mut load, poll)
    }

    /// Return the memory type for this [`SharedMemory`].
    pub fn ty(&self) -> &wasmtime_environ::Memory {
        &self.0.ty
    }

    /// Convert this shared memory into a [`Memory`].
    pub fn as_memory(self) -> Memory {
        Memory::Shared(self)
    }

    /// Return a pointer to the shared memory's [VMMemoryDefinition].
    pub fn vmmemory_ptr(&self) -> NonNull<VMMemoryDefinition> {
        NonNull::from(&self.0.def.0)
    }

    /// Same as `RuntimeLinearMemory::grow`, except with `&self`.
    pub fn grow(&self, delta_pages: u64) -> Result<Option<(usize, usize)>, Error> {
        vm::assert_ready(self.offscript_grow(delta_pages, None))
    }

    /// A callback may re-enter the Store: never hold the memory lock while
    /// consulting its limiter. A concurrent/re-entrant grow may fail, as for
    /// any unavailable allocation. The permit is released on every exit.
    pub async fn offscript_grow(&self,delta:u64,limiter:Option<&mut crate::store::StoreResourceLimiter<'_>>)->Result<Option<(usize,usize)>> {
        self.offscript_grow_inner(delta,limiter,None).await
    }
    pub async fn offscript_grow_to(&self,target:usize,limiter:Option<&mut crate::store::StoreResourceLimiter<'_>>)->Result<Option<(usize,usize)>> {
        self.offscript_grow_inner(0,limiter,Some(target)).await
    }
    async fn offscript_grow_inner(&self, mut delta_pages:u64,
        mut limiter:Option<&mut crate::store::StoreResourceLimiter<'_>>,target:Option<usize>) -> Result<Option<(usize,usize)>> {
        if delta_pages==0 && target.is_none() {
            let size=self.0.def.0.current_length.load(Ordering::SeqCst);
            self.0.generation.fetch_add(1,Ordering::AcqRel);
            return Ok(Some((size,size)));
        }
        if self.0.growing.compare_exchange(false,true,Ordering::AcqRel,Ordering::Acquire).is_err() {return Ok(None);}
        struct Permit<'a>(&'a AtomicBool);
        impl Drop for Permit<'_> {fn drop(&mut self){self.0.store(false,Ordering::Release);}}
        let _permit=Permit(&self.0.growing);
        let old=self.0.def.0.current_length.load(Ordering::SeqCst);
        if let Some(target)=target {
            let page=self.0.ty.page_size() as usize;
            if target<old || target%page!=0 {return Ok(None);}
            delta_pages=((target-old)/page) as u64;
        }
        if delta_pages!=0 {
            let desired=usize::try_from(delta_pages).ok().and_then(|n|n.checked_mul(self.0.ty.page_size() as usize)).and_then(|n|n.checked_add(old));
            let Some(desired)=desired else{return Ok(None)};
            let maximum=self.0.ty.maximum_byte_size().ok().and_then(|n|usize::try_from(n).ok());
            if let Some(limiter)=limiter.as_mut() {
                if !limiter.memory_growing(old,desired,maximum).await? {return Ok(None);}
            }
        }
        let mut memory = self.0.memory.write().unwrap();
        let mut reservations=Vec::new();
        if delta_pages!=0 {
            let desired=old.checked_add((delta_pages as usize).checked_mul(self.0.ty.page_size() as usize).ok_or_else(||crate::format_err!("shared growth overflow"))?).ok_or_else(||crate::format_err!("shared growth overflow"))?;
            let mut attachments=self.0.attachments.lock().unwrap();
            attachments.retain(|w|w.strong_count()!=0);
            for charge in attachments.iter().filter_map(Weak::upgrade) {
                let growth=match charge.0.lock().unwrap().grow(desired) {Ok(g)=>g,Err(_)=>return Ok(None)};
                reservations.push((charge,growth));
            }
        }
        let result = vm::assert_ready(memory.grow(delta_pages, None))?;
        if let Some((_old_size_in_bytes, new_size_in_bytes)) = result {
            for (charge,growth) in reservations {charge.0.lock().unwrap().commit(growth);}
            // Store the new size to the `VMMemoryDefinition` for JIT-generated
            // code (and runtime functions) to access. No other code can be
            // growing this memory due to the write lock, but code in other
            // threads could have access to this shared memory and we want them
            // to see the most consistent version of the `current_length`; a
            // weaker consistency is possible if we accept them seeing an older,
            // smaller memory size (assumption: memory only grows) but presently
            // we are aiming for accuracy.
            //
            // Note that it could be possible to access a memory address that is
            // now-valid due to changes to the page flags in `grow` above but
            // beyond the `memory.size` that we are about to assign to. In these
            // and similar cases, discussion in the thread proposal concluded
            // that: "multiple accesses in one thread racing with another
            // thread's `memory.grow` that are in-bounds only after the grow
            // commits may independently succeed or trap" (see
            // https://github.com/WebAssembly/threads/issues/26#issuecomment-433930711).
            // In other words, some non-determinism is acceptable when using
            // `memory.size` on work being done by `memory.grow`.
            self.0
                .def
                .0
                .current_length
                .store(new_size_in_bytes, Ordering::SeqCst);
            // A wrapper that observes this generation must also observe the
            // new length, or it could cache an old fixed-length buffer forever.
            self.0.generation.fetch_add(1,Ordering::AcqRel);
        } else {
            drop(reservations);
        }
        drop(memory);
        if result.is_none() {
            if let Some(limiter)=limiter {
                limiter.memory_grow_failed(crate::format_err!("shared memory growth failed"))?;
            }
        }
        Ok(result)
    }

    /// Implementation of `memory.atomic.notify` for this shared memory.
    pub fn atomic_notify(&self, addr_index: u64, count: u32) -> Result<u32, Trap> {
        let ptr = validate_atomic_addr(&self.0.def.0, addr_index, 4, 4)?;
        if let Some(queue) = self.0.queue.get() { return Ok(queue.notify(addr_index,count)); }
        log::trace!("memory.atomic.notify(addr={addr_index:#x}, count={count})");
        let ptr = unsafe { &*ptr };
        Ok(self.0.spot.notify(ptr, count))
    }

    /// Implementation of `memory.atomic.wait32` for this shared memory.
    pub fn atomic_wait32(
        &self,
        addr_index: u64,
        expected: u32,
        timeout: Option<Duration>,
    ) -> Result<WaitResult, Trap> {
        if self.offscript_has_wait_queue() {
            let value=self.offscript_wait(addr_index,expected as u64,false,timeout,&mut ||Ok(()))
                .map_err(|e|e.downcast_ref::<Trap>().copied().unwrap_or(Trap::Interrupt))?;
            return Ok(match value {0=>WaitResult::Ok,1=>WaitResult::Mismatch,_=>WaitResult::TimedOut});
        }
        let addr = validate_atomic_addr(&self.0.def.0, addr_index, 4, 4)?;
        log::trace!(
            "memory.atomic.wait32(addr={addr_index:#x}, expected={expected}, timeout={timeout:?})"
        );

        // SAFETY: `addr_index` was validated by `validate_atomic_addr` above.
        assert!(std::mem::size_of::<AtomicU32>() == 4);
        assert!(std::mem::align_of::<AtomicU32>() <= 4);
        let atomic = unsafe { AtomicU32::from_ptr(addr.cast()) };
        // Wasm linear memory is always little-endian, but `AtomicU32` uses the
        // host's native endianness.
        let expected = expected.to_le();

        // Note that `checked_add` is used such that when `timeout` is too large
        // it'll cause there to be no timeout at all if we can't represent the
        // deadline. That effectively maps to the requested timeout since if we
        // can't represent the deadline we'll be here awhile.
        let deadline = timeout.and_then(|d| Instant::now().checked_add(d));

        WAITER.with(|waiter| {
            let mut waiter = waiter.borrow_mut();
            Ok(self.0.spot.wait32(atomic, expected, deadline, &mut waiter))
        })
    }

    /// Implementation of `memory.atomic.wait64` for this shared memory.
    pub fn atomic_wait64(
        &self,
        addr_index: u64,
        expected: u64,
        timeout: Option<Duration>,
    ) -> Result<WaitResult, Trap> {
        if self.offscript_has_wait_queue() {
            let value=self.offscript_wait(addr_index,expected as u64,true,timeout,&mut ||Ok(()))
                .map_err(|e|e.downcast_ref::<Trap>().copied().unwrap_or(Trap::Interrupt))?;
            return Ok(match value {0=>WaitResult::Ok,1=>WaitResult::Mismatch,_=>WaitResult::TimedOut});
        }
        let addr = validate_atomic_addr(&self.0.def.0, addr_index, 8, 8)?;
        log::trace!(
            "memory.atomic.wait64(addr={addr_index:#x}, expected={expected}, timeout={timeout:?})"
        );

        // SAFETY: `addr_index` was validated by `validate_atomic_addr` above.
        assert!(std::mem::size_of::<AtomicU64>() == 8);
        assert!(std::mem::align_of::<AtomicU64>() <= 8);
        let atomic = unsafe { AtomicU64::from_ptr(addr.cast()) };
        // Wasm linear memory is always little-endian, but `AtomicU64` uses the
        // host's native endianness.
        let expected = expected.to_le();

        // See `atomic_wait32` for why this is using `checked_add`.
        let deadline = timeout.and_then(|d| Instant::now().checked_add(d));

        WAITER.with(|waiter| {
            let mut waiter = waiter.borrow_mut();
            Ok(self.0.spot.wait64(atomic, expected, deadline, &mut waiter))
        })
    }

    pub(crate) fn byte_size(&self) -> usize {
        self.0.memory.read().unwrap().byte_size()
    }

    pub(crate) fn needs_init(&self) -> bool {
        self.0.memory.read().unwrap().needs_init()
    }

    pub(crate) fn wasm_accessible(&self) -> Range<usize> {
        self.0.memory.read().unwrap().wasm_accessible()
    }
}

thread_local! {
    /// Structure used in conjunction with `ParkingSpot` to block the current
    /// thread if necessary. Note that this is lazily initialized.
    static WAITER: RefCell<Waiter> = const { RefCell::new(Waiter::new()) };
}

/// Shared memory needs some representation of a `VMMemoryDefinition` for
/// JIT-generated code to access. This structure owns the base pointer and
/// length to the actual memory and we share this definition across threads by:
/// - never changing the base pointer; according to the specification, shared
///   memory must be created with a known maximum size so it can be allocated
///   once and never moved
/// - carefully changing the length, using atomic accesses in both the runtime
///   and JIT-generated code.
struct LongTermVMMemoryDefinition(VMMemoryDefinition);
unsafe impl Send for LongTermVMMemoryDefinition {}
unsafe impl Sync for LongTermVMMemoryDefinition {}
