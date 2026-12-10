//! Store-owned author resource accounting, independent of logical Wasm types.
use crate::prelude::*;
use alloc::sync::Arc;
use core::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};

#[doc(hidden)]
pub struct OffscriptResourceQuota {
    used: [AtomicUsize; 2],
    count: [AtomicUsize; 2],
    total: [usize; 2],
    per_resource: [usize; 2],
    counts: [usize; 2],
    signal: AtomicPtr<crate::runtime::vm::VMGlobalDefinition>,
}
impl OffscriptResourceQuota {
    pub fn new(
        memory_bytes: usize,
        per_memory: usize,
        memories: usize,
        table_elements: usize,
        per_table: usize,
        tables: usize,
    ) -> Arc<Self> {
        Arc::new(Self {
            signal: AtomicPtr::new(core::ptr::null_mut()),
            used: core::array::from_fn(|_| AtomicUsize::new(0)),
            count: core::array::from_fn(|_| AtomicUsize::new(0)),
            total: [memory_bytes, table_elements],
            per_resource: [per_memory, per_table],
            counts: [memories, tables],
        })
    }
    // Bound to a stable, same-store mutable i32 by Global's unsafe hook. All
    // attached resources are non-shared and require that Store's exclusive
    // context to grow; the pointer is never used while dropping the quota.
    pub(crate) unsafe fn bind_signal(&self, signal: *mut crate::runtime::vm::VMGlobalDefinition) {
        self.signal.store(signal, Ordering::Relaxed);
    }
    fn grew(&self) {
        let signal = self.signal.load(Ordering::Relaxed);
        if !signal.is_null() {
            unsafe {
                let value = (*signal).as_i32_mut();
                if *value & 1 != 0 {
                    *value |= 2;
                }
            }
        }
    }
    fn reserve(&self, kind: usize, amount: usize) -> Result<()> {
        self.used[kind]
            .fetch_update(Ordering::AcqRel, Ordering::Relaxed, |used| {
                used.checked_add(amount).filter(|&n| n <= self.total[kind])
            })
            .map(|_| ())
            .map_err(|_| crate::format_err!("author store resource quota exceeded"))
    }
    /// Synchronous allocation scope; no guest start function is run within it.
    pub fn enter(self: &Arc<Self>) -> OffscriptQuotaScope {
        #[cfg(feature = "std")]
        {
            return OffscriptQuotaScope {
                old: CURRENT.with(|c| c.replace(Some(self.clone()))),
                _thread: core::marker::PhantomData,
            };
        }
        #[cfg(not(feature = "std"))]
        panic!("author quota allocation scopes require std")
    }
}
#[cfg(feature = "std")]
std::thread_local! { static CURRENT: core::cell::RefCell<Option<Arc<OffscriptResourceQuota>>> = const {core::cell::RefCell::new(None)}; }
#[doc(hidden)]
pub struct OffscriptQuotaScope {
    old: Option<Arc<OffscriptResourceQuota>>,
    _thread: core::marker::PhantomData<alloc::rc::Rc<()>>,
}
impl Drop for OffscriptQuotaScope {
    fn drop(&mut self) {
        #[cfg(feature = "std")]
        CURRENT.with(|c| {
            c.replace(self.old.take());
        });
    }
}
pub(crate) struct ResourceCharge {
    quota: Arc<OffscriptResourceQuota>,
    kind: usize,
    amount: usize,
}
impl ResourceCharge {
    pub(crate) fn allocate(kind: usize, amount: usize) -> Result<Option<Self>> {
        #[cfg(feature = "std")]
        let quota = CURRENT.with(|c| c.borrow().clone());
        #[cfg(not(feature = "std"))]
        let quota: Option<Arc<OffscriptResourceQuota>> = None;
        let Some(quota) = quota else { return Ok(None) };
        Self::allocate_for(quota,kind,amount).map(Some)
    }
    pub(crate) fn is_for(&self,quota:&Arc<OffscriptResourceQuota>)->bool {Arc::ptr_eq(&self.quota,quota)}
    pub(crate) fn allocate_for(quota:Arc<OffscriptResourceQuota>,kind:usize,amount:usize)->Result<Self> {
        ensure!(
            amount <= quota.per_resource[kind],
            "author resource size quota exceeded"
        );
        quota.count[kind]
            .fetch_update(Ordering::AcqRel, Ordering::Relaxed, |n| {
                (n < quota.counts[kind]).then_some(n + 1)
            })
            .map_err(|_| crate::format_err!("author resource count quota exceeded"))?;
        if let Err(e) = quota.reserve(kind, amount) {
            quota.count[kind].fetch_sub(1, Ordering::AcqRel);
            return Err(e);
        }
        Ok(Self { quota, kind, amount })
    }
    pub(crate) fn grew(&self) {
        if self.kind == 0 {
            self.quota.grew();
        }
    }
    pub(crate) fn grow(&self, desired: usize) -> Result<GrowthCharge> {
        ensure!(
            desired <= self.quota.per_resource[self.kind],
            "author resource size quota exceeded"
        );
        let delta = desired
            .checked_sub(self.amount)
            .ok_or_else(|| crate::format_err!("resource cannot shrink"))?;
        self.quota.reserve(self.kind, delta)?;
        Ok(GrowthCharge {
            quota: self.quota.clone(),
            kind: self.kind,
            delta,
        })
    }
    pub(crate) fn commit(&mut self, mut growth: GrowthCharge) {
        self.amount += growth.delta;
        growth.delta = 0;
    }
}
impl Drop for ResourceCharge {
    fn drop(&mut self) {
        self.quota.used[self.kind].fetch_sub(self.amount, Ordering::AcqRel);
        self.quota.count[self.kind].fetch_sub(1, Ordering::AcqRel);
    }
}
pub(crate) struct GrowthCharge {
    quota: Arc<OffscriptResourceQuota>,
    kind: usize,
    delta: usize,
}
impl Drop for GrowthCharge {
    fn drop(&mut self) {
        if self.delta != 0 {
            self.quota.used[self.kind].fetch_sub(self.delta, Ordering::AcqRel);
        }
    }
}
