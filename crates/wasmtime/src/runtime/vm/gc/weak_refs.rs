//! Weak targets shared with opaque externref guards. Only `kept` is traced.
use super::{GcRootsList, VMGcRef};
use crate::hash_set::HashSet;
use crate::prelude::*;
use crate::vm::{Arc, SendSyncPtr};
use core::ptr::NonNull;
use core::sync::atomic::{AtomicU32, Ordering::Relaxed};

/// The guard and the heap each hold one Arc. When the guard is swept, the
/// heap drops its entry on the same sweep. Zero means permanently cleared.
#[derive(Default)]
pub(crate) struct WeakTarget(AtomicU32);

impl WeakTarget {
    pub(crate) fn get(&self) -> u32 {
        self.0.load(Relaxed)
    }
}

#[derive(Default)]
pub(crate) struct WeakRefs {
    /// Slots for guards alive at the last externref sweep, plus newly
    /// allocated guards. Cleared slots are removed even if the guard lives.
    targets: Vec<Arc<WeakTarget>>,
    kept: Vec<VMGcRef>,
    keys: HashSet<u32>,
    /// Raw keys are rebuilt on demand after tracing potentially moves roots.
    keys_stale: bool,
    /// Browser turns can span several host entries followed by a checkpoint.
    pub(crate) checkpoint: bool,
}

impl WeakRefs {
    pub(crate) fn register(&mut self, slot: Arc<WeakTarget>, target: VMGcRef, keep: bool) {
        slot.0.store(target.as_raw_u32(), Relaxed);
        self.targets.push(slot);
        if keep { self.keep(target); }
    }

    pub(crate) fn keep(&mut self, target: VMGcRef) {
        let raw = target.as_raw_u32();
        // A few targets need neither a hash table nor hashing.
        if self.kept.len() < 8 {
            if !self.kept.iter().any(|old| old.as_raw_u32() == raw) {
                self.kept.push(target);
            }
            return;
        }
        if self.keys_stale || self.keys.is_empty() {
            self.keys.clear();
            self.keys.extend(self.kept.iter().map(VMGcRef::as_raw_u32));
            self.keys_stale = false;
        }
        if self.keys.insert(raw) {
            self.kept.push(target);
        }
    }

    pub(crate) fn clear_kept(&mut self) {
        if self.kept.capacity() > 256 {
            self.kept = Vec::new();
            self.keys = HashSet::default();
        } else {
            self.kept.clear();
            self.keys.clear();
        }
        self.keys_stale = false;
    }

    pub(crate) fn trace_kept(&mut self, roots: &mut GcRootsList) {
        self.keys_stale = true;
        for target in &mut self.kept {
            // SAFETY: these are actual strong references and this vector
            // cannot change while collection has exclusive use of the Store.
            unsafe {
                roots.add_vmgcref_root(
                    SendSyncPtr::from(NonNull::from(target)),
                    "WeakRef kept object",
                )
            };
        }
    }

    /// Visit after strong reachability is known. `resolve` never marks or
    /// promotes an object. Zero permanently clears the slot.
    pub(crate) fn sweep(&mut self, mut resolve: impl FnMut(u32) -> Result<u32>) -> Result<()> {
        let mut result = Ok(());
        self.targets.retain(|slot| {
            if Arc::strong_count(slot) == 1 {
                return false;
            }
            if result.is_err() {
                return true;
            }
            match resolve(slot.get()) {
                Ok(raw) => {
                    slot.0.store(raw, Relaxed);
                    raw != 0
                }
                Err(error) => {
                    result = Err(error);
                    true
                }
            }
        });
        if self.targets.capacity() > self.targets.len().max(256) * 4 {
            self.targets.shrink_to(self.targets.len().max(256));
        }
        result
    }
}
