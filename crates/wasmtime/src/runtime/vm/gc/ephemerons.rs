//! Registered array elements are ephemerons: only the collector may trace
//! their owner/value edges. Offsets in the registry are weak and are never
//! supplied by Wasm. Obsolete arrays stay registered if separately rooted.
//!
//! Most weak tables die within a request, so the guest does not have to
//! announce each to the host. It may stage them in an ordinary strong array of
//! `(table, backing)` pairs, which `drain` registers and clears before a
//! collection traces anything.

use crate::{
    prelude::*,
    vm::{GcHeap, VMGcRef},
};
use wasmtime_environ::copying::{ARRAY_LENGTH_OFFSET, InlineTraceInfo};
use wasmtime_environ::{GcArrayLayout, VMGcKind, VMSharedTypeIndex};

fn word(bytes: &[u8], at: u32) -> Result<u32> {
    let i = at as usize;
    Ok(u32::from_le_bytes(
        bytes
            .get(i..i + 4)
            .ok_or_else(|| crate::format_err!("invalid weak-table offset"))?
            .try_into()
            .unwrap(),
    ))
}
fn put(bytes: &mut [u8], at: u32, value: u32) -> Result<()> {
    let i = at as usize;
    bytes
        .get_mut(i..i + 4)
        .ok_or_else(|| crate::format_err!("invalid weak-table offset"))?
        .copy_from_slice(&value.to_le_bytes());
    Ok(())
}
fn object(raw: u32) -> bool {
    raw != 0 && raw & VMGcRef::NOT_IN_HEAP_BITS == 0
}

// table's low bit is available between resolve and after_collection.
#[derive(Clone, Copy)]
struct Entry {
    table: u32,
    backing: u32,
}

pub(crate) struct Tables {
    pub(crate) ty: VMSharedTypeIndex,
    pub(crate) array_ty: VMSharedTypeIndex,
    pub(crate) owner_ty: VMSharedTypeIndex,
    array: GcArrayLayout,
    // Byte offsets of WeakTable.slots and WeakTable.count.
    fields: [u32; 2],
    slot_offset: u32,
    // The only strong reference here is an empty array with no operands.
    empty: VMGcRef,
    entries: Vec<Entry>,
    /// How many of `entries` the last collection left in the old space, with
    /// pairs of old references only.
    settled: usize,
    /// The entries a minor collection has to look at; `None` means all.
    minor: Option<Vec<u32>>,
    /// The last `minor`, for its storage.
    selection: Vec<u32>,
    /// `resolve` ran, so that every surviving object is old.
    resolved: bool,
    needs_cleanup: bool,
    all_activated: bool,
    passes: u8,
    /// The guest stages pairs, which is only valid while this registry exists.
    pub(crate) staged: bool,
}
impl Tables {
    pub(crate) fn new(
        ty: VMSharedTypeIndex,
        array_ty: VMSharedTypeIndex,
        owner_ty: VMSharedTypeIndex,
        array: GcArrayLayout,
        fields: [u32; 2],
        slot_offset: u32,
        empty: VMGcRef,
    ) -> Self {
        Self {
            ty,
            array_ty,
            owner_ty,
            array,
            fields,
            slot_offset,
            empty,
            entries: Vec::new(),
            settled: 0,
            minor: None,
            selection: Vec::new(),
            resolved: false,
            needs_cleanup: false,
            all_activated: false,
            passes: 0,
            staged: false,
        }
    }
    pub(crate) fn trace_empty(&mut self, roots: &mut crate::vm::GcRootsList) {
        // SAFETY: this is an actual strong root to a validated zero-length
        // array. Its enclosing Box cannot move while the Store is collecting.
        unsafe {
            roots.add_vmgcref_root(
                crate::vm::SendSyncPtr::from(core::ptr::NonNull::from(&mut self.empty)),
                "weak table empty backing",
            )
        };
    }
    /// Whether nothing would be lost with this registry.
    pub(crate) fn is_unused(&self) -> bool {
        self.entries.is_empty() && !self.staged
    }

    /// Register the first `cells / 2` staged pairs of `pending` and clear them.
    /// A pair whose table has replaced that backing since needs no entry.
    pub(crate) fn drain(
        &mut self,
        heap: &mut dyn GcHeap,
        pending: u32,
        cells: u32,
    ) -> Result<()> {
        let bytes = heap.heap_slice_mut();
        ensure!(
            word(bytes, pending + 4)? == self.array_ty.bits()
                && cells.is_multiple_of(2)
                && cells <= word(bytes, pending + ARRAY_LENGTH_OFFSET)?,
            "invalid staged weak tables"
        );
        self.entries.try_reserve(cells as usize / 2)?;
        let base = pending + self.array.base_size;
        for cell in (0..cells).step_by(2) {
            let table = word(bytes, base + cell * 4)?;
            let backing = word(bytes, base + cell * 4 + 4)?;
            ensure!(
                object(table)
                    && object(backing)
                    && word(bytes, table + 4)? == self.ty.bits()
                    && word(bytes, backing + 4)? == self.array_ty.bits(),
                "invalid staged weak table"
            );
            if word(bytes, table + self.fields[0])? == backing {
                self.register(bytes, table, backing)?;
            }
        }
        let base = base as usize;
        bytes[base..base + cells as usize * 4].fill(0);
        Ok(())
    }

    pub(crate) fn publish(
        &mut self,
        heap: &mut dyn GcHeap,
        table: u32,
        backing: u32,
    ) -> Result<()> {
        self.register(heap.heap_slice_mut(), table, backing)
    }

    fn register(&mut self, bytes: &mut [u8], table: u32, backing: u32) -> Result<()> {
        let len = word(bytes, backing + ARRAY_LENGTH_OFFSET)?;
        ensure!(
            len >= 4 && len.is_power_of_two(),
            "invalid weak backing length"
        );
        let header = word(bytes, backing)?;
        ensure!(
            header & VMGcKind::UNUSED_MASK
                == InlineTraceInfo::Array {
                    elems_are_gc_refs: true
                }
                .encode(),
            "weak backing already registered"
        );
        self.entries.try_reserve(1)?;
        self.entries.push(Entry { table, backing });
        put(
            bytes,
            backing,
            (header & VMGcKind::MASK) | InlineTraceInfo::NO_GC_EDGES.encode(),
        )
    }

    /// Leave out of the minor collection to come each settled entry nothing was
    /// stored into since the last collection: neither its table, its backing
    /// nor any owner or value of its pairs can move or die. `dirty` tells
    /// whether a card of the given range of old addresses is marked.
    pub(crate) fn begin_minor(
        &mut self,
        young_start: u32,
        read: impl Fn(u32) -> Result<u32>,
        mut dirty: impl FnMut(u32, u32) -> bool,
    ) -> Result<()> {
        let mut selected = core::mem::take(&mut self.selection);
        selected.clear();
        let settled = self.settled.min(self.entries.len());
        for (index, entry) in self.entries.iter().enumerate() {
            let at = entry.backing;
            if index < settled && at < young_start {
                let base = at + self.array.base_size;
                if !dirty(base, base + read(at + ARRAY_LENGTH_OFFSET)? * 4) {
                    continue;
                }
            }
            selected.push(u32::try_from(index)?);
        }
        self.minor = Some(selected);
        Ok(())
    }

    /// The entries this collection has to look at.
    fn selected(&self) -> impl Iterator<Item = usize> + '_ {
        let count = self.minor.as_ref().map_or(self.entries.len(), |minor| minor.len());
        (0..count).map(|i| self.minor.as_ref().map_or(i, |minor| minor[i] as usize))
    }

    /// Called when the ordinary work queue drains. `location` resolves an
    /// old reference to its readable address, or zero if not yet traced.
    pub(crate) fn activate(
        &mut self,
        read: impl Fn(u32) -> Result<u32>,
        location: impl Fn(u32) -> Result<u32>,
        children: impl FnMut(u32, &mut Vec<u32>) -> Result<()>,
        values: &mut Vec<u32>,
    ) -> Result<()> {
        if self.all_activated {
            return Ok(());
        }
        let mut unresolved = false;
        for e in self.selected().map(|i| &self.entries[i]) {
            let array = location(e.backing)?;
            if array == 0 {
                unresolved = true;
                continue;
            }
            let n = read(array + ARRAY_LENGTH_OFFSET)? / 2;
            let base = array + self.array.base_size;
            for i in 0..n {
                let owner = read(base + i * 8)?;
                let value = read(base + i * 8 + 4)?;
                if object(owner) && object(value) && location(value)? == 0 {
                    if location(owner)? != 0 {
                        values.push(value);
                    } else {
                        unresolved = true;
                    }
                }
            }
        }
        self.all_activated = !unresolved;
        if !values.is_empty() {
            self.passes = self.passes.saturating_add(1);
            if self.passes >= 3 {
                self.activate_chains(read, location, children, values)?;
            }
        }
        Ok(())
    }

    fn activate_chains(
        &self,
        read: impl Fn(u32) -> Result<u32>,
        location: impl Fn(u32) -> Result<u32>,
        mut children: impl FnMut(u32, &mut Vec<u32>) -> Result<()>,
        values: &mut Vec<u32>,
    ) -> Result<()> {
        // Avoid rescanning every table for every link of a long chain.
        // Index unresolved prerequisites once, then visit just the new
        // strong subgraph. The ordinary collector moves/marks the
        // unlocked values after this read-only walk.
        use crate::{hash_map::HashMap, hash_set::HashSet};
        use foldhash::fast::RandomState;

        /// A value that is strong once its owner and its table's backing are.
        struct Pending {
            value: u32,
            missing: u8,
            /// The links (`wait`) that follow this entry's own in the lists of
            /// its backing and of its owner, or zero.
            next: [u32; 2],
        }
        /// Make `pending[index]` the first of those waiting for `at`. Links
        /// name an entry and which of its two lists goes on from there.
        fn wait(
            waiting: &mut HashMap<u32, u32, RandomState>,
            pending: &mut [Pending],
            at: u32,
            index: usize,
            list: usize,
        ) -> Result<()> {
            let link = u32::try_from(index * 2 + list + 1)?;
            pending[index].next[list] = waiting.insert(at, link).unwrap_or(0);
            Ok(())
        }
        // The first link of each unresolved prerequisite.
        let mut waiting = HashMap::<u32, u32, RandomState>::default();
        let mut pending = Vec::<Pending>::new();
        for entry in self.selected().map(|i| &self.entries[i]) {
            let moved = location(entry.backing)?;
            let array = if moved != 0 { moved } else { entry.backing };
            let n = read(array + ARRAY_LENGTH_OFFSET)? / 2;
            let base = array + self.array.base_size;
            for i in 0..n {
                let owner = read(base + i * 8)?;
                let value = read(base + i * 8 + 4)?;
                if !object(owner) || !object(value) || location(value)? != 0 {
                    continue;
                }
                let owner_missing = location(owner)? == 0;
                let missing = u8::from(owner_missing) + u8::from(moved == 0);
                if missing == 0 {
                    continue;
                }
                let index = pending.len();
                pending.push(Pending {
                    value,
                    missing,
                    next: [0; 2],
                });
                if moved == 0 {
                    wait(&mut waiting, &mut pending, entry.backing, index, 0)?;
                }
                if owner_missing {
                    wait(&mut waiting, &mut pending, owner, index, 1)?;
                }
            }
        }
        let mut queue = values.clone();
        let mut seen = HashSet::<u32, RandomState>::default();
        while let Some(at) = queue.pop() {
            if !object(at) || location(at)? != 0 || !seen.insert(at) {
                continue;
            }
            let mut link = waiting.get(&at).copied().unwrap_or(0);
            while let Some(entry) = link.checked_sub(1) {
                let entry = entry as usize;
                let ready = &mut pending[entry / 2];
                link = ready.next[entry % 2];
                ready.missing -= 1;
                if ready.missing == 0 {
                    values.push(ready.value);
                    queue.push(ready.value);
                }
            }
            children(at, &mut queue)?;
        }
        Ok(())
    }

    /// The slab of a copying collector already holds new copies, whereas
    /// mark/compact writes forwarded references at their old addresses and
    /// moves the slab afterwards. Word reads/writes use the same heap view.
    pub(crate) fn resolve(
        &mut self,
        read: impl Fn(u32) -> Result<u32>,
        write: impl Fn(u32, u32) -> Result<()>,
        forward: impl Fn(u32) -> Result<u32>,
        moved: bool,
    ) -> Result<()> {
        self.needs_cleanup = false;
        let minor = self.minor.take();
        let count = minor.as_ref().map_or(self.entries.len(), |minor| minor.len());
        for i in 0..count {
            let e = &mut self.entries[minor.as_ref().map_or(i, |minor| minor[i] as usize)];
            let old = e.backing;
            e.backing = forward(old)?;
            if e.backing == 0 {
                self.needs_cleanup = true;
                continue;
            }
            let array = if moved { e.backing } else { old };
            e.table = if e.table == 0 { 0 } else { forward(e.table)? };
            let n = read(array + ARRAY_LENGTH_OFFSET)? / 2;
            let base = array + self.array.base_size;
            let mut dead = false;
            for i in 0..n {
                let p = base + i * 8;
                let original_owner = read(p)?;
                let original_value = read(p + 4)?;
                if original_owner == 0 && original_value == 0 {
                    continue;
                }
                let owner = if object(original_owner) {
                    forward(original_owner)?
                } else {
                    0
                };
                let value = if owner == 0 {
                    0
                } else if object(original_value) {
                    let live = forward(original_value)?;
                    ensure!(live != 0, "missing conditional value after tracing");
                    live
                } else {
                    original_value
                };
                dead |= owner == 0;
                if original_owner != owner {
                    write(p, owner)?;
                }
                if original_value != value {
                    write(p + 4, value)?;
                }
            }
            if dead {
                e.table |= 1;
                self.needs_cleanup = true;
            }
        }
        // Keep the storage of a selection of ordinary size only.
        self.selection = minor.unwrap_or_default();
        if self.selection.capacity() > 4096 {
            self.selection = Vec::new();
        }
        self.restart_marking();
        self.resolved = true;
        Ok(())
    }

    pub(crate) fn restart_marking(&mut self) {
        self.passes = 0;
        self.all_activated = false;
    }

    pub(crate) fn after_collection(&mut self, heap: &mut dyn GcHeap) -> Result<()> {
        // A start-mark pause only seeds incremental marking.
        if !core::mem::take(&mut self.resolved) {
            return Ok(());
        }
        if core::mem::take(&mut self.needs_cleanup) {
            self.clean_up(heap)?;
        }
        // `begin_minor` checks for the young backings `clean_up` allocates.
        self.settled = self.entries.len();
        Ok(())
    }

    fn clean_up(&mut self, heap: &mut dyn GcHeap) -> Result<()> {
        self.entries.retain(|e| e.backing != 0);
        let mut kept = Vec::<(u32, u32)>::new();
        for e in &mut self.entries {
            if e.table & 1 == 0 {
                continue;
            }
            e.table &= !1;
            let owns =
                e.table != 0 && word(heap.heap_slice(), e.table + self.fields[0])? == e.backing;
            let original = e.backing;
            let len = word(heap.heap_slice(), original + ARRAY_LENGTH_OFFSET)?;
            let base = original + self.array.base_size;
            kept.clear();
            for i in 0..len / 2 {
                let owner = word(heap.heap_slice(), base + i * 8)?;
                let value = word(heap.heap_slice(), base + i * 8 + 4)?;
                if owner != 0 {
                    kept.push((owner, value));
                }
            }
            heap.heap_slice_mut()[base as usize..base as usize + len as usize * 4].fill(0);
            let count = u32::try_from(kept.len())?;
            if owns {
                put(heap.heap_slice_mut(), e.table + self.fields[1], count)?;
                if count == 0 {
                    put(
                        heap.heap_slice_mut(),
                        e.table + self.fields[0],
                        self.empty.as_raw_u32(),
                    )?;
                    heap.reference_stored(&VMGcRef::from_raw_u32(e.table).unwrap(), self.fields[0]);
                }
            }
            // An alias held across a resize still gets a valid array. If we
            // replace its storage all its elements are already null, so its
            // ordinary trace descriptor can be restored immediately.
            let mut capacity = len / 2;
            if owns && count > 0 && capacity > 2 && count <= capacity / 8 {
                let smaller = (count * 2).next_power_of_two().max(2);
                if let Ok(array) =
                    heap.alloc_uninit_array(self.array_ty, smaller * 2, &self.array)?
                {
                    let new = array.as_gc_ref().as_raw_u32();
                    let b = new as usize + self.array.base_size as usize;
                    heap.heap_slice_mut()[b..b + smaller as usize * 8].fill(0);
                    let header = word(heap.heap_slice(), new)?;
                    put(
                        heap.heap_slice_mut(),
                        new,
                        (header & VMGcKind::MASK) | InlineTraceInfo::NO_GC_EDGES.encode(),
                    )?;
                    put(heap.heap_slice_mut(), e.table + self.fields[0], new)?;
                    heap.reference_stored(&VMGcRef::from_raw_u32(e.table).unwrap(), self.fields[0]);
                    e.backing = new;
                    capacity = smaller;
                }
            }
            if original != e.backing || count == 0 {
                let header = word(heap.heap_slice(), original)?;
                put(
                    heap.heap_slice_mut(),
                    original,
                    (header & VMGcKind::MASK)
                        | InlineTraceInfo::Array {
                            elems_are_gc_refs: true,
                        }
                        .encode(),
                )?;
                if count == 0 {
                    e.backing = 0;
                    continue;
                }
            }
            let base = e.backing + self.array.base_size;
            for &(owner, value) in &kept {
                // Only a validated collection struct has a slot field.
                let ty = word(heap.heap_slice(), owner + 4)?;
                let slot = if ty == self.owner_ty.bits() {
                    word(heap.heap_slice(), owner + self.slot_offset)?
                } else {
                    0
                };
                let mut i = (slot ^ (slot >> 5) ^ (slot >> 11)) & (capacity - 1);
                while word(heap.heap_slice(), base + i * 8)? != 0 {
                    i = (i + 1) & (capacity - 1);
                }
                put(heap.heap_slice_mut(), base + i * 8, owner)?;
                put(heap.heap_slice_mut(), base + i * 8 + 4, value)?;
            }
        }
        self.entries.retain(|e| e.backing != 0);
        if self.entries.capacity() > self.entries.len().saturating_mul(2).max(16) {
            self.entries.shrink_to_fit();
        }
        Ok(())
    }
}
