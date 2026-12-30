//! The mark-compact collector (Offscript).
//!
//! The heap is one space. Objects are bump-allocated from `ALIGN` up to the
//! heap's capacity, exactly as in the copying collector's active semi-space:
//! the object layout (`wasmtime_environ::copying`), the JIT-visible allocation
//! state (`VMCopyingHeapData`) and therefore the compiled code are the copying
//! collector's. There is no reserve semi-space, so the whole capacity holds
//! objects.
//!
//! A collection:
//!
//! 1. marks every object reachable from the roots in a side bitmap that has
//!    one bit per `ALIGN`-byte granule of the heap, setting the bits of every
//!    granule of a live object (a depth-first trace with an explicit stack;
//!    objects without references are never pushed);
//! 2. computes, for each 64-granule block of the bitmap, the address its first
//!    live granule moves to (a prefix sum of the blocks' population counts).
//!    An object's new address is then its block's entry plus the live
//!    granules before it in its block: one load and a population count,
//!    without reading the heap;
//! 3. updates the roots and the list of live `externref`s, and frees the host
//!    data of the dead ones;
//! 4. walks the live objects in address order, updates each one's references
//!    in place and slides it down to its new address. New addresses never
//!    exceed old ones, so an object is moved only after every object below it,
//!    and the objects above it are still intact.
//!
//! Afterwards the live objects are contiguous from `ALIGN`, in allocation
//! order, and allocation continues after them. Collection costs a trace of the
//! live set plus a sequential pass that updates and moves it; the side tables
//! are 1/64 (bitmap) and 1/128 (block table) of the allocated bytes, kept
//! between collections.
//!
//! Like the copying collector, this one needs no read or write barriers, but
//! it moves objects, so compiled code keeps stack maps. The heap's contents
//! are untrusted: every heap access is bounds-checked, and sizes, offsets and
//! references read from the heap are validated before use.

use super::VMArrayRef;
use super::copying::{
    EXTERNREF_FORWARDING_SLOTS, OBJECT_SIZE_OFFSET, TYPE_INDEX_OFFSET, VMCopyingExternRef,
    VMCopyingHeapDataCell, copying_ref, externref_to_copying,
};
use crate::runtime::vm::SendSyncPtr;
use super::huge_heap::HugeHeap;
use super::trace_infos::TraceInfos;
use crate::runtime::vm::{
    ExternRefHostDataId, GarbageCollection, GcHeap, GcProgress, GcRootsIter, GcRuntime,
    GcStoreTraceState, TraceInfo, VMExternRef, VMGcHeader, VMGcRef, VMMemoryDefinition,
};
use crate::{Engine, bail_bug, prelude::*};
use core::{alloc::Layout, any::Any, mem, num::NonZeroU32, ptr::NonNull, sync::atomic::AtomicUsize};
use wasmtime_environ::copying::{
    ALIGN, ARRAY_LENGTH_OFFSET, CARD_SHIFT, CARD_SIZE, CARD_TABLE_BYTES, CopyingTypeLayouts,
    FORWARDING_REF_OFFSET, HEADER_COPIED_BIT, HEADER_SIZE, InlineTraceInfo, MIN_OBJECT_SIZE,
    CARD_TABLE_BELOW_HEAP, UNIKERNEL_FIXED_CARD_TABLE_BASE, UNIKERNEL_FIXED_GC_HEAP_BASE,
};
use wasmtime_environ::{
    GcArrayLayout, GcStructLayout, GcTypeLayouts, POISON, VMGcKind, VMSharedTypeIndex, gc_assert,
};

#[expect(clippy::cast_possible_truncation, reason = "known to not overflow")]
const GC_REF_ARRAY_ELEMS_OFFSET: u32 = ARRAY_LENGTH_OFFSET + (mem::size_of::<u32>() as u32);

/// log2 of the granule, the unit of the mark bitmap: every object starts and
/// ends on an `ALIGN` boundary.
const GRANULE_SHIFT: u32 = ALIGN.trailing_zeros();

/// Granules per bitmap word, and so per block of the forwarding table.
const BLOCK_GRANULES: usize = 64;

/// log2 of the bytes one bitmap word covers.
const BLOCK_SHIFT: u32 = GRANULE_SHIFT + BLOCK_GRANULES.trailing_zeros();

const _: () = {
    assert!(ALIGN.is_power_of_two());
    assert!(MIN_OBJECT_SIZE >= ALIGN);
};

/// References a tracing loop holds after prefetching their objects' headers
/// and before marking them: a mark reads the header (the object's size and
/// trace information), usually a cache miss on a large heap.
const PREFETCH_DEPTH: usize = 8;
const _: () = assert!(PREFETCH_DEPTH.is_power_of_two());

/// Tracing prefetches only in heaps whose objects span at least this many
/// bytes: on splay (269 MB) it shortens collections by about 12%, while on
/// binarytrees (81 MB, marked almost in address order) it lengthens them.
const PREFETCH_MIN_HEAP: u32 = 128 << 20;

/// Objects marked or moved per collection increment.
const OBJECTS_PER_INCREMENT: usize = 16_384;

/// Mark stacks longer than this many entries are released after a
/// collection rather than kept for the next one.
const RETAINED_MARK_STACK_ENTRIES: usize = 64 * 1024;

/// The nursery's size, in a heap of at least four times as much; a smaller
/// heap's nursery is a quarter of it. Measured against 1 and 2 MiB, 4 MiB
/// promotes less of what the parsers, app-json and typescript allocate, for
/// fewer collections and instructions (docs/gc-generational.md).
const NURSERY_BYTES: u32 = 4 << 20;

/// When the minor collections since the last full one have promoted more
/// than this share (percent) of what they collected, after at least
/// `SURVIVAL_MINIMUM_MINORS` of them, the heap stops collecting a nursery
/// until the next full collection: copying what survives is wasted work when
/// most of it does (splay promotes 78% of each 1 MiB, the parsers 30 to 46%).
const SURVIVAL_LIMIT_PERCENT_DEFAULT: u64 = 60;

/// The limit with small integers as immediates (docs/small-integers.md):
/// short-lived Number boxes no longer dilute the survival rate, and at 60
/// tooling-acorn lost its nursery (59 minor collections became 7, resident
/// 48 MB became 88 MB). `OFFSCRIPT_GC_SURVIVAL_LIMIT` overrides either.
const SURVIVAL_LIMIT_PERCENT_SMALL_INTEGERS: u64 = 75;

fn survival_limit_override() -> Option<u64> {
    #[cfg(feature = "std")]
    {
        static LIMIT: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
        return *LIMIT.get_or_init(|| {
            std::env::var("OFFSCRIPT_GC_SURVIVAL_LIMIT")
                .ok()
                .and_then(|v| v.parse().ok())
        });
    }
    #[cfg(not(feature = "std"))]
    None
}

fn survival_limit_percent() -> u64 {
    survival_limit_override().unwrap_or_else(|| {
        if wasmtime_environ::offscript_small_integers() {
            SURVIVAL_LIMIT_PERCENT_SMALL_INTEGERS
        } else {
            SURVIVAL_LIMIT_PERCENT_DEFAULT
        }
    })
}

/// Minor collections that measure survival before it can stop the nursery.
const SURVIVAL_MINIMUM_MINORS: u32 = 4;

/// A large heap with a sparse live set can afford to allocate directly in
/// old space. Keep this path away from the dense heaps that rely on the
/// normal survival threshold (and away from nursery-sized heaps).
const LARGE_NURSERY_EXIT_MIN_CAPACITY: u32 = 32 << 20;
const LARGE_NURSERY_EXIT_MAX_LIVE: u32 = 8 << 20;
const LARGE_NURSERY_EXIT_MIN_SURVIVAL: u64 = 1;

/// After a cycle that stopped the nursery, the nursery stays stopped for
/// this many full collections, then is measured again. Each retry that
/// stops it again doubles the wait, up to `MAX_PRETENURE_RETRY_CYCLES`: a
/// retry compacts and copies what the nursery promotes, which splay-like
/// programs pay for nothing.
const PRETENURE_RETRY_CYCLES: u32 = 4;
const MAX_PRETENURE_RETRY_CYCLES: u32 = 32;

/// A retry that would compact a swept heap first estimates the nursery's
/// survival from the full collection's marking: the share of the last
/// `NURSERY_BYTES` allocated (in the free runs, most recent first) that is
/// marked. Above `SURVIVAL_LIMIT_PERCENT`, the collection sweeps and the
/// nursery stays stopped, as the retry would have stopped it again after a
/// compaction that cost splay 30 to 50 ms more than a sweep. At least this
/// many bytes must have been allocated for the estimate to count.
const RETRY_ESTIMATE_MIN_BYTES: u64 = 1 << 20;

/// A sweeping full collection (one that does not compact) reuses the free
/// runs of at least this many bytes between the live objects; smaller gaps
/// stay unused until a compaction. Compiled code bump-allocates in one run at
/// a time, so each run costs one allocation slow path.
const MIN_HOLE_BYTES: u32 = 4096;

/// A full collection that may sweep compacts instead when the runs it would
/// reuse hold less than this share (percent) of the heap's free bytes.
const SWEEP_MIN_USABLE_PERCENT: u64 = 75;

/// The sweep thresholds, with overrides for tuning and stress tests:
/// `OFFSCRIPT_GC_SWEEP=0` never sweeps; `=1` sweeps whenever a collection
/// may, stops a generational heap's nursery after every minor collection
/// and marks swept heaps of any size incrementally, in slices every 16 KiB
/// (a stress mode: sweeps, compactions, nursery cycles and incremental
/// marking alternate); `OFFSCRIPT_GC_INCREMENTAL=1` marks swept heaps of
/// at least `INCREMENTAL_MIN_LIVE` bytes incrementally, `=0` never;
/// `OFFSCRIPT_GC_VERIFY=1` checks each incremental marking against a full
/// one;
/// `OFFSCRIPT_GC_MIN_HOLE=BYTES` sets `MIN_HOLE_BYTES`.
#[derive(Clone, Copy)]
struct SweepPolicy {
    min_hole: u32,
    usable_percent: u64,
    force_pretenure: bool,
    incremental_min_live: u32,
    slice_bytes: u32,
    /// Stress: slices defer every this many objects to the final pause
    /// (0: none).
    defer_every: u32,
    /// Check every incremental marking against a full marking from the
    /// roots (`OFFSCRIPT_GC_VERIFY=1`).
    verify: bool,
    /// Prefetch referents while tracing heaps whose objects span at least
    /// this many bytes (`PREFETCH_MIN_HEAP`; `OFFSCRIPT_GC_PREFETCH_MIN`;
    /// `OFFSCRIPT_GC_PREFETCH=0`: never).
    prefetch_min_heap: u32,
    /// Print a line per full collection to stderr (`OFFSCRIPT_GC_LOG=1`);
    /// `=2` also prints one per pause of any kind (`log_pause`).
    log: bool,
    log_pauses: bool,
    /// `MARK_START_DIVISOR` (`OFFSCRIPT_GC_MARK_START`).
    mark_start_divisor: u64,
}

fn sweep_policy() -> SweepPolicy {
    let default = SweepPolicy {
        min_hole: MIN_HOLE_BYTES,
        usable_percent: SWEEP_MIN_USABLE_PERCENT,
        force_pretenure: false,
        // Incremental marking is opt-in until its pauses are measured on a
        // quiet host (docs/gc-major.md).
        incremental_min_live: u32::MAX,
        slice_bytes: SLICE_BYTES,
        defer_every: 0,
        verify: false,
        prefetch_min_heap: PREFETCH_MIN_HEAP,
        log: false,
        log_pauses: false,
        mark_start_divisor: MARK_START_DIVISOR,
    };
    #[cfg(feature = "std")]
    {
        static POLICY: std::sync::OnceLock<SweepPolicy> = std::sync::OnceLock::new();
        return *POLICY.get_or_init(|| {
            let mut policy = default;
            match std::env::var("OFFSCRIPT_GC_SWEEP").as_deref() {
                Ok("0") => policy.usable_percent = u64::MAX,
                Ok("1") => {
                    policy.usable_percent = 0;
                    policy.force_pretenure = true;
                    policy.incremental_min_live = 0;
                    policy.slice_bytes = 16 << 10;
                    policy.defer_every = 7;
                }
                _ => {}
            }
            match std::env::var("OFFSCRIPT_GC_INCREMENTAL").as_deref() {
                Ok("0") => policy.incremental_min_live = u32::MAX,
                Ok("1") => policy.incremental_min_live = INCREMENTAL_MIN_LIVE,
                _ => {}
            }
            policy.verify = std::env::var("OFFSCRIPT_GC_VERIFY").as_deref() == Ok("1");
            if let Some(bytes) = std::env::var("OFFSCRIPT_GC_PREFETCH_MIN")
                .ok()
                .and_then(|v| v.parse::<u32>().ok())
            {
                policy.prefetch_min_heap = bytes;
            }
            if std::env::var("OFFSCRIPT_GC_PREFETCH").as_deref() == Ok("0") {
                policy.prefetch_min_heap = u32::MAX;
            }
            let log = std::env::var("OFFSCRIPT_GC_LOG");
            policy.log = matches!(log.as_deref(), Ok("1" | "2"));
            policy.log_pauses = log.as_deref() == Ok("2");
            if let Some(divisor) = std::env::var("OFFSCRIPT_GC_MARK_START")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
            {
                policy.mark_start_divisor = divisor.max(1);
            }
            if let Some(bytes) = std::env::var("OFFSCRIPT_GC_MIN_HOLE")
                .ok()
                .and_then(|v| v.parse::<u32>().ok())
            {
                policy.min_hole = bytes.clamp(2 * ALIGN, 1 << 30).next_multiple_of(ALIGN);
            }
            policy
        });
    }
    #[cfg(not(feature = "std"))]
    default
}

/// Incremental marking (a generational heap, while swept, if the sweep kept
/// at least `INCREMENTAL_MIN_LIVE` bytes: smaller heaps mark quickly in one
/// pause) starts when the free space left is `1 / MARK_START_DIVISOR` of what
/// the sweep freed, or twice what tracing the live set at
/// `SLICE_TRACE_FACTOR` takes plus `PRECLEAN_MARGIN_SLICES` slices if that is
/// more. Objects allocated while it runs survive the cycle (floating
/// garbage), so a later start collects more per cycle, but the slices are
/// then denser: at a factor of 8, splay's runs took 15 ms instead of 1 while
/// marking, which costs its latency score about what one 50 ms pause does.
/// It finishes as soon as the mark stack is empty and the dirty cards were
/// precleaned once.
const INCREMENTAL_MIN_LIVE: u32 = 4 << 20;
const PRECLEAN_MARGIN_SLICES: u64 = 8;
const MARK_START_DIVISOR: u64 = 5;

/// With incremental marking enabled, a heap that grows while its nursery
/// holds objects and survival is high stops the nursery in place
/// (`resize_space`) if its old space holds at least this much: smaller heaps
/// collect quickly anyway, and pdfjs, stopped at 3.6 MiB, ran three more
/// full collections at 4% more peak RSS.
const GROWTH_STOP_MIN_OLD: u32 = 16 << 20;

/// Slices trace the live set and what is allocated while marking runs
/// within this share (percent) of the free space at the start
/// (`StartMarking`).
const MARK_FINISH_PERCENT: u64 = 75;

/// While a swept generational heap allocates, compiled code takes the
/// allocation slow path at least every this many bytes (the space's end is
/// capped), which checks when to start incremental marking and runs its
/// slices.
const SLICE_BYTES: u32 = 256 << 10;

/// The latest start of incremental marking lets slices that trace this many
/// times the bytes allocated between them finish the live set the sweep
/// kept, twice over, before the free space runs out.
const SLICE_TRACE_FACTOR: u64 = 8;

/// Once the mark stack is empty, slices rescan the dirty cards in one pass,
/// this many a slice (precleaning), and the final pause follows the pass: it
/// finds only the cards dirtied since.
const PRECLEAN_CARDS: usize = 1024;

/// Runs after the current one that a swept heap's allocation slow path
/// searches for room, before it tries the top run.
const RUN_SEARCH_LIMIT: usize = 64;

/// Allocations of more than this share of the nursery go to the old space.
const LARGE_OBJECT_NURSERY_FRACTION: u32 = 4;

/// After at least this many minor collections, check for a pending
/// `externref` when old space is getting full. A small live set after an
/// explicit compaction can leave plenty of room, so the collection count
/// alone does not schedule another compaction there.
const MIN_MINORS_BEFORE_SENTINEL_COLLECTION: u32 = 16;
const MINORS_BEFORE_SENTINEL_COLLECTION_WITH_HEADROOM: u32 = 64;
const SENTINEL_HEADROOM_NURSERIES: u32 = 4;

/// A full collection also follows once this many `externref`s were promoted
/// since the last one, or one per this many bytes of its live set if that is
/// more: each dead sentinel keeps a slot of the runtime's weak tables until a
/// full collection reports it.
const MIN_PROMOTED_SENTINELS_BEFORE_COLLECTION: u32 = 4096;
const LIVE_BYTES_PER_PROMOTED_SENTINEL: u32 = 256;

/// The mark-compact collector, and with a nursery, the generational one.
#[derive(Default)]
pub struct MarkCompactCollector {
    layouts: CopyingTypeLayouts,
    generational: bool,
}

impl MarkCompactCollector {
    /// The generational collector: a nursery over the mark-compact heap.
    pub fn generational() -> Self {
        MarkCompactCollector {
            layouts: CopyingTypeLayouts::default(),
            generational: true,
        }
    }
}

unsafe impl GcRuntime for MarkCompactCollector {
    fn layouts(&self) -> &dyn GcTypeLayouts {
        &self.layouts
    }

    fn new_gc_heap(&self, engine: &Engine) -> Result<Box<dyn GcHeap>> {
        let cards = if engine.tunables().unikernel_fixed_gc_heap {
            CardTablePlace::Fixed
        } else if engine.tunables().gc_heap_segment {
            CardTablePlace::BelowHeap
        } else {
            CardTablePlace::Anywhere
        };
        Ok(Box::new(MarkCompactHeap::new(self.generational, cards)?) as _)
    }
}

/// The generational heap's card table: one byte per `CARD_SIZE` bytes of the
/// 32-bit heap index space (8 MiB, committed only where compiled code or the
/// collector touches it), so that every slot a store can reach has a card.
/// Compiled code writes 1 to a card when it stores a reference into a slot in
/// it; minor collections scan and clear the cards of the old space.
struct CardTable {
    /// Dangling while a table below the heap has no heap.
    table: SendSyncPtr<u8>,
    #[cfg(has_virtual_memory)]
    _mmap: Option<crate::runtime::vm::Mmap<crate::runtime::vm::mmap::AlignedLength>>,
    #[cfg(not(has_virtual_memory))]
    _bytes: Box<[u8]>,
}

/// Where compiled code expects the card table.
#[derive(Clone, Copy, Debug, PartialEq)]
enum CardTablePlace {
    /// Where `VMCopyingHeapData::card_table_biased` says.
    Anywhere,
    /// At `UNIKERNEL_FIXED_CARD_TABLE_BASE` (`Tunables::unikernel_fixed_gc_heap`).
    Fixed,
    /// `CARD_TABLE_BELOW_HEAP` bytes below the heap, in its memory's mapping,
    /// which has zero bytes there at first (`Tunables::gc_heap_segment`).
    BelowHeap,
}

/// Bytes beyond the 32-bit index space's cards (a field store may end there).
const CARD_TABLE_SLACK: usize = CARD_TABLE_BELOW_HEAP as usize - CARD_TABLE_BYTES;

impl CardTable {
    fn new(place: CardTablePlace) -> Result<Self> {
        let fixed = place == CardTablePlace::Fixed;
        let len = CARD_TABLE_BYTES + CARD_TABLE_SLACK;
        #[cfg(has_virtual_memory)]
        if place == CardTablePlace::BelowHeap {
            return Ok(CardTable {
                table: SendSyncPtr::new(NonNull::dangling()),
                _mmap: None,
            });
        }
        #[cfg(has_virtual_memory)]
        {
            let mmap = if fixed {
                let len = crate::runtime::vm::HostAlignedByteCount::new_rounded_up(len)?;
                crate::runtime::vm::Mmap::accessible_reserved_at(
                    usize::try_from(UNIKERNEL_FIXED_CARD_TABLE_BASE)?,
                    len,
                    len,
                )?
            } else {
                crate::runtime::vm::Mmap::with_at_least(len)?
            };
            Ok(CardTable {
                table: SendSyncPtr::new(mmap.as_non_null()),
                _mmap: Some(mmap),
            })
        }
        #[cfg(not(has_virtual_memory))]
        {
            if place != CardTablePlace::Anywhere {
                bail!("a card table at a fixed place requires virtual memory");
            }
            let mut bytes = alloc::vec![0u8; len].into_boxed_slice();
            Ok(CardTable {
                table: SendSyncPtr::new(NonNull::new(bytes.as_mut_ptr()).unwrap()),
                _bytes: bytes,
            })
        }
    }

    /// The cards `first .. end` as bytes, which compiled code also writes
    /// (never while the collector runs: a store is single-threaded).
    fn cards(&mut self, first: usize, end: usize) -> &mut [u8] {
        assert!(first <= end && end <= CARD_TABLE_BYTES + CARD_TABLE_SLACK);
        // Safety: in bounds (checked); the table lives as long as `self`.
        unsafe { core::slice::from_raw_parts_mut(self.table.as_ptr().add(first), end - first) }
    }

    /// Whether a card of the heap bytes `start .. end` is marked.
    fn any_marked(&mut self, start: u32, end: u32) -> bool {
        start < end
            && self
                .cards((start >> CARD_SHIFT) as usize, ((end - 1) >> CARD_SHIFT) as usize + 1)
                .iter()
                .any(|&card| card != 0)
    }

    /// Mark the cards of the heap bytes `start .. end`.
    fn mark_range(&mut self, start: u32, end: u32) {
        if start < end {
            let first = (start >> CARD_SHIFT) as usize;
            let last = ((end - 1) >> CARD_SHIFT) as usize;
            self.cards(first, last + 1).fill(1);
        }
    }

    /// Clear the cards entirely inside the heap bytes `start .. end`.
    fn clear_inside(&mut self, start: u32, end: u32) {
        let first = (start as usize).div_ceil(CARD_SIZE as usize);
        let end = (end >> CARD_SHIFT) as usize;
        if first < end {
            self.cards(first, end).fill(0);
        }
    }

    /// Clear the cards of the heap bytes `start .. end` (whole cards).
    fn clear_range(&mut self, start: u32, end: u32) {
        let first = (start >> CARD_SHIFT) as usize;
        let end = (end as usize).div_ceil(CARD_SIZE as usize);
        if first < end {
            self.cards(first, end).fill(0);
        }
    }
}

/// A compacted old generation that a long-lived store may keep in place
/// across a few collections of more recent promotions. An empty bitmap
/// means the next collection beyond the nursery must trace the whole heap.
///
/// At the end of a full compaction all references point into the prefix.
/// Every subsequent store into it dirties the ordinary card, including
/// stores of *old* references. Remember each such card before a minor
/// clears it. We only add bits until the next full collection, so updating
/// a reference in a remembered slot never needs a second write barrier.
#[derive(Default)]
struct Prefix {
    end: u32,
    remembered: Vec<u64>,
    collections: u8,
    /// The prefix has `externref`s: those that die are only found by a full
    /// collection.
    sentinels: bool,
    /// A failed allocation larger than our guaranteed retry space.
    large_pending: bool,
}

impl Prefix {
    const MIN_BYTES: u32 = 8 << 20;
    const MAX_COLLECTIONS: u8 = 16;
    /// The limit while the prefix has `externref`s, whose host data may be
    /// large. With the wait for a sentinel collection, a busy server frees the
    /// data of dead ones after some seconds.
    const MAX_COLLECTIONS_WITH_SENTINELS: u8 = 4;

    /// Whether another tail collection may precede the next full one.
    fn may_stay(&self) -> bool {
        let limit = if self.sentinels {
            Self::MAX_COLLECTIONS_WITH_SENTINELS
        } else {
            Self::MAX_COLLECTIONS
        };
        self.end != 0 && !self.large_pending && self.collections < limit
    }

    fn reset(&mut self, end: u32, sentinels: bool) {
        self.end = end;
        self.collections = 0;
        self.sentinels = sentinels;
        self.large_pending = false;
        let cards = (end as usize).div_ceil(CARD_SIZE as usize);
        let words = cards.div_ceil(64);
        if self.remembered.capacity() > words * 2 {
            self.remembered = Vec::new();
        }
        self.remembered.clear();
        self.remembered.resize(words, 0);
    }

    #[inline]
    fn remember(&mut self, card: usize) {
        if (card << CARD_SHIFT) < self.end as usize {
            self.remembered[card / 64] |= 1 << (card % 64);
        }
    }

    /// Visit exactly the reference slots on remembered cards, including
    /// slots before the boundary on a card shared with the movable tail.
    fn visit<V: SlotVisitor>(
        &self,
        raw: RawHeap,
        crossing: &[u16],
        infos: &mut TraceInfos,
        state: &mut GcStoreTraceState<'_>,
        visitor: &mut V,
    ) -> Result<()> {
        let old = RawHeap { end: self.end, ..raw };
        for (word, &bits) in self.remembered.iter().enumerate() {
            let mut bits = bits;
            while bits != 0 {
                let index = word * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let low = u32::try_from(index)? << CARD_SHIFT;
                let high = low.saturating_add(CARD_SIZE).min(self.end);
                let mut at = if index == 0 {
                    ALIGN
                } else {
                    crossing_start(crossing, index)?
                };
                if at < ALIGN || at > low.max(ALIGN) {
                    bail_bug!("invalid object start for prefix card {index}");
                }
                while at < high {
                    let header = old.object(at)?;
                    for_each_gc_ref_slot_between(
                        &old, at, header, low, high, infos, state, visitor,
                    )?;
                    at += header.1;
                }
            }
        }
        Ok(())
    }

    /// Independently walk all prefix objects, without consulting the crossing
    /// map. Check both the remembered set and, after sliding, the new bounds.
    fn verify(
        &self,
        raw: RawHeap,
        infos: &mut TraceInfos,
        state: &mut GcStoreTraceState<'_>,
    ) -> Result<()> {
        struct Check<'a>(RawHeap, &'a Prefix);
        impl SlotVisitor for Check<'_> {
            fn visit(&mut self, field: u32) -> Result<()> {
                let r = self.0.read_u32(field)?;
                if r >= self.1.end && r & VMGcRef::NOT_IN_HEAP_BITS == 0 {
                    let card = (field >> CARD_SHIFT) as usize;
                    if self.1.remembered[card / 64] & (1 << (card % 64)) == 0 {
                        bail_bug!("unremembered edge from {field:#x} to {r:#x}");
                    }
                    self.0.object(r)?;
                }
                Ok(())
            }
        }
        let mut check = Check(raw, self);
        let mut at = ALIGN;
        while at < self.end {
            let header = raw.object(at)?;
            for_each_gc_ref_slot(&raw, at, header, infos, state, &mut check)?;
            at += header.1;
        }
        if at != self.end {
            bail_bug!("mature generation ends inside an object");
        }
        Ok(())
    }
}

/// The generational heap's nursery and remembered set
/// (`Collector::Generational`). The old space is `ALIGN .. old_end`, dense
/// (allocated in address order by promotion, large-object allocation and the
/// mark-compact slide); the nursery is `start .. capacity` at the top of the
/// heap, and the JIT-visible bump pointer allocates there.
struct Nursery {
    /// The start of the nursery.
    start: u32,
    /// The end of the old space's objects.
    old_end: u32,
    /// The live bytes after the last full collection (`post_gc_live_bytes`).
    major_live: u32,
    tail_collections: bool,
    prefix: Prefix,
    cards: CardTable,
    /// For each card of the old space, where the object that covers the
    /// card's first byte starts (`crossing_start`; card 0: the first object).
    /// Only minor collections read it, so it is not rebuilt while the
    /// nursery is stopped (`crossing_valid`).
    crossing: Vec<u16>,
    /// The crossing map describes the old space.
    crossing_valid: bool,
    /// The `externref`s allocated since the last collection.
    young_extern_refs: Option<VMExternRef>,
    /// The next collection is a full one (`request_full_collection`).
    full_requested: bool,
    minors_since_major: u32,
    promoted_extern_refs: u32,
    /// Bytes the minor collections since the last full one found in the
    /// nursery, and promoted.
    collected_since_major: u64,
    promoted_since_major: u64,
    /// Old-space bytes covered by dirty cards since the last full collection.
    scanned_since_major: u64,
    /// Survival was high: until the next full collection, the nursery is all
    /// the free space, so collections are full ones.
    pretenure: bool,
    /// The minor collections since the last full one, or before it if none
    /// ran since, promoted more than `SURVIVAL_LIMIT_PERCENT` (however few).
    high_survival: bool,
    /// Full collections since survival was last measured high.
    pretenure_streak: u32,
    /// Full collections between retries of the nursery while it is stopped.
    retry_cycles: u32,
    /// The last scheduled retry was skipped (`RETRY_ESTIMATE_MIN_BYTES`).
    retry_skipped: bool,
    /// Optional explicit nursery byte ceiling (`Store::set_gc_nursery_size`).
    size_override: Option<u32>,
}

impl Nursery {
    /// Whether the nursery stays stopped after the next full collection: after
    /// a cycle with high survival, it keeps allocating in the old space and
    /// measures the nursery again only every few cycles.
    fn pretenure_after_full(&self) -> (bool, u32) {
        let streak = if self.pretenure { self.pretenure_streak + 1 } else { 0 };
        (self.pretenure && streak % self.retry_cycles != 0, streak)
    }

    /// Update the nursery's state for a full collection that just finished;
    /// `skipped_retry`: it was a retry that estimated survival high and kept
    /// the nursery stopped.
    fn note_full(&mut self, skipped_retry: bool) {
        let (pretenure, streak) = self.pretenure_after_full();
        // The last full collection retried the nursery: wait longer before
        // the next retry if survival stopped it again. A skipped retry cost
        // nothing, so it does not lengthen the wait.
        if self.pretenure_streak != 0
            && self.pretenure_streak % self.retry_cycles == 0
            && !self.retry_skipped
        {
            self.retry_cycles = if self.pretenure {
                (self.retry_cycles * 2).min(MAX_PRETENURE_RETRY_CYCLES)
            } else {
                PRETENURE_RETRY_CYCLES
            };
        }
        self.retry_skipped = skipped_retry;
        self.pretenure = pretenure || skipped_retry;
        self.pretenure_streak = streak;
    }

    fn new(card_table: CardTablePlace) -> Result<Self> {
        Ok(Nursery {
            start: 0,
            old_end: ALIGN,
            major_live: 0,
            tail_collections: false,
            prefix: Prefix::default(),
            cards: CardTable::new(card_table)?,
            crossing: Vec::new(),
            crossing_valid: true,
            young_extern_refs: None,
            full_requested: false,
            minors_since_major: 0,
            promoted_extern_refs: 0,
            collected_since_major: 0,
            promoted_since_major: 0,
            scanned_since_major: 0,
            pretenure: false,
            high_survival: false,
            pretenure_streak: 0,
            retry_cycles: PRETENURE_RETRY_CYCLES,
            retry_skipped: false,
            size_override: None,
        })
    }
}

/// Record the old-space objects placed in address order in the crossing map.
/// `next_card` is the first card start at or after the next object, so an
/// object that covers no card start costs one comparison.
struct CrossingWriter {
    next_card: u32,
}

impl CrossingWriter {
    /// For objects placed from `at` on.
    fn new(at: u32) -> Self {
        CrossingWriter {
            next_card: at.checked_next_multiple_of(CARD_SIZE).unwrap_or(u32::MAX),
        }
    }

    /// The object `at .. at + size`, the next one in address order.
    #[inline(always)]
    fn note(&mut self, crossing: &mut [u16], at: u32, size: u32) -> Result<()> {
        let end = at + size;
        if end > self.next_card {
            note_old_object(crossing, at, size)?;
            self.next_card = end.checked_next_multiple_of(CARD_SIZE).unwrap_or(u32::MAX);
        }
        Ok(())
    }
}

/// A crossing map entry: how many granules before its card's first byte the
/// object covering that byte starts, or `CROSSING_FAR`: further than that,
/// and the entry `CROSSING_FAR_CARDS` cards earlier, whose first byte the same
/// object covers, says where.
const CROSSING_FAR: u16 = u16::MAX;
const CROSSING_FAR_CARDS: usize = 1023;
const _: () = assert!(
    (CROSSING_FAR_CARDS as u64) << CARD_SHIFT < (CROSSING_FAR as u64) << GRANULE_SHIFT
);

/// Record, for each card whose first byte the old-space object `at .. at +
/// size` covers, that the object starts at `at`.
#[inline(always)]
fn note_old_object(crossing: &mut [u16], at: u32, size: u32) -> Result<()> {
    let first = at.div_ceil(CARD_SIZE) as usize;
    let last = ((at + size - 1) >> CARD_SHIFT) as usize;
    if first <= last {
        let Some(cards) = crossing.get_mut(first..=last) else {
            bail_bug!("old-space object {at:#x} outside the crossing map");
        };
        for (card, entry) in (first..).zip(cards) {
            let granules = ((card << CARD_SHIFT) - at as usize) >> GRANULE_SHIFT;
            *entry = u16::try_from(granules).map_or(CROSSING_FAR, |g| g.min(CROSSING_FAR));
        }
    }
    Ok(())
}

/// The start of the old-space object that covers the first byte of `card`.
fn crossing_start(crossing: &[u16], mut card: usize) -> Result<u32> {
    loop {
        let Some(&entry) = crossing.get(card) else {
            bail_bug!("card {card} outside the crossing map");
        };
        if entry != CROSSING_FAR {
            let start = (card << CARD_SHIFT) - (usize::from(entry) << GRANULE_SHIFT);
            return Ok(u32::try_from(start)?);
        }
        if card < CROSSING_FAR_CARDS {
            bail_bug!("crossing map points before the heap");
        }
        card -= CROSSING_FAR_CARDS;
    }
}

/// Round a raw GC-heap byte length down to a usable capacity.
fn round_down_heap_capacity(current_length: usize) -> u32 {
    let len = u32::try_from(current_length).unwrap_or(u32::MAX);
    len & !(ALIGN - 1)
}

/// Whether an object whose header word is `word` has references to trace.
#[inline(always)]
fn has_gc_edges(word: u32) -> bool {
    match InlineTraceInfo::decode(word & VMGcKind::UNUSED_MASK) {
        InlineTraceInfo::Struct { gc_ref_bitmap } => gc_ref_bitmap != 0,
        InlineTraceInfo::Array { elems_are_gc_refs } => elems_are_gc_refs,
        InlineTraceInfo::OutOfLine => true,
    }
}

/// A free run of a swept heap: `start .. end` was free after the sweep, and
/// `start .. next` has been allocated since.
#[derive(Clone, Copy, Debug)]
struct Run {
    start: u32,
    next: u32,
    end: u32,
}

/// The free space after a sweeping full collection, which leaves the live
/// objects where they are: runs between them, and the top run up to the
/// capacity. Compiled code bump-allocates in the current run (from the bump
/// pointer to the space's end); the allocation slow path moves on to the next
/// run that fits, or carves a large object from a later one. What is left of
/// the runs before the current one stays unused until the next collection.
struct Holes {
    /// In address order; the last one ends at the capacity (it may be empty).
    runs: Vec<Run>,
    /// The run being bump-allocated in (its `next` is the bump pointer).
    current: usize,
    /// The free bytes of the runs after the current one.
    free_after: u64,
    /// The free bytes of all runs after the sweep.
    free_at_sweep: u64,
    /// The bytes of the objects the sweep kept, without the gaps between
    /// them too small to reuse: the heap's growth decisions use this live
    /// set, as after a compaction.
    live: u32,
}

impl Holes {
    /// The bytes allocated in the runs, most recent first, up to `window`,
    /// and how many of them `live` marks: the current run up to `bump`,
    /// then the runs before it. Objects carved from later runs are large
    /// and not counted.
    fn recent_survival(&self, bump: u32, live: &[u64], window: u64) -> (u64, u64) {
        let (mut allocated, mut marked) = (0u64, 0u64);
        for (i, run) in self.runs[..=self.current].iter().enumerate().rev() {
            let end = if i == self.current { bump } else { run.next };
            let start = u64::from(end).saturating_sub(window - allocated).max(u64::from(run.start));
            let end = u64::from(end);
            if end <= start {
                continue;
            }
            allocated += end - start;
            marked += marked_granules(
                live,
                (start >> GRANULE_SHIFT) as usize,
                (end >> GRANULE_SHIFT) as usize,
            ) << GRANULE_SHIFT;
            if allocated >= window {
                break;
            }
        }
        (allocated, marked)
    }
}

/// Incremental marking of a swept generational heap, from the collection
/// that starts it (it marks the roots) to the one that finishes it. In
/// between, allocation slow paths trace slices of the mark stack and the
/// objects allocated since, and the write barrier marks the cards of every
/// reference store. The final collection marks the roots again, traces the
/// rest of the new objects and the marked objects of dirty cards (found from
/// `MarkCompactHeap::starts`), then finishes as a full collection: an
/// incremental update scheme, so objects that die during marking survive
/// until the next cycle.
struct IncrementalMark {
    /// For each run, the end of its allocated prefix whose objects are
    /// marked and traced (or queued): what the run held when marking
    /// started, then what slices traced.
    traced: Vec<u32>,
    /// For each run, the end of its allocated prefix at the previous slice.
    /// A slice traces new objects only up to there: by then every object
    /// below is initialized, even one a host allocation fills in after the
    /// next allocation.
    seen: Vec<u32>,
    /// The first run allocated in since marking started.
    first_run: usize,
    /// Marked objects with out-of-line trace information that the heap has
    /// not cached (`ool_offsets`); the final collection traces them.
    deferred: Vec<u32>,
    /// Bytes of objects a slice traces.
    slice_budget: u64,
    /// `allocated_bytes` at the last slice, and at the start of marking.
    allocated_at_slice: u64,
    allocated_at_start: u64,
    /// Where precleaning continues: a card index.
    card_cursor: usize,
}

/// A mark-compact heap.
struct MarkCompactHeap {
    /// For every type that we have allocated in this heap, how do we trace it?
    trace_infos: TraceInfos,

    /// Offscript: where the card table is.
    card_table: CardTablePlace,

    /// Count of how many no-gc scopes we are currently within.
    no_gc_count: u64,

    /// Huge pages for a generational heap that has settled. In front of
    /// `memory`, so that dropping the heap cancels the work in there first.
    huge: HugeHeap,

    /// The storage for the GC heap itself.
    memory: Option<crate::vm::Memory>,

    /// The cached `VMMemoryDefinition` for `self.memory`.
    vmmemory: Option<VMMemoryDefinition>,

    /// JIT-accessible allocation state: the bump pointer and the end of the
    /// space (the heap's capacity). Compiled code bumps the pointer.
    vmctx_data: VMCopyingHeapDataCell,

    /// The `externref`s in the heap, an intrusive list through their
    /// `next_extern_ref` fields.
    extern_ref_head: Option<VMExternRef>,

    /// The mark bitmap of the collection in progress or the last one: bit `i`
    /// of word `w` is the granule at byte `(64 w + i) * ALIGN`.
    live: Vec<u64>,

    /// For each bitmap word, the address its first live granule moves to.
    block_base: Vec<u32>,

    /// Marked objects whose references are not traced yet.
    mark_stack: Vec<u32>,

    /// The generational collector's nursery; `None` for plain mark-compact.
    nursery: Option<Box<Nursery>>,

    /// The free runs after a sweeping full collection; `None` after a
    /// compacting one (the free space is then one range above the objects).
    /// While there are runs, the bitmap describes the objects the sweep
    /// kept.
    holes: Option<Box<Holes>>,

    /// The next full collection compacts (`request_full_collection`).
    compact_requested: bool,

    /// Incremental marking in progress (`IncrementalMark`).
    marking: Option<Box<IncrementalMark>>,

    /// The next allocation libcall collects first (`collection_due`): to
    /// start incremental marking, or to finish it.
    collect_due: bool,

    /// During incremental marking, a bit for the first granule of each
    /// object marked (the layout of `live`): dirty cards' objects.
    starts: Vec<u64>,

    /// The reference offsets of types with out-of-line trace information,
    /// for incremental marking slices, which run without the store's trace
    /// state. Filled by the collections that finish incremental marking.
    ool_offsets: crate::hash_map::HashMap<u32, Box<[u32]>>,

    sweep_policy: SweepPolicy,

    /// Event counters (`statistics`).
    stats: Statistics,
}

/// Counters of full and minor collections, for diagnostics.
#[derive(Default)]
struct Statistics {
    tail_collections: u64,
    tail_nanoseconds: u64,
    max_tail_nanoseconds: u64,
    full_collections: u64,
    full_nanoseconds: u64,
    max_full_nanoseconds: u64,
    minor_collections: u64,
    minor_nanoseconds: u64,
    max_minor_nanoseconds: u64,
    promoted_bytes: u64,
    cards_scanned: u64,
    /// Full collections that swept instead of compacting.
    sweeps: u64,
    /// Allocation slow paths that moved to another free run of a swept heap.
    hole_switches: u64,
    /// Heap growths that stopped a non-empty nursery (`resize_space`).
    growth_stops: u64,
    /// Nursery retries that swept instead (`RETRY_ESTIMATE_MIN_BYTES`).
    retries_skipped: u64,
    /// Time in full collections' address computation (or sweep) and slide;
    /// the rest of `full_nanoseconds` is marking.
    forward_nanoseconds: u64,
    slide_nanoseconds: u64,
    /// Incremental marking: cycles started, slices, their time and the
    /// longest, objects deferred to the final collection, and the dirty
    /// cards it rescanned.
    incremental_marks: u64,
    slices: u64,
    slice_nanoseconds: u64,
    max_slice_nanoseconds: u64,
    deferred_objects: u64,
    cards_rescanned: u64,
    cards_precleaned: u64,
    /// The final collections' marking (from the roots to the end of the
    /// mark stack).
    final_mark_nanoseconds: u64,
    /// The final collections of incremental marking (part of the full
    /// collections' counts and times).
    final_nanoseconds: u64,
    max_final_nanoseconds: u64,
}

/// A clock for the statistics, where there is one.
#[derive(Clone, Copy)]
struct Clock(#[cfg(feature = "std")] std::time::Instant);

/// The live set a full collection reports for growth decisions: what it
/// kept, without what was allocated while incremental marking ran (at most
/// half of it).
fn live_for_growth(kept: u32, marking_allocated: u64) -> u32 {
    let floating = u32::try_from(marking_allocated).unwrap_or(u32::MAX);
    kept - floating.min(kept / 2)
}

/// With `OFFSCRIPT_GC_LOG=2`: one stderr line per pause, its kind, its end
/// (microseconds since the Unix epoch, to match against a program's
/// `Date.now()`) and its length (microseconds).
fn log_pause(policy: &SweepPolicy, kind: &str, nanoseconds: u64) {
    #[cfg(feature = "std")]
    if policy.log_pauses {
        let end = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_micros());
        std::eprintln!("OFFSCRIPT_GC_PAUSE {kind} {end} {}", nanoseconds / 1000);
    }
    #[cfg(not(feature = "std"))]
    let _ = (policy, kind, nanoseconds);
}

impl Clock {
    fn start() -> Self {
        Clock(
            #[cfg(feature = "std")]
            std::time::Instant::now(),
        )
    }

    fn nanoseconds(self) -> u64 {
        #[cfg(feature = "std")]
        return u64::try_from(self.0.elapsed().as_nanos()).unwrap_or(u64::MAX);
        #[cfg(not(feature = "std"))]
        return 0;
    }
}

impl MarkCompactHeap {
    #[cold]
    fn alloc_author_struct_or_exn(
        &mut self,
        ty: VMSharedTypeIndex,
        layout: &GcStructLayout,
    ) -> Result<Result<VMGcRef, u64>> {
        let kind = if layout.is_exception {
            VMGcKind::ExnRef
        } else {
            VMGcKind::StructRef
        };
        let mut header = VMGcHeader::from_kind_and_index(kind, ty);
        header.set_reserved_u26(InlineTraceInfo::r#struct(layout).encode());
        let result=self.alloc_raw(header, layout.layout())?;
        if let Ok(reference)=&result {if layout.offscript_wrapper {let offset=layout.fields.last().unwrap().offset;self.raw_heap(self.objects_end()).write_u32(reference.heap_index()?.get()+offset,0)?;}}
        Ok(result)
    }

    #[cold]
    fn alloc_author_array(
        &mut self,
        ty: VMSharedTypeIndex,
        length: u32,
        layout: &GcArrayLayout,
    ) -> Result<Result<VMArrayRef, u64>> {
        let mut header = VMGcHeader::from_kind_and_index(VMGcKind::ArrayRef, ty);
        header.set_reserved_u26(InlineTraceInfo::array(layout).encode());
        let private_wrapper=layout.offscript_wrapper;
        let layout = layout
            .layout(length)
            .ok_or_else(|| crate::Trap::AllocationTooLarge)?;
        let gc_ref = match self.alloc_raw(header, layout)? {
            Err(n) => return Ok(Err(n)),
            Ok(gc_ref) => gc_ref,
        };
        let at = gc_ref.heap_index()?.get() + ARRAY_LENGTH_OFFSET;
        self.raw_heap(self.objects_end()).write_u32(at, length)?;
        if private_wrapper {self.raw_heap(self.objects_end()).write_u32(gc_ref.heap_index()?.get()+16,0)?;}
        Ok(Ok(gc_ref.into_arrayref_unchecked()))
    }

    /// Granule zero never holds an object. Let non-nullable `ref.test`
    /// read its header: no kind matches zero, and the reserved shared type
    /// index cannot equal a registered type (including type zero). Install
    /// this after poisoning on attach or growth, even for recycled memory.
    fn initialize_null_header(&mut self) {
        const _: () = {
            assert!(wasmtime_environ::VM_GC_HEADER_KIND_OFFSET == 0);
            assert!(TYPE_INDEX_OFFSET == 4);
            assert!(wasmtime_environ::VM_GC_HEADER_SIZE == 8 && ALIGN >= 8);
        };
        if let Some(header) = self.heap_slice_mut().get_mut(..8) {
            header[..4].fill(0);
            header[4..].copy_from_slice(&VMSharedTypeIndex::default().bits().to_le_bytes());
        }
    }

    fn new(generational: bool, card_table: CardTablePlace) -> Result<Self> {
        log::trace!(
            "allocating new mark-compact heap (generational: {generational}, \
             cards: {card_table:?})"
        );
        let vmctx_data = VMCopyingHeapDataCell::default();
        let nursery = if generational {
            Some(Box::new(Nursery::new(card_table)?))
        } else {
            None
        };
        Ok(Self {
            trace_infos: TraceInfos::new(),
            card_table,
            no_gc_count: 0,
            memory: None,
            vmmemory: None,
            vmctx_data,
            extern_ref_head: None,
            live: Vec::new(),
            block_base: Vec::new(),
            mark_stack: Vec::new(),
            nursery,
            holes: None,
            compact_requested: false,
            marking: None,
            collect_due: false,
            starts: Vec::new(),
            ool_offsets: Default::default(),
            sweep_policy: sweep_policy(),
            huge: HugeHeap::default(),
            stats: Statistics::default(),
        })
    }

    /// Put an empty nursery at the top of the heap: `NURSERY_BYTES`, or a
    /// quarter of a smaller heap, and never over the old space (where the
    /// old space has grown into its place, the nursery is smaller, down to
    /// nothing, and allocation fails until the heap grows).
    fn place_nursery(&mut self, capacity: u32) {
        let n = self.nursery.as_deref_mut().unwrap();
        let size = match n.size_override {
            Some(override_bytes) => override_bytes.min(capacity) & !(CARD_SIZE - 1),
            None => (capacity / 4).min(NURSERY_BYTES) & !(CARD_SIZE - 1),
        };
        let floor = n.old_end.checked_next_multiple_of(CARD_SIZE).unwrap_or(capacity);
        let start = if n.pretenure {
            floor.min(capacity)
        } else {
            capacity.saturating_sub(size).max(floor).min(capacity)
        };
        n.start = start;
        n.crossing.resize((capacity >> CARD_SHIFT) as usize + 1, 0);
        self.vmctx_data.set_active_space_end(capacity);
        self.set_bump_ptr(start);
    }

    /// The nursery's bytes in use.
    fn nursery_used(&self) -> u32 {
        let n = self.nursery.as_deref().unwrap();
        self.bump_ptr() - n.start
    }

    fn bump_ptr(&self) -> u32 {
        self.vmctx_data.bump_ptr()
    }

    fn set_bump_ptr(&mut self, val: u32) {
        self.vmctx_data.set_bump_ptr(val);
    }

    fn space_end(&self) -> u32 {
        self.vmctx_data.active_space_end()
    }

    fn capacity(&self) -> u32 {
        round_down_heap_capacity(self.vmmemory.as_ref().unwrap().current_length())
    }

    /// Extend the space to the heap's capacity, and start allocating after
    /// the reserved null index if nothing has been allocated yet.
    fn resize_space(&mut self) {
        let capacity = self.capacity();
        debug_assert!(self.bump_ptr() <= capacity);
        offscript_advise_hugepages(self.vmmemory.as_ref().unwrap().base.as_ptr(), capacity as usize);
        if let Some(n) = self.nursery.as_deref_mut() {
            // Growth can satisfy a large allocation without collecting.
            n.prefix.large_pending = false;
            // Compiled code finds a slot's card from its native address, so
            // the card table's address is biased by the heap's base, whenever
            // the memory is attached or replaced (it may move as it grows).
            let base = self.vmmemory.as_ref().unwrap().base.as_ptr() as usize;
            assert!(base.is_multiple_of(CARD_SIZE as usize));
            if self.card_table == CardTablePlace::BelowHeap {
                // `MmapMemory` made these bytes accessible.
                let table = base - CARD_TABLE_BELOW_HEAP as usize;
                n.cards.table = SendSyncPtr::new(NonNull::new(table as *mut u8).unwrap());
            }
            let biased = (n.cards.table.as_ptr() as usize).wrapping_sub(base >> CARD_SHIFT);
            // Compiled code with `unikernel_fixed_gc_heap` assumes a zero
            // bias (both addresses are fixed), and never reads this field.
            debug_assert!(
                self.card_table != CardTablePlace::Fixed || (base as u64 == UNIKERNEL_FIXED_GC_HEAP_BASE && biased == 0),
                "unikernel fixed GC heap requires a zero-bias card table \
                 (heap {base:#x}, biased {biased:#x})"
            );
            self.vmctx_data.set_card_table_biased(biased);
            if self.holes.is_some() {
                n.crossing.resize((capacity >> CARD_SHIFT) as usize + 1, 0);
                self.grow_holes(capacity);
                return;
            }
            // A fresh heap, or an empty nursery: put it at the new top.
            // Otherwise the nursery extends to the new capacity (a grown heap
            // needs no collection first), and the next collection, minor if
            // the old space has room for it, puts it back at the top.
            if self.vmctx_data.bump_ptr() == n.start {
                self.place_nursery(capacity);
            } else if n.high_survival
                && !n.full_requested
                && capacity - n.start > n.start - n.old_end
                && self.sweep_policy.incremental_min_live != u32::MAX
                && (n.old_end >= GROWTH_STOP_MIN_OLD || self.sweep_policy.force_pretenure)
            {
                // The extended nursery would outgrow the old space's room,
                // so its next collection would be a full compaction; with
                // survival high, stop the nursery now instead, and that
                // collection sweeps (and may mark incrementally). Each step
                // of splay's growing heap was a 45 to 88 ms compaction.
                n.crossing.resize((capacity >> CARD_SHIFT) as usize + 1, 0);
                n.pretenure = true;
                #[cfg(feature = "std")]
                if self.sweep_policy.log {
                    std::eprintln!(
                        "OFFSCRIPT_GC_GROWTH_STOP {{\"capacity\":{capacity},\"old\":{},\"young\":{},\"collected\":{},\"promoted\":{},\"minors\":{}}}",
                        n.old_end,
                        self.vmctx_data.bump_ptr() - n.start,
                        n.collected_since_major,
                        n.promoted_since_major,
                        n.minors_since_major,
                    );
                }
                self.stats.growth_stops += 1;
                self.stop_nursery_in_place();
            } else {
                n.crossing.resize((capacity >> CARD_SHIFT) as usize + 1, 0);
                self.vmctx_data.set_active_space_end(capacity);
            }
            return;
        }
        if self.holes.is_some() {
            self.grow_holes(capacity);
            return;
        }
        self.vmctx_data.set_active_space_end(capacity);
        if self.bump_ptr() == 0 && capacity >= ALIGN {
            // `VMGcRef` is a `NonZeroU32`: index 0 is never an object.
            self.set_bump_ptr(ALIGN);
        }
    }

    /// The heap's bytes for one collection increment: the memory's base and
    /// length (which cannot change while the collector runs) and the end of
    /// the objects being collected.
    fn raw_heap(&self, end: u32) -> RawHeap {
        let vmmemory = self.vmmemory.as_ref().unwrap();
        let len = vmmemory.current_length();
        // Objects end at or below the bump pointer, which is inside the heap
        // and aligned. `RawHeap`'s unchecked accesses rely on this.
        assert!(end as usize <= len && end.is_multiple_of(ALIGN));
        RawHeap {
            base: vmmemory.base.as_ptr(),
            len,
            end,
        }
    }

    /// Prefer the old space for large objects on a dense generational heap.
    fn allocate_large(&mut self, size: u32) -> Result<Option<u32>> {
        debug_assert!(self.holes.is_none());
        let n = self.nursery.as_deref().unwrap();
        let at = n.old_end;
        let Some(end) = at.checked_add(size) else {
            return Ok(None);
        };
        let crosses_boundary = end > n.start;
        if crosses_boundary {
            // Growth with live young objects extends only the nursery.
            if let Some(index) = self.allocate(size) {
                return Ok(Some(index));
            }
            // After compaction or growth the free tail may be split into
            // two regions, neither large enough on its own. Only an empty
            // nursery lets us treat the whole tail as contiguous old space.
            if self.nursery_used() != 0 || end > self.space_end() {
                return Ok(None);
            }
        }

        let n = self.nursery.as_deref_mut().unwrap();
        note_old_object(&mut n.crossing, at, size)?;
        // Compiled code initializes a new object without barriers,
        // and its references may be young: its cards start marked.
        n.cards.mark_range(at, end);
        n.old_end = end;
        if crosses_boundary {
            // Restore a card-aligned nursery and its JIT bump pointer.
            self.place_nursery(self.space_end());
        }
        Ok(Some(at))
    }

    /// A swept heap grew: its top run extends to the new capacity.
    fn grow_holes(&mut self, capacity: u32) {
        let h = self.holes.as_deref_mut().unwrap();
        let last = h.runs.len() - 1;
        let top = &mut h.runs[last];
        debug_assert!(top.end <= capacity);
        let grown = capacity - top.end;
        top.end = capacity;
        if h.current != last {
            h.free_after += u64::from(grown);
        }
        if self.marking.is_some() {
            let words = (capacity as usize).div_ceil(1 << BLOCK_SHIFT);
            self.live.resize(words, 0);
            self.starts.resize(words, 0);
        }
        self.cap_space_end();
    }

    /// The end of the allocated objects: the bump pointer, unless a swept
    /// heap allocates in a run below the top one.
    fn objects_end(&self) -> u32 {
        match self.holes.as_deref() {
            Some(h) if h.current + 1 < h.runs.len() => h.runs[h.runs.len() - 1].next,
            _ => self.bump_ptr(),
        }
    }

    /// Allocate `size` bytes, which do not fit in the current run, in a later
    /// run of a swept heap (one of the next `RUN_SEARCH_LIMIT` with room, or
    /// the top one): a large object is carved from it and allocation
    /// continues in the current run; otherwise allocation moves on to it.
    fn allocate_in_holes(&mut self, size: u32) -> Option<u32> {
        let bump = self.bump_ptr();
        let min_hole = self.sweep_policy.min_hole;
        let h = self.holes.as_deref_mut()?;
        let first = h.current + 1;
        let last = h.runs.len() - 1;
        let fits = |r: &Run| r.end - r.next >= size;
        let next = match h.runs.get(first..)?.iter().take(RUN_SEARCH_LIMIT).position(fits) {
            Some(i) => first + i,
            None if first <= last && fits(&h.runs[last]) => last,
            None => return None,
        };
        if size > min_hole {
            let run = &mut h.runs[next];
            let at = run.next;
            run.next += size;
            h.free_after -= u64::from(size);
            return Some(at);
        }
        let current = h.current;
        h.runs[current].next = bump;
        for r in &h.runs[first..=next] {
            h.free_after -= u64::from(r.end - r.next);
        }
        h.current = next;
        let run = h.runs[next];
        self.stats.hole_switches += 1;
        self.vmctx_data.set_active_space_end(run.end);
        self.set_bump_ptr(run.next);
        self.allocate(size)
    }

    /// A swept heap's allocation slow path: an object does not fit below the
    /// space's end, which may be a cap below the current run's end. Run an
    /// incremental marking slice, or decide to start marking; then allocate
    /// in the current run or a later one, and cap the space's end again.
    fn allocate_swept(&mut self, size: u32) -> Result<Option<u32>> {
        if self.marking.is_some() && !self.collect_due {
            // Slices keep pace with allocation: one per `slice_bytes`
            // allocated, tracing in proportion. In a fragmented heap every
            // move to the next free run takes this path too, and a fixed
            // budget each time made marking catch up within a few small
            // runs: one long pause in all but name.
            let allocated = self.allocated_bytes() as u64;
            let m = self.marking.as_deref().unwrap();
            let due = allocated.saturating_sub(m.allocated_at_slice);
            let slice = u64::from(self.sweep_policy.slice_bytes);
            if due >= slice {
                let budget = m.slice_budget.saturating_mul(due) / slice;
                self.mark_slice(budget)?;
                self.marking.as_deref_mut().unwrap().allocated_at_slice = allocated;
            }
        }
        let run_end = self.run_end();
        self.vmctx_data.set_active_space_end(run_end);
        let index = match self.allocate(size) {
            Some(index) => Some(index),
            None => self.allocate_in_holes(size),
        };
        match index {
            // A collection follows; it is a full one (or finishes marking).
            None => self.collect_due = false,
            Some(_) if self.marking.is_none() && !self.collect_due => {
                let h = self.holes.as_deref().unwrap();
                let free = h.free_after + u64::from(self.run_end() - self.bump_ptr());
                let slice = u64::from(self.sweep_policy.slice_bytes);
                let start = (2 * u64::from(h.live) / SLICE_TRACE_FACTOR
                    + PRECLEAN_MARGIN_SLICES * slice)
                    .max(h.free_at_sweep / self.sweep_policy.mark_start_divisor)
                    .min(h.free_at_sweep / 4 * 3);
                if self.nursery.is_some()
                    && h.live >= self.sweep_policy.incremental_min_live
                    && free <= start
                {
                    self.collect_due = true;
                }
            }
            Some(_) => {}
        }
        self.cap_space_end();
        Ok(index)
    }

    /// A minor collection stopped the nursery (survival is high) of a dense
    /// heap: until the next full collection, allocate in one free run, as if
    /// a sweep had kept everything below it. The run starts at the first
    /// object, so its allocated prefix is the whole old space (`walk_objects`,
    /// with an empty mark bitmap); marking treats that prefix as it treats
    /// the objects a sweep kept. The next full collection then sweeps (or
    /// compacts) as after a sweep, and may mark incrementally
    /// (`allocate_swept`) instead of pausing for the whole marking, as it did
    /// after every nursery retry.
    ///
    /// A heap that grows while its nursery holds objects stops it in place
    /// (`resize_space`): two runs, the old space (its free end abandoned)
    /// and the nursery's objects up to the new capacity.
    fn stop_nursery_in_place(&mut self) {
        let capacity = self.capacity();
        let bump = self.bump_ptr();
        let n = self.nursery.as_deref_mut().unwrap();
        debug_assert!(n.pretenure && self.holes.is_none() && self.marking.is_none());
        let old_end = n.old_end.max(ALIGN);
        let young = bump - n.start;
        // As after a sweep: no crossing map, no cards (incremental marking
        // clears them when it starts), and the current run is the young
        // space for `externref` lists (`n.start`).
        let runs = if young == 0 {
            n.start = old_end;
            vec![Run {
                start: ALIGN,
                next: old_end,
                end: capacity,
            }]
        } else {
            vec![
                Run {
                    start: ALIGN,
                    next: old_end,
                    end: n.start,
                },
                Run {
                    start: n.start,
                    next: bump,
                    end: capacity,
                },
            ]
        };
        n.old_end = old_end;
        n.crossing_valid = false;
        n.prefix = Prefix::default();
        n.cards.clear_range(0, capacity);
        self.live.clear();
        let current = runs.len() - 1;
        let next = runs[current].next;
        // Marking traces at most what is allocated.
        let live = old_end + young;
        self.holes = Some(Box::new(Holes {
            runs,
            current,
            free_after: 0,
            free_at_sweep: u64::from(capacity - next),
            live,
        }));
        self.vmctx_data.set_active_space_end(capacity);
        self.set_bump_ptr(next);
        self.cap_space_end();
    }

    /// The end of a swept heap's current run.
    fn run_end(&self) -> u32 {
        let h = self.holes.as_deref().unwrap();
        h.runs[h.current].end
    }

    /// A swept generational heap that may mark incrementally has its space
    /// end at most `slice_bytes` above the bump pointer, so that compiled code takes the allocation slow path
    /// regularly; or at the bump pointer while a collection is due, so that
    /// the next allocation takes the libcall that collects.
    fn cap_space_end(&mut self) {
        let run_end = self.run_end();
        let bump = self.bump_ptr();
        let incremental = self.nursery.is_some()
            && (self.marking.is_some()
                || self.holes.as_deref().unwrap().live >= self.sweep_policy.incremental_min_live);
        let end = if !incremental {
            run_end
        } else if self.collect_due {
            bump
        } else {
            run_end.min(bump.saturating_add(self.sweep_policy.slice_bytes))
        };
        self.vmctx_data.set_active_space_end(end);
    }

    /// An incremental marking slice: mark the objects allocated before the
    /// previous slice, then trace a budget of the mark stack. When it is
    /// empty, the next allocation libcall finishes the marking.
    fn mark_slice(&mut self, budget: u64) -> Result<()> {
        let clock = Clock::start();
        let bump = self.bump_ptr();
        let end = self.objects_end();
        let raw = self.raw_heap(end);
        let MarkCompactHeap {
            live,
            starts,
            mark_stack,
            marking,
            holes,
            ool_offsets,
            nursery,
            ..
        } = self;
        let m = marking.as_deref_mut().unwrap();
        let h = holes.as_deref().unwrap();
        let cards = &mut nursery.as_deref_mut().unwrap().cards;
        let mut marker = Marker::with_starts(raw, live, mark_stack, starts);
        for j in m.first_run..h.runs.len() {
            let now = if j == h.current { bump } else { h.runs[j].next };
            let upto = m.seen[j];
            let from = m.traced[j];
            let mut at = from;
            while at < upto {
                at += marker.mark_new(at)?;
            }
            // The stores into these objects so far are in what will be
            // traced: their cards need no rescan.
            cards.clear_inside(from, at);
            m.traced[j] = at.max(m.traced[j]);
            m.seen[j] = now;
        }
        let defer_every = self.sweep_policy.defer_every;
        let mut remaining =
            marker.drain_slice(budget, ool_offsets, &mut m.deferred, defer_every)?;
        if !remaining {
            // Preclean: rescan some dirty cards now rather than in the final
            // pause, and trace what they reach.
            let (cursor, rescanned) =
                preclean_cards(&mut marker, cards, end, m.card_cursor, ool_offsets)?;
            m.card_cursor = cursor;
            self.stats.cards_precleaned += rescanned;
            remaining =
                marker.drain_slice(budget, ool_offsets, &mut m.deferred, defer_every)?;
            let count = (end as usize).div_ceil(CARD_SIZE as usize);
            if !remaining && cursor >= count {
                self.collect_due = true;
            }
        }
        let nanoseconds = clock.nanoseconds();
        log_pause(&self.sweep_policy, "slice", nanoseconds);
        let s = &mut self.stats;
        s.slices += 1;
        s.slice_nanoseconds += nanoseconds;
        s.max_slice_nanoseconds = s.max_slice_nanoseconds.max(nanoseconds);
        Ok(())
    }

    /// An allocated object that will never be initialized stays in the heap
    /// as garbage: mark it as having no references, since incremental
    /// marking walks the objects allocated while it runs.
    fn forget_uninit(&mut self, gc_ref: &VMGcRef) -> Result<()> {
        let object = self.index_mut(copying_ref(gc_ref))?;
        object
            .header
            .set_reserved_u26(InlineTraceInfo::NO_GC_EDGES.encode());
        Ok(())
    }

    /// Allocate `size` bytes from the bump pointer, if they fit.
    fn allocate(&mut self, size: u32) -> Option<u32> {
        debug_assert!(size.is_multiple_of(ALIGN));
        let result = self.bump_ptr();
        let new_bump_ptr = result.checked_add(size)?;
        if new_bump_ptr > self.space_end() {
            return None;
        }
        self.set_bump_ptr(new_bump_ptr);
        Some(result)
    }
}

impl MarkCompactHeap {
    /// Whether a generational heap's next collection can be a minor one: no
    /// full collection was requested, the old space has room for every
    /// nursery object, and promoted sentinels have not waited long.
    fn minor_collection_suffices(&self) -> bool {
        let Some(n) = self.nursery.as_deref() else {
            return false;
        };
        // A swept heap has no crossing map, and its old space is not dense.
        if self.holes.is_some() {
            return false;
        }
        let used = self.nursery_used();
        // Also true of a heap that is still empty and has no nursery yet.
        if used == 0 {
            return false;
        }
        let room = n.start - n.old_end;
        !n.full_requested && !n.prefix.large_pending
            && n.crossing_valid && used <= room && !self.sentinels_due(n)
    }

    /// Whether promoted sentinels have waited long enough for a collection
    /// that finds the dead ones.
    fn sentinels_due(&self, n: &Nursery) -> bool {
        let room = n.start - n.old_end;
        let nursery_bytes = (self.space_end() - n.start).max(1);
        let ample_headroom = self.capacity() >= LARGE_NURSERY_EXIT_MIN_CAPACITY
            && room > nursery_bytes.saturating_mul(SENTINEL_HEADROOM_NURSERIES);
        let sentinel_wait = if ample_headroom {
            MINORS_BEFORE_SENTINEL_COLLECTION_WITH_HEADROOM
        } else {
            MIN_MINORS_BEFORE_SENTINEL_COLLECTION
        };
        n.promoted_extern_refs > 0
            && (n.minors_since_major >= sentinel_wait.max(n.major_live / nursery_bytes)
                || n.promoted_extern_refs
                    >= MIN_PROMOTED_SENTINELS_BEFORE_COLLECTION
                        .max(n.major_live / LIVE_BYTES_PER_PROMOTED_SENTINEL))
    }

    /// A minor collection: copy the nursery objects reachable from the roots
    /// and from the old space's marked cards to the end of the old space,
    /// Cheney-style, then empty the nursery.
    fn collect_minor(
        &mut self,
        roots: &mut GcRootsIter<'_>,
        trace_infos: &mut TraceInfos,
        trace_state: &mut GcStoreTraceState<'_>,
    ) -> Result<()> {
        log::trace!("Begin minor collection");
        let clock = Clock::start();
        let force_pretenure = self.sweep_policy.force_pretenure;
        let allow_early_exit = self.sweep_policy.usable_percent != u64::MAX && survival_limit_override().is_none();
        let previous_cards_scanned = self.stats.cards_scanned;
        let young_end = self.bump_ptr();
        let capacity = self.capacity();
        let raw = self.raw_heap(young_end);
        let next_offset = u32::try_from(mem::offset_of!(VMCopyingExternRef, next_extern_ref))?;
        let host_data_offset = u32::try_from(mem::offset_of!(VMCopyingExternRef, host_data))?;
        let n = self.nursery.as_deref_mut().unwrap();
        let old_end = n.old_end;
        let young_start = n.start;
        if young_end - young_start > young_start - old_end || !n.crossing_valid {
            bail_bug!("minor collection without room for the nursery or a crossing map");
        }
        let mut promoter = Promoter {
            raw,
            young_start,
            young_end,
            to: old_end,
            crossing: &mut n.crossing,
            crossing_writer: CrossingWriter::new(old_end),
        };

        // Roots.
        for mut root in roots.by_ref() {
            let gc_ref = root.get()?;
            let raw_ref = gc_ref.as_raw_u32();
            if promoter.is_young(raw_ref) {
                let new = promoter.forward(raw_ref)?;
                match NonZeroU32::new(new).and_then(VMGcRef::from_heap_index) {
                    Some(r) => root.set(r),
                    None => bail_bug!("invalid promoted root"),
                }
            }
        }

        // This reads the cards, which the next step clears.
        if let Some(tables) = trace_state.ephemerons.as_deref_mut() {
            tables.begin_minor(
                young_start,
                |at| raw.read_u32(at),
                |start, end| n.cards.any_marked(start, end),
            )?;
        }

        // The old space's marked cards: the slots compiled code (or the host)
        // stored references into since the last collection.
        let old = RawHeap { end: old_end, ..raw };
        let cards = (old_end as usize).div_ceil(CARD_SIZE as usize);
        let mut card = 0;
        while card < cards {
            // Eight cards at a time; most are clean.
            let chunk = (cards - card).min(8);
            let marked = n.cards.cards(card, card + 8);
            let mut word = u64::from_le_bytes(marked.try_into().unwrap());
            if chunk < 8 {
                // Leave cards beyond the old space alone.
                word &= u64::MAX >> ((8 - chunk) * 8);
            }
            while word != 0 {
                let byte = word.trailing_zeros() as usize / 8;
                word &= !(0xff << (byte * 8));
                marked[byte] = 0;
                let index = card + byte;
                n.prefix.remember(index);
                self.stats.cards_scanned += 1;
                let low = u32::try_from(index)? << CARD_SHIFT;
                let high = low.saturating_add(CARD_SIZE).min(old_end);
                let mut at = if index == 0 {
                    ALIGN
                } else {
                    match crossing_start(promoter.crossing, index)? {
                        at if at >= ALIGN && at <= low => at,
                        _ => bail_bug!("no object start for card {index}"),
                    }
                };
                while at < high {
                    let header = old.object(at)?;
                    let size = header.1;
                    for_each_gc_ref_slot_between(
                        &old,
                        at,
                        header,
                        low,
                        high,
                        trace_infos,
                        trace_state,
                        &mut promoter,
                    )?;
                    at += size;
                }
            }
            card += chunk;
        }

        // The promoted objects, which promote what they refer to in turn.
        let mut scan = old_end;
        loop {
            while scan < promoter.to {
                let view = RawHeap {
                    end: promoter.to,
                    ..raw
                };
                let header = view.object(scan)?;
                for_each_gc_ref_slot(&view, scan, header, trace_infos, trace_state, &mut promoter)?;
                scan += header.1;
            }

            if trace_state.ephemerons.is_none() { break; }
            let forwarded = |at: u32| -> Result<u32> {
                if !promoter.is_young(at) { Ok(at) }
                else if raw.read_u32(at)? & HEADER_COPIED_BIT == 0 { Ok(0) }
                else { raw.read_u32(at + FORWARDING_REF_OFFSET) }
            };
            let values = raw.conditional_values(trace_state, trace_infos, forwarded)?;
            if values.is_empty() {
                trace_state.ephemerons.as_deref_mut().unwrap().resolve(|at| raw.read_u32(at), |at,v| raw.write_u32(at,v), forwarded, true)?;
                break;
            }
            for value in values { promoter.forward(value)?; }
        }

        // Young `externref`s are all promoted, reachable or not, and join the
        // old list: the sentinels' deaths are found by full collections only,
        // so that one collection reports every sentinel that died since the
        // last, as the copying and mark-compact collectors do (the host orders
        // a report by registration). `minor_collection_suffices` schedules a
        // full collection while promoted sentinels wait.
        let mut link = n.young_extern_refs.take().map(|e| e.as_gc_ref().as_raw_u32());
        let mut old_head = self.extern_ref_head.take().map(|e| e.as_gc_ref().as_raw_u32());
        while let Some(at) = link {
            if at < young_start
                || !at.is_multiple_of(ALIGN)
                || at.saturating_add(host_data_offset + 4) > young_end
            {
                bail_bug!("young externref {at:#x} outside the nursery");
            }
            let next = raw.read_u32(at + next_offset)?;
            // `externref`s have no references, so they need no scan.
            let new = promoter.forward(at)?;
            raw.write_u32(new + next_offset, old_head.unwrap_or(0))?;
            old_head = Some(new);
            n.promoted_extern_refs += 1;
            link = (next != 0).then_some(next);
        }
        // A weak slot does not promote its target. Old targets await a
        // major collection, and all strong nursery edges have been followed.
        if let Some(weak_refs) = trace_state.weak_refs.as_deref_mut() {
            weak_refs.sweep(|at| {
                if !promoter.is_young(at) {
                    Ok(at)
                } else if raw.read_u32(at)? & HEADER_COPIED_BIT == 0 {
                    Ok(0)
                } else {
                    raw.read_u32(at + FORWARDING_REF_OFFSET)
                }
            })?;
        }
        let promoted_end = promoter.to;
        self.extern_ref_head = match old_head {
            None => None,
            Some(head) => match NonZeroU32::new(head).and_then(VMGcRef::from_heap_index) {
                Some(r) => Some(r.into_externref_unchecked()),
                None => bail_bug!("invalid externref list head"),
            },
        };

        // Empty the nursery. Stores into its objects marked its cards.
        n.old_end = promoted_end;
        n.minors_since_major += 1;
        n.collected_since_major += u64::from(young_end - young_start);
        n.promoted_since_major += u64::from(promoted_end - old_end);
        n.scanned_since_major +=
            (self.stats.cards_scanned - previous_cards_scanned) * u64::from(CARD_SIZE);
        n.high_survival =
            n.promoted_since_major * 100 > n.collected_since_major * survival_limit_percent();
        // On a large, sparse heap, copying and rescanning as much as the
        // last live set is a reason to try sweeping before survival reaches
        // the ordinary threshold. Bound the trial by occupied space as well
        // as the last live set, and keep low-survival nurseries running.
        let costly_nursery = allow_early_exit
            && capacity >= LARGE_NURSERY_EXIT_MIN_CAPACITY
            && n.major_live != 0
            && n.major_live <= LARGE_NURSERY_EXIT_MAX_LIVE
            && promoted_end <= capacity / 2
            && n.promoted_since_major * 100
                > n.collected_since_major * LARGE_NURSERY_EXIT_MIN_SURVIVAL
            && n.promoted_since_major + n.scanned_since_major >= u64::from(n.major_live);
        if force_pretenure
            || n.minors_since_major >= SURVIVAL_MINIMUM_MINORS && (n.high_survival || costly_nursery)
        {
            n.pretenure = true;
        }
        n.cards.clear_range(young_start, young_end);
        if cfg!(gc_zeal) {
            self.heap_slice_mut()[young_start as usize..young_end as usize].fill(POISON);
        }
        self.set_bump_ptr(young_start);
        self.place_nursery(capacity);
        if self.nursery.as_deref().unwrap().pretenure && self.sweep_policy.incremental_min_live != u32::MAX {
            self.stop_nursery_in_place();
        }
        let s = &mut self.stats;
        s.minor_collections += 1;
        s.promoted_bytes += u64::from(promoted_end - old_end);
        let nanoseconds = clock.nanoseconds();
        log_pause(&self.sweep_policy, "minor", nanoseconds);
        s.minor_nanoseconds += nanoseconds;
        s.max_minor_nanoseconds = s.max_minor_nanoseconds.max(nanoseconds);
        let base = self.vmmemory.as_ref().unwrap().base.as_ptr().addr();
        self.huge.after_minor(base, promoted_end, young_start, capacity);
        log::trace!("End minor collection");
        Ok(())
    }
}

impl MarkCompactHeap {
    /// Call `visit` with the address, type and size of every allocated object
    /// (live or not yet collected), in address order: the old space, then a
    /// generational heap's nursery.
    fn walk_objects(
        &self,
        visit: &mut dyn FnMut(u32, Option<VMSharedTypeIndex>, u32),
    ) -> Result<()> {
        if !self.is_attached() {
            return Ok(());
        }
        if self.marking.is_some() {
            bail!("the heap is being marked");
        }
        if let Some(h) = self.holes.as_deref() {
            // A swept heap: the objects the sweep kept, marked in the bitmap,
            // then those allocated in its free runs since.
            let mut granule = 1;
            while let Some(first) = next_marked(&self.live, granule) {
                let at = u32::try_from(first << GRANULE_SHIFT)?;
                let header = self.raw_heap(self.objects_end()).object(at)?;
                let index =
                    NonZeroU32::new(at).ok_or_else(|| crate::format_err!("null census cursor"))?;
                let reference = VMGcRef::from_heap_index(index)
                    .ok_or_else(|| crate::format_err!("invalid census cursor"))?;
                visit(at, self.index(copying_ref(&reference))?.header.ty(), header.1);
                granule = first + (header.1 >> GRANULE_SHIFT) as usize;
            }
            let bump = self.bump_ptr();
            for (i, run) in h.runs.iter().enumerate() {
                let end = if i == h.current { bump } else { run.next };
                self.walk_range(run.start, end, visit)?;
            }
            return Ok(());
        }
        let ranges = match self.nursery.as_deref() {
            None => [(ALIGN, self.bump_ptr()), (0, 0)],
            Some(n) => [(ALIGN, n.old_end), (n.start, self.bump_ptr())],
        };
        for (start, end) in ranges {
            self.walk_range(start, end, visit)?;
        }
        Ok(())
    }

    /// `walk_objects` over objects allocated contiguously from `start` to
    /// `end`.
    fn walk_range(
        &self,
        start: u32,
        end: u32,
        visit: &mut dyn FnMut(u32, Option<VMSharedTypeIndex>, u32),
    ) -> Result<()> {
        {
            let mut at = start;
            while at < end {
                let index =
                    NonZeroU32::new(at).ok_or_else(|| crate::format_err!("null census cursor"))?;
                let reference = VMGcRef::from_heap_index(index)
                    .ok_or_else(|| crate::format_err!("invalid census cursor"))?;
                let header = self.index(copying_ref(&reference))?;
                let size = header.object_size;
                if size == 0 || !size.is_multiple_of(ALIGN) || size > end - at {
                    bail_bug!("corrupt census object size");
                }
                visit(at, header.header.ty(), size);
                at += size;
            }
        }
        Ok(())
    }
}

/// Copies nursery objects to the end of the old space.
struct Promoter<'h> {
    raw: RawHeap,
    young_start: u32,
    young_end: u32,
    /// Where the next promoted object goes; the old space has room for the
    /// whole nursery here (`collect_minor` checks).
    to: u32,
    crossing: &'h mut Vec<u16>,
    crossing_writer: CrossingWriter,
}

impl Promoter<'_> {
    #[inline(always)]
    fn is_young(&self, r: u32) -> bool {
        r >= self.young_start && r < self.young_end && r & VMGcRef::NOT_IN_HEAP_BITS == 0
    }

    /// The old-space address of the young object `r`, copying it there first
    /// unless an earlier visit did (then the forwarding reference is in its
    /// first field, as in the copying collector).
    #[inline(always)]
    fn forward(&mut self, r: u32) -> Result<u32> {
        if !r.is_multiple_of(ALIGN) || u64::from(r) + u64::from(MIN_OBJECT_SIZE) > u64::from(self.young_end) {
            bail_bug!("young GC reference {r:#x} outside the nursery's objects");
        }
        // Safety: `r + MIN_OBJECT_SIZE` is inside the nursery's objects,
        // which are inside the heap; the header and the forwarding reference
        // are within the minimum object size.
        let word = unsafe { self.raw.read_in_object(r) };
        if word & HEADER_COPIED_BIT != 0 {
            let forwarded = unsafe { self.raw.read_in_object(r + FORWARDING_REF_OFFSET) };
            if forwarded == 0 {
                bail_bug!("copied nursery object without a forwarding reference");
            }
            return Ok(forwarded);
        }
        let size = unsafe { self.raw.read_in_object(r + OBJECT_SIZE_OFFSET) };
        if size < MIN_OBJECT_SIZE || !size.is_multiple_of(ALIGN) || size > self.young_end - r {
            bail_bug!("corrupt GC object size {size:#x} at {r:#x}");
        }
        let to = self.to;
        if size > self.young_start - to {
            bail_bug!("promotion past the nursery");
        }
        // Safety: both ranges are inside the heap (checked above), and they do
        // not overlap: the destination is below the nursery.
        unsafe {
            let base = self.raw.base;
            move_down(base.add(r as usize), base.add(to as usize), size as usize);
            self.raw.write_in_object(r, word | HEADER_COPIED_BIT);
            self.raw.write_in_object(r + FORWARDING_REF_OFFSET, to);
        }
        self.crossing_writer.note(self.crossing, to, size)?;
        self.to = to + size;
        Ok(to)
    }
}

impl SlotVisitor for Promoter<'_> {
    #[inline(always)]
    fn visit(&mut self, field: u32) -> Result<()> {
        // Safety: fields visited are inside a validated object's extent.
        let value = unsafe { self.raw.read_in_object(field) };
        if self.is_young(value) {
            let new = self.forward(value)?;
            unsafe { self.raw.write_in_object(field, new) };
        }
        Ok(())
    }
}

/// A minor collection of a generational heap; it runs in one increment.
struct MinorCollection<'a, 'b> {
    roots: GcRootsIter<'a>,
    trace_state: &'a mut GcStoreTraceState<'b>,
    heap: &'a mut MarkCompactHeap,
    done: bool,
}

impl GarbageCollection for MinorCollection<'_, '_> {
    fn collect_increment(&mut self) -> Result<GcProgress> {
        if !self.done {
            self.done = true;
            let mut trace_infos = mem::take(&mut self.heap.trace_infos);
            let result = self
                .heap
                .collect_minor(&mut self.roots, &mut trace_infos, self.trace_state);
            self.heap.trace_infos = trace_infos;
            result?;
        }
        Ok(GcProgress::Complete)
    }
}

/// A raw view of the GC heap: every read and write is bounds-checked against
/// `len`. `end` is the end of the objects of the collection (the bump pointer
/// when it started).
#[derive(Clone, Copy)]
struct RawHeap {
    base: *mut u8,
    len: usize,
    end: u32,
}

impl RawHeap {
    /// `at` as an offset, if `at .. at + n` is inside the heap.
    #[inline(always)]
    fn check(&self, at: u32, n: u32) -> Result<usize> {
        let start = at as usize;
        if start + n as usize > self.len {
            bail_bug!("GC heap access at {at:#x} out of bounds");
        }
        Ok(start)
    }

    #[inline(always)]
    fn read_u32(&self, at: u32) -> Result<u32> {
        let at = self.check(at, 4)?;
        // Safety: in bounds (checked); the heap is valid for reads.
        Ok(u32::from_le(unsafe {
            self.base.add(at).cast::<u32>().read_unaligned()
        }))
    }

    #[inline(always)]
    fn write_u32(&self, at: u32, value: u32) -> Result<()> {
        let at = self.check(at, 4)?;
        // Safety: in bounds (checked); the collector has exclusive access to
        // the heap while it runs.
        unsafe { self.base.add(at).cast::<u32>().write_unaligned(value.to_le()) };
        Ok(())
    }

    /// Read the `u32` at `at`, inside an object whose extent `object` has
    /// validated.
    ///
    /// # Safety
    ///
    /// `at + 4` must not exceed `end`, which does not exceed `len`.
    #[inline(always)]
    unsafe fn read_in_object(&self, at: u32) -> u32 {
        debug_assert!(at as usize + 4 <= self.end as usize);
        u32::from_le(unsafe { self.base.add(at as usize).cast::<u32>().read_unaligned() })
    }

    /// Write the `u32` at `at`, inside an object whose extent `object` has
    /// validated.
    ///
    /// # Safety
    ///
    /// As for `read_in_object`.
    #[inline(always)]
    unsafe fn write_in_object(&self, at: u32, value: u32) {
        debug_assert!(at as usize + 4 <= self.end as usize);
        unsafe {
            self.base
                .add(at as usize)
                .cast::<u32>()
                .write_unaligned(value.to_le())
        };
    }

    /// The header word and size of the object at `at`, checking that its
    /// header and its whole extent are inside the collected objects. Every
    /// field access within `at .. at + size` is then in bounds.
    #[inline(always)]
    fn object(&self, at: u32) -> Result<(u32, u32)> {
        // The header's first 8 bytes (kind and type, size) are below `end`.
        if at as u64 + 8 > u64::from(self.end) {
            bail_bug!("GC object {at:#x} outside the heap's objects");
        }
        // Safety: checked just above.
        let (word, size) = unsafe {
            (
                self.read_in_object(at),
                self.read_in_object(at + OBJECT_SIZE_OFFSET),
            )
        };
        if size < MIN_OBJECT_SIZE || !size.is_multiple_of(ALIGN) || size > self.end - at {
            bail_bug!("corrupt GC object size {size:#x} at {at:#x}");
        }
        Ok((word, size))
    }
}

/// Set the bitmap bits of `count` granules from granule `first`.
#[inline(always)]
fn set_granules(live: &mut [u64], first: usize, count: usize) {
    let mut word = first / BLOCK_GRANULES;
    let bit = first % BLOCK_GRANULES;
    if bit + count <= BLOCK_GRANULES {
        if count != 0 {
            live[word] |= (u64::MAX >> (BLOCK_GRANULES - count)) << bit;
        }
        return;
    }
    live[word] |= !0u64 << bit;
    let mut remaining = count - (BLOCK_GRANULES - bit);
    word += 1;
    while remaining >= BLOCK_GRANULES {
        live[word] = !0;
        word += 1;
        remaining -= BLOCK_GRANULES;
    }
    if remaining != 0 {
        live[word] |= (1u64 << remaining) - 1;
    }
}

/// The marking state of one collection.
struct Marker<'h> {
    heap: RawHeap,
    live: &'h mut [u64],
    stack: &'h mut Vec<u32>,
    /// Incremental marking's object starts (empty otherwise).
    starts: &'h mut [u64],
    /// Inside the prefetching tracing loops (`Prefetcher`): references
    /// whose headers are being prefetched, marked when `PREFETCH_DEPTH`
    /// newer ones follow or the loop ends: a ring whose empty entries are 0
    /// (never a queued reference), so queueing needs no length. `fifo_head`
    /// only grows; it is masked on use, so indexing needs no bounds check.
    fifo: [u32; PREFETCH_DEPTH],
    fifo_head: usize,
}

impl<'h> Marker<'h> {
    fn new(heap: RawHeap, live: &'h mut [u64], stack: &'h mut Vec<u32>) -> Self {
        Self::with_starts(heap, live, stack, &mut [])
    }

    fn with_starts(
        heap: RawHeap,
        live: &'h mut [u64],
        stack: &'h mut Vec<u32>,
        starts: &'h mut [u64],
    ) -> Self {
        // The bitmaps cover the collected objects (`mark`'s unchecked reads).
        let words = (heap.end as usize).div_ceil(1 << BLOCK_SHIFT);
        assert!(live.len() >= words);
        assert!(starts.is_empty() || starts.len() >= words);
        Marker {
            heap,
            live,
            stack,
            starts,
            fifo: [0; PREFETCH_DEPTH],
            fifo_head: 0,
        }
    }

    /// Queue `r` (a non-null, non-`i31` reference) for marking after
    /// prefetching its header; mark the oldest queued reference if the queue
    /// is full.
    #[inline(always)]
    fn enqueue(&mut self, r: u32) -> Result<()> {
        #[cfg(target_arch = "x86_64")]
        // Safety: prefetching has no effect on memory and does not fault.
        unsafe {
            use core::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
            _mm_prefetch::<_MM_HINT_T0>(self.heap.base.wrapping_add(r as usize) as *const i8);
        }
        let head = self.fifo_head;
        self.fifo_head = head.wrapping_add(1);
        let oldest = mem::replace(&mut self.fifo[head & (PREFETCH_DEPTH - 1)], r);
        if oldest == 0 {
            return Ok(());
        }
        self.mark(oldest)
    }

    /// Mark every queued reference.
    fn flush(&mut self) -> Result<()> {
        for _ in 0..PREFETCH_DEPTH {
            let head = self.fifo_head;
            self.fifo_head = head.wrapping_add(1);
            let r = mem::take(&mut self.fifo[head & (PREFETCH_DEPTH - 1)]);
            if r != 0 {
                self.mark(r)?;
            }
        }
        Ok(())
    }

    /// Mark a newly allocated object and queue it for tracing: incremental
    /// marking treats the objects allocated while it runs as live. An object
    /// already marked through a reference is traced again: the caller clears
    /// the cards of the new objects, which may record stores into it since
    /// it was traced.
    fn mark_new(&mut self, at: u32) -> Result<u32> {
        let (word, size) = self.heap.object(at)?;
        let granule = (at >> GRANULE_SHIFT) as usize;
        if self.live[granule / BLOCK_GRANULES] >> (granule % BLOCK_GRANULES) & 1 == 0 {
            self.set_marked(granule, size);
        }
        if has_gc_edges(word) {
            self.stack.push(at);
        }
        Ok(size)
    }

    #[inline(always)]
    fn set_marked(&mut self, granule: usize, size: u32) {
        set_granules(self.live, granule, (size >> GRANULE_SHIFT) as usize);
        if !self.starts.is_empty() {
            self.starts[granule / BLOCK_GRANULES] |= 1 << (granule % BLOCK_GRANULES);
        }
    }

    /// Trace objects of the mark stack, about `budget` bytes of them,
    /// without the store's trace state (an incremental marking slice): an
    /// object whose trace information is out of line and not in `offsets`
    /// moves to `deferred`. Returns whether objects remain.
    fn drain_slice(
        &mut self,
        budget: u64,
        offsets: &crate::hash_map::HashMap<u32, Box<[u32]>>,
        deferred: &mut Vec<u32>,
        defer_every: u32,
    ) -> Result<bool> {
        if self.prefetches() {
            self.drain_slice_inner::<true>(budget, offsets, deferred, defer_every)?;
        } else {
            self.drain_slice_inner::<false>(budget, offsets, deferred, defer_every)?;
        }
        Ok(!self.stack.is_empty())
    }

    fn conditional_values(&self, state: &mut GcStoreTraceState<'_>, infos: &mut TraceInfos) -> Result<Vec<u32>> {
        self.heap.conditional_values(state, infos, |at| {
            let bit = (at >> GRANULE_SHIFT) as usize;
            Ok(if self.live.get(bit/64).is_some_and(|w| w & (1 << (bit%64)) != 0) {at} else {0})
        })
    }

    /// Whether the tracing loops prefetch (`Prefetcher`).
    fn prefetches(&self) -> bool {
        self.heap.end >= sweep_policy().prefetch_min_heap
    }

    fn drain_slice_inner<const PREFETCH: bool>(
        &mut self,
        budget: u64,
        offsets: &crate::hash_map::HashMap<u32, Box<[u32]>>,
        deferred: &mut Vec<u32>,
        defer_every: u32,
    ) -> Result<()> {
        let mut traced = 0u64;
        let mut count = 0u32;
        while traced < budget {
            let Some(at) = self.stack.pop() else {
                if !PREFETCH {
                    return Ok(());
                }
                self.flush()?;
                if self.stack.is_empty() {
                    return Ok(());
                }
                continue;
            };
            count = count.wrapping_add(1);
            if defer_every != 0 && count % defer_every == 0 {
                deferred.push(at);
                continue;
            }
            let heap = self.heap;
            let object = heap.object(at)?;
            traced += u64::from(object.1);
            let traced_all = if PREFETCH {
                for_each_gc_ref_slot_cached(&heap, at, object, offsets, &mut Prefetcher(self))?
            } else {
                for_each_gc_ref_slot_cached(&heap, at, object, offsets, self)?
            };
            if !traced_all {
                deferred.push(at);
            }
        }
        if PREFETCH {
            self.flush()?;
        }
        Ok(())
    }

    /// Mark the object `r` refers to (a non-null, non-`i31` reference) and
    /// push it if it has references of its own.
    #[inline(always)]
    fn mark(&mut self, r: u32) -> Result<()> {
        if r < ALIGN || r >= self.heap.end || !r.is_multiple_of(ALIGN) {
            bail_bug!("GC reference {r:#x} outside the heap's objects");
        }
        let granule = (r >> GRANULE_SHIFT) as usize;
        debug_assert!(granule / BLOCK_GRANULES < self.live.len());
        // Safety: `r` is below `end`, and the bitmap covers `end`.
        let bits = unsafe { *self.live.get_unchecked(granule / BLOCK_GRANULES) };
        if bits >> (granule % BLOCK_GRANULES) & 1 != 0 {
            return Ok(());
        }
        let (word, size) = self.heap.object(r)?;
        self.set_marked(granule, size);
        if has_gc_edges(word) {
            self.stack.push(r);
        }
        Ok(())
    }

    /// Mark the referent of the reference stored at heap offset `field`.
    #[inline(always)]
    fn mark_slot(&mut self, field: u32) -> Result<()> {
        // Safety: `for_each_gc_ref_slot` visits fields inside the object's
        // validated extent.
        let raw = unsafe { self.heap.read_in_object(field) };
        if raw == 0 || raw & VMGcRef::NOT_IN_HEAP_BITS != 0 {
            return Ok(());
        }
        self.mark(raw)
    }

    /// `mark_slot`, queueing the referent behind a prefetch (`enqueue`).
    #[inline(always)]
    fn prefetch_slot(&mut self, field: u32) -> Result<()> {
        // Safety: as in `mark_slot`.
        let raw = unsafe { self.heap.read_in_object(field) };
        if raw == 0 || raw & VMGcRef::NOT_IN_HEAP_BITS != 0 {
            return Ok(());
        }
        // A referent already marked (often one many objects share) needs
        // neither a prefetch nor a place in the ring. `mark` checks `raw`.
        let granule = (raw >> GRANULE_SHIFT) as usize;
        if let Some(bits) = self.live.get(granule / BLOCK_GRANULES) {
            if bits >> (granule % BLOCK_GRANULES) & 1 != 0 {
                return Ok(());
            }
        }
        self.enqueue(raw)
    }

    /// Trace up to `budget` objects from the mark stack. Returns whether
    /// objects remain.
    fn drain(
        &mut self,
        budget: usize,
        trace_infos: &mut TraceInfos,
        trace_state: &mut GcStoreTraceState<'_>,
    ) -> Result<bool> {
        if self.prefetches() {
            self.drain_inner::<true>(budget, trace_infos, trace_state)?;
        } else {
            self.drain_inner::<false>(budget, trace_infos, trace_state)?;
        }
        Ok(!self.stack.is_empty())
    }

    fn drain_inner<const PREFETCH: bool>(
        &mut self,
        budget: usize,
        trace_infos: &mut TraceInfos,
        trace_state: &mut GcStoreTraceState<'_>,
    ) -> Result<()> {
        for _ in 0..budget {
            let Some(at) = self.stack.pop() else {
                if !PREFETCH {
                    return Ok(());
                }
                self.flush()?;
                if self.stack.is_empty() {
                    return Ok(());
                }
                continue;
            };
            let heap = self.heap;
            let object = heap.object(at)?;
            if PREFETCH {
                let mut prefetcher = Prefetcher(self);
                let visitor = &mut prefetcher;
                for_each_gc_ref_slot(&heap, at, object, trace_infos, trace_state, visitor)?;
            } else {
                for_each_gc_ref_slot(&heap, at, object, trace_infos, trace_state, self)?;
            }
        }
        if PREFETCH {
            self.flush()?;
        }
        Ok(())
    }
}

/// Marks through the prefetch ring (`Marker::enqueue`): the visitor of the
/// prefetching tracing loops, which flush the ring when they end.
struct Prefetcher<'m, 'h>(&'m mut Marker<'h>);

impl SlotVisitor for Prefetcher<'_, '_> {
    #[inline(always)]
    fn visit(&mut self, field: u32) -> Result<()> {
        self.0.prefetch_slot(field)
    }
}

/// What a pass does with each reference field of an object: a trait rather
/// than a closure, so that the visit inlines into the field loops.
trait SlotVisitor {
    /// Visit the reference field at heap offset `field`.
    fn visit(&mut self, field: u32) -> Result<()>;
}

impl SlotVisitor for Marker<'_> {
    #[inline(always)]
    fn visit(&mut self, field: u32) -> Result<()> {
        self.mark_slot(field)
    }
}

/// Updates references to their new addresses.
struct Updater<'h> {
    heap: RawHeap,
    forwarding: Forwarding<'h>,
}

impl SlotVisitor for Updater<'_> {
    #[inline(always)]
    fn visit(&mut self, field: u32) -> Result<()> {
        self.forwarding.update_slot(&self.heap, field)
    }
}

// Author arrays are the only arrays requiring out-of-line tracing.
#[cold]
fn for_each_author_array_slot(heap:&RawHeap,at:u32,size:u32,gc_ref_elems:bool,base_size:u32,wrapper:bool,f:&mut impl FnMut(u32)->Result<()>)->Result<()> {
    if wrapper {
        if size < 20 {
            bail_bug!("array wrapper field outside the array");
        }
        f(at + 16)?;
    }
    if gc_ref_elems {
        let len=unsafe{heap.read_in_object(at+ARRAY_LENGTH_OFFSET)};
        let bytes=u64::from(base_size)+u64::from(len)*4;
        if bytes>u64::from(size){bail_bug!("array elements outside object");}
        for offset in (base_size..bytes as u32).step_by(4){f(at+offset)?;}
    }
    Ok(())
}

// The slow ephemeron fixpoint uses exactly the collector's strong-edge
// scanner, including private wrappers and out-of-line exception layouts.
// Only unmarked (therefore still unforwarded) objects enter this walk.
impl RawHeap {
    fn conditional_values(
        &self,
        state: &mut GcStoreTraceState<'_>,
        infos: &mut TraceInfos,
        location: impl Fn(u32) -> Result<u32>,
    ) -> Result<Vec<u32>> {
        let mut values = Vec::new();
        let Some(tables) = state.ephemerons.take() else {
            return Ok(values);
        };
        struct Children<'a>(RawHeap, &'a mut Vec<u32>);
        impl SlotVisitor for Children<'_> {
            fn visit(&mut self, field: u32) -> Result<()> {
                let child = self.0.read_u32(field)?;
                if child != 0 && child & VMGcRef::NOT_IN_HEAP_BITS == 0 { self.1.push(child); }
                Ok(())
            }
        }
        let result = tables.activate(
            |at| self.read_u32(at),
            location,
            |at, children| {
                for_each_gc_ref_slot(
                    self,
                    at,
                    self.object(at)?,
                    infos,
                    state,
                    &mut Children(*self, children),
                )
            },
            &mut values,
        );
        state.ephemerons = Some(tables);
        result?;
        Ok(values)
    }
}
pub(super) fn copying_conditional_values(
    bytes: &[u8],
    state: &mut GcStoreTraceState<'_>,
    infos: &mut TraceInfos,
    location: impl Fn(u32) -> Result<u32>,
) -> Result<Vec<u32>> {
    // conditional_values only reads this heap view.
    let raw = RawHeap {
        base: bytes.as_ptr().cast_mut(),
        len: bytes.len(),
        end: u32::try_from(bytes.len()).unwrap_or(u32::MAX),
    };
    raw.conditional_values(state, infos, location)
}

/// Visit the heap offset of each reference field of the object at `at`,
/// whose header word and validated size are `word` and `size`.
#[inline(always)]
fn for_each_gc_ref_slot<V: SlotVisitor>(
    heap: &RawHeap,
    at: u32,
    (word, size): (u32, u32),
    trace_infos: &mut TraceInfos,
    trace_state: &mut GcStoreTraceState<'_>,
    visitor: &mut V,
) -> Result<()> {
    match InlineTraceInfo::decode(word & VMGcKind::UNUSED_MASK) {
        InlineTraceInfo::Struct { gc_ref_bitmap } => {
            validate_struct_slots(gc_ref_bitmap, size)?;
            visit_struct_slots(at + HEADER_SIZE, gc_ref_bitmap, visitor)?;
        }
        InlineTraceInfo::Array { elems_are_gc_refs } => {
            if elems_are_gc_refs {
                array_slots_between(heap, at, size, at, at + size, visitor)?;
            }
        }
        InlineTraceInfo::OutOfLine => {
            // Safety: the type index is inside the header.
            let ty = unsafe { heap.read_in_object(at + TYPE_INDEX_OFFSET) };
            if ty == u32::MAX {
                bail_bug!("out-of-line trace info but no type index");
            }
            let ty = VMSharedTypeIndex::new(ty);
            match trace_infos.trace_info(&ty, trace_state)? {
                TraceInfo::Struct { gc_ref_offsets } => {
                    for &offset in gc_ref_offsets {
                        if offset + 4 > size {
                            bail_bug!("GC reference field outside its object");
                        }
                        visitor.visit(at + offset)?;
                    }
                }
                TraceInfo::Array {gc_ref_elems,base_size,offscript_wrapper} => {
                    for_each_author_array_slot(
                        heap,
                        at,
                        size,
                        *gc_ref_elems,
                        *base_size,
                        *offscript_wrapper,
                        &mut |field| visitor.visit(field),
                    )?;
                }
            }
        }
    }
    Ok(())
}

/// `for_each_gc_ref_slot` without the store's trace state: out-of-line trace
/// information comes from `offsets`. Returns `false`, visiting nothing, for
/// a type that is not there.
fn for_each_gc_ref_slot_cached<V: SlotVisitor>(
    heap: &RawHeap,
    at: u32,
    (word, size): (u32, u32),
    offsets: &crate::hash_map::HashMap<u32, Box<[u32]>>,
    visitor: &mut V,
) -> Result<bool> {
    let trace = InlineTraceInfo::decode(word & VMGcKind::UNUSED_MASK);
    if matches!(trace, InlineTraceInfo::OutOfLine) {
        // Safety: the type index is inside the header.
        let ty = unsafe { heap.read_in_object(at + TYPE_INDEX_OFFSET) };
        let Some(gc_ref_offsets) = offsets.get(&ty) else {
            return Ok(false);
        };
        for &offset in gc_ref_offsets.iter() {
            if offset + 4 > size {
                bail_bug!("GC reference field outside its object");
            }
            visitor.visit(at + offset)?;
        }
        return Ok(true);
    }
    for_each_inline_gc_ref_slot(heap, at, size, trace, visitor)?;
    Ok(true)
}

/// The inline-trace-information cases of `for_each_gc_ref_slot`.
#[inline(always)]
fn for_each_inline_gc_ref_slot<V: SlotVisitor>(
    heap: &RawHeap,
    at: u32,
    size: u32,
    trace: InlineTraceInfo,
    visitor: &mut V,
) -> Result<()> {
    match trace {
        InlineTraceInfo::Struct { gc_ref_bitmap } => {
            validate_struct_slots(gc_ref_bitmap, size)?;
            visit_struct_slots(at + HEADER_SIZE, gc_ref_bitmap, visitor)?;
        }
        InlineTraceInfo::Array { elems_are_gc_refs } => {
            if elems_are_gc_refs {
                array_slots_between(heap, at, size, at, at + size, visitor)?;
            }
        }
        InlineTraceInfo::OutOfLine => bail_bug!("out-of-line trace info"),
    }
    Ok(())
}

/// Validate every slot at once using the end of the highest set slot.
#[inline(always)]
fn validate_struct_slots(bitmap: u32, size: u32) -> Result<()> {
    if HEADER_SIZE + (u32::BITS - bitmap.leading_zeros()) * 4 > size {
        bail_bug!("GC reference field outside its object");
    }
    Ok(())
}

/// Visit the slots of a validated bitmap.
#[inline(always)]
fn visit_struct_slots<V: SlotVisitor>(base: u32, mut bitmap: u32, visitor: &mut V) -> Result<()> {
    while bitmap != 0 {
        visitor.visit(base + bitmap.trailing_zeros() * 4)?;
        bitmap &= bitmap - 1;
    }
    Ok(())
}

/// Visit the slots of a struct whose start offsets are in the card.
#[inline(always)]
fn struct_slots_between<V: SlotVisitor>(
    at: u32,
    size: u32,
    mut bitmap: u32,
    low: u32,
    high: u32,
    visitor: &mut V,
) -> Result<()> {
    validate_struct_slots(bitmap, size)?;
    let base = at + HEADER_SIZE;
    // Only objects crossing the card boundaries need a mask. The inline
    // bitmap has 23 bits, so clamping either shift to 31 covers its full range.
    if base < low {
        let first = (low - base).div_ceil(4).min(u32::BITS - 1);
        bitmap &= u32::MAX << first;
    }
    if at + size > high {
        let end = high.saturating_sub(base).div_ceil(4).min(u32::BITS - 1);
        bitmap &= !(u32::MAX << end);
    }
    visit_struct_slots(base, bitmap, visitor)
}

/// Visit the heap offset of each reference field of the object at `at` that
/// lies in `low .. high` (one card): for an array, only the elements there.
#[inline(always)]
fn for_each_gc_ref_slot_between<V: SlotVisitor>(
    heap: &RawHeap,
    at: u32,
    (word, size): (u32, u32),
    low: u32,
    high: u32,
    trace_infos: &mut TraceInfos,
    trace_state: &mut GcStoreTraceState<'_>,
    visitor: &mut V,
) -> Result<()> {
    match InlineTraceInfo::decode(word & VMGcKind::UNUSED_MASK) {
        InlineTraceInfo::Array { elems_are_gc_refs } => {
            if !elems_are_gc_refs {
                return Ok(());
            }
            array_slots_between(heap, at, size, low, high, visitor)
        }
        InlineTraceInfo::Struct { gc_ref_bitmap } => {
            struct_slots_between(at, size, gc_ref_bitmap, low, high, visitor)
        }
        InlineTraceInfo::OutOfLine => {
            let mut filter = Between {
                low,
                high,
                visitor,
            };
            for_each_gc_ref_slot(heap, at, (word, size), trace_infos, trace_state, &mut filter)
        }
    }
}

/// Visits only the fields in `low .. high`.
struct Between<'v, V> {
    low: u32,
    high: u32,
    visitor: &'v mut V,
}

impl<V: SlotVisitor> SlotVisitor for Between<'_, V> {
    #[inline(always)]
    fn visit(&mut self, field: u32) -> Result<()> {
        if field >= self.low && field < self.high {
            self.visitor.visit(field)?;
        }
        Ok(())
    }
}

/// New addresses, from the mark bitmap and the block table.
#[derive(Clone, Copy)]
struct Forwarding<'h> {
    live: &'h [u64],
    block_base: &'h [u32],
    end: u32,
    /// The end of the dense prefix: every granule from `ALIGN` up to here is
    /// live, so the objects there keep their addresses.
    dense_end: u32,
}

impl<'h> Forwarding<'h> {
    /// The tables of a collection of the objects below `end`.
    fn new(live: &'h [u64], block_base: &'h [u32], end: u32, dense_end: u32) -> Self {
        let words = (end as usize).div_ceil(1 << BLOCK_SHIFT);
        assert!(live.len() == words && block_base.len() == words);
        Forwarding {
            live,
            block_base,
            end,
            dense_end,
        }
    }

    /// The new address of the live object at `r`.
    #[inline(always)]
    fn forward(&self, r: u32) -> Result<u32> {
        if r < ALIGN || r >= self.end || !r.is_multiple_of(ALIGN) {
            bail_bug!("GC reference {r:#x} outside the heap's objects");
        }
        let granule = (r >> GRANULE_SHIFT) as usize;
        let word = granule / BLOCK_GRANULES;
        let bit = granule % BLOCK_GRANULES;
        debug_assert!(word < self.live.len() && word < self.block_base.len());
        // Safety: `r` is below `end`, and both tables cover `end`
        // (`Forwarding::new`).
        let (bits, base) = unsafe {
            (
                *self.live.get_unchecked(word),
                *self.block_base.get_unchecked(word),
            )
        };
        if bits >> bit & 1 == 0 {
            bail_bug!("GC reference {r:#x} to an object that is not live");
        }
        let before = (bits & ((1u64 << bit) - 1)).count_ones();
        Ok(base + (before << GRANULE_SHIFT))
    }

    /// Update the reference stored at heap offset `field`, inside an object
    /// whose extent is validated, if it is one.
    #[inline(always)]
    fn update_slot(&self, heap: &RawHeap, field: u32) -> Result<()> {
        // Safety: `for_each_gc_ref_slot` visits fields inside the object's
        // validated extent.
        let raw = unsafe { heap.read_in_object(field) };
        // Null, `i31`, or an object of the dense prefix, which stays put.
        if raw < self.dense_end || raw & VMGcRef::NOT_IN_HEAP_BITS != 0 {
            return Ok(());
        }
        let new = self.forward(raw)?;
        // Safety: as above.
        unsafe { heap.write_in_object(field, new) };
        Ok(())
    }
}

/// The end of the live granules that start at `ALIGN` without a gap (granule
/// 0 is the null index, never an object), at most `end`.
fn dense_end(live: &[u64], end: u32) -> u32 {
    let first = (ALIGN >> GRANULE_SHIFT) as usize;
    for (index, &bits) in live.iter().enumerate() {
        let start = index * BLOCK_GRANULES;
        // Treat the granules before `first` as live.
        let bits = if start < first {
            bits | ((1u64 << (first - start)) - 1)
        } else {
            bits
        };
        if bits != !0 {
            let granule = start + (!bits).trailing_zeros() as usize;
            return u32::try_from(granule << GRANULE_SHIFT).map_or(end, |at| at.min(end));
        }
    }
    end
}

/// Fill `block_base` with the address each bitmap word's first live granule
/// moves to, a prefix sum of the words' population counts from `ALIGN`, and
/// return the end of the live objects after the collection.
fn block_bases(live: &[u64], block_base: &mut Vec<u32>) -> u32 {
    #[inline(always)]
    fn sum(live: &[u64], block_base: &mut Vec<u32>) -> u32 {
        block_base.clear();
        block_base.reserve(live.len());
        let mut next = ALIGN;
        for &bits in live {
            block_base.push(next);
            // At most `end` bytes are live, and `end` fits in a `u32`.
            next += bits.count_ones() << GRANULE_SHIFT;
        }
        next
    }
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    #[target_feature(enable = "popcnt")]
    unsafe fn sum_popcnt(live: &[u64], block_base: &mut Vec<u32>) -> u32 {
        sum(live, block_base)
    }
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if std::is_x86_feature_detected!("popcnt") {
        // Safety: the CPU has `popcnt`.
        return unsafe { sum_popcnt(live, block_base) };
    }
    sum(live, block_base)
}

/// The first marked granule at or after `granule`.
fn next_marked(live: &[u64], granule: usize) -> Option<usize> {
    let mut word = granule / BLOCK_GRANULES;
    let mut bits = *live.get(word)? & (!0u64 << (granule % BLOCK_GRANULES));
    while bits == 0 {
        word += 1;
        bits = *live.get(word)?;
    }
    Some(word * BLOCK_GRANULES + bits.trailing_zeros() as usize)
}

/// The first marked granule at or after `granule` and before `limit`. A
/// dirty card's rescan looks only inside the card: the next set bit may be
/// megabytes of free run away.
fn next_marked_below(live: &[u64], granule: usize, limit: usize) -> Option<usize> {
    if granule >= limit {
        return None;
    }
    let mut word = granule / BLOCK_GRANULES;
    let last = (limit - 1) / BLOCK_GRANULES;
    let mut bits = *live.get(word)? & (!0u64 << (granule % BLOCK_GRANULES));
    while bits == 0 {
        if word >= last {
            return None;
        }
        word += 1;
        bits = *live.get(word)?;
    }
    let found = word * BLOCK_GRANULES + bits.trailing_zeros() as usize;
    (found < limit).then_some(found)
}

/// The marked granules in `from .. to` (none past the bitmap).
fn marked_granules(live: &[u64], from: usize, to: usize) -> u64 {
    let to = to.min(live.len() * BLOCK_GRANULES);
    if from >= to {
        return 0;
    }
    let (first, last) = (from / BLOCK_GRANULES, (to - 1) / BLOCK_GRANULES);
    let head = !0u64 << (from % BLOCK_GRANULES);
    let tail = !0u64 >> (BLOCK_GRANULES - 1 - (to - 1) % BLOCK_GRANULES);
    if first == last {
        return u64::from((live[first] & head & tail).count_ones());
    }
    let middle: u64 = live[first + 1..last].iter().map(|w| u64::from(w.count_ones())).sum();
    u64::from((live[first] & head).count_ones()) + middle + u64::from((live[last] & tail).count_ones())
}

/// The first unmarked granule at or after `granule` (past the bitmap if
/// none is).
fn next_unmarked(live: &[u64], granule: usize) -> usize {
    let mut word = granule / BLOCK_GRANULES;
    let Some(&first) = live.get(word) else {
        return granule;
    };
    let mut bits = !first & (!0u64 << (granule % BLOCK_GRANULES));
    while bits == 0 {
        word += 1;
        match live.get(word) {
            Some(&w) => bits = !w,
            None => return word * BLOCK_GRANULES,
        }
    }
    word * BLOCK_GRANULES + bits.trailing_zeros() as usize
}

/// A sweep's free runs: the gaps of at least `min_hole` bytes between the
/// marked objects of `live`, and the top run from the last one to
/// `capacity`. Returns the runs' bytes and the live bytes.
fn free_runs(live: &[u64], capacity: u32, min_hole: u32, runs: &mut Vec<Run>) -> (u64, u64) {
    runs.clear();
    let min = (min_hole >> GRANULE_SHIFT) as usize;
    let mut free = 0u64;
    let mut live_granules = 0u64;
    // Granule 0 is the null reference.
    let mut granule = 1;
    while let Some(first) = next_marked(live, granule) {
        if first - granule >= min {
            let (start, end) = ((granule << GRANULE_SHIFT) as u32, (first << GRANULE_SHIFT) as u32);
            runs.push(Run { start, next: start, end });
            free += u64::from(end - start);
        }
        granule = next_unmarked(live, first);
        live_granules += (granule - first) as u64;
    }
    let top = u32::try_from(granule << GRANULE_SHIFT).unwrap_or(capacity).min(capacity);
    runs.push(Run { start: top, next: top, end: capacity });
    free += u64::from(capacity - top);
    (free, live_granules << GRANULE_SHIFT)
}

/// Move `size` bytes (a multiple of `ALIGN`, at least 8) from `source` down
/// to `destination`. The ranges may overlap. Small objects, most of the heap,
/// move in 16-byte chunks and an 8-byte tail, in ascending order: each chunk
/// is read before it is written, and a write below the source only reaches
/// bytes already read. Larger ones call `memmove`.
///
/// # Safety
///
/// Both ranges must be valid for reads and writes, and `destination` must
/// not be above `source`.
#[inline(always)]
unsafe fn move_down(source: *const u8, destination: *mut u8, size: usize) {
    debug_assert!(destination.cast_const() <= source);
    debug_assert!(size.is_multiple_of(8));
    unsafe {
        if size <= 64 {
            let mut offset = 0;
            while offset + 16 <= size {
                let chunk = source.add(offset).cast::<u128>().read_unaligned();
                destination.add(offset).cast::<u128>().write_unaligned(chunk);
                offset += 16;
            }
            if offset < size {
                let tail = source.add(offset).cast::<u64>().read_unaligned();
                destination.add(offset).cast::<u64>().write_unaligned(tail);
            }
        } else {
            core::ptr::copy(source, destination, size);
        }
    }
}

unsafe impl GcHeap for MarkCompactHeap {
    fn is_attached(&self) -> bool {
        debug_assert_eq!(self.memory.is_some(), self.vmmemory.is_some());
        self.memory.is_some()
    }

    fn attach(&mut self, memory: crate::vm::Memory) {
        assert!(!self.is_attached());
        assert!(!memory.is_shared_memory());
        self.vmmemory = Some(memory.vmmemory());
        self.memory = Some(memory);
        debug_assert_eq!(self.bump_ptr(), 0);
        self.resize_space();

        if cfg!(gc_zeal) {
            self.heap_slice_mut().fill(POISON);
        }
        self.initialize_null_header();
    }

    fn detach(&mut self) -> crate::vm::Memory {
        assert!(self.is_attached());
        let capacity = self.capacity();
        if let Some(n) = self.nursery.as_deref_mut() {
            n.cards.clear_range(0, capacity);
            if self.card_table == CardTablePlace::BelowHeap {
                n.cards.table = SendSyncPtr::new(NonNull::dangling());
            }
            n.start = 0;
            n.old_end = ALIGN;
            n.major_live = 0;
            n.tail_collections = false;
            n.prefix = Prefix::default();
            n.crossing = Vec::new();
            n.crossing_valid = true;
            n.young_extern_refs = None;
            n.full_requested = false;
            n.minors_since_major = 0;
            n.promoted_extern_refs = 0;
            n.collected_since_major = 0;
            n.promoted_since_major = 0;
            n.scanned_since_major = 0;
            n.pretenure = false;
            n.high_survival = false;
            n.pretenure_streak = 0;
            n.retry_cycles = PRETENURE_RETRY_CYCLES;
            n.retry_skipped = false;
        }

        self.set_bump_ptr(0);
        self.vmctx_data.set_active_space_end(0);
        self.holes = None;
        self.compact_requested = false;

        let MarkCompactHeap {
            card_table: _,
            no_gc_count,
            memory,
            vmmemory,
            vmctx_data: _,
            extern_ref_head,
            trace_infos,
            live,
            block_base,
            mark_stack,
            nursery: _,
            holes: _,
            compact_requested: _,
            marking,
            collect_due,
            starts,
            ool_offsets,
            sweep_policy: _,
            huge,
            stats: _,
        } = self;

        *no_gc_count = 0;
        *vmmemory = None;
        *extern_ref_head = None;
        trace_infos.clear();
        *live = Vec::new();
        *block_base = Vec::new();
        *mark_stack = Vec::new();
        *marking = None;
        *collect_due = false;
        *starts = Vec::new();
        ool_offsets.clear();
        huge.cancel();

        memory.take().unwrap()
    }

    fn as_any(&self) -> &dyn Any {
        self as _
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self as _
    }

    fn enter_no_gc_scope(&mut self) {
        self.no_gc_count += 1;
    }

    fn exit_no_gc_scope(&mut self) {
        self.no_gc_count -= 1;
    }

    fn prepare_host_root_range(&mut self, start: u32, end: u32) -> bool {
        if let Some(n) = self.nursery.as_deref_mut() { n.cards.mark_range(start, end); }
        true
    }

    fn traces_host_roots_without_barriers(&self) -> bool { true }

    fn clone_gc_ref(&mut self, gc_ref: &VMGcRef) -> VMGcRef {
        gc_ref.unchecked_copy()
    }

    fn write_gc_ref(
        &mut self,
        destination: &mut Option<VMGcRef>,
        source: Option<&VMGcRef>,
    ) -> Result<()> {
        *destination = source.map(|s| s.unchecked_copy());
        Ok(())
    }

    fn expose_gc_ref_to_wasm(&mut self, _gc_ref: VMGcRef) -> Result<()> {
        Ok(())
    }

    fn alloc_externref(
        &mut self,
        host_data: ExternRefHostDataId,
    ) -> Result<Result<VMExternRef, u64>> {
        let align = usize::try_from(ALIGN).unwrap();
        let size = core::mem::size_of::<VMCopyingExternRef>();
        let size = (size + align - 1) & !(align - 1);
        let mut header = VMGcHeader::externref();
        header.set_reserved_u26(InlineTraceInfo::NO_GC_EDGES.encode());
        let gc_ref = match self.alloc_raw(header, Layout::from_size_align(size, align)?)? {
            Err(n) => return Ok(Err(n)),
            Ok(gc_ref) => gc_ref,
        };
        // A generational heap keeps the `externref`s allocated since the last
        // collection on a list of their own, which minor collections sweep.
        let young = self
            .nursery
            .as_deref()
            .is_some_and(|n| gc_ref.as_raw_u32() >= n.start);
        let old_head = if young {
            self.nursery.as_deref_mut().unwrap().young_extern_refs.take()
        } else {
            self.extern_ref_head.take()
        };
        let externref_obj = self.index_mut::<VMCopyingExternRef>(gc_ref.as_typed_unchecked())?;
        externref_obj.forwarding_ref = [0; EXTERNREF_FORWARDING_SLOTS];
        externref_obj.host_data = host_data.into_raw();
        externref_obj.next_extern_ref = old_head;
        let externref = gc_ref.into_externref_unchecked();
        if young {
            self.nursery.as_deref_mut().unwrap().young_extern_refs = Some(externref.unchecked_copy());
        } else {
            self.extern_ref_head = Some(externref.unchecked_copy());
        }
        Ok(Ok(externref))
    }

    fn externref_host_data(&self, externref: &VMExternRef) -> Result<ExternRefHostDataId> {
        let typed_ref = externref_to_copying(externref);
        match ExternRefHostDataId::from_raw(self.index(typed_ref)?.host_data) {
            Some(id) => Ok(id),
            None => bail_bug!("invalid `ExternRefHostDataId`"),
        }
    }

    fn header(&self, gc_ref: &VMGcRef) -> Result<&VMGcHeader> {
        let header: &VMGcHeader = self.index(gc_ref.as_typed_unchecked())?;
        debug_assert!(
            header.kind().is_some(),
            "header: invalid VMGcKind at gc_ref {gc_ref:#p}",
        );
        Ok(header)
    }

    fn header_mut(&mut self, gc_ref: &VMGcRef) -> Result<&mut VMGcHeader> {
        let header: &mut VMGcHeader = self.index_mut(gc_ref.as_typed_unchecked())?;
        debug_assert!(
            header.kind().is_some(),
            "header_mut: invalid VMGcKind at gc_ref {gc_ref:#p}",
        );
        Ok(header)
    }

    fn object_size(&self, gc_ref: &VMGcRef) -> Result<usize> {
        Ok(usize::try_from(self.index(copying_ref(gc_ref))?.object_size)?)
    }

    fn alloc_raw(&mut self, header: VMGcHeader, layout: Layout) -> Result<Result<VMGcRef, u64>> {
        let align = u32::try_from(layout.align()).unwrap();
        ensure!(
            align == ALIGN,
            "mark-compact collector requires all allocations to have alignment {ALIGN}, \
             but got alignment {align}",
        );
        let size = u32::try_from(layout.size()).unwrap();
        let size = size
            .checked_next_multiple_of(ALIGN)
            .ok_or_else(|| crate::Trap::AllocationTooLarge)?;

        let index = match self.nursery.as_deref() {
            // A swept heap allocates in its free runs.
            _ if self.holes.is_some() => match self.allocate(size) {
                Some(index) => Some(index),
                None => self.allocate_swept(size)?,
            },
            None => self.allocate(size),
            // Large objects, or every object while there is no nursery.
            Some(n) if size > (self.space_end() - n.start) / LARGE_OBJECT_NURSERY_FRACTION => {
                self.allocate_large(size)?
            }
            Some(_) => self.allocate(size),
        };
        let gc_ref = match index {
            None => {
                // A tail collection guarantees at least one current nursery
                // of space for the retry. For a larger request reclaim the
                // prefix as well before the store considers growth or OOM.
                let end = self.space_end();
                if let Some(n) = self.nursery.as_deref_mut()
                    && n.prefix.end != 0
                    && size > end - n.start
                {
                    n.prefix.large_pending = true;
                }
                // No reserve: an object needs only its own size.
                return Ok(Err(u64::try_from(layout.size()).unwrap()));
            }
            Some(index) => {
                debug_assert_ne!(index, 0, "index 0 is reserved; bump_ptr should skip it");
                VMGcRef::from_heap_index(NonZeroU32::new(index).unwrap()).unwrap()
            }
        };

        if cfg!(gc_zeal) {
            let start = usize::try_from(gc_ref.heap_index()?.get()).unwrap();
            let slice = &self.heap_slice()[start..][..layout.size()];
            gc_assert!(
                slice.iter().all(|&b| b == POISON),
                "newly allocated GC object at index {start} is not fully poisoned; \
                 freed memory was corrupted",
            );
        }

        // Write the header's fields, not the whole Rust struct, whose padding
        // can be the object's first field (see `HEADER_SIZE`).
        let object = self.index_mut(copying_ref(&gc_ref))?;
        object.header = header;
        object.object_size = size;
        Ok(Ok(gc_ref))
    }

    fn alloc_uninit_struct_or_exn(
        &mut self,
        ty: VMSharedTypeIndex,
        layout: &GcStructLayout,
    ) -> Result<Result<VMGcRef, u64>> {
        if layout.offscript_wrapper {return self.alloc_author_struct_or_exn(ty, layout);}
        let kind = if layout.is_exception {
            VMGcKind::ExnRef
        } else {
            VMGcKind::StructRef
        };
        let mut header = VMGcHeader::from_kind_and_index(kind, ty);
        header.set_reserved_u26(InlineTraceInfo::r#struct(layout).encode());
        self.alloc_raw(header, layout.layout())
    }

    fn dealloc_uninit_struct_or_exn(&mut self, gcref: VMGcRef) -> Result<()> {
        self.forget_uninit(&gcref)
    }

    fn alloc_uninit_array(
        &mut self,
        ty: VMSharedTypeIndex,
        length: u32,
        layout: &GcArrayLayout,
    ) -> Result<Result<VMArrayRef, u64>> {
        if layout.offscript_wrapper {return self.alloc_author_array(ty, length, layout);}
        let mut header = VMGcHeader::from_kind_and_index(VMGcKind::ArrayRef, ty);
        header.set_reserved_u26(InlineTraceInfo::array(layout).encode());
        let layout = layout
            .layout(length)
            .ok_or_else(|| crate::Trap::AllocationTooLarge)?;
        let gc_ref = match self.alloc_raw(header, layout)? {
            Err(n) => return Ok(Err(n)),
            Ok(gc_ref) => gc_ref,
        };
        let at = gc_ref.heap_index()?.get() + ARRAY_LENGTH_OFFSET;
        self.raw_heap(self.objects_end()).write_u32(at, length)?;
        Ok(Ok(gc_ref.into_arrayref_unchecked()))
    }

    unsafe fn try_leaf_packed_array(
        &mut self,
        ty: VMSharedTypeIndex,
        len: u32,
        layout: &GcArrayLayout,
        bytes: &[u8],
    ) -> Option<u32> {
        // Use the same bounded bump frontier as compiled array.new. At its
        // limit, hand control back to normal allocation and collection policy.
        if cfg!(gc_zeal) || layout.offscript_wrapper || layout.elems_are_gc_refs {
            return None;
        }
        let size = layout.size_for_len(len)?.checked_next_multiple_of(ALIGN)?;
        let mut header = VMGcHeader::from_kind_and_index(VMGcKind::ArrayRef, ty);
        header.set_reserved_u26(InlineTraceInfo::array(layout).encode());
        let index = self.allocate(size)?;
        let memory = self.vmmemory.as_ref().unwrap();
        // SAFETY: allocate reserved the entire aligned object above. The
        // fields match alloc_uninit_array, and bytes covers the exact packed
        // payload. This collector's expose_gc_ref_to_wasm barrier is a no-op.
        unsafe {
            let base = memory.base.as_ptr().add(index as usize);
            base.cast::<VMGcHeader>().write(header);
            base.add(OBJECT_SIZE_OFFSET as usize)
                .cast::<u32>()
                .write(size);
            base.add(ARRAY_LENGTH_OFFSET as usize)
                .cast::<u32>()
                .write(len);
            core::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                base.add(layout.base_size as usize),
                bytes.len(),
            );
        }
        Some(index)
    }
    fn dealloc_uninit_array(&mut self, arrayref: VMArrayRef) -> Result<()> {
        self.forget_uninit(arrayref.as_gc_ref())
    }

    fn array_len(&self, arrayref: &VMArrayRef) -> Result<u32> {
        let at = arrayref.as_gc_ref().heap_index()?.get() + ARRAY_LENGTH_OFFSET;
        self.raw_heap(self.objects_end()).read_u32(at)
    }

    fn allocated_bytes(&self) -> usize {
        if let Some(h) = self.holes.as_deref() {
            // A swept heap: what is not free in the current and later runs.
            let free = h.free_after + u64::from(h.runs[h.current].end - self.bump_ptr());
            return usize::try_from(u64::from(self.capacity()) - free).unwrap();
        }
        match self.nursery.as_deref() {
            None => usize::try_from(self.bump_ptr()).unwrap(),
            Some(n) => usize::try_from(n.old_end + (self.bump_ptr() - n.start)).unwrap(),
        }
    }

    fn post_gc_live_bytes(&self) -> usize {
        match self.nursery.as_deref() {
            None if self.holes.is_some() => self.holes.as_deref().unwrap().live as usize,
            None => self.allocated_bytes(),
            Some(n) => usize::try_from(n.major_live).unwrap(),
        }
    }

    fn statistics(&self) -> Vec<(&'static str, u64)> {
        let s = &self.stats;
        let mut rows = vec![
            ("full_collections", s.full_collections),
            ("full_collection_nanoseconds", s.full_nanoseconds),
            ("max_full_collection_nanoseconds", s.max_full_nanoseconds),
        ];
        if self.nursery.is_some() {
            rows.extend([
                ("tail_collections", s.tail_collections),
                ("tail_collection_nanoseconds", s.tail_nanoseconds),
                ("max_tail_collection_nanoseconds", s.max_tail_nanoseconds),
                ("minor_collections", s.minor_collections),
                ("minor_collection_nanoseconds", s.minor_nanoseconds),
                ("max_minor_collection_nanoseconds", s.max_minor_nanoseconds),
                ("promoted_bytes", s.promoted_bytes),
                ("cards_scanned", s.cards_scanned),
                ("huge_pages", self.huge.pieces()),
            ]);
        }
        rows.extend([
            ("sweeps", s.sweeps),
            ("hole_switches", s.hole_switches),
            ("growth_stops", s.growth_stops),
            ("retries_skipped", s.retries_skipped),
            ("forward_nanoseconds", s.forward_nanoseconds),
            ("slide_nanoseconds", s.slide_nanoseconds),
            ("incremental_marks", s.incremental_marks),
            ("slices", s.slices),
            ("slice_nanoseconds", s.slice_nanoseconds),
            ("max_slice_nanoseconds", s.max_slice_nanoseconds),
            ("deferred_objects", s.deferred_objects),
            ("cards_rescanned", s.cards_rescanned),
            ("cards_precleaned", s.cards_precleaned),
            ("final_mark_nanoseconds", s.final_mark_nanoseconds),
            ("final_nanoseconds", s.final_nanoseconds),
            ("max_final_nanoseconds", s.max_final_nanoseconds),
        ]);
        rows
    }

    fn collection_due(&self) -> bool {
        self.collect_due
    }

    fn request_full_collection(&mut self) {
        self.compact_requested = true;
        if let Some(n) = self.nursery.as_deref_mut() {
            n.full_requested = true;
        }
    }

    fn reference_stored(&mut self, object: &VMGcRef, offset: u32) {
        if let Some(n) = self.nursery.as_deref_mut()
            && !object.is_i31()
        {
            let slot = object.as_raw_u32().saturating_add(offset);
            n.cards.mark_range(slot, slot.saturating_add(4));
        }
    }

    fn space_ranges(&self) -> Option<[(usize, usize); 2]> {
        let end = self.space_end() as usize;
        if self.holes.is_some() {
            // A swept heap: the current free run, and everything below it.
            let bump = self.bump_ptr() as usize;
            return Some([(bump, end - bump), (0, bump)]);
        }
        match self.nursery.as_deref() {
            // One space and no reserve.
            None => Some([(0, end), (end, 0)]),
            // The nursery, then the old space below it.
            Some(n) => Some([(n.start as usize, end - n.start as usize), (0, n.start as usize)]),
        }
    }

    fn set_tail_collections(&mut self, enabled: bool) {
        if let Some(n) = self.nursery.as_deref_mut() {
            n.tail_collections = enabled;
            if !enabled {
                n.prefix = Prefix::default();
            }
        }
    }

    fn set_nursery_size_override(&mut self, bytes: Option<u32>) {
        let start = if let Some(n) = self.nursery.as_deref_mut() {
            if n.size_override == bytes {
                return;
            }
            n.size_override = bytes;
            Some(n.start)
        } else {
            None
        };
        if let Some(start) = start
            && self.is_attached()
            && self.holes.is_none()
            && self.bump_ptr() == start
        {
            self.place_nursery(self.capacity());
        }
    }

    fn quick_stats(&self) -> (u32, u32, u32, u32, u64, u64) {
        let cap = if self.is_attached() {
            self.capacity()
        } else {
            0
        };
        let (nursery_used, nursery_cap, old_used) = if self.holes.is_some() {
            (self.allocated_bytes().min(u32::MAX as usize) as u32, cap, 0)
        } else if let Some(n) = self.nursery.as_deref() {
            let bump = self.bump_ptr();
            let used = bump.saturating_sub(n.start);
            let ncap = self.space_end().saturating_sub(n.start);
            (used, ncap, n.old_end)
        } else {
            (self.bump_ptr(), cap, 0)
        };
        (
            nursery_used,
            nursery_cap,
            old_used,
            cap,
            self.stats.minor_collections,
            self.stats.full_collections,
        )
    }

    fn minor_young_start(&self) -> Option<u32> {
        if self.marking.is_none() && self.minor_collection_suffices() {
            self.nursery.as_deref().map(|n| n.start)
        } else {
            None
        }
    }

    fn object_statistics(&self) -> Result<Vec<(u32, u64, u64)>> {
        let mut counts = crate::hash_map::HashMap::<u32, (u64, u64)>::new();
        self.walk_objects(&mut |_, ty, size| {
            let entry = counts.entry(ty.map_or(u32::MAX, |ty| ty.bits())).or_default();
            entry.0 += 1;
            entry.1 += u64::from(size);
        })?;
        let mut result: Vec<_> = counts
            .into_iter()
            .map(|(ty, (count, bytes))| (ty, count, bytes))
            .collect();
        result.sort_unstable();
        Ok(result)
    }

    fn visit_objects(
        &self,
        visit: &mut dyn FnMut(u32, Option<VMSharedTypeIndex>),
    ) -> Result<bool> {
        self.walk_objects(&mut |at, ty, _| visit(at, ty))?;
        Ok(true)
    }

    fn forget_trace_infos(&mut self) -> bool {
        self.trace_infos.clear();
        self.ool_offsets.clear();
        true
    }

    fn reclaim_unused_pages(&mut self, keep_bytes: usize) -> Result<usize> {
        assert_eq!(self.no_gc_count, 0);
        if cfg!(gc_zeal) {
            return Ok(0);
        }
        self.huge.cancel();
        let end = self.space_end() as usize;
        if let Some(h) = self.holes.as_deref() {
            // A swept heap: the free end of its top run.
            let last = h.runs.len() - 1;
            let top = h.runs[last];
            let from = if h.current == last { self.bump_ptr() } else { top.next } as usize;
            let unused = from.saturating_add(keep_bytes).min(top.end as usize)..top.end as usize;
            let Some(memory) = &mut self.memory else {
                return Ok(0);
            };
            return memory.discard_unused_pages(unused);
        }
        let unused = (self.bump_ptr() as usize).saturating_add(keep_bytes).min(end)..end;
        // A generational heap's old space also has free room below the nursery.
        let old_free = self.nursery.as_deref().map(|n| {
            (n.old_end as usize).saturating_add(keep_bytes).min(n.start as usize)..n.start as usize
        });
        let Some(memory) = &mut self.memory else {
            return Ok(0);
        };
        let mut discarded = memory.discard_unused_pages(unused)?;
        if let Some(range) = old_free {
            discarded += memory.discard_unused_pages(range)?;
        }
        Ok(discarded)
    }

    fn gc<'a, 'b>(
        &'a mut self,
        roots: GcRootsIter<'a>,
        trace_state: &'a mut GcStoreTraceState<'b>,
    ) -> Box<dyn GarbageCollection + 'a>
    where
        'b: 'a,
    {
        assert_eq!(self.no_gc_count, 0, "Cannot GC inside a no-GC scope!");
        // An allocation libcall asked for this collection to start
        // incremental marking (`allocate_swept`).
        if self.collect_due
            && self.marking.is_none()
            && self.holes.is_some()
            && !self.compact_requested
            && !self.nursery.as_deref().is_some_and(|n| n.full_requested)
        {
            return Box::new(StartMarking {
                roots,
                heap: self,
                done: false,
            });
        }
        self.collect_due = false;
        if self.minor_collection_suffices() {
            return Box::new(MinorCollection {
                roots,
                trace_state,
                heap: self,
                done: false,
            });
        }
        let rebuild_crossing = self
            .nursery
            .as_deref()
            .is_some_and(|n| !n.pretenure_after_full().0);
        // A collection may sweep instead of compacting when no minor
        // collection follows it (which needs a dense old space and a crossing
        // map) and none was requested. A retry of a stopped nursery in a
        // swept heap decides after marking (`RETRY_ESTIMATE_MIN_BYTES`).
        let requested =
            self.compact_requested || self.nursery.as_deref().is_some_and(|n| n.full_requested);
        let estimate_retry = rebuild_crossing
            && !requested
            && self.holes.is_some()
            && self.nursery.as_deref().is_some_and(|n| n.pretenure);
        let may_sweep = (!rebuild_crossing || estimate_retry) && !requested;
        // Only replace an automatic full collection caused by pressure
        // from promotions or by promoted sentinels, most of which die young.
        // A forced full or a stopped or swept nursery must retain the
        // ordinary full semantics.
        let tail = !requested
            && rebuild_crossing
            && self.holes.is_none()
            && self.marking.is_none()
            && self.nursery.as_deref().is_some_and(|n| {
                n.prefix.may_stay()
                    && n.crossing_valid
                    && !n.pretenure
                    && self.nursery_used() != 0
                    && (self.sentinels_due(n)
                        || n.old_end - n.prefix.end
                            >= (self.capacity() - n.start).saturating_mul(2))
            });
        Box::new(MarkCompactCollection {
            tail,
            roots,
            trace_state,
            heap: self,
            phase: Phase::MarkRoots,
            end: 0,
            new_end: 0,
            dense_end: 0,
            cursor: 0,
            destination: 0,
            clock: Clock::start(),
            crossing_writer: CrossingWriter::new(ALIGN),
            rebuild_crossing,
            may_sweep,
            estimate_retry,
            swept: None,
            incremental: false,
            marking_allocated: 0,
            swept_log: false,
        })
    }

    unsafe fn vmctx_gc_heap_data(&self) -> NonNull<u8> {
        NonNull::from(&self.vmctx_data).cast::<u8>()
    }

    fn take_memory(&mut self) -> crate::vm::Memory {
        debug_assert!(self.is_attached());
        self.vmmemory.take();
        self.huge.cancel();
        self.memory.take().unwrap()
    }

    unsafe fn replace_memory(&mut self, memory: crate::vm::Memory, delta_bytes_grown: u64) {
        debug_assert!(self.memory.is_none());
        debug_assert!(!memory.is_shared_memory());
        self.vmmemory = Some(memory.vmmemory());
        self.memory = Some(memory);
        self.resize_space();

        if cfg!(gc_zeal) && delta_bytes_grown > 0 {
            let slice = self.heap_slice_mut();
            let len = slice.len();
            let delta_bytes_grown = usize::try_from(delta_bytes_grown).unwrap();
            slice[len - delta_bytes_grown..].fill(POISON);
        }
        self.initialize_null_header();
    }

    #[inline]
    fn vmmemory(&self) -> VMMemoryDefinition {
        debug_assert!(self.is_attached());
        let vmmemory = self.vmmemory.as_ref().unwrap();
        VMMemoryDefinition {
            base: vmmemory.base,
            current_length: AtomicUsize::new(vmmemory.current_length()),
        }
    }
}

/// The collection that starts incremental marking of a swept generational
/// heap: it clears the cards and marks the roots (`IncrementalMark`).
struct StartMarking<'a> {
    roots: GcRootsIter<'a>,
    heap: &'a mut MarkCompactHeap,
    done: bool,
}

impl GarbageCollection for StartMarking<'_> {
    fn collect_increment(&mut self) -> Result<GcProgress> {
        if self.done {
            return Ok(GcProgress::Complete);
        }
        let clock = Clock::start();
        let heap = &mut *self.heap;
        let capacity = heap.capacity();
        let words = (capacity as usize).div_ceil(1 << BLOCK_SHIFT);
        heap.live.clear();
        heap.live.resize(words, 0);
        heap.starts.clear();
        heap.starts.resize(words, 0);
        heap.mark_stack.clear();
        // From now on the cards record the stores into objects that slices
        // may already have traced.
        heap.nursery.as_deref_mut().unwrap().cards.clear_range(0, capacity);
        let raw = heap.raw_heap(heap.objects_end());
        let bump = heap.bump_ptr();
        let mut marker =
            Marker::with_starts(raw, &mut heap.live, &mut heap.mark_stack, &mut heap.starts);
        for root in self.roots.by_ref() {
            let gc_ref = root.get()?;
            if gc_ref.is_i31() {
                continue;
            }
            marker.mark(gc_ref.as_raw_u32())?;
        }
        let h = heap.holes.as_deref().unwrap();
        let nexts: Vec<u32> = h
            .runs
            .iter()
            .enumerate()
            .map(|(j, r)| if j == h.current { bump } else { r.next })
            .collect();
        let free = h.free_after + u64::from(h.runs[h.current].end - bump);
        let slice_bytes = u64::from(heap.sweep_policy.slice_bytes);
        // Every live and new object, within `MARK_FINISH_PERCENT` of the
        // free space.
        let slice_budget = ((u64::from(h.live) + free) * slice_bytes * 100
            / (free * MARK_FINISH_PERCENT).max(1))
        .max(slice_bytes);
        let allocated_at_slice = heap.allocated_bytes() as u64;
        let first_run = heap.holes.as_deref().unwrap().current;
        heap.marking = Some(Box::new(IncrementalMark {
            traced: nexts.clone(),
            seen: nexts,
            first_run,
            deferred: Vec::new(),
            slice_budget,
            allocated_at_slice,
            allocated_at_start: allocated_at_slice,
            card_cursor: 0,
        }));
        heap.collect_due = false;
        heap.cap_space_end();
        let nanoseconds = clock.nanoseconds();
        log_pause(&heap.sweep_policy, "start", nanoseconds);
        let s = &mut heap.stats;
        s.incremental_marks += 1;
        s.slices += 1;
        s.slice_nanoseconds += nanoseconds;
        s.max_slice_nanoseconds = s.max_slice_nanoseconds.max(nanoseconds);
        self.done = true;
        Ok(GcProgress::Complete)
    }
}

/// The last granule set in `bits` at or before `granule`.
fn prev_marked(bits: &[u64], granule: usize) -> Option<usize> {
    let mut word = granule / BLOCK_GRANULES;
    let mut w = if word >= bits.len() {
        word = bits.len().checked_sub(1)?;
        bits[word]
    } else {
        bits[word] & (u64::MAX >> (BLOCK_GRANULES - 1 - granule % BLOCK_GRANULES))
    };
    loop {
        if w != 0 {
            return Some(word * BLOCK_GRANULES + (BLOCK_GRANULES - 1) - w.leading_zeros() as usize);
        }
        word = word.checked_sub(1)?;
        w = bits[word];
    }
}

/// Precleaning: from card `cursor` on, up to the card of `end`, clear up
/// to `PRECLEAN_CARDS` dirty cards and mark the referents of the reference
/// fields in each card of the marked objects that overlap it, which the
/// caller then traces. A card with an object whose trace information is not
/// cached stays dirty. Returns the next cursor and the cards rescanned.
fn preclean_cards(
    marker: &mut Marker<'_>,
    cards: &mut CardTable,
    end: u32,
    mut cursor: usize,
    offsets: &crate::hash_map::HashMap<u32, Box<[u32]>>,
) -> Result<(usize, u64)> {
    let count = (end as usize).div_ceil(CARD_SIZE as usize);
    let raw = marker.heap;
    let mut rescanned = 0;
    while rescanned < PRECLEAN_CARDS as u64 && cursor < count {
        let Some(i) = cards.cards(cursor, count).iter().position(|&c| c != 0) else {
            cursor = count;
            break;
        };
        let card = cursor + i;
        cursor = card + 1;
        rescanned += 1;
        cards.cards(card, card + 1)[0] = 0;
        let low = u32::try_from(card << CARD_SHIFT)?;
        let high = low.saturating_add(CARD_SIZE).min(end);
        let low_granule = (low >> GRANULE_SHIFT) as usize;
        let high_granule = (high as usize).div_ceil(ALIGN as usize);
        let mut next = prev_marked(marker.starts, low_granule)
            .or_else(|| next_marked_below(marker.starts, low_granule, high_granule));
        while let Some(granule) = next {
            let at = u32::try_from(granule << GRANULE_SHIFT)?;
            if at >= high {
                break;
            }
            let object = raw.object(at)?;
            if at + object.1 > low
                && !for_each_gc_ref_slot_between_cached(&raw, at, object, low, high, offsets, marker)?
            {
                cards.cards(card, card + 1)[0] = 1;
            }
            next = next_marked_below(marker.starts, granule + 1, high_granule);
        }
    }
    Ok((cursor, rescanned))
}

/// `for_each_gc_ref_slot_between` without the store's trace state, as
/// `for_each_gc_ref_slot_cached`.
fn for_each_gc_ref_slot_between_cached<V: SlotVisitor>(
    heap: &RawHeap,
    at: u32,
    object: (u32, u32),
    low: u32,
    high: u32,
    offsets: &crate::hash_map::HashMap<u32, Box<[u32]>>,
    visitor: &mut V,
) -> Result<bool> {
    let (word, size) = object;
    match InlineTraceInfo::decode(word & VMGcKind::UNUSED_MASK) {
        InlineTraceInfo::Array { elems_are_gc_refs } => {
            if elems_are_gc_refs {
                array_slots_between(heap, at, size, low, high, visitor)?;
            }
        }
        InlineTraceInfo::Struct { gc_ref_bitmap } => {
            struct_slots_between(at, size, gc_ref_bitmap, low, high, visitor)?;
        }
        InlineTraceInfo::OutOfLine => {
            let mut filter = Between { low, high, visitor };
            return for_each_gc_ref_slot_cached(heap, at, object, offsets, &mut filter);
        }
    }
    Ok(true)
}

/// Visit the reference elements of the array at `at` (of `size` bytes)
/// between the heap offsets `low` and `high`.
#[inline(always)]
fn array_slots_between<V: SlotVisitor>(
    heap: &RawHeap,
    at: u32,
    size: u32,
    low: u32,
    high: u32,
    visitor: &mut V,
) -> Result<()> {
    // Safety: the length is inside the minimum object size.
    let len = unsafe { heap.read_in_object(at + ARRAY_LENGTH_OFFSET) };
    let bytes = u64::from(len) * 4 + u64::from(GC_REF_ARRAY_ELEMS_OFFSET);
    if bytes > u64::from(size) {
        bail_bug!("array elements outside the array");
    }
    let first = at + GC_REF_ARRAY_ELEMS_OFFSET;
    // The size check above bounds `bytes` to a u32 within this object.
    let end = (at + bytes as u32).min(high);
    // The first element at or after `low`.
    let mut field = if low > first {
        first + (low - first).next_multiple_of(4)
    } else {
        first
    };
    while field < end {
        visitor.visit(field)?;
        field += 4;
    }
    Ok(())
}

/// Incremental marking's final rescan: for every dirty card below `end`,
/// mark the referents of the reference fields in the card of the marked
/// objects (those with a bit in `marker.starts`) that overlap it. Returns the
/// number of dirty cards.
fn rescan_dirty_cards(
    marker: &mut Marker<'_>,
    cards: &mut CardTable,
    end: u32,
    trace_infos: &mut TraceInfos,
    trace_state: &mut GcStoreTraceState<'_>,
) -> Result<u64> {
    let count = (end as usize).div_ceil(CARD_SIZE as usize);
    let raw = marker.heap;
    let mut rescanned = 0;
    let mut card = 0;
    while card < count {
        let Some(i) = cards.cards(card, count).iter().position(|&c| c != 0) else {
            break;
        };
        card += i;
        rescanned += 1;
        let low = u32::try_from(card << CARD_SHIFT)?;
        let high = low.saturating_add(CARD_SIZE).min(end);
        let low_granule = (low >> GRANULE_SHIFT) as usize;
        let high_granule = (high as usize).div_ceil(ALIGN as usize);
        let mut next = prev_marked(marker.starts, low_granule)
            .or_else(|| next_marked_below(marker.starts, low_granule, high_granule));
        while let Some(granule) = next {
            let at = u32::try_from(granule << GRANULE_SHIFT)?;
            if at >= high {
                break;
            }
            let object = raw.object(at)?;
            if at + object.1 > low {
                for_each_gc_ref_slot_between(
                    &raw,
                    at,
                    object,
                    low,
                    high,
                    trace_infos,
                    trace_state,
                    marker,
                )?;
            }
            next = next_marked_below(marker.starts, granule + 1, high_granule);
        }
        card += 1;
    }
    Ok(rescanned)
}

struct MarkCompactCollection<'a, 'b> {
    roots: GcRootsIter<'a>,
    trace_state: &'a mut GcStoreTraceState<'b>,
    heap: &'a mut MarkCompactHeap,
    phase: Phase,
    /// The bump pointer when the collection started: the end of the objects.
    end: u32,
    /// The bump pointer after the collection: the end of the live objects.
    new_end: u32,
    /// End of the initial run of live granules. Mark bits stay fixed during
    /// forwarding and sliding, so scan it once, regardless of slide count.
    dense_end: u32,
    /// Where the slide continues: the end of the last object it moved.
    cursor: u32,
    /// Where the slide moves the next object.
    destination: u32,
    /// When the collection started.
    clock: Clock,
    /// The generational crossing map's progress during the slide.
    crossing_writer: CrossingWriter,
    /// Whether the slide rebuilds the crossing map: only when minor
    /// collections follow this collection.
    rebuild_crossing: bool,
    /// Whether the collection may sweep instead of compacting.
    may_sweep: bool,
    /// The collection retries the nursery unless the marking estimates its
    /// survival high (`RETRY_ESTIMATE_MIN_BYTES`); it may sweep until then.
    estimate_retry: bool,
    /// A sweep's free runs, their bytes and the live bytes, from `forward`
    /// to `finish`.
    swept: Option<(Vec<Run>, u64, u64)>,
    /// Leave the compact prefix in place, tracing only its remembered edges.
    tail: bool,
    /// The collection finishes incremental marking.
    incremental: bool,
    /// Bytes allocated while incremental marking ran: marked, so kept by
    /// this collection, but not counted in the live set its growth
    /// decisions use (`major_live`). Floating garbage otherwise grew splay's
    /// heap from 256 to 320 MiB once its counted live set crossed the
    /// utilization threshold.
    marking_allocated: u64,
    /// The collection swept (for `OFFSCRIPT_GC_LOG`).
    swept_log: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    MarkRoots,
    Mark,
    Forward,
    Slide,
    Done,
}

impl MarkCompactCollection<'_, '_> {
    /// Clear the bitmap and mark the roots.
    fn mark_roots(&mut self) -> Result<GcProgress> {
        log::trace!("Begin mark-compact collection: marking roots");
        let end = self.heap.objects_end();
        assert!(end <= self.heap.capacity());
        self.end = end;
        let words = (end as usize).div_ceil(1 << BLOCK_SHIFT);
        if let Some(marking) = self.heap.marking.take() {
            return self.finish_incremental_marking(marking, words);
        }
        self.heap.live.clear();
        self.heap.live.resize(words, 0);
        self.heap.mark_stack.clear();

        let raw = self.heap.raw_heap(end);
        if self.tail {
            let n = self.heap.nursery.as_deref_mut().unwrap();
            let count = (n.prefix.end as usize).div_ceil(CARD_SIZE as usize);
            for (card, &dirty) in n.cards.cards(0, count).iter().enumerate() {
                if dirty != 0 {
                    n.prefix.remember(card);
                }
            }
            if self.heap.sweep_policy.verify {
                n.prefix.verify(raw, &mut self.heap.trace_infos, self.trace_state)?;
            }
            // Keep the dense prefix live at identity addresses. Do not mark
            // granule zero, reserved for null.
            set_granules(&mut self.heap.live, 1, (n.prefix.end >> GRANULE_SHIFT) as usize - 1);
        }
        let mut marker = Marker::new(
            raw,
            &mut self.heap.live,
            &mut self.heap.mark_stack,
        );
        if self.tail {
            let n = self.heap.nursery.as_deref().unwrap();
            n.prefix.visit(
                raw, &n.crossing, &mut self.heap.trace_infos, self.trace_state, &mut marker,
            )?;
        }
        for root in self.roots.by_ref() {
            let gc_ref = root.get()?;
            if gc_ref.is_i31() {
                continue;
            }
            marker.mark(gc_ref.as_raw_u32())?;
        }
        self.phase = Phase::Mark;
        Ok(GcProgress::Continue)
    }

    /// The final collection of incremental marking: mark the roots again,
    /// the new objects no slice traced and the referents of the marked
    /// objects in dirty cards, and queue the deferred objects; the mark phase
    /// then traces the rest.
    fn finish_incremental_marking(
        &mut self,
        mut m: Box<IncrementalMark>,
        words: usize,
    ) -> Result<GcProgress> {
        self.incremental = true;
        self.marking_allocated = (self.heap.allocated_bytes() as u64).saturating_sub(m.allocated_at_start);
        let heap = &mut *self.heap;
        // Nothing is marked above the objects' end.
        heap.live.truncate(words);
        heap.starts.truncate(words);
        let raw = heap.raw_heap(self.end);
        let bump = heap.bump_ptr();
        let MarkCompactHeap {
            live,
            starts,
            mark_stack,
            holes,
            nursery,
            trace_infos,
            ool_offsets,
            stats,
            ..
        } = heap;
        let mut marker = Marker::with_starts(raw, live, mark_stack, starts);
        for root in self.roots.by_ref() {
            let gc_ref = root.get()?;
            if gc_ref.is_i31() {
                continue;
            }
            marker.mark(gc_ref.as_raw_u32())?;
        }
        let h = holes.as_deref().unwrap();
        let n = nursery.as_deref_mut().unwrap();
        for j in m.first_run..h.runs.len() {
            let now = if j == h.current { bump } else { h.runs[j].next };
            let from = m.traced[j];
            let mut at = from;
            while at < now {
                at += marker.mark_new(at)?;
            }
            n.cards.clear_inside(from, at);
        }
        stats.cards_rescanned +=
            rescan_dirty_cards(&mut marker, &mut n.cards, self.end, trace_infos, self.trace_state)?;
        stats.deferred_objects += m.deferred.len() as u64;
        for at in m.deferred.drain(..) {
            // Cache an out-of-line type's trace information for the next
            // slices.
            let (word, _) = raw.object(at)?;
            // Safety: the type index is inside the header.
            let ty = unsafe { raw.read_in_object(at + TYPE_INDEX_OFFSET) };
            if matches!(
                InlineTraceInfo::decode(word & VMGcKind::UNUSED_MASK),
                InlineTraceInfo::OutOfLine
            ) && !ool_offsets.contains_key(&ty)
            {
                if let TraceInfo::Struct { gc_ref_offsets } =
                    trace_infos.trace_info(&VMSharedTypeIndex::new(ty), self.trace_state)?
                {
                    ool_offsets.insert(ty, gc_ref_offsets.to_vec().into_boxed_slice());
                }
            }
            marker.stack.push(at);
        }
        self.phase = Phase::Mark;
        Ok(GcProgress::Continue)
    }

    /// `OFFSCRIPT_GC_VERIFY=1`: mark everything reachable from the roots
    /// again, into a scratch bitmap, and fail if incremental marking missed
    /// any of it.
    fn verify_marking(&mut self) -> Result<()> {
        let heap = &mut *self.heap;
        let mut scratch = alloc::vec![0u64; heap.live.len()];
        let mut stack = Vec::new();
        let mut trace_infos = mem::take(&mut heap.trace_infos);
        let raw = heap.raw_heap(self.end);
        let mut marker = Marker::new(raw, &mut scratch, &mut stack);
        self.roots.rewind();
        for root in self.roots.by_ref() {
            let gc_ref = root.get()?;
            if !gc_ref.is_i31() {
                marker.mark(gc_ref.as_raw_u32())?;
            }
        }
        if let Some(tables) = self.trace_state.ephemerons.as_deref_mut() { tables.restart_marking(); }
        let result = (|| -> Result<()> {
            loop {
                if marker.drain(usize::MAX, &mut trace_infos, self.trace_state)? { continue; }
                let values = marker.conditional_values(self.trace_state, &mut trace_infos)?;
                if values.is_empty() { return Ok(()); }
                for value in values { marker.mark(value)?; }
            }
        })();
        heap.trace_infos = trace_infos;
        result?;
        for (word, (&full, &incremental)) in scratch.iter().zip(&heap.live).enumerate() {
            let missed = full & !incremental;
            if missed != 0 {
                let at = (word * BLOCK_GRANULES + missed.trailing_zeros() as usize) << GRANULE_SHIFT;
                bail_bug!("incremental marking missed the live object at {at:#x}");
            }
        }
        Ok(())
    }

    /// Trace up to `OBJECTS_PER_INCREMENT` objects of the mark stack.
    fn mark_increment(&mut self) -> Result<GcProgress> {
        let mut trace_infos = mem::take(&mut self.heap.trace_infos);
        let mut marker = Marker::new(
            self.heap.raw_heap(self.end),
            &mut self.heap.live,
            &mut self.heap.mark_stack,
        );
        let result = marker.drain(OBJECTS_PER_INCREMENT, &mut trace_infos, self.trace_state);
        self.heap.trace_infos = trace_infos;
        if !result? {
            if self.trace_state.ephemerons.is_some() {
                let values = marker.conditional_values(self.trace_state, &mut self.heap.trace_infos)?;
                if !values.is_empty() {
                    for value in values { marker.mark(value)?; }
                    return Ok(GcProgress::Continue);
                }
            }
            self.phase = Phase::Forward;
        }
        Ok(GcProgress::Continue)
    }

    /// A retry of a stopped nursery: keep it stopped and sweep when the
    /// marked share of the latest allocation shows survival high (objects
    /// allocated while marking incrementally are all marked, so such a
    /// collection retries); otherwise compact and run the nursery again.
    fn decide_retry(&mut self) {
        let heap = &*self.heap;
        let (allocated, marked) = match heap.holes.as_deref() {
            Some(h) if !self.incremental => {
                h.recent_survival(heap.bump_ptr(), &heap.live, u64::from(NURSERY_BYTES))
            }
            _ => (0, 0),
        };
        if allocated >= RETRY_ESTIMATE_MIN_BYTES && marked * 100 > allocated * survival_limit_percent() {
            self.rebuild_crossing = false;
            self.heap.stats.retries_skipped += 1;
        } else {
            self.may_sweep = false;
            self.estimate_retry = false;
        }
    }

    /// Compute the block table, then update the roots and the `externref`
    /// list, and free the host data of dead `externref`s.
    fn forward(&mut self) -> Result<GcProgress> {
        log::trace!("Mark-compact collection: computing new addresses");
        if self.heap.mark_stack.capacity() > RETAINED_MARK_STACK_ENTRIES {
            self.heap.mark_stack = Vec::new();
        }
        if self.incremental {
            self.heap.stats.final_mark_nanoseconds += self.clock.nanoseconds();
            if self.heap.sweep_policy.verify {
                self.verify_marking()?;
            }
        }
        if self.estimate_retry {
            self.decide_retry();
        }
        let heap = &mut *self.heap;
        // Sweep, leaving the live objects in place, when the free runs it
        // would reuse hold most of the free space; otherwise compact.
        if self.may_sweep {
            let capacity = heap.capacity();
            let mut runs = heap.holes.take().map(|h| h.runs).unwrap_or_default();
            let policy = heap.sweep_policy;
            let (usable, live_bytes) = free_runs(&heap.live, capacity, policy.min_hole, &mut runs);
            let free = u64::from(capacity - ALIGN).saturating_sub(live_bytes);
            if usable * 100 >= free.saturating_mul(policy.usable_percent) {
                self.swept = Some((runs, usable, live_bytes));
            }
        }
        let sweep = self.swept.is_some();
        let forwarding = if sweep {
            None
        } else {
            self.new_end = block_bases(&heap.live, &mut heap.block_base);
            if self.tail {
                let n = heap.nursery.as_deref().unwrap();
                let nursery = heap.capacity() - n.start;
                // Dead prefix objects may keep a growing graph alive. Bound
                // this effect before changing roots, weak slots or objects.
                // Keep cache invalidation conservative for both outcomes.
                if self.new_end - n.prefix.end > nursery.max(n.prefix.end / 8)
                    || heap.capacity() - self.new_end < nursery.saturating_mul(2)
                {
                    self.tail = false;
                    self.roots.rewind();
                    if let Some(tables) = self.trace_state.ephemerons.as_deref_mut() {
                        tables.restart_marking();
                    }
                    return self.mark_roots();
                }
            }
            self.dense_end = dense_end(&heap.live, self.end);
            Some(Forwarding::new(&heap.live, &heap.block_base, self.end, self.dense_end))
        };
        let live = &heap.live;
        let forward = |at: u32| match &forwarding {
            Some(forwarding) => forwarding.forward(at),
            None => Ok(at),
        };

        if !sweep {
            self.roots.rewind();
            for mut root in self.roots.by_ref() {
                let gc_ref = root.get()?;
                if gc_ref.is_i31() {
                    continue;
                }
                let new = forward(gc_ref.as_raw_u32())?;
                match NonZeroU32::new(new).and_then(VMGcRef::from_heap_index) {
                    Some(r) => root.set(r),
                    None => bail_bug!("invalid forwarded root"),
                }
            }
        }

        // Free the dead `externref`s' host data; relink the live ones with
        // their new addresses (written at their old ones, which the slide
        // then moves).
        let raw = RawHeap {
            base: heap.vmmemory.as_ref().unwrap().base.as_ptr(),
            len: heap.vmmemory.as_ref().unwrap().current_length(),
            end: self.end,
        };
        let next_offset = u32::try_from(mem::offset_of!(VMCopyingExternRef, next_extern_ref))?;
        let host_data_offset = u32::try_from(mem::offset_of!(VMCopyingExternRef, host_data))?;
        // A generational heap's young list joins the old one.
        let young = heap
            .nursery
            .as_deref_mut()
            .and_then(|n| n.young_extern_refs.take())
            .map(|e| e.as_gc_ref().as_raw_u32());
        let lists = [heap.extern_ref_head.take().map(|e| e.as_gc_ref().as_raw_u32()), young];
        let mut previous: Option<u32> = None;
        let mut head: Option<u32> = None;
        for mut link in lists {
        while let Some(at) = link {
            if at < ALIGN || at >= self.end || !at.is_multiple_of(ALIGN) {
                bail_bug!("externref {at:#x} outside the heap's objects");
            }
            let next = raw.read_u32(at + next_offset)?;
            let granule = (at >> GRANULE_SHIFT) as usize;
            if live[granule / BLOCK_GRANULES] >> (granule % BLOCK_GRANULES) & 1 != 0 {
                let new = forward(at)?;
                match previous {
                    Some(previous) => raw.write_u32(previous + next_offset, new)?,
                    None => head = Some(new),
                }
                previous = Some(at);
            } else {
                match ExternRefHostDataId::from_raw(raw.read_u32(at + host_data_offset)?) {
                    Some(id) => {
                        self.trace_state.host_data_table.dealloc(id)?;
                    }
                    None => bail_bug!("invalid `ExternRefHostDataId`"),
                }
            }
            link = (next != 0).then_some(next);
        }
        }
        if let Some(previous) = previous {
            raw.write_u32(previous + next_offset, 0)?;
        }
        heap.extern_ref_head = match head {
            None => None,
            Some(head) => match NonZeroU32::new(head).and_then(VMGcRef::from_heap_index) {
                Some(r) => Some(r.into_externref_unchecked()),
                None => bail_bug!("invalid externref list head"),
            },
        };

        if let Some(tables) = self.trace_state.ephemerons.as_deref_mut() {
            tables.resolve(|at| raw.read_u32(at), |at,v| raw.write_u32(at,v), |at| {
                let bit = (at >> GRANULE_SHIFT) as usize;
                if live.get(bit/64).is_some_and(|w| w & (1 << (bit%64)) != 0) { forward(at) } else { Ok(0) }
            }, false)?;
        }
        if let Some(weak_refs) = self.trace_state.weak_refs.as_deref_mut() {
            weak_refs.sweep(|at| {
                let granule = (at >> GRANULE_SHIFT) as usize;
                if live[granule / BLOCK_GRANULES] >> (granule % BLOCK_GRANULES) & 1 == 0 {
                    Ok(0)
                } else {
                    forward(at)
                }
            })?;
        }

        if sweep {
            self.finish();
            return Ok(GcProgress::Complete);
        }
        let start = if self.tail {
            let n = heap.nursery.as_deref().unwrap();
            let mut updater = Updater {
                heap: raw,
                forwarding: Forwarding::new(live, &heap.block_base, self.end, self.dense_end),
            };
            n.prefix.visit(raw, &n.crossing, &mut heap.trace_infos, self.trace_state, &mut updater)?;
            n.prefix.end
        } else {
            ALIGN
        };
        self.crossing_writer = CrossingWriter::new(start);
        self.cursor = start;
        self.destination = start;
        self.phase = Phase::Slide;
        Ok(GcProgress::Continue)
    }

    /// Update and move up to `OBJECTS_PER_INCREMENT` live objects, in
    /// address order from `cursor`.
    fn slide_increment(&mut self) -> Result<GcProgress> {
        let mut trace_infos = mem::take(&mut self.heap.trace_infos);
        // A generational heap's crossing map is rebuilt as objects move.
        let mut crossing = self
            .heap
            .nursery
            .as_deref_mut()
            .filter(|_| self.rebuild_crossing)
            .map(|n| mem::take(&mut n.crossing));
        let result = self.slide(&mut trace_infos, crossing.as_mut());
        if let (Some(n), Some(crossing)) = (self.heap.nursery.as_deref_mut(), crossing) {
            n.crossing = crossing;
        }
        self.heap.trace_infos = trace_infos;
        if !result? {
            if self.tail && self.heap.sweep_policy.verify {
                let raw = self.heap.raw_heap(self.new_end);
                self.heap.nursery.as_deref().unwrap().prefix.verify(
                    raw, &mut self.heap.trace_infos, self.trace_state,
                )?;
            }
            self.finish();
            return Ok(GcProgress::Complete);
        }
        Ok(GcProgress::Continue)
    }

    /// Returns whether live objects remain. New addresses of references
    /// take a population count each, which baseline x86-64 lacks: use the
    /// `popcnt` instruction where the CPU has it.
    fn slide(
        &mut self,
        trace_infos: &mut TraceInfos,
        crossing: Option<&mut Vec<u16>>,
    ) -> Result<bool> {
        #[cfg(all(feature = "std", target_arch = "x86_64"))]
        if std::is_x86_feature_detected!("popcnt") {
            // Safety: the CPU has `popcnt`.
            return unsafe { self.slide_popcnt(trace_infos, crossing) };
        }
        self.slide_objects(trace_infos, crossing)
    }

    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    #[target_feature(enable = "popcnt")]
    unsafe fn slide_popcnt(
        &mut self,
        trace_infos: &mut TraceInfos,
        crossing: Option<&mut Vec<u16>>,
    ) -> Result<bool> {
        self.slide_objects(trace_infos, crossing)
    }

    #[inline(always)]
    fn slide_objects(
        &mut self,
        trace_infos: &mut TraceInfos,
        mut crossing: Option<&mut Vec<u16>>,
    ) -> Result<bool> {
        let heap = &*self.heap;
        let raw = heap.raw_heap(self.end);
        let mut updater = Updater {
            heap: raw,
            forwarding: Forwarding::new(&heap.live, &heap.block_base, self.end, self.dense_end),
        };
        let live = updater.forwarding.live;
        let mut at = self.cursor;
        // Live objects are contiguous after the collection, in address order:
        // each one moves to the end of the one before.
        let mut to = self.destination;
        for _ in 0..OBJECTS_PER_INCREMENT {
            // Every granule in the dense prefix is live, so the end of the
            // previous object already gives the start of the next one there.
            let object = if at < updater.forwarding.dense_end {
                at
            } else {
                let granule = (at >> GRANULE_SHIFT) as usize;
                let Some(granule) = next_marked(live, granule) else {
                    self.cursor = self.end;
                    self.destination = to;
                    return Ok(false);
                };
                u32::try_from(granule << GRANULE_SHIFT)?
            };
            let header = raw.object(object)?;
            let size = header.1;
            for_each_gc_ref_slot(&raw, object, header, trace_infos, self.trace_state, &mut updater)?;
            debug_assert_eq!(updater.forwarding.forward(object).ok(), Some(to));
            // The objects walked so far are disjoint and below `object`, so
            // `to` is not above it.
            if to != object {
                if to > object {
                    bail_bug!("GC object would move up during compaction");
                }
                // Safety: `raw.object` checked the source extent. The
                // destination is below the source and has the same size.
                unsafe {
                    move_down(
                        raw.base.add(object as usize),
                        raw.base.add(to as usize),
                        size as usize,
                    )
                };
            }
            if let Some(crossing) = crossing.as_deref_mut() {
                self.crossing_writer.note(crossing, to, size)?;
            }
            to += size;
            at = object + size;
        }
        self.cursor = at;
        self.destination = to;
        Ok(true)
    }

    fn finish(&mut self) {
        self.swept_log = self.swept.is_some();
        if self.swept.is_some() {
            self.finish_sweep();
        } else {
            self.finish_compaction();
        }
        self.heap.compact_requested = false;
        let s = &mut self.heap.stats;
        let nanoseconds = self.clock.nanoseconds();
        if self.tail {
            s.tail_collections += 1;
            s.tail_nanoseconds += nanoseconds;
            s.max_tail_nanoseconds = s.max_tail_nanoseconds.max(nanoseconds);
            log_pause(&self.heap.sweep_policy, "tail", nanoseconds);
            #[cfg(feature = "std")]
            if self.heap.sweep_policy.log {
                let n = self.heap.nursery.as_deref().unwrap();
                std::eprintln!(
                    "OFFSCRIPT_GC_TAIL {{\"prefix\":{},\"end\":{},\"live\":{},\"ns\":{nanoseconds}}}",
                    n.prefix.end, self.end, self.new_end,
                );
            }
            self.phase = Phase::Done;
            return;
        }
        s.full_collections += 1;
        log_pause(&self.heap.sweep_policy, "full", nanoseconds);
        s.full_nanoseconds += nanoseconds;
        s.max_full_nanoseconds = s.max_full_nanoseconds.max(nanoseconds);
        if self.incremental {
            s.final_nanoseconds += nanoseconds;
            s.max_final_nanoseconds = s.max_final_nanoseconds.max(nanoseconds);
        }
        #[cfg(feature = "std")]
        if self.heap.sweep_policy.log {
            let kind = match (self.swept_log, self.may_sweep, self.rebuild_crossing) {
                (true, _, _) => "sweep",
                (false, true, _) => "compact-fragmented",
                (false, false, true) => "compact-nursery",
                (false, false, false) => "compact-requested",
            };
            std::eprintln!(
                "OFFSCRIPT_GC_FULL {{\"kind\":\"{kind}\",\"incremental\":{},\"end\":{},\"live\":{},\"capacity\":{},\"ns\":{nanoseconds}}}",
                self.incremental,
                self.end,
                self.heap.post_gc_live_bytes(),
                self.heap.capacity(),
            );
        }
        self.phase = Phase::Done;
    }

    /// After a sweep: allocate in the free runs, from the lowest.
    fn finish_sweep(&mut self) {
        log::trace!("End mark-compact collection (sweep)");
        let (runs, usable, live) = self.swept.take().unwrap();
        let capacity = self.heap.capacity();
        let live = u32::try_from(live).unwrap();
        let top = runs[runs.len() - 1].start;
        let skipped_retry = self.estimate_retry;
        if let Some(n) = self.heap.nursery.as_deref_mut() {
            // The nursery stays stopped: the old space is everything.
            n.old_end = top.max(ALIGN);
            n.start = top;
            n.major_live = live_for_growth(live, self.marking_allocated);
            n.minors_since_major = 0;
            n.promoted_extern_refs = 0;
            n.full_requested = false;
            n.collected_since_major = 0;
            n.promoted_since_major = 0;
            n.scanned_since_major = 0;
            n.note_full(skipped_retry);
            debug_assert!(n.pretenure);
            n.crossing_valid = false;
            n.prefix = Prefix::default();
            n.cards.clear_range(0, capacity);
        }
        if cfg!(gc_zeal) {
            for run in &runs {
                self.heap.heap_slice_mut()[run.start as usize..run.end as usize].fill(POISON);
            }
        }
        let first = runs[0];
        let free_after = usable - u64::from(first.end - first.start);
        self.heap.set_bump_ptr(first.start);
        self.heap.holes = Some(Box::new(Holes {
            runs,
            current: 0,
            free_after,
            free_at_sweep: usable,
            live,
        }));
        self.heap.cap_space_end();
        self.heap.stats.sweeps += 1;
    }

    fn finish_compaction(&mut self) {
        log::trace!("End mark-compact collection");
        self.heap.holes = None;
        let old_end = self.end;
        // The first object's address if nothing is live, also in a heap that
        // has no memory yet.
        let new_end = self.new_end.min(old_end);
        let capacity = self.heap.capacity();
        let skipped_retry = self.estimate_retry;
        let sentinels = self.heap.extern_ref_head.is_some();
        if let Some(n) = self.heap.nursery.as_deref_mut() {
            // Everything live is now old, below `new_end`.
            n.old_end = new_end.max(ALIGN);
            if self.tail {
                n.prefix.collections += 1;
            } else {
                n.major_live = live_for_growth(new_end, self.marking_allocated);
                let keep = n.tail_collections && self.rebuild_crossing && new_end >= Prefix::MIN_BYTES;
                n.prefix.reset(if keep { new_end } else { 0 }, sentinels);
            }
            n.minors_since_major = 0;
            n.promoted_extern_refs = 0;
            n.full_requested = false;
            n.collected_since_major = 0;
            n.promoted_since_major = 0;
            n.scanned_since_major = 0;
            n.note_full(skipped_retry);
            n.crossing_valid = self.rebuild_crossing;
            n.cards.clear_range(0, capacity);
            n.start = self.end;
        }
        if self.heap.nursery.is_some() {
            // The nursery is empty: `place_nursery` puts it at the top.
            self.heap.set_bump_ptr(self.end);
            self.heap.place_nursery(capacity);
        } else {
            self.heap.vmctx_data.set_active_space_end(capacity);
            self.heap.set_bump_ptr(new_end.max(ALIGN));
        }
        if cfg!(gc_zeal) && new_end < old_end {
            self.heap.heap_slice_mut()[new_end as usize..old_end as usize].fill(POISON);
        }
    }
}

impl GarbageCollection for MarkCompactCollection<'_, '_> {
    fn collect_increment(&mut self) -> Result<GcProgress> {
        match self.phase {
            Phase::MarkRoots => self.mark_roots(),
            Phase::Mark => self.mark_increment(),
            Phase::Forward => {
                let clock = Clock::start();
                let result = self.forward();
                self.heap.stats.forward_nanoseconds += clock.nanoseconds();
                result
            }
            Phase::Slide => {
                let clock = Clock::start();
                let result = self.slide_increment();
                self.heap.stats.slide_nanoseconds += clock.nanoseconds();
                result
            }
            Phase::Done => Ok(GcProgress::Complete),
        }
    }
}

impl Drop for MarkCompactCollection<'_, '_> {
    fn drop(&mut self) {
        // A collection is atomic with respect to the mutator; finish one whose
        // future was dropped between increments (see the copying collector).
        match self.phase {
            Phase::Mark | Phase::Forward | Phase::Slide => {
                if let Err(e) = self.collect() {
                    log::error!("error finishing an interrupted mark-compact collection: {e:?}");
                }
            }
            Phase::MarkRoots | Phase::Done => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // WasmtimeBug panics with debug assertions and returns an error otherwise.
    fn assert_gc_bug<T>(f: impl FnOnce() -> Result<T>) {
        if cfg!(debug_assertions) {
            assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_err());
        } else {
            assert!(f().is_err());
        }
    }

    #[test]
    fn granule_ranges() {
        for first in [0usize, 1, 5, 63, 64, 100, 127, 128] {
            for count in [1usize, 2, 3, 63, 64, 65, 127, 128, 129, 200] {
                let mut live = vec![0u64; 8];
                set_granules(&mut live, first, count);
                for g in 0..live.len() * 64 {
                    let set = live[g / 64] >> (g % 64) & 1 != 0;
                    assert_eq!(set, g >= first && g < first + count, "{first} {count} {g}");
                }
            }
        }
    }

    #[test]
    fn marked_granules_counts_ranges() {
        let mut live = vec![0u64; 4];
        set_granules(&mut live, 3, 5);
        set_granules(&mut live, 60, 80);
        set_granules(&mut live, 250, 6);
        for from in [0usize, 3, 7, 61, 64, 128, 139, 140, 255] {
            for to in [0usize, 4, 8, 64, 65, 128, 140, 200, 256, 300] {
                let expected = (from..to.min(256)).filter(|&g| live[g / 64] >> (g % 64) & 1 != 0).count();
                assert_eq!(marked_granules(&live, from, to), expected as u64, "{from} {to}");
            }
        }
    }

    #[test]
    fn recent_survival_walks_runs_backwards() {
        let g = |granules: u32| granules << GRANULE_SHIFT;
        let mut live = vec![0u64; 4];
        // Run 0 (granules 10..50) filled to its end; run 1 (100..200) is
        // current with the bump pointer at 150. Marked: 10 granules in run
        // 0's 40..50, all 50 allocated granules of run 1.
        set_granules(&mut live, 40, 10);
        set_granules(&mut live, 100, 50);
        let holes = Holes {
            runs: vec![
                Run { start: g(10), next: g(50), end: g(50) },
                Run { start: g(100), next: g(100), end: g(200) },
                Run { start: g(220), next: g(230), end: g(256) },
            ],
            current: 1,
            free_after: 0,
            free_at_sweep: 0,
            live: 0,
        };
        let window = |granules: u32| u64::from(g(granules));
        assert_eq!(holes.recent_survival(g(150), &live, window(30)), (window(30), window(30)));
        assert_eq!(holes.recent_survival(g(150), &live, window(60)), (window(60), window(60)));
        assert_eq!(holes.recent_survival(g(150), &live, window(80)), (window(80), window(60)));
        assert_eq!(holes.recent_survival(g(150), &live, window(1000)), (window(90), window(60)));
    }

    #[test]
    fn struct_slots_on_card_boundaries() {
        #[derive(Default)]
        struct Slots(Vec<u32>);
        impl SlotVisitor for Slots {
            fn visit(&mut self, field: u32) -> Result<()> {
                self.0.push(field);
                Ok(())
            }
        }

        // Slots at, before, and after the boundary between two cards.
        let at = CARD_SIZE - 24;
        let size = 104;
        let base = at + HEADER_SIZE;
        let bitmap = 0b1111 | (1 << 22);
        let mut slots = Slots::default();
        struct_slots_between(at, size, bitmap, 0, CARD_SIZE, &mut slots).unwrap();
        assert_eq!(slots.0, [base, base + 4, base + 8]);
        slots.0.clear();
        struct_slots_between(at, size, bitmap, CARD_SIZE, 2 * CARD_SIZE, &mut slots).unwrap();
        assert_eq!(slots.0, [CARD_SIZE, base + 22 * 4]);

        // A corrupt slot outside the card still has to be rejected.
        slots.0.clear();
        assert_gc_bug(|| struct_slots_between(at, 24, bitmap, 0, CARD_SIZE, &mut slots));
        assert!(slots.0.is_empty());
    }

    #[test]
    fn crossing_map_finds_the_object_over_each_card() {
        let mut crossing = vec![0u16; 40_000];
        let mut objects = Vec::new();
        let mut at = ALIGN;
        // Small objects, then ones spanning more cards than an entry reaches.
        for size in [24u32, 512, 1000, 8, 6 << 20, 48, 520, 3 << 20, 16] {
            objects.push((at, size));
            note_old_object(&mut crossing, at, size).unwrap();
            at += size;
        }
        for card in 1..(at >> CARD_SHIFT) as usize {
            let first = (card as u32) << CARD_SHIFT;
            let (start, _) = *objects
                .iter()
                .find(|(start, size)| *start <= first && first < start + size)
                .unwrap();
            assert_eq!(crossing_start(&crossing, card).unwrap(), start, "card {card}");
        }
    }

    // Exercise the allocator's metadata without attaching object storage.
    // Just under four cards are free in old space, followed by a four-card
    // nursery. The first object extends one granule into card 8.
    fn split_heap() -> MarkCompactHeap {
        let mut heap = MarkCompactHeap::new(true, CardTablePlace::Anywhere).unwrap();
        heap.place_nursery(16 * CARD_SIZE);
        assert_eq!(heap.allocate_large(8 * CARD_SIZE).unwrap(), Some(ALIGN));
        let n = heap.nursery.as_deref_mut().unwrap();
        assert_eq!(n.start, 12 * CARD_SIZE);
        n.cards.clear_range(0, n.old_end);
        heap
    }

    #[test]
    fn large_object_spans_empty_nursery_boundary() {
        let mut heap = split_heap();
        let at = 8 * CARD_SIZE + ALIGN;
        let size = 4 * CARD_SIZE + ALIGN;
        assert_eq!(heap.allocate_large(size).unwrap(), Some(at));
        let n = heap.nursery.as_deref_mut().unwrap();
        assert_eq!(n.old_end, at + size);
        assert_eq!(n.start, 13 * CARD_SIZE);
        assert_eq!(crossing_start(&n.crossing, 8).unwrap(), ALIGN);
        for card in 9..=12 {
            assert_eq!(crossing_start(&n.crossing, card).unwrap(), at);
        }
        assert_eq!(n.cards.cards(7, 14), &[0, 1, 1, 1, 1, 1, 0]);
        assert_eq!(heap.nursery_used(), 0);
        assert_eq!(heap.allocate(3 * CARD_SIZE), Some(13 * CARD_SIZE));
    }

    #[test]
    fn large_object_preserves_live_nursery() {
        let mut heap = split_heap();
        // A normal nursery allocation still wins when it fits.
        assert_eq!(heap.allocate_large(4 * CARD_SIZE).unwrap(), Some(12 * CARD_SIZE));
        assert_eq!(heap.allocate_large(4 * CARD_SIZE + ALIGN).unwrap(), None);
        assert_eq!(heap.nursery_used(), 4 * CARD_SIZE);
        let n = heap.nursery.as_deref_mut().unwrap();
        assert_eq!(n.old_end, 8 * CARD_SIZE + ALIGN);
        assert_eq!(n.start, 12 * CARD_SIZE);
        assert_eq!(n.cards.cards(8, 16), &[0; 8]);
    }

    #[test]
    fn large_object_respects_heap_limit() {
        let mut heap = split_heap();
        let at = 8 * CARD_SIZE + ALIGN;
        let remaining = heap.space_end() - at;
        for size in [remaining + ALIGN, u32::MAX & !(ALIGN - 1)] {
            assert_eq!(heap.allocate_large(size).unwrap(), None);
            assert_eq!(heap.bump_ptr(), 12 * CARD_SIZE);
            let n = heap.nursery.as_deref_mut().unwrap();
            assert_eq!(n.old_end, at);
            assert_eq!(n.start, 12 * CARD_SIZE);
            assert_eq!(n.cards.cards(8, 16), &[0; 8]);
        }
        // An exact fit leaves no nursery and no room for a bump allocation.
        assert_eq!(heap.allocate_large(remaining).unwrap(), Some(at));
        assert_eq!(heap.bump_ptr(), heap.space_end());
        assert_eq!(heap.nursery_used(), 0);
        assert_eq!(heap.allocate(ALIGN), None);
    }

    #[test]
    fn free_runs_between_marked_objects() {
        // Granules: object at 1..3, gap 3..600 (4776 bytes), object 600..700,
        // gap 700..710 (too small), object 710..712, then free to the top.
        let mut live = vec![0u64; 12];
        set_granules(&mut live, 1, 2);
        set_granules(&mut live, 600, 100);
        set_granules(&mut live, 710, 2);
        assert_eq!(next_marked(&live, 0), Some(1));
        assert_eq!(next_marked(&live, 3), Some(600));
        assert_eq!(next_marked(&live, 712), None);
        assert_eq!(next_unmarked(&live, 600), 700);
        assert_eq!(next_unmarked(&live, 3), 3);
        assert_eq!(next_unmarked(&live, 12 * 64), 12 * 64);
        let g = |granule: u32| granule << GRANULE_SHIFT;
        let capacity = g(1000);
        let mut runs = Vec::new();
        let (free, live_bytes) = free_runs(&live, capacity, 4096, &mut runs);
        assert_eq!(live_bytes, u64::from(g(104)));
        let runs: Vec<_> = runs.iter().map(|r| (r.start, r.next, r.end)).collect();
        assert_eq!(runs, [(g(3), g(3), g(600)), (g(712), g(712), capacity)]);
        assert_eq!(free, u64::from(g(597) + capacity - g(712)));
        // An object up to the capacity leaves an empty top run.
        let mut live = vec![0u64; 2];
        set_granules(&mut live, 1, 127);
        let mut runs = Vec::new();
        let (free, _) = free_runs(&live, g(128), 16, &mut runs);
        assert_eq!(free, 0);
        assert_eq!((runs[0].start, runs[0].end), (g(128), g(128)));
    }

    #[test]
    fn move_down_overlapping() {
        for size in (8..=96).step_by(8) {
            for distance in (0..=40).step_by(8) {
                let mut bytes: Vec<u8> = (0..200u8).collect();
                let expected: Vec<u8> = bytes[48..48 + size].to_vec();
                let base = bytes.as_mut_ptr();
                unsafe { move_down(base.add(48), base.add(48 - distance), size) };
                assert_eq!(&bytes[48 - distance..48 - distance + size], &expected[..]);
            }
        }
    }

    #[test]
    fn forwarding_counts_live_granules() {
        // Objects of 3 granules at granule 1, 2 granules at 10, 70 granules
        // at 60 (spanning two words), 1 granule at 140.
        let mut live = vec![0u64; 3];
        set_granules(&mut live, 1, 3);
        set_granules(&mut live, 10, 2);
        set_granules(&mut live, 60, 70);
        set_granules(&mut live, 140, 2);
        let mut block_base = Vec::new();
        let mut next = ALIGN;
        for &bits in &live {
            block_base.push(next);
            next += bits.count_ones() << GRANULE_SHIFT;
        }
        let end = 3 * 64 * ALIGN;
        let forwarding = Forwarding::new(&live, &block_base, end, dense_end(&live, end));
        assert_eq!(forwarding.dense_end, 4 * ALIGN);
        let address = |granule: u32| granule << GRANULE_SHIFT;
        assert_eq!(forwarding.forward(address(1)).unwrap(), ALIGN);
        assert_eq!(forwarding.forward(address(10)).unwrap(), ALIGN + 3 * ALIGN);
        assert_eq!(forwarding.forward(address(60)).unwrap(), ALIGN + 5 * ALIGN);
        assert_eq!(forwarding.forward(address(140)).unwrap(), ALIGN + 75 * ALIGN);
        assert_eq!(next, ALIGN + 77 * ALIGN);
        assert_gc_bug(|| forwarding.forward(address(5)));
    }
}

/// Offscript: ask for transparent huge pages on the GC heap's accessible
/// range, only when `OFFSCRIPT_GC_HUGEPAGES=1` opts in. When the kernel has
/// free 2 MiB blocks, the heap's first touches take one fault per 2 MiB
/// instead of one per 4 KiB page (about 2 µs of kernel time each). When it
/// has none, the kernel's `defrag=madvise` setting (the usual one) makes
/// each fault in an advised range stall in direct compaction, usually to
/// fall back to 4 KiB pages anyway: that cost far more than it saved, so the
/// advice is off by default, and `huge_heap.rs` asks once the heap has
/// settled. Only the 2 MiB-aligned part of the range can be backed by huge
/// pages; growth calls this again for the new range.
fn offscript_advise_hugepages(base: *mut u8, len: usize) {
    #[cfg(all(target_os = "linux", feature = "std"))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var("OFFSCRIPT_GC_HUGEPAGES").as_deref() == Ok("1")) {
            return;
        }
        if len == 0 {
            return;
        }
        // SAFETY: advice only; the range is the heap's own mapping.
        unsafe {
            libc::madvise(base.cast(), len, libc::MADV_HUGEPAGE);
        }
    }
    #[cfg(not(all(target_os = "linux", feature = "std")))]
    let _ = (base, len);
}
