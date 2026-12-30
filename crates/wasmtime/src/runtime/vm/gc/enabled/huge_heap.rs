//! Offscript: puts a generational heap that has settled on huge pages.
//!
//! A server's live set and nursery span tens of MiB, and each request touches
//! objects all over them: far more 4 KiB pages than the data TLB covers. Asking
//! for huge pages when the heap is made would let the first touches fault them
//! in, but on a host without free 2 MiB blocks each of those faults first tries
//! to make one, while the program is starting (`offscript_advise_hugepages`).
//!
//! This waits until many minor collections ran without the heap growing. Then a
//! thread asks for one huge page after another with `MADV_COLLAPSE`: the kernel
//! copies the 4 KiB pages of a piece into one and maps that in their place. A
//! call takes a millisecond or more, as it waits for every processor, but the
//! program only waits if it touches the piece while it is copied. Only pieces
//! that the heap has filled anyway are asked for, so it hardly takes more
//! memory. A program that exits soon never gets here.

use crate::prelude::*;
use crate::runtime::vm::huge_code::{HUGE_PAGE, collapse};
use alloc::sync::Arc;
use core::ops::Range;
use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

/// How many minor collections without growth make a heap settled. With the
/// usual nursery of 4 MiB, the program has allocated half a GiB in it by then,
/// and a server under load gets there in one to three seconds.
const SETTLED_MINORS: u32 = 128;

/// Smaller heaps have too few pages to gain anything.
const MIN_CAPACITY: u32 = 8 << 20;

/// A piece that takes longer than this made the kernel look for memory.
const SLOW: Duration = Duration::from_millis(20);

/// What has been asked for in the heap at its present place and capacity.
#[derive(Default)]
pub(super) struct HugeHeap {
    /// The heap's first address and capacity.
    place: Range<usize>,
    /// Minor collections there since `place` changed or the last job started.
    minors: u32,
    /// How often the kernel refused, or took too long. Kept when the heap
    /// grows, as it says something about the host.
    refusals: u32,
    /// The furthest the old space has reached.
    filled: u32,
    /// The pieces of the old space that were asked for, from the first one on.
    old: usize,
    /// The nursery was asked for.
    young: bool,
    /// The last job, until its outcome is known.
    job: Option<Arc<Mutex<Job>>>,
    /// How many pieces became huge pages, for diagnostics.
    pieces: u64,
}

/// A thread's work. Whoever holds the lock may assume that the heap stays
/// mapped as long as `wanted` is set.
struct Job {
    wanted: bool,
    pieces: u32,
    /// Whether the kernel gave all it was asked for, once the thread is done.
    outcome: Option<bool>,
}

impl HugeHeap {
    /// Call before the heap's memory is unmapped or moved, or its pages are
    /// given back to the kernel. Waits for the piece in progress.
    pub(super) fn cancel(&mut self) {
        self.place = 0..0;
        if let Some(job) = self.job.take() {
            job.lock().unwrap_or_else(PoisonError::into_inner).wanted = false;
        }
    }

    pub(super) fn pieces(&self) -> u64 {
        self.pieces
    }

    /// Call after each minor collection of the heap at `base`, whose nursery is
    /// `young .. capacity` and old space ends at `old_end`.
    pub(super) fn after_minor(&mut self, base: usize, old_end: u32, young: u32, capacity: u32) {
        if capacity < MIN_CAPACITY {
            return;
        }
        let place = base..base + capacity as usize;
        if self.place != place {
            // A job for the smaller heap may go on.
            self.place = place;
            self.minors = 0;
            self.filled = 0;
            self.old = 0;
            self.young = false;
        }
        self.filled = self.filled.max(old_end);
        self.minors = self.minors.saturating_add(1);
        // Each refusal doubles the wait, up to some two hours of a busy server.
        if self.minors < SETTLED_MINORS << self.refusals.min(12) || !enabled() || self.busy() {
            return;
        }
        self.minors = 0;
        let [nursery, old] = self.next_pieces(young);
        if nursery.len() + old.len() == 0 {
            return;
        }
        let job = Arc::new(Mutex::new(Job {
            wanted: true,
            pieces: 0,
            outcome: None,
        }));
        let shared = job.clone();
        let started = std::thread::Builder::new()
            .name("gc-huge-pages".into())
            .stack_size(128 << 10)
            .spawn(move || ask(&shared, nursery.chain(old)));
        match started {
            Ok(_) => self.job = Some(job),
            Err(_) => self.refusals += 1,
        }
    }

    /// Whether a job is still running. Takes note of one that is not.
    fn busy(&mut self) -> bool {
        let Some(job) = &self.job else {
            return false;
        };
        let Ok(job) = job.try_lock() else {
            return true;
        };
        let Some(gave_all) = job.outcome else {
            return true;
        };
        self.pieces += u64::from(job.pieces);
        self.refusals += u32::from(!gave_all);
        drop(job);
        self.job = None;
        false
    }

    /// The addresses of the pieces to ask for now: all of the nursery, which is
    /// written from end to end between two collections, and the old space as
    /// far as it has ever been filled.
    fn next_pieces(&mut self, young: u32) -> [core::iter::StepBy<Range<usize>>; 2] {
        let Range { start: base, end } = self.place;
        let first = base.next_multiple_of(HUGE_PAGE);
        let end = end / HUGE_PAGE * HUGE_PAGE;
        // The piece the nursery starts in also holds the end of the old space.
        let nursery = ((base + young as usize) / HUGE_PAGE * HUGE_PAGE).max(first);
        let from = first + self.old * HUGE_PAGE;
        let to = (base + self.filled as usize) / HUGE_PAGE * HUGE_PAGE;
        let old = from..to.min(nursery).max(from);
        self.old += old.len() / HUGE_PAGE;
        let nursery = if self.young { end..end } else { nursery..end };
        self.young = true;
        [nursery, old].map(|range| range.step_by(HUGE_PAGE))
    }
}

impl Drop for HugeHeap {
    fn drop(&mut self) {
        self.cancel();
    }
}

/// What the thread does.
fn ask(job: &Mutex<Job>, pieces: impl Iterator<Item = usize>) {
    let mut gave_all = true;
    for piece in pieces {
        let mut job = job.lock().unwrap_or_else(PoisonError::into_inner);
        if !job.wanted {
            return;
        }
        let started = Instant::now();
        let huge = collapse(core::ptr::without_provenance_mut(piece));
        job.pieces += u32::from(huge);
        if !huge || started.elapsed() > SLOW {
            // Another attempt now would only disturb the host more.
            gave_all = false;
            break;
        }
    }
    job.lock().unwrap_or_else(PoisonError::into_inner).outcome = Some(gave_all);
}

/// `OFFSCRIPT_GC_HUGEPAGES=0` turns this off.
fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("OFFSCRIPT_GC_HUGEPAGES").as_deref() != Ok("0"))
}

#[cfg(test)]
mod tests {
    use super::*;

    const KIB: usize = 1 << 10;
    const MIB: usize = 1 << 20;

    fn heap(place: Range<usize>) -> HugeHeap {
        let mut heap = HugeHeap::default();
        heap.place = place;
        heap
    }

    /// The next pieces, relative to the heap's base.
    fn pieces(heap: &mut HugeHeap, filled: usize, young: usize) -> Vec<usize> {
        heap.filled = heap.filled.max(filled as u32);
        let base = heap.place.start;
        let [nursery, old] = heap.next_pieces(young as u32);
        nursery
            .chain(old)
            .map(|piece| {
                assert_eq!(piece % HUGE_PAGE, 0);
                piece - base
            })
            .collect()
    }

    #[test]
    fn asks_for_the_nursery_and_the_filled_old_space() {
        // As for Next.js: the capacity and the nursery are not aligned.
        let base = 64 * MIB;
        let mut heap = heap(base..base + 45 * MIB + 128 * KIB);
        let young = 41 * MIB + 128 * KIB;
        assert_eq!(
            pieces(&mut heap, 5 * MIB, young),
            [40 * MIB, 42 * MIB, 0, 2 * MIB]
        );
        // The old space fills up, and a full collection empties it again.
        assert_eq!(pieces(&mut heap, 8 * MIB, young), [4 * MIB, 6 * MIB]);
        assert!(pieces(&mut heap, 3 * MIB, young).is_empty());
        let rest = pieces(&mut heap, young, young);
        assert_eq!(rest, (4..20).map(|i| 2 * i * MIB).collect::<Vec<_>>());
        assert!(pieces(&mut heap, young, young).is_empty());
    }

    #[test]
    fn stays_inside_a_heap_that_is_not_aligned() {
        let base = 64 * MIB + 64 * KIB;
        let at = |numbers: &[usize]| -> Vec<usize> {
            numbers.iter().map(|i| 2 * i * MIB - 64 * KIB).collect()
        };
        let found = pieces(&mut heap(base..base + 8 * MIB), 6 * MIB, 6 * MIB);
        assert_eq!(found, at(&[3, 1, 2]));
        // A nursery over the whole heap starts before the first piece.
        let found = pieces(&mut heap(base..base + 8 * MIB), 0, 0);
        assert_eq!(found, at(&[1, 2, 3]));
    }

    #[test]
    fn a_settled_heap_keeps_its_contents() {
        let capacity = 16 * MIB;
        let room = crate::runtime::vm::Mmap::with_at_least(capacity).unwrap();
        let base = room.as_ptr().expose_provenance();
        let word = |i: usize| (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        // SAFETY: inside `room`, which is writable and only used here.
        let words = unsafe {
            core::slice::from_raw_parts_mut(room.as_ptr().cast_mut().cast::<u64>(), capacity / 8)
        };
        for (i, at) in words.iter_mut().enumerate() {
            *at = word(i);
        }
        let mut heap = HugeHeap::default();
        for _ in 1..SETTLED_MINORS {
            heap.after_minor(base, 12 << 20, 12 << 20, 16 << 20);
        }
        assert!(heap.job.is_none() && !heap.young);
        heap.after_minor(base, 12 << 20, 12 << 20, 16 << 20);
        assert!(heap.job.is_some() && heap.young && heap.old >= 5);
        // Write to the pages while they are exchanged. Whether the kernel has
        // huge pages to give is not known here.
        while heap.busy() {
            for (i, at) in words.iter_mut().enumerate().step_by(97) {
                *at = !word(i);
                *at = word(i);
            }
        }
        assert!(heap.refusals == 1 || heap.pieces >= 7);
        assert!(words.iter().enumerate().all(|(i, at)| *at == word(i)));
        // The heap grew.
        heap.after_minor(base, 8 << 20, 8 << 20, 12 << 20);
        assert_eq!((heap.minors, heap.young, heap.old), (1, false, 0));
    }

    #[test]
    fn nothing_is_asked_for_after_cancelling() {
        let mut heap = heap(64 * MIB..128 * MIB);
        let job = Arc::new(Mutex::new(Job {
            wanted: true,
            pieces: 0,
            outcome: None,
        }));
        heap.job = Some(job.clone());
        assert!(heap.busy());
        heap.cancel();
        // This address is not mapped, so asking would be refused.
        ask(&job, core::iter::once(HUGE_PAGE));
        assert!(job.lock().unwrap().outcome.is_none());
        assert!(!heap.busy());
    }
}
