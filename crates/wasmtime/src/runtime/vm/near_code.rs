//! Offscript: address space held near the shared runtime for modules that are
//! loaded later, so that direct calls between the two can use `rel32`.
//!
//! The gaps beside the runtime fill with thread arenas and garbage-collected
//! heaps long before the last module is loaded, so a hint alone comes too
//! late. This reserves a range early, wherever the kernel chooses, and later
//! gives back one piece at a time as an ordinary `mmap` hint. It never uses
//! `MAP_FIXED`: another thread may take a piece first, and then the kernel
//! places the module elsewhere. Nothing may rely on the resulting distance
//! without checking it.
//!
//! When a near-mapped module is dropped (after its `munmap`), its `NearLease`
//! re-reserves the freed page range as `PROT_NONE` (again without `MAP_FIXED`)
//! and returns it to the free list, coalescing adjacent ranges so long-running
//! servers with unit replacement/churn do not exhaust the 256 MiB window.

use super::HostAlignedByteCount;
use super::sys::mmap::Mmap;
use alloc::sync::{Arc, Weak};
use alloc::vec::Vec;
use core::ops::Range;
use std::sync::{Mutex, OnceLock};

/// Address space only: inaccessible, and without memory or swap behind it.
const WINDOW: usize = 256 << 20;

/// Linux first looks for this much extra room when it maps a file at least
/// this large, and drops the hint if that does not fit.
const HUGE_PAGE: usize = 2 << 20;

struct NearArena {
    window: Range<usize>,
    /// Disjoint, sorted, coalesced page-aligned `PROT_NONE` ranges currently
    /// owned by this arena.
    free: Vec<Range<usize>>,
}

impl NearArena {
    fn insert_coalesced(&mut self, range: Range<usize>) {
        if range.is_empty() {
            return;
        }
        debug_assert!(range.start >= self.window.start && range.end <= self.window.end);
        let pos = self.free.partition_point(|r| r.start < range.start);
        let merge_prev = pos > 0 && self.free[pos - 1].end == range.start;
        let merge_next = pos < self.free.len() && range.end == self.free[pos].start;
        match (merge_prev, merge_next) {
            (true, true) => {
                let next_end = self.free.remove(pos).end;
                self.free[pos - 1].end = next_end;
            }
            (true, false) => {
                self.free[pos - 1].end = range.end;
            }
            (false, true) => {
                self.free[pos].start = range.start;
            }
            (false, false) => {
                self.free.insert(pos, range);
            }
        }
    }

    fn take_range(&mut self, bytes: usize) -> Option<Range<usize>> {
        let index = self.free.iter().position(|r| r.end - r.start >= bytes)?;
        let start = self.free[index].start;
        let end = start + bytes;
        if end == self.free[index].end {
            self.free.remove(index);
        } else {
            self.free[index].start = end;
        }
        Some(start..end)
    }
}

impl Drop for NearArena {
    fn drop(&mut self) {
        for range in self.free.drain(..) {
            if !range.is_empty() {
                // SAFETY: every range in `self.free` is an owned `PROT_NONE`
                // mapping reserved by this arena.
                let _ = unsafe {
                    rustix::mm::munmap(
                        core::ptr::without_provenance_mut(range.start),
                        range.end - range.start,
                    )
                };
            }
        }
    }
}

/// A recyclable page range inside a `NearCode` window, owned by a mapped image.
///
/// Must be dropped **after** the `Mmap` that covers `range` has been unmapped,
/// so `give_back` can re-reserve the freed virtual address range.
#[derive(Debug)]
pub struct NearLease {
    arena: Weak<NearCode>,
    range: Range<usize>,
}

impl Drop for NearLease {
    fn drop(&mut self) {
        if !self.range.is_empty()
            && let Some(arena) = self.arena.upgrade()
        {
            arena.give_back(self.range.clone());
        }
    }
}

/// A tentative hint carved from `NearCode` before calling `mmap`.
///
/// If dropped without calling [`Self::commit`], the entire carved range is
/// best-effort returned to the arena's free list.
pub(crate) struct NearHint {
    arena: Arc<NearCode>,
    range: Range<usize>,
}

impl NearHint {
    /// Address to pass as the `mmap` hint.
    pub(crate) fn addr(&self) -> usize {
        self.range.start
    }

    /// Record where `mmap` actually placed a mapping of `mapped_bytes` bytes
    /// (rounded up to the host page size). Returns a [`NearLease`] if the
    /// mapping landed inside the arena, and immediately recycles any unused
    /// alignment slack or the entire hint if the kernel placed it elsewhere.
    pub(crate) fn commit(mut self, mapped_start: usize, mapped_len: usize) -> Option<NearLease> {
        let range = core::mem::replace(&mut self.range, 0..0);
        if range.is_empty() {
            return None;
        }
        let Ok(aligned) = HostAlignedByteCount::new_rounded_up(mapped_len) else {
            self.arena.give_back(range);
            return None;
        };
        let mapped_end = mapped_start.saturating_add(aligned.byte_count());
        if mapped_start >= range.start && mapped_end <= range.end {
            // Return any leading or trailing huge-page alignment slack immediately.
            if mapped_start > range.start {
                self.arena.give_back(range.start..mapped_start);
            }
            if mapped_end < range.end {
                self.arena.give_back(mapped_end..range.end);
            }
            return Some(NearLease {
                arena: Arc::downgrade(&self.arena),
                range: mapped_start..mapped_end,
            });
        }
        // Kernel placed the mapping elsewhere (e.g. another thread took part
        // of the hint). Best-effort reclaim the hint range.
        self.arena.give_back(range);
        if self.arena.contains(mapped_start..mapped_end) {
            Some(NearLease {
                arena: Arc::downgrade(&self.arena),
                range: mapped_start..mapped_end,
            })
        } else {
            None
        }
    }
}

impl Drop for NearHint {
    fn drop(&mut self) {
        if !self.range.is_empty() {
            self.arena.give_back(self.range.clone());
        }
    }
}

/// The part of the reservation that no module owns yet, plus a coalescing free
/// list of ranges returned when modules are dropped.
#[derive(Default)]
pub(crate) struct NearCode(OnceLock<Option<Mutex<NearArena>>>);

impl core::fmt::Debug for NearCode {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("NearCode").finish_non_exhaustive()
    }
}

impl NearCode {
    /// Reserves the window, once, if the kernel puts it in reach of `text`.
    /// Returns whether there is one.
    pub(crate) fn reserve(&self, text: Range<usize>) -> bool {
        self.0
            .get_or_init(|| {
                let size = HostAlignedByteCount::new_rounded_up(WINDOW).ok()?;
                let window = Mmap::reserve(size).ok()?;
                let start = window.as_send_sync_ptr().as_ptr().addr();
                let end = start + window.len();
                if in_reach(&text, start..end) {
                    // Transfer ownership of the `PROT_NONE` mapping to `NearArena`.
                    core::mem::forget(window);
                    Some(Mutex::new(NearArena {
                        window: start..end,
                        free: vec![start..end],
                    }))
                } else {
                    None
                }
            })
            .is_some()
    }

    fn contains(&self, range: Range<usize>) -> bool {
        let Some(Some(arena)) = self.0.get() else {
            return false;
        };
        let Ok(arena) = arena.lock() else {
            return false;
        };
        !range.is_empty() && range.start >= arena.window.start && range.end <= arena.window.end
    }

    /// Frees room for a file mapping of `len` bytes and returns a [`NearHint`]
    /// whose address can be passed to `mmap`, or `None` if no room fits.
    pub(crate) fn take_hint(self: &Arc<Self>, len: usize) -> Option<NearHint> {
        let range = self.try_take_range(len)?;
        Some(NearHint {
            arena: Arc::clone(self),
            range,
        })
    }

    /// Frees room for a file mapping of `len` bytes and returns its address
    /// for use as a hint, or 0, which is no hint.
    #[cfg(test)]
    pub(crate) fn take(&self, len: usize) -> usize {
        self.try_take_range(len).map_or(0, |r| r.start)
    }

    fn try_take_range(&self, len: usize) -> Option<Range<usize>> {
        if len == 0 {
            return None;
        }
        let arena = self.0.get()?.as_ref()?;
        let mut room = HostAlignedByteCount::new_rounded_up(len).ok()?;
        if room.byte_count() >= HUGE_PAGE {
            let padded = room.byte_count().checked_add(HUGE_PAGE)?;
            room = HostAlignedByteCount::new_rounded_up(padded).ok()?;
        }
        let range = arena.lock().ok()?.take_range(room.byte_count())?;
        // SAFETY: `range` was exclusively owned `PROT_NONE` memory inside our
        // window; unmapping it opens it for the caller's hinted `mmap`.
        let unmapped = unsafe {
            rustix::mm::munmap(
                core::ptr::without_provenance_mut(range.start),
                range.end - range.start,
            )
            .is_ok()
        };
        if !unmapped {
            if let Ok(mut guard) = arena.lock() {
                guard.insert_coalesced(range);
            }
            return None;
        }
        Some(range)
    }

    /// Best-effort re-reserve a freed page range as `PROT_NONE` (without
    /// `MAP_FIXED`) and insert it back into the coalescing free list.
    pub(crate) fn give_back(&self, range: Range<usize>) {
        if range.is_empty() {
            return;
        }
        let Some(Some(arena)) = self.0.get() else {
            return;
        };
        let Ok(size) = HostAlignedByteCount::new(range.end - range.start) else {
            return;
        };
        // Re-reserve without `MAP_FIXED`: if another thread claimed any page in
        // `range`, `Mmap::new_at` fails harmlessly and we drop the range.
        let Ok(reserved) = Mmap::new_at(range.start, size, false) else {
            return;
        };
        let Ok(mut guard) = arena.lock() else {
            return;
        };
        if range.start >= guard.window.start && range.end <= guard.window.end {
            core::mem::forget(reserved);
            guard.insert_coalesced(range);
        }
    }
}

/// Whether `rel32` spans the two ranges from any byte to any other.
fn in_reach(a: &Range<usize>, b: Range<usize>) -> bool {
    a.end.max(b.end) - a.start.min(b.start) <= i32::MAX as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reach_covers_both_ends() {
        let limit = i32::MAX as usize;
        assert!(in_reach(&(0..10), 20..limit));
        assert!(!in_reach(&(0..10), 20..limit + 1));
        assert!(in_reach(&(limit..limit + 5), 5..10));
        assert!(!in_reach(&(limit..limit + 6), 5..10));
    }

    #[test]
    fn a_window_out_of_reach_is_not_kept() {
        let near = NearCode::default();
        assert_eq!(near.take(1), 0);
        // No user mapping is within 2 GiB of the first page.
        assert!(!near.reserve(0..1));
        assert_eq!(near.take(1), 0);
    }

    #[test]
    fn pieces_are_disjoint_and_run_out() {
        let page = crate::runtime::vm::host_page_size();
        // A mapping made just before, as the runtime's is.
        let anchor = Mmap::reserve(HostAlignedByteCount::host_page_size()).unwrap();
        let text = anchor.as_send_sync_ptr().as_ptr().addr();
        let near = NearCode::default();
        if !near.reserve(text..text + page) {
            return; // The kernel's choice.
        }
        let first = near.take(page + 1);
        assert_eq!(near.take(HUGE_PAGE), first + 2 * page);
        assert_eq!(near.take(1), first + 2 * page + 2 * HUGE_PAGE);
        assert_eq!(near.take(WINDOW), 0);
        assert_eq!(near.take(0), 0);
        assert_eq!(near.take(usize::MAX), 0);
        // A request that did not fit took nothing.
        assert_eq!(near.take(1), first + 3 * page + 2 * HUGE_PAGE);
    }

    #[test]
    fn freed_pieces_recycle_and_coalesce_across_churn() {
        let page = crate::runtime::vm::host_page_size();
        let anchor = Mmap::reserve(HostAlignedByteCount::host_page_size()).unwrap();
        let text = anchor.as_send_sync_ptr().as_ptr().addr();
        let near = Arc::new(NearCode::default());
        if !near.reserve(text..text + page) {
            return; // The kernel's choice.
        }
        // Take three adjacent pieces and return them out of order to verify
        // coalescing into a single range larger than each piece.
        let a = near.take_hint(page * 4).unwrap();
        let a_addr = a.addr();
        let b = near.take_hint(page * 4).unwrap();
        let b_addr = b.addr();
        let c = near.take_hint(page * 4).unwrap();
        assert_eq!(b_addr, a_addr + page * 4);
        assert_eq!(c.addr(), b_addr + page * 4);
        // Drop A and C first (non-adjacent), then drop B to coalesce all three.
        drop(a);
        drop(c);
        drop(b);
        let merged = near.take_hint(page * 12).unwrap();
        assert_eq!(merged.addr(), a_addr);
        drop(merged);

        // Simulate unit churn well beyond the 256 MiB window (512 MiB total).
        let chunk = 1 << 20; // 1 MiB
        let mut reused = 0usize;
        for _ in 0..512 {
            let hint = near.take_hint(chunk).expect("near window should recycle");
            let addr = hint.addr();
            // Simulate committing a mapping and dropping it immediately.
            let lease = hint.commit(addr, chunk);
            if lease.is_some() {
                reused += 1;
            }
            drop(lease);
        }
        assert_eq!(reused, 512);
    }

    #[test]
    fn a_taken_hint_moves_the_file_instead() {
        let page = HostAlignedByteCount::host_page_size();
        let taken = Mmap::new(page).unwrap();
        let hint = taken.as_send_sync_ptr().as_ptr();
        // SAFETY: a fresh, writable page that only this test uses.
        unsafe { hint.write(7) };
        let file = std::fs::File::open(std::env::current_exe().unwrap()).unwrap();
        let mapped = Mmap::from_file_prefix(&file, Some(page.byte_count()), hint.addr()).unwrap();
        assert_ne!(mapped.as_send_sync_ptr().as_ptr(), hint);
        // SAFETY: as above.
        assert_eq!(unsafe { hint.read() }, 7);
    }
}
