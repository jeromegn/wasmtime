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

use super::HostAlignedByteCount;
use super::sys::mmap::Mmap;
use core::ops::Range;
use std::sync::{Mutex, OnceLock};

/// Address space only: inaccessible, and without memory or swap behind it.
const WINDOW: usize = 256 << 20;

/// Linux first looks for this much extra room when it maps a file at least
/// this large, and drops the hint if that does not fit.
const HUGE_PAGE: usize = 2 << 20;

/// The part of the reservation that no module was offered yet. Dropping it
/// leaves the modules alone: they own their mappings.
#[derive(Default)]
pub(crate) struct NearCode(OnceLock<Option<Mutex<Mmap>>>);

impl NearCode {
    /// Reserves the window, once, if the kernel puts it in reach of `text`.
    /// Returns whether there is one.
    pub(crate) fn reserve(&self, text: Range<usize>) -> bool {
        self.0
            .get_or_init(|| {
                let size = HostAlignedByteCount::new_rounded_up(WINDOW).ok()?;
                let window = Mmap::reserve(size).ok()?;
                let start = window.as_send_sync_ptr().as_ptr().addr();
                in_reach(&text, start..start + window.len()).then(|| Mutex::new(window))
            })
            .is_some()
    }

    /// Frees room for a file mapping of `len` bytes and returns its address
    /// for use as a hint, or 0, which is no hint.
    pub(crate) fn take(&self, len: usize) -> usize {
        self.try_take(len).unwrap_or(0)
    }

    fn try_take(&self, len: usize) -> Option<usize> {
        let window = self.0.get()?.as_ref()?;
        let mut room = HostAlignedByteCount::new_rounded_up(len).ok()?;
        if room.byte_count() >= HUGE_PAGE {
            let padded = room.byte_count().checked_add(HUGE_PAGE)?;
            room = HostAlignedByteCount::new_rounded_up(padded).ok()?;
        }
        // SAFETY: the window is never accessible, and no pointer into it
        // exists except as a hint for a piece it no longer owns.
        unsafe { window.lock().ok()?.release_front(room) }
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
