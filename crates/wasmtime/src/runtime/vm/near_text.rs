//! Offscript: packs the code of modules that are loaded while others run, so
//! that it can move to huge pages together.
//!
//! An image has about three times as much metadata as code, and an application
//! has a hundred images. Mapped as they are, their hot functions spread over
//! more 4 KiB pages than the instruction TLB holds, and no huge page would
//! contain much code. This maps the code of each image once more, from the
//! same file, into one range of addresses near the runtime. The code in the
//! image itself is then never touched.
//!
//! Once loading has settled, `use_huge_pages` copies pieces of that range to
//! huge pages (see `huge_code.rs`). That works while the code runs.

use super::HostAlignedByteCount;
use super::huge_code::{self, HUGE_PAGE};
use super::near_code::{FreeList, NearCode};
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::ops::Range;
use rustix::mm::{MapFlags, MprotectFlags, ProtFlags};
use std::fs::File;
use std::sync::Mutex;

/// Address space for code. An image that does not fit runs where it is.
const AREA: usize = 64 << 20;

/// A piece with less code than this stays on small pages.
const WORTHWHILE: usize = HUGE_PAGE / 4;

/// The part of a [`NearCode`] window for code alone.
pub(crate) struct NearText {
    /// Whole huge pages. Every address in it stays mapped, at least
    /// inaccessibly, so that `MAP_FIXED` never replaces a foreign mapping.
    area: Range<usize>,
    state: Mutex<State>,
}

struct State {
    free: FreeList,
    pieces: Vec<Piece>,
}

/// A huge page's worth of the area.
#[derive(Clone, Copy, Default)]
struct Piece {
    /// How many mappings in it have not been published yet.
    open: u32,
    /// It is on a huge page, and nothing in it has changed since.
    huge: bool,
}

impl State {
    fn pieces(&mut self, area: &Range<usize>, range: &Range<usize>) -> &mut [Piece] {
        let first = (range.start - area.start) / HUGE_PAGE;
        let end = (range.end - area.start).div_ceil(HUGE_PAGE);
        &mut self.pieces[first..end]
    }
}

impl NearText {
    /// Takes over whole huge pages at the end of `window`.
    ///
    /// # Safety
    ///
    /// `window` is an inaccessible anonymous mapping larger than `AREA` and a
    /// huge page. The caller gives up everything from `start()` on.
    pub(super) unsafe fn new(window: Range<usize>) -> Self {
        let start = (window.end - AREA) & !(HUGE_PAGE - 1);
        let area = start..start + AREA;
        assert!(start >= window.start);
        if area.end < window.end {
            // SAFETY: the caller gave this up.
            let _ = unsafe { rustix::mm::munmap(pointer(area.end), window.end - area.end) };
        }
        NearText {
            state: Mutex::new(State {
                free: FreeList::new(area.clone()),
                pieces: vec![Piece::default(); AREA / HUGE_PAGE],
            }),
            area,
        }
    }

    pub(super) fn start(&self) -> usize {
        self.area.start
    }

    /// Maps `len` bytes at the page-aligned `offset` of `file`, writable until
    /// the lease is published. `None` if there is no room.
    pub(crate) fn map(
        near: &Arc<NearCode>,
        file: &File,
        offset: usize,
        len: usize,
    ) -> Option<TextLease> {
        let this = near.text()?;
        let size = HostAlignedByteCount::new_rounded_up(len).ok()?.byte_count();
        if size == 0 {
            return None;
        }
        let mut state = this.state.lock().ok()?;
        let range = state.free.take(size)?;
        for piece in state.pieces(&this.area, &range) {
            piece.open += 1;
            piece.huge = false;
        }
        drop(state);
        // From here on dropping the lease returns the range.
        let lease = TextLease {
            near: near.clone(),
            range,
            open: true,
        };
        // SAFETY: the range belongs to the lease alone, which nobody has seen.
        // The file's owner promises that its contents never change.
        unsafe {
            rustix::mm::mmap(
                pointer(lease.range.start),
                len,
                ProtFlags::READ | ProtFlags::WRITE,
                MapFlags::PRIVATE | MapFlags::FIXED,
                file,
                offset as u64,
            )
            .ok()?;
        }
        Some(lease)
    }

    /// Moves the code to huge pages, at most `limit` bytes of them. Returns how
    /// many bytes are on huge pages now.
    ///
    /// Code that was loaded last goes first: a hot unit is compiled again.
    pub(crate) fn use_huge_pages(&self, limit: usize) -> usize {
        if !huge_code::can_move() {
            return 0;
        }
        let mut huge = 0;
        for index in (0..self.area.len() / HUGE_PAGE).rev() {
            if huge + HUGE_PAGE > limit {
                break;
            }
            let start = self.area.start + index * HUGE_PAGE;
            // Loading a module waits for one piece at most.
            let Ok(mut state) = self.state.lock() else {
                break;
            };
            let piece = state.pieces[index];
            if !piece.huge {
                let used: Vec<_> = state.free.used(start..start + HUGE_PAGE).collect();
                let bytes: usize = used.iter().map(|used| used.len()).sum();
                if piece.open != 0 || bytes < WORTHWHILE {
                    continue;
                }
                // SAFETY: every page in use is published, so readable and
                // never written again, and is not unmapped while `state` is
                // locked. The whole piece stays mapped as long as `self`.
                if !unsafe { huge_code::move_piece(start, &used) } {
                    // Another attempt would only disturb the host more.
                    break;
                }
                state.pieces[index].huge = true;
            }
            huge += HUGE_PAGE;
        }
        huge
    }
}

impl Drop for NearText {
    fn drop(&mut self) {
        // SAFETY: leases keep the `NearCode` that owns `self`, so there are
        // none.
        let _ = unsafe { rustix::mm::munmap(pointer(self.area.start), self.area.len()) };
    }
}

/// Code in a [`NearText`]. Dropping it unmaps the code.
pub(crate) struct TextLease {
    near: Arc<NearCode>,
    range: Range<usize>,
    /// Not published yet.
    open: bool,
}

impl TextLease {
    pub(crate) fn as_ptr(&self) -> *mut u8 {
        pointer(self.range.start).cast()
    }

    /// Makes the first `text` bytes executable, and nothing writable.
    ///
    /// # Safety
    ///
    /// Nothing writes to the mapping any more.
    pub(crate) unsafe fn publish(&mut self, text: usize) -> crate::Result<()> {
        assert!(self.open);
        // x86-64 keeps instruction fetch coherent with earlier writes.
        // SAFETY: this only takes away access that the caller gives up.
        unsafe {
            rustix::mm::mprotect(
                pointer(self.range.start),
                self.range.len(),
                MprotectFlags::READ,
            )?;
            let access = MprotectFlags::READ | MprotectFlags::EXEC;
            rustix::mm::mprotect(pointer(self.range.start), text, access)?;
        }
        self.open = false;
        let near = self.near.text().expect("it made this lease");
        if let Ok(mut state) = near.state.lock() {
            for piece in state.pieces(&near.area, &self.range) {
                piece.open -= 1;
            }
        }
        Ok(())
    }
}

impl Drop for TextLease {
    fn drop(&mut self) {
        let near = self.near.text().expect("it made this lease");
        let Ok(mut state) = near.state.lock() else {
            return;
        };
        // SAFETY: only this lease refers to the range. `use_huge_pages` does
        // not read it now, because it locks `state`.
        let unmapped = unsafe {
            rustix::mm::mmap_anonymous(
                pointer(self.range.start),
                self.range.len(),
                ProtFlags::empty(),
                MapFlags::PRIVATE | MapFlags::NORESERVE | MapFlags::FIXED,
            )
        };
        for piece in state.pieces(&near.area, &self.range) {
            piece.open -= u32::from(self.open);
            piece.huge = false;
        }
        if unmapped.is_ok() {
            state.free.insert(self.range.clone());
        }
    }
}

fn pointer(address: usize) -> *mut core::ffi::c_void {
    core::ptr::with_exposed_provenance_mut(address)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::vm::sys::mmap::Mmap;
    use alloc::string::String;
    use std::io::Write;

    fn near() -> Option<Arc<NearCode>> {
        let anchor = Mmap::reserve(HostAlignedByteCount::host_page_size()).unwrap();
        let text = anchor.as_send_sync_ptr().as_ptr().addr();
        let near = Arc::new(NearCode::default());
        near.reserve(text..text + 1).then_some(near)
    }

    /// A file of `pages` pages, each filled with its number.
    fn file(pages: usize) -> File {
        let page = crate::runtime::vm::host_page_size();
        let mut file = tempfile::tempfile().unwrap();
        for i in 0..pages {
            file.write_all(&vec![i as u8; page]).unwrap();
        }
        file
    }

    fn access(address: usize) -> String {
        let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
        let line = maps.lines().find(|line| {
            let (from, to) = line.split_once(' ').unwrap().0.split_once('-').unwrap();
            let at = |s| usize::from_str_radix(s, 16).unwrap();
            (at(from)..at(to)).contains(&address)
        });
        line.unwrap().split(' ').nth(1).unwrap().into()
    }

    #[test]
    fn code_is_packed_and_its_room_is_used_again() {
        let page = crate::runtime::vm::host_page_size();
        let Some(near) = near() else { return };
        let file = file(8);
        let mut a = NearText::map(&near, &file, page, 2 * page + 1).unwrap();
        let b = NearText::map(&near, &file, 5 * page, page).unwrap();
        assert_eq!(b.as_ptr().addr(), a.as_ptr().addr() + 3 * page);
        assert!(NearText::map(&near, &file, 0, AREA).is_none());
        // SAFETY: nothing else uses these pages.
        unsafe {
            assert_eq!((*a.as_ptr(), *b.as_ptr()), (1, 5));
            a.as_ptr().write(77);
            a.publish(page).unwrap();
            assert_eq!((*a.as_ptr(), *a.as_ptr().add(page)), (77, 2));
        }
        let start = a.as_ptr().addr();
        assert_eq!(access(start), "r-xp");
        assert_eq!(access(start + page), "r--p");
        drop(a);
        assert_eq!(access(start), "---p");
        let again = NearText::map(&near, &file, 0, 3 * page).unwrap();
        assert_eq!(again.as_ptr().addr(), start);
        // SAFETY: as above. Writes never reach the file.
        assert_eq!(unsafe { *again.as_ptr().add(page) }, 1);
    }

    #[test]
    fn published_code_moves_and_its_neighbours_can_change() {
        let page = crate::runtime::vm::host_page_size();
        let Some(near) = near() else { return };
        let text = near.text().unwrap();
        let file = file(200);
        let mut leases: Vec<_> = (0..4)
            .map(|_| NearText::map(&near, &file, 0, 200 * page).unwrap())
            .collect();
        let check = |lease: &TextLease| {
            for i in 0..200 {
                // SAFETY: mapped and not written to.
                assert_eq!(unsafe { *lease.as_ptr().add(i * page + 9) }, i as u8);
            }
        };
        // Something in the first piece can still be written to.
        for lease in &mut leases[1..] {
            // SAFETY: nothing writes to it.
            unsafe { lease.publish(200 * page).unwrap() };
        }
        // The first piece has 512 pages, the second one the other 288.
        let moved = text.use_huge_pages(AREA);
        assert!(moved == HUGE_PAGE || moved == 0);
        // SAFETY: as above.
        unsafe { leases[0].publish(200 * page).unwrap() };
        let supported = moved != 0;
        let all = text.use_huge_pages(AREA);
        assert!(all <= 2 * HUGE_PAGE && all % HUGE_PAGE == 0);
        assert!(text.use_huge_pages(HUGE_PAGE) <= HUGE_PAGE);
        leases.iter().for_each(check);
        for lease in &leases {
            assert_eq!(access(lease.as_ptr().addr()), "r-xp");
        }
        // Room in the middle of a huge page is used again.
        let start = leases[1].as_ptr().addr();
        drop(leases.remove(1));
        assert_eq!(access(start), "---p");
        let mut other = NearText::map(&near, &file, page, 100 * page).unwrap();
        assert_eq!(other.as_ptr().addr(), start);
        // SAFETY: as above.
        unsafe {
            assert_eq!(*other.as_ptr(), 1);
            other.publish(page).unwrap();
        }
        if supported {
            text.use_huge_pages(AREA);
        }
        assert_eq!(unsafe { *other.as_ptr().add(page) }, 2);
        leases.iter().for_each(check);
        drop(leases);
        drop(other);
        // Nothing is worth a huge page any more.
        assert_eq!(text.use_huge_pages(AREA), 0);
    }
}
