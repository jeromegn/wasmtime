//! Offscript: puts hot code that is already running on huge pages.
//!
//! A large runtime artifact is mapped from its file in 4 KiB pages, so its hot
//! functions need far more instruction TLB entries than processors have. Linux
//! only backs private file mappings with huge pages if they were read into the
//! page cache that way, which cannot be arranged here. This copies aligned
//! 2 MiB pieces into anonymous huge pages instead and moves them over the
//! original pages.
//!
//! The copy is made elsewhere first. A piece is only moved once it really is
//! one huge page, so on a host without free huge pages nothing changes. At no
//! time is any page both writable and executable.

use core::ops::Range;
use rustix::mm::{Advice, MapFlags, MprotectFlags, MremapFlags, ProtFlags};

/// The only huge page size used here, on x86-64.
pub(crate) const HUGE_PAGE: usize = 2 << 20;

/// `MADV_COLLAPSE`, since Linux 6.1, which `rustix` does not name.
const COLLAPSE: libc::c_int = 25;

/// How often to ask for one huge page. The kernel may have to move other pages
/// together, and says `EAGAIN` or `ENOMEM` while some of them are in use.
const ATTEMPTS: u32 = 8;

/// The largest range of whole huge pages inside `image` that starts at or
/// before `text` and holds at most `limit` bytes.
fn pieces(image: &Range<usize>, text: &Range<usize>, limit: usize) -> Range<usize> {
    // The piece that holds the start of the text may begin with the headers in
    // front of it, if those are part of the image. They become executable.
    let mut start = text.start & !(HUGE_PAGE - 1);
    if start < image.start {
        start += HUGE_PAGE;
    }
    let len = text.end.saturating_sub(start).min(limit) & !(HUGE_PAGE - 1);
    start..start + len
}

/// Moves up to `limit` bytes from the front of `text` to huge pages and returns
/// how many bytes that was.
///
/// # Safety
///
/// `image` is one readable mapping whose owner unmaps the whole range, and all
/// of `text`, inside it, is executable. Nothing changes the contents or the
/// protection of `image` meanwhile. Other threads may run the code and read
/// the rest.
pub(crate) unsafe fn back_with_huge_pages(
    image: Range<usize>,
    text: Range<usize>,
    limit: usize,
) -> usize {
    if !can_move() {
        return 0;
    }
    let pieces = pieces(&image, &text, limit);
    let mut moved = 0;
    for at in pieces.step_by(HUGE_PAGE) {
        // SAFETY: `pieces` only returns whole pieces inside `image`, and the
        // caller vouches for that.
        if !unsafe { move_piece(at, &[at..at + HUGE_PAGE]) } {
            // Another attempt would only disturb the host more.
            break;
        }
        moved += HUGE_PAGE;
    }
    moved
}

/// Whether `move_piece` is safe to try. With strict accounting, moving a
/// mapping can fail after the kernel has already removed the pages at its
/// destination.
pub(super) fn can_move() -> bool {
    std::fs::read("/proc/sys/vm/overcommit_memory").is_ok_and(|mode| mode.first() != Some(&b'2'))
}

/// Replaces the pages of the piece at `at` by one executable huge page with the
/// contents of `used`, ranges in that piece, and zeros elsewhere.
///
/// # Safety
///
/// As for `back_with_huge_pages`, for `used`. The caller owns the whole piece,
/// and nothing uses the rest of it. `can_move` returned true.
pub(super) unsafe fn move_piece(at: usize, used: &[Range<usize>]) -> bool {
    let Some(mut copy) = Scratch::new() else {
        return false;
    };
    let target = core::ptr::without_provenance_mut::<core::ffi::c_void>(at);
    for used in used {
        assert!(at <= used.start && used.end <= at + HUGE_PAGE);
        // SAFETY: `copy` is private, writable and `HUGE_PAGE` long, and the
        // source is readable and does not change.
        unsafe {
            core::ptr::copy_nonoverlapping(
                core::ptr::with_exposed_provenance::<u8>(used.start),
                copy.piece.cast::<u8>().add(used.start - at),
                used.len(),
            );
        }
    }
    if !copy.collapse() {
        return false;
    }
    // SAFETY: nothing else refers to the copy. x86-64 keeps instruction fetch
    // coherent with the writes above.
    unsafe {
        if rustix::mm::mprotect(copy.piece, HUGE_PAGE, MprotectFlags::READ | MprotectFlags::EXEC)
            .is_err()
        {
            return false;
        }
    }
    // SAFETY: the pages at `target` hold the same bytes with the same access,
    // and the kernel exchanges them under the lock that page faults of other
    // threads wait for. Its checks that can fail come first, except for
    // accounting, which the caller excluded.
    let result = unsafe {
        rustix::mm::mremap_fixed(copy.piece, HUGE_PAGE, HUGE_PAGE, MremapFlags::MAYMOVE, target)
    };
    copy.moved = result.is_ok();
    copy.moved
}

/// Asks once for the 2 MiB of private memory at `at` to become one huge page,
/// which changes neither their contents nor who may access them.
pub(crate) fn collapse(at: *mut core::ffi::c_void) -> bool {
    // SAFETY: this only changes how the kernel backs the range. It refuses
    // ranges that are not mapped, and threads that use the memory meanwhile
    // wait in a page fault.
    unsafe { libc::madvise(at, HUGE_PAGE, COLLAPSE) == 0 }
}

/// A huge page that is not in use yet, inside the mapping it was cut from.
struct Scratch {
    base: *mut core::ffi::c_void,
    piece: *mut core::ffi::c_void,
    /// Whether the piece went elsewhere, so that its address may be reused.
    moved: bool,
}

impl Scratch {
    fn new() -> Option<Scratch> {
        // SAFETY: a new mapping wherever the kernel chooses.
        let base = unsafe {
            rustix::mm::mmap_anonymous(
                core::ptr::null_mut(),
                2 * HUGE_PAGE,
                ProtFlags::READ | ProtFlags::WRITE,
                MapFlags::PRIVATE | MapFlags::NORESERVE,
            )
            .ok()?
        };
        let piece = base.map_addr(|base| base.next_multiple_of(HUGE_PAGE));
        // SAFETY: inside the mapping just made. This is only advice.
        let _ = unsafe { rustix::mm::madvise(piece, HUGE_PAGE, Advice::LinuxHugepage) };
        Some(Scratch {
            base,
            piece,
            moved: false,
        })
    }

    /// Whether the piece, which has been written to, is now one huge page.
    fn collapse(&self) -> bool {
        for attempt in 0..ATTEMPTS {
            if attempt > 0 {
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            if collapse(self.piece) {
                return true;
            }
            if std::io::Error::last_os_error().raw_os_error() == Some(libc::EINVAL) {
                break;
            }
        }
        false
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let front = self.piece.addr() - self.base.addr();
        let after = self.piece.wrapping_byte_add(HUGE_PAGE);
        // SAFETY: only this value refers to these parts of the mapping. An
        // empty part is refused, which is fine.
        unsafe {
            if self.moved {
                let _ = rustix::mm::munmap(self.base, front);
                let _ = rustix::mm::munmap(after, HUGE_PAGE - front);
            } else {
                let _ = rustix::mm::munmap(self.base, 2 * HUGE_PAGE);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const P: usize = HUGE_PAGE;

    #[test]
    fn pieces_stay_inside_the_image_and_the_text() {
        // The headers in front of the text share its first huge page.
        assert_eq!(pieces(&(P..9 * P), &(P + 4096..5 * P), 9 * P), P..5 * P);
        assert_eq!(pieces(&(P..9 * P), &(P + 4096..5 * P), 5 * P / 2), P..3 * P);
        // An image that is not aligned loses its front.
        let image = P + 4096..9 * P;
        assert_eq!(pieces(&image, &(P + 8192..5 * P), 9 * P), 2 * P..5 * P);
        // Data after the text never becomes executable.
        assert_eq!(pieces(&(P..9 * P), &(P + 4096..3 * P - 1), 9 * P), P..2 * P);
        for text in [P + 4096..P + 8192, P + 4096..2 * P - 1] {
            assert!(pieces(&(P..9 * P), &text, 9 * P).is_empty());
        }
    }

    #[test]
    fn moved_code_keeps_its_bytes_and_access() {
        // Reserve room for an aligned image of three pieces.
        let size = crate::runtime::vm::HostAlignedByteCount::new_rounded_up(4 * P).unwrap();
        let room = crate::runtime::vm::Mmap::with_at_least(4 * P).unwrap();
        assert_eq!(room.len(), size.byte_count());
        let start = room.as_ptr().expose_provenance().next_multiple_of(P);
        let base = core::ptr::with_exposed_provenance_mut::<u8>(start);
        for i in (0..3 * P).step_by(64) {
            // SAFETY: inside `room`, which is writable.
            unsafe { base.add(i).write((i / 64 % 251) as u8) };
        }
        // SAFETY: as above; nothing runs here yet.
        unsafe {
            let access = MprotectFlags::READ | MprotectFlags::EXEC;
            rustix::mm::mprotect(base.cast(), 3 * P, access).unwrap();
        }
        // SAFETY: `room` stays mapped and unchanged.
        let moved =
            unsafe { back_with_huge_pages(start..start + 3 * P, start + 64..start + 3 * P, 2 * P) };
        // A host without huge pages moves nothing.
        assert!(moved <= 2 * P && moved % P == 0);
        for i in (0..3 * P).step_by(64) {
            // SAFETY: still readable, wherever it came from.
            assert_eq!(unsafe { base.add(i).read() }, (i / 64 % 251) as u8);
        }
        let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
        for line in maps.lines() {
            let (range, rest) = line.split_once(' ').unwrap();
            let (from, to) = range.split_once('-').unwrap();
            let from = usize::from_str_radix(from, 16).unwrap();
            let to = usize::from_str_radix(to, 16).unwrap();
            if from < start + 3 * P && start < to {
                assert!(rest.starts_with("r-xp"), "{line}");
            }
        }
    }
}
