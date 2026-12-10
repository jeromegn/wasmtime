//! Offscript: file ranges mapped copy-on-write into linear memories.
//!
//! `LocalMemory::offscript_map_file_private` maps part of a file
//! `MAP_PRIVATE | MAP_FIXED` over an accessible range of a linear memory.
//! The kernel raises `SIGBUS` when a page of such a mapping lies beyond the
//! file's end, for example after another process truncated the file. The
//! signal handler asks this registry first. A fault inside a registered range
//! gets an anonymous zero page mapped over the faulting page, the access is
//! retried, and the damage is counted (`faults`) for the embedder to act on.
//! A damaged cache therefore gives zeroed data inside the sandbox, not a
//! crashed process.
//!
//! The registry is a fixed array of atomics, so the signal handler reads it
//! without locks or allocation.

use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

const SLOTS: usize = 256;

struct Slot {
    start: AtomicUsize,
    end: AtomicUsize,
    damaged: AtomicBool,
}

static RANGES: [Slot; SLOTS] = [const {
    Slot {
        start: AtomicUsize::new(0),
        end: AtomicUsize::new(0),
        damaged: AtomicBool::new(false),
    }
}; SLOTS];
static FAULTS: AtomicU64 = AtomicU64::new(0);
static PAGE_SIZE: AtomicUsize = AtomicUsize::new(0);

/// Registers `start..start + len`; `None` when every slot is taken (the
/// caller then copies instead of mapping).
pub fn register(start: usize, len: usize, page_size: usize) -> Option<usize> {
    PAGE_SIZE.store(page_size, Ordering::Relaxed);
    for (index, slot) in RANGES.iter().enumerate() {
        if slot
            .start
            .compare_exchange(0, start, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
        {
            slot.damaged.store(false, Ordering::Relaxed);
            slot.end.store(start + len, Ordering::Release);
            return Some(index);
        }
    }
    None
}

/// Forgets a range; called before its mapping goes away.
pub fn unregister(index: usize) {
    RANGES[index].end.store(0, Ordering::Release);
    RANGES[index].start.store(0, Ordering::Release);
}

/// Whether a page of the range in `index` faulted beyond its file's end.
pub fn damaged(index: usize) -> bool {
    RANGES[index].damaged.load(Ordering::Acquire)
}

/// Whether `start..start + len` overlaps a registered range.
pub fn overlaps(start: usize, len: usize) -> bool {
    let end = start.saturating_add(len);
    RANGES.iter().any(|slot| {
        let range_start = slot.start.load(Ordering::Acquire);
        range_start != 0 && range_start < end && start < slot.end.load(Ordering::Acquire)
    })
}

/// Mapped pages that faulted beyond their file's end and were replaced by
/// zero pages, since the process started.
pub fn faults() -> u64 {
    FAULTS.load(Ordering::Relaxed)
}

/// Called from the `SIGBUS` handler. Returns whether the fault was in a
/// registered range and has been repaired, so the access can be retried.
pub fn handle_sigbus(addr: usize) -> bool {
    let page_size = PAGE_SIZE.load(Ordering::Relaxed);
    if page_size == 0 {
        return false;
    }
    for slot in RANGES.iter() {
        let start = slot.start.load(Ordering::Acquire);
        if start == 0 || addr < start {
            continue;
        }
        let end = slot.end.load(Ordering::Acquire);
        if addr >= end {
            continue;
        }
        let page = addr & !(page_size - 1);
        // SAFETY: `page` is inside a registered range of a live linear
        // memory, which is readable and writable; replacing one of its
        // pages with a private zero page keeps it so. `mmap` is
        // async-signal-safe.
        let mapped = unsafe {
            libc::mmap(
                page as *mut libc::c_void,
                page_size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED,
                -1,
                0,
            )
        };
        if mapped == libc::MAP_FAILED {
            return false;
        }
        slot.damaged.store(true, Ordering::Release);
        FAULTS.fetch_add(1, Ordering::Relaxed);
        return true;
    }
    false
}
