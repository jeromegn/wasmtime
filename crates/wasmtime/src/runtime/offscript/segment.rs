//! Offscript: the GC heap's base in the `gs` segment base register
//! (`Config::offscript_gc_heap_segment`).
//!
//! Compiled code addresses GC objects as `gs:[reference + offset]`, so it does
//! not load the base from the store context and keeps no register for it.
//! x86-64 Linux leaves `gs` to programs and saves its base per thread. Host
//! code never uses it, so the base survives every host call and unwind. It has
//! to change only where a thread starts running another store's code:
//!
//! * [`enter`] and [`leave`] around a call from the host into Wasm, and around
//!   resuming a fiber, which may have run on another thread before.
//! * [`heap_created`] when a running store gets its GC heap.
//!
//! The heap's base is fixed for the store's life (`Config` leaves the option on
//! only for a heap that cannot move).

/// The base that was current before [`enter`] replaced it.
#[must_use]
pub(crate) struct Previous(Option<usize>);

/// Make `base` current. An equal base, the usual case, is left alone: with
/// `FSGSBASE` reading the base takes about 3 cycles and writing it 44 (Zen 4).
///
/// # Safety
///
/// [`supported`] returned true.
#[inline]
pub(crate) unsafe fn enter(base: usize) -> Previous {
    // SAFETY: the caller's.
    unsafe {
        let current = base::read();
        if current == base {
            return Previous(None);
        }
        base::write(base);
        Previous(Some(current))
    }
}

/// Undo an [`enter`]. Without an outer activation there is nothing to restore
/// for: the base stays, so that the next call into the same store finds it.
///
/// # Safety
///
/// [`supported`] returned true.
#[inline]
pub(crate) unsafe fn leave(previous: Previous, nested: bool) {
    if let Previous(Some(base)) = previous
        && nested
    {
        // SAFETY: the caller's.
        unsafe { base::write(base) }
    }
}

/// A store just got its GC heap at `base`. If its code is running, make the
/// base current: that code can call a module that was instantiated meanwhile
/// without entering Wasm again.
///
/// # Safety
///
/// [`supported`] returned true, and `running` says whether an activation of
/// this store is the innermost of this thread.
pub(crate) unsafe fn heap_created(base: usize, running: bool) {
    if running {
        // SAFETY: the caller's.
        unsafe { base::write(base) }
    }
}

pub(crate) use base::supported;

#[cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    feature = "std",
    not(miri)
))]
mod base {
    use core::arch::asm;
    use core::cell::Cell;
    use core::sync::atomic::{AtomicU8, Ordering::Relaxed};

    /// How this process accesses the base.
    const UNKNOWN: u8 = 0;
    /// `rdgsbase` and `wrgsbase`: the CPU has them and the kernel (5.9 and
    /// later) allows them.
    const INSTRUCTIONS: u8 = 1;
    /// The `arch_prctl` system call, which every kernel has. The base changes
    /// only between stores, so its cost hardly matters.
    const SYSTEM_CALL: u8 = 2;
    /// Not at all: a sandbox refuses the system call.
    const NONE: u8 = 3;

    static ACCESS: AtomicU8 = AtomicU8::new(UNKNOWN);

    const ARCH_SET_GS: libc::c_int = 0x1001;
    const ARCH_GET_GS: libc::c_int = 0x1004;

    std::thread_local! {
        /// The base this thread last set with a system call.
        static CURRENT: Cell<usize> = const { Cell::new(0) };
    }

    #[inline]
    fn access() -> u8 {
        match ACCESS.load(Relaxed) {
            UNKNOWN => detect(),
            access => access,
        }
    }

    #[cold]
    fn detect() -> u8 {
        // `HWCAP2_FSGSBASE` in Linux's `asm/hwcap2.h`.
        const HWCAP2_FSGSBASE: libc::c_ulong = 1 << 1;
        // SAFETY: `getauxval` only reads the process's auxiliary vector, and
        // `ARCH_GET_GS` writes the base to `base`.
        let access = unsafe {
            let mut base = 0_usize;
            if libc::getauxval(libc::AT_HWCAP2) & HWCAP2_FSGSBASE != 0 {
                INSTRUCTIONS
            } else if libc::syscall(libc::SYS_arch_prctl, ARCH_GET_GS, &mut base) == 0
                && libc::syscall(libc::SYS_arch_prctl, ARCH_SET_GS, base) == 0
            {
                SYSTEM_CALL
            } else {
                NONE
            }
        };
        ACCESS.store(access, Relaxed);
        access
    }

    /// Whether this process may set the `gs` base.
    pub(crate) fn supported() -> bool {
        access() != NONE
    }

    /// # Safety
    ///
    /// [`supported`] returned true.
    #[inline]
    pub(super) unsafe fn read() -> usize {
        if access() != INSTRUCTIONS {
            return CURRENT.get();
        }
        let base: usize;
        // SAFETY: the instruction is enabled and only writes the register.
        unsafe {
            asm!("rdgsbase {}", out(reg) base, options(nomem, nostack, preserves_flags));
        }
        base
    }

    /// # Safety
    ///
    /// [`supported`] returned true.
    #[inline]
    pub(super) unsafe fn write(base: usize) {
        if access() != INSTRUCTIONS {
            return write_slow(base);
        }
        // SAFETY: the instruction is enabled, and no Rust code depends on
        // `gs`. Without `nomem`, accesses stay on their side of it.
        unsafe {
            asm!("wrgsbase {}", in(reg) base, options(nostack, preserves_flags));
        }
    }

    #[cold]
    fn write_slow(base: usize) {
        // SAFETY: sets this thread's `gs` base, which no Rust code depends on.
        let result = unsafe { libc::syscall(libc::SYS_arch_prctl, ARCH_SET_GS, base) };
        // Compiled code would access the wrong heap.
        assert_eq!(result, 0, "cannot set the gs segment base");
        CURRENT.set(base);
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::prelude::Box;

        #[test]
        fn both_ways_agree() {
            assert!(supported());
            let probe = Box::new([7_u32, 11, 13]);
            let base = probe.as_ptr() as usize;
            let load = || {
                let value: u32;
                // SAFETY: `gs` points at `probe` below.
                unsafe { asm!("mov {:e}, gs:[4]", out(reg) value, options(readonly, nostack)) };
                value
            };
            let before = ACCESS.load(Relaxed);
            // SAFETY: supported, and nothing else on this thread uses `gs`.
            unsafe {
                write(base);
                assert_eq!((read(), load()), (base, 11));
                write_slow(base + 4);
                assert_eq!((CURRENT.get(), load()), (base + 4, 13));
                if before == INSTRUCTIONS {
                    assert_eq!(read(), base + 4);
                }
                write_slow(0);
            }
        }
    }
}

#[cfg(not(all(
    target_os = "linux",
    target_arch = "x86_64",
    feature = "std",
    not(miri)
)))]
mod base {
    pub(crate) fn supported() -> bool {
        false
    }

    pub(super) unsafe fn read() -> usize {
        unreachable!()
    }

    pub(super) unsafe fn write(_base: usize) {
        unreachable!()
    }
}
