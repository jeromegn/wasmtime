//! Process-wide diagnostic counters, intended for isolated compile probes.
//! Durations sum worker thread CPU time on 64-bit Linux (elapsed time elsewhere).
//! Set WASMTIME_FUNCTION_CACHE_PROFILE=1 before constructing the Engine to enable
//! clocks. Counts remain available without clocks. Hosts normally leave it off.
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;
macro_rules! counters {
    ($($name:ident),* $(,)?) => {
        $(pub(crate) static $name: AtomicU64 = AtomicU64::new(0);)*
        /// Fixed-order counters; use `NAMES` to label snapshots and subtract
        /// snapshots around a compile. Concurrent unrelated compiles are included.
        pub fn snapshot() -> Vec<u64> { vec![$($name.load(Relaxed)),*] }
        /// Counter names in snapshot order. Durations use nanoseconds.
        pub const NAMES: &[&str] = &[$(stringify!($name)),*];
    }
}
counters!(
    PRE_LOOKUPS,
    PRE_HITS,
    PRE_SKIPPED,
    PRE_KEY_NS,
    PRE_LOOKUP_NS,
    PRE_DECODE_NS,
    MATERIALIZE_NS,
    VALIDATE_NS,
    TRANSLATE_NS,
    INLINE_NS,
    CLIF_LOOKUPS,
    CLIF_HITS,
    CLIF_KEY_NS,
    CLIF_LOOKUP_NS,
    CLIF_REST_NS,
    CLIF_STORE_NS,
    PRE_STORE_NS,
    LINK_NS
);
pub(crate) struct Timer(Option<Stamp>, &'static AtomicU64);
impl Timer {
    pub fn new(enabled: bool, counter: &'static AtomicU64) -> Self {
        Self(enabled.then(Stamp::now), counter)
    }
}
impl Drop for Timer {
    fn drop(&mut self) {
        if let Some(start) = self.0 {
            self.1.fetch_add(start.elapsed_ns(), Relaxed);
        }
    }
}

/// A clock for isolated profiling; thread CPU excludes scheduler stalls on
/// Linux. Other targets use elapsed time. Never sampled unless profiling is on.
#[derive(Clone, Copy)]
pub(crate) struct Stamp {
    wall: Instant,
    cpu: Option<u64>,
}
impl Stamp {
    pub fn now() -> Self {
        Self {
            wall: Instant::now(),
            cpu: thread_cpu_ns(),
        }
    }
    pub fn elapsed_ns(self) -> u64 {
        match (self.cpu, thread_cpu_ns()) {
            (Some(start), Some(end)) => end.saturating_sub(start),
            _ => self.wall.elapsed().as_nanos() as u64,
        }
    }
}
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
fn thread_cpu_ns() -> Option<u64> {
    #[repr(C)]
    struct Timespec {
        seconds: std::ffi::c_long,
        nanos: std::ffi::c_long,
    }
    unsafe extern "C" {
        fn clock_gettime(clock: std::ffi::c_int, out: *mut Timespec) -> std::ffi::c_int;
    }
    let mut time = Timespec {
        seconds: 0,
        nanos: 0,
    };
    // SAFETY: Linux CLOCK_THREAD_CPUTIME_ID is 3; `time` is writable timespec
    // storage with the platform's C-long layout, and the call retains no pointer.
    if unsafe { clock_gettime(3, &mut time) } == 0 {
        Some(time.seconds as u64 * 1_000_000_000 + time.nanos as u64)
    } else {
        None
    }
}
#[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
fn thread_cpu_ns() -> Option<u64> {
    None
}
