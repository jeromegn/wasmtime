//! Optional embedding telemetry. The observer is process-wide and must be
//! installed only by a host that owns compilation admission. It sees successful
//! user Wasm function codegen, including incremental-cache hits, not trampolines.
use std::sync::{Arc, RwLock, atomic::{AtomicBool, Ordering}};
pub type Observer = Arc<dyn Fn(usize) + Send + Sync>;
static ENABLED: AtomicBool = AtomicBool::new(false);
static OBSERVER: RwLock<Option<Observer>> = RwLock::new(None);
/// Replace the observer. Disabled compilation costs one relaxed atomic load
/// per finished function and performs no allocation, clock read or I/O.
pub fn set_observer(observer: Option<Observer>) {
    let mut current = OBSERVER.write().unwrap_or_else(|e|e.into_inner());
    ENABLED.store(observer.is_some(), Ordering::Release);
    *current = observer;
}
pub(crate) fn finished(bytes: usize) {
    if !ENABLED.load(Ordering::Relaxed) { return; }
    let observer = OBSERVER.read().unwrap_or_else(|e|e.into_inner()).clone();
    if let Some(observer) = observer { observer(bytes); }
}
