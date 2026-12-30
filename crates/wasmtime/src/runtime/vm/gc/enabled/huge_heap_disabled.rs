//! Offscript: `huge_heap.rs` for hosts without `MADV_COLLAPSE`.

#[derive(Default)]
pub(super) struct HugeHeap;

impl HugeHeap {
    pub(super) fn cancel(&mut self) {}

    pub(super) fn pieces(&self) -> u64 {
        0
    }

    pub(super) fn after_minor(&mut self, _: usize, _: u32, _: u32, _: u32) {}
}
