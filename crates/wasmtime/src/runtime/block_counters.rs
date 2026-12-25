//! Offscript: reading a module's machine-block counters.

use core::sync::atomic::{AtomicU32, Ordering::Relaxed};
use wasmtime_environ::{BlockCounterFunction, BlockCounterIndex};

/// Live execution counters of one loaded artifact
/// ([`Module::offscript_block_counters`](crate::Module::offscript_block_counters)).
///
/// Compiled code increments them without synchronization, so threads running
/// the same loaded artifact can lose each other's increments. They wrap at
/// 2^32. They are hints for code layout, never a basis for correctness.
#[derive(Clone, Copy)]
pub struct BlockCounters<'a> {
    index: BlockCounterIndex<'a>,
    counts: &'a [AtomicU32],
}

/// One function's counters.
#[derive(Clone, Copy)]
pub struct FunctionBlockCounters<'a> {
    /// Raw parts of its `wasmtime_environ::FuncKey`. The first is the static
    /// module index and the second the defined function index for a Wasm
    /// function; other namespaces are trampolines.
    pub key: (u32, u32),
    /// Hash of its machine-block graph. Apply the counts only to a
    /// compilation that has the same one.
    pub fingerprint: u64,
    counts: &'a [AtomicU32],
}

impl<'a> BlockCounters<'a> {
    pub(crate) fn new(index: BlockCounterIndex<'a>, counts: &'a [AtomicU32]) -> Self {
        BlockCounters { index, counts }
    }

    /// Number of counters in the artifact, four bytes each.
    pub fn len(&self) -> usize {
        self.counts.len()
    }

    /// Whether there are none.
    pub fn is_empty(&self) -> bool {
        self.counts.is_empty()
    }

    /// Every function, in the order of its code.
    pub fn functions(&self) -> impl ExactSizeIterator<Item = FunctionBlockCounters<'a>> + use<'a> {
        let counts = self.counts;
        self.index.functions().map(move |function| {
            let BlockCounterFunction {
                key,
                fingerprint,
                first,
                counters,
            } = function;
            // `BlockCounterIndex::parse` checked these bounds.
            let first = usize::try_from(first).unwrap();
            let counters = usize::try_from(counters).unwrap();
            FunctionBlockCounters {
                key,
                fingerprint,
                counts: &counts[first..first + counters],
            }
        })
    }
}

impl<'a> FunctionBlockCounters<'a> {
    /// Read the counters now, in the order `BlockCounterPlan::expand` takes.
    /// Counters read while code runs are not from one instant.
    pub fn counts(&self) -> impl ExactSizeIterator<Item = u32> + use<'a> {
        self.counts.iter().map(|count| count.load(Relaxed))
    }
}
