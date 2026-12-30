//! Offscript: machine-block counts for laying out one module.

use crate::{DefinedFuncIndex, EntityRef};
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::fmt;
use core::ops::Range;

/// A function none of whose counters reached this keeps the ordinary order: so
/// few runs say little about which side of a branch is frequent.
const MIN_COUNT: u32 = 32;

/// Private, process-local compiler data for an exact module. The compiler
/// backend owns the concrete type. Never encode this in a Wasm artifact.
pub enum BlockReuse {
    /// Capture during the ordinary counting compilation.
    Record(Arc<dyn core::any::Any + Send + Sync>),
    /// Use the completed capture when applying this module's profile.
    Replay(Arc<dyn core::any::Any + Send + Sync>),
}

/// An immutable copy of a module's block counters, taken before it is compiled
/// again. The compilation shares it between its threads and drops it.
///
/// It takes at most the size of the counters and one entry per function;
/// functions that hardly ran are left out.
pub struct BlockProfiles {
    /// Sorted by function.
    functions: Vec<(DefinedFuncIndex, u64, Range<usize>)>,
    counts: Arc<[u32]>,
    /// Optional recording or playback of the final emission step.
    pub reuse: Option<BlockReuse>,
}

impl fmt::Debug for BlockProfiles {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BlockProfiles")
            .field("functions", &self.functions.len())
            .field("counts", &self.counts.len())
            .finish()
    }
}

impl BlockProfiles {
    /// Collect each function's graph fingerprint and counters.
    pub fn new<C: IntoIterator<Item = u32>>(
        measured: impl IntoIterator<Item = (DefinedFuncIndex, u64, C)>,
    ) -> Self {
        let mut functions = Vec::new();
        let mut all: Vec<u32> = Vec::new();
        for (function, fingerprint, counts) in measured {
            let start = all.len();
            all.extend(counts);
            if all[start..].iter().all(|&count| count < MIN_COUNT) {
                all.truncate(start);
            } else {
                functions.push((function, fingerprint, start..all.len()));
            }
        }
        functions.sort_unstable_by_key(|(function, ..)| function.index());
        BlockProfiles {
            functions,
            counts: all.into(),
            reuse: None,
        }
    }

    /// How many blocks of a function ran, or 0 if it hardly ran.
    pub fn heat(&self, function: DefinedFuncIndex) -> u64 {
        self.get(function).map_or(0, |(_, counts, range)| {
            counts[range].iter().map(|&count| u64::from(count)).sum()
        })
    }

    /// A function's fingerprint and where its counters are in the shared
    /// array, or `None` if it hardly ran.
    pub fn get(&self, function: DefinedFuncIndex) -> Option<(u64, &Arc<[u32]>, Range<usize>)> {
        let at = self
            .functions
            .binary_search_by_key(&function.index(), |(function, ..)| function.index())
            .ok()?;
        let (_, fingerprint, range) = &self.functions[at];
        Some((*fingerprint, &self.counts, range.clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_only_functions_that_ran_enough() {
        let function = DefinedFuncIndex::from_u32;
        let profiles = BlockProfiles::new([
            (function(7), 70, alloc::vec![MIN_COUNT, 0]),
            (function(3), 30, alloc::vec![0, MIN_COUNT - 1, 0]),
            (function(2), 20, alloc::vec![50]),
        ]);
        let counts = |index| {
            profiles
                .get(function(index))
                .map(|(fingerprint, counts, range)| (fingerprint, counts[range].to_vec()))
        };
        assert_eq!(counts(7), Some((70, alloc::vec![MIN_COUNT, 0])));
        assert_eq!(counts(2), Some((20, alloc::vec![50])));
        assert_eq!(counts(3), None);
        assert_eq!(profiles.counts.len(), 3);
    }
}
