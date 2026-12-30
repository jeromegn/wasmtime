//! Offscript: machine-block counts for laying out one module.

use crate::{DefinedFuncIndex, EntityRef};
use alloc::collections::{BTreeMap, BTreeSet};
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
    /// Whether the counts also guide register allocation. Such a compilation
    /// cannot replay a recording.
    pub guide_codegen: bool,
    /// Where to put how often each function called another one directly.
    pub calls: Option<std::sync::Mutex<CallCounts>>,
    /// Calls worth inlining beyond the ordinary limits.
    pub hot_calls: HotCalls,
    /// Functions to place before the others that ran, if given. The counts of
    /// different workloads do not compare.
    pub leading: Option<BTreeSet<u32>>,
}

/// How often calls from one function to another ran, and how many of them were
/// tail calls.
#[derive(Clone, Copy, Default)]
pub struct CallCount {
    /// All of them.
    pub count: u64,
    /// The tail calls among them.
    pub tail: u64,
}

impl core::ops::AddAssign for CallCount {
    fn add_assign(&mut self, other: CallCount) {
        self.count = self.count.saturating_add(other.count);
        self.tail = self.tail.saturating_add(other.tail);
    }
}

/// How often a function ran.
#[derive(Clone, Copy, Default)]
pub struct FunctionCount {
    /// The number of runs.
    pub runs: u64,
    /// The number of instructions in its prologue.
    pub prologue: u32,
}

/// How often the functions of a module called each other
/// (`BlockProfiles::calls`), by defined index.
#[derive(Clone, Default)]
pub struct CallCounts {
    /// The direct calls, by caller and callee.
    pub calls: BTreeMap<(u32, u32), CallCount>,
    /// The functions that ran.
    pub functions: BTreeMap<u32, FunctionCount>,
}

impl CallCounts {
    /// Whether the runs of `caller` that do not make this call would lose more
    /// to the larger prologue of `callee`, and the epilogue, than the others
    /// gain. `prologues` has their sizes with what they inline.
    fn grows_frame(
        &self,
        caller: u32,
        callee: u32,
        call: CallCount,
        prologues: &BTreeMap<u32, u32>,
    ) -> bool {
        let prologue = |function| u64::from(prologues.get(&function).copied().unwrap_or(0));
        let runs = self.functions.get(&caller).map_or(0, |count| count.runs);
        let loss = (prologue(callee).saturating_sub(prologue(caller)) * 2)
            .saturating_mul(runs.saturating_sub(call.count));
        // A call takes some moves and jumps, and one that returns also the
        // prologue and epilogue of the callee.
        let returning = call.count - call.tail;
        let gain = (call.count * 6).saturating_add(returning.saturating_mul(prologue(callee) * 2));
        loss > gain
    }
}

/// Calls that a profile found frequent enough to inline callees that are too
/// large otherwise (`BlockProfiles::hot_calls`).
#[derive(Clone, Default)]
pub struct HotCalls {
    /// The largest callee to inline, in CLIF values, and the number of calls,
    /// by caller and callee.
    calls: BTreeMap<(u32, u32), (u32, u64)>,
    /// The largest of these for each callee.
    callees: BTreeMap<u32, u32>,
}

impl HotCalls {
    /// The largest callee that any call may inline.
    const LARGEST_CALLEE: u64 = 1000;

    /// The size of a callee that would be worth inlining if all calls went to
    /// it. One with a ten-thousandth of the calls may then have 200 values.
    const WORTH: u128 = 2_000_000;

    /// Decide from the number of calls between functions. A callee may be as
    /// large as its share of all calls is worth.
    pub fn new(counts: &CallCounts) -> Self {
        let total: u128 = counts.calls.values().map(|call| u128::from(call.count)).sum();
        let mut calls: Vec<_> = counts
            .calls
            .iter()
            .filter_map(|(&(caller, callee), &call)| {
                let size = u128::from(call.count) * Self::WORTH / total.max(1);
                let size = size.min(Self::LARGEST_CALLEE.into()) as u32;
                // Below this the ordinary limits decide.
                (size >= 50 && caller != callee).then_some((caller, callee, call, size))
            })
            .collect();
        // A function takes over the prologues of all that it inlines, which
        // can in turn keep it from being inlined.
        let mut prologues: BTreeMap<u32, u32> =
            counts.functions.iter().map(|(&function, count)| (function, count.prologue)).collect();
        for _ in 0..4 {
            calls.retain(|&(caller, callee, call, _)| {
                !counts.grows_frame(caller, callee, call, &prologues)
            });
            for &(caller, callee, ..) in &calls {
                let size = prologues.get(&callee).copied().unwrap_or(0);
                let own = prologues.entry(caller).or_default();
                *own = size.max(*own);
            }
        }
        let mut hot = HotCalls::default();
        for (caller, callee, call, size) in calls {
            hot.calls.insert((caller, callee), (size, call.count));
            let largest = hot.callees.entry(callee).or_default();
            *largest = size.max(*largest);
        }
        hot
    }

    /// Whether there are none.
    pub fn is_empty(&self) -> bool {
        self.calls.is_empty()
    }

    /// The number of calls.
    pub fn len(&self) -> usize {
        self.calls.len()
    }

    /// The largest size at which `caller` should inline `callee`.
    pub fn limit(&self, caller: DefinedFuncIndex, callee: DefinedFuncIndex) -> Option<u32> {
        self.calls
            .get(&(caller.as_u32(), callee.as_u32()))
            .map(|&(size, _)| size)
    }

    /// The callers and callees, the most frequent calls first.
    pub fn by_frequency(&self) -> Vec<(DefinedFuncIndex, DefinedFuncIndex)> {
        let mut calls: Vec<_> = self.calls.iter().collect();
        calls.sort_by_key(|&(_, &(_, count))| core::cmp::Reverse(count));
        calls
            .into_iter()
            .map(|(&(caller, callee), _)| {
                (
                    DefinedFuncIndex::from_u32(caller),
                    DefinedFuncIndex::from_u32(callee),
                )
            })
            .collect()
    }

    /// The largest size at which some caller should inline `callee`.
    pub fn callee_limit(&self, callee: DefinedFuncIndex) -> u32 {
        self.callees.get(&callee.as_u32()).copied().unwrap_or(0)
    }

    /// Whether `caller` has any.
    pub fn has_caller(&self, caller: DefinedFuncIndex) -> bool {
        let caller = caller.as_u32();
        self.calls.range((caller, 0)..=(caller, u32::MAX)).next().is_some()
    }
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
            guide_codegen: false,
            calls: None,
            hot_calls: HotCalls::default(),
            leading: None,
        }
    }

    /// How many blocks of a function ran, or 0 if it hardly ran. This is at
    /// most 1 for a function that others should lead.
    pub fn heat(&self, function: DefinedFuncIndex) -> u64 {
        let heat = self.get(function).map_or(0, |(_, counts, range)| {
            counts[range].iter().map(|&count| u64::from(count)).sum()
        });
        match &self.leading {
            Some(leading) if !leading.contains(&function.as_u32()) => heat.min(1),
            _ => heat,
        }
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
