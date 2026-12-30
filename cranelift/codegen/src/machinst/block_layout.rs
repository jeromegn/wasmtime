//! Offscript: order machine blocks by how often they ran.
//!
//! Only the order of emission changes. Instructions, registers, the frame and
//! saves around cold calls are fixed by then, so a wrong or stale profile can
//! cost speed but never changes what the code does.
//!
//! A profile `with_guided_codegen` also tells the register allocator which
//! blocks are rare (`BlockLoweringOrder::apply_profile`).

use crate::machinst::BlockIndex;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::cmp::Reverse;
use core::ops::Range;

/// Block counts of one function, from an earlier compilation of it with the
/// `enable_block_counters` setting. Set it in `Function::params` before
/// compiling; it is ignored if the machine-block graph turns out different.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockProfile {
    fingerprint: u64,
    counts: Arc<[u32]>,
    range: Range<usize>,
    executed_relocs: bool,
    guided: bool,
    call_weights: bool,
}

impl BlockProfile {
    /// The function's counts are `counts[range]`. The rest belongs to other
    /// functions, so that a whole module can share one allocation.
    ///
    /// # Panics
    ///
    /// Panics if `range` is out of bounds.
    pub fn new(fingerprint: u64, counts: Arc<[u32]>, range: Range<usize>) -> Self {
        assert!(counts.get(range.clone()).is_some());
        BlockProfile {
            fingerprint,
            counts,
            range,
            executed_relocs: false,
            guided: false,
            call_weights: false,
        }
    }

    /// Whether to collect `MachBufferFinalized::reloc_weights`, which is off
    /// by default. It does not affect the code.
    pub fn with_call_weights(mut self, collect: bool) -> Self {
        self.call_weights = collect;
        self
    }

    pub(crate) fn collects_call_weights(&self) -> bool {
        self.call_weights
    }

    /// Whether to also allocate registers and place saves for the paths that
    /// ran, which is off by default. The code then depends on the counts, so
    /// it cannot be made from a recording of the counted compilation.
    pub fn with_guided_codegen(mut self, guide: bool) -> Self {
        self.guided = guide;
        self
    }

    pub(crate) fn guides_codegen(&self) -> bool {
        self.guided
    }

    /// Whether to collect `MachBufferFinalized::executed_relocs`, which is off
    /// by default. It does not affect the code.
    pub fn with_executed_relocs(mut self, collect: bool) -> Self {
        self.executed_relocs = collect;
        self
    }

    pub(crate) fn collects_executed_relocs(&self) -> bool {
        self.executed_relocs
    }

    /// `BlockCounterInfo::fingerprint` of the compilation that was counted.
    pub fn fingerprint(&self) -> u64 {
        self.fingerprint
    }

    /// The counters, in the order `BlockCounterPlan::expand` takes.
    pub fn counts(&self) -> &[u32] {
        &self.counts[self.range.clone()]
    }
}

/// Add the relocations of a block that ran to the ranges of earlier ones.
pub(crate) fn push_executed(executed: &mut Vec<Range<u32>>, relocs: Range<usize>) {
    if relocs.is_empty() {
        return;
    }
    let (start, end) = (relocs.start as u32, relocs.end as u32);
    match executed.last_mut() {
        Some(last) if last.end == start => last.end = end,
        _ => executed.push(start..end),
    }
}

/// Join blocks into chains along the heaviest edges first, so that the most
/// frequent successor falls through wherever possible. Chains that ran come
/// first and then those that did not, both in the order `current` has them.
///
/// `current` holds every block once. The result is a permutation of it with
/// the same first block, or `None` to keep `current`.
pub(crate) fn order<'a>(
    current: &[BlockIndex],
    entry: BlockIndex,
    weights: &[u64],
    succs: impl Fn(BlockIndex) -> &'a [BlockIndex],
) -> Option<Vec<BlockIndex>> {
    const NONE: u32 = u32::MAX;
    if current.first() != Some(&entry) || weights.iter().all(|&weight| weight == 0) {
        return None;
    }

    // From here on, blocks are named by their position in `current`.
    let mut position = alloc::vec![0_u32; current.len()];
    for (at, block) in current.iter().enumerate() {
        position[block.index()] = at as u32;
    }
    let mut edges = Vec::new();
    for (from, &block) in current.iter().enumerate() {
        let from = from as u32;
        let succs = succs(block);
        for &succ in succs {
            let mut weight = weights[block.index()];
            if succs.len() > 1 {
                weight = weight.min(weights[succ.index()]);
            }
            // The prologue is emitted with the entry, which must stay first.
            if weight > 0 && succ != entry {
                let to = position[succ.index()];
                // Among equals prefer today's fallthrough. The rest of the
                // key only makes the result deterministic.
                edges.push((Reverse(weight), to != from + 1, from, to));
            }
        }
    }
    edges.sort_unstable();

    let mut next = alloc::vec![NONE; current.len()];
    let mut is_head = alloc::vec![true; current.len()];
    // For the first block of a chain its last one, and the reverse.
    let mut other_end: Vec<u32> = (0..current.len() as u32).collect();
    for (_, _, from, to) in edges {
        let (tail, head) = (from as usize, to as usize);
        // `from` must end a chain and `to` begin a different one.
        if next[tail] != NONE || !is_head[head] || other_end[tail] == to {
            continue;
        }
        next[tail] = to;
        is_head[head] = false;
        let (first, last) = (other_end[tail], other_end[head]);
        other_end[first as usize] = last;
        other_end[last as usize] = first;
    }

    let mut result = Vec::with_capacity(current.len());
    let mut cold = Vec::new();
    for head in (0..current.len()).filter(|&at| is_head[at]) {
        let chain = || {
            core::iter::successors(Some(head), |&at| {
                Some(next[at])
                    .filter(|&at| at != NONE)
                    .map(|at| at as usize)
            })
            .map(|at| current[at])
        };
        if head == 0 || chain().any(|block| weights[block.index()] > 0) {
            result.extend(chain());
        } else {
            cold.extend(chain());
        }
    }
    result.append(&mut cold);
    debug_assert_eq!(result.len(), current.len());
    debug_assert_eq!(result[0], entry);
    Some(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(current: &[usize], weights: &[u64], edges: &[&[usize]]) -> Option<Vec<usize>> {
        let blocks = |list: &[usize]| -> Vec<BlockIndex> {
            list.iter().map(|&block| BlockIndex::new(block)).collect()
        };
        let graph: Vec<_> = edges.iter().map(|succs| blocks(succs)).collect();
        let current = blocks(current);
        let result = order(&current, BlockIndex::new(0), weights, |block| {
            &graph[block.index()][..]
        })?;
        Some(result.iter().map(|block| block.index()).collect())
    }

    #[test]
    fn frequent_successors_fall_through() {
        let diamond: &[&[usize]] = &[&[1, 2], &[3], &[3], &[]];
        assert_eq!(
            run(&[0, 1, 2, 3], &[100, 10, 90, 100], diamond).unwrap(),
            [0, 2, 3, 1]
        );
        assert_eq!(
            run(&[0, 1, 2, 3], &[100, 90, 10, 100], diamond).unwrap(),
            [0, 1, 3, 2]
        );
        // A static cold hint is only the starting order.
        assert_eq!(
            run(&[0, 2, 3, 1], &[100, 100, 0, 100], diamond).unwrap(),
            [0, 1, 3, 2]
        );
    }

    #[test]
    fn a_whole_unused_region_sinks_in_order() {
        let edges: &[&[usize]] = &[&[1, 2], &[3, 4], &[5], &[5], &[5], &[]];
        assert_eq!(
            run(&[0, 1, 2, 3, 4, 5], &[9, 0, 9, 0, 0, 9], edges).unwrap(),
            [0, 2, 5, 1, 3, 4]
        );
    }

    #[test]
    fn loops_do_not_close_chains() {
        let edges: &[&[usize]] = &[&[1], &[3, 2], &[], &[1]];
        assert_eq!(
            run(&[0, 1, 2, 3], &[1, 51, 1, 50], edges).unwrap(),
            [0, 1, 3, 2]
        );
        // A branch back to the entry must not displace it.
        assert_eq!(run(&[0, 1], &[50, 49], &[&[1], &[0]]).unwrap(), [0, 1]);
        assert_eq!(run(&[0, 1], &[1, 9], &[&[1], &[1, 1]]).unwrap(), [0, 1]);
    }

    #[test]
    fn executed_relocations_merge() {
        let mut executed = Vec::new();
        for range in [0..0, 0..2, 2..3, 3..3, 5..6] {
            push_executed(&mut executed, range);
        }
        assert_eq!(executed, [0..3, 5..6]);
    }

    #[test]
    fn without_information_nothing_changes() {
        assert_eq!(run(&[0, 1], &[0, 0], &[&[1], &[]]), None);
        assert_eq!(run(&[1, 0], &[1, 1], &[&[1], &[]]), None);
    }

    #[test]
    fn any_weights_give_a_permutation() {
        let mut state = 1_u64;
        let mut random = |below: u64| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) % below
        };
        for _ in 0..500 {
            let blocks = 1 + random(24) as usize;
            let edges: Vec<Vec<usize>> = (0..blocks)
                .map(|_| {
                    (0..random(4))
                        .map(|_| random(blocks as u64) as usize)
                        .collect()
                })
                .collect();
            let edges: Vec<&[usize]> = edges.iter().map(|succs| &succs[..]).collect();
            let mut weights: Vec<u64> = (0..blocks).map(|_| random(5)).collect();
            weights[0] = u64::MAX;
            let current: Vec<usize> = (0..blocks).collect();
            let mut result = run(&current, &weights, &edges).unwrap();
            assert_eq!(result[0], 0);
            result.sort_unstable();
            assert_eq!(result, current);
        }
    }
}
