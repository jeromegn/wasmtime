//! Offscript: execution counters for machine blocks.
//!
//! With the `enable_block_counters` setting, emission adds an increment at the
//! start of some blocks, after register allocation. Lowering, register
//! assignment and block numbering are therefore the same with and without
//! counters, so counts apply directly to a later compilation of the same
//! function without them.
//!
//! As few blocks as possible have a counter. Where edges meet, the blocks
//! before them ran as often as the blocks after them, so one unknown count
//! there follows from the others. Call such a place a junction and a block the
//! connection from the junction before it to the one after it: the blocks of a
//! spanning tree of the junctions need no counter (Knuth, 1973). The tree
//! takes the blocks that look most frequent, leaving counters on rare ones.
//!
//! Entries, returns, tail calls and traps that end a block all lead to one
//! junction outside of the function, which is never used to derive a count.
//! An execution that disappears inside a block (a trapping load, a callee that
//! unwinds, an activation still running) or a lost increment changes each
//! derived count by at most one. Counts that would be negative become zero.

use crate::machinst::BlockIndex;
use alloc::vec::Vec;
use core::cmp::Reverse;

const DERIVED: u32 = u32::MAX;

/// What the object writer must know about one function's counters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "enable-serde",
    derive(serde_derive::Serialize, serde_derive::Deserialize)
)]
pub struct BlockCounterInfo {
    /// Hash of the entry and of every successor list, in order. Equal
    /// fingerprints imply the same assignment of counters to blocks.
    pub fingerprint: u64,
    /// Number of counters.
    pub counters: u32,
}

/// The assignment of counters to one function's machine blocks.
#[derive(Clone, Debug)]
pub struct BlockCounterPlan {
    slots: Vec<u32>,
    entry: BlockIndex,
    info: BlockCounterInfo,
}

/// Disjoint sets of block starts (`2 * block`) and block ends
/// (`2 * block + 1`). Those joined by edges are one junction.
struct Junctions(Vec<u32>);

impl Junctions {
    fn new<'a>(
        entry: BlockIndex,
        blocks: usize,
        succs: impl Fn(BlockIndex) -> &'a [BlockIndex],
    ) -> Self {
        // The last element stands for everything outside of the function.
        let outside = 2 * blocks;
        let mut junctions = Junctions((0..=outside as u32).collect());
        junctions.join(outside, 2 * entry.index());
        for block in 0..blocks {
            let succs = succs(BlockIndex::new(block));
            if succs.is_empty() {
                junctions.join(outside, 2 * block + 1);
            }
            for succ in succs {
                junctions.join(2 * succ.index(), 2 * block + 1);
            }
        }
        junctions
    }

    fn find(&mut self, mut at: usize) -> usize {
        while self.0[at] as usize != at {
            // Halving the path keeps any sequence of joins near linear.
            self.0[at] = self.0[self.0[at] as usize];
            at = self.0[at] as usize;
        }
        at
    }

    /// Returns whether the two were separate.
    fn join(&mut self, a: usize, b: usize) -> bool {
        let (a, b) = (self.find(a), self.find(b));
        self.0[a.max(b)] = a.min(b) as u32;
        a != b
    }
}

/// Guess how often each block runs, from the graph alone. This only decides
/// where counters go: a bad guess makes counting slower, not wrong.
fn guess_frequencies<'a>(
    entry: BlockIndex,
    blocks: usize,
    succs: impl Fn(BlockIndex) -> &'a [BlockIndex],
) -> Vec<u64> {
    let mut is_loop = alloc::vec![false; blocks];
    for block in 0..blocks {
        for succ in succs(BlockIndex::new(block)) {
            is_loop[succ.index()] |= succ.index() <= block;
        }
    }
    let mut frequencies = alloc::vec![0_u64; blocks];
    frequencies[entry.index()] = 1 << 40;
    // Blocks are in reverse postorder, so all but back edges lead forward.
    for block in 0..blocks {
        if is_loop[block] {
            frequencies[block] = frequencies[block].saturating_mul(8);
        }
        let frequency = frequencies[block];
        let succs = succs(BlockIndex::new(block));
        for (index, succ) in succs.iter().enumerate() {
            // Offscript's guards mostly branch away to their first successor.
            let share = match (succs.len(), index) {
                (2, 0) => frequency / 8,
                (2, _) => frequency - frequency / 8,
                (len, _) => frequency / len as u64,
            };
            if succ.index() > block {
                let to = &mut frequencies[succ.index()];
                *to = to.saturating_add(share);
            }
        }
    }
    frequencies
}

impl BlockCounterPlan {
    /// Assign counters. `succs` lists the successors of a block in `VCode`
    /// order, including repeated ones.
    pub fn new<'a>(
        entry: BlockIndex,
        blocks: usize,
        succs: impl Fn(BlockIndex) -> &'a [BlockIndex],
    ) -> Self {
        let mut fingerprint = 14695981039346656037_u64 ^ 2;
        let mut mix = |value: usize| {
            fingerprint = (fingerprint ^ value as u64).wrapping_mul(1099511628211);
        };
        mix(entry.index());
        mix(blocks);
        for block in 0..blocks {
            let succs = succs(BlockIndex::new(block));
            mix(succs.len());
            for succ in succs {
                mix(succ.index());
            }
        }

        let frequencies = guess_frequencies(entry, blocks, &succs);
        let mut by_frequency: Vec<u32> = (0..blocks as u32).collect();
        by_frequency.sort_unstable_by_key(|&block| (Reverse(frequencies[block as usize]), block));
        let mut junctions = Junctions::new(entry, blocks, &succs);
        let mut slots = alloc::vec![0; blocks];
        for block in by_frequency {
            let block = block as usize;
            if junctions.join(2 * block, 2 * block + 1) {
                slots[block] = DERIVED;
            }
        }
        // Number counters in block order.
        let mut counters = 0;
        for slot in slots.iter_mut().filter(|slot| **slot != DERIVED) {
            *slot = counters;
            counters += 1;
        }
        BlockCounterPlan {
            slots,
            entry,
            info: BlockCounterInfo {
                fingerprint,
                counters,
            },
        }
    }

    /// The function's fingerprint and number of counters.
    pub fn info(&self) -> BlockCounterInfo {
        self.info
    }

    /// The counter incremented by `block`, if it has its own.
    pub fn slot(&self, block: BlockIndex) -> Option<u32> {
        Some(self.slots[block.index()]).filter(|&slot| slot != DERIVED)
    }

    /// The number of executions of every block, or `None` when the counts
    /// belong to a different graph. `succs` must be the one given to `new`.
    ///
    /// The weight of an edge is the weight of its source if that has one
    /// successor, and otherwise the weight of its target.
    pub fn expand<'a>(
        &self,
        fingerprint: u64,
        counts: &[u32],
        succs: impl Fn(BlockIndex) -> &'a [BlockIndex],
    ) -> Option<Vec<u64>> {
        if fingerprint != self.info.fingerprint || counts.len() != self.info.counters as usize {
            return None;
        }

        /// What is known so far about the blocks around a junction.
        #[derive(Clone, Copy, Default)]
        struct Known {
            /// Executions that arrived minus those that left. Every count is
            /// a sum of distinct counters, each added or subtracted, so this
            /// is far from overflowing.
            surplus: i64,
            /// How many blocks around it are still unknown, and the exclusive
            /// or of their indices: the index itself once there is only one.
            unknown: u32,
            unknown_blocks: u32,
        }

        let blocks = self.slots.len();
        let mut junctions = Junctions::new(self.entry, blocks, succs);
        let outside = junctions.find(2 * blocks);
        let mut known = alloc::vec![Known::default(); 2 * blocks + 1];
        let mut weights = alloc::vec![0_u64; blocks];
        for (block, &slot) in self.slots.iter().enumerate() {
            let before = junctions.find(2 * block);
            let after = junctions.find(2 * block + 1);
            if slot == DERIVED {
                for at in [before, after] {
                    known[at].unknown += 1;
                    known[at].unknown_blocks ^= block as u32;
                }
            } else {
                let count = counts[slot as usize];
                weights[block] = u64::from(count);
                known[before].surplus -= i64::from(count);
                known[after].surplus += i64::from(count);
            }
        }

        // Unknown blocks form a tree. Take them off from its leaves, each time
        // continuing with the junction at the other end. Every step settles
        // one block, so this is linear. A tree of any size has a leaf other
        // than `outside`, so it settles all of them.
        for leaf in 0..known.len() {
            let mut at = leaf;
            while at != outside && known[at].unknown == 1 {
                let block = known[at].unknown_blocks as usize;
                let before = junctions.find(2 * block);
                let after = junctions.find(2 * block + 1);
                let (other, count) = if at == before {
                    (after, known[at].surplus)
                } else {
                    (before, -known[at].surplus)
                };
                weights[block] = count.max(0) as u64;
                known[at].unknown = 0;
                known[other].unknown -= 1;
                known[other].unknown_blocks ^= block as u32;
                // Pass on the exact count. Rounding up to zero here would
                // spread one missing execution to unrelated blocks.
                known[other].surplus += if other == after { count } else { -count };
                at = other;
            }
        }
        Some(weights)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn graph(edges: &[&[usize]]) -> Vec<Vec<BlockIndex>> {
        edges
            .iter()
            .map(|succs| succs.iter().map(|&succ| BlockIndex::new(succ)).collect())
            .collect()
    }

    fn plan(graph: &[Vec<BlockIndex>]) -> BlockCounterPlan {
        BlockCounterPlan::new(BlockIndex::new(0), graph.len(), |block| {
            &graph[block.index()][..]
        })
    }

    /// What the counters of `plan` would hold after `runs` of each block.
    fn counts(plan: &BlockCounterPlan, runs: &[u32]) -> Vec<u32> {
        (0..runs.len())
            .filter(|&block| plan.slot(BlockIndex::new(block)).is_some())
            .map(|block| runs[block])
            .collect()
    }

    fn expand(graph: &[Vec<BlockIndex>], runs: &[u32]) -> Vec<u64> {
        let plan = plan(graph);
        plan.expand(plan.info().fingerprint, &counts(&plan, runs), |block| {
            &graph[block.index()][..]
        })
        .unwrap()
    }

    fn counted(graph: &[Vec<BlockIndex>]) -> Vec<usize> {
        let plan = plan(graph);
        (0..graph.len())
            .filter(|&block| plan.slot(BlockIndex::new(block)).is_some())
            .collect()
    }

    #[test]
    fn choices_in_a_row_cost_one_counter_each() {
        // Two diamonds: 0 chooses 1 or 2, 3 chooses 4 or 5.
        let graph = graph(&[&[1, 2], &[3], &[3], &[4, 5], &[6], &[6], &[]]);
        // The unlikely sides, and one block for the number of calls.
        let counted = counted(&graph);
        assert_eq!(counted.len(), 3);
        assert!(counted.contains(&1) && counted.contains(&4));
        let runs = [100, 7, 93, 100, 60, 40, 100];
        assert_eq!(expand(&graph, &runs), runs.map(u64::from));

        let plan = plan(&graph);
        let succs = |block: BlockIndex| &graph[block.index()][..];
        let (fingerprint, counts) = (plan.info().fingerprint, counts(&plan, &runs));
        assert!(plan.expand(fingerprint ^ 1, &counts, succs).is_none());
        assert!(plan.expand(fingerprint, &counts[1..], succs).is_none());
    }

    #[test]
    fn loops_unsplit_edges_and_unreachable_blocks() {
        // 1 is a loop header and 3 its latch; 2 leaves the loop.
        let looped = graph(&[&[1], &[3, 2], &[], &[1]]);
        assert_eq!(counted(&looped).len(), 2);
        assert_eq!(expand(&looped, &[1, 51, 1, 50]), [1, 51, 1, 50]);
        // A block that repeats itself is in no tree.
        let itself = graph(&[&[1], &[1, 2], &[]]);
        assert!(counted(&itself).contains(&1));
        assert_eq!(expand(&itself, &[2, 90, 2]), [2, 90, 2]);
        // Both blocks run, and both edges of 0 lead to 1.
        let unsplit = graph(&[&[1, 1], &[1, 0, 2], &[]]);
        assert_eq!(expand(&unsplit, &[5, 9, 1]), [5, 9, 1]);
        let unreachable = graph(&[&[], &[2], &[1], &[0]]);
        assert_eq!(expand(&unreachable, &[4, 0, 0, 0]), [4, 0, 0, 0]);
        assert_eq!(expand(&graph(&[&[0]]), &[8]), [8]);
    }

    #[test]
    fn missing_executions_stay_small() {
        // 100 calls, of which 3 trap inside block 2.
        let graph = graph(&[&[1, 2], &[3], &[3], &[4, 5], &[6], &[6], &[]]);
        let runs = [100, 0, 100, 97, 0, 97, 97];
        for (weight, run) in expand(&graph, &runs).into_iter().zip(runs) {
            assert!(weight.abs_diff(u64::from(run)) <= 3);
        }
        // Counts that no execution can produce must not panic.
        let plan = plan(&graph);
        for bits in 0..1_u32 << plan.info().counters {
            let counts: Vec<u32> = (0..plan.info().counters)
                .map(|slot| if bits >> slot & 1 == 1 { u32::MAX } else { 0 })
                .collect();
            let weights = plan
                .expand(plan.info().fingerprint, &counts, |block| {
                    &graph[block.index()][..]
                })
                .unwrap();
            assert!(weights.iter().all(|&weight| weight <= 7 << 32));
        }
    }

    #[test]
    fn random_walks_are_reconstructed() {
        let mut state = 1_u64;
        let mut random = |below: usize| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as usize % below
        };
        for _ in 0..500 {
            // Any graph, including edges a real `VCode` would have split.
            let blocks = 1 + random(24);
            let graph: Vec<Vec<BlockIndex>> = (0..blocks)
                .map(|_| {
                    (0..random(4))
                        .map(|_| BlockIndex::new(random(blocks)))
                        .collect()
                })
                .collect();
            let mut runs = alloc::vec![0_u32; blocks];
            let mut missing = 0;
            for _ in 0..20 {
                let mut block = 0;
                for step in 0.. {
                    runs[block] += 1;
                    let succs = &graph[block];
                    if succs.is_empty() {
                        break;
                    }
                    // The activation disappears in the middle of the block.
                    if step == 100 || random(50) == 0 {
                        missing += 1;
                        break;
                    }
                    block = succs[random(succs.len())].index();
                }
            }
            for (weight, run) in expand(&graph, &runs).into_iter().zip(runs) {
                assert!(weight.abs_diff(u64::from(run)) <= missing);
            }
        }
    }

    #[test]
    fn long_functions_take_one_pass() {
        // A chain of choices, then a chain of blocks, both 100,000 long.
        let mut edges = Vec::new();
        for at in (0..300_000).step_by(3) {
            edges.push(alloc::vec![at + 1, at + 2]);
            edges.push(alloc::vec![at + 3]);
            edges.push(alloc::vec![at + 3]);
        }
        edges.extend((300_000..400_000).map(|at| alloc::vec![at + 1]));
        edges.push(Vec::new());
        let edges: Vec<&[usize]> = edges.iter().map(|succs| &succs[..]).collect();
        let graph = graph(&edges);
        assert_eq!(counted(&graph).len(), 100_001);
        let runs: Vec<u32> = (0..graph.len())
            .map(|block| match block % 3 {
                _ if block >= 300_000 => 9,
                0 => 9,
                1 => 2,
                _ => 7,
            })
            .collect();
        assert!(
            expand(&graph, &runs)
                .into_iter()
                .eq(runs.iter().map(|&run| u64::from(run)))
        );
    }
}
