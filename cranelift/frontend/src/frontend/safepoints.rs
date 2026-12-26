//! Support for safepoints and stack maps.

use super::*;
use crate::HashMap;
use core::ops::{Index, IndexMut};

#[derive(Clone, Copy)]
#[repr(u8)]
enum SlotSize {
    Size8 = 0,
    Size16 = 1,
    Size32 = 2,
    Size64 = 3,
    Size128 = 4,
    // If adding support for more slot sizes, update `SLOT_SIZE_LEN` below.
}
const SLOT_SIZE_LEN: usize = 5;

impl TryFrom<ir::Type> for SlotSize {
    type Error = &'static str;

    fn try_from(ty: ir::Type) -> Result<Self, Self::Error> {
        Self::new(ty.bytes()).ok_or("type is not supported in stack maps")
    }
}

impl SlotSize {
    fn new(bytes: u32) -> Option<Self> {
        match bytes {
            1 => Some(Self::Size8),
            2 => Some(Self::Size16),
            4 => Some(Self::Size32),
            8 => Some(Self::Size64),
            16 => Some(Self::Size128),
            _ => None,
        }
    }

    fn unwrap_new(bytes: u32) -> Self {
        Self::new(bytes).unwrap_or_else(|| panic!("cannot create a `SlotSize` for {bytes} bytes"))
    }
}

/// A map from every `SlotSize` to a `T`.
struct SlotSizeMap<T>([T; SLOT_SIZE_LEN]);

impl<T> Default for SlotSizeMap<T>
where
    T: Default,
{
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Index<SlotSize> for SlotSizeMap<T> {
    type Output = T;
    fn index(&self, index: SlotSize) -> &Self::Output {
        self.get(index)
    }
}

impl<T> IndexMut<SlotSize> for SlotSizeMap<T> {
    fn index_mut(&mut self, index: SlotSize) -> &mut Self::Output {
        self.get_mut(index)
    }
}

impl<T> SlotSizeMap<T> {
    fn new() -> Self
    where
        T: Default,
    {
        Self([
            T::default(),
            T::default(),
            T::default(),
            T::default(),
            T::default(),
        ])
    }

    fn clear(&mut self)
    where
        T: Default,
    {
        *self = Self::new();
    }

    fn get(&self, size: SlotSize) -> &T {
        let index = size as u8 as usize;
        &self.0[index]
    }

    fn get_mut(&mut self, size: SlotSize) -> &mut T {
        let index = size as u8 as usize;
        &mut self.0[index]
    }
}

/// A set of live values.
///
/// Offscript: a sorted vector without duplicates instead of a hash set. The
/// fixed point unions whole sets into each other for every block it visits;
/// merging sorted runs costs a fraction of hashing every member, which made
/// this analysis superlinear for functions with many GC references and
/// blocks. The sets' contents, and so the output, are unchanged.
type LiveSet = Vec<ir::Value>;

/// `dst = dst ∪ src`, both sorted without duplicates.
fn union_into(dst: &mut LiveSet, src: &[ir::Value], scratch: &mut LiveSet) {
    if src.is_empty() {
        return;
    }
    if dst.is_empty() {
        dst.extend_from_slice(src);
        return;
    }
    // Common case: nothing new.
    if src.len() <= dst.len() && src.iter().all(|v| dst.binary_search(v).is_ok()) {
        return;
    }
    scratch.clear();
    scratch.reserve(dst.len() + src.len());
    let (mut i, mut j) = (0, 0);
    while i < dst.len() && j < src.len() {
        match dst[i].cmp(&src[j]) {
            core::cmp::Ordering::Less => {
                scratch.push(dst[i]);
                i += 1;
            }
            core::cmp::Ordering::Greater => {
                scratch.push(src[j]);
                j += 1;
            }
            core::cmp::Ordering::Equal => {
                scratch.push(dst[i]);
                i += 1;
                j += 1;
            }
        }
    }
    scratch.extend_from_slice(&dst[i..]);
    scratch.extend_from_slice(&src[j..]);
    core::mem::swap(dst, scratch);
}

/// Intersect two sorted live sets in place.
fn intersect_with(values: &mut LiveSet, other: &[ir::Value]) {
    let mut other = other.iter().peekable();
    values.retain(|value| {
        while other.next_if(|&other| other < value).is_some() {}
        other.next_if(|&other| other == value).is_some()
    });
}

/// The live set of the block being walked: a bit per value of the function
/// and the values inserted since the last reset (some of them since
/// removed).
#[derive(Default)]
struct CurrentlyLive {
    active: usize,
    bits: Vec<u64>,
    members: Vec<ir::Value>,
}

impl CurrentlyLive {
    fn reset(&mut self, num_values: usize) {
        self.active = 0;
        for val in self.members.drain(..) {
            let index = val.as_u32() as usize;
            self.bits[index / 64] &= !(1 << (index % 64));
        }
        let words = num_values.div_ceil(64);
        if self.bits.len() < words {
            self.bits.resize(words, 0);
        }
    }

    fn contains(&self, val: ir::Value) -> bool {
        let index = val.as_u32() as usize;
        self.bits
            .get(index / 64)
            .is_some_and(|word| word & (1 << (index % 64)) != 0)
    }

    fn insert(&mut self, val: ir::Value) -> bool {
        let index = val.as_u32() as usize;
        let word = &mut self.bits[index / 64];
        let bit = 1 << (index % 64);
        if *word & bit != 0 {
            return false;
        }
        *word |= bit;
        self.active += 1;
        self.members.push(val);
        true
    }

    fn remove(&mut self, val: ir::Value) -> bool {
        let index = val.as_u32() as usize;
        let Some(word) = self.bits.get_mut(index / 64) else {
            return false;
        };
        let bit = 1 << (index % 64);
        let present = *word & bit != 0;
        *word &= !bit;
        if present { self.active -= 1; }
        present
    }

    /// The members, sorted.
    fn sorted_into(&self, out: &mut LiveSet) {
        out.clear();
        out.extend(self.members.iter().copied().filter(|val| self.contains(*val)));
        out.sort_unstable();
        out.dedup();
    }
}

impl core::fmt::Debug for CurrentlyLive {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let mut live = LiveSet::new();
        self.sorted_into(&mut live);
        live.fmt(f)
    }
}

/// A simple liveness analysis.
///
/// This analysis is used to determine which needs-stack-map values are live
/// across safepoint instructions.
///
/// This is a backwards analysis, from uses (which mark values live) to defs
/// (which remove values from the live set) and from successor blocks to
/// predecessor blocks.
///
/// We compute two live sets for each block:
///
/// 1. The live-in set, which is the set of values that are live when control
///    enters the block.
///
/// 2. The live-out set, which is the set of values that are live when control
///    exits the block.
///
/// A block's live-out set is the union of its successors' live-in sets. A
/// block's live-in set is the set of values that are still live after the
/// block's instructions have been processed.
///
/// ```text
/// live_in(block) = union(live_out(s) for s in successors(block))
/// live_out(block) = live_in(block) - defs(block) + uses(block)
/// ```
///
/// Whenever we update a block's live-in set, we must reprocess all of its
/// predecessors, because those predecessors' live-out sets depend on this
/// block's live-in set. Processing continues until the live sets stop changing
/// and we've reached a fixed-point. Each time we process a block, its live sets
/// can only grow monotonically, and therefore we know that the computation will
/// reach its fixed-point and terminate. This fixed-point is implemented with a
/// classic worklist algorithm.
///
/// The worklist is seeded such that we initially process blocks in post-order,
/// which ensures that, when we have a loop-free control-flow graph, we only
/// process each block once. We pop a block off the worklist for
/// processing. Whenever a block's live-in set is updated during processing, we
/// push its predecessors onto the worklist so that their live-in sets can be
/// updated. Once the worklist is empty, there are no more blocks needing
/// updates, and we've reached the fixed-point.
///
/// Note: For simplicity, we do not flow liveness from block parameters back to
/// branch arguments, and instead always consider branch arguments live.
///
/// Furthermore, we do not differentiate between uses of a needs-stack-map value
/// that ultimately flow into a side-effecting operation versus uses that
/// themselves are not live. This could be tightened up in the future, but we're
/// starting with the easiest, simplest thing. It also means that we do not need
/// `O(all values)` space, only `O(needs-stack-map values)`. Finally, none of
/// our mid-end optimization passes have run at this point in time yet, so there
/// probably isn't much, if any, dead code.
///
/// Offscript: the Wasm translator excludes nulls from the live sets. See
/// `is_constant_null`.
///
/// After we've computed the live-in and -out sets for each block, we pass once
/// more over each block, processing its instructions again. This time, we
/// record the precise set of needs-stack-map values that are live across each
/// safepoint instruction inside the block, which is the final output of this
/// analysis.
pub(crate) struct LivenessAnalysis {
    /// Set by the Wasm translator, cleared with the builder context.
    omit_nulls: bool,
    /// Reusable depth-first search state for traversing a function's blocks.
    dfs: Dfs,

    /// The cached post-order traversal of the function's blocks.
    post_order: Vec<ir::Block>,

    /// A secondary map from each block to its index in `post_order`.
    block_to_index: SecondaryMap<ir::Block, u32>,

    /// A mapping from each block's post-order index to the post-order indices
    /// of its direct (non-transitive) predecessors.
    predecessors: Vec<SmallVec<[u32; 4]>>,


    /// A map from a block's post-order index to its live-in set.
    live_ins: Vec<LiveSet>,

    /// A map from a block's post-order index to its live-out set.
    live_outs: Vec<LiveSet>,

    /// The set of each needs-stack-map value that is currently live while
    /// processing a block.
    currently_live: CurrentlyLive,

    /// Blocks (by post-order index) to visit in the next sweep.
    dirty: Vec<bool>,

    /// Scratch space for set unions and sorted copies.
    scratch: LiveSet,
    sorted: LiveSet,

    /// A mapping from each safepoint instruction to the set of needs-stack-map
    /// values that are live across it.
    safepoints: HashMap<ir::Inst, SmallVec<[ir::Value; 4]>>,

    /// The set of values that are live across *any* safepoint in the function,
    /// i.e. the union of all the values in the `safepoints` map.
    live_across_any_safepoint: EntitySet<ir::Value>,
}

impl Default for LivenessAnalysis {
    fn default() -> Self {
        Self {
            omit_nulls: false,
            dfs: Default::default(),
            post_order: Default::default(),
            block_to_index: SecondaryMap::with_default(u32::MAX),
            predecessors: Default::default(),
            live_ins: Default::default(),
            live_outs: Default::default(),
            currently_live: Default::default(),
            dirty: Default::default(),
            scratch: Default::default(),
            sorted: Default::default(),
            safepoints: Default::default(),
            live_across_any_safepoint: Default::default(),
        }
    }
}

/// Whether `val`, which must not be an alias, is defined as the integer
/// constant zero, i.e. is a null reference on every path.
///
/// A null refers to no object, so a collection neither traces nor updates it
/// and the SSA value stays valid across safepoints. It needs no stack slot,
/// spill, reload or stack map entry.
///
/// This holds for the value only. A block parameter that receives a null on
/// some edge can hold a reference on another, so it is tracked as usual and
/// its slot must still be initialized with that null.
fn is_constant_null(func: &Function, val: ir::Value) -> bool {
    debug_assert!(!func.dfg.value_is_alias(val));
    let ir::ValueDef::Result(inst, 0) = func.dfg.value_def(val) else {
        return false;
    };
    matches!(
        func.dfg.insts[inst],
        ir::InstructionData::UnaryImm {
            opcode: ir::Opcode::Iconst,
            imm,
        } if imm.bits() == 0
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RecordSafepoints {
    Yes,
    No,
}

impl LivenessAnalysis {
    /// Clear and reset all internal state such that this analysis is ready for
    /// reuse with a new function.
    pub fn clear(&mut self) {
        let LivenessAnalysis {
            omit_nulls: _,
            dfs,
            post_order,
            block_to_index,
            predecessors,
            live_ins,
            live_outs,
            currently_live,
            dirty: _,
            scratch: _,
            sorted: _,
            safepoints,
            live_across_any_safepoint,
        } = self;
        // Offscript: keep the per-block sets' allocations for the next
        // function, unless one grew large (clearing costs its capacity).
        // Only the previous function's blocks' sets are in use; the rest
        // were cleared before.
        let used = post_order.len().min(live_ins.len());
        dfs.clear();
        post_order.clear();
        block_to_index.clear();
        predecessors.clear();
        for set in live_ins[..used].iter_mut().chain(live_outs[..used].iter_mut()) {
            if set.capacity() > 64 {
                *set = LiveSet::default();
            } else {
                set.clear();
            }
        }
        currently_live.reset(0);
        safepoints.clear();
        live_across_any_safepoint.clear();
    }

    /// Given that we've initialized `self.post_order`, reserve capacity for the
    /// various data structures we use during our analysis.
    fn reserve_capacity(&mut self, func: &Function) {
        let LivenessAnalysis {
            omit_nulls: _,
            dfs: _,
            post_order,
            block_to_index,
            predecessors,
            live_ins,
            live_outs,
            currently_live: _,
            dirty: _,
            scratch: _,
            sorted: _,
            safepoints: _,
            live_across_any_safepoint: _,
        } = self;

        block_to_index.resize(func.dfg.num_blocks());

        let capacity = post_order.len();
        predecessors.resize(capacity, Default::default());
        if live_ins.len() < capacity {
            live_ins.resize(capacity, Default::default());
            live_outs.resize(capacity, Default::default());
        }
    }

    fn initialize_block_to_index_map(&mut self) {
        for (block_index, block) in self.post_order.iter().enumerate() {
            self.block_to_index[*block] = u32::try_from(block_index).unwrap();
        }
    }

    fn initialize_predecessors_map(&mut self, func: &Function) {
        for (block_index, block) in self.post_order.iter().enumerate() {
            let block_index = u32::try_from(block_index).unwrap();
            for succ in func.block_successors(*block) {
                let succ_index = self.block_to_index[succ];
                debug_assert_ne!(succ_index, u32::MAX);
                let succ_index = usize::try_from(succ_index).unwrap();
                self.predecessors[succ_index].push(block_index);
            }
        }
    }

    /// Process a value's definition, removing it from the currently-live set.
    fn process_def(&mut self, func: &Function, val: ir::Value) {
        debug_assert!(!func.dfg.value_is_alias(val));
        if self.currently_live.remove(val) {
            log::trace!("liveness:   defining {val:?}, removing it from the live set");
        }
    }

    /// Record the live set of needs-stack-map values at the given safepoint.
    fn record_safepoint(&mut self, func: &Function, inst: Inst) {
        log::trace!(
            "liveness:   found safepoint: {inst:?}: {}",
            func.dfg.display_inst(inst)
        );
        log::trace!("liveness:     live set = {:?}", self.currently_live);

        self.currently_live.sorted_into(&mut self.sorted);
        // Keep order deterministic since we add stack map entries in this
        // order (sorted).
        let live = self.sorted.iter().copied().collect::<SmallVec<_>>();
        debug_assert!(live.iter().all(|v| !func.dfg.value_is_alias(*v)));

        self.live_across_any_safepoint.extend(live.iter().copied());
        self.safepoints.insert(inst, live);
    }

    /// Process a use of a needs-stack-map value, inserting it into the
    /// currently-live set unless it is a constant null.
    ///
    /// Every live set, and so every slot, spill, reload and stack map entry,
    /// derives from the values inserted here.
    fn process_use(&mut self, func: &Function, inst: Inst, val: Value) {
        debug_assert!(!func.dfg.value_is_alias(val));
        // A value that is already live needs no look at its definition.
        if self.omit_nulls && !self.currently_live.contains(val) && is_constant_null(func, val) {
            return;
        }
        if self.currently_live.insert(val) {
            log::trace!(
                "liveness:   found use of {val:?}, marking it live: {inst:?}: {}",
                func.dfg.display_inst(inst)
            );
        }
    }

    /// Process all the instructions in a block in reverse order.
    fn process_block(
        &mut self,
        func: &mut Function,
        stack_map_values: &EntitySet<ir::Value>,
        block_index: usize,
        record_safepoints: RecordSafepoints,
        non_safepoints: &EntitySet<Inst>,
        reference_limit: u32,
    ) {
        let block = self.post_order[block_index];
        log::trace!("liveness: traversing {block:?}");

        // Reset the currently-live set to this block's live-out set.
        self.currently_live.reset(func.dfg.num_values());
        for val in &self.live_outs[block_index] {
            self.currently_live.insert(*val);
        }

        // Now process this block's instructions, incrementally building its
        // live-in set inside the currently-live set.
        let mut option_inst = func.layout.last_inst(block);
        while let Some(inst) = option_inst {
            // 1. Process needs-stack-map block-call args. These are
            // uses that logically happen *after* the instruction --
            // this matters for `try_call` in particular which is also
            // a callsite (safepoint).
            for block_call in func.dfg.insts[inst]
                .branch_destination(&func.dfg.jump_tables, &func.dfg.exception_tables)
            {
                for val in block_call
                    .args(&func.dfg.value_lists)
                    .filter_map(|arg| arg.as_value())
                {
                    let val = func.dfg.resolve_aliases(val);
                    if stack_map_values.contains(val) {
                        self.process_use(func, inst, val);
                    }
                }
            }

            // 2. Process needs-stack-map defs.
            for val in func.dfg.inst_results(inst) {
                self.process_def(func, *val);
            }

            // 3. If this instruction is a safepoint and we've been
            // asked to record safepoints, then do so.
            let opcode = func.dfg.insts[inst].opcode();
            if record_safepoints == RecordSafepoints::Yes && opcode.is_safepoint() && !(non_safepoints.contains(inst) && self.currently_live.active <= reference_limit as usize) {
                self.record_safepoint(func, inst);
            }

            // 4. Process any other needs-stack-map uses.
            for val in func.dfg.inst_args(inst) {
                let val = func.dfg.resolve_aliases(*val);
                if stack_map_values.contains(val) {
                    self.process_use(func, inst, val);
                }
            }

            // We do not support GC refs as exception-context values
            // (Wasmtime uses its vmctx as the
            // exception-context). Reject this explicitly; this slot
            // is not handled by the analysis.
            if let Some(et) = func.dfg.insts[inst].exception_table() {
                for item in func.dfg.exception_tables[et].items() {
                    let ir::ExceptionTableItem::Context(ctx) = item else {
                        continue;
                    };
                    let ctx = func.dfg.resolve_aliases(ctx);
                    assert!(
                        !stack_map_values.contains(ctx),
                        "exception-table context {ctx:?} on {inst:?} must not be a \
                         needs-stack-map value"
                    );
                }
            }

            option_inst = func.layout.prev_inst(inst);
        }

        // After we've processed this block's instructions, remove its
        // parameters from the live set. This is part of step (1).
        for val in func.dfg.block_params(block) {
            self.process_def(func, *val);
        }
    }

    /// Run the liveness analysis on the given function.
    #[cfg(test)]
    pub fn run(&mut self, func: &mut Function, stack_map_values: &EntitySet<ir::Value>) {
        self.run_with_non_safepoints(func, stack_map_values, &EntitySet::new(), u32::MAX);
    }

    fn run_with_non_safepoints(&mut self, func: &mut Function, stack_map_values: &EntitySet<ir::Value>, non_safepoints: &EntitySet<Inst>, reference_limit: u32) {
        self.clear();
        self.post_order.extend(self.dfs.post_order_iter(func));
        self.reserve_capacity(func);
        self.initialize_block_to_index_map();
        self.initialize_predecessors_map(func);

        // Offscript: sweep the blocks in post-order, visiting only those
        // whose successors' live-in sets changed since their last visit,
        // until a sweep changes nothing. The least fixed point does not
        // depend on the order, so the live sets are the ones the upstream
        // LIFO worklist computes. That worklist re-propagated each loop's
        // values around the loop separately: in a 1 MB function with 10,623
        // blocks it took 1.6 M block visits; post-order sweeps converge in
        // about loop-nesting-depth + 2 passes.
        let blocks = self.post_order.len();
        self.dirty.clear();
        self.dirty.resize(blocks, true);
        let mut any = true;
        while any {
            any = false;
            for block_index in 0..blocks {
                if !self.dirty[block_index] {
                    continue;
                }
                self.dirty[block_index] = false;
                any = true;

                // Because our live sets grow monotonically, we just need to see if
                // the size changed to determine whether the whole set changed.
                let initial_live_in_len = self.live_ins[block_index].len();

                // The live-out set for a block is the union of the live-in sets of
                // its successors.
                for successor in func.block_successors(self.post_order[block_index]) {
                    let successor_index = self.block_to_index[successor];
                    debug_assert_ne!(successor_index, u32::MAX);
                    let successor_index = usize::try_from(successor_index).unwrap();
                    union_into(
                        &mut self.live_outs[block_index],
                        &self.live_ins[successor_index],
                        &mut self.scratch,
                    );
                }
                debug_assert!(
                    self.live_outs[block_index]
                        .iter()
                        .all(|v| !func.dfg.value_is_alias(*v))
                );

                // Process the block to compute its live-in set, but do not record
                // safepoints yet, as we haven't yet processed loop back edges (see
                // below).
                self.process_block(func, stack_map_values, block_index, RecordSafepoints::No, non_safepoints, reference_limit);

                // The live-in set for a block is the set of values that are still
                // live after the block's instructions have been processed.
                self.currently_live.sorted_into(&mut self.sorted);
                union_into(&mut self.live_ins[block_index], &self.sorted, &mut self.scratch);
                debug_assert!(
                    self.live_ins[block_index]
                        .iter()
                        .all(|v| !func.dfg.value_is_alias(*v))
                );

                // If the live-in set changed, then we need to revisit all this
                // block's predecessors.
                if self.live_ins[block_index].len() != initial_live_in_len {
                    for &predecessor in &self.predecessors[block_index] {
                        self.dirty[predecessor as usize] = true;
                    }
                }
            }
        }

        // Once we've reached a fixed-point, compute the actual live set for
        // each safepoint instruction in each block, backwards from the block's
        // live-out set.
        for block_index in 0..self.post_order.len() {
            self.process_block(func, stack_map_values, block_index, RecordSafepoints::Yes, non_safepoints, reference_limit);

            debug_assert_eq!(
                {
                    let mut live = LiveSet::new();
                    self.currently_live.sorted_into(&mut live);
                    live
                },
                self.live_ins[block_index],
                "when we recompute the live-in set for a block as part of \
                 computing live sets at each safepoint, we should get the same \
                 result we computed in the fixed-point"
            );
        }
    }
}

/// A mapping from each needs-stack-map value to its associated stack slot.
///
/// Internally maintains free lists for stack slots that won't be used again, so
/// that we can reuse them and minimize the number of stack slots we need to
/// allocate.
#[derive(Default)]
struct StackSlots {
    /// A mapping from each needs-stack-map value that is live across some
    /// safepoint to the stack slot that it resides within. Note that if a
    /// needs-stack-map value is never live across a safepoint, then we won't
    /// ever add it to this map, it can remain in a virtual register for the
    /// duration of its lifetime, and we won't replace all its uses with reloads
    /// and all that stuff.
    stack_slots: HashMap<ir::Value, ir::StackSlot>,

    /// A map from slot size to free stack slots that are not being used
    /// anymore. This allows us to reuse stack slots across multiple values
    /// helps cut down on the ultimate size of our stack frames.
    free_stack_slots: SlotSizeMap<SmallVec<[ir::StackSlot; 4]>>,
}

impl StackSlots {
    fn clear(&mut self) {
        let StackSlots {
            stack_slots,
            free_stack_slots,
        } = self;
        stack_slots.clear();
        free_stack_slots.clear();
    }

    fn get(&self, val: ir::Value) -> Option<ir::StackSlot> {
        self.stack_slots.get(&val).copied()
    }

    fn get_or_create_stack_slot(
        &mut self,
        dfg: &ir::DataFlowGraph,
        slots: &mut ir::StackSlots,
        val: ir::Value,
    ) -> ir::StackSlot {
        debug_assert!(!dfg.value_is_alias(val));
        *self.stack_slots.entry(val).or_insert_with(|| {
            log::trace!("rewriting:     {val:?} needs a stack slot");
            let ty = dfg.value_type(val);
            let size = ty.bytes();
            match self.free_stack_slots[SlotSize::unwrap_new(size)].pop() {
                Some(slot) => {
                    log::trace!("rewriting:       reusing free stack slot {slot:?} for {val:?}");
                    slot
                }
                None => {
                    debug_assert!(size.is_power_of_two());
                    let log2_size = size.ilog2();
                    let slot = slots.push(ir::StackSlotData::new(
                        ir::StackSlotKind::ExplicitSlot,
                        size,
                        log2_size.try_into().unwrap(),
                    ));
                    log::trace!("rewriting:       created new stack slot {slot:?} for {val:?}");
                    slot
                }
            }
        })
    }

    fn free_stack_slot(&mut self, size: SlotSize, slot: ir::StackSlot) {
        log::trace!("rewriting:     returning {slot:?} to the free list");
        self.free_stack_slots[size].push(slot);
    }
}

/// A pass to rewrite a function's instructions to spill and reload values that
/// are live across safepoints.
///
/// A single `SafepointSpiller` instance may be reused to rewrite many
/// functions, amortizing the cost of its internal allocations and avoiding
/// repeated `malloc` and `free` calls.
#[derive(Default)]
pub(super) struct SafepointSpiller {
    liveness: LivenessAnalysis,
    stack_slots: StackSlots,

    /// Optional embedder callback used to assign an alias region to the loads
    /// and stores emitted when spilling and reloading values that are live
    /// across safepoints.
    pub(super) make_alias_region: Option<
        Box<
            dyn Fn(&mut ir::AliasRegionSet, ir::Type, ir::StackSlot, u32) -> Option<ir::AliasRegion>
                + Send
                + Sync,
        >,
    >,
}

impl SafepointSpiller {
    pub(super) fn omit_nulls(&mut self, omit: bool) {
        self.liveness.omit_nulls = omit;
    }

    /// Clear and reset all internal state such that this pass is ready to run
    /// on a new function.
    pub fn clear(&mut self) {
        let SafepointSpiller {
            liveness,
            stack_slots,
            make_alias_region: _,
        } = self;
        liveness.clear();
        stack_slots.clear();
    }

    /// Identify needs-stack-map values that are live across safepoints, and
    /// rewrite the function's instructions to spill and reload them as
    /// necessary.
    #[cfg(test)]
    pub fn run(
        &mut self,
        func: &mut Function,
        stack_map_values: &EntitySet<ir::Value>,
        pointer_type: ir::Type,
    ) {
        self.run_with_non_safepoints(func, stack_map_values, pointer_type, &EntitySet::new(), u32::MAX);
    }

    pub fn run_with_non_safepoints(
        &mut self,
        func: &mut Function,
        stack_map_values: &EntitySet<ir::Value>,
        pointer_type: ir::Type,
        non_safepoints: &EntitySet<Inst>,
        reference_limit: u32,
    ) {
        log::trace!("values needing inclusion in stack maps: {stack_map_values:?}");
        log::trace!(
            "before inserting safepoint spills and reloads:\n{}",
            func.display()
        );

        self.clear();
        self.liveness.run_with_non_safepoints(func, stack_map_values, non_safepoints, reference_limit);
        self.rewrite(func, pointer_type);

        log::trace!(
            "after inserting safepoint spills and reloads:\n{}",
            func.display()
        );
    }

    /// Emit a `stack_addr` + `store` of `val` into `slot` at `pos`.
    fn emit_slot_store(
        &self,
        pos: &mut FuncCursor<'_>,
        val: ir::Value,
        slot: ir::StackSlot,
        pointer_type: ir::Type,
    ) -> Inst {
        let ty = pos.func.dfg.value_type(val);
        let mut flags = ir::MemFlagsData::trusted();
        flags.set_notrap();
        if let Some(make_alias_region) = &self.make_alias_region {
            if let Some(region) = make_alias_region(&mut pos.func.dfg.alias_regions, ty, slot, 0) {
                flags.set_alias_region(Some(region));
            }
        }
        let addr = pos.ins().stack_addr(pointer_type, slot, 0);
        pos.ins().store(flags, val, addr, 0)
    }

    /// Emit a `stack_addr` + `load` of type `ty` from `slot` at `pos`.
    fn emit_slot_load(
        &self,
        pos: &mut FuncCursor<'_>,
        ty: ir::Type,
        slot: ir::StackSlot,
        pointer_type: ir::Type,
    ) -> ir::Value {
        let mut flags = ir::MemFlagsData::trusted();
        flags.set_notrap();
        if let Some(make_alias_region) = &self.make_alias_region {
            if let Some(region) = make_alias_region(&mut pos.func.dfg.alias_regions, ty, slot, 0) {
                flags.set_alias_region(Some(region));
            }
        }
        let addr = pos.ins().stack_addr(pointer_type, slot, 0);
        pos.ins().load(ty, flags, addr, 0)
    }

    /// Offscript: move block parameters' spills onto the edges that change
    /// them.
    ///
    /// A block parameter that is live across a safepoint is stored to its
    /// slot at the head of its block, on every entry. Every use of it is a
    /// reload from that slot, including the use that passes it back around a
    /// loop, so on such an edge the head store writes the slot's own
    /// contents back. An interpreter's dispatch loop carries its state this
    /// way and paid one store, and one register or stack move, per value per
    /// dispatch.
    ///
    /// For each such parameter with at least one edge that passes a reload of
    /// its own slot, taken just before the branch, the store moves to the
    /// other edges (splitting those that leave a conditional branch) and the
    /// parameter, which then has no use left, is removed. The slot holds the
    /// parameter's value at every point where it did before: each entry edge
    /// either stores it or found it there.
    fn sink_param_spills(
        &mut self,
        func: &mut Function,
        pointer_type: ir::Type,
        spills: &[(ir::Block, ir::Value, ir::StackSlot, Inst)],
        param_used_directly: &EntitySet<ir::Value>,
    ) {
        if spills.is_empty() || !sink_param_spills_enabled() {
            return;
        }
        // Predecessor edges of the blocks concerned: (source, terminator,
        // destination index).
        let mut edges: HashMap<ir::Block, SmallVec<[(ir::Block, Inst, usize); 4]>> =
            HashMap::default();
        for (block, ..) in spills {
            edges.entry(*block).or_default();
        }
        for source in func.layout.blocks() {
            let Some(terminator) = func.layout.last_inst(source) else { continue };
            let dests = func.dfg.insts[terminator]
                .branch_destination(&func.dfg.jump_tables, &func.dfg.exception_tables);
            for (index, call) in dests.iter().enumerate() {
                if let Some(list) = edges.get_mut(&call.block(&func.dfg.value_lists)) {
                    list.push((source, terminator, index));
                }
            }
        }

        for &(block, param, slot, store) in spills {
            if param_used_directly.contains(param) {
                continue;
            }
            let Some(position) = func.dfg.block_params(block).iter().position(|p| *p == param)
            else {
                continue;
            };
            let list = edges[&block].clone();
            if list.is_empty() {
                continue;
            }
            // Per edge: the argument, and whether it is a reload of `slot`.
            let mut plan: SmallVec<[(ir::Value, bool); 4]> = SmallVec::new();
            let mut possible = true;
            let mut any_same = false;
            for &(_, terminator, index) in &list {
                let call = func.dfg.insts[terminator]
                    .branch_destination(&func.dfg.jump_tables, &func.dfg.exception_tables)[index];
                let Some(ir::BlockArg::Value(arg)) = call.args(&func.dfg.value_lists).nth(position)
                else {
                    possible = false;
                    break;
                };
                let arg = func.dfg.resolve_aliases(arg);
                let same = Self::reloads_slot_before(func, arg, slot, terminator);
                if !same
                    && !matches!(
                        func.dfg.insts[terminator].opcode(),
                        ir::Opcode::Jump | ir::Opcode::Brif
                    )
                {
                    possible = false;
                    break;
                }
                any_same |= same;
                plan.push((arg, same));
            }
            if !possible || !any_same {
                continue;
            }

            let list_len = list.len();
            for edge in 0..list_len {
                let (source, terminator, index) = edges[&block][edge];
                let (arg, same) = plan[edge];
                if same {
                    continue;
                }
                if func.dfg.insts[terminator].opcode() == ir::Opcode::Jump {
                    let mut pos = FuncCursor::new(func).at_inst(terminator);
                    self.emit_slot_store(&mut pos, arg, slot, pointer_type);
                } else {
                    // A conditional branch: the store belongs to this edge only.
                    let call = func.dfg.insts[terminator]
                        .branch_destination(&func.dfg.jump_tables, &func.dfg.exception_tables)
                        [index];
                    let args: SmallVec<[ir::BlockArg; 8]> =
                        call.args(&func.dfg.value_lists).collect();
                    let landing = func.dfg.make_block();
                    func.layout.insert_block_after(landing, source);
                    if func.layout.is_cold(block) {
                        func.layout.set_cold(landing);
                    }
                    let mut pos = FuncCursor::new(func).at_bottom(landing);
                    self.emit_slot_store(&mut pos, arg, slot, pointer_type);
                    let jump = pos.ins().jump(block, &args);
                    let new_call = ir::BlockCall::new(landing, [], &mut func.dfg.value_lists);
                    let dfg = &mut func.dfg;
                    dfg.insts[terminator]
                        .branch_destination_mut(&mut dfg.jump_tables, &mut dfg.exception_tables)
                        [index] = new_call;
                    edges.get_mut(&block).unwrap()[edge] = (landing, jump, 0);
                }
            }

            // Every use of the parameter was rewritten to a reload, so with
            // its store gone nothing names it: drop it and its arguments.
            func.layout.remove_inst(store);
            for edge in 0..list_len {
                let (_, terminator, index) = edges[&block][edge];
                let dfg = &mut func.dfg;
                let mut call = dfg.insts[terminator]
                    .branch_destination(&dfg.jump_tables, &dfg.exception_tables)[index];
                call.remove(position, &mut dfg.value_lists);
                dfg.insts[terminator]
                    .branch_destination_mut(&mut dfg.jump_tables, &mut dfg.exception_tables)
                    [index] = call;
            }
            func.dfg.remove_block_param(param);
        }
    }

    /// Whether `value` is a load of `slot` in `terminator`'s block with only
    /// other reloads between it and `terminator`.
    fn reloads_slot_before(
        func: &Function,
        value: ir::Value,
        slot: ir::StackSlot,
        terminator: Inst,
    ) -> bool {
        let ir::ValueDef::Result(load, 0) = func.dfg.value_def(value) else {
            return false;
        };
        let ir::InstructionData::Load { opcode: ir::Opcode::Load, arg, offset, .. } =
            func.dfg.insts[load]
        else {
            return false;
        };
        if i32::from(offset) != 0 {
            return false;
        }
        let ir::ValueDef::Result(addr, 0) = func.dfg.value_def(func.dfg.resolve_aliases(arg))
        else {
            return false;
        };
        match func.dfg.insts[addr] {
            ir::InstructionData::StackAddr {
                opcode: ir::Opcode::StackAddr,
                stack_slot,
                offset,
            } if stack_slot == slot && i32::from(offset) == 0 => {}
            _ => return false,
        }
        if func.layout.inst_block(load) != func.layout.inst_block(terminator) {
            return false;
        }
        let mut next = func.layout.next_inst(load);
        for _ in 0..256 {
            match next {
                Some(inst) if inst == terminator => return true,
                Some(inst) => {
                    if !matches!(
                        func.dfg.insts[inst].opcode(),
                        ir::Opcode::Load | ir::Opcode::StackAddr
                    ) {
                        return false;
                    }
                    next = func.layout.next_inst(inst);
                }
                None => return false,
            }
        }
        false
    }

    /// Add a stack map entry for each needs-stack-map value that is live across
    /// the given safepoint instruction.
    ///
    /// This will additionally assign stack slots to needs-stack-map values, if
    /// no such assignment has already been made.
    fn rewrite_safepoint(&mut self, func: &mut Function, inst: ir::Inst) {
        log::trace!(
            "rewriting:   found safepoint: {inst:?}: {}",
            func.dfg.display_inst(inst)
        );

        let live = self
            .liveness
            .safepoints
            .get(&inst)
            .expect("should only call `rewrite_safepoint` on safepoint instructions");

        for val in live {
            debug_assert!(!func.dfg.value_is_alias(*val));

            let slot = self.stack_slots.get(*val).unwrap();

            log::trace!(
                "rewriting:     adding stack map entry for {val:?} at {slot:?}: {}",
                func.dfg.display_inst(inst)
            );
            let ty = func.dfg.value_type(*val);
            func.dfg.append_user_stack_map_entry(
                inst,
                ir::UserStackMapEntry {
                    ty,
                    slot,
                    offset: 0,
                },
            );
        }
    }

    /// Rewrite the outgoing edges of a safepoint instruction that is
    /// also a branch (i.e. a `try_call` or `try_call_indirect`) such
    /// that any spilled needs-stack-map values passed as block-call
    /// arguments are reloaded *after* the safepoint. These uses
    /// logically occur after the call, not before, so we need to
    /// split edges to insert these reloads.
    fn rewrite_safepoint_edges(
        &mut self,
        func: &mut Function,
        block: ir::Block,
        inst: ir::Inst,
        pointer_type: ir::Type,
        landings: &mut HashMap<ir::Block, (ir::BlockCall, ir::Block)>,
    ) {
        let num_dests = func.dfg.insts[inst]
            .branch_destination(&func.dfg.jump_tables, &func.dfg.exception_tables)
            .len();
        let mut insert_after = block;

        for i in 0..num_dests {
            let block_call = func.dfg.insts[inst]
                .branch_destination(&func.dfg.jump_tables, &func.dfg.exception_tables)[i];
            let target = block_call.block(&func.dfg.value_lists);
            // Only split this edge if it passes some spilled value.
            let needs_reload = block_call.args(&func.dfg.value_lists).any(|arg| {
                arg.as_value().is_some_and(|val| {
                    let val = func.dfg.resolve_aliases(val);
                    self.liveness.live_across_any_safepoint.contains(val)
                })
            });
            if !needs_reload {
                continue;
            }

            // Wide catch edges can carry dozens of live GC locals across
            // hundreds of calls. Share the last reload sequence per target.
            // Slot identity suffices: a slot holds *this* caller's value after
            // the call and its type is fixed by the destination parameter.
            // Forward all other operands, including results and exceptions,
            // as landing parameters so they can differ between callers.
            let slot = |arg: ir::BlockArg| {
                arg.as_value()
                    .map(|v| func.dfg.resolve_aliases(v))
                    .and_then(|v| self.stack_slots.get(v))
            };
            // Avoid turning a wide scalar edge with very few references
            // into a second wide join. Keep forwarded operands inline.
            let wide = block_call.len(&func.dfg.value_lists) >= 8
                && self.liveness.predecessors[self.liveness.block_to_index[target] as usize].len()
                    > 1
                && block_call
                    .args(&func.dfg.value_lists)
                    .filter(|&arg| slot(arg).is_none())
                    .nth(4)
                    .is_none();
            if wide {
                if let Some(&(previous, landing)) = landings.get(&target) {
                    let mut forwarded: SmallVec<[_; 4]> = SmallVec::new();
                    let args = block_call.args(&func.dfg.value_lists);
                    let matches =
                        previous
                            .args(&func.dfg.value_lists)
                            .zip(args)
                            .all(|(old, arg)| {
                                let current = slot(arg);
                                if current.is_none() {
                                    forwarded.push(arg);
                                }
                                slot(old) == current
                            });
                    if matches {
                        let dfg = &mut func.dfg;
                        let call = ir::BlockCall::new(landing, forwarded, &mut dfg.value_lists);
                        dfg.insts[inst].branch_destination_mut(
                            &mut dfg.jump_tables,
                            &mut dfg.exception_tables,
                        )[i] = call;
                        continue;
                    }
                }
            }

            let args: SmallVec<[_; 8]> = block_call.args(&func.dfg.value_lists).collect();
            let landing = func.dfg.make_block();
            if wide {
                landings.insert(target, (block_call, landing));
            }
            func.layout.insert_block_after(landing, insert_after);
            if func.layout.is_cold(target) {
                func.layout.set_cold(landing);
            }
            insert_after = landing;
            log::trace!(
                "rewriting:     splitting edge {block:?} -> {target:?} with {landing:?} \
                 to reload values after {inst:?}"
            );

            let mut jump_args: SmallVec<[_; 8]> = SmallVec::new();
            let mut landing_args: SmallVec<[_; 8]> = SmallVec::new();
            for (j, arg) in args.iter().enumerate() {
                match *arg {
                    ir::BlockArg::Value(val) => {
                        let val = func.dfg.resolve_aliases(val);
                        let val = if self.liveness.live_across_any_safepoint.contains(val) {
                            let ty = func.dfg.value_type(val);
                            let slot = self.stack_slots.get(val).unwrap();
                            let mut pos = FuncCursor::new(func).at_bottom(landing);
                            self.emit_slot_load(&mut pos, ty, slot, pointer_type)
                        } else if wide {
                            let ty = func.dfg.value_type(val);
                            landing_args.push(*arg);
                            func.dfg.append_block_param(landing, ty)
                        } else {
                            val
                        };
                        jump_args.push(ir::BlockArg::Value(val));
                    }
                    ir::BlockArg::TryCallRet(_) | ir::BlockArg::TryCallExn(_) => {
                        let ty = func.dfg.value_type(func.dfg.block_params(target)[j]);
                        let param = func.dfg.append_block_param(landing, ty);
                        landing_args.push(*arg);
                        jump_args.push(ir::BlockArg::Value(param));
                    }
                }
            }

            let mut pos = FuncCursor::new(func).at_bottom(landing);
            pos.ins().jump(target, &jump_args);
            let new_block_call =
                ir::BlockCall::new(landing, landing_args, &mut func.dfg.value_lists);
            let dfg = &mut func.dfg;
            dfg.insts[inst]
                .branch_destination_mut(&mut dfg.jump_tables, &mut dfg.exception_tables)[i] =
                new_block_call;
        }
    }

    /// Rewrite the function's instructions to spill and reload values that are
    /// live across safepoints:
    ///
    /// 1. Definitions of needs-stack-map values that are live across some
    ///    safepoint need to be spilled to their assigned stack slot.
    ///
    /// 2. Instructions that are themselves safepoints must have stack map
    ///    entries added for the needs-stack-map values that are live across
    ///    them.
    ///
    /// 3. Uses of needs-stack-map values that have been spilled to a stack slot
    ///    need to be replaced with reloads from the slot.
    fn rewrite(&mut self, func: &mut Function, pointer_type: ir::Type) {
        // Offscript: without a value live across a safepoint, this pass
        // cannot emit any spills, reloads, stack-map entries or split edges.
        if self.liveness.live_across_any_safepoint.is_empty() {
            return;
        }

        let num_blocks = self.liveness.post_order.len();

        // Phase 1: Assign stack slots in post-order, preserving exact live-range
        // slot reuse before any IR mutation.
        // Only the stack-slot table changes here. Borrow it separately
        // so we can walk the DFG operands without copying them first.
        let dfg = &func.stencil.dfg;
        let slots = &mut func.stencil.sized_stack_slots;
        for block_index in 0..num_blocks {
            let block = self.liveness.post_order[block_index];
            for &val in &self.liveness.live_outs[block_index] {
                if self.liveness.live_across_any_safepoint.contains(val) {
                    self.stack_slots.get_or_create_stack_slot(dfg, slots, val);
                }
            }
            let mut option_inst = func.stencil.layout.last_inst(block);
            while let Some(inst) = option_inst {
                option_inst = func.stencil.layout.prev_inst(inst);
                for &val in dfg.inst_results(inst) {
                    if let Some(slot) = self.stack_slots.get(val) {
                        let size = SlotSize::try_from(dfg.value_type(val)).unwrap();
                        self.stack_slots.free_stack_slot(size, slot);
                    }
                }
                if let Some(live) = self.liveness.safepoints.get(&inst) {
                    for &val in live {
                        self.stack_slots.get_or_create_stack_slot(dfg, slots, val);
                    }
                }
                for val in dfg.inst_values(inst) {
                    let val = dfg.resolve_aliases(val);
                    if self.liveness.live_across_any_safepoint.contains(val) {
                        self.stack_slots.get_or_create_stack_slot(dfg, slots, val);
                    }
                }
            }
            for &val in dfg.block_params(block) {
                if let Some(slot) = self.stack_slots.get(val) {
                    let size = SlotSize::try_from(dfg.value_type(val)).unwrap();
                    self.stack_slots.free_stack_slot(size, slot);
                }
            }
        }

        let mut vals: SmallVec<[ir::Value; 8]> = SmallVec::new();
        // A hot safepoint uses the spill at the definition. Cold safepoints
        // can defer their spills if the rewrite proves that no reload can
        // precede them.
        let mut needs_def_spill = EntitySet::new();
        let mut block_safepoint_vals = vec![LiveSet::new(); num_blocks];
        let mut scratch = LiveSet::new();
        for (&inst, live) in &self.liveness.safepoints {
            let block = func.layout.inst_block(inst).unwrap();
            let index = self.liveness.block_to_index[block] as usize;
            union_into(&mut block_safepoint_vals[index], live, &mut scratch);
            if !func.layout.is_cold(block) {
                needs_def_spill.extend(live.iter().copied());
            }
        }

        // Phase 2: Compute which live-in values can have crossed a safepoint
        // since their definitions, including paths along loop backedges.
        // Live-ins exclude values defined in the current block. Live-outs
        // exclude values that die there, including operands of edge jumps.
        let mut relocated_in = vec![LiveSet::new(); num_blocks];
        let mut relocated_out = vec![LiveSet::new(); num_blocks];
        let mut edge_values = LiveSet::new();
        let mut outgoing = LiveSet::new();
        loop {
            let mut changed = false;
            for index in (0..num_blocks).rev() {
                let incoming = &mut relocated_in[index];
                let old_in_len = incoming.len();
                for &pred in &self.liveness.predecessors[index] {
                    let values = &relocated_out[pred as usize];
                    if values.is_empty() {
                        continue;
                    }
                    edge_values.clear();
                    edge_values.extend_from_slice(values);
                    intersect_with(&mut edge_values, &self.liveness.live_ins[index]);
                    union_into(incoming, &edge_values, &mut scratch);
                }

                outgoing.clear();
                outgoing.extend_from_slice(incoming);
                union_into(&mut outgoing, &block_safepoint_vals[index], &mut scratch);
                intersect_with(&mut outgoing, &self.liveness.live_outs[index]);
                // Each transfer is monotone. A length change is sufficient
                // to detect new values.
                changed |=
                    old_in_len != incoming.len() || outgoing.len() != relocated_out[index].len();
                core::mem::swap(&mut outgoing, &mut relocated_out[index]);
            }
            if !changed {
                break;
            }
        }

        // Phase 3: Forward RPO rewrite with per-block SSA value caching,
        // cold-merge phi placement, and deferred cold spill sinking.
        let mut cached_out: Vec<SmallVec<[(ir::Value, ir::Value); 8]>> =
            vec![SmallVec::new(); num_blocks];
        let mut landings = HashMap::default();
        let mut rpo_processed = vec![false; num_blocks];
        let mut cached: HashMap<ir::Value, ir::Value> = HashMap::default();
        let mut unique_preds: SmallVec<[u32; 4]> = SmallVec::new();
        let mut cold_merge_candidates: SmallVec<[(ir::Value, ir::Value, bool, bool); 8]> =
            SmallVec::new();
        let mut used_before_safepoint: EntitySet<ir::Value> = EntitySet::new();
        let mut def_spill_sites: Vec<(ir::Block, Option<ir::Inst>, ir::Value, ir::StackSlot)> =
            Vec::new();
        let mut cold_safepoint_spills: Vec<(ir::Inst, ir::Value, ir::StackSlot, ir::Value)> =
            Vec::new();
        let mut param_used_directly: EntitySet<ir::Value> = EntitySet::new();
        const COLD_MERGE_MAX: usize = 4;

        let lookup_cached =
            |list: &[(ir::Value, ir::Value)], key: ir::Value| -> Option<ir::Value> {
                list.binary_search_by_key(&key, |&(k, _)| k)
                    .ok()
                    .map(|idx| list[idx].1)
            };

        for po_idx in (0..num_blocks).rev() {
            let block = self.liveness.post_order[po_idx];
            let block_is_cold = func.layout.is_cold(block);
            cached.clear();

            // Deduplicate predecessor post-order indices.
            unique_preds.clear();
            for &p in &self.liveness.predecessors[po_idx] {
                if !unique_preds.contains(&p) {
                    unique_preds.push(p);
                }
            }
            let all_preds_visited =
                !unique_preds.is_empty() && unique_preds.iter().all(|&p| rpo_processed[p as usize]);

            // Check if this block is eligible for cold-merge phi placement:
            // non-cold block with all predecessors visited, all ending in Jump/Brif,
            // at least one non-cold pred, and at least one cold pred ending in Jump.
            let can_cold_merge = if !block_is_cold && all_preds_visited {
                let mut has_hot = false;
                let mut has_cold = false;
                let mut terms_ok = true;
                for &p in &unique_preds {
                    let pb = self.liveness.post_order[p as usize];
                    let Some(term) = func.layout.last_inst(pb) else {
                        terms_ok = false;
                        break;
                    };
                    let op = func.dfg.insts[term].opcode();
                    if func.layout.is_cold(pb) {
                        has_cold = true;
                        if op != ir::Opcode::Jump {
                            terms_ok = false;
                            break;
                        }
                    } else {
                        has_hot = true;
                        if !matches!(op, ir::Opcode::Jump | ir::Opcode::Brif) {
                            terms_ok = false;
                            break;
                        }
                    }
                }
                has_hot && has_cold && terms_ok
            } else {
                false
            };

            cold_merge_candidates.clear();
            for &v in &self.liveness.live_ins[po_idx] {
                if !self.liveness.live_across_any_safepoint.contains(v) {
                    continue;
                }
                // Case 1: Never relocated on any path from def(v) to entry(block).
                if relocated_in[po_idx].binary_search(&v).is_err() {
                    cached.insert(v, v);
                    continue;
                }
                if !all_preds_visited {
                    continue;
                }
                // Case 2a: All predecessors agree on the exact same cached SSA value.
                let first_val = lookup_cached(&cached_out[unique_preds[0] as usize], v);
                if let Some(c) = first_val {
                    if unique_preds[1..]
                        .iter()
                        .all(|&p| lookup_cached(&cached_out[p as usize], v) == Some(c))
                    {
                        cached.insert(v, c);
                        continue;
                    }
                }
                // Case 2b: Cold-only merge (all non-cold preds agree on `Some(c)`).
                if can_cold_merge {
                    let mut hot_val: Option<ir::Value> = None;
                    let mut hot_ok = true;
                    for &p in &unique_preds {
                        let pb = self.liveness.post_order[p as usize];
                        if func.layout.is_cold(pb) {
                            continue;
                        }
                        match lookup_cached(&cached_out[p as usize], v) {
                            Some(c) => match hot_val {
                                None => hot_val = Some(c),
                                Some(prev) if prev == c => {}
                                Some(_) => {
                                    hot_ok = false;
                                    break;
                                }
                            },
                            None => {
                                hot_ok = false;
                                break;
                            }
                        }
                    }
                    if hot_ok {
                        if let Some(c) = hot_val {
                            let cold_only = !needs_def_spill.contains(v);
                            cold_merge_candidates.push((v, c, cold_only, false));
                        }
                    }
                }
            }

            // Snapshot original block parameters BEFORE appending any cold-merge phis.
            vals.clear();
            vals.extend_from_slice(func.dfg.block_params(block));
            for &param in &vals {
                if self.liveness.live_across_any_safepoint.contains(param) {
                    let slot = self.stack_slots.get(param).unwrap();
                    if block_is_cold {
                        needs_def_spill.insert(param);
                    }
                    cached.insert(param, param);
                    def_spill_sites.push((block, None, param, slot));
                }
            }
            vals.clear();

            // Apply bounded cold-merge phis, prioritizing cold-only values (so
            // their hot def spills can be sunk) and values used directly in
            // `block` before its first safepoint.
            if !cold_merge_candidates.is_empty() {
                if cold_merge_candidates.len() > COLD_MERGE_MAX {
                    used_before_safepoint.clear();
                    let mut opt_inst = func.layout.first_inst(block);
                    while let Some(inst) = opt_inst {
                        for val in func.dfg.inst_values(inst) {
                            used_before_safepoint.insert(func.dfg.resolve_aliases(val));
                        }
                        if self.liveness.safepoints.contains_key(&inst) {
                            break;
                        }
                        opt_inst = func.layout.next_inst(inst);
                    }
                    for entry in &mut cold_merge_candidates {
                        entry.3 = used_before_safepoint.contains(entry.0);
                    }
                    cold_merge_candidates
                        .sort_by_key(|&(v, _, cold_only, used_here)| (!cold_only, !used_here, v));
                    cold_merge_candidates.truncate(COLD_MERGE_MAX);
                }

                for &(v, hot_c, _, _) in &cold_merge_candidates {
                    let ty = func.dfg.value_type(v);
                    let slot = self.stack_slots.get(v).unwrap();
                    let merged_param = func.dfg.append_block_param(block, ty);
                    if matches!(func.dfg.value_def(hot_c), ir::ValueDef::Param(..)) {
                        param_used_directly.insert(hot_c);
                    }
                    for &p in &unique_preds {
                        let pb = self.liveness.post_order[p as usize];
                        let term = func.layout.last_inst(pb).unwrap();
                        let arg_val = if !func.layout.is_cold(pb) {
                            hot_c
                        } else if let Some(cold_c) = lookup_cached(&cached_out[p as usize], v) {
                            if matches!(func.dfg.value_def(cold_c), ir::ValueDef::Param(..)) {
                                param_used_directly.insert(cold_c);
                            }
                            cold_c
                        } else {
                            if block_safepoint_vals[p as usize].binary_search(&v).is_err() {
                                needs_def_spill.insert(v);
                            }
                            let mut pos = FuncCursor::new(func).at_inst(term);
                            self.emit_slot_load(&mut pos, ty, slot, pointer_type)
                        };
                        let num_dests = func.dfg.insts[term]
                            .branch_destination(&func.dfg.jump_tables, &func.dfg.exception_tables)
                            .len();
                        for d in 0..num_dests {
                            let mut bc = func.dfg.insts[term].branch_destination(
                                &func.dfg.jump_tables,
                                &func.dfg.exception_tables,
                            )[d];
                            if bc.block(&func.dfg.value_lists) == block {
                                bc.append_argument(arg_val, &mut func.dfg.value_lists);
                                let dfg = &mut func.dfg;
                                dfg.insts[term].branch_destination_mut(
                                    &mut dfg.jump_tables,
                                    &mut dfg.exception_tables,
                                )[d] = bc;
                            }
                        }
                    }
                    cached.insert(v, merged_param);
                }
            }

            // Walk original instructions in `block` forward.
            let mut option_inst = func.layout.first_inst(block);
            while let Some(inst) = option_inst {
                option_inst = func.layout.next_inst(inst);
                let is_safepoint = self.liveness.safepoints.contains_key(&inst);

                // For a branching safepoint (`try_call`), split outgoing edges
                // first so edge args are reloaded *after* the call on the edge,
                // leaving only pre-call arguments in `inst_values(inst)`.
                if is_safepoint {
                    self.rewrite_safepoint_edges(func, block, inst, pointer_type, &mut landings);
                }

                // Rewrite operands of `inst` using cached SSA values where valid.
                vals.clear();
                // Only branches (including try_call) have operands outside
                // the plain argument slice, such as edge arguments.
                let branch = func.dfg.insts[inst].opcode().is_branch();
                if branch {
                    vals.extend(func.dfg.inst_values(inst));
                } else {
                    vals.extend_from_slice(func.dfg.inst_args(inst));
                }
                let mut replaced_any = false;
                for val in &mut vals {
                    let orig = func.dfg.resolve_aliases(*val);
                    if !self.liveness.live_across_any_safepoint.contains(orig) {
                        continue;
                    }
                    let cur = match cached.get(&orig).copied() {
                        Some(c) => {
                            if matches!(func.dfg.value_def(c), ir::ValueDef::Param(..)) {
                                param_used_directly.insert(c);
                            }
                            c
                        }
                        None => {
                            needs_def_spill.insert(orig);
                            let ty = func.dfg.value_type(orig);
                            let slot = self.stack_slots.get(orig).unwrap();
                            let mut pos = FuncCursor::new(func).at_inst(inst);
                            let reloaded = self.emit_slot_load(&mut pos, ty, slot, pointer_type);
                            cached.insert(orig, reloaded);
                            reloaded
                        }
                    };
                    if cur != *val {
                        *val = cur;
                        replaced_any = true;
                    }
                }
                if replaced_any {
                    if branch {
                        func.dfg.overwrite_inst_values(inst, vals.drain(..));
                    } else {
                        func.dfg.inst_args_mut(inst).copy_from_slice(&vals);
                    }
                }

                // Record stack map entries and invalidate live values at safepoint.
                if is_safepoint {
                    self.rewrite_safepoint(func, inst);
                    let live = &self.liveness.safepoints[&inst];
                    for &v in live {
                        if !needs_def_spill.contains(v) {
                            if let Some(cur_val) = cached.get(&v).copied() {
                                let slot = self.stack_slots.get(v).unwrap();
                                cold_safepoint_spills.push((inst, v, slot, cur_val));
                            } else {
                                needs_def_spill.insert(v);
                            }
                        }
                        cached.remove(&v);
                    }
                }

                // Record defs from this instruction's results.
                for &res in func.dfg.inst_results(inst) {
                    if self.liveness.live_across_any_safepoint.contains(res) {
                        let slot = self.stack_slots.get(res).unwrap();
                        if block_is_cold {
                            needs_def_spill.insert(res);
                        }
                        cached.insert(res, res);
                        def_spill_sites.push((block, Some(inst), res, slot));
                    }
                }
            }

            // Persist `cached_out[po_idx]` restricted to `live_outs[po_idx]` (sorted).
            let out = &mut cached_out[po_idx];
            for &v in &self.liveness.live_outs[po_idx] {
                if let Some(&c) = cached.get(&v) {
                    out.push((v, c));
                }
            }
            rpo_processed[po_idx] = true;
        }

        // Phase 4: Emit def spills for `needs_def_spill` values and sunk cold
        // spills right before each cold safepoint for cold-only values.
        let mut param_spills: Vec<(ir::Block, ir::Value, ir::StackSlot, Inst)> = Vec::new();
        for &(block, opt_inst, val, slot) in &def_spill_sites {
            if !needs_def_spill.contains(val) {
                continue;
            }
            match opt_inst {
                Some(inst) => {
                    let mut pos = FuncCursor::new(func).after_inst(inst);
                    self.emit_slot_store(&mut pos, val, slot, pointer_type);
                }
                None => {
                    let mut pos = FuncCursor::new(func).at_position(CursorPosition::Before(block));
                    pos.next_inst();
                    let store = self.emit_slot_store(&mut pos, val, slot, pointer_type);
                    param_spills.push((block, val, slot, store));
                }
            }
        }
        for &(safepoint_inst, val, slot, cur_val) in &cold_safepoint_spills {
            if needs_def_spill.contains(val) {
                continue;
            }
            let mut pos = FuncCursor::new(func).at_inst(safepoint_inst);
            self.emit_slot_store(&mut pos, cur_val, slot, pointer_type);
        }

        self.sink_param_spills(func, pointer_type, &param_spills, &param_used_directly);
    }
}

/// Offscript measurement switch: `OFFSCRIPT_SINK_PARAM_SPILLS=0` keeps
/// every block parameter's spill at the head of its block.
fn sink_param_spills_enabled() -> bool {
    #[cfg(feature = "std")]
    {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| std::env::var("OFFSCRIPT_SINK_PARAM_SPILLS").as_deref() != Ok("0"))
    }
    #[cfg(not(feature = "std"))]
    {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::string::ToString;
    use cranelift_codegen::ir::{BlockCall, ExceptionTableData};
    use cranelift_codegen::isa::{CallConv, TargetFrontendConfig};

    fn systemv_frontend_config() -> TargetFrontendConfig {
        TargetFrontendConfig {
            default_call_conv: CallConv::SystemV,
            pointer_width: target_lexicon::PointerWidth::U64,
            page_size_align_log2: 12,
        }
    }

    #[test]
    fn cold_safepoint_spills_and_reloads_only_on_the_cold_edge() {
        let mut sig = Signature::new(CallConv::SystemV);
        sig.params.push(AbiParam::new(ir::types::I32));
        sig.returns.push(AbiParam::new(ir::types::I32));
        let mut context = FunctionBuilderContext::new();
        let mut func = Function::with_name_signature(ir::UserFuncName::testcase("cold_gc"), sig);
        let mut builder = FunctionBuilder::new(&mut func, &mut context);

        let name = builder
            .func
            .declare_imported_user_function(ir::UserExternalName {
                namespace: 0,
                index: 0,
            });
        let signature = builder
            .func
            .import_signature(Signature::new(CallConv::SystemV));
        let collect = builder.import_function(ir::ExtFuncData {
            name: ir::ExternalName::user(name),
            signature,
            colocated: true,
            patchable: false,
        });

        let entry = builder.create_block();
        let cold = builder.create_block();
        let join = builder.create_block();
        builder.set_cold_block(cold);

        builder.switch_to_block(entry);
        builder.append_block_params_for_function_params(entry);
        let value = builder.block_params(entry)[0];
        builder.declare_value_needs_stack_map(value);
        let branch = builder.ins().brif(value, join, &[], cold, &[]);

        builder.switch_to_block(cold);
        let call = builder.ins().call(collect, &[]);
        let jump = builder.ins().jump(join, &[]);

        builder.switch_to_block(join);
        let sum = builder.ins().iadd(value, value);
        builder.ins().return_(&[sum]);
        builder.seal_all_blocks();
        builder.finalize(systemv_frontend_config());

        let opcode = |inst| func.dfg.insts[inst].opcode();
        assert_eq!(func.layout.block_insts(entry).count(), 1);
        assert_eq!(func.layout.block_insts(join).count(), 2);
        let store = func.layout.prev_inst(call).unwrap();
        assert_eq!(opcode(store), ir::Opcode::Store);
        assert_eq!(func.dfg.inst_args(store)[0], value);
        let load = func.layout.prev_inst(jump).unwrap();
        assert_eq!(opcode(load), ir::Opcode::Load);
        let stack_map = func.dfg.user_stack_map_entries(call).unwrap();
        assert_eq!(stack_map.len(), 1);
        for &(inst, index) in &[(store, 1), (load, 0)] {
            let address = func.dfg.inst_args(inst)[index];
            let address = func.dfg.value_def(address).unwrap_inst();
            assert_eq!(
                func.dfg.insts[address].stack_slot(),
                Some(stack_map[0].slot)
            );
        }

        let edge_value = |inst| {
            func.dfg.insts[inst]
                .branch_destination(&func.dfg.jump_tables, &func.dfg.exception_tables)[0]
                .args(&func.dfg.value_lists)
                .next()
                .unwrap()
                .as_value()
                .unwrap()
        };
        assert_eq!(edge_value(branch), value);
        assert_eq!(edge_value(jump), func.dfg.first_result(load));
        let joined = func.dfg.block_params(join)[0];
        let add = func.dfg.value_def(sum).unwrap_inst();
        assert_eq!(func.dfg.inst_args(add), &[joined, joined]);
    }

    /// The data operands of the stores in `block`, in order.
    fn stored_values(func: &Function, block: ir::Block) -> Vec<ir::Value> {
        func.layout
            .block_insts(block)
            .filter(|inst| func.dfg.insts[*inst].opcode() == ir::Opcode::Store)
            .map(|inst| func.dfg.inst_args(inst)[0])
            .collect()
    }

    #[test]
    fn constant_null_live_across_safepoint_stays_in_ssa() {
        let mut sig = Signature::new(CallConv::SystemV);
        sig.params.push(AbiParam::new(ir::types::I32));
        let mut fn_ctx = FunctionBuilderContext::new();
        let mut func = Function::with_name_signature(ir::UserFuncName::testcase("null"), sig);
        let mut builder = FunctionBuilder::new(&mut func, &mut fn_ctx);
        builder.omit_nulls_from_stack_maps();
        let collect = import_func(&mut builder, None, None);
        let consume = import_func(&mut builder, Some(ir::types::I32), None);

        // block0(reference):
        //   null = iconst 0
        //   call collect()          ;; reference and null are live
        //   call consume(reference) ;; only null is live
        //   call consume(null)
        let block0 = builder.create_block();
        builder.append_block_params_for_function_params(block0);
        builder.switch_to_block(block0);
        let reference = builder.block_params(block0)[0];
        builder.declare_value_needs_stack_map(reference);
        let null = builder.ins().iconst(ir::types::I32, 0);
        builder.declare_value_needs_stack_map(null);
        let safepoint = builder.ins().call(collect, &[]);
        let consume_reference = builder.ins().call(consume, &[reference]);
        let consume_null = builder.ins().call(consume, &[null]);
        builder.ins().return_(&[]);
        builder.seal_all_blocks();
        builder.finalize(systemv_frontend_config());

        assert_eq!(func.sized_stack_slots.len(), 1);
        assert_eq!(stored_values(&func, block0), [reference]);
        let stack_map = func.dfg.user_stack_map_entries(safepoint).unwrap();
        assert_eq!(stack_map.len(), 1);
        assert!(func.dfg.user_stack_map_entries(consume_reference).is_none());
        // The non-null reference may have moved; the null cannot have.
        assert_ne!(func.dfg.inst_args(consume_reference)[0], reference);
        assert_eq!(func.dfg.inst_args(consume_null)[0], null);
    }

    #[test]
    fn constant_null_variable_aliased_in_loop_stays_in_ssa() {
        let mut sig = Signature::new(CallConv::SystemV);
        sig.params.push(AbiParam::new(ir::types::I32));
        let mut fn_ctx = FunctionBuilderContext::new();
        let mut func = Function::with_name_signature(ir::UserFuncName::testcase("null"), sig);
        let mut builder = FunctionBuilder::new(&mut func, &mut fn_ctx);
        builder.omit_nulls_from_stack_maps();
        let collect = import_func(&mut builder, None, None);
        let consume = import_func(&mut builder, Some(ir::types::I32), None);
        let var = builder.declare_var(ir::types::I32);
        builder.declare_var_needs_stack_map(var);

        // The loop is sealed after its back edge exists, so the variable is
        // first a parameter of `head`, then an alias of `null`.
        let entry = builder.create_block();
        let head = builder.create_block();
        let exit = builder.create_block();
        builder.append_block_params_for_function_params(entry);
        builder.switch_to_block(entry);
        let again = builder.block_params(entry)[0];
        let null = builder.ins().iconst(ir::types::I32, 0);
        builder.def_var(var, null);
        builder.ins().jump(head, &[]);
        builder.switch_to_block(head);
        let used = builder.use_var(var);
        let safepoint = builder.ins().call(collect, &[]);
        let consume_null = builder.ins().call(consume, &[used]);
        builder.ins().brif(again, head, &[], exit, &[]);
        builder.switch_to_block(exit);
        builder.ins().return_(&[]);
        builder.seal_all_blocks();
        builder.finalize(systemv_frontend_config());

        assert_ne!(used, null);
        assert_eq!(func.dfg.resolve_aliases(used), null);
        assert!(func.sized_stack_slots.is_empty());
        assert!(func.dfg.user_stack_map_entries(safepoint).is_none());
        let arg = func.dfg.inst_args(consume_null)[0];
        assert_eq!(func.dfg.resolve_aliases(arg), null);
    }

    #[test]
    fn merge_of_constant_null_and_reference_is_spilled() {
        let mut sig = Signature::new(CallConv::SystemV);
        sig.params.push(AbiParam::new(ir::types::I32));
        sig.params.push(AbiParam::new(ir::types::I32));
        let mut fn_ctx = FunctionBuilderContext::new();
        let mut func = Function::with_name_signature(ir::UserFuncName::testcase("null"), sig);
        let mut builder = FunctionBuilder::new(&mut func, &mut fn_ctx);
        builder.omit_nulls_from_stack_maps();
        let collect = import_func(&mut builder, None, None);
        let consume = import_func(&mut builder, Some(ir::types::I32), None);
        let var = builder.declare_var(ir::types::I32);
        builder.declare_var_needs_stack_map(var);

        let entry = builder.create_block();
        let assign = builder.create_block();
        let join = builder.create_block();
        builder.append_block_params_for_function_params(entry);
        builder.switch_to_block(entry);
        let condition = builder.block_params(entry)[0];
        let reference = builder.block_params(entry)[1];
        let null = builder.ins().iconst(ir::types::I32, 0);
        builder.def_var(var, null);
        builder.ins().brif(condition, assign, &[], join, &[]);
        builder.switch_to_block(assign);
        builder.def_var(var, reference);
        builder.ins().jump(join, &[]);
        builder.switch_to_block(join);
        let merged = builder.use_var(var);
        let safepoint = builder.ins().call(collect, &[]);
        let consume_merged = builder.ins().call(consume, &[merged]);
        builder.ins().return_(&[]);
        builder.seal_all_blocks();
        builder.finalize(systemv_frontend_config());

        assert_eq!(func.dfg.block_params(join), &[merged]);
        assert_eq!(func.sized_stack_slots.len(), 1);
        assert!(stored_values(&func, entry).is_empty());
        assert_eq!(stored_values(&func, join), [merged]);
        let stack_map = func.dfg.user_stack_map_entries(safepoint).unwrap();
        assert_eq!(stack_map.len(), 1);
        let reload = func.dfg.inst_args(consume_merged)[0];
        let reload = func.dfg.value_def(reload).unwrap_inst();
        assert_eq!(func.dfg.insts[reload].opcode(), ir::Opcode::Load);
    }

    #[test]
    fn constant_null_entering_spilled_loop_param_is_stored_on_the_edge() {
        let mut sig = Signature::new(CallConv::SystemV);
        sig.params.push(AbiParam::new(ir::types::I32));
        let mut fn_ctx = FunctionBuilderContext::new();
        let mut func = Function::with_name_signature(ir::UserFuncName::testcase("null"), sig);
        let mut builder = FunctionBuilder::new(&mut func, &mut fn_ctx);
        builder.omit_nulls_from_stack_maps();
        let collect = import_func(&mut builder, None, None);

        // The collector reads the parameter's slot, so removing the null's
        // own spill must not leave that slot uninitialized.
        let entry = builder.create_block();
        let head = builder.create_block();
        let exit = builder.create_block();
        builder.append_block_params_for_function_params(entry);
        builder.switch_to_block(entry);
        let again = builder.block_params(entry)[0];
        let null = builder.ins().iconst(ir::types::I32, 0);
        builder.declare_value_needs_stack_map(null);
        builder.ins().jump(head, &[null.into()]);
        builder.switch_to_block(head);
        let state = builder.append_block_param(head, ir::types::I32);
        builder.declare_value_needs_stack_map(state);
        let safepoint = builder.ins().call(collect, &[]);
        builder.ins().brif(again, head, &[state.into()], exit, &[]);
        builder.switch_to_block(exit);
        builder.ins().return_(&[]);
        builder.seal_all_blocks();
        builder.finalize(systemv_frontend_config());

        assert_eq!(func.sized_stack_slots.len(), 1);
        assert_eq!(stored_values(&func, entry), [null]);
        assert!(stored_values(&func, head).is_empty());
        assert!(func.dfg.block_params(head).is_empty());
        let stack_map = func.dfg.user_stack_map_entries(safepoint).unwrap();
        assert_eq!(stack_map.len(), 1);
    }

    #[test]
    fn needs_stack_map_and_loop() {
        let mut sig = Signature::new(CallConv::SystemV);
        sig.params.push(AbiParam::new(ir::types::I32));
        sig.params.push(AbiParam::new(ir::types::I32));

        let mut fn_ctx = FunctionBuilderContext::new();
        let mut func = Function::with_name_signature(ir::UserFuncName::testcase("sample"), sig);
        let mut builder = FunctionBuilder::new(&mut func, &mut fn_ctx);

        let name = builder
            .func
            .declare_imported_user_function(ir::UserExternalName {
                namespace: 0,
                index: 0,
            });
        let mut sig = Signature::new(CallConv::SystemV);
        sig.params.push(AbiParam::new(ir::types::I32));
        let signature = builder.func.import_signature(sig);
        let func_ref = builder.import_function(ir::ExtFuncData {
            name: ir::ExternalName::user(name),
            signature,
            colocated: true,
            patchable: false,
        });

        // Here the value `v1` is technically not live but our single-pass liveness
        // analysis treats every branch argument to a block as live to avoid
        // needing to do a fixed-point loop.
        //
        //     block0(v0, v1):
        //       call $foo(v0)
        //       jump block0(v0, v1)
        let block0 = builder.create_block();
        builder.append_block_params_for_function_params(block0);
        let a = builder.func.dfg.block_params(block0)[0];
        let b = builder.func.dfg.block_params(block0)[1];
        builder.declare_value_needs_stack_map(a);
        builder.declare_value_needs_stack_map(b);
        builder.switch_to_block(block0);
        builder.ins().call(func_ref, &[a]);
        builder.ins().jump(block0, &[a.into(), b.into()]);
        builder.seal_all_blocks();
        builder.finalize(systemv_frontend_config());

        assert_eq_output!(
            func.display().to_string(),
            r#"
function %sample(i32, i32) system_v {
    ss0 = explicit_slot 4, align = 4
    ss1 = explicit_slot 4, align = 4
    sig0 = (i32) system_v
    fn0 = colocated u0:0 sig0

block0(v0: i32):
    v7 = stack_addr.i64 ss1
    v6 = stack_addr.i64 ss0
    store notrap aligned v0, v6
    call fn0(v0), stack_map=[i32 @ ss0+0, i32 @ ss1+0]
    v2 = stack_addr.i64 ss0
    v3 = load.i32 notrap aligned v2
    v4 = stack_addr.i64 ss1
    v5 = load.i32 notrap aligned v4
    jump block0(v3)
}
            "#
        );
    }

    #[test]
    fn needs_stack_map_simple() {
        let _ = env_logger::try_init();

        let sig = Signature::new(CallConv::SystemV);

        let mut fn_ctx = FunctionBuilderContext::new();
        let mut func = Function::with_name_signature(ir::UserFuncName::testcase("sample"), sig);
        let mut builder = FunctionBuilder::new(&mut func, &mut fn_ctx);

        let name = builder
            .func
            .declare_imported_user_function(ir::UserExternalName {
                namespace: 0,
                index: 0,
            });
        let mut sig = Signature::new(CallConv::SystemV);
        sig.params.push(AbiParam::new(ir::types::I32));
        let signature = builder.func.import_signature(sig);
        let func_ref = builder.import_function(ir::ExtFuncData {
            name: ir::ExternalName::user(name),
            signature,
            colocated: true,
            patchable: false,
        });

        // At each `call` we are losing one more value as no longer live, so
        // each stack map should be one smaller than the last. `v3` is never
        // live across a safepoint, so should never appear in a stack map. Note
        // that a value that is an argument to the call, but is not live after
        // the call, should not appear in the stack map. This is why `v0`
        // appears in the first call's stack map, but not the second call's
        // stack map.
        //
        //     block0:
        //       v0 = needs stack map
        //       v1 = needs stack map
        //       v2 = needs stack map
        //       v3 = needs stack map
        //       call $foo(v3)
        //       call $foo(v0)
        //       call $foo(v1)
        //       call $foo(v2)
        //       return
        let block0 = builder.create_block();
        builder.append_block_params_for_function_params(block0);
        builder.switch_to_block(block0);
        let v0 = builder.ins().iconst(ir::types::I32, 0);
        builder.declare_value_needs_stack_map(v0);
        let v1 = builder.ins().iconst(ir::types::I32, 1);
        builder.declare_value_needs_stack_map(v1);
        let v2 = builder.ins().iconst(ir::types::I32, 2);
        builder.declare_value_needs_stack_map(v2);
        let v3 = builder.ins().iconst(ir::types::I32, 3);
        builder.declare_value_needs_stack_map(v3);
        builder.ins().call(func_ref, &[v3]);
        builder.ins().call(func_ref, &[v0]);
        builder.ins().call(func_ref, &[v1]);
        builder.ins().call(func_ref, &[v2]);
        builder.ins().return_(&[]);
        builder.seal_all_blocks();
        builder.finalize(systemv_frontend_config());

        assert_eq_output!(
            func.display().to_string(),
            r#"
function %sample() system_v {
    ss0 = explicit_slot 4, align = 4
    ss1 = explicit_slot 4, align = 4
    ss2 = explicit_slot 4, align = 4
    sig0 = (i32) system_v
    fn0 = colocated u0:0 sig0

block0:
    v0 = iconst.i32 0
    v10 = stack_addr.i64 ss2
    store notrap aligned v0, v10  ; v0 = 0
    v1 = iconst.i32 1
    v11 = stack_addr.i64 ss1
    store notrap aligned v1, v11  ; v1 = 1
    v2 = iconst.i32 2
    v12 = stack_addr.i64 ss0
    store notrap aligned v2, v12  ; v2 = 2
    v3 = iconst.i32 3
    call fn0(v3), stack_map=[i32 @ ss2+0, i32 @ ss1+0, i32 @ ss0+0]  ; v3 = 3
    v4 = stack_addr.i64 ss2
    v5 = load.i32 notrap aligned v4
    call fn0(v5), stack_map=[i32 @ ss1+0, i32 @ ss0+0]
    v6 = stack_addr.i64 ss1
    v7 = load.i32 notrap aligned v6
    call fn0(v7), stack_map=[i32 @ ss0+0]
    v8 = stack_addr.i64 ss0
    v9 = load.i32 notrap aligned v8
    call fn0(v9)
    return
}
            "#
        );
    }

    #[test]
    fn needs_stack_map_and_post_order_early_return() {
        let mut sig = Signature::new(CallConv::SystemV);
        sig.params.push(AbiParam::new(ir::types::I32));

        let mut fn_ctx = FunctionBuilderContext::new();
        let mut func = Function::with_name_signature(ir::UserFuncName::testcase("sample"), sig);
        let mut builder = FunctionBuilder::new(&mut func, &mut fn_ctx);

        let name = builder
            .func
            .declare_imported_user_function(ir::UserExternalName {
                namespace: 0,
                index: 0,
            });
        let signature = builder
            .func
            .import_signature(Signature::new(CallConv::SystemV));
        let func_ref = builder.import_function(ir::ExtFuncData {
            name: ir::ExternalName::user(name),
            signature,
            colocated: true,
            patchable: false,
        });

        // Here we rely on the post-order to make sure that we never visit block
        // 4 and add `v1` to our live set, then visit block 2 and add `v1` to
        // its stack map even though `v1` is not in scope. Thanksfully, that
        // sequence is impossible because it would be an invalid post-order
        // traversal. The only valid post-order traversals are [3, 1, 2, 0] and
        // [2, 3, 1, 0].
        //
        //     block0(v0):
        //       brif v0, block1, block2
        //
        //     block1:
        //       <stuff>
        //       v1 = get some gc ref
        //       jump block3
        //
        //     block2:
        //       call $needs_safepoint_accidentally
        //       return
        //
        //     block3:
        //       stuff keeping v1 live
        //       return
        let block0 = builder.create_block();
        let block1 = builder.create_block();
        let block2 = builder.create_block();
        let block3 = builder.create_block();
        builder.append_block_params_for_function_params(block0);

        builder.switch_to_block(block0);
        let v0 = builder.func.dfg.block_params(block0)[0];
        builder.ins().brif(v0, block1, &[], block2, &[]);

        builder.switch_to_block(block1);
        let v1 = builder.ins().iconst(ir::types::I64, 0x12345678);
        builder.declare_value_needs_stack_map(v1);
        builder.ins().jump(block3, &[]);

        builder.switch_to_block(block2);
        builder.ins().call(func_ref, &[]);
        builder.ins().return_(&[]);

        builder.switch_to_block(block3);
        // NB: Our simplistic liveness analysis conservatively treats any use of
        // a value as keeping it live, regardless if the use has side effects or
        // is otherwise itself live, so an `iadd_imm` suffices to keep `v1` live
        // here.
        builder.ins().iadd_imm_s(v1, 0);
        builder.ins().return_(&[]);

        builder.seal_all_blocks();
        builder.finalize(systemv_frontend_config());

        assert_eq_output!(
            func.display().to_string(),
            r#"
function %sample(i32) system_v {
    sig0 = () system_v
    fn0 = colocated u0:0 sig0

block0(v0: i32):
    brif v0, block1, block2

block1:
    v1 = iconst.i64 0x1234_5678
    jump block3

block2:
    call fn0()
    return

block3:
    v2 = iconst.i64 0
    v3 = iadd.i64 v1, v2  ; v1 = 0x1234_5678, v2 = 0
    return
}
            "#
        );
    }

    #[test]
    fn needs_stack_map_conditional_branches_and_liveness() {
        let mut sig = Signature::new(CallConv::SystemV);
        sig.params.push(AbiParam::new(ir::types::I32));

        let mut fn_ctx = FunctionBuilderContext::new();
        let mut func = Function::with_name_signature(ir::UserFuncName::testcase("sample"), sig);
        let mut builder = FunctionBuilder::new(&mut func, &mut fn_ctx);

        let name = builder
            .func
            .declare_imported_user_function(ir::UserExternalName {
                namespace: 0,
                index: 0,
            });
        let signature = builder
            .func
            .import_signature(Signature::new(CallConv::SystemV));
        let func_ref = builder.import_function(ir::ExtFuncData {
            name: ir::ExternalName::user(name),
            signature,
            colocated: true,
            patchable: false,
        });

        // We should not have a stack map entry for `v1` in block 1 because it
        // is not live across the call.
        //
        //     block0(v0):
        //       v1 = needs stack map
        //       brif v0, block1, block2
        //
        //     block1:
        //       call $foo()
        //       return
        //
        //     block2:
        //       keep v1 alive
        //       return
        let block0 = builder.create_block();
        let block1 = builder.create_block();
        let block2 = builder.create_block();
        builder.append_block_params_for_function_params(block0);

        builder.switch_to_block(block0);
        let v0 = builder.func.dfg.block_params(block0)[0];
        let v1 = builder.ins().iconst(ir::types::I64, 0x12345678);
        builder.declare_value_needs_stack_map(v1);
        builder.ins().brif(v0, block1, &[], block2, &[]);

        builder.switch_to_block(block1);
        builder.ins().call(func_ref, &[]);
        builder.ins().return_(&[]);

        builder.switch_to_block(block2);
        // NB: Our simplistic liveness analysis conservatively treats any use of
        // a value as keeping it live, regardless if the use has side effects or
        // is otherwise itself live, so an `iadd_imm` suffices to keep `v1` live
        // here.
        builder.ins().iadd_imm_s(v1, 0);
        builder.ins().return_(&[]);

        builder.seal_all_blocks();
        builder.finalize(systemv_frontend_config());

        assert_eq_output!(
            func.display().to_string(),
            r#"
function %sample(i32) system_v {
    sig0 = () system_v
    fn0 = colocated u0:0 sig0

block0(v0: i32):
    v1 = iconst.i64 0x1234_5678
    brif v0, block1, block2

block1:
    call fn0()
    return

block2:
    v2 = iconst.i64 0
    v3 = iadd.i64 v1, v2  ; v1 = 0x1234_5678, v2 = 0
    return
}
            "#
        );

        // Now do the same test but with block 1 and 2 swapped so that we
        // exercise what we are trying to exercise, regardless of which
        // post-order traversal we happen to take.
        func.clear();
        fn_ctx.clear();

        let mut sig = Signature::new(CallConv::SystemV);
        sig.params.push(AbiParam::new(ir::types::I32));

        func.signature = sig;
        let mut builder = FunctionBuilder::new(&mut func, &mut fn_ctx);

        let name = builder
            .func
            .declare_imported_user_function(ir::UserExternalName {
                namespace: 0,
                index: 0,
            });
        let signature = builder
            .func
            .import_signature(Signature::new(CallConv::SystemV));
        let func_ref = builder.import_function(ir::ExtFuncData {
            name: ir::ExternalName::user(name),
            signature,
            colocated: true,
            patchable: false,
        });

        let block0 = builder.create_block();
        let block1 = builder.create_block();
        let block2 = builder.create_block();
        builder.append_block_params_for_function_params(block0);

        builder.switch_to_block(block0);
        let v0 = builder.func.dfg.block_params(block0)[0];
        let v1 = builder.ins().iconst(ir::types::I64, 0x12345678);
        builder.declare_value_needs_stack_map(v1);
        builder.ins().brif(v0, block1, &[], block2, &[]);

        builder.switch_to_block(block1);
        builder.ins().iadd_imm_s(v1, 0);
        builder.ins().return_(&[]);

        builder.switch_to_block(block2);
        builder.ins().call(func_ref, &[]);
        builder.ins().return_(&[]);

        builder.seal_all_blocks();
        builder.finalize(systemv_frontend_config());

        assert_eq_output!(
            func.display().to_string(),
            r#"
function u0:0(i32) system_v {
    sig0 = () system_v
    fn0 = colocated u0:0 sig0

block0(v0: i32):
    v1 = iconst.i64 0x1234_5678
    brif v0, block1, block2

block1:
    v2 = iconst.i64 0
    v3 = iadd.i64 v1, v2  ; v1 = 0x1234_5678, v2 = 0
    return

block2:
    call fn0()
    return
}
            "#
        );
    }

    #[test]
    fn needs_stack_map_and_tail_calls() {
        let mut sig = Signature::new(CallConv::SystemV);
        sig.params.push(AbiParam::new(ir::types::I32));

        let mut fn_ctx = FunctionBuilderContext::new();
        let mut func = Function::with_name_signature(ir::UserFuncName::testcase("sample"), sig);
        let mut builder = FunctionBuilder::new(&mut func, &mut fn_ctx);

        let name = builder
            .func
            .declare_imported_user_function(ir::UserExternalName {
                namespace: 0,
                index: 0,
            });
        let signature = builder
            .func
            .import_signature(Signature::new(CallConv::SystemV));
        let func_ref = builder.import_function(ir::ExtFuncData {
            name: ir::ExternalName::user(name),
            signature,
            colocated: true,
            patchable: false,
        });

        // Depending on which post-order traversal we take, we might consider
        // `v1` live inside `block1`. But nothing is live after a tail call so
        // we shouldn't spill `v1` either way here.
        //
        //     block0(v0):
        //       v1 = needs stack map
        //       brif v0, block1, block2
        //
        //     block1:
        //       return_call $foo()
        //
        //     block2:
        //       keep v1 alive
        //       return
        let block0 = builder.create_block();
        let block1 = builder.create_block();
        let block2 = builder.create_block();
        builder.append_block_params_for_function_params(block0);

        builder.switch_to_block(block0);
        let v0 = builder.func.dfg.block_params(block0)[0];
        let v1 = builder.ins().iconst(ir::types::I64, 0x12345678);
        builder.declare_value_needs_stack_map(v1);
        builder.ins().brif(v0, block1, &[], block2, &[]);

        builder.switch_to_block(block1);
        builder.ins().return_call(func_ref, &[]);

        builder.switch_to_block(block2);
        // NB: Our simplistic liveness analysis conservatively treats any use of
        // a value as keeping it live, regardless if the use has side effects or
        // is otherwise itself live, so an `iadd_imm` suffices to keep `v1` live
        // here.
        builder.ins().iadd_imm_s(v1, 0);
        builder.ins().return_(&[]);

        builder.seal_all_blocks();
        builder.finalize(systemv_frontend_config());

        assert_eq_output!(
            func.display().to_string(),
            r#"
function %sample(i32) system_v {
    sig0 = () system_v
    fn0 = colocated u0:0 sig0

block0(v0: i32):
    v1 = iconst.i64 0x1234_5678
    brif v0, block1, block2

block1:
    return_call fn0()

block2:
    v2 = iconst.i64 0
    v3 = iadd.i64 v1, v2  ; v1 = 0x1234_5678, v2 = 0
    return
}
            "#
        );

        // Do the same test but with block 1 and 2 swapped so that we exercise
        // what we are trying to exercise, regardless of which post-order
        // traversal we happen to take.
        func.clear();
        fn_ctx.clear();

        let mut sig = Signature::new(CallConv::SystemV);
        sig.params.push(AbiParam::new(ir::types::I32));
        func.signature = sig;

        let mut builder = FunctionBuilder::new(&mut func, &mut fn_ctx);

        let name = builder
            .func
            .declare_imported_user_function(ir::UserExternalName {
                namespace: 0,
                index: 0,
            });
        let signature = builder
            .func
            .import_signature(Signature::new(CallConv::SystemV));
        let func_ref = builder.import_function(ir::ExtFuncData {
            name: ir::ExternalName::user(name),
            signature,
            colocated: true,
            patchable: false,
        });

        let block0 = builder.create_block();
        let block1 = builder.create_block();
        let block2 = builder.create_block();
        builder.append_block_params_for_function_params(block0);

        builder.switch_to_block(block0);
        let v0 = builder.func.dfg.block_params(block0)[0];
        let v1 = builder.ins().iconst(ir::types::I64, 0x12345678);
        builder.declare_value_needs_stack_map(v1);
        builder.ins().brif(v0, block1, &[], block2, &[]);

        builder.switch_to_block(block1);
        builder.ins().iadd_imm_s(v1, 0);
        builder.ins().return_(&[]);

        builder.switch_to_block(block2);
        builder.ins().return_call(func_ref, &[]);

        builder.seal_all_blocks();
        builder.finalize(systemv_frontend_config());

        assert_eq_output!(
            func.display().to_string(),
            r#"
function u0:0(i32) system_v {
    sig0 = () system_v
    fn0 = colocated u0:0 sig0

block0(v0: i32):
    v1 = iconst.i64 0x1234_5678
    brif v0, block1, block2

block1:
    v2 = iconst.i64 0
    v3 = iadd.i64 v1, v2  ; v1 = 0x1234_5678, v2 = 0
    return

block2:
    return_call fn0()
}
            "#
        );
    }

    #[test]
    fn needs_stack_map_and_cfg_diamond() {
        let mut sig = Signature::new(CallConv::SystemV);
        sig.params.push(AbiParam::new(ir::types::I32));

        let mut fn_ctx = FunctionBuilderContext::new();
        let mut func = Function::with_name_signature(ir::UserFuncName::testcase("sample"), sig);
        let mut builder = FunctionBuilder::new(&mut func, &mut fn_ctx);

        let name = builder
            .func
            .declare_imported_user_function(ir::UserExternalName {
                namespace: 0,
                index: 0,
            });
        let signature = builder
            .func
            .import_signature(Signature::new(CallConv::SystemV));
        let func_ref = builder.import_function(ir::ExtFuncData {
            name: ir::ExternalName::user(name),
            signature,
            colocated: true,
            patchable: false,
        });

        // Create an if/else CFG diamond that and check that various things get
        // spilled as needed.
        //
        //     block0(v0):
        //       brif v0, block1, block2
        //
        //     block1:
        //       v1 = needs stack map
        //       v2 = needs stack map
        //       call $foo()
        //       jump block3(v1, v2)
        //
        //     block2:
        //       v3 = needs stack map
        //       v4 = needs stack map
        //       call $foo()
        //       jump block3(v3, v3)  ;; Note: v4 is not live
        //
        //     block3(v5, v6):
        //       call $foo()
        //       keep v5 alive, but not v6
        let block0 = builder.create_block();
        let block1 = builder.create_block();
        let block2 = builder.create_block();
        let block3 = builder.create_block();
        builder.append_block_params_for_function_params(block0);

        builder.switch_to_block(block0);
        let v0 = builder.func.dfg.block_params(block0)[0];
        builder.ins().brif(v0, block1, &[], block2, &[]);

        builder.switch_to_block(block1);
        let v1 = builder.ins().iconst(ir::types::I64, 1);
        builder.declare_value_needs_stack_map(v1);
        let v2 = builder.ins().iconst(ir::types::I64, 2);
        builder.declare_value_needs_stack_map(v2);
        builder.ins().call(func_ref, &[]);
        builder.ins().jump(block3, &[v1.into(), v2.into()]);

        builder.switch_to_block(block2);
        let v3 = builder.ins().iconst(ir::types::I64, 3);
        builder.declare_value_needs_stack_map(v3);
        let v4 = builder.ins().iconst(ir::types::I64, 4);
        builder.declare_value_needs_stack_map(v4);
        builder.ins().call(func_ref, &[]);
        builder.ins().jump(block3, &[v3.into(), v3.into()]);

        builder.switch_to_block(block3);
        builder.append_block_param(block3, ir::types::I64);
        builder.append_block_param(block3, ir::types::I64);
        builder.ins().call(func_ref, &[]);
        // NB: Our simplistic liveness analysis conservatively treats any use of
        // a value as keeping it live, regardless if the use has side effects or
        // is otherwise itself live, so an `iadd_imm` suffices to keep `v1` live
        // here.
        builder.ins().iadd_imm_s(v1, 0);
        builder.ins().return_(&[]);

        builder.seal_all_blocks();
        builder.finalize(systemv_frontend_config());

        assert_eq_output!(
            func.display().to_string(),
            r#"
function %sample(i32) system_v {
    ss0 = explicit_slot 8, align = 8
    ss1 = explicit_slot 8, align = 8
    sig0 = () system_v
    fn0 = colocated u0:0 sig0

block0(v0: i32):
    brif v0, block1, block2

block1:
    v1 = iconst.i64 1
    v18 = stack_addr.i64 ss0
    store notrap aligned v1, v18  ; v1 = 1
    v2 = iconst.i64 2
    v19 = stack_addr.i64 ss1
    store notrap aligned v2, v19  ; v2 = 2
    call fn0(), stack_map=[i64 @ ss0+0, i64 @ ss1+0]
    v11 = stack_addr.i64 ss0
    v12 = load.i64 notrap aligned v11
    v13 = stack_addr.i64 ss1
    v14 = load.i64 notrap aligned v13
    jump block3(v12, v14)

block2:
    v3 = iconst.i64 3
    v17 = stack_addr.i64 ss0
    store notrap aligned v3, v17  ; v3 = 3
    v4 = iconst.i64 4
    call fn0(), stack_map=[i64 @ ss0+0, i64 @ ss0+0]
    v9 = stack_addr.i64 ss0
    v10 = load.i64 notrap aligned v9
    jump block3(v10, v10)

block3(v5: i64, v6: i64):
    call fn0(), stack_map=[i64 @ ss0+0]
    v7 = iconst.i64 0
    v15 = stack_addr.i64 ss0
    v16 = load.i64 notrap aligned v15
    v8 = iadd v16, v7  ; v7 = 0
    return
}
            "#
        );
    }

    #[test]
    fn needs_stack_map_and_heterogeneous_types() {
        let _ = env_logger::try_init();

        let mut sig = Signature::new(CallConv::SystemV);
        for ty in [
            ir::types::I8,
            ir::types::I16,
            ir::types::I32,
            ir::types::I64,
            ir::types::I128,
            ir::types::F32,
            ir::types::F64,
            ir::types::I8X16,
            ir::types::I16X8,
        ] {
            sig.params.push(AbiParam::new(ty));
            sig.returns.push(AbiParam::new(ty));
        }

        let mut fn_ctx = FunctionBuilderContext::new();
        let mut func = Function::with_name_signature(ir::UserFuncName::testcase("sample"), sig);
        let mut builder = FunctionBuilder::new(&mut func, &mut fn_ctx);

        let name = builder
            .func
            .declare_imported_user_function(ir::UserExternalName {
                namespace: 0,
                index: 0,
            });
        let signature = builder
            .func
            .import_signature(Signature::new(CallConv::SystemV));
        let func_ref = builder.import_function(ir::ExtFuncData {
            name: ir::ExternalName::user(name),
            signature,
            colocated: true,
            patchable: false,
        });

        // Test that we support stack maps of heterogeneous types and properly
        // coalesce types into stack slots based on their size.
        //
        //     block0(v0, v1, v2, v3, v4, v5, v6, v7, v8):
        //       call $foo()
        //       return v0, v1, v2, v3, v4, v5, v6, v7, v8
        let block0 = builder.create_block();
        builder.append_block_params_for_function_params(block0);

        builder.switch_to_block(block0);
        let params = builder.func.dfg.block_params(block0).to_vec();
        for val in &params {
            builder.declare_value_needs_stack_map(*val);
        }
        builder.ins().call(func_ref, &[]);
        builder.ins().return_(&params);

        builder.seal_all_blocks();
        builder.finalize(systemv_frontend_config());

        assert_eq_output!(
            func.display().to_string(),
            r#"
function %sample(i8, i16, i32, i64, i128, f32, f64, i8x16, i16x8) -> i8, i16, i32, i64, i128, f32, f64, i8x16, i16x8 system_v {
    ss0 = explicit_slot 1
    ss1 = explicit_slot 2, align = 2
    ss2 = explicit_slot 4, align = 4
    ss3 = explicit_slot 8, align = 8
    ss4 = explicit_slot 16, align = 16
    ss5 = explicit_slot 4, align = 4
    ss6 = explicit_slot 8, align = 8
    ss7 = explicit_slot 16, align = 16
    ss8 = explicit_slot 16, align = 16
    sig0 = () system_v
    fn0 = colocated u0:0 sig0

block0(v0: i8, v1: i16, v2: i32, v3: i64, v4: i128, v5: f32, v6: f64, v7: i8x16, v8: i16x8):
    v35 = stack_addr.i64 ss8
    store notrap aligned v8, v35
    v34 = stack_addr.i64 ss7
    store notrap aligned v7, v34
    v33 = stack_addr.i64 ss6
    store notrap aligned v6, v33
    v32 = stack_addr.i64 ss5
    store notrap aligned v5, v32
    v31 = stack_addr.i64 ss4
    store notrap aligned v4, v31
    v30 = stack_addr.i64 ss3
    store notrap aligned v3, v30
    v29 = stack_addr.i64 ss2
    store notrap aligned v2, v29
    v28 = stack_addr.i64 ss1
    store notrap aligned v1, v28
    v27 = stack_addr.i64 ss0
    store notrap aligned v0, v27
    call fn0(), stack_map=[i8 @ ss0+0, i16 @ ss1+0, i32 @ ss2+0, i64 @ ss3+0, i128 @ ss4+0, f32 @ ss5+0, f64 @ ss6+0, i8x16 @ ss7+0, i16x8 @ ss8+0]
    v9 = stack_addr.i64 ss0
    v10 = load.i8 notrap aligned v9
    v11 = stack_addr.i64 ss1
    v12 = load.i16 notrap aligned v11
    v13 = stack_addr.i64 ss2
    v14 = load.i32 notrap aligned v13
    v15 = stack_addr.i64 ss3
    v16 = load.i64 notrap aligned v15
    v17 = stack_addr.i64 ss4
    v18 = load.i128 notrap aligned v17
    v19 = stack_addr.i64 ss5
    v20 = load.f32 notrap aligned v19
    v21 = stack_addr.i64 ss6
    v22 = load.f64 notrap aligned v21
    v23 = stack_addr.i64 ss7
    v24 = load.i8x16 notrap aligned v23
    v25 = stack_addr.i64 ss8
    v26 = load.i16x8 notrap aligned v25
    return v10, v12, v14, v16, v18, v20, v22, v24, v26
}
            "#
        );
    }

    #[test]
    fn series_of_non_overlapping_live_ranges_needs_stack_map() {
        let sig = Signature::new(CallConv::SystemV);

        let mut fn_ctx = FunctionBuilderContext::new();
        let mut func = Function::with_name_signature(ir::UserFuncName::testcase("sample"), sig);
        let mut builder = FunctionBuilder::new(&mut func, &mut fn_ctx);

        let name = builder
            .func
            .declare_imported_user_function(ir::UserExternalName {
                namespace: 0,
                index: 0,
            });
        let signature = builder
            .func
            .import_signature(Signature::new(CallConv::SystemV));
        let foo_func_ref = builder.import_function(ir::ExtFuncData {
            name: ir::ExternalName::user(name),
            signature,
            colocated: true,
            patchable: false,
        });

        let name = builder
            .func
            .declare_imported_user_function(ir::UserExternalName {
                namespace: 0,
                index: 1,
            });
        let mut sig = Signature::new(CallConv::SystemV);
        sig.params.push(AbiParam::new(ir::types::I32));
        let signature = builder.func.import_signature(sig);
        let consume_func_ref = builder.import_function(ir::ExtFuncData {
            name: ir::ExternalName::user(name),
            signature,
            colocated: true,
            patchable: false,
        });

        // Create a series of needs-stack-map values that do not have
        // overlapping live ranges, but which do appear in stack maps for calls
        // to `$foo`:
        //
        //     block0:
        //       v0 = needs stack map
        //       call $foo()
        //       call consume(v0)
        //       v1 = needs stack map
        //       call $foo()
        //       call consume(v1)
        //       v2 = needs stack map
        //       call $foo()
        //       call consume(v2)
        //       v3 = needs stack map
        //       call $foo()
        //       call consume(v3)
        //       return
        let block0 = builder.create_block();
        builder.append_block_params_for_function_params(block0);
        builder.switch_to_block(block0);
        let v0 = builder.ins().iconst(ir::types::I32, 0);
        builder.declare_value_needs_stack_map(v0);
        builder.ins().call(foo_func_ref, &[]);
        builder.ins().call(consume_func_ref, &[v0]);
        let v1 = builder.ins().iconst(ir::types::I32, 1);
        builder.declare_value_needs_stack_map(v1);
        builder.ins().call(foo_func_ref, &[]);
        builder.ins().call(consume_func_ref, &[v1]);
        let v2 = builder.ins().iconst(ir::types::I32, 2);
        builder.declare_value_needs_stack_map(v2);
        builder.ins().call(foo_func_ref, &[]);
        builder.ins().call(consume_func_ref, &[v2]);
        let v3 = builder.ins().iconst(ir::types::I32, 3);
        builder.declare_value_needs_stack_map(v3);
        builder.ins().call(foo_func_ref, &[]);
        builder.ins().call(consume_func_ref, &[v3]);
        builder.ins().return_(&[]);
        builder.seal_all_blocks();
        builder.finalize(systemv_frontend_config());

        assert_eq_output!(
            func.display().to_string(),
            r#"
function %sample() system_v {
    ss0 = explicit_slot 4, align = 4
    sig0 = () system_v
    sig1 = (i32) system_v
    fn0 = colocated u0:0 sig0
    fn1 = colocated u0:1 sig1

block0:
    v0 = iconst.i32 0
    v12 = stack_addr.i64 ss0
    store notrap aligned v0, v12  ; v0 = 0
    call fn0(), stack_map=[i32 @ ss0+0]
    v4 = stack_addr.i64 ss0
    v5 = load.i32 notrap aligned v4
    call fn1(v5)
    v1 = iconst.i32 1
    v13 = stack_addr.i64 ss0
    store notrap aligned v1, v13  ; v1 = 1
    call fn0(), stack_map=[i32 @ ss0+0]
    v6 = stack_addr.i64 ss0
    v7 = load.i32 notrap aligned v6
    call fn1(v7)
    v2 = iconst.i32 2
    v14 = stack_addr.i64 ss0
    store notrap aligned v2, v14  ; v2 = 2
    call fn0(), stack_map=[i32 @ ss0+0]
    v8 = stack_addr.i64 ss0
    v9 = load.i32 notrap aligned v8
    call fn1(v9)
    v3 = iconst.i32 3
    v15 = stack_addr.i64 ss0
    store notrap aligned v3, v15  ; v3 = 3
    call fn0(), stack_map=[i32 @ ss0+0]
    v10 = stack_addr.i64 ss0
    v11 = load.i32 notrap aligned v10
    call fn1(v11)
    return
}
            "#
        );
    }

    #[test]
    fn vars_block_params_and_needs_stack_map() {
        let _ = env_logger::try_init();

        let mut sig = Signature::new(CallConv::SystemV);
        sig.params.push(AbiParam::new(ir::types::I32));
        sig.returns.push(AbiParam::new(ir::types::I32));

        let mut fn_ctx = FunctionBuilderContext::new();
        let mut func = Function::with_name_signature(ir::UserFuncName::testcase("sample"), sig);
        let mut builder = FunctionBuilder::new(&mut func, &mut fn_ctx);

        let name = builder
            .func
            .declare_imported_user_function(ir::UserExternalName {
                namespace: 0,
                index: 0,
            });
        let mut sig = Signature::new(CallConv::SystemV);
        sig.params.push(AbiParam::new(ir::types::I32));
        let signature = builder.func.import_signature(sig);
        let func_ref = builder.import_function(ir::ExtFuncData {
            name: ir::ExternalName::user(name),
            signature,
            colocated: true,
            patchable: false,
        });

        // Use a variable, create a control flow diamond so that the variable
        // forces a block parameter on the control join point, and make sure
        // that we get stack maps for all the appropriate uses of the variable
        // in all blocks, as well as that we are reusing stack slots for each of
        // the values.
        //
        //                        block0:
        //                          x := needs stack map
        //                          call $foo(x)
        //                          br_if v0, block1, block2
        //
        //
        //     block1:                                     block2:
        //       call $foo(x)                                call $foo(x)
        //       call $foo(x)                                call $foo(x)
        //       x := new needs stack map                    x := new needs stack map
        //       call $foo(x)                                call $foo(x)
        //       jump block3                                 jump block3
        //
        //
        //                        block3:
        //                          call $foo(x)
        //                          return x

        let x = builder.declare_var(ir::types::I32);
        builder.declare_var_needs_stack_map(x);

        let block0 = builder.create_block();
        let block1 = builder.create_block();
        let block2 = builder.create_block();
        let block3 = builder.create_block();

        builder.append_block_params_for_function_params(block0);
        builder.switch_to_block(block0);
        let v0 = builder.func.dfg.block_params(block0)[0];
        let val = builder.ins().iconst(ir::types::I32, 42);
        builder.def_var(x, val);
        {
            let x = builder.use_var(x);
            builder.ins().call(func_ref, &[x]);
        }
        builder.ins().brif(v0, block1, &[], block2, &[]);

        builder.switch_to_block(block1);
        {
            let x = builder.use_var(x);
            builder.ins().call(func_ref, &[x]);
            builder.ins().call(func_ref, &[x]);
        }
        let val = builder.ins().iconst(ir::types::I32, 36);
        builder.def_var(x, val);
        {
            let x = builder.use_var(x);
            builder.ins().call(func_ref, &[x]);
        }
        builder.ins().jump(block3, &[]);

        builder.switch_to_block(block2);
        {
            let x = builder.use_var(x);
            builder.ins().call(func_ref, &[x]);
            builder.ins().call(func_ref, &[x]);
        }
        let val = builder.ins().iconst(ir::types::I32, 36);
        builder.def_var(x, val);
        {
            let x = builder.use_var(x);
            builder.ins().call(func_ref, &[x]);
        }
        builder.ins().jump(block3, &[]);

        builder.switch_to_block(block3);
        let x = builder.use_var(x);
        builder.ins().call(func_ref, &[x]);
        builder.ins().return_(&[x]);

        builder.seal_all_blocks();
        builder.finalize(systemv_frontend_config());

        assert_eq_output!(
            func.display().to_string(),
            r#"
function %sample(i32) -> i32 system_v {
    ss0 = explicit_slot 4, align = 4
    ss1 = explicit_slot 4, align = 4
    sig0 = (i32) system_v
    fn0 = colocated u0:0 sig0

block0(v0: i32):
    v1 = iconst.i32 42
    v2 -> v1
    v4 -> v1
    v21 = stack_addr.i64 ss0
    store notrap aligned v1, v21  ; v1 = 42
    call fn0(v1), stack_map=[i32 @ ss0+0]  ; v1 = 42
    brif v0, block1, block2

block1:
    v13 = stack_addr.i64 ss0
    v14 = load.i32 notrap aligned v13
    call fn0(v14), stack_map=[i32 @ ss0+0]
    v15 = stack_addr.i64 ss0
    v16 = load.i32 notrap aligned v15
    call fn0(v16)
    v3 = iconst.i32 36
    v23 = stack_addr.i64 ss0
    store notrap aligned v3, v23  ; v3 = 36
    call fn0(v3), stack_map=[i32 @ ss0+0]  ; v3 = 36
    v17 = stack_addr.i64 ss0
    v18 = load.i32 notrap aligned v17
    jump block3(v18)

block2:
    v7 = stack_addr.i64 ss0
    v8 = load.i32 notrap aligned v7
    call fn0(v8), stack_map=[i32 @ ss0+0]
    v9 = stack_addr.i64 ss0
    v10 = load.i32 notrap aligned v9
    call fn0(v10)
    v5 = iconst.i32 36
    v22 = stack_addr.i64 ss1
    store notrap aligned v5, v22  ; v5 = 36
    call fn0(v5), stack_map=[i32 @ ss1+0]  ; v5 = 36
    v11 = stack_addr.i64 ss1
    v12 = load.i32 notrap aligned v11
    jump block3(v12)

block3(v6: i32):
    v24 = stack_addr.i64 ss0
    store notrap aligned v6, v24
    call fn0(v6), stack_map=[i32 @ ss0+0]
    v19 = stack_addr.i64 ss0
    v20 = load.i32 notrap aligned v19
    return v20
}
            "#
        );
    }

    #[test]
    fn var_needs_stack_map() {
        let mut sig = Signature::new(CallConv::SystemV);
        sig.params
            .push(AbiParam::new(cranelift_codegen::ir::types::I32));
        sig.returns
            .push(AbiParam::new(cranelift_codegen::ir::types::I32));

        let mut fn_ctx = FunctionBuilderContext::new();
        let mut func = Function::with_name_signature(ir::UserFuncName::testcase("sample"), sig);
        let mut builder = FunctionBuilder::new(&mut func, &mut fn_ctx);

        let var = builder.declare_var(cranelift_codegen::ir::types::I32);
        builder.declare_var_needs_stack_map(var);

        let name = builder
            .func
            .declare_imported_user_function(ir::UserExternalName {
                namespace: 0,
                index: 0,
            });
        let signature = builder
            .func
            .import_signature(Signature::new(CallConv::SystemV));
        let func_ref = builder.import_function(ir::ExtFuncData {
            name: ir::ExternalName::user(name),
            signature,
            colocated: true,
            patchable: false,
        });

        let block0 = builder.create_block();
        builder.append_block_params_for_function_params(block0);
        builder.switch_to_block(block0);

        let arg = builder.func.dfg.block_params(block0)[0];
        builder.def_var(var, arg);

        builder.ins().call(func_ref, &[]);

        let val = builder.use_var(var);
        builder.ins().return_(&[val]);

        builder.seal_all_blocks();
        builder.finalize(systemv_frontend_config());

        assert_eq_output!(
            func.display().to_string(),
            r#"
function %sample(i32) -> i32 system_v {
    ss0 = explicit_slot 4, align = 4
    sig0 = () system_v
    fn0 = colocated u0:0 sig0

block0(v0: i32):
    v3 = stack_addr.i64 ss0
    store notrap aligned v0, v3
    call fn0(), stack_map=[i32 @ ss0+0]
    v1 = stack_addr.i64 ss0
    v2 = load.i32 notrap aligned v1
    return v2
}
            "#
        );
    }

    #[test]
    fn first_inst_defines_needs_stack_map() {
        let mut sig = Signature::new(CallConv::SystemV);
        sig.params
            .push(AbiParam::new(cranelift_codegen::ir::types::I32));
        sig.returns
            .push(AbiParam::new(cranelift_codegen::ir::types::I32));
        sig.returns
            .push(AbiParam::new(cranelift_codegen::ir::types::I32));

        let mut fn_ctx = FunctionBuilderContext::new();
        let mut func = Function::with_name_signature(ir::UserFuncName::testcase("sample"), sig);
        let mut builder = FunctionBuilder::new(&mut func, &mut fn_ctx);

        let name = builder
            .func
            .declare_imported_user_function(ir::UserExternalName {
                namespace: 0,
                index: 0,
            });
        let signature = builder
            .func
            .import_signature(Signature::new(CallConv::SystemV));
        let func_ref = builder.import_function(ir::ExtFuncData {
            name: ir::ExternalName::user(name),
            signature,
            colocated: true,
            patchable: false,
        });

        // Regression test found via fuzzing in
        // https://github.com/bytecodealliance/wasmtime/pull/8941 involving the
        // combination of cursor positions after we have block parameters that
        // need inclusion in stack maps and when the first instruction in a
        // block defines a value that needs inclusion in stack maps.
        //
        // block0(v0: i32):
        //   v1 = iconst.i32 42
        //   call $foo()
        //   return v0, v1

        let block0 = builder.create_block();
        builder.append_block_params_for_function_params(block0);
        builder.switch_to_block(block0);

        let arg = builder.func.dfg.block_params(block0)[0];
        builder.declare_value_needs_stack_map(arg);

        let val = builder.ins().iconst(ir::types::I32, 42);
        builder.declare_value_needs_stack_map(val);

        builder.ins().call(func_ref, &[]);

        builder.ins().return_(&[arg, val]);

        builder.seal_all_blocks();
        builder.finalize(systemv_frontend_config());

        assert_eq_output!(
            func.display().to_string(),
            r#"
function %sample(i32) -> i32, i32 system_v {
    ss0 = explicit_slot 4, align = 4
    ss1 = explicit_slot 4, align = 4
    sig0 = () system_v
    fn0 = colocated u0:0 sig0

block0(v0: i32):
    v6 = stack_addr.i64 ss0
    store notrap aligned v0, v6
    v1 = iconst.i32 42
    v7 = stack_addr.i64 ss1
    store notrap aligned v1, v7  ; v1 = 42
    call fn0(), stack_map=[i32 @ ss0+0, i32 @ ss1+0]
    v2 = stack_addr.i64 ss0
    v3 = load.i32 notrap aligned v2
    v4 = stack_addr.i64 ss1
    v5 = load.i32 notrap aligned v4
    return v3, v5
}
            "#
        );
    }

    #[test]
    fn needs_stack_map_and_loops_and_partially_live_values() {
        let _ = env_logger::try_init();

        let mut sig = Signature::new(CallConv::SystemV);
        sig.params.push(AbiParam::new(ir::types::I32));

        let mut fn_ctx = FunctionBuilderContext::new();
        let mut func =
            Function::with_name_signature(ir::UserFuncName::testcase("sample"), sig.clone());
        let mut builder = FunctionBuilder::new(&mut func, &mut fn_ctx);

        let name = builder
            .func
            .declare_imported_user_function(ir::UserExternalName {
                namespace: 0,
                index: 0,
            });
        let signature = builder
            .func
            .import_signature(Signature::new(CallConv::SystemV));
        let foo_func_ref = builder.import_function(ir::ExtFuncData {
            name: ir::ExternalName::user(name),
            signature,
            colocated: true,
            patchable: false,
        });

        let name = builder
            .func
            .declare_imported_user_function(ir::UserExternalName {
                namespace: 1,
                index: 1,
            });
        let signature = builder.func.import_signature(sig);
        let bar_func_ref = builder.import_function(ir::ExtFuncData {
            name: ir::ExternalName::user(name),
            signature,
            colocated: true,
            patchable: false,
        });

        // Test that we support stack maps in loops and that we properly handle
        // value that are only live for part of the loop body on each iteration,
        // but are live across the whole loop because they will be used again
        // the next iteration. Note that `v0` below, which is a GC value, is not
        // live *within a single iteration of the loop* after the call to `bar`,
        // but is actually live across the whole loop because it will be used
        // again in the *next iteration of the loop*:
        //
        //     block0(v0: i32):
        //       jump block1
        //
        //     block1:
        //       call $foo()
        //       call $bar(v0)
        //       call $foo()
        //       jump block1
        let block0 = builder.create_block();
        let block1 = builder.create_block();
        builder.append_block_params_for_function_params(block0);

        builder.switch_to_block(block0);
        builder.ins().jump(block1, &[]);

        builder.switch_to_block(block1);
        let v0 = builder.func.dfg.block_params(block0)[0];
        builder.declare_value_needs_stack_map(v0);
        builder.ins().call(foo_func_ref, &[]);
        builder.ins().call(bar_func_ref, &[v0]);
        builder.ins().call(foo_func_ref, &[]);
        builder.ins().jump(block1, &[]);

        builder.seal_all_blocks();
        builder.finalize(systemv_frontend_config());

        assert_eq_output!(
            func.display().to_string(),
            r#"
function %sample(i32) system_v {
    ss0 = explicit_slot 4, align = 4
    sig0 = () system_v
    sig1 = (i32) system_v
    fn0 = colocated u0:0 sig0
    fn1 = colocated u1:1 sig1

block0(v0: i32):
    v3 = stack_addr.i64 ss0
    store notrap aligned v0, v3
    jump block1

block1:
    call fn0(), stack_map=[i32 @ ss0+0]
    v1 = stack_addr.i64 ss0
    v2 = load.i32 notrap aligned v1
    call fn1(v2), stack_map=[i32 @ ss0+0]
    call fn0(), stack_map=[i32 @ ss0+0]
    jump block1
}
            "#,
        );
    }

    #[test]
    fn needs_stack_map_and_irreducible_loops() {
        let _ = env_logger::try_init();

        let mut sig = Signature::new(CallConv::SystemV);
        sig.params.push(AbiParam::new(ir::types::I32));
        sig.params.push(AbiParam::new(ir::types::I32));

        let mut fn_ctx = FunctionBuilderContext::new();
        let mut func = Function::with_name_signature(ir::UserFuncName::testcase("sample"), sig);
        let mut builder = FunctionBuilder::new(&mut func, &mut fn_ctx);

        let name = builder
            .func
            .declare_imported_user_function(ir::UserExternalName {
                namespace: 0,
                index: 0,
            });
        let signature = builder
            .func
            .import_signature(Signature::new(CallConv::SystemV));
        let foo_func_ref = builder.import_function(ir::ExtFuncData {
            name: ir::ExternalName::user(name),
            signature,
            colocated: true,
            patchable: false,
        });

        let name = builder
            .func
            .declare_imported_user_function(ir::UserExternalName {
                namespace: 1,
                index: 1,
            });
        let mut sig = Signature::new(CallConv::SystemV);
        sig.params.push(AbiParam::new(ir::types::I32));
        let signature = builder.func.import_signature(sig);
        let bar_func_ref = builder.import_function(ir::ExtFuncData {
            name: ir::ExternalName::user(name),
            signature,
            colocated: true,
            patchable: false,
        });

        // Test an irreducible loop with multiple entry points, both block1 and
        // block2, in this case:
        //
        //     block0(v0: i32, v1: i32):
        //       brif v0, block1, block2
        //
        //     block1:
        //       jump block3
        //
        //     block2:
        //       jump block4
        //
        //     block3:
        //       call $foo()
        //       call $bar(v1)
        //       call $foo()
        //       jump block2
        //
        //     block4:
        //       call $foo()
        //       call $bar(v1)
        //       call $foo()
        //       jump block1
        let block0 = builder.create_block();
        let block1 = builder.create_block();
        let block2 = builder.create_block();
        let block3 = builder.create_block();
        let block4 = builder.create_block();
        builder.append_block_params_for_function_params(block0);

        builder.switch_to_block(block0);
        let v0 = builder.func.dfg.block_params(block0)[0];
        let v1 = builder.func.dfg.block_params(block0)[1];
        builder.declare_value_needs_stack_map(v1);
        builder.ins().brif(v0, block1, &[], block2, &[]);

        builder.switch_to_block(block1);
        builder.ins().jump(block3, &[]);

        builder.switch_to_block(block2);
        builder.ins().jump(block4, &[]);

        builder.switch_to_block(block3);
        builder.ins().call(foo_func_ref, &[]);
        builder.ins().call(bar_func_ref, &[v1]);
        builder.ins().call(foo_func_ref, &[]);
        builder.ins().jump(block2, &[]);

        builder.switch_to_block(block4);
        builder.ins().call(foo_func_ref, &[]);
        builder.ins().call(bar_func_ref, &[v1]);
        builder.ins().call(foo_func_ref, &[]);
        builder.ins().jump(block1, &[]);

        builder.seal_all_blocks();
        builder.finalize(systemv_frontend_config());

        assert_eq_output!(
            func.display().to_string(),
            r#"
function %sample(i32, i32) system_v {
    ss0 = explicit_slot 4, align = 4
    sig0 = () system_v
    sig1 = (i32) system_v
    fn0 = colocated u0:0 sig0
    fn1 = colocated u1:1 sig1

block0(v0: i32, v1: i32):
    v6 = stack_addr.i64 ss0
    store notrap aligned v1, v6
    brif v0, block1, block2

block1:
    jump block3

block2:
    jump block4

block3:
    call fn0(), stack_map=[i32 @ ss0+0]
    v2 = stack_addr.i64 ss0
    v3 = load.i32 notrap aligned v2
    call fn1(v3), stack_map=[i32 @ ss0+0]
    call fn0(), stack_map=[i32 @ ss0+0]
    jump block2

block4:
    call fn0(), stack_map=[i32 @ ss0+0]
    v4 = stack_addr.i64 ss0
    v5 = load.i32 notrap aligned v4
    call fn1(v5), stack_map=[i32 @ ss0+0]
    call fn0(), stack_map=[i32 @ ss0+0]
    jump block1
}
            "#,
        );
    }

    #[test]
    fn needs_stack_map_and_back_edge_to_back_edge() {
        let _ = env_logger::try_init();

        let mut sig = Signature::new(CallConv::SystemV);
        sig.params.push(AbiParam::new(ir::types::I32));
        sig.params.push(AbiParam::new(ir::types::I32));
        sig.params.push(AbiParam::new(ir::types::I32));
        sig.params.push(AbiParam::new(ir::types::I32));

        let mut fn_ctx = FunctionBuilderContext::new();
        let mut func = Function::with_name_signature(ir::UserFuncName::testcase("sample"), sig);
        let mut builder = FunctionBuilder::new(&mut func, &mut fn_ctx);

        let name = builder
            .func
            .declare_imported_user_function(ir::UserExternalName {
                namespace: 0,
                index: 0,
            });
        let signature = builder
            .func
            .import_signature(Signature::new(CallConv::SystemV));
        let foo_func_ref = builder.import_function(ir::ExtFuncData {
            name: ir::ExternalName::user(name),
            signature,
            colocated: true,
            patchable: false,
        });

        let name = builder
            .func
            .declare_imported_user_function(ir::UserExternalName {
                namespace: 1,
                index: 1,
            });
        let mut sig = Signature::new(CallConv::SystemV);
        sig.params.push(AbiParam::new(ir::types::I32));
        let signature = builder.func.import_signature(sig);
        let bar_func_ref = builder.import_function(ir::ExtFuncData {
            name: ir::ExternalName::user(name),
            signature,
            colocated: true,
            patchable: false,
        });

        // Test that we detect the `block1 -> block2 -> block3 -> block2 ->
        // block1` loop in our liveness analysis and keep `v{0,1,2}` live across
        // the whole loop body.
        //
        //     block0(v0, v1, v2, v3):
        //       jump block1(v3)
        //
        //     block1(v4):
        //       call foo_func_ref()
        //       call bar_func_ref(v0)
        //       call foo_func_ref()
        //       jump block2
        //
        //     block2:
        //       call foo_func_ref()
        //       call bar_func_ref(v1)
        //       call foo_func_ref()
        //       v5 = iadd_imm v4, -1
        //       brif v4, block1(v5), block3
        //
        //     block3:
        //       call foo_func_ref()
        //       call bar_func_ref(v2)
        //       call foo_func_ref()
        //       jump block2

        let block0 = builder.create_block();
        let block1 = builder.create_block();
        let block2 = builder.create_block();
        let block3 = builder.create_block();

        builder.append_block_params_for_function_params(block0);

        builder.switch_to_block(block0);

        let v0 = builder.func.dfg.block_params(block0)[0];
        builder.declare_value_needs_stack_map(v0);
        let v1 = builder.func.dfg.block_params(block0)[1];
        builder.declare_value_needs_stack_map(v1);
        let v2 = builder.func.dfg.block_params(block0)[2];
        builder.declare_value_needs_stack_map(v2);
        let v3 = builder.func.dfg.block_params(block0)[3];

        builder.ins().jump(block1, &[v3.into()]);

        builder.switch_to_block(block1);
        let v4 = builder.append_block_param(block1, ir::types::I32);
        builder.ins().call(foo_func_ref, &[]);
        builder.ins().call(bar_func_ref, &[v0]);
        builder.ins().call(foo_func_ref, &[]);
        builder.ins().jump(block2, &[]);

        builder.switch_to_block(block2);
        builder.ins().call(foo_func_ref, &[]);
        builder.ins().call(bar_func_ref, &[v1]);
        builder.ins().call(foo_func_ref, &[]);
        let v5 = builder.ins().iadd_imm_s(v4, -1);
        builder.ins().brif(v4, block1, &[v5.into()], block3, &[]);

        builder.switch_to_block(block3);
        builder.ins().call(foo_func_ref, &[]);
        builder.ins().call(bar_func_ref, &[v2]);
        builder.ins().call(foo_func_ref, &[]);
        builder.ins().jump(block2, &[]);

        builder.seal_all_blocks();
        builder.finalize(systemv_frontend_config());

        assert_eq_output!(
            func.display().to_string(),
            r#"
function %sample(i32, i32, i32, i32) system_v {
    ss0 = explicit_slot 4, align = 4
    ss1 = explicit_slot 4, align = 4
    ss2 = explicit_slot 4, align = 4
    sig0 = () system_v
    sig1 = (i32) system_v
    fn0 = colocated u0:0 sig0
    fn1 = colocated u1:1 sig1

block0(v0: i32, v1: i32, v2: i32, v3: i32):
    v15 = stack_addr.i64 ss2
    store notrap aligned v2, v15
    v14 = stack_addr.i64 ss1
    store notrap aligned v1, v14
    v13 = stack_addr.i64 ss0
    store notrap aligned v0, v13
    jump block1(v3)

block1(v4: i32):
    call fn0(), stack_map=[i32 @ ss0+0, i32 @ ss1+0, i32 @ ss2+0]
    v7 = stack_addr.i64 ss0
    v8 = load.i32 notrap aligned v7
    call fn1(v8), stack_map=[i32 @ ss0+0, i32 @ ss1+0, i32 @ ss2+0]
    call fn0(), stack_map=[i32 @ ss0+0, i32 @ ss1+0, i32 @ ss2+0]
    jump block2

block2:
    call fn0(), stack_map=[i32 @ ss0+0, i32 @ ss1+0, i32 @ ss2+0]
    v9 = stack_addr.i64 ss1
    v10 = load.i32 notrap aligned v9
    call fn1(v10), stack_map=[i32 @ ss0+0, i32 @ ss1+0, i32 @ ss2+0]
    call fn0(), stack_map=[i32 @ ss0+0, i32 @ ss1+0, i32 @ ss2+0]
    v5 = iconst.i32 -1
    v6 = iadd.i32 v4, v5  ; v5 = -1
    brif.i32 v4, block1(v6), block3

block3:
    call fn0(), stack_map=[i32 @ ss0+0, i32 @ ss1+0, i32 @ ss2+0]
    v11 = stack_addr.i64 ss2
    v12 = load.i32 notrap aligned v11
    call fn1(v12), stack_map=[i32 @ ss0+0, i32 @ ss1+0, i32 @ ss2+0]
    call fn0(), stack_map=[i32 @ ss0+0, i32 @ ss1+0, i32 @ ss2+0]
    jump block2
}
            "#,
        );
    }

    fn import_func(
        builder: &mut FunctionBuilder,
        params: impl IntoIterator<Item = ir::Type>,
        results: impl IntoIterator<Item = ir::Type>,
    ) -> ir::FuncRef {
        let index = u32::try_from(builder.func.dfg.ext_funcs.len()).unwrap();

        let name = builder
            .func
            .declare_imported_user_function(ir::UserExternalName {
                namespace: 0,
                index,
            });
        let name = ir::ExternalName::user(name);

        let mut signature = Signature::new(CallConv::SystemV);
        signature
            .params
            .extend(params.into_iter().map(|ty| AbiParam::new(ty)));
        signature
            .returns
            .extend(results.into_iter().map(|ty| AbiParam::new(ty)));
        let signature = builder.func.import_signature(signature);

        builder.import_function(ir::ExtFuncData {
            name,
            signature,
            colocated: true,
            patchable: false,
        })
    }

    #[test]
    fn issue_10397_stack_map_vars_and_indirect_block_params() {
        let _ = env_logger::try_init();

        let mut sig = Signature::new(CallConv::SystemV);
        if false {
            sig.params.push(AbiParam::new(ir::types::I32));
        }

        let mut fn_ctx = FunctionBuilderContext::new();
        let mut func = Function::with_name_signature(ir::UserFuncName::testcase("f"), sig);
        let mut builder = FunctionBuilder::new(&mut func, &mut fn_ctx);

        let alloc_struct = import_func(&mut builder, None, Some(ir::types::I32));
        let alloc_array = import_func(&mut builder, None, Some(ir::types::I32));
        let array_init_elem = import_func(&mut builder, Some(ir::types::I32), None);
        let type_of = import_func(&mut builder, Some(ir::types::I32), Some(ir::types::I32));
        let ref_test = import_func(
            &mut builder,
            vec![ir::types::I32, ir::types::I32],
            Some(ir::types::I32),
        );
        let access_array = import_func(&mut builder, Some(ir::types::I32), None);
        let should_continue_inner_loop = import_func(&mut builder, None, Some(ir::types::I32));
        let access_struct = import_func(&mut builder, Some(ir::types::I32), None);
        let should_return = import_func(&mut builder, None, Some(ir::types::I32));

        // This test exercises the combination of declaring stack maps and when
        // we need to insert block params during SSA construction. The following
        // CLIF uses vars in such a way that it will ultimately require that we
        // insert block params. However, some of the inserted block params are
        // only ever used in such a way that they are passed as arguments to
        // *other* blocks. That is, there are regions where we never use them
        // directly, and therefore, if we are only declaring that the variable's
        // values need inclusion in stack maps on direct uses, we will
        // completely miss these inserted block params. That leads to incomplete
        // stack maps, which leads to collecting objects too early, which leads
        // to use-after-free bugs.
        //
        // After inserting safepoint spills and stack map annotations to the
        // following pseudo-CLIF, we should have stack map entries for the
        // `live: {...}` annotations (or an over-approximation of that
        // annotation).
        //
        //     block_entry:
        //       v0 = call alloc_struct()                          ;; live: {}
        //       define var_struct = v0
        //       jump block_outer_loop_head
        //
        //     block_outer_loop_head:
        //       v1 = call alloc_array()                           ;; live: {struct}
        //       define var_array = v1
        //       v2 = iconst.i32 0
        //       jump block_array_init_loop_head(v2)
        //
        //     block_array_init_loop_head(v3):
        //       v4 = iconst.i32 1
        //       v5 = icmp ult v3, v4
        //       br_if v5, block_array_init_loop_body, block_array_init_loop_done
        //
        //     block_array_init_loop_body:
        //       call array_init_elem(v1, v4)                      ;; live: {struct, array}
        //       v6 = iconst.i32 1
        //       v7 = iadd v4, v6
        //       jump block_array_init_loop_head(v7)
        //
        //     block_array_init_loop_done:
        //       jump block_inner_loop_head
        //
        //     block_inner_loop_head:
        //       v8 = use var_array
        //       v9 = iconst.i32 0
        //       v10 = icmp eq v8, v9
        //       br_if v10, block_ref_test_done(v9), block_ref_test_non_null
        //
        //     block_ref_test_non_null:
        //       v11 = call type_of(v8)                            ;; live: {struct, array}
        //       v12 = iconst.i32 0xbeefbeef
        //       v13 = icmp eq v11, v12
        //       v14 = iconst.i31 1
        //       br_if v13, block_ref_test_done(v14), block_ref_test_slow
        //
        //     block_ref_test_slow:
        //       v15 = call ref_test(v8, v12)                      ;; live: {struct, array}
        //       jump block_ref_test_done(v15)
        //
        //     block_ref_test_done(v16):
        //       trapz v16, user1
        //       define var_array = v8
        //       call access_array(v8)                             ;; live: {struct}
        //       v17 = call should_continue_inner_loop()           ;; live: {struct}
        //       br_if v17, block_inner_loop_head, block_after_inner_loop
        //
        //     block_after_inner_loop:
        //       v18 = use var_struct
        //       call access_struct(v18)                           ;; live: {struct}
        //       v19 = call should_return()                        ;; live: {struct}
        //       br_if v19, block_return, block_outer_loop_head
        //
        //     block_return:
        //       return

        let var_struct = builder.declare_var(cranelift_codegen::ir::types::I32);
        builder.declare_var_needs_stack_map(var_struct);

        let var_array = builder.declare_var(cranelift_codegen::ir::types::I32);
        builder.declare_var_needs_stack_map(var_array);

        let block_entry = builder.create_block();
        let block_outer_loop_head = builder.create_block();
        let block_array_init_loop_head = builder.create_block();
        let block_array_init_loop_body = builder.create_block();
        let block_array_init_loop_done = builder.create_block();
        let block_inner_loop_head = builder.create_block();
        let block_ref_test_non_null = builder.create_block();
        let block_ref_test_slow = builder.create_block();
        let block_ref_test_done = builder.create_block();
        let block_after_inner_loop = builder.create_block();
        let block_return = builder.create_block();

        builder.append_block_params_for_function_params(block_entry);
        builder.switch_to_block(block_entry);
        builder.seal_block(block_entry);
        let call_inst = builder.ins().call(alloc_struct, &[]);
        let v0 = builder.func.dfg.first_result(call_inst);
        builder.def_var(var_struct, v0);
        builder.ins().jump(block_outer_loop_head, &[]);

        builder.switch_to_block(block_outer_loop_head);
        let call_inst = builder.ins().call(alloc_array, &[]);
        let v1 = builder.func.dfg.first_result(call_inst);
        builder.def_var(var_array, v1);
        let v2 = builder.ins().iconst(ir::types::I32, 0);
        builder.ins().jump(block_array_init_loop_head, &[v2.into()]);

        builder.switch_to_block(block_array_init_loop_head);
        let v3 = builder.append_block_param(block_array_init_loop_head, ir::types::I32);
        let v4 = builder.ins().iconst(ir::types::I32, 1);
        let v5 = builder
            .ins()
            .icmp(ir::condcodes::IntCC::UnsignedLessThan, v3, v4);
        builder.ins().brif(
            v5,
            block_array_init_loop_body,
            &[],
            block_array_init_loop_done,
            &[],
        );

        builder.switch_to_block(block_array_init_loop_body);
        builder.seal_block(block_array_init_loop_body);
        builder.ins().call(array_init_elem, &[v1, v4]);
        let v6 = builder.ins().iconst(ir::types::I32, 1);
        let v7 = builder.ins().iadd(v4, v6);
        builder.ins().jump(block_array_init_loop_head, &[v7.into()]);
        builder.seal_block(block_array_init_loop_head);

        builder.switch_to_block(block_array_init_loop_done);
        builder.seal_block(block_array_init_loop_done);
        builder.ins().jump(block_inner_loop_head, &[]);

        builder.switch_to_block(block_inner_loop_head);
        let v8 = builder.use_var(var_array);
        let v9 = builder.ins().iconst(ir::types::I32, 0);
        let v10 = builder.ins().icmp(ir::condcodes::IntCC::Equal, v8, v9);
        builder.ins().brif(
            v10,
            block_ref_test_done,
            &[v9.into()],
            block_ref_test_non_null,
            &[],
        );

        builder.switch_to_block(block_ref_test_non_null);
        builder.seal_block(block_ref_test_non_null);
        let call_inst = builder.ins().call(type_of, &[v8]);
        let v11 = builder.func.dfg.first_result(call_inst);
        let v12 = builder.ins().iconst(ir::types::I32, 0xbeefbeef);
        let v13 = builder.ins().icmp(ir::condcodes::IntCC::Equal, v11, v12);
        let v14 = builder.ins().iconst(ir::types::I32, 1);
        builder.ins().brif(
            v13,
            block_ref_test_done,
            &[v14.into()],
            block_ref_test_slow,
            &[],
        );

        builder.switch_to_block(block_ref_test_slow);
        builder.seal_block(block_ref_test_slow);
        let call_inst = builder.ins().call(ref_test, &[v8, v12]);
        let v15 = builder.func.dfg.first_result(call_inst);
        builder.ins().jump(block_ref_test_done, &[v15.into()]);

        builder.switch_to_block(block_ref_test_done);
        let v16 = builder.append_block_param(block_ref_test_done, ir::types::I32);
        builder.seal_block(block_ref_test_done);
        builder.ins().trapz(v16, ir::TrapCode::user(1).unwrap());
        builder.def_var(var_array, v8);
        builder.ins().call(access_array, &[v8]);
        let call_inst = builder.ins().call(should_continue_inner_loop, &[]);
        let v17 = builder.func.dfg.first_result(call_inst);
        builder
            .ins()
            .brif(v17, block_inner_loop_head, &[], block_after_inner_loop, &[]);
        builder.seal_block(block_inner_loop_head);

        builder.switch_to_block(block_after_inner_loop);
        builder.seal_block(block_after_inner_loop);
        let v18 = builder.use_var(var_struct);
        builder.ins().call(access_struct, &[v18]);
        let call_inst = builder.ins().call(should_return, &[]);
        let v19 = builder.func.dfg.first_result(call_inst);
        builder
            .ins()
            .brif(v19, block_return, &[], block_outer_loop_head, &[]);
        builder.seal_block(block_outer_loop_head);

        builder.switch_to_block(block_return);
        builder.seal_block(block_return);
        builder.ins().return_(&[]);

        builder.finalize(systemv_frontend_config());
        assert_eq_output!(
            func.display().to_string(),
            r#"
function %f() system_v {
    ss0 = explicit_slot 4, align = 4
    ss1 = explicit_slot 4, align = 4
    ss2 = explicit_slot 4, align = 4
    sig0 = () -> i32 system_v
    sig1 = () -> i32 system_v
    sig2 = (i32) system_v
    sig3 = (i32) -> i32 system_v
    sig4 = (i32, i32) -> i32 system_v
    sig5 = (i32) system_v
    sig6 = () -> i32 system_v
    sig7 = (i32) system_v
    sig8 = () -> i32 system_v
    fn0 = colocated u0:0 sig0
    fn1 = colocated u0:1 sig1
    fn2 = colocated u0:2 sig2
    fn3 = colocated u0:3 sig3
    fn4 = colocated u0:4 sig4
    fn5 = colocated u0:5 sig5
    fn6 = colocated u0:6 sig6
    fn7 = colocated u0:7 sig7
    fn8 = colocated u0:8 sig8

block0:
    v0 = call fn0()
    jump block1(v0)

block1(v22: i32):
    v21 -> v22
    v38 = stack_addr.i64 ss1
    store notrap aligned v22, v38
    v1 = call fn1(), stack_map=[i32 @ ss1+0]
    v8 -> v1
    v18 -> v1
    v39 = stack_addr.i64 ss0
    store notrap aligned v1, v39
    v2 = iconst.i32 0
    jump block2(v2)  ; v2 = 0

block2(v3: i32):
    v4 = iconst.i32 1
    v5 = icmp ult v3, v4  ; v4 = 1
    brif v5, block3, block4

block3:
    v36 = stack_addr.i64 ss0
    v37 = load.i32 notrap aligned v36
    call fn2(v37, v4), stack_map=[i32 @ ss0+0, i32 @ ss1+0]  ; v4 = 1
    v6 = iconst.i32 1
    v7 = iadd.i32 v4, v6  ; v4 = 1, v6 = 1
    jump block2(v7)

block4:
    v24 = stack_addr.i64 ss1
    v25 = load.i32 notrap aligned v24
    v41 = stack_addr.i64 ss2
    store notrap aligned v25, v41
    jump block5

block5:
    v40 = stack_addr.i64 ss2
    v9 = iconst.i32 0
    v26 = stack_addr.i64 ss0
    v27 = load.i32 notrap aligned v26
    v10 = icmp eq v27, v9  ; v9 = 0
    brif v10, block8(v9), block6  ; v9 = 0

block6:
    v11 = call fn3(v27), stack_map=[i32 @ ss0+0, i32 @ ss2+0]
    v12 = iconst.i32 -1091584273
    v13 = icmp eq v11, v12  ; v12 = -1091584273
    v14 = iconst.i32 1
    brif v13, block8(v14), block7  ; v14 = 1

block7:
    v28 = stack_addr.i64 ss0
    v29 = load.i32 notrap aligned v28
    v15 = call fn4(v29, v12), stack_map=[i32 @ ss0+0, i32 @ ss2+0]  ; v12 = -1091584273
    jump block8(v15)

block8(v16: i32):
    trapz v16, user1
    v30 = stack_addr.i64 ss0
    v31 = load.i32 notrap aligned v30
    call fn5(v31), stack_map=[i32 @ ss0+0, i32 @ ss2+0]
    v17 = call fn6(), stack_map=[i32 @ ss0+0, i32 @ ss2+0]
    v32 = stack_addr.i64 ss2
    v33 = load.i32 notrap aligned v32
    brif v17, block5, block9

block9:
    call fn7(v33), stack_map=[i32 @ ss2+0]
    v23 = call fn8(), stack_map=[i32 @ ss2+0]
    v34 = stack_addr.i64 ss2
    v35 = load.i32 notrap aligned v34
    brif v23, block10, block1(v35)

block10:
    return
}
            "#,
        );
    }

    #[test]
    fn needs_stack_map_across_try_call() {
        let _ = env_logger::try_init();

        // Test that values needing stack maps get stack_map entries on
        // try_call instructions, not just regular call instructions.
        //
        //     block0:
        //       v0 = call fn0()       ;; returns a gc ref
        //       v1 = call fn0()       ;; returns another gc ref
        //       try_call fn0(), sig0, block1(), [default: block2()]
        //                             ;; v0 and v1 should be in the stack map here
        //     block1:
        //       call fn1(v0)          ;; uses v0, v1 is dead
        //       return
        //     block2(v2: i64):
        //       return

        let sig = Signature::new(CallConv::SystemV);

        let mut fn_ctx = FunctionBuilderContext::new();
        let mut func = Function::with_name_signature(ir::UserFuncName::testcase("sample"), sig);
        let mut builder = FunctionBuilder::new(&mut func, &mut fn_ctx);

        // fn0: () -> i32 (returns a gc ref)
        let name0 = builder
            .func
            .declare_imported_user_function(ir::UserExternalName {
                namespace: 0,
                index: 0,
            });
        let mut sig0 = Signature::new(CallConv::SystemV);
        sig0.returns.push(AbiParam::new(ir::types::I32));
        let signature0 = builder.func.import_signature(sig0);
        let func_ref0 = builder.import_function(ir::ExtFuncData {
            name: ir::ExternalName::user(name0),
            signature: signature0,
            colocated: true,
            patchable: false,
        });

        // fn1: (i32) -> () (consumes a gc ref)
        let name1 = builder
            .func
            .declare_imported_user_function(ir::UserExternalName {
                namespace: 0,
                index: 1,
            });
        let mut sig1 = Signature::new(CallConv::SystemV);
        sig1.params.push(AbiParam::new(ir::types::I32));
        let signature1 = builder.func.import_signature(sig1);
        let func_ref1 = builder.import_function(ir::ExtFuncData {
            name: ir::ExternalName::user(name1),
            signature: signature1,
            colocated: true,
            patchable: false,
        });

        let block0 = builder.create_block();
        let block1 = builder.create_block();
        let block2 = builder.create_block();

        builder.switch_to_block(block0);

        // v0 = call fn0()  -- a gc ref that's live across the try_call
        let call0 = builder.ins().call(func_ref0, &[]);
        let v0 = builder.func.dfg.inst_results(call0)[0];
        builder.declare_value_needs_stack_map(v0);

        // v1 = call fn0()  -- another gc ref, also live across the try_call
        let call1 = builder.ins().call(func_ref0, &[]);
        let v1 = builder.func.dfg.inst_results(call1)[0];
        builder.declare_value_needs_stack_map(v1);

        // try_call fn0() -> block1, exception -> block2
        let normal_return = BlockCall::new(block1, [], &mut builder.func.dfg.value_lists);
        let exception_table = builder
            .func
            .dfg
            .exception_tables
            .push(ExceptionTableData::new(signature0, normal_return, []));
        builder.ins().try_call(func_ref0, &[], exception_table);

        // block1: use v0 (so it's live across the try_call)
        builder.switch_to_block(block1);
        builder.ins().call(func_ref1, &[v0]);
        builder.ins().return_(&[]);

        // block2: exception handler
        builder.switch_to_block(block2);
        builder.ins().return_(&[]);

        builder.seal_all_blocks();
        builder.finalize(systemv_frontend_config());

        // The try_call should have a stack_map with v0 (and v1 should NOT
        // be in it since v1 is not used after the try_call).
        // The second call (which produces v1) should have v0 in its stack_map
        // since v0 is live across that call too.
        let output = func.display().to_string();
        assert!(
            output.contains("try_call fn0(), sig0, block1, [], stack_map=[i32 @ ss0+0]"),
            "try_call should have stack_map entry for v0 (spilled to ss0), got:\n{output}"
        );
    }

    #[test]
    fn wide_catch_edges_share_only_compatible_reload_sequences() {
        let sig = Signature::new(CallConv::SystemV);
        let mut func =
            Function::with_name_signature(ir::UserFuncName::testcase("sample"), sig.clone());
        let mut ctx = FunctionBuilderContext::new();
        let mut builder = FunctionBuilder::new(&mut func, &mut ctx);
        let name = builder
            .func
            .declare_imported_user_function(ir::UserExternalName {
                namespace: 0,
                index: 0,
            });
        let signature = builder.func.import_signature(sig);
        let callee = builder.import_function(ir::ExtFuncData {
            name: ir::ExternalName::user(name),
            signature,
            colocated: true,
            patchable: false,
        });
        let start = builder.create_block();
        let handler = builder.create_block();
        builder.append_block_param(handler, ir::types::I64);
        for _ in 0..7 {
            builder.append_block_param(handler, ir::types::I32);
        }
        builder.switch_to_block(start);
        let mut roots = Vec::new();
        for i in 0..6 {
            let root = builder.ins().iconst(ir::types::I32, i);
            builder.declare_value_needs_stack_map(root);
            roots.push(ir::BlockArg::Value(root));
        }
        let mut calls = Vec::new();
        for i in 0..3 {
            if i == 2 {
                roots.swap(0, 1);
            }
            let next = builder.create_block();
            let scalar = builder.ins().iconst(ir::types::I32, 20 + i);
            let dfg = &mut builder.func.dfg;
            let normal = BlockCall::new(next, [], &mut dfg.value_lists);
            let args = [ir::BlockArg::TryCallExn(0), ir::BlockArg::Value(scalar)];
            let catch = BlockCall::new(
                handler,
                args.into_iter().chain(roots.iter().copied()),
                &mut dfg.value_lists,
            );
            let table = dfg.exception_tables.push(ExceptionTableData::new(
                signature,
                normal,
                [ir::ExceptionTableItem::Default(catch)],
            ));
            calls.push((builder.ins().try_call(callee, &[], table), scalar));
            builder.switch_to_block(next);
        }
        builder.ins().return_(&[]);
        builder.switch_to_block(handler);
        builder.ins().return_(&[]);
        builder.seal_all_blocks();
        builder.finalize(systemv_frontend_config());

        let dfg = &func.dfg;
        let mut landings = Vec::new();
        for (inst, scalar) in calls {
            let catch =
                dfg.insts[inst].branch_destination(&dfg.jump_tables, &dfg.exception_tables)[0];
            assert!(
                catch
                    .args(&dfg.value_lists)
                    .eq([ir::BlockArg::TryCallExn(0), ir::BlockArg::Value(scalar)])
            );
            let landing = catch.block(&dfg.value_lists);
            assert_eq!(dfg.block_params(landing).len(), 2);
            assert_eq!(
                func.layout
                    .block_insts(landing)
                    .filter(|&inst| dfg.insts[inst].opcode() == ir::Opcode::Load)
                    .count(),
                6
            );
            landings.push(landing);
        }
        assert_eq!(landings[0], landings[1]);
        assert_ne!(landings[0], landings[2]);
    }

    #[test]
    fn needs_stack_map_try_call_edge_args() {
        let _ = env_logger::try_init();

        // Test that values needing stack maps which are passed as block-call
        // arguments on a `try_call`'s edges are live across the `try_call`,
        // and are reloaded *after* it, on each edge (see #14452).
        //
        //     block0:
        //       v0 = call fn0()   ;; returns a gc ref
        //       try_call fn0(), sig0, block1(ret0, v0), [ default: block2(exn0, v0) ]
        //                         ;; v0 should be in the stack map here
        //     block1(v1: i32, v2: i32):
        //       return
        //     block2(v3: i64, v4: i32):
        //       return

        let sig = Signature::new(CallConv::SystemV);

        let mut fn_ctx = FunctionBuilderContext::new();
        let mut func = Function::with_name_signature(ir::UserFuncName::testcase("sample"), sig);
        let mut builder = FunctionBuilder::new(&mut func, &mut fn_ctx);

        // fn0: () -> i32 (returns a gc ref)
        let name0 = builder
            .func
            .declare_imported_user_function(ir::UserExternalName {
                namespace: 0,
                index: 0,
            });
        let mut sig0 = Signature::new(CallConv::SystemV);
        sig0.returns.push(AbiParam::new(ir::types::I32));
        let signature0 = builder.func.import_signature(sig0);
        let func_ref0 = builder.import_function(ir::ExtFuncData {
            name: ir::ExternalName::user(name0),
            signature: signature0,
            colocated: true,
            patchable: false,
        });

        let block0 = builder.create_block();
        let block1 = builder.create_block();
        let block2 = builder.create_block();
        builder.append_block_param(block1, ir::types::I32);
        builder.append_block_param(block1, ir::types::I32);
        builder.append_block_param(block2, ir::types::I64);
        builder.append_block_param(block2, ir::types::I32);

        builder.switch_to_block(block0);
        let call0 = builder.ins().call(func_ref0, &[]);
        let v0 = builder.func.dfg.inst_results(call0)[0];
        builder.declare_value_needs_stack_map(v0);

        let normal_return = BlockCall::new(
            block1,
            [ir::BlockArg::TryCallRet(0), ir::BlockArg::Value(v0)],
            &mut builder.func.dfg.value_lists,
        );
        let handler = BlockCall::new(
            block2,
            [ir::BlockArg::TryCallExn(0), ir::BlockArg::Value(v0)],
            &mut builder.func.dfg.value_lists,
        );
        let exception_table = builder
            .func
            .dfg
            .exception_tables
            .push(ExceptionTableData::new(
                signature0,
                normal_return,
                [ir::ExceptionTableItem::Default(handler)],
            ));
        builder.ins().try_call(func_ref0, &[], exception_table);

        builder.switch_to_block(block1);
        builder.ins().return_(&[]);

        builder.switch_to_block(block2);
        builder.ins().return_(&[]);

        builder.seal_all_blocks();
        builder.finalize(systemv_frontend_config());

        assert_eq_output!(
            func.display().to_string(),
            r#"
function %sample() system_v {
    ss0 = explicit_slot 4, align = 4
    sig0 = () -> i32 system_v
    fn0 = colocated u0:0 sig0

block0:
    v4 = call fn0()
    v11 = stack_addr.i64 ss0
    store notrap aligned v4, v11
    try_call fn0(), sig0, block4(ret0), [ default: block3(exn0) ], stack_map=[i32 @ ss0+0]

block3(v5: i64):
    v6 = stack_addr.i64 ss0
    v7 = load.i32 notrap aligned v6
    jump block2(v5, v7)

block4(v8: i32):
    v9 = stack_addr.i64 ss0
    v10 = load.i32 notrap aligned v9
    jump block1(v8, v10)

block1(v0: i32, v1: i32):
    return

block2(v2: i64, v3: i32):
    return
}
            "#
        );
    }

    #[test]
    fn rewrite_uses_of_alias_values() {
        let _ = env_logger::try_init();

        let mut sig = Signature::new(CallConv::SystemV);
        sig.params.push(AbiParam::new(ir::types::I32));
        let mut fn_ctx = FunctionBuilderContext::new();
        let mut func = Function::with_name_signature(ir::UserFuncName::testcase("sample"), sig);
        let mut builder = FunctionBuilder::new(&mut func, &mut fn_ctx);

        // fn0: () -> i32 (returns a gc ref)
        let name0 = builder
            .func
            .declare_imported_user_function(ir::UserExternalName {
                namespace: 0,
                index: 0,
            });
        let mut sig = Signature::new(CallConv::SystemV);
        sig.returns.push(AbiParam::new(ir::types::I32));
        let signature = builder.func.import_signature(sig);
        let fn0 = builder.import_function(ir::ExtFuncData {
            name: ir::ExternalName::user(name0),
            signature,
            colocated: true,
            patchable: false,
        });

        // fn1: (i32) -> () (consumes a gc ref)
        let name1 = builder
            .func
            .declare_imported_user_function(ir::UserExternalName {
                namespace: 0,
                index: 1,
            });
        let mut sig = Signature::new(CallConv::SystemV);
        sig.params.push(AbiParam::new(ir::types::I32));
        let signature = builder.func.import_signature(sig);
        let fn1 = builder.import_function(ir::ExtFuncData {
            name: ir::ExternalName::user(name1),
            signature,
            colocated: true,
            patchable: false,
        });

        let var = builder.declare_var(ir::types::I32);
        builder.declare_var_needs_stack_map(var);

        let block0 = builder.create_block();
        let block1 = builder.create_block();
        let block2 = builder.create_block();

        builder.append_block_params_for_function_params(block0);
        builder.switch_to_block(block0);
        let v0 = builder.func.dfg.block_params(block0)[0];
        let inst = builder.ins().call(fn0, &[]);
        let v1 = builder.func.dfg.first_result(inst);
        builder.def_var(var, v1);
        builder.ins().brif(v0, block1, &[], block2, &[]);

        builder.switch_to_block(block1);
        builder.def_var(var, v1);
        builder.ins().jump(block2, &[]);

        builder.switch_to_block(block2);
        let v2 = builder.use_var(var);
        builder.ins().call(fn1, &[v2]);
        let v3 = builder.use_var(var);
        builder.ins().call(fn1, &[v3]);
        builder.ins().return_(&[]);

        builder.seal_all_blocks();

        builder.finalize(systemv_frontend_config());

        // The SSA construction / `Variable` infrastructure makes this value
        // into an alias. But it is also an alias of a value that needs
        // inclusion in stack maps, so we should reload it from the stack before
        // it is passed into `fn1` in the disassembly below, rather than pass
        // the original or aliased value directly.
        assert!(func.dfg.value_is_alias(v3));
        assert_eq_output!(
            func.display().to_string(),
            r#"
function %sample(i32) system_v {
    ss0 = explicit_slot 4, align = 4
    sig0 = () -> i32 system_v
    sig1 = (i32) system_v
    fn0 = colocated u0:0 sig0
    fn1 = colocated u0:1 sig1

block0(v0: i32):
    v1 = call fn0()
    v2 -> v1
    v5 = stack_addr.i64 ss0
    store notrap aligned v1, v5
    brif v0, block1, block2

block1:
    jump block2

block2:
    call fn1(v1), stack_map=[i32 @ ss0+0]
    v3 = stack_addr.i64 ss0
    v4 = load.i32 notrap aligned v3
    call fn1(v4)
    return
}
            "#,
        );
    }

    /// Regression test for a missed stack-map slot when a stack-map
    /// variable is re-defined in the same block while an earlier SSA
    /// value bound to it is still live across a safepoint.
    ///
    /// Previously, `SSABuilder::variables` stored only the *latest*
    /// `Value` per `(Variable, Block)`, and `values_for_var` iterated
    /// that map, so the earlier `Value` was dropped from the set the
    /// safepoint pass propagates stack-map flags onto. The expected
    /// output below requires `v1` to be spilled and listed in the
    /// `call` instruction's stack map alongside `v2`.
    #[test]
    fn var_redefined_in_same_block_keeps_earlier_value_in_stack_map() {
        let mut sig = Signature::new(CallConv::SystemV);
        sig.returns
            .push(AbiParam::new(cranelift_codegen::ir::types::I32));
        sig.returns
            .push(AbiParam::new(cranelift_codegen::ir::types::I32));

        let mut fn_ctx = FunctionBuilderContext::new();
        let mut func = Function::with_name_signature(ir::UserFuncName::testcase("sample"), sig);
        let mut builder = FunctionBuilder::new(&mut func, &mut fn_ctx);

        let var = builder.declare_var(cranelift_codegen::ir::types::I32);
        builder.declare_var_needs_stack_map(var);

        let name = builder
            .func
            .declare_imported_user_function(ir::UserExternalName {
                namespace: 0,
                index: 0,
            });
        let signature = builder
            .func
            .import_signature(Signature::new(CallConv::SystemV));
        let func_ref = builder.import_function(ir::ExtFuncData {
            name: ir::ExternalName::user(name),
            signature,
            colocated: true,
            patchable: false,
        });

        let block0 = builder.create_block();
        builder.switch_to_block(block0);

        // First definition of `var`. Read it out (giving us an SSA
        // value `v1` that we'll keep live across the safepoint below).
        let v1 = builder.ins().iconst(ir::types::I32, 11);
        builder.def_var(var, v1);
        let v1_use = builder.use_var(var);

        // Re-define `var` to a different SSA value within the same
        // block. Without the fix, this overwrites the only place
        // `v1` was recorded, so `values_for_var(var)` no longer
        // returns it and the safepoint pass omits it from the
        // upcoming stack map.
        let v2 = builder.ins().iconst(ir::types::I32, 22);
        builder.def_var(var, v2);
        let v2_use = builder.use_var(var);

        // Safepoint at which both `v1_use` (= v1) and `v2_use` (= v2)
        // must be live and listed in the stack map.
        builder.ins().call(func_ref, &[]);

        builder.ins().return_(&[v1_use, v2_use]);

        builder.seal_all_blocks();
        builder.finalize(systemv_frontend_config());

        assert_eq_output!(
            func.display().to_string(),
            r#"
function %sample() -> i32, i32 system_v {
    ss0 = explicit_slot 4, align = 4
    ss1 = explicit_slot 4, align = 4
    sig0 = () system_v
    fn0 = colocated u0:0 sig0

block0:
    v0 = iconst.i32 11
    v6 = stack_addr.i64 ss0
    store notrap aligned v0, v6  ; v0 = 11
    v1 = iconst.i32 22
    v7 = stack_addr.i64 ss1
    store notrap aligned v1, v7  ; v1 = 22
    call fn0(), stack_map=[i32 @ ss0+0, i32 @ ss1+0]
    v2 = stack_addr.i64 ss0
    v3 = load.i32 notrap aligned v2
    v4 = stack_addr.i64 ss1
    v5 = load.i32 notrap aligned v4
    return v3, v5
}
            "#
        );
    }

    #[test]
    fn loop_invariant_value_needs_stack_map() {
        let sig = Signature::new(CallConv::SystemV);
        let mut fn_ctx = FunctionBuilderContext::new();
        let mut func = Function::with_name_signature(ir::UserFuncName::testcase("sample"), sig);
        let mut builder = FunctionBuilder::new(&mut func, &mut fn_ctx);

        // alloc: () -> i32
        let alloc_name = builder
            .func
            .declare_imported_user_function(ir::UserExternalName {
                namespace: 0,
                index: 1,
            });
        let mut sig = Signature::new(CallConv::SystemV);
        sig.returns.push(AbiParam::new(ir::types::I32));
        let signature = builder.func.import_signature(sig);
        let alloc = builder.import_function(ir::ExtFuncData {
            name: ir::ExternalName::user(alloc_name),
            signature,
            colocated: true,
            patchable: false,
        });

        // observe: (i32) -> ()
        let observe_name = builder
            .func
            .declare_imported_user_function(ir::UserExternalName {
                namespace: 0,
                index: 1,
            });
        let mut sig = Signature::new(CallConv::SystemV);
        sig.params.push(AbiParam::new(ir::types::I32));
        let signature = builder.func.import_signature(sig);
        let observe = builder.import_function(ir::ExtFuncData {
            name: ir::ExternalName::user(observe_name),
            signature,
            colocated: true,
            patchable: false,
        });

        let block0 = builder.create_block();
        let block1 = builder.create_block();
        let block2 = builder.create_block();

        // block0: Allocate a GC reference, then enter the loop.
        builder.switch_to_block(block0);
        let call_inst = builder.ins().call(alloc, &[]);
        let v0 = builder.func.dfg.first_result(call_inst);
        builder.declare_value_needs_stack_map(v0);
        builder.ins().jump(block1, &[]);

        // block1: A loop that uses the loop-invariant GC ref and then allocates
        // another GC ref. The two GC refs' live ranges are overlapping (since
        // `v0` is live across the whole loop) even if they "don't" overlap
        // within a single loop iteration.
        builder.switch_to_block(block1);
        builder.ins().call(observe, &[v0]);
        let call_inst = builder.ins().call(alloc, &[]);
        let v1 = builder.func.dfg.first_result(call_inst);
        builder.declare_value_needs_stack_map(v1);
        // This call should have stack map entries for both `v0` and `v1`.
        builder.ins().call(observe, &[v1]);
        builder.ins().brif(v1, block2, &[], block1, &[]);

        // block2: Keep `v1` alive across a safepoint and return.
        builder.switch_to_block(block2);
        builder.ins().call(observe, &[v1]);
        builder.ins().call(observe, &[v1]);
        builder.ins().return_(&[]);

        builder.seal_all_blocks();
        builder.finalize(systemv_frontend_config());

        // `v0` and `v1` should be spilled and reloaded from different stack
        // slots.
        assert_eq_output!(
            func.display().to_string(),
            r#"
function %sample() system_v {
    ss0 = explicit_slot 4, align = 4
    ss1 = explicit_slot 4, align = 4
    sig0 = () -> i32 system_v
    sig1 = (i32) system_v
    fn0 = colocated u0:1 sig0
    fn1 = colocated u0:1 sig1

block0:
    v0 = call fn0()
    v8 = stack_addr.i64 ss1
    store notrap aligned v0, v8
    jump block1

block1:
    v2 = stack_addr.i64 ss1
    v3 = load.i32 notrap aligned v2
    call fn1(v3), stack_map=[i32 @ ss1+0]
    v1 = call fn0(), stack_map=[i32 @ ss1+0]
    v9 = stack_addr.i64 ss0
    store notrap aligned v1, v9
    call fn1(v1), stack_map=[i32 @ ss1+0, i32 @ ss0+0]
    v4 = stack_addr.i64 ss0
    v5 = load.i32 notrap aligned v4
    brif v5, block2, block1

block2:
    call fn1(v5), stack_map=[i32 @ ss0+0]
    v6 = stack_addr.i64 ss0
    v7 = load.i32 notrap aligned v6
    call fn1(v7)
    return
}
            "#
        );
    }

    #[test]
    fn stack_map_alias_region() {
        let _ = env_logger::try_init();

        let sig = Signature::new(CallConv::SystemV);

        let mut fn_ctx = FunctionBuilderContext::new();
        let mut func = Function::with_name_signature(ir::UserFuncName::testcase("sample"), sig);
        let mut builder = FunctionBuilder::new(&mut func, &mut fn_ctx);

        // Place every safepoint spill and reload into a single deduplicated
        // alias region.
        builder.make_stack_map_alias_region(Box::new(|regions, _ty, _slot, _offset| {
            Some(regions.insert(ir::AliasRegionData {
                user_id: 0,
                description: "stack map".into(),
            }))
        }));

        let name = builder
            .func
            .declare_imported_user_function(ir::UserExternalName {
                namespace: 0,
                index: 0,
            });
        let mut sig = Signature::new(CallConv::SystemV);
        sig.params.push(AbiParam::new(ir::types::I32));
        let signature = builder.func.import_signature(sig);
        let func_ref = builder.import_function(ir::ExtFuncData {
            name: ir::ExternalName::user(name),
            signature,
            colocated: true,
            patchable: false,
        });

        // `v0` is live across the first `call` safepoint (it is used again by
        // the second call), so it is spilled at its definition and reloaded at
        // each use. The spill `store` and reload `load`s should all be tagged
        // with the configured alias region.
        //
        //     block0:
        //       v0 = iconst.i32 42  ; needs stack map
        //       call $foo(v0)
        //       call $foo(v0)
        //       return
        let block0 = builder.create_block();
        builder.append_block_params_for_function_params(block0);
        builder.switch_to_block(block0);
        let v0 = builder.ins().iconst(ir::types::I32, 42);
        builder.declare_value_needs_stack_map(v0);
        builder.ins().call(func_ref, &[v0]);
        builder.ins().call(func_ref, &[v0]);
        builder.ins().return_(&[]);
        builder.seal_all_blocks();
        builder.finalize(systemv_frontend_config());

        assert_eq_output!(
            func.display().to_string(),
            r#"
function %sample() system_v {
    ss0 = explicit_slot 4, align = 4
    region0 = 0 "stack map"
    sig0 = (i32) system_v
    fn0 = colocated u0:0 sig0

block0:
    v0 = iconst.i32 42
    v3 = stack_addr.i64 ss0
    store notrap aligned region0 v0, v3  ; v0 = 42
    call fn0(v0), stack_map=[i32 @ ss0+0]  ; v0 = 42
    v1 = stack_addr.i64 ss0
    v2 = load.i32 notrap aligned region0 v1
    call fn0(v2)
    return
}
            "#
        );
    }
}
