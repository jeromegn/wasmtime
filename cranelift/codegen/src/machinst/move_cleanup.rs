//! Offscript: remove and postpone the moves that the register allocator adds.
//!
//! The allocator splits a value's live range where registers run out and
//! connects the pieces with moves, spills and reloads. It places each of them
//! without looking at the others:
//!
//! - A value that needs a spill slot anywhere is stored to it right after its
//!   definition, on every path, although often only a rare one reloads it.
//! - A piece gets its value from the slot even if a register still has it.
//! - A copy made for a use far away is made on all paths to it.
//!
//! This pass works on the finished allocation and never needs another register:
//!
//! 1. It tracks which registers and slots hold the same value (`Copies`). An
//!    operand then reads the register that had the value first, a reload from a
//!    slot becomes a copy of a register, and a move of a value to where it
//!    already is goes away.
//! 2. Moves whose result nothing reads go away (`Liveness`).
//! 3. A move at the end of a block whose result only some of the successors
//!    read moves there, and on from there. No path executes more moves than
//!    before.
//!
//! After 3 it repeats 1 and 2, as a store may now stand next to its reload.
//!
//! The instructions are read once, into a list of only what they do to places
//! that moves use (`Event`). The steps above work on that list.
//!
//! All of it only depends on the operands, clobbers and moves that the
//! allocator itself goes by, so `regalloc2::checker` can check the result.

use super::vcode::VCode;
use super::{BlockIndex, VCodeInst};
use alloc::vec;
use alloc::vec::Vec;
use core::mem;
use regalloc2::{
    Allocation, Edit, Function as _, OperandConstraint, OperandKind, OperandPos, Output, PReg,
    PRegSet, ProgPoint, SpillSlot,
};

/// The most entries of `Copies` tables, blocks times places. Functions beyond
/// that keep their copies, which bounds the time and memory spent here.
const MAX_COPIES: usize = 4 << 20;
/// Rounds of `Copies` over all blocks before giving up on a function. Each
/// level of nested loops takes about one.
const MAX_ROUNDS: usize = 12;

/// Off with `OFFSCRIPT_MOVE_CLEANUP=0`, for measurement.
fn enabled() -> bool {
    #[cfg(feature = "std")]
    {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| std::env::var("OFFSCRIPT_MOVE_CLEANUP").as_deref() != Ok("0"))
    }
    #[cfg(not(feature = "std"))]
    {
        true
    }
}

/// A register or spill slot that some move reads or writes, or `NONE`. The
/// slots come before the registers, each in ascending order.
type Place = u16;
const NONE: Place = Place::MAX;
/// Registers that are places, by their distance from the first one.
type Regs = u64;

#[derive(Clone, Copy)]
struct Move {
    point: ProgPoint,
    from: Place,
    to: Place,
}

/// What the code does to places.
#[derive(Clone, Copy)]
enum Event {
    /// An operand's read. `alloc` is the operand's index if it may read another
    /// register, but none of `Code::avoid[avoid]`; else `FIXED`.
    Read {
        place: Place,
        avoid: u16,
        alloc: u32,
    },
    Write(Place),
    /// A call's clobbers.
    WriteAll(Regs),
    Move(Move),
    /// A move that went away.
    Nothing,
}
const FIXED: u32 = u32::MAX;

struct Places {
    /// By `PReg::index`.
    regs: [Place; PReg::NUM_INDEX],
    /// By slot index.
    slots: Vec<Place>,
    /// The places' allocations.
    all: Vec<Allocation>,
    first_reg: usize,
    /// All registers among them.
    reg_set: PRegSet,
}

impl Places {
    fn new(output: &Output) -> Self {
        let mut regs = [NONE; PReg::NUM_INDEX];
        let mut slots = vec![NONE; output.num_spillslots];
        let mut reg_set = PRegSet::empty();
        for (_, Edit::Move { from, to }) in &output.edits {
            for place in [from, to] {
                match (place.as_reg(), place.as_stack()) {
                    (Some(reg), _) => reg_set.add(reg),
                    (_, Some(slot)) => slots[slot.index()] = 0,
                    _ => {}
                }
            }
        }
        let mut all = Vec::new();
        for (slot, place) in slots
            .iter_mut()
            .enumerate()
            .filter(|(_, place)| **place == 0)
        {
            *place = all.len() as Place;
            all.push(Allocation::stack(SpillSlot::new(slot)));
        }
        let first_reg = all.len();
        for reg in reg_set {
            regs[reg.index()] = all.len() as Place;
            all.push(Allocation::reg(reg));
        }
        Places {
            regs,
            slots,
            all,
            first_reg,
            reg_set,
        }
    }

    fn get(&self, allocation: Allocation) -> Place {
        match (allocation.as_reg(), allocation.as_stack()) {
            (Some(reg), _) => self.regs[reg.index()],
            (_, Some(slot)) => self.slots[slot.index()],
            _ => NONE,
        }
    }

    fn len(&self) -> usize {
        self.all.len()
    }

    fn num_regs(&self) -> usize {
        self.all.len() - self.first_reg
    }

    fn is_reg(&self, place: Place) -> bool {
        usize::from(place) >= self.first_reg
    }

    fn among(&self, mut regs: PRegSet) -> Regs {
        regs.intersect_from(self.reg_set);
        regs.into_iter().fold(0, |set, reg| {
            set | 1 << (usize::from(self.regs[reg.index()]) - self.first_reg)
        })
    }
}

/// The members of a set of registers, as distances from the first place that
/// is one.
fn members(mut regs: Regs) -> impl Iterator<Item = usize> {
    core::iter::from_fn(move || {
        let next = regs.trailing_zeros() as usize;
        regs &= regs.wrapping_sub(1);
        (next < Regs::BITS as usize).then_some(next)
    })
}

/// Which places hold the same value: each names the first of its group.
/// Naming a member instead of numbering the values keeps this right around
/// loops, where one definition makes a new value each time.
type Copies = [Place];

/// `place` no longer holds what it did.
fn forget(copies: &mut Copies, place: Place) {
    if copies[usize::from(place)] == place {
        let mut first = NONE;
        for (group, other) in copies[usize::from(place) + 1..].iter_mut().zip(place + 1..) {
            if *group == place {
                if first == NONE {
                    first = other;
                }
                *group = first;
            }
        }
    }
    copies[usize::from(place)] = place;
}

/// The same for all of `regs`.
fn forget_all(copies: &mut Copies, first_reg: usize, regs: Regs) {
    // The first of a group that starts with a slot stays.
    let mut firsts = [NONE; Regs::BITS as usize];
    for (at, group) in copies[first_reg..].iter_mut().enumerate() {
        let place = (first_reg + at) as Place;
        if regs >> at & 1 != 0 {
            *group = place;
        } else if usize::from(*group) >= first_reg {
            let old = usize::from(*group) - first_reg;
            if regs >> old & 1 != 0 {
                if firsts[old] == NONE {
                    firsts[old] = place;
                }
                *group = firsts[old];
            }
        }
    }
}

/// `to` now holds what `from` does.
fn copy(copies: &mut Copies, from: Place, to: Place) {
    forget(copies, to);
    let group = copies[usize::from(from)];
    if group < to {
        copies[usize::from(to)] = group;
    } else {
        for other in &mut copies[usize::from(group)..] {
            if *other == group {
                *other = to;
            }
        }
        copies[usize::from(to)] = to;
    }
}

/// Keep in `copies` only what holds in `other` too.
fn meet(copies: &mut Copies, other: &Copies, scratch: &mut Vec<Place>) {
    if copies == other {
        return;
    }
    scratch.clear();
    scratch.extend_from_slice(copies);
    for place in 0..copies.len() as Place {
        let (a, b) = (scratch[usize::from(place)], other[usize::from(place)]);
        copies[usize::from(place)] = if a == b {
            a
        } else {
            (a.max(b)..place)
                .find(|&at| scratch[usize::from(at)] == a && other[usize::from(at)] == b)
                .unwrap_or(place)
        };
    }
}

/// A set of places per block.
struct PlaceSets {
    words: usize,
    bits: Vec<u64>,
}

impl PlaceSets {
    fn new(places: usize, blocks: usize) -> Self {
        let words = places.div_ceil(64);
        PlaceSets {
            words,
            bits: vec![0; words * blocks],
        }
    }

    fn block(&self, block: usize) -> &[u64] {
        &self.bits[block * self.words..][..self.words]
    }

    fn block_mut(&mut self, block: usize) -> &mut [u64] {
        &mut self.bits[block * self.words..][..self.words]
    }
}

fn has(set: &[u64], place: Place) -> bool {
    set[usize::from(place) / 64] >> (place % 64) & 1 != 0
}

fn add(set: &mut [u64], place: Place) {
    set[usize::from(place) / 64] |= 1 << (place % 64);
}

fn remove(set: &mut [u64], place: Place) {
    set[usize::from(place) / 64] &= !(1 << (place % 64));
}

/// The walk over the code that `Cleanup::forward_copies` changes it by.
struct Walk<'a> {
    places: &'a Places,
    copies: Vec<Place>,
    /// When each register got its value. This only decides which of several
    /// equal registers to read, so it may be wrong after a join.
    age: Vec<u32>,
    clock: u32,
    changed: bool,
}

impl Walk<'_> {
    fn touch(&mut self, place: Place) {
        if self.places.is_reg(place) {
            self.clock += 1;
            self.age[usize::from(place) - self.places.first_reg] = self.clock;
        }
    }

    /// The register that has had the value of `place` for the longest, other
    /// than `place` itself and `avoid`.
    fn first_copy(&self, place: Place, avoid: Regs) -> Option<Place> {
        let first_reg = self.places.first_reg;
        let group = self.copies[usize::from(place)];
        let mut best = None;
        let mut least = match self.places.is_reg(place) {
            true => self.age[usize::from(place) - first_reg],
            false => u32::MAX,
        };
        for (at, (&other, &age)) in self.copies[first_reg..].iter().zip(&self.age).enumerate() {
            if other == group && age < least && avoid >> at & 1 == 0 {
                least = age;
                best = Some((first_reg + at) as Place);
            }
        }
        best
    }

    /// The move to make instead of `at`, if any.
    fn step(&mut self, mut at: Move) -> Option<Move> {
        if self.copies[usize::from(at.from)] == self.copies[usize::from(at.to)] {
            self.changed = true;
            return None;
        }
        if let Some(first) = self.first_copy(at.from, 0) {
            at.from = first;
            self.changed = true;
        }
        copy(&mut self.copies, at.from, at.to);
        self.touch(at.to);
        Some(at)
    }
}

/// What happens to places, block by block.
struct Code {
    events: Vec<Event>,
    /// Where each block's events end.
    ends: Vec<u32>,
    /// What reads must avoid. The first is nothing.
    avoid: Vec<Regs>,
}

impl Code {
    fn new<I: VCodeInst>(
        vcode: &VCode<I>,
        output: &Output,
        places: &Places,
        slot_sizes: &mut [u8],
    ) -> Self {
        let mut events = Vec::with_capacity(vcode.num_insts() + 2 * output.edits.len());
        let mut ends = Vec::with_capacity(vcode.num_blocks());
        let mut avoid = vec![0];
        let mut edits = output.edits.iter().peekable();
        let mut moves = |events: &mut Vec<Event>, until: ProgPoint| {
            while let Some(&(point, Edit::Move { from, to })) =
                edits.next_if(|(point, _)| *point <= until)
            {
                events.push(Event::Move(Move {
                    point,
                    from: places.get(from),
                    to: places.get(to),
                }));
            }
        };
        for block in 0..vcode.num_blocks() {
            let insts = vcode.block_insns(BlockIndex::new(block));
            for inst in insts.iter() {
                moves(&mut events, ProgPoint::before(inst));
                let operands = vcode.inst_operands(inst);
                let allocs = output.inst_allocs(inst);
                let first_alloc = output.inst_alloc_offsets[inst.index()];
                let clobbers = places.among(vcode.inst_clobbers(inst));
                // What the instruction may write before it has read every
                // early operand, and what it writes at all.
                let (mut early, mut written) = (0, clobbers);
                for (operand, &alloc) in operands.iter().zip(allocs) {
                    if let Some(slot) = alloc.as_stack() {
                        slot_sizes[slot.index()] = vcode.spillslot_size(operand.class()) as u8;
                    }
                    let place = places.get(alloc);
                    if operand.kind() == OperandKind::Def && place != NONE && places.is_reg(place) {
                        let bit = 1 << (usize::from(place) - places.first_reg);
                        written |= bit;
                        if operand.pos() == OperandPos::Early {
                            early |= bit;
                        }
                    }
                }
                for (index, (operand, &alloc)) in operands.iter().zip(allocs).enumerate() {
                    let place = places.get(alloc);
                    if operand.kind() != OperandKind::Use || place == NONE {
                        continue;
                    }
                    let any = matches!(
                        operand.constraint(),
                        OperandConstraint::Any | OperandConstraint::Reg
                    ) && !operands
                        .iter()
                        .any(|def| def.constraint() == OperandConstraint::Reuse(index));
                    let set = match operand.pos() {
                        OperandPos::Early => early,
                        OperandPos::Late => written,
                    };
                    let number = if set == 0 { 0 } else { avoid.len() };
                    let read = match u16::try_from(number) {
                        Ok(number) if any => {
                            if set != 0 {
                                avoid.push(set);
                            }
                            Event::Read {
                                place,
                                avoid: number,
                                alloc: first_alloc + index as u32,
                            }
                        }
                        _ => Event::Read {
                            place,
                            avoid: 0,
                            alloc: FIXED,
                        },
                    };
                    events.push(read);
                }
                for (operand, &alloc) in operands.iter().zip(allocs) {
                    let place = places.get(alloc);
                    if operand.kind() == OperandKind::Def && place != NONE {
                        events.push(Event::Write(place));
                    }
                }
                if clobbers != 0 {
                    events.push(Event::WriteAll(clobbers));
                }
            }
            moves(&mut events, ProgPoint::after(insts.last()));
            ends.push(events.len() as u32);
        }
        Code {
            events,
            ends,
            avoid,
        }
    }

    fn range(&self, block: usize) -> core::ops::Range<usize> {
        let start = if block == 0 { 0 } else { self.ends[block - 1] };
        start as usize..self.ends[block] as usize
    }
}

struct Cleanup<'a, I: VCodeInst> {
    vcode: &'a VCode<I>,
    places: Places,
    allocs: &'a mut [Allocation],
    code: Code,
}

impl<I: VCodeInst> Cleanup<'_, I> {
    fn blocks(&self) -> usize {
        self.vcode.num_blocks()
    }

    fn succs(&self, block: usize) -> &[BlockIndex] {
        self.vcode.block_succs(BlockIndex::new(block))
    }

    fn preds(&self, block: usize) -> &[BlockIndex] {
        self.vcode.block_preds(BlockIndex::new(block))
    }

    /// `Copies` at the start of `block`, from its predecessors in `leaving`.
    fn entering(
        &self,
        block: usize,
        leaving: &[Place],
        visited: &[bool],
        copies: &mut Vec<Place>,
        scratch: &mut Vec<Place>,
    ) {
        let count = self.places.len();
        copies.clear();
        if block != self.vcode.entry_block().index() {
            for pred in self.preds(block) {
                if visited[pred.index()] {
                    let pred = &leaving[pred.index() * count..][..count];
                    if copies.is_empty() {
                        copies.extend_from_slice(pred);
                    } else {
                        meet(copies, pred, scratch);
                    }
                }
            }
        }
        if copies.is_empty() {
            copies.extend(0..count as Place);
        }
    }

    /// Read values from where they were first, and drop moves to a place that
    /// has the value already. Returns whether anything changed.
    fn forward_copies(&mut self) -> bool {
        let (blocks, count) = (self.blocks(), self.places.len());
        let first_reg = self.places.first_reg;
        if blocks * count > MAX_COPIES {
            return false;
        }
        let mut leaving = vec![NONE; blocks * count];
        let mut visited = vec![false; blocks];
        let mut pending = vec![true; blocks];
        let mut scratch = Vec::with_capacity(count);
        let mut copies = Vec::with_capacity(count);
        let mut rounds = 0;
        loop {
            let mut again = false;
            for block in 0..blocks {
                if !mem::take(&mut pending[block]) {
                    continue;
                }
                self.entering(block, &leaving, &visited, &mut copies, &mut scratch);
                for event in &self.code.events[self.code.range(block)] {
                    match *event {
                        Event::Read { .. } | Event::Nothing => {}
                        Event::Write(place) => forget(&mut copies, place),
                        Event::WriteAll(regs) => forget_all(&mut copies, first_reg, regs),
                        Event::Move(Move { from, to, .. }) => {
                            if copies[usize::from(from)] != copies[usize::from(to)] {
                                copy(&mut copies, from, to);
                            }
                        }
                    }
                }
                let out = &mut leaving[block * count..][..count];
                if !visited[block] || out != &copies[..] {
                    out.copy_from_slice(&copies);
                    visited[block] = true;
                    for succ in self.succs(block) {
                        pending[succ.index()] = true;
                        again |= succ.index() <= block;
                    }
                }
            }
            if !again {
                break;
            }
            rounds += 1;
            if rounds == MAX_ROUNDS {
                return false;
            }
        }

        let regs = self.places.num_regs();
        let mut ages = vec![0_u32; blocks * regs];
        let mut events = mem::take(&mut self.code.events);
        let mut walk = Walk {
            places: &self.places,
            copies,
            age: vec![0; regs],
            clock: 0,
            changed: false,
        };
        for block in 0..blocks {
            self.entering(block, &leaving, &visited, &mut walk.copies, &mut scratch);
            match self.preds(block).iter().map(|pred| pred.index()).min() {
                Some(pred) if pred < block => {
                    walk.age.copy_from_slice(&ages[pred * regs..][..regs]);
                }
                _ => walk.age.fill(0),
            }
            for event in &mut events[self.code.range(block)] {
                match event {
                    Event::Nothing | Event::Read { alloc: FIXED, .. } => {}
                    Event::Read {
                        place,
                        avoid,
                        alloc,
                    } => {
                        let avoid = self.code.avoid[usize::from(*avoid)];
                        if let Some(first) = walk.first_copy(*place, avoid) {
                            self.allocs[*alloc as usize] = self.places.all[usize::from(first)];
                            *place = first;
                            walk.changed = true;
                        }
                    }
                    Event::Write(place) => {
                        forget(&mut walk.copies, *place);
                        walk.touch(*place);
                    }
                    Event::WriteAll(regs) => {
                        forget_all(&mut walk.copies, first_reg, *regs);
                        for reg in members(*regs) {
                            walk.touch((first_reg + reg) as Place);
                        }
                    }
                    Event::Move(at) => {
                        *event = walk.step(*at).map_or(Event::Nothing, Event::Move);
                    }
                }
            }
            ages[block * regs..][..regs].copy_from_slice(&walk.age);
        }
        let changed = walk.changed;
        self.code.events = events;
        changed
    }

    /// Drop the moves whose result nothing reads. Returns the places live at
    /// the start of each block.
    fn drop_unread(&mut self) -> PlaceSets {
        let blocks = self.blocks();
        let first_reg = self.places.first_reg;
        // What `event` leaves of the places live after it. Returns whether it
        // is a move that nothing needs.
        let before = |event: &Event, live: &mut [u64]| {
            match *event {
                Event::Nothing => {}
                Event::Read { place, .. } => add(live, place),
                Event::Write(place) => remove(live, place),
                Event::WriteAll(regs) => {
                    let (word, shift) = (first_reg / 64, first_reg % 64);
                    live[word] &= !(regs << shift);
                    if let (1.., Some(live)) = (shift, live.get_mut(word + 1)) {
                        *live &= !(regs >> (64 - shift));
                    }
                }
                Event::Move(Move { from, to, .. }) => {
                    if !has(live, to) {
                        return true;
                    }
                    remove(live, to);
                    add(live, from);
                }
            }
            false
        };
        let mut live_in = PlaceSets::new(self.places.len(), blocks);
        let mut live = vec![0; live_in.words];
        let mut pending = vec![true; blocks];
        loop {
            let mut again = false;
            for block in (0..blocks).rev() {
                if !mem::take(&mut pending[block]) {
                    continue;
                }
                self.live_out(&live_in, block, &mut live);
                for event in self.code.events[self.code.range(block)].iter().rev() {
                    before(event, &mut live);
                }
                if live_in.block(block) != &live[..] {
                    live_in.block_mut(block).copy_from_slice(&live);
                    for pred in self.preds(block) {
                        pending[pred.index()] = true;
                        again |= pred.index() >= block;
                    }
                }
            }
            if !again {
                break;
            }
        }
        for block in 0..blocks {
            self.live_out(&live_in, block, &mut live);
            let range = self.code.range(block);
            for event in self.code.events[range].iter_mut().rev() {
                if before(event, &mut live) {
                    *event = Event::Nothing;
                }
            }
        }
        live_in
    }

    fn live_out(&self, live_in: &PlaceSets, block: usize, live: &mut [u64]) {
        live.fill(0);
        for succ in self.succs(block) {
            for (live, more) in live.iter_mut().zip(live_in.block(succ.index())) {
                *live |= more;
            }
        }
    }

    /// Make the moves at the end of a block in the successors that need them
    /// instead, if not all of them do. Returns whether there were any.
    fn postpone(&mut self, mut live_in: PlaceSets) -> bool {
        let mut any = false;
        // The moves that now start each block.
        let mut first: Vec<Vec<Move>> = vec![Vec::new(); self.blocks()];
        let (mut read, mut written) = (vec![0; live_in.words], vec![0; live_in.words]);
        let first_reg = self.places.first_reg;
        for block in 0..self.blocks() {
            let succs = self.vcode.block_succs(BlockIndex::new(block));
            // No edge is critical, so these have no other predecessor.
            if succs.len() < 2 {
                continue;
            }
            let range = self.code.range(block);
            let events = &mut self.code.events[range];
            let is_move = |event: &&Event| matches!(event, Event::Move(_));
            let mut left = first[block].len() + events.iter().filter(is_move).count();
            if left == 0 {
                continue;
            }
            debug_assert!(
                succs
                    .iter()
                    .all(|&succ| self.vcode.block_preds(succ).len() == 1)
            );
            read.fill(0);
            written.fill(0);
            let mut postponed = Vec::new();
            // Whether `at` can be postponed.
            let mut postpone = |at: Move, read: &mut [u64], written: &mut [u64]| {
                let readers = succs
                    .iter()
                    .filter(|succ| has(live_in.block(succ.index()), at.to))
                    .count();
                if has(read, at.to)
                    || has(written, at.to)
                    || has(written, at.from)
                    || readers == succs.len()
                {
                    add(read, at.from);
                    add(written, at.to);
                    return false;
                }
                for succ in succs {
                    let live = live_in.block_mut(succ.index());
                    if has(live, at.to) {
                        remove(live, at.to);
                        add(live, at.from);
                        postponed.push((succ.index(), at));
                    }
                }
                true
            };
            for event in events.iter_mut().rev() {
                match *event {
                    Event::Nothing => {}
                    Event::Read { place, .. } => add(&mut read, place),
                    Event::Write(place) => add(&mut written, place),
                    Event::WriteAll(regs) => {
                        for reg in members(regs) {
                            add(&mut written, (first_reg + reg) as Place);
                        }
                    }
                    Event::Move(at) => {
                        if postpone(at, &mut read, &mut written) {
                            *event = Event::Nothing;
                        }
                        left -= 1;
                        if left == 0 {
                            break;
                        }
                    }
                }
            }
            let mut starting = mem::take(&mut first[block]);
            for index in (0..starting.len()).rev() {
                if postpone(starting[index], &mut read, &mut written) {
                    starting.remove(index);
                }
            }
            first[block] = starting;
            any |= !postponed.is_empty();
            for succ in succs {
                let insts = self.vcode.block_insns(*succ);
                let point = ProgPoint::before(insts.first());
                let mine = postponed.iter().rev().filter(|(to, _)| *to == succ.index());
                first[succ.index()].splice(0..0, mine.map(|&(_, at)| Move { point, ..at }));
            }
        }
        if any {
            let old = mem::take(&mut self.code.events);
            self.code.events.reserve(old.len());
            let mut start = 0;
            for (moves, end) in first.iter().zip(&mut self.code.ends) {
                self.code
                    .events
                    .extend(moves.iter().map(|&at| Event::Move(at)));
                let kept = old[start..*end as usize].iter();
                self.code
                    .events
                    .extend(kept.filter(|event| !matches!(event, Event::Nothing)));
                start = *end as usize;
                *end = self.code.events.len() as u32;
            }
        }
        any
    }
}

/// Clean up the moves of `output`, an allocation of `vcode`'s registers.
pub fn clean<I: VCodeInst>(vcode: &VCode<I>, output: &mut Output) {
    // Labels name places that this would change.
    if !enabled() || output.edits.is_empty() || !output.debug_locations.is_empty() {
        return;
    }
    let places = Places::new(output);
    if places.len() >= usize::from(NONE) || places.num_regs() > Regs::BITS as usize {
        return;
    }
    let mut slot_sizes = vec![0_u8; output.num_spillslots];
    for (_, Edit::Move { from, to }) in &output.edits {
        let class = from
            .as_reg()
            .or(to.as_reg())
            .expect("one side is a register")
            .class();
        for slot in [from, to].into_iter().filter_map(|place| place.as_stack()) {
            slot_sizes[slot.index()] = vcode.spillslot_size(class) as u8;
        }
    }
    let code = Code::new(vcode, output, &places, &mut slot_sizes);
    let mut cleanup = Cleanup {
        vcode,
        places,
        allocs: &mut output.allocs,
        code,
    };
    cleanup.forward_copies();
    let live_in = cleanup.drop_unread();
    if cleanup.postpone(live_in) && cleanup.forward_copies() {
        cleanup.drop_unread();
    }
    let Cleanup { places, code, .. } = cleanup;
    output.edits.clear();
    let mut in_use = vec![0; places.len().div_ceil(64)];
    for event in &code.events {
        match *event {
            Event::Read { place, .. } | Event::Write(place) => add(&mut in_use, place),
            Event::WriteAll(_) | Event::Nothing => {}
            Event::Move(Move { point, from, to }) => {
                add(&mut in_use, from);
                add(&mut in_use, to);
                let (from, to) = (places.all[usize::from(from)], places.all[usize::from(to)]);
                output.edits.push((point, Edit::Move { from, to }));
            }
        }
    }
    for (size, &place) in slot_sizes.iter_mut().zip(&places.slots) {
        if place != NONE && !has(&in_use, place) {
            *size = 0;
        }
    }
    close_gaps(&slot_sizes, output);
}

/// Number the spill slots again without those that nothing uses anymore.
/// `sizes` has the size of each, 0 if it is not used.
fn close_gaps(sizes: &[u8], output: &mut Output) {
    let mut slots = vec![SpillSlot::invalid(); sizes.len()];
    let mut next = 0;
    // The larger ones are aligned to their size: first, so that they leave no
    // gaps.
    for larger in [true, false] {
        for (slot, &size) in sizes.iter().enumerate() {
            if size != 0 && (size > 1) == larger {
                slots[slot] = SpillSlot::new(next);
                next += usize::from(size);
            }
        }
    }
    if next == output.num_spillslots {
        return;
    }
    output.num_spillslots = next;
    let number = |place: &mut Allocation| {
        if let Some(slot) = place.as_stack() {
            *place = Allocation::stack(slots[slot.index()]);
        }
    };
    output.allocs.iter_mut().for_each(number);
    for (_, Edit::Move { from, to }) in &mut output.edits {
        number(from);
        number(to);
    }
}
