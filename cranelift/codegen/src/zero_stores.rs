//! Offscript: store zeros into heap objects sixteen bytes at a time.
//!
//! A new object gets one store per field, and most fields of a large scope or
//! async frame are null at first. On x64 such a store is 9 to 12 bytes of code
//! for 4 bytes of zeros. Code that runs once per request misses the caches on
//! every line, so its size is its cost.
//!
//! This pass runs after the egraph pass, which forwards a field's value from
//! its own store, and replaces adjacent zero stores to one object by vector
//! stores, or a pair by a 64-bit store. It only looks at memory relative to
//! `FunctionStencil::segment_base`: an access there never traps, so nobody
//! sees some of the stores without the others.

use crate::cursor::{Cursor, FuncCursor};
use crate::inst_predicates::is_pure_for_egraph;
use crate::ir::{
    DataFlowGraph, Endianness, Function, Inst, InstBuilder, InstructionData, MemFlagsData, Opcode,
    SegmentBase, Value, types,
};
use crate::isa::CallConv;
use alloc::vec::Vec;
use smallvec::{SmallVec, smallvec};

/// More additions than an object's address has; bounds the walk.
const MAX_ADDS: usize = 6;
/// The bytes of a vector store.
const VECTOR: i64 = 16;

/// What an address adds to the segment's base besides a constant, in the order
/// of the values' numbers.
type Terms = SmallVec<[Value; 2]>;

struct Store {
    inst: Inst,
    /// From the sum of the run's terms.
    offset: i64,
    size: i64,
    /// What the store writes, if that is a constant.
    constant: Option<i64>,
}

/// Stores to one object with nothing between them that could tell in which
/// order they run.
#[derive(Default)]
struct Run {
    terms: Terms,
    stores: Vec<Store>,
    /// Where the last of the stores ends.
    end: i64,
    zeros: usize,
}

/// Merge the zero stores of each block.
pub(crate) fn run(func: &mut Function) {
    let Some(segment) = func.segment_base else {
        return;
    };
    if !enabled() {
        return;
    }
    // Such a function saves each vector register that it uses.
    let vectors = func.signature.call_conv != CallConv::PreserveAll;
    let mut run = Run::default();
    let mut next_block = func.layout.entry_block();
    while let Some(block) = next_block {
        next_block = func.layout.next_block(block);
        let mut next = func.layout.first_inst(block);
        while let Some(inst) = next {
            next = func.layout.next_inst(inst);
            if is_pure_for_egraph(func, inst) {
                continue;
            }
            let open = !run.stores.is_empty();
            let Some((terms, store)) = store(&func.dfg, segment, inst, open) else {
                run.finish(func, vectors);
                continue;
            };
            if open && (terms != run.terms || run.overlaps(&store)) {
                run.finish(func, vectors);
            }
            let zero = store.constant == Some(0);
            if run.stores.is_empty() {
                if !zero {
                    continue;
                }
                run.terms = terms;
                run.end = i64::MIN;
            }
            run.end = run.end.max(store.offset + store.size);
            run.zeros += usize::from(zero);
            run.stores.push(store);
        }
        run.finish(func, vectors);
    }
}

/// `OFFSCRIPT_ZERO_STORES=0` keeps the stores, for measurement.
fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OFFSCRIPT_ZERO_STORES").as_deref() != Ok("0"))
}

impl Run {
    fn overlaps(&self, store: &Store) -> bool {
        store.offset < self.end
            && self.stores.iter().any(|other| {
                store.offset < other.offset + other.size && other.offset < store.offset + store.size
            })
    }

    /// Merge what can be merged, and start over.
    fn finish(&mut self, func: &mut Function, vectors: bool) {
        if self.zeros > 0 && self.stores.len() > 1 {
            self.merge(func, vectors);
        }
        self.stores.clear();
        self.zeros = 0;
    }

    fn merge(&mut self, func: &mut Function, vectors: bool) {
        let last = self.stores.last().unwrap().inst;
        self.stores.sort_unstable_by_key(|store| store.offset);
        // The address that is closest to the first store without an addition.
        let first = self.stores[0].offset;
        let address = |store: &Store| match func.dfg.insts[store.inst] {
            InstructionData::Store { flags, args, offset, .. } => {
                (args[1], func.dfg.mem_flags[flags], store.offset - i64::from(offset))
            }
            _ => unreachable!(),
        };
        let (address, flags, start) =
            self.stores.iter().map(address).min_by_key(|&(_, _, start)| first.abs_diff(start)).unwrap();
        if i32::try_from(first - start).is_err() || i32::try_from(self.end - start).is_err() {
            return;
        }
        let offset = |at: i64| (at - start) as i32;
        let flags = MemFlagsData::new()
            .with_endianness(Endianness::Little)
            .with_trap_code(flags.trap_code());

        let mut cursor = FuncCursor::new(func).at_inst(last);
        cursor.set_srcloc(cursor.func.srcloc(last));
        let mut vector = None;
        let mut merged: SmallVec<[Inst; 32]> = smallvec![];
        let mut index = 0;
        while index < self.stores.len() {
            let store = &self.stores[index];
            let (end, zeros) = self.zeros_from(index);
            if zeros >= VECTOR && vectors {
                let zero = *vector.get_or_insert_with(|| {
                    let zero = cursor.func.dfg.constants.insert([0; VECTOR as usize][..].into());
                    cursor.ins().vconst(types::F32X4, zero)
                });
                let mut at = 0;
                while at < zeros {
                    // The last one can cover some bytes again.
                    at = at.min(zeros - VECTOR);
                    cursor.ins().store(flags, zero, address, offset(store.offset + at));
                    at += VECTOR;
                }
                merged.extend(self.stores[index..end].iter().map(|store| store.inst));
                index = end;
                continue;
            }
            // A 32-bit constant and a zero, if they fit an immediate. Leave the
            // zero to a vector that needs it.
            index += 1;
            if let Some(high) = self.stores.get(index)
                && (store.size, high.size) == (4, 4)
                && high.offset == store.offset + 4
                && high.constant == Some(0)
                && let Some(low) = store.constant.filter(|&low| i32::try_from(low).is_ok())
                && !(vectors && (VECTOR..VECTOR + 4).contains(&self.zeros_from(index).1))
            {
                let value = cursor.ins().iconst(types::I64, low);
                cursor.ins().store(flags, value, address, offset(store.offset));
                merged.extend([store.inst, high.inst]);
                index += 1;
            }
        }
        for inst in merged {
            func.layout.remove_inst(inst);
        }
    }

    /// The end and the size of the adjacent zeros from the store at `index`.
    fn zeros_from(&self, index: usize) -> (usize, i64) {
        let start = self.stores[index].offset;
        let mut size = 0;
        let mut end = index;
        while let Some(store) = self.stores.get(end)
            && store.constant == Some(0)
            && store.offset == start + size
        {
            size += store.size;
            end += 1;
        }
        (end, size)
    }
}

/// The store of `inst`, if it is one to the segment, and the terms of its
/// address. Other instructions are not pure and finish a run.
fn store(dfg: &DataFlowGraph, segment: SegmentBase, inst: Inst, open: bool) -> Option<(Terms, Store)> {
    let InstructionData::Store { opcode, flags, args: [value, address], offset } = dfg.insts[inst]
    else {
        return None;
    };
    let size = match opcode {
        Opcode::Store => dfg.value_type(value).bytes(),
        Opcode::Istore8 => 1,
        Opcode::Istore16 => 2,
        Opcode::Istore32 => 4,
        _ => return None,
    };
    // As an unsigned number of the store's size.
    let constant = constant(dfg, value)
        .filter(|_| size <= 8 && dfg.mem_flags[flags].explicit_endianness() != Some(Endianness::Big))
        .map(|bits| if size == 8 { bits } else { bits & ((1 << (8 * size)) - 1) });
    // Only a zero starts a run, so nobody asks for the terms of the others.
    if !open && constant != Some(0) {
        return None;
    }
    let mut offset = i64::from(i32::from(offset));
    let mut terms = Terms::new();
    let mut based = false;
    let mut adds = 0;
    let mut stack: SmallVec<[Value; 8]> = smallvec![address];
    while let Some(value) = stack.pop() {
        match dfg.value_def(value).inst().map(|inst| &dfg.insts[inst]) {
            Some(&InstructionData::Binary { opcode: Opcode::Iadd, args }) if adds < MAX_ADDS => {
                adds += 1;
                stack.extend(args);
            }
            Some(&InstructionData::UnaryImm { opcode: Opcode::Iconst, imm }) => {
                offset = offset.checked_add(imm.bits())?;
            }
            Some(&InstructionData::Load { opcode: Opcode::Load, flags, offset, .. })
                if !based
                    && i32::from(offset) == segment.offset
                    && dfg.mem_flags[flags].readonly()
                    && dfg.mem_flags[flags]
                        .alias_region()
                        .is_some_and(|region| dfg.alias_regions[region].user_id == segment.region) =>
            {
                based = true;
            }
            _ => terms.push(value),
        }
    }
    terms.sort_unstable();
    let store = Store { inst, offset, size: size.into(), constant };
    based.then_some((terms, store))
}

fn constant(dfg: &DataFlowGraph, value: Value) -> Option<i64> {
    match dfg.insts[dfg.value_def(value).inst()?] {
        InstructionData::UnaryImm { opcode: Opcode::Iconst, imm } => Some(imm.bits()),
        _ => None,
    }
}
