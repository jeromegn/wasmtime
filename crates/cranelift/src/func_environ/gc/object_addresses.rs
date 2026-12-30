//! Offscript: recompute native object addresses where paths join.
//!
//! An inline allocation passes both the new object's reference and its native
//! address to the block where its fast and slow path meet, so the stores that
//! initialize the object go through an address that each path computed: two
//! loads of the heap's base and an addition on x64. A backend that keeps the
//! base in a segment register (`Tunables::gc_heap_segment`) addresses an
//! object by its reference alone, but only if it sees the sum. This pass
//! replaces such a block parameter with the sum.

use crate::alias_region::AliasRegions;
use cranelift_codegen::cursor::{Cursor, FuncCursor};
use cranelift_codegen::entity::SecondaryMap;
use cranelift_codegen::ir::{self, InstBuilder};
use smallvec::{SmallVec, smallvec};

/// A block parameter that may be the native address of another parameter.
struct Candidate {
    block: ir::Block,
    /// The address's position among the parameters.
    address: usize,
    /// The positions of the `i32` parameters that may be its reference: those
    /// that were so far on every edge into the block.
    references: SmallVec<[usize; 4]>,
}

/// More additions than an object's address has; bounds the walk.
const MAX_ADDS: usize = 6;

/// Replace each `i64` block parameter that is the heap's base plus another,
/// `i32` parameter on every edge into its block with that sum. Such a value is
/// the address of something in the heap, which a 32-bit index can reach, so
/// the sum of the two does not wrap.
pub(crate) fn recompute_object_addresses(ptr_size: u8, func: &mut ir::Function) {
    let Some(segment) = func.segment_base else {
        return;
    };
    let Some(vmctx) = func.special_param(ir::ArgumentPurpose::VMContext) else {
        return;
    };
    if !enabled() {
        return;
    }
    let entry = func.layout.entry_block();
    let mut candidates = Vec::new();
    // The first candidate of each block, plus one.
    let mut first = SecondaryMap::<ir::Block, u32>::new();
    for block in func.layout.blocks().filter(|&block| Some(block) != entry) {
        let params = func.dfg.block_params(block);
        let of_type = |ty| -> SmallVec<[usize; 4]> {
            (0..params.len())
                .filter(|&index| func.dfg.value_type(params[index]) == ty)
                .collect()
        };
        for address in of_type(ir::types::I64) {
            let references = of_type(ir::types::I32);
            if references.is_empty() {
                break;
            }
            candidates.push(Candidate {
                block,
                address,
                references,
            });
            if first[block] == 0 {
                first[block] = u32::try_from(candidates.len()).unwrap();
            }
        }
    }
    if candidates.is_empty() {
        return;
    }

    let mut branches = SecondaryMap::<ir::Block, SmallVec<[ir::Inst; 2]>>::new();
    for block in func.layout.blocks() {
        let Some(inst) = func.layout.last_inst(block) else {
            continue;
        };
        for call in func.dfg.insts[inst]
            .branch_destination(&func.dfg.jump_tables, &func.dfg.exception_tables)
        {
            let target = call.block(&func.dfg.value_lists);
            let Some(start) = first[target].checked_sub(1) else {
                continue;
            };
            if branches[target].last() != Some(&inst) {
                branches[target].push(inst);
            }
            let args: SmallVec<[_; 4]> = call
                .args(&func.dfg.value_lists)
                .map(|arg| arg.as_value())
                .collect();
            for candidate in candidates[start as usize..]
                .iter_mut()
                .take_while(|candidate| candidate.block == target)
            {
                if candidate.references.is_empty() {
                    continue;
                }
                let sum = args[candidate.address]
                    .and_then(|address| heap_offset(&func.dfg, segment, address));
                candidate.references.retain(|&mut reference| {
                    sum.is_some()
                        && args[reference].map(|value| terms(&func.dfg, value, 0)) == sum
                });
            }
        }
    }
    candidates.retain(|candidate| !candidate.references.is_empty());
    if candidates.is_empty() {
        return;
    }

    let mut regions = AliasRegions::new(ptr_size);
    let store_context = regions.vmctx().store_context().to_deferred_load(func);
    let heap_base = regions.vmstore_context_gc_heap_base_load(
        func,
        ir::MemFlagsData::trusted().with_readonly().with_can_move(),
    );
    let params: SmallVec<[_; 4]> = candidates
        .iter()
        .map(|candidate| {
            let params = func.dfg.block_params(candidate.block);
            (params[candidate.address], params[candidate.references[0]])
        })
        .collect();
    // From the last parameter to the first, so that positions stay valid.
    for (candidate, &(address, reference)) in candidates.iter().zip(&params).rev() {
        let block = candidate.block;
        let mut cursor = FuncCursor::new(func).at_first_insertion_point(block);
        if let Some(inst) = cursor.current_inst() {
            cursor.set_srcloc(cursor.func.srcloc(inst));
        }
        let context = store_context.emit(&mut cursor, vmctx);
        let base = heap_base.emit(&mut cursor, context);
        let offset = cursor.ins().uextend(ir::types::I64, reference);
        let sum = cursor.ins().iadd(base, offset);
        func.dfg.remove_block_param(address);
        func.dfg.change_to_alias(address, sum);
        for &inst in &branches[block] {
            let dfg = &mut func.dfg;
            for call in dfg.insts[inst]
                .branch_destination_mut(&mut dfg.jump_tables, &mut dfg.exception_tables)
            {
                if call.block(&dfg.value_lists) == block {
                    call.remove(candidate.address, &mut dfg.value_lists);
                }
            }
        }
    }
}

/// `OFFSCRIPT_OBJECT_ADDRESSES=0` keeps the parameters, for measurement.
fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OFFSCRIPT_OBJECT_ADDRESSES").as_deref() != Ok("0"))
}

/// The value and the constant that the `i32` value plus `offset` adds.
fn terms(dfg: &ir::DataFlowGraph, value: ir::Value, offset: i64) -> (ir::Value, u32) {
    let mut value = dfg.resolve_aliases(value);
    let mut offset = offset as u32;
    for _ in 0..MAX_ADDS {
        let Some((x, y)) = addition(dfg, value) else {
            break;
        };
        let (term, constant) = match (constant(dfg, x), constant(dfg, y)) {
            (_, Some(constant)) => (x, constant),
            (Some(constant), _) => (y, constant),
            _ => break,
        };
        value = term;
        offset = offset.wrapping_add(constant as u32);
    }
    (value, offset)
}

/// The `i32` value and the constant whose sum `address` adds to the heap's
/// base.
fn heap_offset(
    dfg: &ir::DataFlowGraph,
    segment: ir::SegmentBase,
    address: ir::Value,
) -> Option<(ir::Value, u32)> {
    let mut offset = 0i64;
    let mut base = false;
    let mut reference = None;
    let mut stack: SmallVec<[ir::Value; 8]> = smallvec![address];
    let mut adds = 0;
    while let Some(value) = stack.pop() {
        let value = dfg.resolve_aliases(value);
        if let Some((x, y)) = addition(dfg, value)
            && adds < MAX_ADDS
        {
            adds += 1;
            stack.extend([x, y]);
        } else if let Some(constant) = constant(dfg, value) {
            offset = offset.checked_add(constant)?;
        } else if !base && is_heap_base(dfg, segment, value) {
            base = true;
        } else if let ir::InstructionData::Unary {
            opcode: ir::Opcode::Uextend,
            arg,
        } = dfg.insts[dfg.value_def(value).inst()?]
            && reference.is_none()
            && dfg.value_type(arg) == ir::types::I32
        {
            reference = Some(arg);
        } else {
            return None;
        }
    }
    (base && u32::try_from(offset).is_ok()).then_some(())?;
    Some(terms(dfg, reference?, offset))
}

fn is_heap_base(dfg: &ir::DataFlowGraph, segment: ir::SegmentBase, value: ir::Value) -> bool {
    let Some(inst) = dfg.value_def(value).inst() else {
        return false;
    };
    let ir::InstructionData::Load {
        opcode: ir::Opcode::Load,
        flags,
        offset,
        ..
    } = dfg.insts[inst]
    else {
        return false;
    };
    let flags = dfg.mem_flags[flags];
    i32::from(offset) == segment.offset
        && flags.readonly()
        && flags
            .alias_region()
            .is_some_and(|region| dfg.alias_regions[region].user_id == segment.region)
}

fn addition(dfg: &ir::DataFlowGraph, value: ir::Value) -> Option<(ir::Value, ir::Value)> {
    match dfg.insts[dfg.value_def(value).inst()?] {
        ir::InstructionData::Binary {
            opcode: ir::Opcode::Iadd,
            args: [x, y],
        } => Some((dfg.resolve_aliases(x), dfg.resolve_aliases(y))),
        _ => None,
    }
}

fn constant(dfg: &ir::DataFlowGraph, value: ir::Value) -> Option<i64> {
    match dfg.insts[dfg.value_def(value).inst()?] {
        ir::InstructionData::UnaryImm {
            opcode: ir::Opcode::Iconst,
            imm,
        } => Some(imm.bits()),
        _ => None,
    }
}
