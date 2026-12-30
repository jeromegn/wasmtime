//! Offscript: keep the cost of a rare call on the path that makes it.
//!
//! A runtime helper usually answers from a cache and calls something only
//! when that fails. A call anywhere in it still costs every run: values that
//! are live across the call take callee-saved registers, which the prologue
//! saves, and GC references are spilled where they are defined.
//!
//! Cold blocks avoid both: calls in them save the registers that are live
//! (`CallInfo::cold_saves`) and the safepoint pass spills references right
//! before them. This pass marks blocks with calls cold where that costs about
//! as much as the ordinary scheme even if the call always runs, and nothing
//! when it does not:
//!
//! * the function has a path from its entry to a return without any call,
//! * no path through the block makes more than `MAX_CHAIN` calls, so a value
//!   is not saved again and again, and
//! * the block is not in a loop, and no path through it enters a loop that
//!   calls, whose values need a callee-saved register or a spill anyway.
//!
//! Blocks with calls are also the unlikely ones by the usual static
//! prediction, which decides where they go without a measured block layout.

use cranelift_codegen::entity::SecondaryMap;
use cranelift_codegen::ir::{self, Opcode};
use smallvec::SmallVec;

/// The most calls on a path through a marked block.
const MAX_CHAIN: u32 = 2;
/// More calls than any limit: a loop, or a call that cannot be marked.
const MANY: u32 = 1 << 16;
const UNVISITED: u32 = u32::MAX;

fn max_chain() -> u32 {
    // `OFFSCRIPT_RARE_CALLS=0` turns the pass off, for measurement.
    static CHAIN: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *CHAIN.get_or_init(|| {
        std::env::var("OFFSCRIPT_RARE_CALLS")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(MAX_CHAIN)
    })
}

/// How many calls that return to it a block makes.
fn calls(func: &ir::Function, block: ir::Block) -> u32 {
    let mut calls = 0;
    for inst in func.layout.block_insts(block) {
        match func.dfg.insts[inst].opcode() {
            Opcode::Call | Opcode::CallIndirect => calls += 1,
            // Exception edges restore no registers.
            Opcode::TryCall | Opcode::TryCallIndirect => return MANY,
            _ => {}
        }
    }
    calls
}

/// Mark blocks whose calls look rare cold. The function must be complete.
pub fn mark_rare_calls(func: &mut ir::Function) {
    let max_chain = max_chain();
    if max_chain == 0 {
        return;
    }
    let Some(entry) = func.layout.entry_block() else {
        return;
    };
    let mut own: SecondaryMap<ir::Block, u32> = SecondaryMap::new();
    let mut candidates = false;
    for block in func.layout.blocks() {
        if !func.layout.is_cold(block) {
            own[block] = calls(func, block);
            candidates |= (1..=max_chain).contains(&own[block]);
        }
    }
    if !candidates || own[entry] != 0 {
        return;
    }

    // Is there a way to a return without a call? Most functions that are not
    // cached fast paths stop here.
    let mut seen: SecondaryMap<ir::Block, bool> = SecondaryMap::new();
    let mut work: SmallVec<[ir::Block; 32]> = SmallVec::new();
    let mut returns = false;
    seen[entry] = true;
    work.push(entry);
    while let Some(block) = work.pop() {
        let last = func.layout.last_inst(block).unwrap();
        returns |= matches!(
            func.dfg.insts[last].opcode(),
            Opcode::Return | Opcode::ReturnCall | Opcode::ReturnCallIndirect
        );
        if returns {
            break;
        }
        for next in func.block_successors(block) {
            if !seen[next] && own[next] == 0 && !func.layout.is_cold(next) {
                seen[next] = true;
                work.push(next);
            }
        }
    }
    if !returns {
        return;
    }

    // Reverse postorder.
    let mut number: SecondaryMap<ir::Block, u32> = SecondaryMap::with_default(UNVISITED);
    let mut order: Vec<ir::Block> = Vec::new();
    let mut stack: Vec<(ir::Block, SmallVec<[ir::Block; 2]>)> = Vec::new();
    let mut entered: SecondaryMap<ir::Block, bool> = SecondaryMap::new();
    entered[entry] = true;
    stack.push((entry, func.block_successors(entry).collect()));
    while let Some((block, successors)) = stack.last_mut() {
        if let Some(next) = successors.pop() {
            if !entered[next] {
                entered[next] = true;
                stack.push((next, func.block_successors(next).collect()));
            }
        } else {
            order.push(*block);
            stack.pop();
        }
    }
    order.reverse();
    for (at, &block) in order.iter().enumerate() {
        number[block] = at as u32;
    }

    // A back edge closes a loop whose blocks are numbered between its ends.
    // Others numbered there count as looping too.
    let mut loop_end = 0;
    let mut latest: Vec<u32> = vec![0; order.len()];
    for (at, &block) in order.iter().enumerate() {
        for next in func.block_successors(block) {
            let to = number[next] as usize;
            if to <= at {
                latest[to] = latest[to].max(at as u32 + 1);
            }
        }
    }
    let mut weight: Vec<u32> = Vec::with_capacity(order.len());
    for (at, &block) in order.iter().enumerate() {
        loop_end = loop_end.max(latest[at]);
        let looping = (at as u32) < loop_end;
        weight.push(if own[block] != 0 && looping { MANY } else { own[block].min(MANY) });
    }

    // The most calls on a path up to and from each block, ignoring back edges.
    let mut before: Vec<u32> = weight.clone();
    for (at, &block) in order.iter().enumerate() {
        for next in func.block_successors(block) {
            let to = number[next] as usize;
            if to > at {
                before[to] = before[to].max((before[at] + weight[to]).min(MANY));
            }
        }
    }
    let mut after: Vec<u32> = weight.clone();
    for (at, &block) in order.iter().enumerate().rev() {
        for next in func.block_successors(block) {
            let to = number[next] as usize;
            if to > at {
                after[at] = after[at].max((after[to] + weight[at]).min(MANY));
            }
        }
    }
    for (at, &block) in order.iter().enumerate() {
        if weight[at] != 0 && before[at] + after[at] - weight[at] <= max_chain {
            func.layout.set_cold(block);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cranelift_codegen::cursor::{Cursor, FuncCursor};
    use cranelift_codegen::ir::InstBuilder;

    /// Blocks as (calls, successors); no successor is a return. Gives the
    /// numbers of the blocks marked cold.
    fn cold(blocks: &[(u32, &[u32])]) -> Vec<u32> {
        let mut func = ir::Function::new();
        let sig = func.import_signature(ir::Signature::new(cranelift_codegen::isa::CallConv::Tail));
        let name = ir::ExternalName::testcase("callee");
        let callee = func.import_function(ir::ExtFuncData {
            name,
            signature: sig,
            colocated: true,
            patchable: false,
        });
        for _ in blocks {
            func.dfg.make_block();
        }
        let block = ir::Block::from_u32;
        for (at, (calls, next)) in blocks.iter().enumerate() {
            func.layout.append_block(block(at as u32));
            let mut pos = FuncCursor::new(&mut func).at_bottom(block(at as u32));
            for _ in 0..*calls {
                pos.ins().call(callee, &[]);
            }
            match **next {
                [] => {
                    pos.ins().return_(&[]);
                }
                [to] => {
                    pos.ins().jump(block(to), &[]);
                }
                [then, other] => {
                    let value = pos.ins().iconst(ir::types::I32, 0);
                    pos.ins().brif(value, block(then), &[], block(other), &[]);
                }
                _ => unreachable!(),
            }
        }
        mark_rare_calls(&mut func);
        (0..blocks.len() as u32)
            .filter(|&at| func.layout.is_cold(block(at)))
            .collect()
    }

    #[test]
    fn a_miss_beside_a_call_free_hit_is_cold() {
        // Hit returns; the miss calls and returns or joins the hit.
        assert_eq!(cold(&[(0, &[1, 2]), (0, &[]), (1, &[])]), [2]);
        assert_eq!(cold(&[(0, &[1, 2]), (0, &[]), (1, &[1])]), [2]);
        // Two calls on one path, in one block or two.
        assert_eq!(cold(&[(0, &[1, 2]), (0, &[]), (2, &[])]), [2]);
        assert_eq!(cold(&[(0, &[1, 2]), (0, &[]), (1, &[3]), (1, &[])]), [2, 3]);
    }

    #[test]
    fn calls_on_every_path_stay_hot() {
        assert_eq!(cold(&[(1, &[1, 2]), (0, &[]), (1, &[])]), []);
        assert_eq!(cold(&[(0, &[1, 2]), (1, &[3]), (1, &[3]), (0, &[])]), []);
    }

    #[test]
    fn long_chains_and_loops_stay_hot() {
        // Three calls in a row, but the short miss beside them is marked.
        let chain: &[(u32, &[u32])] =
            &[(0, &[1, 2]), (0, &[3, 4]), (3, &[]), (0, &[]), (1, &[])];
        assert_eq!(cold(chain), [4]);
        // 2 loops around a call, and 4 calls on the way into it.
        let looping: &[(u32, &[u32])] =
            &[(0, &[1, 4]), (0, &[]), (1, &[3]), (0, &[2, 1]), (1, &[2])];
        assert_eq!(cold(looping), []);
        // A loop without calls does not matter.
        let quiet: &[(u32, &[u32])] = &[(0, &[1, 2]), (0, &[1, 3]), (1, &[3]), (0, &[])];
        assert_eq!(cold(quiet), [2]);
    }
}
