//! Offscript: registers for a function's constants throughout.
//!
//! Wasm code uses its `VMContext` all the time: for globals, for imports, and
//! as an argument of every call. Every call takes it in the same registers and
//! clobbers them. To the register allocator that is one long live range with
//! conflicting fixed uses, which it splits at each of them and, in a large
//! function, leaves in a spill slot. Most calls then reload it two or three
//! times, 5 bytes each.
//!
//! A function that uses its context a lot reserves a callee-saved register for
//! it instead (`ABIMachineSpec::context_home_regs`). The prologue saves the
//! register like any other the function writes, then the context moves there.
//! Addresses name it directly (`Lower::home_reg`), and any other use gets a
//! copy of its own (`Lower::put_value_in_regs`).
//!
//! The constants that a function reads from its context the most get the next
//! registers: loads from the context, or from an address that is one itself,
//! that are free to move to the function's entry. Such are the context that
//! the calls to another instance pass, and imported constants.
//!
//! An exception handler starts with no register but the stack and frame
//! pointers intact. The unwinder needs the context in a stack slot anyway for
//! a call with handlers, so each handler fills the registers from there again.
//! Such calls clobber every register as far as the allocator knows, so these
//! functions gain the most: they save every callee-saved register, and nothing
//! else stays in one across a call.
//!
//! A function that switches stacks has none of this. Its registers are whatever
//! the other stack left in them when it switches back, callee-saved or not.
//!
//! When a profile guides the compilation, what counts is how often uses and
//! calls run. A function that mostly returns before its first call then keeps
//! its context in the register it came in.

use crate::FxHashMap;
use crate::FxHashSet;
use crate::entity::SecondaryMap;
use crate::ir::{
    ArgumentPurpose, Block, ExceptionTableItem, Function, InstructionData, Opcode, Type, Value,
};
use crate::machinst::BlockLoweringOrder;
use alloc::vec::Vec;

/// One run of a function's entry, the unit that uses and calls are counted in.
const ONE: u64 = 16;

/// When a constant is worth a register without a profile: every block that is
/// not cold counts as running once.
#[derive(Clone, Copy)]
struct Least {
    /// The fewest uses and calls outside cold blocks that are worth saving a
    /// register and moving the context there.
    uses: u64,
    calls: u64,
    /// The fewest uses of any other constant, in a function that saves all
    /// registers and in one that does not.
    saved: u64,
    unsaved: u64,
    /// The most registers for constants in either.
    most_saved: usize,
    most_unsaved: usize,
}

/// The limits without a profile. The environment variable
/// `OFFSCRIPT_CONTEXT_HOME` replaces the first of them, for tests:
/// `most_saved:most_unsaved:uses:calls:saved:unsaved`. No register at all turns
/// this off.
fn least() -> Option<Least> {
    static DEFAULT: Least = Least {
        uses: 8,
        calls: 3,
        saved: 4,
        unsaved: 8,
        most_saved: 4,
        most_unsaved: 2,
    };
    #[cfg(feature = "std")]
    {
        static LEAST: std::sync::OnceLock<Option<Least>> = std::sync::OnceLock::new();
        *LEAST.get_or_init(|| match std::env::var("OFFSCRIPT_CONTEXT_HOME") {
            Ok(text) => {
                let mut least = DEFAULT;
                let mut text = text.split(':');
                for field in [&mut least.most_saved, &mut least.most_unsaved] {
                    *field = text.next()?.parse().ok()?;
                }
                let mut fields = [
                    &mut least.uses,
                    &mut least.calls,
                    &mut least.saved,
                    &mut least.unsaved,
                ];
                for (field, text) in fields.iter_mut().zip(text) {
                    **field = text.parse().ok()?;
                }
                (least.most_saved > 0).then_some(least)
            }
            Err(_) => Some(DEFAULT),
        })
    }
    #[cfg(not(feature = "std"))]
    {
        Some(DEFAULT)
    }
}

/// Registers for constants throughout a function.
pub struct ContextHome {
    /// The parameter that holds the context.
    pub context: Value,
    /// The blocks that an exception can continue in. Each of them fills the
    /// registers again.
    pub handlers: FxHashSet<Block>,
    /// How to compute the constant in each register after the first, which
    /// holds the context.
    pub loads: Vec<HomeLoad>,
    /// Which register holds a value, counted from 1.
    homes: SecondaryMap<Value, u8>,
}

/// A constant that is read from memory.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct HomeLoad {
    /// Its type.
    pub ty: Type,
    /// Where it is: load a pointer from each offset but the last from what
    /// the previous one gave, starting with the context.
    pub path: smallvec::SmallVec<[i32; 2]>,
}

impl ContextHome {
    /// The index of the register that always holds the value.
    pub fn home(&self, value: Value) -> Option<usize> {
        usize::from(self.homes[value]).checked_sub(1)
    }
}

/// The same with a profile. Saving and restoring a register and filling it
/// takes three instructions, and a call makes the function read its context
/// again about twice.
const GUIDED: Least = Least {
    uses: 4,
    calls: 2,
    saved: 2,
    unsaved: 5,
    most_saved: 4,
    most_unsaved: 2,
};

/// Which constants should have a register, if any.
pub fn plan(f: &Function, order: &BlockLoweringOrder) -> Option<ContextHome> {
    let mut least = least()?;
    // How often each block runs per run of the entry, from a profile.
    let measured = order.weights().map(|weights| {
        let runs = weights[0].max(1);
        let mut measured = SecondaryMap::<Block, u64>::with_capacity(f.dfg.num_blocks());
        for (block, &weight) in order.lowered_order().iter().zip(weights) {
            if let Some(block) = block.orig_block() {
                measured[block] = weight.saturating_mul(ONE) / runs;
            }
        }
        measured
    });
    if measured.is_some() {
        least = Least {
            most_saved: least.most_saved,
            most_unsaved: least.most_unsaved,
            ..GUIDED
        };
    }
    if f.dfg.values_labels.is_some() {
        return None;
    }
    let index = f
        .signature
        .special_param_index(ArgumentPurpose::VMContext)?;
    let context = f.dfg.block_params(f.layout.entry_block()?)[index];
    let mut handlers = FxHashSet::default();
    let mut calls = 0;
    // How often each value is used.
    let mut uses = SecondaryMap::<Value, u64>::with_capacity(f.dfg.num_values());
    let mut constants = Vec::<HomeLoad>::new();
    let mut ids = FxHashMap::<HomeLoad, usize>::default();
    // The loads of each, by result.
    let mut loads = Vec::<(Value, usize)>::new();
    let mut known = FxHashMap::<Value, usize>::default();
    for block in f.layout.blocks() {
        let runs = match &measured {
            Some(measured) => measured[block],
            None if f.layout.is_cold(block) => 0,
            None => ONE,
        };
        for inst in f.layout.block_insts(block) {
            let data = &f.dfg.insts[inst];
            // Another stack changes every register and does not restore them
            // like a callee, and the allocator cannot save these.
            if data.opcode() == Opcode::StackSwitch {
                return None;
            }
            if let Some(table) = data.exception_table() {
                for item in f.dfg.exception_tables[table].items() {
                    if let ExceptionTableItem::Tag(_, call) | ExceptionTableItem::Default(call) =
                        item
                    {
                        handlers.insert(call.block(&f.dfg.value_lists));
                    }
                }
            }
            if let InstructionData::Load {
                opcode: Opcode::Load,
                arg,
                flags,
                offset,
            } = *data
                && let result = f.dfg.first_result(inst)
                && let ty = f.dfg.value_type(result)
                && (ty == crate::ir::types::I64 || ty == crate::ir::types::I32)
                && let flags = f.dfg.mem_flags[flags]
                && flags.readonly()
                && flags.can_move()
                && flags.notrap()
                && let arg = f.dfg.resolve_aliases(arg)
                && let Some(mut path) = if arg == context {
                    Some(smallvec::smallvec![])
                } else {
                    known.get(&arg).map(|&id| constants[id].path.clone())
                }
                && path.len() < 2
            {
                path.push(offset.into());
                let constant = HomeLoad { ty, path };
                let id = *ids.entry(constant).or_insert_with_key(|constant| {
                    constants.push(constant.clone());
                    constants.len() - 1
                });
                known.insert(result, id);
                loads.push((result, id));
            }
            if runs == 0 {
                continue;
            }
            // Nothing happens after a tail call.
            if data.opcode().is_call() && !data.opcode().is_return() {
                calls += runs;
            }
            for &arg in f.dfg.inst_args(inst) {
                uses[f.dfg.resolve_aliases(arg)] += runs;
            }
        }
    }
    if uses[context] < least.uses * ONE || calls < least.calls * ONE {
        return None;
    }
    let mut homes = SecondaryMap::with_capacity(f.dfg.num_values());
    homes[context] = 1;
    let mut total = alloc::vec![0u64; constants.len()];
    for &(value, id) in &loads {
        total[id] += uses[value];
    }
    let (fewest, most) = if handlers.is_empty() {
        (least.unsaved, least.most_unsaved)
    } else {
        (least.saved, least.most_saved)
    };
    let mut chosen = Vec::new();
    while chosen.len() + 1 < most {
        // Reading one through a pointer takes two loads at each use.
        let gain = |id: usize| total[id] * constants[id].path.len() as u64;
        let Some(best) = (0..constants.len()).max_by_key(|&id| (gain(id), core::cmp::Reverse(id)))
        else {
            break;
        };
        if total[best] < fewest * ONE {
            break;
        }
        chosen.push(best);
        total[best] = 0;
        // The loads of the pointer to it are gone.
        if let [pointer, _] = constants[best].path[..] {
            let pointer = HomeLoad {
                ty: crate::ir::types::I64,
                path: smallvec::smallvec![pointer],
            };
            if let Some(&id) = ids.get(&pointer) {
                let fewer = loads.iter().filter(|&&(_, id)| id == best).count() as u64;
                total[id] = total[id].saturating_sub(fewer * ONE);
            }
        }
    }
    for &(value, id) in &loads {
        if let Some(index) = chosen.iter().position(|&chosen| chosen == id) {
            homes[value] = index as u8 + 2;
        }
    }
    Some(ContextHome {
        context,
        handlers,
        loads: chosen.iter().map(|&id| constants[id].clone()).collect(),
        homes,
    })
}
