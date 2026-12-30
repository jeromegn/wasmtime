//! Offscript: one register for a function's context throughout.
//!
//! Wasm code uses its `VMContext` all the time: for globals, for imports, and
//! as an argument of every call. Every call takes it in the same registers and
//! clobbers them. To the register allocator that is one long live range with
//! conflicting fixed uses, which it splits at each of them and, in a large
//! function, leaves in a spill slot. Most calls then reload it two or three
//! times, 5 bytes each.
//!
//! A function that uses its context a lot reserves a callee-saved register for
//! it instead (`ABIMachineSpec::context_home_reg`). The prologue saves the
//! register like any other the function writes, then the context moves there.
//! Addresses name it directly (`Lower::home_reg`), and any other use gets a
//! copy of its own (`Lower::put_value_in_regs`).
//!
//! An exception handler starts with no register but the stack and frame
//! pointers intact. The unwinder needs the context in a stack slot anyway for
//! a call with handlers, so each handler fills the register from there again.
//! Such calls clobber every register as far as the allocator knows, so these
//! functions gain the most: nothing else stays in a register across one.

use crate::FxHashSet;
use crate::ir::{ArgumentPurpose, Block, ExceptionTableItem, Function, Value};

/// The fewest uses and calls outside cold blocks that are worth saving a
/// register and moving the context there.
fn least() -> Option<(usize, usize)> {
    #[cfg(feature = "std")]
    {
        static LEAST: std::sync::OnceLock<Option<(usize, usize)>> = std::sync::OnceLock::new();
        *LEAST.get_or_init(|| match std::env::var("OFFSCRIPT_CONTEXT_HOME") {
            Ok(least) => {
                let (uses, calls) = least.split_once([',', ':'])?;
                Some((uses.parse().ok()?, calls.parse().ok()?))
            }
            Err(_) => Some((8, 3)),
        })
    }
    #[cfg(not(feature = "std"))]
    {
        Some((8, 3))
    }
}

/// A register for the context throughout a function.
pub struct ContextHome {
    /// The parameter that holds the context.
    pub context: Value,
    /// The blocks that an exception can continue in. Each of them moves the
    /// context to its register again.
    pub handlers: FxHashSet<Block>,
}

/// Whether the function should have one.
pub fn plan(f: &Function) -> Option<ContextHome> {
    let (least_uses, least_calls) = least()?;
    if f.dfg.values_labels.is_some() {
        return None;
    }
    let index = f.signature.special_param_index(ArgumentPurpose::VMContext)?;
    let context = f.dfg.block_params(f.layout.entry_block()?)[index];
    let mut handlers = FxHashSet::default();
    let (mut uses, mut calls) = (0, 0);
    for block in f.layout.blocks() {
        let cold = f.layout.is_cold(block);
        for inst in f.layout.block_insts(block) {
            if let Some(table) = f.dfg.insts[inst].exception_table() {
                for item in f.dfg.exception_tables[table].items() {
                    if let ExceptionTableItem::Tag(_, call) | ExceptionTableItem::Default(call) =
                        item
                    {
                        handlers.insert(call.block(&f.dfg.value_lists));
                    }
                }
            }
            if cold {
                continue;
            }
            calls += usize::from(f.dfg.insts[inst].opcode().is_call());
            let args = f.dfg.inst_args(inst).iter();
            uses += args
                .filter(|&&arg| f.dfg.resolve_aliases(arg) == context)
                .count();
        }
    }
    (uses >= least_uses && calls >= least_calls).then_some(ContextHome { context, handlers })
}
