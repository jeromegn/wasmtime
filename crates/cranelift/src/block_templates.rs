//! Offscript: emission templates of one module, captured while it is compiled
//! with block counters. Laying the same module out by the counts then only
//! repeats the last step of code generation instead of the whole compilation.
//!
//! The owner must replay a set only for the exact Wasm it was recorded from,
//! with an engine whose settings differ in nothing but the block counters. The
//! checks here catch mistakes; they do not prove that two modules are equal.

use cranelift_codegen::ir::function::FunctionParameters;
use cranelift_codegen::ir::{SourceLoc, UserExternalName};
use cranelift_codegen::{BlockEmission, BlockEmissionCache, BlockProfile, CompiledCode};
use std::mem::{self, size_of, size_of_val};
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

/// The strong and weak counts of an `Arc`.
const ARC_HEADER: usize = 2 * size_of::<usize>();
const EMPTY_BYTES: usize = size_of::<BlockTemplates>() + ARC_HEADER;

/// The emission templates of every function that a module defines.
///
/// Use a new set for each recording compilation. A set is all or nothing:
/// native code replaces inlining only when the whole module has it. The set
/// therefore closes for good, and frees its templates, once one function has
/// no template, the limit is reached or a replay fails.
pub struct BlockTemplates {
    limit: usize,
    /// `Module::fixed_type_ids` of the recorded code.
    type_ids: OnceLock<Box<[u32]>>,
    state: Mutex<State>,
    hits: AtomicUsize,
    misses: AtomicUsize,
}

struct State {
    /// Defined functions followed by the optional module startup function.
    /// Empty until the first function is translated.
    slots: Box<[Option<Arc<BlockTemplate>>]>,
    /// Only the last partial group is still uncompressed.
    pending: Vec<usize>,
    pending_bytes: usize,
    last: BlockEmissionCache,
    recorded: usize,
    retained: usize,
    closed: bool,
}

/// What finishing one function needs besides the module itself.
struct BlockTemplate {
    emission: BlockEmission,
    names: Box<[UserExternalName]>,
    base_srcloc: SourceLoc,
    body: Range<u64>,
    needs_gc_heap: bool,
}

/// One function's code, as compiling it without counters would return it.
pub(crate) struct Replayed {
    pub code: CompiledCode,
    pub names: Vec<UserExternalName>,
    pub needs_gc_heap: bool,
}

impl BlockTemplates {
    /// An empty set that retains at most `limit` bytes.
    pub fn new(limit: usize) -> Self {
        BlockTemplates {
            limit,
            type_ids: OnceLock::new(),
            state: Mutex::new(State {
                slots: Box::default(),
                pending: Vec::new(),
                pending_bytes: 0,
                last: BlockEmissionCache::default(),
                recorded: 0,
                retained: EMPTY_BYTES,
                closed: false,
            }),
            hits: AtomicUsize::new(0),
            misses: AtomicUsize::new(0),
        }
    }

    /// Bytes this set retains, without allocator overhead.
    pub fn retained_bytes(&self) -> usize {
        self.state.lock().unwrap().retained
    }

    /// Whether every function that the module defines has a template.
    pub fn is_complete(&self) -> bool {
        self.state.lock().unwrap().is_complete()
    }

    /// How many functions were replayed, and how many attempts failed, over
    /// all compilations. Verification counts as well.
    pub fn replay_counts(&self) -> (usize, usize) {
        (self.hits.load(Relaxed), self.misses.load(Relaxed))
    }

    /// Whether the templates have code with these type indices. The first
    /// function that is recorded decides.
    pub(crate) fn has_type_ids(&self, ids: &[u32], record: bool) -> bool {
        let known = match record {
            true => Some(self.type_ids.get_or_init(|| ids.into())),
            false => self.type_ids.get(),
        };
        known.is_some_and(|known| **known == *ids)
    }

    /// Whether recording another function can still be of use.
    pub(crate) fn is_open(&self) -> bool {
        !self.state.lock().unwrap().closed
    }

    /// Give up on this set and free its templates.
    pub(crate) fn close(&self) {
        let slots = {
            let mut state = self.state.lock().unwrap();
            state.closed = true;
            state.pending = Vec::new();
            state.pending_bytes = 0;
            state.last = BlockEmissionCache::default();
            state.recorded = 0;
            state.retained = EMPTY_BYTES;
            mem::take(&mut state.slots)
        };
        drop(slots);
    }

    /// Prepare to record a module that defines `functions` functions. Every
    /// function calls this; only the first call allocates.
    pub(crate) fn start(&self, functions: usize) -> bool {
        let started = {
            let mut state = self.state.lock().unwrap();
            if state.closed {
                return false;
            }
            if state.slots.is_empty() {
                let retained = functions
                    .saturating_mul(size_of::<Option<Arc<BlockTemplate>>>())
                    .saturating_add(state.retained);
                let fits = functions > 0 && retained <= self.limit;
                if fits {
                    state.slots = std::iter::repeat_with(|| None).take(functions).collect();
                    state.retained = retained;
                }
                fits
            } else {
                state.slots.len() == functions
            }
        };
        if !started {
            self.close();
        }
        started
    }

    /// Keep the emission of a finished function. `params` are the function's
    /// after inlining and compilation.
    pub(crate) fn record(
        &self,
        slot: usize,
        body: Range<u64>,
        params: &FunctionParameters,
        needs_gc_heap: bool,
        emission: Option<&BlockEmission>,
    ) {
        let recorded = emission.is_some_and(|emission| {
            let names = params.user_named_funcs().values().as_slice();
            let bytes = ARC_HEADER
                + size_of::<BlockTemplate>()
                + size_of_val(names)
                + emission.retained_bytes();
            let mut state = self.state.lock().unwrap();
            let length = emission.len_bytes();
            let small = length <= BlockEmission::GROUP_BYTES;
            if small && state.pending_bytes + length > BlockEmission::GROUP_BYTES {
                state.flush();
            }
            // A partial group can need one extra scratch buffer until
            // compressed. Never keep an over-budget group between calls.
            if state.closed
                || state.retained.saturating_add(bytes)
                    > self.limit.saturating_add(BlockEmission::GROUP_BYTES)
            {
                return false;
            }
            // A second template means that the set was used for two
            // compilations, which may be of different modules.
            let target = state.slots.get_mut(slot);
            let Some(target) = target.filter(|slot| slot.is_none()) else {
                return false;
            };
            *target = Some(Arc::new(BlockTemplate {
                emission: emission.clone(),
                names: names.into(),
                base_srcloc: params.base_srcloc(),
                body,
                needs_gc_heap,
            }));
            state.recorded += 1;
            state.retained += bytes;
            if small {
                state.pending.push(slot);
                state.pending_bytes += length;
            }
            if state.recorded == state.slots.len() {
                state.flush();
                state.pending = Vec::new();
            } else if state.retained > self.limit || state.pending.len() == 64 {
                state.flush();
            }
            state.retained <= self.limit
        });
        if !recorded {
            self.close();
        }
    }

    /// Hold at most one decoded group while the compiler is active.
    pub fn with_scratch<T>(&self, f: impl FnOnce() -> T) -> T {
        struct Reset<'a>(&'a BlockTemplates);
        impl Drop for Reset<'_> {
            fn drop(&mut self) {
                if let Ok(mut state) = self.0.state.lock() {
                    state.last = BlockEmissionCache::default();
                }
            }
        }
        let _reset = Reset(self);
        f()
    }

    /// Emit a function laid out by `profile`, or `None` if the set is
    /// incomplete, the function is another one or its template does not apply.
    /// The caller still has to validate the body.
    pub(crate) fn replay(
        &self,
        functions: usize,
        slot: usize,
        body: Range<u64>,
        profile: Option<&BlockProfile>,
    ) -> Option<Replayed> {
        let template = {
            let mut state = self.state.lock().unwrap();
            if state.is_complete() && state.slots.len() == functions {
                state.slots.get(slot).cloned().flatten().and_then(|t| {
                    let emission = t.emission.cached(&mut state.last)?;
                    Some((t, emission))
                })
            } else {
                None
            }
        };
        let replayed = template
            .filter(|(template, _)| template.body == body)
            .and_then(|(template, emission)| {
                let mut params = FunctionParameters::new();
                params.ensure_base_srcloc(template.base_srcloc);
                Some(Replayed {
                    code: emission.emit(profile)?.apply_params(&params),
                    names: template.names.to_vec(),
                    needs_gc_heap: template.needs_gc_heap,
                })
            });
        let count = if replayed.is_some() {
            &self.hits
        } else {
            &self.misses
        };
        count.fetch_add(1, Relaxed);
        replayed
    }
}

impl State {
    // Until the last flush, is_complete is false under the same lock.
    // No reader can therefore have cloned one of these slots yet.
    fn flush(&mut self) {
        if self.pending.is_empty() {
            return;
        }
        let parts: Vec<_> = self
            .pending
            .iter()
            .map(|&i| &self.slots[i].as_ref().unwrap().emission)
            .collect();
        let old: usize = parts.iter().map(|p| p.retained_bytes()).sum();
        if let Some(packed) = BlockEmission::pack_group(&parts) {
            self.retained = self.retained - old + packed[0].retained_bytes();
            for (i, part) in self.pending.drain(..).zip(packed) {
                let slot = self.slots[i].as_mut().unwrap();
                Arc::get_mut(slot).unwrap().emission = part;
            }
        }
        self.pending.clear();
        self.pending_bytes = 0;
    }

    fn is_complete(&self) -> bool {
        !self.closed && !self.slots.is_empty() && self.recorded == self.slots.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_set_that_cannot_complete_stays_closed() {
        let params = FunctionParameters::new();

        let templates = BlockTemplates::new(usize::MAX);
        assert!(!templates.is_complete());
        assert!(templates.start(2) && templates.start(2));
        assert!(templates.retained_bytes() > EMPTY_BYTES);
        templates.record(0, 0..1, &params, false, None);
        assert!(!templates.is_open() && !templates.is_complete());
        assert_eq!(templates.retained_bytes(), EMPTY_BYTES);
        assert!(!templates.start(2));

        // Another module, no room for the table, and no functions at all.
        let templates = BlockTemplates::new(usize::MAX);
        assert!(templates.start(2) && !templates.start(3) && !templates.is_open());
        assert!(!BlockTemplates::new(EMPTY_BYTES).start(1));
        assert!(!BlockTemplates::new(usize::MAX).start(0));
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn replays_what_compiling_without_counters_returns() {
        use cranelift_codegen::cursor::{Cursor, FuncCursor};
        use cranelift_codegen::ir::{Function, InstBuilder};
        use cranelift_codegen::settings::{self, Configurable};
        use cranelift_codegen::{Context, isa};

        let compile = |counters: bool| {
            let mut flags = settings::builder();
            flags
                .set(
                    "enable_block_counters",
                    if counters { "true" } else { "false" },
                )
                .unwrap();
            let isa = isa::lookup_by_name("x86_64")
                .unwrap()
                .finish(settings::Flags::new(flags))
                .unwrap();
            let mut func = Function::new();
            let block = func.dfg.make_block();
            func.layout.append_block(block);
            func.params
                .ensure_user_func_name(UserExternalName::new(3, 4));
            let mut cursor = FuncCursor::new(&mut func)
                .at_bottom(block)
                .with_srcloc(SourceLoc::new(40));
            cursor.ins().return_(&[]);
            let mut context = Context::for_function(func);
            context.func.params.record_block_emission = counters;
            context.compile(&*isa, &mut Default::default()).unwrap();
            let code = context.take_compiled_code().unwrap();
            (code, context.func.params.clone())
        };
        let (mut counted, params) = compile(true);
        let (expected, _) = compile(false);
        let recording = counted.buffer.take_block_emission();
        let emission = recording.as_ref();
        assert!(emission.is_some());

        // Fill a group out of order, then publish a smaller final group.
        // Charging each slice for the whole group would exceed this bound.
        let grouped = BlockTemplates::new(usize::MAX);
        const N: usize = 71;
        assert!(grouped.start(N));
        let separate = grouped.retained_bytes()
            + N * (ARC_HEADER
                + size_of::<BlockTemplate>()
                + size_of::<UserExternalName>()
                + emission.unwrap().retained_bytes());
        for i in (0..N).rev() {
            grouped.record(i, 4..5, &params, i % 2 == 0, emission);
        }
        assert!(grouped.is_complete());
        assert!(grouped.retained_bytes() < separate);
        grouped.with_scratch(|| {
            for i in [0, 68, 67, 1, 4, 70] {
                let replay = grouped.replay(N, i, 4..5, None).unwrap();
                assert!(replay.code == expected);
                assert_eq!(replay.needs_gc_heap, i % 2 == 0);
            }
        });
        grouped.close();
        assert_eq!(grouped.retained_bytes(), EMPTY_BYTES);

        let templates = BlockTemplates::new(usize::MAX);
        assert!(templates.start(2));
        templates.record(1, 5..6, &params, true, emission);
        assert!(templates.replay(2, 1, 5..6, None).is_none());
        templates.record(0, 4..5, &params, false, emission);
        assert!(templates.is_complete());

        let replayed = templates.replay(2, 1, 5..6, None).unwrap();
        assert!(replayed.code == expected);
        assert_eq!(replayed.names, [UserExternalName::new(3, 4)]);
        assert!(replayed.needs_gc_heap);
        assert!(templates.replay(2, 1, 5..7, None).is_none());
        assert!(templates.replay(3, 1, 5..6, None).is_none());
        assert_eq!(templates.replay_counts(), (1, 3));

        // One byte too few for the second function.
        let limited = BlockTemplates::new(templates.retained_bytes() - 1);
        assert!(limited.start(2));
        limited.record(0, 4..5, &params, false, emission);
        assert!(limited.is_open());
        limited.record(1, 5..6, &params, true, emission);
        assert!(!limited.is_open() && !limited.is_complete());

        // The same function twice.
        templates.record(0, 4..5, &params, false, emission);
        assert!(!templates.is_complete());
    }
}
