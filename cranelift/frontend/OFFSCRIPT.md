# Offscript changes to cranelift-frontend

Source: crates.io `cranelift-frontend` 0.137.0 (Cargo.lock checksum
`b929f09b82a270e2aae062945cf86cd9db39c59ad9bead6986ea6b09fcf8a969`),
selected through `[patch.crates-io]` in the root `Cargo.toml`.

The original compile-time changes preserve generated code; the generated CLIF is unchanged (identical native
code for the YouTube `base.js` unit, docs/compile-time.md):

- `src/lib.rs`: the crate's `HashMap`/`HashSet` hash with an FxHash-style
  hasher instead of std's SipHash. Every iteration over these maps either
  sorts first or does not reach the output (safepoint live sets are sorted
  before use; switch cases are sorted).
- `src/frontend/safepoints.rs`, the liveness analysis that finds the GC
  references live across each safepoint:
  - live sets are sorted vectors merged by unions, and the block being
    walked keeps a bit per value, instead of hash sets of values;
  - the fixed point sweeps the blocks in post-order, visiting only blocks
    whose successors' live-in sets changed, instead of a LIFO worklist,
    which in a 1 MB function (10,623 blocks) took 1.6 M block visits; the
    least fixed point, and so every live set, does not depend on the order;
  - per-block sets keep their allocations between functions.

- The spill/reload rewrite walks only the original instructions, saving each
  instruction's predecessor before inserting reloads. Inserted stack addresses
  and loads cannot be safepoints or use values needing another reload, so
  revisiting them only repeats operand copies, alias resolution and lookups.
  Functions with no values live across any safepoint skip rewriting entirely.
  Stack-slot reservation also walks the already sorted live-out sets directly
  instead of copying and sorting them again. Both changes preserve generated
  CLIF and stack-slot assignment order.

- `FunctionBuilder::declare_call_non_collecting` allows a translator with a
  checked effect proof to exclude an individual call from GC stack maps and
  spilling. A configurable live-reference limit retains ordinary safepoints
  at high-pressure calls, where removing GC spills increases register-allocation
  work. Liveness still propagates all of the call's ordinary uses/defs.
  The transient bitset is cleared between functions and retains at most 16 KiB.
  Offscript's proof and linking checks are described in docs/compile-calls.md.

- `src/frontend/safepoints.rs`, `sink_param_spills`: a block parameter that
  is live across a safepoint is stored to its slot on the entry edges that
  pass a new value, not at the head of its block on every entry, and the
  parameter is removed. This changes generated code
  (docs/codegen-passes.md, part 2).

- `src/frontend/safepoints.rs`, `is_constant_null`: the Wasm translator opts into
  omitting `iconst 0` from the safepoint live sets, avoiding a stack slot,
  definition spill, reload or stack map entry. Wasm's nullable reference
  locals start this way. A null is not moved or traced, and later passes
  rematerialize the constant where it is used. Block parameters that receive
  a null are unaffected and still initialize their slots. Such nulls also no
  longer count towards the non-collecting calls' live-reference limit. This
  changes generated code.
