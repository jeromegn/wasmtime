# Offscript changes to cranelift-codegen

Source: crates.io `cranelift-codegen` 0.137.0 (Cargo.lock checksum
``), selected through `[patch.crates-io]` in the root `Cargo.toml`.
The whole change is `offscript.patch`.

- `src/isa/x64/abi.rs`, `gen_store_stack`: integers narrower than 64 bits
  are stored as 64 bits, as `gen_load_stack` reloads them. Before, a
  caller stored an i32 stack argument (Wasm `i32`, or a 32-bit GC
  reference) with `movl` and the callee reloaded it with a 64-bit `mov`.
  A load wider than the store before it cannot be forwarded from the store
  buffer, so it waits for the store to commit: about 15 cycles per call on
  Zen 4 (microbenchmark: 21 against 6.3 cycles per call).
  - The slots are always at least 8 bytes, so the wider store stays inside
    the argument's own slot.
  - The upper bits it writes are the register's, which the callee already
    ignores: today's reload already reads 4 undefined bytes.

Effect: instruction counts are unchanged, and only cycles move.
- Calls from the tier 0 interpreter, a function far too large for Wasmtime
  to inline into, pass their fifth and later arguments on the stack
  (`fs_call_scalar` has eight). On an interpreted-call microbenchmark the
  median cycles fall 2.99 G -> 2.47 G (min 2.65 G -> 2.29 G).
- AoT units showed no measurable change (2026-11-09, six workloads): their
  hot runtime calls are inlined or pass every argument in registers.

- `src/branch_facts.rs` (new), `src/context.rs`, `src/lib.rs`: a
  branch-fact pass run before and after the egraph pass at every
  optimization level but `none`. It folds branches and conditional traps
  whose outcome an earlier branch decided and threads edges past blocks that
  only re-test a known condition. Design and measurements:
  docs/codegen-passes.md. This file is not in `offscript.patch` yet.

- `src/inline.rs`, `inline_one`: a call instruction copied from an inlined
  callee keeps the callee's source location (rebased to the caller's base
  source location) instead of none. Wasmtime's address map then gives the
  return address of a call in inlined code the callee's Wasm offset, and
  `FrameInfo::inlined_function` (vendored Wasmtime) names the inlined
  function, so error stacks show it (docs/error-stack.md). Generated code is
  unchanged. Only calls are tagged: tagging every inlined instruction grew
  compiled modules by 4.5% against 0.4-0.8% for calls only.

- `src/isa/x64/lower/isle.rs`, `sink_load`: a load folded into another
  instruction (`cmp`, `add`, ...) gets its address from the ISLE `to_amode`
  rules, as an ordinary load does, instead of the one-level
  `lower_to_amode`. `load (iadd (iadd base (uextend ref)) 12)` folded into a
  `cmp` (every Wasm GC array bounds check's length operand) was `mov; add;
  cmp 0xc(reg)` and is `cmp 0xc(base,ref,1)`. Instruction selection only.
  `OFFSCRIPT_SINK_LOAD_AMODE=0` restores the old path. In
  `offscript.patch`.
- `src/branch_facts.rs`, `branch_past`: a `jump` into a threadable block
  whose only instruction is `brif p, a, b` on a value the edge passes
  becomes that `brif` with the edge's arguments substituted, so a boolean
  computed for the jump feeds the branch instead of being materialized and
  tested again. `OFFSCRIPT_BRANCH_PAST=0` turns it off. Design and
  measurements of both: docs/runtime-code-classes.md.
- `src/isa/x64/inst.isle`, `value32_zeros_upper32`: an i32 `load`, `uload8`
  or `uload16` (little-endian or native) counts as having zero upper bits,
  so `uextend.i64` of it, the zero extension of a GC reference read from a
  field before it indexes the heap, needs no `mov r32, r32`. Those loads lower
  to `movl`/`movzbq`/`movzwq`, which write the whole register; integer
  spills and moves are 64-bit. `OFFSCRIPT_LOAD_ZEROS_UPPER=0` turns it
  off. In `offscript.patch`.
- Cold calls: `src/machinst/abi.rs` (`CallInfo::cold_saves`,
  `Callee::make_cold_call`, `ABIMachineSpec::cold_call_saves_supported`),
  `src/machinst/lower.rs` (`Lower::gen_call_info`), `src/machinst/vcode.rs`
  (`VCode::offscript_cold_calls` and emission), `src/machinst/{mod,reg}.rs`
  and `src/isa/x64/{abi.rs,inst/mod.rs}` (`MachInst::cold_call_saves`,
  `cold_call_regs`). An ordinary call in a cold block (Wasmtime's
  allocation slow paths, epoch and lazy-table paths, blocks ending in a trap,
  hinted branches, and the rare calls Wasmtime marks,
  `crates/cranelift/src/translate/rare_calls.rs`) constrains the register
  allocator in nothing: it names neither its clobbers nor the fixed registers
  of its arguments and results, whose operands may be any register or spill
  slot. Emission then makes that true. A liveness pass over physical
  registers (operand allocations and the allocator's moves, to a fixed point
  over the CFG) finds the registers that are live after each such call and
  that the call may write; these are stored to spill slots added after the
  allocator's, the arguments are moved to their registers in one parallel
  move, and after the call the results are moved to where the allocator wants
  them and the stored registers are reloaded. x64 only,
  SystemV/Tail/Fast/PreserveAll callees; try-calls, patchable calls and calls
  with stack-carried results stay ordinary calls. Each function stays
  self-contained (callees are unchanged), so code compiled with and without
  it mixes freely in caches. GC references are unaffected: a reference live
  across a collecting call is in a stack-map slot (`cranelift-frontend`), and
  the stack pointer does not move. `OFFSCRIPT_COLD_PRESERVE_ALL=0` turns it
  off; the caches do not key on it.
  Test: `filetests/runtests/offscript-cold-calls.clif`.
  - The first version (2026-11-26) hid the clobbers only and kept the
    argument registers fixed. The allocator then liked to keep the vmctx, an
    argument of every call, in `rdi` and copied it back and forth on hot
    paths. Hiding the operands as well: -1.4% to -2.0% instructions on the
    HTML and JSON routes of a Next.js and a Nuxt app, no measurable change in
    cycles, and 2.2% more native code in the runtime package.
  - Zoo instructions of the first version (run minus setup, against
    7372aec58): raytrace -0.6%, richards -0.3%, navier-stokes -1.7%,
    deltablue -0.3%, splay -1.4%, crypto -1.9%.
  - Propagating coldness to blocks reached only from cold blocks (or leading
    only into them) changed no workload by more than 0.07% and cost 0.5%
    more code; not kept.

- Leaf registers: `src/machinst/leaf_regs.rs` (new), `src/machinst/compile.rs`,
  `ABIMachineSpec::callee_saved_int_regs`. The allocator treats a
  callee-saved register as free, but it costs a push and a pop in every run.
  A function of at most 2048 instructions whose calls are all cold calls or
  tail calls and that was given one is allocated a second time without them.
  The cheaper result by estimated block frequency is kept. Off with
  `OFFSCRIPT_LEAF_REGS=0`, and in functions without `stack_limit_slack_log2`.

  With a profile, block counts decide instead, and every function that uses
  such registers is tried with fewer of them. A guided function is also tried
  with other orders of the caller-saved registers (those that hot instructions
  name last) and with rarely run blocks marked as cold for the allocator.

- Moves of the register allocator: `src/machinst/move_cleanup.rs` (new),
  `src/machinst/compile.rs`. A pass over the finished allocation reads values
  from the register that already has them, drops moves that nothing reads, and
  moves those that only some successors of a block need into these. It needs
  no other register and executes no more moves on any path. The register
  allocation checker (`regalloc_checker`) accepts its results. Off with
  `OFFSCRIPT_MOVE_CLEANUP=0`; caches do not key on it.
  Test: `filetests/runtests/offscript-move-cleanup.clif`.

- Saturating conversions: `MachBuffer::defer_code` in `src/machinst/buffer.rs`
  and `buffer/replay.rs`, `saturate` in `src/isa/x64/inst/emit.rs`. The part
  of a float-to-signed conversion that handles NaN and overflow is emitted
  with the deferred traps, so that a conversion in range takes no branch.
  Tests: `filetests/isa/x64/fcvt.clif`, `filetests/runtests/conversion.clif`,
  and the block orders in `buffer/replay.rs`.

- Light entry sequences: the `stack_limit_slack_log2` setting,
  `FunctionStencil::bounded_stack`, `src/machinst/abi.rs`,
  `src/isa/x64/abi.rs`, `src/inline.rs`. With a slack of 2^n bytes below the
  stack limit, a function whose frame is smaller compares `rsp` with the limit
  in memory directly (`cmp [limit], rsp; ja`), without computing
  `limit + frame` in a register first. A function that has no frame and only
  makes tail calls leaves the check to its callees. `bounded_stack` marks a
  function whose embedder proved that only a bounded number of unchecked
  frames can be live above the last check
  (`wasmtime_environ::bounded_stack_functions`); it omits the check if its own
  frame stays below `BOUNDED_STACK_FRAME`. Inlining an unmarked callee clears
  the mark. The default of 0 keeps the exact check.

- Registers for constants: `src/machinst/context_home.rs` (new),
  `src/machinst/{abi,lower,vcode,compile,blockorder,buffer}.rs`,
  `src/isa/x64/{abi.rs,inst.isle,inst/emit.rs,lower/isle.rs}`. Every call takes
  the `VMContext` in the same registers and clobbers them. The allocator splits
  that live range at each call and in a large function leaves it in a spill
  slot, which most calls reload two or three times. A function that uses its
  context a lot now reserves a callee-saved register for it, which the
  allocator does not see. The constants that it reads from the context the most
  (readonly, movable, non-trapping loads) get up to three more. Exception
  handlers fill the registers again from the context's slot, as the unwinder
  restores only the stack and frame pointers. A function that contains
  `stack_switch` has none: the other stack returns with its own values in all
  registers. With a profile, block counts instead of block numbers decide.
  `OFFSCRIPT_CONTEXT_HOME=most_saved:most_unsaved:uses:calls:saved:unsaved`
  replaces the limits, for tests (`4:4:1:1:1:1` uses registers wherever
  possible); caches do not key on it.
  Tests: `tests/context_calls.rs` of Wasmtime.

- Segment base: `FunctionStencil::segment_base` (`ir::SegmentBase`),
  `src/isa/x64/{inst.isle,lower/isle.rs}` (`segment_terms`, `segment_amode`).
  The embedder names a readonly load whose result it also keeps in the `gs`
  segment base while the function runs: Wasmtime's GC heap base. A memory
  access whose address adds that pointer once to one or two other terms is
  relative to `gs` instead. Any other use of the pointer, such as `lea`, which
  ignores segments, still loads it. x64 only.
