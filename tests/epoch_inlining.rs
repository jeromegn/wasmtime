//! Offscript: epoch checks of functions inlined into counted and learned code.
//!
//! No clocks or threads. With a deadline of zero ticks every check calls the
//! deadline callback, so a test counts checks exactly or stops at the n-th.
//! Every unbounded path also burns a fuse in Wasm (`$step`): a missing check
//! shows up as `unreachable`, not as a hang.
#![cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use wasmtime::*;

/// How the module under test was compiled.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Form {
    /// Ordinary code: every inlined copy keeps its entry check.
    Plain,
    /// With block counters, from `OffscriptTrainer`.
    Counted,
    /// Laid out by those counts, reusing the recorded emission.
    Replayed,
    /// Laid out by those counts, compiled afresh.
    Learned,
}

impl Form {
    /// The checks expected when `entries` of `plain` are the entry checks of
    /// copies inlined into a function that has its own.
    fn checks(self, plain: u64, entries: u64) -> u64 {
        if self == Form::Plain {
            plain
        } else {
            plain - entries
        }
    }
}

fn engine() -> Result<Engine> {
    engine_with(false)
}

fn engine_with(light_entries: bool) -> Result<Engine> {
    let mut config = Config::new();
    config
        .wasm_gc(true)
        .cranelift_debug_verifier(true)
        .wasm_function_references(true)
        .wasm_exceptions(true)
        .wasm_tail_call(true)
        .collector(Collector::Generational)
        .compiler_inlining(Inlining::Yes)
        .epoch_interruption(true)
        .offscript_accept_block_counters(true)
        // As Offscript does. Otherwise a function in a table is a host entry
        // and never "bounded", and the cycles below lose their point.
        .offscript_host_entries_for_exports_only(true)
        .offscript_light_entries(light_entries);
    Engine::new(&config)
}

/// A module with `tick`, which advances the epoch, and `$step`, which counts
/// in `steps` and traps after `fuse` steps. `$step` never checks the epoch.
fn module(fuse: u32, body: &str) -> String {
    format!(
        r#"(module
            (import "" "tick" (func $tick))
            (global $steps (export "steps") (mut i32) (i32.const 0))
            (func $step
                (global.set $steps (i32.add (global.get $steps) (i32.const 1)))
                (if (i32.gt_u (global.get $steps) (i32.const {fuse})) (then unreachable)))
            {body})"#
    )
}

/// How often a function's own out-of-line body was counted.
fn executions(module: &Module, name: &str) -> u64 {
    let index = module
        .functions()
        .position(|function| function.name.as_deref() == Some(name))
        .unwrap_or_else(|| panic!("no function ${name}")) as u32;
    let namespace = module.offscript_wasm_namespace();
    module
        .offscript_block_counters()
        .expect("counted module")
        .functions()
        .filter(|function| function.key == (namespace, index))
        .flat_map(|function| function.counts())
        .map(u64::from)
        .sum()
}

/// Run `check` on every form of a module. It is also the training run.
/// Functions in `inlined` must have run only as copies in their callers;
/// those in `called` must have run themselves. A call that is interrupted
/// outside a loop may leave no count, so name only functions that also finish
/// or loop.
fn each_form(
    wat: &str,
    inlined: &[&str],
    called: &[&str],
    check: impl Fn(Form, &Module) -> Result<()>,
) -> Result<()> {
    let engine = engine()?;
    let wasm = wat::parse_str(wat)?;
    check(Form::Plain, &Module::new(&engine, &wasm)?)?;

    let trainer = OffscriptTrainer::new(&engine)?;
    let (counted, recording) = trainer.precompile(&wasm, 16 << 20)?;
    // SAFETY: just built for this engine, with no external inputs.
    let counted = unsafe { Module::deserialize(&engine, &counted)? };
    check(Form::Counted, &counted)?;
    for name in inlined {
        assert_eq!(executions(&counted, name), 0, "${name} was not inlined");
    }
    for name in called {
        assert_ne!(executions(&counted, name), 0, "${name} did not run");
    }

    let learned = Module::new_with_block_layout(&engine, &wasm, &counted)?;
    assert!(learned.offscript_block_counters().is_none());
    check(Form::Learned, &learned)?;

    let recording = recording.expect("a small module should be recorded");
    let replayed = recording.compile_layout(&wasm, &counted, None)?;
    // A copy with a check in only one of the compilations cannot replay.
    let (hits, misses) = recording.replay_counts();
    assert!(hits > 0 && misses == 0, "{hits} replayed, {misses} missed");
    assert!(replayed.text() == learned.text());
    check(Form::Replayed, &replayed)
}

#[derive(Clone, Copy)]
enum Epoch {
    /// Every check calls back and continues.
    Count,
    /// Every check calls back, and the n-th interrupts.
    StopAt(u64),
    /// The first check after one call of `tick` interrupts.
    Tick,
}

struct Outcome {
    result: Result<Vec<i32>>,
    checks: u64,
    steps: i32,
}

impl Outcome {
    #[track_caller]
    fn interrupted(&self) {
        match &self.result {
            Ok(values) => panic!("returned {values:?} after {} steps", self.steps),
            Err(error) => assert_eq!(
                error.downcast_ref::<Trap>(),
                Some(&Trap::Interrupt),
                "after {} steps: {error:?}",
                self.steps
            ),
        }
    }
}

fn call(module: &Module, name: &str, args: &[i32], epoch: Epoch) -> Result<Outcome> {
    let mut store = Store::new(module.engine(), ());
    let mut linker = Linker::new(module.engine());
    linker.func_wrap("", "tick", |caller: Caller<'_, ()>| {
        caller.engine().increment_epoch();
    })?;
    // Instantiation can run Wasm too; keep it out of the count.
    store.set_epoch_deadline(1 << 40);
    let instance = linker.instantiate(&mut store, module)?;
    let func = instance.get_func(&mut store, name).expect(name);
    let mut results = vec![Val::I32(0); func.ty(&store).results().len()];
    let args: Vec<Val> = args.iter().map(|&arg| Val::I32(arg)).collect();

    let checks = Arc::new(AtomicU64::new(0));
    let counter = checks.clone();
    store.epoch_deadline_callback(move |_| {
        let check = counter.fetch_add(1, Relaxed) + 1;
        Ok(match epoch {
            Epoch::Count => UpdateDeadline::Continue(0),
            Epoch::StopAt(last) if check < last => UpdateDeadline::Continue(0),
            Epoch::StopAt(_) | Epoch::Tick => UpdateDeadline::Interrupt,
        })
    });
    store.set_epoch_deadline(if matches!(epoch, Epoch::Tick) { 1 } else { 0 });

    let result = func.call(&mut store, &args, &mut results);
    let steps = instance.get_global(&mut store, "steps").unwrap();
    let steps = steps.get(&mut store).unwrap_i32();
    Ok(Outcome {
        result: result.map(|()| results.iter().map(Val::unwrap_i32).collect()),
        checks: checks.load(Relaxed),
        steps,
    })
}

/// The number of checks in a call that must succeed.
fn checks(module: &Module, name: &str, args: &[i32]) -> Result<u64> {
    let outcome = call(module, name, args, Epoch::Count)?;
    outcome.result?;
    Ok(outcome.checks)
}

/// A copied loop keeps the check before it repeats, although the copy's entry
/// check is gone.
#[test]
fn inlined_loops_are_interrupted() -> Result<()> {
    let wat = module(
        100_000,
        r#"
        ;; Exported functions check on entry.
        (func $count (export "count") (param $n i32)
            (loop $next
                (call $step)
                (br_if $next (local.tee $n (i32.sub (local.get $n) (i32.const 1))))))
        (func $spin (export "spin") (param $tick i32)
            (loop $next
                (call $step)
                (if (i32.eq (global.get $steps) (local.get $tick)) (then (call $tick)))
                (br $next)))
        (func $finite (export "finite") (param i32) (call $count (local.get 0)))
        (func $forever (export "forever") (param i32) (call $spin (local.get 0)))"#,
    );
    each_form(
        &wat,
        &["count", "spin"],
        &["finite", "forever"],
        |form, module| {
            // The caller, the callee, and each repetition.
            assert_eq!(
                checks(module, "finite", &[10])?,
                form.checks(11, 1),
                "{form:?}"
            );

            let stopped = call(module, "forever", &[0], Epoch::StopAt(5))?;
            stopped.interrupted();
            assert_eq!(
                stopped.steps,
                if form == Form::Plain { 3 } else { 4 },
                "{form:?}"
            );

            // The very next check sees a tick from inside the loop.
            let ticked = call(module, "forever", &[3], Epoch::Tick)?;
            ticked.interrupted();
            assert_eq!((ticked.steps, ticked.checks), (3, 1), "{form:?}");
            Ok(())
        },
    )
}

/// Cycles of indirect calls through inlined copies. The inliner's call graph
/// has no edge for the indirect call, so `$hop` is copied into `$wrapper`
/// although it calls `$wrapper` back.
#[test]
fn indirect_call_cycles_are_interrupted() -> Result<()> {
    let wat = module(
        100_000,
        r#"
        (type $f (func (param i32)))
        ;; The hops are referenced too: an indirect call can enter them, so
        ;; they check, which only internal functions may omit there.
        (table funcref (elem $wrapper $nest_wrapper $ring $hop $nest_hop $ring_hop))

        ;; `$wrapper` is bounded, so it has no check: the one of its copy of
        ;; `$hop` is the only one in the cycle.
        (func $hop (type $f)
            (call $step)
            (if (i32.eqz (local.get 0)) (then (return)))
            (return_call_indirect (type $f)
                (i32.sub (local.get 0) (i32.const 1)) (i32.const 0)))
        (func $wrapper (type $f) (return_call $hop (local.get 0)))
        (func $tail (export "tail") (param i32) (call $wrapper (local.get 0)))

        ;; The same without tail calls.
        (func $nest_hop (type $f)
            (call $step)
            (if (i32.eqz (local.get 0)) (then (return)))
            (call_indirect (type $f)
                (i32.sub (local.get 0) (i32.const 1)) (i32.const 1)))
        (func $nest_wrapper (type $f) (call $nest_hop (local.get 0)))
        (func $nest (export "nest") (param i32) (call $nest_wrapper (local.get 0)))

        ;; An exported function checks, so its copy needs no check.
        (func $ring_hop (type $f)
            (call $step)
            (if (i32.eqz (local.get 0)) (then (return)))
            (return_call_indirect (type $f)
                (i32.sub (local.get 0) (i32.const 1)) (i32.const 2)))
        (func $ring (export "ring") (type $f) (return_call $ring_hop (local.get 0)))"#,
    );
    let inlined = ["hop", "nest_hop", "ring_hop"];
    let called = ["wrapper", "nest_wrapper", "ring"];
    each_form(&wat, &inlined, &called, |form, module| {
        for name in ["tail", "nest"] {
            // The export and one per cycle. Two per cycle in plain code means
            // that the wrapper is not bounded, and this tests nothing.
            assert_eq!(checks(module, name, &[20])?, 22, "{name} {form:?}");
            // -1 is 2^32 cycles: far beyond the fuse and the stack.
            let stopped = call(module, name, &[-1], Epoch::StopAt(10))?;
            stopped.interrupted();
            assert_eq!(stopped.steps, 8, "{name} {form:?}");
        }
        assert_eq!(
            checks(module, "ring", &[20])?,
            form.checks(42, 21),
            "{form:?}"
        );
        let stopped = call(module, "ring", &[-1], Epoch::StopAt(10))?;
        stopped.interrupted();
        assert_eq!(
            stopped.steps,
            if form == Form::Plain { 4 } else { 9 },
            "{form:?}"
        );
        Ok(())
    })
}

/// Nested copies leave out every check but the outermost caller's.
#[test]
fn small_call_tree_checks_once() -> Result<()> {
    // Exports are not bounded without light entries, and the allocation keeps
    // `$leaf` from being a non-collecting function, which would have no check
    // in any form.
    let wat = module(
        100_000,
        r#"
        (type $cell (struct))
        (global $last (mut (ref null $cell)) (ref.null $cell))
        (func $leaf (export "leaf") (call $step) (global.set $last (struct.new $cell)))
        (func $mid (export "mid") (call $leaf) (call $leaf))
        (func $top (export "top") (call $mid) (call $mid))"#,
    );
    each_form(&wat, &["leaf", "mid"], &["top"], |form, module| {
        assert_eq!(checks(module, "top", &[])?, form.checks(7, 6), "{form:?}");
        // Called by the host, a function that was inlined elsewhere checks.
        if form != Form::Counted {
            assert_eq!(checks(module, "leaf", &[])?, 1, "{form:?}");
        }
        Ok(())
    })
}

/// 10^9 calls without a loop, as `epoch_interrupt_function_entries`.
#[test]
fn large_call_tree_is_interrupted() -> Result<()> {
    const LEVELS: usize = 9;
    let mut body = String::new();
    for level in 0..LEVELS {
        let callee = if level + 1 == LEVELS {
            "$step".to_string()
        } else {
            format!("$f{}", level + 1)
        };
        let calls = format!("(call {callee})").repeat(10);
        body.push_str(&format!("(func $f{level} {calls})\n"));
    }
    body.push_str(r#"(func $run (export "run") (call $f0))"#);
    // The fuse is a small part of the tree, and well above the leaves that
    // fit between a few checks (about 10^5 each with everything inlined).
    let wat = module(20_000_000, &body);
    each_form(&wat, &[], &[], |_, module| {
        call(module, "run", &[], Epoch::StopAt(4))?.interrupted();
        Ok(())
    })
}

/// A copy inside `try_table`: its exceptions are caught, its checks still
/// run, and an interruption is not an exception.
#[test]
fn inlined_try_table_callees_are_interrupted() -> Result<()> {
    let wat = module(
        100_000,
        r#"
        (type $throws (func))
        (tag $e (param i32))
        (table funcref (elem $raise))
        ;; Called indirectly to keep the allocation out of `$work`, which
        ;; must stay small enough to inline. Bounded: no check.
        (func $raise (type $throws) (throw $e (i32.const 7)))
        (func $work (export "work") (param $n i32)
            (loop $next
                (call $step)
                (br_if $next (local.tee $n (i32.sub (local.get $n) (i32.const 1)))))
            (call_indirect (type $throws) (i32.const 0)))
        (func $catch (export "catch") (param $n i32) (param $rounds i32) (result i32)
            (local $sum i32)
            (loop $next
                (block $caught (result i32)
                    (try_table (catch $e $caught) (call $work (local.get $n)))
                    (unreachable))
                (local.set $sum (i32.add (local.get $sum)))
                (br_if $next
                    (local.tee $rounds (i32.sub (local.get $rounds) (i32.const 1)))))
            (local.get $sum))

        (func $spin (export "spin") (param $tick i32)
            (loop $next
                (call $step)
                (if (i32.eq (global.get $steps) (local.get $tick)) (then (call $tick)))
                (br $next)))
        (func $forever (export "forever") (param i32) (result i32)
            (block $caught
                (try_table (catch_all $caught) (call $spin (local.get 0))))
            (i32.const 1))"#,
    );
    each_form(
        &wat,
        &["work", "spin"],
        &["catch", "forever"],
        |form, module| {
            let caught = call(module, "catch", &[5, 4], Epoch::Count)?;
            assert_eq!(caught.result?, [28], "{form:?}");
            // The export, then per round `$work` and 4 repetitions, and 3
            // times before the next round.
            assert_eq!(caught.checks, form.checks(1 + 4 * 5 + 3, 4), "{form:?}");

            // In a later round, after exceptions were caught.
            let stopped = call(module, "catch", &[5, 1000], Epoch::StopAt(100))?;
            stopped.interrupted();

            call(module, "forever", &[0], Epoch::StopAt(5))?.interrupted();
            let ticked = call(module, "forever", &[3], Epoch::Tick)?;
            ticked.interrupted();
            assert_eq!((ticked.steps, ticked.checks), (3, 1), "{form:?}");
            Ok(())
        },
    )
}

/// The check after a bulk operation survives without the entry check. This
/// cannot see a counter value reused from before the operation: that needs a
/// tick during it, or a look at the native code.
#[test]
fn inlined_bulk_operations_check_afterwards() -> Result<()> {
    let wat = module(
        100_000,
        r#"
        (type $a (array (mut i32)))
        (global $array (ref $a) (array.new_default $a (i32.const 2048)))
        ;; Exported, so not bounded. 7 is no `memset` pattern: an inline loop.
        (func $fill (export "fill") (param i32)
            (array.fill $a (global.get $array) (i32.const 0) (i32.const 7) (local.get 0)))
        (func $run (export "run") (param i32) (result i32)
            (call $fill (local.get 0))
            (array.get $a (global.get $array) (i32.const 63)))
        (func $tick_run (export "tick_run") (param i32)
            (call $tick)
            (call $fill (local.get 0))
            (call $step))"#,
    );
    each_form(&wat, &["fill"], &["run"], |form, module| {
        let filled = call(module, "run", &[2048], Epoch::Count)?;
        assert_eq!(filled.result?, [7], "{form:?}");
        // The export, `$fill`, and the check after filling.
        assert_eq!(filled.checks, form.checks(3, 1), "{form:?}");
        // No check after an operation on fewer than 1024 elements.
        let filled = call(module, "run", &[1023], Epoch::Count)?;
        assert_eq!(filled.result?, [7], "{form:?}");
        assert_eq!(filled.checks, form.checks(2, 1), "{form:?}");

        let ticked = call(module, "tick_run", &[2048], Epoch::Tick)?;
        ticked.interrupted();
        assert_eq!((ticked.steps, ticked.checks), (0, 1), "{form:?}");
        Ok(())
    })
}

/// With light entries, exports and referenced functions that run boundedly
/// and call nothing unknown have no check. Every cycle keeps one.
#[test]
fn light_entries_check_once_per_cycle() -> Result<()> {
    let wat = module(
        100_000,
        r#"
        (type $f (func (param i32)))
        (type $cell (struct))
        (global $last (mut (ref null $cell)) (ref.null $cell))
        (table funcref (elem $a $b))
        (func $leaf (export "leaf") (call $step) (global.set $last (struct.new $cell)))
        (func $two (export "two") (call $leaf) (call $leaf))
        ;; Two referenced functions and an internal one call each other.
        (func $a (export "a") (type $f)
            (call $step)
            (call $between (i32.sub (local.get 0) (i32.const 1))))
        (func $between (param i32)
            (if (local.get 0) (then
                (call_indirect (type $f) (local.get 0) (i32.const 1)))))
        (func $b (type $f)
            (call_indirect (type $f) (local.get 0) (i32.const 0)))
        ;; The host brings the cycle back into an export.
        (func $tick_loop (export "tick_loop") (param i32)
            (call $step)
            (call $tick)
            (if (local.get 0) (then
                (return_call $tick_loop (i32.sub (local.get 0) (i32.const 1))))))"#,
    );
    let module = Module::new(&engine_with(true)?, wat::parse_str(&wat)?)?;
    assert_eq!(checks(&module, "leaf", &[])?, 0);
    assert_eq!(checks(&module, "two", &[])?, 0);
    // `$a` and `$b` check; `$between` is internal and does not.
    assert_eq!(checks(&module, "a", &[10])?, 19);
    let stopped = call(&module, "a", &[-1], Epoch::StopAt(10))?;
    stopped.interrupted();
    assert_eq!(stopped.steps, 5);
    let ticked = call(&module, "tick_loop", &[-1], Epoch::Tick)?;
    ticked.interrupted();
    assert_eq!(ticked.steps, 1);
    Ok(())
}

/// Small frames compare the stack pointer itself with the limit, and
/// functions that only make tail calls leave the check to their callees.
/// Unbounded recursion still ends in a stack overflow trap.
#[test]
fn light_entries_catch_stack_overflow() -> Result<()> {
    let wide: String = (0..200).map(|i| format!("(local $l{i} i64)")).collect();
    let set: String = (0..200)
        .map(|i| format!("(local.set $l{i} (i64.extend_i32_u (call $next (i32.const {i}))))"))
        .collect();
    let sum: String = (0..200)
        .map(|i| format!("(global.set $sum (i64.add (global.get $sum) (local.get $l{i})))"))
        .collect();
    let wat = format!(
        r#"(module
            (type $f (func (param i32) (result i32)))
            (global $sum (mut i64) (i64.const 0))
            (table funcref (elem $small $hop $large))
            (func $next (param i32) (result i32) (local.get 0))
            (func $small (export "small") (type $f)
                (i32.add (local.get 0)
                    (call_indirect (type $f) (i32.add (local.get 0) (i32.const 1)) (i32.const 0))))
            ;; Alternates between a tail-only function and a frame.
            (func $hop (type $f)
                (return_call_indirect (type $f) (local.get 0) (i32.const 0)))
            (func (export "hops") (type $f)
                (i32.add (local.get 0) (call $hop (i32.add (local.get 0) (i32.const 1)))))
            (func $large (export "large") (type $f) {wide}
                {set}
                (drop (call_indirect (type $f) (local.get 0) (i32.const 2)))
                {sum}
                (local.get 0)))"#
    );
    for light in [false, true] {
        let engine = engine_with(light)?;
        let module = Module::new(&engine, wat::parse_str(&wat)?)?;
        for name in ["small", "hops", "large"] {
            let mut store = Store::new(&engine, ());
            store.set_epoch_deadline(1 << 40);
            let instance = Instance::new(&mut store, &module, &[])?;
            let func = instance.get_typed_func::<i32, i32>(&mut store, name)?;
            for _ in 0..3 {
                let error = func.call(&mut store, 1).unwrap_err();
                assert_eq!(error.downcast_ref::<Trap>(), Some(&Trap::StackOverflow), "{name}");
            }
        }
    }
    Ok(())
}
