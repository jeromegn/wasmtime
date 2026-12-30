//! Offscript: the work between two epoch checks is bounded.
//!
//! Functions omit their entry check when `wasmtime_environ`'s
//! `bounded_entry_functions` finds that every cycle has a check elsewhere.
//! That is a claim about any combination of modules, so this runs random ones:
//! a module whose exports are only called (`DIRECT_EXPORTS`), another that
//! imports them, a table both fill, and a host function that calls back.
//!
//! Every function and every iteration burns a fuse that only an epoch check
//! replaces. Most programs would run practically forever; each must return,
//! overflow the stack or be interrupted before the fuse is gone.
#![cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(miri)))]

use std::fmt::Write;
use wasmtime::*;

/// Functions in each module.
const FUNCTIONS: usize = 8;
/// Steps without a check. Up to 32 nested calls can each have a rest of
/// 16384 operators to run after the last check.
const FUSE: i32 = 1 << 20;
/// Checks before a program is interrupted.
const CHECKS: u64 = 300;

struct Random(u64);

impl Random {
    fn below(&mut self, limit: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 8) as usize % limit
    }

    fn chance(&mut self, percent: usize) -> bool {
        self.below(100) < percent
    }
}

/// What a program is made of. With everything, some function that checks is
/// always close; a program with little can have none in a wrong cycle.
#[derive(Clone, Debug)]
struct Palette {
    /// The kinds of statements (`Body::statement`).
    kinds: Vec<usize>,
    /// The most statements in a function, or in a block.
    statements: usize,
    /// The host and indirect calls enter the library only.
    library_only: bool,
}

impl Palette {
    fn new(random: &mut Random) -> Self {
        let share = [25, 50, 100][random.below(3)];
        let mut kinds: Vec<usize> = (0..KINDS).filter(|_| random.chance(share)).collect();
        if kinds.is_empty() {
            kinds.push(random.below(KINDS));
        }
        Palette {
            kinds,
            statements: 1 + random.below(4),
            library_only: random.chance(50),
        }
    }
}

/// Kinds of statements. The last ones contain others.
const KINDS: usize = 12;
const SIMPLE_KINDS: usize = 8;

/// Each function takes the depth left for nested calls.
struct Body<'a> {
    random: &'a mut Random,
    palette: &'a Palette,
    text: String,
    /// What a direct call can name.
    callees: Vec<String>,
    /// Enclosing blocks a branch can leave, and whether each is a loop.
    labels: Vec<bool>,
}

impl Body<'_> {
    /// An indirect call of any function in the table, by the state.
    fn index(&mut self) -> String {
        let shift = self.random.below(12);
        let slots = if self.palette.library_only { 7 } else { 15 };
        format!("(i32.and (i32.shr_u (call $next) (i32.const {shift})) (i32.const {slots}))")
    }

    fn statements(&mut self, depth: usize) {
        for _ in 0..1 + self.random.below(self.palette.statements) {
            self.statement(depth);
        }
    }

    fn statement(&mut self, depth: usize) {
        let less = "(i32.sub (local.get 0) (i32.const 1))";
        let kind = self.palette.kinds[self.random.below(self.palette.kinds.len())];
        match kind {
            SIMPLE_KINDS.. if depth == 0 => {}
            0 => self.text.push_str("(call $burn)"),
            // Nested calls end at depth 0, but each can make several.
            1 => {
                let callee = self.random.below(self.callees.len());
                let callee = &self.callees[callee];
                write!(
                    self.text,
                    "(if (i32.gt_s (local.get 0) (i32.const 0)) (then (call ${callee} {less})))"
                )
                .unwrap();
            }
            2 => {
                let index = self.index();
                write!(self.text, "(if (i32.gt_s (local.get 0) (i32.const 0)) (then (call_indirect $table (type $f) {less} {index})))").unwrap();
            }
            3 => {
                let which = self.random.below(16);
                write!(self.text, "(if (i32.gt_s (local.get 0) (i32.const 0)) (then (call $back {less} (i32.const {which}))))").unwrap();
            }
            // Tail calls never end.
            4 | 5 => {
                let index = self.index();
                let callee = self.random.below(self.callees.len());
                let call = if kind == 4 {
                    format!("(return_call ${} (local.get 0))", self.callees[callee])
                } else {
                    format!("(return_call_indirect $table (type $f) (local.get 0) {index})")
                };
                let mask = [0, 1, 3, 7][self.random.below(4)];
                write!(
                    self.text,
                    "(if (i32.eqz (i32.and (call $next) (i32.const {mask}))) (then {call}))"
                )
                .unwrap();
            }
            // Out of a block, or back to a loop.
            6 | 7 => {
                if let Some(depth) = self.labels.len().checked_sub(1) {
                    let to = self.random.below(depth + 1);
                    write!(
                        self.text,
                        "(br_if {to} (i32.and (call $next) (i32.const 1)))"
                    )
                    .unwrap();
                }
            }
            8 | 9 => {
                self.text.push_str("(loop (call $burn)");
                self.labels.push(true);
                self.statements(depth - 1);
                let mask = [0, 1, 7, 255][self.random.below(4)];
                write!(self.text, "(br_if 0 (i32.or (i32.eqz (i32.const {mask})) (i32.and (call $next) (i32.const {mask}))))").unwrap();
                self.labels.pop();
                self.text.push(')');
            }
            10 => {
                self.text
                    .push_str("(if (i32.and (call $next) (i32.const 1)) (then ");
                self.labels.push(false);
                self.statements(depth - 1);
                self.text.push_str(") (else ");
                self.statements(depth - 1);
                self.labels.pop();
                self.text.push_str("))");
            }
            _ => {
                self.text.push_str("(block ");
                self.labels.push(false);
                self.statements(depth - 1);
                self.labels.pop();
                self.text.push(')');
            }
        }
    }
}

/// `$burn` and `$next` run boundedly and never check.
const SHARED: &str = r#"
    (type $f (func (param i32)))
    (import "host" "fuse" (memory $fuse 1))
    (import "host" "state" (global $state (mut i32)))
    (import "host" "table" (table $table 16 funcref))
    (import "host" "back" (func $back (param i32 i32)))"#;
const HELPERS: &str = r#"
    (func $burn
        (i32.store (i32.const 0) (i32.sub (i32.load (i32.const 0)) (i32.const 1)))
        (if (i32.eqz (i32.load (i32.const 0))) (then unreachable)))
    (func $next (result i32)
        (global.set $state (i32.add (i32.mul (global.get $state) (i32.const 1103515245)) (i32.const 12345)))
        (i32.shr_u (global.get $state) (i32.const 16)))"#;

fn module(random: &mut Random, palette: &Palette, library: bool, exported: &[bool]) -> String {
    let mut text = format!("(module {SHARED}");
    let name = if library { "a" } else { "b" };
    let mut callees: Vec<String> = (0..FUNCTIONS).map(|at| format!("{name}{at}")).collect();
    if library {
        text.push_str("(@custom \"offscript.direct-exports.v1\" \"\")");
    } else {
        for (at, _) in exported
            .iter()
            .enumerate()
            .filter(|(_, exported)| **exported)
        {
            write!(text, "(import \"a\" \"a{at}\" (func $a{at} (type $f)))").unwrap();
            callees.push(format!("a{at}"));
        }
    }
    text.push_str(HELPERS);
    for at in 0..FUNCTIONS {
        let export = if !library || exported[at] {
            format!("(export \"{name}{at}\")")
        } else {
            String::new()
        };
        let mut body = Body {
            random: &mut *random,
            palette,
            text: String::new(),
            callees: callees.clone(),
            labels: Vec::new(),
        };
        body.statements(3);
        write!(
            text,
            "\n(func ${name}{at} {export} (type $f) (call $burn) {})",
            body.text
        )
        .unwrap();
    }
    // Half of the table each. The library references few functions.
    let offset = if library { 0 } else { 8 };
    for slot in 0..8 {
        let target = if library {
            random.below(3)
        } else {
            random.below(FUNCTIONS)
        };
        write!(
            text,
            "\n(elem (i32.const {}) func ${name}{target})",
            offset + slot
        )
        .unwrap();
    }
    text.push(')');
    text
}

#[derive(Default)]
struct Host {
    /// What the host function can call.
    exports: Vec<TypedFunc<i32, ()>>,
    checks: u64,
}

/// Run every export. Returns how many were interrupted.
fn run(engine: &Engine, seed: u64) -> Result<usize> {
    let mut random = Random(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
    let exported: Vec<bool> = (0..FUNCTIONS).map(|_| random.chance(70)).collect();
    let palette = Palette::new(&mut random);
    let library = module(&mut random, &palette, true, &exported);
    let user = module(&mut random, &palette, false, &exported);

    let mut store = Store::new(engine, Host::default());
    store.set_epoch_deadline(1 << 40);
    let mutable = GlobalType::new(ValType::I32, Mutability::Var);
    // The callback of a check can only reach memory.
    let fuse = Memory::new(&mut store, MemoryType::new(1, Some(1)))?;
    let state = Global::new(&mut store, mutable, Val::I32(seed as i32))?;
    let table = TableType::new(RefType::FUNCREF, 16, None);
    let table = Table::new(&mut store, table, Ref::Func(None))?;
    let mut linker = Linker::new(engine);
    linker.define(&store, "host", "fuse", fuse)?;
    linker.define(&store, "host", "state", state)?;
    linker.define(&store, "host", "table", table)?;
    linker.func_wrap(
        "host",
        "back",
        |mut caller: Caller<'_, Host>, depth: i32, which: i32| {
            let exports = &caller.data().exports;
            if exports.is_empty() {
                return Ok(());
            }
            let export = exports[which as usize % exports.len()].clone();
            export.call(&mut caller, depth)
        },
    )?;
    let mut exports = Vec::new();
    for (name, text) in [("a", &library), ("b", &user)] {
        let compiled = Module::new(engine, wat::parse_str(text)?)?;
        let instance = linker.instantiate(&mut store, &compiled)?;
        linker.instance(&mut store, name, instance)?;
        for at in 0..FUNCTIONS {
            if let Ok(export) = instance.get_typed_func(&mut store, &format!("{name}{at}")) {
                if name == "a" || !palette.library_only {
                    store.data_mut().exports.push(export.clone());
                }
                exports.push(export);
            }
        }
    }
    let address = fuse.data_ptr(&store) as usize;
    let refill = move || {
        // SAFETY: the memory lives as long as the store and never moves.
        unsafe { (address as *mut i32).write_volatile(FUSE) }
    };
    store.epoch_deadline_callback(move |mut store| {
        refill();
        store.data_mut().checks += 1;
        Ok(if store.data().checks < CHECKS {
            UpdateDeadline::Continue(0)
        } else {
            UpdateDeadline::Interrupt
        })
    });
    store.set_epoch_deadline(0);

    let mut interrupted = 0;
    for (at, export) in exports.iter().enumerate() {
        store.data_mut().checks = 0;
        refill();
        if let Err(error) = export.call(&mut store, 24) {
            match error.downcast_ref::<Trap>() {
                Some(Trap::Interrupt) => interrupted += 1,
                Some(Trap::StackOverflow) => {}
                _ => panic!("seed {seed}, export {at}: {error:?}\n{palette:?}\n{library}\n{user}"),
            }
        }
    }
    Ok(interrupted)
}

#[test]
fn random_programs_are_interrupted() -> Result<()> {
    let mut config = Config::new();
    config
        .wasm_function_references(true)
        .wasm_gc(true)
        .wasm_tail_call(true)
        .collector(Collector::Generational)
        .compiler_inlining(Inlining::Yes)
        .epoch_interruption(true)
        .offscript_host_entries_for_exports_only(true)
        .offscript_light_entries(true);
    let engine = Engine::new(&config)?;
    let first: u64 = std::env::var("SEED").map_or(0, |seed| seed.parse().unwrap());
    let count: u64 = std::env::var("SEEDS").map_or(1200, |count| count.parse().unwrap());
    let interrupted: usize = std::thread::scope(|scope| {
        let threads: Vec<_> = (0..8)
            .map(|thread| {
                let engine = &engine;
                scope.spawn(move || {
                    (first..first + count)
                        .filter(|seed| seed % 8 == thread)
                        .map(|seed| run(engine, seed).unwrap())
                        .sum::<usize>()
                })
            })
            .collect();
        threads
            .into_iter()
            .map(|thread| thread.join().unwrap())
            .sum()
    });
    // Otherwise the programs are too tame to test anything.
    assert!(interrupted as u64 > count / 2, "{interrupted} interrupted");
    Ok(())
}

/// What a module promises about its exports is checked where another module or
/// the host would break it.
mod direct_exports {
    use super::*;

    const LIBRARY: &str = r#"(module
        (@custom "offscript.direct-exports.v1" "")
        (type $f (func (param i32)))
        (func (export "call") (param (ref null $f) i32)
            (return_call_ref $f (local.get 1) (local.get 0)))
        (func (export "leaf") (param i32))
        (func $taken (export "taken") (param (ref null $f) i32)
            (return_call_ref $f (local.get 1) (local.get 0)))
        (func (export "take") (result funcref) (ref.func $taken)))"#;

    fn setup() -> Result<(Store<()>, Linker<()>)> {
        let mut config = Config::new();
        config
            .wasm_function_references(true)
            .wasm_tail_call(true)
            .epoch_interruption(true)
            .offscript_host_entries_for_exports_only(true)
            .offscript_light_entries(true);
        let engine = Engine::new(&config)?;
        let mut store = Store::new(&engine, ());
        store.set_epoch_deadline(1);
        let library = Module::new(&engine, wat::parse_str(LIBRARY)?)?;
        let library = Linker::new(&engine).instantiate(&mut store, &library)?;
        let mut linker = Linker::new(&engine);
        linker.instance(&mut store, "a", library)?;
        Ok((store, linker))
    }

    /// Instantiate a module both ways.
    fn link(body: &str) -> Result<Result<()>> {
        let (mut store, linker) = setup()?;
        let module = Module::new(
            store.engine(),
            wat::parse_str(format!(
                r#"(module
                (type $f (func (param i32)))
                (import "a" "call" (func $call (param (ref null $f) i32)))
                (import "a" "leaf" (func $leaf (param i32)))
                (import "a" "taken" (func $taken (param (ref null $f) i32)))
                (table 4 funcref)
                {body})"#
            ))?,
        )?;
        let first = linker.instantiate(&mut store, &module).map(|_| ());
        let second = linker
            .instantiate_pre(&module)?
            .instantiate(&mut store)
            .map(|_| ());
        assert_eq!(first.is_ok(), second.is_ok());
        Ok(first)
    }

    #[test]
    fn other_modules_only_call() -> Result<()> {
        // Calls, and references of functions that need no such promise: one
        // makes no indirect call, and one checks.
        link("(func (call $call (ref.null $f) (i32.const 0)))")??;
        link("(elem (i32.const 0) func $leaf $taken)")??;
        // A declaration alone is no reference.
        link("(elem declare func $call) (func (call $call (ref.null $f) (i32.const 0)))")??;
        for body in [
            "(elem (i32.const 0) func $call)",
            "(elem declare func $call) (func (result funcref) (ref.func $call))",
            "(global funcref (ref.func $call))",
            "(table funcref (elem (ref.func $call)))",
            // Its importers could reference it.
            "(export \"again\" (func $call))",
        ] {
            let error = link(body)?.expect_err(body).to_string();
            assert!(
                error.contains("function import 0 may only be called"),
                "{error}"
            );
        }
        Ok(())
    }

    #[test]
    fn cycles_through_an_export_are_interrupted() -> Result<()> {
        let (mut store, linker) = setup()?;
        let module = Module::new(
            store.engine(),
            wat::parse_str(
                r#"(module
                (type $f (func (param i32)))
                (import "a" "call" (func $call (param (ref null $f) i32)))
                (global $steps (export "steps") (mut i32) (i32.const 0))
                (elem declare func $again)
                (func $again (export "again") (type $f)
                    (global.set $steps (i32.add (global.get $steps) (i32.const 1)))
                    (if (i32.gt_u (global.get $steps) (i32.const 1000)) (then unreachable))
                    (return_call $call (ref.func $again) (local.get 0))))"#,
            )?,
        )?;
        let instance = linker.instantiate(&mut store, &module)?;
        let checks = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        let count = checks.clone();
        store.epoch_deadline_callback(move |_| {
            let checks = count.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            Ok(if checks < 100 {
                UpdateDeadline::Continue(0)
            } else {
                UpdateDeadline::Interrupt
            })
        });
        store.set_epoch_deadline(0);
        let again = instance.get_typed_func::<i32, ()>(&mut store, "again")?;
        let error = again.call(&mut store, 0).unwrap_err();
        assert_eq!(error.downcast_ref::<Trap>(), Some(&Trap::Interrupt));
        // One check in each round, that of `$again`.
        let steps = instance.get_global(&mut store, "steps").unwrap();
        assert_eq!(steps.get(&mut store).unwrap_i32(), 99);
        Ok(())
    }

    #[test]
    #[should_panic(expected = "may only be called directly")]
    fn the_host_makes_no_reference() {
        let (mut store, linker) = setup().unwrap();
        let call = linker
            .get(&mut store, "a", "call")
            .unwrap()
            .into_func()
            .unwrap();
        let table = TableType::new(RefType::FUNCREF, 1, None);
        let _ = Table::new(&mut store, table, Ref::Func(Some(call)));
    }
}
