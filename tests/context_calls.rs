//! Offscript: functions that keep their context and other constants in
//! registers throughout (Cranelift's `machinst::context_home`).
//!
//! Random programs over two instances that call each other directly, through
//! imports and through a shared table, also as tail calls, in rare blocks and
//! under exception handlers. Each function works on its own instance's
//! global and imported constants, so one that runs, or goes on after a call,
//! with the wrong context gives another answer than the interpreter below.
#![cfg(not(miri))]

use std::fmt::Write;
use wasmtime::*;

const FUNCTIONS: usize = 7;

/// The imported constants of each instance.
const CONSTANTS: [[i32; 4]; 2] = [[3, -5, i32::MAX, 0x1234_5678], [11, 1 << 20, -1, i32::MIN]];

/// A source of numbers that is the same in every run.
struct Random(u64);

impl Random {
    fn below(&mut self, limit: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 8) as usize % limit
    }
}

#[derive(Clone, Copy)]
enum Callee {
    /// A function of the same instance.
    Own(usize),
    /// A function of the first instance, which only the second can import.
    Import(usize),
    /// An entry of the shared table: the first instance's functions, then
    /// the second's.
    Table(usize),
}

enum Statement {
    /// Mix the accumulator into the instance's global.
    Global,
    /// Mix an imported constant plus `plus` into the accumulator.
    Constant { which: usize, plus: i32 },
    /// Call with the accumulator, and mix in the result. With `live`, other
    /// values live across the call want registers.
    Call { callee: Callee, live: bool },
    /// The same in a block that is hinted not to run, when the accumulator's
    /// low bits are `when`.
    Rare { callee: Callee, when: i64 },
    /// The same, with a handler for what the callee throws.
    Try { callee: Callee },
    /// Throw the accumulator if its low bits are `when`.
    Throw { when: i64 },
}

struct Function {
    statements: Vec<Statement>,
    tail: Option<Callee>,
}

struct Program {
    /// The functions of each instance.
    functions: [Vec<Function>; 2],
}

impl Program {
    fn random(random: &mut Random) -> Program {
        let mut instance = |second: bool| {
            (0..FUNCTIONS)
                .map(|index| {
                    // Some functions call nothing but later ones of their
                    // own instance, which is what makes keeping likely.
                    let plain = random.below(2) == 0;
                    let mut callee = |random: &mut Random| match random.below(4) {
                        _ if plain && index + 1 < FUNCTIONS => {
                            Callee::Own(index + 1 + random.below(FUNCTIONS - index - 1))
                        }
                        0 => Callee::Table(random.below(2 * FUNCTIONS)),
                        1 if second => Callee::Import(random.below(FUNCTIONS)),
                        _ => Callee::Own(random.below(FUNCTIONS)),
                    };
                    let statements = (0..random.below(4))
                        .map(|_| match random.below(11) {
                            8.. => Statement::Constant {
                                which: random.below(CONSTANTS[0].len()) & random.below(4),
                                plus: random.below(3) as i32 * 1000,
                            },
                            0 | 1 => Statement::Global,
                            2 | 3 => Statement::Call {
                                callee: callee(random),
                                live: random.below(2) == 0,
                            },
                            4 | 5 => Statement::Rare {
                                callee: callee(random),
                                when: random.below(4) as i64,
                            },
                            6 => Statement::Try {
                                callee: callee(random),
                            },
                            _ => Statement::Throw {
                                when: random.below(16) as i64,
                            },
                        })
                        .collect();
                    let tail = (random.below(3) == 0).then(|| callee(random));
                    Function { statements, tail }
                })
                .collect()
        };
        Program {
            functions: [instance(false), instance(true)],
        }
    }

    fn wat(&self, instance: usize) -> String {
        let mut wat = String::from("(module (type $f (func (param i64 i32) (result i64)))\n");
        for index in 0..CONSTANTS[0].len() {
            writeln!(
                wat,
                "(import \"constants{instance}\" \"{index}\" (global $c{index} i32))"
            )
            .unwrap();
        }
        if instance == 1 {
            for index in 0..FUNCTIONS {
                writeln!(
                    wat,
                    "(import \"first\" \"f{index}\" (func $import{index} (type $f)))"
                )
                .unwrap();
            }
            wat.push_str("(import \"first\" \"thrown\" (tag $thrown (param i64)))\n");
            wat.push_str("(import \"first\" \"table\" (table $table 14 funcref))\n");
            wat.push_str("(@custom \"offscript.one-instance-imports.v1\" \"\\7f\")\n");
        } else {
            wat.push_str("(tag $thrown (export \"thrown\") (param i64))\n");
            wat.push_str("(table $table (export \"table\") 14 funcref)\n");
        }
        write!(
            wat,
            "(elem (table $table) (i32.const {}) func",
            instance * FUNCTIONS
        )
        .unwrap();
        for index in 0..FUNCTIONS {
            write!(wat, " $f{index}").unwrap();
        }
        writeln!(
            wat,
            ")\n(global $g (export \"g\") (mut i64) (i64.const {instance}))"
        )
        .unwrap();
        for (index, function) in self.functions[instance].iter().enumerate() {
            write!(
                wat,
                "(func $f{index} (export \"f{index}\") (param $a i64) (param $depth i32) (result i64)
                (local $p i64) (local $q i64) (local $r i64) (local $s i64) (local $t i64)
                (if (i32.eqz (local.get $depth)) (then (return (i64.xor (local.get $a) (global.get $g)))))
                (local.set $depth (i32.sub (local.get $depth) (i32.const 1)))\n"
            )
            .unwrap();
            for statement in &function.statements {
                statement.wat(&mut wat);
            }
            match function.tail {
                Some(callee) => callee.wat(&mut wat, "return_call"),
                None => wat.push_str("(i64.add (local.get $a) (global.get $g))"),
            }
            wat.push_str(")\n");
        }
        wat.push(')');
        wat
    }
}

impl Callee {
    fn wat(self, wat: &mut String, call: &str) {
        match self {
            Callee::Own(index) => write!(wat, "({call} $f{index}"),
            Callee::Import(index) => write!(wat, "({call} $import{index}"),
            Callee::Table(_) => write!(wat, "({call}_indirect $table (type $f)"),
        }
        .unwrap();
        wat.push_str(" (local.get $a) (local.get $depth)");
        if let Callee::Table(index) = self {
            write!(wat, " (i32.const {index})").unwrap();
        }
        wat.push_str(")\n");
    }
}

impl Statement {
    fn wat(&self, wat: &mut String) {
        let mix = |wat: &mut String, callee: Callee| {
            wat.push_str("(local.set $a (i64.add (i64.mul (local.get $a) (i64.const 7)) ");
            callee.wat(wat, "call");
            wat.push_str("))\n");
        };
        match *self {
            Statement::Global => wat.push_str(
                "(global.set $g (i64.add (i64.mul (global.get $g) (i64.const 31)) (local.get $a)))\n",
            ),
            Statement::Constant { which, plus } => {
                wat.push_str("(local.set $a (i64.add (i64.rotl (local.get $a) (i64.const 9)) (i64.extend_i32_u ");
                match plus {
                    0 => write!(wat, "(global.get $c{which})"),
                    plus => write!(wat, "(i32.add (global.get $c{which}) (i32.const {plus}))"),
                }
                .unwrap();
                wat.push_str(")))\n");
            }
            Statement::Call { callee, live } => {
                if live {
                    for (index, name) in ["p", "q", "r", "s", "t"].iter().enumerate() {
                        write!(wat, "(local.set ${name} (i64.rotl (local.get $a) (i64.const {})))", index + 1).unwrap();
                    }
                }
                mix(wat, callee);
                if live {
                    for name in ["p", "q", "r", "s", "t"] {
                        write!(wat, "(local.set $a (i64.add (local.get $a) (local.get ${name})))").unwrap();
                    }
                }
            }
            Statement::Rare { callee, when } => {
                write!(
                    wat,
                    "(@metadata.code.branch_hint \"\\00\")
                    (if (i64.eq (i64.and (local.get $a) (i64.const 3)) (i64.const {when})) (then "
                )
                .unwrap();
                mix(wat, callee);
                wat.push_str("))\n");
            }
            Statement::Try { callee } => {
                wat.push_str("(local.set $a (block $caught (result i64) (try_table (catch $thrown $caught) ");
                mix(wat, callee);
                wat.push_str(") (local.get $a)))\n");
            }
            Statement::Throw { when } => write!(
                wat,
                "(if (i64.eq (i64.and (local.get $a) (i64.const 15)) (i64.const {when}))
                    (then (throw $thrown (local.get $a))))\n"
            )
            .unwrap(),
        }
    }
}

/// Runs a program the slow way. Calls give `Err` with what they throw.
struct Interpreter<'a> {
    program: &'a Program,
    globals: [i64; 2],
}

impl Interpreter<'_> {
    fn call(&mut self, instance: usize, callee: Callee, a: i64, depth: i32) -> Result<i64, i64> {
        match callee {
            Callee::Own(index) => self.run(instance, index, a, depth),
            Callee::Import(index) => self.run(0, index, a, depth),
            Callee::Table(index) => self.run(index / FUNCTIONS, index % FUNCTIONS, a, depth),
        }
    }

    fn run(&mut self, instance: usize, index: usize, mut a: i64, depth: i32) -> Result<i64, i64> {
        if depth == 0 {
            return Ok(a ^ self.globals[instance]);
        }
        let depth = depth - 1;
        let program = self.program;
        let function = &program.functions[instance][index];
        for statement in &function.statements {
            match *statement {
                Statement::Global => {
                    let global = &mut self.globals[instance];
                    *global = global.wrapping_mul(31).wrapping_add(a);
                }
                Statement::Constant { which, plus } => {
                    let constant = CONSTANTS[instance][which].wrapping_add(plus);
                    a = a.rotate_left(9).wrapping_add(i64::from(constant as u32));
                }
                Statement::Call { callee, live } => {
                    let before = a;
                    a = a
                        .wrapping_mul(7)
                        .wrapping_add(self.call(instance, callee, a, depth)?);
                    if live {
                        for by in 1..=5 {
                            a = a.wrapping_add(before.rotate_left(by));
                        }
                    }
                }
                Statement::Rare { callee, when } => {
                    if a & 3 == when {
                        a = a
                            .wrapping_mul(7)
                            .wrapping_add(self.call(instance, callee, a, depth)?);
                    }
                }
                Statement::Try { callee } => {
                    a = match self.call(instance, callee, a, depth) {
                        Ok(result) => a.wrapping_mul(7).wrapping_add(result),
                        Err(thrown) => thrown,
                    }
                }
                Statement::Throw { when } => {
                    if a & 15 == when {
                        return Err(a);
                    }
                }
            }
        }
        match function.tail {
            Some(callee) => self.call(instance, callee, a, depth),
            None => Ok(a.wrapping_add(self.globals[instance])),
        }
    }
}

fn check(engine: &Engine, seeds: std::ops::Range<u64>) -> Result<()> {
    for seed in seeds {
        let mut random = Random(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
        let program = Program::random(&mut random);
        let mut store = Store::new(engine, ());
        let mut linker = Linker::new(engine);
        let mut instances = Vec::new();
        for (index, name) in ["first", "second"].into_iter().enumerate() {
            for (which, &constant) in CONSTANTS[index].iter().enumerate() {
                let ty = GlobalType::new(ValType::I32, Mutability::Const);
                let global = Global::new(&mut store, ty, constant.into())?;
                linker.define(
                    &mut store,
                    &format!("constants{index}"),
                    &which.to_string(),
                    global,
                )?;
            }
            let module = Module::new(engine, program.wat(index))?;
            let instance = linker.instantiate(&mut store, &module)?;
            linker.instance(&mut store, name, instance)?;
            instances.push(instance);
        }
        let mut expected = Interpreter {
            program: &program,
            globals: [0, 1],
        };
        for index in 0..2 * FUNCTIONS {
            let (instance, function) = (index / FUNCTIONS, index % FUNCTIONS);
            let run = instances[instance]
                .get_typed_func::<(i64, i32), i64>(&mut store, &format!("f{function}"))?;
            for a in 0..4 {
                let context =
                    || format!("seed {seed}, instance {instance}, function {function}, {a}");
                let result = run.call(&mut store, (a, 5));
                match expected.run(instance, function, a, 5) {
                    Ok(value) => assert_eq!(result.unwrap(), value, "{}", context()),
                    Err(_) => {
                        assert!(result.unwrap_err().is::<ThrownException>(), "{}", context());
                        store.take_pending_exception();
                    }
                }
                for (instance, global) in instances.iter().zip(expected.globals) {
                    let g = instance
                        .get_global(&mut store, "g")
                        .unwrap()
                        .get(&mut store);
                    assert_eq!(g.unwrap_i64(), global, "{}", context());
                }
            }
        }
    }
    Ok(())
}

fn config() -> Config {
    let mut config = Config::new();
    config
        .wasm_exceptions(true)
        .wasm_function_references(true)
        .wasm_gc(true)
        .wasm_tail_call(true)
        .wasm_branch_hinting(true);
    config
}

#[test]
fn optimized_programs_keep_their_context() -> Result<()> {
    check(&Engine::new(&config())?, 0..150)
}

#[test]
fn unoptimized_programs_keep_their_context() -> Result<()> {
    check(
        &Engine::new(config().cranelift_opt_level(OptLevel::None))?,
        150..250,
    )
}

#[test]
fn inlined_programs_keep_their_context() -> Result<()> {
    check(
        &Engine::new(config().compiler_inlining(Inlining::Yes))?,
        250..400,
    )
}

#[test]
fn imports_of_one_instance_are_checked() -> Result<()> {
    let engine = Engine::new(&config())?;
    let module = Module::new(
        &engine,
        r#"(module (import "" "" (func)) (import "" "" (func)) (import "" "" (func))
            (@custom "offscript.one-instance-imports.v1" "\05"))"#,
    )?;
    let exporter = Module::new(&engine, r#"(module (func (export "")))"#)?;
    let mut store = Store::new(&engine, ());
    let mut function = || -> Result<Extern> {
        let instance = Instance::new(&mut store, &exporter, &[])?;
        Ok(instance.get_export(&mut store, "").unwrap())
    };
    let (one, other) = (function()?, function()?);
    let same = [one.clone(), other.clone(), one.clone()];
    Instance::new(&mut store, &module, &same)?;
    let error = Instance::new(&mut store, &module, &[one.clone(), one, other]).unwrap_err();
    assert!(error.to_string().contains("another instance"), "{error:?}");
    Ok(())
}

/// Another stack leaves other values in every register, so nothing can stay
/// in one while it runs. Both sides here use their own instance's globals and
/// imports often enough for a register otherwise.
#[test]
fn contexts_survive_other_stacks() -> Result<()> {
    if cfg!(not(all(target_arch = "x86_64", unix))) {
        return Ok(());
    }
    let engine = Engine::new(config().wasm_stack_switching(true))?;
    // The generator adds its own instance's global and the received numbers up
    // and hands out the sum after each, the other side does the same.
    let library = Module::new(
        &engine,
        r#"(module
            (global $own (mut i32) (i32.const 1000))
            (func (export "add") (param i32) (result i32)
                (global.set $own (i32.add (global.get $own) (local.get 0)))
                (global.get $own)))"#,
    )?;
    let uses =
        "(global.set $sum (i32.add (call $add (global.get $step)) (global.get $sum)))\n".repeat(8);
    let generator = Module::new(
        &engine,
        format!(
            r#"(module
            (type $ft (func)) (type $ct (cont $ft))
            (import "tags" "yield" (tag $yield (param i32)))
            (import "library" "add" (func $add (param i32) (result i32)))
            (global $sum (mut i32) (i32.const 0))
            (global $step (mut i32) (i32.const 3))
            (func (export "run") (local $n i32)
                (loop $again
                    {uses}
                    (suspend $yield (global.get $sum))
                    {uses}
                    (global.set $step (i32.add (global.get $step) (i32.const 1)))
                    (local.set $n (i32.add (local.get $n) (i32.const 1)))
                    (br_if $again (i32.lt_u (local.get $n) (i32.const 5))))
                (suspend $yield (global.get $sum))))"#
        ),
    )?;
    let driver = Module::new(
        &engine,
        format!(
            r#"(module
            (type $ft (func)) (type $ct (cont $ft))
            (import "tags" "yield" (tag $yield (param i32)))
            (import "library" "add" (func $add (param i32) (result i32)))
            (import "generator" "run" (func $run (type $ft)))
            (global $sum (mut i32) (i32.const 0))
            (global $step (mut i32) (i32.const 7))
            (elem declare func $run)
            (func (export "drive") (result i32) (local $k (ref null $ct))
                (local.set $k (cont.new $ct (ref.func $run)))
                (block $done
                    (loop $again
                        {uses}
                        (block $yielded (result i32 (ref $ct))
                            (resume $ct (on $yield $yielded) (local.get $k))
                            (br $done))
                        (local.set $k)
                        (global.set $step)
                        {uses}
                        (br $again)))
                {uses}
                (global.get $sum)))"#
        ),
    )?;
    let tags = Module::new(&engine, r#"(module (tag (export "yield") (param i32)))"#)?;
    let mut store = Store::new(&engine, ());
    let mut linker = Linker::new(&engine);
    for (name, module) in [
        ("tags", &tags),
        ("library", &library),
        ("generator", &generator),
    ] {
        let instance = linker.instantiate(&mut store, module)?;
        linker.instance(&mut store, name, instance)?;
    }
    let drive = linker
        .instantiate(&mut store, &driver)?
        .get_typed_func::<(), i32>(&mut store, "drive")?;

    // The same in Rust.
    let mut own = 1000i32;
    let mut uses = |sum: &mut i32, step: i32| {
        for _ in 0..8 {
            own = own.wrapping_add(step);
            *sum = sum.wrapping_add(own);
        }
    };
    let (mut sum, mut step) = (0i32, 7i32);
    let (mut inner, mut inner_step) = (0i32, 3i32);
    for round in 0..7 {
        uses(&mut sum, step);
        if (1..6).contains(&round) {
            uses(&mut inner, inner_step);
            inner_step += 1;
        }
        if round < 5 {
            uses(&mut inner, inner_step);
        }
        if round < 6 {
            step = inner;
            uses(&mut sum, step);
        }
    }
    uses(&mut sum, step);
    assert_eq!(drive.call(&mut store, ())?, sum);
    Ok(())
}
