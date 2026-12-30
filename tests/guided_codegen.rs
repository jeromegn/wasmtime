//! Offscript: compiling again with a profile that guides code generation.
//!
//! Such a compilation inlines hot calls, orders blocks and keeps registers for
//! the paths that ran. Each random program here runs once compiled as usual
//! and once like that, and both have to give the same results, traps,
//! exceptions and memory, also for arguments that take paths the profile did
//! not see.
#![cfg(all(target_arch = "x86_64", not(miri)))]

use std::fmt::Write;
use wasmtime::*;

const FUNCTIONS: usize = 8;

/// A source of numbers that is the same in every run.
#[derive(Clone)]
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 >> 8
    }

    fn below(&mut self, limit: usize) -> usize {
        self.next() as usize % limit
    }

    fn pick<'a>(&mut self, from: &[&'a str]) -> &'a str {
        from[self.below(from.len())]
    }
}

/// Writes the body of one function.
struct Writer {
    random: Random,
    wat: String,
    index: usize,
    /// How many more statements the function may get.
    budget: usize,
}

impl Writer {
    fn value(&mut self, depth: usize) {
        match self.random.below(if depth == 0 { 4 } else { 10 }) {
            0 | 1 => {
                let local = self.random.pick(&["a", "b", "x", "y"]);
                write!(self.wat, "(local.get ${local})").unwrap();
            }
            2 => {
                let value = self.random.below(9) as i32 - 2;
                write!(self.wat, "(i32.const {value})").unwrap();
            }
            3 => self.wat.push_str("(global.get $g)"),
            4 => {
                self.wat.push_str("(i32.load (i32.and (i32.const 252) ");
                self.value(depth - 1);
                self.wat.push_str("))");
            }
            5 => {
                let node = self.random.pick(&["r", "s"]);
                let field = self.random.pick(&["$value", "$other"]);
                write!(
                    self.wat,
                    "(if (result i32) (ref.is_null (local.get ${node})) (then (i32.const 3))
                        (else (struct.get $node {field} (local.get ${node}))))"
                )
                .unwrap();
            }
            _ => {
                let op = self
                    .random
                    .pick(&["add", "sub", "mul", "xor", "and", "shr_u", "rotl"]);
                write!(self.wat, "(i32.{op} ").unwrap();
                self.value(depth - 1);
                self.value(depth - 1);
                self.wat.push(')');
            }
        }
    }

    /// Values are small often enough for each side to be taken.
    fn condition(&mut self) {
        let mask = self.random.pick(&["1", "3", "3", "7", "15", "63"]);
        let op = self.random.pick(&["eqz", "eqz", "eqz", ""]);
        if op.is_empty() {
            self.wat.push_str("(i32.lt_s ");
            self.value(1);
            self.value(1);
            self.wat.push(')');
        } else {
            write!(self.wat, "(i32.eqz (i32.and (i32.const {mask}) ").unwrap();
            self.value(2);
            self.wat.push_str("))");
        }
    }

    fn arguments(&mut self) {
        self.value(2);
        self.value(1);
        let node = self
            .random
            .pick(&["(local.get $r)", "(local.get $s)", "(global.get $h)"]);
        self.wat.push_str(node);
    }

    fn callee(&mut self) -> Option<usize> {
        let later = FUNCTIONS - self.index - 1;
        (later > 0).then(|| self.index + 1 + self.random.below(later))
    }

    fn statements(&mut self, most: usize, depth: usize) {
        for _ in 0..1 + self.random.below(most) {
            if self.budget == 0 {
                return;
            }
            self.budget -= 1;
            self.statement(depth);
        }
    }

    fn statement(&mut self, depth: usize) {
        let local = self.random.pick(&["a", "b", "x", "y"]);
        match self.random.below(24) {
            0..=2 => {
                write!(self.wat, "(local.set ${local} ").unwrap();
                self.value(3);
                self.wat.push_str(")\n");
            }
            3 => {
                self.wat.push_str("(i32.store (i32.and (i32.const 252) ");
                self.value(1);
                self.wat.push(')');
                self.value(2);
                self.wat.push_str(")\n");
            }
            4 => {
                self.wat.push_str("(global.set $g ");
                self.value(2);
                self.wat.push_str(")\n");
            }
            5 => {
                self.wat.push_str("(local.set $s (struct.new $node ");
                self.value(1);
                self.value(1);
                let node = self.random.pick(&["(local.get $r)", "(ref.null $node)"]);
                write!(self.wat, "{node}))\n").unwrap();
            }
            6 => {
                let node = self.random.pick(&["r", "s"]);
                write!(self.wat, "(global.set $h (local.get ${node}))\n").unwrap();
            }
            7 => {
                let node = self.random.pick(&["r", "s"]);
                write!(
                    self.wat,
                    "(if (ref.is_null (local.get ${node})) (then (nop)) (else (struct.set $node $value (local.get ${node}) "
                )
                .unwrap();
                self.value(1);
                self.wat.push_str(")))\n");
            }
            8 => self.wat.push_str(
                "(if (ref.is_null (local.get $s)) (then) (else (local.set $s (struct.get $node $next (local.get $s)))))\n",
            ),
            9 | 10 if depth > 0 => {
                self.wat.push_str("(if ");
                self.condition();
                self.wat.push_str("(then ");
                self.statements(3, depth - 1);
                self.wat.push_str(") (else ");
                self.statements(2, depth - 1);
                self.wat.push_str("))\n");
            }
            11..=13 if depth > 0 => {
                self.wat.push_str("(if ");
                self.condition();
                self.wat.push_str("(then ");
                self.statements(2, depth - 1);
                self.wat.push_str("(return ");
                self.value(2);
                self.wat.push_str(")))\n");
            }
            14 if depth == 2 => {
                self.wat.push_str("(local.set $n (i32.and (i32.const 7) ");
                self.value(1);
                self.wat.push_str("))\n(loop $again ");
                self.statements(3, 0);
                self.wat.push_str(
                    "(br_if $again (i32.gt_s (local.tee $n (i32.sub (local.get $n) (i32.const 1))) (i32.const 0))))\n",
                );
            }
            15 if depth > 0 => {
                self.wat.push_str(
                    "(block $z (block $o (block $t (br_table $z $o $t $z (i32.and (i32.const 3) ",
                );
                self.value(1);
                self.wat.push_str(")))\n");
                self.statements(2, depth - 1);
                self.wat.push_str(")\n");
                self.statements(2, depth - 1);
                self.wat.push_str(")\n");
            }
            16..=18 => {
                let Some(callee) = self.callee() else { return };
                let rare = self.random.below(2) == 0;
                if rare {
                    self.wat.push_str("(if ");
                    self.condition();
                    self.wat.push_str("(then ");
                }
                write!(self.wat, "(local.set ${local} (i32.add (local.get ${local}) (call $f{callee} ").unwrap();
                self.arguments();
                self.wat.push_str(")))");
                if rare {
                    self.wat.push_str("))");
                }
                self.wat.push('\n');
            }
            19 => {
                let Some(callee) = self.callee() else { return };
                self.wat.push_str("(if ");
                self.condition();
                write!(self.wat, "(then (return_call $f{callee} ").unwrap();
                self.arguments();
                self.wat.push_str(")))\n");
            }
            20 => {
                let Some(callee) = self.callee() else { return };
                write!(
                    self.wat,
                    "(local.set ${local} (block $caught (result i32) (try_table (result i32) (catch $thrown $caught) (call $f{callee} "
                )
                .unwrap();
                self.arguments();
                self.wat.push_str("))))\n");
            }
            21 => {
                self.wat.push_str("(if (i32.eq (i32.const 77) (i32.and (i32.const 127) ");
                self.value(2);
                self.wat.push_str(")) (then (throw $thrown (local.get $a))))\n");
            }
            22 => {
                self.wat.push_str("(if (i32.eq (i32.const 99) (i32.and (i32.const 127) ");
                self.value(2);
                self.wat.push_str(")) (then (unreachable)))\n");
            }
            _ => {
                write!(self.wat, "(local.set ${local} ").unwrap();
                self.value(2);
                self.wat.push_str(")\n");
            }
        }
    }
}

fn program(seed: u64) -> String {
    let mut wat = String::from(
        "(module
            (rec (type $node (struct (field $value (mut i32)) (field $other i32) (field $next (ref null $node)))))
            (type $f (func (param i32 i32 (ref null $node)) (result i32)))
            (memory (export \"memory\") 1)
            (tag $thrown (param i32))
            (global $g (export \"g\") (mut i32) (i32.const 1))
            (global $h (mut (ref null $node)) (ref.null $node))
            (func (export \"sum\") (result i32) (local $n (ref null $node)) (local $sum i32) (local $left i32)
                (local.set $n (global.get $h)) (local.set $left (i32.const 100))
                (block $end (loop $next
                    (br_if $end (ref.is_null (local.get $n)))
                    (br_if $end (i32.eqz (local.tee $left (i32.sub (local.get $left) (i32.const 1)))))
                    (local.set $sum (i32.add (i32.mul (local.get $sum) (i32.const 31))
                        (i32.xor (struct.get $node $value (local.get $n)) (struct.get $node $other (local.get $n)))))
                    (local.set $n (struct.get $node $next (local.get $n)))
                    (br $next)))
                (local.get $sum))\n",
    );
    for index in 0..FUNCTIONS {
        let mut writer = Writer {
            random: Random((seed * 64 + index as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1),
            wat: String::new(),
            index,
            budget: 14,
        };
        writer.random.next();
        writer.statements(6, 2);
        writer.value(3);
        write!(
            wat,
            "(func $f{index} (type $f) (param $a i32) (param $b i32) (param $r (ref null $node)) (result i32)
                (local $x i32) (local $y i32) (local $n i32) (local $s (ref null $node))
                {})
            (func (export \"f{index}\") (param i32 i32) (result i32)
                (call $f{index} (local.get 0) (local.get 1)
                    (struct.new $node (local.get 1) (local.get 0) (global.get $h))))\n",
            writer.wat
        )
        .unwrap();
    }
    wat.push(')');
    wat
}

fn config() -> Config {
    let mut config = Config::new();
    config
        .wasm_gc(true)
        .wasm_function_references(true)
        .wasm_exceptions(true)
        .compiler_inlining(Inlining::Yes)
        .offscript_accept_block_counters(true)
        // Collect now and then.
        .gc_heap_initial_size(64 << 10)
        .gc_heap_reservation(1 << 20);
    config
}

/// Run every function with many arguments, and describe all that happened.
fn run(module: &Module, seed: u64, calls: usize) -> Result<Vec<String>> {
    let mut store = Store::new(module.engine(), ());
    let instance = Instance::new(&mut store, module, &[])?;
    let memory = instance.get_memory(&mut store, "memory").unwrap();
    let g = instance.get_global(&mut store, "g").unwrap();
    let sum = instance.get_typed_func::<(), i32>(&mut store, "sum")?;
    let mut random = Random(seed.wrapping_mul(0x2545_f491_4f6c_dd1d) | 1);
    let mut log = Vec::new();
    for index in (0..FUNCTIONS).rev() {
        let f = instance.get_typed_func::<(i32, i32), i32>(&mut store, &format!("f{index}"))?;
        for _ in 0..calls {
            let (a, b) = (
                random.below(40) as i32 - 4,
                random.next() as i32 >> random.below(32),
            );
            let outcome = match f.call(&mut store, (a, b)) {
                Ok(value) => format!("{value}"),
                Err(error) if error.is::<ThrownException>() => {
                    store.take_pending_exception();
                    "thrown".into()
                }
                Err(error) => format!("{:?}", error.downcast::<Trap>()?),
            };
            let memory = memory.data(&store)[..256]
                .iter()
                .fold(0_u32, |hash, &byte| {
                    hash.wrapping_mul(31).wrapping_add(byte.into())
                });
            let g = g.get(&mut store).unwrap_i32();
            let sum = sum.call(&mut store, ())?;
            log.push(format!(
                "f{index}({a}, {b}) = {outcome}, {memory:x} {g} {sum}"
            ));
        }
    }
    Ok(log)
}

/// Count, inline the hot calls, count again, and compile for the counts.
fn guided(engine: &Engine, wasm: &[u8], seed: u64, inline: bool) -> Result<Module> {
    let mut collecting = config();
    unsafe { collecting.cranelift_flag_enable("enable_block_counters") };
    let collecting = Engine::new(&collecting)?;
    let count = |hot: Option<&OffscriptHotCalls>| -> Result<Module> {
        let mut builder = CodeBuilder::new(&collecting);
        builder.wasm_binary(wasm, None)?;
        if let Some(hot) = hot {
            builder.offscript_inline_hot_calls(hot);
        }
        let module = unsafe { Module::deserialize(engine, builder.compile_module_serialized()?)? };
        run(&module, seed, 60)?;
        Ok(module)
    };
    let mut measured = count(None)?;
    let mut hot = None;
    if inline {
        let mut builder = CodeBuilder::new(engine);
        builder
            .wasm_binary(wasm, None)?
            .offscript_block_layout(&measured)?;
        builder.offscript_collect_calls();
        builder.compile_module_serialized()?;
        let calls = OffscriptHotCalls::new(&builder.offscript_take_calls());
        measured = count(Some(&calls))?;
        hot = Some(calls);
    }
    let mut builder = CodeBuilder::new(engine);
    builder
        .wasm_binary(wasm, None)?
        .offscript_block_layout(&measured)?;
    if let Some(hot) = &hot {
        builder.offscript_inline_hot_calls(hot);
    }
    builder.offscript_guide_codegen();
    unsafe { Module::deserialize(engine, builder.compile_module_serialized()?) }
}

#[test]
fn random_programs_behave_the_same() -> Result<()> {
    let engine = Engine::new(&config())?;
    let first: u64 = std::env::var("SEED").map_or(0, |seed| seed.parse().unwrap());
    let count: u64 = std::env::var("SEEDS").map_or(120, |count| count.parse().unwrap());
    std::thread::scope(|scope| {
        let threads: Vec<_> = (0..8)
            .map(|thread| {
                let engine = &engine;
                scope.spawn(move || -> Result<()> {
                    for seed in (first..first + count).filter(|seed| seed % 8 == thread) {
                        let wasm = wat::parse_str(program(seed))?;
                        let plain = Module::new(engine, &wasm)?;
                        let guided = guided(engine, &wasm, seed, seed % 16 < 8)?;
                        // Different arguments than those of the profile.
                        for seed in [seed, seed + 1000] {
                            let expected = run(&plain, seed, 200)?;
                            for (at, (got, expected)) in
                                run(&guided, seed, 200)?.iter().zip(&expected).enumerate()
                            {
                                assert_eq!(got, expected, "seed {seed}, call {at}");
                            }
                        }
                    }
                    Ok(())
                })
            })
            .collect();
        for thread in threads {
            thread.join().unwrap().unwrap();
        }
    });
    Ok(())
}
