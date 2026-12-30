//! Offscript: random programs over GC objects agree with an interpreter.
//!
//! They cover how the backend addresses and initializes objects: 32-bit
//! addresses relative to the heap's segment, addresses recomputed where an
//! allocation's paths join (`object_addresses`), merged zero stores
//! (`zero_stores`), bounds checks and kind tests on memory operands, facts
//! from `|` and `&` conditions (`branch_facts`), and tail calls that leave
//! stack arguments in place (`Lower::forwarded_stack_args`).
#![cfg(not(miri))]

use std::fmt::Write;
use wasmtime::*;

const FUNCTIONS: usize = 5;
const STRUCTS: usize = 3;
const ARRAYS: usize = 2;
const NUMBERS: usize = 3;

/// A source of numbers that is the same in every run.
struct Random(u64);

impl Random {
    fn below(&mut self, limit: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 8) as usize % limit
    }

    fn chance(&mut self, one_in: usize) -> bool {
        self.below(one_in) == 0
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    I8,
    I16,
    I32,
    I64,
    F64,
    Any,
}

/// Something to store: converted to the type of the field.
#[derive(Clone, Copy)]
enum Source {
    Zero,
    Constant(i32),
    /// The accumulator.
    Accumulator,
    /// For a reference: one of the structs or arrays. Otherwise a number.
    Local(usize),
}

#[derive(Clone, Copy)]
enum Index {
    Constant(u32),
    /// The accumulator's low bits.
    Masked(u32),
}

#[derive(Clone, Copy)]
enum Test {
    Bits(i64),
    /// Whether a field that holds a reference is of a kind (`KINDS`).
    Is(usize, usize, usize),
}

const KINDS: [&str; 7] = [
    "(ref struct)",
    "(ref array)",
    "(ref eq)",
    "(ref i31)",
    "(ref any)",
    "(ref $s)",
    "(ref null struct)",
];

enum Statement {
    New(usize, Vec<Source>),
    NewDefault(usize),
    Set(usize, usize, Source),
    Get(usize, usize),
    NewArray(usize, Vec<Source>),
    NewArrayDefault(usize, u32),
    ArraySet(usize, Index, Source),
    ArrayGet(usize, Index),
    /// Combine two tests with `|` or `&`, and test the first again inside.
    If(bool, [Test; 2], Vec<Statement>, Vec<Statement>),
    /// Allocate garbage.
    Garbage(u32),
    /// Collect.
    Collect,
}

struct Function {
    statements: Vec<Statement>,
    /// The next function, and which locals its parameters are.
    next: usize,
    structs: [usize; STRUCTS],
    arrays: [usize; ARRAYS],
    numbers: [usize; NUMBERS],
}

struct Program {
    fields: Vec<Kind>,
    functions: Vec<Function>,
}

fn source(random: &mut Random) -> Source {
    match random.below(8) {
        0..5 => Source::Zero,
        5 => Source::Constant([1, -1, 7, i32::MIN, i32::MAX][random.below(5)]),
        6 => Source::Accumulator,
        _ => Source::Local(random.below(STRUCTS + ARRAYS)),
    }
}

impl Program {
    fn random(random: &mut Random) -> Program {
        let fields: Vec<_> = (0..4 + random.below(40))
            .map(|_| match random.below(16) {
                0 => Kind::I8,
                1 => Kind::I16,
                2..5 => Kind::I32,
                5 => Kind::I64,
                6 => Kind::F64,
                _ => Kind::Any,
            })
            .chain([Kind::Any])
            .collect();
        let functions = (0..FUNCTIONS)
            .map(|_| {
                let count = 2 + random.below(8);
                let mut pick = |limit| random.below(limit);
                let (structs, arrays, numbers) = (
                    [0; STRUCTS].map(|_| pick(STRUCTS)),
                    [0; ARRAYS].map(|_| pick(ARRAYS)),
                    [0; NUMBERS].map(|_| pick(NUMBERS)),
                );
                // Often most of the parameters stay where they are.
                let stay = pick(2) == 0;
                Function {
                    next: pick(FUNCTIONS),
                    structs: if stay { [0, 1, 2] } else { structs },
                    arrays: if stay && pick(2) == 0 { [0, 1] } else { arrays },
                    numbers: if stay { [0, 1, 2] } else { numbers },
                    statements: statements(random, &fields, count, 0),
                }
            })
            .collect();
        Program { fields, functions }
    }

    fn wat(&self) -> String {
        let mut wat = String::from("(module (import \"\" \"collect\" (func $collect)) (type $s (struct");
        for kind in &self.fields {
            let ty = match kind {
                Kind::I8 => "i8",
                Kind::I16 => "i16",
                Kind::I32 => "i32",
                Kind::I64 => "i64",
                Kind::F64 => "f64",
                Kind::Any => "anyref",
            };
            write!(wat, " (field (mut {ty}))").unwrap();
        }
        wat.push_str(
            r#"))
            (type $a (array (mut anyref)))
            (type $garbage (array i64))
            (func $mix (param $acc i64) (param $x i64) (result i64)
                (i64.xor (i64.mul (local.get $acc) (i64.const 31)) (local.get $x)))
            (func $describe (param $x anyref) (result i64)
                (if (ref.is_null (local.get $x)) (then (return (i64.const 1))))
                (if (ref.test (ref i31) (local.get $x))
                    (then (return (i64.add (i64.const 100)
                        (i64.extend_i32_s (i31.get_s (ref.cast (ref i31) (local.get $x))))))))
                (if (ref.test (ref $a) (local.get $x))
                    (then (return (i64.add (i64.const 2)
                        (i64.extend_i32_u (array.len (ref.cast (ref $a) (local.get $x))))))))
                (if (ref.test (ref $s) (local.get $x)) (then (return (i64.const -3))))
                (unreachable))
            "#,
        );
        for (index, function) in self.functions.iter().enumerate() {
            write!(wat, "(func $f{index} (export \"f{index}\") {PARAMETERS} (result i64)\n").unwrap();
            self.statements(&mut wat, &function.statements);
            wat.push_str("(if (i32.eqz (local.get $fuel)) (then (return (call $digest (local.get $acc)");
            for i in 0..STRUCTS {
                write!(wat, " (local.get $s{i})").unwrap();
            }
            for i in 0..ARRAYS {
                write!(wat, " (local.get $a{i})").unwrap();
            }
            wat.push_str("))))\n");
            write!(
                wat,
                "(return_call $f{} (local.get $acc) (i32.sub (local.get $fuel) (i32.const 1))",
                function.next
            )
            .unwrap();
            for i in function.structs {
                write!(wat, " (local.get $s{i})").unwrap();
            }
            for i in function.arrays {
                write!(wat, " (local.get $a{i})").unwrap();
            }
            for i in function.numbers {
                write!(wat, " (local.get $n{i})").unwrap();
            }
            wat.push_str("))\n");
        }
        // Everything that the objects contain.
        wat.push_str("(func $digest (param $acc i64)");
        for i in 0..STRUCTS {
            write!(wat, " (param $s{i} (ref $s))").unwrap();
        }
        for i in 0..ARRAYS {
            write!(wat, " (param $a{i} (ref $a))").unwrap();
        }
        wat.push_str(" (result i64) (local $i i32)\n");
        for object in 0..STRUCTS {
            for field in 0..self.fields.len() {
                self.statements(&mut wat, &[Statement::Get(object, field)]);
            }
        }
        for i in 0..ARRAYS {
            write!(
                wat,
                "(local.set $i (i32.const 0))
                 (block $done (loop $next
                    (br_if $done (i32.ge_u (local.get $i) (array.len (local.get $a{i}))))
                    (local.set $acc (call $mix (local.get $acc) (call $describe
                        (array.get $a (local.get $a{i}) (local.get $i)))))
                    (local.set $i (i32.add (local.get $i) (i32.const 1)))
                    (br $next)))\n"
            )
            .unwrap();
        }
        wat.push_str("(local.get $acc))\n");
        write!(
            wat,
            "(func (export \"run\") (param $acc i64) (result i64)
                (call $f0 (local.get $acc) (i32.const 12)"
        )
        .unwrap();
        for _ in 0..STRUCTS {
            wat.push_str(" (struct.new_default $s)");
        }
        for _ in 0..ARRAYS {
            wat.push_str(" (array.new_default $a (i32.const 5))");
        }
        wat.push_str(" (i32.const 3) (i32.const 5) (i32.const 9))))");
        wat
    }

    fn value(&self, wat: &mut String, kind: Kind, source: Source) {
        let number = match source {
            Source::Zero => String::from("(i64.const 0)"),
            Source::Constant(x) => format!("(i64.const {x})"),
            Source::Accumulator => String::from("(local.get $acc)"),
            Source::Local(i) => format!("(i64.extend_i32_s (local.get $n{}))", i % NUMBERS),
        };
        match (kind, source) {
            (Kind::Any, Source::Zero) => wat.push_str("(ref.null any)"),
            (Kind::Any, Source::Local(i)) if i < STRUCTS => write!(wat, "(local.get $s{i})").unwrap(),
            (Kind::Any, Source::Local(i)) => write!(wat, "(local.get $a{})", i - STRUCTS).unwrap(),
            (Kind::Any, _) => write!(wat, "(ref.i31 (i32.wrap_i64 {number}))").unwrap(),
            (Kind::I64, _) => wat.push_str(&number),
            (Kind::F64, Source::Zero) => wat.push_str("(f64.const 0)"),
            (Kind::F64, _) => write!(wat, "(f64.convert_i64_s {number})").unwrap(),
            (_, Source::Zero) => wat.push_str("(i32.const 0)"),
            (_, Source::Constant(x)) => write!(wat, "(i32.const {x})").unwrap(),
            _ => write!(wat, "(i32.wrap_i64 {number})").unwrap(),
        }
    }

    fn test(&self, wat: &mut String, test: Test) {
        match test {
            Test::Bits(mask) => {
                write!(wat, "(i64.ne (i64.and (local.get $acc) (i64.const {mask})) (i64.const 0))").unwrap()
            }
            Test::Is(object, field, kind) => write!(
                wat,
                "(ref.test {} (struct.get $s {field} (local.get $s{object})))",
                KINDS[kind]
            )
            .unwrap(),
        }
    }

    fn statements(&self, wat: &mut String, statements: &[Statement]) {
        let index = |index: &Index| match index {
            Index::Constant(i) => format!("(i32.const {i})"),
            Index::Masked(mask) => format!("(i32.wrap_i64 (i64.and (local.get $acc) (i64.const {mask})))"),
        };
        for statement in statements {
            match statement {
                Statement::New(to, values) => {
                    write!(wat, "(local.set $s{to} (struct.new $s").unwrap();
                    for (&kind, &source) in self.fields.iter().zip(values) {
                        wat.push(' ');
                        self.value(wat, kind, source);
                    }
                    wat.push_str("))");
                }
                Statement::NewDefault(to) => {
                    write!(wat, "(local.set $s{to} (struct.new_default $s))").unwrap()
                }
                Statement::Set(object, field, source) => {
                    write!(wat, "(struct.set $s {field} (local.get $s{object}) ").unwrap();
                    self.value(wat, self.fields[*field], *source);
                    wat.push(')');
                }
                Statement::Get(object, field) => {
                    let get = |suffix| format!("(struct.get{suffix} $s {field} (local.get $s{object}))");
                    let value = match self.fields[*field] {
                        Kind::I8 | Kind::I16 => format!("(i64.extend_i32_s {})", get("_s")),
                        Kind::I32 => format!("(i64.extend_i32_s {})", get("")),
                        Kind::I64 => get(""),
                        Kind::F64 => format!("(i64.reinterpret_f64 {})", get("")),
                        Kind::Any => format!("(call $describe {})", get("")),
                    };
                    write!(wat, "(local.set $acc (call $mix (local.get $acc) {value}))").unwrap();
                }
                Statement::NewArray(to, values) => {
                    write!(wat, "(local.set $a{to} (array.new_fixed $a {}", values.len()).unwrap();
                    for &source in values {
                        wat.push(' ');
                        self.value(wat, Kind::Any, source);
                    }
                    wat.push_str("))");
                }
                Statement::NewArrayDefault(to, length) => {
                    write!(wat, "(local.set $a{to} (array.new_default $a (i32.const {length})))").unwrap()
                }
                Statement::ArraySet(array, at, source) => {
                    write!(wat, "(array.set $a (local.get $a{array}) {} ", index(at)).unwrap();
                    self.value(wat, Kind::Any, *source);
                    wat.push(')');
                }
                Statement::ArrayGet(array, at) => write!(
                    wat,
                    "(local.set $acc (call $mix (local.get $acc) (call $describe
                        (array.get $a (local.get $a{array}) {}))))",
                    index(at)
                )
                .unwrap(),
                Statement::If(or, tests, then, other) => {
                    write!(wat, "(if (i32.{} ", if *or { "or" } else { "and" }).unwrap();
                    self.test(wat, tests[0]);
                    wat.push(' ');
                    self.test(wat, tests[1]);
                    wat.push(')');
                    for (name, body, mark) in [("then", then, 0), ("else", other, 2)] {
                        write!(wat, "({name} (local.set $acc (i64.add (local.get $acc) (i64.extend_i32_u (select (i32.const {}) (i32.const {}) ", mark + 1, mark + 2).unwrap();
                        self.test(wat, tests[0]);
                        wat.push_str("))))\n(if ");
                        self.test(wat, tests[0]);
                        wat.push_str("(then\n");
                        self.statements(wat, body);
                        wat.push_str(")))");
                    }
                    wat.push(')');
                }
                Statement::Garbage(length) => {
                    write!(wat, "(drop (array.new_default $garbage (i32.const {length})))").unwrap()
                }
                Statement::Collect => wat.push_str("(call $collect)"),
            }
            wat.push('\n');
        }
    }
}

/// Nine of these do not fit in registers.
const PARAMETERS: &str = "(param $acc i64) (param $fuel i32)
    (param $s0 (ref $s)) (param $s1 (ref $s)) (param $s2 (ref $s))
    (param $a0 (ref $a)) (param $a1 (ref $a))
    (param $n0 i32) (param $n1 i32) (param $n2 i32)";

fn statements(random: &mut Random, fields: &[Kind], count: usize, depth: usize) -> Vec<Statement> {
    let index = |random: &mut Random| match random.below(8) {
        0..3 => Index::Masked(1),
        // Rarely out of bounds.
        3 if random.chance(6) => Index::Constant(4 + random.below(3) as u32),
        _ => Index::Constant(random.below(4) as u32),
    };
    (0..count)
        .map(|_| match random.below(20) {
            0..3 => Statement::New(random.below(STRUCTS), fields.iter().map(|_| source(random)).collect()),
            3 | 4 => Statement::NewDefault(random.below(STRUCTS)),
            5..9 => Statement::Set(random.below(STRUCTS), random.below(fields.len()), source(random)),
            9 | 10 => Statement::Get(random.below(STRUCTS), random.below(fields.len())),
            11 => Statement::NewArray(random.below(ARRAYS), (0..4 + random.below(9)).map(|_| source(random)).collect()),
            12 => Statement::NewArrayDefault(random.below(ARRAYS), 4 + random.below(60) as u32),
            13 | 14 => Statement::ArraySet(random.below(ARRAYS), index(random), source(random)),
            15 => Statement::ArrayGet(random.below(ARRAYS), index(random)),
            16 => Statement::Garbage(random.below(3000) as u32),
            17 if random.chance(3) => Statement::Collect,
            _ if depth < 2 => {
                let mut test = |random: &mut Random| {
                    let field = random.below(fields.len());
                    if fields[field] == Kind::Any {
                        Test::Is(random.below(STRUCTS), field, random.below(KINDS.len()))
                    } else {
                        Test::Bits(1 << random.below(6))
                    }
                };
                Statement::If(
                    random.chance(2),
                    [test(random), test(random)],
                    { let count = random.below(3); statements(random, fields, count, depth + 1) },
                    { let count = random.below(3); statements(random, fields, count, depth + 1) },
                )
            }
            _ => Statement::Get(random.below(STRUCTS), random.below(fields.len())),
        })
        .collect()
}

#[derive(Clone, Copy)]
enum Item {
    Null,
    Small(i32),
    Struct,
    Array(usize),
    Number(i64),
    Float(f64),
}

enum Object {
    Struct(Vec<Item>),
    Array(Vec<Item>),
}

/// An out-of-bounds access.
struct Trap;

struct Interpreter<'a> {
    program: &'a Program,
    heap: Vec<Object>,
    accumulator: i64,
    structs: [usize; STRUCTS],
    arrays: [usize; ARRAYS],
    numbers: [i32; NUMBERS],
}

impl Interpreter<'_> {
    fn allocate(&mut self, object: Object) -> usize {
        self.heap.push(object);
        self.heap.len() - 1
    }

    fn value(&self, kind: Kind, source: Source) -> Item {
        let number = match source {
            Source::Zero => 0,
            Source::Constant(x) => x.into(),
            Source::Accumulator => self.accumulator,
            Source::Local(i) => self.numbers[i % NUMBERS].into(),
        };
        match (kind, source) {
            (Kind::Any, Source::Zero) => Item::Null,
            (Kind::Any, Source::Local(i)) if i < STRUCTS => Item::Struct,
            (Kind::Any, Source::Local(i)) => match &self.heap[self.arrays[i - STRUCTS]] {
                Object::Array(items) => Item::Array(items.len()),
                Object::Struct(_) => unreachable!(),
            },
            (Kind::Any, _) => Item::Small((number as i32) << 1 >> 1),
            (Kind::I8, _) => Item::Number((number as i8).into()),
            (Kind::I16, _) => Item::Number((number as i16).into()),
            (Kind::I32, _) => Item::Number((number as i32).into()),
            (Kind::I64, _) => Item::Number(number),
            (Kind::F64, _) => Item::Float(number as f64),
        }
    }

    fn zero(kind: Kind) -> Item {
        match kind {
            Kind::Any => Item::Null,
            Kind::F64 => Item::Float(0.0),
            _ => Item::Number(0),
        }
    }

    fn field(&mut self, object: usize, field: usize) -> &mut Item {
        match &mut self.heap[self.structs[object]] {
            Object::Struct(items) => &mut items[field],
            Object::Array(_) => unreachable!(),
        }
    }

    fn element(&mut self, array: usize, index: Index) -> Result<&mut Item, Trap> {
        let index = match index {
            Index::Constant(i) => i as usize,
            Index::Masked(mask) => (self.accumulator & i64::from(mask)) as usize,
        };
        match &mut self.heap[self.arrays[array]] {
            Object::Array(items) => items.get_mut(index).ok_or(Trap),
            Object::Struct(_) => unreachable!(),
        }
    }

    fn mix(&mut self, item: Item) {
        let x = match item {
            Item::Null => 1,
            Item::Small(x) => 100 + i64::from(x),
            Item::Array(length) => 2 + length as i64,
            Item::Struct => -3,
            Item::Number(x) => x,
            Item::Float(x) => x.to_bits() as i64,
        };
        self.accumulator = self.accumulator.wrapping_mul(31) ^ x;
    }

    fn test(&mut self, test: Test) -> bool {
        match test {
            Test::Bits(mask) => self.accumulator & mask != 0,
            Test::Is(object, field, kind) => match (KINDS[kind], *self.field(object, field)) {
                ("(ref null struct)", Item::Null) => true,
                (_, Item::Null) => false,
                ("(ref struct)" | "(ref null struct)" | "(ref $s)", item) => matches!(item, Item::Struct),
                ("(ref array)", item) => matches!(item, Item::Array(_)),
                ("(ref i31)", item) => matches!(item, Item::Small(_)),
                _ => true,
            },
        }
    }

    fn statements(&mut self, statements: &[Statement]) -> Result<(), Trap> {
        let program = self.program;
        for statement in statements {
            match statement {
                Statement::New(to, values) => {
                    let items = program.fields.iter().zip(values);
                    let items = items.map(|(&kind, &source)| self.value(kind, source)).collect();
                    self.structs[*to] = self.allocate(Object::Struct(items));
                }
                Statement::NewDefault(to) => {
                    let items = program.fields.iter().map(|&kind| Self::zero(kind)).collect();
                    self.structs[*to] = self.allocate(Object::Struct(items));
                }
                Statement::Set(object, field, source) => {
                    *self.field(*object, *field) = self.value(program.fields[*field], *source);
                }
                Statement::Get(object, field) => {
                    let item = *self.field(*object, *field);
                    self.mix(item);
                }
                Statement::NewArray(to, values) => {
                    let items = values.iter().map(|&source| self.value(Kind::Any, source)).collect();
                    self.arrays[*to] = self.allocate(Object::Array(items));
                }
                Statement::NewArrayDefault(to, length) => {
                    self.arrays[*to] = self.allocate(Object::Array(vec![Item::Null; *length as usize]));
                }
                Statement::ArraySet(array, index, source) => {
                    let item = self.value(Kind::Any, *source);
                    *self.element(*array, *index)? = item;
                }
                Statement::ArrayGet(array, index) => {
                    let item = *self.element(*array, *index)?;
                    self.mix(item);
                }
                Statement::If(or, tests, then, other) => {
                    let halves = [self.test(tests[0]), self.test(tests[1])];
                    let holds = if *or { halves[0] || halves[1] } else { halves[0] && halves[1] };
                    let (body, mark) = if holds { (then, 0) } else { (other, 2) };
                    self.accumulator =
                        self.accumulator.wrapping_add(mark + if halves[0] { 1 } else { 2 });
                    if self.test(tests[0]) {
                        self.statements(body)?;
                    }
                }
                Statement::Garbage(_) | Statement::Collect => {}
            }
        }
        Ok(())
    }

    fn run(program: &Program, accumulator: i64) -> Result<i64, Trap> {
        let mut heap = Vec::new();
        for _ in 0..STRUCTS {
            heap.push(Object::Struct(program.fields.iter().map(|&kind| Self::zero(kind)).collect()));
        }
        for _ in 0..ARRAYS {
            heap.push(Object::Array(vec![Item::Null; 5]));
        }
        let mut this = Interpreter {
            program,
            heap,
            accumulator,
            structs: [0, 1, 2],
            arrays: [3, 4],
            numbers: [3, 5, 9],
        };
        let mut function = 0;
        for fuel in (0..=12).rev() {
            let f = &program.functions[function];
            this.statements(&f.statements)?;
            if fuel > 0 {
                this.structs = f.structs.map(|i| this.structs[i]);
                this.arrays = f.arrays.map(|i| this.arrays[i]);
                this.numbers = f.numbers.map(|i| this.numbers[i]);
                function = f.next;
            }
        }
        for object in 0..STRUCTS {
            for field in 0..program.fields.len() {
                let item = *this.field(object, field);
                this.mix(item);
            }
        }
        for array in 0..ARRAYS {
            let Object::Array(items) = &this.heap[this.arrays[array]] else { unreachable!() };
            for item in items.clone() {
                this.mix(item);
            }
        }
        Ok(this.accumulator)
    }
}

fn check(config: &mut Config, seeds: std::ops::Range<u64>) -> Result<()> {
    config
        .wasm_gc(true)
        .wasm_function_references(true)
        .wasm_tail_call(true)
        .cranelift_debug_verifier(true)
        .gc_heap_initial_size(256 * 1024);
    let engine = Engine::new(config)?;
    let mut traps = 0;
    for seed in seeds.clone() {
        let program = Program::random(&mut Random(seed * 0x9e37_79b9 + 1));
        let wat = program.wat();
        let module = Module::new(&engine, &wat).unwrap_or_else(|error| panic!("{error:?}\n{wat}"));
        let mut store = Store::new(&engine, ());
        let collect = Func::wrap(&mut store, |mut caller: Caller<'_, ()>| caller.gc(None));
        let instance = Instance::new(&mut store, &module, &[collect.into()])?;
        let run = instance.get_typed_func::<i64, i64>(&mut store, "run")?;
        for accumulator in [0, 1, -7, 0x1234_5678_9abc] {
            match (run.call(&mut store, accumulator), Interpreter::run(&program, accumulator)) {
                (Ok(found), Ok(wanted)) => {
                    assert_eq!(found, wanted, "seed {seed} accumulator {accumulator}\n{wat}")
                }
                (Err(error), Err(Trap)) => {
                    assert_eq!(error.downcast_ref(), Some(&wasmtime::Trap::ArrayOutOfBounds), "seed {seed}");
                    traps += 1;
                }
                (found, wanted) => {
                    panic!("seed {seed} accumulator {accumulator}: {found:?}, wanted {:?}\n{wat}", wanted.ok())
                }
            }
        }
    }
    // Both outcomes are common enough to mean something.
    let runs = 4 * (seeds.end - seeds.start);
    assert!(traps > 0 && traps < runs / 2, "{traps} of {runs} trapped");
    Ok(())
}

#[test]
fn segment_programs() -> Result<()> {
    check(
        Config::new().collector(Collector::Generational).offscript_gc_heap_segment(true),
        0..200,
    )
}

#[test]
fn inlined_segment_programs() -> Result<()> {
    check(
        Config::new()
            .collector(Collector::Generational)
            .offscript_gc_heap_segment(true)
            .compiler_inlining(Inlining::Yes),
        200..400,
    )
}

#[test]
fn unoptimized_segment_programs() -> Result<()> {
    check(
        Config::new()
            .collector(Collector::Generational)
            .offscript_gc_heap_segment(true)
            .cranelift_opt_level(OptLevel::None),
        400..500,
    )
}

#[test]
fn programs_without_segment() -> Result<()> {
    check(Config::new().collector(Collector::Copying), 500..600)
}

/// The null fields of a large object take a vector store for each four, not a
/// store of about ten bytes for each one.
#[test]
fn null_fields_take_little_code() -> Result<()> {
    let mut config = Config::new();
    config
        .wasm_gc(true)
        .wasm_function_references(true)
        .collector(Collector::Generational)
        .offscript_gc_heap_segment(true);
    let engine = Engine::new(&config)?;
    let size = |fields: usize| -> Result<usize> {
        let module = Module::new(
            &engine,
            format!(
                r#"(module (type $s (struct {}))
                    (func (export "new") (param i32) (result (ref $s))
                        (struct.new $s {} (local.get 0) {})))"#,
                "(field (mut anyref))".repeat(fields) + "(field i32)" + &"(field (mut anyref))".repeat(fields),
                "(ref.null any)".repeat(fields),
                "(ref.null any)".repeat(fields),
            ),
        )?;
        let function = module.functions().next().unwrap();
        Ok(function.len)
    };
    // The segment needs a host that supports it.
    if cfg!(all(target_arch = "x86_64", target_os = "linux")) {
        let growth = size(68)? - size(4)?;
        assert!(growth <= 2 * 16 * 11, "{growth} bytes for 128 more null fields");
    }
    Ok(())
}
