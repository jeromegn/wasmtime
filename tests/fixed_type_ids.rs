//! Offscript: shared type indices that code has as constants.
#![cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]

use wasmtime::*;

/// A runtime with a few GC types. Its `make` and `kind` are for `unit`.
const RUNTIME: &str = r#"(module
    (rec
        (type $Node (sub (struct (field $next (mut (ref null $Node))) (field $value i32))))
        (type $Leaf (sub $Node (struct (field (mut (ref null $Node))) (field i32) (field i64)))))
    (type $Bytes (array (mut i8)))
    (func (export "leaf") (param $value i32) (result anyref)
        (struct.new $Leaf (ref.null $Node) (local.get $value) (i64.const 7)))
    (func (export "bytes") (param $length i32) (result anyref)
        (array.new $Bytes (i32.const 3) (local.get $length)))
    (func $kind (export "kind") (param $value anyref) (result i32)
        (if (ref.test (ref $Leaf) (local.get $value)) (then (return (i32.const 2))))
        (if (ref.test (ref $Node) (local.get $value)) (then (return (i32.const 1))))
        (if (ref.test (ref $Bytes) (local.get $value)) (then (return (i32.const 3))))
        (i32.const 0)))"#;

/// Uses two of the types in another order, and one of its own.
const UNIT: &str = r#"(module
    (type $Own (struct (field f64)))
    (type $Bytes (array (mut i8)))
    (rec
        (type $Node (sub (struct (field $next (mut (ref null $Node))) (field $value i32))))
        (type $Leaf (sub $Node (struct (field (mut (ref null $Node))) (field i32) (field i64)))))
    (import "runtime" "leaf" (func $leaf (param i32) (result anyref)))
    (import "runtime" "bytes" (func $bytes (param i32) (result anyref)))
    (import "runtime" "kind" (func $kind (param anyref) (result i32)))
    (func $own (param $value anyref) (result i32)
        (if (ref.test (ref $Own) (local.get $value)) (then (return (i32.const 4))))
        (if (ref.test (ref $Leaf) (local.get $value))
            (then (return (struct.get $Leaf 1 (ref.cast (ref $Leaf) (local.get $value))))))
        (if (ref.test (ref $Node) (local.get $value)) (then (return (i32.const 1))))
        (if (ref.test (ref $Bytes) (local.get $value))
            (then (return (array.len (ref.cast (ref $Bytes) (local.get $value))))))
        (i32.const 0))
    ;; One decimal digit for each answer.
    (func (export "run") (result i32)
        (local $sum i32)
        (local.set $sum (call $kind (struct.new $Leaf (ref.null $Node) (i32.const 0) (i64.const 0))))
        (local.set $sum (i32.add (i32.mul (local.get $sum) (i32.const 10))
            (call $kind (struct.new $Node (ref.null $Node) (i32.const 0)))))
        (local.set $sum (i32.add (i32.mul (local.get $sum) (i32.const 10))
            (call $kind (array.new $Bytes (i32.const 0) (i32.const 1)))))
        (local.set $sum (i32.add (i32.mul (local.get $sum) (i32.const 10))
            (call $kind (struct.new $Own (f64.const 0)))))
        (local.set $sum (i32.add (i32.mul (local.get $sum) (i32.const 10))
            (call $own (call $leaf (i32.const 9)))))
        (local.set $sum (i32.add (i32.mul (local.get $sum) (i32.const 10))
            (call $own (call $bytes (i32.const 5)))))
        (local.set $sum (i32.add (i32.mul (local.get $sum) (i32.const 10))
            (call $own (struct.new $Own (f64.const 0)))))
        (local.get $sum)))"#;
const ANSWER: i32 = 2130954;

fn config(reserved: u32) -> Config {
    let mut config = Config::new();
    config
        .wasm_gc(true)
        .wasm_function_references(true)
        .compiler_inlining(Inlining::Yes)
        .offscript_reserved_type_ids(reserved);
    config
}

fn engine(reserved: u32) -> Engine {
    Engine::new(&config(reserved)).unwrap()
}

fn serialize_runtime(engine: &Engine) -> Vec<u8> {
    let mut builder = CodeBuilder::new(engine);
    builder
        .wasm_binary_or_text(RUNTIME.as_bytes(), None)
        .unwrap();
    builder
        .offscript_assign_type_ids(true)
        .compile_module_serialized()
        .unwrap()
}

fn load(engine: &Engine, native: &[u8]) -> Result<Module> {
    unsafe { Module::deserialize(engine, native) }
}

fn run(runtime: &Module, unit: &Module) -> i32 {
    let mut store = Store::new(runtime.engine(), ());
    let runtime = Instance::new(&mut store, runtime, &[]).unwrap();
    let mut linker = Linker::new(unit.engine());
    linker.instance(&mut store, "runtime", runtime).unwrap();
    let unit = linker.instantiate(&mut store, unit).unwrap();
    unit.get_typed_func::<(), i32>(&mut store, "run")
        .unwrap()
        .call(&mut store, ())
        .unwrap()
}

/// Units use the runtime's constants, in the engine that compiled them and
/// in a later one, whichever module it loads first.
#[test]
#[cfg_attr(miri, ignore)]
fn units_share_the_constants_of_the_runtime() {
    let runtime_native = serialize_runtime(&engine(64));
    let first = engine(64);
    let runtime = load(&first, &runtime_native).unwrap();
    let unit = Module::new(&first, UNIT).unwrap();
    assert_eq!(run(&runtime, &unit), ANSWER);
    let unit_native = unit.serialize().unwrap();
    // The unit does not depend on which engine compiled it.
    assert_eq!(
        first.precompile_module(UNIT.as_bytes()).unwrap(),
        unit_native
    );
    assert_ne!(
        engine(64).precompile_module(UNIT.as_bytes()).unwrap(),
        unit_native
    );

    let second = engine(64);
    let unit = load(&second, &unit_native).unwrap();
    let runtime = load(&second, &runtime_native).unwrap();
    assert_eq!(run(&runtime, &unit), ANSWER);
    // The registry forgets them, and gives them out again.
    drop((unit, runtime));
    let runtime = load(&second, &runtime_native).unwrap();
    let unit = load(&second, &unit_native).unwrap();
    assert_eq!(run(&runtime, &unit), ANSWER);
}

/// A unit from an engine without the runtime takes other indices for the
/// types they share, unless it was compiled for the runtime's.
#[test]
#[cfg_attr(miri, ignore)]
fn held_indices_let_units_load_first() {
    let engine_of_build = engine(64);
    let plain = engine_of_build.precompile_module(UNIT.as_bytes()).unwrap();
    let mut builder = CodeBuilder::new(&engine_of_build);
    builder
        .wasm_binary_or_text(RUNTIME.as_bytes(), None)
        .unwrap();
    assert!(!engine_of_build.offscript_has_type_ids());
    let held = builder.offscript_hold_type_ids().unwrap();
    assert!(engine_of_build.offscript_has_type_ids());
    let runtime_native = serialize_runtime(&engine_of_build);
    let unit_native = engine_of_build.precompile_module(UNIT.as_bytes()).unwrap();
    drop(held);
    assert!(!engine_of_build.offscript_has_type_ids());
    assert_eq!(
        engine_of_build.precompile_module(UNIT.as_bytes()).unwrap(),
        plain
    );
    assert_eq!(runtime_native, serialize_runtime(&engine(64)));

    let first = engine(64);
    let unit = load(&first, &unit_native).unwrap();
    assert_eq!(run(&load(&first, &runtime_native).unwrap(), &unit), ANSWER);
    let second = engine(64);
    let _unit = load(&second, &plain).unwrap();
    assert!(load(&second, &runtime_native).is_err());
}

/// Without constants, everything works as before.
#[test]
#[cfg_attr(miri, ignore)]
fn nothing_changes_without_reserved_indices() {
    let engine = engine(0);
    let native = serialize_runtime(&engine);
    assert_eq!(
        native,
        engine.precompile_module(RUNTIME.as_bytes()).unwrap()
    );
    let runtime = load(&engine, &native).unwrap();
    assert_eq!(run(&runtime, &Module::new(&engine, UNIT).unwrap()), ANSWER);
}

/// A range that is too small gives constants to some types only.
#[test]
#[cfg_attr(miri, ignore)]
fn types_beyond_the_range_have_no_constant() {
    for reserved in 1..5 {
        let engine = engine(reserved);
        let runtime = load(&engine, &serialize_runtime(&engine)).unwrap();
        assert_eq!(run(&runtime, &Module::new(&engine, UNIT).unwrap()), ANSWER);
    }
}

/// Code whose constants are not those of its types must not run.
#[test]
#[cfg_attr(miri, ignore)]
fn an_engine_refuses_indices_it_cannot_give() {
    let native = serialize_runtime(&engine(64));
    // Another module's types have the indices.
    let taken = engine(64);
    let mut builder = CodeBuilder::new(&taken);
    builder
        .wasm_binary_or_text(
            b"(module (type (struct (field i64))) (type (struct (field f32))))",
            None,
        )
        .unwrap();
    let other = builder
        .offscript_assign_type_ids(true)
        .compile_module()
        .unwrap();
    let error = load(&taken, &native).unwrap_err();
    assert!(
        format!("{error:?}").contains("other type indices"),
        "{error:?}"
    );
    // The attempt leaves nothing behind.
    drop(other);
    let runtime = load(&taken, &native).unwrap();
    assert_eq!(run(&runtime, &Module::new(&taken, UNIT).unwrap()), ANSWER);

    // The types have other indices already.
    let named = engine(64);
    let plain = Module::new(&named, RUNTIME).unwrap();
    assert!(load(&named, &native).is_err());
    assert_eq!(run(&plain, &Module::new(&named, UNIT).unwrap()), ANSWER);

    // The engine reserves fewer, which is another configuration too.
    assert!(load(&engine(2), &native).is_err());
}

/// Modules compiled and dropped by several threads agree with the registry.
#[test]
#[cfg_attr(miri, ignore)]
fn threads_compile_while_types_come_and_go() {
    let engine = engine(16);
    std::thread::scope(|scope| {
        for thread in 0..4 {
            let engine = &engine;
            scope.spawn(move || {
                for round in 0..12 {
                    let mut builder = CodeBuilder::new(engine);
                    builder
                        .wasm_binary_or_text(RUNTIME.as_bytes(), None)
                        .unwrap();
                    builder.offscript_assign_type_ids((thread + round) % 2 == 0);
                    let runtime = builder.compile_module().unwrap();
                    let unit = Module::new(engine, UNIT).unwrap();
                    assert_eq!(run(&runtime, &unit), ANSWER);
                }
            });
        }
    });
}

/// A trainer measures in an engine of its own, and its recording is for the
/// indices of the standard engine.
#[test]
#[cfg_attr(miri, ignore)]
fn a_recording_has_the_indices_of_the_standard_engine() {
    let wasm = wat::parse_str(UNIT).unwrap();
    let standard = Engine::new(config(64).offscript_accept_block_counters(true)).unwrap();
    let runtime = load(&standard, &serialize_runtime(&standard)).unwrap();
    let trainer = OffscriptTrainer::new(&standard).unwrap();
    let laid_out = |measured: &Module| {
        let mut builder = CodeBuilder::new(&standard);
        builder.wasm_binary(&wasm, None).unwrap();
        builder.offscript_block_layout(measured).unwrap();
        builder.compile_module_serialized().unwrap()
    };

    // Measured with the standard engine's runtime.
    let (counting, recording) = trainer.precompile(&wasm, 16 << 20).unwrap();
    let recording = recording.unwrap();
    let measured = load(&standard, &counting).unwrap();
    assert_eq!(run(&runtime, &measured), ANSWER);
    let replayed = recording
        .compile_layout_serialized(&wasm, &measured, None)
        .unwrap();
    assert!(recording.replay_counts().0 > 0);
    assert!(replayed == laid_out(&measured));
    assert_eq!(run(&runtime, &load(&standard, &replayed).unwrap()), ANSWER);

    // Measured in the trainer's engine.
    let (private, _) = trainer.compile(&wasm, 0).unwrap();
    let trained_runtime = Module::new(trainer.engine(), RUNTIME).unwrap();
    assert_eq!(run(&trained_runtime, &private), ANSWER);

    // The recorded code is of no use once the types have other indices.
    drop((runtime, measured));
    let plain = Module::new(&standard, RUNTIME).unwrap();
    assert!(load(&standard, &counting).is_err());
    let (counting, _) = trainer.precompile(&wasm, 0).unwrap();
    let measured = load(&standard, &counting).unwrap();
    assert_eq!(run(&plain, &measured), ANSWER);
    let before = recording.replay_counts().0;
    let compiled = recording
        .compile_layout_serialized(&wasm, &measured, None)
        .unwrap();
    assert_eq!(recording.replay_counts().0, before);
    assert!(compiled == laid_out(&measured));
    assert_eq!(run(&plain, &load(&standard, &compiled).unwrap()), ANSWER);
}
