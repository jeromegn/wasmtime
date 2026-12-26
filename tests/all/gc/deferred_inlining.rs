use wasmtime::{Config, Engine, Inlining, Instance, Module, Result, Store, Strategy};

#[test]
#[cfg_attr(miri, ignore)]
fn validate_and_compile_deferred_gc_calls() -> Result<()> {
    let engine = Engine::new(
        Config::new()
            .strategy(Strategy::Cranelift)
            .compiler_inlining(Inlining::Yes)
            .wasm_gc(true)
            .wasm_tail_call(true),
    )?;
    // Make the bodies long enough to scan their direct calls before
    // translation, but leave the leaf small enough to inline afterwards.
    let pad = "nop ".repeat(256);
    let globals = r#"
        (import "host" "add" (func $add (param i32) (result i32)))
        (type $cell (struct (field i32)))
        (global $g (ref $cell) (struct.new $cell (i32.const 7)))
    "#;
    let module = Module::new(
        &engine,
        format!(
            r#"(module {globals}
                (func $leaf (result i32) {pad}
                    (call $add (struct.get $cell 0 (global.get $g))))
                (func $a (export "run") (param i32) (result i32) {pad}
                    (if (i32.eqz (local.get 0)) (then (return_call $leaf)))
                    (call $b (i32.sub (local.get 0) (i32.const 1))))
                (func $b (param i32) (result i32) {pad}
                    (return_call $a (local.get 0))))"#
        ),
    )?;
    let mut store = Store::new(&engine, ());
    let add = wasmtime::Func::wrap(&mut store, |n: i32| n + 2);
    let instance = Instance::new(&mut store, &module, &[add.into()])?;
    let run = instance.get_typed_func::<i32, i32>(&mut store, "run")?;
    assert_eq!(run.call(&mut store, 10)?, 9);

    // A valid call graph must not hide an invalid body, even an
    // unreachable member of a mutually recursive component.
    let invalid = format!(
        r#"(module {globals}
            (func $a (result i32) {pad} (call $b))
            (func $b (result i32) {pad} (drop (call $add (call $a)))))"#
    );
    let err = Module::new(&engine, invalid).unwrap_err();
    assert!(format!("{err:?}").contains("type mismatch"), "{err:?}");
    Ok(())
}
