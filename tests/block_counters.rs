//! Offscript: machine-block counters, end to end.
#![cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]

use wasmtime::*;

const WAT: &str = r#"(module
    (func $helper (param i32) (result i32)
        (if (result i32) (i32.rem_u (local.get 0) (i32.const 10))
            (then (i32.const 1)) (else (i32.const 100))))
    (func (export "run") (param i32) (result i32) (local $sum i32)
        (loop $next
            (local.set $sum (i32.add (local.get $sum) (call $helper (local.get 0))))
            (br_if $next (local.tee 0 (i32.sub (local.get 0) (i32.const 1)))))
        (local.get $sum)))"#;

fn config(emit: bool) -> Config {
    let mut config = Config::new();
    config.offscript_accept_block_counters(true);
    if emit {
        unsafe { config.cranelift_flag_enable("enable_block_counters") };
    }
    config
}

fn counts(module: &Module) -> Vec<(u32, Vec<u32>)> {
    let functions = module.offscript_block_counters().unwrap().functions();
    functions
        .filter(|function| function.key.0 == 0)
        .map(|function| (function.key.1, function.counts().collect()))
        .collect()
}

#[test]
fn counts_ordinary_calls_and_stays_out_of_the_artifact() -> Result<()> {
    let collecting = Engine::new(&config(true))?;
    let live = Engine::new(&config(false))?;
    let bytes = collecting.precompile_module(WAT.as_bytes())?;
    let module = unsafe { Module::deserialize(&live, &bytes)? };
    let twin = unsafe { Module::deserialize(&live, &bytes)? };
    assert!(
        counts(&module)
            .iter()
            .all(|(_, c)| c.iter().all(|&n| n == 0))
    );

    let mut store = Store::new(&live, ());
    let instance = Instance::new(&mut store, &module, &[])?;
    let run = instance.get_typed_func::<i32, i32>(&mut store, "run")?;
    // 900 values are not multiples of ten and 100 are.
    assert_eq!(run.call(&mut store, 1000)?, 900 + 100 * 100);

    let after = counts(&module);
    assert!(
        after.iter().flat_map(|(_, c)| c).any(|&n| n >= 999),
        "{after:?}"
    );
    // Every load has its own counters, and an artifact never contains counts.
    assert!(counts(&twin).iter().all(|(_, c)| c.iter().all(|&n| n == 0)));
    assert_eq!(module.serialize()?, bytes);

    // Ordinary modules have none.
    assert!(
        Module::new(&live, WAT)?
            .offscript_block_counters()
            .is_none()
    );
    // Loading them is opt-in.
    assert!(unsafe { Module::deserialize(&Engine::default(), &bytes) }.is_err());
    Ok(())
}

#[test]
fn maps_from_a_file_without_changing_it() -> Result<()> {
    let bytes = Engine::new(&config(true))?.precompile_module(WAT.as_bytes())?;
    let path = std::env::temp_dir().join(format!("block-counters-{}.cwasm", std::process::id()));
    std::fs::write(&path, &bytes)?;
    let live = Engine::new(&config(false))?;
    let module = unsafe { Module::deserialize_file(&live, &path)? };
    let mut store = Store::new(&live, ());
    let instance = Instance::new(&mut store, &module, &[])?;
    let run = instance.get_typed_func::<i32, i32>(&mut store, "run")?;
    run.call(&mut store, 1000)?;
    let counted = counts(&module).iter().flat_map(|(_, c)| c).any(|&n| n > 0);
    let unchanged = std::fs::read(&path)? == bytes;
    std::fs::remove_file(&path)?;
    assert!(counted && unchanged);
    Ok(())
}

#[test]
fn artifact_and_metadata_can_be_read_while_counting() -> Result<()> {
    let bytes = Engine::new(&config(true))?.precompile_module(WAT.as_bytes())?;
    let live = Engine::new(&config(false))?;
    let module = unsafe { Module::deserialize(&live, &bytes)? };
    let image = module.image_range();
    assert!(image.end.addr() - image.start.addr() >= bytes.len());

    std::thread::scope(|scope| -> Result<()> {
        let runner = scope.spawn(|| -> Result<()> {
            let mut store = Store::new(&live, ());
            let instance = Instance::new(&mut store, &module, &[])?;
            let run = instance.get_typed_func::<i32, i32>(&mut store, "run")?;
            for _ in 0..100 {
                run.call(&mut store, 1000)?;
            }
            Ok(())
        });
        for _ in 0..20 {
            assert_eq!(module.serialize()?, bytes);
            assert_eq!(module.functions().count(), 2);
            counts(&module);
        }
        runner.join().unwrap()
    })?;

    // One thread ran the code, so no increment was lost.
    let largest = counts(&module).into_iter().flat_map(|(_, c)| c).max();
    assert!(largest.unwrap() >= 100 * 999);
    assert_eq!(module.serialize()?, bytes);
    Ok(())
}

/// Runtimes from before the setting reject any setting they do not know.
#[test]
fn ordinary_artifacts_do_not_mention_the_setting() -> Result<()> {
    let mentions = |bytes: &[u8]| {
        let name = b"enable_block_counters";
        bytes.windows(name.len()).any(|window| window == name)
    };
    let plain = Engine::new(&config(false))?.precompile_module(WAT.as_bytes())?;
    let counted = Engine::new(&config(true))?.precompile_module(WAT.as_bytes())?;
    assert!(!mentions(&plain));
    assert!(mentions(&counted));
    Ok(())
}

#[test]
#[cfg(feature = "component-model")]
fn components_count_and_serialize_but_take_no_layout() -> Result<()> {
    use wasmtime::component::{Component, Linker};
    let wat = format!(
        r#"(component (core module $m {})
            (core instance $i (instantiate $m))
            (func (export "run") (param "n" s32) (result s32)
                (canon lift (core func $i "run"))))"#,
        WAT.trim_start_matches("(module").trim_end_matches(')')
    );
    let collecting = Engine::new(&config(true))?;
    let live = Engine::new(&config(false))?;
    let bytes = collecting.precompile_component(wat.as_bytes())?;
    let component = unsafe { Component::deserialize(&live, &bytes)? };
    let mut store = Store::new(&live, ());
    let instance = Linker::new(&live).instantiate(&mut store, &component)?;
    let run = instance.get_typed_func::<(i32,), (i32,)>(&mut store, "run")?;
    assert_eq!(run.call(&mut store, (1000,))?, (10_900,));
    assert_eq!(component.serialize()?, bytes);

    let measured =
        unsafe { Module::deserialize(&live, collecting.precompile_module(WAT.as_bytes())?)? };
    let mut builder = CodeBuilder::new(&live);
    builder.wasm_binary_or_text(wat.as_bytes(), None)?;
    builder.offscript_block_layout(&measured)?;
    assert!(builder.compile_component().is_err());
    assert!(builder.compile_component_serialized().is_err());
    Ok(())
}
