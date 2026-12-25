//! `wasmtime::offscript::replace_instance_module`.
//!
//! Each test compiles the same text twice, which gives two code images. Tests
//! that replace drop their last handle to the old module, so its image is
//! unmapped and a pointer left behind faults or reads other bytes.

use wasmtime::offscript::{instance_retention_statistics, replace_instance_module};
use wasmtime::*;

fn replace(store: impl AsContextMut, instance: Instance, module: &Module) -> Result<bool> {
    // SAFETY: the tests pass a module of the same text and engine, or one
    // that differs in a way the call itself has to refuse.
    unsafe { replace_instance_module(store, instance, module) }
}

fn call(store: &mut Store<()>, instance: Instance, name: &str) -> Result<i32> {
    instance
        .get_typed_func::<(), i32>(&mut *store, name)?
        .call(store, ())
}

/// A host function whose trampoline is the code of a module that stays, as
/// Offscript's runtime does for the functions its units import.
fn host_with_lasting_trampoline(store: &mut Store<()>) -> Result<Func> {
    let host = Func::wrap(&mut *store, || 7_i32);
    let module = Module::new(
        store.engine(),
        r#"(module (import "" "h" (func $h (result i32)))
            (func (export "call_h") (result i32) (call $h)))"#,
    )?;
    let instance = Instance::new(&mut *store, &module, &[host.into()])?;
    assert_eq!(call(store, instance, "call_h")?, 7);
    Ok(host)
}

const HOST_IMPORT: &str = r#"
    (module
        (import "" "h" (func $h (result i32)))
        (func (export "call_h") (result i32) (call $h))
        (export "h" (func $h)))
"#;

#[test]
#[cfg_attr(miri, ignore)]
fn keeps_state_and_function_references() -> Result<()> {
    let text = r#"
        (module
            (type $f (func (result i32)))
            (import "" "h" (func $h (type $f)))
            (import "" "t" (table 1 funcref))
            (global $n (mut i32) (i32.const 0))
            (func $next (export "next") (type $f)
                (global.set $n (i32.add (global.get $n) (i32.const 1)))
                (global.get $n))
            (func (export "indirect") (type $f)
                (call_indirect (type $f) (i32.const 0)))
            (func (export "call_h") (type $f) (call $h))
            (func (export "trap") (type $f) unreachable))
    "#;
    let engine = Engine::default();
    let mut store = Store::new(&engine, ());
    let host = host_with_lasting_trampoline(&mut store)?;
    let ty = TableType::new(RefType::FUNCREF, 1, None);
    let table = Table::new(&mut store, ty, Ref::Func(None))?;
    let mut current = Module::new(&engine, text)?;
    let instance = Instance::new(&mut store, &current, &[host.into(), table.into()])?;
    let next = instance.get_typed_func::<(), i32>(&mut store, "next")?;
    table.set(&mut store, 0, Ref::Func(Some(*next.func())))?;
    assert_eq!(next.call(&mut store, ())?, 1);
    let bytes = instance_retention_statistics(&store).native_text_bytes;

    assert!(replace(&mut store, instance, &current)?, "nothing to do");
    let mut expected = 1;
    for _ in 0..3 {
        let module = Module::new(&engine, text)?;
        assert!(replace(&mut store, instance, &module)?);
        current = module;
        // The old handle, table entry and exports reach the new code.
        expected += 1;
        assert_eq!(next.call(&mut store, ())?, expected);
        expected += 1;
        assert_eq!(call(&mut store, instance, "indirect")?, expected);
        assert_eq!(call(&mut store, instance, "call_h")?, 7);
        let trap = call(&mut store, instance, "trap").unwrap_err();
        assert_eq!(
            trap.downcast_ref::<Trap>(),
            Some(&Trap::UnreachableCodeReached)
        );
        assert!(Module::same(instance.module(&store), &current));
    }
    assert_eq!(
        instance_retention_statistics(&store).native_text_bytes,
        bytes,
        "only one copy of the code stays"
    );
    Ok(())
}

#[test]
#[cfg_attr(miri, ignore)]
fn passive_data_moves_to_the_new_image() -> Result<()> {
    let text = r#"
        (module
            (import "" "m" (memory 1))
            (data $kept "abcd")
            (data $dropped "wxyz")
            (data $empty "")
            (data $last "efgh")
            (func (export "kept")
                (memory.init $kept (i32.const 0) (i32.const 0) (i32.const 4)))
            (func (export "last")
                (memory.init $last (i32.const 0) (i32.const 0) (i32.const 4)))
            (func (export "empty")
                (memory.init $empty (i32.const 0) (i32.const 0) (i32.const 0)))
            (func (export "dropped") (param $len i32)
                (memory.init $dropped (i32.const 0) (i32.const 0) (local.get $len)))
            (func (export "drop") (data.drop $dropped)))
    "#;
    let engine = Engine::default();
    let mut store = Store::new(&engine, ());
    let memory = Memory::new(&mut store, MemoryType::new(1, None))?;
    let module = Module::new(&engine, text)?;
    let instance = Instance::new(&mut store, &module, &[memory.into()])?;
    drop(module);
    let unit = |store: &mut Store<()>, name| instance.get_typed_func::<(), ()>(store, name);
    let dropped = instance.get_typed_func::<i32, ()>(&mut store, "dropped")?;

    // First with every segment live, then with one dropped.
    for round in 0..3 {
        let module = Module::new(&engine, text)?;
        assert!(replace(&mut store, instance, &module)?);
        drop(module);
        for (name, bytes) in [("kept", b"abcd"), ("last", b"efgh")] {
            memory.data_mut(&mut store)[..4].fill(0);
            unit(&mut store, name)?.call(&mut store, ())?;
            assert_eq!(&memory.data(&store)[..4], bytes);
        }
        unit(&mut store, "empty")?.call(&mut store, ())?;
        dropped.call(&mut store, 0)?;
        if round == 0 {
            dropped.call(&mut store, 4)?;
            assert_eq!(&memory.data(&store)[..4], b"wxyz");
            unit(&mut store, "drop")?.call(&mut store, ())?;
        }
        let trap = dropped.call(&mut store, 1).unwrap_err();
        assert_eq!(trap.downcast_ref::<Trap>(), Some(&Trap::MemoryOutOfBounds));
    }
    Ok(())
}

#[test]
#[cfg_attr(miri, ignore)]
fn different_data_is_an_error() -> Result<()> {
    let text = |a: &str, b: &str| {
        format!(
            r#"(module (import "" "m" (memory 1)) (data $a "{a}") (data $b "{b}")
                (func (export "f") (result i32)
                    (memory.init $a (i32.const 0) (i32.const 0) (i32.const 2))
                    (i32.load8_u (i32.const 1))))"#
        )
    };
    let engine = Engine::default();
    let mut store = Store::new(&engine, ());
    let memory = Memory::new(&mut store, MemoryType::new(1, None))?;
    let module = Module::new(&engine, text("ab", "cd"))?;
    let instance = Instance::new(&mut store, &module, &[memory.into()])?;
    // The second one has the same bytes in all, split at another place.
    for (a, b) in [("ax", "cd"), ("abc", "d")] {
        let other = Module::new(&engine, text(a, b))?;
        assert!(replace(&mut store, instance, &other).is_err());
        assert_eq!(call(&mut store, instance, "f")?, i32::from(b'b'));
    }
    assert!(Module::same(instance.module(&store), &module));
    Ok(())
}

/// `InstancePre` gives a host import the trampoline of the module it
/// instantiates. Nothing in the import's `vmctx` tells.
#[test]
#[cfg_attr(miri, ignore)]
fn refuses_while_a_linker_import_uses_the_old_trampoline() -> Result<()> {
    let engine = Engine::default();
    let mut store = Store::new(&engine, ());
    // Without this the store's own host functions could take their
    // trampolines from the modules under test.
    let host = host_with_lasting_trampoline(&mut store)?;
    let mut linker = Linker::new(&engine);
    linker.func_wrap("", "h", || 9_i32)?;

    let old = Module::new(&engine, HOST_IMPORT)?;
    let new = Module::new(&engine, HOST_IMPORT)?;
    let linked = linker.instantiate(&mut store, &old)?;
    // The instance's own import.
    assert!(!replace(&mut store, linked, &new)?);
    assert_eq!(call(&mut store, linked, "call_h")?, 9);

    // Another instance's import: this one's use the lasting trampoline.
    let plain = Instance::new(&mut store, &old, &[host.into()])?;
    assert!(!replace(&mut store, plain, &new)?);

    // An import of a re-export copies the trampoline's address, not that of
    // anything in `linked`. The importer itself can be replaced.
    let h = linked.get_func(&mut store, "h").unwrap();
    let importer = Module::new(&engine, HOST_IMPORT)?;
    let importer = Instance::new(&mut store, &importer, &[h.into()])?;
    assert!(replace(&mut store, importer, &new)?);
    assert!(!replace(
        &mut store,
        linked,
        &Module::new(&engine, HOST_IMPORT)?
    )?);

    assert_eq!(call(&mut store, linked, "call_h")?, 9);
    assert_eq!(call(&mut store, plain, "call_h")?, 7);
    assert_eq!(call(&mut store, importer, "call_h")?, 9);
    Ok(())
}

#[test]
#[cfg_attr(miri, ignore)]
fn refuses_while_a_store_function_uses_the_old_trampoline() -> Result<()> {
    let engine = Engine::default();
    let mut store = Store::new(&engine, ());
    let host = Func::wrap(&mut store, || 7_i32);
    let old = Module::new(&engine, HOST_IMPORT)?;
    let instance = Instance::new(&mut store, &old, &[host.into()])?;
    assert!(!replace(
        &mut store,
        instance,
        &Module::new(&engine, HOST_IMPORT)?
    )?);
    assert_eq!(call(&mut store, instance, "call_h")?, 7);
    Ok(())
}

#[test]
#[cfg_attr(miri, ignore)]
fn refuses_while_another_instance_imports_the_code() -> Result<()> {
    let text = r#"(module (func (export "f") (result i32) (i32.const 3)))"#;
    let engine = Engine::default();
    let mut store = Store::new(&engine, ());
    let old = Module::new(&engine, text)?;
    let new = Module::new(&engine, text)?;
    let instance = Instance::new(&mut store, &old, &[])?;
    let f = instance.get_func(&mut store, "f").unwrap();
    let importer = Module::new(&engine, HOST_IMPORT)?;
    let importer = Instance::new(&mut store, &importer, &[f.into()])?;
    // Imports through a re-export still name the defining instance.
    let h = importer.get_func(&mut store, "h").unwrap();
    let second = Module::new(&engine, HOST_IMPORT)?;
    let second = Instance::new(&mut store, &second, &[h.into()])?;

    assert!(!replace(&mut store, instance, &new)?);
    assert_eq!(call(&mut store, instance, "f")?, 3);
    assert_eq!(call(&mut store, importer, "call_h")?, 3);
    assert_eq!(call(&mut store, second, "call_h")?, 3);
    Ok(())
}

#[test]
#[cfg_attr(miri, ignore)]
fn refuses_under_a_wasm_frame() -> Result<()> {
    type Target = Option<(Instance, Module)>;
    let caller_text = r#"(module (import "" "h" (func $h (result i32)))
        (func (export "f") (result i32) (call $h)))"#;
    let target_text = r#"(module (func (export "g") (result i32) (i32.const 5)))"#;
    let engine = Engine::default();
    let mut store = Store::<Target>::new(&engine, None);
    let host = Func::wrap(
        &mut store,
        |mut caller: Caller<'_, Target>| -> Result<i32> {
            let (instance, module) = caller.data().clone().unwrap();
            Ok(i32::from(replace(&mut caller, instance, &module)?))
        },
    );
    let caller = Module::new(&engine, caller_text)?;
    let caller = Instance::new(&mut store, &caller, &[host.into()])?;
    let target = Module::new(&engine, target_text)?;
    let target = Instance::new(&mut store, &target, &[])?;
    let new = Module::new(&engine, target_text)?;
    *store.data_mut() = Some((target, new.clone()));

    // The frame belongs to a third module, and still counts.
    let f = caller.get_typed_func::<(), i32>(&mut store, "f")?;
    assert_eq!(f.call(&mut store, ())?, 0);
    assert!(replace(&mut store, target, &new)?);
    let g = target.get_typed_func::<(), i32>(&mut store, "g")?;
    assert_eq!(g.call(&mut store, ())?, 5);
    Ok(())
}

#[test]
#[cfg_attr(miri, ignore)]
fn refuses_private_code_copies() -> Result<()> {
    let text = r#"(module (func (export "f") (result i32) (i32.const 3)))"#;
    let mut config = Config::new();
    config.guest_debug(true);
    let engine = Engine::new(&config)?;
    let mut store = Store::new(&engine, ());
    let instance = Instance::new(&mut store, &Module::new(&engine, text)?, &[])?;
    assert!(!replace(
        &mut store,
        instance,
        &Module::new(&engine, text)?
    )?);
    assert_eq!(call(&mut store, instance, "f")?, 3);
    Ok(())
}
