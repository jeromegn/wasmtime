//! Which mapped artifacts keep a descriptor of their file.
//!
//! The file of an artifact is only needed after loading to map it again: as
//! the image of a linear memory, or as a store's private copy of the code.

use std::path::PathBuf;
use wasmtime::*;

struct Artifact {
    path: PathBuf,
    _dir: tempfile::TempDir,
}

impl Artifact {
    fn new(bytes: &[u8]) -> Result<Artifact> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().canonicalize()?.join("test.cwasm");
        std::fs::write(&path, bytes)?;
        Ok(Artifact { path, _dir: dir })
    }

    fn module(engine: &Engine, wat: &str) -> Result<Artifact> {
        Artifact::new(&engine.precompile_module(&wat::parse_str(wat).unwrap())?)
    }

    fn load(&self, engine: &Engine) -> Result<Module> {
        // SAFETY: the engine wrote these bytes in our private directory.
        unsafe { Module::deserialize_file(engine, &self.path) }
    }

    /// Descriptors of this file in the process. Other threads may open and
    /// close theirs meanwhile.
    fn descriptors(&self) -> usize {
        std::fs::read_dir("/proc/self/fd")
            .unwrap()
            .filter_map(|entry| std::fs::read_link(entry.ok()?.path()).ok())
            .filter(|target| *target == self.path)
            .count()
    }

    /// Address range and file offset of each mapping of this file.
    fn mappings(&self) -> Vec<(usize, usize, usize)> {
        let hex = |text: &str| usize::from_str_radix(text, 16).unwrap();
        std::fs::read_to_string("/proc/self/maps")
            .unwrap()
            .lines()
            .filter(|line| line.ends_with(self.path.to_str().unwrap()))
            .map(|line| {
                let (start, rest) = line.split_once('-').unwrap();
                let mut fields = rest.split_whitespace();
                let end = fields.next().unwrap();
                (hex(start), hex(end), hex(fields.nth(1).unwrap()))
            })
            .collect()
    }

    fn maps(&self, address: usize) -> bool {
        self.mappings()
            .iter()
            .any(|(start, end, _)| (*start..*end).contains(&address))
    }
}

fn run(store: &mut Store<()>, module: &Module, imports: &[Extern]) -> Result<(Instance, i32)> {
    let instance = Instance::new(&mut *store, module, imports)?;
    let result = instance
        .get_typed_func::<(), i32>(&mut *store, "run")?
        .call(&mut *store, ())?;
    Ok((instance, result))
}

const WITH_IMAGE: &str = r#"(module
    (memory (export "memory") 1)
    (data (i32.const 100) "\2a\00\00\00")
    (func (export "run") (result i32)
        (i32.load (i32.const 100))
        (i32.store (i32.const 100) (i32.const 7))))"#;

#[test]
#[cfg_attr(miri, ignore)]
fn closed_without_memory_images() -> Result<()> {
    let engine = Engine::default();
    for wat in [
        r#"(module (func (export "run") (result i32) (i32.const 42)))"#,
        r#"(module (memory 1)
            (func (export "run") (result i32) (i32.add (i32.load (i32.const 0)) (i32.const 42))))"#,
        // Passive data is read from the mapping, also after the file is gone.
        r#"(module (import "" "m" (memory 1))
            (data $d "\2a\00\00\00")
            (func (export "run") (result i32)
                (memory.init $d (i32.const 8) (i32.const 0) (i32.const 4))
                (i32.load (i32.const 8))))"#,
        // So is active data of an imported memory.
        r#"(module (import "" "m" (memory 1))
            (data (i32.const 8) "\2a\00\00\00")
            (func (export "run") (result i32) (i32.load (i32.const 8))))"#,
    ] {
        let artifact = Artifact::module(&engine, wat)?;
        let module = artifact.load(&engine)?;
        assert_eq!(artifact.descriptors(), 0, "{wat}");
        assert!(artifact.maps(module.image_range().start.addr()), "{wat}");
        std::fs::remove_file(&artifact.path)?;
        module.initialize_copy_on_write_image()?;
        for _ in 0..2 {
            let mut store = Store::new(&engine, ());
            let mut imports = Vec::new();
            if module.imports().len() > 0 {
                imports.push(Memory::new(&mut store, MemoryType::new(1, None))?.into());
            }
            assert_eq!(run(&mut store, &module, &imports)?.1, 42, "{wat}");
        }
    }
    Ok(())
}

#[test]
#[cfg_attr(miri, ignore)]
fn kept_for_memory_images() -> Result<()> {
    let engine = Engine::default();
    let artifact = Artifact::module(&engine, WITH_IMAGE)?;
    let module = artifact.load(&engine)?;
    assert_eq!(artifact.descriptors(), 1);
    // Every instance maps the file, not a copy of it, and has its own writes.
    for _ in 0..2 {
        let mut store = Store::new(&engine, ());
        let (instance, result) = run(&mut store, &module, &[])?;
        assert_eq!(result, 42);
        let memory = instance.get_memory(&mut store, "memory").unwrap();
        assert!(artifact.maps(memory.data_ptr(&store).addr()));
        assert_eq!(artifact.descriptors(), 1);
    }
    drop(module);
    assert_eq!(artifact.descriptors(), 0);
    Ok(())
}

#[test]
#[cfg_attr(miri, ignore)]
fn closed_if_images_never_use_files() -> Result<()> {
    let mut no_images = Config::new();
    no_images.memory_init_cow(false);
    let mut memfd = Config::new();
    memfd.force_memory_init_memfd(true);
    for config in [no_images, memfd] {
        let engine = Engine::new(&config)?;
        let artifact = Artifact::module(&engine, WITH_IMAGE)?;
        let module = artifact.load(&engine)?;
        assert_eq!(artifact.descriptors(), 0);
        for _ in 0..2 {
            let mut store = Store::new(&engine, ());
            assert_eq!(run(&mut store, &module, &[])?.1, 42);
        }
    }
    Ok(())
}

#[test]
#[cfg_attr(miri, ignore)]
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn block_counters_restart_on_each_load() -> Result<()> {
    let mut config = Config::new();
    config.offscript_accept_block_counters(true);
    let live = Engine::new(&config)?;
    unsafe { config.cranelift_flag_enable("enable_block_counters") };
    let wat = r#"(module (func (export "run") (result i32) (local $n i32)
        (loop $next
            (br_if $next (i32.lt_u
                (local.tee $n (i32.add (local.get $n) (i32.const 1)))
                (i32.const 42))))
        (local.get $n)))"#;
    let bytes = Engine::new(&config)?.precompile_module(&wat::parse_str(wat).unwrap())?;
    let artifact = Artifact::new(&bytes)?;
    let counted = |module: &Module| {
        let counters = module.offscript_block_counters().unwrap();
        counters
            .functions()
            .any(|function| function.counts().any(|count| count > 0))
    };

    let first = artifact.load(&live)?;
    let mut store = Store::new(&live, ());
    assert_eq!(run(&mut store, &first, &[])?.1, 42);
    let second = artifact.load(&live)?;
    assert_eq!(artifact.descriptors(), 0);
    assert!(counted(&first) && !counted(&second));
    assert_eq!(first.serialize()?, bytes);
    assert_eq!(std::fs::read(&artifact.path)?, bytes);
    Ok(())
}

// The tests below need the `component-model` and `debug` features.

#[test]
#[cfg_attr(miri, ignore)]
fn component_closes_only_without_images() -> Result<()> {
    use wasmtime::component::{Component, Linker};

    let mut config = Config::new();
    config.wasm_component_model(true);
    let engine = Engine::new(&config)?;
    for (data, descriptors, expected) in [
        ("", 0, 0),
        (r#"(data (i32.const 100) "\2a\00\00\00")"#, 1, 42),
    ] {
        // One module without an image must not close the file for the other.
        let wat = format!(
            r#"(component
                (core module $plain (func (export "f")))
                (core module $m
                    (memory 1)
                    {data}
                    (func (export "run") (result i32) (i32.load (i32.const 100))))
                (core instance (instantiate $plain))
                (core instance $i (instantiate $m))
                (func (export "run") (result u32) (canon lift (core func $i "run"))))"#
        );
        let bytes = engine.precompile_component(&wat::parse_str(&wat).unwrap())?;
        let artifact = Artifact::new(&bytes)?;
        // SAFETY: this artifact contains our unmodified precompiled component.
        let component = unsafe { Component::deserialize_file(&engine, &artifact.path)? };
        assert_eq!(artifact.descriptors(), descriptors);
        let mut store = Store::new(&engine, ());
        let instance = Linker::new(&engine).instantiate(&mut store, &component)?;
        let run = instance.get_typed_func::<(), (u32,)>(&mut store, "run")?;
        assert_eq!(run.call(&mut store, ())?, (expected,));
    }
    Ok(())
}

#[test]
#[cfg_attr(miri, ignore)]
#[cfg(feature = "debug")]
fn kept_for_private_code_copies() -> Result<()> {
    let mut config = Config::new();
    config.guest_debug(true);
    let engine = Engine::new(&config)?;
    let wat = r#"(module (func (export "run") (result i32) (i32.const 42)))"#;
    let artifact = Artifact::module(&engine, wat)?;
    let module = artifact.load(&engine)?;
    assert_eq!(artifact.descriptors(), 1);
    // Each mapping of the whole file has one part at offset 0.
    let whole = || artifact.mappings().iter().filter(|m| m.2 == 0).count();
    assert_eq!(whole(), 1);
    let mut store = Store::new(&engine, ());
    assert_eq!(run(&mut store, &module, &[])?.1, 42);
    assert_eq!(whole(), 2);
    Ok(())
}
