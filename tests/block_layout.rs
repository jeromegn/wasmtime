//! Offscript: laying out a module from the counts of an earlier compilation.
#![cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]

use wasmtime::*;

/// Each function increments one of two memory cells per iteration. Returns
/// both, and traps for a negative argument.
fn wat() -> String {
    let mut wat = String::from("(module (memory 1)\n");
    for index in 0..40 {
        wat.push_str(&format!(
            r#"(func (export "f{index}") (param $n i32) (param $mask i32) (result i32 i32)
                (if (i32.lt_s (local.get $n) (i32.const 0)) (then unreachable))
                (loop $next
                    (if (i32.and (local.get $n) (local.get $mask))
                        (then (i32.store (i32.const {a})
                            (i32.add (i32.load (i32.const {a})) (i32.const 1))))
                        (else (i32.store (i32.const {b})
                            (i32.add (i32.load (i32.const {b})) (i32.const 3)))))
                    (br_if $next (local.tee $n (i32.sub (local.get $n) (i32.const 1)))))
                (i32.load (i32.const {a})) (i32.load (i32.const {b})))
            "#,
            a = index * 8,
            b = index * 8 + 4,
        ));
    }
    wat.push(')');
    wat
}

fn config() -> Config {
    let mut config = Config::new();
    config.offscript_accept_block_counters(true);
    config
}

/// Run every function 1000 times around its loop and check the results.
fn run(module: &Module, mask: i32) -> Result<()> {
    let mut store = Store::new(module.engine(), ());
    let instance = Instance::new(&mut store, module, &[])?;
    let set = (1..=1000).filter(|n| n & mask != 0).count() as i32;
    for index in 0..40 {
        let f =
            instance.get_typed_func::<(i32, i32), (i32, i32)>(&mut store, &format!("f{index}"))?;
        assert_eq!(f.call(&mut store, (1000, mask))?, (set, 3 * (1000 - set)));
        let trap = f.call(&mut store, (-1, mask)).unwrap_err();
        assert_eq!(trap.downcast::<Trap>()?, Trap::UnreachableCodeReached);
    }
    Ok(())
}

fn measure(engine: &Engine, wat: &str, mask: Option<i32>) -> Result<Module> {
    let mut collecting = config();
    unsafe { collecting.cranelift_flag_enable("enable_block_counters") };
    let bytes = Engine::new(&collecting)?.precompile_module(wat.as_bytes())?;
    let module = unsafe { Module::deserialize(engine, bytes)? };
    if let Some(mask) = mask {
        run(&module, mask)?;
    }
    Ok(module)
}

#[test]
fn private_training_keeps_counters_out_of_the_distribution() -> Result<()> {
    let engine = Engine::new(Config::new().compiler_inlining(Inlining::Yes))?;
    assert!(!engine.offscript_supports_block_counters());
    let trainer = OffscriptTrainer::for_precompilation(&engine)?;
    let wasm = wat::parse_str(wat())?;
    let (measured, recording) = trainer.compile(&wasm, 4 << 20)?;
    run(&measured, 0)?;
    let expected = CodeBuilder::new(&engine)
        .wasm_binary(&wasm, None)?
        .offscript_block_layout(&measured)?
        .compile_module_serialized()?;
    let recording = recording.expect("small runtime should fit");
    let bytes = recording.precompile_layout(measured)?;
    assert!(bytes == expected);
    // SAFETY: just built from this engine, with no external inputs.
    let module = unsafe { Module::deserialize(&engine, &bytes)? };
    assert!(module.offscript_block_counters().is_none());
    run(&module, 1)?;
    Ok(())
}

#[test]
fn counts_choose_the_order_and_nothing_else() -> Result<()> {
    let wat = wat();
    let engine = Engine::new(&config())?;
    let plain = Module::new(&engine, &wat)?;
    // A mask of zero always takes one side, and of all ones the other.
    let mut laid_out = Vec::new();
    for mask in [0, -1] {
        let measured = measure(&engine, &wat, Some(mask))?;
        let module = Module::new_with_block_layout(&engine, &wat, &measured)?;
        assert!(module.offscript_block_counters().is_none());
        for mask in [0, 1, 512, -1] {
            run(&module, mask)?;
        }
        // An ordinary artifact: no opt-in is needed to load it.
        let copy = unsafe { Module::deserialize(&Engine::default(), module.serialize()?)? };
        assert_eq!(copy.text(), module.text());
        run(&copy, 1)?;
        laid_out.push(module);
    }
    // The same Wasm, so only the counts can explain a difference.
    assert_ne!(laid_out[0].text(), laid_out[1].text());
    // The engine keeps nothing from those compilations.
    assert_eq!(Module::new(&engine, &wat)?.text(), plain.text());
    Ok(())
}

#[test]
fn threads_do_not_change_the_result() -> Result<()> {
    let wat = wat();
    let engine = Engine::new(&config())?;
    let measured = [
        measure(&engine, &wat, Some(0))?,
        measure(&engine, &wat, Some(-1))?,
    ];
    let mut serial = config();
    serial.parallel_compilation(false);
    let serial = Engine::new(&serial)?;
    let expected = [
        Module::new_with_block_layout(&serial, &wat, &measured[0])?,
        Module::new_with_block_layout(&serial, &wat, &measured[1])?,
    ];
    // Different profiles for the same functions at once, on one engine.
    std::thread::scope(|scope| {
        for index in [0, 1, 0, 1] {
            let (engine, wat, measured, expected) = (&engine, &wat, &measured, &expected);
            scope.spawn(move || {
                let module = Module::new_with_block_layout(engine, wat, &measured[index]).unwrap();
                assert_eq!(module.text(), expected[index].text());
            });
        }
    });
    Ok(())
}

#[test]
fn unusable_counts_leave_the_ordinary_order() -> Result<()> {
    let wat = wat();
    let engine = Engine::new(&config())?;
    let plain = Module::new(&engine, &wat)?;
    // Nothing ran.
    let idle = measure(&engine, &wat, None)?;
    let module = Module::new_with_block_layout(&engine, &wat, &idle)?;
    assert_eq!(module.text(), plain.text());
    // Counts of another module whose functions have the same indices.
    let other = r#"(module (func (export "f") (param i32) (result i32)
        (block (block (block (br_table 0 1 2 (local.get 0))) (return (i32.const 5)))
            (return (i32.const 6)))
        (i32.const 7)))"#;
    let other = {
        let module = measure(&engine, other, None)?;
        let mut store = Store::new(&engine, ());
        let instance = Instance::new(&mut store, &module, &[])?;
        let f = instance.get_typed_func::<i32, i32>(&mut store, "f")?;
        assert_eq!(f.call(&mut store, 1)?, 6);
        module
    };
    let module = Module::new_with_block_layout(&engine, &wat, &other)?;
    assert_eq!(module.text(), plain.text());
    // A module without counters is a mistake by the caller.
    assert!(Module::new_with_block_layout(&engine, &wat, &plain).is_err());
    Ok(())
}

fn bounded(
    engine: &Engine,
    wat: &str,
    limits: (usize, usize),
    measured: Option<&Module>,
) -> Result<Module> {
    let mut builder = CodeBuilder::new(engine);
    builder.wasm_binary_or_text(wat.as_bytes(), None)?;
    builder.offscript_code_limit(limits.0, limits.1);
    if let Some(measured) = measured {
        builder.offscript_block_layout(measured)?;
    }
    builder.compile_module()
}

/// The two reasons to skip the module cache, together.
#[test]
fn bounded_compilation_takes_a_layout_and_keeps_its_limits() -> Result<()> {
    const ROOMY: (usize, usize) = (1 << 20, 4 << 20);
    let wat = wat();
    let engine = Engine::new(&config())?;
    let mut collecting = config();
    unsafe { collecting.cranelift_flag_enable("enable_block_counters") };
    let collecting = Engine::new(&collecting)?;

    let mut laid_out = Vec::new();
    for mask in [0, -1] {
        let measured = bounded(&collecting, &wat, ROOMY, None)?;
        run(&measured, mask)?;
        let module = bounded(&engine, &wat, ROOMY, Some(&measured))?;
        assert!(module.offscript_block_counters().is_none());
        run(&module, mask)?;
        assert!(bounded(&engine, &wat, (1, 4 << 20), Some(&measured)).is_err());
        assert!(bounded(&engine, &wat, (1 << 20, 1), Some(&measured)).is_err());
        laid_out.push(module);
    }
    assert_ne!(laid_out[0].text(), laid_out[1].text());
    Ok(())
}

#[test]
fn counter_pages_do_not_use_up_the_text_limit() -> Result<()> {
    let mut collecting = config();
    unsafe { collecting.cranelift_flag_enable("enable_block_counters") };
    let collecting = Engine::new(&collecting)?;
    let wat = wat();
    let code = bounded(&collecting, &wat, (1 << 20, 4 << 20), None)?
        .text()
        .len();
    bounded(&collecting, &wat, (1 << 20, code), None)?;
    Ok(())
}

#[test]
fn seeded_counts_equal_measured_ones() -> Result<()> {
    let wat = wat();
    let engine = Engine::new(&config())?;
    let plain = Module::new(&engine, &wat)?;
    let measured = measure(&engine, &wat, Some(-1))?;
    let expected = Module::new_with_block_layout(&engine, &wat, &measured)?;
    let feedback = |salt: u64| -> Vec<(u32, u64, Vec<u32>)> {
        measured
            .offscript_block_counters()
            .unwrap()
            .functions()
            .filter(|function| function.key.0 == measured.offscript_wasm_namespace())
            .map(|function| {
                let counts = function.counts().collect();
                (function.key.1, function.fingerprint ^ salt, counts)
            })
            .collect()
    };
    let compile = |feedback| -> Result<Module> {
        let mut builder = CodeBuilder::new(&engine);
        builder.wasm_binary_or_text(wat.as_bytes(), None)?;
        builder.offscript_seed_layout(feedback)?;
        // The path that precompiles a shared runtime.
        let bytes = builder.compile_module_serialized()?;
        unsafe { Module::deserialize(&engine, bytes) }
    };
    assert_eq!(compile(feedback(0))?.text(), expected.text());
    assert_eq!(compile(feedback(1))?.text(), plain.text());
    let mut short = feedback(0);
    for (_, _, counts) in &mut short {
        counts.pop();
    }
    assert_eq!(compile(short)?.text(), plain.text());
    let mut twice = feedback(0);
    twice.push(twice[0].clone());
    assert!(compile(twice).is_err());
    assert!(compile(vec![(u32::MAX, 0, vec![])]).is_err());
    Ok(())
}

/// Call imports of both signatures, and one that fails.
fn call_imports(module: &Module) -> Result<()> {
    type Ref = Option<Rooted<ExternRef>>;
    let mut store = Store::new(module.engine(), ());
    let mut linker = Linker::new(module.engine());
    linker.func_wrap("", "add", |a: i32, b: i64| -> Result<i32> {
        if b == 0 {
            return Err(Error::msg("host error"));
        }
        Ok(a + b as i32)
    })?;
    linker.func_wrap("", "same", |value: Ref, _: f64| value)?;
    let instance = linker.instantiate(&mut store, module)?;
    let run = instance.get_typed_func::<(i32, i64, Ref), (i32, Ref)>(&mut store, "run")?;
    let value = ExternRef::new(&mut store, 7_u32)?;
    let (sum, same) = run.call(&mut store, (2, 3, Some(value)))?;
    assert_eq!(sum, 5);
    assert!(Rooted::ref_eq(&store, &same.unwrap(), &value)?);
    let error = run.call(&mut store, (2, 0, None)).unwrap_err();
    assert!(format!("{error:?}").contains("host error"));
    Ok(())
}

/// The counting module, and the one laid out by its counts.
fn train(engine: &Engine, trainer: &OffscriptTrainer, wat: &str) -> Result<[Vec<u8>; 2]> {
    let wasm = wat::parse_str(wat)?;
    let (counting, recording) = trainer.precompile(&wasm, 16 << 20)?;
    let measured = unsafe { Module::deserialize(engine, &counting)? };
    call_imports(&measured)?;
    let module = match recording {
        Some(recording) => recording.compile_layout(&wasm, &measured, None)?,
        None => Module::new_with_block_layout(engine, &wasm, &measured)?,
    };
    call_imports(&module)?;
    Ok([counting, module.serialize()?])
}

#[test]
fn trampolines_of_earlier_modules_do_not_change_a_module() -> Result<()> {
    const ADD: &str = "(type $add (func (param i32 i64) (result i32)))";
    const SAME: &str = "(type $same (func (param externref f64) (result externref)))";
    // The same signatures under other type indices, among others.
    let modules = [
        [ADD, SAME, ""],
        ["(type (func (param f32) (result f32 i64)))", SAME, ADD],
        [
            SAME,
            ADD,
            "(type (func (param funcref f64) (result externref)))",
        ],
    ]
    .map(|types| {
        format!(
            r#"(module {}
                (import "" "add" (func $add (type $add)))
                (import "" "same" (func $same (type $same)))
                (memory 1)
                (func (export "run") (param i32 i64 externref) (result i32 externref)
                    (memory.fill (i32.const 0) (local.get 0) (local.get 0))
                    (call $add (local.get 0) (local.get 1))
                    (call $same (local.get 2) (f64.const 1.5))))"#,
            types.concat()
        )
    });
    let engine = Engine::new(&config())?;
    let trainer = OffscriptTrainer::new(&engine)?;
    for _ in 0..2 {
        for wat in &modules {
            let fresh = Engine::new(&config())?;
            let expected = train(&fresh, &OffscriptTrainer::new(&fresh)?, wat)?;
            // Entire artifacts: code, unwind information, traps and symbols.
            assert!(train(&engine, &trainer, wat)? == expected);
        }
    }
    Ok(())
}

/// After inlining a private helper, the export, the start function, table
/// entries and indirect targets are still roots even without direct callers.
#[test]
fn inlined_helpers_preserve_escaping_and_recursive_functions() -> Result<()> {
    let mut cfg = config();
    cfg.offscript_host_entries_for_exports_only(true)
        .compiler_inlining(Inlining::Yes)
        .wasm_gc(true)
        .wasm_exceptions(true);
    let engine = Engine::new(&cfg)?;
    let wasm = wat::parse_str(
        r#"(module
            (type $fn (func (result i32)))
            (import "" "table" (table 1 funcref))
            (global $start (mut i32) (i32.const 0))
            (type $cell (struct (field i32)))
            (global $root (mut anyref) (struct.new_default $cell))
            (func $init (global.set $start (i32.const 10)))
            (start $init)
            (func $small (result i32) (i32.const 3))
            (func $table (type $fn) (i32.const 5))
            (elem (i32.const 0) $table)
            (func $ref (type $fn) (i32.const 7))
            (elem declare func $ref)
            (func $recur (param i32) (result i32)
                (if (result i32) (local.get 0)
                    (then (call $recur (i32.sub (local.get 0) (i32.const 1))))
                    (else (i32.const 9))))
            (func $tail (param i32) (result i32) (return_call $recur (local.get 0)))
            (func (export "run") (result i32)
                (global.set $root (ref.i31 (call $small)))
                (i32.add (global.get $start)
                    (i32.add (i31.get_s (ref.cast (ref i31) (global.get $root)))
                        (i32.add (call_indirect (type $fn) (i32.const 0))
                            (i32.add (call_ref $fn (ref.func $ref))
                                     (try_table (result i32) (call $tail (i32.const 2)))))))))"#,
    )?;
    let trainer = OffscriptTrainer::new(&engine)?;
    let (compiled, recording) = trainer.precompile(&wasm, 1 << 20)?;
    let counted = unsafe { Module::deserialize(&engine, &compiled)? };
    let run = |module: &Module| -> Result<()> {
        let mut store = Store::new(&engine, ());
        let table = Table::new(&mut store, TableType::new(RefType::FUNCREF, 1, None), Ref::Func(None))?;
        let instance = Instance::new(&mut store, module, &[table.into()])?;
        assert_eq!(instance.get_typed_func::<(), i32>(&mut store, "run")?.call(&mut store, ())?, 34);
        Ok(())
    };
    run(&counted)?;
    #[cfg(target_arch = "x86_64")]
    {
        assert!(recording.is_some());
        // The private, fully inlined helper is replaced by an unreachable
        // body. The index and its name are still present in the code map.
        let small = counted.functions().find(|f| f.name.as_deref() == Some("small")).unwrap();
        assert!(counted.text()[small.offset..small.offset + small.len].ends_with(&[0x0f, 0x0b]));
    }
    let normal = Module::new_with_block_layout(&engine, &wasm, &counted)?;
    run(&normal)?;
    if let Some(recording) = recording {
        let replay = recording.compile_layout(&wasm, &counted, None)?;
        run(&replay)?;
        assert!(normal.serialize()? == replay.serialize()?);
    }
    Ok(())
}

#[test]
fn ordinary_and_quick_modules_reuse_trampolines_exactly() -> Result<()> {
    // `externref`, `anyref` and `i32` are lowered alike, so these share
    // trampolines although their Wasm types and type indices differ.
    let modules = ["i32", "externref", "anyref", "funcref", "i32"].map(|ty| {
        format!(
            r#"(module
                (type (func (param f32) (result f32 i64)))
                (type $f (func (param {ty} i64) (result {ty})))
                (import "" "f" (func $f (type $f)))
                (memory 1)
                (func (export "run") (param {ty} i64) (result {ty})
                    (memory.fill (i32.const 0) (i32.const 1) (i32.const 2))
                    (call $f (local.get 0) (local.get 1))))"#
        )
    });
    let mut config = config();
    config
        .wasm_function_references(true)
        .wasm_gc(true)
        .compiler_inlining(Inlining::Yes)
        .offscript_host_entries_for_exports_only(true)
        .offscript_quick_compiler(Some((OptLevel::None, RegallocAlgorithm::Backtracking)));
    let compile = |engine: &Engine, wat: &str, quick: bool| -> Result<Vec<u8>> {
        let wasm = wat::parse_str(wat)?;
        let mut builder = CodeBuilder::new(engine);
        builder.wasm_binary(&wasm, None)?.offscript_quick(quick);
        builder.compile_module()?.serialize()
    };
    let shared = Engine::new(&config)?;
    for _ in 0..2 {
        for wat in &modules {
            // The two compilers of one engine must not share their caches.
            for quick in [false, true] {
                let fresh = compile(&Engine::new(&config)?, wat, quick)?;
                assert!(compile(&shared, wat, quick)? == fresh);
            }
        }
    }
    Ok(())
}

/// With a long chain of conditional exits, Arm needs veneers even when
/// counters are removed. Changing the order also changes island locations.
#[test]
fn replay_recomputes_long_branches() -> Result<()> {
    let engine = Engine::new(config().compiler_inlining(Inlining::Yes))?;
    let trainer = OffscriptTrainer::new(&engine)?;
    let mut source = String::from(
        "(module (memory 1) (func (export \"f\") (param $n i32) (result i32) (local $s i32)
            (block $out",
    );
    for arm in 0..3000 {
        source.push_str(&format!(
            "(br_if $out (i32.and (local.get $n) (i32.const {})))
             (if (i32.load (i32.const {}))
                (then (local.set $s (i32.div_u (local.get $s) (local.get $n))))
                (else (i32.store (i32.const {}) (local.get $s))))",
            1_u32 << (arm % 31),
            arm * 4,
            arm * 8,
        ));
    }
    source.push_str(") (local.get $s)))");
    let wasm = wat::parse_str(source)?;
    let (bytes, recording) = trainer.precompile(&wasm, 8 << 20)?;
    let recording = recording.expect("long branches are recordable");
    // SAFETY: compiled directly above by this engine's trainer.
    let measured = unsafe { Module::deserialize(&engine, bytes)? };
    let mut seed = 92838232880u64;
    let profile = measured
        .offscript_block_counters()
        .unwrap()
        .functions()
        .filter(|f| f.key.0 == measured.offscript_wasm_namespace())
        .map(|f| {
            let counts = f
                .counts()
                .map(|_| {
                    seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    [0, 0, 1, 16, 31, 100, 9999, 1 << 30][(seed >> 61) as usize]
                })
                .collect();
            (f.key.1, f.fingerprint, counts)
        })
        .collect::<Vec<_>>();

    let plain = recording.compile_layout(&wasm, &measured, Some(Vec::new()))?;
    if cfg!(target_arch = "aarch64") {
        assert!(far_test_branch(measured.text()));
        assert!(far_test_branch(plain.text()));
    }
    let replayed = recording.compile_layout(&wasm, &measured, Some(profile.clone()))?;
    let fresh = CodeBuilder::new(&engine)
        .wasm_binary(&wasm, None)?
        .offscript_seed_layout(profile)?
        .compile_module()?;
    assert!(plain.text() != replayed.text());
    assert!(replayed.serialize()? == fresh.serialize()?);
    let (hits, misses) = recording.replay_counts();
    assert!(hits >= 2 && misses == 0);
    Ok(())
}

// Find a TBZ/TBNZ targeting a B whose destination exceeds the original
// 14-bit signed word displacement. The padded text size alone proves little.
fn far_test_branch(text: &[u8]) -> bool {
    let word = |pos: usize| {
        text.get(pos..pos + 4)
            .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
    };
    (0..text.len()).step_by(4).any(|at| {
        let Some(first) = word(at) else { return false };
        if first & 0x7e000000 != 0x36000000 {
            return false;
        }
        let to = at as i64 + (((first << 13) as i32 >> 16) as i64);
        if to < 0 {
            return false;
        }
        let Some(second) = word(to as usize) else {
            return false;
        };
        second & 0xfc000000 == 0x14000000
            && (to + (((second << 6) as i32 >> 4) as i64) - at as i64).abs() >= 32768
    })
}

/// Constants in the module initializer must box exactly like runtime inputs,
/// including the sign of zero and the endpoints of the immediate range.
#[test]
fn recorded_number_initializers_match_dynamic_boxing() -> Result<()> {
    let mut cfg = config();
    cfg.compiler_inlining(Inlining::Yes)
        .wasm_gc(true)
        .collector(Collector::Generational);
    let engine = Engine::new(&cfg)?;
    let trainer = OffscriptTrainer::new(&engine)?;
    let cases = [
        ("-536870913", false),
        ("-536870912", true),
        ("-1", true),
        ("-0", false),
        ("0", true),
        ("0.5", false),
        ("536870911", true),
        ("536870912", false),
        ("inf", false),
        ("nan:0x8000000000001", false),
    ];
    let mut src = String::from("(module (type $n (struct (field f64)))");
    for (i, (literal, _)) in cases.iter().enumerate() {
        src.push_str(&format!(
            r#"(func (export "f{i}") (param f64) (result i64 i32)
                 (local $v (ref $n))
                 (local.set $v (struct.new $n (f64.const {literal})))
                 (i64.reinterpret_f64 (struct.get $n 0 (local.get $v)))
                 (ref.eq (local.get $v) (struct.new $n (local.get 0))))"#
        ));
    }
    src.push(')');
    let wasm = wat::parse_str(src)?;
    let (native, recording) = trainer.precompile(&wasm, 1 << 20)?;
    // SAFETY: just built by the trainer for this engine.
    let counted = unsafe { Module::deserialize(&engine, &native)? };
    let check = |module: &Module| -> Result<()> {
        let mut store = Store::new(&engine, ());
        let instance = Instance::new(&mut store, module, &[])?;
        for (i, (literal, immediate)) in cases.iter().enumerate() {
            let x = if literal.starts_with("nan:") {
                f64::from_bits(0x7ff8_0000_0000_0001)
            } else {
                literal.parse::<f64>().unwrap()
            };
            let f = instance.get_typed_func::<f64, (u64, i32)>(&mut store, &format!("f{i}"))?;
            let (bits, equal) = f.call(&mut store, x)?;
            assert_eq!(bits, x.to_bits(), "{literal}");
            let enabled = std::env::var("OFFSCRIPT_SMALL_INTEGERS").as_deref() != Ok("0");
            assert_eq!(equal != 0, enabled && *immediate, "{literal}");
        }
        Ok(())
    };
    check(&counted)?;
    check(&recording.unwrap().compile_layout(&wasm, &counted, None)?)
}

/// Imports with the bounded-call requirement can trap but cannot throw.
/// A neighboring unrestricted import must still reach the Wasm handler.
#[test]
fn recorded_bounded_call_in_handler() -> Result<()> {
    let mut cfg = config();
    cfg.offscript_non_collecting_calls(true)
        .wasm_gc(true)
        .collector(Collector::Generational)
        .wasm_exceptions(true)
        .compiler_inlining(Inlining::Yes);
    let engine = Engine::new(&cfg)?;
    let provider = Module::new(
        &engine,
        r#"(module
          (tag $e)
          (func (export "ok") (param i32)
            (if (local.get 0) (then unreachable)))
          (func (export "throws") (param i32)
            (if (local.get 0) (then (throw $e)))))"#,
    )?;
    let caller = wat::parse_str(
        r#"(module
          (import "" "ok" (func $ok (param i32)))
          (import "" "throws" (func $throws (param i32)))
          (@custom "offscript.non-collecting-imports.v1" "\00\00\00\00")
          (func (export "run") (param i32 i32) (result i32)
            (block $catch
              (try_table (catch_all $catch)
                (call $ok (local.get 0))
                (call $throws (local.get 1)))
              (return (i32.const 1)))
            (i32.const 2)))"#,
    )?;
    let mut store = Store::new(&engine, ());
    let exports = Instance::new(&mut store, &provider, &[])?;
    let ok = exports.get_func(&mut store, "ok").unwrap();
    let throws = exports.get_func(&mut store, "throws").unwrap();
    let trainer = OffscriptTrainer::new(&engine)?;
    let (artifact, recording) = trainer.precompile(&caller, 1 << 20)?;
    // SAFETY: just compiled for this engine.
    let counted = unsafe { Module::deserialize(&engine, &artifact)? };
    let mut check = |module: &Module| -> Result<()> {
        assert!(Instance::new(&mut store, module, &[throws.into(), ok.into()]).is_err());
        let instance = Instance::new(&mut store, module, &[ok.into(), throws.into()])?;
        let run = instance.get_typed_func::<(i32, i32), i32>(&mut store, "run")?;
        assert_eq!(run.call(&mut store, (0, 0))?, 1);
        assert_eq!(run.call(&mut store, (0, 1))?, 2);
        let trap = run.call(&mut store, (1, 0)).unwrap_err();
        assert_eq!(
            trap.downcast_ref::<Trap>(),
            Some(&Trap::UnreachableCodeReached)
        );
        Ok(())
    };
    check(&counted)?;
    check(&recording.unwrap().compile_layout(&caller, &counted, None)?)
}

#[test]
fn private_frame_parts_keep_medium_helpers_shared() -> Result<()> {
    let mut cfg = config();
    cfg.offscript_host_entries_for_exports_only(true)
        .compiler_inlining(Inlining::Yes)
        .wasm_gc(true);
    let engine = Engine::new(&cfg)?;
    // Two private continuations operate on a non-null frame. The helper
    // exceeds the small-callee limit, even before the optimizer folds it.
    let wasm = wat::parse_str(format!(
        r#"(module
            (import "" "table" (table 1 funcref))
            (type $frame (struct (field i32)))
            (func $medium (param i32) (result i32)
                local.get 0 {})
            (func $next (param (ref $frame)) (result anyref)
                (ref.i31 (call $medium (struct.get $frame 0 (local.get 0)))))
            (func $part (param (ref $frame)) (result anyref)
                (call $next (struct.new $frame
                    (call $medium (struct.get $frame 0 (local.get 0))))))
            (func (export "run") (param i32) (result i32)
                (i31.get_s (ref.cast (ref i31)
                    (call $part (struct.new $frame (local.get 0)))))))"#,
        "i32.const 1 i32.add ".repeat(48)
    ))?;
    let (code, recording) = OffscriptTrainer::new(&engine)?.precompile(&wasm, 1 << 20)?;
    let counted = unsafe { Module::deserialize(&engine, &code)? };
    let run = |module: &Module| -> Result<()> {
        let mut store = Store::new(&engine, ());
        let table = Table::new(
            &mut store,
            TableType::new(RefType::FUNCREF, 1, None),
            Ref::Func(None),
        )?;
        let instance = Instance::new(&mut store, module, &[table.into()])?;
        let f = instance.get_typed_func::<i32, i32>(&mut store, "run")?;
        assert_eq!(f.call(&mut store, -54)?, 42);
        Ok(())
    };
    run(&counted)?;
    #[cfg(target_arch = "x86_64")]
    {
        // A fully inlined private helper would have a trap stub here.
        let helper = counted
            .functions()
            .find(|f| f.name.as_deref() == Some("medium"))
            .unwrap();
        assert!(!counted.text()[helper.offset..helper.offset + helper.len].ends_with(&[0x0f, 0x0b]));
    }
    let normal = Module::new_with_block_layout(&engine, &wasm, &counted)?;
    run(&normal)?;
    if let Some(recording) = recording {
        let replay = recording.compile_layout(&wasm, &counted, None)?;
        run(&replay)?;
        assert!(normal.serialize()? == replay.serialize()?);
    }
    Ok(())
}

#[test]
#[cfg(unix)]
fn recorded_layout_with_a_cache_trailer() -> Result<()> {
    use std::io::Write;

    let engine = Engine::new(config().compiler_inlining(Inlining::Yes))?;
    let trainer = OffscriptTrainer::new(&engine)?;
    let wasm = wat::parse_str(wat())?;
    let (bytes, recording) = trainer.precompile(&wasm, 4 << 20)?;
    let counted = unsafe { Module::deserialize(&engine, bytes)? };
    run(&counted, 1)?;
    let recording = recording.unwrap();
    let image = recording.compile_layout_serialized(&wasm, &counted, None)?;
    let expected = Module::new_with_block_layout(&engine, &wasm, &counted)?;
    assert_eq!(image, expected.serialize()?);
    assert!(recording.compile_layout_serialized(b"other", &counted, None).is_err());

    // Keep an unlinked inode throughout, just as for an evicted image.
    let path = std::env::temp_dir().join(format!("offscript-prefix-{}", std::process::id()));
    let mut file = std::fs::File::options()
        .create_new(true)
        .read(true)
        .write(true)
        .open(&path)?;
    std::fs::remove_file(path)?;
    file.write_all(&image)?;
    file.write_all(&[123; 8192])?;
    // SAFETY: the specified prefix is the complete image produced above and
    // the module takes ownership of the only remaining file handle.
    let loaded = unsafe { Module::deserialize_open_file_prefix(&engine, file, image.len())? };
    assert_eq!(loaded.serialize()?, image);
    run(&loaded, 2)
}

/// A catch reads live references after a moving collection at different
/// calls. Successive calls can share the same reloads but differ in the
/// scalar they pass alongside them.
#[test]
fn recorded_wide_catch_after_collection() -> Result<()> {
    let mut cfg = config();
    cfg.compiler_inlining(Inlining::Yes)
        .wasm_gc(true)
        .collector(Collector::Generational)
        .wasm_exceptions(true);
    let engine = Engine::new(&cfg)?;
    let provider = Module::new(
        &engine,
        r#"(module
          (import "" "collect" (func $collect))
          (tag $e)
          (func (export "check") (param i32)
            (call $collect)
            (if (local.get 0) (then (throw $e)))))"#,
    )?;
    let mut store = Store::new(&engine, ());
    let collect = Func::wrap(&mut store, |mut caller: Caller<()>| caller.gc(None));
    let provider = Instance::new(&mut store, &provider, &[collect.into()])?;
    let check = provider.get_func(&mut store, "check").unwrap();
    let mut source = String::from(
        r#"(module
          (type $cell (struct (field i32)))
          (import "" "check" (func $check (param i32)))
          (func (export "run") (param $at i32) (result i32)
          (local $n i32)"#,
    );
    for i in 0..10 {
        source.push_str(&format!("(local $c{i} (ref null $cell))"));
    }
    source.push_str("(block $caught (try_table (catch_all $caught)");
    for step in 0..4 {
        if step % 2 == 0 {
            for i in 0..10 {
                source.push_str(&format!(
                    "(local.set $c{i} (struct.new $cell (i32.const {})))",
                    step * 100 + i
                ));
            }
        }
        source.push_str(&format!("(local.set $n (i32.const {step})) (call $check (i32.eq (local.get $at) (local.get $n)))"));
    }
    source.push_str(") (return (i32.const -1))) (local.get $n)");
    for i in 0..10 {
        source.push_str(&format!("(struct.get $cell 0 (local.get $c{i})) i32.add "));
    }
    source.push_str("))");
    let wasm = wat::parse_str(&source)?;
    let trainer = OffscriptTrainer::new(&engine)?;
    let (artifact, recording) = trainer.precompile(&wasm, 1 << 20)?;
    // SAFETY: just compiled for this engine.
    let counted = unsafe { Module::deserialize(&engine, &artifact)? };
    let mut run = |module: &Module| -> Result<()> {
        let instance = Instance::new(&mut store, module, &[check.into()])?;
        let invoke = instance.get_typed_func::<i32, i32>(&mut store, "run")?;
        for (i, expected) in [45, 46, 2047, 2048, -1].into_iter().enumerate() {
            assert_eq!(invoke.call(&mut store, i as i32)?, expected);
        }
        Ok(())
    };
    run(&counted)?;
    run(&recording.unwrap().compile_layout(&wasm, &counted, None)?)
}
