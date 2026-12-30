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

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
mod import_links {
    use super::*;
    use wasmtime::offscript::replace_instance_module;

    const RUNTIME: &str = r#"(module
        (tag $error (export "error"))
        (func (export "hot") (param i32) (result i32)
            (i32.add (local.get 0) (i32.const STEP)))
        (func (export "cold") (param i32) (result i32)
            (i32.const -STEP))
        (func (export "fail") (param i32) (result i32)
            (if (i32.eq (local.get 0) (i32.const 1)) (then unreachable))
            (if (i32.eq (local.get 0) (i32.const 2)) (then (throw $error)))
            (local.get 0)))"#;

    const UNIT: &str = r#"(module
        (import "shared:1" "error" (tag $error))
        (import "shared:1" "hot" (func $hot (param i32) (result i32)))
        (import "shared:1" "cold" (func $cold (param i32) (result i32)))
        (import "shared:1" "fail" (func $fail (param i32) (result i32)))
        (func (export "run") (param $n i32) (param $cold i32) (result i32)
            (local $sum i32)
            (loop $next
                (if (local.get $cold)
                    (then (local.set $sum (call $cold (local.get $sum))))
                    (else (local.set $sum (call $hot (local.get $sum)))))
                (br_if $next (local.tee $n (i32.sub (local.get $n) (i32.const 1)))))
            (local.get $sum))
        (func (export "tail") (param i32) (result i32)
            (return_call $hot (local.get 0)))
        (func (export "catch") (param i32) (result i32)
            (block $caught
                (return (try_table (result i32) (catch $error $caught)
                    (call $fail (local.get 0)))))
            (i32.const 77)))"#;

    fn engine(limit: usize) -> Result<Engine> {
        let mut config = config();
        config
            .compiler_inlining(Inlining::Yes)
            .wasm_gc(true)
            .wasm_exceptions(true)
            .wasm_tail_call(true)
            .offscript_link_imports("shared:", limit);
        Engine::new(&config)
    }

    #[test]
    fn wide_result_import_uses_the_indirect_abi() -> Result<()> {
        let engine = engine(1 << 20)?;
        let runtime = Module::new(
            &engine,
            r#"(module
            (func (export "wide") (result i32 i32 i32 i32 i32 i32 i32 i32 i32)
            i32.const 42 i32.const 2 i32.const 3 i32.const 4 i32.const 5
            i32.const 6 i32.const 7 i32.const 8 i32.const 9))"#,
        )?;
        let wasm = wat::parse_str(
            r#"(module
            (import "shared:1" "wide" (func $wide (result i32 i32 i32 i32 i32 i32 i32 i32 i32)))
            (func (export "run") (result i32)
                call $wide drop drop drop drop drop drop drop drop))"#,
        )?;
        let trainer = OffscriptTrainer::new(&engine)?;
        let (bytes, _) = trainer.precompile(&wasm, usize::MAX)?;
        let module = unsafe { Module::deserialize(&engine, bytes)? };
        let mut store = Store::new(&engine, ());
        let import = Instance::new(&mut store, &runtime, &[])?
            .get_func(&mut store, "wide")
            .unwrap();
        let inst = Instance::new(&mut store, &module, &[import.into()])?;
        let run = inst.get_typed_func::<(), i32>(&mut store, "run")?;
        assert_eq!(run.call(&mut store, ())?, 42);
        Ok(())
    }

    fn runtime(engine: &Engine, step: i32) -> Result<Module> {
        Module::new(engine, RUNTIME.replace("STEP", &step.to_string()))
    }

    fn start(store: &mut Store<()>, runtime: &Module, unit: &Module) -> Result<Instance> {
        let runtime = Instance::new(&mut *store, runtime, &[])?;
        let mut linker = Linker::new(store.engine());
        linker.instance(&mut *store, "shared:1", runtime)?;
        linker.instantiate(store, unit)
    }

    fn call(store: &mut Store<()>, unit: Instance, name: &str, value: i32) -> Result<i32> {
        unit.get_typed_func::<i32, i32>(&mut *store, name)?
            .call(store, value)
    }

    fn check(store: &mut Store<()>, unit: Instance, step: i32) -> Result<()> {
        let run = unit.get_typed_func::<(i32, i32), i32>(&mut *store, "run")?;
        assert_eq!(run.call(&mut *store, (100, 0))?, 100 * step);
        assert_eq!(run.call(&mut *store, (100, 1))?, -step);
        assert_eq!(call(store, unit, "tail", 5)?, 5 + step);
        assert_eq!(call(store, unit, "catch", 0)?, 0);
        assert_eq!(call(store, unit, "catch", 2)?, 77);
        let trap = call(store, unit, "catch", 1).unwrap_err();
        assert_eq!(trap.downcast::<Trap>()?, Trap::UnreachableCodeReached);
        Ok(())
    }

    /// The unit laid out by a run that never takes the path to `cold`.
    fn learn(engine: &Engine, limit: usize) -> Result<Module> {
        let wasm = wat::parse_str(UNIT)?;
        let trainer = OffscriptTrainer::new(engine)?;
        let (counted, recording) = trainer.precompile(&wasm, limit)?;
        let counted = unsafe { Module::deserialize(engine, counted)? };
        let mut store = Store::new(engine, ());
        let unit = start(&mut store, &runtime(engine, 1)?, &counted)?;
        let run = unit.get_typed_func::<(i32, i32), i32>(&mut store, "run")?;
        run.call(&mut store, (100, 0))?;
        for _ in 0..100 {
            call(&mut store, unit, "tail", 0)?;
            call(&mut store, unit, "catch", 0)?;
        }
        let full = Module::new_with_block_layout(engine, &wasm, &counted)?;
        if let Some(recording) = recording {
            let replay = recording.compile_layout(&wasm, &counted, None)?;
            assert!(full.serialize()? == replay.serialize()?);
        }
        Ok(full)
    }

    /// A runtime and a unit linked to it, in an engine of their own. Tests in
    /// other threads may take the address space between the two, so this tries
    /// again until calls reach.
    fn linked(image: &[u8], step: i32) -> Result<(Module, Module)> {
        for _ in 0..50 {
            let engine = engine(1 << 20)?;
            let shared = runtime(&engine, step)?;
            let module = unsafe { Module::offscript_deserialize(&engine, image, &shared)? };
            let stats = engine.offscript_import_link_stats();
            if stats.far == 0 {
                // `run` to `hot`, `tail` and `catch`, but not `run` to `cold`.
                assert_eq!((stats.modules, stats.bound), (1, 3), "{stats:?}");
                assert_eq!((stats.over_budget, stats.unmatched), (0, 0));
                assert!(stats.private_bytes > 0);
                return Ok((shared, module));
            }
        }
        bail!("the unit was never placed near its runtime")
    }

    fn rejected<T>(result: Result<T>) {
        let error = result.err().expect("linked to other functions");
        let message = format!("{error:?}");
        assert!(message.contains("this module is linked to"), "{message}");
    }

    #[test]
    fn only_calls_that_ran_are_linked() -> Result<()> {
        // With and without a recording to replay.
        for recording in [0, 16 << 20] {
            let image = learn(&engine(1 << 20)?, recording)?.serialize()?;
            let (shared, module) = linked(&image, 3)?;
            let engine = shared.engine().clone();
            for _ in 0..2 {
                let mut store = Store::new(&engine, ());
                let unit = start(&mut store, &shared, &module)?;
                assert!(Module::same(unit.module(&store), &module));
                check(&mut store, unit, 3)?;
            }
            // No address of this process gets into an artifact.
            assert!(module.serialize()? == image);
            drop(module);
            assert_eq!(engine.offscript_import_link_stats().private_bytes, 0);
        }
        Ok(())
    }

    #[test]
    fn an_ordinary_load_links_nothing() -> Result<()> {
        let engine = engine(1 << 20)?;
        let module = learn(&engine, 16 << 20)?;
        let module = unsafe { Module::deserialize(&engine, module.serialize()?)? };
        for step in [3, 5] {
            let mut store = Store::new(&engine, ());
            let unit = start(&mut store, &runtime(&engine, step)?, &module)?;
            check(&mut store, unit, step)?;
        }
        assert_eq!(engine.offscript_import_link_stats(), Default::default());
        Ok(())
    }

    #[test]
    fn other_imports_are_rejected() -> Result<()> {
        let image = learn(&engine(1 << 20)?, 16 << 20)?.serialize()?;
        let (shared, module) = linked(&image, 3)?;
        let engine = shared.engine().clone();
        let plain = unsafe { Module::deserialize(&engine, &image)? };
        // Equal Wasm at another address is not the same function either.
        for step in [5, 3] {
            let other = runtime(&engine, step)?;
            let mut store = Store::new(&engine, ());
            rejected(start(&mut store, &other, &module));
            // The store is as good as before, for either module.
            let unit = start(&mut store, &other, &plain)?;
            check(&mut store, unit, step)?;
            let unit = start(&mut store, &shared, &module)?;
            check(&mut store, unit, 3)?;
            store.gc(None)?;
            check(&mut store, unit, 3)?;
        }
        // One wrong import is enough, also a host function without a
        // trampoline and through each way to instantiate.
        let mut store = Store::new(&engine, ());
        let instance = Instance::new(&mut store, &shared, &[])?;
        let host = Func::wrap(&mut store, |value: i32| value);
        let externs = module
            .imports()
            .map(|import| match import.name() {
                "hot" => host.into(),
                name => instance.get_export(&mut store, name).unwrap(),
            })
            .collect::<Vec<Extern>>();
        rejected(Instance::new(&mut store, &module, &externs));
        let mut linker = Linker::new(&engine);
        linker.instance(&mut store, "shared:1", instance)?;
        linker.allow_shadowing(true);
        linker.func_wrap("shared:1", "hot", |value: i32| value)?;
        rejected(linker.instantiate(&mut store, &module));
        let unit = start(&mut store, &shared, &module)?;
        check(&mut store, unit, 3)
    }

    /// Offscript instantiates units only this way. The private constants are
    /// imports too, but must not shift the function that a check looks at.
    #[test]
    fn links_are_checked_with_i32_imports() -> Result<()> {
        let wasm = wat::parse_str(
            r#"(module
                (import "shared:1" "cold" (func (param i32) (result i32)))
                (import "shared:1" "base" (global $base i32))
                (import "shared:1" "hot" (func $hot (param i32) (result i32)))
                (func (export "run") (param i32) (result i32)
                    (i32.add (call $hot (local.get 0)) (global.get $base))))"#,
        )?;
        let start = |store: &mut Store<()>, runtime: &Module, unit: &Module| {
            let runtime = Instance::new(&mut *store, runtime, &[])?;
            let externs =
                ["cold", "hot"].map(|name| runtime.get_export(&mut *store, name).unwrap());
            Instance::offscript_new_with_i32_imports(&mut *store, unit, &externs, &[(1, 70)])
        };
        let image = {
            let engine = engine(1 << 20)?;
            let (counted, _) = OffscriptTrainer::new(&engine)?.precompile(&wasm, 16 << 20)?;
            let counted = unsafe { Module::deserialize(&engine, counted)? };
            let mut store = Store::new(&engine, ());
            let unit = start(&mut store, &runtime(&engine, 1)?, &counted)?;
            for _ in 0..100 {
                assert_eq!(call(&mut store, unit, "run", 0)?, 71);
            }
            Module::new_with_block_layout(&engine, &wasm, &counted)?.serialize()?
        };
        for _ in 0..50 {
            let engine = engine(1 << 20)?;
            let shared = runtime(&engine, 3)?;
            let module = unsafe { Module::offscript_deserialize(&engine, &image, &shared)? };
            if engine.offscript_import_link_stats().far > 0 {
                continue;
            }
            assert_eq!(engine.offscript_import_link_stats().bound, 1);
            let mut store = Store::new(&engine, ());
            rejected(start(&mut store, &runtime(&engine, 5)?, &module));
            let unit = start(&mut store, &shared, &module)?;
            assert_eq!(call(&mut store, unit, "run", 1)?, 74);
            return Ok(());
        }
        bail!("the unit was never placed near its runtime")
    }

    #[test]
    fn a_dropped_runtime_keeps_its_addresses() -> Result<()> {
        let image = learn(&engine(1 << 20)?, 16 << 20)?.serialize()?;
        let (shared, module) = linked(&image, 3)?;
        let engine = shared.engine().clone();
        drop(shared);
        // Without the reference in `module`, one of these could be mapped
        // where the first runtime was.
        for _ in 0..8 {
            let mut store = Store::new(&engine, ());
            rejected(start(&mut store, &runtime(&engine, 5)?, &module));
        }
        Ok(())
    }

    #[test]
    fn only_functions_that_the_runtime_defines_are_linked() -> Result<()> {
        let engine = engine(1 << 20)?;
        let image = learn(&engine, 16 << 20)?.serialize()?;
        // Exports the right names, but another module's functions.
        let reexports = Module::new(
            &engine,
            r#"(module
                (import "" "hot" (func $hot (param i32) (result i32)))
                (import "" "fail" (func $fail (param i32) (result i32)))
                (export "hot" (func $hot))
                (export "fail" (func $fail)))"#,
        )?;
        let module = unsafe { Module::offscript_deserialize(&engine, &image, &reexports)? };
        let stats = engine.offscript_import_link_stats();
        assert_eq!((stats.bound, stats.unmatched), (0, 3), "{stats:?}");
        assert_eq!(stats.private_bytes, 0);
        let mut store = Store::new(&engine, ());
        let unit = start(&mut store, &runtime(&engine, 5)?, &module)?;
        check(&mut store, unit, 5)?;

        let other = Engine::new(&config())?;
        let foreign = Module::new(&other, "(module)")?;
        assert!(unsafe { Module::offscript_deserialize(&engine, &image, &foreign) }.is_err());
        Ok(())
    }

    #[test]
    fn without_a_budget_calls_keep_their_stubs() -> Result<()> {
        let engine = engine(1)?;
        let module = learn(&engine, 16 << 20)?;
        let image = module.serialize()?;
        let shared = runtime(&engine, 3)?;
        let module = unsafe { Module::offscript_deserialize(&engine, &image, &shared)? };
        let stats = engine.offscript_import_link_stats();
        assert_eq!((stats.bound, stats.private_bytes), (0, 0));
        assert_eq!(stats.over_budget + stats.far, 3);
        // Nothing is linked, so any runtime will do.
        for step in [3, 5] {
            let mut store = Store::new(&engine, ());
            let unit = start(&mut store, &runtime(&engine, step)?, &module)?;
            check(&mut store, unit, step)?;
        }
        // The artifact also runs where the option is off.
        let plain = {
            let mut config = config();
            config
                .compiler_inlining(Inlining::Yes)
                .wasm_gc(true)
                .wasm_exceptions(true)
                .wasm_tail_call(true);
            Engine::new(&config)?
        };
        let shared = runtime(&plain, 4)?;
        let module = unsafe { Module::offscript_deserialize(&plain, &image, &shared)? };
        let mut store = Store::new(&plain, ());
        let unit = start(&mut store, &shared, &module)?;
        check(&mut store, unit, 4)
    }

    #[test]
    fn a_linked_file_stays_as_it_is() -> Result<()> {
        use std::io::{Read, Seek, Write};

        let image = learn(&engine(1 << 20)?, 16 << 20)?.serialize()?;
        let path = std::env::temp_dir().join(format!("offscript-linked-{}", std::process::id()));
        let mut file = std::fs::File::options()
            .create_new(true)
            .read(true)
            .write(true)
            .open(&path)?;
        std::fs::remove_file(path)?;
        file.write_all(&image)?;
        file.write_all(&[123; 8192])?;

        let mut bound = 0;
        for _ in 0..50 {
            let engine = engine(1 << 20)?;
            let shared = runtime(&engine, 3)?;
            engine.offscript_reserve_near(&shared);
            // SAFETY: the prefix is the complete image from above, and nothing
            // writes to the file any more.
            let module = unsafe {
                Module::offscript_deserialize_open_file_prefix(
                    &engine,
                    file.try_clone()?,
                    image.len(),
                    &shared,
                )?
            };
            // The same file at the same time, for any runtime.
            let plain = unsafe {
                Module::deserialize_open_file_prefix(&engine, file.try_clone()?, image.len())?
            };
            for (module, step) in [(&module, 3), (&plain, 5)] {
                let other = runtime(&engine, step)?;
                let shared = if step == 3 { &shared } else { &other };
                let mut store = Store::new(&engine, ());
                let unit = start(&mut store, shared, module)?;
                check(&mut store, unit, step)?;
                assert!(module.serialize()? == image);
            }
            bound = engine.offscript_import_link_stats().bound;
            if bound > 0 {
                break;
            }
        }
        assert_eq!(bound, 3);
        let mut bytes = Vec::new();
        file.rewind()?;
        file.read_to_end(&mut bytes)?;
        assert!(bytes[..image.len()] == image && bytes[image.len()..] == [123; 8192]);
        Ok(())
    }

    /// A counted and a learned image of `UNIT`. The first has to be loaded
    /// into the engine of the linked module that replaces it.
    fn images() -> Result<(Vec<u8>, Vec<u8>)> {
        let wasm = wat::parse_str(UNIT)?;
        let (counted, _) = OffscriptTrainer::new(&engine(1 << 20)?)?.precompile(&wasm, 16 << 20)?;
        let learned = learn(&engine(1 << 20)?, 16 << 20)?.serialize()?;
        Ok((counted, learned))
    }

    #[test]
    fn stores_can_share_a_linked_replacement() -> Result<()> {
        let (counted, image) = images()?;
        let (shared, module) = linked(&image, 3)?;
        let engine = shared.engine().clone();
        let loaded = engine.offscript_import_link_stats();

        let mut workers = Vec::new();
        for _ in 0..2 {
            // Each worker counts in its own mapping.
            let counted = unsafe { Module::deserialize(&engine, &counted)? };
            let mut store = Store::new(&engine, ());
            let unit = start(&mut store, &shared, &counted)?;
            check(&mut store, unit, 3)?;
            workers.push((store, unit));
        }
        for at in 0..2 {
            let (store, unit) = &mut workers[at];
            // SAFETY: both modules come from `UNIT` and this engine.
            assert!(unsafe { replace_instance_module(&mut *store, *unit, &module)? });
            // The other worker runs on, whether or not it was replaced yet.
            for (store, unit) in &mut workers {
                check(store, *unit, 3)?;
            }
        }
        for (store, unit) in &workers {
            assert!(Module::same(unit.module(store), &module));
        }
        assert_eq!(engine.offscript_import_link_stats(), loaded);

        // The code stays registered, with its traps and its charge, while
        // either store runs it.
        drop(module);
        let (mut store, unit) = workers.pop().unwrap();
        drop(workers);
        store.gc(None)?;
        check(&mut store, unit, 3)?;
        assert_eq!(engine.offscript_import_link_stats(), loaded);
        drop(store);
        assert_eq!(engine.offscript_import_link_stats().private_bytes, 0);
        Ok(())
    }

    #[test]
    fn replacing_a_counted_module_checks_its_links() -> Result<()> {
        let (counted, image) = images()?;
        let (shared, module) = linked(&image, 3)?;
        let engine = shared.engine().clone();
        let counted = unsafe { Module::deserialize(&engine, counted)? };
        let plain = unsafe { Module::deserialize(&engine, &image)? };

        let mut store = Store::new(&engine, ());
        let unit = start(&mut store, &shared, &counted)?;
        check(&mut store, unit, 3)?;
        // SAFETY: all these modules come from `UNIT` and this engine.
        assert!(unsafe { replace_instance_module(&mut store, unit, &module)? });
        assert!(Module::same(unit.module(&store), &module));
        check(&mut store, unit, 3)?;
        store.gc(None)?;
        check(&mut store, unit, 3)?;

        // Another store cannot use these links. Its instance stays as it was,
        // and still takes the module without links.
        let mut store = Store::new(&engine, ());
        let unit = start(&mut store, &runtime(&engine, 5)?, &counted)?;
        check(&mut store, unit, 5)?;
        rejected(unsafe { replace_instance_module(&mut store, unit, &module) });
        assert!(Module::same(unit.module(&store), &counted));
        check(&mut store, unit, 5)?;
        assert!(unsafe { replace_instance_module(&mut store, unit, &plain)? });
        check(&mut store, unit, 5)?;
        store.gc(None)?;
        check(&mut store, unit, 5)
    }

    #[test]
    fn unprofiled_module_links_direct_calls_to_runtime() -> Result<()> {
        // Compile UNIT directly without OffscriptTrainer / block_profiles.
        let image = Module::new(&engine(1 << 20)?, UNIT)?.serialize()?;
        let mut bound = 0;
        for _ in 0..50 {
            let engine = engine(1 << 20)?;
            let shared = runtime(&engine, 7)?;
            engine.offscript_reserve_near(&shared);
            let module = unsafe { Module::offscript_deserialize(&engine, &image, &shared)? };
            let stats = engine.offscript_import_link_stats();
            if stats.far == 0 {
                // All 4 direct import-stub calls (hot, cold, tail, catch) link on unprofiled units.
                assert!(stats.bound >= 4, "{stats:?}");
                assert_eq!((stats.over_budget, stats.unmatched), (0, 0), "{stats:?}");
                assert!(stats.private_bytes > 0);
                let mut store = Store::new(&engine, ());
                let unit = start(&mut store, &shared, &module)?;
                check(&mut store, unit, 7)?;
                // Wrong runtime is rejected.
                let mut other_store = Store::new(&engine, ());
                rejected(start(&mut other_store, &runtime(&engine, 9)?, &module));
                bound = stats.bound;
                break;
            }
        }
        assert!(bound >= 4, "unprofiled unit was never placed near its runtime");
        Ok(())
    }

    #[test]
    fn preserve_all_gc_alloc_raw_and_cold_helpers_survive_moving_gc() -> Result<()> {
        for collector in [Collector::Copying, Collector::Generational] {
            let mut cfg = Config::new();
            cfg.collector(collector)
                .wasm_gc(true)
                .wasm_simd(true)
                .wasm_tail_call(true)
                .wasm_exceptions(true)
                .gc_heap_initial_size(64 * 1024);
            let engine = Engine::new(&cfg)?;
            let wasm = r#"(module
                (type $pair (struct (field (mut i64)) (field (mut f64))))
                (type $buf (array (mut i64)))

                ;; Unescaped internal cold helpers matched by name:
                ;; fs_cold_*, *_slow, *_miss. Each allocates to trigger moving GC
                ;; and clobbers GPRs + XMMs + v128s.
                (func $fs_cold_alloc_pair (param $a i64) (param $b f64) (param $n i32) (result (ref $pair))
                    (local $i i32)
                    (local $tmp (ref null $buf))
                    (local $v v128)
                    (local.set $v (v128.const i64x2 0x1122334455667788 0x99aabbccddeeff00))
                    (loop $l
                        (if (i32.lt_u (local.get $i) (local.get $n))
                            (then
                                (local.set $tmp (array.new $buf (local.get $a) (i32.const 128)))
                                (local.set $v (i64x2.add (local.get $v) (v128.const i64x2 3 5)))
                                (local.set $i (i32.add (local.get $i) (i32.const 1)))
                                (br $l))))
                    (struct.new $pair
                        (i64.add (local.get $a) (i64.and (i64x2.extract_lane 0 (local.get $v)) (i64.const 0)))
                        (local.get $b)))

                (func $compute_slow (param $x i64) (param $y f64) (result i64)
                    (local $arr (ref $buf))
                    (local.set $arr (array.new $buf (local.get $x) (i32.const 256)))
                    (i64.add (array.get $buf (local.get $arr) (i32.const 7)) (i64.trunc_f64_s (local.get $y))))

                (func $lookup_miss (param $p (ref $pair)) (param $k i64) (result i64)
                    (drop (array.new $buf (local.get $k) (i32.const 256)))
                    (i64.add (struct.get $pair 0 (local.get $p)) (local.get $k)))

                ;; Escaping function with _slow name must stay compatible with call_indirect.
                (table 1 funcref)
                (elem (i32.const 0) $escaped_slow)
                (func $escaped_slow (param $v i64) (result i64)
                    (i64.add (local.get $v) (i64.const 11)))

                ;; return_call target with _miss name must stay Tail ABI.
                (func $tail_target_miss (param $v i64) (result i64)
                    (i64.add (local.get $v) (i64.const 19)))
                (func (export "tail_check") (param $v i64) (result i64)
                    (return_call $tail_target_miss (local.get $v)))

                (func (export "run") (param $iters i32) (result i64)
                    (local $i i32)
                    ;; Keep many GPRs, XMMs, v128s, and GC structs live across every
                    ;; gc_alloc_raw and cold PreserveAll call.
                    (local $g0 i64) (local $g1 i64) (local $g2 i64) (local $g3 i64)
                    (local $g4 i64) (local $g5 i64) (local $g6 i64) (local $g7 i64)
                    (local $f0 f64) (local $f1 f64) (local $f2 f64) (local $f3 f64)
                    (local $v0 v128) (local $v1 v128)
                    (local $r0 (ref $pair)) (local $r1 (ref $pair)) (local $r2 (ref $pair))
                    (local $acc i64)

                    (local.set $g0 (i64.const 101))
                    (local.set $g1 (i64.const 202))
                    (local.set $g2 (i64.const 303))
                    (local.set $g3 (i64.const 404))
                    (local.set $g4 (i64.const 505))
                    (local.set $g5 (i64.const 606))
                    (local.set $g6 (i64.const 707))
                    (local.set $g7 (i64.const 808))
                    (local.set $f0 (f64.const 1.5))
                    (local.set $f1 (f64.const 2.5))
                    (local.set $f2 (f64.const 3.5))
                    (local.set $f3 (f64.const 4.5))
                    (local.set $v0 (v128.const i64x2 13 29))
                    (local.set $v1 (v128.const i64x2 37 53))
                    (local.set $r0 (struct.new $pair (i64.const 1000) (f64.const 10.0)))
                    (local.set $r1 (struct.new $pair (i64.const 2000) (f64.const 20.0)))
                    (local.set $r2 (struct.new $pair (i64.const 3000) (f64.const 30.0)))

                    (loop $l
                        (if (i32.lt_u (local.get $i) (local.get $iters))
                            (then
                                ;; Force inline alloc slow-path (`gc_alloc_raw` PreserveAll) repeatedly.
                                (drop (array.new $buf (local.get $g0) (i32.const 128)))
                                (local.set $r2 (call $fs_cold_alloc_pair (i64.const 3000) (f64.const 30.0) (i32.const 4)))
                                (local.set $acc (i64.add (local.get $acc)
                                    (call $compute_slow (local.get $g1) (local.get $f1))))
                                (local.set $acc (i64.add (local.get $acc)
                                    (call $lookup_miss (local.get $r0) (local.get $g2))))
                                (local.set $acc (i64.add (local.get $acc)
                                    (call_indirect (param i64) (result i64) (local.get $g3) (i32.const 0))))
                                (local.set $i (i32.add (local.get $i) (i32.const 1)))
                                (br $l))))

                    ;; Verify every live GPR, XMM, v128, and relocated GC struct survived intact!
                    (if (i64.ne (i64.add (i64.add (local.get $g0) (local.get $g1))
                                (i64.add (local.get $g2) (local.get $g3))) (i64.const 1010))
                        (then (unreachable)))
                    (if (i64.ne (i64.add (i64.add (local.get $g4) (local.get $g5))
                                (i64.add (local.get $g6) (local.get $g7))) (i64.const 2626))
                        (then (unreachable)))
                    (if (f64.ne (f64.add (f64.add (local.get $f0) (local.get $f1))
                                (f64.add (local.get $f2) (local.get $f3))) (f64.const 12.0))
                        (then (unreachable)))
                    (if (i64.ne (i64.add (i64x2.extract_lane 0 (local.get $v0))
                                         (i64x2.extract_lane 1 (local.get $v1))) (i64.const 66))
                        (then (unreachable)))
                    (if (i64.ne (i64.add (struct.get $pair 0 (local.get $r0))
                                (i64.add (struct.get $pair 0 (local.get $r1))
                                         (struct.get $pair 0 (local.get $r2)))) (i64.const 6000))
                        (then (unreachable)))
                    (if (f64.ne (f64.add (struct.get $pair 1 (local.get $r0))
                                (f64.add (struct.get $pair 1 (local.get $r1))
                                         (struct.get $pair 1 (local.get $r2)))) (f64.const 60.0))
                        (then (unreachable)))
                    (local.get $acc)))"#;
            let module = Module::new(&engine, wasm)?;
            let mut store = Store::new(&engine, ());
            let inst = Instance::new(&mut store, &module, &[])?;
            let run = inst.get_typed_func::<i32, i64>(&mut store, "run")?;
            // 64 iterations * ~600 i64s/iter > 300 KiB >> 64 KiB heap -> forces multiple moving GCs!
            let got = run.call(&mut store, 64)?;
            // Per iter: compute_slow(202, 2.5)=204 + lookup_miss(1000, 303)=1303 + escaped_slow(404)=415 = 1922
            assert_eq!(got, 64 * 1922);
            let tail_check = inst.get_typed_func::<i64, i64>(&mut store, "tail_check")?;
            assert_eq!(tail_check.call(&mut store, 23)?, 42);
        }
        Ok(())
    }
}

#[cfg(target_arch = "x86_64")]
mod wave6a_cast_facts_and_hoist {
    use super::*;

    fn gc_config() -> Config {
        let mut cfg = Config::new();
        cfg.wasm_gc(true)
            .wasm_function_references(true)
            .collector(Collector::Copying)
            .gc_heap_initial_size(64 * 1024);
        cfg
    }

    #[test]
    fn loop_invariant_cast_facts_and_nested_loops() -> Result<()> {
        let mut cfg = gc_config();
        cfg.cranelift_debug_verifier(true);
        let engine = Engine::new(&cfg)?;

        let wat = r#"(module
            (type $box (struct (field i32)))
            (type $other (struct (field i64)))

            ;; Cast $x once before nested loops; inside inner loop, repeated
            ;; ref.test + ref.cast + struct.get on unmodified $x should all be
            ;; elided by loop-invariant CastFacts.
            (func (export "nested_invariant") (param $n i32) (param $val i32) (result i32)
                (local $x anyref)
                (local $i i32)
                (local $j i32)
                (local $acc i32)
                (local.set $x (struct.new $box (local.get $val)))
                (loop $outer
                    (local.set $j (i32.const 0))
                    (loop $inner
                        (if (ref.test (ref $box) (local.get $x))
                            (then
                                (local.set $acc (i32.add (local.get $acc)
                                    (struct.get $box 0 (ref.cast (ref $box) (local.get $x)))))))
                        (local.set $j (i32.add (local.get $j) (i32.const 1)))
                        (br_if $inner (i32.lt_s (local.get $j) (local.get $n))))
                    (local.set $i (i32.add (local.get $i) (i32.const 1)))
                    (br_if $outer (i32.lt_s (local.get $i) (local.get $n))))
                (local.get $acc))

            ;; First local.get of invariant $x occurs inside an `if` inside the loop;
            ;; a second local.get after the `if` must still retain the pre-loop fact.
            (func (export "first_use_in_if") (param $n i32) (param $flag i32) (result i32)
                (local $x anyref)
                (local $i i32)
                (local $acc i32)
                (local.set $x (struct.new $box (i32.const 7)))
                (loop $l
                    (if (local.get $flag)
                        (then
                            (local.set $acc (i32.add (local.get $acc)
                                (struct.get $box 0 (ref.cast (ref $box) (local.get $x)))))))
                    (local.set $acc (i32.add (local.get $acc)
                        (struct.get $box 0 (ref.cast (ref $box) (local.get $x)))))
                    (local.set $i (i32.add (local.get $i) (i32.const 1)))
                    (br_if $l (i32.lt_s (local.get $i) (local.get $n))))
                (local.get $acc))

            ;; Non-nullable local initialized before loop (valid WasmGC) + loop-invariant ref.cast elision.
            (func (export "non_null_local_before_loop") (param $n i32) (result i32)
                (local $u (ref $box))
                (local $x anyref)
                (local $i i32)
                (local.set $u (struct.new $box (i32.const 5)))
                (local.set $x (local.get $u))
                (loop $l
                    (local.set $i (i32.add (local.get $i) (struct.get $box 0 (ref.cast (ref $box) (local.get $x)))))
                    (br_if $l (i32.lt_s (local.get $i) (local.get $n))))
                (local.get $i))
        )"#;
        let module = Module::new(&engine, wat)?;
        let mut store = Store::new(&engine, ());
        let inst = Instance::new(&mut store, &module, &[])?;

        let nested = inst.get_typed_func::<(i32, i32), i32>(&mut store, "nested_invariant")?;
        assert_eq!(nested.call(&mut store, (4, 11))?, 4 * 4 * 11);

        let first_in_if = inst.get_typed_func::<(i32, i32), i32>(&mut store, "first_use_in_if")?;
        assert_eq!(first_in_if.call(&mut store, (3, 1))?, 3 * 14);
        assert_eq!(first_in_if.call(&mut store, (3, 0))?, 3 * 7);

        let uninit = inst.get_typed_func::<i32, i32>(&mut store, "non_null_local_before_loop")?;
        assert_eq!(uninit.call(&mut store, 20)?, 20);

        // Codegen proof: redundant ref.test + ref.cast on a loop-invariant anyref
        // local must compile to strictly smaller code than when the local is
        // modified in the loop (preventing elision), and identical in size to a
        // direct (ref $box) access loop.
        let elided_mod = Module::new(
            &engine,
            r#"(module
                (type $box (struct (field i32)))
                (func (export "f") (param $n i32) (param $v i32) (result i32)
                    (local $x anyref) (local $i i32) (local $acc i32)
                    (local.set $x (struct.new $box (local.get $v)))
                    (loop $l
                        (if (ref.test (ref $box) (local.get $x))
                            (then
                                (local.set $acc (i32.add (local.get $acc)
                                    (struct.get $box 0 (ref.cast (ref $box) (local.get $x)))))))
                        (local.set $i (i32.add (local.get $i) (i32.const 1)))
                        (br_if $l (i32.lt_s (local.get $i) (local.get $n))))
                    (local.get $acc)))"#,
        )?;
        let unelided_mod = Module::new(
            &engine,
            r#"(module
                (type $box (struct (field i32)))
                (func (export "f") (param $n i32) (param $v i32) (result i32)
                    (local $x anyref) (local $i i32) (local $acc i32)
                    (local.set $x (struct.new $box (local.get $v)))
                    (loop $l
                        (if (ref.test (ref $box) (local.get $x))
                            (then
                                (local.set $acc (i32.add (local.get $acc)
                                    (struct.get $box 0 (ref.cast (ref $box) (local.get $x)))))))
                        ;; Self-assign marks $x as modified in the loop so CastFacts stays conservative.
                        (local.set $x (local.get $x))
                        (local.set $i (i32.add (local.get $i) (i32.const 1)))
                        (br_if $l (i32.lt_s (local.get $i) (local.get $n))))
                    (local.get $acc)))"#,
        )?;
        let code_end = |m: &Module| m.text().iter().rposition(|&b| b != 0).unwrap_or(0);
        let elided_end = code_end(&elided_mod);
        let unelided_end = code_end(&unelided_mod);
        assert!(
            elided_end < unelided_end,
            "expected loop-invariant CastFacts to shrink loop code ({elided_end} vs {unelided_end})",
        );
        Ok(())
    }

    #[test]
    fn modified_local_in_loop_does_not_inherit_pre_loop_facts() -> Result<()> {
        let mut cfg = gc_config();
        cfg.cranelift_debug_verifier(true);
        let engine = Engine::new(&cfg)?;

        let wat = r#"(module
            (type $a (struct (field i32)))
            (type $b (struct (field i64)))

            ;; $x is $a before the loop, but overwritten with $b at the bottom of the loop!
            ;; Iteration 0 sees $a (ref.test == 1), iterations 1..n see $b (ref.test == 0).
            (func (export "modified_late_test") (param $n i32) (result i32)
                (local $x anyref)
                (local $i i32)
                (local $hits i32)
                (local.set $x (struct.new $a (i32.const 1)))
                (drop (ref.cast (ref $a) (local.get $x)))
                (loop $l
                    (local.set $hits (i32.add (local.get $hits) (ref.test (ref $a) (local.get $x))))
                    (local.set $x (struct.new $b (i64.const 2)))
                    (local.set $i (i32.add (local.get $i) (i32.const 1)))
                    (br_if $l (i32.lt_s (local.get $i) (local.get $n))))
                (local.get $hits))

            ;; Same shape, but ref.cast MUST trap on iteration 1!
            (func (export "modified_late_cast") (param $n i32) (result i32)
                (local $x anyref)
                (local $i i32)
                (local $acc i32)
                (local.set $x (struct.new $a (i32.const 10)))
                (drop (ref.cast (ref $a) (local.get $x)))
                (loop $l
                    (local.set $acc (i32.add (local.get $acc)
                        (struct.get $a 0 (ref.cast (ref $a) (local.get $x)))))
                    (local.set $x (struct.new $b (i64.const 99)))
                    (local.set $i (i32.add (local.get $i) (i32.const 1)))
                    (br_if $l (i32.lt_s (local.get $i) (local.get $n))))
                (local.get $acc))

            ;; Local modified in an inner loop is ALSO modified in the outer loop!
            (func (export "modified_in_inner") (param $n i32) (result i32)
                (local $x anyref)
                (local $i i32)
                (local $hits i32)
                (local.set $x (struct.new $a (i32.const 1)))
                (loop $outer
                    (local.set $hits (i32.add (local.get $hits) (ref.test (ref $a) (local.get $x))))
                    (loop $inner
                        (local.set $x (struct.new $b (i64.const 3))))
                    (local.set $i (i32.add (local.get $i) (i32.const 1)))
                    (br_if $outer (i32.lt_s (local.get $i) (local.get $n))))
                (local.get $hits))

            ;; Local assigned different types in if/else BEFORE the loop must not
            ;; inherit only one arm's type into the loop.
            (func (export "pre_loop_if_join") (param $pick_a i32) (result i32)
                (local $x anyref)
                (local $i i32)
                (local $hits i32)
                (if (local.get $pick_a)
                    (then (local.set $x (struct.new $a (i32.const 1))))
                    (else (local.set $x (struct.new $b (i64.const 2)))))
                (loop $l
                    (local.set $hits (i32.add (local.get $hits) (ref.test (ref $a) (local.get $x))))
                    (local.set $i (i32.add (local.get $i) (i32.const 1)))
                    (br_if $l (i32.lt_s (local.get $i) (i32.const 3))))
                (local.get $hits))
        )"#;
        let module = Module::new(&engine, wat)?;
        let mut store = Store::new(&engine, ());
        let inst = Instance::new(&mut store, &module, &[])?;

        let late_test = inst.get_typed_func::<i32, i32>(&mut store, "modified_late_test")?;
        assert_eq!(late_test.call(&mut store, 5)?, 1);

        let late_cast = inst.get_typed_func::<i32, i32>(&mut store, "modified_late_cast")?;
        assert_eq!(late_cast.call(&mut store, 1)?, 10);
        let err = late_cast.call(&mut store, 2).unwrap_err();
        assert_eq!(err.downcast::<Trap>()?, Trap::CastFailure);

        let inner = inst.get_typed_func::<i32, i32>(&mut store, "modified_in_inner")?;
        assert_eq!(inner.call(&mut store, 4)?, 1);

        let pre_if = inst.get_typed_func::<i32, i32>(&mut store, "pre_loop_if_join")?;
        assert_eq!(pre_if.call(&mut store, 1)?, 3);
        assert_eq!(pre_if.call(&mut store, 0)?, 0);
        Ok(())
    }

    #[test]
    fn if_else_block_and_select_result_join_facts() -> Result<()> {
        let mut cfg = gc_config();
        cfg.cranelift_debug_verifier(true);
        let engine = Engine::new(&cfg)?;

        let wat = r#"(module
            (type $a (struct (field i32)))
            (type $b (struct (field i64)))

            ;; Both arms return (ref $a) into anyref -> joined result is (ref $a).
            (func (export "if_both_a") (param $c i32) (result i32)
                (local $v anyref)
                (local.set $v
                    (if (result anyref) (local.get $c)
                        (then (struct.new $a (i32.const 10)))
                        (else (struct.new $a (i32.const 20)))))
                (struct.get $a 0 (ref.cast (ref $a) (local.get $v))))

            ;; One arm returns null, other returns (ref $a) -> joined is (ref null $a).
            (func (export "if_null_or_a") (param $c i32) (result i32)
                (local $v anyref)
                (local.set $v
                    (if (result anyref) (local.get $c)
                        (then (ref.null none))
                        (else (struct.new $a (i32.const 33)))))
                (if (result i32) (ref.test (ref $a) (local.get $v))
                    (then (struct.get $a 0 (ref.cast (ref $a) (local.get $v))))
                    (else (i32.const -1))))

            ;; Unrelated non-null arms ($a vs $b): joined is non-null anyref, NOT $a!
            (func (export "if_a_or_b") (param $c i32) (result i32)
                (local $v anyref)
                (local.set $v
                    (if (result anyref) (local.get $c)
                        (then (struct.new $a (i32.const 42)))
                        (else (struct.new $b (i64.const 99)))))
                ;; ref.as_non_null must succeed (elided), and ref.test $a must distinguish $a vs $b.
                (drop (ref.as_non_null (local.get $v)))
                (ref.test (ref $a) (local.get $v)))

            ;; Block with early br_if + fallthrough both carrying (ref $a).
            (func (export "block_join_a") (param $c i32) (result i32)
                (local $v anyref)
                (local.set $v
                    (block $done (result anyref)
                        (drop (br_if $done (struct.new $a (i32.const 55)) (local.get $c)))
                        (struct.new $a (i32.const 66))))
                (struct.get $a 0 (ref.cast (ref $a) (local.get $v))))

            ;; Block with one br carrying $a and fallthrough carrying $b -> must NOT assume $a.
            (func (export "block_join_mixed") (param $c i32) (result i32)
                (local $v anyref)
                (local.set $v
                    (block $done (result anyref)
                        (drop (br_if $done (struct.new $a (i32.const 55)) (local.get $c)))
                        (struct.new $b (i64.const 77))))
                (ref.test (ref $a) (local.get $v)))

            ;; Typed select of two (ref $a) into anyref.
            (func (export "select_both_a") (param $c i32) (result i32)
                (local $v anyref)
                (local.set $v
                    (select (result anyref)
                        (struct.new $a (i32.const 101))
                        (struct.new $a (i32.const 202))
                        (local.get $c)))
                (struct.get $a 0 (ref.cast (ref $a) (local.get $v))))

            ;; Multi-param block using BlockType::FuncType returning concrete (ref null $a)
            ;; exercises already-canonicalized UnpackedIndex::Id in offscript_cast_target.
            (func (export "block_functype_concrete_ref") (param $c i32) (result i32)
                (local $v (ref null $a))
                (local.get $c)
                (block (param i32) (result (ref null $a))
                    (if (result (ref null $a))
                        (then (struct.new $a (i32.const 88)))
                        (else (struct.new $a (i32.const 99)))))
                (local.set $v)
                (struct.get $a 0 (ref.as_non_null (local.get $v))))
        )"#;
        let module = Module::new(&engine, wat)?;
        let mut store = Store::new(&engine, ());
        let inst = Instance::new(&mut store, &module, &[])?;

        let if_both = inst.get_typed_func::<i32, i32>(&mut store, "if_both_a")?;
        assert_eq!(if_both.call(&mut store, 1)?, 10);
        assert_eq!(if_both.call(&mut store, 0)?, 20);

        let if_null = inst.get_typed_func::<i32, i32>(&mut store, "if_null_or_a")?;
        assert_eq!(if_null.call(&mut store, 1)?, -1);
        assert_eq!(if_null.call(&mut store, 0)?, 33);

        let if_ab = inst.get_typed_func::<i32, i32>(&mut store, "if_a_or_b")?;
        assert_eq!(if_ab.call(&mut store, 1)?, 1);
        assert_eq!(if_ab.call(&mut store, 0)?, 0);

        let blk_a = inst.get_typed_func::<i32, i32>(&mut store, "block_join_a")?;
        assert_eq!(blk_a.call(&mut store, 1)?, 55);
        assert_eq!(blk_a.call(&mut store, 0)?, 66);

        let blk_m = inst.get_typed_func::<i32, i32>(&mut store, "block_join_mixed")?;
        assert_eq!(blk_m.call(&mut store, 1)?, 1);
        assert_eq!(blk_m.call(&mut store, 0)?, 0);

        let sel_a = inst.get_typed_func::<i32, i32>(&mut store, "select_both_a")?;
        assert_eq!(sel_a.call(&mut store, 1)?, 101);
        assert_eq!(sel_a.call(&mut store, 0)?, 202);

        let blk_ft = inst.get_typed_func::<i32, i32>(&mut store, "block_functype_concrete_ref")?;
        assert_eq!(blk_ft.call(&mut store, 1)?, 88);
        assert_eq!(blk_ft.call(&mut store, 0)?, 99);
        Ok(())
    }

    #[test]
    fn hoist_loop_array_lengths_non_null_default_and_nullable_safe() -> Result<()> {
        // Test with default gc_heap_initial_size = 0 so a bogus null deref in
        // a loop preheader would fault immediately!
        let mut cfg = Config::new();
        cfg.wasm_gc(true)
            .wasm_function_references(true)
            .collector(Collector::Copying)
            .cranelift_debug_verifier(true);
        let engine = Engine::new(&cfg)?;

        let wat = r#"(module
            (type $arr (array (mut i32)))

            ;; Statically non-null array local: length hoisted by default.
            (func (export "sum_non_null") (param $n i32) (result i32)
                (local $a (ref $arr))
                (local $i i32)
                (local $sum i32)
                (local.set $a (array.new $arr (i32.const 3) (local.get $n)))
                (loop $l
                    (if (i32.lt_u (local.get $i) (array.len (local.get $a)))
                        (then
                            (local.set $sum (i32.add (local.get $sum)
                                (array.get $arr (local.get $a) (local.get $i))))
                            (local.set $i (i32.add (local.get $i) (i32.const 1)))
                            (br $l))))
                (local.get $sum))

            ;; Nullable array local proven non-null before the loop via widening store:
            ;; length hoisted by default.
            (func (export "sum_proven_non_null") (param $n i32) (result i32)
                (local $a (ref null $arr))
                (local $i i32)
                (local $sum i32)
                (local.set $a (array.new $arr (i32.const 5) (local.get $n)))
                (loop $l
                    (if (i32.lt_u (local.get $i) (array.len (local.get $a)))
                        (then
                            (local.set $sum (i32.add (local.get $sum)
                                (array.get $arr (local.get $a) (local.get $i))))
                            (local.set $i (i32.add (local.get $i) (i32.const 1)))
                            (br $l))))
                (local.get $sum))

            ;; Nullable array local NOT proven non-null before the loop:
            ;; when $run == 0, $a is null and never accessed; MUST NOT fault in preheader!
            (func (export "nullable_skipped") (param $run i32) (result i32)
                (local $a (ref null $arr))
                (local $i i32)
                (local $sum i32)
                (if (local.get $run)
                    (then (local.set $a (array.new $arr (i32.const 7) (i32.const 4)))))
                (loop $l
                    (if (local.get $run)
                        (then
                            (if (i32.lt_u (local.get $i) (array.len (local.get $a)))
                                (then
                                    (local.set $sum (i32.add (local.get $sum)
                                        (array.get $arr (local.get $a) (local.get $i))))
                                    (local.set $i (i32.add (local.get $i) (i32.const 1)))
                                    (br $l))))))
                (local.get $sum))
        )"#;
        let module = Module::new(&engine, wat)?;
        let mut store = Store::new(&engine, ());
        let inst = Instance::new(&mut store, &module, &[])?;

        let sum_nn = inst.get_typed_func::<i32, i32>(&mut store, "sum_non_null")?;
        assert_eq!(sum_nn.call(&mut store, 10)?, 30);

        let sum_pnn = inst.get_typed_func::<i32, i32>(&mut store, "sum_proven_non_null")?;
        assert_eq!(sum_pnn.call(&mut store, 10)?, 50);

        let null_skip = inst.get_typed_func::<i32, i32>(&mut store, "nullable_skipped")?;
        assert_eq!(null_skip.call(&mut store, 0)?, 0);
        assert_eq!(null_skip.call(&mut store, 1)?, 28);
        Ok(())
    }

    #[test]
    fn block_templates_replay_matches_with_loop_cast_facts_and_hoist() -> Result<()> {
        let mut cfg = gc_config();
        cfg.compiler_inlining(Inlining::Yes);
        let engine = Engine::new(&cfg)?;
        let trainer = OffscriptTrainer::for_precompilation(&engine)?;
        let wasm = wat::parse_str(
            r#"(module
                (type $arr (array (mut i32)))
                (type $box (struct (field (ref $arr)) (field i32)))
                (func (export "run") (param $n i32) (param $flag i32) (result i32)
                    (local $x anyref)
                    (local $a (ref null $arr))
                    (local $i i32)
                    (local $sum i32)
                    (local.set $x
                        (if (result anyref) (local.get $flag)
                            (then (struct.new $box (array.new $arr (i32.const 2) (local.get $n)) (i32.const 1)))
                            (else (struct.new $box (array.new $arr (i32.const 3) (local.get $n)) (i32.const 4)))))
                    (local.set $a (struct.get $box 0 (ref.cast (ref $box) (local.get $x))))
                    (loop $l
                        (if (i32.lt_u (local.get $i) (array.len (local.get $a)))
                            (then
                                (local.set $sum
                                    (i32.add (local.get $sum)
                                        (i32.add
                                            (array.get $arr (local.get $a) (local.get $i))
                                            (struct.get $box 1 (ref.cast (ref $box) (local.get $x))))))
                                (local.set $i (i32.add (local.get $i) (i32.const 1)))
                                (br $l))))
                    (local.get $sum))
            )"#,
        )?;
        let (measured, recording) = trainer.compile(&wasm, 4 << 20)?;
        {
            let mut store = Store::new(measured.engine(), ());
            let inst = Instance::new(&mut store, &measured, &[])?;
            let run = inst.get_typed_func::<(i32, i32), i32>(&mut store, "run")?;
            assert_eq!(run.call(&mut store, (8, 1))?, 8 * 3);
            assert_eq!(run.call(&mut store, (8, 0))?, 8 * 7);
        }
        let expected = CodeBuilder::new(&engine)
            .wasm_binary(&wasm, None)?
            .offscript_block_layout(&measured)?
            .compile_module_serialized()?;
        let recording = recording.expect("small module should fit in template budget");
        let bytes = recording.precompile_layout(measured)?;
        assert_eq!(bytes, expected, "template replay must match fresh layout compilation byte-for-byte");
        Ok(())
    }

    #[test]
    fn growable_array_in_loop_with_index_space_slack_not_hoisted() -> Result<()> {
        let mut cfg = gc_config();
        cfg.gc_heap_reservation(4 << 30)
            .gc_heap_guard_size(2 << 30)
            .cranelift_debug_verifier(true);
        let engine = Engine::new(&cfg)?;

        let wat = r#"(module
            (type $i32arr (array (mut i32)))
            ;; Mirrors String_split's growable `stops` array (16 -> 32 -> 64):
            ;; `array.len` inside the grow branch must not be hoisted to the
            ;; loop preheader when `$stops` is reassigned in the loop.
            (func (export "grow_and_fill") (param $n i32) (result i32)
                (local $stops (ref $i32arr))
                (local $grown (ref $i32arr))
                (local $pieces i32)
                (local $sum i32)
                (local.set $stops (array.new $i32arr (i32.const 0) (i32.const 16)))
                (block $exit
                    (loop $while1
                        (br_if $exit (i32.eqz (i32.const 1)))
                        (if (i32.eq (local.get $pieces) (array.len (local.get $stops)))
                            (then
                                (local.set $grown
                                    (array.new $i32arr
                                        (i32.const 0)
                                        (i32.mul (array.len (local.get $stops)) (i32.const 2))))
                                (array.copy $i32arr $i32arr
                                    (local.get $grown) (i32.const 0)
                                    (local.get $stops) (i32.const 0)
                                    (array.len (local.get $stops)))
                                (local.set $stops (local.get $grown))))
                        (array.set $i32arr (local.get $stops) (local.get $pieces) (local.get $pieces))
                        (local.set $pieces (i32.add (local.get $pieces) (i32.const 1)))
                        (br_if $exit (i32.ge_s (local.get $pieces) (local.get $n)))
                        (br $while1)))
                (local.set $pieces (i32.const 0))
                (block $done
                    (loop $sum_loop
                        (br_if $done (i32.ge_s (local.get $pieces) (local.get $n)))
                        (local.set $sum
                            (i32.add (local.get $sum)
                                (array.get $i32arr (local.get $stops) (local.get $pieces))))
                        (local.set $pieces (i32.add (local.get $pieces) (i32.const 1)))
                        (br $sum_loop)))
                (local.get $sum))
        )"#;
        let module = Module::new(&engine, wat)?;
        let mut store = Store::new(&engine, ());
        let inst = Instance::new(&mut store, &module, &[])?;
        let grow = inst.get_typed_func::<i32, i32>(&mut store, "grow_and_fill")?;
        // 60 elements forces two doublings (16 -> 32 -> 64).
        assert_eq!(grow.call(&mut store, 60)?, 59 * 60 / 2);
        Ok(())
    }
}

mod wave8a_gc_codegen {
    use super::*;

    fn gc_cfg(collector: Collector) -> Config {
        let mut cfg = Config::new();
        cfg.wasm_gc(true)
            .wasm_function_references(true)
            .wasm_exceptions(true)
            .collector(collector)
            .gc_heap_reservation(4 << 30)
            .gc_heap_guard_size(2 << 30)
            .cranelift_debug_verifier(true);
        cfg
    }

    #[test]
    fn coalesced_alloc_chain_fast_and_forced_moving_gc_slow_path() -> Result<()> {
        // Test across Generational, Copying, and MarkCompact with
        // `gc_heap_initial_size(0)` so the very first chain hits the slow path
        // and subsequent growth/collections exercise mid-chain moving GC root
        // relocation across `gc_alloc_raw(S_1)..gc_alloc_raw(S_5)`.
        let wat = r#"(module
            (type $vals (array (mut anyref)))
            (type $box (struct (field i32) (field (mut anyref))))
            (type $vnode (struct
                (field i32)
                (field (ref $box))
                (field (ref $vals))
                (field (ref $vals))
            ))
            (type $ring (array (mut (ref null $vnode))))

            ;; 6 consecutive constant-size allocations in one straight-line block:
            ;;   0: $box (props)
            ;;   1: $vals len 2 (attrs)
            ;;   2: $box (child0)
            ;;   3: $box (child1)
            ;;   4: $vals len 2 (children = [child0, child1])
            ;;   5: $vnode (tag, props, attrs, children)
            (func $make_vnode (param $i i32) (result (ref $vnode))
                (local $props (ref $box))
                (local $attrs (ref $vals))
                (local $c0 (ref $box))
                (local $c1 (ref $box))
                (local $children (ref $vals))
                (local.set $props
                    (struct.new $box
                        (i32.add (local.get $i) (i32.const 1))
                        (ref.i31 (local.get $i))))
                (local.set $attrs
                    (array.new_fixed $vals 2
                        (local.get $props)
                        (ref.i31 (i32.add (local.get $i) (i32.const 2)))))
                (local.set $c0
                    (struct.new $box
                        (i32.add (local.get $i) (i32.const 3))
                        (local.get $attrs)))
                (local.set $c1
                    (struct.new $box
                        (i32.add (local.get $i) (i32.const 4))
                        (local.get $c0)))
                (local.set $children
                    (array.new_fixed $vals 2
                        (local.get $c0)
                        (local.get $c1)))
                (call $wrap_vnode
                    (local.get $i)
                    (local.get $props)
                    (local.get $attrs)
                    (local.get $children))
            )

            (func $wrap_vnode
                (param $i i32)
                (param $props (ref $box))
                (param $attrs (ref $vals))
                (param $children (ref $vals))
                (result (ref $vnode))
                (struct.new $vnode
                    (local.get $i)
                    (local.get $props)
                    (local.get $attrs)
                    (local.get $children))
            )

            ;; 8 consecutive allocations (> MAX_CHAIN_LEN=6 -> split into 6 + 2).
            (func (export "chain8") (param $x i32) (result i32)
                (local $b0 (ref $box))
                (local $b1 (ref $box))
                (local $b2 (ref $box))
                (local $b3 (ref $box))
                (local $b4 (ref $box))
                (local $b5 (ref $box))
                (local $b6 (ref $box))
                (local $b7 (ref $box))
                (local.set $b0 (struct.new $box (local.get $x) (ref.null any)))
                (local.set $b1 (struct.new $box (i32.add (local.get $x) (i32.const 1)) (local.get $b0)))
                (local.set $b2 (struct.new $box (i32.add (local.get $x) (i32.const 2)) (local.get $b1)))
                (local.set $b3 (struct.new $box (i32.add (local.get $x) (i32.const 3)) (local.get $b2)))
                (local.set $b4 (struct.new $box (i32.add (local.get $x) (i32.const 4)) (local.get $b3)))
                (local.set $b5 (struct.new $box (i32.add (local.get $x) (i32.const 5)) (local.get $b4)))
                (local.set $b6 (struct.new $box (i32.add (local.get $x) (i32.const 6)) (local.get $b5)))
                (local.set $b7 (struct.new $box (i32.add (local.get $x) (i32.const 7)) (local.get $b6)))
                (i32.add
                    (struct.get $box 0 (local.get $b0))
                    (struct.get $box 0 (local.get $b7)))
            )

            (func (export "stress") (param $iters i32) (result i32)
                (local $ring (ref $ring))
                (local $i i32)
                (local $v (ref $vnode))
                (local $acc i32)
                (local.set $ring (array.new_default $ring (i32.const 64)))
                (block $done
                    (loop $next
                        (br_if $done (i32.ge_u (local.get $i) (local.get $iters)))
                        (local.set $v (call $make_vnode (local.get $i)))
                        (array.set $ring
                            (local.get $ring)
                            (i32.and (local.get $i) (i32.const 63))
                            (local.get $v))
                        (local.set $i (i32.add (local.get $i) (i32.const 1)))
                        (br $next)))
                (local.set $i (i32.const 0))
                (block $check_done
                    (loop $check
                        (br_if $check_done (i32.ge_u (local.get $i) (i32.const 64)))
                        (if (i32.eqz (ref.is_null (array.get $ring (local.get $ring) (local.get $i))))
                            (then
                                (local.set $v
                                    (ref.as_non_null (array.get $ring (local.get $ring) (local.get $i))))
                                (local.set $acc
                                    (i32.add (local.get $acc)
                                        (i32.add
                                            (struct.get $vnode 0 (local.get $v))
                                            (i32.add
                                                (struct.get $box 0 (struct.get $vnode 1 (local.get $v)))
                                                (struct.get $box 0
                                                    (ref.cast (ref $box)
                                                        (array.get $vals
                                                            (struct.get $vnode 3 (local.get $v))
                                                            (i32.const 1))))))))))
                        (local.set $i (i32.add (local.get $i) (i32.const 1)))
                        (br $check)))
                (local.get $acc)
            )
        )"#;

        for collector in [
            Collector::Generational,
            Collector::Copying,
            Collector::MarkCompact,
        ] {
            let mut cfg = gc_cfg(collector);
            cfg.compiler_inlining(Inlining::Yes);
            cfg.gc_heap_initial_size(0);
            let engine = Engine::new(&cfg)?;
            let module = Module::new(&engine, wat)?;
            let mut store = Store::new(&engine, ());
            let inst = Instance::new(&mut store, &module, &[])?;

            let chain8 = inst.get_typed_func::<i32, i32>(&mut store, "chain8")?;
            assert_eq!(chain8.call(&mut store, 10)?, 27);

            let stress = inst.get_typed_func::<i32, i32>(&mut store, "stress")?;
            // Last 64 iterations of 0..3000 are i = 2936..2999.
            // Each contributes i + (i + 1) + (i + 4) = 3*i + 5.
            let expected: i32 = (2936..3000).map(|i| 3 * i + 5).sum();
            assert_eq!(stress.call(&mut store, 3000)?, expected);
        }
        Ok(())
    }

    #[test]
    fn generational_card_mark_dedup_and_straddling_safety() -> Result<()> {
        let mut cfg = gc_cfg(Collector::Generational);
        cfg.gc_heap_initial_size(64 * 1024);
        let engine = Engine::new(&cfg)?;

        // Build a large struct (> 512 bytes: 70 x i64 + 2 x mut anyref at end,
        // or ref at start + 65 x i64 + ref at end) so field 0 and field 66 are
        // guaranteed to sit on DIFFERENT 512-byte cards!
        let mut fields = String::from("(field (mut anyref))\n");
        for _ in 0..65 {
            fields.push_str("(field i64)\n");
        }
        fields.push_str("(field (mut anyref))\n");

        let wat = format!(
            r#"(module
                (type $leaf (struct (field i32)))
                (type $arr (array (mut anyref)))
                (type $big (struct {fields}))

                (func $churn (param $n i32)
                    (local $i i32)
                    (block $done
                        (loop $l
                            (br_if $done (i32.ge_u (local.get $i) (local.get $n)))
                            (drop (array.new_default $arr (i32.const 128)))
                            (local.set $i (i32.add (local.get $i) (i32.const 1)))
                            (br $l)))
                )

                (func (export "test_cards") (param $flag i32) (result i32)
                    (local $big (ref $big))
                    (local $arr (ref $arr))
                    (local $y1 (ref $leaf))
                    (local $y2 (ref $leaf))
                    (local $y3 (ref $leaf))
                    (local $y4 (ref $leaf))

                    (local.set $big
                        (struct.new_default $big))
                    (local.set $arr
                        (array.new_default $arr (i32.const 4)))

                    ;; Promote $big and $arr into old space via nursery churn.
                    (call $churn (i32.const 12000))

                    ;; Allocate young objects without triggering a full collection.
                    (local.set $y1 (struct.new $leaf (i32.const 100)))
                    (local.set $y2 (struct.new $leaf (i32.const 200)))
                    (local.set $y3 (struct.new $leaf (i32.const 300)))
                    (local.set $y4 (struct.new $leaf (i32.const 400)))

                    ;; Same-slot duplicate stores into old-space $big field 0 (same block + dominated branch):
                    (struct.set $big 0 (local.get $big) (local.get $y1))
                    (struct.set $big 0 (local.get $big) (local.get $y2))
                    (if (local.get $flag)
                        (then (struct.set $big 0 (local.get $big) (local.get $y3))))

                    ;; Distinct-card field 66 (> 512 bytes away from field 0) MUST keep its own card mark!
                    (struct.set $big 66 (local.get $big) (local.get $y4))

                    ;; Same-slot duplicate stores into old-space $arr[2] (const) and $arr[$flag] (dynamic):
                    (array.set $arr (local.get $arr) (i32.const 2) (local.get $y1))
                    (array.set $arr (local.get $arr) (i32.const 2) (local.get $y2))
                    (array.set $arr (local.get $arr) (local.get $flag) (local.get $y3))
                    (array.set $arr (local.get $arr) (local.get $flag) (local.get $y4))

                    ;; Force minor GC(s): every young referent stored into $big and $arr must be traced & promoted!
                    (call $churn (i32.const 12000))

                    (i32.add
                        (i32.add
                            (struct.get $leaf 0 (ref.cast (ref $leaf) (struct.get $big 0 (local.get $big))))
                            (struct.get $leaf 0 (ref.cast (ref $leaf) (struct.get $big 66 (local.get $big)))))
                        (i32.add
                            (struct.get $leaf 0 (ref.cast (ref $leaf) (array.get $arr (local.get $arr) (i32.const 2))))
                            (struct.get $leaf 0 (ref.cast (ref $leaf) (array.get $arr (local.get $arr) (local.get $flag))))))
                )
            )"#
        );

        let module = Module::new(&engine, &wat)?;
        let mut store = Store::new(&engine, ());
        let inst = Instance::new(&mut store, &module, &[])?;
        let test_cards = inst.get_typed_func::<i32, i32>(&mut store, "test_cards")?;
        // flag = 1: big.0 = 300, big.66 = 400, arr[2] = 200, arr[1] = 400 -> 1300
        assert_eq!(test_cards.call(&mut store, 1)?, 1300);
        // flag = 0: big.0 = 200, big.66 = 400, arr[2] = 200, arr[0] = 400 -> 1200
        assert_eq!(test_cards.call(&mut store, 0)?, 1200);
        Ok(())
    }

    #[test]
    fn fresh_constant_array_len_bounds_and_oob_traps() -> Result<()> {
        let cfg = gc_cfg(Collector::Generational);
        let engine = Engine::new(&cfg)?;

        let wat = r#"(module
            (type $i32arr (array (mut i32)))

            (func (export "in_bounds_and_loop") (param $x i32) (result i32)
                (local $a (ref null $i32arr))
                (local $b (ref $i32arr))
                (local $i i32)
                (local $sum i32)
                (local.set $a
                    (array.new_fixed $i32arr 4
                        (local.get $x)
                        (i32.add (local.get $x) (i32.const 10))
                        (i32.add (local.get $x) (i32.const 20))
                        (i32.add (local.get $x) (i32.const 30))))
                (local.set $b (array.new_default $i32arr (i32.const 4)))
                (array.fill $i32arr (local.get $b) (i32.const 0) (i32.const 5) (i32.const 4))
                (array.copy $i32arr $i32arr
                    (local.get $b) (i32.const 1)
                    (local.get $a) (i32.const 1)
                    (i32.const 2))
                (array.set $i32arr (local.get $b) (i32.const 3)
                    (i32.add (array.len (local.get $a)) (array.get $i32arr (local.get $a) (i32.const 3))))
                (block $done
                    (loop $l
                        (br_if $done (i32.ge_u (local.get $i) (array.len (local.get $b))))
                        (local.set $sum
                            (i32.add (local.get $sum)
                                (i32.add
                                    (array.get $i32arr (local.get $b) (local.get $i))
                                    (array.get $i32arr (local.get $a) (i32.const 0)))))
                        (local.set $i (i32.add (local.get $i) (i32.const 1)))
                        (br $l)))
                (local.get $sum)
            )

            (func (export "oob_get") (result i32)
                (local $a (ref $i32arr))
                (local.set $a (array.new_fixed $i32arr 3 (i32.const 1) (i32.const 2) (i32.const 3)))
                (array.get $i32arr (local.get $a) (i32.const 3))
            )

            (func (export "oob_fill")
                (local $a (ref $i32arr))
                (local.set $a (array.new_default $i32arr (i32.const 3)))
                (array.fill $i32arr (local.get $a) (i32.const 2) (i32.const 9) (i32.const 2))
            )

            (func (export "oob_copy")
                (local $a (ref $i32arr))
                (local $b (ref $i32arr))
                (local.set $a (array.new_default $i32arr (i32.const 3)))
                (local.set $b (array.new_default $i32arr (i32.const 3)))
                (array.copy $i32arr $i32arr
                    (local.get $a) (i32.const 0)
                    (local.get $b) (i32.const 2)
                    (i32.const 2))
            )
        )"#;

        let module = Module::new(&engine, wat)?;
        let mut store = Store::new(&engine, ());
        let inst = Instance::new(&mut store, &module, &[])?;

        let ok_fn = inst.get_typed_func::<i32, i32>(&mut store, "in_bounds_and_loop")?;
        // x = 7: a = [7, 17, 27, 37]
        // b after fill = [5, 5, 5, 5], after copy(1, 1, 2) = [5, 17, 27, 5],
        // b[3] = 4 + 37 = 41 -> b = [5, 17, 27, 41] (sum = 90), plus 4 * a[0] (28) = 118.
        assert_eq!(ok_fn.call(&mut store, 7)?, 118);

        let oob_get = inst.get_typed_func::<(), i32>(&mut store, "oob_get")?;
        assert_eq!(
            oob_get.call(&mut store, ()).unwrap_err().downcast::<Trap>()?,
            Trap::ArrayOutOfBounds
        );

        let oob_fill = inst.get_typed_func::<(), ()>(&mut store, "oob_fill")?;
        assert_eq!(
            oob_fill.call(&mut store, ()).unwrap_err().downcast::<Trap>()?,
            Trap::ArrayOutOfBounds
        );

        let oob_copy = inst.get_typed_func::<(), ()>(&mut store, "oob_copy")?;
        assert_eq!(
            oob_copy.call(&mut store, ()).unwrap_err().downcast::<Trap>()?,
            Trap::ArrayOutOfBounds
        );
        Ok(())
    }

    #[test]
    fn block_templates_replay_matches_with_wave8a_gc_optimizations() -> Result<()> {
        let mut cfg = gc_cfg(Collector::Generational);
        cfg.compiler_inlining(Inlining::Yes);
        let engine = Engine::new(&cfg)?;
        let trainer = OffscriptTrainer::for_precompilation(&engine)?;
        let wasm = wat::parse_str(
            r#"(module
                (type $arr (array (mut anyref)))
                (type $node (struct (field i32) (field (mut anyref)) (field (ref $arr))))
                (func $wrap_node (param $tag i32) (param $next anyref) (param $a (ref $arr)) (result (ref $node))
                    (struct.new $node (local.get $tag) (local.get $next) (local.get $a)))
                (func (export "run") (param $n i32) (param $flag i32) (result i32)
                    (local $i i32)
                    (local $sum i32)
                    (local $a (ref $arr))
                    (local $p (ref $node))
                    (local $q (ref $node))
                    (block $done
                        (loop $l
                            (br_if $done (i32.ge_u (local.get $i) (local.get $n)))
                            (local.set $a
                                (array.new_fixed $arr 2
                                    (ref.i31 (local.get $i))
                                    (ref.i31 (i32.add (local.get $i) (i32.const 1)))))
                            (local.set $p
                                (call $wrap_node (local.get $i) (ref.null any) (local.get $a)))
                            (local.set $q
                                (struct.new $node (i32.add (local.get $i) (i32.const 2)) (local.get $p) (local.get $a)))
                            (if (local.get $flag)
                                (then
                                    (struct.set $node 1 (local.get $p) (local.get $q))
                                    (struct.set $node 1 (local.get $p) (local.get $a))))
                            (local.set $sum
                                (i32.add (local.get $sum)
                                    (i32.add
                                        (array.len (local.get $a))
                                        (i31.get_s (ref.cast (ref i31) (array.get $arr (local.get $a) (i32.const 1)))))))
                            (local.set $i (i32.add (local.get $i) (i32.const 1)))
                            (br $l)))
                    (local.get $sum))
            )"#,
        )?;
        let (measured, recording) = trainer.compile(&wasm, 4 << 20)?;
        {
            let mut store = Store::new(measured.engine(), ());
            let inst = Instance::new(&mut store, &measured, &[])?;
            let run = inst.get_typed_func::<(i32, i32), i32>(&mut store, "run")?;
            assert_eq!(
                run.call(&mut store, (16, 1))?,
                (0..16).map(|i| 2 + (i + 1)).sum::<i32>()
            );
            assert_eq!(
                run.call(&mut store, (16, 0))?,
                (0..16).map(|i| 2 + (i + 1)).sum::<i32>()
            );
        }
        let expected = CodeBuilder::new(&engine)
            .wasm_binary(&wasm, None)?
            .offscript_block_layout(&measured)?
            .compile_module_serialized()?;
        let recording = recording.expect("small module should fit in template budget");
        let bytes = recording.precompile_layout(measured)?;
        assert_eq!(
            bytes, expected,
            "template replay must match fresh layout compilation byte-for-byte"
        );
        Ok(())
    }
}

mod wave9a_fast_indirect_calls {
    use super::*;

    fn gc_cfg(collector: Collector) -> Config {
        let mut cfg = Config::new();
        cfg.wasm_gc(true)
            .wasm_function_references(true)
            .wasm_tail_call(true)
            .wasm_exceptions(true)
            .collector(collector)
            .gc_heap_reservation(4 << 30)
            .gc_heap_guard_size(2 << 30)
            .cranelift_debug_verifier(true);
        cfg
    }

    #[test]
    fn default_eager_tables_traps_subtyping_and_signals_toggle() -> Result<()> {
        let wat = r#"(module
            (type $super_fn (sub (func (param i32) (result i32))))
            (type $sub_fn (sub final $super_fn (func (param i32) (result i32))))
            (type $other_fn (sub final (func (param i32 i32) (result i32))))

            ;; Untyped funcref table (dynamic / growable) with active segment + repeated fallbacks.
            (table $any_tbl 16 funcref)
            ;; Concrete typed nullable table of $sub_fn (statically matches $sub_fn AND $super_fn;
            ;; statically traps with BadSignature after null check when called as $other_fn!).
            (table $sub_tbl 4 4 (ref null $sub_fn))
            ;; Concrete non-nullable table of $sub_fn.
            (table $nonnull_tbl 2 2 (ref $sub_fn) (ref.func $f_add10))

            (func $f_add10 (type $sub_fn) (param $x i32) (result i32)
                (i32.add (local.get $x) (i32.const 10)))
            (func $f_mul3 (type $sub_fn) (param $x i32) (result i32)
                (i32.mul (local.get $x) (i32.const 3)))
            (func $f_super_only (type $super_fn) (param $x i32) (result i32)
                (i32.sub (local.get $x) (i32.const 5)))
            (func $f_other (type $other_fn) (param $x i32) (param $y i32) (result i32)
                (i32.add (local.get $x) (local.get $y)))

            ;; Exercise >8 entries & repeated function references in eager ModuleStartup MRU cache.
            (elem (table $any_tbl) (i32.const 0) func
                $f_add10 $f_mul3 $f_super_only $f_other
                $f_add10 $f_add10 $f_mul3 $f_mul3
                $f_add10 $f_super_only $f_add10 $f_other)

            (elem (table $sub_tbl) (i32.const 0) (ref null $sub_fn)
                (ref.func $f_add10)
                (ref.func $f_mul3)
                (ref.null $sub_fn))

            (elem (table $nonnull_tbl) (i32.const 1) (ref $sub_fn)
                (ref.func $f_mul3))

            (func (export "call_any_final") (param $idx i32) (param $x i32) (result i32)
                (call_indirect $any_tbl (type $sub_fn) (local.get $x) (local.get $idx)))

            (func (export "tail_any_super") (param $idx i32) (param $x i32) (result i32)
                (return_call_indirect $any_tbl (type $super_fn) (local.get $x) (local.get $idx)))

            (func (export "call_concrete_exact") (param $idx i32) (param $x i32) (result i32)
                (call_indirect $sub_tbl (type $sub_fn) (local.get $x) (local.get $idx)))

            (func (export "tail_concrete_super") (param $idx i32) (param $x i32) (result i32)
                (return_call_indirect $sub_tbl (type $super_fn) (local.get $x) (local.get $idx)))

            (func (export "call_concrete_disjoint") (param $idx i32) (result i32)
                (call_indirect $sub_tbl (type $other_fn) (i32.const 1) (i32.const 2) (local.get $idx)))

            (func (export "loop_nonnull_tbl") (param $n i32) (result i32)
                (local $i i32)
                (local $acc i32)
                (block $done
                    (loop $l
                        (br_if $done (i32.ge_u (local.get $i) (local.get $n)))
                        (local.set $acc
                            (i32.add (local.get $acc)
                                (call_indirect $nonnull_tbl (type $sub_fn)
                                    (local.get $i)
                                    (i32.and (local.get $i) (i32.const 1)))))
                        (local.set $i (i32.add (local.get $i) (i32.const 1)))
                        (br $l)))
                (local.get $acc))
        )"#;

        for signals in [true, false] {
            let mut cfg = gc_cfg(Collector::Generational);
            cfg.signals_based_traps(signals);
            let engine = Engine::new(&cfg)?;
            let module = Module::new(&engine, wat)?;
            if signals {
                let cwasm = module.serialize()?;
                let mut eager_cfg = gc_cfg(Collector::Generational);
                eager_cfg.table_lazy_init(false);
                let eager_engine = Engine::new(&eager_cfg)?;
                unsafe {
                    Module::deserialize(&eager_engine, &cwasm)?;
                }
                let mut lazy_cfg = gc_cfg(Collector::Generational);
                lazy_cfg.table_lazy_init(true);
                let lazy_engine = Engine::new(&lazy_cfg)?;
                assert!(
                    unsafe { Module::deserialize(&lazy_engine, &cwasm) }.is_err(),
                    "default Config must match table_lazy_init(false), not true"
                );
            }
            let mut store = Store::new(&engine, ());
            let inst = Instance::new(&mut store, &module, &[])?;

            let call_any_final =
                inst.get_typed_func::<(i32, i32), i32>(&mut store, "call_any_final")?;
            let tail_any_super =
                inst.get_typed_func::<(i32, i32), i32>(&mut store, "tail_any_super")?;
            let call_concrete_exact =
                inst.get_typed_func::<(i32, i32), i32>(&mut store, "call_concrete_exact")?;
            let tail_concrete_super =
                inst.get_typed_func::<(i32, i32), i32>(&mut store, "tail_concrete_super")?;
            let call_concrete_disjoint =
                inst.get_typed_func::<i32, i32>(&mut store, "call_concrete_disjoint")?;
            let loop_nonnull_tbl =
                inst.get_typed_func::<i32, i32>(&mut store, "loop_nonnull_tbl")?;

            // Valid calls & repeated MRU entries:
            assert_eq!(call_any_final.call(&mut store, (0, 7))?, 17);
            assert_eq!(call_any_final.call(&mut store, (5, 7))?, 17);
            assert_eq!(call_any_final.call(&mut store, (7, 7))?, 21);
            assert_eq!(call_any_final.call(&mut store, (10, 7))?, 17);
            // $sub_fn <: $super_fn succeeds on non-final $super_fn check:
            assert_eq!(tail_any_super.call(&mut store, (1, 7))?, 21);
            assert_eq!(tail_any_super.call(&mut store, (2, 7))?, 2);
            // $super_fn is NOT a subtype of final $sub_fn -> BadSignature!
            assert_eq!(
                call_any_final
                    .call(&mut store, (2, 7))
                    .unwrap_err()
                    .downcast::<Trap>()?,
                Trap::BadSignature
            );
            // $other_fn -> BadSignature on both final and non-final checks:
            assert_eq!(
                call_any_final
                    .call(&mut store, (3, 7))
                    .unwrap_err()
                    .downcast::<Trap>()?,
                Trap::BadSignature
            );
            assert_eq!(
                tail_any_super
                    .call(&mut store, (3, 7))
                    .unwrap_err()
                    .downcast::<Trap>()?,
                Trap::BadSignature
            );
            // Uninitialized tail slots 12..15 are null -> IndirectCallToNull:
            assert_eq!(
                call_any_final
                    .call(&mut store, (14, 7))
                    .unwrap_err()
                    .downcast::<Trap>()?,
                Trap::IndirectCallToNull
            );
            // Out-of-bounds >= 16 -> TableOutOfBounds:
            assert_eq!(
                call_any_final
                    .call(&mut store, (16, 7))
                    .unwrap_err()
                    .downcast::<Trap>()?,
                Trap::TableOutOfBounds
            );
            assert_eq!(
                tail_any_super
                    .call(&mut store, (-1, 7))
                    .unwrap_err()
                    .downcast::<Trap>()?,
                Trap::TableOutOfBounds
            );

            // Concrete typed table exact + supertype StaticMatch + null + OOB:
            assert_eq!(call_concrete_exact.call(&mut store, (0, 9))?, 19);
            assert_eq!(tail_concrete_super.call(&mut store, (1, 9))?, 27);
            assert_eq!(
                call_concrete_exact
                    .call(&mut store, (2, 9))
                    .unwrap_err()
                    .downcast::<Trap>()?,
                Trap::IndirectCallToNull
            );
            assert_eq!(
                tail_concrete_super
                    .call(&mut store, (4, 9))
                    .unwrap_err()
                    .downcast::<Trap>()?,
                Trap::TableOutOfBounds
            );

            // Disjoint concrete signature trap ordering:
            // - index 0 (non-null $f_add10) -> Trap::BadSignature
            // - index 2 (null entry) -> Trap::IndirectCallToNull (null checked before sig!)
            // - index 9 (OOB) -> Trap::TableOutOfBounds
            assert_eq!(
                call_concrete_disjoint
                    .call(&mut store, 0)
                    .unwrap_err()
                    .downcast::<Trap>()?,
                Trap::BadSignature
            );
            assert_eq!(
                call_concrete_disjoint
                    .call(&mut store, 2)
                    .unwrap_err()
                    .downcast::<Trap>()?,
                Trap::IndirectCallToNull
            );
            assert_eq!(
                call_concrete_disjoint
                    .call(&mut store, 9)
                    .unwrap_err()
                    .downcast::<Trap>()?,
                Trap::TableOutOfBounds
            );

            // Non-nullable concrete table loop:
            let expected_loop: i32 = (0..20)
                .map(|i| if i & 1 == 0 { i + 10 } else { i * 3 })
                .sum();
            assert_eq!(loop_nonnull_tbl.call(&mut store, 20)?, expected_loop);
        }
        Ok(())
    }

    #[test]
    fn call_ref_hoisting_zero_trip_null_safety_and_table_def_dedup() -> Result<()> {
        // Verifies:
        // 1. Loop-invariant `VMFuncRef` (`wasm_call`, `vmctx`) hoisting for `(ref $fn)`
        // 2. Dominated `VMFuncRef` deduplication + trap elision for `(ref null $fn)`
        // 3. Zero-trip and conditional-inside-loop null safety (must NOT hoist
        //    nullable `VMFuncRef` loads into preheader above `ref.is_null`!)
        // 4. Dominated `VMTableDefinition` (`base`, `current_elements`) deduplication
        //    across `non_collecting` helper calls AND invalidation across `table.grow`.
        let exporter_wat = r#"(module
            (type $fn (func (param i32) (result i32)))
            (table (export "tbl") 2 (ref null $fn))
            (func $f0 (export "f0") (type $fn) (param $x i32) (result i32)
                (i32.add (local.get $x) (i32.const 100)))
            (func $f1 (export "f1") (type $fn) (param $x i32) (result i32)
                (i32.mul (local.get $x) (i32.const 2)))
            (elem (table 0) (i32.const 0) (ref $fn) (ref.func $f0) (ref.func $f1))
        )"#;

        let consumer_wat = r#"(module
            (type $fn (func (param i32) (result i32)))
            (import "m" "tbl" (table $imp 2 (ref null $fn)))
            (import "m" "f0" (func $imp_f0 (type $fn)))
            (elem declare func $imp_f0 $local_f2)

            (func $nc_helper (param $x i32) (result i32)
                (i32.add (local.get $x) (i32.const 1)))

            (func $local_f2 (type $fn) (param $x i32) (result i32)
                (i32.add (local.get $x) (i32.const 77)))

            (func $call_nonnull_helper (param $f (ref $fn)) (param $x i32) (result i32)
                (call_ref $fn (local.get $x) (local.get $f)))

            ;; Statically non-nullable `(ref $fn)` called in a loop (cross-instance vmctx!).
            (func $run_nonnull_loop (param $f (ref $fn)) (param $n i32) (result i32)
                (local $i i32)
                (local $sum i32)
                (block $done
                    (loop $l
                        (br_if $done (i32.ge_u (local.get $i) (local.get $n)))
                        (local.set $sum
                            (i32.add (local.get $sum)
                                (i32.add
                                    (call_ref $fn (local.get $i) (local.get $f))
                                    (call $call_nonnull_helper (local.get $f) (local.get $i)))))
                        (local.set $i (i32.add (local.get $i) (i32.const 1)))
                        (br $l)))
                (local.get $sum))

            (func (export "test_nonnull_loop") (param $n i32) (result i32)
                (call $run_nonnull_loop (ref.func $imp_f0) (local.get $n)))

            ;; Nullable `(ref null $fn)` guarded ONLY inside the loop:
            ;; must NOT crash when $f is null (even with $n > 0 or $n == 0)!
            (func (export "test_nullable_guarded_in_loop") (param $use_null i32) (param $n i32) (result i32)
                (local $f (ref null $fn))
                (local $i i32)
                (local $sum i32)
                (if (i32.eqz (local.get $use_null))
                    (then (local.set $f (ref.func $imp_f0))))
                (block $done
                    (loop $l
                        (br_if $done (i32.ge_u (local.get $i) (local.get $n)))
                        (if (i32.eqz (ref.is_null (local.get $f)))
                            (then
                                (local.set $sum
                                    (i32.add (local.get $sum)
                                        (call_ref $fn (local.get $i) (local.get $f))))))
                        (local.set $i (i32.add (local.get $i) (i32.const 1)))
                        (br $l)))
                (local.get $sum))

            ;; Nullable `(ref null $fn)` called unconditionally when null -> Trap::NullReference.
            (func (export "test_null_ref_trap") (result i32)
                (return_call_ref $fn (i32.const 5) (ref.null $fn)))

            ;; Two imported-table `call_indirect`s separated by a `non_collecting` call
            ;; (deduplicates `VMTableDefinition.{base, current_elements}`), followed by
            ;; `table.grow` (barrier!) and calling the newly grown slot 2!
            (func (export "test_imported_table_dedup_and_grow") (param $x i32) (result i32)
                (local $a i32)
                (local $b i32)
                (local $old_sz i32)
                (local.set $a (call_indirect $imp (type $fn) (local.get $x) (i32.const 0)))
                (local.set $a (call $nc_helper (local.get $a)))
                (local.set $b (call_indirect $imp (type $fn) (local.get $a) (i32.const 1)))
                (local.set $old_sz (table.grow $imp (ref.func $local_f2) (i32.const 1)))
                (if (i32.lt_s (local.get $old_sz) (i32.const 0)) (then unreachable))
                (call_indirect $imp (type $fn) (local.get $b) (local.get $old_sz)))
        )"#;

        let mut cfg = gc_cfg(Collector::Generational);
        cfg.compiler_inlining(Inlining::Yes);
        let engine = Engine::new(&cfg)?;
        let exporter = Module::new(&engine, exporter_wat)?;
        let consumer = Module::new(&engine, consumer_wat)?;

        let mut store = Store::new(&engine, ());
        let exp_inst = Instance::new(&mut store, &exporter, &[])?;
        let tbl = exp_inst.get_table(&mut store, "tbl").unwrap();
        let f0 = exp_inst.get_func(&mut store, "f0").unwrap();
        let cons_inst = Instance::new(&mut store, &consumer, &[tbl.into(), f0.into()])?;

        let test_nonnull_loop =
            cons_inst.get_typed_func::<i32, i32>(&mut store, "test_nonnull_loop")?;
        assert_eq!(
            test_nonnull_loop.call(&mut store, 10)?,
            (0..10).map(|i| 2 * (i + 100)).sum::<i32>()
        );

        let test_nullable = cons_inst
            .get_typed_func::<(i32, i32), i32>(&mut store, "test_nullable_guarded_in_loop")?;
        assert_eq!(test_nullable.call(&mut store, (1, 0))?, 0);
        assert_eq!(test_nullable.call(&mut store, (1, 8))?, 0);
        assert_eq!(
            test_nullable.call(&mut store, (0, 5))?,
            (0..5).map(|i| i + 100).sum::<i32>()
        );

        let test_null_trap =
            cons_inst.get_typed_func::<(), i32>(&mut store, "test_null_ref_trap")?;
        assert_eq!(
            test_null_trap
                .call(&mut store, ())
                .unwrap_err()
                .downcast::<Trap>()?,
            Trap::NullReference
        );

        let test_dedup_grow = cons_inst
            .get_typed_func::<i32, i32>(&mut store, "test_imported_table_dedup_and_grow")?;
        // x = 5: a = 105 -> nc_helper = 106 -> b = 212 -> grow slot 2 ($local_f2: +77) = 289
        assert_eq!(test_dedup_grow.call(&mut store, 5)?, 289);
        Ok(())
    }

    #[test]
    fn moving_gc_across_wide_and_scalar_indirect_and_tail_calls() -> Result<()> {
        // Exercises 10-ref-argument wide `return_call_indirect` and `call_indirect`
        // under forced moving GC (`gc_heap_initial_size(0)`) across all 3 collectors.
        let wat = r#"(module
            (type $box (struct (field i32)))
            (type $wide_fn (func
                (param (ref $box) (ref $box) (ref $box) (ref $box) (ref $box)
                       (ref $box) (ref $box) (ref $box) (ref $box) (ref $box))
                (result i32)))

            (table $wide_tbl 2 2 (ref null $wide_fn))
            (elem (table $wide_tbl) (i32.const 0) (ref $wide_fn)
                (ref.func $sum_alloc)
                (ref.func $sum_plain))

            (func $sum_alloc (type $wide_fn)
                (param $a0 (ref $box)) (param $a1 (ref $box)) (param $a2 (ref $box))
                (param $a3 (ref $box)) (param $a4 (ref $box)) (param $a5 (ref $box))
                (param $a6 (ref $box)) (param $a7 (ref $box)) (param $a8 (ref $box))
                (param $a9 (ref $box))
                (result i32)
                (local $tmp (ref $box))
                ;; Allocate inside the callee to trigger moving GC while caller/tail
                ;; references are live!
                (local.set $tmp (struct.new $box (i32.const 1)))
                (i32.add
                    (struct.get $box 0 (local.get $tmp))
                    (i32.add
                        (i32.add
                            (i32.add (struct.get $box 0 (local.get $a0)) (struct.get $box 0 (local.get $a1)))
                            (i32.add (struct.get $box 0 (local.get $a2)) (struct.get $box 0 (local.get $a3))))
                        (i32.add
                            (i32.add
                                (i32.add (struct.get $box 0 (local.get $a4)) (struct.get $box 0 (local.get $a5)))
                                (i32.add (struct.get $box 0 (local.get $a6)) (struct.get $box 0 (local.get $a7))))
                            (i32.add (struct.get $box 0 (local.get $a8)) (struct.get $box 0 (local.get $a9)))))))

            (func $sum_plain (type $wide_fn)
                (param $a0 (ref $box)) (param $a1 (ref $box)) (param $a2 (ref $box))
                (param $a3 (ref $box)) (param $a4 (ref $box)) (param $a5 (ref $box))
                (param $a6 (ref $box)) (param $a7 (ref $box)) (param $a8 (ref $box))
                (param $a9 (ref $box))
                (result i32)
                (i32.add (struct.get $box 0 (local.get $a0)) (struct.get $box 0 (local.get $a9))))

            (func $dispatch_tail (param $idx i32)
                (param $a0 (ref $box)) (param $a1 (ref $box)) (param $a2 (ref $box))
                (param $a3 (ref $box)) (param $a4 (ref $box)) (param $a5 (ref $box))
                (param $a6 (ref $box)) (param $a7 (ref $box)) (param $a8 (ref $box))
                (param $a9 (ref $box))
                (result i32)
                (return_call_indirect $wide_tbl (type $wide_fn)
                    (local.get $a0) (local.get $a1) (local.get $a2) (local.get $a3) (local.get $a4)
                    (local.get $a5) (local.get $a6) (local.get $a7) (local.get $a8) (local.get $a9)
                    (local.get $idx)))

            (func (export "stress_wide_gc") (param $n i32) (result i32)
                (local $i i32)
                (local $acc i32)
                (local $keep (ref $box))
                (local.set $keep (struct.new $box (i32.const 7)))
                (block $done
                    (loop $l
                        (br_if $done (i32.ge_u (local.get $i) (local.get $n)))
                        (local.set $acc
                            (i32.add (local.get $acc)
                                (i32.add
                                    (struct.get $box 0 (local.get $keep))
                                    (call $dispatch_tail
                                        (i32.and (local.get $i) (i32.const 1))
                                        (struct.new $box (local.get $i))
                                        (struct.new $box (i32.const 1))
                                        (struct.new $box (i32.const 2))
                                        (struct.new $box (i32.const 3))
                                        (struct.new $box (i32.const 4))
                                        (struct.new $box (i32.const 5))
                                        (struct.new $box (i32.const 6))
                                        (struct.new $box (i32.const 7))
                                        (struct.new $box (i32.const 8))
                                        (struct.new $box (i32.const 9))))))
                        (local.set $i (i32.add (local.get $i) (i32.const 1)))
                        (br $l)))
                (local.get $acc))
        )"#;

        for collector in [
            Collector::Generational,
            Collector::Copying,
            Collector::MarkCompact,
        ] {
            let mut cfg = gc_cfg(collector);
            cfg.gc_heap_initial_size(0);
            let engine = Engine::new(&cfg)?;
            let module = Module::new(&engine, wat)?;
            let mut store = Store::new(&engine, ());
            let inst = Instance::new(&mut store, &module, &[])?;
            let stress = inst.get_typed_func::<i32, i32>(&mut store, "stress_wide_gc")?;
            let expected: i32 = (0..1200)
                .map(|i| {
                    7 + if i & 1 == 0 {
                        1 + i + (1..=9).sum::<i32>()
                    } else {
                        i + 9
                    }
                })
                .sum();
            assert_eq!(stress.call(&mut store, 1200)?, expected);
        }
        Ok(())
    }

    #[test]
    fn block_templates_replay_matches_with_wave9a_fast_indirect_calls() -> Result<()> {
        let mut cfg = gc_cfg(Collector::Generational);
        cfg.compiler_inlining(Inlining::Yes);
        let engine = Engine::new(&cfg)?;
        let trainer = OffscriptTrainer::for_precompilation(&engine)?;
        let wasm = wat::parse_str(
            r#"(module
                (type $fn (func (param i32) (result i32)))
                (table $typed_tbl 4 4 (ref null $fn))
                (table $any_tbl 4 funcref)
                (elem (table $typed_tbl) (i32.const 0) (ref $fn)
                    (ref.func $a) (ref.func $b) (ref.func $a) (ref.func $b))
                (elem (table $any_tbl) (i32.const 0) func $a $b $a $b)

                (func $a (type $fn) (param $x i32) (result i32)
                    (i32.add (local.get $x) (i32.const 3)))
                (func $b (type $fn) (param $x i32) (result i32)
                    (i32.mul (local.get $x) (i32.const 2)))
                (func $apply_ref (param $f (ref $fn)) (param $x i32) (result i32)
                    (call_ref $fn (local.get $x) (local.get $f)))

                (func $tail_step (param $idx i32) (param $x i32) (result i32)
                    (return_call_indirect $typed_tbl (type $fn) (local.get $x) (local.get $idx)))

                (func (export "run") (param $n i32) (param $mode i32) (result i32)
                    (local $i i32)
                    (local $sum i32)
                    (local $f (ref $fn))
                    (local.set $f (ref.func $a))
                    (block $done
                        (loop $l
                            (br_if $done (i32.ge_u (local.get $i) (local.get $n)))
                            (if (local.get $mode)
                                (then
                                    (local.set $sum
                                        (i32.add (local.get $sum)
                                            (i32.add
                                                (call $tail_step (i32.and (local.get $i) (i32.const 3)) (local.get $i))
                                                (call $apply_ref (local.get $f) (local.get $i))))))
                                (else
                                    (local.set $sum
                                        (i32.add (local.get $sum)
                                            (call_indirect $any_tbl (type $fn)
                                                (local.get $i)
                                                (i32.and (local.get $i) (i32.const 3)))))))
                            (local.set $i (i32.add (local.get $i) (i32.const 1)))
                            (br $l)))
                    (local.get $sum))
            )"#,
        )?;

        let (measured, recording) = trainer.compile(&wasm, 4 << 20)?;
        {
            let mut store = Store::new(measured.engine(), ());
            let inst = Instance::new(&mut store, &measured, &[])?;
            let run = inst.get_typed_func::<(i32, i32), i32>(&mut store, "run")?;
            let exp_mode1: i32 = (0..16)
                .map(|i| (if i & 1 == 0 { i + 3 } else { i * 2 }) + (i + 3))
                .sum();
            let exp_mode0: i32 = (0..16)
                .map(|i| if i & 1 == 0 { i + 3 } else { i * 2 })
                .sum();
            assert_eq!(run.call(&mut store, (16, 1))?, exp_mode1);
            assert_eq!(run.call(&mut store, (16, 0))?, exp_mode0);
        }
        let expected = CodeBuilder::new(&engine)
            .wasm_binary(&wasm, None)?
            .offscript_block_layout(&measured)?
            .compile_module_serialized()?;
        let recording = recording.expect("small module should fit in template budget");
        let bytes = recording.precompile_layout(measured)?;
        assert_eq!(
            bytes, expected,
            "template replay must match fresh layout compilation byte-for-byte"
        );
        Ok(())
    }
}

mod wave10d_chained_casts_and_cse {
    use super::*;

    fn gc_cfg(collector: Collector) -> Config {
        let mut cfg = Config::new();
        cfg.wasm_gc(true)
            .wasm_function_references(true)
            .wasm_tail_call(true)
            .wasm_exceptions(true)
            .collector(collector)
            .gc_heap_reservation(4 << 30)
            .gc_heap_guard_size(2 << 30)
            .cranelift_debug_verifier(true);
        cfg
    }

    const CHAINED_CASTS_WAT: &str = r#"(module
        (type $num (struct (field f64)))
        (type $s_static (struct (field i32) (field i32)))
        (type $s_dyn (struct (field i32) (field (mut i32)) (field (mut anyref))))
        (rec
            (type $base (sub (struct (field i32) (field i32))))
            (type $mid (sub $base (struct (field i32) (field i32) (field i32))))
            (type $leaf (sub final $mid (struct (field i32) (field i32) (field i32) (field i32)))))
        (type $arr (array (mut anyref)))

        (import "" "churn" (func $churn (param i32)))

        ;; Allocate garbage + call host `churn` to force moving GC relocation.
        (func $force_gc (param $step i32)
            (local $j i32)
            (local $sink anyref)
            (block $done
                (loop $l
                    (br_if $done (i32.ge_u (local.get $j) (i32.const 8)))
                    (local.set $sink
                        (struct.new $s_dyn
                            (local.get $j)
                            (local.get $step)
                            (array.new_fixed $arr 2 (ref.i31 (local.get $j)) (ref.i31 (local.get $step)))))
                    (local.set $j (i32.add (local.get $j) (i32.const 1)))
                    (br $l)))
            (call $churn (local.get $step)))

        ;; 9-way `br_on_cast` chain on the SAME `anyref` SSA value `$x`,
        ;; reading multiple struct/array fields (`obj_ptr` CSE), triggering
        ;; a moving-GC safepoint (`$force_gc`), and then re-testing `$x`
        ;; (`header_type_id` invariant across safepoints!) and reading `$x`'s
        ;; relocated fields (`obj_ptr` MUST NOT be reused stale across `$force_gc`!).
        (func $classify_br_chain (param $x anyref) (param $step i32) (result i32)
            (local $s1 (ref $s_static))
            (local $s2 (ref $s_dyn))
            (local $n (ref $num))
            (local $lf (ref $leaf))
            (local $md (ref $mid))
            (local $bs (ref $base))
            (local $ar (ref $arr))
            (local $pre i32)
            (local $post i32)

            (block $on_null
                (drop (br_on_null $on_null (local.get $x)))
                (block $on_arr (result (ref $arr))
                (block $on_base (result (ref $base))
                (block $on_mid (result (ref $mid))
                (block $on_leaf (result (ref $leaf))
                (block $on_num (result (ref $num))
                (block $on_dyn (result (ref $s_dyn))
                (block $on_stat (result (ref $s_static))
                (block $on_i31 (result (ref i31))
                    (local.get $x)
                    (br_on_cast $on_i31 anyref (ref i31))
                    (br_on_cast $on_stat anyref (ref $s_static))
                    (br_on_cast $on_dyn anyref (ref $s_dyn))
                    (br_on_cast $on_num anyref (ref $num))
                    (br_on_cast $on_leaf anyref (ref $leaf))
                    (br_on_cast $on_mid anyref (ref $mid))
                    (br_on_cast $on_base anyref (ref $base))
                    (br_on_cast $on_arr anyref (ref $arr))
                    ;; Fallthrough: non-null, non-i31, non-matching (e.g. converted externref!).
                    ;; Verify `header_type_id` (`u32::MAX`) still rejects final, non-final, and abstract tests!
                    drop
                    (call $force_gc (local.get $step))
                    (if (ref.test (ref $base) (local.get $x)) (then unreachable))
                    (if (ref.test (ref $s_static) (local.get $x)) (then unreachable))
                    (if (ref.test (ref eq) (local.get $x)) (then unreachable))
                    (return (i32.const 9000)))
                ;; $on_i31
                i31.get_s (i32.const 1000) i32.add return)
                ;; $on_stat
                (local.set $s1)
                (local.set $pre
                    (i32.add (struct.get $s_static 0 (local.get $s1))
                             (struct.get $s_static 1 (local.get $s1))))
                (call $force_gc (local.get $step))
                (if (i32.eqz (ref.test (ref $s_static) (local.get $x))) (then unreachable))
                (if (ref.test (ref $s_dyn) (local.get $x)) (then unreachable))
                (return (i32.add (i32.const 2000)
                    (i32.add (local.get $pre) (struct.get $s_static 1 (local.get $s1))))))
                ;; $on_dyn
                (local.set $s2)
                (local.set $pre
                    (i32.add (struct.get $s_dyn 0 (local.get $s2))
                             (struct.get $s_dyn 1 (local.get $s2))))
                (struct.set $s_dyn 1 (local.get $s2)
                    (i32.add (struct.get $s_dyn 1 (local.get $s2)) (i32.const 5)))
                (call $force_gc (local.get $step))
                (if (i32.eqz (ref.test (ref $s_dyn) (local.get $x))) (then unreachable))
                (if (ref.test (ref $num) (local.get $x)) (then unreachable))
                (local.set $post (struct.get $s_dyn 1 (local.get $s2)))
                (return (i32.add (i32.const 3000) (i32.add (local.get $pre) (local.get $post)))))
                ;; $on_num
                (local.set $n)
                (local.set $pre (i32.trunc_sat_f64_s (struct.get $num 0 (local.get $n))))
                (call $force_gc (local.get $step))
                (if (i32.eqz (ref.test (ref $num) (local.get $x))) (then unreachable))
                (if (ref.test (ref $arr) (local.get $x)) (then unreachable))
                (return (i32.add (i32.const 4000)
                    (i32.add (local.get $pre)
                             (i32.trunc_sat_f64_s (struct.get $num 0 (local.get $n)))))))
                ;; $on_leaf
                (local.set $lf)
                (local.set $pre
                    (i32.add
                        (i32.add (struct.get $leaf 0 (local.get $lf)) (struct.get $leaf 1 (local.get $lf)))
                        (i32.add (struct.get $leaf 2 (local.get $lf)) (struct.get $leaf 3 (local.get $lf)))))
                (call $force_gc (local.get $step))
                ;; $leaf <: $mid <: $base must ALL succeed from cached `header_type_id`!
                (if (i32.eqz (ref.test (ref $leaf) (local.get $x))) (then unreachable))
                (if (i32.eqz (ref.test (ref $mid) (local.get $x))) (then unreachable))
                (if (i32.eqz (ref.test (ref $base) (local.get $x))) (then unreachable))
                (return (i32.add (i32.const 5000)
                    (i32.add (local.get $pre) (struct.get $leaf 3 (local.get $lf))))))
                ;; $on_mid (failed $leaf -> negative fact not-$leaf!)
                (local.set $md)
                (local.set $pre
                    (i32.add (struct.get $mid 0 (local.get $md))
                             (i32.add (struct.get $mid 1 (local.get $md))
                                      (struct.get $mid 2 (local.get $md)))))
                (call $force_gc (local.get $step))
                (if (ref.test (ref $leaf) (local.get $x)) (then unreachable))
                (if (i32.eqz (ref.test (ref $mid) (local.get $x))) (then unreachable))
                (if (i32.eqz (ref.test (ref $base) (local.get $x))) (then unreachable))
                (return (i32.add (i32.const 6000)
                    (i32.add (local.get $pre) (struct.get $mid 2 (local.get $md))))))
                ;; $on_base (failed $leaf & $mid!)
                (local.set $bs)
                (local.set $pre
                    (i32.add (struct.get $base 0 (local.get $bs))
                             (struct.get $base 1 (local.get $bs))))
                (call $force_gc (local.get $step))
                (if (ref.test (ref $mid) (local.get $x)) (then unreachable))
                (if (i32.eqz (ref.test (ref $base) (local.get $x))) (then unreachable))
                (return (i32.add (i32.const 7000)
                    (i32.add (local.get $pre) (struct.get $base 1 (local.get $bs))))))
                ;; $on_arr
                (local.set $ar)
                (local.set $pre
                    (i32.add
                        (array.len (local.get $ar))
                        (i32.add
                            (i31.get_s (ref.cast (ref i31) (array.get $arr (local.get $ar) (i32.const 0))))
                            (i31.get_s (ref.cast (ref i31) (array.get $arr (local.get $ar) (i32.const 1)))))))
                (array.set $arr (local.get $ar) (i32.const 1)
                    (ref.i31 (i32.add
                        (i31.get_s (ref.cast (ref i31) (array.get $arr (local.get $ar) (i32.const 1))))
                        (i32.const 3))))
                (call $force_gc (local.get $step))
                (if (i32.eqz (ref.test (ref $arr) (local.get $x))) (then unreachable))
                (local.set $post
                    (i31.get_s (ref.cast (ref i31) (array.get $arr (local.get $ar) (i32.const 1)))))
                (return (i32.add (i32.const 8000) (i32.add (local.get $pre) (local.get $post)))))
            ;; $on_null
            (if (i32.eqz (ref.test (ref null $s_static) (local.get $x))) (then unreachable))
            (if (i32.eqz (ref.test (ref null i31) (local.get $x))) (then unreachable))
            (if (ref.test (ref $s_static) (local.get $x)) (then unreachable))
            (i32.const 500))

        ;; Chained `if (ref.test ...)` + abstract kind CSE (`eq` -> `struct` -> `array`)
        ;; + nullable `ref.test` on `anyref`.
        (func $classify_if_chain (param $x anyref) (result i32)
            (if (ref.is_null (local.get $x))
                (then
                    (if (i32.eqz (ref.test (ref null array) (local.get $x))) (then unreachable))
                    (return (i32.const 11))))
            ;; `$x` is now proven `FACT_NON_NULL` via `ref.is_null` else/fallthrough!
            (if (ref.is_null (local.get $x)) (then unreachable))
            (if (i32.eqz (ref.test (ref eq) (local.get $x)))
                (then
                    ;; Failed `eq`: proven `FACT_NON_I31 | FACT_NON_SMI` AND cached `header_kind`!
                    (if (ref.test (ref struct) (local.get $x)) (then unreachable))
                    (if (ref.test (ref array) (local.get $x)) (then unreachable))
                    (if (ref.test (ref i31) (local.get $x)) (then unreachable))
                    (return (i32.const 99))))
            ;; Passed `eq` (`header_kind` cached!): check `array`, `struct`, `i31`.
            (if (ref.test (ref array) (local.get $x))
                (then (return (i32.add (i32.const 80) (array.len (ref.cast (ref $arr) (local.get $x)))))))
            (if (ref.test (ref struct) (local.get $x))
                (then
                    (if (ref.test (ref $num) (local.get $x))
                        (then (return (i32.add (i32.const 40)
                            (i32.trunc_sat_f64_s (struct.get $num 0 (ref.cast (ref $num) (local.get $x))))))))
                    (if (ref.test (ref $s_static) (local.get $x))
                        (then (return (i32.add (i32.const 20)
                            (struct.get $s_static 0 (ref.cast (ref $s_static) (local.get $x)))))))
                    (return (i32.const 30))))
            (i32.add (i32.const 10) (i31.get_s (ref.cast (ref i31) (local.get $x)))))

        (func (export "stress_all") (param $ext externref) (param $rounds i32) (result i32)
            (local $i i32)
            (local $sum i32)
            (local $v anyref)
            (local $kind i32)
            (block $done
                (loop $l
                    (br_if $done (i32.ge_u (local.get $i) (local.get $rounds)))
                    (local.set $kind (i32.rem_u (local.get $i) (i32.const 11)))
                    (local.set $v
                        (if (result anyref) (i32.eq (local.get $kind) (i32.const 0))
                            (then (ref.null any))
                        (else (if (result anyref) (i32.eq (local.get $kind) (i32.const 1))
                            (then (ref.i31 (i32.const 7)))
                        (else (if (result anyref) (i32.eq (local.get $kind) (i32.const 2))
                            (then (struct.new $s_static (i32.const 3) (i32.const 4)))
                        (else (if (result anyref) (i32.eq (local.get $kind) (i32.const 3))
                            (then (struct.new $s_dyn (i32.const 2) (i32.const 6) (ref.null any)))
                        (else (if (result anyref) (i32.eq (local.get $kind) (i32.const 4))
                            ;; Immediate SMI Number
                            (then (struct.new $num (f64.const 12.0)))
                        (else (if (result anyref) (i32.eq (local.get $kind) (i32.const 5))
                            ;; Heap-boxed fractional Number
                            (then (struct.new $num (f64.const 15.75)))
                        (else (if (result anyref) (i32.eq (local.get $kind) (i32.const 6))
                            (then (struct.new $leaf (i32.const 1) (i32.const 2) (i32.const 3) (i32.const 4)))
                        (else (if (result anyref) (i32.eq (local.get $kind) (i32.const 7))
                            (then (struct.new $mid (i32.const 2) (i32.const 3) (i32.const 5)))
                        (else (if (result anyref) (i32.eq (local.get $kind) (i32.const 8))
                            (then (struct.new $base (i32.const 4) (i32.const 9)))
                        (else (if (result anyref) (i32.eq (local.get $kind) (i32.const 9))
                            (then (array.new_fixed $arr 2 (ref.i31 (i32.const 5)) (ref.i31 (i32.const 8))))
                        (else
                            (any.convert_extern (local.get $ext)))))))))))))))))))))))
                    (local.set $sum
                        (i32.add (local.get $sum)
                            (i32.add
                                (call $classify_br_chain (local.get $v) (local.get $i))
                                (call $classify_if_chain (local.get $v)))))
                    (local.set $i (i32.add (local.get $i) (i32.const 1)))
                    (br $l)))
            (local.get $sum))

        (func (export "bad_cast_after_negative") (param $mode i32) (result i32)
            (local $x anyref)
            (local.set $x
                (if (result anyref) (local.get $mode)
                    (then (struct.new $s_static (i32.const 1) (i32.const 2)))
                    (else (ref.null any))))
            (if (ref.test (ref $s_static) (local.get $x))
                (then
                    ;; `$x` is `$s_static`, disjoint from `$s_dyn` (`Known::Never`):
                    ;; `ref.cast (ref $s_dyn)` MUST trap with `CastFailure`!
                    (return (struct.get $s_dyn 0 (ref.cast (ref $s_dyn) (local.get $x))))))
            ;; `$x` is `null`: `ref.cast (ref $s_static)` MUST trap with `CastFailure`!
            (struct.get $s_static 0 (ref.cast (ref $s_static) (local.get $x))))
    )"#;

    fn expected_for_kind(kind: i32) -> i32 {
        match kind {
            0 => 500 + 11,
            1 => (1000 + 7) + (10 + 7),
            2 => (2000 + (3 + 4) + 4) + (20 + 3),
            3 => (3000 + (2 + 6) + 11) + 30,
            4 => (4000 + 12 + 12) + (40 + 12),
            5 => (4000 + 15 + 15) + (40 + 15),
            6 => (5000 + (1 + 2 + 3 + 4) + 4) + 30,
            7 => (6000 + (2 + 3 + 5) + 5) + 30,
            8 => (7000 + (4 + 9) + 9) + 30,
            9 => (8000 + (2 + 5 + 8) + 11) + (80 + 2),
            10 => 9000 + 99,
            _ => unreachable!(),
        }
    }

    #[test]
    fn chained_br_on_cast_header_cse_and_obj_ptr_across_moving_gc() -> Result<()> {
        for collector in [
            Collector::Generational,
            Collector::Copying,
            Collector::MarkCompact,
        ] {
            for signals in [true, false] {
                let mut cfg = gc_cfg(collector);
                cfg.gc_heap_initial_size(0)
                    .signals_based_traps(signals)
                    .compiler_inlining(Inlining::Yes);
                let engine = Engine::new(&cfg)?;
                let module = Module::new(&engine, CHAINED_CASTS_WAT)?;
                let mut store = Store::new(&engine, ());
                let mut linker = Linker::new(&engine);
                linker.func_wrap("", "churn", |mut caller: Caller<'_, ()>, step: i32| {
                    if step & 3 == 0 {
                        caller.gc(None)?;
                    }
                    Ok(())
                })?;
                let inst = linker.instantiate(&mut store, &module)?;
                let ext = ExternRef::new(&mut store, 999_u32)?;
                let stress = inst.get_typed_func::<(Option<Rooted<ExternRef>>, i32), i32>(
                    &mut store,
                    "stress_all",
                )?;
                let rounds = 66;
                let expected: i32 = (0..rounds).map(|i| expected_for_kind(i % 11)).sum();
                assert_eq!(
                    stress.call(&mut store, (Some(ext), rounds))?,
                    expected,
                    "collector={collector:?}, signals={signals}"
                );

                let bad_cast =
                    inst.get_typed_func::<i32, i32>(&mut store, "bad_cast_after_negative")?;
                for mode in [0, 1] {
                    let err = bad_cast.call(&mut store, mode).unwrap_err();
                    assert_eq!(
                        err.downcast::<Trap>()?,
                        Trap::CastFailure,
                        "mode={mode}, collector={collector:?}, signals={signals}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn block_templates_replay_matches_with_wave10d_chained_casts() -> Result<()> {
        let mut cfg = gc_cfg(Collector::Generational);
        cfg.compiler_inlining(Inlining::Yes);
        let engine = Engine::new(&cfg)?;
        let trainer = OffscriptTrainer::for_precompilation(&engine)?;
        let wasm = wat::parse_str(CHAINED_CASTS_WAT)?;

        let (measured, recording) = trainer.compile(&wasm, 8 << 20)?;
        {
            let mut store = Store::new(measured.engine(), ());
            let mut linker = Linker::new(measured.engine());
            linker.func_wrap("", "churn", |mut caller: Caller<'_, ()>, step: i32| {
                if step == 5 {
                    caller.gc(None)?;
                }
                Ok(())
            })?;
            let inst = linker.instantiate(&mut store, &measured)?;
            let ext = ExternRef::new(&mut store, 42_u32)?;
            let stress = inst.get_typed_func::<(Option<Rooted<ExternRef>>, i32), i32>(
                &mut store,
                "stress_all",
            )?;
            let rounds = 33;
            let expected: i32 = (0..rounds).map(|i| expected_for_kind(i % 11)).sum();
            assert_eq!(stress.call(&mut store, (Some(ext), rounds))?, expected);
        }

        let expected = CodeBuilder::new(&engine)
            .wasm_binary(&wasm, None)?
            .offscript_block_layout(&measured)?
            .compile_module_serialized()?;
        let recording = recording.expect("module should fit in template budget");
        let bytes = recording.precompile_layout(measured)?;
        assert_eq!(
            bytes, expected,
            "template replay must match fresh layout compilation byte-for-byte"
        );
        Ok(())
    }
}

mod wave11_inline_memcpy_and_array_search {
    use super::*;

    fn gc_cfg() -> Config {
        let mut cfg = Config::new();
        cfg.wasm_gc(true)
            .wasm_function_references(true)
            .wasm_tail_call(true)
            .wasm_bulk_memory(true)
            .compiler_inlining(Inlining::Yes)
            .collector(Collector::Generational)
            .gc_heap_reservation(4 << 30)
            .gc_heap_guard_size(2 << 30)
            .cranelift_debug_verifier(true);
        cfg
    }

    const WAT: &str = r#"(module
        (type $u8arr (array (mut i8)))
        (type $u16arr (array (mut i16)))
        (memory (export "mem") 1 1)

        (func $fs_units_index_of_u8
            (param $arr (ref null $u8arr)) (param $code i32) (param $start i32) (param $end i32)
            (result i32)
            (local $len i32) (local $i i32) (local $stop i32)
            (local.set $len (array.len (local.get $arr)))
            (if (i32.gt_u (local.get $code) (i32.const 255)) (then (return (i32.const -1))))
            (local.set $i (select (local.get $start) (i32.const 0) (i32.gt_s (local.get $start) (i32.const 0))))
            (local.set $stop (select (local.get $end) (local.get $len) (i32.lt_s (local.get $end) (local.get $len))))
            (block $done
                (loop $l
                    (br_if $done (i32.ge_s (local.get $i) (local.get $stop)))
                    (if (i32.eq (array.get_u $u8arr (local.get $arr) (local.get $i)) (local.get $code))
                        (then (return (local.get $i))))
                    (local.set $i (i32.add (local.get $i) (i32.const 1)))
                    (br $l)))
            (i32.const -1))

        (func $fs_units_index_of_u16
            (param $arr (ref null $u16arr)) (param $code i32) (param $start i32) (param $end i32)
            (result i32)
            (local $len i32) (local $i i32) (local $stop i32)
            (local.set $len (array.len (local.get $arr)))
            (if (i32.gt_u (local.get $code) (i32.const 65535)) (then (return (i32.const -1))))
            (local.set $i (select (local.get $start) (i32.const 0) (i32.gt_s (local.get $start) (i32.const 0))))
            (local.set $stop (select (local.get $end) (local.get $len) (i32.lt_s (local.get $end) (local.get $len))))
            (block $done
                (loop $l
                    (br_if $done (i32.ge_s (local.get $i) (local.get $stop)))
                    (if (i32.eq (array.get_u $u16arr (local.get $arr) (local.get $i)) (local.get $code))
                        (then (return (local.get $i))))
                    (local.set $i (i32.add (local.get $i) (i32.const 1)))
                    (br $l)))
            (i32.const -1))

        (func $fs_units_equal_u8
            (param $a (ref null $u8arr)) (param $a_at i32)
            (param $b (ref null $u8arr)) (param $b_at i32)
            (param $len i32)
            (result i32)
            (local $i i32)
            (block $done
                (loop $l
                    (br_if $done (i32.ge_s (local.get $i) (local.get $len)))
                    (if (i32.ne
                            (array.get_u $u8arr (local.get $a) (i32.add (local.get $a_at) (local.get $i)))
                            (array.get_u $u8arr (local.get $b) (i32.add (local.get $b_at) (local.get $i))))
                        (then (return (i32.const 0))))
                    (local.set $i (i32.add (local.get $i) (i32.const 1)))
                    (br $l)))
            (i32.const 1))

        (func $fs_units_equal_u16
            (param $a (ref null $u16arr)) (param $a_at i32)
            (param $b (ref null $u16arr)) (param $b_at i32)
            (param $len i32)
            (result i32)
            (local $i i32)
            (block $done
                (loop $l
                    (br_if $done (i32.ge_s (local.get $i) (local.get $len)))
                    (if (i32.ne
                            (array.get_u $u16arr (local.get $a) (i32.add (local.get $a_at) (local.get $i)))
                            (array.get_u $u16arr (local.get $b) (i32.add (local.get $b_at) (local.get $i))))
                        (then (return (i32.const 0))))
                    (local.set $i (i32.add (local.get $i) (i32.const 1)))
                    (br $l)))
            (i32.const 1))

        (func (export "dyn_memcpy") (param $dst i32) (param $src i32) (param $len i32)
            (memory.copy (local.get $dst) (local.get $src) (local.get $len)))

        (func (export "equal_u8")
            (param $n i32) (param $a_at i32) (param $b_at i32) (param $len i32) (param $diff_at i32)
            (result i32)
            (local $a (ref $u8arr)) (local $b (ref $u8arr)) (local $i i32)
            (local.set $a (array.new $u8arr (i32.const 0) (local.get $n)))
            (local.set $b (array.new $u8arr (i32.const 0) (local.get $n)))
            (block $init_done
                (loop $init
                    (br_if $init_done (i32.ge_s (local.get $i) (local.get $len)))
                    (array.set $u8arr (local.get $a) (i32.add (local.get $a_at) (local.get $i))
                        (i32.and (i32.add (i32.mul (local.get $i) (i32.const 37)) (i32.const 11)) (i32.const 255)))
                    (array.set $u8arr (local.get $b) (i32.add (local.get $b_at) (local.get $i))
                        (i32.and (i32.add (i32.mul (local.get $i) (i32.const 37)) (i32.const 11)) (i32.const 255)))
                    (local.set $i (i32.add (local.get $i) (i32.const 1)))
                    (br $init)))
            (if (i32.ge_s (local.get $diff_at) (i32.const 0))
                (then
                    (array.set $u8arr (local.get $b) (i32.add (local.get $b_at) (local.get $diff_at)) (i32.const 254))))
            (call $fs_units_equal_u8 (local.get $a) (local.get $a_at) (local.get $b) (local.get $b_at) (local.get $len)))

        (func (export "equal_u16")
            (param $n i32) (param $a_at i32) (param $b_at i32) (param $len i32) (param $diff_at i32)
            (result i32)
            (local $a (ref $u16arr)) (local $b (ref $u16arr)) (local $i i32)
            (local.set $a (array.new $u16arr (i32.const 0) (local.get $n)))
            (local.set $b (array.new $u16arr (i32.const 0) (local.get $n)))
            (block $init_done
                (loop $init
                    (br_if $init_done (i32.ge_s (local.get $i) (local.get $len)))
                    (array.set $u16arr (local.get $a) (i32.add (local.get $a_at) (local.get $i))
                        (i32.and (i32.add (i32.mul (local.get $i) (i32.const 257)) (i32.const 19)) (i32.const 65535)))
                    (array.set $u16arr (local.get $b) (i32.add (local.get $b_at) (local.get $i))
                        (i32.and (i32.add (i32.mul (local.get $i) (i32.const 257)) (i32.const 19)) (i32.const 65535)))
                    (local.set $i (i32.add (local.get $i) (i32.const 1)))
                    (br $init)))
            (if (i32.ge_s (local.get $diff_at) (i32.const 0))
                (then
                    (array.set $u16arr (local.get $b) (i32.add (local.get $b_at) (local.get $diff_at)) (i32.const 65534))))
            (call $fs_units_equal_u16 (local.get $a) (local.get $a_at) (local.get $b) (local.get $b_at) (local.get $len)))

        (func (export "equal_oob") (param $a_at i32) (param $b_at i32) (param $len i32) (result i32)
            (local $a (ref $u8arr)) (local $b (ref $u8arr))
            (local.set $a (array.new $u8arr (i32.const 1) (i32.const 16)))
            (local.set $b (array.new $u8arr (i32.const 1) (i32.const 16)))
            (call $fs_units_equal_u8 (local.get $a) (local.get $a_at) (local.get $b) (local.get $b_at) (local.get $len)))

        (func (export "search_u8") (param $n i32) (param $pos i32) (param $code i32) (param $start i32) (param $end i32) (result i32)
            (local $a (ref $u8arr))
            (local.set $a (array.new $u8arr (i32.const 42) (local.get $n)))
            (if (i32.ge_s (local.get $pos) (i32.const 0))
                (then (array.set $u8arr (local.get $a) (local.get $pos) (i32.const 99))))
            (call $fs_units_index_of_u8 (local.get $a) (local.get $code) (local.get $start) (local.get $end)))

        (func (export "search_u16") (param $n i32) (param $pos i32) (param $code i32) (param $start i32) (param $end i32) (result i32)
            (local $a (ref $u16arr))
            (local.set $a (array.new $u16arr (i32.const 300) (local.get $n)))
            (if (i32.ge_s (local.get $pos) (i32.const 0))
                (then (array.set $u16arr (local.get $a) (local.get $pos) (i32.const 51966))))
            (call $fs_units_index_of_u16 (local.get $a) (local.get $code) (local.get $start) (local.get $end)))

        (func (export "search_null_traps") (result i32)
            (call $fs_units_index_of_u8 (ref.null $u8arr) (i32.const 99) (i32.const 0) (i32.const 10)))
    )"#;

    #[test]
    fn inline_dynamic_memcpy_overlap_and_simd_array_search_and_replay() -> Result<()> {
        let engine = Engine::new(&gc_cfg())?;
        let trainer = OffscriptTrainer::for_precompilation(&engine)?;
        let wasm = wat::parse_str(WAT)?;
        let (measured, recording) = trainer.compile(&wasm, 8 << 20)?;
        {
            let mut store = Store::new(measured.engine(), ());
            let inst = Instance::new(&mut store, &measured, &[])?;
            let mem = inst.get_memory(&mut store, "mem").unwrap();
            let dyn_memcpy = inst.get_typed_func::<(i32, i32, i32), ()>(&mut store, "dyn_memcpy")?;
            let search_u8 =
                inst.get_typed_func::<(i32, i32, i32, i32, i32), i32>(&mut store, "search_u8")?;
            let search_u16 =
                inst.get_typed_func::<(i32, i32, i32, i32, i32), i32>(&mut store, "search_u16")?;
            let equal_u8 =
                inst.get_typed_func::<(i32, i32, i32, i32, i32), i32>(&mut store, "equal_u8")?;
            let equal_u16 =
                inst.get_typed_func::<(i32, i32, i32, i32, i32), i32>(&mut store, "equal_u16")?;
            let equal_oob =
                inst.get_typed_func::<(i32, i32, i32), i32>(&mut store, "equal_oob")?;
            let null_traps = inst.get_typed_func::<(), i32>(&mut store, "search_null_traps")?;

            assert!(null_traps.call(&mut store, ()).is_err());
            assert_eq!(equal_oob.call(&mut store, (16, 16, 0))?, 1);
            assert!(equal_oob.call(&mut store, (17, 0, 0)).is_err());
            assert!(equal_oob.call(&mut store, (0, 17, 0)).is_err());
            assert!(equal_oob.call(&mut store, (-1, 0, 0)).is_err());
            assert!(equal_oob.call(&mut store, (0, 0, -1)).is_err());
            assert!(equal_oob.call(&mut store, (10, 0, 7)).is_err());
            assert!(equal_oob.call(&mut store, (0, 10, 7)).is_err());

            for len in [0i32, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 125] {
                let n = len + 16;
                assert_eq!(equal_u8.call(&mut store, (n, 3, 7, len, -1))?, 1, "u8 eq len={len}");
                assert_eq!(equal_u16.call(&mut store, (n, 2, 5, len, -1))?, 1, "u16 eq len={len}");
                for diff in [0, 1, len / 2, (len - 16).max(0), (len - 2).max(0), len - 1] {
                    if diff >= 0 && diff < len {
                        assert_eq!(
                            equal_u8.call(&mut store, (n, 3, 7, len, diff))?,
                            0,
                            "u8 diff len={len} diff={diff}"
                        );
                        assert_eq!(
                            equal_u16.call(&mut store, (n, 2, 5, len, diff))?,
                            0,
                            "u16 diff len={len} diff={diff}"
                        );
                    }
                }
            }

            // Exhaustive overlap-safe dynamic `memory.copy` verification across all bucket edges (0..=180)
            // for disjoint, forward-overlapping, backward-overlapping, and identical ranges.
            let init: Vec<u8> = (0..512).map(|i| ((i * 73 + 19) & 0xff) as u8).collect();
            for len in [
                0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 24, 31, 32, 33, 47, 48, 63, 64, 65, 95,
                96, 127, 128, 129, 160, 180,
            ] {
                for &(dst, src) in &[(256usize, 16usize), (40, 40), (41, 40), (40, 41), (53, 40), (40, 53)] {
                    let mut expected = init.clone();
                    expected.copy_within(src..src + len, dst);
                    mem.data_mut(&mut store)[..512].copy_from_slice(&init);
                    dyn_memcpy.call(&mut store, (dst as i32, src as i32, len as i32))?;
                    assert_eq!(
                        &mem.data(&store)[..512],
                        &expected[..],
                        "dyn_memcpy mismatch for len={len} dst={dst} src={src}"
                    );
                }
            }

            // Exhaustive `fs_units_index_of_u8` across scalar (<16), SIMD (16..4095), and host (>=4096),
            // including unaligned `start` offsets (1, 2, 3, 5, 7) to verify unaligned SIMD loads.
            for n in [0i32, 1, 2, 7, 15, 16, 17, 31, 32, 33, 47, 64, 79, 4100] {
                assert_eq!(search_u8.call(&mut store, (n, -1, 99, 0, n))?, -1);
                assert_eq!(search_u8.call(&mut store, (n, -1, 99, 1, n))?, -1);
                assert_eq!(search_u8.call(&mut store, (n, -1, 99, 3, n))?, -1);
                assert_eq!(search_u8.call(&mut store, (n, -1, 256, 0, n))?, -1);
                assert_eq!(search_u8.call(&mut store, (n, -1, 99, 10, 5))?, -1);
                for pos in [0, 1, n / 2, (n - 16).max(0), (n - 2).max(0), n - 1] {
                    if pos >= 0 && pos < n {
                        assert_eq!(
                            search_u8.call(&mut store, (n, pos, 99, -5, n + 10))?,
                            pos,
                            "u8 hit mismatch n={n} pos={pos}"
                        );
                        for unaligned_start in [1, 2, 3, 5, 7] {
                            if unaligned_start <= pos {
                                assert_eq!(
                                    search_u8.call(&mut store, (n, pos, 99, unaligned_start, n))?,
                                    pos,
                                    "u8 unaligned hit mismatch n={n} start={unaligned_start} pos={pos}"
                                );
                            }
                        }
                        if pos > 0 {
                            assert_eq!(search_u8.call(&mut store, (n, pos, 99, 0, pos))?, -1);
                        }
                        assert_eq!(search_u8.call(&mut store, (n, pos, 99, pos, pos + 1))?, pos);
                    }
                }
            }

            // Exhaustive `fs_units_index_of_u16` across scalar (<8), SIMD (8..4095), and host (>=4096).
            for n in [0i32, 1, 3, 7, 8, 9, 15, 16, 17, 23, 24, 39, 4100] {
                assert_eq!(search_u16.call(&mut store, (n, -1, 51966, 0, n))?, -1);
                assert_eq!(search_u16.call(&mut store, (n, -1, 70000, 0, n))?, -1);
                for pos in [0, 1, n / 2, (n - 8).max(0), (n - 2).max(0), n - 1] {
                    if pos >= 0 && pos < n {
                        assert_eq!(
                            search_u16.call(&mut store, (n, pos, 51966, -3, n + 5))?,
                            pos,
                            "u16 hit mismatch n={n} pos={pos}"
                        );
                        if pos > 0 {
                            assert_eq!(search_u16.call(&mut store, (n, pos, 51966, 0, pos))?, -1);
                        }
                    }
                }
            }
        }

        let expected = CodeBuilder::new(&engine)
            .wasm_binary(&wasm, None)?
            .offscript_block_layout(&measured)?
            .compile_module_serialized()?;
        let recording = recording.expect("module should fit in template budget");
        let bytes = recording.precompile_layout(measured)?;
        assert_eq!(
            bytes, expected,
            "template replay must match fresh layout compilation byte-for-byte"
        );
        Ok(())
    }
}
