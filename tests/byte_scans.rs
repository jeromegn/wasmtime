//! Offscript: the vectorized byte scans agree with their Wasm bodies.
#![cfg(not(miri))]

use wasmtime::*;

/// The functions as the runtime defines them, and copies under names that mean
/// nothing to the compiler.
fn module_text() -> String {
    let functions = r#"
        (func $PAIR (export "PAIR")
            (param $a (ref $bytes)) (param $x i32) (param $y i32) (param $i i32) (param $end i32) (result i32)
            (local $length i32)
            (local.set $length (i32.sub (array.len (local.get $a)) (i32.const 1)))
            (if (i32.lt_s (local.get $i) (i32.const 0)) (then (local.set $i (i32.const 0))))
            (if (i32.gt_s (local.get $end) (local.get $length)) (then (local.set $end (local.get $length))))
            (loop $next
                (if (i32.ge_s (local.get $i) (local.get $end)) (then (return (i32.const -1))))
                (if (i32.and
                        (i32.eq (array.get_u $bytes (local.get $a) (local.get $i)) (i32.and (local.get $x) (i32.const 255)))
                        (i32.eq (array.get_u $bytes (local.get $a) (i32.add (local.get $i) (i32.const 1)))
                            (i32.and (local.get $y) (i32.const 255))))
                    (then (return (local.get $i))))
                (local.set $i (i32.add (local.get $i) (i32.const 1)))
                (br $next))
            (unreachable))
        (func $SET (export "SET")
            (param $a (ref $bytes)) (param $low i64) (param $high i64) (param $i i32) (param $end i32) (result i32)
            (if (i32.lt_s (local.get $i) (i32.const 0)) (then (local.set $i (i32.const 0))))
            (if (i32.gt_s (local.get $end) (array.len (local.get $a)))
                (then (local.set $end (array.len (local.get $a)))))
            (loop $next
                (if (i32.ge_s (local.get $i) (local.get $end)) (then (return (i32.const -1))))
                (if (call $member (array.get_u $bytes (local.get $a) (local.get $i)) (local.get $low) (local.get $high))
                    (then (return (local.get $i))))
                (local.set $i (i32.add (local.get $i) (i32.const 1)))
                (br $next))
            (unreachable))
        (func $COPY (export "COPY")
            (param $to (ref $bytes)) (param $at i32) (param $a (ref $bytes)) (param $i i32) (param $end i32)
            (param $low i64) (param $high i64) (result i32)
            (local $c i32)
            (if (i32.or (i32.or
                    (i32.gt_u (local.get $i) (local.get $end))
                    (i32.gt_u (local.get $end) (array.len (local.get $a))))
                    (i64.gt_u
                        (i64.add (i64.add (i64.extend_i32_u (local.get $at)) (i64.const 16))
                            (i64.extend_i32_u (i32.sub (local.get $end) (local.get $i))))
                        (i64.extend_i32_u (array.len (local.get $to)))))
                (then (unreachable)))
            (loop $next
                (if (i32.ge_u (local.get $i) (local.get $end)) (then (return (local.get $end))))
                (local.set $c (array.get_u $bytes (local.get $a) (local.get $i)))
                (if (call $member (local.get $c) (local.get $low) (local.get $high)) (then (return (local.get $i))))
                (array.set $bytes (local.get $to) (local.get $at) (local.get $c))
                (local.set $at (i32.add (local.get $at) (i32.const 1)))
                (local.set $i (i32.add (local.get $i) (i32.const 1)))
                (br $next))
            (unreachable))"#;
    let scans = functions
        .replace("PAIR", "fs_bytes_index_of_pair")
        .replace("SET", "fs_bytes_index_of_set")
        .replace("COPY", "fs_bytes_copy_until_set");
    let bodies = functions
        .replace("PAIR", "body_pair")
        .replace("SET", "body_set")
        .replace("COPY", "body_copy");
    // Exported functions keep their own bodies, so the scans are called from
    // others.
    let callers = r#"
        (func (export "scan_pair") (param (ref $bytes) i32 i32 i32 i32) (result i32)
            (call $fs_bytes_index_of_pair (local.get 0) (local.get 1) (local.get 2) (local.get 3) (local.get 4)))
        (func (export "scan_set") (param (ref $bytes) i64 i64 i32 i32) (result i32)
            (call $fs_bytes_index_of_set (local.get 0) (local.get 1) (local.get 2) (local.get 3) (local.get 4)))
        (func (export "scan_copy") (param (ref $bytes) i32 (ref $bytes) i32 i32 i64 i64) (result i32)
            (call $fs_bytes_copy_until_set (local.get 0) (local.get 1) (local.get 2) (local.get 3) (local.get 4)
                (local.get 5) (local.get 6)))"#;
    format!(
        r#"(module
        (type $bytes (array (mut i8)))
        (func $member (param $c i32) (param $low i64) (param $high i64) (result i32)
            (if (i32.ge_u (local.get $c) (i32.const 128)) (then (return (i32.const 0))))
            (i32.wrap_i64 (i64.and (i64.const 1) (i64.shr_u
                (select (local.get $low) (local.get $high) (i32.lt_u (local.get $c) (i32.const 64)))
                (i64.extend_i32_u (local.get $c))))))
        {scans}
        {bodies}
        {callers}
        (func (export "make") (param i32) (result (ref $bytes)) (array.new_default $bytes (local.get 0)))
        (func (export "put") (param (ref $bytes) i32 i32)
            (array.set $bytes (local.get 0) (local.get 1) (local.get 2)))
        (func (export "get") (param (ref $bytes) i32) (result i32)
            (array.get_u $bytes (local.get 0) (local.get 1))))"#
    )
}

struct Guest {
    store: Store<()>,
    instance: Instance,
}

impl Guest {
    fn new() -> Result<Guest> {
        let mut config = Config::new();
        config.wasm_gc(true);
        config.wasm_function_references(true);
        let engine = Engine::new(&config)?;
        let module = Module::new(&engine, module_text())?;
        let mut store = Store::new(&engine, ());
        let instance = Instance::new(&mut store, &module, &[])?;
        Ok(Guest { store, instance })
    }

    fn call(&mut self, name: &str, args: &[Val]) -> Result<Val> {
        let function = self.instance.get_func(&mut self.store, name).unwrap();
        let mut results = [Val::I32(0)];
        function.call(&mut self.store, args, &mut results)?;
        Ok(results[0])
    }

    fn array(&mut self, bytes: &[u8]) -> Result<Rooted<AnyRef>> {
        let Val::AnyRef(Some(array)) = self.call("make", &[Val::I32(bytes.len() as i32)])? else {
            panic!("an array");
        };
        self.fill(array, bytes)?;
        Ok(array)
    }

    fn fill(&mut self, array: Rooted<AnyRef>, bytes: &[u8]) -> Result<()> {
        let array = array.unwrap_array(&self.store)?;
        for (index, byte) in bytes.iter().enumerate() {
            array.set(&mut self.store, index as u32, Val::I32(i32::from(*byte)))?;
        }
        Ok(())
    }

    fn bytes(&mut self, array: Rooted<AnyRef>) -> Result<Vec<u8>> {
        let array = array.unwrap_array(&self.store)?;
        let elements: Vec<Val> = array.elems(&mut self.store)?.collect();
        Ok(elements.iter().map(|byte| byte.unwrap_i32() as u8).collect())
    }
}

/// Deterministic, and dense in the bytes that the scans look for.
fn noise(length: usize, seed: u32) -> Vec<u8> {
    let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..length)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let byte = (state >> 8) as u8;
            if state % 3 == 0 { byte } else { b'a' + byte % 3 }
        })
        .collect()
}

const LENGTHS: [usize; 13] = [0, 1, 2, 7, 15, 16, 17, 18, 31, 32, 33, 50, 80];

#[test]
fn every_byte_and_position_is_classified() -> Result<()> {
    let mut guest = Guest::new()?;
    // Each of these leaves half of the rows and columns of the map out.
    let sets = [(0x0000_0004_ffff_ffff, 0x1000_0000), (0x5555_aaaa_0f0f_f0f0, 0x00ff_ff00_3333_ccccu64)];
    for (low, high) in sets {
        let set = [Val::I64(low as i64), Val::I64(high as i64)];
        for byte in 0..=255u8 {
            let member = byte < 128 && (if byte < 64 { low } else { high }) >> (byte % 64) & 1 != 0;
            let at = usize::from(byte) % 16;
            // Nothing else in the array is in either set.
            let mut bytes = vec![200; 16];
            bytes[at] = byte;
            let array = guest.array(&bytes)?;
            let args = [Val::AnyRef(Some(array)), set[0], set[1], Val::I32(0), Val::I32(16)];
            let found = guest.call("scan_set", &args)?.unwrap_i32();
            assert_eq!(found, if member { at as i32 } else { -1 }, "{byte}");
        }
    }
    Ok(())
}

#[test]
fn scans_find_what_their_bodies_find() -> Result<()> {
    let mut guest = Guest::new()?;
    for (seed, length) in LENGTHS.into_iter().enumerate() {
        let array = guest.array(&noise(length, seed as u32))?;
        let array = Val::AnyRef(Some(array));
        let ends = [-1, 0, 1, length as i32 - 1, length as i32, length as i32 + 5, i32::MAX];
        let middle = (0..length as i32).step_by(5);
        for start in [i32::MIN, -3].into_iter().chain(0..=length as i32 + 1).chain([i32::MAX]) {
            for end in ends.into_iter().chain(middle.clone()) {
                let range = [Val::I32(start), Val::I32(end)];
                for (x, y) in [(97, 98), (98, 98), (99, 200), (353, 97), (0, 0)] {
                    let args = [array, Val::I32(x), Val::I32(y), range[0], range[1]];
                    let expected = guest.call("body_pair", &args)?.unwrap_i32();
                    let found = guest.call("scan_pair", &args)?.unwrap_i32();
                    assert_eq!(found, expected, "{x} {y} in {start}..{end} of {length}");
                }
                for (low, high) in [(0, 0), (0x4_ffff_ffff, 0x1000_0000), (0, 1 << 35), (-1, -1)] {
                    let args = [array, Val::I64(low), Val::I64(high), range[0], range[1]];
                    let expected = guest.call("body_set", &args)?.unwrap_i32();
                    let found = guest.call("scan_set", &args)?.unwrap_i32();
                    assert_eq!(found, expected, "{low:x} {high:x} in {start}..{end} of {length}");
                }
            }
        }
    }
    Ok(())
}

#[test]
fn copies_stop_where_their_body_stops() -> Result<()> {
    const AT: usize = 3;
    let mut guest = Guest::new()?;
    for (seed, length) in LENGTHS.into_iter().enumerate() {
        let source = noise(length, 77 + seed as u32);
        let from = guest.array(&source)?;
        // Exactly as much room as the copy asks for.
        let to = guest.array(&vec![0; AT + length + 16])?;
        let tight = guest.array(&vec![0; (AT + length + 15).max(1)])?;
        for start in 0..=length {
            for end in [start, start + 1, start + 9, start + 16, start + 17, length] {
                if end < start || end > length {
                    continue;
                }
                for (low, high) in [(0, 0), (0x4_ffff_ffff, 0x1000_0000), (0, 1 << 34)] {
                    let args = |to: Rooted<AnyRef>, at: usize| {
                        [
                            Val::AnyRef(Some(to)),
                            Val::I32(at as i32),
                            Val::AnyRef(Some(from)),
                            Val::I32(start as i32),
                            Val::I32(end as i32),
                            Val::I64(low),
                            Val::I64(high),
                        ]
                    };
                    guest.fill(to, &vec![255; AT + length + 16])?;
                    let expected = guest.call("body_copy", &args(to, AT))?.unwrap_i32() as usize;
                    guest.fill(to, &vec![255; AT + length + 16])?;
                    let stopped = guest.call("scan_copy", &args(to, AT))?.unwrap_i32() as usize;
                    assert_eq!(stopped, expected, "{start}..{end} of {length}");
                    let copied = guest.bytes(to)?;
                    assert_eq!(copied[..AT], [255; AT], "before the copy");
                    assert_eq!(copied[AT..][..stopped - start], source[start..stopped]);
                    if end - start == length {
                        for call in ["scan_copy", "body_copy"] {
                            assert!(guest.call(call, &args(tight, AT)).is_err(), "no room");
                        }
                    }
                }
            }
        }
        for (start, end) in [(1, 0), (0, length + 1), (length + 1, length + 1), (0, usize::MAX)] {
            let args = [
                Val::AnyRef(Some(to)),
                Val::I32(0),
                Val::AnyRef(Some(from)),
                Val::I32(start as i32),
                Val::I32(end as i32),
                Val::I64(0),
                Val::I64(0),
            ];
            for call in ["scan_copy", "body_copy"] {
                assert!(guest.call(call, &args).is_err(), "{start}..{end} of {length}");
            }
        }
    }
    Ok(())
}
