//! Offscript: 16-byte vector scans of one-byte GC arrays, in place of calls to
//! the runtime functions named by `OFFSCRIPT_BYTE_SCAN_NAMES`. Their Wasm
//! bodies mean the same and serve every other compiler. There are no host
//! calls, allocations or safepoints in the emitted code.
//!
//! A set holds bytes below 128: bit `b` of a 128-bit map given as two `i64`s.
//!
//! - `fs_bytes_index_of_pair(bytes, first, second, start, end) -> i32`: the
//!   first index in `[max(start, 0), min(end, length - 1))` that holds `first`
//!   and is followed by `second`, or -1. Only their low 8 bits count.
//! - `fs_bytes_index_of_set(bytes, low, high, start, end) -> i32`: the first
//!   index in `[max(start, 0), min(end, length))` whose byte is in the set, or
//!   -1.
//! - `fs_bytes_copy_until_set(to, to_at, from, start, end, low, high) -> i32`:
//!   copies `from[start..end]` to `to[to_at..]` up to the first byte in the set
//!   and returns its index in `from`, or `end`. Up to `end - start + 16`
//!   elements of `to` must exist from `to_at` on, and all those after the
//!   copied ones may change. Traps if a range does not fit.
use super::*;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Scan {
    Pair,
    Set,
    CopyUntilSet,
}

const SCANS: [Scan; 3] = [Scan::Pair, Scan::Set, Scan::CopyUntilSet];
const CHUNK: i64 = 16;

impl Scan {
    pub fn args(self) -> usize {
        match self {
            Scan::Pair | Scan::Set => 5,
            Scan::CopyUntilSet => 7,
        }
    }
}

pub(crate) type Scans = [Option<(FuncIndex, ModuleInternedTypeIndex)>; SCANS.len()];

pub(crate) fn offscript_byte_scans_enabled() -> bool {
    std::env::var_os("OFFSCRIPT_BYTE_SCANS").is_none_or(|value| value != "0")
}

/// The module's scan functions with their array type: defined functions found
/// by name, imported ones by their import name `func/NAME`, if the signature
/// is the expected one.
pub(crate) fn offscript_byte_scans(
    translation: &ModuleTranslation<'_>,
    types: &ModuleTypesBuilder,
) -> Scans {
    if !offscript_byte_scans_enabled() {
        return Scans::default();
    }
    let module = &translation.module;
    let named = translation.debuginfo.name_section.offscript_byte_scans;
    let imported = |name: &str| {
        module.initializers.iter().find_map(|initializer| match initializer {
            wasmtime_environ::Initializer::Import {
                field,
                index: wasmtime_environ::EntityIndex::Function(index),
                ..
            } if module.strings[*field].strip_prefix("func/") == Some(name) => Some(*index),
            _ => None,
        })
    };
    let bytes = |ty: &WasmValType| {
        let WasmValType::Ref(array) = ty else {
            return None;
        };
        let WasmHeapType::ConcreteArray(EngineOrModuleTypeIndex::Module(ty)) = array.heap_type
        else {
            return None;
        };
        let field = &types.unwrap_array(ty).ok()?.0;
        (field.element_type == WasmStorageType::I8 && field.mutable).then_some(ty)
    };
    SCANS.map(|scan| {
        let index = named[scan as usize]
            .filter(|index| module.defined_func_index(*index).is_some())
            .or_else(|| imported(wasmtime_environ::OFFSCRIPT_BYTE_SCAN_NAMES[scan as usize]))?;
        let signature = module.functions[index].signature.unwrap_module_type_index();
        let func = types.unwrap_func(signature).ok()?;
        if func.results() != [WasmValType::I32] {
            return None;
        }
        use WasmValType::{I32 as W, I64 as L};
        let ty = match (scan, func.params()) {
            (Scan::Pair, [array, W, W, W, W]) | (Scan::Set, [array, L, L, W, W]) => bytes(array)?,
            (Scan::CopyUntilSet, [to, W, from, W, W, L, L]) if to == from => bytes(to)?,
            _ => return None,
        };
        Some((index, ty))
    })
}

/// How one chunk of 16 bytes is tested.
#[derive(Clone, Copy)]
enum Test {
    Pair { first: ir::Value, second: ir::Value },
    Set { map: ir::Value, bits: ir::Value },
}

impl FuncEnvironment<'_> {
    pub fn offscript_byte_scan_call(
        &mut self,
        function: FuncIndex,
    ) -> Option<(Scan, ModuleInternedTypeIndex)> {
        let (translation, types) = (self.translation, self.types);
        let found = *self
            .offscript_byte_scans
            .get_or_insert_with(|| offscript_byte_scans(translation, types));
        found
            .iter()
            .zip(SCANS)
            .find_map(|(entry, scan)| match *entry {
                Some((index, ty)) if index == function => Some((scan, ty)),
                _ => None,
            })
    }

    pub fn translate_offscript_byte_scan(
        &mut self,
        builder: &mut FunctionBuilder,
        function: FuncIndex,
        (scan, array_ty): (Scan, ModuleInternedTypeIndex),
        args: &[ir::Value],
    ) -> WasmResult<ir::Value> {
        // A chunk that ends at an element may start in the array's header.
        let base_size = i64::from(self.array_layout(array_ty)?.base_size);
        if self.pointer_type() != I64
            || base_size < CHUNK
            || !self.isa.supports_vector_load_store(ir::types::I8X16)
        {
            let signature = self.module.functions[function].signature.unwrap_module_type_index();
            let sig = self.get_or_create_interned_sig_ref(builder.func, signature);
            let location = builder.srcloc();
            return match self.translate_call(builder, location, function, sig, args)? {
                Reachability::Reachable(results) => Ok(results[0]),
                Reachability::Unreachable => {
                    unreachable!("a call to a defined or imported function returns")
                }
            };
        }
        let region = self.alias_regions.gc_access_region(
            builder.func,
            self.types,
            GcAccess::ArrayElements { ty: array_ty },
        );
        let flags = ir::MemFlagsData::new()
            .with_notrap()
            .with_endianness(Endianness::Little)
            .with_alias_region(Some(region));
        match (scan, args) {
            (Scan::Pair, &[array, first, second, start, end]) => {
                let length = self.translate_array_len(builder, array)?;
                let length = builder.ins().iadd_imm_s(length, -1);
                let first = splat_byte(builder, first);
                let second = splat_byte(builder, second);
                let test = Test::Pair { first, second };
                self.scan_bytes(builder, array, base_size, length, start, end, test, flags)
            }
            (Scan::Set, &[array, low, high, start, end]) => {
                let length = self.translate_array_len(builder, array)?;
                let test = set_test(builder, low, high);
                self.scan_bytes(builder, array, base_size, length, start, end, test, flags)
            }
            (Scan::CopyUntilSet, &[to, to_at, from, start, end, low, high]) => {
                let test = set_test(builder, low, high);
                self.copy_bytes_until(
                    builder,
                    base_size,
                    (to, to_at),
                    (from, start, end),
                    test,
                    flags,
                )
            }
            _ => unreachable!("checked by offscript_byte_scans"),
        }
    }

    /// The native address of an array's first element.
    fn byte_elements(
        &mut self,
        builder: &mut FunctionBuilder,
        array: ir::Value,
        base_size: i64,
    ) -> WasmResult<ir::Value> {
        let heap = self.get_gc_heap_base(builder)?;
        let offset = builder.ins().uextend(I64, array);
        let object = builder.ins().iadd(heap, offset);
        Ok(builder.ins().iadd_imm_s(object, base_size))
    }

    fn scan_bytes(
        &mut self,
        builder: &mut FunctionBuilder,
        array: ir::Value,
        base_size: i64,
        length: ir::Value,
        start: ir::Value,
        end: ir::Value,
        test: Test,
        flags: ir::MemFlagsData,
    ) -> WasmResult<ir::Value> {
        let head = builder.create_block();
        let chunks = builder.create_block();
        let next = builder.create_block();
        let tail = builder.create_block();
        let found = builder.create_block();
        let done = builder.create_block();
        builder.append_block_param(done, I32);

        let zero = builder.ins().iconst(I32, 0);
        let none = builder.ins().iconst(I32, -1);
        let first = builder.ins().smax(start, zero);
        let last = builder.ins().smin(end, length);
        let some = builder.ins().icmp(IntCC::SignedLessThan, first, last);
        builder.ins().brif(some, head, &[], done, &[none.into()]);

        builder.seal_block(head);
        builder.switch_to_block(head);
        let elements = self.byte_elements(builder, array, base_size)?;
        let first64 = builder.ins().uextend(I64, first);
        let last64 = builder.ins().uextend(I64, last);
        let from = builder.ins().iadd(elements, first64);
        let stop = builder.ins().iadd(elements, last64);
        // The chunk that ends at the last element. In a range of up to 16
        // elements its first lanes, which come before the range, are ignored.
        let limit = builder.ins().iadd_imm_s(stop, -CHUNK);
        let no_skip = builder.ins().iconst(I64, 0);
        let skip = builder.ins().isub(from, limit);
        let long = builder.ins().icmp(IntCC::UnsignedLessThan, from, limit);
        builder.ins().brif(
            long,
            chunks,
            &[from.into()],
            tail,
            &[from.into(), skip.into()],
        );

        let at = builder.append_block_param(chunks, I64);
        builder.switch_to_block(chunks);
        let hits = chunk_hits(builder, at, test, flags);
        builder
            .ins()
            .brif(hits, found, &[at.into(), hits.into()], next, &[]);

        builder.seal_block(next);
        builder.switch_to_block(next);
        let after = builder.ins().iadd_imm_s(at, CHUNK);
        let more = builder.ins().icmp(IntCC::UnsignedLessThan, after, limit);
        builder.ins().brif(
            more,
            chunks,
            &[after.into()],
            tail,
            &[limit.into(), no_skip.into()],
        );
        builder.seal_block(chunks);

        let at = builder.append_block_param(tail, I64);
        let skip = builder.append_block_param(tail, I64);
        builder.seal_block(tail);
        builder.switch_to_block(tail);
        let hits = chunk_hits(builder, limit, test, flags);
        let hits = builder.ins().ushr(hits, skip);
        builder.ins().brif(
            hits,
            found,
            &[at.into(), hits.into()],
            done,
            &[none.into()],
        );

        let at = builder.append_block_param(found, I64);
        let hits = builder.append_block_param(found, I32);
        builder.seal_block(found);
        builder.switch_to_block(found);
        let lane = builder.ins().ctz(hits);
        let lane = builder.ins().uextend(I64, lane);
        let index = builder.ins().isub(at, elements);
        let index = builder.ins().iadd(index, lane);
        let index = builder.ins().ireduce(I32, index);
        builder.ins().jump(done, &[index.into()]);

        builder.seal_block(done);
        builder.switch_to_block(done);
        Ok(builder.block_params(done)[0])
    }

    fn copy_bytes_until(
        &mut self,
        builder: &mut FunctionBuilder,
        base_size: i64,
        (to, to_at): (ir::Value, ir::Value),
        (from, start, end): (ir::Value, ir::Value, ir::Value),
        test: Test,
        flags: ir::MemFlagsData,
    ) -> WasmResult<ir::Value> {
        let to_length = self.translate_array_len(builder, to)?;
        let from_length = self.translate_array_len(builder, from)?;
        let [to_at, start64, end64, to_length, from_length] =
            [to_at, start, end, to_length, from_length].map(|value| builder.ins().uextend(I64, value));
        let count = builder.ins().isub(end64, start64);
        let ordered = builder.ins().icmp(IntCC::UnsignedLessThanOrEqual, start64, end64);
        let inside = builder.ins().icmp(IntCC::UnsignedLessThanOrEqual, end64, from_length);
        let to_end = builder.ins().iadd(to_at, count);
        let to_end = builder.ins().iadd_imm_s(to_end, CHUNK);
        let room = builder.ins().icmp(IntCC::UnsignedLessThanOrEqual, to_end, to_length);
        let fits = builder.ins().band(ordered, inside);
        let fits = builder.ins().band(fits, room);
        self.trapz(builder, fits, TRAP_ARRAY_OUT_OF_BOUNDS);

        let head = builder.create_block();
        let chunks = builder.create_block();
        let next = builder.create_block();
        let tail = builder.create_block();
        let rest = builder.create_block();
        let found = builder.create_block();
        let done = builder.create_block();
        builder.append_block_param(done, I32);
        builder.ins().brif(count, head, &[], done, &[end.into()]);

        builder.seal_block(head);
        builder.switch_to_block(head);
        let from_elements = self.byte_elements(builder, from, base_size)?;
        let to_elements = self.byte_elements(builder, to, base_size)?;
        let read = builder.ins().iadd(from_elements, start64);
        let write = builder.ins().iadd(to_elements, to_at);
        // Both advance together.
        let apart = builder.ins().isub(write, read);
        let stop = builder.ins().iadd(from_elements, end64);
        let limit = builder.ins().iadd_imm_s(stop, -CHUNK);
        let long = builder
            .ins()
            .icmp(IntCC::UnsignedLessThanOrEqual, read, limit);
        builder
            .ins()
            .brif(long, chunks, &[read.into()], rest, &[read.into()]);

        let at = builder.append_block_param(chunks, I64);
        builder.switch_to_block(chunks);
        let bytes = builder.ins().load(ir::types::I8X16, flags, at, 0);
        let to = builder.ins().iadd(at, apart);
        builder.ins().store(flags, bytes, to, 0);
        let hits = set_hits(builder, bytes, test);
        builder
            .ins()
            .brif(hits, found, &[at.into(), hits.into()], next, &[]);

        builder.seal_block(next);
        builder.switch_to_block(next);
        let after = builder.ins().iadd_imm_s(at, CHUNK);
        let more = builder
            .ins()
            .icmp(IntCC::UnsignedLessThanOrEqual, after, limit);
        builder
            .ins()
            .brif(more, chunks, &[after.into()], tail, &[]);
        builder.seal_block(chunks);

        builder.seal_block(tail);
        builder.switch_to_block(tail);
        let more = builder.ins().icmp(IntCC::UnsignedLessThan, after, stop);
        builder
            .ins()
            .brif(more, rest, &[after.into()], done, &[end.into()]);

        // The last 1 to 15 bytes: moved to the front of the chunk that ends
        // with them, followed by zeros.
        let at = builder.append_block_param(rest, I64);
        builder.seal_block(rest);
        builder.switch_to_block(rest);
        let bytes = builder.ins().load(ir::types::I8X16, flags, limit, 0);
        let skip = builder.ins().isub(at, limit);
        let lanes = builder.func.dfg.constants.insert(
            ir::ConstantData::from([0u8, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15].as_slice()),
        );
        let lanes = builder.ins().vconst(ir::types::I8X16, lanes);
        let skip8 = builder.ins().ireduce(ir::types::I8, skip);
        let skips = builder.ins().splat(ir::types::I8X16, skip8);
        let lanes = builder.ins().iadd(lanes, skips);
        let front = builder.ins().swizzle(bytes, lanes);
        let to = builder.ins().iadd(at, apart);
        builder.ins().store(flags, front, to, 0);
        let hits = set_hits(builder, bytes, test);
        let hits = builder.ins().ushr(hits, skip);
        builder.ins().brif(
            hits,
            found,
            &[at.into(), hits.into()],
            done,
            &[end.into()],
        );

        let at = builder.append_block_param(found, I64);
        let hits = builder.append_block_param(found, I32);
        builder.seal_block(found);
        builder.switch_to_block(found);
        let lane = builder.ins().ctz(hits);
        let lane = builder.ins().uextend(I64, lane);
        let index = builder.ins().isub(at, from_elements);
        let index = builder.ins().iadd(index, lane);
        let index = builder.ins().ireduce(I32, index);
        builder.ins().jump(done, &[index.into()]);

        builder.seal_block(done);
        builder.switch_to_block(done);
        Ok(builder.block_params(done)[0])
    }
}

/// The low 8 bits of `byte` in every lane.
fn splat_byte(builder: &mut FunctionBuilder, byte: ir::Value) -> ir::Value {
    let byte = builder.ins().ireduce(ir::types::I8, byte);
    builder.ins().splat(ir::types::I8X16, byte)
}

fn set_test(builder: &mut FunctionBuilder, low: ir::Value, high: ir::Value) -> Test {
    let map = builder.ins().scalar_to_vector(ir::types::I64X2, low);
    let map = builder.ins().insertlane(map, high, 1);
    let map = as_lanes(builder, ir::types::I8X16, map);
    let bits = builder.func.dfg.constants.insert(ir::ConstantData::from(
        [1u8, 2, 4, 8, 16, 32, 64, 128, 0, 0, 0, 0, 0, 0, 0, 0].as_slice(),
    ));
    let bits = builder.ins().vconst(ir::types::I8X16, bits);
    Test::Set { map, bits }
}

fn as_lanes(builder: &mut FunctionBuilder, ty: ir::Type, value: ir::Value) -> ir::Value {
    let flags = ir::MemFlagsData::new().with_endianness(Endianness::Little);
    builder.ins().bitcast(ty, flags, value)
}

/// One bit for each of the 16 bytes at `at` that matches.
fn chunk_hits(
    builder: &mut FunctionBuilder,
    at: ir::Value,
    test: Test,
    flags: ir::MemFlagsData,
) -> ir::Value {
    let bytes = builder.ins().load(ir::types::I8X16, flags, at, 0);
    let Test::Pair { first, second } = test else {
        return set_hits(builder, bytes, test);
    };
    let after = builder.ins().load(ir::types::I8X16, flags, at, 1);
    let first = builder.ins().icmp(IntCC::Equal, bytes, first);
    let second = builder.ins().icmp(IntCC::Equal, after, second);
    let both = builder.ins().band(first, second);
    builder.ins().vhigh_bits(I32, both)
}

/// One bit for each of `bytes` that is in the set.
fn set_hits(builder: &mut FunctionBuilder, bytes: ir::Value, test: Test) -> ir::Value {
    let Test::Set { map, bits } = test else {
        unreachable!("only sets are tested on loaded bytes");
    };
    // The byte of the map: bits 3 to 6. Only 16-bit lanes can be shifted.
    let index = as_lanes(builder, ir::types::I16X8, bytes);
    let index = builder.ins().ushr_imm(index, 3);
    let index = as_lanes(builder, ir::types::I8X16, index);
    let nibble = builder.ins().iconst(ir::types::I8, 0x0f);
    let nibble = builder.ins().splat(ir::types::I8X16, nibble);
    let index = builder.ins().band(index, nibble);
    let row = builder.ins().swizzle(map, index);
    // Its bit: bits 0 to 2. A byte of 128 and above selects no lane.
    let column = builder.ins().iconst(ir::types::I8, 0x87);
    let column = builder.ins().splat(ir::types::I8X16, column);
    let column = builder.ins().band(bytes, column);
    let bit = builder.ins().swizzle(bits, column);
    let hit = builder.ins().band(row, bit);
    // The bit is the lane's highest one only for one column.
    let zero = builder.ins().iconst(ir::types::I8, 0);
    let zero = builder.ins().splat(ir::types::I8X16, zero);
    let miss = builder.ins().icmp(IntCC::Equal, hit, zero);
    let misses = builder.ins().vhigh_bits(I32, miss);
    builder.ins().bxor_imm(misses, 0xffff)
}
