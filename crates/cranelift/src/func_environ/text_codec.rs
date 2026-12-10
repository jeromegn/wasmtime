//! Checked bulk transfers/scans used by the guest codecs. No embedder imports,
//! allocation, or per-element calls. Portable Wasm bodies define the fallback.
use super::*;

#[derive(Clone, Copy)]
pub(crate) struct Primitive {
    pub index: FuncIndex,
    pub kind: usize,
    pub array: ModuleInternedTypeIndex,
    pub source: Option<ModuleInternedTypeIndex>,
    /// The linear memory of a UTF-16 transfer (kinds 13 to 16).
    pub memory: MemoryIndex,
}

/// Fixed module-lifetime identities, cached once per function environment.
/// Most calls are outside this tiny range and need one comparison, without
/// copying the primitive table or searching it on every ordinary call.
pub(super) struct Primitives {
    first: u32,
    last: u32,
    entries: [Option<Primitive>; KINDS],
}

/// Primitive kinds, indexed like `OFFSCRIPT_TEXT_CODEC_NAMES`. Kinds 13 and
/// 14 fill a one-byte (low bytes) or two-byte GC string array from UTF-16 in
/// memory 0; kinds 15 and 16 write such an array's units as UTF-16 into the
/// memory the runtime exports for the RegExp engine.
const KINDS: usize = 17;

impl Primitives {
    fn new(entries: [Option<Primitive>; KINDS]) -> Self {
        let first = entries
            .iter()
            .flatten()
            .map(|entry| entry.index.as_u32())
            .min()
            .unwrap_or(u32::MAX);
        let last = entries
            .iter()
            .flatten()
            .map(|entry| entry.index.as_u32())
            .max()
            .unwrap_or(0);
        Self {
            first,
            last,
            entries,
        }
    }
}

impl Primitive {
    pub fn args(self) -> usize {
        if matches!(self.kind, 4 | 6) { 5 } else { 4 }
    }
}

pub(crate) fn offscript_codec_bulk_enabled() -> bool {
    std::env::var_os("OFFSCRIPT_CODEC_BULK").is_none_or(|value| value != "0")
}

pub(crate) fn offscript_codec_functions(
    translation: &ModuleTranslation<'_>,
    types: &ModuleTypesBuilder,
) -> [Option<Primitive>; KINDS] {
    if !offscript_codec_bulk_enabled() {
        return [None; KINDS];
    }
    let module = &translation.module;
    let array = |ty: &WasmValType, storage| {
        let WasmValType::Ref(array) = ty else {
            return None;
        };
        let WasmHeapType::ConcreteArray(EngineOrModuleTypeIndex::Module(ty)) = array.heap_type
        else {
            return None;
        };
        let field = &types.unwrap_array(ty).ok()?.0;
        // These are exact runtime signatures, including mutability and null
        // exclusion. A similarly named function over immutable/nullable arrays
        // must keep its ordinary Wasm semantics.
        (field.element_type == storage && field.mutable && !array.nullable).then_some(ty)
    };
    let find = |kind: usize, import_name: &str, storage, source| {
        let index = translation.debuginfo.name_section.offscript_text_codec[kind]
            .filter(|index| module.defined_func_index(*index).is_some())
            .or_else(|| {
                let atom = module.strings.get_atom(import_name)?;
                module.initializers.iter().find_map(|init| match init {
                    wasmtime_environ::Initializer::Import {
                        field,
                        index: wasmtime_environ::EntityIndex::Function(index),
                        ..
                    } if *field == atom => Some(*index),
                    _ => None,
                })
            })?;
        let signature = module.functions[index].signature.unwrap_module_type_index();
        let func = types.unwrap_func(signature).ok()?;
        let scan = matches!(kind, 2 | 7 | 12);
        if func.results()
            != if scan {
                &[WasmValType::I32][..]
            } else {
                &[][..]
            }
        {
            return None;
        }
        let (ty, source_ty) = if let Some(source) = source {
            let [
                dest,
                WasmValType::I32,
                src,
                WasmValType::I32,
                WasmValType::I32,
            ] = func.params()
            else {
                return None;
            };
            (array(dest, storage)?, Some(array(src, source)?))
        } else {
            let [dest, WasmValType::I32, WasmValType::I32, WasmValType::I32] = func.params() else {
                return None;
            };
            (array(dest, storage)?, None)
        };
        let memory = if matches!(kind, 15 | 16) {
            // The RegExp engine's memory, by the name the runtime exports it
            // under before (or after) deferring the engine's loading.
            ["fs-regex:memory", "fs-engine:regex:memory"]
                .iter()
                .find_map(|name| match module.exports.get(&module.strings.get_atom(name)?)? {
                    wasmtime_environ::EntityIndex::Memory(memory) => Some(*memory),
                    _ => None,
                })?
        } else {
            MemoryIndex::from_u32(if matches!(kind, 8 | 9) { 1 } else { 0 })
        };
        if matches!(kind, 0 | 1 | 3 | 5 | 8 | 9 | 13..=16)
            && module
                .memories
                .get(memory)
                .is_none_or(|m| m.idx_type != IndexType::I32)
        {
            return None;
        }
        Some(Primitive {
            index,
            kind,
            array: ty,
            source: source_ty,
            memory,
        })
    };
    use WasmStorageType::{I8 as B, I16 as C};
    [
        find(0, "func/fs_codec_copy_from_memory", B, None),
        find(1, "func/fs_codec_copy_to_memory", B, None),
        find(2, "func/fs_codec_ascii_gc", B, None),
        find(3, "func/fs_codec_widen_memory", C, None),
        find(4, "func/fs_codec_widen_gc", C, Some(B)),
        find(5, "func/fs_codec_narrow_memory", C, None),
        find(6, "func/fs_codec_narrow_gc", B, Some(C)),
        find(7, "func/fs_codec_ascii_chars", C, None),
        find(8, "func/fs_codec_copy_from_external_memory", B, None),
        find(9, "func/fs_codec_copy_to_external_memory", B, None),
        find(10, "func/fs_codec_write_bytes", B, None),
        find(11, "func/fs_codec_write_units", C, None),
        find(12, "func/fs_codec_read_bytes", B, None),
        find(13, "func/fs_string_narrow_from_memory", B, None),
        find(14, "func/fs_string_units_from_memory", C, None),
        find(15, "func/fs_regex_widen_units", B, None),
        find(16, "func/fs_regex_copy_units", C, None),
    ]
}

impl FuncEnvironment<'_> {
    pub fn offscript_codec_call(&mut self, function: FuncIndex) -> Option<Primitive> {
        if self.pointer_type() != I64 {
            return None;
        }
        let (translation, types) = (self.translation, self.types);
        let primitives = self.offscript_codec.get_or_insert_with(|| {
            Primitives::new(offscript_codec_functions(translation, types))
        });
        let index = function.as_u32();
        if index < primitives.first || index > primitives.last {
            return None;
        }
        primitives
            .entries
            .iter()
            .flatten()
            .find(|entry| entry.index == function)
            .copied()
    }

    pub fn translate_offscript_codec(
        &mut self,
        builder: &mut FunctionBuilder,
        primitive: Primitive,
        args: &[ir::Value],
    ) -> WasmResult<Option<ir::Value>> {
        let Primitive {
            kind,
            array: ty,
            source,
            ..
        } = primitive;
        let (array, index, address, len) = (args[0], args[1], args[2], *args.last().unwrap());
        // Word access is lowered only for its small constant widths. Other
        // calls execute the portable body, never an unchecked wider access.
        let width = if matches!(kind, 10..=12) {
            let count = Self::value_as_const_int(builder, len);
            let valid = count.is_some_and(|n| (1..=if kind == 11 { 2 } else { 4 }).contains(&n));
            if !valid {
                let signature = self.module.functions[primitive.index]
                    .signature
                    .unwrap_module_type_index();
                let sig = self.get_or_create_interned_sig_ref(builder.func, signature);
                let location = builder.srcloc();
                let result = self.translate_call(builder, location, primitive.index, sig, args)?;
                return Ok(match result {
                    Reachability::Reachable(values) => values.first().copied(),
                    Reachability::Unreachable => unreachable!(),
                });
            }
            count.unwrap() as i32 * if kind == 11 { 2 } else { 1 }
        } else {
            0
        };
        let entity = CheckedEntity::Array {
            ty,
            array,
            initialized: true,
        };
        let raw = self.translate_entity_bounds_check(builder, entity, index, len)?;
        let region = self.alias_regions.gc_access_region(
            builder.func,
            self.types,
            GcAccess::ArrayElements { ty },
        );
        let flags = ir::MemFlagsData::new()
            .with_notrap()
            .with_endianness(Endianness::Little)
            .with_alias_region(Some(region));
        if matches!(kind, 13..=16) {
            // Element counts below the array's length fit twice in 32 bits.
            let bytes = builder.ins().ishl_imm(len, 1);
            let memory = primitive.memory;
            let mem =
                self.translate_entity_bounds_check(builder, CheckedEntity::Memory(memory), address, bytes)?;
            let region = self.memory_alias_region(builder.func, memory);
            let mem_flags = ir::MemFlagsData::new()
                .with_notrap()
                .with_endianness(Endianness::Little)
                .with_alias_region(Some(region));
            match kind {
                13 => self.codec_convert(builder, raw, mem, len, false, flags, mem_flags),
                14 => self.codec_copy_units(builder, raw, mem, len, flags, mem_flags),
                15 => self.codec_convert(builder, mem, raw, len, true, mem_flags, flags),
                _ => self.codec_copy_units(builder, mem, raw, len, mem_flags, flags),
            }
            return Ok(None);
        }
        if kind >= 10 {
            if kind == 12 {
                let value = match width {
                    1 => builder.ins().uload8(I32, flags, raw, 0),
                    2 => builder.ins().uload16(I32, flags, raw, 0),
                    3 => {
                        let low = builder.ins().uload16(I32, flags, raw, 0);
                        let high = builder.ins().uload8(I32, flags, raw, 2);
                        let high = builder.ins().ishl_imm(high, 16);
                        builder.ins().bor(low, high)
                    }
                    4 => builder.ins().load(I32, flags, raw, 0),
                    _ => unreachable!(),
                };
                return Ok(Some(value));
            }
            match width {
                1 => {
                    builder.ins().istore8(flags, address, raw, 0);
                }
                2 => {
                    builder.ins().istore16(flags, address, raw, 0);
                }
                3 => {
                    builder.ins().istore16(flags, address, raw, 0);
                    let high = builder.ins().ushr_imm(address, 16);
                    builder.ins().istore8(flags, high, raw, 2);
                }
                4 => {
                    builder.ins().store(flags, address, raw, 0);
                }
                _ => unreachable!(),
            }
            return Ok(None);
        }
        if kind < 2 || kind >= 8 {
            let memory =
                CheckedEntity::Memory(MemoryIndex::from_u32(if kind >= 8 { 1 } else { 0 }));
            let mem = self.translate_entity_bounds_check(builder, memory, address, len)?;
            let count = builder.ins().uextend(self.pointer_type(), len);
            let (dst, src, dst_entity, src_entity) = if kind == 0 || kind == 8 {
                (raw, mem, entity, memory)
            } else {
                (mem, raw, memory, entity)
            };
            self.raw_bulk_memory_operation(
                builder,
                BulkOp::MemoryCopy {
                    dst,
                    src,
                    len: count,
                    const_len: None,
                    src_entity,
                    dst_entity,
                },
            )?;
            return Ok(None);
        }
        if matches!(kind, 3..=6) {
            let widen = matches!(kind, 3 | 4);
            let (other, other_flags) = if let Some(source) = source {
                let src_entity = CheckedEntity::Array {
                    ty: source,
                    array: args[2],
                    initialized: true,
                };
                let ptr = self.translate_entity_bounds_check(builder, src_entity, args[3], len)?;
                let region = self.alias_regions.gc_access_region(
                    builder.func,
                    self.types,
                    GcAccess::ArrayElements { ty: source },
                );
                (
                    ptr,
                    ir::MemFlagsData::new()
                        .with_notrap()
                        .with_endianness(Endianness::Little)
                        .with_alias_region(Some(region)),
                )
            } else {
                let memory = MemoryIndex::from_u32(0);
                let ptr = self.translate_entity_bounds_check(builder, memory, address, len)?;
                let region = self.memory_alias_region(builder.func, memory);
                (
                    ptr,
                    ir::MemFlagsData::new()
                        .with_notrap()
                        .with_endianness(Endianness::Little)
                        .with_alias_region(Some(region)),
                )
            };
            let (dst, src, dst_flags, src_flags) = if kind == 5 {
                (other, raw, other_flags, flags)
            } else {
                (raw, other, flags, other_flags)
            };
            self.codec_convert(builder, dst, src, len, widen, dst_flags, src_flags);
            return Ok(None);
        }
        // One range check, then eight bytes per step (four UTF-16 units).
        let chars = kind == 7;
        let step = if chars { 4 } else { 16 };
        let wide = builder.create_block();
        let word = builder.create_block();
        let tail = builder.create_block();
        let byte = builder.create_block();
        let done = builder.create_block();
        builder.append_block_param(wide, I32);
        builder.append_block_param(tail, I32);
        builder.append_block_param(done, I32);
        let zero = builder.ins().iconst(I32, 0);
        builder.ins().jump(wide, &[zero.into()]);
        builder.switch_to_block(wide);
        let at = builder.block_params(wide)[0];
        let left = builder.ins().isub(len, at);
        let enough = builder
            .ins()
            .icmp_imm(IntCC::UnsignedGreaterThanOrEqual, left, step);
        builder.ins().brif(enough, word, &[], tail, &[at.into()]);
        builder.switch_to_block(word);
        builder.seal_block(word);
        let delta = builder.ins().uextend(self.pointer_type(), at);
        let delta = if chars {
            builder.ins().ishl_imm(delta, 1)
        } else {
            delta
        };
        let ptr = builder.ins().iadd(raw, delta);
        let next = builder.ins().iadd_imm(at, step);
        if chars {
            let bits = builder.ins().load(I64, flags, ptr, 0);
            let bits = builder.ins().band_imm(bits, 0xff80ff80ff80ff80u64 as i64);
            let ascii = builder.ins().icmp_imm(IntCC::Equal, bits, 0);
            builder
                .ins()
                .brif(ascii, wide, &[next.into()], tail, &[at.into()]);
        } else {
            let value = builder.ins().load(ir::types::I8X16, flags, ptr, 0);
            let bits = builder.ins().vhigh_bits(I32, value);
            let ascii = builder.ins().icmp_imm(IntCC::Equal, bits, 0);
            let non_ascii = builder.create_block();
            builder
                .ins()
                .brif(ascii, wide, &[next.into()], non_ascii, &[]);
            builder.switch_to_block(non_ascii);
            builder.seal_block(non_ascii);
            let first = builder.ins().ctz(bits);
            let first = builder.ins().iadd(at, first);
            builder.ins().jump(done, &[first.into()]);
        }
        builder.seal_block(wide);
        builder.switch_to_block(tail);
        let at = builder.block_params(tail)[0];
        let more = builder.ins().icmp(IntCC::UnsignedLessThan, at, len);
        builder.ins().brif(more, byte, &[], done, &[at.into()]);
        builder.switch_to_block(byte);
        builder.seal_block(byte);
        let delta = builder.ins().uextend(self.pointer_type(), at);
        let delta = if chars {
            builder.ins().ishl_imm(delta, 1)
        } else {
            delta
        };
        let ptr = builder.ins().iadd(raw, delta);
        let unit = builder.ins().load(
            if chars { ir::types::I16 } else { ir::types::I8 },
            flags,
            ptr,
            0,
        );
        let ascii = builder.ins().icmp_imm(IntCC::UnsignedLessThan, unit, 128);
        let next = builder.ins().iadd_imm(at, 1);
        builder
            .ins()
            .brif(ascii, tail, &[next.into()], done, &[at.into()]);
        builder.seal_block(tail);
        builder.switch_to_block(done);
        builder.seal_block(done);
        Ok(Some(builder.block_params(done)[0]))
    }

    /// Copy `len` UTF-16 units, eight per vector step, then one at a time.
    fn codec_copy_units(
        &mut self,
        builder: &mut FunctionBuilder,
        dst: ir::Value,
        src: ir::Value,
        len: ir::Value,
        dst_flags: ir::MemFlagsData,
        src_flags: ir::MemFlagsData,
    ) {
        let wide = builder.create_block();
        let vector = builder.create_block();
        let tail = builder.create_block();
        let unit = builder.create_block();
        let done = builder.create_block();
        builder.append_block_param(wide, I32);
        builder.append_block_param(tail, I32);
        let zero = builder.ins().iconst(I32, 0);
        builder.ins().jump(wide, &[zero.into()]);
        builder.switch_to_block(wide);
        let at = builder.block_params(wide)[0];
        let left = builder.ins().isub(len, at);
        let enough = builder
            .ins()
            .icmp_imm(IntCC::UnsignedGreaterThanOrEqual, left, 8);
        builder.ins().brif(enough, vector, &[], tail, &[at.into()]);
        builder.switch_to_block(vector);
        builder.seal_block(vector);
        let delta = builder.ins().uextend(self.pointer_type(), at);
        let delta = builder.ins().ishl_imm(delta, 1);
        let source = builder.ins().iadd(src, delta);
        let target = builder.ins().iadd(dst, delta);
        let value = builder.ins().load(ir::types::I16X8, src_flags, source, 0);
        builder.ins().store(dst_flags, value, target, 0);
        let next = builder.ins().iadd_imm(at, 8);
        builder.ins().jump(wide, &[next.into()]);
        builder.seal_block(wide);
        builder.switch_to_block(tail);
        let at = builder.block_params(tail)[0];
        let more = builder.ins().icmp(IntCC::UnsignedLessThan, at, len);
        builder.ins().brif(more, unit, &[], done, &[]);
        builder.switch_to_block(unit);
        builder.seal_block(unit);
        let delta = builder.ins().uextend(self.pointer_type(), at);
        let delta = builder.ins().ishl_imm(delta, 1);
        let source = builder.ins().iadd(src, delta);
        let target = builder.ins().iadd(dst, delta);
        let value = builder.ins().uload16(I32, src_flags, source, 0);
        builder.ins().istore16(dst_flags, value, target, 0);
        let next = builder.ins().iadd_imm(at, 1);
        builder.ins().jump(tail, &[next.into()]);
        builder.seal_block(tail);
        builder.switch_to_block(done);
        builder.seal_block(done);
    }

    fn codec_convert(
        &mut self,
        builder: &mut FunctionBuilder,
        dst: ir::Value,
        src: ir::Value,
        len: ir::Value,
        widen: bool,
        dst_flags: ir::MemFlagsData,
        src_flags: ir::MemFlagsData,
    ) {
        let wide = builder.create_block();
        let vector = builder.create_block();
        let tail = builder.create_block();
        let byte = builder.create_block();
        let done = builder.create_block();
        builder.append_block_param(wide, I32);
        builder.append_block_param(tail, I32);
        let zero = builder.ins().iconst(I32, 0);
        builder.ins().jump(wide, &[zero.into()]);
        builder.switch_to_block(wide);
        let at = builder.block_params(wide)[0];
        let left = builder.ins().isub(len, at);
        let enough = builder
            .ins()
            .icmp_imm(IntCC::UnsignedGreaterThanOrEqual, left, 16);
        builder.ins().brif(enough, vector, &[], tail, &[at.into()]);
        builder.switch_to_block(vector);
        builder.seal_block(vector);
        let delta = builder.ins().uextend(self.pointer_type(), at);
        let twice = builder.ins().ishl_imm(delta, 1);
        let source = builder.ins().iadd(src, if widen { delta } else { twice });
        let target = builder.ins().iadd(dst, if widen { twice } else { delta });
        if widen {
            let value = builder.ins().load(ir::types::I8X16, src_flags, source, 0);
            let low = builder.ins().uwiden_low(value);
            let high = builder.ins().uwiden_high(value);
            builder.ins().store(dst_flags, low, target, 0);
            builder.ins().store(dst_flags, high, target, 16);
        } else {
            let low = builder.ins().load(ir::types::I16X8, src_flags, source, 0);
            let high = builder.ins().load(ir::types::I16X8, src_flags, source, 16);
            // Inputs are ASCII runs; the fallback truncates, so use the low
            // byte explicitly before the unsigned saturating pack.
            let mask = builder.ins().iconst(ir::types::I16, 255);
            let mask = builder.ins().splat(ir::types::I16X8, mask);
            let low = builder.ins().band(low, mask);
            let high = builder.ins().band(high, mask);
            let packed = builder.ins().unarrow(low, high);
            builder.ins().store(dst_flags, packed, target, 0);
        }
        let next = builder.ins().iadd_imm(at, 16);
        builder.ins().jump(wide, &[next.into()]);
        builder.seal_block(wide);
        builder.switch_to_block(tail);
        let at = builder.block_params(tail)[0];
        let more = builder.ins().icmp(IntCC::UnsignedLessThan, at, len);
        builder.ins().brif(more, byte, &[], done, &[]);
        builder.switch_to_block(byte);
        builder.seal_block(byte);
        let delta = builder.ins().uextend(self.pointer_type(), at);
        let twice = builder.ins().ishl_imm(delta, 1);
        let source = builder.ins().iadd(src, if widen { delta } else { twice });
        let target = builder.ins().iadd(dst, if widen { twice } else { delta });
        let value = if widen {
            builder.ins().uload8(I32, src_flags, source, 0)
        } else {
            builder.ins().uload16(I32, src_flags, source, 0)
        };
        if widen {
            builder.ins().istore16(dst_flags, value, target, 0);
        } else {
            builder.ins().istore8(dst_flags, value, target, 0);
        }
        let next = builder.ins().iadd_imm(at, 1);
        builder.ins().jump(tail, &[next.into()]);
        builder.seal_block(tail);
        builder.switch_to_block(done);
        builder.seal_block(done);
    }
}
