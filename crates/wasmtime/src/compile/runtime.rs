#[cfg(feature = "component-model")]
use crate::component::Component;
use crate::prelude::*;
use crate::runtime::vm::MmapVec;
use crate::{CodeBuilder, CodeMemory, Engine, Module};
use object::write::WritableBuffer;
use std::sync::Arc;
use wasmtime_environ::{
    BlockProfiles, DefinedFuncIndex, FinishedObject, FuncKey, HotCalls, ObjectBuilder,
};

impl<'a> CodeBuilder<'a> {
    /// Offscript: order the machine blocks of each function by how often they
    /// ran in `measured`, a module compiled from the same Wasm with the
    /// Cranelift setting `enable_block_counters`.
    ///
    /// This copies the counters now, and the compilation drops the copy.
    /// Nothing but the order of blocks depends on them: a function that did
    /// not run, or whose machine-block graph differs from the measured one,
    /// keeps the ordinary order. For counts to apply, all other settings that
    /// affect code must match, including [`CodeBuilder::offscript_quick`] and
    /// [`CodeBuilder::offscript_code_limit`], which disable inlining.
    ///
    /// Compiling with a layout does not use the module cache. Components are
    /// not supported.
    ///
    /// # Errors
    ///
    /// Returns an error if `measured` has no block counters.
    pub fn offscript_block_layout(&mut self, measured: &Module) -> Result<&mut Self> {
        let counters = measured
            .offscript_block_counters()
            .ok_or_else(|| format_err!("the measured module has no block counters"))?;
        // The counters can cover a whole component; find this module's.
        let module = measured.env_module().module_index;
        let (namespace, _) =
            FuncKey::DefinedWasmFunction(module, DefinedFuncIndex::from_u32(0)).into_raw_parts();
        let functions = counters
            .functions()
            .filter(|function| function.key.0 == namespace)
            .map(|function| {
                let index = DefinedFuncIndex::from_u32(function.key.1);
                (index, function.fingerprint, function.counts())
            });
        self.block_profiles = Some(Arc::new(BlockProfiles::new(functions)));
        Ok(self)
    }

    /// Seed a shared runtime from counts collected at build time: for each
    /// function its defined index, graph fingerprint and counters in slot
    /// order, as `FunctionBlockCounters` gives them for the namespace
    /// `Module::offscript_wasm_namespace`. Functions whose control-flow graphs
    /// differ keep their ordinary layout. This replaces an earlier layout.
    ///
    /// # Errors
    ///
    /// Returns an error if an index is reserved or occurs twice.
    pub fn offscript_seed_layout(
        &mut self,
        mut feedback: Vec<(u32, u64, Vec<u32>)>,
    ) -> Result<&mut Self> {
        feedback.sort_unstable_by_key(|(index, ..)| *index);
        ensure!(
            feedback.last().is_none_or(|(index, ..)| *index != u32::MAX)
                && feedback.windows(2).all(|pair| pair[0].0 != pair[1].0),
            "malformed block layout feedback"
        );
        let functions = feedback.into_iter().map(|(index, fingerprint, counts)| {
            (DefinedFuncIndex::from_u32(index), fingerprint, counts)
        });
        self.block_profiles = Some(Arc::new(BlockProfiles::new(functions)));
        Ok(self)
    }

    /// Let the counts of the layout set before also guide register allocation.
    /// Rare paths then pay for the registers they need instead of the frequent
    /// ones. The code depends on the counts, unlike the layout alone, so this
    /// is for compilations that happen once, such as a distribution's shared
    /// runtime.
    ///
    /// # Panics
    ///
    /// Panics if no layout has been set.
    pub fn offscript_guide_codegen(&mut self) -> &mut Self {
        let profiles = self.block_profiles.as_mut().expect("a block layout");
        Arc::get_mut(profiles)
            .expect("a layout of its own")
            .guide_codegen = true;
        self
    }

    /// Place `functions`, by defined index, before the others that ran.
    /// Set this after the layout, if it combines counts that do not compare.
    pub fn offscript_leading_functions(
        &mut self,
        functions: std::collections::BTreeSet<u32>,
    ) -> &mut Self {
        let profiles = self.block_profiles.as_mut().expect("a block layout");
        Arc::get_mut(profiles).expect("a layout of its own").leading = Some(functions);
        self
    }

    /// Also find out how often functions of the module called each other, from
    /// the counts of the layout set before. Compile it, and then take them with
    /// [`CodeBuilder::offscript_take_calls`]. The code is of no use.
    ///
    /// # Panics
    ///
    /// Panics if no layout has been set.
    pub fn offscript_collect_calls(&mut self) -> &mut Self {
        let profiles = self.block_profiles.as_mut().expect("a block layout");
        Arc::get_mut(profiles).expect("a layout of its own").calls = Some(Default::default());
        self
    }

    /// The caller, the callee and the number of calls, by defined index, for
    /// each direct call in the module that ran.
    pub fn offscript_take_calls(&mut self) -> Vec<(u32, u32, u64)> {
        self.block_profiles
            .as_ref()
            .and_then(|profiles| profiles.calls.as_ref())
            .map(|calls| core::mem::take(&mut *calls.lock().unwrap()))
            .unwrap_or_default()
    }

    /// Inline `calls` beyond the ordinary limits. Set this after the layout.
    /// Counters only apply to a compilation with the same calls.
    pub fn offscript_inline_hot_calls(&mut self, calls: &HotCalls) -> &mut Self {
        let profiles = self.block_profiles.get_or_insert_with(|| {
            Arc::new(BlockProfiles::new(core::iter::empty::<(
                DefinedFuncIndex,
                u64,
                Vec<u32>,
            )>()))
        });
        Arc::get_mut(profiles)
            .expect("a layout of its own")
            .hot_calls = calls.clone();
        self
    }

    /// Give this module's GC types indices now, as
    /// [`CodeBuilder::offscript_assign_type_ids`] does for its compilation,
    /// and keep them until the result is dropped. What the engine compiles in
    /// the meantime can then load before, after or without this module.
    pub fn offscript_hold_type_ids(&self) -> Result<Option<crate::OffscriptTypeIds>> {
        let wasm = self.get_wasm()?;
        // Later sections do not define types.
        let mut end = wasm.len();
        for payload in wasmparser::Parser::new(0).parse_all(&wasm) {
            if let wasmparser::Payload::TypeSection(section) = payload? {
                end = usize::try_from(section.range().end)?;
                break;
            }
        }
        let wasm = &wasm[..end];
        let mut validator = wasmparser::Validator::new_with_features(self.engine.features());
        let mut parser = wasmparser::Parser::new(0);
        parser.set_features(*validator.features());
        let mut types = wasmtime_environ::ModuleTypesBuilder::new(&validator);
        wasmtime_environ::ModuleEnvironment::new(
            self.engine.tunables(),
            &mut validator,
            &mut types,
            wasmtime_environ::StaticModuleIndex::from_u32(0),
        )
        .translate(parser, wasm)?;
        let engine = self.type_ids().engine;
        Ok(engine.offscript_type_ids(types.module_types(), true)?.1)
    }

    fn compile_cached<T, S>(
        &self,
        build_artifacts: fn(
            &Engine,
            &[u8],
            Option<&[u8]>,
            Option<&str>,
            &S,
        ) -> Result<(MmapVecWrapper, Option<T>)>,
        state: &S,
    ) -> Result<(Arc<CodeMemory>, Option<T>)> {
        let wasm = self.get_wasm()?;
        let dwarf_package = self.get_dwarf_package();
        let unsafe_intrinsics_import = self.get_unsafe_intrinsics_import();

        self.engine
            .check_compatible_with_native_host()
            .context("compilation settings are not compatible with the native host")?;

        #[cfg(feature = "cache")]
        {
            let state = (
                crate::compile::HashedEngineCompileEnv(self.engine),
                // Offscript: quick and fully optimized code differ.
                self.quick && self.engine.offscript_has_quick_compiler(),
                &wasm,
                &dwarf_package,
                &unsafe_intrinsics_import,
                // Don't hash this as it's just its own "pure" function pointer.
                NotHashed(build_artifacts),
                // Don't hash the FinishedObject state: this contains
                // things like required runtime alignment, and does
                // not impact the compilation result itself.
                NotHashed(state),
            );
            let (code, info_and_types) =
                wasmtime_cache::ModuleCacheEntry::new("wasmtime", self.engine.cache())
                    .get_data_raw(
                        &state,
                        // Cache miss, compute the actual artifacts
                        |(
                            engine,
                            _quick,
                            wasm,
                            dwarf_package,
                            unsafe_intrinsics_import,
                            build_artifacts,
                            state,
                        )|
                         -> Result<_> {
                            let (mmap, info) = (build_artifacts.0)(
                                engine.0,
                                wasm,
                                dwarf_package.as_deref(),
                                **unsafe_intrinsics_import,
                                state.0,
                            )?;
                            let code = publish_mmap(engine.0, mmap.0)?;
                            Ok((code, info))
                        },
                        // Implementation of how to serialize artifacts
                        |(_engine, _, _wasm, _, _, _, _), (code, _info_and_types)| {
                            code.pristine_image().ok()
                        },
                        // Cache hit, deserialize the provided artifacts
                        |(engine, _, wasm, _, _, _, _), serialized_bytes| {
                            let kind = if wasmparser::Parser::is_component(&wasm) {
                                wasmtime_environ::ObjectKind::Component
                            } else {
                                wasmtime_environ::ObjectKind::Module
                            };
                            let code = engine.0.load_code_bytes(&serialized_bytes, kind).ok()?;
                            Some((code, None))
                        },
                    )?;
            return Ok((code, info_and_types));

            struct NotHashed<T>(T);

            impl<T> std::hash::Hash for NotHashed<T> {
                fn hash<H: std::hash::Hasher>(&self, _hasher: &mut H) {}
            }
        }

        #[cfg(not(feature = "cache"))]
        {
            let (mmap, info_and_types) = build_artifacts(
                self.engine,
                &wasm,
                dwarf_package.as_deref(),
                unsafe_intrinsics_import,
                state,
            )?;
            let code = publish_mmap(self.engine, mmap.0)?;
            return Ok((code, info_and_types));
        }
    }

    /// Same as [`CodeBuilder::compile_module_serialized`] except that a
    /// [`Module`](crate::Module) is produced instead.
    ///
    /// Note that this method will cache compilations if the `cache` feature is
    /// enabled and turned on in [`Config`](crate::Config).
    pub fn compile_module(&self) -> Result<Module> {
        ensure!(
            self.get_unsafe_intrinsics_import().is_none(),
            "`CodeBuilder::expose_unsafe_intrinsics` can only be used with components"
        );

        #[cfg(feature = "compile-time-builtins")]
        ensure!(
            self.get_compile_time_builtins().is_empty(),
            "compile-time builtins can only be used with components"
        );

        let custom_alignment = self.custom_alignment();
        ensure!(
            !self.author_gc || self.code_limit.is_some(),
            "author GC requires bounded compilation"
        );
        // Neither an explicit code limit nor a block profile forms part of
        // the normal module cache key. Both require a fresh compilation.
        // So do constant type indices, which hold until the module is loaded.
        let fixed_type_ids = self.engine.config().reserved_type_ids != 0;
        #[cfg(feature = "cache")]
        let fixed_type_ids = fixed_type_ids && self.engine.cache().is_none();
        if self.code_limit.is_some() || self.block_profiles.is_some() || fixed_type_ids {
            let type_ids = self.type_ids();
            self.engine
                .check_compatible_with_native_host()
                .context("compilation settings are not compatible with the native host")?;
            let wasm = self.get_wasm()?;
            let (mmap, info) = super::build_module_artifacts::<MmapVecWrapper>(
                self.engine,
                &wasm,
                self.get_dwarf_package(),
                &custom_alignment,
                self.quick,
                self.code_limit,
                self.author_gc,
                self.block_profiles.clone(),
                &type_ids,
                #[cfg(feature = "stack-switching")]
                self.owned_continuations,
            )?;
            let code = publish_mmap(self.engine, mmap.0)?;
            let module = Module::from_parts(self.engine, code, info)?;
            #[cfg(feature = "stack-switching")]
            let module = if self.owned_continuations {
                module.private_continuation_adapter()?
            } else {
                module
            };
            return Ok(module);
        }
        // Offscript: `CodeBuilder::offscript_quick`, through the build
        // function, which cannot capture it.
        let build: fn(&Engine, &[u8], Option<&[u8]>, Option<&str>, &_) -> _ = if self.quick {
            |engine, wasm, dwarf, unsafe_intrinsics_import, state| {
                assert!(unsafe_intrinsics_import.is_none());
                super::build_module_artifacts(
                    engine,
                    wasm,
                    dwarf,
                    state,
                    true,
                    None,
                    false,
                    None,
                    &super::TypeIds::new(engine, false),
                    #[cfg(feature = "stack-switching")]
                    false,
                )
            }
        } else {
            |engine, wasm, dwarf, unsafe_intrinsics_import, state| {
                assert!(unsafe_intrinsics_import.is_none());
                super::build_module_artifacts(
                    engine,
                    wasm,
                    dwarf,
                    state,
                    false,
                    None,
                    false,
                    None,
                    &super::TypeIds::new(engine, false),
                    #[cfg(feature = "stack-switching")]
                    false,
                )
            }
        };
        let (code, info_and_types) = self.compile_cached(build, &custom_alignment)?;
        Module::from_parts(self.engine, code, info_and_types)
    }

    /// Same as [`CodeBuilder::compile_module`] except that it compiles a
    /// [`Component`] instead of a module.
    #[cfg(feature = "component-model")]
    pub fn compile_component(&self) -> Result<Component> {
        ensure!(self.block_profiles.is_none(), "only modules support a block layout");
        let custom_alignment = self.custom_alignment();
        let (code, artifacts) = self.compile_cached(
            |engine, wasm, dwarf, unsafe_intrinsics_import, state| {
                super::build_component_artifacts(
                    engine,
                    wasm,
                    dwarf,
                    unsafe_intrinsics_import,
                    state,
                )
            },
            &custom_alignment,
        )?;
        Component::from_parts(self.engine, code, artifacts)
    }

    fn custom_alignment(&self) -> CustomAlignment {
        CustomAlignment {
            alignment: self
                .engine
                .custom_code_memory()
                .map(|c| c.required_alignment())
                .unwrap_or(1),
        }
    }
}

fn publish_mmap(engine: &Engine, mmap: MmapVec) -> Result<Arc<CodeMemory>> {
    let mut code = CodeMemory::new(engine, mmap)?;
    code.publish()?;
    Ok(Arc::new(code))
}

pub(crate) struct MmapVecWrapper(pub MmapVec);

/// Custom alignment requirements from the Engine for
/// produced-at-runtime-in-memory code artifacts.
pub(crate) struct CustomAlignment {
    alignment: usize,
}

impl FinishedObject for MmapVecWrapper {
    type State = CustomAlignment;
    fn finish_object(obj: ObjectBuilder<'_>, align: &CustomAlignment) -> Result<Self> {
        let mut result = ObjectMmap::default();
        result.alignment = align.alignment;
        return match obj.finish(&mut result) {
            Ok(()) => {
                assert!(result.mmap.is_some(), "no reserve");
                let mmap = result.mmap.expect("reserve not called");
                assert_eq!(mmap.len(), result.len);
                Ok(MmapVecWrapper(mmap))
            }
            Err(e) => match result.err.take() {
                Some(original) => Err(original.context(e)),
                None => Err(e),
            },
        };

        /// Helper struct to implement the `WritableBuffer` trait from the `object`
        /// crate.
        ///
        /// This enables writing an object directly into an mmap'd memory so it's
        /// immediately usable for execution after compilation. This implementation
        /// relies on a call to `reserve` happening once up front with all the needed
        /// data, and the mmap internally does not attempt to grow afterwards.
        #[derive(Default)]
        struct ObjectMmap {
            mmap: Option<MmapVec>,
            len: usize,
            alignment: usize,
            err: Option<Error>,
        }

        impl WritableBuffer for ObjectMmap {
            fn reserve(&mut self, additional: u64) -> Result<(), ()> {
                assert!(self.mmap.is_none(), "cannot reserve twice");
                self.mmap =
                    match MmapVec::with_capacity_and_alignment(additional as usize, self.alignment)
                    {
                        Ok(mmap) => Some(mmap),
                        Err(e) => {
                            self.err = Some(e);
                            return Err(());
                        }
                    };
                Ok(())
            }

            fn write_zeros(&mut self, additional: u64) {
                self.len += additional as usize;
            }

            fn write_bytes(&mut self, val: &[u8]) {
                let mmap = self.mmap.as_mut().expect("write before reserve");
                // SAFETY: the `mmap` has not be made readonly yet so it should
                // be safe to mutate it.
                unsafe {
                    mmap.as_mut_slice()[self.len..][..val.len()].copy_from_slice(val);
                }
                self.len += val.len();
            }
        }
    }
}
