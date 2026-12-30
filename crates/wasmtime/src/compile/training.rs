//! An in-process shortcut for the second compilation of a measured module.
//! The recording can only supply code to its originating engine, for the
//! same Wasm and default compilation options. It cannot be deserialized.

use crate::prelude::*;
use crate::{CodeBuilder, Engine, EngineWeak, Module};
use std::sync::Arc;
use wasmtime_cranelift::BlockTemplates;
use wasmtime_environ::{BlockProfiles, BlockReuse, DefinedFuncIndex, HotCalls};

/// A counter-enabled twin of one engine. It can share machine-code emission
/// with the original engine because the two configurations differ only in
/// whether counters are inserted during emission.
#[derive(Clone)]
pub struct OffscriptTrainer {
    standard: EngineWeak,
    counting: Engine,
    assign_type_ids: bool,
    hot_calls: Option<HotCalls>,
}

/// A temporary recording for one module. It contains no live counters or
/// references to the guest. Drop it to release the memory after learning.
pub struct OffscriptRecording {
    standard: EngineWeak,
    wasm: Box<[u8]>,
    templates: Arc<BlockTemplates>,
}

impl OffscriptTrainer {
    /// Create the counting compiler for an engine that accepts measured code.
    pub fn new(standard: &Engine) -> Result<Self> {
        ensure!(
            standard.offscript_supports_block_counters(),
            "the engine must accept block counters"
        );
        Self::for_precompilation(standard)
    }

    /// Private training engine for building an uninstrumented distribution.
    /// The destination need not accept counted modules: only the trainer
    /// executes them. Check support on the trainer before measuring.
    pub fn for_precompilation(standard: &Engine) -> Result<Self> {
        let mut config = standard.config().clone();
        config.offscript_accept_block_counters(true);
        // SAFETY: only this private engine accepts the additional counters.
        // As in live training, the counters affect layout alone.
        unsafe {
            config.cranelift_flag_enable("enable_block_counters");
        }
        Ok(Self {
            standard: standard.weak(),
            counting: Engine::new(&config)?,
            assign_type_ids: false,
            hot_calls: None,
        })
    }

    /// Choose type indices in the measured code, as the final compilation will
    /// (`CodeBuilder::offscript_assign_type_ids`). Only the private engine can
    /// then load that code.
    pub fn assign_type_ids(&mut self) {
        self.assign_type_ids = true;
    }

    /// Inline `calls` in the measured code, as the final compilation will
    /// (`CodeBuilder::offscript_inline_hot_calls`). This disables recording.
    pub fn inline_hot_calls(&mut self, calls: HotCalls) {
        self.hot_calls = Some(calls);
    }

    /// The compiler used for the measured version.
    pub fn engine(&self) -> &Engine {
        &self.counting
    }

    /// Precompile a binary Wasm module with counters. The optional second
    /// result is omitted on unsupported targets, incomplete capture, or when
    /// retaining it would exceed `limit` bytes. Zero disables recording.
    pub fn precompile(
        &self,
        wasm: &[u8],
        limit: usize,
    ) -> Result<(Vec<u8>, Option<OffscriptRecording>)> {
        self.record(wasm, limit, |builder| builder.compile_module_serialized())
    }

    /// Compile a measured module for execution on the private training
    /// engine. Avoid a serialized copy of the instrumented artifact.
    pub fn compile(
        &self,
        wasm: &[u8],
        limit: usize,
    ) -> Result<(Module, Option<OffscriptRecording>)> {
        self.record(wasm, limit, |builder| builder.compile_module())
    }

    fn record<T>(
        &self,
        wasm: &[u8],
        limit: usize,
        finish: impl FnOnce(&CodeBuilder<'_>) -> Result<T>,
    ) -> Result<(T, Option<OffscriptRecording>)> {
        use target_lexicon::Architecture;
        let mut builder = CodeBuilder::new(&self.counting);
        builder.wasm_binary(wasm, None)?;
        builder.offscript_assign_type_ids(self.assign_type_ids);
        if !self.assign_type_ids {
            builder.type_ids_engine = self.standard.upgrade();
        }
        let available = limit.saturating_sub(wasm.len() + size_of::<OffscriptRecording>());
        if available == 0
            || self.hot_calls.is_some()
            || !matches!(
                self.counting.target().architecture,
                Architecture::X86_64 | Architecture::X86_64h | Architecture::Aarch64(_)
            )
        {
            // The layout made from these counts will call imports directly.
            // Compile alike here, or inlining could choose another graph.
            if self.counting.offscript_links_imports() {
                builder.block_profiles = Some(Arc::new(BlockProfiles::new(core::iter::empty::<(
                    DefinedFuncIndex,
                    u64,
                    Vec<u32>,
                )>())));
            }
            if let Some(calls) = &self.hot_calls {
                builder.offscript_inline_hot_calls(calls);
            }
            return Ok((finish(&builder)?, None));
        }
        let templates = Arc::new(BlockTemplates::new(available));
        let mut profiles =
            BlockProfiles::new(core::iter::empty::<(DefinedFuncIndex, u64, Vec<u32>)>());
        profiles.reuse = Some(BlockReuse::Record(templates.clone()));
        builder.block_profiles = Some(Arc::new(profiles));
        let artifact = finish(&builder)?;
        let recording =
            (templates.is_complete() && templates.retained_bytes() <= available).then(|| {
                OffscriptRecording {
                    standard: self.standard.clone(),
                    wasm: wasm.into(),
                    templates,
                }
            });
        Ok((artifact, recording))
    }
}

impl OffscriptRecording {
    /// Functions replayed and unsuccessful attempts, across all uses of this recording.
    pub fn replay_counts(&self) -> (usize, usize) {
        self.templates.replay_counts()
    }

    /// Size charged against the recording budget, excluding allocator overhead.
    pub fn retained_bytes(&self) -> usize {
        size_of::<Self>() + self.wasm.len() + self.templates.retained_bytes()
    }

    /// Compile the same module with a learned layout and without counters.
    /// `feedback` can pool the counts of multiple instances. Otherwise the
    /// counters are read directly from `measured`. As for any block profile,
    /// the counts affect only layout and can never select machine code.
    ///
    /// Returns an error for different Wasm or a different execution engine.
    pub fn compile_layout(
        &self,
        wasm: &[u8],
        measured: &Module,
        feedback: Option<Vec<(u32, u64, Vec<u32>)>>,
    ) -> Result<Module> {
        self.finish_layout(wasm, measured, feedback, |builder| builder.compile_module())
    }

    /// Produce the same learned layout directly as a cache image. A caller
    /// installing file-backed code can avoid registering a temporary module.
    pub fn compile_layout_serialized(
        &self,
        wasm: &[u8],
        measured: &Module,
        feedback: Option<Vec<(u32, u64, Vec<u32>)>>,
    ) -> Result<Vec<u8>> {
        self.finish_layout(wasm, measured, feedback, |builder| {
            builder.compile_module_serialized()
        })
    }

    fn finish_layout<T>(
        &self,
        wasm: &[u8],
        measured: &Module,
        feedback: Option<Vec<(u32, u64, Vec<u32>)>>,
        finish: impl FnOnce(&CodeBuilder<'_>) -> Result<T>,
    ) -> Result<T> {
        let engine = measured.engine();
        ensure!(
            self.standard
                .upgrade()
                .is_some_and(|e| Engine::same(&e, engine))
                && wasm == &*self.wasm,
            "emission recording belongs to a different module or engine"
        );
        let mut builder = self.builder(engine)?;
        match feedback {
            Some(counts) => builder.offscript_seed_layout(counts)?,
            None => builder.offscript_block_layout(measured)?,
        };
        self.replay(builder, finish)
    }

    /// Precompile the original Wasm for its original engine. A measurement
    /// from the private training engine supplies only the branch weights.
    /// Release the measured code before allocating the final artifact.
    pub fn precompile_layout(&self, measured: Module) -> Result<Vec<u8>> {
        let engine = self
            .standard
            .upgrade()
            .ok_or_else(|| format_err!("destination engine has expired"))?;
        let mut builder = self.builder(&engine)?;
        builder.offscript_block_layout(&measured)?;
        drop(measured);
        self.replay(builder, |builder| builder.compile_module_serialized())
    }

    fn builder<'a>(&'a self, engine: &'a Engine) -> Result<CodeBuilder<'a>> {
        // A fresh builder keeps quick mode, custom code limits, intrinsics
        // and other builder-local overrides out of both compilations.
        let mut builder = CodeBuilder::new(engine);
        builder.wasm_binary(&*self.wasm, None)?;
        Ok(builder)
    }

    fn replay<T>(
        &self,
        mut builder: CodeBuilder<'_>,
        finish: impl FnOnce(&CodeBuilder<'_>) -> Result<T>,
    ) -> Result<T> {
        Arc::get_mut(builder.block_profiles.as_mut().unwrap())
            .unwrap()
            .reuse = Some(BlockReuse::Replay(self.templates.clone()));
        self.templates.with_scratch(|| finish(&builder))
    }
}
