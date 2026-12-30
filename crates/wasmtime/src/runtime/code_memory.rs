//! Memory management for executable code.

use crate::Engine;
use crate::error::OutOfMemory;
use crate::prelude::*;
use crate::runtime::import_links::ImportLinks;
#[cfg(has_import_links)]
use crate::runtime::import_links::{ImportLinkBudget, Plan};
use crate::runtime::vm::MmapVec;
use alloc::sync::Arc;
use core::ops::Range;
use core::sync::atomic::AtomicU32;
use object::read::elf::SectionTable;
use object::{LittleEndian, SectionIndex, U32};
use object::{
    elf::{FileHeader64, SectionHeader64},
    endian::Endianness,
    read::elf::{FileHeader as _, SectionHeader as _},
};
use wasmtime_environ::{BlockCounterIndex, StaticModuleIndex};
use wasmtime_environ::{CompiledTrap, lookup_trap_code, obj};
use wasmtime_unwinder::ExceptionTable;

/// Management of executable memory within a `MmapVec`
///
/// This type consumes ownership of a region of memory and will manage the
/// executable permissions of the contained JIT code as necessary.
pub struct CodeMemory {
    mmap: MmapVec,
    // Host-only permissions, never serialized or read from Wasm metadata.
    pub(crate) offscript_trap_source: core::sync::atomic::AtomicBool,
    pub(crate) offscript_trap_boundary: core::sync::atomic::AtomicU32,
    #[cfg(has_host_compiler_backend)]
    unwind_registration: Option<crate::runtime::vm::UnwindRegistration>,
    #[cfg(feature = "debug-builtins")]
    debug_registration: Option<crate::runtime::vm::GdbJitImageRegistration>,
    published: bool,
    registered: bool,
    enable_branch_protection: bool,
    needs_executable: bool,
    #[cfg(feature = "debug-builtins")]
    has_native_debug_info: bool,
    custom_code_memory: Option<Arc<dyn CustomCodeMemory>>,

    /// Offscript: the copy of `text` and `unwind` that runs instead of the one
    /// in `mmap`.
    #[cfg(has_near_code)]
    near_text: Option<crate::runtime::vm::near_text::TextLease>,

    // Ranges within `self.mmap` of where the particular sections lie.
    text: Range<usize>,
    unwind: Range<usize>,
    trap_data: Range<usize>,
    wasm_data: Range<usize>,
    address_map_data: Range<usize>,
    stack_map_data: Range<usize>,
    exception_data: Range<usize>,
    frame_tables_data: Range<usize>,
    func_name_data: Range<usize>,
    info_data: Range<usize>,
    func_locs: Range<usize>,
    text_order: Range<usize>,
    module_names: Range<usize>,
    wasm_dwarf: Range<usize>,
    wasm_bytecode: Range<usize>,
    wasm_bytecode_ends: Range<usize>,
    /// Offscript: the index section, and the writable pages after `text`.
    block_counter_index: Range<usize>,
    block_counters: Range<usize>,
    /// Offscript: the section of calls that can bypass their import slot.
    import_link_rows: Range<usize>,
    /// Offscript: what such calls were bound to before this was published.
    /// Declared after `mmap`, so it outlives the mapping.
    import_links: Option<ImportLinks>,
}

impl Drop for CodeMemory {
    fn drop(&mut self) {
        // If there is a custom code memory handler, restore the
        // original (non-executable) state of the memory.
        //
        // We do this rather than invoking `unpublish()` because we
        // want to skip the mprotect() if we natively own the mmap and
        // are going to munmap soon anyway.
        if let Some(mem) = self.custom_code_memory.as_ref() {
            if self.published && self.needs_executable {
                let text = self.text();
                mem.unpublish_executable(text.as_ptr(), text.len())
                    .expect("Executable memory unpublish failed");
            }
        }

        // Drop the registrations before `self.mmap` since they (implicitly) refer to it.
        #[cfg(has_host_compiler_backend)]
        let _ = self.unwind_registration.take();
        #[cfg(feature = "debug-builtins")]
        let _ = self.debug_registration.take();
    }
}

fn _assert() {
    fn _assert_send_sync<T: Send + Sync>() {}
    _assert_send_sync::<CodeMemory>();
}

/// Interface implemented by an embedder to provide custom
/// implementations of code-memory protection and execute permissions.
pub trait CustomCodeMemory: Send + Sync {
    /// The minimal alignment granularity for an address region that
    /// can be made executable.
    ///
    /// Wasmtime does not assume the system page size for this because
    /// custom code-memory protection can be used when all other uses
    /// of virtual memory are disabled.
    fn required_alignment(&self) -> usize;

    /// Publish a region of memory as executable.
    ///
    /// This should update permissions from the default RW
    /// (readable/writable but not executable) to RX
    /// (readable/executable but not writable), enforcing W^X
    /// discipline.
    ///
    /// If the platform requires any data/instruction coherence
    /// action, that should be performed as part of this hook as well.
    ///
    /// `ptr` and `ptr.offset(len)` are guaranteed to be aligned as
    /// per `required_alignment()`.
    fn publish_executable(&self, ptr: *const u8, len: usize) -> crate::Result<()>;

    /// Unpublish a region of memory.
    ///
    /// This should perform the opposite effect of `make_executable`,
    /// switching a range of memory back from RX (readable/executable)
    /// to RW (readable/writable). It is guaranteed that no code is
    /// running anymore from this region.
    ///
    /// `ptr` and `ptr.offset(len)` are guaranteed to be aligned as
    /// per `required_alignment()`.
    fn unpublish_executable(&self, ptr: *const u8, len: usize) -> crate::Result<()>;
}

impl CodeMemory {
    /// Creates a new `CodeMemory` by taking ownership of the provided
    /// `MmapVec`.
    ///
    /// The returned `CodeMemory` manages the internal `MmapVec` and the
    /// `publish` method is used to actually make the memory executable.
    pub fn new(engine: &Engine, mmap: MmapVec) -> Result<Self> {
        let mmap_data = &*mmap;
        let header = FileHeader64::<Endianness>::parse(mmap_data)
            .map_err(obj::ObjectCrateErrorWrapper)
            .context("failed to parse precompiled artifact as an ELF")?;
        let endian = header
            .endian()
            .context("failed to parse header endianness")?;

        let section_headers = header
            .section_headers(endian, mmap_data)
            .context("failed to parse section headers")?;
        let strings = header
            .section_strings(endian, mmap_data, section_headers)
            .context("failed to parse strings table")?;
        let sections = header
            .sections(endian, mmap_data)
            .context("failed to parse sections table")?;

        let mut text = 0..0;
        let mut unwind = 0..0;
        let mut enable_branch_protection = None;
        let mut needs_executable = true;
        #[cfg(feature = "debug-builtins")]
        let mut has_native_debug_info = false;
        let mut trap_data = 0..0;
        let mut exception_data = 0..0;
        let mut frame_tables_data = 0..0;
        let mut wasm_data = 0..0;
        let mut address_map_data = 0..0;
        let mut stack_map_data = 0..0;
        let mut func_name_data = 0..0;
        let mut info_data = 0..0;
        let mut func_locs = 0..0;
        let mut text_order = 0..0;
        let mut module_names = 0..0;
        let mut wasm_dwarf = 0..0;
        let mut wasm_bytecode = 0..0;
        let mut wasm_bytecode_ends = 0..0;
        let mut block_counter_index = 0..0;
        let mut import_link_rows = 0..0;
        for section_header in sections.iter() {
            let data = section_header
                .data(endian, mmap_data)
                .map_err(obj::ObjectCrateErrorWrapper)?;
            let name = section_name(endian, strings, section_header)?;
            let range = subslice_range(data, &mmap);

            // Double-check that sections are all aligned properly.
            let section_align = usize::try_from(section_header.sh_addralign(endian))?;
            if section_align != 0 && data.len() != 0 {
                let section_offset = data.as_ptr().addr() - mmap.as_ptr().addr();
                ensure!(
                    section_offset % section_align == 0,
                    "section {name:?} isn't aligned to {section_align:#x}",
                );
            }

            // Check that we don't have any relocations, which would make
            // loading precompiled Wasm modules slower and also force them to
            // get paged into memory from disk.
            //
            // We avoid using things like Cranelift's `floor`, `ceil`,
            // etc... operators in the Wasm-to-CLIF translator specifically to
            // avoid having to do any relocations here. This also ensures that
            // all builtins use the same trampoline mechanism.
            //
            // We do, however, allow relocations in `.debug_*` DWARF sections.
            if let Some(target_section) = reloc_section_target(&sections, section_header, endian)? {
                let target_name = section_name(endian, strings, target_section)?;
                ensure!(
                    target_name.starts_with(".debug_"),
                    "section {target_name:?} has unexpected relocations \
                     (defined in section {name:?})",
                );
            }

            match name {
                obj::ELF_WASM_BTI => match data.len() {
                    1 => enable_branch_protection = Some(data[0] != 0),
                    _ => bail!("invalid {name:?} section"),
                },
                ".text" => {
                    text = range;

                    if section_header
                        .sh_flags(endian)
                        .contains(obj::SH_WASMTIME_NOT_EXECUTED)
                    {
                        needs_executable = false;
                    }
                }
                #[cfg(has_host_compiler_backend)]
                crate::runtime::vm::UnwindRegistration::SECTION_NAME => unwind = range,
                obj::ELF_WASM_DATA => wasm_data = range,
                obj::ELF_WASMTIME_ADDRMAP => address_map_data = range,
                obj::ELF_WASMTIME_STACK_MAP => stack_map_data = range,
                obj::ELF_WASMTIME_TRAPS => trap_data = range,
                obj::ELF_WASMTIME_EXCEPTIONS => exception_data = range,
                obj::ELF_WASMTIME_FRAMES => frame_tables_data = range,
                obj::ELF_NAME_DATA => func_name_data = range,
                obj::ELF_WASMTIME_INFO => info_data = range,
                obj::ELF_WASMTIME_FUNC_LOCS => func_locs = range,
                obj::ELF_WASMTIME_TEXT_ORDER => text_order = range,
                obj::ELF_WASMTIME_MODULE_NAMES => module_names = range,
                obj::ELF_WASMTIME_DWARF => wasm_dwarf = range,
                obj::ELF_WASMTIME_WASM_BYTECODE => wasm_bytecode = range,
                obj::ELF_WASMTIME_WASM_BYTECODE_ENDS => wasm_bytecode_ends = range,
                obj::ELF_WASMTIME_BLOCK_COUNTERS => block_counter_index = range,
                obj::ELF_WASMTIME_IMPORT_LINKS => import_link_rows = range,

                #[cfg(feature = "debug-builtins")]
                ".debug_info" => has_native_debug_info = true,

                // These sections are expected, but we do not need to retain any
                // info about them.
                "" | ".symtab" | ".strtab" | ".shstrtab" | ".xdata" | obj::ELF_WASM_ENGINE => {
                    log::debug!("ignoring section {name:?}")
                }
                _ if name.starts_with(".debug_") || name.starts_with(".rela.debug_") => {
                    log::debug!("ignoring debug section {name:?}")
                }

                _ => bail!("unexpected section {name:?} in Wasm compilation artifact"),
            }
        }

        // From here on `text` is only the code: the counters that end the
        // section are never executable.
        let mut block_counters = 0..0;
        if !block_counter_index.is_empty() {
            block_counters = block_counter_pages(
                engine,
                &mmap,
                &text,
                &mmap[block_counter_index.clone()],
                needs_executable,
            )?;
            text.end = block_counters.start;
        }

        // Silence unused `mut` warning.
        #[cfg(not(has_host_compiler_backend))]
        let _ = &mut unwind;

        // Ensure that the exception table is well-formed. This parser
        // construction is cheap: it reads the header and validates
        // ranges but nothing else. We do this only in debug-assertion
        // builds because we otherwise require for safety that the
        // compiled artifact is as-produced-by this version of
        // Wasmtime, and we should always produce a correct exception
        // table (i.e., we are not expecting untrusted data here).
        if cfg!(debug_assertions) {
            let _ = ExceptionTable::parse(&mmap[exception_data.clone()])?;
        }

        Ok(Self {
            mmap,
            import_link_rows,
            import_links: None,
            #[cfg(has_near_code)]
            near_text: None,
            #[cfg(has_host_compiler_backend)]
            unwind_registration: None,
            #[cfg(feature = "debug-builtins")]
            debug_registration: None,
            published: false,
            registered: false,
            offscript_trap_source: core::sync::atomic::AtomicBool::new(false),
            offscript_trap_boundary: core::sync::atomic::AtomicU32::new(u32::MAX),
            enable_branch_protection: enable_branch_protection
                .ok_or_else(|| format_err!("missing `{}` section", obj::ELF_WASM_BTI))?,
            needs_executable,
            #[cfg(feature = "debug-builtins")]
            has_native_debug_info,
            custom_code_memory: engine.custom_code_memory().cloned(),
            text,
            unwind,
            trap_data,
            address_map_data,
            stack_map_data,
            exception_data,
            frame_tables_data,
            func_name_data,
            wasm_dwarf,
            info_data,
            func_locs,
            text_order,
            module_names,
            wasm_data,
            wasm_bytecode,
            wasm_bytecode_ends,
            block_counter_index,
            block_counters,
        })
    }

    /// Returns the underlying `MmapVec`, for its address, length and file.
    ///
    /// Do not dereference it to a slice: block counters may be changing.
    #[inline]
    pub(crate) fn mmap(&self) -> &MmapVec {
        &self.mmap
    }

    /// Closes the file this image was mapped from if nothing will use it, so
    /// that a loaded artifact does not hold a file descriptor for its lifetime.
    ///
    /// `modules` are all modules in this image. The file is kept if
    ///
    /// * a memory of one of them may be initialized by mapping it, or
    /// * stores make private copies of the code, which map it again, or
    /// * this image is already shared, so call this before cloning `this`.
    pub(crate) fn release_unneeded_file<'a>(
        this: &mut Arc<Self>,
        engine: &Engine,
        modules: impl IntoIterator<Item = &'a wasmtime_environ::Module>,
    ) {
        #[cfg(all(feature = "std", not(windows)))]
        if this.mmap.original_file().is_some()
            && !crate::code::StoreCode::needs_private_copy(engine)
            && !modules
                .into_iter()
                .any(|module| crate::runtime::vm::ModuleMemoryImages::may_use_file(engine, module))
            && let Some(this) = Arc::get_mut(this)
        {
            this.mmap.release_original_file();
        }
        #[cfg(not(all(feature = "std", not(windows))))]
        let _ = (this, engine, modules);
    }

    /// Returns one of the ranges found by `new`.
    #[inline]
    fn section(&self, range: &Range<usize>) -> &[u8] {
        // SAFETY: once published, only the block counters are ever written
        // while shared. They are not part of `text`, and other sections of an
        // artifact are disjoint from it.
        unsafe { self.mmap.slice(range.clone()) }
    }

    /// Returns the address range of the whole image. With block counters, do
    /// not turn it into a slice.
    pub(crate) fn image_range(&self) -> Range<*const u8> {
        self.mmap.image_range()
    }

    /// Offscript: moves up to `limit` bytes from the front of the published
    /// code to huge pages. Returns how many bytes that was.
    pub(crate) fn offscript_use_huge_pages(&self, limit: usize) -> usize {
        #[cfg(has_near_code)]
        if self.published
            && self.needs_executable
            && self.custom_code_memory.is_none()
            && self.mmap.supports_virtual_memory()
            && self.block_counters.is_empty()
        {
            let image = self.image_range();
            let text = self.text().as_ptr_range();
            // SAFETY: `publish` made the image read-only and the text also
            // executable. Without block counters that only changes through
            // `&mut self`. `mmap` unmaps all of it, whatever is mapped there.
            return unsafe {
                crate::runtime::vm::huge_code::back_with_huge_pages(
                    image.start.expose_provenance()..image.end.addr(),
                    text.start.addr()..text.end.addr(),
                    limit,
                )
            };
        }
        let _ = limit;
        0
    }

    /// Returns the whole image, block counters included.
    ///
    /// # Safety
    ///
    /// None of this code may run while the slice is alive.
    pub(crate) unsafe fn image_before_execution(&self) -> &[u8] {
        // SAFETY: only the code itself writes to a published image.
        unsafe { self.mmap.slice(0..self.mmap.len()) }
    }

    /// Copies the image as it was compiled. Use this to store it: block
    /// counters change while code runs, and are zero in every artifact.
    ///
    /// Calls linked to another module are also restored: their distances mean
    /// nothing in another image or process.
    pub fn pristine_image(&self) -> Result<Vec<u8>, OutOfMemory> {
        let counters = &self.block_counters;
        let len = self.mmap.len();
        let mut image = Vec::new();
        image
            .try_reserve_exact(len)
            .map_err(|_| OutOfMemory::new(len))?;
        image.extend_from_slice(self.section(&(0..counters.start)));
        image.resize(counters.end, 0);
        image.extend_from_slice(self.section(&(counters.end..len)));
        if self.import_links.is_some() {
            for (site, stub, _) in self.import_link_rows() {
                let at = self.text.start + site;
                image[at..at + 4].copy_from_slice(&stub_distance(site, stub));
            }
        }
        Ok(image)
    }

    /// Each call that can bypass its import slot: the text offsets of its
    /// distance field and of its stub, and the vmctx offset of the slot.
    fn import_link_rows(&self) -> impl Iterator<Item = (usize, usize, u32)> + '_ {
        let rows = self.section(&self.import_link_rows).chunks_exact(12);
        rows.map(|row| {
            let word = |i: usize| u32::from_le_bytes(row[i..i + 4].try_into().unwrap());
            (word(0) as usize, word(4) as usize, word(8))
        })
    }

    /// Offscript: the functions that calls in this image go straight to. `None`
    /// if all go through the import slots, so that it suits any instance.
    #[inline]
    pub(crate) fn offscript_import_links(&self) -> Option<&ImportLinks> {
        self.import_links.as_ref()
    }

    /// Offscript: whether `offscript_link_imports` may be used. Counting code is
    /// about to be replaced, and an engine for debugging runs private copies.
    #[cfg(has_import_links)]
    pub(crate) fn offscript_can_link(&self, engine: &Engine) -> bool {
        !self.published
            && self.import_links.is_none()
            && !self.import_link_rows.is_empty()
            && self.block_counter_index.is_empty()
            && self.needs_executable
            && self.custom_code_memory.is_none()
            && !engine.tunables().debug_guest
            && self.mmap.supports_virtual_memory()
    }

    /// Offscript: let calls that have a row in the image go straight to
    /// `callees`, the code address of each function import where it is known.
    /// `first_slot` is the vmctx offset of the first import, and `pin` keeps
    /// the code at those addresses mapped.
    ///
    /// Requires `offscript_can_link`. The image is not executable yet and
    /// nothing else has seen it, so these are ordinary writes. If this fails,
    /// discard the image.
    #[cfg(has_import_links)]
    pub(crate) fn offscript_link_imports(
        &mut self,
        budget: &Arc<ImportLinkBudget>,
        first_slot: u32,
        callees: &[Option<usize>],
        pin: Arc<dyn core::any::Any + Send + Sync>,
    ) -> Result<Plan> {
        assert!(!self.published && self.import_links.is_none());
        let len = self.text.len();
        let stride = core::mem::size_of::<crate::runtime::vm::VMFunctionImport>() as u32;
        let mut rows = Vec::new();
        for (site, stub, slot) in self.import_link_rows() {
            let offset = slot.wrapping_sub(first_slot);
            let import = offset / stride;
            ensure!(
                site + 4 <= len
                    && stub < len
                    && slot >= first_slot
                    && offset % stride == 0
                    && (import as usize) < callees.len(),
                "malformed import link"
            );
            rows.push((site, stub, import));
        }
        let page = crate::runtime::vm::host_page_size();
        let base = self.text().as_ptr().addr();
        let mut plan = Plan::new(&rows, base, page, callees, budget);
        // From here on dropping the image also returns the charge.
        self.import_links = plan.take_links(page, budget, pin);
        if plan.writes.is_empty() {
            return Ok(plan);
        }
        let text = self.text_mut();
        for &(site, stub, distance) in &plan.writes {
            let field = &mut text[site..site + 4];
            ensure!(*field == stub_distance(site, stub), "malformed import link");
            field.copy_from_slice(&distance.to_le_bytes());
        }
        Ok(plan)
    }

    /// Offscript: the live block counters, if this code has any.
    pub fn block_counters(&self) -> Option<crate::BlockCounters<'_>> {
        if self.block_counter_index.is_empty() {
            return None;
        }
        let index = BlockCounterIndex::parse(self.section(&self.block_counter_index))
            .expect("checked when loaded");
        let len = index.text_range().expect("checked when loaded").len();
        // SAFETY: `block_counter_pages` checked that these pages are inside
        // the image and aligned, and they stay mapped as long as `self`. The
        // pointer comes from the mapping, not from a shared slice, and no
        // slice covers these pages while code can run. Compiled code only
        // uses aligned 32-bit loads and stores here, which are indivisible on
        // x86-64 and AArch64 and so equal to relaxed atomic ones.
        let counts = unsafe {
            let base = self.mmap.as_ptr().add(self.block_counters.start);
            core::slice::from_raw_parts(base.cast::<AtomicU32>(), len / 4)
        };
        Some(crate::BlockCounters::new(index, counts))
    }

    /// Returns the contents of the text section of the ELF executable this
    /// represents.
    #[inline]
    pub fn text(&self) -> &[u8] {
        #[cfg(has_near_code)]
        if let Some(near) = &self.near_text {
            // SAFETY: the lease has the whole text, and it only changes
            // through `&mut self`.
            return unsafe { core::slice::from_raw_parts(near.as_ptr(), self.text.len()) };
        }
        self.section(&self.text)
    }

    /// Offscript: runs the code from the engine's range for code, where it can
    /// move to huge pages later. The code in the image is not used then. Does
    /// nothing if that is not possible.
    pub(crate) fn offscript_use_near_text(&mut self, engine: &Engine) {
        #[cfg(has_near_code)]
        if !self.published
            && self.import_links.is_none()
            && self.block_counter_index.is_empty()
            && self.needs_executable
            && self.custom_code_memory.is_none()
            && !engine.tunables().debug_guest
            && !self.text.is_empty()
            && self.mmap.supports_virtual_memory()
            && let Some(file) = self.mmap.original_file()
        {
            // Unwind information has the distance to the code it describes, so
            // it comes along.
            let page = crate::runtime::vm::host_page_size();
            let mut end = self.text.end;
            if !self.unwind.is_empty() {
                if self.unwind.start != end.next_multiple_of(page) {
                    return;
                }
                end = self.unwind.end;
            }
            if self.text.start % page == 0 {
                self.near_text = engine.near_text(file, self.text.start, end - self.text.start);
            }
        }
        let _ = engine;
    }

    /// The `.eh_frame` at a fixed distance from `text()`.
    #[cfg(has_host_compiler_backend)]
    fn unwind_info(&self) -> *const u8 {
        #[cfg(has_near_code)]
        if let Some(near) = &self.near_text {
            return near.as_ptr().wrapping_add(self.unwind.start - self.text.start);
        }
        self.section(&self.unwind).as_ptr()
    }

    /// Returns the contents of the `ELF_WASMTIME_DWARF` section.
    #[inline]
    pub fn wasm_dwarf(&self) -> &[u8] {
        self.section(&self.wasm_dwarf)
    }

    /// Returns the data in the `ELF_NAME_DATA` section.
    #[inline]
    pub fn func_name_data(&self) -> &[u8] {
        self.section(&self.func_name_data)
    }

    /// Returns the concatenated list of all data associated with this wasm
    /// module.
    ///
    /// This is used for initialization of memories and all data ranges stored
    /// in a `Module` are relative to the slice returned here.
    #[inline]
    pub fn wasm_data(&self) -> &[u8] {
        self.section(&self.wasm_data)
    }

    /// Returns the encoded address map section used to pass to
    /// `wasmtime_environ::lookup_file_pos`.
    #[inline]
    pub fn address_map_data(&self) -> &[u8] {
        self.section(&self.address_map_data)
    }

    /// Returns the encoded stack map section used to pass to
    /// `wasmtime_environ::StackMap::lookup`.
    pub fn stack_map_data(&self) -> &[u8] {
        self.section(&self.stack_map_data)
    }

    /// Returns the encoded exception-tables section to pass to
    /// `wasmtime_unwinder::ExceptionTable::parse`.
    pub fn exception_tables(&self) -> &[u8] {
        self.section(&self.exception_data)
    }

    /// Returns the encoded frame-tables section to pass to
    /// `wasmtime_environ::FrameTable::parse`.
    pub fn frame_tables(&self) -> &[u8] {
        self.section(&self.frame_tables_data)
    }

    /// Returns the concatenated Wasm bytecode section, or an empty slice if
    /// the artifact was not compiled with `guest-debug` enabled.
    pub fn wasm_bytecode(&self) -> &[u8] {
        self.section(&self.wasm_bytecode)
    }

    /// Returns the Wasm bytecode section end-offset array.
    pub fn wasm_bytecode_ends(&self) -> &[u8] {
        self.section(&self.wasm_bytecode_ends)
    }

    /// Returns the contents of the `ELF_WASMTIME_INFO` section, or an empty
    /// slice if it wasn't found.
    #[inline]
    pub fn wasmtime_info(&self) -> &[u8] {
        self.section(&self.info_data)
    }

    /// Packed module names, if emitted by this artifact version.
    pub fn module_names(&self) -> Option<&[u8]> {
        (!self.module_names.is_empty()).then(|| self.section(&self.module_names))
    }

    /// Aligned fixed-width function locations, if emitted by this artifact version.
    pub fn function_locations(&self) -> Result<Option<&[wasmtime_environ::FunctionLoc]>> {
        if self.func_locs.is_empty() {
            return Ok(None);
        }
        let bytes = self.section(&self.func_locs);
        ensure!(bytes.len() % 8 == 0, "invalid function location section size");
        ensure!(bytes.as_ptr().align_offset(4) == 0, "unaligned function location section");
        // FunctionLoc is repr(C), containing exactly two u32s. Every bit pattern is valid.
        // ELF data remains immutable for the lifetime of this CodeMemory.
        #[cfg(target_endian = "little")]
        return Ok(Some(unsafe {
            core::slice::from_raw_parts(bytes.as_ptr().cast(), bytes.len() / 8)
        }));
        #[cfg(target_endian = "big")]
        bail!("mapped function locations require a little-endian host");
    }

    /// The functions sorted by location, if `function_locations` is not.
    pub fn text_order(&self) -> Result<&[wasmtime_environ::TextRange]> {
        let bytes = self.section(&self.text_order);
        if bytes.is_empty() {
            return Ok(&[]);
        }
        ensure!(bytes.len() % 12 == 0, "invalid text order section size");
        ensure!(bytes.as_ptr().align_offset(4) == 0, "unaligned text order section");
        // As `function_locations`: TextRange is repr(C), exactly three u32s.
        #[cfg(target_endian = "little")]
        return Ok(unsafe {
            core::slice::from_raw_parts(bytes.as_ptr().cast(), bytes.len() / 12)
        });
        #[cfg(target_endian = "big")]
        bail!("mapped function locations require a little-endian host");
    }

    /// Returns the contents of the `ELF_WASMTIME_TRAPS` section, or an empty
    /// slice if it wasn't found.
    #[inline]
    pub fn trap_data(&self) -> &[u8] {
        self.section(&self.trap_data)
    }

    /// Returns the Wasm bytecode section end-offset for a given core
    /// module, or `None` if no bytecode is present.
    ///
    /// # Panics
    ///
    /// Panics if index is out-of-range.
    fn wasm_bytecode_end_for_module(&self, index: StaticModuleIndex) -> Option<usize> {
        if self.wasm_bytecode_ends().is_empty() {
            return None;
        }
        let ends = self.wasm_bytecode_ends();
        let count = ends.len() / core::mem::size_of::<u32>();
        let (ends, _) = object::slice_from_bytes::<U32<LittleEndian>>(ends, count)
            .expect("Invalid alignment of `ends` section");
        let index = usize::try_from(index.as_u32()).unwrap();
        Some(usize::try_from(ends[index].get(LittleEndian)).unwrap())
    }

    /// Returns the Wasm bytecode for the a core module in this
    /// artifact, or `None` if bytecode was not preserved.
    pub(crate) fn wasm_bytecode_for_module(&self, index: StaticModuleIndex) -> Option<&[u8]> {
        let start = if index.as_u32() == 0 {
            0
        } else {
            self.wasm_bytecode_end_for_module(StaticModuleIndex::from_u32(index.as_u32() - 1))?
        };
        let end = self.wasm_bytecode_end_for_module(index)?;
        Some(&self.wasm_bytecode()[start..end])
    }

    /// Publishes the internal ELF image to be ready for execution.
    ///
    /// This method can only be when the image is not published (its
    /// default state) and will panic if called when already
    /// published. This will parse the ELF image from the original
    /// `MmapVec` and do everything necessary to get it ready for
    /// execution, including:
    ///
    /// * Change page protections from read/write to read/execute.
    /// * Register unwinding information with the OS
    /// * Register this image with the debugger if native DWARF is present
    ///
    /// After this function executes all JIT code should be ready to execute.
    ///
    /// The action may be reversed by calling [`Self::unpublish`], as long
    /// as that method's safety requirements are upheld.
    pub fn publish(&mut self) -> Result<()> {
        assert!(!self.published);
        self.published = true;

        if self.text().is_empty() {
            return Ok(());
        }

        // The unsafety here comes from a few things:
        //
        // * We're actually updating some page protections to executable memory.
        //
        // * We're registering unwinding information which relies on the
        //   correctness of the information in the first place. This applies to
        //   both the actual unwinding tables as well as the validity of the
        //   pointers we pass in itself.
        unsafe {
            // Next freeze the contents of this image by making all of the
            // memory readonly. Nothing after this point should ever be modified
            // so commit everything. For a compiled-in-memory image this will
            // mean IPIs to evict writable mappings from other cores. For
            // loaded-from-disk images this shouldn't result in IPIs so long as
            // there weren't any relocations because nothing should have
            // otherwise written to the image at any point either.
            //
            // Note that if virtual memory is disabled this is skipped because
            // we aren't able to make it readonly, but this is just a
            // defense-in-depth measure and isn't required for correctness.
            #[cfg(has_virtual_memory)]
            if self.mmap.supports_virtual_memory() {
                self.mmap.make_readonly(0..self.mmap.len())?;
            }

            // Switch the executable portion from readonly to read/execute.
            if self.needs_executable {
                if !self.custom_publish()? {
                    if !self.mmap.supports_virtual_memory() {
                        bail!("this target requires virtual memory to be enabled");
                    }
                    #[cfg(has_near_code)]
                    if let Some(near) = &mut self.near_text {
                        near.publish(self.text.len())
                            .context("unable to make memory executable")?;
                    }
                    #[cfg(has_virtual_memory)]
                    {
                        #[cfg(has_near_code)]
                        let in_image = self.near_text.is_none();
                        #[cfg(not(has_near_code))]
                        let in_image = true;
                        if in_image {
                            self.mmap
                                .make_executable(self.text.clone(), self.enable_branch_protection)
                                .context("unable to make memory executable")?;
                        }
                    }
                }
            }

            // Disjoint from the code, so nothing is writable and executable.
            #[cfg(has_virtual_memory)]
            if !self.block_counters.is_empty() {
                self.mmap.make_readwrite(self.block_counters.clone())?;
            }

            if !self.registered {
                // With all our memory set up use the platform-specific
                // `UnwindRegistration` implementation to inform the general
                // runtime that there's unwinding information available for all
                // our just-published JIT functions.
                self.register_unwind_info()?;

                #[cfg(feature = "debug-builtins")]
                self.register_debug_image()?;
                self.registered = true;
            }
        }

        Ok(())
    }

    fn custom_publish(&mut self) -> Result<bool> {
        if let Some(mem) = self.custom_code_memory.as_ref() {
            let text = self.text();
            // The text section should be aligned to
            // `custom_code_memory.required_alignment()` due to a
            // combination of two invariants:
            //
            // - MmapVec aligns its start address, even in owned-Vec mode; and
            // - The text segment inside the ELF image will be aligned according
            //   to the platform's requirements.
            let text_addr = text.as_ptr() as usize;
            assert_eq!(text_addr & (mem.required_alignment() - 1), 0);

            // The custom code memory handler will ensure the
            // memory is executable and also handle icache
            // coherence.
            mem.publish_executable(text.as_ptr(), text.len())?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// "Unpublish" code memory (transition it from executable to read/writable).
    ///
    /// This may be used to edit the code image, as long as the
    /// overall size of the memory remains the same. Note the hazards
    /// inherent in editing code that may have been executed: any
    /// stack frames with PC still active in this code must be
    /// suspended (e.g., called into a hostcall that is then invoking
    /// this method, or async-yielded) and any active PC values must
    /// point to valid instructions. Thus this is mostly useful for
    /// patching in-place at particular sites, such as by the use of
    /// Cranelift's `patchable_call` instruction.
    ///
    /// If this fails, then the memory remains executable.
    pub fn unpublish(&mut self) -> Result<()> {
        assert!(self.published);
        #[cfg(has_near_code)]
        ensure!(self.near_text.is_none(), "code shared with others cannot be edited");
        self.published = false;

        if self.text().is_empty() {
            return Ok(());
        }

        if self.custom_unpublish()? {
            return Ok(());
        }

        if !self.mmap.supports_virtual_memory() {
            bail!("this target requires virtual memory to be enabled");
        }

        // SAFETY: we are guaranteed by our own safety conditions that
        // we have exclusive access to this code and can change its
        // permissions (removing the execute bit) without causing
        // problems.
        #[cfg(has_virtual_memory)]
        unsafe {
            self.mmap.make_readwrite(0..self.mmap.len())?;
        }

        // Note that we do *not* unregister: we expect unpublish
        // to be used for temporary edits, so we want the
        // registration to "stick" after the initial publish and
        // not toggle in subsequent unpublish/publish cycles.

        Ok(())
    }

    fn custom_unpublish(&mut self) -> Result<bool> {
        if let Some(mem) = self.custom_code_memory.as_ref() {
            let text = self.text();
            mem.unpublish_executable(text.as_ptr(), text.len())?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Return a mutable borrow to the code, suitable for editing.
    ///
    /// Must not be published.
    ///
    /// # Panics
    ///
    /// This method panics if the code has been published (and not
    /// subsequently unpublished).
    pub fn text_mut(&mut self) -> &mut [u8] {
        assert!(!self.published);
        // SAFETY: we assert !published, which means we either have
        // not yet applied readonly + execute permissions, or we have
        // undone that and flipped back to read-write via unpublish.
        // The same goes for `near_text`, which is never unpublished.
        #[cfg(has_near_code)]
        if let Some(near) = &mut self.near_text {
            return unsafe { core::slice::from_raw_parts_mut(near.as_ptr(), self.text.len()) };
        }
        unsafe { &mut self.mmap.as_mut_slice()[self.text.clone()] }
    }

    unsafe fn register_unwind_info(&mut self) -> Result<()> {
        if self.unwind.len() == 0 {
            return Ok(());
        }
        #[cfg(has_host_compiler_backend)]
        {
            let text = self.text();
            let registration = unsafe {
                crate::runtime::vm::UnwindRegistration::new(
                    text.as_ptr(),
                    self.unwind_info(),
                    self.unwind.len(),
                )
                .context("failed to create unwind info registration")?
            };
            self.unwind_registration = Some(registration);
            return Ok(());
        }
        #[cfg(not(has_host_compiler_backend))]
        {
            bail!("should not have unwind info for non-native backend")
        }
    }

    #[cfg(feature = "debug-builtins")]
    fn register_debug_image(&mut self) -> Result<()> {
        if !self.has_native_debug_info {
            return Ok(());
        }

        // TODO-DebugInfo: we're copying the whole image here, which is pretty wasteful.
        // Use the existing memory by teaching code here about relocations in DWARF sections
        // and anything else necessary that is done in "create_gdbjit_image" right now.
        let image = self.pristine_image()?;
        let text: &[u8] = self.text();
        let bytes = crate::native_debug::create_gdbjit_image(image, (text.as_ptr(), text.len()))?;
        let reg = crate::runtime::vm::GdbJitImageRegistration::register(bytes);
        self.debug_registration = Some(reg);
        Ok(())
    }

    /// Looks up the given offset within this module's text section and returns
    /// the trap code associated with that instruction, if there is one.
    pub fn lookup_trap_code(&self, text_offset: usize) -> Option<CompiledTrap> {
        lookup_trap_code(self.trap_data(), text_offset)
    }

    /// Get the raw address range of this CodeMemory.
    pub(crate) fn raw_addr_range(&self) -> Range<usize> {
        let start = self.text().as_ptr().addr();
        let end = start + self.text().len();
        start..end
    }

    /// Create a "deep clone": a separate CodeMemory for the same code
    /// that can be patched or mutated independently. Also returns a
    /// "metadata and location" handle that can be registered with the
    /// global module registry and used for trap metadata lookups.
    #[cfg(feature = "debug")]
    pub(crate) fn deep_clone(self: &Arc<Self>, engine: &Engine) -> Result<CodeMemory> {
        ensure!(
            self.block_counters.is_empty(),
            "code with block counters cannot be copied for debugging"
        );
        ensure!(
            self.import_links.is_none(),
            "linked code cannot be copied for debugging"
        );
        let mmap = self.mmap.deep_clone()?;
        let copy = Self::new(engine, mmap)?;
        use core::sync::atomic::Ordering::Relaxed;
        copy.offscript_trap_source.store(self.offscript_trap_source.load(Relaxed), Relaxed);
        copy.offscript_trap_boundary.store(self.offscript_trap_boundary.load(Relaxed), Relaxed);
        Ok(copy)
    }

    /// Obtain a frame-table parser on this module's frame state slot
    /// (debug instrumentation) metadata.
    #[cfg(feature = "debug")]
    pub(crate) fn frame_table(&self) -> Option<wasmtime_environ::FrameTable<'_>> {
        let data = self.frame_tables();
        if data.is_empty() {
            None
        } else {
            let orig_text = self.text();
            Some(
                wasmtime_environ::FrameTable::parse(data, orig_text)
                    .expect("Frame tables were validated on module load"),
            )
        }
    }
}

/// The distance field at `site` of a call to the stub at `stub`, both offsets
/// in the text. The field ends the instruction.
fn stub_distance(site: usize, stub: usize) -> [u8; 4] {
    (stub as i32).wrapping_sub(site as i32 + 4).to_le_bytes()
}

/// The pages of block counters at the end of `text`, once it is certain that
/// making them writable affects nothing else.
fn block_counter_pages(
    engine: &Engine,
    mmap: &MmapVec,
    text: &Range<usize>,
    index: &[u8],
    needs_executable: bool,
) -> Result<Range<usize>> {
    ensure!(
        engine.config().accept_block_counters,
        "module has block counters, which this engine does not accept"
    );
    ensure!(
        cfg!(has_virtual_memory)
            && needs_executable
            && mmap.supports_virtual_memory()
            && engine.custom_code_memory().is_none(),
        "block counters need native code in memory that Wasmtime manages"
    );
    let counters = BlockCounterIndex::parse(index)
        .and_then(|index| index.text_range())
        .ok_or_else(|| format_err!("malformed block counter index"))?;
    #[cfg(has_virtual_memory)]
    let page = crate::runtime::vm::host_page_size();
    #[cfg(not(has_virtual_memory))]
    let page = 1; // Refused above.
    let start = text.start.saturating_add(counters.start);
    ensure!(
        !counters.is_empty()
            && counters.start > 0
            && counters.end <= text.len()
            && start % page == 0
            && text.end % page == 0,
        "block counters are not on their own pages"
    );
    Ok(start..text.end)
}

fn section_name<'a>(
    endian: Endianness,
    strings: object::StringTable<'a>,
    section_header: &SectionHeader64<Endianness>,
) -> Result<&'a str> {
    let name = section_header
        .name(endian, strings)
        .map_err(obj::ObjectCrateErrorWrapper)?;
    Ok(str::from_utf8(name).context("invalid section name in Wasm compilation artifact")?)
}

fn is_reloc_section(section_header: &SectionHeader64<Endianness>, endian: Endianness) -> bool {
    let sh_type = section_header.sh_type(endian);
    matches!(
        sh_type,
        object::elf::SHT_REL | object::elf::SHT_RELA | object::elf::SHT_CREL
    )
}

fn reloc_section_target<'a>(
    sections: &'a SectionTable<'a, FileHeader64<Endianness>, &'a [u8]>,
    section: &'a SectionHeader64<Endianness>,
    endian: Endianness,
) -> Result<Option<&'a SectionHeader64<Endianness>>> {
    if !is_reloc_section(&section, endian) {
        return Ok(None);
    }

    let sh_info = section.info_link(endian);

    // Dynamic relocation.
    if sh_info == SectionIndex(0) {
        return Ok(None);
    }

    ensure!(
        sh_info.0 < sections.len(),
        "invalid ELF `sh_info` for relocation section",
    );

    Ok(Some(sections.section(sh_info)?))
}

/// Returns the range of `inner` within `outer`, such that `outer[range]` is the
/// same as `inner`.
///
/// This method requires that `inner` is a sub-slice of `outer`, and if that
/// isn't true then this method will panic.
fn subslice_range(inner: &[u8], outer: &[u8]) -> Range<usize> {
    if inner.len() == 0 {
        return 0..0;
    }

    assert!(outer.as_ptr() <= inner.as_ptr());
    assert!((&inner[inner.len() - 1] as *const _) <= (&outer[outer.len() - 1] as *const _));

    let start = inner.as_ptr() as usize - outer.as_ptr() as usize;
    start..start + inner.len()
}
