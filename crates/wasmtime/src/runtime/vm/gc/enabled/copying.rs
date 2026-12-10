//! The copying (semi-space) garbage collector.
//!
//! This implements a Cheney-style semi-space copying collector. The GC heap is
//! divided into two halves: the "active" semi-space where new objects are
//! allocated, and the "idle" semi-space. During collection, live objects are
//! copied from the idle space (which was the previous active space) to the new
//! active space, and all roots are updated to point to the new locations.
//!
//! Allocation is a simple bump pointer within the active semi-space.
//!
//! This collector does not require any read or write barriers.

use super::VMArrayRef;
use super::trace_infos::TraceInfos;
use crate::runtime::vm::{
    ExternRefHostDataId, GarbageCollection, GcHeap, GcHeapObject, GcProgress, GcRootsIter,
    GcRuntime, GcStoreTraceState, SendSyncUnsafeCell, TraceInfo, TypedGcRef, VMCopyingHeader,
    VMCopyingHeapData, VMExternRef, VMGcHeader, VMGcRef, VMMemoryDefinition,
};
use crate::{Engine, bail_bug, prelude::*};
use core::{
    alloc::Layout, any::Any, mem, num::NonZeroU32, ptr::NonNull, sync::atomic::AtomicUsize,
};
use wasmtime_environ::copying::{
    ALIGN, ARRAY_LENGTH_OFFSET, CopyingTypeLayouts, FORWARDING_REF_OFFSET, HEADER_COPIED_BIT,
    HEADER_SIZE, InlineTraceInfo, MIN_OBJECT_SIZE,
};
use wasmtime_environ::{
    GcArrayLayout, GcStructLayout, GcTypeLayouts, POISON, VM_GC_HEADER_KIND_OFFSET,
    VM_GC_HEADER_SIZE, VM_GC_HEADER_TYPE_INDEX_OFFSET, VMGcKind, VMSharedTypeIndex, gc_assert,
};

#[expect(clippy::cast_possible_truncation, reason = "known to not overflow")]
const GC_REF_ARRAY_ELEMS_OFFSET: u32 = ARRAY_LENGTH_OFFSET + (mem::size_of::<u32>() as u32);

/// Offsets within a `VMCopyingHeader` that the collection loops read directly.
pub(super) const OBJECT_SIZE_OFFSET: u32 = VM_GC_HEADER_SIZE;
pub(super) const TYPE_INDEX_OFFSET: u32 = VM_GC_HEADER_TYPE_INDEX_OFFSET;
const _: () = {
    assert!(VM_GC_HEADER_KIND_OFFSET == 0);
    assert!(OBJECT_SIZE_OFFSET as usize == mem::offset_of!(VMCopyingHeader, object_size));
    assert!(FORWARDING_REF_OFFSET + 4 <= MIN_OBJECT_SIZE);
    // Offscript: the header's meaningful bytes may be fewer than the Rust
    // struct's size (12 against 16, see `HEADER_SIZE`); the struct's padding
    // then belongs to the object, so it is never written as a whole.
    assert!(OBJECT_SIZE_OFFSET + 4 <= HEADER_SIZE);
    assert!(HEADER_SIZE as usize <= mem::size_of::<VMCopyingHeader>());
    assert!(MIN_OBJECT_SIZE as usize >= mem::size_of::<VMCopyingHeader>());
    assert!(ARRAY_LENGTH_OFFSET + 4 <= MIN_OBJECT_SIZE);
    assert!(ALIGN.is_multiple_of(8) && MIN_OBJECT_SIZE.is_multiple_of(8));
};

/// The copying collector.
#[derive(Default)]
pub struct CopyingCollector {
    layouts: CopyingTypeLayouts,
}

unsafe impl GcRuntime for CopyingCollector {
    fn layouts(&self) -> &dyn GcTypeLayouts {
        &self.layouts
    }

    fn new_gc_heap(&self, _engine: &Engine) -> Result<Box<dyn GcHeap>> {
        let heap = CopyingHeap::new()?;
        Ok(Box::new(heap) as _)
    }
}

// Safety: All copying collector objects have a `VMCopyingHeader`.
unsafe impl GcHeapObject for VMCopyingHeader {
    #[inline]
    fn is(_header: &VMGcHeader) -> bool {
        true
    }
}

impl VMCopyingHeader {
    /// Get the size of this object in the GC heap.
    #[inline]
    fn object_size(&self) -> u32 {
        self.object_size
    }

    /// Check whether this object has been copied to the new semi-space during
    /// a collection.
    #[inline]
    fn copied(&self) -> bool {
        self.header.reserved_u26() & HEADER_COPIED_BIT != 0
    }
}

/// The header for an array in the copying collector. The length is the
/// `u32` at `ARRAY_LENGTH_OFFSET`, which can be inside the Rust struct's
/// trailing padding (see `HEADER_SIZE`), so it is read and written by offset.
#[repr(C)]
struct VMCopyingArrayHeader {
    header: VMCopyingHeader,
}

unsafe impl GcHeapObject for VMCopyingArrayHeader {
    #[inline]
    fn is(header: &VMGcHeader) -> bool {
        header.kind() == Some(VMGcKind::ArrayRef)
    }
}

/// The `u32` slots, after the Rust header struct, that the forwarding
/// reference at `FORWARDING_REF_OFFSET` needs: none when it falls in the
/// struct's padding (a 12-byte header), one with upstream's 16-byte header.
pub(super) const EXTERNREF_FORWARDING_SLOTS: usize =
    (FORWARDING_REF_OFFSET as usize + 4).saturating_sub(mem::size_of::<VMCopyingHeader>()) / 4;

/// The representation of an `externref` in the copying collector.
#[repr(C)]
pub(super) struct VMCopyingExternRef {
    header: VMCopyingHeader,

    /// NB: Explicitly leave room for the forwarding ref so that our other
    /// fields aren't overwritten after copying to the new semi-space.
    pub(super) forwarding_ref: [u32; EXTERNREF_FORWARDING_SLOTS],

    /// The raw encoding of this ref's `ExternRefHostDataId`; the ID type does
    /// not accept every bit pattern, and heap bytes are untrusted.
    pub(super) host_data: u32,

    /// Link to the next `externref` in this semi-space.
    pub(super) next_extern_ref: Option<VMExternRef>,
}

unsafe impl GcHeapObject for VMCopyingExternRef {
    #[inline]
    fn is(header: &VMGcHeader) -> bool {
        header.kind() == Some(VMGcKind::ExternRef)
    }
}

const _: () = assert!(
    mem::offset_of!(VMCopyingExternRef, host_data) >= FORWARDING_REF_OFFSET as usize + 4
);

/// A [`VMCopyingHeapData`] as this heap owns it.
///
/// Compiled Wasm holds a pointer to the inner `VMCopyingHeapData` and bumps its
/// allocation pointer, so all of the runtime's own accesses go through an
/// `UnsafeCell`. Both this wrapper and `SendSyncUnsafeCell` are
/// `repr(transparent)`, so the layout that compiled code sees is exactly the
/// generated one.
#[derive(Default)]
#[repr(transparent)]
pub(super) struct VMCopyingHeapDataCell {
    inner: SendSyncUnsafeCell<VMCopyingHeapData>,
}

impl VMCopyingHeapDataCell {
    pub(super) fn bump_ptr(&self) -> u32 {
        // Safety: `inner` is valid to read from.
        unsafe { (*self.inner.get()).bump_ptr }
    }

    pub(super) fn set_bump_ptr(&mut self, val: u32) {
        self.inner.get_mut().bump_ptr = val;
    }

    pub(super) fn active_space_end(&self) -> u32 {
        // Safety: `inner` is valid to read from.
        unsafe { (*self.inner.get()).active_space_end }
    }

    pub(super) fn set_active_space_end(&mut self, val: u32) {
        self.inner.get_mut().active_space_end = val;
    }

    /// Offscript: the generational collector's card table, biased by the
    /// heap's base (see `VMCopyingHeapData::card_table_biased`), which
    /// compiled code reads from here.
    pub(super) fn set_card_table_biased(&mut self, biased: usize) {
        self.inner.get_mut().card_table_biased = biased;
    }
}

/// Get a typed reference to a copying-collector object from a raw `VMGcRef`.
pub(super) fn copying_ref(gc_ref: &VMGcRef) -> &TypedGcRef<VMCopyingHeader> {
    debug_assert!(!gc_ref.is_i31());
    gc_ref.as_typed_unchecked()
}

pub(super) fn externref_to_copying(externref: &VMExternRef) -> &TypedGcRef<VMCopyingExternRef> {
    let gc_ref = externref.as_gc_ref();
    debug_assert!(!gc_ref.is_i31());
    gc_ref.as_typed_unchecked()
}

/// Round a raw GC-heap byte length down to a usable capacity.
///
/// The result is a multiple of `2 * ALIGN` so that each semi-space (half the
/// capacity) is itself a multiple of `ALIGN`. (Rounding only to `ALIGN` is not
/// enough: e.g. `0xffff_fff0` is an odd multiple of `ALIGN`, and halving it
/// yields the misaligned `0x7fff_fff8`).
fn round_down_heap_capacity(current_length: usize) -> u32 {
    let len = u32::try_from(current_length).unwrap_or(u32::MAX);
    len & !(2 * ALIGN - 1)
}

/// A copying (semi-space) heap.
struct CopyingHeap {
    /// For every type that we have allocated in this heap, how do we trace it?
    trace_infos: TraceInfos,

    /// Count of how many no-gc scopes we are currently within.
    no_gc_count: u64,

    /// The storage for the GC heap itself.
    memory: Option<crate::vm::Memory>,

    /// The cached `VMMemoryDefinition` for `self.memory` so that we don't have
    /// to make indirect calls through a `dyn RuntimeLinearMemory` object.
    ///
    /// Must be updated and kept in sync with `self.memory`, cleared when the
    /// memory is taken and updated when the memory is replaced.
    vmmemory: Option<VMMemoryDefinition>,

    /// JIT-accessible allocation state: bump pointer and active-space end.
    ///
    /// NB: The bump pointer is written to by compiled Wasm code via the pointer
    /// returned by `vmctx_gc_heap_data`.
    vmctx_data: VMCopyingHeapDataCell,

    /// The start of the active semi-space.
    active_space_start: u32,

    /// The start of the idle semi-space.
    idle_space_start: u32,

    /// The end of the idle semi-space.
    idle_space_end: u32,

    /// "Pointer" (really an index) to the start of the worklist.
    ///
    /// This is always within the active semi-space and is always less than or
    /// equal to `bump_ptr`.
    ///
    /// This is used to implement a Cheney-style worklist: grey objects (the set
    /// of objects that have been copied to the new semi-space but have not yet
    /// been scanned) are always within `worklist_ptr..bump_ptr`. The worklist
    /// is empty when `worklist_ptr == bump_ptr` and we can pop from the
    /// worklist by advancing `worklist_ptr`.
    worklist_ptr: u32,

    /// The set of `externref`s in the active semi-space.
    ///
    /// The set is implemented as an intrusive linked-list, and this is the
    /// head of the list.
    active_extern_ref_set_head: Option<VMExternRef>,

    /// Like `active_extern_ref_set_head` but for the idle semi-space.
    idle_extern_ref_set_head: Option<VMExternRef>,
}

impl CopyingHeap {
    #[cold]
    fn alloc_author_struct_or_exn(
        &mut self,
        ty: VMSharedTypeIndex,
        layout: &GcStructLayout,
    ) -> Result<Result<VMGcRef, u64>> {
        let kind = if layout.is_exception {
            VMGcKind::ExnRef
        } else {
            VMGcKind::StructRef
        };
        let mut header = VMGcHeader::from_kind_and_index(kind, ty);
        header.set_reserved_u26(InlineTraceInfo::r#struct(layout).encode());
        let gc_ref = match self.alloc_raw(header, layout.layout())? {
            Err(n) => return Ok(Err(n)),
            Ok(gc_ref) => gc_ref,
        };

        if layout.offscript_wrapper {let offset=layout.fields.last().unwrap().offset;self.raw_spaces().write_u32(gc_ref.heap_index()?.get()+offset,0)?;}
        Ok(Ok(gc_ref))
    }

    #[cold]
    fn alloc_author_array(
        &mut self,
        ty: VMSharedTypeIndex,
        length: u32,
        layout: &GcArrayLayout,
    ) -> Result<Result<VMArrayRef, u64>> {
        let mut header = VMGcHeader::from_kind_and_index(VMGcKind::ArrayRef, ty);
        header.set_reserved_u26(InlineTraceInfo::array(layout).encode());
        let private_wrapper=layout.offscript_wrapper;
        let layout = layout
            .layout(length)
            .ok_or_else(|| crate::Trap::AllocationTooLarge)?;

        let gc_ref = match self.alloc_raw(header, layout)? {
            Err(n) => return Ok(Err(n)),
            Ok(gc_ref) => gc_ref,
        };

        let at = gc_ref.heap_index()?.get() + ARRAY_LENGTH_OFFSET;
        self.raw_spaces().write_u32(at, length)?;
        if private_wrapper {self.raw_spaces().write_u32(gc_ref.heap_index()?.get()+16,0)?;}

        Ok(Ok(gc_ref.into_arrayref_unchecked()))
    }


    fn new() -> Result<Self> {
        log::trace!("allocating new copying heap");
        Ok(Self {
            trace_infos: TraceInfos::new(),
            no_gc_count: 0,
            memory: None,
            vmmemory: None,
            vmctx_data: VMCopyingHeapDataCell::default(),
            active_space_start: 0,
            idle_space_start: 0,
            idle_space_end: 0,
            worklist_ptr: 0,
            active_extern_ref_set_head: None,
            idle_extern_ref_set_head: None,
        })
    }

    fn bump_ptr(&self) -> u32 {
        self.vmctx_data.bump_ptr()
    }

    fn set_bump_ptr(&mut self, val: u32) {
        self.vmctx_data.set_bump_ptr(val);
    }

    fn active_space_end(&self) -> u32 {
        self.vmctx_data.active_space_end()
    }

    fn set_active_space_end(&mut self, val: u32) {
        self.vmctx_data.set_active_space_end(val);
    }

    fn capacity(&self) -> u32 {
        let len = self.vmmemory.as_ref().unwrap().current_length();
        round_down_heap_capacity(len)
    }

    /// Initialize the semi-spaces for a heap of the given capacity.
    fn initialize_semi_spaces(&mut self) {
        debug_assert_eq!(self.active_space_start, 0);
        debug_assert_eq!(self.active_space_end(), 0);
        debug_assert_eq!(self.idle_space_start, 0);
        debug_assert_eq!(self.idle_space_end, 0);
        debug_assert_eq!(self.bump_ptr(), 0);

        self.resize_semi_spaces();
        self.reset_bump_ptr();
    }

    fn resize_semi_spaces(&mut self) {
        debug_assert_eq!(
            self.active_space_end() - self.active_space_start,
            self.idle_space_end - self.idle_space_start,
            "the active and idle spaces should be the same size"
        );

        // We only adjust the semi-space regions for new memory capacity if the
        // active semi-space is the first half of the GC heap. Else, when the
        // the second half of the GC heap is the active semi-space, wait until
        // the next collection to automatically update the regions.
        if self.idle_space_start < self.active_space_start {
            return;
        }

        let capacity = self.capacity();
        let halfway = capacity / 2;

        debug_assert!(self.bump_ptr() <= halfway);
        debug_assert!(self.idle_space_start <= halfway);
        debug_assert!(self.active_space_end() <= halfway);

        self.set_active_space_end(halfway);
        self.idle_space_start = halfway;
        self.idle_space_end = capacity;

        debug_assert_eq!(
            self.active_space_end() - self.active_space_start,
            self.idle_space_end - self.idle_space_start,
            "the active and idle spaces should be the same size"
        );
    }

    fn reset_bump_ptr(&mut self) {
        // We always need to keep `bump_ptr` aligned to `ALIGN`.
        //
        // When the active space is the first half of the GC heap, we need to
        // skip past index 0, since `VMGcRef` is a `NonZeroU32`.
        //
        // When the active space is the second half of the GC heap, we *also*
        // skip the first `ALIGN` bytes. This ensures that the active and idle
        // spaces are always equally sized, which is required to guarantee that
        // evacuating objects from one to the other will succeed.
        let mut bp = self.active_space_start;
        if self.active_space_end() - self.active_space_start >= ALIGN {
            bp += ALIGN;
        }
        self.set_bump_ptr(bp);
        debug_assert!(self.bump_ptr().is_multiple_of(ALIGN));
    }

    /// Allocate `size` bytes from the active semi-space bump pointer.
    ///
    /// Returns `None` if there isn't enough room.
    fn allocate(&mut self, size: u32) -> Option<u32> {
        debug_assert!(size.is_multiple_of(ALIGN));
        debug_assert!(self.bump_ptr().is_multiple_of(ALIGN));
        debug_assert!(self.bump_ptr() >= self.active_space_start);
        debug_assert!(self.bump_ptr() <= self.active_space_end());

        let result = self.bump_ptr();
        let new_bump_ptr = result.checked_add(size)?;
        if new_bump_ptr > self.active_space_end() {
            return None;
        }

        self.set_bump_ptr(new_bump_ptr);
        debug_assert!(self.bump_ptr().is_multiple_of(ALIGN));
        debug_assert!(self.bump_ptr() >= self.active_space_start);
        debug_assert!(self.bump_ptr() <= self.active_space_end());

        Some(result)
    }

    /// Check whether an index is within the idle semi-space.
    fn is_in_idle_space(&self, index: u32) -> bool {
        index >= self.idle_space_start && index < self.idle_space_end
    }

    /// Swap the active and idle semi-spaces.
    fn flip(&mut self) {
        debug_assert_eq!(
            self.active_space_end() - self.active_space_start,
            self.idle_space_end - self.idle_space_start,
            "the active and idle spaces should be the same size"
        );

        mem::swap(&mut self.active_space_start, &mut self.idle_space_start);
        let new_active_space_end = self.idle_space_end;
        self.idle_space_end = self.active_space_end();
        self.set_active_space_end(new_active_space_end);
        self.reset_bump_ptr();

        // The active idle list becomes the old active list; the active list is
        // cleared because we are starting fresh in the new space.
        self.idle_extern_ref_set_head = self.active_extern_ref_set_head.take();
    }

    /// Initialize the worklist at the start of a collection.
    fn initialize_worklist(&mut self) {
        self.worklist_ptr = self.bump_ptr();
    }

    /// The heap's bytes and the collection's space bounds, for the scan and
    /// copy loops below. Offscript: read once per collection increment
    /// rather than once per access; see `RawSpaces`.
    fn raw_spaces(&self) -> RawSpaces {
        let vmmemory = self.vmmemory.as_ref().unwrap();
        RawSpaces {
            base: vmmemory.base.as_ptr(),
            len: vmmemory.current_length(),
            idle_start: self.idle_space_start,
            idle_size: self.idle_space_end - self.idle_space_start,
            active_end: self.active_space_end(),
        }
    }

    /// Get-or-create the location of the idle-space object `from` in the new
    /// active semi-space. `bump` is the active space's allocation pointer.
    #[inline(always)]
    fn forward_raw(&mut self, spaces: &RawSpaces, bump: &mut u32, from: u32) -> Result<u32> {
        if from.wrapping_sub(spaces.idle_start) >= spaces.idle_size {
            bail_bug!("GC reference {from:#x} outside the old semi-space");
        }
        let word = spaces.read_u32(from)?;
        if word & HEADER_COPIED_BIT != 0 {
            let forwarded = spaces.read_u32(from + FORWARDING_REF_OFFSET)?;
            if forwarded == 0 {
                bail_bug!("should always have a forwarding ref if the copied bit is set");
            }
            return Ok(forwarded);
        }
        self.copy_raw(spaces, bump, from, word)
    }

    /// Copy the idle-space object `from`, whose header word is `word`, into
    /// the active semi-space and leave a forwarding reference behind.
    #[inline(always)]
    fn copy_raw(&mut self, spaces: &RawSpaces, bump: &mut u32, from: u32, word: u32) -> Result<u32> {
        let size = spaces.read_u32(from + OBJECT_SIZE_OFFSET)?;
        let to = *bump;
        // Sizes come from the heap: a valid one is aligned, has room for the
        // forwarding reference and stays inside the old space, and there is
        // always room for it in the new space, which has the same size.
        let end = to.wrapping_add(size);
        if size < MIN_OBJECT_SIZE
            || !size.is_multiple_of(ALIGN)
            || size > spaces.idle_size - (from - spaces.idle_start)
            || end < to
            || end > spaces.active_end
        {
            bail_bug!("corrupt GC object size {size:#x} at {from:#x}");
        }
        let source = spaces.check(from, size)?;
        let destination = spaces.check(to, size)?;
        // Safety: both ranges are inside the heap (checked above), and they
        // do not overlap, because one is in the old space and the other in
        // the new one. Objects are `ALIGN`-aligned and sized.
        unsafe {
            let source = spaces.base.add(source);
            let destination = spaces.base.add(destination);
            if size <= 64 {
                // Sizes are multiples of `ALIGN` (8): 16-byte chunks, then
                // an 8-byte tail.
                let mut offset = 0;
                while offset + 16 <= size as usize {
                    destination
                        .add(offset)
                        .cast::<u128>()
                        .write_unaligned(source.add(offset).cast::<u128>().read_unaligned());
                    offset += 16;
                }
                if offset < size as usize {
                    destination
                        .add(offset)
                        .cast::<u64>()
                        .write_unaligned(source.add(offset).cast::<u64>().read_unaligned());
                }
            } else {
                core::ptr::copy_nonoverlapping(source, destination, size as usize);
            }
        }
        *bump = end;
        spaces.write_u32(from, word | HEADER_COPIED_BIT)?;
        spaces.write_u32(from + FORWARDING_REF_OFFSET, to)?;

        // If this is an externref, insert it into the active externref list.
        if word & VMGcKind::MASK == VMGcKind::ExternRef.as_u32() {
            let to_ref = match NonZeroU32::new(to).and_then(VMGcRef::from_heap_index) {
                Some(r) => r,
                None => bail_bug!("invalid to_index"),
            };
            let old_head = self.active_extern_ref_set_head.take();
            self.index_mut::<VMCopyingExternRef>(to_ref.as_typed_unchecked())?
                .next_extern_ref = old_head;
            self.active_extern_ref_set_head = Some(to_ref.into_externref_unchecked());
        }
        Ok(to)
    }

    /// Forward the reference stored at heap offset `field`, if it is one.
    #[inline(always)]
    fn scan_slot(&mut self, spaces: &RawSpaces, bump: &mut u32, field: u32) -> Result<()> {
        let raw = spaces.read_u32(field)?;
        if raw == 0 || raw & VMGcRef::NOT_IN_HEAP_BITS != 0 {
            return Ok(());
        }
        let forwarded = self.forward_raw(spaces, bump, raw)?;
        spaces.write_u32(field, forwarded)
    }

    /// Forward a root, which may be an `i31ref`.
    fn forward_root(&mut self, gc_ref: &VMGcRef) -> Result<VMGcRef> {
        let spaces = self.raw_spaces();
        let mut bump = self.bump_ptr();
        let forwarded = self.forward_raw(&spaces, &mut bump, gc_ref.as_raw_u32());
        self.set_bump_ptr(bump);
        match NonZeroU32::new(forwarded?).and_then(VMGcRef::from_heap_index) {
            Some(r) => Ok(r),
            None => bail_bug!("invalid forwarded root"),
        }
    }

    /// Scan up to `budget` grey objects, the objects between `worklist_ptr`
    /// and the bump pointer, forwarding (copying) their referents. Returns
    /// whether grey objects remain.
    ///
    /// Offscript: this replaces upstream's per-field `scan_field` and
    /// `forward`, which re-derived and bounds-checked a heap slice for every
    /// access through `GcHeap::index` (and, in builds with debug assertions,
    /// checked every reference against both spaces). Accesses are still
    /// bounds-checked against the heap, and sizes, offsets and references read
    /// from it are validated before use.
    fn scan_worklist(
        &mut self,
        budget: usize,
        trace_infos: &mut TraceInfos,
        trace_state: &mut GcStoreTraceState<'_>,
    ) -> Result<bool> {
        let spaces = self.raw_spaces();
        let mut bump = self.bump_ptr();
        let mut at = self.worklist_ptr;
        let mut scanned = 0;
        let result = loop {
            if at == bump {
                break Ok(false);
            }
            if scanned == budget {
                break Ok(true);
            }
            scanned += 1;
            match self.scan_object(&spaces, &mut bump, at, trace_infos, trace_state) {
                Ok(size) => at += size,
                Err(e) => break Err(e),
            }
        };
        self.worklist_ptr = at;
        self.set_bump_ptr(bump);
        result
    }

    // Only author arrays have out-of-line trace metadata. Keep their loop
    // out of the always-inlined ordinary object scanner.
    #[cold]
    fn scan_author_array(&mut self,spaces:&RawSpaces,bump:&mut u32,at:u32,size:u32,gc_ref_elems:bool,base_size:u32,wrapper:bool)->Result<()> {
        if wrapper {self.scan_slot(spaces,bump,at+16)?;}
        if gc_ref_elems {
            let len=spaces.read_u32(at+ARRAY_LENGTH_OFFSET)?;
            let bytes=u64::from(base_size)+u64::from(len)*4;
            if bytes>u64::from(size){bail_bug!("array elements outside object");}
            for offset in (base_size..bytes as u32).step_by(4){self.scan_slot(spaces,bump,at+offset)?;}
        }
        Ok(())
    }

    /// Scan the grey object at `at`; returns its size.
    #[inline(always)]
    fn scan_object(
        &mut self,
        spaces: &RawSpaces,
        bump: &mut u32,
        at: u32,
        trace_infos: &mut TraceInfos,
        trace_state: &mut GcStoreTraceState<'_>,
    ) -> Result<u32> {
        let word = spaces.read_u32(at)?;
        let size = spaces.read_u32(at + OBJECT_SIZE_OFFSET)?;
        if size < MIN_OBJECT_SIZE || !size.is_multiple_of(ALIGN) || size > *bump - at {
            bail_bug!("corrupt grey object size {size:#x} at {at:#x}");
        }
        match InlineTraceInfo::decode(word & VMGcKind::UNUSED_MASK) {
            InlineTraceInfo::Struct { gc_ref_bitmap } => {
                let mut remaining = gc_ref_bitmap;
                while remaining != 0 {
                    let offset = HEADER_SIZE + remaining.trailing_zeros() * 4;
                    if offset + 4 > size {
                        bail_bug!("GC reference field outside its object");
                    }
                    self.scan_slot(spaces, bump, at + offset)?;
                    remaining &= remaining - 1;
                }
            }
            InlineTraceInfo::Array { elems_are_gc_refs } => {
                if elems_are_gc_refs {
                    let len = spaces.read_u32(at + ARRAY_LENGTH_OFFSET)?;
                    let bytes = u64::from(len) * 4 + u64::from(GC_REF_ARRAY_ELEMS_OFFSET);
                    if bytes > u64::from(size) {
                        bail_bug!("array elements outside the array");
                    }
                    let mut field = at + GC_REF_ARRAY_ELEMS_OFFSET;
                    let end = at + u32::try_from(bytes)?;
                    while field < end {
                        self.scan_slot(spaces, bump, field)?;
                        field += 4;
                    }
                }
            }
            InlineTraceInfo::OutOfLine => {
                let ty = spaces.read_u32(at + TYPE_INDEX_OFFSET)?;
                if ty == u32::MAX {
                    bail_bug!("out-of-line trace info but no type index");
                }
                let ty = VMSharedTypeIndex::new(ty);
                match trace_infos.trace_info(&ty, trace_state)? {
                    TraceInfo::Struct { gc_ref_offsets } => {
                        for &offset in gc_ref_offsets {
                            if offset + 4 > size {
                                bail_bug!("GC reference field outside its object");
                            }
                            self.scan_slot(spaces, bump, at + offset)?;
                        }
                    }
                    TraceInfo::Array {gc_ref_elems,base_size,offscript_wrapper} => {
                        self.scan_author_array(spaces,bump,at,size,*gc_ref_elems,*base_size,*offscript_wrapper)?;
                    }
                }
            }
        }
        Ok(size)
    }
}

/// A raw view of the GC heap for one collection increment: the memory's base
/// and length (which cannot change while the collector runs) and the space
/// bounds. Every read and write is bounds-checked against `len`.
#[derive(Clone, Copy)]
struct RawSpaces {
    base: *mut u8,
    len: usize,
    idle_start: u32,
    idle_size: u32,
    active_end: u32,
}

impl RawSpaces {
    /// `at` as an offset, if `at .. at + n` is inside the heap.
    #[inline(always)]
    fn check(&self, at: u32, n: u32) -> Result<usize> {
        let start = at as usize;
        if start + n as usize > self.len {
            bail_bug!("GC heap access at {at:#x} out of bounds");
        }
        Ok(start)
    }

    #[inline(always)]
    fn read_u32(&self, at: u32) -> Result<u32> {
        let at = self.check(at, 4)?;
        // Safety: in bounds (checked); the heap is valid for reads.
        Ok(u32::from_le(unsafe { self.base.add(at).cast::<u32>().read_unaligned() }))
    }

    #[inline(always)]
    fn write_u32(&self, at: u32, value: u32) -> Result<()> {
        let at = self.check(at, 4)?;
        // Safety: in bounds (checked); the collector has exclusive access to
        // the heap while it runs.
        unsafe { self.base.add(at).cast::<u32>().write_unaligned(value.to_le()) };
        Ok(())
    }
}

unsafe impl GcHeap for CopyingHeap {
    fn is_attached(&self) -> bool {
        debug_assert_eq!(self.memory.is_some(), self.vmmemory.is_some());
        self.memory.is_some()
    }

    fn attach(&mut self, memory: crate::vm::Memory) {
        assert!(!self.is_attached());
        assert!(!memory.is_shared_memory());
        self.vmmemory = Some(memory.vmmemory());
        self.memory = Some(memory);
        self.initialize_semi_spaces();

        if cfg!(gc_zeal) {
            self.heap_slice_mut().fill(POISON);
        }
    }

    fn detach(&mut self) -> crate::vm::Memory {
        assert!(self.is_attached());

        self.set_bump_ptr(0);
        self.set_active_space_end(0);

        let CopyingHeap {
            no_gc_count,
            memory,
            vmmemory,
            vmctx_data: _,
            active_space_start,
            idle_space_start,
            idle_space_end,
            worklist_ptr,
            active_extern_ref_set_head,
            idle_extern_ref_set_head,
            trace_infos,
        } = self;

        *no_gc_count = 0;
        *vmmemory = None;
        *active_space_start = 0;
        *idle_space_start = 0;
        *idle_space_end = 0;
        *worklist_ptr = 0;
        *active_extern_ref_set_head = None;
        *idle_extern_ref_set_head = None;
        trace_infos.clear();

        memory.take().unwrap()
    }

    fn as_any(&self) -> &dyn Any {
        self as _
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self as _
    }

    fn enter_no_gc_scope(&mut self) {
        self.no_gc_count += 1;
    }

    fn exit_no_gc_scope(&mut self) {
        self.no_gc_count -= 1;
    }

    fn prepare_host_root_range(&mut self, start: u32, end: u32) -> bool {
        let _ = (start, end);
        true
    }

    fn traces_host_roots_without_barriers(&self) -> bool { true }

    fn clone_gc_ref(&mut self, gc_ref: &VMGcRef) -> VMGcRef {
        // The copying collector doesn't use reference counting; cloning is a
        // simple copy.
        gc_ref.unchecked_copy()
    }

    fn write_gc_ref(
        &mut self,
        destination: &mut Option<VMGcRef>,
        source: Option<&VMGcRef>,
    ) -> Result<()> {
        // The copying collector doesn't use reference counting; writes are
        // simple overwrites.
        *destination = source.map(|s| s.unchecked_copy());
        Ok(())
    }

    fn expose_gc_ref_to_wasm(&mut self, _gc_ref: VMGcRef) -> Result<()> {
        // The copying collector doesn't need any special handling when exposing
        // a GC ref to Wasm. There is no over-approximated-stack-roots list.
        Ok(())
    }

    fn alloc_externref(
        &mut self,
        host_data: ExternRefHostDataId,
    ) -> Result<Result<VMExternRef, u64>> {
        let align = usize::try_from(ALIGN).unwrap();
        let size = core::mem::size_of::<VMCopyingExternRef>();
        let size = (size + align - 1) & !(align - 1);
        let mut header = VMGcHeader::externref();
        header.set_reserved_u26(InlineTraceInfo::NO_GC_EDGES.encode());
        let gc_ref = match self.alloc_raw(header, Layout::from_size_align(size, align)?)? {
            Err(n) => return Ok(Err(n)),
            Ok(gc_ref) => gc_ref,
        };
        // Take the old list head before borrowing self mutably through index_mut.
        let old_head = self.active_extern_ref_set_head.take();
        let externref_obj = self.index_mut::<VMCopyingExternRef>(gc_ref.as_typed_unchecked())?;
        externref_obj.forwarding_ref = [0; EXTERNREF_FORWARDING_SLOTS];
        externref_obj.host_data = host_data.into_raw();
        externref_obj.next_extern_ref = old_head;
        let externref = gc_ref.into_externref_unchecked();
        self.active_extern_ref_set_head = Some(externref.unchecked_copy());
        Ok(Ok(externref))
    }

    fn externref_host_data(&self, externref: &VMExternRef) -> Result<ExternRefHostDataId> {
        let typed_ref = externref_to_copying(externref);
        match ExternRefHostDataId::from_raw(self.index(typed_ref)?.host_data) {
            Some(id) => Ok(id),
            None => bail_bug!("invalid `ExternRefHostDataId`"),
        }
    }

    fn header(&self, gc_ref: &VMGcRef) -> Result<&VMGcHeader> {
        let header: &VMGcHeader = self.index(gc_ref.as_typed_unchecked())?;

        debug_assert!(
            header.kind().is_some(),
            "header: invalid VMGcKind at gc_ref {gc_ref:#p}",
        );

        Ok(header)
    }

    fn header_mut(&mut self, gc_ref: &VMGcRef) -> Result<&mut VMGcHeader> {
        let header: &mut VMGcHeader = self.index_mut(gc_ref.as_typed_unchecked())?;

        debug_assert!(
            header.kind().is_some(),
            "header_mut: invalid VMGcKind at gc_ref {gc_ref:#p}",
        );

        Ok(header)
    }

    fn object_size(&self, gc_ref: &VMGcRef) -> Result<usize> {
        Ok(usize::try_from(
            self.index(copying_ref(gc_ref))?.object_size(),
        )?)
    }

    fn alloc_raw(&mut self, header: VMGcHeader, layout: Layout) -> Result<Result<VMGcRef, u64>> {
        let align = u32::try_from(layout.align()).unwrap();
        ensure!(
            align == ALIGN,
            "copying collector requires all allocations to have alignment {ALIGN}, \
             but got alignment {align}",
        );

        debug_assert!(layout.size() >= core::mem::size_of::<VMCopyingHeader>());
        debug_assert_eq!(
            self.bump_ptr() % ALIGN,
            0,
            "bump_ptr is not aligned to ALIGN"
        );
        debug_assert_eq!(header.reserved_u26() & HEADER_COPIED_BIT, 0);

        let size = u32::try_from(layout.size()).unwrap();
        // Round up the allocation size to ALIGN so that the next bump-pointer
        // allocation is also aligned.
        let size = size
            .checked_next_multiple_of(ALIGN)
            .ok_or_else(|| crate::Trap::AllocationTooLarge)?;

        let gc_ref = match self.allocate(size) {
            None => {
                // Multiply by two because we need capacity in both semi-spaces.
                let bytes_needed = u64::try_from(layout.size()).unwrap().saturating_mul(2);
                return Ok(Err(bytes_needed));
            }
            Some(index) => {
                debug_assert_ne!(index, 0, "index 0 is reserved; bump_ptr should skip it");
                VMGcRef::from_heap_index(NonZeroU32::new(index).unwrap()).unwrap()
            }
        };

        // Assert that the newly-allocated memory is still filled with the
        // poison pattern.
        if cfg!(gc_zeal) {
            let start = usize::try_from(gc_ref.heap_index()?.get()).unwrap();
            let slice = &self.heap_slice()[start..][..layout.size()];
            gc_assert!(
                slice.iter().all(|&b| b == POISON),
                "newly allocated GC object at index {start} is not fully poisoned; \
                 freed memory was corrupted",
            );
        }

        // Write the header's fields, not the whole Rust struct, whose padding
        // can be the object's first field (see `HEADER_SIZE`).
        let object = self.index_mut(copying_ref(&gc_ref))?;
        object.header = header;
        object.object_size = size;
        Ok(Ok(gc_ref))
    }

    fn alloc_uninit_struct_or_exn(
        &mut self,
        ty: VMSharedTypeIndex,
        layout: &GcStructLayout,
    ) -> Result<Result<VMGcRef, u64>> {
        if layout.offscript_wrapper {return self.alloc_author_struct_or_exn(ty, layout);}
        let kind = if layout.is_exception {
            VMGcKind::ExnRef
        } else {
            VMGcKind::StructRef
        };
        let mut header = VMGcHeader::from_kind_and_index(kind, ty);
        header.set_reserved_u26(InlineTraceInfo::r#struct(layout).encode());
        let gc_ref = match self.alloc_raw(header, layout.layout())? {
            Err(n) => return Ok(Err(n)),
            Ok(gc_ref) => gc_ref,
        };

        Ok(Ok(gc_ref))
    }

    fn dealloc_uninit_struct_or_exn(&mut self, _gcref: VMGcRef) -> Result<()> {
        // The copying collector doesn't support individual deallocation; memory
        // is reclaimed during collection.
        Ok(())
    }

    fn alloc_uninit_array(
        &mut self,
        ty: VMSharedTypeIndex,
        length: u32,
        layout: &GcArrayLayout,
    ) -> Result<Result<VMArrayRef, u64>> {
        if layout.offscript_wrapper {return self.alloc_author_array(ty, length, layout);}
        let mut header = VMGcHeader::from_kind_and_index(VMGcKind::ArrayRef, ty);
        header.set_reserved_u26(InlineTraceInfo::array(layout).encode());
        let layout = layout
            .layout(length)
            .ok_or_else(|| crate::Trap::AllocationTooLarge)?;

        let gc_ref = match self.alloc_raw(header, layout)? {
            Err(n) => return Ok(Err(n)),
            Ok(gc_ref) => gc_ref,
        };

        let at = gc_ref.heap_index()?.get() + ARRAY_LENGTH_OFFSET;
        self.raw_spaces().write_u32(at, length)?;

        Ok(Ok(gc_ref.into_arrayref_unchecked()))
    }

    fn dealloc_uninit_array(&mut self, _arrayref: VMArrayRef) -> Result<()> {
        // The copying collector doesn't support individual deallocation; memory
        // is reclaimed during collection.
        Ok(())
    }

    fn array_len(&self, arrayref: &VMArrayRef) -> Result<u32> {
        debug_assert!(arrayref.as_gc_ref().is_typed::<VMCopyingArrayHeader>(self));
        let at = arrayref.as_gc_ref().heap_index()?.get() + ARRAY_LENGTH_OFFSET;
        self.raw_spaces().read_u32(at)
    }

    fn allocated_bytes(&self) -> usize {
        usize::try_from(self.bump_ptr() - self.active_space_start).unwrap()
    }

    fn space_ranges(&self) -> Option<[(usize, usize); 2]> {
        Some([
            (
                self.active_space_start as usize,
                (self.active_space_end() - self.active_space_start) as usize,
            ),
            (
                self.idle_space_start as usize,
                (self.idle_space_end - self.idle_space_start) as usize,
            ),
        ])
    }

    fn object_statistics(&self) -> Result<Vec<(u32, u64, u64)>> {
        let mut counts = crate::hash_map::HashMap::<u32, (u64, u64)>::new();
        if !self.is_attached() {
            return Ok(Vec::new());
        }
        let end = self.bump_ptr();
        let mut at = self.active_space_start.saturating_add(ALIGN);
        while at < end {
            let index =
                NonZeroU32::new(at).ok_or_else(|| crate::format_err!("null census cursor"))?;
            let reference = VMGcRef::from_heap_index(index)
                .ok_or_else(|| crate::format_err!("invalid census cursor"))?;
            let header = self.index(copying_ref(&reference))?;
            let size = header.object_size();
            if size == 0 || !size.is_multiple_of(ALIGN) || size > end - at {
                bail_bug!("corrupt census object size");
            }
            let ty = header.header.ty().map_or(u32::MAX, |ty| ty.bits());
            let entry = counts.entry(ty).or_default();
            entry.0 += 1;
            entry.1 += u64::from(size);
            at += size;
        }
        let mut result: Vec<_> = counts
            .into_iter()
            .map(|(ty, (count, bytes))| (ty, count, bytes))
            .collect();
        result.sort_unstable();
        Ok(result)
    }

    fn visit_objects(
        &self,
        visit: &mut dyn FnMut(u32, Option<VMSharedTypeIndex>),
    ) -> Result<bool> {
        if !self.is_attached() {
            return Ok(true);
        }
        let end = self.bump_ptr();
        let mut at = self.active_space_start.saturating_add(ALIGN);
        while at < end {
            let index =
                NonZeroU32::new(at).ok_or_else(|| crate::format_err!("null census cursor"))?;
            let reference = VMGcRef::from_heap_index(index)
                .ok_or_else(|| crate::format_err!("invalid census cursor"))?;
            let header = self.index(copying_ref(&reference))?;
            let size = header.object_size();
            if size == 0 || !size.is_multiple_of(ALIGN) || size > end - at {
                bail_bug!("corrupt census object size");
            }
            visit(at, header.header.ty());
            at += size;
        }
        Ok(true)
    }

    fn forget_trace_infos(&mut self) -> bool {
        self.trace_infos.clear();
        true
    }

    fn reclaim_unused_pages(&mut self, keep_bytes: usize) -> Result<usize> {
        assert_eq!(self.no_gc_count, 0);
        // Zeal builds validate the poison pattern in unallocated memory.
        // Discarding would replace it with zero pages and break that invariant.
        if cfg!(gc_zeal) {
            return Ok(0);
        }
        // Never discard object bytes, the null guard, or a partially live page.
        // The other semi-space is unused between completed collections.
        let active = (self.bump_ptr() as usize)
            .saturating_add(keep_bytes)
            .min(self.active_space_end() as usize)
            ..self.active_space_end() as usize;
        let idle = (self.idle_space_start as usize)
            .saturating_add(keep_bytes.max(ALIGN as usize))
            .min(self.idle_space_end as usize)..self.idle_space_end as usize;
        let Some(memory) = &mut self.memory else {
            return Ok(0);
        };
        let active_bytes = memory.discard_unused_pages(active)?;
        Ok(active_bytes + memory.discard_unused_pages(idle)?)
    }

    fn capacity_required_for_live_bytes(&self, allocated_bytes: usize) -> usize {
        // Every live byte also needs room in the other semi-space. Match the
        // units used by alloc_raw's bytes_needed and the physical heap capacity.
        allocated_bytes.saturating_mul(2)
    }

    fn gc<'a, 'b>(
        &'a mut self,
        roots: GcRootsIter<'a>,
        trace_state: &'a mut GcStoreTraceState<'b>,
    ) -> Box<dyn GarbageCollection + 'a>
    where
        'b: 'a,
    {
        assert_eq!(self.no_gc_count, 0, "Cannot GC inside a no-GC scope!");
        Box::new(CopyingCollection {
            roots: Some(roots),
            trace_state,
            heap: self,
            phase: CopyingCollectionPhase::ProcessRoots,
        })
    }

    unsafe fn vmctx_gc_heap_data(&self) -> NonNull<u8> {
        NonNull::from(&self.vmctx_data).cast::<u8>()
    }

    fn take_memory(&mut self) -> crate::vm::Memory {
        debug_assert!(self.is_attached());
        self.vmmemory.take();
        self.memory.take().unwrap()
    }

    fn needs_gc_before_next_growth(&self) -> bool {
        // We need a GC before growth when the active space is the second half
        // of the GC heap, because we cannot safely extend the active space in
        // that configuration without making it larger than the idle space.
        self.idle_space_start < self.active_space_start
    }

    unsafe fn replace_memory(&mut self, memory: crate::vm::Memory, delta_bytes_grown: u64) {
        debug_assert!(self.memory.is_none());
        debug_assert!(!memory.is_shared_memory());
        self.vmmemory = Some(memory.vmmemory());
        self.memory = Some(memory);

        // If the heap was previously empty, reinitialize the semi-spaces from
        // scratch.
        if self.active_space_end() == 0 && self.idle_space_end == 0 {
            self.initialize_semi_spaces();
        } else {
            // Otherwise the memory was grown: try to resize the semi-spaces
            // accordingly.
            self.resize_semi_spaces();
        }

        // Poison the newly-grown region.
        if cfg!(gc_zeal) && delta_bytes_grown > 0 {
            let slice = self.heap_slice_mut();
            let len = slice.len();
            let delta_bytes_grown = usize::try_from(delta_bytes_grown).unwrap();
            slice[len - delta_bytes_grown..].fill(POISON);
        }
    }

    #[inline]
    // `attach` and `replace_memory` check that the memory is not shared; with
    // the threads feature that check is a match on every heap access.
    #[inline]
    fn vmmemory(&self) -> VMMemoryDefinition {
        debug_assert!(self.is_attached());
        let vmmemory = self.vmmemory.as_ref().unwrap();
        VMMemoryDefinition {
            base: vmmemory.base,
            current_length: AtomicUsize::new(vmmemory.current_length()),
        }
    }
}

const OBJECTS_PER_INCREMENT: usize = 16_384;

struct CopyingCollection<'a, 'b> {
    roots: Option<GcRootsIter<'a>>,
    trace_state: &'a mut GcStoreTraceState<'b>,
    heap: &'a mut CopyingHeap,
    phase: CopyingCollectionPhase,
}

enum CopyingCollectionPhase {
    ProcessRoots,
    ProcessWorklist,
    SweepExternRefs,
    Done,
}

impl CopyingCollection<'_, '_> {
    /// Forward all GC roots from the idle space to the active space.
    fn process_roots(&mut self) -> Result<()> {
        log::trace!("Begin processing GC roots");
        let roots = self.roots.take().unwrap();
        for mut root in roots {
            let gc_ref = root.get()?;
            if gc_ref.is_i31() {
                continue;
            }
            let new_ref = self.heap.forward_root(&gc_ref)?;
            root.set(new_ref);
        }
        log::trace!("End processing GC roots");
        Ok(())
    }

    /// Handle the `ProcessRoots` phase: flip semi-spaces, initialize the
    /// worklist, forward all roots, then transition to `ProcessWorklist`.
    fn begin_collection(&mut self) -> Result<GcProgress> {
        log::trace!("Begin copying collection: processing roots");

        assert!(self.heap.active_space_start <= self.heap.bump_ptr());
        assert!(self.heap.bump_ptr() <= self.heap.active_space_end());
        assert!(self.heap.idle_space_start <= self.heap.idle_space_end);
        assert!(
            self.heap.active_space_end() <= self.heap.idle_space_start
                || self.heap.idle_space_end <= self.heap.active_space_start
        );

        self.heap.flip();
        self.heap.initialize_worklist();

        self.process_roots()?;

        self.phase = CopyingCollectionPhase::ProcessWorklist;
        Ok(GcProgress::Continue)
    }

    /// Scan up to `OBJECTS_PER_INCREMENT` grey objects from the worklist.
    ///
    /// When the worklist is fully drained, transitions to `SweepExternRefs`.
    /// Always returns `GcProgress::Continue` so the caller yields after each
    /// increment regardless of whether the worklist still has items.
    fn process_worklist_increment(&mut self) -> Result<GcProgress> {
        log::trace!("Begin processing worklist increment");
        // Take ownership for the increment, but always put `trace_infos` back
        // even if `worklist_pop` or `scan` fails. Otherwise a mid-increment
        // error would permanently empty the heap's table and leave the GC in
        // an inconsistent state.
        let mut trace_infos = mem::take(&mut self.heap.trace_infos);
        let result = (|| -> Result<GcProgress> {
            if !self.heap.scan_worklist(OBJECTS_PER_INCREMENT, &mut trace_infos, self.trace_state)? {
                if self.trace_state.ephemerons.is_some() {
                    let spaces = self.heap.raw_spaces();
                    let forwarded = |at: u32| -> Result<u32> {
                        if spaces.read_u32(at)? & HEADER_COPIED_BIT == 0 { Ok(0) }
                        else { spaces.read_u32(at + FORWARDING_REF_OFFSET) }
                    };
                    let values = super::mark_compact::copying_conditional_values(self.heap.heap_slice(), self.trace_state, &mut trace_infos, forwarded)?;
                    if !values.is_empty() {
                        let mut bump = self.heap.bump_ptr();
                        for value in values { self.heap.forward_raw(&spaces, &mut bump, value)?; }
                        self.heap.set_bump_ptr(bump);
                        return Ok(GcProgress::Continue);
                    }
                    self.trace_state.ephemerons.as_deref_mut().unwrap().resolve(|at| spaces.read_u32(at), |at,v| spaces.write_u32(at,v), forwarded, true)?;
                }
                self.phase = CopyingCollectionPhase::SweepExternRefs;
            }
            Ok(GcProgress::Continue)
        })();
        self.heap.trace_infos = trace_infos;
        result
    }

    /// Clean up dead externrefs by iterating the idle semi-space's externref
    /// linked list and deallocating host data for any that were not forwarded.
    fn sweep_extern_refs(&mut self) -> Result<()> {
        log::trace!("Begin sweeping `externref`s");

        let mut link = self.heap.idle_extern_ref_set_head.take();
        while let Some(externref) = link {
            let gc_ref = externref.as_gc_ref();
            debug_assert!(self.heap.is_in_idle_space(gc_ref.heap_index()?.get()));
            let header = self.heap.index(copying_ref(gc_ref))?;
            if !header.copied() {
                let typed: &TypedGcRef<VMCopyingExternRef> = gc_ref.as_typed_unchecked();
                match ExternRefHostDataId::from_raw(self.heap.index(typed)?.host_data) {
                    Some(id) => {
                        self.trace_state.host_data_table.dealloc(id)?;
                    }
                    None => {
                        bail_bug!("invalid `ExternRefHostDataId`");
                    }
                }
            }
            link = self
                .heap
                .index::<VMCopyingExternRef>(gc_ref.as_typed_unchecked())?
                .next_extern_ref
                .as_ref()
                .map(|e| e.unchecked_copy());
        }
        log::trace!("End sweeping `externref`s");
        Ok(())
    }

    /// Handle the `SweepExternRefs` phase: sweep dead externrefs, resize
    /// semi-spaces, and transition to `Done`.
    fn finish_collection(&mut self) -> Result<GcProgress> {
        log::trace!("Copying collection: sweeping externrefs");

        assert!(self.heap.active_space_start <= self.heap.bump_ptr());
        assert!(self.heap.bump_ptr() <= self.heap.active_space_end());
        assert!(self.heap.idle_space_start <= self.heap.idle_space_end);
        assert!(
            self.heap.active_space_end() <= self.heap.idle_space_start
                || self.heap.idle_space_end <= self.heap.active_space_start
        );

        self.sweep_extern_refs()?;
        if let Some(weak_refs) = self.trace_state.weak_refs.as_deref_mut() {
            let spaces = self.heap.raw_spaces();
            weak_refs.sweep(|at| {
                if spaces.read_u32(at)? & HEADER_COPIED_BIT == 0 {
                    Ok(0)
                } else {
                    spaces.read_u32(at + FORWARDING_REF_OFFSET)
                }
            })?;
        }
        self.heap.resize_semi_spaces();

        debug_assert_eq!(
            self.heap.active_space_end() - self.heap.active_space_start,
            self.heap.idle_space_end - self.heap.idle_space_start,
            "the active and idle spaces should be the same size"
        );

        if cfg!(gc_zeal) {
            let idle_start = usize::try_from(self.heap.idle_space_start).unwrap();
            let idle_end = usize::try_from(self.heap.idle_space_end).unwrap();
            self.heap.heap_slice_mut()[idle_start..idle_end].fill(POISON);
        }

        log::trace!("End copying collection");
        self.phase = CopyingCollectionPhase::Done;
        Ok(GcProgress::Complete)
    }
}

impl GarbageCollection for CopyingCollection<'_, '_> {
    fn collect_increment(&mut self) -> Result<GcProgress> {
        match self.phase {
            CopyingCollectionPhase::ProcessRoots => self.begin_collection(),
            CopyingCollectionPhase::ProcessWorklist => self.process_worklist_increment(),
            CopyingCollectionPhase::SweepExternRefs => self.finish_collection(),
            CopyingCollectionPhase::Done => Ok(GcProgress::Complete),
        }
    }
}

impl Drop for CopyingCollection<'_, '_> {
    fn drop(&mut self) {
        // A collection is logically atomic with respect to the mutator: the
        // mutator must never run while the heap is in a half-collected
        // (half-flipped, half-forwarded) state. The collection only yields
        // between increments to cooperate with the async runtime and
        // `Future::poll`; it does not interleave with the mutator.
        //
        // However, the future driving an incremental collection can be dropped
        // before the collection completes (e.g. when a `call_async` future is
        // cancelled while a GC is in progress). If we did nothing here, the
        // store would be left with a half-collected GC heap and reusing it
        // (e.g. starting another `call_async`) would corrupt the GC heap. So,
        // to uphold the logical atomicity of collection, we finish any
        // in-progress collection here synchronously when dropped.
        match self.phase {
            CopyingCollectionPhase::ProcessWorklist | CopyingCollectionPhase::SweepExternRefs => {
                if let Err(e) = self.collect() {
                    log::error!("error finishing an interrupted copying collection: {e:?}");
                }
            }
            CopyingCollectionPhase::ProcessRoots | CopyingCollectionPhase::Done => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vm_copying_header_size_align() {
        assert!(
            wasmtime_environ::copying::HEADER_SIZE as usize
                <= core::mem::size_of::<VMCopyingHeader>(),
        );
        assert!(
            wasmtime_environ::copying::HEADER_SIZE as usize
                >= core::mem::offset_of!(VMCopyingHeader, object_size) + 4,
        );
        // The struct's natural alignment must not exceed ALIGN, which is
        // enforced by the bump allocator.
        assert!(
            core::mem::align_of::<VMCopyingHeader>() <= wasmtime_environ::copying::ALIGN as usize,
        );
    }

    #[test]
    fn vm_copying_array_header_length_offset() {
        assert_eq!(
            wasmtime_environ::copying::ARRAY_LENGTH_OFFSET,
            wasmtime_environ::copying::HEADER_SIZE,
        );
    }

    #[test]
    fn vm_copying_header_object_size_offset() {
        assert_eq!(
            // object_size comes right after the VMGcHeader
            wasmtime_environ::VM_GC_HEADER_SIZE,
            u32::try_from(core::mem::offset_of!(VMCopyingHeader, object_size)).unwrap(),
        );
    }

    #[test]
    fn vm_copying_forwarding_ref_offset() {
        assert_eq!(
            wasmtime_environ::copying::FORWARDING_REF_OFFSET,
            wasmtime_environ::copying::HEADER_SIZE,
        );
        assert!(
            core::mem::offset_of!(VMCopyingExternRef, host_data)
                >= wasmtime_environ::copying::FORWARDING_REF_OFFSET as usize + 4
        );
    }

    #[test]
    fn vm_copying_header_and_forwarding_ref_size() {
        // The forwarding ref data (at FORWARDING_REF_OFFSET) plus its size
        // must fit within MIN_OBJECT_SIZE, so every object has room for
        // the forwarding pointer during collection.
        assert!(
            wasmtime_environ::copying::FORWARDING_REF_OFFSET as usize
                + core::mem::size_of::<Option<VMGcRef>>()
                <= wasmtime_environ::copying::MIN_OBJECT_SIZE as usize,
        );
    }

    #[test]
    fn semi_space_split_stays_aligned() {
        fn check(len: usize) {
            let capacity = round_down_heap_capacity(len);
            assert_eq!(
                capacity % (2 * ALIGN),
                0,
                "capacity {capacity:#x} for len {len:#x} is not a multiple of 2*ALIGN",
            );
            assert_eq!(
                (capacity / 2) % ALIGN,
                0,
                "halfway {:#x} for len {len:#x} is not a multiple of ALIGN",
                capacity / 2,
            );
        }

        for len in [
            0usize,
            usize::try_from(ALIGN).unwrap(),
            usize::try_from(2 * ALIGN).unwrap(),
            4096,
            1 << 16,
            // Largest page-aligned value below 2^32.
            0xffff_0000,
            usize::try_from(u32::MAX).unwrap(),
        ] {
            check(len);
        }

        #[cfg(target_pointer_width = "64")]
        for len in [1usize << 32, 3usize << 32] {
            check(len);
        }
    }
}
