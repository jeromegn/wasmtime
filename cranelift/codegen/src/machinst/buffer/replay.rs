//! Offscript: record what was emitted into a `MachBuffer`, block by block, and
//! emit it again with the blocks in another order.
//!
//! The finished bytes cannot simply be moved around. Which branches exist, their
//! condition and their length, and the order of the constant pool and of the
//! deferred traps all follow from the block order. So this records the
//! operations that the emitter performed, each with the bytes put before it,
//! and `MachBuffer::replay_blocks` performs them again. The usual branch
//! optimizations then see what they would have seen had the instructions been
//! emitted in the new order.
//!
//! Three properties make a block's events independent of its position:
//!
//! - Offsets are relative to the end of the buffer at the time of the event, and
//!   may not reach back past the last point where branches could be edited.
//! - A label is either that of a block or one that the same block created,
//!   deferred traps and constants included. The latter are numbered from the
//!   start of the block, and replay allocates new ones.
//! - A block neither starts nor ends within a source location.
//!
//! An operation that breaks these rules or has no event here ends the recording,
//! and `take_recording` then returns `None`. So does code that outgrows
//! `MAX_RECORDING_BYTES`. For short-range branches, record island checks,
//! never the islands themselves. A different block order changes deadlines.
//! On x64 branches reach 2 GiB and bounded records need no such checks.
//!
//! Bytes are captured before fixups are applied to them, so displacements still
//! hold only their addends.
//!
//! A recording never leaves the process, but names things by index: replay it
//! only for the function it came from, with the same external names and
//! constants.

use super::{
    ExceptionContextLoc, LabelOrOffset, MachBuffer, MachBufferInner, MachExceptionHandler,
    MachLabel, MachReloc, RelocTarget,
};
use crate::binemit::{Addend, CodeOffset, Reloc};
use crate::ir::{ExceptionTag, ExternalName, KnownSymbol, RelSourceLoc, TrapCode, UserStackMap};
use crate::isa::unwind::UnwindInst;
use crate::machinst::{BlockIndex, MachInstLabelUse, VCodeConstant, VCodeInst};
use alloc::boxed::Box;
use alloc::vec::Vec;
use core::mem;
use cranelift_control::ControlPlane;
use postcard::ser_flavors::Flavor;
use serde::de::DeserializeOwned;
use serde_derive::{Deserialize, Serialize};
use smallvec::SmallVec;

/// The most that one function's recording may take, for its events and the
/// index of its blocks together.
const MAX_RECORDING_BYTES: usize = 2 << 20;

/// In `Recorder::starts`, a block that has not been recorded.
const NOT_RECORDED: u32 = u32::MAX;

/// A label: twice the index of a block, or one more than twice the number of a
/// label among those that the current block created.
#[derive(Clone, Copy, Serialize, Deserialize)]
struct LabelRef(u32);

/// An operation on the buffer. `at` is relative to the end of the buffer.
///
/// Some are followed by a payload that has its own encoding.
#[derive(Serialize, Deserialize)]
enum Event {
    /// Followed by this many bytes of code.
    Code(u32),
    /// Zero for the ordinary post-instruction check. Otherwise the explicit
    /// reservation before a potentially long instruction sequence.
    CheckIsland(u32),
    /// A byte count of instructions, followed by that many four-byte
    /// instructions. Check the island deadline after *each* one.
    CheckedWords,
    NewLabel,
    BindLabel(LabelRef),
    UseLabel {
        at: i32,
        label: LabelRef,
        /// From `MachInstLabelUse::replay_tag`.
        kind: u8,
    },
    UncondBranch {
        len: u32,
        target: LabelRef,
    },
    /// Followed by the inverted branch, of the same length.
    CondBranch {
        len: u32,
        target: LabelRef,
    },
    /// Creates a label.
    DeferTrap(TrapCode),
    /// Creates a label, as far as numbering goes, even if the constant already
    /// has one.
    Constant(u32),
    Trap(TrapCode),
    /// Followed by an `ExternalName`.
    Reloc {
        at: i32,
        kind: Reloc,
        addend: Addend,
    },
    /// Followed by this many `Handler`s.
    CallSite {
        frame_offset: Option<u32>,
        handlers: u32,
    },
    /// Followed by an `UnwindInst`.
    Unwind,
    /// Followed by a finalized `UserStackMap`.
    StackMap {
        at: i32,
        span: u32,
    },
    StartSrcLoc(RelSourceLoc),
    EndSrcLoc,
    EndBlock,
    /// Creates a label. Followed by this many bytes of code, which end up out
    /// of line.
    DeferCode {
        len: u32,
        jump_at: u32,
        kind: u8,
        target: LabelRef,
    },
}

/// A `MachExceptionHandler`.
#[derive(Serialize, Deserialize)]
enum Handler {
    Tag(ExceptionTag, LabelRef),
    Default(LabelRef),
    Context(ExceptionContextLoc),
}

/// The operations that emitted a function, for `MachBuffer::replay_blocks`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct BlockRecording {
    /// Each block's events, up to an `EndBlock`.
    #[serde(with = "stream")]
    events: Box<[u8]>,
    /// Where in `events` each block starts, by block index.
    starts: Box<[u32]>,
    /// The block that was emitted first, together with the prologue.
    entry: u32,
    /// How many bytes of code the events hold.
    code_bytes: u32,
}

// The recording is already encoded. Copy the payload in bulk instead of
// dispatching to the serializer once per instruction byte.
mod stream {
    use alloc::boxed::Box;
    use serde::{Deserialize, Deserializer, Serializer};

    pub(super) fn serialize<S: Serializer>(bytes: &[u8], s: S) -> Result<S::Ok, S::Error> {
        s.serialize_bytes(bytes)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Box<[u8]>, D::Error> {
        <&[u8]>::deserialize(d).map(Box::from)
    }
}

/// Appends to a vector without ever growing it past a limit.
struct Bounded<'a> {
    bytes: &'a mut Vec<u8>,
    limit: usize,
}

impl Flavor for Bounded<'_> {
    type Output = ();

    fn try_extend(&mut self, data: &[u8]) -> postcard::Result<()> {
        if data.len() > self.limit - self.bytes.len() {
            return Err(postcard::Error::SerializeBufferFull);
        }
        let len = self.bytes.len() + data.len();
        if len > self.bytes.capacity() {
            let capacity = len.max(self.bytes.capacity() * 2).max(256).min(self.limit);
            self.bytes.reserve_exact(capacity - self.bytes.len());
        }
        self.bytes.extend_from_slice(data);
        Ok(())
    }

    #[inline]
    fn try_push(&mut self, data: u8) -> postcard::Result<()> {
        // Most tags and small offsets use a single byte. Only go through
        // the bounded growth path when there is no room for that byte.
        if self.bytes.len() < self.bytes.capacity() && self.bytes.len() < self.limit {
            self.bytes.push(data);
            Ok(())
        } else {
            self.try_extend(&[data])
        }
    }

    fn finalize(self) -> postcard::Result<()> {
        Ok(())
    }
}

/// A recording in progress. Its methods return `None` for what cannot be
/// recorded, after which the recorder must be dropped.
pub(super) struct Recorder {
    events: Vec<u8>,
    /// The most that `events` may hold.
    limit: usize,
    starts: Vec<u32>,
    entry: Option<u32>,
    /// The block being recorded.
    block: Option<u32>,
    code_bytes: u32,
    paused: bool,
    /// The buffer's bytes up to here are in `events`, or are to be left out.
    synced: usize,
    /// Index of the last CheckedWords length. We extend it only when its
    /// payload still ends exactly at the end of the stream.
    words: Option<usize>,
    /// Events may not refer to offsets before this one, where branches were
    /// last edited or a block started.
    floor: CodeOffset,
    /// The numbers, counted from one over the whole function, of the labels
    /// after those of the blocks. Zero is for labels that were not recorded.
    labels: Vec<u32>,
    /// The number that the next label gets.
    next_label: u32,
    /// The number of the current block's first label.
    first_label: u32,
}

impl Recorder {
    /// `None` if the index of the blocks alone would be too large.
    fn new(blocks: usize) -> Option<Recorder> {
        let index_bytes = blocks.checked_mul(mem::size_of::<u32>())?;
        Some(Recorder {
            events: Vec::new(),
            limit: MAX_RECORDING_BYTES.checked_sub(index_bytes)?,
            starts: vec![NOT_RECORDED; blocks],
            entry: None,
            block: None,
            code_bytes: 0,
            paused: false,
            synced: 0,
            words: None,
            floor: 0,
            labels: Vec::new(),
            next_label: 1,
            first_label: 1,
        })
    }

    fn put<T: serde::Serialize>(&mut self, value: &T) -> Option<()> {
        let output = Bounded {
            bytes: &mut self.events,
            limit: self.limit,
        };
        postcard::serialize_with_flavor(value, output).ok()
    }

    fn put_bytes(&mut self, bytes: &[u8]) -> Option<()> {
        let mut output = Bounded {
            bytes: &mut self.events,
            limit: self.limit,
        };
        output.try_extend(bytes).ok()
    }

    fn event(&mut self, event: Event) -> Option<()> {
        self.block?;
        self.put(&event)
    }

    /// Capture the bytes emitted since the last event.
    fn sync(&mut self, data: &[u8]) -> Option<()> {
        let new = data.get(self.synced..)?;
        if !new.is_empty() {
            let len = u32::try_from(new.len()).ok()?;
            self.event(Event::Code(len))?;
            self.put_bytes(new)?;
            // Cannot overflow, with these bytes all in `events`.
            self.code_bytes += len;
            self.synced = data.len();
        }
        Some(())
    }

    /// On Arm most machine instructions emit one word. Keep a run of
    /// those in one event, while retaining the precise check boundaries of
    /// pseudo-instructions that emit no code or several instructions.
    fn island_check(&mut self, data: &[u8], distance: CodeOffset) -> Option<()> {
        let bytes = data.get(self.synced..)?;
        if distance != 0 || bytes.len() != 4 {
            self.sync(data)?;
            return self.event(Event::CheckIsland(distance));
        }
        let run = self.words.filter(|&i| {
            let count = self.events[i];
            count < u8::MAX && i + 1 + usize::from(count) * 4 == self.events.len()
        });
        if let Some(i) = run {
            self.events[i] += 1;
        } else {
            self.event(Event::CheckedWords)?;
            self.words = Some(self.events.len());
            self.put_bytes(&[1])?;
        }
        self.put_bytes(bytes)?;
        self.code_bytes += 4;
        self.synced = data.len();
        Some(())
    }

    /// Continue after bytes that were edited or are to be left out.
    fn restart(&mut self, data: &[u8]) {
        self.synced = data.len();
        self.floor = data.len() as CodeOffset;
    }

    fn start_block(&mut self, index: usize, data: &[u8]) -> Option<()> {
        self.end_block(data)?;
        let start = self.starts.get_mut(index)?;
        if *start != NOT_RECORDED {
            return None;
        }
        // Both fit, given `MAX_RECORDING_BYTES`.
        *start = self.events.len() as u32;
        let index = index as u32;
        self.block = Some(index);
        self.entry.get_or_insert(index);
        self.first_label = self.next_label;
        self.restart(data);
        Some(())
    }

    fn end_block(&mut self, data: &[u8]) -> Option<()> {
        self.sync(data)?;
        if self.block.is_some() {
            self.event(Event::EndBlock)?;
            self.block = None;
        }
        Some(())
    }

    fn finish(mut self, data: &[u8]) -> Option<BlockRecording> {
        self.end_block(data)?;
        if self.starts.contains(&NOT_RECORDED) {
            return None;
        }
        Some(BlockRecording {
            events: self.events.into_boxed_slice(),
            starts: self.starts.into_boxed_slice(),
            entry: self.entry?,
            code_bytes: self.code_bytes,
        })
    }

    /// `offset`, relative to the end of the buffer.
    fn relative(&self, offset: CodeOffset) -> Option<i32> {
        if offset < self.floor {
            return None;
        }
        i32::try_from(i64::from(offset) - self.synced as i64).ok()
    }

    fn define_label(&mut self, label: MachLabel) -> Option<()> {
        let index = (label.0 as usize).checked_sub(self.starts.len())?;
        // Bound the temporary label translation table separately.
        if index >= MAX_RECORDING_BYTES / mem::size_of::<u32>() {
            return None;
        }
        if index >= self.labels.len() {
            self.labels.resize(index + 1, 0);
        }
        self.labels[index] = self.next_label;
        self.next_label += 1;
        Some(())
    }

    fn label(&self, label: MachLabel) -> Option<LabelRef> {
        match (label.0 as usize).checked_sub(self.starts.len()) {
            None => Some(LabelRef(label.0 << 1)),
            Some(index) => {
                // Labels of other blocks have lower numbers.
                let number = self.labels.get(index)?.checked_sub(self.first_label)?;
                Some(LabelRef(number << 1 | 1))
            }
        }
    }

    pub(super) fn new_label(&mut self, label: MachLabel) -> Option<()> {
        self.define_label(label)?;
        self.event(Event::NewLabel)
    }

    pub(super) fn constant(&mut self, constant: VCodeConstant, label: MachLabel) -> Option<()> {
        self.define_label(label)?;
        self.event(Event::Constant(constant.as_u32()))
    }

    pub(super) fn defer_trap(&mut self, label: MachLabel, code: TrapCode) -> Option<()> {
        self.define_label(label)?;
        self.event(Event::DeferTrap(code))
    }

    pub(super) fn defer_code(
        &mut self,
        label: MachLabel,
        bytes: &[u8],
        jump_at: CodeOffset,
        kind: Option<u8>,
        target: MachLabel,
    ) -> Option<()> {
        let target = self.label(target)?;
        self.define_label(label)?;
        self.event(Event::DeferCode {
            len: u32::try_from(bytes.len()).ok()?,
            jump_at,
            kind: kind?,
            target,
        })?;
        self.put_bytes(bytes)
    }

    pub(super) fn bind_label(&mut self, label: MachLabel) -> Option<()> {
        if (label.0 as usize) < self.starts.len() && self.block != Some(label.0) {
            return None;
        }
        let label = self.label(label)?;
        self.event(Event::BindLabel(label))
    }

    pub(super) fn use_label(
        &mut self,
        offset: CodeOffset,
        label: MachLabel,
        kind: Option<u8>,
    ) -> Option<()> {
        let event = Event::UseLabel {
            at: self.relative(offset)?,
            label: self.label(label)?,
            kind: kind?,
        };
        self.event(event)
    }

    pub(super) fn uncond_branch(&mut self, len: u32, target: MachLabel) -> Option<()> {
        let target = self.label(target)?;
        self.event(Event::UncondBranch { len, target })
    }

    pub(super) fn cond_branch(
        &mut self,
        len: u32,
        target: MachLabel,
        inverted: &[u8],
    ) -> Option<()> {
        if inverted.len() != len as usize {
            return None;
        }
        let target = self.label(target)?;
        self.event(Event::CondBranch { len, target })?;
        self.put_bytes(inverted)
    }

    pub(super) fn trap(&mut self, code: TrapCode) -> Option<()> {
        self.event(Event::Trap(code))
    }

    pub(super) fn reloc(
        &mut self,
        offset: CodeOffset,
        kind: Reloc,
        target: &RelocTarget,
        addend: Addend,
    ) -> Option<()> {
        let name = match target {
            // Counters are to be left out, so this one escaped the pause.
            RelocTarget::ExternalName(ExternalName::KnownSymbol(KnownSymbol::BlockCounters)) => {
                return None;
            }
            RelocTarget::ExternalName(name) => name,
            // Not used on x64.
            RelocTarget::Label(_) => return None,
        };
        let at = self.relative(offset)?;
        self.event(Event::Reloc { at, kind, addend })?;
        self.put(name)
    }

    pub(super) fn call_site(
        &mut self,
        frame_offset: Option<u32>,
        handlers: &[MachExceptionHandler],
    ) -> Option<()> {
        self.event(Event::CallSite {
            frame_offset,
            handlers: u32::try_from(handlers.len()).ok()?,
        })?;
        for handler in handlers {
            let label = |target: LabelOrOffset| {
                if target.is_label() {
                    self.label(target.as_label())
                } else {
                    None
                }
            };
            let handler = match *handler {
                MachExceptionHandler::Tag(tag, target) => Handler::Tag(tag, label(target)?),
                MachExceptionHandler::Default(target) => Handler::Default(label(target)?),
                MachExceptionHandler::Context(loc) => Handler::Context(loc),
            };
            self.put(&handler)?;
        }
        Some(())
    }

    pub(super) fn unwind(&mut self, unwind: &UnwindInst) -> Option<()> {
        self.event(Event::Unwind)?;
        self.put(unwind)
    }

    pub(super) fn stack_map(
        &mut self,
        return_addr: CodeOffset,
        span: u32,
        stack_map: &UserStackMap,
    ) -> Option<()> {
        let at = self.relative(return_addr)?;
        self.event(Event::StackMap { at, span })?;
        self.put(stack_map)
    }

    pub(super) fn start_srcloc(&mut self, loc: RelSourceLoc) -> Option<()> {
        self.event(Event::StartSrcLoc(loc))
    }

    pub(super) fn end_srcloc(&mut self) -> Option<()> {
        self.event(Event::EndSrcLoc)
    }
}

/// Reads back what a `Recorder` wrote.
struct Events<'a>(&'a [u8]);

impl<'a> Events<'a> {
    fn next<T: DeserializeOwned>(&mut self) -> Option<T> {
        let (value, rest) = postcard::take_from_bytes(self.0).ok()?;
        self.0 = rest;
        Some(value)
    }

    fn bytes(&mut self, len: u32) -> Option<&'a [u8]> {
        let (bytes, rest) = self.0.split_at_checked(len as usize)?;
        self.0 = rest;
        Some(bytes)
    }
}

/// Find a label. `labels` are those that the current block has created so far.
fn resolve(LabelRef(label): LabelRef, blocks: usize, labels: &[MachLabel]) -> Option<MachLabel> {
    let index = (label >> 1) as usize;
    if label & 1 != 0 {
        labels.get(index).copied()
    } else {
        (index < blocks).then(|| MachLabel(index as u32))
    }
}

impl<I: VCodeInst> MachBuffer<I> {
    /// Record the blocks emitted from here on, for `replay_blocks`.
    ///
    /// Call this on a buffer without code, once it has labels for its `blocks`
    /// blocks and knows its constants. Does nothing on targets whose code
    /// cannot be replayed.
    pub(crate) fn start_recording(&mut self, blocks: usize) {
        let supported = I::LabelUse::RECORD_TARGET.is_some();
        self.recorder = if supported
            && self.inner.data.is_empty()
            && self.cur_srcloc.is_none()
            && self.label_offsets.len() == blocks
        {
            Recorder::new(blocks).map(Box::new)
        } else {
            None
        };
    }

    /// The code from here on is that of the block `index`. This goes before
    /// everything that belongs to the block, its label and, for the entry, the
    /// prologue included.
    pub(crate) fn record_block(&mut self, index: usize) {
        let in_srcloc = self.cur_srcloc.is_some();
        if let Some(recorder) = &mut self.recorder {
            if in_srcloc
                || recorder.paused
                || recorder.start_block(index, &self.inner.data).is_none()
            {
                self.recorder = None;
            }
        }
    }

    /// Capture bytes before any island can patch or move them.
    #[inline]
    pub(crate) fn record_island_check(&mut self, distance: CodeOffset) {
        if I::LabelUse::RECORD_TARGET == Some(crate::machinst::EmissionTarget::Aarch64) {
            if let Some(r) = &mut self.recorder {
                if !r.paused && r.island_check(&self.inner.data, distance).is_none() {
                    self.recorder = None;
                }
            }
        }
    }

    /// Leave out what is emitted until `resume_recording`.
    pub(crate) fn pause_recording(&mut self) {
        if let Some(recorder) = &mut self.recorder {
            if recorder.paused || recorder.sync(&self.inner.data).is_none() {
                self.recorder = None;
            } else {
                recorder.paused = true;
            }
        }
    }

    /// Record again after `pause_recording`.
    pub(crate) fn resume_recording(&mut self) {
        if let Some(recorder) = &mut self.recorder {
            recorder.paused = false;
            recorder.restart(&self.inner.data);
        }
    }

    /// The recording, if everything since `start_recording` could be recorded.
    /// Call this after the last block, before `optimize_branches`.
    pub(crate) fn take_recording(&mut self) -> Option<BlockRecording> {
        let recorder = self.recorder.take()?;
        if recorder.paused || self.cur_srcloc.is_some() {
            return None;
        }
        recorder.finish(&self.inner.data)
    }

    /// Report an operation, before it is performed.
    #[inline]
    pub(super) fn record_event(
        &mut self,
        event: impl FnOnce(&mut Recorder, &MachBufferInner) -> Option<()>,
    ) {
        if I::LabelUse::RECORD_TARGET.is_some() && self.recorder.is_some() {
            self.record_event_slow(event);
        }
    }

    #[cold]
    #[inline(never)]
    fn record_event_slow(
        &mut self,
        event: impl FnOnce(&mut Recorder, &MachBufferInner) -> Option<()>,
    ) {
        if let Some(recorder) = &mut self.recorder {
            if recorder.paused {
                return;
            }
            let recorded = recorder
                .sync(&self.inner.data)
                .and_then(|()| event(&mut **recorder, &*self.inner));
            if recorded.is_none() {
                crate::trace!("this function's blocks cannot be recorded");
                self.recorder = None;
            }
        }
    }

    /// Continue with a recorder that was set aside while branches were edited.
    pub(super) fn reattach_recorder(&mut self, mut recorder: Box<Recorder>) {
        recorder.restart(&self.inner.data);
        self.recorder = Some(recorder);
    }

    /// Emit the recorded blocks in the given order, which must have every block
    /// once and start with the same one as the recorded order did.
    ///
    /// The buffer must be as it was for `start_recording`, and is left as it
    /// was for `take_recording`, but without what was emitted during pauses:
    /// the caller has yet to optimize the last branches and finish the buffer.
    ///
    /// Returns `None` if the recording does not fit the buffer or the order.
    /// The buffer may then have some of the code already; discard it.
    #[cfg(test)]
    pub(crate) fn replay_blocks(
        &mut self,
        recording: &BlockRecording,
        order: &[BlockIndex],
        ctrl_plane: &mut ControlPlane,
    ) -> Option<()> {
        self.replay_blocks_with(recording, order, ctrl_plane, |_, _| {})
    }

    /// As `replay_blocks`, and tells `emitted` which relocations came from
    /// each block.
    pub(crate) fn replay_blocks_with(
        &mut self,
        recording: &BlockRecording,
        order: &[BlockIndex],
        ctrl_plane: &mut ControlPlane,
        mut emitted: impl FnMut(BlockIndex, core::ops::Range<usize>),
    ) -> Option<()> {
        let blocks = recording.starts.len();
        if self.recorder.is_some()
            || !self.inner.data.is_empty()
            || self.cur_srcloc.is_some()
            || self.label_offsets.len() != blocks
            || order.len() != blocks
            || order.first()?.index() != recording.entry as usize
        {
            return None;
        }
        // With as many entries as blocks, no repetition means none is missing.
        let mut seen = vec![false; blocks];
        for block in order {
            if mem::replace(seen.get_mut(block.index())?, true) {
                return None;
            }
        }

        self.inner.data.reserve(recording.code_bytes as usize);
        let mut labels = Vec::new();
        for block in order {
            labels.clear();
            let start = recording.starts[block.index()] as usize;
            let mut events = Events(recording.events.get(start..)?);
            let first_reloc = self.inner.relocs.len();
            while self.replay_event(&mut events, blocks, &mut labels, ctrl_plane)? {}
            emitted(*block, first_reloc..self.inner.relocs.len());
        }
        Some(())
    }

    fn check_island(&mut self, distance: CodeOffset, ctrl_plane: &mut ControlPlane) -> Option<()> {
        let lookahead = if distance == 0 {
            I::worst_case_size() + I::worst_case_island_growth()
        } else {
            distance
        };
        if self.island_needed(lookahead) {
            let target = self.get_label();
            if !I::emit_replay_jump(self, target) {
                return None;
            }
            self.emit_island(distance, ctrl_plane);
            self.bind_label(target, ctrl_plane);
        }
        Some(())
    }

    /// Returns whether the block has more events.
    fn replay_event(
        &mut self,
        events: &mut Events<'_>,
        blocks: usize,
        labels: &mut Vec<MachLabel>,
        ctrl_plane: &mut ControlPlane,
    ) -> Option<bool> {
        let here = self.cur_offset();
        match events.next::<Event>()? {
            Event::Code(len) => self.put_data(events.bytes(len)?),
            Event::CheckIsland(distance) => self.check_island(distance, ctrl_plane)?,
            Event::CheckedWords => {
                let words = u32::from(events.bytes(1)?[0]);
                for word in events.bytes(words * 4)?.chunks_exact(4) {
                    self.put_data(word);
                    self.check_island(0, ctrl_plane)?;
                }
            }
            Event::NewLabel => labels.push(self.get_label()),
            Event::BindLabel(label) => {
                self.bind_label(resolve(label, blocks, labels)?, ctrl_plane);
            }
            Event::UseLabel { at, label, kind } => self.use_label_at_offset(
                here.checked_add_signed(at)?,
                resolve(label, blocks, labels)?,
                I::LabelUse::from_replay_tag(kind)?,
            ),
            Event::UncondBranch { len, target } => self.add_uncond_branch(
                here,
                here.checked_add(len)?,
                resolve(target, blocks, labels)?,
            ),
            Event::CondBranch { len, target } => self.add_cond_branch(
                here,
                here.checked_add(len)?,
                resolve(target, blocks, labels)?,
                events.bytes(len)?,
            ),
            Event::DeferTrap(code) => labels.push(self.defer_trap(code)),
            Event::Constant(constant) => {
                let constant = VCodeConstant::from_u32(constant);
                self.constants.get(constant)?;
                labels.push(self.get_label_for_constant(constant));
            }
            Event::Trap(code) => self.add_trap(code),
            Event::Reloc { at, kind, addend } => {
                let target = RelocTarget::ExternalName(events.next()?);
                self.inner.relocs.push(MachReloc {
                    offset: here.checked_add_signed(at)?,
                    kind,
                    target,
                    addend,
                });
            }
            Event::CallSite {
                frame_offset,
                handlers,
            } => {
                let mut list = SmallVec::<[MachExceptionHandler; 4]>::new();
                for _ in 0..handlers {
                    list.push(match events.next::<Handler>()? {
                        Handler::Tag(tag, label) => {
                            MachExceptionHandler::Tag(tag, resolve(label, blocks, labels)?.into())
                        }
                        Handler::Default(label) => {
                            MachExceptionHandler::Default(resolve(label, blocks, labels)?.into())
                        }
                        Handler::Context(loc) => MachExceptionHandler::Context(loc),
                    });
                }
                self.add_try_call_site(frame_offset, list.into_iter());
            }
            Event::Unwind => self.add_unwind(events.next()?),
            Event::StackMap { at, span } => {
                let return_addr = here.checked_add_signed(at)?;
                self.push_user_stack_map_sp_relative(return_addr, span, events.next()?);
            }
            Event::StartSrcLoc(loc) => {
                self.start_srcloc(loc);
            }
            Event::EndSrcLoc => self.end_srcloc(),
            Event::DeferCode {
                len,
                jump_at,
                kind,
                target,
            } => {
                let target = resolve(target, blocks, labels)?;
                let kind = I::LabelUse::from_replay_tag(kind)?;
                let bytes = events.bytes(len)?;
                labels.push(self.defer_code(bytes, jump_at, kind, target));
            }
            Event::EndBlock => return Some(false),
        }
        Some(true)
    }
}

#[cfg(all(test, feature = "x86"))]
mod tests {
    use super::*;
    use crate::isa::x64::Inst;
    use crate::machinst::{
        MachBufferFinalized, MachInst, MachInstEmit, VCodeConstantData, VCodeConstants,
    };

    type LabelUse = <Inst as MachInst>::LabelUse;
    type Buffer = MachBuffer<Inst>;

    const BLOCKS: usize = 7;

    fn block(index: usize) -> MachLabel {
        MachLabel::from_block(BlockIndex::new(index))
    }

    fn jcc(buffer: &mut Buffer, cc: u8, target: MachLabel) {
        let start = buffer.cur_offset();
        buffer.use_label_at_offset(start + 2, target, LabelUse::BranchRel32);
        let inverted = [0x0f, 0x80 | (cc ^ 1), 0, 0, 0, 0];
        buffer.add_cond_branch(start, start + 6, target, &inverted);
        buffer.put_data(&[0x0f, 0x80 | cc, 0, 0, 0, 0]);
    }

    /// A branch that is not up for optimization, as within an instruction.
    fn plain_jcc(buffer: &mut Buffer, cc: u8, target: MachLabel) {
        let start = buffer.cur_offset();
        buffer.use_label_at_offset(start + 2, target, LabelUse::BranchRel32);
        buffer.put_data(&[0x0f, 0x80 | cc, 0, 0, 0, 0]);
    }

    fn jmp(buffer: &mut Buffer, target: MachLabel) {
        let start = buffer.cur_offset();
        buffer.use_label_at_offset(start + 1, target, LabelUse::BranchRel32);
        buffer.add_uncond_branch(start, start + 5, target);
        buffer.put_data(&[0xe9, 0, 0, 0, 0]);
    }

    /// movsd xmm0, [rip + constant]
    fn load(buffer: &mut Buffer, constant: u32) {
        buffer.put_data(&[0xf2, 0x0f, 0x10, 0x05]);
        let label = buffer.get_label_for_constant(VCodeConstant::from_u32(constant));
        buffer.use_label_at_offset(buffer.cur_offset(), label, LabelUse::JmpRel32);
        buffer.put4(0);
    }

    fn call(buffer: &mut Buffer) {
        buffer.put_data(&[0xe8, 0, 0, 0, 0]);
        let end = buffer.cur_offset();
        let name = ExternalName::testcase("callee");
        buffer.add_reloc_at_offset(end - 4, Reloc::X86CallPCRel4, &name, -4);
        let map = UserStackMap::from_sp_offsets([8, 24]);
        buffer.push_user_stack_map_sp_relative(end, 48, map);
    }

    fn body(buffer: &mut Buffer, index: usize, ctrl_plane: &mut ControlPlane) {
        let trap = TrapCode::HEAP_OUT_OF_BOUNDS;
        buffer.start_srcloc(RelSourceLoc::new(100 + index as u32));
        match index {
            0 => {
                let label = buffer.defer_trap(trap);
                plain_jcc(buffer, 4, label);
                jcc(buffer, 5, block(2));
                jmp(buffer, block(1));
            }
            1 => {
                // An inner loop, and a forward branch over some code.
                load(buffer, 0);
                let (again, done) = (buffer.get_label(), buffer.get_label());
                buffer.bind_label(again, ctrl_plane);
                buffer.put1(0x90);
                plain_jcc(buffer, 4, done);
                buffer.add_trap(trap);
                buffer.put_data(&[0x8b, 0x07]);
                jcc(buffer, 5, again);
                buffer.bind_label(done, ctrl_plane);
                jmp(buffer, block(3));
            }
            2 => {
                load(buffer, 1);
                load(buffer, 0);
                call(buffer);
                let handlers = [
                    MachExceptionHandler::Context(ExceptionContextLoc::SPOffset(16)),
                    MachExceptionHandler::Tag(
                        ExceptionTag::with_number(3).unwrap(),
                        block(5).into(),
                    ),
                    MachExceptionHandler::Default(block(6).into()),
                ];
                buffer.add_try_call_site(Some(64), handlers.into_iter());
                jmp(buffer, block(3));
            }
            // Only a branch, which the labels are redirected past.
            3 => jmp(buffer, block(4)),
            4 => {
                // Out-of-line code that comes back.
                let done = buffer.get_label();
                let code = [0x90, 0x90, 0xe9, 0, 0, 0, 0];
                let rare = buffer.defer_code(&code, 3, LabelUse::JmpRel32, done);
                plain_jcc(buffer, 0, rare);
                buffer.bind_label(done, ctrl_plane);
                jcc(buffer, 2, block(1));
                jmp(buffer, block(6));
            }
            5 => {
                // A jump table.
                let table = buffer.get_label();
                buffer.put_data(&[0x48, 0x8d, 0x05]);
                buffer.use_label_at_offset(buffer.cur_offset(), table, LabelUse::JmpRel32);
                buffer.put4(0);
                buffer.put_data(&[0xff, 0xe0]);
                buffer.bind_label(table, ctrl_plane);
                for (at, target) in [1, 2, 3].into_iter().enumerate() {
                    let offset = buffer.cur_offset();
                    buffer.use_label_at_offset(offset, block(target), LabelUse::PCRel32);
                    buffer.put4(4 * at as u32);
                }
            }
            _ => {
                // Far enough to keep branches across it long.
                buffer.put_data(&[0x90; 150]);
                call(buffer);
                buffer.add_call_site();
                let label = buffer.defer_trap(TrapCode::INTEGER_OVERFLOW);
                plain_jcc(buffer, 0, label);
                buffer.put1(0xc3);
            }
        }
        buffer.end_srcloc();
    }

    fn constants() -> VCodeConstants {
        let mut constants = VCodeConstants::default();
        constants.insert(VCodeConstantData::U64([1; 8]));
        constants.insert(VCodeConstantData::U64([2; 8]));
        constants
    }

    fn new_buffer(blocks: usize) -> Buffer {
        let mut buffer = Buffer::new();
        buffer.reserve_labels_for_blocks(blocks);
        buffer.register_constants(&constants());
        buffer
    }

    /// Emit the blocks, optionally with counters that a recording leaves out.
    fn emit(buffer: &mut Buffer, order: &[BlockIndex], counters: bool) {
        let ctrl_plane = &mut ControlPlane::default();
        for &index in order {
            let index = index.index();
            buffer.record_block(index);
            if index == 0 {
                buffer.start_srcloc(RelSourceLoc::default());
                buffer.put1(0x55);
                buffer.add_unwind(UnwindInst::PushFrameRegs {
                    offset_upward_to_caller_sp: 16,
                });
                buffer.put_data(&[0x48, 0x89, 0xe5]);
                buffer.add_unwind(UnwindInst::StackAlloc { size: 32 });
                buffer.end_srcloc();
            }
            buffer.bind_label(block(index), ctrl_plane);
            if counters {
                buffer.pause_recording();
                assert!(Inst::emit_block_counter(buffer, index as u32));
                buffer.resume_recording();
            }
            body(buffer, index, ctrl_plane);
        }
    }

    fn finish(mut buffer: Buffer) -> MachBufferFinalized {
        let ctrl_plane = &mut ControlPlane::default();
        buffer.optimize_branches(ctrl_plane);
        buffer.shorten_branches(&mut [], &mut []);
        buffer.finish(&constants(), ctrl_plane)
    }

    fn replay(recording: &BlockRecording, order: &[BlockIndex]) -> Option<MachBufferFinalized> {
        let mut buffer = new_buffer(BLOCKS);
        buffer.replay_blocks(recording, order, &mut ControlPlane::default())?;
        Some(finish(buffer))
    }

    fn blocks(indices: &[usize]) -> Vec<BlockIndex> {
        indices.iter().map(|&i| BlockIndex::new(i)).collect()
    }

    /// Every order of the blocks that starts with the entry.
    fn orders() -> Vec<Vec<BlockIndex>> {
        fn extend(order: &mut Vec<usize>, orders: &mut Vec<Vec<BlockIndex>>) {
            if order.len() == BLOCKS {
                orders.push(blocks(order));
                return;
            }
            for next in 0..BLOCKS {
                if !order.contains(&next) {
                    order.push(next);
                    extend(order, orders);
                    order.pop();
                }
            }
        }
        let mut orders = Vec::new();
        extend(&mut vec![0], &mut orders);
        orders
    }

    fn record(order: &[BlockIndex]) -> BlockRecording {
        let mut buffer = new_buffer(BLOCKS);
        buffer.start_recording(BLOCKS);
        emit(&mut buffer, order, true);
        buffer.take_recording().unwrap()
    }

    #[test]
    fn replay_matches_emission_in_every_order() {
        let orders = orders();
        assert_eq!(orders.len(), 720);
        let recordings = [
            record(&orders[0]),
            record(&orders[orders.len() - 1]),
            record(&blocks(&[0, 3, 1, 6, 4, 2, 5])),
        ];
        for order in &orders {
            let mut expected = new_buffer(BLOCKS);
            emit(&mut expected, order, false);
            let expected = finish(expected);
            for recording in &recordings {
                assert!(replay(recording, order).unwrap() == expected, "{order:?}");
            }
        }
    }

    #[test]
    fn recording_does_not_change_the_code() {
        let order = blocks(&[0, 1, 2, 3, 4, 5, 6]);
        let mut recorded = new_buffer(BLOCKS);
        recorded.start_recording(BLOCKS);
        emit(&mut recorded, &order, true);
        assert!(recorded.take_recording().is_some());

        let mut plain = new_buffer(BLOCKS);
        emit(&mut plain, &order, true);
        assert!(plain.recorder.is_none());
        assert!(finish(recorded) == finish(plain));
    }

    #[test]
    fn recording_bounds_include_the_index() {
        let recording = record(&blocks(&[0, 1, 2, 3, 4, 5, 6]));
        assert_eq!(recording.starts.len(), BLOCKS);
        assert!(recording.events.len() + 4 * BLOCKS < MAX_RECORDING_BYTES);
        assert!(recording.clone() == recording);
    }

    #[test]
    fn orders_that_do_not_fit_are_refused() {
        let recording = record(&blocks(&[0, 1, 2, 3, 4, 5, 6]));
        for order in [
            &[][..],
            &[0, 1, 2, 3, 4, 5],
            &[1, 0, 2, 3, 4, 5, 6],
            &[0, 1, 2, 3, 4, 5, 5],
            &[0, 1, 2, 3, 4, 5, 7],
        ] {
            assert!(replay(&recording, &blocks(order)).is_none(), "{order:?}");
        }
    }

    /// Whether one block with this in it can be recorded.
    fn records(emit: impl FnOnce(&mut Buffer, &mut ControlPlane)) -> bool {
        let ctrl_plane = &mut ControlPlane::default();
        let mut buffer = new_buffer(1);
        buffer.start_recording(1);
        buffer.record_block(0);
        buffer.bind_label(block(0), ctrl_plane);
        emit(&mut buffer, ctrl_plane);
        buffer.take_recording().is_some()
    }

    #[test]
    fn what_cannot_be_replayed_ends_the_recording() {
        assert!(records(|buffer, _| buffer.put1(0xc3)));
        assert!(!records(|buffer, ctrl_plane| {
            buffer.emit_island(0, ctrl_plane)
        }));
        assert!(!records(|buffer, _| buffer.add_patchable_call_site(5)));
        assert!(!records(|buffer, _| buffer.align_to(16)));
        assert!(!records(|buffer, _| buffer.pause_recording()));
        assert!(!records(|buffer, ctrl_plane| {
            buffer.optimize_branches(ctrl_plane)
        }));
        // A counter that is not left out.
        assert!(!records(|buffer, _| {
            Inst::emit_block_counter(buffer, 0);
        }));
        // An open source location.
        assert!(!records(|buffer, _| {
            buffer.start_srcloc(RelSourceLoc::new(1));
        }));
        // An offset from before a label, where the code may have been edited.
        assert!(!records(|buffer, ctrl_plane| {
            let label = buffer.get_label();
            buffer.put4(0);
            buffer.bind_label(label, ctrl_plane);
            buffer.use_label_at_offset(0, label, LabelUse::JmpRel32);
        }));
        // A label the recorder does not know.
        assert!(!records(|buffer, _| {
            buffer.pause_recording();
            let label = buffer.get_label();
            buffer.resume_recording();
            buffer.use_label_at_offset(buffer.cur_offset(), label, LabelUse::JmpRel32);
        }));
    }

    #[test]
    fn labels_do_not_cross_blocks() {
        let ctrl_plane = &mut ControlPlane::default();
        let mut buffer = new_buffer(2);
        buffer.start_recording(2);
        buffer.record_block(0);
        buffer.bind_label(block(0), ctrl_plane);
        let label = buffer.get_label();
        buffer.record_block(1);
        buffer.bind_label(block(1), ctrl_plane);
        assert!(buffer.recorder.is_some());
        buffer.bind_label(label, ctrl_plane);
        assert!(buffer.take_recording().is_none());
    }

    #[test]
    fn large_functions_are_not_recorded() {
        let half = vec![0x90; MAX_RECORDING_BYTES / 2];
        assert!(records(|buffer, _| buffer.put_data(&half)));
        assert!(!records(|buffer, _| {
            buffer.put_data(&half);
            buffer.put_data(&half);
        }));

        let blocks = MAX_RECORDING_BYTES / 4 + 1;
        let mut buffer = new_buffer(blocks);
        buffer.start_recording(blocks);
        assert!(buffer.recorder.is_none());
    }
}
