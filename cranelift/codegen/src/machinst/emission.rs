//! Retain the inputs to the last step of machine-code emission for counted
//! functions. Unlike VCode and the register allocator's output, these records
//! only contain the information that the assembler will use again.
//!
//! The record is private to the compilation that made it. In particular,
//! matching block counts never authorize reusing another function's code.

use super::buffer::{BlockRecording, MachBufferFinalized, MachBufferFrameLayout};
use super::{BlockIndex, CompiledCodeStencil, VCodeConstants};
use crate::BlockProfile;
use crate::ranges::Ranges;
use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec::Vec;
use serde_derive::{Deserialize, Serialize};

/// An in-memory record of a counted function's emission. Does not contain a
/// reference to any compiler, module, execution counters or guest memory.
#[derive(Clone, Debug, PartialEq)]
pub struct BlockEmission(Arc<Packed>);

/// Only the originating compiler creates or consumes these bytes. Keeping
/// the event stream and CFG together also avoids retaining a dozen small
/// backing allocations per function while waiting for the layout pass.
#[derive(Debug, PartialEq)]
struct Packed {
    bytes: Box<[u8]>,
    unpacked: usize,
}

#[derive(Serialize, Deserialize)]
struct Emission {
    recording: BlockRecording,
    entry: BlockIndex,
    order: Box<[BlockIndex]>,
    succ_ranges: Ranges,
    successors: Box<[BlockIndex]>,
    alignment: u8,
    constants: Box<[u8]>,
    ends: Box<[u32]>,
    frame: MachBufferFrameLayout,
}

impl MachBufferFinalized {
    /// An optional replay record. Never present in a serialized artifact.
    pub fn take_block_emission(&mut self) -> Option<BlockEmission> {
        self.emission.take()
    }
}

impl BlockEmission {
    pub(crate) fn capture(
        recording: BlockRecording,
        entry: BlockIndex,
        order: Vec<BlockIndex>,
        succ_ranges: Ranges,
        successors: Vec<BlockIndex>,
        alignment: u8,
        constants: &VCodeConstants,
        buffer: &MachBufferFinalized,
    ) -> Option<Self> {
        // Do not keep the interning maps (including compiler-local pointers).
        // The only properties used at emission are constant index and bytes;
        // alignment is determined solely by length.
        let mut bytes = Vec::new();
        let mut ends = Vec::new();
        for (_, constant) in constants.iter() {
            if bytes.len().checked_add(constant.as_slice().len())? > 1024 * 1024 {
                return None;
            }
            bytes.extend_from_slice(constant.as_slice());
            ends.push(bytes.len() as u32);
        }
        let raw = postcard::to_allocvec(&Emission {
            recording,
            entry,
            order: order.into_boxed_slice(),
            succ_ranges,
            successors: successors.into_boxed_slice(),
            alignment,
            constants: bytes.into_boxed_slice(),
            ends: ends.into_boxed_slice(),
            frame: buffer.frame_layout.as_ref()?.clone(),
        })
        .ok()?;
        // A tiny recording rarely benefits from a compression dictionary.
        let packed = (raw.len() >= 1024)
            .then(|| lz4_flex::block::compress(&raw))
            .filter(|bytes| bytes.len() < raw.len());
        let (bytes, unpacked) = match packed {
            Some(bytes) => (bytes, raw.len()),
            None => (raw, 0),
        };
        Some(Self(Arc::new(Packed {
            bytes: bytes.into_boxed_slice(),
            unpacked,
        })))
    }

    /// Heap bytes retained by this record, excluding allocator overhead.
    /// Clones share all these allocations.
    pub fn retained_bytes(&self) -> usize {
        size_of::<Packed>() + 2 * size_of::<usize>() + self.0.bytes.len()
    }

    /// Emit the same function without counters, applying the optional profile
    /// using the ordinary block order, branch fusion and relocation machinery.
    /// The caller must apply the original function's source location base.
    pub fn emit(&self, profile: Option<&BlockProfile>) -> Option<CompiledCodeStencil> {
        #[cfg(not(feature = "x86"))]
        {
            let _ = profile;
            None
        }
        #[cfg(feature = "x86")]
        {
            let raw;
            let bytes = if self.0.unpacked == 0 {
                &*self.0.bytes
            } else {
                raw = lz4_flex::block::decompress(&self.0.bytes, self.0.unpacked).ok()?;
                &raw[..]
            };
            postcard::from_bytes::<Emission>(bytes)
                .ok()?
                .emit_x64(profile)
        }
    }
}

#[cfg(feature = "x86")]
impl Emission {
    fn emit_x64(&self, profile: Option<&BlockProfile>) -> Option<CompiledCodeStencil> {
        use super::{CompiledCode, MachBuffer, VCodeConstantData, block_layout};
        use crate::BlockCounterPlan;
        use crate::isa::x64::Inst;
        use cranelift_control::ControlPlane;

        let order = profile.and_then(|profile| {
            let succs = |block: BlockIndex| &self.successors[self.succ_ranges.get(block.index())];
            let plan = BlockCounterPlan::new(self.entry, self.order.len(), succs);
            let weights = plan.expand(profile.fingerprint(), profile.counts(), succs)?;
            block_layout::order(&self.order, self.entry, &weights, succs)
        });

        let mut constants = VCodeConstants::with_capacity(self.ends.len());
        let mut start = 0;
        for &end in &self.ends {
            let bytes = &self.constants[start..end as usize];
            constants.insert(VCodeConstantData::Generated(bytes.into()));
            start = end as usize;
        }
        let mut ctrl = ControlPlane::default();
        let mut buffer = MachBuffer::<Inst>::new();
        buffer.set_log2_min_function_alignment(self.alignment);
        buffer.reserve_labels_for_blocks(self.order.len());
        buffer.register_constants(&constants);
        buffer.replay_blocks(
            &self.recording,
            order.as_deref().unwrap_or(&self.order),
            &mut ctrl,
        )?;
        buffer.optimize_branches(&mut ctrl);
        buffer.shorten_branches(&mut [], &mut []);
        buffer.set_frame_layout(self.frame.clone());
        Some(CompiledCodeStencil(CompiledCode {
            buffer: buffer.finish(&constants, &mut ctrl),
            vcode: None,
            value_labels_ranges: Default::default(),
            bb_starts: Vec::new(),
            bb_edges: Vec::new(),
        }))
    }
}
