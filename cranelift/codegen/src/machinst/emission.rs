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
pub struct BlockEmission {
    group: Arc<Packed>,
    start: u32,
    end: u32,
}

/// Decoded bytes of one small group, shared only while re-emitting a module.
#[derive(Default)]
pub struct BlockEmissionCache(Option<(Arc<Packed>, Arc<Packed>)>);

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
    target: super::EmissionTarget,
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
        target: super::EmissionTarget,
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
            target,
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
        // Small records will be packed together at the module level. Large
        // records compress here on the translation worker before publication.
        let end = u32::try_from(raw.len()).ok()?;
        let group = Self::pack(raw, end as usize > Self::GROUP_BYTES);
        Some(Self {
            group,
            start: 0,
            end,
        })
    }

    /// The maximum decoded size of a group of small functions.
    pub const GROUP_BYTES: usize = 64 << 10;

    fn pack(raw: Vec<u8>, compress: bool) -> Arc<Packed> {
        let packed = (compress && raw.len() >= 1024)
            .then(|| lz4_flex::block::compress(&raw))
            .filter(|bytes| bytes.len() < raw.len());
        let (bytes, unpacked) = match packed {
            Some(bytes) => (bytes, raw.len()),
            None => (raw, 0),
        };
        Arc::new(Packed {
            bytes: bytes.into_boxed_slice(),
            unpacked,
        })
    }

    /// Raw size of a single function's recording.
    pub fn len_bytes(&self) -> usize {
        (self.end - self.start) as usize
    }

    /// Compress small, freshly recorded functions in one dictionary. Their
    /// slices never overlap. No data in the compressed stream selects a
    /// function or determines the boundaries of another function.
    pub fn pack_group(parts: &[&Self]) -> Option<Vec<Self>> {
        let len = parts
            .iter()
            .try_fold(0usize, |n, part| n.checked_add(part.len_bytes()))?;
        if len == 0 || len > Self::GROUP_BYTES {
            return None;
        }
        let mut raw = Vec::with_capacity(len);
        for part in parts {
            if part.group.unpacked != 0 {
                return None;
            }
            raw.extend_from_slice(
                part.group
                    .bytes
                    .get(part.start as usize..part.end as usize)?,
            );
        }
        let group = Self::pack(raw, true);
        let mut end = 0;
        Some(
            parts
                .iter()
                .map(|part| {
                    let start = end;
                    end += part.len_bytes() as u32;
                    Self {
                        group: group.clone(),
                        start,
                        end,
                    }
                })
                .collect(),
        )
    }

    /// Heap bytes retained by the full group, excluding allocator overhead.
    pub fn retained_bytes(&self) -> usize {
        size_of::<Packed>() + 2 * size_of::<usize>() + self.group.bytes.len()
    }

    /// Return the decoded range of this function. Large singletons have no
    /// peers and are always unpacked by the emitting worker instead.
    pub fn cached(&self, cache: &mut BlockEmissionCache) -> Option<Self> {
        if self.group.unpacked == 0 || self.group.unpacked > Self::GROUP_BYTES {
            return Some(self.clone());
        }
        if !cache
            .0
            .as_ref()
            .is_some_and(|(id, _)| Arc::ptr_eq(id, &self.group))
        {
            let buffer =
                lz4_flex::block::decompress(&self.group.bytes, self.group.unpacked).ok()?;
            cache.0 = Some((
                self.group.clone(),
                Arc::new(Packed {
                    bytes: buffer.into_boxed_slice(),
                    unpacked: 0,
                }),
            ));
        }
        Some(Self {
            group: cache.0.as_ref()?.1.clone(),
            start: self.start,
            end: self.end,
        })
    }

    /// Emit the same function without counters, applying the optional profile
    /// using the ordinary block order, branch fusion and relocation machinery.
    /// The caller must apply the original function's source location base.
    pub fn emit(&self, profile: Option<&BlockProfile>) -> Option<CompiledCodeStencil> {
        #[cfg(not(any(feature = "x86", feature = "arm64")))]
        {
            let _ = profile;
            None
        }
        #[cfg(any(feature = "x86", feature = "arm64"))]
        {
            let raw;
            let bytes = if self.group.unpacked == 0 {
                &*self.group.bytes
            } else {
                raw = lz4_flex::block::decompress(&self.group.bytes, self.group.unpacked).ok()?;
                &raw[..]
            };
            let emission = postcard::from_bytes::<Emission>(
                bytes.get(self.start as usize..self.end as usize)?,
            )
            .ok()?;
            match emission.target {
                #[cfg(feature = "x86")]
                super::EmissionTarget::X64 => emission.emit_for::<crate::isa::x64::Inst>(profile),
                #[cfg(feature = "arm64")]
                super::EmissionTarget::Aarch64 => {
                    emission.emit_for::<crate::isa::aarch64::inst::Inst>(profile)
                }
                #[allow(unreachable_patterns)]
                _ => None,
            }
        }
    }
}

#[cfg(any(feature = "x86", feature = "arm64"))]
impl Emission {
    fn emit_for<Inst: super::VCodeInst>(
        &self,
        profile: Option<&BlockProfile>,
    ) -> Option<CompiledCodeStencil> {
        use super::MachInstLabelUse;
        use super::{CompiledCode, MachBuffer, VCodeConstantData, block_layout};
        use crate::BlockCounterPlan;
        use cranelift_control::ControlPlane;

        let layout = profile.and_then(|profile| {
            let succs = |block: BlockIndex| &self.successors[self.succ_ranges.get(block.index())];
            let plan = BlockCounterPlan::new(self.entry, self.order.len(), succs);
            let weights = plan.expand(profile.fingerprint(), profile.counts(), succs)?;
            let order = block_layout::order(&self.order, self.entry, &weights, succs)?;
            Some((order, profile.collects_executed_relocs().then_some(weights)))
        });
        let (order, weights) = layout.unzip();
        let weights = weights.flatten();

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
        let mut executed = Vec::new();
        buffer.replay_blocks_with(
            &self.recording,
            order.as_deref().unwrap_or(&self.order),
            &mut ctrl,
            |block, relocs| {
                if weights
                    .as_ref()
                    .is_some_and(|weights| weights[block.index()] > 0)
                {
                    block_layout::push_executed(&mut executed, relocs);
                }
            },
        )?;
        buffer.optimize_branches(&mut ctrl);
        if Inst::LabelUse::HAS_REL8_BRANCHES {
            buffer.shorten_branches(&mut [], &mut []);
        }
        buffer.set_frame_layout(self.frame.clone());
        let mut buffer = buffer.finish(&constants, &mut ctrl);
        buffer.executed_relocs = executed;
        Some(CompiledCodeStencil(CompiledCode {
            buffer,
            vcode: None,
            value_labels_ranges: Default::default(),
            bb_starts: Vec::new(),
            bb_edges: Vec::new(),
        }))
    }
}
