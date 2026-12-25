//! Offscript: the index of machine-block counters in a compiled artifact.
//!
//! The counters themselves are the last pages of the `.text` section, which the
//! runtime maps writable and not executable. This index is a separate
//! read-only section of little-endian `u32`s: version, offset of the counters
//! in `.text`, number of counters and number of functions, then per function
//! its raw `FuncKey` (2), fingerprint (2, low half first), first counter and
//! number of counters.

use core::ops::Range;

const VERSION: u32 = 1;
const HEADER: usize = 16;
const ROW: usize = 24;

/// One function's entry in the index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockCounterFunction {
    /// `FuncKey::into_raw_parts` of the function.
    pub key: (u32, u32),
    /// Hash of the function's machine-block graph.
    pub fingerprint: u64,
    /// Index of its first counter.
    pub first: u32,
    /// How many counters it has.
    pub counters: u32,
}

/// Encode an index.
#[cfg(feature = "compile")]
pub fn encode_block_counters(
    text_offset: u32,
    counters: u32,
    functions: &[BlockCounterFunction],
) -> alloc::vec::Vec<u8> {
    let count = u32::try_from(functions.len()).unwrap();
    let mut bytes = alloc::vec::Vec::with_capacity(HEADER + functions.len() * ROW);
    let mut put = |value: u32| bytes.extend_from_slice(&value.to_le_bytes());
    for value in [VERSION, text_offset, counters, count] {
        put(value);
    }
    for function in functions {
        put(function.key.0);
        put(function.key.1);
        put((function.fingerprint & 0xffff_ffff) as u32);
        put((function.fingerprint >> 32) as u32);
        put(function.first);
        put(function.counters);
    }
    bytes
}

/// A parsed index.
#[derive(Clone, Copy)]
pub struct BlockCounterIndex<'a> {
    text_offset: u32,
    counters: u32,
    rows: &'a [u8],
}

fn word(bytes: &[u8], index: usize) -> u32 {
    u32::from_le_bytes(bytes[index * 4..index * 4 + 4].try_into().unwrap())
}

impl<'a> BlockCounterIndex<'a> {
    /// Parse and check an index; `None` if it is malformed.
    pub fn parse(section: &'a [u8]) -> Option<Self> {
        if section.len() < HEADER {
            return None;
        }
        let (header, rows) = section.split_at(HEADER);
        let functions = usize::try_from(word(header, 3)).ok()?;
        if word(header, 0) != VERSION || Some(rows.len()) != functions.checked_mul(ROW) {
            return None;
        }
        let index = BlockCounterIndex {
            text_offset: word(header, 1),
            counters: word(header, 2),
            rows,
        };
        index
            .functions()
            .all(|function| {
                function
                    .first
                    .checked_add(function.counters)
                    .is_some_and(|end| end <= index.counters)
            })
            .then_some(index)
    }

    /// Where the counters are in `.text`, without trailing padding.
    pub fn text_range(&self) -> Option<Range<usize>> {
        let start = usize::try_from(self.text_offset).ok()?;
        let len = usize::try_from(self.counters).ok()?.checked_mul(4)?;
        Some(start..start.checked_add(len)?)
    }

    /// Every function, in the order of its code.
    pub fn functions(&self) -> impl ExactSizeIterator<Item = BlockCounterFunction> + use<'a> {
        self.rows.chunks_exact(ROW).map(|row| BlockCounterFunction {
            key: (word(row, 0), word(row, 1)),
            fingerprint: u64::from(word(row, 2)) | u64::from(word(row, 3)) << 32,
            first: word(row, 4),
            counters: word(row, 5),
        })
    }
}

#[cfg(all(test, feature = "compile"))]
mod tests {
    use super::*;

    #[test]
    fn round_trip_and_bounds() {
        let function = BlockCounterFunction {
            key: (0, 7),
            fingerprint: 0x0123_4567_89ab_cdef,
            first: 2,
            counters: 3,
        };
        let bytes = encode_block_counters(4096, 5, &[function]);
        let index = BlockCounterIndex::parse(&bytes).unwrap();
        assert_eq!(index.text_range(), Some(4096..4116));
        assert!(index.functions().eq([function]));
        assert!(BlockCounterIndex::parse(&bytes[..bytes.len() - 1]).is_none());
        assert!(BlockCounterIndex::parse(&encode_block_counters(4096, 4, &[function])).is_none());
    }
}
