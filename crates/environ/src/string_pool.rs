//! Simple string interning.

use crate::{error::OutOfMemory, prelude::*};
use alloc::sync::Arc;
use core::{fmt, hash::BuildHasher, num::NonZeroU32};

/// An interned string associated with a particular string in a `StringPool`.
///
/// Allows for $O(1)$ equality tests, $O(1)$ hashing, and $O(1)$
/// arbitrary-but-stable ordering.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Atom {
    index: NonZeroU32,
}

/// A pool of interned strings.
///
/// Insert new strings with [`StringPool::insert`] to get an `Atom` that is
/// unique per string within the context of the associated pool.
///
/// Once you have interned a string into the pool and have its `Atom`, you can
/// get the interned string slice via `&pool[atom]` or `pool.get(atom)`.
///
/// In general, there are no correctness protections against indexing into a
/// different `StringPool` from the one that the `Atom` was not allocated
/// inside. Doing so is memory safe but may panic or otherwise return incorrect
/// results.
#[derive(Default)]
pub struct StringPool {
    /// The table stores only four-byte Atoms; string equality reads owned
    /// storage. No borrowed keys or lifetime-dependent destruction is needed.
    index: hashbrown::HashTable<Atom>,
    hasher: hashbrown::DefaultHashBuilder,
    // Atom IDs only: no borrowed query strings or allocation. Immutable name
    // storage makes relaxed atomic hits safe across threads. Default/clone
    // starts empty; replacing a nonempty image preserves every Atom's name.
    #[cfg(target_has_atomic = "64")]
    lookup_cache: [core::sync::atomic::AtomicU64; 32],

    /// Deserialized names share one immutable allocation in Atom order.
    packed: Option<PackedStrings>,
    /// Names inserted later retain independent immutable storage.
    strings: TryVec<Box<str>>,
}

enum PackedStrings {
    Owned {
        text: Box<str>,
        ends: TryVec<usize>,
    },
    Mapped {
        data: core::ptr::NonNull<u8>,
        bytes: usize,
        count: usize,
        indexed: bool,
        // Keeps this immutable artifact section alive independently of its Module.
        _owner: Arc<dyn core::any::Any + Send + Sync>,
    },
}
// SAFETY: mapped storage is immutable and retained by a thread-safe owner.
unsafe impl Send for PackedStrings {}
unsafe impl Sync for PackedStrings {}

impl PackedStrings {
    fn len(&self) -> usize {
        match self {
            Self::Owned { ends, .. } => ends.len(),
            Self::Mapped { count, .. } => *count,
        }
    }
    fn get(&self, index: usize) -> &str {
        match self {
            Self::Owned { text, ends } => {
                let start = index.checked_sub(1).map_or(0, |previous| ends[previous]);
                &text[start..ends[index]]
            }
            Self::Mapped {
                data,
                bytes,
                count,
                indexed,
                ..
            } => {
                assert!(index < *count);
                // SAFETY: construction validates the immutable section and retains its owner.
                let data = unsafe { core::slice::from_raw_parts(data.as_ptr(), *bytes) };
                let end = |i: usize| {
                    let base = if *indexed { 8 } else { 4 };
                    u32::from_le_bytes(data[base + i * 4..base + 4 + i * 4].try_into().unwrap())
                        as usize
                };
                let start = index.checked_sub(1).map_or(0, end);
                let header = if *indexed {
                    8 + count * 8
                } else {
                    4 + count * 4
                };
                let text = &data[header..];
                // SAFETY: construction checks UTF-8 and every string boundary.
                unsafe { core::str::from_utf8_unchecked(&text[start..end(index)]) }
            }
        }
    }
    fn indexed(&self) -> bool {
        matches!(self, Self::Mapped { indexed: true, .. })
    }

    // Sorted Atom IDs are generated once with the native artifact. Binary
    // lookup reads the immutable image instead of rebuilding a hash table for
    // every load. Appended names continue through the ordinary mutable index.
    fn lookup(&self, text: &str) -> Option<Atom> {
        let Self::Mapped {
            data,
            bytes,
            count,
            indexed: true,
            ..
        } = self
        else {
            return None;
        };
        // SAFETY: use_artifact validates every ID and retains the image owner.
        let data = unsafe { core::slice::from_raw_parts(data.as_ptr(), *bytes) };
        let order = 8 + count * 4;
        let mut low = 0;
        let mut high = *count;
        while low < high {
            let mid = low + (high - low) / 2;
            let offset = order + mid * 4;
            let id = u32::from_le_bytes(data[offset..offset + 4].try_into().unwrap()) as usize;
            match self.get(id).cmp(text) {
                core::cmp::Ordering::Less => low = mid + 1,
                core::cmp::Ordering::Greater => high = mid,
                core::cmp::Ordering::Equal => return Some(Atom::new(id)),
            }
        }
        None
    }

    fn try_clone(&self) -> Result<Self, OutOfMemory> {
        Ok(match self {
            Self::Owned { text, ends } => Self::Owned {
                text: text.try_clone()?,
                ends: ends.try_clone()?,
            },
            Self::Mapped {
                data,
                bytes,
                count,
                indexed,
                _owner,
            } => Self::Mapped {
                data: *data,
                bytes: *bytes,
                count: *count,
                indexed: *indexed,
                _owner: _owner.clone(),
            },
        })
    }
}

impl fmt::Debug for StringPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        struct Strings<'a>(&'a StringPool);
        impl fmt::Debug for Strings<'_> {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.debug_map()
                    .entries(
                        self.0
                            .all_strings()
                            .enumerate()
                            .map(|(i, s)| (Atom::new(i), s)),
                    )
                    .finish()
            }
        }

        f.debug_struct("StringPool")
            .field("strings", &Strings(self))
            .finish()
    }
}

impl TryClone for StringPool {
    fn try_clone(&self) -> Result<Self, OutOfMemory> {
        let mut new_pool = StringPool::new();
        if let Some(packed) = &self.packed {
            new_pool.packed = Some(packed.try_clone()?);
        }
        new_pool.strings = self.strings.try_clone()?;
        // Atoms address the clone's storage, so rebuilding needs no payload
        // copies beyond the independent storage above.
        let begin = if new_pool.packed.as_ref().is_some_and(PackedStrings::indexed) {
            new_pool.packed_len()
        } else {
            0
        };
        new_pool.reserve_index(self.len() - begin)?;
        for i in begin..new_pool.len() {
            let atom = Atom::new(i);
            let hash = new_pool.hasher.hash_one(&new_pool[atom]);
            new_pool
                .index
                .insert_unique(hash, atom, |_| unreachable!("reserved capacity"));
        }
        Ok(new_pool)
    }
}

impl TryClone for Atom {
    fn try_clone(&self) -> Result<Self, OutOfMemory> {
        Ok(*self)
    }
}

impl core::ops::Index<Atom> for StringPool {
    type Output = str;

    #[inline]
    #[track_caller]
    fn index(&self, atom: Atom) -> &Self::Output {
        self.get(atom).unwrap()
    }
}

// For convenience, to avoid `*atom` noise at call sites.
impl core::ops::Index<&'_ Atom> for StringPool {
    type Output = str;

    #[inline]
    #[track_caller]
    fn index(&self, atom: &Atom) -> &Self::Output {
        self.get(*atom).unwrap()
    }
}

impl serde::ser::Serialize for StringPool {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        use serde::ser::SerializeSeq;
        let mut seq = serializer.serialize_seq(Some(self.len()))?;
        for s in self.all_strings() {
            seq.serialize_element(s)?;
        }
        seq.end()
    }
}

impl<'de> serde::de::Deserialize<'de> for StringPool {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct Visitor;
        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = StringPool;

            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a `StringPool` sequence of strings")
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: serde::de::SeqAccess<'de>,
            {
                use serde::de::Error as _;

                let mut pool = StringPool::new();

                // Decode directly into contiguous storage. `visit_str` also
                // handles non-borrowing formats, so no input lifetime escapes.
                struct Append<'a>(&'a mut TryString);
                impl<'de> serde::de::Visitor<'de> for Append<'_> {
                    type Value = ();
                    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                        f.write_str("an interned string")
                    }
                    fn visit_str<E: serde::de::Error>(self, s: &str) -> Result<(), E> {
                        self.0.push_str(s).map_err(E::custom)
                    }
                }
                impl<'de> serde::de::DeserializeSeed<'de> for Append<'_> {
                    type Value = ();
                    fn deserialize<D: serde::Deserializer<'de>>(
                        self,
                        d: D,
                    ) -> Result<(), D::Error> {
                        d.deserialize_str(self)
                    }
                }
                let mut text = TryString::new();
                let mut ends = TryVec::new();
                if let Some(len) = seq.size_hint() {
                    ends.reserve(len).map_err(A::Error::custom)?;
                }
                while let Some(()) = seq.next_element_seed(Append(&mut text))? {
                    ends.push(text.len()).map_err(A::Error::custom)?;
                }
                pool.packed = Some(PackedStrings::Owned {
                    text: text.into_boxed_str().map_err(A::Error::custom)?,
                    ends,
                });
                pool.reserve_index(pool.len()).map_err(A::Error::custom)?;
                for i in 0..pool.len() {
                    let atom = Atom::new(i);
                    let hash = pool.hasher.hash_one(&pool[atom]);
                    if pool.find(hash, &pool[atom]).is_some() {
                        // Arbitrary sequences retain first-occurrence interning.
                        // The fallback's capacity follows unique names, not the
                        // input count, and discards duplicate packed bytes.
                        let mut unique = StringPool::new();
                        for s in pool.all_strings() {
                            unique.insert(s).map_err(A::Error::custom)?;
                        }
                        return Ok(unique);
                    }
                    pool.index
                        .insert_unique(hash, atom, |_| unreachable!("reserved capacity"));
                }

                Ok(pool)
            }
        }
        deserializer.deserialize_seq(Visitor)
    }
}

impl StringPool {
    /// Create a new, empty pool.
    pub fn new() -> Self {
        Self::default()
    }

    /// Encode immutable core-module names in Atom order for direct artifact loading.
    /// None preserves the ordinary postcard path for pools exceeding 4 GiB.
    pub fn artifact_bytes(&self) -> Option<Vec<u8>> {
        let count = u32::try_from(self.len()).ok()?;
        let bytes = self
            .all_strings()
            .try_fold(0u32, |n, s| n.checked_add(u32::try_from(s.len()).ok()?))?;
        let header = 8usize.checked_add(self.len().checked_mul(8)?)?;
        let mut data = Vec::with_capacity(header.checked_add(bytes as usize)?);
        data.extend_from_slice(&u32::MAX.to_le_bytes());
        data.extend_from_slice(&count.to_le_bytes());
        let mut end = 0u32;
        for s in self.all_strings() {
            end += s.len() as u32;
            data.extend_from_slice(&end.to_le_bytes());
        }
        let mut order: Vec<_> = (0..count).collect();
        order.sort_unstable_by(|&a, &b| {
            self[Atom::new(a as usize)].cmp(&self[Atom::new(b as usize)])
        });
        for id in order {
            data.extend_from_slice(&id.to_le_bytes());
        }
        for s in self.all_strings() {
            data.extend_from_slice(s.as_bytes());
        }
        Some(data)
    }

    /// Install packed artifact names, checking all offsets and UTF-8 boundaries.
    /// An existing nonempty pool must contain exactly these names in Atom order;
    /// old-format hash index is reused. New artifacts carry a validated sorted
    /// index and need no name-index allocation. Old artifacts remain supported.
    ///
    /// # Safety
    /// `owner` must keep `data` immutable and accessible until its last clone drops.
    pub unsafe fn use_artifact(
        &mut self,
        data: &[u8],
        owner: Arc<dyn core::any::Any + Send + Sync>,
    ) -> Result<()> {
        ensure!(data.len() >= 4, "truncated module names");
        let first = u32::from_le_bytes(data[..4].try_into().unwrap());
        let indexed = first == u32::MAX;
        let count = if indexed {
            u32::from_le_bytes(
                data.get(4..8)
                    .ok_or_else(|| format_err!("truncated module name index"))?
                    .try_into()
                    .unwrap(),
            )
        } else {
            first
        } as usize;
        ensure!(count < u32::MAX as usize, "too many module names");
        let offset_base = if indexed { 8 } else { 4 };
        let header = count
            .checked_mul(if indexed { 8 } else { 4 })
            .and_then(|n| n.checked_add(offset_base))
            .ok_or_else(|| format_err!("module names overflow"))?;
        let text = core::str::from_utf8(
            data.get(header..)
                .ok_or_else(|| format_err!("truncated module names"))?,
        )?;
        let mut previous = 0;
        for end in data[offset_base..offset_base + count * 4].chunks_exact(4) {
            let end = u32::from_le_bytes(end.try_into().unwrap()) as usize;
            ensure!(
                end >= previous && end <= text.len() && text.is_char_boundary(end),
                "invalid module name boundary"
            );
            previous = end;
        }
        ensure!(previous == text.len(), "trailing module names");
        let packed = PackedStrings::Mapped {
            data: core::ptr::NonNull::new(data.as_ptr().cast_mut()).unwrap(),
            bytes: data.len(),
            count,
            indexed,
            _owner: owner,
        };
        if indexed {
            let order = offset_base + count * 4;
            let mut previous = None;
            for id in data[order..header].chunks_exact(4) {
                let id = u32::from_le_bytes(id.try_into().unwrap()) as usize;
                ensure!(id < count, "invalid module name ID");
                let name = packed.get(id);
                if let Some(previous) = previous {
                    ensure!(previous < name, "unordered or duplicate module names");
                }
                previous = Some(name);
            }
        }
        if self.len() != 0 {
            ensure!(self.len() == count, "module name count mismatch");
            for (i, name) in self.all_strings().enumerate() {
                ensure!(name == packed.get(i), "module name mismatch");
            }
            self.packed = Some(packed);
            self.strings = TryVec::new();
            if indexed {
                self.index = hashbrown::HashTable::new();
            }
            return Ok(());
        }
        let mut pool = Self::new();
        pool.packed = Some(packed);
        if indexed {
            *self = pool;
            return Ok(());
        }
        pool.reserve_index(count)?;
        for i in 0..count {
            let atom = Atom::new(i);
            let hash = pool.hasher.hash_one(&pool[atom]);
            ensure!(
                pool.find(hash, &pool[atom]).is_none(),
                "duplicate artifact name"
            );
            pool.index
                .insert_unique(hash, atom, |_| unreachable!("reserved capacity"));
        }
        *self = pool;
        Ok(())
    }

    /// Insert a new string into this pool.
    pub fn insert(&mut self, s: &str) -> Result<Atom, OutOfMemory> {
        let hash = self.hasher.hash_one(s);
        if let Some(atom) = self.find(hash, s) {
            return Ok(atom);
        }
        self.reserve_index(1)?;
        self.strings.reserve(1)?;

        let mut owned = TryString::new();
        owned.reserve_exact(s.len())?;
        owned.push_str(s).expect("reserved capacity");
        let owned = owned
            .into_boxed_str()
            .expect("reserved exact capacity, so shouldn't need to realloc");

        self.insert_new_boxed_str(owned, hash)
    }

    fn insert_new_boxed_str(&mut self, owned: Box<str>, hash: u64) -> Result<Atom, OutOfMemory> {
        debug_assert!(self.get_atom(&owned).is_none());
        let atom = Atom::new(self.len());
        self.strings.push(owned)?;
        self.index
            .insert_unique(hash, atom, |_| unreachable!("reserved capacity"));
        Ok(atom)
    }

    fn reserve_index(&mut self, additional: usize) -> Result<(), OutOfMemory> {
        let hasher = &self.hasher;
        let packed = &self.packed;
        let packed_len = self.packed_len();
        let strings = &self.strings;
        self.index
            .try_reserve(additional, |atom| {
                let i = atom.index();
                let text = if i < packed_len {
                    packed.as_ref().unwrap().get(i)
                } else {
                    &strings[i - packed_len]
                };
                hasher.hash_one(text)
            })
            .map_err(|_| {
                OutOfMemory::new(
                    self.len()
                        .saturating_add(additional)
                        .saturating_mul(core::mem::size_of::<Atom>()),
                )
            })
    }

    /// Get the `Atom` for the given string, if it has already been inserted
    /// into this pool.
    pub fn get_atom(&self, s: &str) -> Option<Atom> {
        if let Some(packed) = &self.packed {
            if packed.indexed() {
                #[cfg(target_has_atomic = "64")]
                {
                    use core::sync::atomic::Ordering::Relaxed;
                    let hash = self.hasher.hash_one(s);
                    let cache = &self.lookup_cache[(hash as usize) & 31];
                    let cached = cache.load(Relaxed);
                    let id = cached as u32;
                    if id != 0 && cached >> 32 == hash >> 32 {
                        let atom = Atom::new((id - 1) as usize);
                        if &self[atom] == s {
                            return Some(atom);
                        }
                    }
                    let found = self.find(hash, s);
                    if let Some(atom) = found {
                        cache.store(
                            (hash & 0xffffffff00000000) | ((atom.index() + 1) as u64),
                            Relaxed,
                        );
                    }
                    return found;
                }
                #[cfg(not(target_has_atomic = "64"))]
                if self.index.is_empty() {
                    return packed.lookup(s);
                }
            }
        }
        self.find(self.hasher.hash_one(s), s)
    }

    fn find(&self, hash: u64, s: &str) -> Option<Atom> {
        if let Some(packed) = &self.packed {
            if packed.indexed() {
                if let Some(atom) = packed.lookup(s) {
                    return Some(atom);
                }
            }
        }
        self.index.find(hash, |atom| &self[*atom] == s).copied()
    }

    /// Does this pool contain the given `atom`?
    #[inline]
    pub fn contains(&self, atom: Atom) -> bool {
        atom.index() < self.len()
    }

    /// Get the string associated with the given `atom`, if the pool contains
    /// the atom.
    #[inline]
    pub fn get(&self, atom: Atom) -> Option<&str> {
        let index = atom.index();
        let packed_len = self.packed_len();
        if index < packed_len {
            Some(self.packed.as_ref().unwrap().get(index))
        } else {
            self.strings.get(index - packed_len).map(|s| &**s)
        }
    }

    /// Get the number of strings in this pool.
    pub fn len(&self) -> usize {
        self.packed_len() + self.strings.len()
    }

    fn packed_len(&self) -> usize {
        self.packed.as_ref().map_or(0, |packed| packed.len())
    }

    fn all_strings(&self) -> impl Iterator<Item = &str> {
        (0..self.packed_len())
            .map(|index| self.packed.as_ref().unwrap().get(index))
            .chain(self.strings.iter().map(|s| &**s))
    }
}

impl Default for Atom {
    #[inline]
    fn default() -> Self {
        Self {
            index: NonZeroU32::MAX,
        }
    }
}

impl fmt::Debug for Atom {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Atom")
            .field("index", &self.index())
            .finish()
    }
}

// Allow using `Atom` in `SecondaryMap`s.
impl crate::EntityRef for Atom {
    fn new(index: usize) -> Self {
        Atom::new(index)
    }

    fn index(self) -> usize {
        Atom::index(&self)
    }
}

impl serde::ser::Serialize for Atom {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        serde::ser::Serialize::serialize(&self.index, serializer)
    }
}

impl<'de> serde::de::Deserialize<'de> for Atom {
    fn deserialize<D>(deserializer: D) -> core::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let index = serde::de::Deserialize::deserialize(deserializer)?;
        Ok(Self { index })
    }
}

impl Atom {
    fn new(index: usize) -> Self {
        assert!(index < usize::try_from(u32::MAX).unwrap());
        let index = u32::try_from(index).unwrap();
        let index = NonZeroU32::new(index + 1).unwrap();
        Self { index }
    }

    /// Get this atom's index in its pool.
    pub fn index(&self) -> usize {
        let index = self.index.get() - 1;
        usize::try_from(index).unwrap()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basic() -> Result<()> {
        let mut pool = StringPool::new();

        let a = pool.insert("a")?;
        assert_eq!(&pool[a], "a");
        assert_eq!(pool.get_atom("a"), Some(a));

        let a2 = pool.insert("a")?;
        assert_eq!(a, a2);
        assert_eq!(&pool[a2], "a");

        let b = pool.insert("b")?;
        assert_eq!(&pool[b], "b");
        assert_ne!(a, b);
        assert_eq!(pool.get_atom("b"), Some(b));

        assert!(pool.get_atom("zzz").is_none());

        let mut pool2 = StringPool::new();
        let c = pool2.insert("c")?;
        assert_eq!(&pool2[c], "c");
        assert_eq!(a, c);
        assert_eq!(&pool2[a], "c");
        assert!(!pool2.contains(b));
        assert!(pool2.get(b).is_none());

        Ok(())
    }

    #[test]
    fn stress() -> Result<()> {
        let mut pool = StringPool::new();

        let n = if cfg!(miri) { 100 } else { 10_000 };

        for _ in 0..2 {
            let atoms: TryVec<_> = (0..n).map(|i| pool.insert(&i.to_string())).try_collect()?;

            for atom in atoms {
                assert!(pool.contains(atom));
                assert_eq!(&pool[atom], atom.index().to_string());
            }
        }

        Ok(())
    }

    #[test]
    fn roundtrip_serialize_deserialize() -> Result<()> {
        let mut pool = StringPool::new();
        let a = pool.insert("a")?;
        let b = pool.insert("b")?;
        let c = pool.insert("c")?;

        let bytes = postcard::to_allocvec(&(pool, a, b, c))?;
        let (pool, a2, b2, c2) = postcard::from_bytes::<(StringPool, Atom, Atom, Atom)>(&bytes)?;

        assert_eq!(&pool[a], "a");
        assert_eq!(&pool[b], "b");
        assert_eq!(&pool[c], "c");

        assert_eq!(&pool[a2], "a");
        assert_eq!(&pool[b2], "b");
        assert_eq!(&pool[c2], "c");

        Ok(())
    }
}
