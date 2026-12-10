//! Ordered exports with compact lookup for deserialized, immutable modules.
use crate::{Atom, EntityIndex, prelude::*};
use core::{fmt, ops::Index};

/// Module exports in declaration order. Compilation retains the ordinary hash
/// map; cached native modules need only packed entries and a u32 lookup index.
#[derive(Debug)]
pub struct ModuleExports(Storage);
#[derive(Debug)]
enum Storage {
    Mutable(TryIndexMap<Atom, EntityIndex>),
    Compact {
        entries: TryVec<(Atom, EntityIndex)>,
        sorted: TryVec<u32>,
    },
}
impl Default for ModuleExports {
    fn default() -> Self {
        Self(Storage::Mutable(TryIndexMap::new()))
    }
}
impl ModuleExports {
    /// Number of exports.
    pub fn len(&self) -> usize {
        match &self.0 {
            Storage::Mutable(map) => map.len(),
            Storage::Compact { entries, .. } => entries.len(),
        }
    }
    /// Whether this module has no exports.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Iterate in declaration order.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = (&Atom, &EntityIndex)> {
        (0..self.len()).map(move |i| match &self.0 {
            Storage::Mutable(map) => map.get_index(i).unwrap(),
            Storage::Compact { entries, .. } => (&entries[i].0, &entries[i].1),
        })
    }
    /// Iterate over exported entities in declaration order.
    pub fn values(&self) -> impl ExactSizeIterator<Item = &EntityIndex> {
        self.iter().map(|(_, entity)| entity)
    }
    /// Look up an interned export name.
    pub fn get(&self, atom: &Atom) -> Option<&EntityIndex> {
        match &self.0 {
            Storage::Mutable(map) => map.get(atom),
            Storage::Compact { entries, sorted } => sorted
                .binary_search_by_key(atom, |i| entries[*i as usize].0)
                .ok()
                .map(|i| &entries[sorted[i] as usize].1),
        }
    }
    fn mutable(&mut self) -> Result<&mut TryIndexMap<Atom, EntityIndex>, OutOfMemory> {
        if let Storage::Compact { entries, .. } = &self.0 {
            let mut map = TryIndexMap::with_capacity(entries.len())?;
            for &(name, entity) in entries.iter() {
                map.insert(name, entity)?;
            }
            self.0 = Storage::Mutable(map);
        }
        match &mut self.0 {
            Storage::Mutable(map) => Ok(map),
            _ => unreachable!(),
        }
    }
    /// Reserve space before compilation adds exports.
    pub fn reserve(&mut self, additional: usize) -> Result<(), OutOfMemory> {
        self.mutable()?.reserve(additional)
    }
    /// Insert or replace an export, preserving its original position.
    pub fn insert(
        &mut self,
        atom: Atom,
        entity: EntityIndex,
    ) -> Result<Option<EntityIndex>, OutOfMemory> {
        self.mutable()?.insert(atom, entity)
    }
}
impl Index<&Atom> for ModuleExports {
    type Output = EntityIndex;
    fn index(&self, atom: &Atom) -> &Self::Output {
        self.get(atom).unwrap()
    }
}
impl serde::Serialize for ModuleExports {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut map = serializer.serialize_map(Some(self.len()))?;
        for (name, entity) in self.iter() {
            map.serialize_entry(name, entity)?;
        }
        map.end()
    }
}
impl<'de> serde::Deserialize<'de> for ModuleExports {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Visitor;
        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = ModuleExports;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a module export map")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                use serde::de::Error;
                let mut entries = TryVec::new();
                if let Some(len) = map.size_hint() {
                    entries.reserve(len).map_err(A::Error::custom)?;
                }
                while let Some(entry) = map.next_entry::<Atom, EntityIndex>()? {
                    entries.push(entry).map_err(A::Error::custom)?;
                }
                let mut sorted = TryVec::new();
                sorted.reserve(entries.len()).map_err(A::Error::custom)?;
                for i in 0..entries.len() {
                    sorted
                        .push(u32::try_from(i).map_err(A::Error::custom)?)
                        .map_err(A::Error::custom)?;
                }
                sorted.sort_unstable_by_key(|i| entries[*i as usize].0);
                if sorted
                    .windows(2)
                    .any(|w| entries[w[0] as usize].0 == entries[w[1] as usize].0)
                {
                    // Match IndexMap's last-value/first-position behavior for
                    // duplicate keys, even though valid artifacts have none.
                    let mut result = ModuleExports::default();
                    result.reserve(entries.len()).map_err(A::Error::custom)?;
                    for (name, entity) in entries {
                        result.insert(name, entity).map_err(A::Error::custom)?;
                    }
                    return Ok(result);
                }
                Ok(ModuleExports(Storage::Compact { entries, sorted }))
            }
        }
        deserializer.deserialize_map(Visitor)
    }
}
