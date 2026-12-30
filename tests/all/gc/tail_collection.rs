//! Offscript: tail collections of the generational collector, which leave the
//! dense prefix of the last full collection in place and collect only what
//! was promoted since.
//!
//! The only references that keep the interesting tail objects alive are in
//! prefix objects, and nothing else stores into the cards around them, so a
//! lost remembered card loses the objects (or leaves a stale reference).

use std::process::Command;
use wasmtime::*;

const KIB: u32 = 1 << 10;
const MIB: u32 = 1 << 20;
const CARD: u32 = 512;
const NURSERY: u32 = MIB;
const CAPACITY: u32 = 24 * MIB;
/// The name of the tail collections' row in `Store::gc_heap_diagnostics`.
const TAIL_COUNTER: &str = "tail_collections";
const CHILD: &str = "OFFSCRIPT_GC_TAIL_TEST_CHILD";

/// Run `test` in a process of its own, with the verifier: the collector reads
/// `OFFSCRIPT_GC_VERIFY` once per process.
fn isolated(name: &str, test: fn() -> Result<()>) -> Result<()> {
    if std::env::var_os(CHILD).is_some() {
        return test();
    }
    let (_, module) = module_path!().split_once("::").unwrap();
    let output = Command::new(std::env::current_exe()?)
        .args(["--exact", &format!("{module}::{name}")])
        .args(["--nocapture", "--test-threads=1"])
        .env(CHILD, "1")
        .env("OFFSCRIPT_GC_VERIFY", "1")
        .env_remove("OFFSCRIPT_GC_SWEEP")
        .env_remove("OFFSCRIPT_GC_INCREMENTAL")
        .env_remove("OFFSCRIPT_GC_SURVIVAL_LIMIT")
        .output()?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    // A filter that matches nothing also succeeds.
    assert!(
        output.status.success() && stdout.contains("1 passed"),
        "{name}: {}\n{stdout}\n{}",
        output.status,
        String::from_utf8_lossy(&output.stderr),
    );
    Ok(())
}

macro_rules! tail_tests {
    ($($name:ident => $body:ident,)*) => {$(
        #[test]
        #[cfg_attr(miri, ignore)]
        fn $name() -> Result<()> {
            isolated(stringify!($name), $body)
        }
    )*};
}

tail_tests! {
    prefix_edge_outlives_its_dirty_card => prefix_edge,
    edge_stored_just_before_a_tail => fresh_edge,
    overwritten_edges => overwritten,
    struct_fields_across_cards => struct_straddle,
    card_shared_by_prefix_and_tail => boundary_card,
    array_copy_and_fill => array_copy,
    chains_across_promotions => chains,
    full_after_many_tails => periodic_full,
    large_tail_becomes_a_full => large_tail,
    reuse_dead_prefix_for_large_allocation => replace,
    disable_after_one_tail => disable,
    reclaim_host_data_of_the_prefix => host_data,
    reclaim_fresh_host_data => fresh_host_data,
    host_references_wait_for_a_tail => sentinel_tail,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Counts {
    minor: u64,
    tail: u64,
    full: u64,
}

struct Heap {
    store: Store<()>,
    instance: Instance,
    /// The end of the last full collection's survivors.
    prefix_end: u32,
}

impl Heap {
    fn new() -> Result<Heap> {
        let mut config = Config::new();
        config
            .wasm_gc(true)
            .wasm_function_references(true)
            .collector(Collector::Generational)
            .gc_heap_initial_size(CAPACITY.into());
        let engine = Engine::new(&config)?;
        let module = Module::new(&engine, include_str!("tail_collection.wat"))?;
        let mut store = Store::new(&engine, ());
        store.set_gc_nursery_size(Some(NURSERY));
        store.set_gc_tail_collections(true);
        let instance = Instance::new(&mut store, &module, &[])?;
        let mut heap = Heap {
            store,
            instance,
            prefix_end: 0,
        };
        // No minor collection reorders the layout, so the full one keeps it.
        heap.call("layout", &[])?;
        assert_eq!(heap.counts().minor, 0);
        heap.place_final(0)?;
        assert!(heap.prefix_end >= 8 * MIB, "prefix too small for tails");
        Ok(heap)
    }

    fn call(&mut self, name: &str, args: &[u32]) -> Result<bool> {
        let func = self.instance.get_func(&mut self.store, name).unwrap();
        let args: Vec<_> = args.iter().map(|&arg| Val::I32(arg as i32)).collect();
        let mut results = vec![Val::I32(1); func.ty(&self.store).results().len()];
        func.call(&mut self.store, &args, &mut results)?;
        Ok(results
            .first()
            .is_none_or(|result| result.unwrap_i32() != 0))
    }

    /// Assert that the exported check `name` holds.
    fn check(&mut self, name: &str, args: &[u32]) -> Result<()> {
        let counts = self.counts();
        assert!(self.call(name, args)?, "{name}{args:?} after {counts:?}");
        Ok(())
    }

    fn counts(&self) -> Counts {
        let rows = self.store.gc_heap_diagnostics();
        let row = |name: &str| {
            rows.iter()
                .find(|row| row.0 == name)
                .unwrap_or_else(|| panic!("no `{name}` in {rows:?}"))
                .1
        };
        Counts {
            minor: row("minor_collections"),
            tail: row(TAIL_COUNTER),
            full: row("full_collections"),
        }
    }

    /// The number and total size of the allocated objects of the type that
    /// the export `name` returns. Exact right after a tail or full
    /// collection, since the churn allocates neither nodes nor `$wide`s.
    fn census(&mut self, name: &str) -> Result<(u64, u64)> {
        let func = self.instance.get_func(&mut self.store, name).unwrap();
        let ty = func.ty(&self.store).result(0).unwrap();
        let id = self
            .store
            .gc_heap_type_id(ty.unwrap_ref().heap_type())
            .unwrap();
        let rows = self.store.gc_heap_object_statistics()?;
        Ok(rows
            .iter()
            .find(|row| row.0 == id)
            .map_or((0, 0), |row| (row.1, row.2)))
    }

    fn assert_nodes(&mut self, expected: u64) -> Result<()> {
        let counts = self.counts();
        assert_eq!(
            self.census("node_type")?.0,
            expected,
            "nodes after {counts:?}"
        );
        Ok(())
    }

    fn full(&mut self) -> Result<()> {
        let before = self.counts();
        self.store.gc(None)?;
        let after = self.counts();
        assert_eq!(
            after,
            Counts {
                full: before.full + 1,
                ..before
            },
            "an explicit collection is a full one"
        );
        let (used, nursery, old, capacity, ..) = self.store.gc_heap_quick_stats();
        assert_eq!((used, nursery, capacity), (0, NURSERY, CAPACITY));
        self.prefix_end = old;
        Ok(())
    }

    /// Put `$final`, 48 bytes, at the end of the prefix, which ends `offset`
    /// bytes into a card.
    fn place_final(&mut self, offset: u32) -> Result<()> {
        // The leading KiB keeps it off the cards of the other objects.
        self.call("place_final", &[KIB])?;
        self.full()?;
        let pad = (offset + CARD - self.prefix_end % CARD) % CARD;
        self.call("place_final", &[KIB + pad])?;
        self.full()?;
        assert_eq!(self.prefix_end % CARD, offset);
        Ok(())
    }

    /// A minor collection, which cleans the dirty cards.
    fn minor(&mut self) -> Result<()> {
        let before = self.counts();
        // Dead objects keep measured survival low, or the heap would stop
        // its nursery (and tail collections with it).
        self.call("garbage", &[64])?;
        self.store.gc_minor()?;
        let after = self.counts();
        assert!(after.minor > before.minor, "{before:?} -> {after:?}");
        assert_eq!((after.tail, after.full), (before.tail, before.full));
        Ok(())
    }

    /// The next collection, after little garbage.
    fn minor_or_tail(&mut self) -> Result<()> {
        self.call("garbage", &[64])?;
        self.store.gc_minor()
    }

    /// Churn until the next tail or full collection.
    fn next_major(&mut self) -> Result<Counts> {
        let before = self.counts();
        for _ in 0..8 * CAPACITY / (16 * KIB) {
            self.call("churn", &[16])?;
            let after = self.counts();
            if (after.tail, after.full) != (before.tail, before.full) {
                let capacity = self.store.gc_heap_quick_stats().3;
                assert_eq!(capacity, CAPACITY, "the heap grew");
                return Ok(after);
            }
        }
        panic!("no tail or full collection since {before:?}");
    }

    /// Churn until the next tail collection, with no full one before it.
    fn tail(&mut self) -> Result<()> {
        let before = self.counts();
        let after = self.next_major()?;
        assert_eq!(
            (after.tail, after.full),
            (before.tail + 1, before.full),
            "expected one tail collection"
        );
        Ok(())
    }

    /// Churn until the old space has no room for another full nursery, so
    /// that no minor collection comes before the next tail collection.
    fn fill_old_space(&mut self) -> Result<()> {
        let before = self.counts();
        for _ in 0..8 * CAPACITY / (16 * KIB) {
            self.call("churn", &[16])?;
            let (used, nursery, old, capacity, ..) = self.store.gc_heap_quick_stats();
            let room = capacity - nursery - old;
            if room + 4 * KIB < nursery && used < nursery / 2 {
                let after = self.counts();
                assert_eq!((after.tail, after.full), (before.tail, before.full));
                return Ok(());
            }
        }
        panic!("the old space did not fill since {before:?}");
    }
}

/// The minor collection cleans the card and promotes the referents, after
/// which only the remembered card knows the edge. No later store renews it.
fn prefix_edge() -> Result<()> {
    let mut heap = Heap::new()?;
    // Each on a card of its own: 128 slots are 512 bytes.
    let slots: Vec<u32> = (0..7).map(|i| 64 + 128 * i).collect();
    for &slot in &slots {
        heap.call("set", &[slot, slot, 3])?;
    }
    heap.minor()?;
    for _ in 0..3 {
        heap.tail()?;
        heap.assert_nodes(21)?;
        for &slot in &slots {
            heap.check("is", &[slot, slot, 3])?;
        }
    }
    heap.full()?;
    heap.assert_nodes(21)?;
    for &slot in &slots {
        heap.check("is", &[slot, slot, 3])?;
    }
    Ok(())
}

/// The tail collection itself finds the edges on dirty cards, to nursery
/// objects and to promoted ones, and remembers them for the next.
fn fresh_edge() -> Result<()> {
    let mut heap = Heap::new()?;
    heap.call("set", &[64, 10, 2])?;
    heap.minor()?;
    heap.fill_old_space()?;
    let minors = heap.counts().minor;
    // A nursery object, and a promoted object on a card never remembered.
    heap.call("set", &[320, 20, 2])?;
    heap.call("share", &[576, 64, 1])?;
    heap.call("set", &[64, 0, 0])?;
    heap.tail()?;
    assert_eq!(
        heap.counts().minor,
        minors,
        "a minor cleaned the cards first"
    );
    for _ in 0..2 {
        heap.assert_nodes(3)?;
        heap.check("is", &[64, 0, 0])?;
        heap.check("is", &[320, 20, 2])?;
        heap.check("is", &[576, 11, 1])?;
        heap.tail()?;
    }
    Ok(())
}

/// A tail collection reads the slots, not what they held when remembered.
fn overwritten() -> Result<()> {
    let mut heap = Heap::new()?;
    // Overwritten before any collection sees it.
    heap.call("set", &[64, 10, 3])?;
    heap.call("set", &[64, 20, 2])?;
    // The rest are remembered first.
    for slot in [192, 320, 321, 448] {
        heap.call("set", &[slot, slot, 3])?;
    }
    heap.minor()?;
    // By a new object; by null, beside a live edge; and moved elsewhere.
    heap.call("set", &[192, 30, 2])?;
    heap.call("set", &[320, 0, 0])?;
    heap.call("copy_within", &[704, 448, 1])?;
    heap.call("set", &[448, 0, 0])?;
    heap.minor()?;
    for _ in 0..2 {
        heap.tail()?;
        heap.assert_nodes(2 + 2 + 3 + 3)?;
        heap.check("is", &[64, 20, 2])?;
        heap.check("is", &[192, 30, 2])?;
        heap.check("is", &[320, 0, 0])?;
        heap.check("is", &[321, 321, 3])?;
        heap.check("is", &[448, 0, 0])?;
        heap.check("is", &[704, 448, 3])?;
    }
    // Clear every edge: nothing is left to keep the nodes.
    for slot in [64, 192, 321, 704] {
        heap.call("set", &[slot, 0, 0])?;
    }
    heap.tail()?;
    heap.assert_nodes(0)
}

/// 64 structs, 1032 bytes apart: one at every alignment within a card, and no
/// two on the same card. One edge each, in the first field or the last.
fn struct_straddle() -> Result<()> {
    let mut heap = Heap::new()?;
    // The spacing (992 bytes of padding before each) relies on this size.
    assert_eq!(heap.census("wide_type")?, (64, 64 * 40));
    let fields = [
        ("set_wide_first", "is_wide_first"),
        ("set_wide_last", "is_wide_last"),
    ];
    for (set, is) in fields {
        for k in 0..64 {
            heap.call(set, &[k, 10 * k, 2])?;
        }
        heap.minor()?;
        for _ in 0..2 {
            heap.tail()?;
            heap.assert_nodes(128)?;
            for k in 0..64 {
                heap.check(is, &[k, 10 * k, 2])?;
            }
        }
        for k in 0..64 {
            heap.call(set, &[k, 0, 0])?;
        }
    }
    Ok(())
}

/// The card that holds the end of the prefix and the start of the tail.
fn boundary_card() -> Result<()> {
    let mut heap = Heap::new()?;
    // `$final` starts on the previous card, fills the shared part of the
    // card, is well inside it, leaves the tail 8 bytes of it, and (0) ends
    // with its card.
    for offset in [8, 48, 256, 504, 0] {
        heap.place_final(offset)?;
        let boundary = heap.prefix_end;
        // The only survivor of the first minor: it starts the tail.
        heap.call("set_final", &[7, 10, 1])?;
        heap.minor()?;
        let old = heap.store.gc_heap_quick_stats().2;
        assert_eq!(old, boundary + 24, "one node at the boundary");
        // Then only the tail's part of the card is stored into.
        heap.call("link_final", &[7, 1, 11, 2])?;
        heap.minor()?;
        heap.tail()?;
        heap.assert_nodes(3)?;
        heap.check("is_final", &[7, 10, 3])?;

        // Again, with the crossing map the tail collection rebuilt.
        heap.call("link_final", &[7, 3, 13, 1])?;
        heap.call("set_final", &[6, 20, 2])?;
        heap.call("set_final", &[0, 30, 2])?;
        heap.minor()?;
        for _ in 0..2 {
            heap.tail()?;
            heap.assert_nodes(4 + 2 + 2)?;
            heap.check("is_final", &[7, 10, 4])?;
            heap.check("is_final", &[6, 20, 2])?;
            heap.check("is_final", &[0, 30, 2])?;
        }
        // The boundary's first object dies; what moves there is another.
        heap.call("set_final", &[7, 0, 0])?;
        heap.tail()?;
        heap.assert_nodes(4)?;
        heap.check("is_final", &[6, 20, 2])?;
        heap.check("is_final", &[0, 30, 2])?;
    }
    Ok(())
}

/// Bulk stores mark ranges of cards, from unaligned first to last slots.
fn array_copy() -> Result<()> {
    let mut heap = Heap::new()?;
    let check = |heap: &mut Heap, at: u32, id: u32, n: u32| -> Result<()> {
        (0..n).try_for_each(|i| heap.check("is", &[at + i, id + i, 1]))
    };

    // From a nursery array, of nursery objects.
    heap.call("make_source", &[1000, 300])?;
    heap.call("take_source", &[101])?;
    heap.minor()?;
    heap.tail()?;
    heap.assert_nodes(300)?;
    check(&mut heap, 101, 1000, 300)?;

    // Within the prefix, overlapping, up and then down: the edges are to
    // tail objects no minor collection will promote again.
    heap.call("copy_within", &[229, 101, 300])?;
    heap.call("fill", &[101, 128, 0, 0])?;
    heap.minor()?;
    heap.tail()?;
    heap.assert_nodes(300)?;
    check(&mut heap, 229, 1000, 300)?;
    heap.call("copy_within", &[90, 229, 300])?;
    heap.call("fill", &[390, 139, 0, 0])?;
    heap.minor()?;
    heap.tail()?;
    heap.assert_nodes(300)?;
    check(&mut heap, 90, 1000, 300)?;

    // From a promoted array, of promoted objects.
    heap.call("make_source", &[5000, 200])?;
    heap.minor()?;
    heap.call("take_source", &[601])?;
    heap.minor()?;
    for _ in 0..2 {
        heap.tail()?;
        heap.assert_nodes(500)?;
        check(&mut heap, 90, 1000, 300)?;
        check(&mut heap, 601, 5000, 200)?;
    }

    // `array.fill`, over the old edges.
    heap.call("fill", &[90, 300, 0, 0])?;
    heap.call("fill", &[601, 200, 9000, 2])?;
    heap.minor()?;
    heap.tail()?;
    heap.assert_nodes(2)?;
    for slot in 601..801 {
        heap.check("is", &[slot, 9000, 2])?;
    }
    Ok(())
}

/// One prefix slot retains a chain through objects of many promotions.
fn chains() -> Result<()> {
    let mut heap = Heap::new()?;
    heap.call("set", &[500, 0, 10])?;
    heap.minor()?;
    for i in 1..20 {
        heap.call("link", &[500, 10 * i, 10 * i, 10])?;
        heap.minor()?;
    }
    heap.tail()?;
    heap.assert_nodes(200)?;
    heap.check("is", &[500, 0, 200])?;

    // Extend a chain whose objects a tail collection has moved.
    heap.call("link", &[500, 200, 200, 50])?;
    heap.tail()?;
    heap.assert_nodes(250)?;
    heap.check("is", &[500, 0, 250])?;

    // Cut it in the tail.
    heap.call("link", &[500, 50, 0, 0])?;
    heap.tail()?;
    heap.assert_nodes(50)?;
    heap.check("is", &[500, 0, 50])?;

    // Keep only its second half, through another prefix slot.
    heap.call("share", &[800, 500, 25])?;
    heap.call("set", &[500, 0, 0])?;
    heap.minor()?;
    heap.tail()?;
    heap.assert_nodes(25)?;
    heap.check("is", &[800, 25, 25])
}

/// Tail collections do not put off a full one forever, and the full one
/// starts a new prefix that tail collections then work over.
fn periodic_full() -> Result<()> {
    let mut heap = Heap::new()?;
    let start = heap.counts();
    heap.call("set", &[64, 7, 5])?;
    let mut round = 0;
    loop {
        // A new edge and a dead one for every collection.
        let id = 100 * (round + 1);
        heap.call("set", &[320, id, 4])?;
        let now = heap.next_major()?;
        heap.assert_nodes(9)?;
        heap.check("is", &[64, 7, 5])?;
        heap.check("is", &[320, id, 4])?;
        if now.full != start.full {
            assert!(now.tail > start.tail, "a full collection came first");
            break;
        }
        round += 1;
        assert!(round < 32, "no full collection after {round} tails");
    }
    // Both chains are in the prefix now, where overwritten objects stay
    // until the next full collection.
    heap.call("link", &[64, 5, 12, 3])?;
    heap.minor()?;
    heap.tail()?;
    heap.check("is", &[64, 7, 8])?;
    heap.assert_nodes(12)
}

/// A tail collection that finds more live tail than it is worth starts over
/// as a full one, before it has moved anything.
fn large_tail() -> Result<()> {
    let mut heap = Heap::new()?;
    let start = heap.counts();
    // 1.4 MiB: more than the nursery and an eighth of the prefix. Churn in
    // between keeps measured survival below the limit.
    heap.call("churn", &[3 * KIB])?;
    for i in 0..6 {
        heap.call("set", &[64 + 128 * i, 0, 10_000])?;
        heap.call("churn", &[3 * KIB])?;
    }
    let before = heap.counts();
    assert_eq!((before.tail, before.full), (start.tail, start.full));
    let after = heap.next_major()?;
    assert_eq!(
        (after.tail, after.full),
        (before.tail, before.full + 1),
        "expected a full collection instead of a tail one"
    );
    for _ in 0..2 {
        heap.assert_nodes(60_000)?;
        for i in 0..6 {
            heap.check("is", &[64 + 128 * i, 0, 10_000])?;
        }
        // The chains are in the new prefix.
        heap.tail()?;
    }
    Ok(())
}

fn replace() -> Result<()> {
    let mut heap = Heap::new()?;
    heap.fill_old_space()?;
    heap.store
        .set_gc_heap_live_policy(Some((200, 1024, 200, MIB as usize, CAPACITY as usize)))?;
    let before = heap.counts();
    heap.call("replace", &[18 * MIB])?;
    let after = heap.counts();
    assert_eq!(after.full, before.full + 1);
    assert_eq!(after.tail, before.tail);
    assert_eq!(heap.store.gc_heap_quick_stats().3, CAPACITY);
    Ok(())
}

fn disable() -> Result<()> {
    let mut heap = Heap::new()?;
    heap.tail()?;
    heap.store.set_gc_tail_collections(false);
    let before = heap.counts();
    let after = heap.next_major()?;
    assert_eq!(after.full, before.full + 1);
    assert_eq!(after.tail, before.tail);
    heap.store.set_gc_tail_collections(true);
    heap.full()?;
    heap.tail()
}

/// Host data that only prefix objects referred to waits for a full collection,
/// but not as long as other objects do.
fn host_data() -> Result<()> {
    use std::sync::Arc;
    let mut heap = Heap::new()?;
    let payload = Arc::new(());
    {
        let mut scope = RootScope::new(&mut heap.store);
        let _root = ExternRef::new(&mut scope, payload.clone())?;
        scope.as_context_mut().gc(None)?;
        assert_eq!(Arc::strong_count(&payload), 2);
    }
    let before = heap.counts();
    for _ in 0..4 {
        heap.tail()?;
        assert_eq!(Arc::strong_count(&payload), 2);
    }
    let after = heap.next_major()?;
    assert_eq!((after.tail, after.full), (before.tail + 4, before.full + 1));
    assert_eq!(Arc::strong_count(&payload), 1);
    // The prefix has none now, so the usual limit applies.
    for _ in 0..5 {
        heap.tail()?;
    }
    Ok(())
}

/// Tail collections free the host data of `externref`s that died since the
/// last full one, wherever they are in the list, and keep the others.
fn fresh_host_data() -> Result<()> {
    use std::sync::Arc;
    let mut heap = Heap::new()?;
    let payloads: Vec<_> = (0..40usize).map(Arc::new).collect();
    let mut kept = Vec::new();
    let mut check = |heap: &mut Heap, kept: &[(usize, OwnedRooted<ExternRef>)]| -> Result<()> {
        for (i, payload) in payloads.iter().enumerate() {
            let alive = kept.iter().any(|(k, _)| *k == i);
            assert_eq!(Arc::strong_count(payload), 1 + usize::from(alive), "{i}");
        }
        for (i, reference) in kept {
            let mut scope = RootScope::new(&mut heap.store);
            let reference = reference.to_rooted(&mut scope);
            let data = reference.data(&scope)?.unwrap().downcast_ref::<Arc<usize>>();
            assert_eq!(data.map(|data| **data), Some(*i));
        }
        Ok(())
    };
    // Some in the prefix.
    let make = |heap: &mut Heap, range: std::ops::Range<usize>, kept: &mut Vec<_>| -> Result<()> {
        for i in range {
            let mut scope = RootScope::new(&mut heap.store);
            let reference = ExternRef::new(&mut scope, payloads[i].clone())?;
            if i % 3 == 0 {
                kept.push((i, reference.to_owned_rooted(&mut scope)?));
            }
        }
        Ok(())
    };
    make(&mut heap, 0..10, &mut kept)?;
    heap.full()?;
    check(&mut heap, &kept)?;
    // Promoted ones, and some that are still in the nursery.
    make(&mut heap, 10..20, &mut kept)?;
    heap.minor()?;
    make(&mut heap, 20..30, &mut kept)?;
    heap.tail()?;
    check(&mut heap, &kept)?;
    // Some that the last collection moved die, and new ones are made.
    kept.retain(|(i, _)| *i < 10 || i % 2 == 0);
    make(&mut heap, 30..40, &mut kept)?;
    heap.tail()?;
    check(&mut heap, &kept)?;
    heap.full()?;
    check(&mut heap, &kept)?;
    kept.clear();
    heap.full()?;
    check(&mut heap, &kept)
}

/// Promoted `externref`s make a tail collection run although the old space
/// has room for many more nurseries.
fn sentinel_tail() -> Result<()> {
    let mut heap = Heap::new()?;
    let before = heap.counts();
    ExternRef::new(&mut RootScope::new(&mut heap.store), ())?;
    for _ in 0..80 {
        heap.minor_or_tail()?;
        let after = heap.counts();
        assert_eq!(after.full, before.full);
        if after.tail != before.tail {
            let (_, nursery, old, ..) = heap.store.gc_heap_quick_stats();
            assert!(old - heap.prefix_end < 2 * nursery);
            return Ok(());
        }
    }
    panic!("no collection found the dead reference");
}
