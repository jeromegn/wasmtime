(module
    (rec
        (type $node (struct
            (field $id i32)
            (field $home (ref null $nodes))
            (field $next (mut (ref null $node)))))
        (type $nodes (array (mut (ref null $node)))))
    (type $bytes (array (mut i8)))
    (type $fill (array (mut (ref null $bytes))))
    ;; 40 bytes. `$first` and `$last` are far enough apart that, over all
    ;; alignments, each lands on either card of a straddling object.
    (type $wide (struct
        (field $pad (ref null $bytes))
        (field $first (mut (ref null $node)))
        (field (mut (ref null $node)))
        (field (mut (ref null $node)))
        (field (mut (ref null $node)))
        (field (mut (ref null $node)))
        (field $last (mut (ref null $node)))))
    (type $wides (array (mut (ref null $wide))))

    ;; The churn's survivors. A table is a root, so it dirties no cards that
    ;; could hide a missing remembered bit.
    (table $ring 400 (ref null $bytes))
    (global $turn (mut i32) (i32.const 0))
    (global $sink (mut (ref null $bytes)) (ref.null $bytes))

    (global $fill (mut (ref null $fill)) (ref.null $fill))
    (global $holder (mut (ref null $nodes)) (ref.null $nodes))
    (global $gap (mut (ref null $bytes)) (ref.null $bytes))
    (global $wides (mut (ref null $wides)) (ref.null $wides))
    (global $pad (mut (ref null $bytes)) (ref.null $bytes))
    (global $final (mut (ref null $nodes)) (ref.null $nodes))
    (global $source (mut (ref null $nodes)) (ref.null $nodes))

    ;; 9 MiB of filler, then the holder, then 64 `$wide`s 1032 bytes apart.
    (func (export "layout")
        (local $i i32)
        (global.set $fill (array.new_default $fill (i32.const 9)))
        (loop $big
            (array.set $fill (global.get $fill) (local.get $i)
                (array.new_default $bytes (i32.const 1048576)))
            (local.set $i (i32.add (local.get $i) (i32.const 1)))
            (br_if $big (i32.lt_u (local.get $i) (i32.const 9))))
        (global.set $holder (array.new_default $nodes (i32.const 1024)))
        (global.set $wides (array.new_default $wides (i32.const 64)))
        (global.set $gap (array.new_default $bytes (i32.const 1024)))
        (local.set $i (i32.const 0))
        (loop $each
            (array.set $wides (global.get $wides) (local.get $i)
                (struct.new $wide
                    (array.new_default $bytes (i32.const 976))
                    (ref.null $node) (ref.null $node) (ref.null $node)
                    (ref.null $node) (ref.null $node) (ref.null $node)))
            (local.set $i (i32.add (local.get $i) (i32.const 1)))
            (br_if $each (i32.lt_u (local.get $i) (i32.const 64)))))

    ;; Replace the last two objects of the prefix.
    (func (export "place_final") (param $pad i32)
        (global.set $pad (array.new_default $bytes (local.get $pad)))
        (global.set $final (array.new_default $nodes (i32.const 8))))

    ;; Allocate `n` KiB and keep 400 of every other one in the ring: about
    ;; 40% of a 1 MiB nursery survives.
    (func (export "churn") (param $n i32)
        (local $turn i32)
        (local.set $turn (global.get $turn))
        (loop $each
            (global.set $sink (array.new_default $bytes (i32.const 1000)))
            (if (i32.and (local.get $turn) (i32.const 1))
                (then (table.set $ring
                    (i32.rem_u (i32.shr_u (local.get $turn) (i32.const 1)) (i32.const 400))
                    (global.get $sink))))
            (local.set $turn (i32.add (local.get $turn) (i32.const 1)))
            (local.set $n (i32.sub (local.get $n) (i32.const 1)))
            (br_if $each (local.get $n)))
        (global.set $turn (local.get $turn))
        (global.set $sink (ref.null $bytes)))

    ;; Allocate `n` KiB, all dead on return.
    (func (export "garbage") (param $n i32)
        (loop $each
            (global.set $sink (array.new_default $bytes (i32.const 1000)))
            (local.set $n (i32.sub (local.get $n) (i32.const 1)))
            (br_if $each (local.get $n)))
        (global.set $sink (ref.null $bytes)))

    ;; Nodes `id .. id + n`, linked in that order; null if `n` is 0.
    (func $chain (param $id i32) (param $n i32) (result (ref null $node))
        (local $head (ref null $node))
        (block $done
            (loop $each
                (br_if $done (i32.eqz (local.get $n)))
                (local.set $n (i32.sub (local.get $n) (i32.const 1)))
                (local.set $head (struct.new $node
                    (i32.add (local.get $id) (local.get $n))
                    (global.get $holder)
                    (local.get $head)))
                (br $each)))
        (local.get $head))

    ;; Whether the chain is exactly nodes `id .. id + n`, whose references
    ;; back into the prefix still name the holder.
    (func $is_chain (param $at (ref null $node)) (param $id i32) (param $n i32) (result i32)
        (loop $each
            (if (i32.eqz (local.get $n))
                (then (return (ref.is_null (local.get $at)))))
            (if (ref.is_null (local.get $at)) (then (return (i32.const 0))))
            (if (i32.ne (struct.get $node $id (local.get $at)) (local.get $id))
                (then (return (i32.const 0))))
            (if (i32.eqz (ref.eq (struct.get $node $home (local.get $at)) (global.get $holder)))
                (then (return (i32.const 0))))
            (local.set $at (struct.get $node $next (local.get $at)))
            (local.set $id (i32.add (local.get $id) (i32.const 1)))
            (local.set $n (i32.sub (local.get $n) (i32.const 1)))
            (br $each))
        (unreachable))

    (func $advance (param $at (ref null $node)) (param $n i32) (result (ref null $node))
        (block $done
            (loop $each
                (br_if $done (i32.eqz (local.get $n)))
                (local.set $at (struct.get $node $next (local.get $at)))
                (local.set $n (i32.sub (local.get $n) (i32.const 1)))
                (br $each)))
        (local.get $at))

    (func (export "set") (param $slot i32) (param $id i32) (param $n i32)
        (array.set $nodes (global.get $holder) (local.get $slot)
            (call $chain (local.get $id) (local.get $n))))
    (func (export "is") (param $slot i32) (param $id i32) (param $n i32) (result i32)
        (call $is_chain
            (array.get $nodes (global.get $holder) (local.get $slot))
            (local.get $id) (local.get $n)))
    (func (export "set_final") (param $slot i32) (param $id i32) (param $n i32)
        (array.set $nodes (global.get $final) (local.get $slot)
            (call $chain (local.get $id) (local.get $n))))
    (func (export "is_final") (param $slot i32) (param $id i32) (param $n i32) (result i32)
        (call $is_chain
            (array.get $nodes (global.get $final) (local.get $slot))
            (local.get $id) (local.get $n)))

    (func (export "set_wide_first") (param $k i32) (param $id i32) (param $n i32)
        (struct.set $wide $first (array.get $wides (global.get $wides) (local.get $k))
            (call $chain (local.get $id) (local.get $n))))
    (func (export "set_wide_last") (param $k i32) (param $id i32) (param $n i32)
        (struct.set $wide $last (array.get $wides (global.get $wides) (local.get $k))
            (call $chain (local.get $id) (local.get $n))))
    (func (export "is_wide_first") (param $k i32) (param $id i32) (param $n i32) (result i32)
        (call $is_chain
            (struct.get $wide $first (array.get $wides (global.get $wides) (local.get $k)))
            (local.get $id) (local.get $n)))
    (func (export "is_wide_last") (param $k i32) (param $id i32) (param $n i32) (result i32)
        (call $is_chain
            (struct.get $wide $last (array.get $wides (global.get $wides) (local.get $k)))
            (local.get $id) (local.get $n)))

    ;; Link nodes `id .. id + n` after the `after`th node of the chain
    ;; (cutting what followed it); `n` = 0 only cuts.
    (func (export "link") (param $slot i32) (param $after i32) (param $id i32) (param $n i32)
        (struct.set $node $next
            (call $advance
                (array.get $nodes (global.get $holder) (local.get $slot))
                (i32.sub (local.get $after) (i32.const 1)))
            (call $chain (local.get $id) (local.get $n))))
    (func (export "link_final") (param $slot i32) (param $after i32) (param $id i32) (param $n i32)
        (struct.set $node $next
            (call $advance
                (array.get $nodes (global.get $final) (local.get $slot))
                (i32.sub (local.get $after) (i32.const 1)))
            (call $chain (local.get $id) (local.get $n))))
    ;; holder[to] = the node `n` links into holder[from]'s chain.
    (func (export "share") (param $to i32) (param $from i32) (param $n i32)
        (array.set $nodes (global.get $holder) (local.get $to)
            (call $advance
                (array.get $nodes (global.get $holder) (local.get $from))
                (local.get $n))))

    ;; `source` = single nodes `id .. id + n`.
    (func (export "make_source") (param $id i32) (param $n i32)
        (local $i i32)
        (global.set $source (array.new_default $nodes (local.get $n)))
        (loop $each
            (array.set $nodes (global.get $source) (local.get $i)
                (call $chain (i32.add (local.get $id) (local.get $i)) (i32.const 1)))
            (local.set $i (i32.add (local.get $i) (i32.const 1)))
            (br_if $each (i32.lt_u (local.get $i) (local.get $n)))))
    ;; Copy all of `source` into the holder and drop it.
    (func (export "take_source") (param $to i32)
        (array.copy $nodes $nodes
            (global.get $holder) (local.get $to)
            (global.get $source) (i32.const 0)
            (array.len (global.get $source)))
        (global.set $source (ref.null $nodes)))
    (func (export "copy_within") (param $to i32) (param $from i32) (param $n i32)
        (array.copy $nodes $nodes
            (global.get $holder) (local.get $to)
            (global.get $holder) (local.get $from)
            (local.get $n)))
    ;; Every slot of the range refers to the same new chain.
    (func (export "fill") (param $to i32) (param $len i32) (param $id i32) (param $n i32)
        (array.fill $nodes (global.get $holder) (local.get $to)
            (call $chain (local.get $id) (local.get $n))
            (local.get $len)))

    ;; Let the large prefix die and request most of the heap in one
    ;; allocation. The host must be able to reuse the bytes immediately.
    (func (export "replace") (param $bytes i32)
        (global.set $fill (ref.null $fill))
        (global.set $sink (array.new_default $bytes (local.get $bytes))))

    ;; For their result types only.
    (func (export "node_type") (result (ref null $node)) (ref.null $node))
    (func (export "wide_type") (result (ref null $wide)) (ref.null $wide))
)
