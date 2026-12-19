;;! gc = true

;; A module with only ref.test may have no allocated GC heap.
(module
  (type $s (struct))
  (func (export "check") (param anyref) (result i32)
    (ref.test (ref $s) (local.get 0)))
)
(assert_return (invoke "check" (ref.null any)) (i32.const 0))

;; A mutable global keeps null checks dynamic. A concrete type may have
;; shared index zero, which must never match a null reference.
(module
  (type $s (struct))
  (type $a (array i32))
  (type $base (sub (struct (field i32))))
  (type $derived (sub final $base (struct (field i32))))
  (global $allocated (ref $a) (array.new_default $a (i32.const 2)))
  (global $value (mut anyref) (ref.null any))
  (func (export "null") (global.set $value (ref.null any)))
  (func (export "struct") (global.set $value (struct.new $s)))
  (func (export "array") (global.set $value (global.get $allocated)))
  (func (export "derived") (global.set $value (struct.new_default $derived)))
  (func (export "integer") (global.set $value (ref.i31 (i32.const -1))))
  (func (export "check") (result i32 i32 i32 i32 i32 i32 i32 i32)
    (ref.test (ref eq) (global.get $value))
    (ref.test (ref struct) (global.get $value))
    (ref.test (ref array) (global.get $value))
    (ref.test (ref $s) (global.get $value))
    (ref.test (ref $a) (global.get $value))
    (ref.test (ref $base) (global.get $value))
    (ref.test (ref null $s) (global.get $value))
    (ref.test (ref null $a) (global.get $value)))
  (func (export "subtype") (param eqref) (result i32)
    (ref.test (ref $base) (local.get 0)))
  (func (export "cast") (drop (ref.cast (ref $s) (global.get $value))))
)

(assert_return (invoke "check")
  (i32.const 0) (i32.const 0) (i32.const 0) (i32.const 0)
  (i32.const 0) (i32.const 0) (i32.const 1) (i32.const 1))
(assert_trap (invoke "cast") "cast failure")

(invoke "struct")
(assert_return (invoke "check")
  (i32.const 1) (i32.const 1) (i32.const 0) (i32.const 1)
  (i32.const 0) (i32.const 0) (i32.const 1) (i32.const 0))
(assert_return (invoke "cast"))

(invoke "array")
(assert_return (invoke "check")
  (i32.const 1) (i32.const 0) (i32.const 1) (i32.const 0)
  (i32.const 1) (i32.const 0) (i32.const 0) (i32.const 1))

(invoke "derived")
(assert_return (invoke "check")
  (i32.const 1) (i32.const 1) (i32.const 0) (i32.const 0)
  (i32.const 0) (i32.const 1) (i32.const 0) (i32.const 0))

(invoke "integer")
(assert_return (invoke "check")
  (i32.const 1) (i32.const 0) (i32.const 0) (i32.const 0)
  (i32.const 0) (i32.const 0) (i32.const 0) (i32.const 0))

(invoke "null")
(assert_return (invoke "check")
  (i32.const 0) (i32.const 0) (i32.const 0) (i32.const 0)
  (i32.const 0) (i32.const 0) (i32.const 1) (i32.const 1))
(assert_trap (invoke "cast") "cast failure")
(assert_return (invoke "subtype" (ref.null eq)) (i32.const 0))
