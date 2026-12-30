//! Internal dependency of the `wasmtime` crate.
//!
//! This crate is responsible for defining types and basic runtime structures
//! used by the `wasmtime` crate. This additionally defines primitives of
//! compilation and what compilers are expected to emit.
//!
//! If you don't already know what this crate is you probably want to use
//! `wasmtime`, not this crate.

#![deny(missing_docs)]
#![warn(clippy::cast_sign_loss)]
#![no_std]

#[cfg(any(feature = "std", test))]
#[macro_use]
extern crate std;
extern crate alloc;

pub mod collections;
pub mod graphs;
pub mod prelude;

mod address_map;
mod block_counters;
mod frame_table;
#[macro_use]
mod builtin;
pub mod bytes;
mod demangling;
mod ext;
mod gc;
mod hostcall;
mod key;
mod module;
mod module_exports;
mod module_artifacts;
mod module_types;
pub mod obj;
mod ref_bits;
mod scopevec;
mod stack_map;
mod stack_switching;
mod string_pool;
mod trap_encoding;
mod tunables;
mod types;
#[cfg(all(feature = "component-model", feature = "compile"))]
mod union_find;
#[macro_use]
mod vmctxtypes;
#[macro_use]
mod vmtypes;
mod vmoffsets;
mod wasm_error;

pub use self::ext::*;
pub use crate::address_map::*;
pub use crate::block_counters::*;
pub use crate::builtin::*;
pub use crate::demangling::*;
pub use crate::frame_table::*;
pub use crate::gc::*;
pub use crate::hostcall::*;
pub use crate::key::*;
pub use crate::module::*;
pub use crate::module_exports::ModuleExports;
pub use crate::module_artifacts::*;
pub use crate::module_types::*;
pub use crate::ref_bits::*;
pub use crate::scopevec::ScopeVec;
pub use crate::stack_map::*;
pub use crate::stack_switching::*;
pub use crate::string_pool::{Atom, StringPool};
pub use crate::trap_encoding::*;
pub use crate::tunables::*;
pub use crate::types::*;
pub use crate::vmctxtypes::{ArrayOffsets, VmctxArrayIndex};
pub use crate::vmoffsets::*;
pub use crate::wasm_error::*;
pub use object;

pub use wasmparser;

#[cfg(feature = "compile")]
mod compile;
#[cfg(feature = "compile")]
pub use crate::compile::*;

#[cfg(feature = "component-model")]
pub mod component;
#[cfg(all(feature = "component-model", feature = "compile"))]
pub mod fact;

// Reexport all of these type-level since they're quite commonly used and it's
// much easier to refer to everything through one crate rather than importing
// one of three and making sure you're using the right one.
pub use cranelift_entity::*;

// Reexport the error module for convenience.
pub use self::error::ToWasmtimeResult;
#[doc(inline)]
pub use wasmtime_core::error;

pub use wasmtime_core::{alloc::PanicOnOom, non_max, undo::Undo};

// Only for use with `bindgen!`-generated code.
#[doc(hidden)]
#[cfg(feature = "anyhow")]
pub use anyhow;

/// Version number of this crate.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// A `mutatis` check pre-configured with a MIRI-aware number of iterations to
/// run.
#[cfg(all(test, feature = "component-model", feature = "compile"))]
fn property_check() -> mutatis::check::Check {
    let mut check = mutatis::check::Check::new();
    if cfg!(miri) {
        check.iters(2).shrink_iters(0);
    }
    check
}

/// Offscript: small integers as immediate Numbers.
///
/// The Number type is the final struct with one immutable `f64` field and
/// no supertype. With this on, a reference whose low two bits are `10` is a
/// value of that type that is not in the heap: the integer in its upper 30
/// bits. Heap references are 8-byte aligned and `i31` references have bit 0
/// set, so the pattern is free, and every existing `i31` value keeps its
/// meaning. Creating a Number that is such an integer yields the immediate;
/// type tests, casts and the field's read accept both forms.
/// `OFFSCRIPT_SMALL_INTEGERS=0` turns it off (measurement; not part of any
/// cache key).
pub fn offscript_small_integers() -> bool {
    #[cfg(feature = "std")]
    {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        return *ENABLED.get_or_init(|| std::env::var("OFFSCRIPT_SMALL_INTEGERS").as_deref() != Ok("0"));
    }
    #[cfg(not(feature = "std"))]
    true
}

/// An immediate Number's low bits, under `SMALL_INTEGER_MASK`.
pub const SMALL_INTEGER_TAG: u32 = 0b10;
/// The bits that tell references apart: `00` heap, `x1` i31, `10` Number.
pub const SMALL_INTEGER_MASK: u32 = 0b11;
/// Immediate Numbers are the integers in `-SMALL_INTEGER_BIAS ..
/// SMALL_INTEGER_BIAS`.
pub const SMALL_INTEGER_BIAS: i32 = 1 << 29;

/// Whether `ty` is the Number type of [`offscript_small_integers`].
pub fn offscript_is_number_type(ty: &WasmSubType) -> bool {
    ty.is_final
        && ty.supertype.is_none()
        && !ty.composite_type.shared
        && match &ty.composite_type.inner {
            WasmCompositeInnerType::Struct(s) => {
                s.fields.len() == 1
                    && !s.fields[0].mutable
                    && s.fields[0].element_type == WasmStorageType::Val(WasmValType::F64)
            }
            _ => false,
        }
}

/// `VMFuncRef::facts`: a proven non-collecting function.
pub const FUNCTION_NON_COLLECTING: u32 = 1;
/// `VMFuncRef::facts`: a function no indirect call may enter (`non_collecting::DIRECT_EXPORTS`).
pub const FUNCTION_DIRECT_ONLY: u32 = 2;

#[cfg(feature = "compile")]
mod non_collecting;
#[cfg(feature = "compile")]
pub use non_collecting::{bounded_entry_functions, bounded_stack_functions, referenced_functions, Entry, EntryRole, DIRECT_EXPORTS, non_collecting_functions, non_collecting_work, NON_COLLECTING_IMPORTS, ONE_INSTANCE_IMPORTS};
