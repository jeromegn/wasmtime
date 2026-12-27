//! Offscript: calls of a module that go straight to the module it imports.
//!
//! The compiler emits `call rel32` to a stub that jumps through the import
//! slot. `Module::offscript_deserialize_open_file_prefix` can point such calls
//! at the functions of one given module instead. It does so while the image is
//! still private and not executable; published code never changes. A module
//! linked this way runs only with those very functions in its import slots,
//! which every instantiation and replacement checks.
//!
//! Linking makes pages of a shared file mapping private, so an engine has a
//! budget for it, and the pages with the most calls go first.

use crate::prelude::*;
use alloc::sync::Arc;
use core::any::Any;
use core::sync::atomic::{AtomicUsize, Ordering::Relaxed};

/// What linking to a runtime module has done in an engine so far. See
/// [`Config::offscript_link_imports`](crate::Config::offscript_link_imports).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct OffscriptImportLinkStats {
    /// Modules with at least one bound call.
    pub modules: usize,
    /// Calls that jump straight to their import.
    pub bound: usize,
    /// Calls that kept their stub because the import was out of reach.
    pub far: usize,
    /// Calls that kept their stub because the budget was spent.
    pub over_budget: usize,
    /// Calls that kept their stub because the runtime module defines no
    /// function under that export name.
    pub unmatched: usize,
    /// Bytes of code pages charged to the budget by modules that are alive.
    pub private_bytes: usize,
}

/// One engine's budget and statistics.
#[cfg_attr(
    not(has_import_links),
    allow(dead_code, reason = "calls are never bound on this host")
)]
pub(crate) struct ImportLinkBudget {
    limit: usize,
    used: AtomicUsize,
    modules: AtomicUsize,
    bound: AtomicUsize,
    far: AtomicUsize,
    over_budget: AtomicUsize,
    unmatched: AtomicUsize,
}

impl ImportLinkBudget {
    pub(crate) fn new(limit: usize) -> Self {
        ImportLinkBudget {
            limit,
            used: AtomicUsize::new(0),
            modules: AtomicUsize::new(0),
            bound: AtomicUsize::new(0),
            far: AtomicUsize::new(0),
            over_budget: AtomicUsize::new(0),
            unmatched: AtomicUsize::new(0),
        }
    }

    pub(crate) fn stats(&self) -> OffscriptImportLinkStats {
        OffscriptImportLinkStats {
            modules: self.modules.load(Relaxed),
            bound: self.bound.load(Relaxed),
            far: self.far.load(Relaxed),
            over_budget: self.over_budget.load(Relaxed),
            unmatched: self.unmatched.load(Relaxed),
            private_bytes: self.used.load(Relaxed),
        }
    }
}

/// The functions that a linked image calls directly. Fixed before the image
/// is published, and owned by it.
#[cfg_attr(
    not(has_import_links),
    allow(dead_code, reason = "calls are never bound on this host")
)]
pub(crate) struct ImportLinks {
    /// Index of the function import and the address of its code, ascending.
    targets: Vec<(u32, usize)>,
    /// Keeps the code at those addresses mapped. Otherwise another module
    /// could be loaded there and pass the comparison of addresses.
    _callees: Arc<dyn Any + Send + Sync>,
    _charge: Charge,
}

impl ImportLinks {
    /// Fails unless each linked import is the function it is linked to.
    /// `callee` gives the code address of a function import.
    pub(crate) fn check(&self, callee: impl Fn(u32) -> usize) -> Result<()> {
        for &(import, address) in &self.targets {
            ensure!(
                callee(import) == address,
                "function import {import} is not the one this module is linked to"
            );
        }
        Ok(())
    }

    /// As `check`, for one import, which may also not be linked.
    pub(crate) fn check_one(&self, import: u32, callee: usize) -> Result<()> {
        if let Ok(at) = self.targets.binary_search_by_key(&import, |t| t.0) {
            ensure!(
                callee == self.targets[at].1,
                "function import {import} is not the one this module is linked to"
            );
        }
        Ok(())
    }
}

/// Part of the budget, returned when dropped.
#[cfg_attr(
    not(has_import_links),
    allow(dead_code, reason = "calls are never bound on this host")
)]
struct Charge {
    budget: Arc<ImportLinkBudget>,
    bytes: usize,
}

impl Drop for Charge {
    fn drop(&mut self) {
        self.budget.used.fetch_sub(self.bytes, Relaxed);
    }
}

/// Linking needs the stub encoding, and memory that Wasmtime protects.
#[cfg(has_import_links)]
mod bind {
    use super::*;
    use crate::{CodeMemory, Engine, Module};
    use wasmtime_environ::{EntityIndex, FuncKey, HostPtr, Initializer, StringPool, VMOffsets};

    impl ImportLinkBudget {
        /// Charge up to `pages` pages. Returns how many were granted.
        fn take(&self, pages: usize, page: usize) -> usize {
            let mut granted = 0;
            let _ = self.used.fetch_update(Relaxed, Relaxed, |used| {
                granted = pages.min(self.limit.saturating_sub(used) / page);
                (granted > 0).then(|| used + granted * page)
            });
            granted
        }

        pub(crate) fn record(&self, plan: &Plan) {
            self.modules
                .fetch_add(usize::from(!plan.writes.is_empty()), Relaxed);
            self.bound.fetch_add(plan.writes.len(), Relaxed);
            self.far.fetch_add(plan.far, Relaxed);
            self.over_budget.fetch_add(plan.over_budget, Relaxed);
            self.unmatched.fetch_add(plan.unmatched, Relaxed);
        }
    }

    /// Point calls of `code`, the unpublished image of `module`, straight at
    /// functions that `runtime` defines and exports under the import's name.
    /// Returns `None` if the image or the engine rules this out.
    pub(crate) fn link(
        engine: &Engine,
        code: &mut CodeMemory,
        module: &wasmtime_environ::Module,
        runtime: &Module,
    ) -> Result<Option<Plan>> {
        let Some((prefix, _)) = &engine.config().import_links else {
            return Ok(None);
        };
        if !code.offscript_can_link(engine) {
            return Ok(None);
        }
        let mut callees = Vec::new();
        callees.resize(module.num_imported_funcs, None);
        {
            let mut mapped = StringPool::new();
            let names = match code.module_names() {
                Some(names) => {
                    // SAFETY: `mapped` is dropped at the end of this block,
                    // while `code` is still borrowed and thus unchanged.
                    unsafe { mapped.use_artifact(names, Arc::new(()))? };
                    &mapped
                }
                None => &module.strings,
            };
            for init in module.initializers.iter() {
                let Initializer::Import { name, field, index } = init;
                let EntityIndex::Function(import) = index else {
                    continue;
                };
                if names[name].starts_with(&**prefix) {
                    callees[import.as_u32() as usize] = defined_export(runtime, &names[field]);
                }
            }
        }
        let first_slot = VMOffsets::new(HostPtr, module).imported_functions().begin();
        code.offscript_link_imports(
            engine.import_link_budget(),
            first_slot,
            &callees,
            runtime.engine_code().offscript_pin(),
        )
        .map(Some)
    }

    /// The code address that an instance of `runtime` exports as `name`.
    /// `None` for a function that it only imports itself.
    ///
    /// Stores run the original code here: those with private copies belong to
    /// engines for guest debugging, which never link.
    fn defined_export(runtime: &Module, name: &str) -> Option<usize> {
        let module = runtime.env_module();
        let atom = module.strings.get_atom(name)?;
        let EntityIndex::Function(function) = *module.exports.get(&atom)? else {
            return None;
        };
        let function = module.defined_func_index(function)?;
        let key = FuncKey::DefinedWasmFunction(module.module_index, function);
        let range = runtime.compiled_module().try_function_range(key)?;
        Some(runtime.engine_code().text()[range].as_ptr().addr())
    }

    /// The calls to bind in one module.
    #[derive(Default)]
    pub(crate) struct Plan {
        /// Text offsets of the distance field and of its stub, and the new
        /// distance.
        pub(crate) writes: Vec<(usize, usize, i32)>,
        /// Every import those calls reach, and its address.
        targets: Vec<(u32, usize)>,
        /// Pages charged to the budget.
        pages: usize,
        far: usize,
        over_budget: usize,
        unmatched: usize,
    }

    impl Plan {
        /// `rows` are the text offsets of a call's distance field and of its
        /// stub, and the function import. `base` is the page-aligned address
        /// of the text, `callees` the code of each import, if it is known.
        pub(crate) fn new(
            rows: &[(usize, usize, u32)],
            base: usize,
            page: usize,
            callees: &[Option<usize>],
            budget: &ImportLinkBudget,
        ) -> Self {
            let mut plan = Plan::default();
            let mut near = Vec::new();
            for &(site, stub, import) in rows {
                let Some(address) = callees[import as usize] else {
                    plan.unmatched += 1;
                    continue;
                };
                // From the end of the instruction, which the field ends.
                let distance = address.wrapping_sub(base + site + 4) as isize;
                match i32::try_from(distance) {
                    Ok(distance) => near.push((site, stub, distance, import, address)),
                    Err(_) => plan.far += 1,
                }
            }
            if near.is_empty() {
                return plan;
            }
            near.sort_unstable();
            // How many distinct calls ran, not how often, predicts the misses
            // a page can save: the predictor remembers the frequent ones.
            let mut pages: Vec<(usize, usize)> = Vec::new();
            for (site, ..) in &near {
                match pages.last_mut() {
                    Some((at, calls)) if *at == site / page => *calls += 1,
                    _ => pages.push((site / page, 1)),
                }
            }
            pages.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
            plan.pages = budget.take(pages.len(), page);
            pages.truncate(plan.pages);
            pages.sort_unstable();
            let chosen = |at: usize| pages.binary_search_by_key(&at, |(at, _)| *at).is_ok();
            for (site, stub, distance, import, address) in near {
                // A field can straddle two pages.
                if chosen(site / page) && chosen((site + 3) / page) {
                    plan.writes.push((site, stub, distance));
                    plan.targets.push((import, address));
                } else {
                    plan.over_budget += 1;
                }
            }
            plan.targets.sort_unstable();
            plan.targets.dedup();
            plan
        }

        /// What the image has to own once these calls are bound. Takes over
        /// the charge, so call this exactly once. `None` if there are none.
        pub(crate) fn take_links(
            &mut self,
            page: usize,
            budget: &Arc<ImportLinkBudget>,
            callees: Arc<dyn Any + Send + Sync>,
        ) -> Option<ImportLinks> {
            let charge = Charge {
                budget: budget.clone(),
                bytes: core::mem::take(&mut self.pages) * page,
            };
            (!self.writes.is_empty()).then(|| ImportLinks {
                targets: core::mem::take(&mut self.targets),
                _callees: callees,
                _charge: charge,
            })
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        const PAGE: usize = 4096;
        const BASE: usize = 1 << 40;
        /// Near, out of reach, and not exported by the runtime.
        const CALLEES: [Option<usize>; 3] = [Some(BASE + (1 << 20)), Some(BASE + (1 << 33)), None];

        fn plan(calls: &[(usize, u32)], pages: usize) -> Plan {
            let rows: Vec<_> = calls.iter().map(|&(site, i)| (site, 0, i)).collect();
            let budget = ImportLinkBudget::new(pages * PAGE);
            Plan::new(&rows, BASE, PAGE, &CALLEES, &budget)
        }

        #[test]
        fn the_pages_with_most_calls_go_first() {
            let rows = [
                (8, 0),
                (PAGE + 8, 0),
                (PAGE + 16, 0),
                (PAGE + 24, 1),
                (PAGE + 32, 2),
            ];
            let one = plan(&rows, 1);
            let sites: Vec<_> = one.writes.iter().map(|w| w.0).collect();
            assert_eq!(sites, [PAGE + 8, PAGE + 16]);
            assert_eq!((one.pages, one.far), (1, 1));
            assert_eq!((one.over_budget, one.unmatched), (1, 1));
            assert_eq!(one.targets, [(0, BASE + (1 << 20))]);
            assert_eq!(one.writes[0].2, (1 << 20) - (PAGE as i32 + 8) - 4);

            let all = plan(&rows, 9);
            assert_eq!((all.pages, all.writes.len(), all.over_budget), (2, 3, 0));
            let none = plan(&rows, 0);
            assert!(none.writes.is_empty() && none.targets.is_empty());
        }

        #[test]
        fn a_straddling_call_needs_both_pages() {
            let rows = [(8, 0), (16, 0), (PAGE - 2, 0), (PAGE + 8, 0)];
            assert_eq!(plan(&rows, 1).writes.len(), 2);
            assert_eq!(plan(&rows, 2).writes.len(), 4);
        }

        #[test]
        fn the_budget_is_shared_and_returned() {
            let budget = Arc::new(ImportLinkBudget::new(3 * PAGE + 1));
            let rows = [(8, 0, 0), (PAGE + 8, 0, 0)];
            let links = || {
                Plan::new(&rows, BASE, PAGE, &CALLEES, &budget).take_links(
                    PAGE,
                    &budget,
                    Arc::new(()),
                )
            };
            let first = links();
            let second = links();
            assert!(first.is_some() && second.is_some());
            assert_eq!(budget.stats().private_bytes, 3 * PAGE);
            assert!(links().is_none());
            drop(first);
            assert_eq!(budget.stats().private_bytes, PAGE);
            drop(second);
            assert_eq!(budget.stats().private_bytes, 0);
        }

        #[test]
        fn only_the_linked_functions_are_accepted() {
            let budget = Arc::new(ImportLinkBudget::new(PAGE));
            let rows = [(8, 0, 0), (16, 0, 1)];
            let links = Plan::new(&rows, BASE, PAGE, &CALLEES, &budget)
                .take_links(PAGE, &budget, Arc::new(()))
                .unwrap();
            let near = BASE + (1 << 20);
            assert!(links.check(|_| near).is_ok());
            assert!(links.check(|_| near + 1).is_err());
            assert!(links.check_one(0, near).is_ok());
            assert!(links.check_one(0, 0).is_err());
            // Not linked, so it can be anything.
            assert!(links.check_one(1, 0).is_ok());
        }
    }
}

#[cfg(has_import_links)]
pub(crate) use bind::{Plan, link};
