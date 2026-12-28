//! Chooses the backend for each query, and keeps generated code for later ones.

use std::cell::RefCell;
use std::collections::HashMap;
use std::time::{Duration, Instant};

use crate::compiled::{Codes, beats_interpreting, supported};
use crate::hash::mix;
use crate::result::Built;
use crate::{
    Asterism, Backend, BoundAgg, BoundExpr, BoundPred, Error, Plan, ResultSet, Values, Vectorised,
};

/// A query is compiled once its runs have scanned this many rows between them. That is
/// about what it takes to earn back the compiling, by the grid in `benches/grid.rs`.
const HOT_ROWS: usize = 100_000;

/// When there are this many histories, all are dropped, so that they do not collect for
/// ever. A query then starts again as if it were new.
const MAX_HISTORIES: usize = 1024;

/// [`Engine::execute_from`] folds up a hierarchy only where the finer result has at most one
/// group for this many fact rows. Fitted to `benches/fold.rs`: there such a fold beat the
/// faster recompute at 30 rows a group and lost at 10.
const FOLD_UP_ROWS_PER_GROUP: usize = 30;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Interpret,
    /// A plan that the compiled backend does not cover is [`Error::Unsupported`].
    Compile,
    /// The engine chooses, and [`Execution::backend`] says what it chose.
    Auto,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Execution {
    pub result: ResultSet,
    /// The name of the backend that ran.
    pub backend: &'static str,
    /// Of a run of generated code, the time spent in it: the loop over the rows, without
    /// compiling, choosing the loop or building the result. `None` for any other run.
    pub generated: Option<Duration>,
    /// `Asterism::id` of the asterism it ran on, which a fold checks.
    asterism: u64,
}

/// Runs queries, from one thread. Code generated for one query serves every later one
/// that differs only in its table, literal or dictionaries.
///
/// ```
/// use equatorium::{Aggregate, Asterism, CmpOp, Column, Engine, Literal, Mode, Pred, Query, Table, bind};
///
/// let table = Asterism::from(Table::new(vec![("units", Column::I64((0..1000).collect()))])?);
/// let query = Query::new()
///     .filter(Pred::cmp("units", CmpOp::Lt, Literal::I64(500)))
///     .aggregate(Aggregate::Sum("units".into()));
/// let plan = bind(&table, &query)?;
/// let engine = Engine::new()?;
/// let compiled = engine.execute(&table, &plan, Mode::Compile)?;
/// assert_eq!(compiled.backend, "compiled");
/// // Too few rows so far to be worth it.
/// let chosen = engine.execute(&table, &plan, Mode::Auto)?;
/// assert_eq!(chosen.backend, "vectorised");
/// assert_eq!(chosen.result, compiled.result);
/// # Ok::<(), equatorium::Error>(())
/// ```
pub struct Engine {
    /// From the environment. Wins over the mode of every query.
    mode: Option<Mode>,
    codes: RefCell<Codes>,
    /// By `fingerprint`. Queries that differ in the table or only in literals share the
    /// entry. That can only make a choice worse, not a result.
    history: RefCell<HashMap<u64, History>>,
}

/// Of the runs in which the engine chose.
#[derive(Default)]
struct History {
    scanned: usize,
    /// Found by the last run.
    groups: Option<usize>,
    /// The share of rows that passed in the last run.
    passing: Option<f64>,
    compiled_runs: u32,
    /// Compiled runs that compiled again after the cache had dropped code: a compile
    /// that may recur. Another loop chosen for the same query also compiles, but is not
    /// counted unless code was dropped in between.
    recompiles: u32,
    /// The cache's count of dropped codes at this query's last compile.
    dropped_at_compile: Option<u64>,
    /// Seconds, measured only once the code was dropped, so that other queries read no
    /// clock: per row, the last compiled run less its compiling and the last interpreted
    /// run; and the last compile.
    run_per_row: Option<f64>,
    interpreted_per_row: Option<f64>,
    compile: Option<f64>,
}

impl History {
    fn dropped(&self) -> bool {
        self.recompiles > 0
    }

    /// For a query whose code was dropped: whether the loop, with the compiles it has
    /// needed so far, costs less than interpreting. Measures first what it does not know.
    fn compiling_pays(&self, rows: usize) -> bool {
        let (Some(run), Some(compile)) = (self.run_per_row, self.compile) else { return true };
        let Some(interpreted) = self.interpreted_per_row else { return false };
        let recompiles = f64::from(self.recompiles) / f64::from(self.compiled_runs - 1);
        run * rows as f64 + recompiles * compile < interpreted * rows as f64
    }
}

impl Engine {
    /// If the environment variable `EQUATORIUM_MODE` is `interpret`, `compile` or
    /// `auto`, every query runs in that mode, whatever mode it asks for.
    pub fn new() -> Result<Self, Error> {
        let mode = match std::env::var_os("EQUATORIUM_MODE") {
            None => None,
            Some(mode) => Some(match mode.to_str() {
                Some("interpret") => Mode::Interpret,
                Some("compile") => Mode::Compile,
                Some("auto") => Mode::Auto,
                _ => return Err(Error::InvalidMode(mode.to_string_lossy().into_owned())),
            }),
        };
        Ok(Self { mode, codes: RefCell::default(), history: RefCell::default() })
    }

    /// An engine whose generated code LLVM makes, at `level`, in every mode that compiles.
    #[cfg(feature = "llvm")]
    pub fn with_llvm(level: crate::Level) -> Result<Self, Error> {
        let engine = Self::new()?;
        engine.codes.replace(Codes::through_llvm(level));
        Ok(engine)
    }

    /// An engine whose generated code Cranelift makes, each loop promoted to LLVM's at O2
    /// once its runs have repaid LLVM's compile: an LLVM tier after Kohn, Leis, Neumann
    /// (ICDE 2018). A loop is promoted once the time of its runs in generated code, times the
    /// share of it LLVM's code saves for its kind of loop (6% without a group-by, 11% with an
    /// array, 2% with a hash table, the least the blocks `proven-sums` and `tier-after-proven`
    /// found), reaches LLVM's
    /// compile in a running engine for its kind of loop: 2.7, 2.8 and 3.4 ms (`llvm-tier`). A
    /// loop's code dropped to make room starts again in Cranelift's. The result names the code
    /// that ran.
    #[cfg(feature = "llvm")]
    pub fn tiered() -> Result<Self, Error> {
        Self::tiered_after(1.0)
    }

    /// `tiered` with LLVM's compile in the rule scaled by `factor`: 0 promotes every loop at
    /// its first run, a larger one waits longer.
    #[cfg(feature = "llvm")]
    pub fn tiered_after(factor: f64) -> Result<Self, Error> {
        let engine = Self::new()?;
        engine.codes.replace(Codes::tiered(factor));
        Ok(engine)
    }

    pub fn execute(
        &self,
        asterism: &Asterism,
        plan: &Plan,
        mode: Mode,
    ) -> Result<Execution, Error> {
        match self.mode.unwrap_or(mode) {
            Mode::Interpret => interpret(asterism, plan),
            Mode::Compile => self.compile(asterism, plan),
            Mode::Auto => self.choose(asterism, plan),
        }
    }

    fn compile(&self, asterism: &Asterism, plan: &Plan) -> Result<Execution, Error> {
        let mut codes = self.codes.borrow_mut();
        let (result, _) = codes.execute(asterism, plan, None)?;
        let (backend, generated) = (codes.backend(), Some(codes.generated()));
        Ok(Execution { result, backend, generated, asterism: asterism.id() })
    }

    fn choose(&self, asterism: &Asterism, plan: &Plan) -> Result<Execution, Error> {
        // An aggregate takes at most two states, its own and a count of its measure's
        // values where it reads nulls, so up to 32 of them are always supported.
        if plan.aggs.len() > 32 && supported(plan, asterism).is_err() {
            return interpret(asterism, plan);
        }
        let mut history = self.history.borrow_mut();
        let fingerprint = fingerprint(plan);
        // Only a new query clears them: a known one would lose its own history too.
        if history.len() >= MAX_HISTORIES && !history.contains_key(&fingerprint) {
            history.clear();
        }
        let history = history.entry(fingerprint).or_default();
        history.scanned = history.scanned.saturating_add(asterism.rows());
        let hot = history.scanned >= HOT_ROWS;
        // The history may be of a larger table: no table has more groups than rows.
        let groups = history.groups.map(|groups| groups.min(asterism.rows()));
        let compile = hot
            && beats_interpreting(asterism, plan, groups, history.passing)
            && (!history.dropped() || history.compiling_pays(asterism.rows()));
        let start = history.dropped().then(Instant::now);
        let per_row = |time: Duration| time.as_secs_f64() / asterism.rows().max(1) as f64;
        let ((result, passed), backend, generated) = if compile {
            let mut codes = self.codes.borrow_mut();
            let before = codes.compiling;
            let found = codes.execute(asterism, plan, groups)?;
            let compiling = codes.compiling - before;
            history.compiled_runs += 1;
            if !compiling.is_zero() {
                if history.dropped_at_compile.is_some_and(|dropped| codes.dropped > dropped) {
                    history.recompiles += 1;
                }
                history.dropped_at_compile = Some(codes.dropped);
                history.compile = Some(compiling.as_secs_f64());
            }
            if let Some(start) = start {
                history.run_per_row = Some(per_row(start.elapsed() - compiling));
            }
            (found, codes.backend(), Some(codes.generated()))
        } else {
            let found = Vectorised.run(asterism, plan)?;
            if let Some(start) = start {
                history.interpreted_per_row = Some(per_row(start.elapsed()));
            }
            (found, Vectorised.name(), None)
        };
        history.groups = Some(result.len());
        history.passing = Some(passed as f64 / asterism.rows() as f64);
        Ok(Execution { result, backend, generated, asterism: asterism.id() })
    }

    /// The result of `plan` computed from `finer`, the result of `finer_plan`, without
    /// reading the fact rows, as Gray et al. (1997, section 5) compute a super-aggregate
    /// from the core group-by. Each of `plan`'s keys must be one of `finer_plan`'s, or a
    /// level of a hierarchy above one of them, read through the dependency checked when
    /// the hierarchy was declared; and both must have the same filter, literals included,
    /// and the same aggregates. An average is folded from the sum and count of values the
    /// finer result keeps for it. A group null at the finer level, or whose
    /// members are null at a level between, may lie under several values above, so it is
    /// refused.
    /// [`Error::Unsupported`] says what does not hold; [`Engine::execute`] can then run
    /// `plan`. `finer_plan` must be the plan `finer` ran: its filter is not in the result to
    /// check.
    ///
    /// Folding is not always cheaper than recomputing. In `benches/fold.rs` (an Apple M5
    /// Max), removing keys beat the faster recompute in every case timed, by 1.1 to 1.7
    /// times with as many finer groups as fact rows and by far more with fewer; a fold up a
    /// hierarchy, which looks each group's value up and sorts the groups again, lost from
    /// finer groups at a tenth of the fact rows (0.7 to 1.0 of a recompute's speed) and ran
    /// up to 3.6 times slower with as many groups as rows.
    ///
    /// ```
    /// use equatorium::{Aggregate, Asterism, Column, DictColumn, Engine, Mode, Query, Table, bind};
    ///
    /// let strings = |s: &[&str]| Column::Dict(DictColumn::from_strs(s).unwrap());
    /// let sales = Asterism::from(Table::new(vec![
    ///     ("region", strings(&["north", "north", "south"])),
    ///     ("city", strings(&["york", "leeds", "bath"])),
    ///     ("units", Column::I64(vec![3, 4, 5])),
    /// ])?);
    /// let by_city = Query::new()
    ///     .group_by("region")
    ///     .group_by("city")
    ///     .aggregate(Aggregate::Sum("units".into()));
    /// let by_region = Query { group_by: vec!["region".into()], ..by_city.clone() };
    /// let (finer_plan, plan) = (bind(&sales, &by_city)?, bind(&sales, &by_region)?);
    /// let engine = Engine::new()?;
    /// let finer = engine.execute(&sales, &finer_plan, Mode::Auto)?;
    /// let folded = engine.fold(&sales, &plan, &finer_plan, &finer)?;
    /// assert_eq!(folded.backend, "fold");
    /// assert_eq!(folded.result, engine.execute(&sales, &plan, Mode::Auto)?.result);
    /// # Ok::<(), equatorium::Error>(())
    /// ```
    pub fn fold(
        &self,
        asterism: &Asterism,
        plan: &Plan,
        finer_plan: &Plan,
        finer: &Execution,
    ) -> Result<Execution, Error> {
        let refuse = |why: &str| Err(Error::Unsupported(format!("no fold: {why}")));
        if finer.asterism != asterism.id() {
            return refuse("the finer result is of another asterism");
        }
        let result = &finer.result;
        if (&finer_plan.output, finer_plan.keys.len()) != (&result.columns, result.n_keys) {
            return refuse("the finer plan is not the one the finer result ran");
        }
        if plan.filter != finer_plan.filter {
            return refuse("the filters differ");
        }
        if plan.aggs != finer_plan.aggs {
            return refuse("the aggregates differ");
        }
        enum Key {
            Finer(usize),
            Above(Built),
        }
        let mut mapped = Vec::with_capacity(plan.keys.len());
        for &key in &plan.keys {
            mapped.push(match finer_plan.keys.iter().position(|&k| k == key) {
                Some(at) => Key::Finer(at),
                None => match asterism.level_above(key, &finer_plan.keys, result) {
                    Some(Ok(column)) => Key::Above(column),
                    Some(Err(why)) => return refuse(&why),
                    None => {
                        return refuse(&format!(
                            "`{}` is not a key of the finer result or a level above one",
                            asterism.name(key)
                        ));
                    }
                },
            });
        }
        let keys: Vec<(&Values, Option<&[bool]>)> = mapped
            .iter()
            .map(|key| match key {
                Key::Finer(at) => (&result.values()[*at], result.validity(*at)),
                Key::Above((values, valid)) => (values, valid.as_deref()),
            })
            .collect();
        let result = result.fold(plan.output.clone(), &keys, &plan.aggs)?;
        Ok(Execution { result, backend: "fold", generated: None, asterism: asterism.id() })
    }

    /// The result of `plan`, folded from `finer` (the result of `finer_plan`) where that is
    /// expected to be cheaper, else run in `mode`; [`Execution::backend`] says which. A fold
    /// that only removes keys is chosen whenever it applies; one up a hierarchy, which
    /// looks each group up and sorts them again, only where the finer result has at most
    /// one group for every 30 fact rows. A fold that is refused, or overflows, is run
    /// instead.
    ///
    /// ```
    /// use equatorium::{Aggregate, Asterism, Column, Engine, Mode, Query, Table, bind};
    ///
    /// let stores = Table::new(vec![
    ///     ("id", Column::I64(vec![1, 2])),
    ///     ("region", Column::I64(vec![10, 10])),
    /// ])?;
    /// let sales = Table::new(vec![("store", Column::I64((0..60).map(|i| 1 + i % 2).collect()))])?;
    /// let asterism = Asterism::new(sales, vec![("store", stores, "id", "store")])?
    ///     .with_hierarchy("geography", &["store.region", "store.id"])?;
    /// let by_store = Query::new().group_by("store.id").aggregate(Aggregate::Count);
    /// let by_region = asterism.roll_up(&by_store, "store.geography")?;
    /// let (finer_plan, plan) = (bind(&asterism, &by_store)?, bind(&asterism, &by_region)?);
    /// let engine = Engine::new()?;
    /// let finer = engine.execute(&asterism, &finer_plan, Mode::Auto)?;
    /// // Two stores over 60 sales: one group for every 30 rows.
    /// let chosen = engine.execute_from(&asterism, &plan, Mode::Auto, &finer_plan, &finer)?;
    /// assert_eq!(chosen.backend, "fold");
    /// # Ok::<(), equatorium::Error>(())
    /// ```
    pub fn execute_from(
        &self,
        asterism: &Asterism,
        plan: &Plan,
        mode: Mode,
        finer_plan: &Plan,
        finer: &Execution,
    ) -> Result<Execution, Error> {
        let up_a_hierarchy = plan.keys.iter().any(|key| !finer_plan.keys.contains(key));
        let few = finer.result.len().saturating_mul(FOLD_UP_ROWS_PER_GROUP) <= asterism.rows();
        if !up_a_hierarchy || few {
            match self.fold(asterism, plan, finer_plan, finer) {
                Err(Error::Unsupported(_) | Error::Overflow(_)) => {}
                folded => return folded,
            }
        }
        self.execute(asterism, plan, mode)
    }
}

/// A number for the filter without its literals, the aggregates and the group-by columns:
/// what decides the code. Made on every query `Auto` runs, so it builds nothing. Queries
/// that share a number share a history, which can make a choice worse, not a result.
fn fingerprint(plan: &Plan) -> u64 {
    fn add(hash: &mut u64, words: &[u64]) {
        for &word in words {
            *hash = mix(*hash ^ word);
        }
    }
    fn filter(hash: &mut u64, pred: &BoundPred) {
        match pred {
            BoundPred::CmpI64 { col, op, .. } => add(hash, &[1, *col as u64, *op as u64]),
            BoundPred::CmpF64 { col, op, .. } => add(hash, &[2, *col as u64, *op as u64]),
            BoundPred::CodeEq { col, code, negated } => {
                add(hash, &[3, *col as u64, code.is_some().into(), (*negated).into()]);
            }
            BoundPred::And(a, b) | BoundPred::Or(a, b) => {
                add(hash, &[if matches!(pred, BoundPred::And(..)) { 4 } else { 5 }]);
                filter(hash, a);
                filter(hash, b);
            }
            BoundPred::Not(a) => {
                add(hash, &[6]);
                filter(hash, a);
            }
            BoundPred::Compare { left, op, right } => {
                add(hash, &[13, *op as u64]);
                expr(hash, left);
                expr(hash, right);
            }
        }
    }
    fn expr(hash: &mut u64, node: &BoundExpr) {
        match node {
            BoundExpr::ColumnI64(col) => add(hash, &[14, *col as u64]),
            BoundExpr::ColumnF64(col) => add(hash, &[15, *col as u64]),
            BoundExpr::LiteralI64(_) => add(hash, &[16]),
            BoundExpr::LiteralF64(_) => add(hash, &[17]),
            BoundExpr::Arith { op, ty, left, right } => {
                add(hash, &[18, *op as u64, *ty as u64]);
                expr(hash, left);
                expr(hash, right);
            }
            BoundExpr::ToF64(inner) => {
                add(hash, &[19]);
                expr(hash, inner);
            }
        }
    }
    let mut hash = 0;
    if let Some(pred) = &plan.filter {
        filter(&mut hash, pred);
    }
    for agg in &plan.aggs {
        add(
            &mut hash,
            &[match agg {
                BoundAgg::Count => 7,
                BoundAgg::Sum(_) => 8,
                BoundAgg::Min(_) => 9,
                BoundAgg::Max(_) => 10,
                BoundAgg::Avg(_) => 11,
            }],
        );
        if let Some(measure) = agg.measure() {
            expr(&mut hash, measure);
        }
    }
    add(&mut hash, &[12]);
    for &key in &plan.keys {
        add(&mut hash, &[key as u64]);
    }
    hash
}

fn interpret(asterism: &Asterism, plan: &Plan) -> Result<Execution, Error> {
    let result = Vectorised.run(asterism, plan)?.0;
    Ok(Execution { result, backend: Vectorised.name(), generated: None, asterism: asterism.id() })
}

#[cfg(test)]
mod tests {
    use super::History;

    /// Runs of 1 ns a row compiled and 2 interpreted, with a compile of 30 us.
    fn dropped(compiled_runs: u32, recompiles: u32) -> History {
        History {
            compiled_runs,
            recompiles,
            run_per_row: Some(1e-9),
            interpreted_per_row: Some(2e-9),
            compile: Some(30e-6),
            ..History::default()
        }
    }

    #[test]
    fn a_compile_on_every_run_pays_only_on_a_large_table() {
        let every_run = dropped(5, 4);
        assert!(!every_run.compiling_pays(4096));
        assert!(every_run.compiling_pays(65_536));
    }

    #[test]
    fn a_rare_compile_still_pays() {
        assert!(dropped(101, 1).compiling_pays(4096));
    }

    #[test]
    fn what_is_not_measured_is_measured_first() {
        let no_run = History { run_per_row: None, ..dropped(2, 1) };
        assert!(no_run.compiling_pays(4096));
        let not_interpreted = History { interpreted_per_row: None, ..dropped(3, 1) };
        assert!(!not_interpreted.compiling_pays(65_536));
    }
}
