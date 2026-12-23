//! Chooses the backend for each query, and keeps generated code for later ones.

use std::cell::RefCell;
use std::collections::HashMap;
use std::time::{Duration, Instant};

use crate::compiled::{Codes, beats_interpreting, supported};
use crate::hash::mix;
use crate::{
    Asterism, Backend, BoundAgg, BoundExpr, BoundPred, Compiled, Error, Plan, ResultSet, Table,
    Vectorised,
};

/// A query is compiled once its runs have scanned this many rows between them. That is
/// about what it takes to earn back the compiling, by the grid in `benches/grid.rs`.
const HOT_ROWS: usize = 100_000;

/// When there are this many histories, all are dropped, so that they do not collect for
/// ever. A query then starts again as if it were new.
const MAX_HISTORIES: usize = 1024;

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

    /// A plan that reads a dimension is [`Error::Unsupported`] in `Mode::Compile`, and
    /// interpreted in `Mode::Auto`, until generated code reads through keys.
    pub fn execute(
        &self,
        asterism: &Asterism,
        plan: &Plan,
        mode: Mode,
    ) -> Result<Execution, Error> {
        match (self.mode.unwrap_or(mode), asterism.fact_only(plan)) {
            (Mode::Interpret, _) | (Mode::Auto, Err(_)) => interpret(asterism, plan),
            (Mode::Compile, table) => self.compile(table?, plan),
            (Mode::Auto, Ok(_)) => self.choose(asterism, plan),
        }
    }

    fn compile(&self, table: &Table, plan: &Plan) -> Result<Execution, Error> {
        let (result, _) = self.codes.borrow_mut().execute(table, plan, None)?;
        Ok(Execution { result, backend: Compiled.name() })
    }

    fn choose(&self, asterism: &Asterism, plan: &Plan) -> Result<Execution, Error> {
        let table = asterism.fact();
        // An aggregate takes at most two states, its own and a count of its column's values
        // where the column has nulls, so up to 32 of them are always supported.
        if plan.aggs.len() > 32 && supported(plan, table).is_err() {
            return interpret(asterism, plan);
        }
        let mut history = self.history.borrow_mut();
        let fingerprint = fingerprint(plan);
        // Only a new query clears them: a known one would lose its own history too.
        if history.len() >= MAX_HISTORIES && !history.contains_key(&fingerprint) {
            history.clear();
        }
        let history = history.entry(fingerprint).or_default();
        history.scanned = history.scanned.saturating_add(table.rows());
        let hot = history.scanned >= HOT_ROWS;
        // The history may be of a larger table: no table has more groups than rows.
        let groups = history.groups.map(|groups| groups.min(table.rows()));
        let compile = hot
            && beats_interpreting(table, plan, groups, history.passing)
            && (!history.dropped() || history.compiling_pays(table.rows()));
        let start = history.dropped().then(Instant::now);
        let per_row = |time: Duration| time.as_secs_f64() / table.rows().max(1) as f64;
        let ((result, passed), backend) = if compile {
            let mut codes = self.codes.borrow_mut();
            let before = codes.compiling;
            let found = codes.execute(table, plan, groups)?;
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
            (found, Compiled.name())
        } else {
            let found = Vectorised.run(asterism, plan)?;
            if let Some(start) = start {
                history.interpreted_per_row = Some(per_row(start.elapsed()));
            }
            (found, Vectorised.name())
        };
        history.groups = Some(result.len());
        history.passing = Some(passed as f64 / table.rows() as f64);
        Ok(Execution { result, backend })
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
        let (kind, col, ty) = match *agg {
            BoundAgg::Count => (7, 0, 0),
            BoundAgg::Sum(col, ty) => (8, col, ty as u64),
            BoundAgg::Min(col, ty) => (9, col, ty as u64),
            BoundAgg::Max(col, ty) => (10, col, ty as u64),
            BoundAgg::Avg(col, ty) => (11, col, ty as u64),
        };
        add(&mut hash, &[kind, col as u64, ty]);
    }
    add(&mut hash, &[12]);
    for &key in &plan.keys {
        add(&mut hash, &[key as u64]);
    }
    hash
}

fn interpret(asterism: &Asterism, plan: &Plan) -> Result<Execution, Error> {
    Ok(Execution { result: Vectorised.run(asterism, plan)?.0, backend: Vectorised.name() })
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
