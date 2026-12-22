//! Chooses the backend for each query, and keeps generated code for later ones.

use std::cell::RefCell;
use std::collections::HashMap;

use crate::compiled::{Codes, RowShape, beats_interpreting, supported};
use crate::{Backend, Compiled, Error, Plan, ResultSet, Table, Vectorised};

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
/// use equatorium::{Aggregate, CmpOp, Column, Engine, Literal, Mode, Pred, Query, Table, bind};
///
/// let table = Table::new(vec![("units", Column::I64((0..1000).collect()))])?;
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
    /// Queries that differ in the table share the entry too. That can only make a choice
    /// worse, not a result.
    history: RefCell<HashMap<Query, History>>,
}

/// The filter and aggregates, the columns they read, and the group-by columns.
type Query = (RowShape, Vec<usize>, Vec<usize>);

/// Of the runs in which the engine chose.
#[derive(Default)]
struct History {
    scanned: usize,
    /// Found by the last run.
    groups: Option<usize>,
    /// The share of rows that passed in the last run.
    passing: Option<f64>,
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

    pub fn execute(&self, table: &Table, plan: &Plan, mode: Mode) -> Result<Execution, Error> {
        match self.mode.unwrap_or(mode) {
            Mode::Interpret => interpret(table, plan),
            Mode::Compile => self.compile(table, plan),
            Mode::Auto => self.choose(table, plan),
        }
    }

    fn compile(&self, table: &Table, plan: &Plan) -> Result<Execution, Error> {
        let (result, _) = self.codes.borrow_mut().execute(table, plan, None)?;
        Ok(Execution { result, backend: Compiled.name() })
    }

    fn choose(&self, table: &Table, plan: &Plan) -> Result<Execution, Error> {
        let Ok(row) = supported(plan) else { return interpret(table, plan) };
        let mut history = self.history.borrow_mut();
        if history.len() >= MAX_HISTORIES {
            history.clear();
        }
        let history = history.entry((row.shape, row.columns, plan.keys.clone())).or_default();
        history.scanned = history.scanned.saturating_add(table.rows());
        let hot = history.scanned >= HOT_ROWS;
        let ((result, passed), backend) =
            if hot && beats_interpreting(table, plan, history.groups, history.passing) {
                // The history may be of a larger table: no table has more groups than rows.
                let groups = history.groups.map(|groups| groups.min(table.rows()));
                (self.codes.borrow_mut().execute(table, plan, groups)?, Compiled.name())
            } else {
                (Vectorised.run(table, plan)?, Vectorised.name())
            };
        history.groups = Some(result.rows.len());
        history.passing = Some(passed as f64 / table.rows() as f64);
        Ok(Execution { result, backend })
    }
}

fn interpret(table: &Table, plan: &Plan) -> Result<Execution, Error> {
    Ok(Execution { result: Vectorised.execute(table, plan)?, backend: Vectorised.name() })
}
