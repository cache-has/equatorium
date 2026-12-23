//! The vectorised interpreter: the plan is interpreted once per batch, and the
//! work per row happens in loops over plain slices (Boncz, Zukowski, Nes:
//! "MonetDB/X100: Hyper-Pipelining Query Execution", CIDR 2005).

mod aggregate;
mod expr;
mod filter;
mod groups;

use std::borrow::Cow;
use std::ops::Range;

use crate::{Asterism, Backend, Column, Error, Plan, ResultSet, Table};
use aggregate::Aggregation;
pub(crate) use expr::{Values, f64s, i64s};
use filter::{Selection, select};
use groups::Groups;

/// X100's trade-off: large enough to spread the cost of interpreting the plan,
/// small enough for a batch to stay in cache. A starting point, not tuned here.
const BATCH_ROWS: usize = 1024;

pub struct Vectorised;

impl Backend for Vectorised {
    fn name(&self) -> &'static str {
        "vectorised"
    }

    fn execute(&self, asterism: &Asterism, plan: &Plan) -> Result<ResultSet, Error> {
        Ok(self.run(asterism.fact_only(plan)?, plan)?.0)
    }
}

impl Vectorised {
    /// Also returns how many rows passed the filter, which `Engine` keeps for its choice.
    pub(crate) fn run(&self, table: &Table, plan: &Plan) -> Result<(ResultSet, usize), Error> {
        let filter = match &plan.filter {
            Some(pred) if table.any_nulls() => Some(Cow::Owned(pred.with_not_at_comparisons())),
            pred => pred.as_ref().map(Cow::Borrowed),
        };
        let mut aggregation = Aggregation::new(table, plan);
        let mut passed = 0;
        for start in (0..table.rows()).step_by(BATCH_ROWS) {
            let batch = Batch { table, rows: start..table.rows().min(start + BATCH_ROWS) };
            let all = Selection::All(batch.rows.len() as u32);
            let selected = match &filter {
                Some(pred) => select(&batch, pred, &all),
                None => all,
            };
            passed += selected.len();
            aggregation.consume(&batch, &selected)?;
        }
        Ok((aggregation.finish(table), passed))
    }
}

/// A run of consecutive rows. The accessors return only the batch's part of a
/// column, so a row position always counts from the start of the batch.
pub(crate) struct Batch<'a> {
    pub(crate) table: &'a Table,
    pub(crate) rows: Range<usize>,
}

impl<'a> Batch<'a> {
    fn i64s(&self, col: usize) -> &'a [i64] {
        match self.table.column(col) {
            Column::I64(v) => &v[self.rows.clone()],
            _ => unreachable!("bind checked this column is I64"),
        }
    }

    fn f64s(&self, col: usize) -> &'a [f64] {
        match self.table.column(col) {
            Column::F64(v) => &v[self.rows.clone()],
            _ => unreachable!("bind checked this column is F64"),
        }
    }

    fn codes(&self, col: usize) -> &'a [u32] {
        match self.table.column(col) {
            Column::Dict(d) => &d.codes()[self.rows.clone()],
            _ => unreachable!("bind checked this column is dictionary-encoded"),
        }
    }
}
