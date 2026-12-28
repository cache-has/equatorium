//! The vectorised interpreter: the plan is interpreted once per batch, and the
//! work per row happens in loops over plain slices (Boncz, Zukowski, Nes:
//! "MonetDB/X100: Hyper-Pipelining Query Execution", CIDR 2005).

mod aggregate;
mod expr;
mod filter;
mod groups;
mod kernels;

use std::borrow::Cow;
use std::ops::Range;

use crate::plan::check_ranges;
use crate::table::bit;
use crate::{Asterism, Backend, Column, DataType, Error, Plan, ResultSet, Table};
use aggregate::Aggregation;
pub(crate) use expr::{Values, f64s, i64s};
use filter::{Selection, select};
use groups::Groups;
pub(crate) use kernels::{Kernels, RUST};

/// X100's trade-off: large enough to spread the cost of interpreting the plan,
/// small enough for a batch to stay in cache. A starting point, not tuned here.
const BATCH_ROWS: usize = 1024;

pub struct Vectorised;

impl Backend for Vectorised {
    fn name(&self) -> &'static str {
        "vectorised"
    }

    fn execute(&self, asterism: &Asterism, plan: &Plan) -> Result<ResultSet, Error> {
        Ok(self.run(asterism, plan)?.0)
    }
}

impl Vectorised {
    /// Also returns how many rows passed the filter, which `Engine` keeps for its choice.
    pub(crate) fn run(
        &self,
        asterism: &Asterism,
        plan: &Plan,
    ) -> Result<(ResultSet, usize), Error> {
        // Its arithmetic wraps: `bind`'s proof that none overflows must hold on this table.
        check_ranges(plan, asterism)?;
        let filter = match &plan.filter {
            Some(pred) if asterism.any_nulls() => Some(Cow::Owned(pred.with_not_at_comparisons())),
            pred => pred.as_ref().map(Cow::Borrowed),
        };
        let through_keys = asterism.read_through_keys(plan);
        let mut aggregation = Aggregation::new(asterism, plan);
        let mut passed = 0;
        let table = asterism.fact();
        for start in (0..table.rows()).step_by(BATCH_ROWS) {
            let rows = start..table.rows().min(start + BATCH_ROWS);
            let gathered = gather(asterism, &through_keys, rows.clone());
            let batch = Batch { table, rows, gathered: &gathered, kernels: &RUST };
            let all = Selection::All(batch.rows.len() as u32);
            let selected = match &filter {
                Some(pred) => select(&batch, pred, &all),
                None => all,
            };
            passed += selected.len();
            aggregation.consume(&batch, &selected)?;
        }
        Ok((aggregation.finish(asterism), passed))
    }
}

/// A dimension's column for the rows of a batch: each fact row's member's value, read
/// through the positions `Asterism` keeps, and whether it has one.
pub(crate) struct Gathered {
    column: Column,
    valid: Option<Vec<u64>>,
}

/// By column number, `None` for a column of the fact table or one not read. Every row of
/// the batch, as filters and arithmetic read whole vectors.
pub(crate) fn gather(
    asterism: &Asterism,
    columns: &[usize],
    rows: Range<usize>,
) -> Vec<Option<Gathered>> {
    let mut gathered: Vec<Option<Gathered>> = Vec::new();
    for &col in columns {
        let (Some(d), _) = asterism.source(col) else { unreachable!("only dimensions' columns") };
        let positions = &asterism.dimensions()[d].positions[rows.clone()];
        let (table, c) = asterism.table(col);
        let at = |p: &u32| *p as usize;
        let column = match table.column(c) {
            Column::I64(v) => Column::I64(positions.iter().map(|p| v[at(p)]).collect()),
            Column::F64(v) => Column::F64(positions.iter().map(|p| v[at(p)]).collect()),
            Column::Dict(dict) => {
                Column::Dict(dict.sharing(positions.iter().map(|p| dict.codes()[at(p)]).collect()))
            }
        };
        let valid = table.validity_words(c).map(|words| {
            let mut valid = vec![0_u64; positions.len().div_ceil(64)];
            for (row, p) in positions.iter().enumerate() {
                valid[row / 64] |= u64::from(bit(words, at(p))) << (row % 64);
            }
            valid
        });
        gathered.resize_with(gathered.len().max(col + 1), || None);
        gathered[col] = Some(Gathered { column, valid });
    }
    gathered
}

/// A run of consecutive rows. The accessors return only the batch's part of a
/// column, so a row position always counts from the start of the batch.
pub(crate) struct Batch<'a> {
    /// The fact table.
    pub(crate) table: &'a Table,
    pub(crate) rows: Range<usize>,
    /// The dimensions' columns the plan reads, as `gather` gives them.
    pub(crate) gathered: &'a [Option<Gathered>],
    pub(crate) kernels: &'a Kernels,
}

/// A column's validity bits for a batch: row `r` of the batch is bit `start + r`.
#[derive(Clone, Copy)]
pub(crate) struct Bits<'a> {
    words: &'a [u64],
    start: usize,
}

impl Bits<'_> {
    pub(crate) fn get(self, row: u32) -> bool {
        bit(self.words, self.start + row as usize)
    }
}

impl<'a> Batch<'a> {
    /// The column and the range of its rows that are the batch's.
    fn column(&self, col: usize) -> (&'a Column, Range<usize>) {
        match self.gathered.get(col) {
            Some(Some(gathered)) => (&gathered.column, 0..self.rows.len()),
            _ => (self.table.column(col), self.rows.clone()),
        }
    }

    fn data_type(&self, col: usize) -> DataType {
        self.column(col).0.data_type()
    }

    /// `None` if the column has no nulls.
    fn validity(&self, col: usize) -> Option<Bits<'a>> {
        match self.gathered.get(col) {
            Some(Some(gathered)) => gathered.valid.as_deref().map(|words| Bits { words, start: 0 }),
            _ => self.table.validity_words(col).map(|words| Bits { words, start: self.rows.start }),
        }
    }

    fn any_nulls(&self) -> bool {
        self.table.any_nulls() || self.gathered.iter().flatten().any(|g| g.valid.is_some())
    }

    fn i64s(&self, col: usize) -> &'a [i64] {
        match self.column(col) {
            (Column::I64(v), rows) => &v[rows],
            _ => unreachable!("bind checked this column is I64"),
        }
    }

    fn f64s(&self, col: usize) -> &'a [f64] {
        match self.column(col) {
            (Column::F64(v), rows) => &v[rows],
            _ => unreachable!("bind checked this column is F64"),
        }
    }

    fn codes(&self, col: usize) -> &'a [u32] {
        match self.column(col) {
            (Column::Dict(d), rows) => &d.codes()[rows],
            _ => unreachable!("bind checked this column is dictionary-encoded"),
        }
    }
}
