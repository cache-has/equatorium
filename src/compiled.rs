//! The compiled backend: each query becomes one machine-code loop, with the
//! comparison and the literal fixed in the instructions and the sum held in a
//! register from row to row (Neumann: "Efficiently Compiling Efficient Query
//! Plans for Modern Hardware", VLDB 2011).
//!
//! It covers one shape so far: a single `i64` comparison as the filter and one
//! `i64` sum, with no group-by.

mod codegen;

use crate::{Backend, BoundAgg, BoundPred, Column, Error, NumType, Plan, ResultSet, Table, Value};
use codegen::{FilteredSum, Outcome};

/// Compiles on every call. A plan outside the supported shape is
/// [`Error::Unsupported`]; no other backend runs in its place.
pub struct Compiled;

impl Backend for Compiled {
    fn name(&self) -> &'static str {
        "compiled"
    }

    fn execute(&self, table: &Table, plan: &Plan) -> Result<ResultSet, Error> {
        let Plan { filter: Some(BoundPred::CmpI64 { col: filter, op, value }), keys, aggs, output } =
            plan
        else {
            return Err(unsupported("the filter must be a single i64 comparison"));
        };
        if !keys.is_empty() {
            return Err(unsupported("group-by"));
        }
        let [BoundAgg::Sum(sum, NumType::I64)] = aggs[..] else {
            return Err(unsupported("the only aggregate must be one i64 sum"));
        };

        let code = FilteredSum::compile(*op, *value)?;
        let rows = match code.run(i64s(table, *filter), i64s(table, sum)) {
            Outcome::NoRows => vec![],
            Outcome::Sum(total) => vec![vec![Value::I64(total)]],
            Outcome::Overflow => {
                return Err(Error::Overflow(format!("sum({})", table.name(sum))));
            }
        };
        Ok(ResultSet::new(output.clone(), 0, rows))
    }
}

fn unsupported(what: &str) -> Error {
    Error::Unsupported(format!("compiled backend: {what}"))
}

fn i64s(table: &Table, col: usize) -> &[i64] {
    match table.column(col) {
        Column::I64(v) => v,
        _ => unreachable!("bind checked this column is I64"),
    }
}
