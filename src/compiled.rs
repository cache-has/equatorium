//! The compiled backend: each query becomes one machine-code loop, with the
//! comparison and the literal fixed in the instructions (Neumann: "Efficiently
//! Compiling Efficient Query Plans for Modern Hardware", VLDB 2011). An ungrouped
//! sum stays in a register from row to row; grouped sums are in an array that the
//! dictionary codes index.
//!
//! It covers one shape so far: a single `i64` comparison as the filter, at most
//! one dictionary-encoded group-by column, and one `i64` sum.

mod codegen;

use crate::{Backend, BoundAgg, BoundPred, Column, Error, NumType, Plan, ResultSet, Table, Value};
use codegen::FilteredSum;

/// The most dictionary values a group-by column may have, since each query fills
/// an array with one entry per value. A starting point, not tuned: the number of
/// entries up to which `Vectorised` uses an array.
const MAX_GROUPS: usize = 4096;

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
        let key = match keys[..] {
            [] => None,
            [col] => match table.column(col) {
                Column::Dict(d) if d.values().len() <= MAX_GROUPS => Some(d),
                Column::Dict(_) => {
                    return Err(unsupported("the group-by column has too many distinct values"));
                }
                _ => return Err(unsupported("the group-by column must be a string column")),
            },
            _ => return Err(unsupported("more than one group-by column")),
        };
        let [BoundAgg::Sum(sum, NumType::I64)] = aggs[..] else {
            return Err(unsupported("the only aggregate must be one i64 sum"));
        };

        let code = FilteredSum::compile(*op, *value, key.is_some())?;
        let groups = code
            .run(i64s(table, *filter), i64s(table, sum), key)
            .ok_or_else(|| Error::Overflow(format!("sum({})", table.name(sum))))?;
        let rows = groups
            .iter()
            .enumerate()
            .filter(|(_, group)| group.passed != 0)
            .map(|(code, group)| {
                let key = key.map(|d| Value::Str(d.values()[code].clone()));
                key.into_iter().chain([Value::I64(group.sum)]).collect()
            })
            .collect();
        Ok(ResultSet::new(output.clone(), keys.len(), rows))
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
