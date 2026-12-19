//! The compiled backend: each query becomes one machine-code loop, with the
//! comparison and the literal fixed in the instructions (Neumann: "Efficiently
//! Compiling Efficient Query Plans for Modern Hardware", VLDB 2011). An ungrouped
//! sum stays in a register from row to row; grouped sums are in an array that the
//! dictionary codes index. Where neighbouring rows mostly share a group, the sum of
//! the current group stays in a register too.
//!
//! It covers one shape so far: a single `i64` comparison as the filter, at most
//! one dictionary-encoded group-by column, and one `i64` sum.

mod codegen;

use crate::{Backend, BoundAgg, BoundPred, Column, Error, NumType, Plan, ResultSet, Table, Value};
use codegen::{FilteredSum, Grouping};

/// The most dictionary values a group-by column may have, since each query fills
/// an array with one entry per value. A starting point, not tuned: the number of
/// entries up to which `Vectorised` uses an array.
const MAX_GROUPS: usize = 4096;

/// Sampling looks at this many stretches of neighbouring rows, spread evenly.
const STRETCHES: usize = 64;
const STRETCH_ROWS: usize = 65;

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

        let grouping = match key {
            None => Grouping::None,
            Some(key) if mostly_stays_in_group(key.codes()) => Grouping::CurrentInRegisters,
            Some(_) => Grouping::InMemory,
        };
        let code = FilteredSum::compile(*op, *value, grouping)?;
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

/// Whether at most a fifth of neighbouring rows differ in group, judged from a
/// sample of 4096 pairs. The two loops take equally long at about that share; where
/// exactly depends on how predictable the changes are.
fn mostly_stays_in_group(codes: &[u32]) -> bool {
    let last = codes.len().saturating_sub(STRETCH_ROWS);
    let (mut pairs, mut changes) = (0, 0);
    for i in 0..STRETCHES {
        let start = i * last / (STRETCHES - 1);
        let neighbours = codes[start..codes.len().min(start + STRETCH_ROWS)].windows(2);
        pairs += neighbours.len();
        changes += neighbours.filter(|pair| pair[0] != pair[1]).count();
    }
    changes * 5 <= pairs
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
