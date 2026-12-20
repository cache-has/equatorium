//! The compiled backend: each query becomes one machine-code loop, with the
//! comparison and the literal fixed in the instructions (Neumann: "Efficiently
//! Compiling Efficient Query Plans for Modern Hardware", VLDB 2011). An ungrouped
//! sum stays in a register from row to row; grouped sums are in an array that the
//! dictionary codes index, or for an integer key in a hash table. Where neighbouring
//! rows mostly share a group, another loop keeps the current group's sum in a
//! register too.
//!
//! It covers one shape so far: a single `i64` comparison as the filter, at most
//! one group-by column, and one `i64` sum.

mod codegen;
mod groups;
mod jit;
mod probing;

use std::ops::Range;

use crate::{
    Backend, BoundAgg, BoundPred, CmpOp, Column, Error, NumType, Plan, ResultSet, Table, Value,
};
use codegen::{FilteredSum, Grouping};
use probing::ProbingSum;

/// The most dictionary values a string group-by column may have, since each query fills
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
            [col] => Some(table.column(col)),
            _ => return Err(unsupported("more than one group-by column")),
        };
        let [BoundAgg::Sum(sum, NumType::I64)] = aggs[..] else {
            return Err(unsupported("the only aggregate must be one i64 sum"));
        };

        let compile = |grouping| FilteredSum::compile(*op, *value, grouping);
        let (filter, summed) = (i64s(table, *filter), i64s(table, sum));
        let rows: Option<Vec<Vec<Value>>> = match key {
            None => compile(Grouping::None)?.run(filter, summed, None).map(|groups| {
                let passed = groups.iter().filter(|group| group.passed != 0);
                passed.map(|group| vec![Value::I64(group.sum)]).collect()
            }),
            Some(Column::Dict(key)) => {
                if key.values().len() > MAX_GROUPS {
                    return Err(unsupported("the group-by column has too many distinct values"));
                }
                let grouping = if mostly_stays_in_group(key.codes()) {
                    Grouping::CurrentInRegisters
                } else {
                    Grouping::InMemory
                };
                compile(grouping)?.run(filter, summed, Some(key)).map(|groups| {
                    let passed = key.values().iter().zip(&groups).filter(|(_, g)| g.passed != 0);
                    passed.map(|(k, g)| vec![Value::Str(k.clone()), Value::I64(g.sum)]).collect()
                })
            }
            Some(Column::I64(keys)) => {
                let groups = if seldom_switches(filter, *op, *value, keys) {
                    compile(Grouping::HashTable)?.run_hashed(filter, summed, keys)
                } else {
                    ProbingSum::compile(*op, *value)?.run(filter, summed, keys)
                };
                groups.map(|groups| {
                    groups.passed().map(|(k, sum)| vec![Value::I64(k), Value::I64(sum)]).collect()
                })
            }
            Some(Column::F64(_)) => unreachable!("bind rejects float keys"),
        };
        let rows = rows.ok_or_else(|| Error::Overflow(format!("sum({})", table.name(sum))))?;
        Ok(ResultSet::new(output.clone(), keys.len(), rows))
    }
}

/// Whether at most a fifth of neighbouring rows differ in group, judged from a
/// sample of 4096 pairs. The two loops take equally long at about that share; where
/// exactly depends on how predictable the changes are.
fn mostly_stays_in_group(codes: &[u32]) -> bool {
    let (mut pairs, mut changes) = (0, 0);
    for stretch in stretches(codes.len()) {
        let neighbours = codes[stretch].windows(2);
        pairs += neighbours.len();
        changes += neighbours.filter(|pair| pair[0] != pair[1]).count();
    }
    changes * 5 <= pairs
}

/// Whether `FilteredSum` would call the hash table for at most 12% of rows, judged from
/// a sample of 4160: those that pass with another key than the last one that passed.
/// The two loops take equally long at 5 to 10% with 16 groups and at 11 to 17% with
/// 4096. With a million `FilteredSum` is as fast or faster whatever the share, which
/// this does not see.
fn seldom_switches(filter: &[i64], op: CmpOp, literal: i64, keys: &[i64]) -> bool {
    let passes = |value: i64| match op {
        CmpOp::Eq => value == literal,
        CmpOp::Ne => value != literal,
        CmpOp::Lt => value < literal,
        CmpOp::Le => value <= literal,
        CmpOp::Gt => value > literal,
        CmpOp::Ge => value >= literal,
    };
    let (mut rows, mut switches) = (0, 0);
    for mut stretch in stretches(keys.len()) {
        rows += stretch.len();
        let Some(mut current) = stretch.next().map(|row| keys[row]) else { continue };
        for row in stretch.filter(|&row| passes(filter[row])) {
            switches += usize::from(keys[row] != current);
            current = keys[row];
        }
    }
    switches * 100 <= rows * 12
}

/// The rows to sample. In a small table the stretches overlap.
fn stretches(rows: usize) -> impl Iterator<Item = Range<usize>> {
    let last = rows.saturating_sub(STRETCH_ROWS);
    (0..STRETCHES).map(move |i| {
        let start = i * last / (STRETCHES - 1);
        start..rows.min(start + STRETCH_ROWS)
    })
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
