//! The compiled backend: each query becomes one machine-code loop, with the
//! comparison and the literal fixed in the instructions (Neumann: "Efficiently
//! Compiling Efficient Query Plans for Modern Hardware", VLDB 2011). An ungrouped
//! sum stays in a register from row to row; grouped sums are in an array that the
//! dictionary codes index, or in a hash table if the key is an integer or there are too
//! many possible combinations of strings. Where neighbouring rows mostly share a group,
//! another loop keeps the current group's sum in a register too.
//!
//! It covers one shape so far: a single `i64` comparison as the filter, one
//! `i64` sum, and as group-by any number of string columns or one `i64` column.

mod codegen;
mod groups;
mod jit;
mod key;
mod probing;

use std::ops::Range;

use crate::{
    Backend, BoundAgg, BoundPred, CmpOp, Column, Error, NumType, Plan, ResultSet, Table, Value,
};
use codegen::{FilteredSum, Grouping};
use key::Key;
use probing::ProbingSum;

/// The most array entries a query may use, as each query fills them all. A starting
/// point, not tuned: the number up to which `Vectorised` uses an array.
const MAX_ARRAY_ENTRIES: u128 = 4096;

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
        let [BoundAgg::Sum(sum, NumType::I64)] = aggs[..] else {
            return Err(unsupported("the only aggregate must be one i64 sum"));
        };

        let key = if keys.is_empty() {
            None
        } else {
            let Some(key) = Key::new(table, keys) else {
                return Err(unsupported("the group-by columns do not fit one number"));
            };
            Some(key)
        };
        let compile = |grouping| FilteredSum::compile(*op, *value, grouping, key.as_ref());
        let (filter, summed) = (i64s(table, *filter), i64s(table, sum));
        let row = |key: &Key, number, sum| {
            let mut row = key.values(number);
            row.push(Value::I64(sum));
            row
        };
        let rows: Option<Vec<Vec<Value>>> = match &key {
            None => compile(Grouping::None)?.run(filter, summed).map(|groups| {
                let passed = groups.iter().filter(|group| group.passed != 0);
                passed.map(|group| vec![Value::I64(group.sum)]).collect()
            }),
            Some(key) if key.combinations().is_some_and(|n| n <= MAX_ARRAY_ENTRIES) => {
                let grouping = if mostly_stays_in_group(key) {
                    Grouping::CurrentInRegisters
                } else {
                    Grouping::InMemory
                };
                compile(grouping)?.run(filter, summed).map(|groups| {
                    let passed = (0..).zip(&groups).filter(|(_, group)| group.passed != 0);
                    passed.map(|(number, group)| row(key, number, group.sum)).collect()
                })
            }
            Some(key) => {
                let groups = if seldom_switches(filter, *op, *value, key) {
                    compile(Grouping::HashTable)?.run_hashed(filter, summed)
                } else {
                    ProbingSum::compile(*op, *value, key)?.run(filter, summed)
                };
                groups.map(|groups| {
                    groups.passed().map(|(number, sum)| row(key, number, sum)).collect()
                })
            }
        };
        let rows = rows.ok_or_else(|| Error::Overflow(format!("sum({})", table.name(sum))))?;
        Ok(ResultSet::new(output.clone(), keys.len(), rows))
    }
}

/// Whether at most a fifth of neighbouring rows differ in group, judged from a
/// sample of 4096 pairs. The two loops take equally long at about that share; where
/// exactly depends on how predictable the changes are.
fn mostly_stays_in_group(key: &Key) -> bool {
    let (mut pairs, mut changes) = (0, 0);
    for mut stretch in stretches(key.rows()) {
        let Some(mut current) = stretch.next().map(|row| key.at(row)) else { continue };
        pairs += stretch.len();
        for number in stretch.map(|row| key.at(row)) {
            changes += usize::from(number != current);
            current = number;
        }
    }
    changes * 5 <= pairs
}

/// Whether `FilteredSum` would call the hash table for at most 12% of rows, judged from
/// a sample of 4160: those that pass with another key than the last one that passed.
/// The two loops take equally long at 5 to 10% with 16 groups and at 11 to 17% with
/// 4096. With a million `FilteredSum` is as fast or faster whatever the share, which
/// this does not see.
fn seldom_switches(filter: &[i64], op: CmpOp, literal: i64, key: &Key) -> bool {
    let passes = |value: i64| match op {
        CmpOp::Eq => value == literal,
        CmpOp::Ne => value != literal,
        CmpOp::Lt => value < literal,
        CmpOp::Le => value <= literal,
        CmpOp::Gt => value > literal,
        CmpOp::Ge => value >= literal,
    };
    let (mut rows, mut switches) = (0, 0);
    for mut stretch in stretches(filter.len()) {
        rows += stretch.len();
        let Some(mut current) = stretch.next().map(|row| key.at(row)) else { continue };
        for row in stretch.filter(|&row| passes(filter[row])) {
            let number = key.at(row);
            switches += usize::from(number != current);
            current = number;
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
