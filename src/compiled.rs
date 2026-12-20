//! The compiled backend: each query becomes one machine-code loop, with the
//! comparison and the columns of the key fixed in the instructions (Neumann: "Efficiently
//! Compiling Efficient Query Plans for Modern Hardware", VLDB 2011). An ungrouped
//! sum stays in a register from row to row; grouped sums are in an array that the
//! dictionary codes index, or in a hash table if the key has an integer or there are too
//! many possible combinations of strings. Where neighbouring rows mostly share a group,
//! another loop keeps the current group's sum in a register too.
//!
//! It covers one shape so far: a single `i64` comparison as the filter, one
//! `i64` sum, and any number of string and `i64` columns as group-by.

mod codegen;
mod groups;
mod jit;
mod key;
mod probing;

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::ops::Range;

use crate::{
    Backend, BoundAgg, BoundPred, CmpOp, Column, Error, NumType, Plan, ResultSet, Table, Value,
};
use codegen::{FilteredSum, Grouping};
use key::{Key, Layout};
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
        Codes::default().execute(table, plan)
    }
}

/// Generated code, kept for later plans that need the same. It is never dropped: there
/// are only as many entries as operators, loops and key layouts in use.
#[derive(Default)]
pub struct Codes {
    filtered: HashMap<(CmpOp, Grouping, Option<Layout>), FilteredSum>,
    probing: HashMap<(CmpOp, Layout), ProbingSum>,
}

/// The plans this backend covers: one `i64` sum over the rows that pass one comparison.
struct Sum {
    filter: usize,
    op: CmpOp,
    literal: i64,
    summed: usize,
}

impl Sum {
    fn of(plan: &Plan) -> Result<Self, Error> {
        let Some(BoundPred::CmpI64 { col: filter, op, value: literal }) = plan.filter else {
            return Err(unsupported("the filter must be a single i64 comparison"));
        };
        let [BoundAgg::Sum(summed, NumType::I64)] = plan.aggs[..] else {
            return Err(unsupported("the only aggregate must be one i64 sum"));
        };
        Ok(Self { filter, op, literal, summed })
    }
}

impl Codes {
    /// Compiles only what is not there yet.
    pub fn execute(&mut self, table: &Table, plan: &Plan) -> Result<ResultSet, Error> {
        let Sum { filter, op, literal, summed } = Sum::of(plan)?;
        let key = (!plan.keys.is_empty()).then(|| Key::new(table, &plan.keys));
        let layout = key.as_ref().map(Key::layout);
        let (filter, sum) = (i64s(table, filter), i64s(table, summed));
        // The key and the sum of each group with a row that passed, or `None` if a sum
        // overflowed.
        let (mut numbers, mut sums) = (vec![], vec![]);
        let finished = match &key {
            None => {
                let code = self.filtered(op, Grouping::None, layout)?;
                code.run(filter, literal, sum, None).map(|groups| {
                    sums.extend(groups.iter().filter(|g| g.passed != 0).map(|g| g.sum));
                })
            }
            Some(key) if indexes_array(key) => {
                let grouping = if mostly_stays_in_group(key) {
                    Grouping::CurrentInRegisters
                } else {
                    Grouping::InMemory
                };
                let code = self.filtered(op, grouping, layout)?;
                code.run(filter, literal, sum, Some(key)).map(|groups| {
                    for (number, group) in (0..).zip(&groups).filter(|(_, g)| g.passed != 0) {
                        key.push_columns(&[number], &mut numbers);
                        sums.push(group.sum);
                    }
                })
            }
            Some(key) => {
                let groups = if seldom_switches(filter, op, literal, key) {
                    let code = self.filtered(op, Grouping::HashTable, layout)?;
                    code.run_hashed(filter, literal, sum, key)
                } else {
                    self.probing(op, key.layout())?.run(filter, literal, sum, key)
                };
                groups.map(|groups| {
                    for (words, sum) in groups.passed() {
                        key.push_columns(words, &mut numbers);
                        sums.push(sum);
                    }
                })
            }
        };
        finished.ok_or_else(|| Error::Overflow(format!("sum({})", table.name(summed))))?;
        Ok(ResultSet::from_groups(table, plan, sums.len(), &numbers, |group, row| {
            row.push(Value::I64(sums[group]));
        }))
    }

    fn filtered(
        &mut self,
        op: CmpOp,
        grouping: Grouping,
        layout: Option<Layout>,
    ) -> Result<&FilteredSum, Error> {
        Ok(match self.filtered.entry((op, grouping, layout)) {
            Entry::Occupied(code) => code.into_mut(),
            Entry::Vacant(place) => {
                let code = FilteredSum::compile(op, grouping, place.key().2.clone())?;
                place.insert(code)
            }
        })
    }

    fn probing(&mut self, op: CmpOp, layout: Layout) -> Result<&ProbingSum, Error> {
        Ok(match self.probing.entry((op, layout)) {
            Entry::Occupied(code) => code.into_mut(),
            Entry::Vacant(place) => {
                let code = ProbingSum::compile(op, place.key().1.clone())?;
                place.insert(code)
            }
        })
    }
}

/// Whether at most a fifth of neighbouring rows differ in group, judged from a
/// sample of 4096 pairs. The two loops take equally long at about that share; where
/// exactly depends on how predictable the changes are.
fn mostly_stays_in_group(key: &Key) -> bool {
    let (mut pairs, mut changes) = (0, 0);
    for mut stretch in stretches(key.rows()) {
        let Some(mut current) = stretch.next() else { continue };
        pairs += stretch.len();
        for row in stretch {
            changes += usize::from(key.at(row).ne(key.at(current)));
            current = row;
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
    let (mut rows, mut switches) = (0, 0);
    for mut stretch in stretches(filter.len()) {
        rows += stretch.len();
        let Some(mut current) = stretch.next() else { continue };
        for row in stretch.filter(|&row| passes(op, filter[row], literal)) {
            switches += usize::from(key.at(row).ne(key.at(current)));
            current = row;
        }
    }
    switches * 100 <= rows * 12
}

fn passes(op: CmpOp, value: i64, literal: i64) -> bool {
    match op {
        CmpOp::Eq => value == literal,
        CmpOp::Ne => value != literal,
        CmpOp::Lt => value < literal,
        CmpOp::Le => value <= literal,
        CmpOp::Gt => value > literal,
        CmpOp::Ge => value >= literal,
    }
}

/// Whether the generated loop is likely to beat `Vectorised` once it has been compiled.
/// `groups` is how many an earlier run found, if there was one.
///
/// The loop does the same work for every row, `Vectorised` much less for one that fails,
/// so a certain share must pass. The numbers were fitted to timings of both backends on
/// about a thousand queries, `benches/grid.rs` among them.
pub fn beats_interpreting(table: &Table, plan: &Plan, groups: Option<usize>) -> bool {
    let Ok(Sum { filter, op, literal, .. }) = Sum::of(plan) else { return false };
    let rows = table.rows();
    let passing = || passing_share(i64s(table, filter), op, literal);
    if plan.keys.is_empty() {
        passing() >= 0.05
    } else if indexes_array(&Key::new(table, &plan.keys)) {
        // The array is filled and read whatever the number of rows.
        rows >= 10_000 && passing() >= 0.12
    } else if let Some(groups) = groups {
        // What the loop gains per row must also pay for the groups, since adding one to
        // the hash table costs more than it does `Vectorised`.
        rows >= 20_000 && (passing() - 0.25) * rows as f64 >= 8.0 * groups as f64
    } else {
        false
    }
}

/// Of a sample of the rows.
fn passing_share(filter: &[i64], op: CmpOp, literal: i64) -> f64 {
    let (mut rows, mut passing) = (0, 0);
    for stretch in stretches(filter.len()) {
        rows += stretch.len();
        passing += stretch.filter(|&row| passes(op, filter[row], literal)).count();
    }
    passing as f64 / rows as f64
}

fn indexes_array(key: &Key) -> bool {
    key.combinations().is_some_and(|n| n <= MAX_ARRAY_ENTRIES)
}

/// The rows to sample: all of a small table, else stretches spread evenly.
fn stretches(rows: usize) -> impl Iterator<Item = Range<usize>> {
    let (count, length) =
        if rows <= STRETCHES * STRETCH_ROWS { (1, rows) } else { (STRETCHES, STRETCH_ROWS) };
    (0..count).map(move |i| {
        let start = i * (rows - length) / (count - 1).max(1);
        start..start + length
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
