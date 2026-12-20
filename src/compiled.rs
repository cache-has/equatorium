//! The compiled backend: each query becomes one machine-code loop, with the
//! comparison, the aggregates and the columns of the key fixed in the instructions
//! (Neumann: "Efficiently Compiling Efficient Query Plans for Modern Hardware", VLDB
//! 2011). Without a group-by the results stay in registers from row to row. The groups
//! are in an array that the dictionary codes index, or in a hash table if the key has an
//! integer or there are too many possible combinations of strings. Where neighbouring
//! rows mostly share a group, another loop keeps the current group in registers too.
//!
//! It covers any filter and group-by, with counts and the sums, minima and maxima of
//! `i64` columns.

mod aggregates;
mod codegen;
mod columns;
mod filter;
mod groups;
mod jit;
mod key;
mod probing;
mod row;

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::ops::Range;

use crate::{Backend, Error, Plan, ResultSet, Table};
use codegen::{Grouping, RegisterLoop};
use filter::passes;
use groups::COUNT;
use key::{Key, Layout};
use probing::ProbingLoop;
use row::Row;
pub use row::RowShape;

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

/// Generated code, kept for later plans that need the same.
#[derive(Default)]
pub struct Codes {
    in_registers: HashMap<(Grouping, Option<Layout>, RowShape), RegisterLoop>,
    probing: HashMap<(Layout, RowShape), ProbingLoop>,
}

/// When there is code for this many shapes, all of it is dropped. Few programs have so
/// many kinds of query, and one that has should not collect code for ever.
const MAX_CODES: usize = 256;

impl Codes {
    /// Compiles only what is not there yet.
    pub fn execute(&mut self, table: &Table, plan: &Plan) -> Result<ResultSet, Error> {
        let row = supported(plan)?;
        let group_words = row.shape.group_words();
        let key = (!plan.keys.is_empty()).then(|| Key::new(table, &plan.keys));
        // The key columns, and the count and states, of each group with a row that
        // passed.
        let (mut keys, mut groups) = (vec![], vec![]);
        let finished = match &key {
            None => {
                let code = self.in_registers(Grouping::None, None, &row.shape)?;
                code.run(table, &row, None).map(|group| {
                    if group[COUNT] != 0 {
                        groups = group;
                    }
                })
            }
            Some(key) if indexes_array(key) => {
                let grouping = if mostly_stays_in_group(key) {
                    Grouping::CurrentInRegisters
                } else {
                    Grouping::InMemory
                };
                let code = self.in_registers(grouping, Some(key.layout()), &row.shape)?;
                code.run(table, &row, Some(key)).map(|entries| {
                    keys.reserve(entries.len() / group_words * plan.keys.len());
                    groups.reserve(entries.len());
                    let entries = (0..).zip(entries.chunks_exact(group_words));
                    for (number, group) in entries.filter(|(_, group)| group[COUNT] != 0) {
                        key.push_columns(&[number], &mut keys);
                        groups.extend_from_slice(group);
                    }
                })
            }
            Some(key) => {
                let found = if seldom_switches(table, plan, key) {
                    let layout = Some(key.layout());
                    let code = self.in_registers(Grouping::HashTable, layout, &row.shape)?;
                    code.run_hashed(table, &row, key)
                } else {
                    self.probing(key.layout(), &row.shape)?.run(table, &row, key)
                };
                found.map(|found| {
                    for (group, words) in found.passed() {
                        key.push_columns(words, &mut keys);
                        groups.extend_from_slice(group);
                    }
                })
            }
        };
        finished.map_err(|state| {
            Error::Overflow(format!("sum({})", table.name(row.column_of(state))))
        })?;
        let count = groups.len() / group_words;
        Ok(ResultSet::from_groups(table, plan, count, &keys, |group, result| {
            result.extend(row.results(&groups[group * group_words..][..group_words]));
        }))
    }

    fn in_registers(
        &mut self,
        grouping: Grouping,
        layout: Option<Layout>,
        row: &RowShape,
    ) -> Result<&RegisterLoop, Error> {
        let shape = (grouping, layout, row.clone());
        if !self.in_registers.contains_key(&shape) {
            self.make_room();
        }
        Ok(match self.in_registers.entry(shape) {
            Entry::Occupied(code) => code.into_mut(),
            Entry::Vacant(place) => {
                let layout = place.key().1.clone();
                place.insert(RegisterLoop::compile(grouping, layout, row.clone())?)
            }
        })
    }

    fn probing(&mut self, layout: Layout, row: &RowShape) -> Result<&ProbingLoop, Error> {
        let shape = (layout, row.clone());
        if !self.probing.contains_key(&shape) {
            self.make_room();
        }
        Ok(match self.probing.entry(shape) {
            Entry::Occupied(code) => code.into_mut(),
            Entry::Vacant(place) => {
                let layout = place.key().0.clone();
                place.insert(ProbingLoop::compile(layout, row.clone())?)
            }
        })
    }

    /// For one more.
    fn make_room(&mut self) {
        if self.in_registers.len() + self.probing.len() >= MAX_CODES {
            *self = Self::default();
        }
    }
}

/// This backend covers any filter and group-by, with counts and the sums, minima and
/// maxima of `i64` columns, at most 64 of the last three.
pub fn supported(plan: &Plan) -> Result<Row, Error> {
    Row::of(plan).ok_or_else(|| {
        unsupported("an aggregate is an average or of a float column, or there are over 64")
    })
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

/// Whether `RegisterLoop` would call the hash table for at most 12% of rows, judged from
/// a sample of 4160: those that pass with another key than the last one that passed.
/// The two loops take equally long at 5 to 10% with 16 groups and at 11 to 17% with
/// 4096. With a million `RegisterLoop` is as fast or faster whatever the share, which
/// this does not see.
fn seldom_switches(table: &Table, plan: &Plan, key: &Key) -> bool {
    let (mut rows, mut switches) = (0, 0);
    for mut stretch in stretches(table.rows()) {
        rows += stretch.len();
        let Some(mut current) = stretch.next() else { continue };
        for row in stretch {
            if key.at(row).ne(key.at(current)) && passes(table, plan.filter.as_ref(), row) {
                switches += 1;
                current = row;
            }
        }
    }
    switches * 100 <= rows * 12
}

/// Whether the generated loop is likely to beat `Vectorised` once it has been compiled.
/// `groups` is how many an earlier run found, if there was one.
///
/// The loop does the same work for every row, `Vectorised` much less for one that fails,
/// so a certain share must pass. The numbers were fitted to timings of both backends on
/// about a thousand queries, `benches/grid.rs` among them.
pub fn beats_interpreting(table: &Table, plan: &Plan, groups: Option<usize>) -> bool {
    if supported(plan).is_err() {
        return false;
    }
    let rows = table.rows();
    let passing = || passing_share(table, plan);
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
fn passing_share(table: &Table, plan: &Plan) -> f64 {
    let (mut rows, mut passing) = (0, 0);
    for stretch in stretches(table.rows()) {
        rows += stretch.len();
        passing += stretch.filter(|&row| passes(table, plan.filter.as_ref(), row)).count();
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
