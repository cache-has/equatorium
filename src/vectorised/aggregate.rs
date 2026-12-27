//! Grouping and aggregation. Each selected row is first given a group number;
//! each aggregate then runs its own loop over group numbers and values.

use std::borrow::Cow;

use super::{Batch, Groups, Selection};
use crate::result::Cell;
use crate::{Asterism, BoundAgg, DataType, Error, NumType, Plan, ResultSet, Value};

pub(super) struct Aggregation<'a> {
    plan: &'a Plan,
    groups: Groups,
    /// One entry per aggregate in the plan.
    states: Vec<States>,
    /// For an aggregate of a column with nulls, how many values each group has had: with
    /// none, its result is null.
    counts: Vec<Option<Vec<u64>>>,
    /// Of each key column, the number its nulls take, if it has nulls.
    null_keys: Vec<Option<i64>>,
}

/// One aggregate's running values, indexed by group number.
enum States {
    I64(Vec<i64>),
    F64(Vec<f64>),
    Avg(Vec<(f64, u64)>),
}

impl<'a> Aggregation<'a> {
    pub(super) fn new(asterism: &Asterism, plan: &'a Plan) -> Self {
        let states = plan
            .aggs
            .iter()
            .map(|agg| match agg {
                BoundAgg::Avg(..) => States::Avg(Vec::new()),
                BoundAgg::Sum(_, NumType::F64)
                | BoundAgg::Min(_, NumType::F64)
                | BoundAgg::Max(_, NumType::F64) => States::F64(Vec::new()),
                _ => States::I64(Vec::new()),
            })
            .collect();
        let counts = (plan.aggs.iter())
            .map(|agg| agg.column().filter(|&col| asterism.has_nulls(col)).map(|_| Vec::new()))
            .collect();
        let null_keys = plan.keys.iter().map(|&col| asterism.null_key(col)).collect();
        Self { plan, groups: Groups::new(asterism, &plan.keys), states, counts, null_keys }
    }

    // Inlined into the loop over batches, it made that loop 1 to 5% slower at a million
    // rows, with any number of groups.
    #[inline(never)]
    pub(super) fn consume(&mut self, batch: &Batch, selected: &Selection) -> Result<(), Error> {
        let group_of = self.assign_groups(batch, selected);
        let n_groups = self.groups.len();
        let labels = &self.plan.output[self.plan.keys.len()..];
        let aggregates = self.states.iter_mut().zip(&self.plan.aggs).zip(&mut self.counts);
        for (((states, agg), counts), label) in aggregates.zip(labels) {
            let update = |states, selected, group_of: &[usize]| {
                update(states, agg, label, batch, selected, group_of, n_groups)
            };
            let Some(counts) = counts else {
                update(states, selected, &group_of)?;
                continue;
            };
            let col = agg.column().expect("only an aggregate of a column has counts");
            let bits = batch.validity(col).expect("counts are for nulls");
            let valid = selected.valid(bits);
            counts.resize(n_groups, 0);
            for (&group, &valid) in group_of.iter().zip(&valid) {
                counts[group] += u64::from(valid);
            }
            if matches!(agg, BoundAgg::Sum(..) | BoundAgg::Avg(..)) {
                // A null row holds 0, which adds nothing; an average divides by `counts`.
                update(states, selected, &group_of)?;
                continue;
            }
            // A minimum or maximum skips nulls: only the selected rows with a value.
            let rows = selected.filter(|row| bits.get(row));
            let groups: Vec<usize> =
                group_of.iter().zip(&valid).filter(|(_, valid)| **valid).map(|(&g, _)| g).collect();
            update(states, &rows, &groups)?;
        }
        Ok(())
    }

    /// The group number of each selected row, adding groups not seen before.
    fn assign_groups(&mut self, batch: &Batch, selected: &Selection) -> Vec<usize> {
        let parts: Vec<Vec<i64>> = self
            .plan
            .keys
            .iter()
            .enumerate()
            .map(|(i, &col)| {
                let mut parts = match batch.data_type(col) {
                    DataType::I64 => selected.gather(batch.i64s(col), |v| v),
                    DataType::Str => selected.gather(batch.codes(col), i64::from),
                    DataType::F64 => unreachable!("bind rejects float group keys"),
                };
                if let Some(bits) = batch.validity(col) {
                    let null = self.null_keys[i].expect("a column with nulls has one");
                    for (part, valid) in parts.iter_mut().zip(selected.valid(bits)) {
                        *part = if valid { *part } else { null };
                    }
                }
                parts
            })
            .collect();
        self.groups.assign(&parts, selected.len())
    }

    pub(super) fn finish(self, asterism: &Asterism) -> ResultSet {
        let Self { plan, groups, states, counts, .. } = self;
        // Groups are numbered as they are first seen; handed over in the order of their
        // keys, they need no sorting.
        let order = groups.in_key_order();
        let keys: Cow<[i64]> = match &order {
            Some(order) => order.iter().flat_map(|&group| groups.key(group)).copied().collect(),
            None => Cow::Borrowed(groups.keys()),
        };
        let columns: Vec<_> =
            plan.keys.iter().map(|&col| (asterism.column(col), asterism.null_key(col))).collect();
        ResultSet::from_groups(&columns, plan, groups.len(), &keys, |i| {
            let group = order.as_ref().map_or(i, |order| order[i]);
            states.iter().zip(&counts).map(move |(states, counts)| match states {
                // Its own count is of rows, nulls too, where there are any.
                States::Avg(v) => {
                    let n = counts.as_ref().map_or(v[group].1, |counts| counts[group]);
                    Cell::Average { sum: v[group].0, values: n as i64 }
                }
                _ if counts.as_ref().is_some_and(|counts| counts[group] == 0) => {
                    Cell::Value(Value::Null)
                }
                States::I64(v) => Cell::Value(Value::I64(v[group])),
                States::F64(v) => Cell::Value(Value::F64(v[group])),
            })
        })
    }
}

fn update(
    states: &mut States,
    agg: &BoundAgg,
    label: &str,
    batch: &Batch,
    selected: &Selection,
    group_of: &[usize],
    n_groups: usize,
) -> Result<(), Error> {
    let i64s = |col| selected.gather(batch.i64s(col), |v| v);
    let f64s = |col| selected.gather(batch.f64s(col), |v| v);
    match (states, *agg) {
        (States::I64(s), BoundAgg::Count) => {
            s.resize(n_groups, 0);
            for &group in group_of {
                s[group] += 1;
            }
        }
        (States::I64(s), BoundAgg::Sum(col, _)) => {
            s.resize(n_groups, 0);
            for (&group, v) in group_of.iter().zip(i64s(col)) {
                s[group] =
                    s[group].checked_add(v).ok_or_else(|| Error::Overflow(label.to_owned()))?;
            }
        }
        (States::I64(s), BoundAgg::Min(col, _)) => {
            fold(s, n_groups, i64::MAX, group_of, i64s(col), |m, v| *m = (*m).min(v));
        }
        (States::I64(s), BoundAgg::Max(col, _)) => {
            fold(s, n_groups, i64::MIN, group_of, i64s(col), |m, v| *m = (*m).max(v));
        }
        (States::F64(s), BoundAgg::Sum(col, _)) => {
            fold(s, n_groups, 0.0, group_of, f64s(col), |sum, v| *sum += v);
        }
        (States::F64(s), BoundAgg::Min(col, _)) => {
            fold(s, n_groups, f64::INFINITY, group_of, f64s(col), |m, v| *m = m.min(v));
        }
        (States::F64(s), BoundAgg::Max(col, _)) => {
            fold(s, n_groups, f64::NEG_INFINITY, group_of, f64s(col), |m, v| *m = m.max(v));
        }
        (States::Avg(s), BoundAgg::Avg(col, ty)) => {
            let values = match ty {
                NumType::I64 => selected.gather(batch.i64s(col), |v| v as f64),
                NumType::F64 => f64s(col),
            };
            fold(s, n_groups, (0.0, 0), group_of, values, |(sum, n), v| {
                *sum += v;
                *n += 1;
            });
        }
        _ => unreachable!("states are built from the same aggregate list"),
    }
    Ok(())
}

/// Starts any new groups at `init`, then applies `step` to each row's group.
fn fold<S: Copy, T>(
    states: &mut Vec<S>,
    n_groups: usize,
    init: S,
    group_of: &[usize],
    values: Vec<T>,
    step: impl Fn(&mut S, T),
) {
    states.resize(n_groups, init);
    for (&group, v) in group_of.iter().zip(values) {
        step(&mut states[group], v);
    }
}
