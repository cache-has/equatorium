//! Grouping and aggregation. Each selected row is first given a group number;
//! each aggregate then runs its own loop over group numbers and values.

use std::borrow::Cow;

use super::{Batch, Groups, Selection};
use crate::{BoundAgg, Column, Error, NumType, Plan, ResultSet, Table, Value};

pub(super) struct Aggregation<'a> {
    plan: &'a Plan,
    groups: Groups,
    /// One entry per aggregate in the plan.
    states: Vec<States>,
}

/// One aggregate's running values, indexed by group number.
enum States {
    I64(Vec<i64>),
    F64(Vec<f64>),
    Avg(Vec<(f64, u64)>),
}

impl<'a> Aggregation<'a> {
    pub(super) fn new(table: &Table, plan: &'a Plan) -> Self {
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
        Self { plan, groups: Groups::new(table, &plan.keys), states }
    }

    // Inlined into the loop over batches, it made that loop 1 to 5% slower at a million
    // rows, with any number of groups.
    #[inline(never)]
    pub(super) fn consume(&mut self, batch: &Batch, selected: &Selection) -> Result<(), Error> {
        let group_of = self.assign_groups(batch, selected);
        for (states, agg) in self.states.iter_mut().zip(&self.plan.aggs) {
            update(states, agg, batch, selected, &group_of, self.groups.len())?;
        }
        Ok(())
    }

    /// The group number of each selected row, adding groups not seen before.
    fn assign_groups(&mut self, batch: &Batch, selected: &Selection) -> Vec<usize> {
        let parts: Vec<Vec<i64>> = self
            .plan
            .keys
            .iter()
            .map(|&col| match batch.table.column(col) {
                Column::I64(_) => selected.gather(batch.i64s(col), |v| v),
                Column::Dict(_) => selected.gather(batch.codes(col), i64::from),
                Column::F64(_) => unreachable!("bind rejects float group keys"),
            })
            .collect();
        self.groups.assign(&parts, selected.len())
    }

    pub(super) fn finish(self, table: &Table) -> ResultSet {
        let Self { plan, groups, states } = self;
        // Groups are numbered as they are first seen; handed over in the order of their
        // keys, they need no sorting.
        let order = groups.in_key_order();
        let keys: Cow<[i64]> = match &order {
            Some(order) => order.iter().flat_map(|&group| groups.key(group)).copied().collect(),
            None => Cow::Borrowed(groups.keys()),
        };
        ResultSet::from_groups(table, plan, groups.len(), &keys, |i, row| {
            let group = order.as_ref().map_or(i, |order| order[i]);
            row.extend(states.iter().map(|states| match states {
                States::I64(v) => Value::I64(v[group]),
                States::F64(v) => Value::F64(v[group]),
                States::Avg(v) => Value::F64(v[group].0 / v[group].1 as f64),
            }));
        })
    }
}

fn update(
    states: &mut States,
    agg: &BoundAgg,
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
                s[group] = s[group]
                    .checked_add(v)
                    .ok_or_else(|| Error::Overflow(format!("sum({})", batch.table.name(col))))?;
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
