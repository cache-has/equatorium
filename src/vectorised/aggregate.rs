//! Grouping and aggregation. Each selected row is first given a group number;
//! each aggregate then runs its own loop over group numbers and values.

use std::borrow::Cow;

use super::expr::{self, Values};
use super::{Batch, Groups, Selection};
use crate::result::Cell;
use crate::{Asterism, BoundAgg, BoundExpr, DataType, Error, NumType, Plan, ResultSet, Value};

pub(super) struct Aggregation<'a> {
    plan: &'a Plan,
    groups: Groups,
    /// One entry per aggregate in the plan.
    states: Vec<States>,
    /// For an aggregate whose measure reads columns with nulls, how many values each group
    /// has had: with none, its result is null.
    counts: Vec<Option<Vec<u64>>>,
    /// Of each aggregate, the columns with nulls its measure reads: a row's value is null
    /// if any of them is.
    nullable: Vec<Vec<usize>>,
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
            .map(|agg| match (agg, agg.ty()) {
                (BoundAgg::Avg(_), _) => States::Avg(Vec::new()),
                (_, NumType::F64) => States::F64(Vec::new()),
                (_, NumType::I64) => States::I64(Vec::new()),
            })
            .collect();
        let nullable: Vec<Vec<usize>> = (plan.aggs.iter())
            .map(|agg| {
                let mut columns = vec![];
                if let Some(measure) = agg.measure() {
                    measure.columns(&mut columns);
                }
                columns.retain(|&col| asterism.has_nulls(col));
                columns.sort_unstable();
                columns.dedup();
                columns
            })
            .collect();
        let counts = nullable.iter().map(|cols| (!cols.is_empty()).then(Vec::new)).collect();
        let null_keys = plan.keys.iter().map(|&col| asterism.null_key(col)).collect();
        let groups = Groups::new(asterism, &plan.keys);
        Self { plan, groups, states, counts, nullable, null_keys }
    }

    // Inlined into the loop over batches, it made that loop 1 to 5% slower at a million
    // rows, with any number of groups.
    #[inline(never)]
    pub(super) fn consume(&mut self, batch: &Batch, selected: &Selection) -> Result<(), Error> {
        let group_of = self.assign_groups(batch, selected);
        let n_groups = self.groups.len();
        let labels = &self.plan.output[self.plan.keys.len()..];
        let aggregates = self.states.iter_mut().zip(&self.plan.aggs).zip(&mut self.counts);
        for ((((states, agg), counts), label), nullable) in
            aggregates.zip(labels).zip(&self.nullable)
        {
            let update = |states, selected, group_of: &[usize]| {
                update(states, agg, label, batch, selected, group_of, n_groups)
            };
            let Some(counts) = counts else {
                update(states, selected, &group_of)?;
                continue;
            };
            let bits: Vec<_> = nullable
                .iter()
                .map(|&col| batch.validity(col).expect("counts are for nulls"))
                .collect();
            let has_value = |row| bits.iter().all(|bits| bits.get(row));
            let mut valid = selected.valid(bits[0]);
            for &bits in &bits[1..] {
                for (valid, also) in valid.iter_mut().zip(selected.valid(bits)) {
                    *valid &= also;
                }
            }
            counts.resize(n_groups, 0);
            for (&group, &valid) in group_of.iter().zip(&valid) {
                counts[group] += u64::from(valid);
            }
            let of_a_column = agg.measure().and_then(BoundExpr::column).is_some();
            if of_a_column && matches!(agg, BoundAgg::Sum(_) | BoundAgg::Avg(_)) {
                // A null row holds 0, which adds nothing; an average divides by `counts`.
                update(states, selected, &group_of)?;
                continue;
            }
            // Skips nulls: only the selected rows with a value. An expression computed
            // from a null's 0 can be anything, so its sums are narrowed too.
            let rows = selected.filter(has_value);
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
    // A column's vector is the column itself, borrowed.
    fn gathered<T: Copy, U>(
        selected: &Selection,
        values: Values<T>,
        as_u: impl Fn(T) -> U,
    ) -> Vec<U> {
        match values {
            Values::Scalar(v) => (0..selected.len()).map(|_| as_u(v)).collect(),
            Values::Vector(v) => selected.gather(&v, as_u),
        }
    }
    let i64s = |e| gathered(selected, expr::i64s(batch, e), |v| v);
    let f64s = |e| gathered(selected, expr::f64s(batch, e), |v| v);
    match (states, agg) {
        (States::I64(s), BoundAgg::Count) => {
            s.resize(n_groups, 0);
            for &group in group_of {
                s[group] += 1;
            }
        }
        (States::I64(s), BoundAgg::Sum(e)) => {
            s.resize(n_groups, 0);
            for (&group, v) in group_of.iter().zip(i64s(e)) {
                s[group] =
                    s[group].checked_add(v).ok_or_else(|| Error::Overflow(label.to_owned()))?;
            }
        }
        (States::I64(s), BoundAgg::Min(e)) => {
            fold(s, n_groups, i64::MAX, group_of, i64s(e), |m, v| *m = (*m).min(v));
        }
        (States::I64(s), BoundAgg::Max(e)) => {
            fold(s, n_groups, i64::MIN, group_of, i64s(e), |m, v| *m = (*m).max(v));
        }
        (States::F64(s), BoundAgg::Sum(e)) => {
            fold(s, n_groups, 0.0, group_of, f64s(e), |sum, v| *sum += v);
        }
        (States::F64(s), BoundAgg::Min(e)) => {
            fold(s, n_groups, f64::INFINITY, group_of, f64s(e), |m, v| *m = m.min(v));
        }
        (States::F64(s), BoundAgg::Max(e)) => {
            fold(s, n_groups, f64::NEG_INFINITY, group_of, f64s(e), |m, v| *m = m.max(v));
        }
        (States::Avg(s), BoundAgg::Avg(e)) => {
            let values = match e.ty() {
                NumType::I64 => gathered(selected, expr::i64s(batch, e), |v| v as f64),
                NumType::F64 => f64s(e),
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
