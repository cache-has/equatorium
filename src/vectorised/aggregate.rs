//! Grouping and aggregation. Each selected row is first given a group number;
//! each aggregate then runs its own loop over group numbers and values.

use std::borrow::Cow;

use super::expr::{self, Values};
use super::kernels::{Average, Fold, Gather, Reduce};
use super::{Batch, Groups, Selection};
use crate::plan::sum_is_safe;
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
    /// An integer sum that the table proves cannot overflow (`sum_is_safe`): added unchecked.
    SafeSum(Vec<i64>),
    F64(Vec<f64>),
    Avg(Vec<Average>),
}

impl<'a> Aggregation<'a> {
    pub(super) fn new(asterism: &Asterism, plan: &'a Plan) -> Self {
        let states = plan
            .aggs
            .iter()
            .map(|agg| match (agg, agg.ty()) {
                (BoundAgg::Avg(_), _) => States::Avg(Vec::new()),
                (BoundAgg::Sum(e), NumType::I64) if sum_is_safe(asterism, e) => {
                    States::SafeSum(Vec::new())
                }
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
        let grouped = !self.plan.keys.is_empty();
        let labels = &self.plan.output[self.plan.keys.len()..];
        let aggregates = self.states.iter_mut().zip(&self.plan.aggs).zip(&mut self.counts);
        for ((((states, agg), counts), label), nullable) in
            aggregates.zip(labels).zip(&self.nullable)
        {
            let update = |states, selected, group_of: &[usize]| {
                update(states, agg, label, batch, selected, grouped.then_some(group_of), n_groups)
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
                    DataType::I64 => selected.gather(batch.kernels.gather_i64, batch.i64s(col)),
                    DataType::Str => selected.gather(batch.kernels.gather_code, batch.codes(col)),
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
                    let n = counts.as_ref().map_or(v[group].values, |counts| counts[group]);
                    Cell::Average { sum: v[group].sum, values: n as i64 }
                }
                _ if counts.as_ref().is_some_and(|counts| counts[group] == 0) => {
                    Cell::Value(Value::Null)
                }
                States::I64(v) | States::SafeSum(v) => Cell::Value(Value::I64(v[group])),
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
    // Each selected row's group number; `None` without a group-by.
    group_of: Option<&[usize]>,
    n_groups: usize,
) -> Result<(), Error> {
    // A column's vector is the column itself, borrowed.
    fn gathered<T: Copy, U: Clone>(
        selected: &Selection,
        values: Values<T>,
        kernel: Gather<T, U>,
        as_u: impl Fn(T) -> U,
    ) -> Vec<U> {
        match values {
            Values::Scalar(v) => vec![as_u(v); selected.len()],
            Values::Vector(v) => selected.gather(kernel, &v),
        }
    }
    let k = batch.kernels;
    let i64s = |e| gathered(selected, expr::i64s(batch, e), k.gather_i64, |v| v);
    let f64s = |e| gathered(selected, expr::f64s(batch, e), k.gather_f64, |v| v);
    if let Some(group_of) = group_of {
        assert_eq!(group_of.len(), selected.len(), "a group for each selected row");
    }
    let n = selected.len() as u32;
    match (states, agg) {
        (States::I64(s), BoundAgg::Count) => {
            s.resize(n_groups, 0);
            match group_of {
                // SAFETY: `group_of` holds `n` group numbers, each below `n_groups`, as
                // `Groups` numbers them.
                Some(group_of) => unsafe { (k.count)(s.as_mut_ptr(), group_of.as_ptr(), n) },
                None if n > 0 => s[0] += i64::from(n),
                None => {}
            }
        }
        (States::I64(s), BoundAgg::Sum(e)) => {
            s.resize(n_groups, 0);
            let values = i64s(e);
            let done = match group_of {
                // SAFETY: as for the count; `values` holds one per group number, as
                // `gathered` packs one per selected row.
                Some(group_of) => unsafe {
                    (k.sum_i64)(s.as_mut_ptr(), group_of.as_ptr(), values.as_ptr(), n)
                },
                // SAFETY: one state, and `values` holds `n`, one per selected row.
                None if n > 0 => unsafe { (k.reduce_sum_i64)(&mut s[0], values.as_ptr(), n) },
                None => n,
            };
            if done < n {
                return Err(Error::Overflow(label.to_owned()));
            }
        }
        (States::SafeSum(s), BoundAgg::Sum(e)) => {
            let kernels = (k.sum_i64_wrapping, k.reduce_sum_i64_wrapping);
            fold(s, n_groups, 0, group_of, &i64s(e), kernels);
        }
        (States::I64(s), BoundAgg::Min(e)) => {
            let kernels = (k.min_i64, k.reduce_min_i64);
            fold(s, n_groups, i64::MAX, group_of, &i64s(e), kernels);
        }
        (States::I64(s), BoundAgg::Max(e)) => {
            let kernels = (k.max_i64, k.reduce_max_i64);
            fold(s, n_groups, i64::MIN, group_of, &i64s(e), kernels);
        }
        (States::F64(s), BoundAgg::Sum(e)) => {
            let kernels = (k.sum_f64, k.reduce_sum_f64);
            fold(s, n_groups, 0.0, group_of, &f64s(e), kernels);
        }
        (States::F64(s), BoundAgg::Min(e)) => {
            let kernels = (k.min_f64, k.reduce_min_f64);
            fold(s, n_groups, f64::INFINITY, group_of, &f64s(e), kernels);
        }
        (States::F64(s), BoundAgg::Max(e)) => {
            let kernels = (k.max_f64, k.reduce_max_f64);
            fold(s, n_groups, f64::NEG_INFINITY, group_of, &f64s(e), kernels);
        }
        (States::Avg(s), BoundAgg::Avg(e)) => {
            let values = match e.ty() {
                NumType::I64 => {
                    gathered(selected, expr::i64s(batch, e), k.gather_i64_f64, |v| v as f64)
                }
                NumType::F64 => f64s(e),
            };
            let init = Average { sum: 0.0, values: 0 };
            s.resize(n_groups, init);
            match group_of {
                // SAFETY: as `fold`'s.
                Some(group_of) => unsafe {
                    (k.average)(s.as_mut_ptr(), group_of.as_ptr(), values.as_ptr(), n)
                },
                None if n > 0 => {
                    // SAFETY: one state, and `values` holds `n`, one per selected row.
                    unsafe { (k.reduce_sum_f64)(&mut s[0].sum, values.as_ptr(), n) };
                    s[0].values += u64::from(n);
                }
                None => {}
            }
        }
        _ => unreachable!("states are built from the same aggregate list"),
    }
    Ok(())
}

/// Starts any new groups at `init`, then folds each row into its group: without a group-by,
/// into the one state, kept in a register through the call.
fn fold<S: Copy, T>(
    states: &mut Vec<S>,
    n_groups: usize,
    init: S,
    group_of: Option<&[usize]>,
    values: &[T],
    (each, one): (Fold<S, T>, Reduce<S, T>),
) {
    states.resize(n_groups, init);
    let n = values.len() as u32;
    match group_of {
        Some(group_of) => {
            assert_eq!(group_of.len(), values.len(), "a value for each selected row");
            // SAFETY: both hold `n`; every group number is below `n_groups`, as `Groups`
            // numbers them.
            unsafe { each(states.as_mut_ptr(), group_of.as_ptr(), values.as_ptr(), n) };
        }
        // SAFETY: one state, which a selected row made, and `values` holds `n`.
        None if n > 0 => unsafe { one(&mut states[0], values.as_ptr(), n) },
        None => {}
    }
}
