use std::cmp::Ordering;

use crate::{Column, Plan, Table};

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    I64(i64),
    F64(f64),
    Str(String),
}

/// Rows are sorted by group key, so two backends that agree produce equal
/// result sets regardless of the order their hash tables iterate in.
#[derive(Debug, Clone, PartialEq)]
pub struct ResultSet {
    pub columns: Vec<String>,
    pub n_keys: usize,
    pub rows: Vec<Vec<Value>>,
}

impl ResultSet {
    pub fn new(columns: Vec<String>, n_keys: usize, mut rows: Vec<Vec<Value>>) -> Self {
        rows.sort_by(|a, b| cmp_keys(&a[..n_keys], &b[..n_keys]));
        Self { columns, n_keys, rows }
    }

    /// For groups whose keys are still numbers: `keys` has one per group-by column, group
    /// after group, a string as its code. Sorting them before any `Value` exists is
    /// cheaper than sorting the rows. `push_aggregates` adds those of a group to its row.
    pub(crate) fn from_groups(
        table: &Table,
        plan: &Plan,
        groups: usize,
        keys: &[i64],
        push_aggregates: impl Fn(usize, &mut Vec<Value>),
    ) -> Self {
        let n_keys = plan.keys.len();
        let key = |group: usize| &keys[group * n_keys..][..n_keys];
        // Beside each group is one number made of its first keys, as many as fit, each a digit
        // that counts from the smallest of its column. Only a tie needs the keys themselves.
        let mut order: Vec<(u64, usize)> = (0..groups).map(|group| (0, group)).collect();
        if !(1..groups).all(|group| key(group - 1) < key(group)) {
            let mut combinations = 1_u128;
            for column in 0..n_keys {
                let numbers = || keys[column..].iter().step_by(n_keys);
                let (min, max) =
                    numbers().fold((i64::MAX, i64::MIN), |(min, max), &n| (min.min(n), max.max(n)));
                let values = u128::from(max.abs_diff(min)) + 1;
                match combinations.checked_mul(values) {
                    Some(product) if product <= 1 << 64 => combinations = product,
                    _ => break,
                }
                for ((packed, _), &number) in order.iter_mut().zip(numbers()) {
                    // 2^64 values wrap to a factor of 0: only 0 was packed before them.
                    *packed = packed.wrapping_mul(values as u64).wrapping_add(number.abs_diff(min));
                }
            }
            order.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| key(a.1).cmp(key(b.1))));
        }
        let columns: Vec<&Column> = plan.keys.iter().map(|&col| table.column(col)).collect();
        let row = |(_, group)| {
            let mut row = Vec::with_capacity(plan.output.len());
            row.extend(columns.iter().zip(key(group)).map(|(column, &number)| match column {
                Column::Dict(d) => Value::Str(d.values()[number as usize].clone()),
                _ => Value::I64(number),
            }));
            push_aggregates(group, &mut row);
            row
        };
        Self { columns: plan.output.clone(), n_keys, rows: order.into_iter().map(row).collect() }
    }

    /// Equality with a relative tolerance on floats. All backends add them in the order of
    /// the rows, so they should not need it; one that adds in another order would.
    pub fn approx_eq(&self, other: &ResultSet, rel_tol: f64) -> bool {
        self.columns == other.columns
            && self.n_keys == other.n_keys
            && self.rows.len() == other.rows.len()
            && self.rows.iter().zip(&other.rows).all(|(a, b)| {
                a.len() == b.len()
                    && a.iter().zip(b).all(|(x, y)| match (x, y) {
                        (Value::F64(x), Value::F64(y)) => {
                            x == y || (x - y).abs() <= rel_tol * x.abs().max(y.abs())
                        }
                        _ => x == y,
                    })
            })
    }
}

fn cmp_keys(a: &[Value], b: &[Value]) -> Ordering {
    for (x, y) in a.iter().zip(b) {
        let ord = match (x, y) {
            (Value::I64(x), Value::I64(y)) => x.cmp(y),
            (Value::Str(x), Value::Str(y)) => x.cmp(y),
            _ => unreachable!("group keys are I64 or Str, and a key column has one type"),
        };
        if ord != Ordering::Equal {
            return ord;
        }
    }
    Ordering::Equal
}
