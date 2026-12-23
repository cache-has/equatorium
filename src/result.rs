use std::cmp::Ordering;

use crate::{BoundAgg, Column, DictColumn, NumType, Plan, Table};

/// One cell of a result, built on demand by [`ResultSet::row`].
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    I64(i64),
    F64(f64),
    Str(String),
}

/// A column of a result. A string key keeps its table's codes and shares its table's
/// dictionary, so a result costs no string per group.
#[derive(Debug, Clone)]
pub enum Values {
    I64(Vec<i64>),
    F64(Vec<f64>),
    Str(DictColumn),
}

impl Values {
    pub fn len(&self) -> usize {
        match self {
            Values::I64(v) => v.len(),
            Values::F64(v) => v.len(),
            Values::Str(d) => d.codes().len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn get(&self, row: usize) -> Value {
        match self {
            Values::I64(v) => Value::I64(v[row]),
            Values::F64(v) => Value::F64(v[row]),
            Values::Str(d) => Value::Str(d.values()[d.codes()[row] as usize].clone()),
        }
    }

    fn push(&mut self, value: Value) {
        match (self, value) {
            (Values::I64(v), Value::I64(x)) => v.push(x),
            (Values::F64(v), Value::F64(x)) => v.push(x),
            _ => unreachable!("bind gives every aggregate one numeric type"),
        }
    }

    /// Floats within `rel_tol` of each other are equal; strings are compared as strings, as
    /// two results may hold different dictionaries.
    fn cell_eq(&self, other: &Values, row: usize, rel_tol: f64) -> bool {
        match (self, other) {
            (Values::I64(a), Values::I64(b)) => a[row] == b[row],
            (Values::F64(a), Values::F64(b)) => {
                let (x, y) = (a[row], b[row]);
                x == y || (x - y).abs() <= rel_tol * x.abs().max(y.abs())
            }
            (Values::Str(a), Values::Str(b)) => {
                a.values()[a.codes()[row] as usize] == b.values()[b.codes()[row] as usize]
            }
            _ => false,
        }
    }
}

/// A vector for each column, keys first. Groups are sorted by key, so two backends that
/// agree produce equal result sets regardless of the order their hash tables iterate in.
///
/// ```
/// use equatorium::{Aggregate, Backend, Column, DictColumn, Query, Reference, Table, Value, bind};
///
/// let table = Table::new(vec![
///     ("fruit", Column::Dict(DictColumn::from_strs(["pear", "fig", "pear"])?)),
///     ("units", Column::I64(vec![3, 4, 5])),
/// ])?;
/// let query = Query::new().group_by("fruit").aggregate(Aggregate::Sum("units".into()));
/// let result = Reference.execute(&table, &bind(&table, &query)?)?;
/// drop(table);
/// assert_eq!(result.len(), 2);
/// assert_eq!(result.row(1), [Value::Str("pear".into()), Value::I64(8)]);
/// # Ok::<(), equatorium::Error>(())
/// ```
#[derive(Debug, Clone)]
pub struct ResultSet {
    pub columns: Vec<String>,
    pub n_keys: usize,
    values: Vec<Values>,
    // Kept apart from the columns: a query of no columns still has its one group.
    len: usize,
}

impl ResultSet {
    /// From rows of cells. Each column takes the type of its first row's cell.
    pub fn new(columns: Vec<String>, n_keys: usize, mut rows: Vec<Vec<Value>>) -> Self {
        rows.sort_by(|a, b| cmp_keys(&a[..n_keys], &b[..n_keys]));
        let len = rows.len();
        let values = (0..rows.first().map_or(columns.len(), Vec::len))
            .map(|column| {
                let cells = || rows.iter().map(move |row| &row[column]);
                match cells().next() {
                    Some(Value::Str(_)) => Values::Str(
                        DictColumn::from_strs(cells().map(|cell| match cell {
                            Value::Str(s) => s,
                            _ => unreachable!("a column of a result has one type"),
                        }))
                        .expect("a result has fewer strings than a u32 counts"),
                    ),
                    Some(Value::F64(_)) => Values::F64(
                        cells()
                            .map(|cell| match cell {
                                Value::F64(x) => *x,
                                _ => unreachable!("a column of a result has one type"),
                            })
                            .collect(),
                    ),
                    _ => Values::I64(
                        cells()
                            .map(|cell| match cell {
                                Value::I64(x) => *x,
                                _ => unreachable!("a column of a result has one type"),
                            })
                            .collect(),
                    ),
                }
            })
            .collect();
        Self { columns, n_keys, values, len }
    }

    /// For groups whose keys are still numbers: `keys` has one per group-by column, group
    /// after group, a string as its code. Sorting them before any `Value` exists is
    /// cheaper than sorting the rows. `aggregates` gives those of a group, in plan order.
    pub(crate) fn from_groups<I: IntoIterator<Item = Value>>(
        table: &Table,
        plan: &Plan,
        groups: usize,
        keys: &[i64],
        aggregates: impl Fn(usize) -> I,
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
        let mut values: Vec<Values> = plan
            .keys
            .iter()
            .enumerate()
            .map(|(i, &col)| {
                let numbers = order.iter().map(|&(_, group)| key(group)[i]);
                match table.column(col) {
                    Column::Dict(d) => {
                        Values::Str(d.sharing(numbers.map(|code| code as u32).collect()))
                    }
                    _ => Values::I64(numbers.collect()),
                }
            })
            .collect();
        values.extend(plan.aggs.iter().map(|agg| match agg {
            BoundAgg::Count
            | BoundAgg::Sum(_, NumType::I64)
            | BoundAgg::Min(_, NumType::I64)
            | BoundAgg::Max(_, NumType::I64) => Values::I64(Vec::with_capacity(groups)),
            _ => Values::F64(Vec::with_capacity(groups)),
        }));
        for &(_, group) in &order {
            for (column, value) in values[n_keys..].iter_mut().zip(aggregates(group)) {
                column.push(value);
            }
        }
        Self { columns: plan.output.clone(), n_keys, values, len: groups }
    }

    /// The number of groups.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// One vector for each column, in the order of `columns`.
    pub fn values(&self) -> &[Values] {
        &self.values
    }

    /// The cells of one group, built from the columns.
    pub fn row(&self, i: usize) -> Vec<Value> {
        self.values.iter().map(|column| column.get(i)).collect()
    }

    pub fn rows(&self) -> Vec<Vec<Value>> {
        (0..self.len).map(|i| self.row(i)).collect()
    }

    /// Equality with a relative tolerance on floats. All backends add them in the order of
    /// the rows, so they should not need it; one that adds in another order would.
    pub fn approx_eq(&self, other: &ResultSet, rel_tol: f64) -> bool {
        self.columns == other.columns
            && self.n_keys == other.n_keys
            && self.len == other.len
            && self.values.len() == other.values.len()
            && self
                .values
                .iter()
                .zip(&other.values)
                .all(|(a, b)| (0..self.len).all(|row| a.cell_eq(b, row, rel_tol)))
    }
}

/// Equal cells, whichever dictionaries the strings are in.
impl PartialEq for ResultSet {
    fn eq(&self, other: &Self) -> bool {
        self.approx_eq(other, 0.0)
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
