use std::cmp::Ordering;

use crate::{BoundAgg, Column, DictColumn, Error, NumType, Plan};

/// One cell of a result, built on demand by [`ResultSet::row`].
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    I64(i64),
    F64(f64),
    Str(String),
    Null,
}

/// A column of a result. A string key keeps its table's codes and shares its table's
/// dictionary, so a result costs no string per group. A null's slot holds 0, or code 0;
/// which cells are null the result says beside.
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
            (Values::I64(v), Value::Null) => v.push(0),
            (Values::F64(v), Value::Null) => v.push(0.0),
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
/// use equatorium::{Aggregate, Asterism, Backend, Column, DictColumn, Query, Reference, Table, Value, bind};
///
/// let table = Asterism::from(Table::new(vec![
///     ("fruit", Column::Dict(DictColumn::from_strs(["pear", "fig", "pear"])?)),
///     ("units", Column::I64(vec![3, 4, 5])),
/// ])?);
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
    /// For each column, `true` where a cell has a value; `None` if all have.
    valid: Vec<Option<Vec<bool>>>,
    // Kept apart from the columns: a query of no columns still has its one group.
    len: usize,
    /// For each aggregate that is an average, its sum and count of values for each group:
    /// what it must keep to be folded, being algebraic (Gray et al. 1997, section 5). Empty
    /// for a result built from rows.
    averages: Vec<Option<Average>>,
}

/// Of each group, the sum of an average's values and their count.
#[derive(Debug, Clone)]
pub(crate) struct Average {
    sums: Vec<f64>,
    counts: Vec<i64>,
}

/// One aggregate of a group, as a backend hands it over: an average as its sum and count
/// of values, which the result divides and keeps.
pub(crate) enum Cell {
    Value(Value),
    Average { sum: f64, values: i64 },
}

impl ResultSet {
    /// From rows of cells. Each column takes the type of its first cell that is not null.
    pub fn new(columns: Vec<String>, n_keys: usize, mut rows: Vec<Vec<Value>>) -> Self {
        rows.sort_by(|a, b| cmp_keys(&a[..n_keys], &b[..n_keys]));
        let len = rows.len();
        let width = rows.first().map_or(columns.len(), Vec::len);
        let cells = |column: usize| rows.iter().map(move |row| &row[column]);
        let one_type = || -> ! { unreachable!("a column of a result has one type") };
        let values = (0..width)
            .map(|column| match cells(column).find(|cell| !matches!(cell, Value::Null)) {
                Some(Value::Str(_)) => Values::Str(
                    DictColumn::from_strs(cells(column).map(|cell| match cell {
                        Value::Str(s) => s.as_str(),
                        Value::Null => "",
                        _ => one_type(),
                    }))
                    .expect("a result has fewer strings than a u32 counts"),
                ),
                Some(Value::F64(_)) => Values::F64(
                    cells(column)
                        .map(|cell| match cell {
                            Value::F64(x) => *x,
                            Value::Null => 0.0,
                            _ => one_type(),
                        })
                        .collect(),
                ),
                _ => Values::I64(
                    cells(column)
                        .map(|cell| match cell {
                            Value::I64(x) => *x,
                            Value::Null => 0,
                            _ => one_type(),
                        })
                        .collect(),
                ),
            })
            .collect();
        let valid = (0..width)
            .map(|column| {
                let valid: Vec<bool> =
                    cells(column).map(|cell| !matches!(cell, Value::Null)).collect();
                valid.contains(&false).then_some(valid)
            })
            .collect();
        Self { columns, n_keys, values, valid, len, averages: vec![] }
    }

    /// For groups whose keys are still numbers: `keys` has one per group-by column, group
    /// after group, a string as its code. Sorting them before any `Value` exists is
    /// cheaper than sorting the rows. `aggregates` gives those of a group, in plan order.
    /// `columns` has, for each group-by column, the column (for its strings) and the
    /// number its nulls take, if it has nulls.
    pub(crate) fn from_groups<I: IntoIterator<Item = Cell>>(
        columns: &[(&Column, Option<i64>)],
        plan: &Plan,
        groups: usize,
        keys: &[i64],
        aggregates: impl Fn(usize) -> I,
    ) -> Self {
        if plan.keys.is_empty() && groups == 0 {
            return Self::of_no_rows(plan.output.clone(), &plan.aggs);
        }
        let n_keys = plan.keys.len();
        let key = |group: usize| &keys[group * n_keys..][..n_keys];
        let nulls: Vec<Option<i64>> = columns.iter().map(|&(_, null)| null).collect();
        // A null after every value, whatever number stands for it.
        let rank =
            |group: usize| key(group).iter().zip(&nulls).map(|(&n, &null)| (Some(n) == null, n));
        let in_order = |a: usize, b: usize| rank(a).cmp(rank(b));
        // Beside each group is one number made of its first keys, as many as fit, each a digit
        // that counts from the smallest of its column, a null the digit after the largest.
        // Only a tie needs the keys themselves.
        let mut order: Vec<(u64, usize)> = (0..groups).map(|group| (0, group)).collect();
        if !(1..groups).all(|group| in_order(group - 1, group).is_lt()) {
            let mut combinations = 1_u128;
            for (column, &null) in nulls.iter().enumerate() {
                let numbers = || keys[column..].iter().step_by(n_keys);
                let (min, max) = (numbers().filter(|&&n| Some(n) != null))
                    .fold((i64::MAX, i64::MIN), |(min, max), &n| (min.min(n), max.max(n)));
                let present = if min <= max { u128::from(max.abs_diff(min)) + 1 } else { 0 };
                let values = present + u128::from(null.is_some());
                match combinations.checked_mul(values) {
                    Some(product) if product <= 1 << 64 => combinations = product,
                    _ => break,
                }
                for ((packed, _), &number) in order.iter_mut().zip(numbers()) {
                    let digit =
                        if Some(number) == null { present as u64 } else { number.abs_diff(min) };
                    // 2^64 values wrap to a factor of 0: only 0 was packed before them.
                    *packed = packed.wrapping_mul(values as u64).wrapping_add(digit);
                }
            }
            order.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| in_order(a.1, b.1)));
        }
        let mut valid: Vec<Option<Vec<bool>>> = vec![None; plan.output.len()];
        let mut values: Vec<Values> = columns
            .iter()
            .enumerate()
            .map(|(i, &(column, _))| {
                let null = nulls[i];
                if null.is_some() {
                    let nulls = order.iter().map(|&(_, group)| Some(key(group)[i]) != null);
                    valid[i] = Some(nulls.collect());
                }
                // A null's slot holds 0, which for a string is a code its dictionary has.
                let numbers = order
                    .iter()
                    .map(|&(_, group)| key(group)[i])
                    .map(|n| if Some(n) == null { 0 } else { n });
                match column {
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
        let mut averages: Vec<Option<Average>> = plan
            .aggs
            .iter()
            .map(|agg| {
                matches!(agg, BoundAgg::Avg(..)).then(|| Average {
                    sums: Vec::with_capacity(groups),
                    counts: Vec::with_capacity(groups),
                })
            })
            .collect();
        for (at, &(_, group)) in order.iter().enumerate() {
            let columns = values[n_keys..].iter_mut().zip(&mut valid[n_keys..]);
            for (((column, valid), average), cell) in
                columns.zip(&mut averages).zip(aggregates(group))
            {
                let value = match (cell, average) {
                    (Cell::Value(value), None) => value,
                    (cell, Some(average)) => {
                        let (sum, n) = match cell {
                            Cell::Average { sum, values } => (sum, values),
                            Cell::Value(_) => (0.0, 0),
                        };
                        average.sums.push(sum);
                        average.counts.push(n);
                        if n == 0 { Value::Null } else { Value::F64(sum / n as f64) }
                    }
                    (Cell::Average { .. }, None) => unreachable!("only an average is handed so"),
                };
                let null = value == Value::Null;
                if null || valid.is_some() {
                    valid.get_or_insert_with(|| vec![true; at]).push(!null);
                }
                column.push(value);
            }
        }
        Self { columns: plan.output.clone(), n_keys, values, valid, len: groups, averages }
    }

    /// A global aggregate over no rows is one row, as in SQL: a count of 0, the rest null.
    fn of_no_rows(columns: Vec<String>, aggs: &[BoundAgg]) -> Self {
        let none = |agg: &BoundAgg| match agg {
            BoundAgg::Count => Value::I64(0),
            _ => Value::Null,
        };
        let empty = |agg: &BoundAgg| {
            matches!(agg, BoundAgg::Avg(..)).then(|| Average { sums: vec![0.0], counts: vec![0] })
        };
        let averages = aggs.iter().map(empty).collect();
        Self { averages, ..Self::new(columns, 0, vec![aggs.iter().map(none).collect()]) }
    }

    /// The result grouped by `keys`, each a value and its validity for every group of this
    /// one (one of its key columns, or a column computed from one), computed from its
    /// groups: each aggregate of a run of groups that share those keys is folded as Gray et
    /// al. (1997, section 5) fold a sub-aggregate into its super-aggregate (`Iter_super`).
    /// `aggs` are this result's; an average folds from the sums and counts it keeps. A null
    /// cell, a group with no values, folds as nothing.
    pub(crate) fn fold(
        &self,
        columns: Vec<String>,
        keys: &[(&Values, Option<&[bool]>)],
        aggs: &[BoundAgg],
    ) -> Result<Self, Error> {
        if keys.is_empty() && self.len == 0 {
            return Ok(Self::of_no_rows(columns, aggs));
        }
        let in_order = |a: usize, b: usize| {
            let mut order = keys.iter().map(|&key| cmp_cells(key, a, b));
            order.find(|o| o.is_ne()).unwrap_or(Ordering::Equal)
        };
        let mut order: Vec<usize> = (0..self.len).collect();
        order.sort_by(|&a, &b| in_order(a, b));
        let mut runs: Vec<&[usize]> = vec![];
        let mut start = 0;
        for end in 1..=order.len() {
            if end == order.len() || in_order(order[end - 1], order[end]).is_ne() {
                runs.push(&order[start..end]);
                start = end;
            }
        }
        let mut values = Vec::with_capacity(columns.len());
        let mut valid = Vec::with_capacity(columns.len());
        for &(key, key_valid) in keys {
            let firsts = runs.iter().map(|run| run[0]);
            values.push(match key {
                Values::I64(v) => Values::I64(firsts.map(|g| v[g]).collect()),
                Values::Str(d) => Values::Str(d.sharing(firsts.map(|g| d.codes()[g]).collect())),
                Values::F64(_) => unreachable!("bind refuses a float key"),
            });
            let validity = key_valid.map(|v| runs.iter().map(|run| v[run[0]]));
            valid.push(validity.map(Iterator::collect).filter(|v: &Vec<bool>| v.contains(&false)));
        }
        let mut averages = Vec::with_capacity(aggs.len());
        for (j, agg) in aggs.iter().enumerate() {
            let column = self.n_keys + j;
            let cell_valid = |g: usize| !self.is_null(column, g);
            averages.push(None);
            let (folded, validity) = match (&self.values[column], agg) {
                (_, BoundAgg::Avg(..)) => {
                    let Average { sums, counts } = self.averages[j]
                        .as_ref()
                        .expect("every result the engine makes keeps its averages' sums");
                    let all = |_| true;
                    let add = |a: f64, b: f64| Some(a + b);
                    let (sums, _) =
                        fold_runs(sums, &runs, all, add).expect("floats do not overflow");
                    let (counts, _) = fold_runs(counts, &runs, all, i64::checked_add)
                        .expect("no more values than rows");
                    let mean = sums.iter().zip(&counts).map(|(&sum, &n)| sum / n as f64);
                    let validity: Vec<bool> = counts.iter().map(|&n| n > 0).collect();
                    let validity = validity.contains(&false).then_some(validity);
                    let mean = mean.zip(&counts).map(|(m, &n)| if n > 0 { m } else { 0.0 });
                    let mean = Values::F64(mean.collect());
                    averages[j] = Some(Average { sums, counts });
                    (mean, validity)
                }
                (Values::I64(v), _) => {
                    let combine: fn(i64, i64) -> Option<i64> = match agg {
                        BoundAgg::Min(..) => |a, b| Some(a.min(b)),
                        BoundAgg::Max(..) => |a, b| Some(a.max(b)),
                        _ => i64::checked_add,
                    };
                    let (folded, validity) =
                        fold_runs(v, &runs, cell_valid, combine).ok_or_else(|| {
                            Error::Overflow(format!("the fold of `{}`", self.columns[column]))
                        })?;
                    (Values::I64(folded), validity)
                }
                (Values::F64(v), BoundAgg::Sum(..) | BoundAgg::Min(..) | BoundAgg::Max(..)) => {
                    let combine: fn(f64, f64) -> f64 = match agg {
                        BoundAgg::Sum(..) => |a, b| a + b,
                        BoundAgg::Min(..) => f64::min,
                        _ => f64::max,
                    };
                    let folded = fold_runs(v, &runs, cell_valid, |a, b| Some(combine(a, b)));
                    let (folded, validity) = folded.expect("floats do not overflow");
                    (Values::F64(folded), validity)
                }
                _ => unreachable!("a count is an integer, and bind gives an aggregate a number"),
            };
            values.push(folded);
            valid.push(validity);
        }
        Ok(Self { columns, n_keys: keys.len(), values, valid, len: runs.len(), averages })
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

    /// For a column, `true` where its cell has a value; `None` if every cell has.
    pub fn validity(&self, column: usize) -> Option<&[bool]> {
        self.valid[column].as_deref()
    }

    fn is_null(&self, column: usize, row: usize) -> bool {
        self.valid[column].as_ref().is_some_and(|valid| !valid[row])
    }

    /// The cells of one group, built from the columns.
    pub fn row(&self, i: usize) -> Vec<Value> {
        let cell = |(c, column): (usize, &Values)| {
            if self.is_null(c, i) { Value::Null } else { column.get(i) }
        };
        self.values.iter().enumerate().map(cell).collect()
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
            && self.values.iter().zip(&other.values).enumerate().all(|(c, (a, b))| {
                (0..self.len).all(|row| match (self.is_null(c, row), other.is_null(c, row)) {
                    (false, false) => a.cell_eq(b, row, rel_tol),
                    (null, other_null) => null == other_null,
                })
            })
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
            // The group of a null key comes after every value.
            (Value::Null, Value::Null) => Ordering::Equal,
            (Value::Null, _) => Ordering::Greater,
            (_, Value::Null) => Ordering::Less,
            _ => unreachable!("group keys are I64 or Str, and a key column has one type"),
        };
        if ord != Ordering::Equal {
            return ord;
        }
    }
    Ordering::Equal
}

type Folded<T> = (Vec<T>, Option<Vec<bool>>);

/// A column of a result being built and its validity, `None` if every cell has a value.
pub(crate) type Built = (Values, Option<Vec<bool>>);

/// For each run of groups, `combine` over the cells that have a value, and the validity:
/// a run with no value holds 0 and is null. `None` if `combine` overflowed.
fn fold_runs<T: Copy + Default>(
    cells: &[T],
    runs: &[&[usize]],
    valid: impl Fn(usize) -> bool,
    combine: impl Fn(T, T) -> Option<T>,
) -> Option<Folded<T>> {
    let mut folded = Vec::with_capacity(runs.len());
    let mut validity = Vec::with_capacity(runs.len());
    for run in runs {
        let mut acc = None;
        for &g in run.iter().filter(|&&g| valid(g)) {
            acc = Some(match acc {
                None => cells[g],
                Some(a) => combine(a, cells[g])?,
            });
        }
        folded.push(acc.unwrap_or_default());
        validity.push(acc.is_some());
    }
    Some((folded, validity.contains(&false).then_some(validity)))
}

/// Of two groups, the order of their cells in a key column, a null last.
fn cmp_cells((values, valid): (&Values, Option<&[bool]>), a: usize, b: usize) -> Ordering {
    let null = |g: usize| valid.is_some_and(|valid| !valid[g]);
    match (null(a), null(b)) {
        (false, false) => match values {
            Values::I64(v) => v[a].cmp(&v[b]),
            Values::Str(d) => {
                let string = |g: usize| &d.values()[d.codes()[g] as usize];
                string(a).cmp(string(b))
            }
            Values::F64(_) => unreachable!("bind refuses a float key"),
        },
        (a_null, b_null) => a_null.cmp(&b_null),
    }
}
