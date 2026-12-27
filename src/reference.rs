//! The oracle: one row at a time, one match per value, no cleverness.
//!
//! Its job is to be obviously correct, not fast. Every other backend is tested
//! by comparing its output to this one, so resist optimising it.

use std::collections::{BTreeMap, HashMap};

use crate::asterism::KeyValue;
use crate::{
    ArithOp, Asterism, Backend, BoundAgg, BoundExpr, BoundPred, CmpOp, Column, Error, NumType,
    Plan, ResultSet, Table, Value,
};

pub struct Reference;

/// `n` counts the values seen, nulls skipped: with none, the result is null.
enum Acc {
    Count(i64),
    SumI64 { sum: i64, n: u64 },
    SumF64 { sum: f64, n: u64 },
    MinI64 { min: i64, n: u64 },
    MinF64 { min: f64, n: u64 },
    MaxI64 { max: i64, n: u64 },
    MaxF64 { max: f64, n: u64 },
    Avg { sum: f64, n: u64 },
}

impl Backend for Reference {
    fn name(&self) -> &'static str {
        "reference"
    }

    fn execute(&self, asterism: &Asterism, plan: &Plan) -> Result<ResultSet, Error> {
        let table = &Cells::new(asterism);
        let mut groups: BTreeMap<Vec<Option<i64>>, Vec<Acc>> = BTreeMap::new();

        for row in 0..asterism.fact().rows() {
            // Only a filter that is true passes a row; false and unknown do not.
            if let Some(pred) = &plan.filter
                && truth(table, pred, row)? != Some(true)
            {
                continue;
            }
            let key: Vec<Option<i64>> =
                plan.keys.iter().map(|&col| key_part(table, col, row)).collect();
            let accs = groups.entry(key).or_insert_with(|| plan.aggs.iter().map(init).collect());
            let labels = &plan.output[plan.keys.len()..];
            for ((acc, agg), label) in accs.iter_mut().zip(&plan.aggs).zip(labels) {
                update(table, acc, agg, label, row)?;
            }
        }

        // A global aggregate over no rows is one row, as in SQL: a count of 0, the rest null.
        if plan.keys.is_empty() && groups.is_empty() {
            groups.insert(vec![], plan.aggs.iter().map(init).collect());
        }
        let rows = groups
            .into_iter()
            .map(|(key, accs)| {
                let keys = plan.keys.iter().zip(key).map(|(&col, part)| {
                    match (part, asterism.column(col)) {
                        (None, _) => Value::Null,
                        (Some(code), Column::Dict(d)) => {
                            Value::Str(d.values()[code as usize].clone())
                        }
                        (Some(part), _) => Value::I64(part),
                    }
                });
                keys.chain(accs.into_iter().map(finish)).collect()
            })
            .collect();

        Ok(ResultSet::new(plan.output.clone(), plan.keys.len(), rows))
    }
}

/// Where a column's value for a fact row is. A dimension's row is found through a map of
/// its keys made per query, not through anything `Asterism` keeps, so that the join the
/// other backends read is checked here rather than trusted.
struct Cells<'a> {
    asterism: &'a Asterism,
    members: Vec<HashMap<KeyValue<'a>, usize>>,
}

impl<'a> Cells<'a> {
    fn new(asterism: &'a Asterism) -> Self {
        let members = asterism.dimensions().iter().map(|dimension| {
            let table = &dimension.table;
            (0..table.rows())
                .filter_map(|row| Some((KeyValue::at(table, dimension.key, row)?, row)))
                .collect()
        });
        Self { asterism, members: members.collect() }
    }

    /// The table, column and row that hold a column's value for a fact row: `None` if
    /// the column is a dimension's and the fact row has no member there.
    fn at(&self, col: usize, row: usize) -> Option<(&'a Table, usize, usize)> {
        match self.asterism.source(col) {
            (None, col) => Some((self.asterism.fact(), col, row)),
            (Some(d), col) => {
                let dimension = &self.asterism.dimensions()[d];
                let key = KeyValue::at(self.asterism.fact(), dimension.foreign_key, row)?;
                Some((&dimension.table, col, *self.members[d].get(&key)?))
            }
        }
    }
}

/// `None` for a null: all rows whose key is null form one group.
fn key_part(table: &Cells, col: usize, row: usize) -> Option<i64> {
    let (table, col, row) = table.at(col, row)?;
    if !table.is_valid(col, row) {
        return None;
    }
    Some(match table.column(col) {
        Column::I64(v) => v[row],
        Column::Dict(d) => i64::from(d.codes()[row]),
        Column::F64(_) => unreachable!("bind rejects float group keys"),
    })
}

/// `None` where the row has no value.
fn i64_at(table: &Cells, col: usize, row: usize) -> Option<i64> {
    let (table, col, row) = table.at(col, row)?;
    match table.column(col) {
        Column::I64(v) => table.is_valid(col, row).then(|| v[row]),
        _ => unreachable!("bind checked this column is I64"),
    }
}

fn f64_at(table: &Cells, col: usize, row: usize) -> Option<f64> {
    let (table, col, row) = table.at(col, row)?;
    match table.column(col) {
        Column::F64(v) => table.is_valid(col, row).then(|| v[row]),
        _ => unreachable!("bind checked this column is F64"),
    }
}

fn compare<T: PartialOrd>(op: CmpOp, a: T, b: T) -> bool {
    match op {
        CmpOp::Eq => a == b,
        CmpOp::Ne => a != b,
        CmpOp::Lt => a < b,
        CmpOp::Le => a <= b,
        CmpOp::Gt => a > b,
        CmpOp::Ge => a >= b,
    }
}

/// Three-valued (Codd 1979): `None` is unknown, which a comparison is when a value it
/// reads is null. The plan is evaluated as written, `Not` and all, so that the rewrite
/// the other backends run is checked here rather than trusted.
fn truth(table: &Cells, pred: &BoundPred, row: usize) -> Result<Option<bool>, Error> {
    Ok(match pred {
        BoundPred::CmpI64 { col, op, value } => {
            i64_at(table, *col, row).map(|v| compare(*op, v, *value))
        }
        BoundPred::CmpF64 { col, op, value } => {
            f64_at(table, *col, row).map(|v| compare(*op, v, *value))
        }
        BoundPred::CodeEq { col, code, negated } => {
            let Some((table, col, row)) = table.at(*col, row) else { return Ok(None) };
            let Column::Dict(d) = table.column(col) else {
                unreachable!("bind checked this column is dictionary-encoded")
            };
            table.is_valid(col, row).then(|| (Some(d.codes()[row]) == *code) != *negated)
        }
        BoundPred::Compare { left, op, right } => match left.ty() {
            NumType::I64 => {
                let (a, b) = (eval_i64(table, left, row)?, eval_i64(table, right, row)?);
                a.zip(b).map(|(a, b)| compare(*op, a, b))
            }
            NumType::F64 => {
                let (a, b) = (eval_f64(table, left, row)?, eval_f64(table, right, row)?);
                a.zip(b).map(|(a, b)| compare(*op, a, b))
            }
        },
        // Both sides, always, so that whether a row errors does not depend on their order.
        BoundPred::And(a, b) => match (truth(table, a, row)?, truth(table, b, row)?) {
            (Some(false), _) | (_, Some(false)) => Some(false),
            (Some(true), Some(true)) => Some(true),
            _ => None,
        },
        BoundPred::Or(a, b) => match (truth(table, a, row)?, truth(table, b, row)?) {
            (Some(true), _) | (_, Some(true)) => Some(true),
            (Some(false), Some(false)) => Some(false),
            _ => None,
        },
        BoundPred::Not(a) => truth(table, a, row)?.map(|a| !a),
    })
}

/// `None` if a column it reads is null. Checked, though `bind` proved that no operation
/// overflows on the rows with values: if that proof is wrong, this errors where the
/// other backends compute, and the harness sees them disagree.
fn eval_i64(table: &Cells, expr: &BoundExpr, row: usize) -> Result<Option<i64>, Error> {
    Ok(match expr {
        BoundExpr::ColumnI64(col) => i64_at(table, *col, row),
        BoundExpr::LiteralI64(v) => Some(*v),
        BoundExpr::Arith { op, left, right, .. } => {
            let (a, b) = (eval_i64(table, left, row)?, eval_i64(table, right, row)?);
            let Some((a, b)) = a.zip(b) else { return Ok(None) };
            let result = match op {
                ArithOp::Add => a.checked_add(b),
                ArithOp::Sub => a.checked_sub(b),
                ArithOp::Mul => a.checked_mul(b),
                ArithOp::Div => unreachable!("bind makes every division a float one"),
            };
            let overflow = || Error::Overflow(format!("arithmetic, row {row}"));
            Some(result.ok_or_else(overflow)?)
        }
        _ => unreachable!("bind gave this expression the type I64"),
    })
}

fn eval_f64(table: &Cells, expr: &BoundExpr, row: usize) -> Result<Option<f64>, Error> {
    Ok(match expr {
        BoundExpr::ColumnF64(col) => f64_at(table, *col, row),
        BoundExpr::LiteralF64(v) => Some(*v),
        BoundExpr::ToF64(inner) => eval_i64(table, inner, row)?.map(|v| v as f64),
        BoundExpr::Arith { op, left, right, .. } => {
            let (a, b) = (eval_f64(table, left, row)?, eval_f64(table, right, row)?);
            a.zip(b).map(|(a, b)| match op {
                ArithOp::Add => a + b,
                ArithOp::Sub => a - b,
                ArithOp::Mul => a * b,
                ArithOp::Div => a / b,
            })
        }
        _ => unreachable!("bind gave this expression the type F64"),
    })
}

fn init(agg: &BoundAgg) -> Acc {
    match (agg, agg.ty()) {
        (BoundAgg::Count, _) => Acc::Count(0),
        (BoundAgg::Sum(_), NumType::I64) => Acc::SumI64 { sum: 0, n: 0 },
        (BoundAgg::Sum(_), NumType::F64) => Acc::SumF64 { sum: 0.0, n: 0 },
        (BoundAgg::Min(_), NumType::I64) => Acc::MinI64 { min: i64::MAX, n: 0 },
        (BoundAgg::Min(_), NumType::F64) => Acc::MinF64 { min: f64::INFINITY, n: 0 },
        (BoundAgg::Max(_), NumType::I64) => Acc::MaxI64 { max: i64::MIN, n: 0 },
        (BoundAgg::Max(_), NumType::F64) => Acc::MaxF64 { max: f64::NEG_INFINITY, n: 0 },
        (BoundAgg::Avg(_), _) => Acc::Avg { sum: 0.0, n: 0 },
    }
}

/// A null value is skipped: it changes neither the state nor its count of values. A
/// value is null if any column its expression reads is.
fn update(
    table: &Cells,
    acc: &mut Acc,
    agg: &BoundAgg,
    label: &str,
    row: usize,
) -> Result<(), Error> {
    let i64_of = |e| eval_i64(table, e, row);
    let f64_of = |e| eval_f64(table, e, row);
    match (acc, agg) {
        (Acc::Count(n), BoundAgg::Count) => *n += 1,
        (Acc::SumI64 { sum, n }, BoundAgg::Sum(e)) => {
            if let Some(v) = i64_of(e)? {
                *sum = sum.checked_add(v).ok_or_else(|| Error::Overflow(label.to_owned()))?;
                *n += 1;
            }
        }
        (Acc::SumF64 { sum, n }, BoundAgg::Sum(e)) => {
            if let Some(v) = f64_of(e)? {
                *sum += v;
                *n += 1;
            }
        }
        (Acc::MinI64 { min, n }, BoundAgg::Min(e)) => {
            if let Some(v) = i64_of(e)? {
                *min = (*min).min(v);
                *n += 1;
            }
        }
        (Acc::MinF64 { min, n }, BoundAgg::Min(e)) => {
            if let Some(v) = f64_of(e)? {
                *min = min.min(v);
                *n += 1;
            }
        }
        (Acc::MaxI64 { max, n }, BoundAgg::Max(e)) => {
            if let Some(v) = i64_of(e)? {
                *max = (*max).max(v);
                *n += 1;
            }
        }
        (Acc::MaxF64 { max, n }, BoundAgg::Max(e)) => {
            if let Some(v) = f64_of(e)? {
                *max = max.max(v);
                *n += 1;
            }
        }
        (Acc::Avg { sum, n }, BoundAgg::Avg(e)) => {
            let value = match e.ty() {
                NumType::I64 => i64_of(e)?.map(|v| v as f64),
                NumType::F64 => f64_of(e)?,
            };
            if let Some(v) = value {
                *sum += v;
                *n += 1;
            }
        }
        _ => unreachable!("accumulators are built from the same aggregate list"),
    }
    Ok(())
}

fn finish(acc: Acc) -> Value {
    match acc {
        Acc::Count(n) => Value::I64(n),
        Acc::SumI64 { n: 0, .. }
        | Acc::SumF64 { n: 0, .. }
        | Acc::MinI64 { n: 0, .. }
        | Acc::MinF64 { n: 0, .. }
        | Acc::MaxI64 { n: 0, .. }
        | Acc::MaxF64 { n: 0, .. }
        | Acc::Avg { n: 0, .. } => Value::Null,
        Acc::SumI64 { sum: v, .. } | Acc::MinI64 { min: v, .. } | Acc::MaxI64 { max: v, .. } => {
            Value::I64(v)
        }
        Acc::SumF64 { sum: v, .. } | Acc::MinF64 { min: v, .. } | Acc::MaxF64 { max: v, .. } => {
            Value::F64(v)
        }
        Acc::Avg { sum, n } => Value::F64(sum / n as f64),
    }
}
