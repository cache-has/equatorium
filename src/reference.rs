//! The oracle: one row at a time, one match per value, no cleverness.
//!
//! Its job is to be obviously correct, not fast. Every other backend is tested
//! by comparing its output to this one, so resist optimising it.

use std::collections::BTreeMap;

use crate::{
    Backend, BoundAgg, BoundPred, CmpOp, Column, Error, NumType, Plan, ResultSet, Table, Value,
};

pub struct Reference;

enum Acc {
    Count(i64),
    SumI64(i64),
    SumF64(f64),
    MinI64(i64),
    MinF64(f64),
    MaxI64(i64),
    MaxF64(f64),
    Avg { sum: f64, n: u64 },
}

impl Backend for Reference {
    fn name(&self) -> &'static str {
        "reference"
    }

    fn execute(&self, table: &Table, plan: &Plan) -> Result<ResultSet, Error> {
        let mut groups: BTreeMap<Vec<i64>, Vec<Acc>> = BTreeMap::new();

        for row in 0..table.rows() {
            if let Some(pred) = &plan.filter
                && !passes(table, pred, row)
            {
                continue;
            }
            let key: Vec<i64> = plan.keys.iter().map(|&col| key_part(table, col, row)).collect();
            let accs = groups.entry(key).or_insert_with(|| plan.aggs.iter().map(init).collect());
            for (acc, agg) in accs.iter_mut().zip(&plan.aggs) {
                update(table, acc, agg, row)?;
            }
        }

        let rows = groups
            .into_iter()
            .map(|(key, accs)| {
                let keys = plan.keys.iter().zip(key).map(|(&col, part)| match table.column(col) {
                    Column::Dict(d) => Value::Str(d.values()[part as usize].clone()),
                    _ => Value::I64(part),
                });
                keys.chain(accs.into_iter().map(finish)).collect()
            })
            .collect();

        Ok(ResultSet::new(plan.output.clone(), plan.keys.len(), rows))
    }
}

fn key_part(table: &Table, col: usize, row: usize) -> i64 {
    match table.column(col) {
        Column::I64(v) => v[row],
        Column::Dict(d) => i64::from(d.codes()[row]),
        Column::F64(_) => unreachable!("bind rejects float group keys"),
    }
}

fn i64_at(table: &Table, col: usize, row: usize) -> i64 {
    match table.column(col) {
        Column::I64(v) => v[row],
        _ => unreachable!("bind checked this column is I64"),
    }
}

fn f64_at(table: &Table, col: usize, row: usize) -> f64 {
    match table.column(col) {
        Column::F64(v) => v[row],
        _ => unreachable!("bind checked this column is F64"),
    }
}

fn num_at(table: &Table, col: usize, ty: NumType, row: usize) -> f64 {
    match ty {
        NumType::I64 => i64_at(table, col, row) as f64,
        NumType::F64 => f64_at(table, col, row),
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

fn passes(table: &Table, pred: &BoundPred, row: usize) -> bool {
    match pred {
        BoundPred::CmpI64 { col, op, value } => compare(*op, i64_at(table, *col, row), *value),
        BoundPred::CmpF64 { col, op, value } => compare(*op, f64_at(table, *col, row), *value),
        BoundPred::CodeEq { col, code, negated } => {
            let Column::Dict(d) = table.column(*col) else {
                unreachable!("bind checked this column is dictionary-encoded")
            };
            (Some(d.codes()[row]) == *code) != *negated
        }
        BoundPred::And(a, b) => passes(table, a, row) && passes(table, b, row),
        BoundPred::Or(a, b) => passes(table, a, row) || passes(table, b, row),
        BoundPred::Not(a) => !passes(table, a, row),
    }
}

fn init(agg: &BoundAgg) -> Acc {
    match agg {
        BoundAgg::Count => Acc::Count(0),
        BoundAgg::Sum(_, NumType::I64) => Acc::SumI64(0),
        BoundAgg::Sum(_, NumType::F64) => Acc::SumF64(0.0),
        BoundAgg::Min(_, NumType::I64) => Acc::MinI64(i64::MAX),
        BoundAgg::Min(_, NumType::F64) => Acc::MinF64(f64::INFINITY),
        BoundAgg::Max(_, NumType::I64) => Acc::MaxI64(i64::MIN),
        BoundAgg::Max(_, NumType::F64) => Acc::MaxF64(f64::NEG_INFINITY),
        BoundAgg::Avg(..) => Acc::Avg { sum: 0.0, n: 0 },
    }
}

fn update(table: &Table, acc: &mut Acc, agg: &BoundAgg, row: usize) -> Result<(), Error> {
    match (acc, agg) {
        (Acc::Count(n), BoundAgg::Count) => *n += 1,
        (Acc::SumI64(s), BoundAgg::Sum(col, _)) => {
            *s = s
                .checked_add(i64_at(table, *col, row))
                .ok_or_else(|| Error::Overflow(format!("sum({})", table.name(*col))))?;
        }
        (Acc::SumF64(s), BoundAgg::Sum(col, _)) => *s += f64_at(table, *col, row),
        (Acc::MinI64(m), BoundAgg::Min(col, _)) => *m = (*m).min(i64_at(table, *col, row)),
        (Acc::MinF64(m), BoundAgg::Min(col, _)) => *m = m.min(f64_at(table, *col, row)),
        (Acc::MaxI64(m), BoundAgg::Max(col, _)) => *m = (*m).max(i64_at(table, *col, row)),
        (Acc::MaxF64(m), BoundAgg::Max(col, _)) => *m = m.max(f64_at(table, *col, row)),
        (Acc::Avg { sum, n }, BoundAgg::Avg(col, ty)) => {
            *sum += num_at(table, *col, *ty, row);
            *n += 1;
        }
        _ => unreachable!("accumulators are built from the same aggregate list"),
    }
    Ok(())
}

fn finish(acc: Acc) -> Value {
    match acc {
        Acc::Count(n) => Value::I64(n),
        Acc::SumI64(v) | Acc::MinI64(v) | Acc::MaxI64(v) => Value::I64(v),
        Acc::SumF64(v) | Acc::MinF64(v) | Acc::MaxF64(v) => Value::F64(v),
        Acc::Avg { sum, n } => Value::F64(sum / n as f64),
    }
}
