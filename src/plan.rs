//! Binding: resolve names to column indices and settle every type question
//! once, so that no backend has to make a type decision per row.

use crate::{Aggregate, CmpOp, Column, DataType, Error, Literal, Pred, Query, Table};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NumType {
    I64,
    F64,
}

#[derive(Debug, Clone, PartialEq)]
pub enum BoundPred {
    CmpI64 {
        col: usize,
        op: CmpOp,
        value: i64,
    },
    CmpF64 {
        col: usize,
        op: CmpOp,
        value: f64,
    },
    /// `code` is `None` when the literal is not in the column's dictionary:
    /// the comparison is then constant and the text is never consulted.
    CodeEq {
        col: usize,
        code: Option<u32>,
        negated: bool,
    },
    And(Box<BoundPred>, Box<BoundPred>),
    Or(Box<BoundPred>, Box<BoundPred>),
    Not(Box<BoundPred>),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BoundAgg {
    Count,
    Sum(usize, NumType),
    Min(usize, NumType),
    Max(usize, NumType),
    Avg(usize, NumType),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    pub filter: Option<BoundPred>,
    /// Group-by columns, each `I64` or dictionary-encoded.
    pub keys: Vec<usize>,
    pub aggs: Vec<BoundAgg>,
    /// Output column names: keys first, then aggregates.
    pub output: Vec<String>,
}

pub fn bind(table: &Table, query: &Query) -> Result<Plan, Error> {
    let filter = query.filter.as_ref().map(|p| bind_pred(table, p)).transpose()?;

    let mut keys = Vec::with_capacity(query.group_by.len());
    let mut output = Vec::with_capacity(query.group_by.len() + query.aggregates.len());
    for name in &query.group_by {
        let col = table.index_of(name)?;
        if table.column(col).data_type() == DataType::F64 {
            return Err(Error::TypeMismatch(format!("cannot group by float column `{name}`")));
        }
        keys.push(col);
        output.push(name.clone());
    }

    let mut aggs = Vec::with_capacity(query.aggregates.len());
    for aggregate in &query.aggregates {
        let (bound, label) = match aggregate {
            Aggregate::Count => (BoundAgg::Count, "count".to_owned()),
            Aggregate::Sum(c) => {
                let (col, ty) = numeric(table, c, "sum")?;
                (BoundAgg::Sum(col, ty), format!("sum({c})"))
            }
            Aggregate::Min(c) => {
                let (col, ty) = numeric(table, c, "min")?;
                (BoundAgg::Min(col, ty), format!("min({c})"))
            }
            Aggregate::Max(c) => {
                let (col, ty) = numeric(table, c, "max")?;
                (BoundAgg::Max(col, ty), format!("max({c})"))
            }
            Aggregate::Avg(c) => {
                let (col, ty) = numeric(table, c, "avg")?;
                (BoundAgg::Avg(col, ty), format!("avg({c})"))
            }
        };
        aggs.push(bound);
        output.push(label);
    }

    Ok(Plan { filter, keys, aggs, output })
}

fn numeric(table: &Table, name: &str, func: &str) -> Result<(usize, NumType), Error> {
    let col = table.index_of(name)?;
    match table.column(col).data_type() {
        DataType::I64 => Ok((col, NumType::I64)),
        DataType::F64 => Ok((col, NumType::F64)),
        DataType::Str => Err(Error::TypeMismatch(format!("{func}() of string column `{name}`"))),
    }
}

fn bind_pred(table: &Table, pred: &Pred) -> Result<BoundPred, Error> {
    Ok(match pred {
        Pred::And(a, b) => {
            BoundPred::And(Box::new(bind_pred(table, a)?), Box::new(bind_pred(table, b)?))
        }
        Pred::Or(a, b) => {
            BoundPred::Or(Box::new(bind_pred(table, a)?), Box::new(bind_pred(table, b)?))
        }
        Pred::Not(a) => BoundPred::Not(Box::new(bind_pred(table, a)?)),
        Pred::Cmp { column, op, value } => {
            let col = table.index_of(column)?;
            match (table.column(col), value) {
                (Column::I64(_), Literal::I64(v)) => BoundPred::CmpI64 { col, op: *op, value: *v },
                (Column::F64(_), Literal::F64(v)) => BoundPred::CmpF64 { col, op: *op, value: *v },
                (Column::Dict(dict), Literal::Str(s)) => {
                    let negated = match op {
                        CmpOp::Eq => false,
                        CmpOp::Ne => true,
                        _ => {
                            return Err(Error::TypeMismatch(format!(
                                "string column `{column}` supports only == and !="
                            )));
                        }
                    };
                    BoundPred::CodeEq { col, code: dict.code_of(s), negated }
                }
                (c, v) => {
                    return Err(Error::TypeMismatch(format!(
                        "column `{column}` is {:?}, compared with {v:?}",
                        c.data_type()
                    )));
                }
            }
        }
    })
}
