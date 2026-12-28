//! Binding: resolve names to column indices and settle every type question
//! once, so that no backend has to make a type decision per row.

use crate::{
    Aggregate, ArithOp, Asterism, CmpOp, Column, DataType, Error, Expr, Literal, Pred, Query,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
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
    /// Two numbers of one type, at least one side computed. A column against a literal
    /// is always `CmpI64` or `CmpF64`.
    Compare {
        left: BoundExpr,
        op: CmpOp,
        right: BoundExpr,
    },
    And(Box<BoundPred>, Box<BoundPred>),
    Or(Box<BoundPred>, Box<BoundPred>),
    Not(Box<BoundPred>),
}

impl BoundPred {
    /// The same filter with every `Not` moved down onto a comparison, by De Morgan's laws,
    /// which hold in three-valued logic (Codd 1979) as in two. Then unknown never needs
    /// telling from false above a comparison: a comparison passes a row if every column
    /// it reads has a value there and it holds, a negated one if every column has a value
    /// and it does not. A negated comparison stays one under `Not`, so NaN is as before.
    pub(crate) fn with_not_at_comparisons(&self) -> BoundPred {
        fn push(pred: &BoundPred, negated: bool) -> BoundPred {
            let both = |a, b, join: fn(Box<BoundPred>, Box<BoundPred>) -> BoundPred| {
                join(Box::new(push(a, negated)), Box::new(push(b, negated)))
            };
            match (pred, negated) {
                (BoundPred::And(a, b), false) | (BoundPred::Or(a, b), true) => {
                    both(a, b, BoundPred::And)
                }
                (BoundPred::Or(a, b), false) | (BoundPred::And(a, b), true) => {
                    both(a, b, BoundPred::Or)
                }
                (BoundPred::Not(a), _) => push(a, !negated),
                (comparison, false) => comparison.clone(),
                (comparison, true) => BoundPred::Not(Box::new(comparison.clone())),
            }
        }
        push(self, false)
    }

    /// Every column the filter reads, once or more.
    pub(crate) fn columns(&self, columns: &mut Vec<usize>) {
        match self {
            BoundPred::CmpI64 { col, .. }
            | BoundPred::CmpF64 { col, .. }
            | BoundPred::CodeEq { col, .. } => columns.push(*col),
            BoundPred::Compare { left, right, .. } => {
                left.columns(columns);
                right.columns(columns);
            }
            BoundPred::And(a, b) | BoundPred::Or(a, b) => {
                a.columns(columns);
                b.columns(columns);
            }
            BoundPred::Not(a) => a.columns(columns),
        }
    }
}

impl BoundAgg {
    /// The value it aggregates; `Count` has none.
    pub fn measure(&self) -> Option<&BoundExpr> {
        match self {
            BoundAgg::Count => None,
            BoundAgg::Sum(e) | BoundAgg::Min(e) | BoundAgg::Max(e) | BoundAgg::Avg(e) => Some(e),
        }
    }

    /// The type of its result, but for an average, which is always a float.
    pub fn ty(&self) -> NumType {
        self.measure().map_or(NumType::I64, BoundExpr::ty)
    }
}

/// A number computed per row. Both operands of `Arith` have its type: `bind` writes
/// every conversion as `ToF64`, so no backend decides one. Integer operations cannot
/// overflow on the table the plan was bound against: `bind` proved it from the ranges
/// of the columns.
#[derive(Debug, Clone, PartialEq)]
pub enum BoundExpr {
    ColumnI64(usize),
    ColumnF64(usize),
    LiteralI64(i64),
    LiteralF64(f64),
    Arith { op: ArithOp, ty: NumType, left: Box<BoundExpr>, right: Box<BoundExpr> },
    ToF64(Box<BoundExpr>),
}

impl BoundExpr {
    /// The column, if the expression is one and nothing more.
    pub fn column(&self) -> Option<usize> {
        match *self {
            BoundExpr::ColumnI64(col) | BoundExpr::ColumnF64(col) => Some(col),
            _ => None,
        }
    }

    /// Every column it reads, once or more.
    pub fn columns(&self, columns: &mut Vec<usize>) {
        match self {
            BoundExpr::ColumnI64(col) | BoundExpr::ColumnF64(col) => columns.push(*col),
            BoundExpr::Arith { left, right, .. } => {
                left.columns(columns);
                right.columns(columns);
            }
            BoundExpr::ToF64(inner) => inner.columns(columns),
            BoundExpr::LiteralI64(_) | BoundExpr::LiteralF64(_) => {}
        }
    }

    pub fn ty(&self) -> NumType {
        match self {
            BoundExpr::ColumnI64(_) | BoundExpr::LiteralI64(_) => NumType::I64,
            BoundExpr::ColumnF64(_) | BoundExpr::LiteralF64(_) | BoundExpr::ToF64(_) => {
                NumType::F64
            }
            BoundExpr::Arith { ty, .. } => *ty,
        }
    }
}

/// An aggregate of a bound expression, whose type is its own. Integer operations in it
/// cannot overflow on the rows with values, as in a filter; a sum over rows still can,
/// and is checked while running.
#[derive(Debug, Clone, PartialEq)]
pub enum BoundAgg {
    Count,
    Sum(BoundExpr),
    Min(BoundExpr),
    Max(BoundExpr),
    Avg(BoundExpr),
}

/// Columns are numbered across the asterism, as [`Asterism::index_of`] gives them.
#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    pub filter: Option<BoundPred>,
    /// Group-by columns, each `I64` or dictionary-encoded.
    pub keys: Vec<usize>,
    pub aggs: Vec<BoundAgg>,
    /// Output column names: keys first, then aggregates.
    pub output: Vec<String>,
}

pub fn bind(table: &Asterism, query: &Query) -> Result<Plan, Error> {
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
        let (make, func, expr): (fn(BoundExpr) -> BoundAgg, _, _) = match aggregate {
            Aggregate::Count => {
                aggs.push(BoundAgg::Count);
                output.push("count".to_owned());
                continue;
            }
            Aggregate::Sum(e) => (BoundAgg::Sum, "sum", e),
            Aggregate::Min(e) => (BoundAgg::Min, "min", e),
            Aggregate::Max(e) => (BoundAgg::Max, "max", e),
            Aggregate::Avg(e) => (BoundAgg::Avg, "avg", e),
        };
        // The outermost parentheses of `Display` only repeat the call's.
        let text = expr.to_string();
        let text = match expr {
            Expr::Arith(..) => &text[1..text.len() - 1],
            _ => &text,
        };
        let label = format!("{func}({text})");
        let bound = match bind_expr(table, expr) {
            Ok((bound, _)) => bound,
            Err(Error::TypeMismatch(why)) => {
                return Err(Error::TypeMismatch(format!("{label}: {why}")));
            }
            Err(e) => return Err(e),
        };
        aggs.push(make(bound));
        output.push(label);
    }

    Ok(Plan { filter, keys, aggs, output })
}

fn bind_pred(table: &Asterism, pred: &Pred) -> Result<BoundPred, Error> {
    Ok(match pred {
        Pred::And(a, b) => {
            BoundPred::And(Box::new(bind_pred(table, a)?), Box::new(bind_pred(table, b)?))
        }
        Pred::Or(a, b) => {
            BoundPred::Or(Box::new(bind_pred(table, a)?), Box::new(bind_pred(table, b)?))
        }
        Pred::Not(a) => BoundPred::Not(Box::new(bind_pred(table, a)?)),
        Pred::Cmp { left, op, right } => bind_cmp(table, left, *op, right)?,
    })
}

fn bind_cmp(table: &Asterism, left: &Expr, op: CmpOp, right: &Expr) -> Result<BoundPred, Error> {
    if let (Expr::Column(name), Expr::Literal(Literal::Str(s)))
    | (Expr::Literal(Literal::Str(s)), Expr::Column(name)) = (left, right)
    {
        let col = table.index_of(name)?;
        let Column::Dict(dict) = table.column(col) else {
            return Err(Error::TypeMismatch(format!(
                "column `{name}` is {:?}, compared with {s:?}",
                table.column(col).data_type()
            )));
        };
        let negated = match op {
            CmpOp::Eq => false,
            CmpOp::Ne => true,
            _ => {
                return Err(Error::TypeMismatch(format!(
                    "string column `{name}` supports only == and !="
                )));
            }
        };
        return Ok(BoundPred::CodeEq { col, code: dict.code_of(s), negated });
    }

    let (mut left, _) = bind_expr(table, left)?;
    let (mut right, _) = bind_expr(table, right)?;
    if left.ty() != right.ty() {
        (left, right) = (to_f64(left), to_f64(right));
    }
    Ok(match (left, right) {
        (BoundExpr::ColumnI64(col), BoundExpr::LiteralI64(value)) => {
            BoundPred::CmpI64 { col, op, value }
        }
        (BoundExpr::LiteralI64(value), BoundExpr::ColumnI64(col)) => {
            BoundPred::CmpI64 { col, op: op.flipped(), value }
        }
        (BoundExpr::ColumnF64(col), BoundExpr::LiteralF64(value)) => {
            BoundPred::CmpF64 { col, op, value }
        }
        (BoundExpr::LiteralF64(value), BoundExpr::ColumnF64(col)) => {
            BoundPred::CmpF64 { col, op: op.flipped(), value }
        }
        (left, right) => BoundPred::Compare { left, op, right },
    })
}

/// A literal is converted here, once; anything else by a `ToF64` node per row. Rust's
/// `as` rounds to nearest, ties to even, as the backends' conversions must.
fn to_f64(expr: BoundExpr) -> BoundExpr {
    match expr {
        BoundExpr::LiteralI64(v) => BoundExpr::LiteralF64(v as f64),
        _ if expr.ty() == NumType::F64 => expr,
        _ => BoundExpr::ToF64(Box::new(expr)),
    }
}

/// The smallest and largest value of an integer operation on operands in these ranges, or
/// the range in `i128` if it leaves `i64`. The one rule `bind` and every run share.
fn arith_range(op: ArithOp, a: (i64, i64), b: (i64, i64)) -> Result<(i64, i64), (i128, i128)> {
    let [a0, a1, b0, b1] = [a.0, a.1, b.0, b.1].map(i128::from);
    let (min, max) = match op {
        ArithOp::Add => (a0 + b0, a1 + b1),
        ArithOp::Sub => (a0 - b1, a1 - b0),
        // Any corner can be either end once the signs differ.
        ArithOp::Mul => [a0 * b0, a0 * b1, a1 * b0, a1 * b1]
            .into_iter()
            .fold((i128::MAX, i128::MIN), |(min, max), p| (min.min(p), max.max(p))),
        ArithOp::Div => unreachable!("division is always in floats"),
    };
    match (i64::try_from(min), i64::try_from(max)) {
        (Ok(min), Ok(max)) => Ok((min, max)),
        _ => Err((min, max)),
    }
}

impl BoundExpr {
    /// On this asterism, the smallest and largest value of an integer expression: `None` for
    /// a float or with no rows; `Err` with the range of the first operation that could leave
    /// `i64`. `bind` proved there is none on the table it bound against; a plan can run on
    /// another, whose ranges may be wider.
    pub(crate) fn range(&self, asterism: &Asterism) -> Result<Option<(i64, i64)>, (i128, i128)> {
        Ok(match self {
            BoundExpr::ColumnI64(col) => asterism.range(*col).map(|r| (*r.start(), *r.end())),
            BoundExpr::LiteralI64(v) => Some((*v, *v)),
            BoundExpr::ColumnF64(_) | BoundExpr::LiteralF64(_) | BoundExpr::ToF64(_) => None,
            BoundExpr::Arith { ty: NumType::F64, .. } => None,
            BoundExpr::Arith { op, left, right, .. } => {
                match (left.range(asterism)?, right.range(asterism)?) {
                    (Some(a), Some(b)) => Some(arith_range(*op, a, b)?),
                    _ => None,
                }
            }
        })
    }
}

/// Whether a sum of `measure` over any of `asterism`'s rows stays within `i64`, so that it
/// needs no check: its value lies in `[lo, hi]`, so a partial sum of at most `rows` of them
/// lies within `rows * max(|lo|, |hi|)`. It rests on every backend adding nothing for a row
/// that fails or has no value: a computed measure's value on a null row (from its stored 0)
/// can lie outside `[lo, hi]`.
pub(crate) fn sum_is_safe(asterism: &Asterism, measure: &BoundExpr) -> bool {
    let Ok(Some((lo, hi))) = measure.range(asterism) else { return false };
    let largest = u128::from(lo.unsigned_abs().max(hi.unsigned_abs()));
    largest * asterism.rows() as u128 <= i64::MAX as u128
}

/// Whether every integer expression of `plan` stays within `i64` on `asterism`, as `bind`
/// proved for the table it bound against: backends that do not check each operation run
/// this once before running the plan on another.
pub(crate) fn check_ranges(plan: &Plan, asterism: &Asterism) -> Result<(), Error> {
    fn in_filter(
        pred: &BoundPred,
        check: &mut impl FnMut(&BoundExpr, &str) -> Result<(), Error>,
    ) -> Result<(), Error> {
        match pred {
            BoundPred::Compare { left, right, .. } => {
                check(left, "the filter")?;
                check(right, "the filter")
            }
            BoundPred::And(a, b) | BoundPred::Or(a, b) => {
                in_filter(a, check)?;
                in_filter(b, check)
            }
            BoundPred::Not(a) => in_filter(a, check),
            BoundPred::CmpI64 { .. } | BoundPred::CmpF64 { .. } | BoundPred::CodeEq { .. } => {
                Ok(())
            }
        }
    }
    let mut check = |expr: &BoundExpr, whose: &str| match expr.range(asterism) {
        Err((min, max)) => Err(Error::Overflow(format!(
            "an integer expression of {whose}, which on this table can range from {min} to {max}"
        ))),
        Ok(_) => Ok(()),
    };
    if let Some(filter) = &plan.filter {
        in_filter(filter, &mut check)?;
    }
    let labels = &plan.output[plan.keys.len()..];
    for (agg, label) in plan.aggs.iter().zip(labels) {
        if let Some(measure) = agg.measure() {
            check(measure, &format!("`{label}`"))?;
        }
    }
    Ok(())
}

/// Also, for an integer expression, the smallest and largest value it can take on this
/// table: `None` for a float, and for an integer if the table has no rows. Interval
/// arithmetic on the ranges `Table::new` keeps, so that no integer operation in any
/// backend can overflow and none has to check.
fn bind_expr(table: &Asterism, expr: &Expr) -> Result<(BoundExpr, Option<(i64, i64)>), Error> {
    Ok(match expr {
        Expr::Column(name) => {
            let col = table.index_of(name)?;
            match table.column(col) {
                Column::I64(_) => {
                    (BoundExpr::ColumnI64(col), table.range(col).map(|r| (*r.start(), *r.end())))
                }
                Column::F64(_) => (BoundExpr::ColumnF64(col), None),
                Column::Dict(_) => {
                    return Err(Error::TypeMismatch(format!(
                        "string column `{name}` where a number is needed"
                    )));
                }
            }
        }
        Expr::Literal(Literal::I64(v)) => (BoundExpr::LiteralI64(*v), Some((*v, *v))),
        Expr::Literal(Literal::F64(v)) => (BoundExpr::LiteralF64(*v), None),
        Expr::Literal(Literal::Str(s)) => {
            return Err(Error::TypeMismatch(format!("string {s:?} where a number is needed")));
        }
        Expr::Arith(op, a, b) => {
            let (a, a_range) = bind_expr(table, a)?;
            let (b, b_range) = bind_expr(table, b)?;
            if *op == ArithOp::Div || a.ty() == NumType::F64 || b.ty() == NumType::F64 {
                let (left, right) = (Box::new(to_f64(a)), Box::new(to_f64(b)));
                return Ok((BoundExpr::Arith { op: *op, ty: NumType::F64, left, right }, None));
            }
            let range = match a_range.zip(b_range).map(|(a, b)| arith_range(*op, a, b)) {
                Some(Err((min, max))) => {
                    return Err(Error::Overflow(format!(
                        "`{expr}`, which on this table can range from {min} to {max}"
                    )));
                }
                range => range.map(|r| r.expect("an error returned above")),
            };
            let (left, right) = (Box::new(a), Box::new(b));
            (BoundExpr::Arith { op: *op, ty: NumType::I64, left, right }, range)
        }
    })
}
