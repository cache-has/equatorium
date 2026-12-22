//! Arithmetic over a batch: one loop per operator and type over whole vectors, as
//! X100's map primitives (Boncz et al., CIDR 2005). Every row of the batch is computed,
//! also those an earlier comparison dropped: a dense loop, where computing only the
//! selected rows would first gather each input.

use std::borrow::Cow;

use super::Batch;
use crate::{ArithOp, BoundExpr};

/// An expression's value for every row of a batch.
pub(super) enum Values<'a, T: Clone> {
    /// The same for every row: a literal, or arithmetic on literals only.
    Scalar(T),
    /// A column read in place, or computed.
    Vector(Cow<'a, [T]>),
}

pub(super) fn i64s<'a>(batch: &Batch<'a>, expr: &BoundExpr) -> Values<'a, i64> {
    match expr {
        BoundExpr::ColumnI64(col) => Values::Vector(Cow::Borrowed(batch.i64s(*col))),
        BoundExpr::LiteralI64(v) => Values::Scalar(*v),
        // Wrapping: `bind` proved that none overflows, so there is nothing to check.
        BoundExpr::Arith { op, left, right, .. } => {
            let (a, b) = (i64s(batch, left), i64s(batch, right));
            match op {
                ArithOp::Add => map(a, b, i64::wrapping_add),
                ArithOp::Sub => map(a, b, i64::wrapping_sub),
                ArithOp::Mul => map(a, b, i64::wrapping_mul),
                ArithOp::Div => unreachable!("bind makes every division a float one"),
            }
        }
        _ => unreachable!("bind gave this expression the type I64"),
    }
}

pub(super) fn f64s<'a>(batch: &Batch<'a>, expr: &BoundExpr) -> Values<'a, f64> {
    match expr {
        BoundExpr::ColumnF64(col) => Values::Vector(Cow::Borrowed(batch.f64s(*col))),
        BoundExpr::LiteralF64(v) => Values::Scalar(*v),
        BoundExpr::ToF64(inner) => match i64s(batch, inner) {
            Values::Scalar(v) => Values::Scalar(v as f64),
            Values::Vector(v) => Values::Vector(v.iter().map(|&x| x as f64).collect()),
        },
        BoundExpr::Arith { op, left, right, .. } => {
            let (a, b) = (f64s(batch, left), f64s(batch, right));
            match op {
                ArithOp::Add => map(a, b, |x, y| x + y),
                ArithOp::Sub => map(a, b, |x, y| x - y),
                ArithOp::Mul => map(a, b, |x, y| x * y),
                ArithOp::Div => map(a, b, |x, y| x / y),
            }
        }
        _ => unreachable!("bind gave this expression the type F64"),
    }
}

/// `f` on every row. Called with one closure per operator, so each is its own loop.
fn map<'a, T: Copy>(a: Values<'a, T>, b: Values<'a, T>, f: impl Fn(T, T) -> T) -> Values<'a, T> {
    use Values::{Scalar, Vector};
    match (a, b) {
        (Scalar(x), Scalar(y)) => Scalar(f(x, y)),
        (Scalar(x), Vector(b)) => Vector(b.iter().map(|&y| f(x, y)).collect()),
        (Vector(a), Scalar(y)) => Vector(a.iter().map(|&x| f(x, y)).collect()),
        (Vector(a), Vector(b)) => Vector(a.iter().zip(&*b).map(|(&x, &y)| f(x, y)).collect()),
    }
}
