//! Arithmetic over a batch: one loop per operator and type over whole vectors, as
//! X100's map primitives (Boncz et al., CIDR 2005). Every row of the batch is computed,
//! also those an earlier comparison dropped: a dense loop, where computing only the
//! selected rows would first gather each input.

use std::borrow::Cow;

use super::Batch;
use super::kernels::{MapSV, MapVS, MapVV, arith, filled};
use crate::{ArithOp, BoundExpr};

/// An expression's value for every row of a batch.
pub(crate) enum Values<'a, T: Clone> {
    /// The same for every row: a literal, or arithmetic on literals only.
    Scalar(T),
    /// A column read in place, or computed.
    Vector(Cow<'a, [T]>),
}

pub(crate) fn i64s<'a>(batch: &Batch<'a>, expr: &BoundExpr) -> Values<'a, i64> {
    match expr {
        BoundExpr::ColumnI64(col) => Values::Vector(Cow::Borrowed(batch.i64s(*col))),
        BoundExpr::LiteralI64(v) => Values::Scalar(*v),
        // Wrapping: `bind` proved that none overflows, so there is nothing to check.
        BoundExpr::Arith { op, left, right, .. } => {
            let (a, b) = (i64s(batch, left), i64s(batch, right));
            let f = match op {
                ArithOp::Add => i64::wrapping_add,
                ArithOp::Sub => i64::wrapping_sub,
                ArithOp::Mul => i64::wrapping_mul,
                ArithOp::Div => unreachable!("bind makes every division a float one"),
            };
            let (k, i) = (batch.kernels, arith(*op));
            map(a, b, f, (k.map_vv_i64[i], k.map_vs_i64[i], k.map_sv_i64[i]))
        }
        _ => unreachable!("bind gave this expression the type I64"),
    }
}

pub(crate) fn f64s<'a>(batch: &Batch<'a>, expr: &BoundExpr) -> Values<'a, f64> {
    match expr {
        BoundExpr::ColumnF64(col) => Values::Vector(Cow::Borrowed(batch.f64s(*col))),
        BoundExpr::LiteralF64(v) => Values::Scalar(*v),
        BoundExpr::ToF64(inner) => match i64s(batch, inner) {
            Values::Scalar(v) => Values::Scalar(v as f64),
            Values::Vector(v) => {
                let to_f64 = batch.kernels.to_f64;
                // SAFETY: the conversion writes all `n` to the new buffer, reading as many,
                // `n` being the vector's length.
                Values::Vector(
                    unsafe { filled(v.len(), |out, n| to_f64(v.as_ptr(), n, out)) }.into(),
                )
            }
        },
        BoundExpr::Arith { op, left, right, .. } => {
            let (a, b) = (f64s(batch, left), f64s(batch, right));
            let f = match op {
                ArithOp::Add => |x, y| x + y,
                ArithOp::Sub => |x, y| x - y,
                ArithOp::Mul => |x, y| x * y,
                ArithOp::Div => |x: f64, y| x / y,
            };
            let (k, i) = (batch.kernels, arith(*op));
            map(a, b, f, (k.map_vv_f64[i], k.map_vs_f64[i], k.map_sv_f64[i]))
        }
        _ => unreachable!("bind gave this expression the type F64"),
    }
}

/// The operator's kernel for the placement of its operands; `f` for two scalars.
fn map<'a, T: Copy>(
    a: Values<'a, T>,
    b: Values<'a, T>,
    f: fn(T, T) -> T,
    (vv, vs, sv): (MapVV<T>, MapVS<T>, MapSV<T>),
) -> Values<'a, T> {
    use Values::{Scalar, Vector};
    // SAFETY, for each: `filled` asks that all `n` be written, which a map does; the map
    // asks that each vector hold `n`, which it does, `n` being its length (both the same,
    // checked for two vectors), and that the new buffer overlap neither.
    let vector = match (a, b) {
        (Scalar(x), Scalar(y)) => return Scalar(f(x, y)),
        (Scalar(x), Vector(b)) => unsafe { filled(b.len(), |out, n| sv(x, b.as_ptr(), n, out)) },
        (Vector(a), Scalar(y)) => unsafe { filled(a.len(), |out, n| vs(a.as_ptr(), y, n, out)) },
        (Vector(a), Vector(b)) => {
            assert_eq!(a.len(), b.len(), "both are a batch");
            unsafe { filled(a.len(), |out, n| vv(a.as_ptr(), b.as_ptr(), n, out)) }
        }
    };
    Vector(vector.into())
}
