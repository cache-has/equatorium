//! Filters: each predicate node turns one selection into a smaller one.

use super::Batch;
use crate::{BoundPred, CmpOp};

/// The rows of a batch that are still wanted. `Rows` holds ascending, distinct
/// positions; `All` spares an unfiltered batch from listing every row.
#[derive(Clone)]
pub(super) enum Selection {
    All(u32),
    Rows(Vec<u32>),
}

impl Selection {
    pub(super) fn len(&self) -> usize {
        match self {
            Selection::All(n) => *n as usize,
            Selection::Rows(rows) => rows.len(),
        }
    }

    /// Writes every row and steps past only those kept, so there is no branch to
    /// mispredict (the predicated select of the X100 paper).
    fn filter(&self, mut keep: impl FnMut(u32) -> bool) -> Selection {
        let mut out = vec![0; self.len()];
        let mut kept = 0;
        let mut write = |row: u32| {
            out[kept] = row;
            kept += usize::from(keep(row));
        };
        match self {
            Selection::All(n) => (0..*n).for_each(&mut write),
            Selection::Rows(rows) => rows.iter().copied().for_each(&mut write),
        }
        out.truncate(kept);
        Selection::Rows(out)
    }

    /// The selected values of one column, packed together.
    pub(super) fn gather<T: Copy, U>(&self, values: &[T], convert: impl Fn(T) -> U) -> Vec<U> {
        match self {
            Selection::All(_) => values.iter().map(|&v| convert(v)).collect(),
            Selection::Rows(rows) => {
                rows.iter().map(|&row| convert(values[row as usize])).collect()
            }
        }
    }
}

/// The rows of `input` that pass `pred`. Type and operator are settled here,
/// once per node and batch.
pub(super) fn select(batch: &Batch, pred: &BoundPred, input: &Selection) -> Selection {
    match pred {
        BoundPred::CmpI64 { col, op, value } => compare(batch.i64s(*col), *op, *value, input),
        BoundPred::CmpF64 { col, op, value } => compare(batch.f64s(*col), *op, *value, input),
        BoundPred::CodeEq { col, code: Some(code), negated } => {
            let op = if *negated { CmpOp::Ne } else { CmpOp::Eq };
            compare(batch.codes(*col), op, *code, input)
        }
        BoundPred::CodeEq { code: None, negated: true, .. } => input.clone(),
        BoundPred::CodeEq { code: None, negated: false, .. } => Selection::Rows(Vec::new()),
        BoundPred::And(a, b) => select(batch, b, &select(batch, a, input)),
        BoundPred::Or(a, b) => union(select(batch, a, input), select(batch, b, input)),
        BoundPred::Not(a) => without(input, &select(batch, a, input)),
        BoundPred::Compare { .. } => unreachable!("`Vectorised::run` refuses arithmetic"),
    }
}

/// One loop is compiled per type and operator.
fn compare<T: PartialOrd + Copy>(
    values: &[T],
    op: CmpOp,
    literal: T,
    input: &Selection,
) -> Selection {
    match op {
        CmpOp::Eq => input.filter(|row| values[row as usize] == literal),
        CmpOp::Ne => input.filter(|row| values[row as usize] != literal),
        CmpOp::Lt => input.filter(|row| values[row as usize] < literal),
        CmpOp::Le => input.filter(|row| values[row as usize] <= literal),
        CmpOp::Gt => input.filter(|row| values[row as usize] > literal),
        CmpOp::Ge => input.filter(|row| values[row as usize] >= literal),
    }
}

/// Merges two selections made from the same input; a row in both appears once.
fn union(a: Selection, b: Selection) -> Selection {
    let (a, b) = match (a, b) {
        (Selection::Rows(a), Selection::Rows(b)) => (a, b),
        // `select` returns `All` only when its input was the whole batch.
        (all @ Selection::All(_), _) | (_, all) => return all,
    };
    let mut rows = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        let row = a[i].min(b[j]);
        i += usize::from(a[i] == row);
        j += usize::from(b[j] == row);
        rows.push(row);
    }
    rows.extend(&a[i..]);
    rows.extend(&b[j..]);
    Selection::Rows(rows)
}

/// `input` minus `removed`, which must be a subset of it.
fn without(input: &Selection, removed: &Selection) -> Selection {
    match removed {
        Selection::All(_) => Selection::Rows(Vec::new()),
        Selection::Rows(rows) => {
            let mut removed = rows.iter().copied().peekable();
            input.filter(|row| removed.next_if_eq(&row).is_none())
        }
    }
}
