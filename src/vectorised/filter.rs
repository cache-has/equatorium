//! Filters: each predicate node turns one selection into a smaller one.

use std::borrow::Cow;

use super::expr::{self, Values};
use super::kernels::{Gather, SelectLit, SelectPairs, cmp, filled};
use super::{Batch, Bits, Kernels};
use crate::{BoundPred, CmpOp, NumType};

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

    /// One past the last selected row: what a column must hold for the selection.
    fn end(&self) -> usize {
        match self {
            Selection::All(n) => *n as usize,
            Selection::Rows(rows) => rows.last().map_or(0, |&row| row as usize + 1),
        }
    }

    /// The selection as a kernel takes it: no list for all rows.
    fn raw(&self) -> (*const u32, u32) {
        match self {
            Selection::All(n) => (std::ptr::null(), *n),
            Selection::Rows(rows) => (rows.as_ptr(), rows.len() as u32),
        }
    }

    /// The rows a select kernel keeps.
    ///
    /// # Safety
    /// `kernel` is a select of `kernels.h`, given the selection and where to write, whose
    /// columns hold every selected row.
    unsafe fn kept(&self, kernel: impl FnOnce(*const u32, u32, *mut u32) -> u32) -> Selection {
        let (rows, n) = self.raw();
        let mut out = Vec::with_capacity(n as usize);
        let kept = kernel(rows, n, out.as_mut_ptr());
        // SAFETY: a select writes the rows it keeps first and returns their count.
        unsafe { out.set_len(kept as usize) };
        Selection::Rows(out)
    }

    /// For the rare filters with no kernel: writes every row and steps past only those
    /// kept, so there is no branch to mispredict (the predicated select of the X100 paper).
    pub(super) fn filter(&self, mut keep: impl FnMut(u32) -> bool) -> Selection {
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

    /// Whether each selected row has a value.
    pub(super) fn valid(&self, bits: Bits) -> Vec<bool> {
        match self {
            Selection::All(n) => (0..*n).map(|row| bits.get(row)).collect(),
            Selection::Rows(rows) => rows.iter().map(|&row| bits.get(row)).collect(),
        }
    }

    /// The selected values of one column, packed together.
    pub(super) fn gather<T, U>(&self, kernel: Gather<T, U>, values: &[T]) -> Vec<U> {
        assert!(self.end() <= values.len(), "a column holds every row of its batch");
        let (rows, n) = self.raw();
        // SAFETY: a gather writes all `n`; `values` holds every selected row, checked above.
        unsafe { filled(n as usize, |out, n| kernel(values.as_ptr(), rows, n, out)) }
    }

    /// The selected rows whose bit is set.
    fn valid_rows(&self, kernels: &Kernels, bits: Bits) -> Selection {
        assert!(bits.start + self.end() <= bits.words.len() * 64, "bits for every row");
        // SAFETY: `words` holds the bit of every selected row, checked above.
        unsafe {
            self.kept(|rows, n, out| {
                (kernels.select_valid)(bits.words.as_ptr(), bits.start, rows, n, out)
            })
        }
    }
}

/// The rows of `input` that pass `pred`. Type and operator are settled here,
/// once per node and batch. On a table with nulls, `pred` has its `Not`s moved onto
/// comparisons (`BoundPred::with_not_at_comparisons`), so that a row that is unknown is
/// one that does not pass, and a comparison or its negation sees only rows with values.
pub(super) fn select(batch: &Batch, pred: &BoundPred, input: &Selection) -> Selection {
    match pred {
        BoundPred::And(a, b) => select(batch, b, &select(batch, a, input)),
        BoundPred::Or(a, b) => union(select(batch, a, input), select(batch, b, input)),
        BoundPred::Not(a) => {
            let input = with_values(batch, a, input);
            without(&input, &select(batch, a, &input))
        }
        _ => compare_leaf(batch, pred, &with_values(batch, pred, input)),
    }
}

/// The rows of `input` where every column `pred` reads has a value.
fn with_values<'a>(batch: &Batch, pred: &BoundPred, input: &'a Selection) -> Cow<'a, Selection> {
    if !batch.any_nulls() {
        return Cow::Borrowed(input);
    }
    let mut columns = Vec::new();
    pred.columns(&mut columns);
    let mut rows = Cow::Borrowed(input);
    for col in columns {
        if let Some(bits) = batch.validity(col) {
            rows = Cow::Owned(rows.valid_rows(batch.kernels, bits));
        }
    }
    rows
}

fn compare_leaf(batch: &Batch, pred: &BoundPred, input: &Selection) -> Selection {
    let k = batch.kernels;
    match pred {
        BoundPred::CmpI64 { col, op, value } => {
            compare(k.select_i64[cmp(*op)], batch.i64s(*col), *value, input)
        }
        BoundPred::CmpF64 { col, op, value } => {
            compare(k.select_f64[cmp(*op)], batch.f64s(*col), *value, input)
        }
        BoundPred::CodeEq { col, code: Some(code), negated } => {
            let op = if *negated { CmpOp::Ne } else { CmpOp::Eq };
            compare(k.select_code[cmp(op)], batch.codes(*col), *code, input)
        }
        BoundPred::CodeEq { code: None, negated: true, .. } => input.clone(),
        BoundPred::CodeEq { code: None, negated: false, .. } => Selection::Rows(Vec::new()),
        BoundPred::Compare { left, op, right } => match left.ty() {
            NumType::I64 => {
                let (a, b) = (expr::i64s(batch, left), expr::i64s(batch, right));
                compare_values((&k.select_i64, &k.pairs_i64), a, *op, b, input)
            }
            NumType::F64 => {
                let (a, b) = (expr::f64s(batch, left), expr::f64s(batch, right));
                compare_values((&k.select_f64, &k.pairs_f64), a, *op, b, input)
            }
        },
        BoundPred::And(..) | BoundPred::Or(..) | BoundPred::Not(..) => {
            unreachable!("`select` handles the joins")
        }
    }
}

/// The rows of `input` where `values[row] op literal`, for the kernel of that operator.
fn compare<T: Copy>(
    kernel: SelectLit<T>,
    values: &[T],
    literal: T,
    input: &Selection,
) -> Selection {
    assert!(input.end() <= values.len(), "a column holds every row of its batch");
    // SAFETY: `values` holds every selected row, checked above.
    unsafe { input.kept(|rows, n, out| kernel(values.as_ptr(), literal, rows, n, out)) }
}

fn compare_values<T: PartialOrd + Copy>(
    (literal, pairs): (&[SelectLit<T>; 6], &[SelectPairs<T>; 6]),
    left: Values<T>,
    op: CmpOp,
    right: Values<T>,
    input: &Selection,
) -> Selection {
    match (left, right) {
        (Values::Vector(a), Values::Scalar(y)) => compare(literal[cmp(op)], &a, y, input),
        (Values::Scalar(x), Values::Vector(b)) => compare(literal[cmp(op.flipped())], &b, x, input),
        (Values::Vector(a), Values::Vector(b)) => {
            assert!(input.end() <= a.len().min(b.len()), "a vector holds every row of its batch");
            let kernel = pairs[cmp(op)];
            // SAFETY: both vectors hold every selected row, checked above.
            unsafe { input.kept(|rows, n, out| kernel(a.as_ptr(), b.as_ptr(), rows, n, out)) }
        }
        // Arithmetic on literals only: the same for every row.
        (Values::Scalar(x), Values::Scalar(y)) => {
            let holds = match op {
                CmpOp::Eq => x == y,
                CmpOp::Ne => x != y,
                CmpOp::Lt => x < y,
                CmpOp::Le => x <= y,
                CmpOp::Gt => x > y,
                CmpOp::Ge => x >= y,
            };
            if holds { input.clone() } else { Selection::Rows(Vec::new()) }
        }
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
