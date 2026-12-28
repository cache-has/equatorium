//! The filter of a plan as generated code evaluates it: all comparisons on every row,
//! their results joined without a branch, so that there is none to mispredict (the
//! predicated select of Boncz et al.: "MonetDB/X100", CIDR 2005).

use cranelift::codegen::ir;
use cranelift::prelude::*;

use std::ops::Range;

use super::columns::{Columns, Kind};
use crate::vectorised::{Batch, RUST, Values, f64s, gather, i64s};
use crate::{ArithOp, Asterism, BoundExpr, BoundPred, CmpOp, Column, NumType, Plan};

/// What generated code fixes about a filter: all but the literals and the table's columns.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Condition {
    /// There is no filter.
    Always,
    /// With the next of the literals, counted from left to right. The column is an index
    /// into the plan's `Columns`.
    Compare {
        kind: Kind,
        op: CmpOp,
        column: usize,
    },
    /// Two computed numbers of one type.
    Computed {
        op: CmpOp,
        ty: NumType,
        left: Expression,
        right: Expression,
    },
    And(Box<Condition>, Box<Condition>),
    Or(Box<Condition>, Box<Condition>),
    Not(Box<Condition>),
}

/// What generated code fixes about an expression: all but its literals.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Expression {
    /// An index into the plan's `Columns`.
    Column(usize),
    /// The next of the literals, as `Condition::Compare` takes them.
    Literal(NumType),
    Arith(ArithOp, NumType, Box<Expression>, Box<Expression>),
    ToF64(Box<Expression>),
}

impl Expression {
    pub fn of(expr: &BoundExpr, columns: &mut Columns, literals: &mut Vec<i64>) -> Self {
        match expr {
            BoundExpr::ColumnI64(col) => Expression::Column(columns.index_of(*col, Kind::I64)),
            BoundExpr::ColumnF64(col) => Expression::Column(columns.index_of(*col, Kind::F64)),
            BoundExpr::LiteralI64(v) => {
                literals.push(*v);
                Expression::Literal(NumType::I64)
            }
            BoundExpr::LiteralF64(v) => {
                literals.push(v.to_bits() as i64);
                Expression::Literal(NumType::F64)
            }
            BoundExpr::Arith { op, ty, left, right } => {
                let left = Self::of(left, columns, literals);
                let right = Self::of(right, columns, literals);
                Expression::Arith(*op, *ty, Box::new(left), Box::new(right))
            }
            BoundExpr::ToF64(inner) => {
                Expression::ToF64(Box::new(Self::of(inner, columns, literals)))
            }
        }
    }

    /// The columns it reads, once or more.
    pub fn columns(&self, columns: &mut Vec<usize>) {
        match self {
            Expression::Column(column) => columns.push(*column),
            Expression::Literal(_) => {}
            Expression::Arith(_, _, x, y) => {
                x.columns(columns);
                y.columns(columns);
            }
            Expression::ToF64(x) => x.columns(columns),
        }
    }

    pub fn has_literal(&self) -> bool {
        match self {
            Expression::Column(_) => false,
            Expression::Literal(_) => true,
            Expression::Arith(_, _, x, y) => x.has_literal() || y.has_literal(),
            Expression::ToF64(x) => x.has_literal(),
        }
    }

    pub fn emit_literals_after(
        &self,
        b: &mut FunctionBuilder,
        literals: ir::Value,
        loaded: &mut Vec<ir::Value>,
    ) {
        match self {
            Expression::Column(_) => {}
            Expression::Literal(ty) => {
                let ty = if *ty == NumType::F64 { types::F64 } else { types::I64 };
                let offset = (loaded.len() * size_of::<i64>()) as i32;
                loaded.push(b.ins().load(ty, MemFlagsData::trusted(), literals, offset));
            }
            Expression::Arith(_, _, x, y) => {
                x.emit_literals_after(b, literals, loaded);
                y.emit_literals_after(b, literals, loaded);
            }
            Expression::ToF64(x) => x.emit_literals_after(b, literals, loaded),
        }
    }

    /// Integer operations wrap: `bind` proved that none overflows on this table, on the
    /// rows with values.
    pub fn emit(
        &self,
        b: &mut FunctionBuilder,
        value_of: &mut impl FnMut(&mut FunctionBuilder, usize) -> ir::Value,
        literals: &mut impl Iterator<Item = ir::Value>,
    ) -> ir::Value {
        match self {
            Expression::Column(column) => value_of(b, *column),
            Expression::Literal(_) => {
                literals.next().expect("`emit_literals` loaded one per literal")
            }
            Expression::Arith(op, ty, x, y) => {
                let x = x.emit(b, value_of, literals);
                let y = y.emit(b, value_of, literals);
                match (ty, op) {
                    (NumType::I64, ArithOp::Add) => b.ins().iadd(x, y),
                    (NumType::I64, ArithOp::Sub) => b.ins().isub(x, y),
                    (NumType::I64, ArithOp::Mul) => b.ins().imul(x, y),
                    (NumType::I64, ArithOp::Div) => {
                        unreachable!("bind makes every division a float one")
                    }
                    (NumType::F64, ArithOp::Add) => b.ins().fadd(x, y),
                    (NumType::F64, ArithOp::Sub) => b.ins().fsub(x, y),
                    (NumType::F64, ArithOp::Mul) => b.ins().fmul(x, y),
                    (NumType::F64, ArithOp::Div) => b.ins().fdiv(x, y),
                }
            }
            // Rounds to nearest, ties to even, as `as` does in `bind` and the other backends.
            Expression::ToF64(x) => {
                let x = x.emit(b, value_of, literals);
                b.ins().fcvt_from_sint(types::F64, x)
            }
        }
    }
}

impl Condition {
    /// Also the literals, from left to right: a float as its bits, a string as its code.
    /// On a table with nulls, from the filter with its `Not`s on the comparisons
    /// (`BoundPred::with_not_at_comparisons`): a comparison, or its negation, then passes a
    /// row only if every column it reads has a value there.
    pub fn new(plan: &Plan, asterism: &Asterism, columns: &mut Columns) -> (Self, Vec<i64>) {
        let mut literals = vec![];
        let condition = match &plan.filter {
            None => Condition::Always,
            Some(pred) if asterism.any_nulls() => {
                Self::of(&pred.with_not_at_comparisons(), columns, &mut literals)
            }
            Some(pred) => Self::of(pred, columns, &mut literals),
        };
        (condition, literals)
    }

    /// The columns a comparison reads.
    fn compared(&self, columns: &mut Vec<usize>) {
        match self {
            Condition::Compare { column, .. } => columns.push(*column),
            Condition::Computed { left, right, .. } => {
                left.columns(columns);
                right.columns(columns);
            }
            _ => unreachable!("only a comparison is asked"),
        }
    }

    /// `holds` where every column the comparison reads has a value, else 0.
    fn where_valid(
        &self,
        b: &mut FunctionBuilder,
        holds: ir::Value,
        valid_of: &mut impl FnMut(&mut FunctionBuilder, usize) -> Option<ir::Value>,
    ) -> ir::Value {
        let mut columns = vec![];
        self.compared(&mut columns);
        columns.into_iter().fold(holds, |holds, column| match valid_of(b, column) {
            Some(valid) => b.ins().band(holds, valid),
            None => holds,
        })
    }

    fn of(pred: &BoundPred, columns: &mut Columns, literals: &mut Vec<i64>) -> Self {
        let mut compare = |kind, op, col, literal| {
            literals.push(literal);
            Condition::Compare { kind, op, column: columns.index_of(col, kind) }
        };
        match pred {
            BoundPred::CmpI64 { col, op, value } => compare(Kind::I64, *op, *col, *value),
            BoundPred::CmpF64 { col, op, value } => {
                compare(Kind::F64, *op, *col, value.to_bits() as i64)
            }
            BoundPred::CodeEq { col, code, negated } => {
                let op = if *negated { CmpOp::Ne } else { CmpOp::Eq };
                // Codes are compared as 64-bit numbers, where none is -1.
                compare(Kind::Code, op, *col, code.map_or(-1, i64::from))
            }
            BoundPred::And(a, b) => {
                let a = Self::of(a, columns, literals);
                Condition::And(Box::new(a), Box::new(Self::of(b, columns, literals)))
            }
            BoundPred::Or(a, b) => {
                let a = Self::of(a, columns, literals);
                Condition::Or(Box::new(a), Box::new(Self::of(b, columns, literals)))
            }
            BoundPred::Not(a) => Condition::Not(Box::new(Self::of(a, columns, literals))),
            BoundPred::Compare { left, op, right } => {
                let ty = left.ty();
                let left = Expression::of(left, columns, literals);
                let right = Expression::of(right, columns, literals);
                Condition::Computed { op: *op, ty, left, right }
            }
        }
    }

    /// Before the loop: loads the literals from the list at `literals`.
    pub fn emit_literals(&self, b: &mut FunctionBuilder, literals: ir::Value) -> Vec<ir::Value> {
        let mut loaded = vec![];
        self.emit_literals_after(b, literals, &mut loaded);
        loaded
    }

    fn emit_literals_after(
        &self,
        b: &mut FunctionBuilder,
        literals: ir::Value,
        loaded: &mut Vec<ir::Value>,
    ) {
        match self {
            Condition::Always => {}
            Condition::Compare { kind, .. } => {
                let ty = if *kind == Kind::F64 { types::F64 } else { types::I64 };
                let offset = (loaded.len() * size_of::<i64>()) as i32;
                loaded.push(b.ins().load(ty, MemFlagsData::trusted(), literals, offset));
            }
            Condition::And(x, y) | Condition::Or(x, y) => {
                x.emit_literals_after(b, literals, loaded);
                y.emit_literals_after(b, literals, loaded);
            }
            Condition::Not(x) => x.emit_literals_after(b, literals, loaded),
            Condition::Computed { left, right, .. } => {
                left.emit_literals_after(b, literals, loaded);
                right.emit_literals_after(b, literals, loaded);
            }
        }
    }

    /// 1 if the row passes, else 0, as an `i8`. `value_of` gives the value of a column,
    /// `valid_of` whether it has one, if it can be null.
    pub fn emit(
        &self,
        b: &mut FunctionBuilder,
        value_of: &mut impl FnMut(&mut FunctionBuilder, usize) -> ir::Value,
        valid_of: &mut impl FnMut(&mut FunctionBuilder, usize) -> Option<ir::Value>,
        literals: &mut impl Iterator<Item = ir::Value>,
    ) -> ir::Value {
        match self {
            Condition::Always => b.ins().iconst(types::I8, 1),
            Condition::Compare { .. } | Condition::Computed { .. } => {
                let holds = self.emit_comparison(b, value_of, literals);
                self.where_valid(b, holds, valid_of)
            }
            Condition::And(x, y) => {
                let [x, y] = [x, y].map(|side| side.emit(b, value_of, valid_of, literals));
                b.ins().band(x, y)
            }
            Condition::Or(x, y) => {
                let [x, y] = [x, y].map(|side| side.emit(b, value_of, valid_of, literals));
                b.ins().bor(x, y)
            }
            // A negated comparison passes where it has values and does not hold. Above a
            // join `Not` is only on a table without nulls (`Condition::new`).
            Condition::Not(x)
                if matches!(**x, Condition::Compare { .. } | Condition::Computed { .. }) =>
            {
                let holds = x.emit_comparison(b, value_of, literals);
                let fails = b.ins().bxor_imm_u(holds, 1);
                x.where_valid(b, fails, valid_of)
            }
            Condition::Not(x) => {
                let x = x.emit(b, value_of, valid_of, literals);
                b.ins().bxor_imm_u(x, 1)
            }
        }
    }

    /// 1 if a comparison holds on the values, as an `i8`, whether or not they are null.
    fn emit_comparison(
        &self,
        b: &mut FunctionBuilder,
        value_of: &mut impl FnMut(&mut FunctionBuilder, usize) -> ir::Value,
        literals: &mut impl Iterator<Item = ir::Value>,
    ) -> ir::Value {
        match self {
            Condition::Compare { kind, op, column } => {
                let value = value_of(b, *column);
                let literal = literals.next().expect("`emit_literals` loaded one per comparison");
                match kind {
                    Kind::F64 => b.ins().fcmp(float_condition(*op), value, literal),
                    Kind::I64 | Kind::Code => b.ins().icmp(integer_condition(*op), value, literal),
                }
            }
            Condition::Computed { op, ty, left, right } => {
                let left = left.emit(b, value_of, literals);
                let right = right.emit(b, value_of, literals);
                match ty {
                    NumType::F64 => b.ins().fcmp(float_condition(*op), left, right),
                    NumType::I64 => b.ins().icmp(integer_condition(*op), left, right),
                }
            }
            _ => unreachable!("only a comparison is emitted here"),
        }
    }
}

fn integer_condition(op: CmpOp) -> IntCC {
    match op {
        CmpOp::Eq => IntCC::Equal,
        CmpOp::Ne => IntCC::NotEqual,
        CmpOp::Lt => IntCC::SignedLessThan,
        CmpOp::Le => IntCC::SignedLessThanOrEqual,
        CmpOp::Gt => IntCC::SignedGreaterThan,
        CmpOp::Ge => IntCC::SignedGreaterThanOrEqual,
    }
}

/// With a NaN only `NotEqual` holds, as in Rust.
fn float_condition(op: CmpOp) -> FloatCC {
    match op {
        CmpOp::Eq => FloatCC::Equal,
        CmpOp::Ne => FloatCC::NotEqual,
        CmpOp::Lt => FloatCC::LessThan,
        CmpOp::Le => FloatCC::LessThanOrEqual,
        CmpOp::Gt => FloatCC::GreaterThan,
        CmpOp::Ge => FloatCC::GreaterThanOrEqual,
    }
}

/// Whether a single row passes, for sampling. `Reference` has the same function, but the
/// backends it checks share no code with it. A null reads as the 0 it holds: a sample only
/// chooses the loop.
pub fn passes(asterism: &Asterism, filter: Option<&BoundPred>, row: usize) -> bool {
    let Some(pred) = filter else { return true };
    let at = |col: &usize| asterism.row_in(*col, row);
    match pred {
        BoundPred::CmpI64 { col, op, value } => match asterism.column(*col) {
            Column::I64(v) => compare(*op, v[at(col)], *value),
            _ => unreachable!("bind checked this column is I64"),
        },
        BoundPred::CmpF64 { col, op, value } => match asterism.column(*col) {
            Column::F64(v) => compare(*op, v[at(col)], *value),
            _ => unreachable!("bind checked this column is F64"),
        },
        BoundPred::CodeEq { col, code, negated } => match asterism.column(*col) {
            Column::Dict(d) => (Some(d.codes()[at(col)]) == *code) != *negated,
            _ => unreachable!("bind checked this column is dictionary-encoded"),
        },
        BoundPred::And(a, b) => passes(asterism, Some(a), row) && passes(asterism, Some(b), row),
        BoundPred::Or(a, b) => passes(asterism, Some(a), row) || passes(asterism, Some(b), row),
        BoundPred::Not(a) => !passes(asterism, Some(a), row),
        BoundPred::Compare { .. } => passing_bits(asterism, Some(pred), row..row + 1) == 1,
    }
}

/// `passes` for 1 to 64 neighbouring rows, a bit each from the lowest: a column at a time,
/// which the processor compares several at once.
pub fn passing_bits(asterism: &Asterism, filter: Option<&BoundPred>, rows: Range<usize>) -> u64 {
    let all = u64::MAX >> (64 - rows.len());
    let Some(pred) = filter else { return all };
    match pred {
        BoundPred::CmpI64 { col, op, value } => match asterism.column(*col) {
            Column::I64(v) => mask(&asterism.window(*col, v, rows), |x| compare(*op, x, *value)),
            _ => unreachable!("bind checked this column is I64"),
        },
        BoundPred::CmpF64 { col, op, value } => match asterism.column(*col) {
            Column::F64(v) => mask(&asterism.window(*col, v, rows), |x| compare(*op, x, *value)),
            _ => unreachable!("bind checked this column is F64"),
        },
        BoundPred::CodeEq { col, code, negated } => match asterism.column(*col) {
            Column::Dict(d) => {
                let codes = asterism.window(*col, d.codes(), rows);
                mask(&codes, |x| (Some(x) == *code) != *negated)
            }
            _ => unreachable!("bind checked this column is dictionary-encoded"),
        },
        BoundPred::And(a, b) => {
            passing_bits(asterism, Some(a), rows.clone()) & passing_bits(asterism, Some(b), rows)
        }
        BoundPred::Or(a, b) => {
            passing_bits(asterism, Some(a), rows.clone()) | passing_bits(asterism, Some(b), rows)
        }
        BoundPred::Not(a) => !passing_bits(asterism, Some(a), rows) & all,
        // `Vectorised`'s loops: the sample needs no third way to compute an expression.
        BoundPred::Compare { left, op, right } => {
            let mut columns = vec![];
            pred.columns(&mut columns);
            columns.retain(|&col| asterism.positions(col).is_some());
            columns.sort_unstable();
            columns.dedup();
            let gathered = gather(asterism, &columns, rows.clone());
            let batch = Batch { table: asterism.fact(), rows, gathered: &gathered, kernels: &RUST };
            let len = batch.rows.len();
            match left.ty() {
                NumType::I64 => mask_compared(i64s(&batch, left), *op, i64s(&batch, right), len),
                NumType::F64 => mask_compared(f64s(&batch, left), *op, f64s(&batch, right), len),
            }
        }
    }
}

fn mask_compared<T: PartialOrd + Copy>(a: Values<T>, op: CmpOp, b: Values<T>, len: usize) -> u64 {
    let at = |values: &Values<T>, i: usize| match values {
        Values::Scalar(x) => *x,
        Values::Vector(v) => v[i],
    };
    (0..len).fold(0, |bits, i| bits | u64::from(compare(op, at(&a, i), at(&b, i))) << i)
}

fn mask<T: Copy>(values: &[T], test: impl Fn(T) -> bool) -> u64 {
    let rows = values.iter().enumerate();
    rows.fold(0, |bits, (i, &value)| bits | u64::from(test(value)) << i)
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
