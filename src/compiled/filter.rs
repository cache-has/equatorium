//! The filter of a plan as generated code evaluates it: all comparisons on every row,
//! their results joined without a branch, so that there is none to mispredict (the
//! predicated select of Boncz et al.: "MonetDB/X100", CIDR 2005).

use cranelift::codegen::ir;
use cranelift::prelude::*;

use std::ops::Range;

use super::columns::{Columns, Kind};
use crate::{BoundPred, CmpOp, Column, Plan, Table};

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
    And(Box<Condition>, Box<Condition>),
    Or(Box<Condition>, Box<Condition>),
    Not(Box<Condition>),
}

impl Condition {
    /// Also the literals, from left to right: a float as its bits, a string as its code.
    pub fn new(plan: &Plan, columns: &mut Columns) -> (Self, Vec<i64>) {
        let mut literals = vec![];
        let condition = match &plan.filter {
            None => Condition::Always,
            Some(pred) => Self::of(pred, columns, &mut literals),
        };
        (condition, literals)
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
            BoundPred::Compare { .. } => unreachable!("`supported` refuses arithmetic"),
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
        }
    }

    /// 1 if the row passes, else 0, as an `i8`. `value_of` gives the value of a column.
    pub fn emit(
        &self,
        b: &mut FunctionBuilder,
        value_of: &mut impl FnMut(&mut FunctionBuilder, usize) -> ir::Value,
        literals: &mut impl Iterator<Item = ir::Value>,
    ) -> ir::Value {
        match self {
            Condition::Always => b.ins().iconst(types::I8, 1),
            Condition::Compare { kind, op, column } => {
                let value = value_of(b, *column);
                let literal = literals.next().expect("`emit_literals` loaded one per comparison");
                match kind {
                    Kind::F64 => b.ins().fcmp(float_condition(*op), value, literal),
                    Kind::I64 | Kind::Code => b.ins().icmp(integer_condition(*op), value, literal),
                }
            }
            Condition::And(x, y) => {
                let [x, y] = [x, y].map(|side| side.emit(b, value_of, literals));
                b.ins().band(x, y)
            }
            Condition::Or(x, y) => {
                let [x, y] = [x, y].map(|side| side.emit(b, value_of, literals));
                b.ins().bor(x, y)
            }
            Condition::Not(x) => {
                let x = x.emit(b, value_of, literals);
                b.ins().bxor_imm_u(x, 1)
            }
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
/// backends it checks share no code with it.
pub fn passes(table: &Table, filter: Option<&BoundPred>, row: usize) -> bool {
    let Some(pred) = filter else { return true };
    match pred {
        BoundPred::CmpI64 { col, op, value } => match table.column(*col) {
            Column::I64(v) => compare(*op, v[row], *value),
            _ => unreachable!("bind checked this column is I64"),
        },
        BoundPred::CmpF64 { col, op, value } => match table.column(*col) {
            Column::F64(v) => compare(*op, v[row], *value),
            _ => unreachable!("bind checked this column is F64"),
        },
        BoundPred::CodeEq { col, code, negated } => match table.column(*col) {
            Column::Dict(d) => (Some(d.codes()[row]) == *code) != *negated,
            _ => unreachable!("bind checked this column is dictionary-encoded"),
        },
        BoundPred::And(a, b) => passes(table, Some(a), row) && passes(table, Some(b), row),
        BoundPred::Or(a, b) => passes(table, Some(a), row) || passes(table, Some(b), row),
        BoundPred::Not(a) => !passes(table, Some(a), row),
        BoundPred::Compare { .. } => unreachable!("`supported` refuses arithmetic"),
    }
}

/// `passes` for 1 to 64 neighbouring rows, a bit each from the lowest: a column at a time,
/// which the processor compares several at once.
pub fn passing_bits(table: &Table, filter: Option<&BoundPred>, rows: Range<usize>) -> u64 {
    let all = u64::MAX >> (64 - rows.len());
    let Some(pred) = filter else { return all };
    match pred {
        BoundPred::CmpI64 { col, op, value } => match table.column(*col) {
            Column::I64(v) => mask(&v[rows], |x| compare(*op, x, *value)),
            _ => unreachable!("bind checked this column is I64"),
        },
        BoundPred::CmpF64 { col, op, value } => match table.column(*col) {
            Column::F64(v) => mask(&v[rows], |x| compare(*op, x, *value)),
            _ => unreachable!("bind checked this column is F64"),
        },
        BoundPred::CodeEq { col, code, negated } => match table.column(*col) {
            Column::Dict(d) => mask(&d.codes()[rows], |x| (Some(x) == *code) != *negated),
            _ => unreachable!("bind checked this column is dictionary-encoded"),
        },
        BoundPred::And(a, b) => {
            passing_bits(table, Some(a), rows.clone()) & passing_bits(table, Some(b), rows)
        }
        BoundPred::Or(a, b) => {
            passing_bits(table, Some(a), rows.clone()) | passing_bits(table, Some(b), rows)
        }
        BoundPred::Not(a) => !passing_bits(table, Some(a), rows) & all,
        BoundPred::Compare { .. } => unreachable!("`supported` refuses arithmetic"),
    }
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
