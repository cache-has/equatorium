//! What a plan does with each row, apart from finding its group.

use cranelift::codegen::ir;
use cranelift::prelude::*;

use super::aggregates::{Output, State, StateCode, results, states};
use super::columns::{Columns, Kind, LoadedColumns};
use super::filter::Condition;
use crate::{Plan, Value as ResultValue};

/// The filter and aggregates of a plan.
pub struct Row {
    pub shape: RowShape,
    /// The table's columns for `RowShape::kinds`.
    pub columns: Vec<usize>,
    pub literals: Vec<i64>,
    outputs: Vec<Output>,
}

/// What generated code fixes about them. Code serves any plan of the same shape,
/// whatever its literals, table and places of the columns in it.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct RowShape {
    pub kinds: Vec<Kind>,
    condition: Condition,
    states: Vec<State>,
}

impl Row {
    /// `None` if an aggregate is not a count or a sum, minimum or maximum of an `i64`.
    pub fn of(plan: &Plan) -> Option<Self> {
        let mut columns = Columns::default();
        let (condition, literals) = Condition::new(plan, &mut columns);
        let (states, outputs) = states(plan, &mut columns)?;
        let Columns { in_table, kinds } = columns;
        let shape = RowShape { kinds, condition, states };
        Some(Self { shape, columns: in_table, literals, outputs })
    }

    /// The results of a group, in the order of the plan, from its count and states.
    pub fn results(&self, group: &[i64]) -> impl Iterator<Item = ResultValue> {
        results(&self.outputs, &self.shape.states, group)
    }

    /// The column of the table that a state is of.
    pub fn column_of(&self, state: usize) -> usize {
        self.columns[self.shape.states[state].column]
    }
}

impl RowShape {
    /// The length of a group: its count and states.
    pub fn group_words(&self) -> usize {
        1 + self.states.len()
    }
}

/// The part of a loop that reads a row and updates its group.
pub struct RowCode<'a> {
    condition: &'a Condition,
    columns: LoadedColumns<'a>,
    literals: Vec<ir::Value>,
    states: StateCode<'a>,
}

/// A row whose filter has been evaluated.
pub struct FilteredRow {
    at: ir::Value,
    /// As an `i8`.
    pub passes: ir::Value,
    /// Of the columns that the filter read.
    values: Vec<Option<ir::Value>>,
}

impl<'a> RowCode<'a> {
    /// Before the loop. `columns` and `literals` are the addresses of the lists of
    /// column addresses and of literals.
    pub fn new(
        b: &mut FunctionBuilder,
        shape: &'a RowShape,
        columns: ir::Value,
        literals: ir::Value,
    ) -> Self {
        Self {
            condition: &shape.condition,
            columns: LoadedColumns::new(b, &shape.kinds, columns),
            literals: shape.condition.emit_literals(b, literals),
            states: StateCode::new(b, &shape.states),
        }
    }

    /// Evaluates the filter for the row whose 8-byte values are `at` bytes into their
    /// columns.
    pub fn filter(&self, b: &mut FunctionBuilder, at: ir::Value) -> FilteredRow {
        let mut values = vec![None; self.columns.len()];
        let mut value_of = |b: &mut FunctionBuilder, column: usize| {
            *values[column].get_or_insert_with(|| self.columns.emit_value(b, column, at))
        };
        let mut literals = self.literals.iter().copied();
        let passes = self.condition.emit(b, &mut value_of, &mut literals);
        FilteredRow { at, passes, values }
    }

    /// The count and states of a group after the row, and which sums overflowed, if there
    /// are sums. Reads, filters and adds one column after the other: all values at once
    /// would not fit the registers, and a loop that keeps some in memory is several times
    /// slower.
    pub fn update(
        &self,
        b: &mut FunctionBuilder,
        row: &FilteredRow,
        old: &[ir::Value],
    ) -> (Vec<ir::Value>, Option<ir::Value>) {
        let passes = (*self.condition != Condition::Always).then_some(row.passes);
        let value_of = |b: &mut FunctionBuilder, column: usize| {
            row.values[column].unwrap_or_else(|| self.columns.emit_value(b, column, row.at))
        };
        self.states.update(b, passes, value_of, old)
    }
}
