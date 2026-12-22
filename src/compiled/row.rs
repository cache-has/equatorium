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
    /// Whether the loop goes on to the next row as soon as one fails. That is a branch to
    /// guess, and saves finding the group and updating it.
    pub skips: bool,
    /// Whether the loop of a hash table first collects the rows of a batch that pass,
    /// without a branch, and then looks up only those.
    pub split: bool,
}

impl Row {
    /// `None` if there are too many different aggregates.
    pub fn of(plan: &Plan) -> Option<Self> {
        let mut columns = Columns::default();
        let (condition, literals) = Condition::new(plan, &mut columns);
        let (states, outputs) = states(plan, &mut columns)?;
        let Columns { in_table, kinds } = columns;
        let shape = RowShape { kinds, condition, states, skips: false, split: false };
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

    /// The types of the count and states in generated code. All are 8 bytes wide.
    pub fn group_types(&self) -> Vec<Type> {
        [types::I64].into_iter().chain(self.states.iter().map(State::ty)).collect()
    }
}

/// The part of a loop that reads a row and updates its group.
pub struct RowCode<'a> {
    condition: &'a Condition,
    columns: LoadedColumns<'a>,
    literals: Vec<ir::Value>,
    states: StateCode<'a>,
    skips: bool,
}

/// A row whose filter has been evaluated.
pub struct FilteredRow {
    at: ir::Value,
    /// As an `i8`. None if this code only runs for rows that pass.
    pub passes: Option<ir::Value>,
    /// Of the columns that the filter read.
    values: Vec<Option<ir::Value>>,
}

impl<'a> RowCode<'a> {
    /// Before the loop. `columns` and `literals` are the addresses of the lists of
    /// column addresses and of literals. `one_group` if there is no group-by.
    pub fn new(
        b: &mut FunctionBuilder,
        shape: &'a RowShape,
        columns: ir::Value,
        literals: ir::Value,
        one_group: bool,
    ) -> Self {
        Self {
            condition: &shape.condition,
            columns: LoadedColumns::new(b, &shape.kinds, columns),
            literals: shape.condition.emit_literals(b, literals),
            states: StateCode::new(b, &shape.states, one_group),
            skips: shape.skips,
        }
    }

    /// The count and states of a group with no rows yet.
    pub fn zeros(&self) -> Vec<ir::Value> {
        self.states.zeros()
    }

    /// A row that is known to pass, as the filter was evaluated before.
    pub fn passed(&self, at: ir::Value) -> FilteredRow {
        FilteredRow { at, passes: None, values: vec![None; self.columns.len()] }
    }

    /// Evaluates the filter for the row whose 8-byte values are `at` bytes into their
    /// columns. If the loop skips rows that fail, one that does goes to `head`.
    pub fn filter(
        &self,
        b: &mut FunctionBuilder,
        at: ir::Value,
        head: Block,
        arguments: &[ir::BlockArg],
    ) -> FilteredRow {
        if *self.condition == Condition::Always {
            return FilteredRow { at, passes: None, values: vec![None; self.columns.len()] };
        }
        let mut values = vec![None; self.columns.len()];
        let mut value_of = |b: &mut FunctionBuilder, column: usize| {
            *values[column].get_or_insert_with(|| self.columns.emit_value(b, column, at))
        };
        let mut literals = self.literals.iter().copied();
        let passes = self.condition.emit(b, &mut value_of, &mut literals);
        if !self.skips {
            return FilteredRow { at, passes: Some(passes), values };
        }
        let passed = b.create_block();
        b.ins().brif(passes, passed, &[], head, arguments);
        b.switch_to_block(passed);
        FilteredRow { at, passes: None, values }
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
        let value_of = |b: &mut FunctionBuilder, column: usize| {
            row.values[column].unwrap_or_else(|| self.columns.emit_value(b, column, row.at))
        };
        self.states.update(b, row.passes, value_of, old)
    }
}
