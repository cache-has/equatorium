//! What a plan does with each row, apart from finding its group.

use cranelift::codegen::ir;
use cranelift::prelude::*;

use super::aggregates::{Output, State, StateCode, results, states};
use super::columns::{Columns, Kind, LoadedColumns};
use super::filter::Condition;
use crate::{Asterism, Plan, Value as ResultValue};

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
    /// For each of the columns, whether it has nulls.
    pub nullable: Vec<bool>,
    /// For each of the columns, whether it is a dimension's, read through the positions of
    /// its members.
    pub through: Vec<bool>,
    condition: Condition,
    states: Vec<State>,
    /// Whether the loop goes on to the next row as soon as one fails. That is a branch to
    /// guess, and saves finding the group and updating it.
    pub skips: bool,
    /// Whether the loop first collects the rows of a batch that pass, without a branch, and
    /// then takes only those: without a group-by, or looking up every row's group in a
    /// hash table or an array in memory.
    pub split: bool,
    /// Whether such a loop then finds the group number of each row it collected, or the
    /// words of a hash table's key, in a loop of its own, so that the update reads them
    /// from the first level of cache, not through a dimension.
    pub numbered: bool,
}

impl Row {
    /// `None` if there are too many different aggregates.
    pub fn of(plan: &Plan, asterism: &Asterism) -> Option<Self> {
        let mut columns = Columns::default();
        let (condition, literals) = Condition::new(plan, asterism, &mut columns);
        let (states, outputs) = states(plan, asterism, &mut columns)?;
        let Columns { in_table, kinds } = columns;
        let nullable = in_table.iter().map(|&col| asterism.has_nulls(col)).collect();
        let through = in_table.iter().map(|&col| asterism.positions(col).is_some()).collect();
        let (skips, split, numbered) = (false, false, false);
        let shape =
            RowShape { kinds, nullable, through, condition, states, skips, split, numbered };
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

/// The rows a loop that collects rows first takes at a time: their offsets are 8 KB,
/// which stay in the first level of cache. A starting point, as `Vectorised`'s batch.
pub const BATCH_ROWS: usize = 1024;

/// How many bytes after a collected row's offset its group number or first key word is,
/// and after that each next word, if the loop numbers rows (`RowShape::numbered`).
pub const NUMBERS_AFTER: i32 = (BATCH_ROWS * size_of::<i64>()) as i32;

/// The part of a loop that reads a row and updates its group.
pub struct RowCode<'a> {
    condition: &'a Condition,
    columns: LoadedColumns<'a>,
    literals: Vec<ir::Value>,
    states: StateCode<'a>,
    skips: bool,
}

/// What makes, in generated code, the group number or the key words of the row at a byte
/// offset.
pub type Number<'a> = dyn Fn(&mut FunctionBuilder, ir::Value) -> Vec<ir::Value> + 'a;

/// What `RowCode::emit_collected` leaves for the rest of the loop to emit.
pub struct Collected {
    /// A row known to pass, and its byte offset.
    pub row: FilteredRow,
    pub at: ir::Value,
    /// Where a row goes on to the next, with `after` and then the states it changed.
    pub go_on: Block,
    pub after: ir::Value,
    /// The carried values as a row finds them, and as `done` receives them.
    pub states: Vec<ir::Value>,
    pub at_done: Vec<ir::Value>,
}

/// A row whose filter has been evaluated.
pub struct FilteredRow {
    at: ir::Value,
    /// As an `i8`. None if this code only runs for rows that pass.
    pub passes: Option<ir::Value>,
    /// Of the columns that the filter read.
    values: Vec<Option<ir::Value>>,
    /// Whether they have values, of those the filter asked.
    valid: Vec<Option<Option<ir::Value>>>,
}

impl FilteredRow {
    /// A row of which nothing has been read yet.
    fn unread(at: ir::Value, columns: usize) -> Self {
        FilteredRow { at, passes: None, values: vec![None; columns], valid: vec![None; columns] }
    }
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
            columns: LoadedColumns::new(
                b,
                &shape.kinds,
                (&shape.nullable, &shape.through),
                columns,
            ),
            literals: shape.condition.emit_literals(b, literals),
            states: StateCode::new(b, &shape.states, one_group),
            skips: shape.skips,
        }
    }

    /// The count and states of a group with no rows yet.
    pub fn zeros(&self) -> Vec<ir::Value> {
        self.states.zeros()
    }

    /// The rows from byte offset `start` to `bytes`, a batch at a time: a first loop writes
    /// the offset of each row that passes to `positions`, without a branch, and a second
    /// takes them in order. Without a filter there is no first loop, and the second takes
    /// the batch's rows themselves. Emitted from the current block; after the last batch it goes to
    /// `done`. `carried` are values a row changes, the states of a group kept in registers:
    /// the loops pass them on, and `done` receives them. With `number`, a loop between them
    /// writes, `BATCH_ROWS` words after each offset and every `BATCH_ROWS` words after
    /// that, what `number` makes of its row.
    pub fn emit_collected(
        &self,
        b: &mut FunctionBuilder,
        (start, bytes, positions): (ir::Value, ir::Value, ir::Value),
        done: Block,
        carried: &[ir::Value],
        number: Option<&Number>,
    ) -> Collected {
        let pointer = b.func.dfg.value_type(start);
        let memory = MemFlagsData::trusted();
        let row_bytes = size_of::<i64>() as i64;
        let types: Vec<Type> = carried.iter().map(|&value| b.func.dfg.value_type(value)).collect();
        let with = |first: ir::Value, values: &[ir::Value]| -> Vec<ir::BlockArg> {
            [first].iter().chain(values).map(|&value| value.into()).collect()
        };
        let [batch, fill, from, take, body] = [(); 5].map(|()| b.create_block());
        b.ins().jump(batch, &with(start, carried));

        b.switch_to_block(batch);
        let first = b.append_block_param(batch, pointer);
        let at_batch: Vec<_> = types.iter().map(|&ty| b.append_block_param(batch, ty)).collect();
        let at_done: Vec<_> = types.iter().map(|&ty| b.append_block_param(done, ty)).collect();
        let more = b.ins().icmp(IntCC::UnsignedLessThan, first, bytes);
        let to_done: Vec<ir::BlockArg> = at_batch.iter().map(|&value| value.into()).collect();
        b.ins().brif(more, fill, &[], done, &to_done);

        b.switch_to_block(fill);
        let end = b.ins().iadd_imm_s(first, BATCH_ROWS as i64 * row_bytes);
        let end = b.ins().umin(end, bytes);
        let zero = b.ins().iconst(pointer, 0);
        // Writing and reading offsets that are only the rows' own cost 0.21 to 0.30 ns a
        // row, 0.80 to 0.97 of the time grouped through a dimension (`nd`).
        let unfiltered = *self.condition == Condition::Always;
        let collected = if unfiltered {
            let batch_bytes = b.ins().isub(end, first);
            let collected = b.ins().ushr_imm_u(batch_bytes, i64::from(row_bytes.ilog2()));
            b.ins().jump(from, &[]);
            collected
        } else {
            // Every row's offset is written; only a row that passes moves the count on.
            let [test, keep] = [(); 2].map(|()| b.create_block());
            b.ins().jump(test, &[first.into(), zero.into()]);
            b.switch_to_block(test);
            let at = b.append_block_param(test, pointer);
            let collected = b.append_block_param(test, pointer);
            let inside = b.ins().icmp(IntCC::UnsignedLessThan, at, end);
            b.ins().brif(inside, keep, &[], from, &[]);

            b.switch_to_block(keep);
            let passes = self.filter(b, at, test, &[]).passes;
            let passes = passes.expect("a loop that collects rows does not skip them");
            let offset = b.ins().ishl_imm_u(collected, i64::from(row_bytes.ilog2()));
            let place = b.ins().iadd(positions, offset);
            b.ins().store(memory, at, place, 0);
            let passed = b.ins().uextend(pointer, passes);
            let count = b.ins().iadd(collected, passed);
            let at = b.ins().iadd_imm_s(at, row_bytes);
            b.ins().jump(test, &[at.into(), count.into()]);
            collected
        };
        let row_at = |b: &mut FunctionBuilder, offset: ir::Value| {
            if unfiltered {
                b.ins().iadd(first, offset)
            } else {
                let place = b.ins().iadd(positions, offset);
                b.ins().load(pointer, memory, place, 0)
            }
        };

        b.switch_to_block(from);
        if let Some(number) = number {
            // Only here does a row wait on what it reads through a dimension, with nothing
            // else waiting on it (`key-copy`).
            let [test, write, after] = [(); 3].map(|()| b.create_block());
            b.ins().jump(test, &[zero.into()]);
            b.switch_to_block(test);
            let index = b.append_block_param(test, pointer);
            let left = b.ins().icmp(IntCC::UnsignedLessThan, index, collected);
            b.ins().brif(left, write, &[], after, &[]);
            b.switch_to_block(write);
            let offset = b.ins().ishl_imm_u(index, i64::from(row_bytes.ilog2()));
            let place = b.ins().iadd(positions, offset);
            let at = row_at(b, offset);
            for (word, after) in number(b, at).into_iter().zip(1..) {
                b.ins().store(memory, word, place, after * NUMBERS_AFTER);
            }
            let next = b.ins().iadd_imm_s(index, 1);
            b.ins().jump(test, &[next.into()]);
            b.switch_to_block(after);
        }
        b.ins().jump(take, &with(zero, &at_batch));

        b.switch_to_block(take);
        let position = b.append_block_param(take, pointer);
        let states: Vec<_> = types.iter().map(|&ty| b.append_block_param(take, ty)).collect();
        let left = b.ins().icmp(IntCC::UnsignedLessThan, position, collected);
        b.ins().brif(left, body, &[], batch, &with(end, &states));

        b.switch_to_block(body);
        let offset = b.ins().ishl_imm_u(position, i64::from(row_bytes.ilog2()));
        let at = row_at(b, offset);
        let after = b.ins().iadd_imm_s(position, 1);
        let row = FilteredRow::unread(at, self.columns.len());
        Collected { row, at, go_on: take, after, states, at_done }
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
            return FilteredRow::unread(at, self.columns.len());
        }
        let mut values = vec![None; self.columns.len()];
        let mut value_of = |b: &mut FunctionBuilder, column: usize| {
            *values[column].get_or_insert_with(|| self.columns.emit_value(b, column, at))
        };
        let mut valid = vec![None; self.columns.len()];
        let mut valid_of = |b: &mut FunctionBuilder, column: usize| {
            *valid[column].get_or_insert_with(|| self.columns.emit_valid(b, column, at))
        };
        let mut literals = self.literals.iter().copied();
        let passes = self.condition.emit(b, &mut value_of, &mut valid_of, &mut literals);
        if !self.skips {
            return FilteredRow { at, passes: Some(passes), values, valid };
        }
        let passed = b.create_block();
        b.ins().brif(passes, passed, &[], head, arguments);
        b.switch_to_block(passed);
        FilteredRow { at, passes: None, values, valid }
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
        let valid_of = |b: &mut FunctionBuilder, column: usize| {
            row.valid[column].unwrap_or_else(|| self.columns.emit_valid(b, column, row.at))
        };
        self.states.update(b, row.passes, value_of, valid_of, old)
    }
}
