//! What a plan does with each row, apart from finding its group.

use std::cell::RefCell;

use cranelift::codegen::ir;
use cranelift::prelude::*;

use super::aggregates::{Output, State, StateCode, results, states};
use super::columns::{Columns, Kind, LoadedColumns};
use super::filter::{Condition, Expression};
use crate::result::Cell;
use crate::{Asterism, Plan};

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
    /// How many of the literals are the filter's; the measures' follow.
    filter_literals: usize,
    /// Each value an aggregate takes, once.
    measures: Vec<Expression>,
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
        let (condition, mut literals) = Condition::new(plan, asterism, &mut columns);
        let filter_literals = literals.len();
        let (measures, states, outputs) = states(plan, asterism, &mut columns, &mut literals)?;
        let Columns { in_table, kinds } = columns;
        let nullable = in_table.iter().map(|&col| asterism.has_nulls(col)).collect();
        let through = in_table.iter().map(|&col| asterism.positions(col).is_some()).collect();
        let (skips, split, numbered) = (false, false, false);
        let shape = RowShape {
            kinds,
            nullable,
            through,
            condition,
            filter_literals,
            measures,
            states,
            skips,
            split,
            numbered,
        };
        Some(Self { shape, columns: in_table, literals, outputs })
    }

    /// The results of a group, in the order of the plan, from its count and states.
    pub fn results(&self, group: &[i64]) -> impl Iterator<Item = Cell> {
        results(&self.outputs, &self.shape.states, group)
    }

    /// The label in `plan` of an aggregate that a state is of.
    pub fn label_of<'p>(&self, plan: &'p Plan, state: usize) -> &'p str {
        let of = |output: &Output| match *output {
            Output::State(i, _) | Output::Average(i, _) => i == state,
            Output::Count => false,
        };
        let aggregate = self.outputs.iter().position(of).expect("every state has an aggregate");
        &plan.output[plan.keys.len() + aggregate]
    }
}

impl RowShape {
    #[cfg(feature = "llvm")]
    pub fn states(&self) -> &[State] {
        &self.states
    }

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
    /// Loaded again at the start of each loop that collects rows, with `Fresh`.
    columns: RefCell<LoadedColumns<'a>>,
    literals: RefCell<Vec<ir::Value>>,
    measures: &'a [Expression],
    /// Of each measure.
    measure_literals: RefCell<Vec<Vec<ir::Value>>>,
    filter_literals: usize,
    states: StateCode<'a>,
    skips: bool,
}

/// What makes, in generated code, the group number or the key words of the row at a byte
/// offset.
pub type Number<'a> = dyn Fn(&mut FunctionBuilder, ir::Value) -> Vec<ir::Value> + 'a;

/// What a loop that collects rows keeps in a stack slot of the function, for each of its
/// loops to load what it uses at its own start, once a batch. Kept in registers through
/// all three loops instead, with keys of three and four words they pushed what the first
/// loop uses to the stack, reloaded on every row at about 1.1 ns a row each from 10M
/// members (`wide-counters`). Loaded at each loop's start, the first loop reloads nothing,
/// and the loop that reads the key itself ran at 0.69 to 0.81 of the time from 10M
/// members with three and four words, 0.93 to 0.96 with two (`fresh`).
pub struct Fresh {
    slot: ir::StackSlot,
}

/// The places of `Fresh`: the function's arguments, and what the loop over batches would
/// otherwise carry through the loops inside it.
#[derive(Clone, Copy)]
pub enum Kept {
    Columns,
    Literals,
    Positions,
    Bytes,
    KeyColumns,
    Slots,
    Mask,
    Room,
    /// Where the next batch starts.
    Next,
    /// Where this batch starts.
    First,
    /// How many rows of this batch were collected.
    Collected,
}

impl Fresh {
    /// Stores `kept` in a new slot.
    pub fn new(b: &mut FunctionBuilder, kept: &[(ir::Value, Kept)]) -> Self {
        let bytes = (Kept::Collected as u32 + 1) * size_of::<i64>() as u32;
        let slot =
            b.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, bytes, 3));
        let fresh = Self { slot };
        for &(value, place) in kept {
            fresh.store(b, value, place);
        }
        fresh
    }

    pub fn load(&self, b: &mut FunctionBuilder, place: Kept) -> ir::Value {
        b.ins().stack_load(types::I64, types::I64, self.slot, Self::offset(place))
    }

    fn store(&self, b: &mut FunctionBuilder, value: ir::Value, place: Kept) {
        b.ins().stack_store(types::I64, value, self.slot, Self::offset(place));
    }

    fn offset(place: Kept) -> i32 {
        place as i32 * size_of::<i64>() as i32
    }
}

/// Where `RowCode::emit_collected` has the caller define its own values, with `Fresh`: at
/// the start of the loop that numbers rows, and of the loop that takes them.
#[derive(Clone, Copy, PartialEq)]
pub enum Start {
    Numbering,
    Taking,
}

pub type AtStart<'a> = dyn Fn(&mut FunctionBuilder, Start) + 'a;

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
        let measure_literals = emit_measure_literals(b, shape, literals);
        Self {
            measures: &shape.measures,
            measure_literals: RefCell::new(measure_literals),
            filter_literals: shape.filter_literals,
            condition: &shape.condition,
            columns: RefCell::new(LoadedColumns::new(
                b,
                &shape.kinds,
                (&shape.nullable, &shape.through),
                columns,
            )),
            literals: RefCell::new(shape.condition.emit_literals(b, literals)),
            states: StateCode::new(b, &shape.states, &shape.measures, one_group),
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
    /// the batch's rows themselves. Emitted from the current block; after the last batch it
    /// goes to `done`. `carried` are values a row changes, the states of a group kept in
    /// registers: the loops pass them on, and `done` receives them. With `number`, a loop
    /// between them writes, `BATCH_ROWS` words after each offset and every `BATCH_ROWS`
    /// words after that, what `number` makes of its row. With `fresh`, which holds
    /// `start`, `bytes` and `positions`, each loop loads what it uses from it at its start,
    /// and `at_start` has the caller define its own values there.
    pub fn emit_collected(
        &self,
        b: &mut FunctionBuilder,
        (start, bytes, positions): (ir::Value, ir::Value, ir::Value),
        done: Block,
        carried: &[ir::Value],
        number: Option<&Number>,
        fresh: Option<(&Fresh, &AtStart)>,
    ) -> Collected {
        let pointer = b.func.dfg.value_type(start);
        let memory = MemFlagsData::trusted();
        let row_bytes = size_of::<i64>() as i64;
        let types: Vec<Type> = carried.iter().map(|&value| b.func.dfg.value_type(value)).collect();
        let with = |first: ir::Value, values: &[ir::Value]| -> Vec<ir::BlockArg> {
            [first].iter().chain(values).map(|&value| value.into()).collect()
        };
        // With `fresh` the loop over batches carries no offset: the slot has the next start.
        let to_batch = |first: ir::Value, values: &[ir::Value]| -> Vec<ir::BlockArg> {
            let first = fresh.is_none().then_some(first);
            first.iter().chain(values).map(|&value| value.into()).collect()
        };
        let [batch, fill, from, take, body] = [(); 5].map(|()| b.create_block());
        if let Some((fresh, _)) = fresh {
            fresh.store(b, start, Kept::Next);
        }
        b.ins().jump(batch, &to_batch(start, carried));

        b.switch_to_block(batch);
        let (first, bytes) = match fresh {
            Some((fresh, _)) => (fresh.load(b, Kept::Next), fresh.load(b, Kept::Bytes)),
            None => (b.append_block_param(batch, pointer), bytes),
        };
        let at_batch: Vec<_> = types.iter().map(|&ty| b.append_block_param(batch, ty)).collect();
        let at_done: Vec<_> = types.iter().map(|&ty| b.append_block_param(done, ty)).collect();
        let more = b.ins().icmp(IntCC::UnsignedLessThan, first, bytes);
        let to_done: Vec<ir::BlockArg> = at_batch.iter().map(|&value| value.into()).collect();
        b.ins().brif(more, fill, &[], done, &to_done);

        b.switch_to_block(fill);
        let end = b.ins().iadd_imm_s(first, BATCH_ROWS as i64 * row_bytes);
        let end = b.ins().umin(end, bytes);
        let mut positions = positions;
        if let Some((fresh, _)) = fresh {
            fresh.store(b, first, Kept::First);
            fresh.store(b, end, Kept::Next);
            positions = fresh.load(b, Kept::Positions);
            let columns = fresh.load(b, Kept::Columns);
            self.columns.borrow_mut().reload(b, columns);
            let literals = fresh.load(b, Kept::Literals);
            *self.literals.borrow_mut() = self.condition.emit_literals(b, literals);
        }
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
        // Each later loop's own batch start, offsets and count.
        let own = |b: &mut FunctionBuilder| match fresh {
            Some((fresh, _)) => (
                fresh.load(b, Kept::First),
                fresh.load(b, Kept::Positions),
                fresh.load(b, Kept::Collected),
            ),
            None => (first, positions, collected),
        };
        let row_at = |b: &mut FunctionBuilder, offset: ir::Value, (first, positions, _)| {
            if unfiltered {
                b.ins().iadd(first, offset)
            } else {
                let place = b.ins().iadd(positions, offset);
                b.ins().load(pointer, memory, place, 0)
            }
        };

        b.switch_to_block(from);
        if let Some((fresh, _)) = fresh {
            fresh.store(b, collected, Kept::Collected);
        }
        if let Some(number) = number {
            if let Some((_, at_start)) = fresh {
                at_start(b, Start::Numbering);
            }
            let own_batch = own(b);
            // Only here does a row wait on what it reads through a dimension, with nothing
            // else waiting on it (`key-copy`).
            let [test, write, after] = [(); 3].map(|()| b.create_block());
            b.ins().jump(test, &[zero.into()]);
            b.switch_to_block(test);
            let index = b.append_block_param(test, pointer);
            let left = b.ins().icmp(IntCC::UnsignedLessThan, index, own_batch.2);
            b.ins().brif(left, write, &[], after, &[]);
            b.switch_to_block(write);
            let offset = b.ins().ishl_imm_u(index, i64::from(row_bytes.ilog2()));
            let place = b.ins().iadd(own_batch.1, offset);
            let at = row_at(b, offset, own_batch);
            for (word, after) in number(b, at).into_iter().zip(1..) {
                b.ins().store(memory, word, place, after * NUMBERS_AFTER);
            }
            let next = b.ins().iadd_imm_s(index, 1);
            b.ins().jump(test, &[next.into()]);
            b.switch_to_block(after);
        }
        if let Some((fresh, at_start)) = fresh {
            let columns = fresh.load(b, Kept::Columns);
            self.columns.borrow_mut().reload(b, columns);
            // Only the taking loop reads them; loaded before the batches, they would be
            // carried through the other loops.
            if self.measures.iter().any(Expression::has_literal) {
                let literals = fresh.load(b, Kept::Literals);
                *self.measure_literals.borrow_mut() =
                    measure_literals_at(b, self.measures, self.filter_literals, literals);
            }
            at_start(b, Start::Taking);
        }
        let own_batch = own(b);
        b.ins().jump(take, &with(zero, &at_batch));

        b.switch_to_block(take);
        let position = b.append_block_param(take, pointer);
        let states: Vec<_> = types.iter().map(|&ty| b.append_block_param(take, ty)).collect();
        let left = b.ins().icmp(IntCC::UnsignedLessThan, position, own_batch.2);
        b.ins().brif(left, body, &[], batch, &to_batch(end, &states));

        b.switch_to_block(body);
        let offset = b.ins().ishl_imm_u(position, i64::from(row_bytes.ilog2()));
        let at = row_at(b, offset, own_batch);
        let after = b.ins().iadd_imm_s(position, 1);
        let row = FilteredRow::unread(at, self.columns.borrow().len());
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
            return FilteredRow::unread(at, self.columns.borrow().len());
        }
        let mut values = vec![None; self.columns.borrow().len()];
        let mut value_of = |b: &mut FunctionBuilder, column: usize| {
            *values[column].get_or_insert_with(|| self.columns.borrow().emit_value(b, column, at))
        };
        let mut valid = vec![None; self.columns.borrow().len()];
        let mut valid_of = |b: &mut FunctionBuilder, column: usize| {
            *valid[column].get_or_insert_with(|| self.columns.borrow().emit_valid(b, column, at))
        };
        let literals = self.literals.borrow();
        let mut literals = literals.iter().copied();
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
        let column_of = |b: &mut FunctionBuilder, column: usize| {
            row.values[column]
                .unwrap_or_else(|| self.columns.borrow().emit_value(b, column, row.at))
        };
        let valid_of = |b: &mut FunctionBuilder, column: usize| {
            row.valid[column].unwrap_or_else(|| self.columns.borrow().emit_valid(b, column, row.at))
        };
        // A computed measure once a row, however many states read it. A column is loaded
        // again for each, as values held across the states would not fit the registers.
        let values = RefCell::new(vec![None; self.measures.len()]);
        let value_of = |b: &mut FunctionBuilder, measure: usize| {
            if let Expression::Column(column) = self.measures[measure] {
                return column_of(b, column);
            }
            if let Some(value) = values.borrow()[measure] {
                return value;
            }
            let literals = self.measure_literals.borrow();
            let mut literals = literals[measure].iter().copied();
            let mut column = |b: &mut FunctionBuilder, column| column_of(b, column);
            let value = self.measures[measure].emit(b, &mut column, &mut literals);
            values.borrow_mut()[measure] = Some(value);
            value
        };
        // Also once a row for a computed measure, whose sum and count of values both ask.
        let valid = RefCell::new(vec![None; self.measures.len()]);
        let measure_valid = |b: &mut FunctionBuilder, measure: usize| {
            let computed = !matches!(self.measures[measure], Expression::Column(_));
            if let Some(known) = valid.borrow()[measure].filter(|_| computed) {
                return known;
            }
            let mut read = vec![];
            self.measures[measure].columns(&mut read);
            read.sort_unstable();
            read.dedup();
            let each: Vec<_> = read.into_iter().filter_map(|column| valid_of(b, column)).collect();
            let all = each.into_iter().reduce(|all, valid| b.ins().band(all, valid));
            valid.borrow_mut()[measure] = Some(all);
            all
        };
        self.states.update(b, row.passes, value_of, measure_valid, old)
    }
}

/// Before the loop: loads each measure's literals, after the filter's in the list at
/// `literals`.
fn emit_measure_literals(
    b: &mut FunctionBuilder,
    shape: &RowShape,
    literals: ir::Value,
) -> Vec<Vec<ir::Value>> {
    if !shape.measures.iter().any(Expression::has_literal) {
        return vec![vec![]; shape.measures.len()];
    }
    measure_literals_at(b, &shape.measures, shape.filter_literals, literals)
}

fn measure_literals_at(
    b: &mut FunctionBuilder,
    measures: &[Expression],
    after: usize,
    literals: ir::Value,
) -> Vec<Vec<ir::Value>> {
    let start = b.ins().iadd_imm_s(literals, (after * size_of::<i64>()) as i64);
    let mut loaded = vec![];
    let mut ends = vec![];
    for measure in measures {
        measure.emit_literals_after(b, start, &mut loaded);
        ends.push(loaded.len());
    }
    let starts = [0].into_iter().chain(ends.iter().copied());
    starts.zip(&ends).map(|(from, &to)| loaded[from..to].to_vec()).collect()
}
