//! The aggregates of a plan, as numbers that generated code keeps for each group: how
//! many rows passed, then one state per sum, minimum and maximum. An average is a sum of
//! floats, divided by the count in the end.
//!
//! A column with nulls adds a state that counts its values, with which a group of none
//! gives a null and an average divides. A null row holds 0, which changes no sum, so only
//! minima, maxima and the counts of values look at whether a row has one.
//!
//! Every state starts as 0, and a row that fails adds 0 to a sum. For a minimum or
//! maximum to have a neutral 0 too, its state is not the value but a form of it: an
//! unsigned number that is larger the larger the value is for a maximum, or the smaller it
//! is for a minimum, and 0 for the value that loses against all others.

use cranelift::codegen::ir;
use cranelift::prelude::*;

use super::columns::{self, Columns};
use crate::result::Cell;
use crate::{Asterism, BoundAgg, NumType, Plan, Value};

/// What generated code fixes about a state. The column is an index into the plan's
/// `Columns`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct State {
    kind: Kind,
    pub column: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Kind {
    Sum,
    Min,
    Max,
    /// The sum of the values as floats, of either type of column.
    FloatSum(columns::Kind),
    FloatMin,
    FloatMax,
    /// How many rows that pass have a value in the column.
    Values,
}

/// Where the result of an aggregate comes from. The second number is of the state that
/// counts the values of a column with nulls.
pub enum Output {
    Count,
    State(usize, Option<usize>),
    /// A sum, to be divided by the count of values, or of rows if there are no nulls.
    Average(usize, Option<usize>),
}

/// The states that the aggregates of a plan need, each once, and an output for each
/// aggregate. `None` if there are more states than the bits that tell which overflowed.
pub fn states(
    plan: &Plan,
    asterism: &Asterism,
    columns: &mut Columns,
) -> Option<(Vec<State>, Vec<Output>)> {
    let mut states = vec![];
    let mut state_of = |kind, col, ty| {
        let ty = match ty {
            NumType::I64 => columns::Kind::I64,
            NumType::F64 => columns::Kind::F64,
        };
        let mut place = |state: State| {
            states.iter().position(|known| *known == state).unwrap_or_else(|| {
                states.push(state);
                states.len() - 1
            })
        };
        let column = columns.index_of(col, ty);
        let values = asterism.has_nulls(col).then(|| place(State { kind: Kind::Values, column }));
        (place(State { kind, column }), values)
    };
    let state = |(state, values)| Output::State(state, values);
    let average = |(state, values)| Output::Average(state, values);
    let outputs = plan.aggs.iter().map(|agg| {
        let Some(measure) = agg.measure() else { return Output::Count };
        let col = measure.column().expect("`supported` refuses a measure over an expression");
        match (agg, measure.ty()) {
            (BoundAgg::Count, _) => unreachable!("a count has no measure"),
            (BoundAgg::Sum(_), ty @ NumType::I64) => state(state_of(Kind::Sum, col, ty)),
            (BoundAgg::Min(_), ty @ NumType::I64) => state(state_of(Kind::Min, col, ty)),
            (BoundAgg::Max(_), ty @ NumType::I64) => state(state_of(Kind::Max, col, ty)),
            (BoundAgg::Sum(_), ty @ NumType::F64) => {
                state(state_of(Kind::FloatSum(columns::Kind::F64), col, ty))
            }
            (BoundAgg::Min(_), ty @ NumType::F64) => state(state_of(Kind::FloatMin, col, ty)),
            (BoundAgg::Max(_), ty @ NumType::F64) => state(state_of(Kind::FloatMax, col, ty)),
            (BoundAgg::Avg(_), ty @ NumType::I64) => {
                average(state_of(Kind::FloatSum(columns::Kind::I64), col, ty))
            }
            (BoundAgg::Avg(_), ty @ NumType::F64) => {
                average(state_of(Kind::FloatSum(columns::Kind::F64), col, ty))
            }
        }
    });
    let outputs = outputs.collect();
    (states.len() <= 64).then_some((states, outputs))
}

/// The results of a group, in the order of the plan, from its count and states.
pub fn results(outputs: &[Output], states: &[State], group: &[i64]) -> impl Iterator<Item = Cell> {
    let count = group[0];
    let values = move |values: Option<usize>| values.map_or(count, |state| group[1 + state]);
    outputs.iter().map(move |output| match *output {
        Output::Count => Cell::Value(Value::I64(count)),
        Output::Average(i, counted) => {
            Cell::Average { sum: f64::from_bits(group[1 + i] as u64), values: values(counted) }
        }
        Output::State(_, counted) if values(counted) == 0 => Cell::Value(Value::Null),
        Output::State(i, _) => Cell::Value(states[i].kind.value(group[1 + i])),
    })
}

impl State {
    /// The type of the state in generated code. A float sum is one, so that it need not
    /// move to another kind of register and back for every row.
    pub fn ty(&self) -> Type {
        match self.kind {
            Kind::FloatSum(_) => types::F64,
            _ => types::I64,
        }
    }
}

impl Kind {
    /// For a minimum or maximum, the number that its form is made with.
    fn constant(self) -> Option<i64> {
        match self {
            Kind::Sum | Kind::FloatSum(_) | Kind::Values => None,
            // The bits that differ between a value and its form.
            Kind::Min => Some(i64::MAX),
            Kind::Max => Some(i64::MIN),
            // The value with the form 0.
            Kind::FloatMin => Some(order(f64::INFINITY)),
            Kind::FloatMax => Some(order(f64::NEG_INFINITY)),
        }
    }

    /// The value that a state stands for.
    fn value(self, state: i64) -> Value {
        let constant = self.constant().unwrap_or(0);
        match self {
            Kind::Sum | Kind::Values => Value::I64(state),
            Kind::Min | Kind::Max => Value::I64(state ^ constant),
            Kind::FloatSum(_) => Value::F64(f64::from_bits(state as u64)),
            Kind::FloatMin => Value::F64(from_order(constant.wrapping_sub(state))),
            Kind::FloatMax => Value::F64(from_order(constant.wrapping_add(state))),
        }
    }
}

/// The bits of a float, changed so that they compare as signed numbers in the order of
/// the floats: the further from 0 a negative one is, the larger its other 63 bits are.
fn order(value: f64) -> i64 {
    flip_if_negative(value.to_bits() as i64)
}

fn from_order(order: i64) -> f64 {
    f64::from_bits(flip_if_negative(order) as u64)
}

/// Leaves the sign, so it undoes itself.
fn flip_if_negative(bits: i64) -> i64 {
    bits ^ ((bits >> 63) as u64 >> 1) as i64
}

/// The part of a loop that concerns the states.
pub struct StateCode<'a> {
    states: &'a [State],
    /// `Kind::constant` of each state. Made before the loop, as they would otherwise be
    /// rebuilt on every row.
    constants: Vec<Option<ir::Value>>,
    zero: ir::Value,
    /// If there is a float sum.
    float_zero: Option<ir::Value>,
    /// Whether a row that fails is masked out of the integer states, in place of a
    /// `select` for each.
    masks: bool,
}

impl<'a> StateCode<'a> {
    /// Before the loop.
    pub fn new(b: &mut FunctionBuilder, states: &'a [State], masks: bool) -> Self {
        let constants = states
            .iter()
            .map(|state| state.kind.constant().map(|n| b.ins().iconst(types::I64, n)))
            .collect();
        let has_float_sum = states.iter().any(|state| state.ty() == types::F64);
        Self {
            states,
            constants,
            zero: b.ins().iconst(types::I64, 0),
            float_zero: has_float_sum.then(|| b.ins().f64const(0.0)),
            masks,
        }
    }

    /// The count and states of a group with no rows yet.
    pub fn zeros(&self) -> Vec<ir::Value> {
        let zero_of = |state: &State| match self.float_zero {
            Some(zero) if state.ty() == types::F64 => zero,
            _ => self.zero,
        };
        [self.zero].into_iter().chain(self.states.iter().map(zero_of)).collect()
    }

    /// The count and states after a row, which changes nothing if it fails. `passes` is
    /// missing if every row passes. `valid_of` says whether a column with nulls has a value.
    /// Also a number with a bit set for each state that overflowed, if there are sums.
    pub fn update(
        &self,
        b: &mut FunctionBuilder,
        passes: Option<ir::Value>,
        value_of: impl Fn(&mut FunctionBuilder, usize) -> ir::Value,
        valid_of: impl Fn(&mut FunctionBuilder, usize) -> Option<ir::Value>,
        old: &[ir::Value],
    ) -> (Vec<ir::Value>, Option<ir::Value>) {
        // All ones if the row passes. Cranelift repeats a comparison before each use of
        // it; the mask is its only integer use, and an `and` is one instruction where a
        // `select` is two. Without a group-by the loop ran in 0.80 to 0.85 of the time;
        // with groups it was up to 13% slower, for a reason not found.
        let mask = passes.filter(|_| self.masks).map(|passes| {
            let one = b.ins().uextend(types::I64, passes);
            b.ins().ineg(one)
        });
        let count = match (passes, mask) {
            (_, Some(mask)) => b.ins().isub(old[0], mask),
            (Some(passes), None) => {
                let one = b.ins().uextend(types::I64, passes);
                b.ins().iadd(old[0], one)
            }
            (None, None) => b.ins().iadd_imm_u(old[0], 1),
        };
        let mut new = vec![count];
        let mut overflowed = None;
        let keep = |b: &mut FunctionBuilder, change| match (passes, mask) {
            (_, Some(mask)) => b.ins().band(change, mask),
            (Some(passes), None) => b.ins().select(passes, change, self.zero),
            (None, None) => change,
        };
        // And 0 where the column is null: for the states a null's 0 would change.
        let keep_value = |b: &mut FunctionBuilder, change, column| {
            let change = keep(b, change);
            match valid_of(b, column) {
                Some(valid) => {
                    let one = b.ins().uextend(types::I64, valid);
                    let mask = b.ins().ineg(one);
                    b.ins().band(change, mask)
                }
                None => change,
            }
        };
        let states = self.states.iter().zip(&self.constants).zip(&old[1..]);
        for (i, ((state, &constant), &old)) in states.enumerate() {
            let constant = || constant.expect("a minimum or maximum has one");
            if state.kind == Kind::Values {
                let valid = valid_of(b, state.column).expect("only a column with nulls counts");
                let one = b.ins().uextend(types::I64, valid);
                let change = keep(b, one);
                new.push(b.ins().iadd(old, change));
                continue;
            }
            let value = value_of(b, state.column);
            new.push(match state.kind {
                Kind::Sum => {
                    let change = keep(b, value);
                    let (sum, overflow) = b.ins().sadd_overflow(old, change);
                    // A single state needs no bit of its own, and its loop is the shortest.
                    let bit = if self.states.len() == 1 {
                        overflow
                    } else {
                        let overflow = b.ins().uextend(types::I64, overflow);
                        b.ins().ishl_imm_u(overflow, i as i64)
                    };
                    overflowed = Some(overflowed.map_or(bit, |others| b.ins().bor(others, bit)));
                    sum
                }
                Kind::Min | Kind::Max => {
                    let form = b.ins().bxor(value, constant());
                    let change = keep_value(b, form, state.column);
                    b.ins().umax(old, change)
                }
                Kind::FloatSum(of) => {
                    let value = match of {
                        columns::Kind::I64 => b.ins().fcvt_from_sint(types::F64, value),
                        _ => value,
                    };
                    let zero = self.float_zero.expect("made if there is a float sum");
                    let change = match passes {
                        Some(passes) => b.ins().select(passes, value, zero),
                        None => value,
                    };
                    b.ins().fadd(old, change)
                }
                Kind::FloatMin | Kind::FloatMax => {
                    // As `order` does.
                    let bits = b.ins().bitcast(types::I64, MemFlagsData::new(), value);
                    let sign = b.ins().sshr_imm_u(bits, 63);
                    let others = b.ins().ushr_imm_u(sign, 1);
                    let order = b.ins().bxor(bits, others);
                    let form = if state.kind == Kind::FloatMax {
                        b.ins().isub(order, constant())
                    } else {
                        b.ins().isub(constant(), order)
                    };
                    // A NaN loses against every value, as with `f64::min`.
                    let is_number = b.ins().fcmp(FloatCC::Equal, value, value);
                    let form = b.ins().select(is_number, form, self.zero);
                    let change = keep_value(b, form, state.column);
                    b.ins().umax(old, change)
                }
                Kind::Values => unreachable!("counted above"),
            });
        }
        (new, overflowed)
    }
}

/// Ends a row: goes on at `next`, or returns from the loop if a sum overflowed. The
/// status is then -1 less the number of the first such state.
pub fn emit_next_or_overflow(
    b: &mut FunctionBuilder,
    overflowed: Option<ir::Value>,
    next: Block,
    arguments: &[ir::BlockArg],
) {
    let Some(overflowed) = overflowed else {
        b.ins().jump(next, arguments);
        return;
    };
    let overflow = b.create_block();
    b.set_cold_block(overflow);
    b.ins().brif(overflowed, overflow, &[], next, arguments);

    b.switch_to_block(overflow);
    let status = if b.func.dfg.value_type(overflowed) == types::I64 {
        let first = b.ins().ctz(overflowed);
        b.ins().bnot(first)
    } else {
        // Not a bit in a number, as there is a single state.
        b.ins().iconst(types::I64, -1)
    };
    b.ins().return_(&[status]);
}

/// The state that overflowed, from the status that `emit_next_or_overflow` returns.
pub fn overflowed_state(status: i64) -> usize {
    (-1 - status) as usize
}

/// `number` times the size of `words` words, in bytes. Cranelift would leave a
/// multiplication by a constant as one.
pub fn emit_word_offset(b: &mut FunctionBuilder, number: ir::Value, words: usize) -> ir::Value {
    let words = match words {
        3 => {
            let twice = b.ins().ishl_imm_u(number, 1);
            b.ins().iadd(number, twice)
        }
        words if words.is_power_of_two() => {
            let bytes = words * size_of::<i64>();
            return b.ins().ishl_imm_u(number, i64::from(bytes.ilog2()));
        }
        words => b.ins().imul_imm_s(number, words as i64),
    };
    b.ins().ishl_imm_u(words, 3)
}

pub fn emit_load_words(
    b: &mut FunctionBuilder,
    address: ir::Value,
    types: &[Type],
) -> Vec<ir::Value> {
    let offsets = (0..).map(|i: i32| i * size_of::<i64>() as i32);
    let load = |(&ty, offset)| b.ins().load(ty, MemFlagsData::trusted(), address, offset);
    types.iter().zip(offsets).map(load).collect()
}

pub fn emit_store_words(b: &mut FunctionBuilder, address: ir::Value, words: &[ir::Value]) {
    for (i, &word) in words.iter().enumerate() {
        let offset = (i * size_of::<i64>()) as i32;
        b.ins().store(MemFlagsData::trusted(), word, address, offset);
    }
}
