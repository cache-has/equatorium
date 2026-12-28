//! The aggregates of a plan, as numbers that generated code keeps for each group: how
//! many rows passed, then one state per sum, minimum and maximum. An average is a sum of
//! floats, divided by the count in the end.
//!
//! A state is of a measure: a column, or an expression over columns. A measure that reads
//! columns with nulls adds a state that counts its values, with which a group of none
//! gives a null and an average divides. A null row of a column holds 0, which changes no
//! sum, so only minima, maxima and the counts of values look at whether a row has one;
//! an expression computed from a null's 0 can be anything, so its sums look too.
//!
//! Every state starts as 0, and a row that fails adds 0 to a sum. For a minimum or
//! maximum to have a neutral 0 too, its state is not the value but a form of it: an
//! unsigned number that is larger the larger the value is for a maximum, or the smaller it
//! is for a minimum, and 0 for the value that loses against all others.

use cranelift::codegen::ir;
use cranelift::prelude::*;

use super::columns::Columns;
use super::filter::Expression;
use crate::plan::sum_is_safe;
use crate::result::Cell;
use crate::{Asterism, BoundAgg, NumType, Plan, Value};

/// What generated code fixes about a state. The measure is an index into the row's.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct State {
    kind: Kind,
    pub measure: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Kind {
    /// Unchecked where the table proves no partial sum can overflow (`sum_is_safe`): then a
    /// plain add, and no overflow to tell.
    Sum {
        checked: bool,
    },
    Min,
    Max,
    /// The sum of the values as floats, of either type of measure.
    FloatSum(NumType),
    FloatMin,
    FloatMax,
    /// How many rows that pass have a value in every column the measure reads.
    Values,
}

/// How a loop finds its groups, for `llvm_saving`.
#[cfg(feature = "llvm")]
#[derive(Clone, Copy)]
pub enum Keyed {
    No = 0,
    Array = 1,
    Hash = 2,
}

/// The share of a loop's time in generated code that LLVM's code saves: the least of its
/// count's and its states', each the least the block `saving-by-aggregate` found for that
/// aggregate alone at 1M rows over 10 to 90% passing (the mean of two runs), rounded down.
/// 0 where LLVM saved nothing or lost (an average of integers without a group-by: its code
/// ran 14% slower). The least, as a loop is no faster than what its slowest state allows;
/// for four aggregates it was under the loop's own saving in every kind of loop. A float
/// maximum takes the minimum's figure, and a checked sum the unchecked one's: neither was
/// measured.
#[cfg(feature = "llvm")]
pub fn llvm_saving(states: &[State], keyed: Keyed) -> f64 {
    // Without a group-by, with an array, with a hash table.
    const COUNT: [f64; 3] = [0.14, 0.08, 0.03];
    let of = |kind: Kind| match kind {
        Kind::Values => COUNT,
        Kind::Sum { .. } => [0.13, 0.11, 0.01],
        Kind::Min => [0.02, 0.11, 0.00],
        Kind::Max => [0.00, 0.06, 0.00],
        Kind::FloatSum(NumType::F64) => [0.06, 0.05, 0.00],
        Kind::FloatSum(NumType::I64) => [0.00, 0.09, 0.00],
        Kind::FloatMin | Kind::FloatMax => [0.11, 0.10, 0.02],
    };
    let at = keyed as usize;
    states.iter().map(|state| of(state.kind)[at]).fold(COUNT[at], f64::min)
}

/// Where the result of an aggregate comes from. The second number is of the state that
/// counts the values of a column with nulls.
pub enum Output {
    Count,
    State(usize, Option<usize>),
    /// A sum, to be divided by the count of values, or of rows if there are no nulls.
    Average(usize, Option<usize>),
}

/// The measures and states that the aggregates of a plan need, each once, and an output
/// for each aggregate; the measures' literals are added to `literals`. Two measures are
/// one only if their literals are the same too. `None` if there are more states than the
/// bits that tell which overflowed.
pub fn states(
    plan: &Plan,
    asterism: &Asterism,
    columns: &mut Columns,
    literals: &mut Vec<i64>,
) -> Option<(Vec<Expression>, Vec<State>, Vec<Output>)> {
    let (mut bound, mut measures, mut states) = (vec![], vec![], vec![]);
    let mut outputs = Vec::with_capacity(plan.aggs.len());
    for agg in &plan.aggs {
        let Some(measure) = agg.measure() else {
            outputs.push(Output::Count);
            continue;
        };
        let kind = match (agg, measure.ty()) {
            (BoundAgg::Sum(_), NumType::I64) => {
                Kind::Sum { checked: !sum_is_safe(asterism, measure) }
            }
            (BoundAgg::Min(_), NumType::I64) => Kind::Min,
            (BoundAgg::Max(_), NumType::I64) => Kind::Max,
            (BoundAgg::Sum(_), NumType::F64) => Kind::FloatSum(NumType::F64),
            (BoundAgg::Min(_), NumType::F64) => Kind::FloatMin,
            (BoundAgg::Max(_), NumType::F64) => Kind::FloatMax,
            (BoundAgg::Avg(_), ty) => Kind::FloatSum(ty),
            (BoundAgg::Count, _) => unreachable!("a count has no measure"),
        };
        let at = bound.iter().position(|&known| known == measure).unwrap_or_else(|| {
            bound.push(measure);
            measures.push(Expression::of(measure, columns, literals));
            measures.len() - 1
        });
        let mut place = |state: State| {
            states.iter().position(|known| *known == state).unwrap_or_else(|| {
                states.push(state);
                states.len() - 1
            })
        };
        let nullable = measure.column().map_or_else(
            || {
                let mut read = vec![];
                measure.columns(&mut read);
                read.iter().any(|&col| asterism.has_nulls(col))
            },
            |col| asterism.has_nulls(col),
        );
        let values = nullable.then(|| place(State { kind: Kind::Values, measure: at }));
        let state = place(State { kind, measure: at });
        outputs.push(match agg {
            BoundAgg::Avg(_) => Output::Average(state, values),
            _ => Output::State(state, values),
        });
    }
    (states.len() <= 64).then_some((measures, states, outputs))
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
            Kind::Sum { .. } | Kind::FloatSum(_) | Kind::Values => None,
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
            Kind::Sum { .. } | Kind::Values => Value::I64(state),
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
    /// Of each measure, whether it is computed, not a column: then a null row's value is
    /// not 0, and its sums skip it too.
    computed: Vec<bool>,
}

impl<'a> StateCode<'a> {
    /// Before the loop.
    pub fn new(
        b: &mut FunctionBuilder,
        states: &'a [State],
        measures: &[Expression],
        masks: bool,
    ) -> Self {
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
            computed: measures.iter().map(|m| !matches!(m, Expression::Column(_))).collect(),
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
    /// missing if every row passes. `value_of` gives the value of a measure, `valid_of`
    /// whether it has one, if it reads columns with nulls.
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
        // And 0 where the measure is null: for the states a null's value would change.
        let keep_value = |b: &mut FunctionBuilder, change, measure| {
            let change = keep(b, change);
            match valid_of(b, measure) {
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
                let valid = valid_of(b, state.measure).expect("only a measure with nulls counts");
                let one = b.ins().uextend(types::I64, valid);
                let change = keep(b, one);
                new.push(b.ins().iadd(old, change));
                continue;
            }
            let value = value_of(b, state.measure);
            let computed = self.computed[state.measure];
            new.push(match state.kind {
                Kind::Sum { checked } => {
                    // Before the add: a null row's wrapped value would set a false overflow.
                    let change = match computed {
                        true => keep_value(b, value, state.measure),
                        false => keep(b, value),
                    };
                    if !checked {
                        new.push(b.ins().iadd(old, change));
                        continue;
                    }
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
                    let change = keep_value(b, form, state.measure);
                    b.ins().umax(old, change)
                }
                Kind::FloatSum(of) => {
                    let value = match of {
                        NumType::I64 => b.ins().fcvt_from_sint(types::F64, value),
                        NumType::F64 => value,
                    };
                    let zero = self.float_zero.expect("made if there is a float sum");
                    let change = match passes {
                        Some(passes) => b.ins().select(passes, value, zero),
                        None => value,
                    };
                    // Selected, not masked: a null row can be NaN (`a / b` of two 0s).
                    let change = match computed.then(|| valid_of(b, state.measure)).flatten() {
                        Some(valid) => b.ins().select(valid, change, zero),
                        None => change,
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
                    let change = keep_value(b, form, state.measure);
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
