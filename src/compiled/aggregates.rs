//! The aggregates of a plan, as numbers that generated code keeps for each group: how
//! many rows passed, then one state per sum, minimum and maximum.
//!
//! Every state starts as 0, and a row that fails adds 0 to a sum. For a minimum or
//! maximum to have a neutral 0 too, its state is not the value but a form of it: for a
//! maximum the value with its sign bit flipped, so that `i64::MIN` is 0 and forms
//! compare as unsigned numbers; for a minimum the inverse of that, so that `i64::MAX` is
//! 0 and the smallest value has the largest form.

use cranelift::codegen::ir;
use cranelift::prelude::*;

use super::columns::{self, Columns};
use crate::{BoundAgg, NumType, Plan, Value as ResultValue};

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
}

/// Where the result of an aggregate comes from.
pub enum Output {
    Count,
    State(usize),
}

/// The states that the aggregates of a plan need, each once, and an output for each
/// aggregate. `None` if one is not a count or a sum, minimum or maximum of an `i64`, or
/// if there are more states than the bits that tell which overflowed.
pub fn states(plan: &Plan, columns: &mut Columns) -> Option<(Vec<State>, Vec<Output>)> {
    let mut states = vec![];
    let mut outputs = vec![];
    for agg in &plan.aggs {
        let (kind, col) = match *agg {
            BoundAgg::Count => {
                outputs.push(Output::Count);
                continue;
            }
            BoundAgg::Sum(col, NumType::I64) => (Kind::Sum, col),
            BoundAgg::Min(col, NumType::I64) => (Kind::Min, col),
            BoundAgg::Max(col, NumType::I64) => (Kind::Max, col),
            _ => return None,
        };
        let state = State { kind, column: columns.index_of(col, columns::Kind::I64) };
        let known = states.iter().position(|known| *known == state);
        outputs.push(Output::State(known.unwrap_or(states.len())));
        if known.is_none() {
            states.push(state);
        }
    }
    (states.len() <= 64).then_some((states, outputs))
}

/// The results of a group, in the order of the plan, from its count and states.
pub fn results(
    outputs: &[Output],
    states: &[State],
    group: &[i64],
) -> impl Iterator<Item = ResultValue> {
    outputs.iter().map(|output| {
        ResultValue::I64(match *output {
            Output::Count => group[0],
            Output::State(i) => group[1 + i] ^ states[i].kind.flip(),
        })
    })
}

impl Kind {
    /// The bits to flip between a value and its state, either way.
    fn flip(self) -> i64 {
        match self {
            Kind::Sum => 0,
            Kind::Min => i64::MAX,
            Kind::Max => i64::MIN,
        }
    }
}

/// The part of a loop that concerns the states.
pub struct StateCode<'a> {
    states: &'a [State],
    /// `Kind::flip` of each state but for sums. Made before the loop, as they would
    /// otherwise be rebuilt on every row.
    flips: Vec<Option<ir::Value>>,
    zero: ir::Value,
}

impl<'a> StateCode<'a> {
    /// Before the loop.
    pub fn new(b: &mut FunctionBuilder, states: &'a [State]) -> Self {
        let flips = states.iter().map(|state| match state.kind {
            Kind::Sum => None,
            Kind::Min | Kind::Max => Some(b.ins().iconst(types::I64, state.kind.flip())),
        });
        let flips = flips.collect();
        Self { states, flips, zero: b.ins().iconst(types::I64, 0) }
    }

    /// The count and states after a row, which changes nothing if it fails. `passes` is
    /// missing if every row passes. Also a number with a bit set for each state that
    /// overflowed, if there are sums.
    pub fn update(
        &self,
        b: &mut FunctionBuilder,
        passes: Option<ir::Value>,
        value_of: impl Fn(&mut FunctionBuilder, usize) -> ir::Value,
        old: &[ir::Value],
    ) -> (Vec<ir::Value>, Option<ir::Value>) {
        let one = match passes {
            Some(passes) => b.ins().uextend(types::I64, passes),
            None => b.ins().iconst(types::I64, 1),
        };
        let mut new = vec![b.ins().iadd(old[0], one)];
        let mut overflowed = None;
        let states = self.states.iter().zip(&self.flips).zip(&old[1..]);
        for (i, ((state, &flip), &old)) in states.enumerate() {
            let value = value_of(b, state.column);
            let change = flip.map_or(value, |flip| b.ins().bxor(value, flip));
            let change = match passes {
                Some(passes) => b.ins().select(passes, change, self.zero),
                None => change,
            };
            new.push(match state.kind {
                Kind::Sum => {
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
                Kind::Min | Kind::Max => b.ins().umax(old, change),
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
    words: usize,
) -> Vec<ir::Value> {
    let offsets = (0..words).map(|i| (i * size_of::<i64>()) as i32);
    offsets
        .map(|offset| b.ins().load(types::I64, MemFlagsData::trusted(), address, offset))
        .collect()
}

pub fn emit_store_words(b: &mut FunctionBuilder, address: ir::Value, words: &[ir::Value]) {
    for (i, &word) in words.iter().enumerate() {
        let offset = (i * size_of::<i64>()) as i32;
        b.ins().store(MemFlagsData::trusted(), word, address, offset);
    }
}
