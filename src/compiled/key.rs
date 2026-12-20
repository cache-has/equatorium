//! What the generated loops group by: one number per row.

use cranelift::codegen::ir;
use cranelift::prelude::*;

use crate::{Column, DictColumn, Table};

pub enum Key<'t> {
    Integer(&'t [i64]),
    /// The codes of a row, read as the digits of one number. The base of each digit is
    /// the size of its dictionary, so different codes never give the same number.
    Codes(Vec<&'t DictColumn>),
}

impl<'t> Key<'t> {
    /// `None` if the columns do not fit one number.
    pub fn new(table: &'t Table, columns: &[usize]) -> Option<Self> {
        if let [col] = *columns
            && let Column::I64(values) = table.column(col)
        {
            return Some(Key::Integer(values));
        }
        let dictionaries = columns.iter().map(|&col| match table.column(col) {
            Column::Dict(d) => Some(d),
            _ => None,
        });
        let key = Key::Codes(dictionaries.collect::<Option<_>>()?);
        key.combinations().is_none_or(|n| n <= 1 << 64).then_some(key)
    }

    /// How many numbers there can be, all below this. `None` for an integer column,
    /// which may hold any value.
    pub fn combinations(&self) -> Option<u128> {
        match self {
            Key::Integer(_) => None,
            // A size is at most 2^32, so only an absurd number of columns saturates.
            Key::Codes(d) => {
                Some(d.iter().fold(1, |n: u128, d| n.saturating_mul(d.values().len() as u128)))
            }
        }
    }

    pub fn rows(&self) -> usize {
        match self {
            Key::Integer(values) => values.len(),
            Key::Codes(d) => d[0].codes().len(),
        }
    }

    /// The same number that the code from `emit` computes.
    pub fn at(&self, row: usize) -> i64 {
        match self {
            Key::Integer(values) => values[row],
            Key::Codes(d) => d.iter().fold(0, |number: i64, d| {
                let size = d.values().len() as i64;
                number.wrapping_mul(size).wrapping_add(i64::from(d.codes()[row]))
            }),
        }
    }

    /// The value in each column that the number stands for.
    pub fn values(&self, number: i64) -> Vec<crate::Value> {
        match self {
            Key::Integer(_) => vec![crate::Value::I64(number)],
            Key::Codes(d) => {
                let mut rest = number as u64;
                let last_to_first = d.iter().rev().map(|d| {
                    let size = d.values().len() as u64;
                    let code = rest % size;
                    rest /= size;
                    crate::Value::Str(d.values()[code as usize].clone())
                });
                let mut values: Vec<_> = last_to_first.collect();
                values.reverse();
                values
            }
        }
    }

    /// The address of each column, as `emit_columns` expects them.
    pub fn addresses(&self) -> Vec<*const u8> {
        match self {
            Key::Integer(values) => vec![values.as_ptr().cast()],
            Key::Codes(d) => d.iter().map(|d| d.codes().as_ptr().cast()).collect(),
        }
    }

    /// Loads the column addresses from the list at `addresses`.
    pub fn emit_columns(&self, b: &mut FunctionBuilder, addresses: ir::Value) -> Vec<ir::Value> {
        let columns = match self {
            Key::Integer(_) => 1,
            Key::Codes(d) => d.len(),
        };
        let pointer = b.func.dfg.value_type(addresses);
        let offsets = (0..columns).map(|i| (i * size_of::<*const u8>()) as i32);
        offsets
            .map(|offset| b.ins().load(pointer, MemFlagsData::trusted(), addresses, offset))
            .collect()
    }

    /// The number of the row whose `i64` values are `at` bytes into their columns.
    pub fn emit(&self, b: &mut FunctionBuilder, columns: &[ir::Value], at: ir::Value) -> ir::Value {
        let memory = MemFlagsData::trusted();
        match self {
            Key::Integer(_) => {
                let address = b.ins().iadd(columns[0], at);
                b.ins().load(types::I64, memory, address, 0)
            }
            Key::Codes(d) => {
                // A code is half as wide as an `i64`.
                let code_at = b.ins().ushr_imm_u(at, 1);
                let mut number = None;
                for (&column, d) in columns.iter().zip(d) {
                    let address = b.ins().iadd(column, code_at);
                    let code = b.ins().uload32(memory, address, 0);
                    number = Some(match number {
                        None => code,
                        Some(number) => {
                            let size = b.ins().iconst(types::I64, d.values().len() as i64);
                            let shifted = b.ins().imul(number, size);
                            b.ins().iadd(shifted, code)
                        }
                    });
                }
                number.expect("a key has at least one column")
            }
        }
    }
}
