//! What the generated loops group by: one or more numbers per row, the words of its key.

use cranelift::codegen::ir;
use cranelift::prelude::*;

use crate::{Column, DictColumn, Table};

pub struct Key<'t> {
    words: Vec<Word<'t>>,
}

/// Each column comes with its place in the group-by.
enum Word<'t> {
    Integer(usize, &'t [i64]),
    /// The codes of a row, read as the digits of one number. The base of each digit is
    /// the size of its dictionary, so different codes never give the same number.
    Codes(Vec<(usize, &'t DictColumn)>),
}

/// How many numbers the codes of these columns can give. They are all below this.
fn combinations(columns: &[(usize, &DictColumn)]) -> u128 {
    columns.iter().map(|(_, d)| d.values().len() as u128).product()
}

impl<'t> Key<'t> {
    /// One word per integer column, and one for all string columns, or more if their
    /// combinations do not fit 64 bits.
    pub fn new(table: &'t Table, columns: &[usize]) -> Self {
        let mut words = vec![];
        let mut codes: Vec<(usize, &DictColumn)> = vec![];
        for (place, &col) in columns.iter().enumerate() {
            match table.column(col) {
                Column::I64(values) => words.push(Word::Integer(place, values)),
                Column::Dict(d) => {
                    if combinations(&codes) * d.values().len() as u128 > 1 << 64 {
                        words.push(Word::Codes(std::mem::take(&mut codes)));
                    }
                    codes.push((place, d));
                }
                Column::F64(_) => unreachable!("bind rejects float keys"),
            }
        }
        if !codes.is_empty() {
            words.push(Word::Codes(codes));
        }
        Self { words }
    }

    /// How many keys there can be if the key is one word of codes, and so a number below
    /// this. `None` for any other.
    pub fn combinations(&self) -> Option<u128> {
        match &self.words[..] {
            [Word::Codes(columns)] => Some(combinations(columns)),
            _ => None,
        }
    }

    pub fn width(&self) -> usize {
        self.words.len()
    }

    pub fn rows(&self) -> usize {
        match &self.words[0] {
            Word::Integer(_, values) => values.len(),
            Word::Codes(columns) => columns[0].1.codes().len(),
        }
    }

    /// The same words that the code from `emit` computes.
    pub fn at(&self, row: usize) -> impl Iterator<Item = i64> {
        (0..self.width()).map(move |word| self.word_at(word, row))
    }

    pub fn word_at(&self, word: usize, row: usize) -> i64 {
        match &self.words[word] {
            Word::Integer(_, values) => values[row],
            Word::Codes(columns) => columns.iter().fold(0, |number: i64, (_, d)| {
                let size = d.values().len() as i64;
                number.wrapping_mul(size).wrapping_add(i64::from(d.codes()[row]))
            }),
        }
    }

    /// The result row of one group: the value of each group-by column, in their order,
    /// that the words stand for, then the sum.
    pub fn result_row(&self, words: &[i64], sum: i64) -> Vec<crate::Value> {
        // Made in one step, as filling the row first costs 3% with many groups.
        if let ([Word::Integer(..)], &[word]) = (&self.words[..], words) {
            return vec![crate::Value::I64(word), crate::Value::I64(sum)];
        }
        // The sum is last and already there. The loop replaces the others.
        let mut row = vec![crate::Value::I64(sum); self.columns() + 1];
        for (word, &number) in self.words.iter().zip(words) {
            match word {
                Word::Integer(place, _) => row[*place] = crate::Value::I64(number),
                Word::Codes(columns) => {
                    let mut rest = number as u64;
                    for (place, d) in columns.iter().rev() {
                        let size = d.values().len() as u64;
                        let value = &d.values()[(rest % size) as usize];
                        row[*place] = crate::Value::Str(value.clone());
                        rest /= size;
                    }
                }
            }
        }
        row
    }

    fn columns(&self) -> usize {
        let columns = self.words.iter().map(|word| match word {
            Word::Integer(..) => 1,
            Word::Codes(columns) => columns.len(),
        });
        columns.sum()
    }

    /// The address of each column, as `emit_columns` expects them.
    pub fn addresses(&self) -> Vec<*const u8> {
        let mut addresses = vec![];
        for word in &self.words {
            match word {
                Word::Integer(_, values) => addresses.push(values.as_ptr().cast()),
                Word::Codes(columns) => {
                    addresses.extend(columns.iter().map(|(_, d)| d.codes().as_ptr().cast::<u8>()));
                }
            }
        }
        addresses
    }

    /// Loads the column addresses from the list at `addresses`.
    pub fn emit_columns(&self, b: &mut FunctionBuilder, addresses: ir::Value) -> Vec<ir::Value> {
        let pointer = b.func.dfg.value_type(addresses);
        let offsets = (0..self.columns()).map(|i| (i * size_of::<*const u8>()) as i32);
        offsets
            .map(|offset| b.ins().load(pointer, MemFlagsData::trusted(), addresses, offset))
            .collect()
    }

    /// The words of the row whose `i64` values are `at` bytes into their columns.
    pub fn emit(
        &self,
        b: &mut FunctionBuilder,
        columns: &[ir::Value],
        at: ir::Value,
    ) -> Vec<ir::Value> {
        let memory = MemFlagsData::trusted();
        let mut addresses = columns.iter();
        let mut next = || *addresses.next().expect("`emit_columns` loaded one per column");
        let mut words = vec![];
        for word in &self.words {
            words.push(match word {
                Word::Integer(..) => {
                    let address = b.ins().iadd(next(), at);
                    b.ins().load(types::I64, memory, address, 0)
                }
                Word::Codes(columns) => {
                    // A code is half as wide as an `i64`.
                    let code_at = b.ins().ushr_imm_u(at, 1);
                    let mut number = None;
                    for (_, d) in columns {
                        let address = b.ins().iadd(next(), code_at);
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
                    number.expect("a word has at least one column")
                }
            });
        }
        words
    }
}
