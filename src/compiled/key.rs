//! What the generated loops group by: one or more numbers per row, the words of its key.

use std::mem::offset_of;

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

    pub fn layout(&self) -> Layout {
        let words = self.words.iter().map(|word| match word {
            Word::Integer(..) => WordLayout::Integer,
            Word::Codes(columns) => WordLayout::Codes(columns.len()),
        });
        Layout(words.collect())
    }

    /// What the code from `Layout::emit` needs to know of this key's columns.
    pub fn column_arguments(&self) -> Vec<ColumnArgument> {
        let mut arguments = vec![];
        for word in &self.words {
            match word {
                Word::Integer(_, values) => {
                    arguments.push(ColumnArgument { address: values.as_ptr().cast(), size: 0 });
                }
                Word::Codes(columns) => arguments.extend(columns.iter().map(|(_, d)| {
                    ColumnArgument { address: d.codes().as_ptr().cast(), size: d.values().len() }
                })),
            }
        }
        arguments
    }
}

/// Generated code reads this, so its layout is fixed.
#[repr(C)]
pub struct ColumnArgument {
    address: *const u8,
    /// Of the dictionary. Not read for an integer column.
    size: usize,
}

/// What generated code fixes about a key: the kinds of its words. Code serves any key
/// of the same layout, whatever the table and the dictionaries.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Layout(Vec<WordLayout>);

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum WordLayout {
    Integer,
    /// Of this many columns.
    Codes(usize),
}

/// A column argument once loaded. The size only where `emit` needs it.
pub struct LoadedColumn {
    address: ir::Value,
    size: Option<ir::Value>,
}

impl Layout {
    pub fn width(&self) -> usize {
        self.0.len()
    }

    /// Loads the column arguments from the list at `arguments`.
    pub fn emit_columns(&self, b: &mut FunctionBuilder, arguments: ir::Value) -> Vec<LoadedColumn> {
        let memory = MemFlagsData::trusted();
        let pointer = b.func.dfg.value_type(arguments);
        // The first digit of a number is not multiplied, so its size is not needed.
        let digits = self.0.iter().flat_map(|word| match word {
            WordLayout::Integer => 0..1,
            WordLayout::Codes(columns) => 0..*columns,
        });
        let mut columns = vec![];
        for (i, digit) in digits.enumerate() {
            let start = i * size_of::<ColumnArgument>();
            let mut load =
                |offset| b.ins().load(pointer, memory, arguments, (start + offset) as i32);
            let address = load(offset_of!(ColumnArgument, address));
            let size = (digit > 0).then(|| load(offset_of!(ColumnArgument, size)));
            columns.push(LoadedColumn { address, size });
        }
        columns
    }

    /// The words of the row whose `i64` values are `at` bytes into their columns.
    pub fn emit(
        &self,
        b: &mut FunctionBuilder,
        columns: &[LoadedColumn],
        at: ir::Value,
    ) -> Vec<ir::Value> {
        let memory = MemFlagsData::trusted();
        let mut columns = columns.iter();
        let mut words = vec![];
        for word in &self.0 {
            let columns = columns.by_ref();
            words.push(match word {
                WordLayout::Integer => {
                    let column = columns.next().expect("`emit_columns` loaded it");
                    let address = b.ins().iadd(column.address, at);
                    b.ins().load(types::I64, memory, address, 0)
                }
                WordLayout::Codes(count) => {
                    // A code is half as wide as an `i64`.
                    let code_at = b.ins().ushr_imm_u(at, 1);
                    let mut number = None;
                    for column in columns.take(*count) {
                        let address = b.ins().iadd(column.address, code_at);
                        let code = b.ins().uload32(memory, address, 0);
                        number = Some(match (number, column.size) {
                            (Some(number), Some(size)) => {
                                let shifted = b.ins().imul(number, size);
                                b.ins().iadd(shifted, code)
                            }
                            _ => code,
                        });
                    }
                    number.expect("a word has at least one column")
                }
            });
        }
        words
    }
}
