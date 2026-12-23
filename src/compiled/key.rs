//! What the generated loops group by: one or more numbers per row, the words of its key.

use std::mem::offset_of;
use std::ops::Range;

use cranelift::codegen::ir;
use cranelift::prelude::*;

use super::MAX_ARRAY_ENTRIES;
use super::columns::{emit_through, emit_valid};
use crate::asterism::window;
use crate::table::bit;
use crate::{Asterism, Column, DictColumn};

/// A bit for each of at most 64 pairs of neighbours, set if they differ.
fn neighbours_differ<T: PartialEq>(values: &[T]) -> u64 {
    let pairs = values.windows(2).enumerate();
    pairs.fold(0, |differ, (i, pair)| differ | u64::from(pair[0] != pair[1]) << i)
}

pub struct Key<'t> {
    words: Vec<Word<'t>>,
    /// Whose columns and positions the words read.
    asterism: &'t Asterism,
}

/// Of a dimension's column, the row of its table that each fact row reads; `None` for a
/// column of the fact table.
#[derive(Clone, Copy)]
struct Through<'t>(Option<&'t [u32]>);

impl Through<'_> {
    fn row(self, row: usize) -> usize {
        self.0.map_or(row, |positions| positions[row] as usize)
    }
}

/// Of a key column with nulls: its validity, and the number a null reads as
/// (`Table::null_key`).
#[derive(Clone, Copy)]
struct Nulls<'t> {
    words: &'t [u64],
    number: i64,
}

impl Nulls<'_> {
    fn of(asterism: &Asterism, col: usize) -> Option<Nulls<'_>> {
        let words = asterism.validity_words(col)?;
        let number = asterism.null_key(col).expect("a column with nulls has one");
        Some(Nulls { words, number })
    }
}

/// The number of a row in a column, its null number where it has no value. `row` is of
/// the column's own table.
fn read(value: i64, nulls: Option<Nulls>, row: usize) -> i64 {
    match nulls {
        Some(nulls) if !bit(nulls.words, row) => nulls.number,
        _ => value,
    }
}

enum Word<'t> {
    /// A column whose range does not fit beside the digits before it, with its place in
    /// the group-by.
    Integer(usize, &'t [i64], Option<Nulls<'t>>, Through<'t>),
    /// Columns read as the digits of one number. Each digit is below its base, so
    /// different rows of digits never give the same number.
    Digits(Vec<Digit<'t>>),
}

struct Digit<'t> {
    /// In the group-by.
    place: usize,
    column: DigitColumn<'t>,
    /// How many values the digit can take, up to 2^64: a null is the one after the rest.
    base: u128,
    nulls: Option<Nulls<'t>>,
    through: Through<'t>,
}

enum DigitColumn<'t> {
    /// The base is the size of the dictionary.
    Code(&'t DictColumn),
    /// Counted from the smallest value, the second field; the base is the range.
    Integer(&'t [i64], i64),
}

impl Digit<'_> {
    fn at(&self, row: usize) -> u64 {
        let row = self.through.row(row);
        match self.column {
            DigitColumn::Code(d) => read(i64::from(d.codes()[row]), self.nulls, row) as u64,
            // In `u64`: the difference of two `i64`s can need all 64 bits.
            DigitColumn::Integer(values, smallest) => {
                (read(values[row], self.nulls, row) as u64).wrapping_sub(smallest as u64)
            }
        }
    }
}

/// How many numbers these digits can give. They are all below this.
fn combinations(digits: &[Digit]) -> u128 {
    digits.iter().map(|digit| digit.base).product()
}

impl<'t> Key<'t> {
    /// Columns in the order of the group-by. A string joins the digits, or starts a new
    /// number of them where the combinations would pass 2^64. An integer joins them if its
    /// range fits, else it is a word of its own, as is a lone integer that cannot index
    /// the array.
    pub fn new(asterism: &'t Asterism, columns: &[usize]) -> Self {
        let mut words = vec![];
        let mut digits: Vec<Digit> = vec![];
        for (place, &col) in columns.iter().enumerate() {
            let fits = |digits: &[Digit], base: u128| {
                combinations(digits).checked_mul(base).is_some_and(|n| n <= 1 << 64)
            };
            let nulls = Nulls::of(asterism, col);
            let through = Through(asterism.positions(col));
            let (column, base) = match asterism.column(col) {
                Column::I64(values) => {
                    // No range means no values, which a base of 0 says as an empty
                    // dictionary does.
                    let (smallest, base) = asterism.range(col).map_or((0, 0), |range| {
                        (*range.start(), u128::from(range.end().abs_diff(*range.start())) + 1)
                    });
                    // A null is a digit only as the one after the largest.
                    let null_digit = nulls.map(|nulls| {
                        let digit = (nulls.number as u64).wrapping_sub(smallest as u64);
                        u128::from(digit) == base
                    });
                    let base = base + u128::from(null_digit.is_some());
                    if !fits(&digits, base) || null_digit == Some(false) {
                        words.push(Word::Integer(place, values, nulls, through));
                        continue;
                    }
                    (DigitColumn::Integer(values, smallest), base)
                }
                Column::Dict(d) => {
                    // The null number of a string is the dictionary's size.
                    let base = d.values().len() as u128 + u128::from(nulls.is_some());
                    if !fits(&digits, base) {
                        words.push(Word::Digits(std::mem::take(&mut digits)));
                    }
                    (DigitColumn::Code(d), base)
                }
                Column::F64(_) => unreachable!("bind rejects float keys"),
            };
            digits.push(Digit { place, column, base, nulls, through });
        }
        if !digits.is_empty() {
            words.push(Word::Digits(digits));
        }
        // A lone integer too wide for the array is hashed as it is: as a digit it cost the
        // generated loop 4 to 9%.
        if let [Word::Digits(digits)] = &words[..]
            && let [Digit { place, column: DigitColumn::Integer(values, _), base, nulls, through }] =
                digits[..]
            && base > MAX_ARRAY_ENTRIES
        {
            words = vec![Word::Integer(place, values, nulls, through)];
        }
        Self { words, asterism }
    }

    /// How many keys there can be if the key is one word of digits, and so a number below
    /// this. `None` for any other.
    pub fn combinations(&self) -> Option<u128> {
        match &self.words[..] {
            [Word::Digits(digits)] => Some(combinations(digits)),
            _ => None,
        }
    }

    pub fn width(&self) -> usize {
        self.words.len()
    }

    pub fn rows(&self) -> usize {
        self.asterism.rows()
    }

    /// Whether the key reads this asterism: its columns, and its positions, belong to it.
    pub fn reads(&self, asterism: &Asterism) -> bool {
        std::ptr::eq(self.asterism, asterism)
    }

    /// The same words that the code from `emit` computes.
    pub fn at(&self, row: usize) -> impl Iterator<Item = i64> {
        (0..self.width()).map(move |word| self.word_at(word, row))
    }

    /// How many rows of `rows`, but the first, have another key than the row before. A
    /// column at a time over 64 neighbours, which the processor compares several at once.
    /// For the samples' estimates: a null row counts as its 0, not as a null.
    pub fn changes(&self, rows: Range<usize>) -> usize {
        let mut changes = 0;
        let mut start = rows.start;
        while start + 1 < rows.end {
            let end = rows.end.min(start + 65);
            let mut differ = 0;
            for word in &self.words {
                match word {
                    Word::Integer(_, values, _, through) => {
                        differ |= neighbours_differ(&window(values, through.0, start..end));
                    }
                    Word::Digits(digits) => {
                        for digit in digits {
                            let positions = digit.through.0;
                            differ |= match digit.column {
                                DigitColumn::Code(d) => {
                                    neighbours_differ(&window(d.codes(), positions, start..end))
                                }
                                DigitColumn::Integer(values, _) => {
                                    neighbours_differ(&window(values, positions, start..end))
                                }
                            };
                        }
                    }
                }
            }
            changes += differ.count_ones() as usize;
            start = end - 1;
        }
        changes
    }

    /// Whether two rows have different keys, as comparing their `at` would say, without
    /// making the words: the samples ask this of thousands of neighbours a query.
    pub fn differs(&self, a: usize, b: usize) -> bool {
        self.words.iter().any(|word| match word {
            Word::Integer(_, values, nulls, through) => {
                let (a, b) = (through.row(a), through.row(b));
                read(values[a], *nulls, a) != read(values[b], *nulls, b)
            }
            Word::Digits(digits) => digits.iter().any(|digit| digit.at(a) != digit.at(b)),
        })
    }

    pub fn word_at(&self, word: usize, row: usize) -> i64 {
        match &self.words[word] {
            Word::Integer(_, values, nulls, through) => {
                let row = through.row(row);
                read(values[row], *nulls, row)
            }
            // A base of 2^64 wraps to 0, but only follows digits whose bases multiply to 1,
            // which are all 0.
            Word::Digits(digits) => digits.iter().fold(0, |number: u64, digit| {
                number.wrapping_mul(digit.base as u64).wrapping_add(digit.at(row))
            }) as i64,
        }
    }

    /// Adds to `numbers` one per group-by column, in their order: the integer or the code
    /// that the words stand for.
    pub fn push_columns(&self, words: &[i64], numbers: &mut Vec<i64>) {
        let start = numbers.len();
        numbers.resize(start + self.columns(), 0);
        let numbers = &mut numbers[start..];
        for (word, &number) in self.words.iter().zip(words) {
            match word {
                Word::Integer(place, ..) => numbers[*place] = number,
                Word::Digits(digits) => {
                    let mut rest = u128::from(number as u64);
                    for digit in digits.iter().rev() {
                        let value = (rest % digit.base) as u64;
                        numbers[digit.place] = match digit.column {
                            DigitColumn::Code(_) => value as i64,
                            DigitColumn::Integer(_, smallest) => {
                                smallest.wrapping_add(value as i64)
                            }
                        };
                        rest /= digit.base;
                    }
                }
            }
        }
    }

    fn columns(&self) -> usize {
        let columns = self.words.iter().map(|word| match word {
            Word::Integer(..) => 1,
            Word::Digits(digits) => digits.len(),
        });
        columns.sum()
    }

    pub fn layout(&self) -> Layout {
        let words = self.words.iter().map(|word| match word {
            Word::Integer(_, _, nulls, through) => WordLayout::Integer(ColumnLayout {
                integer: true,
                nullable: nulls.is_some(),
                through: through.0.is_some(),
            }),
            Word::Digits(digits) => WordLayout::Digits(
                digits
                    .iter()
                    .map(|digit| ColumnLayout {
                        integer: matches!(digit.column, DigitColumn::Integer(..)),
                        nullable: digit.nulls.is_some(),
                        through: digit.through.0.is_some(),
                    })
                    .collect(),
            ),
        });
        Layout(words.collect())
    }

    /// What the code from `Layout::emit` needs to know of this key's columns.
    pub fn column_arguments(&self) -> Vec<ColumnArgument> {
        let mut arguments = vec![];
        for word in &self.words {
            match word {
                Word::Integer(_, values, nulls, through) => arguments.push(ColumnArgument {
                    address: values.as_ptr().cast(),
                    base: 0,
                    smallest: 0,
                    validity: nulls.map_or(std::ptr::null(), |nulls| nulls.words.as_ptr()),
                    null: nulls.map_or(0, |nulls| nulls.number),
                    positions: through.0.map_or(std::ptr::null(), <[u32]>::as_ptr),
                }),
                Word::Digits(digits) => {
                    arguments.extend(digits.iter().map(|digit| {
                        let (address, smallest) = match digit.column {
                            DigitColumn::Code(d) => (d.codes().as_ptr().cast(), 0),
                            DigitColumn::Integer(values, smallest) => {
                                (values.as_ptr().cast(), smallest)
                            }
                        };
                        let nulls = digit.nulls;
                        ColumnArgument {
                            address,
                            base: digit.base as u64,
                            smallest,
                            validity: nulls.map_or(std::ptr::null(), |nulls| nulls.words.as_ptr()),
                            null: nulls.map_or(0, |nulls| nulls.number),
                            positions: digit.through.0.map_or(std::ptr::null(), <[u32]>::as_ptr),
                        }
                    }));
                }
            }
        }
        arguments
    }
}

/// Generated code reads this, so its layout is fixed.
#[repr(C)]
pub struct ColumnArgument {
    address: *const u8,
    /// Of a digit, with 2^64 as 0, which multiplies the same. Not read for the first digit
    /// of a word, or for an integer that is a word of its own.
    base: u64,
    /// Of an integer digit. Not read for any other column.
    smallest: i64,
    /// Of a column with nulls, a bit for each row; not read for any other.
    validity: *const u64,
    /// The number a null reads as, of a column with nulls.
    null: i64,
    /// Of a dimension's column, the row of its table that each fact row reads; not read
    /// for any other.
    positions: *const u32,
}

/// What generated code fixes about a key: the kinds of its words, and of their digits.
/// Code serves any key of the same layout, whatever the table, the dictionaries and the
/// ranges.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Layout(Vec<WordLayout>);

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum WordLayout {
    Integer(ColumnLayout),
    Digits(Vec<ColumnLayout>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ColumnLayout {
    /// An integer and not a code.
    integer: bool,
    nullable: bool,
    /// A dimension's column, read through the positions of its members.
    through: bool,
}

/// A column argument once loaded, with what `emit` needs of it.
pub struct LoadedColumn {
    address: ir::Value,
    base: Option<ir::Value>,
    smallest: Option<ir::Value>,
    /// The validity and null number of a column with nulls.
    nulls: Option<(ir::Value, ir::Value)>,
    /// Of a dimension's column.
    positions: Option<ir::Value>,
}

impl LoadedColumn {
    /// Where the column has its 8-byte value for the fact row at `at`: there, or for a
    /// dimension's column at its member's row.
    fn place(&self, b: &mut FunctionBuilder, at: ir::Value) -> ir::Value {
        self.positions.map_or(at, |positions| emit_through(b, positions, at))
    }

    /// `value`, or the null number where the row has no value. `at` is the column's place.
    fn emit_read(&self, b: &mut FunctionBuilder, value: ir::Value, at: ir::Value) -> ir::Value {
        let Some((validity, null)) = self.nulls else { return value };
        let valid = emit_valid(b, validity, at);
        b.ins().select(valid, value, null)
    }
}

impl Layout {
    pub fn width(&self) -> usize {
        self.0.len()
    }

    /// Loads the column arguments from the list at `arguments`.
    pub fn emit_columns(&self, b: &mut FunctionBuilder, arguments: ir::Value) -> Vec<LoadedColumn> {
        let memory = MemFlagsData::trusted();
        let pointer = b.func.dfg.value_type(arguments);
        // (digit in its word, is an integer digit). The first digit of a number is not
        // multiplied, so its base is not needed.
        // An integer word's column has no smallest to subtract, as a code has none.
        let columns = self.0.iter().flat_map(|word| match word {
            WordLayout::Integer(column) => vec![(0, ColumnLayout { integer: false, ..*column })],
            WordLayout::Digits(digits) => digits.iter().copied().enumerate().collect(),
        });
        let mut loaded = vec![];
        for (i, (digit, ColumnLayout { integer, nullable, through })) in columns.enumerate() {
            let start = i * size_of::<ColumnArgument>();
            let mut load =
                |offset| b.ins().load(pointer, memory, arguments, (start + offset) as i32);
            loaded.push(LoadedColumn {
                address: load(offset_of!(ColumnArgument, address)),
                base: (digit > 0).then(|| load(offset_of!(ColumnArgument, base))),
                smallest: integer.then(|| load(offset_of!(ColumnArgument, smallest))),
                nulls: nullable.then(|| {
                    (
                        load(offset_of!(ColumnArgument, validity)),
                        load(offset_of!(ColumnArgument, null)),
                    )
                }),
                positions: through.then(|| load(offset_of!(ColumnArgument, positions))),
            });
        }
        loaded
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
                WordLayout::Integer(_) => {
                    let column = columns.next().expect("`emit_columns` loaded it");
                    let at = column.place(b, at);
                    let address = b.ins().iadd(column.address, at);
                    let value = b.ins().load(types::I64, memory, address, 0);
                    column.emit_read(b, value, at)
                }
                WordLayout::Digits(digits) => {
                    // A code is half as wide as an `i64`. Shared by the fact table's codes.
                    let code_at = digits
                        .iter()
                        .any(|column| !column.integer && !column.through)
                        .then(|| b.ins().ushr_imm_u(at, 1));
                    let mut number = None;
                    for column in columns.take(digits.len()) {
                        let place = column.place(b, at);
                        let digit = match column.smallest {
                            Some(smallest) => {
                                let address = b.ins().iadd(column.address, place);
                                let value = b.ins().load(types::I64, memory, address, 0);
                                let value = column.emit_read(b, value, place);
                                b.ins().isub(value, smallest)
                            }
                            None => {
                                let code_at = match column.positions {
                                    Some(_) => b.ins().ushr_imm_u(place, 1),
                                    None => code_at.expect("a code digit computed it"),
                                };
                                let address = b.ins().iadd(column.address, code_at);
                                let code = b.ins().uload32(memory, address, 0);
                                column.emit_read(b, code, place)
                            }
                        };
                        number = Some(match (number, column.base) {
                            (Some(number), Some(base)) => {
                                let shifted = b.ins().imul(number, base);
                                b.ins().iadd(shifted, digit)
                            }
                            _ => digit,
                        });
                    }
                    number.expect("a word has at least one digit")
                }
            });
        }
        words
    }
}
