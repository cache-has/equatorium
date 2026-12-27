//! The columns that the filter and the aggregates of a plan read, each once per row.
//! Those of the group-by are in `key`.

use cranelift::codegen::ir;
use cranelift::prelude::*;

use crate::{Asterism, Column};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Kind {
    I64,
    F64,
    /// The codes of a string column.
    Code,
}

#[derive(Default)]
pub struct Columns {
    /// Indexes of the table's columns.
    pub in_table: Vec<usize>,
    /// What generated code fixes about them.
    pub kinds: Vec<Kind>,
}

impl Columns {
    /// The place of a column of the table in this list. Adds it if it is new.
    pub fn index_of(&mut self, col: usize, kind: Kind) -> usize {
        self.in_table.iter().position(|&known| known == col).unwrap_or_else(|| {
            self.in_table.push(col);
            self.kinds.push(kind);
            self.kinds.len() - 1
        })
    }
}

/// The addresses that `LoadedColumns::new` expects: of each column, then of the validity
/// of each that `nullable` marks, then of the positions of each that `through` marks.
/// Checks what generated code for these kinds relies on: each column is of its kind and
/// has as many rows as its table, and has a validity, a bit for each of them, where it is
/// marked; a column of a dimension has positions, one per fact row, where it is marked.
pub fn addresses(
    asterism: &Asterism,
    columns: &[usize],
    kinds: &[Kind],
    nullable: &[bool],
    through: &[bool],
) -> Vec<*const u8> {
    assert_eq!(columns.len(), kinds.len());
    assert_eq!(columns.len(), nullable.len());
    assert_eq!(columns.len(), through.len());
    let address = |(&col, kind): (&usize, &Kind)| {
        let (table, c) = asterism.table(col);
        let column = table.column(c);
        assert_eq!(column.len(), table.rows());
        match (column, kind) {
            (Column::I64(v), Kind::I64) => v.as_ptr().cast(),
            (Column::F64(v), Kind::F64) => v.as_ptr().cast(),
            (Column::Dict(d), Kind::Code) => d.codes().as_ptr().cast(),
            _ => unreachable!("the plan was bound to a table with other column types"),
        }
    };
    fn marked<'a>(columns: &'a [usize], marks: &'a [bool]) -> impl Iterator<Item = usize> + 'a {
        columns.iter().zip(marks).filter(|&(_, &marked)| marked).map(|(&col, _)| col)
    }
    let validity = marked(columns, nullable).map(|col| {
        let words = asterism.validity_words(col).expect("the column has nulls, as the shape says");
        assert_eq!(words.len(), asterism.table(col).0.rows().div_ceil(64));
        words.as_ptr().cast()
    });
    let positions = marked(columns, through).map(|col| {
        let positions = asterism.positions(col).expect("a dimension's column, as the shape says");
        assert_eq!(positions.len(), asterism.rows());
        positions.as_ptr().cast()
    });
    columns.iter().zip(kinds).map(address).chain(validity).chain(positions).collect()
}

/// In generated code: where the row of a dimension that a fact row reads has its 8-byte
/// values, from where the fact row has them, `at`, and the positions at `positions`.
pub fn emit_through(b: &mut FunctionBuilder, positions: ir::Value, at: ir::Value) -> ir::Value {
    // A position is half as wide as an 8-byte value.
    let position_at = b.ins().ushr_imm_u(at, 1);
    let address = b.ins().iadd(positions, position_at);
    let position = b.ins().uload32(MemFlagsData::trusted(), address, 0);
    b.ins().ishl_imm_u(position, 3)
}

/// In generated code: 1 if the row whose 8-byte values are `at` bytes into their columns
/// has a value, as an `i8`, from the validity at `words`.
pub fn emit_valid(b: &mut FunctionBuilder, words: ir::Value, at: ir::Value) -> ir::Value {
    let row = b.ins().ushr_imm_u(at, 3);
    // The word of 64 rows, 8 bytes each: `row / 64 * 8`.
    let word_at = b.ins().ushr_imm_u(at, 9);
    let word_at = b.ins().ishl_imm_u(word_at, 3);
    let address = b.ins().iadd(words, word_at);
    let word = b.ins().load(types::I64, MemFlagsData::trusted(), address, 0);
    let place = b.ins().band_imm_u(row, 63);
    let bit = b.ins().ushr(word, place);
    let bit = b.ins().band_imm_u(bit, 1);
    b.ins().ireduce(types::I8, bit)
}

/// In generated code: the address and kind of each column.
pub struct LoadedColumns<'a> {
    addresses: Vec<ir::Value>,
    kinds: &'a [Kind],
    /// Of the validity of each column that has nulls.
    validity: Vec<Option<ir::Value>>,
    /// Of the positions of each column of a dimension.
    positions: Vec<Option<ir::Value>>,
    /// Which columns have nulls and which are a dimension's.
    marks: (&'a [bool], &'a [bool]),
}

impl<'a> LoadedColumns<'a> {
    /// Before the loop: loads the addresses from the list at `addresses`.
    pub fn new(
        b: &mut FunctionBuilder,
        kinds: &'a [Kind],
        marks @ (nullable, through): (&'a [bool], &'a [bool]),
        addresses: ir::Value,
    ) -> Self {
        let pointer = b.func.dfg.value_type(addresses);
        let mut load = |i: usize| {
            let offset = (i * size_of::<*const u8>()) as i32;
            b.ins().load(pointer, MemFlagsData::trusted(), addresses, offset)
        };
        let columns = (0..kinds.len()).map(&mut load).collect();
        let mut next = kinds.len();
        let mut marked = |marks: &[bool]| -> Vec<Option<ir::Value>> {
            (marks.iter())
                .map(|&marked| {
                    marked.then(|| {
                        next += 1;
                        load(next - 1)
                    })
                })
                .collect()
        };
        let validity = marked(nullable);
        let positions = marked(through);
        Self { addresses: columns, kinds, validity, positions, marks }
    }

    /// Loads the addresses again, here, from the list at `addresses`, for the code that
    /// follows.
    pub fn reload(&mut self, b: &mut FunctionBuilder, addresses: ir::Value) {
        *self = Self::new(b, self.kinds, self.marks, addresses);
    }

    /// Where the column has its value for the row at `at`: there, or for a dimension's
    /// column at its member's row.
    fn place(&self, b: &mut FunctionBuilder, column: usize, at: ir::Value) -> ir::Value {
        self.positions[column].map_or(at, |positions| emit_through(b, positions, at))
    }

    /// 1 if the row has a value in the column, as an `i8`; `None` if the column has no nulls.
    pub fn emit_valid(
        &self,
        b: &mut FunctionBuilder,
        column: usize,
        at: ir::Value,
    ) -> Option<ir::Value> {
        let words = self.validity[column]?;
        let at = self.place(b, column, at);
        Some(emit_valid(b, words, at))
    }

    pub fn len(&self) -> usize {
        self.kinds.len()
    }

    /// The value of a column in the row whose 8-byte values are `at` bytes into their
    /// columns.
    pub fn emit_value(&self, b: &mut FunctionBuilder, column: usize, at: ir::Value) -> ir::Value {
        let memory = MemFlagsData::trusted();
        let start = self.addresses[column];
        let at = self.place(b, column, at);
        match self.kinds[column] {
            Kind::Code => {
                // A code is half as wide as the other types.
                let code_at = b.ins().ushr_imm_u(at, 1);
                let address = b.ins().iadd(start, code_at);
                b.ins().uload32(memory, address, 0)
            }
            kind => {
                let ty = if kind == Kind::F64 { types::F64 } else { types::I64 };
                let address = b.ins().iadd(start, at);
                b.ins().load(ty, memory, address, 0)
            }
        }
    }
}
