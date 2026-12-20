//! The columns that the filter and the aggregates of a plan read, each once per row.
//! Those of the group-by are in `key`.

use cranelift::codegen::ir;
use cranelift::prelude::*;

use crate::{Column, Table};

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

/// The addresses that `LoadedColumns::new` expects. Checks what generated code for these
/// kinds relies on: each column is of its kind and has as many rows as the table.
pub fn addresses(table: &Table, columns: &[usize], kinds: &[Kind]) -> Vec<*const u8> {
    assert_eq!(columns.len(), kinds.len());
    let address = |(&col, kind): (&usize, &Kind)| {
        let column = table.column(col);
        assert_eq!(column.len(), table.rows());
        match (column, kind) {
            (Column::I64(v), Kind::I64) => v.as_ptr().cast(),
            (Column::F64(v), Kind::F64) => v.as_ptr().cast(),
            (Column::Dict(d), Kind::Code) => d.codes().as_ptr().cast(),
            _ => unreachable!("the plan was bound to a table with other column types"),
        }
    };
    columns.iter().zip(kinds).map(address).collect()
}

/// In generated code: the address and kind of each column.
pub struct LoadedColumns<'a> {
    addresses: Vec<ir::Value>,
    kinds: &'a [Kind],
}

impl<'a> LoadedColumns<'a> {
    /// Before the loop: loads the addresses from the list at `addresses`.
    pub fn new(b: &mut FunctionBuilder, kinds: &'a [Kind], addresses: ir::Value) -> Self {
        let pointer = b.func.dfg.value_type(addresses);
        let offsets = (0..kinds.len()).map(|i| (i * size_of::<*const u8>()) as i32);
        let addresses =
            offsets.map(|offset| b.ins().load(pointer, MemFlagsData::trusted(), addresses, offset));
        Self { addresses: addresses.collect(), kinds }
    }

    pub fn len(&self) -> usize {
        self.kinds.len()
    }

    /// The value of a column in the row whose 8-byte values are `at` bytes into their
    /// columns.
    pub fn emit_value(&self, b: &mut FunctionBuilder, column: usize, at: ir::Value) -> ir::Value {
        let memory = MemFlagsData::trusted();
        let start = self.addresses[column];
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
