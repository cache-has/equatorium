use crate::{Column, Error};

#[derive(Debug, Clone, PartialEq)]
pub struct Table {
    names: Vec<String>,
    columns: Vec<Column>,
    rows: usize,
}

impl Table {
    pub fn new<N: Into<String>>(columns: Vec<(N, Column)>) -> Result<Self, Error> {
        let mut names: Vec<String> = Vec::with_capacity(columns.len());
        let mut cols = Vec::with_capacity(columns.len());
        let mut rows = None;
        for (name, column) in columns {
            let name = name.into();
            if names.contains(&name) {
                return Err(Error::DuplicateColumn(name));
            }
            let expected = *rows.get_or_insert(column.len());
            if column.len() != expected {
                return Err(Error::LengthMismatch { column: name, expected, found: column.len() });
            }
            names.push(name);
            cols.push(column);
        }
        Ok(Self { names, columns: cols, rows: rows.unwrap_or(0) })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn column(&self, index: usize) -> &Column {
        &self.columns[index]
    }

    pub fn name(&self, index: usize) -> &str {
        &self.names[index]
    }

    pub fn index_of(&self, name: &str) -> Result<usize, Error> {
        self.names
            .iter()
            .position(|n| n == name)
            .ok_or_else(|| Error::UnknownColumn(name.to_owned()))
    }
}
