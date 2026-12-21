use std::ops::RangeInclusive;

use crate::{Column, Error};

#[derive(Debug, Clone, PartialEq)]
pub struct Table {
    names: Vec<String>,
    columns: Vec<Column>,
    /// The smallest and largest of each integer column. The table is never changed after
    /// `new`, so these cannot go stale.
    ranges: Vec<Option<(i64, i64)>>,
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
        let ranges = cols.iter().map(|column| match column {
            Column::I64(values) => {
                let (&first, rest) = values.split_first()?;
                Some(rest.iter().fold((first, first), |(min, max), &v| (min.min(v), max.max(v))))
            }
            _ => None,
        });
        Ok(Self { names, ranges: ranges.collect(), columns: cols, rows: rows.unwrap_or(0) })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn column(&self, index: usize) -> &Column {
        &self.columns[index]
    }

    /// The smallest to the largest value of an integer column, found once when the table
    /// is built. `None` for other columns and for an empty one.
    ///
    /// ```
    /// use equatorium::{Column, DictColumn, Table};
    /// let table = Table::new(vec![
    ///     ("year", Column::I64(vec![2024, 2021, 2026])),
    ///     ("price", Column::F64(vec![1.5, 2.0, 0.5])),
    ///     ("region", Column::Dict(DictColumn::from_strs(["north", "south", "east"])?)),
    /// ])?;
    /// assert_eq!(table.range(0), Some(2021..=2026));
    /// assert_eq!(table.range(1), None);
    /// assert_eq!(table.range(2), None);
    ///
    /// let wide = Table::new(vec![("id", Column::I64(vec![i64::MAX, 7, i64::MIN]))])?;
    /// assert_eq!(wide.range(0), Some(i64::MIN..=i64::MAX));
    /// let empty = Table::new(vec![("id", Column::I64(vec![]))])?;
    /// assert_eq!(empty.range(0), None);
    /// # Ok::<(), equatorium::Error>(())
    /// ```
    pub fn range(&self, index: usize) -> Option<RangeInclusive<i64>> {
        self.ranges[index].map(|(min, max)| min..=max)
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
