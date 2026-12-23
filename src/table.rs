use std::ops::RangeInclusive;

use crate::{Column, Error};

#[derive(Debug, Clone, PartialEq)]
pub struct Table {
    names: Vec<String>,
    columns: Vec<Column>,
    /// A bit per row, 1 where the row has a value; `None` for a column without nulls, so
    /// that such a column costs nothing.
    validity: Vec<Option<Vec<u64>>>,
    /// The smallest and largest of each integer column, over the rows with values. The
    /// table is never changed after `new`, so these cannot go stale.
    ranges: Vec<Option<(i64, i64)>>,
    rows: usize,
}

impl Table {
    pub fn new<N: Into<String>>(columns: Vec<(N, Column)>) -> Result<Self, Error> {
        Self::with_nulls(columns.into_iter().map(|(name, column)| (name, column, None)).collect())
    }

    /// As `new`, with a column's rows that have a value marked `true`. A null row's value
    /// becomes 0 (code 0 for a string), whatever was given, so that a kernel may compute on
    /// it and mask the result afterwards.
    ///
    /// ```
    /// use equatorium::{Column, Table};
    /// let table = Table::with_nulls(vec![
    ///     ("units", Column::I64(vec![7, -9, 2]), Some(vec![true, false, true])),
    ///     ("year", Column::I64(vec![2024, 2025, 2026]), Some(vec![true; 3])),
    /// ])?;
    /// assert!(!table.is_valid(0, 1));
    /// assert_eq!(table.range(0), Some(2..=7));
    /// assert!(!table.has_nulls(1));
    /// # Ok::<(), equatorium::Error>(())
    /// ```
    pub fn with_nulls<N: Into<String>>(
        columns: Vec<(N, Column, Option<Vec<bool>>)>,
    ) -> Result<Self, Error> {
        let mut names: Vec<String> = Vec::with_capacity(columns.len());
        let mut cols = Vec::with_capacity(columns.len());
        let mut validity = Vec::with_capacity(columns.len());
        let mut rows = None;
        for (name, mut column, valid) in columns {
            let name = name.into();
            if names.contains(&name) {
                return Err(Error::DuplicateColumn(name));
            }
            let expected = *rows.get_or_insert(column.len());
            for found in [Some(column.len()), valid.as_ref().map(Vec::len)].into_iter().flatten() {
                if found != expected {
                    return Err(Error::LengthMismatch { column: name, expected, found });
                }
            }
            let valid = valid.filter(|valid| valid.contains(&false));
            if let Some(valid) = &valid {
                column.zero_where(valid);
            }
            names.push(name);
            cols.push(column);
            validity.push(valid.map(|valid| {
                let mut words = vec![0_u64; valid.len().div_ceil(64)];
                for row in (0..valid.len()).filter(|&row| valid[row]) {
                    words[row / 64] |= 1 << (row % 64);
                }
                words
            }));
        }
        let ranges = cols.iter().zip(&validity).map(|(column, valid)| match column {
            Column::I64(values) => (0..values.len())
                .filter(|&row| valid.as_deref().is_none_or(|words| bit(words, row)))
                .map(|row| values[row])
                .fold(None, |range, v| match range {
                    None => Some((v, v)),
                    Some((min, max)) => Some((v.min(min), v.max(max))),
                }),
            _ => None,
        });
        let ranges = ranges.collect();
        Ok(Self { names, columns: cols, validity, ranges, rows: rows.unwrap_or(0) })
    }

    /// Whether a column has a row without a value.
    pub fn has_nulls(&self, index: usize) -> bool {
        self.validity[index].is_some()
    }

    pub(crate) fn any_nulls(&self) -> bool {
        self.validity.iter().any(Option::is_some)
    }

    /// Whether a row of a column has a value.
    pub fn is_valid(&self, index: usize, row: usize) -> bool {
        self.validity[index].as_deref().is_none_or(|words| bit(words, row))
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn column(&self, index: usize) -> &Column {
        &self.columns[index]
    }

    /// The smallest to the largest value of an integer column, found once when the table
    /// is built, over the rows with values. `None` for other columns and for one with no
    /// values.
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

fn bit(words: &[u64], row: usize) -> bool {
    words[row / 64] >> (row % 64) & 1 == 1
}
