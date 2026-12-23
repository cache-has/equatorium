use std::collections::HashMap;
use std::sync::Arc;

use crate::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DataType {
    I64,
    F64,
    Str,
}

/// Strings are stored once and referred to by code. Grouping and equality
/// filters on a string column then run on `u32`s and never touch the text. The strings
/// are shared, so a result's key column refers to its table's without copying them.
#[derive(Debug, Clone, PartialEq)]
pub struct DictColumn {
    codes: Vec<u32>,
    values: Arc<[String]>,
}

impl DictColumn {
    /// Codes are in the order of the strings, so comparing two compares their strings.
    ///
    /// ```
    /// let column = equatorium::DictColumn::from_strs(["pear", "apple", "pear", "fig"])?;
    /// assert_eq!(column.values(), ["apple", "fig", "pear"]);
    /// assert_eq!(column.codes(), [2, 0, 2, 1]);
    /// assert_eq!(column.code_of("fig"), Some(1));
    /// assert_eq!(column.code_of("plum"), None);
    /// # Ok::<(), equatorium::Error>(())
    /// ```
    pub fn from_strs<S: AsRef<str>>(items: impl IntoIterator<Item = S>) -> Result<Self, Error> {
        let mut lookup: HashMap<String, u32> = HashMap::new();
        let mut values = Vec::new();
        let mut codes = Vec::new();
        for item in items {
            let s = item.as_ref();
            let code = match lookup.get(s) {
                Some(&code) => code,
                None => {
                    let code = u32::try_from(values.len()).map_err(|_| Error::TooManyStrings)?;
                    lookup.insert(s.to_owned(), code);
                    values.push(s.to_owned());
                    code
                }
            };
            codes.push(code);
        }
        // Order-preserving codes (Binnig, Hildenbrand, Faerber, SIGMOD 2009). The cost:
        // appending a string would renumber every code.
        let mut by_value: Vec<usize> = (0..values.len()).collect();
        by_value.sort_unstable_by_key(|&code| &values[code]);
        let mut sorted_code = vec![0; values.len()];
        for (new, old) in (0..).zip(by_value) {
            sorted_code[old] = new;
        }
        codes.iter_mut().for_each(|code| *code = sorted_code[*code as usize]);
        values.sort_unstable();
        Ok(Self { codes, values: values.into() })
    }

    /// Other codes into the same strings.
    pub(crate) fn sharing(&self, codes: Vec<u32>) -> Self {
        Self { codes, values: Arc::clone(&self.values) }
    }

    pub fn codes(&self) -> &[u32] {
        &self.codes
    }

    pub fn values(&self) -> &[String] {
        &self.values
    }

    pub fn code_of(&self, s: &str) -> Option<u32> {
        self.values.binary_search_by(|v| v.as_str().cmp(s)).ok().map(|i| i as u32)
    }
}

/// Every slot holds a value: which rows are null is kept beside the column, by `Table`.
#[derive(Debug, Clone, PartialEq)]
pub enum Column {
    I64(Vec<i64>),
    F64(Vec<f64>),
    Dict(DictColumn),
}

impl Column {
    pub fn len(&self) -> usize {
        match self {
            Column::I64(v) => v.len(),
            Column::F64(v) => v.len(),
            Column::Dict(d) => d.codes.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The value of every row not marked valid becomes 0, or code 0.
    pub(crate) fn zero_where(&mut self, valid: &[bool]) {
        let nulls = (0..valid.len()).filter(|&row| !valid[row]);
        match self {
            Column::I64(v) => nulls.for_each(|row| v[row] = 0),
            Column::F64(v) => nulls.for_each(|row| v[row] = 0.0),
            Column::Dict(d) => nulls.for_each(|row| d.codes[row] = 0),
        }
    }

    pub fn data_type(&self) -> DataType {
        match self {
            Column::I64(_) => DataType::I64,
            Column::F64(_) => DataType::F64,
            Column::Dict(_) => DataType::Str,
        }
    }
}
