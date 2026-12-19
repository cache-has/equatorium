use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DataType {
    I64,
    F64,
    Str,
}

/// Strings are stored once and referred to by code. Grouping and equality
/// filters on a string column then run on `u32`s and never touch the text.
#[derive(Debug, Clone, PartialEq)]
pub struct DictColumn {
    codes: Vec<u32>,
    values: Vec<String>,
}

impl DictColumn {
    /// Codes are assigned in first-seen order.
    pub fn from_strs<S: AsRef<str>>(items: impl IntoIterator<Item = S>) -> Self {
        let mut lookup: HashMap<String, u32> = HashMap::new();
        let mut values = Vec::new();
        let mut codes = Vec::new();
        for item in items {
            let s = item.as_ref();
            let code = match lookup.get(s) {
                Some(&code) => code,
                None => {
                    let code =
                        u32::try_from(values.len()).expect("more than u32::MAX distinct strings");
                    lookup.insert(s.to_owned(), code);
                    values.push(s.to_owned());
                    code
                }
            };
            codes.push(code);
        }
        Self { codes, values }
    }

    pub fn codes(&self) -> &[u32] {
        &self.codes
    }

    pub fn values(&self) -> &[String] {
        &self.values
    }

    pub fn code_of(&self, s: &str) -> Option<u32> {
        self.values.iter().position(|v| v == s).map(|i| i as u32)
    }
}

/// No nulls in v1: every slot holds a value.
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

    pub fn data_type(&self) -> DataType {
        match self {
            Column::I64(_) => DataType::I64,
            Column::F64(_) => DataType::F64,
            Column::Dict(_) => DataType::Str,
        }
    }
}
