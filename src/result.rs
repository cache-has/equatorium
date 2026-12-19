use std::cmp::Ordering;

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    I64(i64),
    F64(f64),
    Str(String),
}

/// Rows are sorted by group key, so two backends that agree produce equal
/// result sets regardless of the order their hash tables iterate in.
#[derive(Debug, Clone, PartialEq)]
pub struct ResultSet {
    pub columns: Vec<String>,
    pub n_keys: usize,
    pub rows: Vec<Vec<Value>>,
}

impl ResultSet {
    pub fn new(columns: Vec<String>, n_keys: usize, mut rows: Vec<Vec<Value>>) -> Self {
        rows.sort_by(|a, b| cmp_keys(&a[..n_keys], &b[..n_keys]));
        Self { columns, n_keys, rows }
    }

    /// Equality with a relative tolerance on floats: backends sum in different
    /// orders, so float aggregates legitimately differ in the last bits.
    pub fn approx_eq(&self, other: &ResultSet, rel_tol: f64) -> bool {
        self.columns == other.columns
            && self.n_keys == other.n_keys
            && self.rows.len() == other.rows.len()
            && self.rows.iter().zip(&other.rows).all(|(a, b)| {
                a.len() == b.len()
                    && a.iter().zip(b).all(|(x, y)| match (x, y) {
                        (Value::F64(x), Value::F64(y)) => {
                            x == y || (x - y).abs() <= rel_tol * x.abs().max(y.abs())
                        }
                        _ => x == y,
                    })
            })
    }
}

fn cmp_keys(a: &[Value], b: &[Value]) -> Ordering {
    for (x, y) in a.iter().zip(b) {
        let ord = match (x, y) {
            (Value::I64(x), Value::I64(y)) => x.cmp(y),
            (Value::Str(x), Value::Str(y)) => x.cmp(y),
            _ => unreachable!("group keys are I64 or Str, and a key column has one type"),
        };
        if ord != Ordering::Equal {
            return ord;
        }
    }
    Ordering::Equal
}
