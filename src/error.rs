use std::fmt;

#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    UnknownColumn(String),
    DuplicateColumn(String),
    LengthMismatch { column: String, expected: usize, found: usize },
    TypeMismatch(String),
    Overflow(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::UnknownColumn(name) => write!(f, "unknown column `{name}`"),
            Error::DuplicateColumn(name) => write!(f, "duplicate column `{name}`"),
            Error::LengthMismatch { column, expected, found } => {
                write!(f, "column `{column}` has {found} rows, expected {expected}")
            }
            Error::TypeMismatch(msg) => write!(f, "type mismatch: {msg}"),
            Error::Overflow(what) => write!(f, "integer overflow in {what}"),
        }
    }
}

impl std::error::Error for Error {}
