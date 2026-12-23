use std::fmt;

#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    UnknownColumn(String),
    DuplicateColumn(String),
    LengthMismatch {
        column: String,
        expected: usize,
        found: usize,
    },
    TypeMismatch(String),
    DuplicateDimension(String),
    /// A dimension's key that is null or not unique.
    InvalidKey(String),
    /// A string column has more distinct values than a `u32` code can name.
    TooManyStrings,
    Overflow(String),
    /// The backend cannot run this plan; another one can.
    Unsupported(String),
    /// Machine code could not be generated or loaded on this host.
    Codegen(String),
    /// The environment asks for a mode that does not exist.
    InvalidMode(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::UnknownColumn(name) => write!(f, "unknown column `{name}`"),
            Error::DuplicateColumn(name) => write!(f, "duplicate column `{name}`"),
            Error::LengthMismatch { column, expected, found } => {
                write!(f, "column `{column}` has {found} rows, expected {expected}")
            }
            Error::DuplicateDimension(name) => write!(f, "duplicate dimension `{name}`"),
            Error::InvalidKey(msg) => write!(f, "invalid key: {msg}"),
            Error::TypeMismatch(msg) => write!(f, "type mismatch: {msg}"),
            Error::TooManyStrings => write!(f, "more than u32::MAX distinct strings in a column"),
            Error::Overflow(what) => write!(f, "integer overflow in {what}"),
            Error::Unsupported(what) => write!(f, "unsupported plan: {what}"),
            Error::Codegen(msg) => write!(f, "code generation failed: {msg}"),
            Error::InvalidMode(mode) => write!(f, "EQUATORIUM_MODE is `{mode}`"),
        }
    }
}

impl std::error::Error for Error {}
