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
    /// A hierarchy declared wrongly: no levels, a level twice or outside its dimension, or
    /// a name already taken.
    InvalidHierarchy(String),
    /// Two members, at `rows` of their dimension's table, share a value at level `finer`
    /// and differ at the level above it, `coarser`.
    NotAHierarchy {
        finer: String,
        coarser: String,
        rows: [usize; 2],
    },
    UnknownHierarchy(String),
    /// No level to drill down or roll up to.
    NoLevel(String),
    /// A string column has more distinct values than a `u32` code can name.
    TooManyStrings,
    Overflow(String),
    /// The backend cannot run this plan; another one can.
    Unsupported(String),
    /// Machine code could not be generated or loaded on this host.
    Codegen(String),
    /// The environment asks for a mode that does not exist.
    InvalidMode(String),
    /// Delimited text that does not parse, at a line counted from 1.
    Csv {
        line: usize,
        message: String,
    },
    /// A separator that is empty or holds a quote or a line ending.
    InvalidSeparator(String),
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
            Error::InvalidHierarchy(msg) => write!(f, "invalid hierarchy {msg}"),
            Error::NotAHierarchy { finer, coarser, rows: [a, b] } => write!(
                f,
                "rows {a} and {b} share a value of `{finer}` but not of `{coarser}` above it"
            ),
            Error::UnknownHierarchy(name) => write!(f, "unknown hierarchy `{name}`"),
            Error::NoLevel(msg) => write!(f, "no level: {msg}"),
            Error::TypeMismatch(msg) => write!(f, "type mismatch: {msg}"),
            Error::TooManyStrings => write!(f, "more than u32::MAX distinct strings in a column"),
            Error::Overflow(what) => write!(f, "integer overflow in {what}"),
            Error::Unsupported(what) => write!(f, "unsupported plan: {what}"),
            Error::Codegen(msg) => write!(f, "code generation failed: {msg}"),
            Error::InvalidMode(mode) => write!(f, "EQUATORIUM_MODE is `{mode}`"),
            Error::Csv { line, message } => write!(f, "line {line}: {message}"),
            Error::InvalidSeparator(s) => write!(f, "invalid separator `{s}`"),
        }
    }
}

impl std::error::Error for Error {}
