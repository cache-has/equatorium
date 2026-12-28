//! The query as a user writes it: names, not column indices. See `plan` for
//! the resolved form that backends execute.

use std::fmt;

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Query {
    pub filter: Option<Pred>,
    pub group_by: Vec<String>,
    pub aggregates: Vec<Aggregate>,
}

impl Query {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn filter(mut self, pred: Pred) -> Self {
        self.filter = Some(match self.filter.take() {
            Some(existing) => Pred::And(Box::new(existing), Box::new(pred)),
            None => pred,
        });
        self
    }

    pub fn group_by(mut self, column: &str) -> Self {
        self.group_by.push(column.to_owned());
        self
    }

    pub fn aggregate(mut self, aggregate: Aggregate) -> Self {
        self.aggregates.push(aggregate);
        self
    }
}

/// The values are the C ABI's `enum eqk_cmp`, by which a kernel table is indexed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CmpOp {
    Eq = 0,
    Ne = 1,
    Lt = 2,
    Le = 3,
    Gt = 4,
    Ge = 5,
}

impl CmpOp {
    /// The same comparison with its sides swapped.
    pub(crate) fn flipped(self) -> Self {
        match self {
            CmpOp::Lt => CmpOp::Gt,
            CmpOp::Le => CmpOp::Ge,
            CmpOp::Gt => CmpOp::Lt,
            CmpOp::Ge => CmpOp::Le,
            CmpOp::Eq | CmpOp::Ne => self,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Literal {
    I64(i64),
    F64(f64),
    Str(String),
}

/// The values are the C ABI's `enum eqk_arith`, by which a kernel table is indexed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ArithOp {
    Add = 0,
    Sub = 1,
    Mul = 2,
    /// Always a float result, whatever the operands.
    Div = 3,
}

/// A value computed per row. Strings take part only as a column compared with a
/// literal; arithmetic is on numbers.
#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    Column(String),
    Literal(Literal),
    Arith(ArithOp, Box<Expr>, Box<Expr>),
}

impl Expr {
    pub fn column(name: &str) -> Self {
        Expr::Column(name.to_owned())
    }

    pub fn arith(op: ArithOp, left: Expr, right: Expr) -> Self {
        Expr::Arith(op, Box::new(left), Box::new(right))
    }
}

impl From<&str> for Expr {
    fn from(column: &str) -> Self {
        Expr::column(column)
    }
}

impl From<String> for Expr {
    fn from(column: String) -> Self {
        Expr::Column(column)
    }
}

impl fmt::Display for Expr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Expr::Column(name) => write!(f, "{name}"),
            Expr::Literal(Literal::I64(v)) => write!(f, "{v}"),
            Expr::Literal(Literal::F64(v)) => write!(f, "{v:?}"),
            Expr::Literal(Literal::Str(s)) => write!(f, "{s:?}"),
            Expr::Arith(op, a, b) => {
                let op = match op {
                    ArithOp::Add => '+',
                    ArithOp::Sub => '-',
                    ArithOp::Mul => '*',
                    ArithOp::Div => '/',
                };
                write!(f, "({a} {op} {b})")
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Pred {
    Cmp { left: Expr, op: CmpOp, right: Expr },
    And(Box<Pred>, Box<Pred>),
    Or(Box<Pred>, Box<Pred>),
    Not(Box<Pred>),
}

impl Pred {
    /// The common case: a column compared with a literal.
    pub fn cmp(column: &str, op: CmpOp, value: Literal) -> Self {
        Pred::Cmp { left: Expr::column(column), op, right: Expr::Literal(value) }
    }

    /// Two computed values compared, such as `price * units > 1000`.
    ///
    /// ```
    /// use equatorium::{ArithOp, CmpOp, Column, Expr, Literal, Pred, Query, Reference, Backend, Value, bind};
    /// use equatorium::{Aggregate, Asterism, Table};
    ///
    /// let table = Asterism::from(Table::new(vec![
    ///     ("price", Column::F64(vec![2.5, 10.0, 4.0])),
    ///     ("units", Column::I64(vec![100, 200, 3])),
    /// ])?);
    /// let revenue = Expr::arith(ArithOp::Mul, Expr::column("price"), Expr::column("units"));
    /// let large = Pred::compare(revenue, CmpOp::Gt, Expr::Literal(Literal::I64(1000)));
    /// let plan = bind(&table, &Query::new().filter(large).aggregate(Aggregate::Count))?;
    /// let result = Reference.execute(&table, &plan)?;
    /// assert_eq!(result.rows(), vec![vec![Value::I64(1)]]);
    /// # Ok::<(), equatorium::Error>(())
    /// ```
    pub fn compare(left: Expr, op: CmpOp, right: Expr) -> Self {
        Pred::Cmp { left, op, right }
    }
}

/// A measure: an aggregate of a value computed per row, such as `sum(price * units)`.
/// A column name converts into an [`Expr`], so `Aggregate::Sum("units".into())` sums a
/// column.
///
/// ```
/// use equatorium::{Aggregate, ArithOp, Asterism, Backend, Column, Expr, Query, Reference, Table, Value, bind};
///
/// let sales = Asterism::from(Table::new(vec![
///     ("price", Column::I64(vec![3, 5])),
///     ("units", Column::I64(vec![10, 2])),
/// ])?);
/// let revenue = Expr::arith(ArithOp::Mul, Expr::column("price"), Expr::column("units"));
/// let plan = bind(&sales, &Query::new().aggregate(Aggregate::Sum(revenue)))?;
/// let result = Reference.execute(&sales, &plan)?;
/// assert_eq!(result.columns, ["sum(price * units)"]);
/// assert_eq!(result.rows(), vec![vec![Value::I64(40)]]);
/// # Ok::<(), equatorium::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub enum Aggregate {
    Count,
    Sum(Expr),
    Min(Expr),
    Max(Expr),
    Avg(Expr),
}
