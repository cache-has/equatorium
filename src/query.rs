//! The query as a user writes it: names, not column indices. See `plan` for
//! the resolved form that backends execute.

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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Literal {
    I64(i64),
    F64(f64),
    Str(String),
}

#[derive(Debug, Clone, PartialEq)]
pub enum Pred {
    Cmp { column: String, op: CmpOp, value: Literal },
    And(Box<Pred>, Box<Pred>),
    Or(Box<Pred>, Box<Pred>),
    Not(Box<Pred>),
}

impl Pred {
    pub fn cmp(column: &str, op: CmpOp, value: Literal) -> Self {
        Pred::Cmp { column: column.to_owned(), op, value }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Aggregate {
    Count,
    Sum(String),
    Min(String),
    Max(String),
    Avg(String),
}
