//! Equatorium: an analytical query engine with more than one way to run a query.
//!
//! A query is bound against an [`Asterism`] into a [`Plan`]; every backend executes the
//! same plan. [`Reference`] is the slow, obviously-correct backend that the
//! others are tested against; [`Vectorised`] interprets the plan a batch of rows
//! at a time; [`Compiled`] turns a plan into machine code. [`Engine`] chooses between the last two, as told or by itself.

mod asterism;
mod column;
mod compiled;
mod csv;
mod engine;
mod error;
mod hash;
mod plan;
mod query;
mod reference;
mod result;
mod table;
mod vectorised;

pub use asterism::Asterism;
pub use column::{Column, DataType, DictColumn};
pub use compiled::Compiled;
#[cfg(feature = "llvm")]
pub use compiled::{CompiledLlvm, Level, Steps};
pub use csv::csv_header;
pub use engine::{Engine, Execution, Mode};
pub use error::Error;
pub use plan::{BoundAgg, BoundExpr, BoundPred, NumType, Plan, bind};
pub use query::{Aggregate, ArithOp, CmpOp, Expr, Literal, Pred, Query};
pub use reference::Reference;
pub use result::{ResultSet, Value, Values};
pub use table::Table;
pub use vectorised::Vectorised;

pub trait Backend {
    fn name(&self) -> &'static str;
    fn execute(&self, asterism: &Asterism, plan: &Plan) -> Result<ResultSet, Error>;
}
