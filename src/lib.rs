//! Equatorium: an analytical query engine with more than one way to run a query.
//!
//! A query is bound against a table into a [`Plan`]; every backend executes the
//! same plan. [`Reference`] is the slow, obviously-correct backend that the
//! others are tested against.

mod column;
mod error;
mod plan;
mod query;
mod reference;
mod result;
mod table;

pub use column::{Column, DataType, DictColumn};
pub use error::Error;
pub use plan::{BoundAgg, BoundPred, NumType, Plan, bind};
pub use query::{Aggregate, CmpOp, Literal, Pred, Query};
pub use reference::Reference;
pub use result::{ResultSet, Value};
pub use table::Table;

pub trait Backend {
    fn name(&self) -> &'static str;
    fn execute(&self, table: &Table, plan: &Plan) -> Result<ResultSet, Error>;
}
