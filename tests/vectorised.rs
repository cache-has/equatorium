//! What the differential harness cannot generate: integer sums that overflow.

use equatorium::{
    Aggregate, Backend, CmpOp, Column, Error, Literal, Pred, Query, Table, Value, Vectorised, bind,
};

#[test]
fn integer_sum_overflow_across_batches_is_an_error() {
    let mut x = vec![0; 5000];
    x[0] = i64::MAX;
    x[4999] = 1;
    let table = Table::new(vec![("x", Column::I64(x))]).unwrap();
    let sum = Query::new().aggregate(Aggregate::Sum("x".into()));

    let plan = bind(&table, &sum).unwrap();
    assert_eq!(Vectorised.execute(&table, &plan), Err(Error::Overflow("sum(x)".into())));

    // The row that would overflow is filtered out, so it must not be summed.
    let plan = bind(&table, &sum.filter(Pred::cmp("x", CmpOp::Ne, Literal::I64(1)))).unwrap();
    assert_eq!(Vectorised.execute(&table, &plan).unwrap().rows, [vec![Value::I64(i64::MAX)]]);
}
