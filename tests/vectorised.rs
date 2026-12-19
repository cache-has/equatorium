//! What the differential harness does not generate: integer sums that overflow,
//! and enough groups to grow the hash table several times.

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

#[test]
fn groups_keep_their_rows_as_the_hash_table_grows() {
    const GROUPS: i64 = 5000;
    // Every key comes round twice, the second time after the table has grown.
    // `high` has no low bits set, and `low` alone does not identify a group.
    let ids = || (0..2 * GROUPS).map(|row| row % GROUPS);
    let table = Table::new(vec![
        ("high", Column::I64(ids().map(|id| (id / 2) << 20).collect())),
        ("low", Column::I64(ids().map(|id| id % 2).collect())),
        ("row", Column::I64((0..2 * GROUPS).collect())),
    ])
    .unwrap();
    let query = Query::new()
        .group_by("high")
        .group_by("low")
        .aggregate(Aggregate::Count)
        .aggregate(Aggregate::Sum("row".into()));
    let plan = bind(&table, &query).unwrap();

    let expected: Vec<_> = (0..GROUPS)
        .map(|id| [(id / 2) << 20, id % 2, 2, 2 * id + GROUPS].map(Value::I64).to_vec())
        .collect();
    assert_eq!(Vectorised.execute(&table, &plan).unwrap().rows, expected);
}
