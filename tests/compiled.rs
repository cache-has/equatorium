//! What the differential harness does not generate for the compiled backend:
//! sums that overflow, and plans it does not support.

use equatorium::{
    Aggregate, Backend, CmpOp, Column, Compiled, DictColumn, Error, Literal, Pred, Query, Table,
    Value, bind,
};

#[test]
fn integer_sum_overflow_is_an_error() {
    let sum_where = |x: Vec<i64>, op, literal| {
        let table = Table::new(vec![("x", Column::I64(x))]).unwrap();
        let query = Query::new()
            .filter(Pred::cmp("x", op, Literal::I64(literal)))
            .aggregate(Aggregate::Sum("x".into()));
        Compiled.execute(&table, &bind(&table, &query).unwrap()).map(|result| result.rows)
    };
    let overflow = Err(Error::Overflow("sum(x)".into()));
    assert_eq!(sum_where(vec![i64::MAX, 0, 1], CmpOp::Ne, 5), overflow);
    assert_eq!(sum_where(vec![i64::MIN, 0, -1], CmpOp::Ne, 5), overflow);
    // The running sum overflows even though the total would fit.
    assert_eq!(sum_where(vec![i64::MAX, 1, -1], CmpOp::Ne, 5), overflow);

    // The row that would overflow is filtered out, so it must not be summed.
    let max = Ok(vec![vec![Value::I64(i64::MAX)]]);
    assert_eq!(sum_where(vec![i64::MAX, 0, 1], CmpOp::Ne, 1), max);
    assert_eq!(sum_where(vec![i64::MAX - 1, 1], CmpOp::Ne, 5), max);
}

#[test]
fn a_sum_of_zero_is_not_an_empty_result() {
    let table = Table::new(vec![("x", Column::I64(vec![-1, 1, 9]))]).unwrap();
    let query = Query::new()
        .filter(Pred::cmp("x", CmpOp::Lt, Literal::I64(9)))
        .aggregate(Aggregate::Sum("x".into()));
    let result = Compiled.execute(&table, &bind(&table, &query).unwrap()).unwrap();
    assert_eq!(result.rows, [vec![Value::I64(0)]]);
}

#[test]
fn a_plan_outside_the_shape_is_unsupported() {
    let table = Table::new(vec![
        ("i", Column::I64(vec![1])),
        ("f", Column::F64(vec![1.0])),
        ("s", Column::Dict(DictColumn::from_strs(["a"]))),
    ])
    .unwrap();
    let sum = || Aggregate::Sum("i".into());
    let i_is_1 = || Pred::cmp("i", CmpOp::Eq, Literal::I64(1));
    let filtered = || Query::new().filter(i_is_1());
    let queries = [
        Query::new().aggregate(sum()),
        Query::new().filter(Pred::cmp("f", CmpOp::Eq, Literal::F64(1.0))).aggregate(sum()),
        Query::new().filter(Pred::cmp("s", CmpOp::Eq, Literal::Str("a".into()))).aggregate(sum()),
        Query::new().filter(Pred::Not(Box::new(i_is_1()))).aggregate(sum()),
        filtered().filter(i_is_1()).aggregate(sum()),
        filtered().group_by("i").aggregate(sum()),
        filtered(),
        filtered().aggregate(sum()).aggregate(sum()),
        filtered().aggregate(Aggregate::Count),
        filtered().aggregate(Aggregate::Min("i".into())),
        filtered().aggregate(Aggregate::Sum("f".into())),
    ];
    for query in queries {
        let plan = bind(&table, &query).unwrap();
        let result = Compiled.execute(&table, &plan);
        assert!(matches!(result, Err(Error::Unsupported(_))), "{query:?} gave {result:?}");
    }
}
