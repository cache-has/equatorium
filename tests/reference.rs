use equatorium::{
    Aggregate, Backend, CmpOp, Column, DictColumn, Error, Literal, Pred, Query, Reference,
    ResultSet, Table, Value, bind,
};

fn sales() -> Table {
    Table::new(vec![
        (
            "region",
            Column::Dict(
                DictColumn::from_strs(["west", "east", "west", "east", "north", "west"]).unwrap(),
            ),
        ),
        ("year", Column::I64(vec![2024, 2024, 2025, 2025, 2025, 2025])),
        ("units", Column::I64(vec![10, 20, 30, 40, 50, 60])),
        ("price", Column::F64(vec![1.5, 2.0, 2.5, 3.0, 3.5, 4.0])),
    ])
    .unwrap()
}

fn run(query: Query) -> ResultSet {
    let table = sales();
    let plan = bind(&table, &query).unwrap();
    Reference.execute(&table, &plan).unwrap()
}

fn s(text: &str) -> Value {
    Value::Str(text.to_owned())
}

#[test]
fn groups_by_one_dimension_sorted_by_key() {
    let result = run(Query::new()
        .group_by("region")
        .aggregate(Aggregate::Sum("units".into()))
        .aggregate(Aggregate::Count));
    assert_eq!(result.columns, ["region", "sum(units)", "count"]);
    assert_eq!(
        result.rows,
        [
            vec![s("east"), Value::I64(60), Value::I64(2)],
            vec![s("north"), Value::I64(50), Value::I64(1)],
            vec![s("west"), Value::I64(100), Value::I64(3)],
        ]
    );
}

#[test]
fn groups_by_two_dimensions() {
    let result = run(Query::new()
        .group_by("year")
        .group_by("region")
        .aggregate(Aggregate::Max("price".into())));
    assert_eq!(
        result.rows,
        [
            vec![Value::I64(2024), s("east"), Value::F64(2.0)],
            vec![Value::I64(2024), s("west"), Value::F64(1.5)],
            vec![Value::I64(2025), s("east"), Value::F64(3.0)],
            vec![Value::I64(2025), s("north"), Value::F64(3.5)],
            vec![Value::I64(2025), s("west"), Value::F64(4.0)],
        ]
    );
}

#[test]
fn filters_before_aggregating() {
    let result = run(Query::new()
        .filter(Pred::cmp("year", CmpOp::Eq, Literal::I64(2025)))
        .filter(Pred::cmp("region", CmpOp::Ne, Literal::Str("north".into())))
        .aggregate(Aggregate::Sum("units".into()))
        .aggregate(Aggregate::Avg("price".into()))
        .aggregate(Aggregate::Min("units".into())));
    assert_eq!(
        result.rows,
        [vec![Value::I64(130), Value::F64((2.5 + 3.0 + 4.0) / 3.0), Value::I64(30)]]
    );
}

#[test]
fn or_and_not_compose() {
    let cheap = Pred::cmp("price", CmpOp::Lt, Literal::F64(2.0));
    let dear = Pred::cmp("price", CmpOp::Ge, Literal::F64(4.0));
    let result = run(Query::new()
        .filter(Pred::Not(Box::new(Pred::Or(Box::new(cheap), Box::new(dear)))))
        .aggregate(Aggregate::Count));
    assert_eq!(result.rows, [vec![Value::I64(4)]]);
}

#[test]
fn string_absent_from_dictionary_matches_nothing_or_everything() {
    let eq = run(Query::new()
        .filter(Pred::cmp("region", CmpOp::Eq, Literal::Str("south".into())))
        .aggregate(Aggregate::Count));
    assert!(eq.rows.is_empty());

    let ne = run(Query::new()
        .filter(Pred::cmp("region", CmpOp::Ne, Literal::Str("south".into())))
        .aggregate(Aggregate::Count));
    assert_eq!(ne.rows, [vec![Value::I64(6)]]);
}

#[test]
fn bind_rejects_what_it_cannot_type() {
    let table = sales();
    let cases = [
        Query::new().aggregate(Aggregate::Sum("region".into())),
        Query::new().group_by("price"),
        Query::new().filter(Pred::cmp("units", CmpOp::Gt, Literal::F64(1.0))),
        Query::new().filter(Pred::cmp("region", CmpOp::Lt, Literal::Str("m".into()))),
    ];
    for query in cases {
        assert!(matches!(bind(&table, &query), Err(Error::TypeMismatch(_))), "{query:?}");
    }
    assert_eq!(
        bind(&table, &Query::new().group_by("nope")),
        Err(Error::UnknownColumn("nope".into()))
    );
}

#[test]
fn integer_sum_overflow_is_an_error() {
    let table = Table::new(vec![("x", Column::I64(vec![i64::MAX, 1]))]).unwrap();
    let plan = bind(&table, &Query::new().aggregate(Aggregate::Sum("x".into()))).unwrap();
    assert!(matches!(Reference.execute(&table, &plan), Err(Error::Overflow(_))));
}

#[test]
fn table_rejects_ragged_and_duplicate_columns() {
    let ragged = Table::new(vec![("a", Column::I64(vec![1, 2])), ("b", Column::I64(vec![1]))]);
    assert!(matches!(ragged, Err(Error::LengthMismatch { .. })));
    let dup = Table::new(vec![("a", Column::I64(vec![1])), ("a", Column::I64(vec![2]))]);
    assert_eq!(dup, Err(Error::DuplicateColumn("a".into())));
}

#[test]
fn approx_eq_tolerates_float_noise_only() {
    let make = |v: f64, n: i64| {
        ResultSet::new(vec!["s".into(), "n".into()], 0, vec![vec![Value::F64(v), Value::I64(n)]])
    };
    assert!(make(1.0, 3).approx_eq(&make(1.0 + 1e-12, 3), 1e-9));
    assert!(!make(1.0, 3).approx_eq(&make(1.001, 3), 1e-9));
    assert!(!make(1.0, 3).approx_eq(&make(1.0, 4), 1e-9));
}
