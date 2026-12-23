use equatorium::{
    Aggregate, ArithOp, Asterism, Backend, BoundExpr, BoundPred, CmpOp, Column, DictColumn, Error,
    Expr, Literal, Plan, Pred, Query, Reference, ResultSet, Table, Value, Vectorised, bind,
};

fn sales() -> Asterism {
    Asterism::from(
        Table::new(vec![
            (
                "region",
                Column::Dict(
                    DictColumn::from_strs(["west", "east", "west", "east", "north", "west"])
                        .unwrap(),
                ),
            ),
            ("year", Column::I64(vec![2024, 2024, 2025, 2025, 2025, 2025])),
            ("units", Column::I64(vec![10, 20, 30, 40, 50, 60])),
            ("price", Column::F64(vec![1.5, 2.0, 2.5, 3.0, 3.5, 4.0])),
        ])
        .unwrap(),
    )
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
        result.rows(),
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
        result.rows(),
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
        result.rows(),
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
    assert_eq!(result.rows(), [vec![Value::I64(4)]]);
}

#[test]
fn string_absent_from_dictionary_matches_nothing_or_everything() {
    let eq = run(Query::new()
        .filter(Pred::cmp("region", CmpOp::Eq, Literal::Str("south".into())))
        .aggregate(Aggregate::Count));
    // A count over no rows is one row of 0.
    assert_eq!(eq.rows(), [vec![Value::I64(0)]]);

    let ne = run(Query::new()
        .filter(Pred::cmp("region", CmpOp::Ne, Literal::Str("south".into())))
        .aggregate(Aggregate::Count));
    assert_eq!(ne.rows(), [vec![Value::I64(6)]]);
}

#[test]
fn bind_rejects_what_it_cannot_type() {
    let table = sales();
    let cases = [
        Query::new().aggregate(Aggregate::Sum("region".into())),
        Query::new().group_by("price"),
        Query::new().filter(Pred::cmp("units", CmpOp::Gt, Literal::Str("1".into()))),
        Query::new().filter(Pred::cmp("region", CmpOp::Lt, Literal::Str("m".into()))),
        Query::new().filter(Pred::cmp("region", CmpOp::Eq, Literal::I64(1))),
        Query::new().filter(Pred::compare(
            Expr::arith(ArithOp::Add, Expr::column("region"), int(1)),
            CmpOp::Gt,
            int(0),
        )),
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
    let table = Asterism::from(Table::new(vec![("x", Column::I64(vec![i64::MAX, 1]))]).unwrap());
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
fn string_keys_from_different_dictionaries_compare_as_strings() {
    // "aaa" is filtered out, so `Reference`'s own dictionary numbers "east" 0 where the
    // table's, which `Vectorised` shares, numbers it 1.
    let table = Asterism::from(
        Table::new(vec![
            ("region", Column::Dict(DictColumn::from_strs(["aaa", "east", "west"]).unwrap())),
            ("units", Column::I64(vec![0, 1, 1])),
        ])
        .unwrap(),
    );
    let query = Query::new()
        .filter(Pred::cmp("units", CmpOp::Gt, Literal::I64(0)))
        .group_by("region")
        .aggregate(Aggregate::Count);
    let plan = bind(&table, &query).unwrap();
    let (expected, found) = (Reference.execute(&table, &plan), Vectorised.execute(&table, &plan));
    let (expected, found) = (expected.unwrap(), found.unwrap());
    assert_eq!(expected, found);
    assert_eq!(found.rows(), [vec![s("east"), Value::I64(1)], vec![s("west"), Value::I64(1)]]);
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

fn int(v: i64) -> Expr {
    Expr::Literal(Literal::I64(v))
}

fn float(v: f64) -> Expr {
    Expr::Literal(Literal::F64(v))
}

fn col(name: &str) -> Expr {
    Expr::column(name)
}

fn arith(op: ArithOp, a: Expr, b: Expr) -> Expr {
    Expr::arith(op, a, b)
}

/// How many rows of `table` pass `pred`.
fn count(table: &Asterism, pred: Pred) -> Result<i64, Error> {
    let plan = bind(table, &Query::new().filter(pred).aggregate(Aggregate::Count))?;
    let result = Reference.execute(table, &plan)?;
    Ok(result.rows().first().map_or(0, |row| match row[0] {
        Value::I64(n) => n,
        _ => unreachable!("a count is an integer"),
    }))
}

#[test]
fn an_integer_compared_with_a_float_is_converted() {
    let table = sales();
    let units_over = |v| Pred::cmp("units", CmpOp::Gt, Literal::F64(v));
    assert_eq!(count(&table, units_over(25.5)), Ok(4));
    let swapped = Pred::compare(float(25.5), CmpOp::Lt, col("units"));
    assert_eq!(count(&table, swapped), Ok(4));
}

#[test]
fn arithmetic_in_a_filter() {
    let table = sales();
    // units * price: 15, 40, 75, 120, 175, 240.
    let revenue = || arith(ArithOp::Mul, col("units"), col("price"));
    assert_eq!(count(&table, Pred::compare(revenue(), CmpOp::Ge, int(120))), Ok(3));
    // units - year: -2014, -2004, -1995, -1985, -1975, -1965.
    let gap = arith(ArithOp::Sub, col("units"), col("year"));
    assert_eq!(count(&table, Pred::compare(gap, CmpOp::Lt, int(-1970))), Ok(5));
    // Integer division would make every one 0; this division is in floats.
    let share = arith(ArithOp::Div, col("units"), int(100));
    assert_eq!(count(&table, Pred::compare(share, CmpOp::Gt, float(0.45))), Ok(2));
}

#[test]
fn bind_rejects_integer_arithmetic_that_could_overflow() {
    let table = Asterism::from(
        Table::new(vec![("x", Column::I64(vec![i64::MAX - 1, 0, i64::MIN + 1]))]).unwrap(),
    );
    let test = |e: Expr| Pred::compare(e, CmpOp::Ne, int(0));
    // Ends exactly at the limit, so it binds.
    assert_eq!(count(&table, test(arith(ArithOp::Add, col("x"), int(1)))), Ok(3));
    assert_eq!(count(&table, test(arith(ArithOp::Sub, col("x"), int(1)))), Ok(3));
    assert_eq!(count(&table, test(arith(ArithOp::Mul, col("x"), int(-1)))), Ok(2));
    for past in [
        arith(ArithOp::Add, col("x"), int(2)),
        arith(ArithOp::Sub, col("x"), int(2)),
        arith(ArithOp::Mul, col("x"), int(2)),
        // Overflows in the corner from the smallest values, not the largest.
        arith(ArithOp::Mul, arith(ArithOp::Sub, col("x"), int(1)), int(-1)),
    ] {
        assert!(matches!(count(&table, test(past.clone())), Err(Error::Overflow(_))), "{past}");
    }
    // The same in floats cannot overflow.
    assert_eq!(count(&table, test(arith(ArithOp::Mul, col("x"), float(2.0)))), Ok(2));
    // Nothing to overflow on an empty table.
    let empty = Asterism::from(Table::new(vec![("x", Column::I64(vec![]))]).unwrap());
    assert_eq!(count(&empty, test(arith(ArithOp::Mul, col("x"), int(i64::MAX)))), Ok(0));
}

/// If `bind`'s proof were wrong, `Reference` would say so rather than wrap.
#[test]
fn reference_checks_integer_arithmetic() {
    let table = Asterism::from(Table::new(vec![("x", Column::I64(vec![i64::MAX]))]).unwrap());
    let plus_one = BoundExpr::Arith {
        op: ArithOp::Add,
        ty: equatorium::NumType::I64,
        left: Box::new(BoundExpr::ColumnI64(0)),
        right: Box::new(BoundExpr::LiteralI64(1)),
    };
    let plan = Plan {
        filter: Some(BoundPred::Compare {
            left: plus_one,
            op: CmpOp::Ne,
            right: BoundExpr::LiteralI64(0),
        }),
        keys: vec![],
        aggs: vec![equatorium::BoundAgg::Count],
        output: vec!["count".into()],
    };
    assert!(matches!(Reference.execute(&table, &plan), Err(Error::Overflow(_))));
}

#[test]
fn integers_beyond_two_to_the_53_round_to_even() {
    let big = (1_i64 << 53) + 1;
    let table = Asterism::from(Table::new(vec![("x", Column::I64(vec![big]))]).unwrap());
    // 2^53 + 1 is halfway between two floats and goes to the even one, 2^53.
    let pred = Pred::cmp("x", CmpOp::Eq, Literal::F64((1_i64 << 53) as f64));
    assert_eq!(count(&table, pred), Ok(1));
    let half = arith(ArithOp::Div, col("x"), int(2));
    assert_eq!(count(&table, Pred::compare(half, CmpOp::Eq, float((1_u64 << 52) as f64))), Ok(1));
}

#[test]
fn division_by_zero_and_nan_follow_floats() {
    let table = Asterism::from(
        Table::new(vec![
            ("x", Column::I64(vec![0, 5, -5])),
            ("f", Column::F64(vec![f64::INFINITY, 1.0, f64::NEG_INFINITY])),
        ])
        .unwrap(),
    );
    let per_zero = || arith(ArithOp::Div, col("x"), int(0));
    // inf, NaN for 0 / 0, and -inf.
    assert_eq!(count(&table, Pred::compare(per_zero(), CmpOp::Gt, float(1e300))), Ok(1));
    assert_eq!(count(&table, Pred::compare(per_zero(), CmpOp::Ne, per_zero())), Ok(1));
    // inf - inf is NaN: only `!=` holds for it.
    let less_itself = arith(ArithOp::Sub, col("f"), col("f"));
    assert_eq!(count(&table, Pred::compare(less_itself.clone(), CmpOp::Ne, float(0.0))), Ok(2));
    assert_eq!(count(&table, Pred::compare(less_itself, CmpOp::Ge, float(0.0))), Ok(1));
}
