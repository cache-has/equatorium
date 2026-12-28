//! The rules for nulls (Codd 1979), one test each, on `Reference`: the other backends
//! are checked against it by the differential harness, and here where a case is rare.

use equatorium::{
    Aggregate, ArithOp, Asterism, Backend, CmpOp, Column, Compiled, DictColumn, Error, Expr,
    Literal, Pred, Query, Reference, ResultSet, Table, Value, Vectorised, bind,
};

/// Rows 0 to 5. `a` is null in rows 1 and 4, `b` in row 2.
fn table() -> Asterism {
    Asterism::from(
        Table::with_nulls(vec![
            (
                "a",
                Column::I64(vec![1, 2, 3, 4, 5, 6]),
                Some(vec![true, false, true, true, false, true]),
            ),
            (
                "b",
                Column::I64(vec![10, 20, 30, 40, 50, 60]),
                Some(vec![true, true, false, true, true, true]),
            ),
            ("f", Column::F64(vec![f64::NAN, 1.0, 2.0, 3.0, 4.0, 5.0]), None),
        ])
        .unwrap(),
    )
}

fn run(table: &Asterism, query: Query) -> Result<ResultSet, Error> {
    Reference.execute(table, &bind(table, &query)?)
}

fn count(filter: Pred) -> i64 {
    let result = run(&table(), Query::new().filter(filter).aggregate(Aggregate::Count)).unwrap();
    match result.rows().first().map(|row| row[0].clone()) {
        Some(Value::I64(n)) => n,
        None => 0,
        other => panic!("a count is an integer, found {other:?}"),
    }
}

fn a_gt(v: i64) -> Pred {
    Pred::cmp("a", CmpOp::Gt, Literal::I64(v))
}

fn not(p: Pred) -> Pred {
    Pred::Not(Box::new(p))
}

#[test]
fn a_comparison_with_a_null_passes_no_row_and_neither_does_its_negation() {
    // a > 2 holds in rows 2, 3, 5; rows 1 and 4 are null and in neither.
    assert_eq!(count(a_gt(2)), 3);
    assert_eq!(count(not(a_gt(2))), 1);
    assert_eq!(count(Pred::cmp("a", CmpOp::Ne, Literal::I64(-1))), 4);
}

#[test]
fn and_or_not_are_three_valued() {
    let b_gt = |v| Pred::cmp("b", CmpOp::Gt, Literal::I64(v));
    // Unknown or true is true: rows 1 and 4, where `a` is null, pass with every other.
    assert_eq!(count(Pred::Or(Box::new(a_gt(0)), Box::new(b_gt(0)))), 6);
    // Unknown and false is false, so its negation is true: rows 1 and 4 pass. True and
    // unknown is unknown, and so is its negation: row 2, where `b` is null, does not.
    assert_eq!(count(not(Pred::And(Box::new(a_gt(0)), Box::new(b_gt(1000))))), 5);
    // Unknown or false is unknown, and so is its negation: only rows 0, 3 and 5 pass.
    assert_eq!(count(not(Pred::Or(Box::new(a_gt(100)), Box::new(b_gt(1000))))), 3);
}

#[test]
fn arithmetic_over_a_null_is_null() {
    let sum = Expr::arith(ArithOp::Add, Expr::column("a"), Expr::column("b"));
    let positive = Pred::compare(sum.clone(), CmpOp::Gt, Expr::Literal(Literal::I64(0)));
    // Rows 1, 2 and 4 each have a null on one side.
    assert_eq!(count(positive.clone()), 3);
    assert_eq!(count(not(positive)), 0);
}

#[test]
fn aggregates_skip_nulls_and_count_counts_rows() {
    let query = Query::new()
        .aggregate(Aggregate::Count)
        .aggregate(Aggregate::Sum("a".into()))
        .aggregate(Aggregate::Min("a".into()))
        .aggregate(Aggregate::Max("b".into()))
        .aggregate(Aggregate::Avg("a".into()));
    let result = run(&table(), query).unwrap();
    let row = [Value::I64(6), Value::I64(14), Value::I64(1), Value::I64(60), Value::F64(3.5)];
    assert_eq!(result.rows(), [row]);
}

#[test]
fn a_group_without_values_has_null_aggregates() {
    let table = Asterism::from(
        Table::with_nulls(vec![
            ("k", Column::I64(vec![1, 1, 2]), None),
            ("v", Column::I64(vec![5, 7, 9]), Some(vec![false, false, true])),
            ("x", Column::F64(vec![0.5, 1.5, 2.5]), Some(vec![false, false, true])),
        ])
        .unwrap(),
    );
    let query = Query::new()
        .group_by("k")
        .aggregate(Aggregate::Count)
        .aggregate(Aggregate::Sum("v".into()))
        .aggregate(Aggregate::Min("x".into()))
        .aggregate(Aggregate::Max("v".into()))
        .aggregate(Aggregate::Avg("v".into()));
    let result = run(&table, query).unwrap();
    let null = Value::Null;
    let empty = vec![Value::I64(1), Value::I64(2), null.clone(), null.clone(), null.clone(), null];
    let full = vec![Value::I64(2), Value::I64(1), Value::I64(9), Value::F64(2.5)];
    let full = [full, vec![Value::I64(9), Value::F64(9.0)]].concat();
    assert_eq!(result.rows(), [empty, full]);
    assert_eq!(result.validity(2), Some(&[false, true][..]));
    assert_eq!(result.validity(0), None);
}

#[test]
fn null_keys_form_one_group_after_every_value() {
    let regions = DictColumn::from_strs(["west", "east", "", "west", "east"]).unwrap();
    let table = Asterism::from(
        Table::with_nulls(vec![
            ("region", Column::Dict(regions), Some(vec![true, false, true, false, true])),
            (
                "year",
                Column::I64(vec![-5, 3, 3, -5, 9]),
                Some(vec![false, true, true, false, true]),
            ),
        ])
        .unwrap(),
    );
    let by = |key: &str| run(&table, Query::new().group_by(key).aggregate(Aggregate::Count));
    let s = |text: &str| Value::Str(text.into());
    // A null is not the empty string, and code 0 in a null row is not the first string.
    let regions = [[s(""), Value::I64(1)], [s("east"), Value::I64(1)], [s("west"), Value::I64(1)]];
    let null_region = [Value::Null, Value::I64(2)];
    assert_eq!(by("region").unwrap().rows(), [&regions[..], &[null_region]].concat());
    let years = [[Value::I64(3), Value::I64(2)], [Value::I64(9), Value::I64(1)]];
    let null_year = [Value::Null, Value::I64(2)];
    assert_eq!(by("year").unwrap().rows(), [&years[..], &[null_year]].concat());
}

#[test]
fn nan_is_a_value_and_null_is_not() {
    let table = Asterism::from(
        Table::with_nulls(vec![
            ("k", Column::I64(vec![1, 1, 2]), None),
            ("f", Column::F64(vec![f64::NAN, 0.0, 0.0]), Some(vec![true, false, false])),
        ])
        .unwrap(),
    );
    let query = Query::new().group_by("k").aggregate(Aggregate::Min("f".into()));
    // Minima ignore NaN and are infinite for a group of nothing else; a group of no
    // values at all has a null minimum.
    let rows = run(&table, query).unwrap().rows();
    assert_eq!(rows, [[Value::I64(1), Value::F64(f64::INFINITY)], [Value::I64(2), Value::Null]]);
    // `f` holds NaN in row 0, and NaN is not equal even to itself; in table() it has no
    // nulls, so 5 rows hold a value equal to themselves.
    let equal = Pred::compare(Expr::column("f"), CmpOp::Eq, Expr::column("f"));
    assert_eq!(count(equal), 5);
}

#[test]
fn a_null_row_holds_zero_and_is_outside_the_range() {
    let table = Asterism::from(
        Table::with_nulls(vec![
            ("big", Column::I64(vec![i64::MAX, 3, 4]), Some(vec![false, true, true])),
            ("all", Column::I64(vec![1, 2, 3]), Some(vec![true; 3])),
            ("none", Column::I64(vec![1, 2, 3]), Some(vec![false; 3])),
        ])
        .unwrap(),
    );
    assert_eq!(table.fact().range(0), Some(3..=4));
    assert!(!table.fact().has_nulls(1) && table.fact().has_nulls(2));
    assert_eq!(table.fact().range(2), None);
    assert_eq!(table.fact().column(0), &Column::I64(vec![0, 3, 4]));
    // i64::MAX in the null row would make this overflow; on the values it cannot.
    let times = Expr::arith(ArithOp::Mul, Expr::column("big"), Expr::Literal(Literal::I64(1000)));
    let filter = Pred::compare(times, CmpOp::Gt, Expr::Literal(Literal::I64(0)));
    let query = Query::new().filter(filter).aggregate(Aggregate::Sum("big".into()));
    assert_eq!(run(&table, query).unwrap().rows(), [[Value::I64(7)]]);
}

#[test]
fn a_validity_of_another_length_is_rejected() {
    let table = Table::with_nulls(vec![("a", Column::I64(vec![1, 2]), Some(vec![true]))]);
    assert_eq!(table, Err(Error::LengthMismatch { column: "a".into(), expected: 2, found: 1 }));
}

#[test]
fn results_with_nulls_compare_by_their_cells() {
    let make = |cells: Vec<Value>| ResultSet::new(vec!["k".into()], 1, vec![cells]);
    assert_eq!(make(vec![Value::Null]), make(vec![Value::Null]));
    assert_ne!(make(vec![Value::Null]), make(vec![Value::I64(0)]));
    assert_ne!(make(vec![Value::Str(String::new())]), make(vec![Value::Null]));
}

/// `Vectorised`'s result, which must be `Reference`'s.
fn agreed(table: &Asterism, query: &Query) -> Vec<Vec<Value>> {
    let plan = bind(table, query).unwrap();
    let expected = Reference.execute(table, &plan).unwrap();
    let found = Vectorised.execute(table, &plan).unwrap();
    assert_eq!(found, expected, "{query:?}");
    found.rows()
}

fn count_by(key: &str) -> Query {
    Query::new().group_by(key).aggregate(Aggregate::Count)
}

/// Seed 10 of `vectorised_agrees_with_reference_on_nulls`: a key column with nulls that
/// holds `i64::MAX` has no number after its largest for the null group.
#[test]
fn a_null_key_beside_the_largest_integer() {
    let ends = |values: Vec<i64>| {
        let valid = Some(vec![true, false, true, false, true]);
        Asterism::from(Table::with_nulls(vec![("k", Column::I64(values), valid)]).unwrap())
    };
    let (null, one, two) = (Value::Null, Value::I64(1), Value::I64(2));
    // Before the smallest, which is free.
    let table = ends(vec![i64::MAX, 0, 5, 0, i64::MAX]);
    let expected = [vec![Value::I64(5), one.clone()], vec![Value::I64(i64::MAX), two.clone()]];
    assert_eq!(
        agreed(&table, &count_by("k")),
        [&expected[..], &[vec![null.clone(), two.clone()]]].concat()
    );
    // Both ends held: a gap between values.
    let table = ends(vec![i64::MAX, 0, i64::MIN, 0, -1]);
    let rows = agreed(&table, &count_by("k"));
    assert_eq!(rows.last(), Some(&vec![null, two]));
    assert_eq!(rows[0], [Value::I64(i64::MIN), one]);
}

#[test]
fn null_keys_in_an_array_and_in_a_hash_table() {
    let rows = 3000;
    let valid = |every: usize| Some((0..rows).map(|row| row % every != 0).collect());
    let table = Asterism::from(
        Table::with_nulls(vec![
            // Few values: an array, the null its last digit.
            ("narrow", Column::I64((0..rows as i64).map(|row| row % 7 - 3).collect()), valid(5)),
            // Too many for an array.
            ("wide", Column::I64((0..rows as i64).map(|row| row * 1_000_003).collect()), valid(3)),
            (
                "name",
                Column::Dict(
                    DictColumn::from_strs((0..rows).map(|row| format!("{}", row % 11))).unwrap(),
                ),
                valid(7),
            ),
            ("none", Column::I64(vec![7; rows]), Some(vec![false; rows])),
            ("v", Column::I64((0..rows as i64).collect()), valid(2)),
        ])
        .unwrap(),
    );
    for keys in
        [&["narrow"][..], &["wide"], &["name"], &["none"], &["narrow", "name"], &["none", "wide"]]
    {
        let query = keys.iter().fold(Query::new(), |query, key| query.group_by(key));
        let query = query
            .filter(Pred::Not(Box::new(Pred::cmp("v", CmpOp::Lt, Literal::I64(100)))))
            .aggregate(Aggregate::Count)
            .aggregate(Aggregate::Sum("v".into()))
            .aggregate(Aggregate::Min("none".into()));
        let rows = agreed(&table, &query);
        assert!(rows.iter().any(|row| row[..keys.len()].contains(&Value::Null)), "{keys:?}");
    }
}

#[test]
fn a_global_aggregate_over_no_rows_is_one_row() {
    let empty = Asterism::from(
        Table::new(vec![("v", Column::I64(vec![])), ("f", Column::F64(vec![]))]).unwrap(),
    );
    let full = Table::new(vec![("v", Column::I64(vec![1, 2])), ("f", Column::F64(vec![0.5; 2]))]);
    let full = Asterism::from(full.unwrap());
    let none_pass = Pred::cmp("v", CmpOp::Gt, Literal::I64(5));
    let aggregates = [
        Aggregate::Count,
        Aggregate::Sum("v".into()),
        Aggregate::Min("f".into()),
        Aggregate::Max("v".into()),
        Aggregate::Avg("v".into()),
    ];
    let query = aggregates.into_iter().fold(Query::new(), Query::aggregate);
    let one_row = [[Value::I64(0), Value::Null, Value::Null, Value::Null, Value::Null]];
    let backends: [&dyn Backend; 3] = [&Reference, &Vectorised, &Compiled];
    for (table, query) in
        [(&empty, query.clone()), (&full, query.clone().filter(none_pass.clone()))]
    {
        let plan = bind(table, &query).unwrap();
        for backend in backends {
            assert_eq!(
                backend.execute(table, &plan).unwrap().rows(),
                one_row,
                "{}",
                backend.name()
            );
        }
        // With a group-by there is no group, so no row.
        let plan = bind(table, &query.clone().group_by("v")).unwrap();
        for backend in backends {
            assert!(backend.execute(table, &plan).unwrap().is_empty(), "{}", backend.name());
        }
    }
}

/// Differential seed 608: without a group-by, rows pass but every value they hold is null.
/// The one group exists, so its sum, minimum and average are null, not missing.
#[test]
fn aggregates_without_a_group_by_over_only_nulls_are_null() {
    let table = table();
    let a = || Expr::column("a");
    let query = Query::new()
        .filter(Pred::cmp("b", CmpOp::Eq, Literal::I64(20)))
        .aggregate(Aggregate::Count)
        .aggregate(Aggregate::Sum(a()))
        .aggregate(Aggregate::Min(a()))
        .aggregate(Aggregate::Avg(Expr::arith(ArithOp::Mul, a(), a())));
    let plan = bind(&table, &query).unwrap();
    let expected = [vec![Value::I64(1), Value::Null, Value::Null, Value::Null]];
    for backend in [&Reference as &dyn Backend, &Vectorised, &Compiled] {
        assert_eq!(backend.execute(&table, &plan).unwrap().rows(), expected, "{}", backend.name());
    }
}
