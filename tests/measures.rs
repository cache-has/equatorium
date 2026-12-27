//! Aggregates of expressions, one rule each, on every backend: cases the differential
//! harness reaches rarely or that need a value it does not generate.

use equatorium::{
    Aggregate, ArithOp, Asterism, Backend, CmpOp, Column, Compiled, Engine, Error, Expr, Literal,
    Mode, Pred, Query, Reference, ResultSet, Table, Value, Vectorised, bind,
};

const BACKENDS: [&dyn Backend; 3] = [&Reference, &Vectorised, &Compiled];

/// Every backend's result, which must agree with `Reference`'s.
fn run(table: &Asterism, query: Query) -> Result<ResultSet, Error> {
    let plan = bind(table, &query)?;
    let expected = Reference.execute(table, &plan)?;
    for backend in BACKENDS {
        let found = backend.execute(table, &plan).unwrap();
        // Exact, NaN equal to NaN, which results' own comparison does not take.
        let cell = |v: Value| match v {
            Value::F64(x) if x.is_nan() => Value::Str("NaN".into()),
            v => v,
        };
        let cells = |r: &ResultSet| -> Vec<Vec<Value>> {
            r.rows().into_iter().map(|row| row.into_iter().map(cell).collect()).collect()
        };
        assert_eq!(cells(&expected), cells(&found), "{}", backend.name());
    }
    Ok(expected)
}

fn arith(op: ArithOp, a: Expr, b: Expr) -> Expr {
    Expr::arith(op, a, b)
}

fn col(name: &str) -> Expr {
    Expr::column(name)
}

fn int(v: i64) -> Expr {
    Expr::Literal(Literal::I64(v))
}

fn one_table(columns: Vec<(&str, Column, Option<Vec<bool>>)>) -> Asterism {
    Asterism::from(Table::with_nulls(columns).unwrap())
}

#[test]
fn a_measure_binds_up_to_the_limit_of_its_interval() {
    let table = one_table(vec![
        ("a", Column::I64(vec![1 << 31, -(1 << 31)]), None),
        ("b", Column::I64(vec![(1 << 32) - 1, 1]), None),
    ]);
    // 2^31 * (2^32 - 1) and -2^31 * (2^32 - 1) are both in `i64`.
    let product = arith(ArithOp::Mul, col("a"), col("b"));
    assert!(run(&table, Query::new().aggregate(Aggregate::Max(product.clone()))).is_ok());
    let past = arith(ArithOp::Mul, product, int(4));
    let found = run(&table, Query::new().aggregate(Aggregate::Min(past)));
    assert!(matches!(found, Err(Error::Overflow(_))), "{found:?}");
}

#[test]
fn a_measure_is_null_where_a_column_it_reads_is() {
    let table = one_table(vec![
        ("a", Column::I64(vec![1, 2, 3]), Some(vec![true, false, true])),
        ("g", Column::I64(vec![0, 1, 0]), None),
    ]);
    // Row 1 is null in `a`; `a + 5` there is null, not 5.
    let plus = arith(ArithOp::Add, col("a"), int(5));
    let query = Query::new()
        .group_by("g")
        .aggregate(Aggregate::Sum(plus.clone()))
        .aggregate(Aggregate::Avg(plus.clone()))
        .aggregate(Aggregate::Min(plus));
    let found = run(&table, query).unwrap();
    assert_eq!(
        found.rows(),
        [
            vec![Value::I64(0), Value::I64(14), Value::F64(7.0), Value::I64(6)],
            vec![Value::I64(1), Value::Null, Value::Null, Value::Null],
        ]
    );
}

#[test]
fn a_sum_does_not_see_what_an_expression_makes_of_a_null() {
    // On row 1, `b` is null and its slot 0, so `a + b + 1` there would wrap to i64::MIN,
    // which added to row 0's -10 would overflow: the row is skipped, and the sum is of
    // row 0 alone.
    let table = one_table(vec![
        ("a", Column::I64(vec![-10, i64::MAX]), None),
        ("b", Column::I64(vec![-1, -5]), Some(vec![true, false])),
    ]);
    let measure = arith(ArithOp::Add, arith(ArithOp::Add, col("a"), col("b")), int(1));
    let found = run(&table, Query::new().aggregate(Aggregate::Sum(measure))).unwrap();
    assert_eq!(found.rows(), [vec![Value::I64(-10)]]);
}

#[test]
fn a_quotient_by_zero_is_infinite_and_zero_by_zero_nan() {
    let table =
        one_table(vec![("a", Column::I64(vec![1, 0]), None), ("g", Column::I64(vec![0, 1]), None)]);
    let query =
        Query::new().group_by("g").aggregate(Aggregate::Avg(arith(ArithOp::Div, col("a"), int(0))));
    let found = run(&table, query).unwrap();
    let rows = found.rows();
    assert_eq!(rows[0][1], Value::F64(f64::INFINITY));
    assert!(matches!(rows[1][1], Value::F64(x) if x.is_nan()), "{rows:?}");
}

#[test]
fn a_measure_of_literals_alone_is_one_value_a_row() {
    let table = one_table(vec![("g", Column::I64(vec![0, 0, 1]), None)]);
    let query = Query::new()
        .group_by("g")
        .aggregate(Aggregate::Sum(arith(ArithOp::Add, int(1), int(1))))
        .aggregate(Aggregate::Count);
    let found = run(&table, query).unwrap();
    for row in found.rows() {
        let (Value::I64(sum), Value::I64(count)) = (&row[1], &row[2]) else { panic!("{row:?}") };
        assert_eq!(*sum, 2 * count);
    }
}

#[test]
fn measures_of_one_shape_keep_their_own_literals() {
    let table = one_table(vec![("a", Column::I64(vec![1, 2, 3]), None)]);
    let times = |k| arith(ArithOp::Mul, col("a"), int(k));
    let query =
        Query::new().aggregate(Aggregate::Sum(times(2))).aggregate(Aggregate::Sum(times(3)));
    let found = run(&table, query).unwrap();
    assert_eq!(found.columns, ["sum(a * 2)", "sum(a * 3)"]);
    assert_eq!(found.rows(), [vec![Value::I64(12), Value::I64(18)]]);
}

#[test]
fn a_sum_of_an_expression_still_overflows_as_a_sum() {
    let table = one_table(vec![("a", Column::I64(vec![1 << 61, 1 << 61]), None)]);
    let doubled = arith(ArithOp::Mul, col("a"), int(2));
    let plan = bind(&table, &Query::new().aggregate(Aggregate::Sum(doubled))).unwrap();
    for backend in BACKENDS {
        let found = backend.execute(&table, &plan);
        assert!(
            matches!(&found, Err(Error::Overflow(what)) if what == "sum(a * 2)"),
            "{}: {found:?}",
            backend.name()
        );
    }
}

#[test]
fn a_measure_over_an_expression_folds() {
    let engine = Engine::new().unwrap();
    let table = one_table(vec![
        ("region", Column::I64(vec![0, 0, 0, 1]), None),
        ("city", Column::I64(vec![0, 1, 1, 2]), None),
        ("price", Column::I64(vec![2, 3, 4, 5]), None),
        ("units", Column::I64(vec![10, 20, 30, 40]), Some(vec![true, true, false, true])),
    ]);
    let revenue = arith(ArithOp::Mul, col("price"), col("units"));
    let aggregates = [Aggregate::Sum(revenue.clone()), Aggregate::Avg(revenue)];
    let query = |keys: &[&str]| Query {
        filter: None,
        group_by: keys.iter().map(|k| k.to_string()).collect(),
        aggregates: aggregates.to_vec(),
    };
    let finer_plan = bind(&table, &query(&["region", "city"])).unwrap();
    let fine = engine.execute(&table, &finer_plan, Mode::Interpret).unwrap();
    let plan = bind(&table, &query(&["region"])).unwrap();
    let folded = engine.fold(&table, &plan, &finer_plan, &fine).unwrap();
    assert_eq!(folded.result, Reference.execute(&table, &plan).unwrap());
    assert_eq!(folded.result.rows()[0][1], Value::I64(80));
}

#[test]
fn a_float_sum_does_not_see_the_nan_an_expression_makes_of_nulls() {
    // On row 1 both are null and their slots 0, so `a / b` there would be NaN.
    let table = one_table(vec![
        ("a", Column::I64(vec![3, 0]), Some(vec![true, false])),
        ("b", Column::I64(vec![2, 0]), Some(vec![true, false])),
    ]);
    let quotient = arith(ArithOp::Div, col("a"), col("b"));
    let query = Query::new()
        .aggregate(Aggregate::Sum(quotient.clone()))
        .aggregate(Aggregate::Avg(quotient));
    let found = run(&table, query.clone()).unwrap();
    assert_eq!(found.rows(), [vec![Value::F64(1.5), Value::F64(1.5)]]);
    // Also through the loops that mask or select a row by the filter, which the null
    // row passes.
    let passing = Pred::compare(int(0), CmpOp::Eq, int(0));
    let found = run(&table, query.filter(passing)).unwrap();
    assert_eq!(found.rows(), [vec![Value::F64(1.5), Value::F64(1.5)]]);
}
