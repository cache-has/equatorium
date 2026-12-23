//! What the differential harness does not generate for the compiled backend:
//! sums that overflow, and plans it does not support.

use equatorium::{
    Aggregate, Asterism, Backend, CmpOp, Column, Compiled, DictColumn, Error, Literal, Pred, Query,
    Reference, Table, Value, Vectorised, bind,
};

#[test]
fn integer_sum_overflow_is_an_error() {
    let sum_where = |x: Vec<i64>, op, literal| {
        let table = Asterism::from(Table::new(vec![("x", Column::I64(x))]).unwrap());
        let query = Query::new()
            .filter(Pred::cmp("x", op, Literal::I64(literal)))
            .aggregate(Aggregate::Sum("x".into()));
        Compiled.execute(&table, &bind(&table, &query).unwrap()).map(|result| result.rows())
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
    let table = Asterism::from(Table::new(vec![("x", Column::I64(vec![-1, 1, 9]))]).unwrap());
    let query = Query::new()
        .filter(Pred::cmp("x", CmpOp::Lt, Literal::I64(9)))
        .aggregate(Aggregate::Sum("x".into()));
    let result = Compiled.execute(&table, &bind(&table, &query).unwrap()).unwrap();
    assert_eq!(result.rows(), [vec![Value::I64(0)]]);
}

/// `sum(x)` grouped by `k`, over the rows where `x` is not 5.
fn grouped_sum(rows: &[(&str, i64)]) -> Result<Vec<Vec<Value>>, Error> {
    let table = Asterism::from(
        Table::new(vec![
            ("k", Column::Dict(DictColumn::from_strs(rows.iter().map(|(k, _)| k)).unwrap())),
            ("x", Column::I64(rows.iter().map(|&(_, x)| x).collect())),
        ])
        .unwrap(),
    );
    let query = Query::new()
        .filter(Pred::cmp("x", CmpOp::Ne, Literal::I64(5)))
        .group_by("k")
        .aggregate(Aggregate::Sum("x".into()));
    Compiled.execute(&table, &bind(&table, &query).unwrap()).map(|result| result.rows())
}

fn group(key: &str, sum: i64) -> Vec<Value> {
    vec![Value::Str(key.into()), Value::I64(sum)]
}

#[test]
fn a_sum_that_overflows_in_one_group_is_an_error() {
    let overflow = Err(Error::Overflow("sum(x)".into()));
    assert_eq!(grouped_sum(&[("a", 1), ("b", i64::MAX), ("a", 2), ("b", 1)]), overflow);
    // Overflow on a row that is not the last, in a group whose total would fit.
    assert_eq!(grouped_sum(&[("b", i64::MIN), ("b", -1), ("b", 1), ("a", 2)]), overflow);

    // The same values in different groups do not overflow.
    assert_eq!(
        grouped_sum(&[("a", i64::MAX), ("b", 1)]),
        Ok(vec![group("a", i64::MAX), group("b", 1)])
    );
    // The row that would overflow is filtered out.
    assert_eq!(
        grouped_sum(&[("a", i64::MAX), ("a", 5), ("b", 1)]),
        Ok(vec![group("a", i64::MAX), group("b", 1)])
    );
}

#[test]
fn a_group_appears_only_if_a_row_passed() {
    // Both sums are 0, but every row of `none` fails the filter.
    assert_eq!(
        grouped_sum(&[("none", 5), ("zero", -1), ("zero", 1), ("none", 5), ("zero", 5)]),
        Ok(vec![group("zero", 0)])
    );
}

/// Rows that stay in one group for long run in a loop of their own, which sets a
/// group aside when the next begins and must pick it up again.
#[test]
fn a_group_that_comes_back_continues_its_sum() {
    let stretch = |key, first, rest| {
        let mut rows = vec![(key, rest); 20];
        rows[0].1 = first;
        rows
    };
    let returning = |again| {
        grouped_sum(
            &[stretch("a", i64::MAX, 0), stretch("b", 5, 5), stretch("a", again, 5)].concat(),
        )
    };
    // Every row of `b` fails the filter, as do those of `a` when it comes back.
    assert_eq!(returning(5), Ok(vec![group("a", i64::MAX)]));
    assert_eq!(returning(-1), Ok(vec![group("a", i64::MAX - 1)]));
    assert_eq!(returning(1), Err(Error::Overflow("sum(x)".into())));
}

/// `sum(x)` grouped by string columns `k0`, `k1` and so on, over the rows where `x` is
/// not 5. Runs the rows as they are, and again with many rows that fail the filter after
/// them. That changes no result, but `Compiled` may then use another loop.
fn sum_by_strings(rows: &[(Vec<String>, i64)]) -> Result<Vec<Vec<Value>>, Error> {
    let run = |rows: &[(Vec<String>, i64)]| {
        let mut columns = vec![("x".to_owned(), Column::I64(rows.iter().map(|r| r.1).collect()))];
        let mut query = Query::new()
            .filter(Pred::cmp("x", CmpOp::Ne, Literal::I64(5)))
            .aggregate(Aggregate::Sum("x".into()));
        for i in 0..rows[0].0.len() {
            let key = DictColumn::from_strs(rows.iter().map(|(keys, _)| &keys[i])).unwrap();
            columns.push((format!("k{i}"), Column::Dict(key)));
            query = query.group_by(&format!("k{i}"));
        }
        let table = Asterism::from(Table::new(columns).unwrap());
        Compiled.execute(&table, &bind(&table, &query).unwrap()).map(|result| result.rows())
    };
    let failing = vec![(rows[rows.len() - 1].0.clone(), 5); 20 * rows.len()];
    let result = run(rows);
    assert_eq!(run(&[rows, &failing].concat()), result);
    result
}

/// Row `i` has `i` as its value in every one of `columns` columns, so there are
/// `rows` to the power of `columns` possible combinations.
fn diagonal(rows: i64, columns: usize) -> Vec<(Vec<String>, i64)> {
    (0..rows).map(|i| (vec![format!("{i:05}"); columns], 10 + i)).collect()
}

fn expected(rows: &[(Vec<String>, i64)]) -> Vec<Vec<Value>> {
    let row = |(keys, x): &(Vec<String>, i64)| {
        keys.iter().map(|k| Value::Str(k.clone())).chain([Value::I64(*x)]).collect()
    };
    rows.iter().map(row).collect()
}

#[test]
fn strings_group_on_both_sides_of_the_array_limit() {
    // 4096 and 4225 possible combinations, then the same with one column.
    for (rows, columns) in [(64, 2), (65, 2), (4096, 1), (4097, 1)] {
        let rows = diagonal(rows, columns);
        assert_eq!(sum_by_strings(&rows), Ok(expected(&rows)));
    }
}

#[test]
fn string_columns_may_have_more_than_2_to_the_64_combinations() {
    // 16 values in each of 16 columns: the last number is the largest u64.
    let rows = diagonal(16, 16);
    assert_eq!(sum_by_strings(&rows), Ok(expected(&rows)));
    // One more column does not fit, and is hashed beside that number.
    let rows = diagonal(16, 17);
    assert_eq!(sum_by_strings(&rows), Ok(expected(&rows)));
}

#[test]
fn a_sum_that_overflows_in_one_combination_is_an_error() {
    for size in [2, 100] {
        let mut rows = diagonal(size, 2);
        let mut cross = rows[0].clone();
        cross.0[1] = rows[1].0[1].clone();
        // Shares one value with each of two groups, and is neither of them.
        cross.1 = i64::MAX;
        rows.push(cross.clone());
        let mut sorted = rows.clone();
        sorted.sort();
        assert_eq!(sum_by_strings(&rows), Ok(expected(&sorted)));
        cross.1 = 1;
        rows.push(cross);
        assert_eq!(sum_by_strings(&rows), Err(Error::Overflow("sum(x)".into())));
    }
}

/// `sum(x)` grouped by an integer `k`, over the rows where `x` is not 5. Runs the rows
/// as they are, and again with many rows that fail the filter after them. That changes
/// no result, but `Compiled` may then use another loop.
fn sum_by_integer(rows: &[(i64, i64)]) -> Result<Vec<Vec<Value>>, Error> {
    let failing = vec![(rows[rows.len() - 1].0, 5); 20 * rows.len()];
    let result = run_sum_by_integer(rows);
    assert_eq!(run_sum_by_integer(&[rows, &failing].concat()), result);
    result
}

fn run_sum_by_integer(rows: &[(i64, i64)]) -> Result<Vec<Vec<Value>>, Error> {
    let table = Asterism::from(
        Table::new(vec![
            ("k", Column::I64(rows.iter().map(|&(k, _)| k).collect())),
            ("x", Column::I64(rows.iter().map(|&(_, x)| x).collect())),
        ])
        .unwrap(),
    );
    let query = Query::new()
        .filter(Pred::cmp("x", CmpOp::Ne, Literal::I64(5)))
        .group_by("k")
        .aggregate(Aggregate::Sum("x".into()));
    Compiled.execute(&table, &bind(&table, &query).unwrap()).map(|result| result.rows())
}

#[test]
fn a_sum_that_overflows_in_one_integer_group_is_an_error() {
    let groups = |groups: &[(i64, i64)]| {
        Ok(groups.iter().map(|&(k, sum)| vec![Value::I64(k), Value::I64(sum)]).collect())
    };
    let overflow = Err(Error::Overflow("sum(x)".into()));
    assert_eq!(sum_by_integer(&[(1, 1), (2, i64::MAX), (1, 2), (2, 1)]), overflow);
    assert_eq!(sum_by_integer(&[(2, i64::MIN), (2, -1), (2, 1), (1, 2)]), overflow);
    assert_eq!(sum_by_integer(&[(1, i64::MAX), (2, 1)]), groups(&[(1, i64::MAX), (2, 1)]));
    // The row that would overflow is filtered out.
    assert_eq!(
        sum_by_integer(&[(1, i64::MAX), (1, 5), (2, 1), (1, 5)]),
        groups(&[(1, i64::MAX), (2, 1)])
    );

    // The full group waits in the hash table while it grows. A key that fails makes the
    // range too wide for an array.
    let mut rows = vec![(1 << 40, 5), (-1, i64::MAX)];
    rows.extend((0..1000).map(|k| (k, 0)));
    rows.push((-1, 1));
    assert_eq!(sum_by_integer(&rows), overflow);
}

#[test]
fn an_integer_group_appears_only_if_a_row_passed() {
    // One of the loops starts with the first row's group already in the table.
    let zero = |k| vec![Value::I64(k), Value::I64(0)];
    assert_eq!(sum_by_integer(&[(0, 5), (7, 5)]), Ok(vec![]));
    assert_eq!(sum_by_integer(&[(7, 5), (0, 0)]), Ok(vec![zero(0)]));
    assert_eq!(sum_by_integer(&[(0, 5), (7, 0), (0, 5)]), Ok(vec![zero(7)]));
    assert_eq!(sum_by_integer(&[(0, 5), (7, 0), (0, 0)]), Ok(vec![zero(0), zero(7)]));
}

/// `sum(x)` grouped by integer columns `k0`, `k1` and so on, over the rows where `x` is
/// not 5, once as they are and once with rows that fail, as in `sum_by_strings`.
fn sum_by_integers<const N: usize>(rows: &[([i64; N], i64)]) -> Result<Vec<Vec<Value>>, Error> {
    let run = |rows: &[([i64; N], i64)]| {
        let mut columns = vec![("x".to_owned(), Column::I64(rows.iter().map(|r| r.1).collect()))];
        let mut query = Query::new()
            .filter(Pred::cmp("x", CmpOp::Ne, Literal::I64(5)))
            .aggregate(Aggregate::Sum("x".into()));
        for i in 0..N {
            columns.push((format!("k{i}"), Column::I64(rows.iter().map(|r| r.0[i]).collect())));
            query = query.group_by(&format!("k{i}"));
        }
        let table = Asterism::from(Table::new(columns).unwrap());
        Compiled.execute(&table, &bind(&table, &query).unwrap()).map(|result| result.rows())
    };
    let failing = vec![(rows[rows.len() - 1].0, 5); 20 * rows.len()];
    let result = run(rows);
    assert_eq!(run(&[rows, &failing].concat()), result);
    result
}

/// Enough keys that some meet in one part of the hash table. Each differs from the others
/// in one column only, so a loop that does not compare that column merges groups.
#[test]
fn every_column_tells_groups_apart() {
    for column in 0..3 {
        let rows: Vec<([i64; 3], i64)> = (0..20_000)
            .map(|i| {
                let mut key = [7; 3];
                key[column] = i % 10_000;
                (key, 10 + i)
            })
            .collect();
        let expected: Vec<Vec<Value>> = (0..10_000)
            .map(|i| {
                let mut row = vec![Value::I64(7); 3];
                row[column] = Value::I64(i);
                row.push(Value::I64(10_020 + 2 * i));
                row
            })
            .collect();
        assert_eq!(sum_by_integers(&rows), Ok(expected));
    }
}

/// A key of zeros looks like the key of a free slot. Each key is counted from the smallest
/// of its column, so [0, 0] is such a key. The first row fails, and makes the range too wide
/// for an array.
#[test]
fn a_key_of_zeros_is_a_key() {
    let row = |key: [i64; 2], sum| [key[0], key[1], sum].map(Value::I64).to_vec();
    let wide = ([0, 1 << 40], 5);
    assert_eq!(sum_by_integers(&[wide, ([0, 0], 5), ([0, 1], 5)]), Ok(vec![]));
    assert_eq!(sum_by_integers(&[wide, ([0, 0], 0), ([0, 1], 5)]), Ok(vec![row([0, 0], 0)]));
    assert_eq!(
        sum_by_integers(&[wide, ([0, 0], 5), ([0, 1], 2), ([1, 0], 3), ([0, 0], 4), ([0, 1], 1)]),
        Ok(vec![row([0, 0], 4), row([0, 1], 3), row([1, 0], 3)])
    );
    // It waits among others while the table grows.
    let mut rows: Vec<([i64; 2], i64)> = vec![wide];
    rows.extend((0..1000).map(|i| ([0, i], 10)));
    rows.push(([0, 0], i64::MAX));
    assert_eq!(sum_by_integers(&rows), Err(Error::Overflow("sum(x)".into())));
}

/// `sum(x)` where `x` is not 5, grouped by `keys`, from `Compiled` and `Vectorised`, each
/// checked against `Reference`.
fn agrees_with_reference(columns: Vec<(&str, Column)>, keys: &[&str]) -> Vec<Vec<Value>> {
    let table = Asterism::from(Table::new(columns).unwrap());
    let query = keys.iter().fold(
        Query::new()
            .filter(Pred::cmp("x", CmpOp::Ne, Literal::I64(5)))
            .aggregate(Aggregate::Sum("x".into())),
        |query, key| query.group_by(key),
    );
    let plan = bind(&table, &query).unwrap();
    let expected = Reference.execute(&table, &plan).unwrap();
    assert_eq!(Compiled.execute(&table, &plan).as_ref(), Ok(&expected), "compiled");
    assert_eq!(Vectorised.execute(&table, &plan).as_ref(), Ok(&expected), "vectorised");
    expected.rows()
}

#[test]
fn integers_group_on_both_sides_of_the_array_limit() {
    // Ranges of 4096 and 4097, from a negative smallest value. One row in five fails.
    for range in [4096, 4097] {
        let k: Vec<i64> = (0..range).map(|i| i * 7 % range - 2000).collect();
        let x: Vec<i64> = (0..range).map(|i| if i % 5 == 0 { 5 } else { i }).collect();
        let found =
            agrees_with_reference(vec![("k", Column::I64(k)), ("x", Column::I64(x))], &["k"]);
        assert_eq!(found.len(), (range - (range + 4) / 5) as usize);
    }
}

#[test]
fn an_integer_may_range_over_all_of_i64() {
    let wide = || Column::I64(vec![i64::MIN, 0, i64::MAX, i64::MIN, 3]);
    let x = || Column::I64(vec![1, 2, 3, 4, 5]);
    let found = agrees_with_reference(vec![("k", wide()), ("x", x())], &["k"]);
    assert_eq!(found, integers(&[&[i64::MIN, 5], &[0, 2], &[i64::MAX, 3]]).unwrap());
    // A column of one value has a base of 1, so a range of 2^64 still fits beside it.
    let one = Column::I64(vec![-9; 5]);
    let found = agrees_with_reference(vec![("one", one), ("k", wide()), ("x", x())], &["one", "k"]);
    assert_eq!(found.len(), 3);
    // Two values do not, so the wide column becomes a word of its own, either side of them.
    let two = || Column::I64(vec![1, 2, 1, 2, 2]);
    for keys in [["two", "k"], ["k", "two"]] {
        let columns = vec![("two", two()), ("k", wide()), ("x", x())];
        assert_eq!(agrees_with_reference(columns, &keys).len(), 4);
    }
}

#[test]
fn an_integer_fits_beside_strings_while_the_product_fits() {
    let strings = || Column::Dict(DictColumn::from_strs(["a", "b", "a", "b"]).unwrap());
    let x = || Column::I64(vec![1, 2, 3, 4]);
    // With 2 strings, a range of 2^63 fits in 64 bits and one more does not.
    for largest in [i64::MAX, i64::MAX - 1] {
        let k = Column::I64(vec![-1, largest, -1, 0]);
        for keys in [["s", "k"], ["k", "s"]] {
            let columns = vec![("s", strings()), ("k", k.clone()), ("x", x())];
            assert_eq!(agrees_with_reference(columns, &keys).len(), 3);
        }
    }
}

/// Aggregates over rows of a key and two values, `x` and `y`, where `x` is not 5. The key
/// is taken as an integer and as a string, for the hash table and the array. Both run
/// once as they are and once with many rows that fail the filter after them, for which
/// another loop may be used. The sample decides. A test in `src/compiled.rs` forces each.
fn aggregates(
    rows: &[(i64, i64, i64)],
    aggregates: &[Aggregate],
) -> Result<Vec<Vec<Value>>, Error> {
    let run = |rows: &[(i64, i64, i64)], key: &str| {
        let keys = rows.iter().map(|row| row.0);
        let table = Asterism::from(
            Table::new(vec![
                ("integer", Column::I64(keys.clone().collect())),
                (
                    "string",
                    Column::Dict(DictColumn::from_strs(keys.map(|k| format!("{k:04}"))).unwrap()),
                ),
                ("x", Column::I64(rows.iter().map(|row| row.1).collect())),
                ("y", Column::I64(rows.iter().map(|row| row.2).collect())),
            ])
            .unwrap(),
        );
        let filter = Pred::cmp("x", CmpOp::Ne, Literal::I64(5));
        let query = aggregates
            .iter()
            .cloned()
            .fold(Query::new().filter(filter).group_by(key), Query::aggregate);
        let mut result = Compiled.execute(&table, &bind(&table, &query).unwrap())?.rows();
        for row in &mut result {
            if let Value::Str(key) = &row[0] {
                row[0] = Value::I64(key.parse().unwrap());
            }
        }
        Ok(result)
    };
    let failing = vec![(rows[rows.len() - 1].0, 5, 0); 20 * rows.len()];
    let result = run(rows, "integer");
    for key in ["integer", "string"] {
        assert_eq!(run(rows, key), result);
        assert_eq!(run(&[rows, &failing].concat(), key), result);
    }
    result
}

fn sum(column: &str) -> Aggregate {
    Aggregate::Sum(column.into())
}

fn integers(rows: &[&[i64]]) -> Result<Vec<Vec<Value>>, Error> {
    Ok(rows.iter().map(|row| row.iter().copied().map(Value::I64).collect()).collect())
}

#[test]
fn a_group_that_comes_back_continues_its_count_and_states() {
    let rows = [(1, 7, 3), (2, 8, 4), (1, 2, 9), (2, 5, 99), (1, 4, 1), (2, 6, 4)];
    let found = aggregates(
        &rows,
        &[
            Aggregate::Count,
            sum("x"),
            Aggregate::Min("x".into()),
            Aggregate::Max("y".into()),
            Aggregate::Count,
        ],
    );
    assert_eq!(found, integers(&[&[1, 3, 13, 2, 9, 3], &[2, 2, 14, 6, 4, 2]]));
}

#[test]
fn extreme_values_are_not_taken_for_missing_ones() {
    for x in [i64::MIN, i64::MAX, 0, -1] {
        let rows = [(1, x, 0), (2, 7, 0), (1, x, 0), (2, 7, 0)];
        let both = [Aggregate::Min("x".into()), Aggregate::Max("x".into())];
        assert_eq!(aggregates(&rows, &both), integers(&[&[1, x, x], &[2, 7, 7]]));
    }
}

#[test]
fn an_overflow_names_the_first_sum_that_overflowed() {
    let overflow = |column: &str| Err(Error::Overflow(format!("sum({column})")));
    let max = i64::MAX;
    let sums = [sum("x"), Aggregate::Count, sum("y")];
    // Between rows of another group.
    let of = |rows: &[(i64, i64)]| {
        let rows: Vec<_> = rows.iter().flat_map(|&(x, y)| [(1, x, y), (2, 1, 1)]).collect();
        aggregates(&rows, &sums)
    };
    assert_eq!(of(&[(max, 1), (1, 1)]), overflow("x"));
    assert_eq!(of(&[(1, max), (1, 1)]), overflow("y"));
    // In one row, the first of the query; in two, that of the earlier row.
    assert_eq!(of(&[(max, max), (1, 1)]), overflow("x"));
    assert_eq!(of(&[(max - 1, max), (1, 1), (1, 1)]), overflow("y"));
    assert_eq!(of(&[(max, max)]), integers(&[&[1, max, 1, max], &[2, 1, 1, 1]]));
}

/// As many as there are bits to tell which overflowed.
#[test]
fn there_may_be_64_different_sums_minima_and_maxima() {
    let sum_of = |count: usize| {
        let name = |i: usize| format!("x{i:02}");
        // Only the last column overflows, and only in the second group.
        let column =
            |i| Column::I64(if i + 1 == count { vec![1, i64::MAX, 1, 1] } else { vec![1; 4] });
        let mut columns: Vec<_> = (0..count).map(|i| (name(i), column(i))).collect();
        columns.push(("key".into(), Column::I64(vec![1, 2, 1, 2])));
        let table = Asterism::from(Table::new(columns).unwrap());
        let query =
            (0..count).fold(Query::new().group_by("key"), |q, i| q.aggregate(sum(&name(i))));
        Compiled.execute(&table, &bind(&table, &query).unwrap())
    };
    assert_eq!(sum_of(2), Err(Error::Overflow("sum(x01)".into())));
    assert_eq!(sum_of(64), Err(Error::Overflow("sum(x63)".into())));
    assert!(matches!(sum_of(65), Err(Error::Unsupported(_))));
}

#[test]
fn a_query_without_aggregates_lists_its_groups() {
    let rows = [(3, 1, 0), (2, 5, 0), (1, 0, 0), (3, 2, 0)];
    assert_eq!(aggregates(&rows, &[]), integers(&[&[1], &[3]]));
}

/// Which of the rows 0, 1, 2 and so on pass, as the sum of their powers of two.
fn passing(column: Column, filter: Pred) -> i64 {
    let powers = (0..column.len()).map(|row| 1 << row).collect();
    let table =
        Asterism::from(Table::new(vec![("c", column), ("power", Column::I64(powers))]).unwrap());
    let query = Query::new().filter(filter).aggregate(Aggregate::Sum("power".into()));
    let result = Compiled.execute(&table, &bind(&table, &query).unwrap()).unwrap();
    // A sum of no rows is null; without a group-by there is always the one row.
    match result.row(0)[..] {
        [Value::Null] => 0,
        [Value::I64(sum)] => sum,
        ref row => panic!("not one i64 sum: {row:?}"),
    }
}

#[test]
fn only_not_equal_holds_for_a_nan() {
    let nan = f64::NAN;
    let column = || Column::F64(vec![1.0, nan, f64::INFINITY, -0.0, f64::NEG_INFINITY]);
    let compare = |op, literal| Pred::cmp("c", op, Literal::F64(literal));
    // Row 0 is the last digit.
    assert_eq!(passing(column(), compare(CmpOp::Eq, 1.0)), 0b00001);
    assert_eq!(passing(column(), compare(CmpOp::Ne, 1.0)), 0b11110);
    assert_eq!(passing(column(), compare(CmpOp::Lt, 1.0)), 0b11000);
    assert_eq!(passing(column(), compare(CmpOp::Ge, 1.0)), 0b00101);
    assert_eq!(passing(column(), compare(CmpOp::Eq, 0.0)), 0b01000);
    assert_eq!(passing(column(), compare(CmpOp::Ne, nan)), 0b11111);
    assert_eq!(passing(column(), compare(CmpOp::Le, nan)), 0);
    // So `not` is more than the opposite operator.
    assert_eq!(passing(column(), Pred::Not(Box::new(compare(CmpOp::Lt, 1.0)))), 0b00111);
}

#[test]
fn a_string_outside_the_dictionary_equals_none() {
    let column = || Column::Dict(DictColumn::from_strs(["b", "a", "c"]).unwrap());
    let compare = |op, literal: &str| Pred::cmp("c", op, Literal::Str(literal.into()));
    assert_eq!(passing(column(), compare(CmpOp::Eq, "a")), 0b010);
    assert_eq!(passing(column(), compare(CmpOp::Ne, "a")), 0b101);
    assert_eq!(passing(column(), compare(CmpOp::Eq, "d")), 0);
    assert_eq!(passing(column(), compare(CmpOp::Ne, "d")), 0b111);
    assert_eq!(passing(column(), Pred::Not(Box::new(compare(CmpOp::Eq, "d")))), 0b111);
}

/// More literals than there are registers.
#[test]
fn a_filter_may_have_many_comparisons() {
    let is = |value| Pred::cmp("c", CmpOp::Eq, Literal::I64(value));
    let either = |a, b| Pred::Or(Box::new(a), Box::new(b));
    let multiple_of_3 = (1..20).map(|i| is(3 * i)).fold(is(0), either);
    let expected = (0..60).step_by(3).map(|row| 1 << row).sum();
    assert_eq!(passing(Column::I64((0..60).collect()), multiple_of_3), expected);
}

/// For the hash table and the array, without and with rows that fail, as in `aggregates`.
#[test]
fn floats_aggregate_as_in_the_reference() {
    let (nan, infinity) = (f64::NAN, f64::INFINITY);
    let groups: [&[f64]; 6] = [
        &[nan, nan],
        // A NaN has a sign too.
        &[nan, 2.5, -3.5, -nan],
        &[-infinity, 7.0, infinity],
        &[-infinity, -infinity],
        &[-0.0, -1e-310, 1e-310],
        // Adding in another order would give another sum.
        &[1e16, 1.0, -1e16, 1.0],
    ];
    // The groups take turns, a row each.
    let rows: Vec<(i64, f64)> = (0..4)
        .flat_map(|turn| {
            (0..).zip(&groups).filter_map(move |(key, group)| Some((key, *group.get(turn)?)))
        })
        .collect();
    for failing in [0, 1000] {
        let mut keys: Vec<i64> = rows.iter().map(|row| row.0).collect();
        let mut values: Vec<f64> = rows.iter().map(|row| row.1).collect();
        let mut passes = vec![1; rows.len()];
        keys.resize(rows.len() + failing, 0);
        values.resize(rows.len() + failing, -infinity);
        passes.resize(rows.len() + failing, 0);
        let strings = DictColumn::from_strs(keys.iter().map(|key| key.to_string())).unwrap();
        let table = Asterism::from(
            Table::new(vec![
                ("passes", Column::I64(passes)),
                ("integer", Column::I64(keys)),
                ("string", Column::Dict(strings)),
                ("x", Column::F64(values)),
                // Not a float each, so an average must convert every value before adding.
                ("odd", Column::I64(vec![(1 << 53) + 1; rows.len() + failing])),
            ])
            .unwrap(),
        );
        for key in ["integer", "string"] {
            let query = Query::new()
                .filter(Pred::cmp("passes", CmpOp::Eq, Literal::I64(1)))
                .group_by(key)
                .aggregate(Aggregate::Sum("x".into()))
                .aggregate(Aggregate::Min("x".into()))
                .aggregate(Aggregate::Max("x".into()))
                .aggregate(Aggregate::Avg("x".into()))
                .aggregate(Aggregate::Avg("odd".into()));
            let plan = bind(&table, &query).unwrap();
            let found = Compiled.execute(&table, &plan).unwrap();
            let expected = Reference.execute(&table, &plan).unwrap();
            // As text, where a NaN equals a NaN. The sign of a zero minimum or maximum is
            // not defined, so it is left out.
            let text = |rows: &[Vec<Value>]| format!("{rows:?}").replace("-0.0", "0.0");
            assert_eq!(text(&found.rows()), text(&expected.rows()), "by {key}, {failing} failing");
        }
    }
}
