//! What the differential harness does not generate: integer sums that overflow,
//! enough groups to grow the hash table several times, and more possible keys
//! than a `usize` can count. Also result rows in order for keys of any range.

use equatorium::{
    Aggregate, Asterism, Backend, CmpOp, Column, Compiled, DictColumn, Error, Literal, Pred, Query,
    Reference, Table, Value, Vectorised, bind,
};

#[test]
fn integer_sum_overflow_across_batches_is_an_error() {
    let mut x = vec![0; 5000];
    x[0] = i64::MAX;
    x[4999] = 1;
    let table = Asterism::from(Table::new(vec![("x", Column::I64(x))]).unwrap());
    let sum = Query::new().aggregate(Aggregate::Sum("x".into()));

    let plan = bind(&table, &sum).unwrap();
    assert_eq!(Vectorised.execute(&table, &plan), Err(Error::Overflow("sum(x)".into())));

    // The row that would overflow is filtered out, so it must not be summed.
    let plan = bind(&table, &sum.filter(Pred::cmp("x", CmpOp::Ne, Literal::I64(1)))).unwrap();
    assert_eq!(Vectorised.execute(&table, &plan).unwrap().rows(), [vec![Value::I64(i64::MAX)]]);
}

#[test]
fn groups_keep_their_rows_as_the_hash_table_grows() {
    const GROUPS: i64 = 5000;
    // Every key comes round twice, the second time after the table has grown.
    // `high` has no low bits set, and `low` alone does not identify a group.
    let ids = || (0..2 * GROUPS).map(|row| row % GROUPS);
    let table = Asterism::from(
        Table::new(vec![
            ("high", Column::I64(ids().map(|id| (id / 2) << 20).collect())),
            ("low", Column::I64(ids().map(|id| id % 2).collect())),
            ("row", Column::I64((0..2 * GROUPS).collect())),
        ])
        .unwrap(),
    );
    let query = Query::new()
        .group_by("high")
        .group_by("low")
        .aggregate(Aggregate::Count)
        .aggregate(Aggregate::Sum("row".into()));
    let plan = bind(&table, &query).unwrap();

    let expected: Vec<_> = (0..GROUPS)
        .map(|id| [(id / 2) << 20, id % 2, 2, 2 * id + GROUPS].map(Value::I64).to_vec())
        .collect();
    assert_eq!(Vectorised.execute(&table, &plan).unwrap().rows(), expected);
}

#[test]
fn a_key_domain_too_large_to_count_still_groups() {
    // Six keys of 2^11 values: 2^66 possible keys, which wraps to 0 in 64 bits.
    let names: Vec<String> = (0..2048).map(|id| format!("{id:04}")).collect();
    let table = Asterism::from(
        Table::new(vec![("s", Column::Dict(DictColumn::from_strs(&names).unwrap()))]).unwrap(),
    );
    let query = (0..6).fold(Query::new(), |q, _| q.group_by("s")).aggregate(Aggregate::Count);
    let plan = bind(&table, &query).unwrap();

    let expected: Vec<_> = names
        .iter()
        .map(|name| {
            let mut row = vec![Value::Str(name.clone()); 6];
            row.push(Value::I64(1));
            row
        })
        .collect();
    assert_eq!(Vectorised.execute(&table, &plan).unwrap().rows(), expected);
}

#[test]
fn rows_are_in_order_whatever_the_range_of_the_keys() {
    let ends = [i64::MIN, -1, 0, 1, i64::MAX];
    // Two columns of 2^32 values make exactly 2^64 combinations, and one more value too many.
    let (low, high) = (i64::from(i32::MIN), i64::from(i32::MAX));
    let half = [low, -1, 0, 1, high];
    let more = [low, -1, 0, 1, high + 1];
    let one = [7_i64; 5];
    let few = [-2, -1, 0, 1, 2];
    for columns in [
        [ends, ends, few],
        [ends, one, few],
        [one, ends, few],
        [one, one, ends],
        [few, ends, few],
        [few, few, ends],
        [half, half, one],
        [half, half, few],
        [half, more, few],
        [few, few, few],
    ] {
        // Every combination, in an order that is not sorted: 48 and 125 have no common factor.
        let key = |column: usize| {
            let place = 5_usize.pow(column as u32);
            (0..125).map(|row| columns[column][row * 48 % 125 / place % 5]).collect()
        };
        let table = Table::new((0..3).map(|i| (format!("k{i}"), Column::I64(key(i)))).collect());
        let table = Asterism::from(table.unwrap());
        let query = Query::new().group_by("k0").group_by("k1").group_by("k2");
        let plan = bind(&table, &query.aggregate(Aggregate::Count)).unwrap();
        let expected = Reference.execute(&table, &plan).unwrap();
        assert_eq!(Vectorised.execute(&table, &plan).unwrap(), expected, "{columns:?}");
        assert_eq!(Compiled.execute(&table, &plan).unwrap(), expected, "{columns:?}");
    }
}

/// Found by a probe (2026-12-28): `bind` proves from one table's ranges that no integer
/// expression overflows, and a plan can run on another table. There `Vectorised` and
/// `Compiled`, whose arithmetic wraps, returned a wrapped sum where `Reference` reported the
/// overflow.
#[test]
fn a_plan_checks_its_arithmetic_on_the_table_it_runs_on() {
    use equatorium::{ArithOp, Engine, Expr, Mode};
    let small = Asterism::from(Table::new(vec![("x", Column::I64(vec![1, 2, 3]))]).unwrap());
    let large =
        Asterism::from(Table::new(vec![("x", Column::I64(vec![i64::MAX / 2 + 1, 1, 1]))]).unwrap());
    let twice = || Expr::arith(ArithOp::Mul, Expr::column("x"), Expr::Literal(Literal::I64(2)));
    let measure = Query::new().aggregate(Aggregate::Sum(twice()));
    let filter =
        Query::new().filter(Pred::compare(twice(), CmpOp::Gt, Expr::Literal(Literal::I64(0))));
    for query in [measure, filter.aggregate(Aggregate::Count)] {
        assert!(matches!(bind(&large, &query), Err(Error::Overflow(_))));
        let plan = bind(&small, &query).unwrap();
        for backend in [&Reference as &dyn Backend, &Vectorised, &Compiled] {
            let found = backend.execute(&large, &plan);
            assert!(matches!(found, Err(Error::Overflow(_))), "{}: {found:?}", backend.name());
            assert!(backend.execute(&small, &plan).is_ok(), "{}", backend.name());
        }
        let engine = Engine::new().unwrap();
        for mode in [Mode::Interpret, Mode::Compile, Mode::Auto] {
            assert!(matches!(engine.execute(&large, &plan, mode), Err(Error::Overflow(_))));
        }
    }
}

fn sum_of(values: Vec<i64>) -> (Asterism, equatorium::Plan) {
    let table = Asterism::from(Table::new(vec![("x", Column::I64(values))]).unwrap());
    let plan = bind(&table, &Query::new().aggregate(Aggregate::Sum("x".into()))).unwrap();
    (table, plan)
}

/// A sum is added without a check only where the table it runs on proves no partial sum can
/// overflow: `rows * max(|lo|, |hi|)` at most `i64::MAX`. On either side of that edge every
/// backend agrees, and an overflow past it is still reported.
#[test]
fn sums_are_checked_unless_the_table_proves_they_cannot_overflow() {
    let backends = [&Reference as &dyn Backend, &Vectorised, &Compiled];
    // 49 rows of i64::MAX / 49 sum to exactly i64::MAX: proven safe, and right.
    let (table, plan) = sum_of(vec![i64::MAX / 49; 49]);
    for backend in backends {
        let found = backend.execute(&table, &plan).unwrap().rows();
        assert_eq!(found, [vec![Value::I64(i64::MAX)]], "{}", backend.name());
    }
    // Two rows of 2^62: the bound is 2^63, one past; the sum overflows and must be caught.
    let (table, plan) = sum_of(vec![1 << 62, 1 << 62]);
    for backend in backends {
        let found = backend.execute(&table, &plan);
        assert_eq!(found, Err(Error::Overflow("sum(x)".into())), "{}", backend.name());
    }
    // Two rows of -2^62 reach i64::MIN, which fits; three do not.
    let (table, plan) = sum_of(vec![-(1 << 62); 2]);
    for backend in backends {
        let found = backend.execute(&table, &plan).unwrap().rows();
        assert_eq!(found, [vec![Value::I64(i64::MIN)]], "{}", backend.name());
    }
    let (table, plan) = sum_of(vec![-(1 << 62); 3]);
    for backend in backends {
        assert!(matches!(backend.execute(&table, &plan), Err(Error::Overflow(_))));
    }
}

/// The proof is the table's, not the plan's: a plan bound on a safe table and run on one
/// whose sum overflows reports it, and one engine's code for either is not used for the
/// other.
#[test]
fn a_sum_proven_safe_on_one_table_is_checked_on_another() {
    use equatorium::{Engine, Mode};
    let (safe, plan) = sum_of(vec![1, 2, 3]);
    let (unsafe_table, _) = sum_of(vec![i64::MAX, 1]);
    for backend in [&Reference as &dyn Backend, &Vectorised, &Compiled] {
        let found = backend.execute(&unsafe_table, &plan);
        assert_eq!(found, Err(Error::Overflow("sum(x)".into())), "{}", backend.name());
    }
    let engine = Engine::new().unwrap();
    for mode in [Mode::Compile, Mode::Interpret] {
        for _ in 0..2 {
            let found = engine.execute(&safe, &plan, mode).unwrap().result.rows();
            assert_eq!(found, [vec![Value::I64(6)]], "{mode:?}");
            let found = engine.execute(&unsafe_table, &plan, mode).map(|e| e.result);
            assert_eq!(found, Err(Error::Overflow("sum(x)".into())), "{mode:?}");
        }
    }
}
