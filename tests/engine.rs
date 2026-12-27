//! Which backend an engine uses. That its results are right is for the differential
//! harness.

use std::process::Command;

use equatorium::{
    Aggregate, Asterism, CmpOp, Column, DictColumn, Engine, Error, Literal, Mode, Plan, Pred,
    Query, Table, Value, bind,
};

/// `sum(x)` where `x < pass`, with `x` evenly spread over 0..100, grouped by `key`.
fn sum(rows: i64, pass: i64, key: Option<&str>) -> (Asterism, Plan) {
    let table = Asterism::from(
        Table::new(vec![
            ("x", Column::I64((0..rows).map(|row| row * 37 % 100).collect())),
            ("few", Column::I64((0..rows).map(|row| row % 7).collect())),
            // As many values, over too wide a range for an array.
            ("few, spread", Column::I64((0..rows).map(|row| row % 7 * 1_000_003).collect())),
            ("many", Column::I64((0..rows).map(|row| row / 8).collect())),
            ("ordered", Column::I64((0..rows).map(|row| row / 200).collect())),
            (
                "long tail",
                Column::I64(
                    (0..rows).map(|row| if row % 4 == 3 { row } else { row % 10 }).collect(),
                ),
            ),
            // The key with rank n is as frequent as 1 / n, for a million ranks.
            (
                "1/rank",
                Column::I64(
                    (0..rows)
                        .map(|row| 1e6_f64.powf((row as f64 * 0.618_033_988_75).fract()) as i64)
                        .collect(),
                ),
            ),
            (
                "string",
                Column::Dict(
                    DictColumn::from_strs((0..rows).map(|row| (row % 7).to_string())).unwrap(),
                ),
            ),
        ])
        .unwrap(),
    );
    let mut query = Query::new()
        .filter(Pred::cmp("x", CmpOp::Lt, Literal::I64(pass)))
        .aggregate(Aggregate::Sum("x".into()));
    if let Some(key) = key {
        query = query.group_by(key);
    }
    let plan = bind(&table, &query).unwrap();
    (table, plan)
}

/// The backends that a new engine chooses for `runs` runs of the same query.
fn chosen(runs: usize, (table, plan): (Asterism, Plan)) -> Vec<&'static str> {
    let engine = Engine::new().unwrap();
    let run = |_| engine.execute(&table, &plan, Mode::Auto).unwrap().backend;
    (0..runs).map(run).collect()
}

#[test]
fn auto_compiles_once_enough_rows_were_scanned() {
    assert_eq!(chosen(1, sum(100_000, 50, None)), ["compiled"]);
    let small = chosen(4, sum(40_000, 50, None));
    assert_eq!(small, ["vectorised", "vectorised", "compiled", "compiled"]);
}

#[test]
fn auto_compiles_where_enough_rows_pass_for_each_group() {
    // Few rows in each group.
    assert_eq!(chosen(3, sum(200_000, 30, Some("many"))), ["vectorised"; 3]);
    // Few rows pass, but enough for a few groups, in an array or a hash table.
    assert_eq!(chosen(3, sum(200_000, 2, Some("few, spread"))), ["compiled"; 3]);
    assert_eq!(chosen(3, sum(200_000, 2, Some("few"))), ["compiled"; 3]);
    assert_eq!(chosen(3, sum(200_000, 2, Some("string"))), ["compiled"; 3]);
    // A small table where few rows pass, however often it is scanned.
    assert_eq!(chosen(120, sum(1_000, 10, None)), ["vectorised"; 120]);
}

/// On a small table, under 10,000 rows with an array and under 2,000 without a group-by,
/// the loop is worth it only if many rows pass, which `Auto` knows from earlier runs. The
/// query is hot from the 13th run of 8,000 rows, and the 100th of 1,000.
#[test]
fn auto_compiles_a_small_table_if_most_rows_passed_before() {
    let mut expected = ["vectorised"; 14];
    expected[12..].fill("compiled");
    assert_eq!(chosen(14, sum(8_000, 90, Some("few"))), expected);
    assert_eq!(chosen(14, sum(8_000, 90, Some("string"))), expected);
    assert_eq!(chosen(14, sum(8_000, 10, Some("few"))), ["vectorised"; 14]);
    let mut expected = ["vectorised"; 101];
    expected[99..].fill("compiled");
    assert_eq!(chosen(101, sum(1_000, 90, None)), expected);
    // Compiled runs count the rows that pass too, so a change of literal is seen.
    let engine = Engine::new().unwrap();
    let run = |(table, plan): (Asterism, Plan)| engine.execute(&table, &plan, Mode::Auto).unwrap();
    let mut passing = [90; 15];
    passing[13..].fill(1);
    let backends = passing.map(|pass| run(sum(8_000, pass, Some("few"))).backend);
    assert_eq!(backends[12..], ["compiled", "compiled", "vectorised"]);
}

#[test]
fn auto_compiles_a_first_run_with_few_groups() {
    assert_eq!(chosen(1, sum(200_000, 50, Some("few"))), ["compiled"]);
    assert_eq!(chosen(1, sum(200_000, 50, Some("string"))), ["compiled"]);
    // A thousand groups, each in one place, so that no sampled key is found twice.
    assert_eq!(chosen(1, sum(200_000, 50, Some("ordered"))), ["compiled"]);
}

/// Most rows have one of ten keys, and the others one each: the table must hold far more
/// groups than a look at which keys repeat suggests.
#[test]
fn auto_is_not_misled_by_rare_keys() {
    assert_eq!(chosen(1, sum(200_000, 50, Some("long tail"))), ["vectorised"]);
    assert_eq!(chosen(1, sum(200_000, 50, Some("1/rank"))), ["vectorised"]);
}

#[test]
fn only_auto_runs_a_plan_that_cannot_be_compiled() {
    // More different aggregates than generated code has room for.
    let columns: Vec<_> = (0..65).map(|i| (format!("x{i}"), Column::I64(vec![1]))).collect();
    let query = columns.iter().fold(Query::new(), |query, (name, _)| {
        query.aggregate(Aggregate::Sum(name.clone().into()))
    });
    let table = Asterism::from(Table::new(columns).unwrap());
    let plan = bind(&table, &query).unwrap();
    let engine = Engine::new().unwrap();
    assert_eq!(engine.execute(&table, &plan, Mode::Auto).unwrap().backend, "vectorised");
    let compiled = engine.execute(&table, &plan, Mode::Compile);
    assert!(matches!(compiled, Err(Error::Unsupported(_))));
}

/// With nulls an aggregate can take two states, its own and a count of its column's
/// values: 40 aggregates need 80, more than generated code has room for.
#[test]
fn auto_interprets_a_plan_of_too_many_states_for_its_nulls() {
    let rows = 100_000;
    let valid: Vec<bool> = (0..rows).map(|row| row % 3 > 0).collect();
    let columns: Vec<_> = (0..40)
        .map(|i| (format!("x{i}"), Column::I64(vec![1; rows]), Some(valid.clone())))
        .collect();
    let query = columns.iter().fold(Query::new(), |query, (name, ..)| {
        query.aggregate(Aggregate::Sum(name.clone().into()))
    });
    let table = Asterism::from(Table::with_nulls(columns).unwrap());
    let plan = bind(&table, &query).unwrap();
    let engine = Engine::new().unwrap();
    assert_eq!(engine.execute(&table, &plan, Mode::Auto).unwrap().backend, "vectorised");
    let compiled = engine.execute(&table, &plan, Mode::Compile);
    assert!(matches!(compiled, Err(Error::Unsupported(_))));
}

/// Code generated for a small dictionary must not keep its size: with a larger one it
/// would write outside an array of the old length, or give two groups one number.
#[test]
fn code_runs_again_with_other_dictionaries_and_literals() {
    let engine = Engine::new().unwrap();
    for size in [2, 60, 3, 64, 65, 1, 200] {
        // Each group is one row, and all but the first `size` rows fail.
        let strings =
            || DictColumn::from_strs((0..size * 2).map(|i| format!("{:03}", i % size))).unwrap();
        let table = Asterism::from(
            Table::new(vec![
                ("a", Column::Dict(strings())),
                ("b", Column::Dict(strings())),
                ("x", Column::I64((0..size * 2).collect())),
            ])
            .unwrap(),
        );
        let query = Query::new()
            .filter(Pred::cmp("x", CmpOp::Lt, Literal::I64(size)))
            .group_by("a")
            .group_by("b")
            .aggregate(Aggregate::Sum("x".into()));
        let plan = bind(&table, &query).unwrap();
        let expected: Vec<_> = (0..size)
            .map(|i| {
                let name = Value::Str(format!("{i:03}"));
                vec![name.clone(), name, Value::I64(i)]
            })
            .collect();
        let found = engine.execute(&table, &plan, Mode::Compile).unwrap();
        assert_eq!(found.result.rows(), expected, "{size} strings");
    }
}

#[test]
fn an_overflow_leaves_the_code_usable() {
    let engine = Engine::new().unwrap();
    let sum = |x: Vec<i64>| {
        let table = Asterism::from(Table::new(vec![("x", Column::I64(x))]).unwrap());
        let query = Query::new()
            .filter(Pred::cmp("x", CmpOp::Gt, Literal::I64(0)))
            .aggregate(Aggregate::Sum("x".into()));
        let execution = engine.execute(&table, &bind(&table, &query).unwrap(), Mode::Compile)?;
        Ok(execution.result.rows())
    };
    assert_eq!(sum(vec![1, 2]), Ok(vec![vec![Value::I64(3)]]));
    assert_eq!(sum(vec![i64::MAX, 1]), Err(Error::Overflow("sum(x)".into())));
    assert_eq!(sum(vec![1, 2]), Ok(vec![vec![Value::I64(3)]]));
}

/// The variable belongs to the process, so each value gets a process of its own: this
/// test again, which then finds the variable set.
#[test]
fn the_environment_overrides_the_mode() {
    const VARIABLE: &str = "EQUATORIUM_MODE";
    if let Ok(value) = std::env::var(VARIABLE) {
        let expected = match &*value {
            "interpret" => ["vectorised"; 3],
            "compile" => ["compiled"; 3],
            "auto" => ["vectorised"; 3],
            _ => {
                assert_eq!(Engine::new().err(), Some(Error::InvalidMode(value)));
                return;
            }
        };
        let (table, plan) = sum(1000, 50, None);
        let engine = Engine::new().unwrap();
        let run = |mode| engine.execute(&table, &plan, mode).unwrap().backend;
        assert_eq!([Mode::Interpret, Mode::Compile, Mode::Auto].map(run), expected);
        return;
    }
    for value in ["interpret", "compile", "auto", "fastest", ""] {
        let status = Command::new(std::env::current_exe().unwrap())
            .args(["the_environment_overrides_the_mode", "--exact"])
            .env(VARIABLE, value)
            .status()
            .unwrap();
        assert!(status.success(), "failed with {VARIABLE}={value}");
    }
}

/// Found by `benches/cache.rs`: with exactly as many queries as the engine keeps histories
/// of, a known query cleared them all, so none was ever run often enough to compile.
#[test]
fn a_full_history_keeps_its_queries() {
    let names = ["a", "b", "c", "d"];
    let rows = 60_000;
    let columns = names.map(|name| (name, Column::I64((0..rows).map(|row| row % 9).collect())));
    let table = Asterism::from(Table::new(columns.to_vec()).unwrap());
    // 1,024 queries, each with other aggregates: three of a sum, minimum or maximum of
    // each column, or a count.
    let choices: Vec<Aggregate> = names
        .iter()
        .flat_map(|&c| {
            [Aggregate::Sum(c.into()), Aggregate::Min(c.into()), Aggregate::Max(c.into())]
        })
        .chain([Aggregate::Count])
        .collect();
    let plans: Vec<Plan> = (0..1024)
        .map(|i| {
            let picks = [i % 13, i / 13 % 13, i / 169];
            let query = picks.iter().fold(Query::new(), |q, &p| q.aggregate(choices[p].clone()));
            bind(&table, &query).unwrap()
        })
        .collect();
    let engine = Engine::new().unwrap();
    // One run scans 60,000 rows, under the 100,000 that make a query worth compiling.
    for plan in &plans {
        assert_eq!(engine.execute(&table, plan, Mode::Auto).unwrap().backend, "vectorised");
    }
    assert_eq!(engine.execute(&table, &plans[0], Mode::Auto).unwrap().backend, "compiled");
}

/// Found by `benches/auto.rs`: a query that compiled a second loop for another table was
/// taken for one whose code had been dropped, and was then interpreted for good.
#[test]
fn another_loop_for_the_same_query_is_not_a_dropped_code() {
    const ROWS: i64 = 60_000;
    // One key of 16 values: in long runs, so the loop keeps the current group, or
    // changing on every row, so it does not. Two loops, one query.
    let table = |key: fn(i64) -> i64| {
        let columns = vec![
            ("key", Column::I64((0..ROWS).map(key).collect())),
            ("x", Column::I64((0..ROWS).map(|row| row % 100).collect())),
        ];
        Asterism::from(Table::new(columns).unwrap())
    };
    let (runs, scattered) = (table(|row| row * 16 / ROWS), table(|row| row % 16));
    let query = Query::new()
        .filter(Pred::cmp("x", CmpOp::Lt, Literal::I64(50)))
        .group_by("key")
        .aggregate(Aggregate::Sum("x".into()));
    let plan = bind(&runs, &query).unwrap();
    let engine = Engine::new().unwrap();
    // The first run scans 60,000 rows, under the 100,000 that make a query worth compiling.
    assert_eq!(engine.execute(&runs, &plan, Mode::Auto).unwrap().backend, "vectorised");
    for table in [&runs, &scattered, &runs, &scattered, &runs] {
        assert_eq!(engine.execute(table, &plan, Mode::Auto).unwrap().backend, "compiled");
    }
}
