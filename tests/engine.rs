//! Which backend an engine uses. That its results are right is for the differential
//! harness.

use std::process::Command;

use equatorium::{
    Aggregate, CmpOp, Column, DictColumn, Engine, Error, Literal, Mode, Plan, Pred, Query, Table,
    Value, bind,
};

/// `sum(x)` where `x < pass`, with `x` evenly spread over 0..100, grouped by `key`.
fn sum(rows: i64, pass: i64, key: Option<&str>) -> (Table, Plan) {
    let table = Table::new(vec![
        ("x", Column::I64((0..rows).map(|row| row * 37 % 100).collect())),
        ("few", Column::I64((0..rows).map(|row| row % 7).collect())),
        ("many", Column::I64((0..rows).map(|row| row / 8).collect())),
        ("string", Column::Dict(DictColumn::from_strs((0..rows).map(|row| (row % 7).to_string())))),
    ])
    .unwrap();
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
fn chosen(runs: usize, (table, plan): (Table, Plan)) -> Vec<&'static str> {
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
fn auto_interprets_where_the_loop_is_slower() {
    // Few rows pass. How many is too few depends on how the groups are found.
    assert_eq!(chosen(3, sum(200_000, 2, None)), ["vectorised"; 3]);
    assert_eq!(chosen(3, sum(200_000, 8, Some("string"))), ["vectorised"; 3]);
    assert_eq!(chosen(3, sum(200_000, 20, Some("few"))), ["vectorised"; 3]);
    // Few rows in each group.
    assert_eq!(chosen(3, sum(200_000, 50, Some("many"))), ["vectorised"; 3]);
}

#[test]
fn auto_learns_the_number_of_groups_from_its_first_run() {
    assert_eq!(chosen(2, sum(200_000, 50, Some("few"))), ["vectorised", "compiled"]);
    // The possible groups of strings are known without a run.
    assert_eq!(chosen(2, sum(200_000, 50, Some("string"))), ["compiled"; 2]);
}

#[test]
fn only_auto_runs_a_plan_that_cannot_be_compiled() {
    let (table, _) = sum(200_000, 50, None);
    let plan = bind(&table, &Query::new().aggregate(Aggregate::Avg("x".into()))).unwrap();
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
        let strings = || DictColumn::from_strs((0..size * 2).map(|i| format!("{:03}", i % size)));
        let table = Table::new(vec![
            ("a", Column::Dict(strings())),
            ("b", Column::Dict(strings())),
            ("x", Column::I64((0..size * 2).collect())),
        ])
        .unwrap();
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
        assert_eq!(found.result.rows, expected, "{size} strings");
    }
}

#[test]
fn an_overflow_leaves_the_code_usable() {
    let engine = Engine::new().unwrap();
    let sum = |x: Vec<i64>| {
        let table = Table::new(vec![("x", Column::I64(x))]).unwrap();
        let query = Query::new()
            .filter(Pred::cmp("x", CmpOp::Gt, Literal::I64(0)))
            .aggregate(Aggregate::Sum("x".into()));
        let execution = engine.execute(&table, &bind(&table, &query).unwrap(), Mode::Compile)?;
        Ok(execution.result.rows)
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
