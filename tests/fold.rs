//! The rules for folding a finer result into a coarser one, one test each.

use equatorium::{
    Aggregate, Asterism, CmpOp, Column, DictColumn, Engine, Error, Execution, Literal, Mode, Plan,
    Pred, Query, Table, Value, bind,
};

fn strings(items: &[&str]) -> Column {
    Column::Dict(DictColumn::from_strs(items).unwrap())
}

/// Sales in cities of regions. Bath's units are null.
fn sales() -> Asterism {
    Asterism::from(
        Table::with_nulls(vec![
            ("region", strings(&["north", "north", "south", "south"]), None),
            ("city", strings(&["york", "leeds", "bath", "york"]), None),
            ("units", Column::I64(vec![3, 4, 0, 5]), Some(vec![true, true, false, true])),
        ])
        .unwrap(),
    )
}

fn by(keys: &[&str], aggregates: &[Aggregate]) -> Query {
    Query {
        filter: None,
        group_by: keys.iter().map(|k| k.to_string()).collect(),
        aggregates: aggregates.to_vec(),
    }
}

fn sum() -> Vec<Aggregate> {
    vec![Aggregate::Count, Aggregate::Sum("units".into())]
}

/// The finer plan and its result.
fn finer(engine: &Engine, table: &Asterism, query: &Query) -> (Plan, Execution) {
    let plan = bind(table, query).unwrap();
    let result = engine.execute(table, &plan, Mode::Interpret).unwrap();
    (plan, result)
}

fn refused(found: Result<Execution, Error>) -> bool {
    matches!(found, Err(Error::Unsupported(_)))
}

#[test]
fn a_result_folds_only_on_its_own_asterism_or_a_clone() {
    let engine = Engine::new().unwrap();
    let table = sales();
    let (finer_plan, fine) = finer(&engine, &table, &by(&["region", "city"], &sum()));
    let plan = bind(&table, &by(&["region"], &sum())).unwrap();
    assert!(engine.fold(&table.clone(), &plan, &finer_plan, &fine).is_ok());
    assert!(refused(engine.fold(&sales(), &plan, &finer_plan, &fine)));
}

#[test]
fn another_literal_does_not_fold() {
    let engine = Engine::new().unwrap();
    let table = sales();
    let at_least = |n| Pred::cmp("units", CmpOp::Ge, Literal::I64(n));
    let (finer_plan, fine) =
        finer(&engine, &table, &by(&["region", "city"], &sum()).filter(at_least(4)));
    let plan = bind(&table, &by(&["region"], &sum()).filter(at_least(5))).unwrap();
    assert!(refused(engine.fold(&table, &plan, &finer_plan, &fine)));
}

#[test]
fn other_aggregates_do_not_fold() {
    let engine = Engine::new().unwrap();
    let table = sales();
    let (finer_plan, fine) = finer(&engine, &table, &by(&["region", "city"], &sum()));
    let plan = bind(&table, &by(&["region"], &[Aggregate::Count])).unwrap();
    assert!(refused(engine.fold(&table, &plan, &finer_plan, &fine)));
}

#[test]
fn an_average_does_not_fold() {
    let engine = Engine::new().unwrap();
    let table = sales();
    let average = [Aggregate::Avg("units".into())];
    let (finer_plan, fine) = finer(&engine, &table, &by(&["region", "city"], &average));
    let plan = bind(&table, &by(&["region"], &average)).unwrap();
    assert!(refused(engine.fold(&table, &plan, &finer_plan, &fine)));
}

#[test]
fn a_key_not_in_the_finer_result_does_not_fold() {
    let engine = Engine::new().unwrap();
    let table = sales();
    let (finer_plan, fine) = finer(&engine, &table, &by(&["city"], &sum()));
    let plan = bind(&table, &by(&["region"], &sum())).unwrap();
    assert!(refused(engine.fold(&table, &plan, &finer_plan, &fine)));
}

#[test]
fn a_plan_the_finer_result_did_not_run_does_not_fold() {
    let engine = Engine::new().unwrap();
    let table = sales();
    let (_, fine) = finer(&engine, &table, &by(&["region", "city"], &sum()));
    let other = bind(&table, &by(&["city", "region"], &sum())).unwrap();
    let plan = bind(&table, &by(&["region"], &sum())).unwrap();
    assert!(refused(engine.fold(&table, &plan, &other, &fine)));
}

/// Bath's null sum adds nothing to the south; grouped by city alone, a city with no
/// values would stay null.
#[test]
fn a_null_cell_folds_as_nothing() {
    let engine = Engine::new().unwrap();
    let table = sales();
    let (finer_plan, fine) = finer(&engine, &table, &by(&["region", "city"], &sum()));
    let plan = bind(&table, &by(&["region"], &sum())).unwrap();
    let folded = engine.fold(&table, &plan, &finer_plan, &fine).unwrap();
    let row = |r: &str, n, s| vec![Value::Str(r.into()), Value::I64(n), Value::I64(s)];
    assert_eq!(folded.result.rows(), [row("north", 2, 7), row("south", 2, 5)]);

    let only_bath = Pred::cmp("city", CmpOp::Eq, Literal::Str("bath".into()));
    let query = by(&["region", "city"], &sum()).filter(only_bath);
    let (finer_plan, fine) = finer(&engine, &table, &query);
    let plan = bind(&table, &Query { group_by: vec!["region".into()], ..query }).unwrap();
    let folded = engine.fold(&table, &plan, &finer_plan, &fine).unwrap();
    assert_eq!(
        folded.result.rows(),
        [vec![Value::Str("south".into()), Value::I64(1), Value::Null]]
    );
}

#[test]
fn a_sum_that_overflows_in_the_fold_is_an_error() {
    let engine = Engine::new().unwrap();
    let table = Asterism::from(
        Table::new(vec![
            ("city", strings(&["york", "bath"])),
            ("units", Column::I64(vec![i64::MAX, 1])),
        ])
        .unwrap(),
    );
    let total = [Aggregate::Sum("units".into())];
    let (finer_plan, fine) = finer(&engine, &table, &by(&["city"], &total));
    let plan = bind(&table, &by(&[], &total)).unwrap();
    let found = engine.fold(&table, &plan, &finer_plan, &fine);
    assert!(matches!(found, Err(Error::Overflow(_))), "{found:?}");
}

/// As a global aggregate over no rows is: a count of 0, the rest null.
#[test]
fn no_finer_groups_fold_to_one_row_without_keys() {
    let engine = Engine::new().unwrap();
    let table = sales();
    let none = Pred::cmp("units", CmpOp::Gt, Literal::I64(100));
    let (finer_plan, fine) = finer(&engine, &table, &by(&["city"], &sum()).filter(none.clone()));
    assert!(fine.result.is_empty());
    let plan = bind(&table, &by(&[], &sum()).filter(none)).unwrap();
    let folded = engine.fold(&table, &plan, &finer_plan, &fine).unwrap();
    assert_eq!(folded.result.rows(), [vec![Value::I64(0), Value::Null]]);
}
