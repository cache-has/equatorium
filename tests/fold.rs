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

fn refused<T>(found: Result<T, Error>) -> bool {
    matches!(found, Err(Error::Unsupported(_)))
}

fn refused_for<T>(found: Result<T, Error>, why: &str) -> bool {
    matches!(found, Err(Error::Unsupported(found)) if found.contains(why))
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

/// York's average of 4 over three sales and Leeds's of 10 over one make the north's 5.5,
/// not 7: an average folds from its sum and count. Bath has no values, so the south's is
/// Hull's alone. A folded result keeps them too, and folds again.
#[test]
fn an_average_folds_from_its_sum_and_count() {
    let engine = Engine::new().unwrap();
    let table = Asterism::from(
        Table::with_nulls(vec![
            ("region", strings(&["north", "north", "north", "north", "south", "south"]), None),
            ("city", strings(&["york", "york", "york", "leeds", "bath", "hull"]), None),
            (
                "units",
                Column::I64(vec![1, 2, 9, 10, 0, 6]),
                Some(vec![true, true, true, true, false, true]),
            ),
        ])
        .unwrap(),
    );
    let average = [Aggregate::Avg("units".into())];
    let (finer_plan, fine) = finer(&engine, &table, &by(&["region", "city"], &average));
    let plan = bind(&table, &by(&["region"], &average)).unwrap();
    let by_region = engine.fold(&table, &plan, &finer_plan, &fine).unwrap();
    let row = |r: &str, avg| vec![Value::Str(r.into()), Value::F64(avg)];
    assert_eq!(by_region.result.rows(), [row("north", 5.5), row("south", 6.0)]);
    let total = bind(&table, &by(&[], &average)).unwrap();
    let all = engine.fold(&table, &total, &plan, &by_region).unwrap();
    assert_eq!(all.result.rows(), [vec![Value::F64(28.0 / 5.0)]]);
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

/// Stores by country, region and city. Store 4's city is not known; store 5, in Cork, has no
/// region, nor store 6, in the UK. Sales of one unit at store 1, two at 2, and so on, and
/// six more at store 1.
fn stores() -> Asterism {
    let city = ["york", "leeds", "bath", "", "cork", "hull"];
    let region = ["north", "north", "south", "north", "", ""];
    let with_nulls =
        |values: &[&str]| (strings(values), Some(values.iter().map(|v| !v.is_empty()).collect()));
    let (city, city_valid) = with_nulls(&city);
    let (region, region_valid) = with_nulls(&region);
    let stores = Table::with_nulls(vec![
        ("id", Column::I64((1..=6).collect()), None),
        ("city", city, city_valid),
        ("region", region, region_valid),
        ("country", strings(&["uk", "uk", "uk", "uk", "ie", "uk"]), None),
    ])
    .unwrap();
    let sales = Table::new(vec![
        ("store", Column::I64(vec![1, 2, 3, 4, 5, 6, 1])),
        ("units", Column::I64(vec![1, 2, 3, 4, 5, 6, 6])),
    ])
    .unwrap();
    Asterism::new(sales, vec![("store", stores, "id", "store")])
        .unwrap()
        .with_hierarchy("geography", &["store.country", "store.region", "store.city"])
        .unwrap()
}

fn stores_except(ids: &[i64]) -> Option<Pred> {
    let not = |id: i64| Pred::cmp("store", CmpOp::Ne, Literal::I64(id));
    ids.iter().map(|&id| not(id)).reduce(|a, b| Pred::And(Box::new(a), Box::new(b)))
}

/// Folds `keys` into `coarser` over the sales of every store but `except`, and checks the
/// result against the query run over the facts.
fn fold_stores(keys: &[&str], coarser: &[&str], except: &[i64]) -> Result<Vec<Vec<Value>>, Error> {
    let (engine, table) = (Engine::new().unwrap(), stores());
    let query = |keys: &[&str]| Query { filter: stores_except(except), ..by(keys, &sum()) };
    let (finer_plan, fine) = finer(&engine, &table, &query(keys));
    let plan = bind(&table, &query(coarser)).unwrap();
    let folded = engine.fold(&table, &plan, &finer_plan, &fine)?;
    let expected = engine.execute(&table, &plan, Mode::Interpret).unwrap();
    assert_eq!(folded.result, expected.result);
    Ok(folded.result.rows())
}

#[test]
fn a_city_folds_into_its_region() {
    let row = |r: Option<&str>, n, s| {
        vec![r.map_or(Value::Null, |r| Value::Str(r.into())), Value::I64(n), Value::I64(s)]
    };
    let found = fold_stores(&["store.city"], &["store.region"], &[4]).unwrap();
    // Cork and Hull have no region; each is one city, so their group is theirs.
    assert_eq!(found, [row(Some("north"), 3, 9), row(Some("south"), 1, 3), row(None, 2, 11)]);
}

#[test]
fn a_city_folds_two_levels_up_through_its_region() {
    let found = fold_stores(&["store.city"], &["store.country"], &[4, 5, 6]).unwrap();
    assert_eq!(found, [vec![Value::Str("uk".into()), Value::I64(4), Value::I64(12)]]);
}

/// Store 4's city is not known, so its sales could be in any region.
#[test]
fn a_null_city_group_does_not_fold_up() {
    let found = fold_stores(&["store.city"], &["store.region"], &[]);
    assert!(refused_for(found, "a group null at `store.city`"));
}

/// Cork and Hull have no region, and a member null at a level is not constrained above
/// it: one is in Ireland, the other in the UK.
#[test]
fn a_city_with_no_region_does_not_fold_two_levels_up() {
    let found = fold_stores(&["store.city"], &["store.country"], &[4]);
    assert!(refused_for(found, "members null at `store.region`"));
}

/// From the region, not the city, whose null group could not be mapped.
#[test]
fn a_level_is_read_from_the_nearest_finer_key() {
    let found = fold_stores(&["store.region", "store.city"], &["store.country"], &[5, 6]).unwrap();
    assert_eq!(found, [vec![Value::Str("uk".into()), Value::I64(5), Value::I64(16)]]);
}

#[test]
fn a_finer_level_is_not_folded_down_to() {
    assert!(refused(fold_stores(&["store.region"], &["store.city"], &[])));
}

/// `stores` stores in one region, each with as many sales: `rows` in all.
fn region_of(stores: i64, rows: i64) -> Asterism {
    let table = Table::new(vec![
        ("id", Column::I64((0..stores).collect())),
        ("region", Column::I64(vec![7; stores as usize])),
    ])
    .unwrap();
    let sales =
        Table::new(vec![("store", Column::I64((0..rows).map(|i| i % stores).collect()))]).unwrap();
    Asterism::new(sales, vec![("store", table, "id", "store")])
        .unwrap()
        .with_hierarchy("geography", &["store.region", "store.id"])
        .unwrap()
}

/// Which backend `execute_from` chooses for `coarser` from `finer`, in `Interpret`.
fn chosen(
    table: &Asterism,
    finer_keys: &[&str],
    coarser: &[&str],
    filter: Option<Pred>,
) -> &'static str {
    let engine = Engine::new().unwrap();
    let query = |keys: &[&str]| Query { filter: filter.clone(), ..by(keys, &[Aggregate::Count]) };
    let (finer_plan, fine) = finer(&engine, table, &by(finer_keys, &[Aggregate::Count]));
    let plan = bind(table, &query(coarser)).unwrap();
    let found = engine.execute_from(table, &plan, Mode::Interpret, &finer_plan, &fine).unwrap();
    let expected = engine.execute(table, &plan, Mode::Interpret).unwrap();
    assert_eq!(found.result, expected.result);
    found.backend
}

/// Three stores over 90 sales is one group for every 30 rows; over 89, fewer rows a group.
#[test]
fn a_fold_up_a_hierarchy_is_chosen_from_one_group_for_every_30_rows() {
    let up = |rows| chosen(&region_of(3, rows), &["store.id"], &["store.region"], None);
    assert_eq!(up(90), "fold");
    assert_eq!(up(89), "vectorised");
}

/// One sale a store, as many groups as rows: removing a key still folds.
#[test]
fn a_fold_that_removes_a_key_is_chosen_however_many_groups() {
    let table = region_of(50, 50);
    let found = chosen(&table, &["store.region", "store.id"], &["store.region"], None);
    assert_eq!(found, "fold");
}

#[test]
fn a_refused_fold_is_run_instead() {
    let other_filter = Some(Pred::cmp("store", CmpOp::Lt, Literal::I64(2)));
    let found = chosen(&region_of(3, 90), &["store.id"], &["store.region"], other_filter);
    assert_eq!(found, "vectorised");
}
