//! The rules for several tables, one test each, on `Reference`: the other backends are
//! checked against it by the differential harness.

use equatorium::{
    Aggregate, Asterism, Backend, CmpOp, Column, Compiled, DictColumn, Engine, Error, Literal,
    Mode, Pred, Query, Reference, Table, Value, Vectorised, bind,
};

fn strings(items: &[&str]) -> Column {
    Column::Dict(DictColumn::from_strs(items).unwrap())
}

/// Sales of stores 1, 2 and 3 and of store 9, which the dimension lacks, and one with no
/// store. Store 3 has no region.
fn sales() -> Asterism {
    let sales = Table::with_nulls(vec![
        (
            "store",
            Column::I64(vec![1, 2, 1, 9, 0, 3]),
            Some(vec![true, true, true, true, false, true]),
        ),
        ("units", Column::I64(vec![5, 7, 3, 4, 6, 2]), None),
    ])
    .unwrap();
    let stores = Table::with_nulls(vec![
        ("id", Column::I64(vec![3, 2, 1]), None),
        ("region", strings(&["", "south", "north"]), Some(vec![false, true, true])),
        ("size", Column::I64(vec![30, 20, 10]), None),
    ])
    .unwrap();
    Asterism::new(sales, vec![("store", stores, "id", "store")]).unwrap()
}

fn run(asterism: &Asterism, query: Query) -> Vec<Vec<Value>> {
    Reference.execute(asterism, &bind(asterism, &query).unwrap()).unwrap().rows()
}

fn units() -> Query {
    Query::new().aggregate(Aggregate::Sum("units".into()))
}

#[test]
fn an_attribute_is_read_through_the_foreign_key() {
    let rows = run(&sales(), units().group_by("store.size"));
    let expected =
        [(10, 8), (20, 7), (30, 2)].map(|(size, units)| vec![Value::I64(size), Value::I64(units)]);
    let mut expected = expected.to_vec();
    expected.push(vec![Value::Null, Value::I64(10)]);
    assert_eq!(rows, expected);
}

/// A null foreign key and one the dimension lacks give the same null group, a member whose
/// attribute is null too: the total stays the same, however it is grouped.
#[test]
fn a_missing_member_keeps_its_measures() {
    let rows = run(&sales(), units().group_by("store.region"));
    let (north, south) = (Value::Str("north".into()), Value::Str("south".into()));
    assert_eq!(
        rows,
        [vec![north, Value::I64(8)], vec![south, Value::I64(7)], vec![Value::Null, Value::I64(12)]]
    );
    assert_eq!(run(&sales(), units()), [[Value::I64(27)]]);
    assert_eq!(run(&sales(), units().group_by("store.id")).len(), 4);
}

#[test]
fn an_attribute_filters_and_is_aggregated() {
    let query = Query::new()
        .filter(Pred::cmp("store.region", CmpOp::Eq, Literal::Str("north".into())))
        .aggregate(Aggregate::Count)
        .aggregate(Aggregate::Sum("store.size".into()));
    // Store 1, twice.
    assert_eq!(run(&sales(), query), [[Value::I64(2), Value::I64(20)]]);
    // A missing member's attribute is unknown, so `Not` passes it no more than the filter.
    let query = Query::new()
        .filter(Pred::Not(Box::new(Pred::cmp("store.size", CmpOp::Gt, Literal::I64(15)))))
        .aggregate(Aggregate::Count);
    assert_eq!(run(&sales(), query), [[Value::I64(2)]]);
}

/// The dimension's dictionary holds strings the fact table's does not, so the same string
/// has another code in each.
#[test]
fn string_keys_match_by_their_text() {
    let fact = Table::new(vec![("fruit", strings(&["pear", "fig", "pear", "kiwi"]))]).unwrap();
    let fruits = Table::new(vec![
        ("name", strings(&["apple", "fig", "pear"])),
        ("colour", strings(&["red", "purple", "green"])),
    ])
    .unwrap();
    let asterism = Asterism::new(fact, vec![("fruit", fruits, "name", "fruit")]).unwrap();
    let rows = run(&asterism, Query::new().group_by("fruit.colour").aggregate(Aggregate::Count));
    let group = |colour: Option<&str>, n| {
        vec![colour.map_or(Value::Null, |c| Value::Str(c.into())), Value::I64(n)]
    };
    assert_eq!(rows, [group(Some("green"), 2), group(Some("purple"), 1), group(None, 1)]);
}

#[test]
fn dimensions_may_share_an_attribute_name() {
    let fact =
        Table::new(vec![("a", Column::I64(vec![1, 2])), ("b", Column::I64(vec![2, 2]))]).unwrap();
    let dimension = |names: &[&str]| {
        Table::new(vec![("id", Column::I64(vec![1, 2])), ("name", strings(names))]).unwrap()
    };
    let asterism = Asterism::new(
        fact,
        vec![
            ("first", dimension(&["x", "y"]), "id", "a"),
            ("second", dimension(&["p", "q"]), "id", "b"),
        ],
    )
    .unwrap();
    let query =
        Query::new().group_by("first.name").group_by("second.name").aggregate(Aggregate::Count);
    let s = |s: &str| Value::Str(s.into());
    assert_eq!(
        run(&asterism, query),
        [vec![s("x"), s("q"), Value::I64(1)], vec![s("y"), s("q"), Value::I64(1)]]
    );
    let bare = Query::new().group_by("name").aggregate(Aggregate::Count);
    assert_eq!(bind(&asterism, &bare), Err(Error::UnknownColumn("name".into())));
}

#[test]
fn an_asterism_refuses_keys_that_are_not_keys() {
    let fact = || Table::new(vec![("k", Column::I64(vec![1])), ("s", strings(&["a"]))]).unwrap();
    let dimension = |keys: Vec<i64>, valid: Option<Vec<bool>>| {
        Table::with_nulls(vec![
            ("id", Column::I64(keys), valid),
            ("x", Column::F64(vec![0.5; 2]), None),
        ])
        .unwrap()
    };
    let new = |dimension, key: &str, foreign: &str| {
        Asterism::new(fact(), vec![("d", dimension, key, foreign)])
    };
    assert!(matches!(new(dimension(vec![4, 4], None), "id", "k"), Err(Error::InvalidKey(_))));
    assert!(matches!(
        new(dimension(vec![4, 5], Some(vec![true, false])), "id", "k"),
        Err(Error::InvalidKey(_))
    ));
    assert!(matches!(new(dimension(vec![4, 5], None), "id", "s"), Err(Error::TypeMismatch(_))));
    assert!(matches!(new(dimension(vec![4, 5], None), "x", "k"), Err(Error::TypeMismatch(_))));
    assert_eq!(new(dimension(vec![4, 5], None), "id", "z"), Err(Error::UnknownColumn("z".into())));
    let twice = Asterism::new(
        fact(),
        vec![
            ("d", dimension(vec![1, 2], None), "id", "k"),
            ("d", dimension(vec![1, 2], None), "id", "k"),
        ],
    );
    assert_eq!(twice, Err(Error::DuplicateDimension("d".into())));
    let clash =
        Table::new(vec![("k", Column::I64(vec![1])), ("d.x", Column::I64(vec![1]))]).unwrap();
    let clash = Asterism::new(clash, vec![("d", dimension(vec![1, 2], None), "id", "k")]);
    assert_eq!(clash, Err(Error::DuplicateColumn("d.x".into())));
}

/// Only where a fact row has no member does a dimension get its row of nulls.
#[test]
fn a_dimension_has_a_row_of_nulls_only_for_a_missing_member() {
    assert_eq!(sales().dimension("store").map(Table::rows), Some(4));
    let fact = Table::new(vec![("store", Column::I64(vec![1, 2, 2]))]).unwrap();
    let stores = Table::new(vec![("id", Column::I64(vec![2, 1]))]).unwrap();
    let asterism = Asterism::new(fact, vec![("store", stores.clone(), "id", "store")]).unwrap();
    assert_eq!(asterism.dimension("store"), Some(&stores));
    assert_eq!(asterism.dimension("region"), None);
}

/// Until generated code reads through keys, `Compiled` refuses a plan that reads a
/// dimension, and `Auto` interprets one.
#[test]
fn only_compiled_refuses_a_plan_that_reads_a_dimension() {
    let asterism = sales();
    let engine = Engine::new().unwrap();
    let reads = bind(&asterism, &units().group_by("store.region")).unwrap();
    let expected = Reference.execute(&asterism, &reads).unwrap();
    assert_eq!(Vectorised.execute(&asterism, &reads).unwrap(), expected);
    assert!(matches!(Compiled.execute(&asterism, &reads), Err(Error::Unsupported(_))));
    for mode in [Mode::Interpret, Mode::Auto] {
        let found = engine.execute(&asterism, &reads, mode).unwrap();
        assert_eq!((found.result, found.backend), (expected.clone(), "vectorised"));
    }
    assert!(matches!(engine.execute(&asterism, &reads, Mode::Compile), Err(Error::Unsupported(_))));
    let fact_only = bind(&asterism, &units().group_by("store")).unwrap();
    let expected = Reference.execute(&asterism, &fact_only).unwrap();
    assert_eq!(Compiled.execute(&asterism, &fact_only).unwrap(), expected);
}

/// An empty dimension's row of nulls holds string code 0, which its empty dictionary does
/// not have: a key of it must still read as null.
#[test]
fn an_empty_dimension_gives_one_null_group() {
    let fact = Table::new(vec![("k", strings(&["a", "b", "a"]))]).unwrap();
    let empty = Table::new(vec![("id", strings(&[])), ("name", strings(&[]))]).unwrap();
    let asterism = Asterism::new(fact, vec![("d", empty, "id", "k")]).unwrap();
    let query = Query::new().group_by("d.name").aggregate(Aggregate::Count);
    let plan = bind(&asterism, &query).unwrap();
    for backend in [&Reference as &dyn Backend, &Vectorised] {
        let result = backend.execute(&asterism, &plan).unwrap();
        assert_eq!(result.rows(), [[Value::Null, Value::I64(3)]], "{}", backend.name());
    }
}
