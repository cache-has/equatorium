//! The rules for declaring a hierarchy, one test each.

use equatorium::{
    Aggregate, Asterism, Backend, CmpOp, Column, DictColumn, Error, Literal, Pred, Query,
    Reference, Table, Value, bind,
};

fn strings(items: &[&str]) -> Column {
    Column::Dict(DictColumn::from_strs(items).unwrap())
}

/// Stores, each in a city, region and country, and a fact table referring to store 9,
/// which is missing, so the dimension has a row of nulls.
fn stores(cities: Vec<Option<&str>>, regions: Vec<Option<&str>>) -> Asterism {
    let column = |values: &[Option<&str>]| {
        let valid = values.iter().map(Option::is_some).collect();
        (strings(&values.iter().map(|v| v.unwrap_or("")).collect::<Vec<_>>()), Some(valid))
    };
    let (city, city_valid) = column(&cities);
    let (region, region_valid) = column(&regions);
    let stores = Table::with_nulls(vec![
        ("id", Column::I64((1..=cities.len() as i64).collect()), None),
        ("city", city, city_valid),
        ("region", region, region_valid),
        ("country", strings(&vec!["uk"; cities.len()]), None),
        ("size", Column::F64(vec![1.0; cities.len()]), None),
    ])
    .unwrap();
    let sales = Table::new(vec![("store", Column::I64(vec![1, 2, 9]))]).unwrap();
    Asterism::new(sales, vec![("store", stores, "id", "store")]).unwrap()
}

/// Store 4 has only a country; store 5 a city and no region.
fn uk() -> Asterism {
    stores(
        vec![Some("york"), Some("leeds"), Some("bath"), None, Some("hull")],
        vec![Some("north"), Some("north"), Some("south"), None, None],
    )
}

const GEOGRAPHY: [&str; 3] = ["store.country", "store.region", "store.city"];

#[test]
fn a_hierarchy_is_named_by_its_dimension() {
    let asterism = uk().with_hierarchy("geography", &GEOGRAPHY).unwrap();
    assert_eq!(asterism.hierarchy("store.geography").unwrap(), GEOGRAPHY);
    assert_eq!(asterism.hierarchy("geography"), None);
}

#[test]
fn a_value_under_two_values_above_it_is_refused_with_its_rows() {
    let asterism = stores(
        vec![Some("york"), Some("leeds"), Some("york")],
        vec![Some("north"), Some("north"), Some("south")],
    );
    assert_eq!(
        asterism.with_hierarchy("geography", &GEOGRAPHY),
        Err(Error::NotAHierarchy {
            finer: "store.city".into(),
            coarser: "store.region".into(),
            rows: [0, 2],
        })
    );
}

/// A null above counts as a value: a city in the north and in no region is in two.
#[test]
fn a_null_above_a_value_is_a_value() {
    let asterism = stores(vec![Some("york"), Some("york")], vec![Some("north"), None]);
    assert!(matches!(
        asterism.with_hierarchy("geography", &GEOGRAPHY),
        Err(Error::NotAHierarchy { rows: [0, 1], .. })
    ));
}

/// Unknown cities in two regions, and the row of nulls a missing member adds.
#[test]
fn a_null_constrains_nothing_above_it() {
    let asterism =
        stores(vec![Some("york"), None, None], vec![Some("north"), Some("north"), Some("south")]);
    assert!(asterism.with_hierarchy("geography", &GEOGRAPHY).is_ok());
}

#[test]
fn a_hierarchy_need_not_name_every_level() {
    let asterism = uk().with_hierarchy("by_country", &["store.country", "store.city"]).unwrap();
    assert!(asterism.with_hierarchy("by_region", &["store.region", "store.id"]).is_ok());
}

#[test]
fn two_hierarchies_may_share_a_level() {
    let asterism = uk()
        .with_hierarchy("geography", &GEOGRAPHY)
        .and_then(|a| a.with_hierarchy("stores", &["store.region", "store.id"]))
        .unwrap();
    assert_eq!(asterism.hierarchy("store.stores").unwrap(), ["store.region", "store.id"]);
}

#[test]
fn a_name_is_declared_once() {
    let asterism = uk().with_hierarchy("geography", &GEOGRAPHY).unwrap();
    let again = asterism.with_hierarchy("geography", &["store.region", "store.id"]);
    assert!(matches!(again, Err(Error::InvalidHierarchy(_))));
}

#[test]
fn a_hierarchy_has_levels_each_once() {
    let invalid = |levels: &[&str]| {
        matches!(uk().with_hierarchy("h", levels), Err(Error::InvalidHierarchy(_)))
    };
    assert!(invalid(&[]));
    assert!(invalid(&["store.region", "store.city", "store.region"]));
}

#[test]
fn levels_are_of_one_dimension() {
    let invalid = |levels: &[&str]| {
        matches!(uk().with_hierarchy("h", levels), Err(Error::InvalidHierarchy(_)))
    };
    assert!(invalid(&["store", "store.city"]));
    assert!(invalid(&["store.region", "store"]));
    let sales = Table::new(vec![("a", Column::I64(vec![1])), ("b", Column::I64(vec![1]))]);
    let other = Table::new(vec![("id", Column::I64(vec![1]))]).unwrap();
    let stores =
        Table::new(vec![("id", Column::I64(vec![1])), ("region", strings(&["north"]))]).unwrap();
    let two = Asterism::new(
        sales.unwrap(),
        vec![("store", stores, "id", "a"), ("other", other, "id", "b")],
    )
    .unwrap();
    let across = two.with_hierarchy("h", &["store.region", "other.id"]);
    assert!(matches!(across, Err(Error::InvalidHierarchy(_))));
}

#[test]
fn a_level_is_a_known_integer_or_string_attribute() {
    let unknown = uk().with_hierarchy("h", &["store.region", "store.town"]);
    assert_eq!(unknown, Err(Error::UnknownColumn("store.town".into())));
    let float = uk().with_hierarchy("h", &["store.region", "store.size"]);
    assert!(matches!(float, Err(Error::TypeMismatch(_))));
}

fn geography() -> Asterism {
    uk().with_hierarchy("geography", &GEOGRAPHY).unwrap()
}

fn grouped(keys: &[&str]) -> Query {
    let filter = Pred::cmp("store", CmpOp::Gt, Literal::I64(0));
    let query = Query::new().filter(filter).aggregate(Aggregate::Count);
    keys.iter().fold(query, |query, key| query.group_by(key))
}

fn drill(keys: &[&str]) -> Result<Vec<String>, Error> {
    Ok(geography().drill_down(&grouped(keys), "store.geography")?.group_by)
}

fn roll(keys: &[&str]) -> Result<Vec<String>, Error> {
    Ok(geography().roll_up(&grouped(keys), "store.geography")?.group_by)
}

#[test]
fn a_drill_down_from_no_level_adds_the_coarsest_last() {
    assert_eq!(drill(&[]).unwrap(), ["store.country"]);
    assert_eq!(drill(&["store.id"]).unwrap(), ["store.id", "store.country"]);
}

/// From a sub-total to the rows under it, as Gray et al. 1997 report them.
#[test]
fn a_drill_down_keeps_the_coarser_keys() {
    assert_eq!(drill(&["store.region"]).unwrap(), ["store.region", "store.city"]);
    let keys = drill(&["store.country", "store.id", "store.region"]).unwrap();
    assert_eq!(keys, ["store.country", "store.id", "store.region", "store.city"]);
    let keys = drill(&["store.region", "store.id", "store.country"]).unwrap();
    assert_eq!(keys, ["store.region", "store.city", "store.id", "store.country"]);
}

#[test]
fn there_is_no_drill_down_from_the_finest_level() {
    assert!(matches!(drill(&["store.country", "store.city"]), Err(Error::NoLevel(_))));
}

#[test]
fn a_roll_up_takes_the_finest_level_to_the_one_above() {
    assert_eq!(roll(&["store.city"]).unwrap(), ["store.region"]);
    assert_eq!(roll(&["store.id", "store.city"]).unwrap(), ["store.id", "store.region"]);
    assert_eq!(roll(&["store.country", "store.city"]).unwrap(), ["store.country", "store.region"]);
}

#[test]
fn a_roll_up_to_a_key_already_there_removes_the_finest() {
    assert_eq!(roll(&["store.region", "store.city"]).unwrap(), ["store.region"]);
    assert_eq!(
        roll(&["store.city", "store.id", "store.region"]).unwrap(),
        ["store.id", "store.region"]
    );
}

/// Gray et al.'s ALL: the dimension is not grouped.
#[test]
fn a_roll_up_from_the_coarsest_level_removes_it() {
    assert_eq!(roll(&["store.country"]).unwrap(), Vec::<String>::new());
}

#[test]
fn a_roll_up_removes_every_key_of_the_finest_level() {
    assert_eq!(
        roll(&["store.city", "store.id", "store.city"]).unwrap(),
        ["store.region", "store.id"]
    );
}

#[test]
fn there_is_no_roll_up_from_no_level() {
    assert!(matches!(roll(&["store.id"]), Err(Error::NoLevel(_))));
}

#[test]
fn a_hierarchy_is_navigated_by_its_name() {
    let unknown = geography().roll_up(&grouped(&["store.city"]), "geography");
    assert_eq!(unknown, Err(Error::UnknownHierarchy("geography".into())));
}

#[test]
fn navigating_keeps_the_filter_and_aggregates() {
    let query = grouped(&["store.region"]);
    let drilled = geography().drill_down(&query, "store.geography").unwrap();
    assert_eq!((drilled.filter, drilled.aggregates), (query.filter, query.aggregates));
}

/// Rolled up from cities, the result is the regions', whose total a missing store's null
/// region keeps.
#[test]
fn a_rolled_up_query_runs_as_any_group_by() {
    let asterism = geography();
    let rolled = asterism.roll_up(&grouped(&["store.city"]), "store.geography").unwrap();
    let run = |query: &Query| {
        Reference.execute(&asterism, &bind(&asterism, query).unwrap()).unwrap().rows()
    };
    assert_eq!(run(&rolled), run(&grouped(&["store.region"])));
    assert_eq!(
        run(&rolled),
        [vec![Value::Str("north".into()), Value::I64(2)], vec![Value::Null, Value::I64(1)]]
    );
}

#[test]
fn a_drill_down_from_a_level_grouped_twice_follows_its_last_key() {
    let keys = drill(&["store.region", "store.id", "store.region"]).unwrap();
    assert_eq!(keys, ["store.region", "store.id", "store.region", "store.city"]);
}
