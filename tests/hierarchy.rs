//! The rules for declaring a hierarchy, one test each.

use equatorium::{Asterism, Column, DictColumn, Error, Table};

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
