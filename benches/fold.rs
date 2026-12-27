//! A roll-up folded from the finer result in hand, against the same query recomputed
//! from the fact rows. One dimension, `store`, with a hierarchy of region above city; the
//! cities are its members, the regions a tenth as many, both integers spread wide (hash
//! keys). 100, 10,000, 100,000 or 1,000,000 cities, and one for every 30 fact rows, over
//! 100,000, 1,048,576 or 10,485,760 fact rows, each of a member drawn at random; half
//! pass, or no filter; one sum and one count. Arms: the fold of (region, city) into
//! (region) by removing a key, the fold of (city) into (region) through the hierarchy, and
//! the coarser query run in `Interpret` and in `Compile`; and `execute_from` from each
//! finer result, which folds or runs the query in `Compile`. Warm: the finer result is
//! computed before timing and not timed; code is compiled, the tables are in memory;
//! `Compile` does not size its table. Each fold is checked equal to `Interpret` first.
//! Prints the median, 10th and 90th percentile of the timed runs in microseconds.

mod common;

use std::hint::black_box;
use std::time::Instant;

use common::{next, summary};
use equatorium::{
    Aggregate, Asterism, CmpOp, Column, Engine, Execution, Literal, Mode, Pred, Query, Table, bind,
};

const ROWS: [usize; 3] = [100_000, 1 << 20, 10 << 20];
const CITIES: [usize; 4] = [100, 10_000, 100_000, 1_000_000];
const WARM_UP: usize = 3;
const TIMED: usize = 15;
const SPREAD: i64 = 1_000_003;

fn main() {
    let mut state = 1;
    println!("rows,cities,filter,arm,median_us,p10_us,p90_us");
    for rows in ROWS {
        // And one city for every 30 rows, between a hundredth, where a fold up the hierarchy
        // won every cell, and a tenth, where it lost one.
        let cities = CITIES.into_iter().filter(|&c| c <= rows).chain([rows / 30]);
        for cities in cities {
            let regions = cities / 10;
            let stores = Table::new(vec![
                ("id", Column::I64((0..cities as i64).collect())),
                ("city", Column::I64((0..cities as i64).map(|m| m * SPREAD).collect())),
                (
                    "region",
                    Column::I64((0..cities as i64).map(|m| m % regions as i64 * SPREAD).collect()),
                ),
            ])
            .expect("columns of one length");
            let column = |state: &mut u64, n: u64| {
                Column::I64((0..rows).map(|_| (next(state) % n) as i64).collect())
            };
            let fact = Table::new(vec![
                ("store", column(&mut state, cities as u64)),
                ("f", column(&mut state, 100)),
                ("x", column(&mut state, 1000)),
            ])
            .expect("columns of one length");
            let table = Asterism::new(fact, vec![("store", stores, "id", "store")])
                .and_then(|a| a.with_hierarchy("geography", &["store.region", "store.city"]))
                .expect("keys unique, each city in one region");
            for filtered in [true, false] {
                let by = |keys: &[&str]| {
                    let mut query = Query {
                        filter: None,
                        group_by: keys.iter().map(|k| k.to_string()).collect(),
                        aggregates: vec![Aggregate::Sum("x".into()), Aggregate::Count],
                    };
                    if filtered {
                        query = query.filter(Pred::cmp("f", CmpOp::Lt, Literal::I64(50)));
                    }
                    bind(&table, &query).expect("the columns exist and have these types")
                };
                let (both, city, region) = (
                    by(&["store.region", "store.city"]),
                    by(&["store.city"]),
                    by(&["store.region"]),
                );
                let engine = Engine::new().expect("EQUATORIUM_MODE is not set");
                let expected = engine.execute(&table, &region, Mode::Interpret).expect("runs");
                let filter = if filtered { "half" } else { "none" };
                let time = |arm: &str, run: &dyn Fn() -> Execution| {
                    assert_eq!(
                        run().result,
                        expected.result,
                        "{arm} at {rows} rows, {cities} cities"
                    );
                    (0..WARM_UP).for_each(|_| drop(black_box(run())));
                    let mut times: Vec<_> = (0..TIMED)
                        .map(|_| {
                            let start = Instant::now();
                            drop(black_box(run()));
                            start.elapsed()
                        })
                        .collect();
                    let [median, p10, p90] = summary(&mut times);
                    println!("{rows},{cities},{filter},{arm},{median:.0},{p10:.0},{p90:.0}");
                };
                for (arm, finer_plan) in [("removal", &both), ("replacement", &city)] {
                    let finer = engine.execute(&table, finer_plan, Mode::Interpret).expect("runs");
                    time(&format!("fold-{arm}"), &|| {
                        engine.fold(&table, &region, finer_plan, &finer).expect("folds")
                    });
                    time(&format!("chosen-{arm}"), &|| {
                        engine
                            .execute_from(&table, &region, Mode::Compile, finer_plan, &finer)
                            .expect("runs")
                    });
                }
                for mode in [Mode::Interpret, Mode::Compile] {
                    let run = || engine.execute(black_box(&table), &region, mode).expect("runs");
                    time(&format!("{mode:?}"), &run);
                }
            }
        }
    }
}
