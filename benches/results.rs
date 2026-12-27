//! What a query costs as its number of groups grows, building the result included: the
//! part that grows with groups and not with rows. One key, an integer spread wide (so it
//! takes a hash table, not an array) or a string, of 16 to 500,000 values drawn at
//! random; 1,048,576 rows; half pass; one sum or one average, which a result keeps as its
//! sum and count. One engine per mode, warm: the code is
//! compiled and the table in memory before timing; `Compile` does not size its table.
//! Prints the median, 10th and 90th percentile of the timed runs in microseconds.

mod common;

use std::hint::black_box;
use std::time::Instant;

use common::{next, summary};
use equatorium::{
    Aggregate, Asterism, CmpOp, Column, DictColumn, Engine, Literal, Mode, Pred, Query, Table, bind,
};

const ROWS: usize = 1 << 20;
const GROUPS: [u64; 4] = [16, 50_000, 150_000, 500_000];
const WARM_UP: usize = 3;
const TIMED: usize = 15;

fn main() {
    let mut state = 1;
    println!("key,groups,aggregate,mode,median_us,p10_us,p90_us");
    for string in [false, true] {
        for groups in GROUPS {
            let draws: Vec<u64> = (0..ROWS).map(|_| next(&mut state) % groups).collect();
            let key = if string {
                Column::Dict(
                    DictColumn::from_strs(draws.iter().map(|draw| format!("k{draw:07}")))
                        .expect("fewer strings than a u32 counts"),
                )
            } else {
                Column::I64(draws.iter().map(|&draw| draw as i64 * 1_000_003).collect())
            };
            let table = Asterism::from(
                Table::new(vec![
                    ("k", key),
                    (
                        "f",
                        Column::I64((0..ROWS).map(|_| (next(&mut state) % 100) as i64).collect()),
                    ),
                    (
                        "x",
                        Column::I64((0..ROWS).map(|_| (next(&mut state) % 1000) as i64).collect()),
                    ),
                ])
                .expect("columns have one length and distinct names"),
            );
            for aggregate in [Aggregate::Sum("x".into()), Aggregate::Avg("x".into())] {
                let query = Query::new()
                    .filter(Pred::cmp("f", CmpOp::Lt, Literal::I64(50)))
                    .group_by("k")
                    .aggregate(aggregate.clone());
                let plan = bind(&table, &query).expect("the columns exist and have these types");
                let aggregate = if matches!(aggregate, Aggregate::Sum(_)) { "sum" } else { "avg" };
                for mode in [Mode::Interpret, Mode::Compile] {
                    let engine = Engine::new().expect("EQUATORIUM_MODE is not set");
                    let run = || {
                        let execution = engine.execute(black_box(&table), &plan, mode);
                        black_box(execution).expect("every mode runs it, and sums fit");
                    };
                    (0..WARM_UP).for_each(|_| run());
                    let mut times: Vec<_> = (0..TIMED)
                        .map(|_| {
                            let start = Instant::now();
                            run();
                            start.elapsed()
                        })
                        .collect();
                    let [median, p10, p90] = summary(&mut times);
                    let key = if string { "string" } else { "integer" };
                    println!("{key},{groups},{aggregate},{mode:?},{median:.0},{p10:.0},{p90:.0}");
                }
            }
        }
    }
}
