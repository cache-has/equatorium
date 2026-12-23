//! What nulls cost a table that has them, against the same table without. One thing
//! varies: the share of rows that are null, at random and alike in the three columns a
//! query reads, the filtered one, the key and the summed one: none, 1 in 64, or half.
//! A null fails the filter, so fewer rows pass where there are more nulls.
//!
//! 1,048,576 rows; `f < 50` over values 0 to 99, so half the rows with values pass; one
//! sum. Three shapes: no group-by, a key of 1,000 values (an array), and a key of 1,000
//! values spread wide (a hash table). One engine per mode, warm: compiled before timing,
//! the table in memory. A new table for each share and shape, the same values each time.
//! Prints the median, 10th and 90th percentile of the timed runs in microseconds.

mod common;

use std::hint::black_box;
use std::time::Instant;

use common::{next, summary};
use equatorium::{
    Aggregate, Asterism, CmpOp, Column, Engine, Literal, Mode, Pred, Query, Table, bind,
};

const ROWS: usize = 1 << 20;
/// Of every 64 rows, how many are null.
const NULLS: [u64; 3] = [0, 1, 32];
const WARM_UP: usize = 3;
const TIMED: usize = 15;

fn main() {
    println!("shape,nulls_in_64,mode,median_us,p10_us,p90_us");
    for shape in ["none", "array", "hash"] {
        for nulls in NULLS {
            let mut state = 1;
            let mut column = |values: u64| -> Vec<i64> {
                (0..ROWS).map(|_| (next(&mut state) % values) as i64).collect()
            };
            let (f, k, v) = (column(100), column(1000), column(1000));
            let k = if shape == "hash" { k.iter().map(|&k| k * 1_000_003).collect() } else { k };
            let mut valid =
                || (nulls > 0).then(|| (0..ROWS).map(|_| next(&mut state) % 64 >= nulls).collect());
            let table = Asterism::from(
                Table::with_nulls(vec![
                    ("f", Column::I64(f), valid()),
                    ("k", Column::I64(k), valid()),
                    ("v", Column::I64(v), valid()),
                ])
                .expect("columns have one length and distinct names"),
            );
            let mut query = Query::new()
                .filter(Pred::cmp("f", CmpOp::Lt, Literal::I64(50)))
                .aggregate(Aggregate::Sum("v".into()));
            if shape != "none" {
                query = query.group_by("k");
            }
            let plan = bind(&table, &query).expect("the columns exist and have these types");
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
                println!("{shape},{nulls},{mode:?},{median:.0},{p10:.0},{p90:.0}");
            }
        }
    }
}
