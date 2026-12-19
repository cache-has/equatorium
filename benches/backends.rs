//! Times each backend on one fixed query: one filter, one string group-by
//! column, one integer sum. Warm, single-threaded; `bind` is not timed.

use std::hint::black_box;
use std::time::{Duration, Instant};

use equatorium::{
    Aggregate, Backend, CmpOp, Column, DictColumn, Literal, Pred, Query, Reference, Table,
    Vectorised, bind,
};

const ROWS: usize = 65_536;
const REGIONS: u64 = 10;
const WARM_UP: usize = 20;
const RUNS: usize = 201;

fn main() {
    let query = Query::new()
        .filter(Pred::cmp("filter", CmpOp::Lt, Literal::I64(500)))
        .group_by("region")
        .aggregate(Aggregate::Sum("units".into()));
    // Alternating spreads any drift in clock speed over both backends.
    let backends: [&dyn Backend; 2] = [&Reference, &Vectorised];
    let mut times = [const { Vec::new() }; 2];
    let mut state = 1;
    for run in 0..WARM_UP + RUNS {
        // New data every run: the branch predictor learns a replayed row order,
        // which hides much of the cost of an unpredictable filter.
        let table = table(&mut state);
        let plan = bind(&table, &query).expect("the query names existing columns");
        let mut results = Vec::new();
        for (backend, times) in backends.iter().zip(&mut times) {
            let start = Instant::now();
            let result = backend.execute(black_box(&table), black_box(&plan));
            let elapsed = start.elapsed();
            results.push(black_box(result).expect("the sums fit in i64"));
            if run >= WARM_UP {
                times.push(elapsed);
            }
        }
        assert_eq!(results[0], results[1], "the backends disagree, so no timing is valid");
    }

    println!("{ROWS} rows, about 50% pass, {REGIONS} groups, {RUNS} runs after {WARM_UP}");
    println!(
        "{:<12}{:>12}{:>12}{:>12}{:>10}",
        "backend", "median us", "p10 us", "p90 us", "ns/row"
    );
    for (backend, times) in backends.iter().zip(&mut times) {
        times.sort();
        let us = |percent: usize| micros(times[(RUNS - 1) * percent / 100]);
        let (median, p10, p90) = (us(50), us(10), us(90));
        let per_row = median * 1000.0 / ROWS as f64;
        println!("{:<12}{median:>12.1}{p10:>12.1}{p90:>12.1}{per_row:>10.2}", backend.name());
    }
    let [reference, vectorised] = times.map(|times| micros(times[RUNS / 2]));
    println!("median ratio {:.1}", reference / vectorised);
}

fn table(state: &mut u64) -> Table {
    let mut below = |n: u64| next(state) % n;
    let filter = (0..ROWS).map(|_| below(1000) as i64).collect();
    let region = DictColumn::from_strs((0..ROWS).map(|_| format!("region {}", below(REGIONS))));
    let units = (0..ROWS).map(|_| below(1000) as i64).collect();
    Table::new(vec![
        ("filter", Column::I64(filter)),
        ("region", Column::Dict(region)),
        ("units", Column::I64(units)),
    ])
    .expect("columns have one length and distinct names")
}

fn micros(time: Duration) -> f64 {
    time.as_secs_f64() * 1e6
}

/// SplitMix64 (Steele, Lea, Flood: "Fast Splittable Pseudorandom Number
/// Generators", OOPSLA 2014).
fn next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}
