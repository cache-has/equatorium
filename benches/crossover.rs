//! Finds the row count at which compiling a query pays: one `i64` comparison
//! and one `i64` sum, over a range of table sizes. Ungrouped, the share of rows
//! that pass varies; grouped by a string column, the number of groups does.
//! Single thread; `bind` is not timed.

mod common;

use std::hint::black_box;
use std::time::Instant;

use common::{next, summary};
use equatorium::{
    Aggregate, Backend, CmpOp, Column, Compiled, DictColumn, Literal, Pred, Query, Table,
    Vectorised, bind,
};

/// The literal and the number of groups asked for, 0 being no group-by. The
/// filter is `< literal` on uniform 0..999, so 10, 500 and 990 pass 1%, 50% and 99%.
const SHAPES: [(i64, usize); 7] =
    [(10, 0), (500, 0), (990, 0), (500, 1), (500, 16), (500, 256), (500, 4096)];
const WARM_UP: usize = 20;
const RUNS: usize = 201;

fn main() {
    let mut state = 1;
    println!("{RUNS} runs after {WARM_UP}; times are median (p10 to p90) in us");
    println!("found: mean number of groups in the tables; ns/row leaves out set-up");
    println!(
        "{:>5}{:>7}{:>8}{:>9}{:>26}{:>26}{:>26}{:>26}{:>26}{:>12}{:>12}",
        "pass",
        "groups",
        "found",
        "rows",
        "vectorised",
        "compiled, total",
        "compile alone",
        "vec set-up",
        "compiled set-up",
        "vec ns/row",
        "run ns/row"
    );
    for (literal, groups) in SHAPES {
        let names: Vec<String> = (0..groups).map(|group| format!("group {group}")).collect();
        let mut first_win = None;
        for rows in (10..=22).map(|power| 1 << power) {
            let (times, found) = measure(rows, literal, &names, &mut state);
            let [vectorised, compiled, compile, vec_setup, compiled_setup] = times;
            let per_row = |us: f64| us * 1000.0 / rows as f64;
            println!(
                "{:>4}%{groups:>7}{found:>8.0}{rows:>9}{}{}{}{}{}{:>12.2}{:>12.2}",
                literal / 10,
                show(vectorised),
                show(compiled),
                show(compile),
                show(vec_setup),
                show(compiled_setup),
                per_row(vectorised[0] - vec_setup[0]),
                per_row(compiled[0] - compiled_setup[0]),
            );
            if compiled[0] < vectorised[0] {
                first_win.get_or_insert(rows);
            }
        }
        match first_win {
            Some(rows) => println!("compiled first wins at {rows} rows\n"),
            None => println!("compiled never wins in this range\n"),
        }
    }
}

/// Summaries for `Vectorised`, `Compiled`, `Compiled` on an empty table, which
/// generates and frees the code but loops over nothing, then both backends on one
/// passing row per group, which adds filling the groups and building the result.
/// Also the mean number of groups found.
fn measure(rows: usize, literal: i64, names: &[String], state: &mut u64) -> ([[f64; 3]; 5], f64) {
    let mut query = Query::new()
        .filter(Pred::cmp("filter", CmpOp::Lt, Literal::I64(literal)))
        .aggregate(Aggregate::Sum("units".into()));
    if !names.is_empty() {
        query = query.group_by("key");
    }
    let empty = table(vec![], DictColumn::from_strs([""; 0]), state);
    let mut times = [const { Vec::new() }; 5];
    let mut found = 0;
    for run in 0..WARM_UP + RUNS {
        // New data every run: the branch predictor learns a replayed row order.
        let filter = (0..rows).map(|_| (next(state) % 1000) as i64).collect();
        let keys = DictColumn::from_strs((0..rows).map(|_| match names {
            [] => "",
            _ => &names[next(state) as usize % names.len()],
        }));
        let one_each = DictColumn::from_strs(keys.values());
        let groups = keys.values().len();
        let full = table(filter, keys, state);
        let setup = table(vec![0; groups], one_each, state);
        let plan = bind(&full, &query).expect("the query names existing columns");
        let cases: [(&dyn Backend, &Table); 5] = [
            (&Vectorised, &full),
            (&Compiled, &full),
            (&Compiled, &empty),
            (&Vectorised, &setup),
            (&Compiled, &setup),
        ];
        let mut results = [const { None }; 5];
        // Each case takes each place in the order equally often, since the first
        // to run finds the caches as the table builder left them.
        for case in (0..5).map(|i| (i + run) % 5) {
            let (backend, table) = cases[case];
            let start = Instant::now();
            let result = backend.execute(black_box(table), black_box(&plan));
            let elapsed = start.elapsed();
            results[case] = Some(black_box(result).expect("the shape is supported and sums fit"));
            if run >= WARM_UP {
                times[case].push(elapsed);
            }
        }
        assert_eq!(results[0], results[1], "the backends disagree, so no timing is valid");
        assert_eq!(results[3], results[4], "the backends disagree, so no timing is valid");
        if run >= WARM_UP && !names.is_empty() {
            found += groups;
        }
    }
    (times.map(|mut times| summary(&mut times)), found as f64 / RUNS as f64)
}

fn show([median, p10, p90]: [f64; 3]) -> String {
    format!("{:>26}", format!("{median:.1} ({p10:.1} to {p90:.1})"))
}

fn table(filter: Vec<i64>, keys: DictColumn, state: &mut u64) -> Table {
    let units = filter.iter().map(|_| (next(state) % 1000) as i64).collect();
    Table::new(vec![
        ("filter", Column::I64(filter)),
        ("key", Column::Dict(keys)),
        ("units", Column::I64(units)),
    ])
    .expect("columns have one length and distinct names")
}
