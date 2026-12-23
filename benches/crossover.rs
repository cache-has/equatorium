//! Finds the row count at which compiling a query pays: one `i64` comparison
//! and one `i64` sum, over a range of table sizes. Ungrouped, the share of rows
//! that pass varies; grouped by a string or an integer column, the number of
//! groups does. Single thread; `bind` is not timed.
//!
//! `cargo bench --bench crossover -- integer` runs the integer columns alone.

mod common;

use std::collections::HashSet;
use std::hint::black_box;
use std::time::Instant;

use common::{next, summary};
use equatorium::{
    Aggregate, Asterism, Backend, CmpOp, Column, Compiled, DictColumn, Literal, Pred, Query, Table,
    Vectorised, bind,
};

#[derive(Clone, Copy, PartialEq)]
enum Key {
    None,
    /// Random over this many strings.
    Str(usize),
    /// Random over this many integers.
    Int(usize),
    /// This many integers in ascending order, with equally many rows each.
    SortedInt(usize),
}

/// The literal and the group-by column. The filter is `< literal` on uniform
/// 0..999, so 10, 500 and 990 pass 1%, 50% and 99%.
const SHAPES: [(i64, Key); 10] = [
    (10, Key::None),
    (500, Key::None),
    (990, Key::None),
    (500, Key::Str(1)),
    (500, Key::Str(16)),
    (500, Key::Str(256)),
    (500, Key::Str(4096)),
    (500, Key::SortedInt(4096)),
    (500, Key::Int(16)),
    (500, Key::Int(1 << 20)),
];

fn main() {
    let only_integer = std::env::args().any(|arg| arg == "integer");
    let mut state = 1;
    println!("times are median (p10 to p90) in us");
    println!("found: mean number of groups in the tables; ns/row leaves out set-up");
    println!(
        "{:>5}{:>17}{:>6}{:>9}{:>9}{:>26}{:>26}{:>26}{:>26}{:>26}{:>12}{:>12}",
        "pass",
        "key",
        "runs",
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
    for (literal, key) in SHAPES {
        let (label, integer) = match key {
            Key::None => ("none".to_owned(), false),
            Key::Str(n) => (format!("str {n}"), false),
            Key::Int(n) => (format!("int {n}"), true),
            Key::SortedInt(n) => (format!("sorted int {n}"), true),
        };
        if only_integer && !integer {
            continue;
        }
        // Sorting a million result rows five times a run makes the last shape slow.
        let (warm_up, runs) = if key == Key::Int(1 << 20) { (5, 31) } else { (20, 201) };
        let mut first_win = None;
        for rows in (10..=22).map(|power| 1 << power) {
            let (times, found) = measure(rows, literal, key, warm_up, runs, &mut state);
            let [vectorised, compiled, compile, vec_setup, compiled_setup] = times;
            let per_row = |us: f64| us * 1000.0 / rows as f64;
            println!(
                "{:>4}%{label:>17}{runs:>6}{found:>9.0}{rows:>9}{}{}{}{}{}{:>12.2}{:>12.2}",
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
fn measure(
    rows: usize,
    literal: i64,
    key: Key,
    warm_up: usize,
    runs: usize,
    state: &mut u64,
) -> ([[f64; 3]; 5], f64) {
    let mut query = Query::new()
        .filter(Pred::cmp("filter", CmpOp::Lt, Literal::I64(literal)))
        .aggregate(Aggregate::Sum("units".into()));
    if key != Key::None {
        query = query.group_by("key");
    }
    let names: Vec<String> = match key {
        Key::Str(n) => (0..n).map(|group| format!("group {group}")).collect(),
        _ => vec![],
    };
    let empty = table(vec![], key_columns(key, &names, 0, state).0, state);
    let mut times = [const { Vec::new() }; 5];
    let mut found = 0;
    for run in 0..warm_up + runs {
        // New data every run: the branch predictor learns a replayed row order.
        let filter = (0..rows).map(|_| (next(state) % 1000) as i64).collect();
        let (keys, one_each) = key_columns(key, &names, rows, state);
        let groups = one_each.len();
        let full = table(filter, keys, state);
        let setup = table(vec![0; groups], one_each, state);
        let plan = bind(&full, &query).expect("the query names existing columns");
        let cases: [(&dyn Backend, &Asterism); 5] = [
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
            if run >= warm_up {
                times[case].push(elapsed);
            }
        }
        assert_eq!(results[0], results[1], "the backends disagree, so no timing is valid");
        assert_eq!(results[3], results[4], "the backends disagree, so no timing is valid");
        if run >= warm_up && key != Key::None {
            found += groups;
        }
    }
    (times.map(|mut times| summary(&mut times)), found as f64 / runs as f64)
}

/// A group-by column, and one that holds each of its values once.
fn key_columns(key: Key, names: &[String], rows: usize, state: &mut u64) -> (Column, Column) {
    let integers = |keys: Vec<i64>| {
        let mut seen = HashSet::new();
        let one_each = keys.iter().copied().filter(|&key| seen.insert(key)).collect();
        (Column::I64(keys), Column::I64(one_each))
    };
    match key {
        Key::Int(n) => integers((0..rows).map(|_| (next(state) % n as u64) as i64).collect()),
        Key::SortedInt(n) => integers((0..rows).map(|row| (row * n / rows) as i64).collect()),
        Key::None | Key::Str(_) => {
            let keys = DictColumn::from_strs((0..rows).map(|_| match names {
                [] => "",
                _ => &names[next(state) as usize % names.len()],
            }))
            .unwrap();
            let one_each = DictColumn::from_strs(keys.values()).unwrap();
            (Column::Dict(keys), Column::Dict(one_each))
        }
    }
}

fn show([median, p10, p90]: [f64; 3]) -> String {
    format!("{:>26}", format!("{median:.1} ({p10:.1} to {p90:.1})"))
}

fn table(filter: Vec<i64>, keys: Column, state: &mut u64) -> Asterism {
    let units = filter.iter().map(|_| (next(state) % 1000) as i64).collect();
    Asterism::from(
        Table::new(vec![
            ("filter", Column::I64(filter)),
            ("key", keys),
            ("units", Column::I64(units)),
        ])
        .expect("columns have one length and distinct names"),
    )
}
