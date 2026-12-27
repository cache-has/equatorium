//! How well `Mode::Auto` chooses, against the other two modes, for an engine that has
//! generated its code already. The limits of `Auto` were fitted to such timings of the
//! first two.
//!
//! Every mode gets tables of its own, from the same distribution and new for every run:
//! one that ran on a table that another has just read would find it in the caches, and
//! its order in the branch predictor. Prints one line of comma-separated values per
//! cell: medians in microseconds, and what `Auto` ran last. Takes about ten minutes.

mod common;

use std::hint::black_box;
use std::time::{Duration, Instant};

use common::{next, summary};
use equatorium::{
    Aggregate, Asterism, CmpOp, Column, DictColumn, Engine, Literal, Mode, Pred, Query, Table, bind,
};

const MODES: [Mode; 3] = [Mode::Interpret, Mode::Compile, Mode::Auto];
/// Enough for `Auto` to compile if it wants to: it needs 100,000 rows scanned.
const WARM_UP_ROWS: usize = 120_000;
const MIN_RUNS: usize = 7;
const MAX_RUNS: usize = 40;
const TIME_PER_CELL: Duration = Duration::from_millis(240);

struct Cell<'a> {
    /// A letter for each group-by column: `s` for strings, `i` for integers.
    key: &'a str,
    /// All combinations are equally likely.
    groups: usize,
    /// Sums, and a minimum and a maximum if there are more than two.
    aggregates: usize,
    pass_percent: i64,
    rows: usize,
}

fn main() {
    let keys = [
        ("", 1),
        ("s", 16),
        ("s", 1000),
        ("i", 16),
        ("i", 1000),
        ("i", 50_000),
        ("ss", 900),
        ("is", 900),
        ("ii", 10_000),
    ];
    let mut state = 1;
    println!("key,groups,aggregates,pass,rows,interpret_us,compile_us,auto_us,auto_ran");
    for (key, groups) in keys {
        for aggregates in [1, 3, 8] {
            for pass_percent in [1, 5, 15, 30, 60, 90] {
                for rows in [1 << 12, 1 << 14, 1 << 16, 1 << 18, 1 << 20] {
                    measure(&Cell { key, groups, aggregates, pass_percent, rows }, &mut state);
                }
            }
        }
    }
}

fn measure(cell: &Cell, state: &mut u64) {
    let engines = MODES.map(|_| Engine::new().expect("EQUATORIUM_MODE is not set"));
    let warm_up = 2 + WARM_UP_ROWS / cell.rows;
    let mut times = [const { Vec::new() }; 3];
    let mut ran = "";
    let mut spent = Duration::ZERO;
    let mut run = 0;
    while run < warm_up + MIN_RUNS || (spent < TIME_PER_CELL && run < warm_up + MAX_RUNS) {
        for mode in (0..3).map(|i| (i + run) % 3) {
            let (table, query) = generate(cell, state);
            let plan = bind(&table, &query).expect("the query names existing columns");
            let start = Instant::now();
            let execution = engines[mode].execute(black_box(&table), &plan, MODES[mode]);
            let elapsed = start.elapsed();
            let execution = black_box(execution).expect("every mode runs it, and sums fit");
            if run >= warm_up {
                times[mode].push(elapsed);
                spent += elapsed;
            }
            if MODES[mode] == Mode::Auto {
                ran = execution.backend;
            }
        }
        run += 1;
    }
    let Cell { key, groups, aggregates, pass_percent, rows } = cell;
    let [interpret, compile, auto] = times.map(|mut times| summary(&mut times)[0]);
    println!(
        "{key},{groups},{aggregates},{pass_percent},{rows},\
         {interpret:.1},{compile:.1},{auto:.1},{ran}"
    );
}

fn generate(cell: &Cell, state: &mut u64) -> (Asterism, Query) {
    let rows = cell.rows;
    let mut random = |n: u64| (0..rows).map(|_| (next(state) % n) as i64).collect::<Vec<_>>();
    let mut columns = vec![("filter".to_owned(), Column::I64(random(100)))];
    let mut query =
        Query::new().filter(Pred::cmp("filter", CmpOp::Lt, Literal::I64(cell.pass_percent)));
    for i in 0..cell.aggregates {
        let name = format!("value{i}");
        query = query.aggregate(match i {
            2 => Aggregate::Min(name.clone().into()),
            3 => Aggregate::Max(name.clone().into()),
            _ => Aggregate::Sum(name.clone().into()),
        });
        columns.push((name, Column::I64(random(1000))));
    }
    let width = cell.key.len().max(1) as f64;
    let values = (cell.groups as f64).powf(1.0 / width).round() as u64;
    for (i, kind) in cell.key.chars().enumerate() {
        let keys = random(values);
        let column = if kind == 's' {
            let names: Vec<String> = (0..values).map(|value| format!("value {value:06}")).collect();
            Column::Dict(
                DictColumn::from_strs(keys.iter().map(|&key| &names[key as usize])).unwrap(),
            )
        } else {
            Column::I64(keys)
        };
        let name = format!("key{i}");
        query = query.group_by(&name);
        columns.push((name, column));
    }
    (
        Asterism::from(Table::new(columns).expect("columns have one length and distinct names")),
        query,
    )
}
