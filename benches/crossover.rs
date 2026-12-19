//! Finds the row count at which compiling a query pays: one `i64` comparison
//! and one `i64` sum, over a range of table sizes and selectivities. Single
//! thread; `bind` is not timed.

mod common;

use std::hint::black_box;
use std::time::Instant;

use common::{next, summary};
use equatorium::{
    Aggregate, Backend, CmpOp, Column, Compiled, Literal, Pred, Query, Table, Vectorised, bind,
};

/// The filter is `< literal` on uniform 0..999, so these pass 1%, 50% and 99%.
const LITERALS: [i64; 3] = [10, 500, 990];
const WARM_UP: usize = 20;
const RUNS: usize = 201;

fn main() {
    let mut state = 1;
    println!("{RUNS} runs after {WARM_UP}; times are median (p10 to p90) in us");
    println!(
        "{:>5}{:>9}{:>26}{:>26}{:>26}{:>12}{:>12}",
        "pass",
        "rows",
        "vectorised",
        "compiled, total",
        "compile alone",
        "vec ns/row",
        "run ns/row"
    );
    for literal in LITERALS {
        let mut first_win = None;
        for rows in (10..=22).map(|power| 1 << power) {
            let [vectorised, compiled, compile] = measure(rows, literal, &mut state);
            let per_row = |us: f64| us * 1000.0 / rows as f64;
            println!(
                "{:>4}%{rows:>9}{}{}{}{:>12.2}{:>12.2}",
                literal / 10,
                show(vectorised),
                show(compiled),
                show(compile),
                per_row(vectorised[0]),
                per_row(compiled[0] - compile[0]),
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

/// Summaries for `Vectorised`, `Compiled`, and `Compiled` on an empty table,
/// which generates and frees the code but loops over nothing.
fn measure(rows: usize, literal: i64, state: &mut u64) -> [[f64; 3]; 3] {
    let query = Query::new()
        .filter(Pred::cmp("filter", CmpOp::Lt, Literal::I64(literal)))
        .aggregate(Aggregate::Sum("units".into()));
    let empty = table(0, state);
    let mut times = [const { Vec::new() }; 3];
    for run in 0..WARM_UP + RUNS {
        // New data every run: the branch predictor learns a replayed row order.
        let table = table(rows, state);
        let plan = bind(&table, &query).expect("the query names existing columns");
        let cases: [(&dyn Backend, &Table); 3] =
            [(&Vectorised, &table), (&Compiled, &table), (&Compiled, &empty)];
        let mut results = [const { None }; 3];
        // Each case takes each place in the order equally often, since the first
        // to run finds the caches as the table builder left them.
        for case in (0..3).map(|i| (i + run) % 3) {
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
    }
    times.map(|mut times| summary(&mut times))
}

fn show([median, p10, p90]: [f64; 3]) -> String {
    format!("{:>26}", format!("{median:.1} ({p10:.1} to {p90:.1})"))
}

fn table(rows: usize, state: &mut u64) -> Table {
    let mut column = || Column::I64((0..rows).map(|_| (next(state) % 1000) as i64).collect());
    Table::new(vec![("filter", column()), ("units", column())])
        .expect("columns have one length and distinct names")
}
