//! Time per row against the number of arithmetic nodes in a filter, interpreted and
//! compiled, and the time to compile. Interpreting pays per node per batch, compiling per
//! shape: this shows both as the tree grows.
//!
//! The filter is a left-deep chain over four columns, compared with the median of the
//! chain on a sample, so about half the rows pass; no group-by, one sum. Integers
//! alternate `+` and `-` over values 0 to 999; floats cycle `+ - * /` over [0.5, 2).
//! Zero nodes is a column against a literal. Each run gets a new table, and the modes
//! take turns going first. Prints one line of comma-separated values per cell: medians,
//! the compile time as a fresh engine's first compiled run less the warm median.

mod common;

use std::hint::black_box;
use std::time::{Duration, Instant};

use common::{next, summary};
use equatorium::{
    Aggregate, ArithOp, Asterism, CmpOp, Column, Engine, Expr, Literal, Mode, Pred, Query, Table,
    bind,
};

const NODES: [usize; 6] = [0, 1, 2, 4, 8, 16];
const MODES: [Mode; 2] = [Mode::Interpret, Mode::Compile];
const WARM_UP: usize = 2;
const MIN_RUNS: usize = 7;
const MAX_RUNS: usize = 40;
const TIME_PER_CELL: Duration = Duration::from_millis(240);
const FRESH_ENGINES: usize = 5;
const SAMPLE: usize = 4096;

fn main() {
    let mut state = 1;
    println!("type,nodes,rows,interpret_ns_row,compile_ns_row,compile_us");
    for float in [false, true] {
        for rows in [1 << 16, 1 << 20] {
            for nodes in NODES {
                measure(float, nodes, rows, &mut state);
            }
        }
    }
}

fn measure(float: bool, nodes: usize, rows: usize, state: &mut u64) {
    let engines = MODES.map(|_| Engine::new().expect("EQUATORIUM_MODE is not set"));
    let mut times = [const { Vec::new() }; 2];
    let mut spent = Duration::ZERO;
    let mut run = 0;
    while run < WARM_UP + MIN_RUNS || (spent < TIME_PER_CELL && run < WARM_UP + MAX_RUNS) {
        for mode in (0..2).map(|i| (i + run) % 2) {
            let elapsed = time(&engines[mode], MODES[mode], float, nodes, rows, state);
            if run >= WARM_UP {
                times[mode].push(elapsed);
                spent += elapsed;
            }
        }
        run += 1;
    }
    let [interpret, compile] = times.map(|mut times| summary(&mut times)[0]);
    let mut first: Vec<_> = (0..FRESH_ENGINES)
        .map(|_| {
            let engine = Engine::new().expect("EQUATORIUM_MODE is not set");
            time(&engine, Mode::Compile, float, nodes, rows, state)
        })
        .collect();
    let compile_us = summary(&mut first)[0] - compile;
    let per_row = |us: f64| us * 1000.0 / rows as f64;
    let kind = if float { "f64" } else { "i64" };
    println!(
        "{kind},{nodes},{rows},{:.3},{:.3},{compile_us:.1}",
        per_row(interpret),
        per_row(compile)
    );
}

fn time(
    engine: &Engine,
    mode: Mode,
    float: bool,
    nodes: usize,
    rows: usize,
    state: &mut u64,
) -> Duration {
    let (table, query) = generate(float, nodes, rows, state);
    let plan = bind(&table, &query).expect("the chain stays in range");
    let start = Instant::now();
    let execution = engine.execute(black_box(&table), &plan, mode);
    let elapsed = start.elapsed();
    black_box(execution).expect("both modes run it");
    elapsed
}

fn generate(float: bool, nodes: usize, rows: usize, state: &mut u64) -> (Asterism, Query) {
    let names = ["c0", "c1", "c2", "c3"];
    let ops: &[ArithOp] = if float {
        &[ArithOp::Add, ArithOp::Sub, ArithOp::Mul, ArithOp::Div]
    } else {
        &[ArithOp::Add, ArithOp::Sub]
    };
    let step = |i: usize| (ops[(i - 1) % ops.len()], i % names.len());
    let mut chain = Expr::column(names[0]);
    for i in 1..=nodes {
        let (op, col) = step(i);
        chain = Expr::arith(op, chain, Expr::column(names[col]));
    }
    // The chain for one row, in the order every backend computes it.
    let value = |row: &[f64]| {
        (1..=nodes).fold(row[0], |acc, i| match step(i) {
            (ArithOp::Add, col) => acc + row[col],
            (ArithOp::Sub, col) => acc - row[col],
            (ArithOp::Mul, col) => acc * row[col],
            (ArithOp::Div, col) => acc / row[col],
        })
    };
    let columns: Vec<Vec<f64>> = (0..names.len())
        .map(|_| {
            let draw = |state: &mut u64| {
                if float {
                    0.5 + (next(state) % (1 << 20)) as f64 / (1 << 20) as f64 * 1.5
                } else {
                    (next(state) % 1000) as f64
                }
            };
            (0..rows).map(|_| draw(state)).collect()
        })
        .collect();
    let mut sample: Vec<f64> = (0..SAMPLE)
        .map(|_| {
            let row = (next(state) % rows as u64) as usize;
            value(&columns.iter().map(|c| c[row]).collect::<Vec<_>>())
        })
        .collect();
    sample.sort_by(f64::total_cmp);
    let median = sample[SAMPLE / 2];
    let (literal, table_columns) = if float {
        let columns = columns.into_iter().map(Column::F64).collect::<Vec<_>>();
        (Literal::F64(median), columns)
    } else {
        // Integer sums of integers are exact in `f64` at these sizes.
        let columns =
            columns.into_iter().map(|c| Column::I64(c.into_iter().map(|v| v as i64).collect()));
        (Literal::I64(median as i64), columns.collect())
    };
    let table = Asterism::from(
        Table::new(names.into_iter().zip(table_columns).collect())
            .expect("columns have one length and distinct names"),
    );
    let query = Query::new()
        .filter(Pred::compare(chain, CmpOp::Gt, Expr::Literal(literal)))
        .aggregate(Aggregate::Sum(names[0].to_owned()));
    (table, query)
}
