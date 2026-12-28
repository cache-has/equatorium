//! What LLVM's code saves in running, against Cranelift's, for the same loops, and whether
//! that pays for its compile. Four shapes (a sum, four aggregates, a sum by a key of 1,000
//! values in an array, a sum by a key of 50,000 values spread wide in a hash table), at
//! 10%, 50% and 90% of rows passing, on 65,536 and 1,048,576 rows. Each compiler gets a
//! fresh engine per cell: its first run (compile and run) is timed on five fresh engines,
//! then warm runs on three tables in turn, so that the branch predictor cannot learn one
//! row order. Every compiler must give the same result on every run.
//!
//! Prints one line per cell and compiler: the warm median, 10th and 90th percentile, the
//! median first run, and the warm median of the time in generated code alone
//! (`Execution::generated`), in microseconds.

#[allow(dead_code)]
mod common;

use std::hint::black_box;
use std::time::{Duration, Instant};

use common::{next, summary};
use equatorium::{
    Aggregate, ArithOp, Asterism, CmpOp, Column, Engine, Expr, Level, Literal, Mode, Plan, Pred,
    Query, ResultSet, Table, bind,
};

const WARM_UP: usize = 3;
const RUNS: usize = 15;
const FRESH: usize = 5;
const TABLES: usize = 3;
const COMPILERS: [&str; 3] = ["cranelift", "llvm-O0", "llvm-O2"];

fn engine(compiler: usize) -> Engine {
    match compiler {
        0 => Engine::new(),
        1 => Engine::with_llvm(Level::O0),
        _ => Engine::with_llvm(Level::O2),
    }
    .expect("EQUATORIUM_MODE is not set")
}

fn main() {
    let filter = |pass: i64| Pred::cmp("f", CmpOp::Lt, Literal::I64(pass * 10));
    type Shape = fn(Query) -> Query;
    let shapes: [(&str, Shape); 4] = [
        ("sum", |q| q.aggregate(Aggregate::Sum("v".into()))),
        ("four aggregates", |q| {
            let square = Expr::arith(ArithOp::Mul, Expr::column("x"), Expr::column("x"));
            q.aggregate(Aggregate::Count)
                .aggregate(Aggregate::Sum("v".into()))
                .aggregate(Aggregate::Min("v".into()))
                .aggregate(Aggregate::Avg(square))
        }),
        ("by array key", |q| q.group_by("small").aggregate(Aggregate::Sum("v".into()))),
        ("by hash key", |q| q.group_by("wide").aggregate(Aggregate::Sum("v".into()))),
    ];
    println!("shape,rows,pass_percent,compiler,warm_us,p10_us,p90_us,first_us,loop_us");
    let mut state = 1;
    for rows in [1 << 16, 1 << 20] {
        let tables: Vec<Asterism> = (0..TABLES).map(|_| table(rows, &mut state)).collect();
        for (name, shape) in shapes {
            for pass in [10, 50, 90] {
                let query = shape(Query::new().filter(filter(pass)));
                let plan = bind(&tables[0], &query).expect("the query names existing columns");
                for (compiler, label) in COMPILERS.iter().enumerate() {
                    let (warm, first, generated) = measure(compiler, &tables, &plan);
                    let [median, p10, p90] = warm;
                    println!(
                        "{name},{rows},{pass},{label},{median:.0},{p10:.0},{p90:.0},{first:.0},\
                         {generated:.0}"
                    );
                }
            }
        }
    }
}

/// The warm summary, the median first run and the warm median in generated code, after
/// checking every run against the first compiler's result for the same table.
fn measure(compiler: usize, tables: &[Asterism], plan: &Plan) -> ([f64; 3], f64, f64) {
    let expected: Vec<ResultSet> = tables.iter().map(|t| run(&engine(0), t, plan).0).collect();
    let mut firsts: Vec<Duration> = (0..FRESH)
        .map(|_| {
            let (result, time, _) = run(&engine(compiler), &tables[0], plan);
            check(&expected[0], &result);
            time
        })
        .collect();
    let first = summary(&mut firsts)[0];
    let engine = engine(compiler);
    let (mut times, mut generated) = (Vec::new(), Vec::new());
    for i in 0..WARM_UP + RUNS {
        let t = i % tables.len();
        let (result, time, in_code) = run(&engine, &tables[t], plan);
        check(&expected[t], &result);
        if i >= WARM_UP {
            times.push(time);
            generated.push(in_code);
        }
    }
    (summary(&mut times), first, summary(&mut generated)[0])
}

fn run(engine: &Engine, table: &Asterism, plan: &Plan) -> (ResultSet, Duration, Duration) {
    let start = Instant::now();
    let execution = engine.execute(black_box(table), black_box(plan), Mode::Compile);
    let time = start.elapsed();
    let execution = black_box(execution).expect("every shape is supported and its sums fit");
    (execution.result, time, execution.generated.expect("a compiled run"))
}

fn check(expected: &ResultSet, found: &ResultSet) {
    assert!(expected.approx_eq(found, 1e-12), "the compilers disagree, so no timing is valid");
}

/// `f` in 0 to 999, so `f < 10 * pass` passes `pass`%; `small` 1,000 values; `wide` 50,000
/// values spread wide; the same ranges in every table, so the code fits them all.
fn table(rows: usize, state: &mut u64) -> Asterism {
    let mut draw = |n: u64| -> Vec<i64> { (0..rows).map(|_| (next(state) % n) as i64).collect() };
    let (f, v, small) = (draw(1000), draw(1000), draw(1000));
    let mut wide = draw(50_000);
    wide.iter_mut().for_each(|w| *w *= 1_000_003);
    // The extremes of every column, in the first two rows.
    let ends = |mut c: Vec<i64>, low: i64, high: i64| {
        (c[0], c[1]) = (low, high);
        c
    };
    let x = draw(1000).into_iter().map(|x| x as f64 / 100.0).collect();
    Asterism::from(
        Table::new(vec![
            ("f", Column::I64(ends(f, 0, 999))),
            ("v", Column::I64(ends(v, 0, 999))),
            ("x", Column::F64(x)),
            ("small", Column::I64(ends(small, 0, 999))),
            ("wide", Column::I64(ends(wide, 0, 49_999 * 1_000_003))),
        ])
        .expect("columns of one length, distinct names"),
    )
}
