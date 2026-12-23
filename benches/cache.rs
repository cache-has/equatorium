//! What a workload of many filter shapes costs once the code cache is full. Each cell
//! runs N different shapes in turn, the same order every pass, on one engine per mode;
//! the engine keeps the code of 256 shapes and drops one at random when another comes.
//!
//! Shapes are chains of four arithmetic nodes, `+` or `-`, each reading one of four
//! integer columns of values 0 to 999, compared by `>`, `>=`, `<` or `<=` with the
//! chain's median on a sample, so about half the rows pass; each shape has code of its
//! own. No group-by, one sum. One table per size, warm in the caches: what is measured
//! is the code, not the data. Enough passes before timing for `Auto` to have scanned
//! 100,000 rows of every shape. Prints the mean time per query over the timed passes,
//! in microseconds, for each mode.

// Means of whole passes here, not the medians `summary` gives.
#[allow(dead_code)]
mod common;

use std::hint::black_box;
use std::time::Instant;

use common::next;
use equatorium::{
    Aggregate, ArithOp, Asterism, CmpOp, Column, Engine, Expr, Literal, Mode, Plan, Pred, Query,
    Table, bind,
};

const SHAPES: [usize; 7] = [64, 128, 256, 257, 320, 512, 1024];
const MODES: [Mode; 3] = [Mode::Interpret, Mode::Compile, Mode::Auto];
const TIMED_PASSES: usize = 4;
const SAMPLE: usize = 4096;
const NAMES: [&str; 4] = ["c0", "c1", "c2", "c3"];

fn main() {
    let mut state = 1;
    println!("rows,shapes,interpret_us,compile_us,auto_us");
    for rows in [1 << 12, 1 << 16] {
        let columns: Vec<Vec<i64>> = (0..NAMES.len())
            .map(|_| (0..rows).map(|_| (next(&mut state) % 1000) as i64).collect())
            .collect();
        let table = Asterism::from(
            Table::new(NAMES.into_iter().zip(columns.iter().cloned().map(Column::I64)).collect())
                .expect("columns have one length and distinct names"),
        );
        let mut shapes = distinct_shapes();
        for i in (1..shapes.len()).rev() {
            shapes.swap(i, (next(&mut state) % (i as u64 + 1)) as usize);
        }
        let warm_up = 100_000_usize.div_ceil(rows) + 1;
        for n in SHAPES {
            let plans: Vec<Plan> = shapes[..n]
                .iter()
                .map(|&shape| plan(&table, &columns, shape, &mut state))
                .collect();
            let means = MODES.map(|mode| {
                let engine = Engine::new().expect("EQUATORIUM_MODE is not set");
                let run = |plans: &[Plan]| {
                    for plan in plans {
                        let execution = engine.execute(black_box(&table), plan, mode);
                        black_box(execution).expect("every mode runs it, and sums fit");
                    }
                };
                (0..warm_up).for_each(|_| run(&plans));
                let start = Instant::now();
                (0..TIMED_PASSES).for_each(|_| run(&plans));
                start.elapsed().as_secs_f64() * 1e6 / (TIMED_PASSES * n) as f64
            });
            let [interpret, compile, auto] = means;
            println!("{rows},{n},{interpret:.2},{compile:.2},{auto:.2}");
        }
    }
}

/// Shapes that need code of their own: generated code numbers columns by first use, so
/// chains that read the same pattern of columns under other names share it. One of each
/// pattern, with each of four comparisons, all near half the rows: 3,264 shapes.
/// A shape's bits 0 to 3 are the operators, 4 to 11 the columns, 12 and 13 the comparison.
fn distinct_shapes() -> Vec<usize> {
    let mut patterns = std::collections::HashSet::new();
    (0..1 << 14)
        .filter(|&shape| {
            let mut first_use = vec![0];
            let pattern: Vec<usize> = (0..4)
                .map(|i| shape >> (4 + 2 * i) & 3)
                .map(|col| match first_use.iter().position(|&c| c == col) {
                    Some(place) => place,
                    None => {
                        first_use.push(col);
                        first_use.len() - 1
                    }
                })
                .collect();
            patterns.insert((shape & 0xF, shape >> 12, pattern))
        })
        .collect()
}

fn plan(table: &Asterism, columns: &[Vec<i64>], shape: usize, state: &mut u64) -> Plan {
    let step = |i: usize| {
        let op = if shape >> i & 1 == 0 { ArithOp::Add } else { ArithOp::Sub };
        (op, shape >> (4 + 2 * i) & 3)
    };
    let chain = (0..4).fold(Expr::column(NAMES[0]), |chain, i| {
        let (op, col) = step(i);
        Expr::arith(op, chain, Expr::column(NAMES[col]))
    });
    let comparison = [CmpOp::Gt, CmpOp::Ge, CmpOp::Lt, CmpOp::Le][shape >> 12];
    let rows = columns[0].len() as u64;
    let mut sample: Vec<i64> = (0..SAMPLE)
        .map(|_| {
            let row = (next(state) % rows) as usize;
            (0..4).fold(columns[0][row], |acc, i| match step(i) {
                (ArithOp::Add, col) => acc + columns[col][row],
                (_, col) => acc - columns[col][row],
            })
        })
        .collect();
    sample.sort_unstable();
    let query = Query::new()
        .filter(Pred::compare(chain, comparison, Expr::Literal(Literal::I64(sample[SAMPLE / 2]))))
        .aggregate(Aggregate::Sum(NAMES[0].to_owned()));
    bind(table, &query).expect("the chain stays in range")
}
