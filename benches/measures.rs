//! What an expression in a measure costs each backend, against the same values stored as
//! a column and summed. One table, every arm over it: `a`, `b` in 0 to 999; `ab` holding
//! `a * b`; `e` holding `a * b + a - b + 2`; `n` holding `a` with 1 row in 64 null; `f`
//! for the filter, in 0 to 999; `g`, 16 groups (an array).
//!
//! Arms, each one sum: `a` and `a * 2` (one node, no second column); `ab` and `a * b`;
//! `e` and the four nodes that make it; `n` and `n * 2` (the measure's validity). Cells:
//! no group-by or `g`, all rows or `f < 100` (10%). 1,048,576 rows, warm: compiled before
//! timing, so compile time is excluded. Arms take turns going first. Prints, per cell and
//! arm, the median, 10th and 90th percentile of the timed runs in microseconds.

mod common;

use std::hint::black_box;
use std::time::{Duration, Instant};

use common::{next, summary};
use equatorium::{
    Aggregate, ArithOp, Asterism, CmpOp, Column, Engine, Expr, Literal, Mode, Pred, Query, Table,
    bind,
};

const ROWS: usize = 1 << 20;
const WARM_UP: usize = 3;
const TIMED: usize = 21;

fn main() {
    let table = table();
    let (a, b) = (Expr::column("a"), Expr::column("b"));
    let arith = Expr::arith;
    let two = || Expr::Literal(Literal::I64(2));
    let four = arith(
        ArithOp::Add,
        arith(
            ArithOp::Sub,
            arith(ArithOp::Add, arith(ArithOp::Mul, a.clone(), b.clone()), a.clone()),
            b.clone(),
        ),
        two(),
    );
    let arms: [(&str, Expr); 8] = [
        ("a", a.clone()),
        ("a*2", arith(ArithOp::Mul, a.clone(), two())),
        ("ab", Expr::column("ab")),
        ("a*b", arith(ArithOp::Mul, a.clone(), b.clone())),
        ("e", Expr::column("e")),
        ("a*b+a-b+2", four),
        ("n", Expr::column("n")),
        ("n*2", arith(ArithOp::Mul, Expr::column("n"), two())),
    ];
    println!("grouped,filtered,arm,mode,median_us,p10_us,p90_us");
    for grouped in [false, true] {
        for filtered in [false, true] {
            let plans: Vec<_> = arms
                .iter()
                .map(|(_, measure)| {
                    let mut query = Query::new().aggregate(Aggregate::Sum(measure.clone()));
                    if grouped {
                        query = query.group_by("g");
                    }
                    if filtered {
                        query = query.filter(Pred::cmp("f", CmpOp::Lt, Literal::I64(100)));
                    }
                    bind(&table, &query).expect("values 0 to 999 stay in range")
                })
                .collect();
            for mode in [Mode::Interpret, Mode::Compile] {
                let engine = Engine::new().expect("EQUATORIUM_MODE is not set");
                let mut times = vec![Vec::<Duration>::new(); arms.len()];
                for run in 0..WARM_UP + TIMED {
                    for i in (0..arms.len()).map(|i| (i + run) % arms.len()) {
                        let start = Instant::now();
                        let found = engine.execute(black_box(&table), &plans[i], mode);
                        let elapsed = start.elapsed();
                        black_box(found).expect("both modes run every arm");
                        if run >= WARM_UP {
                            times[i].push(elapsed);
                        }
                    }
                }
                for ((name, _), times) in arms.iter().zip(&mut times) {
                    let [median, p10, p90] = summary(times);
                    println!("{grouped},{filtered},{name},{mode:?},{median:.1},{p10:.1},{p90:.1}");
                }
            }
        }
    }
}

fn table() -> Asterism {
    let mut state = 7;
    let mut column = |values: u64| -> Vec<i64> {
        (0..ROWS).map(|_| (next(&mut state) % values) as i64).collect()
    };
    let (a, b, f, g) = (column(1000), column(1000), column(1000), column(16));
    let ab: Vec<i64> = a.iter().zip(&b).map(|(a, b)| a * b).collect();
    let e: Vec<i64> = a.iter().zip(&b).map(|(a, b)| a * b + a - b + 2).collect();
    let valid: Vec<bool> = (0..ROWS).map(|_| !next(&mut state).is_multiple_of(64)).collect();
    let columns = vec![
        ("a", Column::I64(a.clone()), None),
        ("b", Column::I64(b), None),
        ("ab", Column::I64(ab), None),
        ("e", Column::I64(e), None),
        ("n", Column::I64(a), Some(valid)),
        ("f", Column::I64(f), None),
        ("g", Column::I64(g), None),
    ];
    Asterism::from(Table::with_nulls(columns).expect("columns have one length and distinct names"))
}
