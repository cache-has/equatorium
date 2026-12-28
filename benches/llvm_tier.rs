//! What the LLVM tier saves a workload, compile time included: a tiered engine against a
//! plain one, interleaved run by run on the same tables. Three workloads on 65,536 and
//! 1,048,576 rows, the four shapes of `llvm_run` at 90% passing: (1) one query run 300
//! times, (2) one query run 10 times, (3) 40 shapes (each of the four with ten filters of its
//! own) run 100 times each in turn. Three tables in turn, as in `llvm_run`. A control runs
//! workload (1) with two plain engines, the same way, for the spread between equals.
//!
//! Prints one line per workload, size and shape: the total time of each engine in
//! microseconds, tiered over plain, and the run at which the tiered engine first ran LLVM's
//! code (0 for never).

#[allow(dead_code)]
mod common;

use std::hint::black_box;
use std::time::{Duration, Instant};

use common::next;
use equatorium::{
    Aggregate, ArithOp, Asterism, CmpOp, Column, Engine, Expr, Literal, Mode, Plan, Pred, Query,
    Table, bind,
};

const TABLES: usize = 3;
const SHAPES: [&str; 4] = ["sum", "four aggregates", "by array key", "by hash key"];

/// A query of shape `kind` whose filter is the `variant`th of ten, each its own code.
fn query(kind: usize, variant: usize) -> Query {
    // `f < 900`, `f <= 899`, `f > 99`, each with 0 to 3 comparisons more that every row
    // passes: 90% pass, and each is its own code.
    let ops = [(CmpOp::Lt, 900), (CmpOp::Le, 899), (CmpOp::Gt, 99)];
    let (op, literal) = ops[variant % 3];
    let mut filter = Pred::cmp("f", op, Literal::I64(literal));
    for _ in 0..variant / 3 {
        filter = Pred::And(Box::new(filter), Box::new(Pred::cmp("v", CmpOp::Ge, Literal::I64(0))));
    }
    let q = Query::new().filter(filter);
    let sum = || Aggregate::Sum("v".into());
    match kind {
        0 => q.aggregate(sum()),
        1 => {
            let square = Expr::arith(ArithOp::Mul, Expr::column("x"), Expr::column("x"));
            q.aggregate(Aggregate::Count)
                .aggregate(sum())
                .aggregate(Aggregate::Min("v".into()))
                .aggregate(Aggregate::Avg(square))
        }
        2 => q.group_by("small").aggregate(sum()),
        _ => q.group_by("wide").aggregate(sum()),
    }
}

fn main() {
    println!("workload,rows,shape,tiered_us,plain_us,ratio,promoted_at");
    let mut state = 1;
    for rows in [1 << 16, 1 << 20] {
        let tables: Vec<Asterism> = (0..TABLES).map(|_| table(rows, &mut state)).collect();
        let workloads = [("300 runs", 300, true), ("10 runs", 10, true), ("control", 300, false)];
        for (workload, runs, tiering) in workloads {
            for (kind, name) in SHAPES.iter().enumerate() {
                let plan = bind(&tables[0], &query(kind, 0)).expect("the query binds");
                let first = if tiering { Engine::tiered() } else { Engine::new() };
                let [tiered, plain] = [first, Engine::new()].map(|e| e.unwrap());
                let mut totals = [Duration::ZERO; 2];
                let mut promoted_at = 0;
                for run in 0..runs {
                    let table = &tables[run % TABLES];
                    let [t, p] = interleaved(run, [&tiered, &plain], table, &plan);
                    totals[0] += t.0;
                    totals[1] += p.0;
                    if promoted_at == 0 && t.1 != "compiled" {
                        promoted_at = run + 1;
                    }
                }
                print(workload, rows, name, totals, promoted_at);
            }
        }
        // (3): every shape its own code, all in one engine of each kind.
        let plans: Vec<(usize, Plan)> = (0..SHAPES.len())
            .flat_map(|kind| (0..10).map(move |variant| (kind, variant)))
            .map(|(kind, variant)| {
                (kind, bind(&tables[0], &query(kind, variant)).expect("the query binds"))
            })
            .collect();
        let [tiered, plain] = [Engine::tiered(), Engine::new()].map(|e| e.unwrap());
        let mut totals = [[Duration::ZERO; 2]; SHAPES.len()];
        let mut first = [0; SHAPES.len()];
        for round in 0..100 {
            for (i, (kind, plan)) in plans.iter().enumerate() {
                let table = &tables[(round + i) % TABLES];
                let [t, p] = interleaved(round + i, [&tiered, &plain], table, plan);
                totals[*kind][0] += t.0;
                totals[*kind][1] += p.0;
                if first[*kind] == 0 && t.1 != "compiled" {
                    first[*kind] = round + 1;
                }
            }
        }
        for (kind, name) in SHAPES.iter().enumerate() {
            print("40 shapes x 100", rows, name, totals[kind], first[kind]);
        }
    }
}

/// Runs both engines, the first of them by turns, and checks that they agree.
fn interleaved(
    turn: usize,
    engines: [&Engine; 2],
    table: &Asterism,
    plan: &Plan,
) -> [(Duration, &'static str); 2] {
    let run = |engine: &Engine| {
        let start = Instant::now();
        let execution = engine.execute(black_box(table), black_box(plan), Mode::Compile);
        let time = start.elapsed();
        let execution = black_box(execution).expect("every shape is supported and its sums fit");
        (time, execution)
    };
    let (first, second) = if turn.is_multiple_of(2) { (0, 1) } else { (1, 0) };
    let a = run(engines[first]);
    let b = run(engines[second]);
    let (tiered, plain) = if first == 0 { (a, b) } else { (b, a) };
    assert!(
        plain.1.result.approx_eq(&tiered.1.result, 1e-12),
        "the engines disagree, so no timing is valid"
    );
    [(tiered.0, tiered.1.backend), (plain.0, plain.1.backend)]
}

fn print(workload: &str, rows: usize, name: &str, [tiered, plain]: [Duration; 2], at: usize) {
    let us = |d: Duration| d.as_secs_f64() * 1e6;
    let ratio = tiered.as_secs_f64() / plain.as_secs_f64();
    println!("{workload},{rows},{name},{:.0},{:.0},{ratio:.3},{at}", us(tiered), us(plain));
}

/// As in `llvm_run`: `f` and `v` in 0 to 999, `small` 1,000 values, `wide` 50,000 values
/// spread wide, `x` in 0 to 9.99; the extremes in the first two rows, so the code fits every
/// table.
fn table(rows: usize, state: &mut u64) -> Asterism {
    let mut draw = |n: u64| -> Vec<i64> { (0..rows).map(|_| (next(state) % n) as i64).collect() };
    let (f, v, small) = (draw(1000), draw(1000), draw(1000));
    let mut wide = draw(50_000);
    wide.iter_mut().for_each(|w| *w *= 1_000_003);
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
