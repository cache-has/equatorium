//! What a loop costs to compile through Cranelift and through LLVM at each optimisation
//! level: the same loop, built as Cranelift's intermediate code, given to either. Each
//! shape is compiled afresh on a table of two rows, so the time is the compile and the
//! setup around it, which is the same for both. LLVM's time is also given by step: writing its
//! text, finding the target and making a JIT, parsing, the passes, and the machine code. Prints one line per shape and compiler:
//! the median and the 10th and 90th percentile in microseconds, and the mean of each step.

#[allow(dead_code)]
mod common;

use std::hint::black_box;
use std::time::{Duration, Instant};

use common::summary;
use equatorium::{
    Aggregate, Asterism, Backend, CmpOp, Column, Compiled, CompiledLlvm, Expr, Level, Literal,
    Pred, Query, Steps, Table, bind,
};

const WARM_UP: usize = 5;
const RUNS: usize = 41;

fn main() {
    // Two rows, so that running costs nothing, and `wide` has a range no array can index.
    let table = Asterism::from(
        Table::new(vec![
            ("f", Column::I64(vec![1, 2])),
            ("v", Column::I64(vec![1, 2])),
            ("x", Column::F64(vec![1.0, 2.0])),
            ("small", Column::I64(vec![0, 1])),
            ("wide", Column::I64(vec![0, 1 << 40])),
        ])
        .expect("distinct names"),
    );
    let filter = || Pred::cmp("f", CmpOp::Lt, Literal::I64(500));
    let sum = |name: &str| Aggregate::Sum(name.into());
    let shapes = [
        ("sum", Query::new().filter(filter()).aggregate(sum("v"))),
        (
            "four aggregates",
            Query::new()
                .filter(filter())
                .aggregate(Aggregate::Count)
                .aggregate(sum("v"))
                .aggregate(Aggregate::Min("v".into()))
                .aggregate(Aggregate::Avg(Expr::arith(
                    equatorium::ArithOp::Mul,
                    Expr::column("x"),
                    Expr::column("x"),
                ))),
        ),
        ("by small key", Query::new().filter(filter()).group_by("small").aggregate(sum("v"))),
        ("by wide key", Query::new().filter(filter()).group_by("wide").aggregate(sum("v"))),
    ];
    println!(
        "shape,compiler,median_us,p10_us,p90_us,translate_us,setup_us,parse_us,optimise_us,codegen_us"
    );
    let levels = [
        CompiledLlvm(Level::O0),
        CompiledLlvm(Level::O1),
        CompiledLlvm(Level::O2),
        CompiledLlvm(Level::O3),
    ];
    for (name, query) in shapes {
        let plan = bind(&table, &query).expect("the query names existing columns");
        let mut backends: Vec<&dyn Backend> = vec![&Compiled];
        backends.extend(levels.iter().map(|b| b as &dyn Backend));
        let mut times = vec![Vec::new(); backends.len()];
        let mut steps = vec![Steps::default(); backends.len()];
        for run in 0..WARM_UP + RUNS {
            // Each compiler takes each place in the order equally often.
            for i in (0..backends.len()).map(|i| (i + run) % backends.len()) {
                let before = CompiledLlvm::steps();
                let start = Instant::now();
                let result = backends[i].execute(black_box(&table), black_box(&plan));
                let elapsed = start.elapsed();
                black_box(result).expect("every shape is supported");
                if run >= WARM_UP {
                    times[i].push(elapsed);
                    let after = CompiledLlvm::steps();
                    let s = &mut steps[i];
                    s.translate += after.translate - before.translate;
                    s.setup += after.setup - before.setup;
                    s.parse += after.parse - before.parse;
                    s.optimise += after.optimise - before.optimise;
                    s.codegen += after.codegen - before.codegen;
                }
            }
        }
        for ((backend, times), steps) in backends.iter().zip(&mut times).zip(&steps) {
            let [median, p10, p90] = summary(times);
            let mean = |d: Duration| d.as_secs_f64() * 1e6 / RUNS as f64;
            println!(
                "{name},{},{median:.0},{p10:.0},{p90:.0},{:.0},{:.0},{:.0},{:.0},{:.0}",
                backend.name(),
                mean(steps.translate),
                mean(steps.setup),
                mean(steps.parse),
                mean(steps.optimise),
                mean(steps.codegen),
            );
        }
    }
}
