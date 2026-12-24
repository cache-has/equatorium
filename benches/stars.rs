//! What reading an attribute through a dimension costs, against the same values stored in
//! the fact table. One thing varies: the dimension's number of members, from 1,000 to 30
//! million; the fact table's rows refer to members at random, every one with a member.
//!
//! 1,048,576 fact rows. The dimension's attributes, the same share of each value at every
//! size: `f`, values 0 to 99, as many of each, and `g`, values 0 to 999. The queries: `f < 50`
//! (half pass) and `f < 90` (90% pass), each with a sum of the fact column `v`, without a
//! group-by and grouped by `g` (1,000 values, an array). The star reads `d.f` and `d.g`; the
//! flat table has each fact row's values of them as its own columns. Modes Interpret,
//! Compile and Auto, one engine each, warm: compiled before timing, the tables in memory.
//! Prints the median, 10th and 90th percentile of the timed runs in microseconds, and how
//! many of them compiled.

mod common;

use std::hint::black_box;
use std::time::Instant;

use common::{next, summary};
use equatorium::{
    Aggregate, Asterism, CmpOp, Column, Engine, Literal, Mode, Pred, Query, Table, bind,
};

const ROWS: usize = 1 << 20;
const MEMBERS: [usize; 8] =
    [1_000, 10_000, 100_000, 1_000_000, 2_000_000, 3_000_000, 10_000_000, 30_000_000];
const WARM_UP: usize = 3;
const TIMED: usize = 15;

fn main() {
    println!("members,query,below,tables,mode,median_us,p10_us,p90_us,compiled");
    for members in MEMBERS {
        let mut state = 1;
        let mut values = |rows: usize, below: u64| -> Vec<i64> {
            (0..rows).map(|_| (next(&mut state) % below) as i64).collect()
        };
        let ids = 0..members as i64;
        let (f, g): (Vec<i64>, Vec<i64>) = ids.map(|id| (id * 37 % 100, id % 1000)).unzip();
        let member = values(ROWS, members as u64);
        let v = values(ROWS, 1000);
        let at = |attribute: &[i64]| member.iter().map(|&m| attribute[m as usize]).collect();
        let flat = Asterism::from(
            Table::new(vec![
                ("v", Column::I64(v.clone())),
                ("f", Column::I64(at(&f))),
                ("g", Column::I64(at(&g))),
            ])
            .expect("columns have one length and distinct names"),
        );
        let dimension = Table::new(vec![
            ("id", Column::I64((0..members as i64).collect())),
            ("f", Column::I64(f)),
            ("g", Column::I64(g)),
        ])
        .expect("columns have one length and distinct names");
        let fact = Table::new(vec![("v", Column::I64(v)), ("member", Column::I64(member))])
            .expect("columns have one length and distinct names");
        let star = Asterism::new(fact, vec![("d", dimension, "id", "member")])
            .expect("keys are unique and every member exists");
        for (tables, asterism, prefix) in [("flat", &flat, ""), ("star", &star, "d.")] {
            for (grouped, below) in [(false, 50), (false, 90), (true, 50), (true, 90)] {
                let column = |name: &str| format!("{prefix}{name}");
                let mut query = Query::new()
                    .filter(Pred::cmp(&column("f"), CmpOp::Lt, Literal::I64(below)))
                    .aggregate(Aggregate::Sum("v".into()));
                if grouped {
                    query = query.group_by(&column("g"));
                }
                let plan = bind(asterism, &query).expect("the columns exist and are integers");
                for mode in [Mode::Interpret, Mode::Compile, Mode::Auto] {
                    let engine = Engine::new().expect("EQUATORIUM_MODE is not set");
                    let run = || {
                        let execution = engine.execute(black_box(asterism), &plan, mode);
                        let execution = execution.expect("every mode runs it, and sums fit");
                        black_box(execution).backend == "compiled"
                    };
                    (0..WARM_UP).for_each(|_| {
                        run();
                    });
                    let mut compiled = 0;
                    let mut times: Vec<_> = (0..TIMED)
                        .map(|_| {
                            let start = Instant::now();
                            compiled += usize::from(run());
                            start.elapsed()
                        })
                        .collect();
                    let [median, p10, p90] = summary(&mut times);
                    let query = if grouped { "grouped" } else { "filtered" };
                    println!(
                        "{members},{query},{below},{tables},{mode:?},{median:.0},{p10:.0},{p90:.0},\
                         {compiled}"
                    );
                }
            }
        }
    }
}
