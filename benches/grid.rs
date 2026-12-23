//! Where compiling pays: `Compiled` against `Vectorised` on a filtered `i64` sum over a
//! grid of table sizes, group-by columns, possible groups, shares of rows passing and
//! row orders. Compile time is included, `bind` is not; single thread. Every run gets a
//! new random table, on which the two must agree.
//!
//! Prints one line of comma-separated values per cell. Takes a few minutes.

mod common;

use std::hint::black_box;
use std::time::{Duration, Instant};

use common::{next, summary};
use equatorium::{
    Aggregate, Asterism, Backend, CmpOp, Column, Compiled, DictColumn, Literal, Pred, Query, Table,
    Vectorised, bind,
};

const WARM_UP: usize = 2;
const MIN_RUNS: usize = 9;
const MAX_RUNS: usize = 101;
/// Runs go on until they add up to this, within the limits above.
const TIME_PER_CELL: Duration = Duration::from_millis(250);

struct Shape {
    strings: bool,
    columns: u32,
    /// Distinct values in each column. All combinations are equally likely.
    values: usize,
}

struct Cell<'a> {
    shape: &'a Shape,
    rows: usize,
    pass_percent: i64,
    order: Order,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Order {
    Random,
    /// A row is in the group of the one before, but for one in ten on average.
    Runs,
    Sorted,
}

fn main() {
    let mut shapes = vec![Shape { strings: false, columns: 0, values: 1 }];
    for strings in [true, false] {
        for columns in [1, 2, 4] {
            // The most groups are not 65,536, where a doubling table is either half full or
            // about to double, so that its fill and not the number of groups would be timed.
            for groups in [16_f64, 4096.0, 50625.0] {
                let values = groups.powf(1.0 / f64::from(columns)).round() as usize;
                shapes.push(Shape { strings, columns, values });
            }
        }
    }
    let mut state = 1;
    println!(
        "type,columns,groups,order,pass,rows,found,runs,\
         vectorised_us,vectorised_p10,vectorised_p90,compiled_us,compiled_p10,compiled_p90,\
         empty_table_us"
    );
    for shape in &shapes {
        for (pass_percent, order) in [
            (1, Order::Random),
            (10, Order::Random),
            (50, Order::Random),
            (99, Order::Random),
            (50, Order::Runs),
            (50, Order::Sorted),
        ] {
            if order != Order::Random && shape.columns == 0 {
                continue;
            }
            for rows in (12..=22).step_by(2).map(|power| 1 << power) {
                measure(&Cell { shape, rows, pass_percent, order }, &mut state);
            }
        }
    }
}

fn measure(cell: &Cell, state: &mut u64) {
    let backends: [&dyn Backend; 2] = [&Vectorised, &Compiled];
    let mut times = [const { Vec::new() }; 2];
    // `Compiled` on no rows: generating and freeing the code, and an empty hash table.
    let mut empty_times = vec![];
    let (empty, _) = generate(&Cell { rows: 0, ..*cell }, state);
    let mut found = 0;
    let mut spent = Duration::ZERO;
    let mut run = 0;
    while run < WARM_UP + MIN_RUNS || (spent < TIME_PER_CELL && run < WARM_UP + MAX_RUNS) {
        let (table, query) = generate(cell, state);
        let plan = bind(&table, &query).expect("the query names existing columns");
        let mut results = [const { None }; 2];
        for backend in [run % 2, 1 - run % 2] {
            let start = Instant::now();
            let result = backends[backend].execute(black_box(&table), black_box(&plan));
            let elapsed = start.elapsed();
            results[backend] = Some(black_box(result).expect("the shape is supported"));
            if run >= WARM_UP {
                times[backend].push(elapsed);
                spent += elapsed;
            }
        }
        let start = Instant::now();
        let result = Compiled.execute(black_box(&empty), black_box(&plan));
        empty_times.push(start.elapsed());
        black_box(result).expect("the shape is supported");
        assert_eq!(results[0], results[1], "the backends disagree, so no timing is valid");
        found = results[0].as_ref().map_or(0, |result| result.rows().len());
        run += 1;
    }
    let Cell { shape, rows, pass_percent, order } = cell;
    let [[v, v10, v90], [c, c10, c90]] = times.map(|mut times| summary(&mut times));
    println!(
        "{},{},{},{},{pass_percent},{rows},{found},{},\
         {v:.1},{v10:.1},{v90:.1},{c:.1},{c10:.1},{c90:.1},{:.1}",
        if shape.strings { "string" } else { "integer" },
        shape.columns,
        shape.values.pow(shape.columns),
        format!("{order:?}").to_lowercase(),
        run - WARM_UP,
        summary(&mut empty_times)[0],
    );
}

fn generate(cell: &Cell, state: &mut u64) -> (Asterism, Query) {
    let Cell { shape, rows, pass_percent, order } = *cell;
    let mut percent = || Column::I64((0..rows).map(|_| (next(state) % 100) as i64).collect());
    let mut columns = vec![("filter".to_owned(), percent()), ("units".to_owned(), percent())];
    let mut query = Query::new()
        .filter(Pred::cmp("filter", CmpOp::Lt, Literal::I64(pass_percent)))
        .aggregate(Aggregate::Sum("units".into()));
    let groups = shape.values.pow(shape.columns);
    let mut group = next(state) as usize % groups;
    let group_of: Vec<usize> = (0..rows)
        .map(|row| {
            if order == Order::Sorted {
                return row * groups / rows;
            }
            if order == Order::Random || next(state).is_multiple_of(10) {
                group = next(state) as usize % groups;
            }
            group
        })
        .collect();
    // Each column holds one digit of the group's number, the first the highest.
    let mut digit = groups;
    for i in 0..shape.columns {
        digit /= shape.values;
        let value_of = |group: &usize| group / digit % shape.values;
        let column = if shape.strings {
            let names: Vec<String> = (0..shape.values).map(|v| format!("value {v:05}")).collect();
            Column::Dict(
                DictColumn::from_strs(group_of.iter().map(|g| &names[value_of(g)])).unwrap(),
            )
        } else {
            let mut values: Vec<i64> = (0..shape.values).map(|_| next(state) as i64).collect();
            if order == Order::Sorted {
                values.sort_unstable();
            }
            Column::I64(group_of.iter().map(|g| values[value_of(g)]).collect())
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
