//! Seeded random tables and queries. Every query binds, except that `expressions` and
//! `nulls` may make one whose arithmetic could overflow, and no integer sum can overflow,
//! so any error from a backend is a disagreement.

use equatorium::{
    Aggregate, ArithOp, Asterism, CmpOp, Column, DictColumn, Expr, Literal, Pred, Query, Table,
};

/// Columns beyond this magnitude are never summed or averaged. Over the largest
/// table, 65,537 rows, the total stays below 2^53, so it fits `i64` and is exact
/// in `f64`.
const MAX_SUMMABLE: u64 = 1 << 36;

pub struct Case {
    pub table: Asterism,
    pub query: Query,
}

impl Case {
    pub fn from_seed(seed: u64) -> Self {
        let mut rng = Rng(seed);
        let columns = columns(&mut rng);
        let query = query(&mut rng, &columns);
        let table = Asterism::from(
            Table::new(columns).expect("columns have one length and distinct names"),
        );
        Self { table, query }
    }

    /// One `i64` comparison and one `i64` sum, with no group-by: a shape that
    /// `from_seed` seldom produces.
    pub fn filtered_sum(seed: u64) -> Self {
        Self::sum(seed, |_, _| vec![])
    }

    /// The same, grouped by one string column.
    pub fn grouped_sum(seed: u64) -> Self {
        Self::sum(seed, |rng, rows| vec![str_column(rng, rows)])
    }

    /// The same, grouped by one `i64` column.
    pub fn sum_by_integer(seed: u64) -> Self {
        Self::sum(seed, |rng, rows| vec![i64_column(rng, rows)])
    }

    /// The same, grouped by two to four string columns, sometimes one of them twice.
    pub fn sum_by_strings(seed: u64) -> Self {
        Self::sum(seed, string_keys)
    }

    /// The same, grouped by one to three `i64` columns and up to two string columns, in
    /// any order, and sometimes by one of them twice.
    pub fn sum_by_mixed(seed: u64) -> Self {
        Self::sum(seed, mixed_keys)
    }

    /// One `i64` comparison and one to five counts, sums, minima and maxima of `i64`
    /// columns, with any of the group-bys above or none.
    pub fn several_aggregates(seed: u64) -> Self {
        let mut rng = Rng(seed);
        let rows = row_count(&mut rng);
        let mut columns: Vec<_> = (0..2 + rng.below(3))
            .map(|i| (format!("value{i}"), i64_column(&mut rng, rows)))
            .collect();
        let mut query = Query::new().filter(comparison(&mut rng, &columns[..1]));
        for _ in 0..1 + rng.below(5) {
            let (name, column) = &columns[rng.below(columns.len())];
            let aggregate = count_sum_min_or_max(&mut rng, name, column);
            query = query.aggregate(aggregate);
        }
        let keys = match rng.below(4) {
            0 => vec![],
            1 => vec![str_column(&mut rng, rows)],
            2 => string_keys(&mut rng, rows),
            _ => mixed_keys(&mut rng, rows),
        };
        for (i, key) in keys.into_iter().enumerate() {
            let name = format!("key{i}");
            query = query.group_by(&name);
            columns.push((name, key));
        }
        let table = Asterism::from(
            Table::new(columns).expect("columns have one length and distinct names"),
        );
        Self { table, query }
    }

    /// Any filter over columns of all types or none, with any group-by, and one to five
    /// aggregates. More of each than in `from_seed`.
    pub fn any_filter(seed: u64) -> Self {
        Self::with_filter(seed, comparison, false, false, false)
    }

    /// The same with arithmetic in most comparisons, and up to two columns near where
    /// arithmetic overflows. Some of these `bind` rejects, as their integer arithmetic
    /// could overflow on the table.
    pub fn expressions(seed: u64) -> Self {
        Self::with_filter(seed, arithmetic, true, false, false)
    }

    /// As `expressions`, with nulls in most columns: none, all, at random at a rate from
    /// 1 in 64 to 63 in 64, or in runs.
    pub fn nulls(seed: u64) -> Self {
        Self::with_filter(seed, arithmetic, true, true, false)
    }

    /// As `nulls`, with about one aggregate in three over an expression.
    pub fn measures(seed: u64) -> Self {
        Self::with_filter(seed, arithmetic, true, true, true)
    }

    /// The validity is drawn last, so that a seed gives the same table without nulls.
    fn with_filter(seed: u64, leaf: Leaf, edges: bool, nulls: bool, measures: bool) -> Self {
        let mut rng = Rng(seed);
        let mut columns = columns(&mut rng);
        if edges {
            let rows = columns[0].1.len();
            for i in 0..rng.below(3) {
                columns.push((format!("e{i}"), edge_column(&mut rng, rows)));
            }
        }
        let query = any_query(&mut rng, &columns, leaf, measures);
        let columns = columns.into_iter().map(|(name, column)| {
            let valid = nulls.then(|| validity(&mut rng, column.len())).flatten();
            (name, column, valid)
        });
        let table = Asterism::from(
            Table::with_nulls(columns.collect())
                .expect("columns have one length and distinct names"),
        );
        Self { table, query }
    }

    /// A fact table of `nulls`'s columns, and one to three dimensions of 0 to 10,000
    /// members, keyed by integers or strings, with nulls in their attributes. A foreign key
    /// misses its dimension in none, all or some of the rows, and has nulls as any column.
    /// The query is `nulls`'s, over the fact table's columns and every dimension's.
    pub fn star(seed: u64) -> Self {
        Self::star_with(seed, false)
    }

    /// As `star`, with about one aggregate in three over an expression.
    pub fn star_measures(seed: u64) -> Self {
        Self::star_with(seed, true)
    }

    fn star_with(seed: u64, measures: bool) -> Self {
        let mut rng = Rng(seed);
        let mut fact = columns(&mut rng);
        let rows = fact[0].1.len();
        // Every column a query may name, with the values of its own table.
        let mut named = fact.clone();
        let mut dimensions = vec![];
        for d in 0..1 + rng.below(3) {
            let members = match rng.below(6) {
                0 => rng.below(2),
                1 => 2 + rng.below(30),
                _ => 1 + rng.below(10_000),
            };
            // Member k has key k, as an integer or a string; a foreign key past the last
            // member misses. Strings sort otherwise than their numbers, so the dictionaries
            // of the two tables disagree.
            let strings = rng.below(2) == 0;
            let (base, stride) = (rng.below(2000) as i64 - 1000, *rng.pick(&[1, 7, 1 << 20]));
            let keys = |ks: Vec<usize>| match strings {
                true => {
                    Column::Dict(DictColumn::from_strs(ks.iter().map(|k| format!("m{k}"))).unwrap())
                }
                false => Column::I64(ks.iter().map(|&k| base + k as i64 * stride).collect()),
            };
            let mut order: Vec<usize> = (0..members).collect();
            for i in (1..members).rev() {
                order.swap(i, rng.below(i + 1));
            }
            let misses = match rng.below(4) {
                0 => 0,
                1 => 64,
                _ => 1 + rng.below(63),
            };
            let foreign: Vec<usize> = (0..rows)
                .map(|_| match members == 0 || rng.below(64) < misses {
                    true => members + rng.below(members + 1),
                    false => rng.below(members),
                })
                .collect();
            let mut table = vec![("key".to_owned(), keys(order))];
            for i in 0..1 + rng.below(3) {
                table.push(match rng.below(3) {
                    0 => (format!("i{i}"), i64_column(&mut rng, members)),
                    1 => (format!("f{i}"), f64_column(&mut rng, members)),
                    _ => (format!("s{i}"), str_column(&mut rng, members)),
                });
            }
            let name = format!("d{d}");
            named.extend(table.iter().map(|(c, column)| (format!("{name}.{c}"), column.clone())));
            let table = table.into_iter().enumerate().map(|(i, (c, column))| {
                let valid = if i == 0 { None } else { validity(&mut rng, members) };
                (c, column, valid)
            });
            let table = Table::with_nulls(table.collect()).expect("columns of one length");
            let foreign_key = format!("fk{d}");
            let foreign = keys(foreign);
            named.push((foreign_key.clone(), foreign.clone()));
            fact.push((foreign_key.clone(), foreign));
            dimensions.push((name, table, foreign_key));
        }
        let query = any_query(&mut rng, &named, arithmetic, measures);
        let fact = fact.into_iter().map(|(name, column)| {
            let valid = validity(&mut rng, column.len());
            (name, column, valid)
        });
        let fact =
            Table::with_nulls(fact.collect()).expect("columns have one length and distinct names");
        let dimensions = dimensions
            .iter()
            .map(|(name, table, fk)| (name.clone(), table.clone(), "key", fk.as_str()));
        let table =
            Asterism::new(fact, dimensions.collect()).expect("keys are unique and of one type");
        Self { table, query }
    }

    /// `levels`, its hierarchy declared as `d0.h`, nothing broken.
    pub fn hierarchy(seed: u64) -> Self {
        let Levels { table, levels, query, .. } = levels(seed, false);
        let levels: Vec<&str> = levels.iter().map(String::as_str).collect();
        let table =
            table.with_hierarchy("h", &levels).expect("each level is a function of the one below");
        Self { table, query }
    }

    /// `hierarchy`, its query at the end of `walk`.
    pub fn navigated(seed: u64) -> Self {
        let Case { table, query } = Case::hierarchy(seed);
        let query = walk(seed, &table, query).pop().expect("the walk starts at the query");
        Self { table, query }
    }

    fn sum(seed: u64, keys: fn(&mut Rng, usize) -> Vec<Column>) -> Self {
        let mut rng = Rng(seed);
        let rows = row_count(&mut rng);
        let mut columns = vec![("filter".to_owned(), i64_column(&mut rng, rows))];
        let summand = loop {
            let column = i64_column(&mut rng, rows);
            if is_summable(&column) {
                break column;
            }
        };
        columns.push(("sum".to_owned(), summand));

        let filter = comparison(&mut rng, &columns[..1]);
        // Sometimes one column is both filtered and summed.
        let summed = usize::from(!is_summable(&columns[0].1) || rng.below(4) > 0);
        let mut query =
            Query::new().filter(filter).aggregate(Aggregate::Sum(columns[summed].0.clone().into()));
        let keys = keys(&mut rng, rows);
        let repeats_one = keys.len() > 1 && rng.below(8) == 0;
        for (i, key) in keys.into_iter().enumerate() {
            let name = format!("key{i}");
            query = query.group_by(&name);
            columns.push((name, key));
        }
        if repeats_one {
            query = query.group_by("key0");
        }
        let first = rng.below(columns.len());
        columns.rotate_left(first);
        let table = Asterism::from(
            Table::new(columns).expect("columns have one length and distinct names"),
        );
        Self { table, query }
    }
}

/// A star of one dimension, `d0`, whose attributes are levels, not yet declared a
/// hierarchy.
pub struct Levels {
    pub table: Asterism,
    /// Coarsest first: `d0.l0` and so on, the finest `d0.key` in one case in four.
    pub levels: Vec<String>,
    /// Whether one member was changed to lie under another value than a member sharing its
    /// value at the level below.
    pub broken: bool,
    /// `nulls`'s query over the fact table and `d0`, grouped by a chain of levels from the
    /// coarsest, by one level, or as drawn.
    pub query: Query,
}

/// One to four levels over 0 to 10,000 members. The finest is drawn as any column, with
/// nulls; each coarser one is a random function of the one below, onto one value, a few or
/// up to as many, null for some values. A member null at the level below takes any value or
/// none. Integer or string levels; the fact table is `star`'s, with a summable `measure`.
/// With `break_one`, drawn last, one member is moved where it can be.
pub fn levels(seed: u64, break_one: bool) -> Levels {
    let mut rng = Rng(seed);
    let mut fact = columns(&mut rng);
    let rows = fact[0].1.len();
    let measure = loop {
        let column = i64_column(&mut rng, rows);
        if is_summable(&column) {
            break column;
        }
    };
    fact.push(("measure".to_owned(), measure));
    let members = match rng.below(6) {
        0 => rng.below(2),
        1 => 2 + rng.below(30),
        _ => 1 + rng.below(10_000),
    };
    let key_is_finest = rng.below(4) == 0;
    // Of each level, finest first, each member's value by number; `None` is a null.
    let mut values: Vec<Vec<Option<usize>>> = vec![if key_is_finest {
        (0..members).map(Some).collect()
    } else {
        let valid = validity(&mut rng, members);
        let draws = draws(&mut rng, members).into_iter().enumerate();
        draws.map(|(m, k)| valid.as_ref().is_none_or(|v| v[m]).then_some(k)).collect()
    }];
    for _ in 1..1 + rng.below(4) {
        let finer = values.last().expect("the finest is there");
        let below = finer.iter().flatten().max().map_or(1, |&k| k + 1);
        let above = match rng.below(3) {
            0 => 1,
            1 => 1 + rng.below(8),
            _ => 1 + rng.below(below),
        };
        let nulls = rng.below(3) == 0;
        let map: Vec<Option<usize>> =
            (0..below).map(|_| (!nulls || rng.below(8) > 0).then(|| rng.below(above))).collect();
        let coarser = finer
            .iter()
            .map(|value| match value {
                Some(k) => map[*k],
                None => (rng.below(4) > 0).then(|| rng.below(above)),
            })
            .collect();
        values.push(coarser);
    }
    values.reverse();
    let n = values.len();
    let names: Vec<String> = (0..n)
        .map(|i| match i == n - 1 && key_is_finest {
            true => "key".to_owned(),
            false => format!("l{i}"),
        })
        .collect();
    // The key is an integer, as its foreign key is.
    let strings: Vec<bool> = (0..n).map(|i| rng.below(2) == 0 && names[i] != "key").collect();
    let (base, stride) = (rng.below(2000) as i64 - 1000, *rng.pick(&[1, 7, 1 << 20]));
    let render = |values: &[Option<usize>], string: bool| {
        let value = |v: &Option<usize>| v.unwrap_or(0);
        let column = match string {
            true => Column::Dict(
                DictColumn::from_strs(values.iter().map(|v| format!("v{}", value(v)))).unwrap(),
            ),
            false => Column::I64(values.iter().map(|v| base + value(v) as i64 * stride).collect()),
        };
        let valid = values.iter().any(Option::is_none).then(|| values.iter().map(Option::is_some));
        (column, valid.map(Iterator::collect))
    };
    let dimension = |values: &[Vec<Option<usize>>]| {
        let mut columns: Vec<(String, Column, Option<Vec<bool>>)> = vec![];
        if !key_is_finest {
            let keys = Column::I64((0..members as i64).map(|k| base + k * stride).collect());
            columns.push(("key".to_owned(), keys, None));
        }
        for i in 0..n {
            let (column, valid) = render(&values[i], strings[i]);
            columns.push((names[i].clone(), column, valid));
        }
        columns
    };
    let misses = match rng.below(4) {
        0 => 0,
        1 => 64,
        _ => 1 + rng.below(63),
    };
    let foreign: Vec<i64> = (0..rows)
        .map(|_| match members == 0 || rng.below(64) < misses {
            true => members + rng.below(members + 1),
            false => rng.below(members),
        })
        .map(|k| base + k as i64 * stride)
        .collect();
    fact.push(("fk0".to_owned(), Column::I64(foreign)));
    let mut named = fact.clone();
    named.extend(dimension(&values).into_iter().map(|(c, column, _)| (format!("d0.{c}"), column)));
    let levels: Vec<String> = names.iter().map(|c| format!("d0.{c}")).collect();
    let mut query = any_query(&mut rng, &named, arithmetic, false);
    let level = rng.below(n);
    match rng.below(3) {
        0 => query.group_by = levels[..=level].to_vec(),
        1 => query.group_by = vec![levels[level].clone()],
        _ => {}
    }
    let fact = fact.into_iter().map(|(name, column)| {
        let valid = validity(&mut rng, column.len());
        (name, column, valid)
    });
    let fact =
        Table::with_nulls(fact.collect()).expect("columns have one length and distinct names");

    let mut broken = false;
    if break_one && n > 1 {
        let i = rng.below(n - 1);
        // Any member that shares its value at level i + 1 with an earlier one.
        let mut seen = std::collections::HashSet::new();
        let shared: Vec<usize> =
            (0..members).filter(|&m| values[i + 1][m].is_some_and(|k| !seen.insert(k))).collect();
        if !shared.is_empty() {
            let m = *rng.pick(&shared);
            values[i][m] = Some(values[i].iter().flatten().max().map_or(0, |&k| k + 1));
            broken = true;
        }
    }
    let dimension = Table::with_nulls(dimension(&values)).expect("columns of one length");
    let table = Asterism::new(fact, vec![("d0", dimension, "key", "fk0")])
        .expect("keys are unique and integers");
    Levels { table, levels, broken, query }
}

/// `query`, then each query of a walk of up to 12 steps up or down hierarchy `d0.h`,
/// staying where a step has no level to go to.
pub fn walk(seed: u64, table: &Asterism, query: Query) -> Vec<Query> {
    // Not the stream that made the case, which the walk would repeat.
    let mut rng = Rng(!seed);
    let mut path = vec![query];
    for _ in 0..rng.below(13) {
        let from = path.last().expect("not empty");
        let step = match rng.below(2) {
            0 => table.drill_down(from, "d0.h"),
            _ => table.roll_up(from, "d0.h"),
        };
        path.push(match step {
            Ok(query) => query,
            Err(equatorium::Error::NoLevel(_)) => from.clone(),
            Err(e) => panic!("seed {seed}: {e}"),
        });
    }
    path
}

/// `query` grouped by some of its keys, in any order: each kept or not, and a level of
/// hierarchy `d0.h` with one above it kept, dropped or replaced by a level above.
pub fn coarser(seed: u64, table: &Asterism, query: &Query) -> Query {
    // Not the stream that made the case.
    let mut rng = Rng(seed.rotate_left(32));
    let levels = table.hierarchy("d0.h").unwrap_or_default();
    let mut keys = vec![];
    for key in &query.group_by {
        match (levels.iter().position(|l| l == key), rng.below(3)) {
            (Some(l), 2) if l > 0 => keys.push(levels[rng.below(l)].clone()),
            (_, 0) => {}
            _ => keys.push(key.clone()),
        }
    }
    for i in (1..keys.len()).rev() {
        keys.swap(i, rng.below(i + 1));
    }
    Query { group_by: keys, ..query.clone() }
}

/// Any filter of up to three levels or none, up to three keys and one to five aggregates,
/// with `measures` about one in three over an expression.
fn any_query(rng: &mut Rng, columns: &[(String, Column)], leaf: Leaf, measures: bool) -> Query {
    let mut query = Query::new();
    if rng.below(8) > 0 {
        let depth = rng.below(4);
        query = query.filter(pred(rng, columns, depth, leaf));
    }
    let keys: Vec<_> = columns.iter().filter(|(_, c)| !matches!(c, Column::F64(_))).collect();
    for _ in 0..rng.below(4) {
        query = query.group_by(&rng.pick(&keys).0);
    }
    let numeric: Vec<_> = columns.iter().filter(|(_, c)| !matches!(c, Column::Dict(_))).collect();
    for _ in 0..1 + rng.below(5) {
        if measures && rng.below(3) == 0 {
            let measure = measure(rng, &numeric);
            // Sometimes again with other literals: code for one shape, states for both.
            let again = (rng.below(4) == 0).then(|| other_literals(&measure, &numeric));
            query.aggregates.extend([measure].into_iter().chain(again));
            continue;
        }
        let (name, column) = *rng.pick(&numeric);
        let aggregate = if rng.below(4) == 0 && is_summable(column) {
            Aggregate::Avg(name.clone().into())
        } else {
            count_sum_min_or_max(rng, name, column)
        };
        query = query.aggregate(aggregate);
    }
    query
}

/// An aggregate of an expression of one or two levels. A sum or an average only if its
/// values stay within `MAX_SUMMABLE` steps of 2^-10, so that summed in any order the total
/// is exact; else a minimum or maximum, which takes any value, NaN and infinities too.
fn measure(rng: &mut Rng, numeric: &[&(String, Column)]) -> Aggregate {
    let depth = 1 + rng.below(2);
    let expr = expr(rng, numeric, depth);
    let summable = bound(&expr, numeric).is_some_and(|(steps, _)| steps <= MAX_SUMMABLE.into());
    match rng.below(4) {
        0 if summable => Aggregate::Sum(expr),
        1 if summable => Aggregate::Avg(expr),
        0 | 2 => Aggregate::Min(expr),
        _ => Aggregate::Max(expr),
    }
}

/// The same aggregate with each literal changed by one, or a minimum if the change would
/// make a sum or an average inexact.
fn other_literals(aggregate: &Aggregate, numeric: &[&(String, Column)]) -> Aggregate {
    fn changed(expr: &Expr) -> Expr {
        match expr {
            Expr::Literal(Literal::I64(v)) => Expr::Literal(Literal::I64(v ^ 1)),
            Expr::Literal(Literal::F64(v)) => Expr::Literal(Literal::F64(v + 1.0)),
            Expr::Arith(op, a, b) => Expr::arith(*op, changed(a), changed(b)),
            _ => expr.clone(),
        }
    }
    let summable = |e: &Expr| bound(e, numeric).is_some_and(|(n, _)| n <= MAX_SUMMABLE.into());
    match aggregate {
        Aggregate::Sum(e) if summable(&changed(e)) => Aggregate::Sum(changed(e)),
        Aggregate::Avg(e) if summable(&changed(e)) => Aggregate::Avg(changed(e)),
        Aggregate::Max(e) => Aggregate::Max(changed(e)),
        Aggregate::Sum(e) | Aggregate::Avg(e) | Aggregate::Min(e) => Aggregate::Min(changed(e)),
        Aggregate::Count => Aggregate::Count,
    }
}

/// The largest magnitude an expression can take over the stored values, as a number of
/// steps of 2^-scale with `scale` 0 or 10, from each column's largest magnitude: not by
/// `bind`'s corners, and over every row stored, nulls' too, whatever the join. `None`
/// with a division, a float that is not a whole number of steps of 2^-10, or a finer step.
fn bound(expr: &Expr, numeric: &[&(String, Column)]) -> Option<(i128, u32)> {
    fn float(values: impl Iterator<Item = f64>) -> Option<(i128, u32)> {
        let mut largest = 0;
        for v in values {
            let steps = v * 1024.0;
            if !steps.is_finite() || steps.fract() != 0.0 || steps.abs() > 2f64.powi(100) {
                return None;
            }
            largest = largest.max((steps as i128).abs());
        }
        Some((largest, 10))
    }
    Some(match expr {
        Expr::Column(name) => match &numeric.iter().find(|(n, _)| n == name)?.1 {
            Column::I64(v) => (v.iter().map(|x| i128::from(*x).abs()).max().unwrap_or(0), 0),
            Column::F64(v) => float(v.iter().copied())?,
            Column::Dict(_) => unreachable!("only numeric columns are passed"),
        },
        Expr::Literal(Literal::I64(v)) => (i128::from(*v).abs(), 0),
        Expr::Literal(Literal::F64(v)) => float([*v].into_iter())?,
        Expr::Literal(Literal::Str(_)) => unreachable!("arithmetic takes numbers"),
        Expr::Arith(op, a, b) => {
            let ((a, sa), (b, sb)) = (bound(a, numeric)?, bound(b, numeric)?);
            match op {
                ArithOp::Add | ArithOp::Sub => {
                    let scale = sa.max(sb);
                    let a = a.checked_mul(1 << (scale - sa))?;
                    let b = b.checked_mul(1 << (scale - sb))?;
                    (a.checked_add(b)?, scale)
                }
                ArithOp::Mul if sa + sb <= 10 => (a.checked_mul(b)?, sa + sb),
                ArithOp::Mul | ArithOp::Div => return None,
            }
        }
    })
}

fn count_sum_min_or_max(rng: &mut Rng, name: &str, column: &Column) -> Aggregate {
    match rng.below(4) {
        0 => Aggregate::Count,
        1 if is_summable(column) => Aggregate::Sum(name.into()),
        2 => Aggregate::Min(name.into()),
        _ => Aggregate::Max(name.into()),
    }
}

fn string_keys(rng: &mut Rng, rows: usize) -> Vec<Column> {
    let columns = (0..2 + rng.below(3)).map(|_| str_column(rng, rows)).collect();
    sometimes_sorted(rng, columns)
}

fn mixed_keys(rng: &mut Rng, rows: usize) -> Vec<Column> {
    let mut columns: Vec<_> = (0..1 + rng.below(3)).map(|_| i64_column(rng, rows)).collect();
    for _ in 0..rng.below(3) {
        columns.insert(rng.below(columns.len() + 1), str_column(rng, rows));
    }
    sometimes_sorted(rng, columns)
}

/// Unless all key columns are in order, the group changes often.
fn sometimes_sorted(rng: &mut Rng, mut columns: Vec<Column>) -> Vec<Column> {
    if rng.below(4) == 0 {
        columns.iter_mut().for_each(sort);
    }
    columns
}

/// SplitMix64 (Steele, Lea, Flood: "Fast Splittable Pseudorandom Number
/// Generators", OOPSLA 2014). Adjacent seeds give unrelated streams.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.below(items.len())]
    }
}

fn row_count(rng: &mut Rng) -> usize {
    // Batch-at-a-time code breaks one row either side of a power of two.
    match rng.below(40) {
        // Few, because they take most of the running time.
        0 => (8192 << rng.below(4)) - 1 + rng.below(3),
        n => match n % 8 {
            0 => 0,
            1 => 1,
            2 | 3 => 2 + rng.below(30),
            4 | 5 => (32 << rng.below(8)) - 1 + rng.below(3),
            _ => rng.below(4096),
        },
    }
}

/// One column of each type, then up to three more, in random order.
fn columns(rng: &mut Rng) -> Vec<(String, Column)> {
    let rows = row_count(rng);
    let mut kinds = vec![0, 1, 2];
    for _ in 0..rng.below(4) {
        kinds.insert(rng.below(kinds.len() + 1), rng.below(3));
    }
    kinds.rotate_left(rng.below(3));
    kinds
        .into_iter()
        .enumerate()
        .map(|(i, kind)| match kind {
            0 => (format!("i{i}"), i64_column(rng, rows)),
            1 => (format!("f{i}"), f64_column(rng, rows)),
            _ => (format!("s{i}"), str_column(rng, rows)),
        })
        .collect()
}

/// Which of a column's possible values each row holds. There are from one to
/// nearly all-distinct of them, drawn evenly or with most rows on the first few,
/// in random order or sorted.
fn draws(rng: &mut Rng, rows: usize) -> Vec<usize> {
    let card = match rng.below(5) {
        0 => 1,
        1 => 2,
        2 => 3 + rng.below(14),
        3 => 1 + rng.below(rows + 1),
        _ => 8 * rows + 1,
    };
    let skewed = rng.below(4) == 0;
    let common = card.min(1 + rng.below(3));
    let mut draws: Vec<usize> = (0..rows)
        .map(|_| {
            let from = if skewed && rng.below(16) > 0 { common } else { card };
            rng.below(from)
        })
        .collect();
    if rng.below(4) == 0 {
        draws.sort_unstable();
    }
    draws
}

/// `None` for a column without nulls; `true` where a row has a value.
fn validity(rng: &mut Rng, rows: usize) -> Option<Vec<bool>> {
    Some(match rng.below(6) {
        0 | 1 => return None,
        2 => vec![false; rows],
        3 => {
            // Runs of values and of nulls, of 1 to 128 rows each.
            let mut valid = Vec::with_capacity(rows);
            while valid.len() < rows {
                let value = rng.below(2) == 0;
                valid.extend(std::iter::repeat_n(value, 1 + rng.below(128)));
            }
            valid.truncate(rows);
            valid
        }
        _ => {
            let nulls = 1 + rng.below(63);
            (0..rows).map(|_| rng.below(64) >= nulls).collect()
        }
    })
}

fn i64_column(rng: &mut Rng, rows: usize) -> Column {
    let base = rng.below(2000) as i64 - 1000;
    let stride = *rng.pick(&[1, 1, 7, 1 << 20]);
    let extreme = rng.below(4) == 0;
    Column::I64(
        draws(rng, rows)
            .into_iter()
            .map(|k| match (extreme, k as i64) {
                (false, k) => base + k * stride,
                (true, 0) => i64::MIN,
                (true, 1) => i64::MAX,
                // An odd multiplier spreads k over all 64 bits without collisions.
                (true, k) => k.wrapping_mul(0x9E37_79B9_7F4A_7C15_u64 as i64),
            })
            .collect(),
    )
}

/// Small values, and values of one sign near where a sum (2^62) or a product (the root
/// of 2^63) of two of them leaves `i64`. A column of each sign makes the corners of an
/// interval differ, so an interval in `bind` that misses one meets a row that overflows.
fn edge_column(rng: &mut Rng, rows: usize) -> Column {
    let edge: i64 = *rng.pick(&[1 << 62, 3_037_000_499]);
    let sign = *rng.pick(&[1, -1]);
    Column::I64(
        draws(rng, rows)
            .into_iter()
            .map(|k| match k % 3 {
                0 => (k % 7) as i64 - 3,
                _ => sign * (edge - 2 + (k % 5) as i64),
            })
            .collect(),
    )
}

/// Multiples of 2^-10 below 2^11, so sums are exact in any order. With
/// arbitrary floats a sum that cancels to near zero would exceed any relative
/// tolerance and report two correct backends as different.
fn f64_column(rng: &mut Rng, rows: usize) -> Column {
    let base = rng.below(1 << 21) as i64 - (1 << 20);
    Column::F64(draws(rng, rows).into_iter().map(|k| (base + k as i64) as f64 / 1024.0).collect())
}

fn str_column(rng: &mut Rng, rows: usize) -> Column {
    Column::Dict(
        DictColumn::from_strs(draws(rng, rows).into_iter().map(|k| match k {
            0 => String::new(),
            k => format!("v{k}"),
        }))
        .unwrap(),
    )
}

fn sort(column: &mut Column) {
    match column {
        Column::I64(v) => v.sort_unstable(),
        Column::F64(_) => unreachable!("only called with group-by columns"),
        Column::Dict(d) => {
            let mut strings: Vec<&str> =
                d.codes().iter().map(|&code| &*d.values()[code as usize]).collect();
            strings.sort_unstable();
            *column = Column::Dict(DictColumn::from_strs(strings).unwrap());
        }
    }
}

fn is_summable(column: &Column) -> bool {
    match column {
        Column::I64(v) => v.iter().all(|x| x.unsigned_abs() <= MAX_SUMMABLE),
        Column::F64(_) => true,
        Column::Dict(_) => false,
    }
}

fn query(rng: &mut Rng, columns: &[(String, Column)]) -> Query {
    let keys: Vec<&str> = columns
        .iter()
        .filter(|(_, c)| !matches!(c, Column::F64(_)))
        .map(|(name, _)| name.as_str())
        .collect();
    let numeric: Vec<&(String, Column)> =
        columns.iter().filter(|(_, c)| !matches!(c, Column::Dict(_))).collect();
    let summable: Vec<&(String, Column)> = columns.iter().filter(|(_, c)| is_summable(c)).collect();

    let mut query = Query::new();
    if rng.below(4) > 0 {
        query = query.filter(pred(rng, columns, 3, comparison));
    }
    // Drawn with replacement: grouping by a column twice is legal.
    for _ in 0..rng.below(4) {
        query = query.group_by(rng.pick(&keys));
    }
    for _ in 0..1 + rng.below(4) {
        query = query.aggregate(match rng.below(5) {
            0 => Aggregate::Count,
            1 => Aggregate::Sum(rng.pick(&summable).0.clone().into()),
            2 => Aggregate::Avg(rng.pick(&summable).0.clone().into()),
            3 => Aggregate::Min(rng.pick(&numeric).0.clone().into()),
            _ => Aggregate::Max(rng.pick(&numeric).0.clone().into()),
        });
    }
    query
}

/// Makes the comparisons at the leaves of a filter.
type Leaf = fn(&mut Rng, &[(String, Column)]) -> Pred;

fn pred(rng: &mut Rng, columns: &[(String, Column)], depth: usize, leaf: Leaf) -> Pred {
    if depth == 0 {
        return leaf(rng, columns);
    }
    match rng.below(5) {
        0 => Pred::And(
            Box::new(pred(rng, columns, depth - 1, leaf)),
            Box::new(pred(rng, columns, depth - 1, leaf)),
        ),
        1 => Pred::Or(
            Box::new(pred(rng, columns, depth - 1, leaf)),
            Box::new(pred(rng, columns, depth - 1, leaf)),
        ),
        2 => Pred::Not(Box::new(pred(rng, columns, depth - 1, leaf))),
        _ => leaf(rng, columns),
    }
}

/// Two expressions of up to three levels compared; one in four is a plain comparison, so
/// that strings and the existing leaves still mix in.
fn arithmetic(rng: &mut Rng, columns: &[(String, Column)]) -> Pred {
    if rng.below(4) == 0 {
        return comparison(rng, columns);
    }
    let numeric: Vec<_> = columns.iter().filter(|(_, c)| !matches!(c, Column::Dict(_))).collect();
    let any_op = [CmpOp::Eq, CmpOp::Ne, CmpOp::Lt, CmpOp::Le, CmpOp::Gt, CmpOp::Ge];
    let depth = rng.below(4);
    let left = expr(rng, &numeric, depth);
    let depth = rng.below(2);
    let right = expr(rng, &numeric, depth);
    Pred::compare(left, *rng.pick(&any_op), right)
}

fn expr(rng: &mut Rng, numeric: &[&(String, Column)], depth: usize) -> Expr {
    if depth == 0 || rng.below(4) == 0 {
        return match rng.below(3) {
            0 => Expr::Literal(number(rng, numeric)),
            _ => Expr::column(&rng.pick(numeric).0),
        };
    }
    let op = *rng.pick(&[ArithOp::Add, ArithOp::Sub, ArithOp::Mul, ArithOp::Div]);
    Expr::arith(op, expr(rng, numeric, depth - 1), expr(rng, numeric, depth - 1))
}

/// Small numbers, which keep products in range; zero, for division; and values from the
/// data, which keep comparisons from being all true or all false. An integer from the
/// data as a float is where converting a column must round exactly as `as` does.
fn number(rng: &mut Rng, numeric: &[&(String, Column)]) -> Literal {
    let (_, column) = rng.pick(numeric);
    let row = (!column.is_empty()).then(|| rng.below(column.len()));
    match (column, rng.below(5)) {
        (Column::I64(_), 0) => Literal::I64(rng.below(5) as i64 - 2),
        (Column::I64(v), 1) => Literal::F64(row.map_or(0, |r| v[r]) as f64),
        (Column::I64(v), _) => Literal::I64(row.map_or(0, |r| v[r])),
        (Column::F64(_), 0) => Literal::F64((rng.below(9) as f64 - 4.0) / 2.0),
        (Column::F64(v), _) => Literal::F64(row.map_or(0.0, |r| v[r])),
        (Column::Dict(_), _) => unreachable!("only numeric columns are passed"),
    }
}

/// Literals usually come from the data or sit one step beside it: a literal
/// equal to a stored value is what separates `<` from `<=`.
fn comparison(rng: &mut Rng, columns: &[(String, Column)]) -> Pred {
    let (name, column) = rng.pick(columns);
    let row = (!column.is_empty()).then(|| rng.below(column.len()));
    let any_op = [CmpOp::Eq, CmpOp::Ne, CmpOp::Lt, CmpOp::Le, CmpOp::Gt, CmpOp::Ge];
    match column {
        Column::I64(v) => {
            let near = row.map_or(0, |r| v[r]);
            let value = match rng.below(8) {
                0 => i64::MIN,
                1 => i64::MAX,
                2 => near.saturating_sub(1),
                3 => near.saturating_add(1),
                _ => near,
            };
            Pred::cmp(name, *rng.pick(&any_op), Literal::I64(value))
        }
        Column::F64(v) => {
            let near = row.map_or(0.0, |r| v[r]);
            let value = match rng.below(8) {
                0 => -1e12,
                1 => 1e12,
                2 => near - 1.0 / 2048.0,
                3 => near + 1.0 / 2048.0,
                _ => near,
            };
            Pred::cmp(name, *rng.pick(&any_op), Literal::F64(value))
        }
        Column::Dict(d) => {
            let value = match row {
                Some(r) if rng.below(4) > 0 => &d.values()[d.codes()[r] as usize],
                _ => "absent",
            };
            Pred::cmp(name, *rng.pick(&any_op[..2]), Literal::Str(value.to_owned()))
        }
    }
}
