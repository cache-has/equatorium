//! Differential testing: every backend must agree with `Reference` on
//! generated cases. The broken backends show that a disagreement is noticed.

mod generate;
mod harness;

use std::collections::{BTreeMap, BTreeSet, HashMap};

use equatorium::{
    Aggregate, Asterism, Backend, BoundAgg, BoundExpr, BoundPred, CmpOp, Column, Compiled,
    DictColumn, Engine, Error, Expr, Literal, Mode, NumType, Plan, Pred, Query, Reference,
    ResultSet, Table, Value, Vectorised, bind,
};
use generate::{Case, Levels};
use harness::{Generator, assert_agrees, check};

const SEEDS: std::ops::Range<u64> = 0..2000;

struct Broken {
    name: &'static str,
    run: fn(&Asterism, &Plan) -> Result<ResultSet, Error>,
}

impl Backend for Broken {
    fn name(&self) -> &'static str {
        self.name
    }

    fn execute(&self, table: &Asterism, plan: &Plan) -> Result<ResultSet, Error> {
        (self.run)(table, plan)
    }
}

/// Runs `Reference` with every comparison in the filter rewritten by `edit`.
fn with_filter_edit(
    table: &Asterism,
    plan: &Plan,
    edit: fn(&mut BoundPred),
) -> Result<ResultSet, Error> {
    fn walk(pred: &mut BoundPred, edit: fn(&mut BoundPred)) {
        match pred {
            BoundPred::And(a, b) | BoundPred::Or(a, b) => {
                walk(a, edit);
                walk(b, edit);
            }
            BoundPred::Not(a) => walk(a, edit),
            _ => edit(pred),
        }
    }
    let mut plan = plan.clone();
    if let Some(filter) = &mut plan.filter {
        walk(filter, edit);
    }
    Reference.execute(table, &plan)
}

#[test]
fn reference_agrees_with_itself() {
    assert_agrees(&Reference, Case::from_seed, SEEDS);
}

/// Also checks the proof in `bind`: `Reference` computes with checked arithmetic and
/// fails the case if any row overflows.
#[test]
fn vectorised_agrees_with_reference_on_expressions() {
    assert_agrees(&Vectorised, Case::expressions, SEEDS);
}

#[test]
fn reference_agrees_with_itself_on_measures() {
    assert_agrees(&Reference, Case::measures, SEEDS);
    assert_agrees(&Reference, Case::star_measures, SEEDS);
}

#[test]
fn vectorised_agrees_with_reference_on_measures() {
    assert_agrees(&Vectorised, Case::measures, SEEDS);
    assert_agrees(&Vectorised, Case::star_measures, SEEDS);
}

#[test]
fn compiled_agrees_with_reference_on_measures() {
    assert_agrees(&Compiled, Case::measures, SEEDS);
    assert_agrees(&Compiled, Case::star_measures, SEEDS);
}

#[test]
fn vectorised_agrees_with_reference_on_stars() {
    assert_agrees(&Vectorised, Case::star, SEEDS);
}

#[test]
fn compiled_agrees_with_reference_on_stars() {
    assert_agrees(&Compiled, Case::star, SEEDS);
}

#[test]
fn vectorised_agrees_with_reference_on_nulls() {
    assert_agrees(&Vectorised, Case::nulls, SEEDS);
}

#[test]
fn compiled_agrees_with_reference_on_nulls() {
    assert_agrees(&Compiled, Case::nulls, SEEDS);
}

#[test]
fn compiled_agrees_with_reference_on_expressions() {
    assert_agrees(&Compiled, Case::expressions, SEEDS);
}

#[test]
fn vectorised_agrees_with_reference() {
    assert_agrees(&Vectorised, Case::from_seed, SEEDS);
}

/// `Compiled` returns an error for a plan it cannot run, and an error is a
/// disagreement, so every case of these tests ran as generated code.
#[test]
fn compiled_agrees_with_reference() {
    assert_agrees(&Compiled, Case::from_seed, SEEDS);
}

#[test]
fn compiled_agrees_with_reference_on_filtered_sums() {
    assert_agrees(&Compiled, Case::filtered_sum, SEEDS);
}

#[test]
fn compiled_agrees_with_reference_on_grouped_sums() {
    assert_agrees(&Compiled, Case::grouped_sum, SEEDS);
}

#[test]
fn compiled_agrees_with_reference_on_sums_by_strings() {
    assert_agrees(&Compiled, Case::sum_by_strings, SEEDS);
}

#[test]
fn compiled_agrees_with_reference_on_sums_by_mixed_columns() {
    assert_agrees(&Compiled, Case::sum_by_mixed, SEEDS);
}

#[test]
fn compiled_agrees_with_reference_on_several_aggregates() {
    assert_agrees(&Compiled, Case::several_aggregates, SEEDS);
}

#[test]
fn compiled_agrees_with_reference_on_any_filter() {
    assert_agrees(&Compiled, Case::any_filter, SEEDS);
}

#[test]
fn compiled_agrees_with_reference_on_sums_by_integer() {
    assert_agrees(&Compiled, Case::sum_by_integer, SEEDS);
}

#[test]
fn vectorised_agrees_with_reference_on_sums_by_integer() {
    assert_agrees(&Vectorised, Case::sum_by_integer, SEEDS);
}

#[test]
fn vectorised_agrees_with_reference_on_sums_by_mixed_columns() {
    assert_agrees(&Vectorised, Case::sum_by_mixed, SEEDS);
}

/// One engine for all cases, so that generated code runs again with other tables,
/// literals and dictionaries than it was first generated for.
#[test]
fn an_engine_agrees_with_reference_in_every_mode() {
    let engine = Engine::new().unwrap();
    let mut chosen = BTreeSet::new();
    let shapes: [Generator; 9] = [
        Case::any_filter,
        Case::sum_by_strings,
        Case::sum_by_mixed,
        Case::several_aggregates,
        Case::expressions,
        Case::nulls,
        Case::star,
        Case::measures,
        Case::star_measures,
    ];
    for seed in SEEDS {
        for (shape, generate) in shapes.into_iter().enumerate() {
            // Each shape takes every ninth seed, to keep the test short.
            if seed % 9 != shape as u64 {
                continue;
            }
            let Case { table, query } = generate(seed);
            let plan = match bind(&table, &query) {
                Ok(plan) => plan,
                Err(Error::Overflow(_)) => continue,
                Err(e) => panic!("seed {seed}: {e}"),
            };
            let expected = Reference.execute(&table, &plan).unwrap();
            // Often enough for `Auto` to learn the number of groups and to find a query of
            // a large table worth compiling. Of the others it would take too many runs.
            let runs = if table.fact().rows() >= 20_000 { 5 } else { 1 };
            let auto = std::iter::repeat_n(Mode::Auto, runs);
            for mode in [Mode::Interpret, Mode::Compile].into_iter().chain(auto) {
                let found = engine.execute(&table, &plan, mode).unwrap();
                assert!(
                    expected.approx_eq(&found.result, 1e-9),
                    "seed {seed}, {mode:?}: {plan:#?}"
                );
                if mode == Mode::Auto {
                    chosen.insert(found.backend);
                }
            }
        }
    }
    assert_eq!(chosen, BTreeSet::from(["compiled", "vectorised"]));
}

#[test]
fn broken_backends_are_caught() {
    static BROKEN: [Broken; 6] = [
        Broken {
            name: "ignores the filter",
            run: |table, plan| Reference.execute(table, &Plan { filter: None, ..plan.clone() }),
        },
        Broken {
            name: "drops the last group",
            run: |table, plan| {
                let result = Reference.execute(table, plan)?;
                let mut rows = result.rows();
                rows.pop();
                Ok(ResultSet::new(result.columns, result.n_keys, rows))
            },
        },
        Broken {
            name: "integer < includes equality",
            run: |table, plan| {
                with_filter_edit(table, plan, |p| {
                    if let BoundPred::CmpI64 { op: op @ CmpOp::Lt, .. } = p {
                        *op = CmpOp::Le;
                    }
                })
            },
        },
        Broken {
            name: "float < includes equality",
            run: |table, plan| {
                with_filter_edit(table, plan, |p| {
                    if let BoundPred::CmpF64 { op: op @ CmpOp::Lt, .. } = p {
                        *op = CmpOp::Le;
                    }
                })
            },
        },
        Broken {
            name: "absent string treated as code 0",
            run: |table, plan| {
                with_filter_edit(table, plan, |p| {
                    if let BoundPred::CodeEq { code: code @ None, .. } = p {
                        *code = Some(0);
                    }
                })
            },
        },
        Broken {
            name: "fails on an empty table",
            run: |table, plan| {
                if table.fact().rows() == 0 {
                    return Err(Error::Overflow("nothing".into()));
                }
                Reference.execute(table, plan)
            },
        },
    ];
    for backend in &BROKEN {
        let caught = SEEDS
            .filter_map(|seed| check(backend, Case::from_seed, seed).err().map(|r| (seed, r)))
            .next();
        let (seed, report) = caught.unwrap_or_else(|| panic!("`{}` went unnoticed", backend.name));
        assert!(report.contains(&format!("seed: {seed}\n")), "{report}");
    }
}

#[test]
fn a_panicking_backend_reports_its_seed() {
    static BACKEND: Broken = Broken { name: "panics", run: |_, _| panic!("deliberate") };
    let report = check(&BACKEND, Case::from_seed, 7).unwrap_err();
    assert!(report.contains("seed: 7\n") && report.contains("panicked"), "{report}");
}

#[test]
fn a_backend_that_never_returns_reports_its_seed() {
    static BACKEND: Broken = Broken {
        name: "hangs",
        run: |_, _| {
            loop {
                std::thread::park();
            }
        },
    };
    let report = check(&BACKEND, Case::from_seed, 7).unwrap_err();
    assert!(report.contains("seed: 7\n") && report.contains("still running"), "{report}");
}

#[test]
fn a_seed_reproduces_its_case() {
    for seed in 0..100 {
        let (a, b) = (Case::from_seed(seed), Case::from_seed(seed));
        assert_eq!((a.table, a.query), (b.table, b.query), "seed {seed}");
    }
}

/// Many distinct values, yet at least three rows in four hold one of the top three.
fn is_skewed(column: &Column) -> bool {
    fn counts<T: Eq + std::hash::Hash>(values: &[T]) -> Vec<usize> {
        let mut counts = HashMap::new();
        for value in values {
            *counts.entry(value).or_insert(0) += 1;
        }
        counts.into_values().collect()
    }
    let mut counts = match column {
        Column::I64(v) => counts(v),
        Column::Dict(d) => counts(d.codes()),
        Column::F64(_) => return false,
    };
    counts.sort_unstable_by(|a, b| b.cmp(a));
    counts.len() >= 20 && counts[..3].iter().sum::<usize>() * 4 >= column.len() * 3
}

/// Agreement only means something for shapes the generator really produces.
#[test]
fn generated_cases_cover_the_edges() {
    fn note(pred: &Pred, table: &Asterism, seen: &mut BTreeSet<String>) {
        match pred {
            Pred::And(a, b) => {
                seen.insert("and".into());
                note(a, table, seen);
                note(b, table, seen);
            }
            Pred::Or(a, b) => {
                seen.insert("or".into());
                note(a, table, seen);
                note(b, table, seen);
            }
            Pred::Not(a) => {
                seen.insert("not".into());
                note(a, table, seen);
            }
            Pred::Cmp { left: Expr::Column(column), op, right: Expr::Literal(value) } => {
                let kind = match (value, table.fact().column(table.index_of(column).unwrap())) {
                    (Literal::I64(_), _) => "i64",
                    (Literal::F64(_), _) => "f64",
                    (Literal::Str(s), Column::Dict(d)) if d.code_of(s).is_some() => "present str",
                    (Literal::Str(_), _) => "absent str",
                };
                seen.insert(format!("{kind} {op:?}"));
            }
            Pred::Cmp { .. } => unreachable!("`from_seed` compares a column with a literal"),
        }
    }

    let mut seen = BTreeSet::new();
    for seed in SEEDS {
        let Case { table, query } = Case::from_seed(seed);
        let plan = bind(&table, &query).unwrap();
        let groups = Reference.execute(&table, &plan).unwrap().rows().len();
        if let Some(filter) = &query.filter {
            note(filter, &table, &mut seen);
        }
        seen.insert(format!("{} keys", plan.keys.len()));
        seen.insert(format!("{} aggregates", plan.aggs.len()));
        // Dictionary sizes bound how many keys are possible; an integer column does not.
        let possible_keys =
            plan.keys.iter().try_fold(1, |n, &col| match table.fact().column(col) {
                Column::Dict(d) => Some(n * d.values().len()),
                _ => None,
            });
        let several = plan.keys.len() > 1;
        let large = table.fact().rows() > 8000;
        let skewed_key = |wanted: fn(&Column) -> bool| {
            plan.keys.iter().map(|&col| table.fact().column(col)).any(|c| wanted(c) && is_skewed(c))
        };
        let edges = [
            ("integer key", possible_keys.is_none()),
            ("few possible keys", several && possible_keys.is_some_and(|n| n > 1 && n < 1000)),
            ("many possible keys", several && possible_keys.is_some_and(|n| n > 100_000)),
            ("possible key never seen", possible_keys.is_some_and(|n| n < 1000 && groups < n)),
            ("empty table", table.fact().rows() == 0),
            ("thousands of rows", table.fact().rows() > 2000),
            ("large table, integer key", large && possible_keys.is_none()),
            (
                "large table, few possible keys",
                large && possible_keys.is_some_and(|n| n > 1 && n < 1000),
            ),
            ("skewed integer key", skewed_key(|c| matches!(c, Column::I64(_)))),
            ("skewed string key", skewed_key(|c| matches!(c, Column::Dict(_)))),
            // So many that groups are still arriving long after the first batch.
            ("skewed key, thousands of groups", groups > 2000 && skewed_key(|_| true)),
            ("filter matches nothing", table.fact().rows() > 0 && groups == 0),
            ("keys but a single group", !plan.keys.is_empty() && groups == 1),
            (
                "nearly unique groups",
                table.fact().rows() > 1000 && groups * 10 > table.fact().rows() * 9,
            ),
        ];
        seen.extend(edges.iter().filter(|(_, hit)| *hit).map(|(name, _)| name.to_string()));
    }

    let mut wanted: Vec<String> = [
        "and",
        "or",
        "not",
        "present str Eq",
        "present str Ne",
        "absent str Eq",
        "absent str Ne",
        "empty table",
        "thousands of rows",
        "large table, integer key",
        "large table, few possible keys",
        "skewed integer key",
        "skewed string key",
        "skewed key, thousands of groups",
        "filter matches nothing",
        "keys but a single group",
        "nearly unique groups",
        "integer key",
        "few possible keys",
        "many possible keys",
        "possible key never seen",
    ]
    .map(String::from)
    .to_vec();
    for op in ["Eq", "Ne", "Lt", "Le", "Gt", "Ge"] {
        wanted.extend([format!("i64 {op}"), format!("f64 {op}")]);
    }
    wanted.extend((0..=3).map(|n| format!("{n} keys")));
    wanted.extend((1..=4).map(|n| format!("{n} aggregates")));
    let missing: Vec<_> = wanted.iter().filter(|w| !seen.contains(*w)).collect();
    assert!(missing.is_empty(), "never generated: {missing:?}");
}

#[test]
fn generated_filtered_sums_cover_the_edges() {
    let mut seen = BTreeSet::new();
    for seed in SEEDS {
        let Case { table, query } = Case::filtered_sum(seed);
        let plan = bind(&table, &query).unwrap();
        let Some(BoundPred::CmpI64 { col, op, value }) = plan.filter else {
            panic!("seed {seed}: not a single i64 comparison: {plan:?}")
        };
        let Column::I64(values) = table.fact().column(col) else {
            unreachable!("bind checked this")
        };
        // The sum is null where no row passes, there being no nulls.
        let some_pass = Reference.execute(&table, &plan).unwrap().rows()[0][0] != Value::Null;
        let rows = table.fact().rows();
        // Separates `<` from `<=`, and each from the other operators.
        if values.contains(&value) && values.iter().any(|&v| v < value) {
            seen.insert(format!("{op:?} with a stored literal"));
        }
        let edges = [
            ("no rows", rows == 0),
            ("rows, none passing", rows > 0 && !some_pass),
            ("rows, some passing", some_pass),
            ("literal MIN", value == i64::MIN),
            ("literal MAX", value == i64::MAX),
            ("a power of two", rows > 30 && rows.is_power_of_two()),
            ("one below a power of two", rows > 30 && (rows + 1).is_power_of_two()),
            ("one above a power of two", rows > 30 && (rows - 1).is_power_of_two()),
            ("one column for both", plan.aggs == [BoundAgg::Sum(BoundExpr::ColumnI64(col))]),
        ];
        seen.extend(edges.iter().filter(|(_, hit)| *hit).map(|(name, _)| name.to_string()));
    }
    // Six operators and nine edges.
    assert_eq!(seen.len(), 15, "only generated: {seen:?}");
}

#[test]
fn generated_grouped_sums_cover_the_edges() {
    let mut seen = BTreeSet::new();
    for seed in SEEDS {
        let Case { table, query } = Case::grouped_sum(seed);
        let plan = bind(&table, &query).unwrap();
        let (Some(BoundPred::CmpI64 { .. }), [key], [BoundAgg::Sum(BoundExpr::ColumnI64(_))]) =
            (&plan.filter, &plan.keys[..], &plan.aggs[..])
        else {
            panic!("seed {seed}: not a filtered sum with one key: {plan:?}")
        };
        let Column::Dict(key) = table.fact().column(*key) else {
            panic!("seed {seed}: the key is not a string column")
        };
        let rows = table.fact().rows();
        let possible = key.values().len();
        let found = Reference.execute(&table, &plan).unwrap().rows().len();
        let changes = key.codes().windows(2).filter(|w| w[0] != w[1]).count();
        let edges = [
            ("no rows", rows == 0),
            ("rows, none passing", rows > 0 && found == 0),
            // Far to either side of the share at which `Compiled` changes loop.
            ("many rows, group seldom changes", rows > 100 && changes > 1 && changes * 20 < rows),
            ("many rows, group mostly changes", rows > 100 && changes * 2 > rows),
            ("some groups with no passing row", 0 < found && found < possible),
            ("every group with a passing row", possible > 1 && found == possible),
            ("a single possible group", possible == 1),
            // Codes that do not fit one byte.
            ("over 1000 groups found", found > 1000),
            // More than `Compiled` has array entries.
            ("over 4096 possible groups", possible > 4096),
            ("large table", rows > 8000),
            ("neighbouring rows in one group", key.codes().windows(2).any(|w| w[0] == w[1])),
        ];
        seen.extend(edges.iter().filter(|(_, hit)| *hit).map(|(name, _)| *name));
    }
    assert_eq!(seen.len(), 11, "only generated: {seen:?}");
}

#[test]
fn generated_sums_by_integer_cover_the_edges() {
    /// `Compiled`'s hash table first grows when it adds one group more than this.
    const BEFORE_GROWTH: usize = 256;

    let mut seen = BTreeSet::new();
    for seed in SEEDS {
        let Case { table, query } = Case::sum_by_integer(seed);
        let plan = bind(&table, &query).unwrap();
        let (
            Some(BoundPred::CmpI64 { col, op, value }),
            [key],
            [BoundAgg::Sum(BoundExpr::ColumnI64(_))],
        ) = (&plan.filter, &plan.keys[..], &plan.aggs[..])
        else {
            panic!("seed {seed}: not a filtered sum with one key: {plan:?}")
        };
        let (Column::I64(filter), Column::I64(keys)) =
            (table.fact().column(*col), table.fact().column(*key))
        else {
            panic!("seed {seed}: the key is not an integer column")
        };
        let passes = |v: &i64| match op {
            CmpOp::Eq => v == value,
            CmpOp::Ne => v != value,
            CmpOp::Lt => v < value,
            CmpOp::Le => v <= value,
            CmpOp::Gt => v > value,
            CmpOp::Ge => v >= value,
        };
        let passing: Vec<i64> =
            keys.iter().zip(filter).filter(|(_, v)| passes(v)).map(|(&k, _)| k).collect();
        // Each key found, with how many were found before it.
        let mut found = HashMap::new();
        let mut returns_after_growth = false;
        for &key in &passing {
            let before = found.len();
            let first_seen = *found.entry(key).or_insert(before);
            returns_after_growth |= first_seen < BEFORE_GROWTH && before > BEFORE_GROWTH;
        }
        let rows = keys.len();
        let possible = keys.iter().collect::<BTreeSet<_>>().len();
        let changes = keys.windows(2).filter(|w| w[0] != w[1]).count();
        let first_fails = rows > 0 && !passes(&filter[0]);
        let first_found = rows > 0 && found.contains_key(&keys[0]);
        let edges = [
            ("no rows", rows == 0),
            ("rows, none passing", rows > 0 && found.is_empty()),
            ("many rows, group seldom changes", rows > 100 && changes > 1 && changes * 20 < rows),
            ("many rows, group mostly changes", rows > 100 && changes * 2 > rows),
            ("some groups with no passing row", !found.is_empty() && found.len() < possible),
            ("every group with a passing row", possible > 1 && found.len() == possible),
            ("the table grows", found.len() > BEFORE_GROWTH),
            ("the table grows four times", found.len() > BEFORE_GROWTH << 3),
            ("a group returns after growth", returns_after_growth),
            ("key MIN", found.contains_key(&i64::MIN)),
            ("key MAX", found.contains_key(&i64::MAX)),
            (
                "keys equal in their low bits",
                found.len() > 1 && passing.iter().all(|k| (k ^ passing[0]) % (1 << 20) == 0),
            ),
            ("the first key never passes", !found.is_empty() && !first_found),
            ("the first key passes later", first_fails && first_found),
        ];
        // Far to either side of the share at which `Compiled` changes loop.
        let switches = passing.windows(2).filter(|w| w[0] != w[1]).count();
        let (in_registers, in_table) = (switches * 20 <= rows, switches * 5 > rows);
        // `Compiled` and `Vectorised` have at most 4096 array entries.
        let range =
            table.fact().range(*key).map_or(0, |r| u128::from(r.end().abs_diff(*r.start())) + 1);
        let lookup = if range <= 4096 { "array" } else { "hash table" };
        for (name, _) in edges.iter().filter(|(_, hit)| *hit) {
            if in_registers {
                seen.insert(format!("{name}, sum in registers, {lookup}"));
            }
            if in_table {
                seen.insert(format!("{name}, sums in the table, {lookup}"));
            }
        }
    }
    // An empty table has no range, so it always takes the array.
    assert_eq!(seen.len(), 40, "only generated: {seen:#?}");
}

#[test]
fn generated_sums_by_strings_cover_the_edges() {
    let mut seen = BTreeSet::new();
    for seed in SEEDS {
        let Case { table, query } = Case::sum_by_strings(seed);
        let plan = bind(&table, &query).unwrap();
        let keys: Vec<&DictColumn> = plan
            .keys
            .iter()
            .map(|&col| match table.fact().column(col) {
                Column::Dict(d) => d,
                _ => panic!("seed {seed}: a key is not a string column"),
            })
            .collect();
        let rows = table.fact().rows();
        let sizes: Vec<usize> = keys.iter().map(|d| d.values().len()).collect();
        let possible: f64 = sizes.iter().map(|&n| n as f64).product();
        let found = Reference.execute(&table, &plan).unwrap().rows().len();
        let changes =
            (1..rows).filter(|&r| keys.iter().any(|d| d.codes()[r] != d.codes()[r - 1])).count();
        let edges = [
            ("no rows", rows == 0),
            ("rows, none passing", rows > 0 && found == 0),
            ("many rows, group seldom changes", rows > 100 && changes > 1 && changes * 20 < rows),
            ("many rows, group mostly changes", rows > 100 && changes * 2 > rows),
            ("combinations never found", found > 0 && possible > found as f64),
            ("sizes that differ", sizes.iter().any(|&n| n > 1 && n != sizes[0])),
            ("a column with one value", sizes.contains(&1) && possible > 1.0),
            ("one column twice", (1..keys.len()).any(|i| plan.keys[..i].contains(&plan.keys[i]))),
            ("over 1000 groups found", found > 1000),
            ("a number over 32 bits", possible > 2_f64.powi(33)),
        ];
        // `Compiled` has at most 4096 array entries.
        let lookup = if possible <= 4096.0 { "array" } else { "hash table" };
        let hit = edges.iter().filter(|(_, hit)| *hit);
        seen.extend(hit.map(|(name, _)| format!("{name}, {lookup}")));
        seen.insert(format!("{} columns, {lookup}", keys.len()));
    }
    assert_eq!(seen.len(), 26, "only generated: {seen:#?}");
}

/// The words of `Compiled`'s key, as its rule makes them: columns in order, each a digit
/// with its base, a string's the size of its dictionary and an integer's its range. A
/// string starts a new word where the product would pass 2^64; an integer that does not
/// fit is a word of its own, `None`, as is a lone integer too wide for the array.
fn key_words(table: &Asterism, keys: &[usize]) -> Vec<Option<Vec<(bool, u128)>>> {
    let mut words = vec![];
    let mut digits: Vec<(bool, u128)> = vec![];
    for &col in keys {
        let product: u128 = digits.iter().map(|&(_, base)| base).product();
        let fits = |base: u128| product.checked_mul(base).is_some_and(|n| n <= 1 << 64);
        match table.fact().column(col) {
            Column::I64(_) => {
                let base = table
                    .fact()
                    .range(col)
                    .map_or(0, |r| u128::from(r.end().abs_diff(*r.start())) + 1);
                if fits(base) {
                    digits.push((true, base));
                } else {
                    words.push(None);
                }
            }
            Column::Dict(d) => {
                let base = d.values().len() as u128;
                if !fits(base) {
                    words.push(Some(std::mem::take(&mut digits)));
                }
                digits.push((false, base));
            }
            Column::F64(_) => unreachable!("bind rejects float keys"),
        }
    }
    if !digits.is_empty() {
        words.push(Some(digits));
    }
    // A lone integer too wide for the array is a word of its own.
    if let [Some(digits)] = &words[..]
        && let [(true, base)] = digits[..]
        && base > 4096
    {
        words = vec![None];
    }
    words
}

#[test]
fn generated_sums_by_mixed_columns_cover_the_edges() {
    let mut seen = BTreeSet::new();
    for seed in SEEDS {
        let Case { table, query } = Case::sum_by_mixed(seed);
        let plan = bind(&table, &query).unwrap();
        let found = Reference.execute(&table, &plan).unwrap().rows();
        let rows = table.fact().rows();
        let is_integer = |col: &usize| matches!(table.fact().column(*col), Column::I64(_));
        let integers = plan.keys.iter().filter(|col| is_integer(col)).count();
        let strings = plan.keys.len() - integers;
        let key = key_words(&table, &plan.keys);
        let words = key.len();
        let digits: Vec<(bool, u128)> = key.iter().flatten().flatten().copied().collect();
        let in_array = match &key[..] {
            [Some(digits)] => digits.iter().map(|&(_, base)| base).product::<u128>() <= 4096,
            _ => false,
        };
        let integer_digit = digits.iter().any(|&(integer, _)| integer);
        let changes = (1..rows)
            .filter(|&r| {
                plan.keys.iter().any(|&col| match table.fact().column(col) {
                    Column::I64(v) => v[r] != v[r - 1],
                    Column::Dict(d) => d.codes()[r] != d.codes()[r - 1],
                    Column::F64(_) => unreachable!("bind rejects float keys"),
                })
            })
            .count();
        let edges = [
            ("no rows", rows == 0),
            ("rows, none passing", rows > 0 && found.is_empty()),
            ("many rows, group seldom changes", rows > 100 && changes > 1 && changes * 20 < rows),
            ("many rows, group mostly changes", rows > 100 && changes * 2 > rows),
            // The table grows at 256 groups, then each time their number doubles.
            ("the table grows", found.len() > 256),
            ("the table grows four times", found.len() > 256 << 3),
            (
                "two groups that differ only in the last column",
                found
                    .windows(2)
                    .any(|w| w[0][..plan.keys.len() - 1] == w[1][..plan.keys.len() - 1]),
            ),
            ("strings before an integer", strings > 0 && !is_integer(&plan.keys[0])),
            ("an integer in the array", in_array && integer_digit),
            ("an integer as a digit, hashed", !in_array && integer_digit),
            ("an integer as a word of its own", key.contains(&None)),
            ("a range of 2^64 as a digit", digits.contains(&(true, 1 << 64))),
            (
                "an integer and a string in one word",
                key.iter()
                    .flatten()
                    .any(|word| word.iter().any(|d| d.0) && word.iter().any(|d| !d.0)),
            ),
            (
                "one column twice",
                (1..plan.keys.len()).any(|i| plan.keys[..i].contains(&plan.keys[i])),
            ),
        ];
        let hit = edges.iter().filter(|(_, hit)| *hit);
        seen.extend(hit.map(|(name, _)| format!("{name}, {words} words")));
        if strings > 1 {
            seen.insert(format!("several string columns, {words} words"));
        }
    }
    assert_eq!(seen.len(), 60, "only generated: {seen:#?}");
}

#[test]
fn generated_aggregates_cover_the_edges() {
    let mut seen = BTreeSet::new();
    for seed in SEEDS {
        let Case { table, query } = Case::several_aggregates(seed);
        let plan = bind(&table, &query).unwrap();
        let Some(BoundPred::CmpI64 { col: filter, .. }) = plan.filter else {
            panic!("seed {seed}: not a single i64 comparison: {plan:?}")
        };
        let found = Reference.execute(&table, &plan).unwrap().rows();
        let count = Plan { keys: vec![], aggs: vec![BoundAgg::Count], ..plan.clone() };
        let nothing_passes = Reference.execute(&table, &count).unwrap().rows() == [[Value::I64(0)]];
        let is_string = |col: &usize| matches!(table.fact().column(*col), Column::Dict(_));
        let possible: f64 = plan.keys.iter().fold(1.0, |n, &col| match table.fact().column(col) {
            Column::Dict(d) => n * d.values().len() as f64,
            _ => n,
        });
        let groups = match &plan.keys[..] {
            [] => "no group-by",
            // `Compiled` has at most 4096 array entries.
            keys if keys.iter().all(is_string) && possible <= 4096.0 => "array",
            _ => "hash table",
        };
        let column = |agg: &BoundAgg| match agg {
            BoundAgg::Sum(e) | BoundAgg::Min(e) | BoundAgg::Max(e) => e.column(),
            _ => None,
        };
        let columns: Vec<usize> = plan.aggs.iter().filter_map(column).collect();
        let is_result = |extreme: i64, is_kind: fn(&BoundAgg) -> bool| {
            let mut kinds = plan.aggs.iter().enumerate().filter(|(_, agg)| is_kind(agg));
            kinds.any(|(i, _)| {
                found.iter().any(|row| row[plan.keys.len() + i] == Value::I64(extreme))
            })
        };
        let edges = [
            ("count", plan.aggs.contains(&BoundAgg::Count)),
            ("count alone", plan.aggs.iter().all(|agg| *agg == BoundAgg::Count)),
            ("sum", plan.aggs.iter().any(|agg| matches!(agg, BoundAgg::Sum(..)))),
            ("two sums", plan.aggs.iter().filter(|a| matches!(a, BoundAgg::Sum(..))).count() > 1),
            ("five aggregates", plan.aggs.len() == 5),
            ("one column twice", (1..columns.len()).any(|i| columns[..i].contains(&columns[i]))),
            ("the filtered column", columns.contains(&filter)),
            ("nothing passes", table.fact().rows() > 0 && nothing_passes),
            // The neutral value, which must not look like a missing one.
            ("minimum of MAX", is_result(i64::MAX, |agg| matches!(agg, BoundAgg::Min(..)))),
            ("maximum of MIN", is_result(i64::MIN, |agg| matches!(agg, BoundAgg::Max(..)))),
            ("minimum of MIN", is_result(i64::MIN, |agg| matches!(agg, BoundAgg::Min(..)))),
            ("maximum of MAX", is_result(i64::MAX, |agg| matches!(agg, BoundAgg::Max(..)))),
            ("over 1000 groups", found.len() > 1000),
        ];
        let hit = edges.iter().filter(|(_, hit)| *hit);
        seen.extend(hit.map(|(name, _)| format!("{name}, {groups}")));
    }
    // Thirteen edges for each way to find a group, but without a group-by there is one.
    assert_eq!(seen.len(), 38, "only generated: {seen:#?}");
}

#[test]
fn generated_filters_cover_the_edges() {
    fn leaves(pred: &BoundPred, depth: usize, seen: &mut BTreeSet<String>) {
        let name = match pred {
            BoundPred::CmpI64 { op, .. } => format!("i64 {op:?}"),
            BoundPred::CmpF64 { op, .. } => format!("f64 {op:?}"),
            BoundPred::CodeEq { code, negated, .. } => {
                let presence = if code.is_some() { "present" } else { "absent" };
                format!("{presence} string, negated: {negated}")
            }
            BoundPred::And(a, b) | BoundPred::Or(a, b) => {
                leaves(a, depth + 1, seen);
                leaves(b, depth + 1, seen);
                let join = if matches!(pred, BoundPred::And(..)) { "and" } else { "or" };
                format!("{join} at depth {depth}")
            }
            BoundPred::Not(a) => {
                leaves(a, depth + 1, seen);
                format!("not at depth {depth}")
            }
            BoundPred::Compare { .. } => unreachable!("`any_filter` has no arithmetic"),
        };
        seen.insert(name);
    }
    let mut seen = BTreeSet::new();
    for seed in SEEDS {
        let Case { table, query } = Case::any_filter(seed);
        let plan = bind(&table, &query).unwrap();
        match &plan.filter {
            Some(filter) => leaves(filter, 0, &mut seen),
            None => {
                seen.insert("no filter".to_owned());
                if plan.aggs.iter().all(|agg| *agg == BoundAgg::Count) {
                    seen.insert("no column read".to_owned());
                }
            }
        }
        for agg in &plan.aggs {
            match agg {
                BoundAgg::Avg(e) => seen.insert(format!("average of {:?}", e.ty())),
                BoundAgg::Sum(e) if e.ty() == NumType::F64 => seen.insert("sum of F64".to_owned()),
                BoundAgg::Min(e) if e.ty() == NumType::F64 => {
                    seen.insert("minimum of F64".to_owned())
                }
                BoundAgg::Max(e) if e.ty() == NumType::F64 => {
                    seen.insert("maximum of F64".to_owned())
                }
                _ => false,
            };
        }
        if let Some(BoundPred::CodeEq { col, .. }) = plan.filter
            && plan.keys.contains(&col)
        {
            seen.insert("grouped by the filtered string".to_owned());
        }
    }
    // Six operators of two types, four kinds of string comparison, three joins at three
    // depths, five aggregates with floats, and three more.
    assert_eq!(seen.len(), 33, "only generated: {seen:#?}");
}

#[test]
fn generated_expressions_cover_the_edges() {
    fn expr(node: &BoundExpr, depth: usize, seen: &mut BTreeSet<String>) {
        match node {
            BoundExpr::Arith { op, ty, left, right } => {
                seen.insert(format!("{op:?} of {ty:?}"));
                seen.insert(format!("arithmetic at depth {depth}"));
                expr(left, depth + 1, seen);
                expr(right, depth + 1, seen);
            }
            BoundExpr::ToF64(inner) => {
                let what =
                    if matches!(**inner, BoundExpr::ColumnI64(_)) { "column" } else { "sum" };
                seen.insert(format!("{what} to float"));
                expr(inner, depth + 1, seen);
            }
            _ => {}
        }
    }
    fn walk(pred: &BoundPred, seen: &mut BTreeSet<String>) {
        match pred {
            BoundPred::Compare { left, op, right } => {
                seen.insert(format!("{:?} {op:?}", left.ty()));
                expr(left, 0, seen);
                expr(right, 0, seen);
            }
            BoundPred::And(a, b) | BoundPred::Or(a, b) => {
                walk(a, seen);
                walk(b, seen);
            }
            BoundPred::Not(a) => walk(a, seen),
            _ => {}
        }
    }
    let mut seen = BTreeSet::new();
    let mut bound = 0;
    for seed in SEEDS {
        let Case { table, query } = Case::expressions(seed);
        let plan = match bind(&table, &query) {
            Ok(plan) => plan,
            Err(Error::Overflow(what)) => {
                let kind = if what.contains(" * ") { "with" } else { "without" };
                seen.insert(format!("rejected {kind} a product"));
                continue;
            }
            Err(e) => panic!("seed {seed}: {e}"),
        };
        bound += 1;
        let Some(filter) = &plan.filter else { continue };
        walk(filter, &mut seen);
        if matches!(filter, BoundPred::Compare { .. }) {
            let count = Plan { keys: vec![], aggs: vec![BoundAgg::Count], ..plan.clone() };
            let found = Reference.execute(&table, &count).unwrap();
            if let [row] = &found.rows()[..]
                && row[0] != Value::I64(table.fact().rows() as i64)
            {
                seen.insert("some rows pass, some fail".to_owned());
            }
        }
    }
    assert!(bound * 2 >= SEEDS.end as usize, "only {bound} of {} bind", SEEDS.end);
    // Three integer operators, four float ones, four depths, two conversions, six
    // comparisons for each type, two kinds of rejection, and one filter that splits rows.
    assert_eq!(seen.len(), 28, "only generated: {seen:#?}");
}

/// What the backends are checked on where an aggregate is of an expression.
#[test]
fn generated_measures_cover_the_edges() {
    fn shape(node: &BoundExpr) -> String {
        match node {
            BoundExpr::LiteralI64(_) | BoundExpr::LiteralF64(_) => format!("{:?}", node.ty()),
            BoundExpr::Arith { op, ty, left, right } => {
                format!("({} {op:?} {ty:?} {})", shape(left), shape(right))
            }
            BoundExpr::ToF64(inner) => format!("f({})", shape(inner)),
            _ => format!("{node:?}"),
        }
    }
    fn converts(node: &BoundExpr) -> bool {
        match node {
            BoundExpr::ToF64(_) => true,
            BoundExpr::Arith { left, right, .. } => converts(left) || converts(right),
            _ => false,
        }
    }
    let mut seen = BTreeSet::new();
    let mut bound = 0;
    for seed in SEEDS {
        let Case { table, query } = Case::measures(seed);
        let measured: Vec<String> = (query.aggregates.iter())
            .filter_map(|agg| match agg {
                Aggregate::Sum(e) | Aggregate::Min(e) | Aggregate::Max(e) | Aggregate::Avg(e) => {
                    matches!(e, Expr::Arith(..)).then(|| e.to_string())
                }
                Aggregate::Count => None,
            })
            .collect();
        let plan = match bind(&table, &query) {
            Ok(plan) => plan,
            Err(Error::Overflow(what)) => {
                if measured.iter().any(|e| what.contains(e.as_str())) {
                    seen.insert("a measure rejected by its interval".to_owned());
                }
                continue;
            }
            Err(e) => panic!("seed {seed}: {e}"),
        };
        bound += 1;
        let mut shapes = BTreeMap::new();
        for agg in &plan.aggs {
            let Some(measure) = agg.measure().filter(|m| m.column().is_none()) else { continue };
            let kind = format!("{agg:?}");
            seen.insert(format!("{} of an expression", &kind[..3]));
            seen.insert(format!("a measure of {:?}", measure.ty()));
            if converts(measure) {
                seen.insert("a conversion in a measure".to_owned());
            }
            let mut columns = vec![];
            measure.columns(&mut columns);
            columns.sort_unstable();
            columns.dedup();
            match columns.iter().filter(|&&col| table.fact().has_nulls(col)).count() {
                0 => {}
                1 => _ = seen.insert("a measure over a nullable column".to_owned()),
                _ => _ = seen.insert("a measure over two nullable columns".to_owned()),
            }
            if shapes.insert(shape(measure), measure).is_some_and(|other| other != measure) {
                seen.insert("two measures of one shape".to_owned());
            }
        }
        let result = Reference
            .execute(&table, &plan)
            .unwrap_or_else(|e| panic!("seed {seed}: reference failed: {e}"));
        for row in result.rows() {
            if row.iter().any(|v| matches!(v, Value::F64(x) if !x.is_finite())) {
                seen.insert("an infinite or NaN result".to_owned());
            }
        }
    }
    for seed in SEEDS {
        let Case { table, query } = Case::star_measures(seed);
        let Ok(plan) = bind(&table, &query) else { continue };
        for measure in plan.aggs.iter().filter_map(BoundAgg::measure) {
            let mut columns = vec![];
            measure.columns(&mut columns);
            if measure.column().is_none() && columns.iter().any(|&c| table.name(c).contains('.')) {
                seen.insert("a measure over a dimension's column".to_owned());
            }
        }
    }
    assert!(bound * 2 >= SEEDS.end as usize, "only {bound} of {} bind", SEEDS.end);
    // Four aggregates, two types, a conversion, a rejection, one and two nullable
    // columns, two shapes alike, a result not finite, a dimension's column.
    assert_eq!(seen.len(), 13, "only generated: {seen:#?}");
}

/// What the backends are checked on where there are nulls.
#[test]
fn generated_nulls_cover_the_edges() {
    fn reads(pred: &BoundPred, nullable: &dyn Fn(usize) -> bool) -> bool {
        fn expr(node: &BoundExpr, nullable: &dyn Fn(usize) -> bool) -> bool {
            match node {
                BoundExpr::ColumnI64(col) | BoundExpr::ColumnF64(col) => nullable(*col),
                BoundExpr::Arith { left, right, .. } => {
                    expr(left, nullable) || expr(right, nullable)
                }
                BoundExpr::ToF64(inner) => expr(inner, nullable),
                BoundExpr::LiteralI64(_) | BoundExpr::LiteralF64(_) => false,
            }
        }
        match pred {
            BoundPred::CmpI64 { col, .. }
            | BoundPred::CmpF64 { col, .. }
            | BoundPred::CodeEq { col, .. } => nullable(*col),
            BoundPred::Compare { left, right, .. } => expr(left, nullable) || expr(right, nullable),
            BoundPred::And(a, b) | BoundPred::Or(a, b) => reads(a, nullable) || reads(b, nullable),
            BoundPred::Not(a) => reads(a, nullable),
        }
    }
    fn walk(pred: &BoundPred, nullable: &dyn Fn(usize) -> bool, seen: &mut BTreeSet<String>) {
        if !reads(pred, nullable) {
            return;
        }
        let what = match pred {
            BoundPred::Compare { .. } => "arithmetic over a nullable column",
            BoundPred::And(a, b) | BoundPred::Or(a, b) => {
                walk(a, nullable, seen);
                walk(b, nullable, seen);
                if matches!(pred, BoundPred::And(..)) { "and over nulls" } else { "or over nulls" }
            }
            BoundPred::Not(a) => {
                walk(a, nullable, seen);
                "not over nulls"
            }
            _ => "comparison of a nullable column",
        };
        seen.insert(what.to_owned());
    }
    let mut seen = BTreeSet::new();
    let mut bound = 0;
    for seed in SEEDS {
        let Case { table, query } = Case::nulls(seed);
        let plan = match bind(&table, &query) {
            Ok(plan) => plan,
            Err(Error::Overflow(_)) => continue,
            Err(e) => panic!("seed {seed}: {e}"),
        };
        bound += 1;
        let columns = plan.output.len();
        let nullable = |col: usize| table.fact().has_nulls(col);
        if let Some(filter) = &plan.filter {
            walk(filter, &nullable, &mut seen);
        }
        let result = Reference
            .execute(&table, &plan)
            .unwrap_or_else(|e| panic!("seed {seed}: reference failed: {e}"));
        for column in 0..columns {
            if result.validity(column).is_some() {
                let kind = if column < plan.keys.len() { "key" } else { "aggregate" };
                seen.insert(format!("null {kind} in a result"));
            }
        }
        let measured = plan.aggs.iter().filter_map(BoundAgg::measure);
        let mut read = plan.keys.clone();
        measured.for_each(|measure| measure.columns(&mut read));
        for col in read {
            if (0..table.fact().rows()).all(|row| !table.fact().is_valid(col, row))
                && table.fact().rows() > 0
            {
                seen.insert("a column read that is all null".to_owned());
            }
        }
    }
    assert!(bound * 2 >= SEEDS.end as usize, "only {bound} of {} bind", SEEDS.end);
    // Comparisons, arithmetic, and, or and not over nullable columns; null keys and null
    // aggregates in results; a key or aggregate column of nothing but nulls.
    assert_eq!(seen.len(), 8, "only generated: {seen:#?}");
}

/// What the backends are checked on over several tables. `Reference` runs every case.
#[test]
fn generated_stars_cover_the_edges() {
    let mut seen = BTreeSet::new();
    let mut bound = 0;
    for seed in SEEDS {
        let Case { table, query } = Case::star(seed);
        let fact = table.fact();
        for d in 0.. {
            let Ok(foreign_key) = fact.index_of(&format!("fk{d}")) else { break };
            let dimension = table.dimension(&format!("d{d}")).expect("each foreign key has one");
            let key = dimension.index_of("key").expect("each dimension has a key");
            let text = |d: &DictColumn, code: u32| d.values()[code as usize].clone();
            let (members, foreign): (BTreeSet<String>, Vec<String>) =
                match (dimension.column(key), fact.column(foreign_key)) {
                    (Column::I64(keys), Column::I64(foreign)) => {
                        let members = (0..dimension.rows())
                            .filter(|&row| dimension.is_valid(key, row))
                            .map(|row| keys[row].to_string());
                        (members.collect(), foreign.iter().map(i64::to_string).collect())
                    }
                    (Column::Dict(keys), Column::Dict(foreign)) => {
                        let members = (0..dimension.rows())
                            .filter(|&row| dimension.is_valid(key, row))
                            .map(|row| text(keys, keys.codes()[row]));
                        let foreign = foreign.codes().iter().map(|&code| text(foreign, code));
                        (members.collect(), foreign.collect())
                    }
                    _ => panic!("seed {seed}: a key and its foreign key of two types"),
                };
            seen.insert(format!("{:?} keys", fact.column(foreign_key).data_type()));
            let valid = |row: usize| fact.is_valid(foreign_key, row);
            let found =
                (0..fact.rows()).filter(|&row| valid(row) && members.contains(&foreign[row]));
            let found = found.count();
            seen.insert(match found {
                _ if fact.rows() == 0 => "no fact rows".to_owned(),
                0 => "every fact row misses".to_owned(),
                found if found == fact.rows() => "no fact row misses".to_owned(),
                _ => "some fact rows miss".to_owned(),
            });
            if fact.has_nulls(foreign_key) {
                seen.insert("a null foreign key".to_owned());
            }
            if members.is_empty() {
                seen.insert("an empty dimension".to_owned());
            }
        }
        let plan = match bind(&table, &query) {
            Ok(plan) => plan,
            Err(Error::Overflow(_)) => continue,
            Err(e) => panic!("seed {seed}: {e}"),
        };
        bound += 1;
        let dimension = |col: usize| table.name(col).split_once('.').map(|(d, _)| d.to_owned());
        let mut read = vec![];
        if let Some(filter) = &plan.filter {
            let mut columns = vec![];
            columns_of(filter, &mut columns);
            if columns.iter().any(|&col| dimension(col).is_some()) {
                seen.insert("an attribute in a filter".to_owned());
            }
            read.extend(columns);
        }
        let mut aggregated = vec![];
        for measure in plan.aggs.iter().filter_map(BoundAgg::measure) {
            measure.columns(&mut aggregated);
        }
        if aggregated.iter().any(|&col| dimension(col).is_some()) {
            seen.insert("an attribute aggregated".to_owned());
        }
        if plan.keys.iter().any(|&col| dimension(col).is_some()) {
            seen.insert("an attribute as a key".to_owned());
        }
        read.extend(aggregated.iter().chain(&plan.keys));
        if read.iter().any(|&col| table.name(col).ends_with(".key")) {
            seen.insert("a dimension's key read".to_owned());
        }
        let dimensions: BTreeSet<String> = read.iter().filter_map(|&col| dimension(col)).collect();
        if dimensions.len() > 1 {
            seen.insert("two dimensions in one query".to_owned());
        }
        let result = Reference
            .execute(&table, &plan)
            .unwrap_or_else(|e| panic!("seed {seed}: reference failed: {e}"));
        for (i, &col) in plan.keys.iter().enumerate() {
            if dimension(col).is_some() && result.validity(i).is_some() {
                seen.insert("a null attribute key in a result".to_owned());
            }
        }
    }
    assert!(bound * 2 >= SEEDS.end as usize, "only {bound} of {} bind", SEEDS.end);
    // Integer and string keys; no fact rows, and none, every or some missing their member;
    // a null foreign key; an empty dimension; an attribute in a filter, aggregated and as a
    // key; a dimension's key read; two dimensions in one query; a null attribute key.
    assert_eq!(seen.len(), 14, "only generated: {seen:#?}");
}

#[test]
fn vectorised_agrees_with_reference_on_hierarchies() {
    assert_agrees(&Vectorised, Case::hierarchy, SEEDS);
}

#[test]
fn compiled_agrees_with_reference_on_hierarchies() {
    assert_agrees(&Compiled, Case::hierarchy, SEEDS);
}

#[test]
fn vectorised_agrees_with_reference_along_drill_and_roll_paths() {
    assert_agrees(&Vectorised, Case::navigated, SEEDS);
}

#[test]
fn compiled_agrees_with_reference_along_drill_and_roll_paths() {
    assert_agrees(&Compiled, Case::navigated, SEEDS);
}

/// At every step of every walk, and the walks cover the edges.
#[test]
fn rolling_up_a_drill_down_gives_the_query_again() {
    let mut seen = BTreeSet::new();
    for seed in SEEDS {
        let Case { table, query } = Case::hierarchy(seed);
        let levels = table.hierarchy("d0.h").expect("declared").to_vec();
        let path = generate::walk(seed, &table, query);
        seen.insert(format!("a walk of {} steps", (path.len() - 1).min(2)));
        for query in &path {
            let keys = &query.group_by;
            let present: Vec<&String> = levels.iter().filter(|l| keys.contains(l)).collect();
            match present.as_slice() {
                [] => seen.insert("no level".to_owned()),
                [one] if *one != &levels[0] => {
                    seen.insert("one level, not the coarsest".to_owned())
                }
                _ if present.len() == levels.len() && levels.len() > 1 => {
                    seen.insert("every level".to_owned())
                }
                _ => false,
            };
            match table.drill_down(query, "d0.h") {
                Ok(drilled) => {
                    let back = table.roll_up(&drilled, "d0.h").unwrap();
                    assert_eq!(&back, query, "seed {seed}: drilled {:?}", drilled.group_by);
                }
                Err(Error::NoLevel(_)) => {
                    assert_eq!(present.last(), levels.last().as_ref(), "seed {seed}");
                    seen.insert("the finest level".to_owned());
                }
                Err(e) => panic!("seed {seed}: {e}"),
            }
        }
    }
    // Walks of none, one and more steps; no level; one level, not the coarsest; every
    // level; the finest level.
    assert_eq!(seen.len(), 7, "only generated: {seen:#?}");
}

/// A column's value at a row of its own table.
fn value_at(table: &Table, column: usize, row: usize) -> Value {
    match table.column(column) {
        _ if !table.is_valid(column, row) => Value::Null,
        Column::I64(v) => Value::I64(v[row]),
        Column::F64(v) => Value::F64(v[row]),
        Column::Dict(d) => Value::Str(d.values()[d.codes()[row] as usize].clone()),
    }
}

/// Of each pair of neighbouring levels, the two members of `d0` that break the dependency,
/// if some do: the check written again, plainly.
fn breaks(table: &Asterism, levels: &[String]) -> Option<[usize; 2]> {
    let dimension = table.dimension("d0").expect("generated");
    let column = |name: &str| dimension.index_of(&name["d0.".len()..]).expect("a level");
    for pair in levels.windows(2) {
        let (coarser, finer) = (column(&pair[0]), column(&pair[1]));
        let mut above: HashMap<String, (Value, usize)> = HashMap::new();
        for row in 0..dimension.rows() {
            let value = value_at(dimension, finer, row);
            if value == Value::Null {
                continue;
            }
            let coarse = value_at(dimension, coarser, row);
            match above.get(&format!("{value:?}")) {
                Some((seen, first)) if *seen != coarse => return Some([*first, row]),
                Some(_) => {}
                None => {
                    above.insert(format!("{value:?}"), (coarse, row));
                }
            }
        }
    }
    None
}

#[test]
fn a_hierarchy_is_refused_exactly_where_members_break_it() {
    let mut refused = 0;
    for seed in SEEDS {
        let Levels { table, levels, broken, .. } = generate::levels(seed, true);
        let names: Vec<&str> = levels.iter().map(String::as_str).collect();
        let expected = breaks(&table, &levels);
        assert_eq!(broken, expected.is_some(), "seed {seed}: the generator broke it or not");
        match table.with_hierarchy("h", &names) {
            Ok(_) => assert_eq!(expected, None, "seed {seed}: accepted"),
            Err(Error::NotAHierarchy { rows, .. }) => {
                assert_eq!(Some(rows), expected, "seed {seed}: refused");
                refused += 1;
            }
            Err(e) => panic!("seed {seed}: {e}"),
        }
    }
    assert!(refused * 4 >= SEEDS.end as usize, "only {refused} refused");
}

/// The finer result folded into the coarser, through the dependency the check guarantees:
/// counts and sums added, minima and maxima of minima and maxima (Gray et al. 1997, section
/// 5: distributive aggregates). A null group at the finer level may lie under several
/// values above, so its rows are taken from the result grouped by both levels.
#[test]
fn a_finer_result_folds_into_the_coarser_one() {
    fn add(a: &Value, b: &Value, combine: fn(i64, i64) -> i64) -> Value {
        match (a, b) {
            (Value::Null, v) | (v, Value::Null) => v.clone(),
            (Value::I64(a), Value::I64(b)) => Value::I64(combine(*a, *b)),
            _ => unreachable!("integer aggregates"),
        }
    }
    let mut folded = 0;
    for seed in SEEDS {
        let Case { table, query } = Case::hierarchy(seed);
        let levels = table.hierarchy("d0.h").expect("declared").to_vec();
        let dimension = table.dimension("d0").expect("generated");
        let column = |name: &str| dimension.index_of(&name["d0.".len()..]).expect("a level");
        let aggregates = [Aggregate::Count, Aggregate::Sum("measure".into())]
            .into_iter()
            .chain([Aggregate::Min("measure".into()), Aggregate::Max("measure".into())]);
        let aggregates: Vec<Aggregate> = aggregates.collect();
        let run = |keys: &[&String]| {
            let query = Query {
                filter: query.filter.clone(),
                group_by: keys.iter().map(|k| k.to_string()).collect(),
                aggregates: aggregates.clone(),
            };
            match bind(&table, &query) {
                Ok(plan) => Some(Reference.execute(&table, &plan).unwrap().rows()),
                Err(Error::Overflow(_)) => None,
                Err(e) => panic!("seed {seed}: {e}"),
            }
        };
        for pair in levels.windows(2) {
            let (coarser, finer) = (&pair[0], &pair[1]);
            let (Some(expected), Some(fine), Some(both)) =
                (run(&[coarser]), run(&[finer]), run(&[coarser, finer]))
            else {
                continue;
            };
            let mut above = HashMap::new();
            for row in 0..dimension.rows() {
                let value = value_at(dimension, column(finer), row);
                above.insert(format!("{value:?}"), value_at(dimension, column(coarser), row));
            }
            let rows = fine.into_iter().filter(|row| row[0] != Value::Null).map(|row| {
                let coarse = above[&format!("{:?}", row[0])].clone();
                [vec![coarse], row[1..].to_vec()].concat()
            });
            let nulls = both.into_iter().filter(|row| row[1] == Value::Null);
            let nulls = nulls.map(|row| [vec![row[0].clone()], row[2..].to_vec()].concat());
            let mut found: BTreeMap<String, Vec<Value>> = BTreeMap::new();
            for row in rows.chain(nulls) {
                let combines: [fn(i64, i64) -> i64; 4] =
                    [|a, b| a + b, |a, b| a + b, i64::min, i64::max];
                match found.get_mut(&format!("{:?}", row[0])) {
                    None => {
                        found.insert(format!("{:?}", row[0]), row);
                    }
                    Some(sum) => {
                        for (i, combine) in combines.into_iter().enumerate() {
                            sum[i + 1] = add(&sum[i + 1], &row[i + 1], combine);
                        }
                    }
                }
            }
            let expected: BTreeMap<String, Vec<Value>> =
                expected.into_iter().map(|row| (format!("{:?}", row[0]), row)).collect();
            assert_eq!(found, expected, "seed {seed}: {finer} into {coarser}");
            folded += 1;
        }
    }
    assert!(folded >= SEEDS.end as usize, "only {folded} pairs folded");
}

/// A refusal to fold is right only where a group null at a finer level, or members null
/// at a level between, could lie under several values above.
fn assert_refused_for_a_null(found: &Result<equatorium::Execution, Error>, seed: u64) {
    match found {
        Err(Error::Unsupported(why)) if why.contains("null at") => {}
        Err(e) => panic!("seed {seed}: {e}"),
        Ok(_) => {}
    }
}

/// A query grouped by some of the keys of a case's query, or levels above them, folded
/// from the finer result an engine gives in any mode, against `Reference` over the facts.
#[test]
fn folding_agrees_with_reference() {
    let engine = Engine::new().unwrap();
    let mut seen = BTreeSet::new();
    for seed in SEEDS {
        for generate in [Case::star as Generator, Case::star_measures, Case::hierarchy] {
            let Case { table, query } = generate(seed);
            let coarse = generate::coarser(seed, &table, &query);
            let (finer_plan, plan) = match (bind(&table, &query), bind(&table, &coarse)) {
                (Ok(finer_plan), Ok(plan)) => (finer_plan, plan),
                (Err(Error::Overflow(_)), _) => continue,
                (Err(e), _) | (_, Err(e)) => panic!("seed {seed}: {e}"),
            };
            let mode = [Mode::Interpret, Mode::Compile, Mode::Auto][seed as usize % 3];
            let finer = engine.execute(&table, &finer_plan, mode).unwrap();
            let replaced = coarse.group_by.iter().any(|k| !query.group_by.contains(k));
            if replaced {
                seen.insert("a level replaced");
            }
            let folded = engine.fold(&table, &plan, &finer_plan, &finer);
            assert_refused_for_a_null(&folded, seed);
            let Ok(folded) = folded else {
                seen.insert("refused for a null");
                continue;
            };
            let expected = Reference.execute(&table, &plan).unwrap();
            assert_eq!(folded.result, expected, "seed {seed}: {mode:?}\n{coarse:#?}");

            if replaced && folded.result.len() < finer.result.len() {
                seen.insert("a level replaced, groups merged");
            }
            let (fine, coarse) = (&finer.result, &coarse.group_by);
            let kept: Vec<&String> = query.group_by.iter().filter(|k| coarse.contains(k)).collect();
            seen.insert(match coarse.len() {
                0 if fine.n_keys > 0 => "no key kept",
                0 => "no key in either",
                n if n == fine.n_keys => "every key kept",
                _ => "some keys kept",
            });
            if !replaced && coarse.iter().zip(kept).any(|(a, b)| a != b) {
                seen.insert("keys reordered");
            }
            if fine.is_empty() {
                seen.insert("no finer groups");
            }
            if (0..fine.n_keys).any(|k| fine.validity(k).is_some()) {
                seen.insert("a null finer key");
            }
            if (fine.n_keys..fine.columns.len()).any(|c| fine.validity(c).is_some()) {
                seen.insert("a null aggregate");
            }
            if folded.result.len() < fine.len() {
                seen.insert("groups merged");
                if query.aggregates.iter().any(|a| matches!(a, Aggregate::Avg(_))) {
                    seen.insert("an average folded");
                }
            }
            seen.insert(finer.backend);
        }
    }
    let edges = [
        "no key kept",
        "every key kept",
        "no key in either",
        "some keys kept",
        "keys reordered",
        "no finer groups",
        "a null finer key",
        "a null aggregate",
        "groups merged",
        "an average folded",
        "a level replaced",
        "a level replaced, groups merged",
        "refused for a null",
        "vectorised",
        "compiled",
    ];
    for edge in edges {
        assert!(seen.contains(edge), "no case with {edge}");
    }
}

/// From each step of a walk, roll-ups to the top of the hierarchy, each folded from the
/// result before it, the first from the step's own, and each answered by `execute_from`
/// from it too, whichever that chooses: against `Reference` over the facts.
#[test]
fn a_navigated_roll_up_folds() {
    let engine = Engine::new().unwrap();
    let (mut folds, mut refolds, mut refusals) = (0, 0, 0);
    for seed in SEEDS {
        let Case { table, query } = Case::hierarchy(seed);
        for query in generate::walk(seed, &table, query) {
            let mut finer_plan = match bind(&table, &query) {
                Ok(plan) => plan,
                Err(Error::Overflow(_)) => continue,
                Err(e) => panic!("seed {seed}: {e}"),
            };
            let mut finer = engine.execute(&table, &finer_plan, Mode::Auto).unwrap();
            let mut query = query;
            for step in 0.. {
                query = match table.roll_up(&query, "d0.h") {
                    Ok(up) => up,
                    Err(Error::NoLevel(_)) => break,
                    Err(e) => panic!("seed {seed}: {e}"),
                };
                let plan = bind(&table, &query).unwrap();
                let expected = Reference.execute(&table, &plan).unwrap();
                let chosen = engine.execute_from(&table, &plan, Mode::Auto, &finer_plan, &finer);
                assert_eq!(chosen.unwrap().result, expected, "seed {seed}, step {step}, chosen");
                let folded = engine.fold(&table, &plan, &finer_plan, &finer);
                assert_refused_for_a_null(&folded, seed);
                let Ok(folded) = folded else {
                    refusals += 1;
                    break;
                };
                assert_eq!(folded.result, expected, "seed {seed}, step {step}\n{query:#?}");
                folds += 1;
                refolds += usize::from(step > 0);
                (finer_plan, finer) = (plan, folded);
            }
        }
    }
    assert!(folds > refusals && refusals > 0, "{folds} folds, {refusals} refusals");
    assert!(refolds > 0, "no folded result folded again");
}

/// The case's query grouped by each level alone, folded into it grouped by each level
/// above, against `Reference` over the facts.
#[test]
fn every_level_folds_into_every_level_above() {
    let engine = Engine::new().unwrap();
    let mut seen = BTreeSet::new();
    for seed in SEEDS {
        let Case { table, query } = Case::hierarchy(seed);
        let levels = table.hierarchy("d0.h").expect("declared").to_vec();
        for finer in 1..levels.len() {
            let by =
                |level: usize| Query { group_by: vec![levels[level].clone()], ..query.clone() };
            let finer_plan = match bind(&table, &by(finer)) {
                Ok(plan) => plan,
                Err(Error::Overflow(_)) => break,
                Err(e) => panic!("seed {seed}: {e}"),
            };
            let fine = engine.execute(&table, &finer_plan, Mode::Interpret).unwrap();
            for coarser in 0..finer {
                let plan = bind(&table, &by(coarser)).unwrap();
                let folded = engine.fold(&table, &plan, &finer_plan, &fine);
                assert_refused_for_a_null(&folded, seed);
                match folded {
                    Err(Error::Unsupported(why)) if why.contains("members null at") => {
                        seen.insert("refused for a null between");
                    }
                    Err(_) => {
                        seen.insert("refused for a null finer group");
                    }
                    Ok(folded) => {
                        let expected = Reference.execute(&table, &plan).unwrap();
                        assert_eq!(folded.result, expected, "seed {seed}: {finer} into {coarser}");
                        seen.insert(if finer - coarser > 1 {
                            "two levels up or more"
                        } else {
                            "one level up"
                        });
                    }
                }
            }
        }
    }
    for edge in [
        "refused for a null between",
        "refused for a null finer group",
        "two levels up or more",
        "one level up",
    ] {
        assert!(seen.contains(edge), "no case with {edge}");
    }
}

#[test]
fn generated_hierarchies_cover_the_edges() {
    let mut seen = BTreeSet::new();
    for seed in SEEDS {
        let Case { table, query } = Case::hierarchy(seed);
        let levels = table.hierarchy("d0.h").expect("declared");
        let dimension = table.dimension("d0").expect("generated");
        let column = |name: &str| dimension.index_of(&name["d0.".len()..]).expect("a level");
        seen.insert(format!("{} levels", levels.len()));
        if levels.last().is_some_and(|l| l == "d0.key") {
            seen.insert("the key the finest level".to_owned());
        }
        for level in levels {
            seen.insert(format!("{:?} level", dimension.column(column(level)).data_type()));
        }
        if dimension.rows() == 0 || dimension.rows() == 1 && !dimension.is_valid(0, 0) {
            seen.insert("no members".to_owned());
        }
        for pair in levels.windows(2) {
            let (coarser, finer) = (column(&pair[0]), column(&pair[1]));
            let mut under_null = BTreeSet::new();
            for row in 0..dimension.rows() {
                match (dimension.is_valid(finer, row), dimension.is_valid(coarser, row)) {
                    (false, _) => {
                        under_null.insert(format!("{:?}", value_at(dimension, coarser, row)));
                    }
                    (true, false) => {
                        seen.insert("a value under a null".to_owned());
                    }
                    (true, true) => {}
                }
            }
            if under_null.len() > 1 {
                seen.insert("a null under two values".to_owned());
            }
        }
        let keys = &query.group_by;
        if keys.len() > 1 && keys.iter().zip(levels).all(|(k, l)| k == l) {
            seen.insert("a chain of levels grouped".to_owned());
        }
    }
    // One to four levels; the key the finest; integer and string levels; no members; a
    // value under a null; a null under two values; a chain grouped.
    assert_eq!(seen.len(), 11, "only generated: {seen:#?}");
}

fn columns_of(pred: &BoundPred, columns: &mut Vec<usize>) {
    fn expr(node: &BoundExpr, columns: &mut Vec<usize>) {
        match node {
            BoundExpr::ColumnI64(col) | BoundExpr::ColumnF64(col) => columns.push(*col),
            BoundExpr::Arith { left, right, .. } => {
                expr(left, columns);
                expr(right, columns);
            }
            BoundExpr::ToF64(inner) => expr(inner, columns),
            BoundExpr::LiteralI64(_) | BoundExpr::LiteralF64(_) => {}
        }
    }
    match pred {
        BoundPred::CmpI64 { col, .. }
        | BoundPred::CmpF64 { col, .. }
        | BoundPred::CodeEq { col, .. } => columns.push(*col),
        BoundPred::Compare { left, right, .. } => {
            expr(left, columns);
            expr(right, columns);
        }
        BoundPred::And(a, b) | BoundPred::Or(a, b) => {
            columns_of(a, columns);
            columns_of(b, columns);
        }
        BoundPred::Not(a) => columns_of(a, columns),
    }
}

/// `Compiled`'s loops with LLVM making the machine code. Fewer seeds: each case compiles
/// through LLVM afresh, at milliseconds a plan.
#[cfg(feature = "llvm")]
mod llvm {
    use super::{Case, Generator, assert_agrees};
    use equatorium::{
        Aggregate, Asterism, Backend, CmpOp, Column, CompiledLlvm, Engine, Error, Level, Literal,
        Mode, Pred, Query, Reference, Table, bind,
    };

    const SEEDS: std::ops::Range<u64> = 0..300;
    const GENERATORS: [Generator; 13] = [
        Case::from_seed,
        Case::filtered_sum,
        Case::grouped_sum,
        Case::sum_by_strings,
        Case::sum_by_mixed,
        Case::sum_by_integer,
        Case::several_aggregates,
        Case::any_filter,
        Case::expressions,
        Case::measures,
        Case::star_measures,
        Case::star,
        Case::nulls,
    ];

    #[test]
    fn compiled_llvm_o0_agrees_with_reference() {
        for generate in GENERATORS {
            assert_agrees(&CompiledLlvm(Level::O0), generate, SEEDS);
        }
    }

    /// The same translation through other pipelines: fewer seeds suffice.
    #[test]
    fn compiled_llvm_o1_and_o3_agree_with_reference() {
        for generate in GENERATORS {
            assert_agrees(&CompiledLlvm(Level::O1), generate, 0..30);
            assert_agrees(&CompiledLlvm(Level::O3), generate, 0..30);
        }
    }

    #[test]
    fn compiled_llvm_o2_agrees_with_reference() {
        for generate in GENERATORS {
            assert_agrees(&CompiledLlvm(Level::O2), generate, SEEDS);
        }
    }

    /// Every loop promoted on its first run: the tier's code agrees with `Reference`, and
    /// the result names it.
    #[test]
    fn a_tiered_engine_promoting_at_once_agrees_with_reference() {
        let engine = Engine::tiered_after(0.0).unwrap();
        for generate in GENERATORS {
            for seed in 0..100 {
                let Case { table, query } = generate(seed);
                let plan = match bind(&table, &query) {
                    Ok(plan) => plan,
                    Err(Error::Overflow(_)) => continue,
                    Err(e) => panic!("seed {seed}: {e}"),
                };
                let expected = Reference.execute(&table, &plan).unwrap();
                for mode in [Mode::Compile, Mode::Compile, Mode::Auto] {
                    let found = engine.execute(&table, &plan, mode).unwrap();
                    assert!(expected.approx_eq(&found.result, 1e-9), "seed {seed}: {plan:#?}");
                    if mode == Mode::Compile {
                        assert_eq!(found.backend, "compiled-llvm-O2", "seed {seed}");
                    }
                }
            }
        }
    }

    /// A loop runs in Cranelift's code until its runs have paid, then in LLVM's, with the same
    /// result. A tiny factor makes one run enough.
    #[test]
    fn a_loop_is_promoted_once_its_runs_have_paid() {
        let table =
            Asterism::from(Table::new(vec![("v", Column::I64((0..100_000).collect()))]).unwrap());
        let query = Query::new()
            .filter(Pred::cmp("v", CmpOp::Lt, Literal::I64(60_000)))
            .aggregate(Aggregate::Sum("v".into()));
        let plan = bind(&table, &query).unwrap();
        let engine = Engine::tiered_after(1e-9).unwrap();
        let first = engine.execute(&table, &plan, Mode::Compile).unwrap();
        let second = engine.execute(&table, &plan, Mode::Compile).unwrap();
        assert_eq!((first.backend, second.backend), ("compiled", "compiled-llvm-O2"));
        assert_eq!(first.result, second.result);
        // An average of integers without a group-by: LLVM's code ran slower
        // (`saving-by-aggregate`), so its loop is never promoted, however small the factor.
        let average = Query::new().aggregate(Aggregate::Avg("v".into()));
        let plan = bind(&table, &average).unwrap();
        for _ in 0..3 {
            assert_eq!(engine.execute(&table, &plan, Mode::Compile).unwrap().backend, "compiled");
        }
        // A plain engine never promotes.
        let plain = Engine::new().unwrap();
        for _ in 0..3 {
            assert_eq!(plain.execute(&table, &plan, Mode::Compile).unwrap().backend, "compiled");
        }
    }
}
