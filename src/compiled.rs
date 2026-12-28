//! The compiled backend: each query becomes one machine-code loop, with the
//! comparison, the aggregates and the columns of the key fixed in the instructions
//! (Neumann: "Efficiently Compiling Efficient Query Plans for Modern Hardware", VLDB
//! 2011). Without a group-by the results stay in registers from row to row. The groups
//! are in an array that the key indexes, its columns read as the digits of one number, if
//! it can take at most 4096 values; else in a hash table. Where neighbouring
//! rows mostly share a group, another loop keeps the current group in registers too.
//!
//! It covers every plan but those whose aggregates need more than 64 states: one for each
//! different aggregate, and one counting the values of each column with nulls.

mod aggregates;
mod codegen;
mod columns;
mod filter;
mod groups;
mod jit;
mod key;
#[cfg(feature = "llvm")]
mod llvm;
mod probing;
mod row;
mod sample;

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::hash::{BuildHasher, Hash};
use std::time::{Duration, Instant};

use crate::plan::check_ranges;
use crate::{Asterism, Backend, Error, Plan, ResultSet};
use codegen::{Grouping, RegisterLoop};
use groups::{COUNT, FIRST_GROUPS};
use jit::Generator;
use key::{Key, Layout};
use probing::ProbingLoop;
use row::Row;
pub use row::RowShape;

/// The most array entries a query may use, as each query fills them all. A starting
/// point, not tuned: the number up to which `Vectorised` uses an array.
const MAX_ARRAY_ENTRIES: u128 = 4096;

/// Compiles on every call. A plan outside the supported shape is
/// [`Error::Unsupported`]; no other backend runs in its place.
pub struct Compiled;

impl Backend for Compiled {
    fn name(&self) -> &'static str {
        "compiled"
    }

    fn execute(&self, asterism: &Asterism, plan: &Plan) -> Result<ResultSet, Error> {
        Ok(Codes::default().execute(asterism, plan, None)?.0)
    }
}

/// Generated code, kept for later plans that need the same.
#[derive(Default)]
pub struct Codes {
    in_registers: HashMap<(Grouping, Option<Layout>, RowShape), Cached<RegisterLoop>>,
    probing: HashMap<(Layout, RowShape), Cached<ProbingLoop>>,
    /// All the time spent compiling, so that a caller can tell what one call spent on it.
    pub compiling: Duration,
    /// How many codes were dropped to make room, ever.
    pub dropped: u64,
    /// Which compiler makes the machine code.
    generator: Generator,
    /// Which compiler made the code of the last run, and the time spent in it.
    last: Generator,
    generated: Duration,
    /// If the code is promoted to LLVM's once it has run long enough, the factor on LLVM's
    /// compile in the rule (see `Cached::due`).
    #[cfg(feature = "llvm")]
    tiering: Option<f64>,
}

/// A loop in the cache, with its account for promotion to LLVM's code: an LLVM tier after
/// Kohn, Leis, Neumann (ICDE 2018), its numbers from the blocks `llvm-run` and
/// `llvm-tier`.
struct Cached<L> {
    code: L,
    /// The time of its runs in this code, timed only where it may still be promoted.
    spent: Duration,
    /// Not to be promoted: made through LLVM, LLVM failed on it, or no tiering.
    settled: bool,
}

/// A loop that knows the compiler that made it, so that a result names the code that ran.
trait Made {
    fn made_by(&self) -> Generator;
}

impl Made for RegisterLoop {
    fn made_by(&self) -> Generator {
        self.generator
    }
}

impl Made for ProbingLoop {
    fn made_by(&self) -> Generator {
        self.generator
    }
}

impl<L> Cached<L> {
    /// Runs `run` on the code and times it, adding the time to `spent` if it may still be
    /// promoted.
    fn timed<R>(&mut self, run: impl FnOnce(&L) -> R) -> (R, Duration) {
        let start = Instant::now();
        let result = run(&self.code);
        let time = start.elapsed();
        if !self.settled {
            self.spent += time;
        }
        (result, time)
    }

    /// Whether its runs in Cranelift's code have cost what LLVM's compile would (`compile`,
    /// times `factor`), divided by the share of a run LLVM saves (`saving`): a loop that stops
    /// right after promotion loses about `saving` times what it ran, one that keeps going is
    /// promoted after a bounded multiple of the compile.
    #[cfg(feature = "llvm")]
    fn due(&self, factor: f64, Promotion { saving, compile }: Promotion) -> bool {
        !self.settled && self.spent.as_secs_f64() * saving >= factor * compile
    }
}

/// What promotion to LLVM's code is judged by, for a kind of loop.
#[cfg(feature = "llvm")]
#[derive(Clone, Copy)]
struct Promotion {
    /// The share of the time in generated code that LLVM's saves, the same time `spent`
    /// counts: the least found at 1M rows over 10 to 90% passing, rounded down (`proven-sums`,
    /// `tier-after-proven`): without a group-by 0.06 to 0.23 (four aggregates the least, a
    /// sum 0.14 to 0.23), an array 0.11 to 0.20, a hash table 0.02 to 0.06.
    /// Too high promotes early and loses; too low only delays.
    saving: f64,
    /// LLVM's compile at O2 in a running engine, in seconds: the median of 46 promotions in
    /// `llvm-tier` (1.5 to 4.8 ms). Not estimated from Cranelift's compile of the loop, which
    /// varies five-fold with the state of the caches, not with the loop.
    compile: f64,
}

/// `None` is the probing loop, which has a hash table.
#[cfg(feature = "llvm")]
fn promotion(grouping: Option<Grouping>) -> Promotion {
    match grouping {
        Some(Grouping::None) => Promotion { saving: 0.06, compile: 2.7e-3 },
        Some(Grouping::InMemory | Grouping::CurrentInRegisters) => {
            Promotion { saving: 0.11, compile: 2.8e-3 }
        }
        Some(Grouping::HashTable) | None => Promotion { saving: 0.02, compile: 3.4e-3 },
    }
}

/// `Compiled` with LLVM making the machine code, at an optimisation level for both its
/// passes and its code generator. The loops are the same; only the compiler differs.
#[cfg(feature = "llvm")]
pub struct CompiledLlvm(pub Level);

#[cfg(feature = "llvm")]
pub use llvm::{Level, Steps};

#[cfg(feature = "llvm")]
impl CompiledLlvm {
    /// The time this thread has spent compiling through LLVM, by step.
    pub fn steps() -> Steps {
        llvm::steps()
    }
}

#[cfg(feature = "llvm")]
impl Backend for CompiledLlvm {
    fn name(&self) -> &'static str {
        match self.0 {
            Level::O0 => "compiled-llvm-O0",
            Level::O1 => "compiled-llvm-O1",
            Level::O2 => "compiled-llvm-O2",
            Level::O3 => "compiled-llvm-O3",
        }
    }

    fn execute(&self, asterism: &Asterism, plan: &Plan) -> Result<ResultSet, Error> {
        Ok(Codes::through_llvm(self.0).execute(asterism, plan, None)?.0)
    }
}

/// When there is code for this many shapes and another comes, one of them is dropped, for
/// each of the two kinds of loop by itself. Few programs have so many kinds of query, and
/// one that has should not collect code for ever.
const MAX_CODES: usize = 256;

/// Which of the loops to run. Each gives the right result for every plan.
struct Loop {
    /// Whether it branches on the filter and goes on to the next row if one fails. If not
    /// it does the same for every row, and one that fails changes nothing.
    skips: bool,
    /// Whether it keeps the group of the last row in registers until another comes. If
    /// not every row updates its group in the array or hash table. No matter without a
    /// group-by.
    keeps_current: bool,
    /// Whether the loop collects the rows that pass first: without a group-by, or the hash
    /// table's, or the array's that updates it in memory. Not if it keeps the current group
    /// of a key; it then skips no rows.
    split: bool,
    /// Whether such a loop over an array also finds the group numbers of the rows it
    /// collected before it updates their groups.
    numbered: bool,
}

impl Loop {
    fn choose(asterism: &Asterism, plan: &Plan, row: &RowShape, key: Option<&Key>) -> Self {
        // Skipping saves more the more there is to do for a row: a lookup, and an update for
        // each aggregate. The numbers are from timings of 1 to 8 sums. Above a half, where
        // fewer rows fail than pass, nothing was gained.
        let least = match key {
            None => 0.04,
            Some(key) if indexes_array(key) => 0.07,
            Some(_) => 0.25,
        };
        let further_states = row.group_words().saturating_sub(2) as f64;
        let limit = f64::min(least + 0.05 * further_states, 0.5);
        let sample = sample::passing_and_changing(asterism, plan);
        let skips = sample::skipping_pays(sample, limit);
        let keeps_current = match key {
            None => true,
            Some(key) if indexes_array(key) => sample::mostly_stays_in_group(key),
            Some(key) => sample::seldom_switches(asterism, plan, key, skips),
        };
        // Collecting the rows that pass first was faster for a hash table at every share
        // timed but 90%, where it lost at most 1%. For an array it loses above about 60%,
        // where the first loop is most of the work saved, and with many states where few
        // pass, where skipping does better.
        let passing = sample.0;
        // Where a row's group is read through a large dimension, the misses cost more the
        // more of its update waits on them (`inflight-cap`). Finding the group numbers of
        // the rows that pass in a loop of their own, before the update, ran from 48 MB at
        // 0.51 to 0.62 of the time with three states, 0.80 to 0.85 with a sum and 0.91 to
        // 0.99 with a count, at a half and at 90% passing; at a thousand members it lost
        // (`key-copy`).
        // The same for the key of a hash table, its words found apart and hashed in the loop
        // that looks it up: from 48 MB 0.75 to 0.84 of the time with one word, 0.82 to 0.90
        // with two, at a half and at 90% passing; hashing apart as well did worse
        // (`hash-key`, `multiword`). Without a filter, where every row is collected and no
        // offsets are written, from 32 MB 0.64 to 0.90 of the time with a sum and 0.38 to
        // 0.86 with three states; with only a count it lost at 32 MB (`nofilter`, `nd`).
        // With three words or four it lost from 10M (`wide`), until each loop loaded its own
        // values at its start: then 0.85 to 0.93 of the time at 10M and 30M (`fresh`).
        let bytes = read_through_one_dimension(asterism, plan);
        let numbered = key.is_some()
            && match plan.filter {
                Some(_) => bytes >= 48_000_000,
                None => row.group_words() > 1 && bytes >= 32_000_000,
            };
        let split = match key {
            // Without a group-by one sum gains only where few pass; more states at every
            // share timed, as a masked update of each costs more than a pass collecting rows.
            // Reading through a dimension past the second level of cache, the pass collecting
            // rows reads it faster: from 16 MB 0.78 to 0.63 of the time at half passing, 0.89
            // to 0.74 at 90%; at 12 MB it lost at 90% (`bounded-gather`, `threshold-8mb`).
            None => {
                plan.filter.is_some()
                    && (row.group_words() > 2 || passing < 0.2 || bytes >= 16_000_000)
            }
            Some(key) if indexes_array(key) => {
                passing < 0.6 && !(row.group_words() > 5 && passing < 0.1) || numbered
            }
            // Without a filter there is nothing to leave out, only offsets to copy.
            Some(_) => plan.filter.is_some() || numbered,
        };
        Self { skips, keeps_current, split, numbered }
    }
}

impl Codes {
    #[cfg(feature = "llvm")]
    pub(crate) fn through_llvm(level: Level) -> Self {
        Self { generator: Generator::Llvm(level), ..Self::default() }
    }

    /// Code made by Cranelift, each loop promoted to LLVM's at O2 once it has run long
    /// enough, by `Cached::due` with LLVM's compile scaled by `factor` (1 as measured, 0 to
    /// promote at once).
    #[cfg(feature = "llvm")]
    pub(crate) fn tiered(factor: f64) -> Self {
        Self { tiering: Some(factor), ..Self::default() }
    }

    /// The time the last run spent in generated code.
    pub(crate) fn generated(&self) -> Duration {
        self.generated
    }

    /// The name of the backend whose code ran last.
    pub(crate) fn backend(&self) -> &'static str {
        match self.last {
            Generator::Cranelift => Compiled.name(),
            #[cfg(feature = "llvm")]
            Generator::Llvm(level) => CompiledLlvm(level).name(),
        }
    }

    /// Compiles only what is not there yet. Also returns how many rows passed the filter.
    /// `groups`, if known, is how many groups to expect.
    pub fn execute(
        &mut self,
        asterism: &Asterism,
        plan: &Plan,
        groups: Option<usize>,
    ) -> Result<(ResultSet, usize), Error> {
        self.execute_with(asterism, plan, None, groups)
    }

    fn execute_with(
        &mut self,
        asterism: &Asterism,
        plan: &Plan,
        forced: Option<Loop>,
        expected: Option<usize>,
    ) -> Result<(ResultSet, usize), Error> {
        // The generated arithmetic wraps: `bind`'s proof that none overflows must hold here.
        check_ranges(plan, asterism)?;
        let mut row = supported(plan, asterism)?;
        let key = (!plan.keys.is_empty()).then(|| Key::new(asterism, &plan.keys));
        let choose = || Loop::choose(asterism, plan, &row.shape, key.as_ref());
        let Loop { skips, keeps_current, split, numbered } = forced.unwrap_or_else(choose);
        // Only a loop without a group-by or one that looks up every row's group collects
        // rows first, and then it has no rows to skip.
        let split = split && (key.is_none() || !keeps_current);
        row.shape.skips = skips && !split;
        row.shape.split = split;
        row.shape.numbered = split && key.is_some() && numbered;
        let group_words = row.shape.group_words();
        // The key columns, and the count and states, of each group with a row that
        // passed.
        let (mut keys, mut groups) = (vec![], vec![]);
        let finished = match &key {
            None => {
                let code = self.in_registers(Grouping::None, None, &row.shape)?;
                let found;
                (found, self.generated) = code.timed(|code| code.run(asterism, &row, None));
                found.map(|group| {
                    if group[COUNT] != 0 {
                        groups = group;
                    }
                })
            }
            Some(key) if indexes_array(key) => {
                let grouping =
                    if keeps_current { Grouping::CurrentInRegisters } else { Grouping::InMemory };
                let code = self.in_registers(grouping, Some(key.layout()), &row.shape)?;
                let found;
                (found, self.generated) = code.timed(|code| code.run(asterism, &row, Some(key)));
                found.map(|entries| {
                    keys.reserve(entries.len() / group_words * plan.keys.len());
                    groups.reserve(entries.len());
                    let entries = (0..).zip(entries.chunks_exact(group_words));
                    for (number, group) in entries.filter(|(_, group)| group[COUNT] != 0) {
                        key.push_columns(&[number], &mut keys);
                        groups.extend_from_slice(group);
                    }
                })
            }
            Some(key) => {
                // Without a last run, the groups the sample suggests, if the loop looks up
                // every row that passes and at least 4 pass for each: a table filled thinly
                // costs more to clear than it saves where few do. None where it cannot tell,
                // and no estimate where too few rows pass to fill the first table.
                let expected = expected.or_else(|| {
                    let passing =
                        sample::passing_and_changing(asterism, plan).0 * asterism.rows() as f64;
                    if keeps_current || passing < 4.0 * FIRST_GROUPS as f64 {
                        return None;
                    }
                    let groups = sample::groups(key);
                    (passing >= 4.0 * groups && groups.is_finite()).then(|| groups.ceil() as usize)
                });
                let found;
                (found, self.generated) = if keeps_current {
                    let layout = Some(key.layout());
                    let code = self.in_registers(Grouping::HashTable, layout, &row.shape)?;
                    code.timed(|code| code.run_hashed(asterism, &row, key, expected))
                } else {
                    let code = self.probing(key.layout(), &row.shape)?;
                    code.timed(|code| code.run(asterism, &row, key, expected))
                };
                found.map(|found| {
                    for (group, words) in found.passed() {
                        key.push_columns(words, &mut keys);
                        groups.extend_from_slice(group);
                    }
                })
            }
        };
        finished.map_err(|state| Error::Overflow(row.label_of(plan, state).to_owned()))?;
        let count = groups.len() / group_words;
        let passed = groups.chunks_exact(group_words).map(|group| group[COUNT] as usize).sum();
        let columns: Vec<_> =
            plan.keys.iter().map(|&col| (asterism.column(col), asterism.null_key(col))).collect();
        let result = ResultSet::from_groups(&columns, plan, count, &keys, |group| {
            row.results(&groups[group * group_words..][..group_words])
        });
        Ok((result, passed))
    }

    fn in_registers(
        &mut self,
        grouping: Grouping,
        layout: Option<Layout>,
        row: &RowShape,
    ) -> Result<&mut Cached<RegisterLoop>, Error> {
        let shape = (grouping, layout, row.clone());
        let (generator, settled) = (self.generator, self.settled());
        let compile = |shape: &(Grouping, Option<Layout>, RowShape), generator| {
            RegisterLoop::compile(shape.0, shape.1.clone(), shape.2.clone(), generator)
        };
        let room = (&mut self.compiling, &mut self.dropped);
        let code = get_or_compile(&mut self.in_registers, shape.clone(), room, settled, |s| {
            compile(s, generator)
        })?;
        #[cfg(feature = "llvm")]
        if let Some(factor) = self.tiering
            && code.due(factor, promotion(Some(grouping)))
        {
            promote(code, &mut self.compiling, |generator| compile(&shape, generator));
        }
        self.last = code.code.made_by();
        Ok(code)
    }

    fn probing(
        &mut self,
        layout: Layout,
        row: &RowShape,
    ) -> Result<&mut Cached<ProbingLoop>, Error> {
        let shape = (layout, row.clone());
        let (generator, settled) = (self.generator, self.settled());
        let compile = |shape: &(Layout, RowShape), generator| {
            ProbingLoop::compile(shape.0.clone(), shape.1.clone(), generator)
        };
        let room = (&mut self.compiling, &mut self.dropped);
        let code = get_or_compile(&mut self.probing, shape.clone(), room, settled, |s| {
            compile(s, generator)
        })?;
        #[cfg(feature = "llvm")]
        if let Some(factor) = self.tiering
            && code.due(factor, promotion(None))
        {
            promote(code, &mut self.compiling, |generator| compile(&shape, generator));
        }
        self.last = code.code.made_by();
        Ok(code)
    }

    /// Whether new code is never to be promoted.
    fn settled(&self) -> bool {
        #[cfg(feature = "llvm")]
        return self.tiering.is_none();
        #[cfg(not(feature = "llvm"))]
        true
    }
}

/// Replaces the code with LLVM's at O2. If LLVM fails on it, Cranelift's stays: the result
/// names the code that ran, so nothing is hidden.
#[cfg(feature = "llvm")]
fn promote<L>(
    code: &mut Cached<L>,
    compiling: &mut Duration,
    compile: impl FnOnce(Generator) -> Result<L, Error>,
) {
    let start = Instant::now();
    if let Ok(llvm) = compile(Generator::Llvm(Level::O2)) {
        code.code = llvm;
    }
    *compiling += start.elapsed();
    code.settled = true;
}

/// The most bytes a plan reads through any one dimension: the rows of its table, times 8,
/// times how many of its columns the plan reads.
fn read_through_one_dimension(asterism: &Asterism, plan: &Plan) -> usize {
    let mut bytes = HashMap::new();
    for col in asterism.read_through_keys(plan) {
        let (table, _) = asterism.table(col);
        *bytes.entry(asterism.source(col).0).or_insert(0) += table.rows() * size_of::<i64>();
    }
    bytes.into_values().max().unwrap_or(0)
}

/// Adds the time spent making room and compiling to `compiling`, and to `dropped` a code
/// dropped to make room. A shape already there costs one lookup and no clock.
fn get_or_compile<'a, K: Eq + Hash, V: Made>(
    codes: &'a mut HashMap<K, Cached<V>>,
    shape: K,
    (compiling, dropped): (&mut Duration, &mut u64),
    settled: bool,
    compile: impl FnOnce(&K) -> Result<V, Error>,
) -> Result<&'a mut Cached<V>, Error> {
    let making_room = codes.len() >= MAX_CODES && !codes.contains_key(&shape);
    let start = making_room.then(Instant::now);
    if making_room {
        // One goes, at a place the new shape decides: a workload of more shapes than fit,
        // taken in turn, keeps some of its code in place of none (`code-cache-shapes`).
        let place = codes.hasher().hash_one(&shape) as usize % codes.len();
        let mut at = 0;
        codes.retain(|_, _| {
            at += 1;
            at - 1 != place
        });
        *dropped += 1;
    }
    Ok(match codes.entry(shape) {
        Entry::Occupied(code) => code.into_mut(),
        Entry::Vacant(place) => {
            let start = start.unwrap_or_else(Instant::now);
            let code = compile(place.key())?;
            *compiling += start.elapsed();
            let settled = settled || code.made_by() != Generator::Cranelift;
            place.insert(Cached { code, spent: Duration::ZERO, settled })
        }
    })
}

/// This backend covers every plan whose aggregates need at most 64 states: one for each
/// different aggregate, counts aside, and one counting the values of each measure that
/// reads columns with nulls.
pub fn supported(plan: &Plan, asterism: &Asterism) -> Result<Row, Error> {
    Row::of(plan, asterism).ok_or_else(|| unsupported("the aggregates need over 64 states"))
}

/// Whether the generated loop is likely to beat `Vectorised` once it has been compiled,
/// for a plan that [`supported`] accepts. `groups` is how many an earlier run found, if
/// there was one. Else it is estimated.
/// `passing` is the share of rows that passed in an earlier interpreted run, if any.
///
/// Per row it nearly always does. What can cost more is what it starts with: filling an
/// array, or adding each group to the hash table, which rows that pass must earn back.
/// The numbers were fitted to timings like those of `benches/auto.rs`. On a small table
/// the loop pays only if many rows pass; sampling to find out cost more than it saved, so
/// that is judged from an earlier run or not at all.
pub fn beats_interpreting(
    asterism: &Asterism,
    plan: &Plan,
    groups: Option<usize>,
    passing: Option<f64>,
) -> bool {
    let rows = asterism.rows();
    if plan.keys.is_empty() {
        // Interpreting costs less the fewer rows pass, the loop the same for every row.
        return rows >= 2_000 || passing.is_some_and(|share| share >= 0.2);
    }
    let key = Key::new(asterism, &plan.keys);
    if indexes_array(&key) {
        return rows >= 10_000 || passing.is_some_and(|share| share * rows as f64 >= 1_000.0);
    }
    if rows < 20_000 {
        return false;
    }
    let groups = groups.map_or_else(|| sample::groups(&key), |groups| groups as f64);
    // Each group costs the generated loop more to add than it costs `Vectorised`, and
    // more again where its table is too large for the caches.
    let (rows_for_each, base) = if groups < 100_000.0 { (4.0, 0.0) } else { (16.0, 10_000.0) };
    sample::passing_and_changing(asterism, plan).0 * rows as f64 >= rows_for_each * groups + base
}

fn indexes_array(key: &Key) -> bool {
    key.combinations().is_some_and(|n| n <= MAX_ARRAY_ENTRIES)
}

fn unsupported(what: &str) -> Error {
    Error::Unsupported(format!("compiled backend: {what}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Aggregate, ArithOp, Asterism, CmpOp, Column, DictColumn, Expr, Literal, Pred, Query,
        Reference, Table, bind,
    };

    /// With more shapes than fit, taken in turn, some code stays: all of it was dropped
    /// before, so every query compiled again (`code-cache-shapes`).
    #[test]
    fn a_full_cache_keeps_some_code() {
        let table = Table::new(vec![("a", Column::I64((0..100).map(|row| row % 9).collect()))]);
        let table = Asterism::from(table.unwrap());
        let ops = [ArithOp::Add, ArithOp::Sub, ArithOp::Mul, ArithOp::Div];
        // 300 shapes: chains of five operators on one column, which no renaming can make
        // the same.
        let plans: Vec<Plan> = (0..300)
            .map(|i| {
                let chain = (0..5).fold(Expr::column("a"), |chain, node| {
                    Expr::arith(ops[i / 4_usize.pow(node) % 4], chain, Expr::column("a"))
                });
                let zero = Expr::Literal(Literal::I64(0));
                let query = Query::new().filter(Pred::compare(chain, CmpOp::Gt, zero));
                bind(&table, &query.aggregate(Aggregate::Count)).unwrap()
            })
            .collect();
        let mut codes = Codes::default();
        // How many of the plans compiled their code.
        let count = |codes: &mut Codes| {
            plans
                .iter()
                .filter(|plan| {
                    let before = codes.compiling;
                    codes.execute(&table, plan, None).unwrap();
                    codes.compiling > before
                })
                .count()
        };
        assert_eq!(count(&mut codes), 300);
        let again = count(&mut codes);
        assert!(again < 300, "every shape compiled again");
        assert!(again >= 300 - MAX_CODES, "{again}");
    }

    /// A hash table sized for the groups expected gives what one grown from the first size
    /// gives, whether the guess is far too low or far too high.
    #[test]
    fn a_table_sized_for_the_wrong_number_of_groups_still_groups() {
        let rows = 5000;
        let table = Asterism::from(
            Table::new(vec![
                ("k", Column::I64((0..rows).map(|row| row * 7919 % 3001 * 1_000_003).collect())),
                ("x", Column::I64((0..rows).collect())),
            ])
            .unwrap(),
        );
        let query = Query::new()
            .filter(Pred::cmp("x", CmpOp::Ge, Literal::I64(100)))
            .group_by("k")
            .aggregate(Aggregate::Sum("x".into()));
        let plan = bind(&table, &query).unwrap();
        let expected = Reference.execute(&table, &plan).unwrap();
        // 300 fits a table larger than the first, which must then grow.
        for groups in [None, Some(0), Some(300), Some(3001), Some(1 << 16)] {
            let (found, passed) = Codes::default().execute(&table, &plan, groups).unwrap();
            assert_eq!(found, expected, "{groups:?}");
            assert_eq!(passed, rows as usize - 100, "{groups:?}");
        }
    }

    /// The samples count changes of key a column at a time, 64 neighbours a step. A wrong
    /// count only changes which loop runs, which no result shows.
    #[test]
    fn key_changes_are_counted_as_rows_differ() {
        let rows = 300;
        let strings = (0..rows).map(|row| ["a", "b", "c"][row / 7 % 3]);
        let table = Table::new(vec![
            ("s", Column::Dict(DictColumn::from_strs(strings).unwrap())),
            ("i", Column::I64((0..rows as i64).map(|row| row / 5 % 4).collect())),
            ("wide", Column::I64((0..rows as i64).map(|row| (row / 3 % 2) << 40).collect())),
        ])
        .unwrap();
        let table = Asterism::from(table);
        for columns in [&[0][..], &[1], &[0, 1], &[2], &[0, 2]] {
            let key = Key::new(&table, columns);
            for range in [0..rows, 0..65, 0..66, 64..200, 5..6, 7..7, 1..129] {
                let one_by_one = (range.start + 1..range.end).filter(|&r| key.differs(r, r - 1));
                assert_eq!(key.changes(range.clone()), one_by_one.count(), "{columns:?} {range:?}");
            }
        }
    }

    /// The sample of the filter evaluates it a run of rows at a time, as bits.
    #[test]
    fn passing_bits_are_passes_row_by_row() {
        let rows = 200;
        let table = Asterism::from(
            Table::new(vec![
                ("i", Column::I64((0..rows as i64).map(|row| row * 37 % 11).collect())),
                ("f", Column::F64((0..rows).map(|row| (row % 13) as f64 / 2.0).collect())),
                (
                    "s",
                    Column::Dict(
                        DictColumn::from_strs((0..rows).map(|row| ["a", "b", "c"][row % 3]))
                            .unwrap(),
                    ),
                ),
            ])
            .unwrap(),
        );
        let cmp = Pred::cmp;
        let both = |a, b| Pred::And(Box::new(a), Box::new(b));
        let either = |a, b| Pred::Or(Box::new(a), Box::new(b));
        let filters = [
            cmp("i", CmpOp::Lt, Literal::I64(5)),
            cmp("f", CmpOp::Ge, Literal::F64(3.0)),
            cmp("s", CmpOp::Eq, Literal::Str("b".into())),
            cmp("s", CmpOp::Ne, Literal::Str("missing".into())),
            both(
                cmp("i", CmpOp::Ne, Literal::I64(3)),
                cmp("s", CmpOp::Eq, Literal::Str("a".into())),
            ),
            Pred::Not(Box::new(either(
                cmp("i", CmpOp::Eq, Literal::I64(3)),
                cmp("f", CmpOp::Lt, Literal::F64(1.0)),
            ))),
            // A computed number against a literal, a column, and another computed one.
            Pred::compare(
                Expr::arith(ArithOp::Mul, Expr::column("i"), Expr::column("i")),
                CmpOp::Gt,
                Expr::Literal(Literal::I64(30)),
            ),
            Pred::compare(
                Expr::arith(ArithOp::Div, Expr::column("i"), Expr::Literal(Literal::I64(2))),
                CmpOp::Le,
                Expr::column("f"),
            ),
            both(
                cmp("s", CmpOp::Ne, Literal::Str("a".into())),
                Pred::compare(
                    Expr::arith(ArithOp::Sub, Expr::column("i"), Expr::column("f")),
                    CmpOp::Ne,
                    Expr::arith(ArithOp::Add, Expr::column("f"), Expr::Literal(Literal::F64(1.0))),
                ),
            ),
        ];
        for filter in filters {
            let query = Query::new().filter(filter).aggregate(Aggregate::Count);
            let plan = bind(&table, &query).unwrap();
            // `passes` of an expression is `passing_bits` of one row, so also against the oracle.
            let all_bits = (0..rows).step_by(64).map(|start| {
                let bits =
                    filter::passing_bits(&table, plan.filter.as_ref(), start..rows.min(start + 64));
                i64::from(bits.count_ones())
            });
            let counted = Reference.execute(&table, &plan).unwrap().rows();
            assert_eq!(counted, [vec![crate::Value::I64(all_bits.sum())]], "{query:?}");
            for range in [0..1, 0..64, 5..21, 136..200, 199..200] {
                let bits = filter::passing_bits(&table, plan.filter.as_ref(), range.clone());
                for (i, row) in range.clone().enumerate() {
                    let expected = filter::passes(&table, plan.filter.as_ref(), row);
                    assert_eq!(bits >> i & 1 == 1, expected, "{range:?} row {row}");
                }
                let beyond = bits.checked_shr(range.len() as u32).unwrap_or(0);
                assert_eq!(beyond, 0, "{range:?}");
            }
        }
    }

    /// Which loop runs depends on a sample, so the tests of the public interface cannot
    /// tell whether they reach all of them. A query of each kind, through every loop.
    #[test]
    fn every_loop_agrees_with_reference() {
        let rows = 3000;
        // Scattered, with runs, and a key of zeros.
        let scattered =
            |n: i64| Column::I64((0..rows).map(|row| row * row * 7 % 1009 % n).collect());
        let strings = |n: i64| {
            let names = (0..rows).map(|row| format!("{:03}", (row / 5 + row % 3) % n));
            Column::Dict(DictColumn::from_strs(names).unwrap())
        };
        let floats = (0..rows).map(|row| if row % 50 == 7 { f64::NAN } else { row as f64 / 8.0 });
        let columns = vec![
            ("filter", scattered(100)),
            ("x", scattered(1000)),
            ("y", Column::F64(floats.collect())),
            // Sums of these depend on the order of adding.
            ("z", Column::F64((0..rows).map(|row| 1.0 / (row + 1) as f64).collect())),
            // Overflows in some groups, in the second of two rows that pass.
            ("large", Column::I64((0..rows).map(|row| i64::MAX / 2 + row).collect())),
            ("integer", scattered(700)),
            ("other", scattered(3)),
            ("string", strings(40)),
            ("many", strings(900)),
            // Over nearly all of `i64`, so a word of its own beside other columns.
            (
                "wide",
                Column::I64(
                    (0..rows)
                        .map(|row| (row % 300).wrapping_mul(0x9E37_79B9_7F4A_7C15_u64 as i64))
                        .collect(),
                ),
            ),
            // The same in the dimension, so a key of three words reads two through it.
            (
                "spread",
                Column::I64(
                    (0..rows)
                        .map(|row| (row % 7).wrapping_mul(0x94D0_49BB_1331_11EB_u64 as i64))
                        .collect(),
                ),
            ),
        ];
        // The same with nulls in every column: scattered, in runs, or all but a few rows.
        let with_nulls = columns.iter().cloned().enumerate().map(|(i, (name, column))| {
            let valid = (0..rows).map(|row| match i % 3 {
                0 => (row * (i as i64 + 3)) % 7 != 0,
                1 => row / 40 % 3 != 1,
                _ => row % 97 == 5,
            });
            (name, column, Some(valid.collect()))
        });
        // The same columns, but for `filter`, `large` and `wide`, in a dimension of a member
        // per fact row, in another order, and named `d.` and their name. One member in 97 is
        // left out, so its fact row reads the row of nulls, and `x` has nulls of its own.
        let in_fact = |name: &str| ["filter", "large", "wide"].contains(&name);
        let member = |row: i64| row * 1999 % rows;
        let (fact, dimension): (Vec<_>, Vec<_>) =
            columns.iter().cloned().partition(|(name, _)| in_fact(name));
        let mut fact = fact;
        fact.push(("member", Column::I64((0..rows).map(member).collect())));
        // Row `member(row)` of the dimension holds what fact row `row` held.
        let mut order = vec![0; rows as usize];
        (0..rows).for_each(|row| order[member(row) as usize] = row as usize);
        let reorder = |column: Column| match column {
            Column::I64(v) => Column::I64(order.iter().map(|&row| v[row]).collect()),
            Column::F64(v) => Column::F64(order.iter().map(|&row| v[row]).collect()),
            Column::Dict(d) => {
                Column::Dict(d.sharing(order.iter().map(|&row| d.codes()[row]).collect()))
            }
        };
        let kept: Vec<usize> = (0..rows as usize).filter(|id| id % 97 != 3).collect();
        let keep = |column: Column| match column {
            Column::I64(v) => Column::I64(kept.iter().map(|&row| v[row]).collect()),
            Column::F64(v) => Column::F64(kept.iter().map(|&row| v[row]).collect()),
            Column::Dict(d) => {
                Column::Dict(d.sharing(kept.iter().map(|&row| d.codes()[row]).collect()))
            }
        };
        let mut dimension: Vec<_> = (dimension.into_iter())
            .map(|(name, column)| {
                let valid = (name == "x").then(|| kept.iter().map(|row| row % 11 != 0).collect());
                (name, keep(reorder(column)), valid)
            })
            .collect();
        dimension.push(("id", keep(Column::I64((0..rows).collect())), None));
        let star = Asterism::new(
            Table::new(fact).unwrap(),
            vec![("d", Table::with_nulls(dimension).unwrap(), "id", "member")],
        )
        .unwrap();
        let tables = [
            (Asterism::from(Table::new(columns.clone()).unwrap()), false),
            (Asterism::from(Table::with_nulls(with_nulls.collect()).unwrap()), false),
            (star, true),
        ];
        let keys: [&[&str]; 10] = [
            &[],
            &["string"],
            &["string", "many"],
            &["integer"],
            &["integer", "other"],
            &["many", "other", "string"],
            &["integer", "other", "filter"],
            &["wide"],
            &["string", "wide", "many"],
            &["wide", "spread", "many"],
        ];
        // The filters and aggregates, with their columns named by `name`.
        let parts = |name: &dyn Fn(&str) -> String| {
            let below = |limit| Some(Pred::cmp(&name("filter"), CmpOp::Lt, Literal::I64(limit)));
            let column = |c: &str| Expr::column(&name(c));
            let number = |v| Expr::Literal(Literal::F64(v));
            let tripled =
                Expr::arith(ArithOp::Mul, column("filter"), Expr::Literal(Literal::I64(3)));
            let integers = Expr::arith(ArithOp::Sub, tripled, column("x"));
            let halved = Expr::arith(ArithOp::Div, column("y"), number(2.0));
            let floats = Expr::arith(ArithOp::Add, halved, column("x"));
            let filters = [
                None,
                below(0),
                below(3),
                below(50),
                below(100),
                Some(Pred::compare(integers, CmpOp::Lt, Expr::Literal(Literal::I64(150)))),
                // With NaN in `y`.
                Some(Pred::compare(floats.clone(), CmpOp::Gt, number(400.5))),
                // Pushed down onto the comparisons where there are nulls.
                Some(Pred::Not(Box::new(Pred::Or(
                    Box::new(Pred::cmp(&name("filter"), CmpOp::Lt, Literal::I64(50))),
                    Box::new(Pred::compare(floats, CmpOp::Lt, number(200.0))),
                )))),
            ];
            let (sum, min, max, avg) = (
                |c: &str| Aggregate::Sum(name(c).into()),
                |c: &str| Aggregate::Min(name(c).into()),
                |c: &str| Aggregate::Max(name(c).into()),
                |c: &str| Aggregate::Avg(name(c).into()),
            );
            let aggregates: [Vec<Aggregate>; 5] = [
                vec![],
                vec![sum("x")],
                vec![Aggregate::Count, min("x"), max("y"), avg("x"), min("y")],
                vec![sum("z"), avg("z"), sum("x")],
                vec![sum("x"), sum("large")],
            ];
            (filters, aggregates)
        };
        let mut codes = Codes::default();
        for ((table, star), key) in tables.iter().flat_map(|table| keys.map(|key| (table, key))) {
            let name = |c: &str| if *star && !in_fact(c) { format!("d.{c}") } else { c.to_owned() };
            let (filters, aggregates) = parts(&name);
            for filter in &filters {
                for aggregates in &aggregates {
                    let mut query = Query::new();
                    if let Some(pred) = filter {
                        query = query.filter(pred.clone());
                    }
                    query = key.iter().fold(query, |query, c| query.group_by(&name(c)));
                    query = aggregates.iter().cloned().fold(query, Query::aggregate);
                    let plan = bind(table, &query).unwrap();
                    let expected = Reference.execute(table, &plan);
                    let loops = [
                        (false, false, false, false),
                        (false, true, false, false),
                        (true, false, false, false),
                        (true, true, false, false),
                        (false, false, true, false),
                        (false, false, true, true),
                    ];
                    for (skips, keeps_current, split, numbered) in loops {
                        // Without a filter there is nothing to skip.
                        let skips = skips && filter.is_some();
                        let forced = Some(Loop { skips, keeps_current, split, numbered });
                        let found =
                            codes.execute_with(table, &plan, forced, None).map(|found| found.0);
                        let agrees = match (&found, &expected) {
                            (Ok(found), Ok(expected)) => found.approx_eq(expected, 0.0),
                            (found, expected) => found == expected,
                        };
                        let form = format!(
                            "skips {skips}, keeps {keeps_current}, split {split}, numbered {numbered}"
                        );
                        let nulls = table.any_nulls();
                        assert!(agrees, "{form}, nulls {nulls}: {query:?}");
                    }
                }
            }
        }
    }
}
