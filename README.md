# Equatorium

An analytical query engine for studying when to interpret a query and when to
compile it. Cube-style queries run through several backends over one plan.

```rust
let query = Query::new()
    .filter(Pred::cmp("year", CmpOp::Eq, Literal::I64(2025)))
    .group_by("region")
    .aggregate(Aggregate::Sum("units".into()));
let plan = bind(&asterism, &query)?;
let result = Vectorised.execute(&asterism, &plan)?;
```

There are three backends. `Reference` runs a row at a time and is the correctness
oracle. `Vectorised` runs batches of 1024 rows: filters narrow a list of selected
row positions, each selected row gets a group number, then each aggregate loops
over the selected values. Group numbers come from an array when the group-by
columns have few possible combinations, and from a hash table otherwise. Those loops are
kernels behind a C ABI, stated in `src/vectorised/kernels.h`: one function for each type
and operator, chosen from a table once a batch, so that kernels written in another
language can take the place of Rust's. Without a group-by an aggregate's kernel keeps its
state in a register for the batch. `Compiled` generates machine code for each query with
Cranelift: one loop over the rows, with the comparisons and the aggregates built into
the instructions. It covers every plan whose sums, minima, maxima and averages need at
most 64 states: one for each different aggregate, and one counting the values of each
measure that reads columns with nulls. There are two ways to filter. One evaluates the filter without a branch
and then does the same for every row, where one that fails changes nothing. The other
branches, and skips the rest for a row that fails. It is used when a sample shows few
rows passing, or long runs of rows that pass or fail.
A loop in cache can run 4-13% slower from where its first block falls against a 64-byte line,
with the same instructions, so the generated function is moved a few bytes when a
two-instruction block that starts a loop would cross one.
Without a group-by the results stay in registers; where several aggregates are kept,
under a fifth of rows pass, or the plan reads at least 16 MB of one dimension's columns
(its rows times 8 bytes times the columns read), a first loop over each batch collects
the rows that pass, without a branch, and the results are added from those. With a group-by, the columns are read as the
digits of one number: a string as its dictionary code, in base the dictionary size, and an
`i64` as its distance from the column's smallest value, in base the column's range. A
table finds the smallest and largest value of each `i64` column when it is built. An `i64`
whose range does not fit in 64 bits beside the digits before it is a number of its own,
and strings that do not fit start another.

- Keys with at most 4096 possible combinations index an array of groups. There are
  two loops. One updates the array on every row, or, if a sample shows less than 60%
  of rows passing, first collects a batch's rows that pass, as the hash table's loop
  does below (not with more than four states and under a tenth passing). A plan with a
  filter, or with an aggregate besides the count, that reads at least 48 MB of one
  dimension's columns (32 MB without a filter) always collects, and then finds
  the group number of each row collected in a loop of its own, so that updating the
  groups waits on nothing read through the dimension. The other
  keeps the current group in registers until it changes, and is used when a sample of
  the rows shows at most a fifth of neighbours in different groups, as in a sorted
  column.
- Any other key has its groups in a hash table.
  There are again two loops. One looks up the group of each row that passes in generated
  code and updates it in the table; for each batch of rows it first collects those that
  pass, without a branch, as `Vectorised` does. A plan with a filter, or with an
  aggregate besides the count, that reads at least 48 MB of one dimension's columns (32
  MB without a filter) collects, and then reads the key of each row collected in a loop
  of its own, before looking them up. It returns to Rust only
  when the table must grow. The other keeps the current group in registers, and calls a lookup written in
  Rust only for a row that passes the filter and has another key than the last one that
  did. It is
  used when a sample shows at most 12% of such rows, or if rows that fail are skipped,
  at most a fifth among those that pass. Given the number of groups to expect, by the last
  run in `Auto`, or else by the sample where at least 4 rows pass for each group, the
  table starts at a size they fill to an eighth, a quarter from 6 MB, or a half from
  24 MB, and need not grow.

A plan whose aggregates need more than 64 states returns `Error::Unsupported`.

With the `llvm` feature, `CompiledLlvm` runs the same loops with LLVM making the machine
code, at `Level::O0` to `O3`: the finished Cranelift function is written out as LLVM IR
text, then parsed, optimised and compiled by a small C++ library (`src/compiled/llvm.cpp`)
built against LLVM 23. The build finds `llvm-config` from `LLVM_CONFIG`, else on the path,
else where Homebrew puts it. `CompiledLlvm::steps` gives the time spent in each step, and
`Engine::with_llvm` an engine whose every compile goes through LLVM. `Engine::tiered` starts every loop
in Cranelift's code and moves it to LLVM's at O2 once its runs have repaid LLVM's longer
compile: once the time of its runs in generated code, times the share of it LLVM's code
saves, reaches what LLVM's compile takes in a running engine for that kind of loop (2.7, 2.8
and 3.4 ms on the machine it was measured on). The share is the least of the loop's
aggregates', each measured alone: a sum without a group-by 13%, a minimum 2%, and 0 where
LLVM's code gained nothing, such as an average of integers without a group-by, whose loop is
then never promoted. `Engine::tiered_after` scales that figure.

A filter compares numbers computed with `+`, `-`, `*` and `/` from columns and
literals (`Pred::compare`, `Expr`). Division is always in floats, and an integer
meeting a float is converted to one. `bind` rejects integer arithmetic that could
overflow on the table, from the smallest and largest value of each column, so no
backend checks per row; it can reject a query in which no row would overflow.
A plan runs on any table of the same columns, so `Vectorised` and `Compiled` check its
arithmetic against the ranges of the table they run on, once a run, and return
`Error::Overflow` as `bind` would.
`Vectorised` computes each operator over the whole batch, a vector per operator, and
compares the result as it would a column. `Compiled` builds the expression into the
generated loop, every operator on every row; its code depends on the operators, their
types and the columns they read, not on the literals.

A sum, minimum, maximum or average takes an `Expr` too, such as
`Aggregate::Sum(Expr::arith(ArithOp::Mul, Expr::column("price"), Expr::column("units")))`,
labelled `sum(price * units)`; a column name converts into one. Its arithmetic is
typed and proved by `bind` as a filter's is; a sum over its rows is still checked
while running. Its value is null on a row where any column it reads is null.
`Vectorised` computes it over the whole batch, then takes the selected rows. `Compiled`
builds it into the update of the states, once a row however many aggregates take it;
two measures alike but for their literals keep states of their own and share the code.
Where a measure reads columns with nulls, its sums skip a row with any of them null, as
an expression over a null's 0 need not be 0.

All backends give the same result for a plan. A `ResultSet` holds a vector for each
column, one entry per group; a string key holds codes into its table's strings, which it
shares rather than copies, so it outlives the table. `row` and `rows` build cells on
demand. Groups are sorted by the group-by columns, strings in the order of their bytes. A sum of `i64` that overflows on the way is an
error. `Vectorised` and `Compiled` check it row by row unless the table they run on proves it
cannot overflow: the rows times the largest absolute value its measure can take is at most
`i64::MAX`; then they add without a check. Minima and maxima of `f64` ignore NaN, and are infinite for a group of nothing
else.

`Table::from_csv` builds a table from delimited text, for mappings, imports and other
supplements. The grammar is RFC 4180's with any separator in place of its comma (`|`,
`\t`, `||`): a field in quotes may hold the separator and line endings, and `""` inside
it is a quote. The caller's schema picks the fields to load by position, names them and
declares their types, so a code such as `007` stays a string; other fields are skipped.
Whether the first record is a header is the caller's choice per file. `csv_header`
reads a first record's names, from a header file or a data file, so a position can be
found by name in a file with many fields. An empty unquoted field is null and `""` is the empty string. The first
error stops the load and names its physical line and column.

A column may have nulls: `Table::with_nulls` takes, beside each column, which rows have
a value. A comparison that reads a null is unknown, and `And`, `Or` and `Not` follow
three-valued logic; a row passes only if the filter is true. Sums, minima, maxima and
averages skip nulls, and are null for a group with no values; `Count` counts rows. Rows
whose key is null form one group, after every value. NaN is a value, not a null. A
query without a group-by over no rows gives one row, as in SQL: a count of 0, and nulls
for the rest.
On a table with nulls, `Vectorised` and `Compiled` move every `Not` onto the comparisons
first (De Morgan's laws hold in three-valued logic), so that each comparison, negated or
not, passes only rows whose columns have values. An aggregate of a column with nulls
counts the values of each group, to know which are null and what an average divides by.
A null row holds 0, which changes no sum; minima and maxima skip it. A null key reads as
a number no value of its column takes, the one after the largest where there is room, and
sorts after every value. In generated code a column with nulls reads a bit per row, and
whether a column has nulls is part of the code's shape.

A query runs over an `Asterism`: a fact table and the dimension tables its foreign keys
refer to, one level deep (`Asterism::new`; a `Table` alone converts with
`Asterism::from`). A dimension's attribute is named `dimension.attribute`, and is
filtered, grouped and aggregated as a fact column is. A dimension's keys, integers or
strings, must be unique and not null; strings are matched by their text, so the two
dictionaries need not agree. A fact row whose foreign key is null, or names a member the
dimension lacks, keeps its measures, and that dimension's attributes are null for it, so a
total is the same whatever dimension it is grouped by. When an asterism is built, each
fact row's member is found once and kept as a position in the dimension table, and a
missing member's position is a row of nulls added to the dimension. `Reference` matches
keys again for each query, through a map of its own. `Vectorised` copies, for each batch,
each dimension column the plan reads through the positions into a vector of the batch's
length, with its validity, and runs its loops on that. In code that `Compiled`
generates, a dimension's column is read for each row through its position: a load of the
position, then of the value and its validity bit at the member's row. Which columns are
read so is part of the code's shape.

A hierarchy is a chain of a dimension's attributes, coarsest first, declared with
`Asterism::with_hierarchy` and named `dimension.hierarchy`. A dimension may have
several, sharing levels. When it is declared the engine checks that each member with a
value at a level has one value, possibly null, at the level above; a member null at a
level is not constrained above it. Data that breaks this is refused with the two member
rows that disagree. `Asterism::drill_down` and `roll_up` take a query to the query one
level finer or coarser in a named hierarchy. A drill-down adds the level below the finest
one the query groups by and keeps the coarser keys, so regions become regions and cities.
A roll-up turns the finest level into the one above it, or removes it where that one is a
key already or there is none, so a roll-up of a drill-down is the query again. Filters
and aggregates stay. The result is an ordinary group-by, which every backend runs as any
other.

`Engine::fold` computes a query from the result of a finer one in hand, without reading
the fact rows: each aggregate of the groups that share the coarser keys is combined from
theirs, a sum of sums, of counts, a minimum of minima, a maximum of maxima, a null cell
adding nothing. An average is folded from the sum and count of values that each result
of `Vectorised` or `Compiled` keeps for it, and a folded result keeps them too. It
applies where each key of the coarser query is a key of the finer one or a level of a
hierarchy above one, the queries have the same filter, literals included, and the same
aggregates, and the finer result was computed on the same asterism or a clone of it. A
level above is read from the nearest finer level among the keys, through any member with
the group's value there: the check made when the hierarchy was declared makes them all
agree. A group null at that finer level, or whose members are null at a level between,
could lie under several values above, so such a fold is refused. A refused fold is an
unsupported plan, and `Engine::execute` can run the query. Folding is not always
cheaper: in `benches/fold.rs` removing keys beat recomputing in every case timed, but a
fold up a hierarchy lost once the finer groups reached a tenth of the fact rows, and ran
up to 3.6 times slower with as many groups as rows. `Engine::execute_from` takes the
finer result too and chooses: it folds whenever only keys are removed, folds up a
hierarchy only where the finer result has at most one group for every 30 fact rows
(fitted to `benches/fold.rs`), and otherwise, or where a fold is refused, runs the query
in the mode given; the result names which ran.

`Engine` runs a plan in one of three modes. `Mode::Interpret` uses `Vectorised`,
`Mode::Compile` uses `Compiled`, and `Mode::Auto` chooses; the result names the
backend that ran. The engine keeps generated code, which depends on the shape of the
filter, the aggregates, the kinds of the group-by columns and the loop, but not on the
table, the literals or the strings. With 256 of a kind, a new one takes the place of one
chosen at random. An
engine is for one thread. `Auto` interprets until the runs of a query have scanned 100,000 rows.
Then it compiles a query without a group-by if the table has at least 2,000 rows, or
20% of its rows passed in the last run; one with groups in an array if it has at least
10,000 rows, or 1,000 of its rows would pass at the share that passed in the last run;
and one with a hash table if it has at least 20,000 rows and enough rows pass for the
groups the table must hold: 4 for each, or from 100,000 groups 16 for each and 10,000
more. The number of groups is that
of the last run, or before one an estimate from a sample. These limits were fitted to timings like those of
`benches/auto.rs`.
If a query's code has been dropped and compiled again, `Auto` times its runs from then
on, and compiles it only while the loop, with its share of the compiles so far, costs
less than interpreting.
If the environment variable `EQUATORIUM_MODE` is `interpret`, `compile` or `auto`, it
decides the mode of every query; leave it unset for the tests.

`tests/differential/` checks any backend against `Reference` on seeded random
tables and queries. A disagreement prints the seed, the plan and the first
result row that differs.

`benches/backends.rs` times the backends on one fixed query, with a new random
table for every run, and checks that they agree on each. `benches/crossover.rs`
times `Compiled` against `Vectorised` on a filtered sum, ungrouped and grouped by
a string or an integer column, over a range of table sizes, to find the row count at which
compiling pays. Compile time is also measured alone, as is the cost of setting up
the groups and building the result. `benches/grid.rs` compares the two over a grid of table sizes, group-by
columns, possible groups, shares of rows passing and row orders, and prints one line
of comma-separated values per cell. `benches/auto.rs` compares the three modes of an
engine that has its code already, over kinds of key, numbers of aggregates, shares of
rows passing and table sizes, also one line per cell. `benches/stars.rs` compares a
query that reads attributes through a dimension with the same query over those values
stored in the fact table, for dimensions of 1,000 to 30 million members, in each mode
and at two shares of rows passing, and counts how often `Auto` compiled.
`benches/expressions.rs` times a filter against its number of arithmetic nodes, from 0
to 16, interpreted and compiled, with the time to compile; `benches/measures.rs` an
expression in a measure against the same values stored as a column. `benches/cache.rs`
runs a workload of more filter shapes than the code cache holds. `benches/results.rs`
times a query as its number of groups grows to 500,000, building the result included.
`benches/nulls.rs` times a table with none, 1 in 64 or half of its values null.
`benches/fold.rs` times a roll-up folded from a finer result against the same query
recomputed. `benches/llvm.rs` times compiling a loop through Cranelift and through LLVM
at each level, by step; `benches/llvm_run.rs` times the code each makes, warm and on a first
run; `benches/llvm_tier.rs` a tiered engine against a plain one over whole workloads.

```sh
cargo test
cargo bench --bench backends
cargo bench --bench crossover
cargo bench --bench grid
cargo bench --bench auto
cargo bench --bench stars
cargo bench --bench expressions
cargo bench --bench measures
cargo bench --bench cache
cargo bench --bench results
cargo bench --bench nulls
cargo bench --bench fold
cargo bench --features llvm --bench llvm
cargo bench --features llvm --bench llvm_run
cargo bench --features llvm --bench llvm_tier
```
