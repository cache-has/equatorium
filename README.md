# Equatorium

An analytical query engine for studying when to interpret a query and when to
compile it. Cube-style queries run through several backends over one plan.

```rust
let query = Query::new()
    .filter(Pred::cmp("year", CmpOp::Eq, Literal::I64(2025)))
    .group_by("region")
    .aggregate(Aggregate::Sum("units".into()));
let plan = bind(&table, &query)?;
let result = Reference.execute(&table, &plan)?;
```

Today there is one backend, `Reference`, which is the correctness oracle. A
vectorised interpreter and a compiled backend come next.

`tests/differential/` checks any backend against `Reference` on seeded random
tables and queries. A disagreement prints the seed, the plan and the first
result row that differs.

```sh
cargo test
```
