//! Runs a backend and `Reference` on the same generated case and describes the
//! first difference.

use std::panic::{AssertUnwindSafe, catch_unwind};

use equatorium::{Backend, Reference, ResultSet, bind};

use crate::generate::Case;

const REL_TOL: f64 = 1e-9;

/// `Err` describes the disagreement and names the seed that reproduces it.
pub fn check(backend: &dyn Backend, seed: u64) -> Result<(), String> {
    let Case { table, query } = Case::from_seed(seed);
    let plan = bind(&table, &query)
        .unwrap_or_else(|e| panic!("seed {seed}: generated query does not bind: {e}\n{query:#?}"));
    let expected = Reference
        .execute(&table, &plan)
        .unwrap_or_else(|e| panic!("seed {seed}: reference failed: {e}\n{query:#?}"));

    // A kernel that indexes out of bounds must still report its seed.
    let difference = match catch_unwind(AssertUnwindSafe(|| backend.execute(&table, &plan))) {
        Ok(Ok(found)) if expected.approx_eq(&found, REL_TOL) => return Ok(()),
        Ok(Ok(found)) => first_difference(&expected, &found),
        Ok(Err(e)) => format!("returned an error: {e}"),
        Err(_) => "panicked".to_owned(),
    };
    Err(format!(
        "backend `{}` disagrees with reference\nseed: {seed}\ntable rows: {}\n{difference}\nplan: {plan:#?}",
        backend.name(),
        table.rows(),
    ))
}

pub fn assert_agrees(backend: &dyn Backend, seeds: std::ops::Range<u64>) {
    for seed in seeds {
        if let Err(report) = check(backend, seed) {
            panic!("{report}");
        }
    }
}

fn first_difference(expected: &ResultSet, found: &ResultSet) -> String {
    if (&expected.columns, expected.n_keys) != (&found.columns, found.n_keys) {
        return format!(
            "expected columns {:?} with {} keys\n   found columns {:?} with {} keys",
            expected.columns, expected.n_keys, found.columns, found.n_keys
        );
    }
    // One-row result sets, so that "different" means what `approx_eq` says.
    let row = |set: &ResultSet, i: usize| ResultSet {
        columns: set.columns.clone(),
        n_keys: set.n_keys,
        rows: set.rows.get(i).cloned().into_iter().collect(),
    };
    let i = (0..expected.rows.len())
        .find(|&i| !row(expected, i).approx_eq(&row(found, i), REL_TOL))
        .unwrap_or(expected.rows.len());
    format!(
        "result rows: expected {}, found {}\nfirst difference at result row {i}, columns {:?}\nexpected: {:?}\n   found: {:?}",
        expected.rows.len(),
        found.rows.len(),
        expected.columns,
        expected.rows.get(i),
        found.rows.get(i),
    )
}
