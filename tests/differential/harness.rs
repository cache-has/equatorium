//! Runs a backend and `Reference` on the same generated case and describes the
//! first difference.

use std::sync::mpsc::{RecvTimeoutError, channel};
use std::thread;
use std::time::Duration;

use equatorium::{Backend, Error, Reference, ResultSet, Value, bind};

use crate::generate::Case;

const REL_TOL: f64 = 1e-9;

/// Far longer than the largest generated case needs, so only a hang reaches this.
const TIME_LIMIT: Duration = Duration::from_secs(2);

/// Makes the case for a seed: `Case::from_seed`, or one that keeps to a shape.
pub type Generator = fn(u64) -> Case;

/// `Err` describes the disagreement and names the seed that reproduces it.
pub fn check(
    backend: &'static (dyn Backend + Sync),
    generate: Generator,
    seed: u64,
) -> Result<(), String> {
    let Case { table, query } = generate(seed);
    let plan = match bind(&table, &query) {
        Ok(plan) => plan,
        // Arithmetic that could overflow on this table: no backend runs it.
        Err(Error::Overflow(_)) => return Ok(()),
        Err(e) => panic!("seed {seed}: generated query does not bind: {e}\n{query:#?}"),
    };
    let expected = Reference
        .execute(&table, &plan)
        .unwrap_or_else(|e| panic!("seed {seed}: reference failed: {e}\n{query:#?}"));

    // On its own thread, so that a kernel that panics or never returns still
    // reports its seed. A stuck thread cannot be stopped; it ends with the process.
    let rows = table.fact().rows();
    let (sender, receiver) = channel();
    thread::spawn({
        let plan = plan.clone();
        move || sender.send(backend.execute(&table, &plan))
    });
    let difference = match receiver.recv_timeout(TIME_LIMIT) {
        Ok(Ok(found)) if expected.approx_eq(&found, REL_TOL) => return Ok(()),
        Ok(Ok(found)) => first_difference(&expected, &found),
        Ok(Err(e)) => format!("returned an error: {e}"),
        Err(RecvTimeoutError::Timeout) => format!("still running after {TIME_LIMIT:?}"),
        Err(RecvTimeoutError::Disconnected) => "panicked".to_owned(),
    };
    Err(format!(
        "backend `{}` disagrees with reference\nseed: {seed}\ntable rows: {}\n{difference}\nplan: {plan:#?}",
        backend.name(),
        rows,
    ))
}

pub fn assert_agrees(
    backend: &'static (dyn Backend + Sync),
    generate: Generator,
    seeds: std::ops::Range<u64>,
) {
    for seed in seeds {
        if let Err(report) = check(backend, generate, seed) {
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
    let (expected_rows, found_rows) = (expected.rows(), found.rows());
    let row = |rows: &[Vec<Value>], i: usize| {
        ResultSet::new(
            expected.columns.clone(),
            expected.n_keys,
            rows.get(i).into_iter().cloned().collect(),
        )
    };
    let i = (0..expected.len())
        .find(|&i| !row(&expected_rows, i).approx_eq(&row(&found_rows, i), REL_TOL))
        .unwrap_or(expected.len());
    format!(
        "result rows: expected {}, found {}\nfirst difference at result row {i}, columns {:?}\nexpected: {:?}\n   found: {:?}",
        expected.len(),
        found.len(),
        expected.columns,
        expected_rows.get(i),
        found_rows.get(i),
    )
}
