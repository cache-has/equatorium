//! Looks at a sample of the rows to choose between loops. A wrong choice costs time and
//! never changes a result. The limits were fitted to timings of the loops.

use std::ops::Range;

use super::filter::passes;
use super::key::Key;
use crate::hash::hash;
use crate::{Plan, Table};

/// Neighbouring rows tell about order, and stretches spread evenly about the whole table.
const STRETCHES: usize = 64;
const STRETCH_ROWS: usize = 65;

/// All rows of a small table.
fn stretches(rows: usize) -> impl Iterator<Item = Range<usize>> {
    let (count, length) =
        if rows <= STRETCHES * STRETCH_ROWS { (1, rows) } else { (STRETCHES, STRETCH_ROWS) };
    (0..count).map(move |i| {
        let start = i * (rows - length) / (count - 1).max(1);
        start..start + length
    })
}

/// Whether a loop that branches on the filter and skips a row that fails is faster than
/// one that does the same for every row. It saves the rest of the work for a row that
/// fails, and pays where the processor guesses wrong.
///
/// With rows in random order it is faster if less than `limit` of them pass. In another
/// order the guesses are as good as with the smaller share that, at random, would change
/// between passing and failing as often.
pub fn skipping_pays(table: &Table, plan: &Plan, limit: f64) -> bool {
    if plan.filter.is_none() {
        return false;
    }
    let (passing, changing) = passing_and_changing(table, plan);
    let failing = 1.0 - passing;
    // At random, a share p that passes changes between 2p(1 - p) of neighbours.
    failing > 0.0 && changing < limit * 2.0 * failing
}

pub fn passing_share(table: &Table, plan: &Plan) -> f64 {
    passing_and_changing(table, plan).0
}

/// The share of rows that pass, and that of neighbouring rows of which only one does. Not
/// numbers, so neither above nor below any limit, if there are too few rows to tell.
///
/// A quarter of the rows of each stretch tells enough: runs of 16 neighbours, one in every
/// 64 rows. A small table is a single stretch, so the runs spread over all of it, whose
/// first quarter may be unlike the rest; looking at every row of it took longer than
/// the loop.
fn passing_and_changing(table: &Table, plan: &Plan) -> (f64, f64) {
    let (mut rows, mut passing, mut pairs, mut changes) = (0, 0, 0, 0);
    let runs = stretches(table.rows()).flat_map(|Range { start, end }| {
        // Only the first run may be short, in a table of fewer rows.
        let full = move |run: &usize| *run == start || run + 16 <= end;
        (start..end).step_by(64).filter(full).map(move |run| run..end.min(run + 16))
    });
    for run in runs {
        let mut before = None;
        for row in run {
            let passes = passes(table, plan.filter.as_ref(), row);
            rows += 1;
            passing += usize::from(passes);
            if let Some(before) = before {
                pairs += 1;
                changes += usize::from(passes != before);
            }
            before = Some(passes);
        }
    }
    (passing as f64 / rows as f64, changes as f64 / pairs as f64)
}

/// Whether at most a fifth of neighbouring rows differ in group, judged from 4096 pairs.
/// The two loops of the array take equally long at about that share; where exactly
/// depends on how predictable the changes are.
pub fn mostly_stays_in_group(key: &Key) -> bool {
    let (mut pairs, mut changes) = (0, 0);
    for mut stretch in stretches(key.rows()) {
        let Some(mut current) = stretch.next() else { continue };
        pairs += stretch.len();
        for row in stretch {
            changes += usize::from(key.at(row).ne(key.at(current)));
            current = row;
        }
    }
    changes * 5 <= pairs
}

/// Whether to use the hash table with the loop that calls it only at a switch: a row
/// that passes with another key than the last one that did. That is if there is one in
/// at most 12% of rows. The two loops take equally long at 5 to 10% with 16 groups and
/// at 11 to 17% with 4096. With a million this loop is as fast or faster whatever the
/// share, which this does not see.
///
/// If rows that fail are skipped, both loops look up only rows that pass, so it depends
/// on the share of switches among those. The fifth is that of the array, not measured
/// for this: at random this loop loses from 2% passing on, with 16 and 4096 groups.
pub fn seldom_switches(table: &Table, plan: &Plan, key: &Key, skips: bool) -> bool {
    let (mut rows, mut passing, mut switches) = (0, 0, 0);
    for mut stretch in stretches(table.rows()) {
        rows += stretch.len();
        let Some(mut current) = stretch.next() else { continue };
        for row in stretch {
            let differs = key.at(row).ne(key.at(current));
            if (differs || skips) && passes(table, plan.filter.as_ref(), row) {
                passing += 1;
                switches += usize::from(differs);
                current = row;
            }
        }
    }
    if skips { switches * 5 <= passing } else { switches * 100 <= rows * 12 }
}

/// About how many groups there are, for a query that has not run before, or infinity if
/// the sample cannot tell. The smaller of two estimates, as each is far too high for some
/// keys.
pub fn groups(key: &Key) -> f64 {
    // Keys in order: every change between neighbours is a new group.
    let (mut pairs, mut changes) = (0, 0);
    // Keys in any other order: how often the same one is found in different places.
    // Neighbours with one key count once. As hashes, which are equal for equal keys.
    let mut scattered = vec![];
    for stretch in stretches(key.rows()) {
        let differs = |row: &usize| *row == stretch.start || key.at(*row).ne(key.at(*row - 1));
        pairs += stretch.len().saturating_sub(1);
        changes += stretch.clone().skip(1).filter(differs).count();
        scattered.extend(stretch.clone().take(8).filter(differs).map(|row| hash(key.at(row))));
    }
    let in_order = (changes + 1) as f64 / pairs.max(1) as f64 * key.rows() as f64;
    scattered.sort_unstable();
    let (mut found, mut once, mut twice, mut equal_pairs) = (0.0, 0.0, 0.0, 0.0);
    for same in scattered.chunk_by(|a, b| a == b) {
        found += 1.0;
        equal_pairs += pairs_of(same.len());
        match same.len() {
            1 => once += 1.0,
            2 => twice += 1.0,
            _ => {}
        }
    }
    // Chao: "Nonparametric Estimation of the Number of Classes in a Population", 1984. Many
    // keys found once and few found twice mean that many more were not found at all. With
    // none found twice that is without bound.
    let in_any_order = if once == 0.0 { found } else { found + once * once / (2.0 * twice) };
    // Any two rows have the same one of n equally frequent keys once in n times. If some
    // are much more frequent, this is far lower than the other estimate, which is then
    // itself too low, as it cannot see how many rare keys there are.
    let if_equally_frequent = pairs_of(scattered.len()) / equal_pairs;
    let cannot_tell = in_any_order > 3.0 * if_equally_frequent;
    in_order.min(if cannot_tell { f64::INFINITY } else { in_any_order })
}

fn pairs_of(n: usize) -> f64 {
    n as f64 * (n as f64 - 1.0) / 2.0
}
