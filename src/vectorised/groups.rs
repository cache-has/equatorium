//! Numbers groups, a batch at a time. A key of few possible values indexes an array;
//! any other goes through a hash table with open addressing and linear probing.

use crate::hash::{factor, mix};
use crate::{Asterism, Column};

/// Marks an array entry or slot with no group yet.
const EMPTY: usize = usize::MAX;

/// The most array entries a query may use. A starting point, not tuned: a full
/// batch already gives the hash table 2048 slots, so this is at most twice that.
const MAX_ARRAY_ENTRIES: usize = 4096;

/// Groups are numbered from 0 in the order they are first seen.
pub(super) struct Groups {
    keys: Keys,
    lookup: Lookup,
}

enum Lookup {
    /// One entry per possible key. The key's columns, read as the digits of one
    /// number, are its index, so different keys never share an entry.
    Array {
        /// Per column: the base of its digit and the value counted as 0, the smallest
        /// of an integer column and 0 for codes.
        digits: Vec<(usize, i64)>,
        groups: Vec<usize>,
    },
    Hash(HashTable),
}

impl Groups {
    /// Chooses the lookup for the whole query from the group-by columns.
    pub(super) fn new(asterism: &Asterism, key_columns: &[usize]) -> Self {
        let digits: Option<Vec<(usize, i64)>> = key_columns
            .iter()
            .map(|&col| {
                let (base, zero) = match asterism.column(col) {
                    Column::Dict(d) => (d.values().len(), 0),
                    // No range means no values, which a base of 0 says as an empty
                    // dictionary does.
                    Column::I64(_) => asterism.range(col).map_or(Some((0, 0)), |range| {
                        let base = usize::try_from(range.end().abs_diff(*range.start())).ok()?;
                        Some((base.checked_add(1)?, *range.start()))
                    })?,
                    Column::F64(_) => return None,
                };
                // A null is the digit after every value, if its number is the next one.
                match asterism.null_key(col) {
                    None => Some((base, zero)),
                    Some(null) if null == zero.checked_add(i64::try_from(base).ok()?)? => {
                        Some((base.checked_add(1)?, zero))
                    }
                    Some(_) => None,
                }
            })
            .collect();
        let array = digits.and_then(|digits| {
            // No group-by columns give a product of 1: one entry for the one group.
            let entries = digits.iter().try_fold(1_usize, |n, &(base, _)| n.checked_mul(base))?;
            (entries <= MAX_ARRAY_ENTRIES)
                .then(|| Lookup::Array { digits, groups: vec![EMPTY; entries] })
        });
        Self {
            keys: Keys { width: key_columns.len(), len: 0, words: Vec::new() },
            lookup: array.unwrap_or_else(|| Lookup::Hash(HashTable::default())),
        }
    }

    pub(super) fn len(&self) -> usize {
        self.keys.len
    }

    /// The key of each group, one number per column, group after group.
    pub(super) fn keys(&self) -> &[i64] {
        &self.keys.words
    }

    pub(super) fn key(&self, group: usize) -> &[i64] {
        self.keys.get(group)
    }

    /// The groups in the order of their keys, if the array holds them: its index orders
    /// keys as a result does, digits from the smallest value and codes in string order.
    pub(super) fn in_key_order(&self) -> Option<Vec<usize>> {
        match &self.lookup {
            Lookup::Array { groups, .. } => {
                Some(groups.iter().copied().filter(|&group| group != EMPTY).collect())
            }
            Lookup::Hash(_) => None,
        }
    }

    /// The group number of each of `rows` rows, adding groups not seen before.
    /// `parts` holds one vector per key column.
    pub(super) fn assign(&mut self, parts: &[Vec<i64>], rows: usize) -> Vec<usize> {
        match &mut self.lookup {
            Lookup::Array { digits, groups } => {
                let mut indexes = vec![0; rows];
                for (part, &(base, smallest)) in parts.iter().zip(&*digits) {
                    for (index, &value) in indexes.iter_mut().zip(part) {
                        // In `u64`: the difference of two `i64`s can need all 64 bits.
                        let digit = (value as u64).wrapping_sub(smallest as u64);
                        *index = *index * base + digit as usize;
                    }
                }
                let keys = &mut self.keys;
                let group_of = indexes.iter().enumerate().map(|(row, &index)| {
                    if groups[index] == EMPTY {
                        groups[index] = keys.push(parts, row);
                    }
                    groups[index]
                });
                group_of.collect()
            }
            Lookup::Hash(table) => table.assign(&mut self.keys, parts, rows),
        }
    }
}

/// The key of each group: one word per key column, group after group.
struct Keys {
    width: usize,
    /// Counted apart from `words`, which stays empty without group-by columns.
    len: usize,
    words: Vec<i64>,
}

impl Keys {
    fn get(&self, group: usize) -> &[i64] {
        &self.words[group * self.width..][..self.width]
    }

    /// Adds the key at `row` and returns its group number.
    fn push(&mut self, parts: &[Vec<i64>], row: usize) -> usize {
        self.words.extend(parts.iter().map(|part| part[row]));
        self.len += 1;
        self.len - 1
    }
}

#[derive(Default)]
struct HashTable {
    /// Group numbers, placed by hash. The length is a power of two and at least
    /// twice the number of groups, so a probe always reaches a free slot.
    slots: Vec<usize>,
    /// One per group, so growing never reads the keys.
    hashes: Vec<u64>,
}

impl HashTable {
    fn assign(&mut self, keys: &mut Keys, parts: &[Vec<i64>], rows: usize) -> Vec<usize> {
        // Hashing first leaves lookups that do not wait for each other, so the
        // processor can overlap their cache misses (Kersten et al., VLDB 2018).
        // The same function as `hash::hash`, whose factor for the first word is 1.
        let (first, others) = parts.split_first().expect("no group-by columns use the array");
        let mut hashes: Vec<u64> = first.iter().map(|&word| word as u64).collect();
        for (i, part) in (1..).zip(others) {
            let factor = factor(i);
            for (hash, &word) in hashes.iter_mut().zip(part) {
                *hash = hash.wrapping_add((word as u64).wrapping_mul(factor));
            }
        }
        hashes.iter_mut().for_each(|hash| *hash = mix(*hash));
        self.reserve(rows);
        let group_of = hashes.iter().enumerate();
        group_of.map(|(row, &hash)| self.find_or_add(keys, parts, row, hash)).collect()
    }

    /// Makes room for `extra` new groups, so that lookups need not check.
    fn reserve(&mut self, extra: usize) {
        let needed = 2 * (self.hashes.len() + extra);
        if self.slots.len() >= needed {
            return;
        }
        self.slots = vec![EMPTY; needed.next_power_of_two()];
        let mask = self.slots.len() - 1;
        for (group, &hash) in self.hashes.iter().enumerate() {
            let mut slot = hash as usize & mask;
            while self.slots[slot] != EMPTY {
                slot = (slot + 1) & mask;
            }
            self.slots[slot] = group;
        }
    }

    fn find_or_add(&mut self, keys: &mut Keys, parts: &[Vec<i64>], row: usize, hash: u64) -> usize {
        let mask = self.slots.len() - 1;
        let mut slot = hash as usize & mask;
        loop {
            let group = self.slots[slot];
            if group == EMPTY {
                let group = keys.push(parts, row);
                self.slots[slot] = group;
                self.hashes.push(hash);
                return group;
            }
            if parts.iter().zip(keys.get(group)).all(|(part, &word)| part[row] == word) {
                return group;
            }
            slot = (slot + 1) & mask;
        }
    }
}
