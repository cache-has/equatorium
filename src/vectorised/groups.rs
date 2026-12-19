//! The hash table that numbers groups: open addressing with linear probing,
//! worked a batch at a time.

/// Marks a free slot. Every `i64` is a legal key, so no key value could.
const EMPTY: usize = usize::MAX;

/// Groups are numbered from 0 in the order they are first seen.
#[derive(Default)]
pub(super) struct Groups {
    /// Group numbers, placed by hash. The length is a power of two and at least
    /// twice the number of groups, so a probe always reaches a free slot.
    slots: Vec<usize>,
    /// One per group, so growing never reads the keys.
    hashes: Vec<u64>,
    /// One word per key column, group after group.
    keys: Vec<i64>,
}

impl Groups {
    pub(super) fn len(&self) -> usize {
        self.hashes.len()
    }

    /// The key of `group`, given the number of key columns.
    pub(super) fn key(&self, group: usize, width: usize) -> &[i64] {
        &self.keys[group * width..][..width]
    }

    /// The group number of each of `rows` rows, adding groups not seen before.
    /// `parts` holds one vector per key column.
    pub(super) fn assign(&mut self, parts: &[Vec<i64>], rows: usize) -> Vec<usize> {
        // Hashing first leaves lookups that do not wait for each other, so the
        // processor can overlap their cache misses (Kersten et al., VLDB 2018).
        let mut hashes = vec![0; rows];
        for part in parts {
            for (hash, &word) in hashes.iter_mut().zip(part) {
                *hash = mix(*hash ^ word as u64);
            }
        }
        self.reserve(rows);
        hashes.iter().enumerate().map(|(row, &hash)| self.find_or_add(parts, row, hash)).collect()
    }

    /// Makes room for `extra` new groups, so that lookups need not check.
    fn reserve(&mut self, extra: usize) {
        let needed = 2 * (self.len() + extra);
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

    fn find_or_add(&mut self, parts: &[Vec<i64>], row: usize, hash: u64) -> usize {
        let mask = self.slots.len() - 1;
        let mut slot = hash as usize & mask;
        loop {
            let group = self.slots[slot];
            if group == EMPTY {
                let group = self.len();
                self.slots[slot] = group;
                self.hashes.push(hash);
                self.keys.extend(parts.iter().map(|part| part[row]));
                return group;
            }
            let key = self.key(group, parts.len());
            if parts.iter().zip(key).all(|(part, &word)| part[row] == word) {
                return group;
            }
            slot = (slot + 1) & mask;
        }
    }
}

/// The output function of SplitMix64 (Steele, Lea, Flood: "Fast Splittable
/// Pseudorandom Number Generators", OOPSLA 2014). Every input bit reaches the
/// low bits, which pick the slot; keys may differ only in their high bits.
fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}
