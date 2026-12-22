//! The groups of a key that cannot index an array, for the generated loops.
//! A hash table with open addressing and linear probing. The groups are in the
//! slots, so a lookup without collisions touches one slot; `Vectorised` goes
//! through a group number instead, and overlaps the lookups of a batch.

use super::key::Key;
use crate::hash::hash;

/// A power of two. A starting point, not tuned.
const FIRST_SLOTS: usize = 2048;

/// The groups the first table holds before it grows.
pub const FIRST_GROUPS: usize = FIRST_SLOTS / 8;

/// While the table is smaller than this, 1.5 MB, at most an eighth of its slots are
/// taken, so that few keys are out of their first slot. From there on memory matters
/// more and the limit is a half.
const ROOMY_WORDS: usize = 3 << 16;

/// A table for groups known to come is filled to at most an eighth while it is smaller
/// than this, 6 MB, to a quarter below four times this, and to a half beyond: fewer keys
/// out of their first slot, against more memory to clear and miss.
const SIZED_WORDS: usize = 3 << 18;

/// Where a slot has the count of its group. Its states follow, then the key. The probing
/// loop reads and writes slots too. A slot is free while the count is 0, whatever its
/// key. Its states are then 0 too, as rows that fail leave every state as it was.
pub const COUNT: usize = 0;

pub struct HashGroups<'k> {
    key: &'k Key<'k>,
    /// The length of a group: its count and states.
    group_words: usize,
    /// Space for the key being looked up, kept between calls.
    wanted: Vec<i64>,
    /// Slot after slot, each a group and then its key.
    words: Vec<i64>,
    /// The number of slots less one. That number is a power of two, and at most half
    /// the slots are taken, so a probe always reaches a free one.
    mask: usize,
    /// Groups added since the table last grew. Never fewer than the slots taken, but
    /// for one whose key is all zeros, which the probing loop may find in a free slot.
    added: usize,
}

impl<'k> HashGroups<'k> {
    /// `expected` groups, if known, get a table of their size, which need not grow.
    pub fn new(key: &'k Key<'k>, group_words: usize, expected: Option<usize>) -> Self {
        let slot_words = group_words + key.width();
        let slots = expected.map_or(FIRST_SLOTS, |groups| {
            let words = |slots_for_each: usize| groups.saturating_mul(slots_for_each * slot_words);
            let slots_for_each = if words(8) < SIZED_WORDS {
                8
            } else if words(4) < 4 * SIZED_WORDS {
                4
            } else {
                2
            };
            groups.saturating_mul(slots_for_each).next_power_of_two().max(FIRST_SLOTS)
        });
        let words = vec![0; slots * slot_words];
        Self { key, group_words, wanted: vec![], words, mask: slots - 1, added: 0 }
    }

    pub fn words_mut(&mut self) -> &mut [i64] {
        &mut self.words
    }

    pub fn mask(&self) -> usize {
        self.mask
    }

    /// How many groups may still be added before the table must grow.
    pub fn room(&self) -> usize {
        let slots_for_each = if self.words.len() < ROOMY_WORDS { 8 } else { 2 };
        (self.mask + 1) / slots_for_each - self.added
    }

    /// Makes the table larger. Also counts the groups, as the probing loop adds them itself.
    pub fn make_room(&mut self) {
        self.grow(self.key.width(), self.group_words);
    }

    /// Whether every group is where a lookup finds it. Not so if generated code hashes a
    /// key to another number than `hash`, or added a group twice.
    pub fn is_consistent(&self) -> bool {
        let slot_words = self.group_words + self.key.width();
        self.words.chunks_exact(slot_words).enumerate().all(|(i, slot)| {
            let key = &slot[self.group_words..];
            slot[COUNT] == 0 || self.probe(key, self.group_words) == i * slot_words
        })
    }

    /// The group of the key at `row`, all zeros if it is new. The address holds until
    /// the next call. By then the caller must have stored the group: if its count is
    /// still 0, its slot is free again.
    pub extern "C" fn find_or_add(&mut self, row: usize) -> *mut i64 {
        if self.key.width() == 1 {
            return self.find_or_add_word(self.key.word_at(0, row));
        }
        let mut key = std::mem::take(&mut self.wanted);
        key.clear();
        key.extend(self.key.at(row));
        let group = self.find(&key, self.group_words);
        self.wanted = key;
        group
    }

    /// The same for a key of one word. Compiled apart for a group with one state, whose
    /// slot then has a known size.
    pub extern "C" fn find_or_add_word(&mut self, word: i64) -> *mut i64 {
        match self.group_words {
            2 => self.find(&[word], 2),
            group_words => self.find(&[word], group_words),
        }
    }

    #[inline(always)]
    fn find(&mut self, key: &[i64], group_words: usize) -> *mut i64 {
        let mut slot = self.probe(key, group_words);
        if self.words[slot + COUNT] == 0 {
            if self.room() == 0 {
                self.grow(key.len(), group_words);
                slot = self.probe(key, group_words);
            }
            for (word, &value) in self.words[slot + group_words..].iter_mut().zip(key) {
                *word = value;
            }
            self.added += 1;
        }
        self.words[slot..slot + group_words].as_mut_ptr()
    }

    /// The group and the key of each slot with a row that passed, in no particular order.
    pub fn passed(&self) -> impl Iterator<Item = (&[i64], &[i64])> {
        let slots = self.words.chunks_exact(self.group_words + self.key.width());
        slots.filter(|slot| slot[COUNT] != 0).map(|slot| slot.split_at(self.group_words))
    }

    /// Where the slot that holds `key` starts, or else the free one where it belongs.
    #[inline(always)]
    fn probe(&self, key: &[i64], group_words: usize) -> usize {
        let slot_words = group_words + key.len();
        let mut at = hash(key.iter().copied()) as usize;
        loop {
            let start = (at & self.mask) * slot_words;
            let slot = &self.words[start..][..slot_words];
            if slot[COUNT] == 0 || slot[group_words..].iter().zip(key).all(|(a, b)| a == b) {
                return start;
            }
            at = at.wrapping_add(1);
        }
    }

    #[inline(always)]
    fn grow(&mut self, key_words: usize, group_words: usize) {
        let larger = vec![0; 2 * self.words.len()];
        let old = std::mem::replace(&mut self.words, larger);
        self.mask = 2 * self.mask + 1;
        self.added = 0;
        for slot in old.chunks_exact(group_words + key_words).filter(|slot| slot[COUNT] != 0) {
            let at = self.probe(&slot[group_words..][..key_words], group_words);
            for (to, &from) in self.words[at..].iter_mut().zip(slot) {
                *to = from;
            }
            self.added += 1;
        }
    }
}
