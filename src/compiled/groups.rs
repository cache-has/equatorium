//! The groups of a key that cannot index an array, for the generated loops.
//! A hash table with open addressing and linear probing. The groups are in the
//! slots, so a lookup without collisions touches one slot; `Vectorised` goes
//! through a group number instead, and overlaps the lookups of a batch.

use super::codegen::Group;
use super::key::Key;
use crate::hash::mix;

/// A power of two. A starting point, not tuned.
const FIRST_SLOTS: usize = 2048;

/// While the table is smaller than this, 1.5 MB, at most an eighth of its slots are
/// taken, so that few keys are out of their first slot. From there on memory matters
/// more and the limit is a half.
const ROOMY_WORDS: usize = 3 << 16;

/// Where a slot has its parts, in words of 8 bytes: a `Group`, then the key. The probing
/// loop reads and writes slots too. A slot is free while `passed` is 0, whatever
/// its key. Its sum is then 0 too.
const PASSED: usize = std::mem::offset_of!(Group, passed) / size_of::<i64>();
const SUM: usize = std::mem::offset_of!(Group, sum) / size_of::<i64>();
pub const KEY: usize = size_of::<Group>() / size_of::<i64>();

pub struct HashGroups<'k> {
    key: &'k Key<'k>,
    /// Space for the key being looked up, kept between calls.
    wanted: Vec<i64>,
    /// Slot after slot, each `slot_words` long.
    words: Vec<i64>,
    /// The number of slots less one. That number is a power of two, and at most half
    /// the slots are taken, so a probe always reaches a free one.
    mask: usize,
    /// Groups added since the table last grew. Never fewer than the slots taken, but
    /// for one whose key is all zeros, which the probing loop may find in a free slot.
    added: usize,
}

pub fn slot_words(key: &Key) -> usize {
    KEY + key.width()
}

impl<'k> HashGroups<'k> {
    pub fn new(key: &'k Key<'k>) -> Self {
        let words = vec![0; FIRST_SLOTS * slot_words(key)];
        Self { key, wanted: vec![], words, mask: FIRST_SLOTS - 1, added: 0 }
    }

    pub fn words_mut(&mut self) -> &mut [i64] {
        &mut self.words
    }

    pub fn mask(&self) -> usize {
        self.mask
    }

    /// The group of the key at `row`, all zeros if it is new. The address holds until
    /// the next call. By then the caller must have stored the group: if its flag is
    /// still 0, its slot is free again.
    pub extern "C" fn find_or_add(&mut self, row: usize) -> *mut Group {
        if self.key.width() == 1 {
            return self.find_or_add_word(self.key.word_at(0, row));
        }
        let mut key = std::mem::take(&mut self.wanted);
        key.clear();
        key.extend(self.key.at(row));
        let group = self.find(&key);
        self.wanted = key;
        group
    }

    /// The same for a key of one word. Compiled apart, for a slot of known size.
    pub extern "C" fn find_or_add_word(&mut self, word: i64) -> *mut Group {
        self.find(&[word])
    }

    #[inline(always)]
    fn find(&mut self, key: &[i64]) -> *mut Group {
        let mut slot = self.probe(key);
        if self.words[slot + PASSED] == 0 {
            let room = if self.words.len() < ROOMY_WORDS { 8 } else { 2 };
            if room * (self.added + 1) > self.mask + 1 {
                self.grow(key.len());
                slot = self.probe(key);
            }
            for (word, &value) in self.words[slot + KEY..].iter_mut().zip(key) {
                *word = value;
            }
            self.added += 1;
        }
        self.words[slot..slot + KEY].as_mut_ptr().cast()
    }

    /// The key and the sum of each group with a row that passed, in no particular order.
    pub fn passed(&self) -> impl Iterator<Item = (&[i64], i64)> {
        let slots = self.words.chunks_exact(slot_words(self.key));
        slots.filter(|slot| slot[PASSED] != 0).map(|slot| (&slot[KEY..], slot[SUM]))
    }

    /// Where the slot that holds `key` starts, or else the free one where it belongs.
    #[inline(always)]
    fn probe(&self, key: &[i64]) -> usize {
        let stride = KEY + key.len();
        let mut at = key.iter().fold(0, |hash, &word| mix(hash ^ word as u64)) as usize;
        loop {
            let start = (at & self.mask) * stride;
            let slot = &self.words[start..][..stride];
            if slot[PASSED] == 0 || slot[KEY..].iter().zip(key).all(|(a, b)| a == b) {
                return start;
            }
            at = at.wrapping_add(1);
        }
    }

    #[inline(always)]
    fn grow(&mut self, width: usize) {
        let larger = vec![0; 2 * self.words.len()];
        let old = std::mem::replace(&mut self.words, larger);
        self.mask = 2 * self.mask + 1;
        self.added = 0;
        for slot in old.chunks_exact(KEY + width).filter(|slot| slot[PASSED] != 0) {
            let at = self.probe(&slot[KEY..][..width]);
            for (to, &from) in self.words[at..].iter_mut().zip(slot) {
                *to = from;
            }
            self.added += 1;
        }
    }
}
