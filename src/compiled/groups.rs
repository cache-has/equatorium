//! The groups of a key that cannot index an array, for the generated loops.
//! A hash table with open addressing and linear probing. The groups are in the
//! slots, so a lookup without collisions touches one slot; `Vectorised` goes
//! through a group number instead, and overlaps the lookups of a batch.

use super::codegen::Group;
use crate::hash::mix;

/// A power of two. A starting point, not tuned.
const FIRST_SLOTS: usize = 2048;

/// Below this many slots, 1.5 MB, at most an eighth are taken, so that few keys are
/// out of their first slot. From there on memory matters more and the limit is a half.
const ROOMY_SLOTS: usize = 1 << 16;

/// Free while `group.passed` is 0, whatever its key. Its sum is then 0 too. The probing
/// loop reads and writes this, so its layout is fixed.
#[repr(C)]
#[derive(Clone, Default)]
pub struct Slot {
    pub group: Group,
    pub key: i64,
}

pub struct HashGroups {
    /// The length is a power of two. At most half are taken, so a probe always
    /// reaches a free one.
    slots: Vec<Slot>,
    /// Groups added since the table last grew. Never fewer than the slots taken.
    added: usize,
}

impl HashGroups {
    pub fn new() -> Self {
        Self { slots: vec![Slot::default(); FIRST_SLOTS], added: 0 }
    }

    pub fn slots_mut(&mut self) -> &mut [Slot] {
        &mut self.slots
    }

    /// The group of `key`, all zeros if it is new. The address holds until the next
    /// call. By then the caller must have stored the group: if its flag is still 0,
    /// its slot is free again.
    pub extern "C" fn find_or_add(&mut self, key: i64) -> *mut Group {
        let mut slot = self.probe(key);
        if self.slots[slot].group.passed == 0 {
            let room = if self.slots.len() < ROOMY_SLOTS { 8 } else { 2 };
            if room * (self.added + 1) > self.slots.len() {
                self.grow();
                slot = self.probe(key);
            }
            self.slots[slot].key = key;
            self.added += 1;
        }
        &mut self.slots[slot].group
    }

    /// The groups with a row that passed, in no particular order.
    pub fn passed(&self) -> impl Iterator<Item = (i64, i64)> {
        self.slots.iter().filter(|s| s.group.passed != 0).map(|s| (s.key, s.group.sum))
    }

    /// The slot that holds `key`, or else the free one where it belongs.
    fn probe(&self, key: i64) -> usize {
        let mask = self.slots.len() - 1;
        let mut at = mix(key as u64) as usize & mask;
        while self.slots[at].group.passed != 0 && self.slots[at].key != key {
            at = (at + 1) & mask;
        }
        at
    }

    fn grow(&mut self) {
        let larger = vec![Slot::default(); 2 * self.slots.len()];
        let old = std::mem::replace(&mut self.slots, larger);
        self.added = 0;
        for slot in old.into_iter().filter(|s| s.group.passed != 0) {
            let at = self.probe(slot.key);
            self.slots[at] = slot;
            self.added += 1;
        }
    }
}
