/// The output function of SplitMix64 (Steele, Lea, Flood: "Fast Splittable
/// Pseudorandom Number Generators", OOPSLA 2014). Every input bit reaches the
/// low bits, which pick the slot; keys may differ only in their high bits.
pub(crate) fn mix(mut z: u64) -> u64 {
    for (shift, factor) in MIX {
        z = (z ^ (z >> shift)).wrapping_mul(factor);
    }
    z ^ (z >> MIX_LAST_SHIFT)
}

/// The steps of `mix`, which generated code repeats.
pub(crate) const MIX: [(i64, u64); 2] = [(30, 0xbf58_476d_1ce4_e5b9), (27, 0x94d0_49bb_1331_11eb)];
pub(crate) const MIX_LAST_SHIFT: i64 = 31;

/// The hash of a key of several words is `mix` of their sum, each times its own factor:
/// the multilinear form of Lemire and Kaser ("Strongly Universal String Hashing is
/// Fast", Computer Journal 2014), with fixed factors, so without its guarantee.
/// That is cheaper than a `mix` for each word. Keys that share a sum share a hash, so
/// the factors are large and irregular. They are odd, so that no bit of a word is
/// lost, and 1 more than a multiple of 4, so that two equal words lose only one. The first is 1.
pub(crate) fn factor(word: usize) -> u64 {
    mix(word as u64) & !3 | 1
}

pub(crate) fn hash(key: impl Iterator<Item = i64>) -> u64 {
    let products = key.enumerate().map(|(i, word)| (word as u64).wrapping_mul(factor(i)));
    mix(products.fold(0, u64::wrapping_add))
}
