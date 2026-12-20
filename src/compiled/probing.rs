//! Generates and calls a second loop for a sum grouped through a hash table. Every row
//! looks up its group in the hash table, in generated code, and adds to it there.
//! Rust only adds new groups. Slow when neighbouring rows share a group, as each then
//! waits for the one before.

use std::mem::{offset_of, transmute};

use cranelift::codegen::Context;
use cranelift::codegen::isa::TargetFrontendConfig;
use cranelift::prelude::*;

use super::codegen::Group;
use super::groups::{HashGroups, KEY};
use super::jit::{self, CodeMemory};
use super::key::{ColumnArgument, Key, Layout};
use crate::hash::{MIX, MIX_LAST_SHIFT, factor};
use crate::{CmpOp, Error};

/// Filter column, sum column, length of each in bytes, literal of the filter, group-by
/// columns, slots, number of slots less one, byte offset of the row to start at. Returns the length once every row
/// is done, `OVERFLOW`, or the offset of a row whose group must be added first.
type Entry = unsafe extern "C" fn(
    *const i64,
    *const i64,
    usize,
    i64,
    *const ColumnArgument,
    *mut i64,
    usize,
    usize,
) -> usize;

const OVERFLOW: usize = usize::MAX;

/// The code depends on no table and no literal, so it can run again with others.
pub struct ProbingSum {
    entry: Entry,
    layout: Layout,
    /// Holds the code `entry` points to, so it must live as long as `entry`.
    _code: CodeMemory,
}

impl ProbingSum {
    pub fn compile(op: CmpOp, layout: Layout) -> Result<Self, Error> {
        let (address, code) = jit::compile(|ctx, target| emit(ctx, target, op, &layout))?;
        // SAFETY: `address` is a finished function with the signature that `emit`
        // sets, which is `Entry`: the literal is an i64, the seven others and the
        // result are pointer-sized, and the calling convention is the target's
        // default, which is the C one.
        let entry = unsafe { transmute::<*const u8, Entry>(address) };
        Ok(Self { entry, layout, _code: code })
    }

    /// `None` if a sum overflowed.
    pub fn run<'k>(
        &self,
        filter: &[i64],
        literal: i64,
        sum: &[i64],
        key: &'k Key<'k>,
    ) -> Option<HashGroups<'k>> {
        assert_eq!(filter.len(), sum.len());
        assert_eq!(filter.len(), key.rows());
        assert_eq!(key.layout(), self.layout);
        let columns = key.column_arguments();
        let mut groups = HashGroups::new(key);
        let bytes = size_of_val(filter);
        let mut at = 0;
        let mut added = None;
        loop {
            let mask = groups.mask();
            let slots = groups.words_mut();
            // SAFETY: `_code` keeps the code mapped. The loop reads `bytes` bytes
            // from each i64 column, which is its length, and half as many from each
            // column of u32 codes, which has as many rows. `columns` describes
            // each column of a key with the layout that the code was generated for. It starts at
            // `at`, which is 0 or a row it returned. Every slot index is masked with the
            // number of slots less one, a power of two less one, so it stays inside.
            at = unsafe {
                let (filter, sum, columns) = (filter.as_ptr(), sum.as_ptr(), columns.as_ptr());
                (self.entry)(filter, sum, bytes, literal, columns, slots.as_mut_ptr(), mask, at)
            };
            if at == bytes {
                return Some(groups);
            }
            if at == OVERFLOW {
                return None;
            }
            // The loop then finds the key in its slot, and sets the flag. Returning for
            // the same row again would mean that it looked elsewhere than `groups` did.
            debug_assert_ne!(added, Some(at), "the group just added was not found");
            added = Some(at);
            groups.find_or_add(at / size_of::<i64>());
        }
    }
}

/// ```text
/// entry:    jump head(start - 8)
/// head(before):
///           at = before + 8; if at < bytes: body else: done
/// body:     passes = filter[at] op literal
///           value = passes ? sum[at] : 0
///           jump probe(hash(key(at)) & mask)
/// probe(index):
///           if slots[index].key == key(at): add else: other
/// add:      slot.sum += value; slot.passed |= passes
///           if overflow: overflow else: head(at)
/// other:    if slot.passed == 0: absent else: probe((index + 1) & mask)
/// absent:   if passes: return at else: head(at)
/// done:     return bytes
/// overflow: return OVERFLOW
/// ```
///
/// A new group is added by returning and not by a call, so that no register has to
/// survive one. The loop is then entered again at the same row.
///
/// `key(at)` is what `Layout::emit` makes of the group-by columns: one word or more, compared
/// without a branch between them, as they are in one slot.
///
/// The key is compared before the flag, because a group just added has its key but
/// not yet its flag. A key of zeros therefore also matches a free slot, which is where its
/// group belongs.
fn emit(ctx: &mut Context, target: TargetFrontendConfig, op: CmpOp, layout: &Layout) {
    let pointer = target.pointer_type();
    let [address, word] = [pointer, types::I64].map(AbiParam::new);
    let parameters = [address, address, address, word, address, address, address, address];
    ctx.func.signature.params.extend(parameters);
    ctx.func.signature.returns.push(AbiParam::new(pointer));
    let row_bytes = size_of::<i64>() as i64;
    // A slot starts with its group.
    let sum_offset = offset_of!(Group, sum) as i32;
    let passed_offset = offset_of!(Group, passed) as i32;
    let memory = MemFlagsData::trusted();
    let mut builder_ctx = FunctionBuilderContext::new();
    let mut b = FunctionBuilder::new(&mut ctx.func, &mut builder_ctx);
    let [entry, head, body, probe, add] = [(); 5].map(|()| b.create_block());
    let cold @ [other, absent, done, overflow, new] = [(); 5].map(|()| b.create_block());
    for block in cold {
        b.set_cold_block(block);
    }

    b.append_block_params_for_function_params(entry);
    let [filter, sum, bytes, literal, columns, slots, mask, start] = b.block_params(entry)[..]
    else {
        unreachable!("the signature has eight parameters")
    };

    b.switch_to_block(entry);
    let zero = b.ins().iconst(types::I64, 0);
    let columns = layout.emit_columns(&mut b, columns);
    // Made here, as they would otherwise be rebuilt on every row.
    let mut constant = |factor: u64| b.ins().iconst(types::I64, factor as i64);
    let mix_factors = MIX.map(|(shift, factor)| (shift, constant(factor)));
    let word_factors: Vec<_> = (1..layout.width()).map(|word| constant(factor(word))).collect();
    let before = b.ins().iadd_imm_s(start, -row_bytes);
    b.ins().jump(head, &[before.into()]);

    b.switch_to_block(head);
    let before = b.append_block_param(head, pointer);
    let at = b.ins().iadd_imm_s(before, row_bytes);
    let more = b.ins().icmp(IntCC::UnsignedLessThan, at, bytes);
    b.ins().brif(more, body, &[], done, &[]);

    b.switch_to_block(body);
    let [value, summand] = [filter, sum].map(|column| {
        let address = b.ins().iadd(column, at);
        b.ins().load(types::I64, memory, address, 0)
    });
    let words = layout.emit(&mut b, &columns, at);
    let passes = b.ins().icmp(jit::condition(op), value, literal);
    let value = b.ins().select(passes, summand, zero);
    let passes_i64 = b.ins().uextend(types::I64, passes);
    // The same function as `hash::hash`, whose factor for the first word is 1.
    let mut hash = words[0];
    for (&word, &factor) in words[1..].iter().zip(&word_factors) {
        let product = b.ins().imul(word, factor);
        hash = b.ins().iadd(hash, product);
    }
    for (shift, factor) in mix_factors {
        let high = b.ins().ushr_imm_u(hash, shift);
        let folded = b.ins().bxor(hash, high);
        hash = b.ins().imul(folded, factor);
    }
    let high = b.ins().ushr_imm_u(hash, MIX_LAST_SHIFT);
    let hash = b.ins().bxor(hash, high);
    let home = b.ins().band(hash, mask);
    b.ins().jump(probe, &[home.into()]);

    b.switch_to_block(probe);
    let index = b.append_block_param(probe, pointer);
    let first_word = match KEY + layout.width() {
        3 => {
            let twice = b.ins().ishl_imm_u(index, 1);
            b.ins().iadd(index, twice)
        }
        words if words.is_power_of_two() => b.ins().ishl_imm_u(index, i64::from(words.ilog2())),
        words => b.ins().imul_imm_s(index, words as i64),
    };
    let slot_at = b.ins().ishl_imm_u(first_word, 3);
    let slot = b.ins().iadd(slots, slot_at);
    let differences = (KEY..).zip(&words).map(|(offset, &word)| {
        let offset = (offset * size_of::<i64>()) as i32;
        let slot_word = b.ins().load(types::I64, memory, slot, offset);
        b.ins().bxor(slot_word, word)
    });
    let differences: Vec<_> = differences.collect();
    let differs = differences.into_iter().reduce(|any, word| b.ins().bor(any, word));
    b.ins().brif(differs.expect("a key has at least one word"), other, &[], add, &[]);

    b.switch_to_block(add);
    let total = b.ins().load(types::I64, memory, slot, sum_offset);
    let (total, overflowed) = b.ins().sadd_overflow(total, value);
    b.ins().store(memory, total, slot, sum_offset);
    let passed = b.ins().load(types::I64, memory, slot, passed_offset);
    let passed = b.ins().bor(passed, passes_i64);
    b.ins().store(memory, passed, slot, passed_offset);
    b.ins().brif(overflowed, overflow, &[], head, &[at.into()]);

    b.switch_to_block(other);
    let taken = b.ins().load(types::I64, memory, slot, passed_offset);
    let next = b.ins().iadd_imm_s(index, 1);
    let next = b.ins().band(next, mask);
    b.ins().brif(taken, probe, &[next.into()], absent, &[]);

    b.switch_to_block(absent);
    b.ins().brif(passes, new, &[], head, &[at.into()]);

    b.switch_to_block(new);
    b.ins().return_(&[at]);

    b.switch_to_block(done);
    b.ins().return_(&[bytes]);

    b.switch_to_block(overflow);
    let status = b.ins().iconst(pointer, OVERFLOW as i64);
    b.ins().return_(&[status]);

    b.seal_all_blocks();
    b.finalize(target);
}
