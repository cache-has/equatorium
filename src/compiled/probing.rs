//! Generates and calls the other loop for groups in a hash table. Every row looks up its
//! group in generated code and updates it in the table. Rust only adds new groups. Slow
//! when neighbouring rows share a group, as each then waits for the one before.

use std::mem::transmute;

use cranelift::codegen::Context;
use cranelift::codegen::isa::TargetFrontendConfig;
use cranelift::prelude::*;

use super::aggregates::{
    emit_load_words, emit_next_or_overflow, emit_store_words, emit_word_offset, overflowed_state,
};
use super::columns::addresses;
use super::groups::{COUNT, HashGroups};
use super::jit::{self, CodeMemory};
use super::key::{ColumnArgument, Key, Layout};
use super::row::{Row, RowCode, RowShape};
use crate::hash::{MIX, MIX_LAST_SHIFT, factor};
use crate::{Error, Table};

/// The columns to read; length in bytes of those with 8-byte values; literals of the
/// filter; group-by columns; slots; number of slots less one; byte offset of the row to
/// start at. Returns the length once every row is done, or the offset of a row whose
/// group must be added first, or that a sum overflowed, as
/// `emit_next_or_overflow` has it.
type Entry = unsafe extern "C" fn(
    *const *const u8,
    usize,
    *const i64,
    *const ColumnArgument,
    *mut i64,
    usize,
    usize,
) -> i64;

/// The code depends on no table and no literal, so it can run again with others.
pub struct ProbingLoop {
    entry: Entry,
    layout: Layout,
    row: RowShape,
    /// Holds the code `entry` points to, so it must live as long as `entry`.
    _code: CodeMemory,
}

impl ProbingLoop {
    pub fn compile(layout: Layout, row: RowShape) -> Result<Self, Error> {
        let (address, code) = jit::compile(|ctx, target| emit(ctx, target, &layout, &row))?;
        // SAFETY: `address` is a finished function with the signature that `emit`
        // sets, which is `Entry`: seven pointer-sized parameters, an i64 as the result,
        // and the target's default calling convention, which is the C one.
        let entry = unsafe { transmute::<*const u8, Entry>(address) };
        Ok(Self { entry, layout, row, _code: code })
    }

    /// `Err` is the state that overflowed.
    pub fn run<'k>(
        &self,
        table: &Table,
        row: &Row,
        key: &'k Key<'k>,
    ) -> Result<HashGroups<'k>, usize> {
        assert_eq!(row.shape, self.row);
        assert_eq!(key.layout(), self.layout);
        assert_eq!(key.rows(), table.rows());
        let bytes = table.rows() * size_of::<i64>();
        let columns = addresses(table, &row.columns, &row.shape.kinds);
        let key_columns = key.column_arguments();
        let mut groups = HashGroups::new(key, self.row.group_words());
        let mut at = 0;
        let mut added = None;
        loop {
            let mask = groups.mask();
            let slots = groups.words_mut().as_mut_ptr();
            // SAFETY: `_code` keeps the code mapped. The loop reads `bytes` bytes
            // from each column of 8-byte values, and half as many from each column of
            // u32 codes. `addresses` and the assertions above checked that all have
            // that many rows, and are of the kinds that the code was generated for.
            // There is a literal for each comparison of the shape, and `key_columns`
            // describes each column of a key with the layout of the code. The loop
            // starts at `at`, which is 0 or a row it returned. Slots are as wide as
            // the code has them, and every index is masked with their number less
            // one, a power of two less one, so it stays inside.
            let status = unsafe {
                let (columns, literals) = (columns.as_ptr(), row.literals.as_ptr());
                (self.entry)(columns, bytes, literals, key_columns.as_ptr(), slots, mask, at)
            };
            at = usize::try_from(status).map_err(|_| overflowed_state(status))?;
            if at == bytes {
                return Ok(groups);
            }
            // The loop then finds the key in its slot, and counts the row. Returning for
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
/// body:     jump probe(hash(key(at)) & mask)
/// probe(index):
///           if slots[index].key == key(at): add else: other
/// add:      slot.group = update(slot.group, at)
///           if overflow: overflow else: head(at)
/// other:    if slot.group.count == 0: absent else: probe((index + 1) & mask)
/// absent:   if passes: return at else: head(at)
/// done:     return bytes
/// overflow: return which sum it was
/// ```
///
/// If the loop skips rows that fail, `body` begins with a branch that takes them to `head`,
/// and `passes` is true in the rest.
///
/// `update` is what a row does to the count and states of its group: see `aggregates`.
/// A new group is added by returning and not by a call, so that no register has to
/// survive one. The loop is then entered again at the same row.
///
/// `key(at)` is what `Layout::emit` makes of the group-by columns: one word or more, compared
/// without a branch between them, as they are in one slot.
///
/// The key is compared before the count, because a group just added has its key but
/// not yet a count. A key of zeros therefore also matches a free slot, which is where its
/// group belongs.
fn emit(ctx: &mut Context, target: TargetFrontendConfig, layout: &Layout, row: &RowShape) {
    let pointer = target.pointer_type();
    ctx.func.signature.params.extend([AbiParam::new(pointer); 7]);
    ctx.func.signature.returns.push(AbiParam::new(types::I64));
    let row_bytes = size_of::<i64>() as i64;
    let memory = MemFlagsData::trusted();
    let mut builder_ctx = FunctionBuilderContext::new();
    let mut b = FunctionBuilder::new(&mut ctx.func, &mut builder_ctx);
    let [entry, head, body, probe, add] = [(); 5].map(|()| b.create_block());
    let cold @ [other, absent, done, new] = [(); 4].map(|()| b.create_block());
    for block in cold {
        b.set_cold_block(block);
    }

    b.append_block_params_for_function_params(entry);
    let [columns, bytes, literals, key_columns, slots, mask, start] = b.block_params(entry)[..]
    else {
        unreachable!("the signature has seven parameters")
    };

    b.switch_to_block(entry);
    // A slot is a group, its count and states, and then the key.
    let group_words = row.group_words();
    let group_types = row.group_types();
    let code = RowCode::new(&mut b, row, columns, literals);
    let key_columns = layout.emit_columns(&mut b, key_columns);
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
    let row = code.filter(&mut b, at, head, &[at.into()]);
    let words = layout.emit(&mut b, &key_columns, at);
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
    let offset = emit_word_offset(&mut b, index, group_words + layout.width());
    let slot = b.ins().iadd(slots, offset);
    let differences = (group_words..).zip(&words).map(|(offset, &word)| {
        let offset = (offset * size_of::<i64>()) as i32;
        let slot_word = b.ins().load(types::I64, memory, slot, offset);
        b.ins().bxor(slot_word, word)
    });
    let differences: Vec<_> = differences.collect();
    let differs = differences.into_iter().reduce(|any, word| b.ins().bor(any, word));
    b.ins().brif(differs.expect("a key has at least one word"), other, &[], add, &[]);

    b.switch_to_block(add);
    let group = emit_load_words(&mut b, slot, &group_types);
    let (group, overflowed) = code.update(&mut b, &row, &group);
    emit_store_words(&mut b, slot, &group);
    emit_next_or_overflow(&mut b, overflowed, head, &[at.into()]);

    b.switch_to_block(other);
    let count_at = (COUNT * size_of::<i64>()) as i32;
    let taken = b.ins().load(types::I64, memory, slot, count_at);
    let next = b.ins().iadd_imm_s(index, 1);
    let next = b.ins().band(next, mask);
    b.ins().brif(taken, probe, &[next.into()], absent, &[]);

    b.switch_to_block(absent);
    match row.passes {
        Some(passes) => b.ins().brif(passes, new, &[], head, &[at.into()]),
        None => b.ins().jump(new, &[]),
    };

    b.switch_to_block(new);
    b.ins().return_(&[at]);

    b.switch_to_block(done);
    b.ins().return_(&[bytes]);

    b.seal_all_blocks();
    b.finalize(target);
}
