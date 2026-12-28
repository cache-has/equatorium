//! Generates and calls the other loop for groups in a hash table. Every row that passes looks
//! up its group in generated code and updates it in the table. Rust only makes the table
//! larger. Slow when neighbouring rows share a group, as each then waits for the one before.
//!
//! In the form `Loop::choose` takes, a first loop collects the offsets of a batch's rows
//! that pass, without a branch, and a second looks up only those (the selection vector of
//! Boncz et al.: "MonetDB/X100", CIDR 2005): no lookups for rows that fail, and no branch
//! on the filter to guess.

use std::cell::RefCell;
use std::mem::transmute;

use cranelift::codegen::Context;
use cranelift::codegen::isa::TargetFrontendConfig;
use cranelift::prelude::*;

use super::aggregates::{
    emit_load_words, emit_next_or_overflow, emit_store_words, emit_word_offset, overflowed_state,
};
use super::columns::addresses;
use super::groups::{COUNT, HashGroups};
use super::jit::{self, CodeMemory, Generator};
use super::key::{ColumnArgument, Key, Layout};
use super::row::{BATCH_ROWS, Fresh, Kept, NUMBERS_AFTER, Number, Row, RowCode, RowShape, Start};
use crate::hash::{MIX, MIX_LAST_SHIFT, factor};
use crate::{Asterism, Error};

/// The columns to read; length in bytes of those with 8-byte values; literals of the
/// filter; group-by columns; slots; number of slots less one; how many groups may still
/// be added, which the loop counts down; byte offset of the row to start at; room for
/// the offsets of a batch's rows that pass, if the loop collects them first. Returns the
/// length once every row is done, or the offset of a row for whose group there is no room,
/// or that a sum overflowed, as
/// `emit_next_or_overflow` has it.
type Entry = unsafe extern "C" fn(
    *const *const u8,
    usize,
    *const i64,
    *const ColumnArgument,
    *mut i64,
    usize,
    *mut usize,
    usize,
    *mut i64,
) -> i64;

/// The code depends on no table and no literal, so it can run again with others.
pub struct ProbingLoop {
    entry: Entry,
    layout: Layout,
    row: RowShape,
    /// The compiler that made it.
    pub generator: Generator,
    /// Holds the code `entry` points to, so it must live as long as `entry`.
    _code: CodeMemory,
}

impl ProbingLoop {
    pub fn compile(layout: Layout, row: RowShape, generator: Generator) -> Result<Self, Error> {
        let (address, code) =
            jit::compile(generator, |ctx, target| emit(ctx, target, &layout, &row))?;
        // SAFETY: `address` is a finished function with the signature that `emit`
        // sets, which is `Entry`: nine pointer-sized parameters, an i64 as the result,
        // and the target's default calling convention, which is the C one.
        let entry = unsafe { transmute::<*const u8, Entry>(address) };
        Ok(Self { entry, layout, row, generator, _code: code })
    }

    /// `Err` is the state that overflowed.
    pub fn run<'k>(
        &self,
        asterism: &Asterism,
        row: &Row,
        key: &'k Key<'k>,
        expected: Option<usize>,
    ) -> Result<HashGroups<'k>, usize> {
        assert_eq!(row.shape, self.row);
        assert_eq!(key.layout(), self.layout);
        assert!(key.reads(asterism));
        let bytes = asterism.rows() * size_of::<i64>();
        let columns = addresses(
            asterism,
            &row.columns,
            &row.shape.kinds,
            &row.shape.nullable,
            &row.shape.through,
        );
        let key_columns = key.column_arguments();
        let mut groups = HashGroups::new(key, self.row.group_words(), expected);
        let words = if self.row.numbered { self.layout.width() } else { 0 };
        let length = (1 + words) * BATCH_ROWS;
        let mut positions = if self.row.split { vec![0; length] } else { vec![] };
        let mut at = 0;
        let mut returned = None;
        loop {
            let mask = groups.mask();
            let mut room = groups.room();
            let slots = groups.words_mut().as_mut_ptr();
            // SAFETY: `_code` keeps the code mapped. The loop reads `bytes` bytes from each
            // fact column of 8-byte values, and half as many from each column of u32 codes
            // or of positions. `addresses` and the assertions above checked that all have
            // that many rows, and are of the kinds that the code was generated for. A
            // dimension's column, which the shape or the layout reads through positions, it
            // reads only at the row a position names: `Asterism::new` made each below the
            // rows of the dimension's table, whose columns `addresses` checked have that
            // many, as a key's come from that table: the assertion above checked that the
            // key reads this asterism. For each column that the shape or the layout has
            // with nulls, it reads the word of each row's bit from a validity of a bit per
            // row of the column's table: `addresses` checked those of the row's columns,
            // and a key's come from its table, whose validity has a bit for every row.
            // There is a literal for each comparison of the shape, and `key_columns`
            // describes each column of a key with the layout of the code. The loop starts
            // at `at`, which is 0 or a row it returned. Slots are as wide as the code has
            // them, and every index is masked with their number less one, a power of two
            // less one, so it stays inside. It writes only to slots, to `room`, and if it
            // collects rows first to `positions`, at most `BATCH_ROWS` of them, which is
            // its length then, and if it numbers them as many of each key word after those,
            // as many times more as the key has words, and to a stack slot of its own
            // frame. Without a filter it takes each batch's own rows, which end at
            // `bytes`, in place of offsets.
            let status = unsafe {
                let (columns, literals) = (columns.as_ptr(), row.literals.as_ptr());
                let (key_columns, positions) = (key_columns.as_ptr(), positions.as_mut_ptr());
                let room = &mut room;
                (self.entry)(
                    columns,
                    bytes,
                    literals,
                    key_columns,
                    slots,
                    mask,
                    room,
                    at,
                    positions,
                )
            };
            at = usize::try_from(status).map_err(|_| overflowed_state(status))?;
            debug_assert!(groups.is_consistent(), "the loop and `groups` look in other places");
            if at == bytes {
                // `groups` has not counted what the loop added last, but grows no more.
                return Ok(groups);
            }
            debug_assert_ne!(returned, Some(at), "no room though the table just grew");
            returned = Some(at);
            groups.make_room();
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
/// absent:   if passes: new else: head(at)
/// new:      if *room == 0: return at
///           *room -= 1; slots[index].key = key(at); jump add
/// done:     return bytes
/// overflow: return which sum it was
/// ```
///
/// If the loop skips rows that fail, `body` begins with a branch that takes them to `head`,
/// and `passes` is true in the rest. If it collects rows first, `head` is replaced by:
///
/// ```text
/// batch(first): if first < bytes: fill else: done
/// fill:     end = min(first + 1024 rows, bytes); jump test(first, 0)
/// test(at, n): if at < end: keep else: take(0)
/// keep:     positions[n] = at; test(at + 8, n + passes)
/// take(i):  if i < n: body else: batch(end)
/// body:     at = positions[i]; ... as below, going on at take(i + 1)
/// ```
///
/// `update` is what a row does to the count and states of its group: see `aggregates`.
/// If there is no room for a new group the loop returns, and is entered again at the same
/// row once the table has grown. With a call instead, registers would have to survive it.
///
/// `key(at)` is what `Layout::emit` makes of the group-by columns: one word or more, compared
/// without a branch between them, as they are in one slot.
///
/// The key is compared before the count, as it nearly always matches. A key of zeros also
/// matches a free slot, which is where its group belongs.
fn emit(ctx: &mut Context, target: TargetFrontendConfig, layout: &Layout, row: &RowShape) {
    let pointer = target.pointer_type();
    ctx.func.signature.params.extend([AbiParam::new(pointer); 9]);
    ctx.func.signature.returns.push(AbiParam::new(types::I64));
    let row_bytes = size_of::<i64>() as i64;
    let memory = MemFlagsData::trusted();
    let mut builder_ctx = FunctionBuilderContext::new();
    let mut b = FunctionBuilder::new(&mut ctx.func, &mut builder_ctx);
    let [entry, head, body, probe, add] = [(); 5].map(|()| b.create_block());
    let cold @ [other, absent, done, new, claim, full] = [(); 6].map(|()| b.create_block());
    for block in cold {
        b.set_cold_block(block);
    }

    b.append_block_params_for_function_params(entry);
    let [columns, bytes, literals, key_columns, slots, mask, room, start, positions] =
        b.block_params(entry)[..]
    else {
        unreachable!("the signature has nine parameters")
    };

    b.switch_to_block(entry);
    // A slot is a group, its count and states, and then the key.
    let group_words = row.group_words();
    let group_types = row.group_types();
    let code = RowCode::new(&mut b, row, columns, literals, false);
    let key_list = key_columns;
    let key_columns = RefCell::new(layout.emit_columns(&mut b, key_list));
    let factors = |b: &mut FunctionBuilder| {
        let mut constant = |factor: u64| b.ins().iconst(types::I64, factor as i64);
        let mix_factors = MIX.map(|(shift, factor)| (shift, constant(factor)));
        let word_factors: Vec<_> = (1..layout.width()).map(|word| constant(factor(word))).collect();
        (mix_factors, word_factors)
    };
    // Made before the loop, as they would otherwise be rebuilt on every row; a loop that
    // collects rows makes them at the start of the loop that takes them.
    let one_pass_factors = (!row.split).then(|| factors(&mut b));
    // A row goes on to the next at `go_on` with `after`: `head` with the row, or in a loop
    // that collects rows first, `take` with the position after its own.
    debug_assert!(!(row.split && row.skips), "a loop that collects rows first skips none");
    let numbered = row.numbered;
    let fresh = row.split.then(|| {
        let kept = [
            (columns, Kept::Columns),
            (literals, Kept::Literals),
            (positions, Kept::Positions),
            (bytes, Kept::Bytes),
            (key_list, Kept::KeyColumns),
            (slots, Kept::Slots),
            (mask, Kept::Mask),
            (room, Kept::Room),
        ];
        Fresh::new(&mut b, &kept)
    });
    // The probe's own values, made at the start of the loop that takes collected rows.
    let taking = RefCell::new(None);
    let at_start = |b: &mut FunctionBuilder, start: Start| {
        let fresh = fresh.as_ref().expect("only a loop with `fresh` has a start");
        if start == Start::Numbering || !numbered {
            let list = fresh.load(b, Kept::KeyColumns);
            *key_columns.borrow_mut() = layout.emit_columns(b, list);
        }
        if start == Start::Taking {
            let [positions, slots, mask] =
                [Kept::Positions, Kept::Slots, Kept::Mask].map(|place| fresh.load(b, place));
            *taking.borrow_mut() = Some((positions, slots, mask, factors(b)));
        }
    };
    let (row, at, go_on, after) = if let Some(fresh) = &fresh {
        let number = |b: &mut FunctionBuilder, at| layout.emit(b, &key_columns.borrow(), at);
        let number = numbered.then_some(&number as &Number);
        let collected = code.emit_collected(
            &mut b,
            (start, bytes, positions),
            done,
            &[],
            number,
            Some((fresh, &at_start)),
        );
        (collected.row, collected.at, collected.go_on, collected.after)
    } else {
        let before = b.ins().iadd_imm_s(start, -row_bytes);
        b.ins().jump(head, &[before.into()]);

        b.switch_to_block(head);
        let before = b.append_block_param(head, pointer);
        let at = b.ins().iadd_imm_s(before, row_bytes);
        let more = b.ins().icmp(IntCC::UnsignedLessThan, at, bytes);
        b.ins().brif(more, body, &[], done, &[]);

        b.switch_to_block(body);
        (code.filter(&mut b, at, head, &[at.into()]), at, head, at)
    };
    let (positions, slots, mask, (mix_factors, word_factors)) = match taking.take() {
        Some(taking) => taking,
        None => (positions, slots, mask, one_pass_factors.expect("made for the one-pass loop")),
    };
    let words = if numbered {
        // `after` is one past the row's place among those collected.
        let place = b.ins().ishl_imm_u(after, i64::from(row_bytes.ilog2()));
        let place = b.ins().iadd(positions, place);
        let offset = |word: i32| word * NUMBERS_AFTER - row_bytes as i32;
        let words = 1..=layout.width() as i32;
        words.map(|word| b.ins().load(types::I64, memory, place, offset(word))).collect()
    } else {
        layout.emit(&mut b, &key_columns.borrow(), at)
    };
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
    emit_next_or_overflow(&mut b, overflowed, go_on, &[after.into()]);

    b.switch_to_block(other);
    let count_at = (COUNT * size_of::<i64>()) as i32;
    let taken = b.ins().load(types::I64, memory, slot, count_at);
    let next = b.ins().iadd_imm_s(index, 1);
    let next = b.ins().band(next, mask);
    b.ins().brif(taken, probe, &[next.into()], absent, &[]);

    b.switch_to_block(absent);
    match row.passes {
        Some(passes) => b.ins().brif(passes, new, &[], go_on, &[after.into()]),
        None => b.ins().jump(new, &[]),
    };

    b.switch_to_block(new);
    let room = fresh.as_ref().map_or(room, |fresh| fresh.load(&mut b, Kept::Room));
    let left = b.ins().load(pointer, memory, room, 0);
    b.ins().brif(left, claim, &[], full, &[]);

    b.switch_to_block(claim);
    let left = b.ins().iadd_imm_s(left, -1);
    b.ins().store(memory, left, room, 0);
    for (offset, &word) in (group_words..).zip(&words) {
        b.ins().store(memory, word, slot, (offset * size_of::<i64>()) as i32);
    }
    b.ins().jump(add, &[]);

    b.switch_to_block(full);
    b.ins().return_(&[at]);

    b.switch_to_block(done);
    let bytes = fresh.as_ref().map_or(bytes, |fresh| fresh.load(&mut b, Kept::Bytes));
    b.ins().return_(&[bytes]);

    b.seal_all_blocks();
    b.finalize(target);
}
