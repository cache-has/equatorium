//! Generates, owns and calls the machine code of the loops that keep their results in
//! registers or in an array.

use std::mem::transmute;
use std::ptr;

use cranelift::codegen::Context;
use cranelift::codegen::ir::BlockArg;
use cranelift::codegen::isa::TargetFrontendConfig;
use cranelift::prelude::*;

use super::aggregates::{
    emit_load_words, emit_next_or_overflow, emit_store_words, emit_word_offset, overflowed_state,
};
use super::columns::addresses;
use super::groups::HashGroups;
use super::jit::{self, CodeMemory, Generator};
use super::key::{ColumnArgument, Key, Layout};
use super::row::{BATCH_ROWS, Collected, NUMBERS_AFTER, Number, Row, RowCode, RowShape};
use crate::{Asterism, Error};

/// The columns to read; length in bytes of those with 8-byte values; literals of the
/// filter; group-by columns, not read without a group-by; groups, an array or with
/// `HashTable` the one group of the first key; hash table, only for `HashTable`; room for
/// the offsets of a batch's rows that pass, only if the loop collects them first.
/// Returns `DONE` or that a sum overflowed, as `emit_next_or_overflow` has it.
type Entry = unsafe extern "C" fn(
    *const *const u8,
    usize,
    *const i64,
    *const ColumnArgument,
    *mut i64,
    *mut HashGroups,
    *mut i64,
) -> i64;

const DONE: i64 = 0;

/// Where the loop keeps the count and states of the groups.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Grouping {
    /// No group-by: one group, in registers.
    None,
    /// Each row updates its group's entry in an array. Slow when neighbouring rows
    /// share a group, as each then waits for the one before.
    InMemory,
    /// The current group is in registers, and goes back to its entry when the group
    /// changes. Slow when that is hard to predict.
    CurrentInRegisters,
    /// The same for a key that cannot index an array. A call to [`HashGroups`] finds
    /// the entry.
    HashTable,
}

/// The code depends on no table and no literal, so it can run again with others.
pub struct RegisterLoop {
    entry: Entry,
    grouping: Grouping,
    layout: Option<Layout>,
    row: RowShape,
    /// Holds the code `entry` points to, so it must live as long as `entry`.
    /// The compiler that made it.
    pub generator: Generator,
    _code: CodeMemory,
}

impl RegisterLoop {
    /// There is a key, and so a layout, unless `grouping` is `None`.
    pub fn compile(
        grouping: Grouping,
        layout: Option<Layout>,
        row: RowShape,
        generator: Generator,
    ) -> Result<Self, Error> {
        assert_eq!(grouping != Grouping::None, layout.is_some());
        let (address, code) = jit::compile(generator, |ctx, target| {
            emit(ctx, target, grouping, layout.as_ref(), &row)
        })?;
        // SAFETY: `address` is a finished function with the signature that `emit`
        // sets, which is `Entry`: seven pointer-sized parameters, an i64 as the result,
        // and the target's default calling convention, which is the C one.
        let entry = unsafe { transmute::<*const u8, Entry>(address) };
        Ok(Self { entry, grouping, layout, row, generator, _code: code })
    }

    /// The count and states of one group per number the key can be, in that order, or of
    /// a single one without a group-by or values. `Err` is the state that overflowed.
    pub fn run(
        &self,
        asterism: &Asterism,
        row: &Row,
        key: Option<&Key>,
    ) -> Result<Vec<i64>, usize> {
        assert!(self.grouping != Grouping::HashTable);
        assert_eq!(key.map(Key::layout), self.layout);
        let combinations = key.map_or(1, |key| {
            let combinations = key.combinations().and_then(|n| usize::try_from(n).ok());
            combinations.expect("such a key goes through the hash table")
        });
        // At least one: the loop may write entry 0 even if there are no rows.
        let mut groups = vec![0; combinations.max(1) * self.row.group_words()];
        // SAFETY: the loop writes entry 0 of `groups`, which always exists, and the
        // entry of each number it computes. `DictColumn` gives out no code without
        // storing its value, so every code is below the size of its dictionary. `Table`
        // is not changed after it found the range of each integer column, over the rows
        // with values, so every such integer is inside it. A null reads as its column's
        // null number, which in a digit is the one after the largest, below the base
        // (`Key::new`); a null row's stored 0 is never used. So every number is below
        // `combinations`.
        let status = unsafe { self.call(asterism, row, key, groups.as_mut_ptr(), ptr::null_mut()) };
        if status == DONE { Ok(groups) } else { Err(overflowed_state(status)) }
    }

    /// `run` with a hash table.
    pub fn run_hashed<'k>(
        &self,
        asterism: &Asterism,
        row: &Row,
        key: &'k Key<'k>,
        expected: Option<usize>,
    ) -> Result<HashGroups<'k>, usize> {
        assert!(self.grouping == Grouping::HashTable);
        assert_eq!(Some(key.layout()), self.layout);
        let mut groups = HashGroups::new(key, self.row.group_words(), expected);
        if asterism.rows() == 0 {
            return Ok(groups);
        }
        let current = groups.find_or_add(0);
        // SAFETY: there is at least one row. The loop writes only to the group that
        // `find_or_add` last returned, and only before it calls that again, so the
        // address is still good. Groups are as long as the code has them.
        let status = unsafe { self.call(asterism, row, Some(key), current, &mut groups) };
        if status == DONE { Ok(groups) } else { Err(overflowed_state(status)) }
    }

    /// # Safety
    ///
    /// `groups` must be valid for the writes of the loop that was generated, and
    /// `hash_table` for its calls.
    unsafe fn call(
        &self,
        asterism: &Asterism,
        row: &Row,
        key: Option<&Key>,
        groups: *mut i64,
        hash_table: *mut HashGroups,
    ) -> i64 {
        assert_eq!(row.shape, self.row);
        assert!(key.is_none_or(|key| key.reads(asterism)));
        let columns = addresses(
            asterism,
            &row.columns,
            &row.shape.kinds,
            &row.shape.nullable,
            &row.shape.through,
        );
        let key = key.map_or(vec![], Key::column_arguments);
        let bytes = asterism.rows() * size_of::<i64>();
        let length = if self.row.numbered { 2 * BATCH_ROWS } else { BATCH_ROWS };
        let mut positions = if self.row.split { vec![0; length] } else { vec![] };
        // SAFETY: `_code` keeps the code mapped. The loop reads `bytes` bytes from each
        // fact column of 8-byte values, and half as many from each column of u32 codes or
        // of positions. `addresses` and the assertion above checked that all have that many
        // rows, and are of the kinds that the code was generated for. A dimension's column,
        // which the shape or the layout reads through positions, it reads only at the row a
        // position names: `Asterism::new` made each below the rows of the dimension's
        // table, whose columns `addresses` checked have that many, as a key's come from
        // that table: the assertion above checked that the key reads this asterism. For
        // each column that the shape or the layout has with nulls, it reads the word of
        // each row's bit from a validity of a bit per row of the column's table:
        // `addresses` checked those of the row's columns, and a key's come from its table,
        // whose validity has a bit for every row. There is a literal for each comparison of
        // the shape, and `key` describes each column of a key with the layout of the code.
        // A loop that collects rows first writes at most `BATCH_ROWS` of them to
        // `positions`, which is then that long, and one that numbers them as many group
        // numbers after those, which is then twice that long. Without a filter it takes each
        // batch's own rows, which end at `bytes`, in place of offsets. The caller answers
        // for the rest.
        unsafe {
            let (columns, literals) = (columns.as_ptr(), row.literals.as_ptr());
            let positions = positions.as_mut_ptr();
            (self.entry)(columns, bytes, literals, key.as_ptr(), groups, hash_table, positions)
        }
    }
}

fn block_args(values: impl IntoIterator<Item = Value>) -> Vec<BlockArg> {
    values.into_iter().map(BlockArg::from).collect()
}

/// `group` stands for the count and all states of a group, and `update` for what a row
/// does to them: see `aggregates`. A row that fails changes nothing. If the loop skips such
/// rows, `body` begins with a branch that takes them to `head` with all else as it was,
/// and `passes` is true in the rest. If not, the filter is no branch, so that there is
/// none to mispredict (the predicated select of Boncz et al.: "MonetDB/X100", CIDR 2005).
/// Without a group-by the group stays in registers:
///
/// ```text
/// entry:    jump head(-8, zeros)
/// head(before, group):
///           at = before + 8; if at < bytes: body else: done
/// body:     new = update(group, at)
///           if overflow: overflow else: head(at, new)
/// done:     groups[0] = group; return DONE
/// overflow: return which sum it was
/// ```
///
/// `key(at)` is what `Layout::emit` makes of the group-by columns: one number. With
/// `InMemory`, `head` takes only `before`, `done` stores nothing, and `body` is:
///
/// ```text
/// body:     groups[key(at)] = update(groups[key(at)], at)
///           if overflow: overflow else: head(at)
/// ```
///
/// or, if it collects rows first, `head` is replaced by the loops of
/// `RowCode::emit_collected` and a row goes on to the next position. If it also numbers
/// them, `key(at)` is read from where `emit_collected` wrote it.
///
/// With `CurrentInRegisters`, `head` also takes `current`, the address that `group`
/// belongs to. It starts as `groups[0]`, whose entry is still all zeros. `done`
/// stores to `current`, and `body` is:
///
/// ```text
/// body:     next = &groups[key(at)]
///           if next == current: add(group) else: switch
/// switch:   *current = group; jump add(*next)
/// add(group):
///           new = update(group, at)
///           if overflow: overflow else: head(at, new, next)
/// ```
///
/// With `HashTable`, `key(at)` is one word or more, compared without a branch between
/// them. `head` takes `current_key` as well. It starts as `key(0)`, and
/// `current` as that key's group. `body` is:
///
/// ```text
/// body:     if passes & (key(at) != current_key): switch
///           else: add(group, current, current_key)
/// switch:   *current = group
///           next = find_or_add(table, row of at), or find_or_add_word(table, key(at))
///           jump add(*next, next, key(at))
/// add(group, current, current_key):
///           new = update(group, at)
///           if overflow: overflow else: head(at, new, current, current_key)
/// ```
///
/// A row that fails never looks up its group: updating the current one instead
/// changes nothing. The store must come before the call, which may move the groups.
///
/// `at` starts one row early so that `head` can step it: each row then takes one jump,
/// back to `head`, plus two where the group in registers changes.
fn emit(
    ctx: &mut Context,
    target: TargetFrontendConfig,
    grouping: Grouping,
    layout: Option<&Layout>,
    row: &RowShape,
) {
    let (row_split, numbered) = (row.split, row.numbered);
    let pointer = target.pointer_type();
    let address = AbiParam::new(pointer);
    ctx.func.signature.params.extend([address; 7]);
    ctx.func.signature.returns.push(AbiParam::new(types::I64));
    let row_bytes = size_of::<i64>() as i64;
    let mut builder_ctx = FunctionBuilderContext::new();
    let mut b = FunctionBuilder::new(&mut ctx.func, &mut builder_ctx);
    let [entry, head, body, done] = [(); 4].map(|()| b.create_block());
    // Cold blocks are placed after the loop, so staying in it needs no extra jump.
    b.set_cold_block(done);

    b.append_block_params_for_function_params(entry);
    let [columns, bytes, literals, key_columns, groups, table, positions] =
        b.block_params(entry)[..]
    else {
        unreachable!("the signature has seven parameters")
    };

    b.switch_to_block(entry);
    let start = b.ins().iconst(pointer, -row_bytes);
    let zero = b.ins().iconst(types::I64, 0);
    let group_types = row.group_types();
    let group_words = row.group_words();
    let code = RowCode::new(&mut b, row, columns, literals, grouping == Grouping::None);
    let key = layout.map(|layout| (layout, layout.emit_columns(&mut b, key_columns)));
    let key_words = layout.map_or(0, Layout::width);
    let emit_key = |b: &mut FunctionBuilder, at| {
        let (layout, columns) = key.as_ref().expect("checked in `compile`");
        layout.emit(b, columns, at)
    };
    let mut first = vec![start];
    if grouping != Grouping::InMemory {
        first.extend(code.zeros());
    }
    if matches!(grouping, Grouping::CurrentInRegisters | Grouping::HashTable) {
        first.push(groups);
    }
    if grouping == Grouping::HashTable {
        first.extend(emit_key(&mut b, zero));
    }
    let parameters = |b: &mut FunctionBuilder, block, types: &[Type]| -> Vec<Value> {
        types.iter().map(|&ty| b.append_block_param(block, ty)).collect()
    };
    let key_types = vec![types::I64; key_words];
    // A row goes on to the next at `go_on` with `after`: `head` with the row, or in a loop
    // that collects rows first, the position after its own.
    // What `done` stores: the group in registers, if any.
    let mut at_done = vec![];
    let (group, current, current_key, at, row, go_on, after) = if row.split {
        let one_group = grouping == Grouping::None;
        assert!(
            one_group || grouping == Grouping::InMemory,
            "a loop of this grouping collects no rows"
        );
        let from = b.ins().iconst(pointer, 0);
        let carried = if one_group { code.zeros() } else { vec![] };
        let number = |b: &mut FunctionBuilder, at| vec![emit_key(b, at)[0]];
        let number = numbered.then_some(&number as &Number);
        let collected =
            code.emit_collected(&mut b, (from, bytes, positions), done, &carried, number, None);
        at_done = collected.at_done;
        let Collected { row, at, go_on, after, states, .. } = collected;
        (states, groups, vec![], at, row, go_on, after)
    } else {
        b.ins().jump(head, &block_args(first));
        b.switch_to_block(head);
        let before = b.append_block_param(head, pointer);
        let group = if grouping == Grouping::InMemory {
            vec![]
        } else {
            parameters(&mut b, head, &group_types)
        };
        let current = match grouping {
            Grouping::CurrentInRegisters | Grouping::HashTable => {
                b.append_block_param(head, pointer)
            }
            _ => groups,
        };
        let current_key = if grouping == Grouping::HashTable {
            parameters(&mut b, head, &key_types)
        } else {
            vec![]
        };
        let at = b.ins().iadd_imm_s(before, row_bytes);
        let more = b.ins().icmp(IntCC::UnsignedLessThan, at, bytes);
        b.ins().brif(more, body, &[], done, &[]);

        b.switch_to_block(body);
        // What `head` takes if the row changes nothing.
        let mut unchanged = vec![at];
        unchanged.extend(&group);
        if matches!(grouping, Grouping::CurrentInRegisters | Grouping::HashTable) {
            unchanged.push(current);
        }
        unchanged.extend(&current_key);
        let row = code.filter(&mut b, at, head, &block_args(unchanged));
        (group, current, current_key, at, row, head, at)
    };
    let entry_of_key = |b: &mut FunctionBuilder| {
        // A key that indexes an array is one word.
        let number = if numbered {
            // `after` is one past the row's place among those collected.
            let place = b.ins().ishl_imm_u(after, i64::from(row_bytes.ilog2()));
            let place = b.ins().iadd(positions, place);
            let offset = NUMBERS_AFTER - row_bytes as i32;
            b.ins().load(types::I64, MemFlagsData::trusted(), place, offset)
        } else {
            emit_key(b, at)[0]
        };
        let offset = emit_word_offset(b, number, group_words);
        b.ins().iadd(groups, offset)
    };
    // The group to update, and what `head` takes after it.
    let (old, belongs_to) = match grouping {
        Grouping::None => (group.clone(), vec![]),
        Grouping::InMemory => {
            let entry = entry_of_key(&mut b);
            let old = emit_load_words(&mut b, entry, &group_types);
            let (new, overflowed) = code.update(&mut b, &row, &old);
            emit_store_words(&mut b, entry, &new);
            emit_next_or_overflow(&mut b, overflowed, go_on, &[after.into()]);
            (vec![], vec![])
        }
        Grouping::CurrentInRegisters => {
            let next = entry_of_key(&mut b);
            let [switch, add] = [(); 2].map(|()| b.create_block());
            b.set_cold_block(switch);
            let same = b.ins().icmp(IntCC::Equal, next, current);
            b.ins().brif(same, add, &block_args(group.clone()), switch, &[]);

            b.switch_to_block(switch);
            emit_store_words(&mut b, current, &group);
            let stored = emit_load_words(&mut b, next, &group_types);
            b.ins().jump(add, &block_args(stored));

            b.switch_to_block(add);
            (parameters(&mut b, add, &group_types), vec![next])
        }
        Grouping::HashTable => {
            let [switch, add] = [(); 2].map(|()| b.create_block());
            b.set_cold_block(switch);
            let key = emit_key(&mut b, at);
            let differs = key.iter().zip(&current_key);
            let differs: Vec<_> =
                differs.map(|(&new, &old)| b.ins().icmp(IntCC::NotEqual, new, old)).collect();
            let differs = differs.into_iter().reduce(|any, word| b.ins().bor(any, word));
            let differs = differs.expect("a key has at least one word");
            let leave = row.passes.map_or(differs, |passes| b.ins().band(passes, differs));
            let stay = group.iter().copied().chain([current]).chain(current_key);
            b.ins().brif(leave, switch, &[], add, &block_args(stay));

            b.switch_to_block(switch);
            emit_store_words(&mut b, current, &group);
            let mut signature = Signature::new(target.default_call_conv);
            signature.params.extend([address; 2]);
            signature.returns.push(address);
            let signature = b.import_signature(signature);
            let (function, argument) = if let [word] = key[..] {
                let find: for<'a> extern "C" fn(&'a mut HashGroups<'static>, i64) -> _ =
                    HashGroups::find_or_add_word;
                (find as usize, word)
            } else {
                let find: for<'a> extern "C" fn(&'a mut HashGroups<'static>, usize) -> _ =
                    HashGroups::find_or_add;
                (find as usize, b.ins().ushr_imm_u(at, i64::from(row_bytes.ilog2())))
            };
            let function = b.ins().iconst(pointer, function as i64);
            let call = b.ins().call_indirect(signature, function, &[table, argument]);
            let next = b.inst_results(call)[0];
            let stored = emit_load_words(&mut b, next, &group_types);
            let switched = stored.into_iter().chain([next]).chain(key);
            b.ins().jump(add, &block_args(switched));

            b.switch_to_block(add);
            let old = parameters(&mut b, add, &group_types);
            let next = b.append_block_param(add, pointer);
            let key = parameters(&mut b, add, &key_types);
            (old, [next].into_iter().chain(key).collect())
        }
    };
    if grouping != Grouping::InMemory {
        let (new, overflowed) = code.update(&mut b, &row, &old);
        let arguments = [after].into_iter().chain(new).chain(belongs_to);
        emit_next_or_overflow(&mut b, overflowed, go_on, &block_args(arguments));
    }

    b.switch_to_block(done);
    let group = if row_split { &at_done } else { &group };
    emit_store_words(&mut b, current, group);
    let status = b.ins().iconst(types::I64, DONE);
    b.ins().return_(&[status]);

    b.seal_all_blocks();
    b.finalize(target);
}
