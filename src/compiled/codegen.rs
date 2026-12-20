//! Generates, owns and calls the machine code for one filtered sum, grouped or not.

use std::mem::{offset_of, transmute};
use std::ptr;

use cranelift::codegen::Context;
use cranelift::codegen::ir::BlockArg;
use cranelift::codegen::isa::TargetFrontendConfig;
use cranelift::prelude::*;

use super::groups::HashGroups;
use super::jit::{self, CodeMemory};
use super::key::{ColumnArgument, Key, Layout};
use crate::{CmpOp, Error};

/// Filter column, sum column, length of each in bytes, literal of the filter, group-by
/// columns, groups, hash table. The group-by columns are not read without a group-by. The groups are an
/// array, or with `HashTable` the one group of the first key. Only `HashTable` uses
/// the last parameter. Returns one of the statuses below.
type Entry = unsafe extern "C" fn(
    *const i64,
    *const i64,
    usize,
    i64,
    *const ColumnArgument,
    *mut Group,
    *mut HashGroups,
) -> i64;

const DONE: i64 = 0;
const OVERFLOW: i64 = 1;

/// Generated code reads and writes this, so its layout is fixed.
#[repr(C)]
#[derive(Clone, Default)]
pub struct Group {
    pub sum: i64,
    /// 1 once a row has passed the filter, else 0. A sum of 0 does not tell.
    pub passed: i64,
}

/// Where the loop keeps the sums.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Grouping {
    /// No group-by: one sum, in registers.
    None,
    /// Each row adds to its group's entry. Slow when neighbouring rows share a
    /// group, as each then waits for the one before.
    InMemory,
    /// The current group's sum is in registers, and goes back to its entry when the
    /// group changes. Slow when that is hard to predict.
    CurrentInRegisters,
    /// The same for a key that cannot index an array, whose entry a call to [`HashGroups`] finds.
    HashTable,
}

/// The code depends on no table and no literal, so it can run again with others.
pub struct FilteredSum {
    entry: Entry,
    grouping: Grouping,
    layout: Option<Layout>,
    /// Holds the code `entry` points to, so it must live as long as `entry`.
    _code: CodeMemory,
}

impl FilteredSum {
    /// There is a key, and so a layout, unless `grouping` is `None`.
    pub fn compile(op: CmpOp, grouping: Grouping, layout: Option<Layout>) -> Result<Self, Error> {
        assert_eq!(grouping != Grouping::None, layout.is_some());
        let (address, code) =
            jit::compile(|ctx, target| emit(ctx, target, op, grouping, layout.as_ref()))?;
        // SAFETY: `address` is a finished function with the signature that `emit`
        // sets, which is `Entry`: the literal is an i64 and the six others are
        // pointer-sized, the result is an i64, and the calling convention is the
        // target's default, which is the C one.
        let entry = unsafe { transmute::<*const u8, Entry>(address) };
        Ok(Self { entry, grouping, layout, _code: code })
    }

    /// One group per number the key can be, indexed by it, or a single one without a
    /// group-by or values. `None` if a sum overflowed.
    pub fn run(
        &self,
        filter: &[i64],
        literal: i64,
        sum: &[i64],
        key: Option<&Key>,
    ) -> Option<Vec<Group>> {
        assert_eq!(filter.len(), sum.len());
        assert!(self.grouping != Grouping::HashTable);
        assert_eq!(key.map(Key::layout), self.layout);
        assert!(key.is_none_or(|key| key.rows() == filter.len()));
        let combinations = key.map_or(1, |key| {
            let combinations = key.combinations().and_then(|n| usize::try_from(n).ok());
            combinations.expect("such a key goes through the hash table")
        });
        // At least one: the loop may write entry 0 even if there are no rows.
        let mut groups = vec![Group::default(); combinations.max(1)];
        let columns = key.map_or(vec![], Key::column_arguments);
        // SAFETY: `_code` keeps the code mapped. The loop reads `size_of_val`
        // bytes from each i64 column, which is exactly its length, and half as
        // many from each column of u32 codes, which has as many rows. `columns` describes
        // each column of a key with the layout that the code was generated for.
        // It writes only to `groups`: entry 0, which always exists, and the entry
        // of each number it computes. `DictColumn` gives out no code without storing
        // its value, so every code is below the size of its dictionary, and every
        // number below `combinations`.
        let status = unsafe {
            (self.entry)(
                filter.as_ptr(),
                sum.as_ptr(),
                size_of_val(filter),
                literal,
                columns.as_ptr(),
                groups.as_mut_ptr(),
                ptr::null_mut(),
            )
        };
        finished(status).then_some(groups)
    }

    /// `run` with a hash table.
    pub fn run_hashed<'k>(
        &self,
        filter: &[i64],
        literal: i64,
        sum: &[i64],
        key: &'k Key<'k>,
    ) -> Option<HashGroups<'k>> {
        assert!(self.grouping == Grouping::HashTable);
        assert_eq!(Some(key.layout()), self.layout);
        assert_eq!(filter.len(), sum.len());
        assert_eq!(filter.len(), key.rows());
        let mut groups = HashGroups::new(key);
        if filter.is_empty() {
            return Some(groups);
        }
        let current = groups.find_or_add(0);
        let columns = key.column_arguments();
        // SAFETY: `_code` keeps the code mapped. The loop reads `size_of_val`
        // bytes from each i64 column, and half as many from each column of u32
        // codes. All have one length, which is at least one row. `columns`
        // describes each column of a key with the layout that the code was generated for. It
        // writes only to the group `find_or_add` last returned, and only before it
        // calls that again, so the address is still good.
        let status = unsafe {
            (self.entry)(
                filter.as_ptr(),
                sum.as_ptr(),
                size_of_val(filter),
                literal,
                columns.as_ptr(),
                current,
                &mut groups,
            )
        };
        finished(status).then_some(groups)
    }
}

/// False if a sum overflowed.
fn finished(status: i64) -> bool {
    match status {
        DONE => true,
        OVERFLOW => false,
        _ => unreachable!("the generated code returns only these two"),
    }
}

fn block_args(values: impl IntoIterator<Item = Value>) -> Vec<BlockArg> {
    values.into_iter().map(BlockArg::from).collect()
}

/// Without a group-by, the sum and the flag stay in registers:
///
/// ```text
/// entry:    jump head(-8, 0, 0)
/// head(before, total, passed):
///           at = before + 8; if at < bytes: body else: done
/// body:     passes = filter[at] op literal
///           new = total + (passes ? sum[at] : 0)
///           if overflow: overflow else: head(at, new, passed | passes)
/// done:     groups[0] = { total, passed }; return DONE
/// overflow: return OVERFLOW
/// ```
///
/// `key(at)` is what `Layout::emit` makes of the group-by columns: one number. With
/// `InMemory`, `head` takes only `before`, `done` stores nothing, and `body` is:
///
/// ```text
/// body:     passes = filter[at] op literal
///           group = groups[key(at)]
///           group.sum += passes ? sum[at] : 0
///           group.passed |= passes
///           if overflow: overflow else: head(at)
/// ```
///
/// With `CurrentInRegisters`, `head` also takes `current`, the address of the group
/// that `total` and `passed` belong to. It starts as `groups[0]`, whose entry is still
/// all zeros. `done` stores to `current`, and `body` is:
///
/// ```text
/// body:     passes = filter[at] op literal
///           group = &groups[key(at)]
///           if group == current: add(total, passed) else: switch
/// switch:   *current = { total, passed }; jump add(group.sum, group.passed)
/// add(total, passed):
///           new = total + (passes ? sum[at] : 0)
///           if overflow: overflow else: head(at, new, passed | passes, group)
/// ```
///
/// With `HashTable`, `key(at)` is one word or more, compared without a branch between
/// them. `head` takes `current_key` as well. It starts as `key(0)`, and
/// `current` as that key's group. `body` is:
///
/// ```text
/// body:     passes = filter[at] op literal
///           if passes & (key(at) != current_key): switch
///           else: add(total, passed, current, current_key)
/// switch:   *current = { total, passed }
///           group = find_or_add(table, row of at), or find_or_add_word(table, key(at))
///           jump add(group.sum, 0, group, key(at))
/// add(total, passed, current, current_key):
///           new = total + (passes ? sum[at] : 0)
///           if overflow: overflow else: head(at, new, passed | passes, current, current_key)
/// ```
///
/// A row that fails never looks up its group: adding 0 to the current one instead
/// changes nothing. The store must come before the call, which may move the groups.
///
/// The filter alone is not a branch, so there is none to mispredict (the predicated
/// select of Boncz et al.: "MonetDB/X100", CIDR 2005). A row that fails adds 0,
/// so only rows that pass can overflow. `at` starts one row early so that `head`
/// can step it: each row then takes one jump, back to `head`, plus two where the
/// group in registers changes.
fn emit(
    ctx: &mut Context,
    target: TargetFrontendConfig,
    op: CmpOp,
    grouping: Grouping,
    layout: Option<&Layout>,
) {
    let pointer = target.pointer_type();
    let [address, word] = [pointer, types::I64].map(AbiParam::new);
    let parameters = [address, address, address, word, address, address, address];
    ctx.func.signature.params.extend(parameters);
    ctx.func.signature.returns.push(AbiParam::new(types::I64));
    let row_bytes = size_of::<i64>() as i64;
    let sum_offset = offset_of!(Group, sum) as i32;
    let passed_offset = offset_of!(Group, passed) as i32;
    let memory = MemFlagsData::trusted();
    let mut builder_ctx = FunctionBuilderContext::new();
    let mut b = FunctionBuilder::new(&mut ctx.func, &mut builder_ctx);
    let [entry, head, body, done, overflow] = [(); 5].map(|()| b.create_block());
    // Cold blocks are placed after the loop, so staying in it needs no extra jump.
    b.set_cold_block(done);
    b.set_cold_block(overflow);

    b.append_block_params_for_function_params(entry);
    let [filter, sum, bytes, literal, columns, groups, table] = b.block_params(entry)[..] else {
        unreachable!("the signature has seven parameters")
    };

    b.switch_to_block(entry);
    let start = b.ins().iconst(pointer, -row_bytes);
    let zero = b.ins().iconst(types::I64, 0);
    let width = layout.map_or(0, Layout::width);
    let key = layout.map(|layout| (layout, layout.emit_columns(&mut b, columns)));
    let emit_key = |b: &mut FunctionBuilder, at| {
        let (layout, columns) = key.as_ref().expect("checked in `compile`");
        layout.emit(b, columns, at)
    };
    let mut first = match grouping {
        Grouping::None => vec![start, zero, zero],
        Grouping::InMemory => vec![start],
        Grouping::CurrentInRegisters | Grouping::HashTable => vec![start, zero, zero, groups],
    };
    if grouping == Grouping::HashTable {
        first.extend(emit_key(&mut b, zero));
    }
    b.ins().jump(head, &block_args(first));

    b.switch_to_block(head);
    let before = b.append_block_param(head, pointer);
    let in_registers = (grouping != Grouping::InMemory)
        .then(|| [(); 2].map(|()| b.append_block_param(head, types::I64)));
    let current = match grouping {
        Grouping::CurrentInRegisters | Grouping::HashTable => b.append_block_param(head, pointer),
        _ => groups,
    };
    let current_key = (grouping == Grouping::HashTable).then(|| -> Vec<_> {
        (0..width).map(|_| b.append_block_param(head, types::I64)).collect()
    });
    let at = b.ins().iadd_imm_s(before, row_bytes);
    let more = b.ins().icmp(IntCC::UnsignedLessThan, at, bytes);
    b.ins().brif(more, body, &[], done, &[]);

    b.switch_to_block(body);
    let address = b.ins().iadd(filter, at);
    let value = b.ins().load(types::I64, memory, address, 0);
    let passes = b.ins().icmp(jit::condition(op), value, literal);
    let address = b.ins().iadd(sum, at);
    let value = b.ins().load(types::I64, memory, address, 0);
    let value = b.ins().select(passes, value, zero);
    let passes_i64 = b.ins().uextend(types::I64, passes);
    let group = if matches!(grouping, Grouping::None | Grouping::HashTable) {
        current
    } else {
        // A key that indexes an array is one word.
        let number = emit_key(&mut b, at)[0];
        // A `Group` is 16 bytes, so its offset is a shift and not a multiplication.
        let group_at = b.ins().ishl_imm_u(number, i64::from(size_of::<Group>().ilog2()));
        b.ins().iadd(groups, group_at)
    };
    if let Some([total, passed]) = in_registers {
        let (old_total, old_passed, now_current) = if let Some(current_key) = current_key {
            let [switch, add] = [(); 2].map(|()| b.create_block());
            b.set_cold_block(switch);
            let key = emit_key(&mut b, at);
            let words = key.iter().zip(&current_key);
            let differs: Vec<_> =
                words.map(|(&new, &old)| b.ins().icmp(IntCC::NotEqual, new, old)).collect();
            let differs = differs.into_iter().reduce(|any, word| b.ins().bor(any, word));
            let leave = b.ins().band(passes, differs.expect("a key has at least one word"));
            let stay = [total, passed, current].into_iter().chain(current_key);
            b.ins().brif(leave, switch, &[], add, &block_args(stay));

            b.switch_to_block(switch);
            b.ins().store(memory, total, current, sum_offset);
            b.ins().store(memory, passed, current, passed_offset);
            let mut signature = Signature::new(target.default_call_conv);
            signature.params.extend([AbiParam::new(pointer); 2]);
            signature.returns.push(AbiParam::new(pointer));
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
            let group = b.inst_results(call)[0];
            let stored_total = b.ins().load(types::I64, memory, group, sum_offset);
            // The row that led here passes, so it sets the flag itself.
            let switched = [stored_total, zero, group].into_iter().chain(key);
            b.ins().jump(add, &block_args(switched));

            b.switch_to_block(add);
            let [total, passed] = [(); 2].map(|()| b.append_block_param(add, types::I64));
            let group = b.append_block_param(add, pointer);
            let key = (0..width).map(|_| b.append_block_param(add, types::I64));
            (total, passed, [group].into_iter().chain(key).collect())
        } else if grouping == Grouping::None {
            (total, passed, vec![])
        } else {
            let [switch, add] = [(); 2].map(|()| b.create_block());
            b.set_cold_block(switch);
            let same = b.ins().icmp(IntCC::Equal, group, current);
            b.ins().brif(same, add, &[total.into(), passed.into()], switch, &[]);

            b.switch_to_block(switch);
            b.ins().store(memory, total, current, sum_offset);
            b.ins().store(memory, passed, current, passed_offset);
            let stored_total = b.ins().load(types::I64, memory, group, sum_offset);
            let stored_passed = b.ins().load(types::I64, memory, group, passed_offset);
            b.ins().jump(add, &[stored_total.into(), stored_passed.into()]);

            b.switch_to_block(add);
            let [total, passed] = [(); 2].map(|()| b.append_block_param(add, types::I64));
            (total, passed, vec![group])
        };
        let (new_total, overflowed) = b.ins().sadd_overflow(old_total, value);
        let new_passed = b.ins().bor(old_passed, passes_i64);
        let next = [at, new_total, new_passed].into_iter().chain(now_current);
        b.ins().brif(overflowed, overflow, &[], head, &block_args(next));

        b.switch_to_block(done);
        b.ins().store(memory, total, current, sum_offset);
        b.ins().store(memory, passed, current, passed_offset);
    } else {
        let total = b.ins().load(types::I64, memory, group, sum_offset);
        let (total, overflowed) = b.ins().sadd_overflow(total, value);
        b.ins().store(memory, total, group, sum_offset);
        let passed = b.ins().load(types::I64, memory, group, passed_offset);
        let passed = b.ins().bor(passed, passes_i64);
        b.ins().store(memory, passed, group, passed_offset);
        b.ins().brif(overflowed, overflow, &[], head, &[at.into()]);

        b.switch_to_block(done);
    }
    let status = b.ins().iconst(types::I64, DONE);
    b.ins().return_(&[status]);

    b.switch_to_block(overflow);
    let status = b.ins().iconst(types::I64, OVERFLOW);
    b.ins().return_(&[status]);

    b.seal_all_blocks();
    b.finalize(target);
}
