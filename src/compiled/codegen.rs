//! Generates, owns and calls the machine code for one filtered sum, grouped by one
//! column or not at all.

use std::mem::{ManuallyDrop, offset_of, transmute};
use std::ptr;

use cranelift::codegen::Context;
use cranelift::codegen::ir::BlockArg;
use cranelift::codegen::isa::TargetFrontendConfig;
use cranelift::jit::{JITBuilder, JITModule};
use cranelift::module::{Module, ModuleError, default_libcall_names};
use cranelift::prelude::*;

use super::groups::HashGroups;
use crate::{CmpOp, DictColumn, Error};

/// Filter column, sum column, length of each in bytes, group-by column, groups,
/// hash table. The group-by column holds `u32` codes, or `i64` keys with
/// `Grouping::HashTable`, and is not read without a group-by. The groups are an
/// array, or with `HashTable` the one group of the first key. Only `HashTable` uses
/// the last parameter. Returns one of the statuses below.
type Entry = unsafe extern "C" fn(
    *const i64,
    *const i64,
    usize,
    *const u8,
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
#[derive(Clone, Copy, PartialEq)]
pub enum Grouping {
    /// No group-by: one sum, in registers.
    None,
    /// Each row adds to its group's entry. Slow when neighbouring rows share a
    /// group, as each then waits for the one before.
    InMemory,
    /// The current group's sum is in registers, and goes back to its entry when the
    /// group changes. Slow when that is hard to predict.
    CurrentInRegisters,
    /// The same for an `i64` key, whose entry a call to [`HashGroups`] finds.
    HashTable,
}

pub struct FilteredSum {
    entry: Entry,
    grouping: Grouping,
    /// Holds the code `entry` points to, so it must live as long as `entry`.
    _code: CodeMemory,
}

impl FilteredSum {
    pub fn compile(op: CmpOp, literal: i64, grouping: Grouping) -> Result<Self, Error> {
        Self::generate(op, literal, grouping).map_err(|e| Error::Codegen(e.to_string()))
    }

    fn generate(op: CmpOp, literal: i64, grouping: Grouping) -> Result<Self, Box<ModuleError>> {
        let module = JITModule::new(JITBuilder::new(default_libcall_names())?);
        let mut code = CodeMemory(ManuallyDrop::new(module));
        let module = &mut *code.0;

        let mut ctx = module.make_context();
        let target = module.target_config();
        ctx.func.signature.params.extend([AbiParam::new(target.pointer_type()); 6]);
        ctx.func.signature.returns.push(AbiParam::new(types::I64));
        emit(&mut ctx, target, op, literal, grouping);

        let id = module.declare_anonymous_function(&ctx.func.signature)?;
        module.define_function(id, &mut ctx)?;
        module.finalize_definitions()?;
        let address = module.get_finalized_function(id);
        // SAFETY: the function was just finalised, and the signature built above
        // is `Entry`: six pointer-sized parameters, one i64 result, and the
        // target's default calling convention, which is the C one.
        let entry = unsafe { transmute::<*const u8, Entry>(address) };
        Ok(Self { entry, grouping, _code: code })
    }

    /// One group per dictionary value, indexed by code, or a single one without a
    /// group-by or values. `None` if a sum overflowed.
    pub fn run(&self, filter: &[i64], sum: &[i64], key: Option<&DictColumn>) -> Option<Vec<Group>> {
        assert_eq!(filter.len(), sum.len());
        assert!(self.grouping != Grouping::HashTable);
        assert_eq!(self.grouping != Grouping::None, key.is_some());
        assert!(key.is_none_or(|key| key.codes().len() == filter.len()));
        // At least one: the loop may write entry 0 even if there are no rows.
        let mut groups = vec![Group::default(); key.map_or(1, |key| key.values().len().max(1))];
        let codes = key.map_or(ptr::null(), |key| key.codes().as_ptr());
        // SAFETY: `_code` keeps the code mapped. The loop reads `size_of_val`
        // bytes from each i64 column, which is exactly its length, and half as
        // many from the u32 codes, which have as many rows. It writes only to
        // `groups`: entry 0, which always exists, and the entry of each code read.
        // `DictColumn` gives out no code without storing its value, so every code
        // is below `values().len()`, which `groups` is never shorter than.
        let status = unsafe {
            (self.entry)(
                filter.as_ptr(),
                sum.as_ptr(),
                size_of_val(filter),
                codes.cast(),
                groups.as_mut_ptr(),
                ptr::null_mut(),
            )
        };
        finished(status).then_some(groups)
    }

    /// `run` for an `i64` group-by column.
    pub fn run_hashed(&self, filter: &[i64], sum: &[i64], keys: &[i64]) -> Option<HashGroups> {
        assert!(self.grouping == Grouping::HashTable);
        assert_eq!(filter.len(), sum.len());
        assert_eq!(filter.len(), keys.len());
        let mut groups = HashGroups::new();
        let Some(&first) = keys.first() else { return Some(groups) };
        let current = groups.find_or_add(first);
        // SAFETY: `_code` keeps the code mapped. The loop reads `size_of_val`
        // bytes from each of three i64 columns of one length, which is at least
        // one row. It writes only to the group `find_or_add` last returned, and
        // only before it calls that again, so the address is still good.
        let status = unsafe {
            (self.entry)(
                filter.as_ptr(),
                sum.as_ptr(),
                size_of_val(filter),
                keys.as_ptr().cast(),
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

/// Dropping a `JITModule` does not release its code; `free_memory` does.
struct CodeMemory(ManuallyDrop<JITModule>);

impl Drop for CodeMemory {
    fn drop(&mut self) {
        // SAFETY: the module is taken once, here, and not used again. Its only
        // function pointer is in the `FilteredSum` being dropped, and `run`
        // borrows that, so the code is not executing.
        unsafe { ManuallyDrop::take(&mut self.0).free_memory() }
    }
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
/// With `InMemory`, `head` takes only `before`, `done` stores nothing, and `body` is:
///
/// ```text
/// body:     passes = filter[at] op literal
///           group = groups[codes[at / 2]]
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
///           group = &groups[codes[at / 2]]
///           if group == current: add(total, passed) else: switch
/// switch:   *current = { total, passed }; jump add(group.sum, group.passed)
/// add(total, passed):
///           new = total + (passes ? sum[at] : 0)
///           if overflow: overflow else: head(at, new, passed | passes, group)
/// ```
///
/// With `HashTable`, `head` takes `current_key` as well. It starts as `keys[0]`, and
/// `current` as that key's group. `body` is:
///
/// ```text
/// body:     passes = filter[at] op literal
///           if passes & (keys[at] != current_key): switch
///           else: add(total, passed, current, current_key)
/// switch:   *current = { total, passed }
///           group = find_or_add(table, keys[at])
///           jump add(group.sum, 0, group, keys[at])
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
    literal: i64,
    grouping: Grouping,
) {
    let condition = match op {
        CmpOp::Eq => IntCC::Equal,
        CmpOp::Ne => IntCC::NotEqual,
        CmpOp::Lt => IntCC::SignedLessThan,
        CmpOp::Le => IntCC::SignedLessThanOrEqual,
        CmpOp::Gt => IntCC::SignedGreaterThan,
        CmpOp::Ge => IntCC::SignedGreaterThanOrEqual,
    };
    let pointer = target.pointer_type();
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
    let [filter, sum, bytes, keys, groups, table] = b.block_params(entry)[..] else {
        unreachable!("the signature has six parameters")
    };

    b.switch_to_block(entry);
    let start = b.ins().iconst(pointer, -row_bytes);
    let zero = b.ins().iconst(types::I64, 0);
    let literal = b.ins().iconst(types::I64, literal);
    let first: &[BlockArg] = match grouping {
        Grouping::None => &[start.into(), zero.into(), zero.into()],
        Grouping::InMemory => &[start.into()],
        Grouping::CurrentInRegisters => &[start.into(), zero.into(), zero.into(), groups.into()],
        Grouping::HashTable => {
            let key = b.ins().load(types::I64, memory, keys, 0);
            &[start.into(), zero.into(), zero.into(), groups.into(), key.into()]
        }
    };
    b.ins().jump(head, first);

    b.switch_to_block(head);
    let before = b.append_block_param(head, pointer);
    let in_registers = (grouping != Grouping::InMemory)
        .then(|| [(); 2].map(|()| b.append_block_param(head, types::I64)));
    let current = match grouping {
        Grouping::CurrentInRegisters | Grouping::HashTable => b.append_block_param(head, pointer),
        _ => groups,
    };
    let current_key =
        (grouping == Grouping::HashTable).then(|| b.append_block_param(head, types::I64));
    let at = b.ins().iadd_imm_s(before, row_bytes);
    let more = b.ins().icmp(IntCC::UnsignedLessThan, at, bytes);
    b.ins().brif(more, body, &[], done, &[]);

    b.switch_to_block(body);
    let address = b.ins().iadd(filter, at);
    let value = b.ins().load(types::I64, memory, address, 0);
    let passes = b.ins().icmp(condition, value, literal);
    let address = b.ins().iadd(sum, at);
    let value = b.ins().load(types::I64, memory, address, 0);
    let value = b.ins().select(passes, value, zero);
    let passes_i64 = b.ins().uextend(types::I64, passes);
    let group = if matches!(grouping, Grouping::None | Grouping::HashTable) {
        current
    } else {
        // A code is half as wide as a value of the other columns.
        let code_at = b.ins().ushr_imm_u(at, 1);
        let address = b.ins().iadd(keys, code_at);
        let code = b.ins().uload32(memory, address, 0);
        // A `Group` is 16 bytes, so its offset is a shift and not a multiplication.
        let group_at = b.ins().ishl_imm_u(code, i64::from(size_of::<Group>().ilog2()));
        b.ins().iadd(groups, group_at)
    };
    if let Some([total, passed]) = in_registers {
        let (old_total, old_passed, now_current) = if let Some(current_key) = current_key {
            let [switch, add] = [(); 2].map(|()| b.create_block());
            b.set_cold_block(switch);
            let address = b.ins().iadd(keys, at);
            let key = b.ins().load(types::I64, memory, address, 0);
            let differs = b.ins().icmp(IntCC::NotEqual, key, current_key);
            let leave = b.ins().band(passes, differs);
            let stay = [total, passed, current, current_key].map(BlockArg::from);
            b.ins().brif(leave, switch, &[], add, &stay);

            b.switch_to_block(switch);
            b.ins().store(memory, total, current, sum_offset);
            b.ins().store(memory, passed, current, passed_offset);
            let mut signature = Signature::new(target.default_call_conv);
            signature.params.extend([AbiParam::new(pointer), AbiParam::new(types::I64)]);
            signature.returns.push(AbiParam::new(pointer));
            let signature = b.import_signature(signature);
            let find_or_add: extern "C" fn(&mut HashGroups, i64) -> *mut Group =
                HashGroups::find_or_add;
            let find_or_add = b.ins().iconst(pointer, find_or_add as usize as i64);
            let call = b.ins().call_indirect(signature, find_or_add, &[table, key]);
            let group = b.inst_results(call)[0];
            let stored_total = b.ins().load(types::I64, memory, group, sum_offset);
            // The row that led here passes, so it sets the flag itself.
            b.ins().jump(add, &[stored_total, zero, group, key].map(BlockArg::from));

            b.switch_to_block(add);
            let [total, passed] = [(); 2].map(|()| b.append_block_param(add, types::I64));
            let group = b.append_block_param(add, pointer);
            let key = b.append_block_param(add, types::I64);
            (total, passed, vec![group, key])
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
        let next: Vec<BlockArg> = [at, new_total, new_passed]
            .into_iter()
            .chain(now_current)
            .map(BlockArg::from)
            .collect();
        b.ins().brif(overflowed, overflow, &[], head, &next);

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
