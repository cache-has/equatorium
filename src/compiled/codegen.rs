//! Generates, owns and calls the machine code for one filtered sum, grouped by a
//! dictionary-encoded column or not at all.

use std::mem::{ManuallyDrop, offset_of, transmute};
use std::ptr;

use cranelift::codegen::Context;
use cranelift::codegen::ir::BlockArg;
use cranelift::codegen::isa::TargetFrontendConfig;
use cranelift::jit::{JITBuilder, JITModule};
use cranelift::module::{Module, ModuleError, default_libcall_names};
use cranelift::prelude::*;

use crate::{CmpOp, DictColumn, Error};

/// Filter column, sum column, length of each in bytes, codes of the group-by
/// column, groups. Without a group-by the codes are not read and there is one
/// group. Returns one of the statuses below.
type Entry = unsafe extern "C" fn(*const i64, *const i64, usize, *const u32, *mut Group) -> i64;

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

pub struct FilteredSum {
    entry: Entry,
    grouped: bool,
    /// Holds the code `entry` points to, so it must live as long as `entry`.
    _code: CodeMemory,
}

impl FilteredSum {
    pub fn compile(op: CmpOp, literal: i64, grouped: bool) -> Result<Self, Error> {
        Self::generate(op, literal, grouped).map_err(|e| Error::Codegen(e.to_string()))
    }

    fn generate(op: CmpOp, literal: i64, grouped: bool) -> Result<Self, Box<ModuleError>> {
        let module = JITModule::new(JITBuilder::new(default_libcall_names())?);
        let mut code = CodeMemory(ManuallyDrop::new(module));
        let module = &mut *code.0;

        let mut ctx = module.make_context();
        let target = module.target_config();
        ctx.func.signature.params.extend([AbiParam::new(target.pointer_type()); 5]);
        ctx.func.signature.returns.push(AbiParam::new(types::I64));
        emit(&mut ctx, target, op, literal, grouped);

        let id = module.declare_anonymous_function(&ctx.func.signature)?;
        module.define_function(id, &mut ctx)?;
        module.finalize_definitions()?;
        let address = module.get_finalized_function(id);
        // SAFETY: the function was just finalised, and the signature built above
        // is `Entry`: five pointer-sized parameters, one i64 result, and the
        // target's default calling convention, which is the C one.
        let entry = unsafe { transmute::<*const u8, Entry>(address) };
        Ok(Self { entry, grouped, _code: code })
    }

    /// One group per dictionary value, indexed by code, or a single one without a
    /// group-by. `None` if a sum overflowed.
    pub fn run(&self, filter: &[i64], sum: &[i64], key: Option<&DictColumn>) -> Option<Vec<Group>> {
        assert_eq!(filter.len(), sum.len());
        assert_eq!(self.grouped, key.is_some());
        assert!(key.is_none_or(|key| key.codes().len() == filter.len()));
        let mut groups = vec![Group::default(); key.map_or(1, |key| key.values().len())];
        let codes = key.map_or(ptr::null(), |key| key.codes().as_ptr());
        // SAFETY: `_code` keeps the code mapped. The loop reads `size_of_val`
        // bytes from each i64 column, which is exactly its length, and half as
        // many from the u32 codes, which have as many rows. It writes only to
        // `groups`: entry 0 without a group-by, else the entry of each code read.
        // `DictColumn` gives out no code without storing its value, so every code
        // is below `values().len()`, the length of `groups`.
        let status = unsafe {
            let bytes = size_of_val(filter);
            (self.entry)(filter.as_ptr(), sum.as_ptr(), bytes, codes, groups.as_mut_ptr())
        };
        match status {
            DONE => Some(groups),
            OVERFLOW => None,
            _ => unreachable!("the generated code returns only these two"),
        }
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
/// With one, `head` takes only `before`, `done` stores nothing, and `body` is:
///
/// ```text
/// body:     passes = filter[at] op literal
///           group = groups[codes[at / 2]]
///           group.sum += passes ? sum[at] : 0
///           group.passed |= passes
///           if overflow: overflow else: head(at)
/// ```
///
/// The filter is not a branch, so there is none to mispredict (the predicated
/// select of Boncz et al.: "MonetDB/X100", CIDR 2005). A row that fails adds 0,
/// so only rows that pass can overflow. `at` starts one row early so that `head`
/// can step it: each row then takes one jump, back to `head`.
fn emit(ctx: &mut Context, target: TargetFrontendConfig, op: CmpOp, literal: i64, grouped: bool) {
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
    let [filter, sum, bytes, codes, groups] = b.block_params(entry)[..] else {
        unreachable!("the signature has five parameters")
    };
    let before = b.append_block_param(head, pointer);
    let in_registers = (!grouped).then(|| [(); 2].map(|()| b.append_block_param(head, types::I64)));

    b.switch_to_block(entry);
    let start = b.ins().iconst(pointer, -row_bytes);
    let zero = b.ins().iconst(types::I64, 0);
    let literal = b.ins().iconst(types::I64, literal);
    let first: &[BlockArg] =
        if grouped { &[start.into()] } else { &[start.into(), zero.into(), zero.into()] };
    b.ins().jump(head, first);

    b.switch_to_block(head);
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
    let passes = b.ins().uextend(types::I64, passes);
    if let Some([total, passed]) = in_registers {
        let (new_total, overflowed) = b.ins().sadd_overflow(total, value);
        let new_passed = b.ins().bor(passed, passes);
        let next = [at.into(), new_total.into(), new_passed.into()];
        b.ins().brif(overflowed, overflow, &[], head, &next);

        b.switch_to_block(done);
        b.ins().store(memory, total, groups, sum_offset);
        b.ins().store(memory, passed, groups, passed_offset);
    } else {
        // A code is half as wide as a value of the other columns.
        let code_at = b.ins().ushr_imm_u(at, 1);
        let address = b.ins().iadd(codes, code_at);
        let code = b.ins().uload32(memory, address, 0);
        // A `Group` is 16 bytes, so its offset is a shift and not a multiplication.
        let group_at = b.ins().ishl_imm_u(code, i64::from(size_of::<Group>().ilog2()));
        let group = b.ins().iadd(groups, group_at);
        let total = b.ins().load(types::I64, memory, group, sum_offset);
        let (total, overflowed) = b.ins().sadd_overflow(total, value);
        b.ins().store(memory, total, group, sum_offset);
        let passed = b.ins().load(types::I64, memory, group, passed_offset);
        let passed = b.ins().bor(passed, passes);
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
