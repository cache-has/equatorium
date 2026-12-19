//! Generates, owns and calls the machine code for one filtered sum.

use std::mem::{ManuallyDrop, transmute};

use cranelift::codegen::Context;
use cranelift::codegen::isa::TargetFrontendConfig;
use cranelift::jit::{JITBuilder, JITModule};
use cranelift::module::{Module, ModuleError, default_libcall_names};
use cranelift::prelude::*;

use crate::{CmpOp, Error};

/// Filter column, sum column, length of each in bytes, where to write the sum.
/// Returns one of the statuses below.
type Entry = unsafe extern "C" fn(*const i64, *const i64, usize, *mut i64) -> i64;

const NO_ROWS: i64 = 0;
const SOME_ROWS: i64 = 1;
const OVERFLOW: i64 = 2;

pub enum Outcome {
    /// No row passed the filter, which is not the same as a sum of 0.
    NoRows,
    Sum(i64),
    Overflow,
}

pub struct FilteredSum {
    entry: Entry,
    /// Holds the code `entry` points to, so it must live as long as `entry`.
    _code: CodeMemory,
}

impl FilteredSum {
    pub fn compile(op: CmpOp, literal: i64) -> Result<Self, Error> {
        Self::generate(op, literal).map_err(|e| Error::Codegen(e.to_string()))
    }

    fn generate(op: CmpOp, literal: i64) -> Result<Self, Box<ModuleError>> {
        let module = JITModule::new(JITBuilder::new(default_libcall_names())?);
        let mut code = CodeMemory(ManuallyDrop::new(module));
        let module = &mut *code.0;

        let mut ctx = module.make_context();
        let target = module.target_config();
        ctx.func.signature.params.extend([AbiParam::new(target.pointer_type()); 4]);
        ctx.func.signature.returns.push(AbiParam::new(types::I64));
        emit(&mut ctx, target, op, literal);

        let id = module.declare_anonymous_function(&ctx.func.signature)?;
        module.define_function(id, &mut ctx)?;
        module.finalize_definitions()?;
        let address = module.get_finalized_function(id);
        // SAFETY: the function was just finalised, and the signature built above
        // is `Entry`: four pointer-sized parameters, one i64 result, and the
        // target's default calling convention, which is the C one.
        let entry = unsafe { transmute::<*const u8, Entry>(address) };
        Ok(Self { entry, _code: code })
    }

    pub fn run(&self, filter: &[i64], sum: &[i64]) -> Outcome {
        assert_eq!(filter.len(), sum.len());
        let mut total = 0;
        // SAFETY: `_code` keeps the code mapped. The loop reads `size_of_val`
        // bytes from each column, which is exactly its length, and writes one
        // i64 to `total`.
        let status =
            unsafe { (self.entry)(filter.as_ptr(), sum.as_ptr(), size_of_val(filter), &mut total) };
        match status {
            NO_ROWS => Outcome::NoRows,
            SOME_ROWS => Outcome::Sum(total),
            OVERFLOW => Outcome::Overflow,
            _ => unreachable!("the generated code returns only these three"),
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

/// ```text
/// entry:    jump head(-8, 0, NO_ROWS)
/// head(before, total, status):
///           at = before + 8; if at < bytes: body else: done
/// body:     passes = filter[at] op literal
///           new = total + (passes ? sum[at] : 0)
///           if overflow: overflow else: head(at, new, status | passes)
/// done:     *out = total; return status
/// overflow: return OVERFLOW
/// ```
///
/// The filter is not a branch, so there is none to mispredict (the predicated
/// select of Boncz et al.: "MonetDB/X100", CIDR 2005). A row that fails adds 0,
/// so only rows that pass can overflow. `at` starts one row early so that `head`
/// can step it: each row then takes one jump, back to `head`.
fn emit(ctx: &mut Context, target: TargetFrontendConfig, op: CmpOp, literal: i64) {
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
    let mut builder_ctx = FunctionBuilderContext::new();
    let mut b = FunctionBuilder::new(&mut ctx.func, &mut builder_ctx);
    let [entry, head, body, done, overflow] = [(); 5].map(|()| b.create_block());
    // Cold blocks are placed after the loop, so staying in it needs no extra jump.
    b.set_cold_block(done);
    b.set_cold_block(overflow);

    b.append_block_params_for_function_params(entry);
    let [filter, sum, bytes, out] = b.block_params(entry)[..] else {
        unreachable!("the signature has four parameters")
    };
    let before = b.append_block_param(head, pointer);
    let total = b.append_block_param(head, types::I64);
    let status = b.append_block_param(head, types::I64);

    b.switch_to_block(entry);
    let start = b.ins().iconst(pointer, -row_bytes);
    let zero = b.ins().iconst(types::I64, 0);
    let no_rows = b.ins().iconst(types::I64, NO_ROWS);
    let literal = b.ins().iconst(types::I64, literal);
    b.ins().jump(head, &[start.into(), zero.into(), no_rows.into()]);

    b.switch_to_block(head);
    let at = b.ins().iadd_imm_s(before, row_bytes);
    let more = b.ins().icmp(IntCC::UnsignedLessThan, at, bytes);
    b.ins().brif(more, body, &[], done, &[]);

    b.switch_to_block(body);
    let address = b.ins().iadd(filter, at);
    let value = b.ins().load(types::I64, MemFlagsData::trusted(), address, 0);
    let passes = b.ins().icmp(condition, value, literal);
    let address = b.ins().iadd(sum, at);
    let value = b.ins().load(types::I64, MemFlagsData::trusted(), address, 0);
    let value = b.ins().select(passes, value, zero);
    let (new_total, overflowed) = b.ins().sadd_overflow(total, value);
    // A comparison gives 0 or 1, which are NO_ROWS and SOME_ROWS.
    let passed = b.ins().uextend(types::I64, passes);
    let new_status = b.ins().bor(status, passed);
    b.ins().brif(
        overflowed,
        overflow,
        &[],
        head,
        &[at.into(), new_total.into(), new_status.into()],
    );

    b.switch_to_block(done);
    b.ins().store(MemFlagsData::trusted(), total, out, 0);
    b.ins().return_(&[status]);

    b.switch_to_block(overflow);
    let status = b.ins().iconst(types::I64, OVERFLOW);
    b.ins().return_(&[status]);

    b.seal_all_blocks();
    b.finalize(target);
}
