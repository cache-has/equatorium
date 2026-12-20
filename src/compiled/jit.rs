//! Turns Cranelift's intermediate code into a callable function.

use std::mem::ManuallyDrop;

use cranelift::codegen::Context;
use cranelift::codegen::isa::TargetFrontendConfig;
use cranelift::jit::{JITBuilder, JITModule};
use cranelift::module::{Module, ModuleError, default_libcall_names};
use cranelift::prelude::IntCC;

use crate::{CmpOp, Error};

/// The machine code of one function. `emit` sets the signature and the body.
pub fn compile(
    emit: impl FnOnce(&mut Context, TargetFrontendConfig),
) -> Result<(*const u8, CodeMemory), Error> {
    generate(emit).map_err(|e| Error::Codegen(e.to_string()))
}

fn generate(
    emit: impl FnOnce(&mut Context, TargetFrontendConfig),
) -> Result<(*const u8, CodeMemory), Box<ModuleError>> {
    let module = JITModule::new(JITBuilder::new(default_libcall_names())?);
    let mut code = CodeMemory(ManuallyDrop::new(module));
    let module = &mut *code.0;

    let mut ctx = module.make_context();
    emit(&mut ctx, module.target_config());

    let id = module.declare_anonymous_function(&ctx.func.signature)?;
    module.define_function(id, &mut ctx)?;
    module.finalize_definitions()?;
    Ok((module.get_finalized_function(id), code))
}

/// Keeps the code mapped: the address `compile` returns with it is good until this is
/// dropped. Dropping a `JITModule` alone does not release its code; `free_memory` does.
pub struct CodeMemory(ManuallyDrop<JITModule>);

impl Drop for CodeMemory {
    fn drop(&mut self) {
        // SAFETY: the module is taken once, here, and not used again. Its only
        // function pointer is in the struct that owns this and is being dropped.
        // Running the code borrows that struct, so the code is not executing.
        unsafe { ManuallyDrop::take(&mut self.0).free_memory() }
    }
}

pub fn condition(op: CmpOp) -> IntCC {
    match op {
        CmpOp::Eq => IntCC::Equal,
        CmpOp::Ne => IntCC::NotEqual,
        CmpOp::Lt => IntCC::SignedLessThan,
        CmpOp::Le => IntCC::SignedLessThanOrEqual,
        CmpOp::Gt => IntCC::SignedGreaterThan,
        CmpOp::Ge => IntCC::SignedGreaterThanOrEqual,
    }
}
