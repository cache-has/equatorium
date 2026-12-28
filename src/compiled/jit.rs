//! Turns Cranelift's intermediate code into a callable function, through Cranelift or,
//! with the `llvm` feature, through LLVM.

use std::mem::ManuallyDrop;

use cranelift::codegen::Context;
use cranelift::codegen::control::ControlPlane;
use cranelift::codegen::isa::TargetFrontendConfig;
use cranelift::jit::{JITBuilder, JITModule};
use cranelift::module::{Module as _, ModuleError, ModuleReloc, default_libcall_names};

use crate::Error;

/// Which compiler makes the machine code of a loop. Every loop is built as Cranelift's
/// intermediate code first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Generator {
    #[default]
    Cranelift,
    #[cfg(feature = "llvm")]
    Llvm(super::llvm::Level),
}

/// The machine code of one function. `emit` sets the signature and the body.
pub fn compile(
    generator: Generator,
    emit: impl FnOnce(&mut Context, TargetFrontendConfig),
) -> Result<(*const u8, CodeMemory), Error> {
    let failed = |e: Box<ModuleError>| Error::Codegen(e.to_string());
    match generator {
        Generator::Cranelift => generate(emit).map_err(failed),
        #[cfg(feature = "llvm")]
        Generator::Llvm(level) => {
            // The module only gives the target and a context; it compiles nothing.
            let module = Module(ManuallyDrop::new(module().map_err(failed)?));
            let mut ctx = module.0.make_context();
            emit(&mut ctx, module.0.target_config());
            let (address, memory) = super::llvm::compile(&ctx.func, level)?;
            Ok((address, CodeMemory::Llvm(memory)))
        }
    }
}

fn module() -> Result<JITModule, Box<ModuleError>> {
    // Cranelift's check of the intermediate code finds mistakes in the generators, and
    // takes about a quarter of the time to compile. So only debug builds, and with them the
    // tests, have it.
    let verify = if cfg!(debug_assertions) { "true" } else { "false" };
    // The block starts and edges, to place the function by `shift`.
    let flags = [("enable_verifier", verify), ("machine_code_cfg_info", "true")];
    let builder = JITBuilder::with_flags(&flags, default_libcall_names())?;
    Ok(JITModule::new(builder))
}

fn generate(
    emit: impl FnOnce(&mut Context, TargetFrontendConfig),
) -> Result<(*const u8, CodeMemory), Box<ModuleError>> {
    let mut code = Module(ManuallyDrop::new(module()?));
    let module = &mut *code.0;

    let mut ctx = module.make_context();
    emit(&mut ctx, module.target_config());

    let id = module.declare_anonymous_function(&ctx.func.signature)?;
    ctx.compile(module.isa(), &mut ControlPlane::default())
        .map_err(|e| ModuleError::Compilation(e.inner))?;
    let compiled = ctx.compiled_code().expect("compiled just above");
    let shift = shift(&compiled.bb_starts, &compiled.bb_edges, compiled.code_buffer().len() as u32);
    let relocs: Vec<_> = compiled
        .buffer
        .relocs()
        .iter()
        .map(|r| ModuleReloc::from_mach_reloc(r, &ctx.func, id))
        .collect();
    // The module's first definition starts a 64-byte line, so `shift` is the offset of the
    // function in its line. Bytes defined from `compiled` are not compiled a second time.
    let alignment = if shift == 0 { 64 } else { module.isa().function_alignment().minimum.into() };
    if shift > 0 {
        let pad = module.declare_anonymous_function(&module.make_signature())?;
        module.define_function_bytes(pad, 64, &vec![0; shift as usize], &[])?;
    }
    module.define_function_bytes(id, alignment, compiled.code_buffer(), &relocs)?;
    module.finalize_definitions()?;
    Ok((module.get_finalized_function(id), CodeMemory::Cranelift(code)))
}

/// Bytes to place before a function so that no 8-byte block a back edge enters starts in
/// the last 4 bytes of a 64-byte line. On the Apple M5 Max a fill loop whose 8-byte head
/// is placed so ran 4-13% slower in cache, with the same instructions. Not every such
/// block is slow, but moving the function 4 bytes has cost nothing measured.
fn shift(starts: &[u32], edges: &[(u32, u32)], end: u32) -> u32 {
    let length = |at: u32| starts.iter().copied().filter(|&s| s > at).min().unwrap_or(end) - at;
    let heads: Vec<u32> =
        edges.iter().filter(|&&(from, to)| to <= from && length(to) == 8).map(|e| e.1).collect();
    (0..64).step_by(4).find(|s| heads.iter().all(|h| (h + s) % 64 != 60)).unwrap_or(0)
}

/// Keeps the code mapped: the address `compile` returns with it is good until this is
/// dropped.
#[cfg_attr(
    feature = "llvm",
    expect(clippy::large_enum_variant, reason = "one a compiled loop, moved once")
)]
pub enum CodeMemory {
    Cranelift(#[expect(dead_code, reason = "kept for its `Drop`")] Module),
    #[cfg(feature = "llvm")]
    Llvm(#[expect(dead_code, reason = "kept for its `Drop`")] super::llvm::CodeMemory),
}

/// Dropping a `JITModule` alone does not release its code; `free_memory` does.
pub struct Module(ManuallyDrop<JITModule>);

impl Drop for Module {
    fn drop(&mut self) {
        // SAFETY: the module is taken once, here, and not used again. Its only function
        // pointer, if any, is in the struct that owns this and is being dropped. Running the
        // code borrows that struct, so the code is not executing.
        unsafe { ManuallyDrop::take(&mut self.0).free_memory() }
    }
}
