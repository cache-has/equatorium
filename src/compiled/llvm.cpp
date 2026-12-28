// Turns LLVM IR text into machine code, for the Rust host: parse, optimise at a level,
// compile, and time each step apart. Built only with the `llvm` feature.
//
// The C ABI: `eql_compile` returns a handle that keeps the code mapped, or null with a
// message in `*error` that the caller frees with `eql_free_error`. `eql_free` releases the
// code; no address it gave out may be called after.

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>

#include "llvm/ExecutionEngine/Orc/JITTargetMachineBuilder.h"
#include "llvm/ExecutionEngine/Orc/LLJIT.h"
#include "llvm/ExecutionEngine/Orc/ThreadSafeModule.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/IRReader/IRReader.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Target/TargetMachine.h"

using namespace llvm;

extern "C" {

struct eql_times {
    uint64_t setup_ns;
    uint64_t parse_ns;
    uint64_t optimise_ns;
    uint64_t codegen_ns;
};

struct eql_code {
    std::unique_ptr<orc::LLJIT> jit;
};

void eql_free_error(char *error) { std::free(error); }

void eql_free(eql_code *code) { delete code; }

}  // extern "C"

namespace {

char *message(const std::string &text) {
    char *out = static_cast<char *>(std::malloc(text.size() + 1));
    std::memcpy(out, text.c_str(), text.size() + 1);
    return out;
}

char *message(Error error) { return message(toString(std::move(error))); }

uint64_t since(std::chrono::steady_clock::time_point start) {
    auto elapsed = std::chrono::steady_clock::now() - start;
    return std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
}

}  // namespace

extern "C" eql_code *eql_compile(const char *ir, size_t len, int level, int verify,
                                 const char *name, void **entry, eql_times *times,
                                 char **error) {
    static bool initialised = [] {
        InitializeNativeTarget();
        InitializeNativeTargetAsmPrinter();
        return true;
    }();
    (void)initialised;

    OptimizationLevel optimisation = OptimizationLevel::O0;
    CodeGenOptLevel codegen = CodeGenOptLevel::None;
    switch (level) {
    case 0: break;
    case 1: optimisation = OptimizationLevel::O1; codegen = CodeGenOptLevel::Less; break;
    case 2: optimisation = OptimizationLevel::O2; codegen = CodeGenOptLevel::Default; break;
    case 3: optimisation = OptimizationLevel::O3; codegen = CodeGenOptLevel::Aggressive; break;
    default: *error = message("the level is 0 to 3"); return nullptr;  // `Level` rules it out
    }

    auto start = std::chrono::steady_clock::now();
    auto builder = orc::JITTargetMachineBuilder::detectHost();
    if (!builder) { *error = message(builder.takeError()); return nullptr; }
    builder->setCodeGenOptLevel(codegen);
    auto machine = builder->createTargetMachine();
    if (!machine) { *error = message(machine.takeError()); return nullptr; }
    auto jit = orc::LLJITBuilder().setJITTargetMachineBuilder(*builder).create();
    if (!jit) { *error = message(jit.takeError()); return nullptr; }
    times->setup_ns = since(start);

    start = std::chrono::steady_clock::now();
    auto context = std::make_unique<LLVMContext>();
    SMDiagnostic diagnostic;
    // The target first, so that the parser gives loads, stores and slots its alignments. A
    // copy, as the parser needs the text to end in a zero byte.
    std::string text = "target datalayout = \"" +
                       (*machine)->createDataLayout().getStringRepresentation() +
                       "\"\ntarget triple = \"" + (*machine)->getTargetTriple().str() +
                       "\"\n" + std::string(ir, len);
    auto buffer = MemoryBuffer::getMemBufferCopy(text, "query");
    std::unique_ptr<Module> module = parseIR(*buffer, diagnostic, *context);
    if (!module) {
        std::string text;
        raw_string_ostream out(text);
        diagnostic.print("query", out);
        *error = message(text);
        return nullptr;
    }
    std::string broken;
    raw_string_ostream why(broken);
    if (verify && verifyModule(*module, &why)) { *error = message(broken); return nullptr; }
    times->parse_ns = since(start);

    start = std::chrono::steady_clock::now();
    {
        // In a scope of their own: the analyses they cache refer to the module, which the
        // JIT takes and may free.
        LoopAnalysisManager loops;
        FunctionAnalysisManager functions;
        CGSCCAnalysisManager cgscc;
        ModuleAnalysisManager modules;
        PassBuilder passes(machine->get());
        passes.registerModuleAnalyses(modules);
        passes.registerCGSCCAnalyses(cgscc);
        passes.registerFunctionAnalyses(functions);
        passes.registerLoopAnalyses(loops);
        passes.crossRegisterProxies(loops, functions, cgscc, modules);
        ModulePassManager pipeline = level == 0
            ? passes.buildO0DefaultPipeline(optimisation)
            : passes.buildPerModuleDefaultPipeline(optimisation);
        pipeline.run(*module, modules);
    }
    times->optimise_ns = since(start);

    start = std::chrono::steady_clock::now();
    orc::ThreadSafeModule owned(std::move(module), orc::ThreadSafeContext(std::move(context)));
    if (auto failed = (*jit)->addIRModule(std::move(owned))) {
        *error = message(std::move(failed));
        return nullptr;
    }
    // Machine code is made here, at the first lookup.
    auto address = (*jit)->lookup(name);
    if (!address) { *error = message(address.takeError()); return nullptr; }
    times->codegen_ns = since(start);

    *entry = address->toPtr<void *>();
    return new eql_code{std::move(*jit)};
}
