//! A second code generator for the same loops: the finished Cranelift function written out
//! as LLVM IR text, then optimised and compiled by LLVM (`llvm.cpp`). Both compilers get
//! the same loop, so a difference in time is the code generator's (Neumann, VLDB 2011,
//! generates LLVM IR for the per-row work; Kohn, Leis, Neumann, ICDE 2018, measure what
//! LLVM's optimisation levels cost to compile).
//!
//! Cranelift's block parameters become phi nodes. An address is a pointer-sized integer, as
//! in Cranelift, but one into a stack slot is a pointer into the slot's `alloca`, so that
//! LLVM can keep the slot in registers. Nothing tells LLVM that columns do not overlap the
//! groups: no `noalias`, no `!invariant.load`, as Cranelift had none either. Every value
//! passed in or out is pointer-sized or a float: an `i8` or `i32` would need extending by
//! the caller's rules on this target.

use std::cell::Cell;
use std::collections::HashMap;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::fmt::Write;
use std::ptr;
use std::time::Duration;

use cranelift::codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift::codegen::ir::{
    self, Block, BlockArg, BlockCall, Function, InstructionData, Opcode, Type, Value, types,
};

use crate::Error;

/// An optimisation level of LLVM's, for both its passes and its machine code.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Level {
    O0 = 0,
    O1 = 1,
    O2 = 2,
    O3 = 3,
}

/// What each step took, summed over every function this thread compiled through LLVM:
/// writing the text, finding the target and making a JIT, parsing, the passes, and the
/// machine code.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Steps {
    pub translate: Duration,
    pub setup: Duration,
    pub parse: Duration,
    pub optimise: Duration,
    pub codegen: Duration,
}

thread_local! {
    static STEPS: Cell<Steps> = const { Cell::new(Steps {
        translate: Duration::ZERO,
        setup: Duration::ZERO,
        parse: Duration::ZERO,
        optimise: Duration::ZERO,
        codegen: Duration::ZERO,
    }) };
}

/// The time this thread has spent compiling through LLVM, by step.
pub fn steps() -> Steps {
    STEPS.get()
}

#[repr(C)]
#[derive(Default)]
struct Times {
    setup_ns: u64,
    parse_ns: u64,
    optimise_ns: u64,
    codegen_ns: u64,
}

#[repr(C)]
struct Handle {
    _opaque: [u8; 0],
}

unsafe extern "C" {
    fn eql_compile(
        ir: *const c_char,
        len: usize,
        level: c_int,
        verify: c_int,
        name: *const c_char,
        entry: *mut *mut c_void,
        times: *mut Times,
        error: *mut *mut c_char,
    ) -> *mut Handle;
    fn eql_free(code: *mut Handle);
    fn eql_free_error(error: *mut c_char);
}

/// Keeps LLVM's code mapped: the address `compile` returns with it is good until this is
/// dropped.
pub struct CodeMemory(*mut Handle);

impl Drop for CodeMemory {
    fn drop(&mut self) {
        // SAFETY: the handle came from `eql_compile`, is freed once, here, and the code it
        // keeps is not running: the struct owning this and the address is being dropped.
        unsafe { eql_free(self.0) }
    }
}

/// The machine code of `function` through LLVM at `level`.
pub fn compile(function: &Function, level: Level) -> Result<(*const u8, CodeMemory), Error> {
    let start = std::time::Instant::now();
    let text = translate(function)?;
    let translate = start.elapsed();
    let mut entry = ptr::null_mut();
    let mut times = Times::default();
    let mut error = ptr::null_mut();
    // SAFETY: the text is valid for its length, the name is a C string, and every out
    // pointer is to a local.
    let handle = unsafe {
        eql_compile(
            text.as_ptr().cast(),
            text.len(),
            level as c_int,
            // Its check of the text, as Cranelift's, in debug builds only.
            c_int::from(cfg!(debug_assertions)),
            c"entry".as_ptr(),
            &mut entry,
            &mut times,
            &mut error,
        )
    };
    if handle.is_null() {
        // SAFETY: a null handle comes with a message, a C string, freed once.
        let message = unsafe { CStr::from_ptr(error) }.to_string_lossy().into_owned();
        unsafe { eql_free_error(error) };
        return Err(Error::Codegen(format!("{message}\n{text}")));
    }
    let mut steps = STEPS.get();
    steps.translate += translate;
    steps.setup += Duration::from_nanos(times.setup_ns);
    steps.parse += Duration::from_nanos(times.parse_ns);
    steps.optimise += Duration::from_nanos(times.optimise_ns);
    steps.codegen += Duration::from_nanos(times.codegen_ns);
    STEPS.set(steps);
    Ok((entry.cast_const().cast(), CodeMemory(handle)))
}

fn unsupported(what: impl std::fmt::Display) -> Error {
    Error::Unsupported(format!("the LLVM translation has no {what}"))
}

fn ty(t: Type) -> Result<&'static str, Error> {
    Ok(match t {
        types::I8 => "i8",
        types::I32 => "i32",
        types::I64 => "i64",
        types::F64 => "double",
        _ => return Err(unsupported(format!("type {t}"))),
    })
}

fn v(value: Value) -> String {
    format!("%v{}", value.as_u32())
}

fn label(block: Block) -> String {
    format!("b{}", block.as_u32())
}

/// LLVM IR text of a function whose every parameter and result is a pointer-sized integer
/// or a float, named `entry`.
pub fn translate(function: &Function) -> Result<String, Error> {
    let entry = function.layout.entry_block().expect("a finished function has a block");
    let mut t = Translation {
        function,
        block: entry,
        body: String::new(),
        edges: String::new(),
        incoming: HashMap::new(),
        slots: HashMap::new(),
        flags: HashMap::new(),
        next: 0,
    };
    let result = match &function.signature.returns[..] {
        [one] => ty(one.value_type)?,
        _ => return Err(unsupported("function without exactly one result")),
    };
    let mut text = format!("define {result} @entry(");
    for (i, &param) in function.dfg.block_params(entry).iter().enumerate() {
        let separator = if i == 0 { "" } else { ", " };
        write!(text, "{separator}{} {}", ty(function.dfg.value_type(param))?, v(param)).unwrap();
    }
    text.push_str(") nounwind {\nstart:\n");
    for (slot, data) in function.sized_stack_slots.iter() {
        writeln!(text, "  %s{} = alloca [{} x i8], align 16", slot.as_u32(), data.size).unwrap();
    }
    writeln!(text, "  br label %{}", label(entry)).unwrap();

    let mut blocks = Vec::new();
    for block in function.layout.blocks() {
        t.body.clear();
        t.block = block;
        for inst in function.layout.block_insts(block) {
            t.instruction(inst)?;
        }
        blocks.push((block, std::mem::take(&mut t.body)));
    }
    for (block, body) in blocks {
        writeln!(text, "{}:", label(block)).unwrap();
        // The entry block's parameters are the function's.
        if block == entry {
            if t.incoming.keys().any(|&(to, _)| to == entry) {
                return Err(unsupported("branch to the first block"));
            }
        } else {
            for (i, &param) in function.dfg.block_params(block).iter().enumerate() {
                let Some(incoming) = t.incoming.get(&(block, i)) else {
                    return Err(unsupported("block parameter that no edge passes"));
                };
                let pt = ty(function.dfg.value_type(param))?;
                writeln!(text, "  {} = phi {pt} {}", v(param), incoming.join(", ")).unwrap();
            }
        }
        text.push_str(&body);
    }
    text.push_str(&t.edges);
    text.push_str("}\n");
    text.push_str(DECLARATIONS);
    Ok(text)
}

const DECLARATIONS: &str = "
declare { i64, i1 } @llvm.sadd.with.overflow.i64(i64, i64)
declare i64 @llvm.umin.i64(i64, i64)
declare i64 @llvm.umax.i64(i64, i64)
declare i64 @llvm.cttz.i64(i64, i1)
";

struct Translation<'f> {
    function: &'f Function,
    /// The block being translated, and its text.
    block: Block,
    body: String,
    /// The blocks of the edges, after every other.
    edges: String,
    /// For each block parameter, the value each edge into its block passes: `[value, %from]`.
    incoming: HashMap<(Block, usize), Vec<String>>,
    /// The values that are a stack slot's address plus an offset.
    slots: HashMap<Value, (u32, i32)>,
    /// The `i1` of each comparison, which a branch or `select` on it uses in place of a test.
    flags: HashMap<Value, String>,
    /// The number of the next edge and of the next temporary.
    next: u32,
}

impl Translation<'_> {
    fn fresh(&mut self) -> String {
        self.next += 1;
        format!("%t{}", self.next)
    }

    fn line(&mut self, text: String) {
        self.body.push_str("  ");
        self.body.push_str(&text);
        self.body.push('\n');
    }

    fn ty_of(&self, value: Value) -> Result<&'static str, Error> {
        ty(self.function.dfg.value_type(value))
    }

    fn arg(&self, value: Value) -> String {
        v(self.function.dfg.resolve_aliases(value))
    }

    /// Where a branch goes for `call`: its target, with its arguments passed to the target's
    /// phi nodes from this block, or with `own`, from a block of its own, so that the two
    /// edges of a branch to one block stay apart. Returns the label.
    fn edge(&mut self, call: BlockCall, own: bool) -> Result<String, Error> {
        let dfg = &self.function.dfg;
        let target = call.block(&dfg.value_lists);
        let from = if own {
            self.next += 1;
            let name = format!("e{}", self.next);
            writeln!(self.edges, "{name}:\n  br label %{}", label(target)).unwrap();
            name
        } else {
            label(self.block)
        };
        for (i, arg) in call.args(&dfg.value_lists).enumerate() {
            let BlockArg::Value(value) = arg else {
                return Err(unsupported("block argument other than a value"));
            };
            let value = self.arg(value);
            self.incoming.entry((target, i)).or_default().push(format!("[ {value}, %{from} ]"));
        }
        Ok(if own { from } else { label(target) })
    }

    /// An address: a pointer-sized integer plus an offset, as a pointer.
    fn address(&mut self, base: Value, offset: i32) -> String {
        let base = self.function.dfg.resolve_aliases(base);
        if let Some(&(slot, at)) = self.slots.get(&base) {
            let pointer = self.fresh();
            self.line(format!("{pointer} = getelementptr i8, ptr %s{slot}, i32 {}", at + offset));
            return pointer;
        }
        let base = v(base);
        let sum = self.fresh();
        self.line(format!("{sum} = add i64 {base}, {offset}"));
        let pointer = self.fresh();
        self.line(format!("{pointer} = inttoptr i64 {sum} to ptr"));
        pointer
    }

    /// An `i1` from Cranelift's truth value, any integer not zero.
    fn truth(&mut self, value: Value) -> Result<String, Error> {
        if let Some(flag) = self.flags.get(&self.function.dfg.resolve_aliases(value)) {
            return Ok(flag.clone());
        }
        let (t, value) = (self.ty_of(value)?, self.arg(value));
        let out = self.fresh();
        self.line(format!("{out} = icmp ne {t} {value}, 0"));
        Ok(out)
    }

    fn instruction(&mut self, inst: ir::Inst) -> Result<(), Error> {
        let dfg = &self.function.dfg;
        let data = dfg.insts[inst];
        let results: Vec<Value> = dfg.inst_results(inst).to_vec();
        let result = results.first().copied();
        let out = || v(result.expect("this instruction has a result"));
        let rt = |s: &Self| s.ty_of(result.expect("this instruction has a result"));
        match data {
            InstructionData::UnaryImm { opcode: Opcode::Iconst, imm } => {
                let t = rt(self)?;
                let bits = imm.bits();
                let value = match t {
                    "i8" => i64::from(bits as i8),
                    "i32" => i64::from(bits as i32),
                    _ => bits,
                };
                self.line(format!("{} = add {t} 0, {value}", out()));
            }
            InstructionData::UnaryIeee64 { opcode: Opcode::F64const, imm } => {
                // Through the bits, so that -0.0 and NaN payloads stay as written.
                self.line(format!("{} = bitcast i64 {} to double", out(), imm.bits() as i64));
            }
            InstructionData::Binary { opcode, args: [a, b] } => {
                let t = rt(self)?;
                let same = self.ty_of(b)? == t;
                let (a, b) = (self.arg(a), self.arg(b));
                let op = match opcode {
                    Opcode::Iadd => "add",
                    Opcode::Isub => "sub",
                    Opcode::Imul => "mul",
                    Opcode::Band => "and",
                    Opcode::Bor => "or",
                    Opcode::Bxor => "xor",
                    Opcode::Fadd => "fadd",
                    Opcode::Fsub => "fsub",
                    Opcode::Fmul => "fmul",
                    Opcode::Fdiv => "fdiv",
                    Opcode::Ishl | Opcode::Ushr | Opcode::Sshr if same => {
                        // Cranelift takes the amount modulo the width; LLVM would give poison.
                        let op = match opcode {
                            Opcode::Ishl => "shl",
                            Opcode::Ushr => "lshr",
                            _ => "ashr",
                        };
                        let bits = self.function.dfg.value_type(result.expect("a result")).bits();
                        let amount = self.fresh();
                        self.line(format!("{amount} = and {t} {b}, {}", bits - 1));
                        self.line(format!("{} = {op} {t} {a}, {amount}", out()));
                        return Ok(());
                    }
                    Opcode::Umin | Opcode::Umax => {
                        let name = if opcode == Opcode::Umin { "umin" } else { "umax" };
                        if t != "i64" {
                            return Err(unsupported(format!("{name} on {t}")));
                        }
                        self.line(format!(
                            "{} = call i64 @llvm.{name}.i64(i64 {a}, i64 {b})",
                            out()
                        ));
                        return Ok(());
                    }
                    Opcode::SaddOverflow => {
                        if t != "i64" {
                            return Err(unsupported(format!("sadd_overflow on {t}")));
                        }
                        let pair = self.fresh();
                        self.line(format!(
                            "{pair} = call {{ i64, i1 }} @llvm.sadd.with.overflow.i64(i64 {a}, i64 {b})"
                        ));
                        self.line(format!("{} = extractvalue {{ i64, i1 }} {pair}, 0", out()));
                        let flag = self.fresh();
                        self.line(format!("{flag} = extractvalue {{ i64, i1 }} {pair}, 1"));
                        self.line(format!("{} = zext i1 {flag} to i8", v(results[1])));
                        return Ok(());
                    }
                    other => return Err(unsupported(format!("instruction {other}"))),
                };
                self.line(format!("{} = {op} {t} {a}, {b}", out()));
            }
            InstructionData::Unary { opcode, arg } => {
                let (t, from) = (rt(self)?, self.ty_of(arg)?);
                let a = self.arg(arg);
                let line = match opcode {
                    Opcode::Ineg => format!("{} = sub {t} 0, {a}", out()),
                    Opcode::Bnot => format!("{} = xor {t} {a}, -1", out()),
                    Opcode::Uextend => format!("{} = zext {from} {a} to {t}", out()),
                    Opcode::Ireduce => format!("{} = trunc {from} {a} to {t}", out()),
                    Opcode::FcvtFromSint => format!("{} = sitofp {from} {a} to {t}", out()),
                    Opcode::Ctz if t == "i64" => {
                        format!("{} = call i64 @llvm.cttz.i64(i64 {a}, i1 false)", out())
                    }
                    other => return Err(unsupported(format!("instruction {other}"))),
                };
                self.line(line);
            }
            InstructionData::LoadNoOffset { opcode: Opcode::Bitcast, arg, .. } => {
                let (t, from) = (rt(self)?, self.ty_of(arg)?);
                let a = self.arg(arg);
                self.line(format!("{} = bitcast {from} {a} to {t}", out()));
            }
            InstructionData::IntCompare { args: [a, b], cond, .. } => {
                let t = self.ty_of(a)?;
                let (a, b) = (self.arg(a), self.arg(b));
                let flag = self.fresh();
                self.line(format!("{flag} = icmp {} {t} {a}, {b}", int_condition(cond)));
                self.line(format!("{} = zext i1 {flag} to {}", out(), rt(self)?));
                self.flags.insert(result.expect("a comparison has a result"), flag);
            }
            InstructionData::FloatCompare { args: [a, b], cond, .. } => {
                let (a, b) = (self.arg(a), self.arg(b));
                let flag = self.fresh();
                self.line(format!("{flag} = fcmp {} double {a}, {b}", float_condition(cond)?));
                self.line(format!("{} = zext i1 {flag} to {}", out(), rt(self)?));
                self.flags.insert(result.expect("a comparison has a result"), flag);
            }
            InstructionData::Ternary { opcode: Opcode::Select, args: [c, a, b] } => {
                let t = rt(self)?;
                let c = self.truth(c)?;
                let (a, b) = (self.arg(a), self.arg(b));
                self.line(format!("{} = select i1 {c}, {t} {a}, {t} {b}", out()));
            }
            InstructionData::Load { opcode, arg, offset, .. } => {
                let pointer = self.address(arg, offset.into());
                match opcode {
                    Opcode::Load => {
                        let t = rt(self)?;
                        self.line(format!("{} = load {t}, ptr {pointer}", out()));
                    }
                    Opcode::Uload32 => {
                        let word = self.fresh();
                        self.line(format!("{word} = load i32, ptr {pointer}"));
                        self.line(format!("{} = zext i32 {word} to {}", out(), rt(self)?));
                    }
                    other => return Err(unsupported(format!("instruction {other}"))),
                }
            }
            InstructionData::Store {
                opcode: Opcode::Store,
                args: [value, address],
                offset,
                ..
            } => {
                let t = self.ty_of(value)?;
                let value = self.arg(value);
                let pointer = self.address(address, offset.into());
                self.line(format!("store {t} {value}, ptr {pointer}"));
            }
            InstructionData::StackAddr { opcode: Opcode::StackAddr, stack_slot, offset } => {
                let offset: i32 = offset.into();
                let pointer = self.fresh();
                let slot = stack_slot.as_u32();
                self.line(format!("{pointer} = getelementptr i8, ptr %s{slot}, i32 {offset}"));
                // Also as an integer, for any use but an address; unused, it is removed.
                self.line(format!("{} = ptrtoint ptr {pointer} to i64", out()));
                self.slots.insert(result.expect("an address"), (slot, offset));
            }
            InstructionData::Jump { destination, .. } => {
                let to = self.edge(destination, false)?;
                self.line(format!("br label %{to}"));
            }
            InstructionData::Brif { arg, blocks: [then, otherwise], .. } => {
                let c = self.truth(arg)?;
                let lists = &self.function.dfg.value_lists;
                let own = then.block(lists) == otherwise.block(lists);
                let (then, otherwise) = (self.edge(then, own)?, self.edge(otherwise, own)?);
                self.line(format!("br i1 {c}, label %{then}, label %{otherwise}"));
            }
            InstructionData::MultiAry { opcode: Opcode::Return, args } => {
                let values = args.as_slice(&dfg.value_lists).to_vec();
                let [value] = values[..] else {
                    return Err(unsupported("return of other than one value"));
                };
                let t = self.ty_of(value)?;
                let value = self.arg(value);
                self.line(format!("ret {t} {value}"));
            }
            InstructionData::CallIndirect { opcode: Opcode::CallIndirect, args, sig_ref } => {
                let values = args.as_slice(&dfg.value_lists).to_vec();
                let (callee, rest) = values.split_first().expect("a callee");
                let signature = &dfg.signatures[sig_ref];
                let returns = match &signature.returns[..] {
                    [] => "void",
                    [one] => ty(one.value_type)?,
                    _ => return Err(unsupported("call with several results")),
                };
                let mut list = Vec::new();
                for &arg in rest {
                    list.push(format!("{} {}", self.ty_of(arg)?, self.arg(arg)));
                }
                let pointer = self.fresh();
                let callee = self.arg(*callee);
                self.line(format!("{pointer} = inttoptr i64 {callee} to ptr"));
                let call = format!("call {returns} {pointer}({})", list.join(", "));
                match result {
                    Some(result) => self.line(format!("{} = {call}", v(result))),
                    None => self.line(call),
                }
            }
            other => return Err(unsupported(format!("instruction {}", other.opcode()))),
        }
        Ok(())
    }
}

fn int_condition(cond: IntCC) -> &'static str {
    match cond {
        IntCC::Equal => "eq",
        IntCC::NotEqual => "ne",
        IntCC::SignedLessThan => "slt",
        IntCC::SignedGreaterThanOrEqual => "sge",
        IntCC::SignedGreaterThan => "sgt",
        IntCC::SignedLessThanOrEqual => "sle",
        IntCC::UnsignedLessThan => "ult",
        IntCC::UnsignedGreaterThanOrEqual => "uge",
        IntCC::UnsignedGreaterThan => "ugt",
        IntCC::UnsignedLessThanOrEqual => "ule",
    }
}

fn float_condition(cond: FloatCC) -> Result<&'static str, Error> {
    Ok(match cond {
        FloatCC::Ordered => "ord",
        FloatCC::Unordered => "uno",
        FloatCC::Equal => "oeq",
        FloatCC::NotEqual => "une",
        FloatCC::OrderedNotEqual => "one",
        FloatCC::UnorderedOrEqual => "ueq",
        FloatCC::LessThan => "olt",
        FloatCC::LessThanOrEqual => "ole",
        FloatCC::GreaterThan => "ogt",
        FloatCC::GreaterThanOrEqual => "oge",
        FloatCC::UnorderedOrLessThan => "ult",
        FloatCC::UnorderedOrLessThanOrEqual => "ule",
        FloatCC::UnorderedOrGreaterThan => "ugt",
        FloatCC::UnorderedOrGreaterThanOrEqual => "uge",
    })
}
