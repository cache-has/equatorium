//! With the `llvm` feature: compiles `src/compiled/llvm.cpp` against LLVM and links both.
//! `llvm-config` is found from `LLVM_CONFIG`, else on the path, else where Homebrew puts it.

use std::env;
use std::path::PathBuf;
use std::process::Command;

/// The one LLVM the C++ library is written against. It is compiled by the system's `clang++`
/// (or `CXX`) against that LLVM's headers.
const VERSION: &str = "23.";

fn main() {
    println!("cargo::rerun-if-changed=src/compiled/llvm.cpp");
    println!("cargo::rerun-if-env-changed=LLVM_CONFIG");
    if env::var_os("CARGO_FEATURE_LLVM").is_none() {
        return;
    }
    let candidates = env::var("LLVM_CONFIG").map(|path| vec![path]).unwrap_or_else(|_| {
        vec!["llvm-config".into(), "/opt/homebrew/opt/llvm/bin/llvm-config".into()]
    });
    let config = candidates
        .into_iter()
        .find(|path| Command::new(path).arg("--version").output().is_ok_and(|o| o.status.success()))
        .expect("the `llvm` feature needs llvm-config: set LLVM_CONFIG");
    let run = |args: &[&str]| {
        let output = Command::new(&config).args(args).output().expect("llvm-config runs");
        assert!(output.status.success(), "llvm-config {args:?} failed");
        String::from_utf8(output.stdout).expect("llvm-config prints text").trim().to_owned()
    };
    let version = run(&["--version"]);
    assert!(
        version.starts_with(VERSION),
        "the `llvm` feature needs LLVM {VERSION}x, found {version}"
    );

    let out = PathBuf::from(env::var("OUT_DIR").expect("cargo sets OUT_DIR"));
    let object = out.join("llvm.o");
    let cxx = env::var("CXX").unwrap_or_else(|_| "clang++".into());
    let flags = run(&["--cxxflags"]);
    let compiled = Command::new(&cxx)
        .args(flags.split_whitespace())
        .args(["-O2", "-fPIC", "-c", "src/compiled/llvm.cpp", "-o"])
        .arg(&object)
        .status()
        .expect("the C++ compiler runs");
    assert!(compiled.success(), "src/compiled/llvm.cpp does not compile");
    let archive = out.join("libequatorium_llvm.a");
    let archived = Command::new("ar").arg("rcs").arg(&archive).arg(&object).status();
    assert!(archived.expect("ar runs").success(), "ar failed");

    let libdir = run(&["--libdir"]);
    println!("cargo::rustc-link-search=native={}", out.display());
    println!("cargo::rustc-link-lib=static=equatorium_llvm");
    println!("cargo::rustc-link-search=native={libdir}");
    for lib in run(&["--link-shared", "--libs"]).split_whitespace() {
        println!("cargo::rustc-link-lib=dylib={}", lib.trim_start_matches("-l"));
    }
    println!("cargo::rustc-link-lib=dylib=c++");
    println!("cargo::rustc-link-arg=-Wl,-rpath,{libdir}");
}
