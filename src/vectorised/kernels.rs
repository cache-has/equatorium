//! The loops `Vectorised` runs over a batch, behind a C ABI so that kernels written in
//! another language can take the place of these. `kernels.h` is the contract: what each
//! kernel is given, what it must compute, and the layout of [`Kernels`].
//!
//! Every kernel here is `#[inline(never)]`, so that these are called as another
//! language's would be, through the table and never inlined into the host.

use std::mem::MaybeUninit;
use std::slice;

use crate::{ArithOp, CmpOp};

pub(crate) type SelectLit<T> = unsafe extern "C" fn(*const T, T, *const u32, u32, *mut u32) -> u32;
pub(crate) type SelectPairs<T> =
    unsafe extern "C" fn(*const T, *const T, *const u32, u32, *mut u32) -> u32;
pub(crate) type SelectValid =
    unsafe extern "C" fn(*const u64, usize, *const u32, u32, *mut u32) -> u32;
pub(crate) type MapVV<T> = unsafe extern "C" fn(*const T, *const T, u32, *mut T);
pub(crate) type MapVS<T> = unsafe extern "C" fn(*const T, T, u32, *mut T);
pub(crate) type MapSV<T> = unsafe extern "C" fn(T, *const T, u32, *mut T);
pub(crate) type Convert<T, U> = unsafe extern "C" fn(*const T, u32, *mut U);
pub(crate) type Gather<T, U> = unsafe extern "C" fn(*const T, *const u32, u32, *mut U);
pub(crate) type Count = unsafe extern "C" fn(*mut i64, *const usize, u32);
pub(crate) type SumChecked = unsafe extern "C" fn(*mut i64, *const usize, *const i64, u32) -> u32;
pub(crate) type Fold<S, T> = unsafe extern "C" fn(*mut S, *const usize, *const T, u32);
pub(crate) type ReduceSum = unsafe extern "C" fn(*mut i64, *const i64, u32) -> u32;
pub(crate) type Reduce<S, T> = unsafe extern "C" fn(*mut S, *const T, u32);

/// `struct eqk_average`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Average {
    pub(crate) sum: f64,
    pub(crate) values: u64,
}

/// `struct eqk_kernels`, field for field.
#[repr(C)]
pub(crate) struct Kernels {
    pub(crate) select_i64: [SelectLit<i64>; 6],
    pub(crate) select_f64: [SelectLit<f64>; 6],
    pub(crate) select_code: [SelectLit<u32>; 2],
    pub(crate) pairs_i64: [SelectPairs<i64>; 6],
    pub(crate) pairs_f64: [SelectPairs<f64>; 6],
    pub(crate) select_valid: SelectValid,
    pub(crate) map_vv_i64: [MapVV<i64>; 3],
    pub(crate) map_vs_i64: [MapVS<i64>; 3],
    pub(crate) map_sv_i64: [MapSV<i64>; 3],
    pub(crate) map_vv_f64: [MapVV<f64>; 4],
    pub(crate) map_vs_f64: [MapVS<f64>; 4],
    pub(crate) map_sv_f64: [MapSV<f64>; 4],
    pub(crate) to_f64: Convert<i64, f64>,
    pub(crate) gather_i64: Gather<i64, i64>,
    pub(crate) gather_f64: Gather<f64, f64>,
    pub(crate) gather_code: Gather<u32, i64>,
    pub(crate) gather_i64_f64: Gather<i64, f64>,
    pub(crate) count: Count,
    pub(crate) sum_i64: SumChecked,
    pub(crate) min_i64: Fold<i64, i64>,
    pub(crate) max_i64: Fold<i64, i64>,
    pub(crate) sum_f64: Fold<f64, f64>,
    pub(crate) min_f64: Fold<f64, f64>,
    pub(crate) max_f64: Fold<f64, f64>,
    pub(crate) average: Fold<Average, f64>,
    pub(crate) reduce_sum_i64: ReduceSum,
    pub(crate) reduce_min_i64: Reduce<i64, i64>,
    pub(crate) reduce_max_i64: Reduce<i64, i64>,
    pub(crate) reduce_sum_f64: Reduce<f64, f64>,
    pub(crate) reduce_min_f64: Reduce<f64, f64>,
    pub(crate) reduce_max_f64: Reduce<f64, f64>,
    pub(crate) sum_i64_wrapping: Fold<i64, i64>,
    pub(crate) reduce_sum_i64_wrapping: Reduce<i64, i64>,
}

/// The index of a comparison in the table's arrays: `enum eqk_cmp`.
pub(crate) fn cmp(op: CmpOp) -> usize {
    op as usize
}

/// The index of an operator in the table's arrays: `enum eqk_arith`.
pub(crate) fn arith(op: ArithOp) -> usize {
    op as usize
}

/// A vector of `n` values, every one written by `write`, which is given where and `n`.
/// Not zeroed first: that would be a pass over the batch per node.
///
/// # Safety
/// `write` writes all `n`.
#[inline]
pub(crate) unsafe fn filled<T>(n: usize, write: impl FnOnce(*mut T, u32)) -> Vec<T> {
    let mut out = Vec::with_capacity(n);
    write(out.as_mut_ptr(), u32::try_from(n).expect("a batch is at most 1024 rows"));
    // SAFETY: the caller's.
    unsafe { out.set_len(n) };
    out
}

/// `rows`, or `None` for all of `0..n`.
///
/// # Safety
/// A non-null `rows` is valid for `n` reads.
#[inline(always)]
unsafe fn selected<'a>(rows: *const u32, n: u32) -> Option<&'a [u32]> {
    // SAFETY: the caller's.
    (!rows.is_null()).then(|| unsafe { slice::from_raw_parts(rows, n as usize) })
}

/// Writes every row and steps past only those kept, so there is no branch to mispredict
/// (the predicated select of the X100 paper).
///
/// # Safety
/// As `kernels.h` states for a select: `out` is valid for `n` writes and overlaps no
/// input, `rows` as for [`selected`], and `keep` reads only rows it is given.
#[inline(always)]
unsafe fn select(rows: *const u32, n: u32, out: *mut u32, keep: impl Fn(usize) -> bool) -> u32 {
    let mut kept = 0;
    let mut write = |row: u32| {
        // SAFETY: `kept` is below `n`, as it steps at most once a row, after the write.
        unsafe { out.add(kept).write(row) };
        kept += usize::from(keep(row as usize));
    };
    // SAFETY: the caller's.
    match unsafe { selected(rows, n) } {
        None => (0..n).for_each(&mut write),
        Some(rows) => rows.iter().copied().for_each(&mut write),
    }
    kept as u32
}

macro_rules! select_literal {
    ($name:ident, $t:ty, $op:tt) => {
        #[inline(never)]
        unsafe extern "C" fn $name(
            values: *const $t,
            literal: $t,
            rows: *const u32,
            n: u32,
            out: *mut u32,
        ) -> u32 {
            // SAFETY: `values` holds every row `select` is given (`kernels.h`).
            unsafe { select(rows, n, out, |row| *values.add(row) $op literal) }
        }
    };
}

macro_rules! select_pairs {
    ($name:ident, $t:ty, $op:tt) => {
        #[inline(never)]
        unsafe extern "C" fn $name(
            a: *const $t,
            b: *const $t,
            rows: *const u32,
            n: u32,
            out: *mut u32,
        ) -> u32 {
            // SAFETY: `a` and `b` hold every row `select` is given (`kernels.h`).
            unsafe { select(rows, n, out, |row| *a.add(row) $op *b.add(row)) }
        }
    };
}

macro_rules! six {
    ($macro:ident, $t:ty, $eq:ident, $ne:ident, $lt:ident, $le:ident, $gt:ident, $ge:ident) => {
        $macro!($eq, $t, ==);
        $macro!($ne, $t, !=);
        $macro!($lt, $t, <);
        $macro!($le, $t, <=);
        $macro!($gt, $t, >);
        $macro!($ge, $t, >=);
    };
}

six!(select_literal, i64, sel_eq_i64, sel_ne_i64, sel_lt_i64, sel_le_i64, sel_gt_i64, sel_ge_i64);
six!(select_literal, f64, sel_eq_f64, sel_ne_f64, sel_lt_f64, sel_le_f64, sel_gt_f64, sel_ge_f64);
select_literal!(sel_eq_u32, u32, ==);
select_literal!(sel_ne_u32, u32, !=);
six!(
    select_pairs,
    i64,
    pair_eq_i64,
    pair_ne_i64,
    pair_lt_i64,
    pair_le_i64,
    pair_gt_i64,
    pair_ge_i64
);
six!(
    select_pairs,
    f64,
    pair_eq_f64,
    pair_ne_f64,
    pair_lt_f64,
    pair_le_f64,
    pair_gt_f64,
    pair_ge_f64
);

#[inline(never)]
unsafe extern "C" fn sel_valid(
    words: *const u64,
    start: usize,
    rows: *const u32,
    n: u32,
    out: *mut u32,
) -> u32 {
    let bit = |row: usize| {
        let at = start + row;
        // SAFETY: `words` holds the bit of every row `select` is given (`kernels.h`).
        unsafe { *words.add(at / 64) >> (at % 64) & 1 == 1 }
    };
    // SAFETY: the caller's.
    unsafe { select(rows, n, out, bit) }
}

/// `n` values, read in place.
///
/// # Safety
/// `values` is valid for `n` reads.
#[inline(always)]
unsafe fn inputs<'a, T>(values: *const T, n: u32) -> &'a [T] {
    // SAFETY: the caller's.
    unsafe { slice::from_raw_parts(values, n as usize) }
}

/// Room for `n` values, not yet written.
///
/// # Safety
/// `out` is valid for `n` writes and overlaps no other argument.
#[inline(always)]
unsafe fn outputs<'a, T>(out: *mut T, n: u32) -> &'a mut [MaybeUninit<T>] {
    // SAFETY: the caller's; `MaybeUninit` asks nothing of what is there.
    unsafe { slice::from_raw_parts_mut(out.cast(), n as usize) }
}

// The compiler still tests a map's output for overlap with its inputs, once a call, before
// its vector loop: `restrict` in `kernels.h` allows another implementation to skip it.

#[inline(always)]
fn each<T: Copy, U>(values: &[T], out: &mut [MaybeUninit<U>], f: impl Fn(T) -> U) {
    for (out, &v) in out.iter_mut().zip(values) {
        out.write(f(v));
    }
}

#[inline(always)]
fn pairs<T: Copy>(a: &[T], b: &[T], out: &mut [MaybeUninit<T>], f: impl Fn(T, T) -> T) {
    for ((out, &x), &y) in out.iter_mut().zip(a).zip(b) {
        out.write(f(x, y));
    }
}

/// `out[i] = f(values[rows[i]])`.
///
/// # Safety
/// `values` holds every row `rows` names.
#[inline(always)]
unsafe fn picked<T: Copy, U>(
    values: *const T,
    rows: &[u32],
    out: &mut [MaybeUninit<U>],
    f: impl Fn(T) -> U,
) {
    for (out, &row) in out.iter_mut().zip(rows) {
        // SAFETY: the caller's.
        out.write(f(unsafe { *values.add(row as usize) }));
    }
}

macro_rules! map {
    ($vv:ident, $vs:ident, $sv:ident, $t:ty, $f:expr) => {
        #[inline(never)]
        unsafe extern "C" fn $vv(a: *const $t, b: *const $t, n: u32, out: *mut $t) {
            // SAFETY: each is valid for `n` and `out` overlaps neither (`kernels.h`).
            unsafe { pairs(inputs(a, n), inputs(b, n), outputs(out, n), $f) }
        }

        #[inline(never)]
        unsafe extern "C" fn $vs(a: *const $t, y: $t, n: u32, out: *mut $t) {
            // SAFETY: as above.
            unsafe { each(inputs(a, n), outputs(out, n), |x| $f(x, y)) }
        }

        #[inline(never)]
        unsafe extern "C" fn $sv(x: $t, b: *const $t, n: u32, out: *mut $t) {
            // SAFETY: as above.
            unsafe { each(inputs(b, n), outputs(out, n), |y| $f(x, y)) }
        }
    };
}

// Wrapping: the host proved that none overflows, so there is nothing to check.
map!(add_vv_i64, add_vs_i64, add_sv_i64, i64, i64::wrapping_add);
map!(sub_vv_i64, sub_vs_i64, sub_sv_i64, i64, i64::wrapping_sub);
map!(mul_vv_i64, mul_vs_i64, mul_sv_i64, i64, i64::wrapping_mul);
map!(add_vv_f64, add_vs_f64, add_sv_f64, f64, |x: f64, y| x + y);
map!(sub_vv_f64, sub_vs_f64, sub_sv_f64, f64, |x: f64, y| x - y);
map!(mul_vv_f64, mul_vs_f64, mul_sv_f64, f64, |x: f64, y| x * y);
map!(div_vv_f64, div_vs_f64, div_sv_f64, f64, |x: f64, y| x / y);

#[inline(never)]
unsafe extern "C" fn to_f64(values: *const i64, n: u32, out: *mut f64) {
    // SAFETY: both valid for `n`, not overlapping (`kernels.h`).
    unsafe { each(inputs(values, n), outputs(out, n), |v| v as f64) }
}

macro_rules! gather {
    ($name:ident, $t:ty, $u:ty, $f:expr) => {
        #[inline(never)]
        unsafe extern "C" fn $name(values: *const $t, rows: *const u32, n: u32, out: *mut $u) {
            // SAFETY: `out` is valid for `n` and overlaps no input; `values` holds `n`
            // rows, or every row `rows` names (`kernels.h`).
            unsafe {
                let out = outputs(out, n);
                match selected(rows, n) {
                    None => each(inputs(values, n), out, $f),
                    Some(rows) => picked(values, rows, out, $f),
                }
            }
        }
    };
}

gather!(gather_i64, i64, i64, |v| v);
gather!(gather_f64, f64, f64, |v| v);
gather!(gather_code, u32, i64, i64::from);
gather!(gather_i64_f64, i64, f64, |v| v as f64);

#[inline(never)]
unsafe extern "C" fn count(states: *mut i64, groups: *const usize, n: u32) {
    // SAFETY: `groups` is valid for `n`, each below the length of `states` (`kernels.h`).
    for &group in unsafe { inputs(groups, n) } {
        // SAFETY: as above.
        unsafe { *states.add(group) += 1 };
    }
}

#[inline(never)]
unsafe extern "C" fn sum_i64(
    states: *mut i64,
    groups: *const usize,
    values: *const i64,
    n: u32,
) -> u32 {
    // SAFETY: `groups` and `values` are valid for `n`, each group below the length of
    // `states` (`kernels.h`).
    let (groups, values) = unsafe { (inputs(groups, n), inputs(values, n)) };
    for (i, (&group, &v)) in (0..).zip(groups.iter().zip(values)) {
        // SAFETY: as above.
        let state = unsafe { &mut *states.add(group) };
        match state.checked_add(v) {
            Some(sum) => *state = sum,
            None => return i,
        }
    }
    n
}

macro_rules! fold {
    ($name:ident, $s:ty, $t:ty, $step:expr) => {
        #[inline(never)]
        unsafe extern "C" fn $name(
            states: *mut $s,
            groups: *const usize,
            values: *const $t,
            n: u32,
        ) {
            // SAFETY: as `sum_i64`.
            let (groups, values) = unsafe { (inputs(groups, n), inputs(values, n)) };
            for (&group, &v) in groups.iter().zip(values) {
                // SAFETY: as `sum_i64`.
                $step(unsafe { &mut *states.add(group) }, v);
            }
        }
    };
}

// Where the host proved no sum overflows (`sum_is_safe`): no check, so no branch a row.
fold!(sum_i64_wrapping, i64, i64, |s: &mut i64, v: i64| *s = s.wrapping_add(v));
fold!(min_i64, i64, i64, |m: &mut i64, v: i64| *m = (*m).min(v));
fold!(max_i64, i64, i64, |m: &mut i64, v: i64| *m = (*m).max(v));
fold!(sum_f64, f64, f64, |s: &mut f64, v: f64| *s += v);
fold!(min_f64, f64, f64, |m: &mut f64, v: f64| *m = m.min(v));
fold!(max_f64, f64, f64, |m: &mut f64, v: f64| *m = m.max(v));
fold!(average, Average, f64, |a: &mut Average, v: f64| {
    a.sum += v;
    a.values += 1;
});

// Without a group-by the state stays in a register through the call. Through memory, as
// the grouped folds keep it, each row's add waits on the store of the one before.

#[inline(never)]
unsafe extern "C" fn reduce_sum_i64(state: *mut i64, values: *const i64, n: u32) -> u32 {
    // SAFETY: `state` is one valid state and `values` holds `n` (`kernels.h`).
    let (state, values) = unsafe { (&mut *state, inputs(values, n)) };
    let mut sum = *state;
    for (i, &v) in (0..).zip(values) {
        match sum.checked_add(v) {
            Some(next) => sum = next,
            None => {
                *state = sum;
                return i;
            }
        }
    }
    *state = sum;
    n
}

macro_rules! reduce {
    ($name:ident, $s:ty, $t:ty, $step:expr) => {
        #[inline(never)]
        unsafe extern "C" fn $name(state: *mut $s, values: *const $t, n: u32) {
            // SAFETY: as `reduce_sum_i64`.
            let (state, values) = unsafe { (&mut *state, inputs(values, n)) };
            let mut kept = *state;
            for &v in values {
                $step(&mut kept, v);
            }
            *state = kept;
        }
    };
}

reduce!(reduce_sum_i64_wrapping, i64, i64, |s: &mut i64, v: i64| *s = s.wrapping_add(v));
reduce!(reduce_min_i64, i64, i64, |m: &mut i64, v: i64| *m = (*m).min(v));
reduce!(reduce_max_i64, i64, i64, |m: &mut i64, v: i64| *m = (*m).max(v));
reduce!(reduce_sum_f64, f64, f64, |s: &mut f64, v: f64| *s += v);
reduce!(reduce_min_f64, f64, f64, |m: &mut f64, v: f64| *m = m.min(v));
reduce!(reduce_max_f64, f64, f64, |m: &mut f64, v: f64| *m = m.max(v));

pub(crate) static RUST: Kernels = Kernels {
    select_i64: [sel_eq_i64, sel_ne_i64, sel_lt_i64, sel_le_i64, sel_gt_i64, sel_ge_i64],
    select_f64: [sel_eq_f64, sel_ne_f64, sel_lt_f64, sel_le_f64, sel_gt_f64, sel_ge_f64],
    select_code: [sel_eq_u32, sel_ne_u32],
    pairs_i64: [pair_eq_i64, pair_ne_i64, pair_lt_i64, pair_le_i64, pair_gt_i64, pair_ge_i64],
    pairs_f64: [pair_eq_f64, pair_ne_f64, pair_lt_f64, pair_le_f64, pair_gt_f64, pair_ge_f64],
    select_valid: sel_valid,
    map_vv_i64: [add_vv_i64, sub_vv_i64, mul_vv_i64],
    map_vs_i64: [add_vs_i64, sub_vs_i64, mul_vs_i64],
    map_sv_i64: [add_sv_i64, sub_sv_i64, mul_sv_i64],
    map_vv_f64: [add_vv_f64, sub_vv_f64, mul_vv_f64, div_vv_f64],
    map_vs_f64: [add_vs_f64, sub_vs_f64, mul_vs_f64, div_vs_f64],
    map_sv_f64: [add_sv_f64, sub_sv_f64, mul_sv_f64, div_sv_f64],
    to_f64,
    gather_i64,
    gather_f64,
    gather_code,
    gather_i64_f64,
    count,
    sum_i64,
    min_i64,
    max_i64,
    sum_f64,
    min_f64,
    max_f64,
    average,
    reduce_sum_i64,
    reduce_min_i64,
    reduce_max_i64,
    reduce_sum_f64,
    reduce_min_f64,
    reduce_max_f64,
    sum_i64_wrapping,
    reduce_sum_i64_wrapping,
};

#[cfg(test)]
mod tests {
    use std::mem::{offset_of, size_of};
    use std::process::Command;

    use super::{Average, Kernels};
    use crate::{ArithOp, CmpOp};

    /// `kernels.h` states the layout in C; this compiles it with `clang` and compares.
    #[test]
    fn the_header_describes_the_table() {
        macro_rules! offsets {
            ($($field:ident),*) => {
                [$((stringify!($field), offset_of!(Kernels, $field))),*]
            };
        }
        let fields = offsets!(
            select_i64,
            select_f64,
            select_code,
            pairs_i64,
            pairs_f64,
            select_valid,
            map_vv_i64,
            map_vs_i64,
            map_sv_i64,
            map_vv_f64,
            map_vs_f64,
            map_sv_f64,
            to_f64,
            gather_i64,
            gather_f64,
            gather_code,
            gather_i64_f64,
            count,
            sum_i64,
            min_i64,
            max_i64,
            sum_f64,
            min_f64,
            max_f64,
            average,
            reduce_sum_i64,
            reduce_min_i64,
            reduce_max_i64,
            reduce_sum_f64,
            reduce_min_f64,
            reduce_max_f64,
            sum_i64_wrapping,
            reduce_sum_i64_wrapping
        );
        let mut expected: Vec<String> =
            fields.iter().map(|(name, offset)| format!("{name} {offset}")).collect();
        expected.push(format!("size {}", size_of::<Kernels>()));
        expected.push(format!("average {} {}", size_of::<Average>(), offset_of!(Average, values)));
        let ops = [CmpOp::Eq, CmpOp::Ne, CmpOp::Lt, CmpOp::Le, CmpOp::Gt, CmpOp::Ge];
        expected.push(format!("cmp {:?}", ops.map(|op| op as usize)));
        let ops = [ArithOp::Add, ArithOp::Sub, ArithOp::Mul, ArithOp::Div];
        expected.push(format!("arith {:?}", ops.map(|op| op as usize)));

        let mut program =
            String::from("#include <stdio.h>\n#include \"kernels.h\"\nint main(void) {\n");
        for (name, _) in fields {
            program +=
                &format!("printf(\"{name} %zu\\n\", offsetof(struct eqk_kernels, {name}));\n");
        }
        program += "printf(\"size %zu\\n\", sizeof(struct eqk_kernels));\n";
        program += "printf(\"average %zu %zu\\n\", sizeof(struct eqk_average), \
                    offsetof(struct eqk_average, values));\n";
        program += "printf(\"cmp [%d, %d, %d, %d, %d, %d]\\n\", EQK_EQ, EQK_NE, EQK_LT, EQK_LE, \
                    EQK_GT, EQK_GE);\n";
        program += "printf(\"arith [%d, %d, %d, %d]\\n\", EQK_ADD, EQK_SUB, EQK_MUL, EQK_DIV);\n";
        program += "return 0;\n}\n";

        let dir = std::env::temp_dir().join(format!("equatorium-kernels-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (source, binary) = (dir.join("layout.c"), dir.join("layout"));
        std::fs::write(&source, program).unwrap();
        let header = concat!(env!("CARGO_MANIFEST_DIR"), "/src/vectorised");
        let compiled = Command::new("clang")
            .args(["-std=c11", "-Wall", "-Werror", "-I", header, "-o"])
            .args([&binary, &source])
            .status()
            .expect("this test needs clang");
        assert!(compiled.success(), "kernels.h does not compile");
        let output = Command::new(&binary).output().unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        let found = String::from_utf8(output.stdout).unwrap();
        assert_eq!(found.lines().collect::<Vec<_>>(), expected);
    }
}
