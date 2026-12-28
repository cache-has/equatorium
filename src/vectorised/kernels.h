/*
 * The kernels of the vectorised interpreter: the loops it runs over one batch of rows,
 * each specialised for one type and one operator, with no decision left in it (the
 * primitives of Boncz, Zukowski, Nes, "MonetDB/X100", CIDR 2005).
 *
 * An implementation fills one `struct eqk_kernels` and exports it. The host chooses an
 * operator once per batch, by indexing an array of the table, so no operator reaches a
 * loop. The host owns every buffer; no kernel allocates.
 *
 * Arguments, for every kernel:
 * - `n` is the number of rows done, at most 1024 (a batch). It may be 0; pointers are then
 *   not null but must not be read or written.
 * - `rows`, where taken, lists `n` ascending, distinct row positions within the batch.
 *   NULL means every row of 0..n.
 * - `values` is indexed by row position; it holds every row `rows` names, or `n`.
 * - `out` has room for `n` and overlaps no input. Every pointer is valid for what it is
 *   indexed by, and no two overlap (`restrict`). Several rows may share a group, so a
 *   state is read and written more than once in a call.
 * - `groups` holds `n` group numbers, each below the length of `states`.
 *
 * Results, which another implementation must match exactly:
 * - A select writes the kept rows to `out` in their order and returns how many. It may
 *   write anything in `out` beyond that count.
 * - Integer arithmetic wraps. The host has proved that no row with a value overflows.
 * - Floating-point arithmetic is IEEE 754 double, round to nearest, each operation
 *   rounded on its own: no fused multiply-add, no reassociation.
 * - A sum adds in row order, one row at a time, for floats too.
 * - min and max of doubles ignore a NaN operand: min(NaN, x) and min(x, NaN) are x, as
 *   C's fmin. Which of -0.0 and +0.0 min or max returns is unspecified. A comparison
 *   with NaN is false but for `ne`, which is true.
 * - The integer sum stops at the first row whose add overflows and returns its index in
 *   0..n, with the states updated by the rows before it; with no overflow it returns n.
 *   Its `_wrapping` forms add without a check: they wrap, and the host has proved from the
 *   table's ranges that they cannot, as for the maps.
 * - A count adds 1 to the state of each row's group. Without a group-by the host counts,
 *   and averages with the sum's reduce.
 * - An average adds the value to `sum` and 1 to `values`.
 * - No kernel unwinds or exits: the host has ruled out every failure but the sum's.
 */

#ifndef EQUATORIUM_KERNELS_H
#define EQUATORIUM_KERNELS_H

#include <stddef.h>
#include <stdint.h>

/* The order of the arrays indexed by a comparison. */
enum eqk_cmp { EQK_EQ = 0, EQK_NE = 1, EQK_LT = 2, EQK_LE = 3, EQK_GT = 4, EQK_GE = 5 };

/* The order of the arrays indexed by an arithmetic operator. Integers have no `div`. */
enum eqk_arith { EQK_ADD = 0, EQK_SUB = 1, EQK_MUL = 2, EQK_DIV = 3 };

struct eqk_average {
    double sum;
    uint64_t values;
};

/* A column against a literal: the rows where `values[row] op literal`. */
typedef uint32_t (*eqk_select_i64)(const int64_t *restrict values, int64_t literal,
                                   const uint32_t *restrict rows, uint32_t n,
                                   uint32_t *restrict out);
typedef uint32_t (*eqk_select_f64)(const double *restrict values, double literal,
                                   const uint32_t *restrict rows, uint32_t n,
                                   uint32_t *restrict out);
typedef uint32_t (*eqk_select_u32)(const uint32_t *restrict values, uint32_t literal,
                                   const uint32_t *restrict rows, uint32_t n,
                                   uint32_t *restrict out);
/* Two columns: the rows where `a[row] op b[row]`. */
typedef uint32_t (*eqk_select_pairs_i64)(const int64_t *restrict a, const int64_t *restrict b,
                                         const uint32_t *restrict rows, uint32_t n,
                                         uint32_t *restrict out);
typedef uint32_t (*eqk_select_pairs_f64)(const double *restrict a, const double *restrict b,
                                         const uint32_t *restrict rows, uint32_t n,
                                         uint32_t *restrict out);
/* The rows whose validity bit is set: row r is bit `start + r` of `words`, from the
 * lowest bit of each word. */
typedef uint32_t (*eqk_select_valid)(const uint64_t *restrict words, size_t start,
                                     const uint32_t *restrict rows, uint32_t n,
                                     uint32_t *restrict out);

/* `out[i] = a[i] op b[i]` for i in 0..n: vector and vector, vector and scalar, scalar
 * and vector, the operands in that order. */
typedef void (*eqk_map_vv_i64)(const int64_t *restrict a, const int64_t *restrict b, uint32_t n,
                               int64_t *restrict out);
typedef void (*eqk_map_vs_i64)(const int64_t *restrict a, int64_t b, uint32_t n,
                               int64_t *restrict out);
typedef void (*eqk_map_sv_i64)(int64_t a, const int64_t *restrict b, uint32_t n,
                               int64_t *restrict out);
typedef void (*eqk_map_vv_f64)(const double *restrict a, const double *restrict b, uint32_t n,
                               double *restrict out);
typedef void (*eqk_map_vs_f64)(const double *restrict a, double b, uint32_t n,
                               double *restrict out);
typedef void (*eqk_map_sv_f64)(double a, const double *restrict b, uint32_t n,
                               double *restrict out);
/* `out[i] = (double)values[i]`, rounded to nearest. */
typedef void (*eqk_to_f64)(const int64_t *restrict values, uint32_t n, double *restrict out);

/* `out[i] = values[rows[i]]`, converted: the selected values packed together. With
 * `rows` NULL, `out[i] = values[i]`. */
typedef void (*eqk_gather_i64)(const int64_t *restrict values, const uint32_t *restrict rows,
                               uint32_t n, int64_t *restrict out);
typedef void (*eqk_gather_f64)(const double *restrict values, const uint32_t *restrict rows,
                               uint32_t n, double *restrict out);
typedef void (*eqk_gather_u32_i64)(const uint32_t *restrict values,
                                   const uint32_t *restrict rows, uint32_t n,
                                   int64_t *restrict out);
typedef void (*eqk_gather_i64_f64)(const int64_t *restrict values,
                                   const uint32_t *restrict rows, uint32_t n,
                                   double *restrict out);

/* For i in 0..n, `values[i]` into `states[groups[i]]`. */
typedef void (*eqk_count)(int64_t *restrict states, const size_t *restrict groups, uint32_t n);
typedef uint32_t (*eqk_sum_i64)(int64_t *restrict states, const size_t *restrict groups,
                                const int64_t *restrict values, uint32_t n);
typedef void (*eqk_sum_i64_wrapping)(int64_t *restrict states, const size_t *restrict groups,
                                     const int64_t *restrict values, uint32_t n);
typedef void (*eqk_fold_i64)(int64_t *restrict states, const size_t *restrict groups,
                             const int64_t *restrict values, uint32_t n);
typedef void (*eqk_fold_f64)(double *restrict states, const size_t *restrict groups,
                             const double *restrict values, uint32_t n);
typedef void (*eqk_average)(struct eqk_average *restrict states,
                            const size_t *restrict groups, const double *restrict values,
                            uint32_t n);

/* Without a group-by: for i in 0..n, `values[i]` into the one `*state`, starting from its
 * value and in row order, as the grouped folds. It may be kept in a register and stored
 * once, as nothing else reads it during the call. */
typedef uint32_t (*eqk_reduce_sum_i64)(int64_t *restrict state, const int64_t *restrict values,
                                       uint32_t n);
typedef void (*eqk_reduce_i64)(int64_t *restrict state, const int64_t *restrict values,
                               uint32_t n);
typedef void (*eqk_reduce_f64)(double *restrict state, const double *restrict values,
                               uint32_t n);

struct eqk_kernels {
    eqk_select_i64 select_i64[6];       /* by eqk_cmp */
    eqk_select_f64 select_f64[6];       /* by eqk_cmp */
    eqk_select_u32 select_code[2];      /* EQK_EQ, EQK_NE */
    eqk_select_pairs_i64 pairs_i64[6];  /* by eqk_cmp */
    eqk_select_pairs_f64 pairs_f64[6];  /* by eqk_cmp */
    eqk_select_valid select_valid;
    eqk_map_vv_i64 map_vv_i64[3];       /* by eqk_arith, no div */
    eqk_map_vs_i64 map_vs_i64[3];
    eqk_map_sv_i64 map_sv_i64[3];
    eqk_map_vv_f64 map_vv_f64[4];       /* by eqk_arith */
    eqk_map_vs_f64 map_vs_f64[4];
    eqk_map_sv_f64 map_sv_f64[4];
    eqk_to_f64 to_f64;
    eqk_gather_i64 gather_i64;
    eqk_gather_f64 gather_f64;
    eqk_gather_u32_i64 gather_code;
    eqk_gather_i64_f64 gather_i64_f64;
    eqk_count count;
    eqk_sum_i64 sum_i64;
    eqk_fold_i64 min_i64;
    eqk_fold_i64 max_i64;
    eqk_fold_f64 sum_f64;
    eqk_fold_f64 min_f64;
    eqk_fold_f64 max_f64;
    eqk_average average;
    eqk_reduce_sum_i64 reduce_sum_i64;
    eqk_reduce_i64 reduce_min_i64;
    eqk_reduce_i64 reduce_max_i64;
    eqk_reduce_f64 reduce_sum_f64;
    eqk_reduce_f64 reduce_min_f64;
    eqk_reduce_f64 reduce_max_f64;
    eqk_sum_i64_wrapping sum_i64_wrapping;
    eqk_reduce_i64 reduce_sum_i64_wrapping;
};

#endif
