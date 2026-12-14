#ifndef WEIGHTED_PROJECTION_H
#define WEIGHTED_PROJECTION_H

#include <stddef.h>

#define WP_MAX_N 128u
#define WP_MAX_ITERATIONS 64u

enum wp_status {
    WP_PROJECTED = 0,
    WP_BOX_ONLY = 1,
    WP_FALLBACK = 2,
    WP_INFEASIBLE = -1,
    WP_INVALID = -2
};

enum wp_reason {
    WP_REASON_NONE = 0,
    WP_REASON_NONFINITE_PROPOSAL = 1,
    WP_REASON_NUMERIC_BRACKET = 2,
    WP_REASON_NUMERIC_FINAL_CHECK = 3
};

typedef struct {
    double weighted_l1;
    double minnorm_weighted_l1;
    double effective_budget;
    double physical_budget_residual;
    double multiplier_upper;
    unsigned iterations_used;
    int status;
    int reason;
    int feasible;
} wp_info;

/*
 * Project proposal onto a box intersected with a weighted absolute-input
 * budget. The box-only projection is returned when feasible. Otherwise a
 * fixed number of dual bisections is used and the FEASIBLE multiplier
 * endpoint is returned. The minimum-absolute-input point of the box is
 * the fallback. No allocation, locks, I/O, or data-dependent iteration
 * count occurs in the constrained bisection loop.
 *
 * The feasible set is tightened from budget to budget-numeric_guard.
 * numeric_guard is an externally supplied engineering margin, not a
 * formally derived machine-arithmetic certificate. Long-double sums and
 * final checks reduce numerical risk but do not establish formal safety.
 *
 * Outputs must not alias any input array. All pointers must refer to at
 * least n valid elements. WP_INVALID and WP_INFEASIBLE carry NO feasible
 * command guarantee. Callers must inspect info.feasible before use.
 * This is a host reference kernel, not PLC code or a certified runtime.
 */
int wp_project(size_t n, const double *proposal, const double *lower,
               const double *upper, const double *weight, double budget,
               double numeric_guard, unsigned iterations, double *output,
               wp_info *info);

unsigned wp_long_double_mantissa_bits(void);

#endif
