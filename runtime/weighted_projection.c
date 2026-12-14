#include "weighted_projection.h"

#include <float.h>
#include <math.h>

static double clamp_double(double value, double lower, double upper) {
    if (value < lower) return lower;
    if (value > upper) return upper;
    return value;
}

static void reset_info(wp_info *info) {
    info->weighted_l1 = NAN;
    info->minnorm_weighted_l1 = NAN;
    info->effective_budget = NAN;
    info->physical_budget_residual = NAN;
    info->multiplier_upper = NAN;
    info->iterations_used = 0u;
    info->status = WP_INVALID;
    info->reason = WP_REASON_NONE;
    info->feasible = 0;
}

static long double minimum_point(size_t n, const double *lower,
                                 const double *upper, const double *weight,
                                 double *output) {
    long double sum = 0.0L, correction = 0.0L;
    size_t i;
    for (i = 0u; i < n; ++i) {
        double value = clamp_double(0.0, lower[i], upper[i]);
        long double term = (long double)weight[i] * fabsl((long double)value);
        long double y = term-correction;
        long double next = sum+y;
        correction = (next-sum)-y;
        sum = next;
        if (output != NULL) output[i] = value;
    }
    return sum;
}

static long double dual_point(size_t n, const double *proposal,
                              const double *lower, const double *upper,
                              const double *weight, long double multiplier,
                              double *output) {
    long double sum = 0.0L, correction = 0.0L;
    size_t i;
    for (i = 0u; i < n; ++i) {
        long double v = (long double)proposal[i];
        long double threshold = multiplier*(long double)weight[i];
        long double soft = fabsl(v) > threshold ? fabsl(v)-threshold : 0.0L;
        double value;
        long double term, y, next;
        if (v < 0.0L) soft = -soft;
        if (soft < (long double)lower[i]) soft = (long double)lower[i];
        if (soft > (long double)upper[i]) soft = (long double)upper[i];
        value = clamp_double((double)soft, lower[i], upper[i]);
        term = (long double)weight[i]*fabsl((long double)value);
        y = term-correction;
        next = sum+y;
        correction = (next-sum)-y;
        sum = next;
        if (output != NULL) output[i] = value;
    }
    return sum;
}

static int finish_fallback(size_t n, const double *lower, const double *upper,
                           const double *weight, double budget, double *output,
                           wp_info *info, int reason) {
    long double total = minimum_point(n, lower, upper, weight, output);
    info->weighted_l1 = (double)total;
    info->physical_budget_residual = (double)(total-(long double)budget);
    info->multiplier_upper = NAN;
    info->status = WP_FALLBACK;
    info->reason = reason;
    info->feasible = 1;
    return WP_FALLBACK;
}

int wp_project(size_t n, const double *proposal, const double *lower,
               const double *upper, const double *weight, double budget,
               double numeric_guard, unsigned iterations, double *output,
               wp_info *info) {
    long double effective, minimum, total, multiplier_low, multiplier_high;
    size_t i;
    unsigned k;
    int proposal_finite = 1;
    if (info == NULL) return WP_INVALID;
    reset_info(info);
    if (n == 0u || n > WP_MAX_N || iterations > WP_MAX_ITERATIONS ||
        proposal == NULL || lower == NULL || upper == NULL ||
        weight == NULL || output == NULL ||
        !isfinite(budget) || budget < 0.0 ||
        !isfinite(numeric_guard) || numeric_guard < 0.0) return WP_INVALID;
    for (i = 0u; i < n; ++i) {
        if (!isfinite(lower[i]) || !isfinite(upper[i]) ||
            !isfinite(weight[i]) || weight[i] <= 0.0 || lower[i] > upper[i])
            return WP_INVALID;
        if (!isfinite(proposal[i])) proposal_finite = 0;
    }
    effective = (long double)budget-(long double)numeric_guard;
    info->effective_budget = (double)effective;
    minimum = minimum_point(n, lower, upper, weight, output);
    info->minnorm_weighted_l1 = (double)minimum;
    if (!isfinite(minimum) || minimum > effective) {
        info->weighted_l1 = (double)minimum;
        info->physical_budget_residual = (double)(minimum-(long double)budget);
        info->status = WP_INFEASIBLE;
        return WP_INFEASIBLE;
    }
    if (!proposal_finite)
        return finish_fallback(n, lower, upper, weight, budget, output, info,
                               WP_REASON_NONFINITE_PROPOSAL);

    total = dual_point(n, proposal, lower, upper, weight, 0.0L, output);
    if (total <= effective) {
        info->weighted_l1 = (double)total;
        info->physical_budget_residual = (double)(total-(long double)budget);
        info->multiplier_upper = 0.0;
        info->status = WP_BOX_ONLY;
        info->feasible = 1;
        return WP_BOX_ONLY;
    }

    multiplier_low = 0.0L;
    multiplier_high = 0.0L;
    for (i = 0u; i < n; ++i) {
        long double ratio = fabsl((long double)proposal[i])/(long double)weight[i];
        if (ratio > multiplier_high) multiplier_high = ratio;
    }
    /* A factor of two supplies a conservative zero-soft-threshold bracket. */
    multiplier_high *= 2.0L;
    if (!isfinite(multiplier_high) ||
        dual_point(n, proposal, lower, upper, weight, multiplier_high, NULL) > effective)
        return finish_fallback(n, lower, upper, weight, budget, output, info,
                               WP_REASON_NUMERIC_BRACKET);

    for (k = 0u; k < iterations; ++k) {
        long double midpoint = multiplier_low+0.5L*(multiplier_high-multiplier_low);
        total = dual_point(n, proposal, lower, upper, weight, midpoint, NULL);
        if (total <= effective) multiplier_high = midpoint;
        else multiplier_low = midpoint;
    }
    info->iterations_used = iterations;
    total = dual_point(n, proposal, lower, upper, weight, multiplier_high, output);
    if (!isfinite(total) || total > effective)
        return finish_fallback(n, lower, upper, weight, budget, output, info,
                               WP_REASON_NUMERIC_FINAL_CHECK);
    info->weighted_l1 = (double)total;
    info->physical_budget_residual = (double)(total-(long double)budget);
    info->multiplier_upper = (double)multiplier_high;
    info->status = WP_PROJECTED;
    info->feasible = 1;
    return WP_PROJECTED;
}

unsigned wp_long_double_mantissa_bits(void) { return LDBL_MANT_DIG; }
