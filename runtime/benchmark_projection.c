#define _POSIX_C_SOURCE 200809L
#include "weighted_projection.h"

#include <float.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define CASES 64u
#define MAX_N 128u

typedef struct {
    double proposal[MAX_N], lower[MAX_N], upper[MAX_N], weight[MAX_N];
    double budget, guard;
} benchmark_case;

static benchmark_case cases[CASES];
static volatile double checksum_sink = 0.0;

static uint64_t next_random(uint64_t *state) {
    uint64_t x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x*UINT64_C(2685821657736338717);
}

static double uniform01(uint64_t *state) {
    return (double)(next_random(state) >> 11)*(1.0/9007199254740992.0);
}

static double clamp_value(double value, double lower, double upper) {
    return value < lower ? lower : (value > upper ? upper : value);
}

static uint64_t nanoseconds(void) {
    struct timespec t;
#ifdef CLOCK_MONOTONIC_RAW
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
#else
    clock_gettime(CLOCK_MONOTONIC, &t);
#endif
    return (uint64_t)t.tv_sec*UINT64_C(1000000000)+(uint64_t)t.tv_nsec;
}

static void prepare_cases(size_t n, uint64_t seed) {
    unsigned j;
    size_t i;
    for (j = 0u; j < CASES; ++j) {
        double minimum = 0.0, box_candidate = 0.0, scale = 0.0;
        benchmark_case *c = &cases[j];
        for (i = 0u; i < n; ++i) {
            double center = 1.2*uniform01(&seed)-0.6;
            double radius = 0.1+1.1*uniform01(&seed);
            double z, p;
            c->lower[i] = center-radius;
            c->upper[i] = center+radius;
            c->weight[i] = 0.2+1.8*uniform01(&seed);
            c->proposal[i] = (uniform01(&seed) < 0.5 ? -1.0 : 1.0)*
                             (1.5+2.5*uniform01(&seed));
            z = clamp_value(0.0, c->lower[i], c->upper[i]);
            p = clamp_value(c->proposal[i], c->lower[i], c->upper[i]);
            minimum += c->weight[i]*fabs(z);
            box_candidate += c->weight[i]*fabs(p);
            scale += c->weight[i]*fmax(fabs(c->lower[i]),fabs(c->upper[i]));
        }
        /* Time the active-budget projection path. If every proposal was
           already the minimum-input box endpoint, select the farthest
           endpoint instead; infeasible inputs are tested separately. */
        if (box_candidate-minimum < 1.0e-8) {
            box_candidate = 0.0;
            for (i = 0u; i < n; ++i) {
                double p;
                c->proposal[i] = fabs(c->lower[i]) > fabs(c->upper[i]) ? -4.0 : 4.0;
                p = clamp_value(c->proposal[i],c->lower[i],c->upper[i]);
                box_candidate += c->weight[i]*fabs(p);
            }
        }
        c->budget = minimum+(0.2+0.5*uniform01(&seed))*(box_candidate-minimum);
        c->guard = 64.0*DBL_EPSILON*(1.0+c->budget+scale);
    }
}

int main(int argc, char **argv) {
    const unsigned dimensions[] = {2u,8u,32u,128u};
    const unsigned iterations[] = {8u,16u,24u};
    unsigned repetitions = 10000u, warmups = 2000u;
    unsigned d, k, trial;
    double output[MAX_N];
    wp_info info;
    FILE *csv;
    if (argc < 2) {
        fprintf(stderr,"usage: benchmark_projection OUTPUT_CSV [repetitions] [warmups]\n");
        return 2;
    }
    if (argc > 2) repetitions = (unsigned)strtoul(argv[2],NULL,10);
    if (argc > 3) warmups = (unsigned)strtoul(argv[3],NULL,10);
    if (repetitions == 0u || repetitions > 10000000u || warmups > 10000000u) return 2;
    csv = fopen(argv[1],"w");
    if (csv == NULL) return 3;
    fprintf(csv,"n,iterations,sample,case_index,elapsed_ns,status,feasible,physical_budget_residual\n");
    for (d = 0u; d < 4u; ++d) {
        size_t n = dimensions[d];
        prepare_cases(n,UINT64_C(0x5D78326A1349BEEF)+n);
        for (k = 0u; k < 3u; ++k) {
            for (trial = 0u; trial < warmups; ++trial) {
                benchmark_case *c = &cases[trial%CASES];
                wp_project(n,c->proposal,c->lower,c->upper,c->weight,
                           c->budget,c->guard,iterations[k],output,&info);
                checksum_sink += output[0]*1.0e-12;
            }
            for (trial = 0u; trial < repetitions; ++trial) {
                benchmark_case *c = &cases[trial%CASES];
                uint64_t start = nanoseconds();
                int status = wp_project(n,c->proposal,c->lower,c->upper,c->weight,
                                        c->budget,c->guard,iterations[k],output,&info);
                uint64_t elapsed = nanoseconds()-start;
                checksum_sink += output[0]*1.0e-12;
                fprintf(csv,"%zu,%u,%u,%u,%" PRIu64 ",%d,%d,%.17g\n",
                        n,iterations[k],trial,trial%CASES,elapsed,status,
                        info.feasible,info.physical_budget_residual);
            }
        }
    }
    fclose(csv);
    printf("Host samples complete; checksum=%.17g; LDBL_MANT_DIG=%u\n",
           checksum_sink,wp_long_double_mantissa_bits());
    return 0;
}
