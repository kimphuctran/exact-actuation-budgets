#!/usr/bin/env python3
"""Build and measure a C99 projection reference kernel on the current host.

Outputs are empirical host timing and floating-point residual evidence.
They are not PLC/HIL experiments, WCET bounds, or numerical safety proofs.
"""
from __future__ import annotations

import argparse
import ctypes as ct
import csv
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import Bounds, LinearConstraint, brentq, minimize


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
DIMENSIONS = (2, 8, 32, 128)
ITERATIONS = (8, 16, 24)
SEED = 26012117


class Info(ct.Structure):
    _fields_ = [(name, ct.c_double) for name in (
        "weighted_l1", "minnorm_weighted_l1", "effective_budget",
        "physical_budget_residual", "multiplier_upper")] + [
        ("iterations_used", ct.c_uint), ("status", ct.c_int),
        ("reason", ct.c_int), ("feasible", ct.c_int)]


def build() -> tuple[ct.CDLL, list[list[str]]]:
    compiler = shutil.which("gcc") or shutil.which("cc")
    if compiler is None:
        raise RuntimeError("A C compiler is required; no tool is installed automatically")
    common = [compiler, "-O2", "-std=c99", "-Wall", "-Wextra", "-Wpedantic",
              "-fno-fast-math", "-ffp-contract=off"]
    commands = [
        common + ["-fPIC", "-shared", str(HERE / "weighted_projection.c"),
                  "-lm", "-o", str(HERE / "libweighted_projection.so")],
        common + [str(HERE / "weighted_projection.c"),
                  str(HERE / "benchmark_projection.c"), "-lm", "-o",
                  str(HERE / "benchmark_projection")],
    ]
    for command in commands:
        subprocess.run(command, check=True, capture_output=True, text=True)
    library = ct.CDLL(str(HERE / "libweighted_projection.so"))
    vector = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")
    library.wp_project.argtypes = [ct.c_size_t, vector, vector, vector, vector,
                                   ct.c_double, ct.c_double, ct.c_uint,
                                   vector, ct.POINTER(Info)]
    library.wp_project.restype = ct.c_int
    library.wp_long_double_mantissa_bits.restype = ct.c_uint
    return library, commands


def evaluate(library, v, lo, hi, weights, budget, guard, iterations):
    arrays = [np.ascontiguousarray(array, dtype=np.float64) for array in (v, lo, hi, weights)]
    result = np.full(len(v), np.nan, dtype=np.float64)
    info = Info()
    status = library.wp_project(len(v), *arrays, budget, guard, iterations,
                                result, ct.byref(info))
    return result, info, status


def resource(value, weights) -> np.longdouble:
    return np.sum(np.asarray(weights, dtype=np.longdouble) *
                  np.abs(np.asarray(value, dtype=np.longdouble)), dtype=np.longdouble)


def objective(value, proposal) -> float:
    difference = np.asarray(value, dtype=np.longdouble)-np.asarray(proposal, dtype=np.longdouble)
    return float(np.longdouble(0.5)*np.sum(difference*difference, dtype=np.longdouble))


def generate_case(rng, n):
    for _ in range(100):
        center = rng.uniform(-0.6, 0.6, n)
        radius = rng.uniform(0.1, 1.2, n)
        lo, hi = center-radius, center+radius
        weights = rng.uniform(0.2, 2.0, n)
        proposal = rng.normal(0.0, 2.5, n)
        minimum = resource(np.clip(np.zeros(n), lo, hi), weights)
        unprojected = resource(np.clip(proposal, lo, hi), weights)
        if unprojected-minimum > np.longdouble(1e-7):
            budget = float(minimum+rng.uniform(0.15, 0.85)*(unprojected-minimum))
            scale = float(resource(np.maximum(np.abs(lo), np.abs(hi)), weights))
            guard = 64*np.finfo(float).eps*(1+budget+scale)
            return proposal, lo, hi, weights, budget, guard
    raise RuntimeError("Could not generate an active-budget precision case")


def reference_projection(v, lo, hi, weights, budget, guard):
    effective = np.longdouble(budget)-np.longdouble(guard)
    vld, wld = np.asarray(v, dtype=np.longdouble), np.asarray(weights, dtype=np.longdouble)

    def point(multiplier):
        raw = np.sign(vld)*np.maximum(np.abs(vld)-np.longdouble(multiplier)*wld, 0)
        return np.clip(np.asarray(raw, dtype=float), lo, hi)

    def residual(multiplier):
        return float(resource(point(multiplier), weights)-effective)

    if residual(0.0) <= 0:
        return point(0.0), 0.0
    upper = float(2*np.max(np.abs(vld)/wld))
    multiplier = brentq(residual, 0.0, upper, xtol=5e-15,
                        rtol=4*np.finfo(float).eps, maxiter=300)
    return point(multiplier), multiplier


def qp_audit(v, lo, hi, weights, budget, guard, reference):
    """Independent epigraph-form convex quadratic program via SciPy SLSQP."""
    n = len(v)
    effective_ld = np.longdouble(budget)-np.longdouble(guard)
    effective = float(effective_ld)
    if np.longdouble(effective) > effective_ld:
        effective = np.nextafter(effective, -np.inf)
    eye = np.eye(n)
    matrix = np.vstack([np.hstack([eye, -eye]), np.hstack([-eye, -eye]),
                        np.hstack([np.zeros((1, n)), weights.reshape(1, n)])])
    upper_constraint = np.concatenate([np.zeros(2*n), [effective]])
    constraints = LinearConstraint(matrix, -np.inf, upper_constraint)
    start_u = np.clip(np.zeros(n), lo, hi)
    start = np.concatenate([start_u, np.abs(start_u)])
    bounds = Bounds(np.concatenate([lo, np.zeros(n)]),
                    np.concatenate([hi, np.maximum(np.abs(lo), np.abs(hi))]))

    def fun(z):
        return 0.5*np.dot(z[:n]-v, z[:n]-v)

    def jac(z):
        return np.concatenate([z[:n]-v, np.zeros(n)])

    beginning = time.perf_counter()
    result = minimize(fun, start, jac=jac, bounds=bounds, constraints=constraints,
                      method="SLSQP", options={"ftol": 1e-11, "maxiter": 1000})
    duration = time.perf_counter()-beginning
    u = result.x[:n]
    return {
        "success": bool(result.success), "status": int(result.status),
        "message": str(result.message), "iterations": int(result.nit),
        "seconds": duration, "objective": objective(u, v),
        "objective_difference_vs_dual_reference": objective(u, v)-objective(reference, v),
        "norm_difference_vs_dual_reference": float(np.linalg.norm(u-reference)),
        "physical_budget_residual": float(resource(u, weights)-np.longdouble(budget)),
        "effective_budget_residual": float(resource(u, weights)-effective_ld),
        "box_residual": float(max(0.0, np.max(lo-u), np.max(u-hi))),
    }


def precision_study(library, case_count, audit_count):
    rng = np.random.default_rng(SEED)
    rows = []
    audits = []
    input_rows = []
    for n in DIMENSIONS:
        for case_index in range(case_count):
            v, lo, hi, weights, budget, guard = generate_case(rng, n)
            reference, multiplier = reference_projection(v, lo, hi, weights, budget, guard)
            ref_objective = objective(reference, v)
            input_rows.append({"n": n, "case_index": case_index, "proposal": v.tolist(),
                               "lower": lo.tolist(), "upper": hi.tolist(),
                               "weights": weights.tolist(), "budget": budget,
                               "numeric_guard": guard})
            if case_index < audit_count:
                audit = qp_audit(v, lo, hi, weights, budget, guard, reference)
                audit.update({"n": n, "case_index": case_index})
                audits.append(audit)
            for iterations in ITERATIONS:
                output, info, status = evaluate(library, v, lo, hi, weights,
                                                budget, guard, iterations)
                value = objective(output, v)
                eff = np.longdouble(budget)-np.longdouble(guard)
                rows.append({
                    "n": n, "case_index": case_index, "iterations": iterations,
                    "status": status, "feasible": info.feasible,
                    "budget": budget, "numeric_guard": guard,
                    "objective": value, "reference_objective": ref_objective,
                    "absolute_objective_gap": value-ref_objective,
                    "relative_objective_gap": (value-ref_objective)/(1+ref_objective),
                    "l2_error_vs_reference": float(np.linalg.norm(output-reference)),
                    "max_coordinate_error_vs_reference": float(np.max(np.abs(output-reference))),
                    "physical_budget_residual": float(resource(output, weights)-np.longdouble(budget)),
                    "effective_budget_residual": float(resource(output, weights)-eff),
                    "box_residual": float(max(0.0, np.max(lo-output), np.max(output-hi))),
                    "multiplier_upper": info.multiplier_upper,
                    "reference_multiplier": multiplier,
                    "iterations_used": info.iterations_used,
                })
        print(f"Precision cases completed for n={n}", flush=True)
    with (RESULTS / "precision_cases.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (RESULTS / "precision_inputs.json").write_text(json.dumps(input_rows, indent=2)+"\n")
    (RESULTS / "independent_scipy_qp_audit.json").write_text(json.dumps(audits, indent=2)+"\n")
    return rows, audits


def validation_cases(library):
    lo, hi, weights = np.array([-1.0, 0.2]), np.array([1.0, 0.9]), np.array([1.0, 2.0])
    cases = [
        ("nan_proposal", [np.nan, 0.8], lo, hi, weights, 1.0, 1e-12, 24, 2, 1),
        ("infinite_proposal", [np.inf, 0.8], lo, hi, weights, 1.0, 1e-12, 24, 2, 1),
        ("zero_weight", [0.8, 0.8], lo, hi, np.array([1.0, 0.0]), 1.0, 1e-12, 24, -2, 0),
        ("reversed_box", [0.8, 0.8], np.array([1.1, 0.2]), hi, weights, 1.0, 1e-12, 24, -2, 0),
        ("insufficient_budget", [0.8, 0.8], lo, hi, weights, 0.1, 1e-12, 24, -1, 0),
        ("margin_removes_boundary_feasibility", [0.8, 0.8], lo, hi, weights, 0.4, 1e-12, 24, -1, 0),
        ("iteration_cap", [0.8, 0.8], lo, hi, weights, 1.0, 1e-12, 65, -2, 0),
    ]
    reports = []
    for name, v, lower, upper, w, budget, guard, iterations, expected, feasible in cases:
        output, info, status = evaluate(library, np.array(v), lower, upper, w, budget, guard, iterations)
        assert status == expected and info.feasible == feasible, name
        reports.append({"case": name, "status": status, "feasible": bool(info.feasible),
                        "reason": info.reason, "passed": True,
                        "output_if_feasible": output.tolist() if info.feasible else None})
    (RESULTS / "validation_cases.json").write_text(json.dumps(reports, indent=2)+"\n")
    return reports


def summarise_precision(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["n"], row["iterations"])].append(row)
    summaries = []
    for (n, iterations), group in sorted(groups.items()):
        summaries.append({
            "n": n, "iterations": iterations, "cases": len(group),
            "all_feasible": all(item["feasible"] == 1 for item in group),
            "max_l2_error": max(item["l2_error_vs_reference"] for item in group),
            "max_relative_objective_gap": max(item["relative_objective_gap"] for item in group),
            "max_absolute_objective_gap": max(item["absolute_objective_gap"] for item in group),
            "max_physical_budget_residual": max(item["physical_budget_residual"] for item in group),
            "max_effective_budget_residual": max(item["effective_budget_residual"] for item in group),
            "max_box_residual": max(item["box_residual"] for item in group),
        })
    return summaries


def summarise_timings(path):
    groups = defaultdict(list)
    feasible = defaultdict(list)
    residuals = defaultdict(list)
    statuses = defaultdict(set)
    with path.open() as handle:
        for row in csv.DictReader(handle):
            key = (int(row["n"]), int(row["iterations"]))
            groups[key].append(int(row["elapsed_ns"]))
            feasible[key].append(int(row["feasible"]))
            residuals[key].append(float(row["physical_budget_residual"]))
            statuses[key].add(int(row["status"]))
    summaries = []
    for (n, iterations), values in sorted(groups.items()):
        data = np.asarray(values, dtype=float)
        key = (n, iterations)
        summaries.append({"n": n, "iterations": iterations, "samples": len(values),
                          "min_ns": int(min(values)), "median_ns": float(np.median(data)),
                          "p95_ns": float(np.percentile(data, 95)),
                          "p99_ns": float(np.percentile(data, 99)),
                          "max_observed_ns": int(max(values)), "mean_ns": float(np.mean(data)),
                          "std_ns": float(np.std(data)),
                          "all_feasible": all(feasible[key]),
                          "statuses": sorted(statuses[key]),
                          "max_physical_budget_residual": max(residuals[key])})
    return summaries


def environment(commands, library):
    cpu_model = "unknown"
    if Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu_model = line.partition(":")[2].strip()
                break
    try:
        affinity = sorted(os.sched_getaffinity(0))
    except AttributeError:
        affinity = []
    compiler_version = subprocess.run([commands[0][0], "--version"], capture_output=True,
                                      text=True, check=True).stdout.splitlines()[0]
    return {"platform": platform.platform(), "python": sys.version,
            "numpy": np.__version__, "scipy": scipy.__version__,
            "cpu_model": cpu_model, "available_affinity": affinity,
            "benchmark_pinned_cpu": affinity[0] if affinity else None,
            "compiler": compiler_version, "build_commands": commands,
            "blas_thread_environment": {key: os.environ.get(key) for key in
                                        ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
            "long_double_mantissa_bits": int(library.wp_long_double_mantissa_bits()),
            "seed_python_cases": SEED, "seed_c_benchmark": "0x5D78326A1349BEEF + n",
            "benchmark_workload": "64 fixed synthetic feasible active-budget cases per dimension, reused across iteration counts; malformed/infeasible cases tested separately.",
            "st_compiler_on_path": {name: shutil.which(name) for name in ("iec2c", "iec2iec")},
            "timing_scope": "C-side clock_gettime interval around one kernel call; no ctypes overhead",
            "timing_limit": "Shared host under ordinary OS scheduling; observed maxima are not WCET bounds.",
            "kernel_allocation": "No allocation in wp_project; input/output storage supplied by caller.",
            "numeric_margin": "64*DBL_EPSILON*(1+budget+sum_i weight_i*max(abs(lower_i),abs(upper_i))); empirical engineering margin, not formal rounding proof.",
            "source_sha256": {name: hashlib.sha256((HERE/name).read_bytes()).hexdigest()
                              for name in ("weighted_projection.c", "weighted_projection.h",
                                           "benchmark_projection.c", "run_runtime_study.py")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--precision-cases", type=int, default=64)
    parser.add_argument("--qp-audits-per-dimension", type=int, default=4)
    parser.add_argument("--timing-samples", type=int, default=10000)
    parser.add_argument("--warmups", type=int, default=2000)
    args = parser.parse_args()
    if min(args.precision_cases, args.qp_audits_per_dimension, args.timing_samples) < 1:
        parser.error("Case and sample counts must be positive")
    RESULTS.mkdir(parents=True, exist_ok=True)
    library, commands = build()
    env = environment(commands, library)
    (RESULTS / "environment.json").write_text(json.dumps(env, indent=2)+"\n")
    validations = validation_cases(library)
    rows, audits = precision_study(library, args.precision_cases, args.qp_audits_per_dimension)
    timing_path = RESULTS / "timings_raw.csv"
    command = [str(HERE / "benchmark_projection"), str(timing_path),
               str(args.timing_samples), str(args.warmups)]
    selected_cpu = env["benchmark_pinned_cpu"]
    set_affinity = (lambda: os.sched_setaffinity(0, {selected_cpu})) if selected_cpu is not None else None
    benchmark = subprocess.run(command, check=True, capture_output=True, text=True,
                               preexec_fn=set_affinity)
    (RESULTS / "benchmark_stdout.txt").write_text(benchmark.stdout)
    timing_summary = summarise_timings(timing_path)
    summary = {"scope": "Host-only empirical runtime and numerical study; no PLC/HIL or WCET certification.",
               "counts": vars(args), "precision": summarise_precision(rows),
               "timing": timing_summary,
               "independent_scipy_qp_audits": {
                   "count": len(audits), "successful": sum(item["success"] for item in audits),
                   "max_abs_objective_difference_vs_dual_reference": max(abs(item["objective_difference_vs_dual_reference"]) for item in audits),
                   "max_norm_difference_vs_dual_reference": max(item["norm_difference_vs_dual_reference"] for item in audits),
                   "max_effective_budget_residual": max(item["effective_budget_residual"] for item in audits)},
               "validation_cases": validations,
               "limitations": ["Numerical slack is heuristic and measured, not a formal floating-point certificate.",
                               "A fixed arithmetic iteration count does not establish a hardware WCET bound.",
                               "Shared-host load, cache state, CPU frequency and OS scheduling influence observed timing.",
                               "No PLC or Structured Text compiler, I/O timing, sensor/actuator device, or HIL plant is exercised.",
                               "No epoch/model transport layer is claimed by this numerical kernel."]}
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps({"summary": str(RESULTS / "summary.json"),
                      "precision_rows": len(rows), "timing_rows": 12*args.timing_samples,
                      "qp_audits_successful": summary["independent_scipy_qp_audits"]["successful"]}, indent=2))


if __name__ == "__main__":
    main()
