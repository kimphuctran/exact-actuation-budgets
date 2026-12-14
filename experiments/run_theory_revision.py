"""Reproduce the arbitrary-diagonal and scalable-budget revision studies."""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import platform
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
from scipy.optimize import linprog

from contracts import Contract, exact_budget, random_contract
from scalable_budget import (
    centre_candidates,
    exact_block_budget,
    general_intervals,
    general_input_minimum,
    general_input_vertex_budget,
    general_magnitudes,
    general_precision,
    general_row_requirements,
    general_vertex_budget,
    nested_graph_partitions,
    partition_budget,
    timed_partition_budget,
    witness_lower_bound,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "theory_revision"


def json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def save_json(name, data):
    (OUTPUT / name).write_text(
        json.dumps(data, indent=2, default=json_default) + "\n"
    )


def save_csv(name, rows):
    if not rows:
        return
    with (OUTPUT / name).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def state_knots(m, r):
    knots = []
    for L, H in zip(m - r, m + r):
        values = [float(L), float(H)]
        if L <= 0 <= H:
            values.append(0.0)
        knots.append(sorted(set(values)))
    return np.asarray(list(itertools.product(*knots)))


def scalar_lp_bounds(A, b, W, rho, eta, states, row):
    flow = states @ A[row]
    allowed = rho[row] * np.abs(states[:, row]) + eta[row] - W[row]
    matrix = np.concatenate((
        np.full((len(states), 1), b[row]),
        np.full((len(states), 1), -b[row]),
    ))
    right = np.concatenate((allowed - flow, allowed + flow))
    low = linprog([1.0], A_ub=matrix, b_ub=right,
                  bounds=[(None, None)], method="highs")
    high = linprog([-1.0], A_ub=matrix, b_ub=right,
                   bounds=[(None, None)], method="highs")
    return low, high


def joint_minimum_lp(A, b, W, rho, eta, gamma, states):
    n = len(b)
    matrix, right = [], []
    flow = states @ A.T
    for i in range(n):
        allowed = rho[i] * np.abs(states[:, i]) + eta[i] - W[i]
        for k in range(len(states)):
            positive = np.zeros(2 * n)
            positive[i] = b[i]
            matrix.append(positive)
            right.append(allowed[k] - flow[k, i])
            negative = -positive
            matrix.append(negative)
            right.append(allowed[k] + flow[k, i])
        absolute_positive = np.zeros(2 * n)
        absolute_positive[i], absolute_positive[n + i] = 1.0, -1.0
        absolute_negative = np.zeros(2 * n)
        absolute_negative[i], absolute_negative[n + i] = -1.0, -1.0
        matrix.extend((absolute_positive, absolute_negative))
        right.extend((0.0, 0.0))
    return linprog(
        np.concatenate((np.zeros(n), gamma)),
        A_ub=np.asarray(matrix), b_ub=np.asarray(right),
        bounds=[(None, None)] * n + [(0, None)] * n,
        method="highs",
    )


def physical_input_lp(A, B, W, rho, eta, gamma, states, caps=None):
    """Independent LP directly imposing the original state-wise inequalities."""
    n, inputs = B.shape
    matrix, right = [], []
    flow = states @ A.T
    for i in range(n):
        allowed = rho[i] * np.abs(states[:, i]) + eta[i] - W[i]
        positive = np.concatenate((B[i], np.zeros(inputs)))
        for k in range(len(states)):
            matrix.extend((positive, -positive))
            right.extend((allowed[k] - flow[k, i], allowed[k] + flow[k, i]))
    for j in range(inputs):
        positive = np.zeros(2 * inputs)
        positive[j], positive[inputs + j] = 1, -1
        negative = positive.copy()
        negative[j] = -1
        matrix.extend((positive, negative))
        right.extend((0.0, 0.0))
    bounds = ([(None, None)] * inputs if caps is None
              else [(-float(x), float(x)) for x in caps])
    return linprog(
        np.concatenate((np.zeros(inputs), gamma)),
        A_ub=np.asarray(matrix), b_ub=np.asarray(right),
        bounds=bounds + [(0, None)] * inputs, method="highs",
    )


def general_input_checks(seed, cases=48):
    rng = np.random.default_rng(seed)
    records, parameters = [], []
    maximum_lp_error = maximum_interpolation_violation = 0.0
    finite_uniform, infeasible_uniform, interpolations = 0, 0, 0
    for case in range(cases):
        n = 2 + case % 2
        inputs = n + ((case // 2) % 3) - 1
        A = rng.uniform(-.35, .35, (n, n))
        np.fill_diagonal(A, rng.uniform(-1.2, 1.2, n))
        B = rng.uniform(-.6, .6, (n, inputs))
        if inputs >= n:
            B[:, :n] += np.eye(n)
        X, W = rng.uniform(.7, 1.3, n), rng.uniform(.001, .02, n)
        rho, rbar = rng.uniform(.1, .8, n), rng.uniform(.05, .2, n)
        eta = general_precision(A, W, rho, rbar) + rng.uniform(.08, .2, n)
        gamma = rng.uniform(.5, 1.5, inputs)
        caps = rng.uniform(.1, .5, inputs) if (case // 6) % 2 else None
        m = rng.uniform(-1, 1, n) * (X - rbar)
        fixed = general_input_minimum(A, B, W, rho, eta, gamma, m, rbar, caps)
        physical = physical_input_lp(
            A, B, W, rho, eta, gamma, state_knots(m, rbar), caps
        )
        if fixed["status"] != physical.status:
            raise AssertionError(("General-input LP feasibility differs", case))
        error = None
        if physical.success:
            error = abs(fixed["budget"] - physical.fun)
            maximum_lp_error = max(maximum_lp_error, error)
        uniform = general_input_vertex_budget(
            A, B, X, W, rho, eta, rbar, gamma, caps
        )
        local_violation = 0.0
        if np.isfinite(uniform["budget"]):
            finite_uniform += 1
            grid = centre_candidates(X, rbar)
            lookup = {tuple(x["centre"]): x["input"]
                      for x in uniform["solutions"]}
            for _ in range(10):
                centre = rng.uniform(-1, 1, n) * (X - rbar)
                adjacent = []
                for j, values in enumerate(grid):
                    index = min(max(np.searchsorted(values, centre[j]), 1), len(values) - 1)
                    left, right = values[index - 1], values[index]
                    fraction = (centre[j] - left) / (right - left)
                    adjacent.append(((left, 1 - fraction), (right, fraction)))
                interpolated = np.zeros(inputs)
                for combination in itertools.product(*adjacent):
                    corner = tuple(z[0] for z in combination)
                    weight = np.prod([z[1] for z in combination])
                    interpolated += weight * lookup[corner]
                lo, hi = general_intervals(
                    A, np.ones(n), W, rho, eta, centre, rbar
                )
                violation = max(0.0, float(np.max(lo - B @ interpolated)),
                                float(np.max(B @ interpolated - hi)),
                                float(gamma @ np.abs(interpolated) - uniform["budget"]))
                if caps is not None:
                    violation = max(violation, float(np.max(np.abs(interpolated) - caps)))
                local_violation = max(local_violation, violation)
                interior = general_input_minimum(
                    A, B, W, rho, eta, gamma, centre,
                    rng.uniform(0, 1, n) * rbar, caps
                )
                if interior["budget"] > uniform["budget"] + 1e-8:
                    raise AssertionError(("Vertex budget missed an interior box", case))
                interpolations += 1
            maximum_interpolation_violation = max(
                maximum_interpolation_violation, local_violation
            )
        else:
            infeasible_uniform += 1
        records.append({
            "case": case, "states": n, "inputs": inputs,
            "has_caps": caps is not None, "fixed_lp_status": fixed["status"],
            "fixed_lp_error": error, "vertices": uniform["vertices"],
            "infeasible_vertices": uniform["infeasible_vertices"],
            "uniform_budget": uniform["budget"] if np.isfinite(uniform["budget"]) else None,
            "maximum_interpolation_violation": local_violation,
        })
        parameters.append({
            "case": case, "A": A, "B": B, "X": X, "W": W,
            "rho": rho, "eta": eta, "rbar": rbar, "gamma": gamma,
            "caps": caps, "fixed_centre": m,
        })
    underactuated = general_input_vertex_budget(
        np.eye(2), np.ones((2, 1)), np.ones(2), np.zeros(2), np.zeros(2),
        np.zeros(2), np.zeros(2), np.ones(1)
    )
    if not np.isinf(underactuated["budget"]):
        raise AssertionError("The underactuated counterexample must be infeasible")
    save_csv("general_input_checks.csv", records)
    save_json("general_input_parameters.json", parameters)
    return {
        "cases": cases, "maximum_fixed_box_lp_error": maximum_lp_error,
        "uniformly_feasible_cases": finite_uniform,
        "uniformly_infeasible_cases": infeasible_uniform,
        "interior_interpolations": interpolations,
        "maximum_interpolation_violation": maximum_interpolation_violation,
        "underactuated_counterexample_infeasible_vertices": underactuated["infeasible_vertices"],
    }


def arbitrary_diagonal_checks(seed, cases):
    rng = np.random.default_rng(seed)
    regime_names = [
        "negative_large", "negative_small", "nonnegative_small",
        "positive_large", "equal_positive", "equal_negative",
    ]
    records, parameters = [], []
    for case in range(cases):
        n = 1 + case % 4
        regime = regime_names[(case // 4) % len(regime_names)]
        rho = rng.uniform(.05, .95, n)
        if regime == "negative_large":
            diagonal = -rho - rng.uniform(.05, 1.0, n)
        elif regime == "negative_small":
            diagonal = -rho * rng.uniform(0.0, .95, n)
        elif regime == "nonnegative_small":
            diagonal = rho * rng.uniform(0.0, .95, n)
        elif regime == "positive_large":
            diagonal = rho + rng.uniform(.05, 1.0, n)
        elif regime == "equal_positive":
            diagonal = rho.copy()
        else:
            diagonal = -rho
        A = rng.uniform(-.4, .4, (n, n))
        np.fill_diagonal(A, diagonal)
        b, X = rng.uniform(.2, 2.0, n), rng.uniform(.5, 1.5, n)
        W, rbar = rng.uniform(.001, .05, n), rng.uniform(.05, .25, n) * X
        required = general_precision(A, W, rho, rbar)
        eta = required + rng.uniform(.0, .15, n)
        gamma = rng.uniform(.5, 1.5, n)
        r = rng.uniform(0.0, 1.0, n) * rbar
        m = rng.uniform(-1.0, 1.0, n) * (X - r)
        if case % 2 == 0:
            m = rng.uniform(-1.0, 1.0, n) * r
        if case % 5 == 0:
            m, r, eta = np.zeros(n), rbar.copy(), required.copy()
        lo, hi = general_intervals(A, b, W, rho, eta, m, r)
        states = state_knots(m, r)
        bound_error = 0.0
        for i in range(n):
            low, high = scalar_lp_bounds(A, b, W, rho, eta, states, i)
            if not (low.success and high.success):
                raise AssertionError(("A valid precision case was infeasible", case, i))
            bound_error = max(bound_error, abs(low.x[0] - lo[i]),
                              abs(high.x[0] - hi[i]))
        p = general_magnitudes(A, b, W, rho, eta, m, r)
        joint = joint_minimum_lp(A, b, W, rho, eta, gamma, states)
        if not joint.success:
            raise AssertionError(("Joint LP infeasible", case))
        cost_error = abs(joint.fun - gamma @ p)

        # A centred maximal-width box attains the uniform precision barrier.
        bad_row = case % n
        delta = min(.01, required[bad_row] / 2)
        bad_eta = required.copy()
        bad_eta[bad_row] -= delta
        bad_lo, bad_hi = general_intervals(
            A, b, W, rho, bad_eta, np.zeros(n), rbar
        )
        bad_low, _ = scalar_lp_bounds(
            A, b, W, rho, bad_eta, state_knots(np.zeros(n), rbar), bad_row
        )
        if bad_low.status != 2 or bad_lo[bad_row] <= bad_hi[bad_row]:
            raise AssertionError(("Precision witness failed", case))
        row_error = None
        if case < 72:
            row_maximum = np.zeros(n)
            for centre in itertools.product(*centre_candidates(X, rbar)):
                p_full = general_magnitudes(
                    A, b, W, rho, eta, np.asarray(centre), rbar
                )
                row_maximum = np.maximum(row_maximum, p_full)
            exact_rows = general_row_requirements(A, b, X, W, rho, eta)
            row_error = float(np.max(np.abs(row_maximum - exact_rows)))
        records.append({
            "case": case, "n": n, "regime": regime,
            "state_grid_size": len(states),
            "interval_lp_error": bound_error,
            "joint_minimum_lp_error": float(cost_error),
            "precision_witness_gap": float(bad_lo[bad_row] - bad_hi[bad_row]),
            "precision_witness_lp_status": bad_low.status,
            "uniform_row_bound_error": row_error,
        })
        parameters.append({
            "case": case, "A": A, "b": b, "X": X, "W": W,
            "rho": rho, "eta": eta, "rbar": rbar, "gamma": gamma,
            "m": m, "r": r,
        })
    save_csv("arbitrary_diagonal_checks.csv", records)
    save_json("arbitrary_diagonal_parameters.json", parameters)
    return {
        "cases": cases,
        "dimensions": [1, 2, 3, 4],
        "regimes": regime_names,
        "maximum_interval_lp_error": max(r["interval_lp_error"] for r in records),
        "maximum_joint_minimum_lp_error": max(r["joint_minimum_lp_error"] for r in records),
        "precision_failures_detected": sum(r["precision_witness_lp_status"] == 2 for r in records),
        "maximum_uniform_row_bound_error": max(
            r["uniform_row_bound_error"] for r in records
            if r["uniform_row_bound_error"] is not None
        ),
    }


def small_block_checks(seed, per_dimension=8):
    rng = np.random.default_rng(seed)
    records = []
    for n in (2, 4, 6, 8):
        for case in range(per_dimension):
            kind = "balanced" if case % 4 == 0 else "signed"
            c = random_contract(rng, n, kind=kind)
            exact = exact_budget(c)["budget"]
            sep = float(c.gamma @ c.row_requirements)
            full = exact_block_budget(c, range(n))
            partitions = nested_graph_partitions(c.A, min(n, 8))
            previous = np.inf
            seeds = []
            for size, partition in partitions.items():
                bound = partition_budget(c, partition)
                upper = bound["upper_bound"]
                seeds.extend(x["centre"] for x in bound["blocks"])
                lower = witness_lower_bound(c, seeds, maximum_starts=3)
                if upper < exact - 1e-9 or upper > previous + 1e-9:
                    raise AssertionError(("Invalid hierarchy", n, case, size))
                if lower["lower_bound"] > exact + 1e-9:
                    raise AssertionError(("Invalid lower witness", n, case, size))
                previous = upper
                records.append({
                    "n": n, "case": case, "kind": kind, "block_size": size,
                    "exact_budget": exact, "separate_budget": sep,
                    "upper_bound": upper, "witness_lower_bound": lower["lower_bound"],
                    "full_block_error": abs(full["budget"] - exact),
                    "maximum_block_witness_error": max(
                        abs(x["budget"] - x["block_witness_demand"])
                        for x in bound["blocks"]
                    ),
                })
    save_csv("small_block_checks.csv", records)
    return {
        "instances": 4 * per_dimension,
        "hierarchy_records": len(records),
        "maximum_full_block_error": max(r["full_block_error"] for r in records),
        "maximum_block_witness_error": max(r["maximum_block_witness_error"] for r in records),
        "upper_bound_violations": sum(r["upper_bound"] < r["exact_budget"] - 1e-9 for r in records),
        "lower_bound_violations": sum(r["witness_lower_bound"] > r["exact_budget"] + 1e-9 for r in records),
    }


def sparse_contract(rng, n, ensemble):
    A = np.diag(rng.uniform(1.02, 1.12, n))
    if ensemble == "paired_sparse":
        for i in range(0, n, 2):
            strength = rng.uniform(.20, .35)
            A[i, i + 1] = strength
            A[i + 1, i] = -strength * rng.uniform(.8, 1.2)
        for i in range(n):
            excluded = {i, i ^ 1}
            choices = [j for j in range(n) if j not in excluded]
            for j in rng.choice(choices, size=2, replace=False):
                A[i, j] = rng.choice([-1, 1]) * rng.uniform(.02, .08)
    elif ensemble == "signed_sparse":
        for i in range(n):
            choices = [j for j in range(n) if j != i]
            for j in rng.choice(choices, size=4, replace=False):
                A[i, j] = rng.choice([-1, 1]) * rng.uniform(.05, .18)
    else:
        raise ValueError(ensemble)
    permutation = rng.permutation(n)
    A = A[np.ix_(permutation, permutation)]
    b, X = rng.uniform(.5, 1.5, n), np.ones(n)
    W, rho = rng.uniform(.001, .004, n), rng.uniform(.72, .88, n)
    rbar, gamma = rng.uniform(.03, .08, n), rng.uniform(.7, 1.3, n)
    eta = W + np.abs(A) @ rbar - rho * rbar + rng.uniform(.005, .015, n)
    if np.any(eta >= (1 - rho) * X):
        raise AssertionError("The benchmark failed its invariant-box condition")
    q = np.maximum(np.abs(A) @ X - rho * X + W - eta, 0) / b
    return Contract(A, b, X, W, rho, eta, rbar, gamma, 1.05 * q)


def sparse_parameters(c, ensemble, n, case):
    rows, columns = np.nonzero(c.A)
    result = {
        "ensemble": ensemble, "n": n, "case": case,
        "matrix_rows": rows, "matrix_columns": columns,
        "matrix_values": c.A[rows, columns],
    }
    for name in ("b", "X", "W", "rho", "eta", "rbar", "gamma", "U"):
        result[name] = getattr(c, name)
    return result


def scalability_benchmarks(seed, instances, repeats):
    rng = np.random.default_rng(seed)
    records, parameters, witnesses = [], [], []
    for ensemble in ("paired_sparse", "signed_sparse"):
        for n in (16, 32, 64):
            for case in range(instances):
                c = sparse_contract(rng, n, ensemble)
                parameters.append(sparse_parameters(c, ensemble, n, case))
                start = perf_counter()
                partitions = nested_graph_partitions(c.A, 8)
                partition_seconds = perf_counter() - start
                sep = float(c.gamma @ c.row_requirements)
                seeds, previous_upper, previous_lower = [], sep, -np.inf
                for size in (2, 4, 8):
                    bound, timing = timed_partition_budget(
                        c, partitions[size], repeats=repeats
                    )
                    upper = bound["upper_bound"]
                    seeds.extend(x["centre"] for x in bound["blocks"])
                    start = perf_counter()
                    lower = witness_lower_bound(
                        c, seeds, maximum_starts=4, maximum_sweeps=5
                    )
                    lower_seconds = perf_counter() - start
                    seeds.append(lower["centre"])
                    lower_value = lower["lower_bound"]
                    if upper > previous_upper + 1e-8:
                        raise AssertionError("Block merging increased the bound")
                    if lower_value < previous_lower - 1e-8 or lower_value > upper + 1e-8:
                        raise AssertionError("Witness bounds are inconsistent")
                    previous_upper, previous_lower = upper, lower_value
                    records.append({
                        "ensemble": ensemble, "n": n, "case": case,
                        "nonzero_entries": int(np.count_nonzero(c.A)),
                        "block_size": size, "number_of_blocks": len(partitions[size]),
                        "separate_budget": sep, "upper_bound": upper,
                        "witness_lower_bound": lower_value,
                        "reduction_percent": 100 * (1 - upper / sep),
                        "witness_gap_percent": 100 * (upper - lower_value) / upper,
                        "upper_median_ms": 1000 * timing["median_seconds"],
                        "upper_minimum_ms": 1000 * timing["minimum_seconds"],
                        "upper_maximum_ms": 1000 * timing["maximum_seconds"],
                        "partition_ms": 1000 * partition_seconds,
                        "lower_bound_ms": 1000 * lower_seconds,
                        "branches": bound["branches"],
                        "maximum_active_columns": max(
                            x["active_columns"] for x in bound["blocks"]
                        ),
                        "lower_bound_evaluations": lower["evaluations"],
                    })
                    witnesses.append({
                        "ensemble": ensemble, "n": n, "case": case, "block_size": size,
                        "partition": partitions[size],
                        "lower_centre": lower["centre"], "lower_radius": c.rbar,
                        "lower_value": lower_value, "upper_value": upper,
                        "block_maximisers": [
                            {"rows": x["rows"], "centre": x["centre"],
                             "value": x["budget"]}
                            for x in bound["blocks"]
                        ],
                    })
            print(f"Completed {ensemble}, n={n}, {instances} instances.", flush=True)
    save_csv("scalability_benchmarks.csv", records)
    save_json("scalability_parameters.json", parameters)
    save_json("scalability_witnesses.json", witnesses)
    summary = []
    for ensemble in ("paired_sparse", "signed_sparse"):
        for n in (16, 32, 64):
            for size in (2, 4, 8):
                selected = [r for r in records if r["ensemble"] == ensemble
                            and r["n"] == n and r["block_size"] == size]
                summary.append({
                    "ensemble": ensemble, "n": n, "block_size": size,
                    "instances": len(selected),
                    "median_reduction_percent": float(np.median([r["reduction_percent"] for r in selected])),
                    "minimum_reduction_percent": float(np.min([r["reduction_percent"] for r in selected])),
                    "maximum_reduction_percent": float(np.max([r["reduction_percent"] for r in selected])),
                    "median_witness_gap_percent": float(np.median([r["witness_gap_percent"] for r in selected])),
                    "median_upper_ms": float(np.median([r["upper_median_ms"] for r in selected])),
                    "maximum_upper_ms": float(np.max([r["upper_maximum_ms"] for r in selected])),
                    "median_partition_ms": float(np.median([r["partition_ms"] for r in selected])),
                    "median_lower_bound_ms": float(np.median([r["lower_bound_ms"] for r in selected])),
                })
    save_csv("scalability_summary.csv", summary)
    return summary


def geometric_examples():
    alpha, rho = .5, np.array([.8, .8])
    A = np.array([[0.0, -alpha], [alpha, 0.0]])
    result = general_vertex_budget(
        A, np.ones(2), np.ones(2), np.zeros(2), rho, np.zeros(2),
        np.zeros(2), np.ones(2)
    )
    x = np.array([1.0, 0.0])
    lo, hi = general_intervals(
        A, np.ones(2), np.zeros(2), rho, np.zeros(2), x, np.zeros(2)
    )
    kink_lo, kink_hi = general_intervals(
        [[0]], [1], [0], [.8], [0], [0], [.1]
    )
    output = {
        "rotation": {
            "A": A, "rho": rho, "eta": [0, 0],
            "zero_input_euclidean_contraction_factor": float(np.linalg.norm(A, 2)),
            "componentwise_uniform_budget": result["budget"],
            "point_state": x, "point_action_lower": lo, "point_action_upper": hi,
            "maximising_state": result["centre"],
        },
        "zero_kink": {
            "a": 0.0, "rho": .8, "information_interval": [-.1, .1],
            "eta": 0.0, "W": 0.0,
            "exact_action_interval": [float(kink_lo[0]), float(kink_hi[0])],
            "incorrect_endpoint_only_interval": [-.08, .08],
        },
    }
    save_json("geometric_examples.json", output)
    return output


def make_plots(summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    palette = {2: "#26719b", 4: "#d07824", 8: "#4b8c5a"}
    for metric, ylabel, name in (
        ("median_reduction_percent", "Reduction from separate budget (%)",
         "scalable_bound_reduction"),
        ("median_upper_ms", "Upper-bound calculation (ms)",
         "scalable_bound_runtime"),
    ):
        fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.8), constrained_layout=True)
        for axis, ensemble, title in zip(
                axes, ("paired_sparse", "signed_sparse"),
                ("Paired sparse coupling", "Unstructured sparse signs")):
            for size in (2, 4, 8):
                selected = [r for r in summary if r["ensemble"] == ensemble
                            and r["block_size"] == size]
                axis.plot([r["n"] for r in selected], [r[metric] for r in selected],
                          marker="o", label=f"Block size {size}", color=palette[size])
            axis.set_xticks([16, 32, 64])
            axis.set_xlabel("State dimension")
            axis.set_title(title, fontsize=10)
            axis.grid(alpha=.2)
            if metric == "median_upper_ms":
                axis.set_yscale("log")
        axes[0].set_ylabel(ylabel)
        axes[1].legend(frameon=False, fontsize=8)
        fig.savefig(OUTPUT / f"{name}.pdf")
        fig.savefig(OUTPUT / f"{name}.png", dpi=180)
        plt.close(fig)


def make_scalability_tables(summary):
    """Export the archived medians as the supplementary LaTeX tables."""
    labels = {
        "paired_sparse": "Paired sparse coupling",
        "signed_sparse": "Unstructured sparse signs",
    }
    lines = [
        r"\begin{table}[tbp]", r"\centering\small",
        r"\caption{Sparse-system results, reported as medians across five plants per ensemble and dimension. Reduction is $100(1-U_\Pi/P_{\mathrm{sep}})$ and witness gap is $100(U_\Pi-L)/U_\Pi$. The bound time is the median of three complete calculations per plant before aggregation.}",
        r"\label{tab:rev-sup-benchmarks}",
        r"\begin{tabular}{@{}rrrrr@{}}", r"\toprule",
        r"$n$ & $k$ & Reduction (\%) & Witness gap (\%) & Bound time (ms)\\",
        r"\midrule",
    ]
    for ensemble, label in labels.items():
        lines.append(r"\multicolumn{5}{@{}l}{" + label + r"}\\")
        for n in (16, 32, 64):
            for size in (2, 4, 8):
                row = next(r for r in summary if r["ensemble"] == ensemble
                           and r["n"] == n and r["block_size"] == size)
                dimension = str(n) if size == 2 else ""
                lines.append(
                    f"{dimension} & {size} & {row['median_reduction_percent']:.2f} & "
                    f"{row['median_witness_gap_percent']:.2f} & {row['median_upper_ms']:.2f}"
                    + r"\\"
                )
            lines.append(r"\addlinespace[2pt]")
        if ensemble == "paired_sparse":
            lines.append(r"\midrule")
    lines.extend((r"\bottomrule", r"\end{tabular}", r"\end{table}", ""))
    lines.extend((
        r"\begin{table}[tbp]", r"\centering\small",
        r"\caption{Separate computational overheads in milliseconds, each reported as the median across five plants. Partition construction produces the complete nested hierarchy once. Search times are subsequent full-system witness improvement for each block level.}",
        r"\label{tab:rev-sup-overheads}",
        r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
        r"Ensemble & $n$ & Partition & Search, $k=2$ & Search, $k=4$ & Search, $k=8$\\",
        r"\midrule",
    ))
    for ensemble in labels:
        for n in (16, 32, 64):
            selected = [next(r for r in summary if r["ensemble"] == ensemble
                             and r["n"] == n and r["block_size"] == size)
                        for size in (2, 4, 8)]
            label = ("Paired" if ensemble == "paired_sparse" else "Unstructured") if n == 16 else ""
            lines.append(
                f"{label} & {n} & {selected[0]['median_partition_ms']:.2f} & "
                + " & ".join(f"{r['median_lower_bound_ms']:.2f}" for r in selected)
                + r"\\"
            )
        if ensemble == "paired_sparse":
            lines.append(r"\midrule")
    lines.extend((r"\bottomrule", r"\end{tabular}", r"\end{table}", ""))
    (OUTPUT / "scalability_tables.tex").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=731942)
    parser.add_argument("--diagonal-cases", type=int, default=240)
    parser.add_argument("--instances", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    diagonal = arbitrary_diagonal_checks(args.seed, args.diagonal_cases)
    print("Arbitrary-diagonal LP checks complete.", flush=True)
    small = small_block_checks(args.seed + 1)
    print("Small-dimensional exact block checks complete.", flush=True)
    geometry = geometric_examples()
    general_input = general_input_checks(args.seed + 3)
    print("General-input vertex LP and interpolation checks complete.", flush=True)
    benchmarks = scalability_benchmarks(args.seed + 2, args.instances, args.repeats)
    make_plots(benchmarks)
    make_scalability_tables(benchmarks)
    output = {
        "seed": args.seed, "diagonal_checks": diagonal, "small_block_checks": small,
        "geometry": geometry, "general_input_checks": general_input,
        "scalability": benchmarks,
        "environment": {
            "python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
            "platform": platform.platform(),
            "timing_protocol": (
                "Median of repeated complete partition-budget calls; cached branch "
                "tables were populated by the small-dimensional checks. Sparse "
                "conversion and per-instance preparation are included. Greedy "
                "partition construction and lower-witness search are timed separately. "
                "Times are host observations, not worst-case execution guarantees."
            ),
        },
        "total_seconds": perf_counter() - start,
    }
    save_json("theory_revision_summary.json", output)
    print(json.dumps({
        "diagonal_checks": diagonal, "small_block_checks": small,
        "general_input_checks": general_input,
        "total_seconds": output["total_seconds"],
    }, indent=2))


if __name__ == "__main__":
    main()
