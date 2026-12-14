"""Common-action intervals and row-block resource bounds.

The general interval routines allow arbitrary diagonal entries of A.
The row-block formula retains the original assumption diag(A) >= rho.
All numerical calculations use ordinary floating-point arithmetic.
"""
from __future__ import annotations

from functools import lru_cache
from itertools import product
from time import perf_counter
from typing import Iterable, Sequence

import numpy as np
from scipy.sparse import csr_matrix
from scipy.optimize import linprog


def general_precision(A, W, rho, rbar):
    """Exact uniform precision requirement for arbitrary diagonal entries."""
    A = np.asarray(A, dtype=float)
    W, rho, rbar = (np.asarray(z, dtype=float) for z in (W, rho, rbar))
    diagonal = np.abs(np.diag(A))
    off = np.abs(A).copy()
    np.fill_diagonal(off, 0.0)
    return W + off @ rbar + np.maximum(diagonal - rho, 0.0) * rbar


def general_row_requirements(A, b, X, W, rho, eta):
    """Exact separate row maxima for arbitrary diagonal entries."""
    A = np.asarray(A, dtype=float)
    b, X, W, rho, eta = (
        np.asarray(z, dtype=float) for z in (b, X, W, rho, eta)
    )
    off = np.abs(A).copy()
    np.fill_diagonal(off, 0.0)
    own = np.maximum(np.abs(np.diag(A)) - rho, 0.0) * X
    return np.maximum(off @ X + own + W - eta, 0.0) / b


def general_intervals(A, b, W, rho, eta, m, r):
    """Exact common-action intervals, including a zero kink when present."""
    A = np.asarray(A, dtype=float)
    b, W, rho, eta, m, r = (
        np.asarray(z, dtype=float) for z in (b, W, rho, eta, m, r)
    )
    n = len(b)
    if A.shape != (n, n):
        raise ValueError("A has an incompatible shape")
    if any(z.shape != (n,) for z in (W, rho, eta, m, r)):
        raise ValueError("Vector shapes must agree")
    if np.any(b <= 0) or np.any(r < 0) or np.any(rho < 0):
        raise ValueError("Positive gains and nonnegative radii/rates are required")
    diagonal = np.diag(A)
    L, H = m - r, m + r
    own_plus = np.maximum(diagonal * L - rho * np.abs(L),
                          diagonal * H - rho * np.abs(H))
    own_minus = np.maximum(-diagonal * L - rho * np.abs(L),
                           -diagonal * H - rho * np.abs(H))
    crosses_zero = (L <= 0) & (H >= 0)
    own_plus = np.where(crosses_zero, np.maximum(own_plus, 0), own_plus)
    own_minus = np.where(crosses_zero, np.maximum(own_minus, 0), own_minus)
    off_centre = A @ m - diagonal * m
    off_radius = np.abs(A) @ r - np.abs(diagonal) * r
    nu = W + off_radius
    lo = (own_minus - off_centre - eta + nu) / b
    hi = (-own_plus - off_centre + eta - nu) / b
    return lo, hi


def general_magnitudes(A, b, W, rho, eta, m, r, tolerance=1e-10):
    lo, hi = general_intervals(A, b, W, rho, eta, m, r)
    if np.any(lo > hi + tolerance):
        raise ValueError("The information box has no common action")
    return np.maximum.reduce((np.zeros_like(lo), lo, -hi))


def centre_candidates(X, rbar):
    X, rbar = (np.asarray(z, dtype=float) for z in (X, rbar))
    M = X - rbar
    candidates = []
    for j in range(len(X)):
        values = [-M[j], M[j]]
        if rbar[j] <= M[j] + 1e-14:
            values.extend(np.clip([-rbar[j], rbar[j]], -M[j], M[j]))
        candidates.append(sorted(set(float(v) for v in values)))
    return candidates


def general_vertex_budget(A, b, X, W, rho, eta, rbar, gamma):
    """Exact small-dimensional vertex audit for arbitrary diagonals."""
    gamma = np.asarray(gamma, dtype=float)
    required = general_precision(A, W, rho, rbar)
    if np.any(np.asarray(eta) < required - 1e-12):
        raise ValueError("Uniform precision requirement fails")
    best = -np.inf
    centre = None
    evaluations = 0
    for candidate in product(*centre_candidates(X, rbar)):
        candidate = np.asarray(candidate, dtype=float)
        p = general_magnitudes(A, b, W, rho, eta, candidate, rbar)
        value = float(gamma @ p)
        evaluations += 1
        if value > best:
            best, centre = value, candidate.copy()
    return {"budget": best, "centre": centre, "vertices": evaluations}


def general_input_minimum(A, B, W, rho, eta, gamma, m, r, caps=None):
    """Minimum weighted L1 input for one box and an arbitrary input matrix.

    The returned infinite value records infeasibility.  Bounds are formed
    from the exact row supports, without assuming independent actuators.
    """
    A, B = (np.asarray(z, dtype=float) for z in (A, B))
    gamma = np.asarray(gamma, dtype=float)
    n, inputs = B.shape
    if A.shape != (n, n) or gamma.shape != (inputs,) or np.any(gamma <= 0):
        raise ValueError("Incompatible plant, input, or weight dimensions")
    lo, hi = general_intervals(A, np.ones(n), W, rho, eta, m, r)
    zeros = np.zeros_like(B)
    identity = np.eye(inputs)
    inequalities = np.vstack((
        np.hstack((B, zeros)), np.hstack((-B, zeros)),
        np.hstack((identity, -identity)),
        np.hstack((-identity, -identity)),
    ))
    right = np.concatenate((hi, -lo, np.zeros(2 * inputs)))
    if caps is None:
        input_bounds = [(None, None)] * inputs
    else:
        caps = np.asarray(caps, dtype=float)
        if caps.shape != (inputs,) or np.any(caps < 0):
            raise ValueError("Nonnegative caps must match the input dimension")
        input_bounds = [(-float(cap), float(cap)) for cap in caps]
    solution = linprog(
        np.concatenate((np.zeros(inputs), gamma)),
        A_ub=inequalities, b_ub=right,
        bounds=input_bounds + [(0, None)] * inputs, method="highs",
    )
    if solution.status == 2:
        return {"budget": np.inf, "input": None, "status": solution.status}
    if not solution.success:
        raise RuntimeError(f"Input LP failed: {solution.message}")
    return {"budget": float(solution.fun), "input": solution.x[:inputs],
            "status": solution.status}


def general_input_vertex_budget(A, B, X, W, rho, eta, rbar, gamma, caps=None):
    """Exact small-dimensional uniform budget for a general input matrix.

    The grid has at most 4**n centres.  Vertex solutions are retained so
    that their convex interpolation can be independently checked.
    """
    calculations = []
    for candidate in product(*centre_candidates(X, rbar)):
        centre = np.asarray(candidate, dtype=float)
        result = general_input_minimum(
            A, B, W, rho, eta, gamma, centre, rbar, caps=caps
        )
        calculations.append({"centre": centre, **result})
    return {
        "budget": float(max(x["budget"] for x in calculations)),
        "vertices": len(calculations), "solutions": calculations,
        "infeasible_vertices": sum(x["status"] == 2 for x in calculations),
    }


@lru_cache(maxsize=12)
def _branches(k):
    result = np.asarray(list(product((-1.0, 0.0, 1.0), repeat=k)))
    result.setflags(write=False)
    return result


def _check_original_regime(c):
    if np.any(np.diag(c.A) < c.rho):
        raise ValueError("The row-block formula requires diag(A) >= rho")
    if not c.valid_precision():
        raise ValueError("Uniform common-action feasibility fails")
    if c.U is not None and np.any(c.row_requirements > c.U + 1e-12):
        raise ValueError("An individual actuator cap is insufficient")


def _prepare(c):
    _check_original_regime(c)
    matrix = csr_matrix(c.A)
    return {
        "matrix": matrix,
        "D": np.asarray(abs(matrix) @ c.rbar) + c.W - c.eta,
        "M": c.X - c.rbar,
        "kappa": c.gamma / c.b,
    }


def exact_block_budget(c, rows: Iterable[int], *, _prepared=None):
    """Exact maximum weighted demand of selected rows over all state centres.

    Branches are restricted to the selected rows. Every centre coordinate
    influencing those rows remains in the maximisation.
    """
    prepared = _prepare(c) if _prepared is None else _prepared
    rows = np.asarray(sorted(set(int(i) for i in rows)), dtype=int)
    if not len(rows) or np.any(rows < 0) or np.any(rows >= c.n):
        raise ValueError("rows must be a nonempty subset of the row indices")
    matrix = prepared["matrix"]
    row_matrix = matrix[rows]
    columns = np.unique(np.concatenate((rows, row_matrix.indices)))
    local_matrix = row_matrix[:, columns]
    sigma = _branches(len(rows))
    kappa = prepared["kappa"]
    active = np.abs(sigma)
    D, M = prepared["D"], prepared["M"]
    coefficients = np.asarray(
        local_matrix.T @ (sigma * kappa[rows]).T
    ).T
    full_sigma = np.zeros((len(sigma), len(columns)))
    locations = np.searchsorted(columns, rows)
    full_sigma[:, locations] = sigma
    penalty = np.abs(full_sigma) * (kappa * c.rho)[columns]
    shifted_kink = full_sigma * c.rbar[columns]
    kink = -shifted_kink
    local_M = M[columns]
    left = -coefficients * local_M - penalty * np.abs(-local_M + shifted_kink)
    right = coefficients * local_M - penalty * np.abs(local_M + shifted_kink)
    middle = np.where(
        np.abs(kink) <= local_M,
        coefficients * kink,
        -np.inf,
    )
    values = np.stack((left, right, middle), axis=2)
    chosen = np.argmax(values, axis=2)
    scores = (active * kappa[rows]) @ D[rows] + np.max(values, axis=2).sum(axis=1)
    winner = int(np.argmax(scores))
    # Uninvolved coordinates are free. Choosing their upper endpoints gives
    # a deterministic complete information box for lower-bound evaluation.
    centre = M.copy()
    centre[columns] = np.where(
        chosen[winner] == 0,
        -local_M,
        np.where(chosen[winner] == 1, local_M, kink[winner]),
    )
    am = np.asarray(matrix @ centre)
    magnitudes = np.maximum.reduce((
        np.zeros(c.n),
        am + D - c.rho * np.abs(centre + c.rbar),
        -am + D - c.rho * np.abs(centre - c.rbar),
    )) / c.b
    block_demand = float(c.gamma[rows] @ magnitudes[rows])
    return {
        "budget": float(scores[winner]),
        "rows": rows,
        "centre": centre,
        "radius": c.rbar.copy(),
        "magnitudes": magnitudes,
        "block_witness_demand": block_demand,
        "full_witness_demand": float(c.gamma @ magnitudes),
        "branches": len(sigma),
        "active_columns": len(columns),
    }


def _validate_partition(n, partition):
    blocks = [tuple(sorted(int(i) for i in block)) for block in partition]
    flattened = [i for block in blocks for i in block]
    if any(not block for block in blocks) or sorted(flattened) != list(range(n)):
        raise ValueError("The blocks must form a partition of all row indices")
    return blocks


def partition_budget(c, partition: Sequence[Sequence[int]]):
    """Certified upper bound from exact row-block maxima."""
    prepared = _prepare(c)
    blocks = _validate_partition(c.n, partition)
    calculations = [exact_block_budget(c, rows, _prepared=prepared) for rows in blocks]
    return {
        "upper_bound": float(sum(x["budget"] for x in calculations)),
        "witness_lower_bound": float(max(x["full_witness_demand"] for x in calculations)),
        "blocks": calculations,
        "partition": blocks,
        "branches": sum(x["branches"] for x in calculations),
    }


def nested_graph_partitions(A, maximum_size=8):
    """Nested greedy partitions based on reciprocal coupling magnitudes."""
    A = np.asarray(A, dtype=float)
    n = len(A)
    if maximum_size < 1:
        raise ValueError("maximum_size must be positive")
    affinity = np.abs(A) + np.abs(A.T)
    np.fill_diagonal(affinity, 0.0)
    current = [tuple([i]) for i in range(n)]
    levels = {1: current}
    size = 1
    while size < maximum_size:
        size = min(2 * size, maximum_size)
        available = list(current)
        merged = []
        while available:
            best = None
            best_score = -np.inf
            for i in range(len(available)):
                for j in range(i + 1, len(available)):
                    if len(available[i]) + len(available[j]) > size:
                        continue
                    score = float(affinity[np.ix_(available[i], available[j])].sum())
                    if score > best_score:
                        best_score, best = score, (i, j)
            if best is None:
                merged.extend(available)
                break
            i, j = best
            merged.append(tuple(sorted(available[i] + available[j])))
            available.pop(j)
            available.pop(i)
        current = sorted(merged, key=lambda x: x[0])
        levels[size] = current
    return levels


def witness_lower_bound(c, seeds=(), maximum_starts=4, maximum_sweeps=5):
    """Lower bound from valid centres and finite coordinate improvement.

    The value of every returned witness is valid independently of whether
    the coordinate search reaches a global maximiser.
    """
    _check_original_regime(c)
    M = c.X - c.rbar
    D = np.abs(c.A) @ c.rbar + c.W - c.eta
    weight = c.gamma / c.b
    candidates = centre_candidates(c.X, c.rbar)
    evaluations = 0

    def score(m, am=None):
        nonlocal evaluations
        evaluations += 1
        am = c.A @ m if am is None else am
        demand = np.maximum.reduce((
            np.zeros(c.n),
            am + D - c.rho * np.abs(m + c.rbar),
            -am + D - c.rho * np.abs(m - c.rbar),
        ))
        return float(weight @ demand)

    pool = [np.zeros(c.n), M.copy(), -M.copy()]
    pool.extend(np.clip(np.asarray(z, dtype=float), -M, M) for z in seeds)
    ranked = sorted(((score(z), z.copy()) for z in pool),
                    key=lambda item: item[0], reverse=True)
    starts = []
    for value, point in ranked:
        if not any(np.array_equal(point, prior[1]) for prior in starts):
            starts.append((value, point))
        if len(starts) >= maximum_starts:
            break
    best_value, best_centre = starts[0][0], starts[0][1].copy()
    for value, point in starts:
        point = point.copy()
        am = c.A @ point
        for _ in range(maximum_sweeps):
            improved = False
            for j in range(c.n):
                current = point[j]
                local_best = value
                chosen = current
                for z in candidates[j]:
                    if z == current:
                        continue
                    proposal = point.copy()
                    proposal[j] = z
                    candidate_value = score(proposal, am + c.A[:, j] * (z - current))
                    if candidate_value > local_best + 1e-12:
                        local_best, chosen = candidate_value, z
                if chosen != current:
                    am += c.A[:, j] * (chosen - current)
                    point[j] = chosen
                    value = local_best
                    improved = True
            if not improved:
                break
        if value > best_value:
            best_value, best_centre = value, point.copy()
    return {
        "lower_bound": float(best_value),
        "centre": best_centre,
        "radius": c.rbar.copy(),
        "evaluations": evaluations,
    }


def timed_partition_budget(c, partition, repeats=3):
    times = []
    result = None
    for _ in range(repeats):
        start = perf_counter()
        result = partition_budget(c, partition)
        times.append(perf_counter() - start)
    return result, {
        "median_seconds": float(np.median(times)),
        "minimum_seconds": float(np.min(times)),
        "maximum_seconds": float(np.max(times)),
        "repeats": repeats,
    }
