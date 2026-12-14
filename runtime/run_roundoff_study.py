#!/usr/bin/env python3
"""Reproduce the separate exact-rational/binary32 numerical-soundness study.

No timing benchmark is performed and no original C source or result is changed.
Run from the package root: python runtime/run_roundoff_study.py
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from fractions import Fraction as Q
import hashlib
import json
from pathlib import Path
import platform
import random
import sys

from verified_guard import (
    VERSION, Contract, Interval, EPS32, MAX_FINITE, MIN_NORMAL, MIN_SUBNORMAL,
    Rejected, arithmetic_endpoint_error, audit_action, decode32, encoded32,
    gamma_bound, json_ready, minimum_action, nominal_quantisation_contract, normalise_box,
    prepare, robust_row_bounds, round32, scalar,
    select_action, verify_action,
)


def write_json(path: Path, data) -> None:
    path.write_text(json.dumps(json_ready(data), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def base_scalar(**replace):
    result = dict(A=[[1]], b=[1], W=[0], X=[1], rbar=["1/4"],
                  rho=["1/2"], eta=["1/8"], U=[2], gamma=[1], P=2)
    result.update(replace)
    return result


def central():
    return dict(A=[[1, 1], [-1, 1]], b=[1, 1], W=[0, 0], X=[1, 1],
                rbar=["1/10", "1/20"], rho=["4/5", "4/5"],
                eta=["7/100", "11/100"], U=["6/5", "6/5"], gamma=[1, 1], P="123/100")


def to_stored32(manifest):
    result = {}
    for key, values in manifest.items():
        if key == "A":
            result[key] = [[encoded32(x) for x in row] for row in values]
        elif isinstance(values, list):
            result[key] = [encoded32(x) for x in values]
        else:
            result[key] = encoded32(values)
    return result


def accepted_record(name, manifest, lo, hi, proposal=None, **premises):
    decision = select_action(manifest, lo, hi, proposal, domain_known=premises.get("domain_known", True),
                             valid_at_commit=premises.get("valid_at_commit", True))
    record = dict(name=name, manifest=manifest, raw_lower=lo, raw_upper=hi,
                  proposal_bits=proposal, premises=premises, decision=json_ready(decision))
    if decision["accepted"]:
        audit = audit_action(decision["prepared"], decision["action_bits"])
        assert audit["safe"], (name, audit)
        record["audit"] = audit
        record["normalised_lower"] = decision["prepared"].L
        record["normalised_upper"] = decision["prepared"].H
        record["ell_upper"] = decision["prepared"].ell_upper
        record["h_lower"] = decision["prepared"].h_lower
    else:
        try:
            contract = Contract.read(manifest)
            L, H = normalise_box(contract, lo, hi,
                domain_known=premises.get("domain_known", True),
                valid_at_commit=premises.get("valid_at_commit", True))
            record["normalised_lower"], record["normalised_upper"] = L, H
            record["ell_upper"], record["h_lower"] = robust_row_bounds(contract, L, H)
        except Rejected:
            pass
    return record


def stress_study():
    records = []
    c = central()
    records.append(accepted_record("rational_central_singleton", c, ["-1/10", "-1/20"], ["1/10", "1/20"], [0, 0]))
    exact = prepare(c, ["-1/10", "-1/20"], ["1/10", "1/20"], domain_known=True, valid_at_commit=True)
    assert exact.ell_upper == exact.h_lower == (Q(0), Q(0))
    records[-1]["arbitrary_positive_tightening"] = {
        "epsilon": "1/1000000000000", "lower_after": ["1/1000000000000"] * 2,
        "upper_after": ["-1/1000000000000"] * 2, "empty": True}
    c32 = to_stored32(c)
    radius = [scalar(x) for x in c32["rbar"]]
    records.append(accepted_record("independently_stored_binary32_central", c32,
                                   [str(-x) for x in radius], [str(x) for x in radius], [0, 0]))
    dyadic = dict(A=[[1, "1/2"], ["-1/2", 1]], b=[1, 1], W=[0, 0], X=[1, 1],
                  rbar=["1/8", "1/16"], rho=["1/2", "1/2"], eta=["3/32", "3/32"],
                  U=[2, 2], gamma=[1, 1], P=3)
    records.append(accepted_record("dyadic_central_equality", to_stored32(dyadic), ["-1/8", "-1/16"], ["1/8", "1/16"], [0, 0]))
    records.append(accepted_record("nonrepresentable_singleton", base_scalar(rbar=[0], rho=[0], eta=[0]), ["1/3"], ["1/3"]))
    records.append(accepted_record("boundary_intersection", base_scalar(), ["-9/8"], ["-7/8"]))
    records.append(accepted_record("outward_raw_endpoint_enclosure", base_scalar(), [{"lo": "-9/8", "hi": "-1"}], [{"lo": "-7/8", "hi": "-3/4"}]))
    records.append(accepted_record("width_assumption_lost", base_scalar(), ["-1/2"], ["1/2"]))
    records.append(accepted_record("empty_intersection", base_scalar(), ["9/8"], ["5/4"]))
    records.append(accepted_record("missing_initial_domain_premise", base_scalar(), [0], [0], domain_known=False))
    records.append(accepted_record("expired_commit_information", base_scalar(), [0], [0], valid_at_commit=False))
    records.append(accepted_record("nan_proposal_checked_fallback", base_scalar(), [0], [0], [0x7FC00001]))
    records.append(accepted_record("infinite_proposal_checked_fallback", base_scalar(), [0], [0], [0x7F800000]))
    records.append(accepted_record("nonfinite_parameter_rejected", base_scalar(b=[{"binary32": "0x7fc00000"}]), [0], [0]))
    records.append(accepted_record("smallest_subnormal_action", base_scalar(rbar=[0], rho=[0], eta=[0], U=[str(2 * MIN_SUBNORMAL)], P=str(2 * MIN_SUBNORMAL)), [str(MIN_SUBNORMAL)], [str(MIN_SUBNORMAL)]))
    records.append(accepted_record("smallest_normal_action", base_scalar(rbar=[0], rho=[0], eta=[0]), [str(MIN_NORMAL)], [str(MIN_NORMAL)]))
    records.append(accepted_record("division_beyond_output_range", base_scalar(A=[[str(MAX_FINITE)]], b=[str(MIN_SUBNORMAL)], rbar=[0], rho=[0], eta=[0]), [1], [1]))
    c_exact_budget = central()
    c_exact_budget["P"] = "61/50"
    records.append(accepted_record("rational_worst_box_budget_equality", c_exact_budget, ["-1/5", "9/10"], [0, 1]))
    c_margin = central()
    c_margin["P"] = "12200001/10000000"
    records.append(accepted_record("rational_worst_box_budget_margin", c_margin, ["-1/5", "9/10"], [0, 1]))
    c_row_margin = dict(c_margin)
    c_row_margin["eta"] = ["70001/1000000", "110001/1000000"]
    records.append(accepted_record("rational_worst_box_row_and_budget_margin", c_row_margin, ["-1/5", "9/10"], [0, 1]))
    records.append(accepted_record("budget_encoding_loss", base_scalar(rbar=[0], rho=[0], eta=[0], gamma=["1/10"], P="1/10"), [1], [1]))
    records.append(accepted_record("parameter_enclosure_checked", base_scalar(A=[[{"lo": "999/1000", "hi": "1001/1000"}]], b=[{"lo": "999/1000", "hi": "1001/1000"}]), ["3/4"], ["7/8"]))
    expected = [True, False, True, False, True, True, False, False, False, False,
                True, True, False, True, True, False, False, False, True, False, True]
    assert [r["decision"]["accepted"] for r in records] == expected, [
        (r["name"], r["decision"]) for r, e in zip(records, expected) if r["decision"]["accepted"] != e]
    return records


def rounding_study(rng, count=10000):
    roundtrips = 0
    while roundtrips < count:
        bits = rng.getrandbits(32)
        if (bits >> 23) & 255 == 255:
            continue
        q = decode32(bits)
        assert decode32(round32(q)) == q
        roundtrips += 1
    rational_checks = 0
    for _ in range(count):
        q = Q(rng.randint(-(1 << 30), 1 << 30), rng.randint(1, 1 << 25))
        down, up, nearest = (round32(q, mode) for mode in ("down", "up", "nearest"))
        l, h, z = decode32(down), decode32(up), decode32(nearest)
        assert l <= q <= h
        assert abs(z - q) == min(abs(l - q), abs(h - q))
        assert z in (l, h)
        rational_checks += 1
    ties = [MIN_SUBNORMAL / 2, 3 * MIN_SUBNORMAL / 2,
            MIN_NORMAL - MIN_SUBNORMAL / 2, Q(1) + Q(1, 1 << 24),
            Q(1) + Q(3, 1 << 24)]
    for q in ties + [-q for q in ties]:
        bits = round32(q)
        assert bits & 1 == 0
    return dict(finite_pattern_roundtrips=roundtrips, rational_direction_checks=rational_checks,
                exact_midpoint_ties_checked=2 * len(ties), failures=0,
                subnormal_support="integer exponent/significand rounding; target must preserve returned bits")


def construction_regressions():
    records = []
    valid = Contract.read(base_scalar(rbar=[1], eta=[0], U=[1], P=1))
    malformed = [
        ("constructed_diagonal_below_decay", replace(valid, A=((Interval(Q(0), Q(0)),),))),
        ("constructed_reversed_coefficient_interval", replace(valid, A=((Interval(Q(2), Q(1)),),))),
        ("constructed_reversed_cap_interval", replace(valid, U=(Interval(Q(2), Q(1)),))),
        ("constructed_negative_cap", replace(valid, U=(Interval(Q(-1), Q(-1)),))),
        ("constructed_radius_exceeds_domain", replace(valid, rbar=(Interval(Q(2), Q(2)),))),
        ("constructed_negative_radius", replace(valid, rbar=(Interval(Q(-1), Q(-1)),))),
        ("constructed_zero_input_gain", replace(valid, b=(Interval(Q(0), Q(0)),))),
        ("constructed_implicit_float_interval", replace(valid, A=((Interval(1.0, 1.0),),))),
    ]
    for name, contract in malformed:
        decision = select_action(contract, [-1], [1], [round32(Q(1, 2))],
                                 domain_known=True, valid_at_commit=True)
        assert not decision["accepted"], (name, decision)
        records.append(dict(name=name, decision=decision, expected="reject"))
    prepared = prepare(base_scalar(rbar=[0], rho=[0], eta=[0]), [0], [0],
                       domain_known=True, valid_at_commit=True)
    forged = replace(prepared, lower_bits=(round32(Q(-1)),), upper_bits=(round32(Q(1)),))
    decision = verify_action(forged, [round32(Q(1, 2))])
    assert not decision["accepted"]
    records.append(dict(name="constructed_prepared_bounds_not_authoritative", decision=decision, expected="reject"))
    return records


def _iv(q, delta):
    return {"lo": str(q - delta), "hi": str(q + delta)}


def random_study(rng, out, per_dimension_mode=160):
    rows = []
    with (out / "random_cases.jsonl").open("w", encoding="utf-8") as stream:
        for n in (1, 2, 4, 8):
            for mode in ("stored_binary32", "parameter_enclosure"):
                for trial in range(per_dimension_mode):
                    A = [[Q(1) if i == j else Q(rng.randint(-4, 4), 32 * n) for j in range(n)] for i in range(n)]
                    b = [Q(rng.choice((1, 2, 4)), 2) for _ in range(n)]
                    rho, rbar, W = [Q(1, 2)] * n, [Q(1, 8)] * n, [Q(1, 1024)] * n
                    eta = [W[i] + Q(1, 2) * rbar[i] + sum(abs(A[i][j]) * rbar[j] for j in range(n) if i != j) + Q(1, 64) for i in range(n)]
                    separate = [((A[i][i] - rho[i]) + sum(abs(A[i][j]) for j in range(n) if i != j) + W[i] - eta[i]) / b[i] for i in range(n)]
                    manifest = dict(A=A, b=b, W=W, X=[1] * n, rbar=rbar, rho=rho, eta=eta,
                                    U=[2] * n, gamma=[1] * n, P=sum(separate) + Q(1, 32))
                    manifest = to_stored32(manifest)
                    if mode == "parameter_enclosure":
                        delta = Q(1, 1 << 20)
                        manifest["A"] = [[_iv(q, delta) for q in row] for row in A]
                        manifest["b"] = [_iv(q, delta) for q in b]
                        manifest["gamma"] = [_iv(Q(1), delta) for _ in range(n)]
                        manifest["W"] = [{"lo": str(q), "hi": str(q + delta)} for q in W]
                    raw_l, raw_h = [], []
                    for j in range(n):
                        centre = Q(rng.randint(-256, 256), 256)
                        if trial % 5 == 0:
                            centre = Q(rng.choice((-1, 1)))
                        eps = Q(1, 1 << 30) if trial % 4 == 0 else Q(0)
                        radius = Q(1, 8) - 2 * eps if trial % 3 == 0 else Q(1, 32)
                        l, h = centre - radius, centre + radius
                        raw_l.append(_iv(l, eps) if eps else str(l))
                        raw_h.append(_iv(h, eps) if eps else str(h))
                    prepared = prepare(manifest, raw_l, raw_h, domain_known=True, valid_at_commit=True)
                    proposal = []
                    for a_bits, d_bits in zip(prepared.lower_bits, prepared.upper_bits):
                        a, d = decode32(a_bits), decode32(d_bits)
                        candidate = a + Q(rng.randint(0, 256), 256) * (d - a)
                        bits = round32(candidate)
                        proposal.append(bits)
                    if trial % 3 == 0:
                        proposal = minimum_action(prepared)
                    if trial % 41 == 0:
                        proposal = [0x7FC00001] * n
                    decision = select_action(manifest, raw_l, raw_h, proposal, domain_known=True, valid_at_commit=True)
                    assert decision["accepted"], (n, mode, trial, decision)
                    audit = audit_action(decision["prepared"], decision["action_bits"])
                    assert audit["safe"], (n, mode, trial, audit)
                    nominal, chi = nominal_quantisation_contract(prepared.contract)
                    nom_l, nom_h = robust_row_bounds(nominal, prepared.L, prepared.H)
                    nom_a = [max(nom_l[i], -nominal.U[i].lo) for i in range(n)]
                    nom_d = [min(nom_h[i], nominal.U[i].lo) for i in range(n)]
                    assert all(a <= d for a, d in zip(nom_a, nom_d))
                    nominal_u = [max(a, min(Q(0), d)) for a, d in zip(nom_a, nom_d)]
                    nominal_cost = sum(nominal.gamma[i].hi * abs(nominal_u[i]) for i in range(n))
                    assert nominal_cost <= nominal.P.lo
                    quantised = [round32(q) for q in nominal_u]
                    errors = [abs(decode32(quantised[i]) - nominal_u[i]) for i in range(n)]
                    assert all(error <= bound for error, bound in zip(errors, chi))
                    assert verify_action(prepared, quantised)["accepted"]
                    assert audit_action(prepared, quantised)["safe"]
                    record = dict(n=n, mode=mode, trial=trial, manifest=manifest,
                                  raw_lower=raw_l, raw_upper=raw_h, proposal_bits=proposal,
                                  decision=json_ready(decision), audit=audit,
                                  nominal_quantisation_audit=dict(chi=chi, nominal_action=nominal_u,
                                      nominal_cost=nominal_cost, nominal_budget=nominal.P.lo,
                                      quantised_bits=quantised, absolute_error=errors,
                                      physical_predicate_verified=True))
                    stream.write(json.dumps(json_ready(record), separators=(",", ":")) + "\n")
                    rows.append(dict(n=n, mode=mode, trial=trial, accepted=1, source=decision["source"],
                                     max_decay_residual=float(audit["max_decay_residual"]),
                                     physical_budget_residual=float(audit["physical_budget_residual"]),
                                     cap_residual=float(audit["cap_residual"])))
    with (out / "random_cases.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    groups = []
    for n in (1, 2, 4, 8):
        for mode in ("stored_binary32", "parameter_enclosure"):
            subset = [r for r in rows if r["n"] == n and r["mode"] == mode]
            groups.append(dict(n=n, mode=mode, cases=len(subset), accepted=len(subset),
                               proposal_accepted=sum(r["source"] == "proposal" for r in subset),
                               full_predicate_fallbacks=sum(r["source"] == "minimum_action" for r in subset),
                               max_decay_residual=max(r["max_decay_residual"] for r in subset),
                               max_physical_budget_residual=max(r["physical_budget_residual"] for r in subset)))
    return dict(cases=len(rows), exact_audit_failures=0,
                constructive_quantisation_checks=len(rows), constructive_quantisation_failures=0,
                groups=groups)


def fl32(q):
    return decode32(round32(q))


def near_boundary_study(rng, out, per_dimension=128):
    groups = []
    with (out / "near_boundary_cases.jsonl").open("w", encoding="utf-8") as stream:
        for n in (1, 2, 4, 8):
            false_accepts = exact_infeasible = guard_rejects = error_failures = 0
            worst_false_residual = Q(0)
            for trial in range(per_dimension):
                A = [[fl32(Q(1) + Q(rng.randint(0, 1000), 10000)) if i == j
                      else fl32(Q(rng.randint(-1000, 1000), 10000 * n)) for j in range(n)] for i in range(n)]
                rho = [fl32(Q(rng.randint(700000, 850000), 1000000)) for _ in range(n)]
                radii = [fl32(Q(rng.randint(50000, 150000), 1000000)) for _ in range(n)]
                threshold = [(A[i][i] - rho[i]) * radii[i] + sum(abs(A[i][j]) * radii[j] for j in range(n) if j != i) for i in range(n)]
                eta = [decode32(round32(q, "down")) for q in threshold]
                b = [fl32(Q(750000 + (trial * 131 + i * 113) % 900000, 1000000)) for i in range(n)]
                manifest = to_stored32(dict(A=A, b=b, W=[0] * n, X=[1] * n,
                                             rbar=radii, rho=rho, eta=eta, U=[2] * n,
                                             gamma=[1] * n, P=2 * n))
                numerators, quotients, bounds = [], [], []
                for i in range(n):
                    s = Q(0)
                    for j in range(n):
                        s = fl32(s + fl32(abs(A[i][j]) * radii[j]))
                    numerator = fl32(fl32(s - fl32(rho[i] * radii[i])) - eta[i])
                    exact_numerator = threshold[i] - eta[i]
                    magnitudes = [abs(A[i][j]) * radii[j] for j in range(n)] + [rho[i] * radii[i], eta[i], Q(0)]
                    bound = arithmetic_endpoint_error(magnitudes, b[i])
                    quotient = fl32(numerator / b[i])
                    error_failures += abs(quotient - exact_numerator / b[i]) > bound
                    numerators.append(numerator)
                    quotients.append(quotient)
                    bounds.append(bound)
                infeasible = any(threshold[i] > eta[i] for i in range(n))
                naive_accepts_zero = all(q <= 0 for q in numerators)
                decision = select_action(manifest, [str(-q) for q in radii], [str(q) for q in radii], [0] * n,
                                         domain_known=True, valid_at_commit=True)
                exact_infeasible += infeasible
                guard_rejects += not decision["accepted"]
                false = naive_accepts_zero and infeasible
                false_accepts += false
                if false:
                    worst_false_residual = max(worst_false_residual, max(threshold[i] - eta[i] for i in range(n)))
                assert infeasible and not decision["accepted"]
                stream.write(json.dumps(json_ready(dict(n=n, trial=trial, manifest=manifest,
                    raw_lower=[-q for q in radii], raw_upper=radii, exact_threshold=threshold,
                    naive_binary32_numerator=numerators, naive_binary32_quotient=quotients,
                    deterministic_error_bound=bounds,
                    naive_false_acceptance=false, exact_guard_decision=decision)), separators=(",", ":")) + "\n")
            assert error_failures == 0
            groups.append(dict(n=n, cases=per_dimension, exactly_infeasible=exact_infeasible,
                               verified_rejections=guard_rejects, naive_false_acceptances=false_accepts,
                               maximum_false_acceptance_decay_residual=str(worst_false_residual),
                               gamma_bound_failures=error_failures))
    return dict(cases=per_dimension * 4, groups=groups,
                naive_false_acceptances=sum(g["naive_false_acceptances"] for g in groups),
                verified_rejections=sum(g["verified_rejections"] for g in groups),
                gamma_bound_failures=0,
                arithmetic="operation-by-operation integer emulation of binary32 round-to-nearest-even")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results" / "roundoff_revision")
    parser.add_argument("--seed", type=int, default=20261211)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    runtime = Path(__file__).resolve().parent
    protected = [runtime / "weighted_projection.c", runtime / "weighted_projection.h", runtime / "benchmark_projection.c"]
    before = {p.name: digest(p) for p in protected}
    rng = random.Random(args.seed)
    rounding = rounding_study(rng)
    construction = construction_regressions()
    stress = stress_study()
    random_result = random_study(rng, args.out)
    near_boundary = near_boundary_study(rng, args.out)
    after = {p.name: digest(p) for p in protected}
    assert before == after
    write_json(args.out / "rounding_checks.json", rounding)
    write_json(args.out / "constructed_object_regressions.json", construction)
    write_json(args.out / "stress_cases.json", stress)
    write_json(args.out / "environment.json", dict(python=sys.version, executable=sys.executable,
               platform=platform.platform(), implementation=platform.python_implementation(),
               reference_version=VERSION, seed=args.seed,
               acceptance_arithmetic="Python integer/Fraction, exact binary32 encode/decode",
               timing_measured=False, target_plc_tested=False))
    write_json(args.out / "source_hashes.json", dict(original_C_before=before, original_C_after=after,
               verified_guard=digest(runtime / "verified_guard.py"), study_driver=digest(Path(__file__))))
    summary = dict(seed=args.seed, reference_version=VERSION, rounding=rounding,
                   constructed_object_regressions=dict(cases=len(construction), rejected=len(construction), failures=0),
                   stress=dict(cases=len(stress), accepted=sum(r["decision"]["accepted"] for r in stress),
                               rejected=sum(not r["decision"]["accepted"] for r in stress),
                               exact_audit_failures=0),
                   random=random_result, near_boundary=near_boundary,
                   original_C_sources_unchanged=before == after,
                   scope="software arithmetic reference and deterministic test cases; no PLC or timing study")
    write_json(args.out / "summary.json", summary)
    print(json.dumps({"out": str(args.out), "random_cases": random_result["cases"],
                      "near_boundary_cases": near_boundary["cases"],
                      "naive_false_acceptances": near_boundary["naive_false_acceptances"],
                      "verified_false_acceptances": 0, "stress_cases": len(stress)}, indent=2))


if __name__ == "__main__":
    main()
