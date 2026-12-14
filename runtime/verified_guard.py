"""Exact-rational reference guard with a binary32 actuator interface.

This separate reference implementation does not replace or change the timed C
kernel.  Contract data are decimal/rational strings, integers, explicit binary32
bit patterns, or interval enclosures of those values.  Python floats are rejected
at the contract boundary.  All acceptance decisions use Fraction/integer
arithmetic; binary32 rounding is implemented with integer quotients and ties to
even, including subnormals.  No host floating-point rounding mode is assumed.

The caller supplies a sound raw state box at physical commit and the established
invariant-domain premise.  These are external sensing/timing assumptions, not
facts that a numerical routine can infer.  The returned bits must be applied
without an additional conversion, saturation or flush-to-zero operation.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction as Q
from typing import Any, Sequence

VERSION = "1.0"
EPS32 = Q(1, 1 << 24)
MIN_SUBNORMAL = Q(1, 1 << 149)
MIN_NORMAL = Q(1, 1 << 126)
MAX_FINITE = Q((1 << 24) - 1) * (1 << 104)


class Rejected(ValueError):
    """The supplied arithmetic or information contract cannot be accepted."""


def pow2(exponent: int) -> Q:
    return Q(1 << exponent) if exponent >= 0 else Q(1, 1 << -exponent)


def decode32(bits: int | str) -> Q:
    """Interpret a finite IEEE binary32 bit pattern as an exact rational."""
    if isinstance(bits, str):
        bits = int(bits, 0)
    if not isinstance(bits, int) or not 0 <= bits <= 0xFFFFFFFF:
        raise Rejected("invalid binary32 bit pattern")
    exponent, mantissa = (bits >> 23) & 255, bits & 0x7FFFFF
    if exponent == 255:
        raise Rejected("non-finite binary32 input")
    if exponent == 0:
        value = Q(mantissa) * MIN_SUBNORMAL
    else:
        value = Q((1 << 23) + mantissa) * pow2(exponent - 127 - 23)
    return -value if bits >> 31 else value


def scalar(value: Any) -> Q:
    """Parse an explicitly represented exact scalar; never infer float intent."""
    if isinstance(value, bool):
        raise Rejected("boolean is not a numerical contract value")
    if isinstance(value, Q):
        return value
    if isinstance(value, int):
        return Q(value)
    if isinstance(value, str):
        try:
            return Q(value)
        except (ValueError, ZeroDivisionError) as exc:
            raise Rejected("invalid exact rational input") from exc
    if isinstance(value, dict) and set(value) == {"binary32"}:
        return decode32(value["binary32"])
    raise Rejected("use an integer, rational string, or explicit binary32 bits")


def _positive_round32(value: Q, mode: str) -> int:
    if value == 0:
        return 0
    exponent = value.numerator.bit_length() - value.denominator.bit_length()
    if value < pow2(exponent):
        exponent -= 1
    spacing = pow2(max(exponent - 23, -149))
    scaled = value / spacing
    quotient, remainder = divmod(scaled.numerator, scaled.denominator)
    if mode == "up":
        quotient += bool(remainder)
    elif mode == "nearest":
        twice = 2 * remainder
        quotient += twice > scaled.denominator or (
            twice == scaled.denominator and bool(quotient & 1)
        )
    elif mode != "down":
        raise ValueError("rounding mode must be down, up, or nearest")
    rounded = Q(quotient) * spacing
    if rounded > MAX_FINITE:
        raise Rejected("binary32 output overflow")
    if rounded == 0:
        return 0
    if rounded < MIN_NORMAL:
        return int(rounded / MIN_SUBNORMAL)
    exponent = rounded.numerator.bit_length() - rounded.denominator.bit_length()
    if rounded < pow2(exponent):
        exponent -= 1
    significand = int(rounded / pow2(exponent - 23))
    return ((exponent + 127) << 23) | (significand - (1 << 23))


def round32(value: Q, mode: str = "nearest") -> int:
    """Correctly directed binary32 rounding, with no intermediate float cast."""
    value = scalar(value)
    if value < 0:
        reverse = {"down": "up", "up": "down", "nearest": "nearest"}
        return _positive_round32(-value, reverse[mode]) | 0x80000000
    return _positive_round32(value, mode)


def encoded32(value: Any, mode: str = "nearest") -> dict[str, str]:
    return {"binary32": f"0x{round32(scalar(value), mode):08x}"}


@dataclass(frozen=True)
class Interval:
    lo: Q
    hi: Q

    @classmethod
    def read(cls, value: Any) -> "Interval":
        if isinstance(value, cls):
            result = cls(scalar(value.lo), scalar(value.hi))
        elif isinstance(value, dict) and set(value) == {"lo", "hi"}:
            result = cls(scalar(value["lo"]), scalar(value["hi"]))
        else:
            exact = scalar(value)
            result = cls(exact, exact)
        if result.lo > result.hi:
            raise Rejected("reversed parameter enclosure")
        return result


def product_range(a: Interval, lo: Q, hi: Q) -> tuple[Q, Q]:
    values = (a.lo * lo, a.lo * hi, a.hi * lo, a.hi * hi)
    return min(values), max(values)


@dataclass(frozen=True)
class Contract:
    A: tuple[tuple[Interval, ...], ...]
    b: tuple[Interval, ...]
    W: tuple[Interval, ...]
    X: tuple[Interval, ...]
    rbar: tuple[Interval, ...]
    rho: tuple[Interval, ...]
    eta: tuple[Interval, ...]
    U: tuple[Interval, ...]
    gamma: tuple[Interval, ...]
    P: Interval

    @property
    def n(self) -> int:
        return len(self.b)

    @classmethod
    def read(cls, manifest: "Contract | dict[str, Any]") -> "Contract":
        fields = ("b", "W", "X", "rbar", "rho", "eta", "U", "gamma")
        if isinstance(manifest, cls):
            manifest = {name: getattr(manifest, name) for name in ("A", "P", *fields)}
        try:
            vectors = {name: tuple(Interval.read(x) for x in manifest[name]) for name in fields}
            matrix = tuple(tuple(Interval.read(x) for x in row) for row in manifest["A"])
            result = cls(A=matrix, P=Interval.read(manifest["P"]), **vectors)
        except (KeyError, TypeError) as exc:
            raise Rejected("missing or malformed contract data") from exc
        n = result.n
        if n == 0 or len(matrix) != n or any(len(row) != n for row in matrix):
            raise Rejected("invalid matrix dimensions")
        if any(len(vectors[name]) != n for name in fields):
            raise Rejected("invalid vector dimensions")
        if result.P.lo < 0 or result.P.hi > MAX_FINITE:
            raise Rejected("invalid finite budget")
        for i in range(n):
            if result.b[i].lo <= 0 or result.gamma[i].lo <= 0:
                raise Rejected("input gains and resource weights must be positive")
            if not 0 <= result.rho[i].lo <= result.rho[i].hi < 1:
                raise Rejected("invalid decay factor enclosure")
            if result.A[i][i].lo < result.rho[i].hi:
                raise Rejected("diagonal monotonicity not uniform over enclosure")
            if result.W[i].lo < 0 or result.eta[i].lo < 0:
                raise Rejected("negative disturbance or decay allowance")
            if result.X[i].lo <= 0 or not 0 <= result.rbar[i].lo <= result.rbar[i].hi <= result.X[i].lo:
                raise Rejected("invalid state or information-width declaration")
            if result.U[i].lo < 0 or result.U[i].hi > MAX_FINITE:
                raise Rejected("invalid finite actuator cap")
            if result.eta[i].hi > (1 - result.rho[i].hi) * result.X[i].lo:
                raise Rejected("invariance allowance not uniform over enclosure")
        return result


@dataclass(frozen=True)
class Prepared:
    contract: Contract
    L: tuple[Q, ...]
    H: tuple[Q, ...]
    ell_upper: tuple[Q, ...]
    h_lower: tuple[Q, ...]
    lower_bits: tuple[int, ...]
    upper_bits: tuple[int, ...]
    budget_bits: int


def normalise_box(
    contract: Contract,
    raw_lower: Sequence[Any],
    raw_upper: Sequence[Any],
    *,
    domain_known: bool,
    valid_at_commit: bool,
) -> tuple[tuple[Q, ...], tuple[Q, ...]]:
    """Intersect outward raw endpoint bounds with the established state domain.

    domain_known means x_0 in X was established and accepted previous transitions
    preserve that fact. valid_at_commit is supplied by the sensing/timing adapter.
    Neither flag establishes the corresponding physical premise by itself.
    """
    contract = Contract.read(contract)
    if domain_known is not True or valid_at_commit is not True:
        raise Rejected("state-domain or physical-commit validity premise absent")
    if len(raw_lower) != contract.n or len(raw_upper) != contract.n:
        raise Rejected("invalid information-box dimensions")
    lower, upper = [], []
    for i, (raw_l, raw_h) in enumerate(zip(raw_lower, raw_upper)):
        outward_l, outward_h = Interval.read(raw_l).lo, Interval.read(raw_h).hi
        if outward_l > outward_h:
            raise Rejected("empty raw endpoint enclosure")
        l = max(outward_l, -contract.X[i].lo)
        h = min(outward_h, contract.X[i].lo)
        if l > h:
            raise Rejected("raw box does not intersect the established state domain")
        if h - l > 2 * contract.rbar[i].lo:
            raise Rejected("normalised information width exceeds its declaration")
        lower.append(l)
        upper.append(h)
    return tuple(lower), tuple(upper)


def robust_row_bounds(contract: Contract, L: Sequence[Q], H: Sequence[Q]) -> tuple[tuple[Q, ...], tuple[Q, ...]]:
    """Exact sup ell and inf h over independent parameter enclosures.

    Off-diagonal interval products include both endpoint signs. The diagonal is
    evaluated at L_i for ell and H_i for h, using A_ii >= rho_i throughout the
    parameter box. Positive uncertain b is divided with sign-aware extrema.
    """
    contract = Contract.read(contract)
    if len(L) != contract.n or len(H) != contract.n:
        raise Rejected("invalid row-bound endpoint dimensions")
    L, H = tuple(map(scalar, L)), tuple(map(scalar, H))
    if any(l > h for l, h in zip(L, H)):
        raise Rejected("reversed row-bound endpoints")
    lower, upper = [], []
    for i in range(contract.n):
        own_l = product_range(contract.A[i][i], L[i], L[i])[0]
        own_h = product_range(contract.A[i][i], H[i], H[i])[1]
        off_l = off_h = Q(0)
        for j in range(contract.n):
            if i != j:
                term_l, term_h = product_range(contract.A[i][j], L[j], H[j])
                off_l += term_l
                off_h += term_h
        n_lower = -own_l - off_l - contract.rho[i].lo * abs(L[i]) - contract.eta[i].lo + contract.W[i].hi
        n_upper = -own_h - off_h + contract.rho[i].lo * abs(H[i]) + contract.eta[i].lo - contract.W[i].hi
        lower.append(max(n_lower / contract.b[i].lo, n_lower / contract.b[i].hi))
        upper.append(min(n_upper / contract.b[i].lo, n_upper / contract.b[i].hi))
    return tuple(lower), tuple(upper)


def prepare(
    manifest: Contract | dict[str, Any],
    raw_lower: Sequence[Any],
    raw_upper: Sequence[Any],
    *,
    domain_known: bool,
    valid_at_commit: bool,
) -> Prepared:
    contract = Contract.read(manifest)
    L, H = normalise_box(contract, raw_lower, raw_upper, domain_known=domain_known, valid_at_commit=valid_at_commit)
    ell, high = robust_row_bounds(contract, L, H)
    a_bits, d_bits = [], []
    for i in range(contract.n):
        a = max(ell[i], -contract.U[i].lo)
        d = min(high[i], contract.U[i].lo)
        if a > d:
            raise Rejected("empty robust row interval")
        a32, d32 = round32(a, "up"), round32(d, "down")
        if decode32(a32) > decode32(d32):
            raise Rejected("robust row interval contains no binary32 action")
        a_bits.append(a32)
        d_bits.append(d32)
    return Prepared(contract, L, H, ell, high, tuple(a_bits), tuple(d_bits), round32(contract.P.lo, "down"))


def verify_action(prepared: Prepared, action_bits: Sequence[int | str]) -> dict[str, Any]:
    """Verify already quantised output bits, including an outward joint budget."""
    try:
        # Reconstruct the arithmetic bounds even for a manually constructed
        # Prepared object. Cached intervals are not an acceptance authority.
        prepared = prepare(prepared.contract, prepared.L, prepared.H,
                           domain_known=True, valid_at_commit=True)
        if len(action_bits) != prepared.contract.n:
            raise Rejected("wrong action dimension")
        action = tuple(decode32(bits) for bits in action_bits)
        if any(not decode32(prepared.lower_bits[i]) <= action[i] <= decode32(prepared.upper_bits[i]) for i in range(len(action))):
            raise Rejected("quantised action lies outside an inward row interval")
        cost = sum((prepared.contract.gamma[i].hi * abs(value) for i, value in enumerate(action)), Q(0))
        cost_upper_bits = round32(cost, "up")
        if decode32(cost_upper_bits) > decode32(prepared.budget_bits):
            raise Rejected("outward joint demand exceeds the inward budget")
        return {"accepted": True, "action": action, "cost": cost,
                "cost_upper_bits": cost_upper_bits, "budget_bits": prepared.budget_bits}
    except Rejected as exc:
        return {"accepted": False, "reason": str(exc)}


def minimum_action(prepared: Prepared) -> tuple[int, ...]:
    result = []
    for lo, hi in zip(prepared.lower_bits, prepared.upper_bits):
        result.append(lo if decode32(lo) > 0 else hi if decode32(hi) < 0 else 0)
    return tuple(result)


def select_action(
    manifest: Contract | dict[str, Any],
    raw_lower: Sequence[Any],
    raw_upper: Sequence[Any],
    proposal_bits: Sequence[int | str] | None = None,
    *,
    domain_known: bool,
    valid_at_commit: bool,
) -> dict[str, Any]:
    """Validate any quantised proposal, otherwise try the complete minimum action.

    No projection arithmetic is trusted here. A caller may pass the binary32
    result of the existing projection, a regularised selector, or an AI block.
    """
    try:
        prepared = prepare(manifest, raw_lower, raw_upper, domain_known=domain_known, valid_at_commit=valid_at_commit)
        proposal_reason = "absent proposal"
        if proposal_bits is not None:
            result = verify_action(prepared, proposal_bits)
            if result["accepted"]:
                return {**result, "source": "proposal", "action_bits": tuple(proposal_bits), "prepared": prepared}
            proposal_reason = result["reason"]
        fallback = minimum_action(prepared)
        result = verify_action(prepared, fallback)
        if result["accepted"]:
            return {**result, "source": "minimum_action", "action_bits": fallback,
                    "proposal_rejection": proposal_reason, "prepared": prepared}
        return {**result, "source": "none", "proposal_rejection": proposal_reason}
    except (Rejected, ValueError, TypeError) as exc:
        return {"accepted": False, "source": "none", "reason": str(exc)}


def audit_action(prepared: Prepared, action_bits: Sequence[int | str]) -> dict[str, Q | bool]:
    """Independent exact endpoint audit of |Ax+bu+w|-rho|x_i|-eta.

    For each own-state sign cell this function is convex in x_i, hence its
    maximum is at L_i, H_i or zero. Other coordinates and all enclosed plant
    coefficients are eliminated by interval products. This audit does not use
    the computed ell/h bounds or their divisions.
    """
    c, L, H = prepared.contract, prepared.L, prepared.H
    u = tuple(decode32(bits) for bits in action_bits)
    worst = None
    for i in range(c.n):
        off_l = off_h = Q(0)
        for j in range(c.n):
            if i != j:
                a, b = product_range(c.A[i][j], L[j], H[j])
                off_l += a
                off_h += b
        control_l, control_h = product_range(c.b[i], u[i], u[i])
        own_states = {L[i], H[i]}
        if L[i] <= 0 <= H[i]:
            own_states.add(Q(0))
        for x_i in own_states:
            own_l, own_h = product_range(c.A[i][i], x_i, x_i)
            next_l = own_l + off_l + control_l - c.W[i].hi
            next_h = own_h + off_h + control_h + c.W[i].hi
            residual = max(abs(next_l), abs(next_h)) - c.rho[i].lo * abs(x_i) - c.eta[i].lo
            worst = residual if worst is None else max(worst, residual)
    cost = sum((c.gamma[i].hi * abs(u[i]) for i in range(c.n)), Q(0))
    cap = max(abs(u[i]) - c.U[i].lo for i in range(c.n))
    assert worst is not None
    return {"safe": worst <= 0 and cost <= c.P.lo and cap <= 0,
            "max_decay_residual": worst, "physical_budget_residual": cost - c.P.lo,
            "cap_residual": cap}


def gamma_bound(k: int, unit_roundoff: Q = EPS32) -> Q:
    if k < 0 or k * unit_roundoff >= 1:
        raise Rejected("invalid gamma_k error-bound regime")
    return k * unit_roundoff / (1 - k * unit_roundoff)


def arithmetic_endpoint_error(magnitudes: Sequence[Q], b_lower: Q) -> Q:
    """gamma_(m+1)*sum(abs terms)/b_lower for m products plus division.

    Assumes sequential round-to-nearest dot accumulation, exactly represented
    input data, and no overflow or inexact subnormal intermediate. The returned
    rational bound itself is exact; it is not used by the rational validator.
    """
    if b_lower <= 0:
        raise Rejected("nonpositive division lower bound")
    return gamma_bound(len(magnitudes) + 1) * sum(map(abs, magnitudes), Q(0)) / b_lower


def quantisation_bound(cap: Q) -> Q:
    """Half the largest binary32 spacing encountered within [-cap, cap].

    The bound includes gradual underflow. It is conservative at a power-of-two
    endpoint, where the coarser spacing occurs only on the outward side.
    """
    cap = scalar(cap)
    if not 0 <= cap <= MAX_FINITE:
        raise Rejected("invalid cap for finite binary32 quantisation")
    if cap == 0:
        return Q(0)
    exponent = cap.numerator.bit_length() - cap.denominator.bit_length()
    if cap < pow2(exponent):
        exponent -= 1
    return pow2(max(exponent - 24, -150))


def nominal_quantisation_contract(contract: Contract) -> tuple[Contract, tuple[Q, ...]]:
    """Construct sufficient offline margins for nearest binary32 quantisation.

    The nominal contract must itself be admitted; this function does not perform
    the uniform admission calculation. P is first rounded inward so that the
    final outward-budget check is covered as well as the physical inequality.
    """
    contract = Contract.read(contract)
    chi = tuple(quantisation_bound(cap.lo) for cap in contract.U)
    eta = tuple(Interval(q, q) for q in (
        contract.eta[i].lo - contract.b[i].hi * chi[i] for i in range(contract.n)))
    caps = tuple(Interval(q, q) for q in (
        contract.U[i].lo - chi[i] for i in range(contract.n)))
    budget = decode32(round32(contract.P.lo, "down")) - sum(
        (contract.gamma[i].hi * chi[i] for i in range(contract.n)), Q(0))
    if budget < 0 or any(q.lo < 0 for q in eta) or any(q.lo < 0 for q in caps):
        raise Rejected("insufficient declaration margin for quantisation tightening")
    nominal = replace(contract, eta=eta, U=caps, P=Interval(budget, budget))
    return nominal, chi


def json_ready(value: Any) -> Any:
    if isinstance(value, Q):
        return str(value)
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items() if k != "prepared"}
    if isinstance(value, (tuple, list)):
        return [json_ready(v) for v in value]
    return value
