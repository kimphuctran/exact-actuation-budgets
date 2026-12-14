"""Intersect raw state boxes with the declared domain in float64 simulations.

Endpoint intersection is retained separately from midpoint/radius conversion.
The verified numerical guard uses exact endpoint enclosures instead.
"""
from __future__ import annotations

import numpy as np


def intersect_box(raw_lower, raw_upper, X):
    lower, upper, domain = [np.asarray(value, dtype=float)
                            for value in (raw_lower, raw_upper, X)]
    if lower.ndim != 1 or upper.shape != lower.shape or domain.shape != lower.shape:
        raise ValueError('State-box arrays must be vectors of equal length')
    if not all(np.all(np.isfinite(value)) for value in (lower, upper, domain)):
        raise ValueError('State-box arrays must be finite')
    if np.any(domain <= 0) or np.any(lower > upper):
        raise ValueError('Invalid state domain or raw box')
    clipped_lower = np.maximum(lower, -domain)
    clipped_upper = np.minimum(upper, domain)
    if np.any(clipped_lower > clipped_upper):
        raise ValueError('Raw information is inconsistent with the state domain')
    return clipped_lower, clipped_upper


def normalise_box(raw_lower, raw_upper, X, rbar, tolerance=1e-12):
    """Return midpoint and radius after intersection, using simulation tolerance."""
    lower, upper = intersect_box(raw_lower, raw_upper, X)
    maximum_radius = np.asarray(rbar, dtype=float)
    if maximum_radius.shape != lower.shape or not np.all(np.isfinite(maximum_radius)):
        raise ValueError('Invalid information-radius limits')
    if np.any(maximum_radius < 0) or np.any(maximum_radius > np.asarray(X)):
        raise ValueError('Information-radius limits must lie within the domain')
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError('Invalid comparison tolerance')
    radius = 0.5 * (upper - lower)
    centre = lower + radius
    if np.any(radius > maximum_radius + tolerance):
        raise ValueError('Normalised information exceeds the admitted width')
    return centre, radius
