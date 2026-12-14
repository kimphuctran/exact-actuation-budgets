"""Check state-box normalisation at domain boundaries in float64 simulation."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from contracts import random_contract, project, serialise
from normalise_information import normalise_box


def run():
    out = Path(__file__).resolve().parents[1] / 'results' / 'boundary_revision'
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261212)
    rows = []
    details = []
    for index in range(600):
        n = (2, 4, 6)[index % 3]
        c = random_contract(rng, n, 'signed')
        x = rng.uniform(-1, 1, n) * c.X
        if index % 2 == 0:
            x[0] = (-1 if index % 4 == 0 else 1) * c.X[0]
        radius = c.rbar * rng.uniform(.25, 1., n)
        measurement = x + rng.uniform(-1, 1, n) * radius
        raw_lower, raw_upper = measurement - radius, measurement + radius
        m, r = normalise_box(raw_lower, raw_upper, c.X, c.rbar)
        lo, hi = c.interval(m, r)
        budget = float(c.gamma @ c.row_requirements + .01)
        u = project(rng.normal(size=n), lo, hi, c.gamma, budget, 24)
        w = rng.uniform(-1, 1, n) * c.W
        nxt = c.A @ x + c.b * u + w
        residuals = {
            'soundness': float(np.max(np.abs(x - m) - r)),
            'domain_containment': float(np.max(np.abs(m) + r - c.X)),
            'radius_limit': float(np.max(r - c.rbar)),
            'decay': float(np.max(np.abs(nxt) - c.rho * np.abs(x) - c.eta)),
            'next_state': float(np.max(np.abs(nxt) - c.X)),
            'shared_resource': float(c.gamma @ np.abs(u) - budget),
            'actuator_cap': float(np.max(np.abs(u) - c.U)),
        }
        if max(residuals.values()) > 1e-10:
            raise AssertionError((index, residuals))
        rows.append({'index': index, 'n': n,
                     'raw_crosses_domain': int(np.any(raw_lower < -c.X) or np.any(raw_upper > c.X)),
                     'maximum_radius_reduction': float(np.max(radius - r)), **residuals})
        details.append({'index':index, 'contract':serialise(c), 'x':x.tolist(),
                        'raw_lower':raw_lower.tolist(), 'raw_upper':raw_upper.tolist(),
                        'm':m.tolist(), 'r':r.tolist(), 'u':u.tolist(),
                        'w':w.tolist(), 'next_state':nxt.tolist(), 'budget':budget})
    rejected = {}
    for name, lower, upper in [('empty_intersection', [1.01], [1.2]),
                               ('excess_width', [-.5], [.5])]:
        try:
            normalise_box(lower, upper, [1.], [.1])
            rejected[name] = False
        except ValueError:
            rejected[name] = True
    assert all(rejected.values())
    with (out / 'cases.csv').open('w', newline='') as stream:
        writer=csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)
    (out / 'inputs_and_actions.json').write_text(json.dumps(details, indent=2))
    summary={'seed':20261212, 'cases':len(rows),
             'raw_crossing_cases':sum(row['raw_crosses_domain'] for row in rows),
             'max_residuals':{name:max(row[name] for row in rows) for name in residuals},
             'tolerance':1e-10, 'invalid_cases_rejected':rejected}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    run()
