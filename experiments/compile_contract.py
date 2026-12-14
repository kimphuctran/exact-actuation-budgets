"""Compute a coupled contract admission manifest from an explicit JSON model.

This reference compiler evaluates the paper's exact mathematical formula using
float64 arithmetic. Its numerical result is not a formal rounding certificate.
It emits constants for the illustrative PLC interface; it does not compile ST.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from contracts import Contract, exact_budget, serialise


def compile_contract(source: Path, destination: Path):
    raw = json.loads(source.read_text())
    names = ('A', 'b', 'X', 'W', 'rho', 'eta', 'rbar', 'gamma', 'U')
    c = Contract(**{name: raw['plant'][name] for name in names})
    budget = float(raw['budget'])
    if not np.isfinite(budget) or budget < 0:
        raise ValueError('The declared budget must be finite and nonnegative')
    if c.n > 12:
        raise ValueError('This enumeration implementation is limited to 12 states')
    if c.U is not None and not np.all(np.isfinite(c.U)):
        raise ValueError('Actuator caps must be finite when supplied')
    canonical = json.dumps(raw, sort_keys=True, separators=(',', ':')).encode()
    report = {
        'name': raw['name'], 'sha256': hashlib.sha256(canonical).hexdigest(),
        'plant': serialise(c), 'declared_budget': budget,
        'arithmetic': 'float64 reference computation; no certified rounding bound',
        'scope': 'Uniform sampled-state contract; no estimator, PLC or WCET certification',
        'precision_required': c.precision_requirement.tolist(),
        'precision_margin': (c.eta-c.precision_requirement).tolist(),
        'individual_cap_required': c.row_requirements.tolist(),
        'sampled_invariance_condition': bool(np.all(c.eta <= (1-c.rho)*c.X + 1e-12)),
        'status': 'rejected',
    }
    if not c.valid_precision():
        report['reason'] = 'The declared information widths can leave an empty common-action interval'
    elif c.U is not None and np.any(c.row_requirements > c.U+1e-12):
        report['reason'] = 'At least one individual actuator cap is insufficient'
    else:
        cert = exact_budget(c)
        report['exact_formula_result'] = {
            name: value.tolist() if isinstance(value, np.ndarray) else value
            for name, value in cert.items()
        }
        report['capacity_margin'] = budget-cert['budget']
        # A nonnegative measured margin is required; borderline values need
        # a rational or interval-arithmetic implementation for deployment.
        if budget >= cert['budget']:
            report['status'] = 'numerically_admitted'
            report['reason'] = 'The reference calculation passes precision, caps and shared capacity'
        else:
            report['reason'] = 'The returned information box requires more than the declared capacity'
    destination.mkdir(parents=True, exist_ok=True)
    (destination/'admission.json').write_text(json.dumps(report, indent=2)+'\n')
    constants = destination/'Contract_Constants.st'
    if report['status'] == 'numerically_admitted':
        # Array initialiser spelling may need adaptation to a specific vendor.
        def values(x):
            return ', '.join(format(float(v), '.17g') for v in np.asarray(x).ravel())
        lines = [
            '(* Reference constants from the coupled admission calculation.',
            '   Illustrative, uncompiled Structured Text; no vendor certification.',
            '   Manifest SHA-256: '+report['sha256']+' *)',
            'VAR_GLOBAL CONSTANT', f'    CONTRACT_N : UINT := {c.n};',
            f'    CONTRACT_P : LREAL := {budget:.17g};',
            f'    CONTRACT_A : ARRAY[1..{c.n},1..{c.n}] OF LREAL := [{values(c.A)}];',
        ]
        for name in names[1:]:
            arr=getattr(c,name)
            if arr is not None:
                lines.append(f'    CONTRACT_{name.upper()} : ARRAY[1..{c.n}] OF LREAL := [{values(arr)}];')
        lines.append('END_VAR')
        constants.write_text('\n'.join(lines)+'\n')
    elif constants.exists():
        constants.unlink()  # Remove only this tool's obsolete generated output.
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = compile_contract(args.source, args.out)
    print(json.dumps({k:result[k] for k in ('name','status','reason')}, indent=2))
