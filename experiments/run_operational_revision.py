"""Peak-demand audit, regularised command selection, and a thermal RC example.

Run from the package root:
    python experiments/run_operational_revision.py

The original study and its stored records are read only. New results are
written exclusively to results/operational_revision (or --out).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import scipy
from scipy.linalg import expm, solve_discrete_are
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from contracts import Contract, exact_budget, project, serialise
from run_study import example, write_csv, write_json
from normalise_information import normalise_box


ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = ('delays', 'injected_faults')
REGULARISATION = (('tau_0', 0.), ('tau_0p1', .1), ('tau_1', 1.),
                  ('tau_10', 10.), ('minimum_magnitude', None))
THERMAL_SELECTORS = (('tau_0', 0.), ('tau_1', 1.), ('minimum_magnitude', None))
TOL = 1e-9


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def source_peak_audit(out):
    rows = []
    sources = []
    for alpha, folder in ((1., ROOT / 'results'),
                          (.2, ROOT / 'results/interior_information')):
        path = folder / 'matched_closed_loop_trials.csv'
        raw = read_csv(path)
        keys = {(r['scenario'], int(r['seed']), r['method']) for r in raw}
        expected = {(s, k, m) for s in SCENARIOS for k in range(80)
                    for m in ('projection_8', 'projection_16', 'projection_24',
                              'active_face_qp')}
        if len(raw) != 640 or keys != expected:
            raise ValueError('Stored episode coverage differs from the original protocol')
        for r in raw:
            row = {'information_fraction': alpha}
            row.update({k: (v if k in ('scenario', 'method') else float(v))
                        for k, v in r.items()})
            rows.append(row)
        sources.append({'path': str(path.relative_to(ROOT)), 'sha256': sha256(path),
                        'episodes': len(raw),
                        'peak_field': 'maximum_resource'})
    write_csv(out / 'original_episode_peaks.csv', rows)
    groups = []
    for alpha in (1., .2):
        for scenario in SCENARIOS:
            for method in ('projection_8', 'projection_16', 'projection_24',
                           'active_face_qp'):
                rr = [r for r in rows if r['information_fraction'] == alpha
                      and r['scenario'] == scenario and r['method'] == method]
                peaks = [r['maximum_resource'] for r in rr]
                groups.append({'information_fraction': alpha, 'scenario': scenario,
                               'method': method, 'episodes': len(rr),
                               'scans': int(sum(r['scans'] for r in rr)),
                               'mean_episode_peak': float(np.mean(peaks)),
                               'maximum_episode_peak': max(peaks),
                               'recorded_resource_violations':
                               int(sum(r['resource_violations'] for r in rr))})
    write_csv(out / 'original_peak_summary.csv', groups)
    summary = {'episodes': len(rows), 'scans': int(sum(r['scans'] for r in rows)),
               'declared_budget': 1.23,
               'maximum_over_all_episode_peaks': max(r['maximum_resource'] for r in rows),
               'resource_violations': int(sum(r['resource_violations'] for r in rows)),
               'sources': sources,
               'measurement': 'Original run_study.py updates maximum_resource from '
                              'gamma @ abs(u) at every scan; no peak is inferred from a mean.',
               'coverage': groups}
    write_json(out / 'original_peak_audit.json', summary)
    return rows, summary


def load_proposer(folder):
    path = folder / 'coupled_neural_proposer.npz'
    with np.load(path) as data:
        W1, b1, W2, b2 = (data[key].copy() for key in ('W1', 'b1', 'W2', 'b2'))
    def proposer(x):
        return (np.tanh(np.asarray(x) @ W1 + b1) @ W2 + b2).ravel()
    return proposer, {'path': str(path.relative_to(ROOT)), 'sha256': sha256(path)}


def control_input(raw, lo, hi, gamma, budget, tau):
    u0 = np.clip(np.zeros_like(raw), lo, hi)
    if tau is None:
        return u0, u0
    target = (raw + tau * u0) / (1. + tau)
    return project(target, lo, hi, gamma, budget, iterations=24), u0


def episode(c, budget, initial, errors, delays, drops, proposer, scenario, tau,
            transition, faults, radius, state_scale=1., input_scale=1.):
    """The message ordering and sanitisation reproduce run_study.py exactly."""
    steps = len(errors)
    x = initial.copy()
    history = {key: [] for key in ('inputs', 'raw_proposals', 'centres', 'radii',
                                  'minimum_commands', 'observations', 'model_errors')}
    history['states'] = [x.copy()]
    pending = []
    last = None
    last_epoch = -1
    cost = altered = 0
    worst = {k: -np.inf for k in ('contract', 'resource', 'cap', 'state',
                                  'information', 'interval', 'model_enclosure')}
    violations = {k: 0 for k in worst}
    demand = []
    for k in range(steps):
        y = x + errors[k]
        v = proposer(y)
        if scenario == 'injected_faults':
            v = faults(k, v)
        if not drops[k]:
            pending.append((k + int(delays[k]), k, v.copy()))
        due = [z for z in pending if z[0] <= k]
        pending = [z for z in pending if z[0] > k]
        for packet in sorted(due, key=lambda z: z[1]):
            if packet[1] > last_epoch:
                last_epoch, last = packet[1], packet[2]
        raw = np.zeros(c.n) if last is None or not np.all(np.isfinite(last)) else last.copy()
        m, r = normalise_box(y - radius, y + radius, c.X, c.rbar)
        lo, hi = c.interval(m, r)
        u, u0 = control_input(raw, lo, hi, c.gamma, budget, tau)
        nxt = transition(k, x, u)
        model_error = nxt - c.A @ x - c.b * u
        effort = float(c.gamma @ np.abs(u))
        residuals = {
            'contract': float(np.max(np.abs(nxt) - c.rho * np.abs(x) - c.eta)),
            'resource': effort - budget,
            'cap': float(np.max(np.abs(u) - c.U)),
            'state': float(np.max(np.abs(nxt) - c.X)),
            'information': float(np.max(np.abs(x - m) - r)),
            'interval': float(max(np.max(lo - u), np.max(u - hi))),
            'model_enclosure': float(np.max(np.abs(model_error) - c.W)),
        }
        for key, value in residuals.items():
            worst[key] = max(worst[key], value)
            violations[key] += int(value > TOL)
        cost += float(np.sum((x / state_scale)**2) + .1 * np.sum((u / input_scale)**2))
        altered += int(np.max(np.abs(raw - u)) > TOL)
        demand.append(effort)
        for key, value in (('inputs', u), ('raw_proposals', raw), ('centres', m),
                           ('radii', r), ('minimum_commands', u0), ('observations', y),
                           ('model_errors', model_error)):
            history[key].append(value.copy())
        history['states'].append(nxt.copy())
        x = nxt
    arrays = {key: np.asarray(value) for key, value in history.items()}
    required_demand = np.abs(arrays['minimum_commands']) @ c.gamma
    result = {'scans': steps, 'cost': cost, 'maximum_resource': max(demand),
              'mean_resource': float(np.mean(demand)),
              'sum_resource': float(np.sum(demand)),
              'maximum_required_resource': float(np.max(required_demand)),
              'mean_required_resource': float(np.mean(required_demand)),
              'intervention_fraction': altered / steps,
              'state_rms': float(np.sqrt(np.mean(arrays['states'][:-1]**2)))}
    result.update({'max_' + k + '_residual': v for k, v in worst.items()})
    result.update({k + '_violations': v for k, v in violations.items()})
    return result, arrays


def aggregate(rows, group_keys):
    unique = list(dict.fromkeys(tuple(r[k] for k in group_keys) for r in rows))
    result = []
    for values in unique:
        rr = [r for r in rows if tuple(r[k] for k in group_keys) == values]
        summary = dict(zip(group_keys, values))
        summary.update({'episodes': len(rr), 'scans': sum(r['scans'] for r in rr),
                        'mean_cost': float(np.mean([r['cost'] for r in rr])),
                        'mean_resource': float(np.mean([r['mean_resource'] for r in rr])),
                        'maximum_resource': max(r['maximum_resource'] for r in rr),
                        'mean_episode_peak': float(np.mean([r['maximum_resource'] for r in rr])),
                        'maximum_required_resource': max(r['maximum_required_resource'] for r in rr),
                        'mean_required_resource': float(np.mean([r['mean_required_resource'] for r in rr])),
                        'mean_episode_required_peak': float(np.mean([r['maximum_required_resource'] for r in rr])),
                        'mean_intervention_fraction': float(np.mean([r['intervention_fraction'] for r in rr])),
                        'mean_state_rms': float(np.mean([r['state_rms'] for r in rr]))})
        for key in rr[0]:
            if key.endswith('_violations'):
                summary[key] = sum(r[key] for r in rr)
            if key.startswith('max_') and key.endswith('_residual'):
                summary[key] = max(r[key] for r in rr)
        result.append(summary)
    return result


def regularisation_study(out, original_rows):
    c = example()
    rows = []
    provenance = []
    for alpha, folder in ((1., ROOT / 'results'),
                          (.2, ROOT / 'results/interior_information')):
        proposer, model_source = load_proposer(folder)
        provenance.append(model_source)
        radius = alpha * c.rbar
        for scenario in SCENARIOS:
            histories = {name: [] for name, _ in REGULARISATION}
            exogenous = {key: [] for key in ('initial', 'errors', 'delays', 'drops')}
            for seed in range(80):
                rng = np.random.default_rng(90000 + seed)
                initial = rng.uniform(-.95, .95, 2)
                errors = rng.uniform(-1, 1, (120, 2)) * radius
                delays = rng.integers(0, 7, 120)
                drops = rng.random(120) < .1
                for key, value in (('initial', initial), ('errors', errors),
                                   ('delays', delays), ('drops', drops)):
                    exogenous[key].append(value)
                def faults(k, value):
                    if 30 <= k < 70:
                        value = np.array([2., -2.])
                    if k % 29 == 8:
                        value = np.array([np.nan, 1.])
                    return value
                for name, tau in REGULARISATION:
                    result, hist = episode(c, 1.23, initial, errors, delays, drops,
                                           proposer, scenario, tau,
                                           lambda k, x, u: c.A @ x + c.b * u,
                                           faults, radius)
                    rows.append({'information_fraction': alpha, 'scenario': scenario,
                                 'seed': seed, 'selector': name, **result})
                    histories[name].append(hist)
            arrays = {key: np.asarray(value) for key, value in exogenous.items()}
            arrays['selectors'] = np.asarray([n for n, _ in REGULARISATION])
            for key in histories[REGULARISATION[0][0]][0]:
                arrays[key] = np.asarray([[h[key] for h in histories[name]]
                                         for name, _ in REGULARISATION])
            np.savez_compressed(out / f'regularisation_alpha_{alpha:g}_{scenario}.npz', **arrays)
            print(f'Regularisation alpha={alpha:g}, {scenario}: 400 episodes', flush=True)
    summary = aggregate(rows, ['information_fraction', 'scenario', 'selector'])
    write_csv(out / 'regularisation_episodes.csv', rows)
    write_csv(out / 'regularisation_summary.csv', summary)
    baseline = {(r['information_fraction'], r['scenario'], int(r['seed'])): r
                for r in original_rows if r['method'] == 'projection_24'}
    differences = []
    for r in rows:
        if r['selector'] == 'tau_0':
            old = baseline[(r['information_fraction'], r['scenario'], r['seed'])]
            differences.append({'information_fraction': r['information_fraction'],
                                'scenario': r['scenario'], 'seed': r['seed'],
                                **{key + '_absolute_difference': abs(r[key] - old[key])
                                   for key in ('cost', 'maximum_resource', 'intervention_fraction')}})
    write_csv(out / 'tau_zero_reproduction.csv', differences)
    validation = {key: max(r[key] for r in differences)
                  for key in differences[0] if key.endswith('_difference')}
    if validation['cost_absolute_difference'] > 1e-8:
        raise AssertionError('The tau=0 protocol did not reproduce the original 24-step study')
    return {'summary': summary, 'proposer_sources': provenance,
            'tau_zero_comparison_episodes': len(differences),
            'tau_zero_max_differences': validation}


def thermal_model():
    capacity = np.array([3600., 4000., 3200.])  # kJ/K
    exterior = np.array([.10, .12, .09])  # kW/K
    links = np.array([[0., .08, 0.], [.08, 0., .06], [0., .06, 0.]])  # kW/K
    h = 60.  # seconds; kW = kJ/s
    F = (links - np.diag(exterior + links.sum(axis=1))) / capacity[:, None]
    G = np.diag(1. / capacity)
    A = np.eye(3) + h * F
    B = h * G
    block = np.block([[F, G], [np.zeros((3, 3)), np.zeros((3, 3))]])
    exact = expm(h * block)
    Ad, Bd = exact[:3, :3], exact[:3, 3:]
    X, U, dbar = np.full(3, 2.), np.full(3, 2.), np.full(3, .3)
    truncation = np.abs(Ad - A) @ X + np.abs(Bd - B) @ U
    W = truncation + np.abs(Bd) @ dbar
    c = Contract(A, np.diag(B), X, W, np.full(3, .98), np.full(3, .02),
                 np.full(3, .1), np.ones(3), U)
    Ric = solve_discrete_are(Ad, Bd, np.eye(3), .1 * np.eye(3))
    K = np.linalg.solve(.1 * np.eye(3) + Bd.T @ Ric @ Bd, Bd.T @ Ric @ Ad)
    params = {
        'description': 'Three-zone synthetic RC network with illustrative chosen parameters',
        'reference_temperature_C': 22., 'exterior_temperature_C': 10.,
        'capacity_kJ_per_K': capacity, 'exterior_conductance_kW_per_K': exterior,
        'interzone_conductance_kW_per_K': links, 'sample_seconds': h,
        'baseline_heating_kW': 12. * exterior,
        'actual_terminal_minimum_kW': 12. * exterior - U,
        'actual_terminal_maximum_kW': 12. * exterior + U,
        'disturbance_load_bound_kW': dbar, 'Euler_truncation_enclosure_K': truncation,
        'F': F, 'G': G, 'Ad': Ad, 'Bd': Bd, 'nominal_LQR_gain': K,
        'contract': serialise(c), 'declared_correction_budget_kW': 4.,
        'certificate': exact_budget(c),
        'separate_row_budget_kW': float(c.gamma @ c.row_requirements),
        'source': {'key': 'MaasoumyEtAl2014',
                   'title': 'Handling model uncertainty in model predictive control for energy efficient buildings',
                   'journal': 'Energy and Buildings', 'year': 2014, 'volume': 77,
                   'pages': '377--392', 'doi': '10.1016/j.enbuild.2014.03.057',
                   'primary_pdf': 'https://escholarship.org/content/qt24r0d8qr/qt24r0d8qr.pdf',
                   'used_for': 'RC heat-balance structure and Euler model with additive uncertainty, '
                               'Section 3.1, equations (1), (2), (11), (12); '
                               'not the numerical parameters or data of the present example.'}}
    return c, Ad, Bd, K, params


def thermal_study(out):
    c, Ad, Bd, K, params = thermal_model()
    write_json(out / 'thermal_parameters.json', params)
    rows = []
    for scenario in SCENARIOS:
        histories = {name: [] for name, _ in THERMAL_SELECTORS}
        exogenous = {key: [] for key in ('initial', 'errors', 'delays', 'drops', 'loads')}
        for seed in range(40):
            rng = np.random.default_rng(190000 + seed)
            initial = rng.uniform(-1.9, 1.9, 3)
            errors = rng.uniform(-1, 1, (240, 3)) * c.rbar
            delays = rng.integers(0, 7, 240)
            drops = rng.random(240) < .1
            phases = rng.uniform(0, 2 * np.pi, 3)
            loads = .25 * np.sin(2 * np.pi * np.arange(240)[:, None] / 120 + phases)
            loads += rng.uniform(-.05, .05, (240, 3))
            for key, value in (('initial', initial), ('errors', errors), ('delays', delays),
                               ('drops', drops), ('loads', loads)):
                exogenous[key].append(value)
            def proposer(y):
                return np.clip(-K @ y, -c.U, c.U)
            def faults(k, value):
                if 60 <= k < 140:
                    value = np.array([3., -3., 3.])
                if k % 53 == 17:
                    value = np.array([np.nan, 0., 0.])
                return value
            for name, tau in THERMAL_SELECTORS:
                result, hist = episode(c, 4., initial, errors, delays, drops,
                                       proposer, scenario, tau,
                                       lambda k, x, u: Ad @ x + Bd @ (u + loads[k]),
                                       faults, c.rbar)
                rows.append({'scenario': scenario, 'seed': seed, 'selector': name, **result})
                histories[name].append(hist)
        arrays = {key: np.asarray(value) for key, value in exogenous.items()}
        arrays['selectors'] = np.asarray([n for n, _ in THERMAL_SELECTORS])
        for key in histories[THERMAL_SELECTORS[0][0]][0]:
            arrays[key] = np.asarray([[h[key] for h in histories[name]]
                                     for name, _ in THERMAL_SELECTORS])
        np.savez_compressed(out / f'thermal_{scenario}.npz', **arrays)
        print(f'Thermal {scenario}: 120 episodes', flush=True)
    summary = aggregate(rows, ['scenario', 'selector'])
    write_csv(out / 'thermal_episodes.csv', rows)
    write_csv(out / 'thermal_summary.csv', summary)
    return {'parameters': params, 'summary': summary}


def make_plots(out, regularisation):
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False,
                         'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.8), constrained_layout=True)
    labels = {'tau_0': r'$\tau=0$', 'tau_0p1': r'$\tau=0.1$',
              'tau_1': r'$\tau=1$', 'tau_10': r'$\tau=10$',
              'minimum_magnitude': r'$u_0$'}
    for ax, scenario, title in zip(axes, SCENARIOS, ('Delayed proposals', 'Injected faults')):
        rr = [r for r in regularisation['summary']
              if r['information_fraction'] == .2 and r['scenario'] == scenario]
        ax.plot([r['mean_resource'] for r in rr], [r['mean_cost'] for r in rr], 'o-', color='#126a91')
        for r in rr:
            offset = (3, 4)
            alignment = 'left'
            if scenario == 'injected_faults' and r['selector'] == 'tau_0':
                offset, alignment = (0, 10), 'center'
            elif scenario == 'injected_faults' and r['selector'] == 'tau_0p1':
                offset, alignment = (8, -13), 'left'
            elif scenario == 'injected_faults' and r['selector'] == 'tau_1':
                offset, alignment = (-8, -2), 'right'
            ax.annotate(labels[r['selector']], (r['mean_resource'], r['mean_cost']),
                        xytext=offset, textcoords='offset points', fontsize=8,
                        ha=alignment)
        ax.set(xlabel='Mean magnitude demand', ylabel='Mean regulation cost', title=title)
        ax.margins(x=.25 if scenario == 'injected_faults' else .16, y=.12)
        ax.grid(alpha=.18)
    fig.savefig(out / 'regularisation_tradeoff.pdf')
    fig.savefig(out / 'regularisation_tradeoff.png', dpi=180)
    plt.close(fig)
    with np.load(out / 'thermal_injected_faults.npz') as data:
        states, inputs = data['states'], data['inputs']
    fig, axes = plt.subplots(2, 1, figsize=(7.1, 4.2), sharex=True, constrained_layout=True)
    colours = ['#126a91', '#dd8a18', '#555555']
    for i, (name, _) in enumerate(THERMAL_SELECTORS):
        axes[0].plot(np.arange(241), np.max(np.abs(states[i, 0]), axis=1),
                     label=labels[name], color=colours[i])
        axes[1].plot(np.arange(240), np.sum(np.abs(inputs[i, 0]), axis=1),
                     label=labels[name], color=colours[i])
    axes[0].axhline(2., color='black', ls='--', lw=1, label='State limit')
    axes[1].axhline(4., color='black', ls='--', lw=1, label='Capacity')
    for ax in axes:
        ax.axvspan(60, 140, color='#d7bd93', alpha=.2)
        ax.grid(alpha=.18)
        ax.legend(ncol=4, fontsize=8, loc='upper right')
    axes[0].set(ylabel='Maximum temperature\ndeviation (K)')
    axes[1].set(xlabel='Time (min)', ylabel='Thermal correction\nmagnitude (kW)')
    fig.savefig(out / 'thermal_trajectory.pdf')
    fig.savefig(out / 'thermal_trajectory.png', dpi=180)
    plt.close(fig)


def refresh_derived_results(out):
    """Recover exact local minimum-demand statistics from saved scan histories."""
    report = json.loads((out / 'summary.json').read_text())
    trajectory_hashes = {}
    for experiment in ('regularisation', 'thermal'):
        rows = read_csv(out / f'{experiment}_episodes.csv')
        text_keys = {'scenario', 'selector'}
        for row in rows:
            for key, value in row.items():
                if key not in text_keys:
                    row[key] = (int(float(value)) if key in {'seed', 'scans'}
                                or key.endswith('_violations') else float(value))
        gamma = example().gamma if experiment == 'regularisation' else thermal_model()[0].gamma
        files = list(dict.fromkeys(
            (f"regularisation_alpha_{r['information_fraction']:g}_{r['scenario']}.npz"
             if experiment == 'regularisation' else f"thermal_{r['scenario']}.npz")
            for r in rows))
        for filename in files:
            path = out / filename
            trajectory_hashes[filename] = sha256(path)
            with np.load(path) as data:
                demands = np.abs(data['minimum_commands']) @ gamma
                names = data['selectors'].tolist()
            for row in rows:
                expected = (f"regularisation_alpha_{row['information_fraction']:g}_{row['scenario']}.npz"
                            if experiment == 'regularisation' else f"thermal_{row['scenario']}.npz")
                if expected == filename:
                    values = demands[names.index(row['selector']), row['seed']]
                    row['maximum_required_resource'] = float(values.max())
                    row['mean_required_resource'] = float(values.mean())
        groups = (['information_fraction', 'scenario', 'selector'] if experiment == 'regularisation'
                  else ['scenario', 'selector'])
        summary = aggregate(rows, groups)
        write_csv(out / f'{experiment}_episodes.csv', rows)
        write_csv(out / f'{experiment}_summary.csv', summary)
        report[experiment]['summary'] = summary
    report['derived_metrics_provenance'] = {
        'description': 'Peak and mean required demand computed from every stored minimum_commands sample; '
                       'no original trajectory was rerun or inferred from episode means.',
        'postprocessing_source_sha256': sha256(Path(__file__)),
        'trajectory_sha256': trajectory_hashes}
    make_plots(out, report['regularisation'])
    write_json(out / 'summary.json', report)
    print('Derived demand metrics and plots refreshed from stored histories', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=ROOT / 'results/operational_revision')
    parser.add_argument('--refresh-derived', action='store_true',
                        help='Update required-demand statistics and plots from saved trajectories')
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.refresh_derived:
        refresh_derived_results(out)
        return
    original_rows, peaks = source_peak_audit(out)
    print('Stored peak-demand audit: all 1,280 episodes retained', flush=True)
    regularisation = regularisation_study(out, original_rows)
    thermal = thermal_study(out)
    make_plots(out, regularisation)
    report = {'original_peaks': peaks, 'regularisation': regularisation, 'thermal': thermal,
              'tolerance': TOL, 'projection_iterations': 24,
              'intervention_definition': 'max(abs(applied command - sanitised original proposal)) > 1e-9',
              'environment': {'python': sys.version, 'platform': platform.platform(),
                              'numpy': np.__version__, 'scipy': scipy.__version__,
                              'matplotlib': matplotlib.__version__},
              'source_hashes': {str(p.relative_to(ROOT)): sha256(p) for p in
                                (Path(__file__), ROOT / 'experiments/contracts.py',
                                 ROOT / 'experiments/run_study.py',
                                 ROOT / 'experiments/normalise_information.py')},
              'scope': 'Synthetic signed plant and continuous RC network with exact ZOH simulation; '
                       'sampled-state checks; chosen illustrative thermal parameters.'}
    write_json(out / 'summary.json', report)
    print('Operational revision complete', flush=True)


if __name__ == '__main__':
    main()
