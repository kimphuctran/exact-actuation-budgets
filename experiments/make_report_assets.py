"""Regenerate report tables and figures from the recorded computational data."""
from __future__ import annotations
import csv,json,shutil
from pathlib import Path
import numpy as np
from run_study import make_plots

ROOT=Path(__file__).resolve().parents[1]


def rows(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))


def main():
    results=ROOT/'results';manuscript=ROOT/'manuscript';figures=ROOT/'figures'
    figures.mkdir(exist_ok=True)
    manuscript.mkdir(parents=True, exist_ok=True)
    summary=json.loads((results/'study_summary.json').read_text())
    make_plots(results,summary['structural'])
    for src in [results/'information_cost.pdf',results/'signed_capacity.pdf',ROOT/'runtime/results/runtime_tradeoff.pdf']:
        shutil.copy2(src,figures/src.name)
    text=[r'''% Generated from raw CSV files by experiments/make_report_assets.py.
\begin{table}[htbp]
\centering
\caption{Detailed matched closed-loop results. The standard deviation of $J$ is the sample standard deviation over 80 initialisations. Interventions are relative to the sanitised proposal. Every row completed 9,600 commits without any recorded violation at tolerance $10^{-9}$.}
\label{tab:sup-matched}
\begin{tabular}{clcrrr}
\toprule
$\alpha$ & Scenario & Selector & Mean $J$ & SD of $J$ & Intervention (\%)\\
\midrule''']
    for fraction,directory in [(1.,results),(.2,results/'interior_information')]:
        rr=rows(directory/'matched_closed_loop_trials.csv')
        for scenario,label in [('delays','Delay'),('injected_faults','Fault')]:
            for method,methodlabel in [('projection_8','8'),('projection_16','16'),('projection_24','24'),('active_face_qp','QP')]:
                subset=[r for r in rr if r['scenario']==scenario and r['method']==method]
                cost=np.array([float(r['cost']) for r in subset])
                intervention=np.mean([float(r['intervention_fraction']) for r in subset])*100
                assert len(subset)==80 and sum(int(r['scans']) for r in subset)==9600
                for field in ['unsafe','contract_violations','resource_violations','cap_violations','information_failures']:
                    assert sum(int(r[field]) for r in subset)==0
                text.append(f'{fraction:g} & {label} & {methodlabel} & {cost.mean():.9f} & {cost.std(ddof=1):.6f} & {intervention:.4f}'+r'\\')
    text.append(r'''\bottomrule
\end{tabular}
\end{table}

\begin{table}[htbp]
\centering
\caption{Structural capacity comparison, 20 instances per row. Reduction is $100(1-P_*(\bar r)/P_{\rm sep})$; the information premium is $100(P_*(\bar r)/P_*(0)-1)$. Host formula-evaluation times are empirical and include no PLC execution.}
\label{tab:sup-structural}
\small\setlength{\tabcolsep}{4pt}
\begin{tabular}{r l r r r r}
\toprule
$n$ & Class & Median reduction & Max. reduction & Median premium & Median ms\\
&& (\%) & (\%) & (\%) & \\
\midrule''')
    for row in summary['structural']:
        kind={'positive':'Positive','balanced':'Sign-switchable','signed':'Signed'}[row['class']]
        row=dict(row)
        for field in ('median_reduction_percent','max_reduction_percent','median_information_premium_percent'):
            if abs(row[field]) < .00005: row[field]=0.
        text.append(f"{row['n']} & {kind} & {row['median_reduction_percent']:.4f} & {row['max_reduction_percent']:.4f} & {row['median_information_premium_percent']:.4f} & {row['median_offline_ms']:.4f}"+r'\\')
    text.append(r'''\bottomrule
\end{tabular}
\end{table}''')
    (manuscript/'numeric_supplement_tables.tex').write_text('\n'.join(text)+'\n')
    print('Refreshed three figures and two supplementary tables from stored results.')


if __name__=='__main__':main()
