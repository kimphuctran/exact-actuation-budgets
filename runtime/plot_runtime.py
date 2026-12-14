#!/usr/bin/env python3
"""Plot the recorded host runtime and numerical approximation tradeoff."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent / "results"
summary = json.loads((root / "summary.json").read_text())
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "ps.fonttype": 42})
fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.8), constrained_layout=True)
timings = [item for item in summary["timing"] if item["iterations"] == 24]
dimensions = [item["n"] for item in timings]
axes[0].plot(dimensions, [item["median_ns"]/1000 for item in timings],
             "o-", label="Median")
axes[0].plot(dimensions, [item["p99_ns"]/1000 for item in timings],
             "s--", label="99th percentile")
axes[0].set(xscale="log", yscale="log", xlabel="Dimension", ylabel="Measured time (microseconds)",
            title="(a) Host timing at 24 bisections")
axes[0].set_xticks(dimensions, [str(value) for value in dimensions])
axes[0].grid(True, alpha=0.25)
axes[0].legend(frameon=False)
for n in dimensions:
    group = [item for item in summary["precision"] if item["n"] == n]
    axes[1].plot([item["iterations"] for item in group],
                 [item["max_relative_objective_gap"] for item in group],
                 "o-", label=f"n={n}")
axes[1].set(yscale="log", xlabel="Fixed bisection count", ylabel="Maximum relative objective gap",
            title="(b) Approximation error")
axes[1].set_xticks([8, 16, 24])
axes[1].grid(True, alpha=0.25)
axes[1].legend(frameon=False, ncol=2)
fig.savefig(root / "runtime_tradeoff.pdf")
fig.savefig(root / "runtime_tradeoff.png", dpi=240)
