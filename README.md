# Exact actuation budgets

**English** · [Français](README.fr.md) · [Nederlands](README.nl.md) · [Tiếng Việt](README.vi.md)

Research code for budget-aware industrial control, projection, contract checks and offline closed-loop simulations.

**Related manuscript**

Kim Phuc Tran. *Exact actuation budgets for componentwise decay under interval state information*.

## Project history

My research in 2016–2023 led me to ask how much control effort a system needs when measurements are imprecise. In 2026–2027, I returned to that question and shared the projection code and closed-loop simulations here. — Kim Phuc Tran

## Results dashboard

[Open the offline dashboard](docs/results-dashboard.html) after cloning or downloading the repository. The report runs in a local browser without a server.

![Running results dashboard](docs/images/interface.webp)

The closed-loop figure compares paired costs to the active-face quadratic programming reference across two information fractions, two disturbance scenarios and 80 runs per method/scenario/fraction. The 1,280 policy-trials record 153,600 scans and zero unsafe scans in these offline simulations; this is not a hardware safety certificate.

```bash
python -m pip install -r requirements.txt
python -m pip install matplotlib
python docs/plot_matched_trials.py
```

[Paired trial figure](docs/images/matched-closed-loop.png) · [Full-information simulation data](results/matched_closed_loop_trials.csv) · [Interior-information data](results/interior_information/matched_closed_loop_trials.csv) · [Control architecture](figures/industrial_control_architecture.png)

