# Exacte budgetten voor aansturing

[English](README.md) · [Français](README.fr.md) · **Nederlands** · [Tiếng Việt](README.vi.md)

De code onderzoekt industriële regeling met een beperkt budget, projectie, contractcontrole en offlinesimulaties met gesloten regelkring.

**Bijbehorend manuscript**

Kim Phuc Tran. *Exact actuation budgets for componentwise decay under interval state information*.

## Resultatendashboard

Download of kloon de repository en open het [dashboard](docs/results-dashboard.html) in een browser. Het werkt offline. Kies **Nederlands** in het menu bovenaan.

![Resultatendashboard](docs/images/interface.webp)

Gepaarde kosten ten opzichte van het kwadratische programma voor het actieve zijvlak. Twee informatiefracties, twee scenario’s en 80 startwaarden per combinatie van methode, scenario en fractie. De simulaties lieten geen onveilige cycli zien. Dat garandeert geen veiligheid in de praktijk.

De 1.280 strategieproeven omvatten 153.600 cycli. Daarvan werd geen enkele cyclus als onveilig geregistreerd.

## Resultaten reproduceren

```bash
python -m pip install -r requirements.txt
python -m pip install matplotlib
python docs/plot_matched_trials.py
```

[Gepaarde proeven](docs/images/matched-closed-loop.png) · [Volledige informatie](results/matched_closed_loop_trials.csv) · [Interne informatie](results/interior_information/matched_closed_loop_trials.csv) · [Industriële architectuur](figures/industrial_control_architecture.png)
