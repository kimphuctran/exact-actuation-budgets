# Budgets d’actionnement exacts

[English](README.md) · **Français** · [Nederlands](README.nl.md) · [Tiếng Việt](README.vi.md)

Le code étudie la commande industrielle sous contrainte de budget, la projection, la vérification des contrats et les simulations hors ligne en boucle fermée.

**Manuscrit associé**

Kim Phuc Tran. *Exact actuation budgets for componentwise decay under interval state information*.

## Tableau de bord des résultats

Après avoir téléchargé ou cloné le dépôt, ouvrez le [tableau de bord](docs/results-dashboard.html) dans votre navigateur. Il fonctionne hors ligne. Sélectionnez **Français** dans le menu en haut de la page.

![Tableau de bord des résultats](docs/images/interface.webp)

Coûts appariés par rapport au programme quadratique sur la face active. Deux fractions d’information, deux scénarios et 80 graines par combinaison de méthode, scénario et fraction. Aucun cycle dangereux n’a été relevé en simulation. La sécurité en conditions réelles reste à vérifier.

Les 1 280 essais de stratégies couvrent 153 600 cycles, dont aucun cycle dangereux observé.

## Reproduire les résultats

```bash
python -m pip install -r requirements.txt
python -m pip install matplotlib
python docs/plot_matched_trials.py
```

[Essais appariés](docs/images/matched-closed-loop.png) · [Information complète](results/matched_closed_loop_trials.csv) · [Information intérieure](results/interior_information/matched_closed_loop_trials.csv) · [Architecture industrielle](figures/industrial_control_architecture.png)
