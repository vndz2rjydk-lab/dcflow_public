# dcflow

Numerische Untersuchung einer **Yosida-Halbgruppe als stückweise deterministischer Markov-Prozess (PDMP)**.
Maße werden als **Dirac-Kämme** im Raum \(\mathcal M(\mathbb R)\) (Prädual \(C_0(\mathbb R)\)) dargestellt
und als Lagrange-Simulation evolviert. Konvergenz wird mit **RKHS-Abständen (MMD)** und der
**Wasserstein-Metrik \(W_1\)** gemessen. Ziel ist die Untersuchung der **Ergodizität** (Birkhoff).

## Wegweiser

| Seite | Inhalt |
|---|---|
| [Modell und Mathematik](theory.md) | Gleichung, Erhaltungsform, exakte Referenzen 1D/2D, [Diffusion und Schrödinger-Form](theory.md#schroedinger), Quantenmodelle, Zuordnung Symbol ↔ Code |
| [Architektur](architecture.md) | Schichten, Abhängigkeiten, Klassendiagramm, Datenfluss, Designentscheidungen |
| [Experimente](experiments.md) | Alle Skripte in `experiments/`: Zweck, Parameter, Ausgaben, verwendete API |
| [Validierung (ALICE-Protonen)](validation.md) | Vergleich von \(\mu_\infty\) (`sign = +1`) mit gemessenen Proton-Spektren: gemeinsames \(\lambda/k = 4.42\) ab 4 GeV in allen Multiplizitätsklassen, voller Bereich verworfen |
| [Tests](tests.md) | Was die Tests in `tests/` absichern |
| [API-Referenz](reference/index.md) | Automatisch aus den Docstrings erzeugt: alle Klassen, Funktionen, Parameter |

## Projektstruktur

```text
dcflow/
├── src/dcflow/
│   ├── model/          Datentyp, Generatoren, stationäres Maß, exakte Referenzen
│   │   ├── measures.py     DiracMeasure
│   │   ├── generators.py   Generator, DriftResetGenerator, stationary_* (1D)
│   │   ├── planar.py       LinearDriftResetGenerator2D, exakte Referenzen 2D
│   │   ├── planar_diffusion.py PlanarDiffusionResetGenerator, GaussianComb, Referenzen *_pd
│   │   ├── log_diffusion.py LogDiffusionResetGenerator, exakte Referenzen *_ld
│   │   └── quantum.py      QuantumResetGenerator, Zustände, exakte Referenzen *_q
│   ├── solvers/        Löser (importieren nur model/)
│   │   ├── semigroup.py    SemiGroupEvolution  (Euler: Maß → Maß)
│   │   ├── planar_diffusion.py GaussianCombSolver (2D mit Diffusion)
│   │   ├── schroedinger.py SchroedingerSolver (Diffusion in ln α, Spektrum von H)
│   │   ├── lindblad.py     LindbladSolver (Dichteoperator → Dichteoperator)
│   │   └── trajectories.py PDMPSimulator, PlanarPDMPSimulator, LogDiffusionSimulator,
│   │                       PlanarDiffusionSimulator, QuantumJumpSimulator (Bahnen)
│   ├── analysis/       Auswertung (kennt keine Löser)
│   │   ├── observables.py  Observables (MMD, W1), SphereRFF, to_riemann_sphere
│   │   ├── ergodicity.py   Birkhoff, Batch-Means, W1 gegen CDF, ACF, Spektrum, Kopplung
│   │   ├── planar_diffusion.py PlanarRFF (MMD auf ℝ²), komplexe Autokorrelation
│   │   └── quantum.py      Spur-/HS-Abstand, MMD, Wigner, Husimi, Parität
│   └── viz/plots.py    plot_decay, plot_snapshot
├── experiments/        Skripte, die alles zusammenführen → results/
├── tests/              pytest
├── docs/               diese Dokumentation (MkDocs)
└── mkdocs.yml
```

## Schnellstart

```bash
conda env create -f environment.yml      # Umgebung "pde"
conda activate pde
pip install -e ".[dev]"
pytest -q                                # Tests
python experiments/ergodicity.py         # Abnahmekriterien 1–4 → results/
```

Minimalbeispiel:

```python
import numpy as np
from dcflow.model.generators import DriftResetGenerator, stationary_measure, stationary_mean
from dcflow.model.measures import DiracMeasure
from dcflow.solvers.semigroup import SemiGroupEvolution
from dcflow.solvers.trajectories import PDMPSimulator
from dcflow.analysis.observables import Observables

g = DriftResetGenerator(k=1.0, lam=0.5, alpha0=1.0)          # sign = −1
mu0 = DiracMeasure(np.array([1.0]), np.array([1.0]))          # δ_{α0}

# Euler-Sicht: Maß nach Zeit t und Abstand zu μ∞
mu_t = SemiGroupEvolution(g, n_nodes=256).evolve(mu0, t=5.0)
print(Observables().wasserstein1(mu_t, stationary_measure(g)))

# Lagrange-Sicht: Ensemble-Mittel gegen exakten Wert α0 λ/(λ+k)
paths = PDMPSimulator(g, seed=0).ensemble_paths(1.0, [0.0, 20.0], n_traj=10_000)
print(paths[:, -1].mean(), stationary_mean(g))
```

## Kontakt

Dr. Bruns, [vndz2rjydk@icloud.com](mailto:vndz2rjydk@icloud.com).
Fragen, Anmerkungen und Ideen für Anwendungen sind willkommen.

## Dokumentation bauen

Die Dokumentation nutzt [MkDocs](https://www.mkdocs.org/) mit dem Theme
[Material for MkDocs](https://squidfunk.github.io/mkdocs-material/) und
[mkdocstrings](https://mkdocstrings.github.io/) für die API-Referenz.

```bash
pip install -e ".[docs]"
mkdocs serve          # Live-Vorschau unter http://127.0.0.1:8000, lädt bei Änderungen neu
mkdocs build          # statische Seite nach site/ (nicht committen)
```
