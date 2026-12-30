# dcflow

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25574347.svg)](https://doi.org/10.5281/zenodo.25574347)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0003--7079--0511-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0009-0003-7079-0511)
[![JOSS status](https://joss.theoj.org/papers/5b61a0b143cbd8ffd845955306c3a7d3/status.svg)](https://joss.theoj.org/papers/5b61a0b143cbd8ffd845955306c3a7d3)

Numerical study of a **Yosida semigroup as a piecewise deterministic Markov process (PDMP)**.
Measures are represented as **Dirac combs** in the space \(\mathcal M(\mathbb R)\) (predual \(C_0(\mathbb R)\))
and evolved as a Lagrangian simulation. Convergence is measured with **RKHS distances (MMD)** and the
**Wasserstein metric \(W_1\)**. The goal is to study **ergodicity** (Birkhoff).

## Guide

| Page | Contents |
|---|---|
| [Overview, related work and citation](overview.md) | Motivation, related research on PDMPs, semigroups, MMD and optimal transport, main results on the ALICE proton spectra, how to cite (DOI) |
| [Model and mathematics](theory.md) | Equation, conservation form, exact references in 1D/2D, [diffusion and Schrödinger form](theory.md#schroedinger), quantum models, symbol ↔ code mapping |
| [Architecture](architecture.md) | Layers, dependencies, class diagram, data flow, design decisions |
| [Experiments](experiments.md) | All scripts in `experiments/`: purpose, parameters, outputs, API used |
| [Validation (ALICE protons)](validation.md) | Comparison of \(\mu_\infty\) (`sign = +1`) with measured proton spectra: common \(\lambda/k = 4.42\) above 4 GeV in all multiplicity classes, full range rejected |
| [Tsallis from the Pareto model](tsallis.md) | Affine drift and Markov-modulated rates: exact Tsallis form of \(\mu_\infty\), fits to the full ALICE spectra |
| [Tests](tests.md) | What the tests in `tests/` cover |
| [API reference](reference/index.md) | Generated automatically from the docstrings: all classes, functions, parameters |

## Project layout

```text
dcflow/
├── src/dcflow/
│   ├── model/          data type, generators, stationary measure, exact references
│   │   ├── measures.py     DiracMeasure
│   │   ├── generators.py   Generator, DriftResetGenerator, stationary_* (1D)
│   │   ├── planar.py       LinearDriftResetGenerator2D, exact references 2D
│   │   ├── planar_diffusion.py PlanarDiffusionResetGenerator, GaussianComb, references *_pd
│   │   ├── log_diffusion.py LogDiffusionResetGenerator, exact references *_ld
│   │   └── quantum.py      QuantumResetGenerator, states, exact references *_q
│   ├── solvers/        solvers (import only model/)
│   │   ├── semigroup.py    SemiGroupEvolution  (Euler: measure → measure)
│   │   ├── planar_diffusion.py GaussianCombSolver (2D with diffusion)
│   │   ├── schroedinger.py SchroedingerSolver (diffusion in ln α, spectrum of H)
│   │   ├── lindblad.py     LindbladSolver (density operator → density operator)
│   │   └── trajectories.py PDMPSimulator, PlanarPDMPSimulator, LogDiffusionSimulator,
│   │                       PlanarDiffusionSimulator, QuantumJumpSimulator (paths)
│   ├── analysis/       evaluation (knows no solvers)
│   │   ├── observables.py  Observables (MMD, W1), SphereRFF, to_riemann_sphere
│   │   ├── ergodicity.py   Birkhoff, batch means, W1 against CDF, ACF, spectrum, coupling
│   │   ├── planar_diffusion.py PlanarRFF (MMD on ℝ²), complex autocorrelation
│   │   └── quantum.py      trace/HS distance, MMD, Wigner, Husimi, parity
│   └── viz/plots.py    plot_decay, plot_snapshot
├── experiments/        scripts that combine everything → results/
├── tests/              pytest
├── docs/               this documentation (MkDocs)
└── mkdocs.yml
```

## Quick start

```bash
conda env create -f environment.yml      # environment "pde"
conda activate pde
pip install -e ".[dev]"
pytest -q                                # tests
python experiments/ergodicity.py         # acceptance criteria 1–4 → results/
```

Minimal example:

```python
import numpy as np
from dcflow.model.generators import DriftResetGenerator, stationary_measure, stationary_mean
from dcflow.model.measures import DiracMeasure
from dcflow.solvers.semigroup import SemiGroupEvolution
from dcflow.solvers.trajectories import PDMPSimulator
from dcflow.analysis.observables import Observables

g = DriftResetGenerator(k=1.0, lam=0.5, alpha0=1.0)          # sign = −1
mu0 = DiracMeasure(np.array([1.0]), np.array([1.0]))          # δ_{α0}

# Euler view: measure at time t and distance to μ∞
mu_t = SemiGroupEvolution(g, n_nodes=256).evolve(mu0, t=5.0)
print(Observables().wasserstein1(mu_t, stationary_measure(g)))

# Lagrange view: ensemble mean against the exact value α0 λ/(λ+k)
paths = PDMPSimulator(g, seed=0).ensemble_paths(1.0, [0.0, 20.0], n_traj=10_000)
print(paths[:, -1].mean(), stationary_mean(g))
```

## Contact

Dr. Bruns, [vndz2rjydk@icloud.com](mailto:vndz2rjydk@icloud.com),
ORCID [0009-0003-7079-0511](https://orcid.org/0009-0003-7079-0511).
Questions, comments and ideas for applications are welcome.

## Citation

[![JOSS status](https://joss.theoj.org/papers/5b61a0b143cbd8ffd845955306c3a7d3/status.svg)](https://joss.theoj.org/papers/5b61a0b143cbd8ffd845955306c3a7d3)

If you use this software, please cite it via its DOI
[10.5281/zenodo.25574347](https://doi.org/10.5281/zenodo.25574347) (archived on Zenodo). A paper describing the
software has been submitted to the [Journal of Open Source Software](https://joss.theoj.org/papers/5b61a0b143cbd8ffd845955306c3a7d3)
and is under review.

## Building the documentation

The documentation uses [MkDocs](https://www.mkdocs.org/) with the
[Material for MkDocs](https://squidfunk.github.io/mkdocs-material/) theme and
[mkdocstrings](https://mkdocstrings.github.io/) for the API reference.

```bash
pip install -e ".[docs]"
mkdocs serve          # live preview at http://127.0.0.1:8000, reloads on changes
mkdocs build          # static site in site/ (do not commit)
```
