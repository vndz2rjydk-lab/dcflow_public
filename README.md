# dcflow

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25574347.svg)](https://doi.org/10.5281/zenodo.25574347)

Numerical study of a **Yosida semigroup as a piecewise deterministic Markov process (PDMP)**.
Measures are represented as **Dirac combs** in the space M(ℝ) (predual C₀(ℝ)) and evolved as a
Lagrangian simulation. Convergence is measured with **RKHS distances (MMD)** and the
**Wasserstein metric W₁**. The goal is to study **ergodicity** (Birkhoff).

> The detailed documentation, the code comments and the docstrings are written in German.

## Model

The basic model is a drift-reset equation on (0, α₀]:

```
∂_t ρ = k ∂_α(α ρ) − λ ρ + λ δ(α − α₀)
```

A particle drifts towards 0 with velocity −kα and is reset to α₀ at rate λ. The stationary density
ρ∞(α) = (λ/k) α₀^(−λ/k) α^(λ/k − 1), its moments, the autocorrelation e^(−(λ+k)τ) and the coupling
rate are known in closed form and serve as references for every numerical result.

### Potential use case: cosmic rays

With the opposite sign (`sign = +1`) the same equation is a simple **Fermi acceleration** (leaky-box)
model for cosmic rays: particles injected at energy E₀ gain energy at rate 1/τ_acc and escape at rate
1/τ_esc = λ. The stationary spectrum is then a power law, N(E) ∝ E^(−(1 + τ_acc/τ_esc)), the mechanism
usually invoked for the power-law spectra of cosmic rays. The variant with diffusion in ln E also
covers stochastic (second-order) Fermi acceleration. The tools in this project (exact references,
Lagrangian trajectories, W₁ and MMD convergence, ergodicity tests) can serve to study how such spectra
form and how fast they relax. Cosmic rays are only a motivation here; the one comparison with
measured data uses proton spectra from the LHC (next section).

## Comparison with measured data: ALICE proton spectra and the Tsallis form

We compared the model with the published proton + antiproton transverse-momentum spectra from ALICE in
proton–proton collisions at √s = 13 TeV, in ten event-multiplicity classes from 0.3 to 20 GeV
([HEPData ins1784041](https://www.hepdata.net/record/ins1784041), tables 5 and 6). Measured spectra are
well known to follow a **Tsallis form**: thermal-like at low p_T, a knee, then a power-law tail. We derived this form
from the drift-reset model itself, without leaving the measure-space / Dirac-comb / Duhamel construction
(derivation in German: [`docs/tsallis.md`](docs/tsallis.md)).

### The Tsallis model

1. **Affine drift** v = k(α + c), a Fermi term plus a constant acceleration. Under α ↦ α + c this is conjugate to
   the Pareto model, so every exact reference and every Dirac comb carries over. The stationary measure is exactly a
   **q-exponential (Tsallis)** distribution, P(E > e) = (1 + e/s)^(−r) with r = λ/k, s = α₀ + c, q = (r+2)/(r+1).
   The constant c produces the knee.
2. **Rates that change in time:** (k_j, λ_j) switch with a Markov environment (generator Q). μ∞ is still exact,
   P(α > a) = π exp(B ln((a+c)/s)) 1 with B = (Q − Λ)K⁻¹, and the tail index is r_eff = −max Re spec B. Slow switching
   gives superstatistics (a mixture of Tsallis laws), fast switching gives one averaged index. The exact PDMP
   simulator handles the switching environment without a time step.

The observable is E = m_T − m (reset to 0), so dN/dp_T = ρ∞(E) p_T/m_T. We fitted the affine model (M1, two shape
parameters (r, c)) and the two-regime model (M2, five shape parameters: a soft regime, a rare hard regime, their
switching rate) to each class over the **full range 0.3–20 GeV**.

### Main outcomes

| Question | Result |
|---|---|
| Does the Tsallis model describe the full spectrum? | **Yes.** M1 is already a Tsallis fit on the level of the standard Lévy-Tsallis form (χ² 313 vs. 267 summed over 409 degrees of freedom, full syst.). **M2 describes all ten classes**: χ²/ndf = 6–15 / 37–38 per class, **99/379 in total**. With the strict error assumption (unc. syst.) M2 is again the best description by far (657/379 vs. 1158/409 for Lévy-Tsallis; ΔAIC up to −108 per class), though not formally acceptable there. |
| What does M2 add? | A rare **hard regime** (0.1–0.9 % of the time) with a small reset rate. It produces the flatter tail that a single Tsallis form misses at high multiplicity above ~7 GeV. |
| Does the tail match the power-law result? | **Yes.** The local index at 10 GeV, r_loc = −d ln(dN/dp_T)/d ln p_T − 1, is **3.9–4.5** in M2, consistent with the common λ/k = **4.42 ± 0.02 ± 0.03 (± ~0.1 corr.)** found independently by fitting the pure power-law μ∞ above 4 GeV in all ten classes (constancy χ² = 6.2/9). |
| What does multiplicity change? | Smooth trends from the highest to the lowest class, stable under both error assumptions: temperature of the soft regime T_s = c/(r_s+1) **0.60 → 0.18 GeV**, its index r_s **24 → 5.3**, hard fraction π_h **0.9 % → 0.1 %**. |
| Is the hard regime the same in every class? | One common hard-regime index for all classes is compatible with the data (Δχ² ≈ 0–2 / 9). |

In short: one drift-reset mechanism with a knee and a rarely occurring hard phase reproduces the proton spectra from
0.3 to 20 GeV in all multiplicity classes, and its tail agrees with the universal index λ/k ≈ 4.4.

**Limits.** These fits test the shape of the stationary distribution, not the dynamics (ergodicity, relaxation), and
only ratios to k are observable. M2 is phenomenological: the hard regime plays the role usually given to hard QCD
scattering. Its own asymptotic index is not determined by data up to 20 GeV (only bounded from above); data at higher
p_T would settle it. Full runs, tables and error treatment (in German): [`docs/tsallis.md`](docs/tsallis.md) §6 and
[`docs/validation.md`](docs/validation.md).

Code: `src/dcflow/model/tsallis.py`, `ModulatedPDMPSimulator` in `src/dcflow/solvers/trajectories.py`,
`src/dcflow/analysis/spectra.py`, `experiments/tsallis_modulated.py`, `experiments/validation_cern_protons.py`,
`tests/test_tsallis.py`, `tests/test_spectra.py`.

```bash
pip install -e ".[validation]"   # PyYAML for the HEPData reader
T5=data/validation/cern/HEPData-ins1784041-v1/Table_5.yaml
T6=data/validation/cern/HEPData-ins1784041-v1/Table_6.yaml
# Tsallis model, full range
python experiments/tsallis_modulated.py --table $T5 $T6 --syst-label "full syst." --syst-corr 0.5 \
    --skip-synthetic --suffix _full
# pure power law in the tail (λ/k above 4 GeV)
python experiments/validation_cern_protons.py --table $T5 $T6 --column all --syst-label "unc. syst." --ptmin 4
```

The HEPData tables must be downloaded separately (YAML format) into `data/validation/cern/`.

## Interactive views

Two views on the Riemann sphere are generated by CI on every relevant push and published on GitHub Pages:
<https://vndz2rjydk-lab.github.io/dcflow_public/>

- **Yosida approximation** exp(−tH_ν) of the planar spiral with diffusion (`experiments/yosida_planar_sphere_3d.py`).
- **Fitted Tsallis models** (`experiments/tsallis_sphere_3d.py`): μ_t → μ∞ in the transverse-momentum plane, reset at
  the south pole (p_T = 0), p_T = ∞ at the north pole, for M1 and M2 with the fitted parameters of several
  multiplicity classes. Single phase as an exact Duhamel comb, switching rates as an exact Lagrangian ensemble,
  t = ∞ from the exact stationary distribution.

## Model extensions

The project extends this model in several directions, each with exact references and acceptance
criteria:

| Model | Code | Experiment |
|---|---|---|
| 1D drift-reset (Euler and Lagrange view) | `model/generators.py`, `solvers/semigroup.py` | `experiments/ergodicity.py` |
| Planar spiral on the Riemann sphere ℝ̂² ≅ S² | `model/planar.py` | `experiments/ergodicity_2d.py` |
| Planar spiral with diffusion and Gaussian reset | `model/planar_diffusion.py` | `experiments/planar_diffusion.py` |
| Diffusion in ln α and Schrödinger form | `model/log_diffusion.py`, `solvers/schroedinger.py` | `experiments/schroedinger.py` |
| Yosida approximation exp(−tH_ν), 1D and planar | `solvers/yosida.py`, `solvers/yosida_planar.py` | `experiments/yosida.py`, `experiments/yosida_planar.py` |
| Damped quantum oscillator with reset (Lindblad) | `model/quantum.py`, `solvers/lindblad.py` | `experiments/quantum.py` |
| Proton in a double well | `model/proton.py`, `solvers/proton.py` | `experiments/proton.py` |
| Comparison with ALICE proton spectra (μ∞ for `sign = +1`) | `analysis/spectra.py` | `experiments/validation_cern_protons.py` |
| Affine drift (Tsallis) and Markov-modulated rates | `model/tsallis.py` | `experiments/tsallis_modulated.py`, `experiments/tsallis_sphere_3d.py` |

All paths are relative to `src/dcflow/` and the project root, respectively.

## Installation

Requires Python ≥ 3.10.

```bash
git clone https://github.com/vndz2rjydk-lab/dcflow_public.git
cd dcflow_public
pip install -e ".[dev]"                 # numpy, scipy, numba, matplotlib, pytest
pip install -e ".[interactive,docs]"    # optional: plotly views, documentation
```

Alternatively with conda: `conda env create -f environment.yml && conda activate pde`, then
`pip install -e ".[dev]"`.

## Usage

```bash
pytest -q                                # tests
python experiments/ergodicity.py         # acceptance criteria 1–4 → results/
```

All experiments are run **from the project root** and write to `results/`. Random numbers come from
fixed seeds and are reproducible per trajectory, so results do not depend on the number of worker
processes.

Minimal example:

```python
import numpy as np
from dcflow.model.generators import DriftResetGenerator, stationary_measure, stationary_mean
from dcflow.model.measures import DiracMeasure
from dcflow.solvers.semigroup import SemiGroupEvolution
from dcflow.solvers.trajectories import PDMPSimulator
from dcflow.analysis.observables import Observables

g = DriftResetGenerator(k=1.0, lam=0.5, alpha0=1.0)
mu0 = DiracMeasure(np.array([1.0]), np.array([1.0]))          # δ_{α0}

# Euler view: measure at time t and distance to μ∞
mu_t = SemiGroupEvolution(g, n_nodes=256).evolve(mu0, t=5.0)
print(Observables().wasserstein1(mu_t, stationary_measure(g)))

# Lagrange view: ensemble mean against the exact value α0 λ/(λ+k)
paths = PDMPSimulator(g, seed=0).ensemble_paths(1.0, [0.0, 20.0], n_traj=10_000)
print(paths[:, -1].mean(), stationary_mean(g))
```

## Documentation

The documentation (theory, architecture, experiments, tests and an API reference generated from the
docstrings) is built with MkDocs:

```bash
pip install -e ".[docs]"
mkdocs serve     # live preview at http://127.0.0.1:8000
```

## Project layout

```text
src/dcflow/
├── model/       data types, generators, exact references (imports nothing outside model/)
├── solvers/     solvers and trajectory simulators (import only model/)
├── analysis/    observables, MMD, W₁, ergodicity statistics (never import solvers)
└── viz/         plotting helpers
experiments/     scripts that combine everything → results/
tests/           pytest
docs/            MkDocs documentation
```

## Contact

Dr. Bruns, [vndz2rjydk@icloud.com](mailto:vndz2rjydk@icloud.com).
Questions, comments and ideas for applications are welcome.

## Citation

If you use this software, please cite it via its DOI
[10.5281/zenodo.25574347](https://doi.org/10.5281/zenodo.25574347) (archived on Zenodo). GitHub also
shows a "Cite this repository" button based on [`CITATION.cff`](CITATION.cff).

## License

[MIT](LICENSE) © 2026 Dr. Bruns
