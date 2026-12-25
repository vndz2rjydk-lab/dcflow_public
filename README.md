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

## Comparison with measured data: ALICE proton spectra

The stationary measure of the `sign = +1` variant is a power law, dN/dp ∝ p^(−(λ/k + 1)). We compared
it with the published proton + antiproton transverse-momentum spectra from ALICE in proton–proton
collisions at √s = 13 TeV, in ten event-multiplicity classes
([HEPData ins1784041](https://www.hepdata.net/record/ins1784041), tables 5 and 6).

**Main outcomes**

| Question | Result |
|---|---|
| Does μ∞ describe the full p_T range (0.3–20 GeV)? | **No.** χ²/ndf ≈ 3500–4500 / 42 in every class; a Tsallis form fits (χ²/ndf ≈ 9–32 / 41). |
| Does μ∞ describe the high-p_T tail? | **Yes, for p_T ≳ 4 GeV**, in all ten classes, also with strict error assumptions (p ≥ 0.6). |
| Is λ/k the same in all multiplicity classes? | **Yes, above 4 GeV:** λ/k = **4.42 ± 0.02 (stat.) ± 0.03 (threshold) ± ~0.1 (correlated syst.)**, constancy χ² = 6.2/9 (p = 0.72). Between 3 and 4 GeV it is not (χ² = 63.5/9): high-multiplicity events still curve there. |
| What does multiplicity change? | Only where the power law begins: from 2.4 GeV in the lowest class to 3.2 GeV in the two highest (strict errors). Just above that onset the fitted index is still slightly biased; it agrees across classes from 4 GeV on. |
| Power law or Tsallis in the tail? | Indistinguishable (ΔAIC ≲ 2); Tsallis tends to a power law there. |

In short: dN/dp_T ∝ p_T^(−5.4) for p_T ≳ 4 GeV, with one common index in all multiplicity classes.

**Limits.** This tests only the shape of a single snapshot distribution. Only the ratio λ/k is
observable, not k or λ separately, and nothing about the dynamics (ergodicity, coherence,
relaxation). A universal power-law tail is also expected from hard QCD scattering, so the data are
consistent with the model but do not single it out. The value differs from cosmic rays (λ/k ≈ 1.7).

Code: `src/dcflow/analysis/spectra.py`, `experiments/validation_cern_protons.py`,
`tests/test_spectra.py`. Full results, error treatment and reproduction steps (in German):
[`docs/validation.md`](docs/validation.md).

```bash
pip install -e ".[validation]"   # PyYAML for the HEPData reader
python experiments/validation_cern_protons.py \
    --table data/validation/cern/HEPData-ins1784041-v1/Table_5.yaml \
            data/validation/cern/HEPData-ins1784041-v1/Table_6.yaml \
    --column all --syst-label "unc. syst." --ptmin 4
```

The HEPData tables must be downloaded separately (YAML format) into `data/validation/cern/`.

## From Pareto to Tsallis: affine drift and time-varying rates

The clean model fails over the full p_T range, so we derived a less idealized model from it without leaving
the measure-space / Dirac-comb / Duhamel construction (derivation in German: [`docs/tsallis.md`](docs/tsallis.md)).

1. **Affine drift** v = k(α + c), a Fermi term plus a constant acceleration. Under α ↦ α + c this is conjugate to
   the Pareto model, so every exact reference and every Dirac comb carries over. The stationary measure is exactly a
   **q-exponential (Tsallis)** distribution, P(E > e) = (1 + e/s)^(−r) with r = λ/k, s = α₀ + c, q = (r+2)/(r+1).
   The constant c produces the knee.
2. **Rates that change in time:** (k_j, λ_j) switch with a Markov environment (generator Q). μ∞ is still exact,
   P(α > a) = π exp(B ln((a+c)/s)) 1 with B = (Q − Λ)K⁻¹, and the tail index is r_eff = −max Re spec B. Slow switching
   gives superstatistics (a mixture of Tsallis laws), fast switching gives one averaged index. The exact PDMP
   simulator handles the switching environment without a time step.

The observable is E = m_T − m (reset to 0), so dN/dp_T = ρ∞(E) p_T/m_T. Fitted to the same ALICE tables in the full
range 0.3–20 GeV, with the 2-parameter affine model (M1), the 5-parameter two-regime model (M2) and the usual
Lévy-Tsallis form as a reference:

| Question | Result |
|---|---|
| Full range, χ² summed over the ten classes | full syst. (ρ = 0.5): M1 313/409, Tsallis 267/409, **M2 99/379**. Strict errors (unc. syst.): M1 1317/409, Tsallis 1158/409, M2 657/379. M1 and Tsallis are rejected with strict errors; M2 is much better (ΔAIC up to −108 per class) but not perfect. |
| Where do M1/Tsallis fail? | At high multiplicity above ~7 GeV they fall too steeply. A rare hard regime in M2 (0.1–0.9 % of the time) fixes this. |
| Local index at 10 GeV, r_loc = −d ln(dN/dp_T)/d ln p_T − 1 | M1/Tsallis 5–6.8, **M2 3.9–4.5**, close to λ/k = 4.42 from the pure power-law fit above 4 GeV. |
| Robust trends from the highest to the lowest multiplicity class (both error assumptions) | temperature of the soft regime T_s 0.60 → 0.18 GeV, its index r_s 24 → 5.3, hard fraction π_h 0.9 % → 0.1 %. |
| Is the hard regime's index universal, and is it 4.42? | One common r_h for all classes is compatible (universality Δχ² ≈ 0–2 / 9), but r_h itself is **not determined**, only bounded from above (≲ 2.2 strict, ≲ 3.5 full syst.). With switching rates s/k ~ 1 the asymptotic index is r_eff, not r_h, so "r_h = 4.42?" is ill-posed with data up to 20 GeV. |

**Limits.** M2 is phenomenological: the hard regime plays the role usually given to hard QCD scattering, and the fit
constrains only ratios to k. Asymptotic indices need data above 20 GeV. Detailed runs and tables: `docs/tsallis.md` §6.

Code: `src/dcflow/model/tsallis.py`, `ModulatedPDMPSimulator` in `src/dcflow/solvers/trajectories.py`,
`experiments/tsallis_modulated.py`, `tests/test_tsallis.py`.

```bash
T5=data/validation/cern/HEPData-ins1784041-v1/Table_5.yaml
T6=data/validation/cern/HEPData-ins1784041-v1/Table_6.yaml
python experiments/tsallis_modulated.py --table $T5 $T6 --syst-label "full syst." --syst-corr 0.5 \
    --skip-synthetic --suffix _full
```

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
