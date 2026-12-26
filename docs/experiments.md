# Experiments

All scripts live in `experiments/` and are run **from the project root**
(they write to `results/`, which must exist). Every script has a function `main(...)`
with keyword parameters; the defaults are listed below. Other values via Python:

```python
import sys; sys.path.insert(0, "experiments")
import ergodicity
ergodicity.main(lam=1.0, n_ens=5_000)
```

!!! note "Language of the output"
    Console output, summary files, figure labels and the labels of the interactive views are in German
    (e.g. `OK` / `AUFFÄLLIG` = "anomalous", „Beispielbahn" = sample path). This page describes them in English.

!!! info "Overview"
    | Script | Question | Output in `results/` |
    |---|---|---|
    | [`ergodicity.py`](#ergodicitypy) | Acceptance criteria 1–4 in 1D | `ergodicity.png`, `ergodicity_summary.txt` |
    | [`ergodicity_2d.py`](#ergodicity_2dpy) | Criteria 1–4 in 2D on \(S^2\) | `ergodicity_2d.png`, `stationary_2d_3d.png`, `stationary_2d_sphere_{stable,unstable}.png`, `stationary_2d_sphere.html`, `ergodicity_2d_summary.txt` |
    | [`planar_diffusion.py`](#planar_diffusionpy) | 2D spiral with diffusion, criteria B1–B8 | `planar_diffusion.png`, `planar_diffusion_summary.txt` |
    | [`planar_diffusion_sphere_3d.py`](#planar_diffusion_sphere_3dpy) | 2D spiral with diffusion on \(S^2\), interactive | `planar_diffusion_sphere_3d.html` |
    | [`schroedinger.py`](#schroedingerpy) | Diffusion in \(\ln\alpha\) and Schrödinger form, criteria A1–A8 | `schroedinger.png`, `schroedinger_summary.txt` |
    | [`plot_schroedinger_3d.py`](#plot_schroedinger_3dpy) | Density \(p(x,t)\) and \(\psi(x,t)\) as 3D surfaces | `schroedinger_3d.png`, `schroedinger_3d.html` |
    | [`yosida.py`](#yosidapy) | Yosida approximation \(e^{-tH_\nu}\) on \([0,\infty]\), criteria Y1–Y8 | `yosida.png`, `yosida_summary.txt` |
    | [`yosida_planar.py`](#yosida_planarpy) | Yosida approximation of the 2D spiral with diffusion, criteria Z1–Z8 | `yosida_planar.png`, `yosida_planar_summary.txt` (partial results in `data/yosida_planar/`) |
    | [`yosida_planar_sphere_3d.py`](#yosida_planar_sphere_3dpy) | Time evolution \(e^{-tH_\nu}\) on \(S^2\), interactive | `yosida_planar_sphere_3d.html` |
    | `hamilton_illustration.py` | Illustration of \(H\) and \(H_\nu\) for the 2D spiral: path, random clock, \(E[z_t]\), spectrum | `hamilton_illustration.png` |
    | [`quantum.py`](#quantumpy) | Quantum model, criteria Q1–Q8 | `quantum.png`, `quantum_wigner.png`, `quantum_summary.txt` |
    | [`quantum_wigner_3d.py`](#quantum_wigner_3dpy) | Time evolution of the Wigner function, interactive | `quantum_wigner_3d.html` |
    | [`proton.py`](#protonpy) | Proton in a double well, criteria P1–P8 | `proton.png`, `proton_wigner.png`, `proton_summary.txt` |
    | [`proton_wigner_3d.py`](#proton_wigner_3dpy) | Wigner function of the proton, interactive | `proton_wigner_3d.html` |
    | [`stationary.py`](#stationarypy) | Shape of \(\mu_\infty\) | `stationary.png` |
    | [`run.py`](#runpy) | Relaxation \(\mu_t\to\mu_\infty\) in MMD and \(W_1\) | `relaxation.png` |
    | [`weak_convergence.py`](#weak_convergencepy) | \(\lvert\mu_t(f)-\mu_\infty(f)\rvert\) against \(2\lVert f\rVert e^{-\lambda t}\) | `weak_convergence.png` |
    | [`plot_weak_star.py`](#plot_weak_starpy) | Weak* convergence on \(\hat{\mathbb R}\cong S^1\) | `weak_star_circle_plus.png`, `weak_star_circle_minus.png` |
    | [`plot_circle.py`](#plot_circlepy) | One atom moves to \(\infty\) (sign = +1) | `circle.png` |
    | [`validation_cern_protons.py`](#validation_cern_protonspy) | Ensemble comparison of \(\mu_\infty\) (Pareto) with proton \(p_T\) spectra (HEPData/CERN) | `validation_cern_protons.png`, `validation_cern_protons_summary.txt` |
    | [`tsallis_modulated.py`](#tsallis_modulatedpy) | Tsallis from the Pareto model: affine drift and switching rates, fits to the full ALICE spectra | `tsallis_modulated{suffix}.png`, `tsallis_modulated_summary{suffix}.txt` |
    | [`tsallis_sphere_3d.py`](#tsallis_sphere_3dpy) | Measure evolution of the fitted Tsallis models on \(S^2\) (\(p_T\) plane), interactive | `tsallis_sphere_3d.html`, `tsallis_sphere_3d_summary.txt` |

Common model parameters: `k` (drift rate, default 1.0), `lam` (reset rate λ, 0.5), `alpha0` (reset point, 1.0).

---

## `ergodicity.py`

Acceptance criteria 1–4 for the 1D model (`sign = −1`). Each criterion ends in the summary
with `OK` or `AUFFÄLLIG` (anomalous; threshold \(\lvert z\rvert<3\)).

| Parameter | Default | Meaning |
|---|---|---|
| `seed` | 0 | root seed of the `PDMPSimulator` |
| `n_workers` | `None` (= number of CPUs) | processes for ensembles |
| `n_ens` | 20 000 | trajectories for the ensemble mean and the coupling |
| `t_ens` | 20.0 | final time for the ensemble mean |
| `n_birk` | 64 | independent trajectories for time averages |
| `T_birk` | 20 000 | maximum averaging time \(T\) (exact time integrals) |
| `n_acf` | 32 | trajectories for ACF, spectrum, occupation measure |
| `T_acf` | 4 000 | length of these trajectories |
| `dt` | 0.02 | sampling step |
| `burn` | 40.0 | discarded initial part (burn-in) |

| Criterion | Procedure | API used |
|---|---|---|
| 1 Ensemble mean | \(E[\alpha_t]\) from `n_ens` paths against the exact curve and the Dirac-comb quadrature | `PDMPSimulator.ensemble_paths`, `SemiGroupEvolution.evolve`, `ensemble_mean`, `z_score`, `stationary_mean` |
| 2 Mass | \(M(t)\) for \(M_0\in\{0.3, 1, 2\}\) against \(1+(M_0-1)e^{-\lambda t}\) | `SemiGroupEvolution.evolve`, `DiracMeasure.mass` |
| 3 Birkhoff | time averages (moments 1 and 2) against exact and ensemble; batch means of one path; \(W_1\)(occupation measure, \(\mu_\infty\)) with log-log slope (target −0.5) | `ensemble_time_integrals`, `birkhoff_average`, `batch_means`, `occupation_measure`, `w1_to_cdf`, `stationary_cdf`, `stationary_moment` |
| 4a Temporal coherence | ACF, decay rate, \(\tau_\mathrm{int}\), spectrum against Lorentzian | `autocorrelation`, `integrated_autocorrelation_time`, `power_spectrum`, `stationary_autocorrelation` |
| 4b Coupling | start \(\alpha_0\) against \(0.05\alpha_0\) with the same indices | `coupling_statistics` |

Helper function `style(ax, title)`: uniform axis layout (duplicated in several scripts).

---

## `ergodicity_2d.py`

Criteria 1–4 for the spiral \(A = -kI + \omega J\) on \(\hat{\mathbb R}^2\cong S^2\).
Additional parameters: `omega` (3.0), `x0` (`(1.0, 0.0)`); the rest as above.
The second starting point for the coupling is fixed at `(-0.3, 0.4)`.

Differences from 1D:

- Criterion 3 in measure space with MMD instead of \(W_1\): `SphereRFF(sigma=0.3, n_features=512)`,
  reference `stationary_measure(g, n=400)`, curves via `SphereRFF.occupation_mmd` (parallel over a process pool).
- Criterion 4: damped oscillation instead of an exponential; spectrum with a peak at \(\omega/2\pi\).
- Second figure `stationary_2d_3d.png` (function `plot_stationary_3d`): kernel embedding of
  \(\mu_\infty\) in \(\mathbb R^2\), \(\mu_\infty\) on \(S^2\) for \(s=-1\) and \(s=+1\), one trajectory with time as height.
- Single images (function `plot_sphere_hires`, 300 dpi): `stationary_2d_sphere_stable.png` (\(s=-1\))
  and `stationary_2d_sphere_unstable.png` (\(s=+1\)). Graticule in coordinates of \(\mathbb R^2\)
  (circles \(|x| = 0.25, 0.5, 1, 2, 4\), meridians \(\arg x\) every 30°), kernel embedding in an
  accent ramp (PowerNorm, \(\gamma = 0.5\)), support and reset point; back side hidden.
- Interactive view `stationary_2d_sphere.html` (function `plot_sphere_interactive`, needs
  `plotly`, otherwise skipped): the same picture, rotatable in the browser (drag with mouse/touchpad,
  scroll/pinch zooms; arrow keys rotate, Shift for fine steps, `+`/`−` zoom, `0` resets).
  Buttons switch between \(s=-1\) and \(s=+1\). plotly.js is embedded, so the file works offline.
  Only this view, without the study: `python experiments/ergodicity_2d.py --html`.

Local helpers: `mean_of(mu)` (mean of a 2D measure), `gauss_embedding(points, atoms, w, h)`
(Gaussian kernel sum, in blocks), `sphere_panel(ax, mu, title, elev)`.

---

## `planar_diffusion.py`

[2D spiral with diffusion](theory.md#planar-diffusion) and reset: simulation against the Gaussian comb, ergodicity,
the limit \(D\to0\) and comparison with the quantum model.

| Parameter | Default | Meaning |
|---|---|---|
| `k`, `omega`, `lam`, `x0` | 1.0, 3.0, 0.5, (1.0, 0.0) | as in `ergodicity_2d.py` |
| `D` | 0.05 | diffusion constant per axis |
| `seed`, `n_workers` | 0, `None` (= number of CPUs) | as above |
| `n_ens`, `t_ens` | 20 000, 20.0 | ensemble; `n_ens` also for B5 |
| `n_birk`, `T_birk`, `dt` | 64, 2 000, 0.02 | paths for B3 and B4, sampling step |
| `burn` | 40.0 | discarded initial part for B4 |
| `n_mmd` | 16 | paths for the MMD of the occupation measures |

| Criterion | Threshold |
|---|---|
| B1 Ensemble mean of \(x_1,x_2,\lvert x\rvert^2\) | \(\lvert z\rvert<3\) |
| B2 Gaussian comb: mass; mean and covariance | 1e−12; 1e−8 |
| B3 Time averages against exact and ensemble; MMD(occupation measure, \(\mu_\infty\)) | \(\lvert z\rvert<3\); slope \(-0.5\pm0.1\) |
| B4 Rate \(\lambda+k\) and frequency \(\omega\) of the autocorrelation | \(\lvert z\rvert<3\) |
| B5 Coupling: \(P(\text{not merged})\); distance until the reset | \(\lvert z\rvert<3\); rel. 1e−9 |
| B6 \(D=k/4\), \(v_0=\tfrac14\) against the Wigner function from `LindbladSolver` | 1e−8 |
| B7 MMD(\(\mu_D,\mu_0\)) for \(D\to0\) | slope \(1\pm0.1\) |
| B8 Simulation against the Gaussian comb at \(t=1\) | slope \(-0.5\pm0.1\) |

The MMD here uses a Gaussian kernel on \(\mathbb R^2\) (`PlanarRFF`), not the one on \(S^2\): the embedding of a
Gaussian comb is then its characteristic function and is exact. The figure shows \(\mu_\infty\) for \(D/10\), \(D\) and the
quantum case, plus B3, B4 and B7.

---

## `planar_diffusion_sphere_3d.py`

Interactive view of \(\mu_t\) on the Riemann sphere (0 = south pole, \(\infty\) = north pole) for the
[2D spiral with diffusion](theory.md#planar-diffusion), starting at \(x_0\) and relaxing to \(\mu_\infty\).
Needs `plotly`; the HTML file works offline.

- Buttons: \(D=0\), 0.005, 0.05 (`Ds`) and the quantum case \(D=k/4\), \(v_0=\tfrac14\); drift toward 0 (\(s=-1\))
  or toward \(\infty\) (\(s=+1\)).
- Time slider and start/pause (space bar), \(t\in[0,12]\); the last step is \(t=\infty\).
- "Relief" raises the surface in proportion to the color value; "Beispielbahn" (sample path) shows a simulated path up to time \(t\)
  (gaps at the resets; the same reset times for all cases).
- Color: kernel embedding \(m_t\) as in `stationary_2d_sphere.html` (\(h=0.06\)), normalized to its maximum at each time.
  Displayed are \(\max m_t\), MMD(\(\mu_t,\mu_\infty\)) in this kernel and the fraction \(e^{-\lambda t}\) without a reset.
- Checks before writing: total mass (5e−3) and \(m_\infty\) against a direct kernel sum over the quantile comb
  (\(D=0\)) or 20 000 simulated paths (\(D>0\)), 2e−2. If violated, the script stops.

---

## `schroedinger.py`

1D model with diffusion \(D\) in \(x=\ln\alpha\), computed via the
[Schrödinger form](theory.md#schroedinger) and as a simulation. The script checks criteria A1–A8 and
studies the convergence rates per distance (F1), the limit \(D\to0\) (F2) and the limits of
Birkhoff and the CLT (F3). Plan and derivations: `schroedinger.txt`.

| Parameter | Default | Meaning |
|---|---|---|
| `k`, `lam`, `alpha0` | 1.0, 0.5, 1.0 | as in the 1D model |
| `D` | 0.1 | diffusion constant in \(\ln\alpha\) |
| `seed`, `n_workers` | 0, `None` (= number of CPUs) | as above |
| `n_ens`, `t_ens` | 20 000, 30.0 | ensemble for A1; `n_ens` also for A5 |
| `n_birk`, `T_birk` | 64, 4 000 | time averages (A3 and the scan in \(D\)) |
| `dt` | 0.02 | step of the trapezoidal rule and of the autocorrelation |
| `n_acf`, `T_acf`, `burn` | 128, 2 000, 40.0 | autocorrelation (A4) |
| `h` | 0.02 | grid spacing of the solver, \(h\ll D/k\) |
| `t_rate` | 25.0 | final time for fitting the rates (F1) |
| `D_scan` | (0.1, 1.0, 2.0) | one value from each of the three ranges of F3 |

| Criterion | Procedure | Threshold |
|---|---|---|
| A1 Ensemble mean | \(\alpha\) and \(\ln\alpha\) against exact | \(\lvert z\rvert<3\) |
| A2 Mass | \(M(t)\) in the solver with \(M_0=1\) up to \(t=60/\lambda\); also \(p_\infty\) against exact | \(\lvert M-1\rvert<10^{-3}\) |
| A3 Birkhoff | time averages of \(\alpha\) and \(\ln\alpha\) against exact and ensemble; trapezoidal error in `dt` reported | \(\lvert z\rvert<3\) |
| A4 Autocorrelation | rates against \(\lambda+k-D\) (\(\alpha\)) and \(\lambda\) (\(\ln\alpha\)), errors over 16 independent groups | \(\lvert z\rvert<3\) |
| A5 Coupling | start \(\alpha_0\) against \(0.05\,\alpha_0\): \(P(\text{not merged})\) against \(e^{-\lambda t}\) at five fixed times | \(\lvert z\rvert<3\) |
| A6 Spectrum | five smallest eigenvalues in the box and in the oscillator | rel. \(10^{-4}\), order \(2\pm0.1\) in \(h\) |
| A7 Limit \(D\to0\) | \(W_1(\mu_D,\mu_0)\) in \(x\), closed formula | slope \(1\pm0.05\) |
| A8 Simulation against solver | \(W_1\) at \(t=5\) for \(N=256, 1024, 4096\), 16 samples each | slope \(-0.5\pm0.1\) |

F1 and the scan in \(D\) have no threshold; they are only reported.

**Results** with the default values (run of 2026-12-19, all eight criteria `OK`):

| Quantity | Measured | Exact |
|---|---|---|
| A1 \(E[\alpha]\) | 0.3577 ± 0.0024 | 0.3571 |
| A1 \(E[\ln\alpha]\) | −2.011 ± 0.015 | −2 |
| A2 \(\max\lvert M-1\rvert\) | 6.2e−7 | 0 |
| A3 time average of \(\alpha\) | 0.3563 ± 0.0008 | 0.3571 |
| A4 rate of \(\alpha\) | 1.395 ± 0.007 | 1.4 |
| A4 rate of \(\ln\alpha\) | 0.508 ± 0.013 | 0.5 |
| A6 max. rel. error (box, oscillator) | 4.3e−5, 2.8e−5 | 0 |
| A7 slope | 0.999 | 1 |
| A8 slope | −0.42 | −0.5 |

| F1: distance | Rate estimated | Rate exact | Power of \(t\) (target) |
|---|---|---|---|
| Total variation | 0.5011 | 0.5 | −0.46 (−0.5) |
| \(W_1\) in \(\alpha\) | 1.4012 | 1.4 | – |
| \(W_1\) in \(\ln\alpha\) | 0.5000 | 0.5 | – |
| \(\lVert\psi\rVert\) | 3.0021 | 3.0 | −0.25 (−0.25) |
| pointwise at \(x_0\) | 3.0021 | 3.0 | −0.50 (−0.5) |

| F3: \(D\) | Time average of \(\alpha\), median (10–90 %) | \(E_\infty[\alpha]\) | Range |
|---|---|---|---|
| 0.1 | 0.357 (0.347 to 0.365) | 0.357 | finite variance |
| 1 | 0.934 (0.815 to 1.16) | 1.000 | finite mean, infinite variance |
| 2 | 7.4 (3.79 to 37.8) | ∞ | no finite mean |

So the distances decay at clearly different rates, although the process is the same. At \(D=1\) the
time average scatters strongly and the median is still below the limit; \(\ln\alpha\) stays unremarkable in all three cases
(\(\lvert z\rvert\le1.03\)).

**Figure `schroedinger.png`:** stationary density with boundary layer, three rates, limit \(D\to0\),
autocorrelation, coupling, Birkhoff averages for the scan in \(D\).

API used: `LogDiffusionResetGenerator` and the references `*_ld`, `SchroedingerSolver`,
`LogDiffusionSimulator`, `wasserstein1_direct` (\(W_1\) directly in \(\alpha\) or \(x\), not in \(\arctan\alpha\)).
Local helpers: `fit_rate` (rate, optionally with a power of \(t\)), `acf_rate`, `spectrum_errors`.

!!! warning "Small or large D"
    The solver needs \(\lvert\mu\rvert h/2D\le1\), and for the \(\psi\) form additionally \(\max\lvert\Phi\rvert\le300\); otherwise it stops
    with a `ValueError`. `main` needs \(4D<\lambda+2k\), because A3 and A4 use the variance of \(\alpha\). Larger
    values belong in `D_scan`.

---

## `plot_schroedinger_3d.py`

3D view of the same solution over \((x,t)\) starting from \(\delta_{\alpha_0}\): on the left the density \(p(x,t)\), on the right the
[Schrödinger form](theory.md#schroedinger) \(\psi=e^{-\Phi}p\). \(p\) moves to the left with the drift, \(\psi\) stays
symmetric about \(x_0\), because the drift is contained only in \(\Phi\) and in the constant potential.

| Parameter | Default | Meaning |
|---|---|---|
| `k`, `lam`, `alpha0`, `D` | 1.0, 0.5, 1.0, 0.1 | model |
| `t_min` | 0.2 | first time shown (at \(t=0\) the solution is a Dirac measure) |
| `t_p`, `t_psi` | 8.0, 2.0 | final time for \(p\) and \(\psi\) |
| `h`, `n_t` | 0.02, 120 | grid spacing, number of times |

- Dashed: stationary profile. Line on the floor (left only): drift \(x_0-kt\).
- Both surfaces are computed separately. The script reports the largest deviation of \(p\) from the
  Duhamel formula and of \(\psi\) from \(e^{-\Phi}p\).
- `schroedinger_3d.html` is rotatable and works offline (needs `plotly` to be generated, otherwise skipped).

---

## `yosida.py`

Deterministic computation for the [model in \(x=\ln\alpha\)](theory.md#schroedinger), now with the reset in the operator
and with the points \(\alpha=0\) and \(\alpha=\infty\) as states of their own. On \(C([0,\infty])\)

\[
H=-D\,\partial_x^2-\mu\,\partial_x+\lambda(I-\rho_0),\quad (\rho_0f)(x)=f(x_0),\qquad
H_\nu=\nu H(\nu+H)^{-1}=\nu-\nu^2(\nu+H)^{-1}.
\]

Measures evolve with the transpose, \(v_t=e^{-tH_\nu^{T}}v_0\). \(\nu\) is the Yosida parameter, \(\lambda\) the reset rate.

- \(e^{-tH_\nu}=\sum_n e^{-\nu t}\frac{(\nu t)^n}{n!}\bigl[\nu(\nu+H)^{-1}\bigr]^n\) is a Poisson mixture of
  transition matrices: mass and positivity hold for every \(\nu\).
- \(H_\nu\) and \(H\) have the same \(\mu_\infty\). Eigenvalues turn into \(\nu E/(\nu+E)\), so the rate becomes
  \(\lambda_\nu=\nu\lambda/(\nu+\lambda)\).
- \(\delta_0\) and \(\delta_\infty\) do not move without a reset. Therefore \(\lambda\) itself is an eigenvalue, and
  \(\lVert\mu_t-\mu'_t\rVert=2e^{-\lambda t}\) holds with equality for these starts.
- \(\nu(\nu+H)^{-1}\) is the Abel mean \(\int_0^\infty\nu e^{-\nu t}e^{-tH}dt\). For \(\nu\to0\) it tends to \(\mu_\infty\).
  This is the deterministic version of ergodicity.
- On the grid, \(H\) is already bounded and \(e^{-tH}\) can be computed directly. Here the Yosida approximation is
  the object of study, not a necessary computational step.

| Parameter | Default | Meaning |
|---|---|---|
| `k`, `lam`, `alpha0`, `D` | 1.0, 0.5, 1.0, 0.1 | model, \(D=\sigma^2/2\) |
| `sign` | +1 | Pareto drift toward \(\infty\); −1 is the drift toward 0 |
| `N`, `L_short`, `L_long` | 10 000, 6.0, 44.0 | states, box against and along the drift direction |
| `t`, `nus` | 4.0, (32, 128, 512, 2048) | time and Yosida parameters for Y3 |
| `seed`, `n_workers`, `n_ens` | 0, `None`, 65 536 | only for the simulation (Y7 and figure) |

| Criterion | Threshold |
|---|---|
| Y1 Mass and positivity, \(e^{-tH_\nu}\) and Euler up to \(t=60/\lambda\) | 1e−8; −1e−12 |
| Y2 \(\mu_\infty\): both exponents; density, \(v_0\), \(v_\infty\); invariance under \(e^{-tH_\nu}\) | rel. 1e−3; 1e−2; 1e−9 |
| Y3 Error in \(\nu\) (TV and \(W_1\)); ratio Yosida to backward Euler | slope \(-1\pm0.1\); \(2\pm0.1\) |
| Y4 Eigenvalues of \(H\) and \(H_\nu\); comparison with the continuum | 1e−6; rel. 1e−3 |
| Y5 TV for \(\delta_\infty\) against \(\delta_0\); two Dirac starts against exact | rel. 1e−8; 1e−2 |
| Y6 Abel mean for \(\nu\to0\), bound \(2\nu/(\nu+\lambda)\) | slope \(1\pm0.01\) |
| Y7 Simulation: \(E[\ln\alpha]\) and distribution function; \(W_1\) against \(N\) | \(\lvert z\rvert<3\); slope \(-0.5\pm0.1\) |
| Y8 \(E[\ln\alpha_t]\) with rate \(\lambda_\nu\) | rel. 1e−3 |

!!! warning "Limits"
    - \(v_0\) and \(v_\infty\) contain the mass that has left the box, not only mass exactly at \(0\) and \(\infty\).
    - Very small weights are accurate in relative terms only in `stationary_weights`. In `evolve_exact` the accuracy is ~1e−16 absolute.
    - \(H\) is not normal. Dense eigenvalue computations are reliable only in small boxes (condition number \(\sim e^{kL/2D}\)).

---

## `yosida_planar.py`

The same as [`yosida.py`](#yosidapy) for the [2D spiral with diffusion](theory.md#planar-diffusion) on
\(\hat{\mathbb R}^2\cong S^2\), with one state for \(\infty\) and reset into \(\mathcal N(x_0,v_0I)\), \(v_0>0\).

**Computational cost.** Drift and diffusion are rotationally symmetric, so the angular modes \(e^{im\theta}\) decouple. The reset couples them
only through the total mass, and that is known in advance for each resolvent step. One step is therefore a
tridiagonal system with \((M+1)J+1\) unknowns (about 97 500 by default), not a 2D factorization.

**Random clock.** \(e^{-tH_\nu}=E[e^{-\tau H}]\) with \(E\tau=t\) and \(\operatorname{Var}\tau=2t/\nu\); backward Euler has
\(\operatorname{Var}\tau=t/\nu\), hence half the error. For the spiral the clock mostly smears out the angle. The mean has the rate
\(\nu E/(\nu+E)\) with \(E=\lambda+k-i\omega\): Yosida changes the damping **and** the frequency.

**Partial results.** The computations run in parallel with progress bars. Each one is saved immediately to `data/yosida_planar/`
and loaded on the next run, also after an interruption. With other parameters or a changed solver it is recomputed,
and always with `--neu` ("new"). Old files are not deleted; the directory may be removed at any time.

| Parameter | Default | Meaning |
|---|---|---|
| `k`, `omega`, `lam`, `D`, `x0` | 1.0, 3.0, 0.5, 0.05, (1.0, 0.0) | as in `planar_diffusion.py` |
| `v0`, `other` | 0.01, (−0.3, 0.4) | variance at reset, center of the second starting packet |
| `J`, `M` | 1500, 64 | rings, highest angular mode (about \(6\lvert x_0\rvert/\sqrt{v_0}\) needed) |
| `t`, `nus` | 1.0, (32, 128, 512, 2048) | time and \(\nu\) for Z3 |
| `nus_low` | (0.5, 2, 16) | \(\nu\) for Z4 and Z5 |
| `n_ens`, `t_ens`, `seed`, `n_workers` | 20 000, 30.0, 0, `None` | simulation for Z7, processes |
| `R_tail`, `J_tail` | 1e6, 4000 | logarithmic grid for Z8 |

| Criterion | Threshold |
|---|---|
| Z1 Mass; negative mass from truncating the modes | 1e−8; 1e−6 |
| Z2 \(\mu_\infty\) against the Gaussian comb (TV), order in \(h\), moments; all starts at \(t=60/\lambda\) | 1e−3, \(2\pm0.2\), 1e−3; 1e−8 |
| Z3 Error in \(\nu\) against the Gaussian comb; Yosida to Euler | slope \(-1\pm0.1\); \(2\pm0.1\) |
| Z4 \(E[z_t]\), \(E\lvert z_t\rvert^2\) with \(\nu E/(\nu+E)\) | 1e−3 |
| Z5 TV of \(\delta_\infty\) against the reset packet: \(2e^{-\nu\lambda t/(\nu+\lambda)}\) | rel. 1e−6 |
| Z6 Abel mean for \(\nu\to0\) | slope \(1\pm0.01\) |
| Z7 Simulation: moments and radial distribution function | \(\lvert z\rvert<3\) |
| Z8 `sign = +1`: \(P(\lvert x\rvert>r)\sim r^{-\lambda/k}\), \(v_\infty\), extrapolated from `J_tail` and `2·J_tail` rings | rel. 1e−3; 5e−3 |

!!! warning "Limits"
    - \(v_0=0\) does not work: \(\mu_\infty\) is then unbounded at \(x_0\) and the mode series converges too slowly.
    - For `sign = +1` only the radial distribution is checked (\(m=0\)). On the logarithmic grid the scheme is only
      first order in \(r\); the spiral arms would be smeared far out. With the ring width \(\delta\) the exponent becomes
      \(\frac{\lambda}{k}\bigl(1-\delta(1+\frac{\lambda}{2k})\bigr)\), so Z8 extrapolates from two grids:
      \(P\approx P_{2J}^2/P_J\).

---

## `yosida_planar_sphere_3d.py`

Interactive view of the Yosida approximation on the Riemann sphere, built and operated like
[`planar_diffusion_sphere_3d.py`](#planar_diffusion_sphere_3dpy). Needs `plotly`; the HTML file works offline.

- Buttons: \(\nu=1,4,16,64\) (`nus`) and \(\nu\to\infty\), i.e. \(e^{-tH}\) as a Gaussian comb; drift toward 0 or toward \(\infty\).
- Start in the reset packet \(\mathcal N(x_0,v_0I)\), \(D=0.05\), \(v_0=0.01\).
- Additionally displayed: MMD to \(e^{-tH}\) at the same \(t\) and the random clock \(t\pm\sqrt{2t/\nu}\). The fraction without a reset is
  \(e^{-\nu\lambda t/(\nu+\lambda)}\).
- "Beispielbahn" (sample path): a path of \(e^{-tH}\) up to the clock time \(\tau(t)\); the particle sits at \(X_{\tau(t)}\) and jumps.
  Random stream of the clock: `spawn_key=(i, 5)`.
- Checks before writing: mass (5e−3), \(\mu_\infty\) from the resolvent against the Gaussian comb (rel. 3e−2), the distance to
  \(e^{-tH}\) decreases with \(\nu\). If violated, the script stops.
- Partial results in `data/yosida_planar/` (about 270 MB); `--neu` recomputes.
- **CI:** `.github/workflows/yosida_planar.yml` runs on every push to `main` that changes the model, the solvers or
  these scripts (or by hand via "Run workflow"): first `yosida_planar.py` (stops if a
  criterion Z1–Z8 is anomalous), then this view. HTML and summary are committed to
  `docs/interactive/`, only if something has changed. Partial results are kept in the Actions cache.
- **GitHub Pages:** `.github/workflows/pages.yml` runs only in the public repo `dcflow_public`. On a push to
  `main` that changes `docs/interactive/` or `pages/` (or by hand), it publishes the view together with the start page
  `pages/index.html`, without computing anything itself: <https://vndz2rjydk-lab.github.io/dcflow_public/>
  (view directly at `…/dcflow_public/yosida_planar_sphere_3d.html`). Once in `dcflow_public`:
  Settings → Pages → Source "GitHub Actions".

---

## `quantum.py`

Damped oscillator with reset (see [quantum model](theory.md#quantum-model)) for three
reset states: A coherent, B Fock \(\lvert1\rangle\), C even cat.

| Parameter | Default | Meaning |
|---|---|---|
| `k`, `omega`, `lam` | 1.0, 3.0, 0.5 | damping, rotation frequency, reset rate |
| `alpha0`, `alpha_cat` | 1.0, 2.0 | amplitude for A and C |
| `lam_wigner` | 4.0 | reset rate of the Wigner pictures (above the threshold \(2k\)) |
| `n_ens`, `t_ens` | 10 000, 20.0 | ensemble |
| `n_birk`, `T_birk` | 64, 5 000 | time averages |
| `seed`, `n_workers` | 0, `None` | as above; time averages use `seed + 1` |

| Criterion | Procedure | Threshold |
|---|---|---|
| Q1 Means | \(\langle a\rangle,\langle n\rangle,\langle\Pi\rangle\) from trajectories against exact | \(\lvert z\rvert<3\) |
| Q2 State | trace, positivity, Hermiticity up to \(t = 60/\lambda\) | 1e−10 |
| Q3 Birkhoff | time averages against exact and ensemble, errors over independent trajectories | \(\lvert z\rvert<3\) |
| Q4 Correlation | rate \(\lambda+k\), frequency \(\omega\) from the quantum regression | rel. 1e−6 |
| Q5 Classical link | \(\rho_t\) against the Dirac comb from `SemiGroupEvolution`; HS² against MMD² | 1e−8; 1e−10 |
| Q6 Spectrum | eigenvalues of \(L\) (\(N=8\)) | 1e−8 |
| Q7 Distances | trace distance for \(\Delta=6\), transition \(\lambda\to\lambda+k\); Husimi \(W_1\) against \(\lvert\Delta\rvert e^{-(\lambda+k)t}\) | rel. 1e−6; 1e−4 |
| Q8 Nonclassical | zero crossing of \(W_\infty(0)\) at \(\lambda=2k\), interference factor, cat against mixture | 1e−8 |

`plot_wigner` draws \(W_\infty\) for Fock reset, cat reset and the classical mixture.

---

## `quantum_wigner_3d.py`

Interactive 3D surface \(W_t(x,y)\) starting in the reset state, \(\rho_0=\lvert\varphi_0\rangle\langle\varphi_0\rvert\),
and relaxing to \(W_\infty\). Needs `plotly`; the HTML file works offline.
\(W\) is shown rather than \(\psi\), because \(\rho_t\) is in general mixed for \(t>0\).

- Buttons: reset state (cat, Fock \(\lvert1\rangle\), coherent) and reset rate (`lams`, default
  0.5 and 4.0, i.e. below and above the Fock threshold \(2k\)).
- Time slider and start/pause (space bar), \(t\in[0, 4]\), early times at finer resolution.
- Blue \(W>0\), orange \(W<0\). Below, the same values as a map, plus the classical path
  \(\alpha_0e^{(-k+i\omega)t}\) without reset.
- Displayed per time: \(\min W\), negativity \(\int\max(-W,0)\,dx\,dy\), parity \(\langle\Pi\rangle\).
- The script stops if \(\int W=1\), \(W(0)=\tfrac2\pi\langle\Pi\rangle\) or
  \(\lvert W\rvert\le\tfrac2\pi\) is violated.

---

## `proton.py`

[Proton in a double well](theory.md#proton-double-well) with reset into \(\lvert L\rangle\) (L) or
into the superposition (S); comparison with the classical mixture.

| Parameter | Default | Meaning |
|---|---|---|
| `barrier`, `a` | 250 meV, 0.35 Å | barrier, half the distance between the wells |
| `n_levels` | 12 | levels |
| `lam_rel`, `gamma_rel` | 0.3, 0.2 | \(\lambda/\Delta\), \(\gamma/\Delta\) |
| `phi` | \(\pi/2\) | phase of the superposition |
| `n_ens`, `n_birk`, `T_birk` | 10 000, 64, 5 000 | ensemble, time averages (\(T\) in \(1/\Delta\)) |

| Criterion | Threshold |
|---|---|
| P1 Grid convergence of the eigenvalues and of the splitting | rel. 1e−7 |
| P2 Trace, positivity, Hermiticity | 1e−10 |
| P3 Two-level solver against exact Bloch formulas | 1e−10 |
| P4 \(z_\infty(\varphi)\) against exact; mixture symmetric | 1e−10; 1e−8 |
| P5 Frequency from the spectrum (ends at \(\Gamma=2\Delta\)), correlation | 1e−7; 1e−10 |
| P6 Trajectories against solver | \(\lvert z\rvert<4\) (24 comparisons) |
| P7 Birkhoff against solver and ensemble | \(\lvert z\rvert<4\) (12 comparisons) |
| P8 Truncation \(N\) against \(N+4\) | 1e−2 |

---

## `proton_wigner_3d.py`

Interactive 3D surface \(W_t(x,p)\) of the proton starting in the reset state. Needs `plotly`; the
HTML file works offline.

- Buttons: reset state (superposition, \(\lvert L\rangle\), mixture), kick rate \(\gamma/\Delta\)
  (0, 0.2, 1) and reset rate \(\lambda/\Delta\) (0.1, 0.5).
- Time slider and start/pause (space bar), \(t\Delta\in[0, 20]\), above it \(P_R(t)\) with its stationary value.
- Blue \(W>0\), orange \(W<0\). Below, the same values as a map with the classical separatrix
  \(H=V_b\). On the back walls (scaled): position and momentum densities, \(V(x)\).
- Displayed per time: \(P_R\), coherence \(2\lvert\rho_{LR}\rvert\), purity, \(\min W\), negativity.
- The script stops if the normalization, the position density, \(\lvert W\rvert\le1/\pi\), the truncation
  (\(N\) against \(N+4\)) or the sum formed in the browser is outside the tolerance.

---

## `stationary.py`

Four panels on \(\mu_\infty\): density on log-log axes against histograms (ensemble and occupation measure),
distribution function together with \(W_1\), the Gauss–Laguerre comb itself, shape of \(\rho_\infty\) for
\(\lambda/k\in\{0.25,\dots,4\}\).
Parameters as above plus `T_path` (4 000) and `n_comb` (12, nodes of the comb shown).
Helpers: `log_hist`, `ecdf`.

---

## `run.py`

Relaxation from \(\delta_{\alpha_0}\) to \(\mu_\infty\): MMD and \(W_1\) (in \(z=\arctan\alpha\)) for
\(t\in[0.5, 15]\), with the bounds \(2e^{-\lambda t}\) and \(\alpha_0 e^{-\lambda t}\).
Parameters: `sign` (−1), `n_nodes` (1024). Additionally reports \(W_1\)(MC, quadrature) at \(t=5\).

---

## `weak_convergence.py`

\(\lvert\mu_t(f)-\mu_\infty(f)\rvert\) for \(f=\arctan\) and \(f=1/(1+\alpha)\): exact via `scipy.integrate.quad`
(`exact_mu_t`, `exact_mu_inf`) and from the Dirac simulation, against \(2\lVert f\rVert e^{-\lambda t}\).
Parameters: `sign`, `t_max` (12). Called for `sign = +1` and `−1`.

!!! warning "Output file"
    Both calls write to `results/weak_convergence.png`; the second one (`sign = −1`) overwrites the first.

---

## `plot_weak_star.py`

Weak* convergence \(\mu_t\to\mu_\infty\) on \(\hat{\mathbb R}\cong S^1\) (\(\theta = 2\arctan\alpha\)):
(a) atoms on a cylinder, (b) distribution functions against the exact \(F_\infty\) (`exact_cdf_inf`,
both signs), (c) pairings with \(f\in C_0(\mathbb R)\) and \(f\in C(\hat{\mathbb R})\),
(d) pure transport without reset: vague limit 0 versus weak limit \(\delta_\infty\).
Parameters: `sign` (+1), `t_max` (12), `n_snap` (7). Helpers: `bump`, `ramp`, `to_circle`, `cdf_on_circle`.

---

## `plot_circle.py`

Path of a single atom \(\alpha_0 e^{kt}\) on \(S^1\) with mass \(e^{-\lambda t}\) (only `sign = +1`).
Parameters: `t_max` (12).

---

## `validation_cern_protons.py`

!!! success "Results"
    Detailed analysis with all numbers: [Validation (ALICE protons)](validation.md).
    In short: from \(p_T \gtrsim 4\) GeV a common \(\lambda/k = 4.42 \pm 0.02 \pm 0.03\) in all ten
    multiplicity classes; rejected over the full range (see [`tsallis_modulated.py`](#tsallis_modulatedpy) for the full range).

Ensemble comparison (no ergodicity): the stationary measure of the `sign = +1` variant is the
Pareto distribution \(P(p>a)=(a/p_0)^{-r}\), \(r=\lambda/k\). With \(\alpha=p_0/p\) this is the
`sign = −1` model with \(\alpha_0=1\), so \(F_\infty(a)=a^r\) and
\(E_\infty[\alpha^q]=r/(r+q)\) from `model/generators.py` apply. Only \(r\) is observable (with truncation
also \(kt\)), not \(k\) and \(\lambda\) separately. Plan: `validation-chat.txt` (outside the repository), section 3.
Command line instead of `main(...)` parameters:

| Option | Default | Meaning |
|---|---|---|
| `--list YAML` | – | show the columns and qualifiers of a HEPData table |
| `--table YAML …` | – | HEPData table(s) (download "YAML") |
| `--column` | 0 | dependent variable, or `all` (all columns of all tables, with a universality test for \(r\)) |
| `--syst-label LABEL` | all | only these systematic errors (repeatable); ALICE: `"full syst."` |
| `--show` | 0 | which column is shown in the spectrum and pull plots |
| `--invariant` | off | values are \(\frac{1}{2\pi p_T}\frac{d^2N}{dp_T\,dy}\) (converted with the bin center) |
| `--ptmin`, `--ptmax` | 3, ∞ | tail range in GeV |
| `--syst-corr` | 0 | correlation \(\rho\) of the systematic errors (0 and ≈1 bracket the truth) |
| `--tracks FILE`, `--p0` | –, 3 | unbinned \(p_T\) values of individual tracks (without efficiency correction) |

| Part | Procedure | API used |
|---|---|---|
| A Model | PDMP ensemble `sign = +1`, \(T=40/\lambda\): Hill estimator, moments, KS/AD with bootstrap, \(W_1\) in \(\arctan\alpha\) against \(\mu_\infty\) – must pass | `PDMPSimulator.ensemble_paths`, `hill_estimate`, `hill_plot`, `pareto_gof`, `Observables.wasserstein1`, `stationary_measure` |
| A Control | Tsallis sample (\(n=7\), \(C=0.18\) GeV) – must fail (the Hill index drifts) | the same |
| B HEPData | χ² with covariance for Pareto (multistart), Pareto with truncation \(p_{\max}=p_0e^{kt}\), Tsallis; AIC on the same range; local index \(r(p_{T,\min})\); with `--column all`, universality of \(r\) and onset of the power law per column | `load_hepdata_table`, `invariant_to_dndpt`, `spectrum_covariance`, `fit_binned`, `*_shape`, `power_law_onset` |
| C Tracks | as A, for measured values | as A |

Data in `data/validation/cern/` (never commit):

| HEPData | Contents | Use |
|---|---|---|
| `ins1784041` (ALICE, pp 13 TeV) | Tables 5, 6: \(p+\bar p\), \(\frac{d^2N}{dy\,dp_T}\), 0.3–20 GeV, V0M classes I–X; errors `stat`, `full syst.`, `unc. syst.` (part of `full syst.`) | main data set: tail fit and universality of \(r\) |
| `ins1608166` (CMS, pp 13 TeV) | \(\pi, K, p\) via \(dE/dx\), 0.1–1.7 GeV, also multiplicity classes | full range only (no tail) |
| `ins1123117` (CMS, pp 0.9/2.76/7 TeV) | as above, older energies | full range only |

```bash
python experiments/validation_cern_protons.py \
    --table data/validation/cern/HEPData-ins1784041-v1/Table_5.yaml \
            data/validation/cern/HEPData-ins1784041-v1/Table_6.yaml \
    --column all --syst-label "full syst." --ptmin 3
```

---

## `tsallis_modulated.py`

Derivation and results: [Tsallis from the Pareto model](tsallis.md). Affine drift \(v = k(\alpha + c)\) (knee) and rates
\((k_j, \lambda_j)\) that switch with a Markov environment. Output `results/tsallis_modulated{suffix}.png` and
`results/tsallis_modulated_summary{suffix}.txt`.

| Option | Default | Meaning |
|---|---|---|
| `--table YAML …` | – | HEPData tables, all columns (ALICE tables 5, 6) |
| `--syst-label`, `--syst-corr` | all, 0 | as for `validation_cern_protons.py` |
| `--ptmin`, `--ptmax` | 0.3, ∞ | fit range in GeV (default: full range) |
| `--show` | 0 | column for the spectrum and pull plots |
| `--skip-synthetic` | off | skip part A |
| `--no-joint` | off | skip the common fit B3 |
| `--workers` | `os.cpu_count()` | processes for the fits (result independent of it) |
| `--rh-min`, `--rh-max` | 0.5, 7 | range of the profile \(\chi^2(r_h)\) (step 0.25) |
| `--suffix` | – | appended to the output files (e.g. `_full`), so that runs do not overwrite each other |

| Part | Procedure | API used |
|---|---|---|
| A1 affine | conjugation (comb = shifted Pareto comb), comb and Duhamel against exact, PDMP ensemble (KS) | `AffineDriftResetGenerator`, `shift_measure`, `stationary_measure`, `SemiGroupEvolution`, `PDMPSimulator` |
| A2 modulated | two regimes for \(\lambda\): ensemble against \(\pi e^{uB}\mathbf 1\) (KS), comb against moments, slow/fast limits | `ModulatedAffineGenerator`, `ModulatedPDMPSimulator`, `stationary_measure_modulated`, `superstatistic_survival`, `fast_switching_index` |
| B1 free | full range per class: M1 \((r, c)\), M2 \((r_h, \Delta, \lg\pi_h, \lg s, T_s)\) with \(c = T_s(r_s+1)\), Tsallis; χ², AIC, parameters at bounds; second pass for M2 with starts from the neighboring classes | `fit_binned`, `stationary_density_affine`, `stationary_density_modulated` |
| B2 local | \(r_\text{loc}\) at 5, 10, 15 GeV against 4.42 | `local_index` |
| B3 common | one hard regime \(r_h\) for all classes: profile \(\chi^2(r_h)\) (parallel over classes), errors from \(\Delta\chi^2 = 1\), universality test \(\Delta\chi^2\) with classes − 1 degrees of freedom (valid only with `unc. syst.`) | `fit_binned`, `ModulatedAffineGenerator.two_state` |

```bash
T5=data/validation/cern/HEPData-ins1784041-v1/Table_5.yaml
T6=data/validation/cern/HEPData-ins1784041-v1/Table_6.yaml
python experiments/tsallis_modulated.py --table $T5 $T6 --syst-label "unc. syst." --skip-synthetic
python experiments/tsallis_modulated.py --table $T5 $T6 --syst-label "full syst." --syst-corr 0.5 \
    --skip-synthetic --suffix _full
```

---

## `tsallis_sphere_3d.py`

Interactive view of the measure evolution \(\mu_t \to \mu_\infty\) of the models fitted to the ALICE protons
([Tsallis from the Pareto model](tsallis.md), parameters from run 3, "full syst.") on the Riemann sphere, in the same
style as [`yosida_planar_sphere_3d.py`](#yosida_planar_sphere_3dpy). Plane = transverse momentum
\(p_T\in\mathbb R^2\) in GeV, south pole \(p_T = 0\) (reset), north pole \(p_T=\infty\); shown is the pushforward under
\(E = m_T - m \mapsto p_T\). After each reset the direction is uniformly distributed (stream `spawn_key=(i, 7)`), so \(\mu_t\)
is rotationally symmetric. Time in units of \(1/k\).

| Selection | Values |
|---|---|
| Model | Tsallis (single phase, M1) classes I and X; switching λ (M2) classes I, V, X |
| Start | all at \(p_T = 0\); ring at \(p_T = 3\) GeV |

Computation: single phase as a Duhamel comb (6000 nodes, `SemiGroupEvolution`), switching λ as a Lagrangian ensemble
(`ModulatedPDMPSimulator`, 40 000 exact paths), \(t=\infty\) exactly from \(P_\infty(E>e)\) cell by cell. Checks before
writing: mass, MMD\((t_{\max})\le 0.1\,\)MMD\((0)\), Gauss–Laguerre comb of \(\mu_\infty\) against \(E[\alpha+c]\),
ensemble against Duhamel comb (single phase). Output `results/tsallis_sphere_3d.html` (offline, needs `plotly`) and
`results/tsallis_sphere_3d_summary.txt` (checks, one line per case).

```bash
python experiments/tsallis_sphere_3d.py
```

- **CI:** `.github/workflows/tsallis_sphere.yml` runs on every push to `main` that changes the Tsallis model, the solvers
  it uses or these scripts (or by hand via "Run workflow"). First `tests/test_tsallis.py`, then this
  view (stops if a check is violated). HTML and summary are committed to `docs/interactive/`,
  only if something has changed. The CI needs no measured data, since the fit parameters are in the script;
  after a new fit, update `MODELS` in `tsallis_sphere_3d.py` by hand.
- **GitHub Pages:** `pages.yml` publishes the view in `dcflow_public` together with the Yosida view
  (start page `pages/index.html`, directly at `…/dcflow_public/tsallis_sphere_3d.html`).
