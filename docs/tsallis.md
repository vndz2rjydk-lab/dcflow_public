# From the Pareto model to the Tsallis form

[**Open the interactive 3D view: Tsallis model (ALICE protons) on the Riemann sphere**](interactive/tsallis_sphere_3d.html){ target=_blank rel=noopener }

Model: `dcflow.model.tsallis`, simulator: `ModulatedPDMPSimulator`,
experiment: `experiments/tsallis_modulated.py`, tests: `tests/test_tsallis.py`,
interactive view: `experiments/tsallis_sphere_3d.py`.

!!! warning "Status"
    Part A (construction) passes, and run 1 of the fit has been analyzed (section 6.1): over the full range the affine
    drift fits almost as well as Tsallis, and a switching \(\lambda\) fixes the tail that is too steep at high multiplicity.
    Runs 2 and 3 (sections 6.2, 6.3): only the model with switching \(\lambda\) describes the tail.
    Robustly determined per class are the temperature \(T_s\) and the index \(r_s\) of the soft regime and the
    fraction \(\pi_h\) of the hard one; the index of the hard regime is not determined by data up to 20 GeV.

## 0. Starting point and what "idealized" means

The Pareto model (`sign = +1`) has the generator

\[
A_0 f(\alpha) = k\alpha f'(\alpha) + \lambda\bigl(f(\alpha_0) - f(\alpha)\bigr),
\qquad
\mu_t = e^{-\lambda t}\varphi_t\#\mu_0 + \int_0^t \lambda e^{-\lambda u}\,\delta_{\varphi_u(\alpha_0)}\,du ,
\]

\(\mu_\infty\): \(P(\alpha>a) = (a/\alpha_0)^{-r}\), \(r=\lambda/k\). Three things are idealized:

1. the drift is purely multiplicative (\(v = k\alpha\)); there is no scale, hence no knee;
2. \(k\) and \(\lambda\) are constant in time;
3. the reset is a single point \(\alpha_0\).

Validation ([validation.md](validation.md)): from 4 GeV, \(\mu_\infty\) fits with \(r = 4.42\), below that it does not. The
first two points are lifted here without leaving the construction: generator on
\(C_0\), dual semigroup on \(M(\mathbb R)\), Duhamel formula, Dirac combs.

## 1. Step 1: affine drift, the knee as a conjugation

A constant acceleration is added to the Fermi drift: \(v(\alpha) = k(\alpha + c)\).

\[
A_1 f(\alpha) = k(\alpha + c) f'(\alpha) + \lambda\bigl(f(\alpha_0) - f(\alpha)\bigr),
\qquad \varphi_t(\alpha) = (\alpha + c)e^{kt} - c .
\]

**Conjugation.** With \(h(\alpha) = \alpha + c\) we have \(h\circ\varphi_t = \varphi^{(0)}_t\circ h\) and
\(h(\alpha_0) = \alpha_0 + c\). Hence \(A_1 = h^* A_0 (h^{-1})^*\) with reset point \(\alpha_0 + c\), and for
every solution

\[
\mu^{(1)}_t = (h^{-1})\#\,\mu^{(0)}_t\big|_{\alpha_0\to\alpha_0+c}.
\]

The pushforward is trivial on Dirac combs: all atoms are shifted by \(-c\), the weights
stay the same (`shift_measure`). Everything that holds for the Pareto model (semiflow, mass, Duhamel, coupling,
ergodicity) holds unchanged. `SemiGroupEvolution`, `stationary_measure` and `PDMPSimulator`
work without changes, because they use only `flow`, `reset_rate` and `reset_point`.

**Stationary measure.** With \(s = \alpha_0 + c\) and \(e = \alpha - \alpha_0\):

\[
P_\infty(e' > e) = \Bigl(1 + \frac{e}{s}\Bigr)^{-r},
\qquad
\rho_\infty(e) = \frac{r}{s}\Bigl(1 + \frac{e}{s}\Bigr)^{-(r+1)} .
\]

This is **exactly** a q-exponential (Tsallis) distribution:
\(\rho_\infty(e) \propto e_q(-e/T) = [1 + (q-1)e/T]^{1/(1-q)}\) with

\[
q = \frac{r+2}{r+1}, \qquad T = \frac{s}{r+1}, \qquad n = r+1,\; nT = s .
\]

- \(e \ll s\): Boltzmann-like, \(\rho \approx (r/s)e^{-(r+1)e/s}\).
- \(e \gg s\): the same Pareto tail with **the same** \(r = \lambda/k\) as before.
- The knee lies at \(e \approx s = \alpha_0 + c\): the ratio of constant to proportional acceleration.
- \(c = 0\) is the old model.

Further references: \(E_\infty[(\alpha + c)^p] = s^p\, r/(r-p)\) for \(p < r\); \(\mathrm{Corr}_\infty(\tau) = e^{-(\lambda-k)|\tau|}\)
for \(\lambda > 2k\) (finite variance).

### Observable: what corresponds to the spectrum

We choose \(\alpha = E = m_T - m\) (transverse kinetic energy) with reset to \(E = 0\) (the particle
is created at rest in the transverse plane). The spectrum is the pushforward under \(E\mapsto p_T\):

\[
\frac{dN}{dp_T} = \rho_\infty(E)\,\frac{p_T}{m_T} \propto \frac{p_T}{m_T}\Bigl[1 + \frac{m_T - m}{s}\Bigr]^{-(r+1)} .
\]

The usual Lévy–Tsallis form is \(p_T[1 + (m_T-m)/(nC)]^{-n}\). Both vanish linearly as \(p_T\to 0\)
(maximum below 1 GeV), both have a knee and a power-law tail. They differ
**only by the factor \(m_T\)**, which in the Lévy form comes from the phase space \(p_T\,dp_T = m_T\,dm_T\). For
the same tail, \(n_\text{Lévy} = r + 2\). Whether this factor matters for the data only the fit can tell.

## 2. Step 2: rates that change in time

\(k\) and \(\lambda\) depend on an environment state \(J_t\in\{0,\dots,J-1\}\), a Markov chain with
generator \(Q\) (e.g. phases of strong and weak acceleration, entering and leaving an
acceleration zone). The state is \((\alpha, j)\):

\[
A f(\alpha,j) = k_j(\alpha + c)\,\partial_\alpha f(\alpha,j) + \lambda_j\bigl(f(\alpha_0,j) - f(\alpha,j)\bigr)
+ \sum_i Q_{ji}\bigl(f(\alpha,i) - f(\alpha,j)\bigr).
\]

**Why Markov-modulated and not simply \(\lambda(t)\):** \((\alpha_t, J_t)\) is again a **time-homogeneous**
PDMP. There is a semigroup on \(C_0(\mathbb R\times\{0..J-1\})\), an invariant measure \(\mu_\infty\), and
the Birkhoff question remains meaningful. A deterministic function \(\lambda(t)\), by contrast, only gives an
evolution family \(U(t,s)\) (section 4); without periodicity there is then no \(\mu_\infty\).

**Derivation of the stationary measure.** A common \(c\) preserves the conjugation. In
\(u = \ln((\alpha + c)/s)\in[0,\infty)\) the drift in regime \(j\) is the constant \(k_j\), and the reset leads
to \(u = 0\). For the stationary densities \(p_j(u)\) (row vector \(p\)), with \(K = \mathrm{diag}(k)\),
\(\Lambda = \mathrm{diag}(\lambda)\) and \(\pi Q = 0\):

\[
0 = -k_j p_j' - \lambda_j p_j + \sum_i p_i Q_{ij}
\;\Longrightarrow\;
p'(u) = p(u)\,B,\quad B = (Q - \Lambda)K^{-1}.
\]

Boundary condition: the inflow at \(u=0\) is the reset rate in regime \(j\), \(k_j p_j(0) = \lambda_j\pi_j\)
(the marginal of \(J\) is \(\pi\), because the environment is autonomous). Hence

\[
p(u) = \pi\Lambda K^{-1} e^{uB},
\qquad
P_\infty(U > u) = \pi\, e^{uB}\,\mathbf 1 ,
\]

since \(\pi\Lambda K^{-1}(-B)^{-1} = \pi\Lambda(\Lambda - Q)^{-1} = \pi\) (because \(\pi\Lambda = \pi(\Lambda - Q)\)).
\(U\) is matrix-exponentially distributed ("phase type"). In \(\alpha\):

\[
P_\infty(\alpha > a) = \pi \exp\!\Bigl(B\ln\frac{a + c}{s}\Bigr)\mathbf 1
= \sum_m w_m \Bigl(1 + \frac{a - \alpha_0}{s}\Bigr)^{-r_m},
\]

a sum of Tsallis forms with exponents \(r_m = -\mathrm{spec}(B)\) (individual weights \(w_m\) can be
negative, the sum cannot). Moments: \(E_\infty[(\alpha+c)^p] = s^p\,\pi\Lambda K^{-1}(-B-p)^{-1}\mathbf 1\).

**Limiting cases**

| Environment | \(\mu_\infty\) | Interpretation |
|---|---|---|
| slow, \(Q\to 0\) | \(\sum_j \pi_j (1 + e/s)^{-\lambda_j/k_j}\) | superstatistics: a mixture of Tsallis forms |
| fast, \(Q\to\infty\) | \((1 + e/s)^{-\bar r}\), \(\bar r = \sum\pi\lambda/\sum\pi k\) | one Tsallis form with averaged rates |
| general | tail \(\sim a^{-r_\text{eff}}\), \(r_\text{eff} = -\max\mathrm{Re\,spec}(B)\) | limits: \(\min_j \lambda_j/k_j\) (slow), \(\bar r\) (fast) |

In this model the tail index from section 5.3 of the validation (4.42) is therefore \(r_\text{eff}\),
an eigenvalue and not a single \(\lambda/k\).

**A second route to the same form (Beck–Cohen).** Letting \(c\to\infty\) with \(kc = v\) fixed, the flow becomes
\(\varphi_t(\alpha) = \alpha + vt\) (constant force). One regime then gives \(e^{-\lambda e/v}\). If \(\lambda\)
varies slowly and is gamma-distributed (shape \(\nu\), rate \(\beta\)), then
\(P(e' > e) = (1 + e/(v\beta))^{-\nu}\): again exactly the form from step 1, with \(r = \nu\),
\(s = v\beta\). Two different dynamics (fast affine drift versus slowly fluctuating \(\lambda\)
under a constant force) have the same \(\mu_\infty\). A one-time distribution such as the ALICE spectrum
cannot separate them; autocorrelation and coupling (criterion 4) can.

## 3. Dirac combs and Lagrangian simulation

| Object | Construction | Code |
|---|---|---|
| \(\mu_t\), affine | Duhamel comb of the Pareto model shifted by \(-c\) (or directly `SemiGroupEvolution`) | `shift_measure`, `SemiGroupEvolution` |
| \(\mu_\infty\), affine | Gauss–Laguerre in the time since the last reset | `stationary_measure` |
| \(\mu_\infty\), modulated | Gauss–Laguerre in \(u\) with rate \(r_\text{eff}\), weights \(w_j e^{x_j} p(u_j)\mathbf 1/r_\text{eff} > 0\); optionally one partial measure of mass \(\pi_j\) per regime | `stationary_measure_modulated` |
| Trajectories, modulated | exact, without a time step: environment from stream `(i, 6)`; resets when \(\Lambda(t) = \int_0^t \lambda_{J_s}ds\) crosses the points of a rate-1 Poisson process (stream `(i,)`); in between \(\alpha + c = (\alpha_\text{start} + c)e^{K(t) - K(t_\text{start})}\) | `ModulatedPDMPSimulator` |

The same index means the same environment and the same reset times (synchronous coupling); both streams are
prefix-stable.

## 4. Deterministically varying rates (not implemented)

For \(\lambda(t), k(t)\) without randomness the Duhamel structure is preserved:

\[
\mu_t = e^{-\Lambda(0,t)}\varphi_{0,t}\#\mu_0 + \int_0^t \lambda(s)\,e^{-\Lambda(s,t)}\,\delta_{\varphi_{s,t}(\alpha_0)}\,ds,
\qquad \Lambda(s,t) = \int_s^t\lambda,
\]

again a Dirac comb. An example would be a fireball whose acceleration decays with the expansion,
with the spectrum given by \(\mu_{t_f}\) at freeze-out. But there is no semigroup and, without periodicity, no
invariant measure, hence no ergodicity statement. That is why the Markov environment is implemented here.

## 5. Checks (part A of the experiment, tests)

- Semiflow and conjugation of the affine flow; comb = shifted Pareto comb.
- \(\rho_\infty\) normalized and equal to \(e_q\) with the parameters above.
- Moments from the comb and the Duhamel solution against exact; PDMP ensemble against the exact distribution (KS).
- Modulated: one state = affine model; densities integrate to \(\pi_j\); \(\langle\mu_\infty, Af\rangle = 0\);
  slow and fast limits; simulator prefix-stable and coupled; ensemble against exact.

## 6. Fit to the ALICE data

```bash
T5=data/validation/cern/HEPData-ins1784041-v1/Table_5.yaml
T6=data/validation/cern/HEPData-ins1784041-v1/Table_6.yaml
# run 1 (done, section 6.1)
python experiments/tsallis_modulated.py --table $T5 $T6 --syst-label "full syst." --syst-corr 0.5
# run 2 (section 6.2): strict errors, valid universality test
python experiments/tsallis_modulated.py --table $T5 $T6 --syst-label "unc. syst." --skip-synthetic
```

Models over the full range (0.3–20 GeV), \(k = 1\):

| | Parameters | Meaning |
|---|---|---|
| M1 | \(r, c\) | affine drift, one regime (2 shape parameters, like Tsallis) |
| M2 | \(r_h, \Delta, \lg\pi_h, \lg s, c\) | two regimes: hard \(r_h = \lambda_h/k\), soft \(r_h + \Delta\) (\(\Delta \ge 0\), no swapping), fraction \(\pi_h\) of the time in the hard regime, switching rate \(s\) |
| Tsallis | \(n, C\) | Lévy–Tsallis, reference |

### 6.1 Run 1: `full syst.`, \(\rho = 0.5\)

Part A (construction) passes: conjugation exact, moments from comb and Duhamel to all digits, ensembles
against exact KS p = 0.18 (affine) and 0.16 (two regimes), slow/fast limits 1.6·10⁻⁵ and
5.242 against 5.250. Before this, the moment tests failed because of `_gauss_laguerre`: Golub–Welsch weights are only
accurate in absolute terms (~10⁻³²), and the far nodes were noise; now the Christoffel formula is used in logarithms.

Part B (run 1 still with the old parametrization of M2: \(r_0, r_1, \pi_0, \lg s, c\), tighter bounds):

| | Σ χ²/ndf (10 classes) | Finding |
|---|---|---|
| Pareto \(\mu_\infty\) | ≈ 4000/42 **per class** | rejected ([validation.md](validation.md)) |
| M1 affine | 313/409 | fits (class I: p = 0.17, II: p = 0.11); barely worse than Tsallis, the factor \(m_T\) costs little |
| Tsallis | 267/409 | fits |
| M2 two regimes | 100/379 | ΔAIC = −25 to −37 in I–IV, no gain in IX–X |

1. **M1 and Tsallis are too steep at high multiplicity above ≈ 7 GeV** (class I: pulls 3–4.4;
   slope at 10 GeV about \(p_T^{-7.5}\) instead of \(p_T^{-5.4}\)). A single knee cannot describe bulk and
   tail at the same time.
2. **M2 fixes this** (class I: χ² 50 → 6, all pulls within ±1). Structure in all classes: 1–2 % of the time in
   a hard regime with small \(\lambda\), otherwise a soft regime with large \(\lambda\); in VI–X
   slow switching (superstatistics). This is a two-component picture (soft + hard), derived here from the
   switching of the rate.
3. **The asymptotic index is not determined over the full range.** \(r\) and \(r_\text{eff}\) drift
   with multiplicity (M1: 10.8 → 5.1), because \(r\) and \(c\) are degenerate: in class I the knee lies
   at \(c\) = 6.5 GeV (M1) or 15 GeV (M2), at or beyond the edge of the data. Only the **local** index
   \(r_\text{loc}(p_T) = -d\ln(dN/dp_T)/d\ln p_T - 1\) is comparable with 4.42 (now B2).
4. The knee \(c\) falls from class I to X (M1: 6.5 → 1.1 GeV), as expected from radial flow.

Limitations: \(\chi^2/\mathrm{ndf} \approx 0.2\)–0.4, so the errors are too generous; M2 parameters at the
bounds (\(\pi_0\), \(s\), \(c\)); positive pulls in class I (pattern of strongly correlated systematics).
Hence a new parametrization, wider bounds and run 2.

### 6.2 Run 2: `unc. syst.` (strict errors), local index, common hard regime

| | Σ χ²/ndf | ΔAIC M2 − Tsallis per class (I … X) |
|---|---|---|
| M1 affine | 1317/409 | |
| Tsallis | 1158/409 | |
| M2 two regimes | 657/379 | −81, −108, −77, −60, −27, −43, −22, −9, 0, −15 |

1. **With strict errors M1 and Tsallis fail in every class** (p ≤ 10⁻⁶). M2 is better by Δχ² ≈ 500
   (30 more parameters); I and II pass (p ≈ 0.25), III–V and VIII narrowly fail (p = 0.005–0.03),
   VI, VII, IX, X fail. `unc. syst.` does not contain the part of the systematics common to all classes and
   is too strict for the absolute shape (Tsallis fails too); the comparisons are what is reliable.
2. **The residual deviations are the same for all models:** narrow structures at 0.7–0.9 GeV (pulls up to
   +2.8 in I, +3.8 in X), at 3–3.5 GeV and at 0.3–0.4 GeV in X. No smooth form with 2–5 parameters
   follows them. Conjecture (not checked): transitions between the sub-analyses (particle identification)
   of the ALICE measurement, whose systematics are missing from `unc. syst.`.
3. **Local index (B2):** at 5 GeV all models give ≈ 4.5. At 10 GeV, M1 (6.8 → 5.0) and
   Tsallis (6.1 → 5.0) lie far above 4.42 ± 0.1: a form with one knee cannot produce the tail.
   M2 lies at 3.9–4.5 (I–IX). At 15 GeV M2 drops to 2.7–3.9 in V–IX; there only 2–3 bins determine the
   hard regime, and fitted freely \(r_h\) ends up at 0.3–7.8 (V: 0.3, VIII: 0.5, i.e. \(r_\text{eff} < 2\),
   infinite variance).
4. **Common hard regime (B3):** universality holds (Δχ² = 1.9/9, p = 0.99). But this says
   little, because \(r_h\) is barely determined per class: the per-class fits hardly change when \(r_h\) is tied.
   The profile has its minimum **at the lower edge of the grid** (\(r_h = 2.5\), true minimum
   ≤ 2.5); at \(r_h = 4.42\), \(\Delta\chi^2 \approx 26\). The hypothesis "the hard regime has the index
   4.42" is disfavored with strict errors, but not refuted because of the missing correlated systematics
   (≈ 2.6 per class).
5. **Interpretation:** in M2 the index 4.4 between 4 and 10 GeV is not the \(\lambda/k\) of a regime, but the
   local slope in the transition from the soft to the hard regime. Asymptotically M2 predicts a flatter
   tail (\(r \lesssim 2.5\)), testable beyond the data (> 20 GeV). This contradicts the
   reading of [validation.md](validation.md) (4.42 as a Fermi index), as long as M2 is the right model.
   (Corrected in 6.3.)
6. **Smooth trends over multiplicity (common fit):** \(c\) and \(r_s\) are degenerate individually;
   well determined is the temperature of the soft regime \(T_s = c/(r_s + 1)\) (for large \(r_s\),
   \((1 + E/c)^{-(r_s+1)} \approx e^{-E/T_s}\)): 0.60, 0.52, 0.46, 0.42, 0.39, 0.36, 0.32, 0.29, 0.24 GeV
   (I–IX), rising with multiplicity as with radial flow. Fraction of the hard regime
   \(\pi_h\): ≈ 0.9 % (I–IV) → 0.2 % (IX), i.e. more hard phase at high multiplicity. In VII–IX,
   \(s\) is at the lower bound: the slow limit, a mixture of events with and without a hard
   phase (superstatistics).
7. **Class X falls outside the trends** (free: \(\pi_h\) = 0.20, \(r_h\) = 5.8; common: \(\pi_h\) = 0.08,
   \(r_s\) = 11.2): probably a local minimum.

Implemented for run 3:

- Grid for \(r_h\) extended to 0.5–7 (`--rh-min`, `--rh-max`), a note if the minimum lies at the edge, and
  \(\Delta\chi^2\) at 4.42 directly in the report.
- M2 via \(\theta = (r_h, \Delta, \lg\pi_h, \lg s, T_s)\) with \(c = T_s(r_s + 1)\); the figure shows
  \(T_s\) instead of \(c\).
- A second pass of the free fits with starting values from the neighboring classes (against local minima as in X);
  in the common fit, warm starts also from the neighboring classes at the same \(r_h\).
- Cross-check with `full syst.` via `--suffix _full`, without overwriting the strict run.

```bash
python experiments/tsallis_modulated.py --table $T5 $T6 --syst-label "unc. syst." --skip-synthetic
python experiments/tsallis_modulated.py --table $T5 $T6 --syst-label "full syst." --syst-corr 0.5 \
    --skip-synthetic --suffix _full
```

Still open: spectra above 20 GeV (charged hadrons) to test the prediction of the flatter tail.

### 6.3 Run 3: new parametrization, grid 0.5–7, both error assumptions

Files: `results/tsallis_modulated_summary.txt` (`unc. syst.`), `results/tsallis_modulated_summary_full.txt`
(`full syst.`, \(\rho = 0.5\)).

| | `unc. syst.` | `full syst.`, \(\rho = 0.5\) |
|---|---|---|
| Σ χ² M1 / Tsallis / M2 | 1317 / 1158 / 657 | 313 / 267 / 99 |
| Profile minimum \(r_h\) | 0.73 (−0.23/+1.53, interval up to the edge 0.5) | 1.96 (−1.46/+1.52, up to the edge) |
| \(\Delta\chi^2(r_h = 4.42)\) | 27.3 | 5.6 (upper estimate: with `full syst.` the classes are correlated, so the sum double-counts) |
| Universality \(\Delta\chi^2\) | 0.0/9 | 0.0/9 (not valid) |
| Class X | off the trends (\(\pi_h\) = 0.20 free, 0.05 common) | on the trend (\(\pi_h\) = 0.0014, \(r_s\) = 5.3) |

1. **The minima are genuine.** The new parametrization and the neighbor starts change no χ² of the free fits (no
   class fit was improved). Class X lies off the trend only with strict errors: this is forced by its
   structures at 0.3–0.9 GeV (pulls −4 to +3.8), not by a local minimum of the optimizer.
2. **\(r_h\) is not determined by the data, only bounded from above.** The profile is flat from 0.5 to
   ≈ 2.2 (strict) or ≈ 3.5 (`full syst.`); in class I, \(r_h\) = 0.41 and 7.8 give the same χ². The
   universality test (Δχ² = 0) is therefore not meaningful. Values \(r_h < 2\) (infinite variance) or
   \(< 1\) (infinite mean) are not physically sensible; the data up to 20 GeV merely do not
   exclude them.
3. **Correction to the interpretation in 6.2:** for \(s/k \approx 1\)–8 the asymptotic index is \(r_\text{eff}\) (an eigenvalue),
   not \(r_h\); \(r_\text{eff}\) scatters across the classes (strict 1.4–8.9) and is an extrapolation. Only the
   local index at 10 GeV is determined: 3.9–4.5 (I–IX) in both runs, i.e. close to 4.42, slightly below it at high
   multiplicity. The question "\(r_h\) = 4.42?" is therefore ill-posed; 4.42 is compatible with both
   error assumptions as a local slope, not as the index of a regime.
4. **The trends are robust** (the same in both runs to 2–3 digits, free and common):

   | Class | I | II | III | IV | V | VI | VII | VIII | IX | X |
   |---|---|---|---|---|---|---|---|---|---|---|
   | \(T_s\) [GeV] | 0.60 | 0.52 | 0.46 | 0.42 | 0.39 | 0.36 | 0.32 | 0.29 | 0.24 | 0.18 |
   | \(r_s\) (`full`) | 24.2 | 14.4 | 11.7 | 9.8 | 8.7 | 7.6 | 6.9 | 6.4 | 5.7 | 5.3 |
   | \(\pi_h\) [%] (`full`) | 0.89 | 0.75 | 0.92 | 0.86 | 0.66 | 0.42 | 0.25 | 0.23 | 0.29 | 0.12 |

   Higher multiplicity: a hotter and steeper soft regime, more time in the hard regime.

Conclusion: the model with switching \(\lambda\) describes the spectra; what the data support are \(T_s\),
\(r_s\) and \(\pi_h\) per class, and the local slope. The hard regime itself (\(r_h\), \(s\)) needs data
above 20 GeV or an additional assumption (e.g. \(r_h \ge 2\), finite variance).

### 6.4 Original plan for run 2

- **B2:** \(r_\text{loc}\) at 5, 10, 15 GeV for all models against 4.42 ± 0.1.
- **B3:** one hard regime \(r_h\) for **all** classes, \(\Delta, \pi_h, s, c\) per class. Profile
  \(\chi^2(r_h) = \sum_\text{classes}\min\chi^2\) on a grid in \([2.5, 7]\) and refinement; errors from
  \(\Delta\chi^2 = 1\). Universality test \(\Delta\chi^2 = \chi^2_\text{common} - \sum\chi^2_\text{free}\)
  with 9 degrees of freedom, valid only with errors uncorrelated between the classes (`unc. syst.`).

Hypothesis: if B3 passes and \(r_h\) (equal to \(r_\text{eff}\) in the slow limit) is at 4.42, then
the universal tail has a mechanism in the model: a rare hard phase independent of multiplicity;
multiplicity only shifts the knee \(c\), the fraction \(\pi_h\) and the soft regime.

Even if everything fits, the limitation from the validation applies: a one-time distribution does not test
dynamics, and the second route (section 2) gives the same form.
