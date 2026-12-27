# Architecture

## Layers

Dependencies point only downward. `experiments/` is the only place that combines everything.

```mermaid
flowchart TB
    EXP["experiments/<br/>scripts, figures, summaries"]
    SOL["solvers/<br/>SemiGroupEvolution, PDMPSimulator"]
    ANA["analysis/<br/>MMD, W1, Birkhoff, ACF, coupling"]
    VIZ["viz/<br/>plotting helpers"]
    MOD["model/<br/>DiracMeasure, generators, exact references"]

    EXP --> SOL
    EXP --> ANA
    EXP --> VIZ
    EXP --> MOD
    SOL --> MOD
    ANA -. "only DiracMeasure as a data type" .-> MOD
```

| Rule | Reason |
|---|---|
| `model/` imports nothing outside of `model/` | The model is the ground truth; exact references must be testable without solvers |
| `solvers/` imports only `model/` | Solvers know nothing about evaluation |
| `analysis/` may use `DiracMeasure`, never solvers | Analysis functions work on data; references are passed in as numbers/callables |
| No backward dependencies | Every layer can be tested on its own |

## Module dependencies (actual imports)

```mermaid
flowchart LR
    subgraph model
        measures[measures.py]
        generators[generators.py]
        planar[planar.py]
        logdiff[log_diffusion.py]
        quantum[quantum.py]
    end
    subgraph solvers
        semigroup[semigroup.py]
        trajectories[trajectories.py]
        schroedinger[schroedinger.py]
        lindblad[lindblad.py]
    end
    subgraph analysis
        observables[observables.py]
        ergodicity[ergodicity.py]
        aquantum[quantum.py]
    end
    plots[viz/plots.py]

    generators --> measures
    planar --> generators
    planar --> measures
    semigroup --> generators
    semigroup --> measures
    trajectories --> generators
    ergodicity --> measures
    quantum --> measures
    quantum --> planar
    lindblad --> quantum
    schroedinger --> logdiff
    schroedinger --> measures
    pdiff[model/planar_diffusion.py] --> planar
    pdiff --> measures
    spdiff[solvers/planar_diffusion.py] --> pdiff
    spdiff --> measures
```

`log_diffusion.py` imports nothing from `dcflow`. `analysis/planar_diffusion.py`, `observables.py`, `analysis/quantum.py` and `plots.py` import nothing from `dcflow`; they use `DiracMeasure` only by
duck typing (`.x`, `.w`, `.normalized()`).

## Classes

```mermaid
classDiagram
    direction LR

    class DiracMeasure {
        <<frozen dataclass>>
        +ndarray x
        +ndarray w
        +dim int
        +mass float
        +normalized() DiracMeasure
        +integrate(f) float
    }

    class Generator {
        <<abstract>>
        +float reset_rate
        +reset_point
        +flow(x, t)*
        +apply(f, df, x)*
    }

    class DriftResetGenerator {
        +float k
        +int sign
        +flow(x, t)
        +apply(f, df, x)
    }

    class LinearDriftResetGenerator2D {
        +ndarray A
        +spiral(k, omega, lam, x0, sign)$
        +is_hurwitz bool
        +expm(t)
        +flow(x, t)
        +apply(f, df, x)
    }

    class SemiGroupEvolution {
        +Generator g
        +int n_nodes
        +int n_samples
        +rng
        +evolve(mu, t, method) DiracMeasure
    }

    class PDMPSimulator {
        +g
        +int seed
        +int n_workers
        +rng(i)
        +resets(i, T)
        +path(i, x0, times)
        +time_integral(i, x0, T_check, p)
        +ensemble_paths(x0, times, n_traj)
        +ensemble_time_integrals(x0, T_check, n_traj, p)
    }

    class PlanarPDMPSimulator {
        +path(i, x0, times)
        +time_integral(i, x0, T_check)
        +ensemble_time_integrals(x0, T_check, n_traj)
    }

    class LogDiffusionResetGenerator {
        +float k
        +float D
        +float mu
        +float reset_rate
        +float reset_point
        +float R
        +apply(f, df, d2f, x)
    }

    class SchroedingerSolver {
        +from_generator(g, L1, L2, h)$
        +weights(mu)
        +measure(w) DiracMeasure
        +stationary() DiracMeasure
        +evolve(mu, t) DiracMeasure
        +evolve_homogeneous(w, times)
        +spectrum(n)
        +evolve_psi(w, times)
        +psi_norm(psi)
    }

    class LogDiffusionSimulator {
        +log_path(i, x0, times)
        +path(i, x0, times)
        +time_integral(i, x0, T_check, p, dt)
        +ensemble_log_paths(x0, times, n_traj)
        +ensemble_time_integrals(x0, T_check, n_traj, p, dt)
    }

    class QuantumResetGenerator {
        +float k
        +float omega
        +float reset_rate
        +ndarray reset_state
        +dim int
        +classical(alpha0) LinearDriftResetGenerator2D
    }

    class LindbladSolver {
        +damp(X, t)
        +stationary(source)
        +evolve(X, t)
        +liouvillian()
        +spectrum()
        +correlation(taus)
    }

    class QuantumJumpSimulator {
        +segments(i, psi0, T)
        +path(i, x0, times)
        +time_integral(i, x0, T_check)
        +ensemble_time_integrals(x0, T_check, n_traj)
    }

    class Observables {
        +float sigma
        +mmd(mu, nu) float
        +mmd2(mu, nu) float
        +wasserstein1(mu, nu) float
    }

    class SphereRFF {
        +ndarray W
        +int D
        +features(x)
        +embed(mu)
        +mmd(mu, nu) float
        +occupation_mmd(path, n_checks, ref)
    }

    Generator <|-- DriftResetGenerator
    Generator <|-- LinearDriftResetGenerator2D
    PDMPSimulator <|-- PlanarPDMPSimulator
    PDMPSimulator <|-- QuantumJumpSimulator
    PDMPSimulator <|-- LogDiffusionSimulator
    LogDiffusionSimulator o-- LogDiffusionResetGenerator
    SchroedingerSolver ..> LogDiffusionResetGenerator : from_generator
    SchroedingerSolver ..> DiracMeasure : creates
    LogDiffusionResetGenerator ..> DriftResetGenerator : limit D → 0
    QuantumJumpSimulator o-- QuantumResetGenerator
    LindbladSolver o-- QuantumResetGenerator
    QuantumResetGenerator ..> LinearDriftResetGenerator2D : classical limit
    SemiGroupEvolution o-- Generator : uses flow, λ, α0
    PDMPSimulator o-- DriftResetGenerator
    PlanarPDMPSimulator o-- LinearDriftResetGenerator2D
    SemiGroupEvolution ..> DiracMeasure : creates
    Observables ..> DiracMeasure : compares
    SphereRFF ..> DiracMeasure : embeds
```

## Two views of the same model

| | Euler view | Lagrange view |
|---|---|---|
| Class | `SemiGroupEvolution` | `PDMPSimulator`, `PlanarPDMPSimulator` |
| Object | measure \(\mu_t\) (Dirac comb) | individual paths \(\alpha_i(t)\) |
| Method | Duhamel formula, quadrature or MC | exact reset times, exact flow |
| Returns | `DiracMeasure` | arrays `(n_traj, n_t[, 2])`, exact time integrals |
| Typical use | mass, weak convergence, \(\mu_t\to\mu_\infty\) | ensemble/time averages, Birkhoff, ACF, coupling |
| Bridge | – | `ergodicity.occupation_measure`, `ensemble_measure` turn paths back into a `DiracMeasure` |

With diffusion in \(\ln\alpha\), `SchroedingerSolver` (Euler, grid instead of Dirac comb) and
`LogDiffusionSimulator` (Lagrange, time integrals by the trapezoidal rule) take on these two roles. In 2D with diffusion they are
`GaussianCombSolver` (Gaussian comb instead of Dirac comb) and `PlanarDiffusionSimulator` (noise stream `spawn_key=(i, 4)`).

## Data flow in an experiment

Example `experiments/ergodicity.py`, criterion 3 (Birkhoff in measure space):

```mermaid
sequenceDiagram
    participant E as experiments/ergodicity.py
    participant G as DriftResetGenerator
    participant S as PDMPSimulator
    participant A as analysis.ergodicity
    E->>G: DriftResetGenerator(k, lam, alpha0)
    E->>S: PDMPSimulator(g, seed, n_workers)
    E->>S: ensemble_paths(alpha0, t_grid, n_acf)
    S->>S: _map → process pool → path(i, …) per index
    S-->>E: array (n_acf, n_t)
    E->>G: stationary_cdf(g, ·)  (exact reference)
    loop each trajectory, each T
        E->>A: occupation_measure(path[:n])
        A-->>E: DiracMeasure
        E->>A: w1_to_cdf(mu, cdf, 0, alpha0)
        A-->>E: W1
    end
    E->>A: ensemble_mean(W1 values)
    E-->>E: plot + summary → results/
```

## Design decisions

**Compactification \(\hat{\mathbb R}\).** For `sign = +1` mass moves to \(\infty\).
Atoms may be `np.inf`; distances are measured in \(z = \arctan\alpha\) (1D) or on \(S^2\) (2D)
and stay finite.

**Direct instead of iterated evolution.** `evolve(μ0, t)` always computes from \(\mu_0\).
Iterating would grow the number of atoms by `n_nodes` at every step; the semiflow property
\(S(t+s) = S(t)\circ S(s)\) is checked in the tests.

**Reproducibility.** Trajectory \(i\) uses `SeedSequence(seed, spawn_key=(i,))`.
Reset times are drawn in fixed blocks (`_BLOCK = 1024`) and are therefore **prefix-stable**:
the same for every final time \(T\). Consequences:

- Results do not depend on `n_workers` or on how the work is split into chunks.
- The same index with a different starting point means the same reset times → **synchronous coupling** for free.
- `PlanarPDMPSimulator` uses the same streams as `PDMPSimulator`.

**Parallelization.** `PDMPSimulator._map` splits the indices into `4·n_workers` chunks and distributes them
over a `ProcessPoolExecutor`; `_run_chunk` is defined at module level so that it can be pickled.

**Exact time integrals.** Between resets, \(\int_0^L\varphi_s(a)^p ds\) has a closed form
(1D: \(a^p(e^{spkL}-1)/(spk)\); 2D: \(A^{-1}(e^{AL}-I)a\)). Birkhoff averages therefore have no
time-discretization error.

**Two forms in the Schrödinger solver.** On the grid, the matrix of the \(p\) form and the symmetric operator
\(H\) of the \(\psi\) form are exactly similar, \(A=e^{\Phi}He^{-\Phi}\). Measures are evolved in the \(p\) form: there the mass
is conserved in the interior and no large factors occur. Transforming back with \(e^\Phi\) would amplify the
rounding error of the \(\psi\) form by up to \(e^{150}\) at the default parameters. The spectrum and the
\(\psi\) norm come from the \(\psi\) form. The time evolution has no time-step error in either form.

**Separate noise stream for the diffusion.** `LogDiffusionSimulator` draws the Brownian noise from
`spawn_key=(i, 1)`; the reset times stay the same as in `PDMPSimulator`. The paths are exact in distribution
on the grid, but prefix-stable only for the same time grid.

**Reference without comb error.** For \(W_1\) against \(\mu_\infty\) the exact distribution function
is used (`w1_to_cdf`), not a coarse Dirac comb (which used to produce a plateau in \(W_1\)/MMD).
