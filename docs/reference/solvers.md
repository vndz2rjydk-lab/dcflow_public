# dcflow.solvers

Zwei komplementäre Löser für dasselbe Modell. `solvers/` importiert nur `model/`.

- **Euler-Sicht** (`semigroup`): ganze Maße μ0 ↦ μ_t als Dirac-Kamm, deterministisch per Quadratur oder per Monte Carlo.
- **Lagrange-Sicht** (`trajectories`): einzelne Teilchenbahnen mit exakten Resetzeiten, exakte Zeitintegrale, parallele Ensembles.

::: dcflow.solvers.semigroup

::: dcflow.solvers.planar_diffusion

::: dcflow.solvers.schroedinger

::: dcflow.solvers.yosida

::: dcflow.solvers.yosida_planar

::: dcflow.solvers.lindblad

::: dcflow.solvers.proton

::: dcflow.solvers.trajectories
    options:
      filters: ["!^_[^_]", "^_segment_integral$", "^_map$", "^_run_chunk$"]
