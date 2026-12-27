# dcflow.solvers

Two complementary solvers for the same model. `solvers/` imports only `model/`.

- **Euler view** (`semigroup`): whole measures μ0 ↦ μ_t as Dirac combs, deterministic by quadrature or by Monte Carlo.
- **Lagrange view** (`trajectories`): individual particle paths with exact reset times, exact time integrals, parallel ensembles.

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
