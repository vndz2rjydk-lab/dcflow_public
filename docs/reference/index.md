# API reference

These pages are generated automatically by [mkdocstrings](https://mkdocstrings.github.io/) from the
docstrings in the source code (`src/dcflow/`). When code or docstrings change, the reference is updated
on the next `mkdocs build`, or live with `mkdocs serve`. Each entry can be expanded via "Source code".

!!! note
    The docstrings themselves are written in German; only the surrounding documentation is in English.

| Package | Contents | May import |
|---|---|---|
| [`dcflow.model`](model.md) | Data type `DiracMeasure`, generators (1D/2D), stationary measure, exact references | only `model` |
| [`dcflow.solvers`](solvers.md) | Euler view (`SemiGroupEvolution`) and Lagrange view (`PDMPSimulator`) | `model` |
| [`dcflow.analysis`](analysis.md) | MMD, W1, Birkhoff averages, autocorrelation, spectrum, coupling | `DiracMeasure` as a data type |
| [`dcflow.viz`](viz.md) | Small plotting helpers | – |

Docstring convention: [NumPy style](https://numpydoc.readthedocs.io/en/latest/format.html)
(`Parameters`, `Returns`, `Raises`, `Examples`). Mathematical formulas in docstrings are written
in Unicode (e.g. `μ_t = e^{−λt} φ_t#μ0`), so they stay readable in the editor and in `help()`.
