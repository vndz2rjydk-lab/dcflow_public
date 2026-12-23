# API-Referenz

Diese Seiten werden mit [mkdocstrings](https://mkdocstrings.github.io/) automatisch aus den
Docstrings im Quellcode (`src/dcflow/`) erzeugt. Wenn sich Code oder Docstrings ändern,
aktualisiert sich die Referenz beim nächsten `mkdocs build` bzw. live bei `mkdocs serve`.
Jeder Eintrag lässt sich über „Source code“ aufklappen.

| Paket | Inhalt | Darf importieren |
|---|---|---|
| [`dcflow.model`](model.md) | Datentyp `DiracMeasure`, Generatoren (1D/2D), stationäres Maß, exakte Referenzen | nur `model` |
| [`dcflow.solvers`](solvers.md) | Euler-Sicht (`SemiGroupEvolution`) und Lagrange-Sicht (`PDMPSimulator`) | `model` |
| [`dcflow.analysis`](analysis.md) | MMD, W1, Birkhoff-Mittel, Autokorrelation, Spektrum, Kopplung | `DiracMeasure` als Datentyp |
| [`dcflow.viz`](viz.md) | Kleine Plot-Helfer | – |

Docstring-Konvention: [NumPy-Stil](https://numpydoc.readthedocs.io/en/latest/format.html)
(`Parameters`, `Returns`, `Raises`, `Examples`). Mathematische Formeln stehen im Docstring
als Unicode (z. B. `μ_t = e^{−λt} φ_t#μ0`), damit sie auch im Editor und in `help()` lesbar bleiben.
