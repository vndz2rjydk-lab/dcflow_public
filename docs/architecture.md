# Architektur

## Schichten

Abhängigkeiten zeigen nur nach unten. `experiments/` ist der einzige Ort, der alles zusammenführt.

```mermaid
flowchart TB
    EXP["experiments/<br/>Skripte, Abbildungen, Zusammenfassungen"]
    SOL["solvers/<br/>SemiGroupEvolution, PDMPSimulator"]
    ANA["analysis/<br/>MMD, W1, Birkhoff, ACF, Kopplung"]
    VIZ["viz/<br/>Plot-Helfer"]
    MOD["model/<br/>DiracMeasure, Generatoren, exakte Referenzen"]

    EXP --> SOL
    EXP --> ANA
    EXP --> VIZ
    EXP --> MOD
    SOL --> MOD
    ANA -. "nur DiracMeasure als Datentyp" .-> MOD
```

| Regel | Grund |
|---|---|
| `model/` importiert nichts außerhalb von `model/` | Das Modell ist die Wahrheit; exakte Referenzen sollen ohne Löser prüfbar sein |
| `solvers/` importiert nur `model/` | Löser kennen keine Auswertung |
| `analysis/` darf `DiracMeasure` verwenden, nie Löser | Analysefunktionen arbeiten auf Daten; Referenzen werden als Zahlen/Callables übergeben |
| Keine Rückwärtsabhängigkeiten | Jede Schicht ist einzeln testbar |

## Modulabhängigkeiten (tatsächliche Imports)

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

`log_diffusion.py` importiert nichts aus `dcflow`. `analysis/planar_diffusion.py`, `observables.py`, `analysis/quantum.py` und `plots.py` importieren nichts aus `dcflow`; sie nutzen `DiracMeasure` nur per
Duck-Typing (`.x`, `.w`, `.normalized()`).

## Klassen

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
    SchroedingerSolver ..> DiracMeasure : erzeugt
    LogDiffusionResetGenerator ..> DriftResetGenerator : Grenzfall D → 0
    QuantumJumpSimulator o-- QuantumResetGenerator
    LindbladSolver o-- QuantumResetGenerator
    QuantumResetGenerator ..> LinearDriftResetGenerator2D : klassischer Grenzfall
    SemiGroupEvolution o-- Generator : nutzt flow, λ, α0
    PDMPSimulator o-- DriftResetGenerator
    PlanarPDMPSimulator o-- LinearDriftResetGenerator2D
    SemiGroupEvolution ..> DiracMeasure : erzeugt
    Observables ..> DiracMeasure : vergleicht
    SphereRFF ..> DiracMeasure : bettet ein
```

## Zwei Sichten auf dasselbe Modell

| | Euler-Sicht | Lagrange-Sicht |
|---|---|---|
| Klasse | `SemiGroupEvolution` | `PDMPSimulator`, `PlanarPDMPSimulator` |
| Objekt | Maß \(\mu_t\) (Dirac-Kamm) | einzelne Bahnen \(\alpha_i(t)\) |
| Methode | Duhamel-Formel, Quadratur oder MC | exakte Resetzeiten, exakter Fluss |
| Liefert | `DiracMeasure` | Arrays `(n_traj, n_t[, 2])`, exakte Zeitintegrale |
| Typische Nutzung | Masse, schwache Konvergenz, \(\mu_t\to\mu_\infty\) | Ensemble-/Zeitmittel, Birkhoff, ACF, Kopplung |
| Brücke | – | `ergodicity.occupation_measure`, `ensemble_measure` machen aus Bahnen wieder `DiracMeasure` |

Mit Diffusion in \(\ln\alpha\) übernehmen `SchroedingerSolver` (Euler, Gitter statt Dirac-Kamm) und
`LogDiffusionSimulator` (Lagrange, Zeitintegrale per Trapezregel) diese beiden Rollen. In 2D mit Diffusion sind es
`GaussianCombSolver` (Gauß-Kamm statt Dirac-Kamm) und `PlanarDiffusionSimulator` (Rauschstrom `spawn_key=(i, 4)`).

## Datenfluss in einem Experiment

Beispiel `experiments/ergodicity.py`, Kriterium 3 (Birkhoff im Maßraum):

```mermaid
sequenceDiagram
    participant E as experiments/ergodicity.py
    participant G as DriftResetGenerator
    participant S as PDMPSimulator
    participant A as analysis.ergodicity
    E->>G: DriftResetGenerator(k, lam, alpha0)
    E->>S: PDMPSimulator(g, seed, n_workers)
    E->>S: ensemble_paths(alpha0, t_grid, n_acf)
    S->>S: _map → Prozesspool → path(i, …) je Index
    S-->>E: Feld (n_acf, n_t)
    E->>G: stationary_cdf(g, ·)  (exakte Referenz)
    loop jede Trajektorie, jedes T
        E->>A: occupation_measure(path[:n])
        A-->>E: DiracMeasure
        E->>A: w1_to_cdf(mu, cdf, 0, alpha0)
        A-->>E: W1
    end
    E->>A: ensemble_mean(W1-Werte)
    E-->>E: Plot + Zusammenfassung → results/
```

## Designentscheidungen

**Kompaktifizierung \(\hat{\mathbb R}\).** Für `sign = +1` wandert Masse nach \(\infty\).
Atome dürfen `np.inf` sein; Abstände werden in \(z = \arctan\alpha\) (1D) bzw. auf \(S^2\) (2D)
gemessen und bleiben endlich.

**Direkte statt iterierte Evolution.** `evolve(μ0, t)` rechnet immer von \(\mu_0\) aus.
Iterieren würde die Atomzahl bei jedem Schritt um `n_nodes` vergrößern; die Halbflusseigenschaft
\(S(t+s) = S(t)\circ S(s)\) wird in den Tests geprüft.

**Reproduzierbarkeit.** Trajektorie \(i\) nutzt `SeedSequence(seed, spawn_key=(i,))`.
Resetzeiten werden in festen Blöcken (`_BLOCK = 1024`) gezogen und sind daher **präfixstabil**:
gleich für jedes Endzeitpunkt-\(T\). Folgen:

- Ergebnisse hängen nicht von `n_workers` oder der Blockaufteilung ab.
- Gleicher Index bei verschiedenem Startpunkt heißt gleiche Resetzeiten → **synchrone Kopplung** gratis.
- `PlanarPDMPSimulator` nutzt dieselben Ströme wie `PDMPSimulator`.

**Parallelisierung.** `PDMPSimulator._map` teilt die Indizes in `4·n_workers` Blöcke und verteilt sie
über `ProcessPoolExecutor`; `_run_chunk` ist modulweit definiert, damit es picklebar ist.

**Exakte Zeitintegrale.** Zwischen Resets ist \(\int_0^L\varphi_s(a)^p ds\) geschlossen lösbar
(1D: \(a^p(e^{spkL}-1)/(spk)\); 2D: \(A^{-1}(e^{AL}-I)a\)). Birkhoff-Mittel haben daher keinen
Zeitdiskretisierungsfehler.

**Zwei Formen im Schrödinger-Löser.** Auf dem Gitter sind die Matrix der \(p\)-Form und der symmetrische Operator
\(H\) der \(\psi\)-Form exakt ähnlich, \(A=e^{\Phi}He^{-\Phi}\). Maße werden in der \(p\)-Form entwickelt: Dort bleibt die Masse
im Inneren erhalten, und es treten keine großen Faktoren auf. Die Rücktransformation mit \(e^\Phi\) würde den
Rundungsfehler der \(\psi\)-Form bei den Standardparametern um bis zu \(e^{150}\) verstärken. Spektrum und
\(\psi\)-Norm kommen aus der \(\psi\)-Form. Die Zeitentwicklung hat in beiden Formen keinen Zeitschrittfehler.

**Eigener Rauschstrom für die Diffusion.** `LogDiffusionSimulator` zieht das Brownsche Rauschen aus
`spawn_key=(i, 1)`, die Resetzeiten bleiben dieselben wie bei `PDMPSimulator`. Die Pfade sind auf dem Gitter exakt in
Verteilung, präfixstabil aber nur bei gleichem Zeitgitter.

**Referenz ohne Kammfehler.** Für \(W_1\) gegen \(\mu_\infty\) wird die exakte Verteilungsfunktion
benutzt (`w1_to_cdf`), nicht ein grober Dirac-Kamm (der früher ein Plateau in \(W_1\)/MMD erzeugte).
