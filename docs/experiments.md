# Experimente

Alle Skripte liegen in `experiments/` und werden **aus dem Projektwurzelverzeichnis** gestartet
(sie schreiben nach `results/`, das existieren muss). Jedes Skript hat eine Funktion `main(...)`
mit Schlüsselwortparametern; die Standardwerte stehen unten. Andere Werte über Python:

```python
import sys; sys.path.insert(0, "experiments")
import ergodicity
ergodicity.main(lam=1.0, n_ens=5_000)
```

!!! info "Übersicht"
    | Skript | Frage | Ausgabe in `results/` |
    |---|---|---|
    | [`ergodicity.py`](#ergodicitypy) | Abnahmekriterien 1–4 in 1D | `ergodicity.png`, `ergodicity_summary.txt` |
    | [`ergodicity_2d.py`](#ergodicity_2dpy) | Kriterien 1–4 in 2D auf \(S^2\) | `ergodicity_2d.png`, `stationary_2d_3d.png`, `stationary_2d_sphere_{stable,unstable}.png`, `stationary_2d_sphere.html`, `ergodicity_2d_summary.txt` |
    | [`planar_diffusion.py`](#planar_diffusionpy) | 2D-Spirale mit Diffusion, Kriterien B1–B8 | `planar_diffusion.png`, `planar_diffusion_summary.txt` |
    | [`planar_diffusion_sphere_3d.py`](#planar_diffusion_sphere_3dpy) | 2D-Spirale mit Diffusion auf \(S^2\), interaktiv | `planar_diffusion_sphere_3d.html` |
    | [`schroedinger.py`](#schroedingerpy) | Diffusion in \(\ln\alpha\) und Schrödinger-Form, Kriterien A1–A8 | `schroedinger.png`, `schroedinger_summary.txt` |
    | [`plot_schroedinger_3d.py`](#plot_schroedinger_3dpy) | Dichte \(p(x,t)\) und \(\psi(x,t)\) als 3D-Flächen | `schroedinger_3d.png`, `schroedinger_3d.html` |
    | [`yosida.py`](#yosidapy) | Yosida-Approximation \(e^{-tH_\nu}\) auf \([0,\infty]\), Kriterien Y1–Y8 | `yosida.png`, `yosida_summary.txt` |
    | [`yosida_planar.py`](#yosida_planarpy) | Yosida-Approximation der 2D-Spirale mit Diffusion, Kriterien Z1–Z8 | `yosida_planar.png`, `yosida_planar_summary.txt` (Teilergebnisse in `data/yosida_planar/`) |
    | [`yosida_planar_sphere_3d.py`](#yosida_planar_sphere_3dpy) | Zeitentwicklung \(e^{-tH_\nu}\) auf \(S^2\), interaktiv | `yosida_planar_sphere_3d.html` |
    | `hamilton_illustration.py` | Anschauung für \(H\) und \(H_\nu\) der 2D-Spirale: Bahn, zufällige Uhr, \(E[z_t]\), Spektrum | `hamilton_illustration.png` |
    | [`quantum.py`](#quantumpy) | Quantenmodell, Kriterien Q1–Q8 | `quantum.png`, `quantum_wigner.png`, `quantum_summary.txt` |
    | [`quantum_wigner_3d.py`](#quantum_wigner_3dpy) | Zeitentwicklung der Wigner-Funktion, interaktiv | `quantum_wigner_3d.html` |
    | [`proton.py`](#protonpy) | Proton im Doppelminimum, Kriterien P1–P8 | `proton.png`, `proton_wigner.png`, `proton_summary.txt` |
    | [`proton_wigner_3d.py`](#proton_wigner_3dpy) | Wigner-Funktion des Protons, interaktiv | `proton_wigner_3d.html` |
    | [`stationary.py`](#stationarypy) | Gestalt von \(\mu_\infty\) | `stationary.png` |
    | [`run.py`](#runpy) | Relaxation \(\mu_t\to\mu_\infty\) in MMD und \(W_1\) | `relaxation.png` |
    | [`weak_convergence.py`](#weak_convergencepy) | \(\lvert\mu_t(f)-\mu_\infty(f)\rvert\) gegen \(2\lVert f\rVert e^{-\lambda t}\) | `weak_convergence.png` |
    | [`plot_weak_star.py`](#plot_weak_starpy) | Schwach*-Konvergenz auf \(\hat{\mathbb R}\cong S^1\) | `weak_star_circle_plus.png`, `weak_star_circle_minus.png` |
    | [`plot_circle.py`](#plot_circlepy) | Ein Atom wandert nach \(\infty\) (sign = +1) | `circle.png` |
    | [`tsallis_sphere_3d.py`](#tsallis_sphere_3dpy) | Maßentwicklung der angepassten Tsallis-Modelle auf \(S^2\) (\(p_T\)-Ebene), interaktiv | `tsallis_sphere_3d.html`, `tsallis_sphere_3d_summary.txt` |
    | [`validation_cern_protons.py`](#validation_cern_protonspy) | Ensemble-Vergleich \(\mu_\infty\) (Pareto) gegen Proton-\(p_T\)-Spektren (HEPData/CERN) | `validation_cern_protons.png`, `validation_cern_protons_summary.txt` |

Gemeinsame Modellparameter: `k` (Driftrate, Standard 1.0), `lam` (Resetrate λ, 0.5), `alpha0` (Resetpunkt, 1.0).

---

## `ergodicity.py`

Abnahmekriterien 1–4 für das 1D-Modell (`sign = −1`). Jedes Kriterium endet in der Zusammenfassung
mit `OK` oder `AUFFÄLLIG` (Schwelle \(\lvert z\rvert<3\)).

| Parameter | Standard | Bedeutung |
|---|---|---|
| `seed` | 0 | Wurzel-Seed des `PDMPSimulator` |
| `n_workers` | `None` (= CPU-Zahl) | Prozesse für Ensembles |
| `n_ens` | 20 000 | Trajektorien für Ensemble-Mittel und Kopplung |
| `t_ens` | 20.0 | Endzeit für das Ensemble-Mittel |
| `n_birk` | 64 | unabhängige Trajektorien für Zeitmittel |
| `T_birk` | 20 000 | maximale Mittelungszeit \(T\) (exakte Zeitintegrale) |
| `n_acf` | 32 | Trajektorien für ACF, Spektrum, Aufenthaltsmaß |
| `T_acf` | 4 000 | Länge dieser Trajektorien |
| `dt` | 0.02 | Abtastschritt |
| `burn` | 40.0 | verworfener Anfang (Burn-in) |

| Kriterium | Vorgehen | Verwendete API |
|---|---|---|
| 1 Ensemble-Mittel | \(E[\alpha_t]\) aus `n_ens` Bahnen gegen exakte Kurve und Dirac-Kamm-Quadratur | `PDMPSimulator.ensemble_paths`, `SemiGroupEvolution.evolve`, `ensemble_mean`, `z_score`, `stationary_mean` |
| 2 Masse | \(M(t)\) für \(M_0\in\{0.3, 1, 2\}\) gegen \(1+(M_0-1)e^{-\lambda t}\) | `SemiGroupEvolution.evolve`, `DiracMeasure.mass` |
| 3 Birkhoff | Zeitmittel (Momente 1 und 2) gegen exakt und Ensemble; Batch-Means einer Bahn; \(W_1\)(Aufenthaltsmaß, \(\mu_\infty\)) mit log-log-Steigung (Soll −0.5) | `ensemble_time_integrals`, `birkhoff_average`, `batch_means`, `occupation_measure`, `w1_to_cdf`, `stationary_cdf`, `stationary_moment` |
| 4a Zeitliche Kohärenz | ACF, Abklingrate, \(\tau_\mathrm{int}\), Spektrum gegen Lorentz | `autocorrelation`, `integrated_autocorrelation_time`, `power_spectrum`, `stationary_autocorrelation` |
| 4b Kopplung | Start \(\alpha_0\) gegen \(0.05\alpha_0\) mit gleichen Indizes | `coupling_statistics` |

Hilfsfunktion `style(ax, title)`: einheitliches Achsenlayout (in mehreren Skripten dupliziert).

---

## `ergodicity_2d.py`

Kriterien 1–4 für die Spirale \(A = -kI + \omega J\) auf \(\hat{\mathbb R}^2\cong S^2\).
Zusätzliche Parameter: `omega` (3.0), `x0` (`(1.0, 0.0)`); übrige wie oben.
Zweiter Startpunkt für die Kopplung ist fest `(-0.3, 0.4)`.

Unterschiede zu 1D:

- Kriterium 3 im Maßraum mit MMD statt \(W_1\): `SphereRFF(sigma=0.3, n_features=512)`,
  Referenz `stationary_measure(g, n=400)`, Kurven über `SphereRFF.occupation_mmd` (parallel per Prozesspool).
- Kriterium 4: gedämpfte Schwingung statt Exponential; Spektrum mit Peak bei \(\omega/2\pi\).
- Zweite Abbildung `stationary_2d_3d.png` (Funktion `plot_stationary_3d`): Kerneinbettung von
  \(\mu_\infty\) in \(\mathbb R^2\), \(\mu_\infty\) auf \(S^2\) für \(s=-1\) und \(s=+1\), eine Trajektorie mit Zeit als Höhe.
- Einzelbilder (Funktion `plot_sphere_hires`, 300 dpi): `stationary_2d_sphere_stable.png` (\(s=-1\))
  und `stationary_2d_sphere_unstable.png` (\(s=+1\)). Gradnetz in Koordinaten von \(\mathbb R^2\)
  (Breitenkreise \(|x| = 0.25, 0.5, 1, 2, 4\), Meridiane \(\arg x\) alle 30°), Kerneinbettung in einer
  Akzentrampe (PowerNorm, \(\gamma = 0.5\)), Träger und Resetpunkt; Rückseite ausgeblendet.
- Interaktive Ansicht `stationary_2d_sphere.html` (Funktion `plot_sphere_interactive`, braucht
  `plotly`, sonst übersprungen): gleiche Darstellung, im Browser drehbar (Maus/Touchpad ziehen,
  Scrollen/Pinch zoomt; Pfeiltasten drehen, Shift fein, `+`/`−` zoomen, `0` setzt zurück).
  Schaltflächen wechseln zwischen \(s=-1\) und \(s=+1\). plotly.js ist eingebettet, die Datei läuft offline.
  Nur diese Ansicht, ohne die Studie: `python experiments/ergodicity_2d.py --html`.

Lokale Helfer: `mean_of(mu)` (Mittelwert eines 2D-Maßes), `gauss_embedding(points, atoms, w, h)`
(Gauß-Kernsumme, blockweise), `sphere_panel(ax, mu, title, elev)`.

---

## `planar_diffusion.py`

[2D-Spirale mit Diffusion](theory.md#planar-diffusion) und Reset: Simulation gegen Gauß-Kamm, Ergodizität,
Grenzfall \(D\to0\) und Vergleich mit dem Quantenmodell.

| Parameter | Standard | Bedeutung |
|---|---|---|
| `k`, `omega`, `lam`, `x0` | 1.0, 3.0, 0.5, (1.0, 0.0) | wie in `ergodicity_2d.py` |
| `D` | 0.05 | Diffusionskonstante je Achse |
| `seed`, `n_workers` | 0, `None` (= CPU-Zahl) | wie oben |
| `n_ens`, `t_ens` | 20 000, 20.0 | Ensemble; `n_ens` auch für B5 |
| `n_birk`, `T_birk`, `dt` | 64, 2 000, 0.02 | Bahnen für B3 und B4, Abtastschritt |
| `burn` | 40.0 | verworfener Anfang für B4 |
| `n_mmd` | 16 | Bahnen für die MMD der Aufenthaltsmaße |

| Kriterium | Schwelle |
|---|---|
| B1 Ensemble-Mittel von \(x_1,x_2,\lvert x\rvert^2\) | \(\lvert z\rvert<3\) |
| B2 Gauß-Kamm: Masse; Mittel und Kovarianz | 1e−12; 1e−8 |
| B3 Zeitmittel gegen exakt und Ensemble; MMD(Aufenthaltsmaß, \(\mu_\infty\)) | \(\lvert z\rvert<3\); Steigung \(-0.5\pm0.1\) |
| B4 Rate \(\lambda+k\) und Frequenz \(\omega\) der Autokorrelation | \(\lvert z\rvert<3\) |
| B5 Kopplung: \(P(\text{getrennt})\); Abstand bis zum Reset | \(\lvert z\rvert<3\); rel. 1e−9 |
| B6 \(D=k/4\), \(v_0=\tfrac14\) gegen die Wigner-Funktion aus `LindbladSolver` | 1e−8 |
| B7 MMD(\(\mu_D,\mu_0\)) für \(D\to0\) | Steigung \(1\pm0.1\) |
| B8 Simulation gegen Gauß-Kamm bei \(t=1\) | Steigung \(-0.5\pm0.1\) |

Die MMD benutzt hier einen Gauß-Kern auf \(\mathbb R^2\) (`PlanarRFF`), nicht den auf \(S^2\): Die Einbettung eines
Gauß-Kamms ist dann seine charakteristische Funktion und exakt. Die Abbildung zeigt \(\mu_\infty\) für \(D/10\), \(D\) und den
Quantenfall, dazu B3, B4 und B7.

---

## `planar_diffusion_sphere_3d.py`

Interaktive Ansicht von \(\mu_t\) auf der Riemann-Sphäre (0 = Südpol, \(\infty\) = Nordpol) für die
[2D-Spirale mit Diffusion](theory.md#planar-diffusion), Start in \(x_0\), Relaxation gegen \(\mu_\infty\).
Braucht `plotly`; die HTML-Datei läuft offline.

- Schaltflächen: \(D=0\), 0.005, 0.05 (`Ds`) und der Quantenfall \(D=k/4\), \(v_0=\tfrac14\); Drift nach 0 (\(s=-1\))
  oder nach \(\infty\) (\(s=+1\)).
- Zeitregler und Start/Pause (Leertaste), \(t\in[0,12]\), der letzte Schritt ist \(t=\infty\).
- „Relief" hebt die Fläche proportional zum Farbwert an, „Beispielbahn" zeigt eine simulierte Bahn bis zur Zeit \(t\)
  (Lücken an den Resets; gleiche Resetzeiten für alle Fälle).
- Farbe: Kerneinbettung \(m_t\) wie in `stationary_2d_sphere.html` (\(h=0.06\)), je Zeitpunkt auf das Maximum normiert.
  Angezeigt werden \(\max m_t\), MMD(\(\mu_t,\mu_\infty\)) in diesem Kern und der Anteil \(e^{-\lambda t}\) ohne Reset.
- Kontrollen vor dem Schreiben: Gesamtmasse (5e−3) und \(m_\infty\) gegen eine direkte Kernsumme über den Quantil-Kamm
  (\(D=0\)) bzw. 20 000 simulierte Bahnen (\(D>0\)), 2e−2. Bei Verletzung bricht das Skript ab.

---

## `schroedinger.py`

1D-Modell mit Diffusion \(D\) in \(x=\ln\alpha\), gerechnet über die
[Schrödinger-Form](theory.md#schroedinger) und als Simulation. Das Skript prüft die Kriterien A1–A8 und
untersucht die Konvergenzraten je Abstand (F1), den Grenzfall \(D\to0\) (F2) und die Grenzen von
Birkhoff und CLT (F3). Plan und Herleitungen: `schroedinger.txt`.

| Parameter | Standard | Bedeutung |
|---|---|---|
| `k`, `lam`, `alpha0` | 1.0, 0.5, 1.0 | wie im 1D-Modell |
| `D` | 0.1 | Diffusionskonstante in \(\ln\alpha\) |
| `seed`, `n_workers` | 0, `None` (= CPU-Zahl) | wie oben |
| `n_ens`, `t_ens` | 20 000, 30.0 | Ensemble für A1; `n_ens` auch für A5 |
| `n_birk`, `T_birk` | 64, 4 000 | Zeitmittel (A3 und Scan in \(D\)) |
| `dt` | 0.02 | Schritt der Trapezregel und der Autokorrelation |
| `n_acf`, `T_acf`, `burn` | 128, 2 000, 40.0 | Autokorrelation (A4) |
| `h` | 0.02 | Gitterweite des Lösers, \(h\ll D/k\) |
| `t_rate` | 25.0 | Endzeit für die Anpassung der Raten (F1) |
| `D_scan` | (0.1, 1.0, 2.0) | je ein Wert aus den drei Bereichen von F3 |

| Kriterium | Vorgehen | Schwelle |
|---|---|---|
| A1 Ensemble-Mittel | \(\alpha\) und \(\ln\alpha\) gegen exakt | \(\lvert z\rvert<3\) |
| A2 Masse | \(M(t)\) im Löser mit \(M_0=1\) bis \(t=60/\lambda\); dazu \(p_\infty\) gegen exakt | \(\lvert M-1\rvert<10^{-3}\) |
| A3 Birkhoff | Zeitmittel von \(\alpha\) und \(\ln\alpha\) gegen exakt und Ensemble; Trapezfehler in `dt` als Angabe | \(\lvert z\rvert<3\) |
| A4 Autokorrelation | Raten gegen \(\lambda+k-D\) (\(\alpha\)) und \(\lambda\) (\(\ln\alpha\)), Fehler über 16 unabhängige Gruppen | \(\lvert z\rvert<3\) |
| A5 Kopplung | Start \(\alpha_0\) gegen \(0.05\,\alpha_0\): \(P(\text{getrennt})\) gegen \(e^{-\lambda t}\) an fünf festen Zeiten | \(\lvert z\rvert<3\) |
| A6 Spektrum | fünf kleinste Eigenwerte im Kasten und im Oszillator | rel. \(10^{-4}\), Ordnung \(2\pm0.1\) in \(h\) |
| A7 Grenzfall \(D\to0\) | \(W_1(\mu_D,\mu_0)\) in \(x\), geschlossene Formel | Steigung \(1\pm0.05\) |
| A8 Simulation gegen Löser | \(W_1\) bei \(t=5\) für \(N=256, 1024, 4096\), je 16 Stichproben | Steigung \(-0.5\pm0.1\) |

F1 und der Scan in \(D\) haben keine Schwelle, sie werden nur ausgegeben.

**Ergebnisse** mit den Standardwerten (Lauf vom 19.12.2026, alle acht Kriterien `OK`):

| Größe | Gemessen | Exakt |
|---|---|---|
| A1 \(E[\alpha]\) | 0.3577 ± 0.0024 | 0.3571 |
| A1 \(E[\ln\alpha]\) | −2.011 ± 0.015 | −2 |
| A2 \(\max\lvert M-1\rvert\) | 6.2e−7 | 0 |
| A3 Zeitmittel von \(\alpha\) | 0.3563 ± 0.0008 | 0.3571 |
| A4 Rate von \(\alpha\) | 1.395 ± 0.007 | 1.4 |
| A4 Rate von \(\ln\alpha\) | 0.508 ± 0.013 | 0.5 |
| A6 max. rel. Fehler (Kasten, Oszillator) | 4.3e−5, 2.8e−5 | 0 |
| A7 Steigung | 0.999 | 1 |
| A8 Steigung | −0.42 | −0.5 |

| F1: Abstand | Rate geschätzt | Rate exakt | Potenz von \(t\) (Soll) |
|---|---|---|---|
| Totalvariation | 0.5011 | 0.5 | −0.46 (−0.5) |
| \(W_1\) in \(\alpha\) | 1.4012 | 1.4 | – |
| \(W_1\) in \(\ln\alpha\) | 0.5000 | 0.5 | – |
| \(\lVert\psi\rVert\) | 3.0021 | 3.0 | −0.25 (−0.25) |
| punktweise bei \(x_0\) | 3.0021 | 3.0 | −0.50 (−0.5) |

| F3: \(D\) | Zeitmittel von \(\alpha\), Median (10–90 %) | \(E_\infty[\alpha]\) | Bereich |
|---|---|---|---|
| 0.1 | 0.357 (0.347 bis 0.365) | 0.357 | Varianz endlich |
| 1 | 0.934 (0.815 bis 1.16) | 1.000 | Mittel endlich, Varianz unendlich |
| 2 | 7.4 (3.79 bis 37.8) | ∞ | kein endliches Mittel |

Die Abstände fallen also mit deutlich verschiedenen Raten, obwohl der Prozess derselbe ist. Bei \(D=1\) streut das
Zeitmittel stark und der Median liegt noch unter dem Grenzwert; \(\ln\alpha\) bleibt in allen drei Fällen unauffällig
(\(\lvert z\rvert\le1.03\)).

**Abbildung `schroedinger.png`:** stationäre Dichte mit Randschicht, drei Raten, Grenzfall \(D\to0\),
Autokorrelation, Kopplung, Birkhoff-Mittel für den Scan in \(D\).

Verwendete API: `LogDiffusionResetGenerator` und die Referenzen `*_ld`, `SchroedingerSolver`,
`LogDiffusionSimulator`, `wasserstein1_direct` (\(W_1\) direkt in \(\alpha\) oder \(x\), nicht in \(\arctan\alpha\)).
Lokale Helfer: `fit_rate` (Rate, auf Wunsch mit Potenz von \(t\)), `acf_rate`, `spectrum_errors`.

!!! warning "Kleine oder große D"
    Der Löser braucht \(\lvert\mu\rvert h/2D\le1\), für die \(\psi\)-Form zusätzlich \(\max\lvert\Phi\rvert\le300\); sonst bricht er
    mit einem `ValueError` ab. `main` braucht \(4D<\lambda+2k\), weil A3 und A4 die Varianz von \(\alpha\) benutzen. Größere
    Werte gehören in `D_scan`.

---

## `plot_schroedinger_3d.py`

3D-Ansicht derselben Lösung über \((x,t)\) mit Start \(\delta_{\alpha_0}\): links die Dichte \(p(x,t)\), rechts die
[Schrödinger-Form](theory.md#schroedinger) \(\psi=e^{-\Phi}p\). \(p\) wandert mit der Drift nach links, \(\psi\) bleibt um
\(x_0\) symmetrisch, weil die Drift nur noch in \(\Phi\) und im konstanten Potential steckt.

| Parameter | Standard | Bedeutung |
|---|---|---|
| `k`, `lam`, `alpha0`, `D` | 1.0, 0.5, 1.0, 0.1 | Modell |
| `t_min` | 0.2 | erste gezeigte Zeit (bei \(t=0\) ist die Lösung ein Dirac-Maß) |
| `t_p`, `t_psi` | 8.0, 2.0 | Endzeit für \(p\) bzw. \(\psi\) |
| `h`, `n_t` | 0.02, 120 | Gitterweite, Zahl der Zeiten |

- Gestrichelt: stationäres Profil. Linie am Boden (nur links): Drift \(x_0-kt\).
- Beide Flächen werden getrennt gerechnet. Das Skript gibt die größte Abweichung von \(p\) gegen die
  Duhamel-Formel und von \(\psi\) gegen \(e^{-\Phi}p\) aus.
- `schroedinger_3d.html` ist drehbar und läuft offline (braucht `plotly` zum Erzeugen, sonst übersprungen).

---

## `yosida.py`

Deterministische Rechnung für das [Modell in \(x=\ln\alpha\)](theory.md#schroedinger), jetzt mit dem Reset im Operator
und mit den Punkten \(\alpha=0\) und \(\alpha=\infty\) als eigenen Zuständen. Auf \(C([0,\infty])\) ist

\[
H=-D\,\partial_x^2-\mu\,\partial_x+\lambda(I-\rho_0),\quad (\rho_0f)(x)=f(x_0),\qquad
H_\nu=\nu H(\nu+H)^{-1}=\nu-\nu^2(\nu+H)^{-1}.
\]

Maße entwickeln sich mit der Transponierten, \(v_t=e^{-tH_\nu^{T}}v_0\). \(\nu\) ist der Yosida-Parameter, \(\lambda\) die Resetrate.

- \(e^{-tH_\nu}=\sum_n e^{-\nu t}\frac{(\nu t)^n}{n!}\bigl[\nu(\nu+H)^{-1}\bigr]^n\) ist eine Poisson-Mischung von
  Übergangsmatrizen: Masse und Positivität gelten für jedes \(\nu\).
- \(H_\nu\) und \(H\) haben dasselbe \(\mu_\infty\). Eigenwerte gehen über in \(\nu E/(\nu+E)\), die Rate also in
  \(\lambda_\nu=\nu\lambda/(\nu+\lambda)\).
- \(\delta_0\) und \(\delta_\infty\) bewegen sich ohne Reset nicht. Deshalb ist \(\lambda\) selbst ein Eigenwert, und
  \(\lVert\mu_t-\mu'_t\rVert=2e^{-\lambda t}\) gilt für diese Starts mit Gleichheit.
- \(\nu(\nu+H)^{-1}\) ist das Abel-Mittel \(\int_0^\infty\nu e^{-\nu t}e^{-tH}dt\). Für \(\nu\to0\) geht es gegen \(\mu_\infty\).
  Das ist die deterministische Fassung der Ergodizität.
- Auf dem Gitter ist \(H\) schon beschränkt und \(e^{-tH}\) direkt berechenbar. Die Yosida-Approximation ist hier
  Untersuchungsgegenstand, kein notwendiger Rechenschritt.

| Parameter | Standard | Bedeutung |
|---|---|---|
| `k`, `lam`, `alpha0`, `D` | 1.0, 0.5, 1.0, 0.1 | Modell, \(D=\sigma^2/2\) |
| `sign` | +1 | Pareto-Drift nach \(\infty\); −1 ist die Drift nach 0 |
| `N`, `L_short`, `L_long` | 10 000, 6.0, 44.0 | Zustände, Kasten gegen und in Driftrichtung |
| `t`, `nus` | 4.0, (32, 128, 512, 2048) | Zeit und Yosida-Parameter für Y3 |
| `seed`, `n_workers`, `n_ens` | 0, `None`, 65 536 | nur für die Simulation (Y7 und Abbildung) |

| Kriterium | Schwelle |
|---|---|
| Y1 Masse und Positivität, \(e^{-tH_\nu}\) und Euler bis \(t=60/\lambda\) | 1e−8; −1e−12 |
| Y2 \(\mu_\infty\): beide Exponenten; Dichte, \(v_0\), \(v_\infty\); Invarianz unter \(e^{-tH_\nu}\) | rel. 1e−3; 1e−2; 1e−9 |
| Y3 Fehler in \(\nu\) (TV und \(W_1\)); Verhältnis Yosida zu Euler rückwärts | Steigung \(-1\pm0.1\); \(2\pm0.1\) |
| Y4 Eigenwerte von \(H\) und \(H_\nu\); Vergleich mit dem Kontinuum | 1e−6; rel. 1e−3 |
| Y5 TV für \(\delta_\infty\) gegen \(\delta_0\); zwei Dirac-Starts gegen exakt | rel. 1e−8; 1e−2 |
| Y6 Abel-Mittel für \(\nu\to0\), Schranke \(2\nu/(\nu+\lambda)\) | Steigung \(1\pm0.01\) |
| Y7 Simulation: \(E[\ln\alpha]\) und Verteilungsfunktion; \(W_1\) gegen \(N\) | \(\lvert z\rvert<3\); Steigung \(-0.5\pm0.1\) |
| Y8 \(E[\ln\alpha_t]\) mit Rate \(\lambda_\nu\) | rel. 1e−3 |

!!! warning "Grenzen"
    - \(v_0\) und \(v_\infty\) enthalten die Masse, die den Kasten verlassen hat, nicht nur Masse genau in \(0\) und \(\infty\).
    - Relativ genau sind sehr kleine Gewichte nur in `stationary_weights`. In `evolve_exact` gilt ~1e−16 absolut.
    - \(H\) ist nicht normal. Dichte Eigenwertrechnungen sind nur in kleinen Kästen verlässlich (Kondition \(\sim e^{kL/2D}\)).

---

## `yosida_planar.py`

Dasselbe wie [`yosida.py`](#yosidapy) für die [2D-Spirale mit Diffusion](theory.md#planar-diffusion) auf
\(\hat{\mathbb R}^2\cong S^2\), mit einem Zustand für \(\infty\) und Reset in \(\mathcal N(x_0,v_0I)\), \(v_0>0\).

**Rechenaufwand.** Drift und Diffusion sind drehsymmetrisch, die Winkelmoden \(e^{im\theta}\) entkoppeln. Der Reset koppelt sie
nur über die Gesamtmasse, und die ist je Resolventenschritt im Voraus bekannt. Ein Schritt ist deshalb ein
Tridiagonalsystem mit \((M+1)J+1\) Unbekannten (Standard rund 97 500), keine 2D-Faktorisierung.

**Zufällige Uhr.** \(e^{-tH_\nu}=E[e^{-\tau H}]\) mit \(E\tau=t\) und \(\operatorname{Var}\tau=2t/\nu\); Euler rückwärts hat
\(\operatorname{Var}\tau=t/\nu\), daher der halbe Fehler. Bei der Spirale verschmiert die Uhr vor allem den Winkel. Der Mittelwert hat zu
\(E=\lambda+k-i\omega\) die Rate \(\nu E/(\nu+E)\): Yosida ändert Dämpfung **und** Frequenz.

**Teilergebnisse.** Die Rechnungen laufen parallel mit Fortschrittsbalken. Jede wird sofort in `data/yosida_planar/` gespeichert
und beim nächsten Lauf geladen, auch nach einem Abbruch. Bei anderen Parametern oder geändertem Löser wird neu gerechnet,
mit `--neu` immer. Alte Dateien werden nicht gelöscht; das Verzeichnis darf jederzeit weg.

| Parameter | Standard | Bedeutung |
|---|---|---|
| `k`, `omega`, `lam`, `D`, `x0` | 1.0, 3.0, 0.5, 0.05, (1.0, 0.0) | wie in `planar_diffusion.py` |
| `v0`, `other` | 0.01, (−0.3, 0.4) | Varianz beim Reset, Mitte des zweiten Startpakets |
| `J`, `M` | 1500, 64 | Ringe, höchste Winkelmode (nötig etwa \(6\lvert x_0\rvert/\sqrt{v_0}\)) |
| `t`, `nus` | 1.0, (32, 128, 512, 2048) | Zeit und \(\nu\) für Z3 |
| `nus_low` | (0.5, 2, 16) | \(\nu\) für Z4 und Z5 |
| `n_ens`, `t_ens`, `seed`, `n_workers` | 20 000, 30.0, 0, `None` | Simulation für Z7, Prozesse |
| `R_tail`, `J_tail` | 1e6, 4000 | logarithmisches Gitter für Z8 |

| Kriterium | Schwelle |
|---|---|
| Z1 Masse; negative Masse durch Abschneiden der Moden | 1e−8; 1e−6 |
| Z2 \(\mu_\infty\) gegen Gauß-Kamm (TV), Ordnung in \(h\), Momente; alle Starts bei \(t=60/\lambda\) | 1e−3, \(2\pm0.2\), 1e−3; 1e−8 |
| Z3 Fehler in \(\nu\) gegen Gauß-Kamm; Yosida zu Euler | Steigung \(-1\pm0.1\); \(2\pm0.1\) |
| Z4 \(E[z_t]\), \(E\lvert z_t\rvert^2\) mit \(\nu E/(\nu+E)\) | 1e−3 |
| Z5 TV von \(\delta_\infty\) gegen das Resetpaket: \(2e^{-\nu\lambda t/(\nu+\lambda)}\) | rel. 1e−6 |
| Z6 Abel-Mittel für \(\nu\to0\) | Steigung \(1\pm0.01\) |
| Z7 Simulation: Momente und radiale Verteilungsfunktion | \(\lvert z\rvert<3\) |
| Z8 `sign = +1`: \(P(\lvert x\rvert>r)\sim r^{-\lambda/k}\), \(v_\infty\), extrapoliert aus `J_tail` und `2·J_tail` Ringen | rel. 1e−3; 5e−3 |

!!! warning "Grenzen"
    - \(v_0=0\) geht nicht: \(\mu_\infty\) ist dann bei \(x_0\) unbeschränkt und die Modenreihe konvergiert zu langsam.
    - Für `sign = +1` ist nur die radiale Verteilung geprüft (\(m=0\)). Auf dem logarithmischen Gitter ist das Verfahren in \(r\)
      nur erster Ordnung, die Spiralarme würden weit außen verschmieren. Der Exponent wird mit der Ringbreite \(\delta\) zu
      \(\frac{\lambda}{k}\bigl(1-\delta(1+\frac{\lambda}{2k})\bigr)\), deshalb extrapoliert Z8 aus zwei Gittern:
      \(P\approx P_{2J}^2/P_J\).

---

## `yosida_planar_sphere_3d.py`

Interaktive Ansicht der Yosida-Approximation auf der Riemann-Sphäre, Aufbau und Bedienung wie
[`planar_diffusion_sphere_3d.py`](#planar_diffusion_sphere_3dpy). Braucht `plotly`; die HTML-Datei läuft offline.

- Schaltflächen: \(\nu=1,4,16,64\) (`nus`) und \(\nu\to\infty\), also \(e^{-tH}\) als Gauß-Kamm; Drift nach 0 oder nach \(\infty\).
- Start im Resetpaket \(\mathcal N(x_0,v_0I)\), \(D=0{,}05\), \(v_0=0{,}01\).
- Anzeige zusätzlich: MMD zu \(e^{-tH}\) bei gleichem \(t\) und die zufällige Uhr \(t\pm\sqrt{2t/\nu}\). Der Anteil ohne Reset ist
  \(e^{-\nu\lambda t/(\nu+\lambda)}\).
- „Beispielbahn": eine Bahn von \(e^{-tH}\) bis zur Uhrzeit \(\tau(t)\), das Teilchen steht bei \(X_{\tau(t)}\) und springt.
  Zufallsstrom der Uhr: `spawn_key=(i, 5)`.
- Kontrollen vor dem Schreiben: Masse (5e−3), \(\mu_\infty\) aus der Resolvente gegen den Gauß-Kamm (rel. 3e−2), Abstand zu
  \(e^{-tH}\) fällt mit \(\nu\). Bei Verletzung bricht das Skript ab.
- Teilergebnisse in `data/yosida_planar/` (rund 270 MB), `--neu` rechnet neu.
- **CI:** `.github/workflows/yosida_planar.yml` rechnet bei jedem Push auf `main`, der Modell, Löser oder
  diese Skripte ändert (oder von Hand über „Run workflow"), erst `yosida_planar.py` (bricht ab, wenn ein
  Kriterium Z1–Z8 auffällig ist), dann diese Ansicht. HTML und Zusammenfassung werden nach
  `docs/interactive/` committet, nur wenn sich etwas geändert hat. Teilergebnisse liegen im Actions-Cache.
- **GitHub Pages:** `.github/workflows/pages.yml` läuft nur im öffentlichen Repo `dcflow_public`. Bei einem Push auf
  `main`, der `docs/interactive/` oder `pages/` ändert (oder von Hand), veröffentlicht es die Ansicht mit der Startseite
  `pages/index.html`, ohne selbst zu rechnen: <https://vndz2rjydk-lab.github.io/dcflow_public/>
  (Ansicht direkt unter `…/dcflow_public/yosida_planar_sphere_3d.html`). Einmalig in `dcflow_public`:
  Settings → Pages → Source „GitHub Actions".

---

## `quantum.py`

Gedämpfter Oszillator mit Reset (siehe [Quantenmodell](theory.md#das-quantenmodell)) für drei
Resetzustände: A kohärent, B Fock \(\lvert1\rangle\), C gerade Katze.

| Parameter | Standard | Bedeutung |
|---|---|---|
| `k`, `omega`, `lam` | 1.0, 3.0, 0.5 | Dämpfung, Drehfrequenz, Resetrate |
| `alpha0`, `alpha_cat` | 1.0, 2.0 | Amplitude für A bzw. C |
| `lam_wigner` | 4.0 | Resetrate der Wigner-Bilder (oberhalb der Schwelle \(2k\)) |
| `n_ens`, `t_ens` | 10 000, 20.0 | Ensemble |
| `n_birk`, `T_birk` | 64, 5 000 | Zeitmittel |
| `seed`, `n_workers` | 0, `None` | wie oben; Zeitmittel benutzen `seed + 1` |

| Kriterium | Vorgehen | Schwelle |
|---|---|---|
| Q1 Mittel | \(\langle a\rangle,\langle n\rangle,\langle\Pi\rangle\) aus Trajektorien gegen exakt | \(\lvert z\rvert<3\) |
| Q2 Zustand | Spur, Positivität, Hermitezität bis \(t = 60/\lambda\) | 1e−10 |
| Q3 Birkhoff | Zeitmittel gegen exakt und Ensemble, Fehler über unabhängige Trajektorien | \(\lvert z\rvert<3\) |
| Q4 Korrelation | Rate \(\lambda+k\), Frequenz \(\omega\) aus der Quantenregression | rel. 1e−6 |
| Q5 Klassischer Anschluss | \(\rho_t\) gegen den Dirac-Kamm aus `SemiGroupEvolution`; HS² gegen MMD² | 1e−8; 1e−10 |
| Q6 Spektrum | Eigenwerte von \(L\) (\(N=8\)) | 1e−8 |
| Q7 Abstände | Spurabstand für \(\Delta=6\), Übergang \(\lambda\to\lambda+k\); Husimi-\(W_1\) gegen \(\lvert\Delta\rvert e^{-(\lambda+k)t}\) | rel. 1e−6; 1e−4 |
| Q8 Nichtklassisch | Nulldurchgang von \(W_\infty(0)\) bei \(\lambda=2k\), Interferenzfaktor, Katze gegen Mischung | 1e−8 |

`plot_wigner` zeichnet \(W_\infty\) für Fock-Reset, Katzen-Reset und die klassische Mischung.

---

## `quantum_wigner_3d.py`

Interaktive 3D-Fläche \(W_t(x,y)\) mit Start im Resetzustand, \(\rho_0=\lvert\varphi_0\rangle\langle\varphi_0\rvert\),
und Relaxation gegen \(W_\infty\). Braucht `plotly`; die HTML-Datei läuft offline.
Dargestellt ist \(W\) und nicht \(\psi\), weil \(\rho_t\) für \(t>0\) im Allgemeinen gemischt ist.

- Schaltflächen: Resetzustand (Katze, Fock \(\lvert1\rangle\), kohärent) und Resetrate (`lams`, Standard
  0.5 und 4.0, also unter und über der Fock-Schwelle \(2k\)).
- Zeitregler und Start/Pause (Leertaste), \(t\in[0, 4]\), frühe Zeiten feiner aufgelöst.
- Blau \(W>0\), orange \(W<0\). Darunter dieselben Werte als Karte, dazu die klassische Bahn
  \(\alpha_0e^{(-k+i\omega)t}\) ohne Reset.
- Anzeige je Zeit: \(\min W\), Negativität \(\int\max(-W,0)\,dx\,dy\), Parität \(\langle\Pi\rangle\).
- Das Skript bricht ab, wenn \(\int W=1\), \(W(0)=\tfrac2\pi\langle\Pi\rangle\) oder
  \(\lvert W\rvert\le\tfrac2\pi\) verletzt ist.

---

## `proton.py`

[Proton im Doppelminimum](theory.md#proton-im-doppelminimum) mit Reset in \(\lvert L\rangle\) (L) oder
in die Überlagerung (S); Vergleich mit der klassischen Mischung.

| Parameter | Standard | Bedeutung |
|---|---|---|
| `barrier`, `a` | 250 meV, 0.35 Å | Barriere, halber Muldenabstand |
| `n_levels` | 12 | Niveaus |
| `lam_rel`, `gamma_rel` | 0.3, 0.2 | \(\lambda/\Delta\), \(\gamma/\Delta\) |
| `phi` | \(\pi/2\) | Phase der Überlagerung |
| `n_ens`, `n_birk`, `T_birk` | 10 000, 64, 5 000 | Ensemble, Zeitmittel (\(T\) in \(1/\Delta\)) |

| Kriterium | Schwelle |
|---|---|
| P1 Gitterkonvergenz der Eigenwerte und der Aufspaltung | rel. 1e−7 |
| P2 Spur, Positivität, Hermitezität | 1e−10 |
| P3 Zwei-Niveau-Löser gegen exakte Bloch-Formeln | 1e−10 |
| P4 \(z_\infty(\varphi)\) gegen exakt; Mischung symmetrisch | 1e−10; 1e−8 |
| P5 Frequenz aus dem Spektrum (Ende bei \(\Gamma=2\Delta\)), Korrelation | 1e−7; 1e−10 |
| P6 Trajektorien gegen Löser | \(\lvert z\rvert<4\) (24 Vergleiche) |
| P7 Birkhoff gegen Löser und Ensemble | \(\lvert z\rvert<4\) (12 Vergleiche) |
| P8 Abschneidung \(N\) gegen \(N+4\) | 1e−2 |

---

## `proton_wigner_3d.py`

Interaktive 3D-Fläche \(W_t(x,p)\) des Protons mit Start im Resetzustand. Braucht `plotly`; die
HTML-Datei läuft offline.

- Schaltflächen: Resetzustand (Überlagerung, \(\lvert L\rangle\), Mischung), Stoßrate \(\gamma/\Delta\)
  (0, 0.2, 1) und Resetrate \(\lambda/\Delta\) (0.1, 0.5).
- Zeitregler und Start/Pause (Leertaste), \(t\Delta\in[0, 20]\), darüber \(P_R(t)\) mit stationärem Wert.
- Blau \(W>0\), orange \(W<0\). Darunter dieselben Werte als Karte mit der klassischen Separatrix
  \(H=V_b\). An den Rückwänden (skaliert): Orts- und Impulsdichte, \(V(x)\).
- Anzeige je Zeit: \(P_R\), Kohärenz \(2\lvert\rho_{LR}\rvert\), Reinheit, \(\min W\), Negativität.
- Das Skript bricht ab, wenn Normierung, Ortsdichte, \(\lvert W\rvert\le1/\pi\), die Abschneidung
  (\(N\) gegen \(N+4\)) oder die im Browser gebildete Summe außerhalb der Toleranz liegt.

---

## `stationary.py`

Vier Panels zu \(\mu_\infty\): Dichte log-log gegen Histogramme (Ensemble und Aufenthaltsmaß),
Verteilungsfunktion samt \(W_1\), der Gauß-Laguerre-Kamm selbst, Form von \(\rho_\infty\) für
\(\lambda/k\in\{0.25,\dots,4\}\).
Parameter wie oben plus `T_path` (4 000) und `n_comb` (12, Knoten des gezeigten Kamms).
Helfer: `log_hist`, `ecdf`.

---

## `run.py`

Relaxation von \(\delta_{\alpha_0}\) zu \(\mu_\infty\): MMD und \(W_1\) (in \(z=\arctan\alpha\)) für
\(t\in[0.5, 15]\), mit Schranken \(2e^{-\lambda t}\) bzw. \(\alpha_0 e^{-\lambda t}\).
Parameter: `sign` (−1), `n_nodes` (1024). Gibt zusätzlich \(W_1\)(MC, Quadratur) bei \(t=5\) aus.

---

## `weak_convergence.py`

\(\lvert\mu_t(f)-\mu_\infty(f)\rvert\) für \(f=\arctan\) und \(f=1/(1+\alpha)\): exakt per `scipy.integrate.quad`
(`exact_mu_t`, `exact_mu_inf`) und aus der Dirac-Simulation, gegen \(2\lVert f\rVert e^{-\lambda t}\).
Parameter: `sign`, `t_max` (12). Wird für `sign = +1` und `−1` aufgerufen.

!!! warning "Ausgabedatei"
    Beide Aufrufe schreiben nach `results/weak_convergence.png`; der zweite (`sign = −1`) überschreibt den ersten.

---

## `plot_weak_star.py`

Schwach*-Konvergenz \(\mu_t\to\mu_\infty\) auf \(\hat{\mathbb R}\cong S^1\) (\(\theta = 2\arctan\alpha\)):
(a) Atome auf einem Zylinder, (b) Verteilungsfunktionen gegen exaktes \(F_\infty\) (`exact_cdf_inf`,
beide Vorzeichen), (c) Paarungen mit \(f\in C_0(\mathbb R)\) und \(f\in C(\hat{\mathbb R})\),
(d) reiner Transport ohne Reset: vager Limes 0 gegen schwachen Limes \(\delta_\infty\).
Parameter: `sign` (+1), `t_max` (12), `n_snap` (7). Helfer: `bump`, `ramp`, `to_circle`, `cdf_on_circle`.

---

## `plot_circle.py`

Bahn eines einzelnen Atoms \(\alpha_0 e^{kt}\) auf \(S^1\) mit Masse \(e^{-\lambda t}\) (nur `sign = +1`).
Parameter: `t_max` (12).

---

## `validation_cern_protons.py`

!!! success "Ergebnisse"
    Ausführliche Auswertung mit allen Zahlen: [Validierung (ALICE-Protonen)](validation.md).
    Kurz: ab \(p_T \gtrsim 4\) GeV gemeinsames \(\lambda/k = 4.42 \pm 0.02 \pm 0.03\) in allen zehn
    Multiplizitätsklassen; über den vollen Bereich verworfen.

Ensemble-Vergleich (keine Ergodizität): das stationäre Maß der `sign = +1`-Variante ist die
Pareto-Verteilung \(P(p>a)=(a/p_0)^{-r}\), \(r=\lambda/k\). Mit \(\alpha=p_0/p\) ist das das
`sign = −1`-Modell mit \(\alpha_0=1\), also gelten \(F_\infty(a)=a^r\) und
\(E_\infty[\alpha^q]=r/(r+q)\) aus `model/generators.py`. Beobachtbar ist nur \(r\) (mit Abschneidung
zusätzlich \(kt\)), nicht \(k\), \(\lambda\) einzeln. Plan: `validation-chat.txt` (außerhalb des Repositorys), Abschnitt 3.
Kommandozeile statt `main(...)`-Parametern:

| Option | Standard | Bedeutung |
|---|---|---|
| `--list YAML` | – | Spalten und Qualifier einer HEPData-Tabelle anzeigen |
| `--table YAML …` | – | HEPData-Tabelle(n) (Download „YAML“) |
| `--column` | 0 | abhängige Variable, oder `all` (alle Spalten aller Tabellen, mit Universalitätstest für \(r\)) |
| `--syst-label LABEL` | alle | nur diese systematischen Fehler (wiederholbar); ALICE: `"full syst."` |
| `--show` | 0 | welche Spalte in Spektrum und Pulls gezeigt wird |
| `--invariant` | aus | Werte sind \(\frac{1}{2\pi p_T}\frac{d^2N}{dp_T\,dy}\) (Umrechnung mit Binmitte) |
| `--ptmin`, `--ptmax` | 3, ∞ | Tail-Bereich in GeV |
| `--syst-corr` | 0 | Korrelation \(\rho\) der systematischen Fehler (0 und ≈1 klammern ein) |
| `--tracks FILE`, `--p0` | –, 3 | ungebinnte \(p_T\)-Werte einzelner Spuren (ohne Effizienzkorrektur) |

| Teil | Vorgehen | Verwendete API |
|---|---|---|
| A Modell | PDMP-Ensemble `sign = +1`, \(T=40/\lambda\): Hill-Schätzer, Momente, KS/AD mit Bootstrap, \(W_1\) in \(\arctan\alpha\) gegen \(\mu_\infty\) – muss bestehen | `PDMPSimulator.ensemble_paths`, `hill_estimate`, `hill_plot`, `pareto_gof`, `Observables.wasserstein1`, `stationary_measure` |
| A Kontrolle | Tsallis-Stichprobe (\(n=7\), \(C=0.18\) GeV) – muss durchfallen (Hill-Index driftet) | dieselben |
| B HEPData | χ² mit Kovarianz für Pareto (Mehrfachstart), Pareto mit Abschneidung \(p_{\max}=p_0e^{kt}\), Tsallis; AIC auf demselben Bereich; lokaler Index \(r(p_{T,\min})\); mit `--column all` Universalität von \(r\) und Einsatz des Potenzgesetzes je Spalte | `load_hepdata_table`, `invariant_to_dndpt`, `spectrum_covariance`, `fit_binned`, `*_shape`, `power_law_onset` |
| C Spuren | wie A für gemessene Werte | wie A |

Daten in `data/validation/cern/` (nie committen):

| HEPData | Inhalt | Verwendung |
|---|---|---|
| `ins1784041` (ALICE, pp 13 TeV) | Tabellen 5, 6: \(p+\bar p\), \(\frac{d^2N}{dy\,dp_T}\), 0.3–20 GeV, V0M-Klassen I–X; Fehler `stat`, `full syst.`, `unc. syst.` (Teil von `full syst.`) | Hauptdatensatz: Tail-Fit und Universalität von \(r\) |
| `ins1608166` (CMS, pp 13 TeV) | \(\pi, K, p\) über \(dE/dx\), 0.1–1.7 GeV, auch Multiplizitätsklassen | nur voller Bereich (kein Tail) |
| `ins1123117` (CMS, pp 0.9/2.76/7 TeV) | wie oben, ältere Energien | nur voller Bereich |

```bash
python experiments/validation_cern_protons.py \
    --table data/validation/cern/HEPData-ins1784041-v1/Table_5.yaml \
            data/validation/cern/HEPData-ins1784041-v1/Table_6.yaml \
    --column all --syst-label "full syst." --ptmin 3
```

## Tsallis aus dem Pareto-Modell: `experiments/tsallis_modulated.py`

Herleitung: [Tsallis aus dem Pareto-Modell](tsallis.md). Affine Drift \(v = k(\alpha + c)\) (Knie) und Raten
\((k_j, \lambda_j)\), die mit einer Markov-Umgebung wechseln. Ausgabe `results/tsallis_modulated.png`,
`results/tsallis_modulated_summary.txt`.

| Option | Standard | Bedeutung |
|---|---|---|
| `--table YAML …` | – | HEPData-Tabellen, alle Spalten (ALICE Tabellen 5, 6) |
| `--syst-label`, `--syst-corr` | alle, 0 | wie bei `validation_cern_protons.py` |
| `--ptmin`, `--ptmax` | 0.3, ∞ | Fitbereich in GeV (Standard: voller Bereich) |
| `--show` | 0 | Spalte für Spektrum und Pulls |
| `--skip-synthetic` | aus | Teil A überspringen |
| `--no-joint` | aus | gemeinsamen Fit B3 überspringen |
| `--workers` | `os.cpu_count()` | Prozesse für die Fits (Ergebnis unabhängig davon) |
| `--rh-min`, `--rh-max` | 0.5, 7 | Bereich des Profils \(\chi^2(r_h)\) (Schritt 0.25) |
| `--suffix` | – | Anhang an die Ausgabedateien (z. B. `_full`), damit Läufe sich nicht überschreiben |

| Teil | Vorgehen | Verwendete API |
|---|---|---|
| A1 affin | Konjugation (Kamm = verschobener Pareto-Kamm), Kamm und Duhamel gegen exakt, PDMP-Ensemble (KS) | `AffineDriftResetGenerator`, `shift_measure`, `stationary_measure`, `SemiGroupEvolution`, `PDMPSimulator` |
| A2 moduliert | zwei Regime für \(\lambda\): Ensemble gegen \(\pi e^{uB}\mathbf 1\) (KS), Kamm gegen Momente, Grenzfälle langsam/schnell | `ModulatedAffineGenerator`, `ModulatedPDMPSimulator`, `stationary_measure_modulated`, `superstatistic_survival`, `fast_switching_index` |
| B1 frei | voller Bereich je Klasse: M1 \((r, c)\), M2 \((r_h, \Delta, \lg\pi_h, \lg s, T_s)\) mit \(c = T_s(r_s+1)\), Tsallis; χ², AIC, Parameter an Schranken; zweiter Durchgang für M2 mit Starts aus den Nachbarklassen | `fit_binned`, `stationary_density_affine`, `stationary_density_modulated` |
| B2 lokal | \(r_\text{loc}\) bei 5, 10, 15 GeV gegen 4.42 | `local_index` |
| B3 gemeinsam | ein hartes Regime \(r_h\) für alle Klassen: Profil \(\chi^2(r_h)\) (parallel über Klassen), Fehler aus \(\Delta\chi^2 = 1\), Universalitätstest \(\Delta\chi^2\) mit Klassen − 1 Freiheitsgraden (nur mit `unc. syst.` gültig) | `fit_binned`, `ModulatedAffineGenerator.two_state` |

```bash
T5=data/validation/cern/HEPData-ins1784041-v1/Table_5.yaml
T6=data/validation/cern/HEPData-ins1784041-v1/Table_6.yaml
python experiments/tsallis_modulated.py --table $T5 $T6 --syst-label "unc. syst." --skip-synthetic
python experiments/tsallis_modulated.py --table $T5 $T6 --syst-label "full syst." --syst-corr 0.5 \
    --skip-synthetic --suffix _full
```

## `tsallis_sphere_3d.py`

Interaktive Ansicht der Maßentwicklung \(\mu_t \to \mu_\infty\) der an die ALICE-Protonen angepassten Modelle
([Tsallis aus dem Pareto-Modell](tsallis.md), Parameter aus Lauf 3, „full syst.“) auf der Riemann-Sphäre, gleiche
Darstellung wie [`yosida_planar_sphere_3d.py`](#yosida_planar_sphere_3dpy). Ebene = Transversalimpuls
\(p_T\in\mathbb R^2\) in GeV, Südpol \(p_T = 0\) (Reset), Nordpol \(p_T=\infty\); gezeigt wird das Bildmaß unter
\(E = m_T - m \mapsto p_T\). Nach jedem Reset ist die Richtung gleichverteilt (Strom `spawn_key=(i, 7)`), \(\mu_t\)
also drehsymmetrisch. Zeit in \(1/k\).

| Auswahl | Werte |
|---|---|
| Modell | Tsallis (eine Phase, M1) Klasse I und X; λ wechselt (M2) Klasse I, V, X |
| Start | alle bei \(p_T = 0\); Ring bei \(p_T = 3\) GeV |

Rechnung: eine Phase als Duhamel-Kamm (6000 Knoten, `SemiGroupEvolution`), λ wechselt als Lagrange-Ensemble
(`ModulatedPDMPSimulator`, 40 000 exakte Bahnen), \(t=\infty\) exakt aus \(P_\infty(E>e)\) zellweise. Kontrollen vor
dem Schreiben: Masse, MMD\((t_{\max})\le 0.1\,\)MMD\((0)\), Gauß-Laguerre-Kamm von \(\mu_\infty\) gegen \(E[\alpha+c]\),
Ensemble gegen Duhamel-Kamm (eine Phase). Ausgabe `results/tsallis_sphere_3d.html` (offline, braucht `plotly`) und
`results/tsallis_sphere_3d_summary.txt` (Kontrollen, eine Zeile je Fall).

```bash
python experiments/tsallis_sphere_3d.py
```

- **CI:** `.github/workflows/tsallis_sphere.yml` läuft bei jedem Push auf `main`, der das Tsallis-Modell, die benutzten
  Löser oder diese Skripte ändert (oder von Hand über „Run workflow"). Erst `tests/test_tsallis.py`, dann diese
  Ansicht (bricht ab, wenn eine Kontrolle verletzt ist). HTML und Zusammenfassung werden nach `docs/interactive/`
  committet, nur wenn sich etwas geändert hat. Messdaten braucht die CI nicht, die Fitparameter stehen im Skript;
  nach einem neuen Fit `MODELS` in `tsallis_sphere_3d.py` von Hand nachziehen.
- **GitHub Pages:** `pages.yml` veröffentlicht die Ansicht in `dcflow_public` zusammen mit der Yosida-Ansicht
  (Startseite `pages/index.html`, direkt unter `…/dcflow_public/tsallis_sphere_3d.html`).
