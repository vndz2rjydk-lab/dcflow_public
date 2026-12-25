# dcflow-Projekt

## Ziel
Numerische Untersuchung einer Yosida-Halbgruppe als stückweise deterministischer
Prozess: Modellierung mit Dirac-Kämmen im Raum M(R) mit Prädualraum C_0(R) als
Lagrange-Simulation, Untersuchung mit RKHS (Reproducing Kernel Hilbert Spaces)
und Wasserstein Metrik. Ziel ist es, die Ergodizität zu untersuchen (Birkhoff).

## Modell
∂_t ρ = k ∂_α(αρ) − λρ + λ δ(α − α0)   auf (0, α0]

Umformung ohne Delta (Erhaltungsform):
- Fluss F = −k α ρ, Gleichung ∂_t ρ + ∂_α F = −λ ρ auf (0, α0)
- Einstrom bei α0 (Dirichlet): ρ(α0, t) = λ / (k α0), konstant in der Zeit
- Bei α = 0: F = 0

Exakte Referenzen:
- Stationäre Dichte: ρ∞(α) = (λ/k) α0^(−λ/k) α^(λ/k − 1)
- Stationärer Mittelwert: E[α] = α0 λ / (λ + k)
- Masse: dM/dt = λ(1 − M), also M(t) = 1 + (M0 − 1) e^(−λt) → 1
- Momente: E∞[α^p] = α0^p λ / (λ + p k), Verteilungsfunktion F∞(a) = (a/α0)^(λ/k)
- Lösung (Duhamel): μ_t = e^(−λt) φ_t#μ0 + ∫_0^t λ e^(−λu) δ_{φ_u(α0)} du
- Autokorrelation (stationär): Corr(α_0, α_τ) = e^(−(λ+k)τ), τ_int = 1/(λ+k)
- Zeitmittel-Streuung: Var[(1/T)∫_0^T α ds] ≈ 2 τ_int Var∞[α] / T
- Synchrone Kopplung (gleiche Resetzeiten): P(nicht verschmolzen) = e^(−λt),
  E|α_t − α'_t| = |α0 − α0'| e^(−(λ+k)t); daraus W1(μ_t, μ'_t) ≤ W1(μ0, μ0') e^(−(λ+k)t)
  für Dirac-Starts.
Die exakten Referenzen stehen in model/generators.py (nur sign = −1).

## Offene Annahmen (vor dem Weiterrechnen bestätigen)
- Vorzeichen: Drift nach links, v = −kα (Code: sign = −1; sign = +1 ist die
  Pareto-Variante auf [α0, ∞] für die Schwach*-Plots)
- Gebiet (0, α0]
- Kein Diffusionsterm (ist die Gleichung eine reine Transportgleichung?)
- „Kohärenz" ist umgesetzt als (a) zeitliche Kohärenz: Autokorrelation, τ_int,
  Spektrum, und (b) Kopplung zweier Startpunkte mit gleichem Zufall.
  Falls etwas anderes gemeint ist (kohärente Mengen, spektrale Kohärenz zweier
  Observablen), anpassen.

## Korrekturen zu früheren Notizen
- Die Reset-Rate ist λ (konstant), nicht λ M(t). Der Quellterm liefert Masse λ pro Zeit.
  Umgesetzt in SemiGroupEvolution: Quellanteil ohne Faktor M0 (vorher M0·c),
  MC-Gewichte M0/N ohne Reset, 1/N mit Reset. Für M0 = 1 ändert sich nichts.
- Der Reset ist als Einstrom-Randbedingung umgesetzt, nicht als nichtlokale Bedingung.
- stationary_measure benutzte e^(−kU) unabhängig vom Vorzeichen. Jetzt über g.flow.
- experiments/run.py: Referenz war evolve(μ0, 60/λ) mit 64 Legendre-Knoten. Der grobe
  Kamm erzeugte ein Plateau in W1/MMD. Jetzt stationary_measure (Gauß-Laguerre).

## Stand des Codes
- model/: DiracMeasure, DriftResetGenerator, stationary_measure, exakte Referenzen.
- solvers/semigroup.py: Dirac-Kamm-Evolution (Quadratur und MC), affin, mit Quelle.
- solvers/trajectories.py: PDMPSimulator, Lagrange-Trajektorien mit exakten
  Resetzeiten, exakte Zeitintegrale ∫α^p ds, parallel über ProcessPoolExecutor.
- analysis/observables.py: MMD (RKHS) und W1 in z = arctan α.
- analysis/ergodicity.py: Ensemble-/Birkhoff-Mittel, Batch-Means, Aufenthaltsmaß,
  W1 gegen exakte Verteilungsfunktion, Autokorrelation, τ_int, Spektrum, Kopplung.
- experiments/ergodicity.py: Abnahmekriterien 1–4. Ausgabe results/ergodicity.png
  und results/ergodicity_summary.txt.
- 2D (R̂² ≅ S², Riemann-Sphäre): model/planar.py (LinearDriftResetGenerator2D,
  Spirale A = s·k·I + ωJ, exakte Referenzen über Resolvente und Lyapunov-Gleichung),
  PlanarPDMPSimulator, DiracMeasure mit Atomen der Form (n, 2), SphereRFF (MMD mit
  Gauß-Kern auf S² über Fourier-Merkmale). μ∞ ist hier singulär (Spiralbahn von x0).
  experiments/ergodicity_2d.py: Kriterien 1–4 in 2D plus 3D-Plot von μ∞
  (results/ergodicity_2d.png, results/stationary_2d_3d.png).
- 2D mit Diffusion (eigene Klasse, das Modell ohne Diffusion bleibt unverändert):
  ∂_t ρ = −∇·(Axρ) + DΔρ − λρ + λN(x0, v0 I). model/planar_diffusion.py
  (PlanarDiffusionResetGenerator, GaussianComb, Referenzen *_pd),
  solvers/planar_diffusion.py (GaussianCombSolver), PlanarDiffusionSimulator in
  solvers/trajectories.py (Rauschen: spawn_key=(i, 4)), analysis/planar_diffusion.py
  (PlanarRFF, komplexe Autokorrelation). D = k/4, v0 = 1/4 ist die Wigner-Gleichung des
  Quantenmodells mit kohärentem Reset. experiments/planar_diffusion.py: Kriterien B1–B8.
  experiments/planar_diffusion_sphere_3d.py: interaktive Ansicht von μ_t auf S² (HTML).
- Quantenmodell (Konzept: quantum.txt auf Branch schroedinger): gedämpfter Oszillator mit
  Reset in φ0, dρ/dt = iω[n,ρ] + 2k(aρa† − ½{n,ρ}) + λ(|φ0><φ0| Tr ρ − ρ), Temperatur 0,
  nur Tr ρ = 1. model/quantum.py (QuantumResetGenerator, Zustände, Referenzen *_q),
  solvers/lindblad.py (LindbladSolver, ohne Zeitschritt), QuantumJumpSimulator in
  solvers/trajectories.py (Verlustzeiten: spawn_key=(i, 2)), analysis/quantum.py
  (Spur-/HS-Abstand, MMD, Wigner, Husimi; W1 nur über Husimi-Randverteilungen).
  Kohärenter Reset = klassisches 2D-Modell plus Vakuumrauschen 1/4.
  experiments/quantum.py: Kriterien Q1–Q8 (docs/experiments.md).
- Proton im Doppelminimum: model/proton.py (ProtonDoubleWell per Sinc-DVR,
  ProtonResetGenerator, Zwei-Niveau-Referenzen *_tls), solvers/proton.py (ProtonSolver),
  ProtonSimulator in solvers/trajectories.py (Impulsstöße: spawn_key=(i, 3)),
  analysis/proton.py (Orts-/Impulsdichte, Wigner). Reset in |L>, |R> oder
  (|L> + e^{iφ}|R>)/√2. experiments/proton.py: Kriterien P1–P8.
  experiments/proton_wigner_3d.py: interaktive Ansicht von W_t(x, p) (HTML).
  Offene Annahmen: V_b, a sind Beispielwerte; Umgebung = Impulsstöße ohne Temperatur.
- Yosida-Approximation (deterministisch, Reset im Operator, ∞ als Zustand; ν = Yosida-Parameter,
  λ = Resetrate): solvers/yosida.py (YosidaSolver, 1D in ln α, N = 10 000),
  experiments/yosida.py: Kriterien Y1–Y8. 2D-Spirale mit Diffusion: solvers/yosida_planar.py
  (PlanarYosidaSolver, Winkelmoden, nur v0 > 0), experiments/yosida_planar.py: Kriterien Z1–Z8,
  Teilergebnisse in data/yosida_planar/. experiments/yosida_planar_sphere_3d.py: interaktive Ansicht
  von exp(−tH_ν) auf S² (HTML; zufällige Uhr: spawn_key=(i, 5)). Tests: tests/test_yosida.py, tests/test_yosida_planar.py.
- Validierung gegen Messdaten (Plan: ../validation-chat.txt, außerhalb des Repos; Ergebnisse
  maßgeblich in docs/validation.md): nur Ensemble-Vergleich, μ∞ (sign = +1,
  Pareto, r = λ/k) gegen Proton-p_T-Spektren. analysis/spectra.py (Hill/MLE, Momententest,
  Bootstrap-KS/AD, χ²-Fits Pareto/abgeschnitten/Tsallis, HEPData-YAML-Leser),
  experiments/validation_cern_protons.py, tests/test_spectra.py. Daten in data/validation/cern/:
  HEPData ins1784041 (ALICE pp 13 TeV, p+p̄ Tabellen 5/6, V0M-Klassen I–X, bis 20 GeV;
  „unc. syst.“ ist ein Teil von „full syst.“, nie beide addieren: „full syst.“ für die Form,
  „unc. syst.“ für den Vergleich der Klassen), ins1608166 und ins1123117 (CMS, nur bis
  1.7 GeV, kein Tail). Ergebnisse in docs/validation.md (und README): ab p_T ≳ 4 GeV gemeinsames
  λ/k = 4.42 ± 0.02 ± 0.03 (± ~0.1 korreliert) in allen zehn Klassen (Konstanz χ² = 6.2/9 mit
  „unc. syst.“), voller Bereich verworfen (χ² ≈ 4000/42), Tsallis passt. fit_binned braucht bei
  stark korrelierter Systematik Mehrfachstarts (Nebenminima). Einsatz des Potenzgesetzes
  (unc. syst.): 2.4 GeV (Klasse X) bis 3.2 GeV (I, II); Index knapp darüber noch verzerrt, daher
  λ/k ab 4 GeV. Noch offen: CMS Λ → pπ⁻ (CMSSW, Docker, Netzzugang).
- Tsallis aus dem Pareto-Modell (Herleitung docs/tsallis.md): model/tsallis.py
  (AffineDriftResetGenerator: Drift k(α + c), konjugiert zum Pareto-Modell unter α ↦ α + c,
  μ∞ = q-Exponential mit q = (r+2)/(r+1), T = (α0+c)/(r+1); ModulatedAffineGenerator: (k_j, λ_j)
  wechseln mit Markov-Umgebung Q, μ∞ exakt P(α > a) = π exp(B ln((a+c)/(α0+c))) 1,
  B = (Q − Λ)K⁻¹, Schwanzindex r_eff = −max Re spec B), ModulatedPDMPSimulator in
  solvers/trajectories.py (Umgebung: spawn_key=(i, 6), Resets über kumulierte Rate, exakt).
  experiments/tsallis_modulated.py: Teil A (Konstruktion), B1 freie Fits M1/M2/Tsallis (voller
  Bereich), B2 lokaler Index r_loc bei 5/10/15 GeV (analysis/spectra.local_index), B3 gemeinsames
  hartes Regime r_h über alle Klassen (Profil-χ², Universalitätstest, nur mit „unc. syst.“ gültig).
  Beobachtung α = m_T − m, Reset 0, dN/dp_T = ρ(E) p_T/m_T; gegenüber Lévy-Tsallis fehlt ein Faktor m_T.
  Lauf 1 (full syst., ρ = 0.5, Ergebnisse docs/tsallis.md §6.1): M1 313/409, Tsallis 267/409,
  M2 100/379; M1/Tsallis bei hoher Multiplizität über ~7 GeV zu steil, M2 (1–2 % hartes Regime) behebt
  das; asymptotischer Index im vollen Bereich nicht bestimmt (r–c-Entartung, Knie am Datenrand), daher
  lokaler Index. Lauf 2 (unc. syst., §6.2): M1 1317/409, Tsallis 1158/409 (beide verworfen), M2 657/379;
  r_loc(10 GeV) M1/Tsallis 5–6.8, M2 3.9–4.5; gemeinsames r_h: Universalität Δχ² = 1.9/9, aber Profil-
  Minimum am Rasterrand r_h = 2.5, bei 4.42 Δχ² ≈ 26 → 4.42 in M2 eher Übergangssteigung, kein λ/k.
  T_s = c/(r_s+1) 0.60 → 0.24 GeV (I–IX), π_h 0.9 % → 0.2 %; Klasse X vermutlich Nebenminimum.
  Lauf 3 (§6.3; M2 über (r_h, Δ, lg π_h, lg s, T_s), c = T_s(r_s+1), Raster 0.5–7, Nachbar-Starts,
  beide Fehlerannahmen): Minima echt (keine Verbesserung); r_h unbestimmt, nur nach oben beschränkt
  (Profil flach bis ≈ 2.2 streng / 3.5 full; Δχ²(4.42) = 27.3 / 5.6); bei s/k ~ 1–8 ist r_eff, nicht r_h,
  der asymptotische Index → „r_h = 4.42?“ schlecht gestellt; r_loc(10 GeV) 3.9–4.5. Robust in beiden
  Läufen: T_s 0.60 → 0.18 GeV, r_s 24 → 5.3, π_h 0.9 % → 0.1 % (I → X). Klasse X nur mit unc. syst.
  abseits (Strukturen 0.3–0.9 GeV). Offen: Daten > 20 GeV oder Annahme r_h ≥ 2.
  _gauss_laguerre: Gewichte jetzt über Christoffel-Formel (log), Golub-Welsch-Gewichte waren für hintere
  Knoten Rauschen (Momente schwerer Schwänze falsch).
  experiments/tsallis_sphere_3d.py: interaktive Ansicht von μ_t der angepassten M1/M2-Modelle auf S² (HTML),
  Ebene = p_T-Ebene (GeV), Reset am Südpol, Azimut nach jedem Reset gleichverteilt (spawn_key=(i, 7)).
  μ∞ dort exakt über P∞ zellweise, nicht als Laguerre-Kamm (Knotenabstand bei p_T → 0 > Kernbreite → Ringe).
  CI: .github/workflows/tsallis_sphere.yml (wie yosida_planar.yml, ohne Messdaten; Fitparameter MODELS im Skript,
  nach neuem Fit von Hand nachziehen).
- Tests: tests/test_semigroup.py, tests/test_ergodicity.py, tests/test_planar.py,
  tests/test_planar_diffusion.py, tests/test_quantum.py, tests/test_proton.py,
  tests/test_spectra.py, tests/test_tsallis.py (pytest -q).
- Dokumentation: MkDocs + Material + mkdocstrings (mkdocs.yml, docs/). API-Referenz kommt
  aus den Docstrings (NumPy-Stil). Bei neuen/geänderten öffentlichen Funktionen Docstring
  pflegen; neue Experimente in docs/experiments.md eintragen. mkdocs serve / mkdocs build.

## Konventionen
- Schichten: analysis/ darf DiracMeasure als Datentyp verwenden, aber nie Solver.
  model/ importiert nichts außerhalb von model/. solvers/ importiert nur model/.
  Keine Rückwärtsabhängigkeiten.
- experiments/ ist der einzige Ort, der alles zusammenführt.
- Parallelisierung: Wenn möglich, Berechnungen parallelisieren. 
  Ensembles laufen über PDMPSimulator(n_workers=...). Ergebnisse sind unabhängig
  von der Prozesszahl.
- Zufall: feste Seeds, reproduzierbar pro Trajektorie. Trajektorie i nutzt
  SeedSequence(seed, spawn_key=(i,)). Resetzeiten sind präfixstabil (gleich für
  jedes T), gleicher Index heißt gleiche Resetzeiten (Kopplung).
- Daten (data/, results/) nie committen. Ausnahme: docs/interactive/ wird von CI erzeugt
  und committet (.github/workflows/yosida_planar.yml, tsallis_sphere.yml), nicht von Hand ändern. Veröffentlicht wird
  die Ansicht samt Startseite pages/index.html nur im öffentlichen Repo dcflow_public
  (.github/workflows/pages.yml, GitHub Pages), nicht im privaten dcflow.

## Verifikation (Abnahmekriterien)
1. Monte-Carlo-Mittel ≈ α0 λ / (λ + k), Abweichung innerhalb des Standardfehlers.
2. Masse ∫ρ dα bleibt bei langen Zeiten bei 1.
3. Untersuchen ob Ensemble-Mittel und Zeitreihen-Mittel übereinstimmen
   (z-Score mit Standardfehlern; Zeitmittel-Fehler über unabhängige Trajektorien
   oder Batch-Means, nicht naiv über korrelierte Abtastwerte). Im Maßraum:
   W1(Aufenthaltsmaß_T, μ∞) → 0 mit Rate T^(−1/2).
4. Kohärenz untersuchen: geschätzte Autokorrelation und τ_int gegen
   e^(−(λ+k)τ) und 1/(λ+k), Kopplungszeit gegen e^(−λt).
Ausführen: python experiments/ergodicity.py (aus dem Projektwurzelverzeichnis).

