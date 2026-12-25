# Vom Pareto-Modell zur Tsallis-Form

Stand: 2026-12-25. Modell: `dcflow.model.tsallis`, Simulator: `ModulatedPDMPSimulator`,
Experiment: `experiments/tsallis_modulated.py`, Tests: `tests/test_tsallis.py`.

!!! warning "Status"
    Teil A (Konstruktion) besteht, Lauf 1 des Fits ist ausgewertet (Abschnitt 6.1): die affine Drift passt im vollen
    Bereich fast wie Tsallis, wechselndes \(\lambda\) behebt den zu steilen Schwanz bei hoher Multiplizität.
    Läufe 2 und 3 (Abschnitte 6.2, 6.3): nur das Modell mit wechselndem \(\lambda\) beschreibt den Schwanz.
    Robust bestimmt sind die Temperatur \(T_s\) und der Index \(r_s\) des weichen Regimes und der Anteil
    \(\pi_h\) des harten je Klasse; der Index des harten Regimes ist bis 20 GeV nicht bestimmt.

## 0. Ausgangspunkt und was „idealisiert“ heißt

Das Pareto-Modell (`sign = +1`) hat den Generator

\[
A_0 f(\alpha) = k\alpha f'(\alpha) + \lambda\bigl(f(\alpha_0) - f(\alpha)\bigr),
\qquad
\mu_t = e^{-\lambda t}\varphi_t\#\mu_0 + \int_0^t \lambda e^{-\lambda u}\,\delta_{\varphi_u(\alpha_0)}\,du ,
\]

\(\mu_\infty\): \(P(\alpha>a) = (a/\alpha_0)^{-r}\), \(r=\lambda/k\). Idealisiert sind drei Dinge:

1. die Drift ist rein multiplikativ (\(v = k\alpha\)), es gibt keine Skala, also kein Knie;
2. \(k\) und \(\lambda\) sind konstant in der Zeit;
3. der Reset ist ein einzelner Punkt \(\alpha_0\).

Validierung (docs/validation.md): ab 4 GeV passt \(\mu_\infty\) mit \(r = 4.42\), darunter nicht. Die
beiden ersten Punkte werden hier aufgehoben, ohne die Konstruktion zu verlassen: Generator auf
\(C_0\), duale Halbgruppe auf \(M(\mathbb R)\), Duhamel-Formel, Dirac-Kämme.

## 1. Schritt 1: affine Drift, Knie als Konjugation

Zur Fermi-Drift kommt eine konstante Beschleunigung: \(v(\alpha) = k(\alpha + c)\).

\[
A_1 f(\alpha) = k(\alpha + c) f'(\alpha) + \lambda\bigl(f(\alpha_0) - f(\alpha)\bigr),
\qquad \varphi_t(\alpha) = (\alpha + c)e^{kt} - c .
\]

**Konjugation.** Mit \(h(\alpha) = \alpha + c\) gilt \(h\circ\varphi_t = \varphi^{(0)}_t\circ h\) und
\(h(\alpha_0) = \alpha_0 + c\). Also ist \(A_1 = h^* A_0 (h^{-1})^*\) mit Resetpunkt \(\alpha_0 + c\), und für
jede Lösung

\[
\mu^{(1)}_t = (h^{-1})\#\,\mu^{(0)}_t\big|_{\alpha_0\to\alpha_0+c}.
\]

Der Bildmaß-Operator ist auf Dirac-Kämmen trivial: alle Atome werden um \(-c\) verschoben, die Gewichte
bleiben (`shift_measure`). Alles, was für das Pareto-Modell gilt (Halbfluss, Masse, Duhamel, Kopplung,
Ergodizität), gilt unverändert. `SemiGroupEvolution`, `stationary_measure` und `PDMPSimulator`
funktionieren ohne Änderung, weil sie nur `flow`, `reset_rate` und `reset_point` benutzen.

**Stationäres Maß.** Mit \(s = \alpha_0 + c\) und \(e = \alpha - \alpha_0\):

\[
P_\infty(e' > e) = \Bigl(1 + \frac{e}{s}\Bigr)^{-r},
\qquad
\rho_\infty(e) = \frac{r}{s}\Bigl(1 + \frac{e}{s}\Bigr)^{-(r+1)} .
\]

Das ist **genau** eine q-Exponentialverteilung (Tsallis):
\(\rho_\infty(e) \propto e_q(-e/T) = [1 + (q-1)e/T]^{1/(1-q)}\) mit

\[
q = \frac{r+2}{r+1}, \qquad T = \frac{s}{r+1}, \qquad n = r+1,\; nT = s .
\]

- \(e \ll s\): Boltzmann-artig, \(\rho \approx (r/s)e^{-(r+1)e/s}\).
- \(e \gg s\): derselbe Pareto-Schwanz mit **demselben** \(r = \lambda/k\) wie vorher.
- Das Knie liegt bei \(e \approx s = \alpha_0 + c\): Verhältnis von konstanter zu proportionaler Beschleunigung.
- \(c = 0\) ist das alte Modell.

Weitere Referenzen: \(E_\infty[(\alpha + c)^p] = s^p\, r/(r-p)\) für \(p < r\); \(\mathrm{Corr}_\infty(\tau) = e^{-(\lambda-k)|\tau|}\)
für \(\lambda > 2k\) (Varianz endlich).

### Beobachtung: was dem Spektrum entspricht

Gewählt wird \(\alpha = E = m_T - m\) (kinetische Transversalenergie) mit Reset nach \(E = 0\) (Teilchen
entsteht in Ruhe in der Transversalebene). Das Spektrum ist das Bildmaß unter \(E\mapsto p_T\):

\[
\frac{dN}{dp_T} = \rho_\infty(E)\,\frac{p_T}{m_T} \propto \frac{p_T}{m_T}\Bigl[1 + \frac{m_T - m}{s}\Bigr]^{-(r+1)} .
\]

Die übliche Lévy-Tsallis-Form ist \(p_T[1 + (m_T-m)/(nC)]^{-n}\). Beide verschwinden linear bei \(p_T\to 0\)
(Maximum unterhalb von 1 GeV), beide haben ein Knie und einen Potenzschwanz. Sie unterscheiden sich
**nur um den Faktor \(m_T\)**, der in der Lévy-Form vom Phasenraum \(p_T\,dp_T = m_T\,dm_T\) kommt. Bei
gleichem Schwanz gilt \(n_\text{Lévy} = r + 2\). Ob dieser Faktor bei den Daten zählt, beantwortet nur der Fit.

## 2. Schritt 2: Raten, die sich in der Zeit ändern

\(k\) und \(\lambda\) hängen von einem Umgebungszustand \(J_t\in\{0,\dots,J-1\}\) ab, einer Markov-Kette mit
Generator \(Q\) (z. B. Phasen starker und schwacher Beschleunigung, Ein- und Austritt aus einer
Beschleunigungszone). Der Zustand ist \((\alpha, j)\):

\[
A f(\alpha,j) = k_j(\alpha + c)\,\partial_\alpha f(\alpha,j) + \lambda_j\bigl(f(\alpha_0,j) - f(\alpha,j)\bigr)
+ \sum_i Q_{ji}\bigl(f(\alpha,i) - f(\alpha,j)\bigr).
\]

**Warum Markov-moduliert und nicht einfach \(\lambda(t)\):** \((\alpha_t, J_t)\) ist wieder ein **zeithomogener**
PDMP. Es gibt eine Halbgruppe auf \(C_0(\mathbb R\times\{0..J-1\})\), ein invariantes Maß \(\mu_\infty\) und
die Birkhoff-Frage bleibt sinnvoll. Eine deterministische Funktion \(\lambda(t)\) gibt dagegen nur eine
Evolutionsfamilie \(U(t,s)\) (Abschnitt 4); ohne Periodizität gibt es dann kein \(\mu_\infty\).

**Herleitung des stationären Maßes.** Ein gemeinsames \(c\) erhält die Konjugation. In
\(u = \ln((\alpha + c)/s)\in[0,\infty)\) ist die Drift im Regime \(j\) konstant \(k_j\), der Reset führt
nach \(u = 0\). Für die stationären Dichten \(p_j(u)\) (Zeilenvektor \(p\)) gilt, mit \(K = \mathrm{diag}(k)\),
\(\Lambda = \mathrm{diag}(\lambda)\) und \(\pi Q = 0\):

\[
0 = -k_j p_j' - \lambda_j p_j + \sum_i p_i Q_{ij}
\;\Longrightarrow\;
p'(u) = p(u)\,B,\quad B = (Q - \Lambda)K^{-1}.
\]

Randbedingung: der Einstrom bei \(u=0\) ist die Resetrate im Regime \(j\), \(k_j p_j(0) = \lambda_j\pi_j\)
(die Randverteilung von \(J\) ist \(\pi\), weil die Umgebung autonom ist). Also

\[
p(u) = \pi\Lambda K^{-1} e^{uB},
\qquad
P_\infty(U > u) = \pi\, e^{uB}\,\mathbf 1 ,
\]

denn \(\pi\Lambda K^{-1}(-B)^{-1} = \pi\Lambda(\Lambda - Q)^{-1} = \pi\) (wegen \(\pi\Lambda = \pi(\Lambda - Q)\)).
\(U\) ist matrix-exponentiell verteilt („Phasentyp“). In \(\alpha\):

\[
P_\infty(\alpha > a) = \pi \exp\!\Bigl(B\ln\frac{a + c}{s}\Bigr)\mathbf 1
= \sum_m w_m \Bigl(1 + \frac{a - \alpha_0}{s}\Bigr)^{-r_m},
\]

eine Summe von Tsallis-Formen mit den Exponenten \(r_m = -\mathrm{spec}(B)\) (Gewichte \(w_m\) können
einzeln negativ sein, die Summe nicht). Momente: \(E_\infty[(\alpha+c)^p] = s^p\,\pi\Lambda K^{-1}(-B-p)^{-1}\mathbf 1\).

**Grenzfälle**

| Umgebung | \(\mu_\infty\) | Deutung |
|---|---|---|
| langsam, \(Q\to 0\) | \(\sum_j \pi_j (1 + e/s)^{-\lambda_j/k_j}\) | Superstatistik: Mischung von Tsallis-Formen |
| schnell, \(Q\to\infty\) | \((1 + e/s)^{-\bar r}\), \(\bar r = \sum\pi\lambda/\sum\pi k\) | ein Tsallis mit gemittelten Raten |
| allgemein | Schwanz \(\sim a^{-r_\text{eff}}\), \(r_\text{eff} = -\max\mathrm{Re\,spec}(B)\) | Grenzwerte: \(\min_j \lambda_j/k_j\) (langsam), \(\bar r\) (schnell) |

Der Schwanzindex aus Abschnitt 5.3 der Validierung (4.42) ist in diesem Modell also \(r_\text{eff}\),
ein Eigenwert und kein einzelnes \(\lambda/k\).

**Zweiter Weg zu derselben Form (Beck–Cohen).** Lässt man \(c\to\infty\) mit \(kc = v\) fest, wird der Fluss
\(\varphi_t(\alpha) = \alpha + vt\) (konstante Kraft). Ein Regime gibt dann \(e^{-\lambda e/v}\). Ist \(\lambda\)
langsam veränderlich und gammaverteilt (Form \(\nu\), Rate \(\beta\)), folgt
\(P(e' > e) = (1 + e/(v\beta))^{-\nu}\): wieder exakt die Form aus Schritt 1, mit \(r = \nu\),
\(s = v\beta\). Zwei verschiedene Dynamiken (schnelle affine Drift gegen langsam schwankendes \(\lambda\)
bei konstanter Kraft) haben dasselbe \(\mu_\infty\). Eine Einzeitverteilung wie das ALICE-Spektrum
kann sie nicht trennen; Autokorrelation und Kopplung (Kriterium 4) können es.

## 3. Dirac-Kämme und Lagrange-Simulation

| Objekt | Konstruktion | Code |
|---|---|---|
| \(\mu_t\), affin | Duhamel-Kamm des Pareto-Modells, um \(-c\) verschoben (oder direkt `SemiGroupEvolution`) | `shift_measure`, `SemiGroupEvolution` |
| \(\mu_\infty\), affin | Gauß-Laguerre in der Zeit seit dem letzten Reset | `stationary_measure` |
| \(\mu_\infty\), moduliert | Gauß-Laguerre in \(u\) mit Rate \(r_\text{eff}\), Gewichte \(w_j e^{x_j} p(u_j)\mathbf 1/r_\text{eff} > 0\); auf Wunsch je Regime ein Teilmaß der Masse \(\pi_j\) | `stationary_measure_modulated` |
| Trajektorien, moduliert | exakt, ohne Zeitschritt: Umgebung aus Strom `(i, 6)`; Resets, wenn \(\Lambda(t) = \int_0^t \lambda_{J_s}ds\) die Punkte eines Poisson-Prozesses mit Rate 1 (Strom `(i,)`) überschreitet; dazwischen \(\alpha + c = (\alpha_\text{start} + c)e^{K(t) - K(t_\text{start})}\) | `ModulatedPDMPSimulator` |

Gleicher Index heißt gleiche Umgebung und gleiche Resetzeiten (synchrone Kopplung); beide Ströme sind
präfixstabil.

## 4. Deterministisch veränderliche Raten (nicht umgesetzt)

Für \(\lambda(t), k(t)\) ohne Zufall bleibt die Duhamel-Struktur erhalten:

\[
\mu_t = e^{-\Lambda(0,t)}\varphi_{0,t}\#\mu_0 + \int_0^t \lambda(s)\,e^{-\Lambda(s,t)}\,\delta_{\varphi_{s,t}(\alpha_0)}\,ds,
\qquad \Lambda(s,t) = \int_s^t\lambda,
\]

wieder ein Dirac-Kamm. Ein Beispiel wäre ein Fireball, dessen Beschleunigung mit der Expansion abklingt,
mit dem Spektrum als \(\mu_{t_f}\) beim Ausfrieren. Es gibt aber keine Halbgruppe und ohne Periodizität kein
invariantes Maß, also keine Ergodizitätsaussage. Deshalb ist hier die Markov-Umgebung umgesetzt.

## 5. Prüfungen (Teil A des Experiments, Tests)

- Halbfluss und Konjugation des affinen Flusses; Kamm = verschobener Pareto-Kamm.
- \(\rho_\infty\) normiert und gleich \(e_q\) mit den Parametern oben.
- Momente aus Kamm und Duhamel-Lösung gegen exakt; PDMP-Ensemble gegen exakte Verteilung (KS).
- Moduliert: ein Zustand = affines Modell; Dichten integrieren zu \(\pi_j\); \(\langle\mu_\infty, Af\rangle = 0\);
  Grenzfälle langsam und schnell; Simulator präfixstabil und gekoppelt; Ensemble gegen exakt.

## 6. Fit an die ALICE-Daten

```bash
T5=data/validation/cern/HEPData-ins1784041-v1/Table_5.yaml
T6=data/validation/cern/HEPData-ins1784041-v1/Table_6.yaml
# Lauf 1 (erledigt, Abschnitt 6.1)
python experiments/tsallis_modulated.py --table $T5 $T6 --syst-label "full syst." --syst-corr 0.5
# Lauf 2 (offen, Abschnitt 6.2): strenge Fehler, gültiger Universalitätstest
python experiments/tsallis_modulated.py --table $T5 $T6 --syst-label "unc. syst." --skip-synthetic
```

Modelle im vollen Bereich (0.3–20 GeV), \(k = 1\):

| | Parameter | Bedeutung |
|---|---|---|
| M1 | \(r, c\) | affine Drift, ein Regime (2 Formparameter wie Tsallis) |
| M2 | \(r_h, \Delta, \lg\pi_h, \lg s, c\) | zwei Regime: hart \(r_h = \lambda_h/k\), weich \(r_h + \Delta\) (\(\Delta \ge 0\), keine Vertauschung), Anteil \(\pi_h\) der Zeit im harten Regime, Wechselrate \(s\) |
| Tsallis | \(n, C\) | Lévy-Tsallis, Referenz |

### 6.1 Lauf 1: `full syst.`, \(\rho = 0.5\) (2026-12-25)

Teil A (Konstruktion) besteht: Konjugation exakt, Momente aus Kamm und Duhamel auf alle Stellen, Ensembles
gegen exakt KS-p = 0.18 (affin) und 0.16 (zwei Regime), Grenzfälle langsam/schnell 1.6·10⁻⁵ bzw.
5.242 gegen 5.250. Vorher scheiterten die Momenttests an `_gauss_laguerre`: Golub-Welsch-Gewichte sind nur
absolut genau (~10⁻³²), die hinteren Knoten waren Rauschen; jetzt Christoffel-Formel in Logarithmen.

Teil B (Lauf 1 noch mit der alten Parametrisierung von M2: \(r_0, r_1, \pi_0, \lg s, c\), engere Schranken):

| | Σ χ²/ndf (10 Klassen) | Befund |
|---|---|---|
| Pareto \(\mu_\infty\) | ≈ 4000/42 **je Klasse** | verworfen (docs/validation.md) |
| M1 affin | 313/409 | passt (Klasse I: p = 0.17, II: p = 0.11); kaum schlechter als Tsallis, der Faktor \(m_T\) kostet wenig |
| Tsallis | 267/409 | passt |
| M2 zwei Regime | 100/379 | ΔAIC = −25 bis −37 in I–IV, kein Gewinn in IX–X |

1. **M1 und Tsallis sind bei hoher Multiplizität oberhalb von ≈ 7 GeV zu steil** (Klasse I: Pulls 3–4.4;
   Steigung bei 10 GeV etwa \(p_T^{-7.5}\) statt \(p_T^{-5.4}\)). Ein einziges Knie beschreibt Bulk und
   Schwanz nicht zugleich.
2. **M2 behebt das** (Klasse I: χ² 50 → 6, alle Pulls in ±1). Struktur in allen Klassen: 1–2 % der Zeit in
   einem harten Regime mit kleinem \(\lambda\), sonst ein weiches Regime mit großem \(\lambda\); in VI–X
   langsamer Wechsel (Superstatistik). Das ist ein Zwei-Komponenten-Bild (weich + hart), hier aus dem
   Wechsel der Rate hergeleitet.
3. **Der asymptotische Index ist im vollen Bereich nicht bestimmt.** \(r\) bzw. \(r_\text{eff}\) driften
   mit der Multiplizität (M1: 10.8 → 5.1), weil \(r\) und \(c\) entartet sind: in Klasse I liegt das Knie
   bei \(c\) = 6.5 GeV (M1) bzw. 15 GeV (M2), am oder jenseits des Datenrands. Vergleichbar mit 4.42 ist
   nur der **lokale** Index \(r_\text{loc}(p_T) = -d\ln(dN/dp_T)/d\ln p_T - 1\) (jetzt B2).
4. Das Knie \(c\) fällt von Klasse I nach X (M1: 6.5 → 1.1 GeV), wie beim radialen Fluss erwartet.

Einschränkungen: \(\chi^2/\mathrm{ndf} \approx 0.2\)–0.4, die Fehler sind zu großzügig; M2-Parameter an den
Schranken (\(\pi_0\), \(s\), \(c\)); positive Pulls in Klasse I (Muster stark korrelierter Systematik).
Deshalb neue Parametrisierung, weitere Schranken und Lauf 2.

### 6.2 Lauf 2: `unc. syst.` (strenge Fehler), lokaler Index, gemeinsames hartes Regime (2026-12-25)

| | Σ χ²/ndf | ΔAIC M2 − Tsallis je Klasse (I … X) |
|---|---|---|
| M1 affin | 1317/409 | |
| Tsallis | 1158/409 | |
| M2 zwei Regime | 657/379 | −81, −108, −77, −60, −27, −43, −22, −9, 0, −15 |

1. **Mit strengen Fehlern fallen M1 und Tsallis in jeder Klasse durch** (p ≤ 10⁻⁶). M2 ist um Δχ² ≈ 500
   (30 Parameter mehr) besser; I und II bestehen (p ≈ 0.25), III–V und VIII knapp nicht (p = 0.005–0.03),
   VI, VII, IX, X nicht. `unc. syst.` enthält den allen Klassen gemeinsamen Teil der Systematik nicht und
   ist für die absolute Form zu streng (auch Tsallis fällt durch); belastbar sind die Vergleiche.
2. **Die Restabweichungen sind bei allen Modellen gleich:** schmale Strukturen bei 0.7–0.9 GeV (Pulls bis
   +2.8 in I, +3.8 in X), bei 3–3.5 GeV und bei 0.3–0.4 GeV in X. Keine glatte Form mit 2–5 Parametern
   folgt ihnen. Vermutung (nicht geprüft): Übergänge zwischen den Teilanalysen (Teilchenidentifikation)
   der ALICE-Messung, deren Systematik in `unc. syst.` fehlt.
3. **Lokaler Index (B2):** bei 5 GeV geben alle Modelle ≈ 4.5. Bei 10 GeV liegen M1 (6.8 → 5.0) und
   Tsallis (6.1 → 5.0) weit über 4.42 ± 0.1: eine Form mit einem Knie kann den Schwanz nicht erzeugen.
   M2 liegt bei 3.9–4.5 (I–IX). Bei 15 GeV fällt M2 in V–IX auf 2.7–3.9; dort bestimmen nur 2–3 Bins das
   harte Regime, frei angepasst landet \(r_h\) bei 0.3–7.8 (V: 0.3, VIII: 0.5, also \(r_\text{eff} < 2\),
   unendliche Varianz).
4. **Gemeinsames hartes Regime (B3):** Universalität besteht (Δχ² = 1.9/9, p = 0.99). Das sagt aber
   wenig, weil \(r_h\) je Klasse kaum bestimmt ist: die Fits je Klasse ändern sich durch die Bindung praktisch
   nicht. Das Profil hat sein Minimum **am unteren Rand des Rasters** (\(r_h = 2.5\), echtes Minimum
   ≤ 2.5); bei \(r_h = 4.42\) ist \(\Delta\chi^2 \approx 26\). Die Hypothese „das harte Regime hat den Index
   4.42“ ist mit strengen Fehlern disfavorisiert, wegen der fehlenden korrelierten Systematik aber nicht
   widerlegt (≈ 2.6 je Klasse).
5. **Deutung:** in M2 ist der Index 4.4 zwischen 4 und 10 GeV kein \(\lambda/k\) eines Regimes, sondern die
   lokale Steigung im Übergang vom weichen zum harten Regime. Asymptotisch sagt M2 einen flacheren
   Schwanz voraus (\(r \lesssim 2.5\)), jenseits der Daten (> 20 GeV) prüfbar. Das widerspricht der
   Lesart von docs/validation.md (4.42 als Fermi-Index), solange M2 das richtige Modell ist.
6. **Glatte Trends über die Multiplizität (gemeinsamer Fit):** \(c\) und \(r_s\) einzeln sind entartet,
   gut bestimmt ist die Temperatur des weichen Regimes \(T_s = c/(r_s + 1)\) (für großes \(r_s\) ist
   \((1 + E/c)^{-(r_s+1)} \approx e^{-E/T_s}\)): 0.60, 0.52, 0.46, 0.42, 0.39, 0.36, 0.32, 0.29, 0.24 GeV
   (I–IX), steigend mit der Multiplizität wie beim radialen Fluss. Anteil des harten Regimes
   \(\pi_h\): ≈ 0.9 % (I–IV) → 0.2 % (IX), also mehr harte Phase bei hoher Multiplizität. In VII–IX liegt
   \(s\) an der unteren Schranke: langsamer Grenzfall, eine Mischung von Ereignissen mit und ohne harte
   Phase (Superstatistik).
7. **Klasse X fällt aus den Trends** (frei: \(\pi_h\) = 0.20, \(r_h\) = 5.8; gemeinsam: \(\pi_h\) = 0.08,
   \(r_s\) = 11.2): vermutlich ein Nebenminimum.

Umgesetzt für Lauf 3 (Code fertig, noch nicht gelaufen):

- Raster für \(r_h\) auf 0.5–7 (`--rh-min`, `--rh-max`), Hinweis, falls das Minimum am Rand liegt, und
  \(\Delta\chi^2\) an der Stelle 4.42 direkt im Bericht.
- M2 über \(\theta = (r_h, \Delta, \lg\pi_h, \lg s, T_s)\) mit \(c = T_s(r_s + 1)\); die Abbildung zeigt
  \(T_s\) statt \(c\).
- Zweiter Durchgang der freien Fits mit Startwerten aus den Nachbarklassen (gegen Nebenminima wie in X);
  im gemeinsamen Fit warme Starts auch aus den Nachbarklassen beim selben \(r_h\).
- Gegenprobe mit `full syst.` über `--suffix _full`, ohne den strengen Lauf zu überschreiben.

```bash
python experiments/tsallis_modulated.py --table $T5 $T6 --syst-label "unc. syst." --skip-synthetic
python experiments/tsallis_modulated.py --table $T5 $T6 --syst-label "full syst." --syst-corr 0.5 \
    --skip-synthetic --suffix _full
```

Noch offen: Spektren über 20 GeV (geladene Hadronen) für die Vorhersage des flacheren Schwanzes.

### 6.3 Lauf 3: neue Parametrisierung, Raster 0.5–7, beide Fehlerannahmen (2026-12-25)

Dateien: `results/tsallis_modulated_summary.txt` (`unc. syst.`), `results/tsallis_modulated_summary_full.txt`
(`full syst.`, \(\rho = 0.5\)).

| | `unc. syst.` | `full syst.`, \(\rho = 0.5\) |
|---|---|---|
| Σ χ² M1 / Tsallis / M2 | 1317 / 1158 / 657 | 313 / 267 / 99 |
| Profilminimum \(r_h\) | 0.73 (−0.23/+1.53, Intervall bis zum Rand 0.5) | 1.96 (−1.46/+1.52, bis zum Rand) |
| \(\Delta\chi^2(r_h = 4.42)\) | 27.3 | 5.6 (obere Schätzung: die Klassen sind bei `full syst.` korreliert, die Summe zählt doppelt) |
| Universalität \(\Delta\chi^2\) | 0.0/9 | 0.0/9 (ungültig) |
| Klasse X | abseits der Trends (\(\pi_h\) = 0.20 frei, 0.05 gemeinsam) | im Trend (\(\pi_h\) = 0.0014, \(r_s\) = 5.3) |

1. **Die Minima sind echt.** Neue Parametrisierung und Nachbarstarts ändern kein χ² der freien Fits (kein
   Klassenfit wurde verbessert). Klasse X liegt nur mit strengen Fehlern abseits: das erzwingen ihre
   Strukturen bei 0.3–0.9 GeV (Pulls −4 bis +3.8), kein Nebenminimum des Optimierers.
2. **\(r_h\) ist durch die Daten nicht bestimmt, nur nach oben beschränkt.** Das Profil ist flach von 0.5 bis
   ≈ 2.2 (streng) bzw. ≈ 3.5 (`full syst.`); in Klasse I gibt \(r_h\) = 0.41 und 7.8 dasselbe χ². Der
   Universalitätstest (Δχ² = 0) ist deshalb nicht aussagekräftig. Werte \(r_h < 2\) (unendliche Varianz) oder
   \(< 1\) (unendlicher Mittelwert) sind physikalisch nicht sinnvoll; die Daten bis 20 GeV schließen sie nur
   nicht aus.
3. **Korrektur zur Deutung in 6.2:** bei \(s/k \approx 1\)–8 ist der asymptotische Index \(r_\text{eff}\) (Eigenwert),
   nicht \(r_h\); \(r_\text{eff}\) streut über die Klassen (streng 1.4–8.9) und ist eine Extrapolation. Bestimmt
   ist nur der lokale Index bei 10 GeV: 3.9–4.5 (I–IX) in beiden Läufen, also nahe 4.42, bei hoher
   Multiplizität etwas darunter. Die Frage „\(r_h\) = 4.42?“ ist damit schlecht gestellt; 4.42 ist mit beiden
   Fehlerannahmen verträglich als lokale Steigung, nicht als Index eines Regimes.
4. **Robust sind die Trends** (gleich in beiden Läufen auf 2–3 Stellen, frei und gemeinsam):

   | Klasse | I | II | III | IV | V | VI | VII | VIII | IX | X |
   |---|---|---|---|---|---|---|---|---|---|---|
   | \(T_s\) [GeV] | 0.60 | 0.52 | 0.46 | 0.42 | 0.39 | 0.36 | 0.32 | 0.29 | 0.24 | 0.18 |
   | \(r_s\) (`full`) | 24.2 | 14.4 | 11.7 | 9.8 | 8.7 | 7.6 | 6.9 | 6.4 | 5.7 | 5.3 |
   | \(\pi_h\) [%] (`full`) | 0.89 | 0.75 | 0.92 | 0.86 | 0.66 | 0.42 | 0.25 | 0.23 | 0.29 | 0.12 |

   Höhere Multiplizität: heißeres und steileres weiches Regime, mehr Zeit im harten Regime.

Folgerung: Das Modell mit wechselndem \(\lambda\) beschreibt die Spektren; was die Daten tragen, sind \(T_s\),
\(r_s\) und \(\pi_h\) je Klasse sowie die lokale Steigung. Das harte Regime selbst (\(r_h\), \(s\)) braucht Daten
über 20 GeV oder eine zusätzliche Annahme (z. B. \(r_h \ge 2\), endliche Varianz).

### 6.4 Ursprünglicher Plan für Lauf 2

- **B2:** \(r_\text{loc}\) bei 5, 10, 15 GeV für alle Modelle gegen 4.42 ± 0.1.
- **B3:** ein hartes Regime \(r_h\) für **alle** Klassen, \(\Delta, \pi_h, s, c\) je Klasse. Profil
  \(\chi^2(r_h) = \sum_\text{Klassen}\min\chi^2\) auf einem Raster in \([2.5, 7]\) und Verfeinerung; Fehler aus
  \(\Delta\chi^2 = 1\). Universalitätstest \(\Delta\chi^2 = \chi^2_\text{gemeinsam} - \sum\chi^2_\text{frei}\)
  mit 9 Freiheitsgraden, gültig nur mit zwischen den Klassen unkorrelierten Fehlern (`unc. syst.`).

Hypothese: Besteht B3 und liegt \(r_h\) (im langsamen Grenzfall gleich \(r_\text{eff}\)) bei 4.42, dann hat
der universelle Schwanz im Modell einen Mechanismus: eine seltene, von der Multiplizität unabhängige
harte Phase; die Multiplizität verschiebt nur Knie \(c\), Anteil \(\pi_h\) und das weiche Regime.

Auch wenn alles passt, gilt die Einschränkung aus der Validierung: eine Einzeitverteilung testet keine
Dynamik, und der zweite Weg (Abschnitt 2) gibt dieselbe Form.
