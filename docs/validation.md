# Validierung gegen Messdaten: Proton-Spektren (ALICE, pp 13 TeV)

Stand: 2026-12-24. Skript: `experiments/validation_cern_protons.py`, Analyse: `dcflow.analysis.spectra`,
Tests: `tests/test_spectra.py`. Planung und Diskussion: `validation-chat.txt` (Protokoll außerhalb
des Repositorys); diese Seite ist die maßgebliche Dokumentation der Ergebnisse.

!!! success "Ergebnis in einem Satz"
    Für \(p_T \gtrsim 4\) GeV beschreibt das stationäre Maß \(\mu_\infty\) des multiplikativen
    Reset-Prozesses (`sign = +1`) die ALICE-\(p+\bar p\)-Spektren in **allen zehn
    Multiplizitätsklassen mit einem gemeinsamen** \(\lambda/k = 4.42 \pm 0.02 \pm 0.03\)
    (± ≈ 0.1 korreliert). Unterhalb von 2–4 GeV wird \(\mu_\infty\) klar verworfen; dort beschreibt
    nur eine Tsallis-Form die Daten.

!!! warning "Was das nicht ist"
    Kein Test der Dynamik. Die Daten sind eine Momentaufnahme einer Einzeitverteilung. Beobachtbar
    ist nur das Verhältnis \(\lambda/k\), weder \(k\) noch \(\lambda\) einzeln. Ergodizität, Kohärenz,
    Kopplung und Relaxation bleiben ungetestet. Ein universeller Potenzgesetz-Schwanz bei hohem
    \(p_T\) wird auch von harter QCD-Streuung erwartet; die Daten sind mit dem Modell verträglich,
    unterscheiden es aber nicht von dieser Erklärung.

---

## 1. Verbindung zwischen Modell und Daten

Mit `sign = +1` wächst \(p\) exponentiell, \(\dot p = kp\), und springt mit Rate \(\lambda\) zurück
nach \(p_0\) (Fermi-Mechanismus, multiplikativer Prozess mit Reset). Das stationäre Maß ist die
Pareto-Verteilung

\[
P(p > a) = (a/p_0)^{-r}, \qquad \frac{dN}{dp} \propto p^{-(r+1)}, \qquad r = \lambda/k .
\]

Mit \(\alpha = p_0/p\) wird daraus genau das `sign = −1`-Modell mit \(\alpha_0 = 1\):
\(F_\infty(a) = a^r\) auf \((0,1]\), \(E_\infty[\alpha^q] = r/(r+q)\). Die exakten Referenzen in
`model/generators.py` gelten deshalb unverändert.

Endliche Zeit (Dirac-Start, Duhamel): \(\mu_t\) ist das Potenzgesetz, abgeschnitten bei
\(p_{\max} = p_0 e^{kt}\). Das gibt einen zusätzlichen Parameter \(kt\).

## 2. Daten

| HEPData | Experiment | Inhalt | Verwendung |
|---|---|---|---|
| `ins1784041` | ALICE, pp 13 TeV | Tabellen 5 und 6: \(p+\bar p\), \(\frac{1}{N_\mathrm{evt}}\frac{d^2N}{dy\,dp_T}\), \(\lvert y\rvert<0.5\), 0.3–20 GeV (44 Bins), V0M-Klassen I (höchste Multiplizität) bis X (niedrigste) | **Hauptdatensatz** |
| `ins1608166` | CMS, pp 13 TeV | \(\pi, K, p\) über \(dE/dx\), 0.1–1.7 GeV | nicht ausgewertet (kein Schwanz) |
| `ins1123117` | CMS, pp 0.9/2.76/7 TeV | wie oben | nicht ausgewertet |

Fehler in den ALICE-Tabellen: `stat`, `full syst.` und `unc. syst.`. `unc. syst.` ist der zwischen
den Multiplizitätsklassen unkorrelierte **Teil** von `full syst.`; beide zu addieren zählt doppelt.
Die Korrelation der Systematik zwischen \(p_T\)-Bins ist nicht angegeben.

Die Dateien liegen in `data/validation/cern/` und werden nicht committet.

## 3. Methode

| Schritt | Umsetzung |
|---|---|
| Modell | Binmittel von \(p^{-(r+1)}\), Normierung frei; abgeschnittene Variante mit \(\ln p_{\max}\) |
| Vergleich | Tsallis/Lévy \(dN/dp_T \propto p_T[1+(m_T-m)/(nC)]^{-n}\) (Standardform für Hadronspektren) |
| Anpassung | \(\chi^2\) mit Kovarianz \(C = \mathrm{diag}(\sigma_\mathrm{stat}^2) + (1-\rho)\,\mathrm{diag}(\sigma_\mathrm{syst}^2) + \rho\,\sigma_\mathrm{syst}\sigma_\mathrm{syst}^T\), Normierung analytisch profiliert, Fehler aus der Krümmung von \(\chi^2\) |
| Mehrfachstart | Pareto-Fit von \(r \in \{1, 2, 3, 4.5, 6, 9\}\); bei \(\rho = 0.9\) hat \(\chi^2\) Nebenminima (flache Form mit kleiner Normierung), ein einzelner Start blieb dort hängen |
| Modellvergleich | AIC auf demselben Bereich |
| Lokaler Index | Pareto-Fit für steigendes \(p_{T,\min}\) |
| Universalität | gewichtetes Mittel von \(r\) über die Klassen und \(\chi^2\) gegen Konstanz |
| Einsatz des Potenzgesetzes | kleinste Schwelle, ab der der Pareto-Fit für diese und alle größeren Schwellen \(p \ge 0.05\) erreicht (`power_law_onset`) |

Fehlerannahmen, die die Wahrheit einklammern:

- `full syst.`, \(\rho = 0\): großzügig (Fehler je Bin zu groß, \(\chi^2/\mathrm{ndf} \ll 1\)).
- `full syst.`, \(\rho = 0.5\) und \(0.9\): realistischer für die Form.
- `unc. syst.` + `stat`: streng; richtig für den **Vergleich der Klassen**, für die absolute
  Form eher zu streng (der allen Bins gemeinsame Teil fehlt).

## 4. Prüfung der Auswertung (synthetisch)

| Stichprobe (\(n = 20\,000\), \(p_0 = 3\) GeV) | \(\hat r\) | KS p | AD p | Momente p | Urteil |
|---|---|---|---|---|---|
| Modell-Ensemble (PDMP, `sign = +1`, \(\lambda/k = 1.7\)) | 1.697 ± 0.012 | 0.40 | 0.58 | 0.85 | besteht, \(\hat r\) korrekt, Hill-Index flach |
| Tsallis-Kontrolle (\(n = 7\), \(C = 0.18\) GeV) | 4.26 ± 0.03 | 0.005 | 0.005 | 0.005 | verworfen (Bootstrap-Untergrenze), Hill-Index driftet |

\(W_1\) in \(\arctan\alpha\) trennt die beiden nicht (Kontrolle 4.4·10⁻³, Modell 7.4·10⁻³) und dient
nur der Beschreibung, nicht der Entscheidung.

## 5. Ergebnisse

### 5.1 Voller Bereich (0.3–20 GeV): Potenzgesetz verworfen

| | \(\chi^2/\mathrm{ndf}\) (Klassen I–X) |
|---|---|
| Pareto \(\mu_\infty\) | 3546–4510 / 41–42 |
| Pareto mit Abschneidung | identisch (Abschneidung jenseits der Daten) |
| Tsallis | 8.9–31.7 / 40–41, \(n\) von 10.1 (I) bis 7.1 (X) |

Der lokale Index steigt von ≈ 1.6 bei 0.3 GeV auf ≈ 4.3 bei 3 GeV: das Spektrum ist bei kleinem
\(p_T\) gekrümmt (Protonmasse, radialer Fluss).

### 5.2 Schwanz ab 3 GeV: abhängig von den Fehlerannahmen

| Fehlerannahme | Pareto \(\chi^2/\mathrm{ndf}\) | besteht in | \(\chi^2\) Konstanz von \(r\) |
|---|---|---|---|
| `full syst.`, \(\rho = 0\) | 0.7–3.1 / 12–13 | 10/10 | 7.5/9 (p = 0.58) |
| `full syst.`, \(\rho = 0.5\) | 1.2–5.5 / 13 | 10/10 | 11.8/9 (p = 0.23) |
| `full syst.`, \(\rho = 0.9\) | 3.3–18.0 / 12–13 | 10/10 (p ≥ 0.16) | 26.6/9 (p = 0.002) |
| `unc. syst.` | 4.9–35.0 / 12–13 | 8/10 (I: p = 0.002, II: p = 0.0009) | 63.5/9 (p = 3·10⁻¹⁰) |

Ab 3 GeV steigt \(r\) fast monoton von Klasse I (4.25) bis X (4.62). In den Klassen I und II ist die
Krümmung bei 3 GeV noch nicht abgeklungen; Tsallis ist dort besser (ΔAIC ≈ 6–17).

### 5.3 Schwanz ab 4 und 5 GeV: gemeinsamer Index (strenge Fehler, `unc. syst.`)

| Klasse | \(r\) ab 4 GeV | \(\chi^2/\mathrm{ndf}\) | \(r\) ab 5 GeV |
|---|---|---|---|
| I (höchste Multiplizität) | 4.409 ± 0.057 | 2.2/8 | 4.422 ± 0.095 |
| II | 4.466 ± 0.046 | 5.3/8 | 4.463 ± 0.073 |
| III | 4.424 ± 0.047 | 1.4/8 | 4.442 ± 0.074 |
| IV | 4.417 ± 0.048 | 3.6/8 | 4.469 ± 0.076 |
| V | 4.412 ± 0.057 | 1.7/8 | 4.445 ± 0.097 |
| VI | 4.358 ± 0.050 | 6.4/8 | 4.397 ± 0.079 |
| VII | 4.403 ± 0.059 | 1.6/8 | 4.429 ± 0.097 |
| VIII | 4.501 ± 0.071 | 6.1/8 | 4.434 ± 0.121 |
| IX | 4.337 ± 0.067 | 6.1/8 | 4.422 ± 0.109 |
| X (niedrigste) | 4.518 ± 0.117 | 0.9/7 | 4.586 ± 0.220 |
| **gewichtetes Mittel** | **4.417 ± 0.018** | | **4.441** |
| **\(\chi^2\) Konstanz** | **6.2/9 (p = 0.72)** | | **1.1/9 (p = 0.999)** |

Der Pareto-Fit besteht in jeder Klasse (p ≥ 0.60 ab 4 GeV, p ≥ 0.44 ab 5 GeV), ohne Trend über die
Multiplizität. Die scheinbare Multiplizitätsabhängigkeit ab 3 GeV war die Restkrümmung: Klasse I
geht von 4.25 (ab 3 GeV) auf 4.41 (ab 4 GeV) und 4.42 (ab 5 GeV).

### 5.4 Bester Wert

\[
\lambda/k = 4.42 \pm 0.02\,(\text{stat. + klassenunkorreliert}) \pm 0.03\,(\text{Schwelle 4 vs. 5 GeV})
\pm \approx 0.1\,(\text{allen Klassen gemeinsame Systematik})
\]

also \(dN/dp_T \propto p_T^{-5.4}\) für \(p_T \gtrsim 4\) GeV in allen Multiplizitätsklassen.
Der letzte Fehler ist eine grobe obere Abschätzung aus den `full syst.`-Fehlern je Klasse
(≈ 0.13 ab 4 GeV), die sich beim Mitteln nicht verkleinern.

Zum Vergleich: kosmische Strahlung hat \(\lambda/k \approx 1.7\). Der Wert ist also kein
universeller Fermi-Index über verschiedene Systeme, nur innerhalb dieses Systems gleich.

### 5.5 Weitere Befunde

- **Abschneidung (endliche Zeit):** \(\ln p_{\max} \approx 4.0\)–4.1, also \(p_{\max} \approx 55\)–60 GeV,
  oberhalb des letzten Bins (20 GeV). Kein zusätzlicher Inhalt; nur die Schranke
  \(kt \gtrsim \ln(20/3) \approx 1.9\).
- **Pareto gegen Tsallis im Schwanz:** nicht unterscheidbar. Pareto hat fast überall das kleinere
  AIC, aber nur um ΔAIC ≲ 2. Ab 5 GeV läuft Tsallis in vier Klassen an die Schranke \(C \to 0.01\)
  und wird selbst zu einem Potenzgesetz in \(m_T - m\).
### 5.6 Einsatz des Potenzgesetzes je Klasse (strenge Fehler, `unc. syst.`)

Kleinste Schwelle \(p_{T,\min}\), ab der der Pareto-Fit für diese und alle größeren Schwellen
\(p \ge 0.05\) erreicht (`power_law_onset`), dazu der Index, der genau ab dieser Schwelle folgt:

| Klasse | I | II | III | IV | V | VI | VII | VIII | IX | X |
|---|---|---|---|---|---|---|---|---|---|---|
| Einsatz [GeV] | 3.2 | 3.2 | 3.0 | 3.0 | 3.0 | 3.0 | 2.8 | 2.8 | 3.0 | 2.4 |
| \(r\) ab Einsatz | 4.33 ± 0.03 | 4.39 ± 0.03 | 4.35 ± 0.03 | 4.36 ± 0.03 | 4.36 ± 0.03 | 4.37 ± 0.03 | 4.39 ± 0.03 | 4.42 ± 0.03 | 4.49 ± 0.04 | 4.51 ± 0.03 |

- Der Einsatz wandert mit der Multiplizität nach oben, von 2.4 GeV (X, niedrigste) auf 3.2 GeV
  (I und II, höchste), wie es der radiale Fluss erwarten lässt. Die Auflösung ist durch die Bins
  begrenzt (0.2 GeV zwischen 2 und 4 GeV); Unterschiede von einem Bin (IX gegen VII/VIII) sind
  nicht aussagekräftig.
- Konsistent mit §5.2: ab 3 GeV fallen nur I und II durch, III und IX bestehen knapp.
- Der Index **genau ab dem Einsatz** zeigt noch einen Trend (4.33 in I bis 4.51 in X). „Der Fit
  besteht“ heißt also nicht „der Index ist unverzerrt“: knapp oberhalb des Einsatzes zieht die
  Restkrümmung \(r\) nach unten, in den Klassen mit hoher Multiplizität stärker. Ab 4 GeV
  verschwindet der Trend (§5.3). Für \(\lambda/k\) gilt deshalb der Wert ab 4 GeV, nicht der ab
  dem Einsatz.
- Mit den großzügigeren `full syst.`-Fehlern läge der Einsatz tiefer (in VIII–X schon bei
  ≤ 2 GeV); die Zahlen hier sind die strengere Variante.

## 6. Vergleich mit den Erwartungen vorab

| Ziel (Schätzung vor der Auswertung, `validation-chat.txt`) | geschätzt | Ergebnis |
|---|---|---|
| \(\mu_\infty\) besteht über den vollen Bereich | < 2 % | verworfen (\(\chi^2 \approx 4000/42\)) |
| \(\mu_\infty\) besteht im Schwanz | 35–45 % | besteht ab 4 GeV, auch mit strengen Fehlern |
| abgeschnittenes \(\mu_t\) besteht im Schwanz | ≈ 50 % | besteht, aber ohne Mehrwert (Abschneidung jenseits der Daten) |
| Modell schlägt Tsallis im AIC | ≈ 10 % | Schwanz: unentschieden; voller Bereich: Tsallis klar besser |
| (neu) gleicher Index in allen Multiplizitätsklassen | – | ja, ab 4 GeV (\(\chi^2 = 6.2/9\)) |

## 7. Aussagen

Belegt:

> Für \(p_T \gtrsim 4\) GeV beschreibt das stationäre Maß \(\mu_\infty\) des multiplikativen
> Reset-Prozesses die ALICE-\(p+\bar p\)-Spektren (pp, \(\sqrt s = 13\) TeV) in allen zehn
> V0M-Multiplizitätsklassen mit einem gemeinsamen \(\lambda/k = 4.42 \pm 0.02 \pm 0.03\)
> (± ≈ 0.1 korreliert). Die Multiplizität verschiebt nur den Beginn des Potenzgesetzes
> (mit strengen Fehlern von 2.4 GeV in der niedrigsten bis 3.2 GeV in der höchsten Klasse;
> ein unverzerrter gemeinsamer Index ergibt sich ab 4 GeV). Darunter wird \(\mu_\infty\)
> verworfen, während eine Tsallis-Form den ganzen Bereich beschreibt.

Nicht belegt:

- die Dynamik (Ergodizität, Kohärenz, Relaxation), \(k\) und \(\lambda\) einzeln;
- der Mechanismus: harte QCD-Streuung sagt ebenfalls einen universellen Potenzgesetz-Schwanz voraus;
- Universalität über Systeme hinweg (kosmische Strahlung: \(\lambda/k \approx 1.7\)).

## 8. Reproduktion

```bash
T5=data/validation/cern/HEPData-ins1784041-v1/Table_5.yaml
T6=data/validation/cern/HEPData-ins1784041-v1/Table_6.yaml

# Hauptergebnis (§5.3) und Einsatzpunkte (§5.6): strenge Fehler, Schwanz ab 4 GeV
python experiments/validation_cern_protons.py --table $T5 $T6 --column all \
    --syst-label "unc. syst." --ptmin 4

# Fehlerannahmen (§5.2)
python experiments/validation_cern_protons.py --table $T5 $T6 --column all \
    --syst-label "full syst." --ptmin 3 --syst-corr 0.9
```

Jeder Lauf überschreibt `results/validation_cern_protons.png` und
`results/validation_cern_protons_summary.txt`. Die oben zitierten Läufe liegen (nicht committet)
in `results/validation_runs/`.

## 9. Offen

1. ~~Einsatzpunkt je Klasse als Zahl~~: erledigt, §5.6.
2. **CMS \(\Lambda \to p\pi^-\) aus den Open Data:** saubere Proton-Stichprobe aus einzelnen Spuren
   für den ungebinnten Test (Teil C). Braucht CMSSW (Docker), MC-Stichproben für
   Effizienzkorrekturen und Netzzugang; noch nicht begonnen.
3. **CMS-Tabellen** (`ins1608166`, `ins1123117`): nur bis 1.7 GeV, also nur als Bestätigung des
   verworfenen vollen Bereichs nutzbar.
