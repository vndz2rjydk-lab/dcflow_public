# Validation against measured data: proton spectra (ALICE, pp 13 TeV)

Script: `experiments/validation_cern_protons.py`, analysis: `dcflow.analysis.spectra`,
tests: `tests/test_spectra.py`. Planning and discussion: `validation-chat.txt` (log outside the
repository); this page is the authoritative documentation of the results. The extension to the full
\(p_T\) range is described in [Tsallis from the Pareto model](tsallis.md).

!!! success "Result in one sentence"
    For \(p_T \gtrsim 4\) GeV the stationary measure \(\mu_\infty\) of the multiplicative
    reset process (`sign = +1`) describes the ALICE \(p+\bar p\) spectra in **all ten
    multiplicity classes with a common** \(\lambda/k = 4.42 \pm 0.02 \pm 0.03\)
    (± ≈ 0.1 correlated). Below 2–4 GeV \(\mu_\infty\) is clearly rejected; there only a
    Tsallis form describes the data.

!!! warning "What this is not"
    Not a test of the dynamics. The data are a snapshot of a one-time distribution. Only the ratio
    \(\lambda/k\) is observable, neither \(k\) nor \(\lambda\) separately. Ergodicity, coherence,
    coupling and relaxation remain untested. A universal power-law tail at high
    \(p_T\) is also expected from hard QCD scattering; the data are consistent with the model,
    but do not distinguish it from this explanation.

---

## 1. Link between model and data

With `sign = +1`, \(p\) grows exponentially, \(\dot p = kp\), and jumps back to \(p_0\) at rate \(\lambda\)
(Fermi mechanism, multiplicative process with reset). The stationary measure is the
Pareto distribution

\[
P(p > a) = (a/p_0)^{-r}, \qquad \frac{dN}{dp} \propto p^{-(r+1)}, \qquad r = \lambda/k .
\]

With \(\alpha = p_0/p\) this becomes exactly the `sign = −1` model with \(\alpha_0 = 1\):
\(F_\infty(a) = a^r\) on \((0,1]\), \(E_\infty[\alpha^q] = r/(r+q)\). The exact references in
`model/generators.py` therefore apply unchanged.

Finite time (Dirac start, Duhamel): \(\mu_t\) is the power law truncated at
\(p_{\max} = p_0 e^{kt}\). This adds one parameter \(kt\).

## 2. Data

| HEPData | Experiment | Contents | Use |
|---|---|---|---|
| `ins1784041` | ALICE, pp 13 TeV | Tables 5 and 6: \(p+\bar p\), \(\frac{1}{N_\mathrm{evt}}\frac{d^2N}{dy\,dp_T}\), \(\lvert y\rvert<0.5\), 0.3–20 GeV (44 bins), V0M classes I (highest multiplicity) to X (lowest) | **main data set** |
| `ins1608166` | CMS, pp 13 TeV | \(\pi, K, p\) via \(dE/dx\), 0.1–1.7 GeV | not analyzed (no tail) |
| `ins1123117` | CMS, pp 0.9/2.76/7 TeV | as above | not analyzed |

Errors in the ALICE tables: `stat`, `full syst.` and `unc. syst.`. `unc. syst.` is the **part** of
`full syst.` that is uncorrelated between multiplicity classes; adding both counts it twice.
The correlation of the systematics between \(p_T\) bins is not given.

The files live in `data/validation/cern/`. Only ALICE tables 5 and 6
(`HEPData-ins1784041-v1/Table_5.yaml`, `Table_6.yaml`) are committed; the other files are not.

## 3. Method

| Step | Implementation |
|---|---|
| Model | bin averages of \(p^{-(r+1)}\), free normalization; truncated variant with \(\ln p_{\max}\) |
| Comparison | Tsallis/Lévy \(dN/dp_T \propto p_T[1+(m_T-m)/(nC)]^{-n}\) (standard form for hadron spectra) |
| Fit | \(\chi^2\) with covariance \(C = \mathrm{diag}(\sigma_\mathrm{stat}^2) + (1-\rho)\,\mathrm{diag}(\sigma_\mathrm{syst}^2) + \rho\,\sigma_\mathrm{syst}\sigma_\mathrm{syst}^T\), normalization profiled analytically, errors from the curvature of \(\chi^2\) |
| Multistart | Pareto fit from \(r \in \{1, 2, 3, 4.5, 6, 9\}\); at \(\rho = 0.9\), \(\chi^2\) has local minima (flat shape with small normalization), and a single start got stuck there |
| Model comparison | AIC on the same range |
| Local index | Pareto fit for increasing \(p_{T,\min}\) |
| Universality | weighted mean of \(r\) over the classes and \(\chi^2\) against constancy |
| Onset of the power law | smallest threshold from which the Pareto fit reaches \(p \ge 0.05\) for this and all larger thresholds (`power_law_onset`) |

Error assumptions that bracket the truth:

- `full syst.`, \(\rho = 0\): generous (per-bin errors too large, \(\chi^2/\mathrm{ndf} \ll 1\)).
- `full syst.`, \(\rho = 0.5\) and \(0.9\): more realistic for the shape.
- `unc. syst.` + `stat`: strict; correct for **comparing the classes**, rather too strict for the absolute
  shape (the part common to all bins is missing).

## 4. Checking the analysis (synthetic)

| Sample (\(n = 20\,000\), \(p_0 = 3\) GeV) | \(\hat r\) | KS p | AD p | Moments p | Verdict |
|---|---|---|---|---|---|
| Model ensemble (PDMP, `sign = +1`, \(\lambda/k = 1.7\)) | 1.697 ± 0.012 | 0.40 | 0.58 | 0.85 | passes, \(\hat r\) correct, Hill index flat |
| Tsallis control (\(n = 7\), \(C = 0.18\) GeV) | 4.26 ± 0.03 | 0.005 | 0.005 | 0.005 | rejected (bootstrap lower bound), Hill index drifts |

\(W_1\) in \(\arctan\alpha\) does not separate the two (control 4.4·10⁻³, model 7.4·10⁻³) and serves
only for description, not for the decision.

## 5. Results

### 5.1 Full range (0.3–20 GeV): power law rejected

| | \(\chi^2/\mathrm{ndf}\) (classes I–X) |
|---|---|
| Pareto \(\mu_\infty\) | 3546–4510 / 41–42 |
| Pareto with truncation | identical (truncation beyond the data) |
| Tsallis | 8.9–31.7 / 40–41, \(n\) from 10.1 (I) to 7.1 (X) |

The local index rises from ≈ 1.6 at 0.3 GeV to ≈ 4.3 at 3 GeV: the spectrum is curved at small
\(p_T\) (proton mass, radial flow).

### 5.2 Tail from 3 GeV: depends on the error assumptions

| Error assumption | Pareto \(\chi^2/\mathrm{ndf}\) | passes in | \(\chi^2\) constancy of \(r\) |
|---|---|---|---|
| `full syst.`, \(\rho = 0\) | 0.7–3.1 / 12–13 | 10/10 | 7.5/9 (p = 0.58) |
| `full syst.`, \(\rho = 0.5\) | 1.2–5.5 / 13 | 10/10 | 11.8/9 (p = 0.23) |
| `full syst.`, \(\rho = 0.9\) | 3.3–18.0 / 12–13 | 10/10 (p ≥ 0.16) | 26.6/9 (p = 0.002) |
| `unc. syst.` | 4.9–35.0 / 12–13 | 8/10 (I: p = 0.002, II: p = 0.0009) | 63.5/9 (p = 3·10⁻¹⁰) |

From 3 GeV, \(r\) rises almost monotonically from class I (4.25) to X (4.62). In classes I and II the
curvature at 3 GeV has not yet died out; Tsallis is better there (ΔAIC ≈ 6–17).

### 5.3 Tail from 4 and 5 GeV: common index (strict errors, `unc. syst.`)

| Class | \(r\) from 4 GeV | \(\chi^2/\mathrm{ndf}\) | \(r\) from 5 GeV |
|---|---|---|---|
| I (highest multiplicity) | 4.409 ± 0.057 | 2.2/8 | 4.422 ± 0.095 |
| II | 4.466 ± 0.046 | 5.3/8 | 4.463 ± 0.073 |
| III | 4.424 ± 0.047 | 1.4/8 | 4.442 ± 0.074 |
| IV | 4.417 ± 0.048 | 3.6/8 | 4.469 ± 0.076 |
| V | 4.412 ± 0.057 | 1.7/8 | 4.445 ± 0.097 |
| VI | 4.358 ± 0.050 | 6.4/8 | 4.397 ± 0.079 |
| VII | 4.403 ± 0.059 | 1.6/8 | 4.429 ± 0.097 |
| VIII | 4.501 ± 0.071 | 6.1/8 | 4.434 ± 0.121 |
| IX | 4.337 ± 0.067 | 6.1/8 | 4.422 ± 0.109 |
| X (lowest) | 4.518 ± 0.117 | 0.9/7 | 4.586 ± 0.220 |
| **weighted mean** | **4.417 ± 0.018** | | **4.441** |
| **\(\chi^2\) constancy** | **6.2/9 (p = 0.72)** | | **1.1/9 (p = 0.999)** |

The Pareto fit passes in every class (p ≥ 0.60 from 4 GeV, p ≥ 0.44 from 5 GeV), with no trend over
multiplicity. The apparent multiplicity dependence from 3 GeV was the residual curvature: class I
goes from 4.25 (from 3 GeV) to 4.41 (from 4 GeV) and 4.42 (from 5 GeV).

### 5.4 Best value

\[
\lambda/k = 4.42 \pm 0.02\,(\text{stat. + class-uncorrelated}) \pm 0.03\,(\text{threshold 4 vs. 5 GeV})
\pm \approx 0.1\,(\text{systematics common to all classes})
\]

i.e. \(dN/dp_T \propto p_T^{-5.4}\) for \(p_T \gtrsim 4\) GeV in all multiplicity classes.
The last error is a rough upper estimate from the `full syst.` errors per class
(≈ 0.13 from 4 GeV), which do not shrink when averaging.

For comparison: cosmic rays have \(\lambda/k \approx 1.7\). The value is therefore not a
universal Fermi index across different systems, only the same within this system.

### 5.5 Further findings

- **Truncation (finite time):** \(\ln p_{\max} \approx 4.0\)–4.1, i.e. \(p_{\max} \approx 55\)–60 GeV,
  above the last bin (20 GeV). No additional content; only the bound
  \(kt \gtrsim \ln(20/3) \approx 1.9\).
- **Pareto versus Tsallis in the tail:** indistinguishable. Pareto has the smaller AIC almost everywhere,
  but only by ΔAIC ≲ 2. From 5 GeV, Tsallis runs into the bound \(C \to 0.01\) in four classes
  and itself becomes a power law in \(m_T - m\).

### 5.6 Onset of the power law per class (strict errors, `unc. syst.`)

Smallest threshold \(p_{T,\min}\) from which the Pareto fit reaches \(p \ge 0.05\) for this and all larger
thresholds (`power_law_onset`), together with the index obtained from exactly this threshold:

| Class | I | II | III | IV | V | VI | VII | VIII | IX | X |
|---|---|---|---|---|---|---|---|---|---|---|
| Onset [GeV] | 3.2 | 3.2 | 3.0 | 3.0 | 3.0 | 3.0 | 2.8 | 2.8 | 3.0 | 2.4 |
| \(r\) from onset | 4.33 ± 0.03 | 4.39 ± 0.03 | 4.35 ± 0.03 | 4.36 ± 0.03 | 4.36 ± 0.03 | 4.37 ± 0.03 | 4.39 ± 0.03 | 4.42 ± 0.03 | 4.49 ± 0.04 | 4.51 ± 0.03 |

- The onset moves up with multiplicity, from 2.4 GeV (X, lowest) to 3.2 GeV
  (I and II, highest), as radial flow would lead one to expect. The resolution is limited by the bins
  (0.2 GeV between 2 and 4 GeV); differences of one bin (IX versus VII/VIII) are
  not meaningful.
- Consistent with §5.2: from 3 GeV only I and II fail, III and IX pass narrowly.
- The index **from exactly the onset** still shows a trend (4.33 in I to 4.51 in X). "The fit
  passes" therefore does not mean "the index is unbiased": just above the onset the
  residual curvature pulls \(r\) down, more strongly in the high-multiplicity classes. From 4 GeV
  the trend disappears (§5.3). For \(\lambda/k\) the value from 4 GeV therefore applies, not the one from
  the onset.
- With the more generous `full syst.` errors the onset would be lower (already at
  ≤ 2 GeV in VIII–X); the numbers here are the stricter variant.

## 6. Comparison with the expectations beforehand

| Goal (estimate before the analysis, `validation-chat.txt`) | estimated | result |
|---|---|---|
| \(\mu_\infty\) passes over the full range | < 2 % | rejected (\(\chi^2 \approx 4000/42\)) |
| \(\mu_\infty\) passes in the tail | 35–45 % | passes from 4 GeV, also with strict errors |
| truncated \(\mu_t\) passes in the tail | ≈ 50 % | passes, but adds nothing (truncation beyond the data) |
| model beats Tsallis in AIC | ≈ 10 % | tail: undecided; full range: Tsallis clearly better |
| (new) same index in all multiplicity classes | – | yes, from 4 GeV (\(\chi^2 = 6.2/9\)) |

## 7. Statements

Established:

> For \(p_T \gtrsim 4\) GeV the stationary measure \(\mu_\infty\) of the multiplicative
> reset process describes the ALICE \(p+\bar p\) spectra (pp, \(\sqrt s = 13\) TeV) in all ten
> V0M multiplicity classes with a common \(\lambda/k = 4.42 \pm 0.02 \pm 0.03\)
> (± ≈ 0.1 correlated). Multiplicity only shifts the onset of the power law
> (with strict errors from 2.4 GeV in the lowest to 3.2 GeV in the highest class;
> an unbiased common index results from 4 GeV on). Below that \(\mu_\infty\)
> is rejected, while a Tsallis form describes the whole range.

Not established:

- the dynamics (ergodicity, coherence, relaxation), \(k\) and \(\lambda\) separately;
- the mechanism: hard QCD scattering also predicts a universal power-law tail;
- universality across systems (cosmic rays: \(\lambda/k \approx 1.7\)).

## 8. Reproduction

```bash
T5=data/validation/cern/HEPData-ins1784041-v1/Table_5.yaml
T6=data/validation/cern/HEPData-ins1784041-v1/Table_6.yaml

# main result (§5.3) and onset points (§5.6): strict errors, tail from 4 GeV
python experiments/validation_cern_protons.py --table $T5 $T6 --column all \
    --syst-label "unc. syst." --ptmin 4

# error assumptions (§5.2)
python experiments/validation_cern_protons.py --table $T5 $T6 --column all \
    --syst-label "full syst." --ptmin 3 --syst-corr 0.9
```

Each run overwrites `results/validation_cern_protons.png` and
`results/validation_cern_protons_summary.txt`. The runs quoted above are stored (not committed)
in `results/validation_runs/`.

## 9. Open

1. ~~Onset point per class as a number~~: done, §5.6.
2. **CMS \(\Lambda \to p\pi^-\) from the Open Data:** a clean proton sample from individual tracks
   for the unbinned test (part C). Needs CMSSW (Docker), MC samples for
   efficiency corrections and network access; not started yet.
3. **CMS tables** (`ins1608166`, `ins1123117`): only up to 1.7 GeV, so usable only as confirmation of the
   rejected full range.
