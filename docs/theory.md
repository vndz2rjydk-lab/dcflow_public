# Modell und Mathematik

## Das 1D-Modell

\[
\partial_t \rho = k\,\partial_\alpha(\alpha\rho) - \lambda\rho + \lambda\,\delta(\alpha-\alpha_0)
\qquad\text{auf } (0,\alpha_0].
\]

**Teilchenbild (PDMP).** Ein Teilchen folgt dem deterministischen Fluss
\(\varphi_t(\alpha) = \alpha\, e^{s k t}\) (Drift \(v = s k\alpha\), Standard \(s=-1\)) und springt
zu Poisson-Zeiten mit Rate \(\lambda\) zurück nach \(\alpha_0\).

**Generator** (Code: `DriftResetGenerator.apply`):

\[
(Af)(\alpha) = s k \alpha f'(\alpha) + \lambda\bigl(f(\alpha_0) - f(\alpha)\bigr).
\]

**Erhaltungsform ohne Delta.** Fluss \(F = -k\alpha\rho\), Gleichung
\(\partial_t\rho + \partial_\alpha F = -\lambda\rho\) auf \((0,\alpha_0)\),
Einstrom bei \(\alpha_0\): \(\rho(\alpha_0,t) = \lambda/(k\alpha_0)\), bei \(\alpha = 0\): \(F=0\).

**Vorzeichen.** `sign = −1` ist das Modell oben (Träger \([0,\alpha_0]\)).
`sign = +1` ist die Pareto-Variante auf \([\alpha_0,\infty]\); Masse kann dort nach \(\infty\)
wandern, deshalb arbeitet der Code auf der Kompaktifizierung \(\hat{\mathbb R} = \mathbb R\cup\{\infty\}\)
(Punkt \(\infty\) als `np.inf`).

## Lösung als Dirac-Kamm (Duhamel)

\[
\mu_t = e^{-\lambda t}\,\varphi_t{}_\#\mu_0 + \int_0^t \lambda e^{-\lambda u}\,\delta_{\varphi_u(\alpha_0)}\,du .
\]

- Erster Term: die Atome von \(\mu_0\) werden transportiert, ihre Masse fällt mit \(e^{-\lambda t}\).
- Zweiter Term: hängt nicht von \(\mu_0\) ab; `SemiGroupEvolution` diskretisiert ihn mit
  Gauß-Legendre auf \([0,t]\) und normiert die Gewichte auf die exakte Quellmasse \(1-e^{-\lambda t}\).
- Masse: \(M(t) = 1 + (M_0-1)e^{-\lambda t}\), also \(\dot M = \lambda(1-M)\).
  Die Resetrate ist \(\lambda\) (konstant), nicht \(\lambda M(t)\).

Stationäres Maß (\(t\to\infty\)), Code: `stationary_measure` per Gauß-Laguerre:

\[
\mu_\infty = \int_0^\infty \lambda e^{-\lambda u}\,\delta_{\varphi_u(\alpha_0)}\,du
= \text{Gesetz von } \varphi_U(\alpha_0),\ U\sim\mathrm{Exp}(\lambda).
\]

## Exakte Referenzen (1D, `sign = −1`)

| Größe | Formel | Code (`dcflow.model.generators`) |
|---|---|---|
| Dichte | \(\rho_\infty(\alpha) = \tfrac{\lambda}{k}\alpha_0^{-\lambda/k}\alpha^{\lambda/k-1}\) | `stationary_density` |
| Verteilungsfunktion | \(F_\infty(a) = (a/\alpha_0)^{\lambda/k}\) | `stationary_cdf` |
| Momente | \(E_\infty[\alpha^p] = \alpha_0^p\,\lambda/(\lambda+pk)\) | `stationary_moment` |
| Mittel | \(E_\infty[\alpha] = \alpha_0\lambda/(\lambda+k)\) | `stationary_mean` |
| Varianz | \(E_\infty[\alpha^2]-E_\infty[\alpha]^2\) | `stationary_variance` |
| Autokorrelation | \(\mathrm{Corr}(\alpha_0,\alpha_\tau) = e^{-(\lambda+k)\lvert\tau\rvert}\) | `stationary_autocorrelation` |
| Int. Autokorrelationszeit | \(\tau_\mathrm{int} = 1/(\lambda+k)\) | `integrated_autocorrelation_time` |
| Zeitmittel-Streuung | \(\mathrm{Var}\bigl[\tfrac1T\int_0^T\alpha\,ds\bigr]\approx 2\tau_\mathrm{int}\mathrm{Var}_\infty[\alpha]/T\) | in `experiments/ergodicity.py` |
| Kopplung | \(P(\text{getrennt}) = e^{-\lambda t}\), \(E\lvert\alpha_t-\alpha'_t\rvert = \lvert\alpha_0-\alpha_0'\rvert e^{-(\lambda+k)t}\) | in `experiments/ergodicity.py` |

Aus der Kopplung folgt \(W_1(\mu_t,\mu'_t)\le W_1(\mu_0,\mu'_0)\,e^{-(\lambda+k)t}\) für Dirac-Starts.

!!! note "Mittelwert zur Zeit t"
    \(E[\alpha_t] = e^{-(\lambda+k)t}\alpha_{\text{init}} + E_\infty[\alpha]\bigl(1-e^{-(\lambda+k)t}\bigr)\);
    benutzt als exakte Kurve in Kriterium 1.

## Das 2D-Modell auf \(\hat{\mathbb R}^2 \cong S^2\)

\[
\partial_t\rho + \nabla\cdot(Ax\,\rho) = -\lambda\rho + \lambda\,\delta(x-x_0),\qquad x\in\mathbb R^2,
\]

Fluss \(\varphi_t(x) = e^{At}x\). Standardfall Spirale \(A = s k I + \omega J\),
\(J = \begin{pmatrix}0&-1\\1&0\end{pmatrix}\) (`LinearDriftResetGenerator2D.spiral`).
\(\mu_\infty\) ist singulär (getragen von der Spiralbahn von \(x_0\)), es gibt keine 2D-Dichte.
Deshalb werden Maße über die inverse stereographische Projektion auf \(S^2\) eingebettet
(\(\infty\mapsto\) Nordpol) und mit einem Gauß-Kern auf \(S^2\) verglichen (`SphereRFF`).

Exakte Referenzen für Hurwitz-\(A\) (\(\operatorname{Re}\sigma(A)<0\)), \(B := A-\lambda I\)
(Code: `dcflow.model.planar`):

| Größe | Formel | Code |
|---|---|---|
| Mittel | \(m_\infty = \lambda(\lambda I - A)^{-1}x_0\) | `stationary_mean_2d` |
| Mittel zur Zeit t | \(E[x_t] = m_\infty + e^{Bt}(x_\text{init}-m_\infty)\) | `mean_at` |
| Kovarianz | \((A-\tfrac\lambda2)S + S(A-\tfrac\lambda2)^T = -\lambda x_0x_0^T,\ \Sigma = S - m_\infty m_\infty^T\) | `stationary_covariance_2d` |
| Autokovarianz | \(\mathrm{Cov}(x_\tau,x_0) = e^{B\tau}\Sigma\) | `stationary_autocovariance_2d` |
| \(\tau_{\mathrm{int},i}\) | \([(\lambda I-A)^{-1}\Sigma]_{ii}/\Sigma_{ii}\) | `integrated_autocorrelation_times_2d` |
| Spektrum | \(S_{ii}(f) = 2[(i\Omega-B)^{-1}\Sigma + \Sigma(-i\Omega-B^T)^{-1}]_{ii},\ \Omega=2\pi f\) | `stationary_spectrum_2d` |
| Kopplung | \(E\lvert x_t-x'_t\rvert = e^{-\lambda t}\lvert e^{At}\Delta x_0\rvert\) | `coupling_distance_2d` |

## Das 2D-Modell mit Diffusion { #planar-diffusion }

Die Spirale mit konstantem Rauschen in \(x\in\mathbb R^2\), also Fokker-Planck mit Reset
(Code: `dcflow.model.planar_diffusion`, `dcflow.solvers.planar_diffusion`, `PlanarDiffusionSimulator`):

\[
\partial_t\rho=-\nabla\cdot(Ax\,\rho)+D\,\Delta\rho-\lambda\rho+\lambda\,\mathcal N(x_0,v_0I),\qquad A=skI+\omega J .
\]

**Teilchenbild.** \(dx=Ax\,dt+\sqrt{2D}\,dW\), mit Rate \(\lambda\) ein Sprung nach \(x_0\), für \(v_0>0\) mit Gauß-Streuung.
Anders als beim [Modell in \(\ln\alpha\)](#schroedinger) ist das Rauschen additiv. Für \(s=-1\) sind deshalb alle Momente endlich.

**Lösung als Gauß-Kamm.** \(A\) dreht und streckt isotrop, ein rundes Paket bleibt rund:

\[
\mathcal N(m,vI)\;\mapsto\;\mathcal N\bigl(e^{At}m,\,v(t)I\bigr),\qquad
v(t)=v\,e^{2skt}+D\,\frac{e^{2skt}-1}{sk}.
\]

Die Duhamel-Formel ergibt eine Mischung solcher Pakete (`GaussianComb`), das Gegenstück zum Dirac-Kamm.

| Größe (\(s=-1\)) | Formel | Code |
|---|---|---|
| Mittel | \(m_\infty=\lambda(\lambda I-A)^{-1}x_0\), unabhängig von \(D\) | `stationary_mean_pd` |
| Kovarianz | \(\Sigma_D=\Sigma_0+\dfrac{2D+\lambda v_0}{\lambda+2k}\,I\) | `stationary_covariance_pd` |
| Autokovarianz | \(e^{(A-\lambda I)\tau}\,\Sigma_D\), Rate \(\lambda+k\) und Frequenz \(\omega\) wie ohne Diffusion | `stationary_autocovariance_pd` |
| \(\tau_{\mathrm{int},i}\) | \([(\lambda I-A)^{-1}\Sigma_D]_{ii}/\Sigma_{D,ii}\) | `integrated_autocorrelation_times_pd` |
| Kopplung | wie ohne Diffusion, bei gleichen Resets und gleichem Rauschen | `coupling_distance_2d(g.drift, …)` |

**Was sich ändert.** \(\mu_\infty\) ist nicht mehr singulär auf der Spiralbahn, sondern hat eine Dichte. Für \(v_0=0\) ist sie bei
\(x_0\) logarithmisch unbeschränkt (Punktquelle in 2D), für \(v_0>0\) glatt. Die Ergodizität ändert sich nicht: Die
Totalvariation fällt weiterhin mindestens wie \(2e^{-\lambda t}\).

**Quantenanschluss.** Für \(D=k/4\), \(v_0=\tfrac14\), \(s=-1\) ist das genau die Gleichung der Wigner-Funktion des
[gedämpften Oszillators](#das-quantenmodell) mit kohärentem Reset \(\lvert\alpha_0\rangle\), \(x_0=(\operatorname{Re}\alpha_0,\operatorname{Im}\alpha_0)\)
(`PlanarDiffusionResetGenerator.wigner`). Das Vakuumrauschen ist das Gleichgewicht \(D/k=\tfrac14\) aus Diffusion und Dämpfung.

## Abstände zwischen Maßen

**MMD (RKHS).** Für einen beschränkten, charakteristischen Kern \(\kappa\):
\(\mathrm{MMD}(\mu,\nu) = \lVert m_\mu - m_\nu\rVert_{\mathcal H}\),
\(\mathrm{MMD}^2 = \iint\kappa\,d\mu\,d\mu - 2\iint\kappa\,d\mu\,d\nu + \iint\kappa\,d\nu\,d\nu\).
In 1D Gauß-Kern in \(z = \arctan\alpha\) (`Observables.mmd`), in 2D Gauß-Kern auf \(S^2\),
approximiert durch zufällige Fourier-Merkmale (`SphereRFF`).

**Wasserstein-1.** In 1D \(W_1(\mu,\nu) = \int\lvert F_\mu - F_\nu\rvert\).
`Observables.wasserstein1` misst in \(z=\arctan\alpha\) (endlich, auch wenn Masse nach \(\infty\) geht);
`ergodicity.w1_to_cdf` misst in der \(\alpha\)-Koordinate gegen die exakte Verteilungsfunktion.

## Ergodizität und Kohärenz

- **Birkhoff:** Zeitmittel \(A_T = \frac1T\int_0^T f(\alpha_s)\,ds\) einer Trajektorie gegen das
  Ensemble-Mittel \(\int f\,d\mu_\infty\). Im Maßraum: Aufenthaltsmaß \(\frac1T\int_0^T\delta_{\alpha_s}ds\to\mu_\infty\),
  erwartete Rate \(T^{-1/2}\).
- **Zeitliche Kohärenz:** Autokorrelation, \(\tau_\mathrm{int}\), Spektrum (Lorentz-Form in 1D).
- **Kopplung:** zwei Startpunkte mit denselben Resetzeiten verschmelzen beim ersten Reset.

## Diffusion und Schrödinger-Form { #schroedinger }

**Motivation.** Das 1D-Modell ist in \(x=\ln\alpha\) eine Leaky-Box-Gleichung mit konstanter Drift, Verlust
und Quelle, aber ohne Diffusion. Mit einer Diffusion \(D>0\) in \(x\) lässt es sich auf einen
Schrödinger-Operator in imaginärer Zeit abbilden. Damit wird die Konvergenz gegen \(\mu_\infty\) spektral
zugänglich. Vier Fragen stehen dahinter:

- **F1** Welche Konvergenzrate gilt in welcher Norm?
- **F2** Wie geht das Modell für \(D\to0\) in das 1D-Modell über?
- **F3** Gelten Birkhoff-Mittel und CLT mit Diffusion weiter, und wo versagen sie?
- **F4** Was ändert ein ortsabhängiges Potential?

Code: `dcflow.model.log_diffusion`, `dcflow.solvers.schroedinger`, `LogDiffusionSimulator`. Ausführlicher
Plan mit Herleitungen: `schroedinger.txt`. In diesem Abschnitt ist \(x=\ln\alpha\), nicht der Punkt des 2D-Modells.

### Modell

Mit \(x=\ln\alpha\), \(x_0=\ln\alpha_0\), \(p(x)=\alpha\rho(\alpha)\) und \(\mu=sk\):

\[
\partial_t p = -\mu\,\partial_x p + D\,\partial_x^2 p - \lambda p + \lambda\,\delta(x-x_0).
\]

**Teilchenbild.** \(dX=\mu\,dt+\sqrt{2D}\,dW\), dazu mit Rate \(\lambda\) ein Sprung nach \(x_0\). In \(\alpha\) ist das
multiplikatives Rauschen, in Itô-Form \(d\alpha=(\mu+D)\,\alpha\,dt+\sqrt{2D}\,\alpha\,dW\).
Der Träger ist \((0,\infty)\) statt \((0,\alpha_0]\). Die Masse folgt wie bisher \(\dot M=\lambda(1-M)\).
Einen deterministischen Fluss gibt es nicht mehr, deshalb ist `LogDiffusionResetGenerator` keine
Unterklasse von `Generator`.

### Abbildung auf einen Schrödinger-Operator

Die Substitution \(p=e^{\mu(x-x_0)/2D}\,\psi\) entfernt den Driftterm:

\[
\partial_t\psi=-H\psi+\lambda\,\delta(x-x_0),\qquad H=-D\,\partial_x^2+V,\qquad V=\frac{\mu^2}{4D}+\lambda .
\]

Das ist die Schrödinger-Gleichung mit \(t_S=-it\) und der Zuordnung \(\hbar/2m\leftrightarrow D\),
\(V/\hbar\leftrightarrow\mu^2/4D+\lambda\). Der Verlust verschiebt das Potential, der Reset ist ein Quellterm. In der
Differenz zweier Lösungen gleicher Masse fällt die Quelle weg, dort bestimmt allein \(H\) die Relaxation.

Für ortsabhängige Drift \(\mu(x)\) und Verlustrate \(\gamma(x)\) gilt \(p=e^\Phi\psi\) mit \(\Phi'=\mu/2D\) und
(Code: `schroedinger_potential`)

\[
V(x)=\frac{\mu(x)^2}{4D}+\frac{\mu'(x)}2+\gamma(x).
\]

**Spektrum von \(H\).**

| Fall | Spektrum |
|---|---|
| Ganz \(\mathbb R\), konstante Koeffizienten | rein stetig, \([\lambda+\mu^2/4D,\infty)\) |
| Kasten der Länge \(L\), Dirichlet-Rand | \(E_n=\lambda+\mu^2/4D+D(n\pi/L)^2,\ n=1,2,\dots\) |
| \(\mu(x)=-\kappa x\) (Ornstein-Uhlenbeck, harmonischer Oszillator) | \(E_n=\lambda+n\kappa,\ n=0,1,\dots\) |

!!! warning "Grenzen der Analogie"
    - Imaginäre Zeit: \(e^{-Ht}\) ist eine Kontraktion, es gibt keine Interferenz und keine Unitarität.
    - \(p\) ist selbst die Dichte, nicht \(\lvert\psi\rvert^2\). Das [Quantenmodell](#das-quantenmodell) ist etwas anderes.
    - \(D=0\) ist singulär, denn \(e^{\mu x/2D}\) existiert dort nicht. \(D\to0\) entspricht dem
      semiklassischen Grenzfall, die Bahnen werden zu denen des PDMP.

### Stationäres Maß

Mit \(R=\sqrt{\mu^2+4D\lambda}\) und \(r_\pm=(\mu\pm R)/2D\) ist

\[
p_\infty(x)=\frac{\lambda}{R}\,
\begin{cases}e^{r_+(x-x_0)} & x<x_0\\ e^{r_-(x-x_0)} & x>x_0,\end{cases}
\]

in \(\alpha\) also eine doppelte Pareto-Verteilung. Für \(D\to0\) und \(s=-1\) geht \(r_+\to\lambda/k\) und
\(r_-\to-\infty\): Es bleibt \(\rho_\infty\propto\alpha^{\lambda/k-1}\) auf \((0,\alpha_0]\). Der Sprung der Dichte bei
\(\alpha_0\) wird für \(D>0\) zu einer Randschicht der Breite \(\sim D/k\). Evaneszent und symmetrisch um \(x_0\) ist
\(\psi_\infty\propto e^{-R\lvert x-x_0\rvert/2D}\), die Greensche Funktion von \(H\), nicht \(p_\infty\).

### Exakte Referenzen

Für beide Vorzeichen; die Bedingungen in der dritten Spalte gelten für \(\mu=-k\).

| Größe | Formel | Endlich für | Code |
|---|---|---|---|
| Dichte, Verteilungsfunktion | siehe oben | immer | `stationary_log_density_ld`, `stationary_density_ld`, `stationary_log_cdf_ld`, `stationary_cdf_ld` |
| Momente | \(E_\infty[\alpha^q]=\alpha_0^q\,\lambda/(\lambda-q\mu-Dq^2)\) | \(-r_+<q<-r_-\) | `stationary_moment_ld` |
| Mittel | \(\alpha_0\,\lambda/(\lambda-\mu-D)\) | \(D<\lambda+k\) | `stationary_mean_ld`, `mean_at_ld` |
| Varianz | \(E_\infty[\alpha^2]-E_\infty[\alpha]^2\) | \(4D<\lambda+2k\) | `stationary_variance_ld` |
| Log-Momente | \(E_\infty[x]=x_0+\mu/\lambda,\ \mathrm{Var}_\infty[x]=\mu^2/\lambda^2+2D/\lambda\) | immer | `stationary_log_mean_ld`, `stationary_log_variance_ld` |
| Autokorrelation \(\alpha\) | \(e^{-(\lambda-\mu-D)\tau},\ \tau_\mathrm{int}=1/(\lambda-\mu-D)\) | \(4D<\lambda+2k\) | `stationary_autocorrelation_ld`, `integrated_autocorrelation_time_ld` |
| Autokorrelation \(x\) | \(e^{-\lambda\tau},\ \tau_\mathrm{int}=1/\lambda\) | immer | dieselben mit `log=True` |
| Kopplung | \(E\lvert\alpha_t-\alpha'_t\rvert=\lvert\alpha_0-\alpha'_0\rvert e^{-(\lambda-\mu-D)t}\), \(E\lvert x_t-x'_t\rvert=\lvert x_0-x'_0\rvert e^{-\lambda t}\) | immer | `coupling_distance_ld` |
| Übergang \(D\to0\) | \(W_1(\mu_D,\mu_0)\approx 2D/(e\,k)\) in \(x\), führende Ordnung | immer | `w1_to_zero_diffusion` (geschlossen) |

Nicht existierende Momente lösen einen `ValueError` aus. Synchrone Kopplung heißt hier: gleiche Resetzeiten
**und** gleiche Brownsche Bahn, \(P(\text{getrennt})=e^{-\lambda t}\) bleibt gültig.

### Ein Prozess, mehrere Raten (F1)

| Abstand | Rate | Aussage | Code |
|---|---|---|---|
| Totalvariation | \(\lambda\) | Schranke \(2e^{-\lambda t}\); zwei Dirac-Starts: zusätzlich \(t^{-1/2}\) | `total_variation_ld` |
| \(W_1\) in \(\alpha\) | \(\lambda-\mu-D\), für \(\mu=-k\) also \(\lambda+k-D\) | exakt für zwei Dirac-Starts | `coupling_distance_ld` |
| \(W_1\) in \(x\) | \(\lambda\) | exakt für zwei Dirac-Starts | `coupling_distance_ld` (`log=True`) |
| \(\lVert\psi\rVert\), \(L^2\) mit Gewicht \(e^{-\mu(x-x_0)/D}\) | \(\lambda+\mu^2/4D=\inf\operatorname{spec}H\) | obere Schranke; zwei Dirac-Starts: mal \(t^{-1/4}\) | `psi_distance_ld` |
| Punktweise, \(x\) fest | \(\lambda+\mu^2/4D\) | asymptotisch, mal \(t^{-1/2}\) | `log_density_difference_ld` |

Alle Raten zusammen liefert `relaxation_rates_ld`. Die \(\psi\)-Rate widerspricht der kleineren TV-Rate nicht:
Die Differenz wandert mit der Drift von der festen Stelle \(x\) weg. Für \(D\to0\) divergiert die \(\psi\)-Rate und das
Gewicht entartet, sie überträgt sich also nicht auf das 1D-Modell ohne Diffusion.

### Ergodizität mit Diffusion (F3)

Für \(\mu=-k\):

| Bereich | Folge für \(\alpha\) |
|---|---|
| \(4D<\lambda+2k\) | Varianz endlich, CLT und z-Scores gültig |
| \((\lambda+2k)/4\le D<\lambda+k\) | Mittel endlich, Varianz unendlich: Birkhoff gilt, z-Scores sind wertlos |
| \(D\ge\lambda+k\) | kein endliches Mittel, das Zeitmittel von \(\alpha\) divergiert |

\(\ln\alpha\) hat immer alle Momente und dient deshalb als robuste Observable.

### Bezug zur Fermi-Beschleunigung

Mit \(x=\ln E\), \(\mu=1/\tau_\mathrm{acc}>0\) und \(\lambda=1/\tau_\mathrm{esc}\) ist \(p_\infty\) rechts der Injektion das
Potenzgesetz \(N(E)\propto E^{-(1+s_+)}\), \(s_+=-r_-\). Für schwache Diffusion (\(4D\lambda\ll\mu^2\)) ist
\(s_+\approx\tau_\mathrm{acc}/\tau_\mathrm{esc}\), für \(4D\lambda\gg\mu^2\) ist \(s_+\approx\sqrt{\lambda/D}\). Rein stochastische
Beschleunigung (Fermi II, \(\mu=3D\)) ergibt den Exponenten \(-\tfrac12+\sqrt{9/4+\lambda/D}\). Fermi dient hier nur als
Motivation, ein Vergleich mit gemessenen Spektren ist nicht Teil des Projekts.

!!! note "Offen: ortsabhängiges Potential (F4)"
    Umgesetzt und geprüft ist nur das Spektrum des Oszillators. Für eine ortsabhängige Verlustrate \(\gamma(x)\) müsste
    die massenerhaltende Quelle \(\delta(x-x_0)\int\gamma p\,dx\) lauten, sie hinge also von \(p\) ab. Das ist nicht
    implementiert, `SchroedingerSolver.stationary` bricht dann mit einem `ValueError` ab.

## Das Quantenmodell

Gedämpfter harmonischer Oszillator (eine Mode, \(n = a^\dagger a\)) mit zufälligem Reset in einen
reinen Zustand \(\varphi_0\), als Lindblad-Gleichung (Code: `dcflow.model.quantum`):

\[
\dot\rho = i\omega[n,\rho] + 2k\bigl(a\rho a^\dagger - \tfrac12\{n,\rho\}\bigr)
+ \lambda\bigl(\lvert\varphi_0\rangle\langle\varphi_0\rvert\operatorname{Tr}\rho - \rho\bigr).
\]

Die Dämpfung beschreibt Verluste an ein Bad bei Temperatur 0. Mit \(X = (a+a^\dagger)/2\),
\(Y = (a-a^\dagger)/(2i)\) ist \(\langle a\rangle = \langle X\rangle + i\langle Y\rangle\) die Koordinate
\(x_1 + i x_2\) des 2D-Modells. Für jeden Start gilt \(\operatorname{Tr}\rho_t = \operatorname{Tr}\rho_0\);
benutzt werden nur Zustände mit Spur 1.

**Lösung.** Mit \(E_t = e^{L_D t}\) (nur Dämpfung und Drehung) ist
\(\rho_\infty = \int_0^\infty\lambda e^{-\lambda u}E_u(\lvert\varphi_0\rangle\langle\varphi_0\rvert)\,du\) und
\(\rho_t = \rho_\infty + e^{-\lambda t}E_t(\rho_0-\rho_\infty)\). `LindbladSolver` benutzt die geschlossene
Kraus-Form von \(E_t\), also kein Zeitschritt und keine Quadratur.

**Resetzustände.**

- Kohärent \(\lvert\alpha_0\rangle\): \(\rho_t = \int\lvert z\rangle\langle z\rvert\,d\mu_t(z)\) mit dem
  klassischen \(\mu_t\) des 2D-Modells. Neu ist nur das Vakuumrauschen \(1/4\) je Quadratur.
- Fock \(\lvert1\rangle\): \(\rho_\infty = (1-w)\lvert0\rangle\langle0\rvert + w\lvert1\rangle\langle1\rvert\),
  \(w = \lambda/(\lambda+2k)\). Die Wigner-Funktion ist im Ursprung genau für \(\lambda>2k\) negativ.
- Katze \(\propto\lvert\alpha_0\rangle\pm\lvert-\alpha_0\rangle\): Interferenz, Dekohärenzrate anfangs \(4k\lvert\alpha_0\rvert^2\).

| Größe | Formel | Code |
|---|---|---|
| Amplitude | \(\langle a\rangle_\infty = \langle a\rangle_0\,\lambda/(\lambda+k-i\omega)\) | `stationary_amplitude_q`, `amplitude_at_q` |
| Quantenzahl | \(\langle n\rangle_\infty = \langle n\rangle_0\,\lambda/(\lambda+2k)\) | `stationary_number_q`, `number_at_q` |
| Korrelation | \(\langle a^\dagger(0)a(\tau)\rangle - \lvert\langle a\rangle_\infty\rvert^2 = e^{(-\lambda-k+i\omega)\tau}(\langle n\rangle_\infty-\lvert\langle a\rangle_\infty\rvert^2)\) | `correlation_q` |
| Spektrum von \(L\) | \(0\) und \(-\lambda-k(m+n)+i\omega(m-n)\), \((m,n)\neq(0,0)\) | `liouville_spectrum_q` |
| Parität unter Dämpfung | \(\sum_n\lvert\psi_n\rvert^2(1-2\eta)^n\), \(\eta=e^{-2kt}\) | `damped_parity_q`, `stationary_parity_q` |
| Interferenzfaktor | \(e^{-2\lvert\alpha_0\rvert^2(1-\eta)}\) | `interference_factor_q` |
| Spurabstand, kohärente Starts | \(2e^{-\lambda t}\sqrt{1-\exp(-\lvert\Delta\rvert^2e^{-2kt})}\) | `coherent_trace_distance_q` |

**Abstände.** Der Spurabstand fällt erst mit Rate \(\lambda\) (wie die klassische Totalvariation), ab
\(t\approx\ln\lvert\Delta\rvert/k\) mit \(\lambda+k\) (wie das klassische \(W_1\)). Wegen
\(\lvert\langle z|w\rangle\rvert^2 = e^{-\lvert z-w\rvert^2}\) ist der Hilbert-Schmidt-Abstand von
P-Mischungen genau die MMD mit diesem Gauß-Kern auf \(\mathbb R^2\) (`coherent_mmd`).
\(W_1\) wird nur zwischen den Randverteilungen der Husimi-Funktion
\(Q(z)=\langle z\rvert\rho\lvert z\rangle/\pi\) gemessen (`husimi_w1`).

**Birkhoff.** Eine Realisierung ist eine Quantentrajektorie (`QuantumJumpSimulator`): Reset mit Rate
\(\lambda\), Verlust eines Quants \(\psi\to a\psi/\lVert a\psi\rVert\) mit Rate \(2k\langle n\rangle\).
Bei kohärentem Reset ist sie exakt die klassische PDMP-Bahn. Die Streuung des Zeitmittels hängt von
dieser Zerlegung in Sprünge ab, \(\rho_t\) nicht.

## Proton im Doppelminimum

Ein Proton im Potential \(V(x)=V_b\bigl((x/a)^2-1\bigr)^2+\varepsilon x/(2a)\) tunnelt zwischen den
Mulden \(\lvert L\rangle,\lvert R\rangle\) (Code: `dcflow.model.proton`):

\[
\dot\rho = -\tfrac{i}{\hbar}[H,\rho]
+ \gamma\Bigl(\tfrac12\sum_\pm K_\pm\rho K_\pm^\dagger-\rho\Bigr)
+ \lambda\bigl(\lvert\varphi_0\rangle\langle\varphi_0\rvert\operatorname{Tr}\rho-\rho\bigr),
\qquad K_\pm=e^{\mp i\theta x/x_R}.
\]

Die Impulsstöße (Rate \(\gamma\)) stehen für die Umgebung und zerstören die Phase zwischen den Mulden,
der Reset (Rate \(\lambda\)) präpariert das Proton neu. Zwischen den Ereignissen ist die Bewegung
unitär, eine Realisierung ist also ein PDMP im Hilbertraum (`ProtonSimulator`).

**Überlagerung.** Resetzustand \((\lvert L\rangle+e^{i\varphi}\lvert R\rangle)/\sqrt2\). Die Besetzung ist
½/½ wie bei der klassischen Mischung, die Phase ist trotzdem messbar.

**Zwei-Niveau-Grenzfall** (\(\varepsilon=0\)): mit \(x=2\operatorname{Re}\rho_{LR}\), \(z=P_R-P_L\),
\(\hbar\Delta=E_1-E_0\) und \(\Gamma=\gamma(1-\cos2\theta)\) gilt
\(x'=-\Gamma x\), \(z'=\Delta y\), \(y'=-\Delta z-\Gamma y\).

| Größe | Formel | Code |
|---|---|---|
| Stationär | \(z_\infty=\lambda\dfrac{(\lambda+\Gamma)z_0+\Delta y_0}{\lambda(\lambda+\Gamma)+\Delta^2}\), \(x_\infty=\dfrac{\lambda x_0}{\lambda+\Gamma}\) | `stationary_bloch_tls` |
| Reset in Überlagerung | \(z_\infty=\dfrac{\lambda\Delta\sin\varphi}{\lambda(\lambda+\Gamma)+\Delta^2}\), Mischung: 0 | `superposition_bloch` |
| Spektrum von \(L\) | \(0,\ -\lambda-\Gamma,\ -\lambda-\tfrac\Gamma2\pm\sqrt{\Gamma^2/4-\Delta^2}\) | `liouville_spectrum_tls` |

Tunneln ist nur für \(\Gamma<2\Delta\) eine Schwingung, darüber ein überdämpfter Übergang.

!!! warning "Annahmen"
    \(V_b=250\) meV und \(a=0.35\) Å sind Beispielwerte, keine Daten eines bestimmten Moleküls. Die Stöße
    heizen das Proton auf (kein Wärmebad mit endlicher Temperatur, keine detaillierte Bilanz);
    begrenzt wird das nur durch den Reset.

## Zuordnung Symbol ↔ Code

| Symbol | Bedeutung | Konstruktor-Parameter | Attribut |
|---|---|---|---|
| \(k\) | Driftrate | `k` | `g.k` |
| \(\lambda\) | Resetrate | `lam` | `g.reset_rate` |
| \(\alpha_0\), \(x_0\) | Resetpunkt | `alpha0` / `x0` | `g.reset_point` |
| \(s\) | Driftvorzeichen | `sign` | `g.sign` |
| \(\omega\) | Winkelgeschwindigkeit (2D) | `omega` | `g.omega` |
| \(A\) | Driftmatrix (2D) | `A` | `g.A` |
| \(D\) | Diffusionskonstante in \(\ln\alpha\) bzw. in \(x\) (2D) | `D` | `g.D` |
| \(v_0\) | Varianz beim Reset (2D mit Diffusion) | `reset_var` | `g.reset_var` |
| \(\mu=sk\) | Drift in \(\ln\alpha\) (Diffusionsmodell) | – | `g.mu` |
| \(R,\ r_\pm\) | Exponenten von \(p_\infty\) (Diffusionsmodell) | – | `g.R`, `g.r_plus`, `g.r_minus` |
| \(\varphi_t\) | Fluss | – | `g.flow(x, t)` |
| \(\mu\) | Maß \(\sum_i w_i\delta_{x_i}\) | `DiracMeasure(x, w)` | `mu.x`, `mu.w`, `mu.mass` |
| \(\langle\mu,f\rangle\) | Paarung | – | `mu.integrate(f)` |
| \(\sigma\) | Kernbandbreite | `sigma` | – |
