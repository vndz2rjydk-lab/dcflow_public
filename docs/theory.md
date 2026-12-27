# Model and mathematics

[**Open the interactive 3D view: Yosida approximation of the 2D spiral on the Riemann sphere**](interactive/yosida_planar_sphere_3d.html){ target=_blank rel=noopener }

## The 1D model

\[
\partial_t \rho = k\,\partial_\alpha(\alpha\rho) - \lambda\rho + \lambda\,\delta(\alpha-\alpha_0)
\qquad\text{on } (0,\alpha_0].
\]

**Particle picture (PDMP).** A particle follows the deterministic flow
\(\varphi_t(\alpha) = \alpha\, e^{s k t}\) (drift \(v = s k\alpha\), default \(s=-1\)) and jumps
back to \(\alpha_0\) at Poisson times with rate \(\lambda\).

**Generator** (code: `DriftResetGenerator.apply`):

\[
(Af)(\alpha) = s k \alpha f'(\alpha) + \lambda\bigl(f(\alpha_0) - f(\alpha)\bigr).
\]

**Conservation form without the delta.** Flux \(F = -k\alpha\rho\), equation
\(\partial_t\rho + \partial_\alpha F = -\lambda\rho\) on \((0,\alpha_0)\),
inflow at \(\alpha_0\): \(\rho(\alpha_0,t) = \lambda/(k\alpha_0)\), at \(\alpha = 0\): \(F=0\).

**Sign.** `sign = −1` is the model above (support \([0,\alpha_0]\)).
`sign = +1` is the Pareto variant on \([\alpha_0,\infty]\); there mass can move to \(\infty\),
so the code works on the compactification \(\hat{\mathbb R} = \mathbb R\cup\{\infty\}\)
(the point \(\infty\) as `np.inf`).

## Solution as a Dirac comb (Duhamel)

\[
\mu_t = e^{-\lambda t}\,\varphi_t{}_\#\mu_0 + \int_0^t \lambda e^{-\lambda u}\,\delta_{\varphi_u(\alpha_0)}\,du .
\]

- First term: the atoms of \(\mu_0\) are transported, their mass decays like \(e^{-\lambda t}\).
- Second term: independent of \(\mu_0\); `SemiGroupEvolution` discretizes it with
  Gauss–Legendre on \([0,t]\) and normalizes the weights to the exact source mass \(1-e^{-\lambda t}\).
- Mass: \(M(t) = 1 + (M_0-1)e^{-\lambda t}\), i.e. \(\dot M = \lambda(1-M)\).
  The reset rate is \(\lambda\) (constant), not \(\lambda M(t)\).

Stationary measure (\(t\to\infty\)), code: `stationary_measure` via Gauss–Laguerre:

\[
\mu_\infty = \int_0^\infty \lambda e^{-\lambda u}\,\delta_{\varphi_u(\alpha_0)}\,du
= \text{law of } \varphi_U(\alpha_0),\ U\sim\mathrm{Exp}(\lambda).
\]

## Exact references (1D, `sign = −1`)

| Quantity | Formula | Code (`dcflow.model.generators`) |
|---|---|---|
| Density | \(\rho_\infty(\alpha) = \tfrac{\lambda}{k}\alpha_0^{-\lambda/k}\alpha^{\lambda/k-1}\) | `stationary_density` |
| Distribution function | \(F_\infty(a) = (a/\alpha_0)^{\lambda/k}\) | `stationary_cdf` |
| Moments | \(E_\infty[\alpha^p] = \alpha_0^p\,\lambda/(\lambda+pk)\) | `stationary_moment` |
| Mean | \(E_\infty[\alpha] = \alpha_0\lambda/(\lambda+k)\) | `stationary_mean` |
| Variance | \(E_\infty[\alpha^2]-E_\infty[\alpha]^2\) | `stationary_variance` |
| Autocorrelation | \(\mathrm{Corr}(\alpha_0,\alpha_\tau) = e^{-(\lambda+k)\lvert\tau\rvert}\) | `stationary_autocorrelation` |
| Integrated autocorrelation time | \(\tau_\mathrm{int} = 1/(\lambda+k)\) | `integrated_autocorrelation_time` |
| Spread of the time average | \(\mathrm{Var}\bigl[\tfrac1T\int_0^T\alpha\,ds\bigr]\approx 2\tau_\mathrm{int}\mathrm{Var}_\infty[\alpha]/T\) | in `experiments/ergodicity.py` |
| Coupling | \(P(\text{not merged}) = e^{-\lambda t}\), \(E\lvert\alpha_t-\alpha'_t\rvert = \lvert\alpha_0-\alpha_0'\rvert e^{-(\lambda+k)t}\) | in `experiments/ergodicity.py` |

The coupling implies \(W_1(\mu_t,\mu'_t)\le W_1(\mu_0,\mu'_0)\,e^{-(\lambda+k)t}\) for Dirac starts.

!!! note "Mean at time t"
    \(E[\alpha_t] = e^{-(\lambda+k)t}\alpha_{\text{init}} + E_\infty[\alpha]\bigl(1-e^{-(\lambda+k)t}\bigr)\);
    used as the exact curve in criterion 1.

## The 2D model on \(\hat{\mathbb R}^2 \cong S^2\)

\[
\partial_t\rho + \nabla\cdot(Ax\,\rho) = -\lambda\rho + \lambda\,\delta(x-x_0),\qquad x\in\mathbb R^2,
\]

Flow \(\varphi_t(x) = e^{At}x\). Default case: spiral \(A = s k I + \omega J\),
\(J = \begin{pmatrix}0&-1\\1&0\end{pmatrix}\) (`LinearDriftResetGenerator2D.spiral`).
\(\mu_\infty\) is singular (supported on the spiral orbit of \(x_0\)); there is no 2D density.
Measures are therefore embedded in \(S^2\) by the inverse stereographic projection
(\(\infty\mapsto\) north pole) and compared with a Gaussian kernel on \(S^2\) (`SphereRFF`).

Exact references for Hurwitz \(A\) (\(\operatorname{Re}\sigma(A)<0\)), \(B := A-\lambda I\)
(code: `dcflow.model.planar`):

| Quantity | Formula | Code |
|---|---|---|
| Mean | \(m_\infty = \lambda(\lambda I - A)^{-1}x_0\) | `stationary_mean_2d` |
| Mean at time t | \(E[x_t] = m_\infty + e^{Bt}(x_\text{init}-m_\infty)\) | `mean_at` |
| Covariance | \((A-\tfrac\lambda2)S + S(A-\tfrac\lambda2)^T = -\lambda x_0x_0^T,\ \Sigma = S - m_\infty m_\infty^T\) | `stationary_covariance_2d` |
| Autocovariance | \(\mathrm{Cov}(x_\tau,x_0) = e^{B\tau}\Sigma\) | `stationary_autocovariance_2d` |
| \(\tau_{\mathrm{int},i}\) | \([(\lambda I-A)^{-1}\Sigma]_{ii}/\Sigma_{ii}\) | `integrated_autocorrelation_times_2d` |
| Spectrum | \(S_{ii}(f) = 2[(i\Omega-B)^{-1}\Sigma + \Sigma(-i\Omega-B^T)^{-1}]_{ii},\ \Omega=2\pi f\) | `stationary_spectrum_2d` |
| Coupling | \(E\lvert x_t-x'_t\rvert = e^{-\lambda t}\lvert e^{At}\Delta x_0\rvert\) | `coupling_distance_2d` |

## The 2D model with diffusion { #planar-diffusion }

The spiral with constant noise in \(x\in\mathbb R^2\), i.e. Fokker–Planck with reset
(code: `dcflow.model.planar_diffusion`, `dcflow.solvers.planar_diffusion`, `PlanarDiffusionSimulator`):

\[
\partial_t\rho=-\nabla\cdot(Ax\,\rho)+D\,\Delta\rho-\lambda\rho+\lambda\,\mathcal N(x_0,v_0I),\qquad A=skI+\omega J .
\]

**Particle picture.** \(dx=Ax\,dt+\sqrt{2D}\,dW\), with rate \(\lambda\) a jump to \(x_0\), with Gaussian spread for \(v_0>0\).
Unlike the [model in \(\ln\alpha\)](#schroedinger), the noise is additive. For \(s=-1\) all moments are therefore finite.

**Solution as a Gaussian comb.** \(A\) rotates and stretches isotropically, so a round packet stays round:

\[
\mathcal N(m,vI)\;\mapsto\;\mathcal N\bigl(e^{At}m,\,v(t)I\bigr),\qquad
v(t)=v\,e^{2skt}+D\,\frac{e^{2skt}-1}{sk}.
\]

The Duhamel formula gives a mixture of such packets (`GaussianComb`), the counterpart of the Dirac comb.

| Quantity (\(s=-1\)) | Formula | Code |
|---|---|---|
| Mean | \(m_\infty=\lambda(\lambda I-A)^{-1}x_0\), independent of \(D\) | `stationary_mean_pd` |
| Covariance | \(\Sigma_D=\Sigma_0+\dfrac{2D+\lambda v_0}{\lambda+2k}\,I\) | `stationary_covariance_pd` |
| Autocovariance | \(e^{(A-\lambda I)\tau}\,\Sigma_D\), rate \(\lambda+k\) and frequency \(\omega\) as without diffusion | `stationary_autocovariance_pd` |
| \(\tau_{\mathrm{int},i}\) | \([(\lambda I-A)^{-1}\Sigma_D]_{ii}/\Sigma_{D,ii}\) | `integrated_autocorrelation_times_pd` |
| Coupling | as without diffusion, with the same resets and the same noise | `coupling_distance_2d(g.drift, …)` |

**What changes.** \(\mu_\infty\) is no longer singular on the spiral orbit but has a density. For \(v_0=0\) it is
logarithmically unbounded at \(x_0\) (point source in 2D), for \(v_0>0\) it is smooth. Ergodicity does not change: the
total variation still decays at least like \(2e^{-\lambda t}\).

**Link to the quantum model.** For \(D=k/4\), \(v_0=\tfrac14\), \(s=-1\) this is exactly the equation of the Wigner function
of the [damped oscillator](#quantum-model) with coherent reset \(\lvert\alpha_0\rangle\), \(x_0=(\operatorname{Re}\alpha_0,\operatorname{Im}\alpha_0)\)
(`PlanarDiffusionResetGenerator.wigner`). The vacuum noise is the balance \(D/k=\tfrac14\) between diffusion and damping.

## Distances between measures

**MMD (RKHS).** For a bounded, characteristic kernel \(\kappa\):
\(\mathrm{MMD}(\mu,\nu) = \lVert m_\mu - m_\nu\rVert_{\mathcal H}\),
\(\mathrm{MMD}^2 = \iint\kappa\,d\mu\,d\mu - 2\iint\kappa\,d\mu\,d\nu + \iint\kappa\,d\nu\,d\nu\).
In 1D a Gaussian kernel in \(z = \arctan\alpha\) (`Observables.mmd`), in 2D a Gaussian kernel on \(S^2\),
approximated by random Fourier features (`SphereRFF`).

**Wasserstein-1.** In 1D \(W_1(\mu,\nu) = \int\lvert F_\mu - F_\nu\rvert\).
`Observables.wasserstein1` measures in \(z=\arctan\alpha\) (finite even when mass moves to \(\infty\));
`ergodicity.w1_to_cdf` measures in the \(\alpha\) coordinate against the exact distribution function.

## Ergodicity and coherence

- **Birkhoff:** time average \(A_T = \frac1T\int_0^T f(\alpha_s)\,ds\) of one trajectory against the
  ensemble mean \(\int f\,d\mu_\infty\). In measure space: occupation measure \(\frac1T\int_0^T\delta_{\alpha_s}ds\to\mu_\infty\),
  expected rate \(T^{-1/2}\).
- **Temporal coherence:** autocorrelation, \(\tau_\mathrm{int}\), spectrum (Lorentzian in 1D).
- **Coupling:** two starting points with the same reset times merge at the first reset.

## Diffusion and Schrödinger form { #schroedinger }

**Motivation.** In \(x=\ln\alpha\) the 1D model is a leaky-box equation with constant drift, loss
and source, but without diffusion. With a diffusion \(D>0\) in \(x\) it maps onto a
Schrödinger operator in imaginary time. This makes the convergence to \(\mu_\infty\) accessible
spectrally. Four questions are behind it:

- **F1** Which convergence rate holds in which norm?
- **F2** How does the model turn into the 1D model as \(D\to0\)?
- **F3** Do Birkhoff averages and the CLT still hold with diffusion, and where do they fail?
- **F4** What does a position-dependent potential change?

Code: `dcflow.model.log_diffusion`, `dcflow.solvers.schroedinger`, `LogDiffusionSimulator`. A more detailed
plan with derivations: `schroedinger.txt`. In this section \(x=\ln\alpha\), not the point of the 2D model.

### Model

With \(x=\ln\alpha\), \(x_0=\ln\alpha_0\), \(p(x)=\alpha\rho(\alpha)\) and \(\mu=sk\):

\[
\partial_t p = -\mu\,\partial_x p + D\,\partial_x^2 p - \lambda p + \lambda\,\delta(x-x_0).
\]

**Particle picture.** \(dX=\mu\,dt+\sqrt{2D}\,dW\), plus a jump to \(x_0\) at rate \(\lambda\). In \(\alpha\) this is
multiplicative noise, in Itô form \(d\alpha=(\mu+D)\,\alpha\,dt+\sqrt{2D}\,\alpha\,dW\).
The support is \((0,\infty)\) instead of \((0,\alpha_0]\). The mass follows \(\dot M=\lambda(1-M)\) as before.
There is no deterministic flow anymore, so `LogDiffusionResetGenerator` is not a
subclass of `Generator`.

### Mapping to a Schrödinger operator

The substitution \(p=e^{\mu(x-x_0)/2D}\,\psi\) removes the drift term:

\[
\partial_t\psi=-H\psi+\lambda\,\delta(x-x_0),\qquad H=-D\,\partial_x^2+V,\qquad V=\frac{\mu^2}{4D}+\lambda .
\]

This is the Schrödinger equation with \(t_S=-it\) and the correspondence \(\hbar/2m\leftrightarrow D\),
\(V/\hbar\leftrightarrow\mu^2/4D+\lambda\). The loss shifts the potential, the reset is a source term. In the
difference of two solutions with equal mass the source drops out, and there \(H\) alone governs the relaxation.

For a position-dependent drift \(\mu(x)\) and loss rate \(\gamma(x)\) we have \(p=e^\Phi\psi\) with \(\Phi'=\mu/2D\) and
(code: `schroedinger_potential`)

\[
V(x)=\frac{\mu(x)^2}{4D}+\frac{\mu'(x)}2+\gamma(x).
\]

**Spectrum of \(H\).**

| Case | Spectrum |
|---|---|
| All of \(\mathbb R\), constant coefficients | purely continuous, \([\lambda+\mu^2/4D,\infty)\) |
| Box of length \(L\), Dirichlet boundary | \(E_n=\lambda+\mu^2/4D+D(n\pi/L)^2,\ n=1,2,\dots\) |
| \(\mu(x)=-\kappa x\) (Ornstein–Uhlenbeck, harmonic oscillator) | \(E_n=\lambda+n\kappa,\ n=0,1,\dots\) |

!!! warning "Limits of the analogy"
    - Imaginary time: \(e^{-Ht}\) is a contraction; there is no interference and no unitarity.
    - \(p\) itself is the density, not \(\lvert\psi\rvert^2\). The [quantum model](#quantum-model) is something different.
    - \(D=0\) is singular, since \(e^{\mu x/2D}\) does not exist there. \(D\to0\) corresponds to the
      semiclassical limit; the paths become those of the PDMP.

### Stationary measure

With \(R=\sqrt{\mu^2+4D\lambda}\) and \(r_\pm=(\mu\pm R)/2D\),

\[
p_\infty(x)=\frac{\lambda}{R}\,
\begin{cases}e^{r_+(x-x_0)} & x<x_0\\ e^{r_-(x-x_0)} & x>x_0,\end{cases}
\]

which in \(\alpha\) is a double Pareto distribution. For \(D\to0\) and \(s=-1\), \(r_+\to\lambda/k\) and
\(r_-\to-\infty\): what remains is \(\rho_\infty\propto\alpha^{\lambda/k-1}\) on \((0,\alpha_0]\). The jump of the density at
\(\alpha_0\) becomes a boundary layer of width \(\sim D/k\) for \(D>0\). What is evanescent and symmetric about \(x_0\) is
\(\psi_\infty\propto e^{-R\lvert x-x_0\rvert/2D}\), the Green's function of \(H\), not \(p_\infty\).

### Exact references

For both signs; the conditions in the third column hold for \(\mu=-k\).

| Quantity | Formula | Finite for | Code |
|---|---|---|---|
| Density, distribution function | see above | always | `stationary_log_density_ld`, `stationary_density_ld`, `stationary_log_cdf_ld`, `stationary_cdf_ld` |
| Moments | \(E_\infty[\alpha^q]=\alpha_0^q\,\lambda/(\lambda-q\mu-Dq^2)\) | \(-r_+<q<-r_-\) | `stationary_moment_ld` |
| Mean | \(\alpha_0\,\lambda/(\lambda-\mu-D)\) | \(D<\lambda+k\) | `stationary_mean_ld`, `mean_at_ld` |
| Variance | \(E_\infty[\alpha^2]-E_\infty[\alpha]^2\) | \(4D<\lambda+2k\) | `stationary_variance_ld` |
| Log moments | \(E_\infty[x]=x_0+\mu/\lambda,\ \mathrm{Var}_\infty[x]=\mu^2/\lambda^2+2D/\lambda\) | always | `stationary_log_mean_ld`, `stationary_log_variance_ld` |
| Autocorrelation of \(\alpha\) | \(e^{-(\lambda-\mu-D)\tau},\ \tau_\mathrm{int}=1/(\lambda-\mu-D)\) | \(4D<\lambda+2k\) | `stationary_autocorrelation_ld`, `integrated_autocorrelation_time_ld` |
| Autocorrelation of \(x\) | \(e^{-\lambda\tau},\ \tau_\mathrm{int}=1/\lambda\) | always | the same with `log=True` |
| Coupling | \(E\lvert\alpha_t-\alpha'_t\rvert=\lvert\alpha_0-\alpha'_0\rvert e^{-(\lambda-\mu-D)t}\), \(E\lvert x_t-x'_t\rvert=\lvert x_0-x'_0\rvert e^{-\lambda t}\) | always | `coupling_distance_ld` |
| Limit \(D\to0\) | \(W_1(\mu_D,\mu_0)\approx 2D/(e\,k)\) in \(x\), leading order | always | `w1_to_zero_diffusion` (closed form) |

Moments that do not exist raise a `ValueError`. Synchronous coupling here means: the same reset times
**and** the same Brownian path; \(P(\text{not merged})=e^{-\lambda t}\) still holds.

### One process, several rates (F1)

| Distance | Rate | Statement | Code |
|---|---|---|---|
| Total variation | \(\lambda\) | bound \(2e^{-\lambda t}\); two Dirac starts: additionally \(t^{-1/2}\) | `total_variation_ld` |
| \(W_1\) in \(\alpha\) | \(\lambda-\mu-D\), i.e. \(\lambda+k-D\) for \(\mu=-k\) | exact for two Dirac starts | `coupling_distance_ld` |
| \(W_1\) in \(x\) | \(\lambda\) | exact for two Dirac starts | `coupling_distance_ld` (`log=True`) |
| \(\lVert\psi\rVert\), \(L^2\) with weight \(e^{-\mu(x-x_0)/D}\) | \(\lambda+\mu^2/4D=\inf\operatorname{spec}H\) | upper bound; two Dirac starts: times \(t^{-1/4}\) | `psi_distance_ld` |
| Pointwise, fixed \(x\) | \(\lambda+\mu^2/4D\) | asymptotic, times \(t^{-1/2}\) | `log_density_difference_ld` |

`relaxation_rates_ld` returns all rates together. The \(\psi\) rate does not contradict the smaller TV rate:
the difference moves away from the fixed point \(x\) with the drift. For \(D\to0\) the \(\psi\) rate diverges and the
weight degenerates, so it does not carry over to the 1D model without diffusion.

### Ergodicity with diffusion (F3)

For \(\mu=-k\):

| Range | Consequence for \(\alpha\) |
|---|---|
| \(4D<\lambda+2k\) | finite variance, CLT and z-scores valid |
| \((\lambda+2k)/4\le D<\lambda+k\) | finite mean, infinite variance: Birkhoff holds, z-scores are worthless |
| \(D\ge\lambda+k\) | no finite mean, the time average of \(\alpha\) diverges |

\(\ln\alpha\) always has all moments and therefore serves as a robust observable.

### Relation to Fermi acceleration

With \(x=\ln E\), \(\mu=1/\tau_\mathrm{acc}>0\) and \(\lambda=1/\tau_\mathrm{esc}\), \(p_\infty\) to the right of the injection is the
power law \(N(E)\propto E^{-(1+s_+)}\), \(s_+=-r_-\). For weak diffusion (\(4D\lambda\ll\mu^2\)),
\(s_+\approx\tau_\mathrm{acc}/\tau_\mathrm{esc}\); for \(4D\lambda\gg\mu^2\), \(s_+\approx\sqrt{\lambda/D}\). Purely stochastic
acceleration (Fermi II, \(\mu=3D\)) gives the exponent \(-\tfrac12+\sqrt{9/4+\lambda/D}\). Fermi acceleration serves only as
motivation here; the comparison with measured spectra uses LHC proton data (see [Validation](validation.md) and
[Tsallis from the Pareto model](tsallis.md)).

!!! note "Open: position-dependent potential (F4)"
    Only the spectrum of the oscillator is implemented and tested. For a position-dependent loss rate \(\gamma(x)\) the
    mass-conserving source would have to be \(\delta(x-x_0)\int\gamma p\,dx\), so it would depend on \(p\). This is not
    implemented; `SchroedingerSolver.stationary` then stops with a `ValueError`.

## The quantum model { #quantum-model }

Damped harmonic oscillator (one mode, \(n = a^\dagger a\)) with a random reset into a
pure state \(\varphi_0\), as a Lindblad equation (code: `dcflow.model.quantum`):

\[
\dot\rho = i\omega[n,\rho] + 2k\bigl(a\rho a^\dagger - \tfrac12\{n,\rho\}\bigr)
+ \lambda\bigl(\lvert\varphi_0\rangle\langle\varphi_0\rvert\operatorname{Tr}\rho - \rho\bigr).
\]

The damping describes losses to a bath at temperature 0. With \(X = (a+a^\dagger)/2\),
\(Y = (a-a^\dagger)/(2i)\), \(\langle a\rangle = \langle X\rangle + i\langle Y\rangle\) is the coordinate
\(x_1 + i x_2\) of the 2D model. For every start \(\operatorname{Tr}\rho_t = \operatorname{Tr}\rho_0\);
only states with trace 1 are used.

**Solution.** With \(E_t = e^{L_D t}\) (damping and rotation only),
\(\rho_\infty = \int_0^\infty\lambda e^{-\lambda u}E_u(\lvert\varphi_0\rangle\langle\varphi_0\rvert)\,du\) and
\(\rho_t = \rho_\infty + e^{-\lambda t}E_t(\rho_0-\rho_\infty)\). `LindbladSolver` uses the closed
Kraus form of \(E_t\), so there is no time step and no quadrature.

**Reset states.**

- Coherent \(\lvert\alpha_0\rangle\): \(\rho_t = \int\lvert z\rangle\langle z\rvert\,d\mu_t(z)\) with the
  classical \(\mu_t\) of the 2D model. The only new element is the vacuum noise \(1/4\) per quadrature.
- Fock \(\lvert1\rangle\): \(\rho_\infty = (1-w)\lvert0\rangle\langle0\rvert + w\lvert1\rangle\langle1\rvert\),
  \(w = \lambda/(\lambda+2k)\). The Wigner function is negative at the origin exactly for \(\lambda>2k\).
- Cat \(\propto\lvert\alpha_0\rangle\pm\lvert-\alpha_0\rangle\): interference, initial decoherence rate \(4k\lvert\alpha_0\rvert^2\).

| Quantity | Formula | Code |
|---|---|---|
| Amplitude | \(\langle a\rangle_\infty = \langle a\rangle_0\,\lambda/(\lambda+k-i\omega)\) | `stationary_amplitude_q`, `amplitude_at_q` |
| Quantum number | \(\langle n\rangle_\infty = \langle n\rangle_0\,\lambda/(\lambda+2k)\) | `stationary_number_q`, `number_at_q` |
| Correlation | \(\langle a^\dagger(0)a(\tau)\rangle - \lvert\langle a\rangle_\infty\rvert^2 = e^{(-\lambda-k+i\omega)\tau}(\langle n\rangle_\infty-\lvert\langle a\rangle_\infty\rvert^2)\) | `correlation_q` |
| Spectrum of \(L\) | \(0\) and \(-\lambda-k(m+n)+i\omega(m-n)\), \((m,n)\neq(0,0)\) | `liouville_spectrum_q` |
| Parity under damping | \(\sum_n\lvert\psi_n\rvert^2(1-2\eta)^n\), \(\eta=e^{-2kt}\) | `damped_parity_q`, `stationary_parity_q` |
| Interference factor | \(e^{-2\lvert\alpha_0\rvert^2(1-\eta)}\) | `interference_factor_q` |
| Trace distance, coherent starts | \(2e^{-\lambda t}\sqrt{1-\exp(-\lvert\Delta\rvert^2e^{-2kt})}\) | `coherent_trace_distance_q` |

**Distances.** The trace distance first decays at rate \(\lambda\) (like the classical total variation), and from
\(t\approx\ln\lvert\Delta\rvert/k\) on at \(\lambda+k\) (like the classical \(W_1\)). Because
\(\lvert\langle z|w\rangle\rvert^2 = e^{-\lvert z-w\rvert^2}\), the Hilbert–Schmidt distance of
P-mixtures is exactly the MMD with this Gaussian kernel on \(\mathbb R^2\) (`coherent_mmd`).
\(W_1\) is measured only between the marginals of the Husimi function
\(Q(z)=\langle z\rvert\rho\lvert z\rangle/\pi\) (`husimi_w1`).

**Birkhoff.** A realization is a quantum trajectory (`QuantumJumpSimulator`): reset at rate
\(\lambda\), loss of a quantum \(\psi\to a\psi/\lVert a\psi\rVert\) at rate \(2k\langle n\rangle\).
With a coherent reset it is exactly the classical PDMP path. The spread of the time average depends on
this decomposition into jumps; \(\rho_t\) does not.

## Proton in a double well { #proton-double-well }

A proton in the potential \(V(x)=V_b\bigl((x/a)^2-1\bigr)^2+\varepsilon x/(2a)\) tunnels between the
wells \(\lvert L\rangle,\lvert R\rangle\) (code: `dcflow.model.proton`):

\[
\dot\rho = -\tfrac{i}{\hbar}[H,\rho]
+ \gamma\Bigl(\tfrac12\sum_\pm K_\pm\rho K_\pm^\dagger-\rho\Bigr)
+ \lambda\bigl(\lvert\varphi_0\rangle\langle\varphi_0\rvert\operatorname{Tr}\rho-\rho\bigr),
\qquad K_\pm=e^{\mp i\theta x/x_R}.
\]

The momentum kicks (rate \(\gamma\)) represent the environment and destroy the phase between the wells;
the reset (rate \(\lambda\)) prepares the proton anew. Between events the motion is
unitary, so a realization is a PDMP in Hilbert space (`ProtonSimulator`).

**Superposition.** Reset state \((\lvert L\rangle+e^{i\varphi}\lvert R\rangle)/\sqrt2\). The occupation is
½/½ as for the classical mixture, yet the phase is measurable.

**Two-level limit** (\(\varepsilon=0\)): with \(x=2\operatorname{Re}\rho_{LR}\), \(z=P_R-P_L\),
\(\hbar\Delta=E_1-E_0\) and \(\Gamma=\gamma(1-\cos2\theta)\),
\(x'=-\Gamma x\), \(z'=\Delta y\), \(y'=-\Delta z-\Gamma y\).

| Quantity | Formula | Code |
|---|---|---|
| Stationary | \(z_\infty=\lambda\dfrac{(\lambda+\Gamma)z_0+\Delta y_0}{\lambda(\lambda+\Gamma)+\Delta^2}\), \(x_\infty=\dfrac{\lambda x_0}{\lambda+\Gamma}\) | `stationary_bloch_tls` |
| Reset into a superposition | \(z_\infty=\dfrac{\lambda\Delta\sin\varphi}{\lambda(\lambda+\Gamma)+\Delta^2}\), mixture: 0 | `superposition_bloch` |
| Spectrum of \(L\) | \(0,\ -\lambda-\Gamma,\ -\lambda-\tfrac\Gamma2\pm\sqrt{\Gamma^2/4-\Delta^2}\) | `liouville_spectrum_tls` |

Tunneling is an oscillation only for \(\Gamma<2\Delta\); above that it is an overdamped transition.

!!! warning "Assumptions"
    \(V_b=250\) meV and \(a=0.35\) Å are example values, not data of a specific molecule. The kicks
    heat up the proton (no heat bath at finite temperature, no detailed balance);
    only the reset limits this.

## Symbol ↔ code mapping

| Symbol | Meaning | Constructor parameter | Attribute |
|---|---|---|---|
| \(k\) | drift rate | `k` | `g.k` |
| \(\lambda\) | reset rate | `lam` | `g.reset_rate` |
| \(\alpha_0\), \(x_0\) | reset point | `alpha0` / `x0` | `g.reset_point` |
| \(s\) | drift sign | `sign` | `g.sign` |
| \(\omega\) | angular velocity (2D) | `omega` | `g.omega` |
| \(A\) | drift matrix (2D) | `A` | `g.A` |
| \(D\) | diffusion constant in \(\ln\alpha\) or in \(x\) (2D) | `D` | `g.D` |
| \(v_0\) | variance at reset (2D with diffusion) | `reset_var` | `g.reset_var` |
| \(\mu=sk\) | drift in \(\ln\alpha\) (diffusion model) | – | `g.mu` |
| \(R,\ r_\pm\) | exponents of \(p_\infty\) (diffusion model) | – | `g.R`, `g.r_plus`, `g.r_minus` |
| \(\varphi_t\) | flow | – | `g.flow(x, t)` |
| \(\mu\) | measure \(\sum_i w_i\delta_{x_i}\) | `DiracMeasure(x, w)` | `mu.x`, `mu.w`, `mu.mass` |
| \(\langle\mu,f\rangle\) | pairing | – | `mu.integrate(f)` |
| \(\sigma\) | kernel bandwidth | `sigma` | – |
