"""From the ideal Pareto model to the Tsallis form: affine drift and time-varying rates.

The starting point is the generator of the Pareto model (DriftResetGenerator, sign = +1)

    A f(α) = k α f'(α) + λ (f(α0) − f(α)).

Step 1 (affine drift, knee): v(α) = k (α + c). The flow is
φ_t(α) = (α + c) e^{kt} − c, hence conjugate to the Pareto flow under the shift
h(α) = α + c: h ∘ φ_t = φ_t^{Pareto} ∘ h. So the whole process (and every Duhamel
solution, every Dirac comb) is the image of the Pareto model with reset point α0 + c under h⁻¹:

    μ_t^{affine} = (h⁻¹)# μ_t^{Pareto, α0 + c}.

Stationary: P(α − α0 > e) = (1 + e/(α0 + c))^{−r}, r = λ/k. The density of α − α0 is a
q-exponential (Tsallis) distribution with q = (r + 2)/(r + 1), T = (α0 + c)/(r + 1). For
e ≫ α0 + c the Pareto tail with the same r remains; c is the position of the knee.

Step 2 (rates change in time): (k, λ) depend on an environment state
J_t ∈ {0, …, J−1}, a Markov chain with generator Q. The process (α_t, J_t) is
again a time-homogeneous PDMP, so there still is a semigroup, μ∞ and the
ergodicity question. With a common c, u = ln((α + c)/(α0 + c)) lives on [0, ∞) with piecewise
constant drift k_J and reset to u = 0. The stationary densities p_j(u) satisfy

    p'(u) = p(u) B,   B = (Q − Λ) K⁻¹,   p(0) = π Λ K⁻¹,

(row vectors, K = diag k, Λ = diag λ, π Q = 0), hence p(u) = p(0) e^{uB} and
P(U > u) = π e^{uB} 1 (matrix exponential, "phase type" in u). Limiting cases:

- slow switching (Q → 0): Σ_j π_j (1 + e/(α0 + c))^{−λ_j/k_j}, a superstatistics
  (mixture of Tsallis forms with different indices);
- fast switching (Q → ∞): one Tsallis form with averaged rates r = Σπλ / Σπk;
- tail index in general: r_eff = −max Re spec(B).

All exact references are here; solvers and experiments use only this interface.
"""
import numpy as np
from scipy.linalg import expm

from dcflow.model.generators import DriftResetGenerator, Generator, _gauss_laguerre
from dcflow.model.measures import DiracMeasure


# ---------------------------------------------------------------------------
# Step 1: affine drift with constant rates
# ---------------------------------------------------------------------------

class AffineDriftResetGenerator(Generator):
    """A f(α) = k (α + c) f'(α) + λ (f(α0) − f(α)), support [α0, ∞].

    Drift = Fermi part k α (multiplicative) plus constant acceleration k c.
    c = 0 is the Pareto model (DriftResetGenerator with sign = +1).

    Parameters
    ----------
    k : float
        Drift rate k > 0.
    lam : float
        Reset rate λ > 0 (`reset_rate`).
    alpha0 : float
        Reset point α0 (`reset_point`), e.g. 0 for the transverse kinetic energy.
    c : float
        Shift (knee), α0 + c > 0.

    Raises
    ------
    ValueError
        If α0 + c ≤ 0 or k ≤ 0.
    """

    sign = +1

    def __init__(self, k: float, lam: float, alpha0: float, c: float):
        if k <= 0 or alpha0 + c <= 0:
            raise ValueError("k > 0 and α0 + c > 0 required")
        self.k = k
        self.reset_rate = lam
        self.reset_point = alpha0
        self.c = c

    def flow(self, x, t):
        """φ_t(x) = (x + c) e^{kt} − c; ∞ stays ∞."""
        return (x + self.c) * np.exp(self.k * t) - self.c

    def apply(self, f, df, x):
        """(A f)(x) = k (x + c) f'(x) + λ (f(α0) − f(x))."""
        lam, a0 = self.reset_rate, self.reset_point
        return self.k * (x + self.c) * df(x) + lam * (f(a0) - f(x))

    def conjugate(self) -> DriftResetGenerator:
        """Pareto model to which this generator is conjugate under h(α) = α + c."""
        return DriftResetGenerator(self.k, self.reset_rate, self.reset_point + self.c, sign=+1)

    @property
    def index(self) -> float:
        """Tail index r = λ/k."""
        return self.reset_rate / self.k

    @property
    def scale(self) -> float:
        """Scale s = α0 + c of the Tsallis form (1 + e/s)^{−r}."""
        return self.reset_point + self.c


def shift_measure(mu: DiracMeasure, c: float) -> DiracMeasure:
    """(h⁻¹)# μ with h(α) = α + c: all atoms shifted by −c, weights unchanged.

    This turns every Dirac comb of the Pareto model (`conjugate()`) into a comb of the affine model.
    """
    return DiracMeasure(mu.x - c, mu.w)


def stationary_survival_affine(g: AffineDriftResetGenerator, a):
    """P∞(α > a) = ((a + c)/(α0 + c))^{−r} for a ≥ α0, 1 otherwise."""
    a = np.asarray(a, dtype=float)
    z = np.maximum((a + g.c) / g.scale, 1.0)
    return z ** (-g.index)


def stationary_density_affine(g: AffineDriftResetGenerator, a):
    """ρ∞(a) = (r/s) ((a + c)/s)^{−r−1} for a ≥ α0 (s = α0 + c), 0 otherwise."""
    a = np.asarray(a, dtype=float)
    r, s = g.index, g.scale
    z = (a + g.c) / s
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = r / s * z ** (-r - 1.0)
    return np.where(a >= g.reset_point, rho, 0.0)


def stationary_shifted_moment_affine(g: AffineDriftResetGenerator, p: float) -> float:
    """E∞[(α + c)^p] = s^p r/(r − p) for p < r (∞ otherwise)."""
    r = g.index
    return np.inf if p >= r else g.scale ** p * r / (r - p)


def stationary_mean_affine(g: AffineDriftResetGenerator) -> float:
    """E∞[α] = s r/(r − 1) − c (finite for r > 1)."""
    return stationary_shifted_moment_affine(g, 1.0) - g.c


def stationary_autocorrelation_affine(g: AffineDriftResetGenerator, tau):
    """Corr∞(α_0, α_τ) = e^{−(λ − k)|τ|}, only for λ > 2k (finite variance).

    Derivation: E[α_τ + c | α_0 = a] = e^{−λτ} e^{kτ} (a + c) + const.
    """
    if g.reset_rate <= 2 * g.k:
        raise ValueError("variance infinite (λ ≤ 2k)")
    return np.exp(-(g.reset_rate - g.k) * np.abs(np.asarray(tau, dtype=float)))


def tsallis_parameters(g: AffineDriftResetGenerator) -> dict:
    """Parameters of the Tsallis form of the density of e = α − α0 belonging to μ∞.

    ρ(e) ∝ [1 + e/(nC)]^{−n} = e_q(−e/T) with

    - n = r + 1, C = T = s/(r + 1), nC = s = α0 + c,
    - q = (r + 2)/(r + 1).

    Caution when comparing with spectra: the usual Lévy-Tsallis form
    dN/dp_T ∝ p_T [1 + (m_T − m)/(nC)]^{−n} corresponds to a density in e = m_T − m with
    an additional factor m_T (because p_T dp_T = m_T dm_T). For the same tail,
    n_Lévy = r + 2.
    """
    r, s = g.index, g.scale
    return dict(n=r + 1.0, C=s / (r + 1.0), T=s / (r + 1.0), q=(r + 2.0) / (r + 1.0),
                n_levy_tail=r + 2.0)


# ---------------------------------------------------------------------------
# Step 2: time-varying rates (Markov-modulated environment)
# ---------------------------------------------------------------------------

class ModulatedAffineGenerator:
    """Affine drift-reset process whose rates (k_j, λ_j) depend on a Markov environment.

    State (α, j). Generator

        A f(α, j) = k_j (α + c) ∂_α f(α, j) + λ_j (f(α0, j) − f(α, j))
                    + Σ_i Q_{ji} (f(α, i) − f(α, j)).

    The reset does not change the environment. With one state (J = 1) this is
    AffineDriftResetGenerator. The environment is an autonomous Markov chain; its
    stationary distribution π is also the j-marginal of μ∞.

    Not a generator in the sense of `Generator` (the flow depends on j). Individual regimes
    are returned by `regime(j)` as AffineDriftResetGenerator.

    Parameters
    ----------
    k, lam : array_like, shape (J,)
        Drift rates k_j > 0 and reset rates λ_j ≥ 0 (at least one λ_j > 0 with π_j > 0).
    Q : array_like, shape (J, J)
        Generator of the environment (off-diagonal ≥ 0, row sums 0), irreducible.
    alpha0 : float
        Reset point.
    c : float
        Common shift (knee), α0 + c > 0.
    """

    def __init__(self, k, lam, Q, alpha0: float, c: float):
        self.k = np.atleast_1d(np.asarray(k, dtype=float))
        self.lam = np.atleast_1d(np.asarray(lam, dtype=float))
        self.Q = np.atleast_2d(np.asarray(Q, dtype=float))
        J = self.k.size
        if self.lam.shape != (J,) or self.Q.shape != (J, J):
            raise ValueError("k, lam: (J,), Q: (J, J)")
        if np.any(self.k <= 0) or np.any(self.lam < 0) or alpha0 + c <= 0:
            raise ValueError("k_j > 0, λ_j ≥ 0, α0 + c > 0 required")
        off = self.Q - np.diag(np.diag(self.Q))
        if np.any(off < 0) or not np.allclose(self.Q.sum(axis=1), 0.0, atol=1e-12):
            raise ValueError("Q must be a generator (off-diagonal ≥ 0, row sums 0)")
        self.reset_point = alpha0
        self.c = c
        self.pi = _stationary_distribution(self.Q)
        if self.pi @ self.lam <= 0:
            raise ValueError("mean reset rate Σ π_j λ_j must be positive")

    @classmethod
    def two_state(cls, k, lam, pi0: float, switch_rate: float, alpha0: float, c: float):
        """Two regimes with stationary fractions (π0, 1 − π0) and total switching rate s.

        Q = [[−s(1−π0), s(1−π0)], [s π0, −s π0]]; the correlation time of the environment is 1/s.
        """
        q01, q10 = switch_rate * (1 - pi0), switch_rate * pi0
        return cls(k, lam, [[-q01, q01], [q10, -q10]], alpha0, c)

    @property
    def n_states(self) -> int:
        """Number J of environment states."""
        return self.k.size

    @property
    def scale(self) -> float:
        """s = α0 + c."""
        return self.reset_point + self.c

    @property
    def B(self) -> np.ndarray:
        """B = (Q − Λ) K⁻¹, generator of the stationary profile in u = ln((α + c)/s)."""
        return (self.Q - np.diag(self.lam)) / self.k[None, :]

    @property
    def p0(self) -> np.ndarray:
        """Boundary value p(0) = π Λ K⁻¹ (inflow of resets per regime)."""
        return self.pi * self.lam / self.k

    @property
    def tail_index(self) -> float:
        """r_eff = −max Re spec(B): P∞(α > a) ~ a^{−r_eff}."""
        return float(-np.max(np.linalg.eigvals(self.B).real))

    def regime(self, j: int) -> AffineDriftResetGenerator:
        """Regime j with frozen rates (limiting case without switching)."""
        return AffineDriftResetGenerator(self.k[j], self.lam[j], self.reset_point, self.c)

    def flow(self, x, t, j: int):
        """φ_t^{(j)}(x) = (x + c) e^{k_j t} − c (flow in fixed regime j)."""
        return (x + self.c) * np.exp(self.k[j] * t) - self.c

    def apply(self, f, df, x):
        """(A f)(x, j) for f, df: (x, j) ↦ values; returns an array of shape (J, len(x))."""
        x = np.asarray(x, dtype=float)
        J = self.n_states
        F = np.stack([f(x, j) for j in range(J)])
        dF = np.stack([df(x, j) for j in range(J)])
        F0 = np.array([f(np.asarray(self.reset_point), j) for j in range(J)])
        out = self.k[:, None] * (x + self.c)[None, :] * dF
        out += self.lam[:, None] * (F0[:, None] - F)
        out += self.Q @ F
        return out


def _stationary_distribution(Q) -> np.ndarray:
    """π with π Q = 0, Σ π = 1 (least squares on the augmented system)."""
    J = Q.shape[0]
    M = np.vstack([Q.T, np.ones(J)])
    rhs = np.concatenate([np.zeros(J), [1.0]])
    pi = np.linalg.lstsq(M, rhs, rcond=None)[0]
    pi = np.clip(pi, 0.0, None)
    return pi / pi.sum()


def _expm_action(left, B, u, right) -> np.ndarray:
    """left · e^{uB} · right for an array u ≥ 0 (via eigendecomposition, else expm per point)."""
    u = np.asarray(u, dtype=float)
    flat = u.ravel()
    d, V = np.linalg.eig(B)
    if np.linalg.cond(V) < 1e8:
        a = left @ V
        b = np.linalg.solve(V, right)
        with np.errstate(over="ignore", invalid="ignore"):
            E = np.exp(np.outer(flat, d))
        E[np.isinf(flat)] = 0.0      # all Re d < 0
        out = (E * (a * b)[None, :]).sum(axis=1).real
    else:
        out = np.array([0.0 if np.isinf(v) else left @ expm(v * B) @ right for v in flat])
    return out.reshape(u.shape)


def _log_coordinate(g, a):
    """u = ln((a + c)/s), clipped to 0 for a < α0."""
    a = np.asarray(a, dtype=float)
    with np.errstate(divide="ignore"):
        return np.log(np.maximum((a + g.c) / g.scale, 1.0))


def stationary_survival_modulated(g: ModulatedAffineGenerator, a):
    """P∞(α > a) = π e^{u B} 1 with u = ln((a + c)/(α0 + c)) (1 for a ≤ α0)."""
    u = _log_coordinate(g, a)
    return np.clip(_expm_action(g.pi, g.B, u, np.ones(g.n_states)), 0.0, 1.0)


def stationary_density_modulated(g: ModulatedAffineGenerator, a, regime: int | None = None):
    """ρ∞(a) = p(0) e^{uB} 1 / (a + c) for a ≥ α0 (or only the component `regime`).

    The components over all regimes sum to the marginal density of α.
    """
    a = np.asarray(a, dtype=float)
    u = _log_coordinate(g, a)
    right = np.ones(g.n_states) if regime is None else np.eye(g.n_states)[regime]
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = _expm_action(g.p0, g.B, u, right) / (a + g.c)
    return np.where(a >= g.reset_point, np.maximum(rho, 0.0), 0.0)


def stationary_shifted_moment_modulated(g: ModulatedAffineGenerator, p: float) -> float:
    """E∞[(α + c)^p] = s^p p(0) (−B − pI)⁻¹ 1 for p < r_eff (∞ otherwise)."""
    if p >= g.tail_index:
        return np.inf
    J = g.n_states
    return float(g.scale ** p * g.p0 @ np.linalg.solve(-g.B - p * np.eye(J), np.ones(J)))


def superstatistic_survival(g: ModulatedAffineGenerator, a):
    """Limit of a slow environment (Q → 0): Σ_j π_j ((a + c)/s)^{−λ_j/k_j}."""
    z = np.maximum((np.asarray(a, dtype=float) + g.c) / g.scale, 1.0)
    r = g.lam / g.k
    return np.sum(g.pi[:, None] * z.ravel()[None, :] ** (-r[:, None]), axis=0).reshape(z.shape)


def fast_switching_index(g: ModulatedAffineGenerator) -> float:
    """Limit of a fast environment (Q → ∞): r = Σ π_j λ_j / Σ π_j k_j."""
    return float(g.pi @ g.lam / (g.pi @ g.k))


def stationary_measure_modulated(g: ModulatedAffineGenerator, n: int = 200,
                                 per_regime: bool = False):
    """μ∞ as a Dirac comb: Gauss-Laguerre in u with the slowest decay rate r_eff.

    ∫ f dμ∞ = ∫_0^∞ p(u) 1 f(φ(u)) du with φ(u) = s e^u − c. With x = r_eff u this becomes
    ∫ e^{−x} [p(x/r_eff) 1 e^{x}/r_eff] f dx; the factor in brackets is bounded, so the
    weights are positive. For J = 1 these are the same atoms as for
    `stationary_measure(regime(0))`.

    Parameters
    ----------
    g : ModulatedAffineGenerator
        Model.
    n : int, default 200
        Number of nodes (underflowing weights are dropped).
    per_regime : bool, default False
        If True: list of J partial measures (mass π_j) on the same atoms instead of the marginal.

    Returns
    -------
    DiracMeasure or list of DiracMeasure
        Marginal distribution of α (mass 1) or the partial measures per regime.
    """
    x, w = _gauss_laguerre(n)
    keep = w > 0
    x, w = x[keep], w[keep]
    rate = g.tail_index
    u = x / rate
    with np.errstate(over="ignore"):
        atoms = g.scale * np.exp(u) - g.c
    base = np.exp(np.log(w) + x) / rate                   # ∫ … du ≈ Σ base_j p(u_j) …; w e^x without overflow
    P = np.stack([_expm_action(g.p0, g.B, u, e) for e in np.eye(g.n_states)])  # (J, n)
    W = np.maximum(P, 0.0) * base[None, :]
    W = np.where(np.isfinite(W), W, 0.0)
    total = W.sum()
    if per_regime:
        return [DiracMeasure(atoms, Wj / total) for Wj in W]
    return DiracMeasure(atoms, W.sum(axis=0) / total)
