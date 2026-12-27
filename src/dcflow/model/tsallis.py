"""Vom idealen Pareto-Modell zur Tsallis-Form: affine Drift und zeitlich veränderliche Raten.

Ausgangspunkt ist der Generator des Pareto-Modells (DriftResetGenerator, sign = +1)

    A f(α) = k α f'(α) + λ (f(α0) − f(α)).

Schritt 1 (affine Drift, Knie): v(α) = k (α + c). Der Fluss ist
φ_t(α) = (α + c) e^{kt} − c, also konjugiert zum Pareto-Fluss unter der Verschiebung
h(α) = α + c: h ∘ φ_t = φ_t^{Pareto} ∘ h. Damit ist der ganze Prozess (und jede Duhamel-
Lösung, jeder Dirac-Kamm) das Bild des Pareto-Modells mit Resetpunkt α0 + c unter h⁻¹:

    μ_t^{affin} = (h⁻¹)# μ_t^{Pareto, α0 + c}.

Stationär: P(α − α0 > e) = (1 + e/(α0 + c))^{−r}, r = λ/k. Die Dichte von α − α0 ist eine
q-Exponentialverteilung (Tsallis) mit q = (r + 2)/(r + 1), T = (α0 + c)/(r + 1). Für
e ≫ α0 + c bleibt der Pareto-Schwanz mit demselben r; c ist die Lage des Knies.

Schritt 2 (Raten ändern sich in der Zeit): (k, λ) hängen von einem Umgebungszustand
J_t ∈ {0, …, J−1} ab, einer Markov-Kette mit Generator Q. Der Prozess (α_t, J_t) ist
wieder ein zeithomogener PDMP, es gibt also weiter eine Halbgruppe, μ∞ und die
Ergodizitätsfrage. Mit gemeinsamem c lebt u = ln((α + c)/(α0 + c)) auf [0, ∞) mit stückweise
konstanter Drift k_J und Reset nach u = 0. Die stationären Dichten p_j(u) erfüllen

    p'(u) = p(u) B,   B = (Q − Λ) K⁻¹,   p(0) = π Λ K⁻¹,

(Zeilenvektoren, K = diag k, Λ = diag λ, π Q = 0), also p(u) = p(0) e^{uB} und
P(U > u) = π e^{uB} 1 (matrix-exponentiell, „Phasentyp“ in u). Grenzfälle:

- langsamer Wechsel (Q → 0): Σ_j π_j (1 + e/(α0 + c))^{−λ_j/k_j}, eine Superstatistik
  (Mischung von Tsallis-Formen mit verschiedenem Index);
- schneller Wechsel (Q → ∞): ein Tsallis mit gemittelten Raten r = Σπλ / Σπk;
- Schwanzindex allgemein: r_eff = −max Re spec(B).

Alle exakten Referenzen hier; Löser und Experimente benutzen nur diese Schnittstelle.
"""
import numpy as np
from scipy.linalg import expm

from dcflow.model.generators import DriftResetGenerator, Generator, _gauss_laguerre
from dcflow.model.measures import DiracMeasure


# ---------------------------------------------------------------------------
# Schritt 1: affine Drift mit konstanten Raten
# ---------------------------------------------------------------------------

class AffineDriftResetGenerator(Generator):
    """A f(α) = k (α + c) f'(α) + λ (f(α0) − f(α)), Träger [α0, ∞].

    Drift = Fermi-Anteil k α (multiplikativ) plus konstante Beschleunigung k c.
    c = 0 ist das Pareto-Modell (DriftResetGenerator mit sign = +1).

    Parameters
    ----------
    k : float
        Driftrate k > 0.
    lam : float
        Resetrate λ > 0 (`reset_rate`).
    alpha0 : float
        Resetpunkt α0 (`reset_point`), z. B. 0 für die kinetische Transversalenergie.
    c : float
        Verschiebung (Knie), α0 + c > 0.

    Raises
    ------
    ValueError
        Falls α0 + c ≤ 0 oder k ≤ 0.
    """

    sign = +1

    def __init__(self, k: float, lam: float, alpha0: float, c: float):
        if k <= 0 or alpha0 + c <= 0:
            raise ValueError("k > 0 und α0 + c > 0 nötig")
        self.k = k
        self.reset_rate = lam
        self.reset_point = alpha0
        self.c = c

    def flow(self, x, t):
        """φ_t(x) = (x + c) e^{kt} − c; ∞ bleibt ∞."""
        return (x + self.c) * np.exp(self.k * t) - self.c

    def apply(self, f, df, x):
        """(A f)(x) = k (x + c) f'(x) + λ (f(α0) − f(x))."""
        lam, a0 = self.reset_rate, self.reset_point
        return self.k * (x + self.c) * df(x) + lam * (f(a0) - f(x))

    def conjugate(self) -> DriftResetGenerator:
        """Pareto-Modell, zu dem dieser Generator unter h(α) = α + c konjugiert ist."""
        return DriftResetGenerator(self.k, self.reset_rate, self.reset_point + self.c, sign=+1)

    @property
    def index(self) -> float:
        """Schwanzindex r = λ/k."""
        return self.reset_rate / self.k

    @property
    def scale(self) -> float:
        """Skala s = α0 + c der Tsallis-Form (1 + e/s)^{−r}."""
        return self.reset_point + self.c


def shift_measure(mu: DiracMeasure, c: float) -> DiracMeasure:
    """(h⁻¹)# μ mit h(α) = α + c: alle Atome um −c verschoben, Gewichte unverändert.

    Damit wird jeder Dirac-Kamm des Pareto-Modells (`conjugate()`) zum Kamm des affinen Modells.
    """
    return DiracMeasure(mu.x - c, mu.w)


def stationary_survival_affine(g: AffineDriftResetGenerator, a):
    """P∞(α > a) = ((a + c)/(α0 + c))^{−r} für a ≥ α0, sonst 1."""
    a = np.asarray(a, dtype=float)
    z = np.maximum((a + g.c) / g.scale, 1.0)
    return z ** (-g.index)


def stationary_density_affine(g: AffineDriftResetGenerator, a):
    """ρ∞(a) = (r/s) ((a + c)/s)^{−r−1} für a ≥ α0 (s = α0 + c), sonst 0."""
    a = np.asarray(a, dtype=float)
    r, s = g.index, g.scale
    z = (a + g.c) / s
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = r / s * z ** (-r - 1.0)
    return np.where(a >= g.reset_point, rho, 0.0)


def stationary_shifted_moment_affine(g: AffineDriftResetGenerator, p: float) -> float:
    """E∞[(α + c)^p] = s^p r/(r − p) für p < r (sonst ∞)."""
    r = g.index
    return np.inf if p >= r else g.scale ** p * r / (r - p)


def stationary_mean_affine(g: AffineDriftResetGenerator) -> float:
    """E∞[α] = s r/(r − 1) − c (endlich für r > 1)."""
    return stationary_shifted_moment_affine(g, 1.0) - g.c


def stationary_autocorrelation_affine(g: AffineDriftResetGenerator, tau):
    """Corr∞(α_0, α_τ) = e^{−(λ − k)|τ|}, nur für λ > 2k (endliche Varianz).

    Herleitung: E[α_τ + c | α_0 = a] = e^{−λτ} e^{kτ} (a + c) + const.
    """
    if g.reset_rate <= 2 * g.k:
        raise ValueError("Varianz unendlich (λ ≤ 2k)")
    return np.exp(-(g.reset_rate - g.k) * np.abs(np.asarray(tau, dtype=float)))


def tsallis_parameters(g: AffineDriftResetGenerator) -> dict:
    """Parameter der zu μ∞ gehörigen Tsallis-Form der Dichte von e = α − α0.

    ρ(e) ∝ [1 + e/(nC)]^{−n} = e_q(−e/T) mit

    - n = r + 1, C = T = s/(r + 1), nC = s = α0 + c,
    - q = (r + 2)/(r + 1).

    Achtung beim Vergleich mit Spektren: die übliche Lévy-Tsallis-Form
    dN/dp_T ∝ p_T [1 + (m_T − m)/(nC)]^{−n} entspricht einer Dichte in e = m_T − m mit
    zusätzlichem Faktor m_T (wegen p_T dp_T = m_T dm_T). Bei gleichem Schwanz gilt
    n_Lévy = r + 2.
    """
    r, s = g.index, g.scale
    return dict(n=r + 1.0, C=s / (r + 1.0), T=s / (r + 1.0), q=(r + 2.0) / (r + 1.0),
                n_levy_tail=r + 2.0)


# ---------------------------------------------------------------------------
# Schritt 2: zeitlich veränderliche Raten (Markov-modulierte Umgebung)
# ---------------------------------------------------------------------------

class ModulatedAffineGenerator:
    """Affiner Drift-Reset-Prozess, dessen Raten (k_j, λ_j) von einer Markov-Umgebung abhängen.

    Zustand (α, j). Generator

        A f(α, j) = k_j (α + c) ∂_α f(α, j) + λ_j (f(α0, j) − f(α, j))
                    + Σ_i Q_{ji} (f(α, i) − f(α, j)).

    Der Reset ändert die Umgebung nicht. Mit einem Zustand (J = 1) ist das
    AffineDriftResetGenerator. Die Umgebung ist eine autonome Markov-Kette; ihre
    stationäre Verteilung π ist auch die j-Randverteilung von μ∞.

    Kein Generator im Sinne von `Generator` (der Fluss hängt von j ab). Einzelne Regime
    gibt `regime(j)` als AffineDriftResetGenerator zurück.

    Parameters
    ----------
    k, lam : array_like, Form (J,)
        Driftraten k_j > 0 und Resetraten λ_j ≥ 0 (mindestens ein λ_j > 0 mit π_j > 0).
    Q : array_like, Form (J, J)
        Generator der Umgebung (Nebendiagonale ≥ 0, Zeilensummen 0), irreduzibel.
    alpha0 : float
        Resetpunkt.
    c : float
        Gemeinsame Verschiebung (Knie), α0 + c > 0.
    """

    def __init__(self, k, lam, Q, alpha0: float, c: float):
        self.k = np.atleast_1d(np.asarray(k, dtype=float))
        self.lam = np.atleast_1d(np.asarray(lam, dtype=float))
        self.Q = np.atleast_2d(np.asarray(Q, dtype=float))
        J = self.k.size
        if self.lam.shape != (J,) or self.Q.shape != (J, J):
            raise ValueError("k, lam: (J,), Q: (J, J)")
        if np.any(self.k <= 0) or np.any(self.lam < 0) or alpha0 + c <= 0:
            raise ValueError("k_j > 0, λ_j ≥ 0, α0 + c > 0 nötig")
        off = self.Q - np.diag(np.diag(self.Q))
        if np.any(off < 0) or not np.allclose(self.Q.sum(axis=1), 0.0, atol=1e-12):
            raise ValueError("Q muss ein Generator sein (Nebendiagonale ≥ 0, Zeilensummen 0)")
        self.reset_point = alpha0
        self.c = c
        self.pi = _stationary_distribution(self.Q)
        if self.pi @ self.lam <= 0:
            raise ValueError("mittlere Resetrate Σ π_j λ_j muss positiv sein")

    @classmethod
    def two_state(cls, k, lam, pi0: float, switch_rate: float, alpha0: float, c: float):
        """Zwei Regime mit stationären Anteilen (π0, 1 − π0) und Gesamtwechselrate s.

        Q = [[−s(1−π0), s(1−π0)], [s π0, −s π0]]; die Korrelationszeit der Umgebung ist 1/s.
        """
        q01, q10 = switch_rate * (1 - pi0), switch_rate * pi0
        return cls(k, lam, [[-q01, q01], [q10, -q10]], alpha0, c)

    @property
    def n_states(self) -> int:
        """Zahl J der Umgebungszustände."""
        return self.k.size

    @property
    def scale(self) -> float:
        """s = α0 + c."""
        return self.reset_point + self.c

    @property
    def B(self) -> np.ndarray:
        """B = (Q − Λ) K⁻¹, Generator des stationären Profils in u = ln((α + c)/s)."""
        return (self.Q - np.diag(self.lam)) / self.k[None, :]

    @property
    def p0(self) -> np.ndarray:
        """Randwert p(0) = π Λ K⁻¹ (Einstrom der Resets je Regime)."""
        return self.pi * self.lam / self.k

    @property
    def tail_index(self) -> float:
        """r_eff = −max Re spec(B): P∞(α > a) ~ a^{−r_eff}."""
        return float(-np.max(np.linalg.eigvals(self.B).real))

    def regime(self, j: int) -> AffineDriftResetGenerator:
        """Regime j mit eingefrorenen Raten (Grenzfall ohne Wechsel)."""
        return AffineDriftResetGenerator(self.k[j], self.lam[j], self.reset_point, self.c)

    def flow(self, x, t, j: int):
        """φ_t^{(j)}(x) = (x + c) e^{k_j t} − c (Fluss bei festem Regime j)."""
        return (x + self.c) * np.exp(self.k[j] * t) - self.c

    def apply(self, f, df, x):
        """(A f)(x, j) für f, df: (x, j) ↦ Werte; gibt ein Feld der Form (J, len(x)) zurück."""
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
    """π mit π Q = 0, Σ π = 1 (kleinste Quadrate auf dem erweiterten System)."""
    J = Q.shape[0]
    M = np.vstack([Q.T, np.ones(J)])
    rhs = np.concatenate([np.zeros(J), [1.0]])
    pi = np.linalg.lstsq(M, rhs, rcond=None)[0]
    pi = np.clip(pi, 0.0, None)
    return pi / pi.sum()


def _expm_action(left, B, u, right) -> np.ndarray:
    """left · e^{uB} · right für ein Feld u ≥ 0 (über Eigenzerlegung, sonst expm je Punkt)."""
    u = np.asarray(u, dtype=float)
    flat = u.ravel()
    d, V = np.linalg.eig(B)
    if np.linalg.cond(V) < 1e8:
        a = left @ V
        b = np.linalg.solve(V, right)
        with np.errstate(over="ignore", invalid="ignore"):
            E = np.exp(np.outer(flat, d))
        E[np.isinf(flat)] = 0.0      # alle Re d < 0
        out = (E * (a * b)[None, :]).sum(axis=1).real
    else:
        out = np.array([0.0 if np.isinf(v) else left @ expm(v * B) @ right for v in flat])
    return out.reshape(u.shape)


def _log_coordinate(g, a):
    """u = ln((a + c)/s), für a < α0 auf 0 begrenzt."""
    a = np.asarray(a, dtype=float)
    with np.errstate(divide="ignore"):
        return np.log(np.maximum((a + g.c) / g.scale, 1.0))


def stationary_survival_modulated(g: ModulatedAffineGenerator, a):
    """P∞(α > a) = π e^{u B} 1 mit u = ln((a + c)/(α0 + c)) (1 für a ≤ α0)."""
    u = _log_coordinate(g, a)
    return np.clip(_expm_action(g.pi, g.B, u, np.ones(g.n_states)), 0.0, 1.0)


def stationary_density_modulated(g: ModulatedAffineGenerator, a, regime: int | None = None):
    """ρ∞(a) = p(0) e^{uB} 1 / (a + c) für a ≥ α0 (bzw. nur Komponente `regime`).

    Die Komponenten über alle Regime summieren sich zur Randdichte von α.
    """
    a = np.asarray(a, dtype=float)
    u = _log_coordinate(g, a)
    right = np.ones(g.n_states) if regime is None else np.eye(g.n_states)[regime]
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = _expm_action(g.p0, g.B, u, right) / (a + g.c)
    return np.where(a >= g.reset_point, np.maximum(rho, 0.0), 0.0)


def stationary_shifted_moment_modulated(g: ModulatedAffineGenerator, p: float) -> float:
    """E∞[(α + c)^p] = s^p p(0) (−B − pI)⁻¹ 1 für p < r_eff (sonst ∞)."""
    if p >= g.tail_index:
        return np.inf
    J = g.n_states
    return float(g.scale ** p * g.p0 @ np.linalg.solve(-g.B - p * np.eye(J), np.ones(J)))


def superstatistic_survival(g: ModulatedAffineGenerator, a):
    """Grenzfall langsamer Umgebung (Q → 0): Σ_j π_j ((a + c)/s)^{−λ_j/k_j}."""
    z = np.maximum((np.asarray(a, dtype=float) + g.c) / g.scale, 1.0)
    r = g.lam / g.k
    return np.sum(g.pi[:, None] * z.ravel()[None, :] ** (-r[:, None]), axis=0).reshape(z.shape)


def fast_switching_index(g: ModulatedAffineGenerator) -> float:
    """Grenzfall schneller Umgebung (Q → ∞): r = Σ π_j λ_j / Σ π_j k_j."""
    return float(g.pi @ g.lam / (g.pi @ g.k))


def stationary_measure_modulated(g: ModulatedAffineGenerator, n: int = 200,
                                 per_regime: bool = False):
    """μ∞ als Dirac-Kamm: Gauß-Laguerre in u mit der langsamsten Abklingrate r_eff.

    ∫ f dμ∞ = ∫_0^∞ p(u) 1 f(φ(u)) du mit φ(u) = s e^u − c. Mit x = r_eff u wird daraus
    ∫ e^{−x} [p(x/r_eff) 1 e^{x}/r_eff] f dx; der Faktor in Klammern ist beschränkt, die
    Gewichte sind also positiv. Für J = 1 sind es dieselben Atome wie bei
    `stationary_measure(regime(0))`.

    Parameters
    ----------
    g : ModulatedAffineGenerator
        Modell.
    n : int, default 200
        Zahl der Knoten (unterlaufende Gewichte werden verworfen).
    per_regime : bool, default False
        Falls True: Liste von J Teilmaßen (Masse π_j) auf denselben Atomen statt der Randverteilung.

    Returns
    -------
    DiracMeasure or list of DiracMeasure
        Randverteilung von α (Masse 1) bzw. die Teilmaße je Regime.
    """
    x, w = _gauss_laguerre(n)
    keep = w > 0
    x, w = x[keep], w[keep]
    rate = g.tail_index
    u = x / rate
    with np.errstate(over="ignore"):
        atoms = g.scale * np.exp(u) - g.c
    base = np.exp(np.log(w) + x) / rate                   # ∫ … du ≈ Σ base_j p(u_j) …; w e^x ohne Überlauf
    P = np.stack([_expm_action(g.p0, g.B, u, e) for e in np.eye(g.n_states)])  # (J, n)
    W = np.maximum(P, 0.0) * base[None, :]
    W = np.where(np.isfinite(W), W, 0.0)
    total = W.sum()
    if per_regime:
        return [DiracMeasure(atoms, Wj / total) for Wj in W]
    return DiracMeasure(atoms, W.sum(axis=0) / total)
