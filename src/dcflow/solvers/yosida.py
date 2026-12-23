"""Yosida-Approximation des Drift-Diffusions-Reset-Modells auf [0, ∞], deterministisch.

Auf Funktionen f ∈ C([0, ∞]) in x = ln α ist

    H f = −D f'' − μ f' + λ (I − ρ0) f,   (ρ0 f)(x) = f(x0),   D = σ²/2.

Maße entwickeln sich mit der Transponierten, w_t = exp(−t Hᵀ) w_0. Der Code benutzt
B = −Hᵀ. Der Reset steckt in B (Rang 1) und ist keine äußere Quelle wie in
solvers/schroedinger.py. Aus der Resolvente R_ν = (ν − B)^{−1} folgen

    Yosida:         H_ν = ν − ν² (ν + H)^{−1} = νH(ν + H)^{−1},  ‖H_ν‖ ≤ 2ν,
                    exp(−t H_νᵀ) = Σ_n e^{−νt} (νt)^n/n! (ν R_ν)^n,
    Euler rückwärts: (I + (t/n) Hᵀ)^{−n} = (ν R_ν)^n mit ν = n/t.

ν R_ν ist eine Übergangsmatrix. Beide Formeln erhalten deshalb Masse und Positivität
für jedes ν. (ν ist der Yosida-Parameter, λ die Resetrate.)

Gitter: N Knoten in x. Der erste Knoten steht für α = 0, der letzte für α = ∞. Dorthin
fließt die Masse, die den Kasten verlässt, und bleibt bis zum nächsten Reset. Im Inneren
sind die Sprungraten dieselben wie im SchroedingerSolver, (D/h²) e^{±μh/2D}.
"""
import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.linalg.lapack import dgttrf, dgttrs
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import expm_multiply
from scipy.stats import poisson

from dcflow.model.log_diffusion import LogDiffusionResetGenerator
from dcflow.model.measures import DiracMeasure


class YosidaSolver:
    """Gitterlöser für exp(−tH), exp(−tH_ν) und die Resolvente, zweiter Ordnung in h.

    Gewichte w haben die Form (N,) oder (N, m) für m Maße zugleich und dürfen negativ
    sein (Differenzen von Maßen).

    Parameters
    ----------
    g : LogDiffusionResetGenerator
        Modell (sign = +1 ist die Pareto-Drift nach ∞).
    N : int, default 10_000
        Zahl der Zustände einschließlich 0 und ∞.
    L1, L2 : float
        Kastenlänge links und rechts von x0. x0 liegt immer auf dem Gitter, die Längen
        werden dafür um höchstens h/2 verschoben.

    Attributes
    ----------
    x : np.ndarray
        Knoten in x = ln α. x[0] und x[-1] sind die Kastenränder, die Zustände dort
        sind aber α = 0 und α = ∞.
    h : float
        Gitterweite.
    i0 : int
        Index von x0.
    B : scipy.sparse.csr_matrix
        −Hᵀ, also dw/dt = B w. Tridiagonal plus eine volle Zeile (Reset), Spaltensummen 0.

    Raises
    ------
    ValueError
        Bei ungültigem Kasten oder zu grobem Gitter (|μ|h/2D > 1).
    """

    def __init__(self, g: LogDiffusionResetGenerator, N: int = 10_000,
                 L1: float = 6.0, L2: float = 44.0):
        if min(L1, L2) <= 0 or N < 5:
            raise ValueError("L1, L2 müssen positiv sein und N ≥ 5")
        self.g, self.N = g, N
        self.h = h = (L1 + L2) / (N - 1)
        self.i0 = round(L1 / h)
        if not 1 <= self.i0 <= N - 2:
            raise ValueError("x0 muss im Inneren des Gitters liegen")
        self.x = g.x0 + h * (np.arange(N) - self.i0)
        d = g.mu * h / (2 * g.D)
        if abs(d) > 1:
            raise ValueError("Gitter zu grob: |μ|h/2D > 1")
        right, left = (np.full(N, g.D / h ** 2 * np.exp(s * d)) for s in (1, -1))
        right[[0, -1]] = left[[0, -1]] = 0.0            # 0 und ∞ verlässt nur der Reset
        # Drift und Diffusion ohne Reset: tridiagonal, Spaltensummen 0
        self._lower, self._out, self._upper = right[:-1], right + left, left[1:]
        lam = g.reset_rate
        local = diags([self._lower, -self._out - lam, self._upper], [-1, 0, 1])
        reset = csr_matrix((np.full(N, lam), (np.full(N, self.i0), np.arange(N))), shape=(N, N))
        self.B = csr_matrix(local + reset)

    # -- Maße und Gewichte --------------------------------------------------------

    def weights(self, mu: DiracMeasure) -> np.ndarray:
        """Maß in α ∈ [0, ∞] auf das Gitter verteilen (linear in x, Masse exakt).

        Atome außerhalb des Kastens zählen zu α = 0 bzw. α = ∞.
        """
        if mu.x.ndim != 1 or np.any(mu.x < 0):
            raise ValueError("Atome müssen in [0, ∞] liegen")
        with np.errstate(divide="ignore"):
            u = np.clip((np.log(mu.x) - self.x[0]) / self.h, 0, self.N - 1)
        j = np.minimum(np.floor(u).astype(int), self.N - 2)
        w = np.zeros(self.N)
        np.add.at(w, j, mu.w * (1 - (u - j)))
        np.add.at(w, j + 1, mu.w * (u - j))
        return w

    def measure(self, w) -> DiracMeasure:
        """Gewichte als DiracMeasure mit Atomen 0, e^x, ∞. Rundungsreste < 0 werden 0."""
        w = np.asarray(w, dtype=float)
        if w.min() < -1e-10:
            raise ValueError(f"Negative Gewichte ({w.min():.1e}), mehr als Rundungsfehler")
        return DiracMeasure(np.concatenate([[0.0], np.exp(self.x[1:-1]), [np.inf]]),
                            np.maximum(w, 0.0))

    # -- Resolvente ----------------------------------------------------------------

    def _factor(self, s):
        """LU-Zerlegung von s − T, T = B ohne Reset und ohne Verlust λ. O(N)."""
        *lu, info = dgttrf(-self._lower, s + self._out, -self._upper)
        if info != 0:
            raise RuntimeError(f"dgttrf: info = {info}")
        return lu

    def _solve(self, lu, f):
        x, info = dgttrs(*lu, f.reshape(self.N, -1))
        if info != 0:
            raise RuntimeError(f"dgttrs: info = {info}")
        return x.reshape(f.shape)

    def _markov(self, nu, lu, f):
        """ν R_ν f mit fertiger Zerlegung lu von ν + λ − T.

        Aus (ν − B)w = f folgt durch Summieren ν Σw = Σf. Damit ist der Resetterm
        bekannt und (ν + λ − T) w = f + (λ/ν) (Σf) e_{x0} nur noch tridiagonal.
        """
        rhs = nu * f
        rhs[self.i0] += self.g.reset_rate * f.sum(axis=0)
        return self._solve(lu, rhs)

    def resolvent(self, w, nu: float) -> np.ndarray:
        """ν (ν + Hᵀ)^{−1} w = ∫_0^∞ ν e^{−νt} w_t dt, O(N).

        Das Abel-Mittel der Lösung: ν → ∞ gibt w zurück, ν → 0 gibt Masse(w)·μ∞.
        """
        if nu <= 0:
            raise ValueError("nu muss positiv sein")
        return self._markov(nu, self._factor(nu + self.g.reset_rate), np.asarray(w, dtype=float))

    def stationary_weights(self) -> np.ndarray:
        """Gewichte von μ∞ = λ (λ − T)^{−1} δ_{x0}, der Resolvente ohne Reset bei ν = λ.

        Es wird nur positiv addiert und multipliziert, deshalb sind auch sehr kleine
        Gewichte in den Ausläufern relativ genau.
        """
        e = np.zeros(self.N)
        e[self.i0] = self.g.reset_rate
        return self._solve(self._factor(self.g.reset_rate), e)

    # -- Evolution -------------------------------------------------------------------

    def evolve_exact(self, w, times) -> np.ndarray:
        """exp(−t Hᵀ) w für aufsteigende Zeiten, Form (len(times), *w.shape).

        Ohne Zeitschrittfehler (expm_multiply). Der Aufwand wächst mit t·4D/h².
        Gewichte unter ~1e−16 der Gesamtmasse sind hier nicht verlässlich.
        """
        v, last, out = np.asarray(w, dtype=float), 0.0, []
        for t in np.atleast_1d(np.asarray(times, dtype=float)):
            if t < last:
                raise ValueError("times muss aufsteigend und ≥ 0 sein")
            if t > last:
                v = expm_multiply((t - last) * self.B, v)
            out.append(v)
            last = t
        return np.stack(out)

    def evolve_yosida(self, w, times, nu: float) -> np.ndarray:
        """exp(−t H_νᵀ) w als Poisson-Mischung, Form (len(times), *w.shape).

        Fehler gegen evolve_exact in führender Ordnung (t/ν) H² w_t. Aufwand etwa
        ν·max(times) tridiagonale Lösungen, unabhängig von h.
        """
        if nu <= 0:
            raise ValueError("nu muss positiv sein")
        m = nu * np.atleast_1d(np.asarray(times, dtype=float))
        if m.min() < 0:
            raise ValueError("times muss ≥ 0 sein")
        n_max = int(np.ceil(m.max() + 10 * np.sqrt(m.max()) + 40))
        P = poisson.pmf(np.arange(n_max + 1), m[:, None])
        P /= P.sum(axis=1, keepdims=True)
        lu = self._factor(nu + self.g.reset_rate)
        v = np.asarray(w, dtype=float)
        out = np.zeros((m.size, *v.shape))
        for n in range(n_max + 1):
            if n > 0:
                v = self._markov(nu, lu, v)
            for j in np.flatnonzero(P[:, n] > 1e-30):
                out[j] += P[j, n] * v
        return out

    def evolve_euler(self, w, t: float, n: int) -> np.ndarray:
        """(I + (t/n) Hᵀ)^{−n} w, n implizite Euler-Schritte für dw/dt = −Hᵀ w.

        Mit ν = n/t ist der führende Fehler (t/2ν) H² w_t, halb so groß wie bei Yosida.
        """
        if t <= 0 or n < 1:
            raise ValueError("t muss positiv und n ≥ 1 sein")
        nu, v = n / t, np.asarray(w, dtype=float)
        lu = self._factor(nu + self.g.reset_rate)
        for _ in range(n):
            v = self._markov(nu, lu, v)
        return v

    # -- Spektrum ----------------------------------------------------------------------

    def yosida_rate(self, nu: float, rate: float | None = None) -> float:
        """νE/(ν + E): Eigenwert von H_ν zum Eigenwert E von H (Standard E = λ)."""
        E = self.g.reset_rate if rate is None else rate
        return nu * E / (nu + E)

    def spectrum(self, n: int = 6) -> np.ndarray:
        """Die n kleinsten Eigenwerte von H: 0, λ und λ + E_j.

        E_j sind die Eigenwerte des Inneren mit Dirichlet-Rand (symmetrisierbar). 0 und ∞
        sind ohne Reset stationär und geben zweimal die 0. Der Reset hebt alles um λ
        und schiebt einen dieser beiden Werte zurück auf 0 (μ∞), der andere bleibt bei λ.
        """
        m = self.N - 2
        E = eigh_tridiagonal(self._out[1:-1], np.full(m - 1, -self.g.D / self.h ** 2),
                             eigvals_only=True, select="i", select_range=(0, min(n, m) - 1))
        lam = self.g.reset_rate
        return np.concatenate([[0.0, lam], lam + E])[:n]
