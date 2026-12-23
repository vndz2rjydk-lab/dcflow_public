"""Proton im Doppelminimum-Potential mit Dekohärenz und Reset.

    H = p²/2m + V(x),   V(x) = V_b ((x/a)² − 1)² + ε x/(2a)
    dρ/dt = −(i/ħ)[H, ρ] + γ (½ Σ_± K_± ρ K_±† − ρ) + λ (|φ0><φ0| Tr ρ − ρ)

Die Mulden liegen bei ±a, V_b ist die Barriere, ε = V(a) − V(−a) die Asymmetrie.
Der Proton-Zustand tunnelt kohärent zwischen |L> und |R>. Mit Rate γ erhält das
Proton einen Impulsstoß K_± = e^{∓iθ x/x_R} (Umgebung; misst im Mittel den Ort und
zerstört die Phase zwischen den Mulden), mit Rate λ wird es neu in φ0 präpariert.
Zwischen den Ereignissen ist die Bewegung deterministisch: ein PDMP im Hilbertraum.

Resetzustände: |L>, |R> oder eine Überlagerung (|L> + e^{iφ}|R>)/√2. Die klassische
Mischung ½(|L><L| + |R><R|) dient als Vergleich.

Einheiten: Länge Å, Energie meV, Zeit ps, Raten 1/ps. Die Matrizen stehen in der
Eigenbasis von H, abgeschnitten auf N Niveaus.

Exakte Referenzen (Endung _tls) gelten für das Zwei-Niveau-Modell ohne Asymmetrie,
mit Bloch-Vektor (x, y, z): x = 2Re ρ_LR, z = P_R − P_L, z' = Δy.
"""
import numpy as np
from scipy.linalg import expm

HBAR = 0.6582119569        # meV·ps
PROTON_KINETIC = 2.0749    # ħ²/2m_p in meV·Å²


class ProtonDoubleWell:
    """Eigenzustände eines Teilchens im quartischen Doppelminimum (Sinc-DVR).

    Parameters
    ----------
    barrier : float, default 250.0
        Barriere V_b > 0 in meV.
    a : float, default 0.35
        Halber Abstand der Minima in Å.
    tilt : float, default 0.0
        Asymmetrie ε = V(a) − V(−a) in meV.
    n_levels : int, default 12
        Zahl N der behaltenen Niveaus.
    kinetic : float
        ħ²/2m in meV·Å², Standard Proton (Deuteron: etwa die Hälfte).
    n_grid : int, default 241
        Gitterpunkte (ungerade, x = 0 ist Gitterpunkt).
    width : float, default 3.0
        Gitter auf [−width·a, width·a].

    Attributes
    ----------
    x, psi : np.ndarray
        Gitter (n_grid,) und reelle Eigenfunktionen (n_grid, N), h Σ ψ_m ψ_n = δ_mn.
    energies : np.ndarray
        Eigenwerte in meV, aufsteigend.
    """

    def __init__(self, barrier: float = 250.0, a: float = 0.35, tilt: float = 0.0,
                 n_levels: int = 12, kinetic: float = PROTON_KINETIC,
                 n_grid: int = 241, width: float = 3.0):
        if min(barrier, a, kinetic) <= 0 or width <= 1:
            raise ValueError("barrier, a, kinetic > 0 und width > 1 nötig")
        if n_grid % 2 == 0 or not 2 <= n_levels < n_grid:
            raise ValueError("n_grid ungerade und 2 ≤ n_levels < n_grid nötig")
        self.barrier, self.a, self.tilt, self.kinetic = barrier, a, tilt, kinetic
        m = n_grid // 2
        self.h = width * a / m
        self.x = self.h * np.arange(-m, m + 1)      # exakt symmetrisch, x[m] = 0
        d = np.subtract.outer(np.arange(n_grid), np.arange(n_grid))
        with np.errstate(divide="ignore"):
            T = np.where(d == 0, np.pi ** 2 / 3, 2.0 * (-1.0) ** d / d.astype(float) ** 2)
        E, C = np.linalg.eigh(kinetic / self.h ** 2 * T + np.diag(self.potential(self.x)))
        self.energies = E[:n_levels]
        psi = C[:, :n_levels] / np.sqrt(self.h)
        # Vorzeichen: Gewicht rechts positiv, damit |R> = (ψ0 + ψ1)/√2 für ε = 0
        s = np.sign(psi[self.x > 0].sum(axis=0))
        self.psi = psi * np.where(s == 0, 1.0, s)

    def potential(self, x):
        """V(x) in meV."""
        u = np.asarray(x) / self.a
        return self.barrier * (u ** 2 - 1) ** 2 + 0.5 * self.tilt * u

    @property
    def splitting(self) -> float:
        """E_1 − E_0 in meV; für ε = 0 die Tunnelaufspaltung ħΔ."""
        return float(self.energies[1] - self.energies[0])

    def matrix(self, f) -> np.ndarray:
        """Matrix <m|f(x)|n> in der Eigenbasis; f: Werte auf dem Gitter."""
        return self.h * (self.psi.T * np.asarray(f)) @ self.psi

    def localized_states(self):
        """(|L>, |R>) als Vektoren (N,): Eigenvektoren von x im untersten Dublett.

        Mit der Phase <L|H|R> < 0, der Grundzustand ist also die gerade Überlagerung.
        """
        _, U = np.linalg.eigh(self.matrix(self.x)[:2, :2])
        U = U * np.where(U[0] < 0, -1.0, 1.0)          # Anteil von ψ0 positiv
        out = np.zeros((2, self.energies.size), dtype=complex)
        out[:, :2] = U.T
        return out[0], out[1]


def superposition(left, right, phi: float = 0.0) -> np.ndarray:
    """(|L> + e^{iφ}|R>)/√2 für orthonormale |L>, |R>."""
    return (np.asarray(left) + np.exp(1j * phi) * np.asarray(right)) / np.sqrt(2)


class ProtonResetGenerator:
    """Tunneln, Impulsstöße und Reset auf N Niveaus.

    Normalerweise über `from_well` oder `two_level` erzeugt. `reset_rate` heißt wie im
    klassischen Modell, PDMPSimulator.resets liefert deshalb dieselben Resetzeiten.

    Parameters
    ----------
    omegas : array_like, Form (N,)
        Eigenfrequenzen E_n/ħ in 1/ps.
    coupling : array_like, Form (N, N)
        x/x_R in der Eigenbasis (hermitesch), x_R = <R|x|R>.
    p_right : array_like, Form (N, N)
        Operator „Proton rechts".
    left, right : array_like, Form (N,)
        Orthonormale lokalisierte Zustände.
    lam, gamma : float
        Resetrate λ > 0 und Stoßrate γ ≥ 0 in 1/ps.
    reset_state : array_like, Form (N,)
        φ0, wird normiert.
    theta : float, default π/4
        Stoßwinkel. Für π/4 löscht ein Stoß die mittlere Kohärenz zwischen L und R ganz.
    """

    OBSERVABLES = ("p_right", "coherence", "energy")

    def __init__(self, omegas, coupling, p_right, left, right, lam: float, gamma: float,
                 reset_state, theta: float = np.pi / 4):
        if lam <= 0 or gamma < 0:
            raise ValueError("λ > 0 und γ ≥ 0 nötig")
        self.omegas = np.asarray(omegas, dtype=float)
        self.left, self.right = (np.asarray(v, dtype=complex) for v in (left, right))
        phi = np.asarray(reset_state, dtype=complex)
        if phi.shape != self.omegas.shape or np.linalg.norm(phi) == 0:
            raise ValueError("reset_state: Vektor ≠ 0 der Länge N")
        self.reset_state = phi / np.linalg.norm(phi)
        self.reset_rate, self.kick_rate, self.theta = lam, gamma, theta
        self.kick = expm(-1j * theta * np.asarray(coupling, dtype=complex))
        LR = np.outer(self.left, self.right.conj())
        #: Observablen (3, N, N): P_R, 2Re ρ_LR und Anregungsenergie (E − E_0)/ħ in 1/ps
        self.operators = np.stack([np.asarray(p_right, dtype=complex), LR + LR.conj().T,
                                   np.diag(self.omegas - self.omegas[0]).astype(complex)])

    @classmethod
    def from_well(cls, well: ProtonDoubleWell, lam: float, gamma: float, reset_state,
                  theta: float = np.pi / 4) -> "ProtonResetGenerator":
        """Generator zum Potential `well` mit allen dort behaltenen Niveaus."""
        left, right = well.localized_states()
        X = well.matrix(well.x)
        x_r = (right.conj() @ X @ right).real
        return cls(well.energies / HBAR, X / x_r, well.matrix(np.heaviside(well.x, 0.5)),
                   left, right, lam, gamma, reset_state, theta)

    @classmethod
    def two_level(cls, delta: float, lam: float, gamma: float, reset=(1.0, 0.0),
                  theta: float = np.pi / 4) -> "ProtonResetGenerator":
        """Symmetrisches Zwei-Niveau-Modell, Tunnelfrequenz Δ in 1/ps.

        `reset` = (c_L, c_R) sind die Amplituden von φ0 in |L>, |R>.
        """
        left, right = np.array([1.0, -1.0]) / np.sqrt(2), np.array([1.0, 1.0]) / np.sqrt(2)
        return cls([0.0, delta], np.array([[0.0, 1.0], [1.0, 0.0]]), np.outer(right, right),
                   left, right, lam, gamma, reset[0] * left + reset[1] * right, theta)

    @property
    def dim(self) -> int:
        """Zahl der Niveaus N."""
        return self.omegas.size

    @property
    def dephasing(self) -> float:
        """Γ = γ(1 − cos 2θ): Zerfallsrate von ρ_LR im Zwei-Niveau-Modell."""
        return self.kick_rate * (1 - np.cos(2 * self.theta))

    def bloch(self, rho) -> np.ndarray:
        """(x, y, z) aus den Elementen von ρ in |L>, |R>."""
        c = self.left.conj() @ rho @ self.right           # ρ_LR
        z = self.right.conj() @ rho @ self.right - self.left.conj() @ rho @ self.left
        return np.array([2 * c.real, -2 * c.imag, z.real])


# -- Exakte Referenzen, Zwei-Niveau-Modell ------------------------------------

def superposition_bloch(phi: float) -> np.ndarray:
    """Bloch-Vektor (cos φ, sin φ, 0) von (|L> + e^{iφ}|R>)/√2."""
    return np.array([np.cos(phi), np.sin(phi), 0.0])


def free_bloch_tls(delta: float, Gamma: float, start, t) -> np.ndarray:
    """Bloch-Vektor ohne Reset, Form t.shape + (3,).

    x' = −Γx, z' = Δy, y' = −Δz − Γy, also z'' + Γz' + Δ²z = 0. Kohärentes Tunneln
    (Schwingung) genau für Γ < 2Δ, darüber überdämpft.
    """
    t = np.asarray(t, dtype=float)
    x0, y0, z0 = start
    kappa = np.sqrt(complex(Gamma ** 2 / 4 - delta ** 2))
    # e^{−Γt/2} in die Exponenten ziehen, sonst Überlauf für großes t
    ep, em = np.exp((kappa - Gamma / 2) * t), np.exp((-kappa - Gamma / 2) * t)
    c = 0.5 * (ep + em)
    s = t * np.exp(-Gamma * t / 2) if abs(kappa) < 1e-12 else 0.5 * (ep - em) / kappa
    z = c * z0 + s * (Gamma / 2 * z0 + delta * y0)
    y = c * y0 - s * (delta * z0 + Gamma / 2 * y0)
    return np.stack([x0 * np.exp(-Gamma * t), y.real, z.real], axis=-1)


def stationary_bloch_tls(delta: float, Gamma: float, lam: float, reset) -> np.ndarray:
    """Stationärer Bloch-Vektor λ∫_0^∞ e^{−λu} r(u) du mit Start `reset`.

    x∞ = λx0/(λ+Γ),  z∞ = λ((λ+Γ)z0 + Δy0)/(λ(λ+Γ) + Δ²). Für die Überlagerung mit
    Phase φ ist z∞ ∝ sin φ, für die Mischung L/R dagegen 0.
    """
    x0, y0, z0 = reset
    det = lam * (lam + Gamma) + delta ** 2
    return lam * np.array([x0 / (lam + Gamma), (lam * y0 - delta * z0) / det,
                           ((lam + Gamma) * z0 + delta * y0) / det])


def bloch_at_tls(delta: float, Gamma: float, lam: float, start, reset, t) -> np.ndarray:
    """Bloch-Vektor mit Reset: r∞ + e^{−λt} E_t(r_0 − r∞), Form t.shape + (3,)."""
    r = stationary_bloch_tls(delta, Gamma, lam, reset)
    decay = np.exp(-lam * np.asarray(t, dtype=float))[..., None]
    return r + decay * free_bloch_tls(delta, Gamma, np.asarray(start) - r, t)


def liouville_spectrum_tls(delta: float, Gamma: float, lam: float) -> np.ndarray:
    """{0, −λ−Γ, −λ−Γ/2 ± √(Γ²/4 − Δ²)}."""
    kappa = np.sqrt(complex(Gamma ** 2 / 4 - delta ** 2))
    return np.array([0, -lam - Gamma, -lam - Gamma / 2 + kappa, -lam - Gamma / 2 - kappa])
