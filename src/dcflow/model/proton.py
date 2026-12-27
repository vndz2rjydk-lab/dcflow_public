"""Proton in a double-well potential with decoherence and reset.

    H = p²/2m + V(x),   V(x) = V_b ((x/a)² − 1)² + ε x/(2a)
    dρ/dt = −(i/ħ)[H, ρ] + γ (½ Σ_± K_± ρ K_±† − ρ) + λ (|φ0><φ0| Tr ρ − ρ)

The wells are at ±a, V_b is the barrier, ε = V(a) − V(−a) the asymmetry.
The proton state tunnels coherently between |L> and |R>. At rate γ the
proton receives a momentum kick K_± = e^{∓iθ x/x_R} (environment; on average it measures the
position and destroys the phase between the wells), at rate λ it is prepared anew in φ0.
Between these events the motion is deterministic: a PDMP in Hilbert space.

Reset states: |L>, |R> or a superposition (|L> + e^{iφ}|R>)/√2. The classical
mixture ½(|L><L| + |R><R|) serves as comparison.

Units: length Å, energy meV, time ps, rates 1/ps. The matrices are given in the
eigenbasis of H, truncated to N levels.

Exact references (suffix _tls) hold for the two-level model without asymmetry,
with Bloch vector (x, y, z): x = 2Re ρ_LR, z = P_R − P_L, z' = Δy.
"""
import numpy as np
from scipy.linalg import expm

HBAR = 0.6582119569        # meV·ps
PROTON_KINETIC = 2.0749    # ħ²/2m_p in meV·Å²


class ProtonDoubleWell:
    """Eigenstates of a particle in the quartic double well (sinc DVR).

    Parameters
    ----------
    barrier : float, default 250.0
        Barrier V_b > 0 in meV.
    a : float, default 0.35
        Half the distance between the minima in Å.
    tilt : float, default 0.0
        Asymmetry ε = V(a) − V(−a) in meV.
    n_levels : int, default 12
        Number N of levels kept.
    kinetic : float
        ħ²/2m in meV·Å², default proton (deuteron: about half).
    n_grid : int, default 241
        Grid points (odd, x = 0 is a grid point).
    width : float, default 3.0
        Grid on [−width·a, width·a].

    Attributes
    ----------
    x, psi : np.ndarray
        Grid (n_grid,) and real eigenfunctions (n_grid, N), h Σ ψ_m ψ_n = δ_mn.
    energies : np.ndarray
        Eigenvalues in meV, ascending.
    """

    def __init__(self, barrier: float = 250.0, a: float = 0.35, tilt: float = 0.0,
                 n_levels: int = 12, kinetic: float = PROTON_KINETIC,
                 n_grid: int = 241, width: float = 3.0):
        if min(barrier, a, kinetic) <= 0 or width <= 1:
            raise ValueError("barrier, a, kinetic > 0 and width > 1 required")
        if n_grid % 2 == 0 or not 2 <= n_levels < n_grid:
            raise ValueError("n_grid odd and 2 ≤ n_levels < n_grid required")
        self.barrier, self.a, self.tilt, self.kinetic = barrier, a, tilt, kinetic
        m = n_grid // 2
        self.h = width * a / m
        self.x = self.h * np.arange(-m, m + 1)      # exactly symmetric, x[m] = 0
        d = np.subtract.outer(np.arange(n_grid), np.arange(n_grid))
        with np.errstate(divide="ignore"):
            T = np.where(d == 0, np.pi ** 2 / 3, 2.0 * (-1.0) ** d / d.astype(float) ** 2)
        E, C = np.linalg.eigh(kinetic / self.h ** 2 * T + np.diag(self.potential(self.x)))
        self.energies = E[:n_levels]
        psi = C[:, :n_levels] / np.sqrt(self.h)
        # Sign: weight on the right positive, so that |R> = (ψ0 + ψ1)/√2 for ε = 0
        s = np.sign(psi[self.x > 0].sum(axis=0))
        self.psi = psi * np.where(s == 0, 1.0, s)

    def potential(self, x):
        """V(x) in meV."""
        u = np.asarray(x) / self.a
        return self.barrier * (u ** 2 - 1) ** 2 + 0.5 * self.tilt * u

    @property
    def splitting(self) -> float:
        """E_1 − E_0 in meV; for ε = 0 the tunnel splitting ħΔ."""
        return float(self.energies[1] - self.energies[0])

    def matrix(self, f) -> np.ndarray:
        """Matrix <m|f(x)|n> in the eigenbasis; f: values on the grid."""
        return self.h * (self.psi.T * np.asarray(f)) @ self.psi

    def localized_states(self):
        """(|L>, |R>) as vectors (N,): eigenvectors of x in the lowest doublet.

        With the phase <L|H|R> < 0, so the ground state is the even superposition.
        """
        _, U = np.linalg.eigh(self.matrix(self.x)[:2, :2])
        U = U * np.where(U[0] < 0, -1.0, 1.0)          # component of ψ0 positive
        out = np.zeros((2, self.energies.size), dtype=complex)
        out[:, :2] = U.T
        return out[0], out[1]


def superposition(left, right, phi: float = 0.0) -> np.ndarray:
    """(|L> + e^{iφ}|R>)/√2 for orthonormal |L>, |R>."""
    return (np.asarray(left) + np.exp(1j * phi) * np.asarray(right)) / np.sqrt(2)


class ProtonResetGenerator:
    """Tunneling, momentum kicks and reset on N levels.

    Usually created via `from_well` or `two_level`. `reset_rate` has the same name as in the
    classical model, so PDMPSimulator.resets yields the same reset times.

    Parameters
    ----------
    omegas : array_like, shape (N,)
        Eigenfrequencies E_n/ħ in 1/ps.
    coupling : array_like, shape (N, N)
        x/x_R in the eigenbasis (Hermitian), x_R = <R|x|R>.
    p_right : array_like, shape (N, N)
        Operator "proton on the right".
    left, right : array_like, shape (N,)
        Orthonormal localized states.
    lam, gamma : float
        Reset rate λ > 0 and kick rate γ ≥ 0 in 1/ps.
    reset_state : array_like, shape (N,)
        φ0, normalized on input.
    theta : float, default π/4
        Kick angle. For π/4 a single kick erases the mean coherence between L and R completely.
    """

    OBSERVABLES = ("p_right", "coherence", "energy")

    def __init__(self, omegas, coupling, p_right, left, right, lam: float, gamma: float,
                 reset_state, theta: float = np.pi / 4):
        if lam <= 0 or gamma < 0:
            raise ValueError("λ > 0 and γ ≥ 0 required")
        self.omegas = np.asarray(omegas, dtype=float)
        self.left, self.right = (np.asarray(v, dtype=complex) for v in (left, right))
        phi = np.asarray(reset_state, dtype=complex)
        if phi.shape != self.omegas.shape or np.linalg.norm(phi) == 0:
            raise ValueError("reset_state: vector ≠ 0 of length N")
        self.reset_state = phi / np.linalg.norm(phi)
        self.reset_rate, self.kick_rate, self.theta = lam, gamma, theta
        self.kick = expm(-1j * theta * np.asarray(coupling, dtype=complex))
        LR = np.outer(self.left, self.right.conj())
        #: Observables (3, N, N): P_R, 2Re ρ_LR and excitation energy (E − E_0)/ħ in 1/ps
        self.operators = np.stack([np.asarray(p_right, dtype=complex), LR + LR.conj().T,
                                   np.diag(self.omegas - self.omegas[0]).astype(complex)])

    @classmethod
    def from_well(cls, well: ProtonDoubleWell, lam: float, gamma: float, reset_state,
                  theta: float = np.pi / 4) -> "ProtonResetGenerator":
        """Generator for the potential `well` with all levels kept there."""
        left, right = well.localized_states()
        X = well.matrix(well.x)
        x_r = (right.conj() @ X @ right).real
        return cls(well.energies / HBAR, X / x_r, well.matrix(np.heaviside(well.x, 0.5)),
                   left, right, lam, gamma, reset_state, theta)

    @classmethod
    def two_level(cls, delta: float, lam: float, gamma: float, reset=(1.0, 0.0),
                  theta: float = np.pi / 4) -> "ProtonResetGenerator":
        """Symmetric two-level model, tunneling frequency Δ in 1/ps.

        `reset` = (c_L, c_R) are the amplitudes of φ0 in |L>, |R>.
        """
        left, right = np.array([1.0, -1.0]) / np.sqrt(2), np.array([1.0, 1.0]) / np.sqrt(2)
        return cls([0.0, delta], np.array([[0.0, 1.0], [1.0, 0.0]]), np.outer(right, right),
                   left, right, lam, gamma, reset[0] * left + reset[1] * right, theta)

    @property
    def dim(self) -> int:
        """Number of levels N."""
        return self.omegas.size

    @property
    def dephasing(self) -> float:
        """Γ = γ(1 − cos 2θ): decay rate of ρ_LR in the two-level model."""
        return self.kick_rate * (1 - np.cos(2 * self.theta))

    def bloch(self, rho) -> np.ndarray:
        """(x, y, z) from the elements of ρ in |L>, |R>."""
        c = self.left.conj() @ rho @ self.right           # ρ_LR
        z = self.right.conj() @ rho @ self.right - self.left.conj() @ rho @ self.left
        return np.array([2 * c.real, -2 * c.imag, z.real])


# -- Exact references, two-level model ----------------------------------------

def superposition_bloch(phi: float) -> np.ndarray:
    """Bloch vector (cos φ, sin φ, 0) of (|L> + e^{iφ}|R>)/√2."""
    return np.array([np.cos(phi), np.sin(phi), 0.0])


def free_bloch_tls(delta: float, Gamma: float, start, t) -> np.ndarray:
    """Bloch vector without reset, shape t.shape + (3,).

    x' = −Γx, z' = Δy, y' = −Δz − Γy, hence z'' + Γz' + Δ²z = 0. Coherent tunneling
    (oscillation) exactly for Γ < 2Δ, overdamped above.
    """
    t = np.asarray(t, dtype=float)
    x0, y0, z0 = start
    kappa = np.sqrt(complex(Gamma ** 2 / 4 - delta ** 2))
    # Pull e^{−Γt/2} into the exponents, otherwise overflow for large t
    ep, em = np.exp((kappa - Gamma / 2) * t), np.exp((-kappa - Gamma / 2) * t)
    c = 0.5 * (ep + em)
    s = t * np.exp(-Gamma * t / 2) if abs(kappa) < 1e-12 else 0.5 * (ep - em) / kappa
    z = c * z0 + s * (Gamma / 2 * z0 + delta * y0)
    y = c * y0 - s * (delta * z0 + Gamma / 2 * y0)
    return np.stack([x0 * np.exp(-Gamma * t), y.real, z.real], axis=-1)


def stationary_bloch_tls(delta: float, Gamma: float, lam: float, reset) -> np.ndarray:
    """Stationary Bloch vector λ∫_0^∞ e^{−λu} r(u) du with start `reset`.

    x∞ = λx0/(λ+Γ),  z∞ = λ((λ+Γ)z0 + Δy0)/(λ(λ+Γ) + Δ²). For the superposition with
    phase φ, z∞ ∝ sin φ; for the L/R mixture, by contrast, it is 0.
    """
    x0, y0, z0 = reset
    det = lam * (lam + Gamma) + delta ** 2
    return lam * np.array([x0 / (lam + Gamma), (lam * y0 - delta * z0) / det,
                           ((lam + Gamma) * z0 + delta * y0) / det])


def bloch_at_tls(delta: float, Gamma: float, lam: float, start, reset, t) -> np.ndarray:
    """Bloch vector with reset: r∞ + e^{−λt} E_t(r_0 − r∞), shape t.shape + (3,)."""
    r = stationary_bloch_tls(delta, Gamma, lam, reset)
    decay = np.exp(-lam * np.asarray(t, dtype=float))[..., None]
    return r + decay * free_bloch_tls(delta, Gamma, np.asarray(start) - r, t)


def liouville_spectrum_tls(delta: float, Gamma: float, lam: float) -> np.ndarray:
    """{0, −λ−Γ, −λ−Γ/2 ± √(Γ²/4 − Δ²)}."""
    kappa = np.sqrt(complex(Gamma ** 2 / 4 - delta ** 2))
    return np.array([0, -lam - Gamma, -lam - Gamma / 2 + kappa, -lam - Gamma / 2 - kappa])
