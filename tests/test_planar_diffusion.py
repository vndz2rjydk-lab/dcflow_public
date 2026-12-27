import numpy as np
import pytest
from scipy.linalg import solve_continuous_lyapunov

from dcflow.model.measures import DiracMeasure
from dcflow.model.planar import coupling_distance_2d, mean_at
from dcflow.model.planar_diffusion import (
    GaussianComb, PlanarDiffusionResetGenerator, stationary_mean_pd, stationary_covariance_pd,
    stationary_autocovariance_pd, integrated_autocorrelation_times_pd,
)
from dcflow.model.quantum import QuantumResetGenerator, coherent_state, density
from dcflow.solvers.lindblad import LindbladSolver
from dcflow.solvers.planar_diffusion import GaussianCombSolver
from dcflow.solvers.trajectories import PlanarDiffusionSimulator, PlanarPDMPSimulator
from dcflow.analysis import ergodicity as erg
from dcflow.analysis import quantum as qa
from dcflow.analysis.planar_diffusion import PlanarRFF, complex_autocorrelation

G = PlanarDiffusionResetGenerator(1.0, 3.0, 0.5, 0.05)
START = DiracMeasure(np.array([[-0.3, 0.4]]), np.array([1.0]))


def test_covariance_solves_lyapunov_equation():
    g = PlanarDiffusionResetGenerator(1.0, 3.0, 0.5, 0.05, (0.8, -0.4), reset_var=0.1)
    B, x0 = g.drift.A - 0.25 * np.eye(2), g.reset_point
    S = solve_continuous_lyapunov(B, -0.5 * (np.outer(x0, x0) + 0.1 * np.eye(2)) - 0.1 * np.eye(2))
    m = stationary_mean_pd(g)
    assert np.allclose(S - np.outer(m, m), stationary_covariance_pd(g), atol=1e-12)


@pytest.mark.parametrize("v0", [0.0, 0.2])
def test_comb_matches_exact_moments(v0):
    g = PlanarDiffusionResetGenerator(1.0, 3.0, 0.5, 0.05, reset_var=v0)
    s = GaussianCombSolver(g)
    c = s.stationary()
    assert c.mass == pytest.approx(1.0, abs=1e-12)
    assert np.allclose(c.mean(), stationary_mean_pd(g), atol=1e-8)
    assert np.allclose(c.covariance(), stationary_covariance_pd(g), atol=1e-8)
    assert np.allclose(s.evolve(START, 1.3).mean(), mean_at(g.drift, START.x[0], 1.3), atol=1e-8)


def test_comb_mass_and_semigroup():
    s, rff = GaussianCombSolver(G), PlanarRFF()
    mu = DiracMeasure(np.array([[1.0, 0.0], [0.0, 0.5]]), np.array([1.0, 1.0]))
    assert s.evolve(mu, 2.0).mass == pytest.approx(1 + np.exp(-1.0), abs=1e-12)
    a, b = s.evolve(s.evolve(START, 0.7), 1.3), s.evolve(START, 2.0)
    assert rff.distance(rff.embed_comb(a), rff.embed_comb(b)) < 1e-8


def test_density_solves_fokker_planck():
    """Independent check: stationary equation by finite differences, v0 > 0 (smooth source)."""
    g = PlanarDiffusionResetGenerator(1.0, 3.0, 0.5, 0.05, reset_var=0.1)
    h = 0.02
    q = h * np.arange(-80, 81)
    rho = GaussianCombSolver(g).stationary().density(q, q)
    X, Y = np.meshgrid(q, q)
    Fx, Fy = (-X - 3 * Y) * rho, (3 * X - Y) * rho
    inner = (slice(1, -1), slice(1, -1))
    div = ((Fx[1:-1, 2:] - Fx[1:-1, :-2]) + (Fy[2:, 1:-1] - Fy[:-2, 1:-1])) / (2 * h)
    lap = (rho[1:-1, 2:] + rho[1:-1, :-2] + rho[2:, 1:-1] + rho[:-2, 1:-1] - 4 * rho[inner]) / h ** 2
    src = np.exp(-((X - 1) ** 2 + Y ** 2) / 0.2) / (2 * np.pi * 0.1)
    res = -div + 0.05 * lap + 0.5 * (src - rho)[inner]
    assert np.abs(res).max() < 1e-2 * np.abs(div).max()


def test_wigner_equation_of_damped_oscillator():
    """D = k/4, v0 = 1/4: Gaussian comb = Wigner function from LindbladSolver."""
    N, alpha0, z = 30, 1.0, -0.5 + 0.6j
    s = GaussianCombSolver(PlanarDiffusionResetGenerator.wigner(1.0, 3.0, 0.5, alpha0))
    q = LindbladSolver(QuantumResetGenerator(1.0, 3.0, 0.5, coherent_state(alpha0, N)))
    x, y = np.linspace(-2, 2, 21), np.linspace(-1.8, 1.8, 19)
    assert np.allclose(s.stationary().density(x, y), qa.wigner(q.stationary(), x, y), atol=1e-8)
    start = GaussianComb(np.array([[z.real, z.imag]]), np.array([0.25]), np.array([1.0]))
    assert np.allclose(s.evolve(start, 0.7).density(x, y),
                       qa.wigner(q.evolve(density(coherent_state(z, N)), 0.7), x, y), atol=1e-8)


def test_simulator_small_noise_prefix_parallel():
    t = np.linspace(0, 20, 201)
    s = PlanarDiffusionSimulator(G, seed=7, n_workers=1)
    assert np.array_equal(s.path(2, [0.4, 0.1], t)[:101], s.path(2, [0.4, 0.1], t[:101]))
    quiet = PlanarDiffusionResetGenerator(1.0, 3.0, 0.5, 1e-14)
    ref = PlanarPDMPSimulator(quiet.drift, seed=7).path(2, [0.4, 0.1], t)
    assert np.allclose(PlanarDiffusionSimulator(quiet, seed=7).path(2, [0.4, 0.1], t), ref, atol=1e-5)
    b = PlanarDiffusionSimulator(G, seed=7, n_workers=2)
    assert np.array_equal(s.ensemble_paths([1.0, 0.0], t[::50], 12), b.ensemble_paths([1.0, 0.0], t[::50], 12))


@pytest.mark.parametrize("times", [[0.0, 2.0], [0.3, 0.9, 1.1, 2.0]])
def test_simulator_distribution(times):
    """Exact in distribution, independent of the time grid."""
    g = PlanarDiffusionResetGenerator(1.0, 3.0, 0.5, 0.05, reset_var=0.1)
    X = PlanarDiffusionSimulator(g, seed=3, n_workers=1).ensemble_paths(START.x[0], times, 6000)[:, -1]
    c = GaussianCombSolver(g).evolve(START, 2.0)
    m, se = erg.ensemble_mean(X)
    assert np.all(np.abs(m - c.mean()) < 4 * se)
    m, se = erg.ensemble_mean(np.sum(X ** 2, axis=1))
    assert abs(m - np.trace(c.covariance()) - c.mean() @ c.mean()) < 4 * se


def test_coupling_is_exact_before_reset():
    t = np.linspace(0, 6, 61)
    s = PlanarDiffusionSimulator(G, seed=1, n_workers=1)
    a, b = (s.ensemble_paths(x, t, 3000) for x in ([1.0, 0.0], [-0.3, 0.4]))
    p, d, se = erg.coupling_statistics(a, b)
    ex = coupling_distance_2d(G.drift, np.array([1.3, -0.4]), t)
    assert np.all(np.abs(p - np.exp(-0.5 * t)) < 0.045)
    assert np.all(np.abs(d - ex)[[5, 10, 20]] < 4 * se[[5, 10, 20]])


def test_time_average_and_autocorrelation():
    s, dt = PlanarDiffusionSimulator(G, seed=5, n_workers=1), 0.05
    A = s.ensemble_time_integrals(G.reset_point, [500.0], 24, dt=dt)[:, 0] / 500
    m, se = erg.ensemble_mean(A)
    assert np.all(np.abs(m - stationary_mean_pd(G)) < 4.5 * se)
    P = s.ensemble_paths(G.reset_point, dt * np.arange(10_001), 24)[:, 400:]
    c = complex_autocorrelation(P, 20, stationary_mean_pd(G))
    assert np.allclose(c, np.exp((-1.5 + 3j) * dt * np.arange(21)), atol=0.05)
    with pytest.raises(ValueError):
        s.time_integral(0, G.reset_point, [0.03], dt=dt)


def test_autocovariance_and_tau_int():
    tau = np.linspace(0, 30, 300_001)
    C, S = stationary_autocovariance_pd(G, tau), stationary_covariance_pd(G)
    num = np.trapezoid(C[:, [0, 1], [0, 1]], tau, axis=0) / np.diag(S)
    assert np.allclose(num, integrated_autocorrelation_times_pd(G), atol=1e-6)


def test_rff_embedding_of_comb_matches_samples():
    c = GaussianComb(np.array([[0.2, 0.1], [-0.5, 0.3]]), np.array([0.04, 0.09]), np.array([0.5, 0.5]))
    rng = np.random.default_rng(0)
    j = rng.integers(0, 2, 40_000)
    x = c.m[j] + np.sqrt(c.v[j])[:, None] * rng.standard_normal((40_000, 2))
    rff = PlanarRFF()
    assert rff.distance(rff.embed_points(x), rff.embed_comb(c)) < 0.015        # ~N^{−1/2} = 0.005
    occ = rff.occupation_mmd(x, [100, 40_000], rff.embed_comb(c))
    assert occ[1] == pytest.approx(rff.distance(rff.embed_points(x), rff.embed_comb(c)))


def test_invalid_input():
    with pytest.raises(ValueError):
        PlanarDiffusionResetGenerator(1.0, 3.0, 0.5, 0.0)
    with pytest.raises(ValueError):
        stationary_covariance_pd(PlanarDiffusionResetGenerator(1.0, 3.0, 0.5, 0.1, sign=1))
    with pytest.raises(ValueError):
        GaussianComb.from_dirac(START).density([0.0], [0.0])
    with pytest.raises(ValueError):
        GaussianCombSolver(G).evolve(START, -1.0)
