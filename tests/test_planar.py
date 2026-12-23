import numpy as np

from dcflow.model.measures import DiracMeasure
from dcflow.model.generators import stationary_measure
from dcflow.model.planar import (
    LinearDriftResetGenerator2D, stationary_quantile_comb, stationary_mean_2d,
    stationary_covariance_2d, stationary_autocovariance_2d,
    integrated_autocorrelation_times_2d, stationary_spectrum_2d, mean_at,
)
from dcflow.solvers.semigroup import SemiGroupEvolution
from dcflow.solvers.trajectories import PlanarPDMPSimulator
from dcflow.analysis import ergodicity as erg
from dcflow.analysis.observables import SphereRFF, to_riemann_sphere

G = LinearDriftResetGenerator2D.spiral(k=1.0, omega=3.0, lam=0.5, x0=(1.0, 0.0))


def sim():
    return PlanarPDMPSimulator(G, seed=7, n_workers=1)


def test_flow_is_damped_rotation():
    t = np.array([0.0, 0.3, 1.7])
    x = G.flow(np.array([1.0, 0.0]), t)
    ex = np.exp(-t)[:, None] * np.stack([np.cos(3 * t), np.sin(3 * t)], axis=1)
    assert np.allclose(x, ex)
    assert np.allclose(G.flow(np.array([[1.0, 0.0], [0.0, 2.0]]), 0.0), [[1, 0], [0, 2]])


def test_exact_moments_match_laguerre_comb():
    mu = stationary_measure(G, n=400)
    m = mu.w @ mu.x
    C = (mu.x - m).T @ (mu.w[:, None] * (mu.x - m))
    assert np.allclose(m, stationary_mean_2d(G), atol=1e-8)
    assert np.allclose(C, stationary_covariance_2d(G), atol=1e-8)


def test_autocovariance_and_tau_int_consistent():
    tau = np.linspace(0, 40, 400_001)
    C = stationary_autocovariance_2d(G, tau)
    S = stationary_covariance_2d(G)
    assert np.allclose(C[0], S)
    tau_num = np.trapezoid(C[:, [0, 1], [0, 1]], tau, axis=0) / np.diag(S)
    assert np.allclose(tau_num, integrated_autocorrelation_times_2d(G), atol=1e-6)
    # Spektrum bei f=0 ist 4·∫_0^∞ C_ii
    assert np.allclose(stationary_spectrum_2d(G, 0.0), 4 * tau_num * np.diag(S), rtol=1e-5)


def test_semigroup_mass_and_mean_in_2d():
    sg = SemiGroupEvolution(G, n_nodes=256)
    mu0 = DiracMeasure(np.array([[1.0, 0.0], [0.0, 0.5]]), np.array([1.0, 1.0]))
    mu = sg.evolve(mu0, 7.0)
    assert abs(mu.mass - (1 + np.exp(-0.5 * 7.0))) < 1e-12
    p = DiracMeasure(np.array([[0.3, -0.2]]), np.array([1.0]))
    m = sg.evolve(p, 2.0).integrate(lambda x: x[:, 0])
    assert abs(m - mean_at(G, [0.3, -0.2], 2.0)[0]) < 1e-10
    mc = SemiGroupEvolution(G, n_samples=20_000, rng=np.random.default_rng(1)).evolve(p, 2.0, "mc")
    assert mc.x.shape == (20_000, 2)


def test_time_integral_matches_quadrature_of_path():
    t = np.linspace(0.0, 30.0, 300_001)
    x = sim().path(0, np.array([0.4, 0.2]), t)
    I_num = np.trapezoid(x, t, axis=0)
    I_ex = sim().time_integral(0, np.array([0.4, 0.2]), np.array([15.0, 30.0]))
    assert np.allclose(I_ex[-1], I_num, atol=5e-3)


def test_ensemble_mean_and_parallel():
    t = np.array([0.0, 30.0])
    E = sim().ensemble_paths(G.reset_point, t, 4000)
    m, se = erg.ensemble_mean(E[:, -1])
    assert np.all(np.abs(m - stationary_mean_2d(G)) < 4 * se)
    b = PlanarPDMPSimulator(G, seed=7, n_workers=2).ensemble_paths(G.reset_point, t, 12)
    assert np.array_equal(E[:12], b)


def test_riemann_sphere_and_rff():
    z = to_riemann_sphere(np.array([[0.0, 0.0], [1.0, 0.0], [np.inf, 0.0]]))
    assert np.allclose(z, [[0, 0, -1], [1, 0, 0], [0, 0, 1]])
    rff = SphereRFF(n_features=256)
    mu = stationary_quantile_comb(G, 2000)
    assert rff.mmd(mu, mu) < 1e-12
    path = sim().path(0, G.reset_point, np.arange(0.0, 200.0, 0.05))
    c = rff.occupation_mmd(path, [10, 4000], rff.embed(mu))
    assert c[1] < c[0]
