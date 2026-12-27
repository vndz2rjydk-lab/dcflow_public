import numpy as np
import pytest

from dcflow.model.planar_diffusion import (
    GaussianComb, PlanarDiffusionResetGenerator, stationary_covariance_pd, stationary_mean_pd,
)
from dcflow.solvers.planar_diffusion import GaussianCombSolver
from dcflow.solvers.yosida_planar import PlanarYosidaSolver

K, OMEGA, LAM = 1.0, 3.0, 0.5
G = PlanarDiffusionResetGenerator(K, OMEGA, LAM, D=0.25, x0=(1.0, 0.0), reset_var=0.25)


def packet(x, y, v=0.25):
    return GaussianComb(np.array([[x, y]]), np.array([v]), np.ones(1))


@pytest.fixture(scope="module")
def solver():
    return PlanarYosidaSolver(G, J=400, M=20)


def test_resolvent_matches_dense():
    s = PlanarYosidaSolver(G, J=30, M=3)
    minus_T = np.diag(s._diag) - np.diag(s._lower, -1) - np.diag(s._upper, 1)
    row = np.zeros(s.n)
    row[-(s.J + 1):] = 1.0                                        # Masse
    assert np.abs(row @ minus_T).max() < 1e-9
    H = minus_T + LAM * np.eye(s.n) - LAM * np.outer(s.source, row)
    U = np.column_stack([s.project(packet(-0.3, 0.4)), s.infinity()])
    for nu in (0.1, 5.0):
        dense = nu * np.linalg.solve(nu * np.eye(s.n) + H, U)
        assert np.allclose(s.resolvent(U, nu), dense, atol=1e-9)
    assert np.allclose(s.evolve_euler(U, 0.2, 1), s.resolvent(U, 5.0), atol=1e-12)


def test_projection_moments(solver):
    u = solver.project(packet(-0.3, 0.4))
    z, z2, r2 = solver.moments(u)
    assert solver.mass(u) == pytest.approx(1.0, abs=1e-12)
    assert abs(z - (-0.3 + 0.4j)) < 1e-3 and abs(z2 - (-0.3 + 0.4j) ** 2) < 1e-3
    assert r2 == pytest.approx(0.25 + 0.5, abs=1e-3)
    assert solver.cell_weights(u).min() > -1e-9


def test_stationary_matches_gaussian_comb(solver):
    w = solver.stationary()
    assert solver.mass(w) == pytest.approx(1.0, abs=1e-10)
    assert solver.total_variation(w - solver.project(GaussianCombSolver(G).stationary())) < 2e-3
    m, S = stationary_mean_pd(G), stationary_covariance_pd(G)
    z, z2, r2 = solver.moments(w)
    assert abs(z - complex(*m)) < 1e-3
    assert r2 == pytest.approx(np.trace(S) + m @ m, abs=2e-3)
    assert abs(z2 - (S[0, 0] - S[1, 1] + 2j * S[0, 1] + complex(*m) ** 2)) < 2e-3


def test_yosida_converges_to_gaussian_comb(solver):
    start = packet(-0.3, 0.4)
    ref = solver.project(GaussianCombSolver(G).evolve(start, 0.5))
    e = [solver.total_variation(solver.evolve_yosida(solver.project(start), [0.5], nu)[0] - ref)
         for nu in (50.0, 200.0)]
    assert 3.0 < e[0] / e[1] < 4.5


def test_mean_follows_complex_yosida_rate(solver):
    m, z0, nu = complex(*stationary_mean_pd(G)), -0.3 + 0.4j, 2.0
    E = LAM + K - 1j * OMEGA
    ts = np.array([0.0, 0.7, 2.0])
    U = solver.evolve_yosida(solver.project(packet(-0.3, 0.4)), ts, nu)
    exact = m + (z0 - m) * np.exp(-nu * E / (nu + E) * ts)
    assert np.allclose([solver.moments(u)[0] for u in U], exact, atol=2e-3)


def test_infinity_attains_the_rate(solver):
    calls, nu, t = [], 3.0, 2.0
    diff = solver.infinity() - solver.source
    out = solver.evolve_yosida(diff, [t], nu, lambda: calls.append(1))[0]
    assert solver.total_variation(out) == pytest.approx(2 * np.exp(-nu * LAM / (nu + LAM) * t), rel=1e-6)
    assert len(calls) == solver.n_terms(nu, t)


def test_pareto_tail_for_outward_drift():
    g = PlanarDiffusionResetGenerator(K, OMEGA, LAM, 0.05, sign=1, reset_var=0.01)
    s = PlanarYosidaSolver(g, J=3000, M=0, R=1e5, stretch=0.5)
    w = s.stationary()
    tail = np.cumsum(w.real[::-1])[::-1]                          # tail[j]: jenseits edges[j]
    sel = (s.edges > 10) & (s.edges < 1e4)
    assert np.polyfit(np.log(s.edges[sel]), np.log(tail[sel]), 1)[0] == pytest.approx(-LAM / K, rel=1e-2)
    assert s.mass(w) == pytest.approx(1.0, abs=1e-9)


def test_invalid_arguments():
    with pytest.raises(ValueError):
        PlanarYosidaSolver(PlanarDiffusionResetGenerator(K, OMEGA, LAM, 0.05))       # v0 = 0
    with pytest.raises(ValueError):
        PlanarYosidaSolver(PlanarDiffusionResetGenerator(K, OMEGA, LAM, 0.05, sign=1, reset_var=0.01))
