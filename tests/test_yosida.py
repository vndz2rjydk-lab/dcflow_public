import numpy as np
import pytest
from scipy.linalg import expm

from dcflow.model import log_diffusion as ld
from dcflow.model.measures import DiracMeasure
from dcflow.solvers.yosida import YosidaSolver

G = ld.LogDiffusionResetGenerator(k=1.0, lam=0.5, alpha0=1.0, D=0.1, sign=1)


@pytest.fixture(scope="module")
def small():
    """Kleiner Kasten, dichte Matrixrechnungen sind hier gut konditioniert."""
    return YosidaSolver(G, N=81, L1=1.0, L2=1.0)


def unit(s, i):
    e = np.zeros(s.N)
    e[i] = 1.0
    return e


def test_generator_conserves_mass(small):
    B = small.B.toarray()
    assert np.abs(B.sum(axis=0)).max() < 1e-9
    assert (B - np.diag(np.diag(B))).min() >= 0


@pytest.mark.parametrize("nu", [0.01, 1.0, 300.0])
def test_resolvent_matches_dense(small, nu):
    w = np.random.default_rng(0).normal(size=(small.N, 3))
    dense = nu * np.linalg.solve(nu * np.eye(small.N) - small.B.toarray(), w)
    assert np.allclose(small.resolvent(w, nu), dense, atol=1e-8)


def test_evolutions_match_dense(small):
    B, I = small.B.toarray(), np.eye(small.N)
    w, t, nu = unit(small, small.i0 + 3), 0.7, 20.0
    B_nu = nu ** 2 * np.linalg.inv(nu * I - B) - nu * I
    assert np.allclose(small.evolve_exact(w, [0.3, t])[1], expm(t * B) @ w, atol=1e-9)
    assert np.allclose(small.evolve_yosida(w, [0.0, t], nu), [w, expm(t * B_nu) @ w], atol=1e-9)
    euler = np.linalg.matrix_power(np.linalg.inv(I - t / 14 * B), 14) @ w
    assert np.allclose(small.evolve_euler(w, t, 14), euler, atol=1e-9)


def test_yosida_and_euler_first_order(small):
    w, t, n = unit(small, small.i0), 1.0, 2000
    ref = small.evolve_exact(w, [t])[0]
    e1 = np.abs(small.evolve_yosida(w, [t], n)[0] - ref).sum()
    e2 = np.abs(small.evolve_yosida(w, [t], 2 * n)[0] - ref).sum()
    euler = np.abs(small.evolve_euler(w, t, n) - ref).sum()
    assert e1 / e2 == pytest.approx(2.0, rel=0.05)
    assert e1 / euler == pytest.approx(2.0, rel=0.05)


@pytest.mark.parametrize("sign,L1,L2", [(1, 6.0, 24.0), (-1, 24.0, 6.0)])
def test_stationary_measure(sign, L1, L2):
    g = ld.LogDiffusionResetGenerator(1.0, 0.5, 2.0, 0.1, sign)
    s = YosidaSolver(g, N=6001, L1=L1, L2=L2)
    w = s.stationary_weights()
    assert w.sum() == pytest.approx(1.0, abs=1e-9) and w.min() > 0
    core = (s.x > s.x[0] + 3) & (s.x < s.x[-1] - 3)
    assert np.allclose(w[core] / s.h, ld.stationary_log_density_ld(g, s.x[core]), rtol=5e-3)
    # Masse bei 0 und ∞: Wahrscheinlichkeit, den Rand vor dem Reset zu erreichen
    assert w[-1] == pytest.approx(np.exp(g.r_minus * (s.x[-1] - g.x0)), rel=5e-3)
    assert w[0] == pytest.approx(np.exp(g.r_plus * (s.x[0] - g.x0)), rel=5e-3)
    for nu in (0.3, 5.0):
        assert np.abs(s.evolve_yosida(w, [2.0], nu)[0] - w).sum() < 1e-9


def test_spectrum(small):
    ev = np.sort(-np.linalg.eigvals(small.B.toarray()).real)[:6]
    assert np.allclose(ev, small.spectrum(6), atol=1e-6)
    E1 = 0.5 + 1 / 0.4 + 0.1 * (np.pi / 2) ** 2
    assert small.spectrum(3)[2] == pytest.approx(E1, rel=5e-3)


def test_zero_and_infinity_attain_the_rate(small):
    z, t = unit(small, small.N - 1) - unit(small, 0), 2.0
    assert np.abs(small.evolve_exact(z, [t])[0]).sum() == pytest.approx(2 * np.exp(-0.5 * t), rel=1e-9)
    for nu in (0.5, 10.0):
        tv = np.abs(small.evolve_yosida(z, [t], nu)[0]).sum()
        assert tv == pytest.approx(2 * np.exp(-small.yosida_rate(nu) * t), rel=1e-9)


def test_measure_roundtrip_with_zero_and_infinity(small):
    mu = DiracMeasure(np.array([0.0, 1.3, 1e9, np.inf]), np.array([0.1, 0.4, 0.2, 0.3]))
    w = small.weights(mu)
    assert w[0] == pytest.approx(0.1) and w[-1] == pytest.approx(0.5)
    back = small.measure(w)
    assert back.mass == pytest.approx(1.0)
    assert back.x[0] == 0.0 and np.isinf(back.x[-1])
    with pytest.raises(ValueError):
        small.weights(DiracMeasure(np.array([-1.0]), np.array([1.0])))


def test_invalid_arguments():
    with pytest.raises(ValueError):
        YosidaSolver(G, N=11, L1=5.0, L2=5.0)          # |μ|h/2D > 1
    s = YosidaSolver(G, N=81, L1=1.0, L2=1.0)
    with pytest.raises(ValueError):
        s.resolvent(unit(s, 3), 0.0)
