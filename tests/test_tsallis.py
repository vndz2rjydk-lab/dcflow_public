"""Tests für dcflow.model.tsallis und ModulatedPDMPSimulator (affine Drift, wechselnde Raten)."""
import numpy as np
import pytest
from scipy import integrate, stats

from dcflow.model.generators import stationary_measure
from dcflow.model.measures import DiracMeasure
from dcflow.model.tsallis import (
    AffineDriftResetGenerator, ModulatedAffineGenerator, shift_measure,
    stationary_survival_affine, stationary_density_affine, stationary_mean_affine,
    stationary_shifted_moment_affine, tsallis_parameters,
    stationary_survival_modulated, stationary_density_modulated,
    stationary_shifted_moment_modulated, stationary_measure_modulated,
    superstatistic_survival, fast_switching_index,
)
from dcflow.solvers.semigroup import SemiGroupEvolution
from dcflow.solvers.trajectories import PDMPSimulator, ModulatedPDMPSimulator


@pytest.fixture
def g_aff():
    return AffineDriftResetGenerator(k=1.0, lam=4.4, alpha0=0.0, c=0.8)


def g_mod(s=1.0):
    return ModulatedAffineGenerator.two_state([1.0, 1.5], [2.5, 8.0], 0.4, s, 0.0, 0.8)


# -- affine Drift ------------------------------------------------------------------

def test_flow_semiflow_and_conjugation(g_aff):
    x = np.array([0.0, 0.3, 2.0])
    assert np.allclose(g_aff.flow(g_aff.flow(x, 0.4), 0.7), g_aff.flow(x, 1.1))
    gp = g_aff.conjugate()
    assert np.allclose(g_aff.flow(x, 0.9) + g_aff.c, gp.flow(x + g_aff.c, 0.9))


def test_c_zero_is_pareto():
    g = AffineDriftResetGenerator(1.0, 3.0, 2.0, 0.0)
    a = np.array([2.0, 3.0, 10.0])
    assert np.allclose(stationary_survival_affine(g, a), (a / 2.0) ** -3.0)


def test_comb_is_shifted_pareto_comb(g_aff):
    mu = stationary_measure(g_aff, 100)
    mu_p = shift_measure(stationary_measure(g_aff.conjugate(), 100), g_aff.c)
    fin = np.isfinite(mu.x)
    assert np.allclose(mu.x[fin], mu_p.x[fin]) and np.allclose(mu.w, mu_p.w)


def test_density_normalized_and_tsallis_form(g_aff):
    total, _ = integrate.quad(lambda a: stationary_density_affine(g_aff, a), 0, np.inf)
    assert total == pytest.approx(1.0, rel=1e-8)
    tp = tsallis_parameters(g_aff)
    e = np.linspace(0, 10, 50)
    q, T = tp["q"], tp["T"]
    eq = (1 + (q - 1) * e / T) ** (1 / (1 - q))
    rho = stationary_density_affine(g_aff, e)
    assert np.allclose(rho / rho[0], eq)


def test_moments_comb_and_duhamel(g_aff):
    mu = stationary_measure(g_aff, 300)
    assert mu.integrate(lambda a: np.where(np.isfinite(a), a, 0.0)) == pytest.approx(
        stationary_mean_affine(g_aff), rel=1e-6)
    m2 = mu.integrate(lambda a: np.where(np.isfinite(a), (a + g_aff.c) ** 2, 0.0))
    assert m2 == pytest.approx(stationary_shifted_moment_affine(g_aff, 2.0), rel=1e-6)
    mu_t = SemiGroupEvolution(g_aff, n_nodes=200).evolve(DiracMeasure([0.0], [1.0]), 40 / 4.4)
    assert mu_t.mass == pytest.approx(1.0)
    assert mu_t.integrate(lambda a: a) == pytest.approx(stationary_mean_affine(g_aff), rel=1e-6)


def test_pdmp_ensemble_affine(g_aff):
    x = PDMPSimulator(g_aff, seed=3, n_workers=1).ensemble_paths(0.0, [10.0], 4000)[:, 0]
    assert stats.kstest(x, lambda a: 1 - stationary_survival_affine(g_aff, a)).pvalue > 1e-3


def test_affine_time_integral(g_aff):
    sim = PDMPSimulator(g_aff, seed=4, n_workers=1)
    t = np.linspace(0, 3.0, 30_001)
    num = integrate.trapezoid(sim.path(0, 0.5, t), t)
    assert sim.time_integral(0, 0.5, [3.0])[0] == pytest.approx(num, rel=2e-3)   # Sprünge


# -- wechselnde Raten --------------------------------------------------------------

def test_single_state_reduces_to_affine(g_aff):
    gm = ModulatedAffineGenerator([1.0], [4.4], [[0.0]], 0.0, 0.8)
    a = np.geomspace(1e-3, 100, 40)
    assert np.allclose(stationary_survival_modulated(gm, a), stationary_survival_affine(g_aff, a))
    assert np.allclose(stationary_density_modulated(gm, a), stationary_density_affine(g_aff, a))
    assert gm.tail_index == pytest.approx(4.4)
    mu_m, mu_a = stationary_measure_modulated(gm, 100), stationary_measure(g_aff, 100)
    fin = np.isfinite(mu_a.x)
    assert np.allclose(mu_m.x[fin], mu_a.x[fin]) and np.allclose(mu_m.w, mu_a.w)


def test_modulated_density_consistent():
    g = g_mod()
    total, _ = integrate.quad(lambda a: stationary_density_modulated(g, a), 0, np.inf, limit=200)
    assert total == pytest.approx(1.0, rel=1e-6)
    parts = [integrate.quad(lambda a: stationary_density_modulated(g, a, j), 0, np.inf, limit=200)[0]
             for j in range(2)]
    assert np.allclose(parts, g.pi, rtol=1e-6)
    S, _ = integrate.quad(lambda v: stationary_density_modulated(g, v), 1.0, np.inf, limit=200)
    assert stationary_survival_modulated(g, 1.0) == pytest.approx(S, rel=1e-6)


def test_modulated_generator_annihilates_stationary_measure():
    """⟨μ∞, A f⟩ = 0 für glatte f (Gleichung des stationären Maßes, schwache Form)."""
    g = g_mod()
    parts = stationary_measure_modulated(g, 300, per_regime=True)
    f = lambda x, j: np.exp(-x) * (1.0 + j)
    df = lambda x, j: -np.exp(-x) * (1.0 + j)
    x = parts[0].x
    fin = np.isfinite(x)
    Af = g.apply(f, df, x[fin])
    val = sum(np.sum(p.w[fin] * Af[j]) for j, p in enumerate(parts))
    assert abs(val) < 1e-6


def test_modulated_moments_comb():
    g = g_mod()
    mu = stationary_measure_modulated(g, 400)
    for p in (1.0, 2.0):
        cb = mu.integrate(lambda a: np.where(np.isfinite(a), (a + g.c) ** p, 0.0))
        assert cb == pytest.approx(stationary_shifted_moment_modulated(g, p), rel=1e-5)


def test_switching_limits():
    a = np.geomspace(1e-3, 1e3, 60)
    g_slow = g_mod(1e-6)
    assert np.allclose(stationary_survival_modulated(g_slow, a), superstatistic_survival(g_slow, a),
                       atol=1e-4)
    g_fast = g_mod(1e5)
    assert g_fast.tail_index == pytest.approx(fast_switching_index(g_fast), rel=1e-3)


def test_modulated_simulator_coupling_and_prefix():
    sim = ModulatedPDMPSimulator(g_mod(), seed=5, n_workers=1)
    assert np.array_equal(sim.resets(2, 5.0), sim.resets(2, 20.0)[sim.resets(2, 20.0) <= 5.0])
    t = np.linspace(0, 10, 101)
    p1, p2 = sim.path(2, 0.0, t), sim.path(2, 3.0, t)
    r = sim.resets(2, 10.0)
    if r.size:
        assert np.allclose(p1[t >= r[0]], p2[t >= r[0]])      # gleiche Resets → verschmolzen


def test_modulated_ensemble_matches_exact():
    g = g_mod()
    x = ModulatedPDMPSimulator(g, seed=6, n_workers=1).ensemble_paths(0.0, [40.0], 4000)[:, 0]
    assert stats.kstest(x, lambda a: 1 - stationary_survival_modulated(g, a)).pvalue > 1e-3


def test_local_index():
    from dcflow.analysis import spectra as sp
    pt = np.array([0.5, 5.0, 50.0])
    assert np.allclose(sp.local_index(lambda p: p ** -5.42, pt), 4.42, atol=1e-6)
    # affine Form in p_T: r_loc = (r + 1) p/(p + c) − 1 → r weit jenseits des Knies
    r, c = 4.4, 2.0
    f = lambda p: (1 + p / c) ** (-(r + 1))
    assert np.allclose(sp.local_index(f, pt), (r + 1) * pt / (pt + c) - 1, atol=1e-6)
    assert sp.local_index(f, np.array([1e6]))[0] == pytest.approx(r, abs=1e-4)


def test_environment_fraction():
    g = g_mod(2.0)
    sim = ModulatedPDMPSimulator(g, seed=7, n_workers=1)
    t = np.linspace(0, 2000, 200_001)
    frac = np.mean(sim.environment_path(0, t) == 0)
    assert frac == pytest.approx(g.pi[0], abs=0.03)
