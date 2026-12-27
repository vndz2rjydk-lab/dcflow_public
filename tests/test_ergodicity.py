import numpy as np

from dcflow.model.generators import (
    DriftResetGenerator, stationary_mean, stationary_variance, stationary_cdf,
    integrated_autocorrelation_time,
)
from dcflow.model.measures import DiracMeasure
from dcflow.solvers.trajectories import PDMPSimulator
from dcflow.analysis import ergodicity as erg

G = DriftResetGenerator(k=1.0, lam=0.5, alpha0=1.0, sign=-1)


def sim(**kw):
    return PDMPSimulator(G, seed=7, n_workers=1, **kw)


def test_resets_prefix_stable_and_reproducible():
    s = sim()
    r_long = s.resets(3, 5000.0)
    r_short = s.resets(3, 100.0)
    assert np.array_equal(r_long[: r_short.size], r_short)
    assert np.array_equal(PDMPSimulator(G, seed=7).resets(3, 100.0), r_short)
    assert not np.array_equal(s.resets(4, 100.0)[:5], r_short[:5])


def test_path_without_reset_is_pure_flow():
    s = sim()
    r0 = s.resets(0, 1e6)[0]
    t = np.linspace(0.0, 0.9 * r0, 5)
    assert np.allclose(s.path(0, 0.4, t), 0.4 * np.exp(-t))


def test_parallel_equals_serial():
    t = np.linspace(0, 10, 11)
    a = PDMPSimulator(G, seed=7, n_workers=1).ensemble_paths(1.0, t, 12)
    b = PDMPSimulator(G, seed=7, n_workers=2).ensemble_paths(1.0, t, 12)
    assert np.array_equal(a, b)


def test_time_integral_matches_quadrature_of_path():
    s = sim()
    t = np.linspace(0.0, 50.0, 500_001)
    x = s.path(0, 0.4, t)
    I_num = np.trapezoid(x, t)
    I_ex = s.time_integral(0, 0.4, np.array([25.0, 50.0]))
    assert abs(I_ex[-1] - I_num) < 5e-3   # trapezoidal error at the jumps
    assert I_ex[0] < I_ex[1]


def test_ensemble_mean_matches_stationary():
    """Criterion 1."""
    E = sim().ensemble_paths(1.0, np.array([0.0, 30.0]), 4000)
    m, se = erg.ensemble_mean(E[:, -1])
    assert abs(m - stationary_mean(G)) < 4 * se


def test_birkhoff_matches_ensemble():
    """Criterion 3: time average ≈ stationary mean."""
    T = np.array([2000.0])
    A = erg.birkhoff_average(sim().ensemble_time_integrals(1.0, T, 16), T)[:, 0]
    m, se = erg.ensemble_mean(A)
    assert abs(m - stationary_mean(G)) < 4 * se
    sd_theo = np.sqrt(2 * integrated_autocorrelation_time(G) * stationary_variance(G) / T[0])
    assert 0.5 < A.std(ddof=1) / sd_theo < 2.0


def test_autocorrelation_time():
    """Criterion 4: τ_int ≈ 1/(λ+k)."""
    dt = 0.02
    t = np.arange(0.0, 2000.0, dt)
    P = sim().ensemble_paths(1.0, t, 4)[:, t >= 20]
    acf = erg.autocorrelation(P, 400, mean=stationary_mean(G))
    tau = erg.integrated_autocorrelation_time(acf, dt)
    assert abs(tau - integrated_autocorrelation_time(G)) < 0.1


def test_w1_to_cdf_exact_cases():
    cdf = lambda a: stationary_cdf(G, a)
    # point mass at α0: W1 = ∫_0^1 F(a) da = 1/(1+λ/k)
    w = erg.w1_to_cdf(DiracMeasure(np.array([1.0]), np.array([1.0])), cdf, 0.0, 1.0)
    assert abs(w - 1.0 / (1.0 + 0.5)) < 1e-10
    # uniform distribution against itself ≈ 0
    u = np.linspace(0, 1, 100_001)
    w = erg.w1_to_cdf(DiracMeasure(u, np.full(u.size, 1 / u.size)), lambda a: a, 0.0, 1.0)
    assert w < 1e-4


def test_coupling_coalesces_at_first_reset():
    t = np.linspace(0, 10, 51)
    s = sim()
    a = s.ensemble_paths(1.0, t, 4000)
    b = s.ensemble_paths(0.1, t, 4000)
    p, d, _ = erg.coupling_statistics(a, b)
    assert np.all(np.abs(p - np.exp(-0.5 * t)) < 0.05)
