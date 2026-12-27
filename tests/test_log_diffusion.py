import numpy as np
import pytest
from scipy.integrate import quad

from dcflow.analysis import ergodicity as erg
from dcflow.analysis.observables import wasserstein1_direct
from dcflow.model import generators as g0
from dcflow.model import log_diffusion as ld
from dcflow.model.measures import DiracMeasure
from dcflow.solvers.schroedinger import SchroedingerSolver
from dcflow.solvers.trajectories import LogDiffusionSimulator, PDMPSimulator

G = ld.LogDiffusionResetGenerator(k=1.0, lam=0.5, alpha0=1.0, D=0.1)


def dirac(a):
    return DiracMeasure(np.array([a]), np.array([1.0]))


def quad_both_sides(f, g):
    """∫ f(x) p∞(x) dx, split at the kink x0."""
    h = lambda x: f(x) * float(ld.stationary_log_density_ld(g, x))
    opts = dict(epsabs=1e-12, epsrel=1e-11, limit=200)
    return quad(h, -np.inf, g.x0, **opts)[0] + quad(h, g.x0, np.inf, **opts)[0]


# -- WP 0 / WP 1: formulas -----------------------------------------------------

@pytest.mark.parametrize("sign,alpha0,lam", [(-1, 1.0, 0.5), (-1, 2.0, 0.8), (1, 1.5, 3.0)])
def test_moments_match_quadrature(sign, alpha0, lam):
    g = ld.LogDiffusionResetGenerator(1.0, lam, alpha0, 0.1, sign)
    assert quad_both_sides(lambda x: 1.0, g) == pytest.approx(1.0, rel=1e-6)
    mean = ld.stationary_log_mean_ld(g)
    assert quad_both_sides(lambda x: x, g) == pytest.approx(mean, rel=1e-6)
    assert quad_both_sides(lambda x: (x - mean) ** 2, g) == pytest.approx(
        ld.stationary_log_variance_ld(g), rel=1e-6)
    for q in (-0.2, 0.5, 1.0, 2.0):
        # in a single exponential, otherwise e^{qx} overflows for large x
        c = g.reset_rate / g.R * g.reset_point ** q
        val = c * (quad(lambda y: np.exp(-(g.r_plus + q) * y), 0, np.inf)[0]
                   + quad(lambda y: np.exp((g.r_minus + q) * y), 0, np.inf)[0])
        assert val == pytest.approx(ld.stationary_moment_ld(g, q), rel=1e-6)


def test_plan_numbers():
    assert G.R == pytest.approx(1.0954, abs=1e-4)
    assert G.r_plus == pytest.approx(0.4772, abs=1e-4)
    assert G.r_minus == pytest.approx(-10.4772, abs=1e-4)
    assert 1 - float(ld.stationary_cdf_ld(G, 1.0)) == pytest.approx(0.0436, abs=1e-4)
    assert ld.stationary_mean_ld(G) == pytest.approx(0.3571, abs=1e-4)
    assert ld.stationary_variance_ld(G) == pytest.approx(0.1105, abs=1e-4)
    assert ld.integrated_autocorrelation_time_ld(G) == pytest.approx(1 / 1.4)
    assert ld.relaxation_rates_ld(G)["psi"] == pytest.approx(3.0)


def test_infinite_moments_raise():
    heavy = ld.LogDiffusionResetGenerator(1.0, 0.5, 1.0, 1.0)      # 4D > λ+2k, D < λ+k
    assert ld.stationary_mean_ld(heavy) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        ld.stationary_variance_ld(heavy)
    with pytest.raises(ValueError):
        ld.integrated_autocorrelation_time_ld(heavy)
    with pytest.raises(ValueError):
        ld.stationary_mean_ld(ld.LogDiffusionResetGenerator(1.0, 0.5, 1.0, 2.0))


def test_small_D_recovers_pdmp():
    g = ld.LogDiffusionResetGenerator(1.0, 0.5, 1.0, 1e-4)
    ref = g0.DriftResetGenerator(1.0, 0.5, 1.0)
    for p in (1.0, 2.0):
        assert ld.stationary_moment_ld(g, p) == pytest.approx(g0.stationary_moment(ref, p), rel=1e-3)
    a = np.array([0.1, 0.4, 0.8])
    assert np.allclose(ld.stationary_cdf_ld(g, a), g0.stationary_cdf(ref, a), atol=1e-3)
    assert np.allclose(ld.stationary_density_ld(g, a), g0.stationary_density(ref, a), rtol=1e-3)
    assert ld.integrated_autocorrelation_time_ld(g) == pytest.approx(
        g0.integrated_autocorrelation_time(ref), rel=1e-3)


def test_w1_zero_diffusion_closed_form_and_limit():
    # against direct quadrature of |F_D − F_0| in x
    f0 = lambda x: np.exp(0.5 * min(x, 0.0))
    diff = lambda x: abs(float(ld.stationary_log_cdf_ld(G, x)) - f0(x))
    num = quad(diff, -60, 0, limit=400, epsabs=1e-10)[0] + quad(diff, 0, 10, epsabs=1e-12)[0]
    assert ld.w1_to_zero_diffusion(G) == pytest.approx(num, rel=1e-6)
    ratio = []
    for D in (0.2, 0.1, 0.05, 0.025, 1e-4):
        g = ld.LogDiffusionResetGenerator(1.0, 0.5, 1.0, D)
        ratio.append(ld.w1_to_zero_diffusion(g) / (2 * D / np.e))
    err = np.abs(np.array(ratio) - 1)
    assert np.all(np.diff(err) < 0) and err[-1] < 1e-3


def test_fermi_second_order_exponent():
    """μ = 3D (momentum diffusion): n = 1 + s₊ = −1/2 + √(9/4 + γ/D)."""
    D, lam = 0.1, 0.5
    g = ld.LogDiffusionResetGenerator(3 * D, lam, 1.0, D, sign=1)
    assert 1 - g.r_minus == pytest.approx(-0.5 + np.sqrt(2.25 + lam / D))


def test_potential_oscillator():
    x, kappa, D = np.linspace(-2, 2, 5), 1.3, 0.2
    V = ld.schroedinger_potential(x, D, lambda y: -kappa * y, 0.5, -kappa)
    assert np.allclose(V, kappa ** 2 * x ** 2 / (4 * D) - kappa / 2 + 0.5)


# -- WP 2: simulation -----------------------------------------------------------

def test_simulator_parallel_and_shared_resets():
    t = np.linspace(0, 10, 11)
    a = LogDiffusionSimulator(G, seed=7, n_workers=1)
    b = LogDiffusionSimulator(G, seed=7, n_workers=2)
    assert np.array_equal(a.ensemble_paths(1.0, t, 12), b.ensemble_paths(1.0, t, 12))
    assert np.array_equal(a.resets(3, 50.0), PDMPSimulator(G, seed=7).resets(3, 50.0))


def test_simulator_prefix_stable_and_small_noise_limit():
    t = np.linspace(0, 20, 201)
    s = LogDiffusionSimulator(G, seed=7)
    assert np.array_equal(s.path(2, 0.4, t)[:101], s.path(2, 0.4, t[:101]))
    g = ld.LogDiffusionResetGenerator(1.0, 0.5, 1.0, 1e-12)
    ref = PDMPSimulator(g0.DriftResetGenerator(1.0, 0.5, 1.0), seed=7)
    assert np.allclose(LogDiffusionSimulator(g, seed=7).path(2, 0.4, t), ref.path(2, 0.4, t),
                       rtol=1e-4)


@pytest.mark.parametrize("times", [[0.0, 2.0], [0.0, 0.3, 0.9, 1.1, 2.0]])
def test_simulator_means(times):
    """Exact in distribution, independent of the grid."""
    X = LogDiffusionSimulator(G, seed=7, n_workers=1).ensemble_log_paths(0.5, times, 4000)[:, -1]
    m, se = erg.ensemble_mean(np.exp(X))
    assert abs(m - ld.mean_at_ld(G, 0.5, 2.0)) < 4 * se
    m, se = erg.ensemble_mean(X)
    xm = ld.stationary_log_mean_ld(G)
    assert abs(m - (xm + (np.log(0.5) - xm) * np.exp(-1.0))) < 4 * se


def test_simulator_coupling():
    s = LogDiffusionSimulator(G, seed=7, n_workers=1)
    t = np.array([0.0, 1.0, 3.0])
    a, b = s.ensemble_paths(1.0, t, 4000), s.ensemble_paths(0.1, t, 4000)
    p, d, se = erg.coupling_statistics(a, b)
    assert np.all(np.abs(p - np.exp(-0.5 * t)) < 0.04)
    assert np.all(np.abs(d - ld.coupling_distance_ld(G, 1.0, 0.1, t))[1:] < 4 * se[1:])


def test_time_integral_trapezoid():
    s = LogDiffusionSimulator(G, seed=7)
    t = 0.01 * np.arange(1001)
    for p, f in ((1.0, np.exp), (None, lambda x: x)):
        I = s.time_integral(0, 0.4, [5.0, 10.0], p=p)
        assert I[-1] == pytest.approx(np.trapezoid(f(s.log_path(0, 0.4, t)), t))
    with pytest.raises(ValueError):
        s.time_integral(0, 0.4, [0.005])


# -- WP 3: solver ----------------------------------------------------------------

def _errors(make, exact):
    return [np.abs(make(h).spectrum(exact.size) / exact - 1) for h in (0.02, 0.01)]


def test_box_spectrum_second_order():
    exact = 3.0 + 0.1 * (np.arange(1, 5) * np.pi / 10) ** 2
    e1, e2 = _errors(lambda h: SchroedingerSolver(0.1, -1.0, 0.5, L1=6, L2=4, h=h), exact)
    assert np.allclose(np.log2(e1 / e2), 2.0, atol=0.05)


def test_oscillator_spectrum_second_order():
    exact = 0.5 + np.arange(5.0)
    e1, e2 = _errors(lambda h: SchroedingerSolver(0.1, lambda x: -x, 0.5, L1=4, L2=4, h=h), exact)
    assert e2[0] < 1e-8                  # E_0 = λ exactly because of mass conservation
    assert np.allclose(np.log2(e1[1:] / e2[1:]), 2.0, atol=0.05)


def test_solver_diagonal_is_consistent_with_potential():
    s = SchroedingerSolver(0.1, lambda x: -x, 0.5, L1=2, L2=2, h=0.005)
    V = ld.schroedinger_potential(s.x, 0.1, lambda x: -x, 0.5, -1.0)
    assert np.allclose(s.diag - 2 * s.D / s.h ** 2, V, atol=1e-2)


def test_solver_mass_stationary_and_boundary():
    s = SchroedingerSolver.from_generator(G, h=0.02)
    W = s.evolve_weights(s.weights(dirac(1.0)), [1.0, 10.0])
    assert np.allclose(W.sum(axis=1), 1.0, atol=1e-5)
    inf = s.stationary()
    assert abs(inf.mass - 1) < 1e-5
    assert inf.integrate(lambda a: a) == pytest.approx(ld.stationary_mean_ld(G), rel=2e-3)
    # boundary loss: in the small box the mass on the left is missing, ~e^{−r₊ L1}
    small = SchroedingerSolver.from_generator(G, L1=5.0, h=0.02).stationary().mass
    assert 0.01 < 1 - small < 0.3


def test_solver_stationary_density_second_order():
    err = []
    for h in (0.04, 0.02):
        s = SchroedingerSolver.from_generator(G, h=h)
        err.append(np.abs(s.stationary_weights / h - ld.stationary_log_density_ld(G, s.x)).max())
    assert 1.7 < np.log2(err[0] / err[1]) < 2.3


def test_p_form_and_psi_form_agree():
    s = SchroedingerSolver.from_generator(G, L1=6.0, L2=3.0, h=0.02)
    d = s.weights(dirac(1.0)) - s.weights(dirac(np.exp(-1.0)))
    t = [0.5, 1.5]
    p = s.evolve_homogeneous(d, t) / s.h
    psi = s.evolve_psi(d, t)
    near = np.abs(s.x) < 2
    assert np.allclose(p[:, near], (psi * np.exp(s.Phi))[:, near], atol=1e-8)
    assert np.allclose(s.psi_norm(psi), ld.psi_distance_ld(G, 1.0, np.exp(-1.0), t), rtol=1e-2)


def test_distances_match_exact():
    s = SchroedingerSolver.from_generator(G, h=0.02)
    a, b, t = 1.0, float(np.exp(-1.0)), 2.0
    mu, nu = s.evolve(dirac(a), t), s.evolve(dirac(b), t)
    assert np.abs(mu.w - nu.w).sum() == pytest.approx(ld.total_variation_ld(G, a, b, t), rel=5e-3)
    assert wasserstein1_direct(mu, nu) == pytest.approx(
        ld.coupling_distance_ld(G, a, b, t), rel=5e-3)
    assert wasserstein1_direct(mu, nu, np.log) == pytest.approx(
        ld.coupling_distance_ld(G, a, b, t, log=True), rel=5e-3)


def test_solver_guards():
    with pytest.raises(ValueError):                                   # grid too coarse
        SchroedingerSolver(0.001, -1.0, 0.5, h=0.02)
    with pytest.raises(ValueError):                                   # source with γ(x)
        SchroedingerSolver(0.1, -1.0, lambda x: 0.5 + 0 * x, h=0.1).stationary()
    s = SchroedingerSolver.from_generator(G, L1=70.0, h=0.1)
    with pytest.raises(ValueError):                                   # max|Φ| > 300
        s.evolve_psi(np.ones(s.x.size), [1.0])
    with pytest.raises(ValueError):                                   # atom at 0
        s.weights(dirac(0.0))
