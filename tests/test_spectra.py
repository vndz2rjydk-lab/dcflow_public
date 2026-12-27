import numpy as np
import pytest
from scipy import stats

from dcflow.model.generators import DriftResetGenerator, stationary_cdf, stationary_moment
from dcflow.solvers.trajectories import PDMPSimulator
from dcflow.analysis import spectra as sp

R = 1.7          # λ/k
P0 = 2.0


def pareto_sample(n, r=R, p0=P0, seed=0):
    rng = np.random.default_rng(seed)
    return p0 * rng.uniform(size=n) ** (-1.0 / r)


def test_hill_recovers_index():
    r, se, n = sp.hill_estimate(pareto_sample(20_000), P0)
    assert n == 20_000
    assert abs(r - R) < 4 * se
    assert se == pytest.approx(R / np.sqrt(n), rel=0.05)


def test_hill_ignores_values_below_threshold():
    p = np.concatenate([pareto_sample(5000), np.full(3000, 0.5 * P0)])
    r, _, n = sp.hill_estimate(p, P0)
    assert n == 5000
    r_plot, _, _ = sp.hill_plot(p, [P0, 2 * P0])
    assert r_plot[0] == r


def test_moments_match_model_references():
    """E[α^q] = r/(r+q) is the same as stationary_moment of the sign = −1 model with α0 = 1."""
    g = DriftResetGenerator(k=1.0, lam=R, alpha0=1.0, sign=-1)
    alpha = P0 / pareto_sample(50_000, seed=1)
    z, m, ref = sp.moment_zscores(alpha, R, orders=(1, 2, 3))
    assert np.allclose(ref, [stationary_moment(g, q) for q in (1, 2, 3)])
    assert np.all(np.abs(z) < 4)


def test_gof_accepts_pareto_and_rejects_lognormal():
    ok = sp.pareto_gof(pareto_sample(3000, seed=2), P0, n_boot=100)
    assert min(ok["p_ks"], ok["p_ad"], ok["p_moment"]) > 0.001
    rng = np.random.default_rng(3)
    bad = P0 * np.exp(np.abs(rng.normal(0.0, 1.0, 3000)))
    res = sp.pareto_gof(bad, P0, n_boot=100)
    assert res["p_ad"] < 0.02


def test_pdmp_plus_ensemble_is_pareto():
    """sign = +1, Dirac start at p0: after a long time p_t is Pareto, p0/p_t follows F∞(a) = a^{λ/k}."""
    k, lam = 1.0, R
    sim = PDMPSimulator(DriftResetGenerator(k=k, lam=lam, alpha0=P0, sign=+1), seed=5, n_workers=1)
    T = 40.0 / lam
    p = sim.ensemble_paths(P0, [T], 4000)[:, 0]
    r, se, _ = sp.hill_estimate(p, P0)
    assert abs(r - lam / k) < 4 * se
    g = DriftResetGenerator(k=k, lam=lam, alpha0=1.0, sign=-1)
    assert stats.kstest(P0 / p, lambda a: stationary_cdf(g, a)).pvalue > 0.001


def exact_bins(shape, theta, edges, A=3.0):
    lo, hi = edges[:-1], edges[1:]
    return lo, hi, A * shape(lo, hi, theta)


def test_binned_pareto_fit_exact():
    lo, hi, y = exact_bins(sp.pareto_shape, (2.3,), np.geomspace(3, 20, 15))
    cov = sp.spectrum_covariance(0.02 * y, 0.03 * y)
    f = sp.fit_binned(lo, hi, y, cov, sp.pareto_shape, [1.0], [(0.05, 20)])
    assert f["theta"][0] == pytest.approx(2.3, rel=1e-4)
    assert f["A"] == pytest.approx(3.0, rel=1e-3)
    assert f["chi2"] < 1e-6 and f["ndf"] == 12
    assert 0 < f["theta_err"][0] < 0.5


def test_multistart_keeps_lowest_chi2():
    lo, hi, y = exact_bins(sp.pareto_shape, (4.4,), np.geomspace(3, 20, 15))
    rel = 0.08 * y
    cov = sp.spectrum_covariance(0.01 * y, rel, syst_corr=0.9)
    f = sp.fit_binned(lo, hi, y, cov, sp.pareto_shape, [2.0], [(0.05, 30)],
                      starts=[[1.0], [3.0], [4.5], [6.0]])
    assert f["theta"][0] == pytest.approx(4.4, rel=1e-3) and f["chi2"] < 1e-6


def test_power_law_onset():
    # passes permanently from 3 on; the accidental pass at 1.5 does not count
    pmin = [1.0, 1.5, 2.0, 3.0, 4.0, 5.0]
    p = [0.0, 0.2, 0.01, 0.3, 0.6, 0.9]
    assert sp.power_law_onset(pmin, p) == 3.0
    assert sp.power_law_onset(pmin[::-1], p[::-1]) == 3.0      # order does not matter
    assert sp.power_law_onset(pmin, [0.5] * 6) == 1.0
    assert np.isnan(sp.power_law_onset(pmin, [0.5] * 5 + [0.01]))
    assert np.isnan(sp.power_law_onset(pmin, [0.5] * 5 + [np.nan]))


def test_truncated_pareto_reduces_to_pareto():
    lo, hi = np.array([1.0, 2.0]), np.array([2.0, 4.0])
    assert np.allclose(sp.truncated_pareto_shape(lo, hi, (1.5, np.log(1e6))),
                       sp.pareto_shape(lo, hi, (1.5,)), rtol=1e-6)
    assert sp.truncated_pareto_shape(lo, hi, (1.5, np.log(1.5)))[1] == 0.0


def test_binned_tsallis_fit_and_pareto_rejection():
    edges = np.concatenate([np.arange(0.3, 3.0, 0.2), np.geomspace(3.0, 15.0, 8)])
    lo, hi, y = exact_bins(sp.tsallis_shape, (7.0, 0.18), edges)
    cov = sp.spectrum_covariance(0.01 * y, 0.05 * y)
    f = sp.fit_binned(lo, hi, y, cov, sp.tsallis_shape, [10.0, 0.25], [(2.1, 100), (0.01, 2)])
    assert np.allclose(f["theta"], [7.0, 0.18], rtol=1e-3)
    g = sp.fit_binned(lo, hi, y, cov, sp.pareto_shape, [2.0], [(0.05, 20)])
    assert g["p_value"] < 1e-6 and g["aic"] > f["aic"]


def test_covariance_limits():
    st, sy = np.array([1.0, 2.0]), np.array([3.0, 4.0])
    assert np.allclose(sp.spectrum_covariance(st, sy), np.diag([10.0, 20.0]))
    assert np.allclose(sp.spectrum_covariance(st, sy, 1.0), np.diag([1.0, 4.0]) + np.outer(sy, sy))


def test_load_hepdata_table(tmp_path):
    pytest.importorskip("yaml")
    text = """
independent_variables:
- header: {name: '$p_{\\rm T}$', units: GEV}
  values:
  - {low: 1.0, high: 2.0}
  - {low: 2.0, high: 4.0}
  - {low: 4.0, high: 6.0}
dependent_variables:
- header: {name: '$\\frac{d^2N}{dp_{T}dy}$'}
  qualifiers:
  - {name: PARTICLE, value: 'P+PBAR'}
  - {name: SQRT(S), units: GEV, value: '13000'}
  values:
  - value: 10.0
    errors:
    - {symerror: 0.3, label: stat}
    - {symerror: '5%', label: 'sys,uncorr'}
    - {asymerror: {plus: 0.6, minus: -0.2}, label: 'sys,norm'}
  - value: 2.0
    errors:
    - {symerror: 0.1, label: stat}
  - value: '-'
"""
    path = tmp_path / "table.yaml"
    path.write_text(text, encoding="utf-8")
    t = sp.load_hepdata_table(path)
    assert np.array_equal(t["lo"], [1.0, 2.0, 4.0]) and np.array_equal(t["hi"], [2.0, 4.0, 6.0])
    c = t["columns"][0]
    assert c["qualifiers"]["PARTICLE"] == "P+PBAR"
    assert c["y"][0] == 10.0 and np.isnan(c["y"][2])
    assert c["stat"][0] == pytest.approx(0.3)
    assert c["syst"][0] == pytest.approx(np.hypot(0.5, 0.4))
    assert c["syst"][1] == 0.0
    assert c["errors"]["sys,norm"][0] == pytest.approx(0.4)
    only = sp.load_hepdata_table(path, syst_labels=["sys,uncorr"])["columns"][0]
    assert only["syst"][0] == pytest.approx(0.5) and only["stat"][0] == pytest.approx(0.3)
