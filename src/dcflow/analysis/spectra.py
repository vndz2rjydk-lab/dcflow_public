"""Ensemble comparison with measured momentum spectra (validation, ensemble instead of time average).

The stationary measure of the sign = +1 variant (multiplicative process with reset) is the
Pareto distribution P(p > a) = (a/p0)^(−r) for a ≥ p0, r = λ/k. With α = p0/p this
becomes the sign = −1 model with α0 = 1: F∞(a) = a^r on (0, 1], E∞[α^q] = r/(r + q).
The exact references are therefore in model/generators.py; here they are only used as
numbers (analysis/ knows neither generators nor solvers).

Two kinds of data:

- unbinned samples (individual tracks): Hill estimator (MLE), moment test,
  KS/Anderson-Darling with parametric bootstrap (Lilliefors-like, r re-estimated).
- binned, corrected spectra (HEPData): χ² with covariance, normalization profiled
  analytically; shapes Pareto, Pareto with cutoff (finite time) and Tsallis.
"""
import numpy as np
from scipy import optimize, stats

M_PROTON = 0.938272  # GeV


# -- Unbinned samples --------------------------------------------------------------

def hill_estimate(p, p0: float):
    """MLE of the Pareto index r = λ/k from all p ≥ p0 (Hill estimator, unbiased).

    With S = Σ ln(p_i/p0) ~ Gamma(n, 1/r), (n − 1)/S is unbiased with
    standard deviation r/sqrt(n − 2).

    Parameters
    ----------
    p : array_like
        Sample (e.g. p_T in GeV).
    p0 : float
        Threshold; only p ≥ p0 are used.

    Returns
    -------
    r : float
        Estimate of λ/k.
    se : float
        Standard error.
    n : int
        Number of values above the threshold.
    """
    x = np.asarray(p, dtype=float)
    x = x[x >= p0]
    n = x.size
    if n < 3:
        raise ValueError("at least 3 values above p0 required")
    s = np.log(x / p0).sum()
    r = (n - 1) / s
    return float(r), float(r / np.sqrt(n - 2)), int(n)


def hill_plot(p, thresholds):
    """Hill estimator for every threshold; if r drifts with p0, the spectrum is not a pure power law.

    Returns
    -------
    r, se, n : np.ndarray
        Estimates, standard errors and sample sizes per threshold
        (NaN if fewer than 3 values remain).
    """
    th = np.asarray(thresholds, dtype=float)
    r, se, n = np.full(th.size, np.nan), np.full(th.size, np.nan), np.zeros(th.size, int)
    for j, t in enumerate(th):
        try:
            r[j], se[j], n[j] = hill_estimate(p, t)
        except ValueError:
            pass
    return r, se, n


def moment_zscores(alpha, r: float, orders=(1, 2, 3, 4)):
    """z-scores (sample moment − r/(r+q)) / standard error for E[α^q], α = p0/p ∈ (0, 1].

    One parameter predicts all moments; a Pareto ensemble must pass all of them with
    the same r. If r is estimated from the same sample, the z-scores are
    not standard normal; calibrated p-values are provided by `pareto_gof`.

    Returns
    -------
    z, m, ref : np.ndarray
        z-scores, sample moments and reference values per order.
    """
    a = np.asarray(alpha, dtype=float)
    q = np.asarray(orders, dtype=float)
    aq = a[None, :] ** q[:, None]
    m = aq.mean(axis=1)
    se = aq.std(axis=1, ddof=1) / np.sqrt(a.size)
    ref = r / (r + q)
    return (m - ref) / se, m, ref


def _ks_ad_uniform(u):
    """KS and Anderson-Darling statistics of u against Uniform(0, 1)."""
    u = np.sort(np.clip(u, 1e-300, 1 - 1e-16))
    n = u.size
    i = np.arange(1, n + 1)
    ks = max(np.max(i / n - u), np.max(u - (i - 1) / n))
    ad = -n - np.mean((2 * i - 1) * (np.log(u) + np.log1p(-u[::-1])))
    return float(ks), float(ad)


def _gof_stats(alpha, orders):
    n = alpha.size
    r = (n - 1) / np.sum(-np.log(alpha))
    ks, ad = _ks_ad_uniform(alpha ** r)        # F∞(α) = α^r ~ Uniform(0, 1)
    z, _, _ = moment_zscores(alpha, r, orders)
    return r, ks, ad, float(np.sum(z ** 2))


def pareto_gof(p, p0: float, n_boot: int = 200, orders=(1, 2, 3, 4), seed: int = 0) -> dict:
    """Goodness-of-fit test of the Pareto hypothesis (= μ∞ of the model) for all p ≥ p0.

    Statistics: KS and Anderson-Darling of F∞(α) = α^r against Uniform(0, 1), and
    Σ z_q² of the moment test. p-values by parametric bootstrap: samples
    α* = U^(1/r̂) of the same size, with r re-estimated each time (accounts for
    r coming from the data).

    Parameters
    ----------
    p : array_like
        Sample.
    p0 : float
        Threshold; α = p0/p for p ≥ p0.
    n_boot : int, default 200
        Number of bootstrap samples.
    orders : tuple, default (1, 2, 3, 4)
        Orders q of the moment test.
    seed : int, default 0
        Seed of the bootstrap.

    Returns
    -------
    dict
        r, se, n, ks, ad, moment_chi2, p_ks, p_ad, p_moment, z (moments).
    """
    x = np.asarray(p, dtype=float)
    alpha = p0 / x[x >= p0]
    r_hat, se, n = hill_estimate(x, p0)
    _, ks, ad, mc = _gof_stats(alpha, orders)
    z, _, _ = moment_zscores(alpha, r_hat, orders)
    rng = np.random.default_rng(seed)
    exceed = np.zeros(3)
    for _ in range(n_boot):
        a_star = rng.uniform(size=n) ** (1.0 / r_hat)
        a_star = np.maximum(a_star, np.finfo(float).tiny)
        _, ks_b, ad_b, mc_b = _gof_stats(a_star, orders)
        exceed += np.array([ks_b >= ks, ad_b >= ad, mc_b >= mc])
    p_ks, p_ad, p_mom = (1 + exceed) / (n_boot + 1)
    return dict(r=r_hat, se=se, n=n, ks=ks, ad=ad, moment_chi2=mc,
                p_ks=float(p_ks), p_ad=float(p_ad), p_moment=float(p_mom), z=z)


# -- Binned spectra ------------------------------------------------------------------

def pareto_shape(lo, hi, params):
    """Bin average of p^(−r−1) up to a factor: (lo^(−r) − hi^(−r)) / (hi − lo)."""
    (r,) = params
    return (lo ** (-r) - hi ** (-r)) / (hi - lo)


def truncated_pareto_shape(lo, hi, params):
    """Like `pareto_shape`, but cut off at p_max = p0 e^(kt) (μ_t for a Dirac start).

    params = (r, ln p_max). Bins above p_max give 0.
    """
    r, log_pmax = params
    top = np.minimum(hi, np.exp(log_pmax))
    val = (lo ** (-r) - top ** (-r)) / (hi - lo)
    return np.where(top > lo, val, 0.0)


_GL_X, _GL_W = np.polynomial.legendre.leggauss(8)


def tsallis_shape(lo, hi, params, mass: float = M_PROTON):
    """Bin average of the Tsallis/Lévy form dN/dp_T ∝ p_T [1 + (m_T − m)/(n C)]^(−n).

    params = (n, C) with C in GeV; 8-point Gauss-Legendre per bin.
    """
    n, C = params
    mid, half = 0.5 * (hi + lo), 0.5 * (hi - lo)
    pt = mid[:, None] + half[:, None] * _GL_X[None, :]
    mt = np.sqrt(pt ** 2 + mass ** 2)
    f = pt * (1.0 + (mt - mass) / (n * C)) ** (-n)
    return 0.5 * (f @ _GL_W)


def spectrum_covariance(stat, syst, syst_corr: float = 0.0) -> np.ndarray:
    """C = diag(stat²) + (1 − ρ) diag(syst²) + ρ syst systᵀ.

    HEPData usually gives no correlations; ρ = 0 (uncorrelated) and ρ close to 1
    (fully correlated) bracket the truth.
    """
    stat, syst = np.asarray(stat, float), np.asarray(syst, float)
    return (np.diag(stat ** 2) + (1 - syst_corr) * np.diag(syst ** 2)
            + syst_corr * np.outer(syst, syst))


def fit_binned(lo, hi, y, cov, shape, x0, bounds, starts=None) -> dict:
    """χ² fit y ≈ A·shape(lo, hi, θ) with covariance; A is profiled analytically.

    Parameters
    ----------
    lo, hi, y : array_like
        Bin edges and measured bin averages (dN/dp_T up to normalization).
    cov : np.ndarray
        Covariance matrix of y.
    shape : callable
        shape(lo, hi, θ) → bin averages up to a factor.
    x0, bounds : sequence
        Starting value and bounds of the shape parameters θ.
    starts : sequence of sequence, optional
        Further starting values. The result with the smallest χ² is taken. Needed for
        strongly correlated errors: there χ² has secondary minima (e.g. a flat shape with
        small normalization, cf. Peelle's Pertinent Puzzle).

    Returns
    -------
    dict
        theta, theta_err (from the curvature of χ², Cov = 2 H⁻¹), A, chi2, ndf, p_value,
        aic, model (bin averages), pulls (y − model)/σ.
    """
    lo, hi, y = (np.asarray(v, dtype=float) for v in (lo, hi, y))
    Ci = np.linalg.inv(cov)

    def profile(theta):
        g = shape(lo, hi, theta)
        den = g @ Ci @ g
        if not np.all(np.isfinite(g)) or den <= 0:
            return np.inf, 0.0
        A = (g @ Ci @ y) / den
        d = y - A * g
        return float(d @ Ci @ d), A

    res = None
    for s in [x0] + list(starts or []):
        r_s = optimize.minimize(lambda t: profile(t)[0], s, method="Nelder-Mead",
                                bounds=bounds, options=dict(xatol=1e-8, fatol=1e-10,
                                                            maxiter=20_000))
        if res is None or r_s.fun < res.fun:
            res = r_s
    chi2, A = profile(res.x)
    k = len(x0) + 1
    ndf = y.size - k
    model = A * shape(lo, hi, res.x)
    err = _hessian_errors(lambda t: profile(t)[0], np.asarray(res.x, dtype=float))
    return dict(theta=np.asarray(res.x), theta_err=err, A=float(A), chi2=chi2, ndf=int(ndf),
                p_value=float(stats.chi2.sf(chi2, ndf)) if ndf > 0 else np.nan,
                aic=chi2 + 2 * k, model=model,
                pulls=(y - model) / np.sqrt(np.diag(cov)))


def local_index(density, pt, h: float = 1e-3):
    """Local Pareto index r_loc(p_T) = −d ln(dN/dp_T)/d ln p_T − 1.

    For a pure power law dN/dp_T ∝ p_T^(−(r+1)), r_loc = r everywhere; so
    r_loc is directly comparable with λ/k from the Pareto fit, even if the knee of a shape
    lies beyond the data and its asymptotic index is not determined.

    Parameters
    ----------
    density : callable
        dN/dp_T up to a factor, vectorized in p_T.
    pt : array_like
        Points p_T > 0.
    h : float, default 1e-3
        Step size of the central difference in ln p_T.

    Returns
    -------
    np.ndarray
        r_loc at the points `pt`.
    """
    pt = np.asarray(pt, dtype=float)
    up, dn = density(pt * np.exp(h)), density(pt * np.exp(-h))
    return -(np.log(up) - np.log(dn)) / (2 * h) - 1.0


def power_law_onset(pmin, p_values, level: float = 0.05) -> float:
    """Onset of the power law: smallest threshold from which the Pareto fit passes.

    Sought is the smallest threshold p_T,min for which the Pareto fit on [p_T,min, ∞)
    and on all larger thresholds reaches the p-value `level` (stable passing,
    not just a single, accidentally good result).

    Parameters
    ----------
    pmin : array_like
        Thresholds (any order).
    p_values : array_like
        p-values of the Pareto fit per threshold (NaN counts as failed).
    level : float, default 0.05
        Significance level.

    Returns
    -------
    float
        Onset, or NaN if even the largest threshold fails.
        The value depends on the assumed errors (labels, correlation ρ).
    """
    pmin = np.asarray(pmin, dtype=float)
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(pmin)
    pmin, p = pmin[order], p[order]
    ok = np.nan_to_num(p, nan=-1.0) >= level
    if pmin.size == 0 or not ok[-1]:
        return np.nan
    fail = np.flatnonzero(~ok)
    return float(pmin[0 if fail.size == 0 else fail[-1] + 1])


def _hessian_errors(f, x, rel: float = 1e-4) -> np.ndarray:
    """sqrt(diag(2 H⁻¹)) with central differences; NaN if H is not positive definite."""
    n = x.size
    h = rel * np.maximum(np.abs(x), 1.0)
    H = np.empty((n, n))
    for i in range(n):
        for j in range(i, n):
            ei, ej = np.eye(n)[i] * h[i], np.eye(n)[j] * h[j]
            H[i, j] = H[j, i] = (f(x + ei + ej) - f(x + ei - ej)
                                 - f(x - ei + ej) + f(x - ei - ej)) / (4 * h[i] * h[j])
    try:
        cov = 2 * np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return np.full(n, np.nan)
    d = np.diag(cov)
    return np.where(d > 0, np.sqrt(np.abs(d)), np.nan)


def invariant_to_dndpt(lo, hi, y, *errs):
    """1/(2π p_T) d²N/(dp_T dy) → d²N/(dp_T dy) by multiplying with 2π·bin center.

    Approximation (bin center instead of the bin average of p_T); sufficient for the usual narrow bins.
    Errors are scaled the same way.
    """
    f = 2 * np.pi * 0.5 * (np.asarray(lo, float) + np.asarray(hi, float))
    return (f * np.asarray(y, float),) + tuple(f * np.asarray(e, float) for e in errs)


# -- HEPData ---------------------------------------------------------------------------

def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def _err_size(e, value):
    """Magnitude of a HEPData error entry (symerror or asymerror, also 'x%')."""
    def one(v):
        if isinstance(v, str) and v.strip().endswith("%"):
            return abs(float(v.strip()[:-1]) / 100.0 * value)
        return abs(_num(v))
    if "symerror" in e:
        return one(e["symerror"])
    if "asymerror" in e:
        a = e["asymerror"]
        return 0.5 * (one(a.get("plus", 0.0)) + one(a.get("minus", 0.0)))
    return 0.0


def load_hepdata_table(path, syst_labels=None) -> dict:
    """Reads a HEPData table in YAML format (the "YAML" download of a table).

    Statistical errors are entries whose label contains "stat". Systematic errors are
    all others or, if `syst_labels` is set, only the labels given; they
    are added in quadrature. Asymmetric errors are symmetrized. Rows without a
    numerical value (e.g. "-") appear as NaN.

    Parameters
    ----------
    path : str or Path
        YAML file. Read with yaml.safe_load (requires PyYAML).
    syst_labels : iterable of str, optional
        Labels of the systematic errors that go into `syst`. Needed when a
        table lists sub-components (ALICE: "unc. syst." is part of
        "full syst.", the sum of both counts twice).

    Returns
    -------
    dict
        lo, hi (bin edges of the first independent variable), x_name, and `columns`:
        a list of dicts with name, qualifiers, y, stat, syst and `errors`
        (label → error magnitudes) per dependent variable.
    """
    import yaml
    with open(path, encoding="utf-8") as fh:
        doc = yaml.safe_load(fh)
    iv = doc["independent_variables"][0]
    lo = np.array([_num(v.get("low", v.get("value"))) for v in iv["values"]])
    hi = np.array([_num(v.get("high", v.get("value"))) for v in iv["values"]])
    chosen = None if syst_labels is None else set(syst_labels)
    cols = []
    for dv in doc["dependent_variables"]:
        n = len(dv["values"])
        y, st, sy = np.empty(n), np.zeros(n), np.zeros(n)
        by_label = {}
        for i, v in enumerate(dv["values"]):
            val = _num(v.get("value"))
            y[i] = val
            for e in v.get("errors", []) or []:
                label = str(e.get("label", ""))
                size = _err_size(e, val)
                by_label.setdefault(label, np.zeros(n))[i] = size
                if "stat" in label.lower():
                    st[i] += size ** 2
                elif chosen is None or label in chosen:
                    sy[i] += size ** 2
        quals = {q.get("name"): q.get("value") for q in dv.get("qualifiers", []) or []}
        cols.append(dict(name=dv["header"].get("name", ""), qualifiers=quals,
                         y=y, stat=np.sqrt(st), syst=np.sqrt(sy), errors=by_label))
    return dict(lo=lo, hi=hi, x_name=iv["header"].get("name", ""), columns=cols)
