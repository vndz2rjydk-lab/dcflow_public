"""Ensemble-Vergleich mit gemessenen Impulsspektren (Validierung, Ensemble statt Zeitmittel).

Stationäres Maß der sign = +1-Variante (multiplikativer Prozess mit Reset) ist die
Pareto-Verteilung P(p > a) = (a/p0)^(−r) für a ≥ p0, r = λ/k. Mit α = p0/p wird
daraus das sign = −1-Modell mit α0 = 1: F∞(a) = a^r auf (0, 1], E∞[α^q] = r/(r + q).
Die exakten Referenzen stehen deshalb in model/generators.py; hier werden sie nur als
Zahlen benutzt (analysis/ kennt weder Generator noch Löser).

Zwei Datenarten:

- ungebinnte Stichproben (einzelne Spuren): Hill-Schätzer (MLE), Momententest,
  KS/Anderson-Darling mit parametrischem Bootstrap (Lilliefors-artig, r neu geschätzt).
- gebinnte, korrigierte Spektren (HEPData): χ² mit Kovarianz, Normierung analytisch
  profiliert; Formen Pareto, Pareto mit Abschneidung (endliche Zeit) und Tsallis.
"""
import numpy as np
from scipy import optimize, stats

M_PROTON = 0.938272  # GeV


# -- ungebinnte Stichproben ----------------------------------------------------

def hill_estimate(p, p0: float):
    """MLE des Pareto-Index r = λ/k aus allen p ≥ p0 (Hill-Schätzer, erwartungstreu).

    Mit S = Σ ln(p_i/p0) ~ Gamma(n, 1/r) ist (n − 1)/S erwartungstreu mit
    Standardabweichung r/sqrt(n − 2).

    Parameters
    ----------
    p : array_like
        Stichprobe (z. B. p_T in GeV).
    p0 : float
        Schwelle; nur p ≥ p0 gehen ein.

    Returns
    -------
    r : float
        Schätzwert von λ/k.
    se : float
        Standardfehler.
    n : int
        Zahl der Werte oberhalb der Schwelle.
    """
    x = np.asarray(p, dtype=float)
    x = x[x >= p0]
    n = x.size
    if n < 3:
        raise ValueError("mindestens 3 Werte oberhalb von p0 nötig")
    s = np.log(x / p0).sum()
    r = (n - 1) / s
    return float(r), float(r / np.sqrt(n - 2)), int(n)


def hill_plot(p, thresholds):
    """Hill-Schätzer für jede Schwelle; driftet r mit p0, ist das Spektrum kein reines Potenzgesetz.

    Returns
    -------
    r, se, n : np.ndarray
        Schätzwerte, Standardfehler und Stichprobenumfänge je Schwelle
        (NaN, wenn weniger als 3 Werte übrig sind).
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
    """z-Werte (Stichprobenmoment − r/(r+q)) / Standardfehler für E[α^q], α = p0/p ∈ (0, 1].

    Ein Parameter sagt alle Momente voraus; ein Pareto-Ensemble muss alle mit
    demselben r bestehen. Wird r aus derselben Stichprobe geschätzt, sind die z-Werte
    nicht standardnormal; kalibrierte p-Werte liefert `pareto_gof`.

    Returns
    -------
    z, m, ref : np.ndarray
        z-Werte, Stichprobenmomente und Referenzwerte je Ordnung.
    """
    a = np.asarray(alpha, dtype=float)
    q = np.asarray(orders, dtype=float)
    aq = a[None, :] ** q[:, None]
    m = aq.mean(axis=1)
    se = aq.std(axis=1, ddof=1) / np.sqrt(a.size)
    ref = r / (r + q)
    return (m - ref) / se, m, ref


def _ks_ad_uniform(u):
    """KS- und Anderson-Darling-Statistik von u gegen Uniform(0, 1)."""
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
    """Anpassungstest der Pareto-Hypothese (= μ∞ des Modells) für alle p ≥ p0.

    Statistiken: KS und Anderson-Darling von F∞(α) = α^r gegen Uniform(0, 1) sowie
    Σ z_q² des Momententests. p-Werte per parametrischem Bootstrap: Stichproben
    α* = U^(1/r̂) gleichen Umfangs, r jedes Mal neu geschätzt (berücksichtigt,
    dass r aus den Daten stammt).

    Parameters
    ----------
    p : array_like
        Stichprobe.
    p0 : float
        Schwelle; α = p0/p für p ≥ p0.
    n_boot : int, default 200
        Zahl der Bootstrap-Stichproben.
    orders : tuple, default (1, 2, 3, 4)
        Ordnungen q des Momententests.
    seed : int, default 0
        Seed des Bootstraps.

    Returns
    -------
    dict
        r, se, n, ks, ad, moment_chi2, p_ks, p_ad, p_moment, z (Momente).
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


# -- gebinnte Spektren ---------------------------------------------------------

def pareto_shape(lo, hi, params):
    """Binmittel von p^(−r−1) bis auf einen Faktor: (lo^(−r) − hi^(−r)) / (hi − lo)."""
    (r,) = params
    return (lo ** (-r) - hi ** (-r)) / (hi - lo)


def truncated_pareto_shape(lo, hi, params):
    """Wie `pareto_shape`, aber abgeschnitten bei p_max = p0 e^(kt) (μ_t bei Dirac-Start).

    params = (r, ln p_max). Bins oberhalb von p_max liefern 0.
    """
    r, log_pmax = params
    top = np.minimum(hi, np.exp(log_pmax))
    val = (lo ** (-r) - top ** (-r)) / (hi - lo)
    return np.where(top > lo, val, 0.0)


_GL_X, _GL_W = np.polynomial.legendre.leggauss(8)


def tsallis_shape(lo, hi, params, mass: float = M_PROTON):
    """Binmittel der Tsallis/Lévy-Form dN/dp_T ∝ p_T [1 + (m_T − m)/(n C)]^(−n).

    params = (n, C) mit C in GeV; 8-Punkt-Gauß-Legendre je Bin.
    """
    n, C = params
    mid, half = 0.5 * (hi + lo), 0.5 * (hi - lo)
    pt = mid[:, None] + half[:, None] * _GL_X[None, :]
    mt = np.sqrt(pt ** 2 + mass ** 2)
    f = pt * (1.0 + (mt - mass) / (n * C)) ** (-n)
    return 0.5 * (f @ _GL_W)


def spectrum_covariance(stat, syst, syst_corr: float = 0.0) -> np.ndarray:
    """C = diag(stat²) + (1 − ρ) diag(syst²) + ρ syst systᵀ.

    HEPData gibt meist keine Korrelationen an; ρ = 0 (unkorreliert) und ρ nahe 1
    (voll korreliert) klammern die Wahrheit ein.
    """
    stat, syst = np.asarray(stat, float), np.asarray(syst, float)
    return (np.diag(stat ** 2) + (1 - syst_corr) * np.diag(syst ** 2)
            + syst_corr * np.outer(syst, syst))


def fit_binned(lo, hi, y, cov, shape, x0, bounds, starts=None) -> dict:
    """χ²-Anpassung y ≈ A·shape(lo, hi, θ) mit Kovarianz; A wird analytisch profiliert.

    Parameters
    ----------
    lo, hi, y : array_like
        Binränder und gemessene Binmittel (dN/dp_T bis auf Normierung).
    cov : np.ndarray
        Kovarianzmatrix von y.
    shape : callable
        shape(lo, hi, θ) → Binmittel bis auf einen Faktor.
    x0, bounds : sequence
        Startwert und Schranken der Formparameter θ.
    starts : sequence of sequence, optional
        Weitere Startwerte. Das Ergebnis mit dem kleinsten χ² wird genommen. Nötig bei
        stark korrelierten Fehlern: dort hat χ² Nebenminima (z. B. flache Form mit
        kleiner Normierung, vgl. Peelle's Pertinent Puzzle).

    Returns
    -------
    dict
        theta, theta_err (aus der Krümmung von χ², Cov = 2 H⁻¹), A, chi2, ndf, p_value,
        aic, model (Binmittel), pulls (y − model)/σ.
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
    """Lokaler Pareto-Index r_loc(p_T) = −d ln(dN/dp_T)/d ln p_T − 1.

    Für ein reines Potenzgesetz dN/dp_T ∝ p_T^(−(r+1)) ist r_loc = r an jeder Stelle; damit
    ist r_loc direkt mit λ/k aus dem Pareto-Fit vergleichbar, auch wenn das Knie einer Form
    jenseits der Daten liegt und ihr asymptotischer Index nicht bestimmt ist.

    Parameters
    ----------
    density : callable
        dN/dp_T bis auf einen Faktor, vektorisiert in p_T.
    pt : array_like
        Stellen p_T > 0.
    h : float, default 1e-3
        Schrittweite der zentralen Differenz in ln p_T.

    Returns
    -------
    np.ndarray
        r_loc an den Stellen `pt`.
    """
    pt = np.asarray(pt, dtype=float)
    up, dn = density(pt * np.exp(h)), density(pt * np.exp(-h))
    return -(np.log(up) - np.log(dn)) / (2 * h) - 1.0


def power_law_onset(pmin, p_values, level: float = 0.05) -> float:
    """Beginn des Potenzgesetzes: kleinste Schwelle, ab der der Pareto-Fit besteht.

    Gesucht ist die kleinste Schwelle p_T,min, für die der Pareto-Fit auf [p_T,min, ∞)
    und auf allen größeren Schwellen den p-Wert `level` erreicht (stabiles Bestehen,
    nicht nur ein zufällig gutes Einzelergebnis).

    Parameters
    ----------
    pmin : array_like
        Schwellen (beliebige Reihenfolge).
    p_values : array_like
        p-Werte des Pareto-Fits je Schwelle (NaN gilt als nicht bestanden).
    level : float, default 0.05
        Signifikanzniveau.

    Returns
    -------
    float
        Einsatzpunkt, oder NaN, falls schon die größte Schwelle durchfällt.
        Der Wert hängt von den angenommenen Fehlern ab (Labels, Korrelation ρ).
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
    """sqrt(diag(2 H⁻¹)) mit zentralen Differenzen; NaN, falls H nicht positiv definit ist."""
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
    """1/(2π p_T) d²N/(dp_T dy) → d²N/(dp_T dy) durch Multiplikation mit 2π·Binmitte.

    Näherung (Binmitte statt Binmittel von p_T); für die üblichen schmalen Bins reicht das.
    Fehler werden gleich skaliert.
    """
    f = 2 * np.pi * 0.5 * (np.asarray(lo, float) + np.asarray(hi, float))
    return (f * np.asarray(y, float),) + tuple(f * np.asarray(e, float) for e in errs)


# -- HEPData -------------------------------------------------------------------

def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def _err_size(e, value):
    """Betrag eines HEPData-Fehlereintrags (symerror oder asymerror, auch 'x%')."""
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
    """Liest eine HEPData-Tabelle im YAML-Format (Download „YAML“ einer Tabelle).

    Statistische Fehler sind Einträge, deren Label „stat“ enthält. Systematisch sind
    alle übrigen oder, falls `syst_labels` gesetzt ist, nur die genannten Labels; sie
    werden quadratisch addiert. Asymmetrische Fehler werden symmetrisiert. Zeilen ohne
    Zahlenwert (z. B. „-“) erscheinen als NaN.

    Parameters
    ----------
    path : str or Path
        YAML-Datei. Wird mit yaml.safe_load gelesen (benötigt PyYAML).
    syst_labels : iterable of str, optional
        Labels der systematischen Fehler, die in `syst` eingehen. Nötig, wenn eine
        Tabelle Teilkomponenten ausweist (ALICE: „unc. syst.“ ist ein Teil von
        „full syst.“, Summe beider zählt doppelt).

    Returns
    -------
    dict
        lo, hi (Binränder der ersten unabhängigen Variablen), x_name, und `columns`:
        eine Liste von dicts mit name, qualifiers, y, stat, syst und `errors`
        (Label → Fehlerbeträge) je abhängiger Variable.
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
