# experiments/tsallis_modulated.py
"""Vom Pareto-Modell zur Tsallis-Form: affine Drift (Knie) und zeitlich wechselnde Raten.

Herleitung und Ergebnisse: docs/tsallis.md. Modell: dcflow.model.tsallis.

Teil A (synthetisch, immer): Konstruktion prüfen.
  A1 affine Drift, konstante Raten (AffineDriftResetGenerator):
     - Konjugation: Kamm von μ∞ = Pareto-Kamm (Resetpunkt α0 + c), um −c verschoben
     - Kamm (Gauß-Laguerre) und Duhamel-Lösung (SemiGroupEvolution) gegen exakte Verteilung
     - PDMP-Ensemble (PDMPSimulator) gegen exakte Verteilung (KS)
  A2 zwei Regime, λ wechselt in der Zeit (ModulatedAffineGenerator):
     - Ensemble (ModulatedPDMPSimulator) gegen P(α > a) = π e^{uB} 1 (KS)
     - Kamm gegen exakte Momente
     - Grenzfälle: langsamer Wechsel → Superstatistik, schneller Wechsel → gemittelter Index
Teil B (mit --table): ALICE-p+p̄-Spektren (HEPData ins1784041, Tabellen 5/6) im vollen Bereich.
  Beobachtung: α = E = m_T − m (kinetische Transversalenergie), Reset nach E = 0,
  dN/dp_T = ρ∞(E) p_T/m_T (Bildmaß unter E ↦ p_T). k = 1 (nur Verhältnisse beobachtbar).
    M1   affine Drift                    θ = (r, c)                                  2 Formparameter
    M2   zwei Regime für λ               θ = (r_h, Δ, lg π_h, lg s, T_s)             5 Formparameter
         hartes Regime r_h = λ_h/k, weiches r_s = r_h + Δ (Δ ≥ 0, keine Vertauschung der Regime),
         Anteil π_h des harten Regimes, Wechselrate s (Korrelationszeit der Umgebung 1/s),
         Temperatur des weichen Regimes T_s, Knie c = T_s (r_s + 1) (c und r_s einzeln entartet)
    Ts   Tsallis/Lévy p_T [1 + (m_T − m)/(nC)]^(−n)   θ = (n, C)                   Referenz
  B1 freie Fits je Klasse, χ², AIC; zweiter Durchgang für M2 mit Startwerten aus den Nachbarklassen
     (gegen Nebenminima).
  B2 lokaler Index r_loc(p_T) = −d ln(dN/dp_T)/d ln p_T − 1 bei 5, 10, 15 GeV gegen
     λ/k = 4.42 aus dem Pareto-Fit ab 4 GeV (der asymptotische Index ist bei einem Knie
     am Rand der Daten nicht bestimmt, der lokale schon).
  B3 gemeinsamer Fit (ohne --no-joint): ein hartes Regime r_h für alle Klassen, Δ, π_h, s, T_s
     je Klasse. Profil χ²(r_h) = Σ_Klassen min χ² auf [--rh-min, --rh-max] (Standard 0.5–7, Schritt
     0.25), dazu Δχ² an der Stelle 4.42; bei festem r_h sind die Klassen unabhängig
     und werden parallel angepasst. Universalitätstest Δχ² = χ²_gemeinsam − Σ χ²_frei
     (ndf = Klassen − 1). Gültig nur mit zwischen den Klassen unkorrelierten Fehlern
     (--syst-label "unc. syst.").

Beispiele:
  T5=data/validation/cern/HEPData-ins1784041-v1/Table_5.yaml
  T6=data/validation/cern/HEPData-ins1784041-v1/Table_6.yaml
  python experiments/tsallis_modulated.py --table $T5 $T6 --syst-label "unc. syst." --skip-synthetic
  python experiments/tsallis_modulated.py --table $T5 $T6 --syst-label "full syst." --syst-corr 0.5 \
      --skip-synthetic --suffix _full

Ausgabe: results/tsallis_modulated{--suffix}.png, results/tsallis_modulated_summary{--suffix}.txt
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy import optimize, stats
from scipy.interpolate import CubicSpline

from dcflow.model.generators import stationary_measure
from dcflow.model.measures import DiracMeasure
from dcflow.model.tsallis import (
    AffineDriftResetGenerator, ModulatedAffineGenerator, shift_measure,
    stationary_survival_affine, stationary_density_affine, stationary_mean_affine,
    stationary_survival_modulated, stationary_density_modulated,
    stationary_shifted_moment_modulated, stationary_measure_modulated,
    superstatistic_survival, fast_switching_index, tsallis_parameters,
)
from dcflow.solvers.semigroup import SemiGroupEvolution
from dcflow.solvers.trajectories import PDMPSimulator, ModulatedPDMPSimulator
from dcflow.analysis import spectra as sp

C1, C2, C3 = "#257de0", "#f47230", "#00b894"
INK, INK2 = "#191919", "#666666"
REF = dict(color=INK, ls="--", lw=1.2)

ROOT = Path(__file__).resolve().parents[1]
OUT_PNG = ROOT / "results" / "tsallis_modulated.png"
OUT_TXT = ROOT / "results" / "tsallis_modulated_summary.txt"

R_TAIL, R_TAIL_ERR = 4.42, 0.1      # docs/validation.md §5.4 (Fehler: korrelierte Systematik)
PT_LOCAL = (5.0, 10.0, 15.0)        # GeV, Stellen des lokalen Index
RH_RANGE = (0.5, 7.0)               # Standardbereich des Profils χ²(r_h) (--rh-min/--rh-max)
RH_STEP = 0.25
N_SYN = 20_000
M = sp.M_PROTON
_GL_X, _GL_W = np.polynomial.legendre.leggauss(8)


def style(ax, title):
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def comb_ks(mu: DiracMeasure, survival, grid):
    """sup_a |F_Kamm(a) − F(a)| auf einem Gitter (für Quadraturkämme ~ größtes Gewicht)."""
    order = np.argsort(mu.x)
    x, cw = mu.x[order], np.cumsum(mu.w[order]) / mu.mass
    F_comb = np.concatenate([[0.0], cw])[np.searchsorted(x, grid, side="right")]
    return float(np.max(np.abs(F_comb - (1.0 - survival(grid)))))


# -- Teil A ------------------------------------------------------------------------

def part_a1(lines):
    g = AffineDriftResetGenerator(k=1.0, lam=4.4, alpha0=0.0, c=0.8)
    tp = tsallis_parameters(g)
    lines.append(f"[A1] affine Drift: k = 1, λ = 4.4, α0 = 0, c = 0.8  →  q = {tp['q']:.4f},"
                 f" T = {tp['T']:.4f}, n = {tp['n']:.2f}")
    mu = stationary_measure(g, 400)
    mu_conj = shift_measure(stationary_measure(g.conjugate(), 400), g.c)
    d_conj = float(np.max(np.abs(mu.x[np.isfinite(mu.x)] - mu_conj.x[np.isfinite(mu_conj.x)])))
    lines.append(f"  Konjugation: max |Atom − (Pareto-Atom − c)| = {d_conj:.2e}  (soll ≈ 0)")
    grid = np.geomspace(1e-3, 50, 400)
    surv = lambda a: stationary_survival_affine(g, a)
    lines.append(f"  Kamm μ∞ (400 Knoten): sup|ΔF| = {comb_ks(mu, surv, grid):.2e}")
    T = 40.0 / g.reset_rate
    mu_t = SemiGroupEvolution(g, n_nodes=256).evolve(DiracMeasure([g.reset_point], [1.0]), T)
    m_t = mu_t.integrate(lambda a: np.where(np.isfinite(a), a, 0.0))
    lines.append(f"  Duhamel μ_T (T = 40/λ): E[α] = {m_t:.5f}  gegen exakt {stationary_mean_affine(g):.5f}")
    x = PDMPSimulator(g, seed=21).ensemble_paths(g.reset_point, [T], N_SYN)[:, 0]
    ks = stats.kstest(x, lambda a: 1.0 - surv(a))
    lines.append(f"  PDMP-Ensemble (n = {N_SYN}): KS = {ks.statistic:.4f}, p = {ks.pvalue:.3f};"
                 f"  Mittel {x.mean():.4f} ± {x.std(ddof=1) / np.sqrt(x.size):.4f}"
                 f"  (Standardfehler bei r = 4.4 unzuverlässig: 4. Moment kaum endlich)")
    lines.append("")
    return dict(g=g, sample=x)


def part_a2(lines):
    out = {}
    for s in (0.001, 1.0, 1000.0):
        g = ModulatedAffineGenerator.two_state([1.0, 1.0], [2.5, 8.0], 0.5, s, 0.0, 0.8)
        out[s] = g
        lines.append(f"[A2] zwei Regime: λ = (2.5, 8), k = 1, π = (0.5, 0.5), Wechselrate s = {s:g}:"
                     f"  r_eff = {g.tail_index:.4f}")
    grid = np.geomspace(1e-3, 200, 400)
    g_slow, g_mid, g_fast = out[0.001], out[1.0], out[1000.0]
    d_slow = np.max(np.abs(stationary_survival_modulated(g_slow, grid) - superstatistic_survival(g_slow, grid)))
    lines.append(f"  langsam (s = 0.001): sup|S − Superstatistik| = {d_slow:.2e}")
    lines.append(f"  schnell (s = 1000): r_eff = {g_fast.tail_index:.4f}  gegen Σπλ/Σπk = {fast_switching_index(g_fast):.4f}")
    mu = stationary_measure_modulated(g_mid, 400)
    for p in (1.0, 2.0):
        ex = stationary_shifted_moment_modulated(g_mid, p)
        cb = mu.integrate(lambda a: np.where(np.isfinite(a), (a + g_mid.c) ** p, 0.0))
        lines.append(f"  Kamm (s = 1): E[(α + c)^{p:g}] = {cb:.5f}  gegen exakt {ex:.5f}")
    surv = lambda a: stationary_survival_modulated(g_mid, a)
    lines.append(f"  Kamm (s = 1): sup|ΔF| = {comb_ks(mu, surv, grid):.2e}")
    T = 60.0
    sim = ModulatedPDMPSimulator(g_mid, seed=31)
    x = sim.ensemble_paths(0.0, [T], N_SYN)[:, 0]
    ks = stats.kstest(x, lambda a: 1.0 - surv(a))
    lines.append(f"  Ensemble (n = {N_SYN}, T = {T:g}): KS = {ks.statistic:.4f}, p = {ks.pvalue:.3f}")
    lines.append("")
    return dict(g=g_mid, sample=x)


# -- Modelle für Teil B ------------------------------------------------------------
# Alle Funktionen auf Modulebene, damit sie in die Prozesse des Pools gepickelt werden können.

def _mt(pt):
    return np.sqrt(pt ** 2 + M ** 2)


def m1_point(pt, theta):
    """dN/dp_T (bis auf Faktor) für M1, θ = (r, c)."""
    r, c = theta
    mt = _mt(pt)
    return stationary_density_affine(AffineDriftResetGenerator(1.0, r, 0.0, c), mt - M) * pt / mt


def m2_knee(theta):
    """c = T_s (r_s + 1) mit r_s = r_h + Δ (Knie aus der Temperatur des weichen Regimes)."""
    r_h, d, _, _, T_s = theta
    return T_s * (r_h + d + 1.0)


def m2_generator(theta):
    """θ = (r_h, Δ, lg π_h, lg s, T_s) → ModulatedAffineGenerator (Regime 0 = hart).

    Parametrisiert über die Temperatur T_s = c/(r_s + 1) des weichen Regimes statt über c:
    für großes r_s ist (1 + E/c)^(−(r_s+1)) ≈ e^(−E/T_s), T_s ist gut bestimmt, c und r_s
    einzeln sind entartet (Lauf 2).
    """
    r_h, d, lg_pi, lg_s, _ = theta
    return ModulatedAffineGenerator.two_state([1.0, 1.0], [r_h, r_h + d], 10.0 ** lg_pi,
                                              10.0 ** lg_s, 0.0, m2_knee(theta))


def m2_point(pt, theta):
    """dN/dp_T (bis auf Faktor) für M2."""
    mt = _mt(pt)
    return stationary_density_modulated(m2_generator(theta), mt - M) * pt / mt


def tsallis_point(pt, theta):
    """Lévy-Tsallis p_T [1 + (m_T − m)/(nC)]^(−n)."""
    n, C = theta
    return pt * (1.0 + (_mt(pt) - M) / (n * C)) ** (-n)


def binned(point, fixed=()):
    """Binmittel von point(p_T, (*fixed, *θ)) mit 8-Punkt-Gauß-Legendre; ungültige θ → NaN."""
    def shape(lo, hi, theta):
        mid, half = 0.5 * (hi + lo), 0.5 * (hi - lo)
        pt = mid[:, None] + half[:, None] * _GL_X[None, :]
        try:
            f = point(pt, tuple(fixed) + tuple(theta))
        except (ValueError, np.linalg.LinAlgError):
            return np.full(lo.shape, np.nan)
        return 0.5 * (f @ _GL_W)
    return shape


M2_BOUNDS = [(0.3, 20.0), (0.0, 80.0), (-5.0, -0.005), (-5.0, 3.0), (0.02, 2.0)]
M2_STARTS = [[4.4, 6.0, -2.0, -2.0, 0.2], [4.4, 6.0, -2.0, 1.0, 0.2], [3.0, 3.0, -1.0, 0.0, 0.15],
             [6.0, 15.0, -1.5, 0.0, 0.35], [2.5, 12.0, -2.0, 0.3, 0.5], [2.5, 3.0, -2.8, -4.0, 0.25],
             [1.0, 6.0, -2.5, 0.0, 0.3]]

MODELS = {
    "M1 affin": dict(point=m1_point, x0=[4.4, 1.5], bounds=[(0.3, 40.0), (0.01, 50.0)],
                     starts=[[3.0, 0.5], [6.0, 3.0], [8.0, 6.0], [11.0, 10.0]]),
    "M2 λ wechselt": dict(point=m2_point, x0=M2_STARTS[0], bounds=M2_BOUNDS, starts=M2_STARTS[1:]),
    "Tsallis": dict(point=tsallis_point, x0=[7.0, 0.2], bounds=[(2.05, 200.0), (0.01, 3.0)],
                    starts=[[10.0, 0.3], [5.0, 0.1]]),
}
M2 = "M2 λ wechselt"


def local_indices(point, theta):
    return sp.local_index(lambda p: point(p, tuple(theta)), np.asarray(PT_LOCAL))


def at_bounds(theta, bounds, tol=1e-3):
    """Namen der Parameter (Index), die an einer Schranke liegen."""
    hits = []
    for j, (v, (lo, hi)) in enumerate(zip(theta, bounds)):
        if abs(v - lo) <= tol * max(1.0, abs(lo)) or abs(v - hi) <= tol * max(1.0, abs(hi)):
            hits.append(j)
    return hits


# -- Teil B: Daten und freie Fits --------------------------------------------------

def load_classes(paths, args):
    classes = []
    for path in paths:
        t = sp.load_hepdata_table(path, syst_labels=args.syst_label)
        for j, c in enumerate(t["columns"]):
            lo, hi, y, st, sy = t["lo"], t["hi"], c["y"], c["stat"], c["syst"]
            ok = np.isfinite(y) & (y > 0) & (lo >= args.ptmin) & (hi <= args.ptmax)
            q = c["qualifiers"]
            label = str(q.get("Mutliplicity") or q.get("Multiplicity") or q.get("MULTBIN")
                        or f"{Path(path).stem}, Spalte {j}")
            classes.append(dict(label=label, lo=lo[ok], hi=hi[ok], y=y[ok],
                                err=np.hypot(st, sy)[ok],
                                cov=sp.spectrum_covariance(st[ok], sy[ok], args.syst_corr)))
    return classes


def fit_free(d):
    """B1 + B2 für eine Klasse (Arbeitsfunktion des Pools)."""
    fits, loc = {}, {}
    for name, m in MODELS.items():
        f = sp.fit_binned(d["lo"], d["hi"], d["y"], d["cov"], binned(m["point"]),
                          m["x0"], m["bounds"], m["starts"])
        fits[name] = f
        loc[name] = local_indices(m["point"], f["theta"])
    return _summarize_free(fits, loc)


def _summarize_free(fits, loc):
    return dict(fits=fits, local=loc,
                r_eff=m2_generator(fits[M2]["theta"]).tail_index,
                bounds_hit=at_bounds(fits[M2]["theta"], M2_BOUNDS))


def refit_m2(job):
    """M2 erneut, nur mit den gegebenen Startwerten (Arbeitsfunktion des Pools)."""
    d, starts = job
    return sp.fit_binned(d["lo"], d["hi"], d["y"], d["cov"], binned(m2_point),
                         starts[0], M2_BOUNDS, starts[1:])


def neighbour_pass(classes, free, pool):
    """Zweiter Durchgang für M2: Startwerte aus den Nachbarklassen (gegen Nebenminima, z. B. Klasse X).

    Ein Ergebnis wird nur übernommen, wenn sein χ² kleiner ist. Gibt die Indizes der verbesserten Klassen
    zurück.
    """
    n = len(classes)
    jobs = []
    for i in range(n):
        nb = [list(free[j]["fits"][M2]["theta"]) for j in (i - 1, i + 1, i - 2, i + 2) if 0 <= j < n]
        jobs.append((classes[i], nb))
    refits = list(pool.map(refit_m2, jobs)) if pool else [refit_m2(j) for j in jobs]
    improved = []
    for i, f in enumerate(refits):
        if f["chi2"] < free[i]["fits"][M2]["chi2"] - 1e-6:
            fits = dict(free[i]["fits"])
            fits[M2] = f
            loc = dict(free[i]["local"])
            loc[M2] = local_indices(m2_point, f["theta"])
            free[i] = _summarize_free(fits, loc)
            improved.append(i)
    return improved


# -- Teil B3: gemeinsames hartes Regime --------------------------------------------

def fit_fixed_rh(job):
    """Bester Fit von M2 bei festem r_h für eine Klasse, θ' = (Δ, lg π_h, lg s, c)."""
    d, r_h, starts = job
    f = sp.fit_binned(d["lo"], d["hi"], d["y"], d["cov"], binned(m2_point, fixed=(r_h,)),
                      starts[0], M2_BOUNDS[1:], starts[1:])
    return f


def joint_fit(classes, free, pool, grid):
    """Profil χ²(r_h) auf `grid`, dann Verfeinerung; Fehler aus Δχ² = 1 (Spline)."""
    n = len(classes)
    default = [M2_STARTS[j][1:] for j in (0, 2, 4)]   # wenige feste Starts, der Rest ist warm
    evaluated = {}                                  # r_h → (χ², Fits je Klasse)
    R_GRID = grid

    def starts_for(i, r_h):
        warm = []
        if evaluated:
            near = min(evaluated, key=lambda r: abs(r - r_h))
            warm.append(list(evaluated[near][1][i]["theta"]))
            # Nachbarklassen beim selben r_h (glatte Trends, gegen Nebenminima)
            warm += [list(evaluated[near][1][j]["theta"]) for j in (i - 1, i + 1) if 0 <= j < n]
        th = free[i]["fits"][M2]["theta"]
        warm.append([max(th[0] + th[1] - r_h, 0.0), *th[2:]])   # gleiches weiches Regime (r_s, T_s)
        return warm + default

    def profile(r_h):
        r_h = float(r_h)
        if r_h in evaluated:
            return evaluated[r_h][0]
        jobs = [(classes[i], r_h, starts_for(i, r_h)) for i in range(n)]
        fits = list(pool.map(fit_fixed_rh, jobs)) if pool else [fit_fixed_rh(j) for j in jobs]
        chi2 = float(sum(f["chi2"] for f in fits))
        evaluated[r_h] = (chi2, fits)
        return chi2

    for r_h in R_GRID:
        profile(r_h)
    i_min = int(np.argmin([evaluated[r][0] for r in R_GRID]))
    lo_b, hi_b = R_GRID[max(i_min - 1, 0)], R_GRID[min(i_min + 1, R_GRID.size - 1)]
    res = optimize.minimize_scalar(profile, bounds=(lo_b, hi_b), method="bounded",
                                   options=dict(xatol=1e-3))
    profile(res.x)
    r_best = min(evaluated, key=lambda r: evaluated[r][0])     # bester ausgewerteter Punkt
    chi2_best, fits_best = evaluated[r_best]
    # Δχ² = 1 über einen Spline durch alle ausgewerteten Punkte
    rs = np.array(sorted(evaluated))
    cs = np.array([evaluated[r][0] for r in rs])
    spline = CubicSpline(rs, cs)
    fine = np.linspace(rs[0], rs[-1], 4001)
    inside = fine[spline(fine) <= chi2_best + 1.0]
    err = (r_best - inside.min(), inside.max() - r_best) if inside.size else (np.nan, np.nan)
    edge = inside.size and (inside.min() <= rs[0] or inside.max() >= rs[-1])
    # Universalität: freie χ² sind untere Schranken; falls ein fester Fit besser ist, war der freie Fit
    # in einem Nebenminimum (dann wird der bessere Wert genommen und markiert)
    chi2_free = np.array([free[i]["fits"][M2]["chi2"] for i in range(n)])
    chi2_fixed_min = np.array([min(evaluated[r][1][i]["chi2"] for r in evaluated) for i in range(n)])
    stuck = chi2_fixed_min < chi2_free - 1e-6
    chi2_free = np.minimum(chi2_free, chi2_fixed_min)
    delta = chi2_best - float(chi2_free.sum())
    p = float(stats.chi2.sf(delta, n - 1)) if delta >= 0 else np.nan
    per_class = []
    for i, f in enumerate(fits_best):
        th = (r_best, *f["theta"])
        per_class.append(dict(theta=np.array(th), chi2=f["chi2"], ndf=f["ndf"], pulls=f["pulls"],
                              local=local_indices(m2_point, th),
                              r_eff=m2_generator(th).tail_index,
                              bounds_hit=[j + 1 for j in at_bounds(f["theta"], M2_BOUNDS[1:])]))
    min_at_edge = bool(r_best <= R_GRID[0] + 1e-9 or r_best >= R_GRID[-1] - 1e-9)
    at_r_tail = float(spline(R_TAIL) - chi2_best) if rs[0] <= R_TAIL <= rs[-1] else np.nan
    return dict(r_h=r_best, err=err, edge=bool(edge), min_at_edge=min_at_edge, grid=R_GRID,
                chi2=chi2_best, chi2_free=chi2_free, stuck=stuck, delta=delta, ndf=n - 1, p=p,
                per_class=per_class, profile=(rs, cs), delta_at_tail=at_r_tail)


# -- Bericht -----------------------------------------------------------------------

PNAMES = ["r_h", "Δ", "lg π_h", "lg s", "T_s"]


def report_free(d, fr):
    lines = [f"{d['label']}:"]
    for name, f in fr["fits"].items():
        th = ", ".join(f"{v:.4g}" for v in f["theta"])
        loc = "/".join(f"{v:.2f}" for v in fr["local"][name])
        lines.append(f"  {name:14s} θ = ({th}),  χ²/ndf = {f['chi2']:.1f}/{f['ndf']}"
                     f"  (p = {f['p_value']:.3g}),  AIC = {f['aic']:.1f},  r_loc(5/10/15 GeV) = {loc}")
    th = fr["fits"][M2]["theta"]
    hit = ", ".join(PNAMES[j] for j in fr["bounds_hit"]) or "keine"
    lines.append(f"  M2: hart r_h = {th[0]:.2f}, weich r_s = {th[0] + th[1]:.2f}, π_h = {10 ** th[2]:.3g},"
                 f" s/k = {10 ** th[3]:.3g}, T_s = {th[4]:.3f} GeV (c = {m2_knee(th):.3g} GeV),"
                 f" r_eff = {fr['r_eff']:.3f}; an Schranken: {hit}")
    return lines


def report_joint(classes, J, args):
    lo_e, hi_e = J["err"]
    g = J["grid"]
    lines = [f"[B3] Gemeinsames hartes Regime (Profil über r_h ∈ [{g[0]}, {g[-1]}], Schritt {g[1] - g[0]:g}):",
             f"  r_h = λ_h/k = {J['r_h']:.3f}  −{lo_e:.3f} / +{hi_e:.3f}  (Δχ² = 1)"
             + ("  [MINIMUM AM RAND DES RASTERS]" if J["min_at_edge"] else "")
             + ("  [Intervall reicht an den Rand]" if J["edge"] and not J["min_at_edge"] else ""),
             f"  Δχ²(r_h = {R_TAIL}) = {J['delta_at_tail']:.1f}  (Profil an der Stelle des Pareto-Index)",
             f"  χ²_gemeinsam = {J['chi2']:.1f},  Σ χ²_frei = {J['chi2_free'].sum():.1f},"
             f"  Δχ² = {J['delta']:.1f} / {J['ndf']}  (p = {J['p']:.3g})"]
    if J["stuck"].any():
        lines.append("  Hinweis: freie Fits in Nebenminima (durch feste Fits ersetzt): "
                     + ", ".join(classes[i]["label"] for i in np.flatnonzero(J["stuck"])))
    if not args.syst_label or "unc. syst." not in args.syst_label:
        lines.append("  ACHTUNG: Δχ²-Test setzt zwischen den Klassen unkorrelierte Fehler voraus;"
                     " gültig nur mit --syst-label \"unc. syst.\".")
    for d, pc in zip(classes, J["per_class"]):
        th = pc["theta"]
        loc = "/".join(f"{v:.2f}" for v in pc["local"])
        hit = ", ".join(PNAMES[j] for j in pc["bounds_hit"]) or "–"
        lines.append(f"  {d['label']:16s} r_s = {th[0] + th[1]:6.2f}  π_h = {10 ** th[2]:8.3g}"
                     f"  s/k = {10 ** th[3]:8.3g}  T_s = {th[4]:5.3f} GeV  c = {m2_knee(th):6.3f} GeV"
                     f"  r_eff = {pc['r_eff']:.3f}"
                     f"  r_loc = {loc}  χ² = {pc['chi2']:.1f}/{pc['ndf']}  Schranken: {hit}")
    lines.append("")
    return lines


# -- Abbildung ---------------------------------------------------------------------

COLORS = dict(zip(MODELS, (C1, C2, C3)))
MARKERS = dict(zip(MODELS, "osd"))


def short(label):
    return label.replace("V0M Class ", "").replace("Class ", "")


def plot_synthetic(ax, a1, a2):
    style(ax, "Teil A: Ensemble gegen exakte Verteilung P∞(α > a)")
    grid = np.geomspace(1e-2, 30, 300)
    for res, surv, c, name in ((a1, lambda a: stationary_survival_affine(a1["g"], a), C1, "A1 affin"),
                               (a2, lambda a: stationary_survival_modulated(a2["g"], a), C2, "A2 zwei Regime")):
        xs = np.sort(res["sample"])
        emp = 1.0 - np.arange(1, xs.size + 1) / xs.size
        ax.plot(xs[:-1], emp[:-1], color=c, lw=2, label=f"{name}: Ensemble")
        ax.plot(grid, surv(grid), color=INK, lw=1, ls="--")
    ax.plot([], [], color=INK, lw=1, ls="--", label="exakt")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-2, 50)
    ax.set_ylim(1e-4, 1.5)
    ax.set_xlabel("a")
    ax.set_ylabel("P(α > a)")
    ax.legend(fontsize=8, frameon=False)


def plot_spectrum(ax, d, fr):
    style(ax, f"dN/dp_T, Klasse {short(d['label'])}: Daten und freie Fits")
    x = 0.5 * (d["lo"] + d["hi"])
    ax.errorbar(x, d["y"], yerr=d["err"], fmt="o", ms=3, color=INK, lw=0.8, label="Daten")
    for name, f in fr["fits"].items():
        ax.plot(x, f["model"], color=COLORS[name], lw=2,
                label=f"{name}  χ²/ndf = {f['chi2']:.0f}/{f['ndf']}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("p_T [GeV]")
    ax.set_ylabel("dN/dp_T")
    ax.legend(fontsize=8, frameon=False)


def plot_pulls(ax, d, fr, joint=None):
    style(ax, f"Pulls (Daten − Fit)/σ, Klasse {short(d['label'])}")
    x = 0.5 * (d["lo"] + d["hi"])
    for name, f in fr["fits"].items():
        ax.plot(x, f["pulls"], MARKERS[name], color=COLORS[name], ms=4, label=name)
    if joint is not None:
        ax.plot(x, joint["pulls"], "x", color=INK2, ms=5, label="M2 gemeinsam")
    ax.axhspan(-1, 1, color=INK2, alpha=0.12, lw=0)
    ax.axhline(0, **REF)
    ax.set_xscale("log")
    ax.set_xlabel("p_T [GeV]")
    ax.set_ylabel("Pull")
    ax.legend(fontsize=8, frameon=False)


def plot_chi2(ax, classes, free, J):
    style(ax, "χ²/ndf je Multiplizitätsklasse (voller Bereich)")
    x = np.arange(len(classes))
    for name in MODELS:
        v = [fr["fits"][name]["chi2"] / fr["fits"][name]["ndf"] for fr in free]
        ax.plot(x, v, MARKERS[name], color=COLORS[name], ms=6, label=name)
    if J is not None:
        ax.plot(x, [pc["chi2"] / pc["ndf"] for pc in J["per_class"]], "x", color=INK2, ms=7,
                label="M2 gemeinsam")
    ax.axhline(1.0, **REF)
    ax.set_yscale("log")
    ax.set_xticks(x, [short(d["label"]) for d in classes], fontsize=8)
    ax.set_xlabel("Klasse (I = höchste Multiplizität)")
    ax.set_ylabel("χ²/ndf")
    ax.legend(fontsize=8, frameon=False)


def plot_local(ax, classes, free, J, j_pt=1):
    style(ax, f"Lokaler Index r_loc bei p_T = {PT_LOCAL[j_pt]:g} GeV")
    x = np.arange(len(classes))
    ax.axhspan(R_TAIL - R_TAIL_ERR, R_TAIL + R_TAIL_ERR, color=INK2, alpha=0.15, lw=0,
               label=f"Pareto ab 4 GeV: {R_TAIL} ± {R_TAIL_ERR}")
    for name in MODELS:
        ax.plot(x, [fr["local"][name][j_pt] for fr in free], MARKERS[name], color=COLORS[name],
                ms=6, label=name)
    if J is not None:
        ax.plot(x, [pc["local"][j_pt] for pc in J["per_class"]], "x", color=INK2, ms=7,
                label="M2 gemeinsam")
    ax.set_xticks(x, [short(d["label"]) for d in classes], fontsize=8)
    ax.set_xlabel("Klasse (I = höchste Multiplizität)")
    ax.set_ylabel("r_loc = −d ln(dN/dp_T)/d ln p_T − 1")
    ax.legend(fontsize=8, frameon=False)


def plot_profile(ax, J):
    style(ax, "Profil χ²(r_h) − min, gemeinsames hartes Regime")
    rs, cs = J["profile"]
    ax.axvspan(R_TAIL - R_TAIL_ERR, R_TAIL + R_TAIL_ERR, color=INK2, alpha=0.15, lw=0,
               label=f"Pareto ab 4 GeV: {R_TAIL} ± {R_TAIL_ERR}")
    ax.plot(rs, cs - J["chi2"], "o-", color=C2, lw=2, ms=4, label="Profil")
    ax.axhline(1.0, **REF, label="Δχ² = 1")
    ax.axvline(J["r_h"], color=C2, lw=1, ls=":")
    ax.set_ylim(-0.5, max(10.0, min(60.0, float(np.max(cs - J["chi2"])))))
    ax.set_xlabel("r_h = λ_h/k (hartes Regime)")
    ax.set_ylabel("χ² − χ²_min")
    ax.legend(fontsize=8, frameon=False)


def plot_joint_param(ax, classes, J, key):
    x = np.arange(len(classes))
    if key == "T":
        style(ax, "Gemeinsamer Fit: Temperatur T_s = c/(r_s+1) des weichen Regimes")
        v = [pc["theta"][4] for pc in J["per_class"]]
        ax.set_ylabel("T_s [GeV]")
    else:
        style(ax, "Gemeinsamer Fit: Anteil π_h des harten Regimes")
        v = [10 ** pc["theta"][2] for pc in J["per_class"]]
        ax.set_yscale("log")
        ax.set_ylabel("π_h")
    ax.plot(x, v, "o", color=C2, ms=6)
    ax.set_xticks(x, [short(d["label"]) for d in classes], fontsize=8)
    ax.set_xlabel("Klasse (I = höchste Multiplizität)")


# -- Hauptprogramm -----------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--table", metavar="YAML", nargs="+", help="HEPData-Tabellen (alle Spalten)")
    ap.add_argument("--syst-label", action="append", metavar="LABEL",
                    help="nur diese systematischen Fehler (ALICE: 'full syst.' oder 'unc. syst.')")
    ap.add_argument("--syst-corr", type=float, default=0.0, help="Korrelation ρ der Systematik")
    ap.add_argument("--ptmin", type=float, default=0.3)
    ap.add_argument("--ptmax", type=float, default=np.inf)
    ap.add_argument("--show", type=int, default=0, help="Klasse für Spektrum und Pulls")
    ap.add_argument("--skip-synthetic", action="store_true", help="Teil A überspringen")
    ap.add_argument("--no-joint", action="store_true", help="gemeinsamen Fit (B3) überspringen")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="Prozesse für die Fits")
    ap.add_argument("--rh-min", type=float, default=RH_RANGE[0], help="Profil χ²(r_h): untere Grenze")
    ap.add_argument("--rh-max", type=float, default=RH_RANGE[1], help="Profil χ²(r_h): obere Grenze")
    ap.add_argument("--suffix", default="",
                    help="Anhang an die Ausgabedateien, z. B. _full (damit Läufe sich nicht überschreiben)")
    args = ap.parse_args()
    out_png = OUT_PNG.with_name(f"{OUT_PNG.stem}{args.suffix}{OUT_PNG.suffix}")
    out_txt = OUT_TXT.with_name(f"{OUT_TXT.stem}{args.suffix}{OUT_TXT.suffix}")
    grid = np.arange(args.rh_min, args.rh_max + 0.5 * RH_STEP, RH_STEP)

    lines = ["Tsallis aus dem Pareto-Modell: affine Drift und wechselnde Raten", ""]
    a1 = a2 = None
    if not args.skip_synthetic:
        a1 = part_a1(lines)
        a2 = part_a2(lines)

    classes = load_classes(args.table or [], args)
    free, J = [], None
    if classes:
        pool = ProcessPoolExecutor(max_workers=args.workers) if args.workers > 1 else None
        try:
            free = list(pool.map(fit_free, classes)) if pool else [fit_free(d) for d in classes]
            improved = neighbour_pass(classes, free, pool)
            if improved:
                lines.append("[B1] Zweiter Durchgang (Starts aus Nachbarklassen) verbessert M2 in: "
                             + ", ".join(classes[i]["label"] for i in improved))
            lines.append(f"[B1/B2] Freie Fits, p_T ∈ [{args.ptmin}, {args.ptmax}] GeV,"
                         f" syst = {args.syst_label or 'alle'}, ρ = {args.syst_corr}."
                         f"  θ: M1 (r, c), M2 ({', '.join(PNAMES)}), Tsallis (n, C); c, C in GeV, lg = log10")
            for d, fr in zip(classes, free):
                lines += report_free(d, fr)
            tot = {n: (sum(fr["fits"][n]["chi2"] for fr in free), sum(fr["fits"][n]["ndf"] for fr in free))
                   for n in MODELS}
            lines.append("  Summe über die Klassen: "
                         + ",  ".join(f"{n} {c:.0f}/{k}" for n, (c, k) in tot.items()))
            lines.append(f"  Lokaler Index zum Vergleich: Pareto ab 4 GeV λ/k = {R_TAIL} ± {R_TAIL_ERR}")
            lines.append("")
            if not args.no_joint and len(classes) > 1:
                J = joint_fit(classes, free, pool, grid)
                lines += report_joint(classes, J, args)
        finally:
            if pool:
                pool.shutdown()
    else:
        lines.append("Keine HEPData-Tabelle (--table): nur Teil A.")

    fig, axes = plt.subplots(3, 3, figsize=(17, 13))
    if a1 is not None:
        plot_synthetic(axes[0, 0], a1, a2)
    else:
        axes[0, 0].set_axis_off()
    if classes:
        k = min(args.show, len(classes) - 1)
        plot_spectrum(axes[0, 1], classes[k], free[k])
        plot_pulls(axes[0, 2], classes[k], free[k], _joint_fit_of(J, k))
        plot_chi2(axes[1, 0], classes, free, J)
        plot_local(axes[1, 1], classes, free, J)
        plot_pulls(axes[1, 2], classes[-1], free[-1], _joint_fit_of(J, len(classes) - 1))
        if J is not None:
            plot_profile(axes[2, 0], J)
            plot_joint_param(axes[2, 1], classes, J, "T")
            plot_joint_param(axes[2, 2], classes, J, "pi")
        else:
            for ax in axes[2]:
                ax.set_axis_off()
    else:
        for ax in axes.ravel()[1:]:
            ax.set_axis_off()
    fig.tight_layout()
    out_png.parent.mkdir(exist_ok=True)
    fig.savefig(out_png, dpi=130)
    out_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"→ {out_png}\n→ {out_txt}")


def _joint_fit_of(J, i):
    """Ergebnis des gemeinsamen Fits für Klasse i (dict mit „pulls“) oder None."""
    return None if J is None else J["per_class"][i]


if __name__ == "__main__":
    main()
